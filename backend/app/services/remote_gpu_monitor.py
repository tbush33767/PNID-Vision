"""
Remote GPU Monitor Service
Supports monitoring GPU on remote machines via SSH (nvidia-smi) or HTTP API
Uses background threading for non-blocking operation
"""
import os
import subprocess
import json
import logging
import requests
import threading
import time
from typing import Dict, Optional
from typing import Literal
from app.shutdown import get_shutdown_event

logger = logging.getLogger(__name__)


class RemoteGPUMonitor:
    """Service for monitoring NVIDIA GPU on remote machines with background threading"""
    
    def __init__(
        self,
        host: str,
        method: Literal["ssh", "http"] = "ssh",
        ssh_user: Optional[str] = None,
        ssh_key_path: Optional[str] = None,
        http_url: Optional[str] = None,
        gpu_id: int = 0,
        poll_interval: float = 0.75
    ):
        self.host = host
        self.method = method
        self.ssh_user = ssh_user or os.getenv("SSH_USER", "root")
        self.ssh_key_path = ssh_key_path or os.getenv("SSH_KEY_PATH")
        self.http_url = http_url or f"http://{host}:8001/gpu/stats"
        self.gpu_id = gpu_id
        self.poll_interval = poll_interval
        self.initialized = True  # Always initialized, just need to test connection
        self._lock = threading.Lock()
        self._latest_stats: Optional[Dict] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._running = False
    
    def get_stats_via_ssh(self) -> Optional[Dict]:
        """Get GPU stats via SSH using nvidia-smi"""
        try:
            # Build SSH command
            ssh_cmd = ["ssh"]
            
            # Add SSH key if provided
            if self.ssh_key_path:
                ssh_cmd.extend(["-i", self.ssh_key_path])
            
            # Add options for non-interactive SSH
            ssh_cmd.extend([
                "-o", "StrictHostKeyChecking=no",
                "-o", "ConnectTimeout=5",
                "-o", "BatchMode=yes",  # Fail if password is required
                "-o", "PasswordAuthentication=no"  # Disable password auth
            ])
            
            # Construct remote command to get GPU stats as JSON
            remote_cmd = (
                f'nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,'
                f'temperature.gpu,power.draw,power.limit --format=csv,noheader,nounits'
            )
            
            ssh_cmd.append(f"{self.ssh_user}@{self.host}")
            ssh_cmd.append(remote_cmd)
            
            result = subprocess.run(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=10,
                stdin=subprocess.DEVNULL  # Block input to prevent password prompt hanging
            )
            
            if result.returncode != 0:
                logger.warning(f"SSH command failed: {result.stderr}")
                return None
            
            if result.stderr and "password" in result.stderr.lower():
                logger.error(f"SSH password authentication required. Please use SSH key-based authentication.")
                logger.error(f"Run: ssh-keygen -t rsa -b 4096 (if needed), then ssh-copy-id {self.ssh_user}@{self.host}")
                return None
            
            lines = result.stdout.strip().split('\n')
            if not lines or not lines[0]:
                logger.warning(f"No output from nvidia-smi. stderr: {result.stderr}")
                return None
            
            gpu_line = None
            for line in lines:
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 2 and parts[0] == str(self.gpu_id):
                    gpu_line = parts
                    break
            
            if not gpu_line:
                available_gpus = []
                for line in lines:
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 2:
                        try:
                            available_gpus.append(parts[0])
                        except:
                            pass
                logger.warning(f"Could not find GPU {self.gpu_id} in nvidia-smi output.")
                if available_gpus:
                    logger.warning(f"Available GPU indices: {', '.join(available_gpus)}")
                else:
                    logger.warning(f"nvidia-smi output: {result.stdout[:200]}")
                return None
            
            if len(gpu_line) < 8:
                logger.warning(f"GPU {self.gpu_id} line has insufficient data. Expected 8 fields, got {len(gpu_line)}")
                logger.warning(f"Line data: {gpu_line}")
                return None
            
            name = gpu_line[1].strip()
            utilization = float(gpu_line[2].strip())
            memory_used_mb = float(gpu_line[3].strip())
            memory_total_mb = float(gpu_line[4].strip())
            temp_c = float(gpu_line[5].strip())
            power_watts = float(gpu_line[6].strip())
            power_limit_watts = float(gpu_line[7].strip()) if len(gpu_line) > 7 else None
            
            stats = {
                "gpu_id": self.gpu_id,
                "name": name,
                "load_pct": utilization,
                "memory_used_mb": memory_used_mb,
                "memory_total_mb": memory_total_mb,
                "memory_free_mb": memory_total_mb - memory_used_mb,
                "temp_c": temp_c,
                "power_watts": power_watts,
                "power_limit_watts": power_limit_watts
            }
            
            return stats
            
        except subprocess.TimeoutExpired:
            logger.warning(f"SSH connection to {self.host} timed out")
            return None
        except Exception as e:
            logger.warning(f"Error getting GPU stats via SSH: {e}")
            return None
    
    def get_stats_via_http(self) -> Optional[Dict]:
        """Get GPU stats via HTTP API"""
        try:
            response = requests.get(
                self.http_url,
                params={"gpu_id": self.gpu_id},
                timeout=5
            )
            
            if response.status_code != 200:
                logger.warning(f"HTTP request failed with status {response.status_code}")
                return None
            
            data = response.json()
            
            # Convert to expected format
            stats = {
                "gpu_id": data.get("gpu_id", self.gpu_id),
                "name": data.get("name", "Unknown GPU"),
                "load_pct": float(data.get("utilization", 0)),
                "memory_used_mb": float(data.get("memory_used", 0)),
                "memory_total_mb": float(data.get("memory_total", 0)),
                "memory_free_mb": float(data.get("memory_total", 0) - data.get("memory_used", 0)),
                "temp_c": float(data.get("temperature", 0)),
                "power_watts": float(data.get("power_draw", 0)),
                "power_limit_watts": data.get("power_limit")
            }
            
            return stats
            
        except requests.exceptions.RequestException as e:
            logger.warning(f"HTTP request to {self.http_url} failed: {e}")
            return None
        except Exception as e:
            logger.warning(f"Error getting GPU stats via HTTP: {e}")
            return None
    
    def _poll_stats(self) -> Optional[Dict]:
        """Internal method to poll GPU statistics (called from thread)"""
        if self.method == "ssh":
            return self.get_stats_via_ssh()
        elif self.method == "http":
            return self.get_stats_via_http()
        else:
            logger.error(f"Unknown monitoring method: {self.method}")
            return None
    
    def _monitor_loop(self):
        """Background thread loop that continuously polls GPU stats"""
        logger.info(f"Remote GPU monitor thread started ({self.method} to {self.host})")
        shutdown_event = get_shutdown_event()
        
        while self._running and not shutdown_event.is_set():
            try:
                stats = self._poll_stats()
                if stats:
                    with self._lock:
                        self._latest_stats = stats
            except Exception as e:
                logger.error(f"Error in remote GPU monitor loop: {e}")
            
            # Sleep with periodic checks for shutdown
            for _ in range(int(self.poll_interval * 100)):  # Check every 10ms
                if not self._running or shutdown_event.is_set():
                    break
                time.sleep(0.01)
        
        logger.info(f"Remote GPU monitor thread stopped ({self.method} to {self.host})")
    
    def start_monitoring(self):
        """Start the background monitoring thread"""
        if self._running:
            return True
        
        self._running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info(f"Remote GPU monitoring thread started ({self.method} to {self.host})")
        return True
    
    def stop_monitoring(self):
        """Stop the background monitoring thread"""
        if not self._running:
            return
        
        self._running = False
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=2.0)
        logger.info(f"Remote GPU monitoring thread stopped ({self.method} to {self.host})")
    
    def get_stats(self) -> Optional[Dict]:
        """Get the latest cached GPU statistics (non-blocking)"""
        with self._lock:
            return self._latest_stats.copy() if self._latest_stats else None
    
    def shutdown(self):
        """Stop monitoring"""
        self.stop_monitoring()
        with self._lock:
            self._latest_stats = None