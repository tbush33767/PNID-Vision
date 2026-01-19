import pynvml
import time
import os
import threading
from typing import Dict, Optional
import logging
from app.shutdown import get_shutdown_event

logger = logging.getLogger(__name__)

# NVML error codes
try:
    NVMLError_LibraryNotFound = pynvml.NVMLError_LibraryNotFound
except AttributeError:
    # For older pynvml versions, use string matching
    NVMLError_LibraryNotFound = None

class GPUMonitor:
    """Service for monitoring NVIDIA GPU statistics using pynvml with background threading"""
    
    def __init__(self, gpu_id: int = 0, poll_interval: float = 0.75):
        self.gpu_id = gpu_id
        self.poll_interval = poll_interval
        self.initialized = False
        self.handle = None
        self.device_name = None
        self._lock = threading.Lock()
        self._latest_stats: Optional[Dict] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._running = False
        
    def initialize(self) -> bool:
        """Initialize pynvml and get GPU handle"""
        try:
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_id)
            name_bytes = pynvml.nvmlDeviceGetName(self.handle)
            self.device_name = name_bytes.decode('utf-8') if isinstance(name_bytes, bytes) else name_bytes
            self.initialized = True
            logger.info(f"GPU Monitor initialized for device {self.gpu_id}: {self.device_name}")
            return True
        except Exception as e:
            # Check if it's a library not found error (common on macOS/Windows without NVIDIA)
            error_str = str(e).lower()
            if "library not found" in error_str or "nvml" in error_str:
                logger.warning(f"NVML library not found. GPU monitoring is not available on this system.")
            else:
                logger.warning(f"Failed to initialize GPU monitor: {e}")
            self.initialized = False
            return False
    
    def _poll_stats(self) -> Optional[Dict]:
        """Internal method to poll GPU statistics (called from thread)"""
        if not self.initialized:
            return None
        
        try:
            # Get utilization rates
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            
            # Get memory information
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            
            # Get temperature
            temp = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
            
            # Get power usage (in milliwatts, convert to watts)
            power_usage = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            
            # Get power limit (in milliwatts, convert to watts)
            power_limit = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(self.handle)[1] / 1000.0
            
            stats = {
                "gpu_id": self.gpu_id,
                "name": self.device_name,
                "load_pct": float(util.gpu),
                "memory_used_mb": float(mem_info.used / (1024 ** 2)),
                "memory_total_mb": float(mem_info.total / (1024 ** 2)),
                "memory_free_mb": float(mem_info.free / (1024 ** 2)),
                "temp_c": float(temp),
                "power_watts": float(power_usage),
                "power_limit_watts": float(power_limit)
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting GPU stats: {e}")
            return None
    
    def _monitor_loop(self):
        """Background thread loop that continuously polls GPU stats"""
        logger.info("GPU monitor thread started")
        shutdown_event = get_shutdown_event()
        
        while self._running and not shutdown_event.is_set():
            try:
                stats = self._poll_stats()
                if stats:
                    with self._lock:
                        self._latest_stats = stats
            except Exception as e:
                logger.error(f"Error in GPU monitor loop: {e}")
            
            # Sleep with periodic checks for shutdown
            for _ in range(int(self.poll_interval * 100)):  # Check every 10ms
                if not self._running or shutdown_event.is_set():
                    break
                time.sleep(0.01)
        
        logger.info("GPU monitor thread stopped")
    
    def start_monitoring(self):
        """Start the background monitoring thread"""
        if not self.initialized:
            if not self.initialize():
                return False
        
        if self._running:
            return True
        
        self._running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("GPU monitoring thread started")
        return True
    
    def stop_monitoring(self):
        """Stop the background monitoring thread"""
        if not self._running:
            return
        
        self._running = False
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=2.0)
        logger.info("GPU monitoring thread stopped")
    
    def get_stats(self) -> Optional[Dict]:
        """Get the latest cached GPU statistics (non-blocking)"""
        with self._lock:
            return self._latest_stats.copy() if self._latest_stats else None
    
    def shutdown(self):
        """Cleanup pynvml and stop monitoring"""
        self.stop_monitoring()
        self.initialized = False
        self.handle = None
        self.device_name = None
        with self._lock:
            self._latest_stats = None


# Global instance (singleton pattern)
_gpu_monitor_instance: Optional[GPUMonitor] = None
_monitor_started = False


def get_gpu_monitor(gpu_id: int = 0) -> GPUMonitor:
    """Get or create GPU monitor instance and start monitoring"""
    global _gpu_monitor_instance, _monitor_started
    
    if _gpu_monitor_instance is None:
        _gpu_monitor_instance = GPUMonitor(gpu_id)
        _gpu_monitor_instance.initialize()
    
    # Start monitoring thread if not already started
    if not _monitor_started and _gpu_monitor_instance.initialized:
        _gpu_monitor_instance.start_monitoring()
        _monitor_started = True
    
    return _gpu_monitor_instance


# Global remote monitor instance (singleton pattern)
_remote_gpu_monitor_instance: Optional['RemoteGPUMonitor'] = None
_remote_monitor_started = False


def get_remote_gpu_monitor() -> Optional['RemoteGPUMonitor']:
    """Get or create remote GPU monitor instance and start monitoring"""
    global _remote_gpu_monitor_instance, _remote_monitor_started
    
    remote_host = os.getenv("REMOTE_GPU_HOST")
    if not remote_host:
        return None
    
    if _remote_gpu_monitor_instance is None:
        from app.services.remote_gpu_monitor import RemoteGPUMonitor
        
        method = os.getenv("REMOTE_GPU_METHOD", "ssh")  # "ssh" or "http"
        ssh_user = os.getenv("REMOTE_GPU_SSH_USER")
        ssh_key_path = os.getenv("REMOTE_GPU_SSH_KEY")
        http_url = os.getenv("REMOTE_GPU_HTTP_URL")
        gpu_id = int(os.getenv("REMOTE_GPU_ID", "0"))
        
        _remote_gpu_monitor_instance = RemoteGPUMonitor(
            host=remote_host,
            method=method,
            ssh_user=ssh_user,
            ssh_key_path=ssh_key_path,
            http_url=http_url,
            gpu_id=gpu_id
        )
    
    # Start monitoring thread if not already started
    if not _remote_monitor_started:
        _remote_gpu_monitor_instance.start_monitoring()
        _remote_monitor_started = True
    
    return _remote_gpu_monitor_instance
