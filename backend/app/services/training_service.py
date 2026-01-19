"""
Training Service for managing background training tasks
"""
import os
import asyncio
import subprocess
import uuid
import json
import logging
import time
from typing import Dict, Optional, Callable, List
from pathlib import Path
import threading

logger = logging.getLogger(__name__)


class TrainingService:
    """Service for managing PyTorch training in background tasks"""
    
    def __init__(self):
        self.active_trainings: Dict[str, Dict] = {}
        self.metrics_callbacks: Dict[str, Callable] = {}
    
    def start_training(
        self,
        training_id: str,
        dataset_path: str,
        output_dir: str,
        learning_rate: float,
        batch_size: int,
        epochs: int,
        warmup_steps: int,
        metrics_callback: Optional[Callable] = None
    ):
        """
        Start a training process in the background
        
        Args:
            training_id: Unique ID for this training session
            dataset_path: Path to dataset
            output_dir: Directory to save model
            learning_rate: Learning rate
            batch_size: Batch size
            epochs: Number of epochs
            warmup_steps: Warmup steps
            metrics_callback: Callback function for metrics (epoch, step, loss)
        """
        if training_id in self.active_trainings:
            raise ValueError(f"Training {training_id} is already active")
        
        # Store callback
        if metrics_callback:
            self.metrics_callbacks[training_id] = metrics_callback
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Metrics file for communication
        metrics_file = os.path.join(output_dir, "metrics.json")
        
        # Build command
        script_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "training",
            "layoutlmv3_trainer.py"
        )
        
        cmd = [
            "python",
            script_path,
            "--dataset_path", dataset_path,
            "--output_dir", output_dir,
            "--learning_rate", str(learning_rate),
            "--batch_size", str(batch_size),
            "--epochs", str(epochs),
            "--warmup_steps", str(warmup_steps),
            "--metrics_file", metrics_file,
        ]
        
        # Pass parent's log config to subprocess via environment
        env = os.environ.copy()
        env.setdefault("LOG_LEVEL", os.getenv("LOG_LEVEL", "INFO"))

        # Start process
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True,
            env=env
        )
        
        # Store training info
        self.active_trainings[training_id] = {
            'process': process,
            'status': 'running',
            'dataset_path': dataset_path,
            'output_dir': output_dir,
            'metrics_file': metrics_file,
        }
        
        # Start thread to monitor process
        monitor_thread = threading.Thread(
            target=self._monitor_training,
            args=(training_id, process),
            daemon=True
        )
        monitor_thread.start()
        
        # Start thread to monitor metrics file
        if metrics_callback:
            metrics_thread = threading.Thread(
                target=self._monitor_metrics,
                args=(training_id, metrics_file),
                daemon=True
            )
            metrics_thread.start()
        
        logger.info(f"Started training {training_id}")
        
        return training_id
    
    def _monitor_metrics(self, training_id: str, metrics_file: str):
        """Monitor metrics file and call callback"""
        last_modified = 0
        callback = self.metrics_callbacks.get(training_id)
        
        while training_id in self.active_trainings:
            try:
                if os.path.exists(metrics_file):
                    current_modified = os.path.getmtime(metrics_file)
                    if current_modified > last_modified:
                        with open(metrics_file, 'r') as f:
                            metrics = json.load(f)
                            if metrics and callback:
                                # Send latest metric
                                callback(metrics[-1])
                            last_modified = current_modified
            except Exception as e:
                logger.warning(f"Error reading metrics file: {e}")
            
            time.sleep(1)  # Check every second
    
    def _monitor_training(self, training_id: str, process: subprocess.Popen):
        """Monitor training process and handle completion/errors"""
        try:
            # Wait for process to complete
            stdout, stderr = process.communicate()
            
            if process.returncode == 0:
                self.active_trainings[training_id]['status'] = 'completed'
                logger.info(f"Training {training_id} completed successfully")
            else:
                self.active_trainings[training_id]['status'] = 'failed'
                logger.error(f"Training {training_id} failed: {stderr}")
        except Exception as e:
            self.active_trainings[training_id]['status'] = 'failed'
            logger.error(f"Error monitoring training {training_id}: {e}")
        finally:
            # Clean up callback
            if training_id in self.metrics_callbacks:
                del self.metrics_callbacks[training_id]
    
    def get_training_status(self, training_id: str) -> Optional[Dict]:
        """Get status of a training session"""
        return self.active_trainings.get(training_id)
    
    def stop_training(self, training_id: str) -> bool:
        """Stop an active training session"""
        if training_id not in self.active_trainings:
            return False
        
        training = self.active_trainings[training_id]
        process = training.get('process')
        
        if process and process.poll() is None:  # Still running
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
            
            training['status'] = 'stopped'
            logger.info(f"Stopped training {training_id}")
            return True
        
        return False
    
    def list_active_trainings(self) -> Dict[str, Dict]:
        """List all active training sessions"""
        return {
            tid: {
                'status': info['status'],
                'dataset_path': info['dataset_path'],
                'output_dir': info['output_dir'],
            }
            for tid, info in self.active_trainings.items()
        }


# Global instance
_training_service_instance: Optional[TrainingService] = None


def get_training_service() -> TrainingService:
    """Get or create training service instance"""
    global _training_service_instance
    if _training_service_instance is None:
        _training_service_instance = TrainingService()
    return _training_service_instance
