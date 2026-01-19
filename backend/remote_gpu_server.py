#!/usr/bin/env python3
"""
Simple GPU Monitoring Server
Run this on the remote GPU machine to expose GPU stats via HTTP API

Usage:
    python remote_gpu_server.py [--port 8001] [--host 0.0.0.0]
    
Then connect from your main backend using HTTP method.
"""

import os
import sys
import pynvml
from flask import Flask, jsonify, request
import argparse
import logging


def setup_logging():
    """Configure logging with level from environment."""
    log_level_str = os.getenv("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_str, logging.INFO)

    log_format = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=log_level,
        format=log_format,
        datefmt=date_format,
        stream=sys.stdout,
        force=True
    )
    return log_level


setup_logging()
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Initialize pynvml
try:
    pynvml.nvmlInit()
    logger.info("NVML initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize NVML: {e}")
    logger.error("Make sure NVIDIA drivers are installed")
    exit(1)


def get_gpu_stats(gpu_id: int = 0):
    """Get GPU statistics for a specific GPU"""
    try:
        # Check if GPU exists
        device_count = pynvml.nvmlDeviceGetCount()
        if gpu_id >= device_count:
            logger.error(f"GPU {gpu_id} does not exist. Available GPUs: 0-{device_count-1}")
            return None
        
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        
        # Get utilization rates
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        
        # Get memory information
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        
        # Get temperature
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        
        # Get power usage (in milliwatts, convert to watts)
        try:
            power_usage = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        except:
            power_usage = 0.0
        
        # Get power limit (in milliwatts, convert to watts)
        power_limit = None
        try:
            power_limit = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(handle)[1] / 1000.0
        except:
            # Some GPUs don't support power limit queries
            try:
                power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
            except:
                pass
        
        # Get device name (handle both bytes and string formats)
        name_bytes = pynvml.nvmlDeviceGetName(handle)
        name = name_bytes.decode('utf-8') if isinstance(name_bytes, bytes) else name_bytes
        
        return {
            "gpu_id": gpu_id,
            "name": name,
            "utilization": float(util.gpu),
            "memory_used": float(mem_info.used / (1024 ** 2)),  # MB
            "memory_total": float(mem_info.total / (1024 ** 2)),  # MB
            "temperature": float(temp),
            "power_draw": float(power_usage),
            "power_limit": float(power_limit) if power_limit else None
        }
    except pynvml.NVMLError_InvalidArgument:
        logger.error(f"Invalid GPU ID: {gpu_id}. Use /gpu/list to see available GPUs")
        return None
    except Exception as e:
        logger.error(f"Error getting GPU stats: {e}")
        return None


@app.route('/gpu/stats', methods=['GET'])
def gpu_stats():
    """Endpoint to get GPU statistics"""
    gpu_id = request.args.get('gpu_id', default=0, type=int)
    
    stats = get_gpu_stats(gpu_id)
    if stats is None:
        # Provide helpful error message
        try:
            device_count = pynvml.nvmlDeviceGetCount()
            return jsonify({
                "error": f"Failed to get stats for GPU {gpu_id}",
                "available_gpus": list(range(device_count)),
                "message": f"GPU {gpu_id} does not exist. Available GPUs: 0-{device_count-1}"
            }), 400
        except:
            return jsonify({"error": f"Failed to get stats for GPU {gpu_id}"}), 500
    
    return jsonify(stats)


@app.route('/gpu/list', methods=['GET'])
def list_gpus():
    """List available GPUs"""
    try:
        device_count = pynvml.nvmlDeviceGetCount()
        gpus = []
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name_bytes = pynvml.nvmlDeviceGetName(handle)
            name = name_bytes.decode('utf-8') if isinstance(name_bytes, bytes) else name_bytes
            gpus.append({"id": i, "name": name})
        return jsonify({"gpus": gpus})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy"})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GPU Monitoring Server')
    parser.add_argument('--port', type=int, default=8001, help='Port to run server on')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to')
    
    args = parser.parse_args()
    
    logger.info(f"Starting GPU Monitoring Server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
