from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import json
import asyncio
import logging
import os
from app.services.gpu_monitor import get_gpu_monitor, get_remote_gpu_monitor
from app.models.schemas import GPUTelemetry
from app.shutdown import get_shutdown_event

router = APIRouter()
logger = logging.getLogger(__name__)


@router.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    """
    WebSocket endpoint for streaming GPU telemetry data in real-time.
    Polls GPU every 500-1000ms and sends stats to connected clients.
    Supports both local and remote GPU monitoring.
    """
    await websocket.accept()
    logger.info("Client connected to telemetry WebSocket")
    
    # Check if remote GPU monitoring is configured
    remote_host = os.getenv("REMOTE_GPU_HOST")
    if remote_host:
        # Use remote GPU monitoring
        remote_monitor = get_remote_gpu_monitor()
        if remote_monitor:
            logger.info(f"Using remote GPU monitoring via {remote_monitor.method} to {remote_host}")
            # Monitoring thread is started automatically by get_remote_gpu_monitor()
            
            shutdown_event = get_shutdown_event()
            try:
                while not shutdown_event.is_set():
                    stats = remote_monitor.get_stats()  # Now reads from cache (non-blocking)
                    if stats is None:
                        await websocket.send_json({
                            "error": f"Failed to get GPU statistics from remote host {remote_host}"
                        })
                        await asyncio.sleep(1)
                        continue
                    
                    telemetry = GPUTelemetry(
                        gpu_id=stats["gpu_id"],
                        name=stats["name"],
                        load_pct=stats["load_pct"],
                        memory_used_mb=stats["memory_used_mb"],
                        memory_total_mb=stats["memory_total_mb"],
                        temp_c=stats["temp_c"],
                        power_watts=stats["power_watts"],
                        power_limit_watts=stats.get("power_limit_watts")
                    )
                    await websocket.send_json(telemetry.model_dump())
                    await asyncio.sleep(0.75)
            except WebSocketDisconnect:
                logger.info("Client disconnected from telemetry WebSocket")
            except Exception as e:
                logger.error(f"Error in remote GPU telemetry WebSocket: {e}")
                try:
                    await websocket.close()
                except:
                    pass
            return
        else:
            logger.warning("REMOTE_GPU_HOST configured but failed to create remote monitor")
    
    # Use local GPU monitoring
    gpu_monitor = get_gpu_monitor(gpu_id=0)
    
    # Check if GPU monitoring is available
    if not gpu_monitor.initialized:
        await websocket.send_json({
            "error": "GPU monitoring not available on this system (NVML library not found)",
            "gpu_id": 0,
            "name": "N/A",
            "load_pct": 0,
            "memory_used_mb": 0,
            "memory_total_mb": 0,
            "temp_c": 0,
            "power_watts": 0,
        })
        await websocket.close()
        return
    
    shutdown_event = get_shutdown_event()
    try:
        while not shutdown_event.is_set():
            # Get GPU statistics
            stats = gpu_monitor.get_stats()
            
            if stats is None:
                await websocket.send_json({
                    "error": "Failed to get GPU statistics"
                })
                await asyncio.sleep(1)
                continue
            
            # Create telemetry object matching schema
            telemetry = GPUTelemetry(
                gpu_id=stats["gpu_id"],
                name=stats["name"],
                load_pct=stats["load_pct"],
                memory_used_mb=stats["memory_used_mb"],
                memory_total_mb=stats["memory_total_mb"],
                temp_c=stats["temp_c"],
                power_watts=stats["power_watts"],
                power_limit_watts=stats.get("power_limit_watts")
            )
            
            # Send to client
            await websocket.send_json(telemetry.model_dump())
            
            # Poll every 750ms (middle of 500-1000ms range)
            await asyncio.sleep(0.75)
            
    except WebSocketDisconnect:
        logger.info("Client disconnected from telemetry WebSocket")
    except Exception as e:
        logger.error(f"Error in telemetry WebSocket: {e}")
        try:
            await websocket.close()
        except:
            pass
