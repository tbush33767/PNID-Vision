from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
import os
import uuid
import json
import asyncio
import logging
from typing import Dict

from app.services.training_service import get_training_service
from app.models.schemas import TrainingStartRequest, TrainingStartResponse, TrainingMetrics
from app.shutdown import get_shutdown_event

router = APIRouter()
logger = logging.getLogger(__name__)

# Get paths from environment
DATASET_PATH = os.getenv("DATASET_PATH", "../app_data/dataset")
MODELS_PATH = os.getenv("MODELS_PATH", "../app_data/models")

# Ensure directories exist
from pathlib import Path
Path(MODELS_PATH).mkdir(parents=True, exist_ok=True)

# Store active WebSocket connections for metrics streaming
active_connections: Dict[str, WebSocket] = {}


@router.post("/start", response_model=TrainingStartResponse)
async def start_training(request: TrainingStartRequest):
    """
    Start a new training session with the specified hyperparameters.
    Returns a training_id that can be used to connect to the metrics WebSocket.
    """
    try:
        training_service = get_training_service()
        training_id = str(uuid.uuid4())
        
        # Create output directory for this training
        output_dir = os.path.join(MODELS_PATH, training_id)
        
        # Start training in background
        training_service.start_training(
            training_id=training_id,
            dataset_path=DATASET_PATH,
            output_dir=output_dir,
            learning_rate=request.learning_rate,
            batch_size=request.batch_size,
            epochs=request.epochs,
            warmup_steps=request.warmup_steps,
        )
        
        return TrainingStartResponse(
            success=True,
            message=f"Training started with ID: {training_id}",
            training_id=training_id
        )
        
    except Exception as e:
        logger.error(f"Error starting training: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error starting training: {str(e)}")


@router.get("/status/{training_id}")
async def get_training_status(training_id: str):
    """Get status of a training session"""
    try:
        training_service = get_training_service()
        status = training_service.get_training_status(training_id)
        
        if not status:
            raise HTTPException(status_code=404, detail=f"Training {training_id} not found")
        
        return {
            "training_id": training_id,
            "status": status['status'],
            "output_dir": status['output_dir'],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting training status: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting training status: {str(e)}")


@router.post("/stop/{training_id}")
async def stop_training(training_id: str):
    """Stop an active training session"""
    try:
        training_service = get_training_service()
        success = training_service.stop_training(training_id)
        
        if not success:
            raise HTTPException(status_code=404, detail=f"Training {training_id} not found or not running")
        
        # Close WebSocket connection if exists
        if training_id in active_connections:
            try:
                await active_connections[training_id].close()
            except:
                pass
            del active_connections[training_id]
        
        return {"success": True, "message": f"Training {training_id} stopped"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error stopping training: {e}")
        raise HTTPException(status_code=500, detail=f"Error stopping training: {str(e)}")


@router.websocket("/metrics/{training_id}")
async def websocket_training_metrics(websocket: WebSocket, training_id: str):
    """
    WebSocket endpoint for streaming training metrics in real-time.
    Connects to a specific training session and streams loss, epoch, and step data.
    """
    await websocket.accept()
    logger.info(f"Client connected to training metrics WebSocket for training {training_id}")
    
    active_connections[training_id] = websocket
    
    training_service = get_training_service()
    status = training_service.get_training_status(training_id)
    
    if not status:
        await websocket.send_json({"error": f"Training {training_id} not found"})
        await websocket.close()
        return
    
    metrics_file = status.get('metrics_file')
    if not metrics_file:
        await websocket.send_json({"error": "Metrics file not available"})
        await websocket.close()
        return
    
    last_modified = 0
    shutdown_event = get_shutdown_event()
    
    try:
        while training_id in active_connections and not shutdown_event.is_set():
            # Check if training is still running
            current_status = training_service.get_training_status(training_id)
            if not current_status or current_status['status'] not in ['running']:
                await websocket.send_json({
                    "status": current_status['status'] if current_status else "not_found"
                })
                break
            
            # Read metrics file if it exists and has been updated
            if os.path.exists(metrics_file):
                try:
                    current_modified = os.path.getmtime(metrics_file)
                    if current_modified > last_modified:
                        with open(metrics_file, 'r') as f:
                            metrics_list = json.load(f)
                            if metrics_list:
                                # Send latest metric
                                latest_metric = metrics_list[-1]
                                await websocket.send_json({
                                    "epoch": latest_metric.get("epoch", 0),
                                    "step": latest_metric.get("step", 0),
                                    "loss": latest_metric.get("loss", 0),
                                    "learning_rate": latest_metric.get("learning_rate", 0),
                                })
                                last_modified = current_modified
                except Exception as e:
                    logger.warning(f"Error reading metrics file: {e}")
            
            await asyncio.sleep(1)  # Poll every second
            
    except WebSocketDisconnect:
        logger.info(f"Client disconnected from training metrics WebSocket for training {training_id}")
    except Exception as e:
        logger.error(f"Error in training metrics WebSocket: {e}")
    finally:
        if training_id in active_connections:
            del active_connections[training_id]
