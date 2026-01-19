from fastapi import APIRouter, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
import os
from pathlib import Path
import json
import uuid
from typing import List, Tuple, Optional
from PIL import Image
import io
import logging
import asyncio
import atexit
from concurrent.futures import ThreadPoolExecutor

from app.services.vision_provider import get_vision_provider
from app.services.batch_service import get_batch_service
from app.models.schemas import AnalyzeResponse, Label, BoundingBox

router = APIRouter()
logger = logging.getLogger(__name__)

DATASET_PATH = os.getenv("DATASET_PATH", "../app_data/dataset")
UPLOADS_PATH = os.getenv("UPLOADS_PATH", "../app_data/uploads")
IMAGES_PATH = os.path.join(DATASET_PATH, "images")
LABELS_PATH = os.path.join(DATASET_PATH, "labels")

Path(UPLOADS_PATH).mkdir(parents=True, exist_ok=True)
Path(IMAGES_PATH).mkdir(parents=True, exist_ok=True)
Path(LABELS_PATH).mkdir(parents=True, exist_ok=True)

# Single consolidated thread pool - size based on env or sensible default
# Most work here is I/O-bound (network calls to Gemini, file writes)
_max_workers = int(os.getenv("ANALYZE_THREAD_POOL_SIZE", "4"))
_executor = ThreadPoolExecutor(max_workers=_max_workers, thread_name_prefix="analyze")


def _shutdown_executor():
    """Cleanup thread pool on shutdown."""
    logger.debug("Shutting down analyze executor")
    _executor.shutdown(wait=False)


atexit.register(_shutdown_executor)

# Vision provider (Gemini or Ollama based on VISION_PROVIDER env var)
_vision_service = None

def _get_service():
    global _vision_service
    if _vision_service is None:
        _vision_service = get_vision_provider()
    return _vision_service

# Mime type mapping
MIME_TYPES = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.bmp': 'image/bmp'}


def _process_pdf_sync(file_content: bytes, upload_id: str) -> Tuple[str, bytes, str]:
    """Convert PDF to JPEG, save files, return paths and bytes"""
    from pdf2image import convert_from_bytes
    
    images = convert_from_bytes(file_content, dpi=200, fmt='jpeg', first_page=1, last_page=1)
    if not images:
        raise ValueError("Failed to convert PDF")
    
    image = images[0]
    
    # Save PDF
    pdf_path = os.path.join(UPLOADS_PATH, f"{upload_id}.pdf")
    with open(pdf_path, 'wb') as f:
        f.write(file_content)
    
    # Convert to JPEG bytes
    img_buffer = io.BytesIO()
    image.save(img_buffer, format='JPEG', quality=85)
    img_bytes = img_buffer.getvalue()
    
    # Save image
    image_path = os.path.join(IMAGES_PATH, f"{upload_id}.jpg")
    with open(image_path, 'wb') as f:
        f.write(img_bytes)
    
    return image_path, img_bytes, 'image/jpeg'


def _process_image_sync(file_content: bytes, upload_id: str, file_ext: str) -> Tuple[str, bytes, str]:
    """Process image, save files, return paths and bytes"""
    # Save original
    original_path = os.path.join(UPLOADS_PATH, f"{upload_id}{file_ext}")
    with open(original_path, 'wb') as f:
        f.write(file_content)
    
    # For PNG, convert to JPEG for consistency (smaller, faster)
    if file_ext == '.png':
        image = Image.open(io.BytesIO(file_content))
        if image.mode in ('RGBA', 'P'):
            image = image.convert('RGB')
        img_buffer = io.BytesIO()
        image.save(img_buffer, format='JPEG', quality=85)
        img_bytes = img_buffer.getvalue()
        mime_type = 'image/jpeg'
        image_path = os.path.join(IMAGES_PATH, f"{upload_id}.jpg")
    else:
        img_bytes = file_content
        mime_type = MIME_TYPES.get(file_ext, 'image/jpeg')
        image_path = os.path.join(IMAGES_PATH, f"{upload_id}{file_ext}")
    
    with open(image_path, 'wb') as f:
        f.write(img_bytes)
    
    return image_path, img_bytes, mime_type


def _save_coco_format(image_path: str, labels: List[Label], output_path: str):
    """Save labels in COCO format"""
    img = Image.open(image_path)
    width, height = img.size
    img.close()
    
    tag_to_id = {"pipe": 1, "valve": 2, "instrument": 3, "equipment": 4, "text": 5, "other": 6}
    categories = [
        {"id": 1, "name": "pipe", "supercategory": "component"},
        {"id": 2, "name": "valve", "supercategory": "component"},
        {"id": 3, "name": "instrument", "supercategory": "component"},
        {"id": 4, "name": "equipment", "supercategory": "component"},
        {"id": 5, "name": "text", "supercategory": "annotation"},
        {"id": 6, "name": "other", "supercategory": "component"},
    ]
    
    annotations = []
    for idx, label in enumerate(labels):
        x, y = label.bbox.x * width, label.bbox.y * height
        w, h = label.bbox.width * width, label.bbox.height * height
        annotations.append({
            "id": idx + 1, "image_id": 1, "category_id": tag_to_id.get(label.tag, 6),
            "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0
        })
    
    coco = {
        "images": [{"id": 1, "file_name": os.path.basename(image_path), "width": width, "height": height}],
        "annotations": annotations,
        "categories": categories
    }
    
    with open(output_path, 'w') as f:
        json.dump(coco, f)


def _analyze_with_gemini(img_bytes: bytes, mime_type: str) -> dict:
    """Wrapper for Gemini analysis"""
    return _get_service().analyze_image_bytes(img_bytes, mime_type)


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_document(file: UploadFile = File(...)):
    """Upload and analyze a PDF or image file"""
    try:
        file_content = await file.read()
        file_ext = os.path.splitext(file.filename)[1].lower()
        upload_id = str(uuid.uuid4())
        loop = asyncio.get_event_loop()
        
        # Process file in thread pool
        if file_ext == '.pdf':
            image_path, img_bytes, mime_type = await loop.run_in_executor(
                _executor, _process_pdf_sync, file_content, upload_id
            )
        elif file_ext in MIME_TYPES:
            image_path, img_bytes, mime_type = await loop.run_in_executor(
                _executor, _process_image_sync, file_content, upload_id, file_ext
            )
        else:
            raise HTTPException(400, f"Unsupported file type: {file_ext}")
        
        # Analyze with Gemini (network call)
        gemini_result = await loop.run_in_executor(
            _executor, _analyze_with_gemini, img_bytes, mime_type
        )
        
        # Convert to labels (handle null text values from Gemini)
        labels = [
            Label(
                text=l.get('text') or '',  # Handle None/null text
                bbox=BoundingBox(**l.get('bbox', {'x': 0, 'y': 0, 'width': 0, 'height': 0})),
                tag=l.get('tag', 'other')
            )
            for l in gemini_result.get('labels', [])
        ]
        
        # Save COCO format
        label_path = os.path.join(LABELS_PATH, f"{upload_id}.json")
        await loop.run_in_executor(_executor, _save_coco_format, image_path, labels, label_path)
        
        return AnalyzeResponse(
            success=True, message=f"Analyzed {file.filename}",
            labels=labels, image_path=image_path, label_path=label_path
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing document: {e}", exc_info=True)
        raise HTTPException(500, f"Error analyzing document: {str(e)}")


# =============================================================================
# Batch Processing Endpoints
# =============================================================================

@router.post("/batch/upload")
async def batch_upload(files: List[UploadFile] = File(...)):
    """
    Upload multiple files for batch processing.

    Returns a batch_id that can be used to start processing and track progress.
    """
    if not files:
        raise HTTPException(400, "No files provided")

    if len(files) > 50:
        raise HTTPException(400, "Maximum 50 files per batch")

    # Read all files
    file_data = []
    for file in files:
        content = await file.read()
        file_ext = os.path.splitext(file.filename)[1].lower()

        # Validate file type
        if file_ext not in ['.pdf', '.jpg', '.jpeg', '.png', '.bmp']:
            raise HTTPException(400, f"Unsupported file type: {file.filename}")

        file_data.append((file.filename, content, file.content_type))

    # Create batch
    batch_service = get_batch_service()
    batch = batch_service.create_batch(file_data)

    logger.info(f"Created batch {batch.batch_id} with {len(file_data)} files")

    return JSONResponse({
        "success": True,
        "batch_id": batch.batch_id,
        "total_files": len(file_data),
        "message": f"Uploaded {len(file_data)} files. Use /api/batch/{batch.batch_id}/start to begin processing."
    })


@router.post("/batch/{batch_id}/start")
async def batch_start(batch_id: str):
    """Start processing a batch."""
    batch_service = get_batch_service()
    batch = batch_service.get_batch(batch_id)

    if not batch:
        raise HTTPException(404, f"Batch {batch_id} not found")

    success = await batch_service.start_batch_processing(batch_id)

    if not success:
        raise HTTPException(400, "Batch is already processing or completed")

    return JSONResponse({
        "success": True,
        "batch_id": batch_id,
        "message": "Batch processing started",
        "total_jobs": batch.total_jobs
    })


@router.get("/batch/{batch_id}")
async def batch_status(batch_id: str):
    """Get the status of a batch."""
    batch_service = get_batch_service()
    batch = batch_service.get_batch(batch_id)

    if not batch:
        raise HTTPException(404, f"Batch {batch_id} not found")

    return JSONResponse(batch.to_dict())


@router.get("/batch")
async def list_batches():
    """List all batches."""
    batch_service = get_batch_service()
    batches = batch_service.list_batches()
    return JSONResponse({"batches": batches})


@router.post("/batch/{batch_id}/cancel")
async def batch_cancel(batch_id: str):
    """Cancel a batch (only affects pending jobs)."""
    batch_service = get_batch_service()

    if not batch_service.get_batch(batch_id):
        raise HTTPException(404, f"Batch {batch_id} not found")

    batch_service.cancel_batch(batch_id)

    return JSONResponse({
        "success": True,
        "message": "Batch cancelled"
    })


@router.websocket("/batch/{batch_id}/ws")
async def batch_progress_websocket(websocket: WebSocket, batch_id: str):
    """
    WebSocket endpoint for real-time batch progress updates.

    Connect to receive events as each job starts, progresses, and completes.
    """
    await websocket.accept()
    logger.info(f"WebSocket connected for batch {batch_id}")

    batch_service = get_batch_service()
    batch = batch_service.get_batch(batch_id)

    if not batch:
        await websocket.send_json({"error": f"Batch {batch_id} not found"})
        await websocket.close()
        return

    # Queue for events from the callback
    event_queue: asyncio.Queue = asyncio.Queue()

    def progress_callback(event: dict):
        """Callback that puts events into the async queue."""
        try:
            # Use call_soon_threadsafe since callback runs in different thread
            loop = asyncio.get_event_loop()
            loop.call_soon_threadsafe(event_queue.put_nowait, event)
        except Exception as e:
            logger.error(f"Error in progress callback: {e}")

    # Register callback
    batch_service.register_progress_callback(batch_id, progress_callback)

    try:
        # Send initial status
        await websocket.send_json({
            "type": "connected",
            "batch": batch.to_dict()
        })

        # Listen for events until batch completes or client disconnects
        while True:
            try:
                # Wait for event with timeout
                event = await asyncio.wait_for(event_queue.get(), timeout=30.0)
                await websocket.send_json(event)

                # Check if batch is done
                if event.get("type") in ("batch_completed", "batch_cancelled"):
                    break

            except asyncio.TimeoutError:
                # Send heartbeat
                await websocket.send_json({"type": "heartbeat", "batch_progress_pct": batch.progress_pct})

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for batch {batch_id}")
    except Exception as e:
        logger.error(f"WebSocket error for batch {batch_id}: {e}")
    finally:
        batch_service.unregister_progress_callback(batch_id, progress_callback)
        try:
            await websocket.close()
        except:
            pass