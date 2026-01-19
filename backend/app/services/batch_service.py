"""
Batch Processing Service for handling multiple document analysis jobs.
Processes images one-by-one through Gemini to avoid rate limits and token issues.
"""
import os
import uuid
import json
import asyncio
import logging
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Callable, Any
from enum import Enum
from datetime import datetime
import threading
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class BatchJob:
    """Represents a single image processing job within a batch."""
    job_id: str
    filename: str
    file_path: str
    status: JobStatus = JobStatus.PENDING
    progress_pct: float = 0.0
    result: Optional[Dict] = None
    error: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    labels_count: int = 0

    def to_dict(self) -> Dict:
        return {
            "job_id": self.job_id,
            "filename": self.filename,
            "status": self.status.value,
            "progress_pct": self.progress_pct,
            "error": self.error,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "labels_count": self.labels_count,
            "duration_sec": (self.completed_at - self.started_at) if self.completed_at and self.started_at else None
        }


@dataclass
class Batch:
    """Represents a batch of images to process."""
    batch_id: str
    jobs: List[BatchJob] = field(default_factory=list)
    status: JobStatus = JobStatus.PENDING
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    current_job_index: int = 0

    @property
    def total_jobs(self) -> int:
        return len(self.jobs)

    @property
    def completed_jobs(self) -> int:
        return sum(1 for j in self.jobs if j.status in (JobStatus.COMPLETED, JobStatus.FAILED))

    @property
    def successful_jobs(self) -> int:
        return sum(1 for j in self.jobs if j.status == JobStatus.COMPLETED)

    @property
    def failed_jobs(self) -> int:
        return sum(1 for j in self.jobs if j.status == JobStatus.FAILED)

    @property
    def progress_pct(self) -> float:
        if not self.jobs:
            return 0.0
        completed_pct = (self.completed_jobs / self.total_jobs) * 100
        # Add partial progress from current job
        if self.current_job_index < len(self.jobs):
            current_job = self.jobs[self.current_job_index]
            if current_job.status == JobStatus.PROCESSING:
                completed_pct += (current_job.progress_pct / self.total_jobs)
        return min(completed_pct, 100.0)

    def to_dict(self) -> Dict:
        return {
            "batch_id": self.batch_id,
            "status": self.status.value,
            "total_jobs": self.total_jobs,
            "completed_jobs": self.completed_jobs,
            "successful_jobs": self.successful_jobs,
            "failed_jobs": self.failed_jobs,
            "progress_pct": self.progress_pct,
            "current_job_index": self.current_job_index,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "jobs": [j.to_dict() for j in self.jobs]
        }


class BatchService:
    """Service for managing batch document processing."""

    def __init__(self):
        self.batches: Dict[str, Batch] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch")
        self._progress_callbacks: Dict[str, List[Callable]] = {}
        self._lock = threading.Lock()
        self._processing = False

        # Paths
        self.uploads_path = Path(os.getenv("UPLOADS_PATH", "../app_data/uploads"))
        self.images_path = Path(os.getenv("DATASET_PATH", "../app_data/dataset")) / "images"
        self.labels_path = Path(os.getenv("DATASET_PATH", "../app_data/dataset")) / "labels"

        # Ensure directories exist
        self.uploads_path.mkdir(parents=True, exist_ok=True)
        self.images_path.mkdir(parents=True, exist_ok=True)
        self.labels_path.mkdir(parents=True, exist_ok=True)

        logger.info("BatchService initialized")

    def create_batch(self, files: List[tuple]) -> Batch:
        """
        Create a new batch from uploaded files.

        Args:
            files: List of (filename, file_bytes, content_type) tuples

        Returns:
            Created Batch object
        """
        batch_id = str(uuid.uuid4())
        batch = Batch(batch_id=batch_id)

        for filename, file_bytes, content_type in files:
            job_id = str(uuid.uuid4())

            # Determine file extension
            ext = Path(filename).suffix.lower()
            if not ext:
                ext = ".jpg" if "jpeg" in content_type else ".png"

            # Save uploaded file
            file_path = self.uploads_path / f"{job_id}{ext}"
            with open(file_path, 'wb') as f:
                f.write(file_bytes)

            job = BatchJob(
                job_id=job_id,
                filename=filename,
                file_path=str(file_path)
            )
            batch.jobs.append(job)

        with self._lock:
            self.batches[batch_id] = batch

        logger.info(f"Created batch {batch_id} with {len(batch.jobs)} jobs")
        return batch

    def get_batch(self, batch_id: str) -> Optional[Batch]:
        """Get batch by ID."""
        return self.batches.get(batch_id)

    def list_batches(self) -> List[Dict]:
        """List all batches with summary info."""
        return [b.to_dict() for b in self.batches.values()]

    def register_progress_callback(self, batch_id: str, callback: Callable):
        """Register a callback for batch progress updates."""
        if batch_id not in self._progress_callbacks:
            self._progress_callbacks[batch_id] = []
        self._progress_callbacks[batch_id].append(callback)

    def unregister_progress_callback(self, batch_id: str, callback: Callable):
        """Unregister a progress callback."""
        if batch_id in self._progress_callbacks:
            try:
                self._progress_callbacks[batch_id].remove(callback)
            except ValueError:
                pass

    def _notify_progress(self, batch_id: str, event_type: str, data: Dict):
        """Notify all registered callbacks of progress."""
        callbacks = self._progress_callbacks.get(batch_id, [])
        event = {
            "type": event_type,
            "batch_id": batch_id,
            "timestamp": time.time(),
            **data
        }
        for callback in callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"Error in progress callback: {e}")

    async def start_batch_processing(self, batch_id: str) -> bool:
        """
        Start processing a batch asynchronously.

        Returns True if processing started, False if batch not found or already processing.
        """
        batch = self.batches.get(batch_id)
        if not batch:
            logger.error(f"Batch {batch_id} not found")
            return False

        if batch.status == JobStatus.PROCESSING:
            logger.warning(f"Batch {batch_id} is already processing")
            return False

        # Start processing in background
        loop = asyncio.get_event_loop()
        loop.run_in_executor(self._executor, self._process_batch_sync, batch_id)

        return True

    def _process_batch_sync(self, batch_id: str):
        """Synchronous batch processing (runs in thread pool)."""
        from app.services.vision_provider import get_vision_provider
        from app.routes.analyze import _process_pdf_sync, _process_image_sync, _save_coco_format, MIME_TYPES
        from app.models.schemas import Label, BoundingBox

        batch = self.batches.get(batch_id)
        if not batch:
            return

        batch.status = JobStatus.PROCESSING
        batch.started_at = time.time()

        self._notify_progress(batch_id, "batch_started", {
            "total_jobs": batch.total_jobs
        })

        logger.info(f"Starting batch {batch_id} processing: {batch.total_jobs} jobs")

        vision_service = get_vision_provider()

        for i, job in enumerate(batch.jobs):
            batch.current_job_index = i
            job.status = JobStatus.PROCESSING
            job.started_at = time.time()
            job.progress_pct = 0

            self._notify_progress(batch_id, "job_started", {
                "job_id": job.job_id,
                "job_index": i,
                "filename": job.filename,
                "batch_progress_pct": batch.progress_pct
            })

            logger.info(f"[Batch {batch_id}] Processing job {i+1}/{batch.total_jobs}: {job.filename}")

            try:
                # Determine file type and process
                file_path = Path(job.file_path)
                ext = file_path.suffix.lower()

                with open(file_path, 'rb') as f:
                    file_content = f.read()

                job.progress_pct = 10
                self._notify_progress(batch_id, "job_progress", {
                    "job_id": job.job_id,
                    "progress_pct": job.progress_pct,
                    "stage": "file_loaded"
                })

                # Process file (PDF or image)
                if ext == '.pdf':
                    image_path, img_bytes, mime_type = _process_pdf_sync(file_content, job.job_id)
                elif ext in MIME_TYPES:
                    image_path, img_bytes, mime_type = _process_image_sync(file_content, job.job_id, ext)
                else:
                    raise ValueError(f"Unsupported file type: {ext}")

                job.progress_pct = 20
                self._notify_progress(batch_id, "job_progress", {
                    "job_id": job.job_id,
                    "progress_pct": job.progress_pct,
                    "stage": "file_processed"
                })

                # Analyze with Gemini
                job.progress_pct = 30
                self._notify_progress(batch_id, "job_progress", {
                    "job_id": job.job_id,
                    "progress_pct": job.progress_pct,
                    "stage": "analyzing"
                })

                gemini_result = vision_service.analyze_image_bytes(img_bytes, mime_type)

                job.progress_pct = 90
                self._notify_progress(batch_id, "job_progress", {
                    "job_id": job.job_id,
                    "progress_pct": job.progress_pct,
                    "stage": "analysis_complete"
                })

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
                label_path = self.labels_path / f"{job.job_id}.json"
                _save_coco_format(image_path, labels, str(label_path))

                job.status = JobStatus.COMPLETED
                job.completed_at = time.time()
                job.progress_pct = 100
                job.labels_count = len(labels)
                job.result = {
                    "image_path": image_path,
                    "label_path": str(label_path),
                    "labels_count": len(labels)
                }

                self._notify_progress(batch_id, "job_completed", {
                    "job_id": job.job_id,
                    "job_index": i,
                    "labels_count": len(labels),
                    "duration_sec": job.completed_at - job.started_at,
                    "batch_progress_pct": batch.progress_pct
                })

                logger.info(f"[Batch {batch_id}] Job {i+1} completed: {len(labels)} labels in {job.completed_at - job.started_at:.1f}s")

            except Exception as e:
                job.status = JobStatus.FAILED
                job.completed_at = time.time()
                job.error = str(e)

                self._notify_progress(batch_id, "job_failed", {
                    "job_id": job.job_id,
                    "job_index": i,
                    "error": str(e),
                    "batch_progress_pct": batch.progress_pct
                })

                logger.error(f"[Batch {batch_id}] Job {i+1} failed: {e}")

            # Small delay between jobs to avoid rate limiting
            if i < len(batch.jobs) - 1:
                time.sleep(1)

        # Batch complete
        batch.status = JobStatus.COMPLETED
        batch.completed_at = time.time()

        self._notify_progress(batch_id, "batch_completed", {
            "total_jobs": batch.total_jobs,
            "successful_jobs": batch.successful_jobs,
            "failed_jobs": batch.failed_jobs,
            "duration_sec": batch.completed_at - batch.started_at
        })

        logger.info(f"[Batch {batch_id}] Complete: {batch.successful_jobs}/{batch.total_jobs} successful in {batch.completed_at - batch.started_at:.1f}s")

    def cancel_batch(self, batch_id: str) -> bool:
        """Cancel a batch (only affects pending jobs)."""
        batch = self.batches.get(batch_id)
        if not batch:
            return False

        for job in batch.jobs:
            if job.status == JobStatus.PENDING:
                job.status = JobStatus.CANCELLED

        if batch.status == JobStatus.PENDING:
            batch.status = JobStatus.CANCELLED

        self._notify_progress(batch_id, "batch_cancelled", {})

        return True


# Singleton instance
_batch_service: Optional[BatchService] = None


def get_batch_service() -> BatchService:
    """Get or create the batch service singleton."""
    global _batch_service
    if _batch_service is None:
        _batch_service = BatchService()
    return _batch_service
