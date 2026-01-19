from pydantic import BaseModel
from typing import Optional, List, Dict, Any


class GPUTelemetry(BaseModel):
    gpu_id: int
    name: str
    load_pct: float
    memory_used_mb: float
    memory_total_mb: float
    temp_c: float
    power_watts: float
    power_limit_watts: Optional[float] = None


class AnalyzeRequest(BaseModel):
    pass  # File upload handled via multipart/form-data


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class Label(BaseModel):
    text: str
    bbox: BoundingBox
    tag: str


class AnalyzeResponse(BaseModel):
    success: bool
    message: str
    labels: List[Label]
    image_path: Optional[str] = None
    label_path: Optional[str] = None


class TrainingStartRequest(BaseModel):
    learning_rate: float = 5e-5
    batch_size: int = 4
    epochs: int = 3
    warmup_steps: int = 100


class TrainingStartResponse(BaseModel):
    success: bool
    message: str
    training_id: Optional[str] = None


class TrainingMetrics(BaseModel):
    epoch: int
    step: int
    loss: float
    learning_rate: Optional[float] = None
