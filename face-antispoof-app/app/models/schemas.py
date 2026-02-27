"""Pydantic models for request/response validation."""

from pydantic import BaseModel
from typing import List, Optional

class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int

class FaceDetectionResult(BaseModel):
    bbox: BoundingBox
    is_real: bool
    status: str
    logit_diff: float
    confidence: float

class DetectionResponse(BaseModel):
    faces: List[FaceDetectionResult]
    face_count: int
    timestamp: float
    processing_time_ms: Optional[float] = None