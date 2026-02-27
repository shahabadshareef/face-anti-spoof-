from fastapi import APIRouter, UploadFile, File, HTTPException
import time

from app.services.antispoof_service import AntiSpoofService
from app.models.schemas import DetectionResponse

router = APIRouter()
service = AntiSpoofService()

@router.post("/detect", response_model=DetectionResponse)
async def detect_image(file: UploadFile = File(...)):
    """Upload an image for anti-spoofing detection"""
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(400, "File must be an image")
    
    # Read file
    contents = await file.read()
    
    # Process
    start_time = time.time()
    result = await service.process_frame(contents)
    processing_time = (time.time() - start_time) * 1000
    
    result["processing_time_ms"] = round(processing_time, 2)
    
    return result

@router.get("/health")
async def health_check():
    """Check if service is running"""
    return {
        "status": "healthy",
        "service": "face-antispoof",
        "models_loaded": service.face_detector is not None
    }