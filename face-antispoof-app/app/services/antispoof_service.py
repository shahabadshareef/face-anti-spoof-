"""Wrapper for your existing demo2.py functionality"""
import cv2
import numpy as np
from pathlib import Path
import sys
import time
from collections import deque

# Add the project root to path to import src modules
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

from src.inference import (
    load_model, infer, process_with_logits, crop,
    get_cpu_info, get_gpu_info
)
from src.detection import load_detector, detect

class AntiSpoofService:
    def __init__(self):
        """Initialize models once (singleton pattern)"""
        models_dir = project_root / "models"
        
        print("📦 Loading models...")
        
        # Load models
        self.face_detector = load_detector(
            str(models_dir / "detector_quantized.onnx"), 
            (320, 320)
        )
        self.liveness_session, self.input_name = load_model(
            str(models_dir / "best_model_quantized.onnx")
        )
        
        # Settings
        self.model_img_size = 128
        self.bbox_expansion = 1.5
        self.threshold = 0.5
        p = max(1e-6, min(1 - 1e-6, self.threshold))
        self.logit_threshold = np.log(p / (1 - p))
        
        # Smoothing
        self.prediction_history = deque(maxlen=5)
        
        print("✅ Anti-spoof service initialized")
    
    async def process_frame(self, frame_bytes: bytes) -> dict:
        """Process a single frame and return detection results"""
        # Convert bytes to numpy array
        nparr = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return {"error": "Invalid image data"}
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        faces = detect(frame_rgb, self.face_detector, margin=5)
        
        results = []
        if faces:
            face_crops = []
            valid_faces = []
            
            for face in faces:
                bbox = face["bbox"]
                x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
                try:
                    face_crop = crop(
                        frame_rgb, 
                        (x, y, x + w, y + h), 
                        self.bbox_expansion
                    )
                    face_crops.append(face_crop)
                    valid_faces.append((int(x), int(y), int(w), int(h)))
                except Exception:
                    continue
            
            if face_crops:
                predictions = infer(
                    face_crops, 
                    self.liveness_session, 
                    self.input_name, 
                    self.model_img_size
                )
                
                for (x, y, w, h), pred in zip(valid_faces, predictions):
                    result = process_with_logits(pred, self.logit_threshold)
                    
                    # Apply smoothing
                    self.prediction_history.append(result["is_real"])
                    
                    if len(self.prediction_history) == self.prediction_history.maxlen:
                        real_count = sum(self.prediction_history)
                        smoothed_real = real_count > (self.prediction_history.maxlen // 2)
                        confidence = real_count / self.prediction_history.maxlen
                    else:
                        smoothed_real = result["is_real"]
                        confidence = 1.0 if result["is_real"] else 0.0
                    
                    results.append({
                        "bbox": {"x": x, "y": y, "width": w, "height": h},
                        "is_real": smoothed_real,
                        "status": "REAL" if smoothed_real else "SPOOF",
                        "logit_diff": float(result["logit_diff"]),
                        "confidence": float(confidence)
                    })
        
        return {
            "faces": results,
            "face_count": len(results),
            "timestamp": time.time()
        }