from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.routes import video, detection

# Create FastAPI app
app = FastAPI(
    title="Face Anti-Spoofing API",
    description="Real-time face liveness detection with gaze tracking",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(video.router, prefix="/api", tags=["Video"])
app.include_router(detection.router, prefix="/api", tags=["Detection"])

# Serve static files (frontend)
static_dir = Path(__file__).parent / "static"
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

@app.on_event("startup")
async def startup_event():
    print("🚀 FastAPI server starting...")
    print(f"📚 Docs available at: http://localhost:8000/docs")
    print(f"🔌 WebSocket endpoint: ws://localhost:8000/api/ws/video")

@app.get("/api/info")
async def get_info():
    """Get system information"""
    from src.inference import get_cpu_info, get_gpu_info
    return {
        "cpu": get_cpu_info(),
        "gpu": get_gpu_info(),
        "status": "ready"
    }