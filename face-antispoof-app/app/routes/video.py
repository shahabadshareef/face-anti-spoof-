from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import asyncio
import base64
import time

from app.services.antispoof_service import AntiSpoofService

router = APIRouter()
service = AntiSpoofService()

@router.websocket("/ws/video")
async def websocket_video(websocket: WebSocket):
    await websocket.accept()
    print("✅ WebSocket connected")
    
    try:
        while True:
            # Receive frame from client (base64 encoded)
            data = await websocket.receive_text()
            
            # Decode base64 to bytes
            if data.startswith('data:image/jpeg;base64,'):
                data = data.replace('data:image/jpeg;base64,', '')
            
            frame_bytes = base64.b64decode(data)
            
            # Process frame
            start_time = time.time()
            result = await service.process_frame(frame_bytes)
            processing_time = (time.time() - start_time) * 1000
            
            # Add processing time
            result["processing_time_ms"] = round(processing_time, 2)
            
            # Send results back
            await websocket.send_json(result)
            
            # Small delay to control frame rate
            await asyncio.sleep(0.03)  # ~30 fps
            
    except WebSocketDisconnect:
        print("❌ WebSocket disconnected")
    except Exception as e:
        print(f"Error: {e}")
        await websocket.close()