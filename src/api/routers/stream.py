import cv2
import json
import asyncio
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from starlette.requests import Request
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/stream", tags=["stream"])

# We will inject the engine via request.app.state in main.py
def get_engine(request: Request):
    return request.app.state.engine

async def video_generator(engine):
    """Generates MJPEG stream from the engine's annotated frames."""
    while True:
        if engine.current_annotated_frame is not None:
            ret, buffer = cv2.imencode('.jpg', engine.current_annotated_frame)
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # Avoid pegging CPU if frame is not ready
        await asyncio.sleep(0.03)

@router.get("/video")
async def stream_video(request: Request):
    """MJPEG stream of annotated frames."""
    engine = get_engine(request)
    return StreamingResponse(video_generator(engine), media_type="multipart/x-mixed-replace; boundary=frame")

async def event_generator(engine):
    """Generates SSE stream of real-time events."""
    last_idx = len(engine.event_store.events)
    while True:
        current_len = len(engine.event_store.events)
        if current_len > last_idx:
            # We have new events
            for i in range(last_idx, current_len):
                event = engine.event_store.events[i]
                data = json.dumps({
                    "type": event.type,
                    "timestamp": event.timestamp,
                    "data": event.data
                })
                yield f"data: {data}\n\n"
            last_idx = current_len
            
        await asyncio.sleep(0.1)

@router.get("/events")
async def stream_events(request: Request):
    """SSE stream of real-time events as JSON."""
    engine = get_engine(request)
    return StreamingResponse(event_generator(engine), media_type="text/event-stream")
