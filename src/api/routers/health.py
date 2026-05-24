import time
from fastapi import APIRouter
from starlette.requests import Request
from src.api.models.schemas import HealthResponse

router = APIRouter(tags=["health"])

START_TIME = time.time()

@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """Health check endpoint returning system status."""
    engine = request.app.state.engine
    
    status = "OK" if engine.video_source.running else "DEGRADED"
    
    return HealthResponse(
        status=status,
        fps=engine.processing_fps,
        latency_ms=engine.latency_ms,
        uptime_seconds=time.time() - START_TIME
    )
