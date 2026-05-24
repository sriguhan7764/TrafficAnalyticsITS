import yaml
import asyncio
import threading
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.engine.video_source import VideoSource
from src.engine.frame_processor import FrameProcessor
from src.optimization.frame_scheduler import FrameScheduler

from src.api.routers import stream, analytics, health

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global state
engine_thread = None
is_shutting_down = False

def run_engine(processor: FrameProcessor, scheduler: FrameScheduler):
    """Background thread running the computer vision pipeline."""
    global is_shutting_down
    logger.info("Starting Video Processing Engine Thread")
    
    while not is_shutting_down:
        if not processor.video_source.running:
            break
            
        # Adaptive scheduling
        if scheduler.should_process(processor.latency_ms / 1000.0):
            success = processor.process_frame()
            if not success:
                # Video ended or error
                time.sleep(0.1)
        else:
            # Skip frame to maintain real-time performance
            processor.video_source.get_frame() # Drain queue
            
    logger.info("Video Processing Engine Thread stopped.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load config
    with open("config/settings.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    # Start video source (use a synthetic generator video path or webcam)
    # For now, let's assume we have a dummy path. If you run the generator script, point it there.
    # In a real scenario, this would be an RTSP stream.
    video_path = config.get("video_source", "traffic_test.mp4")
    
    try:
        video_source = VideoSource(video_path)
        video_source.start()
        
        processor = FrameProcessor(config, video_source)
        scheduler = FrameScheduler(target_fps=config['engine']['target_fps'])
        
        app.state.engine = processor
        app.state.config = config
        
        global engine_thread
        engine_thread = threading.Thread(target=run_engine, args=(processor, scheduler), daemon=True)
        engine_thread.start()
        
    except Exception as e:
        logger.error(f"Failed to initialize engine: {e}")
        # We might still want the API to start, just degraded
        pass
        
    yield
    
    # Shutdown
    global is_shutting_down
    is_shutting_down = True
    if app.state.engine and app.state.engine.video_source:
        app.state.engine.video_source.stop()
    if engine_thread:
        engine_thread.join(timeout=2.0)
        
app = FastAPI(title="TrafficAnalyticsITS API", version="0.1.0", lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(stream.router)
app.include_router(analytics.router)
app.include_router(health.router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)
