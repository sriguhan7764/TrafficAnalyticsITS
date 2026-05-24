import time
import logging

logger = logging.getLogger(__name__)

class FrameScheduler:
    """Adaptive frame skip controller to maintain real-time performance on edge devices."""
    
    def __init__(self, target_fps: float, max_latency_seconds: float = 0.033):
        self.target_fps = target_fps
        self.max_latency = max_latency_seconds
        
        self.target_frame_time = 1.0 / target_fps
        self.skip_ratio = 0 # 0 = process all, 1 = skip every other, 2 = process 1 skip 2, etc.
        
        self.frames_processed = 0
        self.frames_skipped = 0
        
        # For EMA tracking of pipeline latency
        self.avg_latency = self.target_frame_time
        
    def should_process(self, current_latency: float) -> bool:
        """Determines if the next frame should be processed or skipped."""
        
        # Update EMA latency
        self.avg_latency = 0.8 * self.avg_latency + 0.2 * current_latency
        
        # Dynamically adjust skip ratio
        if self.avg_latency > self.max_latency:
            # We are falling behind, increase skipping
            self.skip_ratio = min(5, self.skip_ratio + 1)
            logger.debug(f"Latency {self.avg_latency*1000:.1f}ms exceeds threshold. Increasing skip ratio to {self.skip_ratio}")
        elif self.avg_latency < self.max_latency * 0.7:
            # We have headroom, decrease skipping
            self.skip_ratio = max(0, self.skip_ratio - 1)
            
        # Determine if we skip this specific frame
        total_frames = self.frames_processed + self.frames_skipped
        
        if self.skip_ratio == 0:
            self.frames_processed += 1
            return True
            
        if total_frames % (self.skip_ratio + 1) == 0:
            self.frames_processed += 1
            return True
        else:
            self.frames_skipped += 1
            return False
