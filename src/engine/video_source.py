import cv2
import time
import numpy as np
from typing import Optional, Tuple
import threading
import queue
import logging

logger = logging.getLogger(__name__)

class VideoSource:
    """Abstracts video input with frame buffering."""
    
    def __init__(self, source_path: str, buffer_size: int = 30):
        self.source_path = source_path
        self.cap = cv2.VideoCapture(source_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video source: {source_path}")
            
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps == 0 or np.isnan(self.fps):
            self.fps = 30.0
            
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.frame_queue = queue.Queue(maxsize=buffer_size)
        self.running = False
        self.thread = None
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        logger.info(f"Started video source: {self.source_path} ({self.width}x{self.height} @ {self.fps} FPS)")
        
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()
        self.cap.release()
        
    def _capture_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                # If it's a file, loop it for continuous testing
                if isinstance(self.source_path, str) and not self.source_path.startswith(('rtsp://', 'http://', '/dev/video')):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    logger.warning("Video stream ended or disconnected.")
                    break
                    
            # Drop frames if queue is full to prevent memory unbounded growth
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                    
            self.frame_queue.put(frame)
            
            # Simple rate limiting for file reading to match target FPS
            if isinstance(self.source_path, str) and not self.source_path.startswith(('rtsp://', 'http://')):
                time.sleep(1.0 / self.fps)
                
    def get_frame(self) -> Optional[np.ndarray]:
        try:
            return self.frame_queue.get(timeout=1.0)
        except queue.Empty:
            return None
