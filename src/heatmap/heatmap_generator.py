import numpy as np
import cv2
from typing import List, Tuple
import collections
from src.detection.yolo_detector import Detection

class HeatmapGenerator:
    """Generates congestion heatmaps using 2D KDE approximation via Gaussian Blur."""
    
    def __init__(self, frame_width: int, frame_height: int, window_frames: int = 300, kernel_size: int = 51, alpha: float = 0.5):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.window_frames = window_frames
        self.kernel_size = kernel_size
        if self.kernel_size % 2 == 0:
            self.kernel_size += 1
        self.alpha = alpha
        
        # Circular buffer of centroid maps
        self.history = collections.deque(maxlen=window_frames)
        self.aggregate_map = np.zeros((frame_height, frame_width), dtype=np.float32)
        
    def update(self, detections: List[Detection]):
        """Adds current frame detections to history."""
        current_map = np.zeros((self.frame_height, self.frame_width), dtype=np.float32)
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            # Add weight
            if 0 <= cx < self.frame_width and 0 <= cy < self.frame_height:
                current_map[cy, cx] += 1.0
                
        # If queue is full, subtract the oldest frame
        if len(self.history) == self.window_frames:
            oldest = self.history.popleft()
            self.aggregate_map -= oldest
            
        self.history.append(current_map)
        self.aggregate_map += current_map
        
    def generate_heatmap(self) -> np.ndarray:
        """Returns normalized, colorized heatmap."""
        # Apply Gaussian Blur to approximate KDE
        blurred = cv2.GaussianBlur(self.aggregate_map, (self.kernel_size, self.kernel_size), 0)
        
        # Normalize to 0-255
        max_val = np.max(blurred)
        if max_val > 0:
            normalized = (blurred / max_val * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(blurred, dtype=np.uint8)
            
        # Apply colormap (JET goes blue -> red)
        colorized = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        
        # Make regions with 0 density black/transparent
        mask = normalized < 5
        colorized[mask] = [0, 0, 0]
        
        return colorized
        
    def blend(self, frame: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
        """Blends heatmap with original frame."""
        # Create a mask of where heatmap is not completely empty
        heatmap_gray = cv2.cvtColor(heatmap, cv2.COLOR_BGR2GRAY)
        mask = heatmap_gray > 0
        
        blended = frame.copy()
        
        # Only blend where heatmap has data
        blended[mask] = cv2.addWeighted(frame[mask], 1 - self.alpha, heatmap[mask], self.alpha, 0)
        
        return blended
