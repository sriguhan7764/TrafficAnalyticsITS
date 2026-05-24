import numpy as np
from typing import List, Tuple
from src.detection.tracker import Tracklet

class TrajectoryPredictor:
    """Predicts future positions of a track based on constant velocity model."""
    
    def __init__(self, fps: float, horizon_seconds: float = 3.0):
        self.fps = fps
        self.horizon_frames = int(fps * horizon_seconds)
        
    def predict(self, track: Tracklet) -> List[Tuple[float, float, float]]:
        """
        Returns a list of predicted positions (x, y, timestamp_offset).
        """
        predictions = []
        if len(track.history) < 2:
            return predictions
            
        # Get current state
        state = track.get_state()
        cx = (state[0] + state[2]) / 2
        cy = (state[1] + state[3]) / 2
        
        # Get velocity from Kalman filter
        vx, vy = track.get_velocity()
        
        # Predict forward
        for i in range(1, self.horizon_frames + 1):
            px = cx + vx * i
            py = cy + vy * i
            time_offset = i / self.fps
            predictions.append((px, py, time_offset))
            
        return predictions
