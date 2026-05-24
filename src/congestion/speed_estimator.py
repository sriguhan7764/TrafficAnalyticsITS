import cv2
import numpy as np
from typing import Dict, List, Tuple
from src.detection.tracker import Tracklet

class SpeedEstimator:
    """Estimates speed based on perspective transform of bounding box displacements."""
    
    def __init__(self, fps: float):
        self.fps = fps
        self.M = None
        self.pixels_per_meter = 1.0 # Fallback
        
    def calibrate_perspective(self, src_points: List[Tuple[int, int]], dst_points: List[Tuple[float, float]]):
        """
        Calibrates perspective transform from 4 points on image to 4 points in real world (meters).
        src_points: [(x, y), ...] in pixels
        dst_points: [(x, y), ...] in meters
        """
        if len(src_points) != 4 or len(dst_points) != 4:
            raise ValueError("Exactly 4 points are required for perspective calibration.")
            
        src = np.array(src_points, dtype=np.float32)
        dst = np.array(dst_points, dtype=np.float32)
        
        self.M = cv2.getPerspectiveTransform(src, dst)
        
    def estimate_speed(self, track: Tracklet) -> float:
        """
        Estimates speed of a track in km/h.
        """
        if len(track.history) < 2:
            return 0.0
            
        # Use Kalman filter velocity estimate (pixels/frame)
        dx_px, dy_px = track.get_velocity()
        
        if self.M is not None:
            # Transform velocity to real-world coordinates
            # This is an approximation. A more accurate way is to transform 
            # the last two positions and compute the distance.
            p1 = np.array([[[track.history[-2][0], track.history[-2][1]]]], dtype=np.float32)
            p2 = np.array([[[track.history[-1][0], track.history[-1][1]]]], dtype=np.float32)
            
            p1_real = cv2.perspectiveTransform(p1, self.M)[0][0]
            p2_real = cv2.perspectiveTransform(p2, self.M)[0][0]
            
            dist_meters = np.linalg.norm(p2_real - p1_real)
            speed_mps = dist_meters * self.fps
        else:
            # Fallback: simple pixel displacement
            dist_px = np.sqrt(dx_px**2 + dy_px**2)
            speed_mps = (dist_px * self.fps) / self.pixels_per_meter
            
        # Convert m/s to km/h
        return speed_mps * 3.6
        
    def compute_zone_stats(self, tracks_in_zone: List[Tracklet]) -> Tuple[float, float]:
        """Returns (average_speed, speed_variance) for vehicles in a zone."""
        if not tracks_in_zone:
            return 0.0, 0.0
            
        speeds = [self.estimate_speed(t) for t in tracks_in_zone]
        return float(np.mean(speeds)), float(np.var(speeds))
