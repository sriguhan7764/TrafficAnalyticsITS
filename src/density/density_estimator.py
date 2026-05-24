import numpy as np
from typing import List, Tuple
from dataclasses import dataclass
from src.detection.yolo_detector import Detection

@dataclass
class DensityMap:
    cell_counts: np.ndarray # 2D array of counts
    normalized_density: np.ndarray # 2D array [0, 1]
    occupancy_ratio: float # Overall occupancy [0, 1]

class DensityEstimator:
    """Estimates vehicle density over a grid using Exponential Moving Average."""
    
    def __init__(self, frame_width: int, frame_height: int, grid_size_x: int, grid_size_y: int, ema_alpha: float = 0.1):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.grid_size_x = grid_size_x
        self.grid_size_y = grid_size_y
        self.ema_alpha = ema_alpha
        
        self.cell_width = frame_width / grid_size_x
        self.cell_height = frame_height / grid_size_y
        
        self.smoothed_counts = np.zeros((grid_size_y, grid_size_x), dtype=np.float32)

    def estimate(self, detections: List[Detection]) -> DensityMap:
        """Calculates density for the current frame and applies EMA."""
        current_counts = np.zeros((self.grid_size_y, self.grid_size_x), dtype=np.float32)
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            
            # Find grid cell
            cell_x = int(cx / self.cell_width)
            cell_y = int(cy / self.cell_height)
            
            # Bound check
            cell_x = max(0, min(self.grid_size_x - 1, cell_x))
            cell_y = max(0, min(self.grid_size_y - 1, cell_y))
            
            current_counts[cell_y, cell_x] += 1
            
        # Apply EMA
        self.smoothed_counts = (self.ema_alpha * current_counts) + ((1 - self.ema_alpha) * self.smoothed_counts)
        
        # Max capacity per cell depends on real-world dimensions, assume 5 for normalization
        MAX_CAPACITY = 5.0
        normalized = np.clip(self.smoothed_counts / MAX_CAPACITY, 0.0, 1.0)
        
        total_cells = self.grid_size_x * self.grid_size_y
        occupied_cells = np.sum(normalized > 0.2)
        occupancy_ratio = float(occupied_cells) / total_cells
        
        return DensityMap(
            cell_counts=self.smoothed_counts.copy(),
            normalized_density=normalized,
            occupancy_ratio=occupancy_ratio
        )
