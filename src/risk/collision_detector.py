import math
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
from src.detection.tracker import Tracklet
from src.risk.trajectory_predictor import TrajectoryPredictor

@dataclass
class CollisionRiskEvent:
    vehicle_id_1: int
    vehicle_id_2: int
    ttc: float # Time to collision (seconds)
    risk_level: str # NONE, LOW, MEDIUM, HIGH, CRITICAL
    collision_point: Tuple[float, float] # (x, y)
    timestamp: float

class CollisionDetector:
    """Detects potential collisions based on predicted trajectories."""
    
    def __init__(self, predictor: TrajectoryPredictor, config: Dict):
        self.predictor = predictor
        self.ttc_low = config.get('ttc_threshold_low', 5.0)
        self.ttc_medium = config.get('ttc_threshold_medium', 3.0)
        self.ttc_high = config.get('ttc_threshold_high', 1.5)
        self.ttc_critical = config.get('ttc_threshold_critical', 0.5)
        self.proximity_threshold = config.get('proximity_threshold', 50.0)
        
    def detect(self, tracks: List[Tracklet], timestamp: float) -> List[CollisionRiskEvent]:
        events = []
        n = len(tracks)
        
        if n < 2:
            return events
            
        # Pre-compute trajectories
        trajectories = {track.id: self.predictor.predict(track) for track in tracks}
        
        for i in range(n):
            for j in range(i + 1, n):
                t1 = tracks[i]
                t2 = tracks[j]
                
                traj1 = trajectories[t1.id]
                traj2 = trajectories[t2.id]
                
                if not traj1 or not traj2:
                    continue
                    
                # Find minimum distance between trajectories at each time step
                min_dist = float('inf')
                collision_idx = -1
                
                # Assume trajectories are same length and aligned in time
                length = min(len(traj1), len(traj2))
                for k in range(length):
                    p1 = traj1[k]
                    p2 = traj2[k]
                    
                    dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                    if dist < min_dist:
                        min_dist = dist
                        if min_dist < self.proximity_threshold:
                            collision_idx = k
                            break # Found a potential collision point
                            
                if collision_idx != -1:
                    ttc = traj1[collision_idx][2] # time offset
                    
                    # Classify risk
                    risk_level = "NONE"
                    if ttc <= self.ttc_critical:
                        risk_level = "CRITICAL"
                    elif ttc <= self.ttc_high:
                        risk_level = "HIGH"
                    elif ttc <= self.ttc_medium:
                        risk_level = "MEDIUM"
                    elif ttc <= self.ttc_low:
                        risk_level = "LOW"
                        
                    if risk_level != "NONE":
                        # Estimate midpoint as collision point
                        p1 = traj1[collision_idx]
                        p2 = traj2[collision_idx]
                        cp = ((p1[0] + p2[0])/2, (p1[1] + p2[1])/2)
                        
                        events.append(CollisionRiskEvent(
                            vehicle_id_1=t1.id,
                            vehicle_id_2=t2.id,
                            ttc=ttc,
                            risk_level=risk_level,
                            collision_point=cp,
                            timestamp=timestamp
                        ))
                        
        return events
