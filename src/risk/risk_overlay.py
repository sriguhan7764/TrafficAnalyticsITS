import cv2
import numpy as np
from typing import List, Dict
from src.risk.collision_detector import CollisionRiskEvent

class RiskOverlay:
    """Draws risk annotations on the frame."""
    
    def __init__(self):
        self.colors = {
            "NONE": (255, 255, 255),
            "LOW": (0, 255, 255),    # Yellow
            "MEDIUM": (0, 165, 255), # Orange
            "HIGH": (0, 0, 255),     # Red
            "CRITICAL": (255, 0, 255)# Magenta
        }
        # For pulsing effect
        self.frame_count = 0
        
    def draw(self, frame: np.ndarray, events: List[CollisionRiskEvent], trajectories: Dict[int, List[Tuple[float, float, float]]]) -> np.ndarray:
        self.frame_count += 1
        annotated = frame.copy()
        
        for event in events:
            color = self.colors.get(event.risk_level, (255, 255, 255))
            
            # Draw predicted collision point with a pulsing circle
            cx, cy = int(event.collision_point[0]), int(event.collision_point[1])
            radius = int(10 + 5 * np.sin(self.frame_count * 0.5))
            cv2.circle(annotated, (cx, cy), radius, color, 2)
            cv2.circle(annotated, (cx, cy), 2, color, -1)
            
            # Draw warning text
            text = f"TTC: {event.ttc:.1f}s [{event.risk_level}]"
            cv2.putText(annotated, text, (cx + 15, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw trajectories for involved vehicles
            for v_id in [event.vehicle_id_1, event.vehicle_id_2]:
                if v_id in trajectories:
                    pts = [(int(p[0]), int(p[1])) for p in trajectories[v_id]]
                    for i in range(1, len(pts)):
                        # Fading effect based on distance in future
                        alpha = max(0.2, 1.0 - (i / len(pts)))
                        pt1 = pts[i-1]
                        pt2 = pts[i]
                        # OpenCV doesn't natively support alpha line drawing easily without an overlay,
                        # so we draw it solid but thin. To do true alpha, we'd use addWeighted.
                        cv2.line(annotated, pt1, pt2, color, max(1, int(3 * alpha)))
                        
        return annotated
