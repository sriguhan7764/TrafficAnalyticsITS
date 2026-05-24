import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
from src.detection.yolo_detector import Detection
from src.density.zone_manager import Zone
from src.risk.collision_detector import CollisionRiskEvent
from src.heatmap.heatmap_generator import HeatmapGenerator
from src.risk.risk_overlay import RiskOverlay

class Annotator:
    """Draws all analytics on the frame."""
    
    def __init__(self, zones: Dict[str, Zone]):
        self.zones = zones
        self.risk_overlay = RiskOverlay()
        
    def draw(self, 
             frame: np.ndarray, 
             detections: List[Detection], 
             zone_states: Dict[str, Any], 
             risk_events: List[CollisionRiskEvent],
             trajectories: Dict[int, List[Tuple[float, float, float]]],
             heatmap_generator: HeatmapGenerator,
             fps: float,
             latency_ms: float) -> np.ndarray:
             
        # 1. Blend Heatmap
        heatmap = heatmap_generator.generate_heatmap()
        annotated = heatmap_generator.blend(frame, heatmap)
        
        # 2. Draw Zones
        for zone_id, zone in self.zones.items():
            state = zone_states.get(zone_id)
            if state:
                color = (0, 255, 0) # Free flow
                if state.level == "MODERATE": color = (0, 255, 255)
                elif state.level == "CONGESTED": color = (0, 165, 255)
                elif state.level == "SEVERE": color = (0, 0, 255)
            else:
                color = (200, 200, 200)
                
            cv2.polylines(annotated, [zone.polygon], True, color, 2)
            
            # Zone info overlay
            if state:
                text = f"{zone.name}: {state.level} ({state.avg_speed:.1f} km/h)"
                x, y = zone.polygon[0]
                cv2.putText(annotated, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
        # 3. Draw Detections
        for det in detections:
            x1, y1, x2, y2 = map(int, det.bbox_xyxy)
            color = (255, 255, 255) # Default
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
            
            label = f"{det.class_name}"
            if det.track_id is not None:
                label += f" #{det.track_id}"
                
            cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
        # 4. Draw Collision Risks
        annotated = self.risk_overlay.draw(annotated, risk_events, trajectories)
        
        # 5. Draw global stats
        cv2.rectangle(annotated, (10, 10), (250, 70), (0, 0, 0), -1)
        cv2.putText(annotated, f"FPS: {fps:.1f}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(annotated, f"Latency: {latency_ms:.1f} ms", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return annotated
