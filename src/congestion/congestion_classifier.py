from typing import Dict, List, Tuple
from dataclasses import dataclass

@dataclass
class CongestionState:
    level: str # FREE_FLOW, MODERATE, CONGESTED, SEVERE
    index: float # 0-100 score
    avg_speed: float

class CongestionClassifier:
    """Classifies zone congestion based on density and average speed."""
    
    def __init__(self, thresholds: Dict[str, float], hysteresis_margin: float = 5.0):
        self.threshold_moderate = thresholds.get('threshold_moderate', 40.0)
        self.threshold_congested = thresholds.get('threshold_congested', 70.0)
        self.threshold_severe = thresholds.get('threshold_severe', 90.0)
        self.hysteresis_margin = hysteresis_margin
        
        self.current_states: Dict[str, str] = {}
        
    def compute_index(self, density_ratio: float, avg_speed: float, free_flow_speed: float = 60.0) -> float:
        """
        Computes Congestion Index (0-100).
        High density + low speed = high congestion (near 100).
        """
        # Normalize inputs
        d = min(1.0, max(0.0, density_ratio))
        
        # Speed factor: 1.0 when stopped, 0.0 when at free flow speed
        s = 1.0 - min(1.0, max(0.0, avg_speed / free_flow_speed))
        
        # Combined index (weighted average, bias towards speed if moving, density if stopped)
        index = (0.4 * d + 0.6 * s) * 100.0
        return min(100.0, max(0.0, index))
        
    def classify(self, zone_id: str, density_ratio: float, avg_speed: float) -> CongestionState:
        index = self.compute_index(density_ratio, avg_speed)
        
        current_level = self.current_states.get(zone_id, "FREE_FLOW")
        
        # Apply hysteresis to prevent rapid oscillation
        new_level = current_level
        
        if current_level == "FREE_FLOW":
            if index > self.threshold_moderate: new_level = "MODERATE"
        elif current_level == "MODERATE":
            if index < (self.threshold_moderate - self.hysteresis_margin): new_level = "FREE_FLOW"
            elif index > self.threshold_congested: new_level = "CONGESTED"
        elif current_level == "CONGESTED":
            if index < (self.threshold_congested - self.hysteresis_margin): new_level = "MODERATE"
            elif index > self.threshold_severe: new_level = "SEVERE"
        elif current_level == "SEVERE":
            if index < (self.threshold_severe - self.hysteresis_margin): new_level = "CONGESTED"
            
        self.current_states[zone_id] = new_level
        
        return CongestionState(
            level=new_level,
            index=index,
            avg_speed=avg_speed
        )
