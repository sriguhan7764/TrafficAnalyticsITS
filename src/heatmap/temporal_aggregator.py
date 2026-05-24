import collections
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass

@dataclass
class ZoneTrend:
    mean_density: float
    peak_density: float
    is_increasing: bool
    congestion_onset: bool
    congestion_clearance: bool

class TemporalAggregator:
    """Aggregates zone densities over time to find trends."""
    
    def __init__(self, window_seconds: int = 60, sample_rate_hz: float = 1.0, onset_threshold: float = 0.7):
        self.window_size = int(window_seconds * sample_rate_hz)
        self.onset_threshold = onset_threshold
        
        # Store histories per zone. values are floats [0.0, 1.0] (occupancy ratio or similar)
        self.zone_histories: Dict[str, collections.deque] = collections.defaultdict(
            lambda: collections.deque(maxlen=self.window_size)
        )
        
        self.previous_states: Dict[str, bool] = collections.defaultdict(lambda: False)

    def update(self, zone_densities: Dict[str, float]) -> Dict[str, ZoneTrend]:
        """Updates histories and returns trends for all zones."""
        trends = {}
        
        for zone_id, density in zone_densities.items():
            history = self.zone_histories[zone_id]
            history.append(density)
            
            if len(history) < 2:
                trends[zone_id] = ZoneTrend(density, density, False, False, False)
                continue
                
            arr = np.array(history)
            mean_density = float(np.mean(arr))
            peak_density = float(np.max(arr))
            
            # Simple trend: compare first half to second half
            mid = len(arr) // 2
            first_half = np.mean(arr[:mid])
            second_half = np.mean(arr[mid:])
            is_increasing = second_half > first_half + 0.05
            
            # Congestion onset detection
            # If recent mean is above threshold but it wasn't before
            currently_congested = second_half > self.onset_threshold
            was_congested = self.previous_states[zone_id]
            
            onset = currently_congested and not was_congested
            clearance = not currently_congested and was_congested
            
            self.previous_states[zone_id] = currently_congested
            
            trends[zone_id] = ZoneTrend(
                mean_density=mean_density,
                peak_density=peak_density,
                is_increasing=is_increasing,
                congestion_onset=onset,
                congestion_clearance=clearance
            )
            
        return trends
