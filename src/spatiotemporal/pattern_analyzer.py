from typing import List, Dict, Any
from collections import Counter
from dataclasses import dataclass
from src.spatiotemporal.event_store import EventStore

@dataclass
class PatternReport:
    peak_congestion_zones: List[str]
    near_miss_hotspots: List[str]
    recurring_bottlenecks: List[str]

class PatternAnalyzer:
    """Analyzes event store to find recurring spatiotemporal patterns."""
    
    def __init__(self, event_store: EventStore):
        self.store = event_store
        
    def analyze(self, time_window_seconds: float = 3600.0) -> PatternReport:
        """Analyzes events over the specified past time window."""
        import time
        now = time.time()
        start_time = now - time_window_seconds
        
        # 1. Analyze Congestion Patterns
        congestion_events = self.store.query(event_type="CONGESTION", start_time=start_time)
        severe_zones = []
        for ev in congestion_events:
            if ev.data.get("level") == "SEVERE":
                severe_zones.append(ev.data.get("zone_id"))
                
        zone_counts = Counter(severe_zones)
        peak_congestion_zones = [z for z, _ in zone_counts.most_common(3)]
        
        # Determine recurring bottlenecks (zones that frequently transition to congested)
        onset_events = self.store.query(event_type="CONGESTION_ONSET", start_time=start_time)
        onset_counts = Counter([ev.data.get("zone_id") for ev in onset_events])
        recurring_bottlenecks = [z for z, c in onset_counts.most_common(3) if c > 2]
        
        # 2. Analyze Collision Risks (Near-miss hotspots)
        risk_events = self.store.query(event_type="RISK", start_time=start_time)
        high_risk_points = []
        for ev in risk_events:
            if ev.data.get("risk_level") in ["HIGH", "CRITICAL"]:
                # Quantize coordinates to find hotspots
                cp = ev.data.get("collision_point")
                if cp:
                    # Grid rounding to 100x100 pixel buckets
                    qx, qy = int(cp[0] // 100 * 100), int(cp[1] // 100 * 100)
                    high_risk_points.append(f"{qx},{qy}")
                    
        hotspot_counts = Counter(high_risk_points)
        near_miss_hotspots = [p for p, _ in hotspot_counts.most_common(3)]
        
        return PatternReport(
            peak_congestion_zones=peak_congestion_zones,
            near_miss_hotspots=near_miss_hotspots,
            recurring_bottlenecks=recurring_bottlenecks
        )
