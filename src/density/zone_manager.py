import numpy as np
import cv2
from typing import List, Dict, Tuple, NamedTuple
from src.detection.yolo_detector import Detection

class ZoneEvent(NamedTuple):
    zone_id: str
    track_id: int
    event_type: str # "ENTRY" or "EXIT"
    timestamp: float

class Zone:
    def __init__(self, id: str, name: str, polygon: List[Tuple[int, int]]):
        self.id = id
        self.name = name
        self.polygon = np.array(polygon, np.int32)
        # Bounding box for fast pre-check
        self.bbox = cv2.boundingRect(self.polygon) # x, y, w, h
        self.current_occupants = set()
        
    def contains(self, point: Tuple[float, float]) -> bool:
        x, y = point
        bx, by, bw, bh = self.bbox
        if x < bx or x > bx + bw or y < by or y > by + bh:
            return False
            
        # Point polygon test: > 0 means inside
        return cv2.pointPolygonTest(self.polygon, (float(x), float(y)), False) >= 0

class ZoneManager:
    """Manages user-defined zones and detects entry/exit events."""
    
    def __init__(self, zone_configs: List[Dict]):
        self.zones: Dict[str, Zone] = {}
        for config in zone_configs:
            zone = Zone(config["id"], config["name"], config["polygon"])
            self.zones[zone.id] = zone
            
    def update(self, detections: List[Detection], timestamp: float) -> Tuple[Dict[str, int], List[ZoneEvent]]:
        """
        Updates zone occupancies and generates entry/exit events.
        """
        events = []
        current_frame_occupants = {zone_id: set() for zone_id in self.zones}
        
        # Determine which zone each track is in
        for det in detections:
            if det.track_id is None:
                continue
                
            x1, y1, x2, y2 = det.bbox_xyxy
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            
            for zone_id, zone in self.zones.items():
                if zone.contains((cx, cy)):
                    current_frame_occupants[zone_id].add(det.track_id)
                    break # Assign to first matching zone
                    
        # Compare with previous state to find entries and exits
        for zone_id, zone in self.zones.items():
            current_set = current_frame_occupants[zone_id]
            prev_set = zone.current_occupants
            
            # Entries
            for track_id in current_set - prev_set:
                events.append(ZoneEvent(zone_id, track_id, "ENTRY", timestamp))
                
            # Exits
            for track_id in prev_set - current_set:
                events.append(ZoneEvent(zone_id, track_id, "EXIT", timestamp))
                
            zone.current_occupants = current_set
            
        zone_counts = {zone_id: len(zone.current_occupants) for zone_id, zone in self.zones.items()}
        return zone_counts, events
