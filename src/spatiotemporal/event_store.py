import collections
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

@dataclass
class Event:
    type: str # "DETECTION", "ZONE", "CONGESTION", "RISK"
    timestamp: float = field(default_factory=time.time)
    data: Dict[str, Any] = field(default_factory=dict)

class EventStore:
    """In-memory time-series store for all system events."""
    
    def __init__(self, max_history: int = 10000):
        self.max_history = max_history
        self.events: collections.deque = collections.deque(maxlen=max_history)
        
    def add(self, event_type: str, data: Dict[str, Any], timestamp: Optional[float] = None):
        if timestamp is None:
            timestamp = time.time()
        self.events.append(Event(type=event_type, timestamp=timestamp, data=data))
        
    def query(self, 
              event_type: Optional[str] = None, 
              start_time: Optional[float] = None, 
              end_time: Optional[float] = None,
              zone_id: Optional[str] = None) -> List[Event]:
        """Queries events based on filters."""
        results = []
        # Since events are appended chronologically, we could optimize this with binary search
        # but a simple scan is fine for max_history = 10k
        for event in self.events:
            if start_time is not None and event.timestamp < start_time:
                continue
            if end_time is not None and event.timestamp > end_time:
                continue
            if event_type is not None and event.type != event_type:
                continue
            if zone_id is not None and event.data.get("zone_id") != zone_id:
                continue
                
            results.append(event)
            
        return results
