from pydantic import BaseModel
from typing import List, Dict, Optional, Tuple

class PointSchema(BaseModel):
    x: float
    y: float
    
class ZoneConfigSchema(BaseModel):
    id: str
    name: str
    polygon: List[Tuple[int, int]]
    
class CongestionStateSchema(BaseModel):
    zone_id: str
    level: str
    index: float
    avg_speed: float

class CollisionRiskSchema(BaseModel):
    vehicle_id_1: int
    vehicle_id_2: int
    ttc: float
    risk_level: str
    collision_point: Tuple[float, float]
    timestamp: float

class HealthResponse(BaseModel):
    status: str
    fps: float
    latency_ms: float
    uptime_seconds: float
