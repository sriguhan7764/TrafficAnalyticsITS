import base64
import cv2
from fastapi import APIRouter
from starlette.requests import Request
from typing import List, Dict

from src.api.models.schemas import CongestionStateSchema, CollisionRiskSchema, ZoneConfigSchema

router = APIRouter(tags=["analytics"])

def get_engine(request: Request):
    return request.app.state.engine

@router.get("/heatmap/current")
async def get_current_heatmap(request: Request):
    """Returns the current aggregate heatmap as base64 PNG."""
    engine = get_engine(request)
    heatmap = engine.heatmap_generator.generate_heatmap()
    
    ret, buffer = cv2.imencode('.png', heatmap)
    if not ret:
        return {"error": "Failed to encode heatmap"}
        
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return {"image_base64": b64_str}

@router.get("/congestion/zones", response_model=List[CongestionStateSchema])
async def get_zone_congestion(request: Request):
    """Returns current congestion state per zone."""
    engine = get_engine(request)
    # Re-calculate or pull from engine's last processed state
    # For simplicity, we query the latest CONGESTION_ONSET or just ask the classifier directly
    # In a full system, engine would expose its `zone_states` dict.
    # Since we are pulling live, we'll construct it from current occupancies
    
    zone_counts = {zid: len(z.current_occupants) for zid, z in engine.zone_manager.zones.items()}
    states = []
    
    for zone_id, count in zone_counts.items():
        tracks_in_zone = [t for t in engine.tracker.tracks if t.id in engine.zone_manager.zones[zone_id].current_occupants]
        avg_speed, _ = engine.speed_estimator.compute_zone_stats(tracks_in_zone)
        density_ratio = count / 20.0
        state = engine.congestion_classifier.classify(zone_id, density_ratio, avg_speed)
        
        states.append(CongestionStateSchema(
            zone_id=zone_id,
            level=state.level,
            index=state.index,
            avg_speed=state.avg_speed
        ))
        
    return states

@router.get("/risk/active", response_model=List[CollisionRiskSchema])
async def get_active_risks(request: Request):
    """Returns currently active collision risks."""
    engine = get_engine(request)
    # Get risks from the last second from event store
    import time
    recent_risks = engine.event_store.query(event_type="RISK", start_time=time.time() - 1.0)
    
    res = []
    for r in recent_risks:
        res.append(CollisionRiskSchema(
            vehicle_id_1=r.data["vehicle_id_1"],
            vehicle_id_2=r.data["vehicle_id_2"],
            ttc=r.data["ttc"],
            risk_level=r.data["risk_level"],
            collision_point=r.data["collision_point"],
            timestamp=r.timestamp
        ))
    return res

@router.post("/config/zones")
async def upload_zones(request: Request, zones: List[ZoneConfigSchema]):
    """Upload new zone polygon definitions."""
    engine = get_engine(request)
    
    zone_configs = []
    for z in zones:
        zone_configs.append({
            "id": z.id,
            "name": z.name,
            "polygon": z.polygon
        })
        
    # Re-initialize zone manager
    from src.density.zone_manager import ZoneManager
    engine.zone_manager = ZoneManager(zone_configs)
    
    return {"status": "success", "message": f"Updated {len(zones)} zones."}
