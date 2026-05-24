import pytest
from src.risk.trajectory_predictor import TrajectoryPredictor
from src.risk.collision_detector import CollisionDetector
from src.detection.tracker import Tracklet
from src.detection.yolo_detector import Detection

def test_collision_detection():
    # Setup
    predictor = TrajectoryPredictor(fps=10.0, horizon_seconds=3.0) # 30 frames ahead
    config = {
        'ttc_threshold_low': 5.0,
        'ttc_threshold_medium': 3.0,
        'ttc_threshold_high': 1.5,
        'ttc_threshold_critical': 0.5,
        'proximity_threshold': 20.0
    }
    detector = CollisionDetector(predictor, config)
    
    # Track 1 moving right
    det1 = Detection(bbox_xyxy=(0, 100, 20, 120), class_id=2, class_name="car", confidence=1.0)
    t1 = Tracklet(det1)
    # Fake velocity (dx=10, dy=0)
    t1.kf.x[4, 0] = 10.0
    t1.kf.x[5, 0] = 0.0
    t1.history.append((10, 110))
    
    # Track 2 moving down
    det2 = Detection(bbox_xyxy=(100, 0, 120, 20), class_id=2, class_name="car", confidence=1.0)
    t2 = Tracklet(det2)
    # Fake velocity (dx=0, dy=10)
    t2.kf.x[4, 0] = 0.0
    t2.kf.x[5, 0] = 10.0
    t2.history.append((110, 10))
    
    # Both are 100 pixels away from (110, 110) intersection.
    # Speed is 10 pixels/frame. 10 frames = 1 second.
    # They should collide at frame 10 (TTC = 1.0s)
    
    events = detector.detect([t1, t2], timestamp=0.0)
    
    assert len(events) == 1
    event = events[0]
    
    assert event.vehicle_id_1 == t1.id or event.vehicle_id_2 == t1.id
    assert abs(event.ttc - 1.0) < 0.1
    assert event.risk_level == "HIGH" # 1.0s is <= 1.5s (High) but > 0.5s (Critical)
    
    # Parallel vehicles should not collide
    det3 = Detection(bbox_xyxy=(0, 200, 20, 220), class_id=2, class_name="car", confidence=1.0)
    t3 = Tracklet(det3)
    t3.kf.x[4, 0] = 10.0
    t3.kf.x[5, 0] = 0.0
    t3.history.append((10, 210))
    
    events2 = detector.detect([t1, t3], timestamp=0.0)
    assert len(events2) == 0
