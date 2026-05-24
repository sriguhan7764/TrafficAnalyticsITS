import pytest
from src.detection.tracker import ByteTracker, bbox_iou
from src.detection.yolo_detector import Detection

def test_bbox_iou():
    box1 = (0, 0, 10, 10)
    box2 = (5, 5, 15, 15)
    
    # intersection = 5x5 = 25
    # union = 100 + 100 - 25 = 175
    # iou = 25 / 175 = 1/7 ~= 0.1428
    iou = bbox_iou(box1, box2)
    assert abs(iou - (25/175)) < 1e-4
    
    # Disjoint
    box3 = (20, 20, 30, 30)
    assert bbox_iou(box1, box3) == 0.0

def test_tracker_creation():
    tracker = ByteTracker(max_age=5, min_hits=1)
    
    det1 = Detection(bbox_xyxy=(10, 10, 20, 20), class_id=2, class_name="car", confidence=0.9)
    tracked = tracker.update([det1])
    
    assert len(tracker.tracks) == 1
    assert tracked[0].track_id == tracker.tracks[0].id
    assert tracked[0].class_id == 2
    
def test_tracker_association():
    tracker = ByteTracker(max_age=5, min_hits=1, iou_threshold=0.1)
    
    # Frame 1
    det1 = Detection(bbox_xyxy=(10, 10, 20, 20), class_id=2, class_name="car", confidence=0.9)
    tracked = tracker.update([det1])
    t_id = tracked[0].track_id
    
    # Frame 2 (slight movement, should associate)
    det2 = Detection(bbox_xyxy=(12, 12, 22, 22), class_id=2, class_name="car", confidence=0.9)
    tracked2 = tracker.update([det2])
    
    assert len(tracker.tracks) == 1
    assert tracked2[0].track_id == t_id # Same ID
    
def test_tracker_lost_deletion():
    tracker = ByteTracker(max_age=2, min_hits=1)
    
    det1 = Detection(bbox_xyxy=(10, 10, 20, 20), class_id=2, class_name="car", confidence=0.9)
    tracker.update([det1])
    
    assert len(tracker.tracks) == 1
    
    # Frame 2 (no detections) -> lost_frames = 1
    tracker.update([])
    assert len(tracker.tracks) == 1
    
    # Frame 3 (no detections) -> lost_frames = 2
    tracker.update([])
    assert len(tracker.tracks) == 1
    
    # Frame 4 (no detections) -> lost_frames = 3 (exceeds max_age 2)
    tracker.update([])
    assert len(tracker.tracks) == 0
