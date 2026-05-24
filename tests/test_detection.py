import pytest
import numpy as np
from src.detection.class_filter import ClassFilter
from src.detection.yolo_detector import Detection

def test_class_filter():
    # Only allow cars and trucks
    filter = ClassFilter(["car", "truck"])
    
    # Check valid classes
    assert filter.is_relevant(2) # car
    assert filter.is_relevant(7) # truck
    
    # Check invalid classes
    assert not filter.is_relevant(0) # person
    assert not filter.is_relevant(3) # motorcycle
    
def test_detection_schema():
    det = Detection(
        bbox_xyxy=(10.0, 20.0, 30.0, 40.0),
        class_id=2,
        class_name="car",
        confidence=0.95
    )
    
    assert det.bbox_xyxy == (10.0, 20.0, 30.0, 40.0)
    assert det.class_id == 2
    assert det.class_name == "car"
    assert det.confidence == 0.95
    assert det.track_id is None
