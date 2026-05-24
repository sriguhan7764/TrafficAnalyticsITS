import pytest
from src.congestion.congestion_classifier import CongestionClassifier

def test_congestion_index():
    thresholds = {
        'threshold_moderate': 40.0,
        'threshold_congested': 70.0,
        'threshold_severe': 90.0
    }
    classifier = CongestionClassifier(thresholds)
    
    # High density (1.0), low speed (0.0) -> high index
    idx1 = classifier.compute_index(density_ratio=1.0, avg_speed=0.0)
    assert idx1 == 100.0
    
    # Low density (0.0), high speed (60.0) -> low index
    idx2 = classifier.compute_index(density_ratio=0.0, avg_speed=60.0)
    assert idx2 == 0.0
    
def test_congestion_hysteresis():
    thresholds = {
        'threshold_moderate': 40.0,
        'threshold_congested': 70.0,
        'threshold_severe': 90.0
    }
    # Hysteresis margin is 5.0
    classifier = CongestionClassifier(thresholds, hysteresis_margin=5.0)
    zone_id = "test_zone"
    
    # Free flow -> Moderate (Needs > 40)
    # Density 0.5, Speed 30 -> 0.4*0.5 + 0.6*0.5 = 0.5 -> index 50
    state = classifier.classify(zone_id, density_ratio=0.5, avg_speed=30.0)
    assert state.level == "MODERATE"
    
    # Moderate -> Free flow (Needs < 35)
    # index 38 (Should stay moderate because > 35)
    # Density 0.38, Speed 60 (s=0) -> index = 0.4*0.38*100 = 15.2
    # Let's make index exactly 38: density 0.95, speed 60 -> index 38
    state = classifier.classify(zone_id, density_ratio=0.95, avg_speed=60.0)
    assert state.index == 38.0
    assert state.level == "MODERATE" # Hysteresis prevents dropping
    
    # Drop to index 30 (Below 35)
    state = classifier.classify(zone_id, density_ratio=0.75, avg_speed=60.0)
    assert state.index == 30.0
    assert state.level == "FREE_FLOW"
