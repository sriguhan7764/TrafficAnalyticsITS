import time
import numpy as np
from typing import Dict, Any, List
import logging
import cv2

from src.engine.video_source import VideoSource
from src.detection.yolo_detector import YoloDetector
from src.detection.tracker import ByteTracker
from src.density.density_estimator import DensityEstimator
from src.density.zone_manager import ZoneManager
from src.heatmap.heatmap_generator import HeatmapGenerator
from src.heatmap.temporal_aggregator import TemporalAggregator
from src.congestion.speed_estimator import SpeedEstimator
from src.congestion.congestion_classifier import CongestionClassifier
from src.risk.trajectory_predictor import TrajectoryPredictor
from src.risk.collision_detector import CollisionDetector
from src.spatiotemporal.event_store import EventStore
from src.engine.annotator import Annotator

logger = logging.getLogger(__name__)

class FrameProcessor:
    """Orchestrates the entire ITS pipeline."""
    
    def __init__(self, config: Dict[str, Any], video_source: VideoSource):
        self.config = config
        self.video_source = video_source
        self.fps = video_source.fps
        
        self.event_store = EventStore(max_history=config['spatiotemporal']['event_history_max'])
        
        # Initialize pipeline components
        self.detector = YoloDetector(
            model_path=config['detection']['model_path'],
            conf_threshold=config['detection']['confidence_threshold'],
            target_classes=config['detection']['target_classes']
        )
        
        self.tracker = ByteTracker(
            max_age=config['tracking']['max_age'],
            min_hits=config['tracking']['min_hits'],
            iou_threshold=config['tracking']['iou_threshold']
        )
        
        self.density_estimator = DensityEstimator(
            frame_width=video_source.width,
            frame_height=video_source.height,
            grid_size_x=config['density']['grid_size_x'],
            grid_size_y=config['density']['grid_size_y'],
            ema_alpha=config['density']['ema_alpha']
        )
        
        self.zone_manager = ZoneManager(config['zones'])
        
        self.heatmap_generator = HeatmapGenerator(
            frame_width=video_source.width,
            frame_height=video_source.height,
            window_frames=int(config['heatmap']['window_seconds'] * self.fps),
            kernel_size=config['heatmap']['kernel_size'],
            alpha=config['heatmap']['alpha']
        )
        
        self.temporal_aggregator = TemporalAggregator(
            window_seconds=60,
            sample_rate_hz=self.fps
        )
        
        self.speed_estimator = SpeedEstimator(fps=self.fps)
        # Dummy calibration for now, assumes straight down view 1 pixel = 1 meter for testing without real coordinates
        # In reality, this needs 4 actual points
        
        self.congestion_classifier = CongestionClassifier(config['congestion'])
        
        self.trajectory_predictor = TrajectoryPredictor(
            fps=self.fps,
            horizon_seconds=config['risk']['prediction_horizon']
        )
        
        self.collision_detector = CollisionDetector(self.trajectory_predictor, config['risk'])
        
        self.annotator = Annotator(self.zone_manager.zones)
        
        self.current_frame: np.ndarray = None
        self.current_annotated_frame: np.ndarray = None
        
        # Metrics
        self.processing_fps = 0.0
        self.latency_ms = 0.0
        
    def process_frame(self) -> bool:
        """Processes a single frame. Returns True if successful."""
        frame = self.video_source.get_frame()
        if frame is None:
            return False
            
        start_time = time.perf_counter()
        timestamp = time.time()
        self.current_frame = frame
        
        # 1. Detect
        detections, det_latency = self.detector.detect(frame)
        
        # 2. Track
        tracked_detections = self.tracker.update(detections)
        
        # 3. Density & Heatmap
        density_map = self.density_estimator.estimate(tracked_detections)
        self.heatmap_generator.update(tracked_detections)
        
        # 4. Zones & Congestion
        zone_counts, zone_events = self.zone_manager.update(tracked_detections, timestamp)
        for ev in zone_events:
            self.event_store.add("ZONE", ev._asdict(), timestamp)
            
        zone_states = {}
        for zone_id, count in zone_counts.items():
            # Get tracks in this zone
            tracks_in_zone = [t for t in self.tracker.tracks if t.id in self.zone_manager.zones[zone_id].current_occupants]
            avg_speed, _ = self.speed_estimator.compute_zone_stats(tracks_in_zone)
            
            # Simple capacity proxy: assume max 20 cars per zone
            density_ratio = count / 20.0 
            state = self.congestion_classifier.classify(zone_id, density_ratio, avg_speed)
            zone_states[zone_id] = state
            
        # 5. Temporal Trends
        trends = self.temporal_aggregator.update({zid: state.index/100.0 for zid, state in zone_states.items()})
        for zid, trend in trends.items():
            if trend.congestion_onset:
                self.event_store.add("CONGESTION_ONSET", {"zone_id": zid, "state": zone_states[zid].__dict__}, timestamp)
            elif trend.congestion_clearance:
                self.event_store.add("CONGESTION_CLEARANCE", {"zone_id": zid}, timestamp)
                
        # 6. Collision Risk
        risk_events = self.collision_detector.detect(self.tracker.tracks, timestamp)
        for ev in risk_events:
            self.event_store.add("RISK", ev.__dict__, timestamp)
            
        # Prepare trajectories for overlay
        trajectories = {t.id: self.trajectory_predictor.predict(t) for t in self.tracker.tracks}
        
        end_time = time.perf_counter()
        self.latency_ms = (end_time - start_time) * 1000.0
        
        # EMA for FPS
        current_fps = 1.0 / (end_time - start_time)
        if self.processing_fps == 0.0:
            self.processing_fps = current_fps
        else:
            self.processing_fps = 0.9 * self.processing_fps + 0.1 * current_fps
            
        # 7. Annotate
        self.current_annotated_frame = self.annotator.draw(
            frame, 
            tracked_detections, 
            zone_states, 
            risk_events,
            trajectories,
            self.heatmap_generator,
            self.processing_fps,
            self.latency_ms
        )
        
        return True
