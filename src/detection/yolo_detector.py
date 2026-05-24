import time
import torch
import numpy as np
from typing import List, NamedTuple, Tuple, Optional
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)

class Detection(NamedTuple):
    bbox_xyxy: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    track_id: Optional[int] = None

class YoloDetector:
    """Wraps YOLOv8 model for vehicle detection."""
    
    def __init__(self, model_path: str, conf_threshold: float, target_classes: List[str]):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Loading YOLOv8 model from {model_path} on {self.device}")
        
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # We handle class filtering here instead of using the class_filter module 
        # to directly pass it to YOLO for optimization, but we will still attach names.
        from src.detection.class_filter import ClassFilter
        self.class_filter = ClassFilter(target_classes)
        self.target_class_ids = list(self.class_filter.target_class_ids)

    def detect(self, frame: np.ndarray) -> Tuple[List[Detection], float]:
        """Runs detection on a single frame.
        
        Returns:
            Tuple of (detections_list, inference_latency_ms)
        """
        start_time = time.perf_counter()
        
        # Run inference
        results = self.model.predict(
            source=frame, 
            conf=self.conf_threshold,
            classes=self.target_class_ids,
            device=self.device,
            verbose=False
        )[0]
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        detections = []
        if results.boxes is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls_id in zip(boxes, confs, clss):
                detections.append(Detection(
                    bbox_xyxy=tuple(box),
                    class_id=cls_id,
                    class_name=self.class_filter.get_class_name(cls_id),
                    confidence=float(conf),
                    track_id=None # Tracker will assign this
                ))
                
        return detections, latency_ms

    def detect_batch(self, frames: List[np.ndarray]) -> Tuple[List[List[Detection]], float]:
        """Runs detection on a batch of frames for throughput."""
        start_time = time.perf_counter()
        
        # Run inference
        batch_results = self.model.predict(
            source=frames, 
            conf=self.conf_threshold,
            classes=self.target_class_ids,
            device=self.device,
            verbose=False
        )
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        all_detections = []
        for results in batch_results:
            detections = []
            if results.boxes is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                confs = results.boxes.conf.cpu().numpy()
                clss = results.boxes.cls.cpu().numpy().astype(int)
                
                for box, conf, cls_id in zip(boxes, confs, clss):
                    detections.append(Detection(
                        bbox_xyxy=tuple(box),
                        class_id=cls_id,
                        class_name=self.class_filter.get_class_name(cls_id),
                        confidence=float(conf)
                    ))
            all_detections.append(detections)
            
        return all_detections, latency_ms
