import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter
from typing import List, Tuple, Dict, Optional
from src.detection.yolo_detector import Detection
import collections

def bbox_iou(box1: Tuple[float, float, float, float], box2: Tuple[float, float, float, float]) -> float:
    """Computes IoU between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0:
        return 0.0

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    return inter_area / float(box1_area + box2_area - inter_area)

class Tracklet:
    """Maintains state for a single tracked vehicle."""
    
    _id_counter = 1
    
    def __init__(self, detection: Detection):
        self.id = Tracklet._id_counter
        Tracklet._id_counter += 1
        
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.history = collections.deque(maxlen=30) # Store recent centers
        
        # State: [x, y, s, r, dx, dy, ds]
        # x,y: center. s: scale (area). r: aspect ratio (w/h)
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        
        # State transition matrix F
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],  # Aspect ratio is constant
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])
        
        # Measurement matrix H
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        
        # Noise matrices
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0 # High uncertainty in initial velocities
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        
        # Initialize state
        x1, y1, x2, y2 = detection.bbox_xyxy
        w = x2 - x1
        h = y2 - y1
        x = x1 + w/2
        y = y1 + h/2
        s = w * h
        r = w / float(h)
        
        self.kf.x[:4] = np.array([[x], [y], [s], [r]])
        self.history.append((x, y))
        
        self.age = 1
        self.hits = 1
        self.lost_frames = 0
        
    def predict(self):
        """Advances the state vector and returns the predicted bounding box."""
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
            
        self.kf.predict()
        self.age += 1
        self.lost_frames += 1
        
    def update(self, detection: Detection):
        """Updates the state vector with observed bounding box."""
        self.lost_frames = 0
        self.hits += 1
        
        x1, y1, x2, y2 = detection.bbox_xyxy
        w = x2 - x1
        h = y2 - y1
        x = x1 + w/2
        y = y1 + h/2
        s = w * h
        r = w / float(h)
        
        self.history.append((x, y))
        self.kf.update(np.array([[x], [y], [s], [r]]))
        
    def get_state(self) -> Tuple[float, float, float, float]:
        """Returns the current bounding box estimate [x1, y1, x2, y2]."""
        x, y, s, r = self.kf.x[:4].flatten()
        w = np.sqrt(s * r)
        h = s / w
        x1 = x - w/2
        y1 = y - h/2
        x2 = x + w/2
        y2 = y + h/2
        return (x1, y1, x2, y2)

    def get_velocity(self) -> Tuple[float, float]:
        """Returns estimated velocity (dx, dy) per frame."""
        return self.kf.x[4, 0], self.kf.x[5, 0]


class ByteTracker:
    """Multi-object tracker using Kalman Filter and Hungarian algorithm."""
    
    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: List[Tracklet] = []
        
    def update(self, detections: List[Detection]) -> List[Detection]:
        """
        Updates tracker with new detections.
        Returns a list of Detections updated with track_ids.
        """
        # 1. Predict new locations for all existing tracks
        for track in self.tracks:
            track.predict()
            
        # 2. Associate detections to tracks using IoU
        matched, unmatched_dets, unmatched_tracks = self._associate(detections, self.tracks)
        
        # 3. Update matched tracks
        for det_idx, track_idx in matched:
            self.tracks[track_idx].update(detections[det_idx])
            
        # 4. Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            self.tracks.append(Tracklet(detections[det_idx]))
            
        # 5. Delete lost tracks
        self.tracks = [t for t in self.tracks if t.lost_frames <= self.max_age]
        
        # 6. Format output (only return tracks that meet min_hits, or are very new)
        output_detections = []
        for track in self.tracks:
            if track.lost_frames == 0 and (track.hits >= self.min_hits or track.age <= self.min_hits):
                state = track.get_state()
                output_detections.append(Detection(
                    bbox_xyxy=state,
                    class_id=track.class_id,
                    class_name=track.class_name,
                    confidence=1.0, # Not strictly meaningful for tracker output
                    track_id=track.id
                ))
                
        return output_detections

    def _associate(self, detections: List[Detection], tracks: List[Tracklet]) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Matches detections to tracks using IoU cost matrix."""
        if len(tracks) == 0:
            return [], list(range(len(detections))), []
            
        if len(detections) == 0:
            return [], [], list(range(len(tracks)))
            
        # Cost matrix based on 1 - IoU
        iou_matrix = np.zeros((len(detections), len(tracks)), dtype=np.float32)
        for d, det in enumerate(detections):
            for t, track in enumerate(tracks):
                # Ensure classes match for association
                if det.class_id == track.class_id:
                    iou_matrix[d, t] = bbox_iou(det.bbox_xyxy, track.get_state())
                else:
                    iou_matrix[d, t] = 0.0
                    
        # Scipy linear_sum_assignment minimizes cost, so we use 1 - IoU
        cost_matrix = 1.0 - iou_matrix
        
        # Prevent assignment if IoU is too low (cost too high)
        cost_matrix[cost_matrix > (1.0 - self.iou_threshold)] = 1e5
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matched = []
        unmatched_dets = set(range(len(detections)))
        unmatched_tracks = set(range(len(tracks)))
        
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < 1e5:
                matched.append((r, c))
                unmatched_dets.discard(r)
                unmatched_tracks.discard(c)
                
        return matched, list(unmatched_dets), list(unmatched_tracks)
