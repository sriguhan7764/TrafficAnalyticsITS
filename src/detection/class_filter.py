from typing import Set, Dict, List

# COCO Class mapping
COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
    6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
    11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
    16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
    22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag',
    27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
    32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
    36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
    46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
    51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair',
    57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet',
    62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone',
    68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator',
    73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear',
    78: 'hair drier', 79: 'toothbrush'
}

class ClassFilter:
    """Filters YOLO detections to ITS-relevant classes only."""
    
    def __init__(self, target_classes: List[str]):
        self.target_classes = set(target_classes)
        
        # Create reverse mapping for fast lookup
        self.class_name_to_id = {name: id for id, name in COCO_CLASSES.items()}
        
        self.target_class_ids = set()
        for cls_name in self.target_classes:
            if cls_name in self.class_name_to_id:
                self.target_class_ids.add(self.class_name_to_id[cls_name])
                
    def is_relevant(self, class_id: int) -> bool:
        """Check if a COCO class ID is relevant for ITS."""
        return class_id in self.target_class_ids
        
    def get_class_name(self, class_id: int) -> str:
        """Get string name for class ID."""
        return COCO_CLASSES.get(class_id, "unknown")
