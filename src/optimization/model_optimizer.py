import os
import time
from ultralytics import YOLO
import onnxruntime as ort
import numpy as np
import logging

logger = logging.getLogger(__name__)

class ModelOptimizer:
    """Exports YOLOv8 models to optimized ONNX and benchmarks inference."""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = YOLO(model_path)
        
    def export_to_onnx(self, dynamic: bool = True, half: bool = False) -> str:
        """Exports the model to ONNX format."""
        logger.info(f"Exporting {self.model_path} to ONNX (dynamic={dynamic}, half={half})...")
        
        # Ultralytics built-in export
        path = self.model.export(format='onnx', dynamic=dynamic, half=half)
        logger.info(f"Exported to {path}")
        return path
        
    def benchmark(self, onnx_path: str, num_runs: int = 100):
        """Benchmarks PyTorch vs ONNXRuntime."""
        logger.info("Starting benchmark...")
        
        # Dummy input
        dummy_input = np.random.randint(0, 255, (1, 3, 640, 640), dtype=np.uint8)
        
        # 1. PyTorch benchmark
        logger.info("Warming up PyTorch...")
        for _ in range(10):
            self.model.predict(source=dummy_input, verbose=False)
            
        pt_times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            self.model.predict(source=dummy_input, verbose=False)
            pt_times.append(time.perf_counter() - start)
            
        pt_avg = np.mean(pt_times) * 1000
        
        # 2. ONNX benchmark
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(onnx_path, providers=providers)
        
        # Get input name and shape
        input_name = session.get_inputs()[0].name
        # Prepare float tensor
        dummy_tensor = dummy_input.astype(np.float32) / 255.0
        
        logger.info("Warming up ONNXRuntime...")
        for _ in range(10):
            session.run(None, {input_name: dummy_tensor})
            
        onnx_times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            session.run(None, {input_name: dummy_tensor})
            onnx_times.append(time.perf_counter() - start)
            
        onnx_avg = np.mean(onnx_times) * 1000
        
        logger.info("--- Benchmark Results ---")
        logger.info(f"PyTorch Latency:     {pt_avg:.2f} ms")
        logger.info(f"ONNXRuntime Latency: {onnx_avg:.2f} ms")
        logger.info(f"Speedup:             {pt_avg / onnx_avg:.2f}x")
        
        return {
            "pytorch_ms": pt_avg,
            "onnx_ms": onnx_avg
        }
