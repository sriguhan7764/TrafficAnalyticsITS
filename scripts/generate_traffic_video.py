import cv2
import numpy as np
import random
import math

def generate_traffic_video(output_path: str = "traffic_test.mp4", duration_sec: int = 60, fps: int = 30):
    width, height = 800, 600
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # 4 lanes
    lanes = [
        {"y": 150, "direction": 1, "speed_base": 5},
        {"y": 250, "direction": 1, "speed_base": 7},
        {"y": 350, "direction": -1, "speed_base": 7},
        {"y": 450, "direction": -1, "speed_base": 5}
    ]
    
    vehicles = []
    
    class Vehicle:
        def __init__(self, lane):
            self.lane = lane
            self.direction = lane["direction"]
            self.speed = lane["speed_base"] + random.uniform(-1, 2)
            self.x = -100 if self.direction == 1 else width + 100
            self.y = lane["y"] + random.uniform(-10, 10)
            self.w = random.randint(40, 80)
            self.h = random.randint(20, 30)
            self.color = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
            # 5% chance of being a truck
            if random.random() < 0.05:
                self.w = random.randint(100, 150)
                self.h = random.randint(30, 40)
            # Inject anomaly: erratic speed
            if random.random() < 0.02:
                self.speed *= random.uniform(0.1, 0.5) # Sudden braking
                
        def update(self):
            self.x += self.speed * self.direction
            
        def is_out(self):
            if self.direction == 1 and self.x > width + 200:
                return True
            if self.direction == -1 and self.x < -200:
                return True
            return False
            
        def draw(self, frame):
            cv2.rectangle(frame, (int(self.x), int(self.y)), (int(self.x + self.w), int(self.y + self.h)), self.color, -1)
            
    # Pre-render background
    bg = np.ones((height, width, 3), dtype=np.uint8) * 50
    for l in lanes:
        cv2.line(bg, (0, l["y"] - 30), (width, l["y"] - 30), (255, 255, 255), 2)
        cv2.line(bg, (0, l["y"] + 30), (width, l["y"] + 30), (255, 255, 255), 2)

    total_frames = duration_sec * fps
    for frame_idx in range(total_frames):
        frame = bg.copy()
        
        # Spawn new vehicles
        for lane in lanes:
            if random.random() < 0.03: # Density
                vehicles.append(Vehicle(lane))
                
        # Simulate near miss event at frame 300
        if frame_idx == 300:
            v1 = Vehicle(lanes[1])
            v1.x = width / 2 - 100
            v1.speed = 10
            v2 = Vehicle(lanes[1])
            v2.x = width / 2 + 50
            v2.speed = 2 # Slow car ahead
            vehicles.extend([v1, v2])
            
        active_vehicles = []
        for v in vehicles:
            v.update()
            v.draw(frame)
            if not v.is_out():
                active_vehicles.append(v)
        vehicles = active_vehicles
        
        out.write(frame)
        
        if frame_idx % 100 == 0:
            print(f"Generated {frame_idx}/{total_frames} frames")
            
    out.release()
    print(f"Video saved to {output_path}")

if __name__ == "__main__":
    generate_traffic_video()
