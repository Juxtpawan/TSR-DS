import argparse
import cv2
import base64
import numpy as np
import time
import asyncio
import torch
import torch.nn as nn
from PIL import Image
from collections import deque
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from ultralytics import YOLO
from ultralytics.nn import tasks
from tsr import TrafficSignRecognitionSystem, SIGN_CLASS_NAMES

# --- CBAM (Attention Module) needed for the custom YOLO model ---
class CBAM(nn.Module):
    # YOLO passes c1 (input channels) and c2 (output channels) automatically
    def __init__(self, c1, c2=None, ratio=16, kernel_size=7):
        super().__init__()
        # Channel Attention
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c1 // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // ratio, c1, 1, bias=False),
            nn.Sigmoid()
        )
        # Spatial Attention
        self.sa = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Apply Channel Attention
        x = x * self.ca(x)
        # Apply Spatial Attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_mask = self.sa(torch.cat([avg_out, max_out], dim=1))
        return x * spatial_mask

# Register custom module for YOLO unpickling
tasks.CBAM = CBAM

# CORE ENGINE: TrafficSignSystem Class
class TrafficSignSystem:
    """
    Main controller class that manages the YOLO detector and Expert Ensemble classifier.
    It coordinates the cropping of images and the flow of data between models.
    """

    def __init__(self, detection_model_path='best.pt', recognition_weights_path='weigths_tsr', detection_conf=0.15):
        self.detection_conf = detection_conf
        # The 4 classes best.pt was trained to detect (from yolo_training.ipynb)
        # 0: prohibitory, 1: danger, 2: mandatory, 3: other
        self.sign_classes = [0, 1, 2, 3]
        self.yolo_categories = {0: 'Prohibitory', 1: 'Danger', 2: 'Mandatory', 3: 'Other'}
        
        # Stabilization Buffer (Stores last 5 predictions for fast high-speed response)
        self.prediction_buffer = deque(maxlen=5)

        # Load Models
        print(f"[STATUS] Loading YOLO Detector: {detection_model_path}")
        self.detection_model = YOLO(detection_model_path)
        
        print(f"[STATUS] Loading 5-Expert Ensemble Recognition System: {recognition_weights_path}")
        try:
            self.recognition_system = TrafficSignRecognitionSystem(weights_dir=recognition_weights_path)
        except Exception as e:
            print(f"[ERROR] Failed to load recognition system: {e}")
            self.recognition_system = None

        # GTSRB Label Map (Using labels from tsr.py for consistency)
        self.labels = SIGN_CLASS_NAMES

    def _preprocess_crop(self, pil_image):
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        return np.array(pil_image.resize((30, 30)))

    def predict_batch(self, crops):
        """Returns the raw probability vectors from the Expert Ensemble."""
        if not crops or self.recognition_system is None:
            return []
        
        results = []
        for crop in crops:
            # Convert PIL Image to RGB numpy array
            if hasattr(crop, 'convert'):
                crop = np.array(crop.convert('RGB'))
            
            # Use the 5-expert ensemble to get probabilities
            probs = self.recognition_system.predict(crop, return_probs=True)
            results.append(probs)
            
        return results

    def get_smoothed_prediction(self, new_prob_vector):
        """Averages the last few probability vectors and returns (label, confidence)."""
        if new_prob_vector is not None:
            self.prediction_buffer.append(new_prob_vector)
        
        if not self.prediction_buffer:
            return "Scanning...", 0.0
            
        # Average all vectors in the buffer
        avg_probs = np.mean(self.prediction_buffer, axis=0)
        
        idx = np.argmax(avg_probs)
        conf = np.max(avg_probs)
        label = self.labels[idx]
        
        # Apply threshold to the averaged result
        if conf >= 0.50:
            return label, conf
        return "Uncertain...", conf

    def _annotate_frame(self, frame, x1, y1, x2, y2, label, conf):
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} ({conf:.2f})"
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (36, 255, 12), 2)

    def process_live_window(self, source=0):
        """Standard OpenCV GUI mode for standalone use."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            return print(f"[ERROR] Could not open camera {source}")

        print("[INFO] Starting live feed. Press 'q' to quit.")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            results = self.detection_model(frame, stream=True, verbose=False, conf=self.detection_conf, imgsz=640)
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            for r in results:
                for b in r.boxes:
                    cls_id = int(b.cls[0])
                    if cls_id in self.sign_classes:
                        x1, y1, x2, y2 = map(int, b.xyxy[0])
                        crop = pil_img.crop((x1, y1, x2, y2))
                        probabilities = self.predict_batch([crop])
                        if len(probabilities) > 0:
                            stable_label, conf = self.get_smoothed_prediction(probabilities[0])
                            if stable_label != "Uncertain...":
                                self._annotate_frame(frame, x1, y1, x2, y2, stable_label, conf)

            cv2.imshow("Traffic Sign Detection (Standalone)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

        cap.release()
        cv2.destroyAllWindows()


# WEB SERVER: FastAPI & WebSocket logic
app = FastAPI(title="Traffic Sign Recognition API")

# Initialize System
ts_system = TrafficSignSystem()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        await websocket.send_json({"error": "Camera unavailable"})
        await websocket.close()
        return

    try:
        while True:
            start_time = time.time()
            success, frame = cap.read()
            if not success:
                print("[ERROR] Camera read failed!")
                break

            results = ts_system.detection_model(frame, stream=True, verbose=False, conf=ts_system.detection_conf, imgsz=640)
            final_label = "Scanning..."
            crop_base64 = ""
            
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            total_boxes = 0
            for r in results:
                total_boxes += len(r.boxes)
                for b in r.boxes:
                    cls_id = int(b.cls[0])
                    conf_val = float(b.conf[0])
                    category = ts_system.yolo_categories.get(cls_id, f'Unknown class {cls_id}')
                    print(f"[YOLO] Detected: {category} (class {cls_id}) confidence {conf_val:.2f}")

                    if cls_id in ts_system.sign_classes:
                        x1, y1, x2, y2 = map(int, b.xyxy[0])
                        crop = pil_img.crop((x1, y1, x2, y2))
                        probabilities = ts_system.predict_batch([crop])
                        if len(probabilities) > 0:
                            label_result, conf = ts_system.get_smoothed_prediction(probabilities[0])
                            print(f"[RECOGNITION] Classified as: {label_result} ({conf:.2f})")
                            # Only update if confident
                            if label_result != "Uncertain...":
                                final_label = label_result  # Recognition label → sent to frontend history
                                # Draw YOLO category on the frame (Prohibitory/Danger/Mandatory/Other)
                                ts_system._annotate_frame(frame, x1, y1, x2, y2, category, conf_val)
                                crop_cv = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR)
                                _, crop_buffer = cv2.imencode('.jpg', crop_cv)
                                crop_base64 = base64.b64encode(crop_buffer).decode('utf-8')

            if total_boxes == 0:
                print("[YOLO] No objects detected in this frame.")

            latency = round((time.time() - start_time) * 1000, 2)
            # Calculate total cycle time including the 10ms sleep
            fps = round(1 / ((time.time() - start_time) + 0.01), 1)

            _, frame_buffer = cv2.imencode('.jpg', frame)
            frame_base64 = base64.b64encode(frame_buffer).decode('utf-8')
            
            await websocket.send_json({
                "image": frame_base64,
                "crop": crop_base64,
                "label": final_label,
                "speed": f"{latency}ms",
                "fps": f"{fps} FPS"
            })
            await asyncio.sleep(0.01)

    except WebSocketDisconnect:
        print("[INFO] Client disconnected.")
    finally:
        cap.release()

# ENTRY POINT: CLI & Server Switch
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic Sign System Launcher")
    parser.add_argument("--mode", type=str, default="server", choices=["server", "camera"], help="Run as 'server' or standalone 'camera'")
    parser.add_argument("--cam", type=int, default=0, help="Webcam ID")
    parser.add_argument("--conf", type=float, default=0.45, help="YOLO confidence")
    
    args = parser.parse_args()
    
    if args.mode == "camera":
        # Standalone Camera Mode
        ts_system.detection_conf = args.conf
        ts_system.process_live_window(args.cam)
    else:
        # Default: Web Server Mode
        import uvicorn
        print("[INFO] Starting FastAPI Web Server on http://0.0.0.0:8000")
        uvicorn.run(app, host="0.0.0.0", port=8000)