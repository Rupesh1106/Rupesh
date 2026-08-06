import os
import argparse
import time
import logging
from typing import Dict, Any

import cv2
import torch
import numpy as np

import config
from model import load_trained_model
from preprocessing import get_image_processor, SlidingWindowBuffer
from utils import create_label_mapping

logger = logging.getLogger(__name__)


class WebcamRecognizer:
    """Real-time action recognition from webcam."""
    
    def __init__(self, checkpoint_path: str, num_labels: int, id2label: Dict[int, str],
                 save_video: bool = False) -> None:
        self.model = load_trained_model(checkpoint_path, num_labels)
        self.model.eval()
        self.processor = get_image_processor()
        self.id2label = id2label
        self.device = config.DEVICE
        self.buffer = SlidingWindowBuffer(window_size=config.WINDOW_SIZE, stride=config.WINDOW_STRIDE)
        self.save_video = save_video
        
        self.current_prediction = "Waiting..."
        self.current_confidence = 0.0
        self.fps = 0.0
    
    def run(self) -> None:
        """Run webcam recognition loop."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("Cannot open webcam")
            return
        
        writer = None
        if self.save_video:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            os.makedirs(config.OUTPUT_DIR, exist_ok=True)
            out_path = os.path.join(config.OUTPUT_DIR, f"webcam_{int(time.time())}.mp4")
            writer = cv2.VideoWriter(out_path, fourcc, 30.0, (width, height))
        
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(frame_rgb, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            self.buffer.add_frame(resized)
            
            if self.buffer.should_predict():
                self._predict()
            
            curr_time = time.time()
            self.fps = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time
            
            self._draw_overlay(frame)
            
            cv2.imshow("Action Recognition", frame)
            
            if writer:
                writer.write(frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    
    def _predict(self) -> None:
        frames = self.buffer.get_frames()
        inputs = self.processor(list(frames), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            
        probs = torch.nn.functional.softmax(logits[0], dim=-1)
        pred_idx = torch.argmax(probs).item()
        
        if probs[pred_idx].item() >= getattr(config, "CONFIDENCE_THRESHOLD", 0.0):
            self.current_prediction = self.id2label[pred_idx]
            self.current_confidence = probs[pred_idx].item()
    
    def _draw_overlay(self, frame: np.ndarray) -> None:
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        cv2.putText(frame, f"Pred: {self.current_prediction}", (20, 45), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Conf: {self.current_confidence:.1%}", (20, 75), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 105), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam action recognition")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
    parser.add_argument("--save_video", action="store_true")
    args = parser.parse_args()
    
    dataset_path = getattr(config, "DATASET_PATH", "dataset")
    selected_classes = getattr(config, "SELECTED_CLASSES", None)
    
    label2id, id2label = create_label_mapping(
        os.path.join(dataset_path, "UCF-101"), selected_classes
    )
    
    recognizer = WebcamRecognizer(args.checkpoint, len(label2id), id2label, args.save_video)
    recognizer.run()


if __name__ == "__main__":
    main()
