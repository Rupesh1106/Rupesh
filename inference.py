import os
import time
import argparse
import logging
from typing import Optional, Dict, Any, List, Tuple

import cv2
import torch
import numpy as np
import pandas as pd

import config
from model import load_trained_model
from preprocessing import read_video_frames, preprocess_frames, get_image_processor, SlidingWindowBuffer
from utils import create_label_mapping

logger = logging.getLogger(__name__)


class ActionPredictor:
    """Video action recognition predictor."""
    
    def __init__(self, checkpoint_path: str, num_labels: int, id2label: Dict[int, str]) -> None:
        self.model = load_trained_model(checkpoint_path, num_labels)
        self.model.eval()
        self.processor = get_image_processor()
        self.id2label = id2label
        self.device = config.DEVICE
    
    def predict_video(self, video_path: str) -> Dict[str, Any]:
        """Predict action from a single video."""
        frames = read_video_frames(video_path, config.NUM_FRAMES)
        if frames is None or len(frames) == 0:
            return {"predicted_class": "Unknown", "confidence": 0.0, "top5": []}
        
        inputs = self.processor(list(frames), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
        
        probs = torch.nn.functional.softmax(logits[0], dim=-1)
        top_probs, top_indices = torch.topk(probs, min(5, len(self.id2label)))
        
        top5 = []
        for prob, idx in zip(top_probs, top_indices):
            top5.append((self.id2label[idx.item()], prob.item()))
            
        predicted_class = top5[0][0]
        confidence = top5[0][1]
        
        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "top5": top5,
            "inference_time_ms": (time.time() - start_time) * 1000
        }
    
    def predict_video_sliding_window(self, video_path: str) -> Dict[str, Any]:
        """Predict using sliding window over video."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video {video_path}")
            return {"predicted_class": "Unknown", "confidence": 0.0, "top5": []}
            
        buffer = SlidingWindowBuffer(window_size=config.WINDOW_SIZE, stride=config.WINDOW_STRIDE)
        all_logits = []
        window_predictions = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(frame_rgb, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            buffer.add_frame(resized)
            
            if buffer.should_predict():
                frames = buffer.get_frames()
                inputs = self.processor(list(frames), return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs
                    all_logits.append(logits[0].cpu())
                    
                probs = torch.nn.functional.softmax(logits[0], dim=-1)
                pred_idx = torch.argmax(probs).item()
                window_predictions.append({
                    "class": self.id2label[pred_idx],
                    "confidence": probs[pred_idx].item()
                })
                
        cap.release()
        
        if not all_logits:
            return {"predicted_class": "Unknown", "confidence": 0.0, "top5": [], "windows": []}
            
        avg_logits = torch.stack(all_logits).mean(dim=0)
        probs = torch.nn.functional.softmax(avg_logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, min(5, len(self.id2label)))
        
        top5 = [(self.id2label[idx.item()], prob.item()) for prob, idx in zip(top_probs, top_indices)]
        
        return {
            "predicted_class": top5[0][0],
            "confidence": top5[0][1],
            "top5": top5,
            "windows": window_predictions
        }
    
    def process_video_with_overlay(self, video_path: str, output_path: str) -> str:
        """Process video and overlay predictions on each frame."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video {video_path}")
            return ""
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        buffer = SlidingWindowBuffer(window_size=config.WINDOW_SIZE, stride=config.WINDOW_STRIDE)
        
        current_pred = "Waiting..."
        current_conf = 0.0
        inf_time = 0.0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(frame_rgb, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            buffer.add_frame(resized)
            
            if buffer.should_predict():
                frames = buffer.get_frames()
                inputs = self.processor(list(frames), return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                start_t = time.time()
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs
                inf_time = (time.time() - start_t) * 1000
                
                probs = torch.nn.functional.softmax(logits[0], dim=-1)
                pred_idx = torch.argmax(probs).item()
                current_pred = self.id2label[pred_idx]
                current_conf = probs[pred_idx].item()
            
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (350, 150), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            cv2.putText(frame, f"Action: {current_pred}", (20, 45), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Conf: {current_conf:.1%}", (20, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 110), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Inf Time: {inf_time:.1f}ms", (20, 140), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            writer.write(frame)
            
        cap.release()
        writer.release()
        return output_path
    
    def predict_batch(self, video_paths: List[str], output_csv: Optional[str] = None) -> List[Dict[str, Any]]:
        """Predict actions for multiple videos."""
        results = []
        for path in video_paths:
            res = self.predict_video(path)
            res["video_path"] = path
            results.append(res)
            
        if output_csv:
            df = pd.DataFrame(results)
            df.to_csv(output_csv, index=False)
            
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run action recognition inference")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default=None, help="Path to save processed video")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
    parser.add_argument("--sliding_window", action="store_true", help="Use sliding window")
    args = parser.parse_args()
    
    dataset_path = getattr(config, "DATASET_PATH", "dataset")
    selected_classes = getattr(config, "SELECTED_CLASSES", None)
    
    label2id, id2label = create_label_mapping(
        os.path.join(dataset_path, "UCF-101"), selected_classes
    )
    
    predictor = ActionPredictor(args.checkpoint, len(label2id), id2label)
    
    if args.output:
        predictor.process_video_with_overlay(args.video, args.output)
        print(f"Processed video saved to {args.output}")
    elif args.sliding_window:
        result = predictor.predict_video_sliding_window(args.video)
        print(f"Prediction: {result['predicted_class']} ({result['confidence']:.2%})")
    else:
        result = predictor.predict_video(args.video)
        print(f"Prediction: {result['predicted_class']} ({result['confidence']:.2%})")
        print("Top 5:")
        for cls, prob in result["top5"]:
            print(f"  {cls}: {prob:.2%}")


if __name__ == "__main__":
    main()
