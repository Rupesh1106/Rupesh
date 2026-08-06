import random
import cv2
import numpy as np
import torch
from collections import deque
from transformers import VideoMAEImageProcessor

import config


def get_image_processor() -> VideoMAEImageProcessor:
    """Load VideoMAE image processor."""
    return VideoMAEImageProcessor.from_pretrained(config.MODEL_NAME)


def read_video_frames(video_path: str, num_frames: int = config.NUM_FRAMES) -> list[np.ndarray]:
    """Read video and uniformly sample frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        raise ValueError(f"Video has 0 frames: {video_path}")
        
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    
    current_idx = 0
    for target_idx in indices:
        while current_idx < target_idx:
            cap.grab()
            current_idx += 1
            
        ret, frame = cap.read()
        if not ret:
            if frames:
                frame = frames[-1].copy()
            else:
                frame = np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            current_idx += 1
            
        frames.append(frame)
        
    cap.release()
    return frames


def preprocess_frames(frames: list[np.ndarray], processor: VideoMAEImageProcessor) -> torch.Tensor:
    """Preprocess frames using VideoMAE processor."""
    result = processor(frames, return_tensors="pt")
    return result["pixel_values"][0]


class SlidingWindowBuffer:
    """Rolling frame buffer for real-time inference."""
    def __init__(self, window_size: int = config.NUM_FRAMES, stride: int = getattr(config, "WINDOW_STRIDE", 4)):
        self.window_size = window_size
        self.stride = stride
        self.buffer = deque(maxlen=window_size)
        self.frame_count = 0
    
    def add_frame(self, frame: np.ndarray) -> None:
        self.buffer.append(frame)
        self.frame_count += 1
    
    def is_ready(self) -> bool:
        return len(self.buffer) == self.window_size
    
    def should_predict(self) -> bool:
        return self.is_ready() and (self.frame_count % self.stride == 0)
    
    def get_frames(self) -> list[np.ndarray]:
        return list(self.buffer)


class VideoAugmentation:
    """Simple video augmentations for training."""
    def __init__(self, horizontal_flip: bool = True, color_jitter: bool = True):
        self.horizontal_flip = horizontal_flip
        self.color_jitter = color_jitter
    
    def __call__(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        aug_frames = frames.copy()
        
        if self.horizontal_flip and random.random() > 0.5:
            aug_frames = [cv2.flip(frame, 1) for frame in aug_frames]
            
        if self.color_jitter:
            alpha = 1.0 + random.uniform(-0.2, 0.2)
            beta = random.uniform(-20, 20)
            aug_frames = [cv2.convertScaleAbs(frame, alpha=alpha, beta=beta) for frame in aug_frames]
            
        return aug_frames
