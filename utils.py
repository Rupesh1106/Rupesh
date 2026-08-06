import os
import csv
import time
import random
import logging
import torch
import numpy as np

def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def setup_logging(log_dir: str, name: str = "action_recognition") -> logging.Logger:
    """Configure logging to file and console."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        log_file = os.path.join(log_dir, "training.log")
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
    return logger

class AverageMeter:
    """Track running average of a metric."""
    def __init__(self):
        self.reset()
        
    def reset(self) -> None:
        self.val = 0.0
        self._avg = 0.0
        self.sum = 0.0
        self.count = 0
        
    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self._avg = self.sum / self.count
        
    @property
    def avg(self) -> float:
        return self._avg

class EarlyStopping:
    """Early stopping with patience."""
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.should_stop

def save_checkpoint(state: dict, filepath: str) -> None:
    """Save training checkpoint."""
    torch.save(state, filepath)

def load_checkpoint(filepath: str, device: torch.device) -> dict:
    """Load training checkpoint."""
    return torch.load(filepath, map_location=device)

def save_metrics_csv(filepath: str, metrics: dict, header: bool = False) -> None:
    """Append metrics to CSV file."""
    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics.keys())
        if header or not file_exists:
            writer.writeheader()
        writer.writerow(metrics)

def create_label_mapping(dataset_path: str, selected_classes: list = None) -> tuple[dict, dict]:
    """Scan dataset directory and create label mappings."""
    if not os.path.exists(dataset_path):
        return {}, {}
        
    classes = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    
    if selected_classes:
        classes = [c for c in classes if c in selected_classes]
        
    classes.sort()
    
    label2id = {name: idx for idx, name in enumerate(classes)}
    id2label = {idx: name for idx, name in enumerate(classes)}
    
    return label2id, id2label
