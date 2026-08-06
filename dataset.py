import os
import ssl
import logging
import zipfile
from pathlib import Path
import random
import requests
import urllib3

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

import config
from utils import create_label_mapping, set_seed
from preprocessing import read_video_frames, preprocess_frames, get_image_processor, VideoAugmentation

logger = logging.getLogger(__name__)

# Suppress SSL warnings for UCF server with expired cert
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def download_ucf101(target_dir: str = config.DATASET_PATH) -> None:
    """Download and extract UCF101 dataset."""
    os.makedirs(target_dir, exist_ok=True)
    ucf_dir = os.path.join(target_dir, "UCF-101")
    
    if os.path.exists(ucf_dir):
        logger.info(f"UCF-101 directory already exists at {ucf_dir}")
    else:
        rar_path = os.path.join(target_dir, "UCF101.rar")
        if not os.path.exists(rar_path):
            logger.info(f"Downloading UCF101.rar to {rar_path} (this may take a while, ~6.5 GB)")
            response = requests.get(config.UCF101_URL, stream=True, verify=False)
            response.raise_for_status()
            total_size = int(response.headers.get('content-length', 0))
            with open(rar_path, 'wb') as f, tqdm(
                desc="UCF101.rar", total=total_size, unit='iB', unit_scale=True
            ) as bar:
                for data in response.iter_content(chunk_size=8192):
                    size = f.write(data)
                    bar.update(size)
                    
        try:
            import rarfile
            logger.info("Extracting UCF101.rar...")
            with rarfile.RarFile(rar_path) as rf:
                rf.extractall(target_dir)
        except (ImportError, RuntimeError) as e:
            logger.warning(f"Could not extract {rar_path} automatically. Error: {e}")
            logger.warning("Please install unrar/rarfile or extract UCF101.rar manually to: " + target_dir)
            raise

    splits_dir = os.path.join(target_dir, "ucfTrainTestlist")
    if not os.path.exists(splits_dir):
        zip_path = os.path.join(target_dir, "ucfTrainTestlist.zip")
        if not os.path.exists(zip_path):
            logger.info(f"Downloading splits to {zip_path}")
            response = requests.get(config.UCF101_SPLITS_URL, stream=True, verify=False)
            response.raise_for_status()
            with open(zip_path, 'wb') as f:
                for data in response.iter_content(chunk_size=8192):
                    f.write(data)
        
        logger.info("Extracting splits...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(target_dir)


def parse_split_file(split_file: str, dataset_root: str, label2id: dict) -> tuple[list[str], list[int]]:
    """Parse UCF101 train/test split file."""
    video_paths = []
    labels = []
    
    with open(split_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
                
            path_part = parts[0]
            class_name = path_part.split('/')[0]
            
            if hasattr(config, "SELECTED_CLASSES") and config.SELECTED_CLASSES:
                if class_name not in config.SELECTED_CLASSES:
                    continue
                
            abs_path = os.path.join(dataset_root, "UCF-101", path_part)
            if class_name in label2id:
                video_paths.append(abs_path)
                labels.append(label2id[class_name])
                
    return video_paths, labels


class UCF101Dataset(Dataset):
    """PyTorch dataset for UCF101."""
    def __init__(self, video_paths: list[str], labels: list[int],
                 num_frames: int = config.NUM_FRAMES, augment: bool = False):
        self.video_paths = video_paths
        self.labels = labels
        self.num_frames = num_frames
        self.processor = get_image_processor()
        self.augmentation = VideoAugmentation() if augment else None
    
    def __len__(self) -> int:
        return len(self.video_paths)
    
    def __getitem__(self, idx: int) -> dict:
        try:
            frames = read_video_frames(self.video_paths[idx], self.num_frames)
            if self.augmentation:
                frames = self.augmentation(frames)
            pixel_values = preprocess_frames(frames, self.processor)
            return {"pixel_values": pixel_values, "label": self.labels[idx]}
        except Exception as e:
            logger.error(f"Error loading {self.video_paths[idx]}: {e}")
            new_idx = random.randint(0, len(self) - 1)
            return self.__getitem__(new_idx)


def create_dataloaders(batch_size: int = config.BATCH_SIZE) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test dataloaders."""
    ucf_dir = os.path.join(config.DATASET_PATH, "UCF-101")
    if not os.path.exists(ucf_dir):
        print("Dataset not found. Downloading...")
        download_ucf101()
    else:
        print("Using existing dataset.")
    
    ucf_dir = os.path.join(config.DATASET_PATH, "UCF-101")
    label2id, id2label = create_label_mapping(ucf_dir, config.SELECTED_CLASSES)
    config.label2id = label2id
    config.id2label = id2label
    
    splits_dir = os.path.join(config.DATASET_PATH, "ucfTrainTestlist")
    train_split_file = os.path.join(splits_dir, "trainlist01.txt")
    test_split_file = os.path.join(splits_dir, "testlist01.txt")
    
    train_paths, train_labels = parse_split_file(train_split_file, config.DATASET_PATH, label2id)
    test_paths, test_labels = parse_split_file(test_split_file, config.DATASET_PATH, label2id)
    
    full_train_dataset = UCF101Dataset(train_paths, train_labels, augment=True)
    test_dataset = UCF101Dataset(test_paths, test_labels, augment=False)
    
    train_size = int(config.TRAIN_SPLIT * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(config.SEED)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=config.NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=config.NUM_WORKERS)
    
    return train_loader, val_loader, test_loader
