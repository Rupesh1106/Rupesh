import os
import torch

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = r"E:\Projects\Video Action Recognition sys\dataset\UCF101"
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
FIGURE_DIR = os.path.join(PROJECT_ROOT, "figures")

# Model
MODEL_NAME = "MCG-NJU/videomae-base"
NUM_FRAMES = 16
IMAGE_SIZE = 224

# Training
BATCH_SIZE = 2
EPOCHS = 3
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
GRADIENT_ACCUMULATION_STEPS = 4
EARLY_STOPPING_PATIENCE = 5
FREEZE_BACKBONE = False
MIXED_PRECISION = True

# Inference
WINDOW_SIZE = 16
WINDOW_STRIDE = 8
CONFIDENCE_THRESHOLD = 0.3

# Data
NUM_WORKERS = 2
SEED = 42
TRAIN_SPLIT = 0.9  # 90% train, 10% val from official train set
SELECTED_CLASSES = ["ApplyEyeMakeup", "Basketball", "BenchPress", "Biking", "Bowling"]

# Normalization (ImageNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# UCF101 URLs
UCF101_URL = "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"
UCF101_SPLITS_URL = "https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip"

# Auto-create directories
for _dir in [DATASET_PATH, CHECKPOINT_DIR, OUTPUT_DIR, LOG_DIR, FIGURE_DIR]:
    os.makedirs(_dir, exist_ok=True)
