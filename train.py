import os
import argparse
import logging
import time
import json

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from utils import (
    set_seed, setup_logging, AverageMeter, EarlyStopping,
    save_checkpoint, load_checkpoint, save_metrics_csv
)
from dataset import create_dataloaders
from model import create_model
from visualizations import plot_training_curves


logger = logging.getLogger(__name__)

class Trainer:
    """Trainer class handling the training and validation loops."""
    
    def __init__(self, num_labels: int, resume_from: str = None):
        self.device = config.DEVICE
        self.model = create_model(num_labels)
        self.model = self.model.to(self.device)
        
        if torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model)
        
        self.optimizer = AdamW(
            self.model.parameters(), 
            lr=config.LEARNING_RATE, 
            weight_decay=config.WEIGHT_DECAY
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=config.EPOCHS)
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = torch.amp.GradScaler(enabled=config.MIXED_PRECISION)
        
        os.makedirs(config.LOG_DIR, exist_ok=True)
        self.writer = SummaryWriter(log_dir=config.LOG_DIR)
        self.start_epoch = 0
        self.best_val_loss = float('inf')
        self.log_file = os.path.join(config.LOG_DIR, "training_logs.csv")
        
        if resume_from:
            self._resume(resume_from)
    
    def _resume(self, checkpoint_path: str) -> None:
        """Load checkpoint to resume training."""
        logger.info(f"Resuming from {checkpoint_path}")
        checkpoint = load_checkpoint(checkpoint_path, config.DEVICE)
        
        if isinstance(self.model, nn.DataParallel):
            self.model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if 'scaler_state_dict' in checkpoint and self.scaler.is_enabled():
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    
    def train_epoch(self, dataloader) -> tuple[float, float]:
        """Run one training epoch."""
        self.model.train()
        losses = AverageMeter()
        acc = AverageMeter()
        
        pbar = tqdm(dataloader, desc="Training")
        self.optimizer.zero_grad()
        
        for i, batch in enumerate(pbar):
            pixel_values = batch["pixel_values"].to(self.device)
            targets = batch["label"].to(self.device)
            
            with torch.amp.autocast("cuda", enabled=config.MIXED_PRECISION):
                outputs = self.model(pixel_values=pixel_values)
                logits = outputs.logits
                loss = self.criterion(logits, targets)
                loss = loss / config.GRADIENT_ACCUMULATION_STEPS
            
            self.scaler.scale(loss).backward()
            
            if (i + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0 or (i + 1) == len(dataloader):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
            
            preds = logits.argmax(dim=1)
            batch_acc = (preds == targets).float().mean().item()
            
            # Multiply by accumulation steps to get true loss value
            losses.update(loss.item() * config.GRADIENT_ACCUMULATION_STEPS, inputs.size(0))
            acc.update(batch_acc, inputs.size(0))
            
            pbar.set_postfix({"Loss": f"{losses.avg:.4f}", "Acc": f"{acc.avg:.4f}"})
            
        return losses.avg, acc.avg
    
    def validate(self, dataloader) -> tuple[float, float]:
        """Run validation loop."""
        self.model.eval()
        losses = AverageMeter()
        acc = AverageMeter()
        
        pbar = tqdm(dataloader, desc="Validation")
        with torch.no_grad():
            for batch in pbar:
                pixel_values = batch["pixel_values"].to(self.device)
                targets = batch["label"].to(self.device)
                
                with torch.amp.autocast("cuda", enabled=config.MIXED_PRECISION):
                    outputs = self.model(pixel_values=pixel_values)
                    logits = outputs.logits
                    loss = self.criterion(logits, targets)
                
                preds = logits.argmax(dim=1)
                batch_acc = (preds == targets).float().mean().item()
                
                losses.update(loss.item(), pixel_values.size(0))
                acc.update(batch_acc, pixel_values.size(0))
                
                pbar.set_postfix({"Loss": f"{losses.avg:.4f}", "Acc": f"{acc.avg:.4f}"})
                
        return losses.avg, acc.avg
    
    def fit(self, train_loader, val_loader) -> None:
        """Run the full training process."""
        early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE)
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        
        header = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr", "time_sec"]
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w') as f:
                f.write(",".join(header) + "\n")
        
        for epoch in range(self.start_epoch, config.EPOCHS):
            logger.info(f"Epoch {epoch + 1}/{config.EPOCHS}")
            start_time = time.time()
            
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            
            self.scheduler.step()
            lr = self.scheduler.get_last_lr()[0]
            epoch_time = time.time() - start_time
            
            logger.info(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {lr:.6f}")
            
            metrics = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "lr": lr,
                "time_sec": epoch_time
            }
            save_metrics_csv(self.log_file, metrics)
            
            self.writer.add_scalar("Loss/Train", train_loss, epoch)
            self.writer.add_scalar("Loss/Validation", val_loss, epoch)
            self.writer.add_scalar("Accuracy/Train", train_acc, epoch)
            self.writer.add_scalar("Accuracy/Validation", val_acc, epoch)
            self.writer.add_scalar("Learning_Rate", lr, epoch)
            
            model_state = self.model.module.state_dict() if isinstance(self.model, nn.DataParallel) else self.model.state_dict()
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model_state,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'scaler_state_dict': self.scaler.state_dict(),
                'best_val_loss': min(val_loss, self.best_val_loss)
            }
            
            save_checkpoint(checkpoint, os.path.join(config.CHECKPOINT_DIR, "latest_model.pth"))
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                save_checkpoint(checkpoint, os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
                logger.info("Saved new best model.")
            
            if early_stopping(val_loss):
                logger.info("Early stopping triggered")
                break
        
        self.writer.close()
        logger.info("Training complete. Generating plots.")
        plot_training_curves(self.log_file, config.FIGURE_DIR)


def get_num_labels(train_loader) -> int:
    """Robustly determine the number of classes from the dataloader or config."""
    if hasattr(config, 'NUM_CLASSES'):
        return config.NUM_CLASSES
        
    if hasattr(config, 'LABEL_MAP_FILE') and os.path.exists(config.LABEL_MAP_FILE):
        with open(config.LABEL_MAP_FILE, 'r') as f:
            return len(json.load(f))
            
    dataset = train_loader.dataset
    if hasattr(dataset, 'dataset'):
        dataset = dataset.dataset
        
    if hasattr(dataset, 'classes'):
        return len(dataset.classes)
    elif hasattr(dataset, 'labels'):
        return len(set(dataset.labels))
    else:
        raise ValueError("Could not determine number of labels. Please define NUM_CLASSES in config.")


def main():
    parser = argparse.ArgumentParser(description="Train VideoMAE model")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    
    if args.epochs: config.EPOCHS = args.epochs
    if args.batch_size: config.BATCH_SIZE = args.batch_size
    if args.lr: config.LEARNING_RATE = args.lr
    
    setup_logging(config.LOG_DIR)
    set_seed(config.SEED)
    
    train_loader, val_loader, test_loader = create_dataloaders(config.BATCH_SIZE)
    num_labels = get_num_labels(train_loader)
    logger.info(f"Detected {num_labels} classes.")
    
    trainer = Trainer(num_labels=num_labels, resume_from=args.resume)
    trainer.fit(train_loader, val_loader)

if __name__ == "__main__":
    main()
