import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_training_curves(log_csv: str, output_dir: str) -> None:
    """Generate training curves from log CSV."""
    if not os.path.exists(log_csv):
        print(f"Log file {log_csv} not found.")
        return
        
    df = pd.read_csv(log_csv)
    os.makedirs(output_dir, exist_ok=True)
    
    plt.style.use('dark_background')
    
    # 1. Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(df['epoch'], df['train_loss'], label='Train Loss', marker='o')
    plt.plot(df['epoch'], df['val_loss'], label='Val Loss', marker='o')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Accuracy Curve
    plt.figure(figsize=(10, 6))
    plt.plot(df['epoch'], df['train_acc'], label='Train Acc', marker='o')
    plt.plot(df['epoch'], df['val_acc'], label='Val Acc', marker='o')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'accuracy_curve.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Learning Rate
    plt.figure(figsize=(10, 6))
    plt.plot(df['epoch'], df['lr'], label='Learning Rate', color='orange', marker='o')
    plt.title('Learning Rate Schedule')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'lr_schedule.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Combined Overview
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    axes[0, 0].plot(df['epoch'], df['train_loss'], label='Train', marker='o')
    axes[0, 0].plot(df['epoch'], df['val_loss'], label='Val', marker='o')
    axes[0, 0].set_title('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(df['epoch'], df['train_acc'], label='Train', marker='o')
    axes[0, 1].plot(df['epoch'], df['val_acc'], label='Val', marker='o')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(df['epoch'], df['lr'], label='LR', color='orange', marker='o')
    axes[1, 0].set_title('Learning Rate')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].axis('off')  # Empty subplot
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'combined_overview.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: str) -> None:
    """Plot confusion matrix as heatmap."""
    num_classes = len(class_names)
    fig_size = max(10, num_classes * 0.5)
    font_size = 10 if num_classes <= 20 else max(6, 12 - (num_classes // 10))
    
    plt.style.use('dark_background')
    plt.figure(figsize=(fig_size, fig_size))
    
    sns.heatmap(cm, annot=(num_classes <= 20), fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": font_size})
                
    plt.title('Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=font_size)
    plt.yticks(rotation=0, fontsize=font_size)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_per_class_accuracy(accuracies: dict[str, float], output_path: str) -> None:
    """Plot per-class accuracy as horizontal bar chart."""
    plt.style.use('dark_background')
    
    sorted_acc = dict(sorted(accuracies.items(), key=lambda item: item[1]))
    classes = list(sorted_acc.keys())
    acc_values = list(sorted_acc.values())
    
    fig_height = max(8, len(classes) * 0.3)
    plt.figure(figsize=(10, fig_height))
    
    norm = plt.Normalize(0, max(acc_values) if acc_values else 1)
    colors = plt.cm.viridis(norm(acc_values))
    
    bars = plt.barh(classes, acc_values, color=colors)
    plt.xlabel('Accuracy', fontsize=12)
    plt.title('Per-Class Accuracy', fontsize=14)
    plt.grid(axis='x', alpha=0.3)
    
    for bar in bars:
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height()/2, 
                 f'{width:.2f}', va='center', ha='left', fontsize=9)
                 
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
