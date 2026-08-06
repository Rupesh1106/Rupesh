import os
import argparse
import logging
import json

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from tqdm import tqdm

import config
from utils import setup_logging, create_label_mapping
from model import load_trained_model
from dataset import create_dataloaders
from visualizations import plot_confusion_matrix, plot_per_class_accuracy

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates the trained model on test data."""
    def __init__(self, checkpoint_path: str, num_labels: int):
        self.model = load_trained_model(checkpoint_path, num_labels)
        self.device = config.DEVICE
    
    def evaluate(self, dataloader) -> dict:
        """Run evaluation and return all metrics."""
        self.model.eval()
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                pixel_values = batch["pixel_values"].to(self.device)
                labels = batch["label"]
                
                outputs = self.model(pixel_values=pixel_values)
                preds = outputs.logits.argmax(dim=-1).cpu()
                
                all_preds.extend(preds.tolist())
                all_labels.extend(labels.tolist())
        
        metrics = {
            "accuracy": accuracy_score(all_labels, all_preds),
            "precision_macro": precision_score(all_labels, all_preds, average="macro", zero_division=0),
            "recall_macro": recall_score(all_labels, all_preds, average="macro", zero_division=0),
            "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
            "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        }
        
        cm = confusion_matrix(all_labels, all_preds)
        report = classification_report(all_labels, all_preds, zero_division=0)
        
        per_class_acc = {}
        for cls_idx in range(len(cm)):
            total = cm[cls_idx].sum()
            correct = cm[cls_idx, cls_idx]
            per_class_acc[cls_idx] = correct / total if total > 0 else 0.0
        
        return {
            "metrics": metrics,
            "confusion_matrix": cm,
            "classification_report": report,
            "per_class_accuracy": per_class_acc,
            "predictions": all_preds,
            "ground_truth": all_labels,
        }
    
    def save_results(self, results: dict, id2label: dict, output_dir: str = config.OUTPUT_DIR) -> None:
        """Save all evaluation results."""
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(config.FIGURE_DIR, exist_ok=True)
        
        metrics_file = os.path.join(output_dir, "metrics.json")
        with open(metrics_file, "w") as f:
            json.dump(results["metrics"], f, indent=4)
        
        csv_file = os.path.join(output_dir, "evaluation_results.csv")
        pd.DataFrame([results["metrics"]]).to_csv(csv_file, index=False)
        
        report_file = os.path.join(output_dir, "classification_report.txt")
        with open(report_file, "w") as f:
            f.write(results["classification_report"])
        
        class_names = [id2label[i] for i in range(len(id2label))]
        
        plot_confusion_matrix(
            results["confusion_matrix"], 
            class_names, 
            os.path.join(config.FIGURE_DIR, "confusion_matrix.png")
        )
        
        named_acc = {class_names[i]: results["per_class_accuracy"].get(i, 0.0) for i in range(len(id2label))}
        plot_per_class_accuracy(
            named_acc,
            os.path.join(config.FIGURE_DIR, "per_class_accuracy.png")
        )
        
        logger.info(f"Results saved to {output_dir}")
        logger.info(f"Figures saved to {config.FIGURE_DIR}")


def main():
    """Main function to run evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(config.CHECKPOINT_DIR, "best_model.pth"))
    args = parser.parse_args()
    
    logger_ = setup_logging(config.LOG_DIR)
    
    _, _, test_loader = create_dataloaders()
    
    label2id, id2label = create_label_mapping(os.path.join(config.DATASET_PATH, "UCF-101"), config.SELECTED_CLASSES)
    num_labels = len(label2id)
    
    evaluator = Evaluator(args.checkpoint, num_labels)
    results = evaluator.evaluate(test_loader)
    evaluator.save_results(results, id2label)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    for k, v in results["metrics"].items():
        print(f"  {k}: {v:.4f}")
    print("="*50)


if __name__ == "__main__":
    main()
