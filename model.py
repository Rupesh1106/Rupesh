import logging
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import VideoMAEForVideoClassification

import config

logger = logging.getLogger(__name__)


def create_model(num_labels: int, freeze_backbone: bool = config.FREEZE_BACKBONE) -> VideoMAEForVideoClassification:
    """Load pretrained VideoMAE and configure for fine-tuning."""
    logger.info(f"Loading pretrained model {config.MODEL_NAME}")
    model = VideoMAEForVideoClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=num_labels,
        ignore_mismatched_sizes=True
    )
    
    if freeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
                
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total params: {total_params:,} | Trainable: {trainable_params:,}")
    
    model = model.to(config.DEVICE)
    return model


def load_trained_model(checkpoint_path: str, num_labels: int) -> VideoMAEForVideoClassification:
    """Load model from saved checkpoint."""
    logger.info(f"Loading trained model from {checkpoint_path}")
    model = create_model(num_labels=num_labels, freeze_backbone=False)
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model.to(config.DEVICE)


def export_to_onnx(model: nn.Module, output_path: str,
                   num_frames: int = config.NUM_FRAMES,
                   image_size: int = config.IMAGE_SIZE) -> None:
    """Export model to ONNX format."""
    logger.info(f"Exporting model to ONNX: {output_path}")
    dummy_input = torch.randn(1, num_frames, 3, image_size, image_size, device=config.DEVICE)
    model.eval()
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    logger.info("ONNX export successful.")


def export_to_torchscript(model: nn.Module, output_path: str,
                          num_frames: int = config.NUM_FRAMES,
                          image_size: int = config.IMAGE_SIZE) -> None:
    """Export model to TorchScript."""
    logger.info(f"Exporting model to TorchScript: {output_path}")
    dummy_input = torch.randn(1, num_frames, 3, image_size, image_size, device=config.DEVICE)
    model.eval()
    traced_model = torch.jit.trace(model, dummy_input, strict=False)
    traced_model.save(output_path)
    logger.info("TorchScript export successful.")


def quantize_model(model: nn.Module) -> nn.Module:
    """Apply dynamic quantization for faster CPU inference."""
    logger.info("Applying dynamic quantization")
    model.to("cpu")
    quantized_model = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )
    return quantized_model


class GradCAMVideoMAE:
    """Grad-CAM visualization for VideoMAE."""
    
    def __init__(self, model: VideoMAEForVideoClassification):
        self.model = model
        self.activations = None
        self.gradients = None
        # Register hooks on last encoder layer's layernorm_before
        target = model.videomae.encoder.layer[-1].layernorm_before
        target.register_forward_hook(self._save_activation)
        target.register_full_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate(self, pixel_values: torch.Tensor, target_class: int = None) -> tuple:
        """Generate Grad-CAM heatmaps."""
        self.model.eval()
        pixel_values.requires_grad = True
        self.model.zero_grad()
        
        outputs = self.model(pixel_values)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        
        if target_class is None:
            target_class = preds[0].item()
            
        score = logits[0, target_class]
        score.backward()
        
        # Reshape activations and gradients
        # Shape before: (B, 1568, 768), Shape after: (B, 768, 8, 14, 14)
        B, seq_len, C = self.activations.shape
        t, h, w = 8, 14, 14
        
        acts = self.activations.permute(0, 2, 1).view(B, C, t, h, w)
        grads = self.gradients.permute(0, 2, 1).view(B, C, t, h, w)
        
        # Global average pooling of gradients
        weights = torch.mean(grads, dim=(2, 3, 4), keepdim=True)
        
        # Weighted sum and ReLU
        cam = torch.sum(weights * acts, dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Interpolate to match original video dimensions (B, 1, num_frames, image_size, image_size)
        num_frames = pixel_values.shape[1]
        image_size = pixel_values.shape[-1]
        
        cam_interpolated = F.interpolate(
            cam, size=(num_frames, image_size, image_size),
            mode='trilinear', align_corners=False
        )
        
        cam_normalized = cam_interpolated.squeeze().cpu().numpy()
        cam_normalized = (cam_normalized - np.min(cam_normalized)) / (np.max(cam_normalized) + 1e-8)
        
        return cam_normalized, target_class

    def visualize(self, frames: list, heatmaps: np.ndarray, output_path: str = None) -> list:
        """Overlay heatmap on original frames."""
        overlaid_frames = []
        
        for i in range(len(frames)):
            frame = frames[i]
            if isinstance(frame, torch.Tensor):
                frame = frame.cpu().numpy().transpose(1, 2, 0)
                frame = (frame - frame.min()) / (frame.max() - frame.min())
                frame = (frame * 255).astype(np.uint8)
                
            heatmap = heatmaps[i]
            heatmap_uint8 = np.uint8(255 * heatmap)
            heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            
            # Blend frame and heatmap
            if frame.shape[:2] != heatmap_colored.shape[:2]:
                heatmap_colored = cv2.resize(heatmap_colored, (frame.shape[1], frame.shape[0]))
                
            blended = cv2.addWeighted(frame, 0.6, heatmap_colored, 0.4, 0)
            overlaid_frames.append(blended)
            
        if output_path is not None:
            h, w = overlaid_frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, 8.0, (w, h))
            for f in overlaid_frames:
                out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            out.release()
            
        return overlaid_frames
