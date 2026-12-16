"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for MobileNetV2 ultrasound scans.
Generates visual heatmaps highlighting suspicious regions for Explainable AI (XAI).
"""

import base64
import io
import cv2
import numpy as np
import torch
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_module, _input, output):
            self.activations = output.detach()

        def backward_hook(_module, _grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, class_idx]
        score.backward()

        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        else:
            cam = np.zeros_like(cam)
        return cam


def overlay_gradcam(pil_img: Image.Image, cam: np.ndarray, alpha: float = 0.45):
    """Overlay Grad-CAM heatmap on original PIL image; return (base64_str, png_bytes)."""
    orig_rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = orig_rgb.shape

    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    blended = np.uint8((1 - alpha) * orig_rgb + alpha * heatmap_rgb)
    out_pil = Image.fromarray(blended)

    buf = io.BytesIO()
    out_pil.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    b64_str = base64.b64encode(png_bytes).decode("utf-8")
    return f"data:image/png;base64,{b64_str}", png_bytes
