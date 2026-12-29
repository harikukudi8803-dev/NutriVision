"""Lightweight Grad-CAM heatmap generator for EfficientNet-B0 food crops."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def generate_gradcam_overlay(
    classifier,
    image: Image.Image,
    class_index: int | None = None,
    alpha: float = 0.42,
) -> Image.Image:
    """Compute a Grad-CAM heatmap on EfficientNet-B0's final conv block."""
    rgb_image = image.convert("RGB")
    input_tensor = classifier.transform(rgb_image).unsqueeze(0).to(classifier.device)
    input_tensor.requires_grad_(True)

    activations = []
    gradients = []

    target_layer = classifier.model.features[-1]

    def forward_hook(_module, _inp, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(forward_hook)
    h_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        classifier.model.zero_grad(set_to_none=True)
        logits = classifier.model(input_tensor)
        if class_index is None:
            class_index = int(torch.argmax(logits, dim=1).item())
        score = logits[0, class_index]
        score.backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    acts = activations[0][0]      # [C, H, W]
    grads = gradients[0][0]       # [C, H, W]
    weights = grads.mean(dim=(1, 2))

    cam = torch.zeros(acts.shape[1:], device=acts.device)
    for w, a in zip(weights, acts):
        cam += w * a

    cam = torch.relu(cam).cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()

    orig_w, orig_h = rgb_image.size
    cam_resized = cv2.resize(cam, (orig_w, orig_h))
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    orig_np = np.array(rgb_image, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * orig_np + alpha * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
