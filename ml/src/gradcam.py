import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import base64
import io

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()
        self.features = None
        self.forward_handle = target_layer.register_forward_hook(self._save_features)
    
    def _save_features(self, module, input, output):
        self.features = output

    def close(self):
        self.forward_handle.remove()
        self.features = None

    def generate(self, input_tensor, class_idx=None, model_args=(), model_kwargs=None):
        self.features = None
        target_size = tuple(input_tensor.shape[-2:]) if input_tensor.ndim >= 4 else (256, 256)
        with torch.enable_grad():
            output = self.model(input_tensor, *model_args, **(model_kwargs or {}))
            if class_idx is None:
                class_idx = output.argmax(dim=1).item()
            if self.features is None:
                raise RuntimeError("GradCAM target layer did not capture activations.")
            if not self.features.requires_grad:
                raise RuntimeError("GradCAM target layer activations do not require gradients.")

            target_score = output[0, class_idx]
            gradients = torch.autograd.grad(target_score, self.features)[0]

        weights = gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.features.detach()).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=target_size, mode='bilinear', align_corners=False)
        cam = cam.squeeze(0).squeeze(0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy()

def overlay_heatmap(original_image, heatmap, alpha=0.4):
    target_h, target_w = heatmap.shape[:2]
    img = original_image.convert("RGB").resize((target_w, target_h))
    img_np = np.array(img, dtype=np.float32)
    heatmap_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB).astype(np.float32)
    overlay = np.clip(img_np * (1.0 - alpha) + heatmap_colored * alpha, 0, 255).astype(np.uint8)
    overlay_pil = Image.fromarray(overlay)
    buffer = io.BytesIO()
    overlay_pil.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')