"""Reconstruct standard torchvision/timm classifiers, run inference, and compute Grad-CAM."""
from collections.abc import Mapping
from functools import lru_cache
import os
import threading

_GRADCAM_LOCK = threading.Lock()


@lru_cache(maxsize=3)
def load_model(path, modified, architecture):
    import torch

    if architecture == "swin_tiny":
        import timm
        network = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=4)
    else:
        from torchvision import models
        network = getattr(models, architecture)(weights=None, num_classes=4)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, Mapping):
        for key in ("state_dict", "model_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], Mapping):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, Mapping) or not checkpoint or not all(
            isinstance(k, str) and torch.is_tensor(v) for k, v in checkpoint.items()):
        raise ValueError("Checkpoint phải chứa state_dict của mô hình.")
    if all(k.startswith("module.") for k in checkpoint):
        checkpoint = {k.removeprefix("module."): v for k, v in checkpoint.items()}
    if architecture == "resnet50" and {"fc.1.weight", "fc.1.bias"} <= checkpoint.keys():
        network.fc = torch.nn.Sequential(torch.nn.Dropout(0.3), network.fc)
    network.load_state_dict(checkpoint, strict=True)
    setting = os.environ.get("NEUROSCAN_DEVICE", "auto").lower()
    if setting not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("NEUROSCAN_DEVICE phải là auto, cpu, cuda hoặc mps.")
    if setting == "auto":
        setting = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return network.eval().to(setting)


def infer(network, arr):
    import torch
    device = next(network.parameters()).device
    with torch.inference_mode():
        return network(torch.from_numpy(arr).to(device)).detach().cpu().numpy().astype(float)


def _target_layer(network, architecture):
    if architecture == "resnet50":
        return network.layer4[-1], "Grad-CAM (ResNet50 · layer4)"
    if architecture == "efficientnet_b0":
        return network.features[-1], "Grad-CAM (EfficientNetB0 · features[-1])"
    if architecture == "swin_tiny" or hasattr(network, "norm"):
        return network.norm, "Grad-CAM (Swin Transformer · norm)"
    if hasattr(network, "features"):
        return network.features[-1], f"Grad-CAM ({architecture} · features[-1])"
    raise ValueError(f"Chưa hỗ trợ Grad-CAM cho kiến trúc {architecture}.")


def _to_nchw(tensor):
    if tensor.ndim == 4:
        # NHWC (e.g. timm Swin norm: [1, 7, 7, 768]) -> NCHW
        if tensor.shape[1] == tensor.shape[2] and tensor.shape[3] > tensor.shape[1]:
            return tensor.permute(0, 3, 1, 2)
        return tensor
    if tensor.ndim == 3:
        b, seq, ch = tensor.shape
        side = int(round(seq ** 0.5))
        if side * side == seq:
            return tensor.reshape(b, side, side, ch).permute(0, 3, 1, 2)
    raise ValueError(f"Không chuyển được feature map kích thước {tuple(tensor.shape)} sang NCHW.")


def gradcam(network, arr, architecture, class_idx=None):
    """Compute forward logits and normalized 2D Grad-CAM map in [0, 1] at input resolution."""
    import torch
    import torch.nn.functional as F

    device = next(network.parameters()).device
    target_module, method_name = _target_layer(network, architecture)
    height, width = int(arr.shape[-2]), int(arr.shape[-1])

    with _GRADCAM_LOCK:
        activations = []
        gradients = []

        def fwd_hook(_module, _inp, output):
            activations.append(output)

        def bwd_hook(_module, _grad_in, grad_out):
            gradients.append(grad_out[0])

        h_fwd = target_module.register_forward_hook(fwd_hook)
        h_bwd = target_module.register_full_backward_hook(bwd_hook)
        try:
            network.eval()
            network.zero_grad(set_to_none=True)
            with torch.enable_grad():
                x = torch.from_numpy(arr).to(device).requires_grad_(True)
                logits = network(x)
                idx = int(logits.argmax(dim=1).item()) if class_idx is None else int(class_idx)
                score = logits[0, idx]
                score.backward()

            if not activations or not gradients:
                raise ValueError("Không thu được gradient từ lớp mục tiêu để tính Grad-CAM.")

            act = _to_nchw(activations[0].detach())
            grad = _to_nchw(gradients[0].detach())
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(height, width), mode="bilinear", align_corners=False)
            cam_np = cam[0, 0].cpu().numpy()
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max > cam_min:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = cam_np * 0.0
            logits_np = logits.detach().cpu().numpy().astype(float)
            return logits_np, cam_np.astype("float32"), idx, method_name
        finally:
            h_fwd.remove()
            h_bwd.remove()
            network.zero_grad(set_to_none=True)
