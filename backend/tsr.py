"""
Traffic Sign Recognition System - Complete Expert Ensemble Edition
================================================================

This module provides a standalone, comprehensive implementation of a 
Traffic Sign Recognition (TSR) system based on a 5-expert ensemble.
Includes training, synthesis, and high-performance inference logic.

Modalities: RGB, Grayscale, GCN, LCN, CLAHE
"""

import os
import gc
import cv2
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import concurrent.futures
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================

TOTAL_SIGN_CLASSES = 43
IMAGE_SIZE = (32, 32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HARD_CLASS_IDS = [27, 19, 29, 40, 21, 36, 30, 20, 32, 39, 26]

SIGN_CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing veh over 3.5 tons", "Right-of-way at intersection",
    "Priority road", "Yield", "Stop", "No vehicles",
    "Veh > 3.5 tons prohibited", "No entry", "General caution",
    "Dangerous curve left", "Dangerous curve right", "Double curve",
    "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End speed + passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left",
    "Keep right", "Keep left", "Roundabout mandatory",
    "End of no passing", "End no passing veh over 3.5 tons",
]

# ==============================================================================
# 2. MODALITY SYNTHESIS ENGINE
# ==============================================================================

_CLAHE_OBJ = None
_LCN_KERNEL = {}

def get_clahe():
    global _CLAHE_OBJ
    if _CLAHE_OBJ is None:
        _CLAHE_OBJ = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return _CLAHE_OBJ

def get_lcn_kernel(size, device):
    global _LCN_KERNEL
    key = (size, device)
    if key not in _LCN_KERNEL:
        _LCN_KERNEL[key] = torch.ones((1, 1, size, size), device=device) / (size**2)
    return _LCN_KERNEL[key]

def rgb_to_luminance(rgb_tensor):
    """Converts RGB tensor [B, 3, H, W] to Grayscale [B, 1, H, W]."""
    weights = torch.tensor([0.299, 0.587, 0.114], device=rgb_tensor.device).view(1, 3, 1, 1)
    return torch.sum(rgb_tensor * weights, dim=1, keepdim=True)

def apply_cv2_clahe(tensor):
    """Parallelized OpenCV CLAHE application."""
    device = tensor.device
    imgs_np = (tensor.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    clahe = get_clahe()
    
    def process_single(img):
        ch_outputs = [clahe.apply(img[:, :, i]) for i in range(3)]
        return np.stack(ch_outputs, axis=-1)
        
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        processed_imgs = list(executor.map(process_single, imgs_np))
        
    res_tensor = torch.from_numpy(np.array(processed_imgs)).float() / 255.0
    return res_tensor.permute(0, 3, 1, 2).to(device)

def synthesize_modality(raw_imgs_tensor, modality_index):
    """Synthesizes one of the 5 MCDNN modalities."""
    device = raw_imgs_tensor.device
    if modality_index == -1: # RGB
        return raw_imgs_tensor
    elif modality_index == 0: # Gray
        return rgb_to_luminance(raw_imgs_tensor)
    elif modality_index == 1: # GCN (Global Contrast Normalization)
        mean = raw_imgs_tensor.mean(dim=(1, 2, 3), keepdim=True)
        var = raw_imgs_tensor.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
        return (raw_imgs_tensor - mean) / torch.sqrt(var + 0.1)
    elif modality_index == 2: # LCN (Local Contrast Normalization)
        gray = rgb_to_luminance(raw_imgs_tensor)
        kernel_size = 7
        kernel = get_lcn_kernel(kernel_size, device)
        local_mean = F.conv2d(gray, kernel, padding=kernel_size//2)
        local_diff = gray - local_mean
        local_var = F.conv2d(local_diff**2, kernel, padding=kernel_size//2)
        local_std = torch.sqrt(local_var + 1e-6)
        res = torch.clamp(local_diff / (local_std + 1e-6), -3.0, 3.0)
        return res
    elif modality_index == 3: # CLAHE
        return apply_cv2_clahe(raw_imgs_tensor)
    return raw_imgs_tensor

# ==============================================================================
# 3. NEURAL NETWORK COMPONENTS
# ==============================================================================

class DropPath(nn.Module):
    """Stochastic Depth layer."""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0. or not self.training: return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device).floor()
        return x.div(keep_prob) * random_tensor

class EMABlock(nn.Module):
    """Efficient Multi-Scale Attention block."""
    def __init__(self, channels, groups=None):
        super().__init__()
        if groups is None:
            if channels <= 64: self.groups = 4
            elif channels <= 128: self.groups = 8
            elif channels <= 512: self.groups = 16
            else: self.groups = 32
        else: self.groups = groups
        
        group_chs = channels // self.groups
        self.conv1x1 = nn.Sequential(nn.Conv2d(group_chs, group_chs, 1, bias=False), nn.BatchNorm2d(group_chs), nn.SiLU(True))
        self.conv3x3_fine = nn.Sequential(nn.Conv2d(group_chs, group_chs, 3, padding=1, groups=group_chs, bias=False), nn.BatchNorm2d(group_chs), nn.SiLU(True))
        self.conv3x3_structural = nn.Sequential(nn.Conv2d(group_chs, group_chs, 3, padding=2, dilation=2, groups=group_chs, bias=False), nn.BatchNorm2d(group_chs), nn.SiLU(True))
        self.sig = nn.Sigmoid()
        self.mixer = nn.Sequential(nn.Conv2d(channels, channels, 1, groups=(4 if channels >= 512 else 1), bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        b, c, h, w = x.size()
        g_c = c // self.groups
        x_s = x.view(b, self.groups, g_c, h, w).transpose(1, 2).contiguous().view(b * self.groups, g_c, h, w)
        w1, w2 = self.sig(self.conv1x1(F.adaptive_avg_pool2d(x_s, (h, 1)))), self.sig(self.conv1x1(F.adaptive_avg_pool2d(x_s, (1, w))))
        f = (self.conv3x3_fine(x_s) + self.conv3x3_structural(x_s)) * w1 * w2
        return self.mixer(f.view(b, c, h, w))

class ResidualBlock(nn.Module):
    """Standard Residual Block with EMA integration."""
    def __init__(self, in_c, out_c, stride=1, use_ema=True, drop_path=0.0):
        super().__init__()
        self.use_ema = use_ema
        self.primary_conv_1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.norm_1 = nn.BatchNorm2d(out_c)
        self.primary_conv_2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.norm_2 = nn.BatchNorm2d(out_c)
        self.ema_module = EMABlock(out_c) if use_ema else nn.Identity()
        self.identity_shortcut = nn.Identity() if stride == 1 and in_c == out_c else nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
        self.drop = DropPath(drop_path)

    def forward(self, x):
        res = F.silu(self.norm_1(self.primary_conv_1(x)))
        res = self.norm_2(self.primary_conv_2(res))
        if self.use_ema: res = self.ema_module(res)
        return F.silu(self.drop(res) + self.identity_shortcut(x))

class DeepResidualExpert(nn.Module):
    """MCDNN Expert Architecture."""
    def __init__(self, dropout_rate=0.4, hidden_units=128, in_channels=3):
        super().__init__()
        self.initial_layer = nn.Sequential(nn.Conv2d(in_channels, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(True), ResidualBlock(64, 64))
        self.stage_1 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128))
        self.stage_2 = nn.Sequential(ResidualBlock(128, 256, stride=2), ResidualBlock(256, 256))
        self.stage_3 = nn.Sequential(ResidualBlock(256, 512, stride=2), ResidualBlock(512, 512))
        self.classifier = nn.Sequential(nn.Linear(128+256+512, hidden_units), nn.SiLU(True), nn.Dropout(dropout_rate), nn.Linear(hidden_units, TOTAL_SIGN_CLASSES))

    def forward(self, x, return_features=False):
        x = self.initial_layer(x)
        f1 = self.stage_1(x)
        f2 = self.stage_2(f1)
        f3 = self.stage_3(f2)
        pooled = torch.cat([F.adaptive_avg_pool2d(f1, 1).flatten(1), F.adaptive_avg_pool2d(f2, 1).flatten(1), F.adaptive_avg_pool2d(f3, 1).flatten(1)], dim=1)
        return pooled if return_features else self.classifier(pooled)

class TeacherEnsemble(nn.Module):
    """Fuses predictions from 5 experts using certainty weighting."""
    def __init__(self, experts_list):
        super().__init__()
        self.experts = nn.ModuleList(experts_list)

    def forward(self, inputs_list):
        # Parallel launch: hits the GPU with all 5 expert kernels simultaneously
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(self.experts[i], inputs_list[i]) for i in range(len(self.experts))]
            logits = torch.stack([f.result().detach() for f in futures], dim=1)
        
        centered = logits - logits.mean(dim=-1, keepdim=True)
        with torch.no_grad():
            probs = torch.softmax(centered, dim=-1)
            sorted_probs, _ = torch.sort(probs, dim=-1)
            certainty = torch.clamp(sorted_probs[..., -1] - sorted_probs[..., -2], min=1e-12)
            weights = torch.softmax(certainty / 0.7, dim=1).unsqueeze(-1)
        return torch.sum(centered * weights, dim=1)

# --- Training Utilities ---

class FocalLoss(nn.Module):
    """Loss function for imbalanced TSR classification."""
    def __init__(self, alpha=None, gamma=2.0, smoothing=0.05):
        super().__init__()
        self.alpha = alpha if alpha is not None else torch.ones(TOTAL_SIGN_CLASSES).to(DEVICE)
        self.gamma, self.smoothing = gamma, smoothing

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.smoothing)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha[targets] * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

class ModelEMA:
    """Exponential Moving Average for model weights."""
    def __init__(self, model, decay=0.9995):
        self.ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(decay))
    def update(self, model):
        self.ema.update_parameters(model)

# ==============================================================================
# 4. HIGH-LEVEL RECOGNITION SYSTEM
# ==============================================================================

class TrafficSignRecognitionSystem:
    """Inference Engine for the 5-Expert Ensemble."""
    def __init__(self, weights_dir=None):
        self.modality_indices = [-1, 0, 1, 2, 3] # RGB, Gray, GCN, LCN, CLAHE
        self.experts = []
        
        weight_files = ["Expert_1_RGB.pt", "Expert_2_Gray.pt", "Expert_3_GCN.pt", "Expert_4_LCN.pt", "Expert_5_CLAHE.pt"]
        
        for i, wf in enumerate(weight_files):
            m_chs = 1 if i in [1, 3] else 3 
            expert = DeepResidualExpert(in_channels=m_chs).to(DEVICE)
            if weights_dir:
                path = os.path.join(weights_dir, wf)
                if os.path.exists(path):
                    checkpoint = torch.load(path, map_location=DEVICE)
                    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                        expert.load_state_dict(checkpoint["state_dict"])
                    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                        expert.load_state_dict(checkpoint["model_state_dict"])
                    else:
                        expert.load_state_dict(checkpoint)
                    print(f"Loaded {wf}")
                else:
                    print(f"Warning: {wf} missing.")
            expert.eval()
            self.experts.append(expert)
            
        self.ensemble = TeacherEnsemble(self.experts).to(DEVICE)

    def predict(self, image_input, return_probs=False):
        """Predicts class from image path or numpy array."""
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = image_input
            
        img = cv2.resize(img, IMAGE_SIZE)
        tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE) / 255.0
        
        # Parallelize modality synthesis to utilize multi-core CPUs
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(synthesize_modality, tensor, idx) for idx in self.modality_indices]
            mod_inputs = [f.result() for f in futures]
        
        with torch.no_grad():
            fused_logits = self.ensemble(mod_inputs)
            probs = torch.softmax(fused_logits, dim=-1)
            
        if return_probs:
            return probs.cpu().numpy()[0]

        conf, pred = torch.max(probs, dim=-1)
        cid = pred.item()
        return {"class_id": cid, "label": SIGN_CLASS_NAMES[cid], "confidence": conf.item()}

# ==============================================================================
# 5. MAIN ENTRY POINT (TESTING)
# ==============================================================================

if __name__ == "__main__":
    print(f"TSR 5-Expert System Initialized on {DEVICE}")
    # Usage Example:
    # tsr = TrafficSignRecognitionSystem(weights_dir="path/to/weights")
    # result = tsr.predict("test_sign.jpg")
    # print(f"Predicted: {result['label']} ({result['confidence']:.2%})")
