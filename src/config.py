"""Configuration shared by train.py and inference.py.

Choose the model with the MODEL environment variable (train.py --model sets it):
  model2  -> ResNet34 U-Net (ImageNet pretrained)
  model3  -> EfficientNet-B1 U-Net (ImageNet pretrained), seed 42
  model3b -> EfficientNet-B1 U-Net, seed 7 (second member of the ensemble)
"""
import os

MODEL_CONFIGS = {
    "model2":  dict(name="model2_resnet34_unet",  run_name="model2-resnet34-unet",        encoder="resnet34",        enc_lr=2e-4, dec_lr=1e-3, seed=42),
    "model3":  dict(name="model3_effnet_b1_unet", run_name="model3-efficientnet-b1-unet", encoder="efficientnet_b1", enc_lr=3e-4, dec_lr=1e-3, seed=42),
    "model3b": dict(name="model3b_effnet_b1_unet", run_name="model3b-efficientnet-b1-seed7", encoder="efficientnet_b1", enc_lr=3e-4, dec_lr=1e-3, seed=7),
}
MODEL = os.environ.get("MODEL", "model3")
CFG = dict(MODEL_CONFIGS[MODEL])
_seed = CFG.pop("seed")

import os, gc, json, math, time, random, copy, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

# ----------------------------- switches ---------------------------------
DEBUG = os.environ.get("DEBUG", "0") == "1"           # --debug: tiny subset, 1 epoch smoke test
PRESET = os.environ.get("PRESET", "long")              # "long" | "mid" (1.5x resolution) | "full" (2x)
USE_WANDB = os.environ.get("USE_WANDB", "1") == "1"   # needs WANDB_API_KEY (Kaggle secret or env var)
FP_MODE = os.environ.get("FP_MODE", "pixel")          # "pixel" = OFFICIAL: FP = 1 - mean(|P|/102400) over empty pairs
LB_OFFSET = 0.05       # observed gap between HONEST validation score and the public leaderboard
ROLL_NO = "21f1002303"

CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
H, W = 128, 800
NPIX = H * W

PRESETS = {
    "long": dict(input_scale=1,   epochs=28, batch_size=16, patience=7),   # ~60 min on a Kaggle GPU (129 s/epoch measured)
    "mid":  dict(input_scale=1.5, epochs=20, batch_size=12, patience=6),   # ~2.25x compute per epoch (not yet run); lower batch_size if out of memory
    "full": dict(input_scale=2,   epochs=24, batch_size=8,  patience=7),   # several hours
}
CFG.update(PRESETS[PRESET])
CFG.update(dict(pretrained=True, weight_decay=1e-4, warmup_epochs=1.0, min_lr_frac=0.02, grad_clip=1.0,
                ema_decay=0.998, bce_w=0.5, dice_w=0.5, cls_w=0.3, pos_weight_cap=12.0,
                sampler_max_weight=4.0, seed=_seed, split_seed=42, val_fraction=0.20,
                num_workers=min(4, os.cpu_count() or 2)))
if DEBUG:
    CFG.update(epochs=1, batch_size=8, num_workers=2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = device.type == "cuda"
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working")); WORK.mkdir(parents=True, exist_ok=True)
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/kaggle/input"))


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(CFG["seed"])
print("device:", device, "| AMP:", AMP, "| preset:", PRESET, "| DEBUG:", DEBUG)
print({k: CFG[k] for k in ("name", "encoder", "input_scale", "epochs", "batch_size", "enc_lr", "dec_lr")})
