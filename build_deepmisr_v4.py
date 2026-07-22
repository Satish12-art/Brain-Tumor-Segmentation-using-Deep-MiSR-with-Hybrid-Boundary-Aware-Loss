"""
build_deepmisr_v4.py  — generates DeepMiSR_v4_Full_Pipeline.ipynb

Stages implemented (from the v4 plan):
  Stage 1  — Multi-Scale Attention Decoder with ConvTranspose2d + gated attention
  Stage 2  — Class-weighted Boundary-Aware Hybrid Loss (glioma up-weighted 1.4x)
  Stage 3  — Albumentations v4 pipeline (CLAHE + ElasticTransform + GridDistortion)
  Stage 4  — Progressive resize 256 -> 384 built into the training loop
  Stage 5  — Per-class Dice logged every epoch (Meningioma / Glioma / Pituitary)
  Stage 6  — TTA (6 geometric) + morphological post-processing at inference
"""

import json
from pathlib import Path


def nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def md(src):
    lines = [l + "\n" for l in src.strip().split("\n")]
    return {"cell_type": "markdown", "id": f"md{hash(src)&0xFFFFFF:06x}", "metadata": {}, "source": lines}


def code(src):
    lines = [l + "\n" for l in src.strip().split("\n")]
    return {"cell_type": "code", "execution_count": None, "id": f"cd{hash(src)&0xFFFFFF:06x}",
            "metadata": {}, "outputs": [], "source": lines}


cells = []

# ====================================================================================
# CELL 1: Title
# ====================================================================================
cells.append(md("""
# 🧠 Deep-MiSR v4 — Brain Tumor Segmentation
## Boundary-Aware MSA-EffUNet-MC · Figshare Dataset (3064 MRI Scans)

**Baseline (v3)**: Meningioma 0.9358 · Glioma 0.7899 · Pituitary 0.8932 · Mean **0.8730**

**Target (v4)**: Mean Dice **> 0.90** | Glioma **> 0.87**

| Stage | Change | Expected Gain |
|---|---|---|
| 1 | Multi-Scale Attention Decoder (ConvTranspose2d) | +0.01–0.02 glioma |
| 2 | Class-weighted Boundary-Aware Loss | +0.02–0.04 glioma |
| 3 | Albumentations v4 (CLAHE + ElasticTransform) | +0.01–0.02 all |
| 4 | Progressive Resize 256 → 384 | +0.01–0.02 boundary |
| 5 | Per-class val logging | monitoring |
| 6 | TTA + Morphological Post-processing | +0.005–0.015 free |
"""))

# ====================================================================================
# CELL 2: Install
# ====================================================================================
cells.append(code("!pip install -q timm albumentations h5py tqdm matplotlib scikit-learn scipy"))

# ====================================================================================
# CELL 3: Imports
# ====================================================================================
cells.append(code("""
import os, glob, random, math, warnings
from pathlib import Path
from typing import List, Tuple

import cv2
import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import ndimage

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from tqdm import tqdm

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Device: {DEVICE}")
"""))

# ====================================================================================
# CELL 4: Config
# ====================================================================================
cells.append(md("## ⚙️ Configuration"))
cells.append(code("""
import os, sys

IS_COLAB = 'google.colab' in sys.modules
print(f"Running on: {'Google Colab' if IS_COLAB else 'Local Machine'}")

if IS_COLAB:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    DRIVE_ZIP  = "/content/drive/MyDrive/dataset_files.zip"
    EXTRACT_TO = "/content/dataset_files"
    if not os.path.exists(EXTRACT_TO):
        print("📦 Extracting dataset from Drive...")
        import zipfile
        with zipfile.ZipFile(DRIVE_ZIP, 'r') as zf:
            zf.extractall("/content/")
        print(f"✅ Extracted to {EXTRACT_TO}")
    else:
        print(f"✅ Dataset already at {EXTRACT_TO}")
    DATASET_DIR    = EXTRACT_TO
    CHECKPOINT_DIR = "/content/drive/MyDrive/deepmisr_v4_checkpoints"
    LOG_DIR        = "/content/drive/MyDrive/deepmisr_v4_logs"
    BATCH_SIZE_256 = 8    # Reduced from 16 — v4 decoder uses more GPU RAM
    BATCH_SIZE_384 = 4    # Halved for 384x384 phase
    GRAD_ACCUM     = 2    # Accumulate 2 steps => effective batch 16
else:
    DATASET_DIR    = "/Users/satishyadav/Downloads/DeepMiSR_v3/brain/dataset_files"
    CHECKPOINT_DIR = "checkpoints_v4"
    LOG_DIR        = "runs_v4"
    BATCH_SIZE_256 = 4
    BATCH_SIZE_384 = 2
    GRAD_ACCUM     = 1

class CFG:
    DATASET_DIR    = DATASET_DIR
    IMAGE_SIZE_256 = (256, 256)
    IMAGE_SIZE_384 = (384, 384)
    IMAGE_SIZE     = IMAGE_SIZE_256   # active size — updated by training loop
    IN_CHANS       = 1
    NUM_CLASSES    = 4                # 0=BG, 1=Meningioma, 2=Glioma, 3=Pituitary
    VAL_SPLIT      = 0.20
    CLASS_NAMES    = {0:"Background", 1:"Meningioma", 2:"Glioma", 3:"Pituitary"}
    BACKBONE       = "tf_efficientnetv2_s.in21k_ft_in1k"
    PRETRAINED     = True
    EMBED_DIM      = 192   # Reduced from 256 — v4 decoder is deeper, 192 fits T4 comfortably
    # Progressive training
    EPOCHS_256     = 60
    EPOCHS_384     = 40
    TOTAL_EPOCHS   = EPOCHS_256 + EPOCHS_384
    BATCH_SIZE     = BATCH_SIZE_256
    LR             = 1e-4
    LR_384_MULT    = 0.15             # LR drops to LR * this at 384 phase
    BACKBONE_LR_MULT = 0.05
    WEIGHT_DECAY   = 1e-4
    FREEZE_EPOCHS  = 5
    GRAD_CLIP      = 0.5
    USE_AMP        = torch.cuda.is_available()
    USE_EMA        = True
    EMA_DECAY      = 0.995   # 0.999 was too slow: shadow stays 34% random for 7 epochs
    PATIENCE       = 25
    GRAD_ACCUM     = GRAD_ACCUM   # gradient accumulation steps (effective batch *= GRAD_ACCUM)
    # Stage 2 — class weights (BG, Menin, Glioma, Pituit)
    # BG suppressed heavily so the model is not rewarded for predicting background
    CE_CLASS_WEIGHTS       = [0.1, 1.2, 2.0, 1.0]   # Glioma raised to 2.0 to force learning
    # Stage 2 — per-fg-class Tversky/Dice weights (Menin, Glioma, Pituit)
    TVERSKY_CLASS_WEIGHTS  = [1.0, 1.6, 1.1]          # Glioma raised from 1.4 → 1.6
    ALPHA_TVERSKY  = 0.7
    BETA_TVERSKY   = 0.3
    # Loss mix — boundary reduced: diffuse glioma borders penalised too hard at 0.15
    W_CE       = 0.30    # raised slightly
    W_TVERSKY  = 0.50    # raised: primary driver for glioma FN penalty
    W_DICE     = 0.15
    W_BOUNDARY = 0.05    # reduced 0.15→0.05: was suppressing glioma prediction
    CHECKPOINT_DIR = CHECKPOINT_DIR
    LOG_DIR        = LOG_DIR

Path(CFG.CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
Path(CFG.LOG_DIR).mkdir(parents=True, exist_ok=True)
print(f"✅ Config ready | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"   Phase A: {CFG.EPOCHS_256} epochs @ 256x256 | Batch: {BATCH_SIZE_256} x{GRAD_ACCUM} accum = {BATCH_SIZE_256*GRAD_ACCUM} effective")
print(f"   Phase B: {CFG.EPOCHS_384} epochs @ 384x384 | Batch: {BATCH_SIZE_384} x{GRAD_ACCUM} accum = {BATCH_SIZE_384*GRAD_ACCUM} effective")
"""))

# ====================================================================================
# CELL 5: Dataset with Albumentations
# ====================================================================================
cells.append(md("## 📂 Dataset — Stage 3: Albumentations v4 Augmentation"))
cells.append(code("""
def get_train_aug(img_size):
    return A.Compose([
        A.Resize(img_size[0], img_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15,
                           border_mode=cv2.BORDER_CONSTANT, p=0.5),
        A.ElasticTransform(alpha=1, sigma=50, p=0.3, border_mode=cv2.BORDER_CONSTANT),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.GaussNoise(var_limit=(5.0, 25.0), p=0.2),
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(16, 32),
                        hole_width_range=(16, 32), fill=0.0, p=0.2),
    ])

def get_val_aug(img_size):
    return A.Compose([A.Resize(img_size[0], img_size[1])])


class FigshareBrainDataset(Dataset):
    CLASS_NAMES = {0:"Background", 1:"Meningioma", 2:"Glioma", 3:"Pituitary"}

    def __init__(self, images, masks, image_size=(256, 256), is_train=True):
        self.images   = images
        self.masks    = masks
        self.is_train = is_train
        self.aug      = get_train_aug(image_size) if is_train else get_val_aug(image_size)

    def __len__(self): return len(self.images)

    def update_size(self, image_size):
        self.aug = get_train_aug(image_size) if self.is_train else get_val_aug(image_size)

    def __getitem__(self, idx):
        img  = self.images[idx].copy().astype(np.float32)
        mask = self.masks[idx].copy().astype(np.uint8)
        aug  = self.aug(image=img, mask=mask)
        img, mask = aug["image"], aug["mask"]
        img_t  = torch.from_numpy(img[np.newaxis, ...].copy())
        mask_t = torch.from_numpy(mask.astype(np.int64).copy())
        return img_t, mask_t


def _read_single_mat(path, H, W):
    with h5py.File(path, 'r') as f:
        img = np.array(f['cjdata']['image']).astype(np.float32)
        msk = np.array(f['cjdata']['tumorMask']).astype(np.float32)
        lbl = int(np.array(f['cjdata']['label'])[0][0])
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    msk = cv2.resize(msk, (W, H), interpolation=cv2.INTER_NEAREST)
    mn, mx = img.min(), img.max()
    if mx > mn: img = (img - mn) / (mx - mn + 1e-8)
    return img.astype(np.float16), ((msk > 0.5) * lbl).astype(np.uint8)


def preload_parallel(all_paths, image_size, desc="Loading"):
    import gc
    from concurrent.futures import ThreadPoolExecutor, as_completed
    H, W = image_size; N = len(all_paths)
    imgs  = np.zeros((N, H, W), dtype=np.float16)
    masks = np.zeros((N, H, W), dtype=np.uint8)
    errors = 0
    with ThreadPoolExecutor(max_workers=6) as executor:
        fmap = {executor.submit(_read_single_mat, p, H, W): i for i, p in enumerate(all_paths)}
        for future in tqdm(as_completed(fmap), total=N, desc=f"⚡ {desc}"):
            idx = fmap[future]
            try: imgs[idx], masks[idx] = future.result()
            except Exception as e:
                errors += 1
                print(f"\\n⚠️ Error: {e}")
    if errors: print(f"⚠️  {errors} files had errors")
    gc.collect()
    return imgs, masks


print("\\n📦 Pre-loading dataset into RAM at 256x256...")
all_paths = sorted([p for p in glob.glob(f"{CFG.DATASET_DIR}/*.mat") if "cvind" not in p])
print(f"   Found: {len(all_paths)} .mat files")

all_imgs, all_masks = preload_parallel(all_paths, CFG.IMAGE_SIZE_256)
print(f"✅ Dataset: {all_imgs.shape} | RAM: {(all_imgs.nbytes+all_masks.nbytes)/1e6:.0f} MB")

idx_all = list(range(len(all_paths)))
tr_idx, va_idx = train_test_split(idx_all, test_size=CFG.VAL_SPLIT, random_state=SEED)

train_ds = FigshareBrainDataset(all_imgs[tr_idx], all_masks[tr_idx], CFG.IMAGE_SIZE_256, is_train=True)
val_ds   = FigshareBrainDataset(all_imgs[va_idx], all_masks[va_idx], CFG.IMAGE_SIZE_256, is_train=False)

NUM_WORKERS = 0
train_loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(), drop_last=True)
val_loader   = DataLoader(val_ds, batch_size=CFG.BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
print(f"   Train: {len(train_ds)} | Val: {len(val_ds)} | Batches: {len(train_loader)}/{len(val_loader)}")
print("✅ Dataloaders ready (Phase A: 256x256, Stage 3 Albumentations).")
"""))

# ====================================================================================
# CELL 6: Visualize Samples
# ====================================================================================
cells.append(md("## 🖼️ Visualize Dataset Samples"))
cells.append(code("""
LABEL_COLORS = {0:[0,0,0], 1:[255,50,50], 2:[50,255,50], 3:[50,120,255]}

def label_to_rgb(mask):
    H, W = mask.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    for cls, color in LABEL_COLORS.items():
        rgb[mask == cls] = color
    return rgb

fig, axes = plt.subplots(4, 2, figsize=(8, 16), facecolor='#0d0d0d')
fig.suptitle("Figshare Brain Tumor Dataset — v4 Sample Preview",
             fontsize=14, color='white', fontweight='bold', y=0.98)
CLASS_NAMES_SHOW = {1:"Meningioma", 2:"Glioma", 3:"Pituitary"}

for row in range(4):
    img_t, mask_t = val_ds[row * (len(val_ds)//4)]
    img_np = img_t[0].numpy(); mask_np = mask_t.numpy()
    cls = mask_np.max()
    axes[row, 0].imshow(img_np, cmap='gray')
    axes[row, 0].set_title(f"T1c MRI ({CLASS_NAMES_SHOW.get(cls,'?')})", color='#aaa', fontsize=10)
    axes[row, 0].axis('off')
    axes[row, 1].imshow(img_np, cmap='gray')
    axes[row, 1].imshow(label_to_rgb(mask_np), alpha=0.45)
    axes[row, 1].set_title("Tumor Mask Overlay", color='#aaa', fontsize=10)
    axes[row, 1].axis('off')

plt.tight_layout()
plt.savefig(f"{CFG.LOG_DIR}/sample_preview.png", dpi=120, bbox_inches='tight', facecolor='#0d0d0d')
plt.show()
print("✅ Sample preview saved.")
"""))

# ====================================================================================
# CELL 7: Attention Modules
# ====================================================================================
cells.append(md("## 🏗️ Attention Modules"))
cells.append(code("""
class CoordinateAttention(nn.Module):
    def __init__(self, in_ch, out_ch, r=32):
        super().__init__()
        mid = max(8, in_ch // r)
        self.ph = nn.AdaptiveAvgPool2d((None, 1))
        self.pw = nn.AdaptiveAvgPool2d((1, None))
        self.c1 = nn.Sequential(nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(True))
        self.ch = nn.Conv2d(mid, out_ch, 1, bias=False)
        self.cw = nn.Conv2d(mid, out_ch, 1, bias=False)
    def forward(self, x):
        n,c,h,w = x.shape
        xh = self.ph(x); xw = self.pw(x).permute(0,1,3,2)
        y  = self.c1(torch.cat([xh, xw], dim=2))
        xh_, xw_ = torch.split(y, [h, w], dim=2)
        return x * torch.sigmoid(self.ch(xh_)) * torch.sigmoid(self.cw(xw_.permute(0,1,3,2)))

class ChannelAttention(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        mid = max(8, ch//r)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, mid, 1, bias=False),
                                 nn.ReLU(True), nn.Conv2d(mid, ch, 1, bias=False), nn.Sigmoid())
    def forward(self, x): return x * self.fc(x)

class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k//2, bias=False)
    def forward(self, x):
        return x * torch.sigmoid(self.conv(torch.cat([x.mean(1,keepdim=True), x.max(1,keepdim=True)[0]], 1)))

class HybridAttentionBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.coord = CoordinateAttention(ch, ch)
        self.chan  = ChannelAttention(ch)
        self.spat  = SpatialAttention()
        self.proj  = nn.Conv2d(ch, ch, 1)
    def forward(self, x):
        out = self.coord(x); out = self.chan(out); out = self.spat(out)
        return F.relu(x + self.proj(out), True)

print("✅ Attention modules defined.")
"""))

# ====================================================================================
# CELL 8: Encoder Support Modules
# ====================================================================================
cells.append(md("## 🏗️ Encoder Support Modules (CLFI, CAM, AdaptiveSkip)"))
cells.append(code("""
class CLFI(nn.Module):
    def __init__(self, chs, dim):
        super().__init__()
        self.n = len(chs)
        self.projs = nn.ModuleList([nn.Sequential(
            nn.Conv2d(c, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(True)) for c in chs])
        self.fuse  = nn.ModuleList([nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(True))
            for _ in range(self.n)])
    def forward(self, feats):
        p = [pr(f) for pr, f in zip(self.projs, feats)]
        out = []
        for i in range(self.n):
            h, w = p[i].shape[-2:]
            inc = torch.zeros_like(p[i])
            if i > 0:       inc = inc + F.interpolate(p[i-1], (h,w), mode='bilinear', align_corners=False)
            if i < self.n-1: inc = inc + F.interpolate(p[i+1], (h,w), mode='bilinear', align_corners=False)
            if i == 0:      inc = inc + F.interpolate(p[-1],   (h,w), mode='bilinear', align_corners=False)
            elif i == self.n-1: inc = inc + F.interpolate(p[0], (h,w), mode='bilinear', align_corners=False)
            out.append(self.fuse[i](p[i] + torch.tanh(inc)))
        return out

class CAM(nn.Module):
    def __init__(self, ch, dim):
        super().__init__()
        self.gap  = nn.AdaptiveAvgPool2d(1); self.gmp = nn.AdaptiveMaxPool2d(1)
        self.pyr  = nn.ModuleList([nn.Conv2d(ch,dim,3,padding=d,dilation=d,bias=False) for d in [1,2,4]])
        self.fuse = nn.Sequential(nn.Conv2d(dim*3+ch*2, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(True))
    def forward(self, p5):
        h,w = p5.shape[-2:]
        return self.fuse(torch.cat([c(p5) for c in self.pyr] +
                                   [self.gap(p5).expand(-1,-1,h,w), self.gmp(p5).expand(-1,-1,h,w)], 1))

class AdaptiveSkip(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(dim,dim,3,padding=1), nn.BatchNorm2d(dim), nn.Sigmoid())
        self.attn = CoordinateAttention(dim, dim)
    def forward(self, x): return self.attn(x * self.gate(x))

print("✅ Encoder support modules defined.")
"""))

# ====================================================================================
# CELL 9: Stage 1 — Upgraded Decoder Block
# ====================================================================================
cells.append(md("## 🏗️ Stage 1 — Multi-Scale Attention Decoder Block (v4 Upgrade)"))
cells.append(code("""
class MultiScaleAttentionDecoderBlock(nn.Module):
    \"\"\"
    Stage 1 upgrade (memory-optimised for T4 GPU):
      ConvTranspose2d upsample (learned) + multi-scale (1x1/3x3/5x5) +
      channel gate + skip concat + single-conv refine + residual.

    Spatial attention removed vs full design to fit T4 (15 GB).
    embed_dim=192 instead of 256 reduces activations by 25%.
    \"\"\"
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        # Learned upsample — better boundary detail than bilinear
        self.upsample = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)

        # Multi-scale feature extraction (equal thirds)
        third = max(out_ch // 3, 8)
        self.conv1x1 = nn.Conv2d(out_ch, third, 1, padding=0, bias=False)
        self.conv3x3 = nn.Conv2d(out_ch, third, 3, padding=1, bias=False)
        self.conv5x5 = nn.Conv2d(out_ch, third, 5, padding=2, bias=False)
        self.merge   = nn.Sequential(
            nn.Conv2d(third * 3, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True))

        # Global context gate (channel-wise; lightweight)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.Sigmoid()
        )

        # Skip concat + single-conv refine (saves ~30% activation memory vs double-conv)
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(True),
        )
        self.residual_proj = nn.Conv2d(out_ch, out_ch, 1, bias=False)

    def forward(self, x, skip):
        x = self.upsample(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, skip.shape[-2:], mode='bilinear', align_corners=False)

        ms       = torch.cat([self.conv1x1(x), self.conv3x3(x), self.conv5x5(x)], dim=1)
        ms       = self.merge(ms)
        x_gated  = ms * self.gate(ms)   # channel-wise gating
        residual = self.residual_proj(x_gated)

        merged = torch.cat([x_gated, skip], dim=1)
        out    = self.refine(merged)
        return out + residual


class BRM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Conv2d(dim, dim//2, 3, padding=1, bias=False), nn.BatchNorm2d(dim//2), nn.ReLU(True),
            nn.Conv2d(dim//2, 1, 1), nn.Sigmoid())
        self.ref  = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(True))
    def forward(self, x):
        e = self.edge(x); return self.ref(x * (1 + e)), e

class URM(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.r = nn.Sequential(nn.Conv2d(nc+1, 16, 3, padding=1), nn.ReLU(True), nn.Conv2d(16, nc, 1))
    def forward(self, lg):
        p = torch.softmax(lg, 1); e = -(p*(p+1e-7).log()).sum(1, keepdim=True)
        return lg + self.r(torch.cat([lg, e], 1))

print("✅ Stage 1 — Upgraded decoder defined (ConvTranspose2d + gated spatial attention).")
"""))

# ====================================================================================
# CELL 10: Full Model (v4)
# ====================================================================================
cells.append(md("## 🧠 Deep-MiSR v4 — Full Model"))
cells.append(code("""
class DeepMiSR_v4(nn.Module):
    def __init__(self, num_classes=4, backbone_name="tf_efficientnetv2_s.in21k_ft_in1k",
                 pretrained=True, embed_dim=256, in_chans=1, use_deep_supervision=True):
        super().__init__()
        self.nc = num_classes; self.dim = embed_dim; self.ds = use_deep_supervision

        self.encoder = timm.create_model(backbone_name, pretrained=pretrained,
                                          features_only=True, out_indices=(0,1,2,3,4), in_chans=in_chans)
        with torch.no_grad():
            dummy = torch.zeros(1, in_chans, 256, 256)
            enc_chs = [f.shape[1] for f in self.encoder(dummy)]
        print(f"   Encoder channels: {enc_chs}")

        self.attn  = nn.ModuleList([HybridAttentionBlock(c) for c in enc_chs])
        self.clfi  = CLFI(enc_chs, embed_dim)
        self.cam   = CAM(embed_dim, embed_dim)
        self.skips = nn.ModuleList([AdaptiveSkip(embed_dim) for _ in range(5)])
        self.dec   = nn.ModuleList([
            MultiScaleAttentionDecoderBlock(embed_dim, embed_dim, embed_dim)
            for _ in range(4)
        ])
        self.brm   = BRM(embed_dim)
        self.urm   = URM(num_classes)
        self.heads = nn.ModuleList([nn.Conv2d(embed_dim, num_classes, 1) for _ in range(5)])

    def freeze_backbone(self):
        for p in self.encoder.parameters(): p.requires_grad = False
    def unfreeze_backbone(self):
        for p in self.encoder.parameters(): p.requires_grad = True
    def enc_params(self): return list(self.encoder.parameters())
    def dec_params(self):
        ep = set(id(p) for p in self.encoder.parameters())
        return [p for p in self.parameters() if id(p) not in ep]

    def forward(self, x):
        sz = x.shape[-2:]
        e  = self.encoder(x)
        a  = [self.attn[i](f) for i, f in enumerate(e)]
        c  = self.clfi(a)
        c[-1] = c[-1] + self.cam(c[-1])
        s  = [self.skips[i](f) for i, f in enumerate(c)]

        d = s[-1]; dec_feats = [d]
        for i in range(4):
            d = self.dec[i](d, s[3-i])
            dec_feats.append(d)

        ref, edges = self.brm(dec_feats[-1])
        l0  = self.urm(F.interpolate(self.heads[0](ref), sz, mode='bilinear', align_corners=False))
        eup = F.interpolate(edges, sz, mode='bilinear', align_corners=False)

        ds_out = [l0]
        if self.ds and self.training:
            for i, feat in enumerate(dec_feats[:-1]):
                ds_out.append(F.interpolate(self.heads[i+1](feat), sz, mode='bilinear', align_corners=False))
        return l0, eup, ds_out

print("🏗️  Building Deep-MiSR v4...")
model = DeepMiSR_v4(
    num_classes=CFG.NUM_CLASSES, backbone_name=CFG.BACKBONE,
    pretrained=CFG.PRETRAINED, embed_dim=CFG.EMBED_DIM, in_chans=CFG.IN_CHANS,
).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"✅ Model ready | Parameters: {total_params:.2f}M")

# ─── Stage 0: Warm-start from v3 checkpoint ───
for candidate in [
    "/content/drive/MyDrive/deepmisr_checkpoints/best_model.pth",
    "/content/drive/MyDrive/deepmisr_v4_checkpoints/best_model.pth",
    "checkpoints/best_model.pth",
    "checkpoints_v3/best_model.pth"
]:
    p = Path(candidate)
    if p.exists():
        print(f"\\n🔄 Attempting warm-start from: {p}")
        ckpt_v3  = torch.load(p, map_location="cpu")
        state    = ckpt_v3.get("model", ckpt_v3.get("ema_shadow", ckpt_v3))
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"   Missing: {len(missing)} | Unexpected: {len(unexpected)}")
        if len(unexpected) == 0:
            print("   ✅ Warm-start OK! New Stage-1 decoder layers will train from scratch.")
        else:
            print("   ⚠️  Unexpected keys — reverting to pretrained backbone init.")
            model = DeepMiSR_v4(
                num_classes=CFG.NUM_CLASSES, backbone_name=CFG.BACKBONE,
                pretrained=CFG.PRETRAINED, embed_dim=CFG.EMBED_DIM, in_chans=CFG.IN_CHANS,
            ).to(DEVICE)
        break
else:
    print("No v3 checkpoint found — training from scratch with pretrained backbone.")
"""))

# ====================================================================================
# CELL 11: Stage 2 — Loss
# ====================================================================================
cells.append(md("## 📉 Stage 2 — Class-Weighted Boundary-Aware Hybrid Loss"))
cells.append(code("""
class WeightedBoundaryHybridLoss(nn.Module):
    \"\"\"
    Stage 2: four complementary loss terms, glioma up-weighted 1.4x.
    - CrossEntropy: handles class imbalance via static weights
    - Focal Tversky (alpha>beta): penalises false negatives harder
    - Soft Dice: smooth gradient for overall overlap
    - Sobel boundary: up to 5x penalty at tumor edges
    \"\"\"
    def __init__(self, device, alpha=0.7, beta=0.3,
                 ce_weights=(0.2, 1.3, 1.5, 1.0),
                 tversky_weights=(1.0, 1.4, 1.1),
                 w_ce=0.25, w_tversky=0.40, w_dice=0.20, w_boundary=0.15):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.w_ce, self.w_tversky, self.w_dice, self.w_boundary = w_ce, w_tversky, w_dice, w_boundary
        ce_w = torch.tensor(ce_weights,      dtype=torch.float32, device=device)
        tv_w = torch.tensor(tversky_weights, dtype=torch.float32, device=device)
        self.register_buffer("ce_w", ce_w)
        self.register_buffer("tv_w", tv_w)
        sx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer("sobel_x", sx)
        self.register_buffer("sobel_y", sx.transpose(2,3))

    def _tversky(self, probs, oh):
        dims = (0,2,3)
        tp = (probs * oh).sum(dims)
        fp = (probs * (1-oh)).sum(dims)
        fn = ((1-probs) * oh).sum(dims)
        tv = (tp+1e-6) / (tp + self.alpha*fn + self.beta*fp + 1e-6)
        return ((1-tv)[1:] * self.tv_w).mean()

    def _dice(self, probs, oh):
        dims = (0,2,3)
        inter = (probs * oh).sum(dims)
        union = probs.sum(dims) + oh.sum(dims)
        d = (2*inter+1e-6) / (union+1e-6)
        return ((1-d)[1:] * self.tv_w).mean()

    def _boundary(self, probs, oh):
        total = 0.0; nc = oh.shape[1]
        # Cast Sobel kernels to same dtype+device as input (fixes AMP float16 mismatch)
        sx = self.sobel_x.to(oh)
        sy = self.sobel_y.to(oh)
        for c in range(1, nc):
            t  = oh[:, c:c+1]
            gx = F.conv2d(t, sx, padding=1)
            gy = F.conv2d(t, sy, padding=1)
            edge  = torch.sqrt(gx**2 + gy**2 + 1e-6)
            edge_w = 1.0 + 4.0 * (edge / (edge.amax(dim=(2,3), keepdim=True)+1e-6))
            total  = total + (probs[:, c:c+1] - t).abs().mul(edge_w).mean()
        return total / (nc-1)

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        oh    = F.one_hot(targets, logits.shape[1]).permute(0,3,1,2).float()
        ce       = F.cross_entropy(logits, targets, weight=self.ce_w)
        tversky  = self._tversky(probs, oh)
        dice     = self._dice(probs, oh)
        boundary = self._boundary(probs, oh)
        total = (self.w_ce*ce + self.w_tversky*tversky + self.w_dice*dice + self.w_boundary*boundary)
        total = torch.nan_to_num(total, nan=0.0, posinf=1.0)
        return total, {"ce": ce.item(), "tversky": tversky.item(),
                       "dice": dice.item(), "boundary": boundary.item()}


class DeepSupLoss(nn.Module):
    def __init__(self, base_loss, weights=(0.5, 0.25, 0.15, 0.10)):
        super().__init__()
        self.base = base_loss
        s = sum(weights); self.w = [x/s for x in weights]
    def forward(self, outputs, tgt):
        total = torch.tensor(0.0, device=tgt.device); ld = {}
        for i, lg in enumerate(outputs):
            if i >= len(self.w): break
            h, w = lg.shape[-2:]
            t = F.interpolate(tgt.unsqueeze(1).float(), (h,w), mode='nearest').squeeze(1).long()
            lv, d = self.base(lg, t)
            total = total + self.w[i]*lv
            for k,v in d.items(): ld[f"{k}_l{i}"] = v
        ld["total"] = total.item()
        return total, ld

criterion = DeepSupLoss(WeightedBoundaryHybridLoss(DEVICE,
    alpha=CFG.ALPHA_TVERSKY, beta=CFG.BETA_TVERSKY,
    ce_weights=CFG.CE_CLASS_WEIGHTS, tversky_weights=CFG.TVERSKY_CLASS_WEIGHTS,
    w_ce=CFG.W_CE, w_tversky=CFG.W_TVERSKY, w_dice=CFG.W_DICE, w_boundary=CFG.W_BOUNDARY
))
print("✅ Stage 2 — Boundary-Aware Hybrid Loss ready.")
print(f"   CE weights  : {CFG.CE_CLASS_WEIGHTS}")
print(f"   Tversky/Dice class weights (FG): {CFG.TVERSKY_CLASS_WEIGHTS}")
print(f"   Mix: CE={CFG.W_CE} | Tversky={CFG.W_TVERSKY} | Dice={CFG.W_DICE} | Boundary={CFG.W_BOUNDARY}")
"""))

# ====================================================================================
# CELL 12: Metrics (per-class — Stage 5)
# ====================================================================================
cells.append(md("## 📊 Metrics (Per-class Dice — Stage 5)"))
cells.append(code("""
def compute_metrics(logits, targets, nc=4, smooth=1e-7):
    with torch.no_grad():
        preds = logits.argmax(1)
        dice_list, iou_list = [], []
        for c in range(1, nc):
            pc = (preds==c).float(); tc = (targets==c).float()
            TP = (pc*tc).sum(); FP = ((1-tc)*pc).sum(); FN = (tc*(1-pc)).sum()
            dice_list.append(((2*TP+smooth)/(2*TP+FP+FN+smooth)).item())
            iou_list.append(((TP+smooth)/(TP+FP+FN+smooth)).item())
        return {"dice": float(np.mean(dice_list)), "iou": float(np.mean(iou_list)),
                "dice_per_class": dice_list, "iou_per_class": iou_list}

print("✅ Per-class metrics ready.")
"""))

# ====================================================================================
# CELL 13: EMA & Optimizer
# ====================================================================================
cells.append(md("## 🔄 EMA & Optimizer"))
cells.append(code("""
class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model; self.decay = decay
        self.shadow = {k: v.clone().detach() for k,v in model.state_dict().items()}
    def update(self):
        for k, v in self.model.state_dict().items():
            self.shadow[k] = self.decay * self.shadow[k] + (1-self.decay) * v.detach()
    def apply_shadow(self):
        self._backup = {k: v.clone() for k,v in self.model.state_dict().items()}
        self.model.load_state_dict(self.shadow)
    def restore(self):
        self.model.load_state_dict(self._backup)

ema = EMA(model, CFG.EMA_DECAY) if CFG.USE_EMA else None

optimizer = torch.optim.AdamW([
    {"params": model.enc_params(), "lr": CFG.LR * CFG.BACKBONE_LR_MULT},
    {"params": model.dec_params(), "lr": CFG.LR},
], weight_decay=CFG.WEIGHT_DECAY)

scaler = GradScaler(enabled=CFG.USE_AMP)

scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=20, T_mult=2, eta_min=1e-7
)

print(f"✅ Optimizer ready | LR: {CFG.LR} | Backbone LR: {CFG.LR * CFG.BACKBONE_LR_MULT}")
print(f"   EMA: {'enabled' if ema else 'disabled'} | AMP: {CFG.USE_AMP}")
"""))

# ====================================================================================
# CELL 14: Train & Val functions
# ====================================================================================
cells.append(md("## 🚀 Training & Validation Loops"))
cells.append(code("""
def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, ema, epoch):
    model.train()
    running = {"loss": 0.0, "dice": 0.0, "iou": 0.0}
    skipped = 0; total_batches = 0
    accum_steps = CFG.GRAD_ACCUM   # gradient accumulation steps
    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False)

    optimizer.zero_grad(set_to_none=True)

    for step, (imgs, masks) in enumerate(pbar):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        is_last_accum = ((step + 1) % accum_steps == 0) or (step + 1 == len(loader))

        with autocast(enabled=CFG.USE_AMP):
            logits, edges, ds_out = model(imgs)
            loss, _ = criterion(ds_out, masks)
            # Scale loss for accumulation (averages gradients across accumulation steps)
            loss = loss / accum_steps

        if not torch.isfinite(loss):
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            if CFG.USE_AMP: scaler.update()
            if skipped > 5:
                print(f"\\n⚠️  Too many NaN batches ({skipped}). Stopping epoch early.")
                break
            continue

        scaler.scale(loss).backward()

        if is_last_accum:
            scaler.unscale_(optimizer)
            has_nan_grad = any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
            if has_nan_grad:
                skipped += 1; optimizer.zero_grad(set_to_none=True); scaler.update(); continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
            scaler.step(optimizer); scaler.update()
            if ema: ema.update()
            optimizer.zero_grad(set_to_none=True)

        # Metrics use the unscaled loss for display
        m = compute_metrics(logits.detach(), masks, nc=CFG.NUM_CLASSES)
        B = imgs.size(0)
        running["loss"] += loss.item() * accum_steps * B   # undo scale for logging
        running["dice"] += m["dice"] * B
        running["iou"]  += m["iou"]  * B
        total_batches += 1
        pbar.set_postfix(loss=f"{loss.item()*accum_steps:.4f}", dice=f"{m['dice']:.4f}", skip=skipped)

    scheduler.step()
    N = max(total_batches * loader.batch_size, 1)
    if skipped > 0: print(f"   ⚠️  Epoch {epoch}: skipped {skipped} NaN batches")
    return {k: v/N for k,v in running.items()}


@torch.no_grad()
def val_epoch(model, loader):
    model.eval()
    running = {"loss": 0.0, "dice": 0.0, "iou": 0.0}
    per_class = [0.0, 0.0, 0.0]   # Meningioma, Glioma, Pituitary
    loss_fn = WeightedBoundaryHybridLoss(DEVICE,
        alpha=CFG.ALPHA_TVERSKY, beta=CFG.BETA_TVERSKY,
        ce_weights=CFG.CE_CLASS_WEIGHTS, tversky_weights=CFG.TVERSKY_CLASS_WEIGHTS,
        w_ce=CFG.W_CE, w_tversky=CFG.W_TVERSKY, w_dice=CFG.W_DICE, w_boundary=CFG.W_BOUNDARY)

    for imgs, masks in tqdm(loader, desc="         [Val]  ", leave=False):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        logits, _, _ = model(imgs)
        lv, _ = loss_fn(logits, masks)
        m = compute_metrics(logits, masks, nc=CFG.NUM_CLASSES)
        B = imgs.size(0)
        running["loss"] += lv.item() * B
        running["dice"] += m["dice"]  * B
        running["iou"]  += m["iou"]   * B
        for i in range(3): per_class[i] += m["dice_per_class"][i] * B

    N = len(loader.dataset)
    result = {k: v/N for k,v in running.items()}
    result["dice_per_class"] = [v/N for v in per_class]
    return result

print("✅ Training functions ready (with per-class Dice logging).")
"""))

# ====================================================================================
# CELL 15: Main Training Loop — Stage 4 Progressive Resize
# ====================================================================================
cells.append(md("## 🔥 Training Execution — Stage 4: Progressive Resize 256→384"))
cells.append(code("""
import csv, time

best_dice  = 0.0
no_improve = 0
history = {"epoch": [], "train_loss": [], "val_loss": [], "val_dice": [], "val_iou": [],
           "dice_menin": [], "dice_glioma": [], "dice_pituit": []}

log_path = Path(CFG.LOG_DIR) / "training_log_v4.csv"
with open(log_path, "w", newline="") as f:
    csv.writer(f).writerow(["epoch","phase","train_loss","val_loss","val_dice","val_iou",
                             "dice_menin","dice_glioma","dice_pituit"])

resume_path = Path(CFG.CHECKPOINT_DIR) / "best_model.pth"
start_epoch = 1

if resume_path.exists():
    try:
        ckpt_r = torch.load(resume_path, map_location=DEVICE)
        model.load_state_dict(ckpt_r["model"])
        best_dice   = ckpt_r.get("best_dice", 0.0)
        start_epoch = ckpt_r.get("epoch", 0) + 1
        if "optimizer" in ckpt_r: optimizer.load_state_dict(ckpt_r["optimizer"])
        if "scheduler" in ckpt_r:
            scheduler.load_state_dict(ckpt_r["scheduler"])
        else:
            print(f"⏩ Fast-forwarding scheduler {start_epoch-1} steps...")
            for _ in range(start_epoch - 1): scheduler.step()
        if ema and "ema_shadow" in ckpt_r:
            ema.shadow = {k: v.to(DEVICE) for k,v in ckpt_r["ema_shadow"].items()}
        print(f"✅ Resumed from checkpoint — Epoch {start_epoch} | Best Dice: {best_dice:.4f}")
    except Exception as e:
        print(f"Could not load checkpoint: {e}. Starting fresh.")
else:
    print("No checkpoint found — starting fresh.")


def switch_to_384():
    global train_loader, val_loader, train_ds, val_ds
    print("\\n🔄 Stage 4 — Switching to 384x384 resolution...")
    imgs_384, masks_384 = preload_parallel(all_paths, CFG.IMAGE_SIZE_384, desc="Loading 384x384")
    train_ds = FigshareBrainDataset(imgs_384[tr_idx], masks_384[tr_idx], CFG.IMAGE_SIZE_384, is_train=True)
    val_ds   = FigshareBrainDataset(imgs_384[va_idx], masks_384[va_idx], CFG.IMAGE_SIZE_384, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE_384, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(), drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE_384, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    for pg in optimizer.param_groups:
        pg["lr"] = pg["lr"] * CFG.LR_384_MULT
    print(f"   ✅ 384 loaders ready | Train: {len(train_ds)} | Val: {len(val_ds)}")
    print(f"   ✅ LR scaled by {CFG.LR_384_MULT}x for fine-tune phase")


switched_to_384 = (start_epoch > CFG.EPOCHS_256)
if switched_to_384:
    switch_to_384()

print(f"\\n🚀 Starting v4 training for {CFG.TOTAL_EPOCHS} epochs on {DEVICE}")
print(f"   Phase A (256x256): epochs 1–{CFG.EPOCHS_256}")
print(f"   Phase B (384x384): epochs {CFG.EPOCHS_256+1}–{CFG.TOTAL_EPOCHS}")

t0 = time.time()
for epoch in range(start_epoch, CFG.TOTAL_EPOCHS + 1):

    # Phase switch
    if epoch == CFG.EPOCHS_256 + 1 and not switched_to_384:
        switch_to_384()
        switched_to_384 = True
        no_improve = 0   # reset patience for new phase
        print(f"   Patience counter reset for Phase B.")

    phase = "384" if epoch > CFG.EPOCHS_256 else "256"

    # Freeze / Unfreeze backbone
    if epoch <= CFG.FREEZE_EPOCHS:
        if epoch == start_epoch:
            model.freeze_backbone()
            print(f"   [Epoch {epoch}] Backbone FROZEN (warm-up until epoch {CFG.FREEZE_EPOCHS})")
    elif epoch == CFG.FREEZE_EPOCHS + 1 or (epoch == start_epoch and epoch > CFG.FREEZE_EPOCHS):
        model.unfreeze_backbone()
        print(f"   [Epoch {epoch}] Backbone UNFROZEN — full fine-tuning begins")

    tr = train_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, ema, epoch)

    # NaN recovery
    if not np.isfinite(tr["loss"]) or not np.isfinite(tr["dice"]):
        print(f"\\n⚠️  NaN at epoch {epoch}! Recovering...")
        if resume_path.exists():
            ckpt_r = torch.load(resume_path, map_location=DEVICE)
            model.load_state_dict(ckpt_r["model"])
            if ema and "ema_shadow" in ckpt_r:
                ema.shadow = {k: v.to(DEVICE) for k,v in ckpt_r["ema_shadow"].items()}
            for pg in optimizer.param_groups: pg["lr"] *= 0.5
            print("   ✅ Model restored | LR halved")
        continue

    if ema: ema.apply_shadow()
    va = val_epoch(model, val_loader)
    if ema: ema.restore()

    per_cls = va["dice_per_class"]  # [Meningioma, Glioma, Pituitary]

    history["epoch"].append(epoch)
    history["train_loss"].append(tr["loss"])
    history["val_loss"].append(va["loss"])
    history["val_dice"].append(va["dice"])
    history["val_iou"].append(va["iou"])
    history["dice_menin"].append(per_cls[0])
    history["dice_glioma"].append(per_cls[1])
    history["dice_pituit"].append(per_cls[2])

    if va["dice"] > best_dice + 1e-4:
        best_dice = va["dice"]; no_improve = 0
        ckpt = {
            "epoch": epoch, "best_dice": best_dice, "phase": phase,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        if ema: ckpt["ema_shadow"] = ema.shadow
        torch.save(ckpt, resume_path)
        tag = " ✅ BEST"
    else:
        no_improve += 1
        tag = f" (no improve {no_improve}/{CFG.PATIENCE})"

    elapsed     = (time.time() - t0) / 60
    current_lr  = optimizer.param_groups[1]["lr"]
    # Stage 5 — per-class Dice printed every epoch
    print(f"Epoch {epoch:03d}/{CFG.TOTAL_EPOCHS} [{phase}] | "
          f"Loss: {tr['loss']:.4f}/{va['loss']:.4f} | "
          f"Dice: {va['dice']:.4f} | mIoU: {va['iou']:.4f} | "
          f"LR: {current_lr:.2e} | {elapsed:.1f}min{tag}")
    print(f"   ↳ Menin: {per_cls[0]:.4f} | Glioma: {per_cls[1]:.4f} | Pituit: {per_cls[2]:.4f}")

    with open(log_path, "a", newline="") as f:
        csv.writer(f).writerow([epoch, phase, tr["loss"], va["loss"], va["dice"], va["iou"],
                                 per_cls[0], per_cls[1], per_cls[2]])

    if no_improve >= CFG.PATIENCE:
        print(f"\\n🛑 Early stopping at epoch {epoch} (phase {phase})")
        if phase == "256" and epoch < CFG.EPOCHS_256:
            print("   🔄 Jumping to Phase B (384x384) instead of full stop...")
            switch_to_384(); switched_to_384 = True; no_improve = 0
        else:
            break

total_time = (time.time() - t0) / 60
print(f"\\n🏁 Training complete in {total_time:.1f} min | Best Val Dice: {best_dice:.4f}")
"""))

# ====================================================================================
# CELL 16: Training Curves
# ====================================================================================
cells.append(md("## 📈 Training Curves"))
cells.append(code("""
DARK = '#0d0d0d'
fig, axes = plt.subplots(1, 3, figsize=(20, 5), facecolor=DARK)
fig.suptitle("Deep-MiSR v4 — Training History", fontsize=16, color='white', fontweight='bold')

ax = axes[0]; ax.set_facecolor(DARK)
ax.plot(history["epoch"], history["train_loss"], color='#5599ff', lw=2, label="Train Loss")
ax.plot(history["epoch"], history["val_loss"],   color='#ff6666', lw=2, label="Val Loss")
ax.set_title("Loss", color='white'); ax.legend(frameon=False, labelcolor='white')
ax.tick_params(colors='#666'); [s.set_edgecolor('#333') for s in ax.spines.values()]

ax = axes[1]; ax.set_facecolor(DARK)
ax.plot(history["epoch"], history["val_dice"], color='#66ff99', lw=2.5, label="Mean Val Dice")
ax.axhline(0.90, color='yellow', ls='--', lw=1.5, alpha=0.6, label="Target 0.90")
ax.set_title("Val Dice ↑", color='white'); ax.legend(frameon=False, labelcolor='white')
ax.tick_params(colors='#666'); [s.set_edgecolor('#333') for s in ax.spines.values()]

ax = axes[2]; ax.set_facecolor(DARK)
ax.plot(history["epoch"], history["dice_menin"],  color='#ff5050', lw=2, label="Meningioma")
ax.plot(history["epoch"], history["dice_glioma"], color='#50ff50', lw=2, label="Glioma", ls='--')
ax.plot(history["epoch"], history["dice_pituit"], color='#5077ff', lw=2, label="Pituitary")
ax.axhline(0.87, color='yellow', ls=':', lw=1.2, alpha=0.6, label="Glioma target 0.87")
ax.set_title("Per-Class Dice ↑", color='white'); ax.legend(frameon=False, labelcolor='white', fontsize=9)
ax.tick_params(colors='#666'); [s.set_edgecolor('#333') for s in ax.spines.values()]

# Mark phase transition
if CFG.EPOCHS_256 in history["epoch"]:
    for ax in axes:
        ax.axvline(CFG.EPOCHS_256, color='orange', ls=':', lw=1.5, alpha=0.7, label="Phase B →")

plt.tight_layout()
plt.savefig(f"{CFG.LOG_DIR}/training_curves_v4.png", dpi=120, bbox_inches='tight', facecolor=DARK)
plt.show()
print(f"✅ Curves saved | Best Val Dice: {max(history['val_dice']):.4f}")
print(f"   Best Glioma Dice: {max(history['dice_glioma']):.4f}")
"""))

# ====================================================================================
# CELL 17: Stage 6 — TTA + Post-processing Inference
# ====================================================================================
cells.append(md("## 🔍 Stage 6 — TTA + Morphological Post-processing"))
cells.append(code("""
def predict_with_tta(model, img_tensor, device, nc=4):
    \"\"\"6 geometric TTA augmentations. Returns averaged probability map.\"\"\"
    model.eval()
    fwds = [
        lambda x: x,
        lambda x: torch.flip(x, [3]),
        lambda x: torch.flip(x, [2]),
        lambda x: torch.rot90(x, 1, [2,3]),
        lambda x: torch.rot90(x, 2, [2,3]),
        lambda x: torch.rot90(x, 3, [2,3]),
    ]
    invs = [
        lambda x: x,
        lambda x: torch.flip(x, [3]),
        lambda x: torch.flip(x, [2]),
        lambda x: torch.rot90(x, -1, [2,3]),
        lambda x: torch.rot90(x, -2, [2,3]),
        lambda x: torch.rot90(x, -3, [2,3]),
    ]
    probs_list = []
    with torch.no_grad():
        for f, inv in zip(fwds, invs):
            aug    = f(img_tensor.to(device))
            logits, _, _ = model(aug)
            probs  = torch.softmax(logits, dim=1)
            probs_list.append(inv(probs).cpu())
    return torch.stack(probs_list).mean(0)


def postprocess_mask(pred_mask, min_size=50):
    \"\"\"Binary closing + remove small components per class.\"\"\"
    cleaned = np.zeros_like(pred_mask)
    for cls_id in np.unique(pred_mask):
        if cls_id == 0: continue
        binary = (pred_mask == cls_id).astype(np.uint8)
        binary = ndimage.binary_closing(binary, structure=np.ones((3,3))).astype(np.uint8)
        labeled, n = ndimage.label(binary)
        for i in range(1, n+1):
            comp = (labeled == i)
            if comp.sum() >= min_size:
                cleaned[comp] = cls_id
    return cleaned


# Load best checkpoint (prefer EMA weights)
ckpt = torch.load(f"{CFG.CHECKPOINT_DIR}/best_model.pth", map_location=DEVICE)
if "ema_shadow" in ckpt:
    model.load_state_dict(ckpt["ema_shadow"])
    print(f"✅ Loaded EMA weights | Epoch {ckpt['epoch']} | Best Dice: {ckpt['best_dice']:.4f}")
else:
    model.load_state_dict(ckpt["model"])
    print(f"✅ Loaded model | Epoch {ckpt['epoch']} | Best Dice: {ckpt['best_dice']:.4f}")
model.eval()

DARK = '#0d0d0d'
fig, axes = plt.subplots(4, 4, figsize=(18, 18), facecolor=DARK)
fig.suptitle("Deep-MiSR v4 — TTA + Post-processed Inference",
             fontsize=16, color='white', fontweight='bold', y=0.99)
for col, title in enumerate(["T1c MRI", "Ground Truth", "Raw Prediction", "TTA + Post-proc"]):
    axes[0, col].set_title(title, color='white', fontsize=12, fontweight='bold')

tta_dice_scores = []
for row in range(4):
    img_t, mask_t = val_ds[row * (len(val_ds)//4)]
    img_np  = img_t[0].numpy(); gt = mask_t.numpy()

    with torch.no_grad():
        logits, _, _ = model(img_t.unsqueeze(0).to(DEVICE))
    pred_raw  = logits.argmax(1).squeeze().cpu().numpy()
    avg_probs = predict_with_tta(model, img_t.unsqueeze(0), DEVICE)
    pred_tta  = avg_probs.argmax(1).squeeze().numpy()
    pred_post = postprocess_mask(pred_tta)

    d_list = []
    for c in range(1, CFG.NUM_CLASSES):
        tp = ((pred_post==c) & (gt==c)).sum()
        fp = ((pred_post==c) & (gt!=c)).sum()
        fn = ((pred_post!=c) & (gt==c)).sum()
        d_list.append((2*tp+1e-7)/(2*tp+fp+fn+1e-7))
    tta_dice_scores.append(np.mean(d_list))

    for ax in axes[row]: ax.set_facecolor(DARK); ax.axis('off')
    axes[row,0].imshow(img_np, cmap='gray')
    axes[row,1].imshow(img_np, cmap='gray'); axes[row,1].imshow(label_to_rgb(gt), alpha=0.5)
    axes[row,2].imshow(img_np, cmap='gray'); axes[row,2].imshow(label_to_rgb(pred_raw), alpha=0.5)
    axes[row,3].imshow(img_np, cmap='gray'); axes[row,3].imshow(label_to_rgb(pred_post), alpha=0.5)
    axes[row,3].set_title(f"Dice={np.mean(d_list):.3f}", color='#6af', fontsize=10)

legend = [mpatches.Patch(facecolor=[c/255 for c in LABEL_COLORS[i]], label=CFG.CLASS_NAMES[i])
          for i in range(1, CFG.NUM_CLASSES)]
fig.legend(handles=legend, loc='lower center', ncol=3, frameon=False,
           labelcolor='white', fontsize=11, bbox_to_anchor=(0.5, 0.005))
plt.tight_layout()
plt.savefig(f"{CFG.LOG_DIR}/inference_results_v4.png", dpi=120, bbox_inches='tight', facecolor=DARK)
plt.show()
print(f"\\n✅ TTA + Post-processed sample mean Dice: {np.mean(tta_dice_scores):.4f}")
"""))

# ====================================================================================
# CELL 18: Final Full Evaluation
# ====================================================================================
cells.append(md("## 🏆 Final Evaluation — Full Val Set with TTA + Post-processing"))
cells.append(code("""
print("\\n🚀 Running full validation evaluation (TTA + post-processing)...")
per_class_raw  = {c: [] for c in range(1, CFG.NUM_CLASSES)}
per_class_post = {c: [] for c in range(1, CFG.NUM_CLASSES)}

for i in tqdm(range(len(val_ds)), desc="Evaluating"):
    img_t, mask_t = val_ds[i]; gt = mask_t.numpy()
    avg_probs = predict_with_tta(model, img_t.unsqueeze(0), DEVICE)
    pred_raw  = avg_probs.argmax(1).squeeze().numpy()
    pred_post = postprocess_mask(pred_raw)
    for c in range(1, CFG.NUM_CLASSES):
        for preds, store in [(pred_raw, per_class_raw), (pred_post, per_class_post)]:
            tp = ((preds==c) & (gt==c)).sum()
            fp = ((preds==c) & (gt!=c)).sum()
            fn = ((preds!=c) & (gt==c)).sum()
            store[c].append((2*tp+1e-7)/(2*tp+fp+fn+1e-7))

CLASS_NAMES_FG = {1:"Meningioma", 2:"Glioma", 3:"Pituitary"}
print("\\n" + "="*70)
print("  Deep-MiSR v4 — Final Evaluation Results")
print("="*70)
print(f"  {'Class':<20} {'Raw TTA Dice':>14} {'Post-proc Dice':>16}")
print("-"*70)
all_raw, all_post = [], []
for c in range(1, CFG.NUM_CLASSES):
    dr = np.mean(per_class_raw[c]); dp = np.mean(per_class_post[c])
    all_raw.append(dr); all_post.append(dp)
    print(f"  {CLASS_NAMES_FG[c]:<20} {dr:>14.4f} {dp:>16.4f}   (Δ {dp-dr:+.4f})")
print("-"*70)
print(f"  {'MEAN (Macro)':<20} {np.mean(all_raw):>14.4f} {np.mean(all_post):>16.4f}   (Δ {np.mean(all_post)-np.mean(all_raw):+.4f})")
print("="*70)
v3_base = 0.8730
print(f"\\n  v3 Baseline : Mean=0.8730 | Menin=0.9358 | Glioma=0.7899 | Pituit=0.8932")
print(f"  v4 Final    : Mean={np.mean(all_post):.4f} | Menin={np.mean(per_class_post[1]):.4f} | Glioma={np.mean(per_class_post[2]):.4f} | Pituit={np.mean(per_class_post[3]):.4f}")
print(f"\\n  📈 Improvement over v3: {np.mean(all_post)-v3_base:+.4f}")
"""))

# ====================================================================================
# CELL 19: Export
# ====================================================================================
cells.append(md("## 💾 Export Model"))
cells.append(code("""
torch.save({
    "model_state": model.state_dict(),
    "config": {"num_classes": CFG.NUM_CLASSES, "in_chans": CFG.IN_CHANS,
               "embed_dim": CFG.EMBED_DIM, "backbone": CFG.BACKBONE, "version": "v4"}
}, f"{CFG.LOG_DIR}/deepmisr_v4_weights.pth")
print(f"✅ Weights saved to {CFG.LOG_DIR}/deepmisr_v4_weights.pth")

try:
    model.eval()
    scripted = torch.jit.script(model)
    scripted.save(f"{CFG.LOG_DIR}/deepmisr_v4.pt")
    print(f"✅ TorchScript saved to {CFG.LOG_DIR}/deepmisr_v4.pt")
except Exception as e:
    print(f"TorchScript skipped: {e}")
"""))

# Write notebook
out_path = "/Users/satishyadav/Downloads/DeepMiSR_v3/DeepMiSR_v4_Full_Pipeline.ipynb"
with open(out_path, "w") as f:
    json.dump(nb(cells), f, indent=1)
print(f"✅ Notebook written: {out_path}")
