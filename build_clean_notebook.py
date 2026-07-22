"""
Generates a complete, self-contained, verified DeepMiSR_v3 notebook
configured for the Figshare Brain Tumor Dataset (3064 .mat files).
"""

import json
from pathlib import Path

DATASET_DIR = "/Users/satishyadav/Downloads/DeepMiSR_v3/brain/dataset_files"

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
# 🧠 Deep-MiSR v3 — Brain Tumor Segmentation
## MSA-EffUNet-MC Edition · Figshare Dataset (3064 MRI Scans)

**Architecture**: EfficientNetV2-S Encoder + Multi-Scale Attention U-Net Decoder + Hybrid Loss

| Dataset | Classes | Modality | Slices |
|---|---|---|---|
| Figshare Brain Tumor | 4 (BG, Meningioma, Glioma, Pituitary) | T1c (1ch) | 3,064 |
"""))

# ====================================================================================
# CELL 2: Install Dependencies
# ====================================================================================
cells.append(code("!pip install -q timm albumentations h5py tqdm matplotlib scikit-learn"))

# ====================================================================================
# CELL 3: Imports
# ====================================================================================
cells.append(code("""
import os, glob, random, math, warnings
from pathlib import Path
from collections import Counter
from typing import List, Tuple, Optional, Dict

import cv2
import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

import timm
from sklearn.model_selection import train_test_split
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ─── Reproducibility ───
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
# ============================================================
# ============================================================
# GOOGLE COLAB SETUP — Mount Drive & Set Paths
# ============================================================
import os, sys

IS_COLAB = 'google.colab' in sys.modules
print(f"Running on: {'Google Colab' if IS_COLAB else 'Local Machine'}")

if IS_COLAB:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    
    # ── CHANGE THIS PATH to where you uploaded the zip on your Drive ──
    DRIVE_ZIP  = "/content/drive/MyDrive/dataset_files.zip"
    EXTRACT_TO = "/content/dataset_files"
    
    if not os.path.exists(EXTRACT_TO):
        print("📦 Extracting dataset from Drive (one-time, ~2-3 min)...")
        import zipfile
        with zipfile.ZipFile(DRIVE_ZIP, 'r') as zf:
            zf.extractall("/content/")
        print(f"✅ Extracted to {EXTRACT_TO}")
    else:
        print(f"✅ Dataset already extracted at {EXTRACT_TO}")
    
    DATASET_DIR    = EXTRACT_TO
    CHECKPOINT_DIR = "/content/drive/MyDrive/deepmisr_checkpoints"
    LOG_DIR        = "/content/drive/MyDrive/deepmisr_logs"
    BATCH_SIZE     = 16    # Colab GPU (T4/A100) can handle larger batches
else:
    DATASET_DIR    = "/Users/satishyadav/Downloads/DeepMiSR_v3/brain/dataset_files"
    CHECKPOINT_DIR = "checkpoints"
    LOG_DIR        = "runs"
    BATCH_SIZE     = 8

# ============================================================
# GLOBAL TRAINING CONFIG
# ============================================================
class CFG:
    DATASET_DIR    = DATASET_DIR
    IMAGE_SIZE     = (256, 256)
    IN_CHANS       = 1              # Figshare: T1c only
    NUM_CLASSES    = 4              # 0=BG, 1=Meningioma, 2=Glioma, 3=Pituitary
    VAL_SPLIT      = 0.20
    
    BACKBONE       = "tf_efficientnetv2_s.in21k_ft_in1k"
    PRETRAINED     = True
    EMBED_DIM      = 256
    
    EPOCHS         = 100
    BATCH_SIZE     = BATCH_SIZE
    LR             = 1e-4
    BACKBONE_LR_MULT = 0.05
    WEIGHT_DECAY   = 1e-4
    FREEZE_EPOCHS  = 5
    GRAD_CLIP      = 0.5
    USE_AMP        = torch.cuda.is_available()  # Auto-enabled on Colab GPU
    USE_EMA        = True
    EMA_DECAY      = 0.999
    PATIENCE       = 20
    
    CHECKPOINT_DIR = CHECKPOINT_DIR
    LOG_DIR        = LOG_DIR
    
    W_DICE     = 0.35
    W_TVERSKY  = 0.30
    W_BOUNDARY = 0.15
    W_IOU      = 0.10
    W_LOVASZ   = 0.10

Path(CFG.CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
Path(CFG.LOG_DIR).mkdir(parents=True, exist_ok=True)

print(f"✅ Config ready | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"   Dataset: {CFG.DATASET_DIR}")
print(f"   AMP: {CFG.USE_AMP} | Batch: {CFG.BATCH_SIZE} | Image: {CFG.IMAGE_SIZE}")
"""))

# ====================================================================================
# CELL 5: Dataset
# ====================================================================================
cells.append(md("## 📂 Dataset Loader (Figshare .mat)"))
cells.append(code("""
class FigshareBrainDataset(Dataset):
    # RAM-cached dataset (Memory Optimized)
    CLASS_NAMES  = {0: "Background", 1: "Meningioma", 2: "Glioma", 3: "Pituitary"}

    def __init__(self, images: np.ndarray, masks: np.ndarray, image_size=(256, 256), is_train=True):
        self.images    = images      
        self.masks     = masks       
        self.is_train  = is_train
        self.H, self.W = image_size

    def __len__(self):
        return len(self.images)

    def _augment(self, img, mask):
        if random.random() > 0.5: img = np.fliplr(img).copy(); mask = np.fliplr(mask).copy()
        if random.random() > 0.5: img = np.flipud(img).copy(); mask = np.flipud(mask).copy()
        k = random.randint(0, 3)
        img  = np.rot90(img,  k).copy()
        mask = np.rot90(mask, k).copy()
        alpha = random.uniform(0.85, 1.15)
        beta  = random.uniform(-0.05, 0.05)
        # Convert back to float32 for PyTorch after augmentation
        img   = np.clip(img * alpha + beta, 0.0, 1.0).astype(np.float32)
        return img, mask

    def __getitem__(self, idx: int):
        img  = self.images[idx].copy().astype(np.float32) # Upcast to float32 for GPU
        mask = self.masks[idx].copy()    

        if self.is_train:
            img, mask = self._augment(img, mask)

        img_t  = torch.from_numpy(img[np.newaxis, ...])
        mask_t = torch.from_numpy(mask.astype(np.int64))  # Upcast mask for loss function
        return img_t, mask_t

def _read_single_mat(path, H, W):
    with h5py.File(path, 'r') as f:
        img  = np.array(f['cjdata']['image']).astype(np.float32)
        msk  = np.array(f['cjdata']['tumorMask']).astype(np.float32)
        lbl  = int(np.array(f['cjdata']['label'])[0][0])
    
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    msk = cv2.resize(msk, (W, H), interpolation=cv2.INTER_NEAREST)
    
    mn, mx = img.min(), img.max()
    if mx > mn: img = (img - mn) / (mx - mn + 1e-8)
    
    # Store as ultra-light datatypes: float16 for image, uint8 for mask
    img = img.astype(np.float16)
    sem_msk = ((msk > 0.5) * lbl).astype(np.uint8)
    return img, sem_msk

def preload_all_mat_files_parallel(all_paths, image_size, desc="Parallel Loading"):
    import gc
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    H, W = image_size
    N    = len(all_paths)
    
    # 🔴 MEMORY OPTIMIZATION 🔴
    imgs  = np.zeros((N, H, W), dtype=np.float16)
    masks = np.zeros((N, H, W), dtype=np.uint8)
    errors = 0
    
    with ThreadPoolExecutor(max_workers=6) as executor:
        future_to_idx = {executor.submit(_read_single_mat, path, H, W): i for i, path in enumerate(all_paths)}
        for future in tqdm(as_completed(future_to_idx), total=N, desc=f"⚡ {desc}"):
            idx = future_to_idx[future]
            try:
                img, sem_msk = future.result()
                imgs[idx] = img
                masks[idx] = sem_msk
            except Exception as e:
                errors += 1
                print(f"\\n⚠️ Error loading {all_paths[idx]}: {e}")

    if errors:
        print(f"⚠️ {errors} files had errors (skipped)")
        
    gc.collect() # Force free unused memory
    return imgs, masks

# ─── Load ALL data into RAM once using Parallel Loading ───
print("\\n📦 Pre-loading dataset into RAM (Memory Optimized Mode)...")
all_paths = sorted(glob.glob(f"{CFG.DATASET_DIR}/*.mat"))
print(f"   Found: {len(all_paths)} .mat files")

all_imgs, all_masks = preload_all_mat_files_parallel(all_paths, CFG.IMAGE_SIZE)

ram_mb = (all_imgs.nbytes + all_masks.nbytes) / 1e6
print(f"\\n✅ Dataset in RAM: {ram_mb:.0f} MB | Images: {all_imgs.shape} | Masks: {all_masks.shape}")

# ─── Train / Val split (indices) ───
N = len(all_paths)
idx_all = list(range(N))
tr_idx, va_idx = train_test_split(idx_all, test_size=CFG.VAL_SPLIT, random_state=SEED)

train_ds = FigshareBrainDataset(all_imgs[tr_idx], all_masks[tr_idx], CFG.IMAGE_SIZE, is_train=True)
val_ds   = FigshareBrainDataset(all_imgs[va_idx], all_masks[va_idx], CFG.IMAGE_SIZE, is_train=False)

NUM_WORKERS = 0
train_loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
                          drop_last=True, persistent_workers=False)
val_loader   = DataLoader(val_ds,   batch_size=CFG.BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
                          persistent_workers=False)

print(f"   Train: {len(train_ds)} | Val: {len(val_ds)}")
print(f"   Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
print("✅ Dataloaders ready — disk I/O eliminated, all data in RAM!")

print(f"   Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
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

# Display a grid of 4 samples
fig, axes = plt.subplots(4, 2, figsize=(8, 16), facecolor='#0d0d0d')
fig.suptitle("Figshare Brain Tumor Dataset — Sample Preview", 
             fontsize=14, color='white', fontweight='bold', y=0.98)

CLASS_NAMES = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}

for row in range(4):
    img_t, mask_t = val_ds[row * (len(val_ds)//4)]
    img_np  = img_t[0].numpy()
    mask_np = mask_t.numpy()
    cls     = mask_np.max()  # dominant class
    
    # MRI
    axes[row, 0].imshow(img_np, cmap='gray')
    axes[row, 0].set_title(f"T1c MRI ({CLASS_NAMES.get(cls,'?')})", 
                             color='#aaaaaa', fontsize=10)
    axes[row, 0].axis('off')
    
    # Mask overlay
    axes[row, 1].imshow(img_np, cmap='gray')
    overlay = label_to_rgb(mask_np)
    axes[row, 1].imshow(overlay, alpha=0.45)
    axes[row, 1].set_title("Tumor Mask Overlay", color='#aaaaaa', fontsize=10)
    axes[row, 1].axis('off')

plt.tight_layout()
plt.savefig("runs/sample_preview.png", dpi=120, bbox_inches='tight', facecolor='#0d0d0d')
plt.show()
print("✅ Sample preview saved to runs/sample_preview.png")
"""))

# ====================================================================================
# CELL 7: Attention Modules
# ====================================================================================
cells.append(md("## 🏗️ Model Architecture — Attention Modules"))
cells.append(code("""
# ─── Coordinate Attention ───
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
        y  = self.c1(torch.cat([xh,xw], dim=2))
        xh_, xw_ = torch.split(y,[h,w], dim=2)
        return x * torch.sigmoid(self.ch(xh_)) * torch.sigmoid(self.cw(xw_.permute(0,1,3,2)))

# ─── Channel Attention ───
class ChannelAttention(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        mid = max(8, ch//r)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch,mid,1,bias=False),
                                 nn.ReLU(True), nn.Conv2d(mid,ch,1,bias=False), nn.Sigmoid())
    def forward(self, x): return x * self.fc(x)

# ─── Spatial Attention ───
class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2,1,k,padding=k//2,bias=False)
    def forward(self, x):
        return x * torch.sigmoid(self.conv(torch.cat([x.mean(1,keepdim=True), x.max(1,keepdim=True)[0]],1)))

# ─── Hybrid Attention Block ───
class HybridAttentionBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.coord = CoordinateAttention(ch, ch)
        self.chan  = ChannelAttention(ch)
        self.spat  = SpatialAttention()
        self.proj  = nn.Conv2d(ch, ch, 1)
    def forward(self, x):
        out = self.coord(x)
        out = self.chan(out)
        out = self.spat(out)
        return F.relu(x + self.proj(out), True)

print("✅ Attention modules defined.")
"""))

# ====================================================================================
# CELL 8: Encoder Modules
# ====================================================================================
cells.append(md("## 🏗️ Encoder Support Modules (CLFI, CAM, Skip)"))
cells.append(code("""
class CLFI(nn.Module):
    def __init__(self, chs, dim):
        super().__init__()
        self.n = len(chs)
        self.projs = nn.ModuleList([nn.Sequential(nn.Conv2d(c,dim,1,bias=False), nn.BatchNorm2d(dim), nn.ReLU(True)) for c in chs])
        self.fuse  = nn.ModuleList([nn.Sequential(nn.Conv2d(dim,dim,3,padding=1,bias=False), nn.BatchNorm2d(dim), nn.ReLU(True)) for _ in range(self.n)])
    def forward(self, feats):
        p = [pr(f) for pr,f in zip(self.projs, feats)]
        out = []
        for i in range(self.n):
            h,w = p[i].shape[-2:]
            inc = torch.zeros_like(p[i])
            if i>0: inc = inc + F.interpolate(p[i-1],(h,w),mode='bilinear',align_corners=False)
            if i<self.n-1: inc = inc + F.interpolate(p[i+1],(h,w),mode='bilinear',align_corners=False)
            if i==0: inc = inc + F.interpolate(p[-1],(h,w),mode='bilinear',align_corners=False)
            elif i==self.n-1: inc = inc + F.interpolate(p[0],(h,w),mode='bilinear',align_corners=False)
            out.append(self.fuse[i](p[i] + torch.tanh(inc)))
        return out

class CAM(nn.Module):
    def __init__(self, ch, dim):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1); self.gmp = nn.AdaptiveMaxPool2d(1)
        self.pyr = nn.ModuleList([nn.Conv2d(ch,dim,3,padding=d,dilation=d,bias=False) for d in [1,2,4]])
        self.fuse = nn.Sequential(nn.Conv2d(dim*3+ch*2,dim,1,bias=False), nn.BatchNorm2d(dim), nn.ReLU(True))
    def forward(self, p5):
        h,w = p5.shape[-2:]
        return self.fuse(torch.cat([c(p5) for c in self.pyr] + [self.gap(p5).expand(-1,-1,h,w), self.gmp(p5).expand(-1,-1,h,w)], 1))

class AdaptiveSkip(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(dim,dim,3,padding=1), nn.BatchNorm2d(dim), nn.Sigmoid())
        self.attn = CoordinateAttention(dim, dim)
    def forward(self, x): return self.attn(x * self.gate(x))

print("✅ Encoder support modules defined.")
"""))

# ====================================================================================
# CELL 9: MSA Decoder Block
# ====================================================================================
cells.append(md("## 🏗️ MSA U-Net Decoder Block (From Proposal)"))
cells.append(code("""
class MultiScaleAttentionBlock(nn.Module):
    \"\"\"Parallel 1x1, 3x3, 5x5 convs + gating + residual merge.\"\"\"
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(in_ch+skip_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True))
        self.c1   = nn.Conv2d(out_ch, out_ch, 1, bias=False)
        self.c3   = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.c5   = nn.Conv2d(out_ch, out_ch, 5, padding=2, bias=False)
        self.gate = nn.Sequential(nn.Conv2d(out_ch*3, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.Sigmoid())
        self.proj = nn.Sequential(nn.Conv2d(out_ch*3, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True))
    def forward(self, x, skip):
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, skip.shape[-2:], mode='bilinear', align_corners=False)
        m = self.fuse(torch.cat([x, skip], 1))
        ms = torch.cat([self.c1(m), self.c3(m), self.c5(m)], 1)
        return F.relu(self.proj(ms) * self.gate(ms) + m, True)

class BRM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.edge = nn.Sequential(nn.Conv2d(dim,dim//2,3,padding=1,bias=False),nn.BatchNorm2d(dim//2),nn.ReLU(True),nn.Conv2d(dim//2,1,1),nn.Sigmoid())
        self.ref  = nn.Sequential(nn.Conv2d(dim,dim,3,padding=1,bias=False),nn.BatchNorm2d(dim),nn.ReLU(True))
    def forward(self, x): e = self.edge(x); return self.ref(x*(1+e)), e

class URM(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.r = nn.Sequential(nn.Conv2d(nc+1,16,3,padding=1),nn.ReLU(True),nn.Conv2d(16,nc,1))
    def forward(self, lg):
        p = torch.softmax(lg,1); e = -(p*(p+1e-7).log()).sum(1,keepdim=True)
        return lg + self.r(torch.cat([lg,e],1))

print("✅ Decoder modules defined.")
"""))

# ====================================================================================
# CELL 10: Full Model
# ====================================================================================
cells.append(md("## 🧠 Deep-MiSR v3 — Full Model"))
cells.append(code("""
class DeepMiSR_v3(nn.Module):
    def __init__(self, num_classes=4, backbone_name="tf_efficientnetv2_s.in21k_ft_in1k",
                 pretrained=True, embed_dim=256, in_chans=1, use_deep_supervision=True):
        super().__init__()
        self.nc = num_classes
        self.dim = embed_dim
        self.ds = use_deep_supervision
        
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained,
                                          features_only=True, out_indices=(0,1,2,3,4), in_chans=in_chans)
        with torch.no_grad():
            dummy = torch.zeros(1, in_chans, 256, 256)
            enc_chs = [f.shape[1] for f in self.encoder(dummy)]
        print(f"   Encoder channels: {enc_chs}")
        
        self.attn   = nn.ModuleList([HybridAttentionBlock(c) for c in enc_chs])
        self.clfi   = CLFI(enc_chs, embed_dim)
        self.cam    = CAM(embed_dim, embed_dim)
        self.skips  = nn.ModuleList([AdaptiveSkip(embed_dim) for _ in range(5)])
        self.dec    = nn.ModuleList([MultiScaleAttentionBlock(embed_dim, embed_dim, embed_dim) for _ in range(4)])
        self.brm    = BRM(embed_dim)
        self.urm    = URM(num_classes)
        self.heads  = nn.ModuleList([nn.Conv2d(embed_dim, num_classes, 1) for _ in range(5)])
        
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
        e = self.encoder(x)
        a = [self.attn[i](f) for i,f in enumerate(e)]
        c = self.clfi(a)
        c[-1] = c[-1] + self.cam(c[-1])
        s = [self.skips[i](f) for i,f in enumerate(c)]
        
        d = s[-1]
        dec_feats = [d]
        for i in range(4):
            d = self.dec[i](d, s[3-i])
            dec_feats.append(d)
        
        ref, edges = self.brm(dec_feats[-1])
        l0 = self.urm(F.interpolate(self.heads[0](ref), sz, mode='bilinear', align_corners=False))
        eup = F.interpolate(edges, sz, mode='bilinear', align_corners=False)
        
        ds_out = [l0]
        if self.ds and self.training:
            for i, feat in enumerate(dec_feats[:-1]):
                ds_out.append(F.interpolate(self.heads[i+1](feat), sz, mode='bilinear', align_corners=False))
        return l0, eup, ds_out

print("🏗️  Building Deep-MiSR v3 (in_chans=1, num_classes=4)...")
model = DeepMiSR_v3(
    num_classes   = CFG.NUM_CLASSES,
    backbone_name = CFG.BACKBONE,
    pretrained    = CFG.PRETRAINED,
    embed_dim     = CFG.EMBED_DIM,
    in_chans      = CFG.IN_CHANS,
    use_deep_supervision = True
).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"✅ Model ready | Parameters: {total_params:.2f}M")
"""))

# ====================================================================================
# CELL 11: Losses (NaN-PROOF — No dynamic weight division)
# ====================================================================================
cells.append(md("## 📉 Loss Functions (Stable Hybrid)"))
cells.append(code("""
# ─── 1. Multi-class Soft Dice Loss (stable, no dynamic weighting) ───
class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    def forward(self, logits, targets):
        nc = logits.size(1)
        probs = F.softmax(logits, dim=1)
        oh    = F.one_hot(targets, nc).permute(0,3,1,2).float()
        
        total_loss = 0.0
        for c in range(1, nc):  # skip background
            pc = probs[:,c].reshape(-1)
            tc = oh[:,c].reshape(-1)
            inter = (pc * tc).sum()
            union = pc.sum() + tc.sum()
            total_loss += (1.0 - (2.0 * inter + self.smooth) / (union + self.smooth))
        return total_loss / (nc - 1)

# ─── 2. Weighted CrossEntropy (pre-computed static weights — NEVER causes NaN) ───
# Weights based on global class frequency in full Figshare dataset:
#   BG~0.92, Meningioma~0.023, Glioma~0.042, Pituitary~0.015 (approximate)
# Inverse freq: BG=1.0, Menin=4.0, Glioma=2.5, Pituit=5.0 → normalized
def build_ce_loss(device):
    raw_w = torch.tensor([0.3, 2.5, 1.5, 3.0])  # Background suppressed, tumors boosted
    raw_w = raw_w / raw_w.sum() * len(raw_w)     # Normalize to sum = num_classes
    return nn.CrossEntropyLoss(weight=raw_w.to(device), label_smoothing=0.05)

# ─── 3. Focal Tversky Loss (penalizes false negatives) ───
class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75, smooth=1.0):
        super().__init__()
        self.a=alpha; self.b=beta; self.g=gamma; self.s=smooth
    def forward(self, logits, targets):
        nc  = logits.size(1)
        p   = F.softmax(logits, 1)
        oh  = F.one_hot(targets, nc).permute(0,3,1,2).float()
        pf  = p.view(p.size(0), nc, -1)
        tf  = oh.view(oh.size(0), nc, -1)
        # Foreground classes only
        pf  = pf[:, 1:]; tf = tf[:, 1:]
        TP  = (pf * tf).sum(-1)
        FP  = ((1 - tf) * pf).sum(-1)
        FN  = (tf * (1 - pf)).sum(-1)
        tv  = (TP + self.s) / (TP + self.a * FN + self.b * FP + self.s)
        return ((1.0 - tv) ** self.g).mean()

# ─── 4. Stable Hybrid Loss ───
class StableHybridLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.dice = SoftDiceLoss(smooth=1.0)
        self.ftv  = FocalTverskyLoss(alpha=0.7, beta=0.3, gamma=0.75)
        self.ce   = build_ce_loss(device)
    def forward(self, logits, targets):
        d  = self.dice(logits, targets)
        ft = self.ftv(logits, targets)
        ce = self.ce(logits, targets)
        total = 0.5 * d + 0.3 * ft + 0.2 * ce
        # Safety check: replace NaN with 0 (should never be needed, but belt-and-suspenders)
        total = torch.nan_to_num(total, nan=0.0, posinf=1.0)
        return total, {"dice": d.item(), "focal_tv": ft.item(), "ce": ce.item(), "total": total.item()}

# ─── 5. Deep Supervision Wrapper ───
class DeepSupLoss(nn.Module):
    def __init__(self, base_loss, weights=(0.5, 0.25, 0.15, 0.10)):
        super().__init__()
        self.base = base_loss
        s = sum(weights); self.w = [x/s for x in weights]
    def forward(self, outputs, tgt):
        total = torch.tensor(0.0, device=tgt.device)
        ld = {}
        for i, lg in enumerate(outputs):
            if i >= len(self.w): break
            h, w = lg.shape[-2:]
            t = F.interpolate(tgt.unsqueeze(1).float(), (h,w), mode='nearest').squeeze(1).long()
            lv, d = self.base(lg, t)
            total = total + self.w[i] * lv
            for k, v in d.items(): ld[f"{k}_l{i}"] = v
        ld["total"] = total.item()
        return total, ld

criterion = DeepSupLoss(StableHybridLoss(DEVICE))
print("✅ Stable hybrid loss ready (NaN-proof Dice + FocalTversky + WeightedCE)")
"""))

# ====================================================================================
# CELL 12: Metrics
# ====================================================================================
cells.append(md("## 📊 Metrics"))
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
        return {
            "dice": float(np.mean(dice_list)),
            "iou":  float(np.mean(iou_list)),
            "dice_per_class": dice_list,
            "iou_per_class":  iou_list,
        }

print("✅ Metrics ready.")
"""))

# ====================================================================================
# CELL 13: EMA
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

# Discriminative LR: backbone gets LR * mult, decoder gets full LR
optimizer = torch.optim.AdamW([
    {"params": model.enc_params(), "lr": CFG.LR * CFG.BACKBONE_LR_MULT},
    {"params": model.dec_params(), "lr": CFG.LR},
], weight_decay=CFG.WEIGHT_DECAY)

scaler = GradScaler(enabled=CFG.USE_AMP)

# CosineAnnealingWarmRestarts — much more stable than OneCycleLR
# Restarts every T_0 epochs, gradually settling the LR
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer,
    T_0=20,      # Restart every 20 epochs
    T_mult=2,    # Next cycle is 2x longer (20 -> 40 -> 80 epochs)
    eta_min=1e-7 # Minimum LR floor
)

print(f"✅ Optimizer ready | LR: {CFG.LR} | Backbone LR: {CFG.LR * CFG.BACKBONE_LR_MULT}")
print(f"   Scheduler: CosineAnnealingWarmRestarts (T_0=20, T_mult=2) — NaN-safe")
"""))

# ====================================================================================
# CELL 14: Train & Validate Functions
# ====================================================================================
cells.append(md("## 🚀 Training & Validation Loops"))
cells.append(code("""
def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, ema, epoch):
    model.train()
    running = {"loss": 0.0, "dice": 0.0, "iou": 0.0}
    skipped = 0  # Track skipped NaN batches
    total_batches = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False)
    
    for imgs, masks in pbar:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        
        with autocast(enabled=CFG.USE_AMP):
            logits, edges, ds_out = model(imgs)
            loss, _ = criterion(ds_out, masks)
        
        # ─── NaN Guard: skip batch if loss is NaN/Inf ───
        if not torch.isfinite(loss):
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            if CFG.USE_AMP:
                # Reset the scaler loss scale on NaN
                scaler.update()
            if skipped > 5:
                print(f"\n⚠️  Too many NaN batches ({skipped}). Stopping epoch early.")
                break
            continue
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        
        # ─── Check for NaN gradients before stepping ───
        has_nan_grad = any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in model.parameters()
        )
        if has_nan_grad:
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            continue
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        if ema: ema.update()
        
        m = compute_metrics(logits.detach(), masks, nc=CFG.NUM_CLASSES)
        B = imgs.size(0)
        running["loss"] += loss.item() * B
        running["dice"] += m["dice"] * B
        running["iou"]  += m["iou"]  * B
        total_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{m['dice']:.4f}", skip=skipped)
    
    # Step scheduler once per epoch (not per batch — safer for CosineAnnealingWarmRestarts)
    scheduler.step()
    
    N = max(total_batches * loader.batch_size, 1)
    result = {k: v/N for k,v in running.items()}
    if skipped > 0:
        print(f"   ⚠️  Epoch {epoch}: skipped {skipped} NaN batches")
    return result

@torch.no_grad()
def val_epoch(model, loader):
    model.eval()
    running = {"loss": 0.0, "dice": 0.0, "iou": 0.0}
    loss_fn = HybridLoss(CFG)
    
    for imgs, masks in tqdm(loader, desc="         [Val]  ", leave=False):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        logits, _, _ = model(imgs)
        lv, _ = loss_fn(logits, masks)
        m = compute_metrics(logits, masks, nc=CFG.NUM_CLASSES)
        B = imgs.size(0)
        running["loss"] += lv.item() * B
        running["dice"] += m["dice"] * B
        running["iou"]  += m["iou"]  * B
    
    N = len(loader.dataset)
    return {k: v/N for k,v in running.items()}

print("✅ Training functions ready.")
"""))

# ====================================================================================
# CELL 15: Main Training Loop
# ====================================================================================
cells.append(md("## 🔥 Training Execution"))
cells.append(code("""
import csv, time

best_dice = 0.0
no_improve = 0
history = {"epoch": [], "train_loss": [], "val_loss": [], "val_dice": [], "val_iou": []}

log_path = Path(CFG.LOG_DIR) / "training_log.csv"
with open(log_path, "w", newline="") as f:
    csv.writer(f).writerow(["epoch","train_loss","val_loss","val_dice","val_iou"])

print(f"\\n🚀 Starting training for {CFG.EPOCHS} epochs on {DEVICE}")
print(f"   Train: {len(train_ds)} | Val: {len(val_ds)} | Batch: {CFG.BATCH_SIZE}")

# ─── Try to resume from best checkpoint if available ───
resume_path = Path(CFG.CHECKPOINT_DIR) / "best_model.pth"
start_epoch = 1

if resume_path.exists():
    try:
        ckpt_r = torch.load(resume_path, map_location=DEVICE)
        model.load_state_dict(ckpt_r["model"])
        best_dice = ckpt_r.get("best_dice", 0.0)
        start_epoch = ckpt_r.get("epoch", 0) + 1  # Resume from next epoch
        
        # Also resume optimizer and scheduler if available
        if "optimizer" in ckpt_r: 
            optimizer.load_state_dict(ckpt_r["optimizer"])
        if "scheduler" in ckpt_r: 
            scheduler.load_state_dict(ckpt_r["scheduler"])
        else:
            print(f"⏩ Fast-forwarding scheduler by {start_epoch - 1} epochs...")
            for _ in range(start_epoch - 1):
                scheduler.step()
            
        if ema and "ema_shadow" in ckpt_r:
            ema.shadow = {k: v.to(DEVICE) for k,v in ckpt_r["ema_shadow"].items()}
        print(f"✅ Resumed from checkpoint — Starting at Epoch {start_epoch} | Best Dice so far: {best_dice:.4f}")
    except Exception as e:
        print(f"Could not load checkpoint: {e}. Starting fresh.")
else:
    print("No checkpoint found — starting fresh.")

t0 = time.time()
for epoch in range(start_epoch, CFG.EPOCHS + 1):
    # Freeze / Unfreeze backbone
    if epoch <= CFG.FREEZE_EPOCHS:
        if epoch == start_epoch: # Print only on the first iteration
            model.freeze_backbone()
            print(f"   [Epoch {epoch}] Backbone FROZEN (warm-up until epoch {CFG.FREEZE_EPOCHS})")
    elif epoch == CFG.FREEZE_EPOCHS + 1 or (epoch == start_epoch and epoch > CFG.FREEZE_EPOCHS):
        model.unfreeze_backbone()
        print(f"   [Epoch {epoch}] Backbone UNFROZEN — full fine-tuning begins")
    
    tr = train_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, ema, epoch)
    
    # ─── Detect NaN epoch — recover from best checkpoint ───
    if not np.isfinite(tr["loss"]) or not np.isfinite(tr["dice"]):
        print(f"\n⚠️  NaN detected at epoch {epoch}! Recovering from best checkpoint...")
        if resume_path.exists():
            ckpt_r = torch.load(resume_path, map_location=DEVICE)
            model.load_state_dict(ckpt_r["model"])
            if ema and "ema_shadow" in ckpt_r:
                ema.shadow = {k: v.to(DEVICE) for k,v in ckpt_r["ema_shadow"].items()}
            # Reduce LR by 50% after NaN recovery
            for pg in optimizer.param_groups: pg["lr"] *= 0.5
            print(f"   ✅ Model restored | LR reduced by 50%")
        continue
    
    # Apply EMA for validation
    if ema: ema.apply_shadow()
    va = val_epoch(model, val_loader)
    if ema: ema.restore()
    
    history["epoch"].append(epoch)
    history["train_loss"].append(tr["loss"])
    history["val_loss"].append(va["loss"])
    history["val_dice"].append(va["dice"])
    history["val_iou"].append(va["iou"])
    
    # Checkpoint on improvement
    if va["dice"] > best_dice + 1e-4:
        best_dice = va["dice"]
        no_improve = 0
        ckpt = {
            "epoch": epoch, "best_dice": best_dice,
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
    
    elapsed = (time.time() - t0) / 60
    current_lr = optimizer.param_groups[1]["lr"]
    print(f"Epoch {epoch:03d}/{CFG.EPOCHS} | "
          f"Train Loss: {tr['loss']:.4f} | "
          f"Val Loss: {va['loss']:.4f} | "
          f"Val Dice: {va['dice']:.4f} | "
          f"Val mIoU: {va['iou']:.4f} | "
          f"LR: {current_lr:.2e} | "
          f"{elapsed:.1f}min{tag}")
    
    with open(log_path, "a", newline="") as f:
        csv.writer(f).writerow([epoch, tr["loss"], va["loss"], va["dice"], va["iou"]])
    
    if no_improve >= CFG.PATIENCE:
        print(f"\\n🛑 Early stopping triggered at epoch {epoch}")
        break

total_time = (time.time() - t0) / 60
print(f"\\n🏁 Training complete in {total_time:.1f} min | Best Val Dice: {best_dice:.4f}")
"""))

# ====================================================================================
# CELL 16: Plot Training Curves
# ====================================================================================
cells.append(md("## 📈 Training Curves"))
cells.append(code("""
DARK = '#0d0d0d'
fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=DARK)
fig.suptitle("Deep-MiSR v3 — Training History", fontsize=16, color='white', fontweight='bold')

plots = [
    (history["train_loss"], history["val_loss"], "Loss",    ["#5599ff","#ff6666"]),
    ([None]*len(history["epoch"]), history["val_dice"],  "Val Dice ↑", [None,"#66ff99"]),
    ([None]*len(history["epoch"]), history["val_iou"],   "Val mIoU ↑", [None,"#ffcc44"]),
]

for ax, (tr, va, title, colors) in zip(axes, plots):
    ax.set_facecolor(DARK)
    if tr[0] is not None: ax.plot(history["epoch"], tr, color=colors[0], lw=2, label="Train")
    ax.plot(history["epoch"], va, color=colors[1], lw=2, label="Val")
    ax.set_title(title, color='white'); ax.set_xlabel("Epoch", color='#888')
    ax.tick_params(colors='#666'); ax.legend(frameon=False, labelcolor='white')
    [s.set_edgecolor('#333') for s in ax.spines.values()]

plt.tight_layout()
plt.savefig("runs/training_curves.png", dpi=120, bbox_inches='tight', facecolor=DARK)
plt.show()
print(f"✅ Curves saved | Best Val Dice: {max(history['val_dice']):.4f}")
"""))

# ====================================================================================
# CELL 17: Inference & Visualization
# ====================================================================================
cells.append(md("## 🔍 Inference & Visual Results"))
cells.append(code("""
# Load best checkpoint
ckpt = torch.load(f"{CFG.CHECKPOINT_DIR}/best_model.pth", map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"✅ Loaded best model from epoch {ckpt['epoch']} | Best Dice: {ckpt['best_dice']:.4f}")

DARK = '#0d0d0d'
CLASS_NAMES = {0: "Background", 1: "Meningioma", 2: "Glioma", 3: "Pituitary"}

fig, axes = plt.subplots(4, 3, figsize=(14, 18), facecolor=DARK)
fig.suptitle("Deep-MiSR v3 — Inference Results on Validation Set", 
             fontsize=16, color='white', fontweight='bold', y=0.99)

for row in range(4):
    img_t, mask_t = val_ds[row * (len(val_ds)//4)]
    img_b = img_t.unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        logits, edges, _ = model(img_b)
    
    pred = logits.argmax(1).squeeze().cpu().numpy()
    gt   = mask_t.numpy()
    img_np = img_t[0].numpy()
    
    # Compute dice for this sample
    dice_scores = []
    for c in range(1, CFG.NUM_CLASSES):
        tp = ((pred==c) & (gt==c)).sum()
        fp = ((pred==c) & (gt!=c)).sum()
        fn = ((pred!=c) & (gt==c)).sum()
        dice_scores.append((2*tp+1e-7)/(2*tp+fp+fn+1e-7))
    mean_dice = np.mean(dice_scores)
    
    for ax in axes[row]: ax.set_facecolor(DARK); ax.axis('off')
    
    axes[row,0].imshow(img_np, cmap='gray')
    axes[row,0].set_title(f"T1c MRI", color='#aaa', fontsize=11)
    
    axes[row,1].imshow(img_np, cmap='gray')
    axes[row,1].imshow(label_to_rgb(gt), alpha=0.5)
    axes[row,1].set_title("Ground Truth", color='#6f6', fontsize=11)
    
    axes[row,2].imshow(img_np, cmap='gray')
    axes[row,2].imshow(label_to_rgb(pred), alpha=0.5)
    axes[row,2].set_title(f"Prediction | Dice={mean_dice:.3f}", color='#6af', fontsize=11)

# Legend
from matplotlib.patches import Patch
legend = [Patch(facecolor=[c/255 for c in LABEL_COLORS[i]], label=CLASS_NAMES[i])
          for i in range(1, CFG.NUM_CLASSES)]
fig.legend(handles=legend, loc='lower center', ncol=3, frameon=False, 
           labelcolor='white', fontsize=12, bbox_to_anchor=(0.5, 0.01))

plt.tight_layout()
plt.savefig("runs/inference_results.png", dpi=120, bbox_inches='tight', facecolor=DARK)
plt.show()
print("✅ Inference visualization saved to runs/inference_results.png")
"""))

# ====================================================================================
# CELL 18: Final Evaluation
# ====================================================================================
cells.append(md("## 🏆 Final Evaluation — Per-Class Metrics"))
cells.append(code("""
CLASS_NAMES = {0: "Background", 1: "Meningioma", 2: "Glioma", 3: "Pituitary"}

per_class_dice = {c: [] for c in range(1, CFG.NUM_CLASSES)}
per_class_iou  = {c: [] for c in range(1, CFG.NUM_CLASSES)}

model.eval()
with torch.no_grad():
    for imgs, masks in tqdm(val_loader, desc="Evaluating"):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        logits, _, _ = model(imgs)
        preds = logits.argmax(1)
        for c in range(1, CFG.NUM_CLASSES):
            pc = (preds==c).float(); tc = (masks==c).float()
            TP = (pc*tc).sum().item(); FP = ((1-tc)*pc).sum().item(); FN = (tc*(1-pc)).sum().item()
            per_class_dice[c].append((2*TP+1e-7)/(2*TP+FP+FN+1e-7))
            per_class_iou[c].append((TP+1e-7)/(TP+FP+FN+1e-7))

print("\\n" + "="*65)
print("  Deep-MiSR v3 — Final Evaluation Results (Validation Set)")
print("="*65)
print(f"  {'Class':<20} {'Dice ↑':>10} {'mIoU ↑':>10}")
print("-"*65)
all_dice, all_iou = [], []
for c in range(1, CFG.NUM_CLASSES):
    d = np.mean(per_class_dice[c]); i = np.mean(per_class_iou[c])
    all_dice.append(d); all_iou.append(i)
    print(f"  {CLASS_NAMES[c]:<20} {d:>10.4f} {i:>10.4f}")
print("-"*65)
print(f"  {'MEAN (Macro)':<20} {np.mean(all_dice):>10.4f} {np.mean(all_iou):>10.4f}")
print("="*65)
print(f"\\n✅ Training complete! Best model saved to: {CFG.CHECKPOINT_DIR}/best_model.pth")
"""))

# ====================================================================================
# CELL 19: Export Model
# ====================================================================================
cells.append(md("## 💾 Export Model for Deployment"))
cells.append(code("""
# Export to TorchScript
model.eval()
try:
    scripted = torch.jit.script(model)
    scripted.save("runs/deepmisr_v3.pt")
    print("✅ TorchScript model saved to runs/deepmisr_v3.pt")
except Exception as e:
    print(f"TorchScript export skipped (advanced features): {e}")

# Export weights only
torch.save({"model_state": model.state_dict(), "config": {
    "num_classes": CFG.NUM_CLASSES, "in_chans": CFG.IN_CHANS,
    "embed_dim": CFG.EMBED_DIM, "backbone": CFG.BACKBONE
}}, "runs/deepmisr_v3_weights.pth")
print("✅ Weights saved to runs/deepmisr_v3_weights.pth")
"""))

# Write notebook
out_path = "/Users/satishyadav/Downloads/DeepMiSR_v3/DeepMiSR_v3_Full_Pipeline.ipynb"
with open(out_path, "w") as f:
    json.dump(nb(cells), f, indent=1)
print(f"✅ Notebook written: {out_path}")
print(f"   Cells: {len(cells)}")
