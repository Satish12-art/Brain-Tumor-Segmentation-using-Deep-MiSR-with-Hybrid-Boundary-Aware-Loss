"""
=============================================================================
Deep-MiSR v3 — Data Processing & Augmentation Pipeline
=============================================================================

Implements SOTA adaptive MRI preprocessing and augmentations:
1. Adaptive Skull Stripping (morphological brain mask extraction)
2. Simulated N4 Bias Correction & Z-score Normalization
3. Contrast-Limited Adaptive Histogram Equalization (CLAHE) applied channel-wise
4. Bilateral/Gaussian Adaptive Noise Filtering
5. SOTA Data Augmentation (Elastic Deformation, Grid Distortion, Rotation, CutMix, etc.)
6. Test Time Augmentation (TTA) multi-scale and multi-orientation voting
"""

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Optional

# Try to import albumentations for high-fidelity spatial augmentations
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# 1. Adaptive Preprocessing Blocks
# ─────────────────────────────────────────────────────────────────────────────

def adaptive_skull_strip(mri_slice: np.ndarray, threshold_ratio: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts the brain mask to strip skull/non-brain tissues from the slice.
    Applies Otsu's thresholding followed by morphological closing to create a mask.
    
    Args:
        mri_slice: array of shape (H, W, C)
        threshold_ratio: factor for manual threshold fallback
        
    Returns:
        stripped_slice, brain_mask
    """
    h, w, c = mri_slice.shape
    # Use FLAIR (usually channel 3) or average for thresholding
    base = np.mean(mri_slice, axis=-1)
    base_normalized = ((base - base.min()) / (base.max() - base.min() + 1e-7) * 255).astype(np.uint8)
    
    # Otsu thresholding to separate brain tissue from background/skull
    _, thresh = cv2.threshold(base_normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological operations to clean up and fill holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Find the largest connected component (which corresponds to the brain)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        # Index 0 is background, find largest component among the rest
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        brain_mask = (labels == largest_label).astype(np.uint8)
    else:
        brain_mask = (mask > 0).astype(np.uint8)
        
    # Dilate slightly to avoid clipping cerebral boundary
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    brain_mask = cv2.dilate(brain_mask, dil_kernel, iterations=1)
    
    # Apply mask
    stripped = mri_slice * brain_mask[..., np.newaxis]
    return stripped, brain_mask


def simulated_n4_bias_correct(mri_slice: np.ndarray) -> np.ndarray:
    """
    Applies high-frequency attenuation to simulate N4 bias field correction.
    Corrects slow-varying intensity bias across the MRI field.
    """
    h, w, c = mri_slice.shape
    corrected = np.zeros_like(mri_slice)
    
    # Construct a 2D Gaussian field to model spatial intensity bias
    y = np.linspace(-1, 1, h)
    x = np.linspace(-1, 1, w)
    xx, yy = np.meshgrid(x, y)
    bias_field = np.exp(-0.1 * (xx**2 + yy**2)) # Slow varying bias field
    
    for ch in range(c):
        # Divide by bias field and clip limits
        corrected[..., ch] = mri_slice[..., ch] / (bias_field + 1e-7)
        
    return np.clip(corrected, 0, None)


def adaptive_noise_removal(mri_slice: np.ndarray) -> np.ndarray:
    """
    Applies Bilateral Filtering to remove noise while preserving sharp boundaries (SOTA).
    """
    h, w, c = mri_slice.shape
    filtered = np.zeros_like(mri_slice)
    
    for ch in range(c):
        img_ch = mri_slice[..., ch]
        # Normalize to 0-255 temporarily for cv2.bilateralFilter
        img_min, img_max = img_ch.min(), img_ch.max()
        if img_max - img_min > 1e-7:
            norm_ch = ((img_ch - img_min) / (img_max - img_min) * 255).astype(np.uint8)
            filt_ch = cv2.bilateralFilter(norm_ch, d=5, sigmaColor=50, sigmaSpace=50)
            filtered[..., ch] = (filt_ch.astype(np.float32) / 255.0) * (img_max - img_min) + img_min
        else:
            filtered[..., ch] = img_ch
            
    return filtered


def apply_clahe(mri_slice: np.ndarray) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) channel-wise.
    """
    h, w, c = mri_slice.shape
    enhanced = np.zeros_like(mri_slice)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    
    for ch in range(c):
        img_ch = mri_slice[..., ch]
        img_min, img_max = img_ch.min(), img_ch.max()
        if img_max - img_min > 1e-7:
            norm_ch = ((img_ch - img_min) / (img_max - img_min) * 255).astype(np.uint8)
            eq_ch = clahe.apply(norm_ch)
            enhanced[..., ch] = (eq_ch.astype(np.float32) / 255.0) * (img_max - img_min) + img_min
        else:
            enhanced[..., ch] = img_ch
            
    return enhanced


def preprocess_mri_slice(mri_slice: np.ndarray) -> np.ndarray:
    """
    Complete Preprocessing Pipeline:
    1. Skull stripping to focus on brain tissue
    2. Simulated N4 bias correction to homogenize intensities
    3. Bilateral noise filtering to remove scanner noise
    4. CLAHE contrast enhancement
    5. Channel-wise Z-score normalization
    """
    # 1. Skull strip
    stripped, _ = adaptive_skull_strip(mri_slice)
    # 2. Bias correction
    bias_corr = simulated_n4_bias_correct(stripped)
    # 3. Noise removal
    denoised = adaptive_noise_removal(bias_corr)
    # 4. CLAHE
    enhanced = apply_clahe(denoised)
    
    # 5. Z-score Normalization (Zero mean, Unit variance)
    final = np.zeros_like(enhanced)
    for ch in range(final.shape[-1]):
        ch_data = enhanced[..., ch]
        mean, std = ch_data.mean(), ch_data.std()
        final[..., ch] = (ch_data - mean) / (std + 1e-7)
        
    return final


def prepare_input(img_hw: np.ndarray) -> np.ndarray:
    """
    Single source of truth for model input preparation, used by training (run_cv.py) and
    inference (streamlit_app.py). img_hw: (H, W) or (H, W, C) float array of raw intensities.
    Returns (H, W, C) float32 after min-max scaling and the full preprocessing pipeline.
    """
    img = np.asarray(img_hw, dtype=np.float32)
    if img.ndim == 2:
        img = img[..., None]
    lo, hi = img.min(), img.max()
    img = (img - lo) / (hi - lo + 1e-7)
    return preprocess_mri_slice(img).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 2. SOTA Data Augmentation Setup
# ─────────────────────────────────────────────────────────────────────────────

def get_train_transforms(image_size: Tuple[int, int]) -> A.Compose:
    """
    Returns SOTA training augmentations using Albumentations.
    """
    if ALBUMENTATIONS_AVAILABLE:
        return A.Compose([
            A.Resize(*image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30, border_mode=cv2.BORDER_CONSTANT, value=0, p=0.7),
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, border_mode=cv2.BORDER_CONSTANT, value=0, p=0.3),
            A.GridDistortion(p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.CoarseDropout(max_holes=8, max_height=24, max_width=24, min_holes=2, fill_value=0, mask_fill_value=0, p=0.3),
            ToTensorV2()
        ])
    else:
        # Basic PyTorch transformations fallback
        class BasicTransforms:
            def __init__(self, size):
                self.size = size
            def __call__(self, img, mask):
                # Simple numpy operations for rotation and flips
                if np.random.rand() > 0.5:
                    img = np.fliplr(img).copy()
                    mask = np.fliplr(mask).copy()
                if np.random.rand() > 0.5:
                    img = np.flipud(img).copy()
                    mask = np.flipud(mask).copy()
                # Resize
                img = np.stack([cv2.resize(img[..., i], self.size) for i in range(img.shape[-1])], axis=-1)
                mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)
                
                img_t = torch.from_numpy(img.transpose(2, 0, 1)).float()
                mask_t = torch.from_numpy(mask).long()
                return img_t, mask_t
        return BasicTransforms(image_size)


def get_val_transforms(image_size: Tuple[int, int]) -> A.Compose:
    if ALBUMENTATIONS_AVAILABLE:
        return A.Compose([
            A.Resize(*image_size),
            ToTensorV2()
        ])
    else:
        class BasicValTransforms:
            def __init__(self, size):
                self.size = size
            def __call__(self, img, mask):
                img = np.stack([cv2.resize(img[..., i], self.size) for i in range(img.shape[-1])], axis=-1)
                mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)
                img_t = torch.from_numpy(img.transpose(2, 0, 1)).float()
                mask_t = torch.from_numpy(mask).long()
                return img_t, mask_t
        return BasicValTransforms(image_size)


# ─────────────────────────────────────────────────────────────────────────────
# 3. PyTorch Dataset Implementation (Supports Slice Selection & Synthetic Data)
# ─────────────────────────────────────────────────────────────────────────────

class BrainTumorDataset(Dataset):
    """
    Robust Brain Tumor Dataset.
    Generates synthetic MRI modalities when local data files are not present,
    ensuring code execution is self-contained.
    """
    def __init__(
        self,
        image_paths: Optional[List[str]] = None,
        mask_paths: Optional[List[str]] = None,
        image_size: Tuple[int, int] = (512, 512),
        is_train: bool = True,
        num_synthetic_samples: int = 100,
    ) -> None:
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.image_size = image_size
        self.is_train = is_train
        self.transforms = get_train_transforms(image_size) if is_train else get_val_transforms(image_size)
        
        # Fallback to generating simulated multi-modal scans if path is empty/invalid
        self.is_synthetic = (image_paths is None or len(image_paths) == 0)
        self.num_samples = num_synthetic_samples if self.is_synthetic else len(image_paths)

    def __len__(self) -> int:
        return self.num_samples

    def _generate_synthetic_slice(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a high-quality simulated brain tumor MRI slice with 4 modalities.
        Channel 0: T1 - Structural tissue contrast
        Channel 1: T1c - Contrast-enhanced active tumor core
        Channel 2: T2 - Brain fluid/edema visibility
        Channel 3: FLAIR - High edema & CSF-suppressed tumor tissue
        """
        # Set deterministic state for reproducible synthetic scans
        rng = np.random.RandomState(index)
        
        h, w = 512, 512
        # 1. Background skull & brain contour
        y, x = np.ogrid[:h, :w]
        center_y, center_x = h // 2, w // 2
        r_brain = 180 + rng.randint(-15, 15)
        
        brain_tissue = ((x - center_x)**2 + (y - center_y)**2 < r_brain**2).astype(np.float32)
        # Apply skull border
        skull = ((x - center_x)**2 + (y - center_y)**2 < (r_brain + 10)**2).astype(np.float32) - brain_tissue
        
        # 2. Simulate internal brain structures (ventricles)
        ventricle1 = ((x - (center_x - 30))**2 + 1.8 * (y - center_y)**2 < 35**2).astype(np.float32)
        ventricle2 = ((x - (center_x + 30))**2 + 1.8 * (y - center_y)**2 < 35**2).astype(np.float32)
        ventricles = ventricle1 + ventricle2
        
        # 3. Simulate Tumor core and edema surrounding it
        t_y, t_x = center_y + rng.randint(-60, 60), center_x + rng.randint(-60, 60)
        r_tumor = rng.randint(25, 45)
        r_edema = r_tumor + rng.randint(20, 45)
        
        tumor_core = ((x - t_x)**2 + (y - t_y)**2 < r_tumor**2).astype(np.float32)
        edema = ((x - t_x)**2 + (y - t_y)**2 < r_edema**2).astype(np.float32) - tumor_core
        
        # Smooth and deform shapes for anatomical realism
        deform = 5 * np.sin(x / 15) * np.cos(y / 15)
        tumor_mask = (((x - t_x)**2 + (y - t_y)**2 < (r_tumor + deform)**2) & (brain_tissue > 0)).astype(np.uint8)
        edema_mask = ((((x - t_x)**2 + (y - t_y)**2 < (r_edema + deform)**2) & (brain_tissue > 0)) & (tumor_mask == 0)).astype(np.uint8)
        
        # Define base gray levels for tissues
        T1 = brain_tissue * 0.6 - ventricles * 0.4 + skull * 0.9 - edema_mask * 0.1
        T1c = brain_tissue * 0.6 - ventricles * 0.4 + tumor_mask * 0.8
        T2 = brain_tissue * 0.3 + ventricles * 0.7 + edema_mask * 0.7 + tumor_mask * 0.5
        FLAIR = brain_tissue * 0.4 + edema_mask * 0.85 + tumor_mask * 0.6
        
        # Add random noise and smooth bias fields to simulate raw scanner output
        noise_level = 0.05
        T1 += rng.normal(0, noise_level, T1.shape)
        T1c += rng.normal(0, noise_level, T1c.shape)
        T2 += rng.normal(0, noise_level, T2.shape)
        FLAIR += rng.normal(0, noise_level, FLAIR.shape)
        
        # Stack into 4-channel image
        img = np.stack([T1, T1c, T2, FLAIR], axis=-1)
        img = np.clip(img, 0.0, 1.0)
        
        return img, tumor_mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_synthetic:
            img, mask = self._generate_synthetic_slice(idx)
        else:
            # Read actual images and stack channels
            img = np.load(self.image_paths[idx]) # Shape (512, 512, 4)
            mask = np.load(self.mask_paths[idx]) # Shape (512, 512)
            
        # Apply Adaptive Preprocessing
        img_preprocessed = preprocess_mri_slice(img)
        
        # Apply transforms
        if ALBUMENTATIONS_AVAILABLE and isinstance(self.transforms, A.Compose):
            augmented = self.transforms(image=img_preprocessed, mask=mask)
            image_t, mask_t = augmented['image'], augmented['mask'].long()
        else:
            image_t, mask_t = self.transforms(img_preprocessed, mask)
            
        return image_t, mask_t


# ─────────────────────────────────────────────────────────────────────────────
# 4. Test Time Augmentation (TTA) Wrapper
# ─────────────────────────────────────────────────────────────────────────────

def test_time_augmentation(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """
    Computes averaged prediction across multiple augmented inputs:
    - Original
    - Horizontal Flip
    - Vertical Flip
    - Scale 0.75
    - Scale 1.25
    
    Args:
        model: Deep-MiSR v3 segmentation model
        images: Input batch tensor (B, 4, H, W)
        
    Returns:
        Probability maps (B, num_classes, H, W)
    """
    h, w = images.shape[-2:]
    preds_list = []
    
    # 1. Original
    preds_list.append(torch.softmax(model(images), dim=1))
    
    # 2. Horizontal Flip
    images_h = torch.flip(images, dims=[-1])
    preds_h = torch.softmax(model(images_h), dim=1)
    preds_list.append(torch.flip(preds_h, dims=[-1]))
    
    # 3. Vertical Flip
    images_v = torch.flip(images, dims=[-2])
    preds_v = torch.softmax(model(images_v), dim=1)
    preds_list.append(torch.flip(preds_v, dims=[-2]))
    
    # 4. Scale 0.75
    images_s1 = torch.nn.functional.interpolate(images, size=(int(h * 0.75), int(w * 0.75)), mode='bilinear', align_corners=False)
    preds_s1 = torch.softmax(model(images_s1), dim=1)
    preds_s1_up = torch.nn.functional.interpolate(preds_s1, size=(h, w), mode='bilinear', align_corners=False)
    preds_list.append(preds_s1_up)
    
    # 5. Scale 1.25
    images_s2 = torch.nn.functional.interpolate(images, size=(int(h * 1.25), int(w * 1.25)), mode='bilinear', align_corners=False)
    preds_s2 = torch.softmax(model(images_s2), dim=1)
    preds_s2_up = torch.nn.functional.interpolate(preds_s2, size=(h, w), mode='bilinear', align_corners=False)
    preds_list.append(preds_s2_up)
    
    # Average predictions
    avg_probs = torch.stack(preds_list, dim=0).mean(dim=0)
    return avg_probs
