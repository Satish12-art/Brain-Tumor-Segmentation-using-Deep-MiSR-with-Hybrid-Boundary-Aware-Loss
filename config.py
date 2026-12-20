"""
=============================================================================
Deep-MiSR v3 — Training Configuration
=============================================================================

Research Objectives & SOTA Design Parameters:
- Input size: 512x512 with 4 MRI channels (T1, T1c, T2, FLAIR)
- Backbone: Pretrained EfficientNetV2-S (P1, P2, P3, P4, P5 feature extraction)
- Hybrid Loss Optimization: Dice (0.35) + Focal Tversky (0.30) + Boundary (0.15) + IoU (0.10) + Lovasz (0.10)
- Deep Supervision & Boundary Refinement enabled
- Post-processing: Morphological refinement, hole filling, largest connected component

Author: Deep-MiSR v3 Research
=============================================================================
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, List

@dataclass
class TrainingConfig:
    variant: str = "v3"
    w_ce: float = 0.0
    # -- Data & Modalities --
    data_root: str               = "data"
    image_size: Tuple[int, int]  = (512, 512)   # Native SOTA resolution
    in_channels: int             = 4             # 4 MRI modalities: T1, T1c, T2, FLAIR
    num_classes: int             = 2             # Default: 2 (Background, Tumor) but supports multi-class (e.g., WT, TC, ET)
    val_split: float             = 0.20          # 80/20 train/val split
    num_workers: int             = 4
    pin_memory: bool             = True

    # -- Model Architecture Details --
    backbone_name: str           = "tf_efficientnetv2_s.in21k_ft_in1k"
    pretrained: bool             = True
    embed_dim: int               = 256           # Unified projection channel dimension
    use_deep_supervision: bool   = True
    use_attention: bool          = True          # Ablation switch for the Hybrid Attention Stack
    # One weight per model output: [final, D4, D3, D2, D1]. The model returns 5 outputs.
    # The trailing 0.0 keeps the previous effective training (the 5th output was previously dropped).
    deep_sup_weights: List[float] = field(default_factory=lambda: [0.4, 0.3, 0.2, 0.1, 0.0])
    freeze_epochs: int           = 5             # Warm-up with frozen backbone to avoid gradient shattering

    # -- SOTA Training Controls --
    epochs: int                  = 250           # SOTA target epochs: 250-350
    batch_size: int              = 8             # Batch size 8-16
    seed: int                    = 42
    gradient_clip: float         = 1.0           # SOTA gradient clipping
    mixed_precision: bool        = True          # Mixed precision training
    use_ema: bool                = True          # Exponential Moving Average for weight stabilization
    ema_decay: float             = 0.999
    label_smoothing: float       = 0.05          # Regularization for label uncertainty

    # -- Optimizer - AdamW --
    lr: float                    = 3e-4
    backbone_lr_mult: float      = 0.1           # Discriminative LR for backbone
    weight_decay: float          = 1e-4
    betas: Tuple[float, float]   = (0.9, 0.999)

    # -- Loss Weights (Hybrid SOTA Blend) --
    w_dice: float                = 0.35          # Dice Loss Weight
    w_tversky: float             = 0.30          # Focal Tversky Loss Weight
    w_boundary: float            = 0.15          # Boundary/Edge Loss Weight
    w_iou: float                 = 0.10          # IoU/Jaccard Loss Weight
    w_lovasz: float              = 0.10          # Lovasz-Softmax Loss Weight

    # -- Focal Tversky Hyperparameters --
    ft_alpha: float              = 0.7           # Penalizes false negatives (missed tumors)
    ft_beta: float               = 0.3           # Penalizes false positives
    ft_gamma: float              = 0.75          # Focal exponent for hard examples

    # -- Early Stopping & Checkpoint Paths --
    patience: int                = 30
    min_delta: float             = 1e-4
    checkpoint_dir: str          = "checkpoints"
    log_dir: str                 = "runs"
    csv_log_file: str            = "training_log.csv"

    def __post_init__(self) -> None:
        """Create directory paths if they do not exist."""
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)

    def display(self) -> None:
        """Pretty-print all configuration values."""
        print("=" * 80)
        print("  DEEP-MISR V3 - MODEL CONFIGURATION SYSTEM")
        print("=" * 80)
        for k, v in self.__dict__.items():
            print(f"    {k:<28}: {v}")
        print("=" * 80)
