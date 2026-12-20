"""
=============================================================================
Deep-MiSR v3 — SOTA Trainer Module
=============================================================================

Implements SOTA training mechanics:
1. Discriminative Learning Rates (10x smaller for backbone parameters)
2. Automatic Mixed Precision (AMP) support for efficient GPU usage
3. Exponential Moving Average (EMA) for validation and model checkpointing
4. Comprehensive Metric Tracking (Dice, IoU, Precision, Recall)
5. Robust Early Stopping & Checkpointing
6. Debug Monitors for NaN, gradient health, and collapse detection
"""

import copy
import csv
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

# Check if AMP is available
AMP_AVAILABLE = False
try:
    from torch.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    try:
        from torch.cuda.amp import autocast, GradScaler
        AMP_AVAILABLE = True
    except ImportError:
        AMP_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

from config import TrainingConfig
from losses import DeepSupervisionLoss, ProposedHybridLoss

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Performance Metrics
# ─────────────────────────────────────────────────────────────────────────────

def calculate_metrics(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-7) -> Dict[str, float]:
    """
    Computes Dice, IoU, Recall, and Precision over batch for foreground class (idx=1).
    """
    with torch.no_grad():
        num_classes = logits.size(1)
        probs = torch.softmax(logits, dim=1)
        
        if num_classes == 2:
            preds = (probs[:, 1] > 0.5).float()
            tgt = (targets == 1).float()
        else:
            # For multi-class, compute macro average on all foreground classes
            preds = probs.argmax(dim=1)
            # Flatten classes
            dice_list, iou_list, rec_list, prec_list = [], [], [], []
            for c in range(1, num_classes):
                preds_c = (preds == c).float()
                tgt_c = (targets == c).float()
                
                TP = (preds_c * tgt_c).sum()
                FP = ((1.0 - tgt_c) * preds_c).sum()
                FN = (tgt_c * (1.0 - preds_c)).sum()
                
                dice_list.append(((2.0 * TP + smooth) / (2.0 * TP + FP + FN + smooth)).item())
                iou_list.append(((TP + smooth) / (TP + FP + FN + smooth)).item())
                rec_list.append(((TP + smooth) / (TP + FN + smooth)).item())
                prec_list.append(((TP + smooth) / (TP + FP + smooth)).item())
                
            return {
                "dice": sum(dice_list) / len(dice_list),
                "iou": sum(iou_list) / len(iou_list),
                "recall": sum(rec_list) / len(rec_list),
                "precision": sum(prec_list) / len(prec_list)
            }

        TP = (preds * tgt).sum(dim=(1, 2))
        FP = ((1.0 - tgt) * preds).sum(dim=(1, 2))
        FN = (tgt * (1.0 - preds)).sum(dim=(1, 2))

        dice = (2.0 * TP + smooth) / (2.0 * TP + FP + FN + smooth)
        iou = (TP + smooth) / (TP + FP + FN + smooth)
        recall = (TP + smooth) / (TP + FN + smooth)
        precision = (TP + smooth) / (TP + FP + smooth)

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "recall": recall.mean().item(),
        "precision": precision.mean().item()
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Gradient & Training Health Monitor
# ─────────────────────────────────────────────────────────────────────────────

class TrainingMonitor:
    def __init__(self, grad_max: float = 100.0, grad_min: float = 1e-7) -> None:
        self.grad_max = grad_max
        self.grad_min = grad_min

    def check_loss(self, loss: torch.Tensor, epoch: int, step: int) -> bool:
        if torch.isnan(loss):
            print(f"[Warning] NaN Loss detected at Epoch {epoch}, step {step}.")
            return False
        if torch.isinf(loss):
            print(f"[Warning] Inf Loss detected at Epoch {epoch}, step {step}.")
            return False
        return True

    def check_gradients(self, model: nn.Module) -> None:
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2).item()
                total_norm += param_norm ** 2
        total_norm = total_norm ** 0.5
        
        if total_norm > self.grad_max:
            print(f"[Warning] Gradient norm too high: {total_norm:.4f} (Explosion Risk)")
        elif total_norm < self.grad_min:
            print(f"[Warning] Gradient norm too low: {total_norm:.2e} (Vanishing Risk)")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Manual EMA Model Handler
# ─────────────────────────────────────────────────────────────────────────────

class EMAModel:
    """
    Stabilizes model validation and checkpointing by keeping a running average of parameters.
    """
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.model = model
        self.decay = decay
        self.shadow = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                # shadow = decay * shadow + (1 - decay) * param
                self.shadow[name] = self.decay * self.shadow[name].to(param.device) + (1.0 - self.decay) * param.data

    def apply_to(self, target_model: nn.Module) -> None:
        """Copies EMA parameters and the live model's BatchNorm buffers into target_model."""
        for name, param in target_model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])
        # Buffers (BatchNorm running stats) are not averaged, so take them from the live model
        src_buffers = dict(self.model.named_buffers())
        for name, buf in target_model.named_buffers():
            if name in src_buffers:
                buf.data.copy_(src_buffers[name])


# ─────────────────────────────────────────────────────────────────────────────
# 4. SOTA Trainer Implementation
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(self, model: nn.Module, cfg: TrainingConfig) -> None:
        self.model = model
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        
        # Mixed Precision
        self.use_amp = cfg.mixed_precision and self.device.type == "cuda" and AMP_AVAILABLE
        self.scaler = GradScaler() if self.use_amp else None
        
        # Loss Initialization
        base_hybrid_loss = ProposedHybridLoss(
            w_dice=cfg.w_dice,
            w_tversky=cfg.w_tversky,
            w_boundary=cfg.w_boundary,
            w_iou=cfg.w_iou,
            w_lovasz=cfg.w_lovasz,
            ft_alpha=cfg.ft_alpha,
            ft_beta=cfg.ft_beta,
            ft_gamma=cfg.ft_gamma
        )
        if cfg.variant == "v4":
            from model_v4 import WeightedBoundaryHybridLoss
            base_hybrid_loss = WeightedBoundaryHybridLoss(
                self.device, ce_weights=(0.1, 1.2, 2.0, 1.0), tversky_weights=(1., 1.6, 1.1),
                alpha=cfg.ft_alpha, beta=cfg.ft_beta, w_ce=cfg.w_ce,
                w_tversky=cfg.w_tversky, w_dice=cfg.w_dice, w_boundary=cfg.w_boundary)
        self.loss_fn = DeepSupervisionLoss(base_hybrid_loss, cfg.deep_sup_weights).to(self.device)
        
        # Discriminative Optimizer Setup
        # Encoder gets 0.1x of standard learning rate, Decoder gets full learning rate
        enc_params = self.model.encoder_params()
        dec_params = self.model.decoder_params()
        
        self.optimizer = AdamW([
            {"params": enc_params, "lr": cfg.lr * cfg.backbone_lr_mult},
            {"params": dec_params, "lr": cfg.lr}
        ], weight_decay=cfg.weight_decay, betas=cfg.betas)
        
        # EMA initialization
        if cfg.use_ema:
            self.ema = EMAModel(self.model, decay=cfg.ema_decay)
        else:
            self.ema = None
            
        # Logging & Early Stopping
        self.monitor = TrainingMonitor()
        self.best_dice = -1.0
        self.early_stop_counter = 0
        
        # Create CSV log file
        self.csv_path = Path(cfg.log_dir) / cfg.csv_log_file
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_dice", "val_iou", "val_precision", "val_recall"])

    def _checkpoint_state(self) -> Dict[str, torch.Tensor]:
        """State dict to checkpoint. Validation scores come from EMA weights, so save those too."""
        if self.ema is None:
            return self.model.state_dict()
        tmp = copy.deepcopy(self.model)
        self.ema.apply_to(tmp)
        return tmp.state_dict()

    def _extract_target_boundary(self, targets: torch.Tensor) -> torch.Tensor:
        """Boundary of the union of all tumour classes -> (B, 1, H, W), matching the single edge map."""
        targets_oh = F.one_hot(targets, self.cfg.num_classes).permute(0, 3, 1, 2).float()
        fg = targets_oh[:, 1:].sum(dim=1, keepdim=True).clamp(max=1.0)
        dilated = F.max_pool2d(fg, kernel_size=3, stride=1, padding=1)
        eroded = -F.max_pool2d(-fg, kernel_size=3, stride=1, padding=1)
        return dilated - eroded

    def _edge_loss(self, pred_edges: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """BCE on edge maps. Runs in float32 with autocast off, since BCE is unsafe under fp16 autocast."""
        tgt_edge = self._extract_target_boundary(targets)
        with torch.autocast(device_type=self.device.type, enabled=False):
            return F.binary_cross_entropy(pred_edges.float().clamp(1e-6, 1 - 1e-6), tgt_edge.float())

    def train_epoch(self, dataloader: DataLoader, scheduler: OneCycleLR) -> float:
        self.model.train()
        total_loss = 0.0
        
        loop = tqdm(dataloader, desc="Training") if TQDM_AVAILABLE else dataloader
        
        for step, (images, targets) in enumerate(loop):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward with AMP
            if self.use_amp:
                with autocast(device_type="cuda"):
                    logits_lvl0, pred_edges, ds_outputs = self.model(images)
                    
                    # Compute hybrid deep supervision loss
                    main_loss, loss_dict = self.loss_fn(ds_outputs, targets)
                    
                    # Compute auxiliary boundary/edge prediction BCE loss
                    if pred_edges is not None:
                        main_loss = main_loss + self.cfg.w_boundary * self._edge_loss(pred_edges, targets)
                        
                self.scaler.scale(main_loss).backward()
                
                # Unscale for gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.gradient_clip)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits_lvl0, pred_edges, ds_outputs = self.model(images)
                main_loss, loss_dict = self.loss_fn(ds_outputs, targets)
                
                if pred_edges is not None:
                    main_loss = main_loss + self.cfg.w_boundary * self._edge_loss(pred_edges, targets)
                    
                main_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.gradient_clip)
                self.optimizer.step()
                
            scheduler.step()
            
            # Update EMA weights
            if self.ema is not None:
                self.ema.update()
                
            total_loss += main_loss.item()
            
            if TQDM_AVAILABLE:
                loop.set_postfix(loss=main_loss.item())
                
        return total_loss / len(dataloader)

    def validate(self, dataloader: DataLoader) -> Tuple[float, Dict[str, float]]:
        # Validate on a copy carrying EMA weights, so the live training weights are never overwritten
        val_model = copy.deepcopy(self.model)
        if self.ema is not None:
            self.ema.apply_to(val_model)
            
        val_model.eval()
        total_loss = 0.0
        
        confusion = torch.zeros((self.cfg.num_classes, self.cfg.num_classes),
                                device=self.device, dtype=torch.long)
        with torch.no_grad():
            loop = tqdm(dataloader, desc="Validation") if TQDM_AVAILABLE else dataloader
            for images, targets in loop:
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                logits_lvl0, pred_edges, ds_outputs = val_model(images)
                
                # Standard loss (validation monitors level 0 final prediction)
                main_loss, _ = self.loss_fn([logits_lvl0], targets)
                total_loss += main_loss.item()
                
                n = self.cfg.num_classes
                indices = targets.long() * n + logits_lvl0.argmax(1)
                confusion += torch.bincount(indices.flatten(), minlength=n*n).reshape(n, n)

        # Aggregate before scoring so absent classes cannot inflate a batch score.
        tp = confusion.diag()[1:].double()
        actual, predicted = confusion.sum(1)[1:], confusion.sum(0)[1:]
        active = (actual + predicted) > 0
        if not active.any():
            raise ValueError("Validation has no foreground")
        def macro(numerator, denominator):
            return (numerator[active] / denominator[active].clamp_min(1)).mean().item()
        return total_loss / len(dataloader), {
            "dice": macro(2 * tp, actual + predicted),
            "iou": macro(tp, actual + predicted - tp),
            "precision": macro(tp, predicted), "recall": macro(tp, actual),
        }

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * self.cfg.epochs
        
        scheduler = OneCycleLR(
            self.optimizer,
            max_lr=[self.cfg.lr * self.cfg.backbone_lr_mult, self.cfg.lr],
            total_steps=total_steps,
            pct_start=0.10,
            anneal_strategy="cos"
        )
        
        print(f"\n[Trainer] Starting training pipeline for {self.cfg.epochs} epochs...")
        
        for epoch in range(1, self.cfg.epochs + 1):
            # Dynamic Backbone Freeze/Unfreeze
            if epoch <= self.cfg.freeze_epochs:
                self.model.freeze_backbone()
            else:
                self.model.unfreeze_backbone()
                
            start_time = time.time()
            train_loss = self.train_epoch(train_loader, scheduler)
            val_loss, val_metrics = self.validate(val_loader)
            elapsed = time.time() - start_time
            
            # Print epoch logs
            print(
                f"Epoch {epoch:03d}/{self.cfg.epochs:03d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Dice: {val_metrics['dice']:.4f} | "
                f"IoU: {val_metrics['iou']:.4f} | "
                f"Recall: {val_metrics['recall']:.4f} | "
                f"Precision: {val_metrics['precision']:.4f} | "
                f"Time: {elapsed:.1f}s"
            )
            
            # Write to CSV
            with open(self.csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch, train_loss, val_loss, 
                    val_metrics['dice'], val_metrics['iou'], 
                    val_metrics['precision'], val_metrics['recall']
                ])
                
            # Save checkpoints & early stopping
            if val_metrics["dice"] > self.best_dice:
                self.best_dice = val_metrics["dice"]
                self.early_stop_counter = 0
                # Save best checkpoint
                best_path = Path(self.cfg.checkpoint_dir) / "best_model.pth"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self._checkpoint_state(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "best_dice": self.best_dice
                }, best_path)
                print(f"  --> Saved new best checkpoint: Dice = {self.best_dice:.4f}")
            else:
                self.early_stop_counter += 1
                
            # Early Stopping check
            if self.early_stop_counter >= self.cfg.patience:
                print(f"[Trainer] Early stopping triggered. Training stopped at epoch {epoch}.")
                break
                
        # Save final checkpoint
        last_path = Path(self.cfg.checkpoint_dir) / "last_model.pth"
        torch.save({
            "epoch": self.cfg.epochs,
            "model_state_dict": self.model.state_dict(),
            "best_dice": self.best_dice
        }, last_path)
        print("[Trainer] Training complete. Saved final checkpoint.")
