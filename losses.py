"""
=============================================================================
Deep-MiSR v3 — Hybrid Segmentation Loss Functions
=============================================================================

Implements the SOTA composite loss blend:
Loss = 0.35 * Dice + 0.30 * FocalTversky + 0.15 * Boundary + 0.10 * IoU + 0.10 * Lovasz

Includes:
1. Dice Loss (foreground focused)
2. Focal Tversky Loss (penalizes false negatives for tumor coverage)
3. GPU-Accelerated Boundary Loss (morphological gradient subtraction)
4. IoU Loss (Jaccard optimization)
5. Lovasz-Softmax Loss (continuous Jaccard approximation)
6. Deep Supervision Loss Wrapper (handles list of intermediate resolutions)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dice Loss
# ─────────────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-7) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: (B, C, H, W)
        targets: (B, H, W) long
        """
        num_classes = logits.size(1)
        probs = F.softmax(logits, dim=1)
        
        # One-hot encode targets -> (B, C, H, W)
        targets_oh = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        
        # Flatten spatial dimensions -> (B, C, H*W)
        probs_flat = probs.view(probs.size(0), num_classes, -1)
        targets_oh_flat = targets_oh.view(targets_oh.size(0), num_classes, -1)
        
        # For binary segmentation, compute for foreground class (idx=1) only
        if num_classes == 2:
            probs_flat = probs_flat[:, 1:]
            targets_oh_flat = targets_oh_flat[:, 1:]
            
        intersection = (probs_flat * targets_oh_flat).sum(dim=-1)
        union = probs_flat.sum(dim=-1) + targets_oh_flat.sum(dim=-1)
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Focal Tversky Loss
# ─────────────────────────────────────────────────────────────────────────────

class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.7, beta: float = 0.3, gamma: float = 0.75, smooth: float = 1e-7) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        probs = F.softmax(logits, dim=1)
        
        targets_oh = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        
        probs_flat = probs.view(probs.size(0), num_classes, -1)
        targets_oh_flat = targets_oh.view(targets_oh.size(0), num_classes, -1)
        
        if num_classes == 2:
            probs_flat = probs_flat[:, 1:]
            targets_oh_flat = targets_oh_flat[:, 1:]
            
        TP = (probs_flat * targets_oh_flat).sum(dim=-1)
        FP = ((1.0 - targets_oh_flat) * probs_flat).sum(dim=-1)
        FN = (targets_oh_flat * (1.0 - probs_flat)).sum(dim=-1)
        
        tversky = (TP + self.smooth) / (TP + self.alpha * FN + self.beta * FP + self.smooth)
        focal_tversky = (1.0 - tversky) ** self.gamma
        return focal_tversky.mean()


# ─────────────────────────────────────────────────────────────────────────────
# 3. GPU-Accelerated Boundary Loss
# ─────────────────────────────────────────────────────────────────────────────

class BoundaryLoss(nn.Module):
    """
    Computes loss over target boundaries.
    Extracts the boundary mask using morphological pooling on the GPU:
    Boundary = max_pool2d(mask, k=3) - min_pool2d(mask, k=3)
    """
    def __init__(self, kernel_size: int = 3, smooth: float = 1e-7) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.smooth = smooth

    def _extract_boundary(self, mask: torch.Tensor) -> torch.Tensor:
        """
        mask: (B, 1, H, W) or (B, C, H, W)
        """
        # Max pooling dilates mask
        dilated = F.max_pool2d(mask, kernel_size=self.kernel_size, stride=1, padding=self.kernel_size // 2)
        # Min pooling erodes mask (implemented as negative max pool on negative mask)
        eroded = -F.max_pool2d(-mask, kernel_size=self.kernel_size, stride=1, padding=self.kernel_size // 2)
        
        boundary = dilated - eroded
        return boundary

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        probs = F.softmax(logits, dim=1)
        
        targets_oh = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        
        if num_classes == 2:
            probs = probs[:, 1:2]
            targets_oh = targets_oh[:, 1:2]
            
        # Extract boundaries
        pred_boundary = self._extract_boundary(probs)
        target_boundary = self._extract_boundary(targets_oh)
        
        # Calculate intersection over union of boundary maps
        intersection = (pred_boundary * target_boundary).sum(dim=(2, 3))
        union = pred_boundary.sum(dim=(2, 3)) + target_boundary.sum(dim=(2, 3)) - intersection
        
        boundary_iou = (intersection + self.smooth) / (union + self.smooth)
        return 1.0 - boundary_iou.mean()


# ─────────────────────────────────────────────────────────────────────────────
# 4. IoU Loss
# ─────────────────────────────────────────────────────────────────────────────

class IoULoss(nn.Module):
    def __init__(self, smooth: float = 1e-7) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        probs = F.softmax(logits, dim=1)
        
        targets_oh = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        
        probs_flat = probs.view(probs.size(0), num_classes, -1)
        targets_oh_flat = targets_oh.view(targets_oh.size(0), num_classes, -1)
        
        if num_classes == 2:
            probs_flat = probs_flat[:, 1:]
            targets_oh_flat = targets_oh_flat[:, 1:]
            
        intersection = (probs_flat * targets_oh_flat).sum(dim=-1)
        union = probs_flat.sum(dim=-1) + targets_oh_flat.sum(dim=-1) - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        return 1.0 - iou.mean()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Lovasz-Softmax Loss
# ─────────────────────────────────────────────────────────────────────────────

class LovaszSoftmaxLoss(nn.Module):
    """
    Lovasz-Softmax loss for multi-class/binary semantic segmentation.
    Directly optimizes the Jaccard index.
    """
    def __init__(self) -> None:
        super().__init__()

    def _lovasz_grad(self, gt_sorted: torch.Tensor) -> torch.Tensor:
        """
        Computes gradient of the Lovasz extension.
        """
        p = len(gt_sorted)
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.float().cumsum(0)
        union = gts + (1 - gt_sorted.float()).cumsum(0)
        jaccard = 1. - intersection / union
        if p > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
        return jaccard

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)
        if num_classes == 2:
            # Binary Lovasz Loss (on class 1 only)
            logits = logits[:, 1] - logits[:, 0] # logits difference
            probs = torch.sigmoid(logits)
            
            # Flatten
            probs_flat = probs.reshape(-1)
            targets_flat = targets.reshape(-1)
            
            # Lovasz loss calculation
            errors = torch.abs(targets_flat.float() - probs_flat)
            errors_sorted, perm = torch.sort(errors, descending=True)
            gt_sorted = targets_flat[perm]
            grad = self._lovasz_grad(gt_sorted)
            loss = torch.dot(errors_sorted, grad)
            return loss
        else:
            # Multi-class Lovasz Loss
            probs = F.softmax(logits, dim=1)
            losses = []
            for c in range(num_classes):
                target_c = (targets == c).float()
                prob_c = probs[:, c]
                
                # Flatten
                prob_c_flat = prob_c.reshape(-1)
                target_c_flat = target_c.reshape(-1)
                
                errors = torch.abs(target_c_flat - prob_c_flat)
                errors_sorted, perm = torch.sort(errors, descending=True)
                gt_sorted = target_c_flat[perm]
                grad = self._lovasz_grad(gt_sorted)
                losses.append(torch.dot(errors_sorted, grad))
                
            return torch.stack(losses).mean()


# ─────────────────────────────────────────────────────────────────────────────
# 6. Proposed Hybrid Loss Module
# ─────────────────────────────────────────────────────────────────────────────

class ProposedHybridLoss(nn.Module):
    """
    Combines the five individual losses with configured weights:
    Loss = w_dice * Dice + w_tversky * FocalTversky + w_boundary * Boundary + w_iou * IoU + w_lovasz * Lovasz
    """
    def __init__(
        self,
        w_dice: float = 0.35,
        w_tversky: float = 0.30,
        w_boundary: float = 0.15,
        w_iou: float = 0.10,
        w_lovasz: float = 0.10,
        ft_alpha: float = 0.7,
        ft_beta: float = 0.3,
        ft_gamma: float = 0.75,
    ) -> None:
        super().__init__()
        self.w_dice = w_dice
        self.w_tversky = w_tversky
        self.w_boundary = w_boundary
        self.w_iou = w_iou
        self.w_lovasz = w_lovasz
        
        self.dice_loss = DiceLoss()
        self.tversky_loss = FocalTverskyLoss(alpha=ft_alpha, beta=ft_beta, gamma=ft_gamma)
        self.boundary_loss = BoundaryLoss()
        self.iou_loss = IoULoss()
        self.lovasz_loss = LovaszSoftmaxLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_dice = self.dice_loss(logits, targets)
        l_tversky = self.tversky_loss(logits, targets)
        l_boundary = self.boundary_loss(logits, targets)
        l_iou = self.iou_loss(logits, targets)
        l_lovasz = self.lovasz_loss(logits, targets)
        
        total_loss = (
            self.w_dice * l_dice +
            self.w_tversky * l_tversky +
            self.w_boundary * l_boundary +
            self.w_iou * l_iou +
            self.w_lovasz * l_lovasz
        )
        
        loss_dict = {
            "dice": l_dice.item(),
            "tversky": l_tversky.item(),
            "boundary": l_boundary.item(),
            "iou": l_iou.item(),
            "lovasz": l_lovasz.item(),
            "total": total_loss.item()
        }
        
        return total_loss, loss_dict


# ─────────────────────────────────────────────────────────────────────────────
# 7. Deep Supervision Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class DeepSupervisionLoss(nn.Module):
    """
    Computes hybrid loss at multiple scales of intermediate decoder predictions.
    
    Args:
        base_loss: ProposedHybridLoss instance
        weights: List of coefficients for intermediate scales. e.g. [0.4, 0.3, 0.2, 0.1]
    """
    def __init__(self, base_loss: ProposedHybridLoss, weights: List[float]) -> None:
        super().__init__()
        self.base_loss = base_loss
        # Normalize weights so they sum to 1.0
        sum_w = sum(weights)
        self.weights = [w / sum_w for w in weights]

    def forward(self, outputs: List[torch.Tensor], targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        outputs: List of model outputs, starting from final output down to lower-scale supervision.
                 e.g. outputs[0] is (B, C, 512, 512), outputs[1] is (B, C, 256, 256), etc.
        targets: Target mask (B, H, W)
        """
        if len(outputs) > len(self.weights):
            raise ValueError(
                f"deep supervision got {len(outputs)} outputs but only {len(self.weights)} weights; "
                "config.deep_sup_weights must have one entry per model output"
            )
        total_loss = 0.0
        loss_dict_accum = {}

        # Loop over outputs and scale targets accordingly
        for idx, logits in enumerate(outputs):
            h, w = logits.shape[-2:]
            
            # Downsample target to match intermediate prediction size
            if targets.shape[-2:] != (h, w):
                # Using nearest neighbor interpolation for discrete segmentation class labels
                targets_scaled = F.interpolate(targets.unsqueeze(1).float(), size=(h, w), mode='nearest').squeeze(1).long()
            else:
                targets_scaled = targets
                
            loss_val, l_dict = self.base_loss(logits, targets_scaled)
            weight = self.weights[idx] if idx < len(self.weights) else 0.0
            
            total_loss += weight * loss_val
            
            # Accumulate values for logging
            for k, v in l_dict.items():
                loss_dict_accum[f"{k}_lvl{idx}"] = v
                if k not in loss_dict_accum:
                    loss_dict_accum[k] = 0.0
                loss_dict_accum[k] += weight * v
                
        loss_dict_accum["total"] = total_loss.item()
        return total_loss, loss_dict_accum
