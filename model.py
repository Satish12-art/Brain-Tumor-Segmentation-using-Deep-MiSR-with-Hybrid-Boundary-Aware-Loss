"""
=============================================================================
Deep-MiSR v3 — SOTA Model Architecture (MSA-EffUNet-MC Integrated)
=============================================================================

This module implements the complete Deep-MiSR v3 segmentation architecture 
with enhancements from the MSA-EffUNet-MC proposal:
1. EfficientNetV2 Encoder: Pretrained, adapted for 4 input channels.
2. Hybrid Attention Stack: Coordinate + Channel + Spatial.
3. Cross-Level Feature Interaction (CLFI).
4. Context Aggregation Module (CAM).
5. Adaptive Skip Connections: Gated skip path selection.
6. Multi-Scale Attention (MSA) U-Net Decoder:
   - Cascaded upsampling decoder (P5 -> P4 -> P3 -> P2 -> P1)
   - MultiScaleAttentionBlock (parallel 1x1, 3x3, 5x5 + gating mask)
   - Merges with encoder skip connections.
7. Boundary Refinement Module (BRM).
8. Uncertainty-aware Refinement (URM).
9. Deep Supervision: Auxiliary classifiers at intermediate decoder stages.
"""

import math
from typing import List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# ─────────────────────────────────────────────────────────────────────────────
# 1. Hybrid Attention Stack
# ─────────────────────────────────────────────────────────────────────────────

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class CoordinateAttention(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, reduction: int = 32) -> None:
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, in_channels // reduction)
        self.conv1 = nn.Conv2d(in_channels, mip, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.relu = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mip, out_channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mip, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = self.relu(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        return x * torch.sigmoid(self.conv_h(x_h)) * torch.sigmoid(self.conv_w(x_w.permute(0, 1, 3, 2)))


class HybridAttentionBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.coord = CoordinateAttention(channels, channels)
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.coord(x)
        out = self.channel(out)
        out = out * self.spatial(out)
        return F.relu(x + self.proj(out), inplace=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. CLFI & CAM & Adaptive Skip
# ─────────────────────────────────────────────────────────────────────────────

class CrossLevelInteractionBlock(nn.Module):
    def __init__(self, channels_list: List[int], embed_dim: int) -> None:
        super().__init__()
        self.n = len(channels_list)
        self.projs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, embed_dim, 1, bias=False), nn.BatchNorm2d(embed_dim), nn.ReLU(inplace=True))
            for c in channels_list
        ])
        self.fuse = nn.ModuleList([
            nn.Sequential(nn.Conv2d(embed_dim, embed_dim, 3, padding=1, bias=False), nn.BatchNorm2d(embed_dim), nn.ReLU(inplace=True))
            for _ in range(self.n)
        ])

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        proj = [p(f) for p, f in zip(self.projs, features)]
        out = []
        for i, curr in enumerate(proj):
            h, w = curr.shape[-2:]
            inc = torch.zeros_like(curr)
            if i > 0: inc = inc + F.interpolate(proj[i-1], (h,w), mode='bilinear', align_corners=False)
            if i < self.n-1: inc = inc + F.interpolate(proj[i+1], (h,w), mode='bilinear', align_corners=False)
            if i == 0: inc = inc + F.interpolate(proj[-1], (h,w), mode='bilinear', align_corners=False)
            elif i == self.n-1: inc = inc + F.interpolate(proj[0], (h,w), mode='bilinear', align_corners=False)
            out.append(self.fuse[i](curr + torch.tanh(inc)))
        return out


class ContextAggregationModule(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.pyr = nn.ModuleList([nn.Conv2d(in_channels, embed_dim, 3, padding=d, dilation=d, bias=False) for d in [1, 2, 4]])
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim*3 + in_channels*2, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim), nn.ReLU(inplace=True)
        )

    def forward(self, p5: torch.Tensor) -> torch.Tensor:
        h, w = p5.shape[-2:]
        gap = self.gap(p5).expand(-1, -1, h, w)
        gmp = self.gmp(p5).expand(-1, -1, h, w)
        pyrs = [c(p5) for c in self.pyr]
        return self.fuse(torch.cat(pyrs + [gap, gmp], dim=1))


class AdaptiveSkipConnection(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(embed_dim, embed_dim, 3, padding=1), nn.BatchNorm2d(embed_dim), nn.Sigmoid())
        self.attn = CoordinateAttention(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x * self.gate(x))


# ─────────────────────────────────────────────────────────────────────────────
# 3. MSA-EffUNet-MC Decoder Block (From PDF Proposal)
# ─────────────────────────────────────────────────────────────────────────────

class MultiScaleAttentionBlock(nn.Module):
    """
    Parallel 1x1, 3x3, 5x5 convs -> Concat -> 1x1 gating mask (sigmoid) -> Element-wise multiply -> Residual merge.
    """
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        # Combine upsampled feature + skip connection feature
        self.fuse_in = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Multi-scale feature extraction
        self.conv1 = nn.Conv2d(out_channels, out_channels, 1, padding=0, bias=False)
        self.conv3 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(out_channels, out_channels, 5, padding=2, bias=False)
        
        # Gating attention
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid()
        )
        
        # Fusion projection
        self.proj = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Upsample if necessary
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            
        merged = self.fuse_in(torch.cat([x, skip], dim=1))
        
        c1 = self.conv1(merged)
        c3 = self.conv3(merged)
        c5 = self.conv5(merged)
        
        multi_scale = torch.cat([c1, c3, c5], dim=1)
        attn = self.gate(multi_scale)
        refined = self.proj(multi_scale) * attn
        
        return F.relu(refined + merged, inplace=True)


# ─────────────────────────────────────────────────────────────────────────────
# 4. BRM & URM
# ─────────────────────────────────────────────────────────────────────────────

class BoundaryRefinementModule(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.edge_conv = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim // 2), nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 2, 1, 1), nn.Sigmoid()
        )
        self.refine = nn.Sequential(nn.Conv2d(embed_dim, embed_dim, 3, padding=1, bias=False), nn.BatchNorm2d(embed_dim), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        edge_map = self.edge_conv(x)
        return self.refine(x * (1.0 + edge_map)), edge_map


class UncertaintyRefinementModule(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.refiner = nn.Sequential(
            nn.Conv2d(num_classes + 1, 16, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, num_classes, 1)
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-7), dim=1, keepdim=True)
        return logits + self.refiner(torch.cat([logits, entropy], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# 5. Complete Model
# ─────────────────────────────────────────────────────────────────────────────

class DeepMiSR_v3(nn.Module):
    """
    Deep-MiSR v3 (MSA-EffUNet-MC Edition): Multi-Class, Multi-Scale Attention U-Net.
    """
    def __init__(
        self,
        num_classes: int = 4,
        backbone_name: str = "tf_efficientnetv2_s.in21k_ft_in1k",
        pretrained: bool = True,
        embed_dim: int = 256,
        use_deep_supervision: bool = True,
        in_chans: int = 4,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.use_deep_supervision = use_deep_supervision
        self.use_attention = use_attention

        # A. Encoder
        self.encoder = timm.create_model(
            backbone_name, pretrained=pretrained,
            features_only=True, out_indices=(0, 1, 2, 3, 4), in_chans=in_chans
        )
        # Channel counts do not depend on spatial size, so a small dummy input is enough.
        with torch.no_grad():
            self.encoder_channels = [f.shape[1] for f in self.encoder(torch.zeros(1, in_chans, 64, 64))]

        # B. Hybrid Attention Stack
        self.attn_stack = nn.ModuleList([HybridAttentionBlock(ch) for ch in self.encoder_channels])

        # C. CLFI & CAM
        self.clfi = CrossLevelInteractionBlock(self.encoder_channels, embed_dim)
        self.cam = ContextAggregationModule(embed_dim, embed_dim)

        # D. Adaptive Skip Gates
        self.skip_gates = nn.ModuleList([AdaptiveSkipConnection(embed_dim) for _ in range(5)])

        # E. MSA U-Net Decoder (P5 -> P4 -> P3 -> P2 -> P1)
        self.decoder_blocks = nn.ModuleList([
            MultiScaleAttentionBlock(embed_dim, embed_dim, embed_dim) for _ in range(4) # Decode levels 4 to 1
        ])
        
        self.brm = BoundaryRefinementModule(embed_dim)
        self.urm = UncertaintyRefinementModule(num_classes)

        # Deep Supervision Classifiers (attached to decoders)
        self.classifiers = nn.ModuleList([nn.Conv2d(embed_dim, num_classes, 1) for _ in range(5)])

        self._init_decoder_weights()

    def _init_decoder_weights(self) -> None:
        enc_params = set(self.encoder.parameters())
        for m in self.modules():
            if hasattr(m, 'weight') and m.weight is not None and m.weight not in enc_params:
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None: nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def encoder_params(self) -> List[nn.Parameter]: return list(self.encoder.parameters())
    def decoder_params(self) -> List[nn.Parameter]:
        enc_params = set(self.encoder.parameters())
        return [p for p in self.parameters() if p not in enc_params]

    def freeze_backbone(self) -> None:
        for p in self.encoder.parameters(): p.requires_grad = False
    def unfreeze_backbone(self) -> None:
        for p in self.encoder.parameters(): p.requires_grad = True

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[torch.Tensor]]:
        input_size = x.shape[-2:]
        
        # 1. Encoder
        enc_feats = self.encoder(x)
        
        # 2. Hybrid Attention
        if self.use_attention:
            attn_feats = [self.attn_stack[i](f) for i, f in enumerate(enc_feats)]
        else:  # ablation: bypass the hybrid attention stack
            attn_feats = enc_feats
        
        # 3. CLFI & CAM
        clfi_feats = self.clfi(attn_feats)
        clfi_feats[-1] = clfi_feats[-1] + self.cam(clfi_feats[-1])
        
        # 4. Skip Gates
        skips = [self.skip_gates[i](f) for i, f in enumerate(clfi_feats)]
        
        # 5. U-Net Decoding with MSA Blocks
        d = skips[-1] # P5
        dec_feats = [d]
        
        for i in range(4):
            # Decode: P4(i=0), P3(i=1), P2(i=2), P1(i=3)
            skip = skips[3 - i]
            d = self.decoder_blocks[i](d, skip)
            dec_feats.append(d)
            
        # dec_feats contains [D5, D4, D3, D2, D1]. D1 is highest resolution.
        
        # 6. BRM Refinement on top level (D1)
        refined, pred_edges = self.brm(dec_feats[-1])
        
        # 7. Predictions & Deep Supervision
        logits_lvl0 = self.classifiers[0](refined)
        logits_lvl0 = F.interpolate(logits_lvl0, size=input_size, mode='bilinear', align_corners=False)
        logits_lvl0 = self.urm(logits_lvl0)
        
        pred_edges_up = F.interpolate(pred_edges, size=input_size, mode='bilinear', align_corners=False)
        
        ds_outputs = [logits_lvl0]
        if self.use_deep_supervision and self.training:
            # Classify intermediate scales (D2, D3, D4, D5)
            for i, feat in enumerate(dec_feats[:-1]):
                lvl_logits = self.classifiers[i+1](feat)
                lvl_logits = F.interpolate(lvl_logits, size=input_size, mode='bilinear', align_corners=False)
                ds_outputs.append(lvl_logits)
                
        return logits_lvl0, pred_edges_up, ds_outputs

def build_model(cfg) -> DeepMiSR_v3:
    architecture = DeepMiSR_v3
    if cfg.variant == "v4":
        from model_v4 import DeepMiSR_v4
        architecture = DeepMiSR_v4
    elif cfg.variant != "v3":
        raise ValueError(cfg.variant)
    return architecture(
        num_classes=cfg.num_classes,
        backbone_name=cfg.backbone_name,
        pretrained=cfg.pretrained,
        embed_dim=cfg.embed_dim,
        use_deep_supervision=cfg.use_deep_supervision,
        in_chans=cfg.in_channels,
        use_attention=cfg.use_attention,
    )
