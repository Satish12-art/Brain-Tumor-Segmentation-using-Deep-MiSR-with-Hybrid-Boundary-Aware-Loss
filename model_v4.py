"""DeepMiSR v4 architecture and objective from DeepMiSR_v4_Full_Pipeline.ipynb."""

import torch
import timm
from torch import nn
from torch.nn import functional as F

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

class MultiScaleAttentionDecoderBlock(nn.Module):
    """
    Stage 1 upgrade (memory-optimised for T4 GPU):
      ConvTranspose2d upsample (learned) + multi-scale (1x1/3x3/5x5) +
      channel gate + skip concat + single-conv refine + residual.

    Spatial attention removed vs full design to fit T4 (15 GB).
    embed_dim=192 instead of 256 reduces activations by 25%.
    """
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

class DeepMiSR_v4(nn.Module):
    def __init__(self, num_classes=4, backbone_name="tf_efficientnetv2_s.in21k_ft_in1k",
                 pretrained=True, embed_dim=256, in_chans=1, use_deep_supervision=True, use_attention=True):
        super().__init__()
        self.nc = num_classes; self.dim = embed_dim; self.ds = use_deep_supervision

        self.encoder = timm.create_model(backbone_name, pretrained=pretrained,
                                          features_only=True, out_indices=(0,1,2,3,4), in_chans=in_chans)
        with torch.no_grad():
            dummy = torch.zeros(1, in_chans, 256, 256)
            enc_chs = [f.shape[1] for f in self.encoder(dummy)]
        print(f"   Encoder channels: {enc_chs}")

        self.attn  = nn.ModuleList([HybridAttentionBlock(c) if use_attention else nn.Identity() for c in enc_chs])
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
    def encoder_params(self): return list(self.encoder.parameters())
    def decoder_params(self):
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

class WeightedBoundaryHybridLoss(nn.Module):
    """
    Stage 2: four complementary loss terms, glioma up-weighted 1.4x.
    - CrossEntropy: handles class imbalance via static weights
    - Focal Tversky (alpha>beta): penalises false negatives harder
    - Soft Dice: smooth gradient for overall overlap
    - Sobel boundary: up to 5x penalty at tumor edges
    """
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
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite v4 objective")
        return total, {"ce": ce.item(), "tversky": tversky.item(),
                       "dice": dice.item(), "boundary": boundary.item()}
