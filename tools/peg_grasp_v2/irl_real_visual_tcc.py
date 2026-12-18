#!/usr/bin/env python3
"""Visual XIRL/TCC encoder and reward trained from real dVRK surgeon RGB trajectories."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Fixed board-centered frontal crop for Isaac 1280x720 frames matching real dVRK FOV.
ISAAC_BOARD_CROP = (0.18, 0.88, 0.12, 0.82)  # (y0_frac, y1_frac, x0_frac, x1_frac)


def crop_isaac_frame(rgb_frame, crop=ISAAC_BOARD_CROP):
    """Crop an Isaac frontal RGB frame to the peg-board region matching real dVRK framing."""
    y0, y1, x0, x1 = crop
    h, w = rgb_frame.shape[:2]
    return rgb_frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def preprocess_rgb_batch(frames_uint8, size=224, grayscale=False):
    """Resize uint8 RGB frames (N,H,W,3) to (N,3,size,size) ImageNet-normalized float32 tensor."""
    arr = np.asarray(frames_uint8)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f'expected (N,H,W,3) RGB frames, got {arr.shape}')
    out = np.empty((len(arr), size, size, 3), dtype=np.float32)
    for i, img in enumerate(arr):
        if img.shape[0] != size or img.shape[1] != size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        if grayscale:
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = np.stack((g, g, g), axis=-1)
        out[i] = img.astype(np.float32) / 255.0
    out = (out - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(out.transpose(0, 3, 1, 2).copy())


def augment_rgb_sequence(frames_uint8, rng):
    """Apply episode-consistent photometric/domain jitter (color/contrast/grayscale) to a frame sequence."""
    seq = np.asarray(frames_uint8, dtype=np.float32) / 255.0
    # Random grayscale with prob 0.4 to reduce reliance on blue-vs-white pegs
    if rng.random() < 0.4:
        g = 0.299 * seq[..., 0] + 0.587 * seq[..., 1] + 0.114 * seq[..., 2]
        seq = np.stack((g, g, g), axis=-1)
    else:
        # Channel-wise color gain + saturation shift
        gains = rng.uniform(0.75, 1.25, size=(1, 1, 1, 3)).astype(np.float32)
        seq = seq * gains
        sat = float(rng.uniform(0.3, 1.3))
        gray = (0.299 * seq[..., 0:1] + 0.587 * seq[..., 1:2] + 0.114 * seq[..., 2:3])
        seq = gray + sat * (seq - gray)
    # Brightness & contrast shift
    contrast = float(rng.uniform(0.7, 1.35))
    brightness = float(rng.uniform(-0.15, 0.20))
    mean = seq.mean(axis=(1, 2), keepdims=True)
    seq = (seq - mean) * contrast + mean + brightness
    seq = np.clip(seq * 255.0, 0.0, 255.0).astype(np.uint8)
    return seq


class FrozenVisualBackbone(nn.Module):
    """Frozen pretrained visual feature extractor supporting DINOv2-small and ResNet18."""

    def __init__(self, backbone_name='dinov2_small_spatial2x2', device='cuda:0'):
        super().__init__()
        self.backbone_name = backbone_name
        self.device = torch.device(device)
        if backbone_name.startswith('dinov2_small'):
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained('facebook/dinov2-small').to(self.device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.feat_dim = 384 if backbone_name == 'dinov2_small_cls' else 384 * 5
        elif backbone_name in ('resnet18', 'resnet18_spatial2x2'):
            import torchvision.models as M
            base = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1)
            if backbone_name == 'resnet18':
                self.model = nn.Sequential(*list(base.children())[:-1]).to(self.device).eval()
                self.feat_dim = 512
            else:
                # Keep 7x7 conv feature map and pool into 2x2 spatial quadrants (preserves left->right transfer!)
                self.model = nn.Sequential(*list(base.children())[:-2]).to(self.device).eval()
                self.feat_dim = 512 * 5  # global avg (512) + 2x2 quadrants (2048)
            for p in self.model.parameters():
                p.requires_grad_(False)
        else:
            raise ValueError(f'unsupported backbone_name: {backbone_name}')

    @torch.no_grad()
    def extract(self, frames_uint8, batch_size=32, grayscale=False):
        """Return L2-normalized visual features (N, feat_dim) as float32 numpy array."""
        x_all = preprocess_rgb_batch(frames_uint8, size=224, grayscale=grayscale)
        feats = []
        for start in range(0, len(x_all), batch_size):
            xb = x_all[start:start + batch_size].to(self.device, non_blocking=True)
            if self.backbone_name.startswith('dinov2_small'):
                out = self.model(pixel_values=xb).last_hidden_state  # (B, 1+256, 384)
                cls_tok = F.normalize(out[:, 0, :], dim=-1)
                if self.backbone_name == 'dinov2_small_cls':
                    fb = cls_tok
                else:
                    patches = out[:, 1:, :]  # (B, 256, 384) -> 16x16 grid
                    b, n_tok, c = patches.shape
                    g = int(round(n_tok ** 0.5))
                    grid = patches.transpose(1, 2).reshape(b, c, g, g)
                    pooled = F.adaptive_avg_pool2d(grid, (2, 2)).reshape(b, c * 4)
                    pooled = F.normalize(pooled, dim=-1)
                    fb = torch.cat((cls_tok, pooled), dim=-1)
            elif self.backbone_name == 'resnet18_spatial2x2':
                fmap = self.model(xb)  # (B, 512, 7, 7)
                g_avg = F.normalize(F.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1), dim=-1)
                q_avg = F.normalize(F.adaptive_avg_pool2d(fmap, (2, 2)).flatten(1), dim=-1)
                fb = torch.cat((g_avg, q_avg), dim=-1)
            else:
                fb = self.model(xb).flatten(1)
                fb = F.normalize(fb, dim=-1)
            feats.append(fb.cpu().numpy().astype(np.float32))
        return np.concatenate(feats, axis=0)


def apply_repr_mode(seq_feats, repr_mode='delta_init', init_feat=None):
    """Transform a sequence of backbone features (T, D) according to repr_mode."""
    seq = np.asarray(seq_feats, dtype=np.float32)
    single = seq.ndim == 1
    if single:
        seq = seq[None]
    f0 = seq[0:1] if init_feat is None else np.asarray(init_feat, dtype=np.float32).reshape(1, -1)
    if repr_mode == 'raw':
        out = seq
    elif repr_mode == 'delta_init':
        out = seq - f0
    elif repr_mode == 'delta_and_raw':
        out = np.concatenate((seq - f0, seq), axis=-1)
    else:
        raise ValueError(f'unknown repr_mode: {repr_mode}')
    return out[0] if single else out


class VisualTCCEncoder(nn.Module):
    """MLP projection head trained with Temporal Cycle-Consistency (TCC) loss."""

    def __init__(self, in_dim, hidden=256, out_dim=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def fit_visual_tcc(
    feature_sequences,
    seed=98901,
    repr_mode='delta_init',
    updates=1200,
    samples_per_ep=64,
    temperature=0.1,
    support_scale_floor=0.5,
    lr=5e-4,
    weight_decay=1e-4,
    dropout=0.1,
    device='cuda:0',
):
    """Train a VisualTCCEncoder across a list of real demonstration feature sequences [(T_i, D), ...]."""
    if len(feature_sequences) < 2:
        raise ValueError('Visual TCC requires at least 2 distinct demonstrations')
    transformed = []
    for raw_seq in feature_sequences:
        seq = apply_repr_mode(raw_seq, repr_mode=repr_mode)
        idx = np.linspace(0, len(seq) - 1, samples_per_ep).round().astype(int)
        transformed.append(seq[idx])

    stats = np.concatenate(transformed, axis=0)
    mean = stats.mean(axis=0).astype(np.float32)
    std = np.maximum(stats.std(axis=0), 0.02).astype(np.float32)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    in_dim = int(transformed[0].shape[1])
    dev = torch.device(device)
    encoder = VisualTCCEncoder(in_dim=in_dim, hidden=256, out_dim=32, dropout=dropout).to(dev)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    tensors = [
        torch.tensor(np.clip((s - mean) / std, -10.0, 10.0), dtype=torch.float32, device=dev)
        for s in transformed
    ]

    losses = []
    encoder.train()
    for _ in range(int(updates)):
        i, j = rng.choice(len(tensors), size=2, replace=False)
        x = encoder(tensors[i])
        y = encoder(tensors[j])
        matched = F.softmax((x @ y.T) / temperature, dim=1) @ y
        cycle = F.softmax((matched @ x.T) / temperature, dim=1)
        loss = -torch.log(cycle.diag().clamp_min(1e-8)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    encoder.eval()
    with torch.no_grad():
        latents = [encoder(t) for t in tensors]
        library = torch.cat(latents, dim=0)
        times = torch.linspace(0.0, 1.0, samples_per_ep, device=dev).repeat(len(latents))
        held = []
        for i in range(len(latents)):
            other = torch.cat([latents[j] for j in range(len(latents)) if j != i], dim=0)
            held.append(1.0 - (latents[i] @ other.T).max(dim=1).values)
        support_threshold = float(np.quantile(torch.cat(held).cpu().numpy(), 0.95))

    info = dict(
        repr_mode=repr_mode,
        in_dim=in_dim,
        demo_count=len(feature_sequences),
        samples_per_ep=int(samples_per_ep),
        updates=int(updates),
        temperature=float(temperature),
        support_scale_floor=float(support_scale_floor),
        support_threshold=support_threshold,
        tcc_loss_first=float(np.mean(losses[:min(50, len(losses))])),
        tcc_loss_last=float(np.mean(losses[-min(50, len(losses)):])),
    )
    return encoder, mean, std, library, times, support_threshold, info


class VisualTCCProgressScorer:
    """Score visual progress phi(s) in [0, 1] from backbone features using a frozen VisualTCCEncoder."""

    def __init__(self, encoder, mean, std, library, times, support_threshold,
                 repr_mode='delta_init', temperature=0.1, support_scale_floor=0.5, device='cuda:0'):
        self.device = torch.device(device)
        self.encoder = encoder.to(self.device).eval()
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=self.device)
        self.library = library.to(self.device)
        self.times = times.to(self.device)
        self.repr_mode = repr_mode
        self.temperature = float(temperature)
        self.support_threshold = float(support_threshold)
        self.support_scale = float(max(support_threshold, support_scale_floor))

    @torch.no_grad()
    def score_features(self, raw_feats, init_feat=None):
        """Return (raw_progress, gated_progress, nearest_cos_dist, support_conf) for (N, D) backbone features."""
        rep = apply_repr_mode(raw_feats, repr_mode=self.repr_mode, init_feat=init_feat)
        if rep.ndim == 1:
            rep = rep[None]
        t = torch.as_tensor(np.ascontiguousarray(rep), dtype=torch.float32, device=self.device)
        t = ((t - self.mean) / self.std).clamp(-10.0, 10.0)
        z = self.encoder(t)
        sim = z @ self.library.T
        weights = F.softmax(sim / self.temperature, dim=1)
        raw_prog = (weights @ self.times).cpu().numpy().astype(np.float32)
        dist = (1.0 - sim.max(dim=1).values).cpu().numpy().astype(np.float32)
        excess = np.maximum(dist - self.support_threshold, 0.0)
        conf = np.exp(-excess / self.support_scale).astype(np.float32)
        return raw_prog, (raw_prog * conf).astype(np.float32), dist, conf


def save_visual_tcc_bundle(path, backbone_name, grayscale, repr_mode, encoder, mean, std,
                           library, times, support_threshold, temperature, support_scale_floor, info, metadata):
    """Save frozen visual TCC head and metadata (backbone weights loaded by name)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'backbone_name': backbone_name,
        'grayscale': bool(grayscale),
        'repr_mode': repr_mode,
        'in_dim': int(len(mean)),
        'encoder_state_dict': {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
        'mean': np.asarray(mean, dtype=np.float32),
        'std': np.asarray(std, dtype=np.float32),
        'library': library.detach().cpu().clone(),
        'times': times.detach().cpu().clone(),
        'support_threshold': float(support_threshold),
        'temperature': float(temperature),
        'support_scale_floor': float(support_scale_floor),
        'info': dict(info),
        'metadata': dict(metadata),
    }
    torch.save(payload, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_visual_tcc_bundle(path, device='cuda:0'):
    """Load saved VisualTCCProgressScorer and config."""
    obj = torch.load(Path(path), map_location='cpu', weights_only=False)
    encoder = VisualTCCEncoder(in_dim=int(obj['in_dim']), hidden=256, out_dim=32, dropout=0.0)
    encoder.load_state_dict(obj['encoder_state_dict'], strict=True)
    scorer = VisualTCCProgressScorer(
        encoder=encoder,
        mean=obj['mean'],
        std=obj['std'],
        library=obj['library'],
        times=obj['times'],
        support_threshold=float(obj['support_threshold']),
        repr_mode=obj['repr_mode'],
        temperature=float(obj['temperature']),
        support_scale_floor=float(obj['support_scale_floor']),
        device=device,
    )
    return scorer, obj
