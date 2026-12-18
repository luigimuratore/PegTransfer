"""Unified goal-relative TCC representation and reward for seen and unseen post pairs."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TCC_44D_DESCRIPTION = (
    '44D task-centric features: arm0/arm1 jaws, finger forces, tool-to-peg relative pose, '
    'peg-minus-target offset, peg orientation/velocities/bottom height; zero world XY, zero progress flags; '
    'privileged simulator peg pose/velocity and contact forces'
)
TCC_35D_DESCRIPTION = (
    '35D scale/direction-invariant features: arm0/arm1 jaws, finger force norms, clipped tool-to-peg rel_p & rel_q, '
    'peg-to-target dz and bounded exponential proximities (exp(-d_pt/0.25), exp(-d_xy/0.15), exp(-d_xy/0.03), '
    'exp(-d_t0p/0.15), exp(-d_t1p/0.15)), peg velocities & bottom height; zero world XY, zero progress flags'
)
TCC_13D_DESCRIPTION = (
    '13D object- and contact-grounded features (zero arm jaws or tool orientations): peg bottom height, '
    'peg-to-target dz & exponential proximities (exp(-d_pt/0.25), exp(-d_xy/0.15), exp(-d_xy/0.03)), '
    'arm0/arm1 min & max tanh(force/0.25), tool-to-peg exponential proximities (exp(-d_t0p/0.15), exp(-d_t0p/0.03), '
    'exp(-d_t1p/0.15), exp(-d_t1p/0.03)); zero world XY, zero progress flags'
)
TCC_12D_DESCRIPTION = (
    '12D exact-meter object- and contact-grounded features (zero arm1 tip proximity, zero arm jaws/orientations): '
    'peg bottom height (m), peg-to-target dz/d_pt/d_xy (m) & exp(-d_pt/0.06), exp(-d_xy/0.02), '
    'arm0/arm1 min & max tanh(force/0.25), arm0-to-peg exp(-d_t0p/0.05), exp(-d_t0p/0.015); '
    'zero world XY, zero source, zero progress flags'
)


def extract_task_centric_44d(obs_110):
    """Extract 44D task-centric features from full 110D simulator observations."""
    x = np.asarray(obs_110, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None]
    if x.ndim != 2 or x.shape[1] != 110:
        raise ValueError(f'expected (N, 110) observation, got {x.shape}')
    peg_rel_target = x[:, 82:85] - x[:, 96:99]
    out = np.concatenate((
        x[:, 19:34],   # arm0 jaws(2), forces(6), rel_p(3), rel_q(4) -> 15
        x[:, 60:75],   # arm1 jaws(2), forces(6), rel_p(3), rel_q(4) -> 15
        peg_rel_target,  # peg - target -> 3
        x[:, 85:96],   # peg_q(4), linvel(3), angvel(3), bottom(1) -> 11
    ), axis=-1).astype(np.float32)
    assert out.shape[1] == 44
    return out[0] if single else out


def extract_invariant_tcc_35d(obs_110):
    """Extract 35D direction- and scale-invariant features eliminating false unloaded peaks."""
    x = np.asarray(obs_110, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None]
    if x.ndim != 2 or x.shape[1] != 110:
        raise ValueError(f'expected (N, 110) observation, got {x.shape}')
    peg = x[:, 82:85]
    tgt = x[:, 96:99]
    tip0 = x[:, 0:3]
    tip1 = x[:, 41:44]
    peg_tgt = peg - tgt
    d_pt = np.linalg.norm(peg_tgt, axis=-1, keepdims=True)
    d_pt_xy = np.linalg.norm(peg_tgt[:, :2], axis=-1, keepdims=True)
    dz_pt = np.clip(peg_tgt[:, 2:3], -1.0, 1.0)
    d_t0p = np.linalg.norm(tip0 - peg, axis=-1, keepdims=True)
    d_t1p = np.linalg.norm(tip1 - peg, axis=-1, keepdims=True)
    f0 = np.linalg.norm(x[:, 21:27].reshape(-1, 2, 3), axis=-1)
    f1 = np.linalg.norm(x[:, 62:68].reshape(-1, 2, 3), axis=-1)
    out = np.concatenate((
        x[:, 19:21], f0, np.clip(x[:, 27:30], -2.0, 2.0), x[:, 30:34],   # 11
        x[:, 60:62], f1, np.clip(x[:, 68:71], -2.0, 2.0), x[:, 71:75],   # 11
        dz_pt,
        np.exp(-d_pt / 0.25),
        np.exp(-d_pt_xy / 0.15),
        np.exp(-d_pt_xy / 0.03),
        np.exp(-d_t0p / 0.15),
        np.exp(-d_t1p / 0.15),                                           # 6
        x[:, 89:96],                                                     # 7
    ), axis=-1).astype(np.float32)
    assert out.shape[1] == 35
    return out[0] if single else out


def extract_object_13d(obs_110):
    """Extract 13D purely object- and contact-grounded features immune to empty-arm motion/jaw closing."""
    x = np.asarray(obs_110, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None]
    if x.ndim != 2 or x.shape[1] != 110:
        raise ValueError(f'expected (N, 110) observation, got {x.shape}')
    peg = x[:, 82:85]
    tgt = x[:, 96:99]
    tip0 = x[:, 0:3]
    tip1 = x[:, 41:44]
    peg_tgt = peg - tgt
    d_pt = np.linalg.norm(peg_tgt, axis=-1, keepdims=True)
    d_pt_xy = np.linalg.norm(peg_tgt[:, :2], axis=-1, keepdims=True)
    dz_pt = np.clip(peg_tgt[:, 2:3], -1.0, 1.0)
    d_t0p = np.linalg.norm(tip0 - peg, axis=-1, keepdims=True)
    d_t1p = np.linalg.norm(tip1 - peg, axis=-1, keepdims=True)
    f0 = np.linalg.norm(x[:, 21:27].reshape(-1, 2, 3), axis=-1)
    f1 = np.linalg.norm(x[:, 62:68].reshape(-1, 2, 3), axis=-1)
    f0_min = np.tanh(f0.min(axis=-1, keepdims=True) / 0.25)
    f0_max = np.tanh(f0.max(axis=-1, keepdims=True) / 0.25)
    f1_min = np.tanh(f1.min(axis=-1, keepdims=True) / 0.25)
    f1_max = np.tanh(f1.max(axis=-1, keepdims=True) / 0.25)
    bot = x[:, 95:96]
    out = np.concatenate((
        bot, dz_pt, np.exp(-d_pt / 0.25), np.exp(-d_pt_xy / 0.15), np.exp(-d_pt_xy / 0.03),
        f0_min, f0_max, np.exp(-d_t0p / 0.15), np.exp(-d_t0p / 0.03),
        f1_min, f1_max, np.exp(-d_t1p / 0.15), np.exp(-d_t1p / 0.03),
    ), axis=-1).astype(np.float32)
    assert out.shape[1] == 13
    return out[0] if single else out


def extract_object_12d(obs_110):
    """Extract 12D exact-meter object/contact-grounded features eliminating arm1/jaw shortcuts."""
    x = np.asarray(obs_110, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None]
    if x.ndim != 2 or x.shape[1] != 110:
        raise ValueError(f'expected (N, 110) observation, got {x.shape}')
    peg = x[:, 82:85] * 0.1
    tgt = x[:, 96:99] * 0.1
    tip0 = x[:, 0:3] * 0.1
    bot = x[:, 95:96] * 0.05
    peg_tgt = peg - tgt
    d_pt = np.clip(np.linalg.norm(peg_tgt, axis=-1, keepdims=True), 0.0, 0.20)
    d_pt_xy = np.clip(np.linalg.norm(peg_tgt[:, :2], axis=-1, keepdims=True), 0.0, 0.20)
    dz_pt = np.clip(peg_tgt[:, 2:3], -0.15, 0.15)
    d_t0p = np.linalg.norm(tip0 - peg, axis=-1, keepdims=True)
    f0 = np.linalg.norm(x[:, 21:27].reshape(-1, 2, 3), axis=-1)
    f1 = np.linalg.norm(x[:, 62:68].reshape(-1, 2, 3), axis=-1)
    out = np.concatenate((
        bot, dz_pt, d_pt, d_pt_xy, np.exp(-d_pt / 0.06), np.exp(-d_pt_xy / 0.02),
        np.tanh(f0.min(axis=-1, keepdims=True) / 0.25),
        np.tanh(f0.max(axis=-1, keepdims=True) / 0.25),
        np.exp(-d_t0p / 0.05), np.exp(-d_t0p / 0.015),
        np.tanh(f1.min(axis=-1, keepdims=True) / 0.25),
        np.tanh(f1.max(axis=-1, keepdims=True) / 0.25),
    ), axis=-1).astype(np.float32)
    assert out.shape[1] == 12
    return out[0] if single else out


def _extract_tcc_features(obs_110, feature_mode='legacy_44d'):
    if feature_mode == 'legacy_44d':
        return extract_task_centric_44d(obs_110)
    if feature_mode == 'invariant_35d':
        return extract_invariant_tcc_35d(obs_110)
    if feature_mode == 'object_13d':
        return extract_object_13d(obs_110)
    if feature_mode == 'object_12d':
        return extract_object_12d(obs_110)
    raise ValueError(f'unknown TCC feature_mode: {feature_mode}')


class UnifiedTCCEncoder(nn.Module):
    def __init__(self, in_dim=44, hidden=128, out_dim=32, layers=1):
        super().__init__()
        blocks = [nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        for _ in range(max(0, int(layers) - 1)):
            blocks.extend((nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU()))
        blocks.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def fit_unified_tcc(selected_episodes, seed, updates=1000, samples_per_ep=64, temperature=0.1,
                    support_scale_floor=0.5, feature_mode='legacy_44d', lr=3e-4):
    """Train a single unified TCC encoder across all selected successful demonstrations."""
    if len(selected_episodes) < 2:
        raise ValueError('unified TCC requires at least 2 distinct demonstrations for cycle consistency and LODO support')
    if temperature <= 0 or support_scale_floor <= 0:
        raise ValueError('temperature and support_scale_floor must be positive')

    seqs = []
    for ep in selected_episodes:
        obs_seq = ep.get('full_sequence')
        if obs_seq is None:
            obs_seq = np.concatenate((ep['observation'], ep['next_observation'][-1:]), axis=0)
        feats = _extract_tcc_features(obs_seq, feature_mode=feature_mode)
        idx = np.linspace(0, len(feats) - 1, samples_per_ep).round().astype(int)
        seqs.append(feats[idx])

    stats = np.concatenate(seqs, axis=0)
    mean = stats.mean(axis=0).astype(np.float32)
    std_floor = 0.02 if feature_mode == 'object_12d' else 0.05
    std = np.maximum(stats.std(axis=0), std_floor).astype(np.float32)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    in_dim = int(seqs[0].shape[1])
    layers = 2 if feature_mode in ('invariant_35d', 'object_13d', 'object_12d') else 1
    encoder = UnifiedTCCEncoder(in_dim=in_dim, hidden=128, out_dim=32, layers=layers)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=float(lr))
    tensors = [torch.tensor(np.clip((s - mean) / std, -10.0, 10.0), dtype=torch.float32) for s in seqs]

    losses = []
    for _ in range(updates):
        i, j = rng.choice(len(tensors), size=2, replace=False)
        x = encoder(tensors[i])
        y = encoder(tensors[j])
        matched = F.softmax((x @ y.T) / temperature, dim=1) @ y
        cycle = F.softmax((matched @ x.T) / temperature, dim=1)
        loss = -torch.log(cycle.diag().clamp_min(1e-8)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    encoder.eval()
    with torch.no_grad():
        latents = [encoder(t) for t in tensors]
        library = torch.cat(latents, dim=0)
        times = torch.linspace(0.0, 1.0, samples_per_ep).repeat(len(latents))
        held = []
        for i in range(len(latents)):
            other = torch.cat([latents[j] for j in range(len(latents)) if j != i], dim=0)
            held.append(1.0 - (latents[i] @ other.T).max(dim=1).values)
        support_threshold = float(np.quantile(torch.cat(held).numpy(), 0.95))

    desc_map = {
        'object_12d': TCC_12D_DESCRIPTION,
        'object_13d': TCC_13D_DESCRIPTION,
        'invariant_35d': TCC_35D_DESCRIPTION,
        'legacy_44d': TCC_44D_DESCRIPTION,
    }
    info = dict(
        feature_mode=feature_mode,
        feature_count=in_dim,
        description=desc_map.get(feature_mode, TCC_44D_DESCRIPTION),
        demo_count=len(selected_episodes),
        samples_per_ep=samples_per_ep,
        updates=updates,
        temperature=float(temperature),
        support_scale_floor=float(support_scale_floor),
        support_threshold=support_threshold,
        tcc_loss_first=float(np.mean(losses[:min(50, len(losses))])),
        tcc_loss_last=float(np.mean(losses[-min(50, len(losses)):])),
        limitations=[
            'privileged simulator peg pose/velocity and finger forces',
            'not a reproduction of GORDON object graph or real-robot visual encoder',
            'reward is a progress proxy, not a safety guarantee',
        ],
    )
    return encoder, mean, std, library, times, support_threshold, info


def compute_feature_support(selected_episodes, mean, std, samples_per_ep=96, feature_mode='object_13d'):
    """Compute standardized demo feature library and LODO 95th-percentile RMS threshold."""
    if len(selected_episodes) < 2:
        raise ValueError('feature support requires at least 2 distinct demonstrations for LODO calibration')
    norm_seqs = []
    for ep in selected_episodes:
        obs_seq = ep.get('full_sequence')
        if obs_seq is None:
            obs_seq = np.concatenate((ep['observation'], ep['next_observation'][-1:]), axis=0)
        feats = _extract_tcc_features(obs_seq, feature_mode=feature_mode)
        idx = np.linspace(0, len(feats) - 1, samples_per_ep).round().astype(int)
        norm_seqs.append(np.clip((feats[idx] - mean) / std, -10.0, 10.0).astype(np.float32))
    lodo = []
    for i in range(len(norm_seqs)):
        other = np.concatenate([norm_seqs[j] for j in range(len(norm_seqs)) if j != i], axis=0)
        dist = np.sqrt(((norm_seqs[i][:, None, :] - other[None, :, :]) ** 2).mean(axis=-1)).min(axis=1)
        lodo.append(dist)
    feat_threshold = float(np.quantile(np.concatenate(lodo, axis=0), 0.95))
    feat_library = torch.tensor(np.concatenate(norm_seqs, axis=0), dtype=torch.float32)
    return feat_library, feat_threshold


class UnifiedTCCReward:
    """Compute goal-invariant TCC progress reward + optional terminal outcome bonuses."""

    def __init__(self, encoder, mean, std, library, times, support_threshold,
                 mode='unified_tcc_dense', gamma=0.995, temperature=0.1,
                 support_scale_floor=0.5, dense_weight=0.05, shaping_weight=5.0,
                 success_bonus=20.0, failure_penalty=10.0, feature_mode='legacy_44d',
                 feat_library=None, feat_support_threshold=None, feat_support_scale=0.25,
                 device='cpu'):
        if mode not in ('unified_tcc_dense', 'unified_tcc_pure', 'sparse_outcome_matched', 'none_bc_only'):
            raise ValueError(f'unsupported reward mode: {mode}')
        self.mode = mode
        self.feature_mode = feature_mode
        self.gamma = float(gamma)
        self.temperature = float(temperature)
        self.support_scale = float(max(support_threshold, support_scale_floor))
        self.support_threshold = float(support_threshold)
        self.dense_weight = float(dense_weight)
        self.shaping_weight = float(shaping_weight)
        self.success_bonus = float(success_bonus)
        self.failure_penalty = float(failure_penalty)
        self.device = device
        self.encoder = encoder.to(device).eval() if encoder is not None else None
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device) if mean is not None else None
        self.std = torch.as_tensor(std, dtype=torch.float32, device=device) if std is not None else None
        self.library = library.to(device) if library is not None else None
        self.times = times.to(device) if times is not None else None
        self.feat_library = feat_library.to(device) if feat_library is not None else None
        self.feat_support_threshold = None if feat_support_threshold is None else float(feat_support_threshold)
        self.feat_support_scale = float(feat_support_scale)

    def score_progress(self, obs_110):
        """Return (raw_progress, gated_progress, nearest_demo_dist, support_confidence)."""
        if self.encoder is None:
            n = len(obs_110)
            z = np.zeros(n, dtype=np.float32)
            return z, z, z, np.ones(n, dtype=np.float32)
        feats = _extract_tcc_features(obs_110, feature_mode=self.feature_mode)
        with torch.no_grad():
            t = torch.as_tensor(feats, dtype=torch.float32, device=self.device)
            t = ((t - self.mean) / self.std).clamp(-10.0, 10.0)
            z = self.encoder(t)
            sim = z @ self.library.T
            weights = F.softmax(sim / self.temperature, dim=1)
            raw_prog = (weights @ self.times).cpu().numpy().astype(np.float32)
            dist = (1.0 - sim.max(dim=1).values).cpu().numpy().astype(np.float32)
            fdist = None
            if self.feat_library is not None and self.feat_support_threshold is not None:
                fdist = torch.sqrt(
                    ((t[:, None, :] - self.feat_library[None, :, :]) ** 2).mean(dim=-1)
                ).min(dim=1).values.cpu().numpy().astype(np.float32)
        excess = np.maximum(dist - self.support_threshold, 0.0)
        conf = np.exp(-excess / self.support_scale).astype(np.float32)
        if fdist is not None:
            fconf = np.exp(-np.maximum(fdist - self.feat_support_threshold, 0.0) / self.feat_support_scale).astype(np.float32)
            conf = (conf * fconf).astype(np.float32)
        return raw_prog, (raw_prog * conf).astype(np.float32), dist, conf

    def __call__(self, previous, next_observation, infos):
        n = len(next_observation)
        if self.mode == 'none_bc_only':
            return np.zeros(n, dtype=np.float32)
        success = np.asarray([bool(i.get('metrics', {}).get('success', False)) for i in infos], dtype=np.float32)
        failure = np.asarray([bool(i.get('metrics', {}).get('failure', False)) for i in infos], dtype=np.float32)
        if self.mode == 'sparse_outcome_matched':
            return (self.success_bonus * success - self.failure_penalty * failure).astype(np.float32)

        _, phi_prev, _, _ = self.score_progress(previous)
        _, phi_next_raw, _, _ = self.score_progress(next_observation)
        terminal = (success > 0.5) | (failure > 0.5)
        # Zero potential only on true physical terminations; timeouts bootstrap.
        phi_next = np.where(terminal, 0.0, phi_next_raw)
        shaping = self.shaping_weight * (self.gamma * phi_next - phi_prev)
        dense = self.dense_weight * phi_next_raw
        reward = dense + shaping
        if self.mode == 'unified_tcc_dense':
            reward = reward + self.success_bonus * success - self.failure_penalty * failure
        return reward.astype(np.float32)
