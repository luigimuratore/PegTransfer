#!/usr/bin/env python3
"""Offline audit of board-ROI aligned, t0-luminance-normalized Real-dVRK HD224 Visual TCC with empty-arm negative control."""
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.stats import spearmanr
import torch

from irl_real_visual_tcc import (
    FrozenVisualBackbone,
    VisualTCCProgressScorer,
    apply_repr_mode,
    augment_rgb_sequence,
    fit_visual_tcc,
)

CROP_NOV_BOARD = (0.22, 0.96, 0.04, 0.96)
CROP_OCT_BOARD = (0.10, 0.92, 0.02, 0.98)
CROP_NOV_TIGHT = (0.30, 0.96, 0.04, 0.96)
CROP_OCT_TIGHT = (0.18, 0.92, 0.02, 0.98)

CROP_ISAAC_37 = (0.37, 0.77, 0.13, 0.75)
CROP_ISAAC_41 = (0.41, 0.77, 0.13, 0.75)


def safe_spearman(x, y):
    if np.std(x) < 1e-6 or np.std(y) < 1e-6:
        return 0.0
    r = float(spearmanr(x, y).statistic)
    return 0.0 if not np.isfinite(r) else r


def crop_and_t0_normalize_sequence(frames_uint8, crop_box, match_res=None, t0_norm=True):
    """Causally crop and t0-luminance-normalize a sequence of uint8 RGB frames."""
    y0, y1, x0, x1 = crop_box
    out = []
    ref_mean = None
    ref_std = None
    for fr in frames_uint8:
        h, w = fr.shape[:2]
        c = fr[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        if match_res is not None:
            c = cv2.resize(c, (int(match_res), int(match_res)), interpolation=cv2.INTER_AREA)
        if t0_norm:
            f = c.astype(np.float32) / 255.0
            if ref_mean is None:
                ref_mean = float(f.mean())
                ref_std = float(max(f.std(), 0.05))
            f = (f - ref_mean) / ref_std * 0.22 + 0.50
            c = np.clip(f * 255.0, 0.0, 255.0).astype(np.uint8)
        out.append(c)
    return np.stack(out, axis=0)


def sample_video_segment(path, num_frames=40, start_frame=0, end_frame=None):
    cap = cv2.VideoCapture(str(path))
    frames = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx >= start_frame and (end_frame is None or idx < end_frame):
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        idx += 1
        if end_frame is not None and idx >= end_frame:
            break
    cap.release()
    if len(frames) < 2:
        raise RuntimeError(f'failed decoding {path}')
    pick = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    return np.stack([frames[i] for i in pick], axis=0)


def fit_pca_ensemble(train_seqs_uint8, backbone, pca_dim=16, aug_copies=6, seeds=(98901, 98902, 98903, 98904, 98905),
                     updates=1200, device='cuda:0'):
    """Fit a 5-seed Visual TCC ensemble on delta_init + aug + PCA."""
    members = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        feat_seqs = []
        for seq in train_seqs_uint8:
            feat_seqs.append(backbone.extract(seq, batch_size=32, grayscale=False))
            for _ in range(aug_copies):
                aug = augment_rgb_sequence(seq, rng)
                feat_seqs.append(backbone.extract(aug, batch_size=32, grayscale=False))
        deltas = [apply_repr_mode(f, repr_mode='delta_init') for f in feat_seqs]
        all_d = np.concatenate(deltas, axis=0)
        mu_pca = all_d.mean(axis=0).astype(np.float32)
        xc = all_d - mu_pca
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        W_pca = vt[:pca_dim].T.astype(np.float32)  # (D, pca_dim)
        z_seqs = [(d - mu_pca) @ W_pca for d in deltas]
        enc, mean, std, lib, times, sth, info = fit_visual_tcc(
            z_seqs, seed=seed, repr_mode='raw', updates=updates,
            samples_per_ep=64, temperature=0.1, support_scale_floor=0.5, device=device,
        )
        sc = VisualTCCProgressScorer(
            enc, mean, std, lib, times, sth, repr_mode='raw', temperature=0.1, support_scale_floor=0.5, device=device,
        )
        members.append(dict(
            seed=int(seed),
            scorer=sc,
            encoder_state_dict={k: v.detach().cpu().clone() for k, v in enc.state_dict().items()},
            mean=mean, std=std,
            library=lib.detach().cpu().clone(),
            times=times.detach().cpu().clone(),
            support_threshold=float(sth),
            mu_pca=mu_pca,
            W_pca=W_pca,
        ))
    return members


def score_sequence_ensemble(feats, members):
    deltas = apply_repr_mode(feats, repr_mode='delta_init')
    raws, gateds = [], []
    for m in members:
        z = ((deltas - m['mu_pca']) @ m['W_pca']).astype(np.float32)
        rp, gp, _, _ = m['scorer'].score_features(z)
        raws.append(rp)
        gateds.append(gp)
    return np.mean(raws, axis=0), np.mean(gateds, axis=0)


def main():
    out_dir = Path('logs/grasp_v2/irl_real_boardroi_audit_20261217_01')
    out_dir.mkdir(parents=True, exist_ok=True)
    hd_dir = Path('logs/dvrk_real_hd224_20261217_01')

    # Load all 21 real HD224 episodes once
    real_raw = {}
    for p in sorted(hd_dir.glob('*.npz')):
        real_raw[p.stem] = np.load(p)['images']

    # Load Isaac benchmark videos (5 success covering all 3 pairs + 3 negative controls incl. empty-arm hack)
    cp14_3ep = 'logs/grasp_v2/videos/checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027_three_episodes_2.mp4'
    isaac_raw = {
        'succ_L5R2_indep_rl': ('success', sample_video_segment('logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.mp4', 40)),
        'succ_L5R2_realvis96': ('success', sample_video_segment('logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01.mp4', 40)),
        'succ_L5R2_3ep': ('success', sample_video_segment(cp14_3ep, 40, 0, 1597)),
        'succ_L6R1_3ep': ('success', sample_video_segment(cp14_3ep, 40, 1597, 3238)),
        'succ_L4R3_3ep': ('success', sample_video_segment(cp14_3ep, 40, 3238, 5336)),
        'neg_empty_arm_hack': ('neg', sample_video_segment('logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01.mp4', 40)),
        'neg_pickup_only': ('neg', sample_video_segment('logs/grasp_v2/videos/wall_bc3_front_verified_2026-10-05.mp4', 40)),
        'neg_fail_handover': ('neg', sample_video_segment('logs/grasp_v2/videos/full_wall_trial2_2026-10-05.mp4', 40)),
    }

    real_clean_test = ['fisso_5_8_episodio_15', 'fisso_5_8_episodio_16', 'fisso_5_8_episodio_17', 'fisso_5_8_episodio_19']
    real_varied_test = ['nuovo_blocco_episodio_02', 'nuovo_blocco_episodio_04', 'nuovo_blocco_episodio_05']

    train_pools = {
        'fixed8': [
            'nuovo_blocco_episodio_01', 'fisso_5_8_episodio_02', 'fisso_5_8_episodio_05',
            'fisso_5_8_episodio_09', 'fisso_5_8_episodio_10', 'fisso_5_8_episodio_12',
            'fisso_5_8_episodio_13', 'fisso_5_8_episodio_14',
        ],
        'multipair14': [
            'esperto_20261029_150714', 'esperto_20261029_150901', 'esperto_20261029_151024',
            'esperto_20261029_151152', 'esperto_20261029_151336',
            'nuovo_blocco_episodio_03', 'nuovo_blocco_episodio_01',
            'fisso_5_8_episodio_02', 'fisso_5_8_episodio_05', 'fisso_5_8_episodio_09',
            'fisso_5_8_episodio_10', 'fisso_5_8_episodio_12', 'fisso_5_8_episodio_13',
            'fisso_5_8_episodio_14',
        ],
        'balanced10': [
            'esperto_20261029_150714', 'esperto_20261029_150901', 'esperto_20261029_151024',
            'esperto_20261029_151152', 'esperto_20261029_151336',
            'nuovo_blocco_episodio_03', 'fisso_5_8_episodio_02', 'fisso_5_8_episodio_09',
            'fisso_5_8_episodio_13', 'fisso_5_8_episodio_14',
        ],
    }

    configs = [
        # (name, pool, backbone, real_crops, isaac_crop, match_res, pca_dim, t0_norm)
        ('r18_fixed8_c37_hd224_t0n', 'fixed8', 'resnet18', (CROP_NOV_BOARD, CROP_OCT_BOARD), CROP_ISAAC_37, None, 16, True),
        ('r18_mp14_c37_hd224_t0n', 'multipair14', 'resnet18', (CROP_NOV_BOARD, CROP_OCT_BOARD), CROP_ISAAC_37, None, 16, True),
        ('r18_bal10_c37_hd224_t0n', 'balanced10', 'resnet18', (CROP_NOV_BOARD, CROP_OCT_BOARD), CROP_ISAAC_37, None, 16, True),
        ('r18_mp14_c41_hd224_t0n', 'multipair14', 'resnet18', (CROP_NOV_TIGHT, CROP_OCT_TIGHT), CROP_ISAAC_41, None, 16, True),
        ('r18_mp14_c41_r96_t0n', 'multipair14', 'resnet18', (CROP_NOV_TIGHT, CROP_OCT_TIGHT), CROP_ISAAC_41, 96, 16, True),
        ('r18_fixed8_c41_r96_t0n', 'fixed8', 'resnet18', (CROP_NOV_TIGHT, CROP_OCT_TIGHT), CROP_ISAAC_41, 96, 16, True),
        ('r18sp2_mp14_c41_hd224_p16', 'multipair14', 'resnet18_spatial2x2', (CROP_NOV_TIGHT, CROP_OCT_TIGHT), CROP_ISAAC_41, None, 16, True),
        ('r18sp2_mp14_c41_r96_p16', 'multipair14', 'resnet18_spatial2x2', (CROP_NOV_TIGHT, CROP_OCT_TIGHT), CROP_ISAAC_41, 96, 16, True),
        ('r18sp2_bal10_c37_r96_p16', 'balanced10', 'resnet18_spatial2x2', (CROP_NOV_BOARD, CROP_OCT_BOARD), CROP_ISAAC_37, 96, 16, True),
        ('dino2sp2_mp14_c41_hd224_p16', 'multipair14', 'dinov2_small_spatial2x2', (CROP_NOV_TIGHT, CROP_OCT_TIGHT), CROP_ISAAC_41, None, 16, True),
        ('dino2sp2_mp14_c37_hd224_p16', 'multipair14', 'dinov2_small_spatial2x2', (CROP_NOV_BOARD, CROP_OCT_BOARD), CROP_ISAAC_37, None, 16, True),
        ('dino2sp2_bal10_c41_hd224_p16', 'balanced10', 'dinov2_small_spatial2x2', (CROP_NOV_TIGHT, CROP_OCT_TIGHT), CROP_ISAAC_41, None, 16, True),
    ]

    backbones = {}
    results = {}
    t_start = time.monotonic()

    for cname, pool_name, bname, (rc_nov, rc_oct), icrop, mres, pdim, t0n in configs:
        if bname not in backbones:
            backbones[bname] = FrozenVisualBackbone(bname, device='cuda:0')
        bb = backbones[bname]

        def prep_real(ep_name):
            box = rc_oct if ep_name.startswith('esperto_20261029') else rc_nov
            return crop_and_t0_normalize_sequence(real_raw[ep_name], box, match_res=mres, t0_norm=t0n)

        train_eps = train_pools[pool_name]
        train_seqs = [prep_real(e) for e in train_eps]
        members = fit_pca_ensemble(train_seqs, bb, pca_dim=pdim, aug_copies=6, device='cuda:0')

        # Evaluate Real->Real clean & varied
        rc_rhos = []
        for e in real_clean_test:
            f = bb.extract(prep_real(e), batch_size=32)
            _, gp = score_sequence_ensemble(f, members)
            rc_rhos.append(safe_spearman(np.linspace(0, 1, len(gp)), gp))
        rv_rhos = []
        for e in real_varied_test:
            f = bb.extract(prep_real(e), batch_size=32)
            _, gp = score_sequence_ensemble(f, members)
            rv_rhos.append(safe_spearman(np.linspace(0, 1, len(gp)), gp))

        # Evaluate Real->Isaac (5 succ + 3 neg incl. empty-arm hack)
        isaac_metrics = {}
        succ_rhos, succ_ends, neg_ends, neg_maxs = [], [], [], []
        for vname, (label, raw_seq) in isaac_raw.items():
            seq = crop_and_t0_normalize_sequence(raw_seq, icrop, match_res=mres, t0_norm=t0n)
            f = bb.extract(seq, batch_size=32)
            rp, gp = score_sequence_ensemble(f, members)
            rho = safe_spearman(np.linspace(0, 1, len(gp)), gp)
            end_v = float(np.mean(gp[-4:]))
            max_v = float(np.max(gp))
            start_v = float(gp[0])
            isaac_metrics[vname] = dict(
                label=label, spearman=rho, start=start_v, end=end_v, max=max_v,
                delta=end_v - start_v,
                curve10=[round(float(x), 3) for x in gp[np.linspace(0, len(gp) - 1, 10).round().astype(int)]],
            )
            if label == 'success':
                succ_rhos.append(rho)
                succ_ends.append(end_v)
            else:
                neg_ends.append(end_v)
                neg_maxs.append(max_v)

        empty_m = isaac_metrics['neg_empty_arm_hack']
        l4_rho = isaac_metrics['succ_L4R3_3ep']['spearman']
        l6_rho = isaac_metrics['succ_L6R1_3ep']['spearman']
        l5_rho = isaac_metrics['succ_L5R2_3ep']['spearman']
        min_succ_end = float(min(succ_ends))
        max_neg_end = float(max(neg_ends))
        anti_hack_margin = min_succ_end - float(empty_m['max'])

        bundle_path = out_dir / f'bundle_{cname}.pt'
        payload = dict(
            name=cname,
            backbone=bname,
            repr_mode='delta_init',
            pca_dim=int(pdim),
            match_res=mres,
            t0_norm=bool(t0n),
            isaac_crop=tuple(icrop),
            real_crop_nov=tuple(rc_nov),
            real_crop_oct=tuple(rc_oct),
            train_eps=list(train_eps),
            members=[{k: v for k, v in m.items() if k != 'scorer'} for m in members],
        )
        torch.save(payload, bundle_path)
        bsha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()

        res = dict(
            bundle=str(bundle_path),
            bundle_sha256=bsha,
            real_clean_rho=float(np.mean(rc_rhos)),
            real_varied_rho=float(np.mean(rv_rhos)),
            isaac_succ_mean_rho=float(np.mean(succ_rhos)),
            isaac_L5_rho=float(l5_rho),
            isaac_L6_rho=float(l6_rho),
            isaac_L4_rho=float(l4_rho),
            isaac_min_succ_end=min_succ_end,
            isaac_max_neg_end=max_neg_end,
            end_margin=min_succ_end - max_neg_end,
            empty_arm_max=float(empty_m['max']),
            empty_arm_end=float(empty_m['end']),
            empty_arm_rho=float(empty_m['spearman']),
            anti_hack_margin=float(anti_hack_margin),
            isaac=isaac_metrics,
        )
        results[cname] = res
        print(
            f'{cname:30s} | R={res["real_clean_rho"]:+.3f} | '
            f'I_mean={res["isaac_succ_mean_rho"]:+.3f} (L5={l5_rho:+.2f} L6={l6_rho:+.2f} L4={l4_rho:+.2f}) | '
            f'minEnd={min_succ_end:.3f} negEnd={max_neg_end:.3f} (m={res["end_margin"]:+.3f}) | '
            f'hackMax={empty_m["max"]:.3f} hackM={anti_hack_margin:+.3f}',
            flush=True,
        )

    rep_path = out_dir / 'audit_report.json'
    rep_path.write_text(json.dumps(results, indent=2) + '\n')
    print(f'Audit complete in {time.monotonic() - t_start:.1f}s -> {rep_path}', flush=True)


if __name__ == '__main__':
    main()
