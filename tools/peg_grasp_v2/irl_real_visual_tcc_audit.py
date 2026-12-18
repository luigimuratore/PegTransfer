#!/usr/bin/env python3
"""Diagnostic offline audit of Real->Real and zero-shot Real->Isaac visual XIRL/TCC transfer."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

from irl_real_visual_tcc import (
    FrozenVisualBackbone,
    VisualTCCProgressScorer,
    apply_repr_mode,
    augment_rgb_sequence,
    crop_isaac_frame,
    fit_visual_tcc,
    save_visual_tcc_bundle,
)

REAL_TRAIN_EPS = [1, 2, 5, 9, 10, 12, 13, 14]
REAL_TEST_CLEAN_EPS = [15, 16, 17, 19]
REAL_TEST_HESIT_EPS = [6, 7, 11, 18, 20]

ISAAC_EVAL_VIDEOS = [
    ('isaac_succ_indep_rl', 'success', 'logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.mp4'),
    ('isaac_succ_hybrid_tcc', 'success', 'logs/grasp_v2/irl_video_tcc_20261204_03/fresh_evaluation/runtime/inference_front.mp4'),
    ('isaac_succ_bc_cp14', 'success', 'logs/grasp_v2/videos/checkpoint14_three_goal_yaw2_arrival_recovery_temporary_waypoint_guard_20261028.mp4'),
    ('isaac_neg_wall_pickup_only', 'incomplete_pickup_only', 'logs/grasp_v2/videos/wall_bc3_front_verified_2026-10-05.mp4'),
    ('isaac_neg_failed_handover', 'failed_handover', 'logs/grasp_v2/videos/full_wall_trial2_2026-10-05.mp4'),
]


def load_real_episode(extract_dir, ep_id):
    p = Path(extract_dir) / f'episodio_{ep_id:02d}.npz'
    d = np.load(p, allow_pickle=False)
    return d['images'], hashlib.sha256(p.read_bytes()).hexdigest()


def sample_isaac_video(video_path, num_frames=80, apply_crop=True, match_res=96):
    cap = cv2.VideoCapture(str(video_path))
    all_frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        all_frames.append(bgr)
    cap.release()
    if not all_frames:
        raise ValueError(f'unreadable video: {video_path}')
    idx = np.linspace(0, len(all_frames) - 1, min(num_frames, len(all_frames))).round().astype(int)
    frames = []
    for k in idx:
        rgb = cv2.cvtColor(all_frames[int(k)], cv2.COLOR_BGR2RGB)
        if apply_crop:
            rgb = crop_isaac_frame(rgb)
        if match_res is not None:
            rgb = cv2.resize(rgb, (match_res, match_res), interpolation=cv2.INTER_AREA)
        frames.append(rgb)
    return np.stack(frames, axis=0)


def safe_spearman(t, y):
    if len(y) < 3 or float(np.std(y)) < 1e-6:
        return 0.0
    val = float(spearmanr(t, y).statistic)
    return val if np.isfinite(val) else 0.0


def eval_curve(raw_p, gated_p, dist, conf):
    t = np.linspace(0.0, 1.0, len(raw_p))
    return dict(
        spearman_raw=safe_spearman(t, raw_p),
        spearman_gated=safe_spearman(t, gated_p),
        start_raw=float(np.mean(raw_p[:3])),
        end_raw=float(np.mean(raw_p[-3:])),
        delta_raw=float(np.mean(raw_p[-3:]) - np.mean(raw_p[:3])),
        max_raw=float(np.max(raw_p)),
        start_gated=float(np.mean(gated_p[:3])),
        end_gated=float(np.mean(gated_p[-3:])),
        delta_gated=float(np.mean(gated_p[-3:]) - np.mean(gated_p[:3])),
        max_gated=float(np.max(gated_p)),
        mean_cos_dist=float(np.mean(dist)),
        mean_conf=float(np.mean(conf)),
        curve_raw_10=[round(float(raw_p[i]), 3) for i in np.linspace(0, len(raw_p) - 1, 10).round().astype(int)],
        curve_gated_10=[round(float(gated_p[i]), 3) for i in np.linspace(0, len(gated_p) - 1, 10).round().astype(int)],
    )


def fit_pca(seqs, n_components=32):
    X = np.concatenate(seqs, axis=0).astype(np.float64)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(int(n_components), vt.shape[0])
    W = vt[:k].T.astype(np.float32)  # (D, k)
    return mu.astype(np.float32), W


def apply_pca(seq, mu, W):
    return ((np.asarray(seq, dtype=np.float32) - mu) @ W).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extract-dir', type=Path, default=Path('logs/dvrk_fisso_extract_20261104_02'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=98901)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()

    out_dir = a.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    real_imgs = {}
    real_hashes = {}
    for ep in REAL_TRAIN_EPS + REAL_TEST_CLEAN_EPS + REAL_TEST_HESIT_EPS:
        imgs, h = load_real_episode(a.extract_dir, ep)
        real_imgs[ep] = imgs
        real_hashes[f'episodio_{ep:02d}.npz'] = h

    isaac_imgs_96 = {}
    isaac_hashes = {}
    for name, label, rel_path in ISAAC_EVAL_VIDEOS:
        vp = Path(rel_path)
        isaac_imgs_96[name] = (label, sample_isaac_video(vp, num_frames=80, apply_crop=True, match_res=96))
        isaac_hashes[name] = hashlib.sha256(vp.read_bytes()).hexdigest()

    # (name, backbone, repr_mode, grayscale, pca_dim, n_aug, xirl_goal_dist)
    configs = [
        ('resnet18_delta_aug3_pca32', 'resnet18', 'delta_init', False, 32, 3, False),
        ('resnet18_delta_aug6_pca32', 'resnet18', 'delta_init', False, 32, 6, False),
        ('resnet18_delta_aug6_pca16', 'resnet18', 'delta_init', False, 16, 6, False),
        ('resnet18_sp2x2_delta_aug6_pca32', 'resnet18_spatial2x2', 'delta_init', False, 32, 6, False),
        ('resnet18_sp2x2_delta_aug6_pca16', 'resnet18_spatial2x2', 'delta_init', False, 16, 6, False),
        ('resnet18_sp2x2_delta_gray_pca32', 'resnet18_spatial2x2', 'delta_init', True, 32, 0, False),
        ('resnet18_sp2x2_delta_aug6_full', 'resnet18_spatial2x2', 'delta_init', False, 0, 6, False),
        ('dinov2_sp2x2_delta_aug6_pca16', 'dinov2_small_spatial2x2', 'delta_init', False, 16, 6, False),
    ]

    backbone_cache = {}
    feat_cache = {}

    def get_feats(bname, gray, key, imgs):
        ck = (bname, gray, key)
        if ck not in feat_cache:
            if bname not in backbone_cache:
                backbone_cache[bname] = FrozenVisualBackbone(bname, device=a.device)
            feat_cache[ck] = backbone_cache[bname].extract(imgs, batch_size=32, grayscale=gray)
        return feat_cache[ck]

    results = {}
    best_cfg = None
    best_score = -1e9

    for cname, bname, repr_mode, gray, pca_dim, n_aug, _ in configs:
        print(f'=== Auditing {cname} ===', flush=True)
        raw_train = [get_feats(bname, gray, f'real_{ep}', real_imgs[ep]) for ep in REAL_TRAIN_EPS]
        if n_aug > 0:
            rng = np.random.default_rng(a.seed)
            bb = backbone_cache[bname]
            for ep in REAL_TRAIN_EPS:
                for _ in range(n_aug):
                    aug_seq = augment_rgb_sequence(real_imgs[ep], rng)
                    raw_train.append(bb.extract(aug_seq, batch_size=32, grayscale=gray))

        if pca_dim == -1:
            # Direct zero-shot temporal alignment in backbone delta feature space (no learned MLP)
            lib_seqs = []
            for s in raw_train:
                rep = apply_repr_mode(s, repr_mode=repr_mode)
                idx = np.linspace(0, len(rep) - 1, 64).round().astype(int)
                sub = rep[idx]
                norms = np.maximum(np.linalg.norm(sub, axis=-1, keepdims=True), 1e-6)
                lib_seqs.append(sub / norms)
            lib_np = np.concatenate(lib_seqs, axis=0)
            times_np = np.tile(np.linspace(0.0, 1.0, 64, dtype=np.float32), len(lib_seqs))
            held = []
            for i in range(len(lib_seqs)):
                other = np.concatenate([lib_seqs[j] for j in range(len(lib_seqs)) if j != i], axis=0)
                held.append(1.0 - (lib_seqs[i] @ other.T).max(axis=1))
            thresh = float(np.quantile(np.concatenate(held), 0.95))
            support_scale = max(thresh, 0.5)
            tcc_info = dict(mode='direct_backbone_knn', support_threshold=thresh)

            def score_seq(feat_seq, init_feat=None):
                rep = apply_repr_mode(feat_seq, repr_mode=repr_mode, init_feat=init_feat)
                norms = np.maximum(np.linalg.norm(rep, axis=-1, keepdims=True), 1e-6)
                z = rep / norms
                sim = z @ lib_np.T
                logits = (sim - sim.max(axis=1, keepdims=True)) / 0.1
                w = np.exp(logits)
                w /= w.sum(axis=1, keepdims=True)
                raw_p = (w @ times_np).astype(np.float32)
                dist = (1.0 - sim.max(axis=1)).astype(np.float32)
                conf = np.exp(-np.maximum(dist - thresh, 0.0) / support_scale).astype(np.float32)
                return raw_p, (raw_p * conf).astype(np.float32), dist, conf
        else:
            if pca_dim > 0:
                rep_train = [apply_repr_mode(s, repr_mode=repr_mode) for s in raw_train]
                mu_p, W_p = fit_pca(rep_train, n_components=pca_dim)
                pca_train = [apply_pca(r, mu_p, W_p) for r in rep_train]
                enc, mean, std, lib, times, thresh, tcc_info = fit_visual_tcc(
                    pca_train, seed=a.seed, repr_mode='raw', updates=1200,
                    samples_per_ep=64, temperature=0.1, support_scale_floor=0.5, device=a.device,
                )
                scorer = VisualTCCProgressScorer(
                    enc, mean, std, lib, times, thresh, repr_mode='raw',
                    temperature=0.1, support_scale_floor=0.5, device=a.device,
                )

                def score_seq(feat_seq, init_feat=None):
                    rep = apply_repr_mode(feat_seq, repr_mode=repr_mode, init_feat=init_feat)
                    return scorer.score_features(apply_pca(rep, mu_p, W_p))
            else:
                enc, mean, std, lib, times, thresh, tcc_info = fit_visual_tcc(
                    raw_train, seed=a.seed, repr_mode=repr_mode, updates=1200,
                    samples_per_ep=64, temperature=0.1, support_scale_floor=0.5, device=a.device,
                )
                scorer = VisualTCCProgressScorer(
                    enc, mean, std, lib, times, thresh, repr_mode=repr_mode,
                    temperature=0.1, support_scale_floor=0.5, device=a.device,
                )

                def score_seq(feat_seq, init_feat=None):
                    return scorer.score_features(feat_seq, init_feat=init_feat)

        real_clean, real_rev, real_hesit = {}, {}, {}
        for ep in REAL_TEST_CLEAN_EPS:
            f = get_feats(bname, gray, f'real_{ep}', real_imgs[ep])
            real_clean[f'ep_{ep:02d}'] = eval_curve(*score_seq(f))
            real_rev[f'ep_{ep:02d}_rev'] = eval_curve(*score_seq(f[::-1].copy(), init_feat=f[0]))
        for ep in REAL_TEST_HESIT_EPS:
            f = get_feats(bname, gray, f'real_{ep}', real_imgs[ep])
            real_hesit[f'ep_{ep:02d}'] = eval_curve(*score_seq(f))

        isaac_res = {}
        for name, (label, imgs) in isaac_imgs_96.items():
            f = get_feats(bname, gray, f'isaac96_{name}', imgs)
            isaac_res[name] = dict(label=label, **eval_curve(*score_seq(f)))
        f0 = get_feats(bname, gray, 'isaac96_isaac_succ_indep_rl', isaac_imgs_96['isaac_succ_indep_rl'][1])[:1]
        isaac_res['isaac_static_control'] = dict(label='static', **eval_curve(*score_seq(np.repeat(f0, 20, axis=0))))

        succ_names = [k for k, v in isaac_res.items() if v['label'] == 'success']
        neg_names = [k for k, v in isaac_res.items() if v['label'] in ('incomplete_pickup_only', 'failed_handover')]

        summary = dict(
            real_clean_rho_raw=float(np.mean([v['spearman_raw'] for v in real_clean.values()])),
            real_clean_rho_gated=float(np.mean([v['spearman_gated'] for v in real_clean.values()])),
            real_clean_d_gated=float(np.mean([v['delta_gated'] for v in real_clean.values()])),
            real_rev_rho_raw=float(np.mean([v['spearman_raw'] for v in real_rev.values()])),
            real_hesit_rho_raw=float(np.mean([v['spearman_raw'] for v in real_hesit.values()])),
            isaac_succ_rho_raw=float(np.mean([isaac_res[k]['spearman_raw'] for k in succ_names])),
            isaac_succ_rho_gated=float(np.mean([isaac_res[k]['spearman_gated'] for k in succ_names])),
            isaac_succ_end_raw=float(np.mean([isaac_res[k]['end_raw'] for k in succ_names])),
            isaac_succ_end_gated=float(np.mean([isaac_res[k]['end_gated'] for k in succ_names])),
            isaac_succ_d_raw=float(np.mean([isaac_res[k]['delta_raw'] for k in succ_names])),
            isaac_succ_d_gated=float(np.mean([isaac_res[k]['delta_gated'] for k in succ_names])),
            isaac_neg_max_end_raw=float(np.max([isaac_res[k]['end_raw'] for k in neg_names])),
            isaac_neg_max_end_gated=float(np.max([isaac_res[k]['end_gated'] for k in neg_names])),
            isaac_margin_raw=float(np.min([isaac_res[k]['end_raw'] for k in succ_names]) - np.max([isaac_res[k]['end_raw'] for k in neg_names])),
            isaac_margin_gated=float(np.min([isaac_res[k]['end_gated'] for k in succ_names]) - np.max([isaac_res[k]['end_gated'] for k in neg_names])),
            isaac_mean_conf=float(np.mean([isaac_res[k]['mean_conf'] for k in succ_names])),
        )
        print(
            f"  REAL rho={summary['real_clean_rho_raw']:.3f} d_g={summary['real_clean_d_gated']:.3f} rev={summary['real_rev_rho_raw']:+.2f} | "
            f"ISAAC rho_r={summary['isaac_succ_rho_raw']:+.3f} rho_g={summary['isaac_succ_rho_gated']:+.3f} "
            f"d_r={summary['isaac_succ_d_raw']:+.3f} end_r={summary['isaac_succ_end_raw']:.3f} neg_r={summary['isaac_neg_max_end_raw']:.3f} "
            f"m_r={summary['isaac_margin_raw']:+.3f} m_g={summary['isaac_margin_gated']:+.3f} conf={summary['isaac_mean_conf']:.2f}",
            flush=True,
        )
        for nm in succ_names + neg_names:
            print(f"    {nm:28s}: raw10={isaac_res[nm]['curve_raw_10']} rho={isaac_res[nm]['spearman_raw']:+.2f} end={isaac_res[nm]['end_raw']:.3f}", flush=True)

        results[cname] = dict(
            backbone=bname, repr_mode=repr_mode, grayscale=gray, pca_dim=pca_dim, num_aug=n_aug,
            tcc_info=tcc_info, summary=summary,
            real_clean=real_clean, real_rev=real_rev, real_hesit=real_hesit, isaac=isaac_res,
        )
        composite = summary['isaac_succ_rho_raw'] + 2.0 * summary['isaac_margin_raw'] + 0.5 * summary['real_clean_rho_raw']
        if composite > best_score:
            best_score = composite
            best_cfg = cname

    report = dict(
        complete=True,
        description='Diagnostic offline audit of Real->Real and zero-shot Real->Isaac visual XIRL/TCC trained strictly on 8 real dVRK demos (zero Isaac training frames).',
        train_eps=REAL_TRAIN_EPS,
        test_clean_eps=REAL_TEST_CLEAN_EPS,
        test_hesit_eps=REAL_TEST_HESIT_EPS,
        real_hashes=real_hashes,
        isaac_hashes=isaac_hashes,
        best_config_by_offline_transfer=best_cfg,
        configs=results,
    )
    with (out_dir / 'audit_report.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(f'=== AUDIT COMPLETE. Best offline transfer config: {best_cfg} -> {out_dir / "audit_report.json"} ===')


if __name__ == '__main__':
    main()
