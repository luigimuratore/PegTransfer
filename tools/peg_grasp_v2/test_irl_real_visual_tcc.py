#!/usr/bin/env python3
"""Unit tests for visual XIRL/TCC real-dVRK progress encoder."""
import numpy as np
import torch

from irl_real_visual_tcc import (
    VisualTCCProgressScorer,
    apply_repr_mode,
    augment_rgb_sequence,
    crop_isaac_frame,
    fit_visual_tcc,
    load_visual_tcc_bundle,
    preprocess_rgb_batch,
    save_visual_tcc_bundle,
)


def test_delta_init_cancels_static_domain_offset():
    t = np.linspace(0.0, 1.0, 20, dtype=np.float32)[:, None]
    motion = np.concatenate((t, np.sin(np.pi * t)), axis=1)
    real_seq = motion + np.array([[5.0, -3.0]], dtype=np.float32)
    sim_seq = motion + np.array([[-2.0, 8.0]], dtype=np.float32)
    d_real = apply_repr_mode(real_seq, repr_mode='delta_init')
    d_sim = apply_repr_mode(sim_seq, repr_mode='delta_init')
    assert np.allclose(d_real, d_sim, atol=1e-5)
    assert np.allclose(d_real[0], 0.0, atol=1e-6)


def test_preprocess_and_crop_shapes():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cropped = crop_isaac_frame(frame)
    assert cropped.shape == (int(0.88 * 720) - int(0.18 * 720), int(0.82 * 1280) - int(0.12 * 1280), 3)
    batch = preprocess_rgb_batch(np.stack((cropped, cropped)), size=224, grayscale=True)
    assert batch.shape == (2, 3, 224, 224)
    assert batch.dtype == torch.float32
    aug = augment_rgb_sequence(np.full((4, 32, 32, 3), 120, dtype=np.uint8), np.random.default_rng(7))
    assert aug.shape == (4, 32, 32, 3) and aug.dtype == np.uint8


def test_fit_visual_tcc_and_bundle_roundtrip(tmp_path):
    rng = np.random.default_rng(123)
    seqs = []
    for k in range(4):
        s = np.linspace(0.0, 1.0, 40 + 5 * k, dtype=np.float32)
        feat = np.stack((s, s ** 2, np.sin(np.pi * s), np.cos(np.pi * s)), axis=1)
        feat = feat + rng.normal(0.0, 0.02, size=feat.shape).astype(np.float32)
        feat = feat + rng.uniform(-3.0, 3.0, size=(1, 4)).astype(np.float32)  # static domain bias
        seqs.append(feat)

    enc, mean, std, lib, times, thresh, info = fit_visual_tcc(
        seqs[:3], seed=42, repr_mode='delta_init', updates=150, samples_per_ep=32, device='cpu',
    )
    assert info['tcc_loss_last'] < info['tcc_loss_first']
    scorer = VisualTCCProgressScorer(enc, mean, std, lib, times, thresh, repr_mode='delta_init', device='cpu')
    raw_p, gated_p, dist, conf = scorer.score_features(seqs[3])
    assert raw_p[-1] > raw_p[0] + 0.5
    assert gated_p[-1] > gated_p[0] + 0.3

    out = tmp_path / 'tcc_bundle.pt'
    digest = save_visual_tcc_bundle(
        out, 'resnet18', False, 'delta_init', enc, mean, std, lib, times, thresh, 0.1, 0.5, info, {'test': True},
    )
    assert len(digest) == 64
    scorer2, obj = load_visual_tcc_bundle(out, device='cpu')
    raw_p2, gated_p2, _, _ = scorer2.score_features(seqs[3])
    assert np.allclose(raw_p, raw_p2, atol=1e-5)
    assert np.allclose(gated_p, gated_p2, atol=1e-5)
    assert obj['metadata']['test'] is True


def test_t0_norm_and_xirl_scoring_bundle(tmp_path):
    from irl_real_visual_tcc_experiment import RealVisualTCCEnsemble

    rng = np.random.default_rng(7)
    seqs = []
    for k in range(3):
        s = np.linspace(0.0, 1.0, 24, dtype=np.float32)
        feat = np.stack((s, s ** 2, np.sin(np.pi * s), np.cos(np.pi * s)), axis=1)
        seqs.append((feat + rng.normal(0.0, 0.01, size=feat.shape)).astype(np.float32))
    enc, mean, std, lib, times, thresh, _ = fit_visual_tcc(
        seqs, seed=11, repr_mode='raw', updates=120, samples_per_ep=24, device='cpu',
    )
    bundle = dict(
        backbone='resnet18',
        repr_mode='delta_init',
        pca_dim=4,
        match_res=None,
        t0_norm=True,
        isaac_crop=(0.37, 0.77, 0.13, 0.75),
        scoring_mode='softmax_x_xirl_mean',
        train_eps=['demo1', 'demo2', 'demo3'],
        members=[dict(
            encoder_state_dict=enc.state_dict(),
            mean=mean, std=std, library=lib, times=times,
            support_threshold=thresh,
            mu_pca=np.zeros(512, dtype=np.float32),
            W_pca=np.eye(512, 4, dtype=np.float32),
        )],
    )
    bpath = tmp_path / 'mock_ens.pt'
    torch.save(bundle, bpath)
    ens = RealVisualTCCEnsemble(bpath, device='cpu')
    assert ens.t0_norm is True
    assert ens.scoring_mode == 'softmax_x_xirl_mean'
    assert ens.isaac_crop == (0.37, 0.77, 0.13, 0.75)
    im0 = rng.integers(40, 200, size=(64, 64, 3), dtype=np.uint8)
    _, stats = ens.preprocess_cropped_frame(im0, t0_stats=None)
    assert stats is not None and len(stats) == 2
    f0 = np.zeros(512, dtype=np.float32)
    f1 = np.zeros(512, dtype=np.float32)
    f1[:4] = seqs[0][-1]
    _, g0, _ = ens.score_delta(f0, f0)
    _, g1, _ = ens.score_delta(f1, f0)
    assert 0.0 <= g0 <= 1.0 and 0.0 <= g1 <= 1.0
    assert g1 > g0 + 0.2
