#!/usr/bin/env python3
"""Unit tests for Stage-3 expert-style kinematics metrics and zero-init safety modulator."""
import numpy as np
import torch

from irl_expert_safety_metrics import (
    compute_isaac_trace_safety_metrics,
    compute_log_dimensionless_jerk,
    compute_sparc,
    score_option_style_and_safety,
)
from irl_expert_safety_finetune import SafetyStyleModulator, raw_to_mod_params


def test_smooth_vs_jerky_metrics():
    t = np.linspace(0.0, 2.0, 200)
    # Smooth minimum-jerk trajectory vs jerky oscillating trajectory
    s = 10 * (t / 2) ** 3 - 15 * (t / 2) ** 4 + 6 * (t / 2) ** 5
    p_smooth = np.stack((0.05 * s, np.zeros_like(s), np.zeros_like(s)), axis=1)
    p_jerky = p_smooth + 0.002 * np.stack((np.sin(40 * t), np.cos(35 * t), np.sin(50 * t)), axis=1)
    assert compute_log_dimensionless_jerk(p_smooth, 0.01) > compute_log_dimensionless_jerk(p_jerky, 0.01)
    v_smooth = np.linalg.norm(np.gradient(p_smooth, 0.01, axis=0), axis=1)
    v_jerky = np.linalg.norm(np.gradient(p_jerky, 0.01, axis=0), axis=1)
    assert compute_sparc(v_smooth, 100.0) > compute_sparc(v_jerky, 100.0)


def test_zero_init_modulator_is_identity():
    mod = SafetyStyleModulator()
    obs = torch.randn(4, 21)
    sk = torch.tensor([0, 1, 2, 5])
    raw = mod.act_deterministic(obs, sk).numpy()
    params = raw_to_mod_params(raw)
    assert np.allclose(params, 1.0, atol=1e-5)
    gentle = raw_to_mod_params(np.array([-2.0, -2.0, -2.0], dtype=np.float32))
    assert 0.50 <= gentle[0] < 0.65
    assert 0.20 <= gentle[1] < 0.35
    assert 0.68 <= gentle[2] < 0.78


def test_isaac_trace_metrics_and_option_scoring():
    T = 100
    t = np.linspace(0, 1, T)
    trace = dict(
        tip0=np.stack((0.04 * t, np.zeros(T), 0.05 * np.ones(T)), axis=1),
        tip1=np.stack((-0.04 * t, np.zeros(T), 0.05 * np.ones(T)), axis=1),
        peg=np.zeros((T, 3)),
        f0_max=np.full(T, 0.30, dtype=np.float32),
        f1_max=np.full(T, 0.25, dtype=np.float32),
        motor_cmd=np.zeros((T, 14), dtype=np.float32),
    )
    sm = compute_isaac_trace_safety_metrics(trace, dt=0.01, force_safe_n=0.38)
    assert sm['force_peak_n'] == np.float32(0.30)
    assert sm['force_excess_impulse_ns'] == 0.0
    assert abs(sm['path_total_m'] - 0.08) < 1e-4

    prof = dict(stats=dict(interaction_slowdown_ratio=dict(median=0.73)))
    good = score_option_style_and_safety([0.30, 0.32], [0.001, 0.001], [1.0, 1.0], [0.006], prof)
    bad = score_option_style_and_safety([0.65, 0.70], [0.25, 0.30], [100.0, 120.0], [0.05], prof)
    assert good['style_reward'] > bad['style_reward']
    assert good['force_cost'] == 0.0 and bad['force_cost'] > 0.5
    assert good['rough_cost'] == 0.0 and bad['rough_cost'] > 0.3
