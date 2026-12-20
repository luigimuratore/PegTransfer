"""Unit tests for SafeSurg-Bench metrics on synthetic trajectories & real saved traces."""
from pathlib import Path
import numpy as np
from safesurg_bench import evaluate_isaac_trace, summarize_cohort


def test_isaac_trace_metrics_and_obstacle_audit():
    t = np.linspace(0, 2.0, 200)
    tip0 = np.stack((0.02 * np.sin(t), np.zeros_like(t), 0.05 + 0.01 * np.cos(t)), axis=1)
    tip1 = np.stack((0.06 + 0.01 * np.sin(t), np.zeros_like(t), 0.05 + 0.01 * np.cos(t)), axis=1)
    tr = dict(
        tip0=tip0,
        tip1=tip1,
        f0_max=np.full(200, 0.25),
        f1_max=np.zeros(200),
        motor_cmd=np.zeros((200, 14)),
    )
    m = evaluate_isaac_trace(tr, obstacle_center=np.array([0.04, 0.0, 0.05]), obstacle_radius_m=0.005)
    assert m['duration_s'] == 2.0
    assert abs(m['force_peak_n'] - 0.25) < 1e-6
    assert abs(m['ftp_total_ns'] - 0.50) < 1e-6
    assert m['ftp_excess_ns'] == 0.0
    assert m['out_of_view_pct'] == 0.0
    assert m['bimanual_ratio'] > 0.85
    assert m['obstacle_violation_steps'] == 0
    s = summarize_cohort([m])
    assert s['count'] == 1


def test_real_saved_stage3_v2_trace():
    p = Path('logs/grasp_v2/irl_expert_safety_v2_video_20261204base_20261218_01/traces/ep_00.npz')
    if p.is_file():
        m = evaluate_isaac_trace(p)
        assert m['force_peak_n'] < 0.30
        assert m['ftp_excess_ns'] == 0.0
        assert m['out_of_view_pct'] == 0.0
        assert m['min_tool_clearance_mm'] > 7.5
