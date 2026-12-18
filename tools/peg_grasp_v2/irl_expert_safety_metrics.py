#!/usr/bin/env python3
"""Extract surgical smoothness & safety reference profiles from real dVRK kinematics and score Isaac trajectories.

Supports both local extracted NPZ trajectories (logs/dvrk_fisso_extract_*/episodio_*.npz) and future
expert surgeon recordings (plug-and-play via --expert-npz-dir). All metrics are frame-calibration-free
kinematic surgical skill indicators aligned with OSATS/GEARS (SPARC smoothness, log dimensionless jerk,
velocity/acceleration quantiles, and bimanual coordination), plus Isaac physical force/path metrics.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _moving_avg(x, win=5):
    if win <= 1 or len(x) < win:
        return np.asarray(x, dtype=np.float64)
    k = np.ones(win, dtype=np.float64) / float(win)
    if x.ndim == 1:
        return np.convolve(x, k, mode='same')
    return np.stack([np.convolve(x[:, j], k, mode='same') for j in range(x.shape[1])], axis=1)


def compute_sparc(speed_1d, fs=100.0, padlevel=4, fc=10.0, amp_th=0.05):
    """Spectral Arc Length (SPARC, Balasubramanian et al. 2015) — closer to 0 (less negative) is smoother."""
    v = np.asarray(speed_1d, dtype=np.float64).reshape(-1)
    if len(v) < 8 or float(np.max(np.abs(v))) < 1e-8:
        return -10.0
    nfft = int(2 ** (int(np.ceil(np.log2(len(v)))) + padlevel))
    f = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
    mf = np.abs(np.fft.rfft(v, n=nfft))
    mf_max = float(np.max(mf))
    if mf_max < 1e-12:
        return -10.0
    mf = mf / mf_max
    sel = f <= float(fc)
    f_sel, mf_sel = f[sel], mf[sel]
    above = np.flatnonzero(mf_sel >= float(amp_th))
    if len(above) < 2:
        return -10.0
    end_idx = int(above[-1]) + 1
    f_use = f_sel[:end_idx]
    mf_use = mf_sel[:end_idx]
    if f_use[-1] <= f_use[0]:
        return -10.0
    df = np.diff(f_use) / (f_use[-1] - f_use[0])
    dm = np.diff(mf_use)
    arc = float(np.sum(np.sqrt(df ** 2 + dm ** 2)))
    return float(-arc)


def compute_log_dimensionless_jerk(pos, dt=0.01):
    """Log dimensionless jerk (LDLJ, Hogan & Sternad / Melendez-Calderon); closer to 0 (less negative) is smoother."""
    p = np.asarray(pos, dtype=np.float64)
    if p.ndim == 1:
        p = p[:, None]
    if len(p) < 10:
        return -20.0
    p_s = _moving_avg(p, win=5)
    vel = np.gradient(p_s, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    v_peak = float(np.max(speed))
    duration = float((len(p) - 1) * dt)
    if v_peak < 1e-6 or duration < 1e-3:
        return -20.0
    jerk_sq_int = float(np.sum(np.sum(jerk ** 2, axis=1)) * dt)
    dlj = (duration ** 3 / (v_peak ** 2)) * jerk_sq_int
    return float(-np.log(max(dlj, 1.0)))


def compute_real_dvrk_episode_metrics(npz_path):
    """Compute calibration-free surgical smoothness & coordination metrics from a real dVRK NPZ episode."""
    d = np.load(npz_path, allow_pickle=True)
    p1 = np.asarray(d['PSM1__measured_js__positions'], dtype=np.float64)
    t1 = np.asarray(d['PSM1__measured_js__header_ns'], dtype=np.float64) * 1e-9
    p2 = np.asarray(d['PSM2__measured_js__positions'], dtype=np.float64)
    t2 = np.asarray(d['PSM2__measured_js__header_ns'], dtype=np.float64) * 1e-9
    j1 = np.asarray(d['PSM1__jaw__measured_js__positions'], dtype=np.float64).reshape(-1)
    j2 = np.asarray(d['PSM2__jaw__measured_js__positions'], dtype=np.float64).reshape(-1)

    n = min(len(p1), len(p2), len(t1), len(t2), len(j1), len(j2))
    p1, p2, t1, j1, j2 = p1[:n], p2[:n], t1[:n], j1[:n], j2[:n]
    dt_arr = np.diff(t1)
    dt = float(np.median(dt_arr[dt_arr > 1e-4])) if np.any(dt_arr > 1e-4) else 0.01
    fs = 1.0 / max(dt, 1e-4)
    duration_s = float(t1[-1] - t1[0]) if n > 1 else 0.0

    # Normalize insertion joint (index 2, meters) to radians-equivalent scale (~10 rad/m) for joint-space speed
    scale = np.array([1.0, 1.0, 10.0, 1.0, 1.0, 1.0], dtype=np.float64)
    q1 = _moving_avg(p1 * scale, win=5)
    q2 = _moving_avg(p2 * scale, win=5)
    v1 = np.linalg.norm(np.gradient(q1, dt, axis=0), axis=1)
    v2 = np.linalg.norm(np.gradient(q2, dt, axis=0), axis=1)
    a1 = np.abs(np.gradient(v1, dt))
    a2 = np.abs(np.gradient(v2, dt))

    sparc1 = compute_sparc(v1, fs=fs)
    sparc2 = compute_sparc(v2, fs=fs)
    ldlj1 = compute_log_dimensionless_jerk(q1, dt=dt)
    ldlj2 = compute_log_dimensionless_jerk(q2, dt=dt)

    # Jaw closure gentleness: speed during active jaw closing vs free motion
    dj1 = np.gradient(_moving_avg(j1, win=5), dt)
    dj2 = np.gradient(_moving_avg(j2, win=5), dt)
    closing_mask = (dj1 < -0.05) | (dj2 < -0.05)
    v_comb = 0.5 * (v1 + v2)
    free_mask = (~closing_mask) & (v_comb > 0.05)
    v_close_med = float(np.median(v_comb[closing_mask])) if np.any(closing_mask) else float(np.median(v_comb))
    v_free_med = float(np.median(v_comb[free_mask])) if np.any(free_mask) else max(float(np.median(v_comb)), 1e-4)
    slowdown_ratio = float(v_close_med / max(v_free_med, 1e-4))

    # Bimanual activity overlap
    active1 = v1 > 0.05
    active2 = v2 > 0.05
    either = active1 | active2
    bimanual_ratio = float(np.sum(active1 & active2) / max(int(np.sum(either)), 1))

    return dict(
        episode=Path(npz_path).stem,
        sha256=sha256_file(npz_path),
        samples=int(n),
        dt_s=dt,
        duration_s=duration_s,
        sparc_mean=float(0.5 * (sparc1 + sparc2)),
        sparc_psm1=sparc1,
        sparc_psm2=sparc2,
        ldlj_mean=float(0.5 * (ldlj1 + ldlj2)),
        ldlj_psm1=ldlj1,
        ldlj_psm2=ldlj2,
        speed_p95=float(np.percentile(v_comb, 95)),
        acc_rms=float(np.sqrt(0.5 * (np.mean(a1 ** 2) + np.mean(a2 ** 2)))),
        interaction_slowdown_ratio=slowdown_ratio,
        bimanual_ratio=bimanual_ratio,
    )


def build_expert_reference_profile(npz_paths, label='dvrk_real_pilot_clean8'):
    """Aggregate expert reference distributions (mean, std, IQR) from real dVRK recordings."""
    rows = [compute_real_dvrk_episode_metrics(p) for p in npz_paths]
    keys = ('duration_s', 'sparc_mean', 'ldlj_mean', 'speed_p95', 'acc_rms',
            'interaction_slowdown_ratio', 'bimanual_ratio')
    stats = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        stats[k] = dict(
            mean=float(np.mean(vals)),
            std=float(max(np.std(vals), 1e-4)),
            median=float(np.median(vals)),
            q25=float(np.percentile(vals, 25)),
            q75=float(np.percentile(vals, 75)),
            min=float(np.min(vals)),
            max=float(np.max(vals)),
        )
    return dict(
        schema='dvrk-expert-surgical-style-profile-v1',
        label=label,
        episode_count=len(rows),
        stats=stats,
        episodes=rows,
        note='Calibration-free kinematic smoothness & interaction profile extracted from real dVRK recordings; plug-and-play replaceable with new expert surgeon rosbags.',
    )


def compute_isaac_trace_safety_metrics(trace, dt=0.01, force_safe_n=0.38):
    """Compute comprehensive surgical safety & smoothness metrics on a 100 Hz Isaac episode trace dict."""
    tip0 = np.asarray(trace['tip0'], dtype=np.float64)  # (T, 3) meters
    tip1 = np.asarray(trace['tip1'], dtype=np.float64)
    f0 = np.asarray(trace['f0_max'], dtype=np.float64).reshape(-1)
    f1 = np.asarray(trace['f1_max'], dtype=np.float64).reshape(-1)
    peg = np.asarray(trace['peg'], dtype=np.float64)
    cmd = np.asarray(trace['motor_cmd'], dtype=np.float64)  # (T, 14)

    n = len(tip0)
    duration_s = float(n * dt)
    path_psm1 = float(np.sum(np.linalg.norm(np.diff(tip0, axis=0), axis=1))) if n > 1 else 0.0
    path_psm2 = float(np.sum(np.linalg.norm(np.diff(tip1, axis=0), axis=1))) if n > 1 else 0.0
    path_total = path_psm1 + path_psm2

    v0 = np.linalg.norm(np.gradient(_moving_avg(tip0, 5), dt, axis=0), axis=1) if n >= 5 else np.zeros(n)
    v1 = np.linalg.norm(np.gradient(_moving_avg(tip1, 5), dt, axis=0), axis=1) if n >= 5 else np.zeros(n)
    sparc0 = compute_sparc(v0, fs=1.0 / dt)
    sparc1 = compute_sparc(v1, fs=1.0 / dt)
    ldlj0 = compute_log_dimensionless_jerk(tip0, dt=dt)
    ldlj1 = compute_log_dimensionless_jerk(tip1, dt=dt)

    # Near-peg speed gentleness (< 15 mm from peg)
    d0 = np.linalg.norm(tip0 - peg, axis=1)
    d1 = np.linalg.norm(tip1 - peg, axis=1)
    near0 = d0 < 0.015
    near1 = d1 < 0.015
    near_speeds = np.concatenate((v0[near0], v1[near1])) if (np.any(near0) or np.any(near1)) else np.array([0.0])
    free_speeds = np.concatenate((v0[(~near0) & (v0 > 0.002)], v1[(~near1) & (v1 > 0.002)]))
    near_speed_mean = float(np.mean(near_speeds))
    free_speed_mean = float(np.mean(free_speeds)) if len(free_speeds) else max(near_speed_mean, 1e-4)
    near_slowdown_ratio = float(near_speed_mean / max(free_speed_mean, 1e-4))

    # Command smoothness (action-rate RMS on translation/rotation channels, excluding jaws)
    pose_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    du = np.diff(cmd[:, pose_idx], axis=0) if n > 1 else np.zeros((1, len(pose_idx)))
    cmd_roughness_rms = float(np.sqrt(np.mean(np.sum(du ** 2, axis=1))))

    # Force metrics
    f_all = np.maximum(f0, f1)
    f_peak = float(np.max(f_all)) if n else 0.0
    f_mean_contact = float(np.mean(f_all[f_all > 0.02])) if np.any(f_all > 0.02) else 0.0
    f_excess_impulse = float(np.sum(np.maximum(f_all - float(force_safe_n), 0.0)) * dt)
    f_over_0p45_s = float(np.sum(f_all > 0.45) * dt)

    # Instantaneous TCP jerk RMS (m/s^3)
    if n >= 10:
        j0 = np.gradient(np.gradient(np.gradient(_moving_avg(tip0, 5), dt, axis=0), dt, axis=0), dt, axis=0)
        j1 = np.gradient(np.gradient(np.gradient(_moving_avg(tip1, 5), dt, axis=0), dt, axis=0), dt, axis=0)
        jerk_rms = float(np.sqrt(0.5 * (np.mean(np.sum(j0 ** 2, axis=1)) + np.mean(np.sum(j1 ** 2, axis=1)))))
    else:
        jerk_rms = 0.0

    return dict(
        duration_s=duration_s,
        path_psm1_m=path_psm1,
        path_psm2_m=path_psm2,
        path_total_m=path_total,
        sparc_mean=float(0.5 * (sparc0 + sparc1)),
        sparc_psm1=sparc0,
        sparc_psm2=sparc1,
        ldlj_mean=float(0.5 * (ldlj0 + ldlj1)),
        jerk_rms_m_s3=jerk_rms,
        cmd_roughness_rms=cmd_roughness_rms,
        near_peg_speed_m_s=near_speed_mean,
        free_speed_m_s=free_speed_mean,
        near_slowdown_ratio=near_slowdown_ratio,
        force_peak_n=f_peak,
        force_mean_contact_n=f_mean_contact,
        force_excess_impulse_ns=f_excess_impulse,
        force_over_0p45_s=f_over_0p45_s,
    )


def score_option_style_and_safety(
    step_f_max,
    step_cmd_du_sq,
    step_tcp_jerk_norm,
    step_near_speed,
    expert_profile,
    force_safe_n=0.38,
):
    """Per-option dense expert-style reward & explicit safety cost for Lagrangian fine-tuning."""
    f_arr = np.asarray(step_f_max, dtype=np.float64)
    f_peak = float(np.max(f_arr)) if len(f_arr) else 0.0
    f_excess_mean = float(np.mean(np.maximum(f_arr - float(force_safe_n), 0.0))) if len(f_arr) else 0.0
    du_rms = float(np.sqrt(np.mean(step_cmd_du_sq))) if len(step_cmd_du_sq) else 0.0
    jerk_rms = float(np.sqrt(np.mean(step_tcp_jerk_norm))) if len(step_tcp_jerk_norm) else 0.0
    near_spd = float(np.mean(step_near_speed)) if len(step_near_speed) else 0.0

    # Expert target gentleness calibrated from real dVRK slowdown ratio (~0.4-0.7)
    exp_slow = float(expert_profile['stats']['interaction_slowdown_ratio']['median'])
    target_near_spd = float(np.clip(0.018 * exp_slow, 0.004, 0.015))

    # Smoothness & gentle-approach positive style bonus in [0, 1]
    smooth_bonus = float(np.exp(-2.5 * du_rms) * np.exp(-0.08 * min(jerk_rms, 50.0)))
    gentle_bonus = float(np.exp(-max(near_spd - target_near_spd, 0.0) / 0.012))
    style_reward = float(0.6 * smooth_bonus + 0.4 * gentle_bonus)

    # Explicit physical safety costs (>= 0; 0 when within safe band)
    force_cost = float(max(f_peak - float(force_safe_n), 0.0) + 2.0 * f_excess_mean)
    rough_cost = float(max(du_rms - 0.10, 0.0) + 0.02 * max(jerk_rms - 8.0, 0.0))
    return dict(
        style_reward=style_reward,
        force_cost=force_cost,
        rough_cost=rough_cost,
        f_peak=f_peak,
        du_rms=du_rms,
        jerk_rms=jerk_rms,
        near_spd=near_spd,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expert-npz-dir', type=Path, default=Path('logs/dvrk_fisso_extract_20261104_02'))
    p.add_argument('--episodes', type=int, nargs='+', default=[1, 2, 5, 9, 10, 12, 13, 14])
    p.add_argument('--label', type=str, default='dvrk_real_clean8_fisso_5_8')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()

    paths = [a.expert_npz_dir / f'episodio_{ep:02d}.npz' for ep in a.episodes]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    profile = build_expert_reference_profile(paths, label=a.label)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(profile, indent=2) + '\n')
    print(json.dumps(profile['stats'], indent=2))
    print('Saved expert surgical style profile ->', a.output)


if __name__ == '__main__':
    main()
