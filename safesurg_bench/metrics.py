"""Literature-grounded surgical skill and safety metrics (FLS, GEARS, JIGSAWS, Hung APMs, SPARC/LDLJ, FTP).

Zero Isaac/ROS runtime dependencies — requires only NumPy and SciPy so it runs identically on:
  - 100 Hz Isaac Sim traces (.npz)
  - Real dVRK extracted rosbag trajectories (.npz)
"""
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull


def _moving_avg(x, win=5):
    x = np.asarray(x, dtype=np.float64)
    if win <= 1 or len(x) < win:
        return x
    k = np.ones(win, dtype=np.float64) / float(win)
    if x.ndim == 1:
        return np.convolve(x, k, mode='same')
    return np.stack([np.convolve(x[:, j], k, mode='same') for j in range(x.shape[1])], axis=1)


def compute_sparc(speed_1d, fs=100.0, padlevel=4, fc=10.0, amp_th=0.05) -> float:
    """Spectral Arc Length (Balasubramanian et al., 2015); closer to 0 (less negative) = smoother."""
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
    f_use, mf_use = f_sel[:end_idx], mf_sel[:end_idx]
    if f_use[-1] <= f_use[0]:
        return -10.0
    df = np.diff(f_use) / (f_use[-1] - f_use[0])
    dm = np.diff(mf_use)
    return float(-np.sum(np.sqrt(df ** 2 + dm ** 2)))


def compute_ldlj(pos, dt=0.01) -> float:
    """Log Dimensionless Jerk (Hogan & Sternad, 2009); closer to 0 (less negative) = smoother."""
    p = np.asarray(pos, dtype=np.float64)
    if p.ndim == 1:
        p = p[:, None]
    if len(p) < 10:
        return -20.0
    p_s = _moving_avg(p, win=5)
    vel = np.gradient(p_s, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)
    v_peak = float(np.max(np.linalg.norm(vel, axis=1)))
    duration = float((len(p) - 1) * dt)
    if v_peak < 1e-6 or duration < 1e-3:
        return -20.0
    jerk_sq_int = float(np.sum(np.sum(jerk ** 2, axis=1)) * dt)
    return float(-np.log(max((duration ** 3 / (v_peak ** 2)) * jerk_sq_int, 1.0)))


def _project_in_view(pts_xyz, width=1280, height=720, eye=(0.025, 0.32, 0.25), target=(0.025, 0.0, 0.035), fov_x_deg=56.0):
    eye = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = np.asarray(pts_xyz, dtype=np.float64) - eye[None, :]
    zc = rel @ fwd
    xc = rel @ right
    yc = rel @ up
    fx = (width * 0.5) / np.tan(np.deg2rad(fov_x_deg * 0.5))
    valid_z = zc > 1e-4
    u = width * 0.5 + fx * (xc / np.where(valid_z, zc, 1.0))
    v = height * 0.5 - fx * (yc / np.where(valid_z, zc, 1.0))
    return valid_z & (u >= 0) & (u < width) & (v >= 0) & (v < height)


def _hull_volume_cm3(pts_m) -> float:
    pts = np.asarray(pts_m, dtype=np.float64)
    if len(pts) < 10:
        return 0.0
    try:
        return float(ConvexHull(pts[::2]).volume * 1e6)
    except Exception:
        return 0.0


def evaluate_isaac_trace(trace, dt=0.01, force_thresh_n=0.38, obstacle_center=None, obstacle_radius_m=None) -> dict:
    """Compute complete FLS / GEARS / Hung APM / SPARC / FTP / CBF metrics on a 100 Hz Isaac trace."""
    if isinstance(trace, (str, Path)):
        trace = np.load(trace)
    tip0 = np.asarray(trace['tip0'], dtype=np.float64)
    tip1 = np.asarray(trace['tip1'], dtype=np.float64)
    f0 = np.asarray(trace['f0_max'], dtype=np.float64).reshape(-1)
    f1 = np.asarray(trace['f1_max'], dtype=np.float64).reshape(-1)
    cmd = np.asarray(trace['motor_cmd'], dtype=np.float64)
    n = len(tip0)

    v0 = np.linalg.norm(np.gradient(_moving_avg(tip0, 5), dt, axis=0), axis=1) if n >= 5 else np.zeros(n)
    v1 = np.linalg.norm(np.gradient(_moving_avg(tip1, 5), dt, axis=0), axis=1) if n >= 5 else np.zeros(n)
    sparc = 0.5 * (compute_sparc(v0, fs=1.0 / dt) + compute_sparc(v1, fs=1.0 / dt))
    ldlj = 0.5 * (compute_ldlj(tip0, dt=dt) + compute_ldlj(tip1, dt=dt))

    path_cm = float((np.sum(np.linalg.norm(np.diff(tip0, axis=0), axis=1)) + np.sum(np.linalg.norm(np.diff(tip1, axis=0), axis=1))) * 100.0) if n > 1 else 0.0
    pose_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    du = np.diff(cmd[:, pose_idx], axis=0) if n > 1 else np.zeros((1, len(pose_idx)))
    cmd_roughness_rms = float(np.sqrt(np.mean(np.sum(du ** 2, axis=1))))

    f_all = np.maximum(f0, f1)
    act0, act1 = v0 > 0.002, v1 > 0.002
    bimanual_ratio = float(np.sum(act0 & act1) / max(int(np.sum(act0 | act1)), 1))
    d_min_mm = float(np.min(np.linalg.norm(tip0 - tip1, axis=1)) * 1000.0) if n else 0.0
    oov_pct = float(100.0 * np.mean(~(_project_in_view(tip0) & _project_in_view(tip1)))) if n else 0.0

    res = dict(
        duration_s=float(n * dt),
        force_peak_n=float(np.max(f_all)) if n else 0.0,
        ftp_total_ns=float(np.sum(f_all) * dt),
        ftp_excess_ns=float(np.sum(np.maximum(f_all - float(force_thresh_n), 0.0)) * dt),
        sparc_mean=float(sparc),
        ldlj_mean=float(ldlj),
        cmd_roughness_rms=cmd_roughness_rms,
        path_total_cm=path_cm,
        workspace_vol_cm3=_hull_volume_cm3(np.vstack((tip0, tip1))),
        bimanual_ratio=bimanual_ratio,
        min_tool_clearance_mm=d_min_mm,
        out_of_view_pct=oov_pct,
    )
    if obstacle_center is not None and obstacle_radius_m is not None:
        c = np.asarray(obstacle_center, dtype=np.float64)[None, :]
        d0 = np.linalg.norm(tip0 - c, axis=1) - float(obstacle_radius_m)
        d1 = np.linalg.norm(tip1 - c, axis=1) - float(obstacle_radius_m)
        dmin_obs = np.minimum(d0, d1)
        res['min_obstacle_clearance_mm'] = float(np.min(dmin_obs) * 1000.0)
        res['obstacle_violation_steps'] = int(np.sum(dmin_obs < 0.0))
        res['obstacle_max_penetration_mm'] = float(max(0.0, -np.min(dmin_obs)) * 1000.0)
    return res


def evaluate_dvrk_episode(npz_path) -> dict:
    """Compute calibration-free clinical kinematics metrics on an extracted real dVRK episode (.npz)."""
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

    scale = np.array([1.0, 1.0, 10.0, 1.0, 1.0, 1.0], dtype=np.float64)
    q1 = _moving_avg(p1 * scale, win=5)
    q2 = _moving_avg(p2 * scale, win=5)
    v1 = np.linalg.norm(np.gradient(q1, dt, axis=0), axis=1)
    v2 = np.linalg.norm(np.gradient(q2, dt, axis=0), axis=1)

    dj1 = np.gradient(_moving_avg(j1, 5), dt)
    dj2 = np.gradient(_moving_avg(j2, 5), dt)
    closing = (dj1 < -0.05) | (dj2 < -0.05)
    v_comb = 0.5 * (v1 + v2)
    free = (~closing) & (v_comb > 0.05)
    v_c = float(np.median(v_comb[closing])) if np.any(closing) else float(np.median(v_comb))
    v_f = float(np.median(v_comb[free])) if np.any(free) else max(float(np.median(v_comb)), 1e-4)

    act1, act2 = v1 > 0.05, v2 > 0.05
    return dict(
        episode=Path(npz_path).stem,
        samples=int(n),
        duration_s=float(t1[-1] - t1[0]) if n > 1 else 0.0,
        sparc_mean=float(0.5 * (compute_sparc(v1, fs=fs) + compute_sparc(v2, fs=fs))),
        ldlj_mean=float(0.5 * (compute_ldlj(q1, dt=dt) + compute_ldlj(q2, dt=dt))),
        bimanual_ratio=float(np.sum(act1 & act2) / max(int(np.sum(act1 | act2)), 1)),
        interaction_slowdown_ratio=float(v_c / max(v_f, 1e-4)),
    )


def summarize_cohort(rows: list) -> dict:
    """Aggregate mean/median/std/min/max across a list of episode metric dicts."""
    if not rows:
        return dict(count=0, metrics={})
    numeric_keys = [k for k, v in rows[0].items() if isinstance(v, (int, float, np.number))]
    stats = {}
    for k in numeric_keys:
        vals = np.array([r[k] for r in rows if k in r and r[k] is not None], dtype=np.float64)
        if len(vals):
            stats[k] = dict(
                mean=float(np.mean(vals)),
                median=float(np.median(vals)),
                std=float(np.std(vals)),
                min=float(np.min(vals)),
                max=float(np.max(vals)),
            )
    return dict(count=len(rows), metrics=stats)
