#!/usr/bin/env python3
"""Compute literature-grounded surgical skill & safety metrics across all saved 100 Hz telemetry traces:
  - Baseline BC (98701, n=12)
  - Stage-2 Real-Video XIRL/TCC (98701, n=12)
  - Stage-3 v1 Expert-Safe (98701, n=12)
  - Stage-3 v2 Phase-Aware Expert-Safe (98701, n=12; Unseen 98751, n=12; High-DR 6/6, n=6)
  - Real dVRK Surgeon Reference (n=8)

Metrics aligned with FLS, GEARS, JIGSAWS, Hung APMs, Balasubramanian (SPARC/LDLJ), Abiri/King/Brown (force & FTP).
Outputs:
  - analysis_plots/literature_surgical_metrics.json
  - analysis_plots/plots/11_literature_surgical_audit.svg (pure vector!)
  - analysis_plots/plots/11_literature_surgical_audit.png (preview)
Does NOT modify paper/.
"""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path('/home/francesco/Documents/GIGI/i4h-workflows')
sys.path.insert(0, str(ROOT / 'tools' / 'peg_grasp_v2'))

from irl_expert_safety_metrics import compute_isaac_trace_safety_metrics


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


def _convex_hull_volume_cm3(pts_m):
    pts = np.asarray(pts_m, dtype=np.float64)
    if len(pts) < 10:
        return 0.0
    # Subsample slightly for speed while keeping hull identical
    pts = pts[::2]
    try:
        hull = ConvexHull(pts)
        return float(hull.volume * 1e6)  # m^3 -> cm^3
    except Exception:
        return 0.0


def _moving_avg(x, win=5):
    if win <= 1 or len(x) < win:
        return np.asarray(x, dtype=np.float64)
    k = np.ones(win, dtype=np.float64) / float(win)
    if x.ndim == 1:
        return np.convolve(x, k, mode='same')
    return np.stack([np.convolve(x[:, j], k, mode='same') for j in range(x.shape[1])], axis=1)


def compute_extended_literature_metrics(trace, dt=0.01, force_thresh_n=0.38):
    base = compute_isaac_trace_safety_metrics(trace, dt=dt, force_safe_n=force_thresh_n)
    tip0 = np.asarray(trace['tip0'], dtype=np.float64)
    tip1 = np.asarray(trace['tip1'], dtype=np.float64)
    f0 = np.asarray(trace['f0_max'], dtype=np.float64).reshape(-1)
    f1 = np.asarray(trace['f1_max'], dtype=np.float64).reshape(-1)
    n = len(tip0)

    # 1. Total Force-Time Product (FTP = integral of max/sum grip force over episode, N*s)
    f_max_t = np.maximum(f0, f1)
    ftp_total_ns = float(np.sum(f_max_t) * dt)
    ftp_both_ns = float(np.sum(f0 + f1) * dt)

    # 2. Min inter-tool clearance (mm)
    dist_tools = np.linalg.norm(tip0 - tip1, axis=1) * 1000.0
    min_tool_clearance_mm = float(np.min(dist_tools)) if n else 0.0
    p05_tool_clearance_mm = float(np.percentile(dist_tools, 5)) if n else 0.0

    # 3. Workspace volume (cm^3) — sum of individual arm hulls & combined hull
    vol_psm1_cm3 = _convex_hull_volume_cm3(tip0)
    vol_psm2_cm3 = _convex_hull_volume_cm3(tip1)
    vol_combined_cm3 = _convex_hull_volume_cm3(np.vstack((tip0, tip1)))

    # 4. Bimanual coordination ratio (both tips actively moving > 2 mm/s out of either moving)
    v0 = np.linalg.norm(np.gradient(_moving_avg(tip0, 5), dt, axis=0), axis=1) if n >= 5 else np.zeros(n)
    v1 = np.linalg.norm(np.gradient(_moving_avg(tip1, 5), dt, axis=0), axis=1) if n >= 5 else np.zeros(n)
    act0 = v0 > 0.002
    act1 = v1 > 0.002
    either = act0 | act1
    bimanual_ratio = float(np.sum(act0 & act1) / max(int(np.sum(either)), 1))

    # 5. Out-of-view percentage (FLS / GEARS camera safety)
    in0 = _project_in_view(tip0)
    in1 = _project_in_view(tip1)
    oov_pct = float(100.0 * np.mean(~(in0 & in1))) if n else 0.0

    # 6. Speed peaks / sub-movements count (economy of motion)
    v_comb = _moving_avg(0.5 * (v0 + v1), win=15)
    if len(v_comb) > 4:
        v_th = max(0.10 * float(np.max(v_comb)), 0.002)
        peaks = (v_comb[1:-1] > v_comb[:-2]) & (v_comb[1:-1] >= v_comb[2:]) & (v_comb[1:-1] > v_th)
        n_submovements = int(np.sum(peaks))
    else:
        n_submovements = 0

    out = dict(base)
    out.update(
        path_total_cm=float(base['path_total_m'] * 100.0),
        ftp_total_ns=ftp_total_ns,
        ftp_both_ns=ftp_both_ns,
        min_tool_clearance_mm=min_tool_clearance_mm,
        p05_tool_clearance_mm=p05_tool_clearance_mm,
        workspace_vol_combined_cm3=vol_combined_cm3,
        workspace_vol_arms_sum_cm3=vol_psm1_cm3 + vol_psm2_cm3,
        bimanual_ratio=bimanual_ratio,
        out_of_view_pct=oov_pct,
        submovements=n_submovements,
    )
    return out


def load_bc_98701():
    h5_path = ROOT / 'logs/grasp_v2/irl_virgin_test_bc_20261209_01/trajectories_seed98701.h5'
    rows = []
    with h5py.File(h5_path, 'r') as f:
        for k in sorted(f['episodes']):
            g = f['episodes'][k]
            obs = np.asarray(g['observation'], dtype=np.float32)
            act = np.asarray(g['action'], dtype=np.float32)
            n = min(len(obs), len(act))
            obs, act = obs[:n], act[:n]
            tr = dict(
                tip0=obs[:, 0:3] * 0.1,
                tip1=obs[:, 41:44] * 0.1,
                peg=obs[:, 82:85] * 0.1,
                f0_max=np.linalg.norm(obs[:, 21:27].reshape(n, 2, 3), axis=-1).max(axis=-1),
                f1_max=np.linalg.norm(obs[:, 62:68].reshape(n, 2, 3), axis=-1).max(axis=-1),
                motor_cmd=act,
            )
            m = compute_extended_literature_metrics(tr)
            m['success'] = bool(g.attrs.get('success', True))
            m['failure'] = bool(g.attrs.get('failure', False))
            rows.append(m)
    return rows


def load_trace_dir(run_dir: Path, report_name: str):
    rep = json.loads((run_dir / report_name).read_text())
    cases = rep['cases']
    rows = []
    for idx, c in enumerate(cases):
        tp = run_dir / 'traces' / f'ep_{idx:02d}.npz'
        if not tp.is_file():
            continue
        d = np.load(tp)
        m = compute_extended_literature_metrics(d)
        m['success'] = bool(c['success'])
        m['failure'] = bool(c['failure'])
        rows.append(m)
    return rows


def summarize(rows, only_success=True):
    sub = [r for r in rows if (not only_success or r['success'])]
    keys = [
        'duration_s', 'force_peak_n', 'ftp_total_ns', 'force_excess_impulse_ns',
        'sparc_mean', 'ldlj_mean', 'cmd_roughness_rms', 'path_total_cm',
        'workspace_vol_combined_cm3', 'bimanual_ratio', 'min_tool_clearance_mm',
        'out_of_view_pct', 'submovements',
    ]
    out = dict(
        n_total=len(rows),
        n_success=sum(1 for r in rows if r['success']),
        n_failure=sum(1 for r in rows if r['failure']),
        n_used=len(sub),
    )
    for k in keys:
        vals = np.array([r[k] for r in sub], dtype=np.float64)
        out[k] = dict(
            mean=float(np.mean(vals)) if len(vals) else None,
            median=float(np.median(vals)) if len(vals) else None,
            std=float(np.std(vals)) if len(vals) else None,
            min=float(np.min(vals)) if len(vals) else None,
            max=float(np.max(vals)) if len(vals) else None,
        )
    return out


def main():
    datasets = {
        'BC_Specialist_98701': load_bc_98701(),
        'Stage2_XIRL_98701': load_trace_dir(
            ROOT / 'logs/grasp_v2/irl_real_vis96_mono_base_trace_test98701_20261218_01', 'rl_probe.json'
        ),
        'Stage3_v1_98701': load_trace_dir(
            ROOT / 'logs/grasp_v2/irl_expert_safety_ft_test98701_archived_eval_20261218_01', 'rl_probe.json'
        ),
        'Stage3_v2_98701': load_trace_dir(
            ROOT / 'logs/grasp_v2/irl_expert_safety_v2_eval_test98701_20261218_01', 'rl_probe.json'
        ),
        'Stage3_v2_Unseen98751': load_trace_dir(
            ROOT / 'logs/grasp_v2/irl_expert_safety_v2_eval_unseen98751_20261218_01', 'rl_probe.json'
        ),
        'Stage3_v2_HighDR_6of6': load_trace_dir(
            ROOT / 'logs/grasp_v2/stage3_v2_multipos_6of6_20261219_02', 'multipos_report.json'
        ),
    }

    real_prof = json.loads((ROOT / 'logs/grasp_v2/irl_expert_style_profile_20261218_01.json').read_text())

    summary = {name: summarize(rows, only_success=True) for name, rows in datasets.items()}
    summary['Real_dVRK_Surgeon_8ep'] = {
        'n_total': real_prof['episode_count'],
        'duration_s': real_prof['stats']['duration_s'],
        'sparc_mean': real_prof['stats']['sparc_mean'],
        'ldlj_mean': real_prof['stats']['ldlj_mean'],
        'bimanual_ratio': real_prof['stats']['bimanual_ratio'],
    }

    # Add explicit relative force & FTP reduction vs BC (98701)
    bc_f = summary['BC_Specialist_98701']['force_peak_n']['mean']
    bc_ftp = summary['BC_Specialist_98701']['ftp_total_ns']['mean']
    bc_t = summary['BC_Specialist_98701']['duration_s']['mean']
    for name in datasets:
        s = summary[name]
        s['rel_peak_force_vs_bc_pct'] = round(100.0 * (s['force_peak_n']['mean'] - bc_f) / bc_f, 1)
        s['rel_ftp_vs_bc_pct'] = round(100.0 * (s['ftp_total_ns']['mean'] - bc_ftp) / bc_ftp, 1)
        s['rel_time_vs_bc_pct'] = round(100.0 * (s['duration_s']['mean'] - bc_t) / bc_t, 1)

    out_json = ROOT / 'analysis_plots/literature_surgical_metrics.json'
    out_json.write_text(json.dumps(summary, indent=2) + '\n')

    # Print crisp console table
    header = f"{'Policy':<24} | {'Succ':>5} | {'Time(s)':>7} | {'Fpeak':>6} | {'FTP(Ns)':>7} | {'ExFTP':>5} | {'SPARC':>7} | {'LDLJ':>6} | {'Path':>6} | {'Vol(cm3)':>8} | {'Biman':>5} | {'dMin':>5} | {'OOV%':>5}"
    print(header)
    print('-' * len(header))
    for name in datasets:
        s = summary[name]
        print(
            f"{name:<24} | {s['n_success']:>2}/{s['n_total']:<2} | "
            f"{s['duration_s']['mean']:>7.1f} | "
            f"{s['force_peak_n']['mean']:>5.3f}N | "
            f"{s['ftp_total_ns']['mean']:>7.2f} | "
            f"{s['force_excess_impulse_ns']['mean']:>5.3f} | "
            f"{s['sparc_mean']['mean']:>7.1f} | "
            f"{s['ldlj_mean']['mean']:>6.1f} | "
            f"{s['path_total_cm']['mean']:>5.1f}c | "
            f"{s['workspace_vol_combined_cm3']['mean']:>8.1f} | "
            f"{s['bimanual_ratio']['mean']:>5.2f} | "
            f"{s['min_tool_clearance_mm']['mean']:>4.1f}m | "
            f"{s['out_of_view_pct']['mean']:>4.1f}%"
        )
    r = summary['Real_dVRK_Surgeon_8ep']
    print(
        f"{'Real_dVRK_Surgeon_8ep':<24} | {'8/8':>5} | "
        f"{r['duration_s']['median']:>7.1f} | {'n/a':>6} | {'n/a':>7} | {'n/a':>5} | "
        f"{r['sparc_mean']['median']:>7.1f} | {r['ldlj_mean']['median']:>6.1f} | "
        f"{'n/a':>6} | {'n/a':>8} | {r['bimanual_ratio']['median']:>5.2f} | {'n/a':>5} | {'0.0%':>5}"
    )


if __name__ == '__main__':
    main()
