#!/usr/bin/env python3
"""Render a synchronized multi-column comparison MP4 with color-coded force/jerk motion trails and live mini-HUD."""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _force_to_bgr(f_val, f_safe=0.38, f_lim=0.80):
    """Green (< f_safe) -> Yellow -> Red (> f_lim) color map in BGR."""
    ratio = float(np.clip((f_val - 0.10) / max(f_lim - 0.10, 1e-4), 0.0, 1.0))
    if ratio < 0.5:
        u = ratio * 2.0
        return (int(50 * (1 - u)), int(220), int(240 * u))  # Green -> Yellow
    u = (ratio - 0.5) * 2.0
    return (30, int(220 * (1 - u)), 245)  # Yellow -> Red


def _project_world_to_pixel(pt_xyz, width, height, eye=(0.025, 0.32, 0.25), target=(0.025, 0.0, 0.035), fov_x_deg=44.0):
    """Approximate pinhole projection matching Isaac frontal camera (FRONT_EYE -> FRONT_TARGET) for motion trails."""
    eye = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - eye
    fwd = fwd / np.linalg.norm(fwd)
    up_w = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_w)
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)

    rel = np.asarray(pt_xyz, dtype=np.float64) - eye
    zc = float(np.dot(rel, fwd))
    if zc <= 1e-4:
        return None
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, up))
    fx = (width * 0.5) / np.tan(np.deg2rad(fov_x_deg * 0.5))
    fy = fx
    u = int(round(width * 0.5 + fx * (xc / zc)))
    v = int(round(height * 0.5 - fy * (yc / zc)))
    return (u, v)


def _draw_mini_hud(panel, trace, step_idx, title, status_text, f_safe=0.38, is_fail=False):
    """Append a crisp 138px dark HUD strip at the bottom of a panel showing phi(t), F(t), and command smoothness."""
    h, w = panel.shape[:2]
    hud_h = 138
    hud = np.full((hud_h, w, 3), 24, dtype=np.uint8)
    cv2.line(hud, (0, 0), (w, 0), (80, 80, 80), 1)
    cv2.putText(hud, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
    st_col = (95, 110, 245) if is_fail else (115, 240, 155)
    (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    cv2.putText(hud, status_text, (max(10, w - tw - 10), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, st_col, 1, cv2.LINE_AA)

    if trace is None:
        cv2.putText(hud, 'Diagnosis: High-res PSM2 shafts yield phi=0.631 with zero peg grasp',
                    (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 175, 245), 1, cv2.LINE_AA)
        cv2.putText(hud, 'GRASP_0 = 0 | Empty-arm visual reward hacking (trimmed to 36s)',
                    (12, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 195, 210), 1, cv2.LINE_AA)
        return np.vstack((panel, hud))

    T = max(len(trace['f0_max']) - 1, 1)
    k = min(max(step_idx, 1), T - 1)
    f_all = np.maximum(trace['f0_max'][:k + 1], trace['f1_max'][:k + 1])
    phi = trace['phi'][:k + 1]
    cmd = trace['motor_cmd'][:k + 1]
    pose_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    du = np.linalg.norm(np.diff(cmd[:, pose_idx], axis=0), axis=1) if k >= 2 else np.zeros(1)

    def draw_spark(x0, y0, pw, ph, vals, ymax, color, label, thresh=None):
        cv2.rectangle(hud, (x0, y0), (x0 + pw, y0 + ph), (60, 60, 60), 1)
        if thresh is not None:
            yt = y0 + ph - int(np.clip(thresh / ymax, 0, 1) * ph)
            cv2.line(hud, (x0, yt), (x0 + pw, yt), (70, 90, 235), 1)
        if len(vals) >= 2:
            xs = np.linspace(x0 + 2, x0 + pw - 2, min(len(vals), pw)).round().astype(int)
            idx = np.linspace(0, len(vals) - 1, len(xs)).round().astype(int)
            ys = y0 + ph - (np.clip(vals[idx] / ymax, 0, 1) * (ph - 4)).astype(int) - 2
            pts = np.stack((xs, ys), axis=1).reshape(-1, 1, 2)
            cv2.polylines(hud, [pts], False, color, 2, cv2.LINE_AA)
        cv2.putText(hud, f'{label}: {float(vals[-1]):.2f}', (x0 + 4, y0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)

    pad = 10
    bw = (w - 4 * pad) // 3
    draw_spark(pad, 48, bw, 76, phi, 1.05, (235, 190, 60), 'phi_XIRL')
    draw_spark(2 * pad + bw, 48, bw, 76, f_all, 0.85, (90, 225, 130), 'Force(N)', thresh=f_safe)
    draw_spark(3 * pad + 2 * bw, 48, bw, 76, du, 0.50, (220, 140, 240), 'dU(smooth)')
    return np.vstack((panel, hud))


def render_split_comparison(panels_cfg, output_mp4, panel_w=640, panel_h=360, fps=25, max_seconds=None, fov_x_deg=56.0):
    """panels_cfg: list of dicts {video, trace_npz, title, status}."""
    caps = [cv2.VideoCapture(str(c['video'])) for c in panels_cfg]
    traces = [np.load(c['trace_npz']) if c.get('trace_npz') and Path(c['trace_npz']).is_file() else None for c in panels_cfg]
    max_frames_cap = int(round(max_seconds * fps)) if max_seconds is not None else None
    frames_lists = []
    for cap in caps:
        fs = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fs.append(cv2.resize(fr, (panel_w, panel_h), interpolation=cv2.INTER_AREA))
            if max_frames_cap is not None and len(fs) >= max_frames_cap:
                break
        cap.release()
        frames_lists.append(fs)

    max_len = max(len(fs) for fs in frames_lists)
    if max_frames_cap is not None:
        max_len = min(max_len, max_frames_cap)
    out_w = panel_w * len(panels_cfg)
    header_h = 34
    out_h = header_h + panel_h + 138
    tmp_raw = Path(output_mp4).with_suffix('.tmp.mp4')
    writer = cv2.VideoWriter(str(tmp_raw), cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h))

    for f_idx in range(max_len):
        t_sec = f_idx / float(fps)
        header = np.full((header_h, out_w, 3), 18, dtype=np.uint8)
        cv2.putText(header, f'Real-to-Sim Visual XIRL/TCC & Expert-Safe Fine-Tuning Comparison  |  t = {t_sec:5.2f} s',
                    (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(header, 'Force Trail: Green <0.38N  |  Yellow ~0.45N  |  Red >0.80N',
                    (out_w - 495, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 230, 180), 1, cv2.LINE_AA)
        cols = []
        for p_i, cfg in enumerate(panels_cfg):
            fs = frames_lists[p_i]
            fr = fs[min(f_idx, len(fs) - 1)].copy()
            tr = traces[p_i]
            t_lim = max(len(tr['f0_max']) - 2, 0) if tr is not None else 0
            step_idx = min(f_idx * 4, t_lim) if tr is not None else 0
            if tr is not None and step_idx > 2:
                f_all = np.maximum(tr['f0_max'], tr['f1_max'])
                for tip_key in ('tip0', 'tip1'):
                    pts = []
                    for s in range(0, step_idx, 6):
                        uv = _project_world_to_pixel(tr[tip_key][s], panel_w, panel_h, fov_x_deg=fov_x_deg)
                        if uv is not None and 0 <= uv[0] < panel_w and 0 <= uv[1] < panel_h:
                            pts.append((uv, float(f_all[s])))
                    for a, b in zip(pts[:-1], pts[1:]):
                        if abs(a[0][0] - b[0][0]) + abs(a[0][1] - b[0][1]) < 80:
                            cv2.line(fr, a[0], b[0], _force_to_bgr(b[1]), 2, cv2.LINE_AA)
            is_fail = ('0/12' in cfg['status'] or 'Hack' in cfg['title'])
            col = _draw_mini_hud(fr, tr, step_idx, cfg['title'], cfg['status'], is_fail=is_fail)
            if p_i > 0:
                cv2.line(col, (0, 0), (0, col.shape[0]), (90, 90, 90), 2)
            cols.append(col)
        frame_full = np.vstack((header, np.hstack(cols)))
        writer.write(frame_full)
    writer.release()

    subprocess.check_call([
        'ffmpeg', '-y', '-v', 'error', '-i', str(tmp_raw),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(output_mp4),
    ])
    tmp_raw.unlink(missing_ok=True)
    print('Rendered split-screen comparison video ->', output_mp4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-seconds', type=float, default=None)
    p.add_argument('--fov-x-deg', type=float, default=56.0)
    p.add_argument('--panel', action='append', nargs=4, metavar=('VIDEO', 'TRACE_NPZ', 'TITLE', 'STATUS'), required=True)
    a = p.parse_args()
    cfgs = [dict(video=v, trace_npz=(None if t == 'none' else t), title=ti, status=st) for v, t, ti, st in a.panel]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    render_split_comparison(cfgs, a.output, max_seconds=a.max_seconds, fov_x_deg=a.fov_x_deg)


if __name__ == '__main__':
    main()
