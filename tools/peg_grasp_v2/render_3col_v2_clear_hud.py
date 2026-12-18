#!/usr/bin/env python3
"""Render upgraded 3-column comparison MP4 where ALL 3 columns come from live Isaac inference on the exact
same reset, ALL 3 columns show 3D->2D color-coded force trails, and the HUD uses clear, intuitive labels:
  - Top column headers (method name + key trait)
  - Visual Task Progress bar (0-100%) with human-readable surgical phase
  - Live Gripper Force (N) chart with labeled 0.38 N safety limit + Peak Force badge
  - Live Motion Roughness chart (lower = smoother) + Average Roughness badge
  - Does NOT modify paper/.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _force_to_bgr(f_val):
    """Intuitive surgical force colormap (BGR):
      < 0.28 N  : Bright Emerald Green (gentle)
      0.28-0.38 : Green -> Yellow (moderate)
      0.38-0.55 : Yellow -> Orange -> Red (high force!)
    """
    f = float(f_val)
    if f <= 0.28:
        return (85, 225, 75)
    if f <= 0.38:
        u = (f - 0.28) / 0.10
        return (int(85 * (1 - u)), 225, int(75 + 175 * u))  # Green -> Yellow
    u = float(np.clip((f - 0.38) / 0.18, 0.0, 1.0))
    return (25, int(225 * (1 - 0.85 * u)), 250)  # Yellow -> Red


def _project_world_to_pixel(pt_xyz, width, height, eye=(0.025, 0.32, 0.25), target=(0.025, 0.0, 0.035), fov_x_deg=56.0):
    eye = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = np.asarray(pt_xyz, dtype=np.float64) - eye
    zc = float(np.dot(rel, fwd))
    if zc <= 1e-4:
        return None
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, up))
    fx = (width * 0.5) / np.tan(np.deg2rad(fov_x_deg * 0.5))
    u = int(round(width * 0.5 + fx * (xc / zc)))
    v = int(round(height * 0.5 - fx * (yc / zc)))
    return (u, v)


def _infer_phase_and_pct(trace, k, total_steps, is_done):
    """Estimate clean human-readable surgical phase and progress percentage [0..100] from 100 Hz physics."""
    if is_done:
        return 'COMPLETED', 100
    peg = trace['peg'][:k + 1]
    f0 = trace['f0_max'][:k + 1]
    f1 = trace['f1_max'][:k + 1]
    pct = int(np.clip(round(100.0 * k / max(total_steps - 1, 1)), 0, 99))
    peg_z = float(peg[-1, 2])
    peg_x = float(peg[-1, 0])
    had_f0 = bool(np.any(f0 > 0.12))
    had_f1 = bool(np.any(f1 > 0.12))
    if not had_f0:
        return '1. Approach & Grasp (PSM1)', min(pct, 25)
    if not had_f1:
        if peg_z > 0.038:
            return '2. Lift & Carry to Center', max(25, min(pct, 52))
        return '1. Grasping Peg (PSM1)', max(15, min(pct, 30))
    if peg_x > 0.025 and peg_z < 0.035:
        return '4. Target Placement & Release', max(80, pct)
    if float(f0[-1]) > 0.05 and float(f1[-1]) > 0.05:
        return '3. Mid-Air Handover (PSM1->PSM2)', max(48, min(pct, 75))
    return '4. Carrying to Target Post (PSM2)', max(65, min(pct, 92))


def _draw_col_header(w, title, subtitle, accent_bgr):
    hdr = np.full((46, w, 3), 22, dtype=np.uint8)
    cv2.rectangle(hdr, (0, 0), (w, 4), accent_bgr, -1)
    cv2.putText(hdr, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (248, 248, 248), 2, cv2.LINE_AA)
    cv2.putText(hdr, subtitle, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (185, 195, 205), 1, cv2.LINE_AA)
    return hdr


def _draw_clear_bottom_hud(w, trace, step_idx, total_steps, is_done, done_time_s, accent_bgr):
    hud_h = 172
    hud = np.full((hud_h, w, 3), 20, dtype=np.uint8)
    cv2.line(hud, (0, 0), (w, 0), (75, 75, 75), 1)

    T = max(len(trace['f0_max']) - 1, 1)
    k = min(max(step_idx, 1), T - 1)
    f_all = np.maximum(trace['f0_max'][:k + 1], trace['f1_max'][:k + 1])
    f_now = float(f_all[-1])
    f_peak = float(f_all.max())

    cmd = trace['motor_cmd'][:k + 1]
    pose_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    du = np.linalg.norm(np.diff(cmd[:, pose_idx], axis=0), axis=1) if k >= 2 else np.zeros(1)
    du_rms = float(np.sqrt(np.mean(du ** 2)))

    # Cumulative dual-arm path length (cm)
    p0 = float(np.linalg.norm(np.diff(trace['tip0'][:k + 1], axis=0), axis=1).sum()) if k >= 2 else 0.0
    p1 = float(np.linalg.norm(np.diff(trace['tip1'][:k + 1], axis=0), axis=1).sum()) if k >= 2 else 0.0
    path_cm = (p0 + p1) * 100.0

    # --- Row 1: Intuitive Task Progress Bar + Human-Readable Phase ---
    phase_txt, pct = _infer_phase_and_pct(trace, k, total_steps, is_done)
    bar_x, bar_y, bar_w, bar_h = 12, 10, w - 24, 18
    cv2.rectangle(hud, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (48, 48, 52), -1)
    fill_w = int(round(bar_w * pct / 100.0))
    bar_col = (85, 225, 115) if is_done else accent_bgr
    if fill_w > 0:
        cv2.rectangle(hud, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_col, -1)
    cv2.rectangle(hud, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (100, 100, 105), 1)
    status_line = f"DONE in {done_time_s:.1f}s (100%)" if is_done else f"{phase_txt}  ({pct}%)"
    cv2.putText(hud, status_line, (bar_x + 8, bar_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                (15, 15, 15) if pct > 45 else (240, 240, 240), 1, cv2.LINE_AA)

    # --- Row 2: Two Clear Side-by-Side Sparklines (Force & Motion Roughness) ---
    pad = 12
    cw = (w - 3 * pad) // 2
    cy0, ch = 54, 82

    def draw_chart(x0, vals, ymax, line_col, title_l, badge_r, badge_col, thresh=None, thresh_lbl=None):
        cv2.putText(hud, title_l, (x0, cy0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 235), 1, cv2.LINE_AA)
        (bw_t, _), _ = cv2.getTextSize(badge_r, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(hud, badge_r, (x0 + cw - bw_t, cy0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, badge_col, 1, cv2.LINE_AA)
        cv2.rectangle(hud, (x0, cy0), (x0 + cw, cy0 + ch), (34, 34, 38), -1)
        cv2.rectangle(hud, (x0, cy0), (x0 + cw, cy0 + ch), (72, 72, 78), 1)
        if thresh is not None:
            yt = cy0 + ch - int(np.clip(thresh / ymax, 0.0, 1.0) * ch)
            for xx in range(x0 + 2, x0 + cw - 2, 8):
                cv2.line(hud, (xx, yt), (min(xx + 4, x0 + cw - 2), yt), (70, 95, 245), 1)
            if thresh_lbl:
                cv2.putText(hud, thresh_lbl, (x0 + 4, max(cy0 + 11, yt - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (115, 135, 250), 1, cv2.LINE_AA)
        if len(vals) >= 2:
            xs = np.linspace(x0 + 2, x0 + cw - 2, min(len(vals), cw)).round().astype(int)
            idx = np.linspace(0, len(vals) - 1, len(xs)).round().astype(int)
            ys = cy0 + ch - (np.clip(vals[idx] / ymax, 0.0, 1.0) * (ch - 6)).astype(int) - 3
            pts = np.stack((xs, ys), axis=1).reshape(-1, 1, 2)
            cv2.polylines(hud, [pts], False, line_col, 2, cv2.LINE_AA)

    f_badge_col = (85, 235, 120) if f_peak <= 0.33 else ((80, 225, 245) if f_peak <= 0.42 else (85, 105, 250))
    draw_chart(
        pad, f_all, 0.65, (95, 230, 135),
        f'Grip Force: {f_now:.2f} N', f'Peak: {f_peak:.2f} N', f_badge_col,
        thresh=0.38, thresh_lbl='0.38N safe limit',
    )

    r_badge_col = (85, 235, 120) if du_rms <= 0.032 else ((80, 225, 245) if du_rms <= 0.052 else (130, 150, 250))
    draw_chart(
        2 * pad + cw, du, 0.35, (230, 145, 245),
        'Motion Roughness (low=smooth)', f'RMS: {du_rms:.3f}', r_badge_col,
    )

    # --- Row 3: Clean Summary Footer ---
    t_show = done_time_s if is_done else (k / 100.0)
    footer = f"Elapsed: {t_show:4.1f} s   |   Peak Force: {f_peak:.2f} N   |   Roughness: {du_rms:.3f}   |   Tip Path: {path_cm:.0f} cm"
    cv2.putText(hud, footer, (12, hud_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (205, 210, 220), 1, cv2.LINE_AA)
    return hud


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc-video', type=Path, required=True)
    p.add_argument('--bc-trace', type=Path, required=True)
    p.add_argument('--xirl-video', type=Path, required=True)
    p.add_argument('--xirl-trace', type=Path, required=True)
    p.add_argument('--ft-video', type=Path, required=True)
    p.add_argument('--ft-trace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()

    if a.output.exists():
        raise FileExistsError(f'Refusing to overwrite existing video: {a.output}')

    panels = [
        dict(
            video=a.bc_video, trace=np.load(a.bc_trace),
            title='1. Baseline BC (Imitation Only)',
            subtitle='Slow (~64s) | High grip force | Fixed pairs only',
            accent=(170, 175, 190),
        ),
        dict(
            video=a.xirl_video, trace=np.load(a.xirl_trace),
            title='2. Real-Video XIRL/TCC (Stage-2)',
            subtitle='Fast (~35s, -45%) | Generalizes across board',
            accent=(140, 215, 90),
        ),
        dict(
            video=a.ft_video, trace=np.load(a.ft_trace),
            title='3. Expert-Safe Fine-Tuned v2 (Stage-3)',
            subtitle='Fast | Gentle Grip (<0.33N) | Silky-Smooth Motion',
            accent=(235, 150, 120),
        ),
    ]

    pw, ph, fps = 640, 360, 25
    frames_lists = []
    for cfg in panels:
        cap = cv2.VideoCapture(str(cfg['video']))
        fs = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fs.append(cv2.resize(fr, (pw, ph), interpolation=cv2.INTER_AREA))
        cap.release()
        if not fs:
            raise RuntimeError(f'Empty video: {cfg["video"]}')
        cfg['done_time_s'] = len(fs) / float(fps)
        cfg['total_steps'] = max(len(cfg['trace']['f0_max']) - 1, 1)
        frames_lists.append(fs)

    max_len = max(len(fs) for fs in frames_lists)
    out_w = pw * 3
    top_h = 46
    col_hdr_h = 46
    hud_h = 172
    out_h = top_h + col_hdr_h + ph + hud_h

    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = a.output.with_suffix('.tmp.mp4')
    writer = cv2.VideoWriter(str(tmp_raw), cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h))

    for f_idx in range(max_len):
        t_sec = f_idx / float(fps)
        # Global top bar with intuitive title + color swatches
        top = np.full((top_h, out_w, 3), 14, dtype=np.uint8)
        cv2.putText(
            top,
            f'Dual-PSM Peg Transfer Comparison (L5 -> R2, Identical Reset)   |   Clock: {t_sec:5.1f} s',
            (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (248, 248, 248), 2, cv2.LINE_AA,
        )
        # Color legend with real colored rectangles
        lx = out_w - 640
        cv2.putText(top, 'Tip Trail Force:', (lx, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 215, 225), 1, cv2.LINE_AA)
        swatches = [
            ((85, 225, 75), 'Gentle (<0.28N)'),
            ((20, 225, 245), 'Moderate (0.35N)'),
            ((25, 45, 250), 'High (>0.48N)'),
        ]
        cx = lx + 145
        for col, txt in swatches:
            cv2.rectangle(top, (cx, 16), (cx + 14, 30), col, -1)
            cv2.putText(top, txt, (cx + 20, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 235), 1, cv2.LINE_AA)
            cx += 165

        cols = []
        for p_i, cfg in enumerate(panels):
            fs = frames_lists[p_i]
            is_done = f_idx >= (len(fs) - 1)
            fr = fs[min(f_idx, len(fs) - 1)].copy()
            tr = cfg['trace']
            t_lim = max(len(tr['f0_max']) - 2, 0)
            step_idx = t_lim if is_done else min(f_idx * 4, t_lim)

            if step_idx > 2:
                f_all = np.maximum(tr['f0_max'], tr['f1_max'])
                for tip_key in ('tip0', 'tip1'):
                    pts = []
                    for s in range(0, step_idx, 5):
                        uv = _project_world_to_pixel(tr[tip_key][s], pw, ph)
                        if uv is not None and 0 <= uv[0] < pw and 0 <= uv[1] < ph:
                            pts.append((uv, float(f_all[s])))
                    for pa, pb in zip(pts[:-1], pts[1:]):
                        if abs(pa[0][0] - pb[0][0]) + abs(pa[0][1] - pb[0][1]) < 75:
                            cv2.line(fr, pa[0], pb[0], _force_to_bgr(pb[1]), 2, cv2.LINE_AA)

            if is_done:
                overlay = fr.copy()
                cv2.rectangle(overlay, (14, 14), (pw - 14, 52), (24, 100, 44), -1)
                fr = cv2.addWeighted(overlay, 0.82, fr, 0.18, 0)
                f_pk = float(np.maximum(tr['f0_max'][:t_lim + 1], tr['f1_max'][:t_lim + 1]).max())
                badge = f"COMPLETED in {cfg['done_time_s']:.1f}s  |  Peak Force: {f_pk:.2f} N"
                cv2.putText(fr, badge, (24, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (242, 255, 242), 2, cv2.LINE_AA)

            hdr = _draw_col_header(pw, cfg['title'], cfg['subtitle'], cfg['accent'])
            hud = _draw_clear_bottom_hud(pw, tr, step_idx, cfg['total_steps'], is_done, cfg['done_time_s'], cfg['accent'])
            col = np.vstack((hdr, fr, hud))
            if p_i > 0:
                cv2.line(col, (0, 0), (0, col.shape[0]), (95, 95, 95), 2)
            cols.append(col)
        writer.write(np.vstack((top, np.hstack(cols))))
    writer.release()

    subprocess.check_call([
        'ffmpeg', '-y', '-v', 'error', '-i', str(tmp_raw),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', str(a.output),
    ])
    tmp_raw.unlink(missing_ok=True)
    subprocess.check_call(['ffmpeg', '-v', 'error', '-i', str(a.output), '-f', 'null', '-'])

    meta = dict(
        video_path=str(a.output.resolve()),
        video_sha256=sha256_file(a.output),
        width=out_w,
        height=out_h,
        fps=fps,
        frames=max_len,
        duration_s=round(max_len / float(fps), 2),
        decoded_full_video=True,
        all_three_columns_live_isaac_trails=True,
        panel1_bc_video=str(a.bc_video.resolve()),
        panel1_bc_sha256=sha256_file(a.bc_video),
        panel2_xirl_video=str(a.xirl_video.resolve()),
        panel2_xirl_sha256=sha256_file(a.xirl_video),
        panel3_ft_v2_video=str(a.ft_video.resolve()),
        panel3_ft_v2_sha256=sha256_file(a.ft_video),
    )
    meta_path = a.output.with_name(a.output.stem + '_metadata.json')
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    print('Rendered upgraded 3-col v2 video ->', a.output, 'SHA256:', meta['video_sha256'])


if __name__ == '__main__':
    main()
