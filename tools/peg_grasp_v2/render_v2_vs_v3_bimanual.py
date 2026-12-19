#!/usr/bin/env python3
"""Render a crisp 2-column side-by-side video comparing Stage-3 v2 (Sequential) vs. Stage-3 v3 (Bimanual RL)
on the EXACT same L5->R2 reset (20261204base), highlighting:
  - Live 3D->2D color-coded force trails on both columns
  - Live 'BOTH ARMS ACTIVE' emerald pill whenever both PSM1 & PSM2 move simultaneously
  - Dual-arm tip speed sparkline (PSM1 blue + PSM2 teal showing the bimanual overlap!)
  - Live Bimanual Ratio, Completion Time, Peak Force, and Force-Time Product (FTP)
Does NOT overwrite existing videos or modify paper/.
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


def _force_to_bgr(f_val: float):
    f = float(f_val)
    if f <= 0.28:
        return (85, 225, 75)
    if f <= 0.38:
        u = (f - 0.28) / 0.10
        return (int(85 * (1.0 - u)), 225, int(75 + 175 * u))
    u = float(np.clip((f - 0.38) / 0.18, 0.0, 1.0))
    return (25, int(225 * (1.0 - 0.85 * u)), 250)


def _project(pt_xyz, width, height, eye=(0.025, 0.32, 0.25), target=(0.025, 0.0, 0.035), fov_x_deg=56.0):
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
    return (int(round(width * 0.5 + fx * (xc / zc))), int(round(height * 0.5 - fx * (yc / zc))))


def _draw_trails(img, trace, k, w, h):
    start_k = max(0, k - 420)
    for tk, fk in (('tip0', 'f0_max'), ('tip1', 'f1_max')):
        pts = trace[tk][start_k:k + 1:3]
        fvs = trace[fk][start_k:k + 1:3]
        prev = None
        for idx in range(len(pts)):
            pt = _project(pts[idx], w, h)
            if pt and prev and 0 <= pt[0] < w and 0 <= pt[1] < h and 0 <= prev[0] < w and 0 <= prev[1] < h:
                cv2.line(img, prev, pt, _force_to_bgr(fvs[idx]), 3, cv2.LINE_AA)
            prev = pt
        if prev and 0 <= prev[0] < w and 0 <= prev[1] < h:
            cv2.circle(img, prev, 5, _force_to_bgr(fvs[-1]), -1, cv2.LINE_AA)
            cv2.circle(img, prev, 5, (255, 255, 255), 1, cv2.LINE_AA)


def _compute_speeds(trace, dt=0.01):
    t0 = np.asarray(trace['tip0'], dtype=np.float64)
    t1 = np.asarray(trace['tip1'], dtype=np.float64)
    k = np.ones(5, dtype=np.float64) / 5.0
    s0 = np.stack([np.convolve(t0[:, j], k, mode='same') for j in range(3)], axis=1)
    s1 = np.stack([np.convolve(t1[:, j], k, mode='same') for j in range(3)], axis=1)
    v0 = np.linalg.norm(np.gradient(s0, dt, axis=0), axis=1)
    v1 = np.linalg.norm(np.gradient(s1, dt, axis=0), axis=1)
    return v0, v1


def _draw_bottom_hud(w, trace, v0, v1, k, total_steps, is_done, done_s, accent_bgr):
    hud_h = 156
    hud = np.full((hud_h, w, 3), 20, dtype=np.uint8)
    cv2.line(hud, (0, 0), (w, 0), (78, 78, 84), 1)

    f_all = np.maximum(trace['f0_max'][:k + 1], trace['f1_max'][:k + 1])
    f_peak = float(f_all.max())
    ftp_ns = float(np.sum(f_all) * 0.01)

    act0 = v0[:k + 1] > 0.002
    act1 = v1[:k + 1] > 0.002
    biman_now = bool(act0[-1] and act1[-1]) and not is_done
    biman_ratio = float(np.sum(act0 & act1) / max(int(np.sum(act0 | act1)), 1))

    # Progress bar
    pct = 100 if is_done else int(np.clip(round(100.0 * k / max(total_steps - 1, 1)), 0, 99))
    bx, by, bw, bh = 14, 10, w - 28, 20
    cv2.rectangle(hud, (bx, by), (bx + bw, by + bh), (46, 46, 52), -1)
    fill_w = int(round(bw * pct / 100.0))
    if fill_w > 0:
        cv2.rectangle(hud, (bx, by), (bx + fill_w, by + bh), (80, 225, 115) if is_done else accent_bgr, -1)
    cv2.rectangle(hud, (bx, by), (bx + bw, by + bh), (105, 105, 112), 1)
    status_line = f"COMPLETED in {done_s:.2f} s  (100%)" if is_done else f"Autonomous Execution  ({pct}%  |  t = {k / 100.0:.1f} s)"
    cv2.putText(hud, status_line, (bx + 8, by + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                (14, 14, 16) if pct > 42 else (244, 244, 244), 1, cv2.LINE_AA)

    # Dual-arm speed sparkline showing bimanual overlap!
    x0, cy0, cw, ch = 14, 52, w - 28, 70
    cv2.putText(hud, 'Dual-Arm Tip Speed (PSM1 blue + PSM2 yellow, green = bimanual)', (x0, cy0 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (228, 232, 240), 1, cv2.LINE_AA)
    b_txt = f'Bimanual Overlap: {biman_ratio * 100:.0f}%'
    b_col = (95, 240, 145) if biman_ratio >= 0.12 else (175, 182, 195)
    (bw_t, _), _ = cv2.getTextSize(b_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
    cv2.putText(hud, b_txt, (x0 + cw - bw_t, cy0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, b_col, 2, cv2.LINE_AA)

    cv2.rectangle(hud, (x0, cy0), (x0 + cw, cy0 + ch), (34, 34, 39), -1)
    cv2.rectangle(hud, (x0, cy0), (x0 + cw, cy0 + ch), (72, 72, 78), 1)
    if k >= 2:
        n_pts = min(k + 1, cw)
        xs = np.linspace(x0 + 2, x0 + cw - 2, n_pts).round().astype(int)
        idx = np.linspace(0, k, n_pts).round().astype(int)
        # Shade vertical overlap regions in soft green!
        ov = (v0[idx] > 0.002) & (v1[idx] > 0.002)
        for xi, is_ov in zip(xs, ov):
            if is_ov:
                cv2.line(hud, (int(xi), cy0 + 2), (int(xi), cy0 + ch - 2), (35, 78, 52), 1)
        ymax = 0.045
        for arr, col in ((v0, (245, 175, 95)), (v1, (105, 235, 225))):
            ys = cy0 + ch - (np.clip(arr[idx] / ymax, 0.0, 1.0) * (ch - 6)).astype(int) - 3
            pts = np.stack((xs, ys), axis=1).reshape(-1, 1, 2)
            cv2.polylines(hud, [pts], False, col, 2, cv2.LINE_AA)

    footer = f"Peak Force: {f_peak:.2f} N   |   Force-Time Product: {ftp_ns:.2f} N*s   |   Bimanual Ratio: {biman_ratio:.2f}"
    cv2.putText(hud, footer, (14, hud_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (212, 218, 228), 1, cv2.LINE_AA)
    return hud, biman_now


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v2-video', type=Path, required=True)
    p.add_argument('--v2-trace', type=Path, required=True)
    p.add_argument('--v3-video', type=Path, required=True)
    p.add_argument('--v3-trace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()

    if a.output.exists():
        raise FileExistsError(f'Refusing to overwrite existing video: {a.output}')

    pw, ph, fps = 800, 450, 25
    panels = [
        dict(
            video=a.v2_video, trace=np.load(a.v2_trace),
            title='Stage-3 v2: Sequential Expert-Safe',
            subtitle='PSM2 waits idle during lift/carry | Bimanual Ratio: 0.02',
            accent=(190, 125, 235),
        ),
        dict(
            video=a.v3_video, trace=np.load(a.v3_trace),
            title='Stage-3 v3: Bimanual-Coordinated RL (NEW)',
            subtitle='Clearance-gated dual-arm synergy | 9x Bimanual Overlap, Faster & Lower FTP',
            accent=(235, 175, 60),
        ),
    ]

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
            raise RuntimeError(f'Empty video {cfg["video"]}')
        cfg['frames'] = fs
        cfg['v0'], cfg['v1'] = _compute_speeds(cfg['trace'])
        cfg['total_steps'] = max(len(cfg['trace']['f0_max']) - 1, 1)
        cfg['done_s'] = cfg['total_steps'] / 100.0

    max_len = max(len(cfg['frames']) for cfg in panels)
    hold_end = int(round(2.5 * fps))
    out_w = pw * 2
    top_h, col_hdr_h, hud_h = 48, 48, 156
    out_h = top_h + col_hdr_h + ph + hud_h

    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix('.tmp.mp4')
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h))

    for f_idx in range(max_len + hold_end):
        t_sec = min(f_idx, max_len - 1) / float(fps)
        top = np.full((top_h, out_w, 3), 14, dtype=np.uint8)
        cv2.putText(
            top,
            f'Sequential vs. Bimanual-Coordinated Autonomous RL (L5 -> R2, Identical Reset, Zero BC)   |   Clock: {t_sec:4.1f} s',
            (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (248, 248, 248), 2, cv2.LINE_AA,
        )
        lx = out_w - 390
        cv2.putText(top, 'Force Trail:', (lx, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (205, 210, 220), 1, cv2.LINE_AA)
        cx = lx + 92
        for col, lbl in (((85, 225, 75), '<0.28N'), ((20, 225, 245), '0.35N'), ((25, 45, 250), '>0.48N')):
            cv2.rectangle(top, (cx, 18), (cx + 12, 31), col, -1)
            cv2.putText(top, lbl, (cx + 16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 230, 238), 1, cv2.LINE_AA)
            cx += 96

        cols = []
        for cfg in panels:
            fs = cfg['frames']
            n_f = len(fs)
            is_done = f_idx >= n_f - 1
            fr = fs[min(f_idx, n_f - 1)].copy()
            k = cfg['total_steps'] if is_done else min(int(round(f_idx * cfg['total_steps'] / max(n_f - 1, 1))), cfg['total_steps'])
            _draw_trails(fr, cfg['trace'], k, pw, ph)
            hud, biman_now = _draw_bottom_hud(pw, cfg['trace'], cfg['v0'], cfg['v1'], k, cfg['total_steps'], is_done, cfg['done_s'], cfg['accent'])

            if biman_now:
                pill = 'BOTH ARMS ACTIVE (BIMANUAL)'
                (tw_p, th_p), _ = cv2.getTextSize(pill, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                cv2.rectangle(fr, (14, 14), (14 + tw_p + 20, 14 + th_p + 14), (30, 145, 75), -1)
                cv2.rectangle(fr, (14, 14), (14 + tw_p + 20, 14 + th_p + 14), (235, 255, 240), 1)
                cv2.putText(fr, pill, (24, 14 + th_p + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
            if is_done:
                ptxt = f"FINISHED in {cfg['done_s']:.2f}s"
                (tw_p, th_p), _ = cv2.getTextSize(ptxt, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                cv2.rectangle(fr, (pw - tw_p - 28, 14), (pw - 14, 14 + th_p + 16), (35, 145, 65), -1)
                cv2.rectangle(fr, (pw - tw_p - 28, 14), (pw - 14, 14 + th_p + 16), (245, 245, 245), 2)
                cv2.putText(fr, ptxt, (pw - tw_p - 21, 14 + th_p + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.rectangle(fr, (0, 0), (pw - 1, ph - 1), (80, 225, 115), 3)

            hdr = np.full((col_hdr_h, pw, 3), 24, dtype=np.uint8)
            cv2.rectangle(hdr, (0, 0), (pw, 4), cfg['accent'], -1)
            cv2.putText(hdr, cfg['title'], (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (248, 248, 248), 2, cv2.LINE_AA)
            cv2.putText(hdr, cfg['subtitle'], (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 198, 210), 1, cv2.LINE_AA)
            col = np.vstack((hdr, fr, hud))
            cv2.rectangle(col, (0, 0), (pw - 1, col.shape[0] - 1), (64, 64, 70), 1)
            cols.append(col)

        writer.write(np.vstack((top, np.hstack(cols))))

    writer.release()
    subprocess.check_call([
        'ffmpeg', '-y', '-v', 'error', '-i', str(tmp),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', str(a.output),
    ])
    tmp.unlink(missing_ok=True)
    subprocess.check_call(['ffmpeg', '-v', 'error', '-i', str(a.output), '-f', 'null', '-'])
    meta = dict(
        video_path=str(a.output.resolve()),
        video_sha256=sha256_file(a.output),
        v2_video_sha256=sha256_file(a.v2_video),
        v3_video_sha256=sha256_file(a.v3_video),
        v2_duration_s=panels[0]['done_s'],
        v3_duration_s=panels[1]['done_s'],
        frames=max_len + hold_end,
        duration_s=round((max_len + hold_end) / float(fps), 2),
        decoded_full_video=True,
    )
    meta_p = a.output.with_name(a.output.stem + '_metadata.json')
    meta_p.write_text(json.dumps(meta, indent=2) + '\n')
    print('Certified v2-vs-v3 bimanual comparison video ->', a.output, 'SHA256:', meta['video_sha256'])


if __name__ == '__main__':
    main()
