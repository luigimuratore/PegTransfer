#!/usr/bin/env python3
"""Render a synchronized 3-column comparison video:
   1. Baseline BC Specialist (RLclassic.mp4, ~65s)
   2. Stage-2 Real Visual XIRL/TCC (~35.2s, force trails + live HUD)
   3. Stage-3 Expert-Safe FT (~35.4s, force trails + live HUD, smooth dU)

Does NOT modify any file under paper/. Writes a new MP4 + SHA256 metadata JSON.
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


def _force_to_bgr(f_val, f_safe=0.38, f_lim=0.80):
    ratio = float(np.clip((f_val - 0.10) / max(f_lim - 0.10, 1e-4), 0.0, 1.0))
    if ratio < 0.5:
        u = ratio * 2.0
        return (int(50 * (1 - u)), 220, int(240 * u))
    u = (ratio - 0.5) * 2.0
    return (30, int(220 * (1 - u)), 245)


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


def _draw_hud(panel, trace, step_idx, title, status_text, completed_banner=None, bc_note=None, f_safe=0.38):
    h, w = panel.shape[:2]
    if completed_banner is not None:
        # Clean translucent green banner on the top of the video frame once completed
        overlay = panel.copy()
        cv2.rectangle(overlay, (14, 14), (w - 14, 52), (24, 95, 42), -1)
        panel = cv2.addWeighted(overlay, 0.80, panel, 0.20, 0)
        cv2.putText(panel, completed_banner, (24, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 255, 240), 2, cv2.LINE_AA)

    hud_h = 138
    hud = np.full((hud_h, w, 3), 24, dtype=np.uint8)
    cv2.line(hud, (0, 0), (w, 0), (80, 80, 80), 1)
    cv2.putText(hud, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    st_col = (140, 210, 255) if trace is None else (115, 240, 155)
    cv2.putText(hud, status_text, (max(10, w - tw - 10), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, st_col, 1, cv2.LINE_AA)

    if trace is None:
        lines = bc_note or [
            'Baseline BC Specialist (3 neural networks, 12/12 known pairs)',
            'Completes L5->R2 in ~64.9s | Fails zero-shot unseen pairs (0/12)',
            'Compare execution speed: XIRL & Stage-3 finish ~45% faster (~35s)',
        ]
        for j, ln in enumerate(lines):
            col = (225, 225, 235) if j < 2 else (130, 235, 175)
            cv2.putText(hud, ln, (12, 56 + j * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc-video', type=Path, required=True)
    p.add_argument('--xirl-video', type=Path, required=True)
    p.add_argument('--xirl-trace', type=Path, required=True)
    p.add_argument('--ft-video', type=Path, required=True)
    p.add_argument('--ft-trace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()

    if a.output.exists():
        raise FileExistsError(f'Refusing to overwrite existing video: {a.output}')

    panels = [
        dict(video=a.bc_video, trace=None, title='1. Baseline BC Specialist', status='64.9s | 0/12 unseen', done_msg='COMPLETED at 64.9s (Baseline BC)'),
        dict(video=a.xirl_video, trace=np.load(a.xirl_trace), title='2. Stage-2 Real Visual XIRL/TCC', status='35.2s (-45%) | 11/12', done_msg='COMPLETED at 35.2s (45% faster than BC!)'),
        dict(video=a.ft_video, trace=np.load(a.ft_trace), title='3. Stage-3 Expert-Safe FT', status='35.4s | 0/48 Fail | Smooth', done_msg='COMPLETED at 35.4s (Fmax 0.37N, Smooth dU)'),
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
        frames_lists.append(fs)

    max_len = max(len(fs) for fs in frames_lists)
    out_w = pw * 3
    header_h = 34
    out_h = header_h + ph + 138
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = a.output.with_suffix('.tmp.mp4')
    writer = cv2.VideoWriter(str(tmp_raw), cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h))

    for f_idx in range(max_len):
        t_sec = f_idx / float(fps)
        header = np.full((header_h, out_w, 3), 18, dtype=np.uint8)
        cv2.putText(header, f'Baseline BC vs. Stage-2 Real Visual XIRL/TCC vs. Stage-3 Expert-Safe FT  |  t = {t_sec:5.2f} s',
                    (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(header, 'Force Trail: Green <0.38N  |  Yellow ~0.45N  |  Red >0.80N',
                    (out_w - 495, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 230, 180), 1, cv2.LINE_AA)

        cols = []
        for p_i, cfg in enumerate(panels):
            fs = frames_lists[p_i]
            is_done = f_idx >= (len(fs) - 1)
            fr = fs[min(f_idx, len(fs) - 1)].copy()
            tr = cfg['trace']
            t_lim = max(len(tr['f0_max']) - 2, 0) if tr is not None else 0
            step_idx = min(f_idx * 4, t_lim) if tr is not None else 0
            if tr is not None and step_idx > 2:
                f_all = np.maximum(tr['f0_max'], tr['f1_max'])
                for tip_key in ('tip0', 'tip1'):
                    pts = []
                    for s in range(0, step_idx, 6):
                        uv = _project_world_to_pixel(tr[tip_key][s], pw, ph)
                        if uv is not None and 0 <= uv[0] < pw and 0 <= uv[1] < ph:
                            pts.append((uv, float(f_all[s])))
                    for pa, pb in zip(pts[:-1], pts[1:]):
                        if abs(pa[0][0] - pb[0][0]) + abs(pa[0][1] - pb[0][1]) < 80:
                            cv2.line(fr, pa[0], pb[0], _force_to_bgr(pb[1]), 2, cv2.LINE_AA)
            done_banner = cfg['done_msg'] if is_done else None
            col = _draw_hud(fr, tr, step_idx, cfg['title'], cfg['status'], completed_banner=done_banner)
            if p_i > 0:
                cv2.line(col, (0, 0), (0, col.shape[0]), (90, 90, 90), 2)
            cols.append(col)
        writer.write(np.vstack((header, np.hstack(cols))))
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
        panel1_bc_video=str(a.bc_video.resolve()),
        panel1_bc_sha256=sha256_file(a.bc_video),
        panel2_xirl_video=str(a.xirl_video.resolve()),
        panel2_xirl_sha256=sha256_file(a.xirl_video),
        panel3_ft_video=str(a.ft_video.resolve()),
        panel3_ft_sha256=sha256_file(a.ft_video),
    )
    meta_path = a.output.with_name(a.output.stem + '_metadata.json')
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    print('Rendered BC vs XIRL vs Expert-Safe 3-col video ->', a.output, 'SHA256:', meta['video_sha256'])


if __name__ == '__main__':
    main()
