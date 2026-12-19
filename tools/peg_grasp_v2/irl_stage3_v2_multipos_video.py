#!/usr/bin/env python3
"""Record a certified 6-episode multi-position Max-DR inference video AND a synchronized 2x3 grid showcase
from the archived Stage-3 v2 Phase-Aware Expert-Safe Visual XIRL/TCC checkpoint.

Strictly read-only with respect to archived weights and locked SIL2 sources (`bc_policy_in_loop=False`).
Captures exact EpisodeVideo frame boundaries + 100 Hz physics traces per episode, then renders:
  1) Certified 1x real-time frontal HD MP4 with 3D->2D force trails + clinician-friendly HUD
  2) Synchronized 2x3 multi-position grid MP4 (all 6 episodes running simultaneously in ~40s)
  3) Physical evaluation JSON + SHA256-linked metadata JSONs.
"""
import argparse
import builtins
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_expert_safety_finetune_v2 import (
    PhaseAwareSkillExecutor,
    SurgicalV2OptionEnv,
    load_v2_checkpoint,
    raw_to_mod_params_v2,
    summarize_traces,
)
from irl_expert_safety_metrics import compute_isaac_trace_safety_metrics
from irl_independent_experiment import REFERENCE, REPLAY, invoke_frozen_replay, set_flag_values, sha
from irl_real_visual_tcc_experiment import PerEnvCameraGrabber, ProbeFinished, RealVisualTCCEnsemble
from irl_tcc_skill_library import NUM_SKILLS, SKILL_NAMES

KNOWN_TRAIN_PAIRS = {('L5', 'R2'), ('L6', 'R1'), ('L4', 'R3')}
CORE_SOURCES = {'L4', 'L5', 'L6'}
CORE_TARGETS = {'R1', 'R2', 'R3'}


def parse_pairs(spec: str):
    out = []
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        if '->' in tok:
            src, tgt = [x.strip() for x in tok.split('->', 1)]
        elif ':' in tok:
            src, tgt = [x.strip() for x in tok.split(':', 1)]
        else:
            raise ValueError(f'Invalid pair token {tok!r}; expected SRC->TGT or SRC:TGT like L5:R1')
        out.append((src, tgt))
    if not out:
        raise ValueError('At least one pair is required')
    return out


def classify_pair(src: str, tgt: str) -> str:
    if (src, tgt) in KNOWN_TRAIN_PAIRS:
        return 'KNOWN PAIR'
    if src in CORE_SOURCES and tgt in CORE_TARGETS:
        return 'UNSEEN CROSS-PAIR'
    if src not in CORE_SOURCES and tgt in CORE_TARGETS:
        return f'OOD SOURCE ({src})'
    if src in CORE_SOURCES and tgt not in CORE_TARGETS:
        return f'OOD TARGET ({tgt})'
    return f'OOD POSTS ({src}->{tgt})'


def _force_to_bgr(f_val: float):
    f = float(f_val)
    if f <= 0.28:
        return (85, 225, 75)
    if f <= 0.38:
        u = (f - 0.28) / 0.10
        return (int(85 * (1.0 - u)), 225, int(75 + 175 * u))
    u = float(np.clip((f - 0.38) / 0.18, 0.0, 1.0))
    return (25, int(225 * (1.0 - 0.85 * u)), 250)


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


def _draw_force_trails(img, trace, step_idx: int, width: int, height: int, tail_steps: int = 420, thickness: int = 3):
    k = min(max(int(step_idx), 1), len(trace['f0_max']) - 1)
    start_k = max(0, k - tail_steps)
    stride = 3
    for tip_key, f_key in (('tip0', 'f0_max'), ('tip1', 'f1_max')):
        pts_3d = trace[tip_key][start_k:k + 1:stride]
        f_vals = trace[f_key][start_k:k + 1:stride]
        prev_pt = None
        for idx in range(len(pts_3d)):
            pt = _project_world_to_pixel(pts_3d[idx], width, height)
            if pt is not None and prev_pt is not None:
                if 0 <= pt[0] < width and 0 <= pt[1] < height and 0 <= prev_pt[0] < width and 0 <= prev_pt[1] < height:
                    col = _force_to_bgr(f_vals[idx])
                    cv2.line(img, prev_pt, pt, col, thickness, cv2.LINE_AA)
            prev_pt = pt
        if prev_pt is not None and 0 <= prev_pt[0] < width and 0 <= prev_pt[1] < height:
            cv2.circle(img, prev_pt, thickness + 2, _force_to_bgr(f_vals[-1]), -1, cv2.LINE_AA)
            cv2.circle(img, prev_pt, thickness + 2, (255, 255, 255), 1, cv2.LINE_AA)


def _infer_phase_and_pct(trace, k: int, total_steps: int, is_done: bool, success: bool, failure: bool):
    if is_done:
        if success:
            return 'COMPLETED SUCCESSFULLY', 100
        if failure:
            return 'PHYSICAL FAILURE', 100
        return 'EPISODE TIMEOUT', 100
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
        return '3. Mid-Air Handover (PSM1 -> PSM2)', max(48, min(pct, 75))
    return '4. Carrying to Target Post (PSM2)', max(65, min(pct, 92))


def _load_episode_frames(raw_mp4: Path, cases: list):
    cap = cv2.VideoCapture(str(raw_mp4))
    if not cap.isOpened():
        raise RuntimeError(f'Could not open raw video {raw_mp4}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    all_frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        all_frames.append(fr)
    cap.release()
    if not all_frames:
        raise RuntimeError(f'Empty raw video {raw_mp4}')

    ep_frames = []
    n_tot = len(all_frames)
    for c in cases:
        s = max(0, min(int(c['video_start_frame']), n_tot - 1))
        e = max(s + 1, min(int(c['video_end_frame']), n_tot))
        exp_f = max(1, (int(c.get('length', (e - s) * 4)) + 3) // 4)
        if e - s > exp_f + 2:
            e = min(n_tot, s + exp_f)
        ep_frames.append(all_frames[s:e])
    return ep_frames, float(fps)


def render_full_hud_video(ep_frames_list, traces, cases, out_mp4: Path, jitter_mm: float, yaw_deg: float, fps: float):
    """Render certified 1x real-time 1280x940 HD video with 3D->2D force trails + clinician-friendly HUD."""
    w, h = 1280, 720
    top_h = 52
    hud_h = 168
    out_h = top_h + h + hud_h
    n_eps = len(cases)

    tmp_mp4 = out_mp4.with_suffix('.tmp.mp4')
    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, out_h))
    pose_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    total_frames_written = 0

    for ep_i, (frames, trace, c) in enumerate(zip(ep_frames_list, traces, cases)):
        n_f = len(frames)
        t_len = max(len(trace['f0_max']) - 1, 1)
        dx, dy = c['reset']['jitter_mm']
        yaw = c['reset']['yaw_deg']
        cat = c['pair_category']
        pair_str = c['pair']
        sm = c.get('surgical_safety', {})
        sparc_val = sm.get('sparc_mean', None)

        # Hold the final outcome banner for 1.5s at end of each episode (within actual recorded frames + 20 hold frames)
        hold_extra = int(round(1.0 * fps))
        for f_rel in range(n_f + hold_extra):
            is_hold = f_rel >= n_f
            fr = frames[min(f_rel, n_f - 1)].copy()
            if fr.shape[1] != w or fr.shape[0] != h:
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)

            if is_hold:
                k = t_len
            else:
                k = min(int(round(f_rel * t_len / max(n_f - 1, 1))), t_len)
            near_end = is_hold or ((n_f - 1 - f_rel) <= int(round(0.6 * fps)))

            _draw_force_trails(fr, trace, k, w, h, tail_steps=450, thickness=3)

            # Subtle top-right overlay pill on frame when finished
            if near_end:
                if c['success']:
                    pill_txt = f"SUCCESS  |  {c['duration_s']:.1f}s  |  Peak {c['peak_force_n']:.2f}N"
                    pill_bg = (35, 130, 55)
                elif c['failure']:
                    pill_txt = f"PHYSICAL FAILURE  |  {c['duration_s']:.1f}s"
                    pill_bg = (40, 45, 175)
                else:
                    pill_txt = f"TIMEOUT  |  {c['duration_s']:.1f}s"
                    pill_bg = (30, 125, 180)
                (pw_t, ph_t), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
                x1 = w - pw_t - 40
                cv2.rectangle(fr, (x1, 16), (w - 16, 16 + ph_t + 22), pill_bg, -1)
                cv2.rectangle(fr, (x1, 16), (w - 16, 16 + ph_t + 22), (240, 240, 240), 2)
                cv2.putText(fr, pill_txt, (x1 + 12, 16 + ph_t + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

            # --- Top Bar (zero-overlap layout on 1280px width) ---
            top = np.full((top_h, w, 3), 16, dtype=np.uint8)
            cv2.rectangle(top, (0, 0), (w, 4), (235, 150, 120), -1)
            succ_so_far = sum(1 for x in cases[:ep_i] if x['success']) + (1 if (near_end and c['success']) else 0)
            done_so_far = ep_i + (1 if near_end else 0)
            left_hdr = f"Stage-3 v2 Autonomous RL (No BC) | Ep {ep_i + 1}/{n_eps}: {pair_str} "
            cv2.putText(top, left_hdr, (14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (248, 248, 248), 2, cv2.LINE_AA)
            (lh_w, _), _ = cv2.getTextSize(left_hdr, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
            cat_col = (120, 235, 155) if cat == 'UNSEEN CROSS-PAIR' else (90, 205, 255)
            cv2.putText(top, f"[{cat}]", (14 + lh_w, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.50, cat_col, 2, cv2.LINE_AA)

            # Right side of top bar: force trail color legend + running score
            lx = 795
            cv2.putText(top, 'Trail:', (lx, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (205, 210, 220), 1, cv2.LINE_AA)
            cx = lx + 52
            for col, lbl in (((85, 225, 75), '<0.28N'), ((20, 225, 245), '0.35N'), ((25, 45, 250), '>0.48N')):
                cv2.rectangle(top, (cx, 20), (cx + 12, 33), col, -1)
                cv2.putText(top, lbl, (cx + 16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 230, 235), 1, cv2.LINE_AA)
                cx += 88
            score_txt = f"Score {succ_so_far}/{done_so_far}"
            (sw_t, _), _ = cv2.getTextSize(score_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
            cv2.putText(top, score_txt, (w - sw_t - 16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (120, 240, 160), 2, cv2.LINE_AA)

            # --- Bottom Clinician-Friendly HUD ---
            hud = np.full((hud_h, w, 3), 20, dtype=np.uint8)
            cv2.line(hud, (0, 0), (w, 0), (80, 80, 86), 1)

            f_all = np.maximum(trace['f0_max'][:k + 1], trace['f1_max'][:k + 1])
            f_now = float(f_all[-1])
            f_peak = float(f_all.max())
            cmd = trace['motor_cmd'][:k + 1]
            du = np.linalg.norm(np.diff(cmd[:, pose_idx], axis=0), axis=1) if k >= 2 else np.zeros(1)
            du_rms = float(np.sqrt(np.mean(du ** 2)))
            p0 = float(np.linalg.norm(np.diff(trace['tip0'][:k + 1], axis=0), axis=1).sum()) if k >= 2 else 0.0
            p1 = float(np.linalg.norm(np.diff(trace['tip1'][:k + 1], axis=0), axis=1).sum()) if k >= 2 else 0.0
            path_cm = (p0 + p1) * 100.0

            # Row 1: Progress Bar
            phase_txt, pct = _infer_phase_and_pct(trace, k, t_len, near_end, c['success'], c['failure'])
            bx, by, bw, bh = 16, 10, w - 32, 22
            cv2.rectangle(hud, (bx, by), (bx + bw, by + bh), (46, 46, 52), -1)
            fill_w = int(round(bw * pct / 100.0))
            if near_end:
                bar_col = (80, 225, 115) if c['success'] else ((70, 90, 240) if c['failure'] else (70, 195, 245))
            else:
                bar_col = (225, 155, 115)
            if fill_w > 0:
                cv2.rectangle(hud, (bx, by), (bx + fill_w, by + bh), bar_col, -1)
            cv2.rectangle(hud, (bx, by), (bx + bw, by + bh), (105, 105, 112), 1)
            t_disp = c['duration_s'] if near_end else (k / 100.0)
            bar_lbl = (
                f"{phase_txt}  in {c['duration_s']:.1f}s  (100%)"
                if near_end else f"Phase: {phase_txt}   ({pct}%  |  t = {t_disp:.1f}s)"
            )
            cv2.putText(hud, bar_lbl, (bx + 10, by + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                        (16, 16, 18) if pct > 42 else (244, 244, 244), 1, cv2.LINE_AA)

            # Row 2: Two Sparklines (left & center) + Surgical Info Card (right)
            cy0, ch = 56, 80
            cw = 415

            def draw_spark(x0, vals, ymax, line_col, title_l, badge_r, badge_col, thresh=None, thresh_lbl=None):
                cv2.putText(hud, title_l, (x0, cy0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (232, 234, 240), 1, cv2.LINE_AA)
                (bw_t, _), _ = cv2.getTextSize(badge_r, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                cv2.putText(hud, badge_r, (x0 + cw - bw_t, cy0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, badge_col, 2, cv2.LINE_AA)
                cv2.rectangle(hud, (x0, cy0), (x0 + cw, cy0 + ch), (34, 34, 39), -1)
                cv2.rectangle(hud, (x0, cy0), (x0 + cw, cy0 + ch), (74, 74, 80), 1)
                if thresh is not None:
                    yt = cy0 + ch - int(np.clip(thresh / ymax, 0.0, 1.0) * ch)
                    for xx in range(x0 + 2, x0 + cw - 2, 10):
                        cv2.line(hud, (xx, yt), (min(xx + 5, x0 + cw - 2), yt), (75, 100, 245), 1)
                    if thresh_lbl:
                        cv2.putText(hud, thresh_lbl, (x0 + 6, max(cy0 + 13, yt - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 145, 250), 1, cv2.LINE_AA)
                if len(vals) >= 2:
                    xs = np.linspace(x0 + 2, x0 + cw - 2, min(len(vals), cw)).round().astype(int)
                    idx = np.linspace(0, len(vals) - 1, len(xs)).round().astype(int)
                    ys = cy0 + ch - (np.clip(vals[idx] / ymax, 0.0, 1.0) * (ch - 6)).astype(int) - 3
                    pts = np.stack((xs, ys), axis=1).reshape(-1, 1, 2)
                    cv2.polylines(hud, [pts], False, line_col, 2, cv2.LINE_AA)

            f_bcol = (85, 235, 120) if f_peak <= 0.34 else ((80, 225, 245) if f_peak <= 0.42 else (85, 105, 250))
            draw_spark(
                16, f_all, 0.60, (95, 230, 135),
                f'Grip Force: {f_now:.2f} N', f'Peak: {f_peak:.2f} N', f_bcol,
                thresh=0.38, thresh_lbl='0.38N safety limit',
            )
            r_bcol = (85, 235, 120) if du_rms <= 0.025 else ((80, 225, 245) if du_rms <= 0.045 else (130, 150, 250))
            draw_spark(
                448, du, 0.25, (235, 150, 245),
                'Motion Roughness (low = smooth)', f'RMS: {du_rms:.4f}', r_bcol,
            )

            # Right KPI Card (x=880..1264)
            kx0, kw = 880, w - 896
            dr_lbl = 'Max-DR' if jitter_mm >= 0.99 else 'High-DR'
            cv2.putText(hud, f'{dr_lbl} Perturbation (+-{jitter_mm:.2f}mm, +-{yaw_deg:.1f}deg)', (kx0, cy0 - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (232, 234, 240), 1, cv2.LINE_AA)
            cv2.rectangle(hud, (kx0, cy0), (kx0 + kw, cy0 + ch), (34, 34, 39), -1)
            cv2.rectangle(hud, (kx0, cy0), (kx0 + kw, cy0 + ch), (74, 74, 80), 1)
            sparc_str = f'{sparc_val:.1f} (Surgeon: -215.2)' if sparc_val is not None else 'n/a'
            card_lines = [
                f'Peg Offset: dx={dx:+.2f}, dy={dy:+.2f}mm, yaw={yaw:+.1f}deg',
                f'Tip Path: {path_cm:.1f} cm   |   Hole Err: {c["hole_error_mm"]:.4f} mm',
                f'Fluidity SPARC: {sparc_str}',
            ]
            for li, line in enumerate(card_lines):
                cv2.putText(hud, line, (kx0 + 10, cy0 + 22 + li * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (218, 224, 234), 1, cv2.LINE_AA)

            # Footer
            footer = (
                f"Archived Checkpoint: real_dvrk_visual_tcc_expert_safe_v2_20261218_01   |   "
                f"Frozen Real-dVRK Visual XIRL/TCC + Discrete SAC/SIL2 + Phase-Aware Safety Modulator"
            )
            cv2.putText(hud, footer, (16, hud_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 172, 185), 1, cv2.LINE_AA)

            writer.write(np.vstack((top, fr, hud)))
            total_frames_written += 1

    writer.release()
    subprocess.check_call([
        'ffmpeg', '-y', '-v', 'error', '-i', str(tmp_mp4),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', str(out_mp4),
    ])
    tmp_mp4.unlink(missing_ok=True)
    return total_frames_written


def render_grid_2x3_video(ep_frames_list, traces, cases, out_mp4: Path, jitter_mm: float, yaw_deg: float, fps: float):
    """Render all 6 episodes simultaneously in a crisp 2x3 HD grid (~40s) with 3D->2D force trails."""
    assert len(cases) == 6, '2x3 grid requires exactly 6 episodes'
    tw, th = 640, 360
    tile_hdr_h = 34
    tile_ftr_h = 40
    tile_h = tile_hdr_h + th + tile_ftr_h
    top_h = 54
    out_w = tw * 3
    out_h = top_h + tile_h * 2
    pose_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]

    max_len = max(len(fs) for fs in ep_frames_list)
    hold_end = int(round(2.5 * fps))
    total_out = max_len + hold_end

    tmp_mp4 = out_mp4.with_suffix('.tmp.mp4')
    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h))

    n_succ_total = sum(1 for c in cases if c['success'])
    for f_idx in range(total_out):
        t_sec = min(f_idx, max_len - 1) / float(fps)

        # Global Top Header (zero-overlap layout on 1920px width)
        top = np.full((top_h, out_w, 3), 14, dtype=np.uint8)
        cv2.rectangle(top, (0, 0), (out_w, 4), (235, 150, 120), -1)
        done_cnt = sum(1 for fs, c in zip(ep_frames_list, cases) if f_idx >= len(fs) - 1)
        succ_cnt = sum(1 for fs, c in zip(ep_frames_list, cases) if f_idx >= len(fs) - 1 and c['success'])
        dr_lbl = 'Max-DR' if jitter_mm >= 0.99 else 'High-DR'
        cv2.putText(
            top,
            f"Stage-3 v2 Multi-Position {dr_lbl} (+-{jitter_mm:.2f}mm, +-{yaw_deg:.1f}deg, Zero BC)  |  Clock: {t_sec:4.1f}s",
            (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 248, 248), 2, cv2.LINE_AA,
        )
        # Legend + Right-aligned Live Score
        lx = 1135
        cv2.putText(top, 'Force Trail:', (lx, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 210, 220), 1, cv2.LINE_AA)
        cx = lx + 100
        for col, lbl in (((85, 225, 75), '<0.28N'), ((20, 225, 245), '0.35N'), ((25, 45, 250), '>0.48N')):
            cv2.rectangle(top, (cx, 22), (cx + 14, 35), col, -1)
            cv2.putText(top, lbl, (cx + 19, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (228, 232, 238), 1, cv2.LINE_AA)
            cx += 96
        sc_txt = f"Done: {succ_cnt}/{done_cnt} (Total {n_succ_total}/6)"
        (sc_w, _), _ = cv2.getTextSize(sc_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
        cv2.putText(top, sc_txt, (out_w - sc_w - 18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (115, 240, 155), 2, cv2.LINE_AA)

        tiles = []
        for i in range(6):
            fs = ep_frames_list[i]
            tr = traces[i]
            c = cases[i]
            n_f = len(fs)
            t_len = max(len(tr['f0_max']) - 1, 1)
            is_done = f_idx >= n_f - 1
            fr_raw = fs[min(f_idx, n_f - 1)]
            fr = cv2.resize(fr_raw, (tw, th), interpolation=cv2.INTER_AREA)
            k = t_len if is_done else min(int(round(f_idx * t_len / max(n_f - 1, 1))), t_len)
            _draw_force_trails(fr, tr, k, tw, th, tail_steps=420, thickness=2)

            dx, dy = c['reset']['jitter_mm']
            yaw = c['reset']['yaw_deg']
            f_all = np.maximum(tr['f0_max'][:k + 1], tr['f1_max'][:k + 1])
            f_peak = float(f_all.max())
            cmd = tr['motor_cmd'][:k + 1]
            du = np.linalg.norm(np.diff(cmd[:, pose_idx], axis=0), axis=1) if k >= 2 else np.zeros(1)
            du_rms = float(np.sqrt(np.mean(du ** 2)))

            # Tile Header
            thdr = np.full((tile_hdr_h, tw, 3), 24, dtype=np.uint8)
            cat = c['pair_category']
            cat_col = (120, 235, 155) if cat == 'UNSEEN CROSS-PAIR' else (90, 205, 255)
            t1 = f"Ep {i + 1}: {c['pair']} "
            cv2.putText(thdr, t1, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (248, 248, 248), 2, cv2.LINE_AA)
            (t1w, _), _ = cv2.getTextSize(t1, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
            cv2.putText(thdr, f"[{cat}]", (10 + t1w, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, cat_col, 1, cv2.LINE_AA)
            off_txt = f"dx={dx:+.2f} dy={dy:+.2f}mm  {yaw:+.1f}deg"
            (ow, _), _ = cv2.getTextSize(off_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            cv2.putText(thdr, off_txt, (tw - ow - 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (195, 200, 210), 1, cv2.LINE_AA)

            # Done overlay pill on video
            if is_done:
                if c['success']:
                    ptxt = f"SUCCESS ({c['duration_s']:.1f}s)"
                    pcol = (35, 145, 60)
                elif c['failure']:
                    ptxt = f"FAIL ({c['duration_s']:.1f}s)"
                    pcol = (40, 45, 180)
                else:
                    ptxt = f"TIMEOUT ({c['duration_s']:.1f}s)"
                    pcol = (30, 125, 180)
                (pw_t, ph_t), _ = cv2.getTextSize(ptxt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(fr, (tw - pw_t - 24, 10), (tw - 10, 10 + ph_t + 14), pcol, -1)
                cv2.rectangle(fr, (tw - pw_t - 24, 10), (tw - 10, 10 + ph_t + 14), (240, 240, 240), 1)
                cv2.putText(fr, ptxt, (tw - pw_t - 17, 10 + ph_t + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                border_col = (80, 220, 115) if c['success'] else ((70, 90, 240) if c['failure'] else (70, 195, 245))
                cv2.rectangle(fr, (0, 0), (tw - 1, th - 1), border_col, 3)

            # Tile Footer
            tftr = np.full((tile_ftr_h, tw, 3), 22, dtype=np.uint8)
            _, pct = _infer_phase_and_pct(tr, k, t_len, is_done, c['success'], c['failure'])
            # Mini progress bar
            cv2.rectangle(tftr, (10, 7), (220, 17), (50, 50, 56), -1)
            fill_w = int(round(210 * pct / 100.0))
            bcol = (85, 225, 115) if (is_done and c['success']) else (225, 155, 115)
            if is_done and not c['success']:
                bcol = (70, 195, 245) if c['timeout'] else (70, 90, 240)
            if fill_w > 0:
                cv2.rectangle(tftr, (10, 7), (10 + fill_w, 17), bcol, -1)
            stats = f"Peak Force: {f_peak:.2f}N   |   Roughness: {du_rms:.3f}   |   t={c['duration_s'] if is_done else k/100.0:.1f}s"
            cv2.putText(tftr, stats, (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (215, 220, 230), 1, cv2.LINE_AA)
            cv2.putText(tftr, f"{pct:3d}%", (228, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 215, 225), 1, cv2.LINE_AA)

            tile = np.vstack((thdr, fr, tftr))
            cv2.rectangle(tile, (0, 0), (tw - 1, tile_h - 1), (62, 62, 68), 1)
            tiles.append(tile)

        row1 = np.hstack(tiles[:3])
        row2 = np.hstack(tiles[3:])
        writer.write(np.vstack((top, row1, row2)))

    writer.release()
    subprocess.check_call([
        'ffmpeg', '-y', '-v', 'error', '-i', str(tmp_mp4),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', str(out_mp4),
    ])
    tmp_mp4.unlink(missing_ok=True)
    return total_out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--expert-profile', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pairs', type=str, default='L5->R1,L4->R2,L6->R3,L4->R1,L5->R4,L3->R2')
    p.add_argument('--seed', type=int, default=98995)
    p.add_argument('--jitter-mm', type=float, default=1.00)
    p.add_argument('--yaw-deg', type=float, default=5.0)
    p.add_argument('--episode-steps', type=int, default=9000)
    p.add_argument('--final-video', type=Path, required=True)
    p.add_argument('--grid-video', type=Path, required=True)
    p.add_argument('--annotate-only', action='store_true')
    p.add_argument('--no-video', action='store_true')
    a = p.parse_args()

    pairs = parse_pairs(a.pairs)
    a.output = a.output.resolve()
    a.final_video = a.final_video.resolve()
    a.grid_video = a.grid_video.resolve()
    if a.final_video.exists():
        raise FileExistsError(f'Refusing to overwrite existing video: {a.final_video}')
    if a.grid_video.exists():
        raise FileExistsError(f'Refusing to overwrite existing grid video: {a.grid_video}')

    expert_profile = json.loads(a.expert_profile.read_text())
    if not a.annotate_only:
        a.output.mkdir(parents=True, exist_ok=False)
        archived = load_v2_checkpoint(a.checkpoint, device='cuda:0')
        ckpt_name = archived['manifest']['checkpoint_name']
    else:
        manifest = json.loads((a.checkpoint.resolve() / 'manifest.json').read_text())
        archived = dict(manifest=manifest)
        ckpt_name = manifest['checkpoint_name']

    # Build reference replay args for num_envs=1 + frontal HD video + Max-DR jitter/yaw
    args = json.loads(REFERENCE.read_text())[3:]
    set_flag_values(args, '--sources', [pairs[0][0]])
    set_flag_values(args, '--targets', [pairs[0][1]])
    for flag, val in (
        ('--seed', a.seed),
        ('--episodes', 1),
        ('--num_envs', 1),
        ('--jitter_mm', a.jitter_mm),
        ('--yaw_deg', a.yaw_deg),
        ('--episode_steps', a.episode_steps),
        ('--output', a.output / 'runtime'),
    ):
        if flag in args:
            args[args.index(flag) + 1] = str(val)
        else:
            args.extend([flag, str(val)])
    if '--diagnostic_events' in args:
        args.remove('--diagnostic_events')
    if not a.no_video and '--video' not in args:
        args.append('--video')
    if a.no_video and '--video' in args:
        args.remove('--video')

    original_import = builtins.__import__
    vec_holder = [None]
    recorder_holder = [None]
    hooked = [False]
    launcher_hooked = [False]
    replay_hooked = [False]

    def run_rollouts(vec):
        def stop_clean():
            main_module = sys.modules['autonomy_main']
            write_original = main_module.write

            def distinguish(path, value):
                if Path(path).name == 'error.json' and value.get('type') == 'ProbeFinished':
                    write_original(
                        Path(path).with_name('probe_controlled_stop.json'),
                        dict(reason='stage3_v2 multi-position max-dr rollout complete; BC skipped'),
                    )
                else:
                    write_original(path, value)

            main_module.write = distinguish
            raise ProbeFinished('stage3_v2 multipos video finished')

        from autonomy_env import SOURCES, TARGETS
        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        visual_tcc = RealVisualTCCEnsemble(
            archived['real_visual_tcc_bundle'],
            device='cuda:0',
            scoring_mode=archived.get('scoring_mode', 'bundle'),
        )
        cam = PerEnvCameraGrabber(vec.env, width=640, height=360, settle_renders=2, crop_box=visual_tcc.isaac_crop)
        try:
            guarded = AssistedActionVecEnv(
                vec,
                SupportedReleaseGuard(1, vec.device),
                SecureReleaseInterlock(1, vec.device, vec.profile),
                GripperLoadGuard(1, vec.device),
            )
            exec_ev = PhaseAwareSkillExecutor(archived['skill_params'], 1)
            ev_env = SurgicalV2OptionEnv(
                guarded, exec_ev, visual_tcc, cam, expert_profile,
                reward_mode=archived['reward_mode'],
                gamma_step=archived['gamma_step'],
                eval_mode=True,
                monotonic_phi=bool(archived.get('monotonic_phi', False)),
                force_safe_n=0.31,
                record_traces=True,
            )
            base_actor = archived['actor']
            mod_actor = archived['mod_actor']
            base_actor.eval()
            mod_actor.eval()
            mean_t = torch.as_tensor(archived['obs_mean'], device='cuda:0', dtype=torch.float32)
            std_t = torch.as_tensor(archived['obs_std'], device='cuda:0', dtype=torch.float32)

            def det_select(obs_batch):
                with torch.no_grad():
                    on = torch.clamp((torch.as_tensor(obs_batch, device='cuda:0', dtype=torch.float32) - mean_t) / std_t, -10.0, 10.0)
                    sk = base_actor.act_deterministic(on)
                    raw = mod_actor.act_deterministic(on, sk).cpu().numpy()
                    return sk.cpu().numpy(), raw

            vec.reset_rng.manual_seed(a.seed)
            rows = []
            skill_counts = np.zeros(NUM_SKILLS, dtype=np.int64)
            traces_dir = a.output / 'traces'
            traces_dir.mkdir(exist_ok=True)
            t_wall0 = time.monotonic()

            for ep_idx, (src, tgt) in enumerate(pairs):
                vec.source_names = [src]
                vec.target_names = [tgt]
                vec.source_values = torch.tensor([SOURCES[src]], device=vec.device)
                vec.target_values = torch.tensor([TARGETS[tgt]], device=vec.device)

                obs_110 = guarded.reset()
                reset_rec = dict(vec.reset_records[0])
                ev_env.sync_from_obs(obs_110)

                start_frame = int(recorder_holder[0].frames) if recorder_holder[0] is not None else 0
                active = np.array([True], dtype=bool)
                ev_env.active_mask = active
                ep_skills = []
                ep_row = None

                while active.any():
                    trs = ev_env.step_until_option_done_v2(det_select, active_mask=active)
                    for tr in trs:
                        act_id = int(tr['skill'])
                        skill_counts[act_id] += 1
                        ep_skills.append(SKILL_NAMES[act_id])
                        if tr['done']:
                            end_frame = int(recorder_holder[0].frames) if recorder_holder[0] is not None else start_frame
                            metrics = dict(tr['info']['metrics'])
                            ep_steps = int(metrics['length'])
                            tr_npz = ev_env.finished_traces[0]
                            sm = compute_isaac_trace_safety_metrics(tr_npz) if tr_npz is not None else {}
                            if tr_npz is not None:
                                np.savez_compressed(traces_dir / f'ep_{ep_idx:02d}.npz', **tr_npz)
                            cat = classify_pair(src, tgt)
                            ep_row = dict(
                                metrics,
                                episode_index=ep_idx,
                                pair=f'{src}->{tgt}',
                                pair_category=cat,
                                duration_s=round(ep_steps / 100.0, 2),
                                end_phi=float(tr['end_phi']),
                                skill_sequence=ep_skills,
                                reset=reset_rec,
                                guard_interventions=tr['info']['guard_interventions'],
                                surgical_safety=sm,
                                trace_file=str(traces_dir / f'ep_{ep_idx:02d}.npz'),
                                video_start_frame=int(start_frame),
                                video_end_frame=int(end_frame),
                            )
                            active[0] = False
                            ev_env.active_mask = active
                            print(
                                f"[STAGE3-V2 MULTIPOS Ep {ep_idx+1}/{len(pairs)}] {src}->{tgt} [{cat}] "
                                f"dx={reset_rec['jitter_mm'][0]:+.2f}mm dy={reset_rec['jitter_mm'][1]:+.2f}mm "
                                f"yaw={reset_rec['yaw_deg']:+.2f}deg | succ={ep_row['success']} fail={ep_row['failure']} "
                                f"to={ep_row['timeout']} dur={ep_row['duration_s']:.2f}s Fmax={ep_row['peak_force_n']:.3f}N "
                                f"cmdRms={sm.get('cmd_roughness_rms', 0):.4f} SPARC={sm.get('sparc_mean', 0):.1f} "
                                f"frames=[{start_frame}:{end_frame}]",
                                flush=True,
                            )
                rows.append(ep_row)

            summary = summarize_traces(rows)
            report = dict(
                complete=True,
                experiment='Stage-3 v2 Multi-Position Max-DR Showcase Video',
                bc_policy_in_loop=False,
                teacher_at_inference=False,
                checkpoint_name=ckpt_name,
                checkpoint_dir=str(a.checkpoint.resolve()),
                policy_sha256=archived['manifest']['policy_sha256'],
                config_sha256=archived['manifest']['config_sha256'],
                real_visual_tcc_bundle_sha256=archived['manifest']['real_visual_tcc_bundle_sha256'],
                seed=a.seed,
                jitter_mm_bound=a.jitter_mm,
                yaw_deg_bound=a.yaw_deg,
                episode_steps_cap=a.episode_steps,
                pairs=[f'{s}->{t}' for s, t in pairs],
                episodes=len(rows),
                success=sum(1 for r in rows if r['success']),
                failures=sum(1 for r in rows if r['failure']),
                timeouts=sum(1 for r in rows if r['timeout']),
                evaluation_rl_decisions=int(ev_env.rl_decisions),
                evaluation_visual_queries=int(ev_env.visual_queries),
                evaluation_wall_s=round(time.monotonic() - t_wall0, 2),
                skill_usage_counts={SKILL_NAMES[i]: int(skill_counts[i]) for i in range(NUM_SKILLS)},
                surgical_safety_summary=summary,
                cases=rows,
            )
            (a.output / 'multipos_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(json.dumps({k: v for k, v in report.items() if k != 'cases'}, indent=2), flush=True)
            stop_clean()
        finally:
            cam.close()

    def wrapped_import(name, globals=None, locals=None, fromlist=(), level=0):
        result = original_import(name, globals, locals, fromlist, level)
        if name == 'isaaclab.app' and fromlist and 'AppLauncher' in fromlist and not launcher_hooked[0]:
            launcher_hooked[0] = True
            orig_launcher = result.AppLauncher

            class CameraEnabledLauncher(orig_launcher):
                def __init__(self, launcher_args=None, **kwargs):
                    if launcher_args is not None:
                        launcher_args.enable_cameras = True
                        launcher_args.headless = True
                    else:
                        kwargs['enable_cameras'] = True
                        kwargs['headless'] = True
                    super().__init__(launcher_args, **kwargs)

            result.AppLauncher = CameraEnabledLauncher
        if name == 'replay' and fromlist and 'EpisodeVideo' in fromlist and not replay_hooked[0]:
            replay_hooked[0] = True
            orig_ev = result.EpisodeVideo

            class TrackedEpisodeVideo(orig_ev):
                def __init__(self, *ev_args, **ev_kwargs):
                    super().__init__(*ev_args, **ev_kwargs)
                    recorder_holder[0] = self

            result.EpisodeVideo = TrackedEpisodeVideo
        if name == 'autonomy_env' and fromlist and vec_holder[0] is None:
            cls = result.AutonomyEnv
            original = cls.reset

            def capture_reset(self):
                obs = original(self)
                if vec_holder[0] is None:
                    vec_holder[0] = self
                return obs

            cls.reset = capture_reset
        if name == 'autonomy_learning' and fromlist and 'load_policy' in fromlist and not hooked[0]:
            hooked[0] = True

            def probe_instead(path, device):
                if vec_holder[0] is None:
                    raise RuntimeError('environment was not captured')
                run_rollouts(vec_holder[0])

            result.load_policy = probe_instead
        return result

    if not a.annotate_only:
        builtins.__import__ = wrapped_import
        try:
            sys.argv = [str(REPLAY)] + args
            invoke_frozen_replay(REPLAY)
        finally:
            builtins.__import__ = original_import

    report_path = a.output / 'multipos_report.json'
    raw_mp4 = a.output / 'runtime' / 'inference_front.mp4'
    if not report_path.is_file() or not raw_mp4.is_file():
        raise RuntimeError(f'Missing report or raw video in {a.output}')

    report = json.loads(report_path.read_text())
    cases = report['cases']
    traces = [np.load(c['trace_file']) for c in cases]
    ep_frames_list, fps = _load_episode_frames(raw_mp4, cases)

    a.final_video.parent.mkdir(parents=True, exist_ok=True)
    n_full_frames = render_full_hud_video(ep_frames_list, traces, cases, a.final_video, a.jitter_mm, a.yaw_deg, fps)
    eval_copy = a.final_video.with_suffix('.evaluation.json')
    shutil.copy2(report_path, eval_copy)
    subprocess.check_call(['ffmpeg', '-v', 'error', '-i', str(a.final_video), '-f', 'null', '-'])

    meta = dict(
        video_path=str(a.final_video),
        video_sha256=sha(a.final_video),
        raw_video_path=str(raw_mp4),
        raw_video_sha256=sha(raw_mp4),
        report_path=str(eval_copy),
        report_sha256=sha(eval_copy),
        frames=int(n_full_frames),
        duration_s=round(n_full_frames / float(fps), 2),
        decoded_full_video=True,
        checkpoint_name=ckpt_name,
        checkpoint_dir=str(a.checkpoint.resolve()),
        checkpoint_manifest_sha256=sha(a.checkpoint / 'manifest.json'),
        policy_sha256=archived['manifest']['policy_sha256'],
        config_sha256=archived['manifest']['config_sha256'],
        real_visual_tcc_bundle_sha256=archived['manifest']['real_visual_tcc_bundle_sha256'],
        bc_policy_in_loop=False,
        teacher_at_inference=False,
        jitter_mm_bound=a.jitter_mm,
        yaw_deg_bound=a.yaw_deg,
        episodes=report['episodes'],
        success=report['success'],
        failures=report['failures'],
        timeouts=report['timeouts'],
    )
    meta_path = a.final_video.with_name(a.final_video.stem + '_metadata.json')
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
    print('Certified 1x HUD multi-pos video ->', a.final_video, 'SHA256:', meta['video_sha256'])

    n_grid_frames = render_grid_2x3_video(ep_frames_list, traces, cases, a.grid_video, a.jitter_mm, a.yaw_deg, fps)
    subprocess.check_call(['ffmpeg', '-v', 'error', '-i', str(a.grid_video), '-f', 'null', '-'])
    grid_meta = dict(
        video_path=str(a.grid_video),
        video_sha256=sha(a.grid_video),
        source_full_video_sha256=meta['video_sha256'],
        raw_video_sha256=meta['raw_video_sha256'],
        report_path=str(eval_copy),
        report_sha256=meta['report_sha256'],
        frames=int(n_grid_frames),
        duration_s=round(n_grid_frames / float(fps), 2),
        decoded_full_video=True,
        layout='2x3 synchronized multi-position grid',
        checkpoint_name=ckpt_name,
        policy_sha256=archived['manifest']['policy_sha256'],
        bc_policy_in_loop=False,
        teacher_at_inference=False,
        episodes=report['episodes'],
        success=report['success'],
        failures=report['failures'],
        timeouts=report['timeouts'],
    )
    grid_meta_path = a.grid_video.with_name(a.grid_video.stem + '_metadata.json')
    grid_meta_path.write_text(json.dumps(grid_meta, indent=2, allow_nan=False) + '\n')
    print('Certified 2x3 grid video ->', a.grid_video, 'SHA256:', grid_meta['video_sha256'])


if __name__ == '__main__':
    main()
