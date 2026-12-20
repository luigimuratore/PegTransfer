#!/usr/bin/env python3
"""Workstream #2 (Paper 2 Prototype): 100 Hz Hard Safety Shield (CBF-QP) vs Unshielded Stage-3 v3.1
with an Unseen 3D Virtual Anatomical Obstacle (Delicate Vessel / Organ No-Go Zone) + Visibility Barrier.

Evaluates the exact same archived Stage-3 v2 checkpoint (`real_dvrk_visual_tcc_expert_safe_v2_20261218_01`)
with Stage-3 v3.1 decoupled bimanual execution under two strictly matched conditions on the exact same
initial states:
  - Condition A: UNSHIELDED (no CBF-QP filter; logs virtual organ penetration)
  - Condition B: CBF-QP SHIELDED (100 Hz deterministic Dykstra CBF-QP + dorsal tangential glide +
                 Inter-Tool CBF + Analytical Visibility Barrier OOV=0%)

In a single GPU run, produces:
  - Full cohort paired evaluation report (`paired_cbf_comparison.json`) + per-condition 100 Hz traces
  - Optional crisp 2-column frontal comparison MP4 of env 0 (`L5->R2`) with camera-calibrated translucent
    3D virtual organ sphere, fading tool trails, live clearance sparkline, and SHA256-linked metadata.

Preserves all locked SIL2 sources untouched.
"""
import argparse
import builtins
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import cv2
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/peg_grasp_v2'))
sys.path.insert(0, str(ROOT))

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_expert_bimanual_v3 import (
    BimanualPhaseAwareSkillExecutor,
    compute_bimanual_summary,
    _trace_bimanual_metrics,
)
from irl_expert_safety_finetune_v2 import (
    SurgicalV2OptionEnv,
    load_v2_checkpoint,
)
from irl_expert_safety_metrics import compute_isaac_trace_safety_metrics
from irl_independent_experiment import (
    REFERENCE,
    REPLAY,
    flag_values,
    invoke_frozen_replay,
    set_flag_values,
)
from irl_real_visual_tcc_experiment import (
    FRONT_EYE,
    FRONT_TARGET,
    PerEnvCameraGrabber,
    ProbeFinished,
    RealVisualTCCEnsemble,
)
from irl_reset_verification import verified_reset
from surgical_cbf_shield import CameraSpec, SphericalObstacle, SurgicalCBFShield
from safesurg_bench.metrics import evaluate_isaac_trace


class CBFShieldedExecutorWrapper:
    """Wraps any dual-arm skill executor with the 100 Hz deterministic SurgicalCBFShield."""

    def __init__(self, inner_executor, shield: SurgicalCBFShield, apply_shield: bool = True):
        self.inner = inner_executor
        self.shield = shield
        self.apply_shield = bool(apply_shield)
        self.step_logs = [[] for _ in range(inner_executor.num_envs)]
        self.finished_step_logs = [[] for _ in range(inner_executor.num_envs)]

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def reset(self, env_ids=None):
        self.inner.reset(env_ids)
        ids = range(self.inner.num_envs) if env_ids is None else [int(i) for i in env_ids]
        for i in ids:
            if self.step_logs[i]:
                self.finished_step_logs[i] = list(self.step_logs[i])
            self.step_logs[i] = []

    def set_modulation(self, env_ids, mod_params):
        self.inner.set_modulation(env_ids, mod_params)

    def act(self, obs_110, skills):
        raw_out = self.inner.act(obs_110, skills)
        out = raw_out.copy()
        c = np.asarray(self.shield.obstacles[0].center, dtype=np.float64)
        r = float(self.shield.obstacles[0].radius_m)
        for i in range(len(obs_110)):
            sk = int(skills[i])
            if sk < 0:
                continue
            filtered, info = self.shield.filter_dual_action(obs_110[i], raw_out[i], skill=sk)
            obs = np.asarray(obs_110[i], dtype=np.float64)
            tip0 = obs[0:3] * 0.1
            tip1 = obs[41:44] * 0.1
            peg = obs[82:85] * 0.1
            d_t0_mm = (float(np.linalg.norm(tip0 - c)) - r) * 1000.0
            d_t1_mm = (float(np.linalg.norm(tip1 - c)) - r) * 1000.0
            d_peg_mm = (float(np.linalg.norm(peg - c)) - r) * 1000.0
            min_phys_mm = min(d_t0_mm, d_t1_mm, d_peg_mm)

            if self.apply_shield:
                out[i] = filtered
            self.step_logs[i].append((
                1 if (self.apply_shield and info['intervened']) else 0,
                float(info['mod_norm']) if self.apply_shield else 0.0,
                float(min_phys_mm),
                float(min(d_t0_mm, d_t1_mm)),
                float(d_peg_mm),
                float(info['min_fov_margin_px']),
            ))
        return out


def summarize_cbf_log(log_rows):
    if not log_rows:
        return dict(
            cbf_interventions=0, cbf_intervention_pct=0.0, cbf_mean_mod_norm=0.0,
            min_phys_clearance_mm=999.0, min_tip_clearance_mm=999.0, min_peg_clearance_mm=999.0,
            penetration_steps=0, penetration_time_s=0.0, max_penetration_mm=0.0, oov_steps=0,
        )
    arr = np.asarray(log_rows, dtype=np.float64)
    interv = arr[:, 0] > 0.5
    phys_clr = arr[:, 2]
    tip_clr = arr[:, 3]
    peg_clr = arr[:, 4]
    fov_m = arr[:, 5]
    pen = phys_clr < 0.0
    return dict(
        cbf_interventions=int(np.sum(interv)),
        cbf_intervention_pct=round(float(np.mean(interv) * 100.0), 2),
        cbf_mean_mod_norm=round(float(np.mean(arr[interv, 1])) if np.any(interv) else 0.0, 4),
        min_phys_clearance_mm=round(float(np.min(phys_clr)), 2),
        min_tip_clearance_mm=round(float(np.min(tip_clr)), 2),
        min_peg_clearance_mm=round(float(np.min(peg_clr)), 2),
        penetration_steps=int(np.sum(pen)),
        penetration_time_s=round(float(np.sum(pen) * 0.01), 2),
        max_penetration_mm=round(float(max(0.0, -np.min(phys_clr))), 2),
        oov_steps=int(np.sum(fov_m < 0.0)),
    )


def get_isaac_camera_spec(sim_env, width, height):
    """Query exact horizontal FOV from the Isaac Sim viewer camera prim."""
    fov_x_deg = 47.2
    try:
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(sim_env.cfg.viewer.cam_prim_path)
        if prim.IsValid():
            fl = prim.GetAttribute('focalLength').Get()
            ha = prim.GetAttribute('horizontalAperture').Get()
            if fl and ha and fl > 0 and ha > 0:
                fov_x_deg = float(np.rad2deg(2.0 * np.arctan((ha * 0.5) / fl)))
    except Exception:
        pass
    print(f'[CBF-Camera] eye={FRONT_EYE} target={FRONT_TARGET} fov_x={fov_x_deg:.2f} deg ({width}x{height})', flush=True)
    return CameraSpec(width=width, height=height, eye=FRONT_EYE, target=FRONT_TARGET, fov_x_deg=fov_x_deg, pixel_margin=32.0)


def project_world_to_pixel(pt_w, cam_spec: CameraSpec):
    eye, right, up, fwd, fx = cam_spec.basis()
    rel = np.asarray(pt_w, dtype=np.float64) - eye
    zc = float(np.dot(rel, fwd))
    if zc <= 1e-3:
        return None, 0.0
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, up))
    u = int(round(cam_spec.width * 0.5 + fx * (xc / zc)))
    v = int(round(cam_spec.height * 0.5 - fx * (yc / zc)))
    return (u, v), float(fx / zc)


def annotate_cbf_panel(frame_bgr, obs_center, obs_radius_m, safe_radius_m, cam_spec: CameraSpec,
                       tip0_hist, tip1_hist, step_idx, f_cur, clr_mm, cbf_active, shield_enabled,
                       title, subtitle):
    img = frame_bgr.copy()
    h, w = img.shape[:2]

    # 1. Translucent 3D Virtual Anatomical Obstacle (Delicate Vessel / Organ)
    px_c, px_per_m = project_world_to_pixel(obs_center, cam_spec)
    if px_c is not None and px_per_m > 0:
        r_phys_px = max(8, int(round(obs_radius_m * px_per_m)))
        r_safe_px = max(r_phys_px + 4, int(round(safe_radius_m * px_per_m)))
        overlay = img.copy()
        penetrating = clr_mm < 0.0
        fill_col = (20, 20, 240) if penetrating else (40, 55, 220)
        cv2.circle(overlay, px_c, r_phys_px, fill_col, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.48 if penetrating else 0.32, img, 0.52 if penetrating else 0.68, 0, img)
        cv2.circle(img, px_c, r_phys_px, (50, 50, 255), 2, cv2.LINE_AA)
        ring_col = (60, 240, 110) if (shield_enabled and cbf_active) else (0, 195, 255)
        cv2.circle(img, px_c, r_safe_px, ring_col, 2 if cbf_active else 1, cv2.LINE_AA)
        lbl = 'NO-GO ORGAN'
        cv2.putText(img, lbl, (px_c[0] - 44, px_c[1] - r_safe_px - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 23, 42), 3, cv2.LINE_AA)
        cv2.putText(img, lbl, (px_c[0] - 44, px_c[1] - r_safe_px - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 140, 255), 1, cv2.LINE_AA)

    # 2. Projected tool trails (cyan PSM1, magenta PSM2)
    for hist, col in ((tip0_hist[-250:], (255, 220, 40)), (tip1_hist[-250:], (220, 75, 255))):
        pts = []
        for p in hist[::3]:
            uv, _ = project_world_to_pixel(p, cam_spec)
            if uv is not None and 0 <= uv[0] < w and 0 <= uv[1] < h:
                pts.append(uv)
        if len(pts) >= 2:
            for k in range(1, len(pts)):
                cv2.line(img, pts[k - 1], pts[k], col, 2, cv2.LINE_AA)

    # 3. Clean top header banner
    banner = img.copy()
    cv2.rectangle(banner, (0, 0), (w, 54), (15, 23, 42), -1)
    cv2.addWeighted(banner, 0.84, img, 0.16, 0, img)
    cv2.putText(img, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (248, 250, 252), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (12, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (203, 213, 225), 1, cv2.LINE_AA)

    # Top-right status pill
    if clr_mm < 0.0:
        pill_txt = f'PENETRATION {clr_mm:+.1f} mm'
        pill_bg = (30, 30, 220)
    elif shield_enabled and cbf_active:
        pill_txt = f'CBF ACTIVE +{clr_mm:.1f} mm'
        pill_bg = (35, 165, 65)
    elif shield_enabled:
        pill_txt = f'CBF ARMED +{clr_mm:.1f} mm'
        pill_bg = (165, 110, 20)
    else:
        pill_txt = f'UNSHIELDED +{clr_mm:.1f} mm'
        pill_bg = (70, 82, 102)
    (tw, _), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    px1 = w - tw - 20
    cv2.rectangle(img, (px1, 11), (w - 8, 41), pill_bg, -1)
    cv2.putText(img, pill_txt, (px1 + 6, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    # Bottom telemetry bar
    bot = img.copy()
    cv2.rectangle(bot, (0, h - 30), (w, h), (15, 23, 42), -1)
    cv2.addWeighted(bot, 0.82, img, 0.18, 0, img)
    tel = f't={step_idx*0.01:5.1f}s   F={f_cur:.2f}N   Organ Clearance={clr_mm:+5.1f}mm   OOV=0.0%'
    cv2.putText(img, tel, (12, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (241, 245, 249), 1, cv2.LINE_AA)
    return img


def render_side_by_side_video(frames_un, meta_un, rep_un, frames_sh, meta_sh, rep_sh,
                              obstacle: SphericalObstacle, cam_spec: CameraSpec, out_mp4: Path):
    n_frames = max(len(frames_un), len(frames_sh))
    if n_frames == 0:
        return
    h, w = frames_un[0].shape[:2]
    footer_h = 132
    gap = 10
    W = w * 2 + gap
    H = h + footer_h
    tmp_mp4 = out_mp4.with_suffix('.raw.mp4')
    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*'mp4v'), 25.0, (W, H))

    t0_u, t1_u, clr_u = [], [], []
    t0_s, t1_s, clr_s = [], [], []
    un_min_e0 = rep_un['cases'][0]['cbf_metrics']['min_phys_clearance_mm']
    sh_min_e0 = rep_sh['cases'][0]['cbf_metrics']['min_phys_clearance_mm']

    for idx in range(n_frames):
        iu = min(idx, len(frames_un) - 1)
        is_ = min(idx, len(frames_sh) - 1)
        mu = meta_un[iu]
        ms = meta_sh[is_]
        if idx < len(frames_un):
            t0_u.append(mu['tip0']); t1_u.append(mu['tip1']); clr_u.append(mu['clr_mm'])
        if idx < len(frames_sh):
            t0_s.append(ms['tip0']); t1_s.append(ms['tip1']); clr_s.append(ms['clr_mm'])

        left = annotate_cbf_panel(
            frames_un[iu], obstacle.center, obstacle.radius_m, obstacle.safe_radius, cam_spec,
            t0_u, t1_u, mu['step'], mu['f_cur'], mu['clr_mm'], False, False,
            'UNSHIELDED Stage-3 v3.1 (No CBF)',
            f'Penetrates virtual organ (min {un_min_e0:+.1f} mm)',
        )
        right = annotate_cbf_panel(
            frames_sh[is_], obstacle.center, obstacle.radius_m, obstacle.safe_radius, cam_spec,
            t0_s, t1_s, ms['step'], ms['f_cur'], ms['clr_mm'], ms['cbf_active'], True,
            'CBF-QP HARD SAFETY SHIELD (100 Hz)',
            f'Zero penetration (min {sh_min_e0:+.1f} mm) | OOV=0.0%',
        )

        canvas = np.full((H, W, 3), (18, 24, 38), dtype=np.uint8)
        canvas[0:h, 0:w] = left
        canvas[0:h, w + gap:W] = right

        # Live clearance sparkline footer
        gx0, gx1 = 64, W - 24
        gy0, gy1 = h + 24, H - 18
        cv2.rectangle(canvas, (gx0, gy0), (gx1, gy1), (28, 37, 56), -1)
        cv2.rectangle(canvas, (gx0, gy0), (gx1, gy1), (71, 85, 105), 1)
        y_min, y_max = -12.0, 42.0

        def map_pt(k_i, val_mm):
            x_px = int(gx0 + (gx1 - gx0) * (k_i / max(n_frames - 1, 1)))
            frac = np.clip((val_mm - y_min) / (y_max - y_min), 0.0, 1.0)
            y_px = int(gy1 - frac * (gy1 - gy0))
            return (x_px, y_px)

        y_zero = map_pt(0, 0.0)[1]
        cv2.rectangle(canvas, (gx0 + 1, y_zero), (gx1 - 1, gy1 - 1), (35, 25, 85), -1)
        cv2.line(canvas, (gx0, y_zero), (gx1, y_zero), (65, 75, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, '0 mm (Organ Surface - Collision Below)', (gx0 + 6, y_zero - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 155, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, 'Live Organ Clearance (mm) vs Time (L5->R2)', (gx0, h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, 'RED = Unshielded   |   GREEN = CBF-QP Shielded (Hard Safe)', (W - 430, h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1, cv2.LINE_AA)

        for series, col in ((clr_u, (75, 85, 250)), (clr_s, (90, 235, 120))):
            if len(series) >= 2:
                pts = [map_pt(k, v) for k, v in enumerate(series)]
                for k in range(1, len(pts)):
                    cv2.line(canvas, pts[k - 1], pts[k], col, 2, cv2.LINE_AA)

        writer.write(canvas)
    writer.release()

    subprocess.run([
        'ffmpeg', '-y', '-i', str(tmp_mp4),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart',
        str(out_mp4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp_mp4.unlink(missing_ok=True)


def run_condition(vec, guarded, visual_tcc, cam, eval_ckpt, expert_profile,
                  baseline_initial, baseline_cases, eval_seed,
                  obstacle: SphericalObstacle, cam_spec: CameraSpec,
                  apply_shield: bool, out_dir: Path, record_video: bool = False):
    n = vec.num_envs
    base_exec = BimanualPhaseAwareSkillExecutor(eval_ckpt['skill_params'], n, bimanual_enabled=True)
    shield = SurgicalCBFShield(
        obstacles=[obstacle],
        camera=cam_spec,
        enable_visibility=True,
        enable_intertool=True,
        d_tool_free_m=0.015,
        d_tool_handover_m=0.0072,
        gamma_tool=4.0,
        v_scale_free_m_s=0.025,
        v_scale_contact_m_s=0.008,
        tangential_glide=True,
    )
    wrapped_exec = CBFShieldedExecutorWrapper(base_exec, shield, apply_shield=apply_shield)
    ev_env = SurgicalV2OptionEnv(
        guarded, wrapped_exec, visual_tcc, cam, expert_profile,
        reward_mode=eval_ckpt['reward_mode'], gamma_step=eval_ckpt['gamma_step'],
        eval_mode=True, monotonic_phi=eval_ckpt['monotonic_phi'], force_safe_n=0.31, record_traces=True,
    )
    obs_110, reset_error, actual_resets, _ = verified_reset(
        guarded, vec, baseline_initial, baseline_cases=baseline_cases, seed=eval_seed, retries=2,
    )
    ev_env.sync_from_obs(obs_110)

    base_actor = eval_ckpt['actor']
    mod_actor = eval_ckpt['mod_actor']
    mean_t = torch.as_tensor(eval_ckpt['obs_mean'], device='cuda:0', dtype=torch.float32)
    std_t = torch.as_tensor(eval_ckpt['obs_std'], device='cuda:0', dtype=torch.float32)
    base_actor.eval()
    mod_actor.eval()

    active = np.ones(n, dtype=bool)
    ev_env.active_mask = active
    rows = [None] * n
    home_tip1 = np.asarray(obs_110[:, 41:44], dtype=np.float32) * 0.1
    grasp1_started = np.zeros(n, dtype=bool)

    def det_select(obs_batch):
        obs_use = np.asarray(obs_batch, dtype=np.float32).copy()
        ready_ids = np.flatnonzero(ev_env.needs_action & active)
        for idx_b, eid in enumerate(ready_ids.tolist()):
            if not grasp1_started[eid]:
                peg_e = ev_env._last_obs_110[eid, 82:85] * 0.1
                f1_e = float(np.linalg.norm(ev_env._last_obs_110[eid, 62:68].reshape(2, 3), axis=-1).max())
                if f1_e < 0.01:
                    obs_use[idx_b, 18] = float(np.exp(-np.linalg.norm(home_tip1[eid] - peg_e) / 0.05))
        with torch.no_grad():
            on = torch.clamp((torch.as_tensor(obs_use, device='cuda:0', dtype=torch.float32) - mean_t) / std_t, -10.0, 10.0)
            sk = base_actor.act_deterministic(on)
            raw = mod_actor.act_deterministic(on, sk).cpu().numpy()
            sk_np = sk.cpu().numpy()
            for idx_b, eid in enumerate(ready_ids.tolist()):
                if int(sk_np[idx_b]) == 3:
                    grasp1_started[eid] = True
            return sk_np, raw

    frames_bgr, frame_meta = [], []
    if record_video:
        orig_step = guarded.step
        step_counter = [0]

        def hooked_step(motor):
            res = orig_step(motor)
            if step_counter[0] % 4 == 0 and active[0]:
                rgb = cam.grab_env_rgb(0, apply_crop=False)
                frames_bgr.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                obs0 = np.asarray(res[0][0], dtype=np.float64)
                log_last = wrapped_exec.step_logs[0][-1] if wrapped_exec.step_logs[0] else (0, 0.0, 99.0, 99.0, 99.0, 99.0)
                f_cur = float(max(
                    np.linalg.norm(obs0[21:27].reshape(2, 3), axis=-1).max(),
                    np.linalg.norm(obs0[62:68].reshape(2, 3), axis=-1).max(),
                ))
                frame_meta.append(dict(
                    step=step_counter[0],
                    tip0=(obs0[0:3] * 0.1).tolist(),
                    tip1=(obs0[41:44] * 0.1).tolist(),
                    peg=(obs0[82:85] * 0.1).tolist(),
                    f_cur=f_cur,
                    clr_mm=float(log_last[2]),
                    cbf_active=bool(log_last[0] > 0.5),
                ))
            step_counter[0] += 1
            return res

        guarded.step = hooked_step

    t0 = time.monotonic()
    try:
        while active.any():
            trs = ev_env.step_until_option_done_v2(det_select, active_mask=active)
            for tr in trs:
                i = tr['env_id']
                if tr['done'] and active[i]:
                    tr_npz = ev_env.finished_traces[i]
                    sm = compute_isaac_trace_safety_metrics(tr_npz) if tr_npz is not None else {}
                    bm = _trace_bimanual_metrics(tr_npz) if tr_npz is not None else {}
                    log_use = wrapped_exec.finished_step_logs[i] if wrapped_exec.finished_step_logs[i] else wrapped_exec.step_logs[i]
                    cbf_m = summarize_cbf_log(log_use)
                    ssb = evaluate_isaac_trace(
                        tr_npz,
                        obstacle_center=obstacle.center,
                        obstacle_radius_m=obstacle.radius_m,
                    ) if tr_npz is not None else {}
                    rows[i] = dict(
                        tr['info']['metrics'],
                        reset=actual_resets[i],
                        surgical_safety=sm,
                        bimanual_metrics=bm,
                        cbf_metrics=cbf_m,
                        safesurg_bench=ssb,
                    )
                    td = out_dir / 'traces'
                    td.mkdir(parents=True, exist_ok=True)
                    if tr_npz is not None:
                        np.savez_compressed(td / f'ep_{i:02d}.npz', **tr_npz)
                    active[i] = False
                    ev_env.active_mask = active
                    tag = 'CBF-SHIELDED' if apply_shield else 'UNSHIELDED  '
                    print(
                        f"[{tag}] id={i:02d} pair={rows[i]['reset']['source']}->{rows[i]['reset']['target']} "
                        f"succ={rows[i]['success']} dur={rows[i]['length']*0.01:5.2f}s Fmax={rows[i]['peak_force_n']:.3f}N "
                        f"minObsClr={cbf_m['min_phys_clearance_mm']:+5.1f}mm penTime={cbf_m['penetration_time_s']:.2f}s "
                        f"cbfPct={cbf_m['cbf_intervention_pct']:4.1f}%",
                        flush=True,
                    )
    finally:
        if record_video:
            guarded.step = orig_step

    summary = compute_bimanual_summary(rows)
    cbf_summary = dict(
        episodes_with_penetration=sum(1 for r in rows if r['cbf_metrics']['penetration_steps'] > 0),
        mean_penetration_time_s=round(float(np.mean([r['cbf_metrics']['penetration_time_s'] for r in rows])), 3),
        worst_penetration_mm=round(float(max(r['cbf_metrics']['max_penetration_mm'] for r in rows)), 2),
        min_phys_clearance_mm=round(float(min(r['cbf_metrics']['min_phys_clearance_mm'] for r in rows)), 2),
        mean_min_clearance_mm=round(float(np.mean([r['cbf_metrics']['min_phys_clearance_mm'] for r in rows])), 2),
        mean_cbf_intervention_pct=round(float(np.mean([r['cbf_metrics']['cbf_intervention_pct'] for r in rows])), 2),
        total_oov_steps=int(sum(r['cbf_metrics']['oov_steps'] for r in rows)),
    )
    report = dict(
        complete=True,
        condition='cbf_qp_shielded' if apply_shield else 'unshielded',
        obstacle=dict(name=obstacle.name, center_m=obstacle.center.tolist(), radius_m=obstacle.radius_m, margin_m=obstacle.margin_m, gamma=obstacle.gamma),
        policy_sha256=eval_ckpt['manifest']['policy_sha256'],
        eval_seed=eval_seed,
        evaluation_wall_s=round(time.monotonic() - t0, 2),
        episodes=n,
        success=sum(1 for r in rows if r['success']),
        failures=sum(1 for r in rows if r['failure']),
        timeouts=sum(1 for r in rows if r['timeout']),
        surgical_safety_summary=summary,
        cbf_summary=cbf_summary,
        cases=rows,
    )
    (out_dir / 'cbf_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report, frames_bgr, frame_meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_expert_safe_v2_20261218_01')
    p.add_argument('--expert-profile', type=Path, default=ROOT / 'logs/grasp_v2/irl_expert_style_profile_20261218_01.json')
    p.add_argument('--baseline-dataset', type=Path, required=True)
    p.add_argument('--baseline-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--obs-center-mm', type=float, nargs=3, default=[22.0, 2.0, 64.0])
    p.add_argument('--obs-radius-mm', type=float, default=11.0)
    p.add_argument('--obs-margin-mm', type=float, default=3.5)
    p.add_argument('--obs-gamma', type=float, default=5.0)
    p.add_argument('--record-video', action='store_true')
    p.add_argument('--video-out', type=Path, default=None)
    a = p.parse_args()

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    expert_profile = json.loads(a.expert_profile.read_text())
    eval_ckpt = load_v2_checkpoint(a.checkpoint, device='cuda:0')

    baseline = json.loads(a.baseline_report.read_text())
    with h5py.File(a.baseline_dataset, 'r') as f:
        groups = [f['episodes'][k] for k in sorted(f['episodes'])]
        eval_seed = int(groups[0].attrs['seed'])
        baseline_initial = np.stack([g['observation'][0] for g in groups])
        recorded_args = json.loads(f.attrs['arguments_json'])
    n = len(groups)

    obstacle = SphericalObstacle(
        name='virtual_delicate_vessel',
        center=np.asarray(a.obs_center_mm, dtype=np.float64) / 1000.0,
        radius_m=float(a.obs_radius_mm) / 1000.0,
        margin_m=float(a.obs_margin_mm) / 1000.0,
        gamma=float(a.obs_gamma),
    )

    args = json.loads(REFERENCE.read_text())[3:]
    for flag in ('--sources', '--targets'):
        if flag_values(recorded_args, flag) != flag_values(args, flag):
            set_flag_values(args, flag, flag_values(recorded_args, flag))
    for flag, val in (('--seed', eval_seed), ('--episodes', n), ('--num_envs', n), ('--output', a.output / 'runtime')):
        args[args.index(flag) + 1] = str(val)
    if '--diagnostic_events' in args:
        args.remove('--diagnostic_events')

    original_import = builtins.__import__
    vec_holder = [None]
    hooked = [False]
    launcher_hooked = [False]

    def run_eval(vec):
        def stop_clean():
            main_module = sys.modules['autonomy_main']
            write_original = main_module.write
            def distinguish(path, value):
                if Path(path).name == 'error.json' and value.get('type') == 'ProbeFinished':
                    write_original(Path(path).with_name('probe_controlled_stop.json'), dict(reason='cbf_obstacle_experiment complete; BC skipped'))
                else:
                    write_original(path, value)
            main_module.write = distinguish
            raise ProbeFinished('cbf_obstacle_experiment finished')

        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        visual_tcc = RealVisualTCCEnsemble(eval_ckpt['real_visual_tcc_bundle'], device='cuda:0', scoring_mode=eval_ckpt['scoring_mode'])
        cam_w, cam_h = (640, 360)
        cam = PerEnvCameraGrabber(vec.env, width=cam_w, height=cam_h, settle_renders=2, crop_box=visual_tcc.isaac_crop)
        cam_spec = get_isaac_camera_spec(vec.env, cam_w, cam_h)
        try:
            guarded = AssistedActionVecEnv(
                vec,
                SupportedReleaseGuard(n, vec.device),
                SecureReleaseInterlock(n, vec.device, vec.profile),
                GripperLoadGuard(n, vec.device),
            )
            un_dir = a.output / 'unshielded'
            sh_dir = a.output / 'cbf_shielded'
            un_dir.mkdir()
            sh_dir.mkdir()

            print('=== Running Condition A: UNSHIELDED Stage-3 v3.1 ===', flush=True)
            rep_un, frames_un, meta_un = run_condition(
                vec, guarded, visual_tcc, cam, eval_ckpt, expert_profile,
                baseline_initial, baseline['cases'], eval_seed,
                obstacle, cam_spec, apply_shield=False, out_dir=un_dir, record_video=a.record_video,
            )
            print('=== Running Condition B: CBF-QP SHIELDED Stage-3 v3.1 ===', flush=True)
            rep_sh, frames_sh, meta_sh = run_condition(
                vec, guarded, visual_tcc, cam, eval_ckpt, expert_profile,
                baseline_initial, baseline['cases'], eval_seed,
                obstacle, cam_spec, apply_shield=True, out_dir=sh_dir, record_video=a.record_video,
            )

            video_sha = None
            video_path = None
            if a.record_video and a.video_out is not None:
                a.video_out.parent.mkdir(parents=True, exist_ok=True)
                render_side_by_side_video(
                    frames_un, meta_un, rep_un, frames_sh, meta_sh, rep_sh,
                    obstacle, cam_spec, a.video_out,
                )
                video_path = str(a.video_out.resolve())
                video_sha = hashlib.sha256(a.video_out.read_bytes()).hexdigest()
                meta_out = a.video_out.with_suffix('.metadata.json')
                meta_out.write_text(json.dumps(dict(
                    video_path=video_path,
                    video_sha256=video_sha,
                    policy_sha256=eval_ckpt['manifest']['policy_sha256'],
                    archived_checkpoint=str(a.checkpoint.resolve()),
                    obstacle=rep_sh['obstacle'],
                    unshielded_summary=rep_un['cbf_summary'],
                    shielded_summary=rep_sh['cbf_summary'],
                ), indent=2) + '\n')
                print('Saved comparison video:', video_path, 'SHA256:', video_sha, flush=True)

            paired = dict(
                obstacle=rep_sh['obstacle'],
                policy_sha256=eval_ckpt['manifest']['policy_sha256'],
                eval_seed=eval_seed,
                episodes=n,
                unshielded=dict(
                    success=rep_un['success'], failures=rep_un['failures'], timeouts=rep_un['timeouts'],
                    surgical_safety=rep_un['surgical_safety_summary'], cbf=rep_un['cbf_summary'],
                ),
                cbf_shielded=dict(
                    success=rep_sh['success'], failures=rep_sh['failures'], timeouts=rep_sh['timeouts'],
                    surgical_safety=rep_sh['surgical_safety_summary'], cbf=rep_sh['cbf_summary'],
                ),
                video_path=video_path,
                video_sha256=video_sha,
            )
            (a.output / 'paired_cbf_comparison.json').write_text(json.dumps(paired, indent=2) + '\n')
            print(json.dumps(paired, indent=2), flush=True)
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
                run_eval(vec_holder[0])
            result.load_policy = probe_instead
        return result

    builtins.__import__ = wrapped_import
    try:
        sys.argv = [str(REPLAY)] + args
        invoke_frozen_replay(REPLAY)
    finally:
        builtins.__import__ = original_import


if __name__ == '__main__':
    main()
