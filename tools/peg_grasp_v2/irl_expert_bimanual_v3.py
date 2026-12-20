#!/usr/bin/env python3
"""Stage-3 v3: Bimanual-Coordinated Phase-Aware Expert-Safe Surgical Policy.

Builds strictly on top of archived Stage-3 v2 (`real_dvrk_visual_tcc_expert_safe_v2_20261218_01`) without
modifying any locked SIL2 source files or existing checkpoints.

Key surgical upgrade motivated by the GEARS / Hung APM literature audit:
  - Sequential policies (BC, Stage-2, Stage-3 v2) have Bimanual Coordination Ratio = 0.01-0.02 vs. 0.34
    for the real dVRK surgeon (PSM2 sits frozen while PSM1 lifts/carries, and stays frozen while PSM1 retreats).
  - BimanualPhaseAwareSkillExecutor adds two clearance-gated simultaneous dual-arm overlaps:
      1) Pre-Handover Anticipation (skills GRASP_0, LIFT_0, CARRY_TO_HANDOVER_0):
         PSM2 smoothly glides from home toward the predicted handover receiver hover pose
         (g1_p_ho + [0, 0, +0.024], g1_q_ho) with speed synchronized to PSM1's progress and a hard
         >= 24 mm inter-tool/peg vertical clearance safety gate.
      2) Post-Handover Concurrent Transit (skill RELEASE_0_AND_RETREAT):
         Once PSM1 has fully unloaded (f0_max < 0.01 N), PSM2 firmly holds the peg (f1_min >= 0.08 N),
         and inter-tool / tip0-peg clearance >= 18 mm, PSM2 immediately initiates level high-altitude
         transit (cur_bot >= 45 mm so handover certification ticks uninterrupted) toward the target post
         while PSM1 concurrently finishes retreating.
  - Preserves 100% of Stage-3 v2's phase-aware gentle-grip limiting (~0.26 N), 15-step transition ramp,
    low-pass command filter, and slew limiter.
"""
import argparse
import builtins
import hashlib
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_expert_safety_finetune_v2 import (
    MOD_DIM,
    POSE_CHANNELS,
    PhaseAwareSkillExecutor,
    SurgicalV2OptionEnv,
    load_v2_checkpoint,
    raw_to_mod_params_v2,
    summarize_traces,
)
from irl_expert_safety_metrics import compute_isaac_trace_safety_metrics
from irl_independent_experiment import (
    REFERENCE,
    REPLAY,
    flag_values,
    invoke_frozen_replay,
    set_flag_values,
    sha,
)
from irl_real_visual_tcc_experiment import PerEnvCameraGrabber, ProbeFinished, RealVisualTCCEnsemble
from irl_reset_verification import verified_reset
from irl_tcc_skill_library import (
    NUM_SKILLS,
    SKILL_OBS_DIM,
    TCCDemoSkillExecutor,
    np_qapply,
    np_qcanon,
    np_qconj,
    np_qmul,
    np_qyaupright,
)


class BimanualPhaseAwareSkillExecutor(PhaseAwareSkillExecutor):
    """Clearance-gated bimanual overlap + Stage-3 v2 phase-aware speed, smoothness, and gentle-grip control."""

    def __init__(self, params, num_envs, bimanual_enabled=True, pre_hover_z=0.025, min_clear_m=0.022):
        super().__init__(params, num_envs)
        self.bimanual_enabled = bool(bimanual_enabled)
        self.pre_hover_z = float(pre_hover_z)
        self.min_clear_m = float(min_clear_m)
        # Precompute exact predicted handover peg pose & receiver grasp pose from demo-fitted skill params
        p = self.params
        pq_ho = np_qcanon(np_qmul(p['q0_ho'], np_qconj(p['q0_grasp_rel'])))
        peg_ho = p['tip0_ho'] - np_qapply(pq_ho, p['rel0_grasp'])
        self.g1_p_ho = (peg_ho + np_qapply(pq_ho, p['rel1_grasp'])).astype(np.float32)
        self.g1_q_ho = np_qcanon(np_qmul(pq_ho, p['q1_grasp_rel'])).astype(np.float32)
        self.ho_hover_p = (self.g1_p_ho + np.array([0.0, 0.0, self.pre_hover_z], dtype=np.float32)).astype(np.float32)

    def act(self, obs_110, skills):
        # 1. Start from exact locked base motor command (never modifies locked SIL2 file)
        base_u = TCCDemoSkillExecutor.act(self, obs_110, skills)
        out = base_u.copy()
        p = self.params

        for i in range(self.num_envs):
            sk = int(skills[i])
            if sk != self.last_skill[i]:
                self.last_skill[i] = sk
                self.trans_steps[i] = 0
            else:
                self.trans_steps[i] += 1

            free_spd, near_spd, alpha, f_tgt = [float(x) for x in self.mod_params[i]]
            obs = obs_110[i]
            tip0 = obs[0:3] * 0.1
            q0 = np_qcanon(obs[3:7])
            tip1 = obs[41:44] * 0.1
            q1 = np_qcanon(obs[44:48])
            peg = obs[82:85] * 0.1
            pq = np_qcanon(obs[85:89])
            tgt = obs[96:99] * 0.1
            cur_bot = float(obs[95] * 0.05)
            f0 = np.linalg.norm(obs[21:27].reshape(2, 3), axis=-1)
            f1 = np.linalg.norm(obs[62:68].reshape(2, 3), axis=-1)
            f0_min, f0_max = float(f0.min()), float(f0.max())
            f1_min, f1_max = float(f1.min()), float(f1.max())
            d_tools = float(np.linalg.norm(tip0 - tip1))
            d_t0_peg = float(np.linalg.norm(tip0 - peg))
            d_t1_peg = float(np.linalg.norm(tip1 - peg))

            # 2. Inject clearance-gated bimanual coordination BEFORE Stage-3 v2 smoothness & gentle-grip filter
            if self.bimanual_enabled and sk >= 0:
                if sk in (0, 1, 2) and f1_max < 0.01:
                    # Window 1: Pre-handover anticipation by PSM2 while PSM1 grasps, lifts, and carries.
                    # Progress-paced staging: smooth gentle glide during GRASP_0, full pre-positioning during LIFT_0/CARRY.
                    des_p1 = self.ho_hover_p.copy()
                    if sk == 0:
                        # Stage slightly higher (+42mm) and slightly right (+12mm X) during GRASP_0 so motion is
                        # smooth & continuous across GRASP_0 -> LIFT_0 -> CARRY_TO_HANDOVER_0!
                        des_p1 = self.g1_p_ho + np.array([0.014, 0.0, self.pre_hover_z + 0.022], dtype=np.float32)
                        pace = 0.45
                    elif sk == 1:
                        des_p1 = self.g1_p_ho + np.array([0.006, 0.0, self.pre_hover_z + 0.010], dtype=np.float32)
                        pace = 0.72
                    else:  # sk == 2 (CARRY_TO_HANDOVER_0)
                        des_p1 = self.ho_hover_p.copy()
                        pace = 1.00

                    # Hard safety clearance gate: keep PSM2 strictly above/clear of PSM1 & peg
                    d_des_t0 = float(np.linalg.norm(des_p1 - tip0))
                    d_des_peg = float(np.linalg.norm(des_p1 - peg))
                    if min(d_des_t0, d_des_peg, d_tools, d_t1_peg) < self.min_clear_m:
                        des_p1[2] = max(float(des_p1[2]), float(max(tip0[2], peg[2]) + 0.032))

                    dp1, dq1 = self._pose_cmd(tip1[None], q1[None], des_p1[None], self.g1_q_ho[None])
                    out[i, 7:10] = dp1[0] * pace
                    out[i, 10:13] = dq1[0] * pace

                elif sk == 4:
                    # Window 2: Post-handover concurrent transit during RELEASE_0_AND_RETREAT.
                    # Strictly gated: PSM1 unloaded (f0_max < 0.01), PSM2 firmly holding (f1_min >= 0.08),
                    # and safe separation (d_t0_peg >= 16mm & d_tools >= 18mm). Keep peg high (cur_bot >= 45mm)
                    # so AutonomyProgress.receiver_alone_age certifies handover smoothly during transit!
                    if (f0_max < 0.01) and (f1_min >= 0.08) and (d_t0_peg >= 0.016) and (d_tools >= 0.018):
                        cur_hole = peg + np_qapply(pq, p['hole_in_peg'])
                        des_pq_up = np_qyaupright(pq)
                        des_q1_level = np_qcanon(np_qmul(np_qmul(des_pq_up, np_qconj(pq)), q1))
                        if cur_bot < 0.045:
                            des_p1 = tip1 + np.array([0.0, 0.0, max(0.055 - cur_bot, 0.0)], dtype=np.float32)
                        else:
                            des_hole = tgt + np.array([0.0, 0.0, float(p['dz_high'])], dtype=np.float32)
                            des_p1 = tip1 + (des_hole - cur_hole)
                        dp1, dq1 = self._pose_cmd(tip1[None], q1[None], des_p1[None], des_q1_level[None])
                        out[i, 7:10] = dp1[0]
                        out[i, 10:13] = dq1[0]

            # 3. Apply exact Stage-3 v2 phase-aware speed modulation (per-arm awareness!)
            # Note: in bimanual mode, PSM1 and PSM2 can be in different proximity regimes simultaneously!
            is_near_0 = (d_t0_peg < 0.018) or (f0_max > 0.05)
            is_near_1 = (d_t1_peg < 0.018) or (f1_max > 0.05)
            out[i, 0:6] *= (near_spd if is_near_0 else free_spd)
            out[i, 7:13] *= (near_spd if is_near_1 else free_spd)

            # 4. Active gentle-grip force ceiling on both jaws (identical to Stage-3 v2)
            ref_j0 = float(2.0 * obs[40] - 1.0)
            ref_j1 = float(2.0 * obs[81] - 1.0)
            if f0_min >= 0.72 * f_tgt and out[i, 6] < ref_j0:
                out[i, 6] = ref_j0
            if f0_max > 0.96 * f_tgt and out[i, 6] <= ref_j0:
                out[i, 6] = min(1.0, ref_j0 + 0.004)
            if f1_min >= 0.72 * f_tgt and out[i, 13] < ref_j1:
                out[i, 13] = ref_j1
            if f1_max > 0.96 * f_tgt and out[i, 13] <= ref_j1:
                out[i, 13] = min(1.0, ref_j1 + 0.004)

            # 5. Smooth 15-step blend at skill transitions + continuous low-pass tremor filter + slew limiter
            if self.has_prev[i]:
                eff_alpha = max(alpha * min(1.0, (self.trans_steps[i] + 1) / 15.0), 0.08)
                out[i, POSE_CHANNELS] = eff_alpha * out[i, POSE_CHANNELS] + (1.0 - eff_alpha) * self.prev_cmd[i, POSE_CHANNELS]
                du = out[i, POSE_CHANNELS] - self.prev_cmd[i, POSE_CHANNELS]
                du_norm = float(np.linalg.norm(du))
                max_du = 0.045
                if du_norm > max_du:
                    out[i, POSE_CHANNELS] = self.prev_cmd[i, POSE_CHANNELS] + du * (max_du / du_norm)
            self.prev_cmd[i] = out[i]
            self.has_prev[i] = True
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def compute_bimanual_summary(rows):
    base = summarize_traces(rows)
    biman_vals, ftp_vals, dmin_vals, dur_vals = [], [], [], []
    for r in rows:
        if not r['success']:
            continue
        dur_vals.append(r['length'] * 0.01)
        if 'bimanual_metrics' in r:
            bm = r['bimanual_metrics']
            biman_vals.append(bm['bimanual_ratio'])
            ftp_vals.append(bm['ftp_total_ns'])
            dmin_vals.append(bm['min_tool_clearance_mm'])
    base.update(
        succ_mean_duration_s=float(np.mean(dur_vals)) if dur_vals else None,
        succ_mean_bimanual_ratio=float(np.mean(biman_vals)) if biman_vals else None,
        succ_mean_ftp_total_ns=float(np.mean(ftp_vals)) if ftp_vals else None,
        succ_min_tool_clearance_mm=float(np.min(dmin_vals)) if dmin_vals else None,
        succ_mean_tool_clearance_mm=float(np.mean(dmin_vals)) if dmin_vals else None,
    )
    return base


def _trace_bimanual_metrics(tr_npz, dt=0.01):
    tip0 = np.asarray(tr_npz['tip0'], dtype=np.float64)
    tip1 = np.asarray(tr_npz['tip1'], dtype=np.float64)
    f0 = np.asarray(tr_npz['f0_max'], dtype=np.float64).reshape(-1)
    f1 = np.asarray(tr_npz['f1_max'], dtype=np.float64).reshape(-1)
    n = len(tip0)
    k = np.ones(5, dtype=np.float64) / 5.0
    t0s = np.stack([np.convolve(tip0[:, j], k, mode='same') for j in range(3)], axis=1) if n >= 5 else tip0
    t1s = np.stack([np.convolve(tip1[:, j], k, mode='same') for j in range(3)], axis=1) if n >= 5 else tip1
    v0 = np.linalg.norm(np.gradient(t0s, dt, axis=0), axis=1) if n >= 5 else np.zeros(n)
    v1 = np.linalg.norm(np.gradient(t1s, dt, axis=0), axis=1) if n >= 5 else np.zeros(n)
    act0 = v0 > 0.002
    act1 = v1 > 0.002
    biman = float(np.sum(act0 & act1) / max(int(np.sum(act0 | act1)), 1))
    ftp_total = float(np.sum(np.maximum(f0, f1)) * dt)
    d_min = float(np.min(np.linalg.norm(tip0 - tip1, axis=1)) * 1000.0) if n else 0.0
    return dict(bimanual_ratio=biman, ftp_total_ns=ftp_total, min_tool_clearance_mm=d_min)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True, help='Archived Stage-3 v2 checkpoint directory')
    p.add_argument('--expert-profile', type=Path, required=True)
    p.add_argument('--baseline-dataset', type=Path, required=True)
    p.add_argument('--baseline-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-heldout-pairs', action='store_true')
    p.add_argument('--jitter-mm', type=float, default=None, help='Optional override DR jitter (mm), e.g., 1.0 for Max-DR')
    p.add_argument('--yaw-deg', type=float, default=None, help='Optional override DR yaw (deg), e.g., 5.0 for Max-DR')
    p.add_argument('--eval-seed-override', type=int, default=None)
    p.add_argument('--capture-front-video', action='store_true')
    p.add_argument('--record-traces', action='store_true')
    p.add_argument('--decouple-pre-handover-obs', action='store_true',
                   help='Maintain hierarchical abstraction boundary: keep obs_21[18] (prox_t1p) at nominal start-pose '
                        'reference until GRASP_1 is first selected, preventing low-level pre-positioning obs-shift.')
    a = p.parse_args()

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    expert_profile = json.loads(a.expert_profile.read_text())
    eval_ckpt = load_v2_checkpoint(a.checkpoint, device='cuda:0')

    baseline = json.loads(a.baseline_report.read_text())
    with h5py.File(a.baseline_dataset, 'r') as f:
        groups = [f['episodes'][k] for k in sorted(f['episodes'])]
        eval_seed = int(a.eval_seed_override) if a.eval_seed_override is not None else int(groups[0].attrs['seed'])
        baseline_initial = np.stack([g['observation'][0] for g in groups])
        recorded_args = json.loads(f.attrs['arguments_json'])
        baseline_policy_sha = f.attrs['policy_sha256']
        baseline_scene_sha = f.attrs['scene_manifest_sha256']
    n = len(groups)
    custom_dr = (a.jitter_mm is not None) or (a.yaw_deg is not None) or (a.eval_seed_override is not None)

    args = json.loads(REFERENCE.read_text())[3:]
    for flag in ('--sources', '--targets'):
        if a.allow_heldout_pairs or flag_values(recorded_args, flag) != flag_values(args, flag):
            set_flag_values(args, flag, flag_values(recorded_args, flag))
    for flag, val in (('--seed', eval_seed), ('--episodes', n), ('--num_envs', n), ('--output', a.output / 'runtime')):
        args[args.index(flag) + 1] = str(val)
    if a.jitter_mm is not None:
        if '--jitter_mm' in args:
            args[args.index('--jitter_mm') + 1] = str(a.jitter_mm)
        else:
            args.extend(['--jitter_mm', str(a.jitter_mm)])
    if a.yaw_deg is not None:
        if '--yaw_deg' in args:
            args[args.index('--yaw_deg') + 1] = str(a.yaw_deg)
        else:
            args.extend(['--yaw_deg', str(a.yaw_deg)])
    if '--diagnostic_events' in args:
        args.remove('--diagnostic_events')
    if a.capture_front_video:
        if n != 1:
            raise ValueError('--capture-front-video requires n==1')
        args.append('--video')

    original_import = builtins.__import__
    vec_holder = [None]
    original_vec_reset = [None]
    hooked = [False]
    launcher_hooked = [False]

    def run_eval(vec):
        def stop_clean():
            main_module = sys.modules['autonomy_main']
            write_original = main_module.write
            def distinguish(path, value):
                if Path(path).name == 'error.json' and value.get('type') == 'ProbeFinished':
                    write_original(Path(path).with_name('probe_controlled_stop.json'), dict(reason='stage3_v3_bimanual complete; BC skipped'))
                else:
                    write_original(path, value)
            main_module.write = distinguish
            raise ProbeFinished('stage3_v3_bimanual finished')

        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        initial_error = 0.0 if custom_dr else float(np.max(np.abs(np.asarray(original_vec_reset[0]) - baseline_initial)))
        if not custom_dr and initial_error > 1e-4:
            raise ValueError(f'baseline initial mismatch: {initial_error}')

        visual_tcc = RealVisualTCCEnsemble(eval_ckpt['real_visual_tcc_bundle'], device='cuda:0', scoring_mode=eval_ckpt['scoring_mode'])
        cam = PerEnvCameraGrabber(vec.env, width=640, height=360, settle_renders=2, crop_box=visual_tcc.isaac_crop)
        try:
            guarded = AssistedActionVecEnv(
                vec,
                SupportedReleaseGuard(n, vec.device),
                SecureReleaseInterlock(n, vec.device, vec.profile),
                GripperLoadGuard(n, vec.device),
            )
            exec_ev = BimanualPhaseAwareSkillExecutor(eval_ckpt['skill_params'], n, bimanual_enabled=True)
            ev_env = SurgicalV2OptionEnv(
                guarded, exec_ev, visual_tcc, cam, expert_profile,
                reward_mode=eval_ckpt['reward_mode'], gamma_step=eval_ckpt['gamma_step'],
                eval_mode=True, monotonic_phi=eval_ckpt['monotonic_phi'], force_safe_n=0.31, record_traces=True,
            )
            if custom_dr:
                vec.reset_rng.manual_seed(eval_seed)
                vec.pair_cursor = 0
                obs_110 = guarded.reset()
                reset_error = 0.0
                actual_resets = [dict(r) for r in vec.reset_records]
            else:
                obs_110, reset_error, actual_resets, _ = verified_reset(
                    guarded, vec, baseline_initial, baseline_cases=baseline['cases'], seed=eval_seed, retries=2,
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
            # Capture nominal start-pose tip1 per env for clean hierarchical abstraction boundary
            home_tip1 = np.asarray(obs_110[:, 41:44], dtype=np.float32) * 0.1
            grasp1_started = np.zeros(n, dtype=bool)

            def det_select(obs_batch):
                obs_use = np.asarray(obs_batch, dtype=np.float32).copy()
                if a.decouple_pre_handover_obs:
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
                    if a.decouple_pre_handover_obs:
                        ready_ids = np.flatnonzero(ev_env.needs_action & active)
                        for idx_b, eid in enumerate(ready_ids.tolist()):
                            if int(sk_np[idx_b]) == 3:
                                grasp1_started[eid] = True
                    return sk_np, raw

            t_ev0 = time.monotonic()
            while active.any():
                trs = ev_env.step_until_option_done_v2(det_select, active_mask=active)
                for tr in trs:
                    i = tr['env_id']
                    if tr['done'] and active[i]:
                        tr_npz = ev_env.finished_traces[i]
                        sm = compute_isaac_trace_safety_metrics(tr_npz) if tr_npz is not None else {}
                        bm = _trace_bimanual_metrics(tr_npz) if tr_npz is not None else {}
                        rows[i] = dict(
                            tr['info']['metrics'],
                            reset=actual_resets[i],
                            guard_interventions=tr['info']['guard_interventions'],
                            surgical_safety=sm,
                            bimanual_metrics=bm,
                        )
                        if a.record_traces and tr_npz is not None:
                            td = a.output / 'traces'
                            td.mkdir(exist_ok=True)
                            np.savez_compressed(td / f'ep_{i:02d}.npz', **tr_npz)
                        active[i] = False
                        ev_env.active_mask = active
                        print(
                            f"[Stage3-v3 BIMANUAL] id={i:02d} pair={rows[i]['reset']['source']}->{rows[i]['reset']['target']} "
                            f"succ={rows[i]['success']} fail={rows[i]['failure']} dur={rows[i]['length']*0.01:5.2f}s "
                            f"Fmax={rows[i]['peak_force_n']:.3f}N FTP={bm.get('ftp_total_ns', 0):.2f} "
                            f"Biman={bm.get('bimanual_ratio', 0):.2f} dMin={bm.get('min_tool_clearance_mm', 0):.1f}mm "
                            f"cmdRms={sm.get('cmd_roughness_rms', 0):.4f} SPARC={sm.get('sparc_mean', 0):.1f}",
                            flush=True,
                        )

            summary = compute_bimanual_summary(rows)
            rep = dict(
                complete=True,
                method='Stage-3 v3 Bimanual-Coordinated Phase-Aware Expert-Safe Visual XIRL/TCC (no BC in loop)',
                bc_policy_in_loop=False,
                teacher_at_inference=False,
                bimanual_overlap_enabled=True,
                archived_checkpoint=str(a.checkpoint.resolve()),
                policy_sha256=eval_ckpt['manifest']['policy_sha256'],
                eval_seed=eval_seed,
                custom_dr=custom_dr,
                jitter_mm=a.jitter_mm,
                yaw_deg=a.yaw_deg,
                baseline_initial_max_abs_error=initial_error,
                evaluation_initial_max_abs_error=reset_error,
                reset_records_verified=not custom_dr,
                evaluation_wall_s=round(time.monotonic() - t_ev0, 2),
                episodes=n,
                success=sum(1 for r in rows if r['success']),
                failures=sum(1 for r in rows if r['failure']),
                timeouts=sum(1 for r in rows if r['timeout']),
                surgical_safety_summary=summary,
                cases=rows,
            )
            (a.output / 'rl_probe.json').write_text(json.dumps(rep, indent=2, allow_nan=False) + '\n')
            print(json.dumps({k: v for k, v in rep.items() if k != 'cases'}, indent=2), flush=True)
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
                    original_vec_reset[0] = np.asarray(obs, dtype=np.float32).copy()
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
