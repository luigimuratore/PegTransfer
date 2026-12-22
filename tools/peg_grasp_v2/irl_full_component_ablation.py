#!/usr/bin/env python3
"""Controlled 6-Condition Component Ablation Suite on Virgin Test 98701 (n=12 each, single Isaac Sim boot).

Evaluates the exact archived Stage-3 v2 checkpoint (`real_dvrk_visual_tcc_expert_safe_v2_20261218_01`)
with zero retraining and zero edits to locked SIL2 files, isolating each introduced surgical component:
  1. v2_wo_force_ceiling      : Stage-3 v2 without active gentle-grip force ceiling
  2. v2_wo_smooth_filter      : Stage-3 v2 without 15-step blend, low-pass tremor filter, and slew limiter
  3. v2_wo_phase_speed_split  : Stage-3 v2 with uniform speed (free_speed = near_speed)
  4. v3p1_window1_only        : Stage-3 v3.1 decoupled Bimanual with ONLY pre-handover PSM2 anticipation
  5. v3p1_window2_only        : Stage-3 v3.1 decoupled Bimanual with ONLY post-handover concurrent transit
  6. cbf_wo_tangential_glide  : 100 Hz CBF-QP on virtual organ [22, 2, 64] mm (r=11, margin=3.5) with tangential_glide=False
"""
import argparse
import builtins
import json
from pathlib import Path
import sys
import time
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/peg_grasp_v2'))
sys.path.insert(0, str(ROOT))

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_cbf_obstacle_experiment import (
    CBFShieldedExecutorWrapper,
    get_isaac_camera_spec,
    summarize_cbf_log,
)
from irl_expert_bimanual_v3 import (
    BimanualPhaseAwareSkillExecutor,
    _trace_bimanual_metrics,
    compute_bimanual_summary,
)
from irl_expert_safety_finetune_v2 import (
    POSE_CHANNELS,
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
    PerEnvCameraGrabber,
    ProbeFinished,
    RealVisualTCCEnsemble,
)
from irl_reset_verification import verified_reset
from irl_tcc_skill_library import (
    np_qapply,
    np_qcanon,
    np_qconj,
    np_qmul,
    np_qyaupright,
)
from surgical_cbf_shield import SphericalObstacle, SurgicalCBFShield


class AblatableBimanualPhaseExecutor(BimanualPhaseAwareSkillExecutor):
    """Exact Stage-3 v2 / v3.1 executor with clean component ablation toggles."""

    def __init__(
        self,
        skill_params,
        num_envs,
        enable_phase_split: bool = True,
        enable_force_ceiling: bool = True,
        enable_smooth_filter: bool = True,
        enable_window1: bool = False,
        enable_window2: bool = False,
    ):
        super().__init__(skill_params, num_envs, bimanual_enabled=(enable_window1 or enable_window2))
        self.enable_phase_split = bool(enable_phase_split)
        self.enable_force_ceiling = bool(enable_force_ceiling)
        self.enable_smooth_filter = bool(enable_smooth_filter)
        self.enable_window1 = bool(enable_window1)
        self.enable_window2 = bool(enable_window2)

    def act(self, obs_110, skills):
        from irl_tcc_skill_library import TCCDemoSkillExecutor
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

            # Window 1 (pre-handover PSM2 anticipation)
            if self.enable_window1 and sk in (0, 1, 2) and f1_max < 0.01:
                if sk == 0:
                    des_p1 = self.g1_p_ho + np.array([0.014, 0.0, self.pre_hover_z + 0.022], dtype=np.float32)
                    pace = 0.45
                elif sk == 1:
                    des_p1 = self.g1_p_ho + np.array([0.006, 0.0, self.pre_hover_z + 0.010], dtype=np.float32)
                    pace = 0.72
                else:
                    des_p1 = self.ho_hover_p.copy()
                    pace = 1.00
                d_des_t0 = float(np.linalg.norm(des_p1 - tip0))
                d_des_peg = float(np.linalg.norm(des_p1 - peg))
                if min(d_des_t0, d_des_peg, d_tools, d_t1_peg) < self.min_clear_m:
                    des_p1[2] = max(float(des_p1[2]), float(max(tip0[2], peg[2]) + 0.032))
                dp1, dq1 = self._pose_cmd(tip1[None], q1[None], des_p1[None], self.g1_q_ho[None])
                out[i, 7:10] = dp1[0] * pace
                out[i, 10:13] = dq1[0] * pace

            # Window 2 (post-handover concurrent transit)
            if self.enable_window2 and sk == 4:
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

            # Phase-aware vs uniform speed modulation
            if self.enable_phase_split:
                if self.enable_window1 or self.enable_window2:
                    is_near_0 = (d_t0_peg < 0.018) or (f0_max > 0.05)
                    is_near_1 = (d_t1_peg < 0.018) or (f1_max > 0.05)
                    out[i, 0:6] *= (near_spd if is_near_0 else free_spd)
                    out[i, 7:13] *= (near_spd if is_near_1 else free_spd)
                else:
                    is_near = (min(d_t0_peg, d_t1_peg) < 0.018) or (max(f0_max, f1_max) > 0.05)
                    out[i, POSE_CHANNELS] *= (near_spd if is_near else free_spd)
            else:
                # Uniform slow speed (no free/near phase split -> like Stage-3 v1 uniform)
                out[i, POSE_CHANNELS] *= near_spd

            # Active gentle-grip force ceiling
            if self.enable_force_ceiling:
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

            # Continuous 15-step blend + low-pass tremor filter + slew limiter
            if self.enable_smooth_filter and self.has_prev[i]:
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


def run_ablation_case(
    name: str,
    cfg: dict,
    vec,
    guarded,
    visual_tcc,
    cam,
    cam_spec,
    eval_ckpt,
    expert_profile,
    baseline_initial,
    baseline_cases,
    eval_seed: int,
    out_dir: Path,
):
    n = vec.num_envs
    base_exec = AblatableBimanualPhaseExecutor(
        eval_ckpt['skill_params'],
        n,
        enable_phase_split=cfg.get('enable_phase_split', True),
        enable_force_ceiling=cfg.get('enable_force_ceiling', True),
        enable_smooth_filter=cfg.get('enable_smooth_filter', True),
        enable_window1=cfg.get('enable_window1', False),
        enable_window2=cfg.get('enable_window2', False),
    )
    use_cbf = cfg.get('use_cbf', False)
    if use_cbf:
        obstacle = SphericalObstacle(
            name='virtual_delicate_vessel',
            center=np.array([0.022, 0.002, 0.064], dtype=np.float64),
            radius_m=0.011,
            margin_m=0.0035,
            gamma=5.0,
        )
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
            tangential_glide=cfg.get('tangential_glide', False),
        )
        exec_use = CBFShieldedExecutorWrapper(base_exec, shield, apply_shield=True)
    else:
        exec_use = base_exec

    ev_env = SurgicalV2OptionEnv(
        guarded, exec_use, visual_tcc, cam, expert_profile,
        reward_mode=eval_ckpt['reward_mode'], gamma_step=eval_ckpt['gamma_step'],
        eval_mode=True, monotonic_phi=eval_ckpt['monotonic_phi'], force_safe_n=0.31, record_traces=True,
    )
    obs_110, reset_err, actual_resets, _ = verified_reset(
        guarded, vec, baseline_initial, baseline_cases=baseline_cases, seed=eval_seed, retries=2,
    )
    ev_env.sync_from_obs(obs_110)

    base_actor = eval_ckpt['actor']
    mod_actor = eval_ckpt['mod_actor']
    mean_t = torch.as_tensor(eval_ckpt['obs_mean'], device='cuda:0', dtype=torch.float32)
    std_t = torch.as_tensor(eval_ckpt['obs_std'], device='cuda:0', dtype=torch.float32)
    base_actor.eval()
    mod_actor.eval()

    decouple = bool(cfg.get('decouple_obs', False))
    active = np.ones(n, dtype=bool)
    ev_env.active_mask = active
    rows = [None] * n
    home_tip1 = np.asarray(obs_110[:, 41:44], dtype=np.float32) * 0.1
    grasp1_started = np.zeros(n, dtype=bool)

    def det_select(obs_batch):
        obs_use = np.asarray(obs_batch, dtype=np.float32).copy()
        if decouple:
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
            if decouple:
                ready_ids = np.flatnonzero(ev_env.needs_action & active)
                for idx_b, eid in enumerate(ready_ids.tolist()):
                    if int(sk_np[idx_b]) == 3:
                        grasp1_started[eid] = True
            return sk_np, raw

    t0 = time.monotonic()
    print(f'=== Ablation [{name}] ===', flush=True)
    while active.any():
        trs = ev_env.step_until_option_done_v2(det_select, active_mask=active)
        for tr in trs:
            i = tr['env_id']
            if tr['done'] and active[i]:
                tr_npz = ev_env.finished_traces[i]
                sm = compute_isaac_trace_safety_metrics(tr_npz) if tr_npz is not None else {}
                bm = _trace_bimanual_metrics(tr_npz) if tr_npz is not None else {}
                extra = {}
                if use_cbf:
                    log_use = exec_use.finished_step_logs[i] if exec_use.finished_step_logs[i] else exec_use.step_logs[i]
                    extra['cbf_metrics'] = summarize_cbf_log(log_use)
                rows[i] = dict(
                    tr['info']['metrics'],
                    reset=actual_resets[i],
                    surgical_safety=sm,
                    bimanual_metrics=bm,
                    **extra,
                )
                active[i] = False
                ev_env.active_mask = active
                cbf_str = f" minObs={extra['cbf_metrics']['min_phys_clearance_mm']:+.1f}mm" if use_cbf else ''
                print(
                    f"  [{name}] id={i:02d} {rows[i]['reset']['source']}->{rows[i]['reset']['target']} "
                    f"succ={rows[i]['success']} fail={rows[i]['failure']} dur={rows[i]['length']*0.01:5.1f}s "
                    f"Fmax={rows[i]['peak_force_n']:.3f}N FTP={bm.get('ftp_total_ns', 0):.2f} "
                    f"Biman={bm.get('bimanual_ratio', 0):.2f} cmdRms={sm.get('cmd_roughness_rms', 0):.4f} "
                    f"SPARC={sm.get('sparc_mean', 0):.1f}{cbf_str}",
                    flush=True,
                )

    summary = compute_bimanual_summary(rows)
    cbf_summary = None
    if use_cbf:
        cbf_summary = dict(
            episodes_with_penetration=sum(1 for r in rows if r['cbf_metrics']['penetration_steps'] > 0),
            worst_penetration_mm=round(float(max(r['cbf_metrics']['max_penetration_mm'] for r in rows)), 2),
            min_phys_clearance_mm=round(float(min(r['cbf_metrics']['min_phys_clearance_mm'] for r in rows)), 2),
            mean_cbf_intervention_pct=round(float(np.mean([r['cbf_metrics']['cbf_intervention_pct'] for r in rows])), 2),
            total_oov_steps=int(sum(r['cbf_metrics']['oov_steps'] for r in rows)),
        )
    rep = dict(
        complete=True,
        ablation_name=name,
        config=cfg,
        eval_seed=eval_seed,
        reset_error=reset_err,
        wall_s=round(time.monotonic() - t0, 2),
        episodes=n,
        success=sum(1 for r in rows if r['success']),
        failures=sum(1 for r in rows if r['failure']),
        timeouts=sum(1 for r in rows if r['timeout']),
        surgical_safety_summary=summary,
        cbf_summary=cbf_summary,
        cases=rows,
    )
    (out_dir / f'ablation_{name}.json').write_text(json.dumps(rep, indent=2, allow_nan=False) + '\n')
    print(
        f'>>> DONE [{name}]: {rep["success"]}/{n} succ, {rep["failures"]} fail, {rep["timeouts"]} TO | '
        f'dur={summary.get("succ_mean_duration_s")}s Fmax={summary.get("succ_max_force_n")}N '
        f'cmdRms={summary.get("succ_mean_cmd_roughness")} SPARC={summary.get("succ_mean_sparc")} '
        f'Biman={summary.get("succ_mean_bimanual_ratio")} ({rep["wall_s"]}s)',
        flush=True,
    )
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_expert_safe_v2_20261218_01')
    p.add_argument('--expert-profile', type=Path, default=ROOT / 'logs/grasp_v2/irl_expert_style_profile_20261218_01.json')
    p.add_argument('--baseline-dataset', type=Path, default=ROOT / 'logs/grasp_v2/irl_virgin_test_bc_20261209_01/trajectories_seed98701.h5')
    p.add_argument('--baseline-report', type=Path, default=ROOT / 'logs/grasp_v2/irl_virgin_test_bc_20261209_01/eval_seed98701/evaluation.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--only', type=str, default=None, help='Run a single named ablation condition')
    p.add_argument('--resume', action='store_true', help='Allow existing output directory and skip completed conditions')
    a = p.parse_args()

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=a.resume)
    expert_profile = json.loads(a.expert_profile.read_text())
    eval_ckpt = load_v2_checkpoint(a.checkpoint, device='cuda:0')

    baseline = json.loads(a.baseline_report.read_text())
    with h5py.File(a.baseline_dataset, 'r') as f:
        groups = [f['episodes'][k] for k in sorted(f['episodes'])]
        eval_seed = int(groups[0].attrs['seed'])
        baseline_initial = np.stack([g['observation'][0] for g in groups])
        recorded_args = json.loads(f.attrs['arguments_json'])
    n = len(groups)

    args = json.loads(REFERENCE.read_text())[3:]
    for flag in ('--sources', '--targets'):
        if flag_values(recorded_args, flag) != flag_values(args, flag):
            set_flag_values(args, flag, flag_values(recorded_args, flag))
    runtime_dir = a.output / (f'runtime_{a.only}' if a.only else 'runtime')
    for flag, val in (('--seed', eval_seed), ('--episodes', n), ('--num_envs', n), ('--output', runtime_dir)):
        args[args.index(flag) + 1] = str(val)
    if '--diagnostic_events' in args:
        args.remove('--diagnostic_events')

    conditions = [
        ('v2_wo_force_ceiling', dict(enable_phase_split=True, enable_force_ceiling=False, enable_smooth_filter=True, enable_window1=False, enable_window2=False, decouple_obs=False)),
        ('v2_wo_smooth_filter', dict(enable_phase_split=True, enable_force_ceiling=True, enable_smooth_filter=False, enable_window1=False, enable_window2=False, decouple_obs=False)),
        ('v2_wo_phase_speed_split', dict(enable_phase_split=False, enable_force_ceiling=True, enable_smooth_filter=True, enable_window1=False, enable_window2=False, decouple_obs=False)),
        ('v3p1_window1_only', dict(enable_phase_split=True, enable_force_ceiling=True, enable_smooth_filter=True, enable_window1=True, enable_window2=False, decouple_obs=True)),
        ('v3p1_window2_only', dict(enable_phase_split=True, enable_force_ceiling=True, enable_smooth_filter=True, enable_window1=False, enable_window2=True, decouple_obs=True)),
        ('cbf_wo_tangential_glide', dict(enable_phase_split=True, enable_force_ceiling=True, enable_smooth_filter=True, enable_window1=True, enable_window2=True, decouple_obs=True, use_cbf=True, tangential_glide=False)),
    ]

    original_import = builtins.__import__
    vec_holder = [None]
    hooked = [False]
    launcher_hooked = [False]

    def run_all(vec):
        def stop_clean():
            main_module = sys.modules['autonomy_main']
            write_original = main_module.write
            def distinguish(path, value):
                if Path(path).name == 'error.json' and value.get('type') == 'ProbeFinished':
                    write_original(Path(path).with_name('probe_controlled_stop.json'), dict(reason='full_component_ablation complete; BC skipped'))
                else:
                    write_original(path, value)
            main_module.write = distinguish
            raise ProbeFinished('full_component_ablation finished')

        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        visual_tcc = RealVisualTCCEnsemble(eval_ckpt['real_visual_tcc_bundle'], device='cuda:0', scoring_mode=eval_ckpt['scoring_mode'])
        cam = PerEnvCameraGrabber(vec.env, width=640, height=360, settle_renders=2, crop_box=visual_tcc.isaac_crop)
        cam_spec = get_isaac_camera_spec(vec.env, 640, 360)
        try:
            guarded = AssistedActionVecEnv(
                vec,
                SupportedReleaseGuard(n, vec.device),
                SecureReleaseInterlock(n, vec.device, vec.profile),
                GripperLoadGuard(n, vec.device),
            )
            for cname, ccfg in conditions:
                if a.only and cname != a.only:
                    continue
                target_json = a.output / f'ablation_{cname}.json'
                if a.resume and target_json.exists():
                    print(f'=== Skipping already-completed [{cname}] ===', flush=True)
                    continue
                run_ablation_case(
                    cname, ccfg, vec, guarded, visual_tcc, cam, cam_spec,
                    eval_ckpt, expert_profile, baseline_initial, baseline['cases'], eval_seed, a.output,
                )
            # Rebuild combined summary from all completed ablation JSONs on disk
            results = {}
            for cname, _ in conditions:
                jp = a.output / f'ablation_{cname}.json'
                if jp.exists():
                    d = json.loads(jp.read_text())
                    results[cname] = {k: v for k, v in d.items() if k != 'cases'}
            summary_all = dict(
                complete=(len(results) == len(conditions)),
                eval_seed=eval_seed,
                episodes=n,
                policy_sha256=eval_ckpt['manifest']['policy_sha256'],
                ablations=results,
            )
            (a.output / 'full_ablation_summary.json').write_text(json.dumps(summary_all, indent=2) + '\n')
            print(f'Updated full_ablation_summary.json ({len(results)}/{len(conditions)} complete)', flush=True)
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
                run_all(vec_holder[0])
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
