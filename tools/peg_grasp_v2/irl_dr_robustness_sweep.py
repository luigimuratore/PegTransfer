#!/usr/bin/env python3
"""Escalating Domain-Randomization Robustness Stress-Test Sweep across archived Visual XIRL policies.

Tests any archived Real-dVRK Visual XIRL checkpoint (Stage-2 mono, High-DR 20-config, or Stage-3 v2 Expert-Safe)
at escalating XY & yaw perturbations inside verified physical hole clearance:
  - Level 0 (Nominal):    +-0.25 mm XY, +-1.0 deg yaw
  - Level 1 (Medium DR):  +-0.50 mm XY, +-3.0 deg yaw
  - Level 2 (High DR):    +-0.75 mm XY, +-5.0 deg yaw
  - Level 3 (Max-Clear):  +-1.00 mm XY, +-5.0 deg yaw (near physical 1.178 mm peg-hole limit!)

Uses identical seeds across policies for strict apples-to-apples comparison. Does NOT touch paper/ or SIL2 files.
"""
import argparse
import builtins
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_expert_safety_finetune_v2 import (
    PhaseAwareSkillExecutor,
    SurgicalV2OptionEnv,
    load_v2_checkpoint,
    raw_to_mod_params_v2,
)
from irl_expert_safety_metrics import compute_isaac_trace_safety_metrics
from irl_independent_experiment import REFERENCE, REPLAY, invoke_frozen_replay, set_flag_values
from irl_real_visual_tcc_experiment import (
    PerEnvCameraGrabber,
    ProbeFinished,
    RealVisualTCCEnsemble,
    VisualAsyncOptionEnv,
    load_real_visual_checkpoint,
)
from irl_tcc_skill_library import TCCDemoSkillExecutor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--stage', choices=('stage2', 'stage3_v2'), default='stage2')
    p.add_argument('--expert-profile', type=Path, default=Path('logs/grasp_v2/irl_expert_style_profile_20261218_01.json'))
    p.add_argument('--sources', nargs='+', default=['L5', 'L6', 'L4'])
    p.add_argument('--targets', nargs='+', default=['R2', 'R1', 'R3'])
    p.add_argument('--paired-posts', action='store_true')
    p.add_argument('--jitter-mm', type=float, required=True)
    p.add_argument('--yaw-deg', type=float, required=True)
    p.add_argument('--seed', type=int, default=98991)
    p.add_argument('--num-envs', type=int, default=12)
    p.add_argument('--episode-steps', type=int, default=9000)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)

    if a.stage == 'stage3_v2':
        ckpt = load_v2_checkpoint(a.checkpoint, device='cuda:0')
    else:
        ckpt = load_real_visual_checkpoint(a.checkpoint, device='cuda:0')
    expert_profile = json.loads(a.expert_profile.read_text()) if a.expert_profile.is_file() else {}

    args = json.loads(REFERENCE.read_text())[3:]
    set_flag_values(args, '--sources', list(a.sources))
    set_flag_values(args, '--targets', list(a.targets))
    if not a.paired_posts and '--paired_posts' in args:
        args.remove('--paired_posts')
    if '--diagnostic_events' in args:
        args.remove('--diagnostic_events')
    for flag, val in (
        ('--seed', a.seed),
        ('--episodes', a.num_envs),
        ('--num_envs', a.num_envs),
        ('--jitter_mm', a.jitter_mm),
        ('--yaw_deg', a.yaw_deg),
        ('--episode_steps', a.episode_steps),
        ('--output', a.output / 'runtime'),
    ):
        if flag in args:
            args[args.index(flag) + 1] = str(val)
        else:
            args.extend([flag, str(val)])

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
                    write_original(Path(path).with_name('probe_controlled_stop.json'), dict(reason='dr_sweep complete'))
                else:
                    write_original(path, value)
            main_module.write = distinguish
            raise ProbeFinished('dr_sweep finished')

        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        visual_tcc = RealVisualTCCEnsemble(ckpt['real_visual_tcc_bundle'], device='cuda:0', scoring_mode=ckpt['scoring_mode'])
        cam = PerEnvCameraGrabber(vec.env, width=640, height=360, settle_renders=2, crop_box=visual_tcc.isaac_crop)
        try:
            n = a.num_envs
            guarded = AssistedActionVecEnv(
                vec,
                SupportedReleaseGuard(n, vec.device),
                SecureReleaseInterlock(n, vec.device, vec.profile),
                GripperLoadGuard(n, vec.device),
            )
            vec.reset_rng.manual_seed(a.seed)
            if hasattr(vec, 'pair_cursor'):
                vec.pair_cursor = 0
            obs_110 = guarded.reset()
            resets = [dict(r) for r in vec.reset_records]

            mean_t = torch.as_tensor(ckpt['obs_mean'], device='cuda:0', dtype=torch.float32)
            std_t = torch.as_tensor(ckpt['obs_std'], device='cuda:0', dtype=torch.float32)
            actor = ckpt['actor']
            actor.eval()

            active = np.ones(n, dtype=bool)
            rows = [None] * n
            t0 = time.monotonic()

            if a.stage == 'stage3_v2':
                ex = PhaseAwareSkillExecutor(ckpt['skill_params'], n)
                env = SurgicalV2OptionEnv(
                    guarded, ex, visual_tcc, cam, expert_profile,
                    reward_mode=ckpt['reward_mode'], gamma_step=ckpt['gamma_step'],
                    eval_mode=True, monotonic_phi=ckpt['monotonic_phi'], force_safe_n=0.31, record_traces=True,
                )
                env.sync_from_obs(obs_110)
                env.active_mask = active
                mod_actor = ckpt['mod_actor']
                mod_actor.eval()

                def sel(obs_b):
                    with torch.no_grad():
                        on = torch.clamp((torch.as_tensor(obs_b, device='cuda:0', dtype=torch.float32) - mean_t) / std_t, -10.0, 10.0)
                        sk = actor.act_deterministic(on)
                        raw = mod_actor.act_deterministic(on, sk).cpu().numpy()
                        return sk.cpu().numpy(), raw

                while active.any():
                    for tr in env.step_until_option_done_v2(sel, active_mask=active):
                        i = tr['env_id']
                        if tr['done'] and active[i]:
                            sm = compute_isaac_trace_safety_metrics(env.finished_traces[i]) if env.finished_traces[i] else {}
                            rows[i] = dict(tr['info']['metrics'], reset=resets[i], surgical_safety=sm)
                            active[i] = False
                            env.active_mask = active
            else:
                ex = TCCDemoSkillExecutor(ckpt['skill_params'], n)
                env = VisualAsyncOptionEnv(
                    guarded, ex, visual_tcc, cam,
                    reward_mode=ckpt['reward_mode'], gamma_step=ckpt['gamma_step'],
                    eval_mode=True, monotonic_phi=ckpt['monotonic_phi'],
                )
                env.sync_from_obs(obs_110)
                env.active_mask = active

                def sel(obs_b):
                    with torch.no_grad():
                        on = torch.clamp((torch.as_tensor(obs_b, device='cuda:0', dtype=torch.float32) - mean_t) / std_t, -10.0, 10.0)
                        return actor.act_deterministic(on).cpu().numpy()

                while active.any():
                    for tr in env.step_until_option_done(sel, active_mask=active):
                        i = tr['env_id']
                        if tr['done'] and active[i]:
                            rows[i] = dict(tr['info']['metrics'], reset=resets[i])
                            active[i] = False
                            env.active_mask = active

            succ = sum(1 for r in rows if r['success'])
            fail = sum(1 for r in rows if r['failure'])
            to = sum(1 for r in rows if r['timeout'])
            fmax = float(max(r['peak_force_n'] for r in rows))
            succ_durs = [r['length'] / 100.0 for r in rows if r['success']]
            rep = dict(
                complete=True,
                checkpoint_name=ckpt['manifest']['checkpoint_name'],
                stage=a.stage,
                sources=list(a.sources),
                targets=list(a.targets),
                paired_posts=bool(a.paired_posts),
                jitter_mm=a.jitter_mm,
                yaw_deg=a.yaw_deg,
                seed=a.seed,
                episodes=n,
                success=succ,
                failures=fail,
                timeouts=to,
                max_force_n=round(fmax, 4),
                median_succ_dur_s=round(float(np.median(succ_durs)), 2) if succ_durs else None,
                wall_s=round(time.monotonic() - t0, 1),
                cases=rows,
            )
            (a.output / 'sweep_result.json').write_text(json.dumps(rep, indent=2, allow_nan=False) + '\n')
            print(f"[DR-SWEEP] {rep['checkpoint_name']} jitter={a.jitter_mm}mm yaw={a.yaw_deg}deg -> {succ}/{n} (fail={fail}, to={to}, Fmax={fmax:.3f}N)", flush=True)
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
