#!/usr/bin/env python3
"""Record a multi-position randomized robustness inference video from an archived Real-dVRK Visual XIRL/TCC checkpoint.

Strictly read-only with respect to archived weights and locked SIL2 sources (`bc_policy_in_loop=false`).
Tests multiple pegboard start->target pairs (known, unseen cross-pairs, and OOD posts) with randomized
XY offset and yaw perturbations, saving:
  - Raw frontal HD MP4 (runtime/inference_front.mp4)
  - Annotated review MP4 with crisp bottom telemetry banner (Episode #, Pair, OOD badge, dx/dy/yaw, live outcome)
  - Full physical evaluation JSON + SHA256-linked metadata JSON.
"""
import argparse
import builtins
import hashlib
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
from irl_independent_experiment import REFERENCE, REPLAY, invoke_frozen_replay, set_flag_values, sha
from irl_real_visual_tcc_experiment import (
    PerEnvCameraGrabber,
    ProbeFinished,
    RealVisualTCCEnsemble,
    VisualAsyncOptionEnv,
    load_real_visual_checkpoint,
)
from irl_tcc_skill_library import NUM_SKILLS, SKILL_NAMES, TCCDemoSkillExecutor

KNOWN_TRAIN_PAIRS = {('L5', 'R2'), ('L6', 'R1'), ('L4', 'R3')}


def parse_pairs(spec: str):
    out = []
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        if '->' not in tok:
            raise ValueError(f'Invalid pair token {tok!r}; expected SRC->TGT like L5->R2')
        src, tgt = [x.strip() for x in tok.split('->', 1)]
        out.append((src, tgt))
    if not out:
        raise ValueError('At least one pair is required')
    return out


def annotate_robustness_video(raw_mp4: Path, out_mp4: Path, cases: list, jitter_mm: float, yaw_deg: float, ckpt_name: str):
    """Add a clean 86px dark bottom telemetry banner showing episode, pair, OOD tag, dx/dy/yaw, timer, and result."""
    cap = cv2.VideoCapture(str(raw_mp4))
    if not cap.isOpened():
        raise RuntimeError(f'Could not open raw video {raw_mp4}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    bar_h = 86
    tmp_mp4 = out_mp4.with_suffix('.tmp.mp4')
    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h + bar_h))

    n_eps = len(cases)
    frame_idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        # Find active episode for this frame
        cur = cases[-1]
        cur_i = n_eps - 1
        for idx, c in enumerate(cases):
            if c['video_start_frame'] <= frame_idx < c['video_end_frame']:
                cur = c
                cur_i = idx
                break

        ep_rel_frames = max(0, frame_idx - cur['video_start_frame'])
        ep_t_s = ep_rel_frames / float(fps)
        pair_str = f"{cur['reset']['source']} -> {cur['reset']['target']}"
        is_unseen = cur['pair_category'] != 'KNOWN'
        dx, dy = cur['reset']['jitter_mm']
        yaw = cur['reset']['yaw_deg']

        # Show outcome badge in the final 1.2s of each episode, otherwise RUNNING
        near_end = (cur['video_end_frame'] - frame_idx) <= int(round(1.4 * fps))
        if near_end:
            if cur['success']:
                st_txt = f"SUCCESS  |  {cur['duration_s']:.1f}s  |  Fmax {cur['peak_force_n']:.2f}N  |  Hole {cur['hole_error_mm']:.3f}mm"
                st_col = (100, 245, 145)
            elif cur['failure']:
                st_txt = f"PHYS FAIL  |  {cur['duration_s']:.1f}s  |  Fmax {cur['peak_force_n']:.2f}N"
                st_col = (90, 100, 250)
            else:
                st_txt = f"TIMEOUT  |  {cur['duration_s']:.1f}s  |  Fmax {cur['peak_force_n']:.2f}N"
                st_col = (80, 210, 255)
        else:
            st_txt = f"AUTONOMOUS RL (NO BC)  |  t = {ep_t_s:5.1f} s"
            st_col = (230, 230, 230)

        bar = np.full((bar_h, w, 3), 20, dtype=np.uint8)
        cv2.line(bar, (0, 0), (w, 0), (85, 85, 85), 2)

        # Row 1: Episode + Pair + Category badge + Live/Outcome status
        if 'highdr' in ckpt_name.lower():
            src_p, tgt_p = cur['reset']['source'], cur['reset']['target']
            if (src_p, tgt_p) in KNOWN_TRAIN_PAIRS:
                cat_label = 'CORE PAIR'
                cat_col = (120, 230, 150)
            elif src_p in ('L1', 'L3') or tgt_p == 'R4':
                cat_label = 'FAR REACHABLE'
                cat_col = (95, 200, 255)
            else:
                cat_label = 'CROSS PAIR'
                cat_col = (120, 225, 245)
        else:
            cat_label = cur['pair_category']
            cat_col = (120, 230, 150) if not is_unseen else (95, 200, 255)
        cat_tag = f"[{cat_label}]"
        left1 = f"Ep {cur_i + 1}/{n_eps}  |  Pair {pair_str}  "
        cv2.putText(bar, left1, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
        (lw, _), _ = cv2.getTextSize(left1, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        cv2.putText(bar, cat_tag, (18 + lw, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.66, cat_col, 2, cv2.LINE_AA)

        (sw, _), _ = cv2.getTextSize(st_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.64, 2)
        cv2.putText(bar, st_txt, (max(18, w - sw - 18), 30), cv2.FONT_HERSHEY_SIMPLEX, 0.64, st_col, 2, cv2.LINE_AA)

        # Row 2: Exact randomization applied + running score + policy tag (zero overlap)
        succ_so_far = sum(1 for c in cases[:cur_i] if c['success']) + (1 if (near_end and cur['success']) else 0)
        done_so_far = cur_i + (1 if near_end else 0)
        left2 = (
            f"Rand (+-{jitter_mm:.2f}mm, +-{yaw_deg:.1f}deg): "
            f"dx={dx:+.2f}mm, dy={dy:+.2f}mm, yaw={yaw:+.2f}deg  |  "
            f"Score: {succ_so_far}/{done_so_far}"
        )
        cv2.putText(bar, left2, (18, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 210, 220), 1, cv2.LINE_AA)
        right2 = f"RL (no BC): {ckpt_name}"
        (rw, _), _ = cv2.getTextSize(right2, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(bar, right2, (max(18, w - rw - 18), 64), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 155, 165), 1, cv2.LINE_AA)

        writer.write(np.vstack((fr, bar)))
        frame_idx += 1

    cap.release()
    writer.release()

    subprocess.check_call([
        'ffmpeg', '-y', '-v', 'error', '-i', str(tmp_mp4),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', str(out_mp4),
    ])
    tmp_mp4.unlink(missing_ok=True)
    return frame_idx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pairs', type=str, default='L5->R2,L6->R1,L4->R3,L5->R1,L4->R2,L2->R4')
    p.add_argument('--seed', type=int, default=98951)
    p.add_argument('--jitter-mm', type=float, default=0.50)
    p.add_argument('--yaw-deg', type=float, default=5.0)
    p.add_argument('--episode-steps', type=int, default=9000)
    p.add_argument('--final-video', type=Path, required=True)
    p.add_argument('--annotate-only', action='store_true')
    a = p.parse_args()

    pairs = parse_pairs(a.pairs)
    a.output = a.output.resolve()
    a.final_video = a.final_video.resolve()
    if a.final_video.exists():
        raise FileExistsError(f'Refusing to overwrite existing video: {a.final_video}')

    if not a.annotate_only:
        a.output.mkdir(parents=True, exist_ok=False)
        archived = load_real_visual_checkpoint(a.checkpoint, device='cuda:0')
        ckpt_name = archived['manifest']['checkpoint_name']
    else:
        manifest = json.loads((a.checkpoint.resolve() / 'manifest.json').read_text())
        archived = dict(manifest=manifest)
        ckpt_name = manifest['checkpoint_name']

    # Build reference replay args for num_envs=1 + frontal video + custom jitter/yaw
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
    if '--video' not in args:
        args.append('--video')

    original_import = builtins.__import__
    vec_holder = [None]
    hooked = [False]
    launcher_hooked = [False]

    def run_robustness(vec):
        def stop_clean():
            main_module = sys.modules['autonomy_main']
            write_original = main_module.write

            def distinguish(path, value):
                if Path(path).name == 'error.json' and value.get('type') == 'ProbeFinished':
                    write_original(
                        Path(path).with_name('probe_controlled_stop.json'),
                        dict(reason='multi-position randomized robustness rollout complete; BC skipped'),
                    )
                else:
                    write_original(path, value)

            main_module.write = distinguish
            raise ProbeFinished('robustness video finished')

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
            executor = TCCDemoSkillExecutor(archived['skill_params'], 1)
            eval_env = VisualAsyncOptionEnv(
                guarded, executor, visual_tcc, cam,
                reward_mode=archived['reward_mode'],
                gamma_step=archived['gamma_step'],
                eval_mode=True,
                monotonic_phi=bool(archived.get('monotonic_phi', False)),
            )
            actor = archived['actor']
            actor.eval()
            mean_t = torch.as_tensor(archived['obs_mean'], device='cuda:0', dtype=torch.float32)
            std_t = torch.as_tensor(archived['obs_std'], device='cuda:0', dtype=torch.float32)

            def det_select(obs_batch):
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs_batch, device='cuda:0', dtype=torch.float32)
                    obs_norm = torch.clamp((obs_t - mean_t) / std_t, -10.0, 10.0)
                    return actor.act_deterministic(obs_norm).cpu().numpy()

            vec.reset_rng.manual_seed(a.seed)
            rows = []
            skill_counts = np.zeros(NUM_SKILLS, dtype=np.int64)
            total_steps_so_far = 0
            t_wall0 = time.monotonic()

            for ep_idx, (src, tgt) in enumerate(pairs):
                vec.source_names = [src]
                vec.target_names = [tgt]
                vec.source_values = torch.tensor([SOURCES[src]], device=vec.device)
                vec.target_values = torch.tensor([TARGETS[tgt]], device=vec.device)

                obs_110 = guarded.reset()
                reset_rec = dict(vec.reset_records[0])
                eval_env.sync_from_obs(obs_110)

                start_frame = total_steps_so_far // 4
                active = np.array([True], dtype=bool)
                eval_env.active_mask = active
                ep_skills = []
                ep_row = None

                while active.any():
                    transitions = eval_env.step_until_option_done(det_select, active_mask=active)
                    for tr in transitions:
                        act_id = int(tr['action'])
                        skill_counts[act_id] += 1
                        ep_skills.append(SKILL_NAMES[act_id])
                        if tr['done']:
                            metrics = dict(tr['info']['metrics'])
                            ep_steps = int(metrics['length'])
                            total_steps_so_far += ep_steps
                            end_frame = total_steps_so_far // 4
                            if (src, tgt) in KNOWN_TRAIN_PAIRS:
                                cat = 'KNOWN'
                            elif src in ('L4', 'L5', 'L6') and tgt in ('R1', 'R2', 'R3'):
                                cat = 'UNSEEN PAIR'
                            else:
                                cat = 'UNSEEN POSTS (OOD)'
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
                                video_start_frame=int(start_frame),
                                video_end_frame=int(end_frame),
                            )
                            active[0] = False
                            eval_env.active_mask = active
                            print(
                                f"[ROBUSTNESS Ep {ep_idx+1}/{len(pairs)}] {src}->{tgt} [{cat}] "
                                f"dx={reset_rec['jitter_mm'][0]:+.2f}mm dy={reset_rec['jitter_mm'][1]:+.2f}mm "
                                f"yaw={reset_rec['yaw_deg']:+.2f}deg | succ={ep_row['success']} fail={ep_row['failure']} "
                                f"to={ep_row['timeout']} dur={ep_row['duration_s']:.2f}s Fmax={ep_row['peak_force_n']:.3f}N "
                                f"hole={ep_row['hole_error_mm']:.4f}mm",
                                flush=True,
                            )
                rows.append(ep_row)

            report = dict(
                complete=True,
                experiment='Multi-Position Randomized Robustness Stress-Test Video',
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
                total_steps=int(total_steps_so_far),
                evaluation_rl_decisions=int(eval_env.rl_decisions),
                evaluation_visual_queries=int(eval_env.visual_queries),
                evaluation_wall_s=round(time.monotonic() - t_wall0, 2),
                skill_usage_counts={SKILL_NAMES[i]: int(skill_counts[i]) for i in range(NUM_SKILLS)},
                cases=rows,
            )
            (a.output / 'robustness_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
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
                run_robustness(vec_holder[0])

            result.load_policy = probe_instead
        return result

    if not a.annotate_only:
        builtins.__import__ = wrapped_import
        try:
            sys.argv = [str(REPLAY)] + args
            invoke_frozen_replay(REPLAY)
        finally:
            builtins.__import__ = original_import

    report_path = a.output / 'robustness_report.json'
    raw_mp4 = a.output / 'runtime' / 'inference_front.mp4'
    if not report_path.is_file() or not raw_mp4.is_file():
        raise RuntimeError(f'Robustness rollout missing report or raw video in {a.output}')

    report = json.loads(report_path.read_text())
    a.final_video.parent.mkdir(parents=True, exist_ok=True)
    n_frames = annotate_robustness_video(
        raw_mp4, a.final_video, report['cases'], a.jitter_mm, a.yaw_deg, ckpt_name,
    )
    eval_copy = a.final_video.with_suffix('.evaluation.json')
    shutil.copy2(report_path, eval_copy)

    # Full ffmpeg decode verification
    subprocess.check_call(['ffmpeg', '-v', 'error', '-i', str(a.final_video), '-f', 'null', '-'])
    meta = dict(
        video_path=str(a.final_video),
        video_sha256=sha(a.final_video),
        raw_video_path=str(raw_mp4),
        raw_video_sha256=sha(raw_mp4),
        report_path=str(eval_copy),
        report_sha256=sha(eval_copy),
        frames=int(n_frames),
        duration_s=round(n_frames / 25.0, 2),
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
    print('Certified randomized robustness video ->', a.final_video, 'SHA256:', meta['video_sha256'])


if __name__ == '__main__':
    main()
