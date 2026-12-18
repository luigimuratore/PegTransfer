#!/usr/bin/env python3
"""Independent Skill+RL peg-transfer training/evaluation with unified TCC/XIRL reward (no BC policy in loop)."""
import argparse
import builtins
import hashlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

import h5py
import numpy as np
import torch

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_independent_experiment import (
    REFERENCE,
    REPLAY,
    flag_values,
    invoke_frozen_replay,
    select_demonstrations,
    set_flag_values,
    sha,
)
from irl_reset_verification import ResetMismatch, verified_reset
from irl_tcc_skill_library import (
    AsyncOptionEnv,
    NUM_SKILLS,
    SKILL_MAX_SUBSTEPS,
    SKILL_NEED_HOLD,
    SKILL_NAMES,
    SKILL_OBS_DIM,
    TCCDemoSkillExecutor,
    fit_skill_library_from_demos,
)
from irl_tcc_skill_rl import (
    DiscreteSkillActor,
    compute_demo_obs_norm,
    train_bc_skill_classifier,
    train_discrete_sac_skills,
)
from irl_unified_tcc_reward import UnifiedTCCEncoder, UnifiedTCCReward, compute_feature_support, fit_unified_tcc


class ProbeFinished(Exception):
    pass


def _serialize_tcc_reward(reward_fn):
    if reward_fn is None or reward_fn.encoder is None:
        return None
    return {
        'encoder_state_dict': {k: v.detach().cpu().clone() for k, v in reward_fn.encoder.state_dict().items()},
        'mean': reward_fn.mean.detach().cpu().numpy(),
        'std': reward_fn.std.detach().cpu().numpy(),
        'library': reward_fn.library.detach().cpu().clone(),
        'times': reward_fn.times.detach().cpu().clone(),
        'support_threshold': float(reward_fn.support_threshold),
        'temperature': float(reward_fn.temperature),
        'support_scale': float(reward_fn.support_scale),
        'feature_mode': getattr(reward_fn, 'feature_mode', 'legacy_44d'),
        'feat_library': reward_fn.feat_library.detach().cpu().clone() if getattr(reward_fn, 'feat_library', None) is not None else None,
        'feat_support_threshold': getattr(reward_fn, 'feat_support_threshold', None),
        'feat_support_scale': float(getattr(reward_fn, 'feat_support_scale', 0.25)),
    }


def _reconstruct_tcc_reward(mode, tcc_blob, gamma_step, device='cuda:0'):
    if tcc_blob is None or mode in ('sparse_outcome_matched', 'none_bc_only'):
        return UnifiedTCCReward(None, None, None, None, None, 1.0, mode=mode, gamma=gamma_step, device=device)
    feature_mode = tcc_blob.get('feature_mode', 'legacy_44d')
    in_dim = {'object_12d': 12, 'object_13d': 13, 'invariant_35d': 35}.get(feature_mode, 44)
    layers = 2 if feature_mode in ('object_12d', 'object_13d', 'invariant_35d') else 1
    encoder = UnifiedTCCEncoder(in_dim=in_dim, hidden=128, out_dim=32, layers=layers)
    encoder.load_state_dict(tcc_blob['encoder_state_dict'], strict=True)
    return UnifiedTCCReward(
        encoder=encoder,
        mean=tcc_blob['mean'],
        std=tcc_blob['std'],
        library=tcc_blob['library'],
        times=tcc_blob['times'],
        support_threshold=float(tcc_blob['support_threshold']),
        mode=mode,
        gamma=gamma_step,
        temperature=float(tcc_blob['temperature']),
        support_scale_floor=float(tcc_blob['support_scale']),
        feature_mode=feature_mode,
        feat_library=tcc_blob.get('feat_library'),
        feat_support_threshold=tcc_blob.get('feat_support_threshold'),
        feat_support_scale=float(tcc_blob.get('feat_support_scale', 0.25)),
        device=device,
    )


def encode_skill_bundle(actor, obs_mean, obs_std, skill_params, reward_fn, max_substeps, gamma_step, metadata):
    buf = io.BytesIO()
    torch.save(
        {
            'actor': {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
            'obs_mean': np.asarray(obs_mean, dtype=np.float32),
            'obs_std': np.asarray(obs_std, dtype=np.float32),
            'skill_params': {
                k: (v.copy() if isinstance(v, np.ndarray) else v)
                for k, v in skill_params.items()
            },
            'reward_mode': reward_fn.mode,
            'max_substeps': int(max_substeps),
            'gamma_step': float(gamma_step),
            'tcc': _serialize_tcc_reward(reward_fn),
            'metadata': dict(metadata),
        },
        buf,
    )
    payload = buf.getvalue()
    return payload, hashlib.sha256(payload).hexdigest()


def decode_skill_bundle(payload):
    obj = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
    required = {'actor', 'obs_mean', 'obs_std', 'skill_params', 'reward_mode', 'max_substeps', 'gamma_step', 'tcc', 'metadata'}
    if not isinstance(obj, dict) or set(obj) != required:
        raise ValueError('invalid ephemeral skill bundle')
    return obj


def save_skill_checkpoint(ckpt_dir, actor, obs_mean, obs_std, skill_params, reward_fn,
                          max_substeps, gamma_step, config, source_files, train_datasets):
    ckpt_dir = Path(ckpt_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    src_dir = ckpt_dir / 'sources'
    src_dir.mkdir()
    source_hashes = {}
    for p in source_files:
        data = p.read_bytes()
        source_hashes[p.name] = hashlib.sha256(data).hexdigest()
        (src_dir / p.name).write_bytes(data)

    ckpt_payload = {
        'actor_state_dict': {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
        'obs_mean': np.asarray(obs_mean, dtype=np.float32),
        'obs_std': np.asarray(obs_std, dtype=np.float32),
        'obs_dim': SKILL_OBS_DIM,
        'num_skills': NUM_SKILLS,
        'skill_names': list(SKILL_NAMES),
        'hidden_dim': 128,
        'architecture': 'DiscreteSkillActor_21D_AsyncOptions',
        'skill_params': {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in skill_params.items()},
        'reward_mode': reward_fn.mode,
        'max_substeps': int(max_substeps),
        'gamma_step': float(gamma_step),
        'tcc': _serialize_tcc_reward(reward_fn),
    }
    policy_path = ckpt_dir / 'policy.pt'
    torch.save(ckpt_payload, policy_path)
    cfg_path = ckpt_dir / 'config.json'
    cfg_path.write_text(json.dumps(config, indent=2, allow_nan=False) + '\n')

    manifest = {
        'checkpoint_name': ckpt_dir.name,
        'policy_file': str(policy_path),
        'policy_sha256': sha(policy_path),
        'config_file': str(cfg_path),
        'config_sha256': sha(cfg_path),
        'source_hashes': source_hashes,
        'train_dataset_sha256': {str(Path(p).resolve()): sha(Path(p).resolve()) for p in train_datasets},
        'bc_policy_in_loop': False,
        'teacher_at_inference': False,
    }
    manifest_path = ckpt_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest


def load_skill_checkpoint(ckpt_dir, device='cuda:0'):
    ckpt_dir = Path(ckpt_dir).resolve()
    manifest = json.loads((ckpt_dir / 'manifest.json').read_text())
    policy_path = ckpt_dir / 'policy.pt'
    cfg_path = ckpt_dir / 'config.json'
    if sha(policy_path) != manifest['policy_sha256']:
        raise ValueError('archived policy.pt SHA256 mismatch')
    if sha(cfg_path) != manifest['config_sha256']:
        raise ValueError('archived config.json SHA256 mismatch')
    for name, digest in manifest['source_hashes'].items():
        if sha(ckpt_dir / 'sources' / name) != digest:
            raise ValueError(f'archived source {name} SHA256 mismatch')
    ckpt = torch.load(policy_path, map_location='cpu', weights_only=False)
    actor = DiscreteSkillActor(
        obs_dim=int(ckpt['obs_dim']),
        num_skills=int(ckpt['num_skills']),
        hidden=int(ckpt['hidden_dim']),
    ).to(device)
    actor.load_state_dict(ckpt['actor_state_dict'], strict=True)
    actor.eval()
    reward_fn = _reconstruct_tcc_reward(ckpt['reward_mode'], ckpt['tcc'], float(ckpt['gamma_step']), device=device)
    cfg = json.loads(cfg_path.read_text())
    return dict(
        actor=actor,
        obs_mean=ckpt['obs_mean'],
        obs_std=ckpt['obs_std'],
        skill_params=ckpt['skill_params'],
        reward_fn=reward_fn,
        max_substeps=int(ckpt['max_substeps']),
        gamma_step=float(ckpt['gamma_step']),
        cfg=cfg,
        manifest=manifest,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-datasets', type=Path, nargs='+')
    p.add_argument('--baseline-dataset', type=Path, required=True)
    p.add_argument('--baseline-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--policy-mode', choices=('rl_from_scratch', 'bc_only'), default='rl_from_scratch')
    p.add_argument('--reward-mode', choices=('unified_tcc_dense', 'unified_tcc_pure', 'sparse_outcome_matched', 'none_bc_only'), default='unified_tcc_dense')
    p.add_argument('--interactions', type=int, default=240000)
    p.add_argument('--train-max-steps', type=int, default=7500)
    p.add_argument('--macro-substeps', type=int, default=0)
    p.add_argument('--gamma-step', type=float, default=0.9997)
    p.add_argument('--updates-per-step', type=int, default=6)
    p.add_argument('--learning-starts', type=int, default=120)
    p.add_argument('--target-entropy-ratio', type=float, default=0.12)
    p.add_argument('--bc-epochs', type=int, default=40)
    p.add_argument('--train-seed', type=int, default=98831)
    p.add_argument('--reward-seed', type=int)
    p.add_argument('--budget-per-goal', type=int, default=3)
    p.add_argument('--tcc-updates', type=int, default=1500)
    p.add_argument('--support-scale', type=float, default=0.5)
    p.add_argument('--neighbor-temperature', type=float, default=0.1)
    p.add_argument('--evaluation-reset-retries', type=int, default=2)
    p.add_argument('--fresh-evaluation', action='store_true')
    p.add_argument('--load-actor-stdin', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--save-checkpoint-dir', type=Path)
    p.add_argument('--evaluate-archived-checkpoint', type=Path)
    p.add_argument('--capture-front-video', action='store_true')
    p.add_argument('--reset-audit-only', action='store_true')
    p.add_argument('--allow-heldout-pairs', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()

    if a.reward_seed is None:
        a.reward_seed = a.train_seed
    if a.reward_mode == 'none_bc_only':
        a.policy_mode = 'bc_only'
    if a.policy_mode == 'bc_only' and a.interactions != 0 and not a.load_actor_stdin and not a.evaluate_archived_checkpoint:
        raise ValueError('--policy-mode bc_only requires --interactions 0')
    if a.load_actor_stdin and a.interactions:
        raise ValueError('--load-actor-stdin requires --interactions 0')
    if a.evaluate_archived_checkpoint and (a.interactions or a.load_actor_stdin):
        raise ValueError('--evaluate-archived-checkpoint requires --interactions 0')
    if not a.evaluate_archived_checkpoint and not a.load_actor_stdin and not a.train_datasets:
        raise ValueError('--train-datasets is required unless evaluating an archived or stdin actor')
    if a.capture_front_video and not (a.load_actor_stdin or a.evaluate_archived_checkpoint):
        raise ValueError('--capture-front-video requires evaluation of a transferred or archived actor')

    stdin_bundle = decode_skill_bundle(sys.stdin.buffer.read()) if a.load_actor_stdin else None
    archived_bundle = load_skill_checkpoint(a.evaluate_archived_checkpoint, device='cuda:0') if a.evaluate_archived_checkpoint else None

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)

    source_files = [
        Path(__file__).resolve(),
        Path(__file__).with_name('irl_tcc_skill_library.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_rl.py').resolve(),
        Path(__file__).with_name('irl_independent_features.py').resolve(),
        Path(__file__).with_name('irl_unified_tcc_reward.py').resolve(),
        Path(__file__).with_name('irl_independent_experiment.py').resolve(),
        Path(__file__).with_name('irl_assisted_action_wrapper.py').resolve(),
        Path(__file__).with_name('irl_reset_verification.py').resolve(),
        Path(__file__).with_name('irl_video_verification.py').resolve(),
    ]
    snapshot = a.output / 'sources'
    snapshot.mkdir()
    source_hashes = {}
    for path in source_files:
        data = path.read_bytes()
        source_hashes[path.name] = hashlib.sha256(data).hexdigest()
        (snapshot / path.name).write_bytes(data)
    source_hashes['frozen_replay_sha256'] = sha(REPLAY)

    baseline = json.loads(a.baseline_report.read_text())
    with h5py.File(a.baseline_dataset, 'r') as f:
        if not f.attrs['complete'] or f.attrs.get('evaluation_sha256') != sha(a.baseline_report):
            raise ValueError('baseline incomplete or report hash mismatch')
        groups = [f['episodes'][k] for k in sorted(f['episodes'])]
        if not groups or not all(g.attrs['complete'] for g in groups):
            raise ValueError('incomplete baseline episodes')
        eval_seed = int(groups[0].attrs['seed'])
        if any(int(g.attrs['seed']) != eval_seed for g in groups):
            raise ValueError('baseline seed mismatch')
        baseline_initial = np.stack([g['observation'][0] for g in groups])
        recorded_args = json.loads(f.attrs['arguments_json'])
        baseline_policy_sha = f.attrs['policy_sha256']
        baseline_scene_sha = f.attrs['scene_manifest_sha256']
        baseline_pairs = {
            (json.loads(g.attrs['reset_json'])['source'], json.loads(g.attrs['reset_json'])['target'])
            for g in groups
        }
    n = len(groups)
    if a.capture_front_video and n != 1:
        raise ValueError('front video requires 1 allocated episode')
    if int(recorded_args[recorded_args.index('--num_envs') + 1]) != n:
        raise ValueError('baseline must allocate one env per episode')
    if len(baseline['cases']) != n or baseline.get('teacher_at_inference') is not False:
        raise ValueError('invalid baseline report')

    if a.train_datasets:
        for path in a.train_datasets:
            with h5py.File(path, 'r') as f:
                for g in f['episodes'].values():
                    if int(g.attrs['seed']) == eval_seed:
                        raise ValueError('train/eval seed leakage detected')
                    if a.allow_heldout_pairs:
                        rst = json.loads(g.attrs['reset_json'])
                        if (rst['source'], rst['target']) in baseline_pairs:
                            raise ValueError(f'held-out pair {(rst["source"], rst["target"])} occurs in train dataset {path}')

    args = json.loads(REFERENCE.read_text())[3:]
    recorded_sources = flag_values(recorded_args, '--sources')
    recorded_targets = flag_values(recorded_args, '--targets')
    for flag in (
        '--policy', '--scene_manifest', '--device', '--skill', '--episode_steps', '--sources', '--targets',
        '--jitter_mm', '--yaw_deg', '--grasp_support', '--support_profile', '--motion_profile',
        '--free_speed_scale', '--transport_speed_scale', '--pressure_min', '--pressure_max',
    ):
        if flag not in recorded_args or flag not in args:
            raise ValueError(f'baseline missing {flag}')
        if flag in ('--sources', '--targets') and (a.allow_heldout_pairs or recorded_sources != flag_values(args, '--sources') or recorded_targets != flag_values(args, '--targets')):
            set_flag_values(args, flag, flag_values(recorded_args, flag))
        if flag_values(recorded_args, flag) != flag_values(args, flag):
            raise ValueError(f'baseline configuration differs: {flag}')
    for flag in (
        '--headless', '--paired_posts', '--gripper_load_guard', '--placement_support', '--upright_grasp_support',
        '--supported_release_guard', '--secure_release_interlock',
    ):
        if (flag in recorded_args) != (flag in args):
            raise ValueError(f'baseline assistance differs: {flag}')
    if sha(Path(args[args.index('--policy') + 1])) != baseline_policy_sha or sha(Path(args[args.index('--scene_manifest') + 1])) != baseline_scene_sha:
        raise ValueError('baseline policy or scene hash mismatch')
    for flag, value in (('--seed', eval_seed), ('--episodes', n), ('--num_envs', n), ('--output', a.output / 'runtime')):
        args[args.index(flag) + 1] = str(value)
    if '--diagnostic_events' in args:
        args.remove('--diagnostic_events')
    if a.capture_front_video:
        args.append('--video')

    selected = None
    skill_params = None
    obs_mean = None
    obs_std = None
    reward_fn = None
    tcc_info = None
    if stdin_bundle is None and archived_bundle is None:
        selected = select_demonstrations(a.train_datasets, budget_per_goal=a.budget_per_goal, seed=a.reward_seed)
        skill_params = fit_skill_library_from_demos(selected)
        obs_mean, obs_std = compute_demo_obs_norm(selected, skill_params)
        if a.reward_mode in ('none_bc_only', 'sparse_outcome_matched'):
            reward_fn = UnifiedTCCReward(None, None, None, None, None, 1.0, mode=a.reward_mode, gamma=a.gamma_step, device='cpu')
        else:
            encoder, t_mean, t_std, t_lib, t_times, t_thresh, tcc_info = fit_unified_tcc(
                selected, seed=a.reward_seed, updates=a.tcc_updates,
                samples_per_ep=96, temperature=a.neighbor_temperature, support_scale_floor=a.support_scale,
                feature_mode='object_12d', lr=1e-3,
            )
            reward_fn = UnifiedTCCReward(
                encoder=encoder, mean=t_mean, std=t_std, library=t_lib, times=t_times,
                support_threshold=t_thresh, mode=a.reward_mode, gamma=a.gamma_step,
                temperature=a.neighbor_temperature, support_scale_floor=a.support_scale,
                feature_mode='object_12d', device='cpu',
            )

    if a.preflight_only:
        print(json.dumps(dict(
            preflight_ok=True,
            eval_seed=eval_seed,
            episodes=n,
            baseline_pairs=sorted(list(p) for p in baseline_pairs),
            selected_demos=len(selected) if selected else 0,
            policy_mode=a.policy_mode,
            reward_mode=a.reward_mode,
            tcc_info=tcc_info,
        ), indent=2))
        return

    original_import = builtins.__import__
    original_vec_reset = [None]
    vec_holder = [None]
    hooked = [False]

    def run_probe(vec):
        def stop_before_archived_evaluation():
            main_module = sys.modules['autonomy_main']
            write_original = main_module.write

            def distinguish_controlled_stop(path, value):
                if Path(path).name == 'error.json' and value.get('type') == 'ProbeFinished':
                    write_original(
                        Path(path).with_name('probe_controlled_stop.json'),
                        dict(reason='independent skill+RL probe complete; BC evaluation skipped'),
                    )
                else:
                    write_original(path, value)

            main_module.write = distinguish_controlled_stop
            raise ProbeFinished('independent probe finished')

        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        initial = np.asarray(original_vec_reset[0])
        if initial.shape != baseline_initial.shape:
            raise ValueError('baseline vector shape mismatch')
        initial_error = float(np.max(np.abs(initial - baseline_initial)))
        if initial_error > 1e-4:
            raise ValueError(f'baseline initial observations differ: {initial_error}')

        guarded = AssistedActionVecEnv(
            vec,
            SupportedReleaseGuard(n, vec.device),
            SecureReleaseInterlock(n, vec.device, vec.profile),
            GripperLoadGuard(n, vec.device),
        )

        if stdin_bundle is not None:
            actor = DiscreteSkillActor(SKILL_OBS_DIM, NUM_SKILLS, hidden=128).to('cuda:0')
            actor.load_state_dict(stdin_bundle['actor'], strict=True)
            actor.eval()
            obs_mean_use = stdin_bundle['obs_mean']
            obs_std_use = stdin_bundle['obs_std']
            params_use = stdin_bundle['skill_params']
            reward_use = _reconstruct_tcc_reward(
                stdin_bundle['reward_mode'], stdin_bundle['tcc'], float(stdin_bundle['gamma_step']), device='cuda:0',
            )
            max_substeps = int(stdin_bundle['max_substeps'])
            gamma_step = float(stdin_bundle['gamma_step'])
            transfer_meta = stdin_bundle['metadata']
            tcc_meta = transfer_meta.get('tcc_info')
            selected_ids = transfer_meta.get('reward_training_ids', [])
            train_info = transfer_meta.get('train_info', {})
            training_wall = float(transfer_meta.get('training_wall_s', 0.0))
        elif archived_bundle is not None:
            actor = archived_bundle['actor']
            obs_mean_use = archived_bundle['obs_mean']
            obs_std_use = archived_bundle['obs_std']
            params_use = archived_bundle['skill_params']
            reward_use = archived_bundle['reward_fn']
            max_substeps = archived_bundle['max_substeps']
            gamma_step = archived_bundle['gamma_step']
            cfg = archived_bundle['cfg']
            transfer_meta = dict(archived_manifest=archived_bundle['manifest'], archived_config=cfg)
            tcc_meta = cfg.get('tcc_info')
            selected_ids = cfg.get('reward_training_ids', [])
            train_info = cfg.get('train_info', {})
            training_wall = float(cfg.get('training_wall_s', 0.0))
        else:
            reward_use = UnifiedTCCReward(
                encoder=reward_fn.encoder,
                mean=reward_fn.mean,
                std=reward_fn.std,
                library=reward_fn.library,
                times=reward_fn.times,
                support_threshold=reward_fn.support_threshold,
                mode=reward_fn.mode,
                gamma=a.gamma_step,
                temperature=reward_fn.temperature,
                support_scale_floor=reward_fn.support_scale,
                feature_mode=reward_fn.feature_mode,
                feat_library=reward_fn.feat_library,
                feat_support_threshold=reward_fn.feat_support_threshold,
                feat_support_scale=reward_fn.feat_support_scale,
                device='cuda:0',
            ) if reward_fn.encoder is not None else UnifiedTCCReward(
                None, None, None, None, None, 1.0, mode=a.reward_mode, gamma=a.gamma_step, device='cuda:0',
            )
            params_use = skill_params
            obs_mean_use = obs_mean
            obs_std_use = obs_std
            max_substeps = a.macro_substeps
            gamma_step = a.gamma_step
            transfer_meta = None
            tcc_meta = tcc_info
            selected_ids = [x['id'] for x in selected]

            orig_ep_steps = int(vec.episode_steps)
            start = time.monotonic()
            if a.policy_mode == 'bc_only':
                actor, train_info = train_bc_skill_classifier(
                    selected, params_use, obs_mean_use, obs_std_use,
                    reward_fn=reward_use, epochs=a.bc_epochs, seed=a.train_seed, device='cuda:0',
                )
            else:
                if a.train_max_steps > 0:
                    vec.episode_steps = int(a.train_max_steps)
                vec.reset_rng.manual_seed(a.train_seed)
                vec.pair_cursor = 0
                executor_train = TCCDemoSkillExecutor(params_use, vec.num_envs)
                train_env = AsyncOptionEnv(
                    guarded, executor_train, reward_use,
                    gamma_step=gamma_step, gamma_opt=0.96, eval_mode=False,
                )
                actor, _, train_info = train_discrete_sac_skills(
                    train_env, obs_mean_use, obs_std_use,
                    total_sim_steps=a.interactions,
                    seed=a.train_seed,
                    updates_per_transition=a.updates_per_step,
                    learning_starts_transitions=a.learning_starts,
                    target_entropy_ratio=a.target_entropy_ratio,
                    gamma_opt=0.96,
                    sil_weight=0.5,
                    hidden=128,
                    device='cuda:0',
                )
                vec.episode_steps = orig_ep_steps
            training_wall = time.monotonic() - start

            train_report = dict(
                complete=True,
                method=f'Independent Skill+DiscreteSAC ({a.policy_mode}/{a.reward_mode}) without BC in loop',
                bc_policy_in_loop=False,
                teacher_at_inference=False,
                policy_mode=a.policy_mode,
                reward_mode=a.reward_mode,
                train_seed=a.train_seed,
                reward_seed=a.reward_seed,
                budget_per_goal=a.budget_per_goal,
                demo_count=len(selected),
                reward_training_ids=selected_ids,
                tcc_info=tcc_meta,
                train_max_steps=a.train_max_steps if a.policy_mode != 'bc_only' else None,
                macro_substeps=max_substeps,
                gamma_step=gamma_step,
                gamma_opt=0.96,
                self_imitation_learning='SIL on agent own online rollouts only (0 demo action imitation)' if a.policy_mode != 'bc_only' else None,
                training_interactions=int(train_info.get('sim_interactions', 0)),
                training_rl_decisions=int(train_info.get('rl_decisions', 0)),
                training_wall_s=training_wall,
                train_info={k: v for k, v in train_info.items() if k != 'completed_episodes'},
                completed_episodes=len(train_info.get('completed_episodes', [])),
                cases=train_info.get('completed_episodes', []),
            )
            with (a.output / 'training.json').open('x') as out:
                json.dump(train_report, out, indent=2, allow_nan=False)
                out.write('\n')

            if a.save_checkpoint_dir:
                manifest = save_skill_checkpoint(
                    a.save_checkpoint_dir, actor, obs_mean_use, obs_std_use, params_use, reward_use,
                    max_substeps, gamma_step, train_report, source_files, a.train_datasets,
                )
                with (a.output / 'saved_checkpoint_manifest.json').open('x') as out:
                    json.dump(manifest, out, indent=2, allow_nan=False)
                    out.write('\n')

            if a.fresh_evaluation:
                parent_meta = dict(
                    train_seed=a.train_seed,
                    reward_seed=a.reward_seed,
                    policy_mode=a.policy_mode,
                    reward_mode=a.reward_mode,
                    budget_per_goal=a.budget_per_goal,
                    demo_count=len(selected),
                    reward_training_ids=selected_ids,
                    tcc_info=tcc_meta,
                    training_wall_s=training_wall,
                    train_info={k: v for k, v in train_info.items() if k != 'completed_episodes'},
                    training_report_sha256=sha(a.output / 'training.json'),
                )
                payload, payload_sha = encode_skill_bundle(
                    actor, obs_mean_use, obs_std_use, params_use, reward_use, max_substeps, gamma_step, parent_meta,
                )
                child_output = a.output / 'fresh_evaluation'
                cmd = [
                    sys.executable, '-u', str(Path(__file__).resolve()),
                    '--baseline-dataset', str(a.baseline_dataset.resolve()),
                    '--baseline-report', str(a.baseline_report.resolve()),
                    '--output', str(child_output),
                    '--interactions', '0',
                    '--policy-mode', a.policy_mode,
                    '--reward-mode', a.reward_mode,
                    '--train-seed', str(a.train_seed),
                    '--reward-seed', str(a.reward_seed),
                    '--budget-per-goal', str(a.budget_per_goal),
                    '--evaluation-reset-retries', str(a.evaluation_reset_retries),
                    '--gamma-step', str(a.gamma_step),
                    '--load-actor-stdin',
                ]
                if a.allow_heldout_pairs:
                    cmd.append('--allow-heldout-pairs')
                if a.reset_audit_only:
                    cmd.append('--reset-audit-only')
                print('[Skill+RL] starting fresh Isaac evaluation (bundle transferred via pipe)', flush=True)
                child = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                child.communicate(input=payload)
                del payload
                report_path = child_output / ('reset_audit.json' if a.reset_audit_only else 'rl_probe.json')
                if child.returncode != 0 or not report_path.is_file():
                    raise RuntimeError(f'fresh evaluation failed exit={child.returncode} see {child_output}')
                with (a.output / 'fresh_evaluation_link.json').open('x') as out:
                    json.dump(dict(
                        report=str(report_path.resolve()),
                        report_sha256=sha(report_path),
                        training_report_sha256=parent_meta['training_report_sha256'],
                        actor_payload_sha256=payload_sha,
                        actor_transport='anonymous pipe in memory; no weights saved',
                    ), out, indent=2)
                    out.write('\n')
                stop_before_archived_evaluation()

        executor_eval = TCCDemoSkillExecutor(params_use, vec.num_envs)
        eval_env = AsyncOptionEnv(
            guarded, executor_eval, reward_use,
            gamma_step=gamma_step, eval_mode=True,
        )
        try:
            obs_110, reset_error, actual_resets, reset_attempts = verified_reset(
                guarded, vec, baseline_initial, baseline_cases=baseline['cases'], seed=eval_seed,
                retries=a.evaluation_reset_retries,
            )
            eval_env.sync_from_obs(obs_110)
        except ResetMismatch as mismatch:
            with (a.output / 'evaluation_reset_mismatch.json').open('x') as out:
                json.dump(dict(tolerance=1e-4, attempts=mismatch.attempts), out, indent=2)
                out.write('\n')
            raise ValueError('evaluation reset differs from baseline') from mismatch

        if a.reset_audit_only:
            with (a.output / 'reset_audit.json').open('x') as out:
                json.dump(dict(
                    complete=False,
                    reset_verified=True,
                    evaluation_reset_attempts=reset_attempts,
                    max_abs_error=reset_error,
                    actor_transfer_metadata=transfer_meta,
                ), out, indent=2)
                out.write('\n')
            stop_before_archived_evaluation()

        eval_start = time.monotonic()
        actor.eval()
        mean_t = torch.as_tensor(obs_mean_use, device='cuda:0', dtype=torch.float32)
        std_t = torch.as_tensor(obs_std_use, device='cuda:0', dtype=torch.float32)
        active = np.ones(n, dtype=bool)
        eval_env.active_mask = active
        rows = [None] * n
        skill_counts = np.zeros(NUM_SKILLS, dtype=np.int64)
        macro_ticks = 0

        def det_select(obs_batch):
            with torch.no_grad():
                obs_t = torch.as_tensor(obs_batch, device='cuda:0', dtype=torch.float32)
                obs_norm = torch.clamp((obs_t - mean_t) / std_t, -10.0, 10.0)
                return actor.act_deterministic(obs_norm).cpu().numpy()

        while active.any():
            transitions = eval_env.step_until_option_done(det_select, active_mask=active)
            macro_ticks += 1
            for tr in transitions:
                i = tr['env_id']
                skill_counts[tr['action']] += 1
                if tr['done'] and active[i]:
                    rows[i] = dict(
                        tr['info']['metrics'],
                        reset=actual_resets[i],
                        guard_interventions=tr['info']['guard_interventions'],
                    )
                    active[i] = False
                    eval_env.active_mask = active
                    print(
                        f'[Skill+RL EVAL CASE] id={i} pair={rows[i]["reset"]["source"]}->{rows[i]["reset"]["target"]} '
                        f'success={rows[i]["success"]} failure={rows[i]["failure"]} '
                        f'timeout={rows[i]["timeout"]} length={rows[i]["length"]} force={rows[i]["peak_force_n"]:.3f}',
                        flush=True,
                    )
            if macro_ticks % 20 == 0:
                print(
                    f'[Skill+RL EVAL] events={macro_ticks} sim={eval_env.simulation_interactions} '
                    f'completed={int((~active).sum())}/{n} flags={vec.progress.flags.sum(0).cpu().tolist()}',
                    flush=True,
                )

        if stdin_bundle is not None:
            ti = stdin_bundle['metadata'].get('train_info', {})
            train_inter = int(ti.get('sim_interactions', 0))
            train_dec = int(ti.get('rl_decisions', 0))
            demo_count = int(stdin_bundle['metadata'].get('demo_count', 0))
        elif archived_bundle is not None:
            cfg = archived_bundle['cfg']
            train_inter = int(cfg.get('training_interactions', 0))
            train_dec = int(cfg.get('training_rl_decisions', 0))
            demo_count = int(cfg.get('demo_count', 0))
        else:
            train_inter = int(train_info.get('sim_interactions', 0))
            train_dec = int(train_info.get('rl_decisions', 0))
            demo_count = len(selected)

        report = dict(
            complete=True,
            method=f'Independent Skill+DiscreteSAC ({a.policy_mode}/{a.reward_mode}) without BC in loop',
            policy_mode=a.policy_mode,
            reward_mode=a.reward_mode,
            bc_policy_in_loop=False,
            teacher_at_inference=False,
            retained_checkpoint=bool(a.evaluate_archived_checkpoint or a.save_checkpoint_dir),
            archived_checkpoint=str(a.evaluate_archived_checkpoint.resolve()) if a.evaluate_archived_checkpoint else None,
            physical_assistance='same configured checkpoint14 assists (grasp_support=1.0 anchored, placement_support, upright_grasp_support) and 3 guards (SupportedReleaseGuard, SecureReleaseInterlock, GripperLoadGuard)',
            policy_inputs='21D post-invariant object/contact/jaw/alignment state + 1D gated object_12d TCC progress (zeroed on sparse/bc_only); zero world XY, zero joints/vel, zero source; privileged simulator peg pose/forces',
            imitation_and_primitives_declared=dict(
                demo_fitted_primitives=f'{NUM_SKILLS} stateless geometric/force motor primitives fitted purely from K training demos (0 checkpoint14 weights)',
                skill_classifier_epochs=a.bc_epochs if a.policy_mode == 'bc_only' else 0,
                rl_actor_initialized_from_scratch=(a.policy_mode == 'rl_from_scratch'),
                self_imitation_learning='SIL on agent own online rollouts only (0 demo action imitation)' if a.policy_mode != 'bc_only' else None,
            ),
            gamma_opt=0.96,
            heldout_pair=a.allow_heldout_pairs,
            reset_records_verified=True,
            evaluation_reset_attempts=reset_attempts,
            demo_count=demo_count,
            reward_training_ids=selected_ids,
            reward_budget_per_goal=a.budget_per_goal,
            tcc_info=tcc_meta,
            baseline_dataset_sha256=sha(a.baseline_dataset),
            baseline_report_sha256=sha(a.baseline_report),
            baseline_policy_sha256=baseline_policy_sha,
            scene_manifest_sha256=baseline_scene_sha,
            eval_seed=eval_seed,
            train_seed=a.train_seed,
            reward_seed=a.reward_seed,
            baseline_initial_max_abs_error=initial_error,
            evaluation_initial_max_abs_error=reset_error,
            training_interactions=train_inter,
            training_rl_decisions=train_dec,
            training_wall_s=training_wall,
            num_envs=n,
            evaluation_macro_steps=macro_ticks,
            evaluation_rl_decisions=int(eval_env.rl_decisions),
            evaluation_sim_interactions=int(eval_env.simulation_interactions),
            skill_usage_counts={SKILL_NAMES[i]: int(skill_counts[i]) for i in range(NUM_SKILLS)},
            evaluation_wall_s=time.monotonic() - eval_start,
            baseline_success=baseline['success'],
            episodes=n,
            success=sum(r['success'] for r in rows),
            failures=sum(r['failure'] for r in rows),
            timeouts=sum(r['timeout'] for r in rows),
            cases=rows,
            source_hashes=source_hashes,
        )
        with (a.output / 'rl_probe.json').open('x') as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write('\n')
        print(json.dumps({k: v for k, v in report.items() if k not in ('cases', 'reward_training_ids', 'source_hashes')}, indent=2), flush=True)
        stop_before_archived_evaluation()

    def wrapped_import(name, globals=None, locals=None, fromlist=(), level=0):
        result = original_import(name, globals, locals, fromlist, level)
        if name == 'autonomy_env' and fromlist and vec_holder[0] is None:
            cls = result.AutonomyEnv
            original = cls.reset

            def capture_reset(self):
                obs = original(self)
                if vec_holder[0] is None:
                    vec_holder[0] = self
                    original_vec_reset[0] = np.array(obs, copy=True)
                return obs

            cls.reset = capture_reset
        if name == 'autonomy_learning' and fromlist and 'load_policy' in fromlist and not hooked[0]:
            hooked[0] = True

            def probe_instead(path, device):
                if vec_holder[0] is None:
                    raise RuntimeError('environment was not captured')
                # Never load checkpoint14 BC policy in independent evaluation/training!
                run_probe(vec_holder[0])

            result.load_policy = probe_instead
        return result

    builtins.__import__ = wrapped_import
    try:
        sys.argv = [str(REPLAY)] + args
        invoke_frozen_replay(REPLAY)
    finally:
        builtins.__import__ = original_import
    if not any((a.output / nm).is_file() for nm in ('rl_probe.json', 'fresh_evaluation_link.json', 'reset_audit.json')):
        error = a.output / 'runtime' / 'error.json'
        detail = error.read_text() if error.is_file() else 'no error report from frozen evaluator'
        raise RuntimeError(f'evaluation did not produce a complete report: {detail}')


if __name__ == '__main__':
    main()
