#!/usr/bin/env python3
"""Independent Skill+DiscreteSAC+SIL RL using LIVE Isaac frontal RGB + Real dVRK Surgeon Visual TCC reward."""
import argparse
import builtins
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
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
from irl_real_visual_tcc import (
    FrozenVisualBackbone,
    ISAAC_BOARD_CROP,
    VisualTCCEncoder,
    VisualTCCProgressScorer,
    apply_repr_mode,
    crop_isaac_frame,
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
    extract_skill_state_21d,
    fit_skill_library_from_demos,
)
from irl_tcc_skill_rl import (
    DiscreteSkillActor,
    compute_demo_obs_norm,
    train_discrete_sac_skills,
)

FRONT_EYE = (0.025, 0.32, 0.25)
FRONT_TARGET = (0.025, 0.0, 0.035)


class ProbeFinished(Exception):
    pass


class RealVisualTCCEnsemble:
    """Frozen 5-seed Visual TCC ensemble trained strictly on real dVRK surgeon RGB trajectories."""

    def __init__(self, bundle_path, device='cuda:0', scoring_mode='bundle'):
        self.bundle_path = Path(bundle_path).resolve()
        self.bundle_sha256 = sha(self.bundle_path)
        self.device = device
        obj = torch.load(self.bundle_path, map_location='cpu', weights_only=False)
        self.backbone_name = obj['backbone']
        self.repr_mode = obj['repr_mode']
        self.pca_dim = int(obj['pca_dim'])
        mr = obj.get('match_res', 96)
        self.match_res = None if mr is None else int(mr)
        self.isaac_crop = tuple(obj['isaac_crop']) if 'isaac_crop' in obj and obj['isaac_crop'] is not None else ISAAC_BOARD_CROP
        self.t0_norm = bool(obj.get('t0_norm', False))
        bundle_mode = obj.get('scoring_mode', 'softmax')
        self.scoring_mode = bundle_mode if scoring_mode == 'bundle' else str(scoring_mode)
        if self.scoring_mode not in ('softmax', 'xirl_mean', 'softmax_x_xirl_mean'):
            raise ValueError(f'unsupported scoring_mode: {self.scoring_mode}')
        self.train_eps = list(obj['train_eps'])
        self.backbone = FrozenVisualBackbone(self.backbone_name, device=device)
        self.members = []
        for m in obj['members']:
            enc = VisualTCCEncoder(in_dim=self.pca_dim, hidden=256, out_dim=32, dropout=0.0)
            enc.load_state_dict(m['encoder_state_dict'], strict=True)
            sc = VisualTCCProgressScorer(
                encoder=enc,
                mean=m['mean'],
                std=m['std'],
                library=m['library'],
                times=m['times'],
                support_threshold=float(m['support_threshold']),
                repr_mode='raw',
                temperature=0.1,
                support_scale_floor=0.5,
                device=device,
            )
            tm = sc.times
            zg = torch.nn.functional.normalize(sc.library[tm >= 0.90].mean(dim=0, keepdim=True), dim=-1)
            zs = torch.nn.functional.normalize(sc.library[tm <= 0.05].mean(dim=0, keepdim=True), dim=-1)
            d_ref = max(float(torch.norm(zs - zg, dim=-1).item()), 1e-4)
            self.members.append((
                sc,
                np.asarray(m['mu_pca'], dtype=np.float32),
                np.asarray(m['W_pca'], dtype=np.float32),
                zg,
                d_ref,
            ))

    def preprocess_cropped_frame(self, rgb_cropped_uint8, t0_stats=None):
        """Optionally resize to match_res and apply causal t0 luminance normalization."""
        im = rgb_cropped_uint8
        if self.match_res is not None:
            im = cv2.resize(im, (self.match_res, self.match_res), interpolation=cv2.INTER_AREA)
        if self.t0_norm:
            f = im.astype(np.float32) / 255.0
            if t0_stats is None:
                ref_mean = float(f.mean())
                ref_std = float(max(f.std(), 0.05))
                t0_stats = (ref_mean, ref_std)
            else:
                ref_mean, ref_std = t0_stats
            f = (f - ref_mean) / ref_std * 0.22 + 0.50
            im = np.clip(f * 255.0, 0.0, 255.0).astype(np.uint8)
        return im, t0_stats

    def extract_backbone_feat(self, rgb_cropped_uint8, t0_stats=None):
        im, t0_stats = self.preprocess_cropped_frame(rgb_cropped_uint8, t0_stats=t0_stats)
        feat = self.backbone.extract(im[None], batch_size=1, grayscale=False)[0]
        return feat, t0_stats

    def score_delta(self, cur_feat, init_feat):
        delta = apply_repr_mode(cur_feat[None], repr_mode=self.repr_mode, init_feat=init_feat).reshape(1, -1)
        raw_vals, gated_vals, conf_vals = [], [], []
        for sc, mu, W, zg, d_ref in self.members:
            z = ((delta - mu.reshape(1, -1)) @ W).astype(np.float32)  # (1, pca_dim)
            rp, gp, _, cf = sc.score_features(z)
            sm_raw = float(rp.reshape(-1)[0])
            sm_gated = float(gp.reshape(-1)[0])
            conf = float(cf.reshape(-1)[0])
            if self.scoring_mode == 'softmax':
                r_val, g_val = sm_raw, sm_gated
            else:
                with torch.no_grad():
                    t = torch.as_tensor(np.ascontiguousarray(z), dtype=torch.float32, device=sc.device)
                    t = ((t - sc.mean) / sc.std).clamp(-10.0, 10.0)
                    emb = sc.encoder(t)
                    d_goal = float(torch.norm(emb - zg, dim=-1).item())
                xirl_v = float(np.clip(2.5 * (1.0 - d_goal / d_ref), 0.0, 1.0))
                if self.scoring_mode == 'xirl_mean':
                    r_val, g_val = xirl_v, xirl_v * conf
                else:  # softmax_x_xirl_mean
                    r_val = float(np.sqrt(max(0.0, sm_raw * xirl_v)))
                    g_val = float(np.sqrt(max(0.0, sm_gated * xirl_v)))
            raw_vals.append(r_val)
            gated_vals.append(g_val)
            conf_vals.append(conf)
        return float(np.mean(raw_vals)), float(np.mean(gated_vals)), float(np.mean(conf_vals))


class PerEnvCameraGrabber:
    """Lightweight RTX frontal camera grabber that moves to env_origins[i] on demand."""

    def __init__(self, sim_env, width=320, height=180, settle_renders=2, crop_box=ISAAC_BOARD_CROP):
        import omni.replicator.core as rep
        self.sim_env = sim_env
        self.width = int(width)
        self.height = int(height)
        self.settle_renders = int(settle_renders)
        self.crop_box = tuple(crop_box)
        self.origins = sim_env.scene.env_origins.detach().cpu().numpy()
        self.product = rep.create.render_product(sim_env.cfg.viewer.cam_prim_path, (self.width, self.height))
        self.annotator = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu')
        self.annotator.attach([self.product])
        self.render_calls = 0
        self.closed = False

    def grab_env_rgb(self, env_id, apply_crop=True):
        org = self.origins[int(env_id)]
        eye = (float(org[0]) + FRONT_EYE[0], float(org[1]) + FRONT_EYE[1], float(org[2]) + FRONT_EYE[2])
        target = (float(org[0]) + FRONT_TARGET[0], float(org[1]) + FRONT_TARGET[1], float(org[2]) + FRONT_TARGET[2])
        self.sim_env.sim.set_camera_view(eye=eye, target=target)
        for _ in range(self.settle_renders):
            self.sim_env.sim.render()
            self.render_calls += 1
        frame = self.annotator.get_data()
        if frame is None or frame.size == 0:
            raise RuntimeError(f'empty RGB frame from Isaac camera for env {env_id}')
        rgb = np.ascontiguousarray(frame[:, :, :3], dtype=np.uint8)
        return crop_isaac_frame(rgb, self.crop_box) if apply_crop else rgb

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.annotator.detach([self.product.path])
                self.product.destroy()
            except Exception:
                pass


class _ModeAdapter:
    def __init__(self, mode):
        self.mode = 'unified_tcc_pure' if mode == 'real_visual_tcc_pure' else 'unified_tcc_dense'
        self.encoder = True


class VisualAsyncOptionEnv(AsyncOptionEnv):
    """Exact SIL2 AsyncOptionEnv whose phi(s) comes from LIVE Isaac RGB + Real-dVRK Visual TCC."""

    def __init__(
        self,
        guarded_venv,
        executor,
        visual_tcc,
        cam_grabber,
        reward_mode='real_visual_tcc_dense',
        gamma_step=0.9997,
        gamma_opt=0.96,
        max_substeps_per_skill=SKILL_MAX_SUBSTEPS,
        need_hold_per_skill=SKILL_NEED_HOLD,
        eval_mode=False,
        monotonic_phi=False,
    ):
        super().__init__(
            guarded_venv, executor, _ModeAdapter(reward_mode),
            gamma_step=gamma_step, gamma_opt=gamma_opt,
            max_substeps_per_skill=max_substeps_per_skill,
            need_hold_per_skill=need_hold_per_skill,
            eval_mode=eval_mode,
        )
        self.visual_tcc = visual_tcc
        self.cam_grabber = cam_grabber
        self.monotonic_phi = bool(monotonic_phi)
        self._init_feats = [None] * self.num_envs
        self._t0_stats = [None] * self.num_envs
        self._max_phi = np.zeros(self.num_envs, dtype=np.float32)
        self.visual_queries = 0

    def _capture_and_score_env(self, env_id, is_reset=False):
        rgb = self.cam_grabber.grab_env_rgb(env_id, apply_crop=True)
        if is_reset or self._init_feats[env_id] is None:
            feat, stats = self.visual_tcc.extract_backbone_feat(rgb, t0_stats=None)
            self._init_feats[env_id] = feat
            self._t0_stats[env_id] = stats
        else:
            feat, _ = self.visual_tcc.extract_backbone_feat(rgb, t0_stats=self._t0_stats[env_id])
        _, gated_phi, _ = self.visual_tcc.score_delta(feat, self._init_feats[env_id])
        self.visual_queries += 1
        phi = float(gated_phi)
        if is_reset:
            self._max_phi[env_id] = phi
        elif self.monotonic_phi:
            phi = max(float(self._max_phi[env_id]), phi)
            self._max_phi[env_id] = phi
        return phi

    def sync_from_obs(self, obs_110):
        self.executor.reset()
        self._last_obs_110 = np.asarray(obs_110, dtype=np.float32).copy()
        phis = np.array([self._capture_and_score_env(i, is_reset=True) for i in range(self.num_envs)], dtype=np.float32)
        self._cur_obs_21, self._cur_phi = self._build_obs(self._last_obs_110, phi=phis)
        self.current_skill[:] = -1
        self.opt_steps[:] = 0
        self.hold_cnt[:] = 0
        self.needs_action[:] = True
        return self._cur_obs_21.copy()

    def step_until_option_done(self, select_fn, active_mask=None):
        active = self._active_mask if active_mask is None else np.asarray(active_mask, dtype=bool)
        if not np.any(active):
            return []
        ready_ids = np.flatnonzero(self.needs_action & active)
        if len(ready_ids):
            chosen = np.asarray(select_fn(self._cur_obs_21[ready_ids]), dtype=np.int64).reshape(len(ready_ids))
            self.current_skill[ready_ids] = chosen
            self.opt_steps[ready_ids] = 0
            self.hold_cnt[ready_ids] = 0
            self.opt_start_obs[ready_ids] = self._cur_obs_21[ready_ids]
            self.opt_start_phi[ready_ids] = self._cur_phi[ready_ids]
            self.needs_action[ready_ids] = False
            self.rl_decisions += len(ready_ids)
        self.current_skill[~active] = -1

        while True:
            motor = self.executor.act(self._last_obs_110, self.current_skill)
            obs_110, _, step_done, step_infos = self.guarded_venv.step(motor)
            obs_110 = np.asarray(obs_110, dtype=np.float32)
            self.simulation_interactions += int(active.sum()) if self.eval_mode else int(self.num_envs)
            self.opt_steps += 1
            done_arr = np.asarray(step_done, dtype=bool)
            sat, abort = self.executor.check_option_status(obs_110, self.current_skill, self.opt_steps)
            self.hold_cnt = np.where(sat, self.hold_cnt + 1, 0)
            safe_skill = np.maximum(self.current_skill, 0)
            conv = self.hold_cnt >= self.need_hold_arr[safe_skill]
            tout = self.opt_steps >= self.max_substeps_arr[safe_skill]
            completed_mask = active & (done_arr | conv | abort | tout)
            self._last_obs_110 = obs_110
            if np.any(completed_mask):
                done_ids = np.flatnonzero(completed_mask)
                end_obs_110 = obs_110[done_ids].copy()
                success = np.zeros(len(done_ids), dtype=np.float32)
                failure = np.zeros(len(done_ids), dtype=np.float32)
                truncated = np.zeros(len(done_ids), dtype=bool)
                end_phi = np.zeros(len(done_ids), dtype=np.float32)
                for j, i in enumerate(done_ids.tolist()):
                    if done_arr[i]:
                        info_i = step_infos[i]
                        if 'terminal_observation' in info_i:
                            end_obs_110[j] = np.asarray(info_i['terminal_observation'], dtype=np.float32)
                        metrics = info_i.get('metrics', {})
                        success[j] = 1.0 if metrics.get('success', False) else 0.0
                        failure[j] = 1.0 if metrics.get('failure', False) else 0.0
                        truncated[j] = bool(info_i.get('TimeLimit.truncated', False))
                        end_phi[j] = 1.0 if success[j] > 0.5 else float(self.opt_start_phi[i])
                    else:
                        end_phi[j] = self._capture_and_score_env(i, is_reset=False)
                end_obs_21, end_phi = self._build_obs(end_obs_110, phi=end_phi)
                rewards = self._compute_option_reward(
                    self.opt_start_phi[done_ids],
                    end_phi,
                    success,
                    failure,
                    self.opt_steps[done_ids].astype(np.float32),
                )
                reset_ids = done_ids[done_arr[done_ids]]
                if len(reset_ids):
                    self.executor.reset(reset_ids)
                    post_phis = np.array(
                        [self._capture_and_score_env(int(rid), is_reset=True) for rid in reset_ids.tolist()],
                        dtype=np.float32,
                    )
                    post_obs_21, post_phi = self._build_obs(obs_110[reset_ids], phi=post_phis)
                    reset_pos = {int(rid): idx for idx, rid in enumerate(reset_ids.tolist())}
                else:
                    post_obs_21, post_phi, reset_pos = None, None, {}
                transitions = []
                for j, i in enumerate(done_ids.tolist()):
                    steps_i = int(self.opt_steps[i])
                    done_i = bool(done_arr[i])
                    term_i = 0.0 if (not done_i or truncated[j]) else 1.0
                    transitions.append(dict(
                        env_id=int(i),
                        obs=self.opt_start_obs[i].copy(),
                        action=int(self.current_skill[i]),
                        reward=float(rewards[j]),
                        next_obs=end_obs_21[j].copy(),
                        discount=float(self.gamma_opt),
                        term=term_i,
                        steps=steps_i,
                        converged=bool(conv[i]),
                        aborted=bool(abort[i]),
                        timed_out=bool(tout[i]),
                        done=done_i,
                        end_phi=float(end_phi[j]),
                        info=dict(step_infos[i]) if done_i else {},
                    ))
                    if i in reset_pos:
                        rp = reset_pos[i]
                        self._cur_obs_21[i] = post_obs_21[rp]
                        self._cur_phi[i] = post_phi[rp]
                    else:
                        self._cur_obs_21[i] = end_obs_21[j]
                        self._cur_phi[i] = end_phi[j]
                    self.needs_action[i] = True
                return transitions


def encode_visual_actor_bundle(actor, obs_mean, obs_std, skill_params, reward_mode, gamma_step, metadata):
    buf = io.BytesIO()
    torch.save(
        {
            'actor': {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
            'obs_mean': np.asarray(obs_mean, dtype=np.float32),
            'obs_std': np.asarray(obs_std, dtype=np.float32),
            'skill_params': {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in skill_params.items()},
            'reward_mode': reward_mode,
            'gamma_step': float(gamma_step),
            'metadata': dict(metadata),
        },
        buf,
    )
    payload = buf.getvalue()
    return payload, hashlib.sha256(payload).hexdigest()


def decode_visual_actor_bundle(payload):
    return torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)


def save_real_visual_checkpoint(ckpt_dir, actor, obs_mean, obs_std, skill_params, reward_mode,
                                gamma_step, visual_tcc, config, source_files, train_datasets):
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
        'architecture': 'DiscreteSkillActor_21D_RealVisualTCC_AsyncOptions',
        'skill_params': {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in skill_params.items()},
        'reward_mode': reward_mode,
        'gamma_step': float(gamma_step),
        'real_visual_tcc_bundle': str(visual_tcc.bundle_path),
        'real_visual_tcc_bundle_sha256': visual_tcc.bundle_sha256,
        'scoring_mode': visual_tcc.scoring_mode,
        'isaac_crop': list(visual_tcc.isaac_crop),
        't0_norm': bool(visual_tcc.t0_norm),
        'monotonic_phi': bool(config.get('monotonic_phi', False)),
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
        'real_visual_tcc_bundle': str(visual_tcc.bundle_path),
        'real_visual_tcc_bundle_sha256': visual_tcc.bundle_sha256,
        'source_hashes': source_hashes,
        'train_dataset_sha256': {str(Path(p).resolve()): sha(Path(p).resolve()) for p in train_datasets},
        'bc_policy_in_loop': False,
        'teacher_at_inference': False,
    }
    manifest_path = ckpt_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest


def load_real_visual_checkpoint(ckpt_dir, device='cuda:0'):
    ckpt_dir = Path(ckpt_dir).resolve()
    manifest = json.loads((ckpt_dir / 'manifest.json').read_text())
    policy_path = ckpt_dir / 'policy.pt'
    cfg_path = ckpt_dir / 'config.json'
    if sha(policy_path) != manifest['policy_sha256']:
        raise ValueError('archived policy.pt SHA256 mismatch')
    if sha(cfg_path) != manifest['config_sha256']:
        raise ValueError('archived config.json SHA256 mismatch')
    if sha(Path(manifest['real_visual_tcc_bundle'])) != manifest['real_visual_tcc_bundle_sha256']:
        raise ValueError('archived real_visual_tcc_bundle SHA256 mismatch')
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
    cfg = json.loads(cfg_path.read_text())
    return dict(
        actor=actor,
        obs_mean=ckpt['obs_mean'],
        obs_std=ckpt['obs_std'],
        skill_params=ckpt['skill_params'],
        reward_mode=ckpt['reward_mode'],
        gamma_step=float(ckpt['gamma_step']),
        real_visual_tcc_bundle=Path(manifest['real_visual_tcc_bundle']),
        scoring_mode=ckpt.get('scoring_mode', 'bundle'),
        monotonic_phi=bool(ckpt.get('monotonic_phi', False)),
        cfg=cfg,
        manifest=manifest,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--real-visual-tcc-bundle', type=Path)
    p.add_argument('--train-datasets', type=Path, nargs='+')
    p.add_argument('--baseline-dataset', type=Path, required=True)
    p.add_argument('--baseline-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reward-mode', choices=('real_visual_tcc_dense', 'real_visual_tcc_pure'), default='real_visual_tcc_dense')
    p.add_argument('--interactions', type=int, default=240000)
    p.add_argument('--train-max-steps', type=int, default=7500)
    p.add_argument('--gamma-step', type=float, default=0.9997)
    p.add_argument('--updates-per-step', type=int, default=6)
    p.add_argument('--learning-starts', type=int, default=120)
    p.add_argument('--target-entropy-ratio', type=float, default=0.12)
    p.add_argument('--train-seed', type=int, default=98831)
    p.add_argument('--reward-seed', type=int, default=98831)
    p.add_argument('--budget-per-goal', type=int, default=3)
    p.add_argument('--evaluation-reset-retries', type=int, default=2)
    p.add_argument('--fresh-evaluation', action='store_true')
    p.add_argument('--load-actor-stdin', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--camera-smoke-only', action='store_true')
    p.add_argument('--save-checkpoint-dir', type=Path)
    p.add_argument('--evaluate-archived-checkpoint', type=Path)
    p.add_argument('--capture-front-video', action='store_true')
    p.add_argument('--scoring-mode', choices=('bundle', 'softmax', 'xirl_mean', 'softmax_x_xirl_mean'), default='bundle')
    p.add_argument('--monotonic-phi', action='store_true')
    p.add_argument('--allow-heldout-pairs', action='store_true')
    a = p.parse_args()

    stdin_bundle = decode_visual_actor_bundle(sys.stdin.buffer.read()) if a.load_actor_stdin else None
    archived_bundle = load_real_visual_checkpoint(a.evaluate_archived_checkpoint, device='cuda:0') if a.evaluate_archived_checkpoint else None
    if archived_bundle is not None:
        a.real_visual_tcc_bundle = archived_bundle['real_visual_tcc_bundle']
        if a.scoring_mode == 'bundle' and archived_bundle.get('scoring_mode'):
            a.scoring_mode = archived_bundle['scoring_mode']
        if archived_bundle.get('monotonic_phi'):
            a.monotonic_phi = True

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)

    source_files = [
        Path(__file__).resolve(),
        Path(__file__).with_name('irl_real_visual_tcc.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_library.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_rl.py').resolve(),
        Path(__file__).with_name('irl_assisted_action_wrapper.py').resolve(),
        Path(__file__).with_name('irl_reset_verification.py').resolve(),
    ]
    snapshot = a.output / 'sources'
    snapshot.mkdir()
    source_hashes = {}
    for path in source_files:
        data = path.read_bytes()
        source_hashes[path.name] = hashlib.sha256(data).hexdigest()
        (snapshot / path.name).write_bytes(data)

    baseline = json.loads(a.baseline_report.read_text())
    with h5py.File(a.baseline_dataset, 'r') as f:
        if not f.attrs['complete'] or f.attrs.get('evaluation_sha256') != sha(a.baseline_report):
            raise ValueError('baseline incomplete or report hash mismatch')
        groups = [f['episodes'][k] for k in sorted(f['episodes'])]
        eval_seed = int(groups[0].attrs['seed'])
        baseline_initial = np.stack([g['observation'][0] for g in groups])
        recorded_args = json.loads(f.attrs['arguments_json'])
        baseline_policy_sha = f.attrs['policy_sha256']
        baseline_scene_sha = f.attrs['scene_manifest_sha256']
    n = len(groups)

    args = json.loads(REFERENCE.read_text())[3:]
    for flag in ('--sources', '--targets'):
        if a.allow_heldout_pairs or flag_values(recorded_args, flag) != flag_values(args, flag):
            set_flag_values(args, flag, flag_values(recorded_args, flag))
    for flag, value in (('--seed', eval_seed), ('--episodes', n), ('--num_envs', n), ('--output', a.output / 'runtime')):
        args[args.index(flag) + 1] = str(value)
    if '--diagnostic_events' in args:
        args.remove('--diagnostic_events')
    if a.capture_front_video:
        if n != 1:
            raise ValueError('--capture-front-video requires 1 episode')
        args.append('--video')

    selected = None
    skill_params = None
    obs_mean = None
    obs_std = None
    if stdin_bundle is None and archived_bundle is None and not a.camera_smoke_only:
        selected = select_demonstrations(a.train_datasets, budget_per_goal=a.budget_per_goal, seed=a.reward_seed)
        skill_params = fit_skill_library_from_demos(selected)
        obs_mean, obs_std = compute_demo_obs_norm(selected, skill_params)

    original_import = builtins.__import__
    original_vec_reset = [None]
    vec_holder = [None]
    hooked = [False]
    launcher_hooked = [False]

    def run_probe(vec):
        def stop_before_archived_evaluation():
            main_module = sys.modules['autonomy_main']
            write_original = main_module.write

            def distinguish_controlled_stop(path, value):
                if Path(path).name == 'error.json' and value.get('type') == 'ProbeFinished':
                    write_original(
                        Path(path).with_name('probe_controlled_stop.json'),
                        dict(reason='real-dVRK visual TCC skill+RL probe complete; BC skipped'),
                    )
                else:
                    write_original(path, value)

            main_module.write = distinguish_controlled_stop
            raise ProbeFinished('real visual TCC probe finished')

        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        initial = np.asarray(original_vec_reset[0])
        initial_error = float(np.max(np.abs(initial - baseline_initial)))
        if initial_error > 1e-4:
            raise ValueError(f'baseline initial observations differ: {initial_error}')

        visual_tcc = RealVisualTCCEnsemble(a.real_visual_tcc_bundle, device='cuda:0', scoring_mode=a.scoring_mode)
        cam = PerEnvCameraGrabber(vec.env, width=640, height=360, settle_renders=2, crop_box=visual_tcc.isaac_crop)

        try:
            if a.camera_smoke_only:
                snap_dir = a.output / 'camera_smoke'
                snap_dir.mkdir()
                t0 = time.monotonic()
                phis = []
                for i in range(min(3, n)):
                    rgb = cam.grab_env_rgb(i, apply_crop=True)
                    cv2.imwrite(str(snap_dir / f'env_{i}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    f0, _ = visual_tcc.extract_backbone_feat(rgb, t0_stats=None)
                    rp, gp, cf = visual_tcc.score_delta(f0, f0)
                    phis.append(dict(env=i, raw_phi=rp, gated_phi=gp, conf=cf, shape=list(rgb.shape)))
                dt = time.monotonic() - t0
                rep = dict(complete=True, camera_smoke=True, envs_checked=len(phis), wall_s=dt, render_calls=cam.render_calls,
                           bundle_sha256=visual_tcc.bundle_sha256, phis=phis)
                (a.output / 'camera_smoke.json').write_text(json.dumps(rep, indent=2) + '\n')
                print(json.dumps(rep, indent=2), flush=True)
                stop_before_archived_evaluation()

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
                tmeta = stdin_bundle['metadata']
                train_inter = int(tmeta['train_info'].get('sim_interactions', 0))
                train_dec = int(tmeta['train_info'].get('rl_decisions', 0))
                training_wall = float(tmeta.get('training_wall_s', 0.0))
                selected_ids = tmeta.get('reward_training_ids', [])
                demo_count = int(tmeta.get('demo_count', 0))
            elif archived_bundle is not None:
                actor = archived_bundle['actor']
                obs_mean_use = archived_bundle['obs_mean']
                obs_std_use = archived_bundle['obs_std']
                params_use = archived_bundle['skill_params']
                cfg = archived_bundle['cfg']
                train_inter = int(cfg.get('training_interactions', 0))
                train_dec = int(cfg.get('training_rl_decisions', 0))
                training_wall = float(cfg.get('training_wall_s', 0.0))
                selected_ids = cfg.get('reward_training_ids', [])
                demo_count = int(cfg.get('demo_count', 0))
            else:
                params_use = skill_params
                obs_mean_use = obs_mean
                obs_std_use = obs_std
                orig_ep_steps = int(vec.episode_steps)
                if a.train_max_steps > 0:
                    vec.episode_steps = int(a.train_max_steps)
                vec.reset_rng.manual_seed(a.train_seed)
                vec.pair_cursor = 0
                executor_train = TCCDemoSkillExecutor(params_use, vec.num_envs)
                train_env = VisualAsyncOptionEnv(
                    guarded, executor_train, visual_tcc, cam,
                    reward_mode=a.reward_mode, gamma_step=a.gamma_step, gamma_opt=0.96, eval_mode=False,
                    monotonic_phi=a.monotonic_phi,
                )
                start = time.monotonic()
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
                training_wall = time.monotonic() - start
                vec.episode_steps = orig_ep_steps
                selected_ids = [x['id'] for x in selected]
                demo_count = len(selected)
                train_inter = int(train_info.get('sim_interactions', 0))
                train_dec = int(train_info.get('rl_decisions', 0))

                train_report = dict(
                    complete=True,
                    method=f'Real-dVRK Visual XIRL/TCC + DiscreteSAC+SIL ({a.reward_mode}) without BC in loop',
                    bc_policy_in_loop=False,
                    teacher_at_inference=False,
                    policy_mode='rl_from_scratch',
                    reward_mode=a.reward_mode,
                    real_visual_tcc_bundle=str(visual_tcc.bundle_path),
                    real_visual_tcc_bundle_sha256=visual_tcc.bundle_sha256,
                    real_tcc_train_episodes=visual_tcc.train_eps,
                    scoring_mode=visual_tcc.scoring_mode,
                    isaac_crop=list(visual_tcc.isaac_crop),
                    t0_norm=bool(visual_tcc.t0_norm),
                    monotonic_phi=bool(a.monotonic_phi),
                    target_entropy_ratio=float(a.target_entropy_ratio),
                    learning_starts=int(a.learning_starts),
                    train_seed=a.train_seed,
                    reward_seed=a.reward_seed,
                    budget_per_goal=a.budget_per_goal,
                    demo_count=demo_count,
                    reward_training_ids=selected_ids,
                    training_interactions=train_inter,
                    training_rl_decisions=train_dec,
                    training_visual_queries=int(train_env.visual_queries),
                    training_render_calls=int(cam.render_calls),
                    training_wall_s=training_wall,
                    train_info={k: v for k, v in train_info.items() if k != 'completed_episodes'},
                    completed_episodes=len(train_info.get('completed_episodes', [])),
                    cases=train_info.get('completed_episodes', []),
                )
                with (a.output / 'training.json').open('x') as out:
                    json.dump(train_report, out, indent=2, allow_nan=False)
                    out.write('\n')

                if a.save_checkpoint_dir:
                    manifest = save_real_visual_checkpoint(
                        a.save_checkpoint_dir, actor, obs_mean_use, obs_std_use, params_use,
                        a.reward_mode, a.gamma_step, visual_tcc, train_report, source_files, a.train_datasets,
                    )
                    with (a.output / 'saved_checkpoint_manifest.json').open('x') as out:
                        json.dump(manifest, out, indent=2, allow_nan=False)
                        out.write('\n')

                if a.fresh_evaluation:
                    parent_meta = dict(
                        train_seed=a.train_seed,
                        reward_seed=a.reward_seed,
                        reward_mode=a.reward_mode,
                        budget_per_goal=a.budget_per_goal,
                        demo_count=demo_count,
                        reward_training_ids=selected_ids,
                        training_wall_s=training_wall,
                        train_info={k: v for k, v in train_info.items() if k != 'completed_episodes'},
                        training_report_sha256=sha(a.output / 'training.json'),
                    )
                    payload, payload_sha = encode_visual_actor_bundle(
                        actor, obs_mean_use, obs_std_use, params_use, a.reward_mode, a.gamma_step, parent_meta,
                    )
                    child_output = a.output / 'fresh_evaluation'
                    cmd = [
                        sys.executable, '-u', str(Path(__file__).resolve()),
                        '--real-visual-tcc-bundle', str(visual_tcc.bundle_path),
                        '--baseline-dataset', str(a.baseline_dataset.resolve()),
                        '--baseline-report', str(a.baseline_report.resolve()),
                        '--output', str(child_output),
                        '--interactions', '0',
                        '--reward-mode', a.reward_mode,
                        '--train-seed', str(a.train_seed),
                        '--reward-seed', str(a.reward_seed),
                        '--budget-per-goal', str(a.budget_per_goal),
                        '--evaluation-reset-retries', str(a.evaluation_reset_retries),
                        '--gamma-step', str(a.gamma_step),
                        '--scoring-mode', visual_tcc.scoring_mode,
                        '--load-actor-stdin',
                    ]
                    if a.monotonic_phi:
                        cmd.append('--monotonic-phi')
                    if a.allow_heldout_pairs:
                        cmd.append('--allow-heldout-pairs')
                    cam.close()
                    print('[Real-Visual-TCC] starting fresh Isaac evaluation (pipe)', flush=True)
                    child = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                    child.communicate(input=payload)
                    del payload
                    report_path = child_output / 'rl_probe.json'
                    if child.returncode != 0 or not report_path.is_file():
                        raise RuntimeError(f'fresh evaluation failed exit={child.returncode} see {child_output}')
                    with (a.output / 'fresh_evaluation_link.json').open('x') as out:
                        json.dump(dict(
                            report=str(report_path.resolve()),
                            report_sha256=sha(report_path),
                            training_report_sha256=parent_meta['training_report_sha256'],
                            actor_payload_sha256=payload_sha,
                            actor_transport='anonymous pipe in memory',
                        ), out, indent=2)
                        out.write('\n')
                    stop_before_archived_evaluation()

            executor_eval = TCCDemoSkillExecutor(params_use, vec.num_envs)
            eval_env = VisualAsyncOptionEnv(
                guarded, executor_eval, visual_tcc, cam,
                reward_mode=a.reward_mode, gamma_step=a.gamma_step, eval_mode=True,
                monotonic_phi=a.monotonic_phi,
            )
            obs_110, reset_error, actual_resets, reset_attempts = verified_reset(
                guarded, vec, baseline_initial, baseline_cases=baseline['cases'], seed=eval_seed,
                retries=a.evaluation_reset_retries,
            )
            eval_env.sync_from_obs(obs_110)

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
                            f'[Real-Visual-TCC EVAL] id={i} pair={rows[i]["reset"]["source"]}->{rows[i]["reset"]["target"]} '
                            f'success={rows[i]["success"]} fail={rows[i]["failure"]} to={rows[i]["timeout"]} '
                            f'len={rows[i]["length"]} force={rows[i]["peak_force_n"]:.3f} phi={tr["end_phi"]:.3f}',
                            flush=True,
                        )

            report = dict(
                complete=True,
                method=f'Real-dVRK Visual XIRL/TCC + DiscreteSAC+SIL ({a.reward_mode}) without BC in loop',
                policy_mode='rl_from_scratch',
                reward_mode=a.reward_mode,
                bc_policy_in_loop=False,
                teacher_at_inference=False,
                retained_checkpoint=bool(a.evaluate_archived_checkpoint or a.save_checkpoint_dir),
                archived_checkpoint=str(a.evaluate_archived_checkpoint.resolve()) if a.evaluate_archived_checkpoint else None,
                real_visual_tcc_bundle=str(visual_tcc.bundle_path),
                real_visual_tcc_bundle_sha256=visual_tcc.bundle_sha256,
                real_tcc_train_episodes=visual_tcc.train_eps,
                scoring_mode=visual_tcc.scoring_mode,
                isaac_crop=list(visual_tcc.isaac_crop),
                t0_norm=bool(visual_tcc.t0_norm),
                monotonic_phi=bool(a.monotonic_phi),
                heldout_pair=bool(a.allow_heldout_pairs),
                reset_records_verified=True,
                evaluation_reset_attempts=reset_attempts,
                demo_count=demo_count,
                reward_training_ids=selected_ids,
                reward_budget_per_goal=a.budget_per_goal,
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
                evaluation_visual_queries=int(eval_env.visual_queries),
                evaluation_render_calls=int(cam.render_calls),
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
                    original_vec_reset[0] = np.array(obs, copy=True)
                return obs

            cls.reset = capture_reset
        if name == 'autonomy_learning' and fromlist and 'load_policy' in fromlist and not hooked[0]:
            hooked[0] = True

            def probe_instead(path, device):
                if vec_holder[0] is None:
                    raise RuntimeError('environment was not captured')
                run_probe(vec_holder[0])

            result.load_policy = probe_instead
        return result

    builtins.__import__ = wrapped_import
    try:
        sys.argv = [str(REPLAY)] + args
        invoke_frozen_replay(REPLAY)
    finally:
        builtins.__import__ = original_import
    if not any((a.output / nm).is_file() for nm in ('rl_probe.json', 'fresh_evaluation_link.json', 'camera_smoke.json')):
        error = a.output / 'runtime' / 'error.json'
        detail = error.read_text() if error.is_file() else 'no error report'
        raise RuntimeError(f'real visual TCC run did not produce report: {detail}')


if __name__ == '__main__':
    main()
