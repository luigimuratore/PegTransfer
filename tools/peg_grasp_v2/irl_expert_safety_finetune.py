#!/usr/bin/env python3
"""Stage-3 Expert-Style & Safety Lagrangian Fine-Tuning over an archived Real-dVRK Visual XIRL/TCC policy.

Starts from an archived Real-dVRK Visual XIRL/TCC checkpoint (zero-init residual continuous modulation head)
and fine-tunes continuous motion-modulation parameters (speed_scale, command low-pass smooth_alpha,
and grip force_scale) with Primal-Dual Lagrangian Continuous SAC using:
  1. Real-dVRK Visual XIRL/TCC task progress + terminal outcome bonus,
  2. Real-dVRK kinematic surgical style reward (smoothness + near-contact gentleness calibrated to expert profile),
  3. Explicit physical safety constraints (peak finger force margin & command/TCP jerk bounds).

Also supports --record-traces-npz during evaluation to save full 100 Hz trajectories (TCP, forces, peg,
motor commands, skills, phi) for publication figures and color-coded trail/HUD split-screen videos.
"""
import argparse
import builtins
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_expert_safety_metrics import (
    compute_isaac_trace_safety_metrics,
    score_option_style_and_safety,
)
from irl_independent_experiment import (
    REFERENCE,
    REPLAY,
    flag_values,
    invoke_frozen_replay,
    set_flag_values,
    sha,
)
from irl_real_visual_tcc_experiment import (
    PerEnvCameraGrabber,
    RealVisualTCCEnsemble,
    VisualAsyncOptionEnv,
    load_real_visual_checkpoint,
)
from irl_reset_verification import verified_reset
from irl_tcc_skill_library import (
    NUM_SKILLS,
    SKILL_MAX_SUBSTEPS,
    SKILL_NEED_HOLD,
    SKILL_NAMES,
    SKILL_OBS_DIM,
    TCCDemoSkillExecutor,
)
from irl_tcc_skill_rl import DiscreteSkillActor

MOD_DIM = 3  # (speed_scale, smooth_alpha, force_scale)
POSE_CHANNELS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)


class ProbeFinished(Exception):
    pass


def raw_to_mod_params(raw_a):
    """Map raw unbounded actions (-inf, +inf) -> (speed_scale, smooth_alpha, force_scale).

    At raw_a = (0, 0, 0): returns neutral identity (1.0, 1.0, 1.0) so zero-init preserves base XIRL policy!
    """
    a = np.asarray(raw_a, dtype=np.float32)
    single = a.ndim == 1
    if single:
        a = a[None]
    t = np.tanh(a)
    # speed_scale: 0 -> 1.0, -1 -> 0.50, +1 -> 1.05
    speed_scale = np.where(t[:, 0] >= 0.0, 1.0 + 0.05 * t[:, 0], 1.0 + 0.50 * t[:, 0])
    # smooth_alpha: 0 -> 1.0 (no filter), -1 -> 0.20 (strong smooth), +1 -> 1.0
    smooth_alpha = np.where(t[:, 1] >= 0.0, 1.0, 1.0 + 0.80 * t[:, 1])
    # force_scale: 0 -> 1.0, -1 -> 0.68, +1 -> 1.05
    force_scale = np.where(t[:, 2] >= 0.0, 1.0 + 0.05 * t[:, 2], 1.0 + 0.32 * t[:, 2])
    out = np.stack((
        np.clip(speed_scale, 0.50, 1.05),
        np.clip(smooth_alpha, 0.20, 1.00),
        np.clip(force_scale, 0.68, 1.05),
    ), axis=-1).astype(np.float32)
    return out[0] if single else out


class SafetyStyleModulator(nn.Module):
    """Gaussian continuous policy over 3D motion-modulation residuals conditioned on (obs_norm_21, skill_onehot_7)."""

    def __init__(self, obs_dim=SKILL_OBS_DIM, num_skills=NUM_SKILLS, hidden=64):
        super().__init__()
        in_dim = int(obs_dim + num_skills)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden, MOD_DIM)
        self.log_std_head = nn.Linear(hidden, MOD_DIM)
        # Zero-init mean head so step-0 deterministic output is exact neutral identity (1.0, 1.0, 1.0)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, -1.2)

    def _cat(self, obs_norm, skill_idx):
        oh = F.one_hot(skill_idx.long(), num_classes=NUM_SKILLS).to(obs_norm.dtype)
        return torch.cat((obs_norm, oh), dim=-1)

    def forward(self, obs_norm, skill_idx):
        h = self.net(self._cat(obs_norm, skill_idx))
        mean = self.mean_head(h).clamp(-3.0, 3.0)
        log_std = self.log_std_head(h).clamp(-4.0, 0.5)
        return mean, log_std

    def sample(self, obs_norm, skill_idx):
        mean, log_std = self.forward(obs_norm, skill_idx)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        raw = mean + std * eps
        squashed = torch.tanh(raw)
        log_prob = (-0.5 * ((raw - mean) / std) ** 2 - log_std - 0.5 * np.log(2.0 * np.pi)).sum(dim=-1)
        log_prob = log_prob - torch.log((1.0 - squashed.pow(2)).clamp_min(1e-6)).sum(dim=-1)
        return raw, squashed, log_prob

    @torch.no_grad()
    def act_deterministic(self, obs_norm, skill_idx):
        mean, _ = self.forward(obs_norm, skill_idx)
        return mean


class ModCritic(nn.Module):
    def __init__(self, obs_dim=SKILL_OBS_DIM, num_skills=NUM_SKILLS, hidden=128):
        super().__init__()
        in_dim = int(obs_dim + num_skills + MOD_DIM)
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs_norm, skill_idx, mod_a):
        oh = F.one_hot(skill_idx.long(), num_classes=NUM_SKILLS).to(obs_norm.dtype)
        x = torch.cat((obs_norm, oh, mod_a), dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ModulatedSkillExecutor(TCCDemoSkillExecutor):
    """Wraps TCCDemoSkillExecutor with per-env continuous (speed_scale, smooth_alpha, force_scale) modulation."""

    def __init__(self, params, num_envs):
        super().__init__(params, num_envs)
        self.base_f0 = float(params['f0_target'])
        self.base_f1 = float(params['f1_target'])
        self.mod_params = np.ones((self.num_envs, MOD_DIM), dtype=np.float32)
        self.prev_cmd = np.zeros((self.num_envs, 14), dtype=np.float32)
        self.has_prev = np.zeros(self.num_envs, dtype=bool)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self, 'mod_params') or env_ids is None:
            self.mod_params = np.ones((self.num_envs, MOD_DIM), dtype=np.float32)
            self.prev_cmd = np.zeros((self.num_envs, 14), dtype=np.float32)
            self.has_prev = np.zeros(self.num_envs, dtype=bool)
        else:
            ids = np.asarray(env_ids, dtype=np.int64)
            if len(ids):
                self.mod_params[ids] = 1.0
                self.prev_cmd[ids] = 0.0
                self.has_prev[ids] = False

    def set_modulation(self, env_ids, mod_batch):
        self.mod_params[env_ids] = np.asarray(mod_batch, dtype=np.float32)

    def act(self, obs_110, skills):
        # Compute per-env base action using mean force_scale (per-env scaling applied cleanly)
        # Apply force_scale per env by evaluating jaw force gently without mutating shared params permanently
        base_u = super().act(obs_110, skills)
        out = base_u.copy()
        for i in range(self.num_envs):
            spd, alpha, fscale = float(self.mod_params[i, 0]), float(self.mod_params[i, 1]), float(self.mod_params[i, 2])
            out[i, POSE_CHANNELS] *= spd
            # Soften jaw closing increment when force_scale < 1.0 and contact force already exceeds scaled target
            obs = obs_110[i]
            f0 = np.linalg.norm(obs[21:27].reshape(2, 3), axis=-1)
            f1 = np.linalg.norm(obs[62:68].reshape(2, 3), axis=-1)
            ref_j0 = float(2.0 * obs[40] - 1.0)
            ref_j1 = float(2.0 * obs[81] - 1.0)
            if fscale < 0.999:
                if f0.min() >= 0.80 * self.base_f0 * fscale and out[i, 6] < ref_j0:
                    out[i, 6] = ref_j0
                if f0.max() > 1.25 * self.base_f0 * fscale and out[i, 6] <= ref_j0:
                    out[i, 6] = min(1.0, ref_j0 + 0.002)
                if f1.min() >= 0.80 * self.base_f1 * fscale and out[i, 13] < ref_j1:
                    out[i, 13] = ref_j1
                if f1.max() > 1.25 * self.base_f1 * fscale and out[i, 13] <= ref_j1:
                    out[i, 13] = min(1.0, ref_j1 + 0.002)
            # Exponential low-pass filter on pose velocity channels (reduces jerk & force spikes)
            if self.has_prev[i] and alpha < 0.999:
                out[i, POSE_CHANNELS] = alpha * out[i, POSE_CHANNELS] + (1.0 - alpha) * self.prev_cmd[i, POSE_CHANNELS]
            self.prev_cmd[i] = out[i]
            self.has_prev[i] = True
        return np.clip(out, -1.0, 1.0).astype(np.float32)


class SafetyTraceVisualOptionEnv(VisualAsyncOptionEnv):
    """VisualAsyncOptionEnv with continuous motion modulation, per-option safety/style metrics & optional 100 Hz traces."""

    def __init__(
        self,
        guarded_venv,
        executor,
        visual_tcc,
        cam_grabber,
        expert_profile,
        reward_mode='real_visual_tcc_dense',
        gamma_step=0.9997,
        gamma_opt=0.96,
        eval_mode=False,
        monotonic_phi=True,
        force_safe_n=0.38,
        record_traces=False,
    ):
        super().__init__(
            guarded_venv, executor, visual_tcc, cam_grabber,
            reward_mode=reward_mode, gamma_step=gamma_step, gamma_opt=gamma_opt,
            eval_mode=eval_mode, monotonic_phi=monotonic_phi,
        )
        self.expert_profile = expert_profile
        self.force_safe_n = float(force_safe_n)
        self.record_traces = bool(record_traces)
        self.current_raw_mod = np.zeros((self.num_envs, MOD_DIM), dtype=np.float32)
        self._opt_fmax = [[] for _ in range(self.num_envs)]
        self._opt_du_sq = [[] for _ in range(self.num_envs)]
        self._opt_jerk = [[] for _ in range(self.num_envs)]
        self._opt_near_spd = [[] for _ in range(self.num_envs)]
        self._prev_u = np.zeros((self.num_envs, 14), dtype=np.float32)
        self._prev_tip = np.zeros((self.num_envs, 2, 3), dtype=np.float32)
        self._prev_vel = np.zeros((self.num_envs, 2, 3), dtype=np.float32)
        self._prev_acc = np.zeros((self.num_envs, 2, 3), dtype=np.float32)
        self._has_kin = np.zeros(self.num_envs, dtype=bool)
        self._ep_traces = [[] for _ in range(self.num_envs)]
        self.finished_traces = [None] * self.num_envs

    def _reset_kin_buffers(self, ids):
        for i in ids:
            self._opt_fmax[i] = []
            self._opt_du_sq[i] = []
            self._opt_jerk[i] = []
            self._opt_near_spd[i] = []
            self._has_kin[i] = False
            self._prev_u[i] = 0.0
            self._prev_vel[i] = 0.0
            self._prev_acc[i] = 0.0

    def sync_from_obs(self, obs_110):
        out = super().sync_from_obs(obs_110)
        self._reset_kin_buffers(range(self.num_envs))
        self._ep_traces = [[] for _ in range(self.num_envs)]
        self.finished_traces = [None] * self.num_envs
        return out

    def step_until_option_done_modulated(self, select_skill_and_mod_fn, active_mask=None):
        active = self._active_mask if active_mask is None else np.asarray(active_mask, dtype=bool)
        if not np.any(active):
            return []
        ready_ids = np.flatnonzero(self.needs_action & active)
        if len(ready_ids):
            chosen_skill, chosen_raw_mod = select_skill_and_mod_fn(self._cur_obs_21[ready_ids])
            chosen_skill = np.asarray(chosen_skill, dtype=np.int64).reshape(len(ready_ids))
            chosen_raw_mod = np.asarray(chosen_raw_mod, dtype=np.float32).reshape(len(ready_ids), MOD_DIM)
            self.current_skill[ready_ids] = chosen_skill
            self.current_raw_mod[ready_ids] = chosen_raw_mod
            self.executor.set_modulation(ready_ids, raw_to_mod_params(chosen_raw_mod))
            self.opt_steps[ready_ids] = 0
            self.hold_cnt[ready_ids] = 0
            self.opt_start_obs[ready_ids] = self._cur_obs_21[ready_ids]
            self.opt_start_phi[ready_ids] = self._cur_phi[ready_ids]
            self.needs_action[ready_ids] = False
            self.rl_decisions += len(ready_ids)
            for rid in ready_ids.tolist():
                self._opt_fmax[rid] = []
                self._opt_du_sq[rid] = []
                self._opt_jerk[rid] = []
                self._opt_near_spd[rid] = []
        self.current_skill[~active] = -1

        dt = 0.01
        while True:
            motor = self.executor.act(self._last_obs_110, self.current_skill)
            obs_110, _, step_done, step_infos = self.guarded_venv.step(motor)
            obs_110 = np.asarray(obs_110, dtype=np.float32)
            self.simulation_interactions += int(active.sum()) if self.eval_mode else int(self.num_envs)
            self.opt_steps += 1
            done_arr = np.asarray(step_done, dtype=bool)

            # Collect 100 Hz kinematic/force telemetry for active envs
            for i in np.flatnonzero(active).tolist():
                o = obs_110[i]
                tip0 = o[0:3] * 0.1
                tip1 = o[41:44] * 0.1
                peg = o[82:85] * 0.1
                f0_m = float(np.linalg.norm(o[21:27].reshape(2, 3), axis=-1).max())
                f1_m = float(np.linalg.norm(o[62:68].reshape(2, 3), axis=-1).max())
                fm = max(f0_m, f1_m)
                tips = np.stack((tip0, tip1), axis=0)
                if self._has_kin[i]:
                    vel = (tips - self._prev_tip[i]) / dt
                    acc = (vel - self._prev_vel[i]) / dt
                    jerk = (acc - self._prev_acc[i]) / dt
                    jerk_sq = float(0.5 * np.sum(jerk ** 2))
                    du = motor[i, POSE_CHANNELS] - self._prev_u[i, POSE_CHANNELS]
                    du_sq = float(np.sum(du ** 2))
                    v0n, v1n = float(np.linalg.norm(vel[0])), float(np.linalg.norm(vel[1]))
                    near_v = []
                    if np.linalg.norm(tip0 - peg) < 0.015:
                        near_v.append(v0n)
                    if np.linalg.norm(tip1 - peg) < 0.015:
                        near_v.append(v1n)
                    self._opt_du_sq[i].append(du_sq)
                    self._opt_jerk[i].append(jerk_sq)
                    if near_v:
                        self._opt_near_spd[i].append(float(np.mean(near_v)))
                    self._prev_vel[i] = vel
                    self._prev_acc[i] = acc
                self._prev_tip[i] = tips
                self._prev_u[i] = motor[i]
                self._has_kin[i] = True
                self._opt_fmax[i].append(fm)
                if self.record_traces:
                    self._ep_traces[i].append((
                        tip0.copy(), tip1.copy(), peg.copy(), f0_m, f1_m,
                        motor[i].copy(), int(self.current_skill[i]), float(self._cur_phi[i]),
                    ))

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
                base_rewards = self._compute_option_reward(
                    self.opt_start_phi[done_ids], end_phi, success, failure,
                    self.opt_steps[done_ids].astype(np.float32),
                )
                reset_ids = done_ids[done_arr[done_ids]]
                if len(reset_ids):
                    if self.record_traces:
                        for rid in reset_ids.tolist():
                            if self.finished_traces[rid] is None and self._ep_traces[rid]:
                                rows = self._ep_traces[rid]
                                self.finished_traces[rid] = dict(
                                    tip0=np.stack([r[0] for r in rows]),
                                    tip1=np.stack([r[1] for r in rows]),
                                    peg=np.stack([r[2] for r in rows]),
                                    f0_max=np.array([r[3] for r in rows], dtype=np.float32),
                                    f1_max=np.array([r[4] for r in rows], dtype=np.float32),
                                    motor_cmd=np.stack([r[5] for r in rows]),
                                    skill=np.array([r[6] for r in rows], dtype=np.int64),
                                    phi=np.array([r[7] for r in rows], dtype=np.float32),
                                )
                            self._ep_traces[rid] = []
                    self.executor.reset(reset_ids)
                    self._reset_kin_buffers(reset_ids.tolist())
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
                    ss = score_option_style_and_safety(
                        self._opt_fmax[i], self._opt_du_sq[i], self._opt_jerk[i],
                        self._opt_near_spd[i], self.expert_profile, force_safe_n=self.force_safe_n,
                    )
                    done_i = bool(done_arr[i])
                    term_i = 0.0 if (not done_i or truncated[j]) else 1.0
                    transitions.append(dict(
                        env_id=int(i),
                        obs=self.opt_start_obs[i].copy(),
                        skill=int(self.current_skill[i]),
                        raw_mod=self.current_raw_mod[i].copy(),
                        base_reward=float(base_rewards[j]),
                        style_reward=float(ss['style_reward']),
                        force_cost=float(ss['force_cost']),
                        rough_cost=float(ss['rough_cost']),
                        opt_f_peak=float(ss['f_peak']),
                        opt_du_rms=float(ss['du_rms']),
                        next_obs=end_obs_21[j].copy(),
                        discount=float(self.gamma_opt),
                        term=term_i,
                        steps=int(self.opt_steps[i]),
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


def train_lagrangian_modulator(
    macro_env,
    base_actor,
    obs_mean,
    obs_std,
    total_sim_steps=120000,
    seed=98831,
    style_weight=1.5,
    force_budget=0.02,
    rough_budget=0.05,
    lambda_lr=0.15,
    device='cuda:0',
):
    """Primal-Dual Lagrangian Continuous SAC fine-tuning of SafetyStyleModulator over frozen XIRL skill actor."""
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    base_actor.eval()
    for p in base_actor.parameters():
        p.requires_grad_(False)

    mod_actor = SafetyStyleModulator(SKILL_OBS_DIM, NUM_SKILLS, hidden=64).to(device)
    critic = ModCritic(SKILL_OBS_DIM, NUM_SKILLS, hidden=128).to(device)
    target_critic = copy.deepcopy(critic).to(device)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    mod_opt = torch.optim.Adam(mod_actor.parameters(), lr=5e-4)
    crit_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    log_alpha = torch.tensor(np.log(0.10), device=device, dtype=torch.float32, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=3e-4)
    target_entropy = -float(MOD_DIM) * 0.5

    lam_f = 2.0
    lam_r = 1.5

    mean_t = torch.as_tensor(obs_mean, device=device, dtype=torch.float32)
    std_t = torch.as_tensor(obs_std, device=device, dtype=torch.float32)

    buf = []
    cap = 30000
    batch_size = 64
    completed = []
    history = []
    next_log = 24000
    macro_env.reset()

    def select_fn(obs_batch):
        with torch.no_grad():
            on = torch.clamp((torch.as_tensor(obs_batch, device=device, dtype=torch.float32) - mean_t) / std_t, -10.0, 10.0)
            sk = base_actor.act_deterministic(on)
            if len(buf) < 60:
                # Safe exploratory sampling around gentle/smooth region (-0.8..+0.2)
                raw = rng.uniform(-0.85, 0.20, size=(len(obs_batch), MOD_DIM)).astype(np.float32)
            else:
                raw_t, _, _ = mod_actor.sample(on, sk)
                raw = raw_t.cpu().numpy().astype(np.float32)
            return sk.cpu().numpy(), raw

    total_updates = 0
    while macro_env.simulation_interactions < int(total_sim_steps):
        trs = macro_env.step_until_option_done_modulated(select_fn)
        for tr in trs:
            buf.append(tr)
            if len(buf) > cap:
                buf.pop(0)
            if tr['done'] and 'metrics' in tr['info']:
                m = dict(tr['info']['metrics'])
                m['sim_interactions'] = int(macro_env.simulation_interactions)
                completed.append(m)

        if len(buf) >= max(64, batch_size) and trs:
            # Primal-dual multiplier update on recent transitions
            recent_fc = float(np.mean([tr['force_cost'] for tr in trs]))
            recent_rc = float(np.mean([tr['rough_cost'] for tr in trs]))
            lam_f = float(np.clip(lam_f + lambda_lr * (recent_fc - force_budget), 0.5, 15.0))
            lam_r = float(np.clip(lam_r + lambda_lr * (recent_rc - rough_budget), 0.5, 10.0))

            for _ in range(4 * len(trs)):
                idx = rng.integers(0, len(buf), size=batch_size)
                s = torch.as_tensor(np.stack([buf[k]['obs'] for k in idx]), device=device, dtype=torch.float32)
                sn = torch.as_tensor(np.stack([buf[k]['next_obs'] for k in idx]), device=device, dtype=torch.float32)
                sk = torch.as_tensor([buf[k]['skill'] for k in idx], device=device, dtype=torch.long)
                am = torch.tanh(torch.as_tensor(np.stack([buf[k]['raw_mod'] for k in idx]), device=device, dtype=torch.float32))
                r_vec = [
                    buf[k]['base_reward'] + style_weight * buf[k]['style_reward']
                    - lam_f * buf[k]['force_cost'] - lam_r * buf[k]['rough_cost']
                    for k in idx
                ]
                r = torch.as_tensor(r_vec, device=device, dtype=torch.float32)
                g = torch.as_tensor([buf[k]['discount'] for k in idx], device=device, dtype=torch.float32)
                t = torch.as_tensor([buf[k]['term'] for k in idx], device=device, dtype=torch.float32)

                s_n = torch.clamp((s - mean_t) / std_t, -10.0, 10.0)
                sn_n = torch.clamp((sn - mean_t) / std_t, -10.0, 10.0)

                with torch.no_grad():
                    sk_next = base_actor.act_deterministic(sn_n)
                    _, a_next, logp_next = mod_actor.sample(sn_n, sk_next)
                    tq1, tq2 = target_critic(sn_n, sk_next, a_next)
                    alpha = log_alpha.exp().clamp(1e-3, 1.0)
                    y = r + (1.0 - t) * g * (torch.minimum(tq1, tq2) - alpha * logp_next)

                q1, q2 = critic(s_n, sk, am)
                c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                crit_opt.zero_grad()
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
                crit_opt.step()

                _, a_pi, logp_pi = mod_actor.sample(s_n, sk)
                q1_pi, q2_pi = critic(s_n, sk, a_pi)
                alpha_det = log_alpha.exp().clamp(1e-3, 1.0).detach()
                a_loss = (alpha_det * logp_pi - torch.minimum(q1_pi, q2_pi)).mean()
                mod_opt.zero_grad()
                a_loss.backward()
                torch.nn.utils.clip_grad_norm_(mod_actor.parameters(), 5.0)
                mod_opt.step()

                al_loss = -(log_alpha * (logp_pi.detach() + target_entropy)).mean()
                alpha_opt.zero_grad()
                al_loss.backward()
                alpha_opt.step()

                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.data.mul_(0.98).add_(0.02 * p.data)
                total_updates += 1

        if macro_env.simulation_interactions >= next_log or macro_env.simulation_interactions >= int(total_sim_steps):
            rec = completed[-24:]
            sr = float(np.mean([e['success'] for e in rec])) if rec else 0.0
            fr = float(np.mean([e['failure'] for e in rec])) if rec else 0.0
            fmax = float(np.max([e['peak_force_n'] for e in rec])) if rec else 0.0
            recent_buf = buf[-min(len(buf), 64):]
            mean_mod = raw_to_mod_params(np.stack([b['raw_mod'] for b in recent_buf])).mean(axis=0).tolist() if recent_buf else [1.0, 1.0, 1.0]
            mean_du = float(np.mean([b['opt_du_rms'] for b in recent_buf])) if recent_buf else 0.0
            row = dict(
                sim_interactions=int(macro_env.simulation_interactions),
                episodes_finished=len(completed),
                recent_success_rate=sr,
                recent_failure_rate=fr,
                recent_max_force_n=fmax,
                mean_mod=[round(x, 3) for x in mean_mod],
                mean_du_rms=round(mean_du, 4),
                lam_f=round(lam_f, 3),
                lam_r=round(lam_r, 3),
            )
            history.append(row)
            print(f'[expert-safety-ft] {json.dumps(row)}', flush=True)
            next_log += 24000

    return mod_actor, dict(
        sim_interactions=int(macro_env.simulation_interactions),
        rl_decisions=int(macro_env.rl_decisions),
        gradient_updates=int(total_updates),
        final_lam_f=lam_f,
        final_lam_r=lam_r,
        completed_episodes=completed,
        history=history,
    )


def save_finetuned_checkpoint(ckpt_dir, base_ckpt, mod_actor, expert_profile_path, config, source_files):
    ckpt_dir = Path(ckpt_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    src_dir = ckpt_dir / 'sources'
    src_dir.mkdir()
    source_hashes = {}
    for p in source_files:
        data = p.read_bytes()
        source_hashes[p.name] = hashlib.sha256(data).hexdigest()
        (src_dir / p.name).write_bytes(data)

    payload = {
        'base_checkpoint_dir': str(Path(base_ckpt['manifest']['policy_file']).parent.resolve()),
        'base_policy_sha256': base_ckpt['manifest']['policy_sha256'],
        'actor_state_dict': {k: v.detach().cpu().clone() for k, v in base_ckpt['actor'].state_dict().items()},
        'mod_actor_state_dict': {k: v.detach().cpu().clone() for k, v in mod_actor.state_dict().items()},
        'obs_mean': np.asarray(base_ckpt['obs_mean'], dtype=np.float32),
        'obs_std': np.asarray(base_ckpt['obs_std'], dtype=np.float32),
        'obs_dim': SKILL_OBS_DIM,
        'num_skills': NUM_SKILLS,
        'skill_names': list(SKILL_NAMES),
        'hidden_dim': 128,
        'mod_hidden_dim': 64,
        'architecture': 'DiscreteSkillActor_21D_RealVisualTCC_Plus_ExpertSafetyModulator',
        'skill_params': {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_ckpt['skill_params'].items()},
        'reward_mode': base_ckpt['reward_mode'],
        'gamma_step': float(base_ckpt['gamma_step']),
        'scoring_mode': base_ckpt.get('scoring_mode', 'softmax'),
        'monotonic_phi': bool(base_ckpt.get('monotonic_phi', True)),
        'real_visual_tcc_bundle': str(base_ckpt['real_visual_tcc_bundle']),
        'real_visual_tcc_bundle_sha256': base_ckpt['manifest']['real_visual_tcc_bundle_sha256'],
        'expert_profile_path': str(Path(expert_profile_path).resolve()),
        'expert_profile_sha256': sha(Path(expert_profile_path).resolve()),
    }
    policy_path = ckpt_dir / 'policy.pt'
    torch.save(payload, policy_path)
    cfg_path = ckpt_dir / 'config.json'
    cfg_path.write_text(json.dumps(config, indent=2, allow_nan=False) + '\n')
    manifest = {
        'checkpoint_name': ckpt_dir.name,
        'policy_file': str(policy_path),
        'policy_sha256': sha(policy_path),
        'config_file': str(cfg_path),
        'config_sha256': sha(cfg_path),
        'base_policy_sha256': base_ckpt['manifest']['policy_sha256'],
        'real_visual_tcc_bundle': str(base_ckpt['real_visual_tcc_bundle']),
        'real_visual_tcc_bundle_sha256': base_ckpt['manifest']['real_visual_tcc_bundle_sha256'],
        'expert_profile_path': str(Path(expert_profile_path).resolve()),
        'expert_profile_sha256': sha(Path(expert_profile_path).resolve()),
        'source_hashes': source_hashes,
        'bc_policy_in_loop': False,
        'teacher_at_inference': False,
    }
    (ckpt_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest


def load_finetuned_checkpoint(ckpt_dir, device='cuda:0'):
    ckpt_dir = Path(ckpt_dir).resolve()
    manifest = json.loads((ckpt_dir / 'manifest.json').read_text())
    policy_path = ckpt_dir / 'policy.pt'
    cfg_path = ckpt_dir / 'config.json'
    if sha(policy_path) != manifest['policy_sha256']:
        raise ValueError('finetuned policy.pt SHA256 mismatch')
    if sha(cfg_path) != manifest['config_sha256']:
        raise ValueError('finetuned config.json SHA256 mismatch')
    if sha(Path(manifest['real_visual_tcc_bundle'])) != manifest['real_visual_tcc_bundle_sha256']:
        raise ValueError('real_visual_tcc_bundle SHA256 mismatch')
    if sha(Path(manifest['expert_profile_path'])) != manifest['expert_profile_sha256']:
        raise ValueError('expert_profile SHA256 mismatch')
    for name, digest in manifest['source_hashes'].items():
        if sha(ckpt_dir / 'sources' / name) != digest:
            raise ValueError(f'archived source {name} SHA256 mismatch')
    ckpt = torch.load(policy_path, map_location='cpu', weights_only=False)
    actor = DiscreteSkillActor(int(ckpt['obs_dim']), int(ckpt['num_skills']), hidden=int(ckpt['hidden_dim'])).to(device)
    actor.load_state_dict(ckpt['actor_state_dict'], strict=True)
    actor.eval()
    mod_actor = SafetyStyleModulator(int(ckpt['obs_dim']), int(ckpt['num_skills']), hidden=int(ckpt['mod_hidden_dim'])).to(device)
    mod_actor.load_state_dict(ckpt['mod_actor_state_dict'], strict=True)
    mod_actor.eval()
    return dict(
        actor=actor,
        mod_actor=mod_actor,
        obs_mean=ckpt['obs_mean'],
        obs_std=ckpt['obs_std'],
        skill_params=ckpt['skill_params'],
        reward_mode=ckpt['reward_mode'],
        gamma_step=float(ckpt['gamma_step']),
        scoring_mode=ckpt.get('scoring_mode', 'softmax'),
        monotonic_phi=bool(ckpt.get('monotonic_phi', True)),
        real_visual_tcc_bundle=Path(manifest['real_visual_tcc_bundle']),
        expert_profile_path=Path(manifest['expert_profile_path']),
        cfg=json.loads(cfg_path.read_text()),
        manifest=manifest,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-checkpoint', type=Path)
    p.add_argument('--evaluate-finetuned-checkpoint', type=Path)
    p.add_argument('--evaluate-base-only', action='store_true', help='Evaluate base XIRL checkpoint with neutral modulation + 100 Hz safety trace metrics')
    p.add_argument('--expert-profile', type=Path, default=Path('logs/grasp_v2/irl_expert_style_profile_20261218_01.json'))
    p.add_argument('--baseline-dataset', type=Path, required=True)
    p.add_argument('--baseline-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--interactions', type=int, default=120000)
    p.add_argument('--train-max-steps', type=int, default=7500)
    p.add_argument('--train-seed', type=int, default=98831)
    p.add_argument('--style-weight', type=float, default=1.5)
    p.add_argument('--force-safe-n', type=float, default=0.38)
    p.add_argument('--save-checkpoint-dir', type=Path)
    p.add_argument('--fresh-evaluation', action='store_true')
    p.add_argument('--load-mod-stdin', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--capture-front-video', action='store_true')
    p.add_argument('--allow-heldout-pairs', action='store_true')
    p.add_argument('--record-traces', action='store_true')
    p.add_argument('--episode-indices', type=int, nargs='+', default=None, help='Optional subset of baseline episodes to evaluate (e.g. single L4->R3 episode for split-screen video)')
    a = p.parse_args()

    stdin_mod = torch.load(io.BytesIO(sys.stdin.buffer.read()), map_location='cpu', weights_only=False) if a.load_mod_stdin else None
    ft_bundle = load_finetuned_checkpoint(a.evaluate_finetuned_checkpoint, device='cuda:0') if a.evaluate_finetuned_checkpoint else None
    base_bundle = None if ft_bundle is not None else load_real_visual_checkpoint(a.base_checkpoint, device='cuda:0')

    expert_profile_path = ft_bundle['expert_profile_path'] if ft_bundle is not None else a.expert_profile.resolve()
    expert_profile = json.loads(expert_profile_path.read_text())

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    source_files = [
        Path(__file__).resolve(),
        Path(__file__).with_name('irl_expert_safety_metrics.py').resolve(),
        Path(__file__).with_name('irl_real_visual_tcc_experiment.py').resolve(),
        Path(__file__).with_name('irl_real_visual_tcc.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_library.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_rl.py').resolve(),
        Path(__file__).with_name('irl_assisted_action_wrapper.py').resolve(),
        Path(__file__).with_name('irl_reset_verification.py').resolve(),
    ]
    snap = a.output / 'sources'
    snap.mkdir()
    source_hashes = {}
    for sp in source_files:
        data = sp.read_bytes()
        source_hashes[sp.name] = hashlib.sha256(data).hexdigest()
        (snap / sp.name).write_bytes(data)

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
                        dict(reason='expert-safety finetune probe complete; BC skipped'),
                    )
                else:
                    write_original(path, value)

            main_module.write = distinguish_controlled_stop
            raise ProbeFinished('expert-safety probe finished')

        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        initial = np.asarray(original_vec_reset[0])
        initial_error = float(np.max(np.abs(initial - baseline_initial)))
        if initial_error > 1e-4:
            raise ValueError(f'baseline initial observations differ: {initial_error}')

        active_bundle = ft_bundle if ft_bundle is not None else base_bundle
        visual_tcc = RealVisualTCCEnsemble(
            active_bundle['real_visual_tcc_bundle'],
            device='cuda:0',
            scoring_mode=active_bundle.get('scoring_mode', 'softmax'),
        )
        cam = PerEnvCameraGrabber(vec.env, width=640, height=360, settle_renders=2, crop_box=visual_tcc.isaac_crop)
        try:
            guarded = AssistedActionVecEnv(
                vec,
                SupportedReleaseGuard(n, vec.device),
                SecureReleaseInterlock(n, vec.device, vec.profile),
                GripperLoadGuard(n, vec.device),
            )
            actor = active_bundle['actor']
            obs_mean = active_bundle['obs_mean']
            obs_std = active_bundle['obs_std']
            params_use = active_bundle['skill_params']
            monotonic_phi = bool(active_bundle.get('monotonic_phi', True))

            train_inter = 0
            train_wall = 0.0
            if ft_bundle is not None:
                mod_actor = ft_bundle['mod_actor']
                train_inter = int(ft_bundle['cfg'].get('finetune_interactions', 0))
            elif stdin_mod is not None:
                mod_actor = SafetyStyleModulator(SKILL_OBS_DIM, NUM_SKILLS, hidden=64).to('cuda:0')
                mod_actor.load_state_dict(stdin_mod['mod_actor_state_dict'], strict=True)
                mod_actor.eval()
                train_inter = int(stdin_mod.get('finetune_interactions', 0))
            elif a.evaluate_base_only:
                mod_actor = SafetyStyleModulator(SKILL_OBS_DIM, NUM_SKILLS, hidden=64).to('cuda:0')
                mod_actor.eval()
            else:
                orig_ep_steps = int(vec.episode_steps)
                if a.train_max_steps > 0:
                    vec.episode_steps = int(a.train_max_steps)
                vec.reset_rng.manual_seed(a.train_seed)
                vec.pair_cursor = 0
                exec_tr = ModulatedSkillExecutor(params_use, vec.num_envs)
                tr_env = SafetyTraceVisualOptionEnv(
                    guarded, exec_tr, visual_tcc, cam, expert_profile,
                    reward_mode=active_bundle['reward_mode'],
                    gamma_step=active_bundle['gamma_step'],
                    eval_mode=False,
                    monotonic_phi=monotonic_phi,
                    force_safe_n=a.force_safe_n,
                    record_traces=False,
                )
                t0 = time.monotonic()
                mod_actor, ft_info = train_lagrangian_modulator(
                    tr_env, actor, obs_mean, obs_std,
                    total_sim_steps=a.interactions,
                    seed=a.train_seed,
                    style_weight=a.style_weight,
                    device='cuda:0',
                )
                train_wall = time.monotonic() - t0
                vec.episode_steps = orig_ep_steps
                train_inter = int(ft_info['sim_interactions'])
                train_report = dict(
                    complete=True,
                    method='Stage-3 Expert-Style & Safety Lagrangian Fine-Tuning over Real-dVRK Visual XIRL/TCC',
                    bc_policy_in_loop=False,
                    teacher_at_inference=False,
                    base_checkpoint=str(a.base_checkpoint.resolve()),
                    base_policy_sha256=base_bundle['manifest']['policy_sha256'],
                    expert_profile=str(expert_profile_path),
                    expert_profile_sha256=sha(expert_profile_path),
                    train_seed=a.train_seed,
                    style_weight=a.style_weight,
                    force_safe_n=a.force_safe_n,
                    finetune_interactions=train_inter,
                    training_wall_s=train_wall,
                    ft_info={k: v for k, v in ft_info.items() if k != 'completed_episodes'},
                    completed_episodes=len(ft_info['completed_episodes']),
                    cases=ft_info['completed_episodes'],
                )
                (a.output / 'training.json').write_text(json.dumps(train_report, indent=2) + '\n')

                if a.save_checkpoint_dir:
                    manifest = save_finetuned_checkpoint(
                        a.save_checkpoint_dir, base_bundle, mod_actor, expert_profile_path, train_report, source_files,
                    )
                    (a.output / 'saved_checkpoint_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

                if a.fresh_evaluation:
                    buf = io.BytesIO()
                    torch.save(dict(
                        mod_actor_state_dict={k: v.detach().cpu().clone() for k, v in mod_actor.state_dict().items()},
                        finetune_interactions=train_inter,
                    ), buf)
                    payload = buf.getvalue()
                    child_out = a.output / 'fresh_evaluation'
                    cmd = [
                        sys.executable, '-u', str(Path(__file__).resolve()),
                        '--base-checkpoint', str(a.base_checkpoint.resolve()),
                        '--expert-profile', str(expert_profile_path),
                        '--baseline-dataset', str(a.baseline_dataset.resolve()),
                        '--baseline-report', str(a.baseline_report.resolve()),
                        '--output', str(child_out),
                        '--interactions', '0',
                        '--force-safe-n', str(a.force_safe_n),
                        '--load-mod-stdin',
                    ]
                    if a.record_traces:
                        cmd.append('--record-traces')
                    if a.allow_heldout_pairs:
                        cmd.append('--allow-heldout-pairs')
                    cam.close()
                    print('[Expert-Safety-FT] starting fresh Isaac evaluation (pipe)', flush=True)
                    child = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                    child.communicate(input=payload)
                    del payload
                    rep_p = child_out / 'rl_probe.json'
                    if child.returncode != 0 or not rep_p.is_file():
                        raise RuntimeError(f'fresh eval failed exit={child.returncode}')
                    (a.output / 'fresh_evaluation_link.json').write_text(json.dumps(dict(
                        report=str(rep_p.resolve()), report_sha256=sha(rep_p),
                    ), indent=2) + '\n')
                    stop_before_archived_evaluation()

            # Evaluation pass
            exec_ev = ModulatedSkillExecutor(params_use, vec.num_envs)
            ev_env = SafetyTraceVisualOptionEnv(
                guarded, exec_ev, visual_tcc, cam, expert_profile,
                reward_mode=active_bundle['reward_mode'],
                gamma_step=active_bundle['gamma_step'],
                eval_mode=True,
                monotonic_phi=monotonic_phi,
                force_safe_n=a.force_safe_n,
                record_traces=True,  # Always compute 100 Hz surgical safety metrics!
            )
            obs_110, reset_error, actual_resets, reset_attempts = verified_reset(
                guarded, vec, baseline_initial, baseline_cases=baseline['cases'], seed=eval_seed, retries=2,
            )
            ev_env.sync_from_obs(obs_110)

            actor.eval()
            mod_actor.eval()
            mean_t = torch.as_tensor(obs_mean, device='cuda:0', dtype=torch.float32)
            std_t = torch.as_tensor(obs_std, device='cuda:0', dtype=torch.float32)
            active = np.ones(n, dtype=bool)
            ev_env.active_mask = active
            rows = [None] * n
            skill_counts = np.zeros(NUM_SKILLS, dtype=np.int64)
            mod_samples = []
            ev_start = time.monotonic()

            def det_select(obs_batch):
                with torch.no_grad():
                    on = torch.clamp((torch.as_tensor(obs_batch, device='cuda:0', dtype=torch.float32) - mean_t) / std_t, -10.0, 10.0)
                    sk = actor.act_deterministic(on)
                    raw = torch.zeros((len(obs_batch), MOD_DIM), device='cuda:0') if a.evaluate_base_only else mod_actor.act_deterministic(on, sk)
                    mod_samples.append(raw_to_mod_params(raw.cpu().numpy()))
                    return sk.cpu().numpy(), raw.cpu().numpy()

            while active.any():
                trs = ev_env.step_until_option_done_modulated(det_select, active_mask=active)
                for tr in trs:
                    i = tr['env_id']
                    skill_counts[tr['skill']] += 1
                    if tr['done'] and active[i]:
                        sm = compute_isaac_trace_safety_metrics(ev_env.finished_traces[i], dt=0.01, force_safe_n=a.force_safe_n)
                        rows[i] = dict(
                            tr['info']['metrics'],
                            reset=actual_resets[i],
                            guard_interventions=tr['info']['guard_interventions'],
                            surgical_safety=sm,
                        )
                        active[i] = False
                        ev_env.active_mask = active
                        print(
                            f'[Expert-Safety EVAL] id={i} pair={rows[i]["reset"]["source"]}->{rows[i]["reset"]["target"]} '
                            f'succ={rows[i]["success"]} fail={rows[i]["failure"]} len={rows[i]["length"]} '
                            f'Fmax={sm["force_peak_n"]:.3f}N path={sm["path_total_m"]:.3f}m '
                            f'cmdRms={sm["cmd_roughness_rms"]:.3f} jerk={sm["jerk_rms_m_s3"]:.2f}',
                            flush=True,
                        )

            if a.record_traces:
                tdir = a.output / 'traces'
                tdir.mkdir()
                for i in range(n):
                    if ev_env.finished_traces[i] is not None:
                        np.savez_compressed(tdir / f'ep_{i:02d}.npz', **ev_env.finished_traces[i])

            all_mods = np.concatenate(mod_samples, axis=0) if mod_samples else np.ones((1, MOD_DIM))
            succ_sm = [r['surgical_safety'] for r in rows if r['success']]
            all_sm = [r['surgical_safety'] for r in rows]
            safety_summary = dict(
                all_mean_path_m=float(np.mean([s['path_total_m'] for s in all_sm])),
                all_mean_cmd_roughness=float(np.mean([s['cmd_roughness_rms'] for s in all_sm])),
                all_mean_jerk_rms=float(np.mean([s['jerk_rms_m_s3'] for s in all_sm])),
                all_mean_sparc=float(np.mean([s['sparc_mean'] for s in all_sm])),
                all_mean_ldlj=float(np.mean([s['ldlj_mean'] for s in all_sm])),
                all_mean_near_speed=float(np.mean([s['near_peg_speed_m_s'] for s in all_sm])),
                all_max_force_n=float(np.max([s['force_peak_n'] for s in all_sm])),
                all_mean_force_excess_ns=float(np.mean([s['force_excess_impulse_ns'] for s in all_sm])),
                succ_mean_path_m=float(np.mean([s['path_total_m'] for s in succ_sm])) if succ_sm else None,
                succ_mean_cmd_roughness=float(np.mean([s['cmd_roughness_rms'] for s in succ_sm])) if succ_sm else None,
                succ_mean_jerk_rms=float(np.mean([s['jerk_rms_m_s3'] for s in succ_sm])) if succ_sm else None,
                succ_mean_sparc=float(np.mean([s['sparc_mean'] for s in succ_sm])) if succ_sm else None,
                succ_mean_ldlj=float(np.mean([s['ldlj_mean'] for s in succ_sm])) if succ_sm else None,
                succ_mean_near_speed=float(np.mean([s['near_peg_speed_m_s'] for s in succ_sm])) if succ_sm else None,
                succ_max_force_n=float(np.max([s['force_peak_n'] for s in succ_sm])) if succ_sm else None,
                mean_modulation=dict(
                    speed_scale=float(all_mods[:, 0].mean()),
                    smooth_alpha=float(all_mods[:, 1].mean()),
                    force_scale=float(all_mods[:, 2].mean()),
                ),
            )
            report = dict(
                complete=True,
                method=('Base Real-dVRK Visual XIRL/TCC (neutral modulation audit)' if a.evaluate_base_only
                        else 'Stage-3 Expert-Style & Safety Fine-Tuned Real-dVRK Visual XIRL/TCC'),
                bc_policy_in_loop=False,
                teacher_at_inference=False,
                evaluate_base_only=bool(a.evaluate_base_only),
                archived_checkpoint=str(a.evaluate_finetuned_checkpoint.resolve()) if a.evaluate_finetuned_checkpoint else None,
                base_checkpoint=str(a.base_checkpoint.resolve()) if a.base_checkpoint else None,
                expert_profile=str(expert_profile_path),
                expert_profile_sha256=sha(expert_profile_path),
                real_visual_tcc_bundle=str(visual_tcc.bundle_path),
                real_visual_tcc_bundle_sha256=visual_tcc.bundle_sha256,
                heldout_pair=bool(a.allow_heldout_pairs),
                eval_seed=eval_seed,
                train_seed=a.train_seed,
                finetune_interactions=train_inter,
                training_interactions=int(active_bundle['cfg'].get('training_interactions', 360024)) + train_inter,
                baseline_dataset_sha256=sha(a.baseline_dataset),
                baseline_report_sha256=sha(a.baseline_report),
                baseline_policy_sha256=baseline_policy_sha,
                scene_manifest_sha256=baseline_scene_sha,
                reset_records_verified=True,
                reward_budget_per_goal=3,
                baseline_initial_max_abs_error=initial_error,
                evaluation_initial_max_abs_error=reset_error,
                evaluation_rl_decisions=int(ev_env.rl_decisions),
                evaluation_visual_queries=int(ev_env.visual_queries),
                evaluation_wall_s=time.monotonic() - ev_start,
                skill_usage_counts={SKILL_NAMES[i]: int(skill_counts[i]) for i in range(NUM_SKILLS)},
                surgical_safety_summary=safety_summary,
                baseline_success=baseline['success'],
                episodes=n,
                success=sum(r['success'] for r in rows),
                failures=sum(r['failure'] for r in rows),
                timeouts=sum(r['timeout'] for r in rows),
                cases=rows,
                source_hashes=source_hashes,
            )
            (a.output / 'rl_probe.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(dict(
                success=report['success'], failures=report['failures'], timeouts=report['timeouts'],
                surgical_safety_summary=safety_summary,
            ), indent=2), flush=True)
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
    if not any((a.output / nm).is_file() for nm in ('rl_probe.json', 'fresh_evaluation_link.json')):
        err = a.output / 'runtime' / 'error.json'
        raise RuntimeError(f'expert safety finetune failed: {err.read_text() if err.is_file() else "no error report"}')


if __name__ == '__main__':
    main()
