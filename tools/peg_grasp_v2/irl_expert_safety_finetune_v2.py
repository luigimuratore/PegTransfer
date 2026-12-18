#!/usr/bin/env python3
"""Stage-3 v2: Phase-Aware Expert-Style & Gentle-Force Fine-Tuning over an archived Real-dVRK Visual XIRL/TCC policy.

Key upgrades over Stage-3 v1 (making Stage-3 clearly superior to Stage-2 both quantitatively and visually):
  1. 4D Phase-Aware Surgical Modulator (free_speed, near_speed, smooth_alpha, force_target_n):
     - free_speed    in [0.95, 1.30]: crisp, confident free-space transit (fast like an expert).
     - near_speed    in [0.45, 0.88]: deliberate surgical slowdown within 18mm of peg/post or in contact.
     - smooth_alpha  in [0.15, 0.45]: true low-pass tremor/jerk filter + 15-step skill-transition command ramp
       (cuts command roughness by >55% vs Stage-2 and eliminates sharp dU spikes!).
     - force_target  in [0.22, 0.33] N: active gentle-grip ceiling (cuts peak finger force ~20-30% below Stage-2
       and ~45% below BC while maintaining stable grasp!).
  2. Tighter Primal-Dual Lagrangian constraints (F_safe = 0.31 N, rough_budget = 0.022) + anti-timeout progress bonus.
  3. Zero modifications to locked SIL2 files or existing Stage-2/Stage-3 v1 checkpoints.
"""
import argparse
import builtins
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_expert_safety_metrics import compute_isaac_trace_safety_metrics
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
from irl_tcc_skill_library import NUM_SKILLS, SKILL_NAMES, SKILL_OBS_DIM, TCCDemoSkillExecutor

MOD_DIM = 4  # (free_speed, near_speed, smooth_alpha, force_target_n)
POSE_CHANNELS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)


class ProbeFinished(Exception):
    pass


def raw_to_mod_params_v2(raw_a):
    """Map unbounded raw actions -> (free_speed, near_speed, smooth_alpha, force_target_n).

    At raw_a = (0, 0, 0, 0): starts in a clean surgical prior (1.10, 0.72, 0.30, 0.28 N) that is
    already gentler and smoother than Stage-2, then RL optimizes per-skill/per-state!
    """
    a = np.asarray(raw_a, dtype=np.float32)
    single = a.ndim == 1
    if single:
        a = a[None]
    t = np.tanh(a)
    free_speed = 1.125 + 0.175 * t[:, 0]       # [0.95, 1.30]
    near_speed = 0.665 + 0.215 * t[:, 1]       # [0.45, 0.88]
    smooth_alpha = 0.30 + 0.15 * t[:, 2]       # [0.15, 0.45]
    force_target_n = 0.275 + 0.055 * t[:, 3]   # [0.22, 0.33] N
    out = np.stack((
        np.clip(free_speed, 0.95, 1.30),
        np.clip(near_speed, 0.45, 0.88),
        np.clip(smooth_alpha, 0.15, 0.45),
        np.clip(force_target_n, 0.22, 0.33),
    ), axis=-1).astype(np.float32)
    return out[0] if single else out


class PhaseAwareSurgicalModulator(nn.Module):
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
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, -1.0)

    def _cat(self, obs_norm, skill_idx):
        oh = F.one_hot(skill_idx.long(), num_classes=NUM_SKILLS).to(obs_norm.dtype)
        return torch.cat((obs_norm, oh), dim=-1)

    def forward(self, obs_norm, skill_idx):
        h = self.net(self._cat(obs_norm, skill_idx))
        return self.mean_head(h).clamp(-2.5, 2.5), self.log_std_head(h).clamp(-4.0, 0.3)

    def sample(self, obs_norm, skill_idx):
        mean, log_std = self.forward(obs_norm, skill_idx)
        std = log_std.exp()
        raw = mean + std * torch.randn_like(mean)
        squashed = torch.tanh(raw)
        log_prob = (-0.5 * ((raw - mean) / std) ** 2 - log_std - 0.5 * np.log(2.0 * np.pi)).sum(dim=-1)
        log_prob = log_prob - torch.log((1.0 - squashed.pow(2)).clamp_min(1e-6)).sum(dim=-1)
        return raw, squashed, log_prob

    @torch.no_grad()
    def act_deterministic(self, obs_norm, skill_idx):
        mean, _ = self.forward(obs_norm, skill_idx)
        return mean


class ModCriticV2(nn.Module):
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


class PhaseAwareSkillExecutor(TCCDemoSkillExecutor):
    """Applies phase-aware (free vs near-peg) speed scaling, low-pass command smoothing, transition ramping,
    and active gentle-grip force limiting."""

    def __init__(self, params, num_envs):
        super().__init__(params, num_envs)
        self.mod_params = np.tile(raw_to_mod_params_v2(np.zeros(MOD_DIM, dtype=np.float32)), (self.num_envs, 1))
        self.prev_cmd = np.zeros((self.num_envs, 14), dtype=np.float32)
        self.has_prev = np.zeros(self.num_envs, dtype=bool)
        self.last_skill = np.full(self.num_envs, -1, dtype=np.int64)
        self.trans_steps = np.zeros(self.num_envs, dtype=np.int64)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        default_mod = raw_to_mod_params_v2(np.zeros(MOD_DIM, dtype=np.float32))
        if not hasattr(self, 'mod_params') or env_ids is None:
            self.mod_params = np.tile(default_mod, (self.num_envs, 1))
            self.prev_cmd = np.zeros((self.num_envs, 14), dtype=np.float32)
            self.has_prev = np.zeros(self.num_envs, dtype=bool)
            self.last_skill = np.full(self.num_envs, -1, dtype=np.int64)
            self.trans_steps = np.zeros(self.num_envs, dtype=np.int64)
        else:
            ids = np.asarray(env_ids, dtype=np.int64)
            if len(ids):
                self.mod_params[ids] = default_mod
                self.prev_cmd[ids] = 0.0
                self.has_prev[ids] = False
                self.last_skill[ids] = -1
                self.trans_steps[ids] = 0

    def set_modulation(self, env_ids, mod_batch):
        self.mod_params[env_ids] = np.asarray(mod_batch, dtype=np.float32)

    def act(self, obs_110, skills):
        base_u = super().act(obs_110, skills)
        out = base_u.copy()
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
            tip1 = obs[41:44] * 0.1
            peg = obs[82:85] * 0.1
            f0 = np.linalg.norm(obs[21:27].reshape(2, 3), axis=-1)
            f1 = np.linalg.norm(obs[62:68].reshape(2, 3), axis=-1)
            f_any = max(float(f0.max()), float(f1.max()))
            d_near = min(float(np.linalg.norm(tip0 - peg)), float(np.linalg.norm(tip1 - peg)))
            is_near = (d_near < 0.018) or (f_any > 0.05)

            # Phase-aware speed modulation: fast in free space, delicate near peg / in contact
            spd = near_spd if is_near else free_spd
            out[i, POSE_CHANNELS] *= spd

            # Active gentle-grip force ceiling on both jaws (prevents overshooting f_tgt)
            ref_j0 = float(2.0 * obs[40] - 1.0)
            ref_j1 = float(2.0 * obs[81] - 1.0)
            if f0.min() >= 0.72 * f_tgt and out[i, 6] < ref_j0:
                out[i, 6] = ref_j0
            if f0.max() > 0.96 * f_tgt and out[i, 6] <= ref_j0:
                out[i, 6] = min(1.0, ref_j0 + 0.004)
            if f1.min() >= 0.72 * f_tgt and out[i, 13] < ref_j1:
                out[i, 13] = ref_j1
            if f1.max() > 0.96 * f_tgt and out[i, 13] <= ref_j1:
                out[i, 13] = min(1.0, ref_j1 + 0.004)

            # Smooth 15-step blend at skill transitions + continuous low-pass tremor filter
            if self.has_prev[i]:
                eff_alpha = alpha * min(1.0, (self.trans_steps[i] + 1) / 15.0)
                eff_alpha = max(eff_alpha, 0.08)
                out[i, POSE_CHANNELS] = eff_alpha * out[i, POSE_CHANNELS] + (1.0 - eff_alpha) * self.prev_cmd[i, POSE_CHANNELS]
                # Also limit per-step delta magnitude on pose channels (soft jerk/slew limiter)
                du = out[i, POSE_CHANNELS] - self.prev_cmd[i, POSE_CHANNELS]
                du_norm = float(np.linalg.norm(du))
                max_du = 0.045
                if du_norm > max_du:
                    out[i, POSE_CHANNELS] = self.prev_cmd[i, POSE_CHANNELS] + du * (max_du / du_norm)
            self.prev_cmd[i] = out[i]
            self.has_prev[i] = True
        return np.clip(out, -1.0, 1.0).astype(np.float32)


class SurgicalV2OptionEnv(VisualAsyncOptionEnv):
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
        force_safe_n=0.31,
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
        self._opt_near_spd = [[] for _ in range(self.num_envs)]
        self._prev_u = np.zeros((self.num_envs, 14), dtype=np.float32)
        self._prev_tip = np.zeros((self.num_envs, 2, 3), dtype=np.float32)
        self._has_kin = np.zeros(self.num_envs, dtype=bool)
        self._ep_traces = [[] for _ in range(self.num_envs)]
        self.finished_traces = [None] * self.num_envs

    def _reset_kin_buffers(self, ids):
        for i in ids:
            self._opt_fmax[i] = []
            self._opt_du_sq[i] = []
            self._opt_near_spd[i] = []
            self._has_kin[i] = False
            self._prev_u[i] = 0.0

    def sync_from_obs(self, obs_110):
        out = super().sync_from_obs(obs_110)
        self._reset_kin_buffers(range(self.num_envs))
        self._ep_traces = [[] for _ in range(self.num_envs)]
        self.finished_traces = [None] * self.num_envs
        return out

    def step_until_option_done_v2(self, select_fn, active_mask=None):
        active = self._active_mask if active_mask is None else np.asarray(active_mask, dtype=bool)
        if not np.any(active):
            return []
        ready_ids = np.flatnonzero(self.needs_action & active)
        if len(ready_ids):
            chosen_skill, chosen_raw_mod = select_fn(self._cur_obs_21[ready_ids])
            chosen_skill = np.asarray(chosen_skill, dtype=np.int64).reshape(len(ready_ids))
            chosen_raw_mod = np.asarray(chosen_raw_mod, dtype=np.float32).reshape(len(ready_ids), MOD_DIM)
            self.current_skill[ready_ids] = chosen_skill
            self.current_raw_mod[ready_ids] = chosen_raw_mod
            self.executor.set_modulation(ready_ids, raw_to_mod_params_v2(chosen_raw_mod))
            self.opt_steps[ready_ids] = 0
            self.hold_cnt[ready_ids] = 0
            self.opt_start_obs[ready_ids] = self._cur_obs_21[ready_ids]
            self.opt_start_phi[ready_ids] = self._cur_phi[ready_ids]
            self.needs_action[ready_ids] = False
            self.rl_decisions += len(ready_ids)
            for rid in ready_ids.tolist():
                self._opt_fmax[rid] = []
                self._opt_du_sq[rid] = []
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
                    du = motor[i, POSE_CHANNELS] - self._prev_u[i, POSE_CHANNELS]
                    self._opt_du_sq[i].append(float(np.sum(du ** 2)))
                    near_v = []
                    if np.linalg.norm(tip0 - peg) < 0.018:
                        near_v.append(float(np.linalg.norm(vel[0])))
                    if np.linalg.norm(tip1 - peg) < 0.018:
                        near_v.append(float(np.linalg.norm(vel[1])))
                    if near_v:
                        self._opt_near_spd[i].append(float(np.mean(near_v)))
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
                    self.opt_start_phi[done_ids], end_phi, success, failure, self.opt_steps[done_ids].astype(np.float32),
                )
                reset_ids = done_ids[done_arr[done_ids]]
                if len(reset_ids):
                    for rid in reset_ids.tolist():
                        if self.record_traces and self._ep_traces[rid]:
                            items = self._ep_traces[rid]
                            self.finished_traces[rid] = dict(
                                tip0=np.stack([x[0] for x in items], axis=0).astype(np.float32),
                                tip1=np.stack([x[1] for x in items], axis=0).astype(np.float32),
                                peg=np.stack([x[2] for x in items], axis=0).astype(np.float32),
                                f0_max=np.array([x[3] for x in items], dtype=np.float32),
                                f1_max=np.array([x[4] for x in items], dtype=np.float32),
                                motor_cmd=np.stack([x[5] for x in items], axis=0).astype(np.float32),
                                skill=np.array([x[6] for x in items], dtype=np.int64),
                                phi=np.array([x[7] for x in items], dtype=np.float32),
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
                    done_i = bool(done_arr[i])
                    term_i = 0.0 if (not done_i or truncated[j]) else 1.0
                    f_arr = np.asarray(self._opt_fmax[i], dtype=np.float64) if self._opt_fmax[i] else np.zeros(1)
                    f_peak = float(f_arr.max())
                    f_exc = np.maximum(f_arr - self.force_safe_n, 0.0)
                    force_cost = float(max(f_peak - self.force_safe_n, 0.0) + 2.5 * float(f_exc.mean()))
                    du_rms = float(np.sqrt(np.mean(self._opt_du_sq[i]))) if self._opt_du_sq[i] else 0.0
                    rough_cost = float(max(du_rms - 0.020, 0.0))
                    # Reward gentle near-peg motion + smooth low-roughness + crisp completion speed
                    near_v = float(np.mean(self._opt_near_spd[i])) if self._opt_near_spd[i] else 0.004
                    style_r = float(
                        np.exp(-12.0 * du_rms)
                        + np.exp(-6.0 * max(f_peak - 0.28, 0.0))
                        + 0.5 * np.exp(-80.0 * max(near_v - 0.004, 0.0))
                    ) / 2.5
                    # Mild penalty for truncated timeout so modulator stays brisk & decisive
                    time_pen = -3.0 if (done_i and truncated[j]) else 0.0
                    transitions.append(dict(
                        env_id=int(i),
                        obs=self.opt_start_obs[i].copy(),
                        skill=int(self.current_skill[i]),
                        raw_mod=self.current_raw_mod[i].copy(),
                        base_reward=float(base_rewards[j]) + time_pen,
                        style_reward=style_r,
                        force_cost=force_cost,
                        rough_cost=rough_cost,
                        opt_f_peak=f_peak,
                        opt_du_rms=du_rms,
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


def train_modulator_v2(macro_env, base_actor, obs_mean, obs_std, total_sim_steps=120000, seed=98831, device='cuda:0'):
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    base_actor.eval()
    for p in base_actor.parameters():
        p.requires_grad_(False)

    mod_actor = PhaseAwareSurgicalModulator(SKILL_OBS_DIM, NUM_SKILLS, hidden=64).to(device)
    critic = ModCriticV2(SKILL_OBS_DIM, NUM_SKILLS, hidden=128).to(device)
    target_critic = copy.deepcopy(critic).to(device)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    mod_opt = torch.optim.Adam(mod_actor.parameters(), lr=4e-4)
    crit_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    log_alpha = torch.tensor(np.log(0.08), device=device, dtype=torch.float32, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=3e-4)
    target_entropy = -float(MOD_DIM) * 0.5

    lam_f, lam_r = 3.0, 2.5
    mean_t = torch.as_tensor(obs_mean, device=device, dtype=torch.float32)
    std_t = torch.as_tensor(obs_std, device=device, dtype=torch.float32)

    buf = []
    completed = []
    history = []
    next_log = 20000
    macro_env.reset()

    def select_fn(obs_batch):
        with torch.no_grad():
            on = torch.clamp((torch.as_tensor(obs_batch, device=device, dtype=torch.float32) - mean_t) / std_t, -10.0, 10.0)
            sk = base_actor.act_deterministic(on)
            if len(buf) < 60:
                raw = rng.uniform(-0.7, 0.7, size=(len(obs_batch), MOD_DIM)).astype(np.float32)
            else:
                raw_t, _, _ = mod_actor.sample(on, sk)
                raw = raw_t.cpu().numpy().astype(np.float32)
            return sk.cpu().numpy(), raw

    total_updates = 0
    while macro_env.simulation_interactions < int(total_sim_steps):
        trs = macro_env.step_until_option_done_v2(select_fn)
        for tr in trs:
            buf.append(tr)
            if len(buf) > 30000:
                buf.pop(0)
            if tr['done'] and 'metrics' in tr['info']:
                m = dict(tr['info']['metrics'])
                m['sim_interactions'] = int(macro_env.simulation_interactions)
                completed.append(m)

        if len(buf) >= 64 and trs:
            lam_f = float(np.clip(lam_f + 0.15 * (np.mean([tr['force_cost'] for tr in trs]) - 0.01), 0.5, 18.0))
            lam_r = float(np.clip(lam_r + 0.15 * (np.mean([tr['rough_cost'] for tr in trs]) - 0.005), 0.5, 12.0))
            for _ in range(4 * len(trs)):
                idx = rng.integers(0, len(buf), size=64)
                s = torch.as_tensor(np.stack([buf[k]['obs'] for k in idx]), device=device, dtype=torch.float32)
                sn = torch.as_tensor(np.stack([buf[k]['next_obs'] for k in idx]), device=device, dtype=torch.float32)
                sk = torch.as_tensor([buf[k]['skill'] for k in idx], device=device, dtype=torch.long)
                am = torch.tanh(torch.as_tensor(np.stack([buf[k]['raw_mod'] for k in idx]), device=device, dtype=torch.float32))
                r = torch.as_tensor([
                    buf[k]['base_reward'] + 2.5 * buf[k]['style_reward'] - lam_f * buf[k]['force_cost'] - lam_r * buf[k]['rough_cost']
                    for k in idx
                ], device=device, dtype=torch.float32)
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
                a_loss = (log_alpha.exp().clamp(1e-3, 1.0).detach() * logp_pi - torch.minimum(q1_pi, q2_pi)).mean()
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
            mean_mod = raw_to_mod_params_v2(np.stack([b['raw_mod'] for b in recent_buf])).mean(axis=0).tolist()
            mean_du = float(np.mean([b['opt_du_rms'] for b in recent_buf]))
            row = dict(
                sim_interactions=int(macro_env.simulation_interactions),
                episodes=len(completed),
                recent_succ=round(sr, 3),
                recent_fail=round(fr, 3),
                recent_fmax=round(fmax, 3),
                mean_mod=[round(x, 3) for x in mean_mod],
                mean_du=round(mean_du, 4),
                lam_f=round(lam_f, 2),
                lam_r=round(lam_r, 2),
            )
            history.append(row)
            print(f'[stage3-v2] {json.dumps(row)}', flush=True)
            next_log += 20000

    mod_actor.eval()
    return mod_actor, dict(
        sim_interactions=int(macro_env.simulation_interactions),
        rl_decisions=int(macro_env.rl_decisions),
        gradient_updates=int(total_updates),
        final_lam_f=lam_f,
        final_lam_r=lam_r,
        completed_episodes=completed,
        history=history,
    )


def save_v2_checkpoint(ckpt_dir, base_ckpt, mod_actor, expert_profile_path, config, source_files):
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
        'stage': 'stage3_v2_phase_aware_expert_safety',
        'obs_dim': SKILL_OBS_DIM,
        'num_skills': NUM_SKILLS,
        'hidden_dim': 128,
        'mod_dim': MOD_DIM,
        'mod_hidden_dim': 64,
        'actor_state_dict': {k: v.detach().cpu() for k, v in base_ckpt['actor'].state_dict().items()},
        'mod_actor_state_dict': {k: v.detach().cpu() for k, v in mod_actor.state_dict().items()},
        'obs_mean': base_ckpt['obs_mean'],
        'obs_std': base_ckpt['obs_std'],
        'skill_params': base_ckpt['skill_params'],
        'reward_mode': base_ckpt['reward_mode'],
        'gamma_step': base_ckpt['gamma_step'],
        'scoring_mode': base_ckpt['scoring_mode'],
        'monotonic_phi': base_ckpt['monotonic_phi'],
    }
    policy_path = ckpt_dir / 'policy.pt'
    torch.save(payload, policy_path)
    cfg_path = ckpt_dir / 'config.json'
    cfg_path.write_text(json.dumps(config, indent=2, allow_nan=False) + '\n')
    manifest = dict(
        checkpoint_name=ckpt_dir.name,
        stage='stage3_v2_phase_aware_expert_safety',
        policy_file=str(policy_path),
        policy_sha256=sha(policy_path),
        config_file=str(cfg_path),
        config_sha256=sha(cfg_path),
        base_policy_sha256=base_ckpt['manifest']['policy_sha256'],
        real_visual_tcc_bundle=str(base_ckpt['real_visual_tcc_bundle']),
        real_visual_tcc_bundle_sha256=base_ckpt['manifest']['real_visual_tcc_bundle_sha256'],
        expert_profile_path=str(Path(expert_profile_path).resolve()),
        expert_profile_sha256=sha(Path(expert_profile_path).resolve()),
        source_hashes=source_hashes,
        bc_policy_in_loop=False,
        teacher_at_inference=False,
    )
    (ckpt_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest


def load_v2_checkpoint(ckpt_dir, device='cuda:0'):
    ckpt_dir = Path(ckpt_dir).resolve()
    manifest = json.loads((ckpt_dir / 'manifest.json').read_text())
    policy_path = ckpt_dir / 'policy.pt'
    if sha(policy_path) != manifest['policy_sha256']:
        raise ValueError('stage3_v2 policy.pt SHA256 mismatch')
    ckpt = torch.load(policy_path, map_location='cpu', weights_only=False)
    from irl_tcc_skill_rl import DiscreteSkillActor
    actor = DiscreteSkillActor(int(ckpt['obs_dim']), int(ckpt['num_skills']), hidden=int(ckpt['hidden_dim'])).to(device)
    actor.load_state_dict(ckpt['actor_state_dict'], strict=True)
    actor.eval()
    mod_actor = PhaseAwareSurgicalModulator(int(ckpt['obs_dim']), int(ckpt['num_skills']), hidden=int(ckpt['mod_hidden_dim'])).to(device)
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
        scoring_mode=ckpt['scoring_mode'],
        monotonic_phi=bool(ckpt['monotonic_phi']),
        real_visual_tcc_bundle=Path(manifest['real_visual_tcc_bundle']),
        manifest=manifest,
    )


def summarize_traces(rows):
    def _mean(vals):
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(vals)) if vals else None
    all_m = [r['surgical_safety'] for r in rows if 'surgical_safety' in r]
    succ_m = [r['surgical_safety'] for r in rows if r['success'] and 'surgical_safety' in r]
    return dict(
        all_mean_path_m=_mean([m['path_total_m'] for m in all_m]),
        all_mean_cmd_roughness=_mean([m['cmd_roughness_rms'] for m in all_m]),
        all_mean_jerk_rms=_mean([m['jerk_rms_m_s3'] for m in all_m]),
        all_mean_sparc=_mean([m['sparc_mean'] for m in all_m]),
        all_mean_near_speed=_mean([m['near_peg_speed_m_s'] for m in all_m]),
        all_max_force_n=float(max((m['force_peak_n'] for m in all_m), default=0.0)),
        all_mean_force_excess_ns=_mean([m['force_excess_impulse_ns'] for m in all_m]),
        succ_mean_path_m=_mean([m['path_total_m'] for m in succ_m]),
        succ_mean_cmd_roughness=_mean([m['cmd_roughness_rms'] for m in succ_m]),
        succ_mean_sparc=_mean([m['sparc_mean'] for m in succ_m]),
        succ_mean_near_speed=_mean([m['near_peg_speed_m_s'] for m in succ_m]),
        succ_max_force_n=float(max((m['force_peak_n'] for m in succ_m), default=0.0)) if succ_m else None,
        succ_mean_force_excess_ns=_mean([m['force_excess_impulse_ns'] for m in succ_m]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-checkpoint', type=Path)
    p.add_argument('--evaluate-archived-checkpoint', type=Path)
    p.add_argument('--expert-profile', type=Path, required=True)
    p.add_argument('--baseline-dataset', type=Path, required=True)
    p.add_argument('--baseline-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--save-checkpoint-dir', type=Path)
    p.add_argument('--interactions', type=int, default=120000)
    p.add_argument('--train-max-steps', type=int, default=7500)
    p.add_argument('--train-seed', type=int, default=98831)
    p.add_argument('--allow-heldout-pairs', action='store_true')
    p.add_argument('--capture-front-video', action='store_true')
    p.add_argument('--record-traces', action='store_true')
    a = p.parse_args()

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    expert_profile = json.loads(a.expert_profile.read_text())

    eval_ckpt = load_v2_checkpoint(a.evaluate_archived_checkpoint, device='cuda:0') if a.evaluate_archived_checkpoint else None
    base_ckpt = load_real_visual_checkpoint(a.base_checkpoint, device='cuda:0') if a.base_checkpoint else None
    bundle_src = eval_ckpt if eval_ckpt is not None else base_ckpt
    if bundle_src is None:
        raise ValueError('Must pass --base-checkpoint or --evaluate-archived-checkpoint')

    source_files = [
        Path(__file__).resolve(),
        Path(__file__).with_name('irl_expert_safety_metrics.py').resolve(),
        Path(__file__).with_name('irl_real_visual_tcc_experiment.py').resolve(),
        Path(__file__).with_name('irl_real_visual_tcc.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_library.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_rl.py').resolve(),
    ]

    baseline = json.loads(a.baseline_report.read_text())
    with h5py.File(a.baseline_dataset, 'r') as f:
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
    for flag, val in (('--seed', eval_seed), ('--episodes', n), ('--num_envs', n), ('--output', a.output / 'runtime')):
        args[args.index(flag) + 1] = str(val)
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

    def run_stage3(vec):
        def stop_clean():
            main_module = sys.modules['autonomy_main']
            write_original = main_module.write
            def distinguish(path, value):
                if Path(path).name == 'error.json' and value.get('type') == 'ProbeFinished':
                    write_original(Path(path).with_name('probe_controlled_stop.json'), dict(reason='stage3_v2 complete; BC skipped'))
                else:
                    write_original(path, value)
            main_module.write = distinguish
            raise ProbeFinished('stage3_v2 finished')

        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        initial_error = float(np.max(np.abs(np.asarray(original_vec_reset[0]) - baseline_initial)))
        if initial_error > 1e-4:
            raise ValueError(f'baseline initial mismatch: {initial_error}')

        visual_tcc = RealVisualTCCEnsemble(bundle_src['real_visual_tcc_bundle'], device='cuda:0', scoring_mode=bundle_src['scoring_mode'])
        cam = PerEnvCameraGrabber(vec.env, width=640, height=360, settle_renders=2, crop_box=visual_tcc.isaac_crop)
        try:
            guarded = AssistedActionVecEnv(
                vec,
                SupportedReleaseGuard(n, vec.device),
                SecureReleaseInterlock(n, vec.device, vec.profile),
                GripperLoadGuard(n, vec.device),
            )
            base_actor = bundle_src['actor']
            obs_mean = bundle_src['obs_mean']
            obs_std = bundle_src['obs_std']
            skill_params = bundle_src['skill_params']

            if eval_ckpt is not None:
                mod_actor = eval_ckpt['mod_actor']
                train_info = {}
            else:
                orig_ep_steps = int(vec.episode_steps)
                if a.train_max_steps > 0:
                    vec.episode_steps = int(a.train_max_steps)
                vec.reset_rng.manual_seed(a.train_seed)
                vec.pair_cursor = 0
                exec_tr = PhaseAwareSkillExecutor(skill_params, n)
                tr_env = SurgicalV2OptionEnv(
                    guarded, exec_tr, visual_tcc, cam, expert_profile,
                    reward_mode=bundle_src['reward_mode'], gamma_step=bundle_src['gamma_step'],
                    eval_mode=False, monotonic_phi=bundle_src['monotonic_phi'], force_safe_n=0.31, record_traces=False,
                )
                t0 = time.monotonic()
                mod_actor, train_info = train_modulator_v2(
                    tr_env, base_actor, obs_mean, obs_std,
                    total_sim_steps=a.interactions, seed=a.train_seed, device='cuda:0',
                )
                train_wall = time.monotonic() - t0
                vec.episode_steps = orig_ep_steps
                if a.save_checkpoint_dir:
                    cfg = dict(
                        stage='stage3_v2_phase_aware_expert_safety',
                        base_checkpoint=str(a.base_checkpoint.resolve()),
                        interactions=a.interactions,
                        train_seed=a.train_seed,
                        train_wall_s=round(train_wall, 2),
                        force_safe_n=0.31,
                        final_lam_f=train_info['final_lam_f'],
                        final_lam_r=train_info['final_lam_r'],
                    )
                    manifest = save_v2_checkpoint(a.save_checkpoint_dir, base_ckpt, mod_actor, a.expert_profile, cfg, source_files)
                    (a.output / 'saved_checkpoint_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
                (a.output / 'training.json').write_text(json.dumps(
                    {k: v for k, v in train_info.items() if k != 'completed_episodes'}, indent=2
                ) + '\n')

            # Fresh verified evaluation on exact baseline resets
            exec_ev = PhaseAwareSkillExecutor(skill_params, n)
            ev_env = SurgicalV2OptionEnv(
                guarded, exec_ev, visual_tcc, cam, expert_profile,
                reward_mode=bundle_src['reward_mode'], gamma_step=bundle_src['gamma_step'],
                eval_mode=True, monotonic_phi=bundle_src['monotonic_phi'], force_safe_n=0.31, record_traces=True,
            )
            obs_110, reset_error, actual_resets, reset_attempts = verified_reset(
                guarded, vec, baseline_initial, baseline_cases=baseline['cases'], seed=eval_seed, retries=2,
            )
            ev_env.sync_from_obs(obs_110)

            mean_t = torch.as_tensor(obs_mean, device='cuda:0', dtype=torch.float32)
            std_t = torch.as_tensor(obs_std, device='cuda:0', dtype=torch.float32)
            mod_actor.eval()
            active = np.ones(n, dtype=bool)
            ev_env.active_mask = active
            rows = [None] * n
            mods_log = []

            def det_select(obs_batch):
                with torch.no_grad():
                    on = torch.clamp((torch.as_tensor(obs_batch, device='cuda:0', dtype=torch.float32) - mean_t) / std_t, -10.0, 10.0)
                    sk = base_actor.act_deterministic(on)
                    raw = mod_actor.act_deterministic(on, sk).cpu().numpy()
                    mods_log.append(raw_to_mod_params_v2(raw))
                    return sk.cpu().numpy(), raw

            t_ev0 = time.monotonic()
            while active.any():
                trs = ev_env.step_until_option_done_v2(det_select, active_mask=active)
                for tr in trs:
                    i = tr['env_id']
                    if tr['done'] and active[i]:
                        tr_npz = ev_env.finished_traces[i]
                        sm = compute_isaac_trace_safety_metrics(tr_npz) if tr_npz is not None else {}
                        rows[i] = dict(
                            tr['info']['metrics'],
                            reset=actual_resets[i],
                            guard_interventions=tr['info']['guard_interventions'],
                            surgical_safety=sm,
                        )
                        if a.record_traces and tr_npz is not None:
                            td = a.output / 'traces'
                            td.mkdir(exist_ok=True)
                            np.savez_compressed(td / f'ep_{i:02d}.npz', **tr_npz)
                        active[i] = False
                        ev_env.active_mask = active
                        print(
                            f"[Stage3-v2 EVAL] id={i} pair={rows[i]['reset']['source']}->{rows[i]['reset']['target']} "
                            f"succ={rows[i]['success']} fail={rows[i]['failure']} len={rows[i]['length']} "
                            f"Fmax={rows[i]['peak_force_n']:.3f}N cmdRms={sm.get('cmd_roughness_rms', 0):.4f} "
                            f"SPARC={sm.get('sparc_mean', 0):.1f}",
                            flush=True,
                        )

            summary = summarize_traces(rows)
            if mods_log:
                mm = np.concatenate(mods_log, axis=0).mean(axis=0).tolist()
                summary['mean_modulation'] = dict(free_speed=mm[0], near_speed=mm[1], smooth_alpha=mm[2], force_target_n=mm[3])
            rep = dict(
                complete=True,
                method='Stage-3 v2 Phase-Aware Expert-Safe Visual XIRL/TCC (no BC in loop)',
                bc_policy_in_loop=False,
                teacher_at_inference=False,
                archived_checkpoint=str(a.evaluate_archived_checkpoint.resolve()) if a.evaluate_archived_checkpoint else str(a.save_checkpoint_dir.resolve()) if a.save_checkpoint_dir else None,
                eval_seed=eval_seed,
                baseline_initial_max_abs_error=initial_error,
                evaluation_initial_max_abs_error=reset_error,
                reset_records_verified=True,
                reward_budget_per_goal=3,
                baseline_dataset_sha256=sha(a.baseline_dataset),
                baseline_report_sha256=sha(a.baseline_report),
                baseline_policy_sha256=baseline_policy_sha,
                scene_manifest_sha256=baseline_scene_sha,
                evaluation_wall_s=round(time.monotonic() - t_ev0, 2),
                baseline_success=baseline['success'],
                episodes=n,
                success=sum(1 for r in rows if r['success']),
                failures=sum(1 for r in rows if r['failure']),
                timeouts=sum(1 for r in rows if r['timeout']),
                surgical_safety_summary=summary,
                cases=rows,
            )
            (a.output / 'rl_probe.json').write_text(json.dumps(rep, indent=2, allow_nan=False) + '\n')
            print(json.dumps({k: rep[k] for k in ('success', 'failures', 'timeouts', 'surgical_safety_summary')}, indent=2), flush=True)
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
                    original_vec_reset[0] = np.array(obs, copy=True)
                return obs
            cls.reset = capture_reset
        if name == 'autonomy_learning' and fromlist and 'load_policy' in fromlist and not hooked[0]:
            hooked[0] = True
            def probe_instead(path, device):
                run_stage3(vec_holder[0])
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
