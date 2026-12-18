"""Unit tests for demo-fitted object-centric skills, SkillMacroVecEnv, and Discrete-SAC."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from stable_baselines3.common.vec_env import VecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from irl_independent_features import INDICES_98
from irl_tcc_skill_experiment import load_skill_checkpoint, save_skill_checkpoint
from irl_tcc_skill_library import (
    AsyncOptionEnv,
    CLEAN_95_DIM,
    NUM_SKILLS,
    SKILL_OBS_DIM,
    SKILL_STATE_DIM,
    SkillMacroVecEnv,
    TCCDemoSkillExecutor,
    extract_clean_95d,
    extract_skill_state_21d,
    fit_skill_library_from_demos,
    infer_demo_skill_labels,
)
from irl_tcc_skill_rl import (
    DiscreteSkillActor,
    DiscreteSkillReplayBuffer,
    SelfImitationBuffer,
    compute_demo_obs_norm,
    train_bc_skill_classifier,
    train_discrete_sac_skills,
)
from irl_unified_tcc_reward import (
    UnifiedTCCReward,
    compute_feature_support,
    extract_object_12d,
    extract_object_13d,
    fit_unified_tcc,
)


def _make_synthetic_demo(source_xy, target_xy, seed=0, T=60):
    rng = np.random.default_rng(seed)
    seq = np.zeros((T, 110), dtype=np.float32)
    # Unit quaternions wxyz
    seq[:, 3] = 1.0
    seq[:, 44] = 1.0
    seq[:, 85] = 1.0
    seq[:, 96:98] = np.asarray(target_xy, dtype=np.float32) / 0.1
    seq[:, 98] = 0.010 / 0.1
    seq[:, 99:101] = np.asarray(source_xy, dtype=np.float32) / 0.1
    seq[:, 101] = 0.010 / 0.1

    i0, i1, i2, i3 = T // 5, (2 * T) // 5, (3 * T) // 5, (3 * T) // 5 + 4
    seq[i0:, 102] = 1.0
    seq[i1:, 103] = 1.0
    seq[i2:, 104] = 1.0
    seq[i3:, 105] = 1.0

    t = np.linspace(0.0, 1.0, T)[:, None]
    peg_pos = (1.0 - t) * np.array([[source_xy[0], source_xy[1], 0.0246]]) + t * np.array([[target_xy[0] - 0.0058, target_xy[1], 0.0246]])
    peg_pos[i1:i3 + 2, 2] = 0.060
    peg_pos[i3 + 2:T - 2, 2] = np.linspace(0.084, 0.0246, T - 2 - (i3 + 2))
    seq[:, 82:85] = peg_pos / 0.1

    seq[:, 0:3] = (peg_pos + np.array([0.0003, 0.0, 0.0019])) / 0.1
    seq[i3:, 0:3] = np.array([-0.012, -0.004, 0.103]) / 0.1
    seq[:, 41:44] = np.array([0.071, -0.003, 0.071]) / 0.1
    seq[i2:, 41:44] = (peg_pos[i2:] + np.array([0.0083, -0.0045, -0.0004])) / 0.1

    seq[:, 19:21] = 1.0
    seq[i0:i2, 19:21] = 0.24
    seq[:, 60:62] = 1.0
    seq[i2:T - 1, 60:62] = 0.28
    seq[i0:i2, 21:24] = np.array([0.35, 0.0, 0.0])
    seq[i0:i2, 24:27] = np.array([-0.35, 0.0, 0.0])
    seq[i2:T - 1, 62:65] = np.array([0.18, 0.0, 0.0])
    seq[i2:T - 1, 65:68] = np.array([-0.18, 0.0, 0.0])
    seq[:, 40] = 0.3
    seq[:, 81] = 0.3
    seq += rng.normal(0.0, 1e-4, size=seq.shape).astype(np.float32) * 0.0
    return dict(
        id=f'synth_{seed}',
        seed=seed,
        source='L5',
        target='R2',
        goal='R2',
        full_sequence=seq,
    )


class _DummyGuardedVecEnv(VecEnv):
    def __init__(self, num_envs=3, done_at=2, truncated=False, outcome='success'):
        self.num_envs = num_envs
        self.step_count = np.zeros(num_envs, dtype=np.int64)
        self.done_at = done_at
        self.truncated = truncated
        self.outcome = outcome
        self.active_mask = np.ones(num_envs, dtype=bool)
        self.base = _make_synthetic_demo((-0.042, 0.015), (0.042, 0.015), T=40)['full_sequence']
        super().__init__(num_envs, Box(-np.inf, np.inf, (110,), dtype=np.float32), Box(-1.0, 1.0, (14,), dtype=np.float32))

    def reset(self):
        self.step_count[:] = 0
        return np.repeat(self.base[:1], self.num_envs, axis=0)

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        self.step_count += 1
        dones = self.step_count >= self.done_at
        obs = np.empty((self.num_envs, 110), dtype=np.float32)
        infos = []
        for i in range(self.num_envs):
            idx = min(int(self.step_count[i]), len(self.base) - 1)
            term_obs = self.base[idx].copy()
            if dones[i]:
                self.step_count[i] = 0
                obs[i] = self.base[0].copy()
                infos.append(dict(
                    terminal_observation=term_obs,
                    TimeLimit_truncated=self.truncated,
                    **{'TimeLimit.truncated': self.truncated},
                    metrics=dict(
                        success=(self.outcome == 'success' and not self.truncated),
                        failure=(self.outcome == 'failure' and not self.truncated),
                        timeout=self.truncated,
                        length=idx,
                    ),
                ))
            else:
                obs[i] = term_obs
                infos.append({})
        return obs, np.zeros(self.num_envs, dtype=np.float32), dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


def test_clean_95d_invariance_to_joints_vel_and_source():
    ep = _make_synthetic_demo((-0.042, 0.015), (0.042, 0.015))
    obs98 = ep['full_sequence'][:10, INDICES_98].copy()
    base = extract_clean_95d(obs98)
    assert base.shape == (10, CLEAN_95_DIM)

    pert = obs98.copy()
    pert[:, 7:19] += 3.5     # arm0 joints + joint_vel
    pert[:, 42:54] -= 2.1    # arm1 joints + joint_vel
    pert[:, 87:90] += 9.9    # source post coordinates
    np.testing.assert_allclose(base, extract_clean_95d(pert), atol=1e-7)


def test_fit_skill_library_and_stateless_executor():
    demos = [
        _make_synthetic_demo((-0.042, 0.015), (0.042, 0.015), seed=1),
        _make_synthetic_demo((-0.042, -0.015), (0.042, 0.045), seed=2),
    ]
    params = fit_skill_library_from_demos(demos)
    assert params['num_demos'] == 2
    assert 0.15 <= params['j1_approach'] <= 0.45
    assert 0.08 <= params['j0_min_hold'] <= 0.14
    assert 0.09 <= params['j1_min_hold'] <= 0.16
    assert 0.16 <= params['f1_target'] <= 0.42
    assert 0.025 <= params['bot_release'] <= 0.042
    assert np.allclose(params['hole_in_peg'], np.array([0.0058, 0.0, -0.0146]), atol=1e-3)
    assert params['dz_high'] >= 0.035

    ex = TCCDemoSkillExecutor(params, num_envs=3)
    obs = demos[0]['full_sequence'][:3].copy()
    act = ex.act(obs, np.array([0, 1, 5]))
    assert act.shape == (3, 14)
    assert np.all(np.isfinite(act))
    assert np.all((act >= -1.0) & (act <= 1.0))

    # Handover offset only latches once arm0 unloaded & arm1 holds peg.
    assert not np.any(ex.handover_latched)
    obs_ho = demos[0]['full_sequence'][len(demos[0]['full_sequence']) // 2:len(demos[0]['full_sequence']) // 2 + 3].copy()
    obs_ho[:, 21:27] = 0.0
    obs_ho[:, 62:65] = np.array([0.2, 0.0, 0.0])
    obs_ho[:, 65:68] = np.array([-0.2, 0.0, 0.0])
    ex.act(obs_ho, np.array([4, 4, 4]))
    assert np.all(ex.handover_latched)


def test_skill_macro_env_reward_modes_and_interruption():
    demos = [
        _make_synthetic_demo((-0.042, 0.015), (0.042, 0.015), seed=1, T=40),
        _make_synthetic_demo((-0.042, -0.015), (0.042, 0.045), seed=2, T=40),
    ]
    params = fit_skill_library_from_demos(demos)
    enc, m, s, lib, times, thresh, _ = fit_unified_tcc(demos, seed=0, updates=20, samples_per_ep=16)

    # Sparse control: zero channel 95 & no TCC contribution.
    sparse_fn = UnifiedTCCReward(None, None, None, None, None, 1.0, mode='sparse_outcome_matched', gamma=0.9995)
    ex_sp = TCCDemoSkillExecutor(params, 2)
    env_sp = SkillMacroVecEnv(_DummyGuardedVecEnv(2, done_at=3, outcome='success'), ex_sp, sparse_fn, max_substeps=10, gamma_step=0.9995)
    obs0 = env_sp.reset()
    assert obs0.shape == (2, SKILL_OBS_DIM)
    assert np.all(obs0[:, -1] == 0.0)
    nxt, rew, done, infos = env_sp.step(np.array([1, 1]))
    assert np.all(done)
    assert infos[0]['macro_substeps'] == 3
    assert np.allclose(rew, np.full(2, 20.0 - 0.003, dtype=np.float32), atol=1e-4)
    assert np.all(nxt[:, -1] == 0.0)

    # Pure TCC: zero +20/-10 bonuses on terminal success.
    pure_fn = UnifiedTCCReward(enc, m, s, lib, times, thresh, mode='unified_tcc_pure', gamma=0.9995)
    dense_fn = UnifiedTCCReward(enc, m, s, lib, times, thresh, mode='unified_tcc_dense', gamma=0.9995)
    ex_pu = TCCDemoSkillExecutor(params, 2)
    ex_dn = TCCDemoSkillExecutor(params, 2)
    env_pu = SkillMacroVecEnv(_DummyGuardedVecEnv(2, done_at=3, outcome='success'), ex_pu, pure_fn, max_substeps=10, gamma_step=0.9995)
    env_dn = SkillMacroVecEnv(_DummyGuardedVecEnv(2, done_at=3, outcome='success'), ex_dn, dense_fn, max_substeps=10, gamma_step=0.9995)
    env_pu.reset()
    env_dn.reset()
    _, r_pure, _, _ = env_pu.step(np.array([1, 1]))
    _, r_dense, _, _ = env_dn.step(np.array([1, 1]))
    assert np.allclose(r_dense - r_pure, 20.0, atol=1e-4)


def test_bc_classifier_discrete_sac_and_checkpoint_roundtrip(tmp_path):
    demos = [
        _make_synthetic_demo((-0.042, 0.015), (0.042, 0.015), seed=1, T=40),
        _make_synthetic_demo((-0.042, -0.015), (0.042, 0.045), seed=2, T=40),
    ]
    params = fit_skill_library_from_demos(demos)
    labels = infer_demo_skill_labels(demos[0]['full_sequence'], params)
    assert len(labels) == 40 and labels.min() >= 0 and labels.max() < NUM_SKILLS

    mean, std = compute_demo_obs_norm(demos, params)
    bc_actor, bc_info = train_bc_skill_classifier(demos, params, mean, std, epochs=3, batch_size=16, seed=7)
    assert bc_info['rl_interactions'] == 0
    assert isinstance(bc_actor, DiscreteSkillActor)

    enc, m, s, lib, times, thresh, tcc_info = fit_unified_tcc(
        demos, seed=0, updates=20, samples_per_ep=16, feature_mode='object_12d', lr=1e-3,
    )
    assert tcc_info['feature_mode'] == 'object_12d' and tcc_info['feature_count'] == 12
    dense_fn = UnifiedTCCReward(enc, m, s, lib, times, thresh, mode='unified_tcc_dense', gamma=0.9997, feature_mode='object_12d')
    ex = TCCDemoSkillExecutor(params, 2)
    async_env = AsyncOptionEnv(
        _DummyGuardedVecEnv(2, done_at=5, outcome='success'),
        ex,
        dense_fn,
        gamma_step=0.9997,
        max_substeps_per_skill=(3, 4, 4, 4, 4, 4, 4),
        need_hold_per_skill=(2, 2, 2, 2, 2, 2, 2),
    )
    sac_actor, _, sac_info = train_discrete_sac_skills(
        async_env, mean, std, total_sim_steps=60, seed=11, batch_size=4, updates_per_transition=2, learning_starts_transitions=4, hidden=128,
    )
    assert sac_info['sim_interactions'] >= 60
    assert sac_info['gradient_updates'] > 0

    src_file = tmp_path / 'dummy_src.py'
    src_file.write_text('x = 1\n')
    train_ds = tmp_path / 'dummy_train.h5'
    train_ds.write_bytes(b'abc')
    ckpt_dir = tmp_path / 'ckpt'
    save_skill_checkpoint(
        ckpt_dir, sac_actor, mean, std, params, dense_fn, 0, 0.9997,
        dict(training_interactions=60, training_rl_decisions=12, demo_count=2),
        [src_file], [train_ds],
    )
    loaded = load_skill_checkpoint(ckpt_dir, device='cpu')
    test_x = torch.randn(3, SKILL_OBS_DIM)
    assert torch.equal(sac_actor.act_deterministic(test_x), loaded['actor'].act_deterministic(test_x))
    assert np.allclose(loaded['obs_mean'], mean)
    assert loaded['reward_fn'].encoder is not None
    assert loaded['reward_fn'].feature_mode == 'object_12d'
    assert loaded['reward_fn'].score_progress(demos[0]['full_sequence'][:2])[0].shape == (2,)

    # Verify AsyncOptionEnv local convergence & unloaded abort + sparse/pure/dense option rewards
    ex_opt = TCCDemoSkillExecutor(params, 2)
    opt_env = AsyncOptionEnv(
        _DummyGuardedVecEnv(2, done_at=20, outcome='success'),
        ex_opt,
        UnifiedTCCReward(None, None, None, None, None, 1.0, mode='sparse_outcome_matched', gamma=0.9997),
        max_substeps_per_skill=(5, 5, 10, 10, 10, 10, 10),
        need_hold_per_skill=(2, 2, 2, 2, 2, 2, 2),
    )
    s0 = opt_env.reset()
    assert s0.shape == (2, SKILL_STATE_DIM)
    trs = opt_env.step_until_option_done(lambda b: np.zeros(len(b), dtype=np.int64))
    assert len(trs) == 2 and all(t['steps'] == 5 and t['timed_out'] for t in trs)
    assert np.allclose([t['reward'] for t in trs], -0.15, atol=1e-5)
    assert np.allclose([t['discount'] for t in trs], 0.96, atol=1e-5)

    # Verify SelfImitationBuffer Monte-Carlo returns & prioritized high-return sampling
    sil_buf = SelfImitationBuffer(20, SKILL_OBS_DIM)
    obs_ep = [np.zeros(SKILL_OBS_DIM, dtype=np.float32), np.ones(SKILL_OBS_DIM, dtype=np.float32)]
    sil_buf.add_episode(obs_ep, [0, 1], [1.0, 20.0], gamma_opt=0.96)
    assert sil_buf.size == 2
    assert np.isclose(sil_buf.mc_returns[0], 1.0 + 0.96 * 20.0, atol=1e-4)
    assert np.isclose(sil_buf.mc_returns[1], 20.0, atol=1e-4)
    s_sil, a_sil, g_sil = sil_buf.sample(4, np.random.default_rng(0), 'cpu')
    assert s_sil.shape == (4, SKILL_OBS_DIM) and a_sil.shape == (4,) and g_sil.shape == (4,)

    # 21D skill state is invariant to world XY shift of peg/tips/target and source post coords.
    seq_a = demos[0]['full_sequence'][:5].copy()
    seq_b = seq_a.copy()
    for sl in (slice(0, 3), slice(41, 44), slice(82, 85), slice(96, 99), slice(99, 102)):
        seq_b[:, sl.start:sl.start + 2] += 1.25  # common XY shift
    seq_b[:, 99:102] -= 0.75                     # extra source shift
    np.testing.assert_allclose(
        extract_object_12d(seq_a),
        extract_object_12d(seq_b),
        atol=1e-5,
    )

    # Corrupt policy.pt and verify SHA256 tampering check catches it.
    (ckpt_dir / 'policy.pt').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        load_skill_checkpoint(ckpt_dir, device='cpu')


def test_sync_from_obs_lift_bound_and_release_retract():
    demos = [
        _make_synthetic_demo((-0.042, 0.015), (0.042, 0.015), seed=1, T=40),
        _make_synthetic_demo((-0.042, -0.015), (0.042, 0.045), seed=2, T=40),
    ]
    params = fit_skill_library_from_demos(demos)
    dummy = _DummyGuardedVecEnv(2)
    reward_fn = UnifiedTCCReward(None, None, None, None, None, 1.0, mode='sparse_outcome_matched', gamma=0.9995)
    macro = SkillMacroVecEnv(dummy, TCCDemoSkillExecutor(params, 2), reward_fn, max_substeps=5, gamma_step=0.9995)
    obs_reset = macro.reset()
    obs_synced = macro.sync_from_obs(dummy.reset())
    np.testing.assert_allclose(obs_reset, obs_synced, atol=1e-7)

    # LIFT_0 target Z stays bounded at max(latch_z, tip0_ho_z + 0.001).
    ex = TCCDemoSkillExecutor(params, 2)
    obs_lift = np.repeat(demos[0]['full_sequence'][:1], 2, axis=0)
    obs_lift[:, 2] = (params['tip0_ho'][2] + 0.001) / 0.1
    act_lift = ex.act(obs_lift, np.array([1, 1]))
    assert abs(act_lift[0, 2]) < 1e-4

    # RELEASE_1 lifts arm 1 vertically once f1_max < 0.01 and jaw is released.
    ex_rel = TCCDemoSkillExecutor(params, 2)
    obs_rel = np.repeat(demos[0]['full_sequence'][-1:], 2, axis=0)
    obs_rel[0, 62:65] = np.array([0.2, 0.0, 0.0])  # still in contact
    obs_rel[1, 62:68] = 0.0                         # unloaded -> raise +0.035
    act_rel = ex_rel.act(obs_rel, np.array([6, 6]))
    assert abs(act_rel[0, 9]) < 1e-4
    assert act_rel[1, 9] > 0.9

    # Calling PLACE_ON_TARGET (5) or RELEASE_1 (6) while Arm 0 still holds peg must NOT lift or open Arm 0.
    for bad_skill in (5, 6):
        ex_hold0 = TCCDemoSkillExecutor(params, 1)
        obs_h0 = demos[0]['full_sequence'][5:6].copy()
        obs_h0[0, 21:24] = np.array([0.35, 0.0, 0.0])
        obs_h0[0, 24:27] = np.array([-0.35, 0.0, 0.0])
        act_h0 = ex_hold0.act(obs_h0, np.array([bad_skill]))
        assert abs(act_h0[0, 2]) < 1e-4
        assert act_h0[0, 6] <= 0.15


def test_object_13d_feature_support_rejects_ood_hacks_and_hold_preserves_jaws(tmp_path):
    demos = [
        _make_synthetic_demo((-0.042, 0.015), (0.042, 0.015), seed=1, T=40),
        _make_synthetic_demo((-0.042, -0.015), (0.042, 0.045), seed=2, T=40),
    ]
    params = fit_skill_library_from_demos(demos)
    enc, m, s, lib, times, thresh, info = fit_unified_tcc(
        demos, seed=3, updates=30, samples_per_ep=16, feature_mode='object_13d', lr=1e-3,
    )
    assert info['feature_mode'] == 'object_13d' and info['feature_count'] == 13
    f_lib, f_thresh = compute_feature_support(demos, m, s, samples_per_ep=16, feature_mode='object_13d')
    reward_fn = UnifiedTCCReward(
        enc, m, s, lib, times, thresh, mode='unified_tcc_dense', gamma=0.9995,
        feature_mode='object_13d', feat_library=f_lib, feat_support_threshold=f_thresh, feat_support_scale=0.25,
    )
    seq = demos[0]['full_sequence']
    assert extract_object_13d(seq[:3]).shape == (3, 13)

    # Empty-arm OOD hacks at t=0 (closing empty arm jaws / arm1 touching peg at t=0) must be suppressed.
    hack_jaws = seq[0:1].copy()
    hack_jaws[:, 19:21] = 0.25
    hack_jaws[:, 60:62] = 0.25
    _, g_jaws, _, _ = reward_fn.score_progress(hack_jaws)
    _, g_reset, _, _ = reward_fn.score_progress(seq[0:1])
    assert abs(float(g_jaws[0]) - float(g_reset[0])) < 1e-5

    hack_arm1 = seq[0:1].copy()
    hack_arm1[:, 41:44] = hack_arm1[:, 82:85]  # arm1 teleports to peg at t=0 without arm0
    _, g_arm1, _, _ = reward_fn.score_progress(hack_arm1)
    assert float(g_arm1[0]) < 0.05

    # Internal neutral hold (-1) preserves measured unloaded jaws instead of closing to ref_j0.
    ex_hold = TCCDemoSkillExecutor(params, 1)
    obs_h = seq[0:1].copy()
    obs_h[:, 19] = 1.0   # meas_j0 = +1.0 (open)
    obs_h[:, 40] = 0.65  # stale lower ref_j0
    obs_h[:, 60] = 1.0   # meas_j1 = +1.0 (open)
    obs_h[:, 81] = 0.65  # stale lower ref_j1
    obs_h[:, 21:27] = 0.0
    obs_h[:, 62:68] = 0.0
    act_h = ex_hold.act(obs_h, np.array([-1]))
    assert act_h[0, 6] > 0.99 and act_h[0, 13] > 0.99

    # Checkpoint save/load round-trips object_13d + feature support library.
    mean, std = compute_demo_obs_norm(demos, params)
    actor = DiscreteSkillActor(SKILL_OBS_DIM, NUM_SKILLS, hidden=128)
    src_file = tmp_path / 'dummy_src.py'
    src_file.write_text('x = 1\n')
    train_ds = tmp_path / 'dummy_train.h5'
    train_ds.write_bytes(b'abc')
    ckpt_dir = tmp_path / 'ckpt_obj13'
    save_skill_checkpoint(
        ckpt_dir, actor, mean, std, params, reward_fn, 250, 0.9995,
        dict(training_interactions=10, training_rl_decisions=1, demo_count=2),
        [src_file], [train_ds],
    )
    loaded = load_skill_checkpoint(ckpt_dir, device='cpu')
    assert loaded['reward_fn'].feature_mode == 'object_13d'
    assert loaded['reward_fn'].feat_library is not None
    assert loaded['reward_fn'].feat_support_threshold == pytest.approx(f_thresh)
    _, g_loaded, _, _ = loaded['reward_fn'].score_progress(seq[:2])
    _, g_orig, _, _ = reward_fn.score_progress(seq[:2])
    np.testing.assert_allclose(g_loaded, g_orig, atol=1e-6)


def test_sil_keep_mask_place_release_interlock_and_distance_invariant_state():
    # 1. SelfImitationBuffer.add_episode computes full discounted G_t backward while skipping kept==False steps.
    sil_buf = SelfImitationBuffer(20, SKILL_OBS_DIM)
    obs_ep = [np.zeros(SKILL_OBS_DIM, dtype=np.float32) for _ in range(3)]
    obs_ep[1][0] = 1.0
    sil_buf.add_episode(obs_ep, [0, 0, 1], [1.0, -0.15, 20.0], gamma_opt=0.96, keep_mask=[True, False, True])
    assert sil_buf.size == 2
    expected_g0 = 1.0 + 0.96 * (-0.15 + 0.96 * 20.0)
    assert np.isclose(sil_buf.mc_returns[0], expected_g0, atol=1e-4)
    assert sil_buf.actions[0] == 0 and sil_buf.actions[1] == 1 and np.isclose(sil_buf.mc_returns[1], 20.0, atol=1e-4)

    # 2. PLACE_ON_TARGET (5) and RELEASE_1 (6) interlock when Arm 0 still holds peg:
    #    Arm 1 stays stationary (zero dp1) and check_option_status aborts at st >= 120.
    demos = [
        _make_synthetic_demo((-0.042, 0.015), (0.042, 0.015), seed=1, T=40),
        _make_synthetic_demo((-0.042, -0.015), (0.042, 0.045), seed=2, T=40),
    ]
    params = fit_skill_library_from_demos(demos)
    ex = TCCDemoSkillExecutor(params, 1)
    obs_hold0 = demos[0]['full_sequence'][25:26].copy()
    obs_hold0[0, 21:24] = np.array([0.30, 0.0, 0.0])   # Arm 0 holds peg
    obs_hold0[0, 24:27] = np.array([-0.30, 0.0, 0.0])
    obs_hold0[0, 62:65] = np.array([0.20, 0.0, 0.0])   # Arm 1 holds peg
    obs_hold0[0, 65:68] = np.array([-0.20, 0.0, 0.0])
    for skill_id in (5, 6):
        ex.reset()
        act = ex.act(obs_hold0, np.array([skill_id]))
        np.testing.assert_allclose(act[0, 7:10], 0.0, atol=1e-5)  # Arm 1 stationary (zero dp1)
        sat, abort = ex.check_option_status(obs_hold0, np.array([skill_id]), np.array([120]))
        assert not bool(sat[0]) and bool(abort[0])

    # 3. extract_skill_state_21d stays finite and distance-invariant across pair lengths (0.052 m vs 0.091 m).
    obs_near = demos[0]['full_sequence'][16:17].copy()
    obs_far = obs_near.copy()
    obs_far[0, 96:98] = np.array([0.081, 0.015], dtype=np.float32) / 0.1  # shift target further (d_pt ~ 0.091 m)
    s_near = extract_skill_state_21d(obs_near, params)
    s_far = extract_skill_state_21d(obs_far, params)
    assert s_near.shape == (1, SKILL_STATE_DIM) and np.all(np.isfinite(s_far))
    assert float(np.linalg.norm(s_near[0, :20] - s_far[0, :20])) < 0.15

