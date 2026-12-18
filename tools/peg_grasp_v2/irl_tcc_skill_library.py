"""Demo-fitted object-centric motor primitives and semi-MDP macro-step wrapper (zero BC weights)."""
import numpy as np
import torch
from gymnasium.spaces import Box
from stable_baselines3.common.vec_env import VecEnv

from irl_independent_features import INDICES_98
from irl_unified_tcc_reward import extract_object_12d


SKILL_NAMES = (
    'GRASP_0',                 # 0
    'LIFT_0',                  # 1
    'CARRY_TO_HANDOVER_0',     # 2
    'GRASP_1',                 # 3
    'RELEASE_0_AND_RETREAT',   # 4
    'PLACE_ON_TARGET',         # 5
    'RELEASE_1',               # 6
)
NUM_SKILLS = len(SKILL_NAMES)

# Excludes arm joint angles (7:13, 42:48), joint velocities (13:19, 48:54),
# and source post coordinates (87:90) from 98D observations -> 71D base + 24D derived = 95D.
KEEP_98 = (
    list(range(0, 7))
    + list(range(19, 35))
    + list(range(35, 42))
    + list(range(54, 70))
    + list(range(70, 87))
    + list(range(90, 98))
)
CLEAN_95_DIM = 95
SKILL_STATE_DIM = 21
SKILL_OBS_DIM = SKILL_STATE_DIM
SKILL_MAX_SUBSTEPS = (650, 1700, 900, 900, 700, 1800, 600)
SKILL_NEED_HOLD = (50, 210, 20, 55, 210, 25, 120)


def np_qcanon(q):
    q = np.asarray(q, dtype=np.float32)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(n, 1e-8)
    return np.where(q[..., :1] < 0.0, -q, q)


def np_qconj(q):
    out = np.asarray(q, dtype=np.float32).copy()
    out[..., 1:] = -out[..., 1:]
    return out


def np_qmul(a, b):
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(axis=-1, keepdims=True)
    v = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    return np.concatenate((w, v), axis=-1)


def np_qapply(q, v):
    t = 2.0 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def np_qrotvec(q):
    q = np_qcanon(q)
    vec = q[..., 1:]
    length = np.linalg.norm(vec, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(length, np.maximum(q[..., :1], 1e-8))
    return np.where(length > 1e-8, vec * (angle / np.maximum(length, 1e-8)), 0.0)


def np_qyaupright(q):
    """Project canonical quaternion onto pure yaw around Z (roll=0, pitch=0)."""
    q = np_qcanon(q)
    out = np.zeros_like(q)
    out[..., 0] = q[..., 0]
    out[..., 3] = q[..., 3]
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    safe = np.where(n > 1e-8, out / np.maximum(n, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    return np_qcanon(safe)


def _mean_quat(quats):
    ref = np_qcanon(quats[0])
    aligned = []
    for q in quats:
        qc = np_qcanon(q)
        if np.dot(qc, ref) < 0.0:
            qc = -qc
        aligned.append(qc)
    return np_qcanon(np.mean(aligned, axis=0)).astype(np.float32)


def _force_stats(f_flat):
    f = f_flat.reshape(-1, 2, 3)
    norm = np.linalg.norm(f, axis=-1)
    denom = np.maximum(norm[:, 0] * norm[:, 1], 1e-8)
    cos = ((f[:, 0] * f[:, 1]).sum(axis=-1) / denom)[:, None]
    return norm.astype(np.float32), cos.astype(np.float32)


def extract_clean_95d(obs_98):
    """Map 98D physical observations (excluding joints, joint_vel, source) to 95D invariant features."""
    x = np.asarray(obs_98, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None]
    if x.ndim != 2 or x.shape[1] != 98:
        raise ValueError(f'expected (N, 98), got {x.shape}')
    base = x[:, KEEP_98]
    tip0 = x[:, 0:3]
    tip1 = x[:, 35:38]
    peg = x[:, 70:73]
    target = x[:, 84:87]
    n0, c0 = _force_stats(x[:, 21:27])
    n1, c1 = _force_stats(x[:, 56:62])
    out = np.concatenate((
        base,
        peg - target,
        tip0 - peg,
        tip1 - peg,
        tip0 - target,
        tip1 - target,
        tip1 - tip0,
        n0, c0, n1, c1,
    ), axis=-1).astype(np.float32)
    assert out.shape[1] == CLEAN_95_DIM, out.shape
    return out[0] if single else out


def extract_skill_state_21d(obs_110, skill_params, phi=None):
    """Extract 21D pair-distance-invariant state (12D bounded object/contact + 4D jaws + 4D bounded proximities + 1D phi)."""
    x = np.asarray(obs_110, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None]
    if x.ndim != 2 or x.shape[1] != 110:
        raise ValueError(f'expected (N, 110) observation, got {x.shape}')
    obj_12 = extract_object_12d(x).copy()
    cur_bot = obj_12[:, 0].copy()
    d_pt = obj_12[:, 2].copy()
    d_pt_xy = obj_12[:, 3].copy()
    obj_12[:, 2] = np.exp(-d_pt / 0.020)
    obj_12[:, 3] = np.exp(-d_pt_xy / 0.010)
    obj_12[:, 4] = 1.0 / (1.0 + np.exp(-np.clip((cur_bot - 0.043) / 0.003, -20.0, 20.0)))

    jaws_4 = np.concatenate((x[:, 19:21], x[:, 60:62]), axis=-1)
    tip0 = x[:, 0:3] * 0.1
    tip1 = x[:, 41:44] * 0.1
    peg = x[:, 82:85] * 0.1
    pq = np_qcanon(x[:, 85:89])
    tgt = x[:, 96:99] * 0.1
    cur_hole = peg + np_qapply(pq, np.broadcast_to(skill_params['hole_in_peg'], peg.shape))
    d_ho = np.linalg.norm(tip0 - np.broadcast_to(skill_params['tip0_ho'], tip0.shape), axis=-1, keepdims=True)
    d_ret = np.linalg.norm(tip0 - np.broadcast_to(skill_params['tip0_retreat'], tip0.shape), axis=-1, keepdims=True)
    prox_ho = np.exp(-d_ho / 0.020)
    prox_ret = np.exp(-d_ret / 0.030)
    prox_t1p = np.exp(-np.linalg.norm(tip1 - peg, axis=-1, keepdims=True) / 0.05)
    hole_xy = np.linalg.norm(cur_hole[:, :2] - tgt[:, :2], axis=-1, keepdims=True)
    prox_hole_xy = np.exp(-hole_xy / 0.005)
    if phi is None:
        phi_col = np.zeros((len(x), 1), dtype=np.float32)
    else:
        phi_col = np.asarray(phi, dtype=np.float32).reshape(len(x), 1)
    out = np.concatenate((obj_12, jaws_4, prox_ho, prox_ret, prox_t1p, prox_hole_xy, phi_col), axis=-1).astype(np.float32)
    assert out.shape[1] == SKILL_STATE_DIM
    return out[0] if single else out


def fit_skill_library_from_demos(selected_episodes):
    """Extract object-centric primitive parameters purely from the K demonstration sequences."""
    if not selected_episodes:
        raise ValueError('selected_episodes cannot be empty')
    rel0_list, q0_rel_list = [], []
    rel1_list, q1_rel_list = [], []
    j0_open_list, j1_open_list, j1_approach_list = [], [], []
    j0_min_hold_list, j1_min_hold_list = [], []
    z_lift_list = []
    tip0_ho_list, q0_ho_list = [], []
    tip0_ret_list, q0_ret_list = [], []
    hole_in_peg_list, dz_high_list, bot_release_list = [], [], []
    f0_list, f1_list = [], []

    for ep in selected_episodes:
        obs = np.asarray(ep['full_sequence'], dtype=np.float32)
        if obs.ndim != 2 or obs.shape[1] not in (98, 110):
            raise ValueError(f'unexpected demo obs shape {obs.shape}')
        obs98 = obs[:, INDICES_98] if obs.shape[1] == 110 else obs
        flags = obs98[:, 90:94]
        i0 = int(np.argmax(flags[:, 0] > 0.5)) if np.any(flags[:, 0] > 0.5) else len(obs98) // 5
        i1 = int(np.argmax(flags[:, 1] > 0.5)) if np.any(flags[:, 1] > 0.5) else (2 * len(obs98)) // 5
        i2 = int(np.argmax(flags[:, 2] > 0.5)) if np.any(flags[:, 2] > 0.5) else (3 * len(obs98)) // 5
        i3 = int(np.argmax(flags[:, 3] > 0.5)) if np.any(flags[:, 3] > 0.5) else (3 * len(obs98)) // 5

        tip0 = obs98[:, 0:3] * 0.1
        q0 = obs98[:, 3:7]
        j0 = obs98[:, 19:21] * 0.5
        f0 = np.linalg.norm(obs98[:, 21:27].reshape(-1, 2, 3), axis=-1).min(axis=-1)

        tip1 = obs98[:, 35:38] * 0.1
        q1 = obs98[:, 38:42]
        j1 = obs98[:, 54:56] * 0.5
        f1_pair = np.linalg.norm(obs98[:, 56:62].reshape(-1, 2, 3), axis=-1)
        f1 = f1_pair.min(axis=-1)
        f1_max_arr = f1_pair.max(axis=-1)

        peg = obs98[:, 70:73] * 0.1
        pq = obs98[:, 73:77]
        tgt = obs98[:, 84:87] * 0.1

        rel0_list.append(np_qapply(np_qconj(pq[i0]), tip0[i0] - peg[i0]))
        q0_rel_list.append(np_qcanon(np_qmul(np_qconj(pq[i0]), q0[i0])))
        rel1_list.append(np_qapply(np_qconj(pq[i2]), tip1[i2] - peg[i2]))
        q1_rel_list.append(np_qcanon(np_qmul(np_qconj(pq[i2]), q1[i2])))

        j0_open_list.append(float(np.quantile(j0[:max(i0, 1)], 0.99)))
        j1_open_list.append(float(np.quantile(j1[:max(i2, 1)], 0.99)))
        rj0 = obs98[:, 34] * 0.5
        rj1 = obs98[:, 69] * 0.5
        zero_after = np.flatnonzero(f1_max_arr[i3:] < 0.01)
        ir = (i3 + int(zero_after[0])) if len(zero_after) else (len(obs98) - 1)
        j0_min_hold_list.append(float(np.quantile(rj0[i0:max(i2, i0 + 1)], 0.05) - 0.004))
        j1_min_hold_list.append(float(np.quantile(rj1[i3:max(ir, i3 + 1)], 0.05) - 0.004))
        j1_app_slice = j1[i1:max(i1 + 1, i2 - min(400, max(0, (i2 - i1) // 2)))]
        j1_approach_list.append(float(np.median(j1_app_slice)) if len(j1_app_slice) else 0.25)
        z_lift_list.append(float(peg[i1:max(i2, i1 + 1), 2].max()))
        tip0_ho_list.append(tip0[i2])
        q0_ho_list.append(np_qcanon(q0[i2]))
        tip0_ret_list.append(tip0[-1])
        q0_ret_list.append(np_qcanon(q0[-1]))
        hole_in_peg_list.append(np_qapply(np_qconj(pq[-1]), tgt[-1] - peg[-1]))
        dz_high_list.append(float(max(0.035, peg[i3:, 2].max() - peg[-1, 2])))
        f0_slice = f0[i0:max(i2, i0 + 1)]
        f1_slice = f1[i3:]
        f0_list.append(float(np.median(f0_slice[f0_slice > 0.05])) if np.any(f0_slice > 0.05) else 0.35)
        f1_list.append(float(np.median(f1_slice[f1_slice > 0.05])) if np.any(f1_slice > 0.05) else 0.20)
        bot_release_list.append(float(obs98[max(i3, ir - 5), 83] * 0.05))

    return dict(
        num_demos=len(selected_episodes),
        rel0_grasp=np.median(rel0_list, axis=0).astype(np.float32),
        q0_grasp_rel=_mean_quat(q0_rel_list),
        rel1_grasp=np.median(rel1_list, axis=0).astype(np.float32),
        q1_grasp_rel=_mean_quat(q1_rel_list),
        j0_open=float(np.median(j0_open_list)),
        j1_open=float(np.median(j1_open_list)),
        j1_approach=float(np.clip(np.median(j1_approach_list), 0.15, 0.45)),
        j0_min_hold=float(np.clip(np.median(j0_min_hold_list), 0.08, 0.14)),
        j1_min_hold=float(np.clip(np.median(j1_min_hold_list), 0.09, 0.16)),
        z_lift=float(np.median(z_lift_list)),
        tip0_ho=np.median(tip0_ho_list, axis=0).astype(np.float32),
        q0_ho=_mean_quat(q0_ho_list),
        tip0_retreat=np.median(tip0_ret_list, axis=0).astype(np.float32),
        q0_retreat=_mean_quat(q0_ret_list),
        hole_in_peg=np.median(hole_in_peg_list, axis=0).astype(np.float32),
        dz_high=float(np.median(dz_high_list)),
        bot_release=float(np.clip(np.median(bot_release_list), 0.025, 0.042)),
        f0_target=float(np.clip(np.median(f0_list), 0.18, 0.48)),
        f1_target=float(np.clip(np.median(f1_list), 0.16, 0.42)),
    )


def infer_demo_skill_labels(obs_seq_110, params):
    """Offline weak milestone alignment on training demos for the 0-RL-interaction BC-skill baseline."""
    obs98 = obs_seq_110[:, INDICES_98] if obs_seq_110.shape[1] == 110 else obs_seq_110
    T = len(obs98)
    flags = obs98[:, 90:94]
    tip0 = obs98[:, 0:3] * 0.1
    j0 = obs98[:, 19:21].mean(axis=-1) * 0.5
    f0 = np.linalg.norm(obs98[:, 21:27].reshape(-1, 2, 3), axis=-1)
    tip1 = obs98[:, 35:38] * 0.1
    j1 = obs98[:, 54:56].mean(axis=-1) * 0.5
    f1 = np.linalg.norm(obs98[:, 56:62].reshape(-1, 2, 3), axis=-1)
    peg = obs98[:, 70:73] * 0.1
    pq = obs98[:, 73:77]
    tgt = obs98[:, 84:87] * 0.1

    i0 = int(np.argmax(flags[:, 0] > 0.5)) if np.any(flags[:, 0] > 0.5) else T
    i1 = int(np.argmax(flags[:, 1] > 0.5)) if np.any(flags[:, 1] > 0.5) else T
    i2 = int(np.argmax(flags[:, 2] > 0.5)) if np.any(flags[:, 2] > 0.5) else T
    i3 = int(np.argmax(flags[:, 3] > 0.5)) if np.any(flags[:, 3] > 0.5) else T

    g0_pos = peg + np_qapply(pq, params['rel0_grasp'][None])
    g1_pos = peg + np_qapply(pq, params['rel1_grasp'][None])
    hole_world = peg + np_qapply(pq, params['hole_in_peg'][None])

    labels = np.zeros(T, dtype=np.int64)
    for t in range(T):
        if t < i0:
            labels[t] = 0  # GRASP_0
        elif t < i1:
            labels[t] = 1  # LIFT_0
        elif t < i2:
            if np.linalg.norm(tip0[t] - params['tip0_ho']) > 0.003:
                labels[t] = 2  # CARRY_TO_HANDOVER_0
            else:
                labels[t] = 3  # GRASP_1
        elif t < i3:
            labels[t] = 4  # RELEASE_0_AND_RETREAT
        else:
            bottom_t = float(obs98[t, 83] * 0.05)
            if bottom_t > params['bot_release'] + 0.0005 or (f1[t].max() >= 0.05 and bottom_t > 0.030):
                labels[t] = 5  # PLACE_ON_TARGET
            else:
                labels[t] = 6  # RELEASE_1
    return labels


class TCCDemoSkillExecutor:
    """Stateless per-skill geometric/force motor executor parameterized solely from training demos."""

    def __init__(self, params, num_envs):
        self.params = params
        self.num_envs = int(num_envs)
        self.kp_pos = 1.0
        self.kp_rot = 1.0
        self.jaw_close_rate = 0.005
        self.jaw_open_rate = 0.008
        self.reset()

    def reset(self, env_ids=None):
        if env_ids is None or not hasattr(self, 'prev_skill'):
            n = self.num_envs
            self.prev_skill = np.full(n, -1, dtype=np.int64)
            self.latch_p0 = np.zeros((n, 3), dtype=np.float32)
            self.latch_q0 = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
            self.latch_p1 = np.zeros((n, 3), dtype=np.float32)
            self.latch_q1 = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
            self.meas_rel1_p = np.tile(self.params['rel1_grasp'][None], (n, 1)).astype(np.float32)
            self.meas_rel1_q = np.tile(self.params['q1_grasp_rel'][None], (n, 1)).astype(np.float32)
            self.handover_latched = np.zeros(n, dtype=bool)
        else:
            ids = np.asarray(env_ids, dtype=np.int64)
            if len(ids) == 0:
                return
            self.prev_skill[ids] = -1
            self.meas_rel1_p[ids] = self.params['rel1_grasp'][None]
            self.meas_rel1_q[ids] = self.params['q1_grasp_rel'][None]
            self.handover_latched[ids] = False

    def _pose_cmd(self, cur_p, cur_q, des_p, des_q):
        dp = (des_p - cur_p) / 0.003 * self.kp_pos
        dp_norm = np.linalg.norm(dp, axis=-1, keepdims=True)
        dp = np.where(dp_norm > 1.0, dp / np.maximum(dp_norm, 1e-8), dp)
        dq = np_qrotvec(np_qmul(des_q, np_qconj(cur_q))) / 0.15 * self.kp_rot
        dq_norm = np.linalg.norm(dq, axis=-1, keepdims=True)
        dq = np.where(dq_norm > 1.0, dq / np.maximum(dq_norm, 1e-8), dq)
        return dp.astype(np.float32), dq.astype(np.float32)

    def _jaw_open_cmd(self, ref_jaw_norm, open_jaw):
        del ref_jaw_norm
        return np.full(self.num_envs, float(np.clip(2.0 * (open_jaw / 0.5) - 1.0, -1.0, 1.0)), dtype=np.float32)

    def _jaw_force_cmd(self, ref_jaw_norm, f_min, f_max, f_target, j_min_hold=0.08):
        min_norm = max(-1.0, 2.0 * (float(j_min_hold) / 0.5) - 1.0)
        rate = np.where(f_max < 0.02, 0.006, 0.0025)
        close = np.clip(ref_jaw_norm - rate, min_norm, 1.0)
        hold = np.clip(ref_jaw_norm, min_norm, 1.0)
        ease = np.clip(ref_jaw_norm + 0.002, min_norm, 1.0)
        cmd = np.where(f_min < 0.80 * f_target, close, hold)
        cmd = np.where(f_max > 1.35 * f_target, ease, cmd)
        return cmd.astype(np.float32)

    def act(self, obs_110, skills):
        obs = np.asarray(obs_110, dtype=np.float32)
        k = np.asarray(skills, dtype=np.int64).reshape(self.num_envs)
        p = self.params

        tip0 = obs[:, 0:3] * 0.1
        q0 = np_qcanon(obs[:, 3:7])
        f0 = np.linalg.norm(obs[:, 21:27].reshape(-1, 2, 3), axis=-1)
        f0_min, f0_max = f0.min(axis=-1), f0.max(axis=-1)
        meas_j0 = 2.0 * obs[:, 19] - 1.0
        ref_j0 = 2.0 * obs[:, 40] - 1.0

        tip1 = obs[:, 41:44] * 0.1
        q1 = np_qcanon(obs[:, 44:48])
        f1 = np.linalg.norm(obs[:, 62:68].reshape(-1, 2, 3), axis=-1)
        f1_min, f1_max = f1.min(axis=-1), f1.max(axis=-1)
        meas_j1 = 2.0 * obs[:, 60] - 1.0
        ref_j1 = 2.0 * obs[:, 81] - 1.0

        peg = obs[:, 82:85] * 0.1
        pq = np_qcanon(obs[:, 85:89])
        tgt = obs[:, 96:99] * 0.1

        changed = k != self.prev_skill
        if np.any(changed):
            self.latch_p0[changed] = tip0[changed]
            self.latch_q0[changed] = q0[changed]
            self.latch_p1[changed] = tip1[changed]
            self.latch_q1[changed] = q1[changed]
            self.prev_skill[changed] = k[changed]

        # Pure physical kinematic measurement: latch arm1-to-peg rigid offset once arm0 is unloaded and arm1 holds peg.
        can_latch = (~self.handover_latched) & (f0_max < 0.01) & (f1_min >= 0.10)
        if np.any(can_latch):
            self.meas_rel1_p[can_latch] = np_qapply(np_qconj(pq[can_latch]), tip1[can_latch] - peg[can_latch])
            self.meas_rel1_q[can_latch] = np_qcanon(np_qmul(np_qconj(pq[can_latch]), q1[can_latch]))
            self.handover_latched[can_latch] = True

        des_p0 = self.latch_p0.copy()
        des_q0 = self.latch_q0.copy()
        des_p1 = self.latch_p1.copy()
        des_q1 = self.latch_q1.copy()
        jaw0 = self._jaw_open_cmd(ref_j0, p['j0_open'])
        jaw1 = self._jaw_open_cmd(ref_j1, p['j1_open'])

        g0_p = peg + np_qapply(pq, np.broadcast_to(p['rel0_grasp'], peg.shape))
        g0_q = np_qcanon(np_qmul(pq, np.broadcast_to(p['q0_grasp_rel'], pq.shape)))
        g1_p = peg + np_qapply(pq, np.broadcast_to(p['rel1_grasp'], peg.shape))
        g1_q = np_qcanon(np_qmul(pq, np.broadcast_to(p['q1_grasp_rel'], pq.shape)))
        des_pq_up = np_qyaupright(pq)
        cur_bot = obs[:, 95] * 0.05
        cur_hole = peg + np_qapply(pq, np.broadcast_to(p['hole_in_peg'], peg.shape))
        dq_level = np_qmul(des_pq_up, np_qconj(pq))
        des_q1_level = np_qcanon(np_qmul(dq_level, q1))
        tip0_ho = np.broadcast_to(p['tip0_ho'], peg.shape)
        q0_ho = np.broadcast_to(p['q0_ho'], pq.shape)
        tip0_ret = np.broadcast_to(p['tip0_retreat'], peg.shape)
        q0_ret = np.broadcast_to(p['q0_retreat'], pq.shape)
        j1_app_norm = float(np.clip(2.0 * (p['j1_approach'] / 0.5) - 1.0, -1.0, 1.0))

        for i in range(self.num_envs):
            si = int(k[i])
            if si < 0:  # Internal neutral hold (inactive finished envs only; never an agent action)
                jaw0[i] = (
                    self._jaw_force_cmd(ref_j0[i:i + 1], f0_min[i:i + 1], f0_max[i:i + 1], p['f0_target'], p['j0_min_hold'])[0]
                    if f0_max[i] >= 0.02
                    else float(np.clip(meas_j0[i], -1.0, 1.0))
                )
                jaw1[i] = (
                    self._jaw_force_cmd(ref_j1[i:i + 1], f1_min[i:i + 1], f1_max[i:i + 1], p['f1_target'], p['j1_min_hold'])[0]
                    if f1_max[i] >= 0.02
                    else float(np.clip(meas_j1[i], -1.0, 1.0))
                )
            elif si == 0:  # GRASP_0
                dxy0 = float(np.linalg.norm(tip0[i, :2] - g0_p[i, :2]))
                if dxy0 > 0.004 and f0_max[i] < 0.02:
                    des_p0[i] = g0_p[i] + np.array([0.0, 0.0, 0.016], dtype=np.float32)
                else:
                    des_p0[i] = g0_p[i]
                des_q0[i] = g0_q[i]
                if np.linalg.norm(tip0[i] - g0_p[i]) < 0.0015 or f0_max[i] >= 0.02:
                    jaw0[i] = self._jaw_force_cmd(ref_j0[i:i + 1], f0_min[i:i + 1], f0_max[i:i + 1], p['f0_target'], p['j0_min_hold'])[0]
                else:
                    jaw0[i] = j1_app_norm
                jaw1[i] = j1_app_norm
            elif si == 1:  # LIFT_0
                des_z = max(float(self.latch_p0[i, 2]), float(p['tip0_ho'][2] + 0.001))
                des_p0[i] = np.array([self.latch_p0[i, 0], self.latch_p0[i, 1], des_z], dtype=np.float32)
                des_q0[i] = self.latch_q0[i]
                jaw0[i] = self._jaw_force_cmd(ref_j0[i:i + 1], f0_min[i:i + 1], f0_max[i:i + 1], p['f0_target'], p['j0_min_hold'])[0]
                jaw1[i] = j1_app_norm
            elif si == 2:  # CARRY_TO_HANDOVER_0
                des_p0[i] = tip0_ho[i]
                des_q0[i] = q0_ho[i]
                jaw0[i] = self._jaw_force_cmd(ref_j0[i:i + 1], f0_min[i:i + 1], f0_max[i:i + 1], p['f0_target'], p['j0_min_hold'])[0]
                jaw1[i] = j1_app_norm
            elif si == 3:  # GRASP_1
                des_p0[i] = self.latch_p0[i]
                des_q0[i] = self.latch_q0[i]
                jaw0[i] = self._jaw_force_cmd(ref_j0[i:i + 1], f0_min[i:i + 1], f0_max[i:i + 1], p['f0_target'], p['j0_min_hold'])[0]
                dxy1 = float(np.linalg.norm(tip1[i, :2] - g1_p[i, :2]))
                if dxy1 > 0.003 and f1_max[i] < 0.02:
                    des_p1[i] = g1_p[i] + np.array([0.0, 0.0, 0.024], dtype=np.float32)
                else:
                    des_p1[i] = g1_p[i]
                des_q1[i] = g1_q[i]
                ang1 = float(np.linalg.norm(np_qrotvec(np_qmul(g1_q[i], np_qconj(q1[i])))))
                if (np.linalg.norm(tip1[i] - g1_p[i]) < 0.0020 and ang1 < 0.12) or f1_max[i] >= 0.02:
                    jaw1[i] = self._jaw_force_cmd(ref_j1[i:i + 1], f1_min[i:i + 1], f1_max[i:i + 1], p['f1_target'], p['j1_min_hold'])[0]
                else:
                    jaw1[i] = j1_app_norm
            elif si == 4:  # RELEASE_0_AND_RETREAT
                if f0_max[i] < 0.01:
                    des_p0[i] = tip0_ret[i]
                    des_q0[i] = q0_ret[i]
                jaw1[i] = self._jaw_force_cmd(ref_j1[i:i + 1], f1_min[i:i + 1], f1_max[i:i + 1], p['f1_target'], p['j1_min_hold'])[0]
            elif si == 5:  # PLACE_ON_TARGET
                if f0_max[i] >= 0.01:
                    # Interlock: never move Arm 1 while Arm 0 still holds peg (avoids dual-arm tug-of-war).
                    jaw0[i] = self._jaw_force_cmd(ref_j0[i:i + 1], f0_min[i:i + 1], f0_max[i:i + 1], p['f0_target'], p['j0_min_hold'])[0]
                    des_p1[i] = self.latch_p1[i]
                    des_q1[i] = self.latch_q1[i]
                    jaw1[i] = (
                        self._jaw_force_cmd(ref_j1[i:i + 1], f1_min[i:i + 1], f1_max[i:i + 1], p['f1_target'], p['j1_min_hold'])[0]
                        if f1_max[i] >= 0.02
                        else float(np.clip(meas_j1[i], -1.0, 1.0))
                    )
                else:
                    des_p0[i] = tip0_ret[i]
                    des_q0[i] = q0_ret[i]
                    e_xy = tgt[i, :2] - cur_hole[i, :2]
                    hole_xy = float(np.linalg.norm(e_xy))
                    if hole_xy > 0.0012:
                        if cur_bot[i] < 0.045:
                            des_p1[i] = tip1[i] + np.array([0.0, 0.0, max(0.055 - float(cur_bot[i]), 0.0)], dtype=np.float32)
                        else:
                            des_hole = tgt[i] + np.array([0.0, 0.0, p['dz_high']], dtype=np.float32)
                            des_p1[i] = tip1[i] + (des_hole - cur_hole[i])
                    elif hole_xy > 0.0006:
                        des_p1[i] = tip1[i] + np.array([float(e_xy[0]), float(e_xy[1]), 0.0], dtype=np.float32)
                    else:
                        e_z = 0.0 if cur_bot[i] <= p['bot_release'] + 0.0003 else max(p['bot_release'] - float(cur_bot[i]), -0.003)
                        des_p1[i] = tip1[i] + np.array([float(e_xy[0]), float(e_xy[1]), float(e_z)], dtype=np.float32)
                    des_q1[i] = des_q1_level[i]
                    jaw1[i] = self._jaw_force_cmd(ref_j1[i:i + 1], f1_min[i:i + 1], f1_max[i:i + 1], p['f1_target'], p['j1_min_hold'])[0]
            elif si == 6:  # RELEASE_1
                if f0_max[i] >= 0.01:
                    # Interlock: never open or lift Arm 1 while Arm 0 still holds peg.
                    jaw0[i] = self._jaw_force_cmd(ref_j0[i:i + 1], f0_min[i:i + 1], f0_max[i:i + 1], p['f0_target'], p['j0_min_hold'])[0]
                    des_p1[i] = self.latch_p1[i]
                    des_q1[i] = self.latch_q1[i]
                    jaw1[i] = (
                        self._jaw_force_cmd(ref_j1[i:i + 1], f1_min[i:i + 1], f1_max[i:i + 1], p['f1_target'], p['j1_min_hold'])[0]
                        if f1_max[i] >= 0.02
                        else float(np.clip(meas_j1[i], -1.0, 1.0))
                    )
                else:
                    des_p0[i] = tip0_ret[i]
                    des_q0[i] = q0_ret[i]
                    if f1_max[i] < 0.01:
                        des_p1[i] = self.latch_p1[i] + np.array([0.0, 0.0, 0.035], dtype=np.float32)
                        des_q1[i] = self.latch_q1[i]
                    else:
                        des_p1[i] = self.latch_p1[i]
                        des_q1[i] = self.latch_q1[i]

        dp0, dq0 = self._pose_cmd(tip0, q0, des_p0, des_q0)
        dp1, dq1 = self._pose_cmd(tip1, q1, des_p1, des_q1)
        return np.concatenate((dp0, dq0, jaw0[:, None], dp1, dq1, jaw1[:, None]), axis=-1).astype(np.float32)

    def check_option_status(self, obs_110, skills, opt_steps):
        """Return per-env (converged_step_ok, unloaded_early_abort) boolean masks."""
        obs = np.asarray(obs_110, dtype=np.float32)
        k = np.asarray(skills, dtype=np.int64).reshape(self.num_envs)
        st = np.asarray(opt_steps, dtype=np.int64).reshape(self.num_envs)
        p = self.params
        tip0 = obs[:, 0:3] * 0.1
        q0 = np_qcanon(obs[:, 3:7])
        f0 = np.linalg.norm(obs[:, 21:27].reshape(-1, 2, 3), axis=-1)
        f0_min, f0_max = f0.min(axis=-1), f0.max(axis=-1)
        tip1 = obs[:, 41:44] * 0.1
        f1 = np.linalg.norm(obs[:, 62:68].reshape(-1, 2, 3), axis=-1)
        f1_min, f1_max = f1.min(axis=-1), f1.max(axis=-1)
        peg = obs[:, 82:85] * 0.1
        pq = np_qcanon(obs[:, 85:89])
        tgt = obs[:, 96:99] * 0.1
        cur_bot = obs[:, 95] * 0.05
        cur_hole = peg + np_qapply(pq, np.broadcast_to(p['hole_in_peg'], peg.shape))

        sat = np.zeros(self.num_envs, dtype=bool)
        abort = np.zeros(self.num_envs, dtype=bool)
        for i in range(self.num_envs):
            si = int(k[i])
            if si == 0:
                sat[i] = f0_min[i] >= 0.11
            elif si == 1:
                sat[i] = (f0_min[i] >= 0.08) and (cur_bot[i] >= 0.044)
                abort[i] = (st[i] >= 120) and (f0_max[i] < 0.01)
            elif si == 2:
                ang = float(np.linalg.norm(np_qrotvec(np_qmul(p['q0_ho'], np_qconj(q0[i])))))
                sat[i] = (f0_min[i] >= 0.08) and (np.linalg.norm(tip0[i] - p['tip0_ho']) < 0.005) and (ang < 0.15)
                abort[i] = (st[i] >= 120) and (f0_max[i] < 0.01)
            elif si == 3:
                sat[i] = f1_min[i] >= 0.11
                abort[i] = (st[i] >= 120) and (cur_bot[i] < 0.025) and (f1_max[i] < 0.01)
            elif si == 4:
                sat[i] = (f0_max[i] < 0.01) and (f1_min[i] >= 0.08) and (np.linalg.norm(tip0[i] - p['tip0_retreat']) < 0.012)
                abort[i] = (st[i] >= 120) and (f1_max[i] < 0.01)
            elif si == 5:
                hxy = float(np.linalg.norm(cur_hole[i, :2] - tgt[i, :2]))
                sat[i] = (f0_max[i] < 0.01) and (f1_min[i] >= 0.08) and (hxy < 0.0007) and (cur_bot[i] <= p['bot_release'] + 0.0010)
                abort[i] = (st[i] >= 120) and ((f1_max[i] < 0.01) or (f0_max[i] >= 0.01))
            elif si == 6:
                hxy = float(np.linalg.norm(cur_hole[i, :2] - tgt[i, :2]))
                sat[i] = (f0_max[i] < 0.01) and (f1_max[i] < 0.01) and (tip1[i, 2] >= self.latch_p1[i, 2] + 0.025)
                abort[i] = (st[i] >= 120) and ((f0_max[i] >= 0.01) or ((f1_max[i] < 0.01) and (cur_bot[i] < 0.020) and (hxy > 0.02)))
        return sat, abort


class SkillMacroVecEnv(VecEnv):
    """Semi-MDP macro-step VecEnv over discrete skills, interrupting cleanly on any termination."""

    def __init__(self, guarded_venv, executor, reward_fn, max_substeps=250, gamma_step=0.9995, eval_mode=False):
        self.guarded_venv = guarded_venv
        self.executor = executor
        self.reward_fn = reward_fn
        self.max_substeps = int(max_substeps)
        self.gamma_step = float(gamma_step)
        self.eval_mode = bool(eval_mode)
        self._last_obs_110 = None
        self._last_phi = None
        self._active_mask = np.ones(guarded_venv.num_envs, dtype=bool)
        self.rl_decisions = 0
        self.simulation_interactions = 0
        obs_space = Box(-np.inf, np.inf, (SKILL_OBS_DIM,), dtype=np.float32)
        act_space = Box(0, NUM_SKILLS - 1, (1,), dtype=np.int64)
        super().__init__(guarded_venv.num_envs, obs_space, act_space)

    @property
    def active_mask(self):
        return self._active_mask

    @active_mask.setter
    def active_mask(self, mask):
        self._active_mask = np.asarray(mask, dtype=bool).copy()
        if hasattr(self.guarded_venv, 'active_mask'):
            self.guarded_venv.active_mask = self._active_mask

    @property
    def interactions(self):
        return self.simulation_interactions

    def _score_phi(self, obs_110):
        if getattr(self.reward_fn, 'encoder', None) is None:
            return np.zeros(len(obs_110), dtype=np.float32)
        _, gated, _, _ = self.reward_fn.score_progress(obs_110)
        return np.asarray(gated, dtype=np.float32)

    def _build_obs(self, obs_110, phi=None):
        obs_110 = np.asarray(obs_110, dtype=np.float32)
        if phi is None:
            phi = self._score_phi(obs_110)
        state = extract_skill_state_21d(obs_110, self.executor.params, phi=phi)
        return state, phi

    def sync_from_obs(self, obs_110):
        self.executor.reset()
        self._last_obs_110 = np.asarray(obs_110, dtype=np.float32).copy()
        obs_96, phi = self._build_obs(self._last_obs_110)
        self._last_phi = phi
        return obs_96

    def reset(self):
        return self.sync_from_obs(self.guarded_venv.reset())

    def step_async(self, actions):
        self._pending_skills = np.asarray(actions, dtype=np.int64).reshape(self.num_envs)

    def _compute_macro_reward(self, start_phi, end_phi, success, failure, steps_taken):
        mode = self.reward_fn.mode
        if mode == 'none_bc_only':
            return np.zeros(self.num_envs, dtype=np.float32)
        if mode == 'sparse_outcome_matched':
            return (-0.001 * steps_taken + 20.0 * success - 10.0 * failure).astype(np.float32)
        shaping = 10.0 * (end_phi - start_phi)
        gap_cost = -0.001 * (1.0 - np.clip(end_phi, 0.0, 1.0)) * steps_taken
        if mode == 'unified_tcc_pure':
            return (shaping + gap_cost).astype(np.float32)
        if mode == 'unified_tcc_dense':
            return (shaping + gap_cost + 20.0 * success - 10.0 * failure).astype(np.float32)
        raise ValueError(f'unknown reward mode {mode}')

    def step_wait(self):
        skills = self._pending_skills
        self.rl_decisions += int(self._active_mask.sum()) if self.eval_mode else int(self.num_envs)
        start_phi = self._last_phi.copy()
        steps_taken = 0
        obs_110 = self._last_obs_110
        done = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]

        for _ in range(self.max_substeps):
            motor = self.executor.act(obs_110, skills)
            obs_110, _, step_done, step_infos = self.guarded_venv.step(motor)
            steps_taken += 1
            self.simulation_interactions += int(self._active_mask.sum()) if self.eval_mode else int(self.num_envs)
            done_arr = np.asarray(step_done, dtype=bool)
            trigger = (done_arr & self._active_mask) if self.eval_mode else done_arr
            if np.any(trigger):
                done = done_arr
                infos = step_infos
                break

        obs_110 = np.asarray(obs_110, dtype=np.float32)
        end_obs_110 = obs_110.copy()
        success = np.zeros(self.num_envs, dtype=np.float32)
        failure = np.zeros(self.num_envs, dtype=np.float32)
        done_ids = np.flatnonzero(done)
        for i in done_ids.tolist():
            info_i = infos[i]
            if 'terminal_observation' in info_i:
                end_obs_110[i] = np.asarray(info_i['terminal_observation'], dtype=np.float32)
            metrics = info_i.get('metrics', {})
            success[i] = 1.0 if metrics.get('success', False) else 0.0
            failure[i] = 1.0 if metrics.get('failure', False) else 0.0

        end_obs_96, end_phi = self._build_obs(end_obs_110)
        reset_obs_96, reset_phi = self._build_obs(obs_110)
        if len(done_ids):
            for i in done_ids.tolist():
                infos[i]['terminal_observation'] = end_obs_96[i].copy()
            self.executor.reset(done_ids)

        macro_discount = float(self.gamma_step ** steps_taken)
        for i in range(self.num_envs):
            infos[i]['macro_substeps'] = steps_taken
            infos[i]['macro_discount'] = macro_discount
        rewards = self._compute_macro_reward(start_phi, end_phi, success, failure, steps_taken)
        self._last_obs_110 = obs_110.copy()
        self._last_phi = np.where(done, reset_phi, end_phi).astype(np.float32)
        return reset_obs_96, rewards, done, infos

    def close(self):
        return self.guarded_venv.close()

    def get_attr(self, attr_name, indices=None):
        return self.guarded_venv.get_attr(attr_name, indices)

    def set_attr(self, attr_name, value, indices=None):
        return self.guarded_venv.set_attr(attr_name, value, indices)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return self.guarded_venv.env_method(method_name, *method_args, indices=indices, **method_kwargs)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return self.guarded_venv.env_is_wrapped(wrapper_class, indices)


class AsyncOptionEnv:
    """Asynchronous local-convergence semi-MDP option environment over demo-fitted skills."""

    def __init__(
        self,
        guarded_venv,
        executor,
        reward_fn,
        gamma_step=0.9997,
        gamma_opt=0.96,
        max_substeps_per_skill=SKILL_MAX_SUBSTEPS,
        need_hold_per_skill=SKILL_NEED_HOLD,
        eval_mode=False,
    ):
        self.guarded_venv = guarded_venv
        self.num_envs = int(guarded_venv.num_envs)
        self.executor = executor
        self.reward_fn = reward_fn
        self.gamma_step = float(gamma_step)
        self.gamma_opt = float(gamma_opt)
        self.max_substeps_arr = np.asarray(max_substeps_per_skill, dtype=np.int64)
        self.need_hold_arr = np.asarray(need_hold_per_skill, dtype=np.int64)
        self.eval_mode = bool(eval_mode)
        self._last_obs_110 = None
        self._cur_obs_21 = None
        self._cur_phi = None
        self.current_skill = np.full(self.num_envs, -1, dtype=np.int64)
        self.opt_steps = np.zeros(self.num_envs, dtype=np.int64)
        self.hold_cnt = np.zeros(self.num_envs, dtype=np.int64)
        self.needs_action = np.ones(self.num_envs, dtype=bool)
        self.opt_start_obs = np.zeros((self.num_envs, SKILL_STATE_DIM), dtype=np.float32)
        self.opt_start_phi = np.zeros(self.num_envs, dtype=np.float32)
        self._active_mask = np.ones(self.num_envs, dtype=bool)
        self.rl_decisions = 0
        self.simulation_interactions = 0

    @property
    def active_mask(self):
        return self._active_mask

    @active_mask.setter
    def active_mask(self, mask):
        self._active_mask = np.asarray(mask, dtype=bool).copy()
        if hasattr(self.guarded_venv, 'active_mask'):
            self.guarded_venv.active_mask = self._active_mask

    def _score_phi(self, obs_110):
        if getattr(self.reward_fn, 'encoder', None) is None:
            return np.zeros(len(obs_110), dtype=np.float32)
        _, gated, _, _ = self.reward_fn.score_progress(obs_110)
        return np.asarray(gated, dtype=np.float32)

    def _build_obs(self, obs_110, phi=None):
        obs_110 = np.asarray(obs_110, dtype=np.float32)
        if phi is None:
            phi = self._score_phi(obs_110)
        state = extract_skill_state_21d(obs_110, self.executor.params, phi=phi)
        return state, phi

    def sync_from_obs(self, obs_110):
        self.executor.reset()
        self._last_obs_110 = np.asarray(obs_110, dtype=np.float32).copy()
        self._cur_obs_21, self._cur_phi = self._build_obs(self._last_obs_110)
        self.current_skill[:] = -1
        self.opt_steps[:] = 0
        self.hold_cnt[:] = 0
        self.needs_action[:] = True
        return self._cur_obs_21.copy()

    def reset(self):
        return self.sync_from_obs(self.guarded_venv.reset())

    def _compute_option_reward(self, start_phi, end_phi, success, failure, steps_taken):
        mode = self.reward_fn.mode
        n = len(steps_taken)
        if mode == 'none_bc_only':
            return np.zeros(n, dtype=np.float32)
        if mode == 'sparse_outcome_matched':
            return (-0.15 + 20.0 * success - 2.0 * failure).astype(np.float32)
        shaping = 10.0 * (end_phi - start_phi)
        gap_cost = -0.15 * (1.0 - np.clip(end_phi, 0.0, 1.0))
        if mode == 'unified_tcc_pure':
            return (shaping + gap_cost).astype(np.float32)
        if mode == 'unified_tcc_dense':
            return (shaping + gap_cost + 20.0 * success - 2.0 * failure).astype(np.float32)
        raise ValueError(f'unknown reward mode {mode}')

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
                for j, i in enumerate(done_ids.tolist()):
                    if done_arr[i]:
                        info_i = step_infos[i]
                        if 'terminal_observation' in info_i:
                            end_obs_110[j] = np.asarray(info_i['terminal_observation'], dtype=np.float32)
                        metrics = info_i.get('metrics', {})
                        success[j] = 1.0 if metrics.get('success', False) else 0.0
                        failure[j] = 1.0 if metrics.get('failure', False) else 0.0
                        truncated[j] = bool(info_i.get('TimeLimit.truncated', False))
                end_obs_21, end_phi = self._build_obs(end_obs_110)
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
                    post_obs_21, post_phi = self._build_obs(obs_110[reset_ids])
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
