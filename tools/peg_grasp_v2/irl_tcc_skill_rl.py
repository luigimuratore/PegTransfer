"""Discrete-SAC and 0-RL-interaction BC-skill baseline over demo-fitted object-centric skills."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from irl_independent_features import INDICES_98
from irl_tcc_skill_library import (
    NUM_SKILLS,
    SKILL_OBS_DIM,
    extract_skill_state_21d,
    infer_demo_skill_labels,
)


def compute_demo_obs_norm(selected_episodes, skill_params, std_floor=0.02):
    """Compute stationary (mean, std) over 20D clean features from demos; channel 20 (phi) uses (0.5, 0.5)."""
    feats = []
    for ep in selected_episodes:
        seq = np.asarray(ep['full_sequence'], dtype=np.float32)
        feats.append(extract_skill_state_21d(seq, skill_params, phi=None)[:, :20])
    all_20 = np.concatenate(feats, axis=0)
    mean_20 = all_20.mean(axis=0).astype(np.float32)
    std_20 = np.maximum(all_20.std(axis=0), float(std_floor)).astype(np.float32)
    mean = np.concatenate((mean_20, np.array([0.5], dtype=np.float32)), axis=0)
    std = np.concatenate((std_20, np.array([0.5], dtype=np.float32)), axis=0)
    assert mean.shape == (SKILL_OBS_DIM,) and std.shape == (SKILL_OBS_DIM,)
    return mean, std


def _mlp(in_dim, out_dim, hidden=256):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


class DiscreteSkillActor(nn.Module):
    def __init__(self, obs_dim=SKILL_OBS_DIM, num_skills=NUM_SKILLS, hidden=128):
        super().__init__()
        self.net = _mlp(obs_dim, num_skills, hidden=hidden)

    def forward(self, obs_norm):
        return self.net(obs_norm)

    def dist(self, obs_norm):
        logits = self.forward(obs_norm)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        return probs, log_probs

    @torch.no_grad()
    def act_deterministic(self, obs_norm):
        return torch.argmax(self.forward(obs_norm), dim=-1)


class DiscreteSkillCritic(nn.Module):
    def __init__(self, obs_dim=SKILL_OBS_DIM, num_skills=NUM_SKILLS, hidden=128):
        super().__init__()
        self.q1 = _mlp(obs_dim, num_skills, hidden=hidden)
        self.q2 = _mlp(obs_dim, num_skills, hidden=hidden)

    def forward(self, obs_norm):
        return self.q1(obs_norm), self.q2(obs_norm)


class DiscreteSkillReplayBuffer:
    def __init__(self, capacity, obs_dim):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = np.empty((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.empty((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.empty((self.capacity,), dtype=np.int64)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.discounts = np.empty((self.capacity,), dtype=np.float32)
        self.terms = np.empty((self.capacity,), dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add_batch(self, obs, actions, rewards, next_obs, discounts, terms):
        n = len(obs)
        for i in range(n):
            idx = self.ptr
            self.obs[idx] = obs[i]
            self.next_obs[idx] = next_obs[i]
            self.actions[idx] = actions[i]
            self.rewards[idx] = rewards[i]
            self.discounts[idx] = discounts[i]
            self.terms[idx] = terms[i]
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng, device):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.actions[idx], device=device, dtype=torch.long),
            torch.as_tensor(self.rewards[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.next_obs[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.discounts[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.terms[idx], device=device, dtype=torch.float32),
        )


class SelfImitationBuffer:
    """Stores the agent's own completed online option episodes with Monte-Carlo returns for SIL."""

    def __init__(self, capacity, obs_dim):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = np.empty((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.empty((self.capacity,), dtype=np.int64)
        self.mc_returns = np.empty((self.capacity,), dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add_episode(self, obs_list, act_list, rew_list, gamma_opt=0.96, keep_mask=None):
        if not rew_list:
            return
        g = 0.0
        rets = np.empty(len(rew_list), dtype=np.float32)
        for t in range(len(rew_list) - 1, -1, -1):
            g = float(rew_list[t]) + float(gamma_opt) * g
            rets[t] = g
        for t in range(len(rew_list)):
            if keep_mask is not None and not bool(keep_mask[t]):
                continue
            idx = self.ptr
            self.obs[idx] = obs_list[t]
            self.actions[idx] = int(act_list[t])
            self.mc_returns[idx] = rets[t]
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng, device):
        vals = self.mc_returns[:self.size]
        pri = np.maximum(vals - vals.min() + 0.1, 0.1) ** 2
        probs = pri / pri.sum()
        idx = rng.choice(self.size, size=batch_size, replace=True, p=probs)
        return (
            torch.as_tensor(self.obs[idx], device=device, dtype=torch.float32),
            torch.as_tensor(self.actions[idx], device=device, dtype=torch.long),
            torch.as_tensor(self.mc_returns[idx], device=device, dtype=torch.float32),
        )


def _normalize_t(obs_t, mean_t, std_t):
    return torch.clamp((obs_t - mean_t) / std_t, -10.0, 10.0)


def train_bc_skill_classifier(
    selected_episodes,
    skill_params,
    obs_mean,
    obs_std,
    reward_fn=None,
    epochs=40,
    batch_size=512,
    lr=3e-4,
    seed=0,
    device='cpu',
):
    """Train discrete skill policy purely from offline demo labels (0 RL interactions, 0 checkpoint14 weights)."""
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    xs, ys = [], []
    for ep in selected_episodes:
        seq = np.asarray(ep['full_sequence'], dtype=np.float32)
        obs_src = seq[:-1]
        if reward_fn is not None and getattr(reward_fn, 'encoder', None) is not None and obs_src.shape[1] == 110:
            _, phi, _, _ = reward_fn.score_progress(obs_src)
        else:
            phi = None
        xs.append(extract_skill_state_21d(obs_src, skill_params, phi=phi))
        ys.append(infer_demo_skill_labels(obs_src, skill_params))

    x_all = np.concatenate(xs, axis=0).astype(np.float32)
    y_all = np.concatenate(ys, axis=0).astype(np.int64)
    counts = np.bincount(y_all, minlength=NUM_SKILLS).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1.0), 1.0)
    weights = np.clip(weights / weights.mean(), 0.25, 4.0).astype(np.float32)

    actor = DiscreteSkillActor(SKILL_OBS_DIM, NUM_SKILLS, hidden=128).to(device)
    mean_t = torch.as_tensor(obs_mean, device=device, dtype=torch.float32)
    std_t = torch.as_tensor(obs_std, device=device, dtype=torch.float32)
    class_w = torch.as_tensor(weights, device=device, dtype=torch.float32)
    opt = torch.optim.Adam(actor.parameters(), lr=lr, weight_decay=1e-4)

    n = len(x_all)
    last_loss = 0.0
    last_acc = 0.0
    for _ in range(int(epochs)):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = perm[start:start + batch_size]
            xb = _normalize_t(torch.as_tensor(x_all[b], device=device), mean_t, std_t)
            yb = torch.as_tensor(y_all[b], device=device, dtype=torch.long)
            logits = actor(xb)
            loss = F.cross_entropy(logits, yb, weight=class_w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())
            last_acc = float((logits.argmax(dim=-1) == yb).float().mean().item())

    return actor, dict(
        mode='bc_only',
        rl_interactions=0,
        rl_decisions=0,
        demo_frames=int(n),
        class_counts={int(i): int(c) for i, c in enumerate(counts)},
        final_loss=last_loss,
        final_acc=last_acc,
    )


def train_discrete_sac_skills(
    macro_env,
    obs_mean,
    obs_std,
    total_sim_steps=240000,
    seed=0,
    lr=1e-3,
    tau=0.02,
    batch_size=64,
    updates_per_transition=6,
    learning_starts_transitions=120,
    target_entropy_ratio=0.12,
    gamma_opt=0.96,
    sil_weight=0.5,
    hidden=128,
    buffer_capacity=60000,
    device='cpu',
):
    """Train a Discrete-SAC + SIL policy from random weights using asynchronous semi-MDP options."""
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    actor = DiscreteSkillActor(SKILL_OBS_DIM, NUM_SKILLS, hidden=int(hidden)).to(device)
    critic = DiscreteSkillCritic(SKILL_OBS_DIM, NUM_SKILLS, hidden=int(hidden)).to(device)
    target_critic = copy.deepcopy(critic).to(device)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    log_alpha = torch.tensor(np.log(0.20), device=device, dtype=torch.float32, requires_grad=True)
    target_entropy = float(target_entropy_ratio * np.log(NUM_SKILLS))

    actor_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)
    alpha_opt = torch.optim.Adam([log_alpha], lr=3e-4)

    mean_t = torch.as_tensor(obs_mean, device=device, dtype=torch.float32)
    std_t = torch.as_tensor(obs_std, device=device, dtype=torch.float32)
    buf = DiscreteSkillReplayBuffer(buffer_capacity, SKILL_OBS_DIM)
    sil_buf = SelfImitationBuffer(buffer_capacity, SKILL_OBS_DIM)
    ep_traj = [[] for _ in range(macro_env.num_envs)]

    macro_env.reset()
    completed_episodes = []
    history = []
    next_log_step = 24000
    total_updates = 0
    window_skills = np.zeros(NUM_SKILLS, dtype=np.int64)
    window_max_phi = 0.0

    def select_fn(obs_batch):
        if buf.size < learning_starts_transitions:
            return rng.integers(0, NUM_SKILLS, size=len(obs_batch), dtype=np.int64)
        with torch.no_grad():
            obs_n = _normalize_t(torch.as_tensor(obs_batch, device=device, dtype=torch.float32), mean_t, std_t)
            probs, _ = actor.dist(obs_n)
            return torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().numpy()

    while macro_env.simulation_interactions < int(total_sim_steps):
        transitions = macro_env.step_until_option_done(select_fn)
        if transitions:
            obs_b = np.stack([tr['obs'] for tr in transitions], axis=0)
            act_b = np.asarray([tr['action'] for tr in transitions], dtype=np.int64)
            rew_b = np.asarray([tr['reward'] for tr in transitions], dtype=np.float32)
            nxt_b = np.stack([tr['next_obs'] for tr in transitions], axis=0)
            disc_b = np.asarray([tr['discount'] for tr in transitions], dtype=np.float32)
            term_b = np.asarray([tr['term'] for tr in transitions], dtype=np.float32)
            buf.add_batch(obs_b, act_b, rew_b, nxt_b, disc_b, term_b)
            window_skills += np.bincount(act_b, minlength=NUM_SKILLS)
            window_max_phi = max(window_max_phi, float(np.max(nxt_b[:, -1])))
            for tr in transitions:
                eid = int(tr['env_id'])
                ep_traj[eid].append((
                    tr['obs'],
                    tr['action'],
                    tr['reward'],
                    tr['next_obs'],
                    bool(tr['aborted']),
                    bool(tr['timed_out']),
                    bool(tr['done']),
                ))
                if tr['done']:
                    ep = ep_traj[eid]
                    keep_mask = [
                        (not ab)
                        and (not to)
                        and (dn or float(np.linalg.norm(nx[:20] - ob[:20])) > 0.05)
                        and (float(nx[20] - ob[20]) >= -0.02)
                        for ob, _, _, nx, ab, to, dn in ep
                    ]
                    sil_buf.add_episode(
                        [x[0] for x in ep],
                        [x[1] for x in ep],
                        [x[2] for x in ep],
                        gamma_opt=gamma_opt,
                        keep_mask=keep_mask,
                    )
                    ep_traj[eid] = []
                    if 'metrics' in tr['info']:
                        m = dict(tr['info']['metrics'])
                        m['sim_interactions'] = int(macro_env.simulation_interactions)
                        m['rl_decisions'] = int(macro_env.rl_decisions)
                        completed_episodes.append(m)

        if buf.size >= max(learning_starts_transitions, batch_size) and transitions:
            n_updates = int(updates_per_transition) * len(transitions)
            for _ in range(n_updates):
                s, a, r, sn, g, t = buf.sample(batch_size, rng, device)
                sn_norm = _normalize_t(sn, mean_t, std_t)
                s_norm = _normalize_t(s, mean_t, std_t)

                with torch.no_grad():
                    next_probs, next_logp = actor.dist(sn_norm)
                    tq1, tq2 = target_critic(sn_norm)
                    min_tq = torch.minimum(tq1, tq2)
                    alpha = log_alpha.exp().clamp(1e-4, 2.0)
                    v_next = (next_probs * (min_tq - alpha * next_logp)).sum(dim=-1)
                    y = r + (1.0 - t) * g * v_next

                q1, q2 = critic(s_norm)
                q1_a = q1.gather(1, a.unsqueeze(-1)).squeeze(-1)
                q2_a = q2.gather(1, a.unsqueeze(-1)).squeeze(-1)
                critic_loss = F.mse_loss(q1_a, y) + F.mse_loss(q2_a, y)
                critic_opt.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
                critic_opt.step()

                probs, logp = actor.dist(s_norm)
                with torch.no_grad():
                    aq1, aq2 = critic(s_norm)
                    min_aq = torch.minimum(aq1, aq2)
                    alpha_det = log_alpha.exp().clamp(1e-4, 2.0).detach()
                actor_loss = (probs * (alpha_det * logp - min_aq)).sum(dim=-1).mean()
                actor_opt.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                actor_opt.step()

                entropy = -(probs.detach() * logp.detach()).sum(dim=-1).mean()
                alpha_loss = log_alpha * (entropy - target_entropy)
                alpha_opt.zero_grad()
                alpha_loss.backward()
                alpha_opt.step()
                with torch.no_grad():
                    log_alpha.clamp_(float(np.log(0.02)), 0.7)

                if float(sil_weight) > 0.0 and sil_buf.size >= batch_size:
                    s_sil, a_sil, g_sil = sil_buf.sample(batch_size, rng, device)
                    s_sil_n = _normalize_t(s_sil, mean_t, std_t)
                    probs_s, logp_s = actor.dist(s_sil_n)
                    q1_s, q2_s = critic(s_sil_n)
                    with torch.no_grad():
                        v_s = (probs_s * torch.minimum(q1_s, q2_s)).sum(dim=-1)
                        adv = torch.clamp(g_sil - v_s, min=0.0, max=25.0)
                    sil_a_loss = float(sil_weight) * (-logp_s.gather(1, a_sil.unsqueeze(-1)).squeeze(-1) * adv).mean()
                    actor_opt.zero_grad()
                    sil_a_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                    actor_opt.step()

                    q1_sa = q1_s.gather(1, a_sil.unsqueeze(-1)).squeeze(-1)
                    q2_sa = q2_s.gather(1, a_sil.unsqueeze(-1)).squeeze(-1)
                    sil_c_loss = 0.5 * float(sil_weight) * (
                        torch.clamp(g_sil - q1_sa, min=0.0).pow(2)
                        + torch.clamp(g_sil - q2_sa, min=0.0).pow(2)
                    ).mean()
                    critic_opt.zero_grad()
                    sil_c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
                    critic_opt.step()

                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.data.mul_(1.0 - tau).add_(tau * p.data)
                total_updates += 1

        if macro_env.simulation_interactions >= next_log_step or macro_env.simulation_interactions >= int(total_sim_steps):
            recent = completed_episodes[-24:]
            succ_rate = float(np.mean([e['success'] for e in recent])) if recent else 0.0
            fail_rate = float(np.mean([e['failure'] for e in recent])) if recent else 0.0
            mean_len = float(np.mean([e['length'] for e in recent])) if recent else 0.0
            flag_counts = [
                int(sum(bool(e.get(k, False)) for e in recent))
                for k in ('grasp_psm1', 'lift_stable', 'grasp_psm2', 'handover')
            ]
            row = dict(
                sim_interactions=int(macro_env.simulation_interactions),
                rl_decisions=int(macro_env.rl_decisions),
                gradient_updates=int(total_updates),
                episodes_finished=len(completed_episodes),
                recent_success_rate=succ_rate,
                recent_failure_rate=fail_rate,
                recent_mean_length=mean_len,
                recent_flags=flag_counts,
                alpha=float(log_alpha.exp().item()),
                max_phi=float(window_max_phi),
                skill_hist=window_skills.tolist(),
            )
            history.append(row)
            print(
                f'[skill-sac] sim={row["sim_interactions"]} dec={row["rl_decisions"]} '
                f'eps={row["episodes_finished"]} recent_succ={succ_rate:.2f} '
                f'recent_fail={fail_rate:.2f} flags={flag_counts} alpha={row["alpha"]:.4f} '
                f'max_phi={row["max_phi"]:.3f} skills={row["skill_hist"]}',
                flush=True,
            )
            window_skills[:] = 0
            window_max_phi = 0.0
            next_log_step += 24000

    return actor, critic, dict(
        mode='rl_from_scratch',
        reward_mode=macro_env.reward_fn.mode,
        sim_interactions=int(macro_env.simulation_interactions),
        rl_decisions=int(macro_env.rl_decisions),
        gradient_updates=int(total_updates),
        completed_episodes=completed_episodes,
        history=history,
    )
