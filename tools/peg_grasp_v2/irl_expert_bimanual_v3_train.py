#!/usr/bin/env python3
"""Stage-3 v3 Bimanual RL Adaptation Trainer (trained strictly on dev split 98507; zero test tuning).

Warm-starts the Discrete Skill Actor from archived Stage-3 v2 (`real_dvrk_visual_tcc_expert_safe_v2_20261218_01`)
while keeping:
  - Frozen Real-dVRK Visual XIRL/TCC progress reward (monotonic-phi)
  - Frozen Stage-3 v2 4D Phase-Aware Expert-Safe Modulator (gentle grip ~0.26N + smooth filter + ramp)
  - Active `BimanualPhaseAwareSkillExecutor` in the environment loop!

Trains the discrete skill selector via warm-started Discrete SAC + filtered SIL2 (with critic-only warmup)
so the actor adapts cleanly to the bimanual `prox_t1p` observation distribution without losing zero-shot
generalization or safety. Never modifies locked SIL2 files or existing checkpoints.
"""
import argparse
import builtins
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_expert_bimanual_v3 import BimanualPhaseAwareSkillExecutor
from irl_expert_safety_finetune_v2 import (
    MOD_DIM,
    SurgicalV2OptionEnv,
    load_v2_checkpoint,
)
from irl_independent_experiment import REFERENCE, REPLAY, invoke_frozen_replay, set_flag_values, sha
from irl_real_visual_tcc_experiment import PerEnvCameraGrabber, ProbeFinished, RealVisualTCCEnsemble
from irl_tcc_skill_library import NUM_SKILLS, SKILL_OBS_DIM
from irl_tcc_skill_rl import DiscreteSkillCritic, DiscreteSkillReplayBuffer, SelfImitationBuffer


def _norm_t(x, mean_t, std_t):
    return torch.clamp((x - mean_t) / std_t, -10.0, 10.0)


def train_bimanual_discrete_actor(
    macro_env,
    actor,
    mod_actor,
    obs_mean,
    obs_std,
    total_sim_steps=120000,
    seed=98831,
    critic_warmup=150,
    actor_lr=1.5e-4,
    critic_lr=4e-4,
    sil_weight=0.50,
    device='cuda:0',
):
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    mean_t = torch.as_tensor(obs_mean, device=device, dtype=torch.float32)
    std_t = torch.as_tensor(obs_std, device=device, dtype=torch.float32)

    mod_actor.eval()
    for p in mod_actor.parameters():
        p.requires_grad_(False)

    actor.train()
    critic = DiscreteSkillCritic(SKILL_OBS_DIM, NUM_SKILLS, hidden=128).to(device)
    target_critic = copy.deepcopy(critic).to(device)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    opt_actor = torch.optim.Adam(actor.parameters(), lr=float(actor_lr))
    opt_critic = torch.optim.Adam(critic.parameters(), lr=float(critic_lr))
    log_alpha = torch.tensor(np.log(0.05), device=device, dtype=torch.float32, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=2e-4)
    target_entropy = 0.25 * float(np.log(NUM_SKILLS))

    buf = DiscreteSkillReplayBuffer(30000, SKILL_OBS_DIM)
    sil_buf = SelfImitationBuffer(12000, SKILL_OBS_DIM)
    n_envs = macro_env.num_envs
    ep_obs = [[] for _ in range(n_envs)]
    ep_act = [[] for _ in range(n_envs)]
    ep_rew = [[] for _ in range(n_envs)]
    ep_keep = [[] for _ in range(n_envs)]
    completed = []
    updates_done = 0
    actor_updates = 0
    tau = 0.005
    gamma_opt = float(macro_env.gamma_opt)

    macro_env.reset()
    t0 = time.monotonic()
    last_log = t0

    def select_fn(obs_batch):
        with torch.no_grad():
            on = _norm_t(torch.as_tensor(obs_batch, device=device, dtype=torch.float32), mean_t, std_t)
            if updates_done < critic_warmup:
                # Mostly follow warm-started actor with light exploration so critic learns true bimanual values
                probs, _ = actor.dist(on)
                eps_rand = 0.12
                probs = (1.0 - eps_rand) * probs + eps_rand / float(NUM_SKILLS)
                sk = torch.distributions.Categorical(probs=probs).sample()
            else:
                probs, _ = actor.dist(on)
                sk = torch.distributions.Categorical(probs=probs).sample()
            raw_mod = mod_actor.act_deterministic(on, sk).cpu().numpy().astype(np.float32)
            return sk.cpu().numpy(), raw_mod

    while macro_env.simulation_interactions < int(total_sim_steps):
        trs = macro_env.step_until_option_done_v2(select_fn)
        for tr in trs:
            i = int(tr['env_id'])
            # Reward = base visual XIRL + terminal reward (from SurgicalV2OptionEnv) + mild briskness bonus
            r_val = float(tr['base_reward'])
            buf.add_batch(
                [tr['obs']], [int(tr['skill'])], [r_val],
                [tr['next_obs']], [float(tr['discount'])], [float(tr['term'])],
            )
            ep_obs[i].append(tr['obs'])
            ep_act[i].append(int(tr['skill']))
            ep_rew[i].append(r_val)
            ep_keep[i].append(True)
            if tr['done']:
                m = dict(tr['info'].get('metrics', {}))
                succ = bool(m.get('success', False))
                fail = bool(m.get('failure', False))
                if succ:
                    sil_buf.add_episode(ep_obs[i], ep_act[i], ep_rew[i], gamma_opt=gamma_opt, keep_mask=ep_keep[i])
                completed.append(dict(
                    success=succ,
                    failure=fail,
                    timeout=bool(m.get('timeout', False)),
                    length=int(m.get('length', 0)),
                    peak_force_n=float(m.get('peak_force_n', 0.0)),
                    sim_interactions=int(macro_env.simulation_interactions),
                ))
                ep_obs[i].clear()
                ep_act[i].clear()
                ep_rew[i].clear()
                ep_keep[i].clear()

        if buf.size >= 64 and trs:
            for _ in range(2 * len(trs)):
                obs_b, act_b, rew_b, nx_b, disc_b, term_b = buf.sample(64, rng, device)
                obs_n = _norm_t(obs_b, mean_t, std_t)
                nx_n = _norm_t(nx_b, mean_t, std_t)
                alpha = log_alpha.exp().detach().clamp(0.01, 0.5)

                with torch.no_grad():
                    nx_probs, nx_logp = actor.dist(nx_n)
                    tq1, tq2 = target_critic(nx_n)
                    tq = torch.minimum(tq1, tq2)
                    v_next = (nx_probs * (tq - alpha * nx_logp)).sum(dim=-1)
                    y = rew_b + (1.0 - term_b) * disc_b * v_next

                q1, q2 = critic(obs_n)
                c_loss = F.mse_loss(q1.gather(1, act_b[:, None]).squeeze(1), y) + F.mse_loss(q2.gather(1, act_b[:, None]).squeeze(1), y)
                if sil_buf.size >= 32 and sil_weight > 0:
                    so, sa, sr = sil_buf.sample(32, rng, device)
                    so_n = _norm_t(so, mean_t, std_t)
                    sq1, sq2 = critic(so_n)
                    sq_a = torch.minimum(sq1.gather(1, sa[:, None]).squeeze(1), sq2.gather(1, sa[:, None]).squeeze(1))
                    adv = torch.clamp(sr - sq_a, min=0.0)
                    c_loss = c_loss + 0.5 * float(sil_weight) * (adv ** 2).mean()

                opt_critic.zero_grad(set_to_none=True)
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
                opt_critic.step()
                updates_done += 1

                if updates_done > int(critic_warmup):
                    probs, logp = actor.dist(obs_n)
                    with torch.no_grad():
                        aq1, aq2 = critic(obs_n)
                        aq = torch.minimum(aq1, aq2)
                    a_loss = (probs * (alpha * logp - aq)).sum(dim=-1).mean()
                    if sil_buf.size >= 32 and sil_weight > 0:
                        so, sa, sr = sil_buf.sample(32, rng, device)
                        so_n = _norm_t(so, mean_t, std_t)
                        s_probs, s_logp = actor.dist(so_n)
                        with torch.no_grad():
                            sq1, sq2 = critic(so_n)
                            sv = (s_probs * torch.minimum(sq1, sq2)).sum(dim=-1)
                            s_adv = torch.clamp(sr - sv, min=0.0, max=20.0)
                        a_loss = a_loss - float(sil_weight) * (s_logp.gather(1, sa[:, None]).squeeze(1) * s_adv).mean()

                    opt_actor.zero_grad(set_to_none=True)
                    a_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                    opt_actor.step()
                    actor_updates += 1

                    ent = -(probs.detach() * logp.detach()).sum(dim=-1).mean()
                    alpha_loss = -(log_alpha * (target_entropy - ent)).mean()
                    opt_alpha.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    opt_alpha.step()
                    with torch.no_grad():
                        log_alpha.clamp_(np.log(0.01), np.log(0.5))

                with torch.no_grad():
                    for p_c, p_t in zip(critic.parameters(), target_critic.parameters()):
                        p_t.data.mul_(1.0 - tau).add_(p_c.data, alpha=tau)

        now = time.monotonic()
        if now - last_log >= 30.0:
            last_log = now
            n_done = len(completed)
            n_succ = sum(1 for e in completed if e['success'])
            n_fail = sum(1 for e in completed if e['failure'])
            rec = completed[-24:]
            r_succ = sum(1 for e in rec if e['success'])
            print(
                f"[Bimanual-v3 Train] steps={macro_env.simulation_interactions}/{total_sim_steps} "
                f"upd={updates_done} (actor={actor_updates}) buf={buf.size} sil={sil_buf.size} "
                f"eps={n_succ}/{n_done} (fail={n_fail}, recent={r_succ}/{len(rec)}) wall={now - t0:.0f}s",
                flush=True,
            )

    actor.eval()
    return actor, dict(
        total_sim_steps=int(macro_env.simulation_interactions),
        updates=int(updates_done),
        actor_updates=int(actor_updates),
        replay_size=int(buf.size),
        sil_size=int(sil_buf.size),
        train_episodes=len(completed),
        train_success=sum(1 for e in completed if e['success']),
        train_failures=sum(1 for e in completed if e['failure']),
        train_wall_s=round(time.monotonic() - t0, 2),
        completed_episodes=completed,
    )


def save_v3_checkpoint(ckpt_dir, base_v2_ckpt, actor, expert_profile_path, config, source_files):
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
        'stage': 'stage3_v3_bimanual_phase_aware_expert_safety',
        'obs_dim': SKILL_OBS_DIM,
        'num_skills': NUM_SKILLS,
        'hidden_dim': 128,
        'mod_dim': MOD_DIM,
        'mod_hidden_dim': 64,
        'bimanual_overlap_enabled': True,
        'actor_state_dict': {k: v.detach().cpu() for k, v in actor.state_dict().items()},
        'mod_actor_state_dict': {k: v.detach().cpu() for k, v in base_v2_ckpt['mod_actor'].state_dict().items()},
        'obs_mean': base_v2_ckpt['obs_mean'],
        'obs_std': base_v2_ckpt['obs_std'],
        'skill_params': base_v2_ckpt['skill_params'],
        'reward_mode': base_v2_ckpt['reward_mode'],
        'gamma_step': base_v2_ckpt['gamma_step'],
        'scoring_mode': base_v2_ckpt['scoring_mode'],
        'monotonic_phi': base_v2_ckpt['monotonic_phi'],
    }
    policy_path = ckpt_dir / 'policy.pt'
    torch.save(payload, policy_path)
    cfg_path = ckpt_dir / 'config.json'
    cfg_path.write_text(json.dumps(config, indent=2, allow_nan=False) + '\n')
    manifest = dict(
        checkpoint_name=ckpt_dir.name,
        stage='stage3_v3_bimanual_phase_aware_expert_safety',
        bimanual_overlap_enabled=True,
        policy_file=str(policy_path),
        policy_sha256=sha(policy_path),
        config_file=str(cfg_path),
        config_sha256=sha(cfg_path),
        parent_v2_policy_sha256=base_v2_ckpt['manifest']['policy_sha256'],
        real_visual_tcc_bundle=str(base_v2_ckpt['real_visual_tcc_bundle']),
        real_visual_tcc_bundle_sha256=base_v2_ckpt['manifest']['real_visual_tcc_bundle_sha256'],
        expert_profile_path=str(Path(expert_profile_path).resolve()),
        expert_profile_sha256=sha(Path(expert_profile_path).resolve()),
        source_hashes=source_hashes,
        bc_policy_in_loop=False,
        teacher_at_inference=False,
    )
    (ckpt_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-v2-checkpoint', type=Path, required=True)
    p.add_argument('--expert-profile', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--save-checkpoint-dir', type=Path, required=True)
    p.add_argument('--interactions', type=int, default=120000)
    p.add_argument('--train-seed', type=int, default=98507)
    p.add_argument('--rl-seed', type=int, default=98831)
    p.add_argument('--num-envs', type=int, default=12)
    p.add_argument('--train-max-steps', type=int, default=7500)
    a = p.parse_args()

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    expert_profile = json.loads(a.expert_profile.read_text())
    base_v2 = load_v2_checkpoint(a.base_v2_checkpoint, device='cuda:0')

    source_files = [
        Path(__file__).resolve(),
        Path(__file__).with_name('irl_expert_bimanual_v3.py').resolve(),
        Path(__file__).with_name('irl_expert_safety_finetune_v2.py').resolve(),
        Path(__file__).with_name('irl_expert_safety_metrics.py').resolve(),
        Path(__file__).with_name('irl_real_visual_tcc_experiment.py').resolve(),
        Path(__file__).with_name('irl_real_visual_tcc.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_library.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_rl.py').resolve(),
    ]

    args = json.loads(REFERENCE.read_text())[3:]
    for flag, val in (
        ('--seed', a.train_seed),
        ('--episodes', a.num_envs),
        ('--num_envs', a.num_envs),
        ('--episode_steps', a.train_max_steps),
        ('--output', a.output / 'runtime'),
    ):
        if flag in args:
            args[args.index(flag) + 1] = str(val)
        else:
            args.extend([flag, str(val)])
    if '--diagnostic_events' in args:
        args.remove('--diagnostic_events')

    original_import = builtins.__import__
    vec_holder = [None]
    hooked = [False]
    launcher_hooked = [False]

    def run_train(vec):
        def stop_clean():
            main_module = sys.modules['autonomy_main']
            write_original = main_module.write
            def distinguish(path, value):
                if Path(path).name == 'error.json' and value.get('type') == 'ProbeFinished':
                    write_original(Path(path).with_name('probe_controlled_stop.json'), dict(reason='stage3_v3_bimanual_train complete; BC skipped'))
                else:
                    write_original(path, value)
            main_module.write = distinguish
            raise ProbeFinished('stage3_v3_bimanual_train finished')

        from autonomy_gripper_guard import GripperLoadGuard
        from autonomy_release_guard import SupportedReleaseGuard
        from autonomy_secure_release import SecureReleaseInterlock

        visual_tcc = RealVisualTCCEnsemble(base_v2['real_visual_tcc_bundle'], device='cuda:0', scoring_mode=base_v2['scoring_mode'])
        cam = PerEnvCameraGrabber(vec.env, width=640, height=360, settle_renders=2, crop_box=visual_tcc.isaac_crop)
        try:
            guarded = AssistedActionVecEnv(
                vec,
                SupportedReleaseGuard(a.num_envs, vec.device),
                SecureReleaseInterlock(a.num_envs, vec.device, vec.profile),
                GripperLoadGuard(a.num_envs, vec.device),
            )
            vec.reset_rng.manual_seed(a.train_seed)
            vec.pair_cursor = 0
            exec_tr = BimanualPhaseAwareSkillExecutor(base_v2['skill_params'], a.num_envs, bimanual_enabled=True)
            tr_env = SurgicalV2OptionEnv(
                guarded, exec_tr, visual_tcc, cam, expert_profile,
                reward_mode=base_v2['reward_mode'], gamma_step=base_v2['gamma_step'],
                eval_mode=False, monotonic_phi=base_v2['monotonic_phi'], force_safe_n=0.31, record_traces=False,
            )
            actor, train_info = train_bimanual_discrete_actor(
                tr_env, base_v2['actor'], base_v2['mod_actor'],
                base_v2['obs_mean'], base_v2['obs_std'],
                total_sim_steps=a.interactions, seed=a.rl_seed, device='cuda:0',
            )
            cfg = dict(
                stage='stage3_v3_bimanual_phase_aware_expert_safety',
                parent_v2_checkpoint=str(a.base_v2_checkpoint.resolve()),
                train_split_seed=a.train_seed,
                rl_seed=a.rl_seed,
                interactions=a.interactions,
                train_max_steps=a.train_max_steps,
                bimanual_overlap_enabled=True,
                train_episodes=train_info['train_episodes'],
                train_success=train_info['train_success'],
                train_failures=train_info['train_failures'],
                train_wall_s=train_info['train_wall_s'],
            )
            manifest = save_v3_checkpoint(a.save_checkpoint_dir, base_v2, actor, a.expert_profile, cfg, source_files)
            (a.output / 'saved_checkpoint_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
            (a.output / 'training.json').write_text(json.dumps(
                {k: v for k, v in train_info.items() if k != 'completed_episodes'}, indent=2
            ) + '\n')
            print('Archived Stage-3 v3 Bimanual checkpoint ->', a.save_checkpoint_dir, 'SHA256:', manifest['policy_sha256'], flush=True)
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
                run_train(vec_holder[0])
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
