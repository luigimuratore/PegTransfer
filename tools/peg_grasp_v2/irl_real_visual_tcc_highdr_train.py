#!/usr/bin/env python3
"""Warm-start High-DR Multi-Configuration Real-dVRK Visual XIRL/TCC training across reachable pegboard posts.

Strictly preserves locked SIL2 files and existing checkpoints.
Trains Discrete SAC + filtered SIL (with critic-only warmup to prevent warm-start forgetting) across
verified physically reachable start/target posts with stronger XY & yaw domain randomization.
"""
import argparse
import builtins
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from irl_assisted_action_wrapper import AssistedActionVecEnv
from irl_independent_experiment import REFERENCE, REPLAY, invoke_frozen_replay, set_flag_values, sha
from irl_real_visual_tcc_experiment import (
    PerEnvCameraGrabber,
    ProbeFinished,
    RealVisualTCCEnsemble,
    VisualAsyncOptionEnv,
    load_real_visual_checkpoint,
    save_real_visual_checkpoint,
)
from irl_tcc_skill_library import NUM_SKILLS, SKILL_NAMES, SKILL_OBS_DIM, TCCDemoSkillExecutor
from irl_tcc_skill_rl import (
    DiscreteSkillActor,
    DiscreteSkillCritic,
    DiscreteSkillReplayBuffer,
    SelfImitationBuffer,
    _normalize_t,
)


def finetune_discrete_sac_highdr(
    async_env,
    init_actor,
    obs_mean,
    obs_std,
    total_sim_steps=240000,
    seed=98851,
    batch_size=128,
    updates_per_transition=4,
    learning_starts_transitions=160,
    critic_warmup_updates=200,
    lr_critic=3e-4,
    lr_actor=1.5e-4,
    tau=0.008,
    gamma_opt=0.96,
    target_entropy_ratio=0.16,
    sil_weight=0.6,
    sil_batch_size=64,
    hidden=128,
    device='cuda:0',
):
    """Warm-started Discrete SAC + SIL over multi-config high-DR rollouts with critic-only warmup."""
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    mean_t = torch.as_tensor(obs_mean, device=device, dtype=torch.float32)
    std_t = torch.as_tensor(obs_std, device=device, dtype=torch.float32)

    actor = copy.deepcopy(init_actor).to(device)
    actor.train()
    critic = DiscreteSkillCritic(SKILL_OBS_DIM, NUM_SKILLS, hidden=hidden).to(device)
    target_critic = copy.deepcopy(critic).to(device)
    target_critic.eval()

    opt_actor = torch.optim.Adam(actor.parameters(), lr=lr_actor)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=lr_critic)
    target_entropy = float(target_entropy_ratio) * float(np.log(NUM_SKILLS))
    log_alpha = torch.tensor(np.log(0.10), device=device, dtype=torch.float32, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=3e-4)

    buf = DiscreteSkillReplayBuffer(capacity=100000, obs_dim=SKILL_OBS_DIM)
    sil_buf = SelfImitationBuffer(capacity=50000, obs_dim=SKILL_OBS_DIM)

    n = async_env.num_envs
    ep_obs = [[] for _ in range(n)]
    ep_act = [[] for _ in range(n)]
    ep_rew = [[] for _ in range(n)]
    ep_keep = [[] for _ in range(n)]

    async_env.reset()
    venv_ref = async_env.guarded_venv.venv
    cur_pairs = [
        f"{r['source']}->{r['target']}" if isinstance(r, dict) else '?->?'
        for r in venv_ref.reset_records
    ]
    updates_done = 0
    actor_updates_done = 0
    completed_eps = []
    skill_counts = np.zeros(NUM_SKILLS, dtype=np.int64)
    per_pair_stats = {}

    def select_action(obs_batch):
        with torch.no_grad():
            obs_t = _normalize_t(torch.as_tensor(obs_batch, device=device, dtype=torch.float32), mean_t, std_t)
            probs, _ = actor.dist(obs_t)
            # Mild exploration floor during early buffer fill so all 20 configs are well-covered
            if buf.size < learning_starts_transitions:
                probs = 0.85 * probs + 0.15 / float(NUM_SKILLS)
            else:
                probs = 0.96 * probs + 0.04 / float(NUM_SKILLS)
            probs = probs / probs.sum(dim=-1, keepdim=True)
            acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
            return acts.cpu().numpy()

    t_start = time.monotonic()
    last_log = t_start

    while async_env.simulation_interactions < int(total_sim_steps):
        transitions = async_env.step_until_option_done(select_action)
        for tr in transitions:
            i = tr['env_id']
            act = int(tr['action'])
            skill_counts[act] += 1
            ob = tr['obs']
            nx = tr['next_obs']
            rw = float(tr['reward'])
            dn = bool(tr['done'])
            term = float(tr['term'])
            disc = float(tr['discount'])

            buf.add_batch(
                ob[None, :], np.array([act], dtype=np.int64), np.array([rw], dtype=np.float32),
                nx[None, :], np.array([disc], dtype=np.float32), np.array([term], dtype=np.float32),
            )
            ep_obs[i].append(ob)
            ep_act[i].append(act)
            ep_rew[i].append(rw)
            ep_keep[i].append(bool(float(nx[20]) - float(ob[20]) >= -0.02))

            if dn:
                metrics = tr['info'].get('metrics', {})
                pair_str = cur_pairs[i]
                next_rec = venv_ref.reset_records[i]
                cur_pairs[i] = f"{next_rec['source']}->{next_rec['target']}" if isinstance(next_rec, dict) else '?->?'
                succ = bool(metrics.get('success', False))
                fail = bool(metrics.get('failure', False))
                if succ:
                    sil_buf.add_episode(ep_obs[i], ep_act[i], ep_rew[i], gamma_opt=gamma_opt, keep_mask=ep_keep[i])
                ps = per_pair_stats.setdefault(pair_str, [0, 0, 0])
                ps[1] += 1
                if succ:
                    ps[0] += 1
                if fail:
                    ps[2] += 1
                completed_eps.append(dict(
                    pair=pair_str,
                    success=succ,
                    failure=fail,
                    timeout=bool(metrics.get('timeout', False)),
                    length=int(metrics.get('length', 0)),
                    peak_force_n=float(metrics.get('peak_force_n', 0.0)),
                    sim_interactions=int(async_env.simulation_interactions),
                ))
                ep_obs[i].clear()
                ep_act[i].clear()
                ep_rew[i].clear()
                ep_keep[i].clear()

        if buf.size >= int(learning_starts_transitions):
            n_upd = max(1, int(updates_per_transition) * len(transitions))
            for _ in range(n_upd):
                obs_b, act_b, rew_b, nx_b, disc_b, term_b = buf.sample(batch_size, rng, device)
                obs_n = _normalize_t(obs_b, mean_t, std_t)
                nx_n = _normalize_t(nx_b, mean_t, std_t)
                alpha = log_alpha.exp().detach().clamp(0.005, 1.0)

                with torch.no_grad():
                    nx_probs, nx_logp = actor.dist(nx_n)
                    tq1, tq2 = target_critic(nx_n)
                    tq = torch.minimum(tq1, tq2)
                    v_next = (nx_probs * (tq - alpha * nx_logp)).sum(dim=-1)
                    y = rew_b + (1.0 - term_b) * disc_b * v_next

                q1, q2 = critic(obs_n)
                q1_a = q1.gather(1, act_b[:, None]).squeeze(1)
                q2_a = q2.gather(1, act_b[:, None]).squeeze(1)
                c_loss = F.mse_loss(q1_a, y) + F.mse_loss(q2_a, y)

                # SIL critic anchor on successful episodes
                if sil_buf.size >= sil_batch_size and sil_weight > 0:
                    so, sa, sr = sil_buf.sample(sil_batch_size, rng, device)
                    so_n = _normalize_t(so, mean_t, std_t)
                    sq1, sq2 = critic(so_n)
                    sq_a = torch.minimum(sq1.gather(1, sa[:, None]).squeeze(1), sq2.gather(1, sa[:, None]).squeeze(1))
                    adv = torch.clamp(sr - sq_a, min=0.0)
                    c_loss = c_loss + 0.5 * float(sil_weight) * (adv ** 2).mean()

                opt_critic.zero_grad(set_to_none=True)
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
                opt_critic.step()

                updates_done += 1

                if updates_done > int(critic_warmup_updates):
                    probs, logp = actor.dist(obs_n)
                    with torch.no_grad():
                        aq1, aq2 = critic(obs_n)
                        aq = torch.minimum(aq1, aq2)
                    a_loss = (probs * (alpha * logp - aq)).sum(dim=-1).mean()

                    if sil_buf.size >= sil_batch_size and sil_weight > 0:
                        so, sa, sr = sil_buf.sample(sil_batch_size, rng, device)
                        so_n = _normalize_t(so, mean_t, std_t)
                        s_probs, s_logp = actor.dist(so_n)
                        with torch.no_grad():
                            sq1, sq2 = critic(so_n)
                            sv = (s_probs * torch.minimum(sq1, sq2)).sum(dim=-1)
                            s_adv = torch.clamp(sr - sv, min=0.0, max=20.0)
                        s_logp_a = s_logp.gather(1, sa[:, None]).squeeze(1)
                        a_loss = a_loss - float(sil_weight) * (s_logp_a * s_adv).mean()

                    opt_actor.zero_grad(set_to_none=True)
                    a_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                    opt_actor.step()
                    actor_updates_done += 1

                    ent = -(probs.detach() * logp.detach()).sum(dim=-1).mean()
                    alpha_loss = -(log_alpha * (target_entropy - ent)).mean()
                    opt_alpha.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    opt_alpha.step()
                    with torch.no_grad():
                        log_alpha.clamp_(np.log(0.015), np.log(1.0))

                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        now = time.monotonic()
        if now - last_log >= 30.0:
            last_log = now
            n_done = len(completed_eps)
            n_succ = sum(1 for e in completed_eps if e['success'])
            n_fail = sum(1 for e in completed_eps if e['failure'])
            recent = completed_eps[-24:]
            r_succ = sum(1 for e in recent if e['success'])
            print(
                f"[HighDR-XIRL] steps={async_env.simulation_interactions}/{total_sim_steps} "
                f"upd={updates_done} (actor={actor_updates_done}) buf={buf.size} sil={sil_buf.size} "
                f"alpha={float(log_alpha.exp()):.3f} eps={n_succ}/{n_done} (fail={n_fail}, recent={r_succ}/{len(recent)}) "
                f"wall={now - t_start:.0f}s",
                flush=True,
            )

    actor.eval()
    return actor, dict(
        sim_interactions=int(async_env.simulation_interactions),
        rl_decisions=int(async_env.rl_decisions),
        updates=int(updates_done),
        actor_updates=int(actor_updates_done),
        replay_size=int(buf.size),
        sil_size=int(sil_buf.size),
        final_alpha=float(log_alpha.exp().item()),
        completed_episodes=completed_eps,
        total_completed=len(completed_eps),
        total_success=sum(1 for e in completed_eps if e['success']),
        total_failures=sum(1 for e in completed_eps if e['failure']),
        per_pair_stats=per_pair_stats,
        skill_usage_counts={SKILL_NAMES[i]: int(skill_counts[i]) for i in range(NUM_SKILLS)},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--save-checkpoint-dir', type=Path, required=True)
    p.add_argument('--sources', nargs='+', default=['L1', 'L3', 'L4', 'L5', 'L6'])
    p.add_argument('--targets', nargs='+', default=['R1', 'R2', 'R3', 'R4'])
    p.add_argument('--jitter-mm', type=float, default=0.75)
    p.add_argument('--yaw-deg', type=float, default=5.0)
    p.add_argument('--num-envs', type=int, default=12)
    p.add_argument('--interactions', type=int, default=240000)
    p.add_argument('--train-max-steps', type=int, default=7500)
    p.add_argument('--train-seed', type=int, default=98851)
    p.add_argument('--target-entropy-ratio', type=float, default=0.16)
    p.add_argument('--sil-weight', type=float, default=0.6)
    p.add_argument('--critic-warmup', type=int, default=200)
    a = p.parse_args()

    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    a.save_checkpoint_dir = a.save_checkpoint_dir.resolve()
    if a.save_checkpoint_dir.exists():
        raise FileExistsError(f'Refusing to overwrite checkpoint: {a.save_checkpoint_dir}')

    archived = load_real_visual_checkpoint(a.base_checkpoint, device='cuda:0')

    source_files = [
        Path(__file__).resolve(),
        Path(__file__).with_name('irl_real_visual_tcc_experiment.py').resolve(),
        Path(__file__).with_name('irl_real_visual_tcc.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_library.py').resolve(),
        Path(__file__).with_name('irl_tcc_skill_rl.py').resolve(),
        Path(__file__).with_name('irl_assisted_action_wrapper.py').resolve(),
    ]
    snap = a.output / 'sources'
    snap.mkdir()
    source_hashes = {}
    for sf in source_files:
        data = sf.read_bytes()
        source_hashes[sf.name] = sha(sf)
        (snap / sf.name).write_bytes(data)

    args = json.loads(REFERENCE.read_text())[3:]
    set_flag_values(args, '--sources', list(a.sources))
    set_flag_values(args, '--targets', list(a.targets))
    for flag, val in (
        ('--seed', a.train_seed),
        ('--episodes', a.num_envs),
        ('--num_envs', a.num_envs),
        ('--jitter_mm', a.jitter_mm),
        ('--yaw_deg', a.yaw_deg),
        ('--episode_steps', a.train_max_steps),
        ('--output', a.output / 'runtime'),
    ):
        if flag in args:
            args[args.index(flag) + 1] = str(val)
        else:
            args.extend([flag, str(val)])
    if '--diagnostic_events' in args:
        args.remove('--diagnostic_events')
    if '--paired_posts' in args:
        args.remove('--paired_posts')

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
                    write_original(
                        Path(path).with_name('probe_controlled_stop.json'),
                        dict(reason='high-DR multi-config Real Visual XIRL training complete; BC skipped'),
                    )
                else:
                    write_original(path, value)

            main_module.write = distinguish
            raise ProbeFinished('high-DR training finished')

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
                SupportedReleaseGuard(a.num_envs, vec.device),
                SecureReleaseInterlock(a.num_envs, vec.device, vec.profile),
                GripperLoadGuard(a.num_envs, vec.device),
            )
            vec.reset_rng.manual_seed(a.train_seed)
            executor = TCCDemoSkillExecutor(archived['skill_params'], vec.num_envs)
            train_env = VisualAsyncOptionEnv(
                guarded, executor, visual_tcc, cam,
                reward_mode=archived['reward_mode'],
                gamma_step=archived['gamma_step'],
                gamma_opt=0.96,
                eval_mode=False,
                monotonic_phi=bool(archived.get('monotonic_phi', True)),
            )

            t0 = time.monotonic()
            actor, train_info = finetune_discrete_sac_highdr(
                train_env,
                archived['actor'],
                archived['obs_mean'],
                archived['obs_std'],
                total_sim_steps=a.interactions,
                seed=a.train_seed,
                target_entropy_ratio=a.target_entropy_ratio,
                sil_weight=a.sil_weight,
                critic_warmup_updates=a.critic_warmup,
                device='cuda:0',
            )
            wall_s = time.monotonic() - t0

            train_report = dict(
                complete=True,
                method='Warm-Started High-DR Multi-Config Real-dVRK Visual XIRL/TCC (20 reachable configs, 3x XY, 10x yaw)',
                bc_policy_in_loop=False,
                teacher_at_inference=False,
                base_checkpoint=str(a.base_checkpoint.resolve()),
                base_policy_sha256=archived['manifest']['policy_sha256'],
                reward_mode=archived['reward_mode'],
                real_visual_tcc_bundle=str(visual_tcc.bundle_path),
                real_visual_tcc_bundle_sha256=visual_tcc.bundle_sha256,
                scoring_mode=visual_tcc.scoring_mode,
                monotonic_phi=bool(archived.get('monotonic_phi', True)),
                sources=list(a.sources),
                targets=list(a.targets),
                num_configs=len(a.sources) * len(a.targets),
                jitter_mm=a.jitter_mm,
                yaw_deg=a.yaw_deg,
                train_seed=a.train_seed,
                target_entropy_ratio=a.target_entropy_ratio,
                sil_weight=a.sil_weight,
                critic_warmup_updates=a.critic_warmup,
                training_interactions=int(train_info['sim_interactions']),
                training_rl_decisions=int(train_info['rl_decisions']),
                training_visual_queries=int(train_env.visual_queries),
                training_render_calls=int(cam.render_calls),
                training_wall_s=round(wall_s, 2),
                demo_count=int(archived['cfg'].get('demo_count', 9)),
                reward_training_ids=archived['cfg'].get('reward_training_ids', []),
                train_info={k: v for k, v in train_info.items() if k != 'completed_episodes'},
                completed_episodes=len(train_info['completed_episodes']),
                cases=train_info['completed_episodes'],
            )
            (a.output / 'training.json').write_text(json.dumps(train_report, indent=2, allow_nan=False) + '\n')

            manifest = save_real_visual_checkpoint(
                a.save_checkpoint_dir,
                actor,
                archived['obs_mean'],
                archived['obs_std'],
                archived['skill_params'],
                archived['reward_mode'],
                archived['gamma_step'],
                visual_tcc,
                train_report,
                source_files,
                list(archived['manifest'].get('train_dataset_sha256', {}).keys()),
            )
            (a.output / 'saved_checkpoint_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
            print(json.dumps({
                'checkpoint': str(a.save_checkpoint_dir),
                'policy_sha256': manifest['policy_sha256'],
                'total_success': train_info['total_success'],
                'total_completed': train_info['total_completed'],
                'total_failures': train_info['total_failures'],
                'wall_s': round(wall_s, 1),
            }, indent=2), flush=True)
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
