#!/usr/bin/env python3
"""Generate professor-call pure-vector SVG showing Reward Over Time During Training across
Stage-1 (SIL2), Stage-2 (Real-Video Visual XIRL/TCC), and Stage-3 v2 (Phase-Aware Lagrangian RL).

Output:
  - analysis_plots/plots/18_training_reward_curves_professor.svg
  - analysis_plots/plots/18_training_reward_curves_professor.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = ROOT / 'analysis_plots/plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def rolling_mean(y, win=5):
    y = np.asarray(y, dtype=np.float64)
    out = np.zeros_like(y)
    for i in range(len(y)):
        out[i] = np.mean(y[max(0, i - win + 1):i + 1])
    return out


def load_episode_curve(path: Path, max_k: float):
    d = json.loads(path.read_text())
    cases = d.get('cases', [])
    if not cases:
        return np.array([]), np.array([]), np.array([])
    # Estimate cumulative simulation interactions linearly across completed episodes up to total budget
    total_sim = d.get('train_info', {}).get('sim_interactions', max_k * 1000.0)
    lengths = np.array([c.get('length', 4000) for c in cases], dtype=np.float64)
    # Scale cumulative episode lengths into actual simulation interactions (12 parallel envs)
    cum = np.cumsum(lengths)
    x_k = (cum / max(cum[-1], 1.0)) * (total_sim / 1000.0)
    rets = np.array([float(c.get('return_', 0.0)) for c in cases], dtype=np.float64)
    succ = np.array([1.0 if c.get('success', False) else 0.0 for c in cases], dtype=np.float64)
    return x_k, rets, succ


def main():
    plt.rcParams.update({
        'svg.fonttype': 'none',
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8))
    fig.patch.set_facecolor('white')
    ax1, ax2, ax3, ax4 = axes.flat

    # --- Panel A: Stage-1 (SIL2, dev 98507, 240k): Episode Return over Training ---
    runs_a = [
        ('Unified TCC Dense + SIL2 (Learns Task)', ROOT / 'logs/grasp_v2/irl_skill_dev98507_tcc_dense_sil2_k3_20261209_01/training.json', '#0284C7', '-'),
        ('Sparse Outcome Only (Stalls)', ROOT / 'logs/grasp_v2/irl_skill_dev98507_sparse_sil2_k3_20261209_01/training.json', '#D97706', '--'),
        ('TCC Pure w/o Terminal (0% Succ)', ROOT / 'logs/grasp_v2/irl_skill_dev98507_tcc_pure_sil2_k3_20261209_01/training.json', '#DC2626', ':'),
    ]
    for lbl, p, col, ls in runs_a:
        xk, ret, _ = load_episode_curve(p, 240.0)
        if len(xk):
            ax1.scatter(xk, ret, color=col, s=16, alpha=0.22, linewidths=0)
            ax1.plot(xk, rolling_mean(ret, win=6), color=col, lw=2.3, ls=ls, label=lbl)
    ax1.axhline(0.0, color='#94A3B8', lw=0.8)
    ax1.set_xlabel('Simulation Interactions (×1,000 steps)', fontsize=9.2, fontweight='bold')
    ax1.set_ylabel('Episode Return (Rolling Mean ± Raw)', fontsize=9.2, fontweight='bold')
    ax1.set_title('A. Stage-1 (Dev 98507): Dense TCC + Terminal vs Sparse & Pure TCC', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax1.set_xlim(0, 250)
    ax1.set_ylim(-18, 54)
    ax1.grid(True, alpha=0.25)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(fontsize=7.5, loc='upper left', frameon=True, facecolor='white', framealpha=0.95)

    # --- Panel B: Stage-2 (Real-Video Visual XIRL/TCC): Monotonic Phi vs Raw Phi ---
    p_mono = ROOT / 'logs/grasp_v2/irl_real_vis96_mono_ent28_dev98507_360k_s98831_20261217_01/training.json'
    p_raw = ROOT / 'logs/grasp_v2/irl_real_vis96_dev98507_480k_s98831_20261217_01/training.json'
    xk_m, ret_m, _ = load_episode_curve(p_mono, 360.0)
    xk_r, ret_r, _ = load_episode_curve(p_raw, 480.0)
    h_mono = json.loads(p_mono.read_text())['train_info']['history']
    h_raw = json.loads(p_raw.read_text())['train_info']['history']

    ax2.scatter(xk_m, ret_m, color='#059669', s=18, alpha=0.24, linewidths=0)
    l_m, = ax2.plot(xk_m, rolling_mean(ret_m, win=6), color='#059669', lw=2.4, label='Visual XIRL + Monotonic φ (0% fail, → 9–11/12)')
    ax2.scatter(xk_r, ret_r, color='#DC2626', s=14, alpha=0.18, linewidths=0)
    l_r, = ax2.plot(xk_r, rolling_mean(ret_r, win=6), color='#DC2626', lw=2.1, ls='--', label='Visual XIRL Raw φ (Collapse, 46% fail)')

    ax2_r = ax2.twinx()
    l_pm, = ax2_r.plot([h['sim_interactions']/1000.0 for h in h_mono], [h['max_phi'] for h in h_mono],
                       color='#0284C7', lw=1.7, ls=':', marker='o', ms=3.5, label='Max Visual φ (Monotonic → 1.00)')
    ax2.axhline(0.0, color='#94A3B8', lw=0.8)
    ax2.set_xlabel('Simulation Interactions (×1,000 steps)', fontsize=9.2, fontweight='bold')
    ax2.set_ylabel('Episode Return (Rolling Mean)', fontsize=9.2, fontweight='bold')
    ax2_r.set_ylabel('Max Visual Potential φ(I_t)', fontsize=9.0, fontweight='bold', color='#0284C7')
    ax2.set_title('B. Stage-2 Real-Video XIRL: Monotonic φ Unlocks Visual Learning', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax2.set_xlim(0, 490)
    ax2.set_ylim(-18, 48)
    ax2_r.set_ylim(0.0, 1.25)
    ax2.grid(True, alpha=0.25)
    ax2.spines['top'].set_visible(False)
    ax2_r.spines['top'].set_visible(False)
    lines2 = [l_m, l_r, l_pm]
    ax2.legend(lines2, [l.get_label() for l in lines2], fontsize=7.2, loc='upper left', frameon=True, facecolor='white', framealpha=0.95)

    # --- Panel C: Stage-3 v2 Phase-Aware 4D Modulator Evolution over 120k steps ---
    h_v2 = json.loads((ROOT / 'logs/grasp_v2/irl_expert_safety_v2_dev98507_120k_s98831_20261218_01/training.json').read_text())['history']
    x_v2 = [h['sim_interactions'] / 1000.0 for h in h_v2]
    free_s = [h['mean_mod'][0] for h in h_v2]
    near_s = [h['mean_mod'][1] for h in h_v2]
    du_v2 = [h['mean_du'] for h in h_v2]

    l_fs, = ax3.plot(x_v2, free_s, 'o-', color='#0284C7', lw=2.3, ms=5.5, label='Learned Free-Space Speed (×)  [↑ Fast in air]')
    l_ns, = ax3.plot(x_v2, near_s, 's-', color='#059669', lw=2.3, ms=5.5, label='Learned Near-Peg Speed (×)   [↓ Gentle on peg]')
    ax3.axhline(1.0, color='#94A3B8', lw=1.0, ls=':', label='Nominal Unmodulated Speed (1.0×)')
    ax3_r = ax3.twinx()
    l_du, = ax3_r.plot(x_v2, du_v2, 'D--', color='#DC2626', lw=2.1, ms=5.0, label='Command Roughness Δu_rms [↓ −40% in training]')
    ax3_r.axhline(0.020, color='#FCA5A5', lw=1.1, ls=':')

    ax3.set_xlabel('Stage-3 v2 Fine-Tuning Interactions (×1,000 steps)', fontsize=9.2, fontweight='bold')
    ax3.set_ylabel('Learned Speed Multiplier (×)', fontsize=9.2, fontweight='bold', color='#0F172A')
    ax3_r.set_ylabel('Command Roughness Δu_rms', fontsize=9.0, fontweight='bold', color='#DC2626')
    ax3.set_title('C. Stage-3 v2 Training: Emergent Phase-Aware Specialization', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax3.set_ylim(0.32, 1.32)
    ax3_r.set_ylim(0.0, 0.032)
    ax3.grid(True, alpha=0.25)
    ax3.spines['top'].set_visible(False)
    ax3_r.spines['top'].set_visible(False)
    lines3 = [l_fs, l_ns, l_du]
    ax3.legend(lines3, [l.get_label() for l in lines3], fontsize=7.2, loc='lower left', frameon=True, facecolor='white', framealpha=0.95)

    # --- Panel D: Stage-3 v2 Adaptive Lagrangian Multipliers & Stochastic Training Success ---
    lam_f = [h['lam_f'] for h in h_v2]
    lam_r = [h['lam_r'] for h in h_v2]
    succ_v2 = [h['recent_succ'] * 100.0 for h in h_v2]

    l_lf, = ax4.plot(x_v2, lam_f, 'o-', color='#7C3AED', lw=2.3, ms=5.5, label='Force Dual λ_F (Adapts ↑ to cap F ≤ 0.31 N)')
    l_lr, = ax4.plot(x_v2, lam_r, 's-', color='#EA580C', lw=2.3, ms=5.5, label='Roughness Dual λ_R (Relaxes ↓ once Δu < 0.020)')
    ax4_r = ax4.twinx()
    l_sc, = ax4_r.plot(x_v2, succ_v2, '^-', color='#059669', lw=2.2, ms=6.0, alpha=0.88, label='Stochastic Training Success Rate (%)')
    ax4_r.axhline(91.7, color='#059669', ls=':', lw=1.2)
    ax4_r.text(122, 93.5, 'Det. Eval: 91.7–100%', ha='right', va='bottom', fontsize=7.5, fontweight='bold', color='#059669')

    ax4.set_xlabel('Stage-3 v2 Fine-Tuning Interactions (×1,000 steps)', fontsize=9.2, fontweight='bold')
    ax4.set_ylabel('Adaptive Lagrangian Multiplier (λ)', fontsize=9.2, fontweight='bold', color='#4C1D95')
    ax4_r.set_ylabel('Training Success Rate (%)', fontsize=9.0, fontweight='bold', color='#059669')
    ax4.set_title('D. Constrained RL Training: Dual Multipliers & Convergence', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax4.set_ylim(1.95, 3.95)
    ax4_r.set_ylim(-5, 112)
    ax4.grid(True, alpha=0.25)
    ax4.spines['top'].set_visible(False)
    ax4_r.spines['top'].set_visible(False)
    lines4 = [l_lf, l_lr, l_sc]
    ax4.legend(lines4, [l.get_label() for l in lines4], fontsize=7.2, loc='lower right', frameon=True, facecolor='white', framealpha=0.95)

    fig.suptitle('Training Dynamics Over Time: Reward Convergence, Visual Potential, Phase Specialization & Lagrangian Safety',
                 fontsize=11.3, fontweight='bold', color='#0F172A', y=1.01)
    fig.tight_layout(pad=1.35)
    out = PLOTS_DIR / '18_training_reward_curves_professor.svg'
    fig.savefig(out, format='svg', bbox_inches='tight')
    fig.savefig(out.with_suffix('.png'), format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    main()
