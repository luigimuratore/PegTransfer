#!/usr/bin/env python3
"""Generate professor-call pure-vector SVG showing clean RL Learning Curves & Convergence to Asymptote
across Stage-1 (SIL2 360k), Stage-2 (Archived Real-Video Visual XIRL/TCC 360k), and Stage-3 v2 (120k).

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


def ema_smooth(y, alpha=0.14):
    """Causal exponential moving average (standard RL learning-curve smoothing, no future leakage)."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) == 0:
        return y
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
    return out


def load_episode_curve(path: Path):
    d = json.loads(path.read_text())
    cases = d.get('cases', [])
    hist = d.get('train_info', {}).get('history', [])
    total_sim = d.get('train_info', {}).get('sim_interactions', 360000)
    if not cases:
        return np.array([]), np.array([]), hist
    lengths = np.array([c.get('length', 4000) for c in cases], dtype=np.float64)
    cum = np.cumsum(lengths)
    x_k = (cum / max(cum[-1], 1.0)) * (total_sim / 1000.0)
    rets = np.array([float(c.get('return_', 0.0)) for c in cases], dtype=np.float64)
    return x_k, rets, hist


def main():
    plt.rcParams.update({
        'svg.fonttype': 'none',
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.9))
    fig.patch.set_facecolor('white')
    ax1, ax2, ax3, ax4 = axes.flat

    # --- Panel A: Stage-1 (SIL2 360k): Episode Return & Convergence Asymptote ---
    p_s1_tcc = ROOT / 'logs/grasp_v2/irl_skill_dev98507_tcc_dense_sil2_k3_360k_20261209_01/training.json'
    p_s1_sp = ROOT / 'logs/grasp_v2/irl_skill_dev98507_sparse_sil2_k3_20261209_01/training.json'
    p_s1_pure = ROOT / 'logs/grasp_v2/irl_skill_dev98507_tcc_pure_sil2_k3_20261209_01/training.json'

    for lbl, p, col, ls in (
        ('Unified TCC Dense + SIL2 (360k → Converges)', p_s1_tcc, '#0284C7', '-'),
        ('Sparse Outcome Only (240k → Stalls)', p_s1_sp, '#D97706', '--'),
        ('TCC Pure w/o Terminal (240k → 0% Succ)', p_s1_pure, '#DC2626', ':'),
    ):
        xk, ret, _ = load_episode_curve(p)
        ax1.scatter(xk, ret, color=col, s=14, alpha=0.18, linewidths=0)
        ax1.plot(xk, ema_smooth(ret, alpha=0.14), color=col, lw=2.5, ls=ls, label=lbl)

    ax1.axhline(40.8, color='#059669', ls=':', lw=1.3, label='Max Task Return Ceiling (~40.8)')
    ax1.axhline(0.0, color='#94A3B8', lw=0.8)
    ax1.axvspan(210, 360, color='#E0F2FE', alpha=0.35)
    ax1.text(285, 36.5, 'Convergence Plateau\n(Stochastic α≈0.17)', ha='center', va='center',
             fontsize=7.6, fontweight='bold', color='#0369A1')
    ax1.set_xlabel('Simulation Interactions (×1,000 steps)', fontsize=9.2, fontweight='bold')
    ax1.set_ylabel('Episode Return (EMA Smoothed + Raw Dots)', fontsize=9.2, fontweight='bold')
    ax1.set_title('A. Stage-1 (SIL2 360k): Classic Convergence vs Sparse & Pure TCC', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax1.set_xlim(0, 368)
    ax1.set_ylim(-16, 47)
    ax1.grid(True, alpha=0.25)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(fontsize=7.3, loc='lower right', frameon=True, facecolor='white', framealpha=0.95)

    # --- Panel B: Stage-2 (Archived Real-Video Visual XIRL/TCC 360k): S-Curve Return + Rolling Success ---
    p_s2_mono = ROOT / 'logs/grasp_v2/irl_real_vis96_mono_ent28_test98701_360k_s98831_20261217_01/training.json'
    p_s2_raw = ROOT / 'logs/grasp_v2/irl_real_vis96_dev98507_480k_s98831_20261217_01/training.json'
    xk_m, ret_m, hist_m = load_episode_curve(p_s2_mono)
    xk_r, ret_r, hist_r = load_episode_curve(p_s2_raw)

    ax2.scatter(xk_m, ret_m, color='#059669', s=15, alpha=0.20, linewidths=0)
    l_ret_m, = ax2.plot(xk_m, ema_smooth(ret_m, alpha=0.14), color='#059669', lw=2.6,
                        label='Visual XIRL + Monotonic φ: Return (EMA)')
    ax2.scatter(xk_r, ret_r, color='#DC2626', s=12, alpha=0.14, linewidths=0)
    l_ret_r, = ax2.plot(xk_r, ema_smooth(ret_r, alpha=0.14), color='#DC2626', lw=2.1, ls='--',
                        label='Visual XIRL Raw φ: Collapse (480k)')
    ax2.axhline(40.8, color='#059669', ls=':', lw=1.1)

    ax2_r = ax2.twinx()
    xh_m = [h['sim_interactions'] / 1000.0 for h in hist_m]
    sh_m = [h['recent_success_rate'] * 100.0 for h in hist_m]
    l_suc_m, = ax2_r.plot(xh_m, sh_m, 'o-', color='#0284C7', lw=2.2, ms=4.8,
                          label='Stochastic 24-Ep Success Rate (→ 83% plateau)')
    ax2_r.axhline(91.7, color='#0284C7', ls=':', lw=1.2)
    ax2_r.text(476, 94.0, 'Det. Eval: 91.7%', ha='right', va='bottom', fontsize=7.5, fontweight='bold', color='#0369A1')

    ax2.axvspan(250, 365, color='#DCFCE7', alpha=0.35)
    ax2.text(308, -12.5, 'Asymptote\n(250k–360k)', ha='center', va='center', fontsize=7.6, fontweight='bold', color='#065F46')
    ax2.axhline(0.0, color='#94A3B8', lw=0.8)
    ax2.set_xlabel('Simulation Interactions (×1,000 steps)', fontsize=9.2, fontweight='bold')
    ax2.set_ylabel('Episode Return (EMA Smoothed)', fontsize=9.2, fontweight='bold', color='#065F46')
    ax2_r.set_ylabel('Rolling 24-Ep Success Rate (%)', fontsize=9.0, fontweight='bold', color='#0284C7')
    ax2.set_title('B. Stage-2 Archived Visual XIRL (360k): S-Curve to Asymptote', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax2.set_xlim(0, 485)
    ax2.set_ylim(-16, 56)
    ax2_r.set_ylim(-5, 128)
    ax2.grid(True, alpha=0.25)
    ax2.spines['top'].set_visible(False)
    ax2_r.spines['top'].set_visible(False)
    lines2 = [l_ret_m, l_suc_m, l_ret_r]
    ax2.legend(lines2, [l.get_label() for l in lines2], fontsize=7.2, loc='upper left', frameon=True, facecolor='white', framealpha=0.95)

    # --- Panel C: Stage-3 v2 Phase-Aware 4D Modulator Convergence (120k) ---
    h_v2 = json.loads((ROOT / 'logs/grasp_v2/irl_expert_safety_v2_dev98507_120k_s98831_20261218_01/training.json').read_text())['history']
    x_v2 = [h['sim_interactions'] / 1000.0 for h in h_v2]
    free_s = [h['mean_mod'][0] for h in h_v2]
    near_s = [h['mean_mod'][1] for h in h_v2]
    du_v2 = [h['mean_du'] for h in h_v2]

    l_fs, = ax3.plot(x_v2, free_s, 'o-', color='#0284C7', lw=2.3, ms=5.5, label='Learned Free-Space Speed (×)  [↑ Fast in air]')
    l_ns, = ax3.plot(x_v2, near_s, 's-', color='#059669', lw=2.3, ms=5.5, label='Learned Near-Peg Speed (×)   [↓ Gentle on peg]')
    ax3.axhline(1.0, color='#94A3B8', lw=1.0, ls=':')
    ax3_r = ax3.twinx()
    l_du, = ax3_r.plot(x_v2, du_v2, 'D--', color='#DC2626', lw=2.1, ms=5.0, label='Command Roughness Δu_rms [↓ 0.022 → 0.011]')
    ax3_r.axhline(0.020, color='#FCA5A5', lw=1.1, ls=':')

    ax3.axvspan(75, 125, color='#FEF9C3', alpha=0.35)
    ax3.text(100, 0.88, 'Modulator\nConverged', ha='center', va='center', fontsize=7.6, fontweight='bold', color='#854D0E')
    ax3.set_xlabel('Stage-3 v2 Fine-Tuning Interactions (×1,000 steps)', fontsize=9.2, fontweight='bold')
    ax3.set_ylabel('Learned Speed Multiplier (×)', fontsize=9.2, fontweight='bold', color='#0F172A')
    ax3_r.set_ylabel('Command Roughness Δu_rms', fontsize=9.0, fontweight='bold', color='#DC2626')
    ax3.set_title('C. Stage-3 v2 Fine-Tuning (120k): Phase Specialization Asymptote', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax3.set_ylim(0.32, 1.32)
    ax3_r.set_ylim(0.0, 0.032)
    ax3.grid(True, alpha=0.25)
    ax3.spines['top'].set_visible(False)
    ax3_r.spines['top'].set_visible(False)
    lines3 = [l_fs, l_ns, l_du]
    ax3.legend(lines3, [l.get_label() for l in lines3], fontsize=7.2, loc='lower left', frameon=True, facecolor='white', framealpha=0.95)

    # --- Panel D: Stage-3 v2 Constrained RL Dual Multipliers & Success Plateau ---
    lam_f = [h['lam_f'] for h in h_v2]
    lam_r = [h['lam_r'] for h in h_v2]
    succ_v2 = [h['recent_succ'] * 100.0 for h in h_v2]

    l_lf, = ax4.plot(x_v2, lam_f, 'o-', color='#7C3AED', lw=2.3, ms=5.5, label='Force Dual λ_F (Adapts ↑ to enforce F ≤ 0.31 N)')
    l_lr, = ax4.plot(x_v2, lam_r, 's-', color='#EA580C', lw=2.3, ms=5.5, label='Roughness Dual λ_R (Relaxes ↓ once Δu < 0.020)')
    ax4_r = ax4.twinx()
    l_sc, = ax4_r.plot(x_v2, succ_v2, '^-', color='#059669', lw=2.3, ms=6.0, label='Stochastic Training Success Rate (71–89%)')
    ax4_r.axhline(94.4, color='#059669', ls=':', lw=1.3)
    ax4_r.text(122, 96.5, 'Det. Eval (n=36): 94.4% (34/36)', ha='right', va='bottom', fontsize=7.5, fontweight='bold', color='#059669')

    ax4.set_xlabel('Stage-3 v2 Fine-Tuning Interactions (×1,000 steps)', fontsize=9.2, fontweight='bold')
    ax4.set_ylabel('Adaptive Lagrangian Multiplier (λ)', fontsize=9.2, fontweight='bold', color='#4C1D95')
    ax4_r.set_ylabel('Success Rate (%)', fontsize=9.0, fontweight='bold', color='#059669')
    ax4.set_title('D. Stage-3 v2 Constrained RL: Dual Convergence & Eval Plateau', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax4.set_ylim(1.95, 3.95)
    ax4_r.set_ylim(-5, 112)
    ax4.grid(True, alpha=0.25)
    ax4.spines['top'].set_visible(False)
    ax4_r.spines['top'].set_visible(False)
    lines4 = [l_lf, l_lr, l_sc]
    ax4.legend(lines4, [l.get_label() for l in lines4], fontsize=7.2, loc='lower right', frameon=True, facecolor='white', framealpha=0.95)

    fig.suptitle('RL Training Convergence Over Time: Monotonic S-Curves to Asymptote Across Stage-1, Stage-2 Visual XIRL & Stage-3 v2',
                 fontsize=11.1, fontweight='bold', color='#0F172A', y=1.01)
    fig.tight_layout(pad=1.35)
    out = PLOTS_DIR / '18_training_reward_curves_professor.svg'
    fig.savefig(out, format='svg', bbox_inches='tight')
    fig.savefig(out.with_suffix('.png'), format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    main()
