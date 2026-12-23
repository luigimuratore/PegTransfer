#!/usr/bin/env python3
"""Generate 4 separate, ultra-clean single-panel pure-vector SVGs of Training Convergence Over Time:
  - 20a_reward_stage1_state_tcc.svg          (Stage-1: State-based TCC + SIL2, 360k)
  - 20b_reward_stage2_visual_xirl.svg        (Stage-2: Real-Video Visual XIRL/TCC, 360k)
  - 20c_reward_stage3_v1_safety_ft.svg       (Stage-3 v1: Uniform Safety Fine-Tuning, 120k)
  - 20d_reward_stage3_v2_phase_aware_ft.svg  (Stage-3 v2: Phase-Aware Safety Fine-Tuning, 120k)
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


def set_clean_style():
    plt.rcParams.update({
        'svg.fonttype': 'none',
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 1.0,
    })


def ema(y, alpha=0.14):
    y = np.asarray(y, dtype=np.float64)
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
    return out


def save_both(fig, stem: str):
    svg = PLOTS_DIR / f'{stem}.svg'
    png = PLOTS_DIR / f'{stem}.png'
    fig.tight_layout(pad=1.1)
    fig.savefig(svg, format='svg', bbox_inches='tight')
    fig.savefig(png, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', svg)


def plot_single_return(json_path: Path, stem: str, title: str, subtitle: str,
                       color: str, plateau_band: tuple, ylim=(-16, 46),
                       ema_alpha=0.14, use_case_sim=False, det_note=None):
    set_clean_style()
    d = json.loads(json_path.read_text())
    cases = d['cases']
    rets = np.array([float(c['return_']) for c in cases], dtype=np.float64)
    if use_case_sim and cases[0].get('sim_interactions') is not None:
        x_k = np.array([float(c['sim_interactions']) / 1000.0 for c in cases], dtype=np.float64)
        max_x = max(125.0, float(x_k[-1]) + 8.0)
    else:
        total_sim = float(d.get('train_info', {}).get('sim_interactions', 360000))
        lengths = np.array([float(c.get('length', 4000)) for c in cases], dtype=np.float64)
        cum = np.cumsum(lengths)
        x_k = (cum / max(cum[-1], 1.0)) * (total_sim / 1000.0)
        max_x = total_sim / 1000.0 + 8.0

    y_ema = ema(rets, alpha=ema_alpha)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    fig.patch.set_facecolor('white')

    if plateau_band is not None:
        ax.axvspan(plateau_band[0], plateau_band[1], color=color, alpha=0.09, label='Convergence Plateau')
    ax.axhline(40.8, color='#64748B', ls=':', lw=1.3, label='Max Task Return (~40.8)')
    ax.axhline(0.0, color='#94A3B8', lw=0.8)

    ax.scatter(x_k, rets, color=color, s=24, alpha=0.28, linewidths=0, label='Individual Training Episodes')
    ax.plot(x_k, y_ema, color=color, lw=2.8, label='Smoothed Return (Causal EMA)')

    if det_note:
        ax.text(0.98, 0.06, det_note, transform=ax.transAxes, ha='right', va='bottom',
                fontsize=8.3, fontweight='bold', color='#0F172A',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.9))

    ax.set_title(title, fontsize=11.2, fontweight='bold', color='#0F172A', pad=18, loc='left')
    ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=8.6, color='#475569', ha='left', va='bottom')
    ax.set_xlabel('Simulation Interactions (×1,000 steps)', fontsize=9.8, fontweight='bold', color='#1E293B')
    ax.set_ylabel('Episode Cumulative Return', fontsize=9.8, fontweight='bold', color='#1E293B')
    ax.set_xlim(0, max_x)
    ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=8.2, loc='lower left' if not use_case_sim else 'lower left',
              frameon=True, facecolor='white', framealpha=0.95)
    save_both(fig, stem)


def plot_stage3_v2():
    """Stage-3 v2 logged 6 periodic checkpoints (recent_succ, mean_du, mean_mod, lam_f, lam_r) over 120k."""
    set_clean_style()
    d = json.loads((ROOT / 'logs/grasp_v2/irl_expert_safety_v2_dev98507_120k_s98831_20261218_01/training.json').read_text())
    h = d['history']
    x_k = np.array([row['sim_interactions'] / 1000.0 for row in h], dtype=np.float64)
    succ = np.array([row['recent_succ'] * 100.0 for row in h], dtype=np.float64)
    du = np.array([row['mean_du'] for row in h], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    fig.patch.set_facecolor('white')
    ax_r = ax.twinx()

    ax.axvspan(60, 123, color='#059669', alpha=0.09)
    l1, = ax.plot(x_k, succ, 'o-', color='#059669', lw=2.8, ms=6.5, label='Stochastic Training Success Rate (%)')
    l2 = ax.axhline(94.4, color='#059669', ls=':', lw=1.4, label='Deterministic Eval Across 36 Virgin Eps (94.4%)')
    l3, = ax_r.plot(x_k, du, 's--', color='#DC2626', lw=2.3, ms=5.8, label='Command Roughness Δu_rms (↓ −40%)')

    ax.set_title('Stage-3 v2: Phase-Aware Safety Fine-Tuning (120k)', fontsize=11.2, fontweight='bold', color='#0F172A', pad=18, loc='left')
    ax.text(0.0, 1.015, 'Warm-started from frozen Stage-2 Visual XIRL · 4D Phase-Aware Continuous SAC + Lagrangian Safety',
            transform=ax.transAxes, fontsize=8.4, color='#475569', ha='left', va='bottom')
    ax.set_xlabel('Fine-Tuning Interactions (×1,000 steps)', fontsize=9.8, fontweight='bold', color='#1E293B')
    ax.set_ylabel('Task Success Rate (%)', fontsize=9.8, fontweight='bold', color='#065F46')
    ax_r.set_ylabel('Command Roughness Δu_rms', fontsize=9.6, fontweight='bold', color='#DC2626')
    ax.set_xlim(15, 128)
    ax.set_ylim(-5, 112)
    ax_r.set_ylim(0.0, 0.030)
    ax.grid(True, alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax_r.spines['top'].set_visible(False)

    lines = [l1, l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.0, loc='center right',
              frameon=True, facecolor='white', framealpha=0.95)
    ax.text(0.98, 0.06, 'Final Eval: 34/36 (94.4%) · Fmax 0.27 N · cmdRms 0.012',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8.2, fontweight='bold', color='#0F172A',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.9))
    save_both(fig, '20d_reward_stage3_v2_phase_aware_ft')


def main():
    plot_single_return(
        ROOT / 'logs/grasp_v2/irl_skill_dev98507_tcc_dense_sil2_k3_360k_20261209_01/training.json',
        stem='20a_reward_stage1_state_tcc',
        title='Stage-1: State-Based TCC + Discrete SAC+SIL2 (360k)',
        subtitle='Trained from scratch (no BC in loop) · Dense 12D object-centric TCC + terminal outcome',
        color='#0284C7',
        plateau_band=(210, 360),
        det_note='Stochastic plateau: 67–88% · Det. Eval: 10/12 (98701)',
    )
    plot_single_return(
        ROOT / 'logs/grasp_v2/irl_real_vis96_mono_ent28_test98701_360k_s98831_20261217_01/training.json',
        stem='20b_reward_stage2_visual_xirl',
        title='Stage-2: Real-Video Visual XIRL/TCC (360k)',
        subtitle='Trained from scratch using real dVRK video progress φ(I_t) with --monotonic-phi',
        color='#059669',
        plateau_band=(250, 360),
        det_note='Stochastic plateau: 71–83% · Det. Eval: 11/12 (91.7%)',
    )
    plot_single_return(
        ROOT / 'logs/grasp_v2/irl_expert_safety_ft_dev98507_120k_s98831_20261218_01/training.json',
        stem='20c_reward_stage3_v1_safety_ft',
        title='Stage-3 v1: Uniform Safety Fine-Tuning (120k)',
        subtitle='Zero-init 3D residual modulator over frozen Stage-2 (starts already at ~40.8 return!)',
        color='#7C3AED',
        plateau_band=(40, 108),
        ylim=(-10, 48),
        ema_alpha=0.22,
        use_case_sim=True,
        det_note='Zero-init preserves Stage-2 at step 0 · 0/48 physical fails',
    )
    plot_stage3_v2()


if __name__ == '__main__':
    main()
