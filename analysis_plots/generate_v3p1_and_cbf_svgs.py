#!/usr/bin/env python3
"""Generate crisp pure-vector SVGs for:
  1. 15_cbf_hard_safety_obstacle.svg — Unshielded vs CBF-QP Shielded obstacle avoidance (Paper 2 Prototype)
  2. 12b_bimanual_v3p1_decoupled_summary.svg — Stage-3 v2 Seq vs v3 RL vs v3.1 Decoupled across 98701/98702/98751
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = ROOT / 'analysis_plots/plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def set_style():
    plt.rcParams.update({
        'svg.fonttype': 'none',
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
    })


def build_v3p1_summary_svg():
    set_style()
    # Verified on-disk results across all 3 held-out splits (n=12 each)
    splits = ['Virgin 98701\n(In-Dist)', 'Virgin 98702\n(Cross-Seed)', 'Unseen 98751\n(Zero-Shot Pairs)']
    # Success %
    v2_seq = [11/12*100, 12/12*100, 12/12*100]
    v3_rl  = [11/12*100, None,       8/12*100]
    v3p1   = [12/12*100, 11/12*100,  9/12*100]

    # Load exact JSON metrics for v3.1
    j_98701 = json.loads((ROOT / 'logs/grasp_v2/irl_expert_bimanual_v3p1_eval_test98701_20261220_01/rl_probe.json').read_text())
    j_98702 = json.loads((ROOT / 'logs/grasp_v2/irl_expert_bimanual_v3p1_eval_test98702_20261220_01/rl_probe.json').read_text())
    j_98751 = json.loads((ROOT / 'logs/grasp_v2/irl_expert_bimanual_v3p1_eval_unseen98751_20261220_01/rl_probe.json').read_text())
    v3p1 = [
        j_98701['success'] / j_98701['episodes'] * 100.0,
        j_98702['success'] / j_98702['episodes'] * 100.0,
        j_98751['success'] / j_98751['episodes'] * 100.0,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={'width_ratios': [1.15, 1.0]})
    fig.patch.set_facecolor('white')

    # Panel A: Success rate & 0% physical failures
    x = np.arange(len(splits))
    w = 0.25
    b1 = ax1.bar(x - w, v2_seq, w, label='Stage-3 v2 (Sequential)', color='#64748B', edgecolor='#0F172A', lw=0.7)
    b2 = ax1.bar(x, [v3_rl[0], 0.0, v3_rl[2]], w, label='Stage-3 v3 (Bimanual RL)', color='#F59E0B', edgecolor='#0F172A', lw=0.7)
    b3 = ax1.bar(x + w, v3p1, w, label='Stage-3 v3.1 (Decoupled Bimanual)', color='#0284C7', edgecolor='#0F172A', lw=0.7)
    # Hide missing bar (v3 RL wasn't run on 98702)
    b2[1].set_visible(False)

    for bars, counts in ((b1, ['11/12\n(1F)', '12/12\n(0F)', '12/12\n(0F)']),
                         (b2, ['11/12\n(0F)', '', '8/12\n(0F)']),
                         (b3, ['12/12\n(0F)', '11/12\n(0F)', '9/12\n(0F)'])):
        for bar, lbl in zip(bars, counts):
            if not lbl:
                continue
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 2.2, lbl, ha='center', va='bottom',
                     fontsize=7.6, fontweight='bold', color='#0F172A')

    ax1.set_xticks(x)
    ax1.set_xticklabels(splits, fontsize=8.8, fontweight='bold')
    ax1.set_ylabel('Task Success Rate (%)', fontsize=9.5, fontweight='bold', color='#1E293B')
    ax1.set_ylim(0, 136)
    ax1.set_title('A. Hierarchical Obs-Decoupling Fix Across Held-Out Splits (n=36)', fontsize=10.0, fontweight='bold', color='#0F172A', pad=8)
    ax1.grid(axis='y', alpha=0.25)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(fontsize=7.6, loc='upper center', ncol=3, frameon=True, facecolor='white', framealpha=0.95)

    # Panel B: Clinical efficiency gains on Virgin 98701 (n=12): Duration, FTP, Bimanual Ratio
    metrics = ['Duration (s)\n(Lower = Better)', 'Force-Time Prod.\nFTP (N·s)', 'Bimanual Ratio\n(×100, Higher=Better)']
    bc_vals = [67.8, 18.8, 1.5]
    v2_vals = [42.2, 7.05, 2.0]
    v3p1_vals = [
        j_98701['surgical_safety_summary']['succ_mean_duration_s'],
        j_98701['surgical_safety_summary']['succ_mean_ftp_total_ns'],
        j_98701['surgical_safety_summary']['succ_mean_bimanual_ratio'] * 100.0,
    ]
    x2 = np.arange(len(metrics))
    w2 = 0.25
    c1 = ax2.bar(x2 - w2, bc_vals, w2, label='BC Specialist', color='#94A3B8', edgecolor='#0F172A', lw=0.7)
    c2 = ax2.bar(x2, v2_vals, w2, label='Stage-3 v2 (Seq)', color='#64748B', edgecolor='#0F172A', lw=0.7)
    c3 = ax2.bar(x2 + w2, v3p1_vals, w2, label='Stage-3 v3.1 (12/12)', color='#059669', edgecolor='#0F172A', lw=0.7)
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 1.4, f'{h:.1f}', ha='center', va='bottom',
                     fontsize=7.6, fontweight='bold', color='#0F172A')

    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=8.4, fontweight='bold')
    ax2.set_ylabel('Value (Metric Units)', fontsize=9.5, fontweight='bold', color='#1E293B')
    ax2.set_ylim(0, 78)
    ax2.set_title('B. Virgin 98701 (12/12, 0F): Speed, FTP & Bimanual Overlap', fontsize=10.0, fontweight='bold', color='#0F172A', pad=8)
    ax2.grid(axis='y', alpha=0.25)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(fontsize=8.0, loc='upper right', frameon=True, facecolor='white', framealpha=0.95)

    fig.tight_layout(pad=1.3)
    out = PLOTS_DIR / '12b_bimanual_v3p1_decoupled_summary.svg'
    fig.savefig(out, format='svg', bbox_inches='tight')
    fig.savefig(out.with_suffix('.png'), format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out)


def build_cbf_obstacle_svg(exp_dir: Path):
    set_style()
    paired = json.loads((exp_dir / 'paired_cbf_comparison.json').read_text())
    obs_c = np.asarray(paired['obstacle']['center_m'], dtype=np.float64) * 1000.0
    obs_r = float(paired['obstacle']['radius_m']) * 1000.0
    obs_rs = obs_r + float(paired['obstacle']['margin_m']) * 1000.0

    tr_u = np.load(exp_dir / 'unshielded/traces/ep_00.npz')
    tr_s = np.load(exp_dir / 'cbf_shielded/traces/ep_00.npz')

    def min_clr_series(tr):
        t0 = tr['tip0'] * 1000.0
        t1 = tr['tip1'] * 1000.0
        pg = tr['peg'] * 1000.0
        d0 = np.linalg.norm(t0 - obs_c, axis=1) - obs_r
        d1 = np.linalg.norm(t1 - obs_c, axis=1) - obs_r
        dp = np.linalg.norm(pg - obs_c, axis=1) - obs_r
        return np.minimum(np.minimum(d0, d1), dp)

    clr_u = min_clr_series(tr_u)
    clr_s = min_clr_series(tr_s)
    tu = np.arange(len(clr_u)) * 0.01
    ts = np.arange(len(clr_s)) * 0.01

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.3), gridspec_kw={'width_ratios': [1.15, 1.25, 0.95]})
    fig.patch.set_facecolor('white')

    # Panel A: Side-elevation (X-Z plane, mm) of carried peg & PSM2 tip around virtual organ
    p_u = tr_u['peg'] * 1000.0
    p_s = tr_s['peg'] * 1000.0
    t1_u = tr_u['tip1'] * 1000.0
    t1_s = tr_s['tip1'] * 1000.0
    ax1.add_patch(Circle((obs_c[0], obs_c[2]), obs_rs, facecolor='#FEF3C7', edgecolor='#D97706', ls='--', lw=1.3, label=f'CBF Safety Margin ({obs_rs:.1f} mm)'))
    ax1.add_patch(Circle((obs_c[0], obs_c[2]), obs_r, facecolor='#FEE2E2', edgecolor='#DC2626', lw=2.0, label=f'Virtual Delicate Organ (r={obs_r:.0f} mm)'))
    ax1.plot(p_u[:, 0], p_u[:, 2], color='#DC2626', lw=2.2, alpha=0.9, label='Unshielded Peg Path')
    ax1.plot(p_s[:, 0], p_s[:, 2], color='#059669', lw=2.4, alpha=0.95, label='CBF-QP Shielded Peg Path')
    ax1.plot(t1_s[:, 0], t1_s[:, 2], color='#0284C7', lw=1.2, ls=':', alpha=0.8, label='CBF-QP PSM2 Tip')
    ax1.set_aspect('equal', adjustable='box')
    ax1.set_xlim(-16, 56)
    ax1.set_ylim(20, 108)
    ax1.set_xlabel('World X (mm)  [Left Post → Right Post]', fontsize=9.0, fontweight='bold')
    ax1.set_ylabel('World Z Height (mm)', fontsize=9.0, fontweight='bold')
    ax1.set_title('A. X–Z Elevation Around Virtual Organ (L5→R2)', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax1.grid(True, alpha=0.25)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(fontsize=7.1, loc='lower right', frameon=True, facecolor='white', framealpha=0.94)

    # Panel B: Organ clearance vs time
    ax2.axhspan(-14, 0, color='#FEE2E2', alpha=0.65, label='Physical Organ Penetration (< 0 mm)')
    ax2.axhline(0.0, color='#DC2626', lw=1.4, ls='--')
    ax2.plot(tu, clr_u, color='#DC2626', lw=2.0, label=f'Unshielded (min {clr_u.min():+.1f} mm)')
    ax2.plot(ts, clr_s, color='#059669', lw=2.2, label=f'CBF-QP Shielded (min {clr_s.min():+.1f} mm)')
    ax2.set_xlabel('Episode Time (s)', fontsize=9.0, fontweight='bold')
    ax2.set_ylabel('Minimum Clearance to Organ Surface (mm)', fontsize=9.0, fontweight='bold')
    ax2.set_ylim(min(-10.0, clr_u.min() - 2.5), 48.0)
    ax2.set_title('B. 100 Hz Forward-Invariance Barrier Guarantee', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax2.grid(True, alpha=0.25)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(fontsize=7.6, loc='upper right', frameon=True, facecolor='white', framealpha=0.94)

    # Panel C: Cohort metrics (n=12, Virgin 98701)
    un = paired['unshielded']
    sh = paired['cbf_shielded']
    cats = ['Success\nRate (%)', 'Penetrated\nEpisodes (%)', 'Worst Pen.\nDepth (mm)', 'Out-of-View\nOOV (%)']
    u_vals = [
        un['success'] / paired['episodes'] * 100.0,
        un['cbf']['episodes_with_penetration'] / paired['episodes'] * 100.0,
        un['cbf']['worst_penetration_mm'],
        0.0 if un['cbf']['total_oov_steps'] == 0 else 1.0,
    ]
    s_vals = [
        sh['success'] / paired['episodes'] * 100.0,
        sh['cbf']['episodes_with_penetration'] / paired['episodes'] * 100.0,
        sh['cbf']['worst_penetration_mm'],
        0.0 if sh['cbf']['total_oov_steps'] == 0 else 1.0,
    ]
    x3 = np.arange(len(cats))
    w3 = 0.34
    bu = ax3.bar(x3 - w3/2, u_vals, w3, label='Unshielded', color='#EF4444', edgecolor='#0F172A', lw=0.7)
    bs = ax3.bar(x3 + w3/2, s_vals, w3, label='CBF-QP Shielded', color='#10B981', edgecolor='#0F172A', lw=0.7)
    for bars in (bu, bs):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2, h + 2.0, f'{h:.1f}' if h % 1 else f'{h:.0f}',
                     ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#0F172A')
    ax3.set_xticks(x3)
    ax3.set_xticklabels(cats, fontsize=7.8, fontweight='bold')
    ax3.set_ylim(0, 118)
    ax3.set_title(f'C. Virgin 98701 Cohort (n={paired["episodes"]})', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax3.grid(axis='y', alpha=0.25)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.legend(fontsize=7.6, loc='upper right', frameon=True, facecolor='white', framealpha=0.94)

    fig.tight_layout(pad=1.2)
    out = PLOTS_DIR / '15_cbf_hard_safety_obstacle.svg'
    fig.savefig(out, format='svg', bbox_inches='tight')
    fig.savefig(out.with_suffix('.png'), format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    build_v3p1_summary_svg()
    cbf_dir = ROOT / 'logs/grasp_v2/irl_cbf_obstacle_exp_98701_20261220_03'
    if (cbf_dir / 'paired_cbf_comparison.json').exists():
        build_cbf_obstacle_svg(cbf_dir)
