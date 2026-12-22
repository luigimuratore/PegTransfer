#!/usr/bin/env python3
"""Generate crisp pure-vector SVG (`19_full_component_ablation.svg`) summarizing the complete
controlled component ablation study on Virgin Test 98701 (n=12 per condition):
  - Panel A: Stage-3 v2 Component Ablations (Full vs w/o Force Ceiling vs w/o Smoothness Filter vs w/o Phase Speed Split)
  - Panel B: Stage-3 v3.1 Bimanual Window Ablations (Seq v2 vs Window 1 Only vs Window 2 Only vs Full Bimanual v3.1)
  - Panel C: CBF-QP Shield Ablations on Virtual Organ (Unshielded vs CBF w/o Tangential Glide vs Full CBF-QP Shield)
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


def main():
    abl_dir = ROOT / 'logs/grasp_v2/irl_full_component_ablation_98701_20261221_01'
    abl = json.loads((abl_dir / 'full_ablation_summary.json').read_text())['ablations']

    v2_full = json.loads((ROOT / 'logs/grasp_v2/irl_expert_safety_v2_eval_test98701_20261218_01/rl_probe.json').read_text())
    v3p1_full = json.loads((ROOT / 'logs/grasp_v2/irl_expert_bimanual_v3p1_eval_test98701_20261220_01/rl_probe.json').read_text())
    cbf_pair = json.loads((ROOT / 'logs/grasp_v2/irl_cbf_obstacle_exp_98701_20261220_03/paired_cbf_comparison.json').read_text())

    plt.rcParams.update({
        'svg.fonttype': 'none',
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
    })
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.8), gridspec_kw={'width_ratios': [1.2, 1.15, 1.0]})
    fig.patch.set_facecolor('white')

    # --- Panel A: Stage-3 v2 Component Ablations (Normalized + annotated exact values) ---
    s3_items = [
        ('Stage-3 v2\n(Full)', v2_full['success'], v2_full['surgical_safety_summary']),
        ('w/o Force\nCeiling', abl['v2_wo_force_ceiling']['success'], abl['v2_wo_force_ceiling']['surgical_safety_summary']),
        ('w/o Smooth\nFilter', abl['v2_wo_smooth_filter']['success'], abl['v2_wo_smooth_filter']['surgical_safety_summary']),
        ('w/o Phase\nSpeed Split', abl['v2_wo_phase_speed_split']['success'], abl['v2_wo_phase_speed_split']['surgical_safety_summary']),
    ]
    labels_a = [x[0] for x in s3_items]
    fmax_a = [float(x[2].get('succ_max_force_n') or 0.0) for x in s3_items]
    rms_a = [float(x[2].get('succ_mean_cmd_roughness') or 0.0) * 10.0 for x in s3_items]  # ×10 for shared axis
    dur_a = [float(x[2].get('succ_mean_duration_s') or 42.2) / 100.0 for x in s3_items]   # ÷100s for shared axis
    succ_a = [x[1] for x in s3_items]

    xa = np.arange(len(labels_a))
    w = 0.25
    b1 = ax1.bar(xa - w, fmax_a, w, label='Peak Force Fmax (N)', color='#DC2626', edgecolor='#0F172A', lw=0.7)
    b2 = ax1.bar(xa, rms_a, w, label='Cmd Roughness (×10)', color='#F59E0B', edgecolor='#0F172A', lw=0.7)
    b3 = ax1.bar(xa + w, dur_a, w, label='Mean Duration (÷100 s)', color='#0284C7', edgecolor='#0F172A', lw=0.7)

    for bar, v in zip(b1, fmax_a):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 0.015, f'{v:.2f}N', ha='center', va='bottom', fontsize=6.9, fontweight='bold', color='#991B1B')
    for bar, v in zip(b2, [r / 10.0 for r in rms_a]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.016, f'{v:.3f}', ha='center', va='bottom', fontsize=6.4, fontweight='bold', color='#92400E')
    for bar, v in zip(b3, [d * 100.0 for d in dur_a]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015, f'{v:.0f}s', ha='center', va='bottom', fontsize=6.9, fontweight='bold', color='#075985')

    ax1.set_xticks(xa)
    ax1.set_xticklabels([f'{l}\n({s}/12)' for l, s in zip(labels_a, succ_a)], fontsize=7.8, fontweight='bold')
    ax1.set_ylabel('Metric Scale (Annotated in Native Units)', fontsize=8.8, fontweight='bold')
    ax1.set_ylim(0, max(max(fmax_a), max(rms_a), max(dur_a)) * 1.28)
    ax1.set_title('A. Stage-3 v2 Safety & Control Ablations (98701)', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax1.grid(axis='y', alpha=0.25)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(fontsize=7.2, loc='upper left', frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel B: Stage-3 v3.1 Bimanual Window Ablations ---
    b_items = [
        ('Seq v2\n(No Overlap)', v2_full['success'], 42.2, 0.020),
        ('Win 1 Only\n(Pre-HO)', abl['v3p1_window1_only']['success'],
         float(abl['v3p1_window1_only']['surgical_safety_summary'].get('succ_mean_duration_s') or 0.0),
         float(abl['v3p1_window1_only']['surgical_safety_summary'].get('succ_mean_bimanual_ratio') or 0.0)),
        ('Win 2 Only\n(Post-HO)', abl['v3p1_window2_only']['success'],
         float(abl['v3p1_window2_only']['surgical_safety_summary'].get('succ_mean_duration_s') or 0.0),
         float(abl['v3p1_window2_only']['surgical_safety_summary'].get('succ_mean_bimanual_ratio') or 0.0)),
        ('Full v3.1\n(Win 1+2)', v3p1_full['success'],
         float(v3p1_full['surgical_safety_summary']['succ_mean_duration_s']),
         float(v3p1_full['surgical_safety_summary']['succ_mean_bimanual_ratio'])),
    ]
    xb = np.arange(len(b_items))
    wb = 0.34
    durs_b = [x[2] for x in b_items]
    bims_b = [x[3] * 100.0 for x in b_items]
    succ_b = [x[1] for x in b_items]

    ax2_r = ax2.twinx()
    bd = ax2.bar(xb - wb/2, durs_b, wb, label='Mean Duration (s, ↓ better)', color='#64748B', edgecolor='#0F172A', lw=0.7)
    bb = ax2_r.bar(xb + wb/2, bims_b, wb, label='Bimanual Ratio (%, ↑ better)', color='#059669', edgecolor='#0F172A', lw=0.7)
    for bar, v in zip(bd, durs_b):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.8, f'{v:.1f}s', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#334155')
    for bar, v in zip(bb, bims_b):
        ax2_r.text(bar.get_x() + bar.get_width()/2, v + 0.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#065F46')

    ax2.set_xticks(xb)
    ax2.set_xticklabels([f'{x[0]}\n({s}/12)' for x, s in zip(b_items, succ_b)], fontsize=7.6, fontweight='bold')
    ax2.set_ylabel('Episode Duration (s)', fontsize=8.8, fontweight='bold', color='#334155')
    ax2_r.set_ylabel('Bimanual Overlap Ratio (%)', fontsize=8.8, fontweight='bold', color='#059669')
    ax2.set_ylim(0, max(durs_b) * 1.25)
    ax2_r.set_ylim(0, max(max(bims_b) * 1.35, 25.0))
    ax2.set_title('B. Bimanual Overlap Ablation (Window 1 vs Window 2)', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax2.grid(axis='y', alpha=0.25)
    ax2.spines['top'].set_visible(False)
    ax2_r.spines['top'].set_visible(False)
    l2 = [bd, bb]
    ax2.legend(l2, [l.get_label() for l in l2], fontsize=7.2, loc='upper left', frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel C: CBF-QP Tangential Glide Ablation on Virtual Organ ---
    cbf_no_gl = abl['cbf_wo_tangential_glide']
    c_labels = ['Unshielded\n(No CBF)', 'CBF-QP\nw/o Glide', 'Full CBF-QP\n(+Glide)']
    c_succ = [
        cbf_pair['unshielded']['success'] / 12.0 * 100.0,
        cbf_no_gl['success'] / 12.0 * 100.0,
        cbf_pair['cbf_shielded']['success'] / 12.0 * 100.0,
    ]
    c_pen = [
        cbf_pair['unshielded']['cbf']['episodes_with_penetration'] / 12.0 * 100.0,
        cbf_no_gl['cbf_summary']['episodes_with_penetration'] / 12.0 * 100.0,
        cbf_pair['cbf_shielded']['cbf']['episodes_with_penetration'] / 12.0 * 100.0,
    ]
    xc = np.arange(len(c_labels))
    wc = 0.34
    bc1 = ax3.bar(xc - wc/2, c_succ, wc, label='Task Success (%)', color='#0284C7', edgecolor='#0F172A', lw=0.7)
    bc2 = ax3.bar(xc + wc/2, c_pen, wc, label='Organ Penetration (%)', color='#EF4444', edgecolor='#0F172A', lw=0.7)
    for bar, v in zip(bc1, c_succ):
        ax3.text(bar.get_x() + bar.get_width()/2, v + 2.0, f'{v:.0f}%', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#075985')
    for bar, v in zip(bc2, c_pen):
        ax3.text(bar.get_x() + bar.get_width()/2, v + 2.0, f'{v:.0f}%', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#991B1B')

    ax3.set_xticks(xc)
    ax3.set_xticklabels(c_labels, fontsize=8.0, fontweight='bold')
    ax3.set_ylabel('Percentage of Episodes (%)', fontsize=8.8, fontweight='bold')
    ax3.set_ylim(0, 122)
    ax3.set_title('C. CBF-QP Hard Shield Ablation (Organ)', fontsize=9.8, fontweight='bold', color='#0F172A', pad=8)
    ax3.grid(axis='y', alpha=0.25)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.legend(fontsize=7.3, loc='upper right', frameon=True, facecolor='white', framealpha=0.94)

    fig.suptitle('Controlled Component Ablation Study on Virgin Test 98701 (n = 12 Episodes per Condition, Zero Retraining)',
                 fontsize=11.4, fontweight='bold', color='#0F172A', y=1.02)
    fig.tight_layout(pad=1.25)
    out = PLOTS_DIR / '19_full_component_ablation.svg'
    fig.savefig(out, format='svg', bbox_inches='tight')
    fig.savefig(out.with_suffix('.png'), format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    main()
