#!/usr/bin/env python3
"""Generate an ultra-clean, low-clutter, pure-vector SVG comparing Sequential vs. Bimanual RL:
  BC Only -> Stage-2 XIRL -> Stage-3 v2 (Sequential) -> Stage-3 v3 (Bimanual RL) vs. Real dVRK Surgeon.

Outputs:
  - analysis_plots/plots/12_bimanual_v3_comparison.svg (pure editable vector!)
  - analysis_plots/plots/12_bimanual_v3_comparison.png (preview)
Does NOT modify paper/.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/home/francesco/Documents/GIGI/i4h-workflows')
LIT = json.loads((ROOT / 'analysis_plots/literature_surgical_metrics.json').read_text())
V3_98701 = json.loads((ROOT / 'logs/grasp_v2/irl_expert_bimanual_v3_rl_eval_test98701_20261219_01/rl_probe.json').read_text())
V3_98751 = json.loads((ROOT / 'logs/grasp_v2/irl_expert_bimanual_v3_rl_eval_unseen98751_20261219_01/rl_probe.json').read_text())
OUT_DIR = ROOT / 'analysis_plots/plots'


def main():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#94A3B8',
        'axes.linewidth': 1.0,
        'svg.fonttype': 'none',
    })

    v3s = V3_98701['surgical_safety_summary']
    v3_succ_cases = [c for c in V3_98701['cases'] if c['success']]
    v3_dur = [c['length'] * 0.01 for c in v3_succ_cases]
    v3_bim = [c['bimanual_metrics']['bimanual_ratio'] for c in v3_succ_cases]
    v3_ftp = [c['bimanual_metrics']['ftp_total_ns'] for c in v3_succ_cases]
    v3_sparc = [c['surgical_safety']['sparc_mean'] for c in v3_succ_cases]

    labels = ['BC Only\n(Seq.)', 'Stage-2\n(Seq.)', 'Stage-3 v2\n(Seq.)', 'Stage-3 v3\n(Bimanual)']
    colors = ['#94A3B8', '#10B981', '#7C3AED', '#0EA5E9']
    x = np.arange(len(labels))

    real = LIT['Real_dVRK_Surgeon_8ep']
    fig, axes = plt.subplots(1, 4, figsize=(14.6, 4.4))
    fig.patch.set_facecolor('white')

    # --- Panel 1: Bimanual Coordination Ratio ---
    ax = axes[0]
    vals = [
        LIT['BC_Specialist_98701']['bimanual_ratio']['mean'],
        LIT['Stage2_XIRL_98701']['bimanual_ratio']['mean'],
        LIT['Stage3_v2_98701']['bimanual_ratio']['mean'],
        float(np.mean(v3_bim)),
    ]
    errs = [
        LIT['BC_Specialist_98701']['bimanual_ratio']['std'],
        LIT['Stage2_XIRL_98701']['bimanual_ratio']['std'],
        LIT['Stage3_v2_98701']['bimanual_ratio']['std'],
        float(np.std(v3_bim)),
    ]
    bars = ax.bar(x, vals, yerr=errs, capsize=3.5, width=0.55, color=colors, edgecolor='#0F172A', lw=0.7, error_kw=dict(lw=1.0, ecolor='#334155'))
    real_b = real['bimanual_ratio']['median']
    ax.axhline(real_b, color='#2563EB', ls='--', lw=1.5)
    ax.text(0.05, real_b + 0.012, f'Real dVRK ({real_b:.2f})', ha='left', va='bottom', fontsize=8.0, color='#1D4ED8', fontweight='bold')
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.010, f'{v:.2f}', ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#0F172A')
    ax.annotate('9× overlap!', xy=(3, vals[3] + 0.035), xytext=(2.25, 0.285),
                ha='center', fontsize=8.6, fontweight='bold', color='#0369A1',
                arrowprops=dict(arrowstyle='->', color='#0369A1', lw=1.3))
    ax.set_title('Bimanual Coordination\n(higher = more parallel)', fontweight='bold', fontsize=10.5, pad=10)
    ax.set_ylabel('Simultaneous Active Ratio')
    ax.set_ylim(0, 0.41)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.grid(axis='y', alpha=0.25, ls=':')

    # --- Panel 2: Completion Time (s) ---
    ax = axes[1]
    vals = [
        LIT['BC_Specialist_98701']['duration_s']['mean'],
        LIT['Stage2_XIRL_98701']['duration_s']['mean'],
        LIT['Stage3_v2_98701']['duration_s']['mean'],
        float(np.mean(v3_dur)),
    ]
    errs = [
        LIT['BC_Specialist_98701']['duration_s']['std'],
        LIT['Stage2_XIRL_98701']['duration_s']['std'],
        LIT['Stage3_v2_98701']['duration_s']['std'],
        float(np.std(v3_dur)),
    ]
    bars = ax.bar(x, vals, yerr=errs, capsize=3.5, width=0.55, color=colors, edgecolor='#0F172A', lw=0.7, error_kw=dict(lw=1.0, ecolor='#334155'))
    real_t = real['duration_s']['median']
    ax.axhline(real_t, color='#2563EB', ls='--', lw=1.5)
    ax.text(2.1, 13.5, f'Real dVRK: {real_t:.1f} s', ha='center', va='center', fontsize=8.0, color='#1D4ED8', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.22', facecolor='#EFF6FF', edgecolor='#93C5FD', lw=0.9))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 2.0, f'{v:.1f} s', ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#0F172A')
    ax.annotate('-50% vs BC\n(-4.5s vs v2)', xy=(3, vals[3] + errs[3] + 7.0), xytext=(2.4, 72.0),
                ha='center', fontsize=8.2, fontweight='bold', color='#0369A1',
                arrowprops=dict(arrowstyle='->', color='#0369A1', lw=1.3))
    ax.set_title('Completion Time\n(lower = faster)', fontweight='bold', fontsize=10.5, pad=10)
    ax.set_ylabel('Time (s)')
    ax.set_ylim(0, 92)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.grid(axis='y', alpha=0.25, ls=':')

    # --- Panel 3: Force-Time Product (N*s) ---
    ax = axes[2]
    vals = [
        LIT['BC_Specialist_98701']['ftp_total_ns']['mean'],
        LIT['Stage2_XIRL_98701']['ftp_total_ns']['mean'],
        LIT['Stage3_v2_98701']['ftp_total_ns']['mean'],
        float(np.mean(v3_ftp)),
    ]
    errs = [
        LIT['BC_Specialist_98701']['ftp_total_ns']['std'],
        LIT['Stage2_XIRL_98701']['ftp_total_ns']['std'],
        LIT['Stage3_v2_98701']['ftp_total_ns']['std'],
        float(np.std(v3_ftp)),
    ]
    bars = ax.bar(x, vals, yerr=errs, capsize=3.5, width=0.55, color=colors, edgecolor='#0F172A', lw=0.7, error_kw=dict(lw=1.0, ecolor='#334155'))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.55, f'{v:.1f}', ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#0F172A')
    ax.annotate('-67% vs BC', xy=(3, vals[3] + errs[3] + 2.2), xytext=(2.4, 17.5),
                ha='center', fontsize=8.6, fontweight='bold', color='#0369A1',
                arrowprops=dict(arrowstyle='->', color='#0369A1', lw=1.3))
    ax.set_title('Force-Time Product (FTP)\n(lower = less tissue load)', fontweight='bold', fontsize=10.5, pad=10)
    ax.set_ylabel('Impulse ∫ F dt (N·s)')
    ax.set_ylim(0, 24.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.grid(axis='y', alpha=0.25, ls=':')

    # --- Panel 4: Motion Smoothness (SPARC) ---
    ax = axes[3]
    vals = [
        LIT['BC_Specialist_98701']['sparc_mean']['mean'],
        LIT['Stage2_XIRL_98701']['sparc_mean']['mean'],
        LIT['Stage3_v2_98701']['sparc_mean']['mean'],
        float(np.mean(v3_sparc)),
    ]
    errs = [
        LIT['BC_Specialist_98701']['sparc_mean']['std'],
        LIT['Stage2_XIRL_98701']['sparc_mean']['std'],
        LIT['Stage3_v2_98701']['sparc_mean']['std'],
        float(np.std(v3_sparc)),
    ]
    bars = ax.bar(x, vals, yerr=errs, capsize=3.5, width=0.55, color=colors, edgecolor='#0F172A', lw=0.7, error_kw=dict(lw=1.0, ecolor='#334155'))
    real_sp = real['sparc_mean']['median']
    ax.axhline(real_sp, color='#2563EB', ls='--', lw=1.5)
    ax.text(2.15, -430, f'Real dVRK Median\nSPARC = {real_sp:.0f}', ha='center', va='center', fontsize=8.0, color='#1D4ED8', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.26', facecolor='#EFF6FF', edgecolor='#93C5FD', lw=0.9))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v - e - 14, f'{v:.0f}', ha='center', va='top', fontsize=8.8, fontweight='bold', color='#0F172A')
    ax.set_title('Smoothness (SPARC)\n(closer to 0 = smoother)', fontweight='bold', fontsize=10.5, pad=10)
    ax.set_ylabel('SPARC (Balasubramanian 2015)')
    ax.set_ylim(-530, 0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.grid(axis='y', alpha=0.25, ls=':')

    fig.suptitle(
        'Sequential vs. Bimanual Expert-Safe RL on Virgin Test 98701 (11/12 Success, 0 Physical Failures)',
        fontsize=12.5, fontweight='bold', color='#0F172A', y=1.02,
    )
    fig.text(
        0.5, -0.045,
        f'Controlled Trade-off:  Stage-3 v3 Bimanual RL achieves 11/12 (0 fail) on 98701, 31.4–33.5 s on L5/L6, Peak Force 0.26 N (0.0 N·s excess)   •   '
        f'Unseen 98751: Stage-3 v2 Seq. 12/12 vs. v3 Plug-in 7/12 → v3 RL 8/12 (0 fail)',
        ha='center', va='center', fontsize=8.4, color='#334155',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.9),
    )

    fig.tight_layout(w_pad=2.0)
    out_svg = OUT_DIR / '12_bimanual_v3_comparison.svg'
    out_png = OUT_DIR / '12_bimanual_v3_comparison.png'
    fig.savefig(out_svg, bbox_inches='tight', facecolor='white')
    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved pure vector SVG -> {out_svg} ({out_svg.stat().st_size / 1024:.1f} KiB)')


if __name__ == '__main__':
    main()
