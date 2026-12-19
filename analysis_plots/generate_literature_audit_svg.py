#!/usr/bin/env python3
"""Generate an ultra-clean, low-clutter, pure-vector SVG comparison figure of literature-aligned
surgical metrics (BC vs. Stage-2 XIRL vs. Stage-3 v2 vs. Real dVRK Surgeon).

Follows strict clarity-first design: minimal text, generous whitespace, high-contrast palette, pure SVG vector.
Outputs:
  - analysis_plots/plots/11_literature_surgical_audit.svg
  - analysis_plots/plots/11_literature_surgical_audit.png (for quick preview)
Does NOT modify paper/.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/home/francesco/Documents/GIGI/i4h-workflows')
DATA = json.loads((ROOT / 'analysis_plots/literature_surgical_metrics.json').read_text())
OUT_DIR = ROOT / 'analysis_plots/plots'


def main():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#94A3B8',
        'axes.linewidth': 1.0,
        'svg.fonttype': 'none',  # Keep crisp editable vector text in SVG
    })

    keys = ['BC_Specialist_98701', 'Stage2_XIRL_98701', 'Stage3_v2_98701', 'Stage3_v2_Unseen98751']
    labels = ['BC Only\n98701', 'Stage-2\n98701', 'Stage-3 v2\n98701', 'Stage-3 v2\nUnseen']
    colors = ['#94A3B8', '#10B981', '#6D28D9', '#4C1D95']
    x = np.arange(len(keys))

    fig, axes = plt.subplots(1, 4, figsize=(14.6, 4.4))
    fig.patch.set_facecolor('white')

    # --- Panel 1: Peak Grip Force (N) ---
    ax = axes[0]
    vals = [DATA[k]['force_peak_n']['mean'] for k in keys]
    errs = [DATA[k]['force_peak_n']['std'] for k in keys]
    bars = ax.bar(x, vals, yerr=errs, capsize=3.5, width=0.55, color=colors, edgecolor='#0F172A', lw=0.7, error_kw=dict(lw=1.0, ecolor='#334155'))
    ax.axhline(0.38, color='#EF4444', ls='--', lw=1.3, alpha=0.9)
    ax.text(3.38, 0.398, 'Sim band (0.38 N)', ha='right', va='bottom', fontsize=7.8, color='#DC2626', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.16', facecolor='white', edgecolor='none', alpha=0.85))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.018, f'{v:.2f} N', ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#0F172A')
    ax.annotate('-49% vs BC', xy=(2, 0.315), xytext=(2.0, 0.56),
                ha='center', fontsize=8.6, fontweight='bold', color='#5B21B6',
                arrowprops=dict(arrowstyle='->', color='#5B21B6', lw=1.3))
    ax.set_title('Peak Grip Force\n(lower = gentler)', fontweight='bold', fontsize=10.5, pad=10)
    ax.set_ylabel('Force (N)')
    ax.set_ylim(0, 0.66)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.grid(axis='y', alpha=0.25, ls=':')

    # --- Panel 2: Force-Time Product (N*s) ---
    ax = axes[1]
    vals = [DATA[k]['ftp_total_ns']['mean'] for k in keys]
    errs = [DATA[k]['ftp_total_ns']['std'] for k in keys]
    bars = ax.bar(x, vals, yerr=errs, capsize=3.5, width=0.55, color=colors, edgecolor='#0F172A', lw=0.7, error_kw=dict(lw=1.0, ecolor='#334155'))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.55, f'{v:.1f}', ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#0F172A')
    ax.annotate('-63% impulse', xy=(2, 9.6), xytext=(2.2, 17.5),
                ha='center', fontsize=8.6, fontweight='bold', color='#5B21B6',
                arrowprops=dict(arrowstyle='->', color='#5B21B6', lw=1.3))
    ax.set_title('Force-Time Product (FTP)\n(lower = less tissue load)', fontweight='bold', fontsize=10.5, pad=10)
    ax.set_ylabel('Impulse ∫ F dt (N·s)')
    ax.set_ylim(0, 24.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.grid(axis='y', alpha=0.25, ls=':')

    # --- Panel 3: Motion Smoothness (SPARC, Balasubramanian 2015) ---
    ax = axes[2]
    vals = [DATA[k]['sparc_mean']['mean'] for k in keys]
    errs = [DATA[k]['sparc_mean']['std'] for k in keys]
    bars = ax.bar(x, vals, yerr=errs, capsize=3.5, width=0.55, color=colors, edgecolor='#0F172A', lw=0.7, error_kw=dict(lw=1.0, ecolor='#334155'))
    real_sparc = DATA['Real_dVRK_Surgeon_8ep']['sparc_mean']['median']
    ax.axhline(real_sparc, color='#2563EB', ls='--', lw=1.5, zorder=4)
    ax.text(2.15, -430, f'Real dVRK Surgeon\nSPARC = {real_sparc:.0f}', ha='center', va='center', fontsize=8.1, color='#1D4ED8', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.28', facecolor='#EFF6FF', edgecolor='#93C5FD', lw=1.0))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v - e - 14, f'{v:.0f}', ha='center', va='top', fontsize=8.8, fontweight='bold', color='#0F172A')
    ax.set_title('Smoothness (SPARC)\n(closer to 0 = smoother)', fontweight='bold', fontsize=10.5, pad=10)
    ax.set_ylabel('SPARC (Balasubramanian 2015)')
    ax.set_ylim(-530, 0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.grid(axis='y', alpha=0.25, ls=':')

    # --- Panel 4: Completion Time (s) ---
    ax = axes[3]
    vals = [DATA[k]['duration_s']['mean'] for k in keys]
    errs = [DATA[k]['duration_s']['std'] for k in keys]
    bars = ax.bar(x, vals, yerr=errs, capsize=3.5, width=0.55, color=colors, edgecolor='#0F172A', lw=0.7, error_kw=dict(lw=1.0, ecolor='#334155'))
    real_t = DATA['Real_dVRK_Surgeon_8ep']['duration_s']['median']
    ax.axhline(real_t, color='#2563EB', ls='--', lw=1.5, zorder=4)
    ax.text(2.0, 12.5, f'Real dVRK: {real_t:.1f} s', ha='center', va='center', fontsize=8.0, color='#1D4ED8', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.22', facecolor='#EFF6FF', edgecolor='#93C5FD', lw=0.9), zorder=5)
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 2.0, f'{v:.1f} s', ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#0F172A')
    ax.annotate('-44% time', xy=(2, 51.5), xytext=(2.15, 74.0),
                ha='center', fontsize=8.6, fontweight='bold', color='#5B21B6',
                arrowprops=dict(arrowstyle='->', color='#5B21B6', lw=1.3))
    ax.set_title('Completion Time\n(lower = faster)', fontweight='bold', fontsize=10.5, pad=10)
    ax.set_ylabel('Time (s)')
    ax.set_ylim(0, 92)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.grid(axis='y', alpha=0.25, ls=':')

    fig.suptitle(
        'Surgical Skill & Safety Audit Against Literature Benchmarks (100 Hz Telemetry, Successful Episodes)',
        fontsize=12.6, fontweight='bold', color='#0F172A', y=1.02,
    )
    fig.text(
        0.5, -0.04,
        'Spatial & Safety Checks (all policies):  Out-of-View = 0.0% (FLS/GEARS)   •   Min Inter-Tool Clearance = 9.0–9.2 mm (0 collisions)   •   Future Work: Bimanual Ratio 0.02 vs. 0.34 (Real dVRK)',
        ha='center', va='center', fontsize=8.8, color='#334155',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.9),
    )

    fig.tight_layout(w_pad=2.0)
    out_svg = OUT_DIR / '11_literature_surgical_audit.svg'
    out_png = OUT_DIR / '11_literature_surgical_audit.png'
    fig.savefig(out_svg, bbox_inches='tight', facecolor='white')
    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved pure vector SVG -> {out_svg} ({out_svg.stat().st_size / 1024:.1f} KiB)')
    print(f'Saved preview PNG    -> {out_png} ({out_png.stat().st_size / 1024:.1f} KiB)')


if __name__ == '__main__':
    main()
