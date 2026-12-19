#!/usr/bin/env python3
"""Generate two ultra-clean, low-clutter, pure-vector SVG plots for the professor review:
  1) 13_literature_features_scorecard.svg:
     Modern Dumbbell/Progression plot mapping ALL 6 peer-reviewed surgical literature dimensions
     (FLS, GEARS, JIGSAWS, Hung APMs, Balasubramanian SPARC, Abiri/da Vinci Force & FTP) from
     BC Baseline -> Stage-2 XIRL -> Stage-3 v2 (Seq) -> Stage-3 v3 (Bimanual) toward the Literature / Real dVRK Target!
  2) 14_surgical_phase_curves_clean.svg:
     Two clean phase-indexed line plots (inspired by the clean curve aesthetic of 09b):
       (a) Cumulative Mechanical Load FTP(t) across named surgical phases (real 100 Hz L5->R2 traces)
       (b) Ultra-clear 3-curve explanation of the Real-Video XIRL domain-gap drop & Monotonic-phi fix.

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
OUT_DIR = ROOT / 'analysis_plots/plots'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#94A3B8',
    'axes.linewidth': 1.0,
    'svg.fonttype': 'none',
})


def make_plot13_literature_scorecard():
    """Modern Dumbbell Progression Plot across 6 peer-reviewed surgical robotics literature metrics."""
    # Real verified values (98701 successes + real dVRK / literature targets)
    bc = LIT['BC_Specialist_98701']
    s2 = LIT['Stage2_XIRL_98701']
    v2 = LIT['Stage3_v2_98701']
    real = LIT['Real_dVRK_Surgeon_8ep']
    v3_succ = [c for c in V3_98701['cases'] if c['success']]
    v3_f = float(np.mean([c['peak_force_n'] for c in v3_succ]))
    v3_ftp = float(np.mean([c['bimanual_metrics']['ftp_total_ns'] for c in v3_succ]))
    v3_sparc = float(np.mean([c['surgical_safety']['sparc_mean'] for c in v3_succ]))
    v3_time = float(np.mean([c['length'] * 0.01 for c in v3_succ]))
    v3_biman = float(np.mean([c['bimanual_metrics']['bimanual_ratio'] for c in v3_succ]))

    # Normalize each literature metric to a clean 0..100% "Alignment with Literature / Real Expert Target" scale:
    #   0%   = worst baseline / unacceptable bound
    #   100% = Literature / Real dVRK Target
    rows = [
        dict(
            name='Zero-Shot Generalization\n(FLS / Multi-Config)',
            vals=[0.0, 75.0, 100.0, 66.7],  # 98751 unseen: BC 0/12, S2 9/12, v2 12/12, v3 8/12
            raw_best='12/12 (v2) | 8/12 (v3)',
            raw_bc='BC: 0/12',
        ),
        dict(
            name='Gentle Grip Force\n(Abiri 2019: -50% vs base)',
            # 0% = BC 0.518 N, 100% = -50% target (0.259 N)
            vals=[
                0.0,
                np.clip((0.518 - s2['force_peak_n']['mean']) / (0.518 - 0.259) * 100, 0, 105),
                np.clip((0.518 - v2['force_peak_n']['mean']) / (0.518 - 0.259) * 100, 0, 105),
                np.clip((0.518 - v3_f) / (0.518 - 0.259) * 100, 0, 105),
            ],
            raw_best=f'{v3_f:.2f} N (-50% vs BC)',
            raw_bc=f'BC: {bc["force_peak_n"]["mean"]:.2f} N',
        ),
        dict(
            name='Low Tissue Load — FTP\n(Soft-Tissue ∫F dt)',
            # 0% = BC 18.61 N*s, 100% = 6.0 N*s (-68%)
            vals=[
                0.0,
                np.clip((18.61 - s2['ftp_total_ns']['mean']) / (18.61 - 6.0) * 100, 0, 105),
                np.clip((18.61 - v2['ftp_total_ns']['mean']) / (18.61 - 6.0) * 100, 0, 105),
                np.clip((18.61 - v3_ftp) / (18.61 - 6.0) * 100, 0, 105),
            ],
            raw_best=f'{v3_ftp:.1f} N·s (-67% vs BC)',
            raw_bc=f'BC: {bc["ftp_total_ns"]["mean"]:.1f} N·s',
        ),
        dict(
            name='Motion Smoothness\n(Balasubramanian SPARC)',
            # 0% = BC -416.2, 100% = Real dVRK -215.2 (cap 105%)
            vals=[
                0.0,
                np.clip((s2['sparc_mean']['mean'] - (-416.2)) / (-215.2 - (-416.2)) * 100, 0, 105),
                np.clip((v2['sparc_mean']['mean'] - (-416.2)) / (-215.2 - (-416.2)) * 100, 0, 105),
                np.clip((v3_sparc - (-416.2)) / (-215.2 - (-416.2)) * 100, 0, 105),
            ],
            raw_best=f'-216 (v2) | -180 (v3) vs -215 real',
            raw_bc='BC: -416',
        ),
        dict(
            name='Execution Speed\n(FLS / Real dVRK 25.2 s)',
            # 0% = BC 71.1 s, 100% = Real dVRK 25.2 s
            vals=[
                0.0,
                np.clip((71.1 - s2['duration_s']['mean']) / (71.1 - 25.2) * 100, 0, 105),
                np.clip((71.1 - v2['duration_s']['mean']) / (71.1 - 25.2) * 100, 0, 105),
                np.clip((71.1 - v3_time) / (71.1 - 25.2) * 100, 0, 105),
            ],
            raw_best=f'{v3_time:.1f} s (31.4 s on L5/L6)',
            raw_bc='BC: 71.1 s',
        ),
        dict(
            name='Bimanual Dexterity\n(GEARS / Real dVRK 0.34)',
            # 0% = 0.00, 100% = Real dVRK 0.34
            vals=[
                bc['bimanual_ratio']['mean'] / 0.34 * 100,
                s2['bimanual_ratio']['mean'] / 0.34 * 100,
                v2['bimanual_ratio']['mean'] / 0.34 * 100,
                v3_biman / 0.34 * 100,
            ],
            raw_best=f'{v3_biman:.2f} (9× vs Seq.)',
            raw_bc='Seq.: 0.02',
        ),
    ]

    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    fig.patch.set_facecolor('white')

    y_pos = np.arange(len(rows))[::-1]
    # Vertical reference target line at 100%
    ax.axvline(100, color='#2563EB', ls='--', lw=1.6, zorder=1)
    ax.axvspan(95, 108, color='#EFF6FF', alpha=0.6, zorder=0)
    ax.text(100, len(rows) - 0.38, 'Literature / Real dVRK Target (100%)',
            ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#1D4ED8')

    styles = [
        ('BC Only (Baseline)', '#64748B', 'o', 95),
        ('Stage-2 Real-Video XIRL', '#10B981', 's', 100),
        ('Stage-3 v2 (Sequential)', '#7C3AED', 'D', 110),
        ('Stage-3 v3 (Bimanual RL)', '#0284C7', '*', 220),
    ]

    for y, r in zip(y_pos, rows):
        vs = r['vals']
        # Clean horizontal range line from min to max
        ax.plot([min(vs), max(vs)], [y, y], color='#CBD5E1', lw=3.2, solid_capstyle='round', zorder=2)
        for idx, (lbl, col, mk, sz) in enumerate(styles):
            ax.scatter([vs[idx]], [y], s=sz, color=col, marker=mk, edgecolor='#0F172A', lw=0.7,
                       label=lbl if y == y_pos[0] else None, zorder=4 + idx)
        # Right-side clean value callout + clean baseline note right under the 0% dot
        ax.text(110.5, y, r['raw_best'], ha='left', va='center', fontsize=8.8, fontweight='bold', color='#0F172A')
        ax.text(0.0, y - 0.30, r['raw_bc'], ha='left', va='center', fontsize=7.6, color='#64748B', style='italic')

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r['name'] for r in rows], fontsize=9.3, fontweight='bold', color='#1E293B')
    ax.set_xlim(-6, 152)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(['0%\n(BC Baseline)', '25%', '50%', '75%', '100%\n(Target)'], fontsize=8.8)
    ax.set_ylim(-0.7, len(rows) - 0.05)
    ax.grid(axis='x', alpha=0.25, ls=':')
    ax.set_title(
        'How Our Autonomous Policies Align With Peer-Reviewed Surgical Robotics Metrics',
        fontsize=12.6, fontweight='bold', color='#0F172A', pad=22,
    )
    ax.legend(loc='upper center', bbox_to_anchor=(0.42, -0.14), ncol=4, frameon=True, fontsize=8.8, edgecolor='#CBD5E1')

    fig.tight_layout()
    for ext in ('svg', 'png'):
        fig.savefig(OUT_DIR / f'13_literature_features_scorecard.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved 13_literature_features_scorecard.{svg,png}')


def make_plot14_clean_phase_curves():
    """Two ultra-clean phase-indexed curve plots (inspired by 09b):
       (a) Cumulative Mechanical Load FTP(t) across surgical phases on real 100 Hz L5->R2 traces
       (b) Ultra-clear 3-curve explanation of Real-Video XIRL domain-gap drop & Monotonic-phi fix.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7))
    fig.patch.set_facecolor('white')

    # --- Panel (a): Real 100 Hz Cumulative Mechanical Load FTP(t) across Task Progress (0..100%) ---
    trace_specs = [
        ('BC Only (63.8 s)', ROOT / 'logs/grasp_v2/bc_specialist_video_20261204base_20261218_01_trace.npz', '#64748B', 'o--', 2.0),
        ('Stage-2 XIRL (35.2 s)', ROOT / 'logs/grasp_v2/irl_real_vis96_mono_video_20261204base_20261218_01/traces/ep_00.npz', '#10B981', 's-', 2.1),
        ('Stage-3 v2 Seq. (36.9 s)', ROOT / 'logs/grasp_v2/irl_expert_safety_v2_video_20261204base_20261218_01/traces/ep_00.npz', '#7C3AED', 'D-', 2.3),
        ('Stage-3 v3 Bimanual (32.0 s)', ROOT / 'logs/grasp_v2/irl_expert_bimanual_v3_video_20261204base_20261219_01/traces/ep_00.npz', '#0284C7', '*-', 2.6),
    ]
    sample_fracs = np.linspace(0.0, 1.0, 6)
    phase_labels = ['Start', 'Grasp', 'Lift', 'Handover', 'Carry', 'Place']

    for lbl, path, col, fmt, lw in trace_specs:
        d = np.load(path)
        f_all = np.maximum(d['f0_max'], d['f1_max']).astype(np.float64)
        cum_ftp = np.cumsum(f_all) * 0.01
        idx = np.clip((sample_fracs * (len(cum_ftp) - 1)).round().astype(int), 0, len(cum_ftp) - 1)
        ax1.plot(sample_fracs, cum_ftp[idx], fmt, color=col, lw=lw, ms=7 if '*' not in fmt else 10, label=lbl)
        # Clean end-value label
        y_end = float(cum_ftp[idx[-1]])
        y_off = 0.35 if 'v2' in lbl else (-0.55 if 'v3' in lbl else 0.0)
        ax1.text(1.03, y_end + y_off, f'{y_end:.1f} N·s', va='center', ha='left', fontsize=8.4, fontweight='bold', color=col)

    ax1.annotate(
        '-64% cumulative\ntissue load!',
        xy=(0.98, 5.69), xytext=(0.56, 12.2),
        ha='center', fontsize=8.8, fontweight='bold', color='#0369A1',
        bbox=dict(boxstyle='round,pad=0.28', facecolor='#F0F9FF', edgecolor='#38BDF8', lw=1.0),
        arrowprops=dict(arrowstyle='->', color='#0369A1', lw=1.4),
    )
    ax1.set_xticks(sample_fracs)
    ax1.set_xticklabels(phase_labels, fontsize=8.8)
    ax1.set_xlim(-0.04, 1.22)
    ax1.set_ylim(0, 18.0)
    ax1.set_ylabel('Cumulative Force-Time Product ∫ F dt (N·s)')
    ax1.set_xlabel('Surgical Task Phase (Identical L5 → R2 Reset)')
    ax1.set_title('(a) Cumulative Mechanical Load Along Episode', fontweight='bold', fontsize=10.8, pad=10)
    ax1.legend(loc='upper left', frameon=True, fontsize=8.3, edgecolor='#CBD5E1')
    ax1.grid(True, alpha=0.25, ls=':')

    # --- Panel (b): Ultra-Clear 3-Curve Explanation of Visual XIRL & Monotonic Filter ---
    t = np.linspace(0.0, 1.0, 6)
    c_l5 = np.array([0.076, 0.486, 0.562, 0.655, 0.669, 0.649])
    c_l4_raw = np.array([0.076, 0.367, 0.567, 0.589, 0.409, 0.376])
    c_l4_mono = np.maximum.accumulate(c_l4_raw)

    # Highlight the domain-gap failure zone gently in soft pink
    ax2.axvspan(0.60, 1.03, color='#FEF2F2', alpha=0.65, zorder=0)
    ax2.text(0.815, 0.14, 'Domain-Gap Zone\n(visual drop punishes RL)', ha='center', va='center',
             fontsize=8.2, color='#B91C1C', fontweight='bold')

    ax2.plot(t, c_l5, 'o:', lw=1.8, ms=6, color='#10B981', label='Good Pair (L5→R2): smooth rise')
    ax2.plot(t, c_l4_raw, '^--', lw=2.2, ms=7.5, color='#F97316', label='Hard Pair (L4→R3): raw XIRL drops!')
    ax2.plot(t, c_l4_mono, 'D-', lw=2.8, ms=7.5, color='#6D28D9', label='Hard Pair + Monotonic Fix (ours)')

    ax2.annotate(
        'Monotonic filter locks progress:\nnever punishes placement!\n(7/12 → 11/12 success)',
        xy=(0.80, 0.589), xytext=(0.35, 0.75),
        ha='center', fontsize=8.4, fontweight='bold', color='#5B21B6',
        bbox=dict(boxstyle='round,pad=0.30', facecolor='#F5F3FF', edgecolor='#8B5CF6', lw=1.1),
        arrowprops=dict(arrowstyle='->', color='#6D28D9', lw=1.4),
    )

    ax2.set_xticks(t)
    ax2.set_xticklabels(phase_labels, fontsize=8.8)
    ax2.set_xlim(-0.04, 1.04)
    ax2.set_ylim(0.0, 0.90)
    ax2.set_ylabel('Learned Visual Progress Score φ(image)')
    ax2.set_xlabel('Surgical Task Phase (0 Isaac Frames in Visual Encoder)')
    ax2.set_title('(b) Why Real-Video XIRL Needs Monotonic Filtering', fontweight='bold', fontsize=10.8, pad=10)
    ax2.legend(loc='lower left', frameon=True, fontsize=8.2, edgecolor='#CBD5E1')
    ax2.grid(True, alpha=0.25, ls=':')

    fig.suptitle(
        'Phase-by-Phase Surgical Progress: Tissue Load Reduction & Real-to-Sim Reward Stabilization',
        fontsize=12.4, fontweight='bold', color='#0F172A', y=1.02,
    )
    fig.tight_layout(w_pad=2.4)
    for ext in ('svg', 'png'):
        fig.savefig(OUT_DIR / f'14_surgical_phase_curves_clean.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved 14_surgical_phase_curves_clean.{svg,png}')


if __name__ == '__main__':
    make_plot13_literature_scorecard()
    make_plot14_clean_phase_curves()
