#!/usr/bin/env python3
"""Generate an ultra-clean, modern, pure-vector SVG diagram of the 3-Year PhD Research Roadmap:
'Safety in Reinforcement Learning for Autonomous Surgical Robotics on the dVRK'.

Follows strict clarity-first design: crisp visual hierarchy, minimal text, generous breathing room,
editable vector text (`svg.fonttype = 'none'`), zero clutter.
Outputs:
  - analysis_plots/plots/phd_roadmap_safe_surgical_rl.svg
  - analysis_plots/plots/phd_roadmap_safe_surgical_rl.png (preview)
Does NOT modify paper/.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = Path('/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/plots')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'svg.fonttype': 'none',
    })

    fig, ax = plt.subplots(figsize=(15.4, 8.6))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 8.6)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')

    # --- Header ---
    ax.text(
        7.7, 8.20,
        'PhD Research Roadmap: Safe Reinforcement Learning for Autonomous Surgical Robotics (dVRK)',
        ha='center', va='center', fontsize=14.6, fontweight='bold', color='#0F172A',
    )
    ax.text(
        7.7, 7.82,
        'Unified Thesis Vision: From Real-Surgeon Video Learning to Formally Safe, Sensorless & Shared-Control Autonomy on Physical dVRK Hardware',
        ha='center', va='center', fontsize=9.6, color='#475569',
    )

    # --- Top Foundation Banner: Shared Lab Ecosystem ---
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.35, 6.78), 14.70, 0.74, boxstyle='round,pad=0.02,rounding_size=0.14',
        facecolor='#F1F5F9', edgecolor='#94A3B8', lw=1.4, zorder=1,
    ))
    ax.text(
        7.7, 7.28,
        'SHARED HARDWARE & SOFTWARE FOUNDATION',
        ha='center', va='center', fontsize=8.4, fontweight='bold', color='#334155', zorder=2,
    )
    foundations = [
        ('Physical dVRK\n(PSM1 + PSM2 + MTM + ECM)', 2.15, '#1D4ED8'),
        ('Real Surgeon Data\n(Endoscopic RGB + 100 Hz Kin.)', 5.85, '#047857'),
        ('GPU Physics Sim\n(Isaac Sim / SOFA Deformable)', 9.55, '#6D28D9'),
        ('Clinical Safety Suite\n(FLS • GEARS • SPARC • FTP)', 13.25, '#B45309'),
    ]
    for txt, cx, col in foundations:
        ax.text(cx, 6.97, txt, ha='center', va='center', fontsize=8.2, fontweight='bold', color=col, zorder=3)
    for xdiv in (4.00, 7.70, 11.40):
        ax.plot([xdiv, xdiv], [6.86, 7.15], color='#CBD5E1', lw=1.2, zorder=2)

    # --- 4 Main PhD Pillars / Papers (Horizontal Progression) ---
    pillars = [
        dict(
            x=0.35, w=3.42,
            bg='#F5F3FF', border='#8B5CF6', hdr='#5B21B6',
            year='YEAR 1  •  PAPER 1  (IN PROGRESS)',
            title='1. Expert-Guided\nSoft Safe RL',
            safety='Soft Safety (CMDP)',
            safety_bg='#EDE9FE', safety_fg='#5B21B6',
            bullets=[
                'Real-video XIRL/TCC reward\n(+ Monotonic-φ, 0 sim frames)',
                'Primal-Dual SAC modulator\n(gentle force & smooth Δu)',
                'Bimanual skill coordination\n(9× overlap, -50% time)',
                'Real expert surgeon rosbags\n+ initial dVRK validation',
            ],
            venue='Target: IEEE RA-L / ICRA',
            task='Task: Bimanual Peg Transfer',
        ),
        dict(
            x=4.11, w=3.42,
            bg='#ECFEFF', border='#06B6D4', hdr='#0E7490',
            year='YEAR 1–2  •  PAPER 2',
            title='2. Hybrid Safe RL +\nCBF Hard Shielding',
            safety='Hard Safety (Deterministic)',
            safety_bg='#CFFAFE', safety_fg='#155E75',
            bullets=[
                'Differentiable CBF-QP filter\nover bimanual RL policy',
                'Guaranteed 0 collisions\n(PSM1–PSM2 & virtual fixtures)',
                'Visibility Barrier:\nOut-of-View = 0% guaranteed',
                'Safe RL exploration +\nphysical dVRK deployment',
            ],
            venue='Target: ICRA / RA-L / TMRB',
            task='Task: Obstacle-Aware Transfer',
        ),
        dict(
            x=7.87, w=3.42,
            bg='#ECFDF5', border='#10B981', hdr='#047857',
            year='YEAR 2–3  •  PAPER 3',
            title='3. Sensorless Force &\nSoft-Tissue Safe RL',
            safety='Biomechanical Safety',
            safety_bg='#D1FAE5', safety_fg='#065F46',
            bullets=[
                'Multimodal force estimator\n(PSM currents + RGB strain)',
                'Calibrated via external load\ncell on silicone phantoms',
                'Enforce < 1.5–2.0 N & min FTP\nwithout jaw force sensors',
                'Sim-to-Real deformable\ntissue retraction / suturing',
            ],
            venue='Target: IEEE TBME / IROS / MICCAI',
            task='Task: Tissue Retraction / Suturing',
        ),
        dict(
            x=11.63, w=3.42,
            bg='#FFFBEB', border='#F59E0B', hdr='#B45309',
            year='YEAR 3  •  PAPER 4',
            title='4. OOD Uncertainty &\nShared Autonomy',
            safety='Human-in-the-Loop Safety',
            safety_bg='#FEF3C7', safety_fg='#92400E',
            bullets=[
                'Epistemic uncertainty from\nXIRL ensemble + SAC + CBF',
                'Detects OOD / bleeding /\nocclusion & slip anomalies',
                'Smooth fallback to surgeon\nvia dVRK MTM haptics',
                'Surgeon user study:\nGEARS • FTP • NASA-TLX',
            ],
            venue='Target: IEEE T-RO / IJRR',
            task='Task: Shared-Control Surgery',
        ),
    ]

    card_y, card_h = 1.68, 4.78
    for idx, p in enumerate(pillars):
        x, w = p['x'], p['w']
        # Down arrow from Foundation into each Pillar
        ax.annotate(
            '', xy=(x + w / 2, card_y + card_h + 0.03), xytext=(x + w / 2, 6.76),
            arrowprops=dict(arrowstyle='-|>,head_width=0.25,head_length=0.30', lw=1.6, color='#94A3B8'),
            zorder=2,
        )
        # Card body
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, card_y), w, card_h, boxstyle='round,pad=0.02,rounding_size=0.15',
            facecolor=p['bg'], edgecolor=p['border'], lw=2.0, zorder=2,
        ))
        # Header band
        hh = 1.12
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, card_y + card_h - hh), w, hh, boxstyle='round,pad=0.02,rounding_size=0.15',
            facecolor=p['hdr'], edgecolor=p['hdr'], lw=1.0, zorder=3,
        ))
        ax.add_patch(mpatches.Rectangle(
            (x - 0.01, card_y + card_h - hh - 0.01), w + 0.02, 0.22,
            facecolor=p['hdr'], edgecolor='none', zorder=3,
        ))
        ax.text(x + 0.14, card_y + card_h - 0.23, p['year'], ha='left', va='center',
                fontsize=7.2, fontweight='bold', color='#E2E8F0', zorder=4)
        ax.text(x + 0.14, card_y + card_h - 0.72, p['title'], ha='left', va='center',
                fontsize=11.0, fontweight='bold', color='#FFFFFF', linespacing=1.18, zorder=4)

        # Safety Level Pill
        ax.add_patch(mpatches.FancyBboxPatch(
            (x + 0.14, card_y + card_h - hh - 0.44), w - 0.28, 0.30,
            boxstyle='round,pad=0.02,rounding_size=0.08',
            facecolor=p['safety_bg'], edgecolor=p['border'], lw=1.0, zorder=3,
        ))
        ax.text(x + w / 2, card_y + card_h - hh - 0.29, f"Safety Layer: {p['safety']}",
                ha='center', va='center', fontsize=8.0, fontweight='bold', color=p['safety_fg'], zorder=4)

        # 4 clean bullets
        by = card_y + card_h - hh - 0.76
        for b_i, btxt in enumerate(p['bullets']):
            ax.scatter([x + 0.20], [by - b_i * 0.59 + 0.04], s=26, color=p['hdr'], zorder=4)
            ax.text(x + 0.32, by - b_i * 0.59, btxt, ha='left', va='center',
                    fontsize=7.9, color='#1E293B', linespacing=1.18, zorder=4)

        # Bottom task + target venue box
        ax.add_patch(mpatches.FancyBboxPatch(
            (x + 0.12, card_y + 0.12), w - 0.24, 0.58,
            boxstyle='round,pad=0.02,rounding_size=0.08',
            facecolor='#FFFFFF', edgecolor='#CBD5E1', lw=1.0, zorder=3,
        ))
        ax.text(x + w / 2, card_y + 0.50, p['task'], ha='center', va='center',
                fontsize=7.8, fontweight='bold', color='#334155', zorder=4)
        ax.text(x + w / 2, card_y + 0.26, p['venue'], ha='center', va='center',
                fontsize=7.7, fontweight='bold', color=p['hdr'], zorder=4)

        # Connecting progression arrow to next pillar
        if idx < len(pillars) - 1:
            ax.annotate(
                '', xy=(pillars[idx + 1]['x'] - 0.03, card_y + 2.45), xytext=(x + w + 0.03, card_y + 2.45),
                arrowprops=dict(arrowstyle='-|>,head_width=0.35,head_length=0.38', lw=2.6, color='#334155'),
                zorder=5,
            )

    # --- Bottom Cross-Cutting Pillar: Open-Source Benchmark & Clinical Evaluation ---
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.35, 0.30), 14.70, 1.06, boxstyle='round,pad=0.02,rounding_size=0.14',
        facecolor='#0F172A', edgecolor='#1E293B', lw=1.5, zorder=2,
    ))
    ax.text(
        0.62, 1.12,
        'CROSS-CUTTING CONTRIBUTION (PAPER 5 / OPEN-SOURCE BENCHMARK):  SafeSurg-Bench (Isaac Sim ↔ Physical dVRK)',
        ha='left', va='center', fontsize=8.8, fontweight='bold', color='#38BDF8', zorder=3,
    )
    bench_items = [
        ('Standardized Clinical Metrics', 'FLS Time & Drops  •  GEARS Bimanual\nSPARC / LDLJ  •  Force-Time Product (FTP)', '#A78BFA'),
        ('Safety & Robustness Protocol', 'Zero-Shot Cross-Pairs  •  Max-DR Stress\nCollision Clearance  •  Out-of-View = 0%', '#34D399'),
        ('Reproducible dVRK Ecosystem', 'Open Code + Expert Kinematics Profiles\nPlug-and-Play Safe RL / IL / VLA Evaluation', '#FBBF24'),
    ]
    bw = 14.30 / 3
    for j, (b_hdr, b_sub, b_col) in enumerate(bench_items):
        cx = 0.55 + j * bw + bw / 2
        if j > 0:
            ax.plot([0.55 + j * bw, 0.55 + j * bw], [0.42, 0.96], color='#334155', lw=1.0, zorder=3)
        ax.text(cx, 0.84, b_hdr, ha='center', va='center', fontsize=9.0, fontweight='bold', color=b_col, zorder=3)
        ax.text(cx, 0.54, b_sub, ha='center', va='center', fontsize=7.8, color='#E2E8F0', linespacing=1.22, zorder=3)

    # Arrows up from benchmark into pillars
    for p in pillars:
        cx = p['x'] + p['w'] / 2
        ax.annotate(
            '', xy=(cx, card_y - 0.03), xytext=(cx, 1.38),
            arrowprops=dict(arrowstyle='<->', lw=1.3, color='#64748B', ls='--'),
            zorder=2,
        )

    fig.tight_layout(pad=0.30)
    out_svg = OUT_DIR / 'phd_roadmap_safe_surgical_rl.svg'
    out_png = OUT_DIR / 'phd_roadmap_safe_surgical_rl.png'
    fig.savefig(out_svg, bbox_inches='tight', facecolor='white')
    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved pure vector SVG -> {out_svg} ({out_svg.stat().st_size / 1024:.1f} KiB)')


if __name__ == '__main__':
    main()
