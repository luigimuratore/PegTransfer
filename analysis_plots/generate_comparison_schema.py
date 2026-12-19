#!/usr/bin/env python3
"""Generate a clean, modern, publication-ready 3-Stage Comparison Progression Schematic:
  1) Baseline BC Only (Imitation) -> 2) Real-Video XIRL/TCC + Autonomous RL -> 3) Expert-Safe Phase-Aware Fine-Tuning (Stage-3 v2).

Outputs:
  - analysis_plots/plots/01b_comparison_progression_schema.png (300 DPI)
  - analysis_plots/plots/01b_comparison_progression_schema.pdf (vector)
Does NOT modify paper/.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = Path('/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/plots')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_comparison_schema():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'svg.fonttype': 'none',
    })

    fig, ax = plt.subplots(figsize=(15.4, 8.2))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 8.2)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')

    # --- Title & Subtitle ---
    ax.text(
        7.7, 7.82,
        'Experimental Progression & Method Comparison: From Imitation to Real-Video Expert-Safe RL',
        ha='center', va='center', fontsize=14.8, fontweight='bold', color='#0F172A',
    )
    ax.text(
        7.7, 7.45,
        'Why each stage is needed: progressive gains in zero-shot generalization, execution speed, contact force safety, and surgical fluidity',
        ha='center', va='center', fontsize=9.8, color='#475569',
    )

    stages = [
        dict(
            x=0.35, w=4.35,
            bg='#F8FAFC', border='#94A3B8', hdr='#475569', pill_bg='#E2E8F0', pill_fg='#334155',
            step='1. BASELINE  •  IMITATION ONLY',
            title='Behavioral Cloning (BC Only)',
            subtitle='3 specialist policies trained on fixed sim demos',
            how_title='How It Works',
            how=[
                '• Supervised imitation (100 Hz motor commands)',
                '• Separate network per fixed pair (L5→R2, L6→R1, L4→R3)',
                '• No RL exploration, no real-video reward signal',
                '• No safety or fluidity regularization',
            ],
            metrics=[
                ('Virgin 36-Ep Success', '24 / 36  (66.7%)', '#475569'),
                ('Zero-Shot Unseen (98751)', '0 / 12  (0.0%)', '#DC2626'),
                ('Median Episode Time', '65.3 s  (slow)', '#B45309'),
                ('Peak Grip Force (L5→R2)', '0.54 N  (> 0.38 N limit)', '#DC2626'),
                ('Motion Roughness / SPARC', '0.043  |  -378.4', '#B45309'),
            ],
            verdict_bg='#FEE2E2', verdict_fg='#991B1B', verdict_edge='#FCA5A5',
            verdict='LIMITATION: Memorizes 3 fixed pairs only;\nslow, high grip forces, fails zero-shot.',
        ),
        dict(
            x=5.52, w=4.35,
            bg='#ECFDF5', border='#34D399', hdr='#047857', pill_bg='#D1FAE5', pill_fg='#065F46',
            step='2. REAL-VIDEO RL  •  NO BC IN LOOP',
            title='Real-dVRK XIRL/TCC + SAC/SIL2',
            subtitle='Frozen real-video progress reward + autonomous skill RL',
            how_title='What Changes (+XIRL / RL)',
            how=[
                '• Visual XIRL/TCC trained on real dVRK surgeon videos',
                '• 96×96 crop + Monotonic-φ prevents reward hacking',
                '• Discrete SAC + filtered SIL2 over 7 motor skills',
                '• 100% autonomous at inference (zero BC / teacher)',
            ],
            metrics=[
                ('Virgin 36-Ep Success', '31 / 36  (86.1%, 1F)', '#047857'),
                ('Zero-Shot Unseen (98751)', '9 / 12  (75.0%)', '#047857'),
                ('Median Episode Time', '35.2 s  (-45% faster!)', '#047857'),
                ('Peak Grip Force (98701)', '0.35–0.40 N  (1.01N DR)', '#D97706'),
                ('Motion Roughness / SPARC', '0.064 (jerky) | -255.1', '#DC2626'),
            ],
            verdict_bg='#FEF3C7', verdict_fg='#92400E', verdict_edge='#FCD34D',
            verdict='GAIN & GAP: Fast & generalizes zero-shot,\nbut abrupt skill jumps & higher peak force.',
        ),
        dict(
            x=10.69, w=4.35,
            bg='#F5F3FF', border='#8B5CF6', hdr='#5B21B6', pill_bg='#EDE9FE', pill_fg='#5B21B6',
            step='3. FINAL POLICY  •  EXPERT-SAFE FT',
            title='Phase-Aware Fine-Tuning (Stage-3 v2)',
            subtitle='Real-surgeon kinematics & safety modulator over Stage-2',
            how_title='What Changes (+Safety Modulator)',
            how=[
                '• 4D continuous modulator head over frozen Stage-2',
                '• Phase-aware speed: fast free-space, slow near peg',
                '• Smooth filter + 15-step skill ramp + slew limiter',
                '• Active gentle grip cap (~0.27 N) + real SPARC target',
            ],
            metrics=[
                ('Virgin 36-Ep Success', '34 / 36  (94.4%, 1F)', '#5B21B6'),
                ('Zero-Shot & Max-DR', '12/12 (100%) & 12/12!', '#5B21B6'),
                ('Median Episode Time', '36.9 s  (-43% vs BC)', '#047857'),
                ('Peak Grip Force (Succ)', '0.27–0.29 N  (0.0 N·s)', '#047857'),
                ('Motion Roughness / SPARC', '0.012 (-81%) | -215.2*', '#047857'),
            ],
            verdict_bg='#DCFCE7', verdict_fg='#14532D', verdict_edge='#86EFAC',
            verdict='BREAKTHROUGH: Best success, 100% zero-shot\n& Max-DR, gentle force, surgeon-level SPARC.',
        ),
    ]

    card_y = 1.62
    card_h = 5.55

    for st in stages:
        x, w = st['x'], st['w']
        # Outer card
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, card_y), w, card_h, boxstyle='round,pad=0.02,rounding_size=0.16',
            facecolor=st['bg'], edgecolor=st['border'], linewidth=2.0, zorder=1,
        ))
        # Top colored header band
        hdr_h = 1.08
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, card_y + card_h - hdr_h), w, hdr_h, boxstyle='round,pad=0.02,rounding_size=0.16',
            facecolor=st['hdr'], edgecolor=st['hdr'], linewidth=1.0, zorder=2,
        ))
        # Square off bottom corners of header band cleanly
        ax.add_patch(mpatches.Rectangle(
            (x - 0.01, card_y + card_h - hdr_h - 0.01), w + 0.02, 0.22,
            facecolor=st['hdr'], edgecolor='none', zorder=2,
        ))
        # Step badge pill inside header
        ax.text(
            x + 0.16, card_y + card_h - 0.26, st['step'],
            ha='left', va='center', fontsize=7.6, fontweight='bold', color='#E2E8F0', zorder=3,
        )
        ax.text(
            x + 0.16, card_y + card_h - 0.58, st['title'],
            ha='left', va='center', fontsize=11.4, fontweight='bold', color='#FFFFFF', zorder=3,
        )
        ax.text(
            x + 0.16, card_y + card_h - 0.88, st['subtitle'],
            ha='left', va='center', fontsize=8.0, color='#F1F5F9', zorder=3,
        )

        # Mechanism section
        sec_y = card_y + card_h - hdr_h - 0.26
        ax.text(x + 0.18, sec_y, st['how_title'], ha='left', va='center', fontsize=8.8, fontweight='bold', color=st['hdr'], zorder=3)
        for i, line in enumerate(st['how']):
            ax.text(x + 0.18, sec_y - 0.28 - i * 0.29, line, ha='left', va='center', fontsize=8.0, color='#1E293B', zorder=3)

        # Divider line
        div_y = card_y + 2.86
        ax.plot([x + 0.16, x + w - 0.16], [div_y, div_y], color=st['border'], lw=1.0, alpha=0.8, zorder=3)
        ax.text(x + 0.18, div_y - 0.22, 'Verified Evaluation Results', ha='left', va='center', fontsize=8.6, fontweight='bold', color='#0F172A', zorder=3)

        # Metrics rows inside clean white sub-box
        box_y = card_y + 0.96
        box_h = 1.56
        ax.add_patch(mpatches.FancyBboxPatch(
            (x + 0.14, box_y), w - 0.28, box_h, boxstyle='round,pad=0.02,rounding_size=0.09',
            facecolor='#FFFFFF', edgecolor='#E2E8F0', linewidth=1.0, zorder=2,
        ))
        for j, (k_lbl, v_lbl, v_col) in enumerate(st['metrics']):
            ry = box_y + box_h - 0.20 - j * 0.29
            if j > 0:
                ax.plot([x + 0.22, x + w - 0.22], [ry + 0.145, ry + 0.145], color='#F1F5F9', lw=0.8, zorder=3)
            ax.text(x + 0.24, ry, k_lbl, ha='left', va='center', fontsize=7.8, color='#475569', zorder=3)
            ax.text(x + w - 0.24, ry, v_lbl, ha='right', va='center', fontsize=8.0, fontweight='bold', color=v_col, zorder=3)

        # Bottom verdict callout box
        ax.add_patch(mpatches.FancyBboxPatch(
            (x + 0.14, card_y + 0.14), w - 0.28, 0.68, boxstyle='round,pad=0.02,rounding_size=0.09',
            facecolor=st['verdict_bg'], edgecolor=st['verdict_edge'], linewidth=1.2, zorder=2,
        ))
        ax.text(
            x + w / 2, card_y + 0.48, st['verdict'],
            ha='center', va='center', fontsize=8.0, fontweight='bold', color=st['verdict_fg'], zorder=3,
        )

    # --- Connecting Progression Arrows between the 3 Stages ---
    arrow_specs = [
        (4.74, 5.48, '+ Real-dVRK\nVisual XIRL\n& Skill RL', '#047857'),
        (9.91, 10.65, '+ Surgeon\nSafety &\nSmoothness', '#5B21B6'),
    ]
    for x0, x1, lbl, col in arrow_specs:
        ym = 4.65
        ax.annotate(
            '', xy=(x1, ym), xytext=(x0, ym),
            arrowprops=dict(arrowstyle='-|>,head_width=0.42,head_length=0.45', lw=3.0, color=col),
            zorder=5,
        )
        ax.text(
            (x0 + x1) / 2, ym + 0.56, lbl,
            ha='center', va='center', fontsize=6.9, fontweight='bold', color=col,
            bbox=dict(boxstyle='round,pad=0.22', facecolor='#FFFFFF', edgecolor=col, lw=1.0),
            zorder=6,
        )

    # --- Bottom Comparative Takeaway Strip (End-to-End Impact Summary) ---
    strip_y, strip_h = 0.28, 1.06
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.35, strip_y), 14.69, strip_h, boxstyle='round,pad=0.02,rounding_size=0.14',
        facecolor='#0F172A', edgecolor='#1E293B', linewidth=1.5, zorder=1,
    ))
    ax.text(
        0.60, strip_y + strip_h - 0.24,
        'END-TO-END IMPACT  (Stage-3 v2 Final Policy vs. Baseline BC & Unmodulated Stage-2)',
        ha='left', va='center', fontsize=8.6, fontweight='bold', color='#94A3B8', zorder=2,
    )
    kpis = [
        ('0% → 100%', 'Zero-Shot Unseen Pairs\n(0/12 BC → 12/12 Stage-3 v2)', '#A78BFA'),
        ('66.7% → 94.4%', 'Aggregate Virgin Test\n(24/36 BC → 34/36 Stage-3 v2)', '#34D399'),
        ('-43% Time', 'Faster Execution vs BC\n(65.3 s → 36.9 s median)', '#38BDF8'),
        ('-50% Force', 'Peak Grip Force vs BC\n(0.54 N → 0.27 N, 0 excess)', '#4ADE80'),
        ('-81% Roughness', 'Smoother Commands vs Stage-2\n(0.064 → 0.012 | SPARC -215.2*)', '#FBBF24'),
    ]
    kw = 14.35 / len(kpis)
    for idx, (big, desc, col) in enumerate(kpis):
        cx = 0.55 + idx * kw + kw / 2
        if idx > 0:
            ax.plot([0.55 + idx * kw, 0.55 + idx * kw], [strip_y + 0.14, strip_y + strip_h - 0.42],
                    color='#334155', lw=1.0, zorder=2)
        ax.text(cx, strip_y + 0.54, big, ha='center', va='center', fontsize=11.6, fontweight='bold', color=col, zorder=3)
        ax.text(cx, strip_y + 0.22, desc, ha='center', va='center', fontsize=7.4, color='#E2E8F0', zorder=3)

    ax.text(
        7.7, 0.08,
        '*Real dVRK human surgeon benchmark SPARC = -215.2 (matched within 0.5% by Stage-3 v2). All simulation policies use locked Isaac physics + assisted guards.',
        ha='center', va='center', fontsize=7.5, style='italic', color='#64748B',
    )

    fig.tight_layout(pad=0.35)
    out_png = OUT_DIR / '01b_comparison_progression_schema.png'
    out_pdf = OUT_DIR / '01b_comparison_progression_schema.pdf'
    out_svg = OUT_DIR / '01b_comparison_progression_schema.svg'
    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out_pdf, bbox_inches='tight', facecolor='white')
    fig.savefig(out_svg, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out_png}, {out_pdf}, and {out_svg}')


if __name__ == '__main__':
    draw_comparison_schema()
