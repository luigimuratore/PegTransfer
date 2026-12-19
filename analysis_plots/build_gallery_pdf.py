#!/usr/bin/env python3
"""Compile all 11 Professor Review Gallery visuals into a single landscape slide-deck PDF via headless Chrome."""
import base64
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
PLOTS = BASE / 'plots'

SLIDES = [
    ('00_pipeline_infographic_modern.jpg',
     'Slide 1 / 16 — Modern Illustrated Pipeline Infographic (Presentation / Keynote Style)',
     'Visual overview of the 4-stage Real-to-Sim pipeline from 8 real dVRK endoscopic videos + 100 Hz kinematics to Stage-3 v2 Phase-Aware Expert-Safe control.'),
    ('01_pipeline_infrastructure_vector.png',
     'Slide 2 / 16 — Technical Vector Infrastructure Diagram (IEEE / Paper Fig. 1 Style)',
     'Exact technical architecture with stage KPIs, zero-sim-frame provenance, and real-surgeon SPARC/LDLJ/slowdown feedback bus.'),
    ('01b_comparison_progression_schema.png',
     'Slide 3 / 16 — Experimental Comparison Progression: BC Only → Real-Video XIRL/TCC RL → Expert-Safe FT',
     'Side-by-side explanation of what changes at each experimental stage and the verified end-to-end jump from 0/12 to 12/12 zero-shot, -50% grip force, and -81% roughness.'),
    ('02_multisplit_benchmark_updated.png',
     'Slide 4 / 16 — Complete Multi-Split Benchmark (Virgin 98701, 98702, Unseen 98751 & Max-DR 1.0mm/5°)',
     'Stage-3 v2 reaches 34/36 (94.4%) aggregate virgin success (only 1 failure), 12/12 (100%) zero-shot on unseen cross-pairs, and 12/12 (100%) at max physical hole clearance.'),
    ('03_pareto_breakthrough.png',
     'Slide 5 / 16 — Pareto Breakthrough: Task Generalization vs. Gentle Force & Command Smoothness',
     'Shows how Stage-3 v2 breaks the safety-vs-completion trade-off of Stage-3 v1, jumping into the ideal corner (94.4% virgin, 100% unseen, 0.27 N peak force, -81% roughness).'),
    ('04_100hz_synchronized_profiles.png',
     'Slide 6 / 16 — 100 Hz Synchronized Physics Profiles (Identical L5 → R2 Reset: BC vs. Stage-2 vs. Stage-3 v2)',
     'Direct step-by-step telemetry: BC spikes to 0.54 N (>0.38 N limit), Stage-2 has skill-transition Δu spikes (RMS 0.064), Stage-3 v2 cruises at 0.27 N with flat Δu (RMS 0.012).'),
    ('05_radar_and_force_trajectories.png',
     'Slide 7 / 16 — 6-Axis Surgical Radar Profile & Force-Colored Top-Down Trajectory Map',
     'Stage-3 v2 encloses every performance, generalization, force, and smoothness axis; top-down map contrasts Stage-3 v2 emerald-green path against BC high-force zones.'),
    ('06_surgical_metrics_distributions.png',
     'Slide 8 / 16 — Episode-Level Distributions: Force, Command Roughness & Real-Surgeon SPARC Alignment',
     'All 11–12 successful episodes of Stage-3 v2 cluster tightly below 0.29 N and 0.017 roughness, aligning SPARC (-215.2 / -216.2) within 0.5% of the real dVRK surgeon (-215.2).'),
    ('07_robustness_generalization_heatmap.png',
     'Slide 9 / 16 — Comprehensive Robustness & Generalization Matrix Across Policies & Stress Tests',
     'Executive heatmap comparing all 6 policies across standard virgin splits, zero-shot unseen cross-pairs, max-clearance DR (1.0mm/5°), and 6-pair full-board video tests.'),
    ('08_pegboard_spatial_map.png',
     'Slide 10 / 16 — Pegboard Spatial Reachability Audit (CUDA IK) & Multi-Pair Generalization Map',
     'Top-down 12-post board geometry showing verified CUDA IK reachable posts (err=0.000 mm, including R5 & R6), L2 wrist-roll boundary, 12/12 zero-shot cross-pairs, and far-post diagonals.'),
    ('09_domain_gap_and_monotonic_phi.png',
     'Slide 11 / 16 — Offline Real-to-Sim Domain-Gap Audit & Monotonic Progress Filter',
     'Why PCA(16) + delta_init + 96×96 + monotonic φ̃_t avoids ResNet18 no-PCA overfitting (-0.674) and HD224 empty-arm shaft reward hacking (0/12 online RL).'),
    ('10_ablation_and_speed.png',
     'Slide 12 / 16 — Complete Controlled Ablation Ladder (98701) & Execution Speed vs. BC & Real Surgeon',
     'Every component quantified on identical resets (BC-only 0/12, Pure TCC 0/12, HD224 0/12, Sparse 8/12, Sim-TCC 10/12, Stage-2 11/12, Stage-3 v2 11/12 + 0.27 N + 43% faster than BC).'),
    ('11_literature_surgical_audit.png',
     'Slide 13 / 16 — Literature-Grounded Surgical Skill & Safety Audit (FLS, GEARS, Balasubramanian SPARC, FTP)',
     'Stage-3 v2 cuts Peak Force by -49% and Force-Time Product (FTP) by -63% vs. BC, aligns SPARC (-216) to the real dVRK surgeon (-215), maintains 0.0% Out-of-View and 9.0 mm tool clearance, and highlights bimanual overlap (0.02 vs. 0.34) for future work.'),
    ('12_bimanual_v3_comparison.png',
     'Slide 14 / 16 — Sequential vs. Bimanual-Coordinated Expert-Safe RL (Stage-3 v3, Virgin Test 98701)',
     'RL-adapted bimanual overlap raises simultaneous dual-arm activity 9× (0.02 → 0.18), cuts time to 35.6 s (31.4 s on L5/L6, -50% vs. BC), lowers FTP to 6.2 N·s (-67%), improves SPARC to -180, and eliminates physical failures (0/12 on 98701, 0/12 on 98751).'),
    ('13_literature_features_scorecard.png',
     'Slide 15 / 16 — Literature Alignment Scorecard (FLS, GEARS, Balasubramanian SPARC, Abiri Force & FTP)',
     'Dumbbell progression showing how BC → Stage-2 → Stage-3 v2 → Stage-3 v3 move directly toward peer-reviewed surgical targets across all 6 clinical/kinematic dimensions.'),
    ('14_surgical_phase_curves_clean.png',
     'Slide 16 / 16 — Phase-by-Phase Tissue Load FTP(t) & Ultra-Clear Monotonic-φ Stabilization',
     'Left: Stage-3 v3 cuts cumulative tissue load along the episode by -64% vs. BC (15.8 → 5.7 N·s). Right: 3-curve explanation of why the monotonic filter stops Real→Sim visual drops from punishing placement.'),
]


def data_uri(fname: str) -> str:
    p = PLOTS / fname
    mime = 'image/jpeg' if p.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
    return f'data:{mime};base64,' + base64.b64encode(p.read_bytes()).decode('ascii')


def main():
    pages_html = []
    for fname, title, caption in SLIDES:
        uri = data_uri(fname)
        pages_html.append(f"""
        <section class="slide">
          <div class="slide-header">
            <div class="slide-title">{title}</div>
            <div class="slide-tag">luigimuratore/PegTransfer &nbsp;•&nbsp; Professor Review Gallery</div>
          </div>
          <div class="slide-img-wrap">
            <img src="{uri}" alt="{fname}"/>
          </div>
          <div class="slide-caption"><b>Takeaway:</b> {caption} &nbsp; <span class="fname">({fname})</span></div>
        </section>
        """)

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: 13.33in 7.5in; margin: 0; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 0; font-family: "DejaVu Sans", Arial, sans-serif; background: white; color: #0F172A; }}
  .slide {{
    width: 13.33in; height: 7.5in;
    padding: 0.32in 0.42in 0.26in 0.42in;
    display: flex; flex-direction: column; justify-content: space-between;
    page-break-after: always; break-after: page;
  }}
  .slide:last-child {{ page-break-after: auto; break-after: auto; }}
  .slide-header {{
    display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; margin-bottom: 8px;
  }}
  .slide-title {{ font-size: 14.5pt; font-weight: 700; color: #0F172A; }}
  .slide-tag {{ font-size: 9pt; color: #64748B; font-weight: 600; }}
  .slide-img-wrap {{
    flex: 1; display: flex; align-items: center; justify-content: center; overflow: hidden;
  }}
  .slide-img-wrap img {{
    max-width: 100%; max-height: 5.75in; object-fit: contain;
  }}
  .slide-caption {{
    margin-top: 8px; padding: 8px 12px; background: #F8FAFC;
    border-left: 4px solid #6D28D9; border-radius: 4px;
    font-size: 9.8pt; line-height: 1.3; color: #1E293B;
  }}
  .fname {{ color: #64748B; font-family: monospace; font-size: 8.5pt; }}
</style>
</head>
<body>
{''.join(pages_html)}
</body>
</html>
"""
    html_p = BASE / '_gallery_slides.html'
    pdf_p = BASE / 'professor_plot_gallery.pdf'
    html_p.write_text(html, encoding='utf-8')
    subprocess.check_call([
        'google-chrome', '--headless=new', '--disable-gpu', '--no-sandbox',
        '--no-pdf-header-footer', f'--print-to-pdf={pdf_p}', html_p.as_uri(),
    ])
    html_p.unlink(missing_ok=True)
    print('Built 16-slide Professor Review Gallery PDF ->', pdf_p, f'({pdf_p.stat().st_size / 1024:.1f} KiB)')


if __name__ == '__main__':
    main()
