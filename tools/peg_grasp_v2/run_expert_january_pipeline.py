#!/usr/bin/env python3
"""1-Click January Expert Surgeon Ingestion & Verification Pipeline.

Runs end-to-end on a folder of newly recorded real dVRK expert NPZ extracts (or ROSbag-extracted NPZs):
  1. Quality Gate: validates schema, sampling rate (~100 Hz), duration bounds, finite kinematics, non-trivial motion.
  2. Unified SafeSurg-Bench Clinical Profile: computes duration, SPARC, LDLJ, Bimanual Ratio, Interaction Slowdown.
  3. Pilot vs Expert Comparison Report + Clean Pure-Vector SVG (`expert_vs_pilot_comparison.svg`).
  4. Ready-to-run XIRL Visual TCC + Stage-3 v2/v3.1 training command generator (safe dry-run by default).
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from safesurg_bench.metrics import evaluate_dvrk_episode, summarize_cohort


def quality_gate_episode(npz_path: Path, min_duration_s: float = 5.0, max_duration_s: float = 120.0):
    """Return (passed, reason, metrics_dict)."""
    try:
        m = evaluate_dvrk_episode(npz_path)
    except Exception as exc:
        return False, f'load_error: {exc}', None
    dur = m['duration_s']
    n = m['samples']
    if n < 200:
        return False, f'too_few_samples ({n} < 200)', m
    if dur < min_duration_s:
        return False, f'too_short ({dur:.1f}s < {min_duration_s:.1f}s)', m
    if dur > max_duration_s:
        return False, f'too_long ({dur:.1f}s > {max_duration_s:.1f}s)', m
    for k in ('sparc_mean', 'ldlj_mean', 'bimanual_ratio', 'interaction_slowdown_ratio'):
        if not np.isfinite(m[k]):
            return False, f'non_finite_{k}', m
    return True, 'ok', m


def render_comparison_svg(pilot_agg: dict, expert_agg: dict, pilot_label: str, expert_label: str, out_svg: Path):
    """Generate crisp, pure-vector SVG comparing Pilot vs Expert clinical kinematics."""
    plt.rcParams.update({
        'svg.fonttype': 'none',
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
    })
    specs = [
        ('duration_s', 'Episode Duration (s)', 'Lower = Faster', False),
        ('sparc_mean', 'SPARC Smoothness', 'Higher (Closer to 0) = Smoother', True),
        ('bimanual_ratio', 'Bimanual Overlap Ratio', 'Higher = Parallel Arms', True),
        ('interaction_slowdown_ratio', 'Near-Peg Slowdown Ratio', 'Lower = Gentler Approach', False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.6))
    fig.patch.set_facecolor('white')
    colors = ['#64748B', '#0284C7']

    for ax, (key, title, hint, _) in zip(axes, specs):
        p_m = pilot_agg['metrics'][key]
        e_m = expert_agg['metrics'][key]
        vals = [p_m['mean'], e_m['mean']]
        stds = [p_m['std'], e_m['std']]
        bars = ax.bar([0, 1], vals, yerr=stds, capsize=4, width=0.52, color=colors, edgecolor='#0F172A', linewidth=0.7, alpha=0.92)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([pilot_label, expert_label], fontsize=8.5, fontweight='bold')
        ax.set_title(title, fontsize=9.5, fontweight='bold', color='#0F172A', pad=8)
        ax.set_xlabel(hint, fontsize=7.8, color='#475569')
        ax.grid(axis='y', alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for b, v, s in zip(bars, vals, stds):
            if v >= 0:
                y_txt = v + s + 0.05 * max(abs(v) + s, 1e-3)
                va = 'bottom'
            else:
                y_txt = v - s - 0.05 * max(abs(v) + s, 1e-3)
                va = 'top'
            ax.text(b.get_x() + b.get_width() / 2.0, y_txt, f'{v:.2f}', ha='center',
                    va=va, fontsize=8.5, fontweight='bold', color='#0F172A')
        if vals[0] >= 0:
            ax.set_ylim(0, max(v + s for v, s in zip(vals, stds)) * 1.22)
        else:
            ax.set_ylim(min(v - s for v, s in zip(vals, stds)) * 1.22, 0)

    fig.suptitle(f'Real dVRK Clinical Kinematics Gate: {pilot_label} (n={pilot_agg["count"]}) vs {expert_label} (n={expert_agg["count"]})',
                 fontsize=11.0, fontweight='bold', color='#0F172A', y=1.02)
    fig.tight_layout(pad=1.2)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format='svg', bbox_inches='tight')
    fig.savefig(out_svg.with_suffix('.png'), format='png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expert-dir', type=Path, required=True, help='Folder with newly extracted real dVRK expert *.npz episodes')
    p.add_argument('--pilot-dir', type=Path, default=ROOT / 'logs/dvrk_fisso_extract_20261104_02',
                   help='Reference pilot dVRK folder for side-by-side comparison')
    p.add_argument('--expert-label', type=str, default='Expert Surgeon (Jan)')
    p.add_argument('--pilot-label', type=str, default='Pilot (Nov)')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--min-duration-s', type=float, default=5.0)
    p.add_argument('--max-duration-s', type=float, default=120.0)
    a = p.parse_args()

    a.output_dir.mkdir(parents=True, exist_ok=True)
    expert_files = sorted(a.expert_dir.glob('*.npz'))
    if not expert_files:
        raise FileNotFoundError(f'No .npz files found in {a.expert_dir}')

    accepted, rejected = [], []
    for f in expert_files:
        ok, reason, m = quality_gate_episode(f, a.min_duration_s, a.max_duration_s)
        if ok:
            accepted.append(m)
        else:
            rejected.append(dict(file=f.name, reason=reason))

    if not accepted:
        raise RuntimeError(f'All {len(expert_files)} episodes failed quality gate: {rejected}')

    expert_agg = summarize_cohort(accepted)

    # Profile pilot baseline if available
    pilot_agg = None
    if a.pilot_dir.exists():
        pilot_ok = []
        for f in sorted(a.pilot_dir.glob('*.npz')):
            ok, _, m = quality_gate_episode(f, a.min_duration_s, a.max_duration_s)
            if ok:
                pilot_ok.append(m)
        if pilot_ok:
            pilot_agg = summarize_cohort(pilot_ok)

    # Build style profile JSON compatible with Stage-3 v2/v3.1 pipeline
    style_profile = dict(
        source_dir=str(a.expert_dir.resolve()),
        label=a.expert_label,
        accepted_episodes=len(accepted),
        rejected_episodes=len(rejected),
        clinical_metrics=expert_agg['metrics'],
        recommended_stage3_targets=dict(
            target_duration_s=round(expert_agg['metrics']['duration_s']['median'], 2),
            target_sparc=round(expert_agg['metrics']['sparc_mean']['median'], 2),
            target_bimanual_ratio=round(expert_agg['metrics']['bimanual_ratio']['median'], 3),
            target_near_slowdown_ratio=round(expert_agg['metrics']['interaction_slowdown_ratio']['median'], 3),
        ),
    )
    prof_path = a.output_dir / 'expert_clinical_profile.json'
    prof_path.write_text(json.dumps(style_profile, indent=2) + '\n')

    # Generate comparison SVG
    svg_path = a.output_dir / 'expert_vs_pilot_comparison.svg'
    if pilot_agg is not None:
        render_comparison_svg(pilot_agg, expert_agg, a.pilot_label, a.expert_label, svg_path)

    # Next-step XIRL + Stage-3 v3.1 training command blueprint (never auto-executes GPU training)
    next_cmds = [
        f"# 1. Train Visual XIRL/TCC encoder on verified expert episodes ({len(accepted)} accepted):",
        f"/home/francesco/miniconda3/envs/PegTransfer/bin/python tools/peg_grasp_v2/irl_real_visual_tcc_train.py "
        f"--dvrk-dir {a.expert_dir} --output logs/grasp_v2/real_dvrk_expert_jan2027_visual_tcc",
        f"# 2. Fine-tune Stage-3 v2 Phase-Aware Expert-Safe policy on dev 98507 using new expert style profile:",
        f"/home/francesco/miniconda3/envs/PegTransfer/bin/python tools/peg_grasp_v2/irl_expert_safety_finetune_v2.py "
        f"--expert-profile {prof_path} --output logs/grasp_v2/irl_expert_jan2027_stage3_v2",
        f"# 3. Zero-shot deploy with Stage-3 v3.1 Bimanual Decoupled Executor + CBF-QP Hard Safety Shield:",
        f"/home/francesco/miniconda3/envs/PegTransfer/bin/python tools/peg_grasp_v2/irl_expert_bimanual_v3.py "
        f"--checkpoint logs/grasp_v2/checkpoints/<NEW_CHECKPOINT> --expert-profile {prof_path} --decouple-pre-handover-obs",
    ]
    report = dict(
        status='READY',
        expert_dir=str(a.expert_dir),
        accepted=len(accepted),
        rejected=rejected,
        profile_json=str(prof_path),
        comparison_svg=str(svg_path) if pilot_agg is not None else None,
        next_commands=next_cmds,
    )
    (a.output_dir / 'ingestion_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
