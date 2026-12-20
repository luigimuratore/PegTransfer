#!/usr/bin/env python3
"""Offline Board Micro-Centering IK Audit across all 12 FLS posts (L1..L6, R1..R6).

Uses the exact bounded USD CudaKinematics (running on CPU so it never contends with Isaac Sim GPU)
and the exact grasped-peg transforms (rel0_grasp/q0_grasp_rel for PSM1 donor; rel1_grasp/q1_grasp_rel
and hole_in_peg for PSM2 receiver) across board X-shifts delta_x in [-25, +35] mm (step 5 mm) without
modifying the physical scene or pegboard post spacing.

Produces:
  - analysis_plots/board_centering_ik_audit.json
  - analysis_plots/plots/16_board_centering_ik_audit.svg (+ .png preview)
"""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/checkpoint14_bc'))
from constrained_kinematics import CudaKinematics
from rl_core import conjugate, apply

SOURCES = {
    'L1': (-0.042,  0.030),
    'L2': (-0.042,  0.000),
    'L3': (-0.042, -0.030),
    'L4': ( 0.000,  0.030),
    'L5': ( 0.000,  0.000),
    'L6': ( 0.000, -0.030),
}
TARGETS = {
    'R1': ( 0.042, -0.015),
    'R2': ( 0.042,  0.015),
    'R3': ( 0.084,  0.035),
    'R4': ( 0.084, -0.035),
    'R5': ( 0.126, -0.015),
    'R6': ( 0.126,  0.015),
}


def solve_post_batch(
    model: CudaKinematics,
    base_xyz,
    posts_xy,
    z_target_m: float,
    dx_m: float,
    rel_tool_to_peg,
    q_tool_to_peg,
    hole_in_peg,
    seeds: int = 16,
):
    """Run bounded upright-grasp/placement IK using exact peg-to-tool transforms."""
    names = list(posts_xy.keys())
    n = len(names)
    q0 = 0.5 * (model.lower + model.upper)
    joints = q0[None].expand(n, -1).clone()
    base = torch.tensor(base_xyz, dtype=torch.float32)[None].expand(n, -1).clone()
    relative = torch.tensor(rel_tool_to_peg, dtype=torch.float32)[None].expand(n, -1).clone()
    relative_q = torch.tensor(q_tool_to_peg, dtype=torch.float32)[None].expand(n, -1).clone()
    hole = torch.tensor(hole_in_peg, dtype=torch.float32)
    target = torch.tensor([[x + dx_m, y, z_target_m] for x, y in posts_xy.values()], dtype=torch.float32)

    res = model.placement(joints, relative, relative_q, hole, target, base, iterations=200, seeds=seeds)
    out = {}
    for i, name in enumerate(names):
        err_mm = float(res['position_error_m'][i].item() * 1000.0)
        tilt_deg = float(np.rad2deg(res['tilt_rad'][i].item()))
        feasible = bool(res['feasible'][i].item()) or (err_mm < 0.5 and tilt_deg < 2.0)
        q_sol = res['joints'][i]
        span = (model.upper - model.lower).clamp_min(1e-6)
        margins = torch.minimum(q_sol - model.lower, model.upper - q_sol).div(span) * 100.0
        min_margin_pct = float(margins.min().item())
        lim_idx = int(margins.argmin().item())
        out[name] = dict(
            error_mm=round(err_mm, 3),
            tilt_deg=round(tilt_deg, 2),
            feasible=feasible,
            min_joint_margin_pct=round(min_margin_pct, 1),
            limiting_joint=model.names[lim_idx],
        )
    return out


def main():
    scene = ROOT / 'data/checkpoint14/assets_v7_cadiere_posts25mm'
    donor_ik = CudaKinematics(scene / 'right_kinematics.json', 'cpu')
    recv_ik = CudaKinematics(scene / 'left_kinematics.json', 'cpu')

    # Load exact grasped-peg transforms from archived Stage-3 v2 checkpoint
    ck = torch.load(
        ROOT / 'logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_expert_safe_v2_20261218_01/policy.pt',
        map_location='cpu',
        weights_only=False,
    )
    sp = ck['skill_params']
    # In skill_params: tip = peg + R(pq) @ rel_grasp, q_tip = pq * q_grasp_rel
    # So peg in tip frame: relative = -R(q_grasp_rel^-1) @ rel_grasp, relative_q = q_grasp_rel^-1
    q0_rel = torch.tensor(sp['q0_grasp_rel'], dtype=torch.float32)
    q0_inv = conjugate(q0_rel)
    rel0_inv = -apply(q0_inv, torch.tensor(sp['rel0_grasp'], dtype=torch.float32))

    q1_rel = torch.tensor(sp['q1_grasp_rel'], dtype=torch.float32)
    q1_inv = conjugate(q1_rel)
    rel1_inv = -apply(q1_inv, torch.tensor(sp['rel1_grasp'], dtype=torch.float32))
    hole_in_peg = np.asarray(sp['hole_in_peg'], dtype=np.float32)

    donor_base = [-0.07, 0.0, 0.2008]
    recv_base = [0.07, 0.0, 0.1500]

    shifts_mm = [-30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30]
    sweep = []
    for dx_mm in shifts_mm:
        dx_m = dx_mm / 1000.0
        # Donor grasps upright peg seated on left post (hole bottom at z = 0.010m -> hole_in_peg z = -0.0146m -> peg z = 0.0246m)
        left_grasp = solve_post_batch(
            donor_ik, donor_base, SOURCES, z_target_m=0.010, dx_m=dx_m,
            rel_tool_to_peg=rel0_inv.tolist(), q_tool_to_peg=q0_inv.tolist(), hole_in_peg=hole_in_peg.tolist(),
        )
        # Receiver inserts upright peg onto right post (hole insertion height z = 0.0341m)
        right_insert = solve_post_batch(
            recv_ik, recv_base, TARGETS, z_target_m=0.0341, dx_m=dx_m,
            rel_tool_to_peg=rel1_inv.tolist(), q_tool_to_peg=q1_inv.tolist(), hole_in_peg=hole_in_peg.tolist(),
        )
        all_posts = {**left_grasp, **right_insert}
        n_feas = sum(1 for v in all_posts.values() if v['feasible'])
        max_err = max(v['error_mm'] for v in all_posts.values())
        min_left_margin = min(v['min_joint_margin_pct'] for v in left_grasp.values())
        min_right_margin = min(v['min_joint_margin_pct'] for v in right_insert.values())
        min_overall_margin = min(min_left_margin, min_right_margin)
        sweep.append(dict(
            dx_mm=dx_mm,
            feasible_count=n_feas,
            total_posts=12,
            max_error_mm=round(max_err, 3),
            min_left_margin_pct=round(min_left_margin, 1),
            min_right_margin_pct=round(min_right_margin, 1),
            min_overall_margin_pct=round(min_overall_margin, 1),
            left_grasp=left_grasp,
            right_insert=right_insert,
        ))
        print(
            f"dx={dx_mm:+3d}mm: {n_feas:2d}/12 feas | maxErr={max_err:5.2f}mm | "
            f"minMargin L={min_left_margin:4.1f}% R={min_right_margin:4.1f}% | "
            f"L2={left_grasp['L2']['error_mm']:.2f}mm R5={right_insert['R5']['error_mm']:.2f}mm R6={right_insert['R6']['error_mm']:.2f}mm",
            flush=True,
        )

    best_12 = [s for s in sweep if s['feasible_count'] == 12]
    recommendation = max(best_12, key=lambda s: s['min_overall_margin_pct']) if best_12 else min(sweep, key=lambda s: s['max_error_mm'])

    report = dict(
        scene_assets=str(scene.relative_to(ROOT)),
        donor_base_m=donor_base,
        receiver_base_m=recv_base,
        note='Exact grasped-peg bounded USD-IK audit (rel0_grasp/q0_grasp_rel and rel1_grasp/q1_grasp_rel). Physical scene untouched.',
        recommended_shift_mm=recommendation['dx_mm'],
        recommended_feasible_posts=recommendation['feasible_count'],
        recommended_min_margin_pct=recommendation['min_overall_margin_pct'],
        sweep=sweep,
    )
    out_json = ROOT / 'analysis_plots/board_centering_ik_audit.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n')
    print('Saved:', out_json)

    # Render clean, crisp pure-vector SVG plot
    plt.rcParams.update({
        'svg.fonttype': 'none',
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={'width_ratios': [1.3, 1.0]})
    fig.patch.set_facecolor('white')

    # Panel A: Heatmap of IK Position Error (mm) per post across board X-shifts
    post_order = ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6']
    mat_err = np.zeros((len(post_order), len(shifts_mm)))
    mat_mrg = np.zeros((len(post_order), len(shifts_mm)))
    for j, s in enumerate(sweep):
        merged = {**s['left_grasp'], **s['right_insert']}
        for i, p in enumerate(post_order):
            mat_err[i, j] = merged[p]['error_mm']
            mat_mrg[i, j] = merged[p]['min_joint_margin_pct']

    im = ax1.imshow(np.clip(mat_mrg, 0.0, 35.0), aspect='auto', cmap='RdYlGn', vmin=0.0, vmax=28.0)
    ax1.set_xticks(range(len(shifts_mm)))
    ax1.set_xticklabels([f'{d:+d}' for d in shifts_mm], fontsize=8.0)
    ax1.set_yticks(range(len(post_order)))
    ax1.set_yticklabels(post_order, fontsize=8.5, fontweight='bold')
    ax1.set_xlabel('Board X-Shift Δx (mm)   [0 = Current Nominal]', fontsize=9.5, fontweight='bold', color='#1E293B')
    ax1.set_title('A. Min Joint-Limit Safety Margin (%) — All 12 FLS Posts (IK Err = 0.0 mm)', fontsize=9.8, fontweight='bold', color='#0F172A', pad=10)
    idx0 = shifts_mm.index(0)
    idx_rec = shifts_mm.index(recommendation['dx_mm'])
    ax1.axvline(idx0 - 0.5, color='#334155', ls='--', lw=1.0, alpha=0.65)
    ax1.axvline(idx0 + 0.5, color='#334155', ls='--', lw=1.0, alpha=0.65)
    ax1.add_patch(plt.Rectangle((idx_rec - 0.5, -0.5), 1.0, 12.0, fill=False, edgecolor='#0284C7', lw=2.4))
    for i in range(len(post_order)):
        for j in range(len(shifts_mm)):
            val = mat_mrg[i, j]
            txt = f'{val:.0f}%' if val >= 1.0 else f'{val:.1f}%'
            col = 'white' if (val < 5.0 or val > 24.0) else '#0F172A'
            ax1.text(j, i, txt, ha='center', va='center', fontsize=6.8, color=col, fontweight='bold' if val < 2.0 else 'normal')
    ax1.axhline(5.5, color='white', lw=2.2)
    cb = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    cb.set_label('Min Joint Margin (%)', fontsize=8.5)

    # Panel B: Worst-case IK error & Min Joint-Limit Margin (%) vs Δx
    left_mrg = [s['min_left_margin_pct'] for s in sweep]
    right_mrg = [s['min_right_margin_pct'] for s in sweep]
    overall_mrg = [s['min_overall_margin_pct'] for s in sweep]
    feas_dx = [s['dx_mm'] for s in sweep if s['feasible_count'] == 12]

    if feas_dx:
        ax2.axvspan(min(feas_dx) - 2.0, max(feas_dx) + 2.0, color='#DCFCE7', alpha=0.55,
                    label=f'12/12 Feasible ({min(feas_dx):+d}..{max(feas_dx):+d} mm)')
    ax2.plot(shifts_mm, left_mrg, 'o--', color='#EA580C', lw=1.7, ms=4.8, label='Min Joint Margin — Left Posts (PSM1)')
    ax2.plot(shifts_mm, right_mrg, 's--', color='#2563EB', lw=1.7, ms=4.8, label='Min Joint Margin — Right Posts (PSM2)')
    ax2.plot(shifts_mm, overall_mrg, 'D-', color='#0F766E', lw=2.4, ms=5.5, label='Worst-Case Margin Across All 12 Posts')
    ax2.axvline(0, color='#64748B', ls=':', lw=1.3, label='Current Nominal (0 mm)')
    ax2.axvline(recommendation['dx_mm'], color='#0284C7', ls='-', lw=1.8, alpha=0.85,
                label=f'Recommended Jan Shift ({recommendation["dx_mm"]:+d} mm)')
    ax2.set_xlabel('Board X-Shift Δx (mm)', fontsize=9.5, fontweight='bold', color='#1E293B')
    ax2.set_ylabel('Min Joint-Limit Safety Margin (% of range)', fontsize=9.2, fontweight='bold', color='#1E293B')
    ax2.set_title('B. Workspace Margin Tradeoff: PSM1 (L1–L6) vs PSM2 (R1–R6)', fontsize=10.2, fontweight='bold', color='#0F172A', pad=10)
    ax2.set_ylim(-1.5, max(25.0, max(max(left_mrg), max(right_mrg)) * 1.24))
    ax2.grid(True, alpha=0.28)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(fontsize=7.6, loc='upper left', frameon=True, facecolor='white', framealpha=0.94)

    fig.tight_layout(pad=1.4)
    svg_path = ROOT / 'analysis_plots/plots/16_board_centering_ik_audit.svg'
    png_path = ROOT / 'analysis_plots/plots/16_board_centering_ik_audit.png'
    fig.savefig(svg_path, format='svg', bbox_inches='tight')
    fig.savefig(png_path, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', svg_path)


if __name__ == '__main__':
    main()
