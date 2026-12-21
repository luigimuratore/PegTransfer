#!/usr/bin/env python3
"""Generate pure-vector SVG visualizing the exact mathematical anatomy and real-episode profile
of the Stage-2 Visual XIRL/TCC + Stage-3 v2 Phase-Aware Lagrangian Reward Function.

Output:
  - analysis_plots/plots/17_reward_function_anatomy.svg
  - analysis_plots/plots/17_reward_function_anatomy.png
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = ROOT / 'analysis_plots/plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    plt.rcParams.update({
        'svg.fonttype': 'none',
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    fig.patch.set_facecolor('white')
    ax1, ax2, ax3, ax4 = axes.flat

    # --- Panel A: Force Shaping + Lagrangian Safety Cliff vs Peak Force F_peak ---
    f = np.linspace(0.0, 0.62, 400)
    r_f_style = np.exp(-6.0 * np.maximum(f - 0.28, 0.0))  # weight 2.5 * (1/2.5) = 1.0
    # Approximate mean excess ~ 0.35 * peak excess during contact option for visualization
    c_force = np.maximum(f - 0.31, 0.0) + 2.5 * 0.35 * np.maximum(f - 0.31, 0.0)
    r_f_lam3 = r_f_style - 3.0 * c_force
    r_f_lam8 = r_f_style - 8.0 * c_force

    ax1.axvspan(0.0, 0.28, color='#DCFCE7', alpha=0.55, label='Gentle-Grip Plateau (≤ 0.28 N)')
    ax1.axvline(0.31, color='#DC2626', ls='--', lw=1.3, label='Lagrangian Barrier Threshold (0.31 N)')
    ax1.plot(f, r_f_style, color='#059669', lw=1.8, ls=':', label='Style Term: exp(−6 [F − 0.28]₊)')
    ax1.plot(f, r_f_lam3, color='#0284C7', lw=2.3, label='Net Force Reward (λ_F = 3.0, init)')
    ax1.plot(f, r_f_lam8, color='#7C3AED', lw=1.8, ls='-.', label='Net Force Reward (λ_F = 8.0, adapted)')
    # Real policy operating points on Virgin 98701
    for lbl, fx, col, tx, ty in (
        ('Stage-3 v2/v3.1\n(0.27 N)', 0.27, '#059669', 0.14, 1.32),
        ('Stage-2\n(0.37 N)', 0.37, '#D97706', 0.40, 0.68),
        ('BC\n(0.54 N)', 0.54, '#DC2626', 0.47, -0.40),
    ):
        fy = float(np.exp(-6.0 * max(fx - 0.28, 0.0)) - 3.0 * (1.875 * max(fx - 0.31, 0.0)))
        ax1.scatter([fx], [fy], color=col, s=58, zorder=6, edgecolor='#0F172A', lw=0.8)
        ax1.annotate(lbl, (fx, fy), xytext=(tx, ty),
                     fontsize=7.6, fontweight='bold', color=col,
                     arrowprops=dict(arrowstyle='->', color=col, lw=1.0))
    ax1.axhline(0.0, color='#94A3B8', lw=0.8)
    ax1.set_xlim(0.0, 0.62)
    ax1.set_ylim(-2.2, 1.72)
    ax1.set_xlabel('Option Peak Contact Force  F_peak (N)', fontsize=9.2, fontweight='bold')
    ax1.set_ylabel('Force Reward Contribution', fontsize=9.2, fontweight='bold')
    ax1.set_title('A. Force Reward & Lagrangian Penalty Shape (F_safe = 0.31 N)', fontsize=10.0, fontweight='bold', color='#0F172A', pad=8)
    ax1.grid(True, alpha=0.25)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(fontsize=7.2, loc='lower left', frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel B: Command Roughness Shaping + Hinge Cost vs du_rms ---
    du = np.linspace(0.0, 0.08, 400)
    r_du_style = np.exp(-12.0 * du)
    c_rough = np.maximum(du - 0.020, 0.0)
    r_du_net = r_du_style - 2.5 * c_rough
    r_du_hi = r_du_style - 8.0 * c_rough

    ax2.axvspan(0.0, 0.020, color='#DBEAFE', alpha=0.50, label='Smooth Target Band (≤ 0.020)')
    ax2.axvline(0.020, color='#DC2626', ls='--', lw=1.3, label='Roughness Hinge (0.020)')
    ax2.plot(du, r_du_style, color='#059669', lw=1.8, ls=':', label='Style Term: exp(−12 · Δu_rms)')
    ax2.plot(du, r_du_net, color='#0284C7', lw=2.3, label='Net Roughness Reward (λ_R = 2.5)')
    ax2.plot(du, r_du_hi, color='#7C3AED', lw=1.8, ls='-.', label='Net Roughness Reward (λ_R = 8.0)')
    for lbl, dx, col, dy in (
        ('Stage-3 v2\n(0.012)', 0.012, '#059669', 0.16),
        ('BC\n(0.043)', 0.043, '#D97706', 0.22),
        ('Stage-2\n(0.064)', 0.064, '#DC2626', 0.24),
    ):
        dy_val = float(np.exp(-12.0 * dx) - 2.5 * max(dx - 0.020, 0.0))
        ax2.scatter([dx], [dy_val], color=col, s=58, zorder=6, edgecolor='#0F172A', lw=0.8)
        ax2.annotate(lbl, (dx, dy_val), xytext=(dx - 0.006, dy_val + dy),
                     fontsize=7.6, fontweight='bold', color=col,
                     arrowprops=dict(arrowstyle='->', color=col, lw=1.0))
    ax2.axhline(0.0, color='#94A3B8', lw=0.8)
    ax2.set_xlim(0.0, 0.08)
    ax2.set_ylim(-0.35, 1.22)
    ax2.set_xlabel('Command Roughness  Δu_rms (||u_t − u_{t−1}||)', fontsize=9.2, fontweight='bold')
    ax2.set_ylabel('Smoothness Reward Contribution', fontsize=9.2, fontweight='bold')
    ax2.set_title('B. Smoothness Reward & Roughness Hinge (Tremor Suppression)', fontsize=10.0, fontweight='bold', color='#0F172A', pad=8)
    ax2.grid(True, alpha=0.25)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(fontsize=7.2, loc='lower left', frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel C: Near-Peg Approach Velocity Shaping vs v_near (mm/s) ---
    v_mm = np.linspace(0.0, 28.0, 400)
    v_m = v_mm / 1000.0
    r_vel = 0.5 * np.exp(-80.0 * np.maximum(v_m - 0.004, 0.0))

    ax3.axvspan(0.0, 4.0, color='#DCFCE7', alpha=0.55, label='Expert Micro-Approach Band (≤ 4 mm/s)')
    ax3.plot(v_mm, r_vel, color='#0284C7', lw=2.5, label='Near-Peg Term: 0.5 · exp(−80 [v_near − 0.004]₊)')
    for lbl, vx, col, tx, ty in (
        ('Stage-3 v2/v3.1\n(~5.3 mm/s)', 5.3, '#059669', 1.2, 0.23),
        ('Stage-2\n(~10.5 mm/s)', 10.5, '#D97706', 13.0, 0.36),
        ('Fast Unregulated\n(20 mm/s)', 20.0, '#DC2626', 17.5, 0.26),
    ):
        vy = float(0.5 * np.exp(-80.0 * max(vx/1000.0 - 0.004, 0.0)))
        ax3.scatter([vx], [vy], color=col, s=58, zorder=6, edgecolor='#0F172A', lw=0.8)
        ax3.annotate(lbl, (vx, vy), xytext=(tx, ty),
                     fontsize=7.6, fontweight='bold', color=col,
                     arrowprops=dict(arrowstyle='->', color=col, lw=1.0))
    ax3.set_xlim(0.0, 28.0)
    ax3.set_ylim(0.0, 0.62)
    ax3.set_xlabel('Near-Peg Tip Speed  v_near (mm/s)  [within 18 mm of peg]', fontsize=9.2, fontweight='bold')
    ax3.set_ylabel('Approach Velocity Reward', fontsize=9.2, fontweight='bold')
    ax3.set_title('C. Phase-Aware Near-Peg Approach Shaping (Gentle Interaction)', fontsize=10.0, fontweight='bold', color='#0F172A', pad=8)
    ax3.grid(True, alpha=0.25)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.legend(fontsize=7.6, loc='upper right', frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel D: Real 100 Hz Episode Trace: Visual XIRL Potential phi(I_t) & Option Reward Decomposition ---
    tr_v2 = np.load(ROOT / 'logs/grasp_v2/irl_expert_safety_v2_eval_test98701_20261218_01/traces/ep_00.npz')
    tr_s2_path = ROOT / 'logs/grasp_v2/irl_real_vis96_mono_base_trace_test98701_20261218_01/traces/ep_00.npz'
    t_v2 = np.arange(len(tr_v2['phi'])) * 0.01
    phi_v2 = tr_v2['phi']
    sk_v2 = tr_v2['skill']

    # Compute per-option cumulative Visual TCC + Style - Cost reward on real trace
    def option_cum_reward(tr, lam_f=3.0, lam_r=2.5):
        sk = tr['skill']
        phi = tr['phi']
        fmax = np.maximum(tr['f0_max'], tr['f1_max'])
        u = tr['motor_cmd']
        pose_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        du_sq = np.sum(np.diff(u[:, pose_idx], axis=0, prepend=u[:1, pose_idx]) ** 2, axis=1)
        # Segment into skill transitions
        cuts = [0] + [k for k in range(1, len(sk)) if sk[k] != sk[k - 1]] + [len(sk)]
        ts, cum_base, cum_full = [0.0], [0.0], [0.0]
        b_acc, f_acc = 0.0, 0.0
        for a, b in zip(cuts[:-1], cuts[1:]):
            is_last = (b == len(sk))
            p0 = float(phi[a])
            p1 = 1.0 if is_last else float(phi[b - 1])
            r_base = 10.0 * (p1 - p0) - 0.15 * (1.0 - np.clip(p1, 0.0, 1.0)) + (20.0 if is_last else 0.0)
            f_seg = fmax[a:b]
            fp = float(f_seg.max()) if len(f_seg) else 0.0
            f_exc = np.maximum(f_seg - 0.31, 0.0)
            cf = max(fp - 0.31, 0.0) + 2.5 * float(f_exc.mean()) if len(f_seg) else 0.0
            du_rms = float(np.sqrt(np.mean(du_sq[a:b]))) if b > a else 0.0
            cr = max(du_rms - 0.020, 0.0)
            r_st = (np.exp(-12.0 * du_rms) + np.exp(-6.0 * max(fp - 0.28, 0.0)) + 0.5) / 2.5
            r_full = r_base + 2.5 * r_st - lam_f * cf - lam_r * cr
            b_acc += r_base
            f_acc += r_full
            ts.append(b * 0.01)
            cum_base.append(b_acc)
            cum_full.append(f_acc)
        return np.array(ts), np.array(cum_base), np.array(cum_full)

    ts_v2, cb_v2, cf_v2 = option_cum_reward(tr_v2)
    ax4_r = ax4.twinx()

    l1, = ax4.plot(t_v2, phi_v2, color='#0284C7', lw=2.3, label='Visual XIRL Potential φ(I_t) ∈ [0,1]')
    # Mark final terminal jump to 1.0
    ax4.scatter([t_v2[-1]], [1.0], color='#0284C7', s=42, zorder=6)
    l2, = ax4_r.step(ts_v2, cb_v2, where='post', color='#64748B', lw=1.9, ls='--', label='Cum. Stage-2 Base Reward (TCC + Term)')
    l3, = ax4_r.step(ts_v2, cf_v2, where='post', color='#059669', lw=2.3, label='Cum. Stage-3 v2 Total Reward (+Style −Cost)')

    if tr_s2_path.exists():
        tr_s2 = np.load(tr_s2_path)
        ts_s2, _, cf_s2 = option_cum_reward(tr_s2)
        l4, = ax4_r.step(ts_s2, cf_s2, where='post', color='#DC2626', lw=1.8, ls=':', label='Stage-2 Evaluated Under Stage-3 Reward')
        lines = [l1, l2, l3, l4]
    else:
        lines = [l1, l2, l3]

    # Annotate key skill phases along bottom
    phase_labels = [(3.4, 'GRASP₀'), (11.5, 'LIFT₀'), (21.5, 'GRASP₁'), (27.2, 'RET₀'), (32.8, 'CARRY/INS₁')]
    for tx, pl in phase_labels:
        if tx < t_v2[-1]:
            ax4.text(tx, 0.03, pl, ha='center', va='bottom', fontsize=6.8, fontweight='bold',
                     color='#334155', bbox=dict(boxstyle='round,pad=0.18', facecolor='#F1F5F9', edgecolor='#CBD5E1', lw=0.6))

    ax4.set_xlabel('Real Episode Time (s)  [Virgin 98701, ep_00 L5→R2]', fontsize=9.2, fontweight='bold')
    ax4.set_ylabel('Monotonic Visual XIRL Potential φ(I_t)', fontsize=9.0, fontweight='bold', color='#0284C7')
    ax4_r.set_ylabel('Cumulative Episode Reward', fontsize=9.0, fontweight='bold', color='#059669')
    ax4.set_ylim(0.0, 1.10)
    ax4_r.set_ylim(-5.0, 48.0)
    ax4.set_title('D. Real Episode: Visual XIRL φ(I_t) & Cumulative Reward Breakdown', fontsize=10.0, fontweight='bold', color='#0F172A', pad=8)
    ax4.grid(True, alpha=0.25)
    ax4.spines['top'].set_visible(False)
    ax4_r.spines['top'].set_visible(False)
    ax4.legend(lines, [l.get_label() for l in lines], fontsize=7.0, loc='upper left', frameon=True, facecolor='white', framealpha=0.94)

    fig.suptitle('Anatomy of the Hierarchical Safe-Surgical RL Reward Function (Stage-2 Visual XIRL/TCC + Stage-3 v2 Lagrangian)',
                 fontsize=11.4, fontweight='bold', color='#0F172A', y=1.01)
    fig.tight_layout(pad=1.3)
    out = PLOTS_DIR / '17_reward_function_anatomy.svg'
    fig.savefig(out, format='svg', bbox_inches='tight')
    fig.savefig(out.with_suffix('.png'), format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    main()
