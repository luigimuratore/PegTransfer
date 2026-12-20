# SafeSurg-Bench

Standalone clinical & kinematic safety evaluation suite bridging **Isaac Sim 100 Hz traces** and **real dVRK rosbag extracts**.

## Supported Literature Metrics
- **FLS**: Completion Time (`s`), Drop/Failure Rate, Out-of-View (`OOV%`).
- **Force Safety (Abiri 2019 / King 2009 / Soft-Tissue FTP)**: Peak Grip Force (`N`), Total & Excess Force-Time Product (`FTP = ∫ F dt` in `N·s`).
- **Smoothness (Balasubramanian 2015 / Hogan & Sternad 2009)**: `SPARC`, `LDLJ`, Command Roughness (`RMS Δu`).
- **GEARS / Hung APMs**: 3D Tip Path Length (`cm`), Workspace Convex-Hull Volume (`cm³`), Bimanual Coordination Ratio, Min Inter-Tool Clearance (`mm`).
- **Hard Safety / CBF Audits**: Min Obstacle Clearance (`mm`), Violation Steps, Max Penetration (`mm`).

## Quick Usage

```bash
# Audit Isaac 100 Hz episode traces (successful episodes only)
python -m safesurg_bench audit-isaac \
  --traces-dir logs/grasp_v2/irl_expert_safety_v2_eval_test98701_20261218_01/traces \
  --report-json logs/grasp_v2/irl_expert_safety_v2_eval_test98701_20261218_01/rl_probe.json \
  --only-success

# Extract expert surgeon reference profile from real dVRK .npz episodes
python -m safesurg_bench profile-dvrk \
  --dvrk-dir logs/dvrk_fisso_extract_20261217_01 \
  --out-json analysis_plots/expert_profile.json
```
