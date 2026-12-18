# Paper & Reproducibility Package — Real-dVRK Visual XIRL/TCC + Expert-Safety Fine-Tuning

This directory organizes the LaTeX manuscript, bibliography, figure generator, split-screen HUD/trail video generator, and curated numerical summaries for our Real-to-Sim surgical RL project on `luigimuratore/PegTransfer`.

## Contents
- `main.tex` — IEEE ICRA / RA-L double-column LaTeX manuscript draft.
- `main.pdf` — Compiled 6-page IEEE double-column review PDF (regenerated via `python3 paper/build_review_pdf.py`).
- `build_review_pdf.py` — Builds `main.pdf` directly from the manuscript text and embedded 300 DPI figures via headless Chrome.
- `references.bib` — BibTeX references (XIRL, TCC, Discrete SAC, SIL, dVRK, SPARC, LDLJ, GEARS, Isaac Lab, SurRoL, Safety Gym).
- `results_summary.json` — Consolidated verified numerical metrics across all splits and checkpoints.
- `generate_figures.py` — Regenerates all 5 publication-quality figures (`figures/*.png` at 300 DPI and vector `figures/*.pdf`) directly from verified JSON evaluation reports and 100 Hz physics traces.
- `make_comparison_video.py` — Renders synchronized multi-column split-screen MP4 comparison videos with 3D→2D projected color-coded force trails and live mini-HUD (`phi_XIRL`, `Force`, `Command Smoothness`).
- `figures/` — Generated publication figures (`fig1`..`fig5`).

## Re-running with New Expert Surgeon Recordings
When new expert surgeon rosbags are available on the NAS:
1. Extract HD frames (read-only): `tools/peg_grasp_v2/dvrk_nas_extract_hd224.py`
2. Extract real kinematic surgical style profile: `tools/peg_grasp_v2/irl_expert_safety_metrics.py --expert-npz-dir <DIR> --output <PROFILE.json>`
3. Train Visual XIRL/TCC ensemble: `tools/peg_grasp_v2/irl_real_visual_tcc_audit.py`
4. Train Stage-2 Visual RL (`--monotonic-phi --target-entropy-ratio 0.28 --learning-starts 240 --interactions 360000`): `tools/peg_grasp_v2/irl_real_visual_tcc_experiment.py`
5. Run Stage-3 Expert-Style & Safety Lagrangian Fine-Tuning (`120k`): `tools/peg_grasp_v2/irl_expert_safety_finetune.py`
6. Regenerate all figures: `python paper/generate_figures.py`
