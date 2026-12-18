# TASK_PROGRESS — Policy Indipendente TCC/XIRL su Peg Transfer (dVRK / Isaac Sim)

Ultimo aggiornamento: 2026-12-18 — **FASI 1 (`SIL2` SIM), 2 (REAL dVRK VISUAL XIRL/TCC) E 3 (STAGE-3 EXPERT-SAFE FT + PAPER IEEE + VIDEO HUD 3-COLONNE + GITHUB) COMPLETATE E VERIFICATE**

## Obiettivo e Vincoli
- Nuova policy per peg transfer in Isaac Sim **senza richiamare la BC `checkpoint14` in inferenza** (`bc_policy_in_loop=false`, `teacher_at_inference=false`).
- Reward ricavata da dimostrazioni tramite metodo ispirato a TCC/XIRL (`object_12d` + gate di supporto) su primitive motorie fittate dalle demo (`7` skill) + Discrete-SAC + SIL solo sui rollout online propri dell'agente.
- Confronto su reset identici verificati (`max_abs_error <= 1e-4`), split disgiunti per episodio/seed, separazione chiara demo vs interazioni RL, studio generalizzazione su coppie non viste (`98751`), conformità integrale `AGENTS.md` (video frontale dal solo checkpoint archiviato, report fisico, SHA256, README + comando `scp`).
- **Solo simulatore Isaac** (mai robot fisico); un solo job GPU Isaac alla volta; non sovrascrivere mai checkpoint, sorgenti, dataset, video o report esistenti.

---

## Stato Attuale del Codice e Test Unitari
- Sorgenti attivi ripristinati in configurazione `sil2` (`diff -q` zero differenze rispetto a `logs/grasp_v2/irl_skill_dev98507_tcc_dense_sil2_k3_20261209_01/sources/`):
  - `tools/peg_grasp_v2/irl_unified_tcc_reward.py` (`object_12d`)
  - `tools/peg_grasp_v2/irl_tcc_skill_library.py` (7 skill, state 21D invariante alla distanza tra coppie, interlock `PLACE_ON_TARGET`/`RELEASE_1` su `f0_max`, `AsyncOptionEnv`)
  - `tools/peg_grasp_v2/irl_tcc_skill_rl.py` (`DiscreteSkillActor/Critic`, `SelfImitationBuffer` con `keep_mask` di progresso, `target_entropy_ratio=0.12`)
  - `tools/peg_grasp_v2/irl_tcc_skill_experiment.py` (`--fresh-evaluation`, `--save-checkpoint-dir`, `--evaluate-archived-checkpoint`, `--capture-front-video`)
  - `tools/peg_grasp_v2/test_irl_tcc_skill.py`

---

## Esperimenti Completati

### Split Dev `98507` (baseline BC `checkpoint14`: 12/12)
- `irl_skill_dev98507_tcc_dense_sil2_k3_20261209_01` (`unified_tcc_dense`, `K=3`, `240k`, seed `98831`): **8/12** (`L5->R2: 4/4, L6->R1: 2/4, L4->R3: 2/4`, fail=3, to=1, dec=93, `max_abs_error=0.0`).
- `irl_skill_dev98507_tcc_dense_sil2_k3_360k_20261209_01` (`unified_tcc_dense`, `K=3`, `360k`, seed `98831`): **8/12** (`L5->R2: 4/4, L6->R1: 3/4, L4->R3: 1/4`, fail=0, to=4, dec=142, `max_abs_error=0.0`).
- `irl_skill_dev98507_tcc_dense_sil2_k1_20261209_01` (`unified_tcc_dense`, `K=1` [3 demo totali], `240k`, seed `98831`): **7/12** (`L5->R2: 3/4, L6->R1: 4/4, L4->R3: 0/4`, fail=0, to=5, dec=252, `max_abs_error=0.0`).
- `irl_skill_dev98507_sparse_sil2_k3_20261209_01` (`sparse_outcome_matched`, `K=3`, `240k`, seed `98831`): **8/12** (`L5->R2: 4/4, L6->R1: 4/4, L4->R3: 0/4`, fail=0, to=4, dec=466, `CARRY=0`, `RELEASE_1=0`, `max_abs_error=0.0`).
- `irl_skill_dev98507_tcc_pure_sil2_k3_20261209_01` (`unified_tcc_pure` [0 bonus `+20/-2`], `K=3`, `240k`, seed `98831`): **0/12** (fail=1, to=11, `PLACE=675, RELEASE_1=129`, dec=1463, `max_abs_error=0.0`).
- `irl_skill_dev98507_bconly_sil2_k3_20261209_01` (`bc_only`, `K=3`, `0` RL, seed `98831`): **0/12** (fail=1, to=11, dec=2677, `max_abs_error=0.0`).
- `irl_skill_dev98507_bconly_sil2_k1_20261209_01` (`bc_only`, `K=1`, `0` RL, seed `98831`): **0/12** (fail=3, to=9, dec=833, `max_abs_error=0.0`).

### Split Test Vergine `98701` (baseline BC `checkpoint14`: 12/12; nessun tuning su questo seed)
- `irl_skill_test98701_tcc_dense_s98831_20261209_01` (`unified_tcc_dense`, `K=3`, `240k`, seed `98831`): **10/12** (`L5->R2: 4/4, L6->R1: 3/4, L4->R3: 3/4`, fail=2, to=0, **78 decisioni RL**, `max_abs_error=0.0`).
  - Checkpoint salvato in `logs/grasp_v2/checkpoints/independent_tcc_skill_rl_20261209_01`.
- `irl_skill_test98701_tcc_dense_s98832_20261209_01` (`unified_tcc_dense`, `K=3`, `240k`, seed `98832`): **0/12** (fail=0, to=12, dec=1362 — variabilità reale di esplorazione iniziale tra seed a 240k).
- `irl_skill_test98701_sparse_s98831_20261209_01` (`sparse_outcome_matched`, `K=3`, `240k`, seed `98831`): **8/12** (`L5->R2: 4/4, L6->R1: 4/4, L4->R3: 0/4`, fail=0, to=4, dec=525, `CARRY=0`, `RELEASE_1=0`).
- `irl_skill_test98701_tcc_pure_s98831_20261209_01` (`unified_tcc_pure`, `K=3`, `240k`, seed `98831`): **0/12** (fail=0, to=12, dec=1373).
- `irl_skill_test98701_bconly_s98831_20261209_01` (`bc_only`, `K=3`, `0` RL, seed `98831`): **0/12** (fail=2, to=10, dec=2144, `GRASP_0=2108, LIFT_0=36`, `max_abs_error=0.0`).

### Split Test Vergine `98702` (baseline BC `checkpoint14`: 12/12; nessun tuning su questo seed)
- `irl_skill_test98702_archived_eval_20261209_01` (cross-seed eval checkpoint archiviato `independent_tcc_skill_rl_20261209_01`, `0` RL): **5/12** (`L5->R2: 2/4, L6->R1: 1/4, L4->R3: 2/4`, fail=5, to=2, dec=116, med 63,84 s, Fmax=0,596 N, `max_abs_error=0.0`).
- `irl_skill_test98702_bconly_s98833_20261209_01` (`bc_only`, `K=3`, `0` RL, seed `98833`): **0/12** (fail=0, to=12, dec=1554, `PLACE_ON_TARGET=1298, RELEASE_1=0`, `max_abs_error=0.0`).
- `irl_skill_test98702_tcc_dense_s98833_20261209_01` (`unified_tcc_dense`, `K=3`, `240k`, seed `98833`): **11/12** (`L5->R2: 4/4, L6->R1: 4/4, L4->R3: 3/4`, fail=1 [Fmax=1,151 N su L4->R3], to=0, dec=79, med 33,36 s vs 65,23 s BC, hole=0,017 mm, `max_abs_error=0.0`).

### Studio Generalizzazione Coppie Non Viste `98751` (`L5->R1`, `L6->R2`, `L4->R2`; baseline BC `checkpoint14`: 0/12)
- `irl_skill_unseen98751_zeroshot_20261209_01` (zero-shot eval checkpoint archiviato `independent_tcc_skill_rl_20261209_01`, `0` RL su coppie non viste, `--allow-heldout-pairs`): **8/12** (`L5->R1: 4/4, L6->R2: 2/4, L4->R2: 2/4`, fail=4, to=0, dec=76, med 38,30 s vs 180,00 s BC, hole=0,001 mm, Fmax=0,712 N, `max_abs_error=0.0`).
- `irl_skill_unseen98751_tcc_adapt_20261209_01` (RL online from-scratch `unified_tcc_dense`, `240k`, seed `98841`, `--allow-heldout-pairs`): **0/12** (fail=0, to=12, dec=1556, `GRASP_1=12, CARRY=0, PLACE=932, RELEASE_1=516`, 1 handover, `max_abs_error=0.0`).
- `irl_skill_unseen98751_sparse_adapt_20261209_01` (RL online from-scratch `sparse_outcome_matched`, `240k`, seed `98841`, `--allow-heldout-pairs`): **0/12** (fail=0, to=12, dec=160, `GRASP_0=28, LIFT_0=132`, tutte le skill successive `=0`, 0 handover, `max_abs_error=0.0`).

---

## Attività Rimanenti (in ordine)
1. **Completare Split Test Vergine `98701` & `98702`**:
   - [x] `98701` `bc_only` seed `98831` (`0` RL) -> `irl_skill_test98701_bconly_s98831_20261209_01` (**0/12**)
   - [x] `98702` Cross-seed eval del checkpoint archiviato (`independent_tcc_skill_rl_20261209_01`, `0` RL) -> `irl_skill_test98702_archived_eval_20261209_01` (**5/12**)
   - [x] `98702` `bc_only` seed `98833` (`0` RL) -> `irl_skill_test98702_bconly_s98833_20261209_01` (**0/12**)
   - [x] `98702` `unified_tcc_dense` seed `98833` (`240k`) -> `irl_skill_test98702_tcc_dense_s98833_20261209_01` (**11/12**)
2. **Studio Generalizzazione Coppie Non Viste (`98751`: `L5->R1`, `L6->R2`, `L4->R2`, baseline BC `0/12`)**:
   - [x] Zero-shot eval del checkpoint archiviato (`--allow-heldout-pairs`, `0` RL) -> `irl_skill_unseen98751_zeroshot_20261209_01` (**8/12**)
   - [x] Adattamento RL online con TCC (`unified_tcc_dense`, `240k`, seed `98841`) -> `irl_skill_unseen98751_tcc_adapt_20261209_01` (**0/12**)
   - [x] Adattamento RL online controllo sparse (`sparse_outcome_matched`, `240k`, seed `98841`) -> `irl_skill_unseen98751_sparse_adapt_20261209_01` (**0/12**)
3. **Confronti Ufficiali `irl_compare_policy_reports.py`**:
   - [x] Generati tutti i 18 report appaiati (`paired_comparison.json`) per dev (`98507`), test vergine (`98701`, `98702`) e coppie non viste (`98751`).
4. **Conservazione Checkpoint & Video Frontale (`AGENTS.md`)**:
   - [x] Verificati tutti gli SHA256 in `logs/grasp_v2/checkpoints/independent_tcc_skill_rl_20261209_01/manifest.json`
   - [x] Raccolta baseline video BC 1-episodio su seed vergine `98703` (`logs/grasp_v2/irl_video_baseline_seed98703_20261209_01`, `L5->R2`, successo, 6356 step, validato)
   - [x] Registrato video episodio completo visuale frontale dal solo checkpoint archiviato (`logs/grasp_v2/irl_skill_video_seed98703_20261209_01`: `L5->R2`, **successo** 33,56 s / 3356 step, 839 frame, 6 decisioni RL, foro 0,00091 mm, Fmax 0,357 N, `bc_policy_in_loop=false`)
   - [x] Copiato video verificato in `logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.mp4` + report in `logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.evaluation.json`
   - [x] Verificato con `irl_video_verification.verify_episode_video` (`ffprobe` + decodifica `ffmpeg -f null -`) + ispezione visiva di 4 frame PNG estratti (`frame_01_start.png` .. `frame_04_end.png`)
   - [x] Salvati metadati SHA256 in `logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01_metadata.json`
   - [x] Aggiunti percorso video, metadati e comando `scp` SSH in `README.md`
5. **Documentazione Finale & Validazione Completa**:
   - [x] Scritta documentazione scientifica completa `docs/POLICY_INDIPENDENTE_TCC_20261209.md` (+ riferimento incrociato in `docs/DIAGNOSI_REWARD_ESPLORAZIONE_20261203.md`)
   - [x] Riepilogo finale in italiano con link `file://`, tabelle complete, dichiarazioni esplicite, limiti e sezione "Cosa non è stato verificato".

---

## Fase 2 — Visual XIRL/TCC da Registrazioni Reali dVRK del Chirurgo (Locale `96×96` + NAS HD `224×224`)
- **Nuovi moduli isolati (sorgenti bloccati `SIL2` intatti)**:
  - `tools/peg_grasp_v2/irl_real_visual_tcc.py`, `tools/peg_grasp_v2/test_irl_real_visual_tcc.py` (57 test + 3 sottotest passati), `tools/peg_grasp_v2/irl_real_visual_tcc_audit.py`, `tools/peg_grasp_v2/irl_real_visual_tcc_experiment.py`, `tools/peg_grasp_v2/dvrk_nas_extract_hd224.py`.
- **Stage 2A — Locale `96×96` (`fisso_5_8`, 8 video reali puliti, zero frame Isaac nel TCC)**:
  - [x] Audit offline + ensemble 5 seed `logs/grasp_v2/irl_real_visual_tcc_seedcheck_20261216_01/real_dvrk_visual_tcc_ensemble5.pt` (Reale→Reale `+0,831`, zero-shot Reale→Isaac `+0,710`, margine `+0,053`).
  - [x] Smoke test camera live RTX `logs/grasp_v2/irl_real_vis_camera_smoke_20261216_02/`.
  - [x] RL `98701` seed `98831` `real_visual_tcc_dense` run 1 (`irl_real_vis_test98701_tcc_dense_s98831_20261216_02`): **7/12** (`L5->R2: 3/4, L6->R1: 3/4, L4->R3: 1/4`, 0 fail, 5 TO, `10/34` train).
  - [x] RL `98701` seed `98831` `real_visual_tcc_pure` (`irl_real_vis_test98701_tcc_pure_s98831_20261216_01`): **0/12** (0 fail, 12 TO, conferma necessità bonus terminali).
  - [x] RL `98701` seed `98831` `real_visual_tcc_dense` run 2 archiviato (`irl_real_vis96_test98701_tcc_dense_s98831_ckpt_20261217_01`): **6/12** (`L5->R2: 4/4` [100%, 32,93 s, 0,0006 mm, 0,416 N], `L6->R1: 2/4`, `L4->R3: 0/4`, `12/36` train) → checkpoint `logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_rl_20261217_01`.
  - [x] Video frontale verificato (`98703`, `L5->R2`, **successo** 31,92 s / 798 frame, foro 0,00050 mm, Fmax 0,367 N, 5 frame ispezionati): `logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01.mp4` + `.evaluation.json` + `_metadata.json`.
- **Stage 2B — NAS HD `224×224` (`mitic@100.65.93.20:/mnt/mitic-nas/GIGI/dVRK_Isaac/rosbags/`, sola lettura)**:
  - [x] Estratte 21 rosbag native `1920×1080 → 224×224` (80 frame/ep) in `logs/dvrk_real_hd224_20261217_01/manifest.json`.
  - [x] Audit offline HD 5 seed (`logs/grasp_v2/irl_real_hd224_tcc_audit_20261217_01/audit_report.json`): `hd224_fixed8` `+0,888` Reale / `+0,622` Isaac su 5 successi (`-0,29/-0,37` negativi); `hd224_multipair14` (`+0,035`) e `hd224_balanced9` (`-0,278`) degradati per differenza zoom/luminosità tra sessioni 29 ott e 3 nov.
  - [x] RL `98701` seed `98831` `hd224_fixed8` (`irl_real_hd224_test98701_tcc_dense_s98831_20261217_01`): **0/12** (`0/39` train, 3 fail, 9 TO, `GRASP_0=0` → diagnosticato *HD empty-arm visual reward hacking*) → checkpoint diagnostico `logs/grasp_v2/checkpoints/real_dvrk_hd224_visual_tcc_rl_20261217_01`.
  - [x] Video frontale diagnostico verificato (`98703`, `L5->R2`, timeout 180,0 s / 4.500 frame, `GRASP_0=0`, `frame_mid_empty_arm.png` ispezionato): `logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01.mp4` + `.evaluation.json` + `_metadata.json`.
- **Stage 2C — Compimento completo del task (`--monotonic-phi` + `--target-entropy-ratio 0.28` + `--learning-starts 240`, `360k`, `real_dvrk_visual_tcc_mono_rl_20261217_01`)**:
  - [x] Audit board-ROI (12 configurazioni) con controllo negativo `empty_arm_hack`: `logs/grasp_v2/irl_real_boardroi_audit_20261217_01/audit_report.json`.
  - [x] Diagnosi su dev `98507` (`mp14_c37` `0/12`, `vis96_480k` `0/74` per collasso `alpha->0.020`) e aggiunta `--monotonic-phi` in `VisualAsyncOptionEnv` (`58 passed, 3 subtests passed`, `SIL2` intatto).
  - [x] Validazione dev `98507` (`irl_real_vis96_mono_ent28_dev98507_360k_s98831_20261217_01`): **9/12** (`L5: 3/4, L6: 3/4, L4: 3/4`, **0 fail**, Fmax 0,569 N, 45,42 s, `paired_comparison.json`).
  - [x] Test vergine `98701` bloccato (`irl_real_vis96_mono_ent28_test98701_360k_s98831_20261217_01`): **11/12** (`L5: 4/4, L6: 3/4, L4: 4/4`, **0 fail**, Fmax 0,457 N, 35,90 s, foro 0,00135 mm, `paired_comparison.json`) → checkpoint `logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_mono_rl_20261217_01`.
  - [x] Cross-seed vergine `98702` (`irl_real_vis96_mono_test98702_archived_eval_20261217_01`, `0` RL): **11/12** (`L5: 4/4, L6: 3/4, L4: 4/4`, **0 fail**, Fmax 0,564 N, 35,82 s, foro 0,00092 mm, `paired_comparison.json`).
  - [x] Zero-shot coppie non viste `98751` (`irl_real_vis96_mono_unseen98751_zeroshot_20261217_01`, `0` RL, `--allow-heldout-pairs`): **9/12** (`L5->R1: 3/4, L6->R2: 3/4, L4->R2: 3/4`, 1 fail `1,005 N` vs BC `0/12`, `paired_comparison.json`).
  - [x] Video frontale verificato (`98703`, `L5->R2`, **successo** 36,48 s / 912 frame, foro 0,049 mm, Fmax 0,367 N, 4 frame chiave ispezionati): `logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01.mp4` + `.evaluation.json` + `_metadata.json`.
- **Documentazione & Integrità Fase 2**:
  - [x] Aggiornati `docs/POLICY_REALE_VISUAL_XIRL_20261216.md`, `README.md` (con comandi `scp` per tutti e 3 i checkpoint) e `TASK_PROGRESS.md`.

---

## Fase 3 — Stage-3 Expert-Style & Safety Fine-Tuning, Figure & Paper IEEE, Video HUD 3-Colonne, GitHub
- **Nuovi moduli isolati e test (`pytest`: 61 passed, 3 subtests passed; 4 sorgenti `SIL2` intatti)**:
  - `tools/peg_grasp_v2/irl_expert_safety_metrics.py`, `tools/peg_grasp_v2/irl_expert_safety_finetune.py`, `tools/peg_grasp_v2/test_irl_expert_safety.py`.
- **Profilo stile chirurgico reale dVRK**: `logs/grasp_v2/irl_expert_style_profile_20261218_01.json` (`SPARC=-215.2`, `LDLJ=-21.7`, `slowdown=0.73`).
- **Training & Valutazione 4-Split Stage-3 (`real_dvrk_visual_tcc_expert_safe_20261218_01`)**:
  - [x] Dev `98507` (`120k`): **`12/12` (`100%`)**, **`0` fail**, `0` TO, `Fmax=0,412 N`, `SPARC=-218,3`, `cmdRms=0,0537` → checkpoint `logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_expert_safe_20261218_01`.
  - [x] Test vergine `98701` (`--record-traces` vs Base Stage-2 100 Hz trace): **`9/12`**, **`0` fail** (vs `1` fail Base `1,129 N`), impulso forza `>0,38 N` **−83,2%** (`0,609 → 0,102 N·s`), ruvidezza comandi **−16,1%** (`0,0638 → 0,0535`), vel. vicino peg **−8,4%**.
  - [x] Cross-seed `98702`: **`7/12`**, **`0` fail**, `5` TO (`succ Fmax=0,412 N, SPARC=-204,7`).
  - [x] Zero-shot coppie non viste `98751`: **`8/12`**, **`0` fail**, `4` TO (`succ Fmax=0,421 N, SPARC=-215,1`, vs BC `0/12`).
  - [x] Totale 48 episodi: **`0/48` fallimenti fisici (`0,0%`)**.
- **Video Certificati Stage-3 & Split-Screen 3-Colonne con HUD**:
  - [x] Video successo completo (`98507`, `L5→R2`, `35,38 s`, `Fmax=0,374 N`, `force_excess=0,000 N·s`): `logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_20261218_01.mp4` + `.evaluation.json` + `_metadata.json`.
  - [x] Video diagnostico timeout `98703` (`0` fail, `Fmax=0,565 N`): `logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_20261218_01_seed98703_timeout.mp4` + metadata.
  - [x] Video sincronizzato Base Stage-2 + traccia 100 Hz su `irl_video_baseline_20261204_01` (`35,21 s`, `Fmax=0,373 N`, `cmdRms=0,0643`).
  - [x] Video comparativo split-screen 3-colonne con scie di forza colorate + live HUD (`1920×532`, 36,0 s, H.264 `yuv420p`, decodifica + 2 frame ispezionati): `logs/grasp_v2/videos/comparison_hd224_vs_xirl_vs_expertsafe_20261218_01.mp4` + `_metadata.json`.
- **Paper IEEE, Figure, Video Robustness & GitHub**:
  - [x] Bozza completa `paper/main.tex`, PDF compilato 6 pagine `paper/main.pdf` (`paper/build_review_pdf.py`, tutte le 6 pagine ispezionate visivamente), `paper/references.bib`, `paper/results_summary.json`, e tutte le 5 figure `paper/figures/fig1..fig5.{png,pdf}`.
  - [x] Video stress-test di robustness multi-posizione e randomizzato (6 episodi, `±0,50 mm` XY [2×], `±5,0°` yaw [5×], coppie note + unseen + OOD `L2->R4`, `4/6` successi, `5/6` handover, `6/6` prese, `0/6` fallimenti fisici): `logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01_robustness_multipos_rand_v2.mp4` + `.evaluation.json` + `_metadata.json` (`tools/peg_grasp_v2/irl_real_visual_robustness_video.py`).
- **High-DR 20-Configurazioni Raggiungibili & Video BC vs XIRL vs Expert-Safe**:
  - [x] Video comparativo 3-colonne **BC (`RLclassic.mp4`, 64,9 s) vs Stage-2 Real Visual XIRL (35,2 s) vs Stage-3 Expert-Safe (35,4 s)** con scie di forza e live HUD (`tools/peg_grasp_v2/render_bc_xirl_expertsafe_comparison.py`, `paper/` bloccato e intatto): `logs/grasp_v2/videos/comparison_bc_vs_xirl_vs_expertsafe_20261218_01.mp4` + `_metadata.json`.
  - [x] Audit CUDA IK su tutti i 12 pioli (`L1, L3, L4, L5, L6 × R1..R6` `err=0,000 mm`) e training warm-start `240k` su 20 configurazioni raggiungibili con 3× XY (`±0,75 mm`) + 5× yaw (`±5,0°`) (`tools/peg_grasp_v2/irl_real_visual_tcc_highdr_train.py`): checkpoint `logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_highdr_multiconfig_rl_20261218_01` (`33/45` train, `10/12` su `98751`, `8/12` su `98701`).
  - [x] Video frontale certificato High-DR multi-posizione (`seed 98952`, `±0,75 mm`, `±5,0°`, 6 episodi su `L5->R2, L6->R1, L4->R3, L1->R4, L3->R2, L4->R2`): **`6/6` (`100%`), `0` fail, `0` TO, `Fmax ≤ 0,396 N`, foro `≤ 0,0021 mm`** → `logs/grasp_v2/videos/real_dvrk_visual_tcc_highdr_multiconfig_rl_20261218_01_v2.mp4` + `.evaluation.json` + `_metadata.json`.
- **Stage-3 v2 Phase-Aware Expert-Safe, Video 3-Colonne v2 (tutti live con scie + HUD chiaro) & Max-DR 1,0 mm Stress-Test**:
  - [x] Registrato video live BC `checkpoint14` su `irl_video_baseline_20261204_01` (`63,79 s` esatti, `Fmax=0,543 N`, `SPARC=-378,4`) + estratta traccia 100 Hz.
  - [x] Addestrato e archiviato **Stage-3 v2 Phase-Aware** (`tools/peg_grasp_v2/irl_expert_safety_finetune_v2.py` → `logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_expert_safe_v2_20261218_01`): **`11/12` su `98701`** (`succ Fmax=0,270 N`, `cmdRms=0,0120` [−81%], `SPARC=-216,2`), **`11/12` su `98702`** (`0` fail), **`12/12` (`100%`) zero-shot su `98751`** (`0` fail, `0` TO, `Fmax=0,289 N`) → **`34/36` (`94,4%`) vergini totali**!
  - [x] Stress-test al limite fisico del foro (`±1,00 mm` XY [4×] + `±5,0°` yaw [5×], `tools/peg_grasp_v2/irl_dr_robustness_sweep.py`, seed `98991`): **Stage-3 v2 `12/12` (`100%`, `0` fail, `Fmax=0,273 N`)** vs Stage-2 `11/12` (`1` fail, `1,006 N`) vs High-DR 20-cfg `8/12` (`0` fail, `4` TO).
  - [x] Video frontale certificato Stage-3 v2 (`real_dvrk_visual_tcc_expert_safe_v2_20261218_01.mp4`, `36,92 s`, `Fmax=0,267 N`, `cmdRms=0,0124`) + Video 3-colonne v2 con scie su tutte e 3 le colonne e HUD chiaro (`comparison_bc_vs_xirl_vs_expertsafe_v2_20261218_01.mp4`, `tools/peg_grasp_v2/render_3col_v2_clear_hud.py`).
  - [x] Aggiornati `README.md`, `TASK_PROGRESS.md` e pushati su `https://github.com/luigimuratore/PegTransfer.git` (`main`, `paper/` intatto).
