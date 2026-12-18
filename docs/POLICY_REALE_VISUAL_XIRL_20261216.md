# Visual XIRL/TCC da dimostrazioni reali dVRK del chirurgo → RL in Isaac Sim

Data: 16–17 dicembre 2026.  
Workspace: `/home/francesco/Documents/GIGI/i4h-workflows`.  
Nessuna modifica ai sorgenti bloccati `SIL2` (`irl_unified_tcc_reward.py`, `irl_tcc_skill_library.py`, `irl_tcc_skill_rl.py`, `irl_tcc_skill_experiment.py`) né al robot fisico dVRK (accesso al PC dVRK e al NAS rigorosamente in sola lettura).

---

## 1. Obiettivo e accesso ai dati reali (locale `96×96` + NAS HD `224×224`)

L'obiettivo è estrarre una **reward visiva TCC/XIRL direttamente dalle registrazioni del chirurgo sul dVRK reale** (dove non esistono posa 3D del peg né forze alle dita, ma solo immagini endoscopiche RGB e cinematica) e usarla per addestrare una policy RL in Isaac Sim sulla scena verificata `SIL2`, aprendo la strada all'addestramento di nuovi task da soli video dimostrativi umani.

### Fase 2A — Dati reali locali `96×96` (`fisso_5_8`)
- Nel controllo SSH iniziale del 16 dicembre 2026 il PC dVRK era spento; la prima validazione è quindi partita dai **20 episodi reali già estratti e verificati via SHA256** dal NAS sul Dell in `logs/dvrk_fisso_extract_20261104_02/episodio_01..20.npz` (blocco `fisso_5_8`, coppia reale `5→8` corrispondente a `L5→R2`, `96×96` RGB a 5 Hz, 113–189 frame/episodio), con split rigoroso per episodio basato sui giudizi dell'operatore (`data/dvrk_nuovo_blocco_20261103/gruppi_episodi.json`):
  - **Training Visual TCC (8 episodi reali puliti, zero frame Isaac)**: episodi `1, 2, 5, 9, 10, 12, 13, 14` (coprono entrambi i gruppi di esposizione luminosa reale `mean_rgb ≈ 71` e `≈ 79`).
  - **Test held-out Reale→Reale pulito (4 episodi)**: episodi `15, 16, 17, 19`.
  - **Test held-out Reale→Reale con esitazioni/recuperi (5 episodi)**: episodi `6, 7, 11, 18, 20`.
  - **Escluso**: episodio `8` (perdita segnale video sinistro dichiarata dall'operatore).

### Fase 2B — Estrazione nativa HD `224×224` dal NAS (`mitic@100.65.93.20:/mnt/mitic-nas`)
- Il 17 dicembre 2026, acceso il PC dVRK e montato `/mnt/mitic-nas` (`cifs`), l'inventario in sola lettura di `/mnt/mitic-nas/GIGI/dVRK_Isaac/rosbags/` ha confermato **33 rosbag** del chirurgo reale.
- Lo script dedicato in sola lettura `tools/peg_grasp_v2/dvrk_nas_extract_hd224.py` (SQLite `?mode=ro&immutable=1`, SHA256 `957d3f9e6bd8b5067099d1a8a5908e1921e6f0a6ce2c8313f8718b4a9cc88b73`) ha estratto **21 rosbag native `1920×1080`** campionato uniformemente a **80 frame `224×224` RGB/episodio** in `logs/dvrk_real_hd224_20261217_01/manifest.json` (tutti con provenienza remota e SHA256 registrati):
  - **5 episodi `esperto_20261029_*`** (`29 ottobre`, coppie `5→8`, `4→10`, `6→7`, `2→11`, `6→10`, 24,6–41,7 s, giudizi *"finito bene"* / *"il migliore"*).
  - **4 episodi `nuovo_blocco_episodio_02..05`** (`3 novembre`, coppie miste `6→7`, `2→8`, `4→10`, `6→7`, 33,8–46,8 s).
  - **12 episodi puliti `fisso_5_8`** (`nuovo_blocco_episodio_01` + `fisso_5_8_episodio_02, 05, 09, 10, 12, 13, 14, 15, 16, 17, 19`, coppia `5→8`, 24,3–32,2 s).

---

## 2. Architettura Visual XIRL/TCC e mitigazione del Domain Gap Reale→Isaac

Sorgenti nuovi (isolati da `SIL2`):
- `tools/peg_grasp_v2/irl_real_visual_tcc.py`
- `tools/peg_grasp_v2/test_irl_real_visual_tcc.py` (3 nuovi test unitari; suite completa `test_irl_*.py`: **57 passati, 3 sottotest passati**)
- `tools/peg_grasp_v2/irl_real_visual_tcc_audit.py`
- `tools/peg_grasp_v2/irl_real_visual_tcc_experiment.py`
- `tools/peg_grasp_v2/dvrk_nas_extract_hd224.py`

### Perché il trasferimento diretto Reale→Isaac falliva e cosa lo ha sbloccato
1. **Allineamento di inquadratura e risoluzione**: crop fisso centrato sulla board (`ISAAC_BOARD_CROP = (0.18, 0.88, 0.12, 0.82)`). Nella configurazione `96×96` si applica anche un resize a `96×96` prima dell'ingresso `224×224` nel backbone, eliminando il mismatch di nitidezza/frequenze spaziali tra estratti reali `96×96` e render Isaac (e attenuando la texture fine degli steli superiori dei PSM, risultato poi decisivo nell'esplorazione RL online).
2. **Sottrazione dell'embedding iniziale (`delta_init`: $f(I_t) - f(I_0)$)**: cancella al primo ordine il bias statico di dominio (sfondo scuro vs grigio, pioli blu vs bianchi, illuminazione fissa) lasciando quasi esclusivamente il cambiamento visivo causato dalla manipolazione — senza usare **alcun frame Isaac** nel training TCC e in modo completamente agnostico al task.
3. **Augmentazioni fotometriche coerenti per episodio (`aug6`)**: random grayscale (40%), gain canali, saturazione, contrasto e luminosità durante il training TCC sulle demo reali.
4. **Collo di bottiglia `PCA(16)` + ensemble a 5 seed (`98901..98905`)**: senza PCA, la testa MLP (`ResNet18 spatial 2×2 full`) sovraddattava alle direzioni specifiche del dominio reale (Spearman `+0,911` su Reale ma `-0,674` su Isaac). Con `ResNet18 + delta_init + aug6 + PCA(16)` e media su 5 seed (`logs/grasp_v2/irl_real_visual_tcc_seedcheck_20261216_01/real_dvrk_visual_tcc_ensemble5.pt`, SHA256 `49f1e936db63e83c19f2936f4fcc14c7876aef38d8080ae19bee7e8944636e4b`), la varianza tra singoli seed si azzera e il segnale trasferisce in zero-shot su Isaac.

---

## 3. Risultati dell'audit offline (prima di lanciare RL)

### 3.1 Audit locale `96×96` (`fisso_5_8`)
Report completi: `logs/grasp_v2/irl_real_visual_tcc_audit_20261216_04/audit_report.json`, `logs/grasp_v2/irl_real_visual_tcc_audit_20261216_05/audit_report.json` e controllo 5 seed `logs/grasp_v2/irl_real_visual_tcc_seedcheck_20261216_01/`.

| Configurazione (addestrata solo su 8 video reali `96×96`) | Reale→Reale Spearman $\rho$ | Reale→Isaac 3 successi $\rho$ | Isaac `end` successi (min–med) | Isaac `end` negativi (max) | Margine successi–negativi |
| --- | --- | --- | --- | --- | --- |
| `dinov2_sp2x2_delta_gray_res96` | `+0,635` | `+0,622` | `0,496–0,526` | `0,563` | `-0,067` |
| `resnet18_sp2x2_delta_aug6_full` (no PCA) | **`+0,911`** | `-0,674` *(overfit reale)* | `0,368–0,392` | `0,829` | `-0,461` |
| `resnet18_sp2x2_delta_aug6_pca16` | `+0,704` | `+0,298` | `0,730–0,736` | `0,521` | **`+0,209`** |
| `resnet18_delta_aug6_pca16` (seed `98901`) | `+0,747` | `+0,718` | `0,669–0,698` | `0,618` | `+0,050` |
| **Ensemble 5 seed `resnet18_delta_aug6_pca16` (`96×96`)** | **`+0,831`** | **`+0,710`** (`+0,798` RL, `+0,648` ibrida, `+0,685` BC) | **`0,655–0,673`** (`0,703` RL) | **`0,602`** (`0,541` solo pickup) | **`+0,053`** |

- Sul controllo negativo `wall_bc3_front_verified_2026-10-05.mp4` (presa + lift + riappoggio su L5 senza trasferimento), la curva dell'ensemble **sale a metà episodio durante il lift (`0,602`) e torna giù al riappoggio (`0,541`, Spearman `+0,078`)**.

### 3.2 Audit NAS HD `224×224` (tutti i 3 tipi di coppie Isaac `L5→R2`, `L6→R1`, `L4→R3`)
Report completo: `logs/grasp_v2/irl_real_hd224_tcc_audit_20261217_01/audit_report.json` (valutato su 5 episodi Isaac riusciti — `L5→R2` RL indep., `L5→R2` ibrida e i 3 episodi esatti `L5→R2`, `L6→R1`, `L4→R3` di `checkpoint14_three_episodes_2` — più 2 controlli negativi `pickup_only` e `fail_handover`).

| Configurazione NAS HD `224×224` (ensemble 5 seed) | Demo train reali | Reale pulito $\rho$ | Reale misto $\rho$ | Isaac 5 successi $\rho$ medio | Isaac per coppia (`L5→R2` indep / `L5→R2` 3ep / `L6→R1` / `L4→R3`) | Isaac negativi (`pickup` / `fail_ho`) $\rho$ |
| --- | --- | --- | --- | --- | --- | --- |
| **`hd224_fixed8`** (`bundle_hd224_fixed8_ens5.pt`, SHA256 `5a8f034d...2bca`) | 8 (`fisso_5_8` Nov 3–4) | **`+0,888`** | `+0,228` | **`+0,622`** | `+0,690` / `+0,699` / `+0,500` / `+0,449` | **`-0,292`** / **`-0,373`** |
| `hd224_multipair14` (`bundle_hd224_multipair14_ens5.pt`) | 14 (5 Ott 29 + 9 Nov 3–4) | `+0,739` | `+0,160` | `+0,035` | `-0,038` / `+0,047` / `+0,381` / `-0,205` | `+0,141` / `+0,236` |
| `hd224_balanced9` (`bundle_hd224_balanced9_ens5.pt`) | 9 (5 Ott 29 + 4 Nov 3–4) | `+0,577` | `+0,466` | `-0,278` | `-0,512` / `-0,347` / `+0,026` / `-0,221` | `+0,193` / `+0,283` |

- **Diagnosi critica sul pooling multi-sessione**: `hd224_multipair14` (`+0,035`) e `hd224_balanced9` (`-0,278`) degradano drasticamente rispetto a `hd224_fixed8` (`+0,622`) perché la sessione `esperto_20261029` (29 ottobre) ha un'inquadratura endoscopica più ravvicinata e quasi **2× più luminosa** (`mean_rgb ≈ 136`) rispetto a `fisso_5_8` del 3–4 novembre (`mean_rgb ≈ 72`). Mescolando le due sessioni nella stessa `PCA(16)` globale, i componenti principali catturano la differenza di zoom/esposizione fra sessioni invece del movimento del task.
- **Forza offline di `hd224_fixed8`**: con una sola geometria di camera coerente, `hd224_fixed8` raggiunge `+0,888` Reale→Reale e una separazione offline di **+0,95 di Spearman** tra i 5 successi Isaac (`+0,622` medio, positivo su tutte e 3 le coppie `L5→R2`, `L6→R1`, `L4→R3`) e i 2 controlli negativi (`-0,292` e `-0,373`).

---

## 4. Esperimenti RL controllati in Isaac Sim con camera live (split vergine `98701`)

`VisualAsyncOptionEnv` eredita direttamente da `AsyncOptionEnv` (`SIL2`) sostituendo esclusivamente il calcolo di $\phi(s)$ con il rendering RTX live (`640×360`) della camera frontale di ciascun `env_i` (`PerEnvCameraGrabber`, smoke test verificato in `logs/grasp_v2/irl_real_vis_camera_smoke_20261216_02/`) valutato dall'ensemble TCC visivo del chirurgo reale. Tutti i run condividono gli stessi 12 reset esatti della baseline BC (`max_abs_error = 0.0`, `bc_policy_in_loop = false`, `teacher_at_inference = false`), stesso budget (`240k`), stesso seed RL (`98831`) e confronti appaiati ufficiali `paired_comparison.json`.

| Run (`98701`, seed `98831`, 240k) | Sorgente Reward TCC | Successi | Per coppia (`L5→R2`, `L6→R1`, `L4→R3`) | Fail / TO | Med. durata | Med. foro | Fmax (N) | Train ep (`S/F/T`) | Query visive train |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline BC `checkpoint14` | — (3 specialisti BC) | **12/12** | 4/4, 4/4, 4/4 | 0 / 0 | 65,35 s | 0,019 mm | 0,591 | — | — |
| `SIL2` Sim-TCC `unified_tcc_dense` | Sim `object_12d` (9 demo sim) | **10/12** | 4/4, 3/4, 3/4 | 2 / 0 | 34,02 s | 0,004 mm | 0,545 | 39 (26/2/11) | 0 |
| `SIL2` controllo `sparse_outcome_matched` | Nessun TCC (solo `+20/-2`) | **8/12** | 4/4, 4/4, 0/4 | 0 / 4 | 33,73 s | 0,023 mm | 0,414 | 31 (1/8/22) | 0 |
| **`real_visual_tcc_dense` `96×96` (run 1)** (`irl_real_vis_test98701_tcc_dense_s98831_20261216_02`) | **RGB live → TCC 8 video reali `96×96`** (`+20/-2`) | **7/12** | **3/4, 3/4, 1/4** | **0 / 5** | 97,36 s *(35,2–35,7 s su L5/L6)* | 0,026 mm *(0,004 mm su L5)* | 0,652 | **34 (10/6/18)** | 1.085 *(26 min)* |
| **`real_visual_tcc_dense` `96×96` (run 2, ckpt)** (`irl_real_vis96_test98701_tcc_dense_s98831_ckpt_20261217_01`) | **RGB live → TCC 8 video reali `96×96`** (`+20/-2`) | **6/12** | **4/4, 2/4, 0/4** | 1 / 5 | **42,83 s** *(32,93 s su L5)* | 27,67 mm *(**0,0006 mm** su L5)* | 1,028 *(**0,416 N** su L5)* | **36 (12/8/16)** | 927 *(26,0 min)* |
| **`real_visual_tcc_dense` NAS `HD224`** (`irl_real_hd224_test98701_tcc_dense_s98831_20261217_01`) | **RGB live → TCC 8 video reali NAS `224×224`** (`+20/-2`) | **0/12** | 0/4, 0/4, 0/4 | 3 / 9 | 180,00 s | 44,35 mm | 1,147 | **39 (0/20/19)** | 1.486 *(26,3 min)* |
| **`real_visual_tcc_pure` `96×96`** (`irl_real_vis_test98701_tcc_pure_s98831_20261216_01`) | **RGB live → TCC 8 video reali `96×96`** (`0` bonus) | **0/12** | 0/4, 0/4, 0/4 | 0 / 12 | 180,00 s | 31,043 mm | 0,843 | 30 (0/13/17) | 1.626 *(26 min)* |
| `SIL2` `unified_tcc_pure` | Sim `object_12d` (`0` bonus) | **0/12** | 0/4, 0/4, 0/4 | 0 / 12 | 180,00 s | 44,646 mm | 0,487 | 31 (1/9/21) | 0 |
| `SIL2` `bc_only` | Nessun RL | **0/12** | 0/4, 0/4, 0/4 | 2 / 10 | 180,00 s | 45,232 mm | 1,030 | — | 0 |

### 4.1 Diagnosi della discrepanza offline vs online di NAS `HD224` (Empty-Arm Visual Reward Hacking)
Uno dei risultati scientificamente più istruttivi dell'intero studio è il contrasto netto tra **`hd224_fixed8`** offline (`+0,888` Reale, `+0,622` Isaac su 5 video riusciti, `-0,29/-0,37` sui negativi) e il suo fallimento online in RL (`0/12`, `0/39` successi in training):
- Nell'evaluation del run `HD224`, l'actor RL sceglie **`GRASP_0 = 0`**, `LIFT_0 = 176`, **`GRASP_1 = 849`**, `PLACE_ON_TARGET = 436` (zero prese del peg su 12 episodi, `grasps = 0`).
- La spiegazione è confermata sia dai log (`phi = 0,631` con `force = 0,000 N`) sia dall'ispezione visiva del video diagnostico (`frame_mid_empty_arm.png` a 25,0 s): a piena nitidezza `224×224`, l'ingresso dello stelo scuro e nitido del PSM2 nella parte superiore del frame domina la differenza `delta_init` rispetto al piccolo peg sulla board, concedendo un potenziale visivo elevato ($\phi \approx 0,63$) anche quando entrambi i bracci si incontrano **a vuoto** sopra la board senza aver mai preso il peg.
- Al contrario, il downsampling a `96×96` usato nell'ensemble `real_dvrk_visual_tcc_ensemble5.pt` attenua le alte frequenze dello stelo/strumento e mantiene più bilanciato il peso visivo dello spostamento del peg, permettendo a RL di scoprire ripetutamente la presa e il trasferimento completo (**10/34** e **12/36** successi in training; **7/12** e **6/12** sul test vergine `98701`, con `L5→R2: 4/4` al 100% nel checkpoint archiviato).

---

## 5. Svolta metodologica: `--monotonic-phi` + esplorazione anti-collasso (`real_dvrk_visual_tcc_mono_rl_20261217_01`)

### 5.1 Diagnosi matematica dei limiti residui e ablasione su dev `98507`
Dopo aver diagnosticato l'*empty-arm hacking* di `HD224`, sono stati condotti un audit su 12 varianti board-ROI con controllo negativo esplicito (`logs/grasp_v2/irl_real_boardroi_audit_20261217_01/audit_report.json`) e due run diagnostici su dev `98507` (`irl_real_mp14_xirl_dev98507_s98831_20261217_01`: `0/12`, hack dello stelo laterale su crop `c37`; `irl_real_vis96_dev98507_480k_s98831_20261217_01`: `0/74` in training per collasso prematuro di `alpha → 0,020` prima del primo successo).

L'analisi incrociata ha individuato esattamente le **due cause matematiche** che impedivano a `vis96_ens5` di completare tutte e 3 le coppie:
1. **Collasso prematuro dell'entropia** con `target_entropy_ratio = 0,12` e `learning_starts = 120`: se l'agente non scopre il primo successo entro ~72k step, SAC azzera l'entropia (`alpha → 0,020`) bloccando per sempre l'esplorazione (stesso meccanismo dei seed `98832` e `98841` di `SIL2`).
2. **Penalità negativa e scarto in `SIL2` su `L6→R1` e `L4→R3`**: poiché le 8 demo reali `fisso_5_8` riguardano `5→8`, durante `PLACE_ON_TARGET` verso `R1` e `R3` la curva di `vis96_ens5` flette (`0,68 → 0,43` e `0,59 → 0,38`), infliggendo penalità `-1,8 / -2,6` e facendo scartare proprio quelle transizioni dal filtro `keep_mask` di `SIL2` (`nx[20] - ob[20] >= -0.02`).

**Soluzione pulita (zero modifiche ai 4 sorgenti bloccati `SIL2`; +1 unit test → `58 passed, 3 subtests passed`)**:
- `--monotonic-phi` in `VisualAsyncOptionEnv` ($\tilde{\phi}_t = \max_{\tau \le t}\phi(I_\tau)$): mantiene lo shaping telescopico limitato ($\le 1,0$), impedisce l'oscillazione (reward 0) ed elimina la falsa penalità / scarto SIL su `L6→R1` e `L4→R3`.
- `--target-entropy-ratio 0.28 --learning-starts 240 --interactions 360000`: mantiene un'esplorazione sana fino al consolidamento di tutte e 7 le skill.

### 5.2 Risultati completi su tutti e 4 gli split (dev `98507` + 36 episodi vergini `98701 / 98702 / 98751`)

La configurazione è stata validata esclusivamente su **dev `98507`** (`9/12`, `0` fallimenti), poi **bloccata senza ulteriore tuning** e valutata sul test vergine `98701` (salvando il checkpoint `real_dvrk_visual_tcc_mono_rl_20261217_01`), in **cross-seed su `98702`** (`0` RL) e in **zero-shot sulle coppie mai viste `98751`** (`0` RL, `--allow-heldout-pairs`). Tutti i 48 episodi verificano `max_abs_error = 0.0`, `bc_policy_in_loop = false`, `teacher_at_inference = false`.

| Split (12 reset identici ciascuno) | BC `checkpoint14` | `SIL2` Sim-TCC 3D (`independent_tcc_skill_rl_20261209_01`) | **Real-dVRK Visual XIRL/TCC `mono` (`real_dvrk_visual_tcc_mono_rl_20261217_01`)** | Per coppia (Real Visual `mono`) | Fail / TO | Med. durata (vs BC) | Med. foro (mm) | Fmax (N) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dev `98507`** *(validazione)* | 12/12 (0 fail) | 8/12 (0–3 fail) | **9/12** | **3/4, 3/4, 3/4** | **0 / 3** | **45,42 s** *(vs 65,20 s)* | **0,0024** | **0,569** *(vs 0,586)* |
| **Test vergine `98701`** *(locked)* | 12/12 (0 fail) | 10/12 (2 fail) | **11/12 (91,7%)** | **4/4, 3/4, 4/4** | **0 / 1** | **35,90 s** *(vs 65,35 s, −45%)* | **0,00135** | **0,457** *(vs 0,591)* |
| **Cross-seed vergine `98702`** *(archiviato, 0 RL)* | 12/12 (0 fail) | 5/12 (5 fail) | **11/12 (91,7%)** | **4/4, 3/4, 4/4** | **0 / 1** | **35,82 s** *(vs 65,23 s, −45%)* | **0,00092** | **0,564** *(vs 0,583)* |
| **Zero-shot coppie non viste `98751`** *(archiviato, 0 RL)* | **0/12** | 8/12 (4 fail) | **9/12 (75,0%)** | **L5→R1: 3/4, L6→R2: 3/4, L4→R2: 3/4** | **1 / 2** | **52,97 s** *(vs 180,0 s)* | **0,0099** | 1,005 |
| **Totale 36 episodi test vergini (`98701+98702+98751`)** | 24/36 (0 fail) | 23/36 (63,9%, 11 fail) | **31/36 (86,1%)** | — | **1 / 4** | — | — | — |

- Su **tutti e quattro gli split**, la policy addestrata con la **sola reward visiva dai video reali del chirurgo dVRK** supera la policy `SIL2` addestrata con stato 3D privilegiato del simulatore (`31/36` con `1` fallimento contro `23/36` con `11` fallimenti), riduce i tempi del **45%** rispetto alla BC, mantiene la forza massima **sotto i livelli della BC** su `98507`, `98701` e `98702` (`0` interventi `load_relief`), e generalizza in **zero-shot al 75%** su coppie mai viste dove la BC specialista ottiene `0/12`.

---

## 6. Checkpoint archiviati e video frontali verificati (`AGENTS.md`)

Tutti i checkpoint conservati sono stati verificati sul seed vergine `98703` (coppia `L5→R2`, stessi reset della baseline BC, `bc_policy_in_loop = false`, `teacher_at_inference = false`) eseguendo **esclusivamente pesi, sorgenti e configurazione archiviati**, con decodifica integrale `ffmpeg`, controllo di corrispondenza durata/step/esito fisico e collegamento SHA256 completo.

### 6.1 Checkpoint principale consigliato: `real_dvrk_visual_tcc_mono_rl_20261217_01` (Visual XIRL/TCC `96×96` + `--monotonic-phi`, 360k)
- **Archivio checkpoint**: `logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_mono_rl_20261217_01/manifest.json` (SHA256 `d2632ac43e4b5db6016c58e656a2eabafa7a7e37b1e9ceaf28c29e63b1b2147a`; `policy.pt` SHA256 `4fe3e6102e9bc83cb0a57f4c34df07ce899057715ac42aee377693c33b1ba5ee`; bundle TCC `real_dvrk_visual_tcc_ensemble5.pt` SHA256 `49f1e936db63e83c19f2936f4fcc14c7876aef38d8080ae19bee7e8944636e4b`).
- **Prestazioni multi-episodio**: **`11/12` su `98701` (0 fail)**, **`11/12` cross-seed su `98702` (0 fail)**, **`9/12` zero-shot su coppie non viste `98751` (1 fail)** → **`31/36` (86,1%)** sui test vergini.
- **Video frontale verificato (`98703`, `L5→R2`)**:
  - **File MP4**: `logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01.mp4` (SHA256 `eb9045e61d6a0d5e3f09d77a8f4483553cca54e2895352fd8b95d4130b9946de`, 1280×720, 25 fps, **912 frame**, **36,48 s** esatti contro 36,48 s simulati / 3.648 step).
  - **Esito fisico**: **`success = true`**, errore foro **`0,049 mm`**, picco forza **`0,367 N`**, 7 decisioni RL (`GRASP_0: 1, LIFT_0: 1, GRASP_1: 1, RELEASE_0_AND_RETREAT: 1, PLACE_ON_TARGET: 1, RELEASE_1: 2`), 8 query visive live, `secure_release = 0`, `load_relief = 0`.
  - **Ispezione visiva fotogrammi**: verificati 4 frame chiave (`frame_01_start.png` a 0,5 s, `frame_02_lift.png` a 10,0 s, `frame_03_handover.png` a 22,5 s con scambio pulito in aria e ritiro di PSM1, `frame_04_end.png` a 36,0 s con peg centrato su R2 e pinze aperte ritratte).
  - **Report & Metadati SHA256**: `logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01.evaluation.json`, `logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01_metadata.json`.
  - **Download da SSH (Mac)**:
    ```bash
    scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01.mp4 ~/Downloads/
    ```

### 6.2 Checkpoint precedente (240k non-monotonico): `real_dvrk_visual_tcc_rl_20261217_01` (Visual XIRL/TCC `96×96`)
- **Archivio checkpoint**: `logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_rl_20261217_01/manifest.json` (SHA256 `684767863fddd8507031c018006cf58c497a3ea9ec07c89b8fa495156f90905c`; `policy.pt` SHA256 `135e5e4cb1afd16f678d7b3abf16d37cedc14975dcc84917376fc288d50e6f26`; bundle TCC `real_dvrk_visual_tcc_ensemble5.pt` SHA256 `49f1e936db63e83c19f2936f4fcc14c7876aef38d8080ae19bee7e8944636e4b`).
- **Prestazioni multi-episodio (`98701`)**: `6/12` complessivi (`L5→R2: 4/4` [100%, mediana 32,93 s, foro 0,0006 mm, Fmax 0,416 N], `L6→R1: 2/4`, `L4→R3: 0/4`, 1 fallimento `1,028 N`, 5 timeout).
- **Video frontale verificato (`98703`, `L5→R2`)**:
  - **File MP4**: `logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01.mp4` (SHA256 `b31945b82611f2cc81b0b2fd1ea90fbc1537e0d258b4ee2dfc7025f5a03bd6f9`, 1280×720, 25 fps, **798 frame**, **31,92 s** contro 31,95 s simulati / 3.195 step).
  - **Esito fisico**: **`success = true`**, errore foro **`0,00050 mm`**, picco forza **`0,367 N`**, 6 decisioni RL (`GRASP_0: 1, LIFT_0: 1, GRASP_1: 1, PLACE_ON_TARGET: 1, RELEASE_1: 2`), 7 query visive live, `secure_release = 0`, `load_relief = 0`.
  - **Ispezione visiva fotogrammi**: verificati 5 frame (`frame_01_start.png` a 0,5 s, `frame_02_grasp_lift.png` a 9,0 s, `frame_03_handover.png` a 18,0 s, `frame_03b_handover_22s.png` a 22,5 s con passaggio in aria PSM1→PSM2, `frame_04_end.png` a 31,5 s con peg centrato su R2 e pinze ritratte).
  - **Report & Metadati SHA256**: `logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01.evaluation.json`, `logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01_metadata.json`.
  - **Download da SSH (Mac)**:
    ```bash
    scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01.mp4 ~/Downloads/
    ```

### 6.3 Checkpoint diagnostico (fallimento): `real_dvrk_hd224_visual_tcc_rl_20261217_01` (NAS HD `224×224`)
- **Archivio checkpoint**: `logs/grasp_v2/checkpoints/real_dvrk_hd224_visual_tcc_rl_20261217_01/manifest.json` (`policy.pt` SHA256 `52a70f73eedd4dc3fca02e7591cef30eaafda49c0a15229c984888aa168ff5bf`; bundle `bundle_hd224_fixed8_ens5.pt` SHA256 `5a8f034d6378df13b9039f2719a02a834e8448deb3a899341c174759b2032bca`).
- **Video diagnostico verificato (`98703`, `L5→R2`)**:
  - **File MP4**: `logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01.mp4` (SHA256 `33ede444b5311dee777791283add4dea3de1408e3a60e0108f5d079f091e3c94`, 1280×720, 25 fps, **4.500 frame**, **180,0 s** timeout, `GRASP_0 = 0`, `GRASP_1 = 81`, `PLACE_ON_TARGET = 52`).
  - **Ispezione visiva (`frame_mid_empty_arm.png` a 25,0 s)**: conferma il peg immobile sul piolo iniziale L5 mentre i due PSM si incontrano a vuoto in aria.
  - **Report & Metadati SHA256**: `logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01.evaluation.json`, `logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01_metadata.json`.
  - **Download da SSH (Mac)**:
    ```bash
    scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01.mp4 ~/Downloads/
    ```

---

## 7. Conclusioni oneste, limiti e roadmap per nuovi task chirurgici dal NAS

### Cosa è stato dimostrato
1. **Compimento completo del task su tutte e 3 le coppie e generalizzazione zero-shot da soli video reali dVRK**: con `ResNet18 + delta_init + aug6 + PCA(16)` (ensemble 5 seed addestrato su 8 video reali, zero frame Isaac) + `--monotonic-phi` + esplorazione anti-collasso (`target_entropy_ratio = 0,28`, `learning_starts = 240`, `360k`), la policy autonoma raggiunge **`9/12` su dev `98507` (0 fail)**, **`11/12` su test vergine `98701` (0 fail, `L5: 4/4, L6: 3/4, L4: 4/4`)**, **`11/12` cross-seed su `98702` (0 fail)** e **`9/12` zero-shot su coppie mai viste `98751`** (`31/36` = `86,1%` con `1/36` fallimento), superando `SIL2` 3D simulato su ogni split.
2. **Stesso costo computazionale di `SIL2` numerico**: grazie alle opzioni asincrone, servono solo ~1.148–1.508 query visive su 360k step di fisica (~38 min di training).
3. **Necessità del segnale terminale (confermata anche nel caso visivo)**: `real_visual_tcc_pure` (senza `+20/-2`) ottiene `0/12` e sfrutta il potenziale visivo oscillando con `CARRY_TO_HANDOVER_0` al centro della board (`phi ≈ 0,50–0,72`).
4. **Lezione metodologica fondamentale sull'HD (`224×224`) e multi-sessione**: un ottimo punteggio offline non basta a prevenire il *visual reward hacking* online (steli PSM nitidi che alzano $\phi$ a vuoto), e il pooling diretto di sessioni reali con zoom/esposizione diversi (`esperto_20261029` vs `fisso_5_8`) distrugge il segnale di progresso nella PCA globale.

### Limiti e cosa non è stato verificato
1. **Le 7 primitive motorie e le osservazioni 21D dell'actor RL restano quelle di `SIL2`**: solo la **reward TCC** (e la 21ª feature $\phi$) proviene dai video del chirurgo reale; per nuovi task chirurgici diversi dal peg transfer serviranno nuove primitive/azioni e osservazioni specifiche del nuovo task.
2. **Un solo seed di training RL (`98831`) testato con la configurazione `mono` (`360k`)** (validato però su 2 training indipendenti `98507` [`9/12`] e `98701` [`11/12`] e 2 split vergini cross-seed/unseen [`11/12`, `9/12`], per 48 episodi complessivi); la varianza tra più seed RL andrà verificata prima di dichiarare stabilità multi-seed.
3. **Nessuna garanzia di safety né validazione sul robot fisico dVRK**: durante il training si verificano fallimenti fisici (es. 6/49 su `98507`), `1/12` fallimento (`1,005 N`) su `98751`, e in eval restano attive le assistenze simulate e i tre guard della baseline.

### Raccomandazioni concrete per i prossimi task chirurgici dal NAS
1. **Crop stretto sull'area di lavoro / masking della fascia alta degli steli**: per sfruttare la risoluzione nativa `224×224` delle rosbag NAS senza empty-arm hacking, ritagliare la fascia superiore (dove entrano gli steli metallici dei PSM) o applicare una maschera/crop centrato sugli oggetti del task.
2. **Coerenza di zoom/camera per sessione**: prima di unire rosbag di giornate diverse (come `esperto_20261029` e `fisso_5_8`), normalizzare lo zoom della ROI sulla board/area chirurgica o fittare il centraggio per-sessione prima della PCA.
3. **Audit offline + test di reward hacking a vuoto prima di ogni training RL**: aggiungere sempre un controllo negativo sintetico **"bracci in movimento senza toccare l'oggetto"** nell'audit offline per scartare subito encoder vulnerabili al reward hacking prima di spendere 26 minuti di RL.

---

## 8. Stage-3: Fine-Tuning Expert-Style & Safety Lagrangiano (`real_dvrk_visual_tcc_expert_safe_20261218_01`)

### 8.1 Architettura plug-and-play (pronta per nuove rosbag di chirurghi esperti)
- **Profilo cinematica reale (`tools/peg_grasp_v2/irl_expert_safety_metrics.py`)**: estrae metriche *calibration-free* a 100 Hz dalle 8 traiettorie reali pulite del dVRK (`logs/grasp_v2/irl_expert_style_profile_20261218_01.json`, SHA256 `0908d8d7fb8618b769514c0f0e3c8f7b66b9950e0747c11cf73e16e0e6e7c4b8`): durata mediana `25,2 s`, `SPARC = -215,2`, `LDLJ = -21,7`, rapporto rallentamento in chiusura pinza `0,73`.
- **Modulatore continuo zero-init (`tools/peg_grasp_v2/irl_expert_safety_finetune.py`)**: sopra l'actor Stage-2 congelato (`real_dvrk_visual_tcc_mono_rl_20261217_01`), una rete continua SAC 3D inizializzata a zero modula `(speed_scale ∈ [0.50, 1.05], smooth_alpha ∈ [0.20, 1.00], force_scale ∈ [0.68, 1.05])` con aggiornamento Primal-Dual Lagrangiano (`F_safe = 0,38 N`, penalità di ruvidezza e reward di allineamento stile). I 4 sorgenti bloccati `SIL2` restano intatti; `pytest -q tools/peg_grasp_v2/test_irl_*.py`: **61 passed, 3 subtests passed**.

### 8.2 Risultati completi su tutti i 4 split (48 episodi, `max_abs_error = 0.0`)

| Split (`n=12`) | Stage-2 Base Visual XIRL | Stage-3 Expert-Safe FT | Fallimenti (Base → FT) | Note metriche chirurgiche Stage-3 |
|---|---:|---:|---:|---|
| Dev `98507` (train 120k) | `9/12` (0F) | **`12/12` (`100%`)** | `0 → 0` | `0` TO, med `35,75 s`, `Fmax=0,412 N`, `SPARC=-218,3`, `cmdRms=0,0537` |
| Test vergine `98701` | `11/12` locked (`10/12` 100 Hz trace) | `9/12` (`0` fail, `3` TO) | `1 → 0` | Impulso forza `>0,38 N`: **`0,609 → 0,102 N·s` (−83,2%)**; `Fmax` **`1,129 → 0,859 N` (−23,9%)**; `cmdRms` **`0,0638 → 0,0535` (−16,1%)**; vel. vicino peg **−8,4%**; foro `0,00081 mm` |
| Cross-seed `98702` (`0` RL) | `11/12` (0F) | `7/12` (`0` fail, `5` TO) | `0 → 0` | Sui successi: `Fmax=0,412 N`, `SPARC=-204,7`, `cmdRms=0,0550` |
| Zero-shot `98751` (`0` RL) | `9/12` (1F) | `8/12` (`0` fail, `4` TO) | `1 → 0` | Sui successi: `Fmax=0,421 N`, `SPARC=-215,1` (vs BC `0/12`) |
| **Totale 48 episodi** | **`40/48` (`1F`)** | **`36/48` (`0/48` fail = `0,0%`)** | **`1 → 0`** | **Compromesso di Pareto onesto**: zero fallimenti fisici e −83% impulso forza, ma timeout conservativi più frequenti su geometrie non viste |

### 8.3 Artefatti certificati Stage-3, Video Split-Screen HUD & Paper
- **Checkpoint archiviato**: `logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_expert_safe_20261218_01/manifest.json` (`policy.pt` SHA256 `63d1ebef7e752e2f640a891ce512e1dac510c57a22d7731ad718d605d919ae65`).
- **Video successo completo (`98507`, `L5→R2`, `35,38 s` / 884 frame, `Fmax=0,374 N`, `force_excess=0,000 N·s`)**: `logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_20261218_01.mp4` (SHA256 `f34383e82264a50aac17b11b4727678b0e6785acf94b8656fe8693596dddfefc`). Conservato anche il timeout conservativo su `98703` (`real_dvrk_visual_tcc_expert_safe_20261218_01_seed98703_timeout.mp4`, `0` fail, `Fmax=0,565 N`).
- **Video comparativo a 3 colonne con scie forza colorate + live HUD**: `logs/grasp_v2/videos/comparison_hd224_vs_xirl_vs_expertsafe_20261218_01.mp4` (SHA256 `66c82d70f4d8888901adb8c1a7c2f2de2b98c368ed46075cbb13b36aef0721dc`, `1920×532`, 36,0 s, 25 fps, `mid_18s.png` e `end_35s.png` ispezionati).
- **Bozza Paper IEEE & 5 Figure (300 DPI PNG + PDF)**: `paper/main.tex`, `paper/references.bib`, `paper/results_summary.json`, `paper/generate_figures.py`, `paper/make_comparison_video.py`, `paper/figures/fig1..fig5.{png,pdf}`.

