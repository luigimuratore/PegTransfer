# Policy indipendente Skill+RL con reward TCC/XIRL su Peg Transfer (dVRK / Isaac Sim)

Data completamento: 16 dicembre 2026.  
Workspace: `/home/francesco/Documents/GIGI/i4h-workflows`.  
Configurazione bloccata di riferimento: **`SIL2`** (`unified_tcc_dense`, `K=3`, Discrete SAC + Self-Imitation Learning filtrato su soli rollout online, encoder TCC `object_12d` congelato, 7 skill motorie, spazio delle osservazioni 21D invariante alla coppia).

---

## 1. Obiettivo, ambito e dichiarazioni di trasparenza

L'obiettivo dello studio è addestrare e valutare in simulazione Isaac Sim una **nuova policy autonoma** per il peg transfer bimanuale dVRK che:
1. **Non richiami mai in inferenza la policy BC originale `checkpoint14`** (`bc_policy_in_loop = false`, `teacher_at_inference = false`).
2. Ricavi una funzione di reward densa da poche dimostrazioni (`K=3` per destinazione, ossia 9 demo totali; ablasione a `K=1`, ossia 3 demo totali) tramite un encoder temporale ispirato a **TCC/XIRL**, mantenendo separati encoder, costruzione della reward e algoritmo RL.
3. Separi rigorosamente dimostrazioni offline e interazioni RL online, utilizzando split disgiunti per episodio e seed, con reset iniziali verificati identici alla baseline BC (`max_abs_error <= 1e-4`, effettivo `0.0` su tutti i run).
4. Valuti ablasioni controllate, stabilità tra seed indipendenti, generalizzazione su **coppie sorgente→destinazione mai viste** (`98751`) e conformità integrale a `AGENTS.md` per checkpoint e video frontale.

### Dichiarazioni obbligatorie sui confini del metodo
- **TCC non è una policy**: l'encoder TCC (`UnifiedTCCEncoder`, 12D → 32D) viene fittato dalle sole dimostrazioni e poi **congelato**. Produce un segnale scalare di progresso temporale $\phi(s)$ con support gating; la policy di controllo è un `DiscreteSkillActor` addestrato da zero con Discrete SAC + SIL filtrato.
- **Imitazione e primitive motorie dichiarate**:
  - Le **7 primitive motorie di basso livello** (`GRASP_0`, `LIFT_0`, `CARRY_TO_HANDOVER_0`, `GRASP_1`, `RELEASE_0_AND_RETREAT`, `PLACE_ON_TARGET`, `RELEASE_1`) sono controller geometrici/di forza stateless **fittati esclusivamente dalle $K$ dimostrazioni di training** (`fit_skill_library_from_demos`), con **0 pesi di `checkpoint14`**.
  - Nei run `rl_from_scratch`, l'actor discreto parte da pesi casuali (**0 imitazione supervisionata di azioni o etichette di skill**); il buffer SIL memorizza e ri-pesa **solo i rollout online generati dall'agente stesso** filtrati per progresso (`keep_mask`).
  - Nei controlli `bc_only`, l'actor è addestrato in modo puramente supervisionato per 40 epoche sulle etichette di skill estratte dalle $K$ demo (`0` interazioni RL).
- **Assistenze fisiche e guard attivi (identici alla baseline BC `checkpoint14`)**: restano attive le assistenze simulate configurate (`grasp_support=1.0`, profilo `anchored`, `placement_support`, `upright_grasp_support`) e i tre guard di runtime (`SupportedReleaseGuard`, `SecureReleaseInterlock`, `GripperLoadGuard`). La baseline BC `checkpoint14` è composta da **tre specialisti BC selezionati per destinazione** (`L5->R2`, `L6->R1`, `L4->R3`), non da una policy singola né non assistita.
- **Stati privilegiati del simulatore vs robot reale**: l'osservazione 21D e le feature TCC `object_12d` usano pose del peg, pose dei pioli bersaglio e forze alle dita lette direttamente dal simulatore PhysX/Isaac. Sul robot dVRK reale, posa 6D del peg e forze alle dita **non sono direttamente disponibili** senza percezione visiva/tattile dedicata e calibrazione metrica.
- **La reward non è una garanzia di sicurezza**: nessun robot fisico è stato usato o comandato. Come mostrano i dati sotto, i run RL producono fallimenti fisici sia durante il training sia in valutazione (inclusi picchi di forza $>1\text{ N}$).
- **Non è una riproduzione integrale di XIRL o GORDON**: non vengono usati encoder visivi RGB, grafi di oggetti GORDON o training sul robot reale.

---

## 2. Architettura e configurazione bloccata `SIL2`

I sorgenti attivi sono identici bit-per-bit (`diff -q` nullo) ai sorgenti archiviati di riferimento `sil2` (`logs/grasp_v2/irl_skill_dev98507_tcc_dense_sil2_k3_20261209_01/sources/`) e al checkpoint archiviato (`logs/grasp_v2/checkpoints/independent_tcc_skill_rl_20261209_01/sources/`):

- `tools/peg_grasp_v2/irl_unified_tcc_reward.py`:
  - Feature **`object_12d`**: 12 feature in metri esatti ancorate a oggetto e contatto (quota fondo peg, distanza 3D/XY/Z peg–target e decadimenti esponenziali $\exp(-d_{pt}/0{,}06)$, $\exp(-d_{xy}/0{,}02)$, $\tanh(\text{forza}/0{,}25)$ min/max per PSM1 e PSM2, prossimità punta PSM1–peg). Zero coordinate mondo XY, zero ID piolo sorgente, zero flag di progresso del simulatore.
  - Encoder `UnifiedTCCEncoder` (2 layer nascosti da 128, output 32D), 1.500 aggiornamenti con `samples_per_ep=96`, `temperature=0.1`, `support_scale_floor=0.5`, poi congelato.
  - Modalità di reward confrontate:
    - `unified_tcc_dense`: potenziale TCC con support gating + bonus terminali fisici (`+20` successo / `-2` fallimento).
    - `sparse_outcome_matched`: stessi bonus terminali fisici senza potenziale TCC (feature TCC azzerata in ingresso all'actor).
    - `unified_tcc_pure`: solo potenziale TCC con support gating, bonus terminali azzerati (`0 / 0`).
    - `none_bc_only`: nessuna reward RL (classificatore supervisionato `bc_only`).
- `tools/peg_grasp_v2/irl_tcc_skill_library.py`:
  - 7 skill asincrone eseguite in `AsyncOptionEnv` (`gamma_step=0.9997`, `gamma_opt=0.96`), con interlock `PLACE_ON_TARGET`/`RELEASE_1` sulla forza massima donatore `f0_max`.
  - Stato ad alto livello **21D invariante alla distanza tra coppie** (geometria relativa oggetto/contatto/pinze/allineamento + progresso TCC scalare 1D con gate, azzerato nei controlli `sparse`/`bc_only`).
- `tools/peg_grasp_v2/irl_tcc_skill_rl.py`:
  - `DiscreteSkillActor` + doppio `DiscreteSkillCritic` (hidden 128), `updates_per_transition=6`, `learning_starts=120`, `target_entropy_ratio=0.12`.
  - `SelfImitationBuffer` (`sil_weight=0.5`) con filtro `keep_mask` di progresso sui soli rollout online dell'agente. Le varianti sperimentali `SIL3`/`SIL4`/`SIL5` (scartate in sviluppo) non sono state reintrodotte.
- `tools/peg_grasp_v2/irl_tcc_skill_experiment.py`:
  - Budget RL standard: **240.000** interazioni di simulazione (`train_max_steps=7500`, 12 ambienti paralleli); ablasione budget a 360.000 su dev `98507`.
  - Valutazione fresca in processo Isaac separato (`--fresh-evaluation` o `--evaluate-archived-checkpoint`), con verifica rigorosa dei reset contro la baseline BC (`verified_reset`, tolleranza `1e-4`).

Suite di test unitari verificata su disco: `pytest -q tools/peg_grasp_v2/test_irl_*.py` → **54 passati, 3 sottotest passati** (`test_irl_tcc_skill.py`: 7/7 passati).

---

## 3. Protocollo sperimentale, dataset e split disgiunti

| Ruolo | Seed | Coppie valutate (episodi) | Dataset / Report di riferimento | Baseline BC `checkpoint14` |
| --- | --- | --- | --- | --- |
| **Demo training** | `98602`, `98603`, `98604` | `L5->R2`, `L6->R1`, `L4->R3` (pool demo; selezionate $K\in\{1,3\}$ per goal) | `irl_dual_action_batch_20261209_01/trajectories_seed98602.h5`, `irl_dual_action_train_20261209_01/trajectories_seed98603.h5`, `trajectories_seed98604.h5` | Demo BC dual-action (`requested_action` pre-guard + `action` post-guard) |
| **Dev (selezione `SIL2`)** | `98507` | `L5->R2` (4), `L6->R1` (4), `L4->R3` (4) | `irl_fresh_holdout_20261204_01/eval_seed98507/evaluation.json` | **12/12**, med 65,20 s, foro 0,011 mm, Fmax 0,586 N |
| **Test vergine 1** | `98701` | `L5->R2` (4), `L6->R1` (4), `L4->R3` (4) | `irl_virgin_test_bc_20261209_01/eval_seed98701/evaluation.json` | **12/12**, med 65,35 s, foro 0,019 mm, Fmax 0,591 N |
| **Test vergine 2** | `98702` | `L5->R2` (4), `L6->R1` (4), `L4->R3` (4) | `irl_virgin_test_bc_20261209_01/eval_seed98702/evaluation.json` | **12/12**, med 65,23 s, foro 0,012 mm, Fmax 0,583 N |
| **Coppie non viste (cross-pair)** | `98751` | `L5->R1` (4), `L6->R2` (4), `L4->R2` (4) | `irl_unseen_crosspairs_bc_20261209_01/eval_seed98751/evaluation.json` | **0/12** (12 timeout, 0 handover, med 180,00 s, `secure_release=207.800`) |
| **Video vergine (1 ep.)** | `98703` | `L5->R2` (1) | `irl_video_baseline_seed98703_20261209_01/evaluation/evaluation.json` | **1/1**, 63,56 s, foro 0,019 mm, Fmax 0,553 N |

Nessun iperparametro o dettaglio architetturale è stato modificato dopo il blocco di `SIL2` su dev `98507`. In tutti i **19 run** eseguiti, il controllo dei reset iniziali rispetto alla baseline BC riporta `evaluation_initial_max_abs_error = 0.0` e `reset_records_verified = true`, e ogni run dispone di un report appaiato ufficiale `paired_comparison.json` generato da `tools/peg_grasp_v2/irl_compare_policy_reports.py`.

---

## 4. Risultati sperimentali completi

> **Nota sulle mediane**: la durata mediana include i timeout censurati a destra (`180,00 s`), e l'errore mediano del foro riflette anche gli episodi non completati (~33–54 mm quando il peg non viene depositato sul piolo target). Le colonne `Train ep (S/F/T)` indicano gli episodi conclusi durante il training RL online (Successi / Fallimenti fisici / Timeout).

### 4.1 Split di sviluppo `98507` (baseline BC: 12/12, med 65,20 s, foro 0,011 mm, Fmax 0,586 N)

| Run (`logs/grasp_v2/...`) | Metodo / Reward | Demo $K$ (tot) | Interaz. RL | Seed RL | Successi | Per coppia (`L5→R2`, `L6→R1`, `L4→R3`) | Fail / TO | Prese / Hand. | Dec. RL | Med. durata | Med. foro | Fmax (N) | Guard (`sup`/`sec`/`load`) | Train ep (`S`/`F`/`T`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `irl_skill_dev98507_tcc_dense_sil2_k3_20261209_01` | `unified_tcc_dense` | 3 (9) | 240.396 | 98831 | **8/12** | 4/4, 2/4, 2/4 | 3 / 1 | 12 / 8 | 93 | 38,05 s | 0,013 mm | 0,588 | 6327 / 32778 / 0 | 39 (26/2/11) |
| `irl_skill_dev98507_tcc_dense_sil2_k3_360k_20261209_01` | `unified_tcc_dense` (360k) | 3 (9) | 360.000 | 98831 | **8/12** | 4/4, 3/4, 1/4 | 0 / 4 | 12 / 8 | 142 | 36,86 s | 0,013 mm | 0,523 | 6016 / 59047 / 0 | 66 (44/4/18) |
| `irl_skill_dev98507_tcc_dense_sil2_k1_20261209_01` | `unified_tcc_dense` ($K=1$) | 1 (3) | 240.216 | 98831 | **7/12** | 3/4, 4/4, 0/4 | 0 / 5 | 12 / 8 | 252 | 33,38 s | 0,076 mm | 0,751 | 16000 / 1667 / 3800 | 40 (15/9/16) |
| `irl_skill_dev98507_sparse_sil2_k3_20261209_01` | `sparse_outcome_matched` | 3 (9) | 240.192 | 98831 | **8/12** | 4/4, 4/4, 0/4 | 0 / 4 | 12 / 8 | 466 | 33,92 s | 0,015 mm | 0,412 | 6140 / 45350 / 0 | 31 (1/8/22) |
| `irl_skill_dev98507_tcc_pure_sil2_k3_20261209_01` | `unified_tcc_pure` (0 bonus) | 3 (9) | 240.132 | 98831 | **0/12** | 0/4, 0/4, 0/4 | 1 / 11 | 12 / 1 | 1463 | 180,00 s | 44,695 mm | 0,637 | 19172 / 20700 / 0 | 31 (1/9/21) |
| `irl_skill_dev98507_bconly_sil2_k3_20261209_01` | `bc_only` | 3 (9) | 0 | 98831 | **0/12** | 0/4, 0/4, 0/4 | 1 / 11 | 12 / 0 | 2677 | 180,00 s | 43,360 mm | 1,291 | 0 / 328 / 2 | — |
| `irl_skill_dev98507_bconly_sil2_k1_20261209_01` | `bc_only` ($K=1$) | 1 (3) | 0 | 98831 | **0/12** | 0/4, 0/4, 0/4 | 3 / 9 | 12 / 0 | 833 | 180,00 s | 44,589 mm | 1,097 | 0 / 179 / 7 | — |

### 4.2 Split di test vergini `98701` e `98702` (baseline BC: 12/12 su entrambi, 0 fail, 0 timeout)

| Split | Run (`logs/grasp_v2/...`) | Metodo / Reward | Interaz. RL | Seed RL | Successi | Per coppia (`L5→R2`, `L6→R1`, `L4→R3`) | Fail / TO | Prese / Hand. | Dec. RL | Med. durata | Med. foro | Fmax (N) | Guard (`sup`/`sec`/`load`) | Train ep (`S`/`F`/`T`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `98701` | `irl_skill_test98701_tcc_dense_s98831_20261209_01` **(ckpt)** | `unified_tcc_dense` | 240.396 | 98831 | **10/12** | 4/4, 3/4, 3/4 | 2 / 0 | 12 / 10 | 78 | 34,02 s | 0,004 mm | 0,545 | 8135 / 11271 / 0 | 39 (26/2/11) |
| `98701` | `irl_skill_test98701_tcc_dense_s98832_20261209_01` | `unified_tcc_dense` | 240.732 | 98832 | **0/12** | 0/4, 0/4, 0/4 | 0 / 12 | 12 / 0 | 1362 | 180,00 s | 33,003 mm | 0,427 | 0 / 97467 / 0 | 27 (0/3/24) |
| `98701` | `irl_skill_test98701_sparse_s98831_20261209_01` | `sparse_outcome_matched` | 240.192 | 98831 | **8/12** | 4/4, 4/4, 0/4 | 0 / 4 | 12 / 8 | 525 | 33,73 s | 0,023 mm | 0,414 | 6028 / 53526 / 0 | 31 (1/8/22) |
| `98701` | `irl_skill_test98701_tcc_pure_s98831_20261209_01` | `unified_tcc_pure` | 240.072 | 98831 | **0/12** | 0/4, 0/4, 0/4 | 0 / 12 | 12 / 2 | 1373 | 180,00 s | 44,646 mm | 0,487 | 19016 / 31220 / 0 | 31 (1/9/21) |
| `98701` | `irl_skill_test98701_bconly_s98831_20261209_01` | `bc_only` | 0 | 98831 | **0/12** | 0/4, 0/4, 0/4 | 2 / 10 | 12 / 0 | 2144 | 180,00 s | 45,232 mm | 1,030 | 0 / 9800 / 28 | — |
| `98702` | `irl_skill_test98702_tcc_dense_s98833_20261209_01` | `unified_tcc_dense` | 241.164 | 98833 | **11/12** | 4/4, 4/4, 3/4 | 1 / 0 | 12 / 11 | 79 | 33,36 s | 0,017 mm | 1,151 | 8632 / 560 / 0 | 45 (27/7/11) |
| `98702` | `irl_skill_test98702_archived_eval_20261209_01` | Eval cross-seed ckpt `98831` | 0 *(240k)* | 98831 | **5/12** | 2/4, 1/4, 2/4 | 5 / 2 | 12 / 6 | 116 | 63,84 s | 4,636 mm | 0,596 | 5651 / 54133 / 0 | archiviato |
| `98702` | `irl_skill_test98702_bconly_s98833_20261209_01` | `bc_only` | 0 | 98833 | **0/12** | 0/4, 0/4, 0/4 | 0 / 12 | 12 / 2 | 1554 | 180,00 s | 44,833 mm | 0,500 | 24669 / 0 / 0 | — |

### 4.3 Generalizzazione su coppie non viste `98751` (`L5->R1`, `L6->R2`, `L4->R2`; baseline BC: 0/12)

| Run (`logs/grasp_v2/...`) | Modalità | Interaz. RL su unseen | Seed RL | Successi | Per coppia (`L5→R1`, `L6→R2`, `L4→R2`) | Fail / TO | Prese / Hand. | Dec. RL | Med. durata | Med. foro | Fmax (N) | Guard (`sup`/`sec`/`load`) | Train ep (`S`/`F`/`T`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline BC `checkpoint14` (`eval_seed98751`) | 3 specialisti BC | 0 | — | **0/12** | 0/4, 0/4, 0/4 | 0 / 12 | 12 / 0 | — | 180,00 s | 53,807 mm | 0,575 | 0 / 207800 / — | — |
| `irl_skill_unseen98751_zeroshot_20261209_01` | **Zero-shot** ckpt archiviato | **0** | 98831 | **8/12** | **4/4, 2/4, 2/4** | 4 / 0 | 12 / 8 | 76 | **38,30 s** | **0,001 mm** | 0,712 | 5837 / 14030 / 2 | archiviato |
| `irl_skill_unseen98751_tcc_adapt_20261209_01` | RL da zero `unified_tcc_dense` | 240.192 | 98841 | **0/12** | 0/4, 0/4, 0/4 | 0 / 12 | 12 / 1 | 1556 | 180,00 s | 44,603 mm | 0,419 | 12597 / 4 / 0 | 27 (0/3/24) |
| `irl_skill_unseen98751_sparse_adapt_20261209_01` | RL da zero `sparse_outcome_matched` | 240.420 | 98841 | **0/12** | 0/4, 0/4, 0/4 | 0 / 12 | 12 / 0 | 160 | 180,00 s | 44,555 mm | 0,419 | 0 / 0 / 0 | 29 (0/6/23) |

---

## 5. Analisi scientifica critica

### 5.1 Sensibilità forte e bimodale a inizializzazione e seed RL
I risultati su tre seed RL indipendenti (`98831`, `98832`, `98833`) sugli split vergini `98701`/`98702` e un quarto seed (`98841`) sulle coppie non viste `98751` evidenziano un comportamento nettamente **bimodale** al budget di 240k interazioni:
- Quando l'esplorazione iniziale scopre precocemente una traiettoria completa e attiva il buffer SIL filtrato (`seed 98831`: 26/39 successi in training; `seed 98833`: 27/45 successi in training), la policy converge a una sequenza pulita da 78–79 decisioni totali su 12 episodi, raggiungendo **10/12** (`98701`) e **11/12** (`98702`) con **0 timeout**.
- Quando invece l'esplorazione iniziale non raggiunge alcun successo entro le prime ~27–30 traiettorie (`seed 98832`: 0/27 in training; `seed 98841`: 0/27 in training), il buffer SIL non riceve mai episodi riusciti e la policy rimane bloccata a **0/12** (12 timeout).
- Inoltre, la valutazione cross-seed dello stesso checkpoint archiviato (`seed 98831`) passa da **10/12** su `98701` a **5/12** su `98702` (e **8/12** su `98751`): questo mostra una varianza reale anche tra configurazioni di reset diverse (5/12 su `98702` con 5 fallimenti fisici e 2 timeout, per un aggregato di 15/24 = 62,5% sui due seed vergini visti contro 24/24 di BC).

### 5.2 Contributo reale di TCC rispetto alla reward sparsa (`unified_tcc_dense` vs `sparse_outcome_matched`)
I dati **non** supportano una narrazione semplicistica di superiorità incondizionata di TCC; mostrano invece differenze meccaniche precise e compromessi chiari:
- **Dove TCC aiuta chiaramente**:
  1. **Efficienza di esplorazione in training**: sullo stesso seed `98831`, `unified_tcc_dense` ottiene **26/39** successi durante il training contro appena **1/31** di `sparse_outcome_matched` (con 2 vs 8 fallimenti fisici in training).
  2. **Copertura della coppia più lunga `L4->R3` e qualità della sequenza di skill**: `unified_tcc_dense` scopre e utilizza tutte le 7 skill (inclusi `CARRY_TO_HANDOVER_0` e `RELEASE_1`), risolvendo `L4->R3` in `2/4` (`98507`), `3/4` (`98701`, seed `98831`) e `3/4` (`98702`, seed `98833`) con **78–93 decisioni RL** complessive. Al contrario, `sparse_outcome_matched` non scopre mai `CARRY_TO_HANDOVER_0` (`0`) né `RELEASE_1` (`0`), fallisce `L4->R3` in tutti i casi (**0/4** su `98507` e **0/4** su `98701`) e oscilla centinaia di volte su `RELEASE_0_AND_RETREAT` (**466–525 decisioni**).
  3. **Sulle coppie non viste (`98751`, seed `98841`)**: pur terminando entrambi a `0/12`, `unified_tcc_dense` spinge l'agente attraverso `GRASP_0 → LIFT_0 → GRASP_1 → RELEASE_0_AND_RETREAT → PLACE_ON_TARGET` (12/12 prese del ricevitore e 1 handover), mentre `sparse_outcome_matched` resta bloccato a `GRASP_0`/`LIFT_0` con `0` attivazioni di tutte le 5 skill successive.
- **Dove TCC NON è superiore (o è peggiore)**:
  1. Su dev `98507`, `sparse_outcome_matched` pareggia il punteggio di `unified_tcc_dense` (**8/12** vs **8/12**), ma con **0 fallimenti fisici** contro 3 (a 240k) e una forza massima inferiore (**0,412 N** contro **0,588 N**).
  2. Su test `98701`, `sparse_outcome_matched` ottiene `8/12` con **0 fallimenti fisici** e `Fmax=0,414 N`, contro `10/12` ma **2 fallimenti fisici** e `Fmax=0,545 N` di `unified_tcc_dense`.
  3. Estendendo `unified_tcc_dense` a `360k` su `98507`, i fallimenti fisici scendono da 3 a 0 (`Fmax=0,523 N`), ma i successi restano invariati a `8/12` (con 4 timeout).

### 5.3 Fallimento di `unified_tcc_pure` (senza bonus terminali)
Su entrambi gli split (`98507` e `98701`), `unified_tcc_pure` ottiene **0/12** (`1/31` successi in training, `11–12` timeout in eval). Il solo potenziale denso TCC guida l'agente verso la regione di progresso (`PLACE_ON_TARGET`/`RELEASE_1` attivati centinaia di volte, 1–2 handover), ma senza un segnale terminale di completamento (`+20/-2`) l'agente non consolida mai il rilascio libero finale sul piolo bersaglio. Pertanto, nel protocollo `SIL2`, **il potenziale TCC agisce come shaping di progresso che richiede comunque il segnale d'esito terminale**.

### 5.4 Fallimento della selezione supervisionata senza RL (`bc_only`)
Su tutti e quattro i run `bc_only` (`98507` K=3, `98507` K=1, `98701` s98831, `98702` s98833), il risultato è costantemente **0/12** (**0/48** complessivo), pur con accuratezza di classificazione offline $>99\%$ sui frame dimostrativi (`final_acc = 0,9922`). In ciclo chiuso, lievi discrepanze di stato tra le primitive e le traiettorie BC originali inducono covariate shift immediato e chattering (`833–2677` decisioni per 12 episodi), con picchi di forza oltre il limite di sicurezza (`1,291 N`, `1,097 N`, `1,030 N`). L'apprendimento RL online è quindi indispensabile per chiudere il ciclo sulle primitive estratte.

### 5.5 Impatto del budget dimostrativo: `K=1` vs `K=3`
Con una sola dimostrazione per coppia (`K=1`, 3 demo totali su `98507`), `unified_tcc_dense` raggiunge comunque **7/12** (`L5->R2: 3/4, L6->R1: 4/4, L4->R3: 0/4`, 0 fallimenti fisici in eval), dimostrando che la pipeline funziona anche in regime extreme few-shot. Tuttavia, rispetto a `K=3` (9 demo), il regime `K=1` soffre di maggiore instabilità in training (`9` fallimenti vs `2`), incapacità di risolvere `L4->R3` (`0/4` vs `2/4`), forza massima superiore (`0,751 N` vs `0,588 N`) e un forte incremento degli interventi di carico (`load_relief = 3.800` contro `0`).

### 5.6 Generalizzazione su coppie non viste (`98751`: `L5->R1`, `L6->R2`, `L4->R2`)
Questo è il contrasto più netto rispetto alla baseline BC:
- Gli specialisti BC `checkpoint14` falliscono completamente (**0/12**, 0 handover, 12 timeout, `207.800` interventi `secure_release`), perché la loro architettura seleziona un esperto addestrato solo sulle tre coppie note.
- Lo stesso checkpoint indipendente archiviato (`independent_tcc_skill_rl_20261209_01`), addestrato solo su `L5->R2`, `L6->R1`, `L4->R3`, esegue **8/12 trasferimenti completi zero-shot** sulle tre coppie mai viste (`L5->R1: 4/4`, `L6->R2: 2/4`, `L4->R2: 2/4`, 0 timeout, mediana 38,30 s, errore foro mediano 0,001 mm, `Fmax=0,712 N`), grazie allo stato 21D invariante alla coppia e alle primitive parametriche relative a peg e target.
- Rimangono tuttavia **4/12 fallimenti fisici** (2 su `L6->R2`, 2 su `L4->R2`), e il tentativo di riaddestrare da zero direttamente su `98751` con seed `98841` non converge entro 240k (`0/12` sia TCC sia sparse).

### 5.7 Completamento del task vs sicurezza e qualità dell'esecuzione
- **Velocità e precisione**: nei run convergenti (`98701` s98831, `98702` s98833, video `98703`), la policy indipendente completa il trasferimento in **33,36–34,02 s** (mediana) contro **63,56–65,35 s** della BC (~47–49% più rapida), con errori medi del foro comparabili o migliori (`0,001–0,017 mm` vs `0,011–0,019 mm`).
- **Sicurezza e affidabilità**: la maggiore rapidità **non** coincide con una maggiore sicurezza. Sulle coppie viste la BC ottiene `36/36` (0 fallimenti, `Fmax <= 0,591 N`), mentre i run RL convergenti presentano fallimenti fisici in valutazione (`1–5/12`, con un picco di `1,151 N` su `L4->R3` in `98702` s98833) e `2–9` fallimenti fisici durante il training online, oltre a un uso maggiore di `supported_release_interventions` (~6.000–8.600 contro ~1.335–1.415 della BC).

---

## 6. Checkpoint archiviato e video frontale verificato (`AGENTS.md`)

### 6.1 Checkpoint conservato e integrità SHA256
- Cartella archivio: `logs/grasp_v2/checkpoints/independent_tcc_skill_rl_20261209_01/`
- Manifest verificato: `logs/grasp_v2/checkpoints/independent_tcc_skill_rl_20261209_01/manifest.json`
- Origine: run `irl_skill_test98701_tcc_dense_s98831_20261209_01` (`unified_tcc_dense`, `K=3`, `240.396` interazioni RL, seed `98831`, `10/12` su `98701`, `5/12` cross-seed su `98702`, `8/12` zero-shot su `98751`).
- Integrità confermata su disco:
  - `policy.pt` SHA256: `b7a36be62516e1205b8e12e8450bd98615eeb7cbf8d33683c8cc7cb5d4b81a86`
  - `config.json` SHA256: `4bcec6b595c9b9c574acf3b0b17b65716f0cf3abfcedc46f4e5c5c8efa86affd`
  - Tutti i 9 sorgenti in `sources/` e i 3 dataset di training verificati senza discrepanze.
  - `bc_policy_in_loop = false`, `teacher_at_inference = false`.

### 6.2 Video frontale di un episodio completo riuscito (seed vergine `98703`)
- **Video conservato**: `logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.mp4`
- **SHA256 video**: `90f1038c8d8e50f984ac64604dfd694de5c4ada9828b769f8a439bc5b856e40f`
- **Report fisico dell'episodio**: `logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.evaluation.json` (copia verificata di `logs/grasp_v2/irl_skill_video_seed98703_20261209_01/rl_probe.json`)
- **Metadati SHA256 completi**: `logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01_metadata.json`
- **Baseline BC sullo stesso reset `98703`**: `logs/grasp_v2/irl_video_baseline_seed98703_20261209_01/` (`L5->R2`, successo, 6.356 step = 63,56 s, foro 0,019 mm, Fmax 0,553 N) e confronto appaiato in `logs/grasp_v2/irl_skill_video_seed98703_20261209_01/paired_comparison.json`.
- **Esito fisico e verifica tecnica (`irl_video_verification.verify_episode_video`)**:
  - Coppia `L5->R2`, **successo completo** (`success=true`, `failure=false`, `timeout=false`), `evaluation_initial_max_abs_error = 0.0`.
  - Durata **33,56 s** (3.356 step di controllo a 100 Hz; **839 frame** esatti a 25 fps, 1280×720, decodifica `ffmpeg -f null -` integrale senza errori).
  - Errore finale del foro: **0,00091 mm**; forza di picco alle dita: **0,357 N**; interventi guard: `supported_release=738`, `secure_release=0`, `load_relief=0`.
  - Sequenza di **6 decisioni RL** senza indecisioni: `GRASP_0 (1) → LIFT_0 (1) → GRASP_1 (1) → RELEASE_0_AND_RETREAT (1) → PLACE_ON_TARGET (1) → RELEASE_1 (1)`.
- **Ispezione visiva di 4 frame PNG estratti** (`logs/grasp_v2/irl_skill_video_seed98703_20261209_01/frames/`):
  - `frame_01_start.png` (0,5 s): vista frontale completa della board e dei due PSM con peg sul piolo L5.
  - `frame_02_grasp_lift.png` (10,0 s): presa e sollevamento verticale del peg da L5 tramite PSM1.
  - `frame_03_handover.png` (20,0 s): scambio bimanuale pulito a mezz'aria tra PSM1 e PSM2 sopra la board.
  - `frame_04_end.png` (33,0 s): peg depositato verticalmente e centrato sul piolo target R2 con entrambe le pinze libere e ritratte.
- **Comando SCP per scaricare il video sul Mac**:
  ```bash
  scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.mp4 ~/Downloads/
  ```

---

## 7. Riproducibilità

Ambiente Python: `/home/francesco/miniconda3/envs/PegTransfer/bin/python` (Isaac Sim 5.1, NVIDIA RTX 6000 Ada, driver 580.196.11). Usare sempre nuove cartelle di `--output` per non sovrascrivere artefatti esistenti ed eseguire un solo job GPU Isaac alla volta.

```bash
# 1. Verifica test unitari
/home/francesco/miniconda3/envs/PegTransfer/bin/python -m pytest -q tools/peg_grasp_v2/test_irl_*.py

# 2. Training SIL2 + valutazione fresca su split vergine 98702 (esempio seed 98833)
/home/francesco/miniconda3/envs/PegTransfer/bin/python -u tools/peg_grasp_v2/irl_tcc_skill_experiment.py \
  --train-datasets \
    logs/grasp_v2/irl_dual_action_batch_20261209_01/trajectories_seed98602.h5 \
    logs/grasp_v2/irl_dual_action_train_20261209_01/trajectories_seed98603.h5 \
    logs/grasp_v2/irl_dual_action_train_20261209_01/trajectories_seed98604.h5 \
  --baseline-dataset logs/grasp_v2/irl_virgin_test_bc_20261209_01/trajectories_seed98702.h5 \
  --baseline-report logs/grasp_v2/irl_virgin_test_bc_20261209_01/eval_seed98702/evaluation.json \
  --output logs/grasp_v2/irl_skill_test98702_tcc_dense_REPRO \
  --policy-mode rl_from_scratch --reward-mode unified_tcc_dense \
  --interactions 240000 --train-seed 98833 --reward-seed 98833 \
  --budget-per-goal 3 --fresh-evaluation

# 3. Valutazione zero-shot del checkpoint archiviato su coppie non viste 98751
/home/francesco/miniconda3/envs/PegTransfer/bin/python -u tools/peg_grasp_v2/irl_tcc_skill_experiment.py \
  --evaluate-archived-checkpoint logs/grasp_v2/checkpoints/independent_tcc_skill_rl_20261209_01 \
  --baseline-dataset logs/grasp_v2/irl_unseen_crosspairs_bc_20261209_01/trajectories_seed98751.h5 \
  --baseline-report logs/grasp_v2/irl_unseen_crosspairs_bc_20261209_01/eval_seed98751/evaluation.json \
  --output logs/grasp_v2/irl_skill_unseen98751_zeroshot_REPRO \
  --policy-mode rl_from_scratch --reward-mode unified_tcc_dense \
  --interactions 0 --train-seed 98831 --reward-seed 98831 --budget-per-goal 3 --allow-heldout-pairs

# 4. Registrazione video frontale dal solo checkpoint archiviato (seed 98703)
/home/francesco/miniconda3/envs/PegTransfer/bin/python -u tools/peg_grasp_v2/irl_tcc_skill_experiment.py \
  --evaluate-archived-checkpoint logs/grasp_v2/checkpoints/independent_tcc_skill_rl_20261209_01 \
  --baseline-dataset logs/grasp_v2/irl_video_baseline_seed98703_20261209_01/trajectory.h5 \
  --baseline-report logs/grasp_v2/irl_video_baseline_seed98703_20261209_01/evaluation/evaluation.json \
  --output logs/grasp_v2/irl_skill_video_seed98703_REPRO \
  --policy-mode rl_from_scratch --reward-mode unified_tcc_dense \
  --interactions 0 --train-seed 98831 --reward-seed 98831 --budget-per-goal 3 --capture-front-video
```

---

## 8. Limiti e cosa non è stato verificato

1. **Nessuna esecuzione o validazione sul robot fisico dVRK**: tutti i risultati sono esclusivamente in simulazione Isaac Sim/PhysX.
2. **Osservazioni privilegiate**: posa 6D esatta del peg, posizioni dei pioli e forze ai pad delle pinze provengono dal simulatore e non da telecamere endoscopiche o sensori reali.
3. **Assistenze simulate e guard attivi**: non è stata dimostrata la riuscita dell'intero task senza molla virtuale di presa, supporto di posizionamento e i tre guard (`grasp_support=0`).
4. **Sensori di forza parziali**: `peak_force_n` misura solo i contatti ai pad delle dita; eventuali urti degli steli o dei polsi con la board o tra i bracci non sono integralmente coperti da questa metrica.
5. **Varianza tra seed e tra split di test**: con soli 3 seed RL sui test vergini (`10/12`, `0/12`, `11/12`) e un solo seed su `98751` da zero (`0/12`), la stima statistica della probabilità di convergenza resta preliminare; è chiaro tuttavia che la varianza di esplorazione iniziale è un limite critico aperto.
6. **Un solo checkpoint archiviato (`seed 98831`)**: anche se `seed 98833` su `98702` ha ottenuto `11/12`, il protocollo bloccato ha mantenuto l'actor effimero in memoria senza salvare un secondo checkpoint; l'unico checkpoint permanente e verificato con video frontale è `independent_tcc_skill_rl_20261209_01`.
7. **Nessuna verifica su perturbazioni oltre ±0,25 mm / ±1°** né su dimostrazioni reali di chirurghi umani né su vincoli formali di safety RL (CMDP/Lagrangian/barrier functions).
8. **Controllo `sparse_outcome_matched` su `98702` (seed `98833`)**: non eseguito nel protocollo fissato (il confronto controllato TCC vs sparse è stato completato su `98507`, `98701` e `98751`).
9. **Stato interno PhysX**: il controllo `max_abs_error = 0.0` verifica l'identità delle osservazioni iniziali 110D e dei metadati di reset, ma non garantisce identità bit-per-bit di ogni stato interno non osservato del solver PhysX tra processi separati.
