Aggiornamento26 ottobre: pipeline di apprendimento ripresa sulla presa PSM2
1mm più alta. Il pilota3/4 permette ora nuova raccolta senza promuovere il
checkpoint. Aggiunto aiuto esplicito al rilascio; criteri fisici invariati.
[Strategia, soglie e controlli](docs/CHECKPOINT14_CONTINUOUS_RECOVERY.md).

<!-- checkpoint14-transfer-recovery-20261022 -->
Aggiornamento checkpoint14 (23 ottobre): raccolta assistita10/12, BC addestrata;
corretto lo stallo di apertura con vincolo temporaneo appreso dai TRAIN.
Nuova policy: pilota4/4, valutazione estesa11/16 con5 timeout;
aiuti temporanei dichiarati. Pipeline ferma alla soglia di avanzamento.
Video e modello intermedio conservati il26 ottobre (vedi voce dedicata). Nessun checkpoint nuovo
certificato. Stato: `bash peg_grasp_v2.sh checkpoint14-status` dalla cartella
del progetto. [Dettagli del recupero](docs/CHECKPOINT14_RECOVERY_IK.md).

# Dual-PSM peg transfer

Progetto Isaac Sim / Isaac Lab per il peg transfer con due dVRK Patient Side Manipulators.

Le sei tracce di simulazione più grandi sono archiviate con Git LFS. Prima di clonare il repository, installare Git LFS ed eseguire `git lfs install`; per scaricare le tracce in un clone esistente, eseguire `git lfs pull` dalla cartella del progetto. I file mantengono nomi e contenuti originali.

**Ultimo risultato — checkpoint13:** spostamenti più rapidi, con presa, scambio e inserimento lenti. **12/12** successi nella conferma; durata media **46,3 s contro 53,0 s** di checkpoint12, circa **13% in meno**. Video con tre trasferimenti consecutivi riusciti: **L5→R2, L6→R1, L4→R3**. È BC con aiuti temporanei alla presa e al deposito. [Replay, video e report](#checkpoint13-spostamenti-piu-rapidi-interazioni-lente).

Report breve per la presentazione: [checkpoint1.txt](checkpoint1.txt), riferito al risultato tecnico checkpoint13. Nuova pipeline sperimentale: [BC + SAC residuale, parametri e comandi](docs/BC_SAC_RESIDUAL.md). Mantiene la BC congelata e gli aiuti fisici; i risultati SAC devono superare i confronti fisici prima di diventare un nuovo checkpoint.

Pilot BC+SAC V1 fermato prima degli aggiornamenti SAC: baseline **12/12**, raccolta BC iniziale **5/6**, con un timeout PSM2 su L4→R3. Nessun candidato o nuovo video prodotto. Corretto il supervisore, che aveva tentato la valutazione dopo l'arresto; ora verifica report, errori e artefatti oltre al codice d'uscita. Checkpoint13 rimane il riferimento conservato. [Stato V1](logs/grasp_v2/bc_sac_residual_v1/status.json).

**Rilancio V4:** stallo corretto con recupero temporaneo della pressione di PSM1; **6/6** trasferimenti completi sullo stesso seed prima fallito e **12/12** nella baseline variata, dieci controlli CUDA passati. Collisioni originali e criteri fisici invariati; aiuto alla molla e all'apertura solo nella perdita di presa prima del contatto PSM2. Seguire con `watch -n 5 cat logs/grasp_v2/bc_sac_residual_v4/status.json`. Il workflow esegue raccolta BC, SAC, conferma12 e registra il candidato in `logs/grasp_v2/videos/bc_sac_residual_v4.mp4`; il video sarà disponibile dopo queste fasi. Download dal Mac: `scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/bc_sac_residual_v4.mp4 ~/Downloads/`. [Configurazione e comandi](docs/BC_SAC_RESIDUAL.md).

Il checkpoint1 completa il trasferimento **L5 → R2**: 100/100 successi nella configurazione fissa con presa assistita. È stato addestrato per imitazione (Behavior Cloning); la pipeline SAC è disponibile per gli aggiornamenti tramite reward. Sequenziamento e controllo del braccio inattivo restano programmati. Il checkpoint2 verifica la presa fisica PSM1 senza agganci: 3/3 episodi riusciti. Il nuovo riferimento checkpoint3 completa la sequenza v2 **3/3 volte con un vincolo temporaneo sul peg**; usa la rete PSM1 già salvata e un controller programmato per il resto del task.

Il checkpoint4 estende il controllo neurale all'intera sequenza v2: **3/3 episodi completi verificati sulla RTX 6000**, con il vincolo temporaneo e la sequenza delle fasi programmata. I checkpoint precedenti restano conservati.

### Autonomia: BC, recupero dagli errori e posizioni variabili

La rete **V38 completa 3/3 trasferimenti nativi L5 → R2 nella prova fissa**. Non è ancora certificata con posizioni variate. V39 usa gli stessi pesi e aggiunge un vincolo temporaneo di presa: **3/3 trasferimenti assistiti**, senza insegnante durante l’inference. È BC, non SAC. La prima conferma assistita mostra ancora errori di presa e deposito. V41 prova una presa più salda e una guida temporanea di centraggio dopo il rilascio; il curriculum riduce i vincoli al 100%, 50%, 25%, 10% e 0%, soltanto con almeno 15/16 successi su ciascuno di due seed. Il checkpoint5 conserva il pickup nativo 62/64; checkpoint4 conserva il precedente full assistito. [Stato e comandi aggiornati](PEG_AUTONOMY.md).

Il primo curriculum varia la posizione del peg di ±0,5 mm e la rotazione di ±2° intorno al post L5. Sono in confronto BC con memoria, pose future e pose scelte direttamente dalla rete; DAgger raccoglie correzioni durante l'approccio. Una prova separata verifica l'handover fisico senza vincolo prima di addestrarlo. I modelli conservano pesi e sorgenti; `autonomy-play` verifica e usa la copia originale. [Procedura e comandi](PEG_AUTONOMY.md).

## checkpoint5: autonomous pickup, full transfer in progress

PSM1 raggiunge il peg, chiude la pinza e lo solleva con presa fisica: **31/32 episodi con seed 123 e 31/32 con seed 9876**. Posizione variata di ±0,5 mm e rotazione di ±2° intorno a L5. Un arresto per forza eccessiva in ciascun gruppo; nessun timeout.

È una rete **BC**, con scelta appresa dei comportamenti e controllo neurale della pinza. Usa lo stato della simulazione e IK; non usa un insegnante o agganci al peg durante l'inference. Il checkpoint5 certifica soltanto il pickup; i nuovi esperimenti full hanno cartelle separate. Pesi, codice e report sono conservati separatamente: le nuove modifiche non li sostituiscono. [Report del checkpoint](milestones/checkpoint5-native-pickup-bc.json).

Sul desktop della workstation:

```bash
conda activate PegTransfer
bash peg_grasp_v2.sh checkpoint5-play
```

Da SSH, per registrare un episodio con camera frontale:

```bash
conda activate PegTransfer
bash peg_grasp_v2.sh checkpoint5-video
```

Il video si trova nella nuova cartella `logs/grasp_v2/checkpoint5-video_.../inference_front.mp4`. I comandi verificano pesi e codice originali; conservare anche l'ambiente Isaac e gli asset locali sulla workstation.

## checkpoint7: full task with temporary grasp support

La rete BC completa **3/3 episodi fissi L5 → R2** con una molla virtuale che aiuta la presa. Il deposito avviene con il vincolo rilasciato. È un riferimento assistito: la robustezza con posizioni variate e il full senza vincolo non sono certificati da questa prova. Pesi, codice e report sono conservati separatamente; le nuove modifiche non li sostituiscono. [Report](milestones/checkpoint7-assisted-full-bc-pilot.json).

Sul desktop della workstation:

```bash
conda activate PegTransfer
bash peg_grasp_v2.sh checkpoint7-play
```

Da SSH, per registrare un episodio con camera frontale:

```bash
conda activate PegTransfer
bash peg_grasp_v2.sh checkpoint7-video
```

Il video viene salvato nella nuova cartella `logs/grasp_v2/checkpoint7-video_.../inference_front.mp4`. Questi comandi verificano l’archivio e ripristinano l’assistenza della prova originale. Richiedono l’ambiente Isaac e gli asset originali della workstation. Il [video già verificato](.checkpoint_runs/checkpoint7-assisted-full-bc-pilot-video/inference_front.mp4) mostra un episodio completo (49 s, camera frontale); [report](milestones/checkpoint7-assisted-full-bc-pilot-video.json).

## checkpoint8: full task with temporary grasp and placement constraints

La rete BC V41 completa **3/3 task L5 → R2** nella prova fissa. Una molla aiuta la presa; una guida temporanea centra il peg dopo il rilascio. Entrambe sono disattivate prima del successo. La chiusura del simulatore è verificata. Con ±0,25 mm / ±1° ha ottenuto **31/32 full assistiti** su due seed; dimezzando i vincoli, 29/32: la riduzione si è fermata. Questo checkpoint conserva il pilot assistito, senza certificare il full nativo. [Report conservato](milestones/checkpoint8-assisted-full-bc-constraints.json).

```bash
conda activate PegTransfer
# Inference sul desktop della workstation:
bash peg_grasp_v2.sh checkpoint8-play
# Oppure registra un nuovo video da SSH:
bash peg_grasp_v2.sh checkpoint8-video
```

La riduzione dei vincoli V41 è terminata al livello 50%. Il nuovo lavoro separato riguarda velocità e randomizzazione sullo stesso piolo:

```bash
watch -n 5 cat logs/grasp_v2/autonomy_motion_positions_v42/status.json
```

### Velocità e piccoli spostamenti sullo stesso piolo — V42

Checkpoint8 resta riproducibile alla velocità originale. **V42 è concluso:** con ±0,25 mm / ±1° ottiene **31/32 successi** (16/16 e 15/16). Le velocità maggiori sono state respinte: **13/16** con 1,5× in aria / 1,25× in contatto e **11/16** con 1,5× solo in aria. Si conserva quindi la velocità originale. Pinze, tempi di stabilità, limiti dei giunti e forze ammesse restano invariati.

A ±0,5 mm / ±2° conclude **30/32** (16/16 e 14/16): non supera la soglia di 15/16 per ciascun seed. I due fallimenti riguardano la chiusura di PSM2 durante il transfer; la presa e il lift di PSM1 riescono in tutti i casi. Il curriculum si arresta senza ampliare ulteriormente le perturbazioni e senza riaddestrare l'approccio PSM1. Report: [stato V42](logs/grasp_v2/autonomy_motion_positions_v42/status.json). Sono risultati **assistiti**, con molla di presa e guida del deposito.

Il peg rimane su L5; board e pioli non si spostano. Al reset si decentrano il foro rispetto al piolo e si ruota il peg attorno al foro. La destinazione resta R2. I livelli sono:

| Livello | Decentramento massimo per asse XY | Rotazione |
| --- | --- | --- |
| 0 | 0 mm | 0° |
| 1 | ±0,25 mm | ±1° |
| 2 | ±0,50 mm | ±2° |
| 3 | ±0,75 mm | ±3,5° |
| 4 | ±1,00 mm | ±5° |

Ogni aumento richiede almeno **15/16 task completi per ciascuno dei due seed**, con la stessa policy. L'assistenza resta al 100% durante questo confronto. Se peggiora l'approccio, il programma raccoglie esempi assistiti e prova un fine-tuning BC limitato ai movimenti di approccio PSM1. Presa, pinze e passaggio fra i PSM restano protetti; servono nuove prove fisiche anche sulle condizioni precedenti. Un errore di handover/deposito arresta l'allargamento e viene conservato per una correzione mirata.

Questi comandi usano l'ultima policy verificata, alla velocità originale; `--randomized` usa il livello superato di ±0,25 mm / ±1°:

```bash
conda activate PegTransfer
bash peg_grasp_v2.sh autonomy-motion-play
# Prova le perturbazioni dell'ultimo livello superato:
bash peg_grasp_v2.sh autonomy-motion-play --randomized
# Registra da SSH:
bash peg_grasp_v2.sh autonomy-motion-play --video
```

V43 ha registrato osservazioni e azioni durante il transfer sui casi del seed 9876, senza cambiare pesi o criteri di successo. Per seguirne la diagnosi:

```bash
tail -f logs/grasp_v2/autonomy_handover_diagnostic_v43_startup.log
cat logs/grasp_v2/autonomy_handover_diagnostic_v43/diagnostic_status.json
```

Non serve rilanciare V42. Per un futuro esperimento separato, scegli una cartella di output nuova:

```bash
bash peg_grasp_v2.sh autonomy-motion-curriculum \
  --policy .checkpoint_runs/checkpoint8-assisted-full-bc-constraints/model/policy.pt \
  --output logs/grasp_v2/autonomy_motion_positions_NEW
```

### Correzione della presa PSM2 — V47/V48

V43 conferma **14/16 task completi**, con un timeout e una caduta nella chiusura PSM2. Nel timeout la rete smette di chiudere con forze di circa 0,12/0,18 N: PSM2 è vicino al proprio obiettivo, ma la presa resta debole. Presa e lift PSM1 riescono in tutti i 16 casi.

La prima prova V45 usava una presa PSM2 diversa ed è stata interrotta prima del training V46. V47 usa la stessa geometria del checkpoint: parete300°, profondità4 mm, tilt0°, apertura0,25 rad. V47 raccoglie recuperi: la rete esegue l'approccio fino al passo 2650; poi l'insegnante riparte dal peg realmente sollevato e completa il transfer/deposito. È raccolta supervisionata, non una valutazione autonoma. V48 attende dati completi e chiusura corretta, poi allena una rete aggiuntiva per la pinza PSM2 durante chiusura/rilascio del donatore: **BC, 2.000 aggiornamenti CUDA, lr 0,00005, batch 1.024**. I pesi già esistenti, compreso il pickup PSM1, restano identici. L'insegnante non viene aggiunto all'inference.

Il candidato passa prima il pilot fisso 3/3 e le condizioni precedenti sui seed123/9876, poi ±0,5 mm / ±2° su due seed nuovi, 2468/54321. Servono almeno 15/16 per ciascun seed; vincoli e criteri fisici restano invariati. Nessuna sostituzione automatica di checkpoint8. **67 controlli CUDA superati**; il controllo con due aggiornamenti sintetici verifica solo l'isolamento dei pesi, non il successo fisico.

**V48 è concluso e verificato:** pilot fisso 3/3; ±0,25 mm / ±1°:16/16 e15/16; ±0,5 mm / ±2° sui seed nuovi2468/54321:15/16 e16/16, cioè **31/32 task completi assistiti**. È salvato come **checkpoint9**, con pesi, sorgenti originali, cinque report e ricevute di chiusura verificati. È BC; molla di presa e guida al deposito restano attive durante il task. [Report conservato](milestones/checkpoint9-assisted-full-bc-randomized.json).

Per vedere tre episodi con camera frontale dal desktop della workstation:

```bash
bash peg_grasp_v2.sh checkpoint9-play --episodes 3
```

Per un video da SSH, un episodio:

```bash
bash peg_grasp_v2.sh checkpoint9-video
```

### Spostamenti più rapidi, interazioni lente — V49/V50

Con il controllo precedente, anche trasportare il peg già preso era limitato a3 mm/s. V49 confronta gli stessi pesi V48 con un nuovo profilo opzionale: spostamenti liberi fino a50/75/100 mm/s; trasporto con singola presa stabile fino a9/12 mm/s. Rallenta vicino al peg, alla board o all'altro braccio, e quando la presa è debole o scivola. Presa, handover e inserimento mantengono il limite di contatto3 mm/s; pinze, tempi di stabilità, vincoli e criteri di successo restano invariati. Queste velocità sono limiti del riferimento: il simulatore misura il risultato reale.

**V49 è concluso e scartato:** baseline3/3; ciascuno dei tre profili rapidi0/3, tutti timeout dopo la presa PSM1 senza lift stabile. Nessun profilo selezionato. I report negativi e il codice della prova sono conservati. Il rallentamento senza contatto e le rotazioni introdotti dal profilo `clearance` cambiavano anche l'avvicinamento appreso: queste modifiche non sono confermate dal simulatore.

**V50 è concluso e verificato:** il profilo `travel` a2× conserva31/32 successi sugli stessi reset di V48, con15/16 sul seed2468 e16/16 sul seed54321, più3/3 fissi. Il tempo medio simulato passa da51,97 a47,64 s: **−8,3%**. Mantiene i limiti rotazionali1 rad/s libero/0,2 rad/s in contatto e il minimo originale25 mm/s nell'approccio senza contatto. Velocità massime selezionate: libero50 mm/s e trasporto stabile6 mm/s; contatto3 mm/s. Livelli3× e4× scartati perché perdono casi riusciti. Pinze, vincoli e criteri restano identici. Non c'è stato un nuovo training: stessi pesi BC V48. Tempo simulato e durata reale sulla workstation restano misure diverse.

Ogni candidato deve completare3/3 episodi fissi, almeno15/16 per seed2468/54321 con ±0,5 mm / ±2°, conservare ogni caso riuscito di V48 e ridurre il tempo medio simulato di almeno2%. La velocità scelta è quella con il miglior tempo medio tra le prove accettate. Il comando di replay segnala le prove ancora in corso o scartate senza traceback e non esegue un profilo fallito. **78 controlli CUDA passati; dieci report fisici e ricevute di chiusura verificati.**

### checkpoint10: full task with faster transit and assisted grasp

Il profilo V50 selezionato è conservato con pesi, sorgenti congelate, configurazione2× e report verificati,52 file protetti tramite SHA256. Checkpoint9 conserva V48 con la velocità originale. [Report checkpoint10](milestones/checkpoint10-assisted-full-bc-transit.json).

Per vedere tre episodi con la velocità verificata, dal desktop della workstation:

```bash
bash peg_grasp_v2.sh checkpoint10-play --episodes 3
```

Per registrare un episodio da SSH:

```bash
bash peg_grasp_v2.sh checkpoint10-video
```

```bash
watch -n 5 cat logs/grasp_v2/autonomy_transit_speed_v50/status.json
```

Il comando del confronto V50 seleziona ora lo stesso profilo verificato:

```bash
bash peg_grasp_v2.sh autonomy-transit-play --episodes 3
```

Per un video del profilo verificato:

```bash
bash peg_grasp_v2.sh autonomy-transit-play --episodes 1 --video
```

### SAC v2: apprendere i movimenti senza sequenza programmata

Nuovo esperimento separato: la rete decide movimento XYZ, rotazione e ganascia di **entrambi** i PSM. Non riceve fasi o waypoint; conosce lo stato fisico e la destinazione finale. Restano IK, limiti di movimento e contatto. **Il vincolo sul peg è disattivato**, anche durante il training.

Si parte dalle dimostrazioni del checkpoint3, poi SAC aggiorna actor e critic usando i risultati fisici. I dati con vincolo servono soltanto all'imitazione; il critic iniziale usa il pickup fisico senza vincolo. Il basso errore di imitazione non certifica un episodio riuscito. Il primo tentativo con comandi di velocità (`sac_free_lift_v1`) ha dato 0/16 pickup. Anche il secondo tentativo con comandi di posa (`sac_free_lift_v2`) è terminato: **0/16 pickup, 16 timeout e nessun contatto rilevato con il peg**. Entrambi restano conservati come risultati negativi; il gate per passare all'handover non è superato. [Report del secondo tentativo](logs/grasp_v2/sac_free_lift_v2/evaluation.json).

Il curriculum è **presa/lift → handover → task completo**. Ogni passaggio richiede almeno 16 episodi e ≥90% di successi fisici con lo stesso checkpoint. Questo primo esperimento riguarda L5 → R2 fisso, senza domain randomization; non è ancora un nuovo checkpoint full riuscito.

Parametri iniziali: CUDA con 16 ambienti, rete 256+256, batch 1024, learning rate 0,0001, gamma 0,9995, entropia SAC 0,00001, 12000 aggiornamenti BC e 1000 aggiornamenti iniziali del critic. Replay su GPU; un aggiornamento SAC per passo vettoriale. La loss dell'actor unisce SAC e BC con peso 80, per evitare che SAC cancelli subito il comportamento imitato. Le azioni indicano una posa relativa allo strumento e un'apertura assoluta della pinza: piccoli errori non si accumulano integrando comandi di velocità. La reward premia una sola volta presa, lift stabile e handover; il successo finale richiede foro sul post e deposito libero stabile per 1 s.

```bash
conda activate PegTransfer

# Primo esperimento: 100.000 transizioni, 40 s massimi per episodio.
# Il nome della cartella deve essere nuovo; i risultati esistenti non vengono sovrascritti.
bash peg_grasp_v2.sh sac-train --skill lift --headless \
  --num_envs 16 --steps 100000 --episode_steps 4000 --episodes 16 --bc_steps 12000 \
  --output logs/grasp_v2/sac_free_lift_v2

# Ultime righe del training terminato.
tail -n 40 logs/grasp_v2/sac_free_lift_v2_startup.log
# tail -f resta in attesa di nuove righe anche dopo la fine: uscire con Ctrl+C.

# Inference diagnostica del candidato fallito: final.zip è già disponibile.
bash peg_grasp_v2.sh sac-play \
  --checkpoint logs/grasp_v2/sac_free_lift_v2/final.zip \
  --skill lift --num_envs 1 --episodes 1 --realtime

# Prova dell'intera sequenza: misura ciò che riesce realmente senza vincolo.
bash peg_grasp_v2.sh sac-evaluate \
  --checkpoint logs/grasp_v2/sac_free_lift_v2/final.zip \
  --skill full --num_envs 16 --episodes 16 --headless

# Solo dopo il superamento del gate lift:
bash peg_grasp_v2.sh sac-train --skill handover --headless \
  --checkpoint logs/grasp_v2/sac_free_lift_v2/final.zip \
  --steps 300000 --episodes 16 --output logs/grasp_v2/sac_free_handover_v1

# Solo dopo il superamento del gate handover:
bash peg_grasp_v2.sh sac-train --skill full --headless \
  --checkpoint logs/grasp_v2/sac_free_handover_v1/final.zip \
  --steps 500000 --episodes 16 --output logs/grasp_v2/sac_free_full_v1
```

`sac-play --video` registra la visuale frontale e funziona da SSH; usare `--num_envs 1 --episodes 1`. Ogni modello salva `pretrained.zip`, `latest.zip`, `final.zip`, report e sorgenti; il replay usa i sorgenti del modello. Se la verifica fallisce, si conserva il risultato e si corregge prima di avanzare nel curriculum. Checkpoint4 rimane disponibile con `full-play`.

- [Report breve e timeline](PEG_TRANSFER_TIMELINE.md).
- [Guida tecnica e comandi](PEG_TRANSFER.md).
- [Valutazione del checkpoint completo](logs/sac_sequence/eval_full_unguided_2026-10-02_15-11-38.json).
- [Checkpoint](logs/sac_sequence/2026-10-02_15-11-19_sequence_bc/final.zip).

I risultati SAC sono conservati in `logs/sac/` e `logs/sac_sequence/`: report, configurazioni, dimostrazioni, checkpoint e video. I grandi replay buffer `.pkl`, cache, asset scaricati e la dipendenza locale Isaac Lab restano fuori da Git. I risultati PPO precedenti restano nella workstation in `logs/rsl_rl/`.

## checkpoint1: task success but grasping not optimal

Versione di riferimento: **100/100 trasferimenti L5 → R2**, rete addestrata per imitazione, presa ancora assistita. La pinza e il movimento sono comandati dalla rete; il codice mantiene il peg agganciato dopo la presa. Miglioreremo il grasp nelle prossime versioni.

Modello e codice originale sono conservati nel commit `7a53c10` e nel tag `checkpoint1`. Il comando dedicato usa una copia separata del task e degli asset locali, quindi le modifiche future al progetto e i nuovi training non sostituiscono questa versione. Richiede l'ambiente `PegTransfer` originale (Isaac Sim 5.1, Isaac Lab 0.48.0, SB3 2.9.0). Gli asset scaricati e le dipendenze Isaac vanno conservati sulla workstation; il launcher controlla modello, codice, asset locali e versioni prima di partire. Non garantisce la stessa esecuzione con librerie o asset robot diversi.

Dal repository, con `conda activate PegTransfer`, aprire la GUI **sul desktop della workstation**:

```bash
bash peg_checkpoint1.sh play
```

Registrare un video **anche da SSH**:

```bash
bash peg_checkpoint1.sh video
```

Video e nuovi report sono in `logs/checkpoint1/`; i video nella sottocartella `sequence_videos/`. Ogni esecuzione ha un nome diverso.

Controllare il salvataggio senza avviare Isaac Sim:

```bash
bash peg_checkpoint1.sh check
```

La copia separata è in `.checkpoint_runs/checkpoint1/`: **conservarla**, soprattutto gli asset in `data/`. Se si clona il repository su un'altra macchina, ripristinare prima ambiente e asset originali; il comando ricrea il codice dal commit salvato. I dettagli del modello sono in [milestones/checkpoint1.json](milestones/checkpoint1.json).

## v2: grasp con contatti fisici

La v2 sperimenta prese sui vertici e sulla parete del foro, usando collider ricavati dalla mesh, attrito e contatti elastici. Le prove singole di presa non agganciano artificialmente il peg alla pinza. **Parete PSM1: 1/1 prime prove riuscite**, con lift di circa 35 mm, tenuta di 2 s e rilascio. Salvati [risultato e codice della prova](logs/grasp_v2/wall_success1_2026-10-05.json). Sul vertice l'approccio riesce, ma anche la nuova centratura termina per spostamento del peg durante la chiusura: 0/1. La deformazione della gomma resta da modellare e calibrare.

Sul desktop della workstation, nell'ambiente `PegTransfer`:

```bash
bash peg_grasp_v2.sh tests
bash peg_grasp_v2.sh probe --mode vertex --episodes 1 --realtime
bash peg_grasp_v2.sh probe --mode wall --episodes 1 --realtime
```

[Geometria, criteri di presa e parametri v2](PEG_GRASP_V2.md). Nuovi risultati in `logs/grasp_v2/`. Checkpoint1 continua a usare il proprio codice conservato.

Le prese v2 usano ora ingressi inclinati compatibili con il polso. Prima di avviare Isaac, il comando verifica l'arrivo delle dita e un percorso di 72 punti entro i limiti originali dei giunti. Questo controllo cinematico è superato per le prese predefinite su entrambe le pinze; la nuova presa sul vertice e le prese PSM2 restano da verificare nella simulazione.

La raccolta wall PSM1 ha completato **6/6 prese fisiche**. Il primo modello `wall_bc1` si arresta prima del peg, nella fase `above`, a circa 6,7 mm dal waypoint. È conservato per confronto.

`wall_bc2` arriva al peg, ma resta in chiusura con pressione instabile. `wall_bc3` aggiunge feedback sulla forza: la rete regola la risposta, ma non può smettere di chiudere mentre manca pressione. Camera frontale inclinata, centrata su entrambi i PSM e sulla board.

`wall_bc3` è già stato addestrato sulla **RTX 6000** e salvato in `logs/grasp_v2/wall_bc3/policy.npz`. Anche l'inference neurale usa CUDA. Il comando per riprodurre il training dalle sei dimostrazioni salvate, usando una nuova cartella di output, è:

```bash
bash peg_grasp_v2.sh train --device cuda:0 --demonstrations logs/grasp_v2/wall_demos_bc1.npz --initialize_from logs/grasp_v2/wall_bc2/policy.npz --output logs/grasp_v2/wall_bc3_repeat
```

Inference visiva:

```bash
bash peg_grasp_v2.sh probe --mode wall --policy logs/grasp_v2/wall_bc3/policy.npz --device cuda:0 --episodes 1 --realtime
```

È un controllo ibrido: feedback di posizione/pressione, scelta della presa, orientamento e fasi restano programmati. Geometria, coppia e attrito sono conservati. **Policy verificata in Isaac: 3/3 episodi completi di presa, lift, tenuta, abbassamento e rilascio, senza agganci assistiti.** Il riuso dei dati richiede lo stesso codice fisico; il launcher verifica questa compatibilità. Parametri BC: 4000 aggiornamenti, batch 1024, rete 128+128, learning rate 0,0001. Dati e campionamento restano sulla GPU durante il training. I modelli precedenti sono conservati.

Per regolare l'inquadratura: `--camera_eye X Y Z --camera_target X Y Z`. Default: camera `(0.025, +0.32, 0.25)`, target `(0.025, 0, 0.035)` in metri: sul lato opposto dei PSM, inclinata verso la board. Il comando `probe --policy` usa i sorgenti originali salvati con il modello; le modifiche successive al task completo non alterano questa presa.

Il controllo della presa richiede pressione stabile su entrambe le dita prima del lift, verifica l’attrito realmente usato da PhysX e ferma il movimento se il peg scivola. Le sei dimostrazioni della parete usano 0,35 N per dito, attrito 0,9 e coppia massima 0,015 N·m. Questi valori sono sperimentali e non calibrati su gomma reale.

Basato sul workflow i4h per robotic surgery e sul lavoro locale dVRK. Le licenze originali sono conservate.

## checkpoint2: wall grasp fisico PSM1 riuscito

`wall_bc3`: **3/3 episodi completi**, lift circa 34,7–34,8 mm, tenuta almeno 2 s, slittamento massimo durante la tenuta 0,025 mm. Forza circa 0,35/0,31 N sulle due dita. Nessun aggancio artificiale. Il controllo resta ibrido: la rete regola la risposta, il codice sceglie presa e fasi. Questo checkpoint riguarda la presa PSM1, non ancora il trasferimento completo.

[Salvataggio e risultati](milestones/checkpoint2-wall-bc3.json). Modello e sorgenti originali: `logs/grasp_v2/wall_bc3/`. Conservare anche ambiente e asset Isaac originali.

Rivedere l'inference sul desktop della workstation:

```bash
bash peg_grasp_v2.sh probe --mode wall --policy logs/grasp_v2/wall_bc3/policy.npz --device cuda:0 --episodes 1 --realtime
```

Registrare un nuovo video da SSH, usando la visuale frontale:

```bash
bash peg_grasp_v2.sh video --device cuda:0
```

[Video già registrato: un episodio, visuale frontale](logs/grasp_v2/videos/wall_bc3_front_verified_2026-10-05.mp4), 1280×720, 25 fps, 29,84 s. Rendering RTX e codifica NVIDIA NVENC. [Report della presa nel video](logs/grasp_v2/wall_bc3_front_verified_2026-10-05.json).

Il task fisico completo è un esperimento separato (`bash peg_grasp_v2.sh full`), con comando esplicito di entrambe le pinze: PSM1 mantiene la pressione mentre PSM2 arriva, e apre solo dopo la conferma dei due contatti PSM2. L'obiettivo è il deposito su R2, senza agganci assistiti. I risultati delle prove sono documentati nella timeline.

**Prime prove del full task: 0/6 trasferimenti.** PSM1 completa presa, lift e movimento verso la zona di transfer nelle quattro prove con presa originale. PSM2 arriva, ma durante la chiusura fa scivolare la presa donatrice. Una presa PSM1 più profonda, anche bilanciata, supera il limite di forza durante il lift. Non è ancora disponibile una nuova policy full fisica: prima serve un handover stabile. [Report delle sei prove e verifica del video](logs/grasp_v2/front_video_full_task_audit_2026-10-05.json).

## checkpoint3: full task con vincolo temporaneo sul peg

**3/3 trasferimenti L5 → R2 riusciti sulla RTX 6000**, più un episodio riuscito nel video frontale. PSM1 approccia, prende e solleva il peg; PSM2 lo riceve, lo trasporta e lo deposita sul nuovo post. Errore finale del foro: **0,30–0,43 mm**.

La semplificazione è un giunto fisso PhysX fra peg e pinza durante transfer, handover e inserimento. Viene tolto prima del rilascio su R2: il peg deve restare libero e stabile sulla board per 1 s, con entrambe le pinze staccate. Il lift iniziale PSM1 resta fisico e senza sostegno. PSM2 deve avere due contatti con pressione stabile prima che PSM1 apra.

È il riferimento riuscito **prima del training completo**: rete `wall_bc3` per la presa PSM1, controller programmato per la sequenza restante. La presa PSM2 senza vincolo scivola ancora. Scelta autonoma fra prese e randomizzazione delle posizioni restano da sviluppare.

[Report dei tre episodi](logs/grasp_v2/full_assisted_validation3_2026-10-05.json), [verifica delle tracce](logs/grasp_v2/full_assisted_validation3_audit_2026-10-05.json), [salvataggio della versione](milestones/checkpoint3-full-assisted.json), [video frontale completo](logs/grasp_v2/videos/full_assisted_front_2026-10-05.mp4).

Rivederlo nella finestra Isaac sul desktop della workstation:

```bash
bash peg_grasp_v2.sh full-replay --device cuda:0 --episodes 1 --realtime
```

Registrare un nuovo video anche da SSH:

```bash
bash peg_grasp_v2.sh full-replay --device cuda:0 --video
```

Controllare il salvataggio:

```bash
bash peg_grasp_v2.sh full-replay --check
```

Il replay usa la copia conservata in `.checkpoint_runs/checkpoint3-full-assisted/`: codice della prova, scena, modello donatore e asset locali. **Conservare questa cartella e l'ambiente Isaac originale.** Modificare i sorgenti correnti non cambia il replay. Nuovi video e report ricevono nomi diversi in `logs/grasp_v2/`. Questo riferimento e i checkpoint precedenti restano distinti.

## Training della rete sul task completo v2

**Checkpoint4 `full_bc2`: 3/3 trasferimenti riusciti in Isaac**, errore finale del foro **0,40–0,42 mm**. Le tracce confermano presa PSM1 e lift iniziale senza sostegno, due contatti PSM2 stabili prima dell'handover, rimozione del vincolo prima del rilascio e 1 s di deposito libero. Forza massima misurata: **0,65 N**, sotto il limite di 1 N. Questo risultato riguarda la scena fissa L5 → R2.

[Report](logs/grasp_v2/full_bc2_validation3_2026-10-05.json), [audit](logs/grasp_v2/full_bc2_validation3_audit_2026-10-05.json), [salvataggio checkpoint4](milestones/checkpoint4-full-bc2-assisted.json).

Usiamo **Behavior Cloning**: la rete impara dagli episodi completi riusciti. Conserviamo la rete PSM1 `wall_bc3`, perché riapprenderne la presa aveva provocato uno scivolamento nel primo tentativo. Una seconda rete apprende i guadagni del movimento XYZ e delle ganasce per transfer, PSM2 e deposito. Entrambe girano sulla RTX 6000.

È un **controllo ibrido**: ordine delle fasi, obiettivi, orientamento/IK e controlli di contatto restano programmati. Il vincolo temporaneo sul peg resta attivo durante il trasferimento e viene tolto prima del rilascio. Scelta della presa, tenuta PSM2 senza vincolo e posizioni casuali sono passaggi successivi.

Da un terminale nell'ambiente `PegTransfer`, esportare gli esempi già verificati e allenare un nuovo modello:

```bash
# Usare nomi nuovi: i comandi proteggono i file già salvati.
bash peg_grasp_v2.sh full-export --output logs/grasp_v2/full_demos_next.npz
bash peg_grasp_v2.sh full-train \
  --demonstrations logs/grasp_v2/full_demos_next.npz \
  --output logs/grasp_v2/full_bc_next \
  --device cuda:0 --updates 6000 --batch_size 1024 --learning_rate 0.0001
```

Sono **17.930 campioni da tre episodi**, con tutte le 20 fasi. Due episodi sono usati per il training; il terzo è riservato alla verifica degli errori. La nuova rete ha due strati da 256 neuroni e campiona le fasi in modo bilanciato. La loss non basta: verificare il modello in Isaac.

```bash
bash peg_grasp_v2.sh full-play \
  --policy logs/grasp_v2/full_bc_next/policy.npz \
  --device cuda:0 --headless --episodes 3
```

Vedere il modello `full_bc2` già allenato nella finestra Isaac sul desktop della workstation:

```bash
bash peg_grasp_v2.sh full-play \
  --policy logs/grasp_v2/full_bc2/policy.npz \
  --device cuda:0 --episodes 1 --realtime
```

Da SSH, registrare invece un video con la camera frontale:

```bash
bash peg_grasp_v2.sh full-play \
  --policy logs/grasp_v2/full_bc2/policy.npz \
  --device cuda:0 --video
```

`full-play` verifica pesi e codice, usa i sorgenti conservati nel modello e la scena congelata del checkpoint3. Conservare la cartella del modello, `.checkpoint_runs/checkpoint3-full-assisted/`, il manifest del checkpoint3 e l'ambiente Isaac originale. I report nuovi vengono salvati in `logs/grasp_v2/`.

Una copia separata del modello riuscito è conservata in `.checkpoint_runs/checkpoint4-full-bc2-assisted/model/`. Per rivedere quella versione anche dopo altri training:

```bash
bash peg_grasp_v2.sh full-play \
  --policy .checkpoint_runs/checkpoint4-full-bc2-assisted/model/policy.npz \
  --device cuda:0 --episodes 1 --realtime
```


### Checkpoint6: sequenza completa con contatti nativi — insegnante

**3/3 sequenze complete senza aggancio al peg**, L5 → R2: PSM1 prende e solleva, PSM2 prende e sostiene da solo per 2 s, poi trasporta e rilascia sulla board. PSM1 resta fermo durante la presa di PSM2; PSM2 entra verticalmente 4 mm sotto il bordo. Il peg si assesta liberamente sul post dopo il rilascio.

Questo risultato usa il controllore delle dimostrazioni: **non è ancora l'inference della rete**. Modello del pickup checkpoint5 e full assistito checkpoint4 restano conservati. [Report nativo](logs/grasp_v2/autonomy_full_wall_fixed_donor_v13/evaluation.json), [manifest conservato](milestones/checkpoint6-native-full-teacher.json).

Per rivedere il controllore dai sorgenti conservati:

```bash
conda activate PegTransfer
python tools/peg_grasp_v2/autonomy_teacher_replay.py --output logs/grasp_v2/native_full_replay_$(date +%Y%m%d_%H%M%S) --realtime
# Da SSH, sostituire --realtime con --headless --video
```

La raccolta ampliata e il primo training BC full sono prove separate. Seguire la verifica della rete:

```bash
cat logs/grasp_v2/autonomy_resume_status.json
```

Il replay singolo dell’insegnante ha evidenziato un placement fuori tolleranza: checkpoint6 documenta i tre episodi originali riusciti, senza garantire tutte le configurazioni. La candidata neurale full e la correzione del placement sono descritte in [PEG_AUTONOMY.md](PEG_AUTONOMY.md).

## Verso checkpoint11: più posizioni e rotazioni

V51 è avviato dalla rete di **checkpoint10**, che rimane conservata. Prima proviamo rotazioni ±5°/10°/20°/30° sullo stesso cilindro; poi offset ±0,75/1/1,1 mm per asse. Infine aggiungiamo le coppie di cilindri: picking a destra e deposito a sinistra nella camera frontale (nomi L e R rispettivamente nel codice). Le nuove condizioni sono ancora da verificare.

Ogni livello richiede almeno15/16 task completi su ciascuno dei due seed, per ogni coppia di cilindri. Al primo livello insufficiente il workflow si ferma: usiamo i casi falliti per BC/DAgger mirato e verifichiamo di nuovo anche le condizioni precedenti. Questa prima esecuzione valuta la rete congelata; non sta ancora allenando. Velocità2× e aiuti alla presa/deposito restano costanti.

```bash
watch -n 5 cat logs/grasp_v2/autonomy_domain_v51/status.json
# Il riferimento già verificato resta disponibile:
bash peg_grasp_v2.sh checkpoint10-play --episodes 3
```

[Strategia e dettagli](PEG_AUTONOMY.md). Per una nuova esecuzione separata: `bash peg_grasp_v2.sh autonomy-domain-curriculum --output logs/grasp_v2/domain_nuovo`. Non avviare una seconda simulazione mentre V51 è in corso.

V51 è ora concluso: **30/32 sul livello iniziale**, con un precedente successo perso sul secondo seed. Le rotazioni maggiori e i nuovi cilindri non sono stati provati. V52 sta ricontrollando il caso con checkpoint10 originale, prima di decidere il training correttivo. Stato: `watch -n 5 cat logs/grasp_v2/autonomy_baseline_audit_v52/status.json`.

V52 è concluso: **16/16 con checkpoint10 originale** sul seed54321. Ora V53 prova soltanto **rotazione±5°**, mantenendo codice archiviato, offset±0,5 mm, velocità e vincoli. Non è nuovo training; la causa della differenza con V51 resta aperta. Avanzamento: `watch -n 5 cat logs/grasp_v2/autonomy_archived_yaw_v53/status.json`.

## Checkpoint11: rotazioni fino a±5°

**31/32 task completi assistiti**, con offset±0,5 mm attorno allo stesso cilindro L5 e deposito su R2. Pesi BC identici a checkpoint10; non è nuovo training. Un episodio fallisce per forza oltre1 N durante il passaggio a PSM2. Pesi, codice e report sono conservati in40 file verificati.

```bash
bash peg_grasp_v2.sh checkpoint11-play --episodes 3
bash peg_grasp_v2.sh checkpoint11-video
```

[Checkpoint11 conservato](milestones/checkpoint11-assisted-full-bc-yaw5.json). Checkpoint10 resta disponibile.

Video frontale di checkpoint11: [checkpoint11.mp4](logs/grasp_v2/videos/checkpoint11.mp4), un episodio completo riuscito con gli aiuti alla presa e al deposito attivi. Durata 47,52 secondi, 1280×720 a 25 fps, codifica NVIDIA NVENC. [Metadati e SHA256](logs/grasp_v2/videos/checkpoint11.json) e [report dell'episodio](logs/grasp_v2/videos/checkpoint11.evaluation.json). Ogni nuovo checkpoint sarà accompagnato da un video con il suo nome.

Dal terminale del Mac, fuori dalla sessione SSH:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint11.mp4 ~/Downloads/
open ~/Downloads/checkpoint11.mp4
```

V54 si è concluso alla verifica iniziale con 30/32: un successo precedente perso sul secondo seed ha fermato il curriculum. Rotazioni e offset maggiori non sono stati provati; il checkpoint11 conservato resta invariato. [Report V54](logs/grasp_v2/autonomy_isolated_domain_v54/completion_summary.json).

V55 si è interrotto dopo16/32 episodi:12 task riusciti salvati, errore nel passaggio all'insegnante prima del lift stabile. La raccolta non è dichiarata completa. V56 ha affinato la pinza PSM2, ma conclude **0/3** nel pilot e viene scartato. Checkpoint12 deriva invece dalla successiva strategia su tre cilindri, descritta sotto. [Strategia](PEG_AUTONOMY.md).

```bash
watch -n 5 cat logs/grasp_v2/autonomy_handover_refine_v56/status.json
```

## Checkpoint12: tre picking e tre placement, con presa assistita

La rete BC trasferisce in ordine **L5→R2, L6→R1, L4→R3**. Conserva i controlli di movimento e pinze di checkpoint11, affina la scelta del lift e aggiunge vincoli temporanei alla presa; non è SAC. Nessun insegnante in inference. Risultati e aiuti dichiarati nel [report checkpoint12](milestones/checkpoint12-three-posts-assisted.json).

Verificati **3/3** nel pilot, **12/12** con offset ±0,1 mm e rotazione ±0,5°, e **3/3 consecutivi nel video frontale**. La verifica riguarda queste tre coppie di cilindri. Molla di presa, mantenimento verticale, limitazione del carico sulle pinze e guida di centraggio restano attivi. Pesi, sorgenti e video sono conservati con SHA256; checkpoint10 e checkpoint11 restano invariati.

```bash
# Sulla workstation, nel terminale del desktop:
conda activate PegTransfer
bash peg_grasp_v2.sh checkpoint12-play
# Dal Mac, fuori da SSH, scarica tutti e tre gli episodi:
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint12_three_episodes.mp4 ~/Downloads/
open ~/Downloads/checkpoint12_three_episodes.mp4
```

Il primo episodio completo è conservato anche in `logs/grasp_v2/videos/checkpoint12.mp4`.

## Checkpoint13: spostamenti più rapidi, interazioni lente

Usa gli stessi pesi BC di checkpoint12. Abbiamo accelerato i movimenti liberi e il trasporto con presa stabile; il controllo rallenta quando il peg o l'altro PSM sono vicini. Presa, scambio e inserimento finale mantengono le velocità precedenti. L'apertura scelta dalla rete viene accelerata soltanto per pinze vuote lontane dal peg. Nessun nuovo training o insegnante durante l'inference; gli aiuti temporanei alla presa e al deposito rimangono attivi.

| Limite della traiettoria | Checkpoint12 | Checkpoint13 |
| --- | --- | --- |
| Spostamento libero | 50 mm/s | 100 mm/s |
| Trasporto con presa stabile e spazio libero | 6 mm/s | 24 mm/s |
| Movimento durante il contatto | 3 mm/s | 3 mm/s |

Sono limiti del riferimento, non velocità garantite di ogni giunto. I limiti fisici e i guadagni dei giunti restano invariati. Le prove a velocità superiori hanno causato blocchi o perdita della presa e sono state scartate.

Verificati **3/3** nel pilot, **12/12** nella conferma sugli stessi reset di checkpoint12 (±0,1 mm e ±0,5°) e **3/3** nel video frontale. Media della conferma: **46,30 s contro 53,05 s**, riduzione **12,7%** del tempo simulato. Nel video: **40,42 s / 46,76 s / 56,53 s**. La verifica riguarda queste tre coppie di cilindri e questi reset. [Report e archivio con SHA256](milestones/checkpoint13-three-posts-fast-assisted.json). Checkpoint12 e il suo video restano conservati.

```bash
# Sulla workstation, nel terminale del desktop, dalla cartella del progetto:
conda activate PegTransfer
bash peg_grasp_v2.sh checkpoint13-play

# Dal Mac, fuori da SSH, scarica il video con i tre episodi:
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint13_three_episodes.mp4 ~/Downloads/
open ~/Downloads/checkpoint13_three_episodes.mp4
```

Il primo episodio completo è anche in `logs/grasp_v2/videos/checkpoint13.mp4`. Per registrare un nuovo replay dal modello archiviato, senza sovrascrivere i video conservati: `bash peg_grasp_v2.sh checkpoint13-video`.

Versione leggera dei tre episodi: `logs/grasp_v2/videos/checkpoint13_three_episodes_under5MB.mp4`, **4,67 MB**, HEVC, stessa durata,1280×720 e25fps. Qualità visiva molto simile, ma compressione non lossless; originale conservato. Confrontati tutti i3592 fotogrammi (SSIM0,9958) e controllati dettagli di peg e pinze. Il fileJSON omonimo collega copia, originale, pesi e report tramiteSHA256.

```bash
# Dal Mac, fuori da SSH:
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint13_three_episodes_under5MB.mp4 ~/Downloads/
open ~/Downloads/checkpoint13_three_episodes_under5MB.mp4
```

Per l'upload in Notion prova la copia **MP4/H.264 a8bit**: `logs/grasp_v2/videos/checkpoint13_three_episodes_notion_under5MB.mp4`, **4,90 MB**. Mantiene1280×720,25fps e tutti i3592 fotogrammi; usa un codec diverso dalla copia HEVC precedente e l'indiceMP4 all'inizio del file. Decodifica completa verificata; l'upload effettivo in Notion resta da provare. Compressione non lossless, con possibili artefatti nei movimenti. Originali e metadati SHA256 conservati.

```bash
# Dal Mac, fuori da SSH:
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint13_three_episodes_notion_under5MB.mp4 ~/Downloads/
open ~/Downloads/checkpoint13_three_episodes_notion_under5MB.mp4
```


### Esito BC+SAC V4

Training concluso (12.000 transizioni): baseline12/12, candidato11/12 con un timeout. Nessuna promozione: checkpoint13 resta il riferimento conservato. Video frontale del candidato: `logs/grasp_v2/videos/bc_sac_residual_v4.mp4`, episodio completo riuscito di41,24s; report e metadati SHA256 nei file omonimi `.evaluation.json` e `.json`.

```bash
# Dal Mac, fuori dalla sessione SSH:
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/bc_sac_residual_v4.mp4 ~/Downloads/
open ~/Downloads/bc_sac_residual_v4.mp4
```


### Diagnosi e rilancio BC+SAC V5

Workflow in corso: `logs/grasp_v2/bc_sac_recovery_retry_v5/status.json`. Prima controlla il recupero anticipato della presa su12 reset, poi registra il video della variante. Se supera il gate, riparte il training in `logs/grasp_v2/bc_sac_residual_v5/`, con confronti fisici, video e seed indipendente. Checkpoint13 resta conservato. I filmati saranno disponibili dopo le rispettive registrazioni, con report e metadati SHA256 omonimi.

```bash
# Dal Mac, fuori da SSH; dopo che lo stato conferma la registrazione:
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/bc_sac_recovery_retry_v5.mp4 ~/Downloads/
# Video del nuovo candidato, se il training supera i gate iniziali:
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/bc_sac_residual_v5.mp4 ~/Downloads/
```


### Esito BC+SAC V5

Workflow concluso: precedente timeout corretto, conferma12/12; seed indipendente11/12 con un timeout prima del lift stabile. Non promosso; checkpoint13 resta il riferimento. Video frontale candidato1/1 completo,42s: `logs/grasp_v2/videos/bc_sac_residual_v5.mp4`, report e SHA256 nei file omonimi.

```bash
# Dal Mac, fuori da SSH:
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/bc_sac_residual_v5.mp4 ~/Downloads/
open ~/Downloads/bc_sac_residual_v5.mp4
```


### Confronto vanilla e safety-tuned

Le policy vanilla e le varianti safety-tuned rimangono sempre separate e conservate, con pesi, configurazioni, report e video distinti. Il confronto usa gli stessi scenari e criteri di safety. Gli aiuti fisici già presenti sono dichiarati anche nella baseline vanilla; eventuali nuovi vincoli sono riportati come parte della variante. La promozione di una variante non sostituisce né cancella la baseline. Protocollo: [studio di safety](docs/SAFETY_LITERATURE_AND_PLAN.md).


### Nuova linea: dimostrazioni dVRK reali

Dal16 ottobre2026 checkpoint13 resta il riferimento congelato. Nuova linea separata: registrazione ROS1 con endoscopio monoculare → dataset immagini/azioni calibrato → IL visiva vanilla → reward verificata e fine tuning con safety → confronti appaiati. Nessun sensore di forza dedicato è attualmente disponibile: stime da motori e misure reali di contatto restano distinte. [Piano operativo, segnali e milestone](docs/DVRK_REAL_TO_ISAAC_PLAN.md).


### Board corrente: cilindri da 12 mm

Dal16 ottobre2026 tutti i12 cilindri della scena corrente sono alti12mm, dalla superficie superiore della board alla punta: baseZ=10mm, centroZ=16mm, puntaZ=22mm. Raggio2mm e posizioniXY invariati; quote dei controlli geometrici aggiornate. Geometria USD verificata in Isaac/CUDA: [audit](logs/scene_audits/posts_12mm_20261016_102947_526048.json). Gli archivi dei checkpoint conservano la geometria originale: checkpoint13 resta riproducibile nella sua scena storica.


## Checkpoint14 mixed-tool experiment (2026-10-21)

**22 ottobre: recupero del deposito con IK vincolata e aiuti espliciti.**
Le prove precedenti non hanno risolto il deposito. È in corso una nuova
raccolta CUDA con apertura/ritiro del donatore, sollevamento preliminare,
pose raggiungibili e controllo della quota lungo i percorsi. Seguiranno fitting
BC e valutazioni prima della randomizzazione. Nessun nuovo checkpoint validato.
[Piano del recupero](docs/CHECKPOINT14_RECOVERY_IK.md),
[piano del curriculum](docs/CHECKPOINT14_CURRICULUM_V7.md).
Stato: `bash peg_grasp_v2.sh checkpoint14-status` dalla directory del progetto.
Job: `logs/grasp_v2/checkpoint14_curriculum_v7_guarded_ik_20261022_144654`.
I risultati precedenti restano conservati nei rispettivi report.

**Anteprima approvata il22 ottobre:** ripristinati i cilindri storici da **25mm**
(erano12mm, aumento13mm), con Cadiere400049 a sinistra e needle driver420006 a destra.
Scena: `data/checkpoint14/assets_v7_cadiere_posts25mm/manifest.json`.
Geometria storica esatta: centroZ23mm, baseZ10,5mm, puntaZ35,5mm.
Il video riuscito descritto sotto usa ancora i pioli da12mm: nessuna inferenza o
nuovo training effettuati sulla board da25mm in attesa della verifica visiva.

**Correzione del tool sinistro:** le scene v1–v5 riusavano un vecchio gripper
NVIDIA erroneamente chiamato Cadiere. La scena corretta è
`data/checkpoint14/assets_v6_cadiere400049/manifest.json`: **Cadiere400049 a sinistra,
needle driver420006 a destra**, board con pioli12mm invariata.
[Anteprima dei tool corretti](logs/grasp_v2/checkpoint14_cadiere_correction_20261021_212015/preview/tools_close.png).
I risultati precedenti non costituiscono una valutazione del Cadiere.

**Nuovo episodio sulla scena corretta: 1/1 riuscito, 64,29 s**, L5→R2, seed59003,
con gli stessi pesi BCv15 e gli aiuti alla presa/deposito espliciti.
[Video BC con Cadiere corretto](logs/grasp_v2/videos/checkpoint14_bc_v15_cadiere400049_20261021.mp4).
Video completo e leggibile verificato su GPU; ultimo fotogramma con deposito
completato. Report fisico e SHA256 di scena, video, pesi e sorgenti sono omonimi.
Un episodio non sostituisce la valutazione estesa: nessuna promozione checkpoint14.

Dal Mac, fuori da SSH:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_bc_v15_cadiere400049_20261021.mp4 ~/Downloads/
```

**Aggiornamento della ripresa:** il candidato v15 ha concluso il pilota 2/3,
con timeout L4→R3 nella chiusura del ricevitore. La pipeline è ferma a quel
controllo; SAC non è stato avviato e checkpoint14 non è promosso. Un episodio
frontale L5→R2 dello stesso BC è stato registrato: **1/1 riuscito, 58,19 s**,
con presa e deposito assistiti. [Video dei progressi](logs/grasp_v2/videos/checkpoint14_bc_v15_20261021_progress.mp4).
Ricostruzione in [reconstruction.json](logs/grasp_v2/checkpoint14_resume_20261021/reconstruction.json).
I paragrafi successivi includono aggiornamenti storici.


Front camera: existing Cadiere-like gripper on image left (`robot_2`),
420006 Large Needle Driver CAD on image right (`robot_1`). Checkpoint13 remains
unchanged. Scene details, tests, limitations and SSH commands are in
[docs/CHECKPOINT14_MIXED_TOOLS.md](docs/CHECKPOINT14_MIXED_TOOLS.md).

From this repository with Conda `PegTransfer`, read the current job without
starting another simulator:

```bash
python tools/peg_grasp_v2/checkpoint14_status.py
```

No checkpoint14 milestone has been promoted. The current pipeline first
validates simulated demonstrations, then trains BC and residual SAC behind
explicit gates. Candidate videos are created only after the relevant training
stage; their existence or success must be checked in the reports.

Future candidate videos for the current run, when present:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/checkpoint14_pipeline_verified_recoveries_20261021_154725_238325/bc_video/inference_front.mp4 ./checkpoint14_bc_candidate.mp4
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/checkpoint14_pipeline_verified_recoveries_20261021_154725_238325/sac_video/inference_front.mp4 ./checkpoint14_sac_candidate.mp4
```


Aggiornamento checkpoint14 del 21 ottobre ore 15:06: raccolta v5 12/12, primo BC 0/12 (11 timeout, 1 failure), SAC fermato al gate. Nuova pipeline `logs/grasp_v2/checkpoint14_pipeline_recovery_20261021_150637_429869` (PID controller iniziale 2370858): stessi dati e pose BC da zero, decoder strutturati TRAIN-only e boundary close/lift, pinze/router 12k; pilot3 prima di video e12eval. Pesi13 intatti. Nessuna equivalenza o promozione14 ancora dimostrata. Stato passivo: `python tools/peg_grasp_v2/checkpoint14_status.py`. Dettagli in docs/CHECKPOINT14_MIXED_TOOLS.md.


Aggiornamento checkpoint14 ore 16:00: nuova scena v5, baseline teacher12/12 e recuperi10/12 (2timeoutL6 conservati). Nuovo BC completamente riaddestrato: pilota3/3, L5R2 50.99s, L6R1 47.69s, L4R3 59.86s, picco0.576N, media52.85s contro storico13 46.30s. Non dimostrata equivalenza estesa; nessuna promozione14. Pipeline corrente `logs/grasp_v2/checkpoint14_pipeline_verified_recoveries_20261021_154725_238325` PID iniziale2683996: video, BC12gate, poiSAC12k e12+12eval. Speedpilot separato t16 `logs/grasp_v2/checkpoint14_speed_t16_pilot_20261021_160015_656421` PID2782212. Stato: `python tools/peg_grasp_v2/checkpoint14_status.py`; rapporto completo `docs/CHECKPOINT14_MIXED_TOOLS.md`. Non duplicare training né modificare code dei run.


### Checkpoint14 — ripresa del debug BC
Il candidato con margine ha concluso 5/12 sulla conferma 12 ambienti, seed59002,
jitter0,1mm/yaw0,5°: 6 timeout e 1 arresto forza. SAC non avviato; nessuna
promozione checkpoint14. Il test libero ganasce 12 ambienti è passato.
Esperimenti separati correnti: logs/grasp_v2/checkpoint14_invariant_pickup_v1
(selettore istantaneo senza angoli ganasce) e
logs/grasp_v2/checkpoint14_memory_pickup_v3 (GRU di contatto, 2000 update).
Sono avviate le rispettive valutazioni fisiche complete su12 casi. Verificare
processi e report prima di rilanciare. Fonti, dati e pesi archiviati separati;
nessuna modifica a checkpoint13 o al robot reale. Dettagli aggiornati in
docs/CHECKPOINT14_MIXED_TOOLS.md. Accuratezza holdout della GRU non equivale
al successo del task. Proseguire debug BC, poi SAC e confronto finale.


### Video dei progressi BC v15

[Video frontale completo](logs/grasp_v2/videos/checkpoint14_bc_v15_20261021_progress.mp4):
L5→R2, seed59003, **1/1 riuscito**, 58,19 s simulati (58,16 s di video),
1280×720, 25 fps, H.264. Inferenza BC senza teacher, con aiuti alla presa e al deposito.
Report fisico, manifest e SHA256 di video/pesi sono salvati accanto con lo stesso nome.
Decodifica completa verificata su GPU e controlli visivi, incluso il deposito finale.
Questo episodio documenta i progressi: il pilota resta 2/3, checkpoint14 non è promosso.

Dal Mac, fuori da SSH, per scaricarlo nei Download:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_bc_v15_20261021_progress.mp4 ~/Downloads/
```

Screenshot board25mm: [checkpoint14_scene_cadiere_posts25mm_20261021.png](logs/grasp_v2/videos/checkpoint14_scene_cadiere_posts25mm_20261021.png).

### checkpoint14_intermediate_68pct_20261026_101903

Modello BC intermedio assistito:11/16 successi nella valutazione,5 timeout;
nessun esperto all’inference. La pipeline si è fermata alla soglia di avanzamento
del task fisso(16/16); il modello resta conservato come riferimento intermedio.
[Video frontale di un episodio completo](logs/grasp_v2/videos/checkpoint14_intermediate_68pct_20261026_101903.mp4):
1/1 riuscito,68,73s simulati,4,60MB,1280×720,H.264. Molla alla presa,
guida al deposito e decoder temporaneo dichiarati; non è una policy nativa.
Pesi, sorgenti, scena e configurazione archiviati in `logs/grasp_v2/checkpoints/checkpoint14_intermediate_68pct_20261026_101903`.
Report fisico, valutazione16 episodi e metadati SHA256 accanto al video.
Decodifica integrale e verifica visiva di inizio/scambio/finale completate.

Dal Mac, per scaricarlo nei Download:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_intermediate_68pct_20261026_101903.mp4 ~/Downloads/
```

### checkpoint14_fixed_assisted_higher1mm_supported_release_20261026

Classificazione: validated. Curriculum v7: fixed_assisted; report e SHA256 accanto al [video](logs/grasp_v2/videos/checkpoint14_fixed_assisted_higher1mm_supported_release_20261026.mp4). Video 1/1; aiuto presa 1.0, guida deposito True. Decodifica completa e fotogrammi iniziale, centrale e finale verificati; episodio completo riuscito. Valutazione sul task fisso: 32/32 su due batch da 16, con aiuti temporanei dichiarati.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_fixed_assisted_higher1mm_supported_release_20261026.mp4 ~/Downloads/
```

### checkpoint14_local_0p25mm_1deg_higher1mm_supported_release_20261026

Classificazione: validated. Curriculum v7: local_0.25mm_1deg; report e SHA256 accanto al [video](logs/grasp_v2/videos/checkpoint14_local_0p25mm_1deg_higher1mm_supported_release_20261026.mp4). Video 1/1; aiuto presa 1.0, guida deposito True. Decodifica completa e fotogrammi iniziale, centrale e finale verificati; episodio completo riuscito. Report fisici delle valutazioni conservati nel checkpoint.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_local_0p25mm_1deg_higher1mm_supported_release_20261026.mp4 ~/Downloads/
```

### checkpoint14_local_0p5mm_2deg_higher1mm_contact_bc_20261026

Classificazione: validated. Curriculum v7: local_0.5mm_2deg; report e SHA256 accanto al [video](logs/grasp_v2/videos/checkpoint14_local_0p5mm_2deg_higher1mm_contact_bc_20261026.mp4). Video 1/1; aiuto presa 1.0, guida deposito True. Decodifica completa e fotogrammi iniziale, centrale e finale verificati; episodio completo riuscito e coerente con il report fisico.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_local_0p5mm_2deg_higher1mm_contact_bc_20261026.mp4 ~/Downloads/
```

### checkpoint14_local_0p75mm_3p5deg_higher1mm_contact_bc_20261026

Classificazione: validated. Curriculum v7: local_0.75mm_3.5deg; report e SHA256 accanto al [video](logs/grasp_v2/videos/checkpoint14_local_0p75mm_3p5deg_higher1mm_contact_bc_20261026.mp4). Video 1/1; aiuto presa 1.0, guida deposito True. Decodifica completa e fotogrammi iniziale, centrale e finale verificati; episodio completo riuscito e coerente con il report fisico.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_local_0p75mm_3p5deg_higher1mm_contact_bc_20261026.mp4 ~/Downloads/
```

### checkpoint14_local_1mm_5deg_higher1mm_contact_bc_20261026

Classificazione: validated. Curriculum v7: local_1mm_5deg; report e SHA256 accanto al [video](logs/grasp_v2/videos/checkpoint14_local_1mm_5deg_higher1mm_contact_bc_20261026.mp4). Video 1/1; aiuto presa 1.0, guida deposito True. Decodifica completa e fotogrammi iniziale, centrale e finale verificati; episodio completo riuscito e coerente con il report fisico.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_local_1mm_5deg_higher1mm_contact_bc_20261026.mp4 ~/Downloads/
```

### checkpoint14_two_pairs_higher1mm_contact_bc_20261026

Classificazione: validated. Curriculum v7: two_pairs; report e SHA256 accanto al [video](logs/grasp_v2/videos/checkpoint14_two_pairs_higher1mm_contact_bc_20261026.mp4). Video 1/1; aiuto presa 1.0, guida deposito True. Decodifica completa e fotogrammi iniziale, centrale e finale verificati; episodio completo riuscito e coerente con il report fisico.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_two_pairs_higher1mm_contact_bc_20261026.mp4 ~/Downloads/
```

### checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027

Classificazione: validated. Curriculum v7: three_goal_specialists_jitter0p25_yaw1; report e SHA256 accanto al [video](logs/grasp_v2/videos/checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027.mp4). Video 1/1; aiuto presa 1.0, guida deposito True. Decodifica completa e fotogrammi iniziale, centrale e finale verificati; episodio completo riuscito e coerente con il report fisico.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027.mp4 ~/Downloads/
```

### checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027_three_episodes

[Video di tre episodi](logs/grasp_v2/videos/checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027_three_episodes.mp4),2/3 riusciti; report/SHA accanto al file. Verifica visiva ancora da completare.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027_three_episodes.mp4 ~/Downloads/
```

### checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027_three_episodes_2

[Video di tre episodi](logs/grasp_v2/videos/checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027_three_episodes_2.mp4),3/3 riusciti; report/SHA accanto al file. Verifica visiva ancora da completare.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027_three_episodes_2.mp4 ~/Downloads/
```

### Video verificato: checkpoint14, tre trasferimenti riusciti

Tre episodi completi riusciti: L5 → R2, L6 → R1, L4 → R3; durata 3 min 33 s. Policy BC con vincoli temporanei attivi, validata separatamente su 69/72 episodi a ±0,25 mm e ±1°. Video e report collegati ai pesi tramite SHA256; decodifica completa e nove fotogrammi verificati. Il primo tentativo 2/3 resta conservato; questo file con suffisso `_2` contiene 3/3 successi.

Video: `logs/grasp_v2/videos/checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027_three_episodes_2.mp4`.

Dal terminale del Mac:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_three_goal_specialists_jitter0p25_yaw1_goal_specialists_secure_release_20261027_three_episodes_2.mp4 ~/Downloads/checkpoint14_three_episodes.mp4
```

### Pipeline checkpoint14: BC congelato e SAC residuo

[Strategia, parametri e criteri del confronto](docs/CHECKPOINT14_BC_SAC.md). Il riferimento BC69/72 resta conservato. Prima si verificano le correzioni dei timeout a±2°, poi SAC può apprendere piccole correzioni traslazionali mantenendo gli stessi vincoli. Confronto su episodi preallocati identici e metriche di forza, regolarità, tempo e uso degli aiuti. Job: `logs/grasp_v2/checkpoint14_bc_sac_20261028_080521`.

```bash
bash /home/francesco/Documents/GIGI/i4h-workflows/peg_grasp_v2.sh checkpoint14-status
```

### checkpoint14_three_goal_yaw2_arrival_recovery_temporary_waypoint_guard_20261028

Classificazione: validated. Curriculum v7: three_goal_yaw2_arrival_recovery; report e SHA256 accanto al [video](logs/grasp_v2/videos/checkpoint14_three_goal_yaw2_arrival_recovery_temporary_waypoint_guard_20261028.mp4). Video 1/1; aiuto presa 1.0, guida deposito True. Decodifica completa e fotogrammi iniziale, centrale e finale verificati; episodio completo riuscito e coerente con il report fisico.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/checkpoint14_three_goal_yaw2_arrival_recovery_temporary_waypoint_guard_20261028.mp4 ~/Downloads/
```
# Video di inference BC pilota dVRK

Il video frontale di un episodio sperimentale è in `logs/dvrk_bc_inference_pilot_20261030_01/videos/checkpoint_bc_pilot.mp4`. Pesi, sorgenti, configurazione, report e SHA-256 associati sono nella stessa cartella del pilot. L'episodio dura 10 s, termina per tempo e non ha una misura di successo: non sostituisce la valutazione su più episodi. La policy usa osservazioni simulate; mapping ganasce e obiettivi non sono ancora validati e il comportamento di PSM2 è anomalo.

Per scaricare il video sul computer client via SSH:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_bc_inference_pilot_20261030_01/videos/checkpoint_bc_pilot.mp4 ~/Downloads/
```

L'[audit fisico della scena dVRK](docs/DVRK_FISICA_AUDIT_20261030.md) segnala una penetrazione del peg. Contatti rigidi e un passo ridotto migliorano i test statici, ma un replay con i robot in movimento mostra ancora una grave penetrazione e divergenza di PSM2. La scena richiede ulteriori correzioni prima di valutare una policy.

Le [prove di isolamento PSM2 del 2 novembre](docs/DVRK_PSM2_ISOLAMENTO_20261102.md) collegano la divergenza all'interazione con la board nella posa sperimentale. Una variante che solleva PSM2 di 20 mm migliora la stabilità di alcuni replay, ma non è calibrata e non ha ancora dimostrato una presa o un trasferimento.

### Inference BC con immagini originali dVRK

Il [video frontale](logs/dvrk_bc_original_video_20261102_01/videos_2/checkpoint_bc_original_20261102_01.mp4) mostra un episodio diagnostico con la policy allenata sul dataset pilota derivato dalle immagini originali. L'episodio termina per superamento del limite articolare di PSM2 a 2,12 s; successo del task non misurato. Il video è stato decodificato per intero (53 fotogrammi a 25 fps); report, traccia, pesi, dataset, sorgenti e SHA256 sono nella cartella `logs/dvrk_bc_original_video_20261102_01/`. Un singolo episodio non è una valutazione multi-episodio.

Per scaricare il video tramite SSH dal computer client:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_bc_original_video_20261102_01/videos_2/checkpoint_bc_original_20261102_01.mp4 ~/Downloads/
```

### Video di inferenza BC sulle registrazioni fisse 5 → 8

Il [video frontale](logs/dvrk_fisso_video_20261104_01/videos/checkpoint_fisso_20261104_01.mp4) mostra la policy riaddestrata sul primo dataset fisso. L'episodio termina al superamento del limite di PSM2 a 2,44 s; il peg resta presso la posizione iniziale e il successo non è misurato. Decodificati tutti i 61 frame; report, correzione a una dicitura obsoleta del report, traccia, checkpoint, dataset, sorgenti e SHA256 sono nella [cartella della prova](logs/dvrk_fisso_video_20261104_01/). Una prova singola non è una valutazione su più episodi e la scena e le azioni non sono calibrate.

Per scaricare il video tramite SSH:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_fisso_video_20261104_01/videos/checkpoint_fisso_20261104_01.mp4 ~/Downloads/
```

Con la stessa policy, una [seconda prova diagnostica](logs/dvrk_fisso_video_20261104_02/videos/checkpoint_fisso_20261104_01_raise20mm.mp4) solleva la base PSM2 di 20 mm. Raggiunge il limite di tempo di 10 s senza arresto sui limiti, ma il peg rimane presso la posizione iniziale e il successo non è misurato. Il rialzo è sperimentale, non una calibrazione. Tutti i 250 frame sono stati decodificati; [report, traccia, sorgenti e SHA256](logs/dvrk_fisso_video_20261104_02/) accompagnano la prova.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_fisso_video_20261104_02/videos/checkpoint_fisso_20261104_01_raise20mm.mp4 ~/Downloads/
```

La [prova della policy a variazioni](logs/dvrk_fisso_residual_video_20261104_01/videos/checkpoint_fisso_residual_20261104_01.mp4) usa la stessa variante con PSM2 rialzato. Dura 10 s, ma gli strumenti si allontanano dalla board e il peg resta fermo; il report registra 78 valori articolari e 50 valori ganascia limitati dal controller. Tutti i 250 frame sono stati decodificati; [pesi, report, sorgenti e SHA256](logs/dvrk_fisso_residual_video_20261104_01/) sono archiviati. L'errore offline più basso non dimostra un miglioramento del task.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_fisso_residual_video_20261104_01/videos/checkpoint_fisso_residual_20261104_01.mp4 ~/Downloads/
```

I [controlli su GAIL, differenza visiva reale–Isaac e baseline a orizzonte più lungo](docs/DVRK_GAIL_E_ALTERNATIVE_20261104.md) documentano gli esperimenti offline e i loro limiti.

La [prova della policy con orizzonte di circa un secondo](logs/dvrk_fisso_horizon_video_20261104_01/videos/checkpoint_fisso_horizon_20261104_01.mp4) usa le immagini e gli stati Isaac, aggiorna il comando ogni secondo e impiega la variante sperimentale con PSM2 rialzato. L'episodio termina dopo 10 s: i bracci si allontanano dalla board e il peg rimane presso la posizione iniziale; il successo non è misurato. Tutti i 250 frame sono stati decodificati; [pesi, sorgenti, report e SHA256](logs/dvrk_fisso_horizon_video_20261104_01/) sono archiviati.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_fisso_horizon_video_20261104_01/videos/checkpoint_fisso_horizon_20261104_01.mp4 ~/Downloads/
```

Con gli stessi pesi sono disponibili due confronti aggiuntivi: [ganasce continue](logs/dvrk_horizon_jaw_continuous_20261104_01/videos/checkpoint_fisso_horizon_20261104_01_continuous_jaw.mp4) e [ganasce continue con posa iniziale registrata](logs/dvrk_horizon_real_init_20261104_01/videos/checkpoint_fisso_horizon_20261104_01_real_init.mp4). Entrambi durano 10 s e non trasferiscono il peg; l'adattatore delle ganasce e la scena sono sperimentali e non calibrati. Tutti i 250 frame di ciascun video sono stati decodificati e report, sorgenti, pesi e SHA256 sono nelle rispettive cartelle.

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_horizon_real_init_20261104_01/videos/checkpoint_fisso_horizon_20261104_01_real_init.mp4 ~/Downloads/
```

La [prova con immagini di training aumentate](logs/dvrk_fisso_augmented_20261104_01/videos/checkpoint_fisso_augmented_20261104_01.mp4)
usa la stessa coppia candidata 5→8 (L5→R2). Il simulatore ha arrestato
l'episodio a 4,15 s per un limite articolare del PSM2; il peg è rimasto sul
piolo iniziale. Il [report fisico](logs/dvrk_fisso_augmented_20261104_01/videos/report.json)
e il [manifest con SHA256, pesi, configurazione e sorgenti](logs/dvrk_fisso_augmented_20261104_01/manifest_completo.json)
documentano la prova; un episodio non è una valutazione statistica. Video e
report sono anche nel NAS del dVRK sotto
`/mnt/mitic-nas/GIGI/dVRK_Isaac/video_inference_20261104/`.

Per scaricare il video dal Dell via SSH:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_fisso_augmented_20261104_01/videos/checkpoint_fisso_augmented_20261104_01.mp4 ~/Downloads/
```

La [scena sperimentale con board ricostruita dallo schema e camera candidata](docs/DVRK_BOARD_E_CAMERA_CANDIDATE_20261104.md)
è stata provata con due checkpoint esistenti, senza nuovo training. Entrambi
gli episodi durano 10 s senza arresto sui limiti ma non trasferiscono il peg;
la scena non è metricamente calibrata. Video e report sono anche in
`/mnt/mitic-nas/GIGI/dVRK_Isaac/video_inference_20261104/` sul dVRK.
Per scaricare dal Dell i video corrispondenti ai pesi archiviati:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_schema_scene_inference_20261104_01/videos/checkpoint_fisso_augmented_20261104_01_schema.mp4 ~/Downloads/
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_schema_baseline_inference_20261104_01/videos/checkpoint_fisso_horizon_20261104_01_schema.mp4 ~/Downloads/
```

Con le distanze misurate 1–4=40 mm e 4–5=28 mm è disponibile una
[nuova prova 5→8](logs/dvrk_measured_board_inference_20261104_01/videos/checkpoint_fisso_augmented_20261104_01_misurata.mp4):
il peg resta sulla sorgente e PSM2 supera un limite a 9,30 s. Video, report e
manifest sono anche sul NAS. Per scaricare il video dal Dell:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_measured_board_inference_20261104_01/videos/checkpoint_fisso_augmented_20261104_01_misurata.mp4 ~/Downloads/
```

Il 5 novembre sono stati acquisiti i [riferimenti delle basi PSM](docs/DVRK_RIFERIMENTI_PSM_20261105.md).
La [prova statica Isaac](logs/dvrk_board_reference_live_20261105_01/isaac_pose_smoke/verifica_pose_riferimento.mp4)
usa due pose tenute fuori dalla stima; non è inferenza di una policy né una
dimostrazione di presa. Per scaricarla dal Dell:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_board_reference_live_20261105_01/isaac_pose_smoke/verifica_pose_riferimento.mp4 ~/Downloads/
```

Il [replay di sei secondi](logs/dvrk_board_reference_live_20261105_01/isaac_replay_candidate_02/replay_segmento_fisso.mp4)
riusa riferimenti registrati, non una policy. La geometria campionata del peg
scende fino a 10,16 mm sotto la board: il test fisico fallisce. Video e report
sono anche in `/mnt/mitic-nas/GIGI/dVRK_Isaac/video_calibrazione_20261105/`.
Download dal Dell:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_board_reference_live_20261105_01/isaac_replay_candidate_02/replay_segmento_fisso.mp4 ~/Downloads/
```

La [baseline BC con limiti articolari corretti](logs/dvrk_bc_wrist_board_20261105_01/videos/checkpoint_bc_wrist_board_20261105_01.mp4)
è stata registrata sulla precedente scena con pioli da 12 mm. Nei 10 secondi
il peg resta vicino alla partenza; il successo non è misurato. I pesi, le
configurazioni, i sorgenti e le impronte sono nel
[manifest](logs/dvrk_bc_wrist_board_20261105_01/manifest_completo.json).
Per scaricare il video dal Dell:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_bc_wrist_board_20261105_01/videos/checkpoint_bc_wrist_board_20261105_01.mp4 ~/Downloads/
```

La prova della stessa policy sulla board da 22 mm, con la quota delle basi
corretta e il materiale arancione, è archiviata in
`logs/dvrk_bc_22mm_video_20261105_03/`. Per scaricare il video dal Mac:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/dvrk_bc_22mm_video_20261105_03/videos/checkpoint_bc_wrist_board_20261105_01_board22_arancione.mp4 ~/Downloads/
```

La scena separata `data/dvrk_scene_variant_20261105_board22mm_01/` usa pioli
da 22 mm sopra una board spessa 5 mm, colori blu/bianco/arancione e una camera
visivamente più bassa. Il [confronto con la vista reale](logs/dvrk_scene_22mm_preview_20261105_05/confronto_reale_isaac.png)
è sperimentale: camera, contatti e base dei bracci non sono calibrati in modo
indipendente. Questa scena non è la scena del checkpoint precedente.

La variante `data/dvrk_scene_variant_20261105_board22mm_trim_01/` accorcia
solo l'estremità sinistra della board: i margini lungo X dai centri dei pioli
estremi sono entrambi 10 mm. Pioli, peg e PSM mantengono posizioni e dimensioni;
anche il collider segue la sagoma. [Confronto prima/dopo](logs/dvrk_scene_22mm_trim_preview_20261105_01/confronto_prima_dopo.png).

La variante successiva `data/dvrk_scene_variant_20261105_board22mm_extended_01/`
allunga la board ridotta di 20 mm per estremità, con margini lungo X di 30 mm
dai centri dei pioli estremi; pioli, PSM e camera non cambiano. Il collider usa
la stessa mesh e l'[anteprima](logs/dvrk_scene_22mm_extended_preview_20261105_01/c_candidata.png)
è stata verificata in Isaac; il controllo è statico e non valida la manipolazione.

Le copie dei video si trovano anche nella cartella NAS `GIGI/dVRK_Isaac/video_inference_20261104/`.

Il prototipo per usare i master dVRK come input dei PSM simulati e registrare
osservazioni e azioni è descritto in [Master dVRK e Isaac](docs/DVRK_MASTER_ISAAC.md).
È sperimentale: isolare e verificare la teleoperazione dei PSM fisici prima di
usare i master; il programma non può verificare tale isolamento.

# Video sperimentale TCC, 4 dicembre 2026

L'episodio completo L5 → R2 è riuscito con gli specialisti BC checkpoint14,
assistenze simulate e un residuo SAC addestrato con reward TCC e bonus fisici.
Il video frontale dura 64,92 s; è un singolo episodio e non misura da solo
generalizzazione o sicurezza. I pesi sperimentali non sono stati conservati.
Report e provenienza sono in `logs/grasp_v2/irl_video_tcc_20261204_03/` e
`docs/DIAGNOSI_REWARD_ESPLORAZIONE_20261203.md`.

Per scaricare il video dal Dell tramite SSH:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/irl_video_tcc_20261204_03/fresh_evaluation/runtime/inference_front.mp4 ~/Downloads/
```

# Policy indipendente TCC/XIRL (`independent_tcc_skill_rl_20261209_01`), 16 dicembre 2026

Nuova policy autonoma **senza richiamare la BC `checkpoint14` né un insegnante in inferenza** (`bc_policy_in_loop=false`, `teacher_at_inference=false`), addestrata con Discrete SAC + Self-Imitation Learning filtrato (configurazione bloccata `SIL2`), encoder TCC `object_12d` congelato e 7 skill motorie fittate da `K=3` dimostrazioni per destinazione (9 demo totali, 240.396 interazioni RL). Restano attive le assistenze simulate di presa/posizionamento e i tre guard della baseline; usa osservazioni privilegiate del simulatore Isaac e non costituisce una garanzia di safety.

- **Risultati multi-episodio verificati** (tutti con `max_abs_error=0.0` rispetto alla baseline BC): `10/12` su test vergine `98701` (`seed 98831`, 0 timeout, mediana 34,02 s vs 65,35 s BC), `5/12` cross-seed su `98702`, `8/12` **zero-shot su coppie non viste** `98751` (`L5->R1: 4/4, L6->R2: 2/4, L4->R2: 2/4`, 0 timeout) contro `0/12` della BC specialista; un secondo seed indipendente (`98833`) raggiunge `11/12` su `98702`, mentre i seed `98832` e `98841` restano a `0/12` (forte sensibilità all'esplorazione iniziale). Documentazione scientifica completa e tutte le ablasioni in [POLICY_INDIPENDENTE_TCC_20261209.md](docs/POLICY_INDIPENDENTE_TCC_20261209.md).
- **Checkpoint archiviato e manifest SHA256**: [manifest.json](logs/grasp_v2/checkpoints/independent_tcc_skill_rl_20261209_01/manifest.json) (`policy.pt` SHA256 `b7a36be62516e1205b8e12e8450bd98615eeb7cbf8d33683c8cc7cb5d4b81a86`).
- **Video frontale verificato** (eseguito esclusivamente dal checkpoint archiviato, seed vergine `98703`, coppia `L5->R2`, **successo completo** in 33,56 s / 3.356 step, 839 frame a 25 fps, 1280×720, errore foro 0,00091 mm, picco forza 0,357 N, 6 decisioni RL, decodifica integrale e 4 fotogrammi verificati):
  - Video: [independent_tcc_skill_rl_20261209_01.mp4](logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.mp4) (SHA256 `90f1038c8d8e50f984ac64604dfd694de5c4ada9828b769f8a439bc5b856e40f`)
  - Report fisico dell'episodio: [independent_tcc_skill_rl_20261209_01.evaluation.json](logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.evaluation.json)
  - Metadati SHA256 (collegamento video, pesi, configurazione, sorgenti e dataset): [independent_tcc_skill_rl_20261209_01_metadata.json](logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01_metadata.json)

Per scaricare il video dal Dell tramite SSH (dal terminale del Mac):

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/independent_tcc_skill_rl_20261209_01.mp4 ~/Downloads/
```

# Visual XIRL/TCC da registrazioni reali dVRK del chirurgo (`real_dvrk_visual_tcc_rl_20261217_01`), 17 dicembre 2026

Policy autonoma addestrata in Isaac Sim con **reward visiva TCC/XIRL estratta esclusivamente da 8 video reali del chirurgo sul dVRK** (`ResNet18 + delta_init + aug6 + PCA(16)`, ensemble a 5 seed, **zero frame Isaac** nel training TCC, `bc_policy_in_loop=false`, `teacher_at_inference=false`) e camera frontale RTX live su `VisualAsyncOptionEnv` (Discrete SAC + SIL, 240k interazioni, sorgenti `SIL2` originali intatti). Restano attive le 7 skill motorie, le osservazioni 21D, le assistenze simulate e i tre guard della baseline; non costituisce una garanzia di safety né una validazione sul robot fisico.

- **Risultati multi-episodio verificati (`98701`, seed `98831`, `max_abs_error=0.0`)**: `6/12` complessivi (`L5->R2: 4/4` [100%, mediana 32,93 s, foro 0,0006 mm, Fmax 0,416 N], `L6->R1: 2/4`, `L4->R3: 0/4`, 1 fallimento `1,028 N`, 5 timeout, `12/36` successi in training; run parallelo non archiviato `7/12` con 0 fallimenti). Un singolo video riuscito non sostituisce la valutazione su più episodi. Documentazione scientifica completa (incluse ablasioni `real_visual_tcc_pure` `0/12`, estrazione in sola lettura di 21 rosbag HD dal NAS e audit offline): [POLICY_REALE_VISUAL_XIRL_20261216.md](docs/POLICY_REALE_VISUAL_XIRL_20261216.md).
- **Checkpoint archiviato e manifest SHA256**: [manifest.json](logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_rl_20261217_01/manifest.json) (`policy.pt` SHA256 `135e5e4cb1afd16f678d7b3abf16d37cedc14975dcc84917376fc288d50e6f26`, bundle TCC reale `real_dvrk_visual_tcc_ensemble5.pt` SHA256 `49f1e936db63e83c19f2936f4fcc14c7876aef38d8080ae19bee7e8944636e4b`).
- **Video frontale verificato** (eseguito esclusivamente dal checkpoint archiviato, seed vergine `98703`, coppia `L5->R2`, **successo completo** in 31,92 s / 3.195 step, 798 frame a 25 fps, 1280×720, errore foro 0,00050 mm, picco forza 0,367 N, 6 decisioni RL, 7 query visive live, decodifica integrale e 5 fotogrammi ispezionati):
  - Video: [real_dvrk_visual_tcc_rl_20261217_01.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01.mp4) (SHA256 `b31945b82611f2cc81b0b2fd1ea90fbc1537e0d258b4ee2dfc7025f5a03bd6f9`)
  - Report fisico dell'episodio: [real_dvrk_visual_tcc_rl_20261217_01.evaluation.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01.evaluation.json)
  - Metadati SHA256: [real_dvrk_visual_tcc_rl_20261217_01_metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01_metadata.json)

Per scaricare il video dal Dell tramite SSH (dal terminale del Mac):

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/real_dvrk_visual_tcc_rl_20261217_01.mp4 ~/Downloads/
```

### Checkpoint diagnostico di fallimento NAS HD `224×224` (`real_dvrk_hd224_visual_tcc_rl_20261217_01`)

Conservato esclusivamente a scopo diagnostico per documentare il fenomeno di **empty-arm visual reward hacking** a risoluzione nativa `224×224` (`0/12` su `98701`, 3 fallimenti `1,147 N`, 9 timeout, `GRASP_0=0` nonostante Spearman offline `+0,888` Reale e `+0,622` Isaac).

- **Checkpoint archiviato**: [manifest.json](logs/grasp_v2/checkpoints/real_dvrk_hd224_visual_tcc_rl_20261217_01/manifest.json) (`policy.pt` SHA256 `52a70f73eedd4dc3fca02e7591cef30eaafda49c0a15229c984888aa168ff5bf`, bundle `bundle_hd224_fixed8_ens5.pt` SHA256 `5a8f034d6378df13b9039f2719a02a834e8448deb3a899341c174759b2032bca`).
- **Video frontale diagnostico verificato** (seed `98703`, `L5->R2`, **timeout 180,0 s**, 4.500 frame a 25 fps, 1280×720, `GRASP_0=0`, peg fermo su L5 mentre i due PSM si muovono a vuoto):
  - Video: [real_dvrk_hd224_visual_tcc_rl_20261217_01.mp4](logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01.mp4) (SHA256 `33ede444b5311dee777791283add4dea3de1408e3a60e0108f5d079f091e3c94`)
  - Report fisico: [real_dvrk_hd224_visual_tcc_rl_20261217_01.evaluation.json](logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01.evaluation.json)
  - Metadati SHA256: [real_dvrk_hd224_visual_tcc_rl_20261217_01_metadata.json](logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01_metadata.json)

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/real_dvrk_hd224_visual_tcc_rl_20261217_01.mp4 ~/Downloads/
```

## Policy definitiva Visual XIRL/TCC da video reali dVRK (`real_dvrk_visual_tcc_mono_rl_20261217_01`), 17 dicembre 2026

Evoluzione con progresso visivo monotonico (`--monotonic-phi`, $\tilde{\phi}_t = \max_{\tau \le t}\phi(I_\tau)$) ed esplorazione anti-collasso (`--target-entropy-ratio 0.28`, `--learning-starts 240`, `360k` interazioni), validata prima su dev `98507` (`9/12`, 0 fallimenti) e poi bloccata senza tuning sui test vergini. Reward TCC visiva estratta esclusivamente da 8 video reali del chirurgo sul dVRK (zero frame Isaac nel training TCC, `bc_policy_in_loop=false`, `teacher_at_inference=false`, sorgenti bloccati `SIL2` intatti). Restano attive le 7 skill, le osservazioni 21D, le assistenze simulate e i tre guard della baseline; non costituisce una garanzia di safety né una validazione sul robot fisico.

- **Risultati multi-episodio verificati (`max_abs_error=0.0` su tutti i 48 episodi)**:
  - **Test vergine `98701`**: **`11/12` (`91,7%`)** — `L5->R2: 4/4`, `L6->R1: 3/4`, **`L4->R3: 4/4`**, **`0/12` fallimenti fisici**, mediana `35,90 s` vs `65,35 s` BC (**−45%**), foro `0,00135 mm`, `Fmax = 0,457 N` (< `0,591 N` BC).
  - **Cross-seed vergine `98702`** (solo checkpoint archiviato, `0` RL): **`11/12` (`91,7%`)** — `L5->R2: 4/4`, `L6->R1: 3/4`, `L4->R3: 4/4`, **`0/12` fallimenti fisici**, mediana `35,82 s`, foro `0,00092 mm`, `Fmax = 0,564 N`.
  - **Zero-shot coppie mai viste `98751`** (`L5->R1`, `L6->R2`, `L4->R2`, solo checkpoint archiviato, `0` RL): **`9/12` (`75,0%`)** (`3/4, 3/4, 3/4`, 1 fallimento `1,005 N`) contro **`0/12`** della BC specialista e `8/12` (4 fallimenti) di `SIL2` 3D simulato.
  - **Totale test vergini (`98701+98702+98751`)**: **`31/36` (`86,1%`), `1/36` fallimento**. Documentazione completa: [POLICY_REALE_VISUAL_XIRL_20261216.md](docs/POLICY_REALE_VISUAL_XIRL_20261216.md).
- **Checkpoint archiviato e manifest SHA256**: [manifest.json](logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_mono_rl_20261217_01/manifest.json) (`policy.pt` SHA256 `4fe3e6102e9bc83cb0a57f4c34df07ce899057715ac42aee377693c33b1ba5ee`, bundle TCC `real_dvrk_visual_tcc_ensemble5.pt` SHA256 `49f1e936db63e83c19f2936f4fcc14c7876aef38d8080ae19bee7e8944636e4b`).
- **Video frontale verificato** (eseguito esclusivamente dal checkpoint archiviato, seed vergine `98703`, coppia `L5->R2`, **successo completo** in 36,48 s / 3.648 step, 912 frame a 25 fps, 1280×720, errore foro 0,049 mm, picco forza 0,367 N, 7 decisioni RL, 8 query visive live, decodifica integrale `ffmpeg` e 4 fotogrammi chiave ispezionati):
  - Video: [real_dvrk_visual_tcc_mono_rl_20261217_01.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01.mp4) (SHA256 `eb9045e61d6a0d5e3f09d77a8f4483553cca54e2895352fd8b95d4130b9946de`)
  - Report fisico dell'episodio: [real_dvrk_visual_tcc_mono_rl_20261217_01.evaluation.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01.evaluation.json)
  - Metadati SHA256: [real_dvrk_visual_tcc_mono_rl_20261217_01_metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01_metadata.json)

Per scaricare il video dal Dell tramite SSH (dal terminale del Mac):

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01.mp4 ~/Downloads/
```

## Stage-3 Fine-Tuning Expert-Style & Safety (`real_dvrk_visual_tcc_expert_safe_20261218_01`), 18 dicembre 2026

Strato modulare plug-and-play sopra la policy Stage-2 (`real_dvrk_visual_tcc_mono_rl_20261217_01` congelata): un modulatore continuo 3D inizializzato a zero (`speed_scale`, `smooth_alpha`, `force_scale`) addestrato con SAC Primal-Dual Lagrangiano (`120k` interazioni su dev `98507`, `bc_policy_in_loop=false`, `teacher_at_inference=false`) contro un profilo di stile chirurgico estratto dalla cinematica reale a 100 Hz del dVRK (`SPARC = -215,2`, `LDLJ = -21,7`, rapporto rallentamento interazione `0,73`) e vincoli espliciti di forza (`F_safe = 0,38 N`). Progettato per essere rilanciato con un solo comando appena saranno disponibili nuove rosbag di chirurghi esperti. Restano attive le assistenze simulate e i tre guard della baseline; non costituisce una validazione sul robot fisico.

- **Risultati multi-episodio verificati (tutti i 48 episodi su 4 split, `max_abs_error=0.0`)**:
  - **Dev `98507`**: **`12/12` (`100,0%`)**, **`0` fallimenti**, `0` timeout, mediana `35,75 s`, `Fmax = 0,412 N`, `SPARC = -218,3`, `cmdRms = 0,0537`.
  - **Test vergine `98701`** (confronto diretto a 100 Hz vs Stage-2 Base): **`9/12`**, **`0/12` fallimenti** (vs `1/12` Base `1,129 N`), impulso forza oltre `0,38 N` ridotto di **−83,2%** (`0,609 → 0,102 N·s`), picco forza peggiore **−23,9%** (`1,129 → 0,859 N`), ruvidezza comandi sui successi **−16,1%** (`0,0638 → 0,0535`), velocità vicino al peg **−8,4%** (`4,40 → 4,03 mm/s`), `SPARC = -208,4`.
  - **Cross-seed `98702`** (`0` RL): **`7/12`**, **`0` fallimenti**, `5` timeout (`Fmax succ = 0,412 N`, `SPARC = -204,7`).
  - **Zero-shot coppie non viste `98751`** (`0` RL): **`8/12`**, **`0` fallimenti**, `4` timeout (`Fmax succ = 0,421 N`, `SPARC = -215,1`) contro `0/12` BC.
  - **Totale 48 episodi**: **`0/48` fallimenti fisici (`0,0%`)** — chiaro compromesso di Pareto fra azzeramento dei fallimenti / riduzione forze (−83%) e maggior numero di timeout conservativi su geometrie mai viste (`24/36` vs `31/36` Stage-2).
- **Checkpoint archiviato e manifest SHA256**: [manifest.json](logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_expert_safe_20261218_01/manifest.json) (`policy.pt` SHA256 `63d1ebef7e752e2f640a891ce512e1dac510c57a22d7731ad718d605d919ae65`, profilo stile reale SHA256 `0908d8d7fb8618b769514c0f0e3c8f7b66b9950e0747c11cf73e16e0e6e7c4b8`).
- **Video frontale verificato di successo completo** (eseguito dal solo checkpoint archiviato, baseline `irl_video_baseline_20261204_01`, coppia `L5->R2`, **successo completo** in `35,38 s` / 884 frame a 25 fps, 1280×720, `Fmax = 0,374 N`, `force_excess = 0,000 N·s`, `SPARC = -201,8`, `cmdRms = 0,0556`, decodifica integrale e 4 frame ispezionati):
  - Video: [real_dvrk_visual_tcc_expert_safe_20261218_01.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_20261218_01.mp4) (SHA256 `f34383e82264a50aac17b11b4727678b0e6785acf94b8656fe8693596dddfefc`)
  - Report & Metadati SHA256: [evaluation.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_20261218_01.evaluation.json), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_20261218_01_metadata.json)
  - Video diagnostico timeout conservativo su seed `98703` (`0` fallimenti, `Fmax = 0,565 N`): [seed98703_timeout.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_20261218_01_seed98703_timeout.mp4) (SHA256 `b72ea06905251e42fb0c3f0b7c3b45967ad31dca156426409faea21c1245edce`), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_20261218_01_seed98703_timeout_metadata.json)
- **Video comparativo split-screen a 3 colonne con scie colorate di forza e live HUD (`phi_XIRL`, `Force(N)`, `dU(smooth)`)** (`1920×532`, 25 fps, 36,0 s / 900 frame, H.264 `yuv420p`): mette affiancati **1. Raw HD224 (empty-arm hack)**, **2. Stage-2 Real Visual XIRL/TCC** e **3. Stage-3 Expert-Safe FT** sugli stessi reset:
  - Video: [comparison_hd224_vs_xirl_vs_expertsafe_20261218_01.mp4](logs/grasp_v2/videos/comparison_hd224_vs_xirl_vs_expertsafe_20261218_01.mp4) (SHA256 `66c82d70f4d8888901adb8c1a7c2f2de2b98c368ed46075cbb13b36aef0721dc`)
  - Metadati SHA256: [comparison_hd224_vs_xirl_vs_expertsafe_20261218_01_metadata.json](logs/grasp_v2/videos/comparison_hd224_vs_xirl_vs_expertsafe_20261218_01_metadata.json)
- **Bozza Paper IEEE & Figure (300 DPI PNG + PDF vettoriali + PDF compilato 6 pagine)**: [paper/main.pdf](paper/main.pdf) (SHA256 `9e3301e09cc526245cc88cfd67d6ce1526f25aa11c675243384d1f5213d6a682`), [paper/main.tex](paper/main.tex), [paper/references.bib](paper/references.bib), [paper/results_summary.json](paper/results_summary.json), [paper/figures/](paper/figures/).
- **Video stress-test di robustness multi-posizione e randomizzato (6 episodi consecutivi, 2× XY `±0,50 mm`, 5× yaw `±5,0°`, seed `98951`)** eseguito esclusivamente dal checkpoint archiviato `real_dvrk_visual_tcc_mono_rl_20261217_01` (`bc_policy_in_loop=false`, `1280×806`, 25 fps, `338,04 s` / 8.451 frame, H.264 `yuv420p`): **4/6 successi completi, 5/6 handover, 6/6 prese e lift, 0/6 fallimenti fisici (`Fmax ≤ 0,416 N`)** — `L5->R2` (OK `34,5 s`), `L6->R1` (OK `34,6 s`), `L4->R3` (OK `44,9 s`, `yaw +3,67°`), `L5->R1` UNSEEN (OK `44,0 s`), `L4->R2` UNSEEN (timeout `90 s`, 0 fail), `L2->R4` OOD pioli mai visti (presa+lift+handover+deposito a `0,688 mm` su R4, timeout sul rilascio finale `90 s`, 0 fail):
  - Video verificato (banner v2 pulito): [real_dvrk_visual_tcc_mono_rl_20261217_01_robustness_multipos_rand_v2.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01_robustness_multipos_rand_v2.mp4) (SHA256 `a9f344be353fab8f504c32628e055fe5136395ed7d8778ea832c9aaddfcd0a1e`)
  - Report & Metadati SHA256: [evaluation.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01_robustness_multipos_rand_v2.evaluation.json), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_mono_rl_20261217_01_robustness_multipos_rand_v2_metadata.json)

- **Video comparativo split-screen a 3 colonne BC vs XIRL vs Expert-Safe con scie di forza e live HUD** (`1920×532`, 25 fps, `64,92 s` / 1.623 frame, H.264 `yuv420p`): mette affiancati **1. Baseline BC Specialist (`RLclassic.mp4`, `64,9 s`)**, **2. Stage-2 Real Visual XIRL/TCC (`35,2 s`, −45% più veloce)** e **3. Stage-3 Expert-Safe FT (`35,4 s`, `0/48` fallimenti, `dU` fluido)**:
  - Video: [comparison_bc_vs_xirl_vs_expertsafe_20261218_01.mp4](logs/grasp_v2/videos/comparison_bc_vs_xirl_vs_expertsafe_20261218_01.mp4) (SHA256 `076c51945001dcc57f8a4300f8377641c748a1033636f545f863feb767b292c3`)
  - Metadati SHA256: [comparison_bc_vs_xirl_vs_expertsafe_20261218_01_metadata.json](logs/grasp_v2/videos/comparison_bc_vs_xirl_vs_expertsafe_20261218_01_metadata.json)

## Checkpoint High-DR Multi-Configurazione su 20 posizioni raggiungibili (`real_dvrk_visual_tcc_highdr_multiconfig_rl_20261218_01`), 18 dicembre 2026

Fine-tuning RL warm-started da `real_dvrk_visual_tcc_mono_rl_20261217_01` (`240k` interazioni su 12 env paralleli, critic-only warmup `200` update, reward visiva XIRL/TCC reale congelata + `--monotonic-phi`, `bc_policy_in_loop=false`) su **20 configurazioni verificate raggiungibili tramite audit CUDA IK (`L1, L3, L4, L5, L6 × R1, R2, R3, R4`, `err = 0,000 mm`)** con domain randomization aumentata a **3× XY (`±0,75 mm`) e 5× yaw (`±5,0°`)**. Restano attive le assistenze simulate e i 3 guard della baseline; non costituisce validazione sul robot fisico.

- **Risultati multi-episodio verificati**:
  - **Coppie incrociate `98751`** (`max_abs_error=0.0`): **`10/12` (`83,3%`)** (`L6->R2: 4/4`, `L5->R1: 3/4`, `L4->R2: 3/4`, 1 fail, 1 TO) — migliora Stage-2 (`9/12`) contro `0/12` BC.
  - **Test vergine `98701`** (`max_abs_error=0.0`): **`8/12`** (`L5->R2: 4/4`, `L6->R1: 3/4`, `L4->R3: 1/4`, 1 fail, 3 TO).
  - **Stress-test multi-posizione ad alta randomizzazione (`±0,75 mm` XY, `±5,0°` yaw, seed `98952`, 6 episodi su tutta la board)**: **`6/6` (`100,0%`), `0` fallimenti, `0` timeout, `Fmax ≤ 0,396 N`, errore foro `≤ 0,0021 mm`** (`L5->R2`, `L6->R1`, `L4->R3`, diagonale completa `L1->R4` con `yaw +4,86°`, `L3->R2` e `L4->R2`).
- **Checkpoint archiviato e manifest SHA256**: [manifest.json](logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_highdr_multiconfig_rl_20261218_01/manifest.json) (`policy.pt` SHA256 `0e311534fe779487e96767ca6f8ec6c982917488f66f61f1cdf89ec9af82c31c`).
- **Video frontale certificato 6/6 episodi multi-posizione High-DR** (`1280×806`, 25 fps, `273,68 s` / 6.842 frame, H.264 `yuv420p`, banner v2 verificato visivamente):
  - Video: [real_dvrk_visual_tcc_highdr_multiconfig_rl_20261218_01_v2.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_highdr_multiconfig_rl_20261218_01_v2.mp4) (SHA256 `b8b882c54b1ff9d08db56c45befb33fdd7da6f4bfb12319bafa1512c2fa83132`)
  - Report & Metadati SHA256: [evaluation.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_highdr_multiconfig_rl_20261218_01_v2.evaluation.json), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_highdr_multiconfig_rl_20261218_01_v2_metadata.json)

## Stage-3 v2 Phase-Aware Expert-Safe (`real_dvrk_visual_tcc_expert_safe_v2_20261218_01`), 18 dicembre 2026

Evoluzione decisiva dello Stage-3: modulatore continuo 4D *phase-aware* (`free_speed ∈ [0,95..1,30]`, `near_speed ∈ [0,45..0,88]`, `smooth_alpha ∈ [0,15..0,45]` + rampa di transizione a 15 step + slew limiter + tetto attivo forza `0,22–0,33 N`, `bc_policy_in_loop=false`, `teacher_at_inference=false`) sopra la policy Stage-2 congelata (`120k` interazioni su `98507`). Elimina il compromesso di Pareto dello Stage-3 v1 e **migliora contemporaneamente tasso di successo, generalizzazione zero-shot, dolcezza delle forze e fluidità dei comandi**:

- **Risultati multi-episodio verificati (`max_abs_error = 0.0` su tutti i 36 episodi vergini + 12 episodi Max-DR)**:
  - **Test vergine `98701`**: **`11/12` (`91,7%`)** (`L5->R2: 4/4, L6->R1: 4/4, L4->R3: 3/4`, `0` TO, `1` fail), sui successi `Fmax = 0,270 N`, `cmdRms = 0,0120` (**−81% vs Stage-2**), **`SPARC = -216,2`** (identico al chirurgo reale dVRK `-215,2`).
  - **Cross-seed vergine `98702`** (`0` RL): **`11/12` (`91,7%`)** (`0` fail, `1` TO), sui successi `Fmax = 0,282 N`, `cmdRms = 0,0118`, `SPARC = -220,3`.
  - **Zero-shot coppie incrociate mai viste `98751`** (`0` RL): **`12/12` (`100,0%`!)**, **`0` fail**, **`0` TO**, `Fmax peggiore = 0,289 N`, `force_excess = 0,000 N·s`, `cmdRms = 0,0137` (contro `0/12` BC, `8/12` `SIL2` 3D, `9/12` Stage-2).
  - **Totale test vergini (`98701+98702+98751`)**: **`34/36` (`94,4%`), `1/36` fail** — record assoluto del progetto.
  - **Stress-test estremo al limite fisico del foro (`±1,00 mm` XY [4×] + `±5,0°` yaw [5×], seed `98991`, `n=12`)**: **Stage-3 v2 `12/12` (`100%`, `0` fail, `0` TO, `Fmax = 0,273 N`)** vs Stage-2 `11/12` (`1` fail, `1,006 N`) vs High-DR 20-cfg `8/12` (`0` fail, `4` TO, `0,870 N`).
- **Checkpoint & Manifest SHA256**: [manifest.json](logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_expert_safe_v2_20261218_01/manifest.json).
- **Video frontale certificato Stage-3 v2 (`L5->R2`, `36,92 s`, `Fmax = 0,267 N`, `cmdRms = 0,0124`, `SPARC = -207,4`)**:
  - Video: [real_dvrk_visual_tcc_expert_safe_v2_20261218_01.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01.mp4) (SHA256 `e01f5dc7ebe285c2060c984abe38c9fd34da3f41122eec87ea4435eedb5f9fb3`)
  - Report & Metadati SHA256: [evaluation.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01.evaluation.json), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_metadata.json)
- **Video comparativo 3-colonne v2 (inference live + scie colorate di forza su TUTTE E 3 le colonne + HUD chiaro senza sigle tecniche)** (`1920×624`, 25 fps, `63,76 s`, H.264 `yuv420p`): **1. Baseline BC live (`63,8 s`, `Peak 0,54 N` rosso, `RMS 0,043`)** vs **2. Stage-2 Real-Video XIRL (`35,2 s`, `Peak 0,37 N` giallo, `RMS 0,064`)** vs **3. Stage-3 v2 Expert-Safe (`36,9 s`, scia 100% VERDE `Peak 0,27 N`, curva `RMS 0,012` completamente piatta)**:
  - Video: [comparison_bc_vs_xirl_vs_expertsafe_v2_20261218_01.mp4](logs/grasp_v2/videos/comparison_bc_vs_xirl_vs_expertsafe_v2_20261218_01.mp4) (SHA256 `30200b476e35843d25d98a0422f6f52bcc9817dab1a56e9e861839b41b375f17`)
  - Metadati SHA256: [comparison_bc_vs_xirl_vs_expertsafe_v2_20261218_01_metadata.json](logs/grasp_v2/videos/comparison_bc_vs_xirl_vs_expertsafe_v2_20261218_01_metadata.json)

- **Video multi-posizione certificato `6/6` (100%) Stage-3 v2 a High-DR uniforme (`±0,35 mm` XY, `±2,0°` yaw, seed `98997`, zero BC, scie 3D 100% verdi + HUD chiaro)** — **`6/6` successi completi, `0` fallimenti, `0` timeout** su 6 coppie distinte (3 core `L5->R2`, `L6->R1`, `L4->R3` + 2 unseen cross-pairs `L5->R1`, `L6->R2` + 1 piolo OOD sorgente **`L3->R2`**), forza massima peggiore **`0,270 N`** (`0,000 N·s` excess), roughness media **`0,0119`**, `SPARC = -223,9`:
  - **Griglia 2×3 sincronizzata (`1920×922`, 25 fps, `54,0 s`, tutti e 6 verdi in parallelo)**: [real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_6of6_grid2x3.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_6of6_grid2x3.mp4) (SHA256 `47e614bd6b82d5768fe36aa3f769aa03141c49d5e8573414c205cb0f17115421`), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_6of6_grid2x3_metadata.json)
  - **Versione completa 1× real-time (`1280×940`, 25 fps, `254,6 s`, H.264 `yuv420p`)**: [real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_6of6.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_6of6.mp4) (SHA256 `f01e278510e6d699354ac699944cd30d813cfeabe6d884d774843748ddb723a6`), [evaluation.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_6of6.evaluation.json), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_6of6_metadata.json)
- **Video stress-test estremo Max-DR Stage-3 v2 (6 coppie TUTTE mai viste in training a `±1,00 mm` XY [4×] + `±5,0°` yaw [5×], seed `98995`, zero BC, conservato)** — **`4/6` successi completi (`3/4` unseen cross-pairs `L5->R1`, `L4->R2`, `L6->R3` + `1/2` OOD `L3->R2` zero-shot)**, forza massima su tutti i successi `0,264 N` (`0,000 N·s` excess), `1` fail su `L4->R1` (`0,556 N`) e `1` timeout gentile su `L5->R4` (`0,243 N`):
  - **Versione completa 1× real-time (`1280×940`, 25 fps, `368,48 s`)**: [real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_maxdr.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_maxdr.mp4) (SHA256 `8fe4edb625d9d92632f08abb33d1929fb1678ec1327e2dcc4cc195eec7597de8`), [evaluation.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_maxdr.evaluation.json), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_maxdr_metadata.json)
  - **Versione griglia 2×3 sincronizzata (`1920×922`, 25 fps, `92,48 s`)**: [real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_maxdr_grid2x3.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_maxdr_grid2x3.mp4) (SHA256 `2ff7e978a5553137a26fb31d54fd716faa70744e869d9061c7be95cb5444074d`), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_maxdr_grid2x3_metadata.json)

## Stage-3 v3 Bimanual-Coordinated Expert-Safe RL (`real_dvrk_visual_tcc_expert_bimanual_v3_20261219_01`), 19 dicembre 2026

Nuova estensione bimanuale costruita sopra Stage-3 v2 (`bc_policy_in_loop=false`, `teacher_at_inference=false`, zero modifiche ai file bloccati `SIL2`) per colmare il divario di coordinazione bimanuale emerso dall'audit di letteratura (`GEARS` / `Hung APMs`: `Bimanual Ratio = 0,02` sequenziale vs `0,34` del chirurgo reale dVRK):

- **Meccanismo (`BimanualPhaseAwareSkillExecutor`)**: introduce due sovrapposizioni protette da clearance gate (`≥ 22 mm` pre-handover, `≥ 18 mm` post-handover) — (1) pre-posizionamento anticipato di PSM2 sopra il punto di handover mentre PSM1 solleva e trasporta, e (2) avvio concorrente del transito ad alta quota (`cur_bot ≥ 45 mm`) mentre PSM1 si ritira — seguite da adattamento RL warm-started (`120k` interazioni **esclusivamente su `98507`**, `critic_warmup=150`, modulatore 4D congelato).
- **Confronto controllato a 3 livelli (`max_abs_error = 0.0`)**:
  - **Test vergine `98701`**: **Stage-3 v3 Bimanual RL `11/12` (`91,7%`), `0/12` fallimenti fisici** (vs `10/12` plug-in senza RL e `11/12 [1 fail]` Stage-3 v2), tempo medio sui successi **`35,6 s`** (`31,4–33,5 s` su tutti gli 8/8 `L5/L6`, **`−50%` vs BC `71,1 s`** e **`−4,5 s` vs v2**), **`Bimanual Ratio = 0,18`** (**`9×`** vs `0,02`), **`FTP = 6,18 N·s`** (**`−67%` vs BC**, `0,000 N·s` excess), **`SPARC = -180,3`**, forza massima **`0,273 N`**.
  - **Zero-shot unseen cross-pairs `98751`**: **Stage-3 v3 Plug-in `7/12` (`0` fail) → Stage-3 v3 RL `8/12` (`0` fail, `L5->R1: 4/4` in `31,5–32,5 s`, `L4->R2: 3/4`, `Biman = 0,19`)** — mostra il trade-off scientifico pulito rispetto a **Stage-3 v2 Sequential (`12/12`)** dovuto allo shift di `prox_t1p` su `L6->R2` mai visto.
- **Checkpoint & Manifest SHA256**: [manifest.json](logs/grasp_v2/checkpoints/real_dvrk_visual_tcc_expert_bimanual_v3_20261219_01/manifest.json) (`policy.pt` SHA256 `36bdfcccc0c0489d76429f65f8245f0318da55b61059ba37394babeda858eb7a`).
- **Video frontale certificato Stage-3 v3 Bimanual RL (`L5->R2`, `32,01 s` [−4,91 s vs v2, −50% vs BC], `Fmax = 0,255 N`, `FTP = 5,69 N·s`, `Biman = 0,17`, `SPARC = -170,9`)**:
  - Video: [real_dvrk_visual_tcc_expert_bimanual_v3_20261219_01.mp4](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_bimanual_v3_20261219_01.mp4) (SHA256 `8899adc4d4007584ba7d6d736d6752970e17e00f795a20ae5c5b9e42c96b2615`), [evaluation.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_bimanual_v3_20261219_01.evaluation.json), [metadata.json](logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_bimanual_v3_20261219_01_metadata.json)
- **Video comparativo affiancato 2 colonne (`Stage-3 v2 Sequential` vs `Stage-3 v3 Bimanual RL`, identico reset `L5->R2`, scie di forza + grafico live velocità bimanuale + badge `BOTH ARMS ACTIVE`)**:
  - Video verificato v2: [comparison_stage3_v2_seq_vs_v3_bimanual_20261219_01_v2.mp4](logs/grasp_v2/videos/comparison_stage3_v2_seq_vs_v3_bimanual_20261219_01_v2.mp4) (SHA256 `d5580b7098d255c4ae0b939c260c012e6e44bea79bc1ecab4bd52267df6b1ad9`), [metadata.json](logs/grasp_v2/videos/comparison_stage3_v2_seq_vs_v3_bimanual_20261219_01_v2_metadata.json)

- **Galleria completa per revisione con il professore (14 visualizzazioni, TUTTI i plot e schemi esportati anche in `.svg` vettoriale puro, inclusi l'audit di letteratura `11_literature_surgical_audit.svg` e il confronto bimanuale `12_bimanual_v3_comparison.svg`)**:
  - Slide-deck PDF unico (14 slide landscape): [professor_plot_gallery.pdf](analysis_plots/professor_plot_gallery.pdf) (SHA256 `4e485eafa2cd4d2eb52891bb9a4d2612d9b6c40dbc9eee1e31da0aaf1cfefbc9`)
  - Confronto bimanuale SVG: [12_bimanual_v3_comparison.svg](analysis_plots/plots/12_bimanual_v3_comparison.svg) | Audit letteratura SVG: [11_literature_surgical_audit.svg](analysis_plots/plots/11_literature_surgical_audit.svg) | Schema progressione 3 stadi SVG: [01b_comparison_progression_schema.svg](analysis_plots/plots/01b_comparison_progression_schema.svg)
  - Cartella singoli `.svg` vettoriali + PNG 300 DPI + PDF: [analysis_plots/plots/](analysis_plots/plots/)

Per scaricare i nuovi video bimanuali (`v2 vs v3` affiancato e `v3` certificato), il video `6/6` Stage-3 v2 (griglia 2×3 da 54 s), la galleria PDF aggiornata a 14 slide e gli `.svg` vettoriali dal Dell tramite SSH (dal terminale del Mac):

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/comparison_stage3_v2_seq_vs_v3_bimanual_20261219_01_v2.mp4 ~/Downloads/
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_bimanual_v3_20261219_01.mp4 ~/Downloads/
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/real_dvrk_visual_tcc_expert_safe_v2_20261218_01_multipos_6of6_grid2x3.mp4 ~/Downloads/
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/professor_plot_gallery.pdf ~/Downloads/
scp "francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/plots/*.svg" ~/Downloads/pegtransfer_svg/
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/comparison_bc_vs_xirl_vs_expertsafe_v2_20261218_01.mp4 ~/Downloads/
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/paper/main.pdf ~/Downloads/
```

## Avanzamenti Pre-Gennaio: Stage-3 v3.1 Decoupled Bimanual, Hard Safety Shield CBF-QP, `SafeSurg-Bench` e Kit Chirurgo Esperto (20 dicembre 2026)

Quattro workstream completati senza modificare `paper/` né i 4 sorgenti bloccati `SIL2`, e senza sovrascrivere alcun checkpoint o video precedente:

1. **Stage-3 v3.1 — Fix Gerarchico Obs-Decoupling Bimanuale (`--decouple-pre-handover-obs`, zero retraining)**:
   - Mantiene `obs_21[18]` (`prox_t1p`) sul riferimento nominale `home_tip1` finché l'actor discreto non seleziona `GRASP_1`, eliminando lo shift indotto dal pre-posizionamento di PSM2 sul checkpoint archiviato `real_dvrk_visual_tcc_expert_safe_v2_20261218_01`.
   - **Risultati verificati su `n = 36` episodi vergini/unseen (`max_abs_error = 0.0`, `0/36` fallimenti fisici)**:
     - **Virgin `98701`**: **`12/12` (`100,0%`), `0` fail, `0` TO**, `36,64 s`, `Fmax = 0,278 N`, `FTP = 6,27 N·s`, `Biman = 0,182`, `dMin = 9,11 mm`, `SPARC = -178,5`.
     - **Cross-Seed Virgin `98702`**: **`11/12` (`91,7%`), `0` fail, `1` TO**, `35,55 s`, `Fmax = 0,275 N`, `FTP = 6,32 N·s`, `Biman = 0,181`, `SPARC = -176,0`.
     - **Unseen Cross-Pairs `98751`**: **`9/12` (`75,0%`), `0` fail, `3` TO** (da `7/12` plug-in e `8/12` v3 RL; `L5->R1 4/4` in `32,4 s`, `L6->R2 4/4` in `33,6 s`).
   - Riepilogo SVG vettoriale: [12b_bimanual_v3p1_decoupled_summary.svg](analysis_plots/plots/12b_bimanual_v3p1_decoupled_summary.svg).

2. **Prototipo Paper 2 — Hard Safety Shield CBF-QP a 100 Hz + Ostacolo Anatomico Virtuale 3D + Visibility Barrier (`OOV = 0%`)**:
   - Modulo deterministico a 100 Hz ([surgical_cbf_shield.py](tools/peg_grasp_v2/surgical_cbf_shield.py), test unitari `4/4` in [test_surgical_cbf_shield.py](tools/peg_grasp_v2/test_surgical_cbf_shield.py)) con solver Dykstra CBF-QP, glide tangenziale goal-aware + dorsale (`+Z`), Inter-Tool CBF e barriera di visibilità endoscopica analitica.
   - **Confronto controllato su Virgin `98701` (`n = 12`, ostacolo anatomico sferico virtuale `r = 11 mm`, margine `3,5 mm` lungo il corridoio di transito `[22, 2, 64] mm`, zero retraining)** ([paired_cbf_comparison.json](logs/grasp_v2/irl_cbf_obstacle_exp_98701_20261220_03/paired_cbf_comparison.json)):
     - **Unshielded Stage-3 v3.1**: `12/12` successi ma **`8/12` (`66,7%`) episodi penetrano l'organo virtuale** (fino a **`10,11 mm`** di penetrazione, media `1,32 s` dentro l'organo).
     - **CBF-QP Shielded Stage-3 v3.1 (100 Hz)**: **`11/12` (`91,7%`) successi (`0` fail)** con **`0/12` (`0,0%`) penetrazioni dell'organo** (`0,00 mm` penetrazione, clearance minima **`+0,79 mm`**, media **`+5,67 mm`**), **`OOV = 0,0%`** (`0` step fuori FOV), overhead temporale solo **`+1,0 s`** (`37,34 s` vs `36,33 s`), `SPARC = -178,8` invariato e intervento medio `11,3%` (`1,2%` sugli episodi lontani `L6->R1`).
   - **Video comparativo frontale 2 colonne (`Unshielded` vs `CBF-QP Hard Safety Shield`, `L5->R2`, `1290×492`, 25 fps, `32,68 s`, H.264 `yuv420p`, sfera organo 3D calibrata + scie + sparkline clearance live)**:
     - Video verificato: [comparison_unshielded_vs_cbf_obstacle_20261220_02.mp4](logs/grasp_v2/videos/comparison_unshielded_vs_cbf_obstacle_20261220_02.mp4) (SHA256 `fc475c2448428b560593de39177ac3c9ce68f46bba93306df41eccbe66fdca21`)
     - Metadati SHA256: [comparison_unshielded_vs_cbf_obstacle_20261220_02.metadata.json](logs/grasp_v2/videos/comparison_unshielded_vs_cbf_obstacle_20261220_02.metadata.json)
     - Grafico vettoriale SVG: [15_cbf_hard_safety_obstacle.svg](analysis_plots/plots/15_cbf_hard_safety_obstacle.svg)

3. **Kit Preparazione Sessione Chirurgo Esperto (Gennaio 2027)**:
   - **Audit IK centraggio board su tutti i 12 pioli (`L1–L6, R1–R6`)** ([audit_board_centering_ik.py](tools/peg_grasp_v2/audit_board_centering_ik.py), [board_centering_ik_audit.json](analysis_plots/board_centering_ik_audit.json), [16_board_centering_ik_audit.svg](analysis_plots/plots/16_board_centering_ik_audit.svg)): errore IK `0,00 mm` su `12/12` pioli, ma in posizione nominale (`0 mm`) `R5/R6` lavorano al margine di giunto `0,0%`; uno shift **`Δx = −15 mm`** garantisce margine positivo su tutti i 12 pioli (**`+3,7%` min PSM2**, **`+18,4%` min PSM1**).
   - **Pipeline automatica 1-click di ingestione dati esperti** ([run_expert_january_pipeline.py](tools/peg_grasp_v2/run_expert_january_pipeline.py), verificata in dry-run `20/20` su `logs/dvrk_fisso_extract_20261104_02`): quality gate → profilo clinico `SafeSurg-Bench` → grafico vettoriale *Pilot vs Expert* → comandi XIRL + Stage-3 v3.1.
   - **Scheda operativa stampabile 1 pagina (PDF A4)**: [dvrk_expert_recording_protocol_jan2027.pdf](analysis_plots/dvrk_expert_recording_protocol_jan2027.pdf).

4. **`SafeSurg-Bench` — Pacchetto Standalone Open-Source di Metriche Cliniche Chirurgiche** ([safesurg_bench/README.md](safesurg_bench/README.md)):
   - Calcola in modo uniforme su tracce Isaac 100 Hz (`audit-isaac`) e registrazioni dVRK reali (`profile-dvrk`): Durata, Path Length, Workspace Convex Hull, SPARC, LDLJ, Command Roughness, Peak Force, Force-Time Product (FTP), Bimanual Ratio, Inter-Tool Clearance, Organ Clearance e Out-of-View (`OOV%`). Test unitari `2/2` verificati in [safesurg_bench/test_safesurg_bench.py](safesurg_bench/test_safesurg_bench.py).

Per scaricare il nuovo video comparativo CBF-QP, il protocollo PDF stampabile per gennaio, la roadmap PhD e i nuovi SVG vettoriali sul Mac via SSH:

```bash
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/logs/grasp_v2/videos/comparison_unshielded_vs_cbf_obstacle_20261220_02.mp4 ~/Downloads/
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/dvrk_expert_recording_protocol_jan2027.pdf ~/Downloads/
scp francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/phd_roadmap_safe_surgical_rl.pdf ~/Downloads/
scp \
  francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/plots/12b_bimanual_v3p1_decoupled_summary.svg \
  francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/plots/15_cbf_hard_safety_obstacle.svg \
  francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/plots/16_board_centering_ik_audit.svg \
  francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/plots/17_reward_function_anatomy.svg \
  francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/plots/18_training_reward_curves_professor.svg \
  francesco@100.77.29.104:/home/francesco/Documents/GIGI/i4h-workflows/analysis_plots/plots/19_full_component_ablation.svg \
  ~/Downloads/
```

## Curve Reward nel Tempo & Suite Completa di 6 Ablazioni Controllate su Virgin `98701` (21 dicembre 2026)

- **Anatomia Reward & Curve di Training nel Tempo (pure-vector SVG per revisione col professore)**:
  - Forma analitica di ogni termine + profilo 100 Hz su episodio reale: [17_reward_function_anatomy.svg](analysis_plots/plots/17_reward_function_anatomy.svg) ([script](analysis_plots/generate_reward_anatomy_svg.py))
  - Dinamica di convergenza over-time (Stage-1 `TCC Dense` vs `Sparse`/`TCC Pure`, Stage-2 `Monotonic φ` vs `Raw φ`, Stage-3 v2 specializzazione `free_speed`/`near_speed`/`Δu_rms` e moltiplicatori Lagrangiani $\lambda_F, \lambda_R$): [18_training_reward_curves_professor.svg](analysis_plots/plots/18_training_reward_curves_professor.svg) ([script](analysis_plots/generate_training_reward_curves_svg.py))
- **Suite di 6 Ablazioni Controllate su Virgin Test `98701` (`n = 12` ciascuna, zero retraining, reset `max_abs_error = 0.0`)** ([irl_full_component_ablation.py](tools/peg_grasp_v2/irl_full_component_ablation.py), [full_ablation_summary.json](logs/grasp_v2/irl_full_component_ablation_98701_20261221_01/full_ablation_summary.json), [19_full_component_ablation.svg](analysis_plots/plots/19_full_component_ablation.svg)):
  - **w/o Active Force Ceiling**: `6/12` (`1` fail, `5` TO), `Fmax = 0,419 N` (+55%, fino a `0,683 N`), `FTP = 8,67 N·s` → dimostra che il tetto forza evita il blocco in handover oltre a dimezzare le forze.
  - **w/o Smoothness Filter / Slew Limiter**: `11/12` (`0` fail, `1` TO), `cmdRms` esplode **`3,8×`** (`0,0120 → 0,0456`), `Fmax = 0,281 N` invariata (effetto ortogonale).
  - **w/o Phase-Aware Speed Split**: `10/12` (`0` fail, `2` TO), `SPARC` peggiora (`-216,2 → -228,6`), `FTP = 7,27 N·s`.
  - **Bimanual Window 1 Only (Pre-Handover)**: `11/12` (`0` fail, `1` TO), `38,5 s`, `Biman = 0,124`, `FTP = 6,42 N·s`.
  - **Bimanual Window 2 Only (Post-Handover)**: `11/12` (`1` fail, `0` TO), `36,9 s`, `Biman = 0,079`, `FTP = 6,56 N·s` → insieme in **Full Stage-3 v3.1** raggiungono **`12/12` (`0` fail), `36,6 s`, `Biman = 0,182`, `FTP = 6,27 N·s`**.
  - **CBF-QP w/o Tangential Glide**: **`0/12` penetrazioni organo** (`minClr = +3,3 mm`), `10/12` (`0` fail, `2` TO per stallo locale) vs **Full CBF-QP (+Glide) `11/12` (`0/12` penetrazioni)**.






