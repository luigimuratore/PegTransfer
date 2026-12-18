# Diagnosi di reward ed esplorazione

> **Aggiornamento 16 dicembre 2026 — Policy indipendente `SIL2` completata**: i risultati sperimentali completi della policy indipendente Skill+Discrete-SAC+SIL con encoder TCC `object_12d` congelato (senza BC in inferenza), incluse tutte le ablasioni su dev `98507`, i test vergini `98701`/`98702`, la generalizzazione zero-shot `8/12` su coppie non viste `98751` (contro `0/12` della BC), il checkpoint archiviato `independent_tcc_skill_rl_20261209_01` e il video frontale verificato su seed `98703`, sono documentati in [POLICY_INDIPENDENTE_TCC_20261209.md](POLICY_INDIPENDENTE_TCC_20261209.md).

## Policy indipendente, 9 dicembre 2026

`irl_demonstration_sac.py` regolarizza l'actor SAC sulle azioni di rollout BC
registrate, oltre all'obiettivo RL. La BC originale non è richiamata nel ciclo
di controllo dell'actor; inizializzazione e regolarizzazione restano forme di
imitazione. La reward usa TCC relazionale, support gating e bonus privilegiati
di successo/fallimento. Sono mantenute le assistenze e i guard della baseline.
Le dimostrazioni sono nove (tre per destinazione), seed 98201/98202; reward
seed 98801, train seed 98821. La rete è inizializzata con 2.000 aggiornamenti
di imitazione; log-std iniziale −4, coefficiente demo 10, entropia 0,0001,
gamma 0,9995. Con 120.000 interazioni si sono eseguiti 9.900 aggiornamenti.

Nel training `irl_independent_demo_sac_tcc_20261209_01/` è terminato un
episodio per fallimento fisico (picco 1,005 N); nessuna presa è stata rilevata
nei campioni diagnostici ogni 10 step. La loss azioni sui dati offline di
validazione era 0,000440, ma non misura successo fisico. Il trasferimento
dell'actor e della normalizzazione in un processo nuovo ha verificato reset
e metadati corrispondenti (errore massimo zero). La valutazione completa sul
seed 98507, già utilizzato per sviluppo, dà 0/12 successi, 12 timeout, zero
prese e nessun fallimento terminale; picco massimo alle dita 0,986 N. La BC di
riferimento sullo stesso seed ottiene 12/12. Tempo training 719 s, valutazione
1001 s. Risultato esplorativo su un solo seed, non prova dell'impossibilità di
una policy indipendente né attribuzione causale alla reward. Nessun checkpoint
è conservato. Report: `training.json`, `fresh_evaluation/rl_probe.json`,
`fresh_evaluation_link.json` nella cartella del run. Pilot tecnico precedente:
`irl_independent_demo_sac_smoke_20261209_01/`. Test: 40 e tre sottotest.

La prossima ipotesi è che il critic veda quasi esclusivamente stati generati da
una policy che non raggiunge la presa: riempire il replay anche con transizioni
complete dimostrate, ricalcolando la reward TCC e rispettando terminazioni e
timeout, potrebbe fornire esperienza delle fasi successive. Va verificata con
un controllo senza reward TCC; non è una conclusione già dimostrata.
Il modulo sperimentale `irl_demo_replay.py` e il relativo test sintetico
preparano tale caricamento senza contare le dimostrazioni come interazioni RL.
I dataset precedenti contengono solo azioni post-guard, mentre quelle
dell'actor e del replay online sono pre-guard. Il caricatore rifiuta i dataset
senza `requested_action` pre-guard. L'integrazione nel training è sperimentale.

Il nuovo `irl_dual_action_recorder.py` acquisisce passivamente entrambe le
azioni senza modificare i sorgenti congelati. Un primo pilot `_01` si è
fermato per un errore del registratore ed è conservato incompleto. Il pilot
corretto `irl_dual_action_pilot_20261209_02/` ha registrato un episodio BC
L5→R2 riuscito, seed 98601, 6.360 transizioni, senza teacher: il validatore
di transizioni è passato. Nello stesso episodio i guard hanno modificato 114
comandi su 6.360, con differenza assoluta massima 0,00199997 nella componente
pinza 1; questo conferma che l'uguaglianza delle due azioni non è generale.
Il controllo della prima azione rispetto alla BC congelata passa con errore
massimo 5,96e-8, ma non certifica la causalità di ogni azione successiva.
Gli audit e i loro hash sono nella cartella del pilot. Per un replay bilanciato
occorrono ancora dimostrazioni di tutte e tre le coppie, controlli per più seed
e integrazione verificata nel training.

La raccolta bilanciata `irl_dual_action_batch_20261209_01/` contiene 12
episodi del seed 98602, quattro per coppia, 96.776 transizioni, 11 successi e
un timeout; il validatore è passato. I guard hanno modificato l'azione anche
nel timeout: 17.541 dei 18.000 step, massimo 0,006 nella componente pinza 1.
Un pilot `irl_demo_replay_smoke_20261209_01/` ha caricato 24 transizioni da
nove demo riuscite, effettuato 24 interazioni e un aggiornamento RL, verificato
il trasferimento e il reset senza differenze: è solo una prova tecnica. La
prova completa `irl_independent_demo_replay_tcc_20261209_01/` ha usato 24.000
transizioni dimostrate campionate con ripetizione dalle nove demo, di cui 13
terminazioni, e 120.000 interazioni RL distinte, con 9.900 aggiornamenti. Nel
training un episodio è terminato per fallimento, picco 1,220 N, e non sono
state osservate prese nei campioni ogni 10 step. La valutazione fresca, con
reset uguale alla baseline (errore massimo zero), riporta 0/12 successi, quattro
fallimenti fisici e otto timeout, nessuna presa; picco massimo 1,042 N. Tutti
i quattro L6→R1 sono falliti fisicamente dopo 408–426 step; le quattro prove
L5→R2 e le quattro L4→R3 hanno raggiunto il timeout. La BC sugli stessi reset
aveva 12/12 successi. Il training è durato circa 660 s e la valutazione 964 s.
Un unico seed di training e un seed di sviluppo non sono una valutazione
statistica; il confronto con la prova senza replay non isola il replay perché
usa dimostrazioni e azioni di addestramento differenti. Nessun checkpoint è
conservato. La suite contiene 43 test e tre sottotest.

## Domanda e controlli

I precedenti run hanno trovato 0/12 successi per SAC inizializzata casualmente
con reward derivata da TCC, a 12.000 e 120.000 interazioni (due seed al budget
maggiore), contro 11/12 della BC assistita sullo stesso seed di valutazione.
Non identificano la causa. Questa serie confronta lo stesso controllo a 98D,
lo stesso task, le stesse assistenze e gli stessi seed con:

- reward TCC già misurata: distanza latente dagli endpoint dei successi train;
- reward geometrica privilegiata: distanza del centro del peg dalla media dei
  centri finali di tre successi train della stessa destinazione, moltiplicata
  per 10 rispetto ai metri (stato 110D indici 82:85, in unità di 0,1 m);
- reward sparsa: 1 solo alla terminazione fisica riuscita, altrimenti 0.

La scala delle reward è specificata ma non calibrata fra metodi, quindi la
comparazione non isola perfettamente ogni iperparametro. I segnali sono proxy,
non misure di safety. La geometria usa la posizione privilegiata del peg.
I seed di valutazione già analizzati in precedenza servono a sviluppare il
metodo; non sono un test finale vergine.

`irl_diagnostic_train.py` campiona ogni 10 step la distanza punta–centro peg,
le forze alle dita e i flag di progresso. Sono proxy campionati: non misurano
la distanza al sito di presa e possono perdere eventi rapidi o terminali.
I dati diagnostici e le interazioni RL sono separati dalle dimostrazioni.
Nessun checkpoint viene conservato.

## Inizializzazione BC esplorativa

`irl_bc_offline_smoke.py` usa le stesse nove dimostrazioni autonome BC già
selezionate per la reward (63.694 transizioni) e tiene fuori altri episodi dei
medesimi seed per validare le azioni. Normalizzazione e actor usano soltanto i
nove episodi di train. Con 2.000 aggiornamenti, MSE delle 14 azioni su 1.920
campioni di validazione scende da 0,08443 a 0,000441; la previsione costante
basata sulla media delle azioni train ha MSE circa 0,06473. Questo è un test
numerico, non una misura di successo fisico, e gli episodi di validazione
condividono i seed del training. Nessun peso è salvato.

Una seconda strada sperimentale aggiunge un residuo limitato a checkpoint14
congelato. È un sistema composto dalla BC assistita e da un controllore RL,
non una policy universale né una policy che abbia imparato da sola. Il test a
residuo zero deve prima riprodurre la BC; l'eventuale successo del sistema
composto va confrontato con la BC senza attribuirlo automaticamente alla
reward. Il test unitario verifica forma, scala e reset sintetici; i risultati
fisici in Isaac, compreso il controllo a residuo zero, sono riportati sotto.

Il controllo geometrico `logs/grasp_v2/irl_diagnostic_geometry_20261203_01/`
ha completato 120.000 interazioni e 9.900 aggiornamenti in circa 598 s. Nei
1.000 campionamenti durante il training, la minima distanza punta–centro del
peg osservata fra i 12 ambienti è 35,1 mm; nessun flag di presa e nessuna
forza alle dita sono stati rilevati nei campioni. Gli eventi non campionati
potrebbero essere diversi. La valutazione completa è riportata sotto. L'encoder TCC
è stato calcolato per selezionare le stesse demo, ma non ha generato la reward
geometrica: i suoi eventuali campi di loss nel report non sono risultati della
baseline geometrica.

La prima azione dei 12 episodi del seed 98203 è stata confrontata con il
checkpoint BC congelato ricalcolato su CPU: errore assoluto massimo
1,2×10⁻⁷. Il controllo è limitato alla prima transizione; report e hash sono
in `irl_full_batches_20261203_01/first_actions_audit_98203.json`.

È disponibile anche un controllo geometrico privilegiato `reach`: usa la
distanza punta–centro peg, distanza peg–target e flag fisici del simulatore per
costruire una potential-based shaping con gamma 0,99; aggiunge +10 al successo
fisico e −10 al fallimento, azzerando il potenziale solo per terminazioni vere.
È specifico del task e usa informazioni privilegiate, quindi non è una reward
appresa né un risultato trasferibile al robot. Serve a verificare se un segnale
che incentiva esplicitamente l'avvicinamento risolve il primo collo di bottiglia.

La configurazione SAC precedente usava implicitamente gamma 0,99 per step di
controllo da 0,01 s: un segnale a 6.400 step pesa circa 1,16×10⁻²⁸, mentre
con gamma 0,9995 pesa circa 0,0407. Questo è un limite concreto di propagazione
per un successo terminale tardivo, non prova da solo la causa del fallimento
con reward densa. Il launcher ora consente gamma esplicito; il controllo di
confronto originale resta a 0,99 e i nuovi esperimenti vengono etichettati.

Il controllo `tcc_potential` usa la distanza latente come potenziale,
`gamma*phi(s')-phi(s)`, più bonus +10 di successo fisico e −10 di fallimento
fisico. È una reward ibrida che usa etichette privilegiate, non soltanto una
reward appresa. I timeout mantengono il potenziale per il bootstrap. I test
sintetici verificano il trattamento distinto di timeout e terminazione.

La valutazione geometrica completa è conclusa: 0/12 successi, 12 timeout,
nessuna presa, contro 11/12 della BC sugli stessi stati iniziali. Il riepilogo
è `irl_diagnostic_geometry_20261203_01/paired_comparison.json`. La reward
geometrica misura soltanto la distanza del peg dall'endpoint: il risultato non
esclude che una geometria con segnale di avvicinamento possa funzionare.

Il controllo aggiuntivo `irl_bc_offline_20261203_01/heldout_actions.json` usa
osservazioni registrate del seed 98203: MSE medio per episodio circa 0,00060
negli 11 successi e 0,168 nell'unico timeout (MSE pinze 0,456 nel timeout).
Il modello era stato allenato solo sui successi: questo suggerisce uno scarto
sugli stati di errore, senza dimostrarne la causa né la prestazione autonoma.
Il primo script controllava separazione dei file ma non automaticamente quella
dei seed; i metadati dei file usati sono stati verificati separatamente
(train 98201/98202, test 98203) e lo script corrente ora rifiuta seed comuni.

## Segnale durante l'avvicinamento

`irl_bc_offline_20261203_01/pregrasp_reward_audit.json` ricostruisce la reward
usata nella SAC iniziale e analizza gli 11 episodi riusciti del seed 98203,
fino al primo flag di presa. Su tutti e 11 la reward latente diminuisce tra
inizio e presa (variazione media −0,252), mentre la distanza punta–centro peg
scende in media di 83,5 mm. La distanza del peg dall'endpoint cambia soltanto
circa 0,04–0,07 mm. Quindi i segnali TCC e geometrico originari non forniscono
un incentivo evidente all'avvicinamento lungo queste traiettorie; per la TCC
il punteggio peggiora. È un'analisi offline su traiettorie BC riuscite, non
una prova causale che la reward provochi il fallimento SAC: la punta–centro è
un proxy e le osservazioni non sono quelle esplorate dalla SAC. Il modello è
ricostruito senza pesi conservati: demo e loss coincidono, non è dimostrata
l'identità bit per bit. Train seed 98201/98202 e test 98203 sono stati
verificati dai metadati; la prima versione dello script controllava separazione
dei file ma non automaticamente dei seed. I sorgenti esatti sono archiviati
in `irl_bc_offline_20261203_01/sources/`.

## Prima correzione temporale

È stata testata offline una testa di progresso supervisionata con il tempo
normalizzato delle sole nove dimostrazioni riuscite, sopra l'encoder TCC
congelato. A inferenza usa stato e goal correnti, non la durata dell'episodio.
Sul seed di sviluppo 98203 il punteggio aumenta fino alla prima presa in 9/11
successi, mentre la distanza latente originale peggiora in 11/11. L'unico
timeout R1, tuttavia, sale da 0,105 a 0,610 e raggiunge 0,648 sui campioni:
ordina ancora sotto i tre successi, ma può premiare un comportamento errato.

Come controllo si è aggiunta un'etichetta debole zero all'ultimo quinto di un
solo timeout del seed di training 98102, tenendo fuori il timeout 98203. Il
punteggio finale del timeout test sale a 0,707 (prima 0,610), vicino al
successo meno premiato a 0,711. Un solo negativo non è sufficiente; la variante
non è considerata una soluzione. Su tre timeout L2→R2 mai usati nel training,
la testa temporale originale raggiunge massimi campionati fra 0,507 e 0,667,
e in un caso il punteggio finale aumenta dall'inizio. Nessuna di queste prove
costituisce un successo RL o una garanzia di safety. Report e sorgenti:
`irl_temporal_progress_20261203_01/`.

La valutazione fisica della rete inizializzata BC, prima di qualunque RL,
è `irl_diagnostic_bc_init_20261203_01/rl_probe.json`: 0/12 successi, 11
timeout, un fallimento fisico, nessuna presa e picco massimo simulato alle
dita 1,889 N, rispetto a 11/12 della BC di riferimento. Gli stati iniziali
osservati coincidono e i record di reset sono verificati. La bassa MSE su
stati registrati non si traduce quindi in successo a ciclo chiuso; la memoria
interna assente e l'accumulo degli errori sono ipotesi, non cause isolate.

## Progresso da vicini TCC e supporto

Un indice temporale calcolato con vicini morbidi sulle dimostrazioni TCC cresce
fra inizio e presa in 11/11 successi del seed di sviluppo, ma raggiunge 0,599
nel timeout R1. Un filtro continuo basato sulla distanza latente oltre il 95°
percentile leave-one-demo-out riduce il massimo campionato del timeout a 0,079
con tre demo per goal; tuttavia soltanto il 45,7% dei campioni degli 11 successi
rimane entro la soglia e il massimo calo medio di reward è 0,897 su scala 0–1.
Non è quindi un filtro sicuro o una reward pronta per il controllo.

Con una selezione annidata per budget, la frazione media di campioni di successo
entro soglia sale dal 36,9% con due demo per goal al 75,0% con otto, ma con
otto il più grande calo medio resta 0,917. È una sola selezione per budget,
con gli stessi 11 episodi di sviluppo; non permette di stimare il numero di
dimostrazioni necessario. I tre timeout L2→R2 hanno massimi filtrati 0,019
nel caso a tre demo; anche qui la soglia può rifiutare stati validi. Report,
hash e sorgenti sono in `irl_temporal_neighbors_20261203_01/`.

## Rappresentazione relazionale esplorativa

`irl_relational_tcc.py` riaddestra TCC su 44 delle 84 feature fisiche:
pose relative strumento–peg, pinze/forze alle dita e posa/velocità del peg,
escludendo giunti, velocità articolari e riferimenti. Sono ancora stati
privilegiati Isaac, non un grafo GORDON né una riproduzione del suo metodo.

Con tre demo per goal, temperatura 0,1 e scala minima del filtro 0,5, sullo
stesso sviluppo usato sopra il calo massimo medio sui successi è 0,477 contro
0,670 della rappresentazione originale; il massimo punteggio campionato dei
quattro timeout è 0,262 contro 0,415. Il progresso fra inizio e presa cresce
in 11/11 successi. La configurazione è stata scelta esaminando questi stessi
esempi: i valori sono esplorativi, non un test indipendente, e i cali rimangono
rilevanti. Otto demo per goal e le altre scale sono nel report
`irl_relational_tcc_20261203_01/support_audit_k8.json`; source e hash sono
archiviati nella sottocartella `sources/`. Nessuna policy è ancora stata
addestrata con questa variante.

Il primo controllo residuale zero `irl_diagnostic_residual_zero_20261203_01`
si è interrotto al primo autoreset con un errore PyTorch: la memoria della BC
creata in `inference_mode` veniva azzerata fuori da tale contesto. Non ha
prodotto una valutazione completa e non va contato. Il wrapper corrente
esegue il reset in `inference_mode`; un test sintetico riproduce e verifica
questo caso. Il test Isaac ripetuto in `_02` è completo: 11 successi e un
timeout, stessi esiti caso per caso della BC sul seed 98203; record di reset
verificati, nessuna interazione RL e nessun peso salvato. Durata mediana
65,435 s rispetto a 65,725 s della BC; picchi alle dita 0,575 N e 0,881 N.
Le durate e forze non sono identiche e i timeout entrano nelle mediane. Il
confronto e lo script associato sono nella cartella `_02`.

La variante relazionale filtrata (tre demo per goal, scala 0,5) è stata anche
calcolata su **ogni step registrato** dell'avvicinamento negli 11 successi del
seed di sviluppo. Il potenziale cresce in 11/11 episodi (media +0,066), mentre
quello TCC originale diminuisce in 11/11 (media −0,252). Con gamma 0,9995 la
somma diagnostica non scontata dei passi di shaping nell'avvicinamento è
positiva in 11/11 per la candidata; circa il 53% dei singoli step è però
negativo e il peggiore scende di circa 0,146. Le somme non sono il ritorno
scontato RL, i dati seguono la BC e il seed è già stato usato nello sviluppo:
non dimostrano che una policy possa imparare o che la reward sia sicura.
Report: `irl_relational_tcc_20261203_01/full_rate_pregrasp_audit.json`.

## Protocollo e stato delle prove

1. Completato: controllo residuale zero su seed 98203, 12 esiti coerenti
   con BC. Il tentativo `_01` è invalido, `_02` è completo.
2. Completato: controllo SAC con reward sparsa a 120.000 interazioni e gamma
   0,99; 0/12 in valutazione, come geometria e reward TCC originaria.
3. Completato: seed BC nuovo 98401, disgiunto da train e sviluppo, raccolto
   e validato con 12 successi su 12 episodi.
4. Completato: sul seed nuovo è stata valutata la reward candidata, quindi il
   residuo casuale non addestrato e quello addestrato (scala 0,05, gamma
   0,9995, tre demo per goal, supporto 0,5, temperatura 0,1). Non essendoci
   fallimenti sul seed nuovo, non è disponibile tale controllo indipendente.
   La reward è ibrida, con bonus fisici privilegiati; interazioni RL e uso
   della BC congelata sono dichiarati separatamente.
5. Non presentare il mantenimento della BC come miglioramento dovuto a RL;
   riportare esiti, tempi, forze e interventi dei guard, inclusi fallimenti.
   Prima di chiamare il metodo affidabile servono ulteriori seed e fallimenti.

Il 3 dicembre il controllo residuale `_02`, il controllo sparso e la raccolta
del seed indipendente 98401 sono stati avviati contemporaneamente sulla stessa
GPU; dopo la raccolta sono stati avviati anche i confronti residuali sul
seed indipendente. Eventuali tempi di esecuzione non vanno confrontati
direttamente con quelli di run isolati. La suite
`python -m unittest discover -s tools/peg_grasp_v2 -p 'test_irl_*.py'`,
eseguita nell'ambiente PegTransfer dopo il controllo video, passa 39 test;
comprende test sintetici e
non sostituisce le valutazioni fisiche complete.

Il training sparso `irl_diagnostic_sparse_20261203_01/training.json` ha
completato 120.000 interazioni e 9.900 aggiornamenti, senza alcun episodio
completato: quindi non ha ricevuto il bonus di successo terminale. Nei
campionamenti diagnostici ogni 10 step non è stato osservato alcun flag di
progresso; la distanza minima punta–centro peg campionata è 43,6 mm. Sono
proxy campionati e non escludono eventi fra campioni. La valutazione fisica
separata è completa: 0/12 successi, 12 timeout, nessuna presa e picco alle
dita 0 N, contro 11/12 successi della BC sugli stessi reset. Report e confronto
abbinato sono nella medesima cartella. Questo controllo usa gamma 0,99 e non
prova che qualunque metodo con reward sparsa o budget superiore debba fallire.

Il seed indipendente 98401 è stato poi raccolto e validato: 12 episodi,
quattro per coppia, 12 successi, 85.468 transizioni, nessun fallimento.
Dataset e validazione: `irl_final_holdout_20261203_01/`. Il filtro relazionale
con i parametri già fissati (3 demo per goal, seed reward 98801, scala 0,5)
è stato valutato su questi episodi in `irl_independent_reward_20261203_01/`:
il progresso aumenta dall'inizio alla prima presa in 12/12, media +0,064;
il massimo calo campionato medio per episodio è 0,460 (peggiore 0,779).
Questo test ha massimo 256 stati per episodio e non contiene fallimenti;
non prova prestazioni di controllo, sicurezza né discriminazione su nuovi
fallimenti. I timeout esaminati nello sviluppo restano tenuti fuori dal
training della reward, ma non sono un nuovo test indipendente di selezione.
Includendo pilot e prova sulla coppia fuori distribuzione, sono disponibili
54 episodi completi validati, 49 successi e 5 timeout, 439.727 transizioni;
non tutti appartengono allo stesso protocollo o agli stessi task. Il dataset
di 36 episodi bilanciati sui tre seed 98201–98203 resta descritto a parte.

Il training con BC congelata e residuo limitato a 0,05, reward relazionale
ibrida, gamma 0,9995 e tre demo per goal ha completato 120.000 interazioni e
9.900 aggiornamenti in `irl_independent_residual_trained_20261203_01/`.
Nessun episodio è terminato durante il training e non sono stati rilevati
flag di progresso nei campioni ogni 10 step; i bonus fisici terminali non
sono stati ricevuti. Lo shaping denso era attivo. Gli eventi fra campioni
potrebbero non essere rilevati. La valutazione fisica del residuo addestrato
sul seed indipendente 98401 è completa: 0/12 successi, 12 timeout, nessuna
presa o passaggio, contro 12/12 successi BC sugli stessi reset. Durata mediana
180 s contro 65,4 s; massimi alle dita 0,040 N contro 0,573 N, senza poter
inferire safety dal confronto. Report in `irl_independent_residual_trained_20261203_01/`.
Nessun peso è stato salvato. Il residuo con
actor casuale **non addestrato**, scala 0,05, sul seed indipendente 98401 ha
concluso 0/12 successi, 12 timeout, due prese e nessun passaggio, contro 12/12
successi BC sugli stessi reset. La durata mediana è 180 s contro 65,4 s; i
picchi massimi alle dita sono rispettivamente 0,326 N e 0,573 N. I timeout
sono censurati e i sensori non coprono tutte le collisioni. Questo risultato
mostra il costo della perturbazione iniziale, non un effetto della reward.
Report: `irl_independent_residual_untrained_20261203_01/`.
Entrambi i residui falliscono 12/12; il non addestrato ha due prese e quello
addestrato nessuna. Questa singola prova non dimostra che la reward aiuti il
controllo né isola l'effetto di ogni iperparametro.

Un'analisi diagnostica della scala dei comandi BC post-guard sui soli seed di
sviluppo 98201/98202 usa 17.058 campioni ogni 10 step, 24 episodi: le mediane
assolute delle 12 componenti di posa sono sotto 0,005, quelle delle due pinze
sono circa 0,552 e 0,457. Il limite residuale 0,05 è invece applicato prima dei
guard e rappresenta un massimo, non la perturbazione effettiva: le due quantità
non sono direttamente confrontabili e la causa degli esiti non è isolata. Il
divario suggerisce una futura analisi per componente e una nuova valutazione
indipendente prima di cambiare scala. Report, hash e sorgente:
`irl_action_scale_20261203_02/`.

Come successiva ipotesi di sviluppo, `--residual-zero-init` inizializza a
zero la media dell'actor SAC (azione deterministica esattamente nulla) e a
−4 il log della deviazione standard; `learning_starts=0` evita il warmup
uniforme di SAC ma inizia gli aggiornamenti con un replay buffer ancora molto
piccolo, un possibile rischio di instabilità. Tre test sintetici verificano azione iniziale, esplorazione
e un training breve. Questa è soltanto un'inizializzazione: non vincola gli
aggiornamenti futuri e non garantisce safety o prestazioni. La nuova prova
`irl_dev_zero_init_residual_20261203_01/` usa il seed 98203 già sfruttato
nello sviluppo, reward e altre impostazioni dichiarate nel suo report, senza
salvare pesi. Qualunque scelta basata sui risultati richiede un altro test
indipendente prima di stimare la generalizzazione.

Il training `_01` ha completato 120.000 interazioni e 10.000 aggiornamenti:
nessun episodio concluso e nessun flag di progresso nei campioni ogni 10
step; minima distanza punta–centro peg campionata 1,46 mm e massimo campionato
alle dita 0,073 N. I proxy possono perdere eventi; nessuna presa riuscita è
dimostrata. La valutazione è stata **invalidata prima di iniziare** perché il
reset dopo il training differiva dalla BC di 0,00947 nell'osservazione scalata,
oltre la tolleranza 0,0001. Il vecchio launcher ha restituito codice zero perché
il main congelato intercettava l'eccezione: conta l'assenza del report e il
file `runtime/error.json`, non il codice di uscita. Pesi non conservati.

Il launcher corrente controlla che esista il report e segnala errore in caso
contrario. Può ripetere il reset con lo stesso seed fino a due volte, senza
allentare la tolleranza e richiedendo metadati identici; in caso di disaccordo
salva anche indici ed entità delle differenze. Tre test sintetici coprono
tentativi, seed, metadati e valori non finiti. La ripetizione in cartella
nuova `_02` ha completato 120.000 interazioni, senza episodi conclusi né flag
di progresso nei campioni, e distanza minima punta–centro campionata 1,46 mm.
Il controllo sul reset è passato al primo tentativo, con errore osservato
zero e metadati corrispondenti. La valutazione è completa: 0/12 successi,
12 timeout e nessuna presa, contro 11/12 successi della BC sullo stesso seed;
durata mediana 180 s contro 65,725 s e picco massimo alle dita 0,032 N contro
0,881 N. Il confronto `paired_comparison.json` include le altre metriche e il
codice usato. Il seed è di sviluppo, le durate dei timeout sono censurate e
le forze non coprono tutte le collisioni. L'inizializzazione conservativa non
ha risolto il problema in questa prova; non dimostra l'inutilità di tutte le
varianti. La causa esatta della differenza di reset nel vecchio run non è nota;
il confronto resta soggetto allo stato PhysX non osservato.

Il controllo esplorativo successivo `irl_dev_actor_warmup_20261204_01/` usa
ancora seed di sviluppo 98203 e la stessa reward ibrida, ma cambia due aspetti:
il warmup di 1.200 interazioni usa l'actor stocastico inizializzato vicino a
zero invece di azioni uniformi e l'entropia SAC è fissata a 0,0001 invece di
essere automatica. È una prova congiunta, non isola i singoli effetti. Il test
sintetico verifica che le azioni nel warmup provengano dall'actor e che non ci
siano aggiornamenti prematuri. L'actor può comunque cambiare durante il
training: non è una garanzia di safety. Il training ha completato 120.000
interazioni: nei campioni ogni 10 step il primo flag di progresso è apparso in
12 ambienti, il secondo in sei; un episodio è terminato con fallimento fisico,
con picco 1,053 N. I flag sono campionati e non sono una misura di successo
finale. La valutazione non è valida: tre reset hanno conservato differenze fino
a 0,849 nell'osservazione, soprattutto agli indici 21–26, forze di contatto
delle dita del primo strumento; i metadati corrispondevano. Non sappiamo se
il valore dipenda da una lettura PhysX non aggiornata. Report e diagnostica:
`irl_dev_actor_warmup_20261204_01/`.

Per evitare di confrontare stati iniziali diversi, `--fresh-evaluation` passa
l'actor in memoria tramite pipe anonima a un nuovo processo Isaac; non scrive
pesi né conserva checkpoint. Il training e il report della seconda istanza
restano distinti, con hash e numero di interazioni del training originale.
Un test sintetico verifica che le azioni deterministiche siano identiche dopo
il trasferimento. Il pilot `irl_fresh_transfer_smoke_20261204_01/`, 12
interazioni, ha verificato reset e metadati identici al primo tentativo nella
nuova istanza; non è una valutazione di policy. La prova completa equivalente
`irl_dev_actor_warmup_fresh_20261204_01/` ha completato 120.000 interazioni e
9.900 aggiornamenti: il primo flag di progresso è stato campionato in 12
ambienti, il secondo in sette; un episodio è terminato con fallimento fisico
e picco 1,003 N. Questi flag non equivalgono a successi finali. La valutazione
nella seconda istanza è completa sul seed di sviluppo: reset identico al primo
tentativo, 0/12 successi, 12 timeout e nessuna presa, contro 11/12 successi
della BC sugli stessi reset. La durata mediana è 180 s contro 65,725 s, il
picco massimo alle dita è 0,713 N contro 0,881 N; i timeout sono censurati e
queste forze non dimostrano safety. Il training con esplorazione più conservativa
ha mostrato progressi intermedi, ma la policy finale non li ha mantenuti nella
valutazione deterministica. Questo è un risultato su un singolo seed di
sviluppo, non una conclusione generale sugli iperparametri. Report, confronto,
hash dell'actor trasferito e provenienza sono nella cartella della prova.

## Residuo ancorato alla BC

`irl_anchored_sac.py` aggiunge all'obiettivo dell'actor una penalità
`10 * mean(residuo_deterministico**2)` nello spazio normalizzato **prima** dei
guard. Residuo nullo restituisce la BC congelata; la penalità non impedisce
all'actor di allontanarsi e non garantisce safety. La reward rimane il
potenziale TCC relazionale con bonus fisici privilegiati, con tre demo per
goal. La prova usa inizializzazione zero, warmup actor da 1.200 interazioni,
entropia fissa 0,0001, gamma 0,9995 e scala residuale 0,05. È una variante
esplorativa sul seed di sviluppo 98203, non un test indipendente e non isola
da sola il contributo della reward. I test sintetici verificano il gradiente
di ancoraggio e un aggiornamento SAC; il pilot
`irl_anchor_smoke_20261204_01/` ha verificato 24 interazioni, un aggiornamento
e un reset esatto nella nuova istanza. La prova completa
`irl_dev_anchored_tcc_20261204_01/` ha completato 120.000 interazioni e 9.900
aggiornamenti: cinque episodi terminati per fallimento fisico, picchi fra
1,025 e 1,220 N, nessun flag di progresso nei campioni ogni 10 step. I campioni
possono perdere transitori e stati terminali; non attribuire i cinque episodi
a cinque ambienti distinti senza verifica. La valutazione a istanza fresca è
completa sul seed 98203: 1/12 successi, un fallimento fisico e 10 timeout,
con 12 prese e un passaggio, contro 11/12 successi, zero fallimenti fisici e
un timeout della BC sugli stessi reset. Il picco massimo alle dita è 1,297 N
contro 0,881 N BC, la durata mediana 180 s contro 65,725 s, con timeout
censurati. Il reset coincide al primo tentativo e gli hash di training e
report sono verificati. Il singolo successo era un caso già riuscito alla BC;
non prova un vantaggio della reward. Nessun peso è salvato.
Una seconda prova esplorativa `irl_dev_anchored_tcc100_20261204_01/` usa la
stessa configurazione e gli stessi seed ma coefficiente 100 invece di 10;
è stata avviata dopo i primi risultati parziali e quindi il seed resta di
sviluppo. I due run condividono la GPU: non confrontare direttamente i tempi
di calcolo con prove isolate. Il training con coefficiente 100 ha completato
120.000 interazioni e 9.900 aggiornamenti senza episodi terminati né flag di
progresso campionati; il massimo campionato alle dita è 0,109 N. Il
campionamento può perdere eventi terminali e transitori. La sua valutazione
fisica a istanza fresca è completa: 11/12 successi, un timeout, nessun
fallimento fisico. La BC ha anch'essa 11/12, con timeout in un caso diverso;
il residuo risolve il caso BC 7 ma fallisce il caso BC 3. Durata mediana
66,635 s contro 65,725 s; picco alle dita 0,571 N contro 0,881 N. Un singolo
seed di sviluppo e la variabilità PhysX non permettono di attribuire il
cambiamento alla reward o dichiarare maggiore safety.

Il controllo `sparse_outcome` mantiene gli stessi bonus privilegiati +10 al
successo e −10 al fallimento della reward ibrida, senza potenziale TCC; i
timeout ricevono zero. Il pilot `irl_sparse_outcome_anchor_smoke_20261204_01/`
ha verificato 24 interazioni, un aggiornamento e reset corretto in una nuova
istanza. Il run `irl_dev_anchored_sparse100_20261204_01/` usa gli stessi seed,
ancoraggio 100, assistenze e 120.000 interazioni della variante TCC. Sul seed
di sviluppo ottiene 10/12 successi e due timeout, contro 11/12 TCC e 11/12 BC.
La baseline non usa dimostrazioni per la reward; il launcher calcola
comunque un encoder TCC preliminare per selezionare le demo in modo uniforme,
ma non lo usa nel segnale sparso. È un costo computazionale, non evidenza che
la reward sparsa usi l'encoder.

Il seed indipendente 98507 è stato raccolto e validato prima dei confronti:
12 episodi, quattro per coppia, 85.173 transizioni e 12 successi BC. La reward
relazionale fissata è stata analizzata sui 12 successi, senza fallimenti nel
seed: caduta massima campionata media 0,514; il report è
`irl_holdout_98507_reward_20261204_01/report.json`. Le prove fisiche TCC e
sparsa con ancoraggio 100, stessi seed di training e 120.000 interazioni,
sono state avviate sul seed 98507 con output distinti. I run condividono GPU e
i tempi di calcolo non sono confrontabili con le prove isolate. I dati di
fallimento 98203/98301 erano già stati usati nello sviluppo e non costituiscono
un test indipendente della selezione della reward.
Il riavvio del server ha interrotto entrambe le cartelle `_01` prima dei
report di training: restano incomplete e non sono risultati. Le ripetizioni
sono avviate nelle cartelle `_02`, con la stessa configurazione e gli stessi
seed; non sovrascrivono gli output interrotti.
Le ripetizioni `_02` hanno completato entrambe 120.000 interazioni e 9.900
aggiornamenti. Durante il training TCC sono stati registrati sette episodi
terminati per fallimento fisico, picco massimo alle dita 1,404 N; durante il
training sparso non è terminato alcun episodio. I flag di progresso campionati
ogni dieci step sono tutti assenti in entrambi i run, ma non coprono i
transitori e gli stati terminali. Questo differisce dal precedente run TCC di
sviluppo con lo stesso seed di training, senza episodi terminati: la causa non
è isolata e può includere variabilità di simulazione o della concorrenza. Le
valutazioni fisiche sul seed 98507 sono in processi freschi. La prova TCC è
completa: 12/12 successi, zero fallimenti e timeout, come la BC sugli stessi
12 reset. Durata mediana TCC 65,075 s contro 65,2 s BC; errore mediano del
foro 0,01189 mm contro 0,01051 mm; picco massimo alle dita 0,5852 N contro
0,5859 N. Interventi del guard di rilascio supportato 10.876 contro 1.415 BC;
interlock di rilascio 922 contro 0 BC. I contatori e le differenze su un solo
seed non provano safety o un vantaggio della reward. Reset identico al primo
tentativo; hash di training e report verificati. La BC resta in funzione e
rimangono i sette fallimenti fisici durante il training. Report e confronto:
`irl_holdout_98507_anchored_tcc_20261204_02/fresh_evaluation/`.
Il controllo sparso `_02` è anch'esso completo sugli stessi reset: 4/12
successi, otto timeout, nessun fallimento fisico in valutazione, contro 12/12
TCC e 12/12 BC. Per coppia il controllo sparso ottiene 2/4 L5→R2, 0/4 L6→R1,
2/4 L4→R3; TCC e BC ottengono 4/4 per ciascuna. Durata mediana sparsa 180 s
(timeout censurati), errore mediano 23,636 mm e picco massimo alle dita
0,773 N; interventi guard di rilascio supportato 6.711, interlock 116.011 e
load relief 14. Reset identico al primo tentativo e hash di training e report
verificati. Report e confronto:
`irl_holdout_98507_anchored_sparse_20261204_02/fresh_evaluation/`.

Questo è un primo segnale favorevole al potenziale TCC rispetto al controllo
sparso con gli stessi bonus terminali e il medesimo budget RL, non prova un
vantaggio rispetto alla BC né una conclusione generale: un solo seed di test,
un seed di training per variante e training TCC con sette fallimenti fisici.
I casi sono abbinati, ma i due training hanno prodotto storie di esplorazione
diverse e la riproducibilità fra run non è dimostrata. I dati non dimostrano
che la reward sia sicura o che funzioni con dati reali o task nuovi.

## Budget offline sul test fisso 98507

Con i parametri del filtro invariati, sono state valutate tre selezioni/semi
per ciascun budget di 2, 3, 5 e 8 dimostrazioni riuscite **per destinazione**,
tenendo fissi gli stessi 12 episodi del seed 98507. In tutte le 12 combinazioni
il potenziale aumenta dall'inizio alla prima presa in 12/12 episodi. La
confidenza media di supporto sulle tre ripetizioni è rispettivamente circa
0,823 / 0,891 / 0,949 / 0,965; i maggiori cali medi campionati sono circa
0,387 / 0,446 / 0,452 / 0,431. Non si può stimare un minimo di dimostrazioni:
il test contiene soli successi, i campioni sono al massimo 256 per episodio,
il potenziale è un proxy e non sono state valutate policy RL per ogni budget.
Le ripetizioni cambiano sia la selezione delle demo sia il seed dell'encoder.
Report e sorgenti: `irl_budget_98507_20261204_01/`; il report per 3 demo e
seed 98801 è `irl_holdout_98507_reward_20261204_01/report.json`. Il test è
stato esaminato in queste analisi e non è più vergine per future scelte.

## Video frontale dell'actor TCC

Lo smoke grafico `irl_video_graphics_smoke_20261204_01/` non ha prodotto un
video: Isaac ha segnalato che il renderer RTX non poteva essere creato ed è
rimasto bloccato all'inizializzazione della simulazione; lo smoke a otto step
è stato interrotto. Verifica del 4 dicembre: modulo kernel NVIDIA 580.196.07,
librerie grafiche installate 580.196.11; `nvidia-smi` segnala mismatch NVML,
`vulkaninfo --summary` elenca Intel e llvmpipe ma non NVIDIA. CUDA numerico era
disponibile. Non sono stati modificati driver, moduli o sistema. È necessaria
la risoluzione dell'incompatibilità grafica prima di produrre il vero video.
La verifica successiva ha trovato `modinfo -F version nvidia` 580.196.11 e
DKMS 580.196.11 installato anche per il kernel in uso 6.8.0-149-generic,
mentre `/proc/driver/nvidia/version` riporta ancora il modulo caricato
580.196.07. Secure Boot risulta disattivato. Un riavvio può caricare il modulo
già installato; prima è necessario salvare il lavoro delle sessioni aperte.
Dopo il riavvio verificare `nvidia-smi`, `cat /proc/driver/nvidia/version` e
`vulkaninfo --summary`, poi ripetere uno smoke della camera prima del training.
Il 4 dicembre, dopo riavvio effettuato dall'utente, il modulo caricato e le
librerie sono entrambi 580.196.11; `nvidia-smi` funziona e Vulkan enumera la
RTX 6000 Ada. Lo smoke `irl_video_graphics_smoke_20261204_02/` ha registrato
due frame per otto step, 0,08 s, verificati con decodifica integrale e report;
ispezione visiva del primo frame: board e due PSM visibili dalla vista frontale.
È una prova tecnica BC, non un episodio TCC e non una valutazione di successo.
Il tentativo `irl_video_tcc_20261204_01/` è stato interrotto prima di produrre report o video; la cartella è conservata. Il successivo tentativo di avvio in background non è rimasto attivo. Il nuovo training in `irl_video_tcc_20261204_03/` ha completato 120.000 interazioni e 9.900 aggiornamenti; l'actor è stato trasferito in memoria a una nuova istanza con camera.

Il video `irl_video_tcc_20261204_03/fresh_evaluation/runtime/inference_front.mp4`
mostra l'episodio completo L5→R2, seed 98507, concluso con successo in 6.493
step, senza fallimento né timeout. Il report registra errore del foro finale
0,0609 mm e picco alle dita 0,553 N; sono presenti assistenza alla presa e
guida di posizionamento. Il video 1280×720 a 25 fps contiene 1.623 frame,
dura 64,92 s contro 64,93 s simulati ed è stato decodificato interamente;
inizio, passaggio e fine sono stati ispezionati visivamente. SHA256 video:
`cafe3d77726c351d2733c73517bbaa27dcd42b2165c73a12687ab0b7ca0b01d1`.
Il report fisico è `fresh_evaluation/rl_probe.json`, il collegamento tra hash
del video, actor trasferito e report è `video_metadata.json`. Il training ha
richiesto 915 s e la valutazione con rendering 573 s circa. Non è stato
conservato un checkpoint: l'hash identifica il payload trasferito, non un file
di pesi disponibile. Questo è un episodio illustrativo della policy ibrida,
non una prova di generalizzazione o sicurezza. Il comando SSH è nel README.

`irl_collect_video_baseline.py` raccoglie un episodio BC completo a un ambiente
per verificare i reset del video; la raccolta seed 98507 in
`irl_video_baseline_20261204_01/` è completa e validata: L5→R2, successo,
6.379 transizioni, picco simulato alle dita 0,543 N, senza teacher. È una
baseline BC e non dimostra l'esito della policy TCC. Il launcher RL supporta la baseline
separata `--video-baseline-dataset` e `--video-baseline-report`: dopo il
training passa l'actor in memoria a un processo Isaac nuovo con camera frontale
e un solo ambiente. `irl_video_verification.py` decodifica l'intero MP4,
controlla numero di frame e durata rispetto al report fisico e registra hash
del video e dell'actor. Il test con video sintetico verifica la lettura e
rifiuta un video più corto. Il flusso completo con camera Isaac e un episodio
positivo TCC sono stati verificati nel run `_03` descritto sopra. Nessun checkpoint viene conservato. Se si
conservano pesi, restano obbligatori video, report, SHA256 e README secondo
AGENTS.md. Un video BC o ricostruito non deve essere presentato come inferenza
della policy TCC.

Il preflight `irl_video_preflight_20261204_01/` ha verificato il dataset BC a
un episodio, l'hash del report, policy e scena coerenti e seed disgiunti dal
train; non ha aperto la camera o eseguito il video. Una volta ripristinata la
grafica NVIDIA, il comando seguente riaddestra l'actor e prova a registrare
l'episodio sulla baseline BC a un ambiente. Usare un percorso nuovo ogni volta;
leggere `video_metadata.json` e il report per sapere se l'episodio è riuscito.
Il risultato dipende dalla simulazione e un video positivo non è garantito.

```bash
/home/francesco/miniconda3/envs/PegTransfer/bin/python -u \
  tools/peg_grasp_v2/irl_diagnostic_experiment.py \
  --train-datasets logs/grasp_v2/irl_full_batches_20261203_01/trajectories_seed98201.h5 \
                   logs/grasp_v2/irl_full_batches_20261203_01/trajectories_seed98202.h5 \
  --baseline-dataset logs/grasp_v2/irl_fresh_holdout_20261204_01/trajectories_seed98507.h5 \
  --baseline-report logs/grasp_v2/irl_fresh_holdout_20261204_01/eval_seed98507/evaluation.json \
  --output logs/grasp_v2/irl_video_tcc_NUOVO \
  --interactions 120000 --train-seed 98801 --reward-seed 98801 \
  --budget-per-goal 3 --tcc-updates 500 --reward-mode relational_potential \
  --gamma 0.9995 --support-scale 0.5 --neighbor-temperature 0.1 \
  --residual-scale 0.05 --residual-zero-init --actor-warmup \
  --learning-starts 1200 --entropy-coef 0.0001 --bc-anchor-coef 100 \
  --fresh-evaluation \
  --video-baseline-dataset logs/grasp_v2/irl_video_baseline_20261204_01/trajectory.h5 \
  --video-baseline-report logs/grasp_v2/irl_video_baseline_20261204_01/evaluation/evaluation.json
```

Per ripetere la prova a istanza fresca, scegliere una cartella di output nuova:

```bash
/home/francesco/miniconda3/envs/PegTransfer/bin/python -u \
  tools/peg_grasp_v2/irl_diagnostic_experiment.py \
  --train-datasets logs/grasp_v2/irl_full_batches_20261203_01/trajectories_seed98201.h5 \
                   logs/grasp_v2/irl_full_batches_20261203_01/trajectories_seed98202.h5 \
  --baseline-dataset logs/grasp_v2/irl_full_batches_20261203_01/trajectories_seed98203.h5 \
  --baseline-report logs/grasp_v2/irl_full_batches_20261203_01/eval_seed98203/evaluation.json \
  --output logs/grasp_v2/irl_dev_actor_warmup_fresh_NUOVO \
  --interactions 120000 --train-seed 98801 --reward-seed 98801 \
  --budget-per-goal 3 --tcc-updates 500 --reward-mode relational_potential \
  --gamma 0.9995 --support-scale 0.5 --neighbor-temperature 0.1 \
  --residual-scale 0.05 --residual-zero-init --actor-warmup \
  --learning-starts 1200 --entropy-coef 0.0001 \
  --evaluation-reset-retries 2 --fresh-evaluation
```

Per ripetere il controllo sparso usare un percorso di output nuovo. Il launcher
verifica hash e condizioni iniziali, archivia gli script usati e non salva
checkpoint:

```bash
/home/francesco/miniconda3/envs/PegTransfer/bin/python -u \
  tools/peg_grasp_v2/irl_diagnostic_experiment.py \
  --train-datasets logs/grasp_v2/irl_full_batches_20261203_01/trajectories_seed98201.h5 \
                   logs/grasp_v2/irl_full_batches_20261203_01/trajectories_seed98202.h5 \
  --baseline-dataset logs/grasp_v2/irl_full_batches_20261203_01/trajectories_seed98203.h5 \
  --baseline-report logs/grasp_v2/irl_full_batches_20261203_01/eval_seed98203/evaluation.json \
  --output logs/grasp_v2/irl_diagnostic_sparse_NUOVO \
  --interactions 120000 --train-seed 98801 --reward-mode sparse --gamma 0.99
```
