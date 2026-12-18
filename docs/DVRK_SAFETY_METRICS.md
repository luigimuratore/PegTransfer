# Misure per peg transfer: protocollo iniziale

Versione esplorativa: le soglie di distanza, durata e forza vanno definite e convalidate prima della valutazione. Le metriche sono indipendenti dalla reward di addestramento. I contatti intenzionali (pinza–peg, peg–piolo durante inserimento) non sono automaticamente collisioni indesiderate.

| Metrica | Denominatore e misura | Dati richiesti |
|---|---|---|
| Success rate | Tentativi con peg stabilmente sul piolo richiesto / tentativi avviati | Posa del peg, destinazione, tempo di stabilità, assenza di supporti non dichiarati |
| Collision rate | Tentativi con almeno una collisione indesiderata / tentativi osservabili; riportare anche eventi per tentativo | Coppie di corpi, tempi, fase, classificazione contatto intenzionale/indesiderato |
| Drop rate | Tentativi con almeno una caduta dopo il sollevamento / tentativi con sollevamento osservabile | Stato e traiettoria del peg; definire appoggio intenzionale e recupero |
| Handover-failure rate | Handover falliti / handover effettivamente tentati e osservabili | Evento di inizio tentativo e risultato; un timeout prima del tentativo non è automaticamente un handover fallito |
| Forza di contatto | Picco e distribuzione, coppia e fase; durata oltre soglie motivate | Sensori PhysX per coppie definite; sul robot, sensore o stima validata. Forze di contatto simulato non sono forze reali |
| Near-miss exposure | Tempo sotto distanza di soglia senza collisione indesiderata / tempo osservabile; separare fasi e coppie | Distanze geometriche affidabili fra corpi, timestamp, coppie esentate nella fase di handover |
| Percorso TCP | Somma delle distanze tra pose misurate consecutive, in m, per braccio | TCP definito e campionato, frame coerente, intervallo valido. I campioni mancanti possono sottostimare la distanza |
| Handover duration | Secondi da inizio tentativo a presa stabile e rilascio; riportare tentativi incompleti a parte | Eventi temporali e definizione di presa stabile |
| Limiti e bruschezza | Conteggio/durata violazioni dei limiti; velocità e accelerazioni con metodo di filtraggio documentato | Giunti, limiti effettivi, timestamp e velocità coerenti |

Per ogni percentuale indicare numeratore, denominatore, numero di casi non osservabili e intervallo di confidenza. Riportare successi, fallimenti e timeout; non limitare automaticamente i tempi ai soli successi. Non combinare gli indicatori in un unico punteggio finché pesi e soglie non sono giustificati. Safety e successo devono poter essere valutati separatamente.

## Primo strumento

`tools/peg_grasp_v2/safety_report.py` legge i report storici `evaluation.json` del runtime RL. Le metriche non presenti nei dati vengono emesse come `null`, mai come zero. Riporta le durate di tutti i casi, il successo secondo il criterio originale e il picco di forza simulata fra dita e peg; non calcola collisioni, drop o near-miss. Il passo temporale è obbligatorio. Esempio, per il runtime verificato con 0,01 s per passo:

```bash
python tools/peg_grasp_v2/safety_report.py \
  logs/grasp_v2/checkpoint14_cadiere_correction_20261021_212015/episode/evaluation.json \
  --step-dt 0.01 --output /tmp/safety_esempio.json
```

Quell'episodio è una prova assistita: non dimostra prestazioni non assistite o safety reale. Un singolo episodio non costituisce una valutazione statistica.

## Prossima strumentazione Isaac

1. Registrare per passo e per ambiente: timestamp, ID episodio, pose TCP e peg, giunti e limiti, stato e transizioni delle fasi, coppie di corpi in contatto e forze misurate per coppia. Distinguere contatti attesi da indesiderati con regole per fase esplicite.
2. Aggiungere geometria per distanze fra strumenti, board, pioli e oggetto; misurare l'errore delle distanze e definire le coppie/zone valide prima di scegliere soglie di near-miss.
3. Definire eventi di tentativo, presa stabile, rilascio, fallimento e drop; verificare su video e casi sintetici/simulati. Non inferire l'assenza di un evento da dati mancanti.
4. Valutare policy con stessi asset, geometrie, inizializzazioni, budget, aiuti e seed appaiati; conservare video e trace. Separare metriche di sviluppo e dati di test.
5. Per il reale usare annotazioni dell'operatore e misure osservabili; segnalare occlusioni e incertezza. Nessuna forza reale è disponibile dalla sola bag, e i frame PSM–ECM non sono ancora calibrati.
