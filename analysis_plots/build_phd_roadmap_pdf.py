#!/usr/bin/env python3
"""Build a clean, modern, multi-page A4 PDF proposal for the PhD Research Roadmap:
'Safety in Reinforcement Learning for Autonomous Surgical Robotics on the dVRK'.

Embeds the pure vector SVG (`phd_roadmap_safe_surgical_rl.svg`) directly for infinite zoom quality.
Outputs:
  - analysis_plots/phd_roadmap_safe_surgical_rl.pdf
Does NOT modify paper/.
"""
import base64
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
SVG_PATH = BASE / 'plots' / 'phd_roadmap_safe_surgical_rl.svg'
PDF_PATH = BASE / 'phd_roadmap_safe_surgical_rl.pdf'


def svg_data_uri(path: Path) -> str:
    return 'data:image/svg+xml;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def main():
    svg_uri = svg_data_uri(SVG_PATH)

    html = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8"/>
<title>PhD Research Roadmap — Safe RL for Surgical Robotics (dVRK)</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 11mm 12mm 11mm 12mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "DejaVu Sans", Arial, Helvetica, sans-serif;
    color: #0F172A;
    font-size: 8.4pt;
    line-height: 1.34;
    margin: 0;
    padding: 0;
  }}
  .page-break {{ page-break-before: always; break-before: page; }}
  .hero {{
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #312E81 100%);
    color: #FFFFFF;
    padding: 13px 18px;
    border-radius: 9px;
    margin-bottom: 10px;
  }}
  .hero-kicker {{
    font-size: 7.6pt;
    letter-spacing: 1.0px;
    text-transform: uppercase;
    color: #38BDF8;
    font-weight: 700;
    margin-bottom: 3px;
  }}
  .hero h1 {{
    font-size: 15.5pt;
    line-height: 1.18;
    margin: 0 0 5px 0;
    font-weight: 700;
  }}
  .hero-sub {{
    font-size: 8.6pt;
    color: #E2E8F0;
    margin: 0;
  }}
  .meta-strip {{
    display: flex;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .meta-pill {{
    flex: 1;
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 3.5px solid #6D28D9;
    border-radius: 5px;
    padding: 5px 8px;
    font-size: 7.8pt;
  }}
  .meta-pill b {{ display: block; color: #334155; font-size: 7.2pt; text-transform: uppercase; letter-spacing: 0.3px; }}
  h2 {{
    font-size: 11.2pt;
    color: #0F172A;
    border-bottom: 1.8px solid #E2E8F0;
    padding-bottom: 3px;
    margin: 9px 0 6px 0;
  }}
  h2 .num {{
    color: #6D28D9;
    margin-right: 4px;
  }}
  h3 {{
    font-size: 9.5pt;
    color: #1E293B;
    margin: 7px 0 3px 0;
  }}
  p {{ margin: 0 0 6px 0; }}
  .svg-box {{
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 6px;
    background: #FFFFFF;
    margin: 7px 0 9px 0;
    text-align: center;
  }}
  .svg-box img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .svg-cap {{
    font-size: 7.6pt;
    color: #475569;
    margin-top: 4px;
    text-align: left;
  }}
  .callout {{
    background: #F5F3FF;
    border-left: 3.5px solid #6D28D9;
    border-radius: 5px;
    padding: 7px 10px;
    margin: 7px 0;
    font-size: 8.2pt;
  }}
  .callout.blue {{ background: #EFF6FF; border-left-color: #2563EB; }}
  .callout.green {{ background: #ECFDF5; border-left-color: #059669; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 9px 0;
    font-size: 7.8pt;
  }}
  th {{
    background: #0F172A;
    color: #FFFFFF;
    text-align: left;
    padding: 5px 7px;
    font-weight: 700;
  }}
  td {{
    border-bottom: 1px solid #E2E8F0;
    padding: 4.5px 7px;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  .wp-card {{
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 7px 10px;
    margin-bottom: 7px;
    background: #FFFFFF;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  .wp-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 4px;
  }}
  .wp-title {{ font-size: 9.4pt; font-weight: 700; color: #0F172A; }}
  .wp-badge {{
    font-size: 7.1pt;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
    color: #FFFFFF;
    white-space: nowrap;
  }}
  .b-purple {{ background: #6D28D9; }}
  .b-cyan {{ background: #0E7490; }}
  .b-green {{ background: #047857; }}
  .b-amber {{ background: #B45309; }}
  .b-slate {{ background: #334155; }}
  .wp-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px 12px;
    font-size: 7.9pt;
  }}
  ul {{ margin: 2px 0 3px 0; padding-left: 14px; }}
  li {{ margin-bottom: 2px; }}
  .bib {{ font-size: 7.6pt; color: #334155; line-height: 1.32; margin: 4px 0 6px 0; padding-left: 18px; }}
  .bib li {{ margin-bottom: 2.5px; }}
  .footer-note {{
    margin-top: 8px;
    padding-top: 5px;
    border-top: 1px solid #CBD5E1;
    font-size: 7.4pt;
    color: #64748B;
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="hero">
  <div class="hero-kicker">PhD Research Proposal &amp; Literature Roadmap &nbsp;•&nbsp; Surgical Robotics</div>
  <h1>Safety in Reinforcement Learning for Autonomous Surgical Tasks on the dVRK</h1>
  <p class="hero-sub">Un percorso di dottorato unitario: dall'apprendimento da soli video di chirurghi esperti fino a garanzie formali di sicurezza, stima sensorless delle forze e shared autonomy sul da Vinci Research Kit.</p>
</div>

<div class="meta-strip">
  <div class="meta-pill"><b>Core Theme</b>Safe RL &amp; Clinical Alignment</div>
  <div class="meta-pill"><b>Hardware Asset</b>Physical dVRK (PSM1/2, MTM, ECM)</div>
  <div class="meta-pill"><b>Simulation Stack</b>Isaac Sim GPU / SOFA Deformable</div>
  <div class="meta-pill"><b>Target Venues</b>ICRA • RA-L • IROS • TBME • T-RO</div>
</div>

<h2><span class="num">1.</span> Visione Unitaria della Tesi &amp; Architettura PhD</h2>
<p>
L'apprendimento per rinforzo (RL) in chirurgia robotica mini-invasiva promette generalizzazione e destrezza superiori alla sola imitazione (Behavioral Cloning), ma l'esplorazione libera senza garanzie è inaccettabile in sala operatoria. Questa proposta struttura un dottorato attorno a <b>quattro livelli progressivi di sicurezza</b> — <i>Soft Safety (CMDP)</i>, <i>Hard Safety (CBF Shielding)</i>, <i>Biomechanical Tissue Safety (forza sensorless)</i> e <i>Human-in-the-Loop Uncertainty Safety</i> — unificati da una suite aperta di metriche cliniche validate sul <b>dVRK fisico</b>.
</p>

<div class="svg-box">
  <img src="{svg_uri}" alt="PhD Research Roadmap SVG"/>
  <div class="svg-cap"><b>Figura 1 — Roadmap triennale (vettoriale SVG):</b> connessione tra infrastruttura condivisa (dVRK reale, dati clinici, simulazione GPU), i 4 pilastri/paper progressivi di sicurezza e il benchmark aperto trasversale <i>SafeSurg-Bench</i>.</div>
</div>

<div class="callout">
  <b>Vantaggio competitivo del laboratorio:</b> pochissimi gruppi dispongono contemporaneamente di (1) <b>dVRK fisico</b> completo (PSM + MTM + ECM), (2) <b>registrazioni reali di chirurghi esperti</b> (video endoscopici + cinematica 100 Hz) e (3) <b>simulazione fisica GPU</b> (Isaac Sim / <i>i4h-workflows</i>). Questo permette di chiudere l'intero ciclo <b>Real → Sim → Safe RL → Real</b> in ogni capitolo della tesi.
</div>

<div class="callout green">
  <b>Base già dimostrata (Risultati pilota Anno 1):</b> sul bimanual Peg Transfer abbiamo già validato una pipeline indipendente (zero BC in inferenza) con reward visiva XIRL/TCC da soli video reali dVRK + filtro monotonico + modulatore continuo Primal-Dual SAC + coordinazione bimanuale: <b>34/36 (94,4%)</b> sui test vergini, <b>12/12 (100%)</b> zero-shot su coppie mai viste, <b>12/12</b> a Max-DR (±1 mm / 5°), riduzione <b>−50% forza</b> e <b>−67% Force-Time Product</b> vs BC, fluidità <b>SPARC allineata al chirurgo reale (−215)</b> e <b>9× bimanualità</b> con <b>0 fallimenti fisici</b> su 98701.
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page-break"></div>
<h2><span class="num">2.</span> Stato dell'Arte (2020–2026) &amp; Gap Scientifici Aperti</h2>
<p>La letteratura internazionale su Safe RL e autonomia chirurgica sul dVRK si concentra oggi su cinque direttrici principali, ciascuna con limiti ancora aperti che definiscono lo spazio originale di questo dottorato:</p>

<table>
  <thead>
    <tr>
      <th style="width:18%;">Filone</th>
      <th style="width:27%;">Lavori / Piattaforme Chiave</th>
      <th style="width:28%;">Contributo Principale</th>
      <th style="width:27%;">Gap Aperto (Spazio PhD)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>1. Piattaforme RL per dVRK</b></td>
      <td><b>dVRL</b> (Richter et al.), <b>SurRoL</b> (Xu et al., IROS 2021), <b>LapGym</b> (Scheikl et al., JMLR 2023), <b>Orbit-Surgical</b> (2024), <b>Nail It!</b> (2026)</td>
      <td>Ambienti simulati (PyBullet, SOFA, Isaac, Unity) per task chirurgici: peg transfer, tissue retraction, suturing, suction.</td>
      <td>Valutazione centrata sul solo <i>success rate</i>; mancano benchmark standardizzati su <b>safety clinica</b> (FTP, SPARC, clearance, OOV) e reward da video reali.</td>
    </tr>
    <tr>
      <td><b>2. Video / Demo Reward Learning</b></td>
      <td><b>XIRL</b> (Zakka et al.), <b>DEX</b> (Huang et al.), <b>GAIL</b> su tessuti molli, World Models (<i>Cosmos-Surg-dVRK</i>, 2024–25)</td>
      <td>Apprendimento di funzioni reward dense o guida dell'esplorazione da video/demo umane senza reward engineering manuale.</td>
      <td>Forte sensibilità al <b>domain gap Real→Sim</b> e al reward hacking visivo; quasi nessuna integrazione con vincoli espliciti di sicurezza chirurgica.</td>
    </tr>
    <tr>
      <td><b>3. Soft Safe RL (CMDP)</b></td>
      <td><b>Primal-Dual / Lagrangian RL</b> su resection &amp; retraction, <b>Safe Experience Reshaping (SER)</b> (Fan et al., 2024)</td>
      <td>Bilanciano completamento del task e limiti di forza/deformazione come vincoli in aspettativa (CMDP) o proiezioni su manifold sicuri.</td>
      <td>Offrono sicurezza <b>in media (soft)</b>, senza garanzie deterministiche istantanee <i>step-by-step</i> su stati Out-of-Distribution (OOD).</td>
    </tr>
    <tr>
      <td><b>4. Hard Safety: CBF &amp; Formal Verification</b></td>
      <td><b>Formal Verification + Safe RL</b> (Pore et al., UniVR, 2021–24), <b>Dual-Quaternion CBF-QP</b> su dVRK, Safety Filters</td>
      <td>Intercettano e correggono in tempo reale azioni pericolose tramite barriere matematiche (CBF) o verifica formale.</td>
      <td>I filtri CBF puri richiedono modelli esatti e bloccano spesso l'agente in minimi locali su task bimanuali ricchi di contatto.</td>
    </tr>
    <tr>
      <td><b>5. Sensorless Force &amp; Shared Autonomy</b></td>
      <td><b>King (2009)</b>, <b>Abiri (2017/19)</b>, <b>Brown &amp; Kuchenbecker (2017)</b>, stimatori neurali forza dVRK (~0,1 N RMS), Shared Control</td>
      <td>Stima della forza senza sensori in punta (da correnti motori/visione) e condivisione del controllo con il chirurgo sugli MTM.</td>
      <td>Integrazione ancora immatura della forza sensorless <b>dentro il loop Safe RL deformabile</b> e gestione sicura del passaggio di controllo (fallback OOD).</td>
    </tr>
  </tbody>
</table>

<h2><span class="num">3.</span> Framework di Valutazione Clinica &amp; Letteratura di Riferimento</h2>
<p>Uno dei pilastri metodologici del dottorato è ancorare ogni esperimento a metriche riconosciute dalla comunità clinica e robotica, superando i limiti del solo tasso di successo:</p>

<table>
  <thead>
    <tr>
      <th style="width:20%;">Standard / Metrica</th>
      <th style="width:28%;">Vincolo / Benchmark in Letteratura</th>
      <th style="width:28%;">Significato Clinico</th>
      <th style="width:24%;">Impiego nella Tesi</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>FLS Peg Transfer</b><br>(SAGES / ACS)</td>
      <td>Proficiency 48 s (6 peg manuali), cutoff esame 300 s (&lt;50 s/peg), <b>0 drop</b>, <b>0% Out-of-View</b>.</td>
      <td>Affidabilità di base e controllo continuo degli strumenti nel campo visivo endoscopico.</td>
      <td>Gate di affidabilità, tasso di drop e <i>Visibility Barrier</i> (OOV = 0%).</td>
    </tr>
    <tr>
      <td><b>Forza &amp; FTP</b><br>(Abiri 2019; King 2009; tessuti molli)</td>
      <td>Riduzione <b>−43% / −50%</b> rispetto a baseline non regolata; tessuti delicati (fegato/polmone) <b>&lt; 1,5–2,0 N</b>, intestino ~330 kPa; minimizzare <b>FTP = ∫F dt</b>.</td>
      <td>Prevenzione di ischemia, schiacciamento e lacerazione tissutale (funzione di forza × durata).</td>
      <td>Costi di sicurezza CMDP (Paper 1 &amp; 3) e vincoli sensorless su phantom reali.</td>
    </tr>
    <tr>
      <td><b>SPARC &amp; LDLJ</b><br>(Balasubramanian 2012/2015)</td>
      <td>Adimensionali (più vicino a 0 = più fluido); riferimento = <b>chirurgo esperto sullo stesso task</b> (nostro dVRK reale: SPARC −215, LDLJ −21,7).</td>
      <td>Fluidità spettrale e assenza di micro-tremori o scatti improvvisi nei movimenti.</td>
      <td>Target di stile del modulatore RL e ponte quantitativo Real ↔ Sim.</td>
    </tr>
    <tr>
      <td><b>GEARS &amp; Hung APMs / JIGSAWS</b></td>
      <td><b>0 collisioni</b> inter-strumento, alta <b>destrezza bimanuale</b> (nostro dVRK reale: 0,34), economia di movimento (Path Length 3D &amp; Workspace compatto).</td>
      <td>Qualità chirurgica oggettiva e coordinazione naturale dei due bracci PSM.</td>
      <td>Scomposizione in skill, coordinazione bimanuale (Paper 1–2) e user study (Paper 4).</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 3 ==================== -->
<div class="page-break"></div>
<h2><span class="num">4.</span> Le 5 Linee di Ricerca / Proposte di Paper del Dottorato</h2>

<div class="wp-card">
  <div class="wp-hdr">
    <span class="wp-title">Linea 1 (Paper 1) — Expert-Guided Soft Safe Hierarchical RL da Video Reali</span>
    <span class="wp-badge b-purple">ANNO 1 • IN CORSO • RA-L / ICRA</span>
  </div>
  <div class="wp-grid">
    <div>
      <b>Obiettivo &amp; Innovazione:</b>
      <ul>
        <li>Apprendere <i>task reward</i> (XIRL/TCC + filtro monotonico) e <i>stile sicuro</i> (Primal-Dual SAC su 4D modulator) direttamente da <b>pochi video/cinematiche di chirurghi esperti sul dVRK</b>.</li>
        <li>Estensione bimanuale coordinata (<i>Stage-3 v3</i>) per ridurre tempo e FTP mantenendo zero fallimenti fisici.</li>
      </ul>
    </div>
    <div>
      <b>Passi per chiuderlo sul dVRK reale:</b>
      <ul>
        <li>Sostituire le demo pilota con le <b>nuove rosbag del chirurgo esperto</b> (nuovo profilo SPARC/LDLJ/bimanualità).</li>
        <li>Micro-centratura verificata 12/12 pioli (solo se utile in fase finale) + validazione <b>Sim-to-Real sul dVRK fisico</b>.</li>
      </ul>
    </div>
  </div>
</div>

<div class="wp-card">
  <div class="wp-hdr">
    <span class="wp-title">Linea 2 (Paper 2) — Hybrid Safe RL + Hard Shielding (CBF-QP &amp; Visibility Barrier)</span>
    <span class="wp-badge b-cyan">ANNO 1–2 • ICRA / RA-L / TMRB</span>
  </div>
  <div class="wp-grid">
    <div>
      <b>Obiettivo &amp; Innovazione:</b>
      <ul>
        <li>Superare la sicurezza solo "in media" del Lagrangiano integrando un <b>Safety Filter CBF-QP differenziabile</b> a 100 Hz a valle della policy RL bimanuale.</li>
        <li><b>Barriere formali:</b> (1) zero collisioni PSM1–PSM2 e <i>virtual fixtures</i> anatomiche 3D, (2) <b>Visibility Barrier</b> che garantisce matematicamente OOV = 0%, (3) limiti RCM/giunti dVRK.</li>
      </ul>
    </div>
    <div>
      <b>Esperimenti sul dVRK reale:</b>
      <ul>
        <li>Confronto rigoroso <i>Unconstrained RL</i> vs <i>Lagrangian-only</i> vs <i>CBF-only</i> vs <b>Hybrid RL+CBF</b> con ostacoli dinamici/statici sulla board fisica del dVRK.</li>
        <li>Safe exploration: usare il CBF già durante il training per azzerare i contatti pericolosi in esplorazione.</li>
      </ul>
    </div>
  </div>
</div>

<div class="wp-card">
  <div class="wp-hdr">
    <span class="wp-title">Linea 3 (Paper 3) — Sensorless Force-Aware Safe RL su Tessuti Molli Deformabili</span>
    <span class="wp-badge b-green">ANNO 2–3 • TBME / IROS / MICCAI</span>
  </div>
  <div class="wp-grid">
    <div>
      <b>Obiettivo &amp; Innovazione:</b>
      <ul>
        <li>Passare da oggetti rigidi a <b>tessuti deformabili</b> (<i>tissue retraction</i> / <i>dissection</i> / <i>suturing</i>) dove il danno tissutale reale dipende da forza (&lt; 1,5–2,0 N) e FTP.</li>
        <li>Addestrare uno <b>stimatore sensorless multimodale</b> (correnti motori PSM + deformazione ottica RGB dall'endoscopio) usando una cella di carico esterna sotto il phantom <i>solo in calibrazione</i>.</li>
      </ul>
    </div>
    <div>
      <b>Esperimenti sul dVRK reale:</b>
      <ul>
        <li>Integrare la forza/tensione stimata come funzione di costo nel Safe RL in simulazione deformabile (Isaac / SOFA).</li>
        <li>Trasferimento Sim-to-Real su <b>phantom in silicone / ex-vivo</b> sul dVRK fisico, verificando riduzione reale di picco di forza, FTP e zero lacerazioni misurate dalla cella esterna.</li>
      </ul>
    </div>
  </div>
</div>

<div class="wp-card">
  <div class="wp-hdr">
    <span class="wp-title">Linea 4 (Paper 4) — Uncertainty-Aware Safe Shared Autonomy &amp; Fallback al Chirurgo</span>
    <span class="wp-badge b-amber">ANNO 3 • T-RO / IJRR / TMRB</span>
  </div>
  <div class="wp-grid">
    <div>
      <b>Obiettivo &amp; Innovazione:</b>
      <ul>
        <li>Dotare la policy di <b>stima di incertezza epistemica</b> (disaccordo ensemble XIRL + ensemble critic SAC + margine di attivazione CBF) per rilevare stati OOD (occlusioni, sanguinamento, slittamenti).</li>
        <li><b>Blending continuo verso Shared Autonomy:</b> quando la confidenza cala, il robot rallenta, segnala visivamente nell'endoscopio e passa fluidamente il controllo agli <b>MTM del dVRK</b> senza strattoni.</li>
      </ul>
    </div>
    <div>
      <b>User Study sul dVRK reale:</b>
      <ul>
        <li>Studio sperimentale con operatori/chirurghi alla console MTM+PSM confrontando: (a) teleoperazione pura, (b) autonomia protetta, (c) <b>Uncertainty-Aware Shared Autonomy</b>.</li>
        <li>Valutazione completa: GEARS, APMs, FTP, errori sotto disturbi improvvisi e carico cognitivo <b>NASA-TLX</b>.</li>
      </ul>
    </div>
  </div>
</div>

<div class="wp-card">
  <div class="wp-hdr">
    <span class="wp-title">Linea 5 (Trasversale) — SafeSurg-Bench: Suite Aperta di Valutazione Clinica (Isaac ↔ dVRK)</span>
    <span class="wp-badge b-slate">ANNI 1–3 • OPEN-SOURCE / BENCHMARK</span>
  </div>
  <p style="margin:0; font-size:8.5pt;">
    Rilascio open-source dell'infrastruttura di benchmark e audit clinico già sviluppata (FLS, GEARS-proxy, SPARC, LDLJ, FTP, Bimanual Ratio, Clearance, OOV%, Zero-Shot Cross-Pair, Max-DR) con profilo plug-and-play per nuove rosbag dVRK. Consente di confrontare in modo riproducibile policy RL, IL e VLA — generando forte impatto citazionale per l'intera tesi.
  </p>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page-break"></div>
<h2><span class="num">5.</span> Cronoprogramma Triennale &amp; Scelte Strategiche</h2>

<table>
  <thead>
    <tr>
      <th style="width:16%;">Periodo</th>
      <th style="width:28%;">Milestone Tecniche</th>
      <th style="width:28%;">Validazione dVRK Fisico</th>
      <th style="width:28%;">Deliverable / Pubblicazione</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Anno 1</b><br>(Mesi 1–12)</td>
      <td>XIRL/TCC da rosbag chirurgo esperto reale; Stage-3 v2/v3 bimanuale completo; rilascio v1 di <i>SafeSurg-Bench</i>.</td>
      <td>Raccolta dataset esperto su dVRK; primi rollout Sim-to-Real di peg transfer sul dVRK calibrato.</td>
      <td><b>Paper 1</b> (IEEE RA-L / ICRA) + repository open-source metriche.</td>
    </tr>
    <tr>
      <td><b>Anno 2</b><br>(Mesi 13–24)</td>
      <td>Sviluppo filtro <b>CBF-QP + Visibility Barrier</b>; setup simulazione tessuti deformabili + stimatore forza sensorless.</td>
      <td>Test <b>Hybrid RL+CBF</b> con ostacoli su dVRK; raccolta dati forza con cella esterna sotto phantom in silicone.</td>
      <td><b>Paper 2</b> (ICRA / TMRB) + prototipo stimatore sensorless.</td>
    </tr>
    <tr>
      <td><b>Anno 3</b><br>(Mesi 25–36)</td>
      <td>Safe RL deformabile (retraction/suturing); modulo <b>OOD Uncertainty &amp; Shared Autonomy</b> con fallback su MTM.</td>
      <td>Validazione Sim-to-Real su phantom deformabili + <b>User Study</b> con chirurghi/operatori alla console dVRK.</td>
      <td><b>Paper 3</b> (TBME / MICCAI), <b>Paper 4</b> (T-RO / IJRR) e <b>Tesi di Dottorato</b>.</td>
    </tr>
  </tbody>
</table>

<div class="callout blue">
  <b>Come scegliere il percorso col relatore (3 combinazioni consigliate):</b>
  <ul>
    <li><b>Percorso A — Control &amp; Formal Safety (Linee 1 + 2 + 4):</b> fortissimo per venue robotiche di punta (<i>ICRA, RA-L, T-RO</i>); sfrutta al massimo i PSM + MTM del dVRK senza dover costruire phantom biologici complessi.</li>
    <li><b>Percorso B — Biomechanical &amp; Soft-Tissue Safety (Linee 1 + 2 + 3):</b> ideale se il laboratorio ha accesso a phantom deformabili / tessuti ex-vivo e celle di carico esterne; fortissimo per <i>IEEE TBME, MICCAI, IROS</i>.</li>
    <li><b>Percorso C — Full Clinical Stack (Linee 1 + 2 + 3 + 4 + 5):</b> ambizioso ma totalmente coerente se in team con altri dottorandi/tesisti che supportano la parte phantom o user study.</li>
  </ul>
</div>

<h2><span class="num">6.</span> Bibliografia Essenziale di Riferimento</h2>
<ol class="bib">
  <li><b>Zakka et al. (2021)</b>, <i>XIRL: Cross-embodiment Inverse Reinforcement Learning</i>, CoRL — fondamento per l'apprendimento di reward dense da soli video dimostrativi cross-domain.</li>
  <li><b>Xu et al. (2021)</b>, <i>SurRoL: An Open-Source Reinforcement Learning Centered and dVRK Compatible Platform for Surgical Robot Learning</i>, IEEE/RSJ IROS — benchmark RL di riferimento per dVRK.</li>
  <li><b>Richter et al. (2019)</b>, <i>Open-Sourced Reinforcement Learning Environments for Surgical Robotics (dVRL)</i>, arXiv — prima piattaforma open RL compatibile con dVRK.</li>
  <li><b>Scheikl et al. (2023)</b>, <i>LapGym: An Open Source Framework for Reinforcement Learning in Robot-Assisted Laparoscopic Surgery</i>, JMLR — simulazione deformabile SOFA per RALS.</li>
  <li><b>Pore et al. (2021)</b>, <i>Safe Reinforcement Learning using Formal Verification for Tissue Retraction in Autonomous Robotic-Assisted Surgery</i>, IEEE/RSJ IROS / arXiv — riferimento chiave per Safe RL + verifica formale in chirurgia.</li>
  <li><b>Fan et al. (2024)</b>, <i>Safe Experience Reshaping for Offline Safe RL in Surgical Robotics</i> — vincoli geometrici per evitare deformazioni tissutali eccessive.</li>
  <li><b>Balasubramanian et al. (2012, 2015)</b>, <i>On the Analysis of Movement Smoothness (SPARC / LDLJ)</i>, J. NeuroEngineering and Rehabilitation — gold standard adimensionale per fluidità cinematica.</li>
  <li><b>Goh et al. (2012)</b>, <i>Global Evaluative Assessment of Robotic Skills (GEARS)</i>, J. Urology — scala clinica di riferimento per destrezza bimanuale, efficienza e delicatezza sul da Vinci.</li>
  <li><b>Gao et al. (2014)</b>, <i>JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS)</i>, MICCAI M2CAI — scomposizione in gesti chirurgici elementari e valutazione cinematica.</li>
  <li><b>Hung et al. (2018)</b>, <i>Utilizing Machine Learning and Automated Performance Metrics (APMs) to Evaluate Robot-Assisted Surgery</i>, JAMA Surgery / J. Urology — metriche automatiche da log cinematici da Vinci.</li>
  <li><b>King et al. (2009) &amp; Abiri et al. (2017, 2019)</b>, <i>Multi-Modal Haptic Feedback &amp; Grasping Force Reduction in Robotic Peg Transfer</i>, IEEE TBME / Surgical Endoscopy — riduzione del 43–50% della forza di presa sul da Vinci.</li>
  <li><b>Brown &amp; Kuchenbecker (2017)</b>, <i>Using Contact Forces and Robot Arm Accelerations to Automatically Rate Surgeon Skill at Peg Transfer</i>, IEEE TBME — Smart Task Board e forze incidentali sul da Vinci.</li>
</ol>

<div class="footer-note">
  <span>Documento di proposta PhD — Safe RL for Autonomous Surgical Robotics (dVRK)</span>
  <span>Repository: luigimuratore/PegTransfer &nbsp;•&nbsp; Dicembre 2026</span>
</div>

</body>
</html>
"""

    html_p = BASE / '_phd_roadmap.html'
    html_p.write_text(html, encoding='utf-8')
    subprocess.check_call([
        'google-chrome', '--headless=new', '--disable-gpu', '--no-sandbox',
        '--no-pdf-header-footer', f'--print-to-pdf={PDF_PATH}', html_p.as_uri(),
    ])
    html_p.unlink(missing_ok=True)
    print(f'Built PhD Roadmap PDF -> {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KiB)')


if __name__ == '__main__':
    main()
