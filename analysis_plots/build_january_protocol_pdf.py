#!/usr/bin/env python3
"""Generate a crisp, printable 1-page A4 PDF protocol for the January Expert Surgeon dVRK Recording Session.

Output: analysis_plots/dvrk_expert_recording_protocol_jan2027.pdf
"""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
AUDIT_JSON = ROOT / 'analysis_plots/board_centering_ik_audit.json'
OUT_HTML = ROOT / 'analysis_plots/dvrk_expert_recording_protocol_jan2027.html'
OUT_PDF = ROOT / 'analysis_plots/dvrk_expert_recording_protocol_jan2027.pdf'


def main():
    audit = json.loads(AUDIT_JSON.read_text()) if AUDIT_JSON.exists() else {}
    rec_dx = audit.get('recommended_shift_mm', -15)
    rec_mrg = audit.get('recommended_min_margin_pct', 3.7)

    html = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8" />
<title>Protocollo Registrazione Chirurgo Esperto dVRK — Gennaio 2027</title>
<style>
  @page {{ size: A4; margin: 11mm 12mm 10mm 12mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "DejaVu Sans", sans-serif;
    color: #0F172A; font-size: 8.6pt; line-height: 1.36; margin: 0;
  }}
  .hdr {{
    display: flex; justify-content: space-between; align-items: flex-end;
    border-bottom: 2.2px solid #0284C7; padding-bottom: 6px; margin-bottom: 9px;
  }}
  .hdr h1 {{ font-size: 14.5pt; margin: 0; color: #0F172A; letter-spacing: -0.2px; }}
  .hdr .sub {{ font-size: 8.4pt; color: #475569; margin-top: 2px; }}
  .badge {{
    background: #E0F2FE; color: #0369A1; border: 1px solid #7DD3FC;
    padding: 3px 8px; border-radius: 5px; font-weight: 700; font-size: 7.8pt;
  }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin-bottom: 8px; }}
  .card {{
    background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 6px; padding: 7px 9px;
  }}
  .card h2 {{
    font-size: 9.2pt; margin: 0 0 4px 0; color: #0369A1;
    border-bottom: 1px solid #E2E8F0; padding-bottom: 2px; text-transform: uppercase; letter-spacing: 0.3px;
  }}
  ul {{ margin: 3px 0 0 0; padding-left: 15px; }}
  li {{ margin-bottom: 2.5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.1pt; margin-top: 3px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 3.5px 5px; text-align: left; }}
  th {{ background: #E2E8F0; font-weight: 700; color: #0F172A; }}
  .chk {{ display: inline-block; width: 10px; height: 10px; border: 1.2px solid #334155; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }}
  .callout {{
    background: #ECFDF5; border-left: 3.5px solid #059669; padding: 6px 9px;
    border-radius: 0 5px 5px 0; margin-bottom: 8px; font-size: 8.3pt;
  }}
  .codebox {{
    background: #0F172A; color: #E2E8F0; font-family: "DejaVu Sans Mono", monospace;
    font-size: 7.3pt; padding: 6px 8px; border-radius: 5px; white-space: pre-wrap; line-height: 1.35;
  }}
  .foot {{
    margin-top: 7px; font-size: 7.4pt; color: #64748B; display: flex; justify-content: space-between;
    border-top: 1px solid #E2E8F0; padding-top: 4px;
  }}
</style>
</head>
<body>
  <div class="hdr">
    <div>
      <h1>Protocollo Sessione dVRK — Chirurgo Esperto (FLS Peg Transfer)</h1>
      <div class="sub">Acquisizione dimostrazioni reali per Visual XIRL/TCC + Safe RL Fine-Tuning (Stage-3 v3.1 &amp; CBF-QP)</div>
    </div>
    <div class="badge">SCHEDA OPERATIVA 1 PAGINA · GENNAIO 2027</div>
  </div>

  <div class="callout">
    <strong>Esito Audit Cinematico Board (USD-IK su 12 pioli):</strong> Tutti i 12 pioli (<code>L1–L6, R1–R6</code>) raggiungono <strong>0.00 mm</strong> di errore IK.
    In posizione nominale (0 mm) i pioli remoti <code>R5/R6</code> toccano però il margine di giunto (0.0%).
    <strong>Consiglio setup Gennaio:</strong> centrare fisicamente la board di <strong>{rec_dx:+d} mm</strong> lungo X (senza alterare la distanza tra i pioli) per mantenere margine positivo su tutti i 12 pioli (<strong>min +{rec_mrg:.1f}%</strong> su PSM2, <strong>+18.4%</strong> su PSM1).
  </div>

  <div class="grid2">
    <div class="card">
      <h2>1. Piano Acquisizione Episodi (Tot. 25–30 min)</h2>
      <table>
        <thead><tr><th>Blocco</th><th>Coppie</th><th>N° Ep.</th><th>Scopo Pipeline</th></tr></thead>
        <tbody>
          <tr><td><strong>A. Core XIRL</strong></td><td><code>L5→R2, L6→R1, L4→R3</code></td><td><strong>12–15</strong></td><td>Allineamento Visual TCC + stile clinico</td></tr>
          <tr><td><strong>B. Cross-Pair</strong></td><td><code>L5→R1, L6→R2, L4→R2</code></td><td><strong>6–9</strong></td><td>Validazione generalizzazione zero-shot</td></tr>
          <tr><td><strong>C. Full-Board</strong></td><td><code>L1/L2/L3 → R4/R5/R6</code></td><td><strong>6</strong></td><td>Copertura workspace completo (12 pioli)</td></tr>
          <tr><td><strong>D. Sicurezza</strong></td><td>Ostacolo morbido al centro</td><td><strong>3–5</strong></td><td>Reference per Paper 2 (CBF-QP Shield)</td></tr>
        </tbody>
      </table>
      <p style="margin:4px 0 0 0; font-size:7.8pt; color:#475569;">
        <strong>Minimo indispensabile per XIRL:</strong> 8–10 episodi puliti del Blocco A (K=3 per coppia). Con 20+ episodi si ottiene anche distribuzione statistica per GEARS / Hung APMs / SPARC.
      </p>
    </div>

    <div class="card">
      <h2>2. Checklist Pre-Registrazione (ROS / dVRK)</h2>
      <ul style="list-style:none; padding-left:2px;">
        <li><span class="chk"></span><strong>Endoscopio (ECM):</strong> vista frontale stabile su tutta la board; fissare ECM prima del Blocco A (non zoomare durante la sessione).</li>
        <li><span class="chk"></span><strong>Illuminazione:</strong> luce costante, evitare riflessi diretti sui peg metallici/plastici e ombre della mano esterna.</li>
        <li><span class="chk"></span><strong>Topic ROSbag attivi (100 Hz):</strong> <code>/PSM1/measured_cp</code>, <code>/PSM1/jaw/measured_js</code>, <code>/PSM2/measured_cp</code>, <code>/PSM2/jaw/measured_js</code>, <code>/stereo/left/image_raw</code> (o mono ECM ≥ 25 fps).</li>
        <li><span class="chk"></span><strong>Regola episodi:</strong> 1 rosbag = 1 singolo trasferimento completo (partenza da posa home neutra → presa → passaggio bimanuale → rilascio pulito → ritiro 1 s).</li>
        <li><span class="chk"></span><strong>Qualità:</strong> scartare/marcare drop, urti sul piolo o uscite dal FOV (<code>OOV = 0%</code>).</li>
      </ul>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>3. Metriche Estratte Automaticamente (SafeSurg-Bench)</h2>
      <ul>
        <li><strong>Tempo &amp; Economia (FLS / JIGSAWS):</strong> durata (target &lt; 25 s), lunghezza percorso 3D, volume workspace (Convex Hull).</li>
        <li><strong>Fluidità (Balasubramanian):</strong> SPARC (target &gt; −180), LDLJ (log dimensionless jerk).</li>
        <li><strong>Coordinazione Bimanuale (GEARS / Hung):</strong> Bimanual Overlap Ratio (target 0.25–0.40) e distanza minima inter-tool.</li>
        <li><strong>Delicatezza (Abiri / King):</strong> Interaction Slowdown Ratio vicino al peg (target &lt; 0.75) + Force-Time Product in Isaac Sim.</li>
        <li><strong>Visibilità:</strong> Out-of-View Time (target rigoroso <strong>0.0%</strong>).</li>
      </ul>
    </div>

    <div class="card">
      <h2>4. Naming File &amp; Trasferimento NAS → Workstation</h2>
      <ul>
        <li>Salvare su NAS in cartella datata:<br/><code>/nas/dvrk_expert_jan2027/ep01_L5_R2.bag</code></li>
        <li>Compilare un file <code>session_notes.txt</code> con ID operatore (anonimizzato, es. <code>EXP01</code>), esperienza anni/casi, e eventuali note su episodi da escludere.</li>
        <li>Estrarre in NPZ sul PC workstation in:<br/><code>logs/dvrk_expert_extract_202701XX/episodio_XX.npz</code></li>
        <li>Non sovrascrivere mai <code>logs/dvrk_fisso_extract_20261104_02</code> (baseline pilota conservata per confronto <em>Pilot vs Expert</em>).</li>
      </ul>
    </div>
  </div>

  <div class="card" style="margin-bottom:6px;">
    <h2>5. Pipeline Automatica 1-Click Post-Sessione (Workstation RTX 6000 Ada)</h2>
    <div class="codebox">/home/francesco/miniconda3/envs/PegTransfer/bin/python tools/peg_grasp_v2/run_expert_january_pipeline.py \\
  --expert-dir logs/dvrk_expert_extract_202701XX \\
  --expert-label "Expert Surgeon (Jan 2027)" \\
  --output-dir logs/grasp_v2/expert_jan2027_ingestion</div>
    <p style="margin:4px 0 0 0; font-size:7.8pt; color:#334155;">
      Esegue automaticamente: <strong>(1)</strong> Quality Gate su tutti gli NPZ, <strong>(2)</strong> Profilo clinico unificato <code>SafeSurg-Bench</code>,
      <strong>(3)</strong> Grafico vettoriale <code>expert_vs_pilot_comparison.svg</code>, <strong>(4)</strong> Comandi pronti per ri-allenare Visual XIRL/TCC e Stage-3 v3.1.
    </p>
  </div>

  <div class="foot">
    <span>Progetto: Safe Surgical RL (dVRK / Isaac Sim) — Repo: <code>luigimuratore/PegTransfer</code></span>
    <span>Generato da <code>analysis_plots/build_january_protocol_pdf.py</code></span>
  </div>
</body>
</html>
"""
    OUT_HTML.write_text(html)
    subprocess.run([
        'google-chrome', '--headless', '--disable-gpu', '--no-sandbox',
        '--no-pdf-header-footer', f'--print-to-pdf={OUT_PDF}',
        f'file://{OUT_HTML.resolve()}',
    ], check=True)
    print('Saved PDF:', OUT_PDF)


if __name__ == '__main__':
    main()
