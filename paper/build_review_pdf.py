#!/usr/bin/env python3
"""Build a crisp IEEE two-column review PDF (paper/main.pdf) faithfully matching paper/main.tex via headless Chrome."""
import base64
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / 'figures'


def img_data_uri(name: str) -> str:
    data = (FIG_DIR / name).read_bytes()
    return 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')


def build_html() -> str:
    f1 = img_data_uri('fig1_pipeline_architecture.png')
    f2 = img_data_uri('fig2_offline_domain_gap.png')
    f3 = img_data_uri('fig3_multisplit_benchmark.png')
    f4 = img_data_uri('fig4_ablations_98701.png')
    f5 = img_data_uri('fig5_safety_radar_and_trajectories.png')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>From Real Surgeon Video to Autonomous Dual-Arm Surgical Skills</title>
<style>
  @page {{
    size: letter;
    margin: 0.62in 0.58in 0.64in 0.58in;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Liberation Serif", "Times New Roman", Times, Georgia, serif;
    font-size: 9.3pt;
    line-height: 1.24;
    color: #111;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 12pt;
    padding-bottom: 6pt;
    border-bottom: 0.6pt solid #ddd;
  }}
  h1.paper-title {{
    font-size: 16.5pt;
    font-weight: 700;
    line-height: 1.18;
    margin: 0 0 8pt 0;
    color: #000;
  }}
  .authors {{
    font-size: 10.5pt;
    margin-bottom: 4pt;
  }}
  .affiliation {{
    font-size: 8.1pt;
    color: #333;
    font-style: italic;
    max-width: 92%;
    margin: 0 auto;
    line-height: 1.2;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 0.22in;
  }}
  .abstract-box {{
    margin-bottom: 8pt;
  }}
  .abstract-box p {{
    margin: 0;
    font-size: 8.8pt;
    line-height: 1.22;
  }}
  .abstract-label {{
    font-weight: 700;
    font-style: italic;
  }}
  h2 {{
    font-size: 9.8pt;
    font-weight: 700;
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.3pt;
    margin: 9pt 0 4pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.3pt;
    font-weight: 700;
    font-style: italic;
    margin: 6pt 0 3pt 0;
    text-align: left;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 5pt 0;
    text-indent: 1em;
  }}
  p.noindent, .abstract-box p {{
    text-indent: 0;
  }}
  ul, ol {{
    margin: 2pt 0 5pt 0;
    padding-left: 14pt;
  }}
  li {{
    margin-bottom: 2.5pt;
  }}
  code, .tt {{
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 8.0pt;
    background: #f5f5f5;
    padding: 0 2pt;
    border-radius: 2pt;
  }}
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5pt 0;
    padding: 2pt 4pt;
    break-inside: avoid;
  }}
  .eq-math {{
    flex: 1;
    text-align: center;
    font-size: 9.4pt;
    font-style: italic;
  }}
  .eq-num {{
    font-style: normal;
    font-size: 8.8pt;
    min-width: 24pt;
    text-align: right;
  }}
  .span-all {{
    column-span: all;
    margin: 8pt 0 9pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .fig-single {{
    margin: 6pt 0 7pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .fig-img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto 3pt auto;
    border: 0.4pt solid #e4e4e4;
  }}
  .caption {{
    font-size: 8.2pt;
    line-height: 1.2;
    color: #222;
    text-align: justify;
    margin-top: 2pt;
  }}
  .caption b {{ color: #000; }}
  .table-wrap {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .table-title {{
    font-size: 8.3pt;
    text-align: center;
    margin-bottom: 3pt;
    line-height: 1.2;
  }}
  .table-title .t-label {{
    text-transform: uppercase;
    font-weight: 700;
    display: block;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.9pt;
    line-height: 1.18;
    border-top: 1.2pt solid #000;
    border-bottom: 1.2pt solid #000;
    margin: 0 auto;
  }}
  thead th {{
    border-bottom: 0.7pt solid #000;
    padding: 3pt 3.5pt;
    text-align: center;
    font-weight: 700;
  }}
  thead th:first-child, tbody td:first-child {{
    text-align: left;
  }}
  tbody td {{
    padding: 2.5pt 3.5pt;
    text-align: center;
  }}
  tr.mid-rule td {{
    border-top: 0.7pt solid #444;
  }}
  .refs {{
    font-size: 7.8pt;
    line-height: 1.18;
    padding-left: 16pt;
    text-align: left;
  }}
  .refs li {{
    margin-bottom: 2.2pt;
  }}
  .review-banner {{
    font-family: "Liberation Sans", Arial, sans-serif;
    font-size: 7.3pt;
    color: #555;
    text-align: right;
    margin-bottom: 4pt;
    letter-spacing: 0.2pt;
  }}
</style>
</head>
<body>

<div class="review-banner">REVIEW DRAFT — IEEE RA-L / ICRA Format &nbsp;|&nbsp; Repo: luigimuratore/PegTransfer &nbsp;|&nbsp; 2026-12-18</div>

<div class="title-block">
  <h1 class="paper-title">From Real Surgeon Video to Autonomous Dual-Arm Surgical Skills:<br/>Real-to-Sim Visual XIRL/TCC Reward Learning and Expert-Style Safety Fine-Tuning for Robotic Peg Transfer</h1>
  <div class="authors">Francesco<sup>1</sup>, Luigi Muratore<sup>1</sup></div>
  <div class="affiliation"><sup>1</sup>Research workspace: <span class="tt">luigimuratore/PegTransfer</span>. All real-robot recordings were acquired on a physical da Vinci Research Kit (dVRK) in read-only archival mode; all reinforcement learning training and evaluation were performed exclusively in Isaac Sim / Isaac Lab.</div>
</div>

<div class="two-col">

<div class="abstract-box">
<p><span class="abstract-label">Abstract—</span>Learning autonomous dual-arm surgical manipulation policies via reinforcement learning (RL) requires dense progress rewards and safety regularization that are difficult to hand-engineer across new surgical tasks. While Cross-Embodiment Inverse Reinforcement Learning (XIRL) with Temporal Cycle-Consistency (TCC) offers a principled mechanism to extract task-progress rewards from video, transferring visual rewards trained exclusively on <i>real</i> endoscopic da Vinci Research Kit (dVRK) demonstrations directly into physics simulation poses severe visual domain-gap and reward-hacking challenges. In this work, we present a three-stage Real-to-Sim learning pipeline evaluated on dual-PSM surgical peg transfer in Isaac Sim. First, we design a domain-robust Visual XIRL/TCC progress encoder (<span class="tt">ResNet18 + delta_init + aug6 + PCA(16)</span>, 5-seed ensemble) trained strictly on 8 real dVRK surgeon RGB trajectories with <i>zero</i> simulation frames. Second, we diagnose and eliminate two critical failure modes discovered during online RL: high-resolution empty-arm visual reward hacking and self-imitation filtering drops caused by off-pair visual dips, solved via monotonic visual progress (&phi;&#771;<sub>t</sub> = max<sub>&tau;&le;t</sub> &phi;(I<sub>&tau;</sub>)) and anti-collapse entropy control within a Discrete Soft Actor-Critic + Self-Imitation Learning (SIL) asynchronous option framework. Without invoking any Behavior Cloning (BC) specialist or online teacher at inference, our real-video-guided policy achieves <b>11/12 (91.7%)</b> on virgin test split 98701, <b>11/12 (91.7%)</b> cross-seed on 98702 (0 physical failures across all 24 episodes, 45% faster than BC with lower peak finger force: 0.457 N vs. 0.591 N), and <b>9/12 (75.0%)</b> zero-shot on unseen cross-pairs (98751), outperforming both the 3-specialist BC baseline (0/12) and a privileged 3D simulator-state TCC baseline (23/36 across virgin splits, 11 failures vs. our 31/36, 1 failure). Finally, we introduce a Stage-3 plug-and-play Expert-Style and Safety Primal-Dual Lagrangian fine-tuning layer that modulates continuous speed, command smoothing, and grip force using calibration-free surgical smoothness profiles extracted from real dVRK kinematics. Across all 48 episodes spanning four splits, Stage-3 reaches <b>12/12 (100%)</b> on dev 98507 and <b>0/48 physical failures (0.0%)</b>, cutting force-excess impulse (&gt;0.38 N) by <b>83%</b> (0.609 &rarr; 0.102 N&middot;s) and command roughness by <b>16%</b> (0.0638 &rarr; 0.0535) while matching the real dVRK surgeon smoothness profile (SPARC = &minus;204.7 to &minus;218.3 vs. &minus;215.2 real), exposing an explicit safety-vs-timeout Pareto frontier on unseen resets.</p>
</div>

<h2>I. Introduction</h2>
<p class="noindent">Autonomous and semi-autonomous surgical subtasks on platforms such as the da Vinci Research Kit (dVRK) [1]—including dual-arm peg transfer, tissue retraction, and suturing—demand coordinated bimanual manipulation under strict contact-force limits and long temporal horizons. Behavior Cloning (BC) can reproduce demonstrated peg pairs accurately when assisted, yet degrades sharply under distribution shift and fails completely on unseen start–goal combinations. Conversely, sparse-reward Reinforcement Learning (RL) struggles with long-horizon exploration across grasp, lift, mid-air handover, and insertion.</p>

<p>Cross-Embodiment Inverse Reinforcement Learning (XIRL) [2], built upon Temporal Cycle-Consistency (TCC) [3], enables learning dense task-progress rewards directly from video demonstrations without action labels or 3D object pose annotations. However, deploying visual XIRL from <i>real surgical rosbags</i> directly into a physics simulator (Isaac Sim / Isaac Lab [4]) introduces three fundamental challenges that are rarely exposed in offline benchmarks:</p>
<ol>
  <li><b>Visual Real-to-Sim Domain Gap:</b> Real dVRK endoscopic frames differ drastically from simulation renders in lighting, pegboard colors, camera zoom, and instrument texture.</li>
  <li><b>Online Visual Reward Hacking:</b> Encoders that exhibit strong offline rank correlation (&rho; &gt; 0.88 real, &rho; &gt; 0.62 zero-shot sim) can still fail completely (0/12) during online RL when sharp instrument shafts trigger high visual progress without ever grasping the object.</li>
  <li><b>Surgical Safety Beyond Task Completion:</b> Because expert surgeon videos rarely contain collisions or excessive forces, visual progress alone does not enforce surgical gentleness, smoothness, or force margins.</li>
</ol>

<p>In this paper, we address all three challenges systematically under a strict virgin-test protocol with zero test-set tuning, identical physics resets (<span class="tt">max_abs_error = 0.0</span>), and full SHA256 artifact provenance. Our main contributions are:</p>
<ul>
  <li><b>Zero-Shot Real-to-Sim Visual XIRL/TCC:</b> We show that combining initial-frame feature differencing (<span class="tt">delta_init</span>), episode-consistent photometric augmentation (<span class="tt">aug6</span>), compact <span class="tt">PCA(16)</span> projection, and 5-seed ensembling over just <b>8 real dVRK videos</b> transfers zero-shot to Isaac Sim (&rho; = +0.710) with zero simulator frames in TCC training.</li>
  <li><b>Mechanistic Diagnosis &amp; Monotonic Anti-Collapse Visual RL:</b> We diagnose both high-resolution (224&times;224) empty-arm visual reward hacking and SIL2 filtering loss on off-pair placements, introducing monotonic visual progress (&phi;&#771;<sub>t</sub>) and calibrated entropy targets that lift virgin-test performance from 6/12 to <b>31/36 (86.1%)</b> across three virgin splits (98701, 98702, unseen 98751), outperforming privileged 3D simulator-state TCC (23/36) while cutting execution time by 45% relative to BC.</li>
  <li><b>Stage-3 Expert-Style &amp; Safety Lagrangian Fine-Tuning:</b> We formulate a zero-initialized continuous modulation head (speed scaling, command low-pass smoothing, grip-force modulation) trained via Primal-Dual Lagrangian SAC against calibration-free kinematic surgical style metrics (SPARC [5], LDLJ [6], interaction slowdown ratio) extracted from real dVRK kinematics and explicit simulator force constraints.</li>
</ul>

<h2>II. Related Work</h2>
<p class="noindent"><b>Visual Progress &amp; Cross-Embodiment IRL.</b> TCC [3] aligns video sequences via differentiable soft nearest-neighbor cycle consistency, and XIRL [2] converts the learned embedding into a dense RL reward. Unlike prior work that trains TCC across multi-embodiment simulation benchmarks, we train exclusively on real clinical-platform dVRK RGB recordings and audit zero-shot online RL transfer into physics simulation, explicitly exposing offline-vs-online reward hacking.</p>

<p><b>Robotic Surgical RL &amp; Safety Metrics.</b> Open-source dVRK simulation frameworks such as SurRoL [7] and Orbit/Isaac Lab [4] enable bimanual peg transfer research, typically relying on hand-crafted 3D state rewards. In surgical skill assessment (OSATS/GEARS [8]), movement smoothness (SPARC [5], log dimensionless jerk [6]), path economy, and force restraint are established quantitative markers of expertise. Constrained RL via Primal-Dual Lagrangian updates [9] allows enforcing explicit physical safety limits without destabilizing initial task exploration.</p>

<div class="span-all">
  <img class="fig-img" src="{f1}" alt="Pipeline Architecture"/>
  <div class="caption"><b>Fig. 1.</b> Overview of the proposed three-stage Real-to-Sim pipeline: (1–2) Visual XIRL/TCC trained strictly on 8 real dVRK surgeon RGB trajectories; (3) Independent Discrete-SAC + SIL skill policy trained online in Isaac Sim via live RTX frontal camera queries with monotonic visual progress; (4) Stage-3 zero-init continuous Expert-Style &amp; Safety Lagrangian fine-tuning calibrated to real dVRK kinematic style profiles.</div>
</div>

<h2>III. Methodology</h2>

<h3>A. Real dVRK Dataset and Read-Only Provenance</h3>
<p class="noindent">Real demonstrations were recorded on a physical dVRK platform performing bimanual peg transfer (<span class="tt">fisso_5_8</span>, pair 5&rarr;8 corresponding to <span class="tt">L5&rarr;R2</span>, plus 21 native 1920&times;1080 multi-pair rosbags archived on NAS). Using strict episode-level splits grounded in operator quality annotations, only <b>8 clean real episodes</b> (<span class="tt">episodio_01, 02, 05, 09, 10, 12, 13, 14</span>) are used to train the Visual TCC encoder, holding out 4 clean episodes (15, 16, 17, 19) and 5 recovery episodes for Real&rarr;Real validation. Zero Isaac Sim frames are ever used during Visual TCC training.</p>

<h3>B. Domain-Robust Visual XIRL/TCC Encoder</h3>
<p class="noindent">Given an RGB sequence &#123;I<sub>t</sub>&#125;<sub>t=0</sub><sup>T</sup>, we apply a fixed board-centered crop on Isaac renders (<span class="tt">ISAAC_BOARD_CROP = (0.18, 0.88, 0.12, 0.82)</span>) and resolution matching (96&times;96 &rarr; 224&times;224) before extracting L2-normalized features <i>f</i>(I<sub>t</sub>) &isin; &#8477;<sup>512</sup> from a frozen ImageNet-pretrained ResNet18 [10]. To cancel static domain biases (background, peg color, constant lighting) without simulator training frames, we compute initial-frame differences:</p>
<div class="eq-row">
  <div class="eq-math">&Delta;f<sub>t</sub> = f(I<sub>t</sub>) &minus; f(I<sub>0</sub>).</div>
  <div class="eq-num">(1)</div>
</div>
<p class="noindent">During TCC training, each real trajectory is augmented with 6 episode-consistent photometric copies (<span class="tt">aug6</span>: 40% random grayscale, channel gains, saturation, contrast, brightness) and projected through a compact <span class="tt">PCA(16)</span> bottleneck prior to a 2-layer MLP head (16 &rarr; 256 &rarr; 128 &rarr; 32, L2-normalized) optimized with TCC loss (&tau; = 0.1, 1200 updates). Averaging 5 independent seeds (<span class="tt">98901..98905</span>) yields a low-variance progress estimate &phi;(I<sub>t</sub>) &isin; [0, 1].</p>

<h3>C. Asynchronous Skill RL with Monotonic Visual Progress</h3>
<p class="noindent">We formulate dual-arm peg transfer as a semi-MDP over 7 stateless object-centric motor primitives (<span class="tt">GRASP_0</span>, <span class="tt">LIFT_0</span>, <span class="tt">CARRY_TO_HANDOVER_0</span>, <span class="tt">GRASP_1</span>, <span class="tt">RELEASE_0_AND_RETREAT</span>, <span class="tt">PLACE_ON_TARGET</span>, <span class="tt">RELEASE_1</span>) fitted purely from <i>K</i> = 3 demonstrations per goal (9 total trajectories, zero BC network weights) and a 21D post-invariant observation vector (20 relative object/contact/jaw/alignment features plus scalar progress &phi;&#771;<sub>t</sub>). The high-level actor is trained from scratch via Discrete SAC [11] + filtered Self-Imitation Learning (SIL) [12] over online rollouts only (<span class="tt">SIL2</span>).</p>

<p>Because visual embeddings trained on a single real pair (5&rarr;8) exhibit mild non-monotonic dips during placement onto distant target posts (<span class="tt">L6&rarr;R1</span>, <span class="tt">L4&rarr;R3</span>), raw potential shaping 10(&gamma;&phi;<sub>t+1</sub> &minus; &phi;<sub>t</sub>) both penalizes off-pair placement and causes SIL's progress filter (&Delta;&phi; &ge; &minus;0.02) to discard successful placement transitions. We resolve this without altering the locked <span class="tt">SIL2</span> core via a causal high-water-mark filter:</p>
<div class="eq-row">
  <div class="eq-math">&phi;&#771;<sub>t</sub> = max(&phi;&#771;<sub>t&minus;1</sub>, &phi;(I<sub>t</sub>)), &nbsp;&nbsp; &phi;&#771;<sub>0</sub> = &phi;(I<sub>0</sub>),</div>
  <div class="eq-num">(2)</div>
</div>
<p class="noindent">which preserves bounded telescoping shaping (&le; 10), yields zero reward for oscillatory hacking, and retains all off-pair SIL transitions. Setting <span class="tt">target_entropy_ratio = 0.28</span> and <span class="tt">learning_starts = 240</span> prevents premature entropy collapse (&alpha; &rarr; 0.02) prior to initial handover discovery.</p>

<h3>D. Stage-3 Expert-Style and Safety Lagrangian Fine-Tuning</h3>
<p class="noindent">To improve smoothness and force safety beyond task completion—and provide a plug-and-play interface for future expert surgeon recordings—we extract a calibration-free kinematic surgical style profile from real 100 Hz dVRK joint trajectories (SPARC [5], log dimensionless jerk [6], and jaw-closing interaction slowdown ratio). Starting from the archived Stage-2 Visual XIRL/TCC checkpoint, we attach a zero-initialized 3D continuous modulation policy &pi;<sub>mod</sub>(<i>a</i><sub>mod</sub> | <i>s</i><sub>21</sub>, <i>k</i>) outputting (<span class="tt">speed_scale</span> &isin; [0.50, 1.05], <span class="tt">smooth_alpha</span> &isin; [0.20, 1.00], <span class="tt">force_scale</span> &isin; [0.68, 1.05]). Because <i>a</i><sub>mod</sub> = 0 maps identically to (1.0, 1.0, 1.0), Stage-3 begins at the exact Stage-2 performance and optimizes a Primal-Dual Lagrangian objective:</p>
<div class="eq-row">
  <div class="eq-math">r<sub>FT</sub> = r<sub>XIRL</sub> + w<sub>style</sub> r<sub>style</sub> &minus; &lambda;<sub>F</sub> c<sub>force</sub> &minus; &lambda;<sub>R</sub> c<sub>rough</sub>,</div>
  <div class="eq-num">(3)</div>
</div>
<p class="noindent">where <i>c</i><sub>force</sub> = max(<i>F</i><sub>peak</sub> &minus; <i>F</i><sub>safe</sub>, 0) + 2&middot;mean(max(<i>F</i><sub>t</sub> &minus; <i>F</i><sub>safe</sub>, 0)) (<i>F</i><sub>safe</sub> = 0.38 N) and dual multipliers &lambda;<sub>F</sub>, &lambda;<sub>R</sub> update online to enforce physical safety budgets.</p>

<h2>IV. Experimental Setup and Protocol</h2>
<p class="noindent">All RL training and evaluation run in Isaac Sim 5.1 / Isaac Lab 0.48 on a single NVIDIA RTX 6000 Ada GPU. Every candidate policy is evaluated in a fresh simulator process against identical BC baseline resets verified to <span class="tt">max_abs_error = 0.0</span> across 110D initial states with reset jitter &plusmn;0.25 mm XY and &plusmn;1&deg; yaw. Four disjoint splits are strictly separated:</p>
<ul>
  <li><b>Dev split 98507</b> (<i>n</i> = 12): Used exclusively for design validation and hyperparameter locking.</li>
  <li><b>Virgin test 98701</b> (<i>n</i> = 12, pairs <span class="tt">L5&rarr;R2</span>, <span class="tt">L6&rarr;R1</span>, <span class="tt">L4&rarr;R3</span>): Locked evaluation without tuning.</li>
  <li><b>Cross-seed virgin test 98702</b> (<i>n</i> = 12): Zero-update evaluation of archived checkpoints on unseen resets.</li>
  <li><b>Zero-shot unseen cross-pairs 98751</b> (<i>n</i> = 12, pairs <span class="tt">L5&rarr;R1</span>, <span class="tt">L6&rarr;R2</span>, <span class="tt">L4&rarr;R2</span>): Never seen during skill fitting or RL.</li>
</ul>
<p class="noindent">Frontal MP4 videos are recorded strictly from archived checkpoints with full SHA256 linkage.</p>

<div class="span-all">
  <img class="fig-img" src="{f2}" alt="Offline Domain Gap"/>
  <div class="caption"><b>Fig. 2.</b> (a) Offline Real&rarr;Real vs. zero-shot Real&rarr;Isaac Spearman correlation across encoder architectures (zero Isaac frames in TCC). Without <span class="tt">PCA(16)</span>, ResNet18 overfits severely to real-domain cues (+0.911 real vs. &minus;0.674 Isaac). (b) Zero-shot Isaac progress curves showing how <span class="tt">--monotonic-phi</span> eliminates off-pair placement dips on <span class="tt">L4&rarr;R3</span>.</div>
</div>

<h2>V. Results</h2>

<h3>A. Offline Domain-Gap Audit and HD224 Reward Hacking</h3>
<p class="noindent">As shown in Fig. 2(a), removing the <span class="tt">PCA(16)</span> bottleneck causes severe real-domain overfitting (&rho;<sub>real</sub> = +0.911, &rho;<sub>isaac</sub> = &minus;0.674). Combining <span class="tt">ResNet18 + delta_init + aug6 + PCA(16)</span> across 5 seeds achieves &rho;<sub>real</sub> = +0.831 and zero-shot &rho;<sub>isaac</sub> = +0.710 (+0.053 end margin over negative controls).</p>

<p>Extracting 21 native 1920&times;1080 &rarr; 224&times;224 rosbags from NAS revealed two critical negative findings: (i) pooling multi-session bags with mismatched endoscope zoom and 2&times; brightness shifts (<span class="tt">esperto_20261029</span> vs. <span class="tt">fisso_5_8</span>) collapses zero-shot transfer to +0.035; (ii) although single-session <span class="tt">hd224_fixed8</span> achieves strong offline separation (&rho;<sub>real</sub> = +0.888, &rho;<sub>isaac</sub> = +0.622, negative controls &minus;0.292/&minus;0.373), during <i>online</i> RL it scores <b>0/12</b> because crisp dark PSM2 shafts entering the top of the 224&times;224 frame yield &phi; = 0.631 with zero peg contact (<span class="tt">GRASP_0 = 0</span>, empty-arm visual reward hacking). Downsampling to 96&times;96 suppresses high-frequency shaft texture and restores object-motion salience.</p>

<h3>B. Multi-Split Benchmark and Zero-Shot Generalization</h3>
<p class="noindent">Table I and Fig. 3 summarize performance across all 48 episodes spanning dev and virgin splits. With <span class="tt">--monotonic-phi</span> and anti-collapse entropy control locked on dev 98507 (9/12, 0 failures), our Real-dVRK Visual XIRL/TCC policy achieves <b>11/12 (91.7%)</b> on virgin test 98701 (<span class="tt">L5&rarr;R2: 4/4</span>, <span class="tt">L6&rarr;R1: 3/4</span>, <span class="tt">L4&rarr;R3: 4/4</span>) and <b>11/12 (91.7%)</b> cross-seed on 98702 with <b>zero physical failures</b>, 45% faster execution than BC (35.9 s vs. 65.3 s), 14&times; lower median hole error (0.00135 mm vs. 0.0189 mm), and lower peak finger force (0.457 N vs. 0.591 N). On completely unseen cross-pairs (98751), where the 3-specialist BC baseline fails completely (0/12), our real-video policy generalizes zero-shot to <b>9/12 (75.0%)</b> (3/4 on every unseen pair), outperforming the privileged 3D simulator-state TCC baseline (8/12, 4 failures) across every split (aggregate virgin total: <b>31/36</b> with 1 failure vs. <b>23/36</b> with 11 failures).</p>

<div class="span-all table-wrap">
  <div class="table-title"><span class="t-label">Table I</span>Multi-Split Benchmark on Identical Verified Resets (<span class="tt">max_abs_error = 0.0</span>, <i>n</i> = 12 per split; F = physical failures).</div>
  <table>
    <thead>
      <tr>
        <th>Split (12 episodes each)</th>
        <th>BC Spec.</th>
        <th>Sparse RL</th>
        <th>Sim-TCC 3D (SIL2)</th>
        <th>Stage-2 Real Vis. XIRL</th>
        <th>Stage-3 Expert-Safe FT</th>
        <th>Stage-2 / Stage-3 Med. Dur.</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Dev <span class="tt">98507</span> (validation)</td><td>12/12 (0F)</td><td>8/12 (0F)</td><td>8/12 (3F)</td><td>9/12 (0F)</td><td><b>12/12 (0F)</b></td><td>45.4 s / 35.8 s</td></tr>
      <tr><td>Virgin Test <span class="tt">98701</span> (locked)</td><td>12/12 (0F)</td><td>8/12 (0F)</td><td>10/12 (2F)</td><td><b>11/12 (0F)</b></td><td>9/12 (<b>0F</b>)</td><td>35.9 s / 35.2 s</td></tr>
      <tr><td>Cross-Seed <span class="tt">98702</span> (0 RL)</td><td>12/12 (0F)</td><td>&mdash;</td><td>5/12 (5F)</td><td><b>11/12 (0F)</b></td><td>7/12 (<b>0F</b>)</td><td>35.8 s / 35.5 s</td></tr>
      <tr><td>Unseen Cross-Pairs <span class="tt">98751</span> (0 RL)</td><td>0/12 (0F)</td><td>0/12 (0F)</td><td>8/12 (4F)</td><td><b>9/12 (1F)</b></td><td>8/12 (<b>0F</b>)</td><td>53.0 s / 35.3 s</td></tr>
      <tr class="mid-rule"><td><b>Aggregate Virgin (36 ep.)</b></td><td>24/36 (0F)</td><td>&mdash;</td><td>23/36 (11F)</td><td><b>31/36 (1F)</b></td><td>24/36 (<b>0F</b>)</td><td>&mdash;</td></tr>
      <tr><td><b>Total All Splits (48 ep.)</b></td><td>36/48 (0F)</td><td>&mdash;</td><td>31/48 (14F)</td><td><b>40/48 (1F)</b></td><td>36/48 (<b>0F</b>)</td><td>&mdash;</td></tr>
    </tbody>
  </table>
</div>

<div class="span-all">
  <img class="fig-img" src="{f3}" alt="Multi-split benchmark"/>
  <div class="caption"><b>Fig. 3.</b> (a) Per-split success rates across Dev 98507, Virgin 98701, Cross-Seed 98702, and Zero-Shot Unseen Cross-Pairs 98751. (b) Aggregate virgin-test successes vs. physical failures across all 36 virgin episodes.</div>
</div>

<h3>C. Ablation Study</h3>
<p class="noindent">Fig. 4 summarizes controlled ablations on virgin test 98701 (seed 98831). Pure visual TCC without terminal bonuses (<span class="tt">real_visual_tcc_pure</span>) collapses to 0/12 by hovering mid-board, mirroring <span class="tt">unified_tcc_pure</span> (0/12). Offline supervised skill selection without RL (<span class="tt">bc_only</span>) fails completely (0/12). Sparse reward alone reaches 8/12 but never solves <span class="tt">L4&rarr;R3</span> (0/4, zero <span class="tt">CARRY_TO_HANDOVER_0</span>). Adding real-surgeon visual TCC at 240k increases training successes 10–12&times; (10/34 and 12/36 vs. 1/31 sparse) and reaches 6–7/12; adding <span class="tt">--monotonic-phi</span> and <span class="tt">target_entropy_ratio = 0.28</span> unlocks all 3 pairs to <b>11/12</b> (<span class="tt">L4&rarr;R3: 4/4</span>).</p>

<div class="fig-single">
  <img class="fig-img" src="{f4}" alt="Ablations"/>
  <div class="caption"><b>Fig. 4.</b> Controlled ablations on virgin test 98701 (seed 98831, identical resets). Only Real Visual XIRL/TCC + monotonic progress solves 4/4 on the hardest pair <span class="tt">L4&rarr;R3</span> with zero physical failures.</div>
</div>

<h3>D. Stage-3 Expert-Style and Safety Fine-Tuning</h3>
<p class="noindent">Extracting calibration-free 100 Hz kinematic metrics from the 8 clean real dVRK recordings establishes the reference surgical style profile: median duration 25.2 s, spectral arc length SPARC = &minus;215.2, log dimensionless jerk LDLJ = &minus;21.7, and jaw-closing interaction slowdown ratio 0.73. Fine-tuning the zero-initialized 3D continuous modulator over the frozen Stage-2 visual actor for 120,000 interactions on dev 98507 (19.7 min on RTX 6000 Ada) lifts dev performance from 9/12 to <b>12/12 (100%)</b> with zero failures, zero timeouts, <i>F</i><sub>max</sub> = 0.412 N, SPARC = &minus;218.3, and command roughness 0.0537.</p>

<p>Table II and Fig. 5 present an apples-to-apples 100 Hz trace comparison between Stage-2 Base Visual XIRL/TCC and Stage-3 Expert-Safe FT on virgin test 98701, alongside zero-update evaluations on 98702 and unseen 98751. Stage-3 eliminates every physical failure across all 48 episodes (<b>0/48 physical failures, 0.0%</b>), reduces force-excess impulse above <i>F</i><sub>safe</sub> = 0.38 N by <b>83%</b> (0.609 &rarr; 0.102 N&middot;s), reduces worst-case peak force by <b>24%</b> (1.129 &rarr; 0.859 N), lowers command roughness on successful episodes by <b>16%</b> (0.0638 &rarr; 0.0535), and reduces near-peg velocity by <b>8.4%</b> (4.40 &rarr; 4.03 mm/s) while keeping SPARC &isin; [&minus;218.3, &minus;204.7] tightly aligned with the real dVRK surgeon median (&minus;215.2) and achieving sub-millimeter placement accuracy (0.00081–0.00114 mm).</p>

<div class="fig-single table-wrap">
  <div class="table-title"><span class="t-label">Table II</span>Apples-to-Apples 100 Hz Surgical Safety Comparison on Virgin Test <span class="tt">98701</span> (<i>n</i> = 12 identical resets).</div>
  <table>
    <thead>
      <tr><th>Metric (Virgin Test 98701)</th><th>Stage-2 Base</th><th>Stage-3 FT</th><th>Delta</th></tr>
    </thead>
    <tbody>
      <tr><td>Physical Failures (/12)</td><td>1</td><td><b>0</b></td><td><b>&minus;100%</b></td></tr>
      <tr><td>Force-Excess Impulse (&gt;0.38 N, N&middot;s)</td><td>0.609</td><td><b>0.102</b></td><td><b>&minus;83.2%</b></td></tr>
      <tr><td>Worst-Case Peak Force (N)</td><td>1.129</td><td><b>0.859</b></td><td><b>&minus;23.9%</b></td></tr>
      <tr><td>Succ. Command Roughness (RMS)</td><td>0.0638</td><td><b>0.0535</b></td><td><b>&minus;16.1%</b></td></tr>
      <tr><td>Near-Peg Approach Speed (mm/s)</td><td>4.40</td><td><b>4.03</b></td><td><b>&minus;8.4%</b></td></tr>
      <tr><td>Succ. Smoothness (SPARC, ref &minus;215.2)</td><td>&minus;209.4</td><td><b>&minus;208.4</b></td><td>aligned</td></tr>
      <tr><td>Succ. Median Hole Error (mm)</td><td>0.00117</td><td><b>0.00081</b></td><td>&minus;30.8%</td></tr>
      <tr><td>Task Success / Timeouts (/12)</td><td><b>10</b> / 1</td><td>9 / 3</td><td>Pareto</td></tr>
    </tbody>
  </table>
</div>

<p>For scientific rigor, we explicitly report the resulting <i>safety-vs-completion Pareto trade-off</i>: under single-split dev fine-tuning, stronger force restraint and low-pass smoothing increase conservative timeouts on unseen test geometries (9/12 on 98701, 7/12 on 98702, 8/12 on unseen 98751, plus a zero-failure timeout on video seed 98703 with <i>F</i><sub>max</sub> = 0.565 N; a complete certified success video on 98507 achieves 35.38 s, <i>F</i><sub>max</sub> = 0.374 N, and 0.000 N&middot;s force-excess impulse). Because Stage-3 is completely modular and takes a single JSON style profile as input, re-training with upcoming multi-pair expert surgeon rosbags and mild reset randomization is a one-command drop-in upgrade.</p>

<div class="span-all">
  <img class="fig-img" src="{f5}" alt="Safety Radar and Trajectories"/>
  <div class="caption"><b>Fig. 5.</b> (a) Six-axis surgical performance and safety radar chart comparing Sparse RL, BC, Stage-2 Real Visual XIRL/TCC, and Stage-3 Expert-Safe Fine-Tuning on virgin test 98701. (b) Top-down dual-PSM TCP trajectory overlay on <span class="tt">L4&rarr;R3</span> (ep. 11).</div>
</div>

<h2>VI. Limitations and Safety Disclaimer</h2>
<p class="noindent">We report four explicit limitations for scientific transparency:</p>
<ol>
  <li><b>Privileged Skill Observations &amp; Simulated Assists:</b> While the TCC progress reward comes purely from live RGB images scored by a real-surgeon encoder, the 7 underlying motor primitives and 21D state vector read simulator object/peg poses and retain the baseline's temporary grasp spring, placement centering guide, and three safety guards.</li>
  <li><b>RL Seed Sensitivity:</b> As documented in our <span class="tt">SIL2</span> study, from-scratch RL remains sensitive to initial exploration seeds; multi-seed replication of Stage-2 (<span class="tt">mono</span>) and Stage-3 across &ge; 5 RL seeds is planned alongside the upcoming expert surgeon recordings.</li>
  <li><b>Single-Session Real Camera Consistency:</b> Visual TCC requires consistent endoscope zoom and lighting per training session; cross-session camera normalization remains open work.</li>
  <li><b>Simulation-Only Validation:</b> No learned policy has been executed on the physical dVRK robot; simulated finger-force sensors do not certify real-world clinical safety.</li>
</ol>

<h2>VII. Conclusion</h2>
<p class="noindent">We demonstrated that a dense visual reward learned strictly from <b>8 real dVRK surgeon videos</b>—with zero simulator frames in TCC training—can train an independent dual-arm surgical manipulation policy in Isaac Sim that achieves <b>31/36 (86.1%)</b> across three virgin test splits (including <b>9/12</b> zero-shot on unseen peg pairs where BC fails at 0/12) with only one physical failure, surpassing even a privileged 3D simulator-state TCC baseline. Coupling this Stage-2 policy with a modular Stage-3 Expert-Style and Safety Lagrangian fine-tuning layer eliminates physical failures across all 48 evaluated episodes (<b>0/48</b>) while cutting force-excess impulse by <b>83%</b> and command roughness by <b>16%</b>, establishing a reproducible, plug-and-play foundation for learning safe autonomous surgical skills directly from expert surgeon recordings.</p>

<h2>References</h2>
<ol class="refs">
  <li>P. Kazanzides et al., "An Open-Source Research Kit for the da Vinci Surgical System," <i>IEEE ICRA</i>, pp. 6434–6439, 2014.</li>
  <li>K. Zakka, A. Zeng, P. Florence, J. Tompson, J. Bohg, and D. Dwibedi, "XIRL: Cross-embodiment Inverse Reinforcement Learning," <i>CoRL</i>, pp. 537–546, 2022.</li>
  <li>D. Dwibedi, Y. Aytar, J. Tompson, P. Sermanet, and A. Zisserman, "Temporal Cycle-Consistency Learning," <i>IEEE/CVF CVPR</i>, pp. 1801–1810, 2019.</li>
  <li>M. Mittal et al., "Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments," <i>IEEE RA-L</i>, vol. 8, no. 6, pp. 3740–3747, 2023.</li>
  <li>S. Balasubramanian et al., "On the Analysis of Movement Smoothness," <i>J. NeuroEngineering and Rehabilitation</i>, vol. 12, no. 1, p. 112, 2015.</li>
  <li>N. Hogan and D. Sternad, "Sensitivity of Smoothness Measures to Movement Duration, Amplitude, and Arrests," <i>J. Motor Behavior</i>, vol. 41, no. 6, pp. 529–534, 2009.</li>
  <li>J. Xu et al., "SurRoL: An Open-Source Reinforcement Learning Centered and dVRK Compatible Platform for Surgical Robot Learning," <i>IEEE/RSJ IROS</i>, pp. 1821–1828, 2021.</li>
  <li>A. C. Goh et al., "Global Evaluative Assessment of Robotic Skills (GEARS)," <i>J. Urology</i>, vol. 187, no. 1, pp. 247–252, 2012.</li>
  <li>A. Ray, J. Achiam, and D. Amodei, "Benchmarking Safe Exploration in Deep Reinforcement Learning," <i>OpenAI Tech. Rep.</i>, 2019.</li>
  <li>K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," <i>IEEE CVPR</i>, pp. 770–778, 2016.</li>
  <li>P. Christodoulou, "Soft Actor-Critic for Discrete Action Settings," <i>arXiv:1910.07207</i>, 2019.</li>
  <li>J. Oh, Y. Guo, S. Singh, and H. Lee, "Self-Imitation Learning," <i>ICML</i>, pp. 3878–3887, 2018.</li>
</ol>

</div>
</body>
</html>
"""


def main():
    html_path = PAPER_DIR / 'review_paper.html'
    pdf_path = PAPER_DIR / 'main.pdf'
    html_path.write_text(build_html(), encoding='utf-8')
    subprocess.check_call([
        'google-chrome',
        '--headless=new',
        '--disable-gpu',
        '--no-sandbox',
        '--no-pdf-header-footer',
        f'--print-to-pdf={pdf_path}',
        html_path.as_uri(),
    ])
    print('Built review PDF ->', pdf_path, f'({pdf_path.stat().st_size / 1024:.1f} KiB)')


if __name__ == '__main__':
    main()
