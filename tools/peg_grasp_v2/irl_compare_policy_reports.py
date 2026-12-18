#!/usr/bin/env python3
"""Summarize paired BC and ephemeral SAC results on identical reset conditions."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import statistics

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def intervention_total(rows, name):
    values = []
    for row in rows:
        legacy = {'supported_release':'supported_release_interventions',
                  'secure_release':'secure_release_interventions'}.get(name)
        value = row.get('guard_interventions', {}).get(name)
        if value is None and legacy: value = row.get(legacy)
        if value is None: return None
        values.append(sum(value) if isinstance(value, list) else value)
    return sum(values)

def summary(rows):
    return dict(episodes=len(rows), successes=sum(r['success'] for r in rows),
        physical_failures=sum(r['failure'] for r in rows), timeouts=sum(r['timeout'] for r in rows),
        grasps=sum(r['grasp_psm1'] for r in rows), handovers=sum(r['handover'] for r in rows),
        median_duration_s=statistics.median(r['length'] * .01 for r in rows),
        median_hole_error_mm=statistics.median(r['hole_error_mm'] for r in rows),
        maximum_finger_force_n=max(r['peak_force_n'] for r in rows),
        grasp_assistance_enabled_episodes=sum(bool(r['assisted_grasp']) for r in rows),
        supported_release_interventions=intervention_total(rows, 'supported_release'),
        secure_release_interventions=intervention_total(rows, 'secure_release'),
        load_relief_interventions=intervention_total(rows, 'load_relief'))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rl-report', type=Path, required=True)
    p.add_argument('--bc-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); rl = json.loads(a.rl_report.read_text()); bc = json.loads(a.bc_report.read_text())
    if not rl.get('complete') or not bc.get('complete'): raise ValueError('incomplete evaluation')
    if rl['baseline_report_sha256'] != sha(a.bc_report): raise ValueError('baseline report hash mismatch')
    if rl['eval_seed'] != bc['seed'] or len(rl['cases']) != len(bc['cases']): raise ValueError('unpaired evaluation')
    if max(rl['baseline_initial_max_abs_error'], rl['evaluation_initial_max_abs_error']) > 1e-4:
        raise ValueError('initial observation check failed')
    groups = defaultdict(lambda: [[], []])
    for r, b in zip(rl['cases'], bc['cases']):
        if r['reset'] != b['reset']: raise ValueError('reset metadata differ')
        reset = b['reset']; key = reset['source'] + '->' + reset['target']
        groups[key][0].append(b); groups[key][1].append(r)
    result = dict(bc_report_sha256=sha(a.bc_report), rl_report_sha256=sha(a.rl_report),
        source_sha256=sha(Path(__file__)), evaluation_seed=rl['eval_seed'],
        candidate_method=rl.get('method'),bc_policy_in_loop=bool(rl.get('bc_policy_in_loop',False)),
        residual_scale=rl.get('residual_scale'),bc_warmstart=bool(rl.get('bc_warmstart')),
        bc_anchor_coef=rl.get('bc_anchor_coef', 0.),
        train_seed=rl['train_seed'], demonstrations_per_goal=rl['reward_budget_per_goal'],
        rl_training_interactions=rl['training_interactions'],
        overall={'bc':summary(bc['cases']), 'sac':summary(rl['cases'])},
        pairs={key:dict(bc=summary(pair[0]), sac=summary(pair[1])) for key,pair in groups.items()},
        limitations=['medians include timeouts and are right-censored',
            'finger-force sensors do not cover every collision',
            'one RL training seed and one shared evaluation seed',
            '110D initial observations match; unobserved PhysX solver state may differ',
            'BC is three destination-selected specialists with assistance; candidate method is stated explicitly'])
    if not rl.get('reset_records_verified', False):
        result['limitations'].append('reset metadata were copied from BC; only seed and initial observations were independently checked')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as out: json.dump(result,out,indent=2,allow_nan=False); out.write('\n')
    print(json.dumps(result['overall'], indent=2))

if __name__ == '__main__': main()
