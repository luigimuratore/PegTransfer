"""CLI entry point for SafeSurg-Bench: `python -m safesurg_bench ...`."""
import argparse
import json
from pathlib import Path

from .metrics import evaluate_dvrk_episode, evaluate_isaac_trace, summarize_cohort


def main():
    p = argparse.ArgumentParser(prog='safesurg_bench', description='Clinical & kinematic safety audit for Isaac & dVRK.')
    sub = p.add_subparsers(dest='cmd', required=True)

    p_is = sub.add_parser('audit-isaac', help='Audit a directory of 100 Hz Isaac traces (.npz)')
    p_is.add_argument('--traces-dir', type=Path, required=True)
    p_is.add_argument('--report-json', type=Path, default=None, help='Optional rl_probe.json / multipos_report.json to filter successes')
    p_is.add_argument('--only-success', action='store_true')
    p_is.add_argument('--out-json', type=Path, default=None)

    p_dv = sub.add_parser('profile-dvrk', help='Build expert surgical kinematics profile from extracted dVRK .npz files')
    p_dv.add_argument('--dvrk-dir', type=Path, required=True)
    p_dv.add_argument('--out-json', type=Path, default=None)

    a = p.parse_args()
    if a.cmd == 'audit-isaac':
        files = sorted(a.traces_dir.glob('*.npz'))
        keep_mask = None
        if a.report_json and a.only_success:
            rep = json.loads(a.report_json.read_text())
            keep_mask = [bool(c.get('success', False)) for c in rep['cases']]
        rows = []
        for idx, fp in enumerate(files):
            if keep_mask is not None and idx < len(keep_mask) and not keep_mask[idx]:
                continue
            m = evaluate_isaac_trace(fp)
            m['episode'] = fp.stem
            rows.append(m)
        out = dict(source=str(a.traces_dir), summary=summarize_cohort(rows), episodes=rows)
    else:
        files = sorted(a.dvrk_dir.glob('episodio_*.npz')) or sorted(a.dvrk_dir.glob('*.npz'))
        rows = [evaluate_dvrk_episode(fp) for fp in files]
        out = dict(source=str(a.dvrk_dir), summary=summarize_cohort(rows), episodes=rows)

    txt = json.dumps(out, indent=2) + '\n'
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(txt)
        print(f'Wrote SafeSurg-Bench report -> {a.out_json}')
    else:
        print(json.dumps(out['summary'], indent=2))


if __name__ == '__main__':
    main()
