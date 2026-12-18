#!/usr/bin/env python3
"""Read-only extraction of 224x224 HD RGB frames from verified real dVRK NAS rosbags over SSH."""
import argparse
import base64
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import numpy as np

REMOTE_CODE = r"""
import io, json, sqlite3, sys
from pathlib import Path
import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

bag = Path(sys.argv[1])
num_frames = int(sys.argv[2])
size = int(sys.argv[3])
dbs = list(bag.glob('*.db3'))
if len(dbs) != 1:
    raise ValueError(f'Expected 1 db3 in {bag}, got {len(dbs)}')
db_path = dbs[0]
db = sqlite3.connect(f'file:{db_path}?mode=ro&immutable=1', uri=True)
row = db.execute("select id from topics where name='/gigi_endoscope/left/image_raw'").fetchone()
if row is None:
    raise ValueError(f'Missing /gigi_endoscope/left/image_raw in {bag}')
tid = row[0]
rows = db.execute('select id, timestamp from messages where topic_id=? order by timestamp', (tid,)).fetchall()
if len(rows) < 10:
    raise ValueError(f'Too few images ({len(rows)}) in {bag}')
idx = np.linspace(0, len(rows) - 1, min(num_frames, len(rows))).round().astype(int)
images, receipt_ns, header_ns, row_ids = [], [], [], []
for k in idx:
    rid, rts = rows[int(k)]
    blob = db.execute('select data from messages where id=?', (rid,)).fetchone()[0]
    msg = deserialize_message(blob, Image)
    if msg.encoding != 'rgb8' or msg.step != msg.width * 3:
        raise ValueError(f'Unexpected encoding {msg.encoding} {msg.width}x{msg.height}')
    im = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
    images.append(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA))
    receipt_ns.append(int(rts))
    header_ns.append(int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec))
    row_ids.append(int(rid))
db.close()
buf = io.BytesIO()
np.savez_compressed(
    buf,
    images=np.asarray(images, dtype=np.uint8),
    image_receipt_ns=np.asarray(receipt_ns, dtype=np.int64),
    image_header_ns=np.asarray(header_ns, dtype=np.int64),
    image_row_id=np.asarray(row_ids, dtype=np.int64),
    total_bag_frames=np.asarray(len(rows), dtype=np.int64),
    native_hw=np.asarray([msg.height, msg.width], dtype=np.int64),
    source_db=np.asarray(str(db_path)),
    source_db_size=np.asarray(db_path.stat().st_size, dtype=np.int64),
)
sys.stdout.buffer.write(buf.getvalue())
"""

DEFAULT_BAGS = [
    # Multi-pair expert demos (2026-10-29)
    ('esperto_20261029_150714', '5->8', 'finito bene', 'expert_multipair'),
    ('esperto_20261029_150901', '4->10', 'completato benissimo', 'expert_multipair'),
    ('esperto_20261029_151024', '6->7', 'completato molto bene', 'expert_multipair'),
    ('esperto_20261029_151152', '2->11', 'molto bene', 'expert_multipair'),
    ('esperto_20261029_151336', '6->10', 'il migliore', 'expert_multipair'),
    # Multi-pair nuovo blocco (2026-11-03)
    ('nuovo_blocco_episodio_02', '6->7', 'non benissimo', 'varied_pairs'),
    ('nuovo_blocco_episodio_03', '2->8', 'molto bene', 'varied_pairs'),
    ('nuovo_blocco_episodio_04', '4->10', 'non molto bene', 'varied_pairs'),
    ('nuovo_blocco_episodio_05', '6->7', 'stesso problema del 4', 'varied_pairs'),
    # Clean fixed 5->8 (train + held-out test)
    ('nuovo_blocco_episodio_01', '5->8', 'molto bene', 'fixed_5_8'),
    ('fisso_5_8_episodio_02', '5->8', 'molto bene', 'fixed_5_8'),
    ('fisso_5_8_episodio_05', '5->8', 'molto bene', 'fixed_5_8'),
    ('fisso_5_8_episodio_09', '5->8', 'perfetto', 'fixed_5_8'),
    ('fisso_5_8_episodio_10', '5->8', 'molto bene', 'fixed_5_8'),
    ('fisso_5_8_episodio_12', '5->8', 'bene', 'fixed_5_8'),
    ('fisso_5_8_episodio_13', '5->8', 'buono', 'fixed_5_8'),
    ('fisso_5_8_episodio_14', '5->8', 'molto molto buono', 'fixed_5_8'),
    ('fisso_5_8_episodio_15', '5->8', 'buono', 'fixed_5_8'),
    ('fisso_5_8_episodio_16', '5->8', 'molto buono', 'fixed_5_8'),
    ('fisso_5_8_episodio_17', '5->8', 'perfetto', 'fixed_5_8'),
    ('fisso_5_8_episodio_19', '5->8', 'buono', 'fixed_5_8'),
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--num-frames', type=int, default=80)
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()

    out_dir = a.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=a.resume)

    b64 = base64.b64encode(REMOTE_CODE.encode('utf-8')).decode('ascii')
    runner = f'import base64;exec(compile(base64.b64decode({b64!r}),"nas_hd224","exec"))'
    ssh = [
        'ssh', '-T', '-i', '/home/francesco/dvrk_legion_access_key',
        '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', '-o', 'UserKnownHostsFile=/tmp/dvrk_legion_known_hosts',
        'mitic@100.65.93.20',
    ]

    manifest_entries = []
    for name, pair, verdict, group in DEFAULT_BAGS:
        out_npz = out_dir / f'{name}.npz'
        out_json = out_dir / f'{name}.json'
        if out_npz.exists() and out_json.exists() and a.resume:
            meta = json.loads(out_json.read_text())
            if sha(out_npz) == meta['output_sha256']:
                print(f'[SKIP verified] {name}', flush=True)
                manifest_entries.append(meta)
                continue
        bag_remote = f'/mnt/mitic-nas/GIGI/dVRK_Isaac/rosbags/{name}'
        cmd = (
            f'source /opt/ros/humble/setup.bash && exec /usr/bin/python3 -c {shlex.quote(runner)} '
            f'{shlex.quote(bag_remote)} {int(a.num_frames)} {int(a.size)}'
        )
        partial = out_npz.with_suffix('.npz.partial')
        if partial.exists():
            partial.unlink()
        print(f'[EXTRACT] {name} ({pair}, {verdict}) ...', flush=True)
        with partial.open('xb') as f:
            res = subprocess.run(ssh + ['bash -c ' + shlex.quote(cmd)], stdout=f, stderr=subprocess.PIPE, timeout=600)
        if res.returncode != 0:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f'Failed {name}: {res.stderr.decode(errors="replace")}')
        with np.load(partial, allow_pickle=False) as d:
            imgs = d['images']
            total_f = int(d['total_bag_frames'])
            native_hw = [int(x) for x in d['native_hw']]
            db_size = int(d['source_db_size'])
            dur_s = float((int(d['image_receipt_ns'][-1]) - int(d['image_receipt_ns'][0])) * 1e-9)
        partial.rename(out_npz)
        meta = dict(
            name=name,
            pair=pair,
            verdict=verdict,
            group=group,
            bag_remote=bag_remote,
            source_db_size=db_size,
            native_hw=native_hw,
            total_bag_frames=total_f,
            extracted_frames=int(len(imgs)),
            image_shape=list(imgs.shape),
            duration_s=dur_s,
            output_npz=str(out_npz),
            output_sha256=sha(out_npz),
        )
        out_json.write_text(json.dumps(meta, indent=2) + '\n')
        manifest_entries.append(meta)
        print(f'  OK {name}: {imgs.shape} ({dur_s:.1f}s / {total_f} raw frames)', flush=True)

    summary = dict(
        complete=True,
        extractor_sha256=sha(Path(__file__)),
        size=a.size,
        num_frames=a.num_frames,
        count=len(manifest_entries),
        bags=manifest_entries,
    )
    (out_dir / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'=== EXTRACTION COMPLETE: {len(manifest_entries)} bags -> {out_dir / "manifest.json"} ===', flush=True)


if __name__ == '__main__':
    main()
