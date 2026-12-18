"""Verify a single frontal Isaac episode recording against its physical report."""
import hashlib
import json
import subprocess
from pathlib import Path

def verify_episode_video(path, report):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0: raise ValueError('video missing or empty')
    cases = report.get('cases', [])
    if not report.get('complete') or len(cases) != 1: raise ValueError('need one complete physical episode')
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-count_frames', '-show_entries', 'stream=nb_read_frames,avg_frame_rate,width,height:format=duration',
        '-of', 'json', str(path)], check=True, capture_output=True, text=True)
    metadata = json.loads(probe.stdout)
    stream = metadata['streams'][0]; frames = int(stream['nb_read_frames'])
    duration = float(metadata['format']['duration'])
    case = cases[0]; expected_seconds = float(case['length']) * .01
    # Archived recorder emits every fourth 0.01 s control step at 25 FPS.
    expected_frames = int(case['length']) // 4
    if frames != expected_frames or abs(duration - expected_seconds) > .08:
        raise ValueError(f'video does not cover the whole episode: {frames=} {expected_frames=} {duration=} {expected_seconds=}')
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'null', '-'],
                   check=True, capture_output=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(video_path=str(path.resolve()), video_sha256=digest, frames=frames,
        duration_s=duration, episode_steps=int(case['length']), simulated_duration_s=expected_seconds,
        success=bool(case['success']), failure=bool(case['failure']), timeout=bool(case['timeout']),
        width=int(stream['width']), height=int(stream['height']), frame_rate=stream['avg_frame_rate'],
        decoded_full_video=True, complete_episode_verified=True)
