"""Validate Humming-DAS SP8 requests and report medians excluding warmup."""
import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from statistics import median


def check_video(path, result, frames):
    streams = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-of', 'json', '-show_entries',
        'stream=codec_type,width,height,nb_frames,r_frame_rate', str(path),
    ]))['streams']
    video = next((s for s in streams if s['codec_type'] == 'video'), None)
    if not video or not any(s['codec_type'] == 'audio' for s in streams):
        raise ValueError(f'{path}: expected both audio and video')
    if ([video['width'], video['height']] != result['resolution']
            or Fraction(video['r_frame_rate']) != result['fps']
            or int(video['nb_frames']) != frames):
        raise ValueError(f'{path}: unexpected video metadata: {video}')


def check_results(path):
    result = json.loads(path.read_text())
    rows = result['requests']
    expected = {(d, i) for d in result['durations'] for i in range(result['repeats'] + 1)}
    actual = {(r['duration_seconds'], r['round']) for r in rows}
    if not expected or actual != expected or len(rows) != len(expected):
        raise ValueError('Missing, duplicate or unexpected requests')
    for row in rows:
        if len(row['ranks']) != 8:
            raise ValueError(f"{row['label']}: expected eight ranks")
        check_video(path.parent / row['label'] / 'i2va.mp4', result, row['frames'])
    print(f'Validated {len(rows)} MP4s. Medians excluding warmup:')
    for duration in result['durations']:
        formal = [r for r in rows if r['duration_seconds'] == duration and r['round'] > 0]
        wall = median(r['wall_seconds'] for r in formal)
        dit = median(r['ranks'][0]['seconds']['dit'] for r in formal)
        print(f'{duration}s: E2E {wall:.3f}s, DiT (rank 0) {dit:.3f}s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    check_results(parser.parse_args().results)
