"""Independent post-run audit, Python 3.6+ and the benchmark's media-tools.

  python3 extra/pipe/audit.py output/<run>
  python3 extra/pipe/audit.py --pair original.mp4 optimized.mp4 --dest /path/to/audit

Run mode validates all outputs, including warmups. Independent generation
can produce different streams. Pair mode is for a deterministic replay of the
same RGB and WAV bytes and fails on any file or decoded track difference.
--tracks-only relaxes just the MP4 byte comparison, not encoder settings.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess

FRAMES = {5: 124, 10: 243, 15: 362}
AUDIO_SECONDS = {5: 5.175, 10: 10.125, 15: 15.075}
ARMS = ('ref', 'fast')
HASHES = ('mp4', 'video', 'audio')
X264_UUID = bytes.fromhex('dc45e9bde6d948b7962cd820d923eeef')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_run(data):
    for key, value in (('cards', 8), ('resolution', [1344, 768]), ('fps', 24),
                       ('video_vae_tile', 320), ('topk', 0.5), ('denoise_updates', 4)):
        if key in data:
            require(data[key] == value, 'Unexpected {}={}'.format(key, data[key]))
    durations = sorted(data['durations'])
    repeats = data['repeats']
    require(durations and len(set(durations)) == len(durations)
            and set(durations).issubset(FRAMES) and repeats >= 1, 'Invalid benchmark manifest')
    lookup = {}
    for row in data['requests']:
        d, i, arm, label = (row[k] for k in ('duration_seconds', 'round', 'arm', 'label'))
        require(d in durations and arm in ARMS and i in range(repeats + 1), 'Unknown request ' + label)
        require(label and label not in ('.', '..') and Path(label).name == label, 'Unsafe request label')
        require(row.get('frames', FRAMES[d]) == FRAMES[d], 'Bad frame count for ' + label)
        key = d, i, arm
        require(key not in lookup and label not in lookup.values(), 'Duplicate request ' + label)
        lookup[key] = label
    for d in durations:
        for arm in ARMS:
            for i in range(1, repeats + 1):
                require((d, i, arm) in lookup, 'Missing {}s {} #{}'.format(d, arm, i))
    return lookup


def x264_info(blob):
    # The x264 user_data_unregistered SEI contains its build and complete
    # printable options list, including rate control, threads and lookahead.
    pos = blob.find(X264_UUID + b'x264 - ')
    require(pos >= 0, 'Missing x264 configuration SEI')
    start = pos + len(X264_UUID)
    end = blob.find(b'\0', start, start + 8192)
    require(end > start, 'Incomplete x264 configuration SEI')
    config = blob[start:end].decode('ascii')
    version, sep, settings = config.partition(' - options: ')
    require(sep and settings, 'Unrecognized x264 configuration SEI')
    opts = dict(word.split('=', 1) for word in settings.split() if '=' in word)
    require(opts.get('rc') == 'crf' and float(opts.get('crf', 'nan')) == 18,
            'Expected H3 libx264 CRF 18')
    require(all(key in opts for key in ('threads', 'lookahead_threads', 'rc_lookahead')),
            'Incomplete libx264 option list')
    return dict(x264=version, x264_options=settings,
                x264_sha256=hashlib.sha256(config.encode('ascii')).hexdigest(),
                crf=float(opts['crf']), threads=int(opts['threads']),
                lookahead_threads=int(opts['lookahead_threads']), rc_lookahead=int(opts['rc_lookahead']))


def metadata(streams, duration):
    by_type = {s['codec_type']: s for s in streams}
    require(len(streams) == 2 and set(by_type) == {'video', 'audio'}, 'Expected one video and one audio track')
    v, a = by_type['video'], by_type['audio']
    require(v['codec_name'] == 'h264' and v['pix_fmt'] == 'yuv420p' and v['r_frame_rate'] == '24/1',
            'Expected H.264 yuv420p 24 fps')
    require((a['codec_name'], int(a['sample_rate']), a['channels']) == ('aac', 32000, 2),
            'Expected AAC stereo 32 kHz')
    frames = int(v['nb_frames'])
    video_time = float(v['duration'])
    audio_time = float(a['duration'])
    require(frames > 0 and abs(video_time - frames / 24.) < 0.001,
            'Video duration does not match frame count')
    require(audio_time > 0, 'Empty audio duration')
    if duration is not None:
        require((v['width'], v['height'], frames) == (1344, 768, FRAMES[duration]),
                'Unexpected video geometry or frame count')
        # Aligned H3 latent windows do not produce exactly 5.0 / 10.0 / 15.0 s.
        # AAC audio durations here include the MP4 edit list.
        require(abs(audio_time - AUDIO_SECONDS[duration]) < 0.002,
                'Unexpected aligned audio duration {} s'.format(audio_time))
    return dict(frames=frames, video_codec=v['codec_name'], audio_codec=a['codec_name'],
                fps=v['r_frame_rate'], width=v['width'], height=v['height'], pix_fmt=v['pix_fmt'],
                video_duration=video_time, audio_duration=audio_time,
                sample_rate=int(a['sample_rate']), channels=a['channels'])


def stream_hashes(stdout, stderr, frames):
    # FFmpeg progress is on stderr. The hashes are produced on stdout by
    # streamhash over separately decoded raw YUV420p and PCM float32 tracks.
    counted = re.findall(r'^frame=\s*(\d+)\s*$', stderr, re.MULTILINE)
    require('progress=end' in stderr and counted and int(counted[-1]) == frames,
            'Decoded frame count does not match the container')
    digests = {}
    for row in stdout.splitlines():
        if not row.strip():
            continue
        prefix, _, value = row.partition('=')
        track = {'0,v,sha256': 'video', '1,a,sha256': 'audio'}.get(prefix.strip().lower())
        digest = value.strip().lower()
        require(track and track not in digests and re.fullmatch('[0-9a-f]{64}', digest),
                'Unexpected streamhash record ' + row)
        require(digest != hashlib.sha256(b'').hexdigest(), 'Empty decoded track ' + track)
        digests[track] = digest
    require(len(digests) == 2, 'Incomplete decoded tracks')
    return digests


def decode(path, tools, duration=None):
    try:
        blob = path.read_bytes()
        info = dict(mp4=hashlib.sha256(blob).hexdigest(), bytes=len(blob))
        info.update(x264_info(blob))
        del blob
        probe = subprocess.check_output([str(tools/'ffprobe'), '-v', 'error', '-show_streams',
                                         '-of', 'json', str(path)])
        info.update(metadata(json.loads(probe)['streams'], duration))
        cmd = [str(tools/'ffmpeg'), '-nostdin', '-nostats', '-v', 'error', '-xerror',
               '-progress', 'pipe:2', '-threads', '4', '-i', str(path),
               '-map', '0:v:0', '-map', '0:a:0', '-vsync', '0',
               '-c:v', 'rawvideo', '-pix_fmt', 'yuv420p', '-threads:v', '1',
               '-c:a', 'pcm_f32le', '-f', 'streamhash', '-hash', 'sha256', '-']
        job = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        require(job.returncode == 0, 'FFmpeg decode failed ' + job.stderr[-1000:])
        info.update(stream_hashes(job.stdout, job.stderr, info['frames']))
        return info
    except Exception as exc:
        raise ValueError('{}: {}'.format(path, exc)) from exc


def summarize(lookup, out):
    first = next(iter(out.values()))
    profiles = sorted(set(m['x264_sha256'] for m in out.values()))
    pairs, by_duration = [], {}
    def total(items):
        counts = {k+'_identical': sum(x[k] for x in items) for k in HASHES}
        return dict(pairs=len(items), both_tracks_identical=sum(x['video'] and x['audio'] for x in items),
                    **counts)
    for duration in sorted(set(k[0] for k in lookup)):
        batch = []
        for i in sorted(set(k[1] for k in lookup if k[0] == duration and k[1] > 0)):
            ref, fast = (lookup[duration, i, arm] for arm in ARMS)
            x, y = out[ref], out[fast]
            batch.append(dict(duration_seconds=duration, round=i, ref=ref, fast=fast,
                              x264_matches=x['x264_sha256'] == y['x264_sha256'],
                              **{k: x[k] == y[k] for k in HASHES}))
        pairs.extend(batch)
        by_duration[str(duration)] = total(batch)
    return dict(files_decoded=len(out), metadata_validated=len(out), timed_files=2*len(pairs),
                warmup_files=len(out)-2*len(pairs), hash_algorithm='SHA256', decoded_video='yuv420p',
                decoded_audio='pcm_f32le', x264_settings_identical=len(profiles) == 1,
                x264_profiles=profiles, x264=first['x264'], x264_options=first['x264_options'],
                timed=total(pairs), by_duration=by_duration, pairs=pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', nargs='?', type=Path)
    ap.add_argument('--pair', nargs=2, type=Path, metavar=('REF', 'FAST'))
    ap.add_argument('--tracks-only', action='store_true')
    ap.add_argument('--tools', type=Path, default=Path('context/media-tools'))
    ap.add_argument('--dest', type=Path)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    if bool(args.pair) == bool(args.root) or (args.tracks_only and not args.pair):
        ap.error('Choose a benchmark directory or --pair A.mp4 B.mp4. --tracks-only is for pair mode.')
    if args.pair:
        lookup = {(0, 1, arm): arm for arm in ARMS}
        paths = dict(zip(ARMS, args.pair))
        name = 'replay'
    else:
        data = json.loads((args.root/'results.json').read_text())
        lookup = check_run(data)
        paths = {label: args.root/label/'i2va.mp4' for label in lookup.values()}
        name = args.root.name
    dest = args.dest or Path('extra/pipe/audit')/name
    dest.mkdir(parents=True, exist_ok=True)
    def one(item):
        (d, i, arm), label = item
        m = decode(paths[label], args.tools, d or None)
        m.update(duration_seconds=d or None, round=i, arm=arm)
        return label, m
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        media = dict(pool.map(one, lookup.items()))
    summary = summarize(lookup, media)
    (dest/'media.json').write_text(json.dumps(media, indent=2) + '\n')
    (dest/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    keys = sorted(set(next(iter(media.values()))) - {'x264_options', 'x264'})
    with (dest/'media.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['label'] + keys, extrasaction='ignore')
        writer.writeheader()
        for label, info in media.items():
            writer.writerow(dict(label=label, **info))
    print('Decoded', len(media), 'paired', summary['timed'],
          'x264_matches', summary['x264_settings_identical'], flush=True)
    require(summary['x264_settings_identical'], 'x264 settings differ across files. See media.json')
    if args.pair:
        require(summary['timed']['both_tracks_identical'] == 1, 'Decoded audio or video differs')
        if not args.tracks_only:
            require(summary['timed']['mp4_identical'] == 1, 'MP4 container bytes differ')


if __name__ == '__main__':
    main()
