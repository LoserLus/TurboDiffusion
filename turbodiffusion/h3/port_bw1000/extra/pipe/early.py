"""Start x264 at the first available RGB tile. Encode AAC independently; remux only.
For the serial TurboH3 SP8 worker with the existing x3_late_audio._late_writer.
"""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter as now
from unittest.mock import patch
import os,resource,subprocess
from threading import Timer
from uuid import uuid4
from sq6_stream import _pipe,_Meter,stream_output

def _bounded_run(command,timeout,pass_fds=()):
    """Use blocking wait plus a watchdog. Avoid timeout polling in the mux tail."""
    with subprocess.Popen(command,stdin=subprocess.DEVNULL,pass_fds=pass_fds) as proc:
        watchdog=Timer(timeout,proc.kill)
        watchdog.daemon=True
        try:
            watchdog.start()
            status=proc.wait()
        except BaseException:
            if proc.poll() is None:proc.kill()
            raise
        finally:
            watchdog.cancel()
        if status:raise subprocess.CalledProcessError(status,command)


def _capture(chunks,audit):
    for data in chunks:
        if audit is not None:audit['chunks'].append(data)
        yield data

def _parallel(w,future,ffmpeg,timeout,stats,reports,audit,root,filters):
    from fast_export import write_wav
    from x3_export import video_command,feed
    start=now()
    stats.update(writer_delay_seconds=start-w._started,queued_before_encode=w._queue.qsize(),
                 ffmpeg_processes=3,mode='early_video')
    cpu=dict(mode='early',requested_pipe=1<<20,writes=0,longest_write_s=0.,
        longest_write_index=0,writes_over_100ms=0,time_over_100ms_s=0.,rgb_bytes=0,
        publish_s=0.,filter_threads=filters)
    def register(child):
        w._child_ready(child)
        _pipe(child.stdin.fileno(),1<<20,cpu)
        child.stdin=_Meter(child.stdin,cpu)
    before=resource.getrusage(resource.RUSAGE_CHILDREN)
    with TemporaryDirectory(prefix='h3-av-',dir=root) as td:
        video,audio=Path(td)/'video.mp4',Path(td)/'audio.m4a'
        def encode_audio():
            while not future.done():
                if w._cancelled.is_set():raise RuntimeError('Cancelled before audio arrival')
                if now()-start>timeout:raise TimeoutError('No WAV before deadline')
                try:future.result(timeout=.05)
                except FutureTimeout:pass
            wave,_,end=future.result()
            cpu['audio_ready_s']=end-start
            t=now()
            write_wav(w.vae,wave,w._wav)
            w._wav.seek(0)
            w._audio_seconds=now()-t
            if audit is not None:
                audit['wav']=w._wav.read()
                w._wav.seek(0)
            t=now()
            fd=w._wav.fileno()
            _bounded_run([ffmpeg,'-nostdin','-v','error','-y','-i',f'/proc/self/fd/{fd}',
                            '-map','0:a:0','-c:a','aac',str(audio)],
                           timeout=timeout,pass_fds=(fd,))
            cpu['aac_s']=now()-t
            cpu['audio_done_s']=now()-start

        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='h3-aac') as pool:
            job=pool.submit(encode_audio)
            try:
                cmd=video_command(ffmpeg,w.width,w.height,w.fps,w.user_hw)
                if filters:cmd[1:1]=['-filter_threads',str(filters)]
                result=feed(cmd,_capture(w._queued_chunks(),audit),video,register)
                cpu['video_done_s']=now()-start
                if result['pipe_chunks']!=cpu['writes'] or cpu['rgb_bytes']!=w.height*w.width*3*w.expected_frames:
                    raise ValueError('Incomplete video pipe')
                job.result(timeout=timeout)
            except BaseException:
                w._cancelled.set()
                w._kill_process()
                raise
        if w._cancelled.is_set():raise RuntimeError('Cancelled before mux')
        t=now()
        cpu['exposed_audio_wait_s']=max(0.,t-start-cpu['video_done_s'])
        # Closed local MP4/M4A files already have complete sample descriptions.
        # No need to decode packets to discover stream parameters. -b:a restores
        # the default AAC nominal bitrate field during stream copy only.
        partial=w.output.with_name('.h3-'+uuid4().hex+'.mp4')
        try:
            _bounded_run([ffmpeg,'-nostdin','-v','error','-n',
                '-nofind_stream_info','-i',str(video),
                '-nofind_stream_info','-i',str(audio),
                '-map','0:v:0','-map','1:a:0','-c','copy','-b:a','128k',str(partial)],timeout)
            cpu['mux_process_s']=now()-t
            if not partial.stat().st_size or w._cancelled.is_set():raise IOError('No complete output')
            t_publish=now()
            os.replace(partial,w.output)
            cpu['publish_s']=now()-t_publish
        except BaseException:
            try:partial.unlink()
            except FileNotFoundError:pass
            raise
        stats['mux_aac_seconds']=cpu['mux_copy_s']=now()-t
    after=resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu.update(child_user_s=after.ru_utime-before.ru_utime,child_system_s=after.ru_stime-before.ru_stime,
               voluntary_switches=after.ru_nvcsw-before.ru_nvcsw,preemptions=after.ru_nivcsw-before.ru_nivcsw)
    result.update(stream_cpu=cpu,ffmpeg_seconds=now()-start)
    w._timings=result
    reports.append(cpu)

@contextmanager
def pipeline_output(p,mode='ref',audit=None,root='/dev/shm',filters=4):
    """Enter before the existing async_rgb context. No mutation of other ranks."""
    if mode=='ref' or p.rank!=0:
        with stream_output(p,mode='pipe') as reports:yield reports
        return
    if mode!='early' or p.export_mode!='stream':raise ValueError('Unknown export mode')
    import x3_late_audio as late
    native=late._late_writer
    reports=[]
    def factory(worker,output,chunk,expected,future,ffmpeg,timeout,verify,stats):
        w=native(worker,output,chunk,expected,future,ffmpeg,timeout,verify,stats)
        if audit is not None:
            audit.update(chunks=[],height=w.height,width=w.width,fps=w.fps,
                         user_hw=w.user_hw,output=w.output,ffmpeg=ffmpeg)
        def encode():
            try:_parallel(w,future,ffmpeg,timeout,stats,reports,audit,root,filters)
            except BaseException as error:w._error=error
            finally:w._done.set()
        w._wait_and_encode=encode
        return w
    with patch.object(late,'_late_writer',factory):yield reports

def check_replay(audit):
    """Outside timed requests, encode the same RGB and WAV through the original command."""
    from fast_export import encode_mp4
    from x3_export import compare_files
    if 'wav' not in audit:raise RuntimeError('Missing WAV replay')
    with TemporaryFile() as wav:
        wav.write(audit.pop('wav'));wav.seek(0)
        output=Path(audit['output'])
        reference=output.with_name('same-input-ref.mp4')
        chunks=audit.pop('chunks')
        encode_mp4(iter(chunks),wav,reference,height=audit['height'],width=audit['width'],
                   fps=audit['fps'],user_hw=audit['user_hw'],ffmpeg=audit['ffmpeg'])
        return compare_files(reference,output,audit['ffmpeg'],strict=False)
