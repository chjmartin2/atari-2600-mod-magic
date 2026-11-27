"""Decode original MOD playback with an owned, cancellable FFmpeg process."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import wave

import numpy as np

from .progress import report


def run_decoder(command, progress):
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as child:
        deadline = time.monotonic() + 600
        try:
            while True:
                report(progress, None, 'Rendering original MOD through libopenmpt')
                try:
                    _, stderr = child.communicate(timeout=.10)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('FFmpeg exceeded the original playback render time limit.')
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate()
        if child.returncode:
            raise ValueError(stderr.decode(errors='replace')[-1500:] or f'FFmpeg exited with code {child.returncode}.')


def decode_original(source, duration, tempdir, *, progress=None):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise ValueError('Original playback needs FFmpeg with libopenmpt on PATH.')
    report(progress, None, 'Starting original MOD decoder')
    with tempfile.TemporaryDirectory(prefix='decode-', dir=tempdir) as scratch:
        path = Path(scratch) / 'original.wav'
        command = [ffmpeg, '-nostdin', '-v', 'error', '-y', '-i', str(source),
                   '-t', str(duration), '-ar', '44100', '-ac', '1', str(path)]
        run_decoder(command, progress)
        report(progress, None, 'Loading original audio')
        with wave.open(str(path), 'rb') as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise ValueError('FFmpeg returned an unexpected original playback format.')
            pcm = np.empty(wav.getnframes(), dtype='<i2')
            for offset in range(0, len(pcm), 262144):
                report(progress, None, 'Loading original audio')
                count = min(262144, len(pcm)-offset)
                pcm[offset:offset+count] = np.frombuffer(wav.readframes(count), dtype='<i2')
        return pcm
