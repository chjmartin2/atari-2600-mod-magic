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
            raise ValueError(stderr.decode(errors='replace')[-1500:] or f'{Path(command[0]).name} exited with code {child.returncode}.')


def bundled_decoder():
    path = Path(__file__).resolve().parents[1] / 'native/openmpt123/openmpt123.exe'
    return path if path.is_file() else None


def render_openmpt_raw(decoder, source, duration, rate, channels, path, progress):
    # Windows openmpt123 can transcode stdout as text. Its WAV writer preserves PCM.
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        wav = Path(scratch) / 'source.wav'
        run_decoder([str(decoder), '--batch', '--quiet', '--no-float', '--dither', '0',
                     '--samplerate', str(rate), '--channels', str(channels), '--end-time',
                     str(duration), '-o', str(wav.resolve()), '--', str(Path(source).resolve())], progress)
        with wave.open(str(wav), 'rb') as reader, path.open('wb') as out:
            if reader.getparams()[:3] != (channels, 2, rate):
                raise ValueError('OpenMPT returned an unexpected source WAV format.')
            # The decoder completes the current block at the requested endpoint.
            remaining = min(reader.getnframes(), round(duration * rate))
            while remaining:
                report(progress, None, 'Loading OpenMPT audio')
                frames = min(remaining, 262144)
                data = reader.readframes(frames)
                if len(data) != frames * channels * 2:
                    raise ValueError('OpenMPT returned an incomplete source WAV.')
                out.write(data)
                remaining -= frames


def decode_original(source, duration, tempdir, *, progress=None):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        decoder = bundled_decoder()
        if decoder is None:
            raise ValueError('Original playback needs the bundled OpenMPT decoder or FFmpeg with libopenmpt.')
        with tempfile.TemporaryDirectory(prefix='decode-', dir=tempdir) as scratch:
            raw = Path(scratch) / 'original.s16'
            render_openmpt_raw(decoder, source, duration, 44100, 1, raw, progress)
            return np.fromfile(raw, dtype='<i2')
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
