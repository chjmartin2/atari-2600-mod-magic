"""Render the original tracker voices and load a fixed-scale mono PCM16 target."""
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import tempfile
import wave

import numpy as np
import soxr

from .original_playback import bundled_decoder, render_openmpt_raw, run_decoder
from .progress import report

RATE = 48000
_CACHE_BYTES = 512 * 1024 * 1024
_CACHE_NAME = re.compile(r'([0-9a-f]{64})\.([0-9a-f]{64})\.wav')
_RENDER_METHOD = 'FFmpeg/libopenmpt 192 kHz stereo mix, signed16, equal-channel mono, SoXR to 48 kHz PCM16'


def _file_hash(path, progress, message='Checking reference source'):
    digest = sha256()
    with path.open('rb') as handle:
        while block := handle.read(1024 * 1024):
            report(progress, None, message)
            digest.update(block)
    return digest.hexdigest()


def _load(path, start, end, progress):
    with wave.open(str(path), 'rb') as wav:
        if wav.getparams()[:3] != (1, 2, RATE):
            raise ValueError('The OpenMPT reference must be mono 48 kHz, 16-bit PCM WAV.')
        first = round(start * RATE)
        past = min(wav.getnframes(), round(end * RATE)) if end else wav.getnframes()
        if not 0 <= first < past:
            raise ValueError('The selected passage lies outside the OpenMPT reference.')
        wav.setpos(first)
        samples = np.empty(past - first, dtype=np.float32)
        for i in range(0, len(samples), 262144):
            report(progress, None, 'Loading 48 kHz reference')
            n = min(262144, len(samples)-i)
            block = np.frombuffer(wav.readframes(n), dtype='<i2')
            if len(block) != n:
                raise ValueError('Incomplete PCM data in the OpenMPT reference.')
            samples[i:i+n] = block * np.float32(1 / 32768)
    return samples


def _downsample(raw, path, progress):
    """Fold the signed16 192 kHz mix to mono and decimate continuously."""
    if not raw.stat().st_size or raw.stat().st_size % 4:
        raise ValueError('OpenMPT returned an incomplete stereo mix.')
    converter = soxr.ResampleStream(192000, RATE, 1, dtype='float32', quality='HQ')
    with raw.open('rb') as stream, wave.open(str(path),'wb') as writer:
        writer.setparams((1,2,RATE,0,'NONE','not compressed'))
        while True:
            report(progress, None, 'Downsampling the 192 kHz source mix')
            data = stream.read(4 * 262144)
            stereo = np.frombuffer(data, dtype='<i2').reshape(-1, 2)
            mono = np.add(stereo[:, 0], stereo[:, 1], dtype=np.float32) * np.float32(1 / 65536)
            output = converter.resample_chunk(mono, last=not data)
            writer.writeframesraw(np.clip(np.rint(output*32768),-32768,32767).astype('<i2').tobytes())
            if not data:
                break


def _cache_root():
    override = os.environ.get('MODMAGIC_CACHE_DIR')
    base = Path(override) if override else Path(tempfile.gettempdir()) / 'ModMagic'
    return base / 'OpenMPT48-v1'


def _render_key(ffmpeg, source_hash, duration, progress):
    # The Windows distribution bundles the demuxer into the executable. Also
    # invalidate if shared components beside the executable have changed.
    executable = Path(ffmpeg).resolve()
    binary_hash = _file_hash(executable, progress, 'Checking OpenMPT renderer')
    libraries = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                 for p in sorted(executable.parent.glob('*.dll'))]
    recipe = (_RENDER_METHOD, 'HQ', soxr.__version__, soxr.__libsoxr_version__,
              str(executable), binary_hash, libraries, source_hash, duration)
    if executable.name.lower() == 'openmpt123.exe':
        recipe += ('pcm16-wave-file-v1',)
    return sha256(repr(recipe).encode()).hexdigest()


def _publish(path, cache, key, wav_hash):
    try:
        if path.stat().st_size > _CACHE_BYTES:
            return
        cache.mkdir(parents=True, exist_ok=True)
        destination = cache / f'{key}.{wav_hash}.wav'
        if path.stat().st_dev == cache.stat().st_dev:
            os.replace(path, destination)
        else:
            # A user-selected cache can be on another drive. Publish only a
            # complete WAV, even if another conversion is reading that drive.
            with tempfile.TemporaryDirectory(prefix='incoming-', dir=cache) as scratch:
                staging = Path(scratch) / 'reference.wav'
                shutil.copyfile(path, staging)
                os.replace(staging, destination)
        entries = [(p.stat(), p) for p in cache.glob('*.wav') if _CACHE_NAME.fullmatch(p.name)]
        total = 0
        for stat, entry in sorted(entries, key=lambda item: item[0].st_mtime_ns, reverse=True):
            total += stat.st_size
            if total > _CACHE_BYTES:
                entry.unlink(missing_ok=True)
    except OSError:
        pass  # Optional disk cache. Another worker may also have evicted an entry.


def _generated_reference(source, source_hash, duration, settings, progress):
    ffmpeg = shutil.which('ffmpeg')
    decoder = ffmpeg or bundled_decoder()
    if not decoder:
        raise ValueError('Rendering an OpenMPT reference needs the bundled decoder or FFmpeg with libopenmpt.')
    cache = _cache_root()
    key = None
    try:
        key = _render_key(decoder, source_hash, duration, progress)
        for entry in cache.glob(f'{key}.*.wav'):
            match = _CACHE_NAME.fullmatch(entry.name)
            if not match:
                continue
            wav_hash = match[2]
            if settings.reference_wav_sha256 and wav_hash != settings.reference_wav_sha256:
                continue
            if _file_hash(entry, progress, 'Verifying cached OpenMPT reference') == wav_hash:
                pcm = _load(entry, settings.start, settings.end, progress)
                os.utime(entry, None)
                return pcm, wav_hash, True
    except OSError:
        pass  # A cache miss or eviction always falls back to rendering.

    with tempfile.TemporaryDirectory(prefix='openmpt48-') as scratch:
        path = Path(scratch) / 'reference.wav'
        raw = Path(scratch) / 'mix192.s16'
        # -sample_rate before -i controls libopenmpt itself; -ar alone would
        # render voices at the demuxer default then resample that mix.
        if ffmpeg:
            run_decoder([ffmpeg,'-nostdin','-v','error','-y','-f','libopenmpt',
                     '-sample_rate','192000','-layout','stereo','-i',str(source),
                     '-t',str(duration),'-c:a','pcm_s16le','-f','s16le',str(raw)],progress)
        else:
            render_openmpt_raw(decoder, source, duration, 192000, 2, raw, progress)
        _downsample(raw, path, progress)
        wav_hash = _file_hash(path, progress, 'Checking rendered OpenMPT reference')
        if settings.reference_wav_sha256 and wav_hash != settings.reference_wav_sha256:
            raise ValueError('OpenMPT WAV checksum differs from the saved reference.')
        samples = _load(path, settings.start, settings.end, progress)
        if _file_hash(source, progress) != source_hash:
            raise ValueError('The MOD changed while OpenMPT was rendering. Reopen the song and convert again.')
        if key:
            _publish(path, cache, key, wav_hash)
    return samples, wav_hash, False


def load_reference(mod, timeline, settings, progress=None):
    """A supplied WAV represents the full original song. Excerpts use its wall clock."""
    source = Path(mod.path)
    source_hash = _file_hash(source, progress)
    if settings.reference_mod_sha256 and source_hash != settings.reference_mod_sha256:
        raise ValueError('This OpenMPT reference belongs to a different source MOD.')
    if settings.reference_wav:
        path = Path(settings.reference_wav)
        method = 'supplied full-song PCM16 master'
        wav_hash = _file_hash(path, progress)
        if settings.reference_wav_sha256 and wav_hash != settings.reference_wav_sha256:
            raise ValueError('OpenMPT WAV checksum differs from the saved reference.')
        samples = _load(path, settings.start, settings.end, progress)
        cache_hit = False
    else:
        method = _RENDER_METHOD if shutil.which('ffmpeg') else _RENDER_METHOD.replace('FFmpeg/', 'openmpt123/')
        samples, wav_hash, cache_hit = _generated_reference(source, source_hash, timeline.duration, settings, progress)
    proof = dict(source_mod_sha256=source_hash, wav_sha256=wav_hash, method=method,
                 cache_hit=cache_hit,
                 rate_hz=RATE, bits=16, channels=1, frames=len(samples), start_seconds=settings.start,
                 normalized_pcm_sha256=sha256(samples).hexdigest())
    return samples, proof
