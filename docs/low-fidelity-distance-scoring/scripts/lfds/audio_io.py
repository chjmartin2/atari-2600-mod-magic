"""Read aligned renders and map them all to the same digital PCM8 scale."""

from dataclasses import dataclass
import math
from pathlib import Path
import wave

import numpy as np


@dataclass
class AudioInput:
    path: Path
    samples: np.ndarray  # Mono float at digital full scale, or native signed PCM8.
    rate_hz: float
    channels: int
    encoding: str

    @property
    def frames(self):
        return len(self.samples)


def _check_channels(channels, path):
    if channels not in (1, 2):
        raise ValueError(f"{path}: {channels} channels. Supply a mono or stereo render with a known downmix.")


def _mono(samples, channels):
    if channels == 1:
        return samples.reshape(-1)
    return samples.reshape(-1, channels).mean(axis=1, dtype=np.float64)


def _read_wave(path):
    with wave.open(str(path), "rb") as reader:
        channels = reader.getnchannels()
        _check_channels(channels, path)
        frames = reader.getnframes()
        rate = reader.getframerate()
        width = reader.getsampwidth()
        if width not in (1, 2, 3, 4):
            raise ValueError(f"{path}: unsupported integer PCM sample width of {width} bytes.")
        raw = reader.readframes(frames)
    if len(raw) != frames * channels * width:
        raise ValueError(f"{path}: truncated WAV sample data.")

    if width == 1:
        samples = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128
    elif width == 3:
        # Sign-extend the high byte of each packed little-endian 24-bit sample.
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        high = octets[:, 2].view(np.int8).astype(np.int32)
        samples = (high << 16) | (octets[:, 1].astype(np.int32) << 8) | octets[:, 0]
    else:
        samples = np.frombuffer(raw, dtype=f"<i{width}")
    mono = _mono(samples, channels) / (1 << (8 * width - 1))
    return AudioInput(path, mono, rate, channels, f"WAV PCM{8 * width}")


def _read_soundfile(path):
    try:
        import soundfile as sf
    except (ImportError, OSError) as exc:
        raise ValueError(
            f"{path}: this format requires the soundfile package and its libsndfile decoder. "
            "Install soundfile in the scorer environment or export an integer PCM WAV."
        ) from exc
    try:
        with sf.SoundFile(str(path)) as reader:
            channels = reader.channels
            _check_channels(channels, path)
            frames = len(reader)
            samples = reader.read(dtype="float64", always_2d=True)
            if len(samples) != frames:
                raise ValueError(f"{path}: truncated audio sample data.")
            if not np.isfinite(samples).all():
                raise ValueError(f"{path}: input audio contains non-finite samples.")
            return AudioInput(path, _mono(samples, channels), reader.samplerate, channels,
                              f"{reader.format} {reader.subtype}")
    except sf.LibsndfileError as exc:
        raise ValueError(f"{path}: libsndfile could not decode this recording ({exc}).") from exc


def read_audio(path, *, npy_rate=None):
    """Read one render; the required clock for a headerless-rate .npy is in Hz."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Audio file does not exist: {path}")
    if path.suffix.lower() == ".npy":
        if npy_rate is None or not math.isfinite(npy_rate) or npy_rate <= 0:
            raise ValueError(f"{path}: signed PCM8 .npy input requires its positive source sample rate in Hz.")
        samples = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(samples, np.ndarray):
            samples.close()  # An archive disguised as .npy.
            raise ValueError(f"{path}: expected a .npy array.")
        if samples.ndim != 1 or samples.dtype != np.int8:
            raise ValueError(f"{path}: expected a one-dimensional signed int8 .npy array.")
        audio = AudioInput(path, samples, float(npy_rate), 1, "NumPy signed PCM8")
    elif path.suffix.lower() in (".wav", ".wave"):
        try:
            audio = _read_wave(path)
        except wave.Error:
            # Python's wave module reads integer PCM. libsndfile also handles
            # IEEE float, some compressed WAV variants, and extended headers.
            audio = _read_soundfile(path)
        except EOFError as exc:
            raise ValueError(f"{path}: truncated WAV header.") from exc
    else:
        audio = _read_soundfile(path)
    if not audio.frames or audio.rate_hz <= 0:
        raise ValueError(f"{path}: expected nonempty audio with a positive source sample rate.")
    return audio


def prepare_pcm8(source, target_rate, *, reference_frames=None, reference_clock=None):
    """Apply fixed full scale and the shared analysis clock. Return PCM8 and provenance."""
    if not math.isfinite(target_rate) or target_rate <= 160:
        raise ValueError("The LFDS analysis rate must be finite and greater than 160 Hz.")
    if reference_frames is not None:
        original_frames, original_rate = reference_clock or (reference_frames, target_rate)
        if original_rate == source.rate_hz:
            matched = original_frames == source.frames
        else:
            # Two independently sampled versions of the same interval can
            # each round their endpoint by half a native sample.
            ref_frame_delta = abs(source.frames * original_rate / source.rate_hz - original_frames)
            tolerance = 0.5 * (original_rate / source.rate_hz + 1)
            matched = ref_frame_delta <= tolerance + 4 * math.ulp(float(original_frames))
        if not matched:
            raise ValueError(
                f"{source.path}: duration mismatch ({source.frames} frames at {source.rate_hz:g} Hz; "
                f"reference {original_frames} at {original_rate:g} Hz). "
                "Export the same interval and align the starts before scoring."
            )
    resample = source.rate_hz != target_rate
    samples = source.samples
    if resample:
        import soxr
        if samples.dtype == np.int8:
            samples = samples.astype(np.float64) / 128.0
        samples = soxr.resample(samples, source.rate_hz, target_rate, quality="HQ")
    if not len(samples):
        raise ValueError(f"{source.path}: input is shorter than one sample on the analysis clock.")
    end_adjustment = 0 if reference_frames is None else reference_frames - len(samples)
    if end_adjustment > 0:
        samples = np.pad(samples, (0, end_adjustment), mode="edge")
    elif end_adjustment < 0:
        samples = samples[:reference_frames]
    saturated = 0
    if samples.dtype != np.int8:
        # Use the original fixed calibration, including round-to-even and the
        # positive-rail limit. This preserves gain differences between renders.
        scaled = np.rint(samples * 128)
        saturated = int(np.count_nonzero((scaled < -128) | (scaled > 127)))
        samples = np.clip(scaled, -128, 127).astype(np.int8)
    info = dict(path=str(source.path), encoding=source.encoding, source_rate_hz=source.rate_hz,
                source_frames=source.frames, channels=source.channels, analysis_rate_hz=target_rate,
                analysis_frames=len(samples), resampling="soxr HQ" if resample else "none",
                channel_mix="(L + R) / 2" if source.channels == 2 else "mono",
                endpoint_adjustment_frames=end_adjustment, saturated_pcm8_frames=saturated)
    return np.ascontiguousarray(samples), info
