"""Recover four voices from isolated OpenMPT renders of amplitude and phase probes."""

import shutil
import numpy as np
import soxr
from ..original_playback import bundled_decoder, render_openmpt_raw, run_decoder
from ..progress import report
from ..audio import FPS

RATE = FPS * 524


def render(source, duration, frames, work, progress):
    path = work / "probe.s16"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        run_decoder(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "libopenmpt",
                "-sample_rate",
                "192000",
                "-layout",
                "stereo",
                "-i",
                str(source),
                "-t",
                str(duration),
                "-f",
                "s16le",
                str(path),
            ],
            progress,
        )
    else:
        decoder = bundled_decoder()
        if not decoder:
            raise ValueError(
                "Sample Score requires FFmpeg with libopenmpt or the bundled OpenMPT decoder."
            )
        render_openmpt_raw(decoder, source, duration, 192000, 2, path, progress)
    pcm = np.fromfile(path, "<i2").reshape(-1, 2).mean(axis=1, dtype=np.float32) / 32768
    out = soxr.resample(pcm, 192000, RATE) if len(pcm) else pcm
    n = frames * 524
    return np.pad(out[:n], (0, max(0, n - len(out))))


def median3(x):
    padded = np.pad(x, (1, 1), mode="edge")
    return np.median(np.stack((padded[:-2], x, padded[2:])), axis=0)


def trace(mod, channel, duration, frames, work, progress):
    data = bytearray(mod.path.read_bytes())
    end = 1084 + len(mod.patterns) * 1024
    for i in range(1084, end, 4):
        if (i - 1084) // 4 % 4 == channel:
            continue
        fx = data[i + 2] & 15
        param = data[i + 3]
        keep = fx in (11, 13, 15) or (fx == 14 and param >> 4 in (0, 6, 14))
        data[i : i + 4] = bytes((0, 0, fx if keep else 0, param if keep else 0))
    source = work / "probe.mod"

    def play(kind, period=1, shift=0):
        offset = end
        for sid, s in enumerate(mod.samples, 1):
            size = len(s.pcm)
            if kind == "phase":
                v = (
                    np.rint(
                        115 * np.cos((np.arange(size) + shift) * 2 * np.pi / period)
                    )
                    .astype("int8")
                    .tobytes()
                )
            else:
                v = bytes([(100 if kind == "gain" else sid * 4 - 64) & 255]) * size
            data[offset : offset + size] = v
            offset += size
        source.write_bytes(data)
        report(progress, None, f"Measuring voice {channel + 1} · {kind}")
        return render(source, duration, frames, work, progress)[::8].copy()

    dc = play("gain")
    if np.max(dc) < 0.00001:
        return []
    sid = np.rint((play("instrument") / (dc + 1e-12) * 100 + 64) / 4).clip(0, 31)
    gain = dc / 100
    sid = np.where(gain > 0.0000009, sid, 0)
    pos = None
    for period in (262144, 8192, 512, 32):
        x = play("phase", period)
        y = play("phase", period, -period / 4)
        angle = np.arctan2(y, x).astype(np.float64) * period / (2 * np.pi)
        pos = angle if pos is None else angle + period * np.rint((pos - angle) / period)
    return fit_runs(mod, sid, pos.astype("float32"), gain, (frames * 524 + 15) // 16)


def fit_runs(mod, sid, pos, g, N):
    # Estimate a representative voice state at the center of each 16-output block.
    sid = median3(sid)[1::2]
    gain = np.clip(np.rint(median3(g)[1::2] * 32768), 0, 64).astype(int)
    p = pos[1::2].astype(float)
    n = min(len(p), N)
    sid = np.pad(sid, (0, N - n))
    gain = np.pad(gain, (0, N - n))
    p = np.pad(p, (0, N - n))
    sid[gain == 0] = 0
    gain[sid == 0] = 0
    for i, s in enumerate(mod.samples, 1):
        err = (sid == i) & ((p < -2) | (p >= len(s.pcm)) | (len(s.pcm) == 0))
        sid[err] = 0
        gain[err] = 0
    dp = np.diff(p)
    bad = (dp < -0.35) | (dp > 45)
    change = (sid[1:] != sid[:-1]) | (gain[1:] != gain[:-1]) | ((sid[1:] != 0) & bad)
    edges = np.r_[0, np.flatnonzero(change) + 1, N]
    runs = []

    def piece(start_block, h):
        s = int(sid[start_block])
        v = int(gain[start_block])
        m = h - start_block
        if s == 0:
            runs.append((start_block, h, 0, 0, 0, 0))
            return
        q = p[start_block:h]
        if m >= 4:
            # Endpoints near a trigger can contain both notes during the mixer ramp.
            q1 = 1 if m >= 8 else 0
            q2 = m - q1
            x = np.arange(q1, q2)
            xc = x - x.mean()
            slope = np.dot(xc, q[q1:q2]) / np.dot(xc, xc)
            anchor = q[q1:q2].mean() - slope * x.mean()
            errors = abs(q - (anchor + slope * np.arange(m)))
            if m >= 10 and errors[2:-2].max() > 0.42:
                split = 2 + np.argmax(errors[2:-2])
                pending.extend(((start_block + split, h), (start_block, start_block + split)))
                return
        else:
            slope = (
                np.median(np.diff(q))
                if m > 1
                else (dp[start_block] if start_block < len(dp) and 0 < dp[start_block] < 45 else 4)
            )
            anchor = q[0]
        slope = max(0, min(45, slope))
        start = min(len(mod.samples[s-1].pcm)-1, max(0, anchor - slope * 0.5))
        runs.append((start_block, h, s, v, int(round(start * 4)), int(round(slope / 16 * 65536))))

    pending = list(reversed(list(zip(edges, edges[1:]))))
    while pending:
        start_block, h = pending.pop()
        piece(start_block, h)
    return merge_transitions(np.array(runs, dtype=np.int64), N)


def merge_transitions(old, N):
    take = old[:, 1] - old[:, 0] >= 3
    good = old[take].copy()
    if not len(good):
        return old
    for j in range(len(good)):
        start_block = 0 if j == 0 else (good[j - 1, 1] + good[j, 0]) // 2
        delta = int(good[j, 0] - start_block)
        good[j, 4] = max(0, good[j, 4] - round(good[j, 5] * delta / 1024))
        good[j, 0] = start_block
        if j:
            good[j - 1, 1] = start_block
    good[-1, 1] = N
    return good
