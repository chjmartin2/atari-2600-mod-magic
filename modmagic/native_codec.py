"""Native-time waveform dictionaries with measured, per-instrument quality gates.

Each 16-point block has a 16-bit dictionary byte offset. All dictionary points are
signed 8-bit samples. No decimation, interpolation, gain nibble, prediction
history, or SRAM decode buffer is used. The format word is dictionary length
in bytes (a multiple of 16, at least 256). Difficult blocks are stored verbatim
in the same dictionary. Raw PCM8 is the fallback when compression cannot meet
the requested quality or does not save space. This is NOT a 50:1 codec.
"""
from functools import lru_cache
import numpy as np

BLOCK = 16


def name(format_id):
    if format_id >= 256:
        return 'native8-dictionary'
    return 'vq16' if format_id == 16 else f'pcm{format_id}'


def decode(data, length, format_id):
    if not 256 <= format_id <= 65536 or format_id % 16 or length < 1 or len(data) != format_id + 2*((length+15)//16):
        raise ValueError('Invalid native dictionary payload')
    shapes = np.frombuffer(data[:format_id], dtype=np.int8).reshape(-1, BLOCK)
    offsets = np.frombuffer(data[format_id:], dtype='<u2')
    ids = offsets//16
    if np.any(offsets % 16) or np.any(ids >= len(shapes)):
        raise ValueError('Native dictionary index is out of range')
    return shapes[ids].ravel()[:length].astype(np.int16)


def quality(source, decoded):
    """Measure every point, including quiet local passages and the attack."""
    a = np.asarray(source, dtype=np.float64)
    b = np.asarray(decoded, dtype=np.float64)
    if a.shape != b.shape or not len(a):
        raise ValueError('Quality comparison requires equal nonempty signals')
    signal = float(np.sum(a*a)); error = float(np.sum((a-b)**2))
    snr = 120. if error == 0 else min(120., float(10*np.log10(max(signal, 1e-12)/error)))
    level = float(np.linalg.norm(b)/max(np.linalg.norm(a), 1e-12)) if signal else 1.
    # Overlapping windows prevent a good sustain from hiding a damaged attack
    # or short quiet melody. Sub-1-LSB RMS windows must stay within 1 LSB RMS.
    worst = 120.; low = 1.; high = 1.; quiet_error = 0.
    for start in range(0, len(a), 128):
        x = a[start:start+256]; y = b[start:start+256]
        energy = float(np.mean(x*x)); damage = float(np.mean((x-y)**2))
        if energy < 1.:
            quiet_error = max(quiet_error, damage**.5)
            continue
        worst = min(worst, 10*np.log10(energy/max(damage, 1e-12)))
        ratio = float(np.sqrt(np.mean(y*y)/energy))
        low = min(low, ratio); high = max(high, ratio)
    return dict(snr_db=snr, rms_ratio=level, worst_window_snr_db=float(worst),
                minimum_window_rms_ratio=low, maximum_window_rms_ratio=high,
                quiet_window_error=quiet_error)


def acceptable(metrics, target):
    return (metrics['snr_db'] >= target and
            metrics['worst_window_snr_db'] >= max(3., target-6.) and
            metrics['minimum_window_rms_ratio'] >= .8 and
            metrics['maximum_window_rms_ratio'] <= 1.25 and
            metrics['quiet_window_error'] <= 1.)


def _assign(blocks, shapes):
    ids = np.empty(len(blocks), dtype=np.uint8)
    energies = np.sum(shapes*shapes, axis=1)
    for start in range(0, len(blocks), 256):
        part = blocks[start:start+256]
        ids[start:start+len(part)] = (energies[None, :]-2*part@shapes.T).argmin(axis=1)
    return ids


@lru_cache(maxsize=64)
def encode(source, target_db=12.):
    """Return (dictionary byte count, payload), or (8, literal PCM).

    Incremental deterministic training reuses the smaller codebook. Local
    relative-error weights keep quiet material from losing to loud transients.
    Acceptance uses the exact integer decoder, not the training objective.
    """
    if not source or not np.isfinite(target_db) or not 6 <= target_db <= 30:
        raise ValueError('Native quality must be 6-30 dB; source must be nonempty')
    pcm = np.frombuffer(source, dtype=np.int8)
    blocks = np.pad(pcm.astype(float), (0, (-len(pcm)) % BLOCK)).reshape(-1, BLOCK)
    weights = 1/np.maximum(16., np.mean(blocks*blocks, axis=1))
    shapes = np.zeros((1, BLOCK)); ids = np.zeros(len(blocks), dtype=np.uint8)
    best = (8, source)
    for size in (16, 32, 64, 128, 256):
        if size*BLOCK+2*len(blocks) >= len(best[1]):
            break
        distance = np.sum((blocks-shapes[ids])**2, axis=1)
        while len(shapes) < size:
            point = blocks[int(np.argmax(distance*weights))]
            shapes = np.vstack((shapes, point))
            distance = np.minimum(distance, np.sum((blocks-point)**2, axis=1))
        for iteration in range(10):
            ids = _assign(blocks, shapes)
            updated = shapes.copy()
            for k in range(1, size):  # Shape zero represents exact silence.
                members = ids == k
                if members.any():
                    updated[k] = np.average(blocks[members], axis=0, weights=weights[members])
            updated = np.clip(np.rint(updated), -128, 127)
            if np.array_equal(updated, shapes):
                break
            shapes = updated
        ids = _assign(blocks, shapes)
        reconstructed = shapes[ids]
        energy = np.mean(blocks*blocks, axis=1)
        damage = np.mean((blocks-reconstructed)**2, axis=1)
        new_energy = np.mean(reconstructed*reconstructed, axis=1)
        # Literal escape blocks protect attacks, quiet tones, noise and every
        # local passage; one good sustain cannot pay for a bad short phrase.
        keep = ((damage <= np.maximum(1e-12, energy*10**(-target_db/10))) &
                (new_energy >= .8**2*energy) & (new_energy <= 1.25**2*energy))
        chosen = np.where(keep[:,None], reconstructed, blocks).astype(np.int8)
        dictionary, inverse = np.unique(chosen, axis=0, return_inverse=True)
        entries = max(16, len(dictionary))
        if entries > 4096:
            continue
        dictionary = np.pad(dictionary, ((0, entries-len(dictionary)), (0,0)))
        data = dictionary.tobytes()+(inverse*16).astype('<u2').tobytes()
        if len(data) < len(best[1]) and acceptable(quality(pcm, chosen.ravel()[:len(pcm)]), target_db):
            best = (entries*BLOCK, data)
    return best
