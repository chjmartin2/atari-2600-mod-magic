"""Pack referenced instrument regions and encode the four-voice score."""

from collections import Counter
import numpy as np
import soxr


def hist(mod, seq, N):
    usage = [np.zeros(len(x.pcm) + 8) for x in mod.samples]
    end = [N] * 4
    for start_block, c, s, v, pos, st in reversed(seq):
        n = (end[c] - start_block) * 16
        end[c] = start_block
        if s and n:
            a = min(len(usage[s - 1]) - 1, pos // 4)
            b = min(len(usage[s - 1]) - 1, int(pos / 4 + n * st / 65536) + 2)
            usage[s - 1][a] += v * v
            usage[s - 1][b] -= v * v
    return [np.cumsum(x)[: len(s.pcm)] for x, s in zip(usage, mod.samples)]


def prepare(mod, seq, weights, divisors):
    tables = []
    samples = [np.zeros(1)]
    divs = [1]
    maps = [None]
    chunks = []
    offset = 0
    for sid, s in enumerate(mod.samples, 1):
        div = divisors[sid - 1]
        if not np.any(weights[sid - 1] > 0):
            divs.append(div)
            samples.append(np.zeros(1))
            maps.append(np.zeros(0, dtype=int))
            tables.extend([0] * 64)
            continue
        pcm = (
            s.pcm.astype(float)
            if div == 1
            else soxr.resample(s.pcm.astype(float), 1, 1 / div)
        )
        # Non-integral divisors still map to integer output sample points.
        size = int(np.ceil(len(s.pcm) / div))
        pcm = np.pad(pcm, (0, max(0, size - len(pcm))))[:size]
        # A short note can fall entirely between two decimated points. Keep
        # every region that contains a referenced point, including the tail.
        edges = np.floor(np.arange(size) * div).astype(int)
        w = np.maximum.reduceat(weights[sid - 1], edges)
        if not float(div).is_integer():
            # A fractional boundary can bisect a referenced source point.
            w[1:] = np.maximum(w[1:], weights[sid - 1][edges[1:]])
        w = np.pad(w, (0, (-len(w)) % 128)).reshape(-1, 128)
        used = w.max(1) > 0
        used[1:] |= used[:-1] & (w[:-1, -1] > 0)
        pad = np.pad(pcm, (0, (-len(pcm)) % 128)).reshape(-1, 128)
        # Rescale each instrument's quiet and loud portions independently in 128-point packets.
        # Four selectable codebooks per instrument, ordered by packet RMS.
        strength = np.sqrt(np.mean(pad**2, axis=1))
        cuts = np.quantile(strength[used], (0.25, 0.55, 0.8))
        cls = np.searchsorted(cuts, strength)
        ix = np.zeros_like(pad, dtype="uint8")
        decoded = pad.copy()
        for group in range(4):
            sel = used & (cls == group)
            v = np.arange(-128, 128)
            counts = (
                np.bincount(
                    np.rint(pad[sel]).clip(-128, 127).astype(int).ravel() + 128,
                    minlength=256,
                )
                + 0.00001
            )
            cent = np.unique(
                np.r_[
                    np.interp(
                        np.linspace(0, 1, 16), np.cumsum(counts) / counts.sum(), v
                    ),
                    0,
                ]
            )
            cent = np.resize(cent, 16)
            for trial in range(12):
                ids = abs(v[:, None] - cent).argmin(1)
                for k in range(16):
                    ok = ids == k
                    if ok.any():
                        cent[k] = np.average(v[ok], weights=counts[ok])
            book = np.rint(cent).clip(-128, 127).astype("int8")
            book[np.argmin(abs(book.astype(float)))] = 0
            vals = abs(pad[sel, :, None] - book.astype(float)).argmin(2)
            ix[sel] = vals
            decoded[sel] = book[vals]
            tables.extend(book)
        samples.append(decoded.ravel())
        divs.append(div)
        # Store only blocks accessed by instructions, remapping start addresses at compile time.
        mapping = np.full(len(pad), -1)
        for k in np.flatnonzero(used):
            mapping[k] = offset
            offset += 128
            v = ix[k]
            chunks.append((bytes((v[::2] | v[1::2] << 4)), (sid - 1) * 4 + cls[k]))
        maps.append(mapping)
    return divs, samples, tables, maps, chunks


def varint(x):
    assert x >= 0
    a = bytearray()
    while x >= 128:
        a.append(128 + (x & 127))
        x >>= 7
    a.append(x)
    return a


def assemble(seq, divs, maps):
    # A bank address is in quarter sample points; rate is Q16 source points per output.
    seq2 = []
    lasts = [None] * 4
    freqs = Counter()
    addrs = Counter()
    for start_block, c, s, v, pos, st in seq:
        if s:
            di = divs[s]
            pos = min(round(pos / di), len(maps[s]) * 512 - 1)
            q = pos // 512
            if q < 0 or q >= len(maps[s]) or maps[s][q] < 0:
                raise ValueError(f"Instrument {s} has no packed audio at block {start_block}.")
            else:
                pos = int(maps[s][q]) * 4 + pos % 512
                st = round(st / di / 8) * 8
        if s == 0:
            st = v = pos = 0
        prev = lasts[c]
        address = s and (
            not prev
            or not prev[2]
            or s != prev[2]
            or abs(prev[3] + (start_block - prev[0]) * prev[4] / 1024 - pos) > 3
        )
        pitch = s and (not prev or not prev[2] or st != prev[4])
        volume = not prev or v != prev[1]
        if volume or address or pitch:
            if address:
                addrs[pos] += 1
            if pitch:
                freqs[st] += 1
            seq2.append(
                (
                    start_block,
                    c,
                    v if volume else None,
                    pos if address else None,
                    st if pitch else None,
                )
            )
            lasts[c] = (
                start_block,
                v,
                s,
                pos
                if address or not prev
                else prev[3] + (start_block - prev[0]) * prev[4] / 1024,
                st,
            )
    pt = [a for a, n in freqs.most_common(254)]
    at = [a for a, n in addrs.most_common(254)]
    pd = {v: k for k, v in enumerate(pt)}
    ad = {v: k for k, v in enumerate(at)}
    stream = bytearray()
    last = 0
    for start_block, c, v, pos, st in seq2:
        flag = c + 4 * (v is not None) + 8 * (pos is not None) + 16 * (st is not None)
        dt = start_block - last
        last = start_block
        stream.append(flag | min(dt, 7) * 32)
        if dt >= 7:
            stream.extend(varint(dt - 7))
        if v is not None:
            stream.append(v)
        for x, tab in [(pos, ad), (st, pd)]:
            if x is not None:
                stream.append(tab.get(x, 255))
                if x not in tab:
                    stream.extend(int(x).to_bytes(3, "little"))
    return bytes(stream), pt, at, len(seq2)


def preview(seq, divs, data, length, N):
    y = np.zeros(length + 16)
    grids = [np.arange(len(o), dtype=float) for o in data]
    ends = [N] * 4
    for start_block, c, s, v, pos, st in reversed(seq):
        n = min(ends[c] * 16, length) - start_block * 16
        ends[c] = start_block
        if s and v and n > 0:
            points = (pos / 4 + np.arange(n) * st / 65536) / divs[s]
            y[start_block * 16 : start_block * 16 + n] += np.interp(
                points, grids[s], data[s], right=0
            ) * (v / 32768)
    return y[:length]


def select_pages(seq, divs, maps, number, total_blocks, focus=None):
    # Model misses per voice, weighting sustained bursts more heavily than isolated reads.
    ends = [0] * 4
    traces = [[] for _ in range(4)]
    for start_block, c, s, v, pos, st in reversed(seq):
        h = ends[c] or total_blocks
        ends[c] = start_block
        if not s or not v:
            continue
        p = pos / 4 / divs[s]
        k = int(p // 128)
        if k >= len(maps[s]) or maps[s][k] < 0:
            continue
        q = maps[s][k] + p % 128
        step = st / 65536 / divs[s]
        start = start_block * 16
        end = h * 16
        b = int(q // 1024)
        events = [(start, b)]
        if step:
            while True:
                b += 1
                tm = start + int((b * 1024 - q) / step)
                if tm >= end:
                    break
                events.append((tm, b))
        traces[c].append(events)
    lanes = []
    for trace in traces:
        pairs = np.array([x for group in reversed(trace) for x in group], dtype=int)
        if pairs.size:
            lanes.append(pairs)
    hot = []
    for _ in range(number):
        misses = []
        for pairs in lanes:
            p = pairs[~np.isin(pairs[:, 1], hot)]
            if len(p):
                misses.append(p[np.r_[True, np.diff(p[:, 1]) != 0]])
        if not misses:
            break
        a = np.concatenate(misses)
        a = a[np.argsort(a[:, 0])]
        times = a[:, 0]
        load = np.searchsorted(times, times + 350) - np.searchsorted(times, times - 350)
        wt = (load / 3.0) ** 5 + 0.02
        if focus:
            for at in focus:
                wt += 100 * (abs(times - at) < 5000)
        hot.append(int(np.bincount(a[:, 1], weights=wt).argmax()))
    return hot
