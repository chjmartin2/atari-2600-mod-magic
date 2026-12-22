"""Budgeted Sample Score search. Quick remains the immutable quality anchor."""
from contextlib import closing
from types import SimpleNamespace

import numpy as np

from ..progress import report
from .pack import BANK_HEADER_BYTES, BANK_SIZE
from .score_bank import assemble, hist, prepare, preview
from .score_trace import RATE, render


def rate_choices(depth, anchor):
    # Retain the full Quick ladder for large banks. Denser ratios cost no ARM cycles.
    grid = (1, 4, 8, 16)[depth]
    return sorted({1, 2, 4, 8, 16, anchor} |
                  {grid / i for i in range(1, grid)})


def instrument_options(sample, weight, depth, anchor):
    if not np.any(weight):
        return [(0, 0., 1)]
    # Run exactly the same SoXR filter, packet selection and book training as export.
    single = SimpleNamespace(samples=[sample])
    x = np.arange(len(weight))
    original = sample.pcm.astype(float)
    options = []
    for div in rate_choices(depth, anchor):
        _, data, _, _, packets = prepare(single, (), [weight], [div])
        phase = np.floor(x * (16 / div)).astype(int)
        j = phase >> 4
        k = j + ((j & 127) != 127)
        decoded = data[1][j] + (data[1][k] - data[1][j]) * ((phase & 15) / 16)
        residual = decoded - original
        # A slope term prices loss of sharp attacks in addition to sample energy.
        loss = np.sum(weight * (residual**2 + .25 * np.diff(residual, prepend=residual[0])**2))
        options.append((len(packets), float(loss), div))
    return options


def allocations(rows, budget):
    """Multiple-choice knapsack in exact 64-byte packets, with one choice per voice sample."""
    cost = np.full(budget + 1, np.inf)
    cost[0] = 0
    history = []
    for row in rows:
        updated = np.full_like(cost, np.inf)
        which = np.full(len(cost), -1, dtype=np.int16)
        for i, (size, loss, _) in enumerate(row):
            if size > budget:
                continue
            alt = cost[:len(cost)-size] + loss
            better = alt < updated[size:]
            updated[size:][better] = alt[better]
            which[size:][better] = i
        history.append(which)
        cost = updated
    for end in np.argsort(cost, kind='stable'):
        if not np.isfinite(cost[end]):
            break
        cursor = end
        result = []
        for row, indices in zip(reversed(rows), reversed(history)):
            size, _, div = row[indices[cursor]]
            result.append(div)
            cursor -= size
        yield tuple(reversed(result))


def packed_size(bank):
    return BANK_HEADER_BYTES + len(bank[5]) + 64 * len(bank[4])


def candidates(mod, events, weights, base, depth, progress):
    ds = tuple(base[0][1:])
    rows = []
    for sid, (sample, weight, anchor) in enumerate(zip(mod.samples, weights, ds), 1):
        report(progress, None, f'Measuring decoded instrument {sid} of {len(ds)}')
        rows.append(instrument_options(sample, weight, depth, anchor))
    # Include small upgrades of the incumbent. This also explores alternatives
    # when a global minimum sacrifices an exposed instrument for a louder one.
    upgrades = []
    for i, row in enumerate(rows):
        size, error, _ = next(x for x in row if x[2] == ds[i])
        for new_size, new_error, div in row:
            if div < ds[i] and new_size-size <= (BANK_SIZE-packed_size(base))//64 + 2:
                upgrades.append((new_error-error, ds[:i]+(div,)+ds[i+1:]))
    budget = (BANK_SIZE-BANK_HEADER_BYTES-len(base[5]))//64
    plans = allocations(rows, budget)
    seen = {ds}
    tested = 0
    limit = (0, 2, 5, 10)[depth]
    def proposals():
        yield next(plans, ds)
        yield from (plan for _, plan in sorted(upgrades)[:limit//2])
        yield from plans
    for plan in proposals():
        if plan in seen:
            continue
        seen.add(plan)
        report(progress, None, 'Checking packed samples and variable-length score')
        bank = prepare(mod, events, weights, plan)
        try:
            packed = (*bank, *assemble(events, bank[0], bank[3]))
        except ValueError:
            # A rounded start can lie outside a retained packet. Never publish it.
            continue
        if packed_size(packed) <= BANK_SIZE:
            yield packed
            tested += 1
        if tested >= limit or len(seen) >= 32:
            break


def mix_gain(bank, events, length, blocks):
    model = preview(events, bank[0], bank[1], length, blocks)
    peak = float(np.quantile(abs(model), .9998))
    return max(1, min(65535, round(29.6 / peak))) if peak else 1


def decode(bank, length, gain):
    """Decode the actual byte stream with score_mix.c's phase, boundary and DAC rules."""
    _, _, books, _, chunks, stream, steps, addresses, _ = bank
    raw = np.frombuffer(b''.join(chunk for chunk, _ in chunks), np.uint8)
    symbols = np.column_stack((raw & 15, raw >> 4)).reshape(-1, 128)
    classes = np.array([group for _, group in chunks], dtype=int)
    pcm = np.asarray(books, dtype=np.int32).reshape(-1, 16)[classes[:, None], symbols].ravel()
    acc = np.zeros(length, dtype=np.int32)
    state = [[0, 0, 0, 0] for _ in range(4)]
    def advance(v, stop):
        start, phase, step, volume = v
        if volume and stop > start:
            for a in range(start, stop, 65536):
                ph = phase + np.arange(min(stop-a, 65536), dtype=np.int64)*step
                j = ph >> 16
                n = int(np.searchsorted(j, len(pcm)))
                j = j[:n]
                k = j + ((j & 127) != 127)
                acc[a:a+n] += (pcm[j]*16 + (pcm[k]-pcm[j])*((ph[:n]>>12)&15))*volume
                phase += len(ph)*step
            v[1] = phase
        v[0] = stop
    data = iter(stream)
    def operand(table):
        idx = next(data)
        return table[idx] if idx != 255 else next(data) + (next(data)<<8) + (next(data)<<16)
    t = 0
    for op in data:
        dt = op >> 5
        if dt == 7:
            shift = 0
            while True:
                b = next(data)
                dt += (b & 127) << shift
                if b < 128:
                    break
                shift += 7
        t += dt * 16
        v = state[op & 3]
        advance(v, min(length, t))
        if op & 4:
            v[3] = next(data)
        if op & 8:
            v[1] = operand(addresses) << 14
        if op & 16:
            v[2] = operand(steps)
    for v in state:
        advance(v, length)
    return np.clip(((acc >> 4) * gain + 32768) >> 16, -15, 15).astype(np.int8)


def cues(events, length):
    # Freeze loud, long appearances in each half before inspecting the contenders.
    end = [length]*4
    best = {}
    width = min(length, round(.5*RATE))
    for block, ch, sid, vol, _, _ in reversed(events):
        start = block*16
        duration = end[ch]-start
        end[ch] = start
        if sid and vol and duration > 0:
            key = sid, int(start*2 >= length)
            item = vol*vol*min(width, duration), min(start, length-width)
            best[key] = max(item, best.get(key, (0, 0)))
    groups = {}
    for (sid, _), (_, a) in sorted(best.items()):
        groups.setdefault(sid, []).append((a, a+width))
    return groups


def evaluate(original, groups, trials, progress, log):
    from ..dac import DUAL
    from ..musical_detail import DetailWatch
    from ..pareto_space import ParetoSpace, dominates
    from ..presence_metric import PresenceReference
    from ..z_context import ZRenderScorer
    from ..z_scoring import StandardSongScorer

    # Same fixed OpenMPT target for every trial, calibrated to the player's peak target.
    peak = float(np.quantile(abs(original), .9998))
    ref = np.clip(np.rint(original*(118.4/peak if peak else 1)), -128, 127).astype(np.int8)
    presence = {sid: [(a, b, PresenceReference(ref[a:b], RATE)) for a,b in spans]
                for sid, spans in groups.items()}
    log['reference_peak'] = peak
    log['cues'] = groups
    records = log['trials'] = []
    with closing(ParetoSpace(ref, RATE, groups, budget_bytes=BANK_SIZE)) as space, StandardSongScorer(ref, RATE) as z:
        for idx, (levels, size, divs, gain) in enumerate(trials):
            report(progress, None, f'Comparing full mix {idx+1} with OpenMPT')
            pcm = levels * np.int8(8)
            if not idx:
                watch = DetailWatch(ref, pcm, RATE, DUAL, groups, progress, dither=False)
            errors, worst = space.song_errors(pcm)
            axes = (*errors, float(z.score(pcm)))
            parts = {sid: sum(p.score(pcm[a:b]) for a,b,p in spans)/len(spans)
                     for sid, spans in presence.items()}
            loss = ZRenderScorer.balance_presence(parts)
            row = dict(rms=axes[0], mae=axes[1], level_db=axes[2], spectral_db=axes[3],
                       z=axes[4], worst=worst, presence=loss, per_instrument=parts,
                       divisors=divs, bytes=size, gain=gain)
            records.append(row)
            if idx:
                detail_ok = watch.preserves(winner_pcm, pcm)
                donors = [i for i in parts if divs[i-1] > winner['divisors'][i-1]
                          and parts[i] > winner['per_instrument'][i]+1e-9]
                better = dominates(axes, incumbent) or (axes == incumbent and size < winner['bytes'])
                row.update(detail_ok=detail_ok, donor_losses=donors, compared_to=selected)
                if not (better and detail_ok and not donors and loss <= winner['presence']+1e-9):
                    continue
            winner_pcm, incumbent, winner, selected = pcm, axes, row, idx
            log['selected'] = selected
        log['details'] = watch.summary(winner_pcm, RATE)
        log['lowest_z'] = min(range(len(records)), key=lambda i: records[i]['z'])
    return selected


def optimize(mod, events, blocks, base, depth, duration, work, progress):
    log = dict(depth=depth, selected=0, baseline_bytes=packed_size(base))
    if not depth or all(d == 1 for d in base[0]):
        log['reason'] = 'Quick' if not depth else 'All instruments already at full rate'
        return base, log
    from itertools import chain
    plans = candidates(mod, events, hist(mod, events, blocks), base, depth, progress)
    first = next(plans, None)
    if first is None:
        log['reason'] = 'No additional bank fits'
        return base, log
    report(progress, None, 'Rendering full OpenMPT reference')
    frames = blocks*16//524
    ref = render(mod.path, duration, frames, work, progress)
    if not np.any(ref):
        log['reason'] = 'Silent reference'
        return base, log
    gain = mix_gain(base, events, len(ref), blocks)
    def trials():
        for bank in chain((base, first), plans):
            yield decode(bank, len(ref), gain), packed_size(bank), bank[0][1:], gain
    try:
        chosen = evaluate(ref, cues(events, len(ref)), trials(), progress, log)
    except (OSError, RuntimeError) as error:
        from ..progress import Cancelled
        if isinstance(error, Cancelled):
            raise
        log.update(selected=0, reason=f'Keeping Quick because comparison failed: {error}')
        report(progress, None, log['reason'])
        return base, log
    if not chosen:
        log['reason'] = 'No challenger passed all quality checks'
        return base, log
    divs = log['trials'][chosen]['divisors']
    bank = prepare(mod, events, hist(mod, events, blocks), divs)
    return (*bank, *assemble(events, bank[0], bank[3])), log
