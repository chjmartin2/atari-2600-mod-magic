"""Small, independently playable quality upgrades for an already packed arrangement."""
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .convert import Prepared
from .joint_rewrite import Rewrite
from . import native_codec
from .progress import report
from .section_trace import SectionBook
from .z_encoder import _pages, _source_at, _with_pages
from validation.trace_region_formats import PAGE, pcm_bytes, pcm_decode


@dataclass
class _Upgrade:
    sid: int
    target: int
    packet: Prepared
    option: object
    kind: str
    label: str
    benefit: float
    cost: int
    notes: tuple = ()

    def proposal(self, base):
        bank, options = base.prepared.copy(), base.sample_settings.copy()
        bank[self.target], options[self.target-1] = self.packet, self.option
        events = base.events
        if self.notes:
            edits = {frame: row.copy() for frame, row in events}
            for frame, channel, record, cut, add_return in self.notes:
                sid, gain, trigger, step, offset = record
                edits[frame][channel] = (self.target, gain, trigger, step, offset)
                if add_return:
                    # Both packets have the same source index, divisor and pitch.
                    # A held instrument switch keeps the fractional accumulator.
                    edits.setdefault(cut, {})[channel] = (sid, gain, 0, step, 0)
            events = sorted(edits.items())
        return Rewrite(self.label, self.kind, (self.sid,), bank, events, options, -self.cost, False)


def _editable(option):
    return not (option.locked or option.mute or option.force_codec or option.trace_reuse or option.codec == 'native')


def _literal(values, bits, loop_start, divide):
    data = pcm_bytes(values, bits)
    return Prepared(pcm_decode(data, len(values), bits), data, loop_start, bits, divide)


def _power(values):
    values = values.astype(np.float64, copy=False)
    return float(np.dot(values, values))


def _notes_by_sample(base):
    """Actual trigger-to-next-control spans. Intervening events on other channels are harmless."""
    notes = defaultdict(list)
    used = set()
    ends = [base.frames] * 4
    for frame, changes in reversed(base.events):
        for channel, record in changes.items():
            sid, gain, trigger, step, phase = record
            used.add(sid)
            if sid and trigger and gain and not (phase & 65535):
                notes[sid].append((frame, channel, record, ends[channel]))
            ends[channel] = frame
    return used, notes


def _attack_choices(base, sid, spare, target, notes, slack):
    sample = base.prepared[sid]
    points = len(sample.pcm)
    spf = base.report['samples_per_frame']
    # Try several packet sizes. Joins can compress cheaply alongside existing
    # controls, but the actual event encoder determines the final price.
    limits = sorted({min(points-1, max(1, slack // divisor)) for divisor in (1, 2, 4, 8)})
    residual = (target - sample.pcm).astype(float)
    energy = np.r_[0., np.cumsum(residual * residual)]
    normalizer = max(_power(target), 16. * points)
    seen = set()
    for limit in limits:
        original_joins = []
        all_joins = []
        for frame, channel, record, next_frame in notes:
            _, _, _, step, phase = record
            if phase >= limit << 16:
                continue
            frame_step = spf * step
            frames = next_frame - frame
            if frame_step:
                frames = min(frames, ((limit << 16) - phase) // frame_step)
            if not frames:
                continue
            cut = frame + frames
            end = max((phase >> 16)+1, (phase + frames*frame_step + 65535) >> 16)
            if energy[end] == energy[phase >> 16]:
                continue
            entry = (end, frame, channel, record, cut, cut < next_frame)
            all_joins.append(entry)
            if cut == next_frame:
                original_joins.append(entry)
        # The first option costs no new event frames. The other can restore
        # more attacks. Both preserve the old program after the next update.
        for group in (original_joins, all_joins):
            if not group:
                continue
            last = max(entry[0] for entry in group)
            key = (last, len(group), sum(entry[-1] for entry in group))
            if key in seen:
                continue
            seen.add(key)
            option = replace(base.sample_settings[spare-1], codec='pcm', bits=8, divide=sample.divide)
            packet = _literal(target[:last], 8, last, sample.divide)
            uses = tuple(entry[1:] for entry in group)
            # Relative source error and share of note onsets are a cheap
            # ordering heuristic. Promotion uses the continuous Atari mix.
            gain = energy[last] / normalizer * len(uses) / len(notes)
            yield _Upgrade(sid, spare, packet, option, 'restore attack',
                           f'Restore PCM8 attack of sample {sid} ({last} points, {len(uses)} plays)',
                           gain, last + key[2], uses)


def _page_choices(base, sid, target, slack, depth):
    sample = base.prepared[sid]
    if not isinstance(sample.trace_book, SectionBook):
        return
    pages = _pages(sample)
    directory = 4 + 2*len(pages) if sample.trace_book.fixed_points else 0
    normalizer = max(_power(target), 16. * len(target))
    choices = []
    for i, (_, existing) in enumerate(pages):
        begin = i * PAGE
        values = target[begin:begin+PAGE]
        before = _power(values - sample.pcm[begin:begin+len(values)])
        if not before:
            continue
        for mode, bits in ((6, 4), (7, 8)):
            raw = pcm_bytes(values, bits)
            delta = len(raw) - len(existing)
            if delta + directory > slack + 3:
                continue
            benefit = before - _power(values - pcm_decode(raw, len(values), bits))
            if benefit > 0:
                choices.append((benefit / max(1, delta + directory), i, (mode, raw), delta, benefit))
    choices.sort(key=lambda row: -row[0])
    groups = [[row] for row in choices[:2+depth]]
    # Also allocate several upgrades within this instrument's shared directory.
    budget = slack - directory
    chosen, changed = [], set()
    for row in choices:
        _, i, _, delta, _ = row
        if i not in changed and delta <= budget:
            chosen.append(row)
            changed.add(i)
            budget -= delta
    if len(chosen) > 1:
        groups.append(chosen)
    for group in groups:
        updated = pages.copy()
        for _, i, content, _, _ in group:
            updated[i] = content
        packet = _with_pages(sample, updated)
        if packet is None:
            continue
        indices = ','.join(str(i+1) for _, i, _, _, _ in group)
        yield _Upgrade(sid, sid, packet, base.sample_settings[sid-1], 'restore Trace pages',
                       f'Restore sample {sid} Trace pages {indices}', sum(r[-1] for r in group) / normalizer,
                       len(packet.packed)-len(sample.packed))


def _native_choices(sample, option, sid, target, slack):
    """Replace imperfect dictionary blocks with literal originals, at 16 bytes per new shape."""
    length = len(target)
    blocks = np.pad(target, (0, -length % 16)).reshape(-1, 16)
    baseline = np.pad(sample.pcm, (0, -length % 16)).reshape(-1, 16)
    errors = np.sum((blocks.astype(float) - baseline)**2, axis=1)
    signals = np.maximum(256., np.sum(blocks.astype(float)**2, axis=1))
    normalizer = max(_power(target), 16.*length)
    header = sample.packed[:sample.bits]
    indexes = np.frombuffer(sample.packed[sample.bits:], dtype='<u2')
    offsets = {header[i:i+16]: i for i in range(0, len(header), 16)}
    # Literal repeats cost one dictionary row, however many blocks reference it.
    groups = defaultdict(list)
    for i in np.flatnonzero(errors):
        groups[blocks[i].astype(np.int8).tobytes()].append(i)
    if not groups:
        return
    rows = [(raw, ids, float(errors[ids].sum()), float((errors[ids]/signals[ids]).sum()))
            for raw, ids in groups.items()]
    # An existing identical shape only needs a selector change. Use unreferenced
    # slots for new literals before growing the dictionary; keep matching shapes.
    unused = sorted(set(range(0, len(header), 16)) - set(indexes) -
                    {offsets[raw] for raw in groups if raw in offsets})
    max_new = min(slack//16, (65536-len(header))//16)
    room = len(unused) + max_new
    limits = {0, 1, (room+1)//2, room}
    seen = set()
    for rank in (2, 3):
        ordered = sorted(rows, key=lambda row: -row[rank])
        for limit in sorted(limits):
            added = 0
            dictionary = bytearray(header)
            indices = indexes.copy()
            gain = 0.
            for raw, ids, error, _ in ordered:
                if raw in offsets:
                    where = offsets[raw]
                elif added < min(limit, room):
                    where = unused[added] if added < len(unused) else len(dictionary)
                    dictionary[where:where+16] = raw
                    added += 1
                else:
                    continue
                indices[ids] = where
                gain += error
            if not gain:
                continue
            data = bytes(dictionary) + indices.tobytes()
            if data in seen:
                continue
            seen.add(data)
            bits = len(dictionary)
            pcm = native_codec.decode(data, length, bits)
            if option.codec == 'native' and not native_codec.acceptable(native_codec.quality(target, pcm), option.quality_db):
                continue
            packet = replace(sample, pcm=pcm, packed=data, bits=bits)
            changed = np.count_nonzero(indexes != indices)
            yield _Upgrade(sid, sid, packet, option, 'restore dictionary blocks',
                           f'Restore {changed} native blocks of sample {sid}', gain/normalizer, bits-sample.bits)


def quality_upgrades(mod, settings, base, *, priorities=(), depth=1, progress=None):
    """Yield real-codec proposals. Their physical price and quality are decided by packing and mixing."""
    slack = 32768 - base.report['used_bytes']
    if slack <= 0:
        return
    used, notes = _notes_by_sample(base)
    ids = [sid for sid in dict.fromkeys([*priorities, *sorted(used)]) if sid in used and sid]
    spare_slots = [sid for sid, option in enumerate(base.sample_settings, 1)
                   if sid <= 31 and sid not in used and _editable(option)]
    # Prefer an empty original slot. A sample unused throughout the emitted
    # arrangement is also safe to replace when all 31 original slots are named.
    spare = min(spare_slots, key=lambda sid: (len(mod.samples[sid-1].pcm) > 0, sid), default=None)
    by_instrument = {}
    for sid in ids:
        option = base.sample_settings[sid-1]
        sample = base.prepared[sid]
        if option.locked or option.force_codec or option.trace_reuse or option.mute or not len(mod.samples[sid-1].pcm):
            continue
        report(progress, None, f'Pricing quality upgrades for sample {sid} with {slack:,} free bytes')
        source = _source_at(mod, sid, settings, option, divide=sample.divide)
        if source is None or len(source.pcm) < len(sample.pcm):
            continue
        target = source.pcm[:len(sample.pcm)]
        before = _power(target - sample.pcm)
        if before == 0:
            continue
        normalizer = max(_power(target), 16.*len(target))
        if sample.bits >= 256:
            offers = list(_native_choices(sample, option, sid, target, slack))
        else:
            offers = []
        if option.codec == 'native':
            if offers:
                by_instrument[sid] = sorted(offers, key=lambda item: (-item.benefit, item.cost))
            continue
        for bits in (4, 8):
            packet = _literal(target, bits, sample.loop_start, sample.divide)
            benefit = before - _power(target - packet.pcm)
            delta = len(packet.packed)-len(sample.packed)
            # Existing shared storage can make packet length a poor byte-price.
            # A containing packet can make even a huge replacement affordable.
            if benefit <= 0 or (delta > slack+3 and not any(packet.packed in p.packed for p in base.prepared)):
                continue
            revised = replace(option, codec='pcm', bits=bits, divide=sample.divide)
            offers.append(_Upgrade(sid, sid, packet, revised, 'restore sample precision',
                                   f'Restore sample {sid} as PCM{bits}', benefit/normalizer, delta))
        offers.extend(_page_choices(base, sid, target, slack, depth))
        if spare and notes[sid]:
            offers.extend(_attack_choices(base, sid, spare, target, notes[sid], slack))
        if offers:
            by_instrument[sid] = sorted(offers, key=lambda item: (-item.benefit, item.cost))
    # Interleave full restorations with economical literal alternatives.
    # Their source-error rankings differ, and a cheaper packet can leave
    # enough space for a second instrument. Never charge these estimates as
    # the occupied size or use them to decide a full-song quality trade.
    efficient = [max((o for o in offers if o.kind != 'restore attack'),
                     key=lambda o: o.benefit / max(1, o.cost), default=offers[0])
                 for offers in by_instrument.values()]
    efficient.sort(key=lambda o: -o.benefit / max(1, o.cost))
    emitted = set()
    for index in range(max((len(v) for v in by_instrument.values()), default=0)):
        layer = [offers[index] for offers in by_instrument.values() if index < len(offers)]
        layer.sort(key=lambda item: (-item.benefit, item.cost))
        if index == 0:
            layer = [item for pair in zip(layer, efficient) for item in pair]
        for item in layer:
            if id(item) not in emitted:
                emitted.add(id(item))
                yield item.proposal(base)
