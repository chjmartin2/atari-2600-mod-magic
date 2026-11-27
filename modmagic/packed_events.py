"""Recover the actual frame schedule of a host-rearranged cartridge."""
import struct

from .arm_player import EVENTS
from .event_codec import decode as decode_channel_lz
from .z_encoder import CandidateDoesNotFit


class UnplayableRewrite(CandidateDoesNotFit):
    """An explicit instruction sequence exceeds the current player's operands."""


def validate_voices(events, packets, frames):
    if not events or events[0][0] != 0 or set(events[0][1]) != set(range(4)):
        raise UnplayableRewrite('A rewritten program must initialize all four voices.')
    last = -1
    for frame, changes in events:
        if not last < frame < frames:
            raise UnplayableRewrite('Rewritten event frames must be unique and inside the song.')
        last = frame
        for ch, (sid, gain, trigger, step, phase) in changes.items():
            if (not 0 <= ch < 4 or not 0 <= sid < min(32, len(packets)) or not 0 <= gain <= 64
                    or trigger not in (0, 1) or not 0 <= step <= 0xffffffff):
                raise UnplayableRewrite('Rewritten voice exceeds a player field.')
            if frame == 0 and not trigger:
                raise UnplayableRewrite('A rewritten voice must reset its phase at song restart.')
            packet = packets[sid]
            count = len(packet.pcm)
            if not 0 <= packet.loop_start <= count or not 1 <= count <= 65535:
                raise UnplayableRewrite('Rewritten sample geometry exceeds the player table.')
            if trigger and (not 0 <= phase < count << 16 or phase & 65535):
                raise UnplayableRewrite('A rewritten trigger needs an integer offset inside the sample.')
            if packet.loop_start < count and step >= (count - packet.loop_start) << 16:
                raise UnplayableRewrite('Rewritten pitch can skip an entire sample loop.')


def canonical(events):
    # A phase operand has no effect on a held voice. Filter-only frames are
    # represented by the separate switch stream.
    return [(frame, {ch: (sid, gain, trigger, step, phase if trigger else 0)
                     for ch, (sid, gain, trigger, step, phase) in updates.items()})
            for frame, updates in events if updates]


def filter_changes(rows):
    result = {}
    previous = None
    for frame, state in sorted(rows.items()):
        if bool(state) != previous:
            result[frame] = previous = bool(state)
    return result


def decode(data):
    """Decode all three ordinary converter event formats, including legacy offsets."""
    start, header = struct.unpack_from('<II', data)
    if header & 0x40000000:
        events, switches, frames = decode_channel_lz(data, EVENTS)
        return canonical(events), filter_changes(switches), frames
    count = header & 0x7fffffff
    if count > 65536 or not 8 + 4 * count <= start - EVENTS < len(data):
        raise ValueError('Invalid packed pitch table or event address.')
    pitches = struct.unpack_from(f'<{count}I', data, 8)
    cursor = start - EVENTS
    dictionary = bool(header & 0x80000000)
    record_base = 8 + 4 * count
    voices = [(0, 0, 0)] * 4
    frames = 0
    events = []
    switches = {}

    def take(size):
        nonlocal cursor
        if cursor + size > len(data):
            raise ValueError('Incomplete event in packed schedule.')
        value = int.from_bytes(data[cursor:cursor + size], 'little')
        cursor += size
        return value

    while duration := take(1):
        if duration == 255:
            duration = take(2)
            if duration == 0:
                raise ValueError('Zero event duration.')
        mask = take(1)
        switches[frames] = bool(mask & 16)
        changes = {}
        for channel in range(4):
            if not mask & (1 << channel):
                continue
            sid, gain, pitch = voices[channel]
            phase = 0
            if dictionary:
                record = take(1)
                if record == 255:
                    sid, gain, pitch = take(1), take(1), take(2)
                else:
                    pos = record_base + 4 * record
                    if pos + 4 > start - EVENTS:
                        raise ValueError('Invalid event dictionary index.')
                    sid, gain, pitch = struct.unpack_from('<BBH', data, pos)
                trigger = int(bool(gain & 128))
                if sid & 128:
                    phase = take(2) << 16
                sid &= 127
                gain &= 127
            else:
                flags = take(1)
                if flags & 1:
                    sid = take(1)
                if flags & 2:
                    gain = take(1)
                if flags & 4:
                    pitch = take(1 if count <= 256 else 2)
                trigger = int(bool(flags & 8))
                if flags & 16:
                    phase = take(2) << 16
            if sid > 31 or gain > 64 or pitch >= count:
                raise ValueError('Invalid voice in packed schedule.')
            voices[channel] = (sid, gain, pitch)
            changes[channel] = (sid, gain, trigger, pitches[pitch], phase)
        if changes:
            events.append((frames, changes))
        frames += duration
    if cursor != len(data):
        raise ValueError('Bytes follow the end of the packed event schedule.')
    return events, filter_changes(switches), frames


def read_rewrite(rom, report):
    size = report['event_bytes']
    if not 0 < size <= len(rom) - EVENTS:
        raise ValueError('Invalid rewritten event length.')
    return decode(rom[EVENTS:EVENTS + size])
