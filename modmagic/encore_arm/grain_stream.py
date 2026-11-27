"""Encode complete voice updates as common tokens or tokens with literal offsets."""
from collections import Counter, defaultdict
from math import gcd


def encode(events, frames):
    if not events or events[0][0] > 0:
        events = [(0, {}), *events]
    counts = Counter()
    strides = defaultdict(int)
    maxima = defaultdict(int)
    for _, changes in events:
        for sid,gain,trigger,step,phase in changes.values():
            offset = phase >> 16 if trigger else 0
            note = (step,offset,sid,gain,trigger)
            counts[note] += 1
            if offset:
                strides[sid] = gcd(strides[sid],offset)
                maxima[sid] = max(maxima[sid],offset)

    def template(note):
        step,offset,sid,gain,trigger = note
        if not offset:
            return note
        # Trigger 2 reads one operand in stride units; 3 reads a literal halfword.
        if maxima[sid] <= 255 * strides[sid]:
            return (step,strides[sid],sid,gain,2)
        return (step,0,sid,gain,3)

    ids = {}
    for note in counts:
        token = template(note)
        ids.setdefault(token,len(ids))
    if len(ids)>256:
        return None
    # Spend spare one-byte IDs on the offsets that save the most stream bytes.
    literals = [n for n in counts if n[1]]
    literals.sort(key=lambda n: counts[n]*(template(n)[4]-1),reverse=True)
    for note in literals[:256-len(ids)]:
        ids[note] = len(ids)
    encodings = {}
    for note in counts:
        if note in ids:
            encodings[note] = bytes([ids[note]])
        else:
            token = template(note)
            offset = note[1]
            operand = bytes([offset//token[1]]) if token[4]==2 else offset.to_bytes(2,'little')
            encodings[note] = bytes([ids[token]])+operand
    data = bytearray()
    for i,(frame,changes) in enumerate(events):
        end = events[i+1][0] if i+1<len(events) else frames
        duration = end-frame
        data.extend((min(duration,255),sum(1<<c for c in changes)))
        for c in sorted(changes):
            sid,gain,trigger,step,phase = changes[c]
            data.extend(encodings[step,phase>>16 if trigger else 0,sid,gain,trigger])
        duration -= 255
        while duration>0:
            data.extend((min(duration,255),0))
            duration -= 255
    data.append(0)
    return list(ids),bytes(data),1
