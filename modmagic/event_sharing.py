"""Share EVC3 channel dictionaries and streams without changing the cartridge decoder."""
from functools import lru_cache
from itertools import permutations
import struct

from . import event_codec


def _rows(data, address, count, bits):
    mask = (1 << bits) - 1
    rows = []
    for i in range(count):
        pos, shift = divmod(i * bits, 8)
        size = (bits + shift + 7) // 8
        word = int.from_bytes(data[address+pos:address+pos+size], "little")
        rows.append((word >> shift) & mask)
    return rows


def _pack_rows(rows, bits):
    out = bytearray()
    word = pending = 0
    for row in rows:
        word |= row << pending
        pending += bits
        while pending >= 8:
            out.append(word & 255)
            pending -= 8
            word >>= 8
    if pending:
        out.append(word)
    return out


def _layout(rows, bits):
    # A band's record IDs are private. Arrange common rows at the adjoining
    # borders, preserving an addressable start (even record index for 20 bits).
    sets = [set(table) for table in rows]
    best = None
    for order in permutations(range(4)):
        common = [sets[a] & sets[b] for a,b in zip(order, order[1:])]
        for priority in ((0,2,1), (1,0,2)):
            borders = [set() for _ in range(3)]
            for i in priority:
                shared = common[i].copy()
                if i:
                    shared -= borders[i-1]
                if i < 2:
                    shared -= borders[i+1]
                if bits == 20 and shared and (len(rows[order[i]]) - len(shared)) % 2:
                    shared.remove(max(shared))
                borders[i] = shared
            length = sum(len(t) for t in rows) - sum(len(edge) for edge in borders)
            if bits == 20:
                length += sum(not borders[i] and len(rows[order[i]])%2 for i in range(3))
            if best is None or length < best[0]:
                best = length, order, borders
    _, order, borders = best
    merged = []
    offsets = [0]*4
    tables = [None]*4
    for i,channel in enumerate(order):
        left = borders[i-1] if i else set()
        right = borders[i] if i < 3 else set()
        if bits == 20 and not left and len(merged)%2:
            merged.append(0)
        start = len(merged)-len(left)
        middle = [entry for entry in rows[channel] if entry not in left and entry not in right]
        table = sorted(left) + middle + sorted(right)
        tables[channel] = table
        offsets[channel] = start * bits // 8
        merged.extend(table[len(left):])
    return _pack_rows(merged,bits), offsets, tables


def _translate_literals(stream, old, new):
    # A bijective relabelling preserves every LZ match and its history
    # distance. Remap only literal payload bytes; the ARM runs the same tokens.
    ids = {row:i for i,row in enumerate(new)}
    mapping = bytearray(range(256))
    for i,row in enumerate(old):
        mapping[i] = ids[row]
    result = bytearray(stream)
    index = 0
    while index < len(stream):
        command = stream[index]
        index += 1
        if command < 128:
            end = index + command + 1
            result[index:end] = stream[index:end].translate(mapping)
            index = end
        else:
            index += 1
    return bytes(result)


def _translate_pairs(stream, old, new, window):
    # For 16-bit IDs a token can start mid-ID. Reuse each old match where
    # the translated bytes still match; emit only the broken parts literally.
    raw = event_codec.decompress(stream,window)
    ids = {row:i for i,row in enumerate(new)}
    lookup = [ids[row].to_bytes(2,"little") for row in old]
    mapped = b"".join(lookup[index] for (index,) in struct.iter_unpack("<H",raw))
    out = bytearray()
    literals = bytearray()
    def flush():
        for start in range(0,len(literals),128):
            chunk = literals[start:start+128]
            out.append(len(chunk)-1)
            out.extend(chunk)
        literals.clear()
    i = pos = 0
    while i < len(stream):
        code = stream[i]
        i += 1
        if code < 128:
            size = code+1
            literals.extend(mapped[pos:pos+size])
            i += size
            pos += size
        else:
            distance = stream[i]+1
            i += 1
            end = pos+(code&127)+3
            while pos < end:
                start = pos
                while pos < end and mapped[pos]==mapped[pos-distance]:
                    pos += 1
                count = pos-start
                if count >= 3:
                    flush()
                    out.extend((128+count-3,distance-1))
                else:
                    literals.extend(mapped[start:pos])
                if pos < end:
                    literals.append(mapped[pos])
                    pos += 1
    flush()
    return bytes(out)


def _put(data, blob, minimum, align=1):
    start = data.find(blob, minimum)
    while start >= 0:
        if start % align == 0:
            return start
        start = data.find(blob, start+1)
    while len(data) % align:
        data.append(0)
    start = len(data)
    data.extend(blob)
    return start


@lru_cache(maxsize=32)
def share_event_tables(stream, base):
    """Return a smaller, independently decoded EVC3 representation when possible."""
    if len(stream) < event_codec.HEADER or int.from_bytes(stream[:4],"little") != event_codec.MAGIC:
        return stream
    info = event_codec.information(stream,base)
    descriptors = info["descriptors"]
    # The regular packer puts private tables after a shared wait table. Taking
    # its explicit end, rather than the first channel pointer, also supports
    # calls on an already shared representation.
    wait_addr = descriptors[0][4]
    if any(d[4] != wait_addr or d[5] != descriptors[0][5] for d in descriptors):
        return stream
    prefix_end = wait_addr - base + 2 * descriptors[0][5]
    data = bytearray(stream[:prefix_end])
    bits = 20 if info["packed20"] else 48 if info["wide"] and not info["packed24"] else 24
    rows = [_rows(stream,desc[2]-base,desc[3],bits) for desc in descriptors]
    roots = [stream[origin-base:origin-base+n] for origin,n,*_ in descriptors]
    packed, offsets, shared_rows = _layout(rows,bits)
    start = _put(data,packed,prefix_end,2 if bits==48 else 1)
    locations = [start + offset for offset in offsets]
    if info["wide_ids"]:
        roots = [_translate_pairs(raw,a,b,info["history_bytes"]//4)
                 for raw,a,b in zip(roots,rows,shared_rows,strict=True)]
    else:
        roots = [_translate_literals(raw,a,b) for raw,a,b in zip(roots,rows,shared_rows,strict=True)]
    root_addresses = [0]*4
    for ch in sorted(range(4),key=lambda c:-len(roots[c])):
        root_addresses[ch] = _put(data,roots[ch],prefix_end)
    if len(data)%2:
        data.append(0)
    filter_start = info["filter_address"]-base
    # The standard header addresses a terminated halfword stream.
    filter_end = filter_start
    while struct.unpack_from("<H",stream,filter_end)[0]:
        filter_end += 2
    struct.pack_into("<I",data,24,base+len(data))
    data.extend(stream[filter_start:filter_end+2])
    for ch,desc in enumerate(descriptors):
        struct.pack_into("<6I",data,40+24*ch,base+root_addresses[ch],len(roots[ch]),
                         base+locations[ch],desc[3],desc[4],desc[5])
    if len(data) >= len(stream):
        return stream
    result = bytes(data)
    if event_codec.decode(result,base) != event_codec.decode(stream,base):
        raise AssertionError("Shared EVC3 dictionaries changed the decoded performance.")
    return result
