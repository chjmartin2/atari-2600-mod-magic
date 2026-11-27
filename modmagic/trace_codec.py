"""Global 24-bit waveform selectors for the experimental 192-point codec."""
import struct

import numpy as np

FORMAT = 24
TRANSFORM_FORMAT = 25
EXTENDED_FORMAT = 26
HALF_STRIDE_FORMAT = 27
TRACE_FORMATS = (FORMAT, TRANSFORM_FORMAT, EXTENDED_FORMAT, HALF_STRIDE_FORMAT)
POOL_SIZE = 2048
POOL_MASK = POOL_SIZE - 1
RUN = 48
BLOCK = 4 * RUN
HEADER = POOL_SIZE + 3 * 8 * 2
TRANSFORM_HEADER = HEADER + 16 * 4
DEFAULT_SKIPS = ((0, 1, 2, 4, 8, 16, 32, 64),) * 3
REVERSE_MODE = 13
EXTENDED_REVERSE_MODES = (9, 12)
DOUBLE_MODE, HALF_MODE = 14, 15
FLAT_GAINS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
TRANSFORMS = tuple((gain,)*4 for gain in FLAT_GAINS) + (
    (-5,)*4, (5,)*4, (2, 4, 6, 8), (8, 6, 4, 2),
)
HALF_STRIDE_TRANSFORMS = TRANSFORMS[:14] + (TRANSFORMS[15], (5,)*4)
EXTENDED_TRANSFORMS = tuple((gain,)*4 for gain in (1,2,3,4,5,7,10,16)) + TRANSFORMS[12:] + (
    (-5,)*4, (2,7,7,2), (5,)*4, (5,)*4,
)
EXTENDED_NAMES = ('invert', 'reverse', 'rise', 'fall', 'inverted reversal', 'center peak', 'double stride', 'half stride')


def reverse_modes(extended):
    return EXTENDED_REVERSE_MODES if extended else (REVERSE_MODE,)


def make_book(pool, skips, transforms=None):
    if len(pool) != POOL_SIZE or len(skips) != 3 or any(
            len(row) != 8 or len({int(x) & POOL_MASK for x in row}) != 8 for row in skips):
        raise ValueError('A trace book needs 2,048 waveform bytes and eight distinct skips per join.')
    book = bytes(pool) + struct.pack('<24H', *(int(x) & POOL_MASK for row in skips for x in row))
    if transforms is not None:
        if np.shape(transforms) != (16, 4) or np.any(np.abs(np.asarray(transforms, np.int32)) > 16):
            raise ValueError('Trace transforms require 16 sets of four signed gains in -16..16.')
        book += struct.pack('<64b', *(int(gain) for row in transforms for gain in row))
    return book


def pack_codes(codes):
    values = np.asarray(codes)
    if (values.ndim != 1 or values.dtype.kind not in 'iu' or
            np.any(values < 0) or np.any(values >= 1 << 24)):
        raise ValueError('Trace selectors must be 24-bit words.')
    return (values.astype(np.uint32)[:, None] >> np.array([0, 8, 16], dtype=np.uint32)).astype(np.uint8).tobytes()


def addresses(codes, skips):
    codes = np.asarray(codes, dtype=np.int32)
    offsets = np.stack([np.asarray(row, dtype=np.int32)[(codes >> (11 + 3 * j)) & 7]
                        for j, row in enumerate(skips)], axis=1)
    prefix = np.pad(np.cumsum(offsets, axis=1), ((0, 0), (1, 0)))
    return ((codes[:, None] & POOL_MASK) + np.arange(BLOCK) +
            np.repeat(prefix, RUN, axis=1)) & POOL_MASK


def source_addresses(codes, skips, extended=False, *, half_stride=False):
    points = addresses(codes, skips)
    if extended or half_stride:
        mode = codes >> 20
        relative = np.arange(BLOCK)%RUN
        if extended:
            points[mode == DOUBLE_MODE] += relative
        points[mode == HALF_MODE] -= (relative+1)//2
        points &= POOL_MASK
    return points


def pool_points(pool, points, mode, extended=False):
    values = pool[points].astype(np.int32)
    if extended and mode == HALF_MODE:
        odd = np.arange(points.shape[-1])%2 == 1
        values[..., odd] = (values[..., odd]+pool[(points[..., odd]+1)&POOL_MASK])>>1
    return values


def decode_blocks(pool, skips, codes, transforms=None, *, extended=False, half_stride=False):
    mode = codes >> 20
    points = source_addresses(codes, skips, extended, half_stride=half_stride)
    values = pool[points].astype(np.int32)
    if extended or half_stride:
        half = mode == HALF_MODE
        values[half] = pool_points(pool, points[half], HALF_MODE, True)
    if transforms is None:
        return (values * (mode+1)[:, None]) >> 4
    scaled = (values * np.repeat(np.asarray(transforms)[mode], RUN, axis=1)) >> 4
    backward = np.isin(mode, reverse_modes(extended))
    scaled[backward] = scaled[backward, ::-1]
    return scaled


def decode(payload, length, *, transformed=False, extended=False, half_stride=False):
    transformed = transformed or extended or half_stride
    header = TRANSFORM_HEADER if transformed else HEADER
    if length < 1 or len(payload) != header + 3 * ((length + BLOCK - 1) // BLOCK):
        raise ValueError('Invalid trace sample length.')
    book = payload[:header]
    pool = np.frombuffer(book, dtype=np.int8, count=POOL_SIZE).astype(np.int16)
    skips = np.frombuffer(book, dtype='<u2', offset=POOL_SIZE, count=24).reshape(3, 8)
    transforms = np.frombuffer(book, np.int8, offset=HEADER).reshape(16, 4) if transformed else None
    raw = np.frombuffer(payload, dtype=np.uint8, offset=header).reshape(-1, 3).astype(np.int32)
    codes = raw @ np.array([1, 256, 65536], dtype=np.int32)
    pcm = decode_blocks(pool, skips, codes, transforms, extended=extended, half_stride=half_stride).astype(np.int16)
    return pcm.ravel()[:length].copy()
