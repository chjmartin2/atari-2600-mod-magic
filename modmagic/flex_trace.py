"""Self-describing waveform patterns with a shared, circular signed-byte pool."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
import struct

import numpy as np

from .trace_codec import TRANSFORMS

FORMAT = 28
TAG = 3 << 30
POOL_SIZES = (128, 256, 512, 1024, 2048, 4096, 8192)
PATTERN_POINTS = tuple(range(16, 513, 4))
SELECTOR_BYTES = (1, 2, 3, 4)
DESCRIPTOR_BYTES = 28
ROM_SIZE = 32768


@dataclass(frozen=True)
class Geometry:
    pool_size: int
    points: int
    width: int

    def __post_init__(self):
        if (type(self.pool_size) is not int or self.pool_size not in POOL_SIZES or
                type(self.points) is not int or self.points not in PATTERN_POINTS or
                type(self.width) is not int or self.width not in SELECTOR_BYTES):
            raise ValueError('Trace needs a 128–8,192 byte power-of-two pool, 16–512 points in multiples of four, and a 1–4 byte selector.')

    @property
    def run(self):
        return self.points // 4

    @property
    def mode_bits(self):
        return (2, 3, 4, 4)[self.width - 1]

    @property
    def start_bits(self):
        available = 8 * self.width - self.mode_bits - (3 if self.width > 1 else 0)
        return min(self.pool_size.bit_length() - 1, available)

    @property
    def start_shift(self):
        return self.pool_size.bit_length() - 1 - self.start_bits

    @property
    def skip_bits(self):
        return min(5, (8 * self.width - self.start_bits - self.mode_bits) // 3)

    @property
    def skip_count(self):
        return 1 << self.skip_bits

    @property
    def mode_shift(self):
        return self.start_bits + 3 * self.skip_bits

    @property
    def gains(self):
        if self.width == 1:
            return ((4,)*4, (8,)*4, (12,)*4, (16,)*4)
        if self.width == 2:
            return tuple((g,)*4 for g in (4, 8, 12, 16)) + TRANSFORMS[12:]
        return TRANSFORMS

    @property
    def reverse_mode(self):
        return {1: 255, 2: 5}.get(self.width, 13)

    @property
    def descriptor_size(self):
        return DESCRIPTOR_BYTES + 4 * len(self.gains) + 6 * self.skip_count

    def stream_size(self, points):
        return self.width * ((points + self.points - 1) // self.points)


class WideGeometry(Geometry):
    """Three-byte selectors with absolute addresses in a 32 KiB ROM."""

    def __post_init__(self):
        if self.pool_size != ROM_SIZE or self.width != 3 or self.points not in PATTERN_POINTS:
            raise ValueError('ROM-wide Trace needs 32 KiB, three-byte selectors and legal slice lengths.')


class AlignedWideGeometry(WideGeometry):
    """Experimental full 24-bit menu: 14 starts + 3*2 joins + 4 modes.

    Starts are even ROM addresses. Odd bytes remain reachable within runs and
    through odd skips. The existing descriptor/player already supports this.
    """
    @property
    def start_bits(self):
        return 14


@dataclass(frozen=True)
class Book:
    geometry: Geometry
    pool: bytes
    skips: tuple

    def descriptor(self, address):
        g = self.geometry
        gains = bytes(v & 63 for mode in g.gains for v in mode)
        lookup = DESCRIPTOR_BYTES + len(gains)
        header = struct.pack('<5I8B', address, g.points, (65536 + g.points - 1) // g.points,
                             (1 << g.start_bits) - 1, g.pool_size - 1, g.width,
                             g.start_shift, g.start_bits, g.skip_bits, g.skip_count - 1,
                             g.mode_shift, g.run, lookup)
        # The reverse mode is encoded as the only flag in gain byte 0.
        # Stored gains fit in six signed bits, so bit 6 remains available.
        if g.reverse_mode != 255:
            reverse = 4 * g.reverse_mode
            gains = gains[:reverse] + bytes([gains[reverse] | 64]) + gains[reverse+1:]
        return header + gains + struct.pack(f'<{3*g.skip_count}H', *(x for row in self.skips for x in row))


def bytes_for_codes(geometry, codes):
    values = np.asarray(codes, dtype=np.uint32)
    shifts = 8 * np.arange(geometry.width, dtype=np.uint32)
    return (values[:, None] >> shifts).astype(np.uint8).tobytes()


def read_codes(geometry, selectors):
    raw = np.frombuffer(selectors, np.uint8).reshape(-1, geometry.width)
    return np.bitwise_or.reduce(raw.astype(np.uint32) << (8 * np.arange(geometry.width, dtype=np.uint32)), axis=1)


def route_addresses(g, skips, codes):
    codes = np.asarray(codes, dtype=np.uint32)
    starts = ((codes & ((1 << g.start_bits) - 1)) << g.start_shift).astype(np.int32)
    offsets = [np.asarray(row, dtype=np.int32)[(codes >> (g.start_bits+i*g.skip_bits)) & (g.skip_count-1)]
               for i,row in enumerate(skips)]
    prefix = np.pad(np.cumsum(offsets, axis=0).T, ((0, 0), (1, 0)))
    addresses = starts[:, None] + np.arange(g.points) + np.repeat(prefix, g.run, axis=1)
    return addresses & (g.pool_size - 1)


def decode_blocks(book, codes):
    g = book.geometry
    modes = codes >> g.mode_shift
    pool = np.frombuffer(book.pool, dtype=np.int8).astype(np.int16)
    addresses = route_addresses(g, book.skips, codes)
    values = (pool[addresses] * np.repeat(np.asarray(g.gains)[modes], g.run, axis=1)) >> 4
    reverse = modes == g.reverse_mode
    values[reverse] = values[reverse, ::-1]
    return values.astype(np.int16)


def decode(book, selectors, points):
    if len(selectors) != book.geometry.stream_size(points):
        raise ValueError('Invalid flexible Trace selector stream length.')
    return decode_blocks(book, read_codes(book.geometry, selectors)).ravel()[:points].copy()


@lru_cache(maxsize=1024)
def seed_skips(g):
    pool_mask = g.pool_size - 1
    menu = [0, -g.run, 1, -1, 2, -2, 4, -4, 8, -8, 16, -16, g.run, 2*g.run,
            3*g.run, -2*g.run]
    values = {}
    for offset in chain(menu,range(g.pool_size)):
        values[offset & pool_mask] = None
        if len(values) == g.skip_count:
            break
    return (tuple(values),) * 3
