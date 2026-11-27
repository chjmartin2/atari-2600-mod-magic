"""Nominal TIA register-sum quantization on the cartridge's signed mixer scale."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VolumeDAC:
    shift: int
    minimum: int
    maximum: int
    preview_step: int
    pcm8_step: int

    @property
    def initial_carry(self):
        return 1 << (self.shift - 1)

    def quantize(self, mixed, dither, carry):
        """Return signed DAC levels, next error-feedback remainder and clip count."""
        if dither and len(mixed):
            total = np.cumsum(mixed, dtype=np.int64) + carry
            levels = np.diff(total >> self.shift, prepend=0)
            carry = int(total[-1]) % (1 << self.shift)
        else:
            levels = mixed >> self.shift
        clipped = np.count_nonzero((levels < self.minimum) | (levels > self.maximum))
        return np.clip(levels, self.minimum, self.maximum), carry, int(clipped)

    def render_levels(self, raw, dither, output):
        carry = self.initial_carry
        clipped = 0
        for start in range(0, len(raw), 262144):
            chunk = raw[start:start + 262144]
            levels, carry, count = self.quantize(chunk, dither, carry)
            output[start:start + len(chunk)] = levels
            clipped += count
        return clipped

    def pcm8(self, preview, *, validate=False):
        pcm = np.asarray(preview)
        if validate and (pcm.dtype.kind != 'i' or pcm.dtype.itemsize < 2
                or np.any(pcm % self.preview_step)
                or np.any(pcm < self.minimum * self.preview_step)
                or np.any(pcm > self.maximum * self.preview_step)):
            raise ValueError('Expected final Atari renderer output on the selected TIA volume steps.')
        return (pcm // self.preview_step * self.pcm8_step).astype(np.int8)


SINGLE = VolumeDAC(10, -8, 7, 3500, 16)
DUAL = VolumeDAC(9, -16, 14, 1750, 8)


def volume_dac(dual_volume):
    return DUAL if dual_volume else SINGLE
