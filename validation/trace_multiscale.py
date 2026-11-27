"""Offline multiscale target score for the frozen-codebook listening experiment."""
import numpy as np

from validation.reselect_trace import decode, quantize


class WindowScore:
    def __init__(self, length, rate, target, backing):
        self.length = length
        self.hop = length // 4
        self.taper = np.hanning(length).astype(np.float32)
        self.scale = 2 / (length * np.sum(self.taper**2))
        self.windows = np.lib.stride_tricks.sliding_window_view(np.arange(target.shape[-1]), length)[::self.hop]
        # The longer window separates low and mid vocal harmonics. The short
        # window gives extra weight to high-frequency changes at attacks.
        bands = [125, 375, 625, 875, 1250, 1750, 2500, 3500, 4800, 6500, 7600]
        if length > 128:
            bands = [62, 125, 218, 312, 437, 562, 718, 875, 1062, 1280,
                     1530, 1840, 2200, 2630, 3150, 3800, 4570, 5480, 6570, 7600]
        self.bins = np.searchsorted(np.fft.rfftfreq(length, 1/rate), bands)
        self.importance = np.interp(bands, [60, 200, 700, 2200, 4500, 7600],
                                    [.35, .75, 1.25, 1.4, 1., .35]).astype(np.float32)
        ref = self.features(target[:, self.windows])
        power = np.exp(ref[0])
        mask = np.exp(self.features(backing[:, self.windows])[0])
        # A fixed reference/backing threshold makes inaudible regions count
        # less. Raising the candidate's own level cannot raise its threshold.
        self.weight = self.importance * power / (power + .35*mask + .025)
        self.ref = ref

    def features(self, frames):
        centered = frames.astype(np.float32) - np.mean(frames, axis=-1, keepdims=True, dtype=np.float32)
        fft = np.fft.rfft(centered*self.taper, axis=-1)
        p = np.add.reduceat(fft.real**2 + fft.imag**2, self.bins, axis=-1) * self.scale
        power = np.log(p+.008)
        level = np.log(np.sum(centered**2*self.taper**2, axis=-1)/np.sum(self.taper**2)+.035)
        return power, level

    def parts(self, frames, track, windows):
        power, level = self.features(frames)
        ref_power, ref_level = (x[track, windows] for x in self.ref)
        weight = self.weight[track, windows]
        absolute = power-ref_power
        # Measure formant/harmonic shape separately from the overall envelope.
        # Fit a level offset in log power within each frame for the shape term.
        shape = absolute-np.sum(absolute*weight, axis=-1, keepdims=True)/np.maximum(
            np.sum(weight, axis=-1, keepdims=True), .01)
        spectrum = np.sum((shape**2 + .22*absolute**2)*weight, axis=(-1,-2))/len(self.bins)
        envelope = np.sum((level-ref_level)**2, axis=-1)
        if self.length == 128:
            slopes = np.diff(level, axis=-1)-np.diff(ref_level, axis=-1)
            slopes = slopes**2*(np.diff(windows) == 1)
            attack = np.sum(slopes, axis=-1)
        else:
            attack = np.zeros_like(envelope)
        return spectrum, envelope, attack


class PhraseScore:
    def __init__(self, ids, gains, focus_ranges, native, baseline, rate):
        focus = focus_ranges[ids]
        self.gains = np.stack((gains, gains*focus)).astype(np.int32)
        self.ids = ids
        mixed_reference = np.where(focus, native[ids], baseline[ids])
        self.target = quantize(np.sum(mixed_reference*self.gains, axis=-1))
        backing = quantize(np.sum(baseline[ids]*gains*~focus, axis=-1))
        self.windows = [WindowScore(n, rate, self.target, np.stack((backing, np.zeros_like(backing))))
                        for n in (128, 512)]
        self.track_weights = (1., 1.5)
        self.normalizer = np.maximum(np.mean(self.target.astype(np.float32)**2, axis=-1), .3)

    def raw(self, pcm):
        return np.sum(pcm[self.ids]*self.gains, axis=-1, dtype=np.int32)

    def objective(self, raw):
        dac = quantize(raw)
        error = dac.astype(np.float64)-self.target
        loss = (np.sum(error**2, axis=-1)*.30 + .12*np.sum(np.diff(error, axis=-1)**2, axis=-1))/self.normalizer
        for track in range(len(loss)):
            for window in self.windows:
                frames = dac[track, window.windows]
                parts = window.parts(frames, track, np.arange(len(frames)))
                factors = (.30, .22, .25) if window.length == 128 else (.75, .20, 0.)
                loss[track] += window.hop*sum(v*w for v,w in zip(parts, factors, strict=True))
        return float(loss @ self.track_weights)

    def metric(self, raw):
        dac = quantize(raw)
        result = {}
        for track, label in enumerate(('mix', 'focus')):
            dt = dac[track].astype(np.int32)-self.target[track]
            terms = dict(waveform=float(np.mean(dt**2)/self.normalizer[track]),
                         continuity=float(np.mean(np.diff(dt)**2)/self.normalizer[track]))
            for window in self.windows:
                frames = dac[track, window.windows]
                part = window.parts(frames, track, np.arange(len(frames)))
                for name, value in zip(('spectrum', 'envelope', 'attack'), part, strict=True):
                    terms[f'{window.length}_{name}'] = float(value/len(frames))
            result[label] = terms
        return result

    def choose(self, raw, dac, start, size, waves):
        t, ch = np.nonzero((self.ids >= start) & (self.ids < start+size) & (self.gains[0] != 0))
        changed, inverse = np.unique(t, return_inverse=True)
        point = self.ids[t, ch]-start
        differences = (waves[:, point]-waves[:1, point]).astype(np.int32)
        cost = np.zeros(len(waves), np.float64)
        deltas = []
        for track, track_weight in enumerate(self.track_weights):
            delta = differences*self.gains[track, t, ch]
            if len(changed) != len(t):
                duplicate = np.zeros((len(waves), len(changed)), np.int32)
                np.add.at(duplicate, (slice(None), inverse), delta)
                delta = duplicate
            deltas.append(delta)
            predicted = quantize(raw[track, changed]+delta)
            err = predicted-self.target[track, changed]
            cost += track_weight*.30*np.sum(err.astype(np.float32)**2, axis=-1)/self.normalizer[track]
            diff = np.pad(predicted-dac[track, changed], ((0, 0), (0, 1)))

            def locate(indices):
                position = np.searchsorted(changed, indices)
                position[changed[np.minimum(position, len(changed)-1)] != indices] = len(changed)
                return position

            edges = np.unique(np.concatenate((changed, changed+1)))
            edges = edges[(edges > 0) & (edges < dac.shape[-1])]
            old_error = dac[track, edges]-dac[track, edges-1]-self.target[track, edges]+self.target[track, edges-1]
            edge_error = old_error+diff[:, locate(edges)]-diff[:, locate(edges-1)]
            cost += track_weight*.12*np.sum(edge_error.astype(np.float32)**2, axis=-1)/self.normalizer[track]
            for window in self.windows:
                indices = np.unique((changed[:, None]//window.hop - np.arange(4)).ravel())
                # Include the frames on each side when scoring onset slopes.
                if window.length == 128:
                    indices = np.unique(np.concatenate((indices-1, indices, indices+1)))
                indices = indices[(indices >= 0) & (indices < len(window.windows))]
                grid = window.windows[indices]
                current = dac[track, grid]
                positions = locate(grid)
                spectral_weight, envelope_weight, attack_weight = ((.30, .22, .25) if window.length == 128
                                                                    else (.75, .20, 0.))
                batch = max(1, 300_000//max(grid.size, 1))
                for first in range(0, len(waves), batch):
                    sl = slice(first, first+batch)
                    spec, envelope, attack = window.parts(current + diff[sl, positions], track, indices)
                    cost[sl] += track_weight*window.hop*(spectral_weight*spec+envelope_weight*envelope+attack_weight*attack)
        winner = int(cost.argmin())
        if cost[winner] >= cost[0]-1e-6:
            return 0
        for track, delta in enumerate(deltas):
            raw[track, changed] += delta[winner]
            dac[track, changed] = quantize(raw[track, changed])
        return winner


def pool_candidates(scores, older, waveform, width):
    """Carry the incumbent and multiple kinds of candidates into the phrase score."""
    best = np.argpartition(scores, width-1)[:width]
    by_gain = scores.reshape(16, -1).argmin(1) + (np.arange(16) << 20)
    # A different start region may yield an acoustically distinct waveform.
    by_start = scores.reshape(-1, 8, 256).transpose(1, 0, 2).reshape(8, -1).argmin(1)
    by_start = by_start//256*2048 + np.arange(8)*256 + by_start%256
    return np.unique(np.concatenate((best, by_gain, by_start, older, waveform))).astype(np.int32)


def optimize_phrase(scorer, baseline, pool, skips, shortlist, locations, sizes, initial):
    pcm = baseline.copy()
    codes = initial.copy()
    for index, code in codes.items():
        start, size = locations[index], sizes[index]
        pcm[start:start+size] = decode(np.array([code], np.int32), pool, skips)[0, :size]
    raw = scorer.raw(pcm)
    dac = quantize(raw)
    history = [scorer.objective(raw)]
    for pass_no, indices in enumerate((list(shortlist), list(reversed(shortlist))), 1):
        changed = 0
        for number, index in enumerate(indices, 1):
            start, size = locations[index], sizes[index]
            candidates = shortlist[index]
            candidates = np.concatenate(([codes[index]], candidates[candidates != codes[index]])).astype(np.int32)
            waves = decode(candidates, pool, skips)[:, :size]
            choice = scorer.choose(raw, dac, start, size, waves)
            if choice:
                codes[index] = int(candidates[choice])
                pcm[start:start+size] = waves[choice]
                changed += 1
            if number % 50 == 0 or number == len(indices):
                print(f'Multiscale pass {pass_no}: {number}/{len(indices)}, {changed} changes', flush=True)
        np.testing.assert_array_equal(raw, scorer.raw(pcm))
        history.append(scorer.objective(raw))
        assert history[-1] <= history[-2]+.01, history
    return codes, history
