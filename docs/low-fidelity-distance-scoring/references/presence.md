# Instrument Presence Loss

LFDS uses Instrument Presence Loss to measure how well a candidate preserves the spectral detail of an aligned reference passage. It was developed for MOD Magic after a repeated melodic phrase in *Rhythm Is a Dancer* became hard to hear against the backing. The scorer returns `ridge`, `modulation`, `level`, and `score`. The Atari native cartridge report calls its instrument-balanced aggregate `song_presence_distance`.

## Score one passage

From the skill's `scripts` directory, use `lfds.presence_metric.PresenceReference(reference_pcm8, rate).components(candidate_pcm8)`. Inputs are nonempty, mono, signed-integer PCM in the range −128 to 127, at the same finite positive rate, on the same sample clock and of identical length. Preserve a common fixed gain. For normalized float audio, the Conga adapter uses `clip(rint(128 * x), -128, 127).astype(int8)` on both inputs after applying their common calibration. Record the downmix, alignment and calibration when adapting stereo recordings.

For one cue, `R` is ridge loss, `M` is modulation loss, and `L` is level loss. The result is a unitless loss from 0 to 1, with lower values closer.

```text
P = (wR × R + wM × M + 0.20 × L) / (wR + wM + 0.20)
wR = 0.50 if any reference ridge has positive weight, otherwise 0
wM = 0.30 if a temporal lag is measurable and any reference band has positive weight, otherwise 0
```

The level term is always active. A silent reference or very short clip can therefore have different effective weights. An identical waveform scores zero. Polarity reversal preserves FFT magnitudes and can also score zero. The reference controls the feature selection and weights, so keep its position fixed.

## Compute the three components

The scorer takes a real FFT of periodic Hann-windowed frames with a quarter-window hop and half a window of repeated edge samples at either end. The FFT size is the nearest power of two to 48 ms at the native rate, with the exponent clamped to 5–12. The window scale is `2 / (128 * window.sum())`. For sample rate `f` and FFT size `N`, take 18 geometric edges from `min(70/f, .05)` to `min(7000/f, .48)` in cycles/sample. Multiply by `N`, round to the nearest bin, clip to `[1, N/2]`, and remove duplicates. Use `[1, 2]` if fewer than two distinct edges remain. Define `d(x) = 20 log10(x + 0.0015)` for magnitudes and `sat(x) = clip(x, 0, 1)`.

Every feature uses the same frame pooling rule. Average feature errors within each frame using its weights, discard frames with zero total weight, then take 75% of the mean of the remaining frame errors plus 25% of the mean of the worst quarter. For `n` active frames, the worst quarter starts at sorted index `floor(3n/4)`. Return zero when there are no active frames.

| Component | Calculation |
| --- | --- |
| Ridge (R) | In each reference frame, measure each bin's dB contrast against the mean magnitude of the six flanking bins at offsets ±3, ±4, ±5, repeating edge values as needed. Bin strength is `sat((contrast − 2)/10) × sat((d(magnitude) + 51)/15)`. Take the lesser of this strength and the stronger neighboring frame's strength, repeating the boundary frame at either end. Within each band retain the bin with greatest persistent strength and use its strength as its weight. On each signal independently, take the loudest magnitude within ±1 bin of the selected reference bin. Compare its dB height relative to the broadband frame level and its local contrast. Cap each absolute discrepancy at 24 dB, average the two, divide by 24, and pool. |
| Modulation (M) | Compute each band's level as `d(sqrt(sum(bin magnitude²)))`. Its reference activity weight is `b = sat((band dB + 49)/15)`. At lags of 2 and 6 hops, form the change in each band's dB from the earlier frame. Subtract the median change across bands for that frame pair, independently in each signal. Compare the resulting changes with `sat(abs(difference)/18)`. Weight each band by the larger reference activity at the two endpoints and pool. Average the results over available lags. |
| Level (L) | For each band's absolute dB error, take `sat(error/24)`, weight by `0.15 + 0.85 × b`, and pool. Separately take the broadband frame level from `d(sqrt(sum(bin magnitude²)))` over all non-DC bins of the FFT. Pool `sat(abs(broadband dB difference)/12)` with unit weights. Average the band and broadband losses equally. |

The skill ships the scorer in `scripts/lfds/presence_metric.py`. The original Atari implementation was `modmagic/presence_metric.py`. The archived experiments and the Conga evaluator record the Atari file's SHA-256 as `9cba18c58e72589f320cc5b341e51d9a6d534c739f876c41aff999a6bb594eb1`.

## Aggregate by instrument or by time

**Standalone LFDS.** For ordinary audio, the scorer selects up to four one-second scene cues from the reference and averages their presence losses. With instrument annotations, each instrument contributes its mean over the supplied mixed cues. The same 80/20 and worst-quarter pooling described below combines instruments and scenes. The CLI's `--protect` can apply an individual presence guard to specific annotated instruments. Cue timestamps and component losses are in the JSON report. For a single user-defined excerpt scored as *one window*, use `PresenceReference` directly. Its pooling can differ from scene-based presence even on the same input.

**Native Atari cartridge.** `ZRenderScorer.presence_groups` in `modmagic/z_context.py` derives active instrument segments from tracker triggers and nonzero volume. For each instrument it anchors a roughly one-second window at the first, middle-index and last segment starts, and the midpoint of its longest segment. The window begins 120 ms before the anchor, clamped to fit the render. Duplicate windows count once per instrument. Score the complete mix in each window against the uncompressed, native-rate PCM8 mix, with all voices audible. The instrument's result is the arithmetic mean of its window losses.

An additional group numbered zero samples up to four contrasting source passages. For longer timelines it screens up to 96 uniformly placed windows, removes near-silent windows, and chooses a representative spectral profile followed by the most dissimilar remaining profiles. `balance_presence` gives each nonzero instrument one vote. It takes 75% of their mean plus 25% of the mean of the worst quarter, using the same sorted-index rule. If group zero is present, the final result is 80% of this instrument aggregate plus 20% of group zero's mean. With no instrument groups, return group zero's value, or zero if absent. In the native preservation check, aggregate loss and each instrument donating bytes through a changed waveform must stay within `incumbent + 1e-9`. Whole-song time-warped Zimtohrli is a separate measurement.

**Conga recording comparison.** The arrangement evaluator in `out/conga/arrangement/atari_distance.py` in the WAV to MOD project used aligned 48 kHz mono recording excerpts, a common gain, and contiguous one-second windows. It pooled the presence scores by window duration, including the fractional tail, and measured Z separately on the complete performance. Later S3M reports also used five-second windows. Record the window length and pool alongside every reported score. Changing the partition changes which frames receive the worst-quarter weighting and where the FFT edges fall.

## Reproduce a comparison

Run this example in Python with the extracted skill's `scripts` directory on the import path. It generates the same deterministic drum-and-melody fixture used in the original Atari study. Both methods receive the same quantized reference and candidates. Z uses unrestricted dynamic time warping.

```python
import numpy as np
from lfds.native_z import ZReference
from lfds.presence_metric import PresenceReference

rate = 15734.26
t = np.arange(round(2.4 * rate)) / rate
beat = t % .4
bass = 43 * np.sin(2 * np.pi * (64 * t - .45 * np.exp(-beat / .035)))
drums = bass * np.exp(-beat / .12)
noise = np.clip(np.random.default_rng(350).normal(0, .5, len(t)), -1, 1)
drums += 26 * noise * np.exp(-((t + .2) % .4) / .045)
frequency = 188 + 32 * np.sin(2 * np.pi * t * .63) + 3 * np.sin(2 * np.pi * t * 5)
phase = 2 * np.pi * np.cumsum(frequency) / rate
mouth = 1.7 + .5 * np.sin(2 * np.pi * t * 1.23)
line = 2.5 * np.sin(phase) + 3 * mouth * np.sin(3 * phase) + 2 * np.sin(7 * phase)
line *= .15 + .85 * np.minimum(1, ((t + .04) % .55) / .18)

def pcm(x):
    return np.clip(np.rint(x), -128, 127).astype(np.int8)

reference = pcm(drums + line)
presence = PresenceReference(reference, rate)
outputs = [reference, pcm(drums), pcm(1.4 * drums)]
with ZReference(reference, rate) as z:
    for candidate in outputs:
        print(f"{presence.score(candidate):.6f}  {z.score(candidate):.6f}")
```

| Candidate | Instrument Presence Loss | Standard Z |
| --- | ---: | ---: |
| Identity | 0.000000 | 0.000000 |
| Missing melodic line | 0.390831 | 0.015278 |
| Same missing line, drums at 140% | 0.411037 | 0.015187 |

With the melodic line absent in both candidates, raising the drums increased presence loss while Z fell slightly. The scores have different scales. Compare their rankings on this pair. A separate archived test across 295 muted-versus-retained quiet-instrument comparisons favored the retained instrument 181 times by presence and 292 times by Z. Both experiments used controlled changes to the signal. Listener preference requires separate evidence.
