# How LFDS is used in the encoders

LFDS compares a rendered candidate with a fixed reference and checks whether an edit damages musical detail in particular passages. The Atari converter, the *Conga* WAV-to-MOD score and the PC speaker encoder share analyzers. Each uses a different rule for turning measurements into a decision. Record the reference, playback clock, common gain, cue boundaries, baseline candidate and selection rule when reporting a result.

## Atari native PCM8

Decode the playable cartridge, including its DAC quantization and configured dither. Compare that output with the continuous uncompressed tracker mix on the same clock, in mono signed PCM8. Both renders keep their original relative levels. The native five-coordinate comparison minimizes each of these errors independently. `modmagic/pareto_compute.py` · `modmagic/pareto_space.py`

| Coordinate | Calculation |
| --- | --- |
| RMS waveform error | Square root of the mean squared sample difference, in PCM8 counts. |
| Mean absolute waveform error | Mean absolute sample difference, in PCM8 counts. |
| Local level gap | In successive windows of `round(0.032 × sample_rate)` samples, compute each signal's mean squared amplitude divided by 128². Floor each power at 10⁻⁶, convert with 10 log₁₀, then average the absolute dB differences across windows, including the last partial window. |
| Worst instrument-cue spectral gap | For each mixed cue, average the absolute dB power difference across time and 16 logarithmic bands from 80 Hz to the lower of 7,500 Hz and Nyquist. Use a 512-sample Hann window, 128-sample hop, normalized one-sided power and a −60 dBFS floor. Include the final frame ending at the cue boundary and center-pad cues shorter than 512 samples with zeros. Average each instrument's cue errors, then take the largest instrument mean. With no instrument catalog, use the measured mixed span. |
| Z | Stock Zimtohrli with unrestricted dynamic time warping. Divide both PCM8 signals by 128, resample both to 48 kHz with SoXR HQ, and clip interpolation overshoots to [−1, 1]. The other four coordinates keep their native alignment. |

The spectral catalog takes up to four distinct one-second mixed passages per active instrument. It samples the first, middle and last appearances and the midpoint of the longest segment, with a 120 ms lead-in and bounds at the song edges. Other voices remain audible in those same passages. `modmagic/z_context.py` · `modmagic/perceptual.py`

The whole-song Pareto stage promotes a feasible challenger when every coordinate is at least as good as the incumbent's and at least one improves. An exact five-coordinate tie may win on fewer occupied ROM bytes. Tradeoffs can remain on the measured frontier for audition or for further edits. Local instrument frontiers also count occupied bytes as a cost coordinate. The protected-Z stage that supplies the starting candidate has its own Z-and-presence decision rule. `modmagic/pareto_search.py` · `modmagic/z_refine.py`

The promotion checks also protect the **presence** of instruments in the mix. Average the presence loss over each instrument's cues. Weight the mean across instruments by 75% and the mean of the worst quarter (rounded up) by 25%. When spectrally diverse scene cues are present, combine 80% of that result with 20% of their mean. Aggregate presence must hold or improve within 10⁻⁹. A changed instrument that gives up bytes must preserve its own presence. A drop in packet activity or a regression on a specifically affected instrument can also veto an edit. `modmagic/z_context.py`

With a starting render for the **sustained-tone and attack** checks, the native search freezes up to seven cues of up to 0.75 seconds. It keeps the opening and the worst baseline example of each role in each third of the scouted passages. For each measurable role in each cue, the trial's error ceiling is the better of the starting and current errors, plus the larger of 0.25 dB and the measured spread from two DAC dither-phase probes. Anchoring to the starting render prevents repeated small regressions from accumulating. `modmagic/musical_detail.py`

## Atari OpenMPT48

The recording comparison uses a mono 48 kHz OpenMPT master and a modeled recording of the cartridge's playback. It freezes the opening (up to four seconds), requested musical passages and exposed tone/attack cues from the starting candidate. Each supported tone or attack can worsen by up to 0.25 dB against that baseline, with a 10⁻⁷ dB numerical allowance. Among eligible measured finalists the Original Harmony search selects the lowest whole-song Z. Its interpolation comparison favors the original-length candidate on an exact Z tie when eligible. Recording RMS and MAE use digital full-scale units. `modmagic/openmpt_search.py` · `modmagic/openmpt_output.py`

## WAV-to-MOD on *Conga*

The comparison takes a vocal-removed instrumental reference, the rendered arrangement and a named earlier arrangement. Their mono 32 kHz recordings share one gain calibration and are resampled to 48 kHz. Each one-second window is quantized to signed PCM8 for presence. The published scalar `total` is the duration-weighted mean of those windows' presence composites, including the fractional final window. It uses ridge, modulation and level with nominal weights 0.50, 0.30 and 0.20, renormalized over active components. The song Z is measured directly on the full recording. RMS, MAE and SNR are also reported separately. `WAV to MOD / out/conga/arrangement/atari_distance.py`

The report compares tone and attack errors on the recording endpoint's fixed cues, adding passages at 19–22, 23–24.5 and 33.5–34.8 seconds and any percussion-repair cues. It lists per-cue vetoes and reports each role's maximum supported cue error. This endpoint audits an arrangement against its named baseline. `WAV to MOD / out/conga/arrangement/atari_distance.py` · `WAV to MOD / out/conga/arrangement/publish_percussion_repair.py`

The later *Conga* S3M optimizer also used presence to **choose** between eligible voicing banks. It rendered each bank and kept a challenger with lower overall presence loss. A subsequent release pass required three improvements against the prior edition: one-second pooled backing presence, five-second pooled backing presence, and five-second pooled brass presence. The brass reference was a separated stem that could contain other instruments. Full-song Z remained a reported measurement. This is a recording-specific application of the presence guard. The native five-axis dominance rule governs the Atari Pareto stage. `WAV to MOD / out/conga-closest-mix/s3m/optimize_s3m.py` · `WAV to MOD / out/conga-closest-mix/s3m/musical_release.py`

## IBM PC speaker / PIT

Hybrid scores continuous modeled speaker playback. The WAV supplies one mixed reference, so the spectrum coordinate covers the full mix. The five coordinates use signed PCM8 and the PIT adapter uses SciPy polyphase resampling for Z. It attempts whole-track DTW and labels a duration-weighted partition when memory requires shorter cues. Available mix presence, tone and attack are duration-weighted over four-second windows. `IBM PC PCM2PIT Encoder / pitcompiler/metrics.py`

A complete control, when available, becomes the anchor using the lowest existing PCM2PIT loss with a size tie-break. Otherwise the search prefers its five-axis passage proposal as the anchor and falls back to the best scored proposal under that loss. Eligible finalists preserve every anchor coordinate and its available presence, tone and attack scores. Among those, select the lexicographic minimum in the order Z, RMS, MAE, local level, spectral error, then encoded bytes. Missing native metrics trigger a labeled PCM2PIT fallback objective. `IBM PC PCM2PIT Encoder / pitcompiler/search.py` · `IBM PC PCM2PIT Encoder / docs/adaptive.md`

## Using LFDS in another encoder

The standalone program accepts a reference recording and one or more rendered candidates. With one output it measures fidelity. With several it uses the first candidate or the named anchor as the seed, then considers later candidates in input order. A strict five-axis improvement must pass aggregate instrument presence and all supported tone and attack guards before promotion. A five-axis trade-off retains the incumbent. Equal axes with passing guards return a quality tie. The calling encoder handles payload size, feasibility and playback timing.

The generic profile uses a fixed 0.25 dB tolerance on measured sustained-tone and attack cues. For Atari comparisons, select the single or dual DAC and its dither setting to calibrate the cue margins. The seed keeps watch locations fixed throughout the search. If a previous challenger was promoted, the next challenger must preserve each role against the better of the seed and incumbent's error at that cue.

### Python API

Use the package from the skill's `scripts` directory. Supply mono signed PCM8 arrays of equal length on the same clock. This runnable example quantizes a reference at three resolutions. It uses a known instrument cue in the second half to demonstrate the optional annotation API. For an unannotated mix, omit `instrument_groups` and `protected_ids`. File-based applications can use the same decoder and calibration as the CLI through `lfds.audio_io.read_audio` and `prepare_pcm8`.

```python
import numpy as np
from lfds.engine import ScoringSession
from lfds.native_z import ZReference

rate = 16000
t = np.arange(2 * rate) / rate
original = 48 * np.sin(2 * np.pi * 220 * t)
original += (t >= 1) * 9 * np.sin(2 * np.pi * 675 * t)
reference = np.rint(original).astype(np.int8)
outputs = [(np.rint(original / step) * step).astype(np.int8) for step in (16, 8, 4)]
session = ScoringSession(reference, outputs[0], rate,
                         instrument_groups={1: [(rate, 2 * rate)]})
with ZReference(reference, rate) as z:
    incumbent = session.measure(outputs[0], z.score(outputs[0]))
    for candidate in outputs[1:]:
        trial = session.measure(candidate, z.score(candidate))
        decision = session.compare(incumbent, trial, protected_ids=(1,))
        print(decision["quality_decision"], dict(zip(decision["axes"], trial["values"])))
        if decision["quality_decision"] == "challenger_improves":
            incumbent = trial
```

Use `rate` in Hz and pass instrument intervals as half-open sample indices on this clock. Instrument IDs are positive integers. LFDS selects its own group-zero scene cues. The same seed, intervals and baseline measurements must be reused throughout a comparison. Measuring each candidate in turn bounds memory use and retains one native Z reference analysis for the batch.

The example promotes the 8-count encode. The 4-count encode improves all five axes, yet its measured attack error grows from 0.212 to 0.561 dB in the cue starting at 0.333 seconds. That exceeds the generic 0.25 dB allowance. The report's `detail_veto` identifies this passage, and the session keeps the 8-count incumbent.
