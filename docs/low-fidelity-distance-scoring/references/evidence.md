# Why we built LFDS

Chris Martin and Codex developed this selection method while fitting music into Atari 2600 cartridges. An audible hook in *Rhythm Is a Dancer* had become hard to pick out around 61–65 seconds. To test what Chris heard, we kept the song, timing, DAC and other instruments fixed, then muted, replaced or restored tracker sample 4. That sample contained a recorded musical passage. Restoring it largely recovered the lead. Muting it had little explanatory value for the opening, where it was absent. The comparison needed to account for *which part of the song* paid for an edit to the sample bank. `work/musical-detail/Finding the missing instrument.md` · `validation/compare_musical_detail.py`

The name **LFDS** applies to the selection method. Older reports use “Atari distance” both for the five-axis comparison and for the single presence loss. The checked-in native code supplies the five errors, a separate 50/30/20 presence scorer, and vetoes for damage to sustained tones and attacks. The reference defines what the music should sound like. The incumbent defines what the next encode has to improve. The project release `aca22cab` already contains the native implementations. `modmagic/pareto_search.py` · `modmagic/presence_metric.py` · `modmagic/musical_detail.py`

## Two decisions on the same hook

These are **cue** measurements from archived mixed PCM at 15,734.26 Hz, verified on November 28, 2026. Each column is an error against the same uncompressed mix. Lower is closer within a column. Presence here scores the four seconds as one window. The supplied command-line comparator pools shorter scene cues inside the same clip and reports their boundaries.

| Render at 61–65 s | RMS (counts) | MAE (counts) | Local level (dB) | Spectrum (dB) | Z (DTW) | Presence | Tone (dB) | Attack (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier dual-register cartridge | 7.289 | 5.570 | 1.043 | 3.433 | 0.0152267 | 0.17849 | 7.641 | 6.297 |
| Same cartridge, sample 4 replaced by VQ | 9.836 | 7.272 | 1.675 | 3.964 | **0.0152214** | 0.20194 | 9.197 | 8.385 |
| Selectors trained at 150% target gain | 8.323 | 6.284 | 1.051 | 3.424 | 0.0155594 | 0.18503 | **6.828** | 6.451 |
| Selectors fitted to source level | 7.291 | 5.573 | 1.002 | 3.382 | 0.0151420 | 0.17727 | **7.696** | 6.392 |

In the first pair, Z slightly favors the replacement. The other four axes, presence, tone and attack all favor keeping the earlier cartridge. Across the four affected passages starting at 24, 61, 152 and 448 seconds, the same replacement lowered Z while worsening all four other coordinates and both musical-detail errors. These passages come from one song.

In the second pair, **even the five axes and presence agree on the source-fit version**. The sustained-tone error still grows by 0.868 dB. This is the reason to inspect a tone guard at a watched passage. A per-cue disagreement alone cannot establish the verdict for a complete cartridge, which also depends on the whole-song measurements, watched cues and their measured tolerances. `work/musical-detail/scores.json` · `work/musical-detail/Listen - Rhythm detail.html`

## Where the method traveled

**WAV-to-MOD, *Conga*.** The arrangement project imports the Atari presence scorer directly. The SHA-256 saved in its report matches the original Atari presence implementation. LFDS carries that algorithm forward with bounded memory for long annotated passages. Its 255.67-second instrumental comparison uses one-second windows, aggregates presence by duration and measures full-song Z separately. In the checked report the revision improved presence from 0.249156 to 0.243499 and Z from 0.032676 to 0.032033. The agreement verifies reuse and gives an example where both favor the same revision. The recording report also carries tone and attack vetoes. Its `total` field means presence. `WAV to MOD / out/conga/arrangement/atari_distance.py` · `WAV to MOD / out/conga/release/full-score/atari-distance.json`

**IBM PC PCM2PIT, *Knight Rider*.** We reapplied the finalist rule to all 21 rows of the same frozen 300 KiB *Compare all encodings* run. Z alone would choose the adaptive “guarded passages” program at 0.017434. The five-axis rule retained the 16-divisor anchor at 0.018807. Only the anchor preserved all five coordinates, so adding the guards did not change the outcome on this pool. Despite its proposal name, the lowest-Z program also had higher presence loss (0.14378 versus 0.13734), tone error (4.254 versus 3.847 dB), and attack error (4.778 versus 4.401 dB). Replaying the recorded scores reproduced the program the exporter selected. The acoustic measurements use the modeled speaker output. `IBM PC PCM2PIT Encoder / output/Knight-Rider-Hybrid/report.json` · `IBM PC PCM2PIT Encoder / pitcompiler/search.py`

## What the controls say about Z

In a deterministic drum-and-melody mix, removing the melody gave presence loss 0.390831 and Z 0.015278. Keeping the melody absent and raising the drums to 140% made presence worse at 0.411037, while Z improved to 0.015187. Both scores were exactly zero for the original mix. This comparison can be reproduced with the repository fixture. [Runnable control](presence.md#reproduce-a-comparison)

The larger archived test went the other way. For each one-second passage, one version muted a quiet instrument and then matched full-mix RMS. The other retained the instrument and softened its backing until total error was 15% higher. Of 20 songs examined, 19 supplied eligible passages, covering 179 instruments and 295 comparisons. We recounted all 295 archived score pairs.

| Which measurement favored the version retaining the instrument? | Passages |
| --- | ---: |
| Both Z and presence | 181 |
| Z alone | 111 |
| Presence alone | 0 |
| Neither | 3 |

Z favored retention in 292 of 295 comparisons (99.0%) and presence did so in 181 (61.4%). The label records a known edit. The quieter backing is a second audible change, and no listeners rated the pairs. This experiment tests the two scalar scores on a specific decision. It supplies no estimate of how often listeners prefer the complete guarded encoder. `Development archive / Z32-Instrument-Presence/Measurements/Quiet-instrument-controls.json`

The supported claim is that LFDS exposes consequential trade-offs and can stop a lower-Z encode from replacing one that preserves a part better on our measured cues. Its advantage in **listener preference** remains an empirical question. The strongest next comparison uses the same feasible candidate pool and byte budget, gives Z and LFDS the same starting material, and asks independent listeners about the encodes each selects on unfamiliar songs. [Prior art and proposed listening test](validation.md)
