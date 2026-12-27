---
name: low-fidelity-distance-scoring
description: Apply Low Fidelity Distance Scoring (LFDS, the Atari formula) to select or compare constrained audio encodes using five fidelity measurements, instrument-presence loss and sustained-tone and attack guards. Run on an original recording and one or more candidate audio files, including WAV, FLAC, MP3, and rendered MOD or PC speaker output.
---

# Low Fidelity Distance Scoring

**Chris Martin · The RetroComputerist**  
Developed in collaboration with Codex.

Can this playable encode replace the one we have without losing a musical part? Low Fidelity Distance Scoring (LFDS) returns a decision, the measurements behind it, and the passages responsible. For a public introduction, read the [method overview](references/method.md).

## Run a comparison

1. **Set the reference and anchor.** The reference is the original performance. The anchor is the feasible encode a challenger must beat. Render the actual decoded outputs on one clock, with the same channel mix, duration and gain calibration. Record the byte and playback constraints. Fix cue locations before judging challengers.
2. **Measure five errors against the reference.** Record RMS and mean absolute waveform error in signed PCM8 counts, the local level gap in dB, the worst instrument's mean mixed-cue spectral gap in dB, and raw time-warped Zimtohrli distance. Lower is closer on every axis. For unannotated WAVs the whole mix supplies the spectral comparison. Keep the raw coordinates and any nondominated trade-offs. [Definitions and implementation](references/selection.md)
3. **Check the parts a listener could lose.** Measure instrument presence on the same reference and cues. Its nominal blend is 50% spectral ridge prominence and relative height, 30% band movement, and 20% level. Retain the individual losses and any affected instrument scores. Check sustained tones and attacks on the fixed watch cues. [Presence calculation and pooling](references/presence.md)
4. **Make the decision under the caller's policy.** For a new encoder using the native Atari rule, the challenger must fit the budget, improve at least one axis, preserve the other four, and pass the presence and musical-detail checks. An exact five-axis tie can win with fewer bytes if it passes the applicable guards. If a candidate trades a better Z for a worse axis, record the trade-off and keep the incumbent. PCM2PIT and the 48 kHz recording comparisons have their own anchors, pooling and winner rules. Use their documented rules when reproducing those results. [Selection by project](references/selection.md)
5. **Return a verdict a colleague can audit.** Give the anchor and candidate IDs, reference identity, rate, gain, scope, byte cost, five before/after values, presence results, any guard failure with its timestamp, and the reason for retaining or replacing the anchor. If a required measurement is unavailable, report the partial comparison and identify the missing evidence. Label proposed shortcuts or changed tolerances as variants.

## Score audio files

Start with one original recording and one or more decoded candidate files. In a Codex chat, locate this skill's directory from the loaded `SKILL.md` and run the comparator there using the supplied audio paths. In the portable Windows x64 edition, extract the complete ZIP and run `lfds.cmd` from the extracted skill folder. It uses the included Python runtime, audio decoders and native scorer offline.

```powershell
.\lfds.cmd "original.wav" "encode.flac"
.\lfds.cmd "original.wav" "current.wav" "candidate A.wav" "candidate B.mp3" --output "scores.json"
```

- **One output** produces all five errors, presence and watched musical cues. It gives an absolute measurement against the reference.
- **Multiple outputs** use the first as the initial incumbent. Every challenger is measured against the original and compared with the current incumbent in the supplied order. The first encode fixes the watch cues for the entire run. Use `--anchor "current.wav"` to name it explicitly. The final selection preserves the incumbent on a quality tie or a trade-off. The report also lists indices on the five-axis Pareto frontier, which includes alternatives that could be useful for audition.
- **Input calibration** defaults to the reference file's sample rate and fixed digital full scale. Mono and stereo audio are supported. Stereo uses the average of its two channels, so stereo imaging is outside this profile. WAV, FLAC, MP3, Ogg Vorbis and AIFF are examples of supported containers. The recordings must start at the same musical instant and cover the same duration. Candidate rates are converted with SoXR HQ. Small endpoint-rounding adjustments between different clocks are included in the report. Independently normalized renders, codec delay and silent padding can change the result.
- **Guard calibration** defaults to a fixed 0.25 dB tolerance for ordinary audio. Use `--dac single` or `--dac dual` and, when applicable, `--dither` to reproduce the corresponding Atari calibration. Legacy mono signed PCM8 `.npy` files require their clock, for example `--rate 15734.26`.
- **Instrument cues** are optional. Use `--cues cues.json` with a JSON object such as `{"4": [[16000, 32000]], "6": [[0, 16000]]}`. Each interval includes its start and excludes its end, in samples on the analysis clock. Supply `--protect 4 6` to guard each named instrument's own presence score. Without annotations the spectral axis covers the entire mix, and presence uses reference-selected scene cues.
- **Results** appear as a table with a quality verdict. `--output scores.json` saves the full measurements, hashes, cue times, role losses, vetoes and candidate order. `--format json` writes the full report to the console. Timestamps are relative to the supplied files. Check byte cost and playback feasibility separately when choosing an actual device export.

For a source installation, use Python 3.11 or newer, install the local [Python requirements](requirements.txt), and run `python scripts/compare_pcm.py original.wav current.wav challenger.wav --format text`. Windows x64 includes the native library. On Linux or macOS, build it from the [included native sources](native/BUILD.md). The [Python API example](references/selection.md) shows how an encoder can cache a reference and score its candidates directly. The [portable runtime notes](references/runtime.md) describe dependencies and verification.

For a worked decision and the evidence for and against the method, read the [measured comparisons](references/evidence.md). For published precedents and a proposed blinded listening study, read the [validation design](references/validation.md).
