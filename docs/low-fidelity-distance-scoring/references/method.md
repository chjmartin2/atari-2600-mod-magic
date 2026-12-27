# Low Fidelity Distance Scoring

**Chris Martin · The RetroComputerist**  
Developed in collaboration with Codex. Documented November 28, 2026.

The [standalone LFDS skill](../SKILL.md) accepts an original recording and one or more candidate audio files. The Windows x64 package includes an offline command-line runner. Other encoders can call the [scoring API](selection.md#python-api) directly.

Low Fidelity Distance Scoring (LFDS) helps an audio encoder decide whether a new version of a piece of music should replace the one it already plays. It grew out of a four-second hook in *Rhythm Is a Dancer*. On an Atari 2600 cartridge, changing the encoding of one sample made the hook harder to hear. A standard perceptual audio score could actually improve after that change.

## How a candidate earns its place

Use the original mix as the reference for both the current playable encode and its proposed replacement. Render them on the same clock and preserve their relative levels. Both encodes must fit the target machine. Measure five errors against the original.

| Measurement | What it catches |
| --- | --- |
| RMS waveform error | Large sample-by-sample deviations |
| Mean absolute waveform error | Typical sample-by-sample deviations |
| Local level gap | A passage becoming too quiet or too loud |
| Worst instrument-cue spectral gap | A change in frequency balance where a particular instrument plays |
| Zimtohrli distance with dynamic time warping | Perceptual differences across the complete mix |

In the native Atari selection rule, a candidate must improve at least one axis and hold or improve the rest. A tie on all five can justify a smaller cartridge payload. Then the encoder checks the musical parts. Its **instrument-presence loss** gives nominal weights of 50% to the shape and prominence of spectral peaks, 30% to movement within frequency bands, and 20% to level. Separate checks protect sustained tones and drum attacks at fixed passages. A failed check can keep the current encode in place. LFDS thus returns a decision and an explanation, with the five numbers in their original units. [Exact selection rules](selection.md) · [Presence formula](presence.md)

## What it caught

At 61–65 seconds in *Rhythm*, the sample replacement improved Z from **0.0152267 to 0.0152214**. Yet sustained-tone error rose from **7.64 to 9.20 dB**, attack error from **6.30 to 8.39 dB**, and all four other fidelity measurements got worse. In a second pair, every axis and instrument presence improved. The sustained-tone check still identified a **0.87 dB** increase in error. Both observations can be reproduced from the archived digital audio. [Worked comparisons](evidence.md)

The PC-speaker converter reused the Atari scorers on continuous modeled speaker output and selected among complete programs under a byte limit. The *Conga* WAV-to-MOD project reused the presence formula on mixed one-second windows and reported it alongside whole-recording Z and watched tone and attack errors. These projects share measurements. Their different clocks, cue groupings and winner rules are part of the result. [Implementations by project](selection.md)

## What remains to prove

The components have precedents in perceptual audio measurement and constrained musical optimization. We found no published description of this exact combination of five measurements, instrument-balanced cue selection and musical vetoes for playable encodes. Our evidence supports calling LFDS a project-developed engineering method. Its average advantage for listeners is still unknown. [PEAQ](https://www.itu.int/rec/R-REC-BS.1387/en) · [Orchidée](https://link.springer.com/article/10.1007/s10732-009-9113-7) · [Prior-art review](validation.md)

One result matters particularly when comparing LFDS with Z. On **295** controlled passages, Z favored the version retaining a quiet instrument **292** times and the presence score did so **181** times. That measured the behavior of two individual scores. Testing the **complete selector** requires giving LFDS and Z the same feasible encodes and asking independent listeners which selected result sounds closer to the original on unfamiliar songs. The proposed study includes random order, blind playback, ties, and a separate question about the instrument at risk. [Test results](evidence.md#what-the-controls-say-about-z) · [Listening-study design](validation.md#which-selection-sounds-closer)
