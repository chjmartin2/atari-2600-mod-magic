## Current Goal
MOD Magic 1.1 is live on GitHub and RetroComputerist. Follow up on hardware validation.

## What Works Now
Convert, Export and Stella preview use the new engine with the selected scene and palette.
The compiler measures isolated OpenMPT voices every 16 output samples and packs the referenced instrument regions.
Standard search handles manual instrument changes, excerpts, custom scoring and displays requiring precomputed cues.
Existing projects open in standard mode. New projects save their engine preference.
Conga with Vector Highway and the Five Scopes demo passed both Stella media checks.
Quick reproduced the previous Conga bank byte for byte. Balanced, Deep and Exhaustive compare decoded bank candidates.
Exhaustive restored two vocal banks from 50% to 68.75% each. Both Stella passes completed with zero underruns.
The synchronized A/B launcher and Stella captures are in work/v11-ab. The original release candidate is in its baseline folder.
Release installer verified against 279 files. Offline demo and Balanced Conga checks passed. All 19 Studio tests passed on rerun.

## Active Experiments
The 1:56 six-song 4K comparison uses matched-level Stella captures in release/v1.1/YouTube.
All 12 players passed both media checks. Pump Up the Jam uses Reactor Iris in 1.1 after Echo Vault underruns.
The [six-song comparison](https://youtu.be/2z3i_DpY5LM) is public with the custom thumbnail and description. YouTube reported a block in Russia. The Encore test ZIP remains private.
Matched 48 kHz Conga model Z scores were 0.014056 original, 0.013986 optimized and 0.020161 whole-mix VQ.
The other five test songs fit at full instrument rates. More constrained songs are needed to assess generalization.

## Next Release / Open Blockers
Check an in-place 1.0 upgrade, an existing project, uninstall and physical Harmony Encore playback.

## Direction Changes
2026-12-07 — Added a separate 31.4 kHz Sample Score compiler using four OpenMPT voice traces.
2026-12-21 — Integrated Sample Score into normal Studio conversion with a standard tracker option and per-display timing.
2026-12-21 — Added fractional rates, packet allocation and full-mix LFDS selection with Quick fallback.
2026-12-21 — Published v1.1 at 6459efc on GitHub with verified installer, source ZIP and checksums.
2026-12-27 — Published README and homepage links on GitHub at ceab8f2 and rendered the two-song 1.1 comparison.
2026-12-27 — Expanded the comparison to six songs and verified the full 1.1 cartridge bundle.
2026-12-27 — Published the comparison on YouTube and verified the embed, installer and source ZIP on the live [project page](https://retrocomputerist.com/projects/atari-mod-magic/).
2026-12-27 — Pushed the comparison link to public main at fa43112 and the MOD Magic website files to private main at 3fbfa80. The v1.1 tag remains at 6459efc.
