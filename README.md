# Atari 2600 MOD Magic 1.1

MOD Magic converts four-channel Amiga MOD arrangements into playable NTSC Atari 2600 cartridges. Choose a playback rate, design the display in Visualization Studio, fit the song, and audition the exported cartridge in Stella.

[Download 1.1 for Windows x64](https://github.com/chjmartin2/atari-2600-mod-magic/releases/download/v1.1/MOD.Magic.Setup.exe) · [Release notes and source](https://github.com/chjmartin2/atari-2600-mod-magic/releases/tag/v1.1) · [Project website and demos](https://retrocomputerist.com/projects/atari-mod-magic/)

## Hear the 1.1 update

[Watch the six-song v1.0 and v1.1 comparison on YouTube](https://youtu.be/2z3i_DpY5LM) (1:56). The video pairs the same passages at matched volume in Stella, using Harmony Encore at 31.4 kHz.

For a listening comparison, choose Harmony Encore ARM at 31.4 kHz. Convert the same full song with **Use Sample Score when available** on and off, then compare the same passage in Stella at matched volume. With Sample Score off, Studio uses the standard tracker. Quick and Exhaustive paths are two search settings within Sample Score when it is on.

Sample Score measures the position, pitch and volume of each voice in OpenMPT. This helps the ARM player reproduce short attacks and vocal changes. When the bank is tight, the compiler can keep more detail by adjusting instrument rates in smaller steps. The benefit varies with the arrangement.

| Target | Cartridge files | Playback choices |
| --- | --- | --- |
| Original Harmony | One 32 KiB BIN containing the player, score, and instruments | 7.85, 15.7, or 31.4 kHz |
| Harmony Encore ARM | A CU player and its matching BIN sample bank, with up to 512 KiB of bank storage | 7.85, 15.7, or 31.4 kHz |

**Normalize MOD** on the Encode tab is enabled for new Studio projects. The encoder measures the fitted four-channel mix over the selected song range and maps its waveform peaks to the cartridge DAC before quantization. The saved project retains the switch. The source MOD stays available at its original level.

## Encore Sample Score

Open a four-channel MOD, select **Harmony Encore ARM player** and **31.4 kHz**, choose a display in Visualization Studio and click **Convert**. New projects use Sample Score for eligible full songs. Older projects retain the standard tracker until you select **Use Sample Score when available**. The Encode tab explains when an excerpt, manual instrument or gain changes, custom scoring, or a display with precomputed cues requires the standard tracker. Turn the checkbox off to use standard search for any song.

For Sample Score, **Quick** keeps the original half-rate fit. **Balanced** (default), **Deep** and **Exhaustive paths** try instrument rates in quarter, eighth and sixteenth steps, respectively, in addition to the Quick rates. They compare up to 2, 5 and 10 alternative banks. If all referenced instruments already fit at full rate, no extra search is needed. The command-line option is `--effort quick|balanced|deep|exhaustive`.

The search measures decoded packet error and changes in waveform slope, then allocates 64-byte packets across the instruments. It checks the exact packed score size and compares complete mixes at the original fit's gain against a common normalized OpenMPT reference. A replacement must improve waveform RMS, mean absolute error, local level, worst instrument spectral error or Zimtohrli distance without worsening any of the other four. An exact tie can save bytes. Instrument presence and attack and sustain checks can veto the change. The build report records the trials and final selection under `optimization`. A failed cartridge layout retries the original fit. This bounded search samples combinations and does not guarantee a global minimum for the final mix.

Use **Export .CU** and copy the player and its matching eight-character BIN bank together. Keep the JSON beside them for Stella preview. The command line uses Spectrum by default and accepts a player stem of up to eight letters, digits or underscores. Run `python -m modmagic.encore_arm.sample_score song.mod --output SONG.CU`.

The compiler measures sample position, playback rate and gain in four isolated OpenMPT voices. The cartridge plays packed instrument samples and mixes those four voices live. It stores the sample regions needed by the score and caches frequently read pages in player flash. The build checks staged and direct-SD timing in the bundled Windows Stella core before publishing the cartridge. The WAV sidecar models the packed commands, integer interpolation and output levels on the host. Stella Preview runs the actual cartridge.

## Run on Windows

Run **MOD Magic Setup.exe**, then open **MOD Magic** from the Start menu. Setup installs for all users under `C:\Program Files\RetroComputerist\MOD Magic` by default and works offline. Windows requests administrator approval for setup. Launch Studio normally from Start. Each account keeps its own working exports under `%LOCALAPPDATA%\ModMagic\exports`. It includes the private 64-bit Python runtime, Tk, the encoder libraries, Zig, the CDFJ+ driver and the Stella timing core. Source audition and reference scoring include an offline OpenMPT decoder. An existing FFmpeg installation with libopenmpt can also provide the reference render. Interactive SDL preview needs SDL2.

### Running the source edition

Install 64-bit Python with Tk, FFmpeg with libopenmpt support for the source audition, and the Python dependencies. For Encore builds, install Zig 0.14.1 or set `ENCORE_ZIG` to that compiler. Desktop Stella provides the SDL2 runtime for the interactive cartridge player. The instrumented Stella core and its corresponding source ship in `native/stella_overlap`.

```powershell
python -m pip install -r requirements.txt
python -m pip install ziglang==0.14.1
.\Run-Converter.cmd
```

1. Open a classic 31-instrument, four-channel MOD. The included [studio demo](examples/Mod-Magic-Demo.mod) is a small starting point.
2. On **Encode**, select the cartridge and rate. Open **Visualization Studio** to preview the supported effects, choose a palette, and save a preset or make it the default. Saving the project retains the design.
3. Choose a song range or the full arrangement. Run the optimizer to fit score and instruments within the selected target. The sample tuner, reference audition, and size estimates let you review the trade-offs before export.
4. Convert, listen to the Atari mix, and preview in Stella. Export to a folder of your choice. For Encore, copy the CU and its paired BIN to the SD card together. Keep the bank filename supplied by the exporter.

At 31.4 kHz the player produces two samples per NTSC scanline. At 15.7 kHz it produces one, and at 7.85 kHz one sample spans two lines. Studio offers different renderers at each rate. Encore's program flash budget is separate from its sample bank. On supported Windows builds, the timing report records the checks performed on that specific cartridge.

## Release material

The source release contains the converter, the native timing and scoring libraries with their source, the Studio test MOD, and the authorized 90 KB Carol of the Bells example. Production footage and the external music library are separate.

## Development

[Low Fidelity Distance Scoring](docs/low-fidelity-distance-scoring/references/method.md) is the audio selection method developed here as the “Atari formula.” It compares five errors and checks whether an encode loses a musical part. The [Codex skill](docs/low-fidelity-distance-scoring/SKILL.md) includes a runnable comparison and the rules used across projects.

To test Encore exports without the Stella timing core, launch `Run-Converter-Standalone-Timing.cmd`. At 31.4 kHz the direct-SD placement replay estimates the minimum audio reserve for nominal and slower sector reads. Recognized gallery kernels also get a static DAC cadence check. The ARM callback execution margin and lower-rate playback remain unverified in standalone mode. Model predictions appear in the export report. To inspect an existing cartridge and its recorded placement estimates, run `python -m modmagic.encore_arm.preflight "path/to/export.json"` beside the matching CU and BIN files.

Run the Studio regression tests from the repository root with `python -m unittest discover -s tests -p test_studio.py`. The optional research and historical comparison tests use additional local MODs, retained masters, or hardware captures. The native runtime sources and third-party notices are under `native/`. The original instrumental demonstration can be rebuilt with `python build_demo.py cdfjplus-driver.bin rebuilt.bin`.

## License and cartridge support

MOD Magic's original code is free software under the GNU General Public License, version 3 or later, with no warranty. See [LICENSE](LICENSE) and the [third-party notices and corresponding sources](THIRD_PARTY.md).

The Windows installer and source archive include the verified 48-pin CDFJ+ driver. To restore it from the original template files, run `python setup_cartridge.py --parts-directory PATH`.
