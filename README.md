# Atari 2600 MOD Magic 1.0

MOD Magic converts four-channel Amiga MOD arrangements into playable NTSC Atari 2600 cartridges. Choose a playback rate, design the display in Visualization Studio, fit the song, and audition the exported cartridge in Stella.

| Target | Cartridge files | Playback choices |
| --- | --- | --- |
| Original Harmony | One 32 KiB BIN containing the player, score, and instruments | 7.85, 15.7, or 31.4 kHz |
| Harmony Encore ARM | A CU player and its matching BIN sample bank, with up to 512 KiB of bank storage | 7.85, 15.7, or 31.4 kHz |

**Normalize MOD** on the Encode tab is enabled for new Studio projects. The encoder measures the fitted four-channel mix over the selected song range and maps its waveform peaks to the cartridge DAC before quantization. The saved project retains the switch. The source MOD stays available at its original level.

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

To test Encore exports without the Stella timing core, launch `Run-Converter-Standalone-Timing.cmd`. At 31.4 kHz the direct-SD placement replay estimates the minimum audio reserve for nominal and slower sector reads. Recognized gallery kernels also get a static DAC cadence check. The ARM callback execution margin and lower-rate playback remain unverified in standalone mode. Model predictions appear in the export report. To inspect an existing cartridge and its recorded placement estimates, run `python -m modmagic.encore_arm.preflight "path/to/export.json"` beside the matching CU and BIN files.

Run the Studio regression tests from the repository root with `python -m unittest discover -s tests -p test_studio.py`. The optional research and historical comparison tests use additional local MODs, retained masters, or hardware captures. The native runtime sources and third-party notices are under `native/`. The original instrumental demonstration can be rebuilt with `python build_demo.py cdfjplus-driver.bin rebuilt.bin`.

## License and cartridge support

MOD Magic's original code is free software under the GNU General Public License, version 3 or later, with no warranty. See [LICENSE](LICENSE) and the [third-party notices and corresponding sources](THIRD_PARTY.md).

The Windows installer and source archive include the verified 48-pin CDFJ+ driver. To restore it from the original template files, run `python setup_cartridge.py --parts-directory PATH`.
