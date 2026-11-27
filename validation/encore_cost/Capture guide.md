# Encore ARM / SD cost calibration at 31.4 kHz

Extract both files from **COST31-SD.zip** to the root of the Harmony Encore SD card. Keep the names **COST31.CU** and **COSTBANK.BIN**. Start recording the Harmony menu with game audio, then launch **COST31.CU** directly. Leave the controls alone. The cartridge opens the fixture directly from SD even if a previous song bank is staged.

Keep the full picture and your usual capture settings. A capture at 29.97 fps is sufficient. A steady pilot tone accompanies the measurements. **C** means the tests are running. **A** means the saved measurements are being displayed. Stop five seconds after the first **F00D**. If you see **E**, record five seconds of the error screen and save that capture. The completed cart repeats its report automatically if the first pass was missed.

## Workloads

Each case runs 32 trials. Case IDs are hexadecimal. The cart uses the production 31.4 kHz RIOT kernel, four-voice C mixer, cooperative slice and FAT/SD sector reader. The SD cases isolate a burst of back-to-back single-sector commands. Each command goes to the card, bypassing application data caches. The card controls its own internal caching. The ARM still returns to the mapper between slices. The pilot keeps the real two-sample bus schedule while the timing jobs run independently of a song FIFO.

| Case | Work per trial |
| --- | --- |
| 00 | Empty timing bracket |
| 01–04 | 1–4 active voices, 8-bit PCM in SRAM, sixteen 16-sample output blocks |
| 05–08 | 1–4 active voices, packed 4-bit PCM in SRAM, sixteen blocks |
| 09 / 0A | Two voices, one resident donor hit, one block. Share the donor's pointer / copy its entire 512 bytes into the private page |
| 0B / 0C | Four voices, three resident donor hits, one block. Share / copy |
| 0D–10 | One through four distinct SD sectors in the same job, spaced 193 sectors apart, with a varying starting address |
| 11 | Four adjacent cold sector requests |
| 12 | Four forced card reads of the same sector |
| 13 | Same four spaced requests as case 10, with command/token/payload timestamps disabled |
| 14 | Muted voices, sixteen blocks, to price the mixer's base work |
| 15 / 16 | Four active voices reading the on-chip flash fixture, 8-bit / packed 4-bit, sixteen blocks |
| 17 / 18 | Private resident SRAM already populated, two / four voices, one block |

Copy, share and already-populated controls use identical input bytes, note steps, gains and starting phases. A share retains the donor during the block. The private copy checkpoints every 16 bytes. This measures the implemented cost of both choices, including a donor tag search. A future eviction policy may have additional costs. The cart compares accumulated output signatures across corresponding cases and verifies every SD payload byte outside the measured work.

## Reading the recording

The screen shows three rows of hexadecimal digits, duplicated horizontally. The upper row is **Appm**, with a two-digit case **pp** and one metric digit **m**. Concatenate the middle and bottom rows to get one unsigned 32-bit result, most significant half first. Each page is held for ten fields. **F00D** shows the case count and Timer 1 ticks per scanline, measured over 128 quiet lines on this console. Convert ticks to scanlines by dividing by the recorded reference. One scanline is about 63.7 µs.

| m | Quantity |
| --- | --- |
| 0 / 1 | Mean / maximum active worker ticks per trial. Excludes the measured intervals suspended at cooperative checkpoints |
| 2 / 3 / 4 | Mean / 95th percentile / maximum elapsed ticks per trial, including suspension. For 32 observations the nearest-rank 95th percentile is the second largest |
| 5 / 6 | Total cooperative yields over all 32 trials / largest count in one trial |
| 7 | Mean elapsed ticks spent in CMD17 command/response, summed across sectors in each trial |
| 8 / 9 | Mean total token-wait ticks per trial / longest individual token wait |
| A | Mean total payload-phase elapsed ticks per trial, including the CRC bytes |
| B / C | Largest timed callback body / number of times cartridge-select was sampled high near the return. These include phase setup and verification callbacks. The timing ends before the final bookkeeping, function epilogue and dispatcher return |
| D | Accumulated data or mixer-output signature for the 32 trials |
| E / F | Number of profiled CMD17 commands / number of trials. Case 13 deliberately disables the command counter along with the phase timing |

Wall mean and subphase means include time spent back in the mapper. Active mean already subtracts time suspended at checkpoints. Adding the active and wall figures would count some work twice. Case 00 measures the timing-bracket overhead. Cases 10 and 13 show the cost of the subphase probes. SD file mapping, bus claim and release contribute to total trial time outside the named command, wait and payload phases. A long individual wait or a nonzero C metric is worth preserving even when the average looks good. The 32-trial maxima apply to this card and run.

An error screen **Eppp** gives the affected case in the top row and the error code in the bottom row. Codes 11–16 indicate an SD open/filesystem issue, 20 wrong fixture size, 31–36 a read failure, 40 missing resident donor, 50–53 bad sector data and 60 a mixer signature mismatch.
