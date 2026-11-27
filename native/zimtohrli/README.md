# Zimtohrli native scorer

The Windows x64 DLL runs Google's unmodified Zimtohrli C++ analyzer. The adapter
in `score.cc` exports a C interface so multiple Python versions can use the same
binary. It links Highway and the Microsoft C++ runtime statically.

| Component | Source revision | License |
| --- | --- | --- |
| [Google Zimtohrli](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94) | `bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94` | LICENSE.zimtohrli |
| [Google Highway](https://github.com/google/highway/tree/7fff3c667fb62475cdfb2b6c441452c8223c1a67) | `7fff3c667fb62475cdfb2b6c441452c8223c1a67` | LICENSE.highway |

## Rebuild

Run these commands from this directory with Git, CMake 3.22 or newer, Visual
Studio 2022 C++ Build Tools, and a Windows SDK. CMake fetches both pinned
projects on the first configure.

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target atari_zimtohrli --parallel
Copy-Item build/Release/zimtohrli.dll .
```

To build from an existing checkout of the pinned Zimtohrli revision, initialize
its `third_party/highway` submodule and add
`-DFETCHCONTENT_SOURCE_DIR_ZIMTOHRLI=<absolute-checkout-path>` when configuring.

## API

Both functions accept two nonempty contiguous arrays of finite mono float32 PCM
at 48,000 Hz, in the analyzer's documented amplitude range of −1 to +1.

```c
int zimtohrli_distance(const float* reference, size_t n_reference,
                       const float* candidate, size_t n_candidate, float* result);
int zimtohrli_aligned_distance(const float* reference, size_t n_reference,
                               const float* candidate, size_t n_candidate, float* result);
```

`zimtohrli_distance` calls the upstream `Distance` method, including dynamic
time warping. Its cost matrix uses about eight bytes per pair of spectrogram
frames. Each input produces approximately 85 frames per second.
`zimtohrli_aligned_distance` requires equal sample counts and calls upstream
`DistanceWithoutDtw` with default settings. Both return the raw, unitless
distance through `result`. Lower scores indicate a closer match. A zero status
means success. Status 1 indicates invalid arguments, 2 a non-finite result, and
3 a C++ exception such as a failed allocation.

## Repeated standard comparisons for the experimental encoder

`modmagic.z_scoring.StandardSongScorer` accepts one continuous signed PCM8
reference and its native sample rate. Each call to `score` takes one final
Atari render on the same digital amplitude scale and timeline. Both use
the converter's regular 48 kHz input preparation. The optional companion
library caches the reference spectrogram. Each new comparison copies it before
upstream energy matching so a candidate cannot affect the next comparison.
The context manager releases the native allocation when the search finishes.

For comparisons of at least 12 seconds the converter also remembers completed
distances across runs. It hashes both ordered float32 waveforms *after*
conversion to 48 kHz and fingerprints the native scorer binary, its optional
CUDA kernel module, and machine.
A matching pair can reuse the exact distance before spectrogram analysis or
DTW. The SQLite cache retains up to 4,096 results in
`%LOCALAPPDATA%/ModMagic/Cache` on Windows or `$XDG_CACHE_HOME/modmagic`
(default `~/.cache/modmagic`) on other platforms. Set `MODMAGIC_CACHE_DIR` to
select a different directory. If the cache is unavailable the converter
computes the score normally.

`search.cc` includes the pinned upstream source to call its exact
CPU-dispatched frame cost, signal analysis, energy matching and NSIM.
It evaluates all frame pairs using the standard unrestricted time-warp
recurrence. Tiles on the same diagonal run independently. During the
calculation it retains two boundary arrays and two direction bits per cell,
using the upstream forward path and its diagonal/down/right tie order.
For Rhythm's 484-second render this reduces DTW path storage from roughly
13.5 GB to 425 MB. CPU time still grows quadratically with duration.

### GPU certificate for full-song comparisons

The Windows x64 companion can accelerate repeated equal-duration 48 kHz
comparisons on an NVIDIA GPU. Each candidate still uses the pinned CPU
analyzer, energy matching, exact frame cost, tie order and NSIM calculation.
The GPU and CPU divide the DTW calculation as follows.

1. The GPU visits every pair of spectral frames. For each pair it computes a
   conservative lower bound on the CPU cost. After the same binary32
   subtraction, a downward margin covers rounding of the 128 squared
   differences. Very small sums become zero. The native power table stores
   values one binary32 step toward zero. The fixed corridors use one table
   lookup at the lower bin edge. Tapered corridors use linear interpolation
   with downward rounding to stay below the concave power function between
   table entries.
2. The GPU runs the unrestricted, binary64 DTW recurrence over that grid.
   Monotonicity of addition and minimum makes its prefix costs lower bounds
   on the CPU prefix costs. On a smaller GPU the grid is computed in row
   strips, carrying each last row into the next strip. The GPU copies back
   exterior costs for the three fixed corridors and, when requested, an
   additional tapered corridor.
3. The CPU evaluates its original frame costs inside a corridor. GPU costs
   entering from outside give lower bounds. Paths entirely inside give upper
   bounds. The CPU accepts a step in the upstream forward walk only when
   these intervals prove which neighbor wins, including the exact tie rule.
   The fixed trials use 32, 128 and 512 frames. A late first ambiguity can
   instead widen just the suffix. Each tapered edge moves by zero, one or
   two columns per row. The GPU supplies a lower bound just before the left
   edge and at both possible new columns after the right edge. The CPU sets
   an unknown outside upper cost to infinity. A subsequent candidate can try
   the same corridor, but computes its own GPU bounds and must prove its own
   entire path. If these attempts fail, the scorer computes the unrestricted
   CPU grid. Only a certified or unrestricted CPU path reaches NSIM.

The CUDA path also falls back to unrestricted CPU scoring when the driver,
PTX module, or sufficient GPU memory is unavailable. Separate candidates
can share a read-only reference spectrogram while up to ten CPU workers
analyze and score them. A concurrent full-song Stella preflight limits the
search to six workers. A single GPU grid is reused. The OpenMPT search
receipt records certified comparisons, unrestricted CPU comparisons, and
exact score-cache hits separately.

Build the companion from the same configured directory.

```powershell
cmake --build build --config Release --target atari_zimtohrli_search --parallel
Copy-Item build/Release/zimtohrli_certified.dll .
```

The CUDA kernels are shipped as driver-JIT PTX. To regenerate them from
`bounds.cu`, run this command from the converter root, supplying an NVIDIA
NVRTC shared library. The builder selects PTX compute capability 5.2 and
disables implicit multiply-add contraction.

The bundled certified DLL was built in Release mode from the pinned sources
above with MSVC 19.44.35229.0 (x64). The bundled `bounds.ptx` was generated
with NVRTC 11.0.221.

```powershell
python native/pareto/compile.py <path-to-nvrtc.dll> native/zimtohrli/bounds.cu
```

The bundled Windows x64 build uses the Microsoft Visual C++ x64 OpenMP
runtime (`VCOMP140.DLL`). If the certified companion fails to load, the
converter tries the older CPU-only `zimtohrli_search.dll` and then the stock
native library. For a serial companion
build, configure with `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=TRUE`.

Run `python -m unittest discover -s tests -p test_standard_song_scorer.py`
from the converter root for cross-checks against the upstream standard scorer.
They include repeated comparisons to one reference, different amplitudes,
shifted samples, partial final tiles, bounds against an independently computed
unrestricted grid, exact GPU/stock agreement, and forced CPU fallback.

For an offline build, unpack `zimtohrli-release-source.zip` and `highway-release-source.zip`. Place the contents of the Highway revision directory under `third_party/highway` in the extracted Zimtohrli tree. Pass `-DFETCHCONTENT_SOURCE_DIR_ZIMTOHRLI=<absolute path to the Zimtohrli revision directory>` when configuring.
