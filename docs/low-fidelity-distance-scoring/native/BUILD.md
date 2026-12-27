# Native Zimtohrli scorer

The bundle includes a ready-to-use Windows x64 `lfds_zimtohrli.dll`. It statically links Highway and the C++ runtime. Its only imported DLL is Windows' `KERNEL32.dll`. Python loads it from this directory.

Every comparison uses Google's pinned 48 kHz analyzer, energy matching, unrestricted dynamic time warping and NSIM distance. The source-compatible adapter in `search.cc` caches the reference spectrogram and uses the Atari scorer's compact two-bit traceback. The exact grid still takes quadratic time in song duration. Python checks the estimated workspace against available memory before invoking it.

## Rebuild from the included sources

Use CMake 3.22 or later, a C++17 compiler, and your platform SDK. Run these commands from this `native` directory. CMake extracts the bundled upstream ZIPs into the build directory. Rebuilding requires no network access.

```text
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target lfds_zimtohrli --parallel
cmake --install build --config Release --prefix .
```

On Windows select the architecture matching Python. The shipped DLL was built with Visual Studio's x64 v143 toolset, MSVC 19.44.35229.0. For that configuration use `cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -T v143` for the first command. The install step places `lfds_zimtohrli.dll`, `lfds_zimtohrli.so` or `lfds_zimtohrli.dylib` beside this document. Linux and macOS require building for the local Python architecture.

## Source and notices

| Component | Pinned revision | Bundled source and license |
| --- | --- | --- |
| [Google Zimtohrli](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94) | `bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94` | `zimtohrli-release-source.zip`, `LICENSE.zimtohrli` |
| [Google Highway](https://github.com/google/highway/tree/7fff3c667fb62475cdfb2b6c441452c8223c1a67) | `7fff3c667fb62475cdfb2b6c441452c8223c1a67` | `highway-release-source.zip`, `LICENSE.highway` |
| MOD Magic distance adapter | Atari 2600 MOD Player | `search.cc`, `certified_path.h`, `CMakeLists.txt` and the package's GPL license |

The shipped Windows x64 binary's SHA-256 is `5c97556a08d1a4d7914f5ddbf1e41e68479600b8c878f6044f215b2f618c1782`. It reproduced the project's stock upstream DLL exactly on 31 comparisons, including real tracker cues, changes in level, shifts, silence, short final frames and inputs at five sample rates.
