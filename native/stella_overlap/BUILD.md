# Stella timing monitor

`stella_overlap.dll` is a Windows x64 libretro build of Stella 7.0. The converter uses its TIA register trace, ARM cycle counter and cartridge-bus timing measurements to check a generated player. `stella-overlap-source.zip` contains the modified C++ source, build project and license notices.

## Rebuild on Windows

Install Visual Studio 2022 or its Build Tools with the MSVC v143 x64 compiler and Windows SDK. Extract the source archive to a writable directory. Open a Visual Studio 2022 x64 Native Tools Command Prompt in that directory and run

```cmd
msbuild src\os\libretro\Probe.vcxproj /m /t:Build /p:Configuration=Release /p:Platform=x64
```

The distributed build compiles the Thumb interpreter with LLVM, using Zig 0.14.1, MSVC 14.44 and Windows SDK 10.0.26100. After the MSBuild command, run the included relinker from the same developer prompt to use that compiler for the ARM timing emulator. Supply your local path to the Zig executable.

```cmd
python relink_thumb_llvm.py "C:\Tools\zig\zig.exe"
```

The resulting library is `src\os\libretro\x64\Release\stella_overlap.dll`. The eight instrumented translation units enable `THUMB_CYCLE_COUNT` in the project. The Thumb emulator records ARM time, the 6507 monitor checks when the cartridge bus becomes available, and the TIA instrumentation records each volume-register write.

During an Original Harmony timing audit, both 6507 and Thumb instructions run from reset. After the first playing field, Stella can count color clocks and writes without drawing pixels. A TIA read or RSYNC after this point causes the verifier to restart with full raster emulation. Preview and capture use the regular raster and audio paths.

The distributed DLL has SHA-256 `b07ff53e880e4a3bd4b235c5ed0fafff93849644b5b5534720c8dd104b9ab599`. A local rebuild can differ at the binary level with another compiler or linker timestamp. See `License.txt` and `Copyright.txt` for the Stella distribution terms.
