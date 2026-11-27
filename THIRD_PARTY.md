# MOD Magic 1.0 distribution notices

Original MOD Magic software is licensed under the GNU General Public License, version 3 or any later version (SPDX identifier GPL-3.0-or-later). The full terms and warranty disclaimer are in [LICENSE](LICENSE). Existing third-party notices and grants continue to apply to their respective components.

| Component | Terms and corresponding source |
| --- | --- |
| Modified Stella 7.0 timing and playback core | Copyright 1995–2024 Bradford W. Mott, Stephen Anthony and the Stella Team. Stella grants GPL-2.0-or-later. MOD Magic uses the GPLv3 option in the combined distribution. Keep the [copyright and additional notices](native/stella_overlap/Copyright.txt), [upstream license](native/stella_overlap/License.txt), [matching source archive](native/stella_overlap/stella-overlap-source.zip), and [Windows rebuild instructions](native/stella_overlap/BUILD.md) with the DLL. The archive includes the libretro header and component notices. |
| Google Zimtohrli | [Apache License 2.0](native/zimtohrli/LICENSE.zimtohrli). The pinned source archive, MOD Magic adapter and [build instructions](native/zimtohrli/README.md) accompany the library. |
| Google Highway | [Apache License 2.0 or BSD 3-Clause](native/zimtohrli/LICENSE.highway). The pinned source archive accompanies the scorer. |
| CDFJ+ 48-pin cartridge driver | Bundled as `cdfjplus-driver.bin` (2,048 bytes), assembled from the [CDFJ+ template](https://github.com/Aganarr/CDFJplus-template/tree/4823c5842d8d6c902fee981e5790b80099afb247). The upstream CDFJ+ include credits Chris Walton, Fred Quimby, Darrell Spice Jr. and John Champeau (2020). The project GPL grant covers original MOD Magic code. Upstream terms govern redistribution of driver bytes, including in generated cartridges. |

The offline Windows installer contains the managed CPython 3.14.7 distribution, NumPy 2.5.4, Pillow 13.0.0, soxr 1.1.0 and Zig 0.14.1. Runtime notices accompany the files under `runtime` and `runtime/Lib/site-packages`. The soxr source distribution accompanies the application. Publish the matching MOD Magic source ZIP alongside the installer.

To rebuild, supply a Windows x64 managed CPython 3.14.7 tree and a site-packages directory populated from `packaging/windows/requirements.lock`. Run `python packaging/windows/build_installer.py --python-home PATH --site-packages PATH --makensis PATH "MOD Magic Setup.exe"` with NSIS 3.11 and the .NET Framework x64 compiler installed.

The source edition uses the system's Python, NumPy, Pillow, soxr, compiler and optional external media tools. A Windows executable distribution that includes these components must include their applicable notices and corresponding source where required. For download releases, provide the complete matching source alongside each executable for the full time the executable is available. Preserve the notices inside native source archives when rebuilding.
