# MOD Magic 1.0 distribution notices

Original MOD Magic software is licensed under the GNU General Public License, version 3 or any later version (SPDX identifier GPL-3.0-or-later). The full terms and warranty disclaimer are in [LICENSE](LICENSE). Existing third-party notices and grants continue to apply to their respective components.

| Component | Terms and corresponding source |
| --- | --- |
| Modified Stella 7.0 timing and playback core | Copyright 1995–2024 Bradford W. Mott, Stephen Anthony and the Stella Team. Stella grants GPL-2.0-or-later. MOD Magic uses the GPLv3 option in the combined distribution. Keep the [copyright and additional notices](native/stella_overlap/Copyright.txt), [upstream license](native/stella_overlap/License.txt), [matching source archive](native/stella_overlap/stella-overlap-source.zip), and [Windows rebuild instructions](native/stella_overlap/BUILD.md) with the DLL. The archive includes the libretro header and component notices. |
| Google Zimtohrli | [Apache License 2.0](native/zimtohrli/LICENSE.zimtohrli). The pinned source archive, MOD Magic adapter and [build instructions](native/zimtohrli/README.md) accompany the library. |
| Google Highway | [Apache License 2.0 or BSD 3-Clause](native/zimtohrli/LICENSE.highway). The pinned source archive accompanies the scorer. |
| CDFJ+ 48-pin cartridge driver | An external cartridge component assembled from the [CDFJ+ template](https://github.com/Aganarr/CDFJplus-template/tree/4823c5842d8d6c902fee981e5790b80099afb247). The source distribution provides a setup utility for the four upstream files. The project GPL grant covers original MOD Magic code. Upstream terms govern redistribution of driver bytes, including in generated cartridges. |

Windows first-run setup downloads uv from its official PyPI wheel, uses its managed CPython distribution, and installs NumPy, Pillow, soxr and Zig from hash-pinned upstream wheels. Those downloaded components retain their own licenses and notices. Their binaries are acquired directly on the user's machine. The Windows ZIP contains the MOD Magic launcher source and build script under `packaging/windows`, together with the full converter source and native components. To reproduce the executable, run `packaging\windows\build.cmd` from a Windows x64 checkout.

The source edition uses the system's Python, NumPy, Pillow, soxr, compiler and optional external media tools. A Windows executable distribution that includes these components must include their applicable notices and corresponding source where required. For download releases, provide the complete matching source alongside each executable for the full time the executable is available. Preserve the notices inside native source archives when rebuilding.
