# Sources for the LFDS Windows audio decoder

SoundFile 0.14.0 opens a replaceable `_soundfile_data/libsndfile_x64.dll` through CFFI. The copy included with LFDS is 2,364,416 bytes. Its SHA-256 is `22518c16f9d13eda5ae5adf999c4740d7d16cc2d6b178b36dd4ac2f759a38559`. Its Git blob ID `698263ffc2d2b3fee0c68973d35c057459688228` matches the x64 DLL in the exact submodule pinned by SoundFile 0.14.0, commit `a3e6f9769d0c7e91d2d036cf0fdbe5b4bbf18b87`. [SoundFile release tree](https://github.com/bastibe/python-soundfile/tree/0.14.0) · [Binary release tree](https://github.com/bastibe/libsndfile-binaries/tree/a3e6f9769d0c7e91d2d036cf0fdbe5b4bbf18b87)

The upstream Windows workflow runs on a Windows Server 2019 image and builds libsndfile as a DLL with statically linked FLAC, Ogg, Vorbis, Opus, mpg123 and LAME. The included `libsndfile-build` directory contains the original workflow, x64 triplet and upstream notices. LAME is the MPEG encoder from the LAME project. [Upstream build workflow](https://github.com/bastibe/libsndfile-binaries/blob/a3e6f9769d0c7e91d2d036cf0fdbe5b4bbf18b87/.github/workflows/build-libs.yml) · [LAME project](https://lame.sourceforge.io/)

## Matching the Windows build

The workflow took vcpkg from its build image. It did not record the exact vcpkg checkout. We selected tag `2024.12.16` (commit `b322364f06308bdd24823f9d8f03fe0cc86fd46f`) from December 2024. The DLL's PE timestamp is December 30, 2024. It embeds libsndfile 1.2.2, FLAC 1.4.3, Vorbis 1.3.7, Opus 1.5.2 and LAME 3.100 version strings. Its compiled mpg123 and Opus source paths contain `-66150af195.clean` and `v1.5.2-81ed242155.clean`. Applying vcpkg's SHA-512 archive-plus-ordered-patches calculation to these two included ports reproduced both suffixes exactly. Libogg 1.3.5 is the version selected by that ports tree. Rebuilding a bit-identical DLL would also require the original compiler, system libraries and runner environment. [vcpkg snapshot](https://github.com/microsoft/vcpkg/tree/b322364f06308bdd24823f9d8f03fe0cc86fd46f) · [Patch-set calculation](https://github.com/microsoft/vcpkg/blob/b322364f06308bdd24823f9d8f03fe0cc86fd46f/scripts/cmake/vcpkg_extract_source_archive.cmake)

## Build inputs

The seven library archives match their respective vcpkg port SHA-512 checksums. The vcpkg archive includes the portfiles, patches and build-system helpers. `notices` holds verbatim license files from the library archives.

| Source archive | SHA-256 |
| --- | --- |
| [libsndfile-libsndfile-1.2.2.tar.gz](https://github.com/libsndfile/libsndfile/tree/1.2.2) | `ffe12ef8add3eaca876f04087734e6e8e029350082f3251f565fa9da55b52121` |
| [mpg123-1.32.9.tar.bz2](https://www.mpg123.de/download/mpg123-1.32.9.tar.bz2) | `03b61e4004e960bacf2acdada03ed94d376e6aab27a601447bd4908d8407b291` |
| [lame-3.100.tar.gz](https://sourceforge.net/projects/lame/files/lame/3.100/) | `ddfe36cab873794038ae2c1210557ad34857a4b6bdc515785d1da9e175b1da1e` |
| [xiph-flac-1.4.3.tar.gz](https://github.com/xiph/flac/tree/1.4.3) | `0a4bb82a30609b606650d538a804a7b40205366ce8fc98871b0ecf3fbb0611ee` |
| [xiph-ogg-v1.3.5.tar.gz](https://gitlab.xiph.org/xiph/ogg/-/tree/v1.3.5) | `769ed632a71bfa8bdd3439ac7c712b74e12affdaeae2852c6a859bbbba424e68` |
| [xiph-vorbis-v1.3.7.tar.gz](https://github.com/xiph/vorbis/tree/v1.3.7) | `270c76933d0934e42c5ee0a54a36280e2d87af1de3cc3e584806357e237afd13` |
| [xiph-opus-v1.5.2.tar.gz](https://github.com/xiph/opus/tree/v1.5.2) | `9480e329e989f70d69886ded470c7f8cfe6c0667cc4196d4837ac9e668fb7404` |
| [vcpkg-2024.12.16.tar.gz](https://github.com/microsoft/vcpkg/tree/b322364f06308bdd24823f9d8f03fe0cc86fd46f) | `91202919873e34cba4c84186c50db483d09c9d249cd2257831024f0be4faa34d` |

To rebuild, unpack the vcpkg archive, bootstrap vcpkg with a supported Visual Studio C++ toolchain, and put the seven library tarballs in its `downloads` directory with the filenames above. From the vcpkg root, run the following with the absolute path to the included triplet directory. vcpkg can also fetch host build tools.

```powershell
.\vcpkg.exe install libsndfile:x64-windows-custom --overlay-triplets="PATH\TO\libsndfile-build\triplets"
```

The rebuilt decoder is `installed/x64-windows-custom/bin/sndfile.dll`. With LFDS closed, a compatible replacement can take the place of `_soundfile_data/libsndfile_x64.dll` under the portable Python runtime's `site-packages` directory.
