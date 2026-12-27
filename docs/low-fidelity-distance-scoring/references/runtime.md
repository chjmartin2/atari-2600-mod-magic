# Portable runtime

The Windows x64 ZIP runs after extraction. Use the launcher in the same directory as `SKILL.md`. Relative audio paths are resolved from the directory where you invoke it. Its bundled interpreter uses an isolated module path. The source edition can be run with a separate Python environment and the packages in `requirements.txt`.

The portable build ships CPython, NumPy, SoXR, SoundFile and its decoder dependencies. Exact package versions are recorded in `runtime/VERSIONS.txt`. CPython's license is in `runtime/LICENSE.txt`. The Python distributions retain their license files under `runtime/Lib/site-packages`. The libsndfile DLL remains replaceable. Its codec sources, upstream patch information, notices and the SoXR source distribution are under `runtime/sources`. The original LFDS code and files adapted from MOD Magic use the repository's [GNU GPL license](../LICENSE).

Zimtohrli runs locally on the CPU with a shared reference analysis across candidates. Its native library, pinned sources and build instructions are included. Exact unrestricted dynamic time warping grows quadratically with duration. If memory is insufficient, the scorer reports that the complete measurement could not be made. A deliberately selected passage can be scored as an excerpt. [Native scorer build and parity checks](../native/BUILD.md)

To verify a portable installation from its skill directory, run:

```powershell
.\runtime\python.exe -B -m unittest discover -s tests -v
```
