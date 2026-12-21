# sgxl

Native OpenGL driver for PSP2.

sgxl is in an experimental state and has been tested only in synthetic tests and benchmarks.
The VitaGL compatibility layer is not guaranteed to be fully accurate and is provided only for the initial transition and testing of VitaGL-based projects.

Documentation is available in [docs/sdk](docs/sdk).

Note that due to the scope of the library, not all of the code has been human-verified. Although the library has gone through substantial stability testing, crashes and errors may still occur.

## Credits

- [PVR_PSP2 project](https://github.com/GrapheneCt/PVR_PSP2) — Reference native SGX driver implementation.
- [shoui520/psp2](https://github.com/shoui520/psp2) — PSP2 firmware RE.
- [Rinnegatamante/vitaGL](https://github.com/Rinnegatamante/vitaGL) — Reference feature set, vgl compatibility layer, shader compiler pipeline (GLSL translator, SceShaccCg wrapper, etc.).
- [bythos14/SceShaccCgExt](https://github.com/bythos14/SceShaccCgExt) — SceShaccCg extensions.