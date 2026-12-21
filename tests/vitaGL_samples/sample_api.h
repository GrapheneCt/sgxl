#ifndef SGXL_SAMPLE_API_H
#define SGXL_SAMPLE_API_H

/*
 * Contract for modules under tests/vitaGL_samples/samples/:
 *
 *   int  sample_<mode>_init(void);     0 => ready; non-zero => failure (wrapper logs FAIL)
 *   void sample_<mode>_frame(void);    render + present ONE frame (vglSwapBuffers included)
 *   void sample_<mode>_shutdown(void); optional (declare/define only if needed)
 *
 * The wrapper (main.cpp) selects the mode from ux0:data/sgxl_sample_mode.txt, calls init once,
 * calls frame() once per frame, then after verifyFrame frames scans the displayed CDRAM buffer
 * for a dominant background colour + non-background content, checks glGetError(), logs
 * "SAMPLE_<TAG> ... PASS/FAIL", calls shutdown(), sgxlTerminate(), logs DONE and exits.
 *
 * Sample modules are compiled into the same app. Use file-static globals/helpers to avoid
 * cross-module symbol collisions, and wrap exported functions in extern "C" for .cpp files
 * (plain C files already have C linkage).
 *
 * Assets are deployed under ux0:data/sgxl_samples/<sample>/... (see tools/hw_regress.py).
 */
#endif
