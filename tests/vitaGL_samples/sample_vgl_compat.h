#ifndef SGXL_SAMPLE_VGL_COMPAT_H
#define SGXL_SAMPLE_VGL_COMPAT_H

/*
 * Tiny source-level compatibility shim for running the shared sample modules against both
 * sgxl's vgl* compatibility layer and the user's real VitaGL port.
 *
 * Real VitaGL's vglInit/vglInitExtended/vglInitWithCustomSizes returns `res_fallback`
 * (GL_FALSE for a normal 960x544 init, GL_TRUE only when the requested size was clamped to
 * the display maximum). The official samples ignore that return value; sgxl's vgl*
 * returns GL_TRUE on success, and these ported modules added failure checks for sgxl.
 * Under VITAGL_SAMPLE_REAL_PORT the return value therefore must not be treated as a failure
 * indicator. The real port library is used unmodified; only these sample checks adapt.
 */
#ifdef VITAGL_SAMPLE_REAL_PORT
/* Evaluate the init call (it has side effects!) but do not treat its return value as an
 * error indicator on real VitaGL. */
#define SAMPLE_VGL_INIT_OK(result) ((void)(result), 1)
#else
#define SAMPLE_VGL_INIT_OK(result) ((result) != 0)
#endif

#endif /* SGXL_SAMPLE_VGL_COMPAT_H */
