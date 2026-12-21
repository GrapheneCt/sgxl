/*
 * Standard-path compatibility header for sgxl: GL/gl.h forwards to the sgxl API header.
 * Existing GLES/EGL/GL sources can keep their standard includes unchanged.
 */
#ifndef SGXL_GL_GL_H
#define SGXL_GL_GL_H
#include <sgxl/gl1.h>
#endif /* SGXL_GL_GL_H */
