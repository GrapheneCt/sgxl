/*
 * Standard-path compatibility header for sgxl: GL/glext.h forwards to the sgxl API header.
 * Existing GLES/EGL/GL sources can keep their standard includes unchanged.
 */
#ifndef SGXL_GL_GLEXT_H
#define SGXL_GL_GLEXT_H
#include <sgxl/gl1.h>
#include <sgxl/sgxl_ext.h>
#endif /* SGXL_GL_GLEXT_H */
