/*
 * sgxl - graphics library for PS Vita with a VitaGL-compatible public API.
 *
 * Public C API. Entry point names/signatures and GL/EGL constant values are
 * compatible with VitaGL, so existing VitaGL game code can use this header unchanged.
 * Non-standard additions use the sgxl/SGXL_ prefixes.
 */

#ifndef SGXL_TYPES_H
#define SGXL_TYPES_H

#include <stdint.h>
#include <stddef.h>

/*
 * Fixed-width GL/EGL scalar types.
 *
 * These are plain typedefs with the same underlying widths as VitaGL's macro
 * definitions, so the public ABI matches VitaGL and the types can be used as real C
 * types.
 */
#ifndef SGXL_OPTION_HAVE_GL_HEADERS
typedef uint32_t GLbitfield;
typedef uint8_t GLboolean;
typedef int8_t GLbyte;
typedef uint8_t GLubyte;
typedef char GLchar;
typedef int16_t GLshort;
typedef uint16_t GLushort;
typedef int32_t GLint;
typedef uint32_t GLuint;
typedef int32_t GLfixed;
typedef int64_t GLint64;
typedef uint64_t GLuint64;
typedef int32_t GLsizei;
typedef uint32_t GLenum;
typedef int32_t GLintptr;
typedef uint32_t GLsizeiptr;
typedef int32_t GLsync;
typedef float GLfloat;
typedef float GLclampf;
typedef double GLdouble;
typedef double GLclampd;
typedef void GLvoid;
typedef int32_t GLclampx;
typedef int32_t EGLBoolean;
typedef void * EGLDisplay;
typedef uint32_t EGLenum;
typedef void * EGLSurface;
typedef void * EGLContext;
typedef void * EGLConfig;
typedef int32_t EGLint;
typedef int64_t EGLint64;
typedef uint64_t EGLuint64;
typedef void * NativeDisplayType;
#endif /* SGXL_OPTION_HAVE_GL_HEADERS */

/* SGXL-specific scalar aliases used by the public extensions. */
typedef int32_t SgxlBool;
typedef uint32_t SgxlEnum;
typedef uint32_t SgxlUInt;
typedef int32_t SgxlInt;
typedef float SgxlFloat;
typedef uint64_t SgxlTimeNs;

/*
 * Public entry point export decoration. Games include these headers without
 * SGXL_BUILD defined, so SGXL_API expands to nothing for them; only the library
 * build marks its entry points as PRX exports.
 */
#if defined(SGXL_BUILD)
#define SGXL_API __declspec (dllexport)
#else
#define SGXL_API
#endif

/* sgxl API/library version, encoded as (major << 16) | (minor << 8) | patch. */
#define SGXL_VERSION_MAJOR 0
#define SGXL_VERSION_MINOR 1
#define SGXL_VERSION_PATCH 0
#define SGXL_MAKE_VERSION(major, minor, patch) (((uint32_t)(major) << 16) | ((uint32_t)(minor) << 8) | (uint32_t)(patch))
#define SGXL_VERSION SGXL_MAKE_VERSION(SGXL_VERSION_MAJOR, SGXL_VERSION_MINOR, SGXL_VERSION_PATCH)

/* SGXL error codes (sgxlGetLastError). 0 means "no error". These are core constants: the
 * core GL/EGL layer and the optional extension layer both use them. */
#define SGXL_ERROR_NONE 0
#define SGXL_ERROR_NOT_INITIALIZED 1
#define SGXL_ERROR_INVALID_ARGUMENT 2
#define SGXL_ERROR_OUT_OF_MEMORY 3
#define SGXL_ERROR_UNSUPPORTED 4
#define SGXL_ERROR_BACKEND 5
#define SGXL_ERROR_SHADER_PIPELINE 6
#define SGXL_ERROR_SHADER_PIPELINE_NOT_FOUND 7
#define SGXL_ERROR_SHADER_PIPELINE_BUSY 8
#define SGXL_ERROR_SHADER_PIPELINE_UNSUPPORTED 9

/*
 * Opaque native descriptor returned by sgxlGetTextureDesc: the four GXM texture
 * control words, exposed as an sgxl type so no SceGxm header or type leaks into game
 * code. The layout matches VitaGL's SceGxmTexture view.
 */
typedef struct SgxlTextureDesc
{
	uint32_t controlWords[4];
} SgxlTextureDesc;

#endif /* SGXL_TYPES_H */
