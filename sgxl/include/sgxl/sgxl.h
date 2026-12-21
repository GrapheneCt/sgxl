/*
 * sgxl - graphics library for PS Vita with a VitaGL-compatible public API.
 *
 * Public C API. Entry point names/signatures and GL/EGL constant values are
 * compatible with VitaGL, so existing VitaGL game code can use this header unchanged.
 * Non-standard additions use the sgxl/SGXL_ prefixes.
 */

#ifndef SGXL_SGXL_H
#define SGXL_SGXL_H

/*
 * Umbrella header: the complete sgxl public API (GL1 + GL2 + EGL + sgxl*).
 *
 * #include <sgxl.h> works like #include <vitaGL.h>: it declares every GL/EGL entry
 * point plus the sgxl-specific extensions.
 */
#include "types.h"
#include "enums.h"
#include "gl1.h"
#include "gl2.h"
#include "egl.h"
#include "sgxl_core.h"
#include "sgxl_ext.h"
#include "sgxl_shader_pipeline.h"
#include "sgxl_dialog.h"

#endif /* SGXL_SGXL_H */
