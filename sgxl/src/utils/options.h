#ifndef SGXL_UTILS_OPTIONS_H
#define SGXL_UTILS_OPTIONS_H

// Compile-time options of the sgxl library.
//
// Boolean options are preprocessor symbols that are either DEFINED (enabled) or UNDEFINED
// (disabled); never assign them 0/1 values. Check them with #ifdef/#ifndef (or
// defined()/!defined()), not #if SGXL_OPTION_X. Defaults for the build are supplied by the
// project files (sgxl.vcxproj properties map to the defines): the default-on options
// SGXL_OPTION_SHACCCG_EXT and SGXL_OPTION_MERGE_TRIANGLE_STRIPS are defined there unless
// explicitly disabled; SGXL_OPTION_VGL_COMPAT is defined for the -VglCompat build; Debug
// defines SGXL_OPTION_LOG_ENABLE. Host builds define the options they need on the compiler
// command line.
//
// Nothing else in the library introduces ad-hoc compile-time switches; runtime options
// (shader pipeline selection, cache path, display settings, tuning, diagnostics, ...) are
// APIs in sgxl_ext.h / sgxl_shader_pipeline.h and the public SgxlOptions/SgxlOptionsExt
// structs configured through sgxlConfigure().
//
// Options:
//   SGXL_OPTION_KICK_DRY_RUN          Build/validate/log the TA job but never call SGXKickTA.
//   SGXL_OPTION_SHACCCG_EXT           SceShaccCgExt integration (raw-Cg templates/pragmas).
//                                     Default: defined (project default true).
//   SGXL_OPTION_VGL_COMPAT            VitaGL compatibility layer (vgl* adapters). Default:
//                                     undefined (pure sgxl library); -VglCompat defines it.
//   SGXL_OPTION_THREADED_STAGING      Parallel large client-array staging copies (3 kernel
//                                     workers + caller). Default: undefined.
//   SGXL_OPTION_MERGE_TRIANGLE_STRIPS Merge compatible consecutive triangle-strip draws into
//                                     one indexed draw. Default: defined (project default true).
//   SGXL_OPTION_PROFILE               In-memory frame/submit profiling apparatus. Default:
//                                     undefined.
//   SGXL_OPTION_LOG_ENABLE            SGXL_LOG_* UART / ring-buffer sink path. Default:
//                                     defined in Debug, undefined in Release.
//   SGXL_OPTION_FILE_LOG_ENABLE       SGXL_LOG_* file sink via SgxlOptions.log_path. Default:
//                                     undefined.
//   SGXL_OPTION_HAVE_GL_HEADERS       Consumer-side: the application already provides the
//                                     GL/EGL scalar typedefs (types.h skips its own).
//   SGXL_OPTION_GLSL_TEXTURE_SIZE     GLSL translator: rewrite textureSize() calls into hidden
//                                     float2 uniforms updated per draw from the bound texture
//                                     (VitaGL HAVE_GLSL_TEXTURE_SIZE). Default: undefined.
//   SGXL_OPTION_GLSL_UBOS             GLSL translator: rewrite GLSL uniform blocks to Cg
//                                     BUFFER[] semantics (VitaGL HAVE_GLSL_UBOS). Default:
//                                     undefined.
//   SGXL_OPTION_UNPURE_TEXTURES       Allow a texture's first upload to be at a non-zero mip
//                                     level; that level becomes the effective base level
//                                     (VitaGL UNPURE_TEXTURES). Default: undefined.
//   SGXL_OPTION_UNPURE_TEXCOORDS      GL1 FFP: multitexture whose first enabled texture unit is
//                                     not unit 0; the first enabled unit becomes the FFP base
//                                     unit (VitaGL UNPURE_TEXCOORDS). Default: undefined.
//
// Non-option numeric build knob (not an SGXL_OPTION; define to a value, default 99):
//   SGXL_DRIVER_STAGE_LIMIT=1..99     Stop driver initialization after stage N (Debug stage limit).

#if defined(SGXL_DRIVER_STAGE_LIMIT) && ((SGXL_DRIVER_STAGE_LIMIT < 1) || (SGXL_DRIVER_STAGE_LIMIT > 99))
#error "SGXL_DRIVER_STAGE_LIMIT must be in 1..99 (99 = all stages)"
#endif

#endif // SGXL_UTILS_OPTIONS_H
