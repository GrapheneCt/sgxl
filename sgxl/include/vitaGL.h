/*
 * vitaGL.h - optional VitaGL compatibility header for sgxl.
 *
 * TRANSITION LAYER ONLY. sgxl-native projects should use the GLES/EGL headers plus the single
 * sgxl options entry point instead of this header. This header exists so an existing VitaGL
 * project can compile against sgxl with only the include path / link stub changed.
 *
 * The vgl* entry points are implemented in sgxl/src/api/vgl_api.cpp. The types match
 * VitaGL's definitions; hardware texture formats use the official SCE GXM enums
 * (header-only, sgxl does not link or wrap SceGxm at runtime).
 */

#ifndef VITAGL_H
#define VITAGL_H

// The VitaGL compatibility surface only exists in an sgxl build where SGXL_OPTION_VGL_COMPAT
// is defined (tools\build.ps1 -VglCompat). Without the define (the pure sgxl-only build) this
// header exposes no vgl* declarations.
#ifdef SGXL_OPTION_VGL_COMPAT

#include <stdint.h>
#include <stddef.h>

#include <gxm.h>

#include <sgxl/types.h>
#include <sgxl/gl1.h>
#include <sgxl/gl2.h>
#include <sgxl/egl.h>
#include <sgxl/sgxl_core.h>

/* VitaGL YUV420 internal formats (same values as SGXL_YUV420P_* / sgxl_hw_formats.h). */
#define VGL_YUV420P_NV12_BT601   0x18E70
#define VGL_YVU420P_NV21_BT601   0x18E71
#define VGL_YUV420P_NV12_BT709   0x18E72
#define VGL_YVU420P_NV21_BT709   0x18E73
#define VGL_YUV420P_BT601        0x18E74
#define VGL_YVU420P_BT601        0x18E75
#define VGL_YUV420P_BT709        0x18E76
#define VGL_YVU420P_BT709        0x18E77

#ifdef __cplusplus
extern "C" {
#endif

/* Memory pool selection (same enumerators as VitaGL's vglMemType). */
typedef enum
{
	VGL_MEM_VRAM = 0,     /* CDRAM */
	VGL_MEM_RAM = 1,      /* USER_RW RAM */
	VGL_MEM_PHYCONT = 2,  /* PHYCONT_USER_RW RAM */
	/* VitaGL compatibility selector. sgxl has no common-dialog memory pool: entry points
	 * that use this selector log an error and fail (vglAlloc returns NULL,
	 * vglInitWithCustomSizes/Threshold return GL_FALSE) instead of pretending to support
	 * it. */
	VGL_MEM_BUDGET = 3,
	VGL_MEM_EXTERNAL = 4, /* newlib heap */
	VGL_MEM_ALL = 5
} vglMemType;

typedef enum
{
	VGL_TYPE_NONE,
	VGL_TYPE_TEXCOORD,
	VGL_TYPE_TEXCOORD_CENTROID,
	VGL_TYPE_COLOR,
	VGL_TYPE_COLOR_CENTROID,
	VGL_TYPE_FOG,
	VGL_TYPE_FOG_CENTROID,
	VGL_TYPE_CLIP
} vglSemanticType;

typedef enum
{
	VGL_MODE_SHADER_PAIR,
	VGL_MODE_GLOBAL,
	VGL_MODE_POSTPONED
} vglSemanticMode;

/* Shader compiler optimisation levels (matches VitaGL/vitaShaRK shark_opt values). */
typedef enum shark_opt
{
	SHARK_OPT_SLOW = 0,
	SHARK_OPT_SAFE = 1,
	SHARK_OPT_DEFAULT = 2,
	SHARK_OPT_FAST = 3,
	SHARK_OPT_UNSAFE = 4
} shark_opt;

/* VitaGL splashscreen callback ABI types. sgxl has no splashscreen: the related entry
 * points (vglGetCaveBuffer, vglSetCustomSplashscreenHashColor, vglSetupCustomSplashscreen) log
 * a warning, no-op safely and never invoke these callbacks; no GL/sgxl error is recorded so the
 * game keeps running. The types exist so existing VitaGL sources compile; new code should not
 * use them. */
typedef struct
{
	SceGxmContext *context;
	SceGxmShaderPatcher *patcher;
	float elapsed_seconds;
	float delta_seconds;
	GLboolean must_stop;
} vglSplashDetails;

typedef GLboolean (*vglSplashCallback)(const vglSplashDetails *details);

SGXL_API void vglAddSemanticBinding(const GLchar *const *varying, GLint index, GLenum type);
SGXL_API void vglAddSemanticBindingHint(const GLchar *const *varying, GLenum type);
SGXL_API void *vglAlloc(uint32_t size, vglMemType type);
SGXL_API void *vglAllocFromScratch(size_t size);
SGXL_API void vglBindAttribLocation(GLuint prog, GLuint index, const GLchar *name, const GLuint num, const GLenum type);
SGXL_API GLint vglBindPackedAttribLocation(GLuint prog, const GLchar *name, const GLuint num, const GLenum type, GLuint offset, GLint stride);
SGXL_API void vglBufferData(GLenum target, const GLvoid *data);
SGXL_API void *vglCalloc(uint32_t nmember, uint32_t size);
SGXL_API void vglColorPointer(GLint size, GLenum type, GLsizei stride, GLuint count, const GLvoid *pointer);
SGXL_API void vglColorPointerMapped(GLenum type, const GLvoid *pointer);
SGXL_API void vglDrawObjects(GLenum mode, GLsizei count);
SGXL_API void *vglForceAlloc(uint32_t size, GLboolean for_gpu);
SGXL_API void *vglForceAllocAligned(uint32_t alignment, uint32_t size, GLboolean for_gpu);
SGXL_API void vglFree(void *addr);
SGXL_API void *vglGetCaveBuffer(size_t *sz);
SGXL_API uint32_t vglGetFrameNumber();
SGXL_API char *vglGetFuncName(uint32_t func);
/* sgxl: live SceGxmTexture view of the bound GL_TEXTURE_2D / GL_TEXTURE_CUBE_MAP texture.
 * Non-null even when no texture is bound (a stable zeroed slot is returned). Mutating the
 * returned 4 control words (sceGxmTextureInitLinear, GXM sampler setters) drives the backend
 * sampler on the next bind/draw; the raw descriptor is also used zero-copy when word2 points
 * at GPU-visible memory mapped with sgxlMapMemoryToGpu. Any other target returns NULL and sets
 * GL_INVALID_ENUM. */
SGXL_API SceGxmTexture *vglGetGxmTexture(GLenum target);
SGXL_API void *vglGetProcAddress(const char *name);
SGXL_API void vglGetShaderBinary(GLuint index, GLsizei bufSize, GLsizei *length, void *binary);
SGXL_API void *vglGetTexDataPointer(GLenum target);
SGXL_API void *vglGetTexPaletteDataPointer(GLenum target);
SGXL_API void vglIndexPointer(GLenum type, GLsizei stride, GLuint count, const GLvoid *pointer);
SGXL_API void vglIndexPointerDefault();
SGXL_API void vglIndexPointerMapped(const GLvoid *pointer);
/* The first argument of the vglInit* entries is VitaGL's legacy_pool_size. sgxl maps it to
 * SgxlOptions.immediate_buffer_initial_size, the initial capacity in bytes of the GL1
 * immediate-mode vertex buffer: allocated from the internal CPU heap on first glBegin and
 * grown on demand. A non-positive value keeps the configured value. */
SGXL_API GLboolean vglInit(int legacy_pool_size);
SGXL_API GLboolean vglInitExtended(int legacy_pool_size, int width, int height, int ram_threshold, SceGxmMultisampleMode msaa);
SGXL_API GLboolean vglInitWithCustomSizes(int legacy_pool_size, int width, int height, int ram_pool_size, int cdram_pool_size, int phycont_pool_size, int cdlg_pool_size, SceGxmMultisampleMode msaa);
SGXL_API GLboolean vglInitWithCustomThreshold(int pool_size, int width, int height, int ram_threshold, int cdram_threshold, int phycont_threshold, int cdlg_threshold, SceGxmMultisampleMode msaa);
SGXL_API void vglLazyFree(void *addr);
SGXL_API void *vglMalloc(uint32_t size);
SGXL_API size_t vglMallocUsableSize(void *ptr);
SGXL_API size_t vglMemFree(vglMemType type);
SGXL_API size_t vglMemTotal(vglMemType type);
SGXL_API void *vglMemalign(uint32_t alignment, uint32_t size);
SGXL_API void vglOverloadTexDataPointer(GLenum target, void *data);
SGXL_API void vglOverloadTexPaletteDataPointer(GLenum target, void *data);
SGXL_API void vglOverrideTexFormat(GLenum target);
SGXL_API void vglPhycontMemLazyInit(size_t size);
SGXL_API void vglReadPixels(GLint x, GLint y, GLsizei width, GLsizei height, GLenum format, GLenum type, GLvoid *data);
SGXL_API void *vglRealloc(void *ptr, uint32_t size);
SGXL_API void vglSetCircularPoolSize(uint32_t size);
SGXL_API void vglSetCustomSplashscreenHashColor(float r, float g, float b, float a);
SGXL_API void vglSetDisplayBufferCount(int count);
SGXL_API void vglSetDisplayCallback(void (*cb)(void *framebuf));
SGXL_API void vglSetFragmentBufferSize(uint32_t size);
SGXL_API void vglSetFramebufferStoreLoadMode(GLuint id, GLboolean store, GLboolean load);
SGXL_API void vglSetParamBufferSize(uint32_t size);
SGXL_API void vglSetSemanticBindingMode(GLenum mode);
SGXL_API void vglSetShaderAssociationPath(const char *path);
SGXL_API void vglSetShaderCachePath(const char *path);
/* sgxl extension: base SgxlOptions/SgxlOptionsExt for subsequent vglInit*() calls. Call before
 * the first vglInit*; NULL leaves the corresponding part at its default. vglInit* arguments
 * override the display size, MSAA, immediate-mode buffer initial size and pool budgets; all
 * other fields and the extended struct are passed through to sgxlConfigure(). */
SGXL_API GLboolean vglSetSgxlOptions(const SgxlOptions *options, const SgxlOptionsExt *ext);
SGXL_API void vglSetTextureCacheFrequency(GLuint freq);
SGXL_API void vglSetUSSEBufferSize(uint32_t size);
SGXL_API void vglSetVDMBufferSize(uint32_t size);
SGXL_API void vglSetVertexAttribPoolSize(uint32_t main_size, uint32_t aux_size);
SGXL_API void vglSetVertexBufferSize(uint32_t size);
SGXL_API void vglSetupCustomSplashscreen(vglSplashCallback init_callback, vglSplashCallback term_callback, vglSplashCallback main_callback, GLboolean clear_screen);
SGXL_API void vglSetupGarbageCollector(int priority, int affinity);
SGXL_API void vglSetupRenderTargetScenesNum(uint8_t display_size, uint8_t fbo_size);
SGXL_API void vglSetupRuntimeShaderCompiler(shark_opt opt_level, int32_t use_fastmath, int32_t use_fastprecision, int32_t use_fastint);
SGXL_API void vglSetupScratchMemory(GLboolean scratch_for_dynamic, GLboolean scratch_for_stream);
SGXL_API void vglSetupShaderPatcher(uint32_t buffer_mem_size, uint32_t vertex_usse_mem_size, uint32_t fragment_usse_mem_size);
SGXL_API void vglSetupTexture(GLenum target, void *data, SceGxmTextureFormat format, SceGxmTextureType type, GLsizei width, GLsizei height, GLsizei mip_count);
SGXL_API void vglShaderGxpBinary(GLsizei count, const GLuint *handles, const void *binary, GLsizei length);
SGXL_API void vglSwapBuffers(GLboolean has_commondialog);
SGXL_API GLboolean vglSwapResolution(int width, int height);
SGXL_API void vglTexCoordPointer(GLint size, GLenum type, GLsizei stride, GLuint count, const GLvoid *pointer);
SGXL_API void vglTexCoordPointerMapped(const GLvoid *pointer);
SGXL_API void vglTexImageDepthBuffer(GLenum target);
SGXL_API void vglUseCachedMem(GLboolean use);
SGXL_API void vglUseExtraMem(GLboolean usage);
SGXL_API void vglUseLowPrecision(GLboolean val);
SGXL_API void vglUseTripleBuffering(GLboolean usage);
SGXL_API void vglUseVramForUSSE(GLboolean usage);
SGXL_API void vglVertexAttribPointer(GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, GLuint count, const GLvoid *pointer);
SGXL_API void vglVertexAttribPointerMapped(GLuint index, const GLvoid *pointer);
SGXL_API void vglVertexPointer(GLint size, GLenum type, GLsizei stride, GLuint count, const GLvoid *pointer);
SGXL_API void vglVertexPointerMapped(GLint size, const GLvoid *pointer);
SGXL_API void vglWaitVblankStart(GLboolean enable);

#ifdef __cplusplus
}
#endif

#endif /* SGXL_OPTION_VGL_COMPAT */

#endif /* VITAGL_H */
