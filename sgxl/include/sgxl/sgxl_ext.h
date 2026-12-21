/*
 * sgxl - graphics library for PS Vita with a VitaGL-compatible public API.
 *
 * Public C API. Entry point names/signatures and GL/EGL constant values are
 * compatible with VitaGL, so existing VitaGL game code can use this header unchanged.
 * Non-standard additions use the sgxl/SGXL_ prefixes.
 */

#ifndef SGXL_SGXL_EXT_H
#define SGXL_SGXL_EXT_H

#include "types.h"
#include "enums.h"
#include "sgxl_hw_formats.h"

/*
 * sgxl extension layer (OPTIONAL).
 *
 * This header contains only sgxl-specific additions: library lifecycle/version/error codes,
 * extension-format constants, debug/verification probes, logging controls and the pluggable
 * shader-pipeline API. It does not declare the VitaGL `vgl*` surface.
 *
 * The VitaGL compatibility API is a separate OPTIONAL layer in <vitaGL.h> (implementation:
 * src/api/vgl_api.cpp). sgxl-native projects use the GLES/EGL-compliant headers plus the single
 * sgxl options entry point and do not include <vitaGL.h>; see docs/project/API_LAYERS.md and
 * DIRECTIVES.md item 12.
 */
#ifdef __cplusplus
extern "C" {
#endif

/* SGXL_VERSION_* / SGXL_ERROR_* are core constants declared in <sgxl/types.h>. */

/*
 * Map arbitrary CPU-accessible, 4 KiB-aligned memory into the GPU address space through
 * PVRSRVMapMemoryToGpu (identity mapping, like GXM's sceGxmMapMemory user-surface path).
 * This lets external producers (sceAvPlayer frame buffers, video/camera DSP buffers) be
 * sampled directly by sgxl textures with zero copy: pass the mapped device address to the
 * live GXM view (sceGxmTextureInitLinear) or use sgxlMapMemoryToGpu's outGpuAddress.
 * Returns 1 on success and writes the GPU address; 0 on failure (not initialized, invalid
 * alignment/size, or the driver mapping failed). Unmap with sgxlUnmapMemoryFromGpu() after the
 * GPU is finished with the memory (glFinish first).
 */
SGXL_API int sgxlMapMemoryToGpu(void *cpuAddress, uint32_t size, uint32_t *outGpuAddress);
SGXL_API void sgxlUnmapMemoryFromGpu(void *cpuAddress);

/* Shader compiler optimisation level (values match VitaGL's shark_opt enum). */
typedef enum SgxlShaderOptLevel
{
	SGXL_SHADER_OPT_SLOW = 0,       /* O0 */
	SGXL_SHADER_OPT_SAFE = 1,       /* O1 */
	SGXL_SHADER_OPT_DEFAULT = 2,    /* O2 */
	SGXL_SHADER_OPT_FAST = 3,       /* O3 */
	SGXL_SHADER_OPT_UNSAFE = 4      /* Ofast */
} SgxlShaderOptLevel;

/* Memory pool selection for the sgxl/vitaGL allocator extensions. */
typedef enum SgxlMemType
{
	SGXL_MEM_VRAM = 0,      /* CDRAM */
	SGXL_MEM_RAM = 1,       /* USER_RW RAM */
	SGXL_MEM_PHYCONT = 2,   /* PHYCONT_USER_RW RAM */
	SGXL_MEM_EXTERNAL = 4,  /* newlib heap */
	SGXL_MEM_ALL = 5
} SgxlMemType;

/* Shader semantic type hints for the GLSL translator. */
typedef enum SgxlSemanticType
{
	SGXL_TYPE_NONE,
	SGXL_TYPE_TEXCOORD,
	SGXL_TYPE_TEXCOORD_CENTROID,
	SGXL_TYPE_COLOR,
	SGXL_TYPE_COLOR_CENTROID,
	SGXL_TYPE_FOG,
	SGXL_TYPE_FOG_CENTROID,
	SGXL_TYPE_CLIP
} SgxlSemanticType;

/* Semantic binding resolution mode of the GLSL translator. */
typedef enum SgxlSemanticMode
{
	SGXL_MODE_SHADER_PAIR,
	SGXL_MODE_GLOBAL,
	SGXL_MODE_POSTPONED
} SgxlSemanticMode;

/* Library lifecycle (sgxl-specific). */
SGXL_API void sgxlTerminate(void);
SGXL_API uint32_t sgxlGetVersion(void);
SGXL_API int32_t sgxlGetLastError(void);

/*
 * The VitaGL-compatible vgl* entry points are NOT declared here: they live in the OPTIONAL
 * compatibility header <vitaGL.h> (implementation: src/api/vgl_api.cpp). sgxl-native projects
 * use the GLES/EGL-compliant headers plus the single sgxl options entry point and never include
 * <vitaGL.h>; see docs/project/API_LAYERS.md.
 */
/* sgxl debug: write a texture's raw A8B8G8R8 surface memory to a file (diagnostics). */
SGXL_API void sgxlDebugDumpTexture(GLuint texture, const char *path);
// Runs the CPU vs sceDmacMemcpy/sceDmacMemset vs PTLA/2D memory benchmark and writes a CSV.
// Returns 1 on success. Requires an initialized context.
SGXL_API int sgxlDebugRunMemoryBenchmark(const char *path);

// Frame-time counters for performance work. The counters are cumulative since the previous
// call and are reset by the call (so a render loop can sample per-frame/per-window deltas).
typedef struct SgxlFrameStats
{
	uint32_t struct_size;      // sizeof(SgxlFrameStats)
	uint32_t frame_count;      // presented frames so far (absolute)
	uint32_t draw_calls;       // recorded draw calls since the previous query
	uint32_t kicks;            // submitted TA kicks since the previous query
	uint32_t presents;         // completed presents since the previous query
	uint64_t cpu_submit_us;    // CPU time spent building/submitting kicks
	uint64_t gpu_wait_us;      // CPU time blocked waiting for GPU completion at present
	uint64_t bundle_us;        // CPU time building the frame program bundle (PDS/USSE/background)
	uint64_t begin_frame_us;   // CPU time in backend beginFrame (heap/staging reset)
	uint64_t end_frame_us;     // CPU time in backend endFrame (input assembly + bundle + submit)
	uint64_t present_us;       // CPU time in backend present (deferred scene + GPU wait)
	uint64_t submit_wait_us;   // per-frame submit/prepare wait accumulated in endFrame
	uint64_t queue_wait_us;    // main-thread time blocked on display-queue backpressure
	uint64_t display_busy_us;  // display-queue thread time waiting GPU + flipping
} SgxlFrameStats;
SGXL_API int sgxlDebugGetFrameStats(SgxlFrameStats *stats);
// Diagnostics/test helper: copies the linked stage's native GXP binary (stage 0 = vertex,
// 1 = fragment) into buffer. Returns 0 on copy, 1 when *outSize was filled but buffer is null/
// too small, -1 when the program/stage has no compiled GXP.
SGXL_API int sgxlDebugGetProgramGxp(GLuint program, int stage, void *buffer,
	uint32_t buffer_size, uint32_t *out_size);
/* Returns the 4 texture control words (same bits VitaGL exposed as SceGxmTexture). */
SGXL_API SgxlTextureDesc *sgxlGetTextureDesc(GLenum target);

/* Logging: 0=trace 1=debug 2=info (default Debug) 3=warning 4=error 5=silent.
 * Debug builds default to info; raise to trace/debug only for focused debugging, since the
 * UART is slow and verbose logging slows the app down. The log sink is selected through
 * SgxlOptions::log_buffer/log_buffer_size (ring buffer) or the UART/libdbg sink by default;
 * compile with both SGXL_OPTION_LOG_ENABLE undefined and SGXL_OPTION_FILE_LOG_ENABLE undefined to remove all logging. */
SGXL_API void sgxlSetLogLevel(int level);
SGXL_API int sgxlGetLogLevel(void);

/* Debug-only per-file log level override (release builds are compiled out and these
 * return immediately): messages whose __FILE__ contains fileSubstring are filtered with
 * the given level. First matching rule wins; pass NULL/"" to clear all rules.
 * level: 0=trace 1=debug 2=info 3=warning 4=error.
 * The global initial level can also be set with SgxlOptionsExt::log_level. Per-file rules are
 * code/API-only. */
SGXL_API int sgxlSetLogLevelFile(const char *fileSubstring, int level);
SGXL_API void sgxlClearLogLevelFiles(void);

/* Debug helper: CPU-fill every display buffer with 0xAARRGGBB. Used to tell
 * "the GPU never wrote the surface" apart from "the GPU wrote black". */
SGXL_API void sgxlDebugFillDisplayBuffers(uint32_t argb);

/* Debug helper: read one A8B8G8R8 pixel (0xAARRGGBB) from any display buffer.
 * Returns 0 on success, negative on an invalid request. Lets a test distinguish "wrote
 * the other buffer" from "never wrote anything" after a GPU fault investigation. */
SGXL_API int sgxlDebugSampleDisplayBuffer(uint32_t bufferIndex, uint32_t x, uint32_t y,
	uint32_t *outArgb);

/* Debug helper: wait for the GPU to finish, then write the whole display buffer
 * as raw 0xAARRGGBB words (pitch * height * 4 bytes) to path. Returns 0 on success. */
SGXL_API int sgxlDebugWriteDisplayBuffer(uint32_t bufferIndex, const char *path);
/* Debug: dump the bound off-screen framebuffer's colour surface (raw A8B8G8R8). 0 = ok. */
SGXL_API int sgxlDebugWriteBoundFramebuffer(const char *path);
/* Debug: submit the frame's pending kick WITHOUT presenting (mid-frame submit). Subsequent
 * draws start a new kick for the same logical frame, which the next swap presents. */
SGXL_API void sgxlDebugFlushFrame(void);
/* Debug/benchmark helper: block until the GPU has finished ALL submitted work (all kick
 * tokens complete). Use around a batch of frames with the display flip skipped
 * (SgxlOptionsExt::skip_present) for vsync-independent throughput measurements. */
SGXL_API void sgxlDebugWaitIdle(void);

/* Debug: sample one pixel of the bound off-screen framebuffer's colour surface (CPU read). */
SGXL_API int sgxlDebugSampleBoundFramebuffer(uint32_t x, uint32_t y, uint32_t *outArgb);

/* Debug helper: immediate-mode (glBegin/glEnd) state of the current context. */
SGXL_API int sgxlDebugGetImmediateState(uint32_t *active, uint32_t *count, uint32_t *mode);
// Debug: fill the display back buffer through the PTLA/2D hardware transfer queue
// (fillWord is the raw A8B8G8R8 memory word the PTLA fill engine writes).
SGXL_API int sgxlDebugPtlaFill(uint32_t fillWord);
// Debug: PTLA fill the current display back buffer, then PTLA 1:1 copy it to the other
// display buffer; samples both centres on the CPU (raw A8B8G8R8 words).
SGXL_API int sgxlDebugPtlaCopyFill(uint32_t fillWord, uint32_t *outSourceCentre,
	uint32_t *outDestinationCentre);

/* Debug/validation hook: force the pre-FFP backend clear path (background clear object,
 * no clear draw) to test state/terminate/background submission in isolation. */
SGXL_API void sgxlSetForceBackendClear(int enable);
SGXL_API int sgxlGetForceBackendClear(void);

#ifdef __cplusplus
}
#endif

#endif /* SGXL_SGXL_EXT_H */
