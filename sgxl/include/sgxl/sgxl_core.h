/*
 * sgxl_core.h - CORE sgxl API (GLES/EGL-compliant path).
 *
 * This is the header sgxl-native projects use: it declares the standard GL1/GL2/EGL entry
 * points plus three sgxl-specific functions: sgxlInitOptions(), sgxlInitOptionsExt() and
 * sgxlConfigure(). sgxlConfigure() carries all library-specific options in a single required
 * struct plus an optional extended struct. After sgxlConfigure() the application works only
 * with standard GLES/GL and EGL calls.
 *
 * The VitaGL compatibility API (vgl*) and the sgxl extension APIs (sgxl* debug/log/shader
 * pipeline) are OPTIONAL layers in separate headers (<vitaGL.h>, <sgxl/sgxl_ext.h>) and are
 * never required by this header. See docs/project/API_LAYERS.md and DIRECTIVES.md item 12.
 */

#ifndef SGXL_CORE_H
#define SGXL_CORE_H

#include "types.h"
#include "enums.h"
#include "gl1.h"
#include "gl2.h"
#include "egl.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Library options for sgxlConfigure(). A caller MUST initialise the struct with
 * sgxlInitOptions() (or copy one already initialised by that function) before changing
 * fields and passing it to sgxlConfigure(); a NULL pointer or a zero-initialised struct is
 * rejected. Defaults set by sgxlInitOptions():
 *   960x544, three display buffers, vsync enabled, no MSAA, 256 KiB immediate-mode buffer initial size,
 *   64 KiB CPU heap (auto-extend on), derived arena/depth heaps (auto-extend per heap),
 *   16 MiB texture heap (auto-extend on), no forced backend clear, default shader options,
 *   shader disk cache disabled, no diagnostic file log.
 *
 * Runtime options for diagnostics, tuning and advanced controls live in SgxlOptionsExt.
 */
typedef struct SgxlOptions
{
	uint32_t struct_size;      /* sizeof(SgxlOptions); set by sgxlInitOptions(); validated */
	int32_t width;             /* display width in pixels; default 960; must be > 0 */
	int32_t height;            /* display height in pixels; default 544; must be > 0 */
	int32_t display_buffer_count; /* default 3; valid 2..3 */
	int32_t vsync;             /* default 1 (enabled); 0 disables; any non-zero enables */
	int32_t msaa_mode;         /* SceGxmMultisampleMode: 0 none (default), 1 2x, 2 4x */
	int32_t immediate_buffer_initial_size; /* GL1 immediate-mode buffer initial size; default 256 KiB; > 0 */
	int32_t heap_size;         /* initial sgxl internal CPU heap bytes; default 64 KiB; must be > 0 */
	int32_t heap_auto_extend;  /* internal CPU heap auto-extend: default 1 (enabled), >0 on, <=0 off */
	/* GPU heaps (libheap over a GPU-mapped memblock).
	 * arena_heap_size / depth_heap_size use -1 (the default) for the automatic derived size:
	 *   arena: staging requirements + 64 KiB slack;
	 *   depth: display depth surface + 64 KiB slack (also covering MSAA depth).
	 * Set a positive byte count to pin the initial heap size. */
	int32_t arena_heap_size;        /* default -1 (automatic); >0 fixed initial bytes */
	int32_t arena_heap_auto_extend; /* default 0 (off); >0 on, <=0 off */
	int32_t arena_heap_spillover;   /* default 0 (off); >0 on, <=0 off: USER_NC -> CDRAM -> PHYCONT */
	int32_t depth_heap_size;        /* default -1 (automatic); >0 fixed initial bytes (CDRAM) */
	int32_t depth_heap_auto_extend; /* default 1 (enabled); >0 on, <=0 off */
	int32_t depth_heap_spillover;   /* default 0 (off); >0 on, <=0 off: CDRAM -> USER_NC -> PHYCONT */
	/* Separate texture heap (`sgxl_texture_heap`, CDRAM): every texture is allocated directly
	 * from this heap (no slab arena). */
	int32_t texture_heap_size;        /* default 16 MiB; must be > 0 */
	int32_t texture_heap_auto_extend; /* default 1 (enabled); >0 on, <=0 off */
	int32_t texture_heap_spillover;   /* default 0 (off); >0 on, <=0 off: CDRAM -> USER_NC -> PHYCONT */
	int32_t force_backend_clear; /* default 0: normal clear path; non-zero: force backend clear */
	int32_t use_low_precision;   /* default 0; non-zero: GLSL translator low precision */
	/* End-user runtime feature switches: */
	int32_t force_depth_store;   /* default 0; non-zero forces ZLS depth/stencil load/store every kick
	                              * (VitaGL STORE_DEPTH_STENCIL analog; use for depth persistence/readback) */
	int32_t ffp_wvp_gpu;         /* default 0; non-zero uses split FFP WVP (projection in the uniform,
	                              * modelview multiply on the GPU) */
	int32_t fixed_pvr_attributes; /* default 0: FFP GL_FIXED uses the VitaGL bitcast model when
	                               * SceShaccCgExt is available and falls back to PVR unpack otherwise;
	                               * non-zero forces PVR PDS unpack (16.16 words) */
	int32_t disable_shacccg_ext; /* default 0: use SceShaccCgExt when available; non-zero forces the
	                              * stock shader compiler */
	/* Optional shader disk cache directory. NULL (default) disables the disk cache; a non-empty
	 * path enables it. vglSetShaderCachePath() sets the same path for the VGL layer. */
	const char *shader_cache_path;
	/* Optional in-memory circular log sink. Both log_buffer and log_buffer_size must be
	 * non-zero/non-NULL to select it: SGXL_LOG_* lines are then written directly into the
	 * buffer as raw bytes (newline terminated per line; oldest bytes are overwritten when
	 * full; no flush/drain call is required). If either field is zero, the UART/libdbg sink
	 * is used instead (when SGXL_OPTION_LOG_ENABLE is enabled). Logging must be compiled in
	 * (SGXL_OPTION_LOG_ENABLE or SGXL_OPTION_FILE_LOG_ENABLE; Debug enables the UART/ring
	 * path by default, Release compiles all logging out by default). */
	void *log_buffer;          /* application-owned ring buffer storage, or NULL */
	size_t log_buffer_size;    /* ring capacity in bytes; 0 selects the UART/libdbg sink */
	/* Optional diagnostic file log path. Used only when the library is built with
	 * SGXL_OPTION_FILE_LOG_ENABLE defined; if non-NULL/non-empty and the file can be opened,
	 * log lines are written there (in addition to the ring buffer or UART sink when
	 * SGXL_OPTION_LOG_ENABLE is also enabled; alone it is the only sink). Opening this path
	 * is a diagnostic filesystem write and is logged with the path at WARN level before use. */
	const char *log_path;
	/* Global heap spillover trigger thresholds in bytes, one per GPU memblock type used by the
	 * sgxl heaps: USER_NC main memory, CDRAM and PHYCONT. 0 (the default) = no threshold for
	 * that type. Negative values are treated as 0. The totals are tracked GLOBALLY across
	 * every sgxl heap currently using that memblock type. When any heap extension would push
	 * the total for its current memblock type past that type's threshold, the heap switches to
	 * the next memblock type in its spillover chain. Every subsequent type in the chain is
	 * checked against its own threshold as well. When no candidate type remains under budget,
	 * the allocation fails rather than exceeding a threshold. The per-heap *_heap_spillover
	 * toggles still select whether a spillover chain exists for that heap. */
	int32_t user_nc_spillover_threshold;
	int32_t cdram_spillover_threshold;
	int32_t phycont_spillover_threshold;
	/* Shader compiler defaults (the same knobs as vglSetupRuntimeShaderCompiler).
	 *   shader_opt_level: 1..5 => shark level 0..4
	 *     (1=SLOW, 2=SAFE, 3=DEFAULT, 4=FAST [default], 5=UNSAFE).
	 *   shader_fastmath / shader_fastprecision / shader_fastint: default 1 / 0 / 1 (real-VitaGL
	 *     defaults: fastmath on, fastprecision off, fastint on); >0 = on, <=0 = off.
	 * Invalid shader_opt_level values are rejected with a warning and leave the initialized
	 * default in effect. */
	int32_t shader_opt_level;
	int32_t shader_fastmath;
	int32_t shader_fastprecision;
	int32_t shader_fastint;
	/* Fine-grain GPU/resource tuning. Values are init-time only; out-of-range or unaligned
	 * values are clamped/aligned with a warning, never trusted blindly. Byte sizes are in
	 * bytes; alignment/range details are in docs/project/OPTIONS.md. PVR apphint analogues are
	 * named where one exists. Defaults (set by sgxlInitOptions) are the sanitized defaults:
	 * 16 MiB parameter buffer, 1 MiB driver block, 64 KiB VDM stream, 2 MiB frame staging,
	 * 256 KiB upload staging, 64 KiB PDS staging, split threshold 1000, max draws/core 0. */
	int32_t parameter_buffer_size;      /* PVR ui32ParamBufferSize; default 16 MiB; 1..16 MiB (256 KiB aligned) */
	int32_t driver_memory_size;         /* PVR ui32DriverMemorySize; default 1 MiB; 1..8 MiB (4 KiB aligned) */
	int32_t vdm_stream_size;            /* VDM kick stream (4 ring slots); default 64 KiB; 32 KiB..1 MiB (16 KiB aligned) */
	int32_t frame_staging_size;         /* per-frame client vertex/index staging; default 2 MiB; 256 KiB..32 MiB */
	int32_t upload_staging_size;        /* texture upload/PTLA staging; default 256 KiB; 64 KiB..8 MiB */
	int32_t pds_staging_size;           /* per-draw PDS/state staging; default 64 KiB; 16 KiB..1 MiB */
	int32_t primitive_split_threshold;  /* PVR ui32PrimitiveSplitThreshold; default 1000; 1..65535 */
	int32_t max_draw_calls_per_core;    /* PVR ui32MaxDrawCallsPerCore; default 0; 0..65535 */
} SgxlOptions;

/*
 * Extended options for sgxlConfigure(): diagnostic, dump, tuning and advanced behavior controls.
 * Pass a struct initialised with sgxlInitOptionsExt(); pass NULL to let sgxlConfigure create
 * and default-initialise it internally. All defaults preserve the production behavior. When a
 * diagnostic dump/log option is enabled the library logs a WARN line with the target path before
 * writing to the filesystem.
 */
typedef struct SgxlOptionsExt
{
	uint32_t struct_size;      /* sizeof(SgxlOptionsExt); set by sgxlInitOptionsExt(); validated */
	/* ---- Diagnostic logging and dumps (all default 0/off) ---- */
	int32_t log_level;         /* 0 trace, 1 debug, 2 info (default), 3 warn, 4 error, 5 silent;
	                            * values outside 0..5 are clamped with a warning */
	int32_t log_vgl_init;      /* default 0; VGL init logs the mapped initial size and budgets at WARN */
	int32_t kick_debug;        /* default 0; KICK/ATTRS diagnostic logs */
	int32_t display_queue_debug; /* default 0; async display-queue wait/drain WARN logs */
	int32_t cache_debug;       /* default 0; frame-bundle/overlap cache diagnostics (writes files below) */
	int32_t dump_kicks;        /* default 0; write ux0:data/sgxl_kickdump.txt (first 16 packets) */
	int32_t dump_bundle;       /* default 0; write ux0:data/sgxl_bundle.txt (frame-bundle words) */
	int32_t dump_gxp;          /* default 0; write ux0:data/sgxl_gxp_<n>_{v,f}.bin (first 16 programs) */
	int32_t dump_cube;         /* default 0; write ux0:data/cubedump.raw after the last cube face */
	int32_t dump_textures;     /* default 0; write ux0:data/texdump_%08X.raw per uploaded level 0 */
	int32_t cpu_mipgen;        /* default 0; force CPU box-filter mipmap generation */
	int32_t cpu_texupload;     /* default 0; force the CPU converter for format-converting uploads */
	/* ---- Advanced / compatibility controls ---- */
	int32_t override_msaa_mode; /* default -1 = keep the requested MSAA mode; 0..2 overrides it
	                             * (VGL: overrides the vglInit* MSAA argument; direct: overrides
	                             * SgxlOptions.msaa_mode) */
	int32_t skip_present;      /* default 0; skip the SceDisplay flip in present() (benchmark/headless) */
	int32_t force_copy_path;   /* default 0 = automatic; 1 = CPU, 2 = DMA, 3 = PTLA copy path */
	int32_t texture_heap_nc;   /* default 0 (CDRAM); non-zero starts the texture heap in USER_NC */
	int32_t heap_spill_skip;   /* default 0; 1/2 skips that many primary GPU-heap candidates to
	                            * exercise spillover (debug/validation hook) */
	int32_t extra_kick_flags;  /* default 0; hex flags OR'ed into every kick flags word (diagnostic) */
	/* ---- Display / present policy ---- */
	int32_t pipelined_present;           /* default 1; pipelined/async display present (requires 3 buffers) */
	int32_t display_queue_off;           /* default 0; do not start the display-queue thread */
	int32_t display_queue_max_pending;   /* default 2; 1..4 queued display entries */
	int32_t display_queue_restart_on_drain; /* default 0; recreate the queue after a drain */
	int32_t heavy_deferred_flip;         /* default 1; multi-kick/FBO frames use the deferred main-thread flip */
	int32_t async_midframe_flush;        /* default 1; allow async flush of a mid-frame blit/render */
	int32_t finish_deferred;             /* default 0; finish() submits the deferred second scene */
	int32_t flush_deferred;              /* default 1; flushFrame() submits the deferred second scene */
	int32_t flush_on_fbchange;           /* default 1; flush pending draws when the bound FBO changes */
	/* ---- Kick / cache / optimization controls ---- */
	int32_t multistate_kicks;            /* default 1; multi-state single-kick stream */
	int32_t hybrid_kicks;                /* default 0; separate clear-kick + app-kick model */
	int32_t clear_merge;                 /* default 1; append trailing clear groups to the app kick */
	int32_t background_object;           /* default 1; emit the hardware background object */
	int32_t zls_mode;                    /* default 4 = automatic lazy ZLS; 0 legacy force-store,
	                                      * 1 no force-store, 2 no force-load, 3 lazy/both */
	int32_t legacy_depth_rule;           /* default 0; legacy frame-level depth-attach rule */
	int32_t frame_bundle_cache;          /* default 1; frame-bundle cache */
	int32_t overlap_submit;              /* default 1; overlap GPU submit with CPU recording */
	int32_t state_epoch_fast_path;       /* default 1; per-draw state-epoch fast path */
	int32_t pds_dedupe;                  /* default 1; dedupe identical vertex-PDS images */
	int32_t strip_merge;                 /* default 1; merge compatible triangle strips */
	int32_t threaded_staging;            /* default 1; parallel large client-array staging copies */
	int32_t persistent_index;            /* default 1; persistent sequential index list */
	int32_t persistent_index_first;      /* default 1; persistent list for first>0 draws */
	int32_t client_stage_cache;          /* default 0; cache staged client arrays across draws */
	int32_t client_span_compact;         /* default 1; compact separate client attribute spans */
	int32_t slc_flush;                   /* default 0; set POST_RENDER_SLC_FLUSH on kicks */
} SgxlOptionsExt;

/* Initialise a SgxlOptions struct with the documented defaults (including struct_size).
 * Safe to call with NULL (no-op). Callers must call this before modifying fields and passing
 * the struct to sgxlConfigure(); zero-initialised structs are not accepted as defaults. */
SGXL_API void sgxlInitOptions(SgxlOptions *options);

/* Initialise a SgxlOptionsExt struct with the documented defaults (including struct_size).
 * Safe to call with NULL (no-op). */
SGXL_API void sgxlInitOptionsExt(SgxlOptionsExt *options);

/*
 * Initialise/configure the library and create the default display/context.
 * Call once before any GL or EGL entry point (an EGL application may call it before
 * eglGetDisplay/eglInitialize; eglInitialize then reuses this configuration).
 * options: required; must have been initialised with sgxlInitOptions() (struct_size must
 *          match). NULL or an uninitialised struct fails with GL_FALSE.
 * ext:     optional; NULL means "default-initialise SgxlOptionsExt internally". A non-NULL
 *          pointer must have been initialised with sgxlInitOptionsExt().
 * Returns GL_TRUE on success, GL_FALSE on failure (sgxlGetLastError() reports
 * SGXL_ERROR_INVALID_ARGUMENT for rejected options).
 */
SGXL_API GLboolean sgxlConfigure(const SgxlOptions *options, const SgxlOptionsExt *ext);

#ifdef __cplusplus
}
#endif

#endif /* SGXL_CORE_H */
