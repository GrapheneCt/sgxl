/*
 * sgxl - graphics library for PS Vita with a VitaGL-compatible public API.
 *
 * Public C API for the pluggable shader pipeline subsystem.
 *
 * The library ships a default, VitaGL-compatible shader pipeline (GLSL preprocessor +
 * GLSL->Cg translator + SceShaccCg[SceShaccCgExt] + GXP reflection). Applications may
 * select another registered pipeline, or register their own provider that produces
 * GXP-compatible compiler binaries (precompiled blobs, an alternative compiler that
 * targets the same container, a wrapper around the default pipeline, ...).
 *
 * The backend program/emit layer is pipeline agnostic and does not need to be touched
 * when the pipeline changes: only future shader compilations use the newly selected
 * pipeline, already registered programs stay valid.
 *
 * Threading: registration/selection calls are internally serialized. Selection is a
 * scalar per context; a context may switch pipelines at any time, the switch takes
 * effect for the next compilation.
 *
 * Design: docs/design/SHADER_PIPELINE.md; API details:
 * docs/design/SHADER_PIPELINE_API.md.
 */

#ifndef SGXL_SGXL_SHADER_PIPELINE_H
#define SGXL_SGXL_SHADER_PIPELINE_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Pipeline selection result codes (returned as SgxlBool; detailed reason is available
 * through sgxlGetLastError() with the SGXL_ERROR_SHADER_* codes from sgxl_ext.h). */
typedef enum SgxlShaderPipelineResult
{
	SGXL_SHADER_PIPELINE_OK = 0,
	SGXL_SHADER_PIPELINE_ERROR = 1,
	SGXL_SHADER_PIPELINE_INVALID_ARGUMENT = 2,
	SGXL_SHADER_PIPELINE_NOT_FOUND = 3,
	SGXL_SHADER_PIPELINE_UNSUPPORTED = 4,
	SGXL_SHADER_PIPELINE_BUSY = 5,
	SGXL_SHADER_PIPELINE_DUPLICATE_NAME = 6,
	SGXL_SHADER_PIPELINE_LIMIT_REACHED = 7
} SgxlShaderPipelineResult;

/* The SGXL_ERROR_SHADER_* codes (6-9) are defined in sgxl_ext.h. */

/* Pipeline identity. Ids are stable until unregistered. */
typedef uint32_t SgxlShaderPipelineId;

/* Built-in VitaGL-compatible pipeline (registered at vglInit). */
#define SGXL_SHADER_PIPELINE_DEFAULT 1u
#define SGXL_SHADER_PIPELINE_INVALID 0xFFFFFFFFu
#define SGXL_SHADER_PIPELINE_NAME_MAX 32

/* Pipeline capability bitmask (SgxlShaderPipelineInfo::sCapabilities). */
typedef enum SgxlShaderPipelineCapability
{
	SGXL_SHADER_PIPELINE_CAP_GLSL_SOURCE = 1u << 0,        /* accepts GLSL ES/desktop source */
	SGXL_SHADER_PIPELINE_CAP_CG_SOURCE = 1u << 1,          /* accepts pre-translated Cg source */
	SGXL_SHADER_PIPELINE_CAP_PRECOMPILED_BLOB = 1u << 2,   /* can materialize a stage from a binary */
	SGXL_SHADER_PIPELINE_CAP_DISK_CACHE = 1u << 3,         /* binary cache honours vglSetShaderCachePath */
	SGXL_SHADER_PIPELINE_CAP_ASYNC_COMPILE = 1u << 4,      /* reserved: async compile supported */
	SGXL_SHADER_PIPELINE_CAP_CUSTOM_EMIT_LAYER = 1u << 5,  /* provider supplies its own emit layer */
	SGXL_SHADER_PIPELINE_CAP_THREAD_SAFE = 1u << 6,        /* compile is safe from multiple threads */
	SGXL_SHADER_PIPELINE_CAP_STRIPPED_BINARY = 1u << 7     /* may return symbol-stripped GXP */
} SgxlShaderPipelineCapability;

/* Source language passed to a provider's compileStage callback. */
typedef enum SgxlShaderSourceLanguage
{
	SGXL_SHADER_LANGUAGE_GLSL_ES = 0,
	SGXL_SHADER_LANGUAGE_GLSL_DESKTOP = 1,
	SGXL_SHADER_LANGUAGE_CG = 2,
	SGXL_SHADER_LANGUAGE_PRECOMPILED = 3
} SgxlShaderSourceLanguage;

/* Compile option bits (SgxlShaderCompileRequest::sOptionsFlags). The first six map 1:1
 * to vglSetupRuntimeShaderCompiler() arguments; the default pipeline uses them for
 * SceShaccCg options. */
#define SGXL_SHADER_COMPILE_FAST_MATH        (1u << 0)
#define SGXL_SHADER_COMPILE_FAST_PRECISION   (1u << 1)
#define SGXL_SHADER_COMPILE_FAST_INT         (1u << 2)
#define SGXL_SHADER_COMPILE_WARN_AS_ERROR    (1u << 3)
#define SGXL_SHADER_COMPILE_PEDANTIC         (1u << 4)
#define SGXL_SHADER_COMPILE_STRIP_SYMBOLS    (1u << 5)
#define SGXL_SHADER_COMPILE_PAIR_TRANSLATE   (1u << 8)
#define SGXL_SHADER_COMPILE_LOW_PRECISION    (1u << 9)
#define SGXL_SHADER_COMPILE_ALLOW_DISK_CACHE (1u << 10)

/* Compiler binary format. User providers registered through the public API must return
 * SGXL_PROGRAM_BINARY_GXP in this version of the ABI. */
#define SGXL_PROGRAM_BINARY_GXP 1u

/* Immutable pipeline description returned by sgxlGetShaderPipelineInfo. */
typedef struct SgxlShaderPipelineInfo
{
	uint32_t sStructSize;              /* set to sizeof(SgxlShaderPipelineInfo) */
	SgxlShaderPipelineId sPipeline;
	uint32_t sVersion;                 /* provider version, part of cache identity */
	uint32_t sCapabilities;            /* SgxlShaderPipelineCapability bitmask */
	uint32_t sProviderFlags;           /* reserved, zero */
	const char *sName;                 /* valid until the pipeline is unregistered */
	uint32_t sReserved[4];
} SgxlShaderPipelineInfo;

/* Compile request handed to a provider. */
typedef struct SgxlShaderCompileRequest
{
	uint32_t sStructSize;              /* set to sizeof(SgxlShaderCompileRequest) */
	uint32_t sStage;                   /* 0 = vertex, 1 = fragment */
	uint32_t sSourceLanguage;          /* SgxlShaderSourceLanguage */
	uint32_t sOptionsFlags;            /* SGXL_SHADER_COMPILE_* */
	const char *sSource;               /* source text, may be null for precompiled */
	uint32_t sSourceLength;
	uint32_t sOptimizationLevel;       /* 0..4, SgxlShaderOptLevel */
	uint32_t sWarningLevel;            /* 0..4 */
	uint64_t sSourceHash;              /* hash of the raw sources (diagnostics/cache) */
	uint64_t sLinkHash;                /* hash of the linkage group (pair, attributes, mask) */
	const char *sDebugName;            /* optional, for diagnostics */
	uint32_t sReserved[3];
} SgxlShaderCompileRequest;

/* Compile result filled by a provider. The binary memory must stay valid until
 * releaseResult() is called (or forever, if no releaseResult callback is given, e.g.
 * for a pointer to a precompiled blob shipped with the application). */
typedef struct SgxlShaderCompileResult
{
	uint32_t sStructSize;              /* set to sizeof(SgxlShaderCompileResult) */
	uint32_t sStage;                   /* 0 = vertex, 1 = fragment */
	uint32_t sBinaryFormat;            /* SGXL_PROGRAM_BINARY_GXP */
	uint32_t sFlags;                   /* reserved, zero */
	const void *sBinaryData;           /* GXP bytes, 4-byte aligned */
	uint32_t sBinarySize;
	const char *sDiagnostics;          /* optional NUL-terminated log */
	uint32_t sDiagnosticsLength;
	uint32_t sReserved[4];
} SgxlShaderCompileResult;

/* Binary cache key handed to optional provider cache hooks. */
typedef struct SgxlShaderProgramCacheKey
{
	uint64_t sSourceHash;
	uint64_t sLinkHash;
	uint32_t sPipelineVersion;
	uint32_t sStage;
	uint32_t sOptionsHash;
	uint32_t sBinaryFormat;
	uint32_t sReserved[4];
} SgxlShaderProgramCacheKey;

/* Provider callback table. All callbacks are optional except compileStage.
 * The provider must not call back into sgxl from these callbacks. */
typedef struct SgxlShaderPipelineProvider
{
	uint32_t sStructSize;              /* set to sizeof(SgxlShaderPipelineProvider) */
	uint32_t sVersion;                 /* provider ABI version, set to 1 */

	/* Required: materialize a compiler binary for one stage. Return non-zero on
	 * success. For SGXL_SHADER_LANGUAGE_PRECOMPILED requests the provider resolves a
	 * precompiled blob from sSourceHash/sLinkHash. */
	SgxlBool (*compileStage)(void *userData, const SgxlShaderCompileRequest *request,
		SgxlShaderCompileResult *result);

	/* Optional: release memory referenced by a result returned from compileStage or
	 * cacheLoad. When null, sgxl treats the result as provider-lifetime static. */
	void (*releaseResult)(void *userData, SgxlShaderCompileResult *result);

	/* Optional binary cache hooks (the stock cache uses vglSetShaderCachePath). */
	SgxlBool (*cacheLoad)(void *userData, const SgxlShaderProgramCacheKey *key,
		SgxlShaderCompileResult *result);
	SgxlBool (*cacheStore)(void *userData, const SgxlShaderProgramCacheKey *key,
		const SgxlShaderCompileResult *result);

	/* Optional diagnostics sink. */
	void (*log)(void *userData, uint32_t level, const char *message);

	/* Reserved for a future async pipeline ABI and foreign-binary reflection.
	 * Must be zero. */
	void *sReserved[8];
} SgxlShaderPipelineProvider;

/* Pipeline registration descriptor. */
typedef struct SgxlShaderPipelineDesc
{
	uint32_t sStructSize;              /* set to sizeof(SgxlShaderPipelineDesc) */
	const char *sName;                 /* unique, lower-case, <= SGXL_SHADER_PIPELINE_NAME_MAX-1 */
	uint32_t sVersion;                 /* provider version; bump on output changes */
	uint32_t sCapabilities;            /* SgxlShaderPipelineCapability bitmask */
	const SgxlShaderPipelineProvider *sProvider; /* callback table (required) */
	void *sUserData;                   /* opaque, passed to every provider callback */
	uint32_t sReserved[4];
} SgxlShaderPipelineDesc;

/* ------------------------------------------------------------------------- */
/* Pipeline registration and selection                                       */
/* ------------------------------------------------------------------------- */

/* Registers a provider pipeline. Returns its id, or SGXL_SHADER_PIPELINE_INVALID on
 * failure (sgxlGetLastError gives the reason). The descriptor may be released after
 * the call; all pointed-to data (name, provider table) is copied/retained. */
SGXL_API SgxlShaderPipelineId sgxlRegisterShaderPipeline(const SgxlShaderPipelineDesc *desc);

/* Unregisters a pipeline. Compilations already in flight finish against the
 * pipeline they started on; existing programs remain valid. The default pipeline cannot be
 * unregistered. Returns non-zero on success. */
SGXL_API SgxlBool sgxlUnregisterShaderPipeline(SgxlShaderPipelineId pipeline);

/* Sets the default pipeline used by the implicit context and by contexts created
 * afterwards (unless a per-context override is set). Returns non-zero on success. */
SGXL_API SgxlBool sgxlSetShaderPipeline(SgxlShaderPipelineId pipeline);

/* Returns the current default pipeline id. */
SGXL_API SgxlShaderPipelineId sgxlGetShaderPipeline(void);

/* Per-context override. EGL_NO_CONTEXT (NULL) addresses the implicit VitaGL-style
 * context (created by vglInit without EGL); eglGetCurrentContext() addresses an
 * explicit EGL context. Setting SGXL_SHADER_PIPELINE_DEFAULT removes the override
 * and falls back to the default pipeline. Returns non-zero on success. */
SGXL_API SgxlBool sgxlSetContextShaderPipeline(EGLContext context,
	SgxlShaderPipelineId pipeline);
SGXL_API SgxlShaderPipelineId sgxlGetContextShaderPipeline(EGLContext context);

/* Introspection. */
SGXL_API SgxlBool sgxlGetShaderPipelineInfo(SgxlShaderPipelineId pipeline,
	SgxlShaderPipelineInfo *info);
SGXL_API SgxlShaderPipelineId sgxlFindShaderPipeline(const char *name);
SGXL_API uint32_t sgxlGetShaderPipelineCount(void);
SGXL_API SgxlShaderPipelineId sgxlGetShaderPipelineByIndex(uint32_t index);

#ifdef __cplusplus
}
#endif

#endif /* SGXL_SGXL_SHADER_PIPELINE_H */
