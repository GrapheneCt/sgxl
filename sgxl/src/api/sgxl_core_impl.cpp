// CORE sgxl entry points: option default initialisers (implemented in utils/runtime_options.cpp)
// and the configuration function.
//
// This file is part of the core layer (GLES/EGL path). It must not depend on the optional
// VitaGL compatibility layer or on the sgxl extension layer; it only validates and maps
// SgxlOptions/SgxlOptionsExt onto the internal Library configuration and the process-wide
// runtime options. See docs/project/API_LAYERS.md / DIRECTIVES.md item 12.

#include <sgxl/sgxl_core.h>

#include "core/context.h"
#include "core/library.h"
#include "shaders/shader_types.h"
#include "shaders/translator/glsl_stage.h"
#include "shaders/vita_gl_pipeline.h"
#include "utils/dbg.h"
#include "utils/mem.h"
#include "utils/runtime_options.h"
#include "utils/tuning_options.h"

namespace
{

int32_t clampLogLevel(int32_t value)
{
	if (value < 0)
	{
		return 0;
	}
	if (value > 5)
	{
		return 5;
	}
	return value;
}

uint32_t onOff(int32_t value)
{
	return value > 0 ? 1u : 0u;
}

uint32_t positiveOrZero(int32_t value)
{
	return value > 0 ? (uint32_t)value : 0u;
}

GLboolean rejectOptions(const char *reason)
{
	sgxl::dbg::initialize();
	SGXL_LOG_ERROR("sgxl: sgxlConfigure rejected: %s", reason);
	sgxl::Library::get().setLastError(SGXL_ERROR_INVALID_ARGUMENT);
	return GL_FALSE;
}

bool validateOptions(const SgxlOptions *options)
{
	if (options == 0)
	{
		return false;
	}
	if (options->struct_size != (uint32_t)sizeof(SgxlOptions))
	{
		return false;
	}
	if (options->width <= 0 || options->height <= 0)
	{
		return false;
	}
	if (options->display_buffer_count < 2 || options->display_buffer_count > 3)
	{
		return false;
	}
	if (options->msaa_mode < 0 || options->msaa_mode > 2)
	{
		return false;
	}
	if (options->immediate_buffer_initial_size <= 0 || options->heap_size <= 0 ||
		options->texture_heap_size <= 0)
	{
		return false;
	}
	// arena_heap_size / depth_heap_size: negative = automatic derived size (the
	// sgxlInitOptions default); 0 is not a valid value, positive pins the initial size.
	if (options->arena_heap_size == 0 || options->depth_heap_size == 0)
	{
		return false;
	}
	return true;
}

} // namespace

extern "C"
{

GLboolean sgxlConfigure(const SgxlOptions *options, const SgxlOptionsExt *optionsExt)
{
	if (!validateOptions(options))
	{
		if (options == 0)
		{
			return rejectOptions("SgxlOptions pointer is NULL (initialise it with sgxlInitOptions)");
		}
		if (options->struct_size != (uint32_t)sizeof(SgxlOptions))
		{
			return rejectOptions("SgxlOptions.struct_size does not match sizeof(SgxlOptions) "
				"(initialise the struct with sgxlInitOptions)");
		}
		if (options->width <= 0 || options->height <= 0)
		{
			return rejectOptions("SgxlOptions width/height must be > 0");
		}
		if (options->display_buffer_count < 2 || options->display_buffer_count > 3)
		{
			return rejectOptions("SgxlOptions.display_buffer_count must be 2 or 3");
		}
		if (options->msaa_mode < 0 || options->msaa_mode > 2)
		{
			return rejectOptions("SgxlOptions.msaa_mode must be 0..2 (none/2x/4x)");
		}
		if (options->immediate_buffer_initial_size <= 0 || options->heap_size <= 0 ||
			options->texture_heap_size <= 0)
		{
			return rejectOptions("SgxlOptions immediate_buffer_initial_size/heap_size/"
				"texture_heap_size must be > 0");
		}
		return rejectOptions("SgxlOptions arena_heap_size/depth_heap_size must be -1 "
			"(automatic) or a positive byte count");
	}

	SgxlOptionsExt defaultExt;
	if (optionsExt == 0)
	{
		// The extended struct is optional: NULL means the documented default values.
		sgxlInitOptionsExt(&defaultExt);
		optionsExt = &defaultExt;
	}
	else if (optionsExt->struct_size != (uint32_t)sizeof(SgxlOptionsExt))
	{
		return rejectOptions("SgxlOptionsExt.struct_size does not match sizeof(SgxlOptionsExt) "
			"(initialise the struct with sgxlInitOptionsExt, or pass NULL)");
	}

	sgxl::Library &library = sgxl::Library::get();
	if (library.isInitialized())
	{
		// Already configured (or initialized through the optional vgl* layer / EGL): keep the
		// live configuration and report success; sgxlConfigure is an init-time call.
		return GL_TRUE;
	}

	const int32_t logLevel = clampLogLevel(optionsExt->log_level);
	if (optionsExt->force_copy_path < 0 || optionsExt->force_copy_path > 3)
	{
		SGXL_LOG_WARN("sgxl: SgxlOptionsExt.force_copy_path=%d invalid; using automatic",
			(int)optionsExt->force_copy_path);
	}
	int32_t requestedMsaa = options->msaa_mode;
	if (optionsExt->override_msaa_mode >= 0 && optionsExt->override_msaa_mode <= 2)
	{
		requestedMsaa = optionsExt->override_msaa_mode;
	}
	else if (optionsExt->override_msaa_mode != -1)
	{
		SGXL_LOG_WARN("sgxl: SgxlOptionsExt.override_msaa_mode=%d invalid; using SgxlOptions.msaa_mode",
			(int)optionsExt->override_msaa_mode);
	}

	// Publish the options before initializing anything that may read them (backend, shaders).
	sgxl::runtime::setOptions(*options, *optionsExt);

	// Log sink selection: both ring fields must be set for the ring sink; otherwise the
	// UART/libdbg sink stays selected. A non-empty log path opens a diagnostic file sink.
	{
		const uint32_t ringBytes = (options->log_buffer != 0 && options->log_buffer_size != 0u)
			? (options->log_buffer_size > 0xFFFFFFFFu
				? 0xFFFFFFFFu : (uint32_t)options->log_buffer_size) : 0u;
		sgxl::dbg::configureLogBuffer(options->log_buffer, ringBytes);
		sgxl::dbg::configureLogPath(options->log_path);
	}
	sgxl::dbg::initialize();
	sgxl::dbg::setMinimumLevel((sgxl::dbg::Level)logLevel);

	sgxl::mem::setRequestedInitialHeapSize((uint32_t)options->heap_size);
	sgxl::mem::setRequestedInternalHeapAutoExtend(onOff(options->heap_auto_extend) != 0u);
	if (options->shader_cache_path != 0 && options->shader_cache_path[0] != 0)
	{
		sgxl::setDefaultShaderCachePath(options->shader_cache_path);
	}
	sgxl::setGlslLowPrecision(options->use_low_precision != 0 ? 1u : 0u);

	// Shader compiler defaults (same knobs as vglSetupRuntimeShaderCompiler). The struct is
	// always initialised, so every field is applied explicitly; an invalid opt level warns and
	// keeps the documented FAST default.
	{
		uint32_t optLevel = 3u; // FAST
		const int32_t requestedOpt = options->shader_opt_level;
		if (requestedOpt >= 1 && requestedOpt <= 5)
		{
			optLevel = (uint32_t)(requestedOpt - 1);
		}
		else
		{
			SGXL_LOG_WARN("sgxl: SgxlOptions.shader_opt_level=%d is out of range 1..5; "
				"using the FAST default", (int)requestedOpt);
		}
		const int32_t fastMath = options->shader_fastmath > 0 ? 1 : 0;
		const int32_t fastPrecision = options->shader_fastprecision > 0 ? 1 : 0;
		const int32_t fastInt = options->shader_fastint > 0 ? 1 : 0;
		sgxl::setDefaultShaderCompileOptionsFromApi(optLevel, fastMath, fastPrecision, fastInt);
		SGXL_LOG_INFO("sgxl: shader compile defaults from SgxlOptions: opt=%u "
			"fastmath=%d fastprecision=%d fastint=%d", optLevel, (int)fastMath,
			(int)fastPrecision, (int)fastInt);
	}

	sgxl::LibraryConfig config;
	config.m_width = (uint32_t)options->width;
	config.m_height = (uint32_t)options->height;
	config.m_bufferCount = (uint32_t)options->display_buffer_count;
	config.m_msaaMode = (uint32_t)requestedMsaa;
	if (config.m_msaaMode != 0u)
	{
		SGXL_LOG_INFO("sgxl: MSAA display mode %u (%s)", config.m_msaaMode,
			config.m_msaaMode == 1u ? "2x" : "4x");
	}
	config.m_immediateBufferSize = (uint32_t)options->immediate_buffer_initial_size;
	// -1 (any negative) selects the derived automatic size in the backend (internal 0).
	config.m_arenaHeapBytes = positiveOrZero(options->arena_heap_size);
	config.m_arenaHeapAutoExtend = onOff(options->arena_heap_auto_extend);
	config.m_arenaHeapSpillover = onOff(options->arena_heap_spillover);
	config.m_depthHeapBytes = positiveOrZero(options->depth_heap_size);
	config.m_depthHeapAutoExtend = onOff(options->depth_heap_auto_extend);
	config.m_depthHeapSpillover = onOff(options->depth_heap_spillover);
	config.m_textureHeapBytes = (uint32_t)options->texture_heap_size;
	config.m_textureHeapAutoExtend = onOff(options->texture_heap_auto_extend);
	config.m_textureHeapSpillover = onOff(options->texture_heap_spillover);
	config.m_userNcSpilloverThreshold = positiveOrZero(options->user_nc_spillover_threshold);
	config.m_cdramSpilloverThreshold = positiveOrZero(options->cdram_spillover_threshold);
	config.m_phycontSpilloverThreshold = positiveOrZero(options->phycont_spillover_threshold);

	// Fine-grain GPU/resource tuning. The struct is always initialised, so every field is
	// applied explicitly; out-of-range/unaligned values are sanitized (clamped/aligned) and
	// reported. Byte values are forwarded to Driver (PB/driver/VDM/split/max draws) and
	// RenderBackend (staging sizes).
	{
		bool adjusted = false;
		config.m_parameterBufferSize = sgxl::tuning::sanitizeSize(
			options->parameter_buffer_size, sgxl::tuning::kParameterBufferSize, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl: SgxlOptions.parameter_buffer_size=%d invalid/unaligned; using %u",
				(int)options->parameter_buffer_size, config.m_parameterBufferSize);
		}
		config.m_driverMemorySize = sgxl::tuning::sanitizeSize(
			options->driver_memory_size, sgxl::tuning::kDriverMemorySize, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl: SgxlOptions.driver_memory_size=%d invalid/unaligned; using %u",
				(int)options->driver_memory_size, config.m_driverMemorySize);
		}
		config.m_vdmStreamSize = sgxl::tuning::sanitizeSize(
			options->vdm_stream_size, sgxl::tuning::kVdmStreamSize, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl: SgxlOptions.vdm_stream_size=%d invalid/unaligned; using %u",
				(int)options->vdm_stream_size, config.m_vdmStreamSize);
		}
		config.m_frameStagingBytes = sgxl::tuning::sanitizeSize(
			options->frame_staging_size, sgxl::tuning::kFrameStagingSize, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl: SgxlOptions.frame_staging_size=%d invalid/unaligned; using %u",
				(int)options->frame_staging_size, config.m_frameStagingBytes);
		}
		config.m_uploadStagingBytes = sgxl::tuning::sanitizeSize(
			options->upload_staging_size, sgxl::tuning::kUploadStagingSize, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl: SgxlOptions.upload_staging_size=%d invalid/unaligned; using %u",
				(int)options->upload_staging_size, config.m_uploadStagingBytes);
		}
		config.m_pdsStagingBytes = sgxl::tuning::sanitizeSize(
			options->pds_staging_size, sgxl::tuning::kPdsStagingSize, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl: SgxlOptions.pds_staging_size=%d invalid/unaligned; using %u",
				(int)options->pds_staging_size, config.m_pdsStagingBytes);
		}
		config.m_primitiveSplitThreshold = sgxl::tuning::sanitizeRange(
			options->primitive_split_threshold, sgxl::tuning::kPrimitiveSplitThreshold, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl: SgxlOptions.primitive_split_threshold=%d invalid; using %u",
				(int)options->primitive_split_threshold, config.m_primitiveSplitThreshold);
		}
		config.m_maxDrawCallsPerCore = sgxl::tuning::sanitizeRange(
			options->max_draw_calls_per_core, sgxl::tuning::kMaxDrawCallsPerCore, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl: SgxlOptions.max_draw_calls_per_core=%d invalid; using %u",
				(int)options->max_draw_calls_per_core, config.m_maxDrawCallsPerCore);
		}
		SGXL_LOG_INFO("sgxl: fine-grain options: parameter_buffer_size=%u driver_memory_size=%u "
			"vdm_stream_size=%u frame_staging_size=%u upload_staging_size=%u pds_staging_size=%u "
			"primitive_split_threshold=%u max_draw_calls_per_core=%u",
			config.m_parameterBufferSize, config.m_driverMemorySize, config.m_vdmStreamSize,
			config.m_frameStagingBytes, config.m_uploadStagingBytes, config.m_pdsStagingBytes,
			config.m_primitiveSplitThreshold, config.m_maxDrawCallsPerCore);
	}

	if (!library.initialize(config))
	{
		return GL_FALSE;
	}
	library.setVsyncEnabled(options->vsync != 0);
	if (options->force_backend_clear != 0)
	{
		library.getContext().setForceBackendClear(1u);
	}
	return GL_TRUE;
}

} // extern "C"
