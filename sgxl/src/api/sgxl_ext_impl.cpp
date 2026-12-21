#include <stdio.h>
#include <stdlib.h>
#include "utils/options.h"
#include "sgxl/sgxl_ext.h"

#include <string.h>

#include "backend/backend_api.h"
#include "core/context.h"
#include "core/library.h"
#include "shaders/vita_gl_pipeline.h"
#include "shaders/translator/glsl_stage.h"
#include "sgxl/gl1.h"
#include "sgxl/gl2.h"
#include "utils/dbg.h"
#include "utils/mem.h"

// sgxl-only extension entry points (alternative of VitaGL vgl* surface) that are
// implementable without a live backend: lifecycle variants, presentation requests,
// the front-end memory allocator view, texture descriptor access and dispatch helpers.
//
// Configuration setters that VitaGL uses to size SceGxm rings/patcher memory
// (vglSetParamBufferSize, vglSetVDMBufferSize, vglSetupShaderPatcher, ...) are
// accepted and ignored here: the sgxl backend owns its sizing, and these entry points
// exist for drop-in application compatibility. See GL_API_STATUS.md.

namespace sgxl {
namespace api {

Context *extContext()
{
	Library &library = Library::get();
	if (!library.isInitialized())
	{
		library.setLastError(SGXL_ERROR_NOT_INITIALIZED);
		return 0;
	}
	return &library.getContext();
}

} // namespace api
} // namespace sgxl

// Debug/validation hook: declared in sgxl_ext.h with C linkage; must be defined at global
// scope (a definition inside sgxl::api would get C++ linkage and never be exported).
void sgxlSetForceBackendClear(int enable)
{
	sgxl::Context *context = sgxl::api::extContext();
	if (context != 0)
	{
		context->setForceBackendClear(enable != 0 ? 1u : 0u);
	}
}

int sgxlGetForceBackendClear(void)
{
	sgxl::Context *context = sgxl::api::extContext();
	return context != 0 ? (int)context->getForceBackendClear() : 0;
}

using sgxl::api::extContext;

// ---------------------------------------------------------------------------
// Texture descriptor access (VitaGL vglGetGxmTexture equivalent)
// ---------------------------------------------------------------------------

SgxlTextureDesc *sgxlGetTextureDesc(GLenum target)
{
	static SgxlTextureDesc s_descriptor;
	sgxl::Context *context = extContext();
	if (context == 0)
	{
		return 0;
	}
	context->getTextureDesc(target, &s_descriptor);
	return &s_descriptor;
}

// ---------------------------------------------------------------------------
// Logging level
// ---------------------------------------------------------------------------

void sgxlSetLogLevel(int level)
{
	using namespace sgxl;
	dbg::Level mapped = dbg::kInfo;
	if (level <= 0) { mapped = dbg::kTrace; }
	else if (level == 1) { mapped = dbg::kDebug; }
	else if (level == 2) { mapped = dbg::kInfo; }
	else if (level == 3) { mapped = dbg::kWarning; }
	else if (level == 4) { mapped = dbg::kError; }
	else { mapped = dbg::kError; /* silent is not representable; error is closest */ }
	dbg::setMinimumLevel(mapped);
}

int sgxlGetLogLevel(void)
{
	return (int)sgxl::dbg::getMinimumLevel();
}

int sgxlSetLogLevelFile(const char *fileSubstring, int level)
{
#if defined(SGXL_DEBUG)
	using namespace sgxl;
	if (fileSubstring == 0 || fileSubstring[0] == 0 || level < 0 || level > 4)
	{
		return 0;
	}
	return dbg::addFileLevelRule(fileSubstring, (dbg::Level)level) ? 1 : 0;
#else
	SGXL_UNUSED(fileSubstring);
	SGXL_UNUSED(level);
	return 1;
#endif
}

void sgxlClearLogLevelFiles(void)
{
#if defined(SGXL_DEBUG)
	sgxl::dbg::clearFileLevelRules();
#endif
}

void sgxlDebugFillDisplayBuffers(uint32_t argb)
{
	sgxl::Library::get().debugFillDisplayBuffers(argb);
}

int sgxlDebugWriteDisplayBuffer(uint32_t bufferIndex, const char *path)
{
	if (path == 0)
	{
		return -1;
	}
	sgxl::Library &library = sgxl::Library::get();
	if (!library.isInitialized())
	{
		return -2;
	}
	if (library.getBackend() != 0)
	{
		library.getBackend()->finish();
	}
	sgxl::Display &display = library.getDisplay();
	void *cpu = display.getBufferCpuAddress(bufferIndex);
	if (cpu == 0 || display.getPitch() == 0 || display.getWidth() == 0 ||
		display.getHeight() == 0)
	{
		return -3;
	}
	sgxl::dbg::warnFileWrite(path, "display-buffer dump API");
	FILE *file = fopen(path, "wb");
	if (file == 0)
	{
		return -4;
	}
	const uint32_t rowBytes = display.getWidth() * 4u;
	const uint8_t *src = (const uint8_t *)cpu;
	for (uint32_t y = 0; y < display.getHeight(); y++)
	{
		if (fwrite(src + (size_t)y * (size_t)display.getPitch() * 4u, 1u, rowBytes,
			file) != rowBytes)
		{
			fclose(file);
			return -5;
		}
	}
	fclose(file);
	return 0;
}

int sgxlDebugSampleBoundFramebuffer(uint32_t x, uint32_t y, uint32_t *outArgb)
{
	sgxl::Library &library = sgxl::Library::get();
	if (!library.isInitialized() || library.getBackend() == 0)
	{
		return -2;
	}
	return library.getBackend()->debugSampleBoundFramebuffer(x, y, outArgb);
}

void sgxlDebugFlushFrame(void)
{
	sgxl::Library &library = sgxl::Library::get();
	if (library.isInitialized() && library.getBackend() != 0)
	{
		// Publish any pending coalesced GL1 immediate-mode batch first: this helper submits
		// the backend frame directly, and the batch belongs to the kick being built here.
		library.getContext().flushPendingImmediate();
		library.getBackend()->flushFrame();
	}
}

void sgxlDebugWaitIdle(void)
{
	sgxl::Library &library = sgxl::Library::get();
	if (library.isInitialized() && library.getBackend() != 0)
	{
		library.getBackend()->finish();
	}
}

int sgxlDebugWriteBoundFramebuffer(const char *path)
{
	if (path == 0)
	{
		return -1;
	}
	sgxl::Library &library = sgxl::Library::get();
	if (!library.isInitialized() || library.getBackend() == 0)
	{
		return -2;
	}
	library.getBackend()->finish();
	return library.getBackend()->debugWriteBoundFramebuffer(path);
}

int sgxlDebugSampleDisplayBuffer(uint32_t bufferIndex, uint32_t x, uint32_t y,
	uint32_t *outArgb)
{
	return sgxl::Library::get().debugSampleDisplayBuffer(bufferIndex, x, y, outArgb);
}

int sgxlDebugPtlaCopyFill(uint32_t fillWord, uint32_t *outSourceCentre,
	uint32_t *outDestinationCentre)
{
	sgxl::Library &library = sgxl::Library::get();
	if (!library.isInitialized() || library.getBackend() == 0)
	{
		return -1;
	}
	return library.getBackend()->debugPtlaCopyFill(fillWord, outSourceCentre,
		outDestinationCentre) == 0 ? 0 : -2;
}

int sgxlDebugPtlaFill(uint32_t fillWord)
{
	sgxl::Library &library = sgxl::Library::get();
	if (!library.isInitialized() || library.getBackend() == 0)
	{
		return -1;
	}
	return library.getBackend()->debugPtlaFill(fillWord) == 0 ? 0 : -2;
}

int sgxlDebugGetImmediateState(uint32_t *active, uint32_t *count, uint32_t *mode)
{
	sgxl::Context *context = sgxl::api::extContext();
	if (context == 0)
	{
		return -1;
	}
	context->debugGetImmediateState(active, count, mode);
	return 0;
}

int sgxlDebugRunMemoryBenchmark(const char *path)
{
	sgxl::Context *context = sgxl::api::extContext();
	if (context == 0 || path == 0)
	{
		return 0;
	}
	return context->debugRunMemoryBenchmark(path) ? 1 : 0;
}

int sgxlDebugGetFrameStats(SgxlFrameStats *stats)
{
	if (stats == 0 || stats->struct_size != (uint32_t)sizeof(SgxlFrameStats))
	{
		return -1;
	}
	sgxl::Library &library = sgxl::Library::get();
	if (!library.isInitialized() || library.getBackend() == 0)
	{
		return -2;
	}
	sgxl::FrameStatsPOD pod;
	pod.m_frameCount = 0u;
	pod.m_drawCalls = 0u;
	pod.m_kicks = 0u;
	pod.m_presents = 0u;
	pod.m_cpuSubmitUs = 0u;
	pod.m_gpuWaitUs = 0u;
	pod.m_bundleUs = 0u;
	pod.m_beginFrameUs = 0u;
	pod.m_endFrameUs = 0u;
	pod.m_presentUs = 0u;
	pod.m_submitWaitUs = 0u;
	pod.m_queueWaitUs = 0u;
	pod.m_displayBusyUs = 0u;
	library.getBackend()->getFrameStats(&pod);
	stats->frame_count = pod.m_frameCount;
	stats->draw_calls = pod.m_drawCalls;
	stats->kicks = pod.m_kicks;
	stats->presents = pod.m_presents;
	stats->cpu_submit_us = pod.m_cpuSubmitUs;
	stats->gpu_wait_us = pod.m_gpuWaitUs;
	stats->bundle_us = pod.m_bundleUs;
	stats->begin_frame_us = pod.m_beginFrameUs;
	stats->end_frame_us = pod.m_endFrameUs;
	stats->present_us = pod.m_presentUs;
	stats->submit_wait_us = pod.m_submitWaitUs;
	stats->queue_wait_us = pod.m_queueWaitUs;
	stats->display_busy_us = pod.m_displayBusyUs;
	return 0;
}

int sgxlDebugGetProgramGxp(GLuint program, int stage, void *buffer, uint32_t buffer_size,
	uint32_t *out_size)
{
	if (out_size == 0)
	{
		return -1;
	}
	*out_size = 0u;
	sgxl::Context *context = sgxl::api::extContext();
	if (context == 0 || stage < 0 || stage > 1)
	{
		return -1;
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	const void *data = 0;
	uint32_t size = 0u;
	if (!context->getProgramGxpBinary(program, (uint32_t)stage, &data, &size))
	{
		return -1;
	}
	*out_size = size;
	if (buffer == 0 || buffer_size < size)
	{
		return 1;
	}
	memcpy(buffer, data, (size_t)size);
	return 0;
#else
	SGXL_UNUSED(program);
	SGXL_UNUSED(buffer);
	SGXL_UNUSED(buffer_size);
	return -1;
#endif
}

void sgxlDebugDumpTexture(GLuint texture, const char *path)
{
	sgxl::Context *context = sgxl::api::extContext();
	if (context != 0)
	{
		context->debugDumpTexture(texture, path);
	}
}

// Optional sgxl lifecycle/version/error entry points.
int sgxlMapMemoryToGpu(void *cpuAddress, uint32_t size, uint32_t *outGpuAddress)
{
	sgxl::Library &library = sgxl::Library::get();
	if (!library.isInitialized())
	{
		library.setLastError(SGXL_ERROR_NOT_INITIALIZED);
		return 0;
	}
	return library.getDriver().mapHostMemoryToGpu(cpuAddress, size, outGpuAddress) ? 1 : 0;
}

void sgxlUnmapMemoryFromGpu(void *cpuAddress)
{
	sgxl::Library &library = sgxl::Library::get();
	if (!library.isInitialized())
	{
		return;
	}
	library.getDriver().unmapHostMemoryFromGpu(cpuAddress);
}

void sgxlTerminate(void)
{
	sgxl::Library::get().terminate();
}

uint32_t sgxlGetVersion(void)
{
	return sgxl::Library::get().getVersion();
}

int32_t sgxlGetLastError(void)
{
	return sgxl::Library::get().getLastError();
}
