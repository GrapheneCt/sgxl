#include "core/library.h"
#include "core/dialog.h"
#include <stdio.h>
#if !defined(SGXL_HOST_BUILD)
#include <kernel.h>
#endif
#include "utils/mem.h"
#include "backend/render_backend.h"

#include "core/backend_install.h"
#include "utils/tuning_options.h"
#include "core/immediate.h"
#include "core/null_backend.h"
#include "shaders/shader_pipeline.h"
#include "sgxl/sgxl_ext.h"
#include "utils/dbg.h"
#include "utils/runtime_options.h"

namespace sgxl {

// The single library instance. Trivial static initialization only (no constructor or
// guard variable is emitted for a trivially default-constructible object).
static Library s_library;

// Lazily-created shader pipeline registry (the library owns the registry and hands the
// selected pipeline to the GL front end).
ShaderPipelineRegistry &getShaderPipelineRegistry()
{
	static ShaderPipelineRegistry s_registry;
	return s_registry;
}

namespace {

// Defaults mirroring VitaGL's vglInit(): 960x544, triple buffered (gxm.c
// gxm_display_buffer_count = 3, async display queue). Triple buffering is also what the
// opt-in pipelined present path needs (front + queued flip + frame being rendered).
const uint32_t kg_defaultWidth = 960;
const uint32_t kg_defaultHeight = 544;
const uint32_t kg_defaultBufferCount = 3;
const uint32_t kg_defaultImmediateBufferSize = 256u * 1024u;

IBackend *createDefaultBackend()
{
	// Function-local static: avoids a module-load constructor (NullBackend has a
	// vtable). Created once on the first vglInit, which is a runtime entry point.
	static NullBackend s_nullBackend;
	return &s_nullBackend;
}

} // namespace

Library &Library::get()
{
	return s_library;
}

bool Library::initialize(int32_t immediateBufferSize)
{
	LibraryConfig config;
	config.m_width = 0;
	config.m_height = 0;
	config.m_bufferCount = 0;
	config.m_msaaMode = 0;
	config.m_immediateBufferSize = immediateBufferSize > 0 ? (uint32_t)immediateBufferSize
		: kg_defaultImmediateBufferSize;
	config.m_arenaHeapBytes = 0u;
	config.m_arenaHeapAutoExtend = 0u;
	config.m_arenaHeapSpillover = 0u;
	config.m_depthHeapBytes = 0u;
	config.m_depthHeapAutoExtend = 1u; // shared depth heap auto-extends by default
	config.m_depthHeapSpillover = 0u;
	config.m_textureHeapBytes = 0u;
	config.m_textureHeapAutoExtend = 1u;
	config.m_textureHeapSpillover = 0u;
	config.m_userNcSpilloverThreshold = 0u;
	config.m_cdramSpilloverThreshold = 0u;
	config.m_phycontSpilloverThreshold = 0u;
	// Fine-grain tuning defaults for direct Library/EGL callers (sgxlConfigure supplies its
	// own explicitly initialised values): the documented defaults, never an implicit 0.
	config.m_parameterBufferSize = tuning::kParameterBufferSize.m_defaultValue;
	config.m_driverMemorySize = tuning::kDriverMemorySize.m_defaultValue;
	config.m_vdmStreamSize = tuning::kVdmStreamSize.m_defaultValue;
	config.m_frameStagingBytes = tuning::kFrameStagingSize.m_defaultValue;
	config.m_uploadStagingBytes = tuning::kUploadStagingSize.m_defaultValue;
	config.m_pdsStagingBytes = tuning::kPdsStagingSize.m_defaultValue;
	config.m_primitiveSplitThreshold = tuning::kPrimitiveSplitThreshold.m_defaultValue;
	config.m_maxDrawCallsPerCore = tuning::kMaxDrawCallsPerCore.m_defaultValue;

	return initialize(config);
}

bool Library::initialize(const LibraryConfig &config)
{
	// The EGL app path (eglInitialize -> Library::initialize) does not go through
	// sgxlConfigure(), so the libdbg sink must be initialised here as well. Without this a
	// Debug build runs at the default kInfo level and floods the UART (and slows the frame
	// loop) even when the configured log level asks for warn.
	sgxl::dbg::initialize();

	// All CPU-side library allocations (GL objects, shader data, caches, immediate mode
	// buffer, ...) come from the private libheap-backed internal heap. Its initial size and
	// auto-extend policy are user-configurable via SgxlOptions (heap_size / heap_auto_extend).
	// There is NO process-heap fallback: if the heap cannot be created, initialization fails.
	if (!mem::initializeInternalHeap(mem::getRequestedInitialHeapSize(),
			mem::getRequestedInternalHeapAutoExtend()))
	{
		SGXL_LOG_ERROR("sgxl: internal heap unavailable (%u bytes, auto-extend=%u); "
			"initialization failed (no process-heap fallback)",
			mem::getRequestedInitialHeapSize(),
			mem::getRequestedInternalHeapAutoExtend() ? 1u : 0u);
		return false;
	}

	if (m_initialized != 0)
	{
		return true;
	}

	SGXL_LOG_INFO("sgxl %u.%u.%u: initializing library (immediate buffer initial size %u)",
		(unsigned)SGXL_VERSION_MAJOR, (unsigned)SGXL_VERSION_MINOR,
		(unsigned)SGXL_VERSION_PATCH, config.m_immediateBufferSize);

	m_lastError = SGXL_ERROR_NONE;
	m_skipPresent = runtime::ext().skip_present != 0 ? 1u : 0u;
	m_flags = 0;
	m_vsyncEnabled = 1;
	m_displayWidth = config.m_width != 0 ? config.m_width : kg_defaultWidth;
	m_displayHeight = config.m_height != 0 ? config.m_height : kg_defaultHeight;
	m_displayBufferCount = config.m_bufferCount != 0 ? config.m_bufferCount
		: kg_defaultBufferCount;
	m_pendingWidth = 0;
	m_pendingHeight = 0;

	if (m_backend == 0)
	{
		m_backend = createDefaultBackend();
	}
	ShaderPipelineRegistry &registry = getShaderPipelineRegistry();
	if (!registry.ensureInitialized())
	{
		// The default shader pipeline object/state comes from the internal heap; failing to
		// create it is a hard error (no proxy/fallback pipeline).
		SGXL_LOG_ERROR("sgxl: shader pipeline registry unavailable (internal heap exhausted?); "
			"initialization failed");
		return false;
	}
	const ShaderPipelineId defaultPipelineId = registry.getDefaultPipeline();
	if (m_shaderPipeline == 0 && defaultPipelineId != kInvalidShaderPipelineId)
	{
		m_shaderPipeline = registry.acquirePipeline(defaultPipelineId);
	}

	DriverConfig driverConfig;
	driverConfig.m_parameterBufferSize = config.m_parameterBufferSize;
	driverConfig.m_driverMemorySize = config.m_driverMemorySize;
	driverConfig.m_initialWidth = m_displayWidth;
	driverConfig.m_initialHeight = m_displayHeight;
	driverConfig.m_msaaMode = config.m_msaaMode;
	driverConfig.m_flags = 0;
	driverConfig.m_vdmStreamSize = config.m_vdmStreamSize;
	driverConfig.m_primitiveSplitThreshold = config.m_primitiveSplitThreshold;
	driverConfig.m_maxDrawCallsPerCore = config.m_maxDrawCallsPerCore;

	SGXL_LOG_INFO("sgxl: calling Driver::initialize (PB=%u, driver block=%u, VDM=%u, "
		"split=%u, maxDrawsPerCore=%u, msaa=%u)",
		driverConfig.m_parameterBufferSize, driverConfig.m_driverMemorySize,
		driverConfig.m_vdmStreamSize, driverConfig.m_primitiveSplitThreshold,
		driverConfig.m_maxDrawCallsPerCore, driverConfig.m_msaaMode);
	const bool driverReady = m_driver.initialize(driverConfig);
	SGXL_LOG_INFO("sgxl: Driver::initialize -> %u (last error %d, memContext 0x%08X)",
		driverReady ? 1u : 0u, m_driver.getLastError(),
		m_driver.getDeviceMemContextHandle());

	BackendConfig backendConfig;
	backendConfig.m_width = m_displayWidth;
	backendConfig.m_height = m_displayHeight;
	backendConfig.m_bufferCount = m_displayBufferCount;
	backendConfig.m_msaaMode = config.m_msaaMode;
	backendConfig.m_flags = 0;
	backendConfig.m_arenaHeapBytes = config.m_arenaHeapBytes;
	backendConfig.m_arenaHeapAutoExtend = config.m_arenaHeapAutoExtend;
	backendConfig.m_arenaHeapSpillover = config.m_arenaHeapSpillover;
	backendConfig.m_depthHeapBytes = config.m_depthHeapBytes;
	backendConfig.m_depthHeapAutoExtend = config.m_depthHeapAutoExtend;
	backendConfig.m_depthHeapSpillover = config.m_depthHeapSpillover;
	backendConfig.m_textureHeapBytes = config.m_textureHeapBytes;
	backendConfig.m_textureHeapAutoExtend = config.m_textureHeapAutoExtend;
	backendConfig.m_textureHeapSpillover = config.m_textureHeapSpillover;
	backendConfig.m_userNcSpilloverThreshold = config.m_userNcSpilloverThreshold;
	backendConfig.m_cdramSpilloverThreshold = config.m_cdramSpilloverThreshold;
	backendConfig.m_phycontSpilloverThreshold = config.m_phycontSpilloverThreshold;
	backendConfig.m_frameStagingBytes = config.m_frameStagingBytes;
	backendConfig.m_uploadStagingBytes = config.m_uploadStagingBytes;
	backendConfig.m_pdsStagingBytes = config.m_pdsStagingBytes;

	const bool usingNullBackend = (m_backend == createDefaultBackend()) || m_backend == 0;
	bool backendReady = false;
	bool fallbackInitialized = false;
	if (m_backend != 0)
	{
		SGXL_LOG_INFO("sgxl: calling backend initialize (null backend=%u)",
			usingNullBackend ? 1u : 0u);
		const bool requestedInitialized = m_backend->initialize(backendConfig);
		BackendInstallRequest installRequest;
		installRequest.m_requestedBackend = m_backend;
		installRequest.m_fallbackBackend = createDefaultBackend();
		installRequest.m_requestedAttempted = 1;
		installRequest.m_requestedInitialized = requestedInitialized ? 1u : 0u;
		installRequest.m_driverReady = driverReady ? 1u : 0u;
		installRequest.m_fallbackInitialized = 0;
		const BackendInstallResult install = installBackendOrFallback(installRequest,
			backendConfig);
		m_backend = install.m_activeBackend;
		backendReady = (install.m_usingFallback != 0) ? requestedInitialized
			: install.m_activeInitialized != 0;
		fallbackInitialized = install.m_usingFallback != 0 && install.m_activeInitialized != 0;
		SGXL_LOG_INFO("sgxl: backend install -> %s (init=%u fallback=%u shutdown=%u)",
			install.m_usingFallback ? "fallback" : "requested",
			install.m_activeInitialized, install.m_usingFallback, install.m_requestedShutdown);
	}

	bool displayReady = false;
	if (driverReady)
	{
		DisplayConfig displayConfig;
		displayConfig.m_width = m_displayWidth;
		displayConfig.m_height = m_displayHeight;
		displayConfig.m_bufferCount = m_displayBufferCount;
		displayConfig.m_msaaMode = config.m_msaaMode;
		displayConfig.m_waitVblank = 1;
		SGXL_LOG_INFO("sgxl: calling Display::initialize (%ux%u, %u buffers)", m_displayWidth,
			m_displayHeight, m_displayBufferCount);
		displayReady = m_display.initialize(m_driver, displayConfig);
		SGXL_LOG_INFO("sgxl: Display::initialize -> %u (pitch %u, frames %u)",
			displayReady ? 1u : 0u, m_display.getPitch(), m_display.getFrameIndex());
		if (displayReady)
		{
			m_display.setVsyncEnabled(m_vsyncEnabled != 0);
		}
		else
		{
			// Presentation is optional for GL semantics testing: keep the library up.
			SGXL_LOG_WARN("sgxl: display initialization failed; presentation unavailable");
			m_lastError = SGXL_ERROR_BACKEND;
		}
	}
	else
	{
		SGXL_LOG_WARN("sgxl: driver unavailable, running with sgxl::NullBackend");
	}

	// Install the real rendering backend when the GPU path initialized successfully;
	// otherwise keep the NullBackend fallback so the GL front end still runs for semantics
	// tests.
	if (driverReady && displayReady && m_backend == createDefaultBackend())
	{
		static RenderBackend s_renderBackend;
		const bool requestedInitialized = s_renderBackend.initialize(backendConfig,
			m_driver, m_display);
		BackendInstallRequest installRequest;
		installRequest.m_requestedBackend = &s_renderBackend;
		installRequest.m_fallbackBackend = createDefaultBackend();
		installRequest.m_requestedAttempted = 1;
		installRequest.m_requestedInitialized = requestedInitialized ? 1u : 0u;
		installRequest.m_driverReady = driverReady ? 1u : 0u;
		installRequest.m_fallbackInitialized = fallbackInitialized ? 1u : 0u;
		const BackendInstallResult install = installBackendOrFallback(installRequest,
			backendConfig);
		m_backend = install.m_activeBackend;
		backendReady = install.m_activeInitialized != 0;
		if (requestedInitialized)
		{
			SGXL_LOG_INFO("sgxl: real RenderBackend installed (RT dataset 0x%08X)",
				s_renderBackend.getCaps().m_maxRenderTargetSize);
		}
		else
		{
			SGXL_LOG_WARN("sgxl: RenderBackend initialization failed; keeping "
				"NullBackend (failure-safe shutdown=%u)", install.m_requestedShutdown);
		}
	}

	ContextConfig contextConfig;
	contextConfig.m_width = m_displayWidth;
	contextConfig.m_height = m_displayHeight;
	contextConfig.m_immediateBufferSize = config.m_immediateBufferSize;
	m_context.initialize(&m_driver, m_backend, m_shaderPipeline, contextConfig);

	m_backendAvailable = (driverReady && backendReady) ? 1u : 0u;
	SGXL_LOG_INFO("sgxl: init summary driver=%u display=%u backend=%u available=%u",
		driverReady ? 1u : 0u, displayReady ? 1u : 0u, backendReady ? 1u : 0u,
		m_backendAvailable);
	if (m_backendAvailable == 0)
	{
		// vglInit() still succeeds (the GL front end is fully usable without GPU for
		// state/object validation and GL semantics), but the failure is surfaced through
		// sgxlGetLastError() as SGXL_ERROR_BACKEND instead of being silently masked by the
		// NullBackend fallback.
		m_lastError = SGXL_ERROR_BACKEND;
	}
	m_initialized = 1;

	if (m_backend != 0)
	{
		m_backend->beginFrame();
	}
	return true;
}

void Library::terminate()
{
	// Any active message dialog is torn down with the library: clears the overlay flag and
	// restores front-touch sampling if sgxl started it and the app never called Term.
	dialog::shutdown();
	if (m_initialized == 0)
	{
		return;
	}

	m_context.shutdown();
	// Order matters: the real backend frees its device-memory blocks and the RT dataset,
	// which requires the Driver device-memory context to still be alive. It must run
	// BEFORE m_driver.terminate().
	if (m_backend != 0 && m_backend != createDefaultBackend())
	{
		m_backend->shutdown();
	}
	m_display.terminate();
	m_driver.terminate();
	m_backend = 0;
	if (m_shaderPipeline != 0)
	{
		getShaderPipelineRegistry().releasePipeline(m_shaderPipeline);
	}
	m_shaderPipeline = 0;
	// Destroy the registry's remaining entries (the default pipeline object and any user
	// pipelines) while the internal heap is still alive. Without this the static
	// ShaderPipelineRegistry destructor would run at module unload and free/use objects in an
	// already-deleted internal heap.
	getShaderPipelineRegistry().shutdown();
	m_backendAvailable = 0;
	m_initialized = 0;
	// All library allocations have been released at this point; delete the private
	// libheap heap last so no late free can touch a deleted heap.
	mem::shutdownInternalHeap();
	SGXL_LOG_INFO("sgxl: library terminated");
}

void Library::setBackend(IBackend *backend)
{
	if (m_initialized != 0)
	{
		SGXL_LOG_WARN("sgxl: setBackend() after initialization is ignored; install the "
			"backend before initializing the library");
		return;
	}
	m_backend = backend;
}

bool Library::present()
{
	if (m_initialized == 0 || m_backend == 0)
	{
		return false;
	}

	// Apply a pending resolution change at frame boundary (VitaGL does the same at
	// swap time). The backend owns the actual reallocation.
	if (m_pendingWidth != 0)
	{
		const uint32_t requestedWidth = m_pendingWidth;
		const uint32_t requestedHeight = m_pendingHeight;
		m_pendingWidth = 0;
		m_pendingHeight = 0;
		if (m_backend != 0 && m_backend->resizeDisplay(requestedWidth, requestedHeight))
		{
			m_displayWidth = requestedWidth;
			m_displayHeight = requestedHeight;
			m_context.setDisplaySize(requestedWidth, requestedHeight);
			// Log at WARN so the switch is visible in normal warning-level runs (info-level logs
			// are suppressed there).
			SGXL_LOG_WARN("sgxl: runtime display resolution switched to %ux%u",
				m_displayWidth, m_displayHeight);
		}
		else
		{
			SGXL_LOG_WARN("sgxl: runtime display resolution switch to %ux%u failed",
				requestedWidth, requestedHeight);
		}
	}

	// Native message dialog overlay. Inactive hot path: one volatile flag test and branch,
	// nothing else (no GL/controller/font work). While RUNNING the overlay is recorded after
	// the application's draws and before the frame is flushed/submitted, so it is on top.
	if (dialog::g_renderActive != 0u)
	{
		dialog::renderOverlay();
	}

#ifdef SGXL_OPTION_VGL_COMPAT
	// VitaGL depth alias of the display depth (vglTexImageDepthBuffer with the default
	// framebuffer bound): copy the completed frame's display depth into any such alias
	// before the frame is presented. A no-op when no display-depth alias exists.
	m_context.refreshDisplayDepthAliases();
#endif

	m_context.flush();
	m_backend->endFrame();
	bool presented = m_backend->present();
	SGXL_LOG_DEBUG("sgxl: Library::present: backend present done (%u), display flip next",
		presented ? 1u : 0u);
	if (m_display.isInitialized())
	{
		// Presentation path: SceDisplay flip with vblank pacing (display honours
		// m_vsyncEnabled itself, so the backend waitVblank is skipped).
		SGXL_LOG_DEBUG("sgxl: Library::present: calling Display::present (flip)");
	if (m_skipPresent != 0u)
	{
		SGXL_LOG_DEBUG("sgxl: Library::present: skipping display flip (bring-up mode)");
		// Still complete the logical frame: the backend resets its per-frame draw records and
		// staging buffers in beginFrame(), so skipping these calls would accumulate staging
		// across frames until the frame-staging block is exhausted.
		m_context.endFrame();
		m_backend->beginFrame();
		m_context.beginFrame();
		return true;
	}
	if (!m_display.present())
		{
			presented = false;
		}
	}
	else if (m_vsyncEnabled)
	{
		m_backend->waitVblank(1);
	}
	m_context.endFrame();
	m_backend->beginFrame();
	m_context.beginFrame();
	return presented;
}

void Library::waitVblank(uint32_t count)
{
	if (m_display.isInitialized())
	{
		m_display.waitVblank(count);
	}
	else if (m_backend != 0)
	{
		m_backend->waitVblank(count);
	}
}

void Library::setVsyncEnabled(bool enabled)
{
	m_vsyncEnabled = enabled ? 1u : 0u;
	if (m_display.isInitialized())
	{
		m_display.setVsyncEnabled(enabled);
	}
}

bool Library::requestResolution(uint32_t width, uint32_t height)
{
	if (width == 0 || height == 0 || width > 1920 || height > 1088)
	{
		return false;
	}
	// vglSwapResolution compatibility: only the display-controller modes are valid, and the
	// HD modes additionally require a PS TV (checked with
	// sceDisplayGetMaximumFrameBufResolution).
	bool deviceOk = false;
	if (!Display::probeResolutionSupport(width, height, &deviceOk) || !deviceOk)
	{
		SGXL_LOG_WARN("sgxl: requested display resolution %ux%u is not supported on this "
			"device", width, height);
		return false;
	}
	m_pendingWidth = width;
	m_pendingHeight = height;
	return true;
}

void Library::debugFillDisplayBuffers(uint32_t argb)
{
	if (m_backend != 0)
	{
		m_backend->debugFillDisplayBuffers(argb);
	}
}

int Library::debugSampleDisplayBuffer(uint32_t bufferIndex, uint32_t x, uint32_t y,
	uint32_t *outArgb)
{
	if (outArgb == 0 || m_display.getWidth() == 0
		|| x >= m_display.getWidth() || y >= m_display.getHeight())
	{
		return -1;
	}
	void *cpu = m_display.getBufferCpuAddress(bufferIndex);
	if (cpu == 0 || m_display.getPitch() == 0)
	{
		return -2;
	}
	const uint32_t *row = (const uint32_t *)((const uint8_t *)cpu
		+ (size_t)y * (size_t)m_display.getPitch() * 4u);
	*outArgb = row[x];
	return 0;
}

uint32_t Library::getVersion() const
{
	return SGXL_VERSION;
}

namespace {

// VitaGL vglMemType pool selector values (VGL_MEM_VRAM..VGL_MEM_ALL).
const uint32_t kMemPoolVram = 0u;
const uint32_t kMemPoolRam = 1u;
const uint32_t kMemPoolPhycont = 2u;
const uint32_t kMemPoolExternal = 4u;
const uint32_t kMemPoolAll = 5u;

size_t phycontFreeBytes()
{
#if defined(SGXL_HOST_BUILD)
	return 0u;
#else
	SceKernelFreeMemorySizeInfo info;
	memset(&info, 0, sizeof(info));
	info.size = sizeof(info);
	if (sceKernelGetFreeMemorySize(&info) < 0)
	{
		return 0u;
	}
	return (size_t)info.sizePhycont;
#endif
}

} // namespace

size_t Library::getMemoryTotal(uint32_t memType) const
{
	if (!isInitialized())
	{
		return 0u;
	}
	switch (memType)
	{
	case kMemPoolVram:
	{
		MemoryStatsPOD stats;
		if (m_backend != 0)
		{
			m_backend->getMemoryStats(&stats);
			return (size_t)stats.m_textureHeapTotal;
		}
		return 0u;
	}
	case kMemPoolRam:
		return (size_t)mem::getInternalHeapTotalBytes();
	case kMemPoolPhycont:
		// PHYCONT is allocated on demand from the physical-contiguous system pool: report
		// the bytes currently used by sgxl heaps plus the system's free PHYCONT memory.
		return (size_t)m_driver.getMemblockTypeBytes(3u) + phycontFreeBytes();
	case kMemPoolAll:
		return getMemoryTotal(kMemPoolVram) + getMemoryTotal(kMemPoolRam) +
			getMemoryTotal(kMemPoolPhycont);
	default:
		return 0u;
	}
}

size_t Library::getMemoryFree(uint32_t memType) const
{
	if (!isInitialized())
	{
		return 0u;
	}
	switch (memType)
	{
	case kMemPoolVram:
	{
		MemoryStatsPOD stats;
		if (m_backend != 0)
		{
			m_backend->getMemoryStats(&stats);
			return (size_t)stats.m_textureHeapFree;
		}
		return 0u;
	}
	case kMemPoolRam:
		return (size_t)mem::getInternalHeapFreeBytes();
	case kMemPoolPhycont:
		return phycontFreeBytes();
	case kMemPoolAll:
		return getMemoryFree(kMemPoolVram) + getMemoryFree(kMemPoolRam) +
			getMemoryFree(kMemPoolPhycont);
	default:
		return 0u;
	}
}

} // namespace sgxl
