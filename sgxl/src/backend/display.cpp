#include <stdio.h>
#include <stdlib.h>
#include "backend/display.h"
#include "utils/runtime_options.h"

#include "backend/driver.h"
#include "utils/dbg.h"
#include "utils/options.h"

#include <display.h>
#include <kernel.h>
#include <string.h>

// PS TV-only display capability query (declared in the vdsuite user display header; the base
// <display.h> the SDK build resolves does not carry it, so declare it here).
extern "C" int sceDisplayGetMaximumFrameBufResolution(int *width, int *height);

#define U32(x) ((uint32_t)(x))

// sgxl::Display - SceDisplay flip path. No GPU work here: buffers are plain CDRAM memblocks
// owned by sgxl::DeviceMemory; rendering into them (and mapping them) is the kick path.

namespace sgxl {

namespace {

// Framebuffer dimensions the SceDisplay flip path actually scans out. On PS TV (fw 3.74),
// sceDisplaySetFrameBuf accepts the PVR/DC modes (960x544, 640x368, 720x408, 480x272,
// 1280x725, 1920x1088) plus the standard PS TV HDMI modes (720x480, 1280x720, 1920x1080);
// other arbitrary sizes (800x480, 832x480, 960x540, 640x480, 800x600, 1024x768) are rejected
// with 0x80290005. Checking the real mode set lets vglInit* / vglSwapResolution fail cleanly
// instead of producing an error loop on every present.
bool isKnownDisplayResolution(uint32_t width, uint32_t height)
{
	return (width == 960u && height == 544u) ||
		(width == 640u && height == 368u) ||
		(width == 720u && height == 408u) ||
		(width == 480u && height == 272u) ||
		(width == 1280u && height == 725u) ||
		(width == 1920u && height == 1088u) ||
		(width == 720u && height == 480u) ||
		(width == 1280u && height == 720u) ||
		(width == 1920u && height == 1080u);
}

bool isPsTvOnlyResolution(uint32_t width, uint32_t height)
{
	return (width == 1280u && height == 725u) ||
		(width == 1920u && height == 1088u) ||
		(width == 1280u && height == 720u) ||
		(width == 1920u && height == 1080u) ||
		(width == 720u && height == 480u);
}

bool resolutionWithinDeviceMaximum(uint32_t width, uint32_t height, int *outMaxWidth,
	int *outMaxHeight, int *outResult)
{
	int maximumWidth = 0;
	int maximumHeight = 0;
	const int result = sceDisplayGetMaximumFrameBufResolution(&maximumWidth,
		&maximumHeight);
	if (outMaxWidth != 0) { *outMaxWidth = maximumWidth; }
	if (outMaxHeight != 0) { *outMaxHeight = maximumHeight; }
	if (outResult != 0) { *outResult = result; }
	if (width == 0u || height == 0u || result < 0 || maximumWidth <= 0 ||
		maximumHeight <= 0)
	{
		return false;
	}
	if (width > (uint32_t)maximumWidth || height > (uint32_t)maximumHeight)
	{
		return false;
	}
	if (isPsTvOnlyResolution(width, height) && maximumWidth <= 960)
	{
		return false;
	}
	return isKnownDisplayResolution(width, height);
}

// Deferred/pipelined display flip with triple buffering (default on, matching real VitaGL's
// asynchronous display queue; requires >=3 display buffers, which is the default). Controlled
// by SgxlOptionsExt::pipelined_present (read once at Display::initialize() so RenderBackend
// and Display always agree on the mode).
bool readPipelinedPresentFlag()
{
	return sgxl::runtime::ext().pipelined_present != 0;
}

} // namespace

// Always-on, low-cost ring trace of display-queue events. Only dumped (at WARN) when a sync
// completion or wait fails, so normal runs keep the quiet UART while a failure leaves the last
// 64 queue events for diagnosis.
struct DQTraceEntry
{
	uint32_t m_code;
	uint32_t m_a;
	uint32_t m_b;
	uint32_t m_c;
	uint32_t m_d;
};
static DQTraceEntry g_dqTrace[64];
static volatile uint32_t g_dqTraceSeq;

static void dqTrace(uint32_t code, uint32_t a, uint32_t b, uint32_t c = 0u, uint32_t d = 0u)
{
	const uint32_t seq = __sync_fetch_and_add(&g_dqTraceSeq, 1u);
	DQTraceEntry &entry = g_dqTrace[seq & 63u];
	entry.m_code = code;
	entry.m_a = a;
	entry.m_b = b;
	entry.m_c = c;
	entry.m_d = d;
}

static void dqTraceDump(const char *why)
{
	static uint32_t s_dumps = 0u;
	if (s_dumps >= 3u)
	{
		return;
	}
	s_dumps++;
	const uint32_t seq = g_dqTraceSeq;
	SGXL_LOG_WARN("sgxl::Display: DQ trace dump #%u (%s) seq=%u", (unsigned)s_dumps, why,
		(unsigned)seq);
	const uint32_t count = seq < 64u ? seq : 64u;
	const uint32_t start = seq - count;
	for (uint32_t i = start; i < seq; i++)
	{
		const DQTraceEntry &entry = g_dqTrace[i & 63u];
		SGXL_LOG_WARN("DQTRACE %u code=%u %u %u %u %u", (unsigned)i,
			(unsigned)entry.m_code, (unsigned)entry.m_a, (unsigned)entry.m_b,
			(unsigned)entry.m_c, (unsigned)entry.m_d);
	}
}

static uint32_t displayQueueMaxPending()
{
	const int32_t value = sgxl::runtime::ext().display_queue_max_pending;
	if (value >= 1 && value <= 4)
	{
		return (uint32_t)value;
	}
	return 2u; // Display::kg_queueMaxPending default
}

static bool displayQueueRestartOnDrainEnabled()
{
	return sgxl::runtime::ext().display_queue_restart_on_drain != 0;
}

static bool displayQueueDebugEnabled()
{
	return sgxl::runtime::ext().display_queue_debug != 0;
}

bool Display::initialize(Driver &driver, const DisplayConfig &config)
{
	uint32_t i;
	uint32_t bufferCount;

	if (m_state != 0)
	{
		return true;
	}
	if (!driver.isInitialized() || !driver.getMemory().isInitialized())
	{
		SGXL_LOG_ERROR("sgxl::Display: driver not initialized");
		return false;
	}
	if (config.m_msaaMode > 2u)
	{
		SGXL_LOG_ERROR("sgxl::Display: unsupported MSAA mode %u (valid: 0 none, 1 2x, 2 4x)",
			config.m_msaaMode);
		return false;
	}
	int maximumWidth = 0;
	int maximumHeight = 0;
	int maximumResult = 0;
	const bool resolutionOk = resolutionWithinDeviceMaximum(config.m_width,
		config.m_height, &maximumWidth, &maximumHeight, &maximumResult);
	SGXL_LOG_INFO("sgxl::Display: maximum framebuffer resolution %dx%d (rc=0x%08X)",
		maximumWidth, maximumHeight, (unsigned)maximumResult);
	if (!resolutionOk)
	{
		SGXL_LOG_WARN("sgxl::Display: unsupported resolution %ux%u (device maximum "
			"%dx%d, rc=0x%08X)", config.m_width, config.m_height, maximumWidth,
			maximumHeight, (unsigned)maximumResult);
		return false;
	}

	bufferCount = config.m_bufferCount;
	if (bufferCount < 2u)
	{
		bufferCount = 2u;
	}
	if (bufferCount > kg_maxBuffers)
	{
		bufferCount = kg_maxBuffers;
	}

	memset(m_buffers, 0, sizeof(m_buffers));
	m_driver = &driver;
	m_config = config;
	m_config.m_bufferCount = bufferCount;
	m_pitch = getPitchForWidth(config.m_width);
	m_bufferCount = bufferCount;
	m_frameIndex = 0;
	m_displaySet = 0;
	m_vsyncEnabled = 1;
	// Deferred flip needs a third buffer (front + queued + being rendered); with 2 buffers
	// the next frame would render into the buffer that is still queued for scanout.
	const bool pipelineRequested = readPipelinedPresentFlag();
	m_pipelined = (bufferCount >= 3u && pipelineRequested) ? 1u : 0u;
	if (pipelineRequested && m_pipelined == 0u)
	{
		SGXL_LOG_WARN("sgxl::Display: pipelined present requested but %u display buffers are "
			"configured (needs 3); staying synchronous", bufferCount);
	}
	m_pendingPresentValid = 0;
	m_pendingPresentIndex = 0;

	const uint32_t bytesPerBuffer = m_pitch * config.m_height * 4u;
	SGXL_LOG_INFO("sgxl::Display: initialize enter (%ux%u, %u buffers, pitch %u, "
		"%u bytes/buffer, driver mem context 0x%08X)", config.m_width, config.m_height,
		bufferCount, m_pitch, bytesPerBuffer, driver.getDeviceMemContextHandle());

	for (i = 0; i < bufferCount; i++)
	{
		char name[16];
		name[0] = 's';
		name[1] = 'g';
		name[2] = 'x';
		name[3] = 'l';
		name[4] = '_';
		name[5] = 'f';
		name[6] = 'b';
		name[7] = (char)('0' + i);
		name[8] = '\0';

		// CDRAM size granularity is rounded by DeviceMemory::allocateMemBlock
		// (256 KiB for kTypeCdram). Surfaces are mapped for rendering below through the
		// identity-map primitive.
		SGXL_LOG_INFO("sgxl::Display: calling allocateMemBlock(%s, cdram, %u)", name,
			bytesPerBuffer);
		if (!driver.getMemory().allocateMemBlock(mem::kTypeCdram, name, bytesPerBuffer,
			kCdramMemBlockGranularity, 0, 0, 0, 0, &m_buffers[i]))
		{
			SGXL_LOG_ERROR("sgxl::Display: display buffer %u allocation failed", i);
			// free the ones already allocated
			for (uint32_t j = 0; j < i; j++)
			{
				driver.getMemory().freeMemBlock(m_buffers[j]);
				memset(&m_buffers[j], 0, sizeof(m_buffers[j]));
			}
			memset(&m_config, 0, sizeof(m_config));
			m_driver = 0;
			return false;
		}
		SGXL_LOG_INFO("sgxl::Display: fb[%u] uid=0x%08X cpu=0x%08X size=0x%08X "
			"mapped=%u", i, (uint32_t)m_buffers[i].m_uid,
			(uint32_t)(size_t)m_buffers[i].m_cpu, m_buffers[i].m_size,
			m_buffers[i].m_mapped);
		if (m_buffers[i].m_cpu == 0)
		{
			SGXL_LOG_ERROR("sgxl::Display: display buffer %u has no CPU mapping", i);
			driver.getMemory().freeMemBlock(m_buffers[i]);
			m_driver = 0;
			return false;
		}
		// Display surfaces are GPU-written only. Per the official SDK docs
		// (Tutorial/Memory_Management-Tutorial_e.pdf, "Memory Caching Modes") CDRAM is
		// always allocated uncached, so CPU reads always see GPU writes and repeated
		// readbacks are coherent. initialize() intentionally does not CPU-touch the
		// buffers: the first frame may show uninitialised CDRAM if the app does not
		// clear it (cosmetic); the app's GPU clear owns that.

		// Identity GPU mapping for the render path (docs/recon/09): CPU 4 KiB-aligned
		// memblock base + size, heap=0 + flags 0x103, GPU address == CPU address.
		// Presentation itself uses the CPU address; the GPU address is what the kick/PBE
		// state consumes.
		SGXL_LOG_INFO("sgxl::Display: calling mapMemBlockToGpu(fb[%u], flags=0x%03X)",
			i, kMapFlagsIdentity);
		if (!driver.getMemory().mapMemBlockToGpu(m_buffers[i], kMapFlagsIdentity))
		{
			SGXL_LOG_ERROR("sgxl::Display: identity GPU map of buffer %u failed", i);
			for (uint32_t j = 0; j <= i; j++)
			{
				if (m_buffers[j].m_valid != 0u)
				{
					driver.getMemory().freeMemBlock(m_buffers[j]);
					memset(&m_buffers[j], 0, sizeof(m_buffers[j]));
				}
			}
			memset(&m_config, 0, sizeof(m_config));
			m_driver = 0;
			return false;
		}
		SGXL_LOG_INFO("sgxl::Display: fb[%u] identity map ok gpu=0x%08X (identity=%u)", i,
			m_buffers[i].m_gpu,
			m_buffers[i].m_gpu == (uint32_t)(size_t)m_buffers[i].m_cpu ? 1u : 0u);
	}

	// Double buffering convention used by the official samples: the last buffer is the
	// initial front buffer, index 0 the first back buffer.
	m_frontIndex = bufferCount - 1u;
	m_backIndex = 0;
	m_queuedFrontIndex = m_frontIndex;
	m_queueThread = -1;
	m_queueReadyEvf = -1;
	m_queueCompleteEvf = -1;
	m_queueRead = 0;
	m_queueWrite = 0;
	m_queueExit = 0;
	m_queueStarted = 0;
	m_queueAsync = 0;
	m_queueWaitUs = 0u;
	m_queueBusyUs = 0u;
	{
		for (uint32_t q = 0u; q < kg_queueEntries; q++)
		{
			memset(&m_queueEntries[q], 0, sizeof(m_queueEntries[q]));
		}
	}
	// PVR DC swapchain / GXM display-queue equivalent: a dedicated display thread (priority
	// 0x40, 4 KiB stack, CPU0) waits each queued buffer's GPU sync, flips it, and completes
	// the sync ops. If it cannot start, fall back to the main-thread deferred flip.
	{
		const bool queueOff = sgxl::runtime::ext().display_queue_off != 0;
		if (m_pipelined != 0u && !queueOff && startQueueThread())
		{
			m_queueAsync = 1u;
		}
	}
	m_state = 1;
	SGXL_LOG_INFO("sgxl::Display: ready (%u buffers, pitch %u, vsync %u, pipelined %u, "
		"asyncqueue %u)", m_bufferCount, m_pitch, m_vsyncEnabled, m_pipelined,
		m_queueAsync);
	return true;
}

void Display::terminate()
{
	uint32_t i;

	if (m_state == 0)
	{
		return;
	}

	// Stop the display queue thread first (drain queued flips so no thread touches the
	// buffers after they are freed). Flip/blank order below follows the required shutdown
	// sequence.
	if (m_queueStarted != 0u)
	{
		(void)queueDrain();
		stopQueueThread();
	}

	// Official rule: frame buffer memory must not be freed while it can still be
	// scanned out. Blank immediately (NULL frame buffer = black) and wait vblanks.
	if (m_displaySet != 0)
	{
		SGXL_LOG_INFO("sgxl::Display: terminate: blanking display (SetFrameBuf(NULL))");
		SceInt32 rc = sceDisplaySetFrameBuf(NULL, SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
		if (rc < 0)
		{
			SGXL_LOG_WARN("sgxl::Display: blank display rc=0x%08X", (uint32_t)rc);
		}
		sceDisplayWaitVblankStartMulti(2);
		m_displaySet = 0;
	}

	if (m_driver != 0 && m_driver->isInitialized() &&
		m_driver->getMemory().isInitialized())
	{
		for (i = 0; i < m_bufferCount; i++)
		{
			if (m_buffers[i].m_valid != 0u)
			{
				SGXL_LOG_INFO("sgxl::Display: terminate: free fb[%u] uid=0x%08X", i,
					(uint32_t)m_buffers[i].m_uid);
				m_driver->getMemory().freeMemBlock(m_buffers[i]);
				memset(&m_buffers[i], 0, sizeof(m_buffers[i]));
			}
		}
	}
	m_driver = 0;
	memset(&m_config, 0, sizeof(m_config));
	m_state = 0;
	m_frameIndex = 0;
	m_bufferCount = 0;
	m_pipelined = 0;
	m_queueAsync = 0;
	m_pendingPresentValid = 0;
	m_pendingPresentIndex = 0;
}

bool Display::isInitialized() const
{
	return m_state != 0;
}

uint32_t Display::getPitchForWidth(uint32_t width)
{
	// Display-Reference p.6: horizontal pixel count must be an integral multiple of 64.
	return alignUp(width, 64u);
}

bool Display::isSupportedResolution(uint32_t width, uint32_t height) const
{
	SGXL_UNUSED(width);
	SGXL_UNUSED(height);
	return true;
}

bool Display::probeResolutionSupport(uint32_t width, uint32_t height, bool *outDeviceOk)
{
	const bool deviceOk = resolutionWithinDeviceMaximum(width, height, 0, 0, 0);
	if (outDeviceOk != 0)
	{
		*outDeviceOk = deviceOk;
	}
	return deviceOk;
}

bool Display::resize(uint32_t width, uint32_t height)
{
	if (m_state == 0 || m_driver == 0)
	{
		return false;
	}
	bool deviceOk = false;
	if (!probeResolutionSupport(width, height, &deviceOk) || !deviceOk)
	{
		SGXL_LOG_ERROR("sgxl::Display: resize to unsupported resolution %ux%u",
			width, height);
		return false;
	}
	DisplayConfig config = m_config;
	config.m_width = width;
	config.m_height = height;
	Driver *driver = m_driver;
	terminate();
	return initialize(*driver, config);
}

uint32_t Display::getWidth() const
{
	return m_config.m_width;
}

uint32_t Display::getHeight() const
{
	return m_config.m_height;
}

uint32_t Display::getPitch() const
{
	return m_pitch;
}

uint32_t Display::getBufferCount() const
{
	return m_bufferCount;
}

uint32_t Display::getBackBufferIndex() const
{
	return m_backIndex;
}

uint32_t Display::getFrontBufferIndex() const
{
	return m_frontIndex;
}

uint32_t Display::getFrameIndex() const
{
	return m_frameIndex;
}

void *Display::getBufferCpuAddress(uint32_t index) const
{
	if (index >= m_bufferCount)
	{
		return 0;
	}
	return m_buffers[index].m_cpu;
}

void *Display::getBackBufferCpuAddress() const
{
	return getBufferCpuAddress(m_backIndex);
}

uint32_t Display::getBackBufferGpuAddress() const
{
	if (m_state == 0 || m_backIndex >= m_bufferCount)
	{
		return kInvalidGpuAddress;
	}
	const uint32_t gpuAddress = m_buffers[m_backIndex].m_gpu;
	if (gpuAddress != kInvalidGpuAddress && m_driver != 0)
	{
		// Address-translation contract: only DEVICE virtual addresses may reach
		// GPU-referenced words. Display surfaces are identity-mapped (dev == cpu,
		// docs/recon/09); verify the invariant in Debug before handing the address to the
		// kick/PBE code.
		const uint32_t cpuAddress = (uint32_t)(size_t)m_buffers[m_backIndex].m_cpu;
		SGXL_VERIFY(m_driver->getMemory().deviceToCpuAddress(gpuAddress) == cpuAddress);
		SGXL_VERIFY(m_driver->getMemory().validateDeviceRange(gpuAddress,
			m_buffers[m_backIndex].m_size));
	}
	return gpuAddress;
}

#ifdef SGXL_OPTION_VGL_COMPAT
void Display::setDisplayCallback(void (*callback)(void *framebuffer))
{
	m_displayCallback = callback;
}
#endif

bool Display::flipToBuffer(uint32_t bufferIndex)
{
	if (bufferIndex >= m_bufferCount)
	{
		return false;
	}
	SceDisplayFrameBuf frameBuffer;
	SceInt32 rc;
	memset(&frameBuffer, 0, sizeof(frameBuffer));
	frameBuffer.size = sizeof(frameBuffer);
	frameBuffer.base = m_buffers[bufferIndex].m_cpu;
	frameBuffer.pitch = m_pitch;
	frameBuffer.pixelformat = SCE_DISPLAY_PIXELFORMAT_A8B8G8R8;
	frameBuffer.width = m_config.m_width;
	frameBuffer.height = m_config.m_height;

	// NEXTVSYNC is mandatory for the first frame and whenever width/format change;
	// use it for every flip.
#ifdef SGXL_OPTION_VGL_COMPAT
	if (m_displayCallback != 0)
	{
		m_displayCallback((void *)frameBuffer.base);
	}
#endif
	if (m_frameIndex == 0)
	{
		SGXL_LOG_INFO("sgxl::Display: first present (base=0x%08X pitch=%u fmt=0x%08X "
			"%ux%u)", (uint32_t)(size_t)frameBuffer.base, U32(frameBuffer.pitch),
			U32(frameBuffer.pixelformat), U32(frameBuffer.width), U32(frameBuffer.height));
	}
	rc = sceDisplaySetFrameBuf(&frameBuffer, SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
	if (rc < 0)
	{
		SGXL_LOG_ERROR("sgxl::Display: sceDisplaySetFrameBuf rc=0x%08X", (uint32_t)rc);
		return false;
	}
	m_displaySet = 1;

	if (m_vsyncEnabled != 0)
	{
		uint32_t waitCount = m_config.m_waitVblank != 0 ? m_config.m_waitVblank : 1u;
		rc = sceDisplayWaitVblankStartMulti(waitCount);
		if (rc < 0)
		{
			SGXL_LOG_ERROR("sgxl::Display: sceDisplayWaitVblankStartMulti rc=0x%08X",
				(uint32_t)rc);
			return false;
		}
	}
	return true;
}

bool Display::completePendingPresent()
{
	if (m_pendingPresentValid == 0u)
	{
		return true;
	}
	const uint32_t index = m_pendingPresentIndex;
	if (!flipToBuffer(index))
	{
		return false;
	}
	m_frontIndex = index;
	m_pendingPresentValid = 0u;
	return true;
}

bool Display::flushPendingPresent()
{
	if (m_state == 0)
	{
		return false;
	}
	if (m_queueAsync != 0u)
	{
		// Wait until the display thread has flipped every queued entry (glFinish/readback
		// semantics: the front buffer is the frame just presented).
		const bool drained = queueDrain();
		if (drained && displayQueueRestartOnDrainEnabled() && m_queueStarted != 0u)
		{
			// Optional queue reset after a drain: tear down and recreate the queue thread +
			// sync-mod objects so the next present starts from a clean queue epoch.
			if (displayQueueDebugEnabled())
			{
				SGXL_LOG_WARN("sgxl::Display: DQ restart after drain (front=%u read=%u write=%u)",
					(unsigned)m_frontIndex, (unsigned)m_queueRead, (unsigned)m_queueWrite);
			}
			stopQueueThread();
			if (startQueueThread())
			{
				m_queueAsync = 1u;
			}
		}
		return drained;
	}
	if (m_pendingPresentValid == 0u)
	{
		return true;
	}
	return completePendingPresent();
}

bool Display::isPipelinedPresent() const
{
	return m_pipelined != 0u;
}

bool Display::isAsyncQueue() const
{
	return m_queueAsync != 0u;
}

bool Display::waitQueuePendingAtMost(uint32_t maxPending)
{
	if (m_queueAsync == 0u || m_queueStarted == 0u)
	{
		return true;
	}
	if ((uint32_t)(m_queueWrite - m_queueRead) > maxPending)
	{
		const uint64_t waitStart = (uint64_t)sceKernelGetProcessTimeWide();
		while ((uint32_t)(m_queueWrite - m_queueRead) > maxPending)
		{
			SceUInt32 timeoutUs = 1000000u;
			if (sceKernelWaitEventFlag(m_queueCompleteEvf, 1u,
					SCE_KERNEL_EVF_WAITMODE_OR | SCE_KERNEL_EVF_WAITMODE_CLEAR_PAT,
					&timeoutUs, 0) < 0)
			{
				m_queueWaitUs += (uint64_t)sceKernelGetProcessTimeWide() - waitStart;
				return false;
			}
		}
		m_queueWaitUs += (uint64_t)sceKernelGetProcessTimeWide() - waitStart;
	}
	return true;
}

uint64_t Display::takeQueueWaitUs()
{
	const uint64_t value = m_queueWaitUs;
	m_queueWaitUs = 0u;
	return value;
}

uint64_t Display::takeQueueBusyUs()
{
	const uint64_t value = m_queueBusyUs;
	m_queueBusyUs = 0u;
	return value;
}

int Display::queueThreadEntry(SceSize args, void *argp)
{
	Display *display = 0;
	if (argp != 0 && args >= sizeof(display))
	{
		display = *(Display **)argp;
	}
	if (display != 0)
	{
		display->queueThreadMain();
	}
	return 0;
}

void Display::queueThreadMain()
{
	bool wasBusy = false;
	for (;;)
	{
		if (m_queueRead == m_queueWrite)
		{
			if (wasBusy)
			{
				wasBusy = false;
				if (displayQueueDebugEnabled())
				{
					SGXL_LOG_WARN("sgxl::Display: DQ thread idle read=%u write=%u",
						(unsigned)m_queueRead, (unsigned)m_queueWrite);
				}
			}
			if (m_queueExit != 0u)
			{
				break;
			}
			(void)sceKernelWaitEventFlag(m_queueReadyEvf, 1u,
				SCE_KERNEL_EVF_WAITMODE_OR | SCE_KERNEL_EVF_WAITMODE_CLEAR_PAT, 0, 0);
			continue;
		}
		const bool dqDebug = displayQueueDebugEnabled();
		wasBusy = true;
		const uint64_t busyStart = (uint64_t)sceKernelGetProcessTimeWide();
		const uint32_t slot = m_queueRead & (kg_queueEntries - 1u);
		QueueEntry &entry = m_queueEntries[slot];
		__sync_synchronize();
		// Block in the kernel until the GPU finished the queued buffer's sync ops (the
		// PVR DC swapchain / GXM display queue pattern: PVRSRVWaitSyncOp on the mod object).
		dqTrace(4u, slot, entry.m_oldIndex, entry.m_newIndex,
			(m_queueRead << 16) | (m_queueWrite & 0xFFFFu));
		if (dqDebug)
		{
			SGXL_LOG_WARN("sgxl::Display: DQ thread wait slot=%u old=%u new=%u read=%u write=%u",
				(unsigned)slot, (unsigned)entry.m_oldIndex, (unsigned)entry.m_newIndex,
				(unsigned)m_queueRead, (unsigned)m_queueWrite);
		}
		const bool syncOk = m_driver->waitDisplaySync(entry.m_syncModObj);
		dqTrace(5u, slot, syncOk ? 1u : 0u, entry.m_oldIndex, entry.m_newIndex);
		if (!syncOk)
		{
			dqTraceDump("display sync wait failed");
			static uint32_t s_waitErrors = 0u;
			if (s_waitErrors < 4u)
			{
				s_waitErrors++;
				SGXL_LOG_ERROR("sgxl::Display: display queue sync wait failed (slot %u)",
					(unsigned)slot);
			}
			sceKernelDelayThread(100u);
			continue;
		}
		if (dqDebug)
		{
			SGXL_LOG_WARN("sgxl::Display: DQ thread sync done slot=%u -> flip %u",
				(unsigned)slot, (unsigned)entry.m_newIndex);
		}
		if (!flipToBuffer(entry.m_newIndex))
		{
			SGXL_LOG_ERROR("sgxl::Display: display queue flip failed (buffer %u)",
				(unsigned)entry.m_newIndex);
		}
		m_frontIndex = entry.m_newIndex;
		const bool completed = m_driver->completeDisplaySync(entry.m_syncModObj);
		dqTrace(6u, slot, completed ? 1u : 0u, entry.m_oldIndex, entry.m_newIndex);
		if (!completed)
		{
			SGXL_LOG_WARN("sgxl::Display: DQ complete sync failed slot=%u old=%u new=%u",
				(unsigned)slot, (unsigned)entry.m_oldIndex, (unsigned)entry.m_newIndex);
			dqTraceDump("complete sync failed");
		}
		entry.m_valid = 0u;
		__sync_synchronize();
		m_queueRead = m_queueRead + 1u;
		m_queueBusyUs += (uint64_t)sceKernelGetProcessTimeWide() - busyStart;
		if (dqDebug)
		{
			SGXL_LOG_WARN("sgxl::Display: DQ thread complete slot=%u read=%u write=%u completed=%u",
				(unsigned)slot, (unsigned)m_queueRead, (unsigned)m_queueWrite,
				completed ? 1u : 0u);
		}
		(void)sceKernelSetEventFlag(m_queueCompleteEvf, 1u);
	}
}

bool Display::startQueueThread()
{
	if (m_driver == 0 || !m_driver->isInitialized())
	{
		return false;
	}
	m_queueStarted = 0u;
	m_queueAsync = 0u;
	m_queueRead = 0u;
	m_queueWrite = 0u;
	m_queueExit = 0u;
	m_queueReadyEvf = sceKernelCreateEventFlag("sgxlDisplayQueueReady", 0, 0, 0);
	m_queueCompleteEvf = sceKernelCreateEventFlag("sgxlDisplayQueueComplete", 0, 0, 0);
	if (m_queueReadyEvf < 0 || m_queueCompleteEvf < 0)
	{
		SGXL_LOG_WARN("sgxl::Display: display queue event flag creation failed");
		if (m_queueReadyEvf >= 0) { sceKernelDeleteEventFlag(m_queueReadyEvf); }
		if (m_queueCompleteEvf >= 0) { sceKernelDeleteEventFlag(m_queueCompleteEvf); }
		m_queueReadyEvf = -1;
		m_queueCompleteEvf = -1;
		return false;
	}
	for (uint32_t q = 0u; q < kg_queueEntries; q++)
	{
		memset(&m_queueEntries[q], 0, sizeof(m_queueEntries[q]));
		if (!m_driver->createDisplaySyncModObj(&m_queueEntries[q].m_syncModObj))
		{
			SGXL_LOG_WARN("sgxl::Display: display queue sync mod obj %u creation failed",
				(unsigned)q);
			for (uint32_t j = 0u; j < q; j++)
			{
				m_driver->destroyDisplaySyncModObj(m_queueEntries[j].m_syncModObj);
				memset(&m_queueEntries[j], 0, sizeof(m_queueEntries[j]));
			}
			sceKernelDeleteEventFlag(m_queueReadyEvf);
			sceKernelDeleteEventFlag(m_queueCompleteEvf);
			m_queueReadyEvf = -1;
			m_queueCompleteEvf = -1;
			return false;
		}
	}
	Display *self = this;
	m_queueThread = sceKernelCreateThread("sgxlDisplayQueue", queueThreadEntry,
		0x40, 0x1000, 0, 0x10000u, 0);
	if (m_queueThread < 0)
	{
		SGXL_LOG_WARN("sgxl::Display: display queue thread creation failed");
		for (uint32_t q = 0u; q < kg_queueEntries; q++)
		{
			m_driver->destroyDisplaySyncModObj(m_queueEntries[q].m_syncModObj);
			memset(&m_queueEntries[q], 0, sizeof(m_queueEntries[q]));
		}
		sceKernelDeleteEventFlag(m_queueReadyEvf);
		sceKernelDeleteEventFlag(m_queueCompleteEvf);
		m_queueReadyEvf = -1;
		m_queueCompleteEvf = -1;
		return false;
	}
	const int rc = sceKernelStartThread(m_queueThread, sizeof(self), &self);
	if (rc < 0)
	{
		SGXL_LOG_WARN("sgxl::Display: display queue thread start failed rc=0x%08X",
			(unsigned)rc);
		sceKernelDeleteThread(m_queueThread);
		m_queueThread = -1;
		for (uint32_t q = 0u; q < kg_queueEntries; q++)
		{
			m_driver->destroyDisplaySyncModObj(m_queueEntries[q].m_syncModObj);
			memset(&m_queueEntries[q], 0, sizeof(m_queueEntries[q]));
		}
		sceKernelDeleteEventFlag(m_queueReadyEvf);
		sceKernelDeleteEventFlag(m_queueCompleteEvf);
		m_queueReadyEvf = -1;
		m_queueCompleteEvf = -1;
		return false;
	}
	m_queueStarted = 1u;
	m_queuedFrontIndex = m_frontIndex;
	return true;
}

void Display::disableAsyncQueue()
{
	if (m_queueStarted == 0u && m_queueAsync == 0u)
	{
		return;
	}
	(void)queueDrain();
	stopQueueThread();
	m_pendingPresentValid = 0u;
	SGXL_LOG_INFO("sgxl::Display: async queue disabled mid-run; using deferred flip");
}

void Display::stopQueueThread()
{
	if (m_queueStarted == 0u)
	{
		return;
	}
	m_queueExit = 1u;
	__sync_synchronize();
	(void)sceKernelSetEventFlag(m_queueReadyEvf, 1u);
	if (m_queueThread >= 0)
	{
		SceInt32 status = 0;
		sceKernelWaitThreadEnd(m_queueThread, &status, 0);
		sceKernelDeleteThread(m_queueThread);
		m_queueThread = -1;
	}
	for (uint32_t q = 0u; q < kg_queueEntries; q++)
	{
		if (m_driver != 0)
		{
			m_driver->destroyDisplaySyncModObj(m_queueEntries[q].m_syncModObj);
		}
		memset(&m_queueEntries[q], 0, sizeof(m_queueEntries[q]));
	}
	if (m_queueReadyEvf >= 0) { sceKernelDeleteEventFlag(m_queueReadyEvf); m_queueReadyEvf = -1; }
	if (m_queueCompleteEvf >= 0) { sceKernelDeleteEventFlag(m_queueCompleteEvf); m_queueCompleteEvf = -1; }
	m_queueStarted = 0u;
	m_queueAsync = 0u;
}

bool Display::queueEnqueue(uint32_t oldIndex, uint32_t newIndex)
{
	if (m_driver == 0 || oldIndex >= m_bufferCount || newIndex >= m_bufferCount)
	{
		return false;
	}
	const bool dqDebug = displayQueueDebugEnabled();
	// Backpressure: at most maxPending frames may be queued; wait until the display
	// thread has completed/flipped the oldest one. Default is kg_queueMaxPending (2);
	// SgxlOptionsExt::display_queue_max_pending (1..4) overrides the queue depth for diagnostics.
	const uint32_t maxPending = displayQueueMaxPending();
	uint64_t backpressureStart = 0u;
	if ((uint32_t)(m_queueWrite - m_queueRead) >= maxPending)
	{
		backpressureStart = (uint64_t)sceKernelGetProcessTimeWide();
	}
	while ((uint32_t)(m_queueWrite - m_queueRead) >= maxPending)
	{
		dqTrace(10u, oldIndex, newIndex, m_queueRead, m_queueWrite);
		if (dqDebug)
		{
			SGXL_LOG_WARN("sgxl::Display: DQ enqueue backpressure old=%u new=%u read=%u write=%u",
				(unsigned)oldIndex, (unsigned)newIndex, (unsigned)m_queueRead,
				(unsigned)m_queueWrite);
		}
		if (sceKernelWaitEventFlag(m_queueCompleteEvf, 1u,
				SCE_KERNEL_EVF_WAITMODE_OR | SCE_KERNEL_EVF_WAITMODE_CLEAR_PAT,
				0, 0) < 0)
		{
			if (backpressureStart != 0u)
			{
				m_queueWaitUs += (uint64_t)sceKernelGetProcessTimeWide() - backpressureStart;
			}
			return false;
		}
	}
	if (backpressureStart != 0u)
	{
		m_queueWaitUs += (uint64_t)sceKernelGetProcessTimeWide() - backpressureStart;
	}
	const uint32_t slot = m_queueWrite & (kg_queueEntries - 1u);
	QueueEntry &entry = m_queueEntries[slot];
	if (entry.m_syncModObj == 0u)
	{
		return false;
	}
	dqTrace(2u, slot, oldIndex, newIndex, (uint32_t)(m_queueWrite - m_queueRead));
	if (dqDebug)
	{
		SGXL_LOG_WARN("sgxl::Display: DQ enqueue sync slot=%u old=%u new=%u", (unsigned)slot,
			(unsigned)oldIndex, (unsigned)newIndex);
	}
	if (!m_driver->queueDisplaySync(entry.m_syncModObj, oldIndex, newIndex))
	{
		dqTrace(9u, slot, oldIndex, newIndex);
		dqTraceDump("enqueue sync failed");
		return false;
	}
	entry.m_oldIndex = oldIndex;
	entry.m_newIndex = newIndex;
	entry.m_valid = 1u;
	__sync_synchronize();
	m_queueWrite = m_queueWrite + 1u;
	dqTrace(3u, slot, m_queueWrite, newIndex, (uint32_t)(m_queueWrite - m_queueRead));
	(void)sceKernelSetEventFlag(m_queueReadyEvf, 1u);
	return true;
}

bool Display::queueDrain()
{
	if (m_queueStarted == 0u)
	{
		return true;
	}
	const bool dqDebug = displayQueueDebugEnabled();
	dqTrace(7u, m_queueRead, m_queueWrite);
	if (dqDebug)
	{
		SGXL_LOG_WARN("sgxl::Display: DQ drain enter read=%u write=%u", (unsigned)m_queueRead,
			(unsigned)m_queueWrite);
	}
	uint32_t guard = 0u;
	while (m_queueRead != m_queueWrite)
	{
		SceUInt32 timeoutUs = 1000000u;
		if (sceKernelWaitEventFlag(m_queueCompleteEvf, 1u,
				SCE_KERNEL_EVF_WAITMODE_OR | SCE_KERNEL_EVF_WAITMODE_CLEAR_PAT,
				&timeoutUs, 0) < 0)
		{
			SGXL_LOG_WARN("sgxl::Display: display queue drain timeout (read=%u write=%u)",
				(unsigned)m_queueRead, (unsigned)m_queueWrite);
			if (++guard >= 3u)
			{
				return false;
			}
		}
	}
	dqTrace(8u, m_queueRead, m_queueWrite);
	if (dqDebug)
	{
		SGXL_LOG_WARN("sgxl::Display: DQ drain exit read=%u write=%u", (unsigned)m_queueRead,
			(unsigned)m_queueWrite);
	}
	return true;
}

bool Display::present()
{
	if (m_state == 0 || m_bufferCount == 0)
	{
		return false;
	}

	if (m_queueAsync != 0u)
	{
		// Async swapchain: queue the current back buffer for the display thread. The thread
		// waits the buffer's GPU sync op, flips it and releases it; the main thread returns
		// immediately unless the queue is full (PVR DC / GXM display queue model).
		const uint32_t oldIndex = m_queuedFrontIndex;
		const uint32_t newIndex = m_backIndex;
		dqTrace(1u, oldIndex, newIndex, m_queueRead, m_queueWrite);
		if (displayQueueDebugEnabled())
		{
			SGXL_LOG_WARN("sgxl::Display: DQ present old=%u new=%u read=%u write=%u front=%u back=%u",
				(unsigned)oldIndex, (unsigned)newIndex, (unsigned)m_queueRead,
				(unsigned)m_queueWrite, (unsigned)m_frontIndex, (unsigned)m_backIndex);
		}
		if (!queueEnqueue(oldIndex, newIndex))
		{
			SGXL_LOG_ERROR("sgxl::Display: display queue enqueue failed (old=%u new=%u)",
				(unsigned)oldIndex, (unsigned)newIndex);
			return false;
		}
		m_queuedFrontIndex = newIndex;
		m_backIndex = (m_backIndex + 1u) % m_bufferCount;
		m_frameIndex++;
		return true;
	}

	if (m_pipelined != 0u)
	{
		// Pipelined mode: the flip queued by the previous present() is completed here. The
		// backend has already waited that frame's GPU work before this call, so the buffer
		// is safe to scan out. The frame just rendered is queued and flipped by the NEXT
		// present() (or by flushPendingPresent() from finish()/readback), one frame later.
		if (m_pendingPresentValid != 0u && !completePendingPresent())
		{
			return false;
		}
		if (m_frameIndex == 0)
		{
			SGXL_LOG_INFO("sgxl::Display: first present (queued, base=0x%08X pitch=%u "
				"fmt=0x%08X %ux%u)",
				(uint32_t)(size_t)m_buffers[m_backIndex].m_cpu, m_pitch,
				U32(SCE_DISPLAY_PIXELFORMAT_A8B8G8R8), m_config.m_width,
				m_config.m_height);
		}
		m_pendingPresentIndex = m_backIndex;
		m_pendingPresentValid = 1u;
		// Next back buffer: neither the front (scanning out / last flipped) nor the queued
		// buffer. Triple buffering guarantees a free candidate.
		uint32_t nextBack = m_backIndex;
		for (uint32_t step = 1u; step < m_bufferCount; step++)
		{
			const uint32_t candidate = (m_backIndex + step) % m_bufferCount;
			if (candidate != m_frontIndex && candidate != m_pendingPresentIndex)
			{
				nextBack = candidate;
				break;
			}
		}
		m_backIndex = nextBack;
		m_frameIndex++;
		return true;
	}

	// Synchronous path: flip the current back buffer now.
	if (!flipToBuffer(m_backIndex))
	{
		return false;
	}
	m_frontIndex = m_backIndex;
	m_backIndex = (m_backIndex + 1u) % m_bufferCount;
	m_frameIndex++;
	return true;
}

bool Display::waitVblank(uint32_t count)
{
	if (m_state == 0)
	{
		return false;
	}
	if (count == 0)
	{
		count = 1;
	}
	return sceDisplayWaitVblankStartMulti(count) >= 0;
}

void Display::setVsyncEnabled(bool enabled)
{
	m_vsyncEnabled = enabled ? 1u : 0u;
}

bool Display::isVsyncEnabled() const
{
	return m_vsyncEnabled != 0;
}

} // namespace sgxl
