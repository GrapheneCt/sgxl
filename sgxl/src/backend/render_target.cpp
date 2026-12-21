#include "backend/render_target.h"

#include "backend/rt_self_check.h"

#include "backend/driver.h"
#include "backend/pvr_service_headers.h"
#include "utils/dbg.h"

#include "sgxl/sgxl_hw_formats.h"

#include <string.h>

namespace sgxl
{

namespace
{

void zeroBytes(void *memory, uint32_t size)
{
	// Hot: FrameKickBundle (4.6 KB), BundleFrameInputPOD (1.6 KB) and draw records are zeroed
	// every frame/group. stdlib memset is NEON-optimised and handles unaligned/small sizes.
	if (memory != 0 && size != 0u)
	{
		memset(memory, 0, size);
	}
}

#if defined(SGXL_DEBUG)
float bitsToFloat(uint32_t bits)
{
	union
	{
		uint32_t m_bits;
		float m_float;
	} convert;

	convert.m_bits = bits;
	return convert.m_float;
}

uint32_t floatBits(float value)
{
	union
	{
		float m_float;
		uint32_t m_bits;
	} convert;

	convert.m_float = value;
	return convert.m_bits;
}
#endif // SGXL_DEBUG

// SGX_ADDRENDTARG.ui32BGObjUCoord for GL-style background objects: 1.0f.
const uint32_t kg_bgObjectUCoord = 0x3F800000u;

} // namespace

uint32_t RenderTarget::getFormatBytesPerPixel(uint32_t format)
{
	return getRenderTargetFormatBytesPerPixel(format);
}

bool RenderTarget::buildLayoutParams(const RenderTargetDesc &desc,
	RtLayoutParams *params) const
{
	if (params == 0)
	{
		return false;
	}

	// SceGxmMultisampleMode -> physical sample grid: NONE (1,1), 2X (1,2), 4X (2,2).
	uint32_t samplesX = 1;
	uint32_t samplesY = 1;
	if (!msaaModeSampleCounts(desc.m_msaaMode, &samplesX, &samplesY))
	{
		if (isRenderTargetSelfCheckQuiet() == 0)
		{
			SGXL_LOG_ERROR("sgxl::RenderTarget: unsupported MSAA mode %u",
				desc.m_msaaMode);
		}
		return false;
	}

	uint32_t scenesPerFrame = m_bindings.m_scenesPerFrame;
	if (scenesPerFrame == 0)
	{
		scenesPerFrame = 1;
	}

	if (scenesPerFrame > kMaxScenesPerRenderTarget)
	{
		if (isRenderTargetSelfCheckQuiet() == 0)
		{
			SGXL_LOG_ERROR("sgxl::RenderTarget: scenesPerFrame %u > %u",
				scenesPerFrame, kMaxScenesPerRenderTarget);
		}
		return false;
	}

	RtLayoutParams result = RtLayoutParams();
	result.m_width = desc.m_width;
	result.m_height = desc.m_height;
	result.m_msaaSamplesX = samplesX;
	result.m_msaaSamplesY = samplesY;
	result.m_numRTData = scenesPerFrame * 2u;
	result.m_maxQueuedRenders = scenesPerFrame * 3u;
	*params = result;
	return validateRtLayoutParams(result);
}

bool RenderTarget::initialize(DeviceMemory &memory, const RenderTargetDesc &desc,
	const RenderTargetBindings &bindings)
{
	zeroBytes(this, sizeof(*this));

	SGXL_LOG_INFO("sgxl::RenderTarget: initialize enter (%ux%u stride=%u fmt=0x%08X "
		"msaa=%u, hRC=0x%08X cookie=0x%08X scenesPerFrame=%u)", desc.m_width,
		desc.m_height, desc.m_stride, desc.m_format, desc.m_msaaMode,
		bindings.m_hRenderContext, bindings.m_hDevCookie, bindings.m_scenesPerFrame);

	if (desc.m_width == 0 || desc.m_height == 0 ||
		desc.m_width > kMaxRenderTargetDimension ||
		desc.m_height > kMaxRenderTargetDimension)
	{
		SGXL_LOG_ERROR("sgxl::RenderTarget: invalid dimensions %ux%u",
			desc.m_width, desc.m_height);
		return false;
	}

	if (bindings.m_hRenderContext == 0 || bindings.m_hDevCookie == 0)
	{
		SGXL_LOG_ERROR("sgxl::RenderTarget: missing context/devcookie binding");
		return false;
	}

	m_memory = &memory;
	m_desc = desc;
	m_bindings = bindings;
	m_bytesPerPixel = getFormatBytesPerPixel(desc.m_format);
	m_surfaceAddress = kInvalidGpuAddress;
	m_rtDataSetHandle = 0;

	if (!buildLayoutParams(desc, &m_layoutParams))
	{
		SGXL_LOG_ERROR("sgxl::RenderTarget: buildLayoutParams failed (step=layout)");
		return false;
	}
	SGXL_LOG_INFO("sgxl::RenderTarget: layout params ok (numRTData=%u maxQueued=%u "
		"samples=%u/%u customMacrotiles=%u)", m_layoutParams.m_numRTData,
		m_layoutParams.m_maxQueuedRenders, m_layoutParams.m_msaaSamplesX,
		m_layoutParams.m_msaaSamplesY, m_layoutParams.m_customMacrotileCounts);

	uint32_t extraBytes = bindings.m_extraDriverMemBytes;
	if (extraBytes == 0)
	{
		extraBytes = 64u * 1024u; // over-allocation fallback, kernel enforces only a lower bound
	}

	uint32_t driverMemSize = 0;
	if (!computeRenderTargetMemSize(m_layoutParams, &m_layout.m_total, &m_layout))
	{
		SGXL_LOG_ERROR("sgxl::RenderTarget: computeRenderTargetMemSize failed "
			"(step=compute, tiles not computed)");
		return false;
	}
	SGXL_LOG_INFO("sgxl::RenderTarget: layout computed (tiles=%u/%u macrotiles=%u/%u "
		"pvrMemSize=%u B)", m_layout.m_tilesX, m_layout.m_tilesY,
		m_layout.m_macrotilesX, m_layout.m_macrotilesY, m_layout.m_total);
	if (!resolveRenderTargetMemSize(m_layoutParams, extraBytes, &driverMemSize,
			&m_pvrDriverMemSize, &m_retailDriverMemSize))
	{
		SGXL_LOG_ERROR("sgxl::RenderTarget: resolveRenderTargetMemSize failed "
			"(step=resolve, pvr=%u retail-computation)", m_layout.m_total);
		return false;
	}

	m_resolvedDriverMemSize = driverMemSize;
	m_layout.m_total = driverMemSize;

	// The kernel-side RT data must live in uncached LPDDR (libgxm Reference page 74,
	// retail render_target.c:322-325 uses USER_RW_UNCACHE). It is registered with a fresh
	// per-process group (retail render_target.c:343-348) but never mapped by the client.
	SGXL_LOG_INFO("sgxl::RenderTarget: creating driver memblock (pvr=%u retail=%u "
		"resolved=%u B, kind=USER_RW_UNCACHE, fresh group, restoreMapping=1)",
		m_pvrDriverMemSize, m_retailDriverMemSize, driverMemSize);
	if (!memory.allocateMemBlock(kMemBlockMainUncached, "sgxl_rt_driver", driverMemSize, 0,
			0, 1, 1, 0, &m_driverMemory))
	{
		SGXL_LOG_ERROR("sgxl::RenderTarget: RT driver memblock allocation failed "
			"(pvr=%u retail=%u requested=%u B)", m_pvrDriverMemSize,
			m_retailDriverMemSize, driverMemSize);
		return false;
	}
	SGXL_LOG_INFO("sgxl::RenderTarget: RT memblock uid=0x%08X cpu=0x%08X size=0x%08X "
		"group=0x%08X registered=%u", (uint32_t)m_driverMemory.m_uid,
		(uint32_t)(size_t)m_driverMemory.m_cpu, m_driverMemory.m_size,
		m_driverMemory.m_procRef, m_driverMemory.m_registered);

	m_state = 1;

#if defined(SGXL_DEBUG)
	const uint32_t failures = runSelfChecks();
	if (failures != 0)
	{
		SGXL_LOG_ERROR("sgxl::RenderTarget: self checks failed (%u)", failures);
		terminate();
		return false;
	}
#endif

	return true;
}

bool RenderTarget::initialize(Driver &driver, const RenderTargetDesc &desc)
{
	SGXL_UNUSED(driver);
	SGXL_UNUSED(desc);
	zeroBytes(this, sizeof(*this));
	SGXL_LOG_WARN("sgxl::RenderTarget: needs the WP1 DeviceMemory binding");
	return false;
}

void RenderTarget::terminate()
{
	if (m_state != 0 && m_memory != 0)
	{
		m_memory->freeMemBlock(m_driverMemory);
	}

	m_memory = 0;
	m_state = 0;
	m_rtDataSetHandle = 0;
	m_surfaceAddress = kInvalidGpuAddress;
}

bool RenderTarget::isInitialized() const
{
	return m_state != 0;
}

const RenderTargetDesc &RenderTarget::getDesc() const
{
	return m_desc;
}

uint32_t RenderTarget::getWidth() const
{
	return m_desc.m_width;
}

uint32_t RenderTarget::getHeight() const
{
	return m_desc.m_height;
}

uint32_t RenderTarget::getBytesPerPixel() const
{
	return m_bytesPerPixel;
}

GpuAddress RenderTarget::getGpuAddress() const
{
	return m_surfaceAddress;
}

void RenderTarget::setGpuAddress(GpuAddress address)
{
	m_surfaceAddress = address;
}

bool RenderTarget::getColorSurface(ColorSurfaceDesc *surface) const
{
	if (surface == 0 || m_state == 0)
	{
		return false;
	}

	ColorSurfaceDesc desc = ColorSurfaceDesc();
	desc.m_width = m_desc.m_width;
	desc.m_height = m_desc.m_height;
	desc.m_stridePixels = m_desc.m_stride != 0 ? m_desc.m_stride : m_desc.m_width;
	desc.m_bytesPerPixel = m_bytesPerPixel;
	desc.m_layout = kSurfaceLayoutLinear; // PBE/display path is linear (recon 07 1.5)
	desc.m_dataAddress = m_surfaceAddress;
	desc.m_clipMinX = 0;
	desc.m_clipMinY = 0;
	desc.m_clipMaxX = m_desc.m_width - 1u;
	desc.m_clipMaxY = m_desc.m_height - 1u;

	*surface = desc;

	uint32_t failures = 0;
	return validateColorSurface(desc, &failures) && failures == 0;
}

const MemBlockAllocation &RenderTarget::getDriverMemory() const
{
	return m_driverMemory;
}

const RtLayoutDetail &RenderTarget::getLayout() const
{
	return m_layout;
}

uint32_t RenderTarget::getDriverMemorySize() const
{
	return m_resolvedDriverMemSize;
}

uint32_t RenderTarget::getPvrDriverMemorySize() const
{
	return m_pvrDriverMemSize;
}

uint32_t RenderTarget::getRetailDriverMemorySize() const
{
	return m_retailDriverMemSize;
}

void RenderTarget::setRTDataSetHandle(uint32_t handle)
{
	m_rtDataSetHandle = handle;
}

uint32_t RenderTarget::getRTDataSetHandle() const
{
	return m_rtDataSetHandle;
}

bool RenderTarget::buildAddrEndTarg(void *out, uint32_t outSize) const
{
	if (m_state == 0 || out == 0 || outSize != (uint32_t)sizeof(SGX_ADDRENDTARG))
	{
		return false;
	}

	SGX_ADDRENDTARG *target = (SGX_ADDRENDTARG *)out;
	zeroBytes(target, sizeof(*target));

	uint32_t scenesPerFrame = m_bindings.m_scenesPerFrame;
	if (scenesPerFrame == 0)
	{
		scenesPerFrame = 1;
	}

	// Retail GXM always uses flags=2 (SGX_ADDRTFLAGS_USEOGLMODE) for sgxl's default display
	// path; additional bits (0x10000 custom MS locations, 0x60000 macrotile sync) are ORed
	// by the caller through m_flags when needed (ref/vita_re render_target.c:350-389).
	target->ui32Flags = m_bindings.m_flags != 0 ? m_bindings.m_flags : 2u;
	// ui32NumRTData = numRTData (scenesPerFrame * 2) and
	// ui32MaxQueuedRenders = maxQueuedRenders (scenesPerFrame * 3), i.e. the retail
	// SGX_ADDRENDTARG words 2/3 (docs/design/VALIDATED_KICK_RECIPE.md section 4).
	target->ui32NumRTData = m_layoutParams.m_numRTData != 0 ?
		m_layoutParams.m_numRTData : (scenesPerFrame * 2u);
	target->ui32MaxQueuedRenders = m_layoutParams.m_maxQueuedRenders != 0 ?
		m_layoutParams.m_maxQueuedRenders : (scenesPerFrame * 3u);
	target->hRenderContext = (IMG_HANDLE)(uintptr_t)m_bindings.m_hRenderContext;
	target->hDevCookie = m_bindings.m_hDevCookie;
	target->ui32NumPixelsX = m_desc.m_width;
	target->ui32NumPixelsY = m_desc.m_height;
	target->ui16MSAASamplesInX = m_layoutParams.m_msaaSamplesX == 0 ? 1 :
		(IMG_UINT16)m_layoutParams.m_msaaSamplesX;
	target->ui16MSAASamplesInY = m_layoutParams.m_msaaSamplesY == 0 ? 1 :
		(IMG_UINT16)m_layoutParams.m_msaaSamplesY;
	target->eForceScalingInX = SGX_SCALING_NONE;
	target->eForceScalingInY = SGX_SCALING_NONE;
	target->ui32BGObjUCoord = kg_bgObjectUCoord;
	target->eRotation = PVRSRV_ROTATE_0;
	target->ui16NumRTsInArray = 1;
	target->ui8MacrotileCountX = 0;
	target->ui8MacrotileCountY = 0;
	target->i32DataMemblockUID = (IMG_INT32)m_driverMemory.m_uid;
	// TRUE: sgxl allocated the driver block itself (retail render_target.c:379 sets this
	// when params->driverMemBlock came from GXM's own allocation, docs/recon/09).
	target->bUseExternalUID = IMG_TRUE;
	target->hMemBlockProcRef = (IMG_SID)m_driverMemory.m_procRef;
	target->ui32MultisampleLocations = 0;

	if (m_layoutParams.m_numRTData > 1)
	{
		SGXL_LOG_INFO("sgxl::RenderTarget: scenesPerFrame=%u numRTData=%u "
			"maxQueuedRenders=%u", scenesPerFrame, m_layoutParams.m_numRTData,
			m_layoutParams.m_maxQueuedRenders);
	}

	return true;
}

uint32_t RenderTarget::runSelfChecks()
{
#if defined(SGXL_DEBUG)
	uint32_t failures = 0;

	// Shared, SDK-free layout/formula/format checks (also host-tested by tools/rttest).
	failures += runRenderTargetLayoutSelfChecks(getRtLayoutConstants());

	// Structural checks that need the real class/SDK struct. The target MUST be zeroed
	// before buildLayoutParams(): a default-constructed RenderTarget has uninitialised
	// m_bindings, so scenesPerFrame would hold garbage and the expected rejections would
	// be miscounted as self-check failures.
	RenderTarget target;
	memset(&target, 0, sizeof(target));
	target.m_bindings.m_scenesPerFrame = 1;

	RenderTargetDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_width = 960;
	desc.m_height = 544;
	desc.m_stride = 960;
	desc.m_format = SGXL_TEXTURE_FORMAT_A8B8G8R8;
	desc.m_msaaMode = 0;

	RtLayoutParams params;
	memset(&params, 0, sizeof(params));
	if (!target.buildLayoutParams(desc, &params))
	{
		failures++;
	}
	else if (params.m_numRTData != 2u || params.m_maxQueuedRenders != 3u ||
		params.m_msaaSamplesX != 1u)
	{
		failures++;
	}

	// Multi-kick frame default (backend uses scenesPerFrame=8): the RT dataset must
	// carry numRTData = 8*2 = 16 and maxQueuedRenders = 8*3 = 24 so several kicks per
	// logical frame can target the same display RT.
	RenderTarget multiKick;
	memset(&multiKick, 0, sizeof(multiKick));
	multiKick.m_bindings.m_scenesPerFrame = 8;
	if (!multiKick.buildLayoutParams(desc, &params) ||
		params.m_numRTData != 16u || params.m_maxQueuedRenders != 24u)
	{
		failures++;
	}

	// Expected rejections: each must be rejected, and rejection is NOT a failure.
	// Run these checks quiet so real hardware failures stand out in the log.
	setRenderTargetSelfCheckQuiet(1);
	RenderTargetDesc bad;
	memset(&bad, 0, sizeof(bad));
	bad.m_width = 0;
	bad.m_height = 544;
	bad.m_msaaMode = 0;
	if (target.buildLayoutParams(bad, &params))
	{
		failures++;
	}

	memset(&bad, 0, sizeof(bad));
	bad.m_width = 960;
	bad.m_height = 544;
	bad.m_msaaMode = 3;
	if (target.buildLayoutParams(bad, &params))
	{
		failures++;
	}

	memset(&target, 0, sizeof(target));
	target.m_bindings.m_scenesPerFrame = 9;
	if (target.buildLayoutParams(desc, &params))
	{
		failures++;
	}

	setRenderTargetSelfCheckQuiet(0);

	// Uninitialised target cannot build a firmware struct.
	memset(&target, 0, sizeof(target));
	SGX_ADDRENDTARG addrEndTarg;
	memset(&addrEndTarg, 0, sizeof(addrEndTarg));
	if (target.buildAddrEndTarg(&addrEndTarg, (uint32_t)sizeof(addrEndTarg)))
	{
		failures++;
	}

	// Background-object coordinate is 1.0f (recon 06 section 4.2).
	if (bitsToFloat(0x3F800000u) != 1.0f || floatBits(1.0f) != 0x3F800000u)
	{
		failures++;
	}

	return failures;
#else
	return 0;
#endif
}

} // namespace sgxl
