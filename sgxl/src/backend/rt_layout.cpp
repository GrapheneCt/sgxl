#include "backend/rt_layout.h"

#include "backend/memory.h"

#if !defined(SGXL_HOST_BUILD)
#include "backend/pvr_service_headers.h"
#endif
#include "utils/dbg.h"

// Kernel interface structures needed for the driver-memory formula (sizes only).
#if !defined(SGXL_HOST_BUILD)
#include "backend/sgx_status_layout.h"
#else
// Host build: the SDK kernel-mirror structs are not available, so pin the same sizes
// (they are constants in sgx_status_layout.h on target).
static const uint32_t kSgxHwRenderDetailsSize = 544;
static const uint32_t kSgxHwRTDataSetSize = 24;
static const uint32_t kSgxHwRTDataSize = 132;
static const uint32_t kSgxHwDeviceSyncListSize = 32;
static const uint32_t kSgxDeviceSyncObjectSize = 24;
static const uint32_t kSgxResourceSize = 8;
#endif

namespace sgxl
{

namespace
{

const uint32_t kg_macrotileSyncThreshold = 640u * 480u;

uint32_t alignUpPow2(uint32_t value, uint32_t alignment)
{
	if (alignment == 0)
	{
		return value;
	}

	return (value + alignment - 1u) & ~(alignment - 1u);
}

uint32_t nextPowerOfTwo(uint32_t value)
{
	if (value <= 1u)
	{
		return 1u;
	}

	uint32_t result = 1u;
	while (result < value)
	{
		result <<= 1;
	}

	return result;
}

bool isPowerOfTwo(uint32_t value)
{
	return value != 0 && (value & (value - 1u)) == 0;
}

// Port of the INCR_MEMSIZE macro from sgxrender_targets.c:25-27. If aligning to the next
// 4 KiB page loses less than this allocation plus the current misalignment, jump to the
// page boundary; otherwise align to the record alignment. The kernel layout expects this
// exact arithmetic.
void incrementMemSize(uint32_t &memSize, uint32_t size, uint32_t alignment,
	uint32_t pageSize)
{
	const uint32_t pageAligned = alignUpPow2(memSize, pageSize);
	const uint32_t misalignment = memSize & (alignment - 1u);
	if ((pageAligned - memSize) < (size + misalignment))
	{
		memSize = pageAligned;
	}
	else
	{
		memSize = alignUpPow2(memSize, alignment);
	}

	if (size > 0xFFFFFFFFu - memSize)
	{
		// Overflow guard: the kernel interface is 32-bit. Callers must treat this as
		// an unsupported configuration rather than passing a truncated size.
		memSize = 0xFFFFFFFFu;
		return;
	}

	memSize += size;
}

const RtLayoutConstants &buildConstants()
{
	static RtLayoutConstants constants;
	static uint32_t initialized = 0;
	if (initialized != 0)
	{
		return constants;
	}

	RtLayoutConstants local;
	{
		// Aggregate the compile-time DDK values into a POD without a constructor.
		RtLayoutConstants temp = RtLayoutConstants();
#if defined(SGXL_HOST_BUILD)
		// Host builds have no DDK headers: use the PSP2 SGX543MP4+ constants documented
		// in docs/recon/07 section 3 (same values the target DDK headers provide).
		temp.m_ispRegionSizeX = 32u;
		temp.m_ispRegionSizeY = 32u;
		temp.m_tailPointerSize = 8u;
		temp.m_regionHeaderSize = 12u;
		temp.m_specialObjectSize = 512u;
		temp.m_coreCountTa = 4u;
		temp.m_pageSize = 4096u;
		temp.m_macrotileSyncThreshold = kg_macrotileSyncThreshold;
		temp.m_paramManageTpcGran = 4u;
		temp.m_paramManageControlSize = 64u;
		temp.m_paramManageControlGran = 32u;
		temp.m_paramManageOtpmSize = 2048u;
		temp.m_paramManageOtpmGran = 128u;
		temp.m_paramManagePimSize = 256u;
		temp.m_paramManagePimGran = 4u;
		temp.m_paramManageRegionGran = 8u;
		temp.m_paramManageStateSize = 136u;
		temp.m_paramManageStateGran = 4u;
#else
		temp.m_ispRegionSizeX = EURASIA_ISPREGION_SIZEX;
		temp.m_ispRegionSizeY = EURASIA_ISPREGION_SIZEY;
		temp.m_tailPointerSize = EURASIA_TAILPOINTER_SIZE;
		temp.m_regionHeaderSize = EURASIA_REGIONHEADER_SIZE;
		temp.m_specialObjectSize = SGX_SPECIALOBJECT_SIZE;
		temp.m_coreCountTa = SGX_FEATURE_MP_CORE_COUNT_TA;
		temp.m_pageSize = PVRSRV_4K_PAGE_SIZE;
		temp.m_macrotileSyncThreshold = kg_macrotileSyncThreshold;
		temp.m_paramManageTpcGran = EURASIA_PARAM_MANAGE_TPC_GRAN;
		temp.m_paramManageControlSize = EURASIA_PARAM_MANAGE_CONTROL_SIZE;
		temp.m_paramManageControlGran = EURASIA_PARAM_MANAGE_CONTROL_GRAN;
		temp.m_paramManageOtpmSize = EURASIA_PARAM_MANAGE_OTPM_SIZE;
		temp.m_paramManageOtpmGran = EURASIA_PARAM_MANAGE_OTPM_GRAN;
		temp.m_paramManagePimSize = EURASIA_PARAM_MANAGE_PIM_SIZE;
		temp.m_paramManagePimGran = EURASIA_PARAM_MANAGE_PIM_GRAN;
		temp.m_paramManageRegionGran = EURASIA_PARAM_MANAGE_REGION_GRAN;
		temp.m_paramManageStateSize = EURASIA_PARAM_MANAGE_STATE_SIZE;
		temp.m_paramManageStateGran = EURASIA_PARAM_MANAGE_STATE_GRAN;
#endif
		// Sizes from backend/sgx_status_layout.h (RE'd PSP2 kernel / DDK 1.8 layouts).
		temp.m_sizeofHwRenderDetails = kSgxHwRenderDetailsSize;
		temp.m_sizeofHwDeviceSyncList = kSgxHwDeviceSyncListSize;
		temp.m_sizeofDeviceSyncObject = kSgxDeviceSyncObjectSize;
		temp.m_sizeofResource = kSgxResourceSize;
		temp.m_sizeofHwRTDataSet = kSgxHwRTDataSetSize;
		temp.m_sizeofHwRTData = kSgxHwRTDataSize;
		local = temp;
	}

	constants = local;
	initialized = 1;

	// Always visible at INFO: if the RT layout failed, this line shows whether the DDK
	// constants the driver-memory formula needs are present/zero on this firmware.
	SGXL_LOG_INFO("sgxl::rt_layout: constants cores=%u ispRegion=%ux%u tailPtr=%u "
		"regionHeader=%u specialObj=%u page=%u rtDataSet=%u rtData=%u renderDetails=%u",
		constants.m_coreCountTa, constants.m_ispRegionSizeX,
		constants.m_ispRegionSizeY, constants.m_tailPointerSize,
		constants.m_regionHeaderSize, constants.m_specialObjectSize,
		constants.m_pageSize, constants.m_sizeofHwRTDataSet,
		constants.m_sizeofHwRTData, constants.m_sizeofHwRenderDetails);

#if defined(SGXL_DEBUG)
	// Sanity check the values this console must provide (SGX543MP4+, recon 07 section 3).
	if (constants.m_coreCountTa != 4 || constants.m_pageSize != 4096 ||
		constants.m_ispRegionSizeX == 0 || constants.m_ispRegionSizeY == 0 ||
		constants.m_tailPointerSize != 8 ||
		constants.m_sizeofHwRenderDetails == 0 || constants.m_sizeofHwRTData == 0)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: unexpected DDK constants "
			"(cores=%u region=%ux%u page=%u tail=%u)",
			constants.m_coreCountTa, constants.m_ispRegionSizeX,
			constants.m_ispRegionSizeY, constants.m_pageSize,
			constants.m_tailPointerSize);
	}
#endif

	return constants;
}

} // namespace

namespace
{
// rt_self_check runs negative tests on purpose; their expected rejections must not be
// logged as errors at startup. Every other caller keeps the error reporting.
bool s_validationQuiet = false;

bool logValidationFailure()
{
	return !s_validationQuiet;
}
} // namespace

void setRtLayoutValidationQuiet(bool quiet)
{
	s_validationQuiet = quiet;
}

const RtLayoutConstants &getRtLayoutConstants()
{
	return buildConstants();
}

bool msaaModeSampleCounts(uint32_t msaaMode, uint32_t *samplesX, uint32_t *samplesY)
{
	if (samplesX == 0 || samplesY == 0)
	{
		return false;
	}
	switch (msaaMode)
	{
	case 0u: *samplesX = 1u; *samplesY = 1u; return true;
	case 1u: *samplesX = 1u; *samplesY = 2u; return true;
	case 2u: *samplesX = 2u; *samplesY = 2u; return true;
	default: return false;
	}
}

bool validateRtLayoutParams(const RtLayoutParams &params)
{
	if (params.m_width == 0 || params.m_width > 4096 ||
		params.m_height == 0 || params.m_height > 4096)
	{
		if (logValidationFailure())
		{
			SGXL_LOG_ERROR("sgxl::rt_layout: invalid dimensions %ux%u",
				params.m_width, params.m_height);
		}
		return false;
	}

	// Only the GXM sample patterns are valid: (1,1) none, (1,2) 2x, (2,2) 4x.
	const bool validSamplePattern =
		(params.m_msaaSamplesX == 1u && params.m_msaaSamplesY == 1u) ||
		(params.m_msaaSamplesX == 1u && params.m_msaaSamplesY == 2u) ||
		(params.m_msaaSamplesX == 2u && params.m_msaaSamplesY == 2u);
	if (!validSamplePattern)
	{
		if (logValidationFailure())
		{
			SGXL_LOG_ERROR("sgxl::rt_layout: invalid MSAA %ux%u",
				params.m_msaaSamplesX, params.m_msaaSamplesY);
		}
		return false;
	}

	if (params.m_numRTData == 0 || params.m_maxQueuedRenders == 0)
	{
		if (logValidationFailure())
		{
			SGXL_LOG_ERROR("sgxl::rt_layout: rendersPerFrame-derived fields must be non-zero");
		}
		return false;
	}

	if (params.m_customMacrotileCounts != 0)
	{
		if (params.m_macrotileCountX < 1 || params.m_macrotileCountX > 4 ||
			params.m_macrotileCountY < 1 || params.m_macrotileCountY > 4)
		{
			if (logValidationFailure())
		SGXL_LOG_ERROR("sgxl::rt_layout: invalid custom macrotiles %ux%u",
				params.m_macrotileCountX, params.m_macrotileCountY);
			return false;
		}
	}

	// MSAA is not supported with macrotile sync (docs/recon/07 C6); the driver-side
	// equivalent is validated by the caller that sets SGX_ADDRTFLAGS_MACROTILE_SYNC.
	return true;
}

bool computeRenderTargetMemSize(const RtLayoutParams &params,
	const RtLayoutConstants &constants, uint32_t *size, RtLayoutDetail *detail)
{
	if (size == 0)
	{
		return false;
	}

	*size = 0;
	if (detail != 0)
	{
		RtLayoutDetail zeroed = RtLayoutDetail();
		*detail = zeroed;
	}

	if (!validateRtLayoutParams(params))
	{
		return false;
	}

	if (constants.m_ispRegionSizeX == 0 || constants.m_ispRegionSizeY == 0 ||
		constants.m_tailPointerSize == 0 || constants.m_regionHeaderSize == 0 ||
		constants.m_pageSize == 0 || constants.m_coreCountTa == 0)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: incomplete hardware constants");
		return false;
	}

	const uint32_t tilesX = (params.m_width + constants.m_ispRegionSizeX - 1u) /
		constants.m_ispRegionSizeX;
	const uint32_t tilesY = (params.m_height + constants.m_ispRegionSizeY - 1u) /
		constants.m_ispRegionSizeY;

	uint32_t macrotilesX;
	uint32_t macrotilesY;
	uint32_t tilesPerMacrotileX;
	uint32_t tilesPerMacrotileY;

	if (params.m_customMacrotileCounts != 0)
	{
		macrotilesX = params.m_macrotileCountX;
		macrotilesY = params.m_macrotileCountY;

		tilesPerMacrotileX = alignUpPow2(
			(tilesX + macrotilesX - 1u) / macrotilesX,
			params.m_msaaSamplesX == 1 ? 4u : 2u);
		tilesPerMacrotileY = alignUpPow2(
			(tilesY + macrotilesY - 1u) / macrotilesY,
			params.m_msaaSamplesY == 1 ? 4u : 2u);

		if (macrotilesX > 2 || macrotilesY > 2)
		{
			macrotilesX = 4;
			macrotilesY = 4;
		}
		else
		{
			macrotilesX = 2;
			macrotilesY = 2;
		}
	}
	else
	{
		const uint32_t pixelCount = params.m_width * params.m_height;
		if (pixelCount > constants.m_macrotileSyncThreshold)
		{
			macrotilesX = 4;
			macrotilesY = 4;
			tilesPerMacrotileX = alignUpPow2((tilesX + 3u) / 4u,
				params.m_msaaSamplesX == 1 ? 4u : 2u);
			tilesPerMacrotileY = alignUpPow2((tilesY + 3u) / 4u,
				params.m_msaaSamplesY == 1 ? 4u : 2u);
		}
		else
		{
			macrotilesX = 2;
			macrotilesY = 2;
			tilesPerMacrotileX = alignUpPow2((tilesX + 1u) / 2u,
				params.m_msaaSamplesX == 1 ? 4u : 2u);
			tilesPerMacrotileY = alignUpPow2((tilesY + 1u) / 2u,
				params.m_msaaSamplesY == 1 ? 4u : 2u);
		}
	}

	tilesPerMacrotileX *= params.m_msaaSamplesX;
	tilesPerMacrotileY *= params.m_msaaSamplesY;

	uint32_t kernelData[2] = { 0, 0 };
	uint32_t param3D[2] = { 0, 0 };
	uint32_t syncData = 0;
	uint32_t taData = 0;
	uint32_t memSize = 0;

	for (uint32_t i = 0; i < params.m_maxQueuedRenders; i++)
	{
		incrementMemSize(kernelData[0], constants.m_sizeofHwRenderDetails, 32,
			constants.m_pageSize);
		incrementMemSize(syncData, constants.m_sizeofResource, 4, constants.m_pageSize);
		incrementMemSize(kernelData[0], constants.m_sizeofHwDeviceSyncList +
			constants.m_sizeofDeviceSyncObject, 32, constants.m_pageSize);
		incrementMemSize(syncData, constants.m_sizeofResource, 4, constants.m_pageSize);
	}

	incrementMemSize(kernelData[1], (uint32_t)sizeof(uint32_t), 32,
		constants.m_pageSize);
	incrementMemSize(kernelData[1],
		constants.m_sizeofHwRTDataSet +
			constants.m_sizeofHwRTData * (params.m_numRTData - 1u),
		32, constants.m_pageSize);

	uint32_t tailPointersSize = maxValue(
		nextPowerOfTwo(macrotilesX * tilesPerMacrotileX),
		nextPowerOfTwo(macrotilesY * tilesPerMacrotileY));
	tailPointersSize = tailPointersSize * tailPointersSize * constants.m_tailPointerSize;

	for (uint32_t i = 0; i < constants.m_coreCountTa; i++)
	{
		incrementMemSize(taData, tailPointersSize, constants.m_paramManageTpcGran,
			constants.m_pageSize);
		incrementMemSize(taData, constants.m_paramManageControlSize,
			constants.m_paramManageControlGran, constants.m_pageSize);
		incrementMemSize(taData, constants.m_paramManageOtpmSize,
			constants.m_paramManageOtpmGran, constants.m_pageSize);
	}

	incrementMemSize(param3D[0], constants.m_specialObjectSize,
		constants.m_paramManageControlGran, constants.m_pageSize);
	incrementMemSize(param3D[1], constants.m_paramManagePimSize,
		constants.m_paramManagePimGran, constants.m_pageSize);

	const uint32_t regionSize = (macrotilesX * tilesPerMacrotileX) *
		(macrotilesY * tilesPerMacrotileY) * constants.m_regionHeaderSize;
	const uint32_t macrotileRegionLutSize = (macrotilesX * macrotilesY) *
		(uint32_t)sizeof(uint32_t) * constants.m_coreCountTa;

	for (uint32_t i = 0; i < params.m_numRTData; i++)
	{
		for (uint32_t core = 0; core < constants.m_coreCountTa; core++)
		{
			incrementMemSize(taData, regionSize, constants.m_paramManageRegionGran,
				constants.m_pageSize);
		}

		incrementMemSize(taData, constants.m_paramManageStateSize,
			constants.m_paramManageStateGran, constants.m_pageSize);
		incrementMemSize(kernelData[1], macrotileRegionLutSize, 32, constants.m_pageSize);
	}

	for (uint32_t i = 0; i < 2; i++)
	{
		incrementMemSize(memSize, alignUpPow2(param3D[i], constants.m_pageSize),
			constants.m_pageSize, constants.m_pageSize);
		incrementMemSize(memSize, alignUpPow2(kernelData[i], constants.m_pageSize),
			constants.m_pageSize, constants.m_pageSize);
	}

	incrementMemSize(memSize, alignUpPow2(syncData, constants.m_pageSize),
		constants.m_pageSize, constants.m_pageSize);
	incrementMemSize(memSize, alignUpPow2(taData, constants.m_pageSize),
		constants.m_pageSize, constants.m_pageSize);

	// Overflow guard: a truncated 32-bit size would corrupt the kernel block.
	const uint32_t maxUint = 0xFFFFFFFFu;
	if (param3D[0] == maxUint || param3D[1] == maxUint || kernelData[0] == maxUint ||
		kernelData[1] == maxUint || syncData == maxUint || taData == maxUint ||
		memSize == maxUint)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: driver-memory size overflow");
		return false;
	}

	*size = memSize;
	if (detail != 0)
	{
		detail->m_tilesX = tilesX;
		detail->m_tilesY = tilesY;
		detail->m_macrotilesX = macrotilesX;
		detail->m_macrotilesY = macrotilesY;
		detail->m_tilesPerMacrotileX = tilesPerMacrotileX;
		detail->m_tilesPerMacrotileY = tilesPerMacrotileY;
		detail->m_tailPointersSize = tailPointersSize;
		detail->m_regionSize = regionSize;
		detail->m_macrotileRegionLutSize = macrotileRegionLutSize;
		detail->m_param3D[0] = param3D[0];
		detail->m_param3D[1] = param3D[1];
		detail->m_kernelData[0] = kernelData[0];
		detail->m_kernelData[1] = kernelData[1];
		detail->m_syncData = syncData;
		detail->m_taData = taData;
		detail->m_total = memSize;
	}

	return true;
}

bool computeRenderTargetMemSize(const RtLayoutParams &params, uint32_t *size,
	RtLayoutDetail *detail)
{
	return computeRenderTargetMemSize(params, getRtLayoutConstants(), size, detail);
}

// ---------------------------------------------------------------------------
// Retail reference formula (gxmRenderTargetGetDriverMemSize)
// ---------------------------------------------------------------------------

namespace
{

// ref/vita_re/.../render_target.c:54-61: an allocation that does not cross a 4 KiB page
// when it fits in one.
uint32_t pageFit(uint32_t offset, uint32_t size)
{
	const uint32_t page = alignUpPow2(offset, 4096);
	if (page - offset < size)
	{
		return page;
	}

	return offset;
}

} // namespace

bool computeRetailRenderTargetMemSize(const RtLayoutParams &params, uint32_t *size)
{
	if (size == 0 || !validateRtLayoutParams(params))
	{
		return false;
	}

	const uint32_t rtDataCount = params.m_numRTData;
	const uint32_t queuedRenders = params.m_maxQueuedRenders;
	const uint32_t samplesX = params.m_msaaSamplesX;
	const uint32_t samplesY = params.m_msaaSamplesY;

	const uint32_t tilesX = (params.m_width + 31u) >> 5;
	const uint32_t tilesY = (params.m_height + 31u) >> 5;

	uint32_t macrotileWidth;
	uint32_t macrotileHeight;
	uint32_t macrotiles;
	if (params.m_customMacrotileCounts != 0 && params.m_macrotileCountX != 0 &&
		params.m_macrotileCountY != 0)
	{
		const uint32_t countX = params.m_macrotileCountX;
		const uint32_t countY = params.m_macrotileCountY;
		macrotileWidth = ((tilesX - 1u + countX) / countX + 3u) & ~3u;
		macrotileHeight = ((tilesY - 1u + countY) / countY + 3u) & ~3u;
		macrotiles = (countX > 2u || countY > 2u) ? 4u : 2u;
	}
	else
	{
		macrotiles = 4;
		macrotileWidth = (((tilesX + 3u) >> 2) + 3u) & ~3u;
		macrotileHeight = (((tilesY + 3u) >> 2) + 3u) & ~3u;
	}

	uint32_t hostSize = rtDataCount * 80u + 320u;
	uint32_t renderDetails = 0;
	uint32_t renderData = 0;
	uint32_t renderSize = 0;
	if (queuedRenders != 0)
	{
		uint32_t i = 0;
		for (i = 0; i < queuedRenders; i++)
		{
			renderDetails = pageFit(renderDetails, 0x260u) + 0x260u;
			renderData = pageFit(renderData, 16u) + 32u;
			renderDetails = pageFit(renderDetails, 0x40u) + 0x40u;
		}

		hostSize += i * 720u;
		renderSize = alignUpPow2(renderData, 4096) + alignUpPow2(renderDetails, 4096) +
			0x2000u;
	}
	else
	{
		renderSize = 0x2000u;
	}

	hostSize += 1280u;

	uint32_t controlSize = rtDataCount * 160u + 32u;
	const uint32_t tileCountX = macrotileWidth * macrotiles * samplesX;
	const uint32_t tileCountY = macrotileHeight * macrotiles * samplesY;
	if (controlSize < 16u)
	{
		controlSize = 16u;
	}

	controlSize = (controlSize + 31u) & ~31u;
	uint32_t regionSize = pageFit(32u, controlSize) + controlSize;
	uint32_t regionsSize = tileCountX * tileCountY * 12u;
	uint32_t tailSize = nextPowerOfTwo(tileCountX);
	if (nextPowerOfTwo(tileCountY) >= tailSize)
	{
		tailSize = nextPowerOfTwo(tileCountY);
	}

	tailSize = tailSize * tailSize * 8u;
	if (tailSize < 16u)
	{
		tailSize = 16u;
	}

	tailSize = (tailSize + 63u) & ~63u;
	uint32_t rtDataSize = 0;
	for (uint32_t i = 0; i < 4u; i++)
	{
		rtDataSize = pageFit((rtDataSize + 63u) & ~63u, tailSize);
		rtDataSize = pageFit((rtDataSize + tailSize + 15u) & ~15u, 0x80u) + 0x80u;
		rtDataSize = pageFit(rtDataSize, 0x90u) + 0x90u;
	}

	if (tileCountX == tilesX * samplesX && tileCountY == tilesY * samplesY)
	{
		regionsSize += 256u;
	}

	if (rtDataCount != 0)
	{
		uint32_t stateSize = macrotiles * macrotiles * 16u;
		if (stateSize < 16u)
		{
			stateSize = 16u;
		}

		if (regionsSize < 16u)
		{
			regionsSize = 16u;
		}

		stateSize = (stateSize + 31u) & ~31u;
		const uint32_t macrotileSize = (regionsSize + 63u) & ~63u;
		uint32_t i = 0;
		for (i = 0; i < rtDataCount; i++)
		{
			for (uint32_t j = 0; j < 4u; j++)
			{
				rtDataSize = pageFit((rtDataSize + 63u) & ~63u, macrotileSize) +
					macrotileSize;
			}

			regionSize = pageFit(regionSize, stateSize) + stateSize;
			rtDataSize = pageFit((rtDataSize + 15u) & ~15u, 0x6f0u) + 0x6f0u;
		}

		hostSize += i * 480u;
	}

	uint32_t total = alignUpPow2(hostSize, 4096) + alignUpPow2(regionSize, 4096) +
		renderSize + alignUpPow2(rtDataSize, 4096);
	if (total == 0)
	{
		return false;
	}

	*size = total;
	return true;
}

bool resolveRenderTargetMemSize(const RtLayoutParams &params, uint32_t extraBytes,
	uint32_t *size, uint32_t *pvrSize, uint32_t *retailSize)
{
	if (size == 0)
	{
		return false;
	}

	uint32_t pvr = 0;
	uint32_t retail = 0;
	if (!computeRenderTargetMemSize(params, &pvr, 0))
	{
		return false;
	}

	if (!computeRetailRenderTargetMemSize(params, &retail))
	{
		return false;
	}

	uint32_t base = maxValue(pvr, retail);
	uint32_t total = base;
	if (extraBytes > 0xFFFFFFFFu - total)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: allocation slack overflow");
		return false;
	}

	total = alignUpPow2(total + extraBytes, 4096);
	*size = total;
	if (pvrSize != 0)
	{
		*pvrSize = pvr;
	}

	if (retailSize != 0)
	{
		*retailSize = retail;
	}

	return true;
}

// ---------------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------------

bool validateColorSurface(const ColorSurfaceDesc &desc, uint32_t *failures)
{
	uint32_t local = 0;

	if (desc.m_width == 0 || desc.m_width > 4096 ||
		desc.m_height == 0 || desc.m_height > 4096)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: colour surface dimensions %ux%u",
			desc.m_width, desc.m_height);
		local++;
	}

	if (desc.m_bytesPerPixel != 2 && desc.m_bytesPerPixel != 4)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: unsupported colour bytes/pixel %u",
			desc.m_bytesPerPixel);
		local++;
	}

	if ((desc.m_dataAddress & (kColorSurfaceAlignment - 1u)) != 0)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: colour data 0x%08X not %u-byte aligned",
			desc.m_dataAddress, kColorSurfaceAlignment);
		local++;
	}

	if (desc.m_stridePixels == 0 || desc.m_stridePixels < desc.m_width)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: invalid colour stride %u (width %u)",
			desc.m_stridePixels, desc.m_width);
		local++;
	}

	if ((desc.m_stridePixels % kColorStrideAlignmentPixels) != 0)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: colour stride %u not a multiple of %u pixels",
			desc.m_stridePixels, kColorStrideAlignmentPixels);
		local++;
	}

	const uint32_t expectedStride = alignUpPow2(desc.m_width, kColorStrideAlignmentPixels);
	if (desc.m_stridePixels < expectedStride)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: stride %u below minimum %u",
			desc.m_stridePixels, expectedStride);
		local++;
	}

	if (desc.m_layout >= kSurfaceLayoutCount)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: unknown colour layout %u", desc.m_layout);
		local++;
	}

	if (desc.m_layout == kSurfaceLayoutSwizzled)
	{
		if (desc.m_width < 16 || desc.m_height < 16 ||
			!isPowerOfTwo(nextPowerOfTwo(desc.m_width)) ||
			nextPowerOfTwo(desc.m_width) != desc.m_width ||
			nextPowerOfTwo(desc.m_height) != desc.m_height)
		{
			SGXL_LOG_WARN("sgxl::rt_layout: swizzled surface %ux%u is not power of two",
				desc.m_width, desc.m_height);
		}
	}

	if (desc.m_layout == kSurfaceLayoutTiled)
	{
		if (desc.m_width < 32 || desc.m_height < 32)
		{
			SGXL_LOG_ERROR("sgxl::rt_layout: tiled surface %ux%u below 32x32",
				desc.m_width, desc.m_height);
			local++;
		}
	}

	if (desc.m_clipMinX > desc.m_clipMaxX || desc.m_clipMinY > desc.m_clipMaxY ||
		desc.m_clipMaxX >= desc.m_width || desc.m_clipMaxY >= desc.m_height)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: colour clip [%u..%u]x[%u..%u] outside %ux%u",
			desc.m_clipMinX, desc.m_clipMaxX, desc.m_clipMinY, desc.m_clipMaxY,
			desc.m_width, desc.m_height);
		local++;
	}

	if (failures != 0)
	{
		*failures += local;
	}

	return local == 0;
}

bool validateDepthStencilSurface(const DepthStencilSurfaceDesc &desc, uint32_t *failures)
{
	uint32_t local = 0;

	if (desc.m_width == 0 || desc.m_width > 4096 ||
		desc.m_height == 0 || desc.m_height > 4096)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: depth/stencil dimensions %ux%u",
			desc.m_width, desc.m_height);
		local++;
	}

	if ((desc.m_dataAddress & (kDepthStencilAlignment - 1u)) != 0)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: depth data 0x%08X not %u-byte aligned",
			desc.m_dataAddress, kDepthStencilAlignment);
		local++;
	}

	if (desc.m_layout != kSurfaceLayoutLinear && desc.m_layout != kSurfaceLayoutTiled)
	{
		SGXL_LOG_ERROR("sgxl::rt_layout: depth/stencil layout %u unsupported", desc.m_layout);
		local++;
	}

	if (failures != 0)
	{
		*failures += local;
	}

	return local == 0;
}

uint32_t computeLinearSurfaceBytes(uint32_t stridePixels, uint32_t height,
	uint32_t bytesPerPixel)
{
	const uint32_t bytes = stridePixels * bytesPerPixel * height;
	return alignUpPow2(bytes, 4096);
}

uint32_t computeTiledSurfaceBytes(uint32_t width, uint32_t height, uint32_t bytesPerPixel)
{
	const uint32_t tilesX = (width + 31u) / 32u;
	const uint32_t tilesY = (height + 31u) / 32u;
	return tilesX * tilesY * 32u * 32u * bytesPerPixel;
}

uint32_t computeSwizzledSurfaceBytes(uint32_t width, uint32_t height, uint32_t bytesPerPixel)
{
	return nextPowerOfTwo(width) * nextPowerOfTwo(height) * bytesPerPixel;
}

// ---------------------------------------------------------------------------
// Self checks
// ---------------------------------------------------------------------------

uint32_t runRtLayoutSelfChecks()
{
#if defined(SGXL_DEBUG)
	uint32_t failures = 0;

	// Formula invariants for the default 960x544 display render target (no MSAA, 1 scene/frame).
	RtLayoutParams m1;
	{
		RtLayoutParams temp = RtLayoutParams();
		temp.m_width = 960;
		temp.m_height = 544;
		temp.m_msaaSamplesX = 1;
		temp.m_msaaSamplesY = 1;
		temp.m_numRTData = 2;
		temp.m_maxQueuedRenders = 3;
		m1 = temp;
	}

	uint32_t size = 0;
	RtLayoutDetail detail;
	if (!computeRenderTargetMemSize(m1, &size, &detail))
	{
		failures++;
	}
	else
	{
		// SGX543 tiling: 32x16 regions -> 30x34 tiles; 960x544 > 640x480 so the PVR
		// heuristic picks a 4x4 macrotile grid (8x12 tiles per macrotile).
		if (detail.m_tilesX != 30 || detail.m_tilesY != 34)
		{
			failures++;
		}

		if (detail.m_macrotilesX != 4 || detail.m_macrotilesY != 4)
		{
			failures++;
		}

		if (detail.m_tilesPerMacrotileX != 8 || detail.m_tilesPerMacrotileY != 12)
		{
			failures++;
		}

		if (detail.m_tailPointersSize != 64u * 64u * 8u)
		{
			failures++;
		}

		if (size == 0 || (size % 4096u) != 0 || detail.m_total != size)
		{
			failures++;
		}

		uint32_t secondSize = 0;
		if (!computeRenderTargetMemSize(m1, &secondSize, 0) || secondSize != size)
		{
			failures++;
		}

		uint32_t retailSize = 0;
		if (!computeRetailRenderTargetMemSize(m1, &retailSize) || retailSize == 0 ||
			(retailSize & 4095u) != 0)
		{
			failures++;
		}

		uint32_t resolved = 0;
		uint32_t resolvedPvr = 0;
		uint32_t resolvedRetail = 0;
		if (!resolveRenderTargetMemSize(m1, 65536u, &resolved, &resolvedPvr,
				&resolvedRetail))
		{
			failures++;
		}
		else if (resolvedPvr != size || resolvedRetail != retailSize ||
			resolved < maxValue(resolvedPvr, resolvedRetail) + 65536u ||
			(resolved & 4095u) != 0)
		{
			failures++;
		}
	}

	// Validation must reject nonsense inputs.
	RtLayoutParams bad;
	{
		RtLayoutParams temp = RtLayoutParams();
		temp.m_width = 0;
		temp.m_height = 544;
		temp.m_msaaSamplesX = 1;
		temp.m_msaaSamplesY = 1;
		temp.m_numRTData = 1;
		temp.m_maxQueuedRenders = 1;
		bad = temp;
	}

	if (validateRtLayoutParams(bad))
	{
		failures++;
	}

	if (computeRenderTargetMemSize(bad, &size, 0))
	{
		failures++;
	}

	// Colour surface rules (recon 07 section 4.1).
	ColorSurfaceDesc color;
	{
		ColorSurfaceDesc temp = ColorSurfaceDesc();
		temp.m_width = 960;
		temp.m_height = 544;
		temp.m_stridePixels = 960;
		temp.m_bytesPerPixel = 4;
		temp.m_layout = kSurfaceLayoutLinear;
		temp.m_dataAddress = 0x40000000u;
		temp.m_clipMinX = 0;
		temp.m_clipMinY = 0;
		temp.m_clipMaxX = 959;
		temp.m_clipMaxY = 543;
		color = temp;
	}

	uint32_t surfaceFailures = 0;
	if (!validateColorSurface(color, &surfaceFailures) || surfaceFailures != 0)
	{
		failures++;
	}

	color.m_stridePixels = 961;
	if (validateColorSurface(color, &surfaceFailures))
	{
		failures++;
	}

	color.m_stridePixels = 960;
	color.m_dataAddress = 0x40000002u;
	if (validateColorSurface(color, &surfaceFailures))
	{
		failures++;
	}

	DepthStencilSurfaceDesc depth;
	{
		DepthStencilSurfaceDesc temp = DepthStencilSurfaceDesc();
		temp.m_width = 960;
		temp.m_height = 544;
		temp.m_bytesPerPixel = 4;
		temp.m_layout = kSurfaceLayoutLinear;
		temp.m_dataAddress = 0x40000010u;
		depth = temp;
	}

	if (!validateDepthStencilSurface(depth, &surfaceFailures))
	{
		failures++;
	}

	depth.m_dataAddress = 0x40000008u;
	if (validateDepthStencilSurface(depth, &surfaceFailures))
	{
		failures++;
	}

	if (computeLinearSurfaceBytes(960, 544, 4) != alignUpPow2(960u * 544u * 4u, 4096))
	{
		failures++;
	}

	if (computeTiledSurfaceBytes(48, 40, 4) != 64u * 64u * 4u)
	{
		failures++;
	}

	return failures;
#else
	return 0;
#endif
}

} // namespace sgxl
