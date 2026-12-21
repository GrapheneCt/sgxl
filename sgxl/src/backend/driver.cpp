#include <stdio.h>
#include <stdarg.h>
#include "backend/driver.h"

#include "utils/options.h"
#include "utils/runtime_options.h"

#include "backend/render_target.h"
#include "backend/streams/kick_builder.h"
#include "backend/streams/vdm_encoder.h"
#include "backend/pvr_service_headers.h"
#include "backend/hw_port/sgxptladefs.h"
#include "core/query_state.h"
#include "sgxl/sgxl_ext.h"
#include "utils/dbg.h"
#include "utils/heap.h" // vendored libheap: GPU-mapped memblock heaps
#include "utils/tuning_options.h"

#include <kernel.h>
#include <kernel/dmacmgr.h>
#include <string.h>

// The kick struct must match the kernel's SGX_KICKTA layout byte for byte (the kernel
// side is ref/vita_re .../srvkm/kick_sce.h: 189 u32, including the __psp2__ BG object
// width/height words after aui32SpecObject). The SDK vdsuite headers are stripped of
// those fields; sgxl therefore compiles against the full PVR_PSP2 DDK headers and this
// assert fails the build if the layout drifts (a mismatch shifts every trailing
// handle/pointer and faults the GPU on the first kick).
static_assert(sizeof(SGX_KICKTA) == 189u * 4u, "SGX_KICKTA ABI must match kernel kick_sce.h");

#define U32(x) ((uint32_t)(x))

// Debug dry-run: build/validate/log the full VDM stream + SGX_KICKTA but do not call
// SGXKickTA (hardware-free stream/kick validation).

// Two firmware imports are misnamed by the SDK stub; the kernel semantics are those of
// PVRSRVRegisterMemBlock/PVRSRVUnregisterMemBlock in ref/vita_re
// (docs/recon/06 section 0.3, docs/recon/09). The 3rd argument is an IN/OUT block group id.
extern "C" {

// Vita-specific PVRSRV sync objects: PVRSRVAllocSyncInfo returns the SceGxmSyncObject
// the kernel kick bridge expects for the render-surface sync (gxm passes its fragment sync
// object the same way: context_kick.c:199-200).
static void *sgxlAllocSyncObject(PVRSRV_DEV_DATA *devData)
{
	if (devData == 0)
	{
		return nullptr;
	}
	PVRSRV_CLIENT_SYNC_INFO *syncObject = 0;
	const PVRSRV_ERROR rc = PVRSRVAllocSyncInfo(devData, &syncObject);
	SGXL_LOG_INFO("sgxl::Driver: PVRSRVAllocSyncInfo rc=0x%08X syncObject=%p",
		(uint32_t)rc, (void *)syncObject);
	return (void *)syncObject;
}

static void sgxlFreeSyncObject(PVRSRV_DEV_DATA *devData, void *syncObject)
{
	if (devData != 0 && syncObject != 0)
	{
		PVRSRVFreeSyncInfo(devData, (PVRSRV_CLIENT_SYNC_INFO *)syncObject);
	}
}

PVRSRV_ERROR PVRSRVMapMemoryToGpuByUID(PVRSRV_DEV_DATA *psDevData, SceUID memblockUid,
	IMG_SID *phMemBlockProcRef, IMG_BOOL bUnmapFromCPU);
PVRSRV_ERROR PVRSRVUnmapMemoryFromGpuByUID(PVRSRV_DEV_DATA *psDevData, SceUID memblockUid);
}

// sgxl::Driver implementation - the firmware sequence required by
// docs/design/VALIDATED_DRIVER_SEQUENCE.md.
//
// Every PVRSRV/SGX type in the library is confined to this translation unit: the header
// stores plain 32-bit handles and the DeviceMemOps table binds the calls for
// sgxl::DeviceMemory (which must stay SDK-free).

namespace
{
// Diagnostic: dump each submitted 189-word SGX kick packet to ux0:data/sgxl_kickdump.txt
// when SgxlOptionsExt::dump_kicks is set (first 16 packets). This is the packet the hardware
// actually executes, after every address annotation has been applied. The write is announced
// with a WARN line containing the path.
FILE *g_kickDumpFile = 0;
bool g_kickDumpChecked = false;
uint32_t g_kickDumpPromoted = 0;

bool kickDumpEnabled()
{
	if (!g_kickDumpChecked)
	{
		g_kickDumpChecked = true;
		if (sgxl::runtime::ext().dump_kicks != 0)
		{
			sgxl::dbg::warnFileWrite("ux0:data/sgxl_kickdump.txt", "kick packet dump");
			g_kickDumpFile = fopen("ux0:data/sgxl_kickdump.txt", "wb");
		}
	}
	return g_kickDumpFile != 0 && g_kickDumpPromoted < 16u;
}

void kickDumpStream(const uint32_t *words, uint32_t count, uint32_t seq)
{
	// Emitted next to the 189-word kick packet so the VDM state-group/primitive sequence
	// can be diffed between builds (same gated file and 16-packet budget).
	if (g_kickDumpFile == 0 || g_kickDumpPromoted >= 16u)
	{
		return;
	}
	fprintf(g_kickDumpFile, "STREAMPKT seq=%u words=%u\n", seq, count);
	for (uint32_t i = 0; i < count; i++)
	{
		fprintf(g_kickDumpFile, "  SW[%03u] = 0x%08X\n", i, words[i]);
	}
	fflush(g_kickDumpFile);
}

void kickDump(const uint32_t *words, uint32_t count, uint32_t seq, uint32_t flags)
{
	if (!kickDumpEnabled())
	{
		return;
	}
	g_kickDumpPromoted++;
	fprintf(g_kickDumpFile, "KICKPKT seq=%u flags=0x%08X words=%u\n", seq, flags, count);
	for (uint32_t i = 0; i < count; i++)
	{
		fprintf(g_kickDumpFile, "  KW[%03u] = 0x%08X\n", i, words[i]);
	}
	fflush(g_kickDumpFile);
}
} // namespace

namespace sgxl {

namespace {

const uint32_t kg_defaultWidth = 960u;
const uint32_t kg_defaultHeight = 544u;
const uint32_t kg_cdramGranularity = 256u * 1024u;
const uint32_t kg_pbReserve = 0x80000u;       // PBSize = PB size - 0x80000 (retail)
const uint32_t kg_maxSACount = 0x80u;         // retail gxm ui32MaxSACount

// Per-context kick resources (allocateKickResources).
const uint32_t kg_mteStateDataBytes = 0x400u;  // MTE/ISP state words (gxm block)
const uint32_t kg_notifySlotCount = 64u;

// Debug stage limiter: SGXL_DRIVER_STAGE_LIMIT=N stops vglInit after stage N (the
// library then falls back safely to the NullBackend). Default: run everything. Stage map:
//  1 connect, 2 getmisc, 3 enumerate, 4 acquire, 5 clientinfo,
//  6 driver memblock alloc, 7 param memblock alloc, 8 register driver block,
//  9 register param block, 10 CreateDeviceMemContext, 11 heap translate,
// 12 DeviceMemory initialize (+Debug self checks), 13 CDRAM heap verify,
// 14 SGXCreateRenderContext, 15 SGXCreateTransferContext, 99 done.
#ifndef SGXL_DRIVER_STAGE_LIMIT
#define SGXL_DRIVER_STAGE_LIMIT 99
#endif
const uint32_t kg_stageLimit = (uint32_t)(SGXL_DRIVER_STAGE_LIMIT);

bool stageEnabled(uint32_t stage)
{
	if (stage > kg_stageLimit)
	{
		SGXL_LOG_INFO("sgxl::Driver: stage %u > SGXL_DRIVER_STAGE_LIMIT %u, stopping "
			"cleanly here", stage, kg_stageLimit);
		return false;
	}
	SGXL_LOG_INFO("sgxl::Driver: [stage %u] enter", stage);
	return true;
}

PVRSRV_DEV_DATA makeDevData(void *connection, uint32_t cookie)
{
	PVRSRV_DEV_DATA devData;
	memset(&devData, 0, sizeof(devData));
	devData.psConnection = (PVRSRV_CONNECTION *)connection;
	devData.hDevCookie = cookie;
	SGXL_LOG_DEBUG("sgxl::Driver: devData{psConnection=0x%08X hDevCookie=0x%08X}",
		(uint32_t)(size_t)connection, cookie);
	return devData;
}

} // namespace

// Persistent PVRSRV device data handed to the vendored heap so its memblocks can be
// mapped to the GPU (identity mapping) for the lifetime of the heap.
namespace {

PVRSRV_DEV_DATA g_gpuHeapDevData;
uint32_t g_gpuHeapDevDataValid = 0;

} // namespace

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

bool Driver::initialize(const DriverConfig &config)
{

	if (m_state != 0)
	{
		return true;
	}

	memset(&m_memory, 0, sizeof(m_memory));
	m_lastError = SGXL_ERROR_NONE;
	m_connection = 0;
	m_sceServicesHandle = 0u;
	m_deviceCookie = 0;
	m_clientProcess = 0;
	memset(m_clientInfo, 0, sizeof(m_clientInfo));
	m_hasClientInfo = 0;
	m_driverBlockUid = -1;
	m_driverBlockCpu = 0;
	m_driverBlockSize = 0;
	m_driverBlockRegistered = 0;
	m_paramBlockUid = -1;
	m_paramBlockCpu = 0;
	m_paramBlockSize = 0;
	m_paramBlockRegistered = 0;
	m_memBlockProcRef = 0;
	m_deviceMemContext = 0;
	m_heapCount = 0;
	m_renderContext = 0;
	m_transferContext = 0;
	m_transferQueueDirty = 0;
	m_visTestMemInfo = 0;
	memset(&m_vdmStream, 0, sizeof(m_vdmStream));
	memset(&m_mteStateData, 0, sizeof(m_mteStateData));
	memset(&m_pdsStaging, 0, sizeof(m_pdsStaging));
	memset(&m_usseStaging, 0, sizeof(m_usseStaging));
	m_pendingNotificationValid = 0;
	m_kickSerial = 0;
	m_kickCount = 0;
	m_streamSlot = 0;
	m_stateSlot = 0;
	m_nextTokenId = 1;
	m_lastTokenId = 0;
	m_inFlightCount = 0;
	memset(m_streamSlotToken, 0, sizeof(m_streamSlotToken));
	memset(m_stateSlotToken, 0, sizeof(m_stateSlotToken));
	memset(m_inFlight, 0, sizeof(m_inFlight));
	memset(m_gpuHeaps, 0, sizeof(m_gpuHeaps));
	memset(m_gpuHeapAllocations, 0, sizeof(m_gpuHeapAllocations));

	m_config = config;
	if (m_config.m_initialWidth == 0)
	{
		m_config.m_initialWidth = kg_defaultWidth;
	}
	if (m_config.m_initialHeight == 0)
	{
		m_config.m_initialHeight = kg_defaultHeight;
	}
	if (m_config.m_msaaMode > 2u)
	{
		SGXL_LOG_ERROR("sgxl::Driver: unsupported MSAA mode %u (valid: 0 none, 1 2x, 2 4x)",
			m_config.m_msaaMode);
		return reportFailure(SGXL_ERROR_UNSUPPORTED) != 0;
	}
	// Fine-grain tuning: 0 selects the safe default; sanitize again here so direct
	// DriverConfig users (and the legacy Library path) get identical bounds/alignment.
	{
		bool adjusted = false;
		const int32_t requestedParameterBuffer =
			m_config.m_parameterBufferSize <= 0x7FFFFFFFu
				? (int32_t)m_config.m_parameterBufferSize : -1;
		m_config.m_parameterBufferSize = tuning::sanitizeSize(requestedParameterBuffer,
			tuning::kParameterBufferSize, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl::Driver: parameter_buffer_size=%d invalid/unaligned; using %u",
				(int)requestedParameterBuffer, m_config.m_parameterBufferSize);
		}
		const int32_t requestedDriverMemory = m_config.m_driverMemorySize <= 0x7FFFFFFFu
			? (int32_t)m_config.m_driverMemorySize : -1;
		m_config.m_driverMemorySize = tuning::sanitizeSize(requestedDriverMemory,
			tuning::kDriverMemorySize, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl::Driver: driver_memory_size=%d invalid/unaligned; using %u",
				(int)requestedDriverMemory, m_config.m_driverMemorySize);
		}
		const int32_t requestedVdm = m_config.m_vdmStreamSize <= 0x7FFFFFFFu
			? (int32_t)m_config.m_vdmStreamSize : -1;
		m_config.m_vdmStreamSize = tuning::sanitizeSize(requestedVdm,
			tuning::kVdmStreamSize, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl::Driver: vdm_stream_size=%d invalid/unaligned; using %u",
				(int)requestedVdm, m_config.m_vdmStreamSize);
		}
		const int32_t requestedSplit = m_config.m_primitiveSplitThreshold <= 0x7FFFFFFFu
			? (int32_t)m_config.m_primitiveSplitThreshold : -1;
		m_config.m_primitiveSplitThreshold = tuning::sanitizeRange(requestedSplit,
			tuning::kPrimitiveSplitThreshold, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl::Driver: primitive_split_threshold=%d invalid; using %u",
				(int)requestedSplit, m_config.m_primitiveSplitThreshold);
		}
		const int32_t requestedMaxDraws = m_config.m_maxDrawCallsPerCore <= 0x7FFFFFFFu
			? (int32_t)m_config.m_maxDrawCallsPerCore : -1;
		m_config.m_maxDrawCallsPerCore = tuning::sanitizeRange(requestedMaxDraws,
			tuning::kMaxDrawCallsPerCore, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl::Driver: max_draw_calls_per_core=%d invalid; using %u",
				(int)requestedMaxDraws, m_config.m_maxDrawCallsPerCore);
		}
	}

	m_caps.m_width = m_config.m_initialWidth;
	m_caps.m_height = m_config.m_initialHeight;
	m_caps.m_maxTextureSize = 4096;
	m_caps.m_maxRenderTargets = 48; // hardware limit
	m_caps.m_supportsNpot = 1;
	m_caps.m_supportsDepth = 1;

	memset(&m_memOps, 0, sizeof(m_memOps));
	m_memOps.m_context = this;
	m_memOps.m_allocMemBlock = &Driver::opAllocMemBlock;
	m_memOps.m_allocMemBlockEx = &Driver::opAllocMemBlockEx;
	m_memOps.m_freeMemBlock = &Driver::opFreeMemBlock;
	m_memOps.m_registerMemBlock = &Driver::opRegisterMemBlock;
	m_memOps.m_unregisterMemBlock = &Driver::opUnregisterMemBlock;
	m_memOps.m_mapMemory = &Driver::opMapMemory;
	m_memOps.m_unmapMemory = &Driver::opUnmapMemory;
	m_memOps.m_allocDeviceMem = &Driver::opAllocDeviceMem;
	m_memOps.m_freeDeviceMem = &Driver::opFreeDeviceMem;
	m_memOps.m_allocSyncInfo = &Driver::opAllocSyncInfo;
	m_memOps.m_freeSyncInfo = &Driver::opFreeSyncInfo;

	SGXL_LOG_INFO("sgxl::Driver: starting validated bring-up (PB %u KiB, driver block %u KiB, "
		"VDM %u KiB, split %u, maxDrawsPerCore %u)",
		m_config.m_parameterBufferSize / 1024u, m_config.m_driverMemorySize / 1024u,
		m_config.m_vdmStreamSize / 1024u, m_config.m_primitiveSplitThreshold,
		m_config.m_maxDrawCallsPerCore);

	if (!connectServices() || !createMemblocks() || !createMemoryContext() ||
		!createContexts() || !allocateKickResources())
	{
		// reportFailure() already stored the code; unwind everything safely.
		releaseResources();
		SGXL_LOG_ERROR("sgxl::Driver: bring-up failed (last error %d)", m_lastError);
		return false;
	}

	m_state = 1;
	SGXL_LOG_INFO("sgxl::Driver: [stage 99] bring-up complete");
	logAddressMap();
	SGXL_LOG_INFO("sgxl::Driver: ready (memContext 0x%08X, renderContext 0x%08X, "
		"transferContext 0x%08X, %u heaps, block group 0x%08X)",
		m_deviceMemContext, m_renderContext, m_transferContext, m_heapCount,
		m_memBlockProcRef);
	return true;
}

void Driver::terminate()
{
	if (m_state == 0 && m_connection == 0)
	{
		return;
	}
	releaseResources();
	m_kickSubmitCpu = 0;
	m_kickSubmitSize = 0;
	m_state = 0;
	SGXL_LOG_INFO("sgxl::Driver: terminated");
}

uint32_t Driver::getUsseRegisterCount() const
{
	// Word 42 of the client-info record (0xA8) is the driver's USSE attribute-register
	// count; the kernel initializes SGX_DEV_DATA[NUM_USE_ATTRIBUTE_REGS] to 0x8C0 (2240).
	uint32_t count = (m_hasClientInfo != 0) ? m_clientInfo[42] : 0u;
	if (count < 0x100u || count > 0x4000u)
	{
		count = 2240u;
	}
	return count;
}

bool Driver::isInitialized() const
{
	return m_state != 0;
}

void Driver::waitIdle()
{
	finish();
}

// ---------------------------------------------------------------------------
// Initialization stages
// ---------------------------------------------------------------------------

bool Driver::connectServices()
{
	PVRSRV_ERROR error;
	PVRSRV_CONNECTION *connection = 0;
	PVRSRV_DEVICE_IDENTIFIER ids[PVRSRV_MAX_DEVICES];
	IMG_UINT32 count = PVRSRV_MAX_DEVICES;
	IMG_UINT32 i;
	IMG_UINT32 sgxIndex = 0xFFFFFFFFu;

	memset(ids, 0, sizeof(ids));
	if (!stageEnabled(1))
	{
		return false;
	}
	SGXL_LOG_INFO("sgxl::Driver: calling PVRSRVConnect(conn=0, flags=0)");
	error = PVRSRVConnect(&connection, 0);
	SGXL_LOG_INFO("sgxl::Driver: PVRSRVConnect rc=0x%08X conn=0x%08X",
		(uint32_t)error, (uint32_t)(size_t)connection);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: PVRSRVConnect failed 0x%08X", (uint32_t)error);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	m_connection = connection;
	m_sceServicesHandle = 0u;
	{
		// SceGpuEs4ForUser returns the SCE PVRSRV_CONNECTION layout: { GpuServices *services;
		// uint32 numDevices; ... } and GpuServices = { reserved, hServices }. Detect it
		// defensively (the header in hw_port uses IMG's layout, which is not the SCE ABI);
		// if it does not look like a mapped services pointer, keep the PVRSRVWaitSyncOp
		// fallback. Reading only the first two words of the connection is safe either way.
		const uint32_t conn0 = ((const uint32_t *)connection)[0];
		const uint32_t conn1 = ((const uint32_t *)connection)[1];
		if (conn0 >= 0x80000000u && conn0 < 0xF0000000u && conn1 <= 8u)
		{
			const uint32_t servicesHandle = ((const uint32_t *)(uintptr_t)conn0)[1];
			if (servicesHandle != 0u && servicesHandle != 0xFFFFFFFFu)
			{
				m_sceServicesHandle = servicesHandle;
				SGXL_LOG_INFO("sgxl::Driver: SCE services handle=0x%08X (GXM-style display wait)",
					m_sceServicesHandle);
			}
		}
		if (m_sceServicesHandle == 0u)
		{
			SGXL_LOG_WARN("sgxl::Driver: connection layout not recognised (0x%08X 0x%08X); "
				"display wait uses PVRSRVWaitSyncOp", conn0, conn1);
		}
	}

	// Retail libgxm queries misc info (request word 8 = GLOBALEVENTOBJECT_PRESENT)
	// immediately after connect, before enumerate/acquire. Kernel returns a zero
	// state-present mask; the call is a required precondition check.
	if (!stageEnabled(2))
	{
		return false;
	}
	{
		PVRSRV_MISC_INFO misc;
		memset(&misc, 0, sizeof(misc));
		misc.ui32StateRequest = 8;
		SGXL_LOG_INFO("sgxl::Driver: calling PVRSRVGetMiscInfo(req=8)");
		error = PVRSRVGetMiscInfo(connection, &misc);
		SGXL_LOG_INFO("sgxl::Driver: PVRSRVGetMiscInfo rc=0x%08X statePresent=0x%08X",
			(uint32_t)error, (uint32_t)misc.ui32StatePresent);
	}

	if (!stageEnabled(3))
	{
		return false;
	}
	SGXL_LOG_INFO("sgxl::Driver: calling PVRSRVEnumerateDevices");
	error = PVRSRVEnumerateDevices(connection, &count, ids);
	SGXL_LOG_INFO("sgxl::Driver: PVRSRVEnumerateDevices rc=0x%08X count=%u",
		(uint32_t)error, (uint32_t)count);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: PVRSRVEnumerateDevices failed 0x%08X",
			(uint32_t)error);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	if (count > PVRSRV_MAX_DEVICES)
	{
		count = PVRSRV_MAX_DEVICES;
	}
	for (i = 0; i < count; i++)
	{
		SGXL_LOG_DEBUG("sgxl::Driver: device %u type=%u class=%u index=%u", i,
			(uint32_t)ids[i].eDeviceType, (uint32_t)ids[i].eDeviceClass,
			(uint32_t)ids[i].ui32DeviceIndex);
		if (ids[i].eDeviceType == PVRSRV_DEVICE_TYPE_SGX)
		{
			sgxIndex = ids[i].ui32DeviceIndex;
		}
	}
	if (sgxIndex == 0xFFFFFFFFu)
	{
		SGXL_LOG_ERROR("sgxl::Driver: no PVRSRV_DEVICE_TYPE_SGX device");
		return reportFailure(SGXL_ERROR_UNSUPPORTED) != 0;
	}

	if (!stageEnabled(4))
	{
		return false;
	}
	{
		PVRSRV_DEV_DATA devData = makeDevData(m_connection, 0);
		SGXL_LOG_INFO("sgxl::Driver: calling PVRSRVAcquireDeviceData(index=%u)", sgxIndex);
		error = PVRSRVAcquireDeviceData(connection, sgxIndex, &devData,
			PVRSRV_DEVICE_TYPE_UNKNOWN);
		SGXL_LOG_INFO("sgxl::Driver: PVRSRVAcquireDeviceData rc=0x%08X hDevCookie=0x%08X",
			(uint32_t)error, (uint32_t)devData.hDevCookie);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_ERROR("sgxl::Driver: PVRSRVAcquireDeviceData failed 0x%08X",
				(uint32_t)error);
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
		m_deviceCookie = devData.hDevCookie;
	}

	if (!stageEnabled(5))
	{
		return false;
	}
	{
		PVRSRV_DEV_DATA devData = makeDevData(m_connection, m_deviceCookie);
		SGXL_LOG_INFO("sgxl::Driver: calling SGXGetClientInfo(conn=0x%08X cookie=0x%08X "
			"buf=0x%08X)", (uint32_t)(size_t)m_connection, m_deviceCookie,
			(uint32_t)(size_t)m_clientInfo);
		error = SGXGetClientInfo(&devData, (PVRSRV_SGX_CLIENT_INFO *)m_clientInfo);
		SGXL_LOG_INFO("sgxl::Driver: SGXGetClientInfo rc=0x%08X raw[0..3]=0x%08X/0x%08X/"
			"0x%08X/0x%08X", (uint32_t)error, m_clientInfo[0], m_clientInfo[1],
			m_clientInfo[2], m_clientInfo[3]);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_ERROR("sgxl::Driver: SGXGetClientInfo failed 0x%08X",
				(uint32_t)error);
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
		m_hasClientInfo = 1;
		// Real firmware user record: pvProcess @0, PVRSRV_MISC_INFO @4, asDevData[6].
		m_clientProcess = m_clientInfo[0];
	}
	SGXL_LOG_INFO("sgxl::Driver: connected (cookie 0x%08X, client process 0x%08X)",
		m_deviceCookie, m_clientProcess);
	{
		// Render surface sync object: PVRSRV sync-info handle used for every kick's
		// renderSync field, so the kernel orders one kick's PBE surface stores against
		// the next kick's TAG reads of the same colour surface (the gxm fragment sync
		// object equivalent).
		PVRSRV_DEV_DATA devData = makeDevData(m_connection, m_deviceCookie);
		for (uint32_t i = 0u; i < kg_displaySyncCount; i++)
		{
			m_displaySyncObjects[i] = sgxlAllocSyncObject(&devData);
			if (i == 0u && m_displaySyncObjects[0] != 0)
			{
				m_renderSurfaceSyncObject = m_displaySyncObjects[0];
				m_renderSurfaceSync = (uint32_t)(uintptr_t)m_displaySyncObjects[0];
			}
		}
		SGXL_LOG_INFO("sgxl::Driver: display sync infos 0x%08X 0x%08X 0x%08X",
			(uint32_t)(uintptr_t)m_displaySyncObjects[0],
			(uint32_t)(uintptr_t)m_displaySyncObjects[1],
			(uint32_t)(uintptr_t)m_displaySyncObjects[2]);
	}
	g_gpuHeapDevData = makeDevData(m_connection, m_deviceCookie);
	g_gpuHeapDevDataValid = 1;
	return true;
}

bool Driver::createDisplaySyncModObj(uint32_t *outModObj)
{
	if (outModObj == 0 || m_connection == 0)
	{
		return false;
	}
	uint32_t modObj = 0u;
	const PVRSRV_ERROR rc = PVRSRVCreateSyncInfoModObj(
		(PVRSRV_CONNECTION *)m_connection, &modObj);
	if (rc != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: PVRSRVCreateSyncInfoModObj rc=0x%08X", (uint32_t)rc);
		return false;
	}
	*outModObj = modObj;
	return true;
}

void Driver::destroyDisplaySyncModObj(uint32_t modObj)
{
	if (modObj != 0u && m_connection != 0)
	{
		(void)PVRSRVDestroySyncInfoModObj((PVRSRV_CONNECTION *)m_connection, modObj);
	}
}

bool Driver::queueDisplaySync(uint32_t modObj, uint32_t oldBufferIndex, uint32_t newBufferIndex)
{
	if (modObj == 0u || m_connection == 0 ||
		oldBufferIndex >= kg_displaySyncCount || newBufferIndex >= kg_displaySyncCount)
	{
		return false;
	}
	PVRSRV_OP_CLIENT_SYNC_INFO syncInfo;
	memset(&syncInfo, 0, sizeof(syncInfo));
	const uint32_t oldHandle = (uint32_t)(uintptr_t)m_displaySyncObjects[oldBufferIndex];
	const uint32_t newHandle = (uint32_t)(uintptr_t)m_displaySyncObjects[newBufferIndex];
	if (oldHandle == 0u || newHandle == 0u)
	{
		return false;
	}
	syncInfo.psInfoOld = (PVRSRV_CLIENT_SYNC_INFO *)(uintptr_t)oldHandle;
	syncInfo.psInfoNew = (PVRSRV_CLIENT_SYNC_INFO *)(uintptr_t)newHandle;
	const uint32_t count = (oldHandle == newHandle) ? 1u : 2u;
	const PVRSRV_ERROR rc = PVRSRVModifyPendingSyncOps(
		(PVRSRV_CONNECTION *)m_connection, modObj, &syncInfo, count,
		PVRSRV_MODIFYSYNCOPS_FLAGS_RO_INC, 0, 0);
	if (rc != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: PVRSRVModifyPendingSyncOps rc=0x%08X", (uint32_t)rc);
		return false;
	}
	return true;
}

static bool driverDisplayDebugEnabled()
{
	return runtime::ext().display_queue_debug != 0;
}

bool Driver::waitDisplaySync(uint32_t modObj)
{
	if (modObj == 0u)
	{
		return false;
	}
	if (m_sceServicesHandle != 0u)
	{
		// GXM's display queue wait (libgpu_es4 SceGpuEs4User_5C3A6DFE): ask the kernel
		// whether the mod object is already satisfied; if not, block on the process event
		// flag returned by the CHECK_SYNC_INFO_MOD_OBJ bridge. Unlike PVRSRVWaitSyncOp
		// this sleeps in the kernel instead of busy-waiting on CPU0 at priority 0x40.
		struct CheckIn { uint32_t bridgeFlags; uint32_t modObj; };
		struct CheckOut { int32_t result; uint32_t eventFlag; uint32_t pattern; };
		struct BridgePkg
		{
			uint32_t bridgeID;
			uint32_t size;
			void *paramIn;
			uint32_t inSize;
			void *paramOut;
			uint32_t outSize;
			uint32_t kernelServices;
		};
		CheckIn in;
		in.bridgeFlags = 0u;
		in.modObj = modObj;
		BridgePkg pkg;
		memset(&pkg, 0, sizeof(pkg));
		pkg.bridgeID = 0x1057u; // PVRSRV_BRIDGE_CHECK_SYNC_INFO_MOD_OBJ
		pkg.size = sizeof(pkg);
		pkg.paramIn = &in;
		pkg.inSize = sizeof(in);
		pkg.outSize = sizeof(CheckOut);
		pkg.kernelServices = m_sceServicesHandle;
		// Strict verify wait: never return success until CHECK reports the mod object satisfied.
		// The process wait event flag is shared by every sync-mod object; destroying old mod
		// objects during a resolution-switch queue recreation signals it with resource
		// pointers, and overlapping waitState patterns can leave bits set. A spurious wakeup
		// therefore only costs one loop iteration (CHECK still sees WOULD_BLOCK, then the next
		// wait blocks for a real signal): the code never trusts the event flag alone. This keeps two
		// bridge checks per pending frame (no per-wait clear), instead of three, to minimise
		// display-thread CPU0 contention with the render thread and CPU-load workers.
		auto dispatchCheck = [&](CheckOut &out, uint32_t pass) -> int
		{
			memset(&out, 0, sizeof(out));
			pkg.paramOut = &out;
			int ret = 0;
			uint32_t retries = 0u;
			while ((ret = PVRSRV_BridgeDispatchKM(pkg.bridgeID, &pkg)) == 0x18)
			{
				if (driverDisplayDebugEnabled() && retries < 8u)
				{
					SGXL_LOG_WARN("sgxl::Driver: DQ bridge retry %u modObj=%u pass=%u",
						(unsigned)retries, (unsigned)modObj, (unsigned)pass);
				}
				retries++;
				(void)sceKernelDelayThread(201u);
			}
			if (driverDisplayDebugEnabled())
			{
				SGXL_LOG_WARN("sgxl::Driver: DQ bridge modObj=%u pass=%u ret=%d "
					"result=0x%08X evf=%u pattern=0x%X", (unsigned)modObj, (unsigned)pass,
					ret, (unsigned)out.result, (unsigned)out.eventFlag,
					(unsigned)out.pattern);
			}
			return ret;
		};
		for (uint32_t attempt = 0u; attempt < 8u; attempt++)
		{
			CheckOut out;
			int ret = dispatchCheck(out, attempt);
			if (ret != 0)
			{
				static uint32_t s_dispatchErrors = 0u;
				if (s_dispatchErrors < 4u)
				{
					s_dispatchErrors++;
					SGXL_LOG_ERROR("sgxl::Driver: CHECK_SYNC_INFO_MOD_OBJ bridge dispatch "
						"failed ret=%d (modObj=%u)", ret, (unsigned)modObj);
				}
				return false;
			}
			if (out.result == 0)
			{
				return true;
			}
			if ((uint32_t)out.result != 0x804C0006u) // SCE_GPU_ERROR_WOULD_BLOCK
			{
				static uint32_t s_checkErrors = 0u;
				if (s_checkErrors < 4u)
				{
					s_checkErrors++;
					SGXL_LOG_ERROR("sgxl::Driver: CHECK_SYNC_INFO_MOD_OBJ result=0x%08X",
						(uint32_t)out.result);
				}
				// GXM's display thread treats a non-WOULD_BLOCK error as a wait failure
				// and retries the entry; do not fall through to PVRSRVWaitSyncOp on a
				// live bridge.
				return false;
			}
			if (driverDisplayDebugEnabled())
			{
				SGXL_LOG_WARN("sgxl::Driver: DQ event wait start evf=%u pattern=0x%X attempt=%u",
					(unsigned)out.eventFlag, (unsigned)out.pattern, (unsigned)attempt);
			}
			const int waitRc = sceKernelWaitEventFlag((SceUID)out.eventFlag,
				out.pattern, SCE_KERNEL_EVF_WAITMODE_OR | SCE_KERNEL_EVF_WAITMODE_CLEAR_PAT,
				0, 0);
			if (waitRc >= 0)
			{
				if (driverDisplayDebugEnabled())
				{
					SGXL_LOG_WARN("sgxl::Driver: DQ event wait done evf=%u rc=0x%08X",
						(unsigned)out.eventFlag, (unsigned)waitRc);
				}
				// Loop: verify with CHECK that the sync ops really are satisfied before
				// letting the caller flip/complete.
				continue;
			}
			if (driverDisplayDebugEnabled())
			{
				SGXL_LOG_WARN("sgxl::Driver: DQ event wait failed evf=%u rc=0x%08X",
					(unsigned)out.eventFlag, (unsigned)waitRc);
			}
			static uint32_t s_eventWaitErrors = 0u;
			if (s_eventWaitErrors < 4u)
			{
				s_eventWaitErrors++;
				SGXL_LOG_ERROR("sgxl::Driver: display sync event wait failed rc=0x%08X "
					"(evf=%u pattern=0x%X)", (uint32_t)waitRc, (unsigned)out.eventFlag,
					(unsigned)out.pattern);
			}
			return false;
		}
		SGXL_LOG_ERROR("sgxl::Driver: display sync wait still pending after retries (modObj=%u)",
			(unsigned)modObj);
		return false;
	}
	// Bridge path unavailable (services layout not recognised): fall back to the PVR wait.
	const IMG_INT rc = PVRSRVWaitSyncOp(modObj, 0);
	return rc == 0;
}

bool Driver::completeDisplaySync(uint32_t modObj)
{
	if (modObj == 0u || m_connection == 0)
	{
		return false;
	}
	const PVRSRV_ERROR rc = PVRSRVModifyCompleteSyncOps(
		(PVRSRV_CONNECTION *)m_connection, modObj);
	if (rc != PVRSRV_OK)
	{
		static uint32_t s_completeErrors = 0u;
		if (s_completeErrors < 8u)
		{
			s_completeErrors++;
			SGXL_LOG_WARN("sgxl::Driver: DQ complete modObj=%u rc=0x%08X",
				(unsigned)modObj, (uint32_t)rc);
		}
		return false;
	}
	return true;
}

bool Driver::createMemblocks()
{
	PVRSRV_DEV_DATA devData = makeDevData(m_connection, m_deviceCookie);
	PVRSRV_ERROR error;
	SceUID uid;
	void *base = 0;
	IMG_SID group = 0;
	IMG_SID requested;

	// 1) driver memory: NC LPDDR, retail GXM_DRIVER_MEMORY_SIZE = 1 MiB.
	if (!stageEnabled(6))
	{
		return false;
	}
	SGXL_LOG_INFO("sgxl::Driver: calling sceKernelAllocMemBlock(driver_nc type=0x%08X "
		"size=0x%08X)", U32(SCE_KERNEL_MEMBLOCK_TYPE_USER_NC_RW),
		m_config.m_driverMemorySize);
	uid = sceKernelAllocMemBlock("sgxl_driver_nc", SCE_KERNEL_MEMBLOCK_TYPE_USER_NC_RW,
		m_config.m_driverMemorySize, NULL);
	SGXL_LOG_INFO("sgxl::Driver: driver memblock uid=0x%08X", (uint32_t)uid);
	if (uid <= 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: driver memblock alloc failed 0x%08X", (uint32_t)uid);
		return reportFailure(SGXL_ERROR_OUT_OF_MEMORY) != 0;
	}
	m_driverBlockUid = (int32_t)uid;
	m_driverBlockSize = m_config.m_driverMemorySize;
	if (sceKernelGetMemBlockBase(uid, &base) < 0 || base == 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: driver memblock base failed");
		return reportFailure(SGXL_ERROR_OUT_OF_MEMORY) != 0;
	}
	m_driverBlockCpu = (uint32_t)(size_t)base;
	SGXL_LOG_INFO("sgxl::Driver: driver memblock cpu=0x%08X", m_driverBlockCpu);

	// 2) parameter buffer: CDRAM_RW, 4 MiB (retail gxm default).
	if (!stageEnabled(7))
	{
		return false;
	}
	SGXL_LOG_INFO("sgxl::Driver: calling sceKernelAllocMemBlock(param_cdram type=0x%08X "
		"size=0x%08X)", U32(SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW),
		m_config.m_parameterBufferSize);
	uid = sceKernelAllocMemBlock("sgxl_param_cdram", SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW,
		m_config.m_parameterBufferSize, NULL);
	SGXL_LOG_INFO("sgxl::Driver: parameter memblock uid=0x%08X", (uint32_t)uid);
	if (uid <= 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: parameter memblock alloc failed 0x%08X",
			(uint32_t)uid);
		return reportFailure(SGXL_ERROR_OUT_OF_MEMORY) != 0;
	}
	m_paramBlockUid = (int32_t)uid;
	m_paramBlockSize = m_config.m_parameterBufferSize;
	if (sceKernelGetMemBlockBase(uid, &base) < 0 || base == 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: parameter memblock base failed");
		return reportFailure(SGXL_ERROR_OUT_OF_MEMORY) != 0;
	}
	m_paramBlockCpu = (uint32_t)(size_t)base;
	SGXL_LOG_INFO("sgxl::Driver: parameter memblock cpu=0x%08X (256KiB aligned=%u)",
		m_paramBlockCpu, (m_paramBlockCpu % kg_cdramGranularity) == 0u ? 1u : 0u);
	if ((m_paramBlockCpu % kg_cdramGranularity) != 0u)
	{
		// Official rule: CDRAM size granularity is 256 KiB; base only needs 256 bytes
		// for display use, but the driver-side block is expected 256 KiB aligned.
		SGXL_LOG_WARN("sgxl::Driver: parameter block base 0x%08X is not 256 KiB aligned",
			m_paramBlockCpu);
	}

	// 3) register both through ONE shared in/out block group (retail libgxm).
	if (!stageEnabled(8))
	{
		return false;
	}
	group = 0;
	SGXL_LOG_INFO("sgxl::Driver: calling register(driver uid=0x%08X group_in=0)",
		(uint32_t)m_driverBlockUid);
	error = PVRSRVMapMemoryToGpuByUID(&devData, m_driverBlockUid, &group, IMG_FALSE);
	SGXL_LOG_INFO("sgxl::Driver: register(driver) rc=0x%08X group_out=0x%08X",
		(uint32_t)error, group);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: register driver memblock failed 0x%08X",
			(uint32_t)error);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	m_driverBlockRegistered = 1;
	m_memBlockProcRef = group;

	if (!stageEnabled(9))
	{
		return false;
	}
	requested = group;
	SGXL_LOG_INFO("sgxl::Driver: calling register(param uid=0x%08X group_in=0x%08X, "
		"restoreMapping=1)", (uint32_t)m_paramBlockUid, requested);
	error = PVRSRVMapMemoryToGpuByUID(&devData, m_paramBlockUid, &group, IMG_TRUE);
	SGXL_LOG_INFO("sgxl::Driver: register(param) rc=0x%08X group_out=0x%08X",
		(uint32_t)error, group);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: register parameter memblock failed 0x%08X",
			(uint32_t)error);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	m_paramBlockRegistered = 1;
	if (group != requested)
	{
		// Must be one group: kernel CreateRenderContext allocates CDRAM- and
		// LPDDR-attribute memory under this single group id (docs/recon/09).
		SGXL_LOG_ERROR("sgxl::Driver: memblock group mismatch 0x%08X != 0x%08X",
			group, requested);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	SGXL_LOG_INFO("sgxl::Driver: memblocks ready (shared group 0x%08X, driver cpu=0x%08X "
		"param cpu=0x%08X)", group, m_driverBlockCpu, m_paramBlockCpu);

	// NOTE: a private allocation group is not used on retail firmware: creating and
	// registering an extra block group before PVRSRVCreateDeviceMemContext makes the
	// firmware crash. General allocations therefore use the shared group and the backend
	// keeps its total allocation small enough to leave USSE code space free. The
	// SGXL_USE_PRIVATE_ALLOC_GROUP build option enables the block below.
#if defined(SGXL_USE_PRIVATE_ALLOC_GROUP)
	// 4) SECOND block group for general client allocations: a dedicated NC LPDDR
	// memblock registered on its own group. PVRSRVAllocDeviceMem allocations share the
	// registered memblock space of their block group, so keeping frame staging / kick
	// arena / buffer memory out of the shared group preserves it for USSE code and
	// notifications (USSE code allocations fail with OUT_OF_MEMORY once the general
	// arena consumes the shared block).
	m_allocBlockUid = -1;
	uid = sceKernelAllocMemBlock("sgxl_alloc_nc", SCE_KERNEL_MEMBLOCK_TYPE_USER_NC_RW,
		4u * 1024u * 1024u, NULL);
	SGXL_LOG_INFO("sgxl::Driver: alloc-group memblock uid=0x%08X size=0x%08X",
		(uint32_t)uid, 4u * 1024u * 1024u);
	if (uid > 0)
	{
		m_allocBlockUid = (int32_t)uid;
		m_allocBlockSize = 4u * 1024u * 1024u;
		base = 0;
		if (sceKernelGetMemBlockBase(uid, &base) == 0 && base != 0)
		{
			IMG_SID allocGroup = 0;
			error = PVRSRVMapMemoryToGpuByUID(&devData, uid, &allocGroup, IMG_TRUE);
			SGXL_LOG_INFO("sgxl::Driver: register(alloc group uid=0x%08X) rc=0x%08X "
				"group_out=0x%08X", (uint32_t)uid, (uint32_t)error, allocGroup);
			if (error == PVRSRV_OK && allocGroup != 0)
			{
				m_allocGroup = allocGroup;
				m_allocBlockRegistered = 1;
			}
		}
	}
	if (m_allocGroup == 0)
	{
		SGXL_LOG_WARN("sgxl::Driver: private allocation group unavailable; general "
			"allocations fall back to the shared group");
	}
#endif
	return true;
}

bool Driver::createMemoryContext()
{
	PVRSRV_DEV_DATA devData = makeDevData(m_connection, m_deviceCookie);
	PVRSRV_HEAP_INFO heaps[PVRSRV_MAX_CLIENT_HEAPS];
	DeviceHeapInfo infos[kHeapPurposeCount];
	PVRSRV_ERROR error;
	uint32_t heapCount = 0;
	uint32_t i;

	memset(heaps, 0, sizeof(heaps));
	memset(infos, 0, sizeof(infos));
	if (!stageEnabled(10))
	{
		return false;
	}
	SGXL_LOG_INFO("sgxl::Driver: calling PVRSRVCreateDeviceMemContext(conn=0x%08X "
		"cookie=0x%08X)", (uint32_t)(size_t)m_connection, m_deviceCookie);
	error = PVRSRVCreateDeviceMemContext(&devData, &m_deviceMemContext, &heapCount, heaps);
	SGXL_LOG_INFO("sgxl::Driver: PVRSRVCreateDeviceMemContext rc=0x%08X hDevMemContext=0x%08X "
		"heapCount=%u", (uint32_t)error, m_deviceMemContext, heapCount);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: PVRSRVCreateDeviceMemContext failed 0x%08X",
			(uint32_t)error);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	if (heapCount > PVRSRV_MAX_CLIENT_HEAPS)
	{
		heapCount = PVRSRV_MAX_CLIENT_HEAPS;
	}
	if (!stageEnabled(11))
	{
		return false;
	}
	for (i = 0; i < heapCount; i++)
	{
		infos[i].m_heapId = heaps[i].ui32HeapID;
		infos[i].m_index = HEAP_IDX(heaps[i].ui32HeapID);
		infos[i].m_handle = heaps[i].hDevMemHeap;
		infos[i].m_devBase = heaps[i].sDevVAddrBase.uiAddr;
		infos[i].m_size = heaps[i].ui32HeapByteSize;
		infos[i].m_attribs = heaps[i].ui32Attribs;
		infos[i].m_tileStride = heaps[i].ui32XTileStride;
		infos[i].m_present = 1;
		infos[i].m_purpose = infos[i].m_index;
		if (infos[i].m_heapId == 0x07000004u || infos[i].m_heapId == 0x07000005u ||
			infos[i].m_heapId == 0x07000012u || infos[i].m_heapId == 0x07000013u)
		{
			if (m_usseHeapHandleCount < 4u)
			{
				m_usseHeapHandles[m_usseHeapHandleCount++] = infos[i].m_handle;
			}
		}
		SGXL_LOG_INFO("sgxl::Driver: heap[%u] id=0x%08X idx=%u hDevMemHeap=0x%08X "
			"base=0x%08X size=0x%08X attribs=0x%08X", i, infos[i].m_heapId,
			infos[i].m_index, infos[i].m_handle, infos[i].m_devBase, infos[i].m_size,
			infos[i].m_attribs);
	}
	m_heapCount = heapCount;

	if (!stageEnabled(12))
	{
		return false;
	}
	SGXL_LOG_INFO("sgxl::Driver: calling DeviceMemory::initialize (%u heaps)",
		heapCount);
	if (!m_memory.initialize(m_memOps, infos, heapCount))
	{
		SGXL_LOG_ERROR("sgxl::Driver: DeviceMemory heap table rejected");
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	SGXL_LOG_INFO("sgxl::Driver: DeviceMemory initialized (%u address ranges mapped)",
		m_memory.getAddressRangeCount());

	if (!stageEnabled(13))
	{
		return false;
	}
	// CDRAM identity mapping (display/RT colour surfaces) needs the PSP2 CDRAM heap
	// (id 0x0700000f, index 15) in the context table (docs/recon/09 section 3).
	SGXL_LOG_INFO("sgxl::Driver: CDRAM identity-map heap(15) present=%u",
		m_memory.hasHeap(15));
	if (!m_memory.hasHeap(15))
	{
		SGXL_LOG_WARN("sgxl::Driver: heap 0x0700000f (CDRAM identity-map heap) missing; "
			"user-surface GPU mapping may fail");
	}
	SGXL_LOG_INFO("sgxl::Driver: device memory context 0x%08X with %u heaps",
		m_deviceMemContext, heapCount);
	return true;
}

// ---------------------------------------------------------------------------------------------
// CPU / DMA / PTLA memory-path selector. Thresholds and the decision table follow
// docs/design/MEMORY_COPY_STRATEGY.md (PS TV, sizes 4 KiB..16 MiB):
//   * CPU read bandwidth on uncached main/CDRAM is ~70-110 MB/s, so CPU copies lose beyond
//     ~32 KiB; CPU memset is much faster (~630-870 MB/s) and only loses to DMA above ~32 KiB.
//   * DMA has ~45 us fixed latency and saturates at 0.47-1.9 GB/s depending on kinds.
//   * PTLA has a ~190 us fixed submission cost and only wins for large cross UNCACHED<->CDRAM
//     copies (>=256 KiB); it also requires GPU-visible addresses and 4-byte aligned rectangles.
// Cached memory uses the CPU except for the bands where DMA is faster (see copyHostMemory).
// ---------------------------------------------------------------------------------------------

namespace {

enum class CopyPath
{
	kPathAuto = 0,
	kPathCpu = 1,
	kPathDma = 2,
	kPathPtla = 3
};

const uint32_t kg_dmaCopyThresholdBytes = 32u * 1024u;
const uint32_t kg_dmaFillThresholdBytes = 32u * 1024u;
// Cached-memory thresholds (docs/design/MEMORY_COPY_STRATEGY.md):
// DMA+cache-sync beats a direct CPU copy only when the DESTINATION is cached (NC/CDRAM ->
// CACHED: ~300-860 MB/s vs ~80-124 MB/s for the CPU copy) and for cached sources into CDRAM
// in the mid-size band (64 KiB..4 MiB: DMA ~670-870 MB/s vs CPU ~205-250 MB/s). Below 64 KiB
// the per-transfer cost dominates, and a cached SOURCE into NC or into CDRAM above 4 MiB is
// faster with a direct CPU copy (~320-330 MB/s cached->NC, ~235 MB/s cached->CDRAM at 16 MiB).
const uint32_t kg_dmaCachedDestinationThresholdBytes = 64u * 1024u;
const uint32_t kg_dmaCachedSourceCdramMaxBytes = 4u * 1024u * 1024u;
const uint32_t kg_ptlaCopyThresholdBytes = 256u * 1024u;

CopyPath forcedCopyPath()
{
	// SgxlOptionsExt::force_copy_path: 0 = automatic, 1 = CPU, 2 = DMA, 3 = PTLA.
	const int32_t mode = runtime::ext().force_copy_path;
	if (mode == 1) { return CopyPath::kPathCpu; }
	if (mode == 2) { return CopyPath::kPathDma; }
	if (mode == 3) { return CopyPath::kPathPtla; }
	return CopyPath::kPathAuto;
}

bool isGpuVisibleKind(uint32_t kind)
{
	return kind == (uint32_t)Driver::kMemoryUncached || kind == (uint32_t)Driver::kMemoryCdram;
}

bool isCrossKind(uint32_t srcKind, uint32_t dstKind)
{
	return (srcKind == (uint32_t)Driver::kMemoryUncached &&
			dstKind == (uint32_t)Driver::kMemoryCdram) ||
		(srcKind == (uint32_t)Driver::kMemoryCdram &&
			dstKind == (uint32_t)Driver::kMemoryUncached);
}

} // namespace

void Driver::copyHostMemory(void *destination, const void *source, uint32_t bytes,
	MemoryKind sourceKind, MemoryKind destinationKind, uint32_t sourceGpuAddress,
	uint32_t destinationGpuAddress)
{
	if (destination == 0 || source == 0 || bytes == 0u)
	{
		return;
	}
	const CopyPath forced = forcedCopyPath();
	static uint32_t s_copyLogs = 0u;
	auto logChoice = [&](const char *pathName)
	{
		if (s_copyLogs < 8u)
		{
			s_copyLogs++;
			SGXL_LOG_INFO("sgxl::Driver: host copy path=%s bytes=%u srcKind=%d dstKind=%d",
				pathName, bytes, (int32_t)sourceKind, (int32_t)destinationKind);
		}
	};
	const bool gpuAddresses = sourceGpuAddress != 0u && destinationGpuAddress != 0u;
	const bool aligned = ((bytes & 3u) == 0u) && (((uintptr_t)source & 3u) == 0u) &&
		(((uintptr_t)destination & 3u) == 0u);
	if (forced != CopyPath::kPathCpu && forced != CopyPath::kPathDma &&
		isGpuVisibleKind((uint32_t)sourceKind) &&
		isGpuVisibleKind((uint32_t)destinationKind) &&
		isCrossKind((uint32_t)sourceKind, (uint32_t)destinationKind) &&
		bytes >= kg_ptlaCopyThresholdBytes && gpuAddresses &&
		((bytes % (1024u * 4u)) == 0u))
	{
		const uint32_t width = 1024u;
		const uint32_t height = bytes / (width * 4u);
		if (submitPtlaCopy(sourceGpuAddress, width * 4u, 0, 0, destinationGpuAddress,
			width * 4u, 0, 0, (int32_t)width, (int32_t)height))
		{
			logChoice("PTLA");
			return;
		}
	}
	// Cached-memory rules (docs/design/MEMORY_COPY_STRATEGY.md): the DMA
	// engine synchronises CPU caches internally when it detects cached memory, so cached
	// transfers are CORRECT through DMA, but they are much slower than a direct CPU copy when
	// the source is cached (reads go through the cache). Use:
	//  - destination cached, source not cached: DMA (2-4x faster than the CPU copy);
	//  - source cached, destination CDRAM: DMA only in the 64 KiB..4 MiB band (DMA 2-4x faster
	//    there; at 16 MiB the CPU copy wins and for NC destinations the CPU copy is at least as
	//    fast) ;
	//  - everything else involving cached memory: CPU memcpy/memset (direct copy is faster).
	const bool sourceCached = sourceKind == MemoryKind::kMemoryCached;
	const bool destinationCached = destinationKind == MemoryKind::kMemoryCached;
	if (forced != CopyPath::kPathCpu && forced != CopyPath::kPathPtla && destinationCached &&
		!sourceCached && bytes >= kg_dmaCachedDestinationThresholdBytes && aligned)
	{
		sceDmacMemcpy(destination, const_cast<void *>(source), bytes);
		logChoice("DMA");
		return;
	}
	if (forced != CopyPath::kPathCpu && forced != CopyPath::kPathPtla && sourceCached &&
		destinationKind == MemoryKind::kMemoryCdram &&
		bytes >= kg_dmaCachedDestinationThresholdBytes &&
		bytes <= kg_dmaCachedSourceCdramMaxBytes && aligned)
	{
		sceDmacMemcpy(destination, const_cast<void *>(source), bytes);
		logChoice("DMA");
		return;
	}
	if (forced != CopyPath::kPathCpu && forced != CopyPath::kPathPtla &&
		!sourceCached && !destinationCached &&
		isGpuVisibleKind((uint32_t)sourceKind) &&
		isGpuVisibleKind((uint32_t)destinationKind) &&
		bytes >= kg_dmaCopyThresholdBytes && aligned)
	{
		sceDmacMemcpy(destination, const_cast<void *>(source), bytes);
		logChoice("DMA");
		return;
	}
	memcpy(destination, source, bytes);
	logChoice("CPU");
}

void Driver::fillHostMemory(void *destination, uint32_t bytes, uint8_t value,
	MemoryKind destinationKind, uint32_t destinationGpuAddress)
{
	(void)destinationGpuAddress;
	if (destination == 0 || bytes == 0u)
	{
		return;
	}
	const CopyPath forced = forcedCopyPath();
	if (forced != CopyPath::kPathCpu && forced != CopyPath::kPathPtla &&
		isGpuVisibleKind((uint32_t)destinationKind) &&
		bytes >= kg_dmaFillThresholdBytes && ((bytes & 3u) == 0u))
	{
		sceDmacMemset(destination, value, bytes);
		return;
	}
	memset(destination, value, bytes);
}

bool Driver::submitTransferControlStream(const uint32_t *commands, uint32_t commandCount)
{
	if (m_connection == 0 || m_transferContext == 0 || commands == 0 || commandCount == 0)
	{
		return false;
	}
	PVRSRV_DEV_DATA devData = makeDevData(m_connection, m_deviceCookie);
	PVRSRV_ERROR error = SGXTransferControlStream((IMG_UINT32 *)commands, commandCount,
		&devData, (IMG_HANDLE)(size_t)m_transferContext, IMG_NULL, IMG_FALSE, IMG_FALSE,
		IMG_NULL);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: SGXTransferControlStream rc=0x%08X", (uint32_t)error);
		return false;
	}
	error = SGXWaitTransfer(&devData, (IMG_HANDLE)(size_t)m_transferContext);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: SGXWaitTransfer rc=0x%08X", (uint32_t)error);
		return false;
	}
	// PTLA touched GPU resources: the next 3D kick synchronises with the transfer queue.
	m_transferQueueDirty = 1u;
	return true;
}

// PTLA colour fill of a strided A8B8G8R8 surface. Control word layout follows PVR's
// sgxtransfer_2d.c GeneratePTLAControlStream_Fill (see ref/PVR_PSP2).
bool Driver::submitPtlaFill(uint32_t destinationGpuAddress, uint32_t strideBytes,
	uint32_t colour, int32_t x, int32_t y, int32_t width, int32_t height)
{
	if (destinationGpuAddress == 0 || width <= 0 || height <= 0)
	{
		return false;
	}
	const uint32_t surfaceFormat =
		((uint32_t)EURASIA_PTLA_FORMAT_8888ARGB << EURASIA_PTLA_SURF_FORMAT_SHIFT) &
		EURASIA_PTLA_SURF_FORMAT_MASK;
	const uint32_t surfaceStride = strideBytes & EURASIA_PTLA_SURF_STRIDE_MASK;
	const uint32_t surfaceLayout = (uint32_t)EURASIA_PTLA_SURF_LAYOUT_STRIDED <<
		EURASIA_PTLA_SURF_LAYOUT_SHIFT;

	uint32_t commands[8];
	uint32_t count = 0;
	// Destination surface header (layout + format + stride) and base address.
	commands[count++] = EURASIA_PTLA_DST_SURF_BH | surfaceFormat | surfaceLayout | surfaceStride;
	commands[count++] = destinationGpuAddress;
	// Hardware requires a dummy strided "source" surface command even for a fill.
	commands[count++] = EURASIA_PTLA_SRC_SURF_BH | surfaceFormat | surfaceLayout | surfaceStride;
	commands[count++] = destinationGpuAddress;
	// Blit command: fill enable + fill colour + destination rectangle (kicks the PTLA).
	commands[count++] = EURASIA_PTLA_BLIT_BH | EURASIA_PTLA_FILL_ENABLE;
	commands[count++] = colour;
	commands[count++] = ((uint32_t)y & EURASIA_PTLA_DST_YSTART_MASK) |
		(((uint32_t)x << EURASIA_PTLA_DST_XSTART_SHIFT) & EURASIA_PTLA_DST_XSTART_MASK);
	commands[count++] = ((uint32_t)height & EURASIA_PTLA_DST_YSIZE_MASK) |
		(((uint32_t)width << EURASIA_PTLA_DST_XSIZE_SHIFT) & EURASIA_PTLA_DST_XSIZE_MASK);
	const bool ok = submitTransferControlStream(commands, count);
	static uint32_t s_ptlaFillLogs = 0u;
	if (s_ptlaFillLogs < 8u)
	{
		SGXL_LOG_INFO("sgxl::Driver: PTLA fill dst=0x%08X stride=%u colour=0x%08X rect=%d,%d "
			"%dx%d ok=%u", destinationGpuAddress, strideBytes, colour, x, y, width, height,
			ok ? 1u : 0u);
		s_ptlaFillLogs++;
	}
	return ok;
}

// PTLA 1:1 same-format copy of a strided A8B8G8R8 rectangle (9 control words; no scaling,
// rotation or colour key). Layout per ref/PVR_PSP2 sgxtransfer_2d.c GeneratePTLAControlStream
// and ref/vita_re libgxm_es4/transfer.c.
bool Driver::submitPtlaCopy(uint32_t sourceGpuAddress, uint32_t sourceStrideBytes,
	int32_t sourceX, int32_t sourceY, uint32_t destinationGpuAddress,
	uint32_t destinationStrideBytes, int32_t destinationX, int32_t destinationY,
	int32_t width, int32_t height)
{
	if (sourceGpuAddress == 0 || destinationGpuAddress == 0 || width <= 0 || height <= 0)
	{
		return false;
	}
	if (((sourceX + width) > 0x1FFF) || ((sourceY + height) > 0x1FFF) ||
		((destinationX + width) > 0x1FFF) || ((destinationY + height) > 0x1FFF))
	{
		SGXL_LOG_ERROR("sgxl::Driver: PTLA copy rect exceeds the 13-bit coordinate range");
		return false;
	}
	const uint32_t formatField =
		((uint32_t)EURASIA_PTLA_FORMAT_8888ARGB << EURASIA_PTLA_SURF_FORMAT_SHIFT) &
		EURASIA_PTLA_SURF_FORMAT_MASK;
	const uint32_t layoutField = (uint32_t)EURASIA_PTLA_SURF_LAYOUT_STRIDED <<
		EURASIA_PTLA_SURF_LAYOUT_SHIFT;
	const uint32_t sizeWord = (((uint32_t)width << EURASIA_PTLA_DST_XSIZE_SHIFT) &
		EURASIA_PTLA_DST_XSIZE_MASK) | ((uint32_t)height & EURASIA_PTLA_DST_YSIZE_MASK);

	uint32_t commands[9];
	uint32_t count = 0;
	// Source surface header + base, then the source offset/size pair.
	commands[count++] = EURASIA_PTLA_SRC_SURF_BH | formatField | layoutField |
		(sourceStrideBytes & EURASIA_PTLA_SURF_STRIDE_MASK);
	commands[count++] = sourceGpuAddress;
	commands[count++] = EURASIA_PTLA_SRCOFF_BH |
		(((uint32_t)sourceX << EURASIA_PTLA_DST_XSTART_SHIFT) & EURASIA_PTLA_DST_XSTART_MASK) |
		((uint32_t)sourceY & EURASIA_PTLA_DST_YSTART_MASK);
	commands[count++] = sizeWord;
	// Destination surface header + base, then blit control and destination rectangle.
	commands[count++] = EURASIA_PTLA_DST_SURF_BH | formatField | layoutField |
		(destinationStrideBytes & EURASIA_PTLA_SURF_STRIDE_MASK);
	commands[count++] = destinationGpuAddress;
	commands[count++] = EURASIA_PTLA_BLIT_BH;
	commands[count++] = (((uint32_t)destinationX << EURASIA_PTLA_DST_XSTART_SHIFT) &
		EURASIA_PTLA_DST_XSTART_MASK) | ((uint32_t)destinationY & EURASIA_PTLA_DST_YSTART_MASK);
	commands[count++] = sizeWord;

	const bool ok = submitTransferControlStream(commands, count);
	static uint32_t s_ptlaCopyLogs = 0u;
	if (s_ptlaCopyLogs < 8u)
	{
		SGXL_LOG_INFO("sgxl::Driver: PTLA copy src=0x%08X dst=0x%08X rect=%d,%d->%d,%d "
			"%dx%d ok=%u", sourceGpuAddress, destinationGpuAddress, sourceX, sourceY,
			destinationX, destinationY, width, height, ok ? 1u : 0u);
		s_ptlaCopyLogs++;
	}
	return ok;
}

// PTLA scaled blit of a strided A8B8G8R8 rectangle (10/11 control words). Layout follows
// PVR's GeneratePTLAControlStream: for an upscale the stream carries a
// EURASIA_PTLA_CTRL_UPSCALE command + 4.6 alpha pair before the blit word; a 0.5x downscale
// only sets EURASIA_PTLA_DOWNSCALE_ENABLE on the blit word. Scaling requires both axes to
// scale in the same direction (PVR's restriction) and a downscale factor of at most 2.
bool Driver::submitPtlaBlit(uint32_t sourceGpuAddress, uint32_t sourceStrideBytes,
	int32_t sourceX, int32_t sourceY, int32_t sourceWidth, int32_t sourceHeight,
	uint32_t destinationGpuAddress, uint32_t destinationStrideBytes,
	int32_t destinationX, int32_t destinationY, int32_t destinationWidth,
	int32_t destinationHeight)
{
	if (sourceGpuAddress == 0 || destinationGpuAddress == 0 || sourceWidth <= 0 ||
		sourceHeight <= 0 || destinationWidth <= 0 || destinationHeight <= 0)
	{
		return false;
	}
	if (((sourceX + sourceWidth) > 0x1FFF) || ((sourceY + sourceHeight) > 0x1FFF) ||
		((destinationX + destinationWidth) > 0x1FFF) ||
		((destinationY + destinationHeight) > 0x1FFF))
	{
		SGXL_LOG_ERROR("sgxl::Driver: PTLA blit rect exceeds the 13-bit coordinate range");
		return false;
	}
	const bool upscale = destinationWidth > sourceWidth && destinationHeight > sourceHeight;
	const bool downscale = destinationWidth < sourceWidth && destinationHeight < sourceHeight;
	const bool sameSize = destinationWidth == sourceWidth && destinationHeight == sourceHeight;
	if (!upscale && !downscale && !sameSize)
	{
		SGXL_LOG_WARN("sgxl::Driver: PTLA blit needs both axes to scale in the same "
			"direction (%dx%d -> %dx%d)", sourceWidth, sourceHeight, destinationWidth,
			destinationHeight);
		return false;
	}
	uint32_t blitControl = EURASIA_PTLA_BLIT_BH;
	uint32_t upscaleAlpha = 0u;
	if (upscale)
	{
		blitControl |= EURASIA_PTLA_UPSCALE_ENABLE;
		// 4.6 alpha = src/dst per axis (PVR GetUpscaleAlpha: (SrcSize * 1024) / DestSize).
		upscaleAlpha = (((uint32_t)((sourceHeight * 1024) / destinationHeight)) & 0x3FFu) |
			((((uint32_t)((sourceWidth * 1024) / destinationWidth)) & 0x3FFu) << 10);
	}
	else if (downscale)
	{
		if (((sourceWidth + 1) >> 1) > destinationWidth ||
			((sourceHeight + 1) >> 1) > destinationHeight)
		{
			SGXL_LOG_WARN("sgxl::Driver: PTLA box filter cannot downscale by more than 0.5");
			return false;
		}
		blitControl |= EURASIA_PTLA_DOWNSCALE_ENABLE;
	}
	const uint32_t formatField =
		((uint32_t)EURASIA_PTLA_FORMAT_8888ARGB << EURASIA_PTLA_SURF_FORMAT_SHIFT) &
		EURASIA_PTLA_SURF_FORMAT_MASK;
	const uint32_t layoutField = (uint32_t)EURASIA_PTLA_SURF_LAYOUT_STRIDED <<
		EURASIA_PTLA_SURF_LAYOUT_SHIFT;
	const uint32_t sourceSizeWord =
		(((uint32_t)sourceWidth << EURASIA_PTLA_DST_XSIZE_SHIFT) &
			EURASIA_PTLA_DST_XSIZE_MASK) | ((uint32_t)sourceHeight & EURASIA_PTLA_DST_YSIZE_MASK);
	const uint32_t destinationSizeWord =
		(((uint32_t)destinationWidth << EURASIA_PTLA_DST_XSIZE_SHIFT) &
			EURASIA_PTLA_DST_XSIZE_MASK) |
		((uint32_t)destinationHeight & EURASIA_PTLA_DST_YSIZE_MASK);

	uint32_t commands[11];
	uint32_t count = 0;
	commands[count++] = EURASIA_PTLA_SRC_SURF_BH | formatField | layoutField |
		(sourceStrideBytes & EURASIA_PTLA_SURF_STRIDE_MASK);
	commands[count++] = sourceGpuAddress;
	commands[count++] = EURASIA_PTLA_SRCOFF_BH |
		(((uint32_t)sourceX << EURASIA_PTLA_DST_XSTART_SHIFT) & EURASIA_PTLA_DST_XSTART_MASK) |
		((uint32_t)sourceY & EURASIA_PTLA_DST_YSTART_MASK);
	commands[count++] = sourceSizeWord;
	// The PTLA scaling control command must precede the destination surface section
	// (PVR's GeneratePTLAControlStream emits it before the dest surface header).
	if (upscale)
	{
		commands[count++] = EURASIA_PTLA_CTRL_BH | EURASIA_PTLA_CTRL_UPSCALE;
		commands[count++] = upscaleAlpha;
	}
	commands[count++] = EURASIA_PTLA_DST_SURF_BH | formatField | layoutField |
		(destinationStrideBytes & EURASIA_PTLA_SURF_STRIDE_MASK);
	commands[count++] = destinationGpuAddress;
	commands[count++] = blitControl;
	commands[count++] = (((uint32_t)destinationX << EURASIA_PTLA_DST_XSTART_SHIFT) &
		EURASIA_PTLA_DST_XSTART_MASK) |
		((uint32_t)destinationY & EURASIA_PTLA_DST_YSTART_MASK);
	commands[count++] = destinationSizeWord;

	const bool ok = submitTransferControlStream(commands, count);
	static uint32_t s_ptlaBlitLogs = 0u;
	if (s_ptlaBlitLogs < 8u)
	{
		s_ptlaBlitLogs++;
		SGXL_LOG_INFO("sgxl::Driver: PTLA blit src=0x%08X dst=0x%08X %dx%d->%dx%d "
			"upscale=%u downscale=%u ok=%u", sourceGpuAddress, destinationGpuAddress,
			sourceWidth, sourceHeight, destinationWidth, destinationHeight,
			upscale ? 1u : 0u, downscale ? 1u : 0u, ok ? 1u : 0u);
	}
	return ok;
}

bool Driver::submitPtlaFormatCopy(uint32_t sourceGpuAddress, uint32_t sourceStrideBytes,
	uint32_t sourcePixelFormat, uint32_t destinationGpuAddress,
	uint32_t destinationStrideBytes, uint32_t destinationPixelFormat, int32_t width,
	int32_t height)
{
	if (sourceGpuAddress == 0u || destinationGpuAddress == 0u || width <= 0 || height <= 0 ||
		width > 0x1FFF || height > 0x1FFF || sourcePixelFormat > EURASIA_PTLA_FORMAT_MAX ||
		destinationPixelFormat > EURASIA_PTLA_FORMAT_MAX)
	{
		return false;
	}
	const uint32_t sourceFormatField =
		((sourcePixelFormat << EURASIA_PTLA_SURF_FORMAT_SHIFT) & EURASIA_PTLA_SURF_FORMAT_MASK);
	const uint32_t destinationFormatField =
		((destinationPixelFormat << EURASIA_PTLA_SURF_FORMAT_SHIFT) &
			EURASIA_PTLA_SURF_FORMAT_MASK);
	const uint32_t layoutField = (uint32_t)EURASIA_PTLA_SURF_LAYOUT_STRIDED <<
		EURASIA_PTLA_SURF_LAYOUT_SHIFT;
	const uint32_t sizeWord = (((uint32_t)width << EURASIA_PTLA_DST_XSIZE_SHIFT) &
		EURASIA_PTLA_DST_XSIZE_MASK) | ((uint32_t)height & EURASIA_PTLA_DST_YSIZE_MASK);
	uint32_t commands[9];
	uint32_t count = 0;
	commands[count++] = EURASIA_PTLA_SRC_SURF_BH | sourceFormatField | layoutField |
		(sourceStrideBytes & EURASIA_PTLA_SURF_STRIDE_MASK);
	commands[count++] = sourceGpuAddress;
	commands[count++] = EURASIA_PTLA_SRCOFF_BH;
	commands[count++] = sizeWord;
	commands[count++] = EURASIA_PTLA_DST_SURF_BH | destinationFormatField | layoutField |
		(destinationStrideBytes & EURASIA_PTLA_SURF_STRIDE_MASK);
	commands[count++] = destinationGpuAddress;
	commands[count++] = EURASIA_PTLA_BLIT_BH;
	commands[count++] = 0u; // destination rectangle at 0,0
	commands[count++] = sizeWord;
	const bool ok = submitTransferControlStream(commands, count);
	static uint32_t s_ptlaFormatCopyLogs = 0u;
	if (s_ptlaFormatCopyLogs < 8u)
	{
		s_ptlaFormatCopyLogs++;
		SGXL_LOG_INFO("sgxl::Driver: PTLA format copy src=0x%08X(fmt %u, stride %u) "
			"dst=0x%08X(fmt %u, stride %u) %dx%d ok=%u", sourceGpuAddress,
			sourcePixelFormat, sourceStrideBytes, destinationGpuAddress,
			destinationPixelFormat, destinationStrideBytes, width, height, ok ? 1u : 0u);
	}
	return ok;
}

bool Driver::generateMipmaps2D(uint32_t baseGpuAddress, const uint32_t *levelOffsets,
	const uint32_t *levelPitches, const uint32_t *levelWidths,
	const uint32_t *levelHeights, uint32_t levelCount)
{
	if (baseGpuAddress == 0u || levelOffsets == 0 || levelPitches == 0 ||
		levelWidths == 0 || levelHeights == 0 || levelCount <= 1u || levelCount > 13u)
	{
		return false;
	}
	for (uint32_t level = 1u; level < levelCount; level++)
	{
		const uint32_t sourceAddress = baseGpuAddress + levelOffsets[level - 1u];
		const uint32_t destinationAddress = baseGpuAddress + levelOffsets[level];
		// The PTLA box filter downscales by exactly 0.5 per axis per blit; per-level pitches
		// come from the backend so padded (32-byte aligned) levels are addressed correctly.
		if (!submitPtlaBlit(sourceAddress, levelPitches[level - 1u], 0, 0,
			(int32_t)levelWidths[level - 1u], (int32_t)levelHeights[level - 1u],
			destinationAddress, levelPitches[level], 0, 0,
			(int32_t)levelWidths[level], (int32_t)levelHeights[level]))
		{
			SGXL_LOG_WARN("sgxl::Driver: 2D mip generation failed at level %u (%ux%u)",
				level, levelWidths[level - 1u], levelHeights[level - 1u]);
			return false;
		}
	}
	static uint32_t s_mipgenLogs = 0u;
	if (s_mipgenLogs < 6u)
	{
		s_mipgenLogs++;
		SGXL_LOG_INFO("sgxl::Driver: 2D mip generation base=0x%08X %ux%u levels=%u",
			baseGpuAddress, levelWidths[0], levelHeights[0], levelCount);
	}
	return true;
}
bool Driver::createContexts()
{
	PVRSRV_DEV_DATA devData = makeDevData(m_connection, m_deviceCookie);
	SGX_CREATERENDERCONTEXT renderContext;
	SGX_TRANSFERCONTEXTCREATE transferContext;
	PVRSRV_CLIENT_MEM_INFO *visTestMemInfo = 0;
	PVRSRV_ERROR error;

	// Retail render-context parameters (recon 08/09).
	memset(&renderContext, 0, sizeof(renderContext));
	renderContext.ui32Flags = SGX_CREATERCTXTFLAGS_CDRAMPB |
		SGX_CREATERCTXTFLAGS_PERCONTEXT_SYNC_INFO;
	renderContext.hDevCookie = m_deviceCookie;
	renderContext.hDevMemContext = m_deviceMemContext;
	renderContext.ui32PBSize = m_paramBlockSize - kg_pbReserve;
	renderContext.ui32PBSizeLimit = renderContext.ui32PBSize;
	renderContext.ui32VisTestResultBufferSize = 0;
	renderContext.ui32MaxSACount = kg_maxSACount;
	renderContext.hMemBlockProcRef = m_memBlockProcRef;
	renderContext.bPerContextPB = IMG_TRUE;

	if (!stageEnabled(14))
	{
		return false;
	}
	SGXL_LOG_INFO("sgxl::Driver: devData{psConnection=0x%08X hDevCookie=0x%08X} "
		"(acquired cookie=0x%08X)", (uint32_t)(size_t)m_connection, m_deviceCookie,
		m_deviceCookie);
	SGXL_LOG_INFO("sgxl::Driver: calling SGXCreateRenderContext(flags=0x%08X cookie=0x%08X "
		"memCtx=0x%08X PBSize=0x%08X limit=0x%08X visTest=%u maxSA=0x%08X group=0x%08X "
		"perContextPB=%u)", renderContext.ui32Flags, U32(renderContext.hDevCookie),
		U32(renderContext.hDevMemContext), U32(renderContext.ui32PBSize),
		U32(renderContext.ui32PBSizeLimit),
		U32(renderContext.ui32VisTestResultBufferSize),
		U32(renderContext.ui32MaxSACount), U32(renderContext.hMemBlockProcRef),
		U32(renderContext.bPerContextPB));
	{
		IMG_HANDLE hRenderContext = 0;
		error = SGXCreateRenderContext(&devData, &renderContext, &hRenderContext,
			&visTestMemInfo);
		SGXL_LOG_INFO("sgxl::Driver: SGXCreateRenderContext rc=0x%08X hRenderContext=0x%08X "
			"visTestMemInfo=0x%08X", (uint32_t)error, (uint32_t)(size_t)hRenderContext,
			(uint32_t)(size_t)visTestMemInfo);
		if (error == PVRSRV_OK)
		{
			m_renderContext = (uint32_t)(size_t)hRenderContext;
		}
	}
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: SGXCreateRenderContext failed 0x%08X",
			(uint32_t)error);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	m_visTestMemInfo = (uint32_t)(size_t)visTestMemInfo;
	SGXL_LOG_INFO("sgxl::Driver: render context 0x%08X (PBSize 0x%08X)",
		m_renderContext, renderContext.ui32PBSize);

	if (!stageEnabled(15))
	{
		return false;
	}
	memset(&transferContext, 0, sizeof(transferContext));
	transferContext.hDevMemContext = m_deviceMemContext;
	transferContext.hMemBlockProcRef = m_memBlockProcRef;
	SGXL_LOG_INFO("sgxl::Driver: calling SGXCreateTransferContext(reserved=0 "
		"memCtx=0x%08X group=0x%08X)", U32(transferContext.hDevMemContext),
		U32(transferContext.hMemBlockProcRef));
	{
		IMG_HANDLE hTransferContext = 0;
		error = SGXCreateTransferContext(&devData, 0, &transferContext,
			&hTransferContext);
		SGXL_LOG_INFO("sgxl::Driver: SGXCreateTransferContext rc=0x%08X "
			"hTransferContext=0x%08X", (uint32_t)error, (uint32_t)(size_t)hTransferContext);
		if (error == PVRSRV_OK)
		{
			m_transferContext = (uint32_t)(size_t)hTransferContext;
		}
	}
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: SGXCreateTransferContext failed 0x%08X",
			(uint32_t)error);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	SGXL_LOG_INFO("sgxl::Driver: transfer context 0x%08X", m_transferContext);
	return true;
}

// ---------------------------------------------------------------------------
// Persistent kick resources (allocated once per context, freed before context destroy)
// ---------------------------------------------------------------------------

bool Driver::allocateKickResources()
{
	if (!stageEnabled(16))
	{
		return false;
	}

	// ONE arena carved into VDM stream (64 KiB) + per-kick MTE state slots. Each of the
	// two ping-pong kick slots carries kg_mteStateSlotsPerKick group slots of 0x400 bytes
	// so a kick can update the MTE state between draw groups (gxm multi-state model).
	// Fewer live PVRSRVAllocDeviceMem allocations stay under the kernel per-group
	// allocation bookkeeping limit (a 9th general-heap allocation fails with OUT_OF_MEMORY).
	const uint32_t vdmStreamBytes = m_config.m_vdmStreamSize;
	const uint32_t arenaBytes = vdmStreamBytes +
		2u * kg_mteStateSlotsPerKick * 0x400u;
	const uint32_t arenaAlignment = 4096u;
	if (!m_memory.allocateDeviceMem(kHeapGeneral, arenaBytes, arenaAlignment,
			kAttribPsp2GenericNc, &m_kickArena))
	{
		SGXL_LOG_WARN("sgxl::Driver: kick arena generic-NC recipe failed (live devmem=%u); "
			"retrying cache-consistent recipe", m_memory.getLiveDeviceMemCount());
		if (!m_memory.allocateDeviceMem(kHeapGeneral, arenaBytes, arenaAlignment,
				kAttribPsp2Generic, &m_kickArena))
		{
			SGXL_LOG_ERROR("sgxl::Driver: kick arena allocation failed (live devmem=%u, "
				"size=%u)", m_memory.getLiveDeviceMemCount(), arenaBytes);
			return reportFailure(SGXL_ERROR_OUT_OF_MEMORY) != 0;
		}
	}
	SGXL_LOG_INFO("sgxl::Driver: kick arena ok cpu=0x%08X dev=0x%08X size=0x%08X "
		"(live devmem=%u)", (uint32_t)(size_t)m_kickArena.m_cpu, m_kickArena.m_gpu,
		m_kickArena.m_size, m_memory.getLiveDeviceMemCount());

	// Views (never freed individually): VDM stream first, then 16-byte aligned state data.
	memset(&m_vdmStream, 0, sizeof(m_vdmStream));
	m_vdmStream.m_cpu = m_kickArena.m_cpu;
	m_vdmStream.m_gpu = m_kickArena.m_gpu;
	m_vdmStream.m_size = vdmStreamBytes;
	m_vdmStream.m_valid = 1;
	const uint32_t stateOffset = (vdmStreamBytes + 15u) & ~15u;
	memset(&m_mteStateData, 0, sizeof(m_mteStateData));
	m_mteStateData.m_cpu = (uint8_t *)m_kickArena.m_cpu + stateOffset;
	m_mteStateData.m_gpu = m_kickArena.m_gpu + stateOffset;
	m_mteStateData.m_size = 2u * kg_mteStateSlotsPerKick * kg_mteStateDataBytes;
	m_mteStateData.m_valid = 1;
	memset(&m_pdsStaging, 0, sizeof(m_pdsStaging));
	memset(&m_usseStaging, 0, sizeof(m_usseStaging));

	if (!m_notifications.initialize(m_memory, kg_notifySlotCount, kHeapSyncInfo,
			kAttribStatusValue))
	{
		SGXL_LOG_ERROR("sgxl::Driver: notification pool initialization failed");
		return reportFailure(SGXL_ERROR_OUT_OF_MEMORY) != 0;
	}

	SGXL_LOG_INFO("sgxl::Driver: kick resources ready (vdm dev=0x%08X state dev=0x%08X, "
		"notify slots=%u)", m_vdmStream.m_gpu, m_mteStateData.m_gpu,
		m_notifications.getSlotCount());
	return true;
}

void Driver::releaseKickResources()
{
	// A still-running kick must be waited out before its memory is freed.
	if (m_notifications.isInitialized())
	{
		finish();
	}
	m_notifications.terminate();

	if (m_memory.isInitialized() && m_kickArena.m_valid != 0u)
	{
		m_memory.freeDeviceMem(m_kickArena);
	}
	memset(&m_kickArena, 0, sizeof(m_kickArena));
	memset(&m_vdmStream, 0, sizeof(m_vdmStream));
	memset(&m_mteStateData, 0, sizeof(m_mteStateData));
	memset(&m_pdsStaging, 0, sizeof(m_pdsStaging));
	memset(&m_usseStaging, 0, sizeof(m_usseStaging));
}
// ---------------------------------------------------------------------------
// Teardown
// ---------------------------------------------------------------------------

namespace {

const char *gpuHeapMemblockTypeName(uint32_t type)
{
	switch (type)
	{
	case 0u: return "USER";
	case 1u: return "USER_NC";
	case 2u: return "CDRAM";
	case 3u: return "PHYCONT";
	default: return "?";
	}
}

// Invoked from the heap library when an auto-extend block had to use a spillover memblock
// type (the primary type allocation failed). Always an explicit warning in the log.
void gpuHeapSpilloverCallback(const char *name, unsigned int primaryType,
	unsigned int usedType, unsigned int sizeBytes)
{
	SGXL_LOG_WARN("sgxl::Driver: WARNING heap '%s' spillover: memblock type %u (%s) -> "
		"%u (%s), %u bytes", name != 0 ? name : "?", primaryType,
		gpuHeapMemblockTypeName(primaryType), usedType,
		gpuHeapMemblockTypeName(usedType), sizeBytes);
}

} // namespace

bool Driver::getGpuHeapStats(uint32_t heapHandle, uint32_t *outTotalBytes,
	uint32_t *outFreeBytes) const
{
	if (heapHandle == 0 || heapHandle > kg_maxGpuHeaps || outTotalBytes == 0 ||
		outFreeBytes == 0)
	{
		return false;
	}
	const GpuHeapRecord &record = m_gpuHeaps[heapHandle - 1u];
	if (record.m_valid == 0 || record.m_heap == 0)
	{
		return false;
	}
	SceHeapMallinfo info;
	memset(&info, 0, sizeof(info));
	if (sceHeapGetMallinfo(record.m_heap, &info) != 0)
	{
		return false;
	}
	*outTotalBytes = (uint32_t)info.arena;
	*outFreeBytes = (uint32_t)sceHeapGetTotalFreeSize(record.m_heap);
	return true;
}

uint32_t Driver::getMemblockTypeBytes(uint32_t memblockType) const
{
	return sceHeapGetMemblockBytes(memblockType);
}

void Driver::setHeapSpilloverThresholds(uint32_t userNcBytes, uint32_t cdramBytes,
	uint32_t phycontBytes)
{
	sceHeapSetMemblockSpilloverThresholds(userNcBytes, cdramBytes, phycontBytes);
}

bool Driver::createGpuHeap(const char *name, uint32_t sizeBytes, uint32_t memblockType,
	uint32_t autoExtend, uint32_t *outHeapHandle,
	const uint32_t *spilloverTypes, uint32_t spilloverTypeCount)
{
	if (outHeapHandle == 0 || name == 0 || sizeBytes == 0)
	{
		return false;
	}
	if (g_gpuHeapDevDataValid == 0 || m_connection == 0 || m_deviceMemContext == 0)
	{
		SGXL_LOG_WARN("sgxl::Driver: GPU heap '%s' requested before the device context "
			"is ready", name);
		return false;
	}
	uint32_t heapIndex = kg_maxGpuHeaps;
	for (uint32_t i = 0; i < kg_maxGpuHeaps; i++)
	{
		if (m_gpuHeaps[i].m_valid == 0)
		{
			heapIndex = i;
			break;
		}
	}
	if (heapIndex == kg_maxGpuHeaps)
	{
		SGXL_LOG_WARN("sgxl::Driver: GPU heap table full");
		return false;
	}

	SceHeapOptParam opt;
	memset(&opt, 0, sizeof(opt));
	opt.size = sizeof(opt);
	opt.memblockType = memblockType;
	opt.psDevData = &g_gpuHeapDevData;
	opt.hDevMemContext = m_deviceMemContext;
	if (spilloverTypes != 0 && spilloverTypeCount != 0u)
	{
		opt.spilloverTypeCount = spilloverTypeCount <= 3u ? spilloverTypeCount : 3u;
		for (uint32_t i = 0; i < opt.spilloverTypeCount; i++)
		{
			opt.spilloverTypes[i] = spilloverTypes[i];
		}
	}
	opt.spilloverCallback = &gpuHeapSpilloverCallback;
	// Diagnostic/validation hook: SgxlOptionsExt::heap_spill_skip = 1/2 makes heap extension
	// skip that many primary candidates (1 = force USER_NC spillover, 2 = force PHYCONT last
	// resort). Zero (the default) keeps normal selection.
	{
		const int32_t skip = runtime::ext().heap_spill_skip;
		opt.spillTestSkip = (skip >= 0 && skip <= 2) ? (uint32_t)skip : 0u;
	}
	// Optional SCE_HEAP_AUTO_EXTEND: when enabled, an exhausted GPU heap extends with
	// additional GPU-mapped memblocks (the vendored libheap maps them at identity and keeps
	// each block's device base, so gpuHeapAllocate's per-allocation range registration stays
	// valid). When disabled (the default), an allocation beyond the initial heap is a hard
	// failure.
	const int flags = autoExtend != 0u ? SCE_HEAP_AUTO_EXTEND : 0;
	void *heap = sceHeapCreateHeap(name, sizeBytes, flags, &opt);
	if (heap == 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: GPU heap '%s' creation failed (size=%u type=%u "
			"auto-extend=%u)", name, sizeBytes, memblockType, autoExtend != 0u ? 1u : 0u);
		return false;
	}
	m_gpuHeaps[heapIndex].m_heap = heap;
	m_gpuHeaps[heapIndex].m_valid = 1;
	m_gpuHeaps[heapIndex].m_autoExtend = autoExtend != 0u ? 1u : 0u;
	*outHeapHandle = heapIndex + 1u;
	SGXL_LOG_INFO("sgxl::Driver: GPU heap '%s' created (handle=%u size=%u memblockType=%u "
		"auto-extend=%u spillover=%u thresholds=%u/%u/%u)", name, *outHeapHandle, sizeBytes,
		memblockType, autoExtend != 0u ? 1u : 0u, opt.spilloverTypeCount,
		sceHeapGetMemblockSpilloverThreshold(SCE_HEAP_OPT_MEMBLOCK_TYPE_USER_NC),
		sceHeapGetMemblockSpilloverThreshold(SCE_HEAP_OPT_MEMBLOCK_TYPE_CDRAM),
		sceHeapGetMemblockSpilloverThreshold(SCE_HEAP_OPT_MEMBLOCK_TYPE_PHYCONT));
	return true;
}

void Driver::destroyGpuHeap(uint32_t heapHandle)
{
	if (heapHandle == 0 || heapHandle > kg_maxGpuHeaps)
	{
		return;
	}
	const uint32_t heapIndex = heapHandle - 1u;
	GpuHeapRecord &record = m_gpuHeaps[heapIndex];
	for (uint32_t i = 0; i < kg_maxGpuHeapAllocations; i++)
	{
		GpuHeapAllocation &allocation = m_gpuHeapAllocations[i];
		if (allocation.m_size != 0 && allocation.m_heapIndex == heapIndex)
		{
			m_memory.unregisterAddressRangeByCpu(allocation.m_cpu);
			allocation.m_size = 0;
		}
	}
	if (record.m_valid != 0 && record.m_heap != 0)
	{
		sceHeapDeleteHeap(record.m_heap);
	}
	memset(&record, 0, sizeof(record));
}

void Driver::destroyAllGpuHeaps()
{
	for (uint32_t i = 0; i < kg_maxGpuHeaps; i++)
	{
		if (m_gpuHeaps[i].m_valid != 0)
		{
			destroyGpuHeap(i + 1u);
		}
	}
	for (uint32_t i = 0; i < kg_maxGpuHeapAllocations; i++)
	{
		memset(&m_gpuHeapAllocations[i], 0, sizeof(m_gpuHeapAllocations[i]));
	}
}

void *Driver::gpuHeapAllocate(uint32_t heapHandle, uint32_t sizeBytes,
	uint32_t alignment, uint32_t *outDeviceAddress)
{
	if (heapHandle == 0 || heapHandle > kg_maxGpuHeaps || sizeBytes == 0)
	{
		return 0;
	}
	const uint32_t heapIndex = heapHandle - 1u;
	GpuHeapRecord &record = m_gpuHeaps[heapIndex];
	if (record.m_valid == 0 || record.m_heap == 0)
	{
		return 0;
	}
	uint32_t allocationIndex = kg_maxGpuHeapAllocations;
	for (uint32_t i = 0; i < kg_maxGpuHeapAllocations; i++)
	{
		if (m_gpuHeapAllocations[i].m_size == 0)
		{
			allocationIndex = i;
			break;
		}
	}
	if (allocationIndex == kg_maxGpuHeapAllocations)
	{
		SGXL_LOG_WARN("sgxl::Driver: GPU heap allocation table full");
		return 0;
	}
	// The vendored libheap's aligned auto-extend path under-sizes the extension block: its
	// hsize formula leaves less slack than a worst-case 4096-byte alignment padding, so any
	// large aligned allocation fails when it triggers an extension. Auto-extend heaps
	// therefore allocate unaligned with slack and align the returned pointer ourselves; the
	// exact libheap pointer is remembered in the allocation record for gpuHeapFree.
	void *pointer = 0;
	void *heapPointer = 0;
	uint32_t deviceAddress = 0;
	if (record.m_autoExtend != 0u && alignment != 0u)
	{
		const uint64_t requestBytes = (uint64_t)sizeBytes + (uint64_t)alignment + 4096u;
		if (requestBytes > 0xFFFFFF00ull)
		{
			SGXL_LOG_WARN("sgxl::Driver: GPU heap allocation too large (heap=%u size=%u)",
				heapHandle, sizeBytes);
			return 0;
		}
		heapPointer = sceHeapAllocHeapMemory(record.m_heap, (uint32_t)requestBytes);
		if (heapPointer != 0)
		{
			const uintptr_t raw = (uintptr_t)heapPointer;
			const uintptr_t aligned = (raw + (uintptr_t)alignment - 1u)
				& ~((uintptr_t)alignment - 1u);
			pointer = (void *)aligned;
			uint32_t rawDevice = sceHeapGetGpuAddress(record.m_heap, heapPointer);
			if (rawDevice == 0)
			{
				rawDevice = (uint32_t)(size_t)heapPointer;
			}
			deviceAddress = rawDevice + (uint32_t)(aligned - raw);
		}
	}
	else
	{
		if (alignment != 0)
		{
			SceHeapAllocOptParam allocOpt;
			memset(&allocOpt, 0, sizeof(allocOpt));
			allocOpt.size = sizeof(allocOpt);
			allocOpt.alignment = alignment;
			pointer = sceHeapAllocHeapMemoryWithOption(record.m_heap, sizeBytes, &allocOpt);
		}
		else
		{
			pointer = sceHeapAllocHeapMemory(record.m_heap, sizeBytes);
		}
		heapPointer = pointer;
		if (pointer != 0)
		{
			deviceAddress = sceHeapGetGpuAddress(record.m_heap, pointer);
			if (deviceAddress == 0)
			{
				// identity mapping fallback: the heap maps memblocks at their CPU address
				deviceAddress = (uint32_t)(size_t)pointer;
			}
		}
	}
	if (pointer == 0)
	{
		SGXL_LOG_WARN("sgxl::Driver: GPU heap allocation failed (heap=%u size=%u align=%u "
			"auto-extend=%u)", heapHandle, sizeBytes, alignment, record.m_autoExtend);
		return 0;
	}
	if (deviceAddress != 0 && m_memory.isInitialized())
	{
		if (!m_memory.registerAddressRange((uint32_t)(size_t)pointer, deviceAddress,
				sizeBytes, kAddressRangeMemblock))
		{
			SGXL_LOG_WARN("sgxl::Driver: GPU heap range registration failed "
				"(cpu=0x%08X dev=0x%08X size=%u)", (uint32_t)(size_t)pointer,
				deviceAddress, sizeBytes);
		}
	}
	GpuHeapAllocation &entry = m_gpuHeapAllocations[allocationIndex];
	entry.m_cpu = (uint32_t)(size_t)pointer;
	entry.m_device = deviceAddress;
	entry.m_size = sizeBytes;
	entry.m_heapIndex = heapIndex;
	entry.m_heapPointer = (uint32_t)(size_t)heapPointer;
	if (outDeviceAddress != 0)
	{
		*outDeviceAddress = deviceAddress;
	}
	SGXL_LOG_INFO("sgxl::Driver: GPU heap alloc heap=%u cpu=0x%08X dev=0x%08X size=%u "
		"(identity=%u)", heapHandle, entry.m_cpu, deviceAddress, sizeBytes,
		entry.m_cpu == deviceAddress ? 1u : 0u);
	return pointer;
}

void Driver::gpuHeapFree(uint32_t heapHandle, void *pointer)
{
	if (heapHandle == 0 || heapHandle > kg_maxGpuHeaps || pointer == 0)
	{
		return;
	}
	const uint32_t heapIndex = heapHandle - 1u;
	for (uint32_t i = 0; i < kg_maxGpuHeapAllocations; i++)
	{
		GpuHeapAllocation &allocation = m_gpuHeapAllocations[i];
		if (allocation.m_size != 0 &&
			allocation.m_cpu == (uint32_t)(size_t)pointer &&
			allocation.m_heapIndex == heapIndex)
		{
			m_memory.unregisterAddressRangeByCpu(allocation.m_cpu);
			GpuHeapRecord &freeRecord = m_gpuHeaps[allocation.m_heapIndex];
			if (freeRecord.m_valid != 0 && freeRecord.m_heap != 0 &&
				allocation.m_heapPointer != 0)
			{
				sceHeapFreeHeapMemory(freeRecord.m_heap,
					(void *)(uintptr_t)allocation.m_heapPointer);
			}
			allocation.m_size = 0;
			allocation.m_heapPointer = 0;
			break;
		}
	}
	GpuHeapRecord &record = m_gpuHeaps[heapIndex];
	if (record.m_valid != 0 && record.m_heap != 0)
	{
		sceHeapFreeHeapMemory(record.m_heap, pointer);
	}
}

void Driver::releaseResources()
{
	PVRSRV_DEV_DATA devData = makeDevData(m_connection, m_deviceCookie);
	PVRSRV_ERROR error;

	// The render-surface sync object must be released while the PVRSRV connection and the
	// device cookie are still valid; PVRSRVDisconnect clears the connection, so freeing it
	// later would dereference a null connection during shutdown.
	if (m_connection != 0 && m_deviceCookie != 0)
	{
		for (uint32_t i = 0u; i < kg_displaySyncCount; i++)
		{
			if (m_displaySyncObjects[i] != 0)
			{
				sgxlFreeSyncObject(&devData, m_displaySyncObjects[i]);
				m_displaySyncObjects[i] = 0;
			}
		}
	}
	m_renderSurfaceSyncObject = 0;
	m_renderSurfaceSync = 0u;

	// Remaining GPU-mapped heaps must be deleted (unmap + free their memblocks) while the
	// PVRSRV connection and the device memory context are still alive.
	destroyAllGpuHeaps();

	// Retail teardown order (docs/design/VALIDATED_DRIVER_SEQUENCE.md section 5).
	if (m_connection != 0 && m_transferContext != 0)
	{
		error = SGXDestroyTransferContext(&devData,
			(IMG_HANDLE)(size_t)m_transferContext, CLEANUP_WITH_POLL);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_WARN("sgxl::Driver: destroyTransferContext rc=0x%08X",
				(uint32_t)error);
		}
		m_transferContext = 0;
	}
	if (m_connection != 0 && m_renderContext != 0)
	{
		error = SGXDestroyRenderContext(&devData, (IMG_HANDLE)(size_t)m_renderContext,
			(PVRSRV_CLIENT_MEM_INFO *)(size_t)m_visTestMemInfo, CLEANUP_WITH_POLL);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_WARN("sgxl::Driver: destroyRenderContext rc=0x%08X",
				(uint32_t)error);
		}
		m_renderContext = 0;
		m_visTestMemInfo = 0;
	}

	// Every device-memory block must be freed before PVRSRVDestroyDeviceMemContext; leaked
	// blocks make the destroy fail with PVRSRV_ERROR 0xA1 / UNABLE_TO_DESTROY_BM_HEAP.
	releaseKickResources();
	if (m_memory.isInitialized() &&
		(m_memory.getLiveDeviceMemCount() != 0 || m_memory.getLiveSyncInfoCount() != 0))
	{
		SGXL_LOG_ERROR("sgxl::Driver: destroying memory context with live allocations "
			"(devmem=%u bytes=%u syncinfo=%u): PVRSRV 0xA1 risk - owner must free them",
			m_memory.getLiveDeviceMemCount(), m_memory.getLiveDeviceMemBytes(),
			m_memory.getLiveSyncInfoCount());
	}
	if (m_connection != 0 && m_allocBlockRegistered != 0)
	{
		error = PVRSRVUnmapMemoryFromGpuByUID(&devData, m_allocBlockUid);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_WARN("sgxl::Driver: unregister alloc block rc=0x%08X",
				(uint32_t)error);
		}
		m_allocBlockRegistered = 0;
	}
	if (m_connection != 0 && m_paramBlockRegistered != 0)
	{
		error = PVRSRVUnmapMemoryFromGpuByUID(&devData, m_paramBlockUid);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_WARN("sgxl::Driver: unregister parameter block rc=0x%08X",
				(uint32_t)error);
		}
		m_paramBlockRegistered = 0;
	}
	if (m_connection != 0 && m_driverBlockRegistered != 0)
	{
		error = PVRSRVUnmapMemoryFromGpuByUID(&devData, m_driverBlockUid);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_WARN("sgxl::Driver: unregister driver block rc=0x%08X",
				(uint32_t)error);
		}
		m_driverBlockRegistered = 0;
	}
	if (m_connection != 0 && m_hasClientInfo != 0)
	{
		error = SGXReleaseClientInfo(&devData, (PVRSRV_SGX_CLIENT_INFO *)m_clientInfo);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_WARN("sgxl::Driver: SGXReleaseClientInfo rc=0x%08X",
				(uint32_t)error);
		}
		m_hasClientInfo = 0;
	}
	if (m_connection != 0 && m_deviceMemContext != 0)
	{
		error = PVRSRVDestroyDeviceMemContext(&devData, m_deviceMemContext);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_WARN("sgxl::Driver: destroyDeviceMemContext rc=0x%08X",
				(uint32_t)error);
		}
		m_deviceMemContext = 0;
	}
	m_memory.terminate();
	if (m_connection != 0)
	{
		error = PVRSRVDisconnect((PVRSRV_CONNECTION *)m_connection);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_WARN("sgxl::Driver: PVRSRVDisconnect rc=0x%08X", (uint32_t)error);
		}
		m_connection = 0;
	}
	if (m_paramBlockUid > 0)
	{
		sceKernelFreeMemBlock((SceUID)m_paramBlockUid);
		m_paramBlockUid = -1;
	}
	if (m_allocBlockUid > 0)
	{
		sceKernelFreeMemBlock((SceUID)m_allocBlockUid);
		m_allocBlockUid = -1;
	}
	if (m_driverBlockUid > 0)
	{
		sceKernelFreeMemBlock((SceUID)m_driverBlockUid);
		m_driverBlockUid = -1;
	}
	m_memBlockProcRef = 0;
	m_heapCount = 0;
	m_deviceCookie = 0;
	m_clientProcess = 0;
	m_driverBlockCpu = 0;
	m_paramBlockCpu = 0;
}

int32_t Driver::reportFailure(int32_t error)
{
	m_lastError = error;
	return error;
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

const DriverConfig &Driver::getConfig() const
{
	return m_config;
}

uint32_t Driver::getDeviceMemContextHandle() const
{
	return m_deviceMemContext;
}

DeviceMemory &Driver::getMemory()
{
	return m_memory;
}

uint32_t Driver::getDeviceCookie() const
{
	return m_deviceCookie;
}

uint32_t Driver::getClientProcess() const
{
	return m_clientProcess;
}

uint32_t Driver::getHeapCount() const
{
	return m_heapCount;
}

GpuAddress Driver::getMteStateSlotAddress(uint32_t kickSlot, uint32_t groupIndex) const
{
	if (m_mteStateData.m_valid == 0u || kickSlot >= 2u ||
		groupIndex >= kg_mteStateSlotsPerKick)
	{
		return kInvalidGpuAddress;
	}
	return m_mteStateData.m_gpu + (kickSlot * kg_mteStateSlotsPerKick + groupIndex) * kg_mteStateDataBytes;
}

// ---------------------------------------------------------------------------
// CPU <-> device virtual address translation
// ---------------------------------------------------------------------------

bool Driver::mapHostMemoryToGpu(void *cpuBase, uint32_t size, uint32_t *outGpuAddress)
{
	if (outGpuAddress == 0 || cpuBase == 0 || size == 0)
	{
		return false;
	}
	GpuAddress gpu = kInvalidGpuAddress;
	if (!m_memory.mapHostMemoryToGpu(cpuBase, size, kMapFlagsIdentity, &gpu) || gpu == 0u)
	{
		return false;
	}
	*outGpuAddress = gpu;
	return true;
}

void Driver::unmapHostMemoryFromGpu(void *cpuBase)
{
	m_memory.unmapHostMemoryFromGpu(cpuBase);
}

uint32_t Driver::cpuToDeviceAddress(uint32_t cpuAddress) const
{
	return m_memory.cpuToDeviceAddress(cpuAddress);
}

uint32_t Driver::deviceToCpuAddress(uint32_t deviceAddress) const
{
	return m_memory.deviceToCpuAddress(deviceAddress);
}

bool Driver::validateDeviceRange(uint32_t deviceAddress, uint32_t size) const
{
	const bool valid = m_memory.validateDeviceRange(deviceAddress, size);
	if (!valid)
	{
		SGXL_LOG_ERROR("sgxl::Driver: 0x%08X+0x%X is not a known DEVICE address range "
			"(CPU VAs must be translated with cpuToDeviceAddress)", deviceAddress, size);
	}
	SGXL_VERIFY(valid);
	return valid;
}

bool Driver::validateKickDevicePointers(const uint32_t *deviceAddresses,
	const uint32_t *sizes, uint32_t count) const
{
	bool allValid = true;
	if (deviceAddresses == 0 || count == 0)
	{
		return true;
	}
	for (uint32_t i = 0; i < count; i++)
	{
		const uint32_t size = sizes != 0 ? sizes[i] : 4u;
		if (!m_memory.validateDeviceRange(deviceAddresses[i], size))
		{
			SGXL_LOG_ERROR("sgxl::Driver: kick pointer[%u] = 0x%08X+0x%X is not a "
				"device VA", i, deviceAddresses[i], size);
			allValid = false;
		}
	}
	SGXL_VERIFY(allValid);
	return allValid;
}

void Driver::logAddressMap() const
{
	SGXL_LOG_INFO("sgxl::Driver: cpu<->device address ranges (%u):",
		m_memory.getAddressRangeCount());
	for (uint32_t i = 0; i < m_memory.getAddressRangeCount(); i++)
	{
		const AddressRange *range = m_memory.getAddressRange(i);
		if (range == 0)
		{
			continue;
		}
		SGXL_LOG_INFO("  [%u] cpu=0x%08X dev=0x%08X size=0x%08X kind=%s%s", i,
			range->m_cpuBase, range->m_deviceBase, range->m_size,
			range->m_kind == kAddressRangeMemblock ? "memblock" : "devmem",
			range->m_cpuBase == range->m_deviceBase ? " (identity)" : "");
	}
}

void Driver::setKickSubmitMemory(void *cpuAddress, uint32_t sizeBytes)
{
	m_kickSubmitCpu = cpuAddress;
	m_kickSubmitSize = cpuAddress != 0 ? sizeBytes : 0u;
}

bool Driver::submit(const kick::Submission &submission)
{
	if (m_state == 0 || m_vdmStream.m_valid == 0u)
	{
		SGXL_LOG_ERROR("sgxl::Driver: submit before kick resources are ready");
		return reportFailure(SGXL_ERROR_NOT_INITIALIZED) != 0;
	}

	// 1) Validate the complete job contract (device addresses + kick invariants).
	if (!kick::validateSubmission(m_memory.getAddressMap(), submission))
	{
		SGXL_LOG_ERROR("sgxl::Driver: kick submission rejected");
		return reportFailure(SGXL_ERROR_INVALID_ARGUMENT) != 0;
	}

	const kick::StreamPlan plan = kick::planStream(submission);
	const uint32_t stateGroupCount = kick::getSubmissionStateCount(submission);
	const kick::StateJobInput *firstState = kick::getSubmissionState(submission, 0u);
	if (firstState == 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: submission has no MTE state group");
		return reportFailure(SGXL_ERROR_INVALID_ARGUMENT) != 0;
	}
	const uint32_t plannedWords = plan.m_totalWords;

	// Asynchronous submission: pick the next VDM ring slot and MTE state-data slot,
	// waiting only when a slot is still occupied by an in-flight kick (GPU may still
	// read it). 4 x 16 KiB ring slots inside the 64 KiB VDM block (see kg_vdmRingSlots).
	const uint32_t slotBytes = (m_vdmStream.m_size / kg_vdmRingSlots) & ~0xFu;
	if (plannedWords * 4u > slotBytes)
	{
		SGXL_LOG_ERROR("sgxl::Driver: kick plan %u words exceeds VDM ring slot (%u bytes)",
			plan.m_totalWords, slotBytes);
		return reportFailure(SGXL_ERROR_INVALID_ARGUMENT) != 0;
	}
	if (m_streamSlotToken[m_streamSlot] != 0u &&
		!waitToken(m_streamSlotToken[m_streamSlot]))
	{
		SGXL_LOG_ERROR("sgxl::Driver: ring slot %u still in flight", m_streamSlot);
		return false;
	}
	if (m_stateSlotToken[m_stateSlot] != 0u &&
		!waitToken(m_stateSlotToken[m_stateSlot]))
	{
		SGXL_LOG_ERROR("sgxl::Driver: MTE state slot %u still in flight", m_stateSlot);
		return false;
	}
	const uint32_t kickStreamSlot = m_streamSlot;
	const uint32_t kickStateSlot = m_stateSlot;
	const uint32_t streamSlotOffset = kickStreamSlot * slotBytes;
	const uint32_t stateSlotBytes = kg_mteStateDataBytes;
	const uint32_t stateBaseOffset = (kg_vdmRingSlots * slotBytes + 15u) & ~15u;
	uint8_t *stateCpu = (uint8_t *)m_vdmStream.m_cpu + stateBaseOffset +
		kickStateSlot * kg_mteStateSlotsPerKick * stateSlotBytes;
	SGXL_LOG_DEBUG("sgxl::Driver: kick submission validated (stateGroups=%u "
		"firstPDS=0x%08X/0x%X words=%u, draws=%u, terminate=%u, plan words=%u)",
		stateGroupCount, firstState->m_pdsProgramDeviceAddress,
		firstState->m_pdsProgramDataSize, firstState->m_stateWordCount,
		submission.m_primitiveCount, submission.m_terminate, plan.m_totalWords);

	// 2) Copy every state group's MTE/ISP words into its own state-data slot. The
	// A5E331FA state-update program of group g was built by ProgramLayer against
	// getMteStateSlotAddress(kickStateSlot, g), so the two must agree.
	for (uint32_t group = 0; group < stateGroupCount; group++)
	{
		const kick::StateJobInput *state = kick::getSubmissionState(submission, group);
		if (state == 0 || state->m_stateWordCount > (stateSlotBytes / 4u) ||
			state->m_stateWords == 0)
		{
			SGXL_LOG_ERROR("sgxl::Driver: invalid MTE state group %u (%u words)", group,
				state != 0 ? state->m_stateWordCount : 0u);
			return reportFailure(SGXL_ERROR_INVALID_ARGUMENT) != 0;
		}
		memcpy(stateCpu + group * stateSlotBytes, state->m_stateWords,
			state->m_stateWordCount * 4u);

	}

	// 3) Build the VDM stream: state job -> draw objects -> terminate job + token.
	streams::LinearWordSink sink;
	if (!sink.initialize((uint32_t *)((uint8_t *)m_vdmStream.m_cpu + streamSlotOffset),
			slotBytes / 4u, m_vdmStream.m_gpu + streamSlotOffset))
	{
		SGXL_LOG_ERROR("sgxl::Driver: VDM stream sink initialization failed");
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	streams::VdmEncoder encoder;
	uint32_t emittedState = 0xFFFFFFFFu;
	for (uint32_t i = 0; i < submission.m_primitiveCount; i++)
	{
		const kick::PrimitiveInput &primitive = submission.m_primitives[i];
		const uint32_t stateIndex = stateGroupCount > 1u ? primitive.m_stateIndex : 0u;
		if (stateIndex != emittedState)
		{
			const kick::StateJobInput *state = kick::getSubmissionState(submission,
				stateIndex);
			if (state == 0)
			{
				SGXL_LOG_ERROR("sgxl::Driver: missing state group %u", stateIndex);
				return reportFailure(SGXL_ERROR_INVALID_ARGUMENT) != 0;
			}
			if (state->m_skipMteStateJob == 0u)
			{
				streams::StateJob stateJob;
				memset(&stateJob, 0, sizeof(stateJob));
				stateJob.m_pdsProgramDeviceAddress = state->m_pdsProgramDeviceAddress;
				stateJob.m_pdsProgramDataSize = state->m_pdsProgramDataSize;
				stateJob.m_usePipe = state->m_usePipe;
				stateJob.m_mteEmit = 1u;
				stateJob.m_partitions = state->m_partitions != 0u ? state->m_partitions : 1u;
				stateJob.m_stateWordCount = state->m_stateWordCount;
				stateJob.m_useAttributeSize =
					kick::stateJobAttributeDwords(state->m_stateWordCount);
				if (!encoder.writeStateJob(sink, stateJob))
				{
					SGXL_LOG_ERROR("sgxl::Driver: VDM state-job encoding failed (group %u)",
						stateIndex);
					return reportFailure(SGXL_ERROR_BACKEND) != 0;
				}
			}
			const uint32_t vertexStateEnabled = stateGroupCount > 1u ?
				state->m_vertexStateDmaEnabled : submission.m_vertexStateDmaEnabled;
			if (vertexStateEnabled != 0)
			{
				// VDM vertex-state object binding the staged uniform-DMA block (gxm
				// gxmVdmWriteVertexState semantics, ref/vita_re vdm.c:48-68): word0 =
				// STATE | PDS base (address>>4), word1 = DATASIZE(total>>4=2) | 0xE100
				// (vertex-state encoding) | USEATTRIBUTESIZE. Words 4/5 of the DMA block
				// are USSE code-ref/task-control and are staged verbatim (not rebased).
				uint32_t *words = sink.reserve(2);
				if (words == 0)
				{
					SGXL_LOG_ERROR("sgxl::Driver: VDM vertex-state encoding failed");
					return reportFailure(SGXL_ERROR_BACKEND) != 0;
				}
				const uint32_t address = stateGroupCount > 1u ?
					state->m_vertexStateDmaProgramDeviceAddress :
					submission.m_vertexStateDmaProgramDeviceAddress;
				const uint32_t dataSize = stateGroupCount > 1u ?
					state->m_vertexStateDmaDataSize :
					submission.m_vertexStateDmaDataSize;
				const uint32_t useAttributeWords = stateGroupCount > 1u ?
					state->m_vertexStateDmaUseAttributeWords :
					submission.m_vertexStateDmaUseAttributeWords;
				words[0] = EURASIA_TAOBJTYPE_STATE |
					((address >> EURASIA_TAPDSSTATE_BASEADDR_ALIGNSHIFT) <<
						EURASIA_TAPDSSTATE_BASEADDR_SHIFT);
				uint32_t word1 = (dataSize >>
					EURASIA_TAPDSSTATE_DATASIZE_ALIGNSHIFT) <<
					EURASIA_TAPDSSTATE_DATASIZE_SHIFT;
				word1 &= ~EURASIA_TAPDSSTATE_DATASIZE_CLRMSK;
				word1 |= 0x0000E100u; // gxm vertex-state (non-fragment) encoding
				word1 |= (useAttributeWords <<
					EURASIA_TAPDSSTATE_USEATTRIBUTESIZE_SHIFT) &
					~EURASIA_TAPDSSTATE_USEATTRIBUTESIZE_CLRMSK;
				words[1] = word1;
			}
			emittedState = stateIndex;
		}
		streams::PrimitiveJob primitiveJob;
		memset(&primitiveJob, 0, sizeof(primitiveJob));
		primitiveJob.m_indexDataDeviceAddress = primitive.m_indexDataDeviceAddress;
		primitiveJob.m_indexCount = primitive.m_indexCount;
		primitiveJob.m_indexSize16Bit = primitive.m_indexSize16Bit;
		primitiveJob.m_vertexPdsProgramDeviceAddress =
			primitive.m_vertexPdsProgramDeviceAddress;
		primitiveJob.m_vertexPdsProgramDataSize = primitive.m_vertexPdsProgramDataSize;
		primitiveJob.m_vertexShaderPasInBytes = primitive.m_vertexShaderPasInBytes;
		primitiveJob.m_vertexDmsMaxInputInstances =
			primitive.m_vertexDmsMaxInputInstances;
		primitiveJob.m_vertexDmsMaxVerticesPerPartition =
			primitive.m_vertexDmsMaxVerticesPerPartition;
		primitiveJob.m_vertexDmsWord = primitive.m_vertexDmsWord;
		primitiveJob.m_primitiveType = primitive.m_primitiveType;
		if (!encoder.writePrimitiveJob(sink, primitiveJob))
		{
			SGXL_LOG_ERROR("sgxl::Driver: VDM draw-object encoding failed");
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
	}
	if (submission.m_primitiveCount == 0u && stateGroupCount == 1u)
	{
		// A state-only kick (no draws): still bind the state before the terminate job.
		const kick::StateJobInput *state = kick::getSubmissionState(submission, 0u);
		streams::StateJob stateJob;
		memset(&stateJob, 0, sizeof(stateJob));
		stateJob.m_pdsProgramDeviceAddress = state->m_pdsProgramDeviceAddress;
		stateJob.m_pdsProgramDataSize = state->m_pdsProgramDataSize;
		stateJob.m_usePipe = state->m_usePipe;
		stateJob.m_mteEmit = 1u;
		stateJob.m_partitions = state->m_partitions != 0u ? state->m_partitions : 1u;
		stateJob.m_stateWordCount = state->m_stateWordCount;
		stateJob.m_useAttributeSize =
			kick::stateJobAttributeDwords(state->m_stateWordCount);
		if (!encoder.writeStateJob(sink, stateJob))
		{
			SGXL_LOG_ERROR("sgxl::Driver: VDM state-job encoding failed");
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
		if (submission.m_vertexStateDmaEnabled != 0)
		{
			uint32_t *words = sink.reserve(2);
			if (words == 0)
			{
				SGXL_LOG_ERROR("sgxl::Driver: VDM vertex-state encoding failed");
				return reportFailure(SGXL_ERROR_BACKEND) != 0;
			}
			const uint32_t address = submission.m_vertexStateDmaProgramDeviceAddress;
			words[0] = EURASIA_TAOBJTYPE_STATE |
				((address >> EURASIA_TAPDSSTATE_BASEADDR_ALIGNSHIFT) <<
					EURASIA_TAPDSSTATE_BASEADDR_SHIFT);
			uint32_t word1 = (submission.m_vertexStateDmaDataSize >>
				EURASIA_TAPDSSTATE_DATASIZE_ALIGNSHIFT) <<
				EURASIA_TAPDSSTATE_DATASIZE_SHIFT;
			word1 &= ~EURASIA_TAPDSSTATE_DATASIZE_CLRMSK;
			word1 |= 0x0000E100u;
			word1 |= (submission.m_vertexStateDmaUseAttributeWords <<
				EURASIA_TAPDSSTATE_USEATTRIBUTESIZE_SHIFT) &
				~EURASIA_TAPDSSTATE_USEATTRIBUTESIZE_CLRMSK;
			words[1] = word1;
		}
	}
	if (submission.m_terminate != 0)
	{
		if (!encoder.writeTerminateJob(sink, submission.m_terminatePdsProgramDeviceAddress,
				submission.m_terminatePdsProgramDataSize) ||
			!encoder.writeTerminateToken(sink))
		{
			SGXL_LOG_ERROR("sgxl::Driver: VDM terminate encoding failed");
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
	}
	if (sink.getUsedWords() != plannedWords)
	{
		SGXL_LOG_ERROR("sgxl::Driver: VDM stream word count %u != plan %u",
			sink.getUsedWords(), plannedWords);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}

	// 4) Fill SGX_KICKTA from the driver bindings and hardware state.
	streams::KickBindings bindings;
	memset(&bindings, 0, sizeof(bindings));
	bindings.m_hDevCookie = m_deviceCookie;
	bindings.m_hRenderContext = m_renderContext;
	bindings.m_hRTDataSet = submission.m_rtDataSetHandle;
	bindings.m_hTQContext = m_transferQueueDirty != 0u ? m_transferContext : 0u;
	bindings.m_tq3dSync = m_transferQueueDirty != 0u ? 1u : 0u;
	bindings.m_streamBase = m_vdmStream.m_gpu + streamSlotOffset;
	bindings.m_streamWordCount = sink.getUsedWords();
	bindings.m_streamTerminate = 0;
	bindings.m_renderSurfaceSyncInfo = 0;
	bindings.m_frameIndex = submission.m_frameIndex;
	bindings.m_scene = submission.m_scene;
	bindings.m_fragment = 1u;
	bindings.m_width = submission.m_width;
	bindings.m_height = submission.m_height;
	bindings.m_validRegionXMax = submission.m_width - 1u;
	bindings.m_validRegionYMax = submission.m_height - 1u;
	bindings.m_primitiveSplitThreshold = m_config.m_primitiveSplitThreshold;
	bindings.m_maxDrawCallsPerCore = m_config.m_maxDrawCallsPerCore;
	// Adaptive vertex-job split for default configurations: scenes with many primitives
	// (>=64) spread vertex jobs over 8 calls per core, scenes with 4..8 primitives use 4, and
	// 2-primitive scenes use 2; other counts keep the hardware default 0. An explicit
	// sgxlConfigure option overrides this.
	bool adaptiveSplit = false;
	{
		if (m_config.m_maxDrawCallsPerCore == 0 &&
			m_config.m_primitiveSplitThreshold == 1000u)
		{
			uint32_t adaptiveMaxDraws = 0u;
			if (submission.m_primitiveCount >= 64u)
			{
				adaptiveMaxDraws = 8u;
			}
			else if (submission.m_primitiveCount >= 4u && submission.m_primitiveCount <= 8u)
			{
				adaptiveMaxDraws = 4u;
			}
			else if (submission.m_primitiveCount == 2u)
			{
				adaptiveMaxDraws = 2u;
			}
			if (adaptiveMaxDraws != 0u)
			{
				bindings.m_maxDrawCallsPerCore = adaptiveMaxDraws;
				adaptiveSplit = true;
			}
		}
	}
	if (false && m_config.m_maxDrawCallsPerCore == 0 &&
		m_config.m_primitiveSplitThreshold == 1000u)
	{
		uint32_t adaptiveMaxDraws = 0u;
		if (submission.m_primitiveCount >= 64u)
		{
			adaptiveMaxDraws = 8u;
		}
		else if (submission.m_primitiveCount >= 4u && submission.m_primitiveCount <= 8u)
		{
			adaptiveMaxDraws = 4u;
		}
		else if (submission.m_primitiveCount == 2u)
		{
			adaptiveMaxDraws = 2u;
		}
		if (adaptiveMaxDraws != 0u)
		{
			bindings.m_maxDrawCallsPerCore = adaptiveMaxDraws;
			adaptiveSplit = true;
		}
	}
	if (adaptiveSplit)
	{
		static bool s_loggedAdaptiveSplit = false;
		if (!s_loggedAdaptiveSplit)
		{
			s_loggedAdaptiveSplit = true;
			SGXL_LOG_INFO("sgxl::Driver: adaptive TA split primitives=%u maxDrawsPerCore=%u",
				(unsigned)submission.m_primitiveCount,
				(unsigned)bindings.m_maxDrawCallsPerCore);
		}
	}
	else if (m_config.m_primitiveSplitThreshold != 1000u || m_config.m_maxDrawCallsPerCore != 0u)
	{
		// One-time confirmation that SgxlOptions' TA scheduling knobs reached the kick
		// builder (the default 1000/0 path stays silent).
		static bool s_loggedTuningKick = false;
		if (!s_loggedTuningKick)
		{
			s_loggedTuningKick = true;
			SGXL_LOG_INFO("sgxl::Driver: TA kick scheduling split=%u maxDrawsPerCore=%u",
				bindings.m_primitiveSplitThreshold, bindings.m_maxDrawCallsPerCore);
		}
	}
	bindings.m_firstKick = submission.m_firstKick;
	bindings.m_terminate = submission.m_terminate;
	bindings.m_resetTPC = 1u;
	bindings.m_colourAlphaValid = submission.m_colourEnabled;
	bindings.m_colorEnabled = submission.m_colourEnabled;
	bindings.m_zOnlyRender = submission.m_zOnlyRender;
	bindings.m_dirtyProgramMemory = submission.m_dirtyProgramMemory;
	bindings.m_dirtyUsseHeap = submission.m_dirtyUsseHeap;
	bindings.m_edmPixelPdsAddress = submission.m_edmPixelPdsAddress;
	bindings.m_edmPixelPdsDataSize = submission.m_edmPixelPdsDataSize;
	bindings.m_edmPixelPdsInfo = submission.m_edmPixelPdsInfo;
	bindings.m_doublePixelPartitions = submission.m_doublePixelPartitions;
	for (uint32_t i = 0; i < 3; i++)
	{
		bindings.m_specObject[i] = submission.m_specObject[i];
		bindings.m_backgroundPdsState[i] = submission.m_backgroundPdsState[i] != 0u ?
			submission.m_backgroundPdsState[i] : submission.m_specObject[i];
	}
	bindings.m_background = (const streams::BackgroundObjectBundle *)
		submission.m_backgroundBundle;
	bindings.m_specObjectFromBackgroundBuilder =
		submission.m_specObjectFromBackgroundBuilder;

	bindings.m_streamStartsWithStateJob = 1u;
	bindings.m_postRenderSlcFlush = submission.m_postRenderSlcFlush;
	bindings.m_extraKickFlags = submission.m_extraKickFlags;
	// Occlusion-query visibility results (core/query_state.h): 4 pixels cores x stride-byte
	// per-core counter regions. Validate the buffer against the driver address map before the
	// kernel programs it into the per-core visibility base registers.
	bindings.m_visTestResultAddress = submission.m_visTestResultAddress;
	bindings.m_visTestCount = submission.m_visTestCount;
	if (submission.m_visTestResultAddress != 0u)
	{
		if ((submission.m_visTestResultAddress & 15u) != 0u ||
			submission.m_visTestCount == 0u ||
			submission.m_visTestCount > query::kVisibilityStrideWords ||
			(submission.m_visTestCount & 3u) != 0u ||
			!m_memory.validateDeviceRange(submission.m_visTestResultAddress,
				query::kVisibilityCoreCount * submission.m_visTestCount * 4u))
		{
			SGXL_LOG_ERROR("sgxl::Driver: invalid visibility result buffer 0x%08X/%u",
				submission.m_visTestResultAddress, submission.m_visTestCount);
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
	}
	else if (submission.m_visTestCount != 0u)
	{
		SGXL_LOG_ERROR("sgxl::Driver: visibility counter count set without a result "
			"buffer");
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}

	// Completion token via the notify pool: one TA status value is written when the
	// TA stage completes. finish() polls it before the kick buffers are reused.
	streams::KickStatusUpdate statusUpdate;
	memset(&statusUpdate, 0, sizeof(statusUpdate));
#ifdef SGXL_OPTION_KICK_DRY_RUN
	const bool wantCompletion = false;
#else
	const bool wantCompletion = submission.m_completionRequested != 0u &&
		m_notifications.isInitialized();
#endif
	NotificationPool::Notification pendingNotification;
	memset(&pendingNotification, 0, sizeof(pendingNotification));
	bool pendingValid = false;
	streams::KickStatusUpdate taStatusUpdate;
	memset(&taStatusUpdate, 0, sizeof(taStatusUpdate));
	NotificationPool::Notification taNotification;
	memset(&taNotification, 0, sizeof(taNotification));
	bool taNotificationValid = false;
	if (wantCompletion)
	{
		if (!m_notifications.allocate(&pendingNotification, ++m_kickSerial))
		{
			SGXL_LOG_ERROR("sgxl::Driver: no notification slot for kick completion");
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
		pendingValid = true;
		statusUpdate.m_statusDeviceAddress = pendingNotification.m_deviceAddress;
		statusUpdate.m_kernelMemHandle = pendingNotification.m_kernelMemHandle;
		statusUpdate.m_expectedValue = pendingNotification.m_value;
		// Completion token: the TA status value alone only proves the tiler consumed the
		// kick; CPU readback and the next kick's texture reads need the point where the 3D
		// stage has consumed the kick (gxm tracks its fragment rings through
		// as3DStatusUpdate, context_kick.c:267-289). The 3D status value is signalled once
		// both status lists are populated, so the wait token lives on the 3D update while a
		// TA update is kept registered (and tracked) as well.
		if (!m_notifications.allocate(&taNotification, ++m_kickSerial))
		{
			m_notifications.release(pendingNotification);
			SGXL_LOG_ERROR("sgxl::Driver: no notification slot for TA completion");
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
		taNotificationValid = true;
		taStatusUpdate.m_statusDeviceAddress = taNotification.m_deviceAddress;
		taStatusUpdate.m_kernelMemHandle = taNotification.m_kernelMemHandle;
		taStatusUpdate.m_expectedValue = taNotification.m_value;
		bindings.m_taStatusUpdates = &taStatusUpdate;
		bindings.m_taStatusUpdateCount = 1u;
		bindings.m_3dStatusUpdates = &statusUpdate;
		bindings.m_3dStatusUpdateCount = 1u;
		bindings.m_statusUpdatesEnabled = 1u;
	}

	streams::KickHardwareState hardware;
	streams::fillDefaultKickHardwareState(hardware);
	SGX_KICKTA kick;
	memset(&kick, 0, sizeof(kick));
	if (!streams::fillKickTa(bindings, hardware, &kick))
	{
		SGXL_LOG_ERROR("sgxl::Driver: SGX_KICKTA population failed");
		if (pendingValid)
		{
			m_notifications.release(pendingNotification);
			pendingValid = false;
		}
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}

	// PVR GLES2InitRegs (sgxif.c:390-397) initialises EUR_CR_ISP_DBIAS units adjustment
	// to -SGX_FEATURE_DEPTH_MANTISSA_BITS; for SGX543 that is -23 (0xE9). Polygon-offset
	// depth bias is applied through MTE ISP word B DBIASUNITS/DBIASFACTOR (see
	// ProgramLayer); this baseline is what PVR programs for every scene.
	kick.sKickTACommon.ui32ISPDBias = 0x000000E9u;

	// Depth surface fields (SGX_KICKTA_COMMON): a full scene uses the same address for
	// load and store. Left untouched (zero) for kicks that do not use depth.
	if (submission.m_depthEnabled != 0u)
	{
		kick.sKickTACommon.sISPZLoadBase.uiAddr = submission.m_depthSurfaceAddress;
		kick.sKickTACommon.sISPZStoreBase.uiAddr = submission.m_depthSurfaceAddress;
		kick.sKickTACommon.ui32ZLSCtl = submission.m_depthZlsControl;
		kick.sKickTACommon.ui32ISPBGObjDepth = submission.m_depthBackgroundValue;
		kick.sKickTACommon.ui32ISPBGObj = submission.m_depthBackgroundControl;
		kick.sKickTACommon.ui32ISPSceneBGObj = submission.m_depthBackgroundControl;
		// PVR signals an attached depth buffer through the kick flags (opengles1/sgxif.c
		// sets DEPTHBUFFER whenever sISPZLoadBase is non-zero); the depth path is rejected
		// or renders black without it.
		kick.sKickTACommon.ui32KickFlags |= SGX_KICKTA_FLAGS_DEPTHBUFFER;
	}

	if (submission.m_stencilEnabled != 0u)
	{
		// Separate S8 stencil plane: stencil bases carry bit0=enable via bSeperateStencil*,
		// the ZLS control gains SLOADEN|SSTOREEN and the kick must set STENCILBUFFER.
		// Packed S8D24 keeps the stencil in the depth words: no separate base (address 0,
		// bSeperate* false); a separate S8 plane sets the base and the separate flags.
		kick.sKickTACommon.sISPStencilLoadBase.uiAddr = submission.m_stencilSurfaceAddress;
		kick.sKickTACommon.sISPStencilStoreBase.uiAddr = submission.m_stencilSurfaceAddress;
		kick.sKickTACommon.bSeperateStencilLoad =
			submission.m_stencilSurfaceAddress != 0u ? IMG_TRUE : IMG_FALSE;
		kick.sKickTACommon.bSeperateStencilStore =
			submission.m_stencilSurfaceAddress != 0u ? IMG_TRUE : IMG_FALSE;
		kick.sKickTACommon.ui32ZLSCtl |= submission.m_stencilZlsBits;
		kick.sKickTACommon.ui32ISPBGObj = submission.m_stencilBackgroundControl;
		kick.sKickTACommon.ui32ISPSceneBGObj = submission.m_stencilBackgroundControl;
		kick.sKickTACommon.ui32KickFlags |= SGX_KICKTA_FLAGS_STENCILBUFFER;
	}

	// 5) Re-validate every device address that made it into the kick struct (the writers
	// could have mis-encoded a base); handles are not addresses.
	const uint32_t streamBytes = sink.getUsedWords() * 4u;
	const uint32_t expectedStreamBase = m_vdmStream.m_gpu + streamSlotOffset;
	if (kick.sKickTACommon.sTABufferCtlStreamBase.uiAddr != expectedStreamBase ||
		!m_memory.validateDeviceRange(expectedStreamBase, streamBytes))
	{
		SGXL_LOG_ERROR("sgxl::Driver: filled kick has an invalid VDM stream base 0x%08X",
			kick.sKickTACommon.sTABufferCtlStreamBase.uiAddr);
		if (pendingValid)
		{
			m_notifications.release(pendingNotification);
			pendingValid = false;
		}
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	if (submission.m_colourEnabled != 0u &&
		(kick.sKickTACommon.ui32EDMPixelPDSAddr != submission.m_edmPixelPdsAddress ||
			!m_memory.validateDeviceRange(kick.sKickTACommon.ui32EDMPixelPDSAddr,
				submission.m_edmPixelPdsDataSize << 4)))
	{
		SGXL_LOG_ERROR("sgxl::Driver: filled kick has an invalid EDM pixel PDS address "
			"0x%08X", kick.sKickTACommon.ui32EDMPixelPDSAddr);
		if (pendingValid)
		{
			m_notifications.release(pendingNotification);
			pendingValid = false;
		}
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	if (wantCompletion &&
		!m_memory.validateDeviceRange(statusUpdate.m_statusDeviceAddress, 4u))
	{
		SGXL_LOG_ERROR("sgxl::Driver: completion status address is not mapped");
		m_notifications.release(pendingNotification);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	if (kick.sKickTACommon.ui32NumTAStatusVals != bindings.m_taStatusUpdateCount ||
		kick.sKickTACommon.ui32Num3DStatusVals != bindings.m_3dStatusUpdateCount)
	{
		SGXL_LOG_ERROR("sgxl::Driver: kick status counts mismatch (%u/%u vs %u/%u)",
			kick.sKickTACommon.ui32NumTAStatusVals,
			kick.sKickTACommon.ui32Num3DStatusVals, bindings.m_taStatusUpdateCount,
			bindings.m_3dStatusUpdateCount);
		if (pendingValid)
		{
			m_notifications.release(pendingNotification);
			pendingValid = false;
		}
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}

#ifdef SGXL_OPTION_KICK_DRY_RUN
	// Dry run: dump the complete kick struct (first 70 u32 words cover the
	// frame-0 recipe table) and the stream, then stop before the firmware call.
	{
		if (submission.m_frameIndex <= 1u)
		{
			SGXL_LOG_INFO("sgxl::Driver: kick offsets (words): kickFlags=%u BGObjWH=%u/%u "
				"EDM=%u spec=%u streamBase=%u bgObjDepth=%u",
				(uint32_t)(offsetof(SGX_KICKTA, sKickTACommon.ui32KickFlags) / 4u),
				(uint32_t)(offsetof(SGX_KICKTA, sKickTACommon.ui32BGObjWidth) / 4u),
				(uint32_t)(offsetof(SGX_KICKTA, sKickTACommon.ui32BGObjHeight) / 4u),
				(uint32_t)(offsetof(SGX_KICKTA, sKickTACommon.ui32EDMPixelPDSAddr) / 4u),
				(uint32_t)(offsetof(SGX_KICKTA, sKickTACommon.aui32SpecObject) / 4u),
				(uint32_t)(offsetof(SGX_KICKTA, sKickTACommon.sTABufferCtlStreamBase) / 4u),
				(uint32_t)(offsetof(SGX_KICKTA, sKickTACommon.ui32ISPBGObjDepth) / 4u));
		}
		uint32_t rawWords[189];
		memcpy(rawWords, &kick, sizeof(rawWords));
		const bool verboseDump = submission.m_frameIndex <= 1u;
		// Compact dump: the recipe fields that are most likely to differ + handles.
		const uint32_t dumpWords[] = { 0u, 1u, 6u, 7u, 8u, 27u, 28u, 29u, 55u, 57u, 58u, 59u,
			60u, 61u, 62u, 63u, 64u, 65u, 186u, 187u, 188u };
		if (verboseDump)
		{
			for (uint32_t d = 0; d < (uint32_t)(sizeof(dumpWords) / sizeof(dumpWords[0]));
				d++)
			{
				const uint32_t i = dumpWords[d];
				SGXL_LOG_INFO("sgxl::Driver: KICKW[%03u] = 0x%08X", i, rawWords[i]);
			}
		}
		// Generated-path comparison: dump the complete kick for frame 0 so the semantic
		// fields can be diffed against a reference PVR kick packet.
		if (submission.m_frameIndex <= 1u)
		{
			for (uint32_t i = 0; i + 3u < 189u; i += 4u)
			{
				SGXL_LOG_INFO("sgxl::Driver: KICKD[%03u] %08X %08X %08X %08X", i,
					rawWords[i], rawWords[i + 1u], rawWords[i + 2u], rawWords[i + 3u]);
			}
		}
	}
	// Dry run: log the exact stream/kick for frame 0 and stop before the firmware call.
	if (submission.m_frameIndex > 1u)
	{
		m_kickCount++;
		m_streamSlot = (m_streamSlot + 1u) % kg_vdmRingSlots;
		m_stateSlot = (m_stateSlot + 1u) & 1u;
		return true;
	}
	SGXL_LOG_INFO("sgxl::Driver: KICK DRY RUN flags=0x%08X streamBase=0x%08X words=%u "
		"hRC=0x%08X hRT=0x%08X edm=0x%08X/%u/0x%X spec={0x%08X,0x%08X,0x%08X} "
		"status=%u/%u draws=%u terminate=%u", kick.sKickTACommon.ui32KickFlags,
		kick.sKickTACommon.sTABufferCtlStreamBase.uiAddr, sink.getUsedWords(),
		(uint32_t)(size_t)kick.hRenderContext, (uint32_t)(size_t)kick.hRTDataSet,
		kick.sKickTACommon.ui32EDMPixelPDSAddr,
		kick.sKickTACommon.ui32EDMPixelPDSDataSize,
		kick.sKickTACommon.ui32EDMPixelPDSInfo, kick.sKickTACommon.aui32SpecObject[0],
		kick.sKickTACommon.aui32SpecObject[1], kick.sKickTACommon.aui32SpecObject[2],
		kick.sKickTACommon.ui32NumTAStatusVals,
		kick.sKickTACommon.ui32Num3DStatusVals, submission.m_primitiveCount,
		submission.m_terminate);
	{
		const uint32_t *words = (const uint32_t *)((uint8_t *)m_vdmStream.m_cpu +
			streamSlotOffset);
		for (uint32_t i = 0; i < sink.getUsedWords() && i < 32u; i++)
		{
			SGXL_LOG_INFO("sgxl::Driver: VDM[%02u] = 0x%08X", i, words[i]);
		}
	}
	m_kickCount++;
	m_streamSlot = (m_streamSlot + 1u) % kg_vdmRingSlots;
	m_stateSlot = (m_stateSlot + 1u) & 1u;
	return true;
#else
	// 6) Submit the complete TA job.
	{
		PVRSRV_DEV_DATA devData = makeDevData(m_connection, m_deviceCookie);
		SGX_KICKTA_OUTPUT output;
		PVRSRV_ERROR error;
		memset(&output, 0, sizeof(output));
		SGXL_LOG_DEBUG("sgxl::Driver: calling SGXKickTA flags=0x%08X stream=0x%08X "
			"words=%u", kick.sKickTACommon.ui32KickFlags,
			kick.sKickTACommon.sTABufferCtlStreamBase.uiAddr, sink.getUsedWords());
		PVRSRV_CLIENT_SYNC_INFO *renderSurfaceSyncPtr = 0;
		void *renderSyncObject = 0;
		if (submission.m_renderSyncIndex < kg_displaySyncCount)
		{
			renderSyncObject = m_displaySyncObjects[submission.m_renderSyncIndex];
		}
		if (renderSyncObject == 0)
		{
			renderSyncObject = m_renderSurfaceSyncObject;
		}
		if (renderSyncObject != 0)
		{
			// The kernel bridge copies the 4-byte kernel sync-info handle out of the
			// pointed-to value and inserts the render surface dependency for this kick
			// (same convention as gxm's fragmentSyncObject: context_kick.c:199-200,
			// bridged_sgx_bridge_sce.c:999-1010). The pointer must stay valid until the
			// synchronous SGXKickTA bridge call returns, so a stack local is enough.
			renderSurfaceSyncPtr =
				(PVRSRV_CLIENT_SYNC_INFO *)(uintptr_t)(uint32_t)(uintptr_t)renderSyncObject;
			kick.ppsRenderSurfSyncInfo = &renderSurfaceSyncPtr;
		}
		// Kick packet/stream dump is debug-only: skip the 756-byte struct copy, the sequence
		// increment and both dump helpers when the flag file is absent (normal runs).
		if (kickDumpEnabled())
		{
			// Copy instead of aliasing the struct as uint32_t words (keeps strict-aliasing
			// clean and the kick layout is statically asserted to be 189 words).
			uint32_t kickWords[189];
			memcpy(kickWords, &kick, sizeof(kickWords));
			const uint32_t dumpSequence = ++m_kickDumpSequence;
			kickDump(kickWords, 189u, dumpSequence,
				kick.sKickTACommon.ui32KickFlags);
			{
				SGXL_LOG_INFO("sgxl KICKFIELD seq=%u flags=0x%08X mteCtrl=0x%08X useStore=0x%08X useLoad=0x%08X "
					"ispCull=0x%08X ispPerp=0x%08X ipfMisc=0x%08X dblParts=0x%08X triSplit=0x%08X "
					"maxDraw=%u primSplit=%u spec=%08X/%08X/%08X bgW=%u bgH=%u bgObj=0x%08X bgDepth=0x%08X "
					"dbias=0x%08X validId=0x%08X zls=0x%08X pixelBE=0x%08X edm=0x%08X/%u/%08X",
					(unsigned)dumpSequence,
					(unsigned)kick.sKickTACommon.ui32KickFlags,
					(unsigned)kick.sKickTACommon.ui32MTECtrl,
					(unsigned)kick.sKickTACommon.ui32USEStoreRange,
					(unsigned)kick.sKickTACommon.ui32USELoadRedirect,
					(unsigned)kick.sKickTACommon.ui32ISPCullValue,
					(unsigned)kick.sKickTACommon.ui32ISPPerpendicular,
					(unsigned)kick.sKickTACommon.ui32ISPIPFMisc,
					(unsigned)kick.sKickTACommon.ui32DoublePixelPartitions,
					(unsigned)kick.sKickTACommon.ui32TriangleSplitPixelThreshold,
					(unsigned)kick.sKickTACommon.ui16MaxDrawCallsPerCore,
					(unsigned)kick.sKickTACommon.ui16PrimitiveSplitThreshold,
					(unsigned)kick.sKickTACommon.aui32SpecObject[0],
					(unsigned)kick.sKickTACommon.aui32SpecObject[1],
					(unsigned)kick.sKickTACommon.aui32SpecObject[2],
					(unsigned)kick.sKickTACommon.ui32BGObjWidth,
					(unsigned)kick.sKickTACommon.ui32BGObjHeight,
					(unsigned)kick.sKickTACommon.ui32ISPBGObj,
					(unsigned)kick.sKickTACommon.ui32ISPBGObjDepth,
					(unsigned)kick.sKickTACommon.ui32ISPDBias,
					(unsigned)kick.sKickTACommon.ui32ISPValidId,
					(unsigned)kick.sKickTACommon.ui32ZLSCtl,
					(unsigned)kick.sKickTACommon.ui32PixelBE,
					(unsigned)kick.sKickTACommon.ui32EDMPixelPDSAddr,
					(unsigned)kick.sKickTACommon.ui32EDMPixelPDSDataSize,
					(unsigned)kick.sKickTACommon.ui32EDMPixelPDSInfo);
			}
			kickDumpStream((const uint32_t *)((const uint8_t *)m_vdmStream.m_cpu +
					streamSlotOffset), sink.getUsedWords(), dumpSequence);
		}
		SGX_KICKTA *submitKick = &kick;
		if (m_kickSubmitCpu != 0 && m_kickSubmitSize >= (uint32_t)sizeof(SGX_KICKTA))
		{
			memcpy(m_kickSubmitCpu, &kick, sizeof(SGX_KICKTA));
			submitKick = (SGX_KICKTA *)m_kickSubmitCpu;
			// The PDS update list pointer must reference the copied kick struct.
			submitKick->psHWBgObjPrimPDSUpdateList =
				submitKick->sKickTACommon.aui32SpecObject;
		}
		error = SGXKickTA(&devData, submitKick, &output, 0, 0);

		SGXL_LOG_DEBUG("sgxl::Driver: SGXKickTA returned 0x%08X", (uint32_t)error);
		if (error != PVRSRV_OK)
		{
			SGXL_LOG_ERROR("sgxl::Driver: SGXKickTA failed 0x%08X (flags=0x%08X "
				"stream=0x%08X words=%u)", (uint32_t)error,
				kick.sKickTACommon.ui32KickFlags,
				kick.sKickTACommon.sTABufferCtlStreamBase.uiAddr,
				sink.getUsedWords());
			if (wantCompletion)
			{
				m_notifications.release(pendingNotification);
				if (taNotificationValid)
				{
					m_notifications.release(taNotification);
				}
			}
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
		if (output.bSPMOutOfMemEvent != 0)
		{
			SGXL_LOG_WARN("sgxl::Driver: kick reported SPM out-of-memory");
		}
	}
	// Record the completion token as in-flight; no wait here (async submission).
	uint32_t submittedToken = 0u;
	if (pendingValid)
	{
		if (m_inFlightCount >= kg_maxKickTokens)
		{
			SGXL_LOG_ERROR("sgxl::Driver: in-flight kick table full");
			m_notifications.release(pendingNotification);
			if (taNotificationValid)
			{
				m_notifications.release(taNotification);
			}
			return reportFailure(SGXL_ERROR_BACKEND) != 0;
		}
		for (uint32_t i = 0; i < kg_maxKickTokens; i++)
		{
			if (m_inFlight[i].m_valid != 0u)
			{
				continue;
			}
			m_inFlight[i].m_tokenId = m_nextTokenId++;
			m_inFlight[i].m_notification = pendingNotification;
			m_inFlight[i].m_taNotification = taNotification;
			m_inFlight[i].m_taValid = 1u;
			m_inFlight[i].m_streamSlot = kickStreamSlot;
			m_inFlight[i].m_stateSlot = kickStateSlot;
			m_inFlight[i].m_valid = 1u;
			m_inFlightCount++;
			submittedToken = m_inFlight[i].m_tokenId;
			m_streamSlotToken[kickStreamSlot] = submittedToken;
			m_stateSlotToken[kickStateSlot] = submittedToken;
			m_lastTokenId = submittedToken;
			break;
		}
	}
	// This kick carried TQ3D_SYNC and therefore ordered itself after any prior PTLA transfer:
	// clear the pending flag so later kicks do not keep paying the transfer-queue sync (the
	// next PTLA transfer sets it again before the next kick).
	m_transferQueueDirty = 0u;
	m_kickCount++;
	m_streamSlot = (m_streamSlot + 1u) % kg_vdmRingSlots;
	m_stateSlot = (m_stateSlot + 1u) & 1u;
	SGXL_LOG_DEBUG("sgxl::Driver: kick %u submitted async (flags=0x%08X stream=0x%08X "
		"words=%u draws=%u terminate=%u token=%u inFlight=%u)", m_kickCount,
		kick.sKickTACommon.ui32KickFlags,
		kick.sKickTACommon.sTABufferCtlStreamBase.uiAddr, sink.getUsedWords(),
		submission.m_primitiveCount, submission.m_terminate, submittedToken,
		m_inFlightCount);
	return true;
#endif
}

bool Driver::pollIdle()
{
	if (m_inFlightCount == 0u)
	{
		return true;
	}
	for (uint32_t i = 0; i < kg_maxKickTokens; i++)
	{
		if (m_inFlight[i].m_valid != 0u &&
			!m_notifications.isSignaled(m_inFlight[i].m_notification))
		{
			return false;
		}
	}
	for (uint32_t i = 0; i < kg_maxKickTokens; i++)
	{
		if (m_inFlight[i].m_valid == 0u)
		{
			continue;
		}
		m_notifications.release(m_inFlight[i].m_notification);
		if (m_inFlight[i].m_taValid != 0u)
		{
			m_notifications.release(m_inFlight[i].m_taNotification);
		}
		if (m_inFlight[i].m_streamSlot < kg_vdmRingSlots)
		{
			m_streamSlotToken[m_inFlight[i].m_streamSlot] = 0u;
		}
		if (m_inFlight[i].m_stateSlot < 2u)
		{
			m_stateSlotToken[m_inFlight[i].m_stateSlot] = 0u;
		}
		memset(&m_inFlight[i], 0, sizeof(m_inFlight[i]));
	}
	m_inFlightCount = 0;
	m_pendingNotificationValid = 0;
	SGXL_LOG_DEBUG("sgxl::Driver: pollIdle reaped all completed kick tokens");
	return true;
}

bool Driver::finish(uint32_t timeoutUs)
{
	// glFinish semantics: wait every outstanding asynchronous kick token.
	bool allSignaled = true;
	for (uint32_t i = 0; i < kg_maxKickTokens; i++)
	{
		if (m_inFlight[i].m_valid == 0u)
		{
			continue;
		}
		const bool signaled = m_notifications.wait(m_inFlight[i].m_notification, timeoutUs);
		if (!signaled)
		{
			allSignaled = false;
			SGXL_LOG_ERROR("sgxl::Driver: kick token %u completion timeout (%u us); "
				"buffers must not be reused yet", m_inFlight[i].m_tokenId, timeoutUs);
		}
		if (signaled)
		{
			m_notifications.release(m_inFlight[i].m_notification);
			if (m_inFlight[i].m_taValid != 0u)
			{
				m_notifications.release(m_inFlight[i].m_taNotification);
			}
			if (m_inFlight[i].m_streamSlot < kg_vdmRingSlots)
			{
				m_streamSlotToken[m_inFlight[i].m_streamSlot] = 0u;
			}
			if (m_inFlight[i].m_stateSlot < 2u)
			{
				m_stateSlotToken[m_inFlight[i].m_stateSlot] = 0u;
			}
			memset(&m_inFlight[i], 0, sizeof(m_inFlight[i]));
		}
	}
	if (allSignaled)
	{
		m_inFlightCount = 0;
		m_pendingNotificationValid = 0;
		SGXL_LOG_DEBUG("sgxl::Driver: finish: all kick tokens completed");
	}
	return allSignaled;
}

bool Driver::waitToken(uint32_t token, uint32_t timeoutUs)
{
	if (token == 0u)
	{
		return true;
	}
	for (uint32_t i = 0; i < kg_maxKickTokens; i++)
	{
		if (m_inFlight[i].m_valid == 0u || m_inFlight[i].m_tokenId != token)
		{
			continue;
		}
		const bool signaled = m_notifications.wait(m_inFlight[i].m_notification, timeoutUs);
		if (!signaled)
		{
			SGXL_LOG_ERROR("sgxl::Driver: token %u completion timeout (%u us)", token,
				timeoutUs);
			return false;
		}
		m_notifications.release(m_inFlight[i].m_notification);
		if (m_inFlight[i].m_taValid != 0u)
		{
			m_notifications.release(m_inFlight[i].m_taNotification);
		}
		if (m_inFlight[i].m_streamSlot < kg_vdmRingSlots)
		{
			m_streamSlotToken[m_inFlight[i].m_streamSlot] = 0u;
		}
		if (m_inFlight[i].m_stateSlot < 2u)
		{
			m_stateSlotToken[m_inFlight[i].m_stateSlot] = 0u;
		}
		if (m_inFlight[i].m_tokenId == m_lastTokenId)
		{
			m_lastTokenId = 0u;
		}
		memset(&m_inFlight[i], 0, sizeof(m_inFlight[i]));
		m_inFlightCount--;
		return true;
	}
	return true; // already retired
}

// ---------------------------------------------------------------------------
// Render-target dataset binding (SGXAddRenderTarget/RemoveRenderTarget)
// ---------------------------------------------------------------------------

bool Driver::addRenderTarget(RenderTarget &renderTarget)
{
	PVRSRV_DEV_DATA devData;
	PVRSRV_ERROR error;
	SGX_ADDRENDTARG addrEndTarg;
	IMG_HANDLE hRTDataSet = 0;

	if (m_state == 0 || m_renderContext == 0 || !renderTarget.isInitialized())
	{
		SGXL_LOG_ERROR("sgxl::Driver: addRenderTarget: driver/RT not initialized");
		return reportFailure(SGXL_ERROR_NOT_INITIALIZED) != 0;
	}
	memset(&addrEndTarg, 0, sizeof(addrEndTarg));
	if (!renderTarget.buildAddrEndTarg(&addrEndTarg, (uint32_t)sizeof(addrEndTarg)))
	{
		SGXL_LOG_ERROR("sgxl::Driver: addRenderTarget: ADDRENDTARG population failed");
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	devData = makeDevData(m_connection, m_deviceCookie);
	error = SGXAddRenderTarget(&devData, &addrEndTarg, &hRTDataSet);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: SGXAddRenderTarget failed 0x%08X",
			(uint32_t)error);
		return reportFailure(SGXL_ERROR_BACKEND) != 0;
	}
	renderTarget.setRTDataSetHandle((uint32_t)(size_t)hRTDataSet);
	SGXL_LOG_INFO("sgxl::Driver: render-target dataset 0x%08X (%ux%u, %u scenes)",
		renderTarget.getRTDataSetHandle(), renderTarget.getWidth(),
		renderTarget.getHeight(), 1u);
	return true;
}

void Driver::removeRenderTarget(uint32_t rtDataSetHandle)
{
	PVRSRV_DEV_DATA devData;
	PVRSRV_ERROR error;

	if (m_state == 0 || m_renderContext == 0 || rtDataSetHandle == 0)
	{
		return;
	}
	devData = makeDevData(m_connection, m_deviceCookie);
	error = SGXRemoveRenderTarget(&devData, (IMG_HANDLE)(size_t)m_renderContext,
		(IMG_HANDLE)(size_t)rtDataSetHandle);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_WARN("sgxl::Driver: SGXRemoveRenderTarget 0x%08X rc=0x%08X",
			rtDataSetHandle, (uint32_t)error);
	}
}

// ---------------------------------------------------------------------------
// DeviceMemOps: firmware bindings used by sgxl::DeviceMemory
// ---------------------------------------------------------------------------

uint32_t Driver::getKernelMemBlockType(mem::Type type)
{
	switch (type)
	{
	case mem::kTypeRam:
		return SCE_KERNEL_MEMBLOCK_TYPE_USER_RW;
	case mem::kTypeCdram:
		return SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW;
	case mem::kTypePhycont:
		return SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW;
	default:
		return 0;
	}
}

bool Driver::opAllocMemBlock(void *context, mem::Type type, const char *name, uint32_t size,
	uint32_t alignment, void **cpuBase, int32_t *uid)
{
	SGXL_UNUSED(alignment); // granularity is enforced by DeviceMemory; base alignment is
	                        // provided by sceKernelAllocMemBlock for the block types used
	Driver *self = static_cast<Driver *>(context);
	uint32_t blockType = getKernelMemBlockType(type);
	SceUID blockUid;
	void *base = 0;

	if (self == 0 || cpuBase == 0 || uid == 0 || blockType == 0)
	{
		return false;
	}
	blockUid = sceKernelAllocMemBlock(name != 0 ? name : "sgxl_block", blockType, size, NULL);
	if (blockUid <= 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: memblock '%s' alloc failed 0x%08X",
			name != 0 ? name : "sgxl_block", (uint32_t)blockUid);
		return false;
	}
	if (sceKernelGetMemBlockBase(blockUid, &base) < 0 || base == 0)
	{
		sceKernelFreeMemBlock(blockUid);
		SGXL_LOG_ERROR("sgxl::Driver: memblock '%s' base failed",
			name != 0 ? name : "sgxl_block");
		return false;
	}
	*cpuBase = base;
	*uid = (int32_t)blockUid;
	return true;
}

void Driver::opFreeMemBlock(void *context, int32_t uid)
{
	SGXL_UNUSED(context);
	if (uid > 0)
	{
		sceKernelFreeMemBlock((SceUID)uid);
	}
}

bool Driver::opAllocMemBlockEx(void *context, uint32_t blockKind, const char *name,
	uint32_t size, uint32_t alignment, void **cpuBase, int32_t *uid)
{
	SGXL_UNUSED(alignment);
	SGXL_UNUSED(context);
	uint32_t blockType;
	SceUID blockUid;
	void *base = 0;

	switch (blockKind)
	{
	case kMemBlockCdram:
		blockType = SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW;
		break;
	case kMemBlockMainCached:
		blockType = SCE_KERNEL_MEMBLOCK_TYPE_USER_RW;
		break;
	case kMemBlockMainUncached:
		blockType = SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE;
		break;
	case kMemBlockPhycontCached:
		blockType = SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW;
		break;
	case kMemBlockPhycontUncached:
		blockType = SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW;
		break;
	default:
		SGXL_LOG_ERROR("sgxl::Driver: unknown memblock kind %u", blockKind);
		return false;
	}
	if (cpuBase == 0 || uid == 0)
	{
		return false;
	}
	blockUid = sceKernelAllocMemBlock(name != 0 ? name : "sgxl_block", blockType, size, NULL);
	if (blockUid <= 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: memblock '%s' alloc failed 0x%08X",
			name != 0 ? name : "sgxl_block", (uint32_t)blockUid);
		return false;
	}
	if (sceKernelGetMemBlockBase(blockUid, &base) < 0 || base == 0)
	{
		sceKernelFreeMemBlock(blockUid);
		SGXL_LOG_ERROR("sgxl::Driver: memblock '%s' base failed",
			name != 0 ? name : "sgxl_block");
		return false;
	}
	*cpuBase = base;
	*uid = (int32_t)blockUid;
	return true;
}

bool Driver::opRegisterMemBlock(void *context, int32_t uid, uint32_t unmapFromCpu,
	uint32_t *procRef)
{
	Driver *self = static_cast<Driver *>(context);
	PVRSRV_DEV_DATA devData;
	PVRSRV_ERROR error;
	IMG_SID group;

	if (self == 0 || procRef == 0 || uid <= 0)
	{
		return false;
	}
	devData = makeDevData(self->m_connection, self->m_deviceCookie);
	group = *procRef; // in: requested group (0 = fresh); out: assigned group
	error = PVRSRVMapMemoryToGpuByUID(&devData, (SceUID)uid, &group,
		unmapFromCpu != 0 ? IMG_TRUE : IMG_FALSE);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: register memblock 0x%08X failed 0x%08X",
			(uint32_t)uid, (uint32_t)error);
		return false;
	}
	*procRef = group;
	return true;
}

void Driver::opUnregisterMemBlock(void *context, int32_t uid)
{
	Driver *self = static_cast<Driver *>(context);
	PVRSRV_DEV_DATA devData;
	PVRSRV_ERROR error;

	if (self == 0 || uid <= 0 || self->m_connection == 0)
	{
		return;
	}
	devData = makeDevData(self->m_connection, self->m_deviceCookie);
	error = PVRSRVUnmapMemoryFromGpuByUID(&devData, (SceUID)uid);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_WARN("sgxl::Driver: unregister memblock 0x%08X rc=0x%08X",
			(uint32_t)uid, (uint32_t)error);
	}
}

bool Driver::opMapMemory(void *context, void *cpuBase, uint32_t size, uint32_t flags,
	GpuAddress *gpuAddr)
{
	Driver *self = static_cast<Driver *>(context);
	PVRSRV_DEV_DATA devData;
	IMG_DEV_VIRTADDR deviceAddress;
	PVRSRV_ERROR error;

	if (self == 0 || gpuAddr == 0 || cpuBase == 0 || size == 0 ||
		self->m_deviceMemContext == 0)
	{
		return false;
	}
	devData = makeDevData(self->m_connection, self->m_deviceCookie);
	memset(&deviceAddress, 0, sizeof(deviceAddress));
	error = PVRSRVMapMemoryToGpu(&devData, self->m_deviceMemContext, 0, size, 0,
		cpuBase, flags, &deviceAddress);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_ERROR("sgxl::Driver: PVRSRVMapMemoryToGpu cpu=0x%08X size=0x%08X "
			"flags=0x%08X rc=0x%08X", (uint32_t)(size_t)cpuBase, size, flags,
			(uint32_t)error);
		return false;
	}
	*gpuAddr = deviceAddress.uiAddr;
	return true;
}

void Driver::opUnmapMemory(void *context, void *cpuBase)
{
	Driver *self = static_cast<Driver *>(context);
	PVRSRV_DEV_DATA devData;
	PVRSRV_ERROR error;

	if (self == 0 || cpuBase == 0 || self->m_connection == 0)
	{
		return;
	}
	devData = makeDevData(self->m_connection, self->m_deviceCookie);
	error = PVRSRVUnmapMemoryFromGpu(&devData, cpuBase, 0, IMG_FALSE);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_WARN("sgxl::Driver: PVRSRVUnmapMemoryFromGpu cpu=0x%08X rc=0x%08X",
			(uint32_t)(size_t)cpuBase, (uint32_t)error);
	}
}

bool Driver::opAllocDeviceMem(void *context, uint32_t heapHandle, uint32_t flags,
	uint32_t size, uint32_t alignment, uint32_t procRef, void **cpuAddr,
	GpuAddress *gpuAddr, uint32_t *kernelMemHandle, uint32_t *memInfoHandle)
{
	Driver *self = static_cast<Driver *>(context);
	PVRSRV_DEV_DATA devData;
	PVRSRV_CLIENT_MEM_INFO *memInfo = 0;
	PVRSRV_ERROR error;

	if (self == 0 || cpuAddr == 0 || gpuAddr == 0 || memInfoHandle == 0 || size == 0)
	{
		return false;
	}
	// Device-memory allocations resolve through a memblock block group (the
	// PVRSRVAllocDeviceMem proc-ref argument); 0 is not a valid group. USSE code heaps
	// stay in the shared group (kernel CreateRenderContext also allocates there), while
	// general allocations use the private allocation group when available so they do
	// not consume the shared group's memblock space.
	if (procRef == 0)
	{
		bool usseHeap = false;
		for (uint32_t i = 0; i < self->m_usseHeapHandleCount; i++)
		{
			if (self->m_usseHeapHandles[i] == heapHandle)
			{
				usseHeap = true;
				break;
			}
		}
		procRef = (usseHeap || self->m_allocGroup == 0) ? self->m_memBlockProcRef :
			self->m_allocGroup;
	}
	devData = makeDevData(self->m_connection, self->m_deviceCookie);
	SGXL_LOG_INFO("sgxl::Driver: PVRSRVAllocDeviceMem heap=0x%08X size=%u align=%u "
		"flags=0x%08X group=0x%08X", heapHandle, size, alignment, flags, procRef);
	error = PVRSRVAllocDeviceMem(&devData, heapHandle, flags, size, alignment, procRef,
		&memInfo);
	if (error != PVRSRV_OK || memInfo == 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: PVRSRVAllocDeviceMem heap=0x%08X size=%u "
			"align=%u flags=0x%08X group=0x%08X rc=0x%08X", heapHandle, size,
			alignment, flags, procRef, (uint32_t)error);
		return false;
	}
	SGXL_LOG_INFO("sgxl::Driver: PVRSRVAllocDeviceMem ok cpu=0x%08X dev=0x%08X "
		"kernel=0x%08X size=0x%08X", (uint32_t)(size_t)memInfo->pvLinAddr,
		(uint32_t)memInfo->sDevVAddr.uiAddr, (uint32_t)memInfo->hKernelMemInfo,
		(uint32_t)memInfo->uAllocSize);
	*cpuAddr = memInfo->pvLinAddr;
	*gpuAddr = memInfo->sDevVAddr.uiAddr;
	if (kernelMemHandle != 0)
	{
		*kernelMemHandle = memInfo->hKernelMemInfo;
	}
	*memInfoHandle = (uint32_t)(size_t)memInfo;
	return true;
}

void Driver::opFreeDeviceMem(void *context, uint32_t memInfoHandle)
{
	Driver *self = static_cast<Driver *>(context);
	PVRSRV_DEV_DATA devData;
	PVRSRV_ERROR error;

	if (self == 0 || memInfoHandle == 0)
	{
		return;
	}
	devData = makeDevData(self->m_connection, self->m_deviceCookie);
	error = PVRSRVFreeDeviceMem(&devData,
		(PVRSRV_CLIENT_MEM_INFO *)(size_t)memInfoHandle);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_WARN("sgxl::Driver: PVRSRVFreeDeviceMem 0x%08X rc=0x%08X",
			memInfoHandle, (uint32_t)error);
	}
}

bool Driver::opAllocSyncInfo(void *context, uint32_t *syncInfoHandle,
	uint32_t *kernelSyncInfo)
{
	Driver *self = static_cast<Driver *>(context);
	PVRSRV_DEV_DATA devData;
	PVRSRV_CLIENT_SYNC_INFO *syncInfo = 0;
	PVRSRV_ERROR error;

	if (self == 0 || syncInfoHandle == 0)
	{
		return false;
	}
	devData = makeDevData(self->m_connection, self->m_deviceCookie);
	error = PVRSRVAllocSyncInfo(&devData, &syncInfo);
	if (error != PVRSRV_OK || syncInfo == 0)
	{
		SGXL_LOG_ERROR("sgxl::Driver: PVRSRVAllocSyncInfo rc=0x%08X", (uint32_t)error);
		return false;
	}
	*syncInfoHandle = (uint32_t)(size_t)syncInfo;
	if (kernelSyncInfo != 0)
	{
		*kernelSyncInfo = syncInfo->hKernelSyncInfo;
	}
	return true;
}

void Driver::opFreeSyncInfo(void *context, uint32_t syncInfoHandle)
{
	Driver *self = static_cast<Driver *>(context);
	PVRSRV_DEV_DATA devData;
	PVRSRV_ERROR error;

	if (self == 0 || syncInfoHandle == 0)
	{
		return;
	}
	devData = makeDevData(self->m_connection, self->m_deviceCookie);
	error = PVRSRVFreeSyncInfo(&devData,
		(PVRSRV_CLIENT_SYNC_INFO *)(size_t)syncInfoHandle);
	if (error != PVRSRV_OK)
	{
		SGXL_LOG_WARN("sgxl::Driver: PVRSRVFreeSyncInfo 0x%08X rc=0x%08X",
			syncInfoHandle, (uint32_t)error);
	}
}

} // namespace sgxl
