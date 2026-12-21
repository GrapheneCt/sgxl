#include "backend/streams/kick_builder.h"
#include "backend/hw_bits.h"

#include <stdio.h>
#include <string.h>

#include "utils/dbg.h"
#include "utils/runtime_options.h"

namespace sgxl
{
namespace streams
{

namespace
{

// Background-object PDS spec words from the PVR reference; the kick-builder
// self-test uses them, while real kicks patch the background-bundle words.
const uint32_t kProvenBackgroundSpecObject0 = 0x0900000Au;
const uint32_t kProvenBackgroundSpecObject1 = 0x08018000u;
const uint32_t kProvenBackgroundSpecObject2 = 0x11000007u;

void zeroBytes(void *memory, uint32_t size)
{
	// Called for the SGX_KICKTA struct (756 B) on every submit; stdlib memset is
	// NEON-optimised and handles small/unaligned sizes.
	if (memory != 0 && size != 0u)
	{
		memset(memory, 0, size);
	}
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

} // namespace

void fillDefaultKickHardwareState(KickHardwareState &state)
{
	zeroBytes(&state, sizeof(state));

	// Fixed default values (sgx_render_flip_test.c:1997-2047, no depth/stencil/mask memory).
	state.m_ispBGObjDepth = floatBits(1.0f);
	state.m_ispBGObj = SGXL_ISP_BG_OBJ_DEFAULT; // mask + bg-tag enable, retail default
	// libgxm leaves ISP_IPFMISC = 0 for a normal full kick (context_kick.c:165/204; 0x100 is
	// only OR-ed for a partial depth load). 0x000F0000 selects UPASSSTART=15 and costs GPU
	// time per frame; keep 0 here (fillKickTa overrides it as well).
	state.m_ispIPFMisc = 0u;
	state.m_ispPerpendicular = SGXL_ISP_PERPENDICULAR_DEFAULT; // context_init.c:158-164 default
	state.m_ispCullValue = SGXL_ISP_PERPENDICULAR_DEFAULT;
	state.m_ispZLoadBase = 0;
	state.m_ispZStoreBase = 0;
	state.m_ispStencilLoadBase = 0;
	state.m_ispStencilStoreBase = 0;
	state.m_zlsControl = 0;
	state.m_ispValidId = 0;
	state.m_ispDBias = SGXL_ISP_DBIAS_DEFAULT;
	state.m_ispSceneBGObj = SGXL_ISP_BG_OBJ_DEFAULT;
	state.m_edmPixelPdsAddress = 0;
	state.m_edmPixelPdsDataSize = 0;
	state.m_edmPixelPdsInfo = 0;
	state.m_pixelBE = 0;
	state.m_mteControl = SGXL_MTE_CONTROL_DEFAULT; // nearClipMode 0x80 | 0x22 (context_init.c)

	// gxmYuvProfileCoefficients[0] (context_kick.c:10-15).
	static const uint32_t kg_cscDefault[6] = { 39060052u, 596u, 67702583u, 241173297u,
		507641856u, 500564239u };
	for (uint32_t i = 0; i < 6; i++)
	{
		state.m_csc0[i] = kg_cscDefault[i];
		state.m_csc1[i] = kg_cscDefault[i];
	}
}

bool fillKickTa(const KickBindings &bindings, const KickHardwareState &hardware,
	SGX_KICKTA *kick)
{
	if (kick == 0)
	{
		return false;
	}

	if (bindings.m_streamBase == kInvalidGpuAddress || bindings.m_streamWordCount == 0)
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: invalid stream base/count");
		return false;
	}

	if (bindings.m_hRenderContext == 0 || bindings.m_hRTDataSet == 0)
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: missing render context / RT dataset");
		return false;
	}

	if (bindings.m_width == 0 || bindings.m_height == 0 ||
		bindings.m_width > 4096 || bindings.m_height > 4096)
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: invalid scene size %ux%u",
			bindings.m_width, bindings.m_height);
		return false;
	}

	if (bindings.m_taStatusUpdateCount > SGX_MAX_TA_STATUS_VALS ||
		bindings.m_3dStatusUpdateCount > SGX_MAX_3D_STATUS_VALS)
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: too many status values (%u/%u)",
			bindings.m_taStatusUpdateCount, bindings.m_3dStatusUpdateCount);
		return false;
	}

	zeroBytes(kick, sizeof(*kick));

	SGX_KICKTA_COMMON &common = kick->sKickTACommon;

	// Semantic flag composition (KICK_FAILURE_ANALYSIS.md section 5.3). Each bit names the
	// condition it follows; cache flushes are dirty-tracked instead of unconditional.
	uint32_t kickFlags = SGX_KICKTA_FLAGS_RESETTPC | SGX_KICKTA_FLAGS_KICKRENDER;
	if (bindings.m_firstKick != 0)
	{
		kickFlags |= SGX_KICKTA_FLAGS_FIRSTTAPROD;
	}

	if (bindings.m_colorEnabled != 0)
	{
		kickFlags |= SGX_KICKTA_FLAGS_COLOURALPHAVALID;
	}
	else if (bindings.m_zOnlyRender != 0)
	{
		kickFlags |= SGX_KICKTA_FLAGS_ZONLYRENDER;
	}
	else
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: kick must be either colour-enabled or z-only");
		return false;
	}

	const bool visResults = bindings.m_visTestResultAddress != kInvalidGpuAddress &&
		bindings.m_visTestResultAddress != 0;
	if (visResults)
	{
		if (bindings.m_visTestCount == 0)
		{
			SGXL_LOG_ERROR("sgxl::KickBuilder: visibility result buffer set with zero "
				"counter count");
			return false;
		}
		// GXM's fragment-kick flags 0x20|0x40: GETVISRESULTS enables the visibility result
		// addresses/count; DISABLE_ACCUMVISRESULTS keeps the microkernel's cross-core
		// accumulation pass off, because the user buffer is per-pixel-core and the CPU sums
		// the four regions (the layout GXM/VitaGL use).
		kickFlags |= SGX_KICKTA_FLAGS_GETVISRESULTS |
			SGX_KICKTA_FLAGS_DISABLE_ACCUMVISRESULTS;
	}
	else if (bindings.m_visTestCount != 0)
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: visibility count set without a result buffer");
		return false;
	}

	if (bindings.m_dirtyProgramMemory != 0)
	{
		kickFlags |= SGX_KICKTA_FLAGS_FLUSHDATACACHE | SGX_KICKTA_FLAGS_FLUSHPDSCACHE;
	}

	if (bindings.m_dirtyUsseHeap != 0)
	{
		kickFlags |= SGX_KICKTA_FLAGS_FLUSHUSECACHE;
	}

	if (bindings.m_tq3dSync != 0u)
	{
		// The kick touches resources the transfer queue (PTLA) was working on: wait for it.
		kickFlags |= SGX_KICKTA_FLAGS_TQ3D_SYNC;
	}

	if (bindings.m_terminate != 0)
	{
		kickFlags |= SGX_KICKTA_FLAGS_TERMINATE;
	}

	if (bindings.m_postRenderSlcFlush != 0)
	{
		// gxm's fragment kicks always carry this bit (0x44270063/0x44470063); it asks the
		// hardware to flush the surface data to memory after the render.
		kickFlags |= SGX_KICKTA_FLAGS_POST_RENDER_SLC_FLUSH;
	}

	kickFlags |= bindings.m_extraKickFlags;

	kickFlags = (kickFlags & ~bindings.m_kickFlagsOverrideMask) |
		(bindings.m_kickFlagsOverride & bindings.m_kickFlagsOverrideMask);

	if ((bindings.m_streamBase & 0xFu) != 0u)
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: stream base must be 16-byte aligned");
		return false;
	}

	if (bindings.m_streamStartsWithStateJob == 0)
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: an isolated kick must start with a state job");
		return false;
	}

	if (bindings.m_streamTerminate != 0)
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: proven recipe requires stream terminate = 0");
		return false;
	}

	if (bindings.m_renderSurfaceSyncInfo != 0)
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: kernel rejects invalid sync handle (0x95); "
			"render-surface sync info must be NULL");
		return false;
	}

	if (bindings.m_statusUpdatesEnabled == 0 &&
		(bindings.m_taStatusUpdateCount != 0 || bindings.m_3dStatusUpdateCount != 0))
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: status updates set without "
			"m_statusUpdatesEnabled");
		return false;
	}

	if (bindings.m_colorEnabled != 0 && bindings.m_allowNoEdm == 0 &&
		(bindings.m_edmPixelPdsAddress == 0 || bindings.m_edmPixelPdsDataSize == 0 ||
			bindings.m_edmPixelPdsInfo == 0))
	{
		SGXL_LOG_ERROR("sgxl::KickBuilder: colour-enabled kick requires the EDM pixel "
			"PDS program");
		return false;
	}

	if (bindings.m_colorEnabled != 0)
	{
		if (bindings.m_specObjectFromBackgroundBuilder == 0 ||
			(bindings.m_specObject[0] | bindings.m_specObject[1] |
				bindings.m_specObject[2]) == 0)
		{
			SGXL_LOG_ERROR("sgxl::KickBuilder: colour-enabled kick requires real "
				"background-object PDS state words");
			return false;
		}
	}

	common.ui32Frame = bindings.m_frameIndex;
	common.ui32KickFlags = kickFlags;

	common.ui32Scene = bindings.m_scene;
	common.ui32SceneFlags = bindings.m_sceneFlags;
	// libgxm's default scene tuning is secondaryMode=1 (context_init.c:157), which the kick
	// encodes as bPerQuadrantPixelSplit=1 (context_kick.c:224); match libgxm here.
	common.bPerQuadrantPixelSplit = IMG_TRUE;
	common.ui32TAScreenXMax = bindings.m_validRegionXMax;
	common.ui32TAScreenYMax = bindings.m_validRegionYMax;
	common.ui16MaxDrawCallsPerCore = (IMG_UINT16)bindings.m_maxDrawCallsPerCore;
	common.ui16PrimitiveSplitThreshold = (IMG_UINT16)bindings.m_primitiveSplitThreshold;
	// Hardware-layer state; the fixed constants below take precedence for the fields they set.
	common.ui32ISPIPFMisc = hardware.m_ispIPFMisc;
	common.ui32ISPPerpendicular = hardware.m_ispPerpendicular;
	common.ui32ISPCullValue = hardware.m_ispCullValue;
	common.sISPZLoadBase.uiAddr = hardware.m_ispZLoadBase;
	common.sISPZStoreBase.uiAddr = hardware.m_ispZStoreBase;
	common.sISPStencilLoadBase.uiAddr = hardware.m_ispStencilLoadBase;
	common.sISPStencilStoreBase.uiAddr = hardware.m_ispStencilStoreBase;
	common.bSeperateStencilLoad = hardware.m_separateStencilLoad != 0u ? IMG_TRUE : IMG_FALSE;
	common.bSeperateStencilStore = hardware.m_separateStencilStore != 0u ? IMG_TRUE : IMG_FALSE;
	common.ui32ZLSCtl = hardware.m_zlsControl;
	common.ui32ISPValidId = hardware.m_ispValidId;
	common.ui32ISPDBias = hardware.m_ispDBias;
	common.ui32ISPSceneBGObj = hardware.m_ispSceneBGObj;
	common.ui32EDMPixelPDSAddr = hardware.m_edmPixelPdsAddress;
	common.ui32EDMPixelPDSDataSize = hardware.m_edmPixelPdsDataSize;
	common.ui32EDMPixelPDSInfo = hardware.m_edmPixelPdsInfo;
	common.ui32PixelBE = hardware.m_pixelBE;
	common.ui32MTECtrl = hardware.m_mteControl;
	common.ui32ISPDBias = SGXL_ISP_DBIAS_DEFAULT;
	common.ui32ISPBGObjDepth = SGXL_ISP_BG_OBJ_DEPTH_DEFAULT;
	common.ui32ISPBGObj = SGXL_ISP_BG_OBJ_DEFAULT;
	common.ui32ISPSceneBGObj = SGXL_ISP_BG_OBJ_DEFAULT;
	common.ui32ISPPerpendicular = SGXL_ISP_PERPENDICULAR_DEFAULT;
	common.ui32ISPCullValue = SGXL_ISP_PERPENDICULAR_DEFAULT;
	// YUV CSC registers: GXM's default scene profiles are CSC0 = BT601 standard and
	// CSC1 = BT709 standard (ref/vita_re context_init.c yuvProfile[0]=0, [1]=1, values from
	// context_kick.c gxmYuvProfileCoefficients). Without these the YUV->RGB conversion is all
	// zero and every YUV texture samples as opaque black.
	common.ui32CSC0Coeff01 = 39060052u;   // BT601 standard
	common.ui32CSC0Coeff23 = 596u;
	common.ui32CSC0Coeff45 = 67702583u;
	common.ui32CSC0Coeff67 = 241173297u;
	common.ui32CSC0Coeff89 = 507641856u;
	common.ui32CSC0Coeff1011 = 500564239u;
	common.ui32CSC1Coeff01 = 39060052u;   // BT709 standard
	common.ui32CSC1Coeff23 = 596u;
	common.ui32CSC1Coeff45 = 70913939u;
	common.ui32CSC1Coeff67 = 250545046u;
	common.ui32CSC1Coeff89 = 504365056u;
	common.ui32CSC1Coeff1011 = 498991258u;
	common.ui32DoublePixelPartitions = bindings.m_doublePixelPartitions;
	common.ui32TriangleSplitPixelThreshold = 0;
	common.ui32USEStoreRange = 0;
	common.ui32USELoadRedirect = 0;
	common.ui32PixelBE = 0;
	common.ui32ISPValidId = 0;
	// SGX visibility-test results: only programmed when a real per-core result buffer is bound
	// (never a null address with GETVISRESULTS set). The kernel derives one result address per
	// pixel core as base + i*4*count; see core/query_state.h for the layout.
	common.sVisTestResultMem.uiAddr = visResults ? bindings.m_visTestResultAddress : 0;
	common.ui32VisTestCount = visResults ? bindings.m_visTestCount : 0;
	common.sTABufferCtlStreamBase.uiAddr = bindings.m_streamBase;
	common.sTABufferCtlStreamTerminate.uiAddr = bindings.m_streamTerminate;
	common.ui32NumSrcSyncs = 0;

	// Fixed kick values (VALIDATED_KICK_RECIPE.md section 1). These override any
	// hardware-state defaults; default 0 / 1000 are the PVR constants, while
	// SgxlOptions.primitive_split_threshold / max_draw_calls_per_core can tune the two
	// TA scheduling fields when the user asks for it.
	common.ui32TAScreenXMax = bindings.m_width - 1u;
	common.ui32TAScreenYMax = bindings.m_height - 1u;
	common.ui16MaxDrawCallsPerCore =
		(IMG_UINT16)(bindings.m_maxDrawCallsPerCore > 0xFFFFu ? 0xFFFFu
			: bindings.m_maxDrawCallsPerCore);
	common.ui16PrimitiveSplitThreshold =
		(IMG_UINT16)(bindings.m_primitiveSplitThreshold > 0xFFFFu ? 0xFFFFu
			: (bindings.m_primitiveSplitThreshold != 0u
				? bindings.m_primitiveSplitThreshold : 1000u));
	common.ui32ISPBGObjDepth = SGXL_ISP_BG_OBJ_DEPTH_DEFAULT;
	common.ui32ISPBGObj = SGXL_ISP_BG_OBJ_DEFAULT;
	// libgxm passes ISP_IPFMISC = 0 for a normal full kick (context_kick.c:165/204; 0x100 is
	// only set for partial depth loads). 0x000F0000 selects UPASSSTART=15 and costs GPU
	// time; keep the libgxm value.
	common.ui32ISPIPFMisc = 0u;
	common.ui32ISPPerpendicular = SGXL_ISP_PERPENDICULAR_DEFAULT;
	common.ui32ISPCullValue = SGXL_ISP_PERPENDICULAR_DEFAULT;
	common.ui32ZLSCtl = 0;
	common.ui32ISPValidId = 0;
	common.ui32ISPDBias = SGXL_ISP_DBIAS_DEFAULT;
	common.ui32ISPSceneBGObj = SGXL_ISP_BG_OBJ_DEFAULT;
	common.ui32EDMPixelPDSAddr = bindings.m_edmPixelPdsAddress;
	common.ui32EDMPixelPDSDataSize = bindings.m_edmPixelPdsDataSize;
	common.ui32EDMPixelPDSInfo = bindings.m_edmPixelPdsInfo;
	common.ui32PixelBE = 0;
	common.ui32MTECtrl = SGXL_MTE_CONTROL_DEFAULT; // gxm default: OPENGL | WCLAMPEN | threshold 2
	// (SGX543 applies FIX_HW_BRN_35498: NUM_PARTITIONS/bit8 must stay clear; gxm
	// nearClipMode 0x80 | 0x22 == 0xA2)
	common.sTABufferCtlStreamTerminate.uiAddr = 0;
	// Words 61/62: the BG object covers the whole scene; the TA generates the
	// background primitives from these dimensions (0 makes the hardware reject the
	// background object).
	common.ui32BGObjWidth = bindings.m_width;
	common.ui32BGObjHeight = bindings.m_height;
	common.ui32NumSrcSyncs = 0;
	for (uint32_t i = 0; i < 12; i++)
	{
		// CSC0/CSC1 coefficients are programmed explicitly below.
	}

	for (uint32_t i = 0; i < 3; i++)
	{
		common.aui32SpecObject[i] = bindings.m_specObject[i];
	}

	common.ui32NumTAStatusVals = bindings.m_statusUpdatesEnabled != 0 ?
		bindings.m_taStatusUpdateCount : 0;
	common.ui32Num3DStatusVals = bindings.m_statusUpdatesEnabled != 0 ?
		bindings.m_3dStatusUpdateCount : 0;

	for (uint32_t i = 0; i < 3; i++)
	{
		common.aui32SpecObject[i] = bindings.m_backgroundPdsState[i];
	}

	if (bindings.m_taStatusUpdates != 0)
	{
		for (uint32_t i = 0; i < bindings.m_taStatusUpdateCount; i++)
		{
			const KickStatusUpdate &update = bindings.m_taStatusUpdates[i];
			kick->asTAStatusUpdate[i].sCtlStatus.sStatusDevAddr.uiAddr =
				update.m_statusDeviceAddress;
			// The GPU writes this value on TA completion. Without it the notification
			// word stays 0 and every completion wait times out.
			kick->asTAStatusUpdate[i].sCtlStatus.ui32StatusValue = update.m_expectedValue;
			kick->asTAStatusUpdate[i].hKernelMemInfo = (IMG_SID)update.m_kernelMemHandle;
		}

		common.ui32NumTAStatusVals = bindings.m_taStatusUpdateCount;
	}

	if (bindings.m_3dStatusUpdates != 0)
	{
		for (uint32_t i = 0; i < bindings.m_3dStatusUpdateCount; i++)
		{
			const KickStatusUpdate &update = bindings.m_3dStatusUpdates[i];
			kick->as3DStatusUpdate[i].sCtlStatus.sStatusDevAddr.uiAddr =
				update.m_statusDeviceAddress;
			kick->as3DStatusUpdate[i].sCtlStatus.ui32StatusValue = update.m_expectedValue;
			kick->as3DStatusUpdate[i].hKernelMemInfo = (IMG_SID)update.m_kernelMemHandle;
		}

		common.ui32Num3DStatusVals = bindings.m_3dStatusUpdateCount;
	}

	kick->hTQContext = (IMG_HANDLE)(uintptr_t)bindings.m_hTQContext;
	kick->hRenderContext = (IMG_HANDLE)(uintptr_t)bindings.m_hRenderContext;
	kick->hRTDataSet = (IMG_HANDLE)(uintptr_t)bindings.m_hRTDataSet;
	kick->ppsRenderSurfSyncInfo = 0; // render-surface sync info stays NULL (kernel rejects non-null)
	kick->sPixEventUpdateDevAddr.uiAddr = 0;
	kick->psPixEventUpdateList = 0;
	if (bindings.m_colorEnabled != 0)
	{
		if (bindings.m_background == 0 || bindings.m_background->m_valid == 0)
		{
			SGXL_LOG_ERROR("sgxl::KickBuilder: colour-enabled kick requires a valid "
				"background object bundle");
			return false;
		}

		const BackgroundObjectBundle &bundle = *bindings.m_background;
		for (uint32_t i = 0; i < 3; i++)
		{
			common.aui32SpecObject[i] = bundle.m_specObject[i];
		}

		common.ui32BGObjWidth = bundle.m_bgWidth;
		common.ui32BGObjHeight = bundle.m_bgHeight;
		common.ui32EDMPixelPDSAddr = (uint32_t)bundle.m_edmPixelPdsAddress;
		common.ui32EDMPixelPDSDataSize = bundle.m_edmPixelPdsDataSize;
		common.ui32EDMPixelPDSInfo = bundle.m_edmPixelPdsInfo;
		common.ui32ISPBGObjDepth = bundle.m_ispBGObjDepth;
		common.ui32ISPBGObj = bundle.m_ispBGObj;
		common.ui32ISPSceneBGObj = bundle.m_ispSceneBGObj;
		common.ui32ZLSCtl = bundle.m_zlsControl;
		common.ui32KickFlags |= SGX_KICKTA_FLAGS_COLOURALPHAVALID;
	}

	// SgxlOptionsExt::background_object = 0 suppresses TA generation of the full-screen
	// background object (BG dimensions 0 means "no background primitives"). The background
	// object samples the colour surface and writes it back at the start of every kick, so it
	// is redundant when a full-screen colour clear in the same kick overwrites every pixel.
	if (runtime::ext().background_object == 0)
	{
		common.ui32BGObjWidth = 0;
		common.ui32BGObjHeight = 0;
	}

	kick->psHWBgObjPrimPDSUpdateList = common.aui32SpecObject;

	return true;
}

bool fillM1bKickTa(const KickBindings &bindings, const KickHardwareState &hardware,
	SGX_KICKTA *kick)
{
	// The clear kick uses the same recipe as any other kick: no status words, NULL surface
	// sync, fixed defaults.
	return fillKickTa(bindings, hardware, kick);
}

uint32_t runKickBuilderSelfChecks()
{
#if defined(SGXL_DEBUG)
	uint32_t failures = 0;
	KickBindings bindings;
	zeroBytes(&bindings, sizeof(bindings));
	KickHardwareState hardware;
	fillDefaultKickHardwareState(hardware);

	bindings.m_hRenderContext = 0x1A;
	bindings.m_hRTDataSet = 0x1B;
	bindings.m_streamBase = 0x40012000u;
	bindings.m_streamWordCount = 11;
	bindings.m_width = 960;
	bindings.m_height = 544;
	bindings.m_firstKick = 1;
	bindings.m_terminate = 1;
	bindings.m_colorEnabled = 1;
	bindings.m_dirtyProgramMemory = 1;
	bindings.m_dirtyUsseHeap = 1;
	bindings.m_specObjectFromBackgroundBuilder = 1;
	bindings.m_streamStartsWithStateJob = 1;
	bindings.m_edmPixelPdsAddress = 0x10000000u;
	bindings.m_edmPixelPdsDataSize = 3;
	bindings.m_edmPixelPdsInfo = 0x4000;
	bindings.m_specObject[0] = kProvenBackgroundSpecObject0;
	bindings.m_specObject[1] = kProvenBackgroundSpecObject1;
	bindings.m_specObject[2] = kProvenBackgroundSpecObject2;

	SGX_KICKTA kick;
	if (!fillKickTa(bindings, hardware, &kick))
	{
		return 1;
	}

	const SGX_KICKTA_COMMON &c = kick.sKickTACommon;
	if (c.ui32KickFlags != 0x0007020Fu || c.ui32BGObjWidth != 960 ||
		c.ui32BGObjHeight != 544 || c.ui32EDMPixelPDSAddr != 0x10000000u ||
		c.ui32EDMPixelPDSDataSize != 3 || c.ui32EDMPixelPDSInfo != 0x4000 ||
		c.ui32NumTAStatusVals != 0 || c.ui32Num3DStatusVals != 0 ||
		c.sTABufferCtlStreamTerminate.uiAddr != 0 || c.ui32ISPBGObj != 0x300 ||
		c.ui32MTECtrl != 0xA2 || c.ui32ISPBGObjDepth != SGXL_ISP_BG_OBJ_DEPTH_DEFAULT ||
		kick.ppsRenderSurfSyncInfo != 0 || kick.hTQContext != 0)
	{
		failures++;
	}

	bindings.m_renderSurfaceSyncInfo = (PVRSRV_CLIENT_SYNC_INFO **)(uintptr_t)0x10;
	if (fillKickTa(bindings, hardware, &kick))
	{
		failures++;
	}

	bindings.m_renderSurfaceSyncInfo = 0;
	bindings.m_statusUpdatesEnabled = 0;
	bindings.m_taStatusUpdateCount = 2;
	if (fillKickTa(bindings, hardware, &kick))
	{
		failures++;
	}

	bindings.m_taStatusUpdateCount = 0;
	bindings.m_edmPixelPdsInfo = 0;
	if (fillKickTa(bindings, hardware, &kick))
	{
		failures++;
	}

	return failures;
#else
	return 0;
#endif
}

} // namespace streams
} // namespace sgxl
