#ifndef SGXL_BACKEND_STREAMS_KICK_BUILDER_H
#define SGXL_BACKEND_STREAMS_KICK_BUILDER_H

#include "backend/pvr_service_headers.h"
#include "backend/streams/background.h"
#include "backend/streams/code_ref.h"
#include "utils/common_types.h"

// sgxl::streams::KickBuilder - fills SGX_KICKTA from hardware-layer bindings.
//
// This is the only streams component that exposes SDK types (SGX_KICKTA / SGX_STATUS_UPDATE),
// because SGXKickTA takes them. It performs no GPU calls: the driver integration fills a
// KickBindings record from Driver/RenderTarget/Display state, calls fillKickTa() and then
// submits the resulting SGX_KICKTA itself.
//
// Field semantics: docs/recon/06 sections 5.3-5.6 (field-by-field table), docs/recon/07
// sections 1.2, 1.4, 1.6, 2.3 (valid region, pass types, notifications) and
// docs/recon/08 (SGX client info).

namespace sgxl
{
namespace streams
{

// PVR_HWREGS equivalent: the per-kick ISP/PBE/MTE register words.
struct KickHardwareState
{
	uint32_t m_ispBGObjDepth;
	uint32_t m_ispBGObj;
	uint32_t m_ispIPFMisc;
	uint32_t m_ispPerpendicular;
	uint32_t m_ispCullValue;
	uint32_t m_ispZLoadBase;
	uint32_t m_ispZStoreBase;
	uint32_t m_ispStencilLoadBase;
	uint32_t m_ispStencilStoreBase;
	uint32_t m_separateStencilLoad;
	uint32_t m_separateStencilStore;
	uint32_t m_zlsControl;
	uint32_t m_ispValidId;
	uint32_t m_ispDBias;
	uint32_t m_ispSceneBGObj;
	uint32_t m_edmPixelPdsAddress;
	uint32_t m_edmPixelPdsDataSize;
	uint32_t m_edmPixelPdsInfo;
	uint32_t m_pixelBE;
	uint32_t m_mteControl;
	uint32_t m_csc0[6];             // gxmYuvProfileCoefficients[0] (context_kick.c:10-15)
	uint32_t m_csc1[6];
};

// One SGX_STATUS_UPDATE entry: a 32-bit status word in GPU memory plus its kernel handle.
// Maps 1:1 to the kernel GpuTransferStatus { statusAddress, statusValue, memoryHandle }
// (docs/recon/09 section 6, backend/sgx_status_layout.h SgxGpuTransferStatus).
//
// Clear path (docs/recon/10): the status words are the ring buffer read offsets, i.e.
// { gpuAddrOf(ring.readOffset), lastOffset, hKernelMemInfo } and the kick must carry
// ui32NumTAStatusVals = 2..3 and ui32Num3DStatusVals = 2..3. The driver fills these
// entries from NotificationPool slots (notify.h) or from its ring read-offset words.
struct KickStatusUpdate
{
	uint32_t m_statusDeviceAddress;   // GpuTransferStatus::statusAddress
	uint32_t m_kernelMemHandle;       // GpuTransferStatus::memoryHandle
	uint32_t m_expectedValue;         // GpuTransferStatus::statusValue (last offset)
};

// Clear-kick constants (docs/recon/10): the minimal kick uses TA and 3D status words
// to report ring consumption; 2 or 3 entries are used depending on the ring count.
static const uint32_t kg_m1bStatusUpdateCount = 3;

struct KickBindings
{
	uint32_t m_hDevCookie;
	uint32_t m_hRenderContext;
	uint32_t m_hRTDataSet;
	uint32_t m_hTQContext;              // 0 when no transfer context is in use

	GpuAddress m_streamBase;            // start of this job's VDM command stream
	uint32_t m_streamWordCount;
	// Address of the terminate word inside the stream. Retail libgxm leaves this unset (0)
	// in gxmContextKick (context_kick.c:247 only sets Base); do not guess end-of-buffer.
	GpuAddress m_streamTerminate;

	// Render surface write dependency. Points at the client sync-info slot used by the
	// kernel (PVRSRV_CLIENT_SYNC_INFO *); 0 disables the surface sync.
	PVRSRV_CLIENT_SYNC_INFO **m_renderSurfaceSyncInfo;

	const KickStatusUpdate *m_taStatusUpdates;
	uint32_t m_taStatusUpdateCount;
	const KickStatusUpdate *m_3dStatusUpdates;
	uint32_t m_3dStatusUpdateCount;

	uint32_t m_frameIndex;
	uint32_t m_scene;
	uint32_t m_sceneFlags;
	// Retail kick-flag inputs (context_kick.c:292-303): fragment kick and
	// lastKickVertexOnly are explicit; colour mode comes from m_colorEnabled.
	uint32_t m_fragment;
	uint32_t m_lastKickVertexOnly;
	uint32_t m_doublePixelPartitions;
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_validRegionXMax;         // valid region is scene-scoped (recon 07 C7)
	uint32_t m_validRegionYMax;
	uint32_t m_maxDrawCallsPerCore;
	uint32_t m_primitiveSplitThreshold;

	uint32_t m_firstKick;
	uint32_t m_terminate;
	uint32_t m_postRenderSlcFlush;
	uint32_t m_extraKickFlags;               // last kick of the scene
	uint32_t m_resetTPC;
	uint32_t m_colourAlphaValid;
	uint32_t m_flushDataCache;
	uint32_t m_flushPdsCache;
	uint32_t m_flushUseCache;
	uint32_t m_tq3dSync;                // requires m_hTQContext

	// PDS state words of the background object (mandatory hardware mechanism, recon 07 C4).
	uint32_t m_backgroundPdsState[3];

	// The three PBE/MTE state words of the foreground objects are delivered through the
	// VDM stream; this hook exists for mid-scene PBE patching.
	uint32_t *m_pbeUpdateList;
	uint32_t m_pbeUpdateListWords;

	// USSE code references + heap bases for the clear path (code_ref.h centralizes the
	// bank-relative address encoding; the program layer builds these).
	CodeRef m_emptyVertexProgram;    // fixed 0x50-byte vertex USSE program
	CodeRef m_backgroundProgram;     // fixed 0x40-byte background USSE program
	CodeRef m_regionFenceProgram;    // A5E331FA-generated region/state PDS block
	UsseHeapInfo m_usseHeaps;

	// Hardware background object bundle (streams/background.h). MANDATORY when
	// m_colorEnabled != 0 (colour-enabled kicks crash on hardware when the background
	// object words are zero); a colour-disabled kick may leave it null.
	const BackgroundObjectBundle *m_background;
	uint32_t m_colorEnabled;

	// Kick fields documented in docs/design/VALIDATED_KICK_RECIPE.md section 1.
	// Pixel-event PDS program: dev VA + data size (3 = bytes>>4) + info (0x4000).
	// Derived by the ProgramLayer from the fragment PDS program.
	uint32_t m_edmPixelPdsAddress;
	uint32_t m_edmPixelPdsDataSize;
	uint32_t m_edmPixelPdsInfo;
	// Hardware BG-object PDS state words (0x0900000A/0x08018000/0x11000007 for
	// PVR's pixel-event program; derived from the FPDS/PDS layout by ProgramLayer).
	uint32_t m_specObject[3];
	// Status updates are off in the default kick recipe; set only when intentionally syncing.
	uint32_t m_statusUpdatesEnabled;
	// Semantic flag inputs (validated by fillKickTa).
	uint32_t m_dirtyProgramMemory;      // CPU wrote PDS/command memory since last kick
	uint32_t m_dirtyUsseHeap;           // CPU wrote USSE code heap since last kick
	uint32_t m_zOnlyRender;             // z-only pass (mutually exclusive with colour)
	GpuAddress m_visTestResultAddress;  // 0 = no visibility test on this kick
	uint32_t m_visTestCount;
	uint32_t m_specObjectFromBackgroundBuilder; // specObject came from the background-object builder
	uint32_t m_streamStartsWithStateJob;        // stream starts with the MTE state job

	// Escape hatch for kicks that intentionally omit the EDM pixel PDS.
	uint32_t m_allowNoEdm;

	// Retail kick flags (context_kick.c:292-305) override the composed flags.
	// 'mask' selects the bits replaced; 0 leaves the composed value untouched.
	uint32_t m_kickFlagsOverride;
	uint32_t m_kickFlagsOverrideMask;
};

// Fills KickHardwareState with the default display-kick values: background object, no Z/S,
// OpenGL MTE control, depth bias -23 units (recon 06 section 5.4.E, from
// sgx_render_flip_test.c).
void fillDefaultKickHardwareState(KickHardwareState &state);

// Populates 'kick' completely. Returns false on invalid bindings (no stream base,
// missing render context, null output).
bool fillKickTa(const KickBindings &bindings, const KickHardwareState &hardware,
	SGX_KICKTA *kick);

// Clear-kick population. Validates the clear-kick contract (status update counts 2..3, the
// background-object PDS state present, a non-empty VDM stream base) and then calls
// fillKickTa. The VDM stream itself is built by
// streams::VdmEncoder::writeEmptyProgramKick().
bool fillM1bKickTa(const KickBindings &bindings, const KickHardwareState &hardware,
	SGX_KICKTA *kick);

// DEBUG self checks (no GPU calls). Returns failure count.
uint32_t runKickBuilderSelfChecks();

} // namespace streams
} // namespace sgxl

#endif // SGXL_BACKEND_STREAMS_KICK_BUILDER_H
