#ifndef SGXL_BACKEND_KICK_SUBMISSION_H
#define SGXL_BACKEND_KICK_SUBMISSION_H

#include "backend/memory.h"
#include "utils/common_types.h"

// sgxl::kick - the SDK-free contract between the backend (KickBuilder/CommandStream,
// ProgramLayer) and Driver::submit().
//
// One isolated kick is a complete TA job (docs/design/KICK_FAILURE_ANALYSIS.md section 5):
//
//   [ state job: MTE/ISP state-update PDS program + MTE state words ]   (mandatory)
//   [ primitive/draw object ] x N                                      (0..N)
//   [ terminate job + terminate token ]                                (iff scene ends)
//
// The empty vertex-state block is only valid as the end-of-frame state, never as the
// first object; the state job is what binds the MTE state before anything else.
//
// Every address here is a DEVICE virtual address; Driver::submit
// re-validates them against the AddressMap before the stream/kick is built.
// The header stays SDK-free so the same validation and stream plan can be unit-tested
// on the host (tools/kicktest).

namespace sgxl
{
namespace kick
{

// MTE/ISP state-binding step (gxmMteWriteStateWords + gxmMteWriteUpdateBlock +
// gxmVdmWriteFragmentState semantics, ref/vita_re context_flush.c:373-401, mte.c,
// vdm.c). The PDS program is the A5E331FA-generated state-update program built by
// ProgramLayer with the constants that point at the driver's MTE state-data block.
struct StateJobInput
{
	GpuAddress m_pdsProgramDeviceAddress; // A5E331FA state-update PDS program
	uint32_t m_pdsProgramDataSize;        // PDS data size in bytes (DATASIZE = size >> 4)
	uint32_t m_stateWordCount;            // MTE state words incl. dirty header
	const uint32_t *m_stateWords;         // CPU copy; driver copies to its state-data block
	uint32_t m_usePipe;                   // 0/1 (USSE pipe)
	uint32_t m_partitions;                // normally 1
	// GXM-style dirty state: when this group's MTE state words are identical to the
	// previous emitted group, the VDM stream can skip the MTE state job and only emit the
	// (inline) vertex-state object + primitives. The state words are still staged/valid.
	uint32_t m_skipMteStateJob;

	// Multi-state groups only (Submission::m_stateCount > 1): the per-group VDM
	// vertex-state object that binds this group's staged uniform-DMA block. The state
	// words are copied to the driver's slot for (kick state slot, group index), which is
	// the address the state-update program was built against.
	uint32_t m_vertexStateDmaEnabled;
	GpuAddress m_vertexStateDmaProgramDeviceAddress;
	uint32_t m_vertexStateDmaDataSize;
	uint32_t m_vertexStateDmaUseAttributeWords;
};

// One draw object: index-list object bound to a vertex-PDS program.
struct PrimitiveInput
{
	GpuAddress m_indexDataDeviceAddress;
	uint32_t m_indexCount;                // 3 * triangles for a triangle list
	uint32_t m_indexSize16Bit;            // 1 = U16 indices, 0 = U32
	GpuAddress m_vertexPdsProgramDeviceAddress;
	uint32_t m_vertexPdsProgramDataSize;
	uint32_t m_vertexShaderPasInBytes;    // attribute payload size
	uint32_t m_vertexDmsMaxInputInstances;      // per-program DMS (gxm GxmDmsInfo)
	uint32_t m_vertexDmsMaxVerticesPerPartition;
	uint32_t m_vertexDmsWord;
	uint32_t m_primitiveType;             // VDM primitive type (0 = triangles)
	// Multi-state groups: index into Submission::m_states. The driver emits that state's
	// MTE state job (+ optional vertex-state object) whenever the index changes.
	uint32_t m_stateIndex;
};

struct Submission
{
	const StateJobInput *m_state;         // single-state form (m_stateCount <= 1)
	const PrimitiveInput *m_primitives;   // 0..N draws
	uint32_t m_primitiveCount;
	// Multi-state form (gxm model): several MTE state groups inside ONE kick, emitted as
	// [state g][prims of g][state g+1][prims of g+1]...[terminate]. When m_stateCount > 1
	// m_states must hold that many groups and every primitive names its group. The
	// per-group VDM vertex-state object fields live in StateJobInput for this form.
	uint32_t m_stateCount;
	const StateJobInput *m_states;

	// Terminate job (optional): required when this kick ends the scene, forbidden
	// otherwise. The terminate PDS program is the A5E331FA terminate-state output.
	uint32_t m_terminate;
	GpuAddress m_terminatePdsProgramDeviceAddress;
	uint32_t m_terminatePdsProgramDataSize;

	// VDM vertex-state object binding the staged uniform-DMA block (draw path):
	// staged block device VA (0x2C B total, 16-byte aligned), DATASIZE = total>>4 = 2,
	// USEATTRIBUTESIZE = FrameKickBundle.m_vertexStateJob.m_useAttributeWords.
	// Words 4/5 of the DMA block are USSE code-ref/task-control and are not rebased.
	GpuAddress m_vertexStateDmaProgramDeviceAddress;
	uint32_t m_vertexStateDmaDataSize;
	uint32_t m_vertexStateDmaUseAttributeWords;
	uint32_t m_vertexStateDmaEnabled;

	uint32_t m_rtDataSetHandle;           // RenderTarget::getRTDataSetHandle()
	// Which display-buffer GPU sync object this kick's render-surface sync uses (0..2). The
	// display queue waits on the same object before flipping that buffer.
	uint32_t m_renderSyncIndex;
	uint32_t m_width;
	uint32_t m_height;

	// Depth surface (SGX_KICKTA_COMMON depth fields; a kick that does not use depth keeps
	// these zero). The surface is a D16 tiled buffer owned by the backend;
	// sISPZLoadBase/sISPZStoreBase are the same address for a full scene.
	uint32_t m_depthEnabled;
	uint32_t m_depthSurfaceAddress;       // ISPZLoadBase/ISPZStoreBase (identity CPU==GPU)
	uint32_t m_depthZlsControl;           // ui32ZLSCtl: type|enable|format|stride
	uint32_t m_depthBackgroundValue;      // float bits for ui32ISPBGObjDepth (clear depth)
	uint32_t m_depthBackgroundControl;    // ui32ISPBGObj/ui32ISPSceneBGObj value
	// Separate external S8 stencil plane (set when any draw uses the stencil test). The
	// address goes into sISPStencilLoadBase/StoreBase with bSeperateStencil*=1; the ZLS
	// control gets the stencil load/store enable bits ORed in; the kick flag 0x100000
	// (STENCILBUFFER) must be present.
	uint32_t m_stencilEnabled;
	uint32_t m_stencilSurfaceAddress;
	uint32_t m_stencilZlsBits;            // SLOADEN|SSTOREEN (+ force bits already in depth word)
	uint32_t m_stencilBackgroundControl;  // ui32ISPBGObj (stencil[7:0]|mask<<8|bgtag<<9)

	uint32_t m_colourEnabled;             // exactly one of colour/z-only
	uint32_t m_zOnlyRender;
	uint32_t m_firstKick;                 // first kick of the frame (FIRSTTAPROD)
	uint32_t m_dirtyProgramMemory;        // CPU wrote program/command memory
	uint32_t m_dirtyUsseHeap;             // CPU wrote USSE code heap
	// Optional SGX_KICKTA_FLAGS_POST_RENDER_SLC_FLUSH on every kick
	// (SgxlOptionsExt::slc_flush, default off).
	uint32_t m_postRenderSlcFlush;
	// Optional extra SGX_KICKTA_FLAGS_* bits ORed into ui32KickFlags
	// (SgxlOptionsExt::extra_kick_flags, default 0).
	uint32_t m_extraKickFlags;
	// SGX visibility-test results (occlusion queries; core/query_state.h). Device address of
	// the 4-pixel-core x stride counter buffer and its per-core stride in dwords (0 = no
	// visibility test on this kick). Non-zero programs sVisTestResultMem/ui32VisTestCount
	// and sets GETVISRESULTS | DISABLE_ACCUMVISRESULTS; RenderBackend also requests the
	// post-render SLC flush so the HSR writes are in memory before the completion token.
	uint32_t m_visTestResultAddress;
	uint32_t m_visTestCount;

	// Kick fields owned by ProgramLayer (docs/design/VALIDATED_KICK_RECIPE.md).
	uint32_t m_edmPixelPdsAddress;        // pixel-event/EDM PDS program (device VA)
	uint32_t m_edmPixelPdsDataSize;       // data size in 16-byte units (3)
	uint32_t m_edmPixelPdsInfo;
	uint32_t m_doublePixelPartitions; // 1 = 64-bit (F16x4) fragment outputs
	uint32_t m_specObject[3];             // hardware BG-object PDS state words
	uint32_t m_backgroundPdsState[3];     // background object PDS state words
	uint32_t m_specObjectFromBackgroundBuilder;
	const void *m_backgroundBundle;       // streams::BackgroundObjectBundle* (opaque here)

	uint32_t m_frameIndex;
	uint32_t m_scene;
	uint32_t m_completionRequested;       // allocate a notify slot and wait in finish()
};

// Max number of MTE state groups a single kick may carry (also the per-kick state-data
// slot count of the driver).
static const uint32_t kg_maxStatesPerKick = 16u;

// Maximum number of primitives (glDrawArrays/glDrawElements calls) in one kick, and the
// per-frame draw-record budget of RenderBackend. Real applications routinely need hundreds of
// draws (the official glesgear sample alone issues 280 strips per frame), so the
// budget is 512; the VDM stream (64 KiB), PDS staging (64 KiB) and per-frame record tables are
// sized for it. Keep RenderBackend::kg_maxDraws in sync (it aliases this constant).
static const uint32_t kg_maxDraws = 512u;

// VDM object sequence and exact word counts (state=2, primitive=6 each, terminate=2,
// token=1). For multiple state groups the plan adds 2 words per emitted state (+2 for its
// vertex-state object when enabled). The driver's VdmEncoder output must match this plan.
struct StreamPlan
{
	uint32_t m_stateWords;
	uint32_t m_vertexStateWords;
	uint32_t m_primitiveWords;
	uint32_t m_terminateWords;
	uint32_t m_tokenWords;
	uint32_t m_totalWords;
	uint32_t m_drawCount;
};

StreamPlan planStream(const Submission &submission);

// State-group accessors: group count (1 for the single-state form) and the group record
// (0 when the index is out of range).
uint32_t getSubmissionStateCount(const Submission &submission);
const StateJobInput *getSubmissionState(const Submission &submission, uint32_t index);

// DATASIZE field is the PDS data size in 16-byte units; USEATTRIBUTESIZE is the state
// word count in DWORDs rounded up per the field alignment (gxm gxmVdmWriteFragmentState).
uint32_t stateJobDataSizeUnits(uint32_t pdsProgramDataSize);
uint32_t primitiveIndexCount(uint32_t triangleCount);
uint32_t stateJobAttributeDwords(uint32_t stateWordCount);

// Validates the complete submission: required state job, draw objects, terminate
// consistency, colour/z-only exclusivity, colour-enabled kick fields and every embedded
// DEVICE address against the driver address map. Returns false on the first failure.
bool validateSubmission(const AddressMap &addressMap, const Submission &submission);

// DEBUG self checks (pure logic; returns failure count).
uint32_t runSelfChecks();

} // namespace kick
} // namespace sgxl

#endif // SGXL_BACKEND_KICK_SUBMISSION_H
