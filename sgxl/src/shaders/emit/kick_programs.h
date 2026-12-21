#ifndef SGXL_SHADERS_EMIT_KICK_PROGRAMS_H
#define SGXL_SHADERS_EMIT_KICK_PROGRAMS_H

#include "shaders/emit/emit_buffer.h"
#include "shaders/emit/pds_program.h"
#include "shaders/program_layer.h"

// sgxl program emit layer - per-kick program bundle pieces.
//
// The hardware kick is a complete TA job (docs/design/KICK_FAILURE_ANALYSIS.md,
// KICK_FAILURE_ANALYSIS sections 3-5):
//   [MTE/vertex state-copy job][draw object(s)][terminate job][terminate token]
// and the kick fields ui32EDMPixelPDS* + aui32SpecObject[3] must come from real
// programs. This module emits those program payloads from the layer's emission state:
//
//   VertexStateJob    - MTE state words + the USSE register-copy programs + the PDS
//                       update program that runs them (the payload the TA STATE
//                       object points at), plus the named stream-object fields.
//                       Port of ref/vita_re libgxm_es4/mte.c.
//   PixelEventBundle  - EOT/nop/kick USSE programs + the pixel-event PDS program and
//                       the EDM kick fields (ui32EDMPixelPDSAddr/DataSize/Info).
//                       Derivation: ref/vita_re libgpu_es4/{usse.c,pds.c} and
//                       libgxm_es4/pixel_event.c - documented at each site.
//   BackgroundBundle  - hardware background-object USSE program + texture/filter PDS
//                       programs + the aui32SpecObject[3] PDS state words.
//                       Port of ref/vita_re libgxm_es4/background_object.c.
//
// Every word that carries a device address is recorded in a KickWordAnnotation table so
// the backend can rebase it against its own blocks and validate it before submission:
// the emitting code never leaves a raw address unrecorded.
//
// Address model:
//   * USSE code references are emitted in the hardware bank-encoded form
//     (low nibble = bank, bits 4..23 = instruction index) - they are NOT device VAs and
//     must not be rebased.
//   * PDS program data words that carry device VAs are emitted with the placeholder base
//     the layer was configured with; the annotation says which block + byte offset the
//     word refers to, so the backend adds the block's device base.
//   * Everything else (PDS program device address, state-data address) lives in the
//     backend's VDM/kick structures, not inside these word arrays.

namespace sgxl {
namespace emit {

// Blocks a word can point into (annotation target / source classification).
enum KickBlockKind
{
	kKickBlockNone = 0,
	kKickBlockVertexUsse, // USSE code heap (vertex)
	kKickBlockFragmentUsse, // USSE code heap (fragment)
	kKickBlockVertexPds, // PDS program block
	kKickBlockFragmentPds, // PDS program block
	kKickBlockStateData, // MTE/ISP state data block
	kKickBlockUniformData, // uniform buffer data
	kKickBlockVertexData, // vertex stream data
	kKickBlockBackgroundTexture, // background texture control words
	kKickBlockOther
};

// How a word carries its target.
enum KickWordKind
{
	kKickWordNone = 0,
	kKickWordDeviceAddress, // absolute device VA of another block
	kKickWordUsseCodeAddress, // hardware USSE code-ref (bank/instruction), not rebaseable
	kKickWordUniformAddress, // device VA of the default uniform buffer
	kKickWordProgramTaskControl, // task-control word accompanying a code-ref
	kKickWordPdsStateAddress // encoded (addr<<1)>>5 | (size>>4)<<27 PDS state word
};

struct KickWordAnnotation
{
	uint32_t m_blockKind; // block whose word is annotated
	uint32_t m_blockOffsetWords; // word index inside that block
	uint32_t m_wordKind; // KickWordKind
	uint32_t m_targetBlockKind; // block the word refers to
	uint32_t m_targetOffsetBytes; // byte offset inside the target block
	const char *m_note;
};

static const uint32_t kMaxKickAnnotations = 32u;

// MTE/ISP state groups (mirror of GxmMteState dirty bits, gxm_internal.h:1107-1123).
enum MteDirty
{
	kMteDirtyFrontIsp = 1u << 0,
	kMteDirtyFrontBias = 1u << 1,
	kMteDirtyFrontStencil = 1u << 2,
	kMteDirtyBackIsp = 1u << 3,
	kMteDirtyBackBias = 1u << 4,
	kMteDirtyBackStencil = 1u << 5,
	kMteDirtyPdsState = 1u << 6,
	kMteDirtyRegionClip = 1u << 7,
	kMteDirtyViewport = 1u << 8,
	kMteDirtyReserved0 = 1u << 9, // WRAP (gxm GXM_DIRTY_RESERVED0)
	kMteDirtyVertexOutputs = 1u << 10,
	kMteDirtyWClamp = 1u << 11,
	kMteDirtyCull = 1u << 12,
	kMteDirtyReserved1 = 1u << 13,
	kMteDirtyTexCoordOutputs = 1u << 14,
	kMteDirtyVertexOutputs2 = 1u << 15,
	kMteDirtyAll = 0x0000dfffu
};

struct MteState
{
	uint32_t m_dirty;
	uint32_t m_frontIsp;
	uint32_t m_frontBias;
	uint32_t m_frontStencil;
	uint32_t m_backIsp;
	uint32_t m_backBias;
	uint32_t m_backStencil;
	uint32_t m_pdsState[3];
	uint32_t m_regionClip[2];
	uint32_t m_viewport[6];
	uint32_t m_reserved0; // WRAP word (dirty bit 9)
	uint32_t m_vertexOutputs; // GXM_VERTEX_OUTPUT_* | program output register count
	uint32_t m_wClampValue;
	uint32_t m_cull;
	uint32_t m_reserved1;
	uint32_t m_texCoordOutputs;
	uint32_t m_vertexOutputs2;
};

// gxmMteStateInit defaults (mte.c:235-259): GXM's per-context initial MTE state.
void initializeMteState(MteState *state);

// gxmMteWriteStateWords (mte.c:137-199): dirty mask, then the dirty groups.
// Returns the number of words written (<= 25); 0 on capacity failure.
uint32_t writeMteStateWords(const MteState &state, uint32_t *words, uint32_t capacityWords);

// gxmMteGetCopyProgramsSize/gxmMteBuildCopyProgram (mte.c:41-73,201-225): one USSE
// register-copy program per state-word count (1..25). Emits 'wordCount' registers with
// the 16-register-per-instruction emitters and the 0xfb274000 end instruction.
uint32_t mteCopyProgramInstructionCount(uint32_t wordCount);
bool emitMteCopyProgram(CodeBuffer &vertexUsse, uint32_t usseFirstBank, uint32_t wordCount,
	GpuAddress *outCodeAddress, uint32_t *outInstructionCount);

// The payload the TA STATE object points at (gxmMteWriteUpdateBlock, mte.c:75-100):
// 11 words, 0x20 data bytes, copy program code-ref + state-data device address.
struct VertexStateJob
{
	uint32_t m_pdsWords[11];
	uint32_t m_pdsWordCount; // 11
	uint32_t m_pdsDataSizeBytes; // 0x20
	uint32_t m_stateWordCount; // words in the MTE state data block
	uint32_t m_stateWords[25]; // CPU copy (driver copies into getMteStateData block)
	uint32_t m_copyProgramInstructions;
	uint32_t m_copyProgramCodeAddress; // USSE code-ref form (not a device VA)
	GpuAddress m_stateDataPlaceholder; // placeholder device VA written into m_pdsWords[0]
	// Named stream-object fields (docs/design/KICK_FAILURE_ANALYSIS.md section 5;
	// encoded word = dataSize>>4<<27 | 0x02022200 | (stateWords+3)>>2, the retail gxm
	// fragment-state encoder gxm_vdmWriteFragmentState, vdm.c:21-40).
	uint32_t m_usePipe; // USEPIPE_1
	uint32_t m_mteEmit;
	uint32_t m_partitions;
	uint32_t m_useAttributeWords; // (stateWordCount + 3) >> 2
	uint32_t m_pdsDeviceAddress; // placeholder VA of the PDS block (backend rebases)
	uint32_t m_annotationCount;
	KickWordAnnotation m_annotations[4];
};

// Emits the complete vertex state-copy job (production shape, kick::StateJobInput):
// the MTE state words are returned as a CPU copy (the driver copies them into its own
// state-data block at stateDataDeviceAddress), the USSE register-copy program is placed
// in the vertex USSE heap and the 11-word PDS update program points at the driver block.
// Returns false when a heap allocation fails.
bool buildStateJob(CodeBuffer &vertexUsse, uint32_t usseFirstBank, const MteState &state,
	GpuAddress stateDataDeviceAddress, uint32_t *outStateWords, uint32_t stateWordsCapacity,
	CodeBuffer &vertexPds, VertexStateJob *outJob);

// A5E331FA-equivalent state-update PDS program (payload of a STATE|LASTTASK terminate
// job / region fence). Derivation: gpu_es4 pds.c A5E331FA template (0x2000/0x100/data
// words + 6 fixed code words) and the parameter meaning from libgxm mte.c
// gxmMteWriteRegionBlock; tile rectangle encoding yMax>>5 | yMin>>5<<8 |
// xMax>>5<<16 | xMin>>5<<24 (mte.c:110-134).
struct StateUpdateProgram
{
	uint32_t m_words[20];
	uint32_t m_wordCount; // 18
	uint32_t m_dataSizeBytes; // 0x30
	GpuAddress m_placeholder; // device VA of the block
	uint32_t m_annotationCount;
	KickWordAnnotation m_annotations[2];
};

bool buildStateUpdateProgram(CodeBuffer &pds, uint32_t xMin, uint32_t yMin, uint32_t xMax,
	uint32_t yMax, GpuAddress copyProgramCodeAddress, uint32_t copyProgramTaskControl,
	StateUpdateProgram *outProgram);

// --- pixel-event (EDM) programs -----------------------------------------------------

// The USSE fragments the pixel-event PDS selects between (gxm pixel_event.c:17-79):
// EOT (writes the colour surface, built from the surface control words), a nop, and the
// end-of-render kick sequence.
struct PixelEventUsse
{
	// gxm-format encoded execution refs (bank in bits24..31 of the allocator offset fed to
	// gxmCodeRefSetAddress: bank | ((byteOffset >> 3) << 4)).
	uint32_t m_eotCodeRef;
	uint32_t m_nopCodeRef;
	uint32_t m_kickCodeRef;
	uint32_t m_eotWords[16];
	uint32_t m_eotWordCount;
	uint32_t m_nopWords[2];
	uint32_t m_nopWordCount;
	uint32_t m_kickWords[8];
	uint32_t m_kickWordCount;
	GpuAddress m_eotAddress;
	GpuAddress m_nopAddress;
	GpuAddress m_kickAddress;
};

// EOT program: port of SceGpuEs4User_53CACDAB (libgpu_es4/usse.c:40-56): phase pair then
// six address-load slots (format, data, stride, reserved, clipMin, clipMax) and the
// end-of-load word carrying the surface control word.
struct ColorSurfaceWords
{
	uint32_t m_control;
	uint32_t m_format;
	uint32_t m_data;
	uint32_t m_stride;
	uint32_t m_reserved;
	uint32_t m_clipMin;
	uint32_t m_clipMax;
};

bool buildPixelEventUsse(CodeBuffer &fragmentUsse, uint32_t usseFirstBank,
	const ColorSurfaceWords &surface, PixelEventUsse *outPrograms);

// Pixel-event PDS program (gxm pixel_event.c:92-124 / gxmPdsBuildPixelProgram): 12 data
// words + 3 code words. Derivation: template code words and data layout from
// libgpu_es4/pds.c, data values from the EOT/nop/kick code-refs (the gxm E98914E4
// contract). dataSize = 0x30, info = 0x4000.
struct PixelEventPds
{
	uint32_t m_words[16];
	uint32_t m_wordCount;
	uint32_t m_dataSizeBytes; // 0x30
	uint32_t m_info; // 0x4000
	uint32_t m_edmDataSize; // dataSize >> 4, goes in SGX_KICKTA.ui32EDMPixelPDSDataSize
	GpuAddress m_pdsPlaceholder;
	uint32_t m_annotationCount;
	KickWordAnnotation m_annotations[4];
};

bool buildPixelEventPds(CodeBuffer &fragmentPds, const PixelEventUsse &programs,
	PixelEventPds *outPds, uint32_t fixMask = 0u, uint32_t msaaMode = 0u,
	uint32_t scaleMode = 0u);

// --- background object --------------------------------------------------------------

struct BackgroundSurface
{
	uint32_t m_format; // SceGxmColorFormat
	uint32_t m_outputRegisterSize; // 0 = 8-bit output, 1 = 16-bit
	uint32_t m_textureControl[4]; // colour surface background texture control words
	uint32_t m_width;
	uint32_t m_height;
};

// Port of ref/vita_re libgxm_es4/background_object.c:
//   m_usseProgramWords - gxmBackgroundBuildProgram (samples <= 1 path, 4 words)
//   m_filterPdsWords   - gxmBackgroundBuildFilterProgram + gxmPdsBuildSimpleProgram (0,0)
//   m_texturePdsWords  - gxmBackgroundBuildTextureProgram (fragment PDS with the
//                        background texture control words patched in)
//   m_specObject[3]    - gxmPdsWriteStateWords(backgroundState, &filter, dms, &texture)
struct BackgroundBundle
{
	uint32_t m_usseProgramWords[8];
	uint32_t m_usseProgramWordCount;
	uint32_t m_taskControl;
	uint32_t m_dmsWord;
	uint32_t m_filterPdsWords[16];
	uint32_t m_filterPdsWordCount;
	uint32_t m_filterDataSizeBytes;
	uint32_t m_texturePdsWords[16];
	uint32_t m_texturePdsWordCount;
	uint32_t m_textureDataSizeBytes;
	uint32_t m_specObject[3];
	uint32_t m_annotationCount;
	KickWordAnnotation m_annotations[8];
};

bool buildBackgroundBundle(CodeBuffer &fragmentUsse, uint32_t usseFirstBank,
	CodeBuffer &fragmentPds, const BackgroundSurface &surface, BackgroundBundle *outBundle);

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_KICK_PROGRAMS_H
