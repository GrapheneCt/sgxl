#ifndef SGXL_SHADERS_FRAME_KICK_BUNDLE_H
#define SGXL_SHADERS_FRAME_KICK_BUNDLE_H

#include "shaders/emit/kick_programs.h"
#include "shaders/fragment_texture_state.h"
#include "shaders/program_layer.h"

// sgxl ProgramLayer -> backend hand-off for one frame's kick (docs/design/
// PRODUCTION_DRAW_PATH.md section 3): everything the TA job needs, as words + block
// references, with every device-address-bearing word annotated by (block, offset).
//
// The backend owns the VDM stream and the SGX_KICKTA; it fills them from these fields:
//   * streams::StateJob from the MTE state-copy job (m_vertexStateJob fields) and the
//     A5E331FA terminate job (m_terminateJob fields),
//   * streams::IndexListCommand from the vertex variant PDS block (m_vertexVariant),
//   * kick fields ui32EDMPixelPDS* from m_pixelEventPds,
//   * kick aui32SpecObject[3] from m_background.m_specObject,
//   * per-draw uniform patches from m_uniformLayout + m_uniformDmaBlock.
//
// Address model (also see emit/kick_programs.h): USSE code refs are bank-encoded USSE
// space (not device VAs); PDS/state-data addresses are block device VAs. Annotations
// give m_blockKind + m_blockOffsetWords for the word that carries an address and
// m_targetBlockKind + m_targetOffsetBytes for what it refers to; rebase as
//   word = <block device base> + m_targetOffsetBytes
// for kKickWordDeviceAddress/UniformAddress, and
//   word = <block device base> + m_targetOffsetBytes (converted by the block's addressing
//   rule: USSE code ref = bank|instr<<4; PDS state word = (addr<<1)>>5 | (size>>4)<<27)
// for the other kinds. The backend must never see a raw unannotated address.

namespace sgxl {

// How a per-draw patch word is filled (draw-path contract, frame_kick_bundle.cpp).
enum FramePatchValueKind
{
	kFramePatchNone = 0,
	kFramePatchVertexStreamDeviceAddress, // stream device VA + attribute byte offset
	kFramePatchUniformBufferDeviceAddress // default uniform buffer device VA
};

// One vertex-PDS data-segment word the draw path patches before submission.
//   pdsDataWords[m_dataWord] = vertexStreamDeviceAddresses[m_streamIndex] + m_byteOffset
// The data segment starts at the PDS program device address (m_pdsProgramAddress); the
// word index is relative to that address. 16-byte PDS block alignment.
struct FrameVertexStreamPatch
{
	uint32_t m_dataWord;
	uint32_t m_streamIndex;
	uint32_t m_byteOffset;
	uint32_t m_valueKind; // FramePatchValueKind
};

struct FrameKickBundleDesc
{
	uint32_t m_structVersion; // kCompiledProgramVersion
	// Force the MTE PDS_STATE dirty group so the fragment texture-state block (whose
	// pdsState[2] the backend patches at submit) is published with the state job. Frames
	// with no bound textures leave this 0 -> previous state words are byte-identical.
	uint32_t m_forcePdsState;
	VariantId m_vertexVariant; // required for a draw bundle
	VariantId m_fragmentVariant; // required for a draw bundle
	uint32_t m_flags;
	// Internal validated-behavior mask (see BundleFrameInputPOD::m_fixMask).
	uint32_t m_fixMask; // FrameKickBundleFlag
	// Active render-target MSAA mode (SceGxmMultisampleMode: 0 none, 1 2x, 2 4x). Selects
	// the pixel-event program's sample count/scale mode and the MSAA fragment variants.
	uint32_t m_msaaMode;
	// SGX_KICKTA_COMMON ui32DoublePixelPartitions: 1 for 64-bit (F16x4) fragment outputs,
	// 0 for 32-bit (U8x4) outputs (gxm context_kick.c: colorSurface.outputRegisterSize).
	uint32_t m_doublePixelPartitions;
	// 1 when rendering into an off-screen framebuffer (unflipped GL viewport mapping).
	uint32_t m_surfaceIsFramebuffer;
	// Colour surface words for the EOT pixel-event program (rt/color surface state).
	emit::ColorSurfaceWords m_colorSurface;
	// Hardware background object (colour-enabled kicks require it).
	emit::BackgroundSurface m_background;
	// Valid region for the A5E331FA terminate job tile rectangle (pixels, 32-px tiles).
	uint32_t m_regionXMax;
	uint32_t m_regionYMax;
	// GL viewport (GL window coords, int32 bit patterns; y up from the bottom). When valid the
	// MTE viewport transform is derived from this rectangle instead of the full surface.
	uint32_t m_viewportValid;
	uint32_t m_viewportX;
	uint32_t m_viewportY;
	uint32_t m_viewportWidth;
	uint32_t m_viewportHeight;
	// Driver-owned MTE state-data block (Driver::getMteStateData().m_gpu); the state
	// job PDS program embeds this device address and the driver copies m_stateWords.
	GpuAddress m_mteStateDataDeviceAddress;
	// Precomputed MTE region-clip words (gxm sceGxmSetRegionClip encoding: 32-pixel tile
	// units, OUTSIDE mode bit 31) used for GL scissor. When m_regionClipValid == 0 the
	// builder derives the default whole-surface clip from m_regionXMax/YMax.
	uint32_t m_regionClip[2];
	// MTE front/back ISP depth bits (GXM_ISP_DEPTH_FUNC | GXM_ISP_DEPTH_WRITE_DISABLE) for
	// this state group; valid only when m_ispDepthValid != 0.
	uint32_t m_ispDepthBits;
	uint32_t m_ispDepthValid;
	// PVR SGX543/544 ISP control word B depth-bias fields (DBIASUNITS bits [20:16],
	// DBIASFACTOR bits [25:21]; PVR validate.c:3633-3653). m_ispBiasWord is written to the
	// MTE front/back bias words and applied when m_ispBiasValid != 0.
	uint32_t m_ispBiasWord;
	uint32_t m_ispBiasValid;
	// Stencil state for this group (gxm context_state.c gxmContextUpdateFront/BackStencil):
	// ISP word A stencil bits [11:0] = SREF | CPRES(0x100) | 2SIDED(0x800), plus the ISPC
	// words (front/back) encoding SCMP func, SOP1/2/3 ops and compare/write masks.
	uint32_t m_ispStencilIspBits;
	uint32_t m_ispStencilWordFront;
	uint32_t m_ispStencilWordBack;
	uint32_t m_ispStencilValid;
	uint32_t m_ispObjectType;
	uint32_t m_ispObjectTypeValid;
	// MTE front/back ISP word A PLWIDTH bits [31:28] = (glLineWidth-1)<<28; applied when
	// m_ispPointLineWidthValid != 0 (gxm sceGxmSetFront/BackPointLineWidth).
	uint32_t m_ispPointLineWidth;
	uint32_t m_ispPointLineWidthValid;
	// Occlusion-query SGX visibility test (core/query_state.h): the GXM visibility
	// enable/index-high/op bits go into the MTE front/back ISP words and the low 12 index
	// bits into the front/back bias words. Applied when m_ispVisibilityEnable != 0; the
	// index/op are raw GXM encodings (op: 0 = increment/count, 0x40000 = set/boolean).
	uint32_t m_ispVisibilityEnable;
	uint32_t m_ispVisibilityIndex;
	uint32_t m_ispVisibilityOp;
	// MTE viewport z scale/offset overrides (glDepthRange); used only when valid.
	uint32_t m_viewportZScale;
	uint32_t m_viewportZOffset;
	uint32_t m_viewportZValid;
	uint32_t m_regionClipValid;
	// Device addresses of explicit GL uniform blocks per GXP uniform-buffer slot. Filled
	// into the secondary DMA block entries (BUFFER[0..13]) by buildFrameKickBundle.
	uint32_t m_uniformBufferAddresses[16];
};

enum FrameKickBundleFlag
{
	kFrameBundleIncludeBackground = 1u << 0, // colour-enabled kick: emit BG object bundle
	kFrameBundleClearOnly = 1u << 1 // clear path: no draw variants required
};

struct FrameKickBundle
{
	uint32_t m_surfaceIsFramebuffer; // 1 = FBO (unflipped viewport)
uint32_t m_doublePixelPartitions; // 0 = 32-bit outputs, 1 = 64-bit (F16x4)
	uint32_t m_structVersion;

	// Sampler bindings (from the provider): per-sampler binding words, layout
	// [unit|target<<16, deviceAddress, cw0..cw3]. Empty when the frame has no textures.
	static const uint32_t kg_maxSamplers = 16u;
	uint32_t m_samplerCount;
	uint32_t m_samplerBindingWordCount;
	uint32_t m_samplerBindingWords[kg_maxSamplers * 6u];

	// Per-draw fragment texture-state block (built by the backend from the fragment
	// variant sampler mapping + bound texture control words). Empty when no samplers.
	uint32_t m_fragmentTextureStateWords[160];
	uint32_t m_fragmentTextureStateWordCount;
	uint32_t m_fragmentTextureStateDataSizeBytes;
	uint32_t m_fragmentTextureStateTotalSizeBytes;
	uint32_t m_fragmentPdsStateWord; // MTE PDS_STATE word2 for this block

	// Program variants (addresses/sizes/flags the draw path uses).
	ProgramVariantInfo m_vertexVariant;
	ProgramVariantInfo m_fragmentVariant;

	// MTE/vertex state-copy job: payload of the TA STATE object(s).
	emit::MteState m_mteState;
	emit::VertexStateJob m_vertexStateJob;
	uint32_t m_mteStateWordCount;
	uint32_t m_mteStateWords[25]; // CPU copy for kick::StateJobInput.m_stateWords
	// Index of the MTE state-data word holding pdsState[2] (0xFFFFFFFF when the
	// PDS_STATE group is not emitted).
	uint32_t m_pdsStateWordIndex;

	// Fragment-side uniform DMA block (gxm context_flush.c fragmentDmaBlock: the block
	// MTE PDS_STATE word 0 points at) and the static parts of the PDS_STATE group.
	uint32_t m_fragmentUniformDmaBlock[16];
	uint32_t m_fragmentUniformDmaWordCount;
	uint32_t m_fragmentUniformDmaDataSizeBytes;
	uint32_t m_fragmentUniformDmaEntryCount;
	uint32_t m_fragmentPdsStateGroupWord; // pdsState[2]: fragment PDS block addr/size
	uint32_t m_fragmentDmsWord;        // pdsState[1]: DMS word
	uint32_t m_pdsStateBaseWordIndex;  // index of pdsState[0] in the state words

	// A5E331FA terminate job payload (STATE|LASTTASK object).
	emit::StateUpdateProgram m_terminateJob;

	// Fragment PDS + pixel-event program and the kick EDM fields.
	emit::PixelEventUsse m_pixelEventUsse;
	emit::PixelEventPds m_pixelEventPds;
	uint32_t m_edmPixelPdsAddress;
	uint32_t m_edmPixelPdsDataSize;
	uint32_t m_edmPixelPdsInfo;

	// Internal validated-behavior mask copied from the bundle desc (see BundleFrameInputPOD).
	uint32_t m_fixMask;

	// Hardware background object (colour-enabled kicks) and its required textures.
	emit::BackgroundBundle m_background;
	uint32_t m_specObject[3];
	uint32_t m_hasBackground;
	// Background object rectangle (the TA builds the background primitives from it).
	uint32_t m_backgroundWidth;
	uint32_t m_backgroundHeight;

	// Per-draw uniform patch inputs (constant block/texture block/DMA entries).
	//
	// Uniform DMA block placement contract (secondary-PDS mechanism):
	//   - total size 0x2C bytes, data segment 0x20 bytes, PDS block alignment 16 bytes;
	//   - words 0..m_uniformDmaWordCount-1 are the emitted block; copy them verbatim to
	//     the GPU-visible staging block, then PATCH word 0 with the default uniform
	//     buffer DEVICE address (the only address-bearing word; words 4/5 are the
	//     secondary USSE code-ref/task-control and are not device VAs);
	//   - the DMA block's DEVICE address is what the vertex state object binds (the
	//     backend's VDM writer); the block itself must start 16-byte aligned.
	ProgramUniformLayout m_uniformLayout;
	uint32_t m_uniformDmaBlock[16];
	uint32_t m_uniformDmaWordCount;
	uint32_t m_uniformDmaDataSizeBytes; // 0x20
	uint32_t m_uniformDmaTotalSizeBytes; // 0x2C
	uint32_t m_uniformDmaBlockAlignment; // 16
	uint32_t m_uniformDmaPatchedWord; // 0 (default-UB device VA)
	uint32_t m_uniformDmaPatchedWordKind; // kFramePatchUniformBufferDeviceAddress
	// Address words in the secondary DMA block that reference the default uniform buffer
	// (GXP bufferIndex 14). A program whose default UB exceeds one hardware DMA entry's
	// 256-word limit (e.g. the SSAO kernel[64] float3 array + matrices) emits several
	// bufferIndex-14 entries; EVERY data[0] word must be rebound to the draw's UB address.
	uint32_t m_uniformDmaDefaultUbWordCount;
	uint32_t m_uniformDmaDefaultUbWords[8];
	uint32_t m_fragmentUniformDmaDefaultUbWordCount;
	uint32_t m_fragmentUniformDmaDefaultUbWords[8];

	// GXP literal/constant block (gxm context_flush.c gxmContextWriteConstantBlock): the
	// words the compiler's bufferIndex==19 DMA entry copies into USSE registers. Filled
	// from the program reflection: literals at their dataWord, and (patched per draw)
	// the default uniform buffer addresses for the program's uniform buffer refs.
	// m_constantBlockDmaWordIndex is the word in m_uniformDmaBlock that must receive this
	// block's DEVICE address (0xFFFFFFFF when the program has no constant-block entry).
	static const uint32_t kg_maxConstantBlockWords = 128u;
	uint32_t m_constantBlockWords[kg_maxConstantBlockWords];
	uint32_t m_constantBlockWordCount;
	uint32_t m_constantBlockDmaWordIndex;
	uint32_t m_constantBlockDefaultUbPatchCount;
	uint32_t m_constantBlockDefaultUbPatchWord[8];
	uint32_t m_constantBlockDefaultUbPatchByteOffset[8];

	// Fragment-stage counterpart of the block above (the same GXP constant-block contract:
	// a bufferIndex==19 DMA entry copies these words into USSE registers). It is staged
	// into the fragment DMA staging block and its device address patched into the
	// fragment DMA block word m_fragmentConstantBlockDmaWordIndex.
	uint32_t m_fragmentConstantBlockWords[kg_maxConstantBlockWords];
	uint32_t m_fragmentConstantBlockWordCount;
	uint32_t m_fragmentConstantBlockDmaWordIndex;
	uint32_t m_fragmentConstantBlockDefaultUbPatchCount;
	uint32_t m_fragmentConstantBlockDefaultUbPatchWord[8];
	uint32_t m_fragmentConstantBlockDefaultUbPatchByteOffset[8];

	// GXP constantTexture table (GxmProgramTextureRef, constantTexturesOffset): texture
	// control words placed in the constant block (dataWord) from bound texture unit
	// (textureWord = unit*4 + controlWord). Raw-Cg samplers on computed coordinates
	// (e.g. texCUBE(sampler, reflect(...))) lower to direct USSE texture fetch using these
	// words instead of a PDS sampled input; the backend patches them per draw from the
	// draw's texture-unit snapshot.
	static const uint32_t kg_maxConstantTextureRefs = 64u;
	uint32_t m_constantTextureCount;
	uint32_t m_constantTextureDataWord[kg_maxConstantTextureRefs];
	uint32_t m_constantTextureWord[kg_maxConstantTextureRefs];
	uint32_t m_fragmentConstantTextureCount;
	uint32_t m_fragmentConstantTextureDataWord[kg_maxConstantTextureRefs];
	uint32_t m_fragmentConstantTextureWord[kg_maxConstantTextureRefs];

	// GXP bufferRefs (GxmProgramBufferRef): explicit uniform blocks (bufferIndex < 14)
	// store the UBO device address (+ signed byte offset) in the constant block dataWord.
	// Placed in the constant block of the stage that consumes the block (usually fragment).
	uint32_t m_constantUboRefCount;
	uint32_t m_constantUboRefDataWord[8];
	uint32_t m_constantUboRefBufferIndex[8];
	uint32_t m_constantUboRefOffset[8];
	uint32_t m_fragmentConstantUboRefCount;
	uint32_t m_fragmentConstantUboRefDataWord[8];
	uint32_t m_fragmentConstantUboRefBufferIndex[8];
	uint32_t m_fragmentConstantUboRefOffset[8];

	// Vertex PDS staging + per-draw vertex stream patches:
	//   - copy m_vertexPdsWords[0..m_vertexPdsWordCount-1] verbatim into the GPU-visible
	//     vertex-PDS staging block (16-byte aligned); m_vertexPdsDataSizeBytes is the PDS
	//     state-object DATASIZE source and m_vertexPdsTotalSizeBytes the block size;
	//   - then for each m_vertexStreamPatches[i]:
	//         pdsWords[m_dataWord] = streamDeviceAddr[m_streamIndex] + m_byteOffset
	//     (16-bit/32-bit index attributes use the same stream rule; the stream address
	//     must be 4-byte aligned like the attribute offsets);
	//   - m_vertexAttributePayloadBytes is the USEATTRIBUTESIZE payload for
	//     kick::PrimitiveInput.m_vertexShaderPasInBytes; triangle list index count is
	//     3 * triangleCount (adapter helper primitiveIndexCount()).
	static const uint32_t kg_maxVertexPdsWords = 64u;
	uint32_t m_vertexPdsWords[kg_maxVertexPdsWords];
	uint32_t m_vertexPdsWordCount;
	uint32_t m_vertexPdsDataSizeBytes;
	uint32_t m_vertexPdsTotalSizeBytes;
	uint32_t m_vertexPdsBlockAlignment; // 16
	uint32_t m_vertexAttributePayloadBytes;
	uint32_t m_vertexDmsMaxInputInstances;       // VDM primitive packet word2 field
	uint32_t m_vertexDmsMaxVerticesPerPartition; // VDM primitive packet word4 field
	uint32_t m_vertexDmsWord;                    // VDM primitive packet word5 DMS bits
	uint32_t m_vertexStreamPatchCount;
	FrameVertexStreamPatch m_vertexStreamPatches[kMaxVertexAttributes];

	// Vertex state-job stream-object fields (docs/design/KICK_FAILURE_ANALYSIS.md §5):
	// encoded state-object word 1 = dataSize>>4<<27 | 0x02022200 | (stateWords+3)>>2.
	uint32_t m_vertexStateJobStreamWord;
	uint32_t m_terminateJobStreamWord;

	// Every device-address-bearing word, annotated (block + offset).
	uint32_t m_annotationCount;
	emit::KickWordAnnotation m_annotations[emit::kMaxKickAnnotations];
};

// --- per-draw patch recipe helpers (pure logic, host-tested) ----------------------
//
// The draw path applies these to the GPU-visible staging copies before submission; the
// helpers never touch the ProgramLayer heaps. They return false on bad capacity/bounds
// and leave the destination untouched on failure.

// Copies the uniform DMA block into dstWords (capacity >= m_uniformDmaWordCount),
// patches word m_uniformDmaPatchedWord with defaultUniformBufferDeviceAddress and
// reports the word count written. The caller places dstWords at a 16-byte aligned
// offset of a GPU-visible block and passes that block's DEVICE address to its vertex
// state-object writer.
bool stageUniformDmaBlock(const FrameKickBundle &bundle, uint32_t *dstWords,
	uint32_t dstWordCapacity, GpuAddress defaultUniformBufferDeviceAddress,
	uint32_t *outWordCount);

// Copies the vertex PDS program (data segment + instructions) into dstWords and patches
// every m_vertexStreamPatches entry with its stream device address. streamAddresses must
// hold at least one entry per stream index used by the patches. Reports the number of
// patched words and the total word count.
bool stageVertexPdsForDraw(const FrameKickBundle &bundle, uint32_t *dstWords,
	uint32_t dstWordCapacity, const GpuAddress *vertexStreamDeviceAddresses,
	uint32_t streamAddressCount, uint32_t *outWordCount, uint32_t *outPatchedWordCount);

// Fragment texture-state block builder (see fragment_texture_state.h).

// Triangle-list index count for kick::PrimitiveInput.m_indexCount.
inline uint32_t primitiveIndexCount(uint32_t triangleCount)
{
	return triangleCount * 3u;
}

// Built through ProgramLayer::buildFrameKickBundle() with the layer's configured heaps
// (see program_layer.h). The backend passes the returned bundle through its
// streams::StateJob/IndexListCommand writers and the kick fields; annotations tell it
// how to rebase/validate every address word.

} // namespace sgxl

#endif // SGXL_SHADERS_FRAME_KICK_BUNDLE_H
