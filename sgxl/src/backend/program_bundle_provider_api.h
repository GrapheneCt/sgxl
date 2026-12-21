#ifndef SGXL_BACKEND_PROGRAM_BUNDLE_PROVIDER_API_H
#define SGXL_BACKEND_PROGRAM_BUNDLE_PROVIDER_API_H

#include "utils/common_types.h"

// SDK/shaders-free bridge between RenderBackend (backend_api.h world) and
// ProgramLayerBundleProvider (shaders world). The two worlds both define
// sgxl::VertexAttributeDesc, so they must not be included in the same translation unit;
// this POD API is the boundary. The provider implementation lives in
// program_bundle_provider.cpp (shaders headers only) and returns the default singleton.

namespace sgxl {

struct BundleHeapConfigPOD
{
	uint8_t *m_vertexUsseCpu;
	uint32_t m_vertexUsseBase;
	uint32_t m_vertexUsseSize;
	uint8_t *m_fragmentUsseCpu;
	uint32_t m_fragmentUsseBase;
	uint32_t m_fragmentUsseSize;
	uint8_t *m_vertexPdsCpu;
	uint32_t m_vertexPdsBase;
	uint32_t m_vertexPdsSize;
	uint8_t *m_fragmentPdsCpu;
	uint32_t m_fragmentPdsBase;
	uint32_t m_fragmentPdsSize;
	uint8_t *m_bufferMemoryCpu;
	uint32_t m_bufferMemoryBase;
	uint32_t m_bufferMemorySize;
};

struct BundleAttributePOD
{
	uint32_t m_registerIndex;
	uint32_t m_size;
	uint32_t m_type;
	uint32_t m_normalized;
	uint32_t m_stride;
	uint32_t m_offset;
	uint32_t m_fixedPvr;
};

// Per-texture-unit sampler binding handed to the frame builder. The backend fills
// these from bound textures (getTextureInfo): device address + gxm control words; the
// provider places them into the emitted sampler/texture PDS staging words.
struct BundleSamplerPOD
{
	uint32_t m_unit;
	uint32_t m_target;
	uint32_t m_format;
	uint32_t m_deviceAddress;
	uint32_t m_controlWords[4];
};

// Kick/bundle word layout for sampler bindings (annotated for backend patching):
// per sampler 6 words: [unit | (target<<16), deviceAddress, controlWords[0..3]].
static const uint32_t kg_samplerBindingWordsPerSampler = 6u;
static const uint32_t kg_maxBundleSamplers = 16u;

inline uint32_t buildSamplerBindingWords(const BundleSamplerPOD *samplers,
	uint32_t samplerCount, uint32_t *outWords, uint32_t capacityWords)
{
	if (samplers == 0 || outWords == 0 ||
		samplerCount > kg_maxBundleSamplers)
	{
		return 0;
	}
	if (capacityWords < samplerCount * kg_samplerBindingWordsPerSampler)
	{
		return 0;
	}
	for (uint32_t i = 0; i < samplerCount; i++)
	{
		uint32_t *words = outWords + i * kg_samplerBindingWordsPerSampler;
		words[0] = (samplers[i].m_unit & 0xFFFFu) | (samplers[i].m_target << 16);
		words[1] = samplers[i].m_deviceAddress;
		words[2] = samplers[i].m_controlWords[0];
		words[3] = samplers[i].m_controlWords[1];
		words[4] = samplers[i].m_controlWords[2];
		words[5] = samplers[i].m_controlWords[3];
	}
	return samplerCount * kg_samplerBindingWordsPerSampler;
}

struct BundleFrameInputPOD
{
	uint32_t m_vertexProgramId;
	uint32_t m_fragmentProgramId;
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_pitch;
	uint32_t m_colorSurfaceAddress;
	// Colour surface format: 0 = A8B8G8R8 (U8U8U8U8_ABGR), 1 = F16F16F16F16_ABGR
	// (GL_EXT_color_buffer_half_float render target), 2 = A8B8G8R8 with sRGB gamma on write
	// (GL_EXT_sRGB render target, e.g. GL_SRGB8_ALPHA8 FBO colour attachment).
	uint32_t m_colorSurfaceFormat;
	// 1 when the current kick renders into an off-screen framebuffer (FBO orientation is
	// unflipped, unlike the display surface: VitaGL default framebuffer semantics).
	uint32_t m_surfaceIsFramebuffer;
	// Active render-target MSAA mode (SceGxmMultisampleMode: 0 none, 1 2x, 2 4x).
	uint32_t m_msaaMode;
	uint32_t m_mteStateDataDeviceAddress;
	uint32_t m_uniformDataDeviceAddress;
	// Device addresses of explicit GL uniform blocks at their GXP uniform-buffer slots
	// (0 = unbound; backend substitutes a valid fallback).
	uint32_t m_uniformBufferAddresses[16];
	// Byte offset of the fragment default uniform buffer inside the uploaded block (see
	// ProgramDesc::m_fragmentUniformOffset).
	uint32_t m_uniformFragmentOffsetBytes;
	const void *m_uniformData;
	uint32_t m_uniformDataSize;
	const BundleAttributePOD *m_attributes;
	uint32_t m_attributeCount;
	uint32_t m_clearValid;
	uint32_t m_surfaceCleared;
	// Internal validated-behavior mask (fixed at 0xFD): bit0 = MTE state words
	// (viewport/region/WRAP), bit2 = corrected PBE colour-surface words, bit3 = real TAG
	// texture descriptor for the background, bit4 = solid clear-colour texture sampling.
	uint32_t m_fixMask;
	// Hardware background object texture: when non-zero the background samples this
	// solid-colour texture (the GL clear colour) instead of the previous colour surface.
	uint32_t m_backgroundTextureAddress;
	uint32_t m_backgroundTextureWidth;
	uint32_t m_backgroundTextureHeight;
	float m_clearColor[4];
	uint32_t m_drawCount;
	// Blend state of the group's draws: enabled, equation RGB, equation alpha, src RGB,
	// dst RGB, src alpha, dst alpha, colour mask (GL enum values, front end snapshot).
	uint32_t m_blendState[8];
	// GL scissor snapshot of the group's first draw: enabled, x, y, w, h (GL window coords).
	uint32_t m_scissorState[5];
	// GL viewport snapshot of the group's first draw: valid, x, y, width, height (GL window
	// coords, y up from the bottom; mapped to the MTE viewport transform like gxm's
	// sceGxmSetViewport).
	uint32_t m_viewportState[5];
	// GL depth state of the group's first draw: enabled, write enabled, GL func enum,
	// depth-range near/far (float bits).
	uint32_t m_depthState[5];
	// GL stencil state of the group's first draw (same encoding as DrawDesc::m_stencilState).
	uint32_t m_stencilState[16];
	// GL polygon offset state of the group's first draw (DrawDesc::m_polygonOffsetState).
	uint32_t m_polygonOffsetState[3];
	// ISP control-word A object type (bits [18:15]): 0 = triangles, 0x8000 = lines,
	// 0x10000/0x18000/0x20000 = point/sprite modes. Lines must set OBJTYPE_LINE or the ISP
	// rasterizes them as degenerate triangles (PVR: aui32GLESPrimToISPPrim / ISPA_OBJTYPE_*).
	uint32_t m_ispObjectType;
	uint32_t m_ispObjectTypeValid;
	// MTE ISP word A PLWIDTH bits [31:28] = (lineWidth-1)<<28; see bundle desc.
	uint32_t m_ispPointLineWidth;
	// Occlusion-query visibility test of the group's first draw (core/query_state.h): GXM
	// visibility enable/index/op bits written into the MTE front/back ISP and bias words.
	// m_ispVisibilityEnable == 0 leaves the state words unchanged (no visibility test).
	uint32_t m_ispVisibilityEnable;
	uint32_t m_ispVisibilityIndex;
	uint32_t m_ispVisibilityOp;
	const uint32_t *m_vertexStreamDeviceAddresses;
	uint32_t m_vertexStreamAddressCount;
	// Sampler bindings: bound textures for the program's sampler uniforms.
	const BundleSamplerPOD *m_samplers;
	uint32_t m_samplerCount;
	// 1 when the backend's one-shot multi-state append re-patches every state-slot and
	// uniform-address word itself (state-job data word 0, per-state vertex/fragment DMA
	// default-UB words, constant-block default-UB words, UBO refs). With this set, the
	// provider's frame-bundle cache ignores m_mteStateDataDeviceAddress and
	// m_uniformDataDeviceAddress in its key and returns one shared emitted bundle per
	// surface/state combination; without it the cache is bypassed.
	uint32_t m_oneShotRepatch;
};

struct BundleFrameOutputPOD
{
	uint32_t m_valid;

	// kick::StateJobInput
	uint32_t m_stateJobProgramAddress;
	uint32_t m_stateJobProgramDataSize;
	// Full STATE-object PDS block (11 words = 0x20 data + 3 instruction words). Multi-state
	// kicks copy this per group (patching word 0 to the group's state-data slot); copying
	// only the data segment leaves the PDS instructions behind and faults the GPU.
	uint32_t m_stateJobProgramWords[11];
	uint32_t m_stateJobProgramWordCount;
	const uint32_t *m_stateDataWords;
	uint32_t m_stateDataWordCount;
	uint32_t m_stateJobUsePipe;
	uint32_t m_stateJobPartitions;
	uint32_t m_doublePixelPartitions; // 1 for 64-bit (F16x4) fragment outputs
	uint32_t m_vertexStateJobUseAttributeWords;

	// draw variant
	uint32_t m_vertexPdsAddress;
	uint32_t m_vertexPdsDataSize;
	uint32_t m_vertexPdsDataSizeBytes;
	const uint32_t *m_vertexPdsDataWords;
	uint32_t m_vertexPdsDataWordCount;
	// Full vertex-PDS program image (data segment + PDS instruction words). Multi-draw
	// kicks must copy the whole program per draw; a data-segment-only copy leaves the
	// instructions behind and the GPU executes staging garbage after the data.
	const uint32_t *m_vertexPdsProgramWords;
	uint32_t m_vertexPdsProgramWordCount;
	uint32_t m_vertexAttributePayloadBytes;
	uint32_t m_vertexDmsMaxInputInstances;
	uint32_t m_vertexDmsMaxVerticesPerPartition;
	uint32_t m_vertexDmsWord;

	// terminate job
	uint32_t m_terminateProgramAddress;
	uint32_t m_terminateDataSize;

	// kick fields
	uint32_t m_edmPixelPdsAddress;
	uint32_t m_edmPixelPdsDataSize;
	uint32_t m_edmPixelPdsInfo;
	uint32_t m_specObject[3];
	uint32_t m_backgroundPdsState[3];
	uint32_t m_hasBackground;
	const void *m_backgroundBundle; // streams::BackgroundObjectBundle*

	uint32_t m_uniformDmaWordCount;
	uint32_t m_uniformDmaBlock[16];
	uint32_t m_streamPatchCount;
	struct StreamPatch
	{
		uint32_t m_streamIndex;
		uint32_t m_byteOffset;
		uint32_t m_dataWord;
	};
	StreamPatch m_streamPatches[8];
	uint32_t m_uniformDmaStagedWords[16];
	uint32_t m_uniformDmaStagedWordCount;
	uint32_t m_uniformDmaDefaultUbWordCount;
	uint32_t m_uniformDmaDefaultUbWords[8];
	uint32_t m_fragmentUniformDmaDefaultUbWordCount;
	uint32_t m_fragmentUniformDmaDefaultUbWords[8];
	// GXP literal/constant block staged per draw (gxm gxmContextWriteConstantBlock):
	// the words at m_constantBlockDmaWordIndex of m_uniformDmaStagedWords receive this
	// block's device address. 0xFFFFFFFF = the program has no constant-block entry.
	uint32_t m_constantBlockStagedWords[128];
	uint32_t m_constantBlockStagedWordCount;
	uint32_t m_constantBlockDmaWordIndex;
	uint32_t m_constantBlockDefaultUbPatchCount;
	uint32_t m_constantBlockDefaultUbPatchWord[8];
	uint32_t m_constantBlockDefaultUbPatchByteOffset[8];
	// Fragment-stage constant block (staged into the fragment DMA staging block; the
	// fragment DMA block word m_fragmentConstantBlockDmaWordIndex receives its address).
	uint32_t m_fragmentConstantBlockStagedWords[128];
	uint32_t m_fragmentConstantBlockStagedWordCount;
	uint32_t m_fragmentConstantBlockDmaWordIndex;
	uint32_t m_fragmentConstantBlockDefaultUbPatchCount;
	uint32_t m_fragmentConstantBlockDefaultUbPatchWord[8];
	uint32_t m_fragmentConstantBlockDefaultUbPatchByteOffset[8];
	// Constant-texture refs (vertex/fragment constant block entries filled from bound
	// texture control words; textureWord = unit*4 + controlWord index).
	uint32_t m_constantTextureCount;
	uint32_t m_constantTextureDataWord[64];
	uint32_t m_constantTextureWord[64];
	uint32_t m_fragmentConstantTextureCount;
	uint32_t m_fragmentConstantTextureDataWord[64];
	uint32_t m_fragmentConstantTextureWord[64];
	// Explicit uniform-block bufferRefs: constant-block dataWord <- UBO device address + offset.
	uint32_t m_constantUboRefCount;
	uint32_t m_constantUboRefDataWord[8];
	uint32_t m_constantUboRefBufferIndex[8];
	uint32_t m_constantUboRefOffset[8];
	uint32_t m_fragmentConstantUboRefCount;
	uint32_t m_fragmentConstantUboRefDataWord[8];
	uint32_t m_fragmentConstantUboRefBufferIndex[8];
	uint32_t m_fragmentConstantUboRefOffset[8];
	uint32_t m_vertexPdsStagedWords[32];
	uint32_t m_vertexPdsStagedWordCount;
	uint32_t m_vertexPdsStagedDataSize;

	// Sampler bindings: [unit|target<<16, deviceAddress, cw0..cw3] per sampler.
	uint32_t m_samplerBindingWords[kg_maxBundleSamplers * kg_samplerBindingWordsPerSampler];
	uint32_t m_samplerBindingWordCount;
	uint32_t m_samplerCount;

	// Fragment sampler mapping (from ProgramVariantInfo): sampled fragment inputs in
	// GXP order, texture unit per input. The backend builds the fragment texture-state
	// block from these + getTextureInfo() control words.
	uint32_t m_fragmentSamplerCount;
	uint32_t m_fragmentTextureIndices[16];
	uint32_t m_fragmentSamplerBits[16];
	uint32_t m_fragmentIteratorBits[16];
	uint32_t m_fragmentInputWords[16];
	// All fragment inputs in GXP order (non-sampled inputs only get an iterator).
	uint32_t m_fragmentInputCount;
	uint32_t m_fragmentInputSampled[32];
	uint32_t m_fragmentInputTextureIndices[32];
	uint32_t m_fragmentInputSamplerBits[32];
	uint32_t m_fragmentInputIteratorBits[32];
	uint32_t m_fragmentInputWordsAll[32];

	uint32_t m_fragmentCodeAddress;
	uint32_t m_fragmentTaskControl;
	uint32_t m_fragmentTexCoordRemap[10];

	// PDS_STATE publication: copy of the emitted MTE state-data words plus the index
	// of the pdsState[2] word (0xFFFFFFFF when the group is not emitted). The backend
	// patches stateWordsCopy[index] = fragmentPdsStateWord(stagingGpu, totalSize).
	uint32_t m_stateWordsCopy[25];
	uint32_t m_stateWordCount;
	uint32_t m_pdsStateWordIndex;

	// Fragment-side PDS_STATE support: staged fragment uniform DMA block (word 0 patched
	// with the default uniform buffer device address) and the static pdsState words.
	uint32_t m_fragmentUniformDmaStagedWords[16];
	// Byte offset of the fragment default uniform buffer inside the uploaded block
	// (ProgramDesc::m_fragmentUniformOffset). The kick path must rebind the fragment DMA
	// word 0 to drawUniformAddress + this offset.
	uint32_t m_fragmentUniformOffsetBytes;
	uint32_t m_fragmentUniformDmaStagedWordCount;
	uint32_t m_fragmentUniformDmaDataSizeBytes;
	uint32_t m_fragmentPdsStateWord;
	uint32_t m_fragmentDmsWord;
	uint32_t m_pdsStateBaseWordIndex;
};

void *createDefaultProgramBundleProvider();
// Sets the driver-reported USSE attribute-register count on an opaque provider; must be
// called before initializeDefaultProgramBundleProvider().
void setDefaultProgramBundleProviderUsseRegisterCount(void *provider, uint32_t count);
bool initializeDefaultProgramBundleProvider(void *provider, const BundleHeapConfigPOD &heaps);
void shutdownDefaultProgramBundleProvider(void *provider);
bool registerProgramPairWithProvider(void *provider, const void *vertexBinary,
	uint32_t vertexBinarySize, const void *fragmentBinary, uint32_t fragmentBinarySize,
	uint32_t *outVertexProgram, uint32_t *outFragmentProgram);
// Called once per logical frame before any buildFrameBundleWithProvider call.
void beginFrameDefaultProgramBundleProvider(void *provider);
void endFrameDefaultProgramBundleProvider(void *provider);

bool buildFrameBundleWithProvider(void *provider, const BundleFrameInputPOD &input,
	BundleFrameOutputPOD *outBundle);
// True when the frame-bundle cache already holds a bundle for this input (no ProgramLayer
// heap emission would happen). Used by the backend to decide whether it can assemble the
// frame before waiting the previous GPU frame.
bool frameBundleCacheHitWithProvider(void *provider, const BundleFrameInputPOD &input);
// Overlap scheduling probe: 0 = cache hit (no emission), 1 = cache miss that can be emitted
// above the current per-frame heap cursor and cached without waiting the previous GPU frame,
// 2 = miss that needs the previous-frame wait and heap reclaim before emission.
uint32_t frameBundleCacheProbeWithProvider(void *provider, const BundleFrameInputPOD &input);

} // namespace sgxl

#endif // SGXL_BACKEND_PROGRAM_BUNDLE_PROVIDER_API_H
