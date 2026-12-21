#ifndef SGXL_SHADERS_FRAGMENT_TEXTURE_STATE_H
#define SGXL_SHADERS_FRAGMENT_TEXTURE_STATE_H

#include "utils/common_types.h"

namespace sgxl {

// Fragment texture-state block builder (docs/design/TEXTURE_SAMPLER_PDS.md sections 4/5).
// Per-draw gxm fragment PDS block: 4 control words per sampled input (unit order), then
// code address/task control/iterator data (padded to the 4-word data size), then DOUTD
// MOVS, per-input DOUTI iterator + DOUTT fetch, PDS halt. The backend supplies the texture
// control words from getTextureInfo() for the program group's bound units (controlWords[2]
// is the texture device VA & ~3).
struct FragmentTextureStateInput
{
	// All fragment inputs in GXP order (GXM fragment input table). Non-sampled inputs
	// (m_inputSampled == 0) get an iterator-only DOUTI entry; sampled inputs additionally get
	// a DOUTT texture fetch. This mirrors gxmPdsBuildFragmentProgram exactly.
	uint32_t m_inputCount;
	uint32_t m_inputSampled[32];
	uint32_t m_inputIteratorBits[32];
	uint32_t m_inputSamplerBits[32];
	uint32_t m_inputWords[32];

	GpuAddress m_codeAddress;
	uint32_t m_taskControl;
	const uint32_t *m_textureControlWords; // 4*S words, sampled inputs in input order
	const uint32_t *m_texCoordRemap; // 10 selectors, or null
	// Legacy sampled-only path (used when m_inputCount == 0): m_samplerCount sampled inputs
	// in sampler order with no non-sampled iterators.
	uint32_t m_samplerCount;
	uint32_t m_samplerBits[16];
	uint32_t m_iteratorBits[16];
	uint32_t m_iteratorDataWord[16];
};

// Returns block word count (0 when no samplers / invalid / capacity too small), data
// segment size (3+5N rounded up to 4 words) and total block size in bytes.
uint32_t buildFragmentTextureStateBlock(const FragmentTextureStateInput &input,
	uint32_t *dstWords, uint32_t dstWordCapacity, uint32_t *outDataSizeBytes,
	uint32_t *outTotalSizeBytes);

// MTE PDS_STATE word2 for a published block: ((addr << 1) >> 5) | (size >> 4) << 27.
uint32_t fragmentPdsStateWord(GpuAddress blockDeviceAddress, uint32_t blockSizeBytes);

} // namespace sgxl

#endif // SGXL_SHADERS_FRAGMENT_TEXTURE_STATE_H
