#include "shaders/frame_kick_bundle.h"
#include "shaders/fragment_texture_state.h"

namespace sgxl {

// Per-draw patch recipe helpers (see frame_kick_bundle.h for the contract). These are
// pure word operations: the backend stages the emitted blocks into its own GPU-visible
// memory, applies these patches and then writes the resulting device addresses into its
// VDM stream / state objects.

bool stageUniformDmaBlock(const FrameKickBundle &bundle, uint32_t *dstWords,
	uint32_t dstWordCapacity, GpuAddress defaultUniformBufferDeviceAddress,
	uint32_t *outWordCount)
{
	if (dstWords == 0 || outWordCount == 0)
	{
		return false;
	}
	const uint32_t wordCount = bundle.m_uniformDmaWordCount;
	if (wordCount == 0u || wordCount > bundle.m_uniformDmaTotalSizeBytes / 4u
		|| wordCount > dstWordCapacity || defaultUniformBufferDeviceAddress == 0u
		|| defaultUniformBufferDeviceAddress == kInvalidGpuAddress)
	{
		return false;
	}
	const uint32_t patchedWord = bundle.m_uniformDmaPatchedWord;
	if (bundle.m_uniformDmaPatchedWordKind != kFramePatchUniformBufferDeviceAddress
		|| patchedWord >= wordCount)
	{
		return false;
	}

	// Words are copied verbatim first (the emitted DMA control words carry no other
	// device addresses); only the default-UB address word is rebound.
	for (uint32_t i = 0; i < wordCount; i++)
	{
		dstWords[i] = bundle.m_uniformDmaBlock[i];
	}
	dstWords[patchedWord] = defaultUniformBufferDeviceAddress;
	*outWordCount = wordCount;
	return true;
}

bool stageVertexPdsForDraw(const FrameKickBundle &bundle, uint32_t *dstWords,
	uint32_t dstWordCapacity, const GpuAddress *vertexStreamDeviceAddresses,
	uint32_t streamAddressCount, uint32_t *outWordCount, uint32_t *outPatchedWordCount)
{
	if (dstWords == 0 || outWordCount == 0 || outPatchedWordCount == 0)
	{
		return false;
	}
	const uint32_t wordCount = bundle.m_vertexPdsWordCount;
	if (wordCount == 0u || wordCount * 4u > bundle.m_vertexPdsTotalSizeBytes
		|| wordCount > dstWordCapacity)
	{
		return false;
	}
	if (bundle.m_vertexPdsDataSizeBytes > bundle.m_vertexPdsTotalSizeBytes)
	{
		return false;
	}

	// Validate every patch before writing anything.
	const uint32_t patchCount = bundle.m_vertexStreamPatchCount;
	if (patchCount > kMaxVertexAttributes)
	{
		return false;
	}
	const uint32_t dataWords = bundle.m_vertexPdsDataSizeBytes / 4u;
	for (uint32_t i = 0; i < patchCount; i++)
	{
		const FrameVertexStreamPatch &patch = bundle.m_vertexStreamPatches[i];
		if (patch.m_valueKind != kFramePatchVertexStreamDeviceAddress
			|| patch.m_streamIndex >= streamAddressCount
			|| vertexStreamDeviceAddresses == 0
			|| patch.m_dataWord >= dataWords
			|| vertexStreamDeviceAddresses[patch.m_streamIndex] == 0u
			|| vertexStreamDeviceAddresses[patch.m_streamIndex] == kInvalidGpuAddress)
		{
			return false;
		}
	}

	for (uint32_t i = 0; i < wordCount; i++)
	{
		dstWords[i] = bundle.m_vertexPdsWords[i];
	}
	for (uint32_t i = 0; i < patchCount; i++)
	{
		const FrameVertexStreamPatch &patch = bundle.m_vertexStreamPatches[i];
		dstWords[patch.m_dataWord] = vertexStreamDeviceAddresses[patch.m_streamIndex]
			+ patch.m_byteOffset;
	}
	*outWordCount = wordCount;
	*outPatchedWordCount = patchCount;
	return true;
}

} // namespace sgxl
