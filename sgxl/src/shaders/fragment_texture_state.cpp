#include "shaders/fragment_texture_state.h"

#include "utils/dbg.h"

namespace sgxl {

namespace {

// gxm reference gxmPdsDataWord (REF pds_sce.c:348-358) and gxmPdsDoutWords table.
uint32_t gxmPdsDoutControlWord(uint32_t dst, uint32_t slot, uint32_t count)
{
	static const uint32_t kg_doutWords[4][4] = {
		{ 0x07000000u, 0x07000100u, 0x07000180u, 0x070001B0u },
		{ 0x07000550u, 0x07000650u, 0x070006D0u, 0u },
		{ 0x07000AA0u, 0x07000BA0u, 0x07000B20u, 0x07000B10u },
		{ 0x07000FF0u, 0x07000CF0u, 0x07000C70u, 0u },
	};
	return kg_doutWords[slot & 3u][count - 1u] | dst | ((slot >> 2u) << 12) |
		(((slot >> 2u) + ((slot >> 1u) & 1u)) << 18);
}

} // namespace

uint32_t buildFragmentTextureStateBlock(const FragmentTextureStateInput &input,
	uint32_t *dstWords, uint32_t dstWordCapacity, uint32_t *outDataSizeBytes,
	uint32_t *outTotalSizeBytes)
{
	if (dstWords == 0 || outDataSizeBytes == 0 || outTotalSizeBytes == 0 ||
		input.m_samplerCount > 16u)
	{
		return 0;
	}

	// GXM-accurate path: the fragment input table lists ALL inputs (gxmPdsBuildFragmentProgram
	// in the GXM reference driver). Every input gets an iterator DOUTI instruction + iterator
	// data word; sampled inputs additionally get a DOUTT texture fetch. This is required for
	// non-sampled special inputs such as SPRITECOORD (gl_PointCoord).
	if (input.m_inputCount != 0u)
	{
		const uint32_t inputCount = input.m_inputCount > 32u ? 32u : input.m_inputCount;
		uint32_t sampledCount = 0u;
		uint32_t nonSampledCount = 0u;
		for (uint32_t i = 0; i < inputCount; i++)
		{
			if (input.m_inputSampled[i] != 0u)
			{
				sampledCount++;
			}
			else
			{
				nonSampledCount++;
			}
		}
		if (sampledCount > 16u || (sampledCount != 0u && input.m_textureControlWords == 0))
		{
			return 0;
		}
		const uint32_t dataWords = (3u + 5u * sampledCount + nonSampledCount + 3u) & ~3u;
		const uint32_t codeWords = 2u + 2u * sampledCount + nonSampledCount;
		const uint32_t totalWords = dataWords + codeWords;
		// PDS data-size field is 5 bits at bit 27 (max 496 B = 124 words on SGX543).
		if (dataWords * 4u > 496u || totalWords > dstWordCapacity)
		{
			return 0;
		}
		const uint32_t controlWords = 4u * sampledCount;
		for (uint32_t i = 0; i < controlWords; i++)
		{
			dstWords[i] = input.m_textureControlWords[i];
		}
		dstWords[controlWords] = input.m_codeAddress;
		dstWords[controlWords + 1u] = input.m_taskControl;
		for (uint32_t i = controlWords + 2u; i < dataWords; i++)
		{
			dstWords[i] = 0u;
		}
		uint32_t instruction = dataWords;
		// DOUTD MOVS that loads code address/task control/zero into the USSE constants.
		dstWords[instruction++] = gxmPdsDoutControlWord(5u, controlWords, 3u);
		uint32_t slot = controlWords + 3u;
		uint32_t sampler = 0u;
		for (uint32_t i = 0; i < inputCount; i++)
		{
			uint32_t iterator = input.m_inputWords[i];
			if (input.m_texCoordRemap != 0)
			{
				uint32_t uv = (iterator & 0xF000u) >> 12u;
				if (uv < 10u)
				{
					uv = input.m_texCoordRemap[uv];
				}
				uint32_t coord = iterator & 0xFu;
				if (coord < 10u)
				{
					coord = input.m_texCoordRemap[coord];
				}
				iterator = (iterator & 0xFFFF0FF0u) | (uv << 12u) | coord;
			}
			const uint32_t high = slot >> 2u;
			uint32_t iteratorWord;
			if ((slot & 2u) == 0u)
			{
				iteratorWord = (high << 12) | (high << 18) | 0x07000002u;
				if ((slot & 1u) != 0u)
				{
					iteratorWord |= 0x00000500u;
				}
			}
			else
			{
				iteratorWord = (high << 12) | 0x07000000u |
					(((slot & 1u) != 0u) ? 0x00000F02u : 0x00000A02u) | ((high + 1u) << 18);
			}
			dstWords[instruction++] = iteratorWord | input.m_inputIteratorBits[i];
			dstWords[slot] = iterator;
			slot++;
			if (input.m_inputSampled[i] != 0u)
			{
				dstWords[instruction++] = input.m_inputSamplerBits[i] | 0x07000004u |
					((sampler & 0x3FFFFFFFu) << 18) | ((sampler & 0x3FFFFFFFu) << 12);
				sampler++;
			}
		}
		dstWords[instruction++] = 0xAF000000u;
		*outDataSizeBytes = dataWords * 4u;
		*outTotalSizeBytes = totalWords * 4u;
		return totalWords;
	}

	if (input.m_textureControlWords == 0)
	{
		return 0;
	}
	const uint32_t n = input.m_samplerCount;
	if (n == 0u)
	{
		// No sampled inputs: leave the emitted fragment PDS words untouched.
		*outDataSizeBytes = 0u;
		*outTotalSizeBytes = 0u;
		return 0u;
	}
	const uint32_t dataWords = ((3u + 5u * n) + 3u) & ~3u;
	const uint32_t codeWords = 2u + 2u * n;
	const uint32_t totalWords = dataWords + codeWords;
	if (n > 16u || dataWords * 4u > 496u || totalWords > dstWordCapacity)
	{
		return 0;
	}
	for (uint32_t i = 0; i < 4u * n; i++)
	{
		dstWords[i] = input.m_textureControlWords[i];
	}
	dstWords[4u * n] = input.m_codeAddress;
	dstWords[4u * n + 1u] = input.m_taskControl;
	// Data word layout from gxm gxmPdsBuildFragmentProgram (pds_sce.c): after the texture
	// control words come the USSE code address, its task control, one zero word, then one
	// iterator word per sampled input starting at word 4n+3. The iterator slots must be
	// filled at 4n+3; a zeroed iterator slot corrupts the fragment iterator/fetch program.
	dstWords[4u * n + 2u] = 0u;
	for (uint32_t i = 4u * n + 3u; i < dataWords; i++)
	{
		dstWords[i] = 0u;
	}
	for (uint32_t i = 0u; i < n; i++)
	{
		uint32_t iterator = input.m_iteratorDataWord[i];
		if (input.m_texCoordRemap != 0)
		{
			// Same texcoord remap gxm applies before storing the iterator word
			// (gxmPdsBuildFragmentProgram, pds_sce.c 395-410).
			uint32_t uv = (iterator & 0xF000u) >> 12u;
			if (uv < 10u)
			{
				uv = input.m_texCoordRemap[uv];
			}
			uint32_t coord = iterator & 0xFu;
			if (coord < 10u)
			{
				coord = input.m_texCoordRemap[coord];
			}
			iterator = (iterator & 0xFFFF0FF0u) | (uv << 12u) | coord;
		}
		dstWords[4u * n + 3u + i] = iterator;
	}
	uint32_t instruction = dataWords;
	dstWords[instruction++] = gxmPdsDoutControlWord(5u, 4u * n, 3u);
	uint32_t sampler = 0u;
	for (uint32_t i = 0; i < n; i++)
	{
		const uint32_t slot = 4u * n + 3u + i;
		const uint32_t high = slot >> 2u;
		uint32_t iteratorWord;
		if ((slot & 2u) == 0u)
		{
			iteratorWord = (high << 12) | (high << 18) | 0x07000002u;
			if ((slot & 1u) != 0u)
			{
				iteratorWord |= 0x00000500u;
			}
		}
		else
		{
			iteratorWord = (high << 12) | 0x07000000u |
				(((slot & 1u) != 0u) ? 0x00000F02u : 0x00000A02u) | ((high + 1u) << 18);
		}
		dstWords[instruction++] = iteratorWord | input.m_iteratorBits[i];
		// Texture-fetch instruction: the sampler counter only counts sampled inputs
		// (gxm gxmPdsBuildFragmentProgram, pds_sce.c).
		dstWords[instruction++] = input.m_samplerBits[i] | 0x07000004u |
			((sampler & 0x3FFFFFFFu) << 18) | ((sampler & 0x3FFFFFFFu) << 12);
		sampler++;
	}
	dstWords[instruction++] = 0xAF000000u;
	*outDataSizeBytes = dataWords * 4u;
	*outTotalSizeBytes = totalWords * 4u;
	return totalWords;
}

uint32_t fragmentPdsStateWord(GpuAddress blockDeviceAddress, uint32_t blockSizeBytes)
{
	return ((blockDeviceAddress << 1u) >> 5u) | ((blockSizeBytes >> 4u) << 27u);
}

} // namespace sgxl
