#include "shaders/emit/pds_program.h"

#include "shaders/emit/emit_common.h"

namespace sgxl {
namespace emit {

namespace {

const uint32_t kPdsAlignment = 16u;
const uint32_t kDmaControl = 0x07000003u; // GXM_PDS_DMA_CONTROL
const uint32_t kDmaEnd = 0x070001a5u; // GXM_PDS_DMA_END
const uint32_t kPdsHalt = 0xaf000000u; // GXM_PDS_HALT / GXM_PDS_END

// DOUTD control words by register bank and word count - 1 (pds_sce.c:19-24).
const uint32_t kPdsDoutWords[4][4] =
{
	{ 0x07000000u, 0x07000100u, 0x07000180u, 0x070001b0u },
	{ 0x07000550u, 0x07000650u, 0x070006d0u, 0x00000000u },
	{ 0x07000aa0u, 0x07000ba0u, 0x07000b20u, 0x07000b10u },
	{ 0x07000ff0u, 0x07000cf0u, 0x07000c70u, 0x00000000u }
};

const uint32_t kPdsFetchStream = 0x67800070u;
const uint32_t kPdsFetchStreamIndexed = 0x67820070u;
const uint32_t kPdsFetchAttribute = 0x2f0181a3u;

// Fixed PDS instruction words of gxm's vertex-fetch program generator (ref pds_sce.c): the
// terminate instruction used when the program has no streams, the indexed-fetch format/divider
// field values, and the fixed convert/tail instruction encodings emitted around them.
const uint32_t kPdsTerminateInstruction = 0x03000105u;
const uint32_t kPdsIndexedFetchFormat = 0x10000u;
const uint32_t kPdsIndexedFetchFormatWide = 0x30000u;
const uint32_t kPdsFetchDividerWord = 0x47606070u;
const uint32_t kPdsFetchConvertWord = 0xF7301030u;
const uint32_t kPdsFetchTailWord = 0x67800030u;

// gxmPdsDataWord (pds_sce.c:348-358).
uint32_t pdsDataWord(uint32_t dst, uint32_t slot, uint32_t count)
{
	const uint32_t instr = kPdsDoutWords[slot & 3u][(count - 1u) & 3u];
	return instr | dst | ((slot >> 2) << 12) | (((slot >> 2) + ((slot >> 1) & 1u)) << 18);
}

// gxmPdsDataSlot: where data word n lives - pairs, interleaved after the first two.
uint32_t pdsDataSlot(uint32_t n)
{
	return (n & 1u) | 2u | ((n & ~1u) << 1);
}

} // namespace

uint32_t vertexPdsSizeBytes(uint32_t attributeCount, const VertexStreamDesc *streams,
	uint32_t streamCount, uint32_t *outDataSizeBytes, bool instanced, bool indexed)
{
	// pds_sce.c:87-122 (gxmPdsVertexProgramSize).
	uint32_t code = attributeCount + 2u;
	for (uint32_t i = 0; i < streamCount; i++)
	{
		code += (streams[i].m_indexSource & 1u) != 0u ? 4u : 1u;
	}
	uint32_t dataWords;
	if (instanced)
	{
		code++;
		dataWords = streamCount + 2u;
	}
	else
	{
		dataWords = streamCount + 1u;
	}
	const uint32_t attributeData = (attributeCount + 1u) * 2u;
	if (indexed)
	{
		code++;
		dataWords++;
		code += 2u;
	}
	else if (instanced)
	{
		code += 2u;
	}

	uint32_t a = 0;
	if (attributeData != 0u)
	{
		a = ((attributeData - 2u) * 2u) | 1u;
	}
	uint32_t b = 0;
	if (dataWords != 0u)
	{
		b = (((dataWords - 1u) & 1u) | 2u) | ((dataWords - 1u) & ~1u) << 1;
	}
	if (b < a)
	{
		b = a;
	}
	const uint32_t data = (b + 4u) & ~3u;
	if (outDataSizeBytes != 0)
	{
		*outDataSizeBytes = data << 2;
	}
	return (data + code) * 4u;
}

bool buildVertexPds(CodeBuffer &buffer, const VertexAttributeDesc *attributes,
	uint32_t attributeCount, const VertexStreamDesc *streams, uint32_t streamCount,
	GpuAddress codeAddress, uint32_t taskControl, uint32_t instanceData, uint32_t indexData,
	bool instanced, bool indexed, PdsProgram *outProgram, ProgramStreamPatch *patches,
	uint32_t *outPatchCount)
{
	if (outProgram == 0 || (attributeCount != 0 && attributes == 0)
		|| (streamCount != 0 && streams == 0))
	{
		return false;
	}
	for (uint32_t i = 0; i < attributeCount; i++)
	{
		if (attributes[i].m_streamIndex >= streamCount)
		{
			return false;
		}
	}

	uint32_t dataSize = 0;
	const uint32_t reserveSize = vertexPdsSizeBytes(attributeCount, streams, streamCount,
		&dataSize, instanced, indexed);
	const uint32_t offset = buffer.reserve(reserveSize, kPdsAlignment);
	if (offset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *base = buffer.wordsAt(offset);
	if (base == 0)
	{
		return false;
	}
	uint32_t *instr = (uint32_t *)((uint8_t *)base + (dataSize & ~3u));
	uint32_t patchCount = 0;

	uint32_t last = streamCount;
	uint32_t programOffset;
	uint32_t term;
	uint32_t nextOffset;
	uint32_t high;
	uint32_t dataOffset;
	uint32_t odd;
	uint32_t word = 0;

	if (streamCount == 0)
	{
		programOffset = 4;
		term = kPdsTerminateInstruction;
		nextOffset = 8;
		high = 0;
		dataOffset = 0;
		odd = 0;
		if (!instanced)
		{
			goto finish;
		}
		word = 0x20u;
		goto instance;
	}

	{
		uint32_t dataIndex = 0;
		for (uint32_t stream = 0; stream < streamCount; stream++)
		{
			const VertexStreamDesc &streamDesc = streams[stream];
			uint32_t flag = streamDesc.m_indexSource;
			uint32_t *next = instr + 1;
			if ((flag & 2u) == 0u)
			{
				*instr = (stream << 9) | kPdsFetchStream;
				if ((flag & 1u) != 0u)
				{
					flag = kPdsIndexedFetchFormat;
					goto divide;
				}
			}
			else
			{
				*instr = (stream << 9) | kPdsFetchStreamIndexed;
				if ((flag & 1u) != 0u)
				{
					flag = kPdsIndexedFetchFormatWide;
divide:
					next = instr + 4;
					instr[3] = kPdsFetchDividerWord;
					instr[2] = kPdsFetchConvertWord;
					instr[1] = (stream << 9) | flag | kPdsFetchTailWord;
				}
			}
			base[pdsDataSlot(stream)] = streamDesc.m_strideBytes;
			instr = next;

			for (uint32_t i = 0; i < attributeCount; i++)
			{
				const VertexAttributeDesc &attribute = attributes[i];
				if (attribute.m_streamIndex != stream)
				{
					continue;
				}
				const uint32_t formatSize = attributeFormatSize(attribute.m_format);
				if (formatSize == 0u || attribute.m_componentCount == 0u)
				{
					return false;
				}
				const uint32_t dmaSize =
					(attribute.m_componentCount * formatSize + 3u) >> 2;
				*instr++ = ((dataIndex >> 1) << 18) | kPdsFetchAttribute;
				if (patches != 0 && patchCount < kMaxVertexAttributes)
				{
					patches[patchCount].m_streamIndex = stream;
					patches[patchCount].m_byteOffset = attribute.m_byteOffset;
					patches[patchCount].m_dataWord = dataIndex << 1;
					patchCount++;
				}
				base[dataIndex * 2u] = attribute.m_byteOffset;
				base[dataIndex * 2u + 1u] = (dmaSize - 1u)
					| (attribute.m_registerIndex << 8);
				dataIndex += 2u;
			}
		}

		odd = streamCount & 1u;
		high = (streamCount >> 1) << 12;
		dataOffset = dataIndex * 8u;
		nextOffset = pdsDataSlot(streamCount) << 2;
		term = ((dataIndex >> 1) << 18) | 0x03000105u;
		programOffset = dataOffset + 4u;
		if (!instanced)
		{
			goto finish;
		}
		if (odd == 0u)
		{
			word = 0x20u;
		}
		else
		{
			word = 0x30u;
		}
	}

instance:
	last = streamCount + 1u;
	word = high | 0x07800006u | (odd == 0u ? 0x200u : 0x300u) | word;
	odd = last & 1u;
	*instr++ = word;
	base[nextOffset / 4u] = instanceData << 8;
	nextOffset = pdsDataSlot(last) << 2;
	high = (last >> 1) << 12;

finish:
	if (indexed)
	{
		last++;
		word = high | 0x07840006u | (odd == 0u ? 0x200u : 0x300u)
			| (odd == 0u ? 0x20u : 0x30u);
		odd = last & 1u;
		*instr++ = word;
		high = (last >> 1) << 12;
		base[nextOffset / 4u] = indexData << 8;
		nextOffset = pdsDataSlot(last) << 2;
		instr[0] = word;
		instr[1] = word;
		instr += 2;
	}
	else if (instanced)
	{
		instr[0] = word;
		instr[1] = word;
		instr += 2;
	}
	*instr++ = high | term | (odd == 0u ? 0x80u : 0xc0u) | (odd == 0u ? 0x20u : 0x30u);
	base[dataOffset / 4u] = codeAddress;
	base[programOffset / 4u] = taskControl;
	base[nextOffset / 4u] = 0;
	*instr++ = kPdsHalt;

	outProgram->m_dataSizeBytes = dataSize;
	outProgram->m_totalSizeBytes = reserveSize;
	outProgram->m_offset = offset;
	outProgram->m_address = buffer.addressAt(offset);
	outProgram->m_instructionAddress = buffer.addressAt(offset + (dataSize & ~3u));
	if (outPatchCount != 0)
	{
		*outPatchCount = patchCount;
	}
	return true;
}

void patchVertexStreams(uint32_t *data, const ProgramStreamPatch *patches, uint32_t patchCount,
	const GpuAddress *streamAddresses)
{
	if (data == 0 || patches == 0 || streamAddresses == 0)
	{
		return;
	}
	for (uint32_t i = 0; i < patchCount; i++)
	{
		data[patches[i].m_dataWord] = streamAddresses[patches[i].m_streamIndex]
			+ patches[i].m_byteOffset;
	}
}

uint32_t fragmentPdsSizeBytes(const ProgramFragmentInput *inputs, uint32_t inputCount,
	uint32_t *outDataSizeBytes)
{
	// pds_sce.c:318-346 (gxmPdsFragmentProgramSize).
	uint32_t data;
	uint32_t code;
	if (inputCount == 0u)
	{
		if (outDataSizeBytes != 0)
		{
			*outDataSizeBytes = 4u << 2;
		}
		return 0x18u;
	}
	data = 3u;
	code = 2u;
	for (uint32_t i = 0; i < inputCount; i++)
	{
		if ((inputs[i].m_inputWord & 0xfu) == 0xfu)
		{
			code += 1u;
			data += 1u;
		}
		else
		{
			code += 2u;
			data += 5u;
		}
	}
	data = (data + 3u) & ~3u;
	if (outDataSizeBytes != 0)
	{
		*outDataSizeBytes = data << 2;
	}
	return (data + code) * 4u;
}

bool buildFragmentPds(CodeBuffer &buffer, const ProgramFragmentInput *inputs, uint32_t inputCount,
	const uint32_t *texCoordRemap, GpuAddress codeAddress, uint32_t taskControl,
	PdsProgram *outProgram)
{
	if (outProgram == 0 || (inputCount != 0 && inputs == 0))
	{
		return false;
	}
	uint32_t dataSize = 0;
	const uint32_t reserveSize = fragmentPdsSizeBytes(inputs, inputCount, &dataSize);
	const uint32_t offset = buffer.reserve(reserveSize, kPdsAlignment);
	if (offset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *base = buffer.wordsAt(offset);
	if (base == 0)
	{
		return false;
	}
	uint32_t *instr = (uint32_t *)((uint8_t *)base + dataSize);

	uint32_t slot = 0;
	uint32_t endOffset;
	uint32_t programOffset;
	uint32_t dataOffset;
	if (inputCount == 0u)
	{
		endOffset = 8;
		programOffset = 4;
		dataOffset = 0;
	}
	else
	{
		// The texture control words of every sampled input are patched in by the draw
		// path; the skeleton leaves room for four words per sampled input.
		for (uint32_t i = 0; i < inputCount; i++)
		{
			if ((inputs[i].m_inputWord & 0xfu) != 0xfu)
			{
				slot += 4u;
			}
		}
		dataOffset = slot * 4u;
		programOffset = dataOffset + 4u;
		endOffset = dataOffset + 8u;
	}
	*instr++ = pdsDataWord(5u, slot, 3u);
	slot += 3u;
	base[dataOffset / 4u] = codeAddress;
	base[programOffset / 4u] = taskControl;
	base[endOffset / 4u] = 0;

	uint32_t sampler = 0;
	for (uint32_t i = 0; i < inputCount; i++)
	{
		uint32_t iterator = inputs[i].m_inputWord;
		if (texCoordRemap != 0)
		{
			uint32_t uv = (iterator & 0xf000u) >> 12;
			if (uv < kMaxFragmentTexCoords)
			{
				uv = texCoordRemap[uv];
			}
			uint32_t coord = iterator & 0xfu;
			if (coord < kMaxFragmentTexCoords)
			{
				coord = texCoordRemap[coord];
			}
			iterator = (iterator & 0xffff0ff0u) | (uv << 12) | coord;
		}
		const uint32_t high = slot >> 2;
		uint32_t word;
		if ((slot & 2u) == 0u)
		{
			if ((slot & 1u) == 0u)
			{
				word = (high << 12) | (high << 18) | 0x07000002u;
			}
			else
			{
				word = (high << 12) | (high << 18) | 0x07000502u;
			}
		}
		else
		{
			const uint32_t low = (slot & 1u) != 0u ? 0xf02u : 0xa02u;
			word = (high << 12) | low | 0x07000000u | ((high + 1u) << 18);
		}
		*instr++ = word | inputs[i].m_iteratorBits;
		slot++;
		base[slot - 1u] = iterator;
		if ((iterator & 0xfu) == 0xfu)
		{
			continue;
		}
		*instr++ = inputs[i].m_samplerBits | 0x07000004u
			| ((sampler & 0x3fffffffu) << 18) | ((sampler & 0x3fffffffu) << 12);
		sampler++;
	}
	*instr++ = kPdsHalt;

	outProgram->m_dataSizeBytes = dataSize;
	outProgram->m_totalSizeBytes = reserveSize;
	outProgram->m_offset = offset;
	outProgram->m_address = buffer.addressAt(offset);
	outProgram->m_instructionAddress = buffer.addressAt(offset + dataSize);
	return true;
}

uint32_t secondaryPdsSizeBytes(uint32_t dmaCount, uint32_t *outDataSizeBytes)
{
	// gxmPdsSimpleProgramSize (pds_sce.c:457-465).
	const uint32_t data = (dmaCount * 2u + 6u) & ~3u;
	if (outDataSizeBytes != 0)
	{
		*outDataSizeBytes = data << 2;
	}
	return (dmaCount + 2u + data) * 4u;
}

uint32_t writeSecondaryPdsBlock(uint32_t *words, uint32_t wordCapacity,
	const ProgramSecondaryDmaEntry *entries, uint32_t dmaCount,
	const GpuAddress *uniformBuffers, GpuAddress secondaryCodeAddress,
	uint32_t secondaryTaskControl, PdsProgram *outProgram)
{
	// gxmProgramWriteDmaBlock (gxm_internal.h:1014-1053).
	if (words == 0 || (dmaCount != 0 && entries == 0) || uniformBuffers == 0)
	{
		return 0;
	}
	uint32_t dataSize = 0;
	const uint32_t totalSize = secondaryPdsSizeBytes(dmaCount, &dataSize);
	if (wordCapacity < totalSize / 4u)
	{
		return 0;
	}
	zeroMemory(words, totalSize);

	const uint32_t controlOffset = ((dmaCount * 2u + 3u) & ~3u) + 4u;
	uint32_t *control = words + controlOffset;
	uint32_t *data = words;
	for (uint32_t i = 0; i < dmaCount; i++)
	{
		data[0] = uniformBuffers[entries[i].m_bufferIndex]
			+ entries[i].m_offsetWords * 4u;
		data[1] = (entries[i].m_wordCount - 1u)
			| (entries[i].m_destinationRegister << 8);
		*control++ = ((i >> 1) << 12) | ((i >> 1) << 18) | kDmaControl
			| ((i & 1u) << 11) | ((((i & 1u) * 2u) | 1u) << 8);
		data += 2;
	}
	// the USSE code reference: 16-byte aligned after the DMA list
	uint32_t byteOffset = (uint32_t)((uint8_t *)data - (uint8_t *)words);
	byteOffset = (byteOffset + 15u) & ~15u;
	uint32_t *code = (uint32_t *)((uint8_t *)words + byteOffset);
	code[0] = secondaryCodeAddress;
	code[1] = secondaryTaskControl;
	code[2] = 0;
	control[0] = (((dmaCount + 1u) >> 1) << 12) | (((dmaCount + 1u) >> 1) << 18)
		| kDmaEnd;
	control[1] = kPdsHalt;

	if (outProgram != 0)
	{
		outProgram->m_dataSizeBytes = dataSize;
		outProgram->m_totalSizeBytes = totalSize;
		outProgram->m_offset = 0;
		outProgram->m_address = 0;
		outProgram->m_instructionAddress = 0;
	}
	return totalSize / 4u;
}

} // namespace emit
} // namespace sgxl
