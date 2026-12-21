#include "utils/dbg.h"
#include "shaders/gxp_reflector.h"

#include <new>

namespace sgxl {

namespace {

// "GXP\0" little-endian.
static const uint32_t kGxpMagic = 0x00505847u;
static const uint32_t kGxpHeaderSize = 0x9cu;
static const uint32_t kGxpMaxParameters = 4096u;
static const uint32_t kGxpMaxFragmentInputs = 64u;
static const uint32_t kGxpMaxPhases = 64u;
static const uint32_t kGxpMaxLiterals = 65536u;
static const uint32_t kGxpMaxBufferRefs = 4096u;
static const uint32_t kGxpMaxTextureRefs = 4096u;
static const uint32_t kGxpMaxConstantTextures = 4096u;
static const uint32_t kGxpMaxDmaEntries = 4096u;
static const uint32_t kGxpMaxArenaBytes = 32u * 1024u * 1024u;

enum GxpHeaderOffset
{
	kGxpOffMagic = 0x00,
	kGxpOffMajorVersion = 0x04,
	kGxpOffMinorVersion = 0x05,
	kGxpOffSdkVersion = 0x06,
	kGxpOffSize = 0x08,
	kGxpOffBinaryGuid = 0x0c,
	kGxpOffSourceGuid = 0x10,
	kGxpOffProgramFlags = 0x14,
	kGxpOffBufferFlags = 0x18,
	kGxpOffTexUnitFlags = 0x1c,
	kGxpOffParameterCount = 0x24,
	kGxpOffParametersOffset = 0x28,
	kGxpOffVaryingsOffset = 0x2c,
	kGxpOffPrimaryRegCount = 0x30,
	kGxpOffSecondaryRegCount = 0x32,
	kGxpOffTempRegCount = 0x34,
	kGxpOffTempRegCount2 = 0x38,
	kGxpOffPrimaryPhaseCount = 0x3a,
	kGxpOffPrimaryInstructionCount = 0x3c,
	kGxpOffPrimaryProgramOffset = 0x40,
	kGxpOffSecondaryInstructionCount = 0x44,
	kGxpOffSecondaryProgramOffset = 0x48,
	kGxpOffEntryOffset = 0x4c,
	kGxpOffScratchBufferCount = 0x50,
	kGxpOffThreadBufferCount = 0x54,
	kGxpOffLiteralBufferCount = 0x58,
	kGxpOffDataBufferCount = 0x5c,
	kGxpOffTextureBufferCount = 0x60,
	kGxpOffDefaultUniformBufferCount = 0x64,
	kGxpOffLiteralBufferOffset = 0x68,
	kGxpOffLiteralCount = 0x70,
	kGxpOffLiteralsOffset = 0x74,
	kGxpOffBufferRefCount = 0x78,
	kGxpOffBufferRefsOffset = 0x7c,
	kGxpOffConstantTextureCount = 0x80,
	kGxpOffConstantTexturesOffset = 0x84,
	kGxpOffTextureRefCount = 0x88,
	kGxpOffTextureRefsOffset = 0x8c,
	kGxpOffSecondaryPdsDataCount = 0x90,
	kGxpOffSecondaryPdsDataOffset = 0x94,
	kGxpOffTextureQueriesOffset = 0x98
};

// GXP programFlags bits (ref/vita_re gxm_internal.h:436-457).
enum GxpProgramFlag
{
	kGxpProgramFragment = 0x00000001u,
	kGxpProgramDiscard = 0x00000008u,
	kGxpProgramDepthReplace = 0x00000010u,
	kGxpProgramSpriteCoord = 0x00000020u,
	kGxpProgramNativeColor = 0x00000040u,
	kGxpProgramFragColor = 0x00000080u,
	kGxpProgramMsaa2x = 0x00000100u,
	kGxpProgramMsaa4x = 0x00000200u,
	kGxpProgramOutputUndefined = 0x00010000u,
	kGxpProgramInstanced = 0x00020000u,
	kGxpProgramIndexed = 0x00040000u
};

struct ArenaBlock
{
	uint32_t m_offset;
	uint32_t m_size;
};

bool reserveBlock(uint64_t *cursor, uint32_t size, uint32_t alignment, ArenaBlock *block)
{
	if (size == 0)
	{
		block->m_offset = 0;
		block->m_size = 0;
		return true;
	}

	if (alignment == 0)
	{
		alignment = 8;
	}
	const uint64_t aligned = (*cursor + (alignment - 1)) & ~((uint64_t)alignment - 1);
	const uint64_t end = aligned + size;
	if (end > kGxpMaxArenaBytes)
	{
		return false;
	}
	block->m_offset = (uint32_t)aligned;
	block->m_size = size;
	*cursor = end;
	return true;
}

uint32_t decodeVertexOutputs(uint32_t outputs, uint32_t texCoordOutputs)
{
	uint32_t mask = kProgramOutputPosition;
	if (outputs & 0x200u)
	{
		mask |= kProgramOutputFog;
	}
	if (outputs & 0x800u)
	{
		mask |= kProgramOutputColor0;
	}
	if (outputs & 0x400u)
	{
		mask |= kProgramOutputColor1;
	}
	if (outputs & 0x100u)
	{
		mask |= kProgramOutputPointSize;
	}
	for (uint32_t i = 0; i < 8; i++)
	{
		if (outputs & (1u << i))
		{
			mask |= kProgramOutputClip0 << i;
		}
	}
	for (uint32_t i = 0; i < 10; i++)
	{
		if (texCoordOutputs & (7u << (i * 3)))
		{
			mask |= kProgramOutputTexCoord0 << i;
		}
	}
	return mask;
}

uint32_t decodeFragmentInputs(const ProgramFragmentInput *inputs, uint32_t inputCount)
{
	uint32_t mask = 0;
	for (uint32_t i = 0; i < inputCount; i++)
	{
		const uint32_t word = inputs[i].m_inputWord;

		if ((word & 0xfu) != 0xfu)
		{
			if (word & 0x400u)
			{
				mask |= kProgramInputSpriteCoord;
			}
			else
			{
				const uint32_t index = word & 0xfu;
				if (index <= 9)
				{
					mask |= kProgramInputTexCoord0 << index;
				}
			}
		}

		if ((word & 0xf000u) != 0xf000u)
		{
			if (word & 0x40000000u)
			{
				mask |= kProgramInputSpriteCoord;
			}
			else
			{
				switch (word & 0xf000u)
				{
				case 0x0000u:
				case 0x1000u:
				case 0x2000u:
				case 0x3000u:
				case 0x4000u:
				case 0x5000u:
				case 0x6000u:
				case 0x7000u:
				case 0x8000u:
				case 0x9000u:
					mask |= kProgramInputTexCoord0 << ((word >> 12) & 0xfu);
					break;
				case 0xa000u:
					mask |= kProgramInputColor0;
					break;
				case 0xb000u:
					mask |= kProgramInputColor1;
					break;
				case 0xc000u:
					mask |= kProgramInputFog;
					break;
				case 0xd000u:
					mask |= kProgramInputWPos;
					break;
				default:
					break;
				}
			}
		}
	}
	return mask;
}

static inline uint16_t readU16(const uint8_t *base, uint32_t offset)
{
	uint16_t value;
	copyMemory(&value, base + offset, 2);
	return value;
}

static inline uint32_t readU32(const uint8_t *base, uint32_t offset)
{
	uint32_t value;
	copyMemory(&value, base + offset, 4);
	return value;
}

static inline int32_t readS32(const uint8_t *base, uint32_t offset)
{
	int32_t value;
	copyMemory(&value, base + offset, 4);
	return value;
}

} // namespace

GxpReflector::GxpReflector() :
	m_usseAlignment(16),
	m_initialized(0),
	m_resultFlags(0),
	m_lastError(""),
	m_lastErrorOffset(0)
{
	zeroMemory(&m_allocator, sizeof(m_allocator));
}

ShaderResult GxpReflector::initialize(const GxpReflectorConfig &config)
{
	m_allocator = config.m_allocator;
	m_usseAlignment = config.m_usseAlignment != 0 ? config.m_usseAlignment : 16;
	if (m_usseAlignment != 8 && m_usseAlignment != 16)
	{
		m_usseAlignment = 16;
	}
	m_initialized = 1;
	m_resultFlags = 0;
	m_lastError = "";
	m_lastErrorOffset = 0;
	return kShaderResultOk;
}

void GxpReflector::shutdown()
{
	m_initialized = 0;
	zeroMemory(&m_allocator, sizeof(m_allocator));
}

uint32_t GxpReflector::getFormat() const
{
	return kProgramBinaryGxp;
}

uint32_t GxpReflector::getVersion() const
{
	return 1;
}

const char *GxpReflector::getLastError() const
{
	return m_lastError;
}

uint32_t GxpReflector::getLastErrorOffset() const
{
	return m_lastErrorOffset;
}

uint32_t GxpReflector::getResultFlags() const
{
	return m_resultFlags;
}

bool GxpReflector::fail(const char *message, uint32_t offset)
{
	m_lastError = message;
	m_lastErrorOffset = offset;
	return false;
}

ShaderResult GxpReflector::reflect(const ProgramBinary &binary,
	ReflectionMetadata *outReflection, ProgramCode *outCode)
{
	m_resultFlags = 0;
	m_lastError = "";
	m_lastErrorOffset = 0;

	if (outReflection == 0 || outCode == 0 || binary.m_data == 0)
	{
		fail("invalid reflector arguments", 0);
		return kShaderResultInvalidArgument;
	}

	zeroMemory(outReflection, sizeof(*outReflection));
	zeroMemory(outCode, sizeof(*outCode));

	if (binary.m_format != kProgramBinaryGxp)
	{
		fail("binary is not a GXP program", 0);
		return kShaderResultUnsupported;
	}

	if (!reflectInternal(binary, outReflection, outCode))
	{
		if (outReflection->m_owner != 0)
		{
			freeMemory(m_allocator, outReflection->m_owner);
		}
		zeroMemory(outReflection, sizeof(*outReflection));
		zeroMemory(outCode, sizeof(*outCode));
		return kShaderResultReflectFailed;
	}

	return kShaderResultOk;
}

void GxpReflector::releaseReflection(ReflectionMetadata &reflection, ProgramCode &code)
{
	if (reflection.m_owner != 0)
	{
		freeMemory(m_allocator, reflection.m_owner);
	}
	zeroMemory(&reflection, sizeof(reflection));
	zeroMemory(&code, sizeof(code));
}

bool GxpReflector::reflectInternal(const ProgramBinary &binary,
	ReflectionMetadata *outReflection, ProgramCode *outCode)
{
	const uint8_t *base = (const uint8_t *)binary.m_data;
	const uint32_t size = binary.m_size;

	if (size < kGxpHeaderSize)
	{
		return fail("GXP blob is smaller than the header", size);
	}

	const uint32_t magic = readU32(base, kGxpOffMagic);
	if (magic != kGxpMagic)
	{
		return fail("GXP magic mismatch", kGxpOffMagic);
	}

	const uint8_t majorVersion = base[kGxpOffMajorVersion];
	const uint8_t minorVersion = base[kGxpOffMinorVersion];
	if (majorVersion != 1 || (minorVersion != 4 && minorVersion != 5))
	{
		return fail("unsupported GXP version (expected 1.4/1.5)", kGxpOffMajorVersion);
	}

	const uint32_t declaredSize = readU32(base, kGxpOffSize);
	if (declaredSize < kGxpHeaderSize || declaredSize > size)
	{
		return fail("GXP size field is out of bounds", kGxpOffSize);
	}

	const uint32_t programFlags = readU32(base, kGxpOffProgramFlags);
	const bool fragment = (programFlags & kGxpProgramFragment) != 0;
	const uint32_t stage = fragment ? kShaderFragment : kShaderVertex;

	// --- first pass: validate tables and compute arena layout -----------------
	const uint32_t parameterCount = readU32(base, kGxpOffParameterCount);
	if (parameterCount > kGxpMaxParameters)
	{
		return fail("GXP parameter count out of range", kGxpOffParameterCount);
	}

	const int32_t parametersOffset =
		readS32(base, kGxpOffParametersOffset);
	uint32_t parametersBase = 0;
	if (parameterCount != 0)
	{
		if (parametersOffset == 0)
		{
			return fail("GXP parametersOffset is null", kGxpOffParametersOffset);
		}
		parametersBase = kGxpOffParametersOffset + (uint32_t)parametersOffset;
		const uint64_t end = (uint64_t)parametersBase + (uint64_t)parameterCount * 16u;
		if (parametersBase < kGxpHeaderSize || end > size)
		{
			return fail("GXP parameter table out of bounds", kGxpOffParametersOffset);
		}
	}

	// Parameter names: bounded scan, one allocation block for all names.
	uint32_t parameterNameBytes = 0;
	uint32_t strippedNames = 0;
	for (uint32_t i = 0; i < parameterCount; i++)
	{
		const uint32_t entryOffset = parametersBase + i * 16u;
		const int32_t nameOffset = readS32(base, entryOffset);
		if (nameOffset == 0)
		{
			strippedNames++;
			continue;
		}
		const uint32_t nameStart = entryOffset + (uint32_t)nameOffset;
		if (nameStart < kGxpHeaderSize || nameStart >= size)
		{
			return fail("GXP parameter name out of bounds", entryOffset);
		}
		uint32_t length = 0;
		while (nameStart + length < size && base[nameStart + length] != '\0')
		{
			length++;
		}
		if (nameStart + length >= size)
		{
			return fail("GXP parameter name is not terminated", nameStart);
		}
		parameterNameBytes += length + 1u;
	}
	if (parameterCount != 0 && strippedNames == parameterCount)
	{
		m_resultFlags |= kGxpFlagSymbolsStripped;
	}

	// Varyings.
	const int32_t varyingsOffset = readS32(base, kGxpOffVaryingsOffset);
	if (varyingsOffset == 0)
	{
		return fail("GXP varyingsOffset is null", kGxpOffVaryingsOffset);
	}
	const uint32_t varyingsBase = kGxpOffVaryingsOffset + (uint32_t)varyingsOffset;
	const uint32_t varyingsSize = fragment ? 20u : 32u;
	if (varyingsBase < kGxpHeaderSize || (uint64_t)varyingsBase + varyingsSize > size)
	{
		return fail("GXP varyings table out of bounds", kGxpOffVaryingsOffset);
	}

	ProgramVertexIo vertexIo;
	ProgramFragmentIo fragmentIo;
	zeroMemory(&vertexIo, sizeof(vertexIo));
	zeroMemory(&fragmentIo, sizeof(fragmentIo));
	uint32_t fragmentInputsBase = 0;

	if (fragment)
	{
		const uint16_t outputRegister = readU16(base, varyingsBase + 8);
		const uint8_t outputRegisterType = base[varyingsBase + 10];
		const uint8_t outputComponentCount = base[varyingsBase + 11];
		const uint16_t inputCount = readU16(base, varyingsBase + 12);
		const uint16_t textureIndexCount = readU16(base, varyingsBase + 14);
		const int32_t inputsOffset = readS32(base, varyingsBase + 16);
		SGXL_UNUSED(textureIndexCount);

		if (inputCount > kGxpMaxFragmentInputs)
		{
			return fail("GXP fragment input count out of range", varyingsBase);
		}

		if (inputCount != 0)
		{
			if (inputsOffset == 0)
			{
				return fail("GXP fragment inputsOffset is null", varyingsBase + 16);
			}
			fragmentInputsBase = varyingsBase + 16u + (uint32_t)inputsOffset;
			// GxmProgramFragmentInput is 4 x u32 (word, textureIndex, iteratorBits,
			// samplerBits): 16 bytes per entry (ref gxm_internal.h). Entries must be read
			// with a 16-byte stride; a 12-byte stride shifts the PDS iterator and sampler
			// bits of every entry after the first.
			const uint64_t end = (uint64_t)fragmentInputsBase
				+ (uint64_t)inputCount * 16u;
			if (fragmentInputsBase < kGxpHeaderSize || end > size)
			{
				return fail("GXP fragment input table out of bounds", varyingsBase + 16);
			}
		}

		fragmentIo.m_outputRegister = outputRegister;
		fragmentIo.m_outputRegisterType = outputRegisterType;
		fragmentIo.m_outputComponentCount = outputComponentCount;
		fragmentIo.m_inputCount = inputCount;
	}
	else
	{
		vertexIo.m_inputMask[0] = readU32(base, varyingsBase + 0);
		vertexIo.m_inputMask[1] = readU32(base, varyingsBase + 4);
		vertexIo.m_inputRegFormatMask[0] = readU32(base, varyingsBase + 8);
		vertexIo.m_inputRegFormatMask[1] = readU32(base, varyingsBase + 12);
		const uint32_t outputs = readU32(base, varyingsBase + 16);
		const uint32_t texCoordOutputs = readU32(base, varyingsBase + 20);
		vertexIo.m_outputRegisterMask[0] = outputs;
		vertexIo.m_outputRegisterMask[1] = readU32(base, varyingsBase + 24);
		vertexIo.m_instanceData = readU16(base, varyingsBase + 28);
		vertexIo.m_indexData = readU16(base, varyingsBase + 30);
		vertexIo.m_outputTexCoordMask = texCoordOutputs;
		vertexIo.m_outputMask = decodeVertexOutputs(outputs, texCoordOutputs);
	}

	// Literals / buffer refs / texture refs / constant textures / secondary DMA.
	const uint32_t literalCount = readU32(base, kGxpOffLiteralCount);
	const uint32_t bufferRefCount = readU32(base, kGxpOffBufferRefCount);
	const uint32_t constantTextureCount =
		readU32(base, kGxpOffConstantTextureCount);
	const uint32_t textureRefCount = readU32(base, kGxpOffTextureRefCount);
	uint32_t dmaCount = readU32(base, kGxpOffSecondaryPdsDataCount);

	if (literalCount > kGxpMaxLiterals || bufferRefCount > kGxpMaxBufferRefs
		|| constantTextureCount > kGxpMaxConstantTextures
		|| textureRefCount > kGxpMaxTextureRefs || dmaCount > kGxpMaxDmaEntries)
	{
		return fail("GXP table count out of range", kGxpOffLiteralCount);
	}

	uint32_t literalsBase = 0;
	uint32_t bufferRefsBase = 0;
	uint32_t constantTexturesBase = 0;
	uint32_t textureRefsBase = 0;
	uint32_t dmaBase = 0;
	struct TableCheck
	{
		uint32_t m_fieldOffset;
		uint32_t m_count;
		uint32_t m_elementSize;
		uint32_t *m_outBase;
	};
	const TableCheck checks[] =
	{
		{ kGxpOffLiteralsOffset, literalCount, 8u, &literalsBase },
		{ kGxpOffBufferRefsOffset, bufferRefCount, 8u, &bufferRefsBase },
		{ kGxpOffConstantTexturesOffset, constantTextureCount, 4u, &constantTexturesBase },
		{ kGxpOffTextureRefsOffset, textureRefCount, 4u, &textureRefsBase },
		{ kGxpOffSecondaryPdsDataOffset, dmaCount, 8u, &dmaBase }
	};
	for (uint32_t i = 0; i < SGXL_ARRAY_COUNT(checks); i++)
	{
		const TableCheck &check = checks[i];
		if (check.m_count == 0)
		{
			*check.m_outBase = 0;
			continue;
		}
		const int32_t relative = readS32(base, check.m_fieldOffset);
		if (relative == 0)
		{
			return fail("GXP table offset is null", check.m_fieldOffset);
		}
		const uint32_t tableOffset = (uint32_t)(check.m_fieldOffset + relative);
		const uint64_t tableEnd = (uint64_t)tableOffset
			+ (uint64_t)check.m_count * check.m_elementSize;
		if (tableOffset < kGxpHeaderSize || tableEnd > size)
		{
			return fail("GXP table out of bounds", check.m_fieldOffset);
		}
		*check.m_outBase = tableOffset;
	}

	// Entry/phase table.
	const uint32_t primaryPhaseCount =
		readU16(base, kGxpOffPrimaryPhaseCount);
	if (primaryPhaseCount > kGxpMaxPhases)
	{
		return fail("GXP phase count out of range", kGxpOffPrimaryPhaseCount);
	}
	uint32_t phaseCount = primaryPhaseCount;
	if (phaseCount == 0)
	{
		phaseCount = 1;
	}

	const int32_t entryOffset = readS32(base, kGxpOffEntryOffset);
	if (entryOffset == 0)
	{
		return fail("GXP entry table offset is null", kGxpOffEntryOffset);
	}
	const uint32_t entryBase = (uint32_t)(kGxpOffEntryOffset + entryOffset);
	const uint64_t entryEnd = (uint64_t)entryBase + (uint64_t)phaseCount * 4u;
	if (entryBase < kGxpHeaderSize || entryEnd > size)
	{
		return fail("GXP entry table out of bounds", kGxpOffEntryOffset);
	}

	// USSE code.
	const uint32_t primaryInstructionCount =
		readU32(base, kGxpOffPrimaryInstructionCount);
	const uint32_t secondaryInstructionCount =
		readU32(base, kGxpOffSecondaryInstructionCount);
	uint32_t primaryCodeBase = 0;
	uint32_t secondaryCodeBase = 0;
	if (primaryInstructionCount != 0)
	{
		const int32_t relative = readS32(base, kGxpOffPrimaryProgramOffset);
		if (relative == 0)
		{
			return fail("GXP primary program offset is null", kGxpOffPrimaryProgramOffset);
		}
		primaryCodeBase = (uint32_t)(kGxpOffPrimaryProgramOffset + relative);
		const uint64_t end = (uint64_t)primaryCodeBase
			+ (uint64_t)primaryInstructionCount * 8u;
		if (primaryCodeBase < kGxpHeaderSize || end > size)
		{
			return fail("GXP primary USSE code out of bounds", kGxpOffPrimaryProgramOffset);
		}
	}
	else
	{
		return fail("GXP has no primary USSE code", kGxpOffPrimaryInstructionCount);
	}
	if (secondaryInstructionCount != 0)
	{
		const int32_t relative = readS32(base, kGxpOffSecondaryProgramOffset);
		if (relative == 0)
		{
			return fail("GXP secondary program offset is null",
				kGxpOffSecondaryProgramOffset);
		}
		secondaryCodeBase = (uint32_t)(kGxpOffSecondaryProgramOffset + relative);
		const uint64_t end = (uint64_t)secondaryCodeBase
			+ (uint64_t)secondaryInstructionCount * 8u;
		if (secondaryCodeBase < kGxpHeaderSize || end > size)
		{
			return fail("GXP secondary USSE code out of bounds",
				kGxpOffSecondaryProgramOffset);
		}
	}

	// --- arena layout ---------------------------------------------------------
	uint64_t cursor = 0;
	ArenaBlock parametersBlock;
	ArenaBlock namesBlock;
	ArenaBlock fragmentInputsBlock;
	ArenaBlock literalsBlock;
	ArenaBlock bufferRefsBlock;
	ArenaBlock textureRefsBlock;
	ArenaBlock constantTexturesBlock;
	ArenaBlock dmaBlock;
	ArenaBlock phasesBlock;
	ArenaBlock primaryCodeBlock;
	ArenaBlock secondaryCodeBlock;

	if (!reserveBlock(&cursor, parameterCount * (uint32_t)sizeof(ProgramParameter), 8,
			&parametersBlock)
		|| !reserveBlock(&cursor, parameterNameBytes, 1, &namesBlock)
		|| !reserveBlock(&cursor,
			fragmentIo.m_inputCount * (uint32_t)sizeof(ProgramFragmentInput), 4,
			&fragmentInputsBlock)
		|| !reserveBlock(&cursor, literalCount * (uint32_t)sizeof(ProgramLiteral), 4,
			&literalsBlock)
		|| !reserveBlock(&cursor, bufferRefCount * (uint32_t)sizeof(ProgramBufferRef), 4,
			&bufferRefsBlock)
		|| !reserveBlock(&cursor, textureRefCount * (uint32_t)sizeof(ProgramTextureRef), 4,
			&textureRefsBlock)
		|| !reserveBlock(&cursor,
			constantTextureCount * (uint32_t)sizeof(ProgramConstantTexture), 4,
			&constantTexturesBlock)
		|| !reserveBlock(&cursor, dmaCount * (uint32_t)sizeof(ProgramSecondaryDmaEntry), 4,
			&dmaBlock)
		|| !reserveBlock(&cursor, phaseCount * (uint32_t)sizeof(uint32_t), 8, &phasesBlock)
		|| !reserveBlock(&cursor, primaryInstructionCount * 8u, 8, &primaryCodeBlock)
		|| !reserveBlock(&cursor, secondaryInstructionCount * 8u, 8,
			&secondaryCodeBlock))
	{
		return fail("GXP metadata arena is too large", 0);
	}

	uint8_t *arena = (uint8_t *)allocateMemory(m_allocator, (uint32_t)cursor, 8);
	if (arena == 0)
	{
		return fail("out of memory for GXP metadata", 0);
	}
	zeroMemory(arena, (uint32_t)cursor);

	// --- fill -----------------------------------------------------------------
	outReflection->m_structVersion = kCompiledProgramVersion;
	outReflection->m_stage = stage;
	outReflection->m_bytecodeAlignment = m_usseAlignment;
	outReflection->m_rawProgramFlags = programFlags;
	outReflection->m_bufferFlags = readU32(base, kGxpOffBufferFlags);
	outReflection->m_texUnitFlags[0] = readU32(base, kGxpOffTexUnitFlags);
	outReflection->m_texUnitFlags[1] =
		readU32(base, kGxpOffTexUnitFlags + 4);
	outReflection->m_flagsReserved = (m_resultFlags & kGxpFlagSymbolsStripped) != 0
		? 1u : 0u;
	outReflection->m_defaultUniformBufferSize =
		readU32(base, kGxpOffDefaultUniformBufferCount) << 2;

	uint32_t reflectedFlags = 0;
	if (fragment)
	{
		reflectedFlags |= kProgramFlagFragment;
	}
	if (programFlags & kGxpProgramDiscard)
	{
		reflectedFlags |= kProgramFlagDiscardUsed;
	}
	if (programFlags & kGxpProgramDepthReplace)
	{
		reflectedFlags |= kProgramFlagDepthReplace;
	}
	if (programFlags & kGxpProgramSpriteCoord)
	{
		reflectedFlags |= kProgramFlagSpriteCoord;
	}
	if (programFlags & kGxpProgramNativeColor)
	{
		reflectedFlags |= kProgramFlagNativeColor;
	}
	if (programFlags & kGxpProgramFragColor)
	{
		reflectedFlags |= kProgramFlagFragColor;
	}
	if (programFlags & kGxpProgramMsaa2x)
	{
		reflectedFlags |= kProgramFlagMsaa2x;
	}
	if (programFlags & kGxpProgramMsaa4x)
	{
		reflectedFlags |= kProgramFlagMsaa4x;
	}
	if (programFlags & kGxpProgramOutputUndefined)
	{
		reflectedFlags |= kProgramFlagOutputUndefined;
	}
	if (programFlags & kGxpProgramInstanced)
	{
		reflectedFlags |= kProgramFlagInstanced;
	}
	if (programFlags & kGxpProgramIndexed)
	{
		reflectedFlags |= kProgramFlagIndexed;
	}
	if (!fragment)
	{
		const uint32_t unpackMask0 = vertexIo.m_inputMask[0]
			& ~vertexIo.m_inputRegFormatMask[0];
		const uint32_t unpackMask1 = vertexIo.m_inputMask[1]
			& ~vertexIo.m_inputRegFormatMask[1];
		if (unpackMask0 != 0 || unpackMask1 != 0)
		{
			reflectedFlags |= kProgramFlagNeedsVertexUnpack;
		}
	}
	outReflection->m_programFlags = reflectedFlags;

	// Parameters and names.
	if (parameterCount != 0)
	{
		ProgramParameter *parameters =
			(ProgramParameter *)(arena + parametersBlock.m_offset);
		char *nameCursor = (char *)(arena + namesBlock.m_offset);
		for (uint32_t i = 0; i < parameterCount; i++)
		{
			const uint32_t parameterEntryOffset = parametersBase + i * 16u;
			const int32_t nameOffset = readS32(base, parameterEntryOffset);
			const uint32_t info = readU32(base, parameterEntryOffset + 4);
			ProgramParameter &parameter = parameters[i];
			parameter.m_category = info & 0x0fu;
			parameter.m_type = (info >> 4) & 0x0fu;
			parameter.m_componentCount = (info >> 8) & 0x0fu;
			parameter.m_containerIndex = (info >> 12) & 0x0fu;
			parameter.m_semantic = (info >> 16) & 0xffu;
			parameter.m_semanticIndex = (info >> 24) & 0x0fu;
			parameter.m_arraySize = readU32(base, parameterEntryOffset + 8);
			parameter.m_resourceIndex = readU32(base, parameterEntryOffset + 12);
			if (parameter.m_semantic > kProgramSemanticTexCoord)
			{
				parameter.m_semantic = kProgramSemanticUnknown;
			}
			if (info & 0x10000000u)
			{
				parameter.m_flags |= kProgramParameterFlagSamplerCube;
			}
			// __regformat attributes are exposed through the vertex input mask; the
			// per-parameter bit is not present in the GXP info word.
			if (nameOffset != 0)
			{
				const uint32_t nameStart = parameterEntryOffset + (uint32_t)nameOffset;
				uint32_t length = 0;
				while (nameStart + length < size && base[nameStart + length] != '\0')
				{
					length++;
				}
				const uint32_t copyLength = length + 1u;
				copyMemory(nameCursor, base + nameStart, copyLength);
				parameter.m_name = nameCursor;
				nameCursor += copyLength;
			}
		}
		outReflection->m_parameters = parameters;
		outReflection->m_parameterCount = parameterCount;
	}

	// Vertex I/O.
	outReflection->m_vertex = vertexIo;

	// Fragment I/O.
	if (fragment)
	{
		fragmentIo.m_inputs = fragmentIo.m_inputCount != 0
			? (const ProgramFragmentInput *)(arena + fragmentInputsBlock.m_offset) : 0;
		ProgramFragmentInput *inputs =
			(ProgramFragmentInput *)(arena + fragmentInputsBlock.m_offset);
		for (uint32_t i = 0; i < fragmentIo.m_inputCount; i++)
		{
			const uint32_t inputEntryOffset = fragmentInputsBase + i * 16u;
			inputs[i].m_inputWord = readU32(base, inputEntryOffset);
			inputs[i].m_textureIndex = readU32(base, inputEntryOffset + 4);
			inputs[i].m_iteratorBits = readU32(base, inputEntryOffset + 8);
			inputs[i].m_samplerBits = readU32(base, inputEntryOffset + 12);
		}
		{
			static uint32_t s_fragmentInputDumps = 0u;
			if (s_fragmentInputDumps < 3u)
			{
				s_fragmentInputDumps++;
				SGXL_LOG_INFO("sgxl: GXP fragment varyings: inputCount=%u tableBase=0x%X",
					fragmentIo.m_inputCount, fragmentInputsBase);
				for (uint32_t d = 0; d < 12u; d++)
				{
					const uint32_t at = fragmentInputsBase + d * 4u;
					if (at + 4u <= size)
					{
						SGXL_LOG_INFO("sgxl: GXP fragInputRaw[%u] = 0x%08X", d,
							readU32(base, at));
					}
				}
			}
		}
		fragmentIo.m_inputMask = decodeFragmentInputs(inputs, fragmentIo.m_inputCount);
		outReflection->m_fragment = fragmentIo;
	}

	// Literals / buffer refs / texture refs / constant textures / DMA.
	if (literalCount != 0)
	{
		ProgramLiteral *literals = (ProgramLiteral *)(arena + literalsBlock.m_offset);
		for (uint32_t i = 0; i < literalCount; i++)
		{
			const uint32_t offset = literalsBase + i * 8u;
			literals[i].m_dataWord = readU16(base, offset);
			literals[i].m_value = readU32(base, offset + 4);
		}
		outReflection->m_literals = literals;
		outReflection->m_literalCount = literalCount;
	}
	if (bufferRefCount != 0)
	{
		ProgramBufferRef *refs = (ProgramBufferRef *)(arena + bufferRefsBlock.m_offset);
		for (uint32_t i = 0; i < bufferRefCount; i++)
		{
			const uint32_t offset = bufferRefsBase + i * 8u;
			refs[i].m_bufferIndex = readU16(base, offset);
			refs[i].m_dataWord = readU16(base, offset + 2);
			refs[i].m_byteOffset = readU32(base, offset + 4);
		}
		outReflection->m_bufferRefs = refs;
		outReflection->m_bufferRefCount = bufferRefCount;
	}
	if (textureRefCount != 0)
	{
		ProgramTextureRef *refs = (ProgramTextureRef *)(arena + textureRefsBlock.m_offset);
		for (uint32_t i = 0; i < textureRefCount; i++)
		{
			const uint32_t offset = textureRefsBase + i * 4u;
			refs[i].m_textureWord = readU16(base, offset);
			refs[i].m_dataWord = readU16(base, offset + 2);
		}
		outReflection->m_textureRefs = refs;
		outReflection->m_textureRefCount = textureRefCount;
	}
	if (constantTextureCount != 0)
	{
		ProgramConstantTexture *textures =
			(ProgramConstantTexture *)(arena + constantTexturesBlock.m_offset);
		for (uint32_t i = 0; i < constantTextureCount; i++)
		{
			const uint32_t offset = constantTexturesBase + i * 4u;
			textures[i].m_textureWord = readU16(base, offset);
			textures[i].m_dataWord = readU16(base, offset + 2);
		}
		outReflection->m_constantTextures = textures;
		outReflection->m_constantTextureCount = constantTextureCount;
	}
	if (dmaCount != 0)
	{
		// psp2cgc GXPs can carry secondary-DMA entries whose "uniform buffer" index is
		// outside the SceGxm range (user buffers 0..13, 14 = default buffer). gxm's own
		// precomputed setters only fill entries with index < 14 and the default buffer, so
		// such entries are never usable uniform DMAs: drop them here, once per reflected
		// program. Buffer index 19 is the exception: it is the constant block (kept below).
		ProgramSecondaryDmaEntry *entries =
			(ProgramSecondaryDmaEntry *)(arena + dmaBlock.m_offset);
		uint32_t keptCount = 0;
		uint32_t ignoredCount = 0;
		uint32_t firstIgnoredIndex = 0;
		for (uint32_t i = 0; i < dmaCount; i++)
		{
			const uint32_t offset = dmaBase + i * 8u;
			const uint32_t bufferIndex = readU16(base, offset);
			// Buffer index 19 is gxm's constant block (context_flush.c
			// gxmContextWriteConstantBlock): the DMA entry that copies the program's GXP
			// literals / uniform-buffer addresses into USSE registers. Keep it so the
			// backend can stage the block and patch its device address.
			if (bufferIndex >= 15u && bufferIndex != 19u)
			{
				if (ignoredCount == 0u)
				{
					firstIgnoredIndex = bufferIndex;
				}
				ignoredCount++;
				continue;
			}
			entries[keptCount].m_bufferIndex = bufferIndex;
			entries[keptCount].m_offsetWords = readU16(base, offset + 2);
			entries[keptCount].m_destinationRegister = readU16(base, offset + 4);
			entries[keptCount].m_wordCount = readU16(base, offset + 6);
			keptCount++;
		}
		SGXL_UNUSED(firstIgnoredIndex); // only read by the debug log below
		if (ignoredCount != 0u)
		{
			static uint32_t s_ignoredDmaLogs = 0u;
			if (s_ignoredDmaLogs < 4u)
			{
				s_ignoredDmaLogs++;
				SGXL_LOG_INFO("sgxl: GXP secondary-DMA pseudo entries ignored=%u "
					"(first buffer index %u; SceGxm uniform buffers are 0..14)",
					ignoredCount, firstIgnoredIndex);
			}
		}
		outReflection->m_secondaryDmaEntries = entries;
		outReflection->m_secondaryDmaEntryCount = keptCount;
		dmaCount = keptCount;
	}

	// Resource info.
	ProgramResourceInfo &resources = outReflection->m_resources;
	resources.m_scratchBufferWords = readU32(base, kGxpOffScratchBufferCount);
	resources.m_threadBufferWords = readU32(base, kGxpOffThreadBufferCount);
	resources.m_literalBufferWords =
		readU32(base, kGxpOffLiteralBufferCount);
	resources.m_dataBufferWords = readU32(base, kGxpOffDataBufferCount);
	resources.m_textureBufferWords =
		readU32(base, kGxpOffTextureBufferCount);
	resources.m_defaultUniformBufferWords =
		readU32(base, kGxpOffDefaultUniformBufferCount);
	resources.m_constantTextureCount = constantTextureCount;
	resources.m_secondaryDmaEntryCount = dmaCount;
	resources.m_requiredPrimaryRegisters =
		readU16(base, kGxpOffPrimaryRegCount);
	resources.m_requiredSecondaryRegisters =
		readU16(base, kGxpOffSecondaryRegCount);
	resources.m_requiredTempRegisters = readU16(base, kGxpOffTempRegCount);
	resources.m_primaryPhaseCount = primaryPhaseCount;

	// Texture queries (GXP 1.5 only).
	const int32_t textureQueriesOffset =
		readS32(base, kGxpOffTextureQueriesOffset);
	if (minorVersion >= 5 && textureQueriesOffset != 0)
	{
		const uint32_t queriesBase = (uint32_t)(kGxpOffTextureQueriesOffset
			+ textureQueriesOffset);
		if (queriesBase >= kGxpHeaderSize && (uint64_t)queriesBase + 32u <= size)
		{
			for (uint32_t i = 0; i < 16; i++)
			{
				resources.m_textureQueries[i] =
					readU16(base, queriesBase + i * 2u);
			}
		}
	}

	// Entry/phase and USSE code.
	uint32_t *phaseEntries = (uint32_t *)(arena + phasesBlock.m_offset);
	for (uint32_t i = 0; i < phaseCount; i++)
	{
		phaseEntries[i] = readU32(base, entryBase + i * 4u);
	}
	uint64_t *primaryCode = (uint64_t *)(arena + primaryCodeBlock.m_offset);
	copyMemory(primaryCode, base + primaryCodeBase, primaryInstructionCount * 8u);
	uint64_t *secondaryCode = 0;
	if (secondaryInstructionCount != 0)
	{
		secondaryCode = (uint64_t *)(arena + secondaryCodeBlock.m_offset);
		copyMemory(secondaryCode, base + secondaryCodeBase,
			secondaryInstructionCount * 8u);
	}

	outCode->m_primaryInstructions = primaryCode;
	outCode->m_primaryInstructionCount = primaryInstructionCount;
	outCode->m_secondaryInstructions = secondaryCode;
	outCode->m_secondaryInstructionCount = secondaryInstructionCount;
	outCode->m_entryInstructionIndex = phaseEntries[0];
	outCode->m_phaseEntryIndices = phaseEntries;
	outCode->m_phaseCount = primaryPhaseCount;
	outCode->m_codeFlags = kProgramCodeNeedsEntryPatch;
	if (secondaryInstructionCount != 0)
	{
		outCode->m_codeFlags |= kProgramCodeHasSecondary;
	}
	if (primaryPhaseCount > 1)
	{
		outCode->m_codeFlags |= kProgramCodeHasPhases;
	}

	outReflection->m_owner = arena;
	return true;
}

} // namespace sgxl
