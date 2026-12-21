#include "shaders/emit/vertex_unpack.h"

#include "shaders/emit/emit_common.h"

namespace sgxl {
namespace emit {

namespace {

// vertex_unpack.c:13-36: the unpack instruction's source type by attribute format.
uint32_t unpackType(uint32_t format)
{
	switch (format)
	{
	case kAttributeFormatU8:
	case kAttributeFormatU8N:
		return 0u;
	case kAttributeFormatS8:
	case kAttributeFormatS8N:
		return 1u;
	case kAttributeFormatU16:
	case kAttributeFormatU16N:
		return 3u;
	case kAttributeFormatS16:
	case kAttributeFormatS16N:
		return 4u;
	case kAttributeFormatF16:
		return 5u;
	case kAttributeFormatF32:
		return 6u;
	default:
		return 0u;
	}
}

bool registerUsed(const ProgramVertexIo &io, uint32_t regIndex)
{
	if (regIndex >= 64u)
	{
		return false;
	}
	return (io.m_inputMask[regIndex >> 5] & (1u << (regIndex & 0x1fu))) != 0;
}

uint32_t registerMask(const ProgramVertexIo &io, uint32_t reg)
{
	return (registerUsed(io, reg) ? 1u : 0u)
		| (registerUsed(io, reg + 1u) ? 2u : 0u)
		| (registerUsed(io, reg + 2u) ? 4u : 0u)
		| (registerUsed(io, reg + 3u) ? 8u : 0u);
}

const uint32_t kUnpackDefaults = 0x38820542u;
const uint32_t kUnpackEnd = 0x00040000u;

} // namespace

uint32_t vertexUnpackInstructionCount(const ProgramVertexIo &io,
	const VertexAttributeDesc *attributes, uint32_t attributeCount, bool oldHeader)
{
	// vertex_unpack.c:62-109.
	bool hasFixed = false;
	uint32_t count;
	if (attributeCount == 0 || attributes == 0)
	{
		count = 1u;
	}
	else
	{
		count = 0;
		for (uint32_t i = 0; i < attributeCount; i++)
		{
			const uint32_t format = attributes[i].m_format;
			if (format == kAttributeFormatUntyped)
			{
				continue;
			}
			const uint32_t components = attributes[i].m_componentCount;
			const uint32_t reg = attributes[i].m_registerIndex;
			if (components == 0u || components > 4u)
			{
				continue;
			}
			const uint32_t mask = registerMask(io, reg);
			if (format < 9u && ((1u << format) & 0xefu) != 0u)
			{
				for (uint32_t k = reg; k < reg + components; k++)
				{
					if (registerUsed(io, k))
					{
						count++;
					}
				}
			}
			else if (format == kAttributeFormatFixed)
			{
				// PVR fixed->float unpack: 3 instructions + 1 temp per component.
				count += 3u * components;
				hasFixed = true;
			}
			else if (format < 9u && ((1u << format) & 0x110u) != 0u)
			{
				if (components > 2u && (mask >> 2) != 0u)
				{
					count++;
				}
				if ((mask & 3u) != 0u)
				{
					count++;
				}
			}
			// Defaults for the components the stream lacks.
			const uint32_t defaults = mask & (0xfu << components);
			if ((defaults >> 2) != 0u)
			{
				count++;
			}
			if ((defaults & 3u) != 0u)
			{
				count++;
			}
		}
		if (count == 0)
		{
			count = 1u;
		}
	}
	if (hasFixed)
	{
		// Trailing NOP carrying the END flag (see vertexUnpackWrite).
		count++;
	}
	// phase instruction + header pair count + the reference's spare instructions
	// (vertex_unpack.c:106-108: count + 9 for the modern header, count + 4 for the old).
	return count + (oldHeader ? 4u : 9u);
}

uint32_t vertexUnpackWrite(uint32_t *words, uint32_t wordCapacity, const ProgramVertexIo &io,
	const VertexAttributeDesc *attributes, uint32_t attributeCount, bool oldHeader,
	uint32_t rawProgramFlags)
{
	if (words == 0 || wordCapacity < 2u)
	{
		return 0;
	}
	// The sequence starts with a phase instruction (words 0/1) whose word 0 is the entry
	// jump patched by the caller; then the program header.
	words[0] = 0;
	words[1] = (((rawProgramFlags >> 1) & 1u) << 13) | 0xfa440000u;
	uint32_t *header = words + 2;
	const uint32_t headerWords = oldHeader ? writeUsseOldHeader(header) : writeUsseHeader(header);
	uint32_t *out = header + headerWords;
	uint32_t *const start = out;
	uint32_t *const endWords = words + wordCapacity;
	// The VEC34 fixed-16.16 sequence needs the UNPCKF32/VMAD pipeline drained before the END
	// flag, so PVR appends a NOP carrying EURASIA_USE1_END (usegles.c bNeedNOPForEndFlag).
	bool hasFixed = false;

	if (attributes != 0)
	{
		for (uint32_t i = 0; i < attributeCount; i++)
		{
			const uint32_t format = attributes[i].m_format;
			if (format == kAttributeFormatUntyped)
			{
				continue;
			}
			const uint32_t components = attributes[i].m_componentCount;
			const uint32_t reg = attributes[i].m_registerIndex;
			if (components == 0u || components > 4u)
			{
				continue;
			}
			const uint32_t size = attributeFormatSize(format);
			const uint32_t type = unpackType(format);
			const uint32_t mask = registerMask(io, reg);
			const uint32_t low = mask & 3u;

			switch (format)
			{
			case kAttributeFormatU8:
			case kAttributeFormatS8:
			case kAttributeFormatU16:
			case kAttributeFormatS16:
				if (out + 2u * (components + 2u) > endWords)
				{
					return 0;
				}
				// Component by component, from the last (vertex_unpack.c:191-216).
				{
					const uint32_t instruction = (type << 9) | 0x40a00186u;
					uint32_t position = (components - 1u) * size;
					if (((format & ~4u) - 2u) < 2u)
					{
						for (uint32_t k = components; k-- > 0u; position -= size)
						{
							const uint32_t odd = k & 1u;
							if (registerUsed(io, reg + k))
							{
								*out++ = odd | 0xa0000000u | (odd << 16) | (odd << 14)
									| (odd << 19) | ((reg + k) << 21)
									| ((reg + (position >> 2)) << 7);
								*out++ = instruction;
							}
						}
					}
					else
					{
						for (uint32_t k = components; k-- > 0u; position -= size)
						{
							if (registerUsed(io, reg + k))
							{
								*out++ = k | 0xa0000000u | (k << 19) | (k << 14) | (k << 16)
									| ((reg + k) << 21) | ((reg + (position >> 2)) << 7);
								*out++ = instruction;
							}
						}
					}
				}
				break;
			case kAttributeFormatFixed:
			{
				// PVR GLES1 driver's fixed 16.16 -> float sequence, exactly as emitted for this
				// GPU: PS Vita's SGX543 defines SGX_FEATURE_USE_VEC34, so BuildUNPCKF32 takes
				// the vector PCKUNPCK branch and BuildMAD lowers to BuildVMAD (ref
				// usegles.c:1583-1645 + usecodegen.h VEC34 bodies). Per component
				// i = reg+k (PA dword index), a = i>>1, p = i&1:
				//   A: unpckf32 tmp0, PA[i], S16, compSel 1   (high 16 bits, signed)
				//   B: unpckf32 PA[i], PA[i], U16, compSel 0  (low 16 bits, unsigned)
				//   C: vmad PA pair a channel p = PA[i]*(1/65536) + temp0
				if (out + 6u * components > endWords)
				{
					return 0;
				}
				hasFixed = true;
				for (uint32_t k = components; k-- > 0u;)
				{
					const uint32_t componentRegister = reg + k;
					const uint32_t pairRegister = componentRegister >> 1;
					const uint32_t pairChannel = componentRegister & 1u;
					// A: S16 high half -> temp0
					*out++ = 0xA0094001u | (componentRegister << 7);
					*out++ = 0x40A00984u;
					// B: U16 low half -> PA[componentRegister]
					*out++ = 0xA0000000u | (componentRegister << 21) |
						(componentRegister << 7);
					*out++ = 0x40A00786u;
					// C: VMAD (vector): PA pair a channel X/Y = PA[i] * 1/65536 + temp0
					*out++ = 0x40000680u | (pairRegister << 22) | (pairRegister << 12) |
						(pairChannel << 18);
					*out++ = 0x00820006u | (pairChannel != 0u ? 0x100u : 0x80u);
				}
				break;
			}
			case kAttributeFormatU8N:
			case kAttributeFormatS8N:
			case kAttributeFormatU16N:
			case kAttributeFormatS16N:
			case kAttributeFormatF16:
			{
				if (out + 4u > endWords)
				{
					return 0;
				}
				const uint32_t pack = format == kAttributeFormatU8N ? 0x40000u : 0u;
				const uint32_t high = mask >> 2;
				if (components > 2u && high != 0u)
				{
					*out++ = (reg << 7) | 0xa0030002u | ((reg + 2u) << 21) | pack;
					*out++ = (type << 9) | 0x40a00182u | (high << 2);
				}
				if (low != 0u)
				{
					*out++ = (reg << 7) | (reg << 21) | 0xa0010000u | pack;
					*out++ = (type << 9) | 0x40a00182u | (low << 2);
				}
				break;
			}
			case kAttributeFormatF32:
			case kAttributeFormatUntyped:
			default:
				break;
			}

			// Defaults for the components the stream does not supply.
			const uint32_t defaults = mask & (0xfu << components);
			const uint32_t lowDefaults = defaults & 3u;
			const uint32_t highDefaults = defaults >> 2;
			if (lowDefaults != 0u)
			{
				if (out + 2u > endWords)
				{
					return 0;
				}
				*out++ = ((reg >> 1) << 18) | 0x40000000u | (lowDefaults << 24);
				*out++ = kUnpackDefaults;
			}
			if (highDefaults != 0u)
			{
				if (out + 2u > endWords)
				{
					return 0;
				}
				*out++ = (((reg + 2u) >> 1) << 18) | 0x40000040u | (highDefaults << 24);
				*out++ = kUnpackDefaults;
			}
		}
	}

	// The last instruction ends the program; with no emitted instruction a nop does
	// (vertex_unpack.c:232-242). When a fixed-16.16 attribute was unpacked the END flag must
	// ride on a following NOP (PVR: bNeedNOPForEndFlag, END OR-ed into the NOP's word1).
	if (hasFixed)
	{
		if (out + 2u > endWords)
		{
			return 0;
		}
		*out++ = 0x00000000u;
		*out++ = 0xF8040140u; // NOP + EURASIA_USE1_END
	}
	else if (out != start)
	{
		out[-1] |= kUnpackEnd;
	}
	else
	{
		if (out + 2u > endWords)
		{
			return 0;
		}
		start[0] = 0;
		start[1] = 0xf8000140u;
		out = start + 2;
		out[-1] = 0xf8040140u;
	}
	const uint32_t writtenWords = (uint32_t)(out - words);
	return writtenWords / 2u;
}

} // namespace emit
} // namespace sgxl
