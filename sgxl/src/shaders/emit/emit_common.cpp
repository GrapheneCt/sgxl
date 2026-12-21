#include "shaders/emit/emit_common.h"

namespace sgxl {
namespace emit {

uint32_t attributeFormatSize(uint32_t format)
{
	// SceGxmAttributeFormat -> bytes per component (features.c gxmAttributeFormatGetSize).
	switch (format)
	{
	case kAttributeFormatU8:
	case kAttributeFormatS8:
	case kAttributeFormatU8N:
	case kAttributeFormatS8N:
		return 1u;
	case kAttributeFormatU16:
	case kAttributeFormatS16:
	case kAttributeFormatU16N:
	case kAttributeFormatS16N:
	case kAttributeFormatF16:
		return 2u;
	case kAttributeFormatF32:
		return 4u;
	case kAttributeFormatFixed: // one raw 16.16 word per component
		return 4u;
	case kAttributeFormatUntyped:
		return 4u;
	default:
		return 0u;
	}
}

GpuAddress usseCodeAddress(uint32_t positionBytes, uint32_t firstBank)
{
	// memory.c:98-121: a USSE offset keeps the low 23 bits of the position in the heap and
	// the 8 MiB bank (plus the heap's first bank) from bit 24 on.
	const uint32_t banked = (positionBytes & 0x7fffffu)
		| ((((positionBytes >> 23) & 0xffu) + (firstBank & 0xffu)) << 24);
	// gxmCodeRefSetAddress (usse.c:11-14), with the address field starting at zero.
	return (banked >> 24) | (((banked >> 3) & 0x1fffffu) << 4);
}

uint32_t usseInstructionIndex(uint32_t positionBytes)
{
	return (positionBytes >> 3) & 0x1fffffu;
}

uint32_t writeUsseHeader(uint32_t *words)
{
	// usse.c:29-41.
	words[0] = 0x00000000u;
	words[1] = 0xf8000940u;
	words[2] = 0xa00c0000u;
	words[3] = 0x48830282u;
	words[4] = 0xa0000000u;
	words[5] = 0xe9833084u;
	words[6] = 0x00000000u;
	words[7] = 0xf9200000u;
	return kUsseHeaderWords;
}

uint32_t writeUsseOldHeader(uint32_t *words)
{
	// usse.c:17-26.
	words[0] = 0xa00c0000u;
	words[1] = 0x48830282u;
	words[2] = 0xa0000000u;
	words[3] = 0xe9833084u;
	words[4] = 0x00000000u;
	words[5] = 0xf9200000u;
	return kUsseOldHeaderWords;
}

uint32_t usseHeaderWordCount(uint32_t usseAlignment)
{
	return usseAlignment == 8u ? kUsseOldHeaderWords : kUsseHeaderWords;
}

uint32_t fragmentTaskControl(uint32_t rawProgramFlags)
{
	// usse_builder.c:276-282. Bits: 0x2 UNK2, 0x400 UNK400, 0x800 UNK800, 0x1000 UNK1000.
	uint32_t kind = (rawProgramFlags & 0x2u) != 0 ? 3u : 2u;
	if ((rawProgramFlags & 0x800u) != 0)
	{
		kind = (rawProgramFlags & 0x2u) != 0 ? 0xbu : 0xau;
	}
	return ((rawProgramFlags & 0x1000u) != 0 ? 4u : 0u) | kind
		| ((rawProgramFlags & 0x400u) != 0 ? 0x10u : 0u);
}

} // namespace emit
} // namespace sgxl
