#include "shaders/emit/output_format.h"

namespace sgxl {
namespace emit {

namespace {

// SceGxmOutputRegisterFormat -> (parameter type, component count) (output_format.c:28-38).
struct OutputFormatInfo
{
	uint8_t m_type;
	uint8_t m_componentCount;
};

const OutputFormatInfo kOutputFormats[] =
{
	{ kProgramParameterTypeAggregate, 0u }, // declared
	{ 7u, 4u }, // UCHAR4
	{ 8u, 4u }, // CHAR4
	{ 5u, 2u }, // USHORT2
	{ 6u, 2u }, // SHORT2
	{ 1u, 4u }, // HALF4
	{ 1u, 2u }, // HALF2
	{ 0u, 2u }, // FLOAT2
	{ 0u, 1u } // FLOAT
};

// Bits per component by parameter type (output_format.c:41-43).
const uint8_t kParameterTypeBits[10] =
{
	32u, 16u, 10u, 32u, 32u, 16u, 16u, 8u, 8u, 32u
};

// The conversion pack instructions, by format (output_format.c:88).
uint32_t packWord(uint32_t value)
{
	return 0x40a00000u | value;
}

} // namespace

bool outputIsWide(uint32_t type, uint32_t componentCount)
{
	if (type >= 10u)
	{
		return false;
	}
	const uint32_t totalBits = componentCount * kParameterTypeBits[type];
	return totalBits == 64u;
}

bool resolveOutputFormat(uint32_t format, uint32_t declaredType, uint32_t declaredComponentCount,
	OutputFormatPlan *plan)
{
	if (plan == 0)
	{
		return false;
	}
	plan->m_type = declaredType;
	plan->m_componentCount = declaredComponentCount;
	plan->m_mode = 1u;

	if (format == kOutputFormatDeclared)
	{
		return true;
	}
	if (format > kOutputFormatFloat)
	{
		return false;
	}

	const OutputFormatInfo &requested = kOutputFormats[format];
	plan->m_type = requested.m_type;
	plan->m_componentCount = requested.m_componentCount;
	if (requested.m_componentCount <= declaredComponentCount && requested.m_type == declaredType)
	{
		return true;
	}
	if (declaredComponentCount == 4u && declaredType == kProgramParameterTypeF16)
	{
		plan->m_mode = 2u;
		return true;
	}
	return false;
}

uint32_t outputConversionInstructionCount(uint32_t format, uint32_t declaredType,
	uint32_t declaredComponentCount, bool secondary, uint32_t *resultType,
	uint32_t *resultComponentCount)
{
	// The conversion sequence is at most two instruction pairs; dry-run it through a local
	// sink so the size calculation never duplicates the writer's format table.
	uint32_t words[8];
	zeroMemory(words, sizeof(words));
	uint32_t type = declaredType;
	uint32_t componentCount = declaredComponentCount;
	const uint32_t count = writeOutputConversion(words, 0u, format, &type, &componentCount,
		secondary);
	if (resultType != 0)
	{
		*resultType = type;
	}
	if (resultComponentCount != 0)
	{
		*resultComponentCount = componentCount;
	}
	return count;
}

uint32_t writeOutputConversion(uint32_t *code, uint32_t reg, uint32_t format,
	uint32_t *type, uint32_t *componentCount, bool secondary)
{
	if (code == 0 || type == 0 || componentCount == 0)
	{
		return 0;
	}

	if (format != kOutputFormatDeclared && format <= kOutputFormatFloat)
	{
		const OutputFormatInfo &requested = kOutputFormats[format];
		const uint32_t oldType = *type;
		const uint32_t oldCount = *componentCount;
		*type = requested.m_type;
		*componentCount = requested.m_componentCount;
		if (!(requested.m_componentCount <= oldCount && requested.m_type == oldType))
		{
			uint32_t delta = 0;
			uint32_t head = 0;
			if (secondary)
			{
				delta = 1;
				head = reg << 21;
			}
			head |= reg << 7;
			switch (format)
			{
			case kOutputFormatUChar4:
				code[0] = head | 0xa01d8000u;
				code[1] = packWord(0xa3du + delta);
				return 1u;
			case kOutputFormatChar4:
				code[0] = head | 0xa01d8000u;
				code[2] = head | 0xa01f8002u;
				code[1] = packWord(0xa4du + delta);
				code[3] = packWord(0xa71u + delta);
				return 2u;
			case kOutputFormatUShort2:
				code[0] = head | 0xa01d8000u;
				code[1] = packWord(0xacdu + delta);
				return 1u;
			case kOutputFormatShort2:
				code[0] = head | 0xa01d8000u;
				code[1] = packWord(0xb0du + delta);
				return 1u;
			case kOutputFormatFloat2:
				code[0] = head | 0xa0198000u;
				code[1] = packWord(0xb8du + delta);
				return 1u;
			case kOutputFormatFloat:
				code[0] = head | 0xa0198000u;
				code[1] = packWord(0xb85u + delta);
				return 1u;
			default:
				return 0;
			}
		}
	}

	if (secondary)
	{
		return 0;
	}
	return writeOutputMove(code, reg, outputIsWide(*type, *componentCount));
}

uint32_t writeOutputMove(uint32_t *code, uint32_t reg, bool wide)
{
	if (code == 0)
	{
		return 0;
	}
	if (!wide)
	{
		code[0] = (reg << 7) | 0xa0000000u;
		code[1] = 0x50a10009u;
		return 1u;
	}
	code[0] = ((reg >> 1) << 6) | 0x83000000u;
	code[1] = 0x38800541u;
	return 1u;
}

} // namespace emit
} // namespace sgxl

