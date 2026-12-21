#include "shaders/emit/blend.h"

namespace sgxl {
namespace emit {

namespace {

// blend_code_u8.c:77-173 (gxmBlendCodeU8) program-word encoding. These are the constant
// prefix/head/control bits of the two-word PBE blend micro-programs; the value tables below
// carry Sony's data order verbatim.
const uint32_t kBlendMaskOnlyWord0Base = 0xA0000000u; // mask-only program, word 0
const uint32_t kBlendMaskOnlyWord1Base = 0x90B00601u; // mask-only program, word 1
const uint32_t kBlendOperandBase = 0x80000000u;      // first operand word base
const uint32_t kBlendHeadSwap = 0x40000000u;         // swapped-source head (reverse subtract)
const uint32_t kBlendHeadNoSwap = 0x10000000u;       // normal head
const uint32_t kBlendControlShared = 0x90800001u;    // shared-factor control word base
const uint32_t kBlendControlPrimary = 0x80800000u;   // separate-factor control word base
const uint32_t kBlendAlphaSubtractBit = 0x4000u;     // alpha-subtract control bit
const uint32_t kBlendColorMaskShift = 11u;           // colour-mask field shift

// blend_code_u8.c:12-48 factor/function bit tables. Data order is Sony's.
const uint32_t kSrcFactorBits[12] =
{
	0x0000000u, 0x1000000u, 0x0000080u, 0x1000080u, 0x00000c0u, 0x10000c0u,
	0x0000180u, 0x1000180u, 0x00001c0u, 0x10001c0u, 0x0000040u, 0x1000040u
};
const uint32_t kDstFactorBits[12] =
{
	0x0000u, 0x8000u, 0x0010u, 0x8010u, 0x0018u, 0x8018u,
	0x0030u, 0x8030u, 0x0038u, 0x8038u, 0x0008u, 0x8008u
};
const uint32_t kAlphaFuncBits[6] =
{
	0x000u, 0x000u, 0x200u, 0x200u, 0x400u, 0x600u
};
const uint32_t kColorDstBits[12] =
{
	0x0000u, 0x8000u, 0x0008u, 0x8008u, 0x0018u, 0x8018u,
	0x0010u, 0x8010u, 0x0020u, 0x8020u, 0x0028u, 0x8028u
};
const uint32_t kColorOpBits[6] =
{
	0x00000u, 0x00000u, 0x40000u, 0x40000u, 0x80000u, 0xc0000u
};
const uint32_t kAlphaOpBits[6] =
{
	0x00000u, 0x00000u, 0x10000u, 0x10000u, 0x20000u, 0x30000u
};
const uint32_t kAlphaDstBits[12] =
{
	0x000u, 0x004u, 0x200u, 0x204u, 0x200u, 0x204u,
	0x400u, 0x404u, 0x400u, 0x404u, 0x004u, 0x004u
};
const uint32_t kColorSrcBits[12] =
{
	0x0000000u, 0x1000000u, 0x0000040u, 0x1000040u, 0x00000c0u, 0x10000c0u,
	0x0000080u, 0x1000080u, 0x0000100u, 0x1000100u, 0x0000140u, 0x1000140u
};
const uint32_t kAlphaSrcBits[12] =
{
	0x000000u, 0x000800u, 0x100000u, 0x100800u, 0x100000u, 0x100800u,
	0x200000u, 0x200800u, 0x200000u, 0x200800u, 0x000800u, 0x000800u
};
const uint32_t kColorFuncBits[6] =
{
	0x000000u, 0x000000u, 0x100000u, 0x100000u, 0x200000u, 0x300000u
};

// blend_code_u8.c:50-63: the factor seen from the other side, for reverse subtraction.
const uint32_t kSwappedFactor[12] =
{
	kBlendFactorZero, kBlendFactorOne,
	kBlendFactorDstColor, kBlendFactorOneMinusDstColor,
	kBlendFactorDstAlpha, kBlendFactorOneMinusDstAlpha,
	kBlendFactorSrcColor, kBlendFactorOneMinusSrcColor,
	kBlendFactorSrcAlpha, kBlendFactorOneMinusSrcAlpha,
	kBlendFactorDstAlphaSaturate, kBlendFactorSrcAlphaSaturate
};

uint32_t swappedSource(uint32_t operand)
{
	// blend_code_u8.c:71-75.
	return ((operand >> 7) & 0x7fu) | ((operand >> 30) << 28)
		| ((operand & 0x20000u) != 0 ? 0x10000u : 0u);
}

bool isMasked(const BlendState &blend)
{
	return blend.m_colorMask != kColorMaskRGBA;
}

} // namespace

bool blendIsActive(const BlendState &blend)
{
	// blending_private.h: the combined colour/alpha function byte is non-zero.
	return (blend.m_colorFunc & 0xfu) != 0u || (blend.m_alphaFunc & 0xfu) != 0u;
}

uint32_t blendPackedWord(const BlendState &blend)
{
	// SceGxmBlendInfo byte order: colorMask, colorFunc|alphaFunc<<4,
	// colorSrc|colorDst<<4, alphaSrc|alphaDst<<4.
	return (blend.m_colorMask & 0xffu)
		| (((blend.m_colorFunc & 0xfu) | ((blend.m_alphaFunc & 0xfu) << 4)) << 8)
		| (((blend.m_colorSrc & 0xfu) | ((blend.m_colorDst & 0xfu) << 4)) << 16)
		| (((blend.m_alphaSrc & 0xfu) | ((blend.m_alphaDst & 0xfu) << 4)) << 24);
}

bool blendIsPassThrough(const BlendState &blend)
{
	// shader_patcher.c:1280-1293.
	const bool colorNothing = blend.m_colorFunc == kBlendFuncNone
		|| ((blend.m_colorFunc == kBlendFuncAdd || blend.m_colorFunc == kBlendFuncSubtract)
			&& blend.m_colorSrc == kBlendFactorOne && blend.m_colorDst == kBlendFactorZero);
	const bool alphaNothing = blend.m_alphaFunc == kBlendFuncNone
		|| ((blend.m_alphaFunc == kBlendFuncAdd || blend.m_alphaFunc == kBlendFuncSubtract)
			&& blend.m_alphaSrc == kBlendFactorOne && blend.m_alphaDst == kBlendFactorZero);
	return colorNothing && alphaNothing && blend.m_colorMask == kColorMaskRGBA;
}

bool blendNeedsDestination(const BlendState &blend)
{
	// shader_patcher.c:1296-1310.
	if (blend.m_colorFunc != kBlendFuncNone
		&& !(blend.m_colorSrc <= kBlendFactorOneMinusSrcAlpha
			&& blend.m_colorDst == kBlendFactorZero))
	{
		return true;
	}
	if (blend.m_alphaFunc != kBlendFuncNone
		&& !(blend.m_alphaSrc <= kBlendFactorOneMinusSrcAlpha
			&& blend.m_alphaDst == kBlendFactorZero))
	{
		return true;
	}
	return isMasked(blend);
}

bool blendKeepsDestination(const BlendState &blend)
{
	// shader_patcher.c:1310-1332: colour mask off, or add/reverse-subtract with
	// factors zero/one.
	bool keepsColor = (blend.m_colorMask & (kColorMaskR | kColorMaskG | kColorMaskB)) == 0;
	if (!keepsColor)
	{
		keepsColor = (blend.m_colorFunc == kBlendFuncAdd
				|| blend.m_colorFunc == kBlendFuncReverseSubtract)
			&& blend.m_colorSrc == kBlendFactorZero && blend.m_colorDst == kBlendFactorOne;
	}
	bool keepsAlpha = (blend.m_colorMask & kColorMaskA) == 0;
	if (!keepsAlpha)
	{
		keepsAlpha = (blend.m_alphaFunc == kBlendFuncAdd
				|| blend.m_alphaFunc == kBlendFuncReverseSubtract)
			&& blend.m_alphaSrc == kBlendFactorZero && blend.m_alphaDst == kBlendFactorOne;
	}
	return keepsColor && keepsAlpha;
}

uint32_t blendInstructionCount(const BlendState &blend, uint32_t outputType)
{
	// blending.c:14-30 (gxmBlendGetInstructionCount).
	const bool active = blendIsActive(blend);
	if (!active && !isMasked(blend))
	{
		return 1u;
	}
	if (outputType == kProgramParameterTypeF16)
	{
		// Half4 (F16) blend programs are unsupported.
		return kBlendUnsupported;
	}
	if (outputType != kProgramParameterTypeU8 && outputType != kProgramParameterTypeS8)
	{
		return kBlendUnsupported;
	}
	if (isMasked(blend))
	{
		return active ? 2u : 1u;
	}
	return active ? 1u : 0u;
}

uint32_t blendWriteCode(uint32_t *code, uint32_t reg, const BlendState &blend,
	uint32_t outputType, uint32_t outputComponentCount)
{
	if (code == 0)
	{
		return 0;
	}
	if (outputType == kProgramParameterTypeF16)
	{
		return kBlendUnsupported;
	}
	if (outputType != kProgramParameterTypeU8 && outputType != kProgramParameterTypeS8)
	{
		return kBlendUnsupported;
	}
	if (outputComponentCount != 4u && (blendIsActive(blend) || isMasked(blend)))
	{
		// Blend/mask needs the well-defined 4-component output (Overview p.56).
		return kBlendUnsupported;
	}

	// blend_code_u8.c:77-173 (gxmBlendCodeU8).
	const bool active = blendIsActive(blend);
	if (!active)
	{
		if (!isMasked(blend))
		{
			return 0;
		}
		code[0] = reg | kBlendMaskOnlyWord0Base | (reg << 7);
		code[1] = (blend.m_colorMask << kBlendColorMaskShift) | kBlendMaskOnlyWord1Base;
		return 1u;
	}

	const uint32_t operand = (reg << 7) | kBlendOperandBase;
	const uint32_t colorFunc = blend.m_colorFunc & 0xfu;
	const uint32_t alphaFunc = blend.m_alphaFunc & 0xfu;
	const bool sharedFactors = blend.m_colorSrc == blend.m_alphaSrc
		&& blend.m_colorDst == blend.m_alphaDst
		&& blend.m_alphaSrc != kBlendFactorDstAlphaSaturate
		&& blend.m_alphaDst != kBlendFactorDstAlphaSaturate
		&& (blend.m_colorFunc & 0xfu) != kBlendFuncSubtract
		&& (blend.m_alphaFunc & 0xfu) != kBlendFuncReverseSubtract;
	if (sharedFactors && alphaFunc != kBlendFuncReverseSubtract)
	{
		uint32_t src = blend.m_alphaSrc;
		uint32_t dst = blend.m_alphaDst;
		if (alphaFunc == kBlendFuncNone && colorFunc == kBlendFuncNone)
		{
			dst = kBlendFactorZero;
			src = kBlendFactorOne;
		}
		uint32_t word0;
		uint32_t head;
		if (colorFunc == kBlendFuncReverseSubtract)
		{
			const uint32_t swapped = kSwappedFactor[dst];
			dst = kSwappedFactor[src];
			src = swapped;
			word0 = swappedSource(operand);
			head = kBlendHeadSwap;
		}
		else
		{
			word0 = kBlendHeadNoSwap;
			head = operand;
		}
		code[0] = word0 | head;
		code[1] = kColorFuncBits[colorFunc] | kAlphaFuncBits[alphaFunc] | kBlendControlShared
			| (blend.m_colorMask << kBlendColorMaskShift) | kSrcFactorBits[src] | kDstFactorBits[dst];
		return 1u;
	}

	uint32_t colorSrc = blend.m_colorSrc;
	uint32_t colorDst = blend.m_colorDst;
	uint32_t alphaSrc = blend.m_alphaSrc;
	uint32_t alphaDst = blend.m_alphaDst;
	if (colorFunc == kBlendFuncNone)
	{
		colorDst = kBlendFactorZero;
		colorSrc = kBlendFactorOne;
	}
	if (alphaFunc == kBlendFuncNone)
	{
		alphaDst = kBlendFactorZero;
		alphaSrc = kBlendFactorOne;
	}
	uint32_t word0;
	uint32_t head;
	if (colorFunc == kBlendFuncReverseSubtract)
	{
		uint32_t swapped = kSwappedFactor[colorDst];
		colorDst = kSwappedFactor[colorSrc];
		colorSrc = swapped;
		swapped = kSwappedFactor[alphaDst];
		alphaDst = kSwappedFactor[alphaSrc];
		alphaSrc = swapped;
		word0 = swappedSource(operand)
			| ((alphaFunc == kBlendFuncSubtract) ? kBlendAlphaSubtractBit : 0u);
		head = kBlendHeadSwap;
	}
	else
	{
		word0 = kBlendHeadNoSwap
			| ((alphaFunc == kBlendFuncReverseSubtract) ? kBlendAlphaSubtractBit : 0u);
		head = operand;
	}
	code[1] = (isMasked(blend) ? 0u : 1u) | kBlendControlPrimary | kColorSrcBits[colorSrc]
		| kColorDstBits[colorDst] | kAlphaSrcBits[alphaSrc] | kAlphaDstBits[alphaDst];
	code[0] = kAlphaOpBits[alphaFunc] | kColorOpBits[colorFunc] | head | word0;
	uint32_t count = 1u;
	if (!isMasked(blend))
	{
		return count;
	}
	code[2] = 0;
	code[3] = (blend.m_colorMask << kBlendColorMaskShift) | kBlendMaskOnlyWord1Base;
	return count + 1u;
}

} // namespace emit
} // namespace sgxl
