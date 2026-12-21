#include "shaders/emit/usse_program.h"

#include "shaders/emit/blend.h"
#include "shaders/emit/emit_common.h"
#include "shaders/emit/output_format.h"
#include "shaders/emit/vertex_unpack.h"

namespace sgxl {
namespace emit {

namespace {

// program.c:522-526: a leading phase instruction is replaced by the library's header.
bool isPhaseInstruction(const uint32_t *code)
{
	return (code[1] & 0xff700000u) == 0xfa400000u;
}

// program.c:512-520: the vertex code image size, including the reference's spare room.
uint32_t vertexCodeImageInstructions(const CompiledProgram &program,
	const VertexEmitPlan &plan)
{
	return plan.m_unpackInstructions + program.m_code.m_primaryInstructionCount + 2u;
}

} // namespace

bool buildVertexCode(CodeBuffer &buffer, const CompiledProgram &program,
	const VertexLayoutDesc &layout, const VertexEmitPlan &plan, uint32_t usseAlignment,
	uint32_t usseFirstBank, uint32_t programTag, VertexCodeResult *outResult)
{
	if (outResult == 0 || !buffer.isValid())
	{
		return false;
	}
	const uint32_t primaryCount = program.m_code.m_primaryInstructionCount;
	if (primaryCount == 0u || program.m_code.m_primaryInstructions == 0)
	{
		return false;
	}

	// 1) Unpack code (layout dependent), with its own phase instruction and header.
	const uint32_t unpackInstructions = plan.m_unpackInstructions;
	const uint32_t unpackBytes = unpackInstructions * kUsseInstructionSize;
	const uint32_t unpackOffset = buffer.reserve(unpackBytes, usseAlignment);
	if (unpackOffset == kInvalidBufferOffset)
	{
		return false;
	}
	{
		uint32_t *unpack = buffer.wordsAt(unpackOffset);
		const bool oldHeader = usseAlignment == 8u;
		const uint32_t written = vertexUnpackWrite(unpack, unpackInstructions * 2u,
			program.m_reflection.m_vertex, layout.m_attributes, layout.m_attributeCount,
			oldHeader, program.m_reflection.m_rawProgramFlags);
		if (written == 0u)
		{
			return false;
		}
	}

	// 2) Primary code, copied verbatim, then the trailer naming the program.
	const uint32_t primaryOffset = buffer.reserve((primaryCount + 2u) * kUsseInstructionSize,
		usseAlignment);
	if (primaryOffset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *primary = buffer.wordsAt(primaryOffset);
	if (primary == 0
		|| !buffer.writeInstructions(primaryOffset, program.m_code.m_primaryInstructions,
			primaryCount))
	{
		return false;
	}
	uint32_t *trailer = primary + primaryCount * 2u;
	trailer[0] = kProgramTrailer;
	trailer[1] = programTag;
	trailer[2] = programTag;
	trailer[3] = kProgramTrailerVertex;

	// 3) Patch the unpack branch to the primary entry (program.c:671-682).
	const uint32_t entryIndex = program.m_code.m_entryInstructionIndex;
	const uint32_t entryPosition = primaryOffset + entryIndex * kUsseInstructionSize;
	uint32_t *unpack = buffer.wordsAt(unpackOffset);
	unpack[0] = usseInstructionIndex(entryPosition);

	outResult->m_codeAddress = usseCodeAddress(unpackOffset, usseFirstBank);
	outResult->m_taskControl = (program.m_reflection.m_rawProgramFlags >> 1) & 1u;
	outResult->m_instructionCount = vertexCodeImageInstructions(program, plan);
	outResult->m_unpackOffset = unpackOffset;
	outResult->m_unpackInstructions = unpackInstructions;
	outResult->m_primaryOffset = primaryOffset;
	outResult->m_entryAddress = usseCodeAddress(entryPosition, usseFirstBank);
	return true;
}

uint32_t secondaryCodeInstructionCount(const CompiledProgram &program, uint32_t usseAlignment)
{
	const bool oldHeader = usseAlignment == 8u;
	const uint32_t count = program.m_code.m_secondaryInstructionCount;
	if (count == 0u)
	{
		// usse.c:43-48 (gxmUsseGetEmptyProgramSize).
		return oldHeader ? 0x28u / kUsseInstructionSize : 0x50u / kUsseInstructionSize;
	}
	uint32_t effective = count;
	if (program.m_code.m_secondaryInstructions != 0)
	{
		const uint32_t *code = (const uint32_t *)program.m_code.m_secondaryInstructions;
		if (isPhaseInstruction(code))
		{
			effective--;
		}
	}
	// program.c:528-539: (effective + headerCount) instructions, headerCount 4 old / 9 new.
	return effective + (oldHeader ? 4u : 9u);
}

bool buildSecondaryCode(CodeBuffer &buffer, const CompiledProgram &program,
	uint32_t usseAlignment, uint32_t usseFirstBank, SecondaryCodeResult *outResult)
{
	if (outResult == 0 || !buffer.isValid())
	{
		return false;
	}
	const bool oldHeader = usseAlignment == 8u;
	const uint32_t instructionCount = secondaryCodeInstructionCount(program, usseAlignment);
	const uint32_t offset = buffer.reserve(instructionCount * kUsseInstructionSize,
		usseAlignment);
	if (offset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *code = buffer.wordsAt(offset);
	if (code == 0)
	{
		return false;
	}

	uint32_t *out;
	if (program.m_code.m_secondaryInstructionCount == 0u
		|| program.m_code.m_secondaryInstructions == 0)
	{
		// usse.c:51-76 (gxmUsseBuildEmptyProgram).
		code[1] = 0xfa440700u;
		code[0] = 0;
		out = oldHeader ? (code + 2 + writeUsseOldHeader(code + 2))
			: (code + 2 + writeUsseHeader(code + 2));
		out[0] = 0;
		out[1] = 0xf8040140u;
		outResult->m_instructionCount = instructionCount;
	}
	else
	{
		// program.c:541-581 (gxmProgramBuildSecondaryCode).
		const uint32_t *source = (const uint32_t *)program.m_code.m_secondaryInstructions;
		uint32_t count = program.m_code.m_secondaryInstructionCount;
		code[1] = 0xfa440700u;
		code[0] = 0;
		const uint32_t headerWords = oldHeader ? writeUsseOldHeader(code + 2)
			: writeUsseHeader(code + 2);
		out = code + 2 + headerWords;
		if (isPhaseInstruction(source))
		{
			count--;
			source += 2;
		}
		copyMemory(out, source, count * kUsseInstructionSize);
		outResult->m_instructionCount = instructionCount;
	}

	outResult->m_codeAddress = usseCodeAddress(offset, usseFirstBank);
	outResult->m_taskControl = 2u;
	outResult->m_offset = offset;
	return true;
}

bool buildFragmentCode(CodeBuffer &buffer, const CompiledProgram &program,
	const FragmentEmitPlan &plan, uint32_t usseAlignment, uint32_t usseFirstBank,
	uint32_t programTag, FragmentCodeResult *outResult)
{
	if (outResult == 0 || !buffer.isValid())
	{
		return false;
	}
	const uint32_t primaryCount = program.m_code.m_primaryInstructionCount;
	const uint32_t phaseCount = program.m_code.m_phaseCount;
	if (primaryCount == 0u || program.m_code.m_primaryInstructions == 0)
	{
		return false;
	}
	if (phaseCount != 0u && program.m_code.m_phaseEntryIndices == 0)
	{
		return false;
	}

	const uint32_t instructionCount = plan.m_codeInstructions;
	const uint32_t offset = buffer.reserve(instructionCount * kUsseInstructionSize,
		usseAlignment);
	if (offset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *words = buffer.wordsAt(offset);
	if (words == 0)
	{
		return false;
	}
	const uint32_t capacityWords = instructionCount * 2u;

	// 1) The program, verbatim (usse_builder.c:196-200).
	copyMemory(words, program.m_code.m_primaryInstructions, primaryCount * kUsseInstructionSize);
	uint32_t outIndex = primaryCount * 2u;
	const uint32_t bodyIndex = outIndex;

	// 2) The conversion of the declared output to the requested format
	// (usse_builder.c:201-207; output_format.c:90-150).
	uint32_t outputType = program.m_reflection.m_fragment.m_outputRegisterType;
	uint32_t outputComponents = program.m_reflection.m_fragment.m_outputComponentCount;
	if (plan.m_appendOutput)
	{
		const uint32_t converted = writeOutputConversion(words + outIndex,
			program.m_reflection.m_fragment.m_outputRegister, plan.m_outputFormat,
			&outputType, &outputComponents, plan.m_hasBlendInfo);
		if (converted == 0u)
		{
			return false;
		}
		outIndex += converted * 2u;
		if (outIndex > capacityWords)
		{
			return false;
		}
	}

	// 3) Chain the phases (usse_builder.c:217-229).
	if (phaseCount != 0u)
	{
		uint32_t *instr = words + program.m_code.m_phaseEntryIndices[0] * 2u;
		for (uint32_t i = 1u; i < phaseCount; i++)
		{
			const bool stop = plan.m_keepsDestination
				&& (((instr[1] >> 8) & 7u) == 1u);
			instr[0] = usseInstructionIndex(offset
				+ program.m_code.m_phaseEntryIndices[i] * kUsseInstructionSize);
			instr = words + program.m_code.m_phaseEntryIndices[i] * 2u;
			if (stop)
			{
				instr[0] = 0;
				instr[1] = 0xfa4c0700u;
				break;
			}
		}
	}

	// 4) Blending code, optionally as a phase of its own (usse_builder.c:231-254).
	if (plan.m_hasBlendInfo)
	{
		uint32_t *end = words + outIndex;
		if (plan.m_blendMode == 2u && phaseCount != 0u)
		{
			uint32_t *instr = words + program.m_code.m_phaseEntryIndices[0] * 2u;
			instr[0] = 0;
			instr[1] = (((program.m_reflection.m_rawProgramFlags >> 1) & 1u) << 13)
				| 0xfa440800u;
			if ((program.m_reflection.m_rawProgramFlags & 0x4u) != 0u && end == words + bodyIndex)
			{
				if (outIndex + 2u > capacityWords)
				{
					return false;
				}
				end[0] = 0;
				end[1] = 0xf8000140u;
				end += 2;
			}
			if (instr == words && end == instr + 2)
			{
				instr[1] |= 0x80000u;
			}
			else
			{
				end[-1] |= kUsseEndOfProgram;
			}
			instr[0] = usseInstructionIndex(offset
				+ (uint32_t)((uint8_t *)end - (uint8_t *)words));
			end[0] = 0;
			end[1] = 0xfa440700u;
			end += 2;
			outIndex = (uint32_t)(end - words);
		}
		const uint32_t blendInstrs = blendWriteCode(words + outIndex,
			program.m_reflection.m_fragment.m_outputRegister, plan.m_blend,
			outputType, outputComponents);
		if (blendInstrs == kBlendUnsupported || blendInstrs == 0u)
		{
			return false;
		}
		outIndex += blendInstrs * 2u;
		if (outIndex > capacityWords)
		{
			return false;
		}
	}

	// 5) The reference appends one instruction when the program needs it and nothing was
	// written after the primary body (usse_builder.c:256-261).
	if ((program.m_reflection.m_rawProgramFlags & 0x4u) != 0u && outIndex == bodyIndex)
	{
		if (outIndex + 2u > capacityWords)
		{
			return false;
		}
		words[outIndex] = 0;
		words[outIndex + 1u] = 0xf8000140u;
		outIndex += 2u;
	}
	words[outIndex - 1u] |= kUsseEndOfProgram;

	// 6) The trailer names the program (and the blend info when blending was emitted).
	if (outIndex + 4u > capacityWords)
	{
		return false;
	}
	words[outIndex] = kProgramTrailer;
	words[outIndex + 2u] = programTag;
	if (plan.m_hasBlendInfo)
	{
		words[outIndex + 1u] = blendPackedWord(plan.m_blend);
		words[outIndex + 3u] = kProgramTrailerBlend;
	}
	else
	{
		words[outIndex + 1u] = programTag;
		words[outIndex + 3u] = kProgramTrailerVertex;
	}

	const uint32_t entryIndex = phaseCount != 0u ? program.m_code.m_phaseEntryIndices[0]
		: program.m_code.m_entryInstructionIndex;
	outResult->m_codeAddress = usseCodeAddress(offset + entryIndex * kUsseInstructionSize,
		usseFirstBank);
	outResult->m_taskControl = fragmentTaskControl(program.m_reflection.m_rawProgramFlags);
	outResult->m_instructionCount = instructionCount;
	outResult->m_primaryOffset = offset;
	return true;
}

} // namespace emit
} // namespace sgxl
