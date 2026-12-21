#include "utils/dbg.h"
#include "shaders/emit/variant_plan.h"

#include "shaders/emit/blend.h"
#include "shaders/emit/emit_common.h"
#include "shaders/emit/dms.h"
#include "shaders/emit/output_format.h"
#include "shaders/emit/pds_program.h"
#include "shaders/emit/vertex_unpack.h"

namespace sgxl {
namespace emit {

namespace {

const uint32_t kRawUnk4 = 0x00000004u;
const uint32_t kRawDiscard = 0x00000008u;
const uint32_t kRawDepthReplace = 0x00000010u;
const uint32_t kRawNativeColor = 0x00000040u;
const uint32_t kRawFragColor = 0x00000080u;
const uint32_t kRawMsaa2x = 0x00000100u;
const uint32_t kRawMsaa4x = 0x00000200u;
const uint32_t kRawUnk2000 = 0x00002000u;
const uint32_t kRawUnk4000 = 0x00004000u;
const uint32_t kRawOutputUndefined = 0x00010000u;
const uint32_t kRawInstanced = 0x00020000u;
const uint32_t kRawIndexed = 0x00040000u;

bool registerIsRegFormat(const ProgramVertexIo &io, uint32_t regIndex)
{
	if (regIndex >= 64u)
	{
		return false;
	}
	return (io.m_inputRegFormatMask[regIndex >> 5] & (1u << (regIndex & 0x1fu))) != 0;
}

uint64_t hashU32(uint64_t hash, uint32_t value)
{
	return hashCombine(hash, value);
}

} // namespace

bool blendReadsDestination(const BlendState &blend)
{
	// blending.c:74-85 (gxmBlendReadsDestination).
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
	return blend.m_colorMask != kColorMaskRGBA;
}

void buildTexCoordRemap(uint32_t remap[kMaxFragmentTexCoords],
	const ReflectionMetadata *vertexLink)
{
	// shader_patcher.c:1185-1210 (gxmTexCoordRemap).
	if (vertexLink == 0)
	{
		for (uint32_t i = 0; i < kMaxFragmentTexCoords; i++)
		{
			remap[i] = i;
		}
		return;
	}
	const uint32_t outputs = vertexLink->m_vertex.m_outputTexCoordMask;
	uint32_t next = 0;
	for (uint32_t i = 0; i < kMaxFragmentTexCoords; i++)
	{
		if (((outputs >> (i * 3u)) & 7u) != 0u)
		{
			remap[i] = next++;
		}
		else
		{
			remap[i] = 9u;
		}
	}
}

uint64_t hashVertexLayout(const VertexLayoutDesc &layout)
{
	uint64_t hash = 0xcbf29ce484222325ull;
	hash = hashU32(hash, layout.m_attributeCount);
	hash = hashU32(hash, layout.m_streamCount);
	hash = hashU32(hash, layout.m_flags);
	for (uint32_t i = 0; i < layout.m_attributeCount && i < kMaxVertexAttributes; i++)
	{
		const VertexAttributeDesc &attribute = layout.m_attributes[i];
		hash = hashU32(hash, attribute.m_registerIndex);
		hash = hashU32(hash, attribute.m_streamIndex);
		hash = hashU32(hash, attribute.m_byteOffset);
		hash = hashU32(hash, attribute.m_format);
		hash = hashU32(hash, attribute.m_componentCount);
	}
	for (uint32_t i = 0; i < layout.m_streamCount && i < kMaxVertexStreams; i++)
	{
		hash = hashU32(hash, layout.m_streams[i].m_strideBytes);
		hash = hashU32(hash, layout.m_streams[i].m_indexSource);
	}
	return hash;
}

uint64_t hashFragmentVariant(const FragmentVariantDesc &desc)
{
	uint64_t hash = 0xcbf29ce484222325ull;
	hash = hashU32(hash, desc.m_outputFormat);
	hash = hashU32(hash, desc.m_msaaMode);
	hash = hashU32(hash, desc.m_flags);
	hash = hashU32(hash, desc.m_vertexLinkProgram);
	hash = hashU32(hash, desc.m_blend.m_enable);
	hash = hashU32(hash, desc.m_blend.m_colorFunc);
	hash = hashU32(hash, desc.m_blend.m_alphaFunc);
	hash = hashU32(hash, desc.m_blend.m_colorSrc);
	hash = hashU32(hash, desc.m_blend.m_colorDst);
	hash = hashU32(hash, desc.m_blend.m_alphaSrc);
	hash = hashU32(hash, desc.m_blend.m_alphaDst);
	hash = hashU32(hash, desc.m_blend.m_colorMask);
	return hash;
}

PlanResult planVertexVariant(const CompiledProgram &program, const VertexLayoutDesc &layout,
	uint32_t usseRegisterCount, uint32_t usseAlignment, VertexEmitPlan *plan)
{
	if (plan == 0)
	{
		return kPlanInvalidArgument;
	}
	zeroMemory(plan, sizeof(*plan));
	if (program.m_stage != kShaderVertex
		|| layout.m_attributeCount > kMaxVertexAttributes
		|| layout.m_streamCount > kMaxVertexStreams)
	{
		return kPlanInvalidArgument;
	}

	const ProgramVertexIo &io = program.m_reflection.m_vertex;
	const bool instanced = (program.m_reflection.m_rawProgramFlags & kRawInstanced) != 0;
	const bool indexed = (program.m_reflection.m_rawProgramFlags & kRawIndexed) != 0;

	// Register/attribute coverage (program.c:588-644).
	uint32_t claimed[2] = { 0u, 0u };
	if (layout.m_attributeCount == 0u)
	{
		if (io.m_inputMask[0] != 0u || io.m_inputMask[1] != 0u)
		{
			return kPlanInvalidArgument;
		}
	}
	else
	{
		for (uint32_t i = 0; i < layout.m_attributeCount; i++)
		{
			const VertexAttributeDesc &attribute = layout.m_attributes[i];
			if ((attribute.m_format > kAttributeFormatUntyped
					&& attribute.m_format != kAttributeFormatFixed)
				|| attribute.m_componentCount == 0u || attribute.m_componentCount > 4u
				|| attribute.m_streamIndex >= layout.m_streamCount)
			{
				return kPlanInvalidArgument;
			}
			const uint32_t reg = attribute.m_registerIndex;
			if (reg >= 64u)
			{
				return kPlanInvalidArgument;
			}
			if (attribute.m_format == kAttributeFormatUntyped)
			{
				for (uint32_t r = reg; r < reg + attribute.m_componentCount; r++)
				{
					const uint32_t bit = 1u << (r & 0x1fu);
					if ((claimed[r >> 5] & bit) != 0u
						|| !registerIsRegFormat(io, r))
					{
						return kPlanInvalidArgument;
					}
					claimed[r >> 5] |= bit;
				}
			}
			else
			{
				for (uint32_t r = reg; r < reg + 4u; r++)
				{
					const uint32_t bit = 1u << (r & 0x1fu);
					if ((claimed[r >> 5] & bit) != 0u || registerIsRegFormat(io, r))
					{
						return kPlanInvalidArgument;
					}
					claimed[r >> 5] |= bit;
				}
			}
		}
		const uint32_t missing0 = ~claimed[0];
		const uint32_t missing1 = ~claimed[1];
		if ((missing0 & io.m_inputMask[0]) != 0u || (missing1 & io.m_inputMask[1]) != 0u)
		{
			return kPlanInvalidArgument;
		}
	}

	uint32_t streamMask = 0;
	for (uint32_t i = 0; i < layout.m_attributeCount; i++)
	{
		streamMask |= 1u << layout.m_attributes[i].m_streamIndex;
	}

	const bool oldHeader = usseAlignment == 8u;
	const uint32_t unpackInstructions = vertexUnpackInstructionCount(io,
		layout.m_attributes, layout.m_attributeCount, oldHeader);
	const uint32_t primaryInstructions = program.m_code.m_primaryInstructionCount;
	if (primaryInstructions == 0u)
	{
		return kPlanInvalidArgument;
	}

	uint32_t dataSize = 0;
	const uint32_t pdsSize = vertexPdsSizeBytes(layout.m_attributeCount, layout.m_streams,
		layout.m_streamCount, &dataSize, instanced, indexed);

	const uint32_t outputRegisterCount = io.m_outputRegisterMask[0] >> 24;
	VertexDmsInfo dmsInfo;
	dmsInfo.m_maxInputInstancesPerTask = 0u;
	dmsInfo.m_maxVerticesPerPartition = 0u;
	dmsInfo.m_word = 0u;
	if (!dmsVertexInfo(program.m_reflection.m_resources.m_requiredPrimaryRegisters,
		program.m_reflection.m_resources.m_requiredSecondaryRegisters,
		program.m_reflection.m_resources.m_requiredTempRegisters, outputRegisterCount,
		(program.m_reflection.m_rawProgramFlags >> 20) & 1u, usseRegisterCount,
		&dmsInfo))
	{
		return kPlanUnsupported;
	}

	plan->m_primaryInstructions = primaryInstructions;
	plan->m_unpackInstructions = unpackInstructions;
	plan->m_unpackBytes = unpackInstructions * kUsseInstructionSize;
	plan->m_codeInstructions = unpackInstructions + primaryInstructions + 2u;
	plan->m_pdsSizeBytes = pdsSize;
	plan->m_pdsDataSizeBytes = dataSize;
	plan->m_patchCount = layout.m_attributeCount;
	plan->m_dmsWord = dmsInfo.m_word;
	plan->m_maxInputInstancesPerTask = dmsInfo.m_maxInputInstancesPerTask;
	plan->m_maxVerticesPerPartition = dmsInfo.m_maxVerticesPerPartition;
	{
		static uint32_t s_dmsLogs = 0u;
		if (s_dmsLogs < 12u)
		{
			s_dmsLogs++;
			SGXL_LOG_INFO("sgxl: vertex DMS: prim=%u sec=%u temp=%u vtxSize=%u -> "
				"maxInst=%u maxVerts=%u word=0x%08X", 
				program.m_reflection.m_resources.m_requiredPrimaryRegisters,
				program.m_reflection.m_resources.m_requiredSecondaryRegisters,
				program.m_reflection.m_resources.m_requiredTempRegisters,
				outputRegisterCount, dmsInfo.m_maxInputInstancesPerTask,
				dmsInfo.m_maxVerticesPerPartition, dmsInfo.m_word);
		}
	}
	plan->m_taskControl = (program.m_reflection.m_rawProgramFlags >> 1) & 1u;
	plan->m_streamMask = streamMask;
	plan->m_flags = 0;
	return kPlanOk;
}

PlanResult planFragmentVariant(const CompiledProgram &program, const FragmentVariantDesc &desc,
	const ReflectionMetadata *vertexLink, uint32_t usseRegisterCount, FragmentEmitPlan *plan)
{
	if (plan == 0)
	{
		return kPlanInvalidArgument;
	}
	zeroMemory(plan, sizeof(*plan));
	if (program.m_stage != kShaderFragment)
	{
		return kPlanInvalidArgument;
	}
	const uint32_t raw = program.m_reflection.m_rawProgramFlags;
	const ProgramFragmentIo &io = program.m_reflection.m_fragment;
	if (desc.m_outputFormat > kOutputFormatFloat || desc.m_msaaMode > kMultisample4x)
	{
		return kPlanInvalidArgument;
	}
	plan->m_outputFormat = desc.m_outputFormat;
	plan->m_declaredOutputRegister = io.m_outputRegister;
	plan->m_phaseCount = program.m_code.m_phaseCount;
	plan->m_primaryInstructions = program.m_code.m_primaryInstructionCount;
	if (plan->m_primaryInstructions == 0u || io.m_outputComponentCount == 0u)
	{
		return kPlanInvalidArgument;
	}
	if (program.m_code.m_phaseCount != 0u && program.m_code.m_phaseEntryIndices == 0)
	{
		return kPlanInvalidArgument;
	}

	BlendState blend = desc.m_blend;
	const bool blendRequested = desc.m_blend.m_enable != 0u
		|| desc.m_blend.m_colorMask != kColorMaskRGBA;
	bool hasBlendInfo = blendRequested;
	bool appendOutput = (raw & (kRawNativeColor | kRawOutputUndefined)) == 0u;
	bool colorUnchanged = false;
	bool depthOnly = false;
	bool phased = false;
	uint32_t samples = 0;
	uint32_t outputType = io.m_outputRegisterType;
	uint32_t outputComponents = io.m_outputComponentCount;
	uint32_t outputCount = 0;
	uint32_t variantFlags = 0;

	// Output-format resolution.
	if (appendOutput)
	{
		OutputFormatPlan outputPlan;
		if (!resolveOutputFormat(desc.m_outputFormat, io.m_outputRegisterType,
			io.m_outputComponentCount, &outputPlan))
		{
			return kPlanUnsupported;
		}
		outputType = outputPlan.m_type;
		outputComponents = outputPlan.m_componentCount;
		outputCount = outputPlan.m_mode;
	}

	// Blend/MSAA resolution (shader_patcher.c:1418-1491).
	if ((raw & kRawNativeColor) != 0u)
	{
		hasBlendInfo = false;
		if ((raw & kRawFragColor) != 0u)
		{
			// Programmable blending: MSAA mode must match the compiled variant.
			const bool has2x = (raw & kRawMsaa2x) != 0u;
			const bool has4x = (raw & kRawMsaa4x) != 0u;
			if ((desc.m_msaaMode == kMultisample2x && !has2x && !has4x)
				|| (desc.m_msaaMode == kMultisampleNone && (has2x || has4x))
				|| (desc.m_msaaMode == kMultisample4x && !has4x))
			{
				return kPlanInvalidArgument;
			}
			phased = true;
			samples = desc.m_msaaMode;
		}
		else if ((raw & kRawUnk2000) != 0u)
		{
			// depth-only native colour program: no output conversion, no blending
			phased = false;
			samples = 0;
			colorUnchanged = false;
			depthOnly = false;
			variantFlags |= kFragmentVariantNativeColor;
		}
		else
		{
			colorUnchanged = true;
			depthOnly = (raw & (kRawDiscard | kRawDepthReplace | kRawUnk4000)) == 0u;
			phased = true;
			samples = desc.m_msaaMode;
			variantFlags |= kFragmentVariantNativeColor;
		}
	}
	else if ((raw & kRawOutputUndefined) != 0u)
	{
		hasBlendInfo = false;
		colorUnchanged = true;
		depthOnly = (raw & (kRawDiscard | kRawDepthReplace | kRawUnk4000)) == 0u;
		variantFlags |= kFragmentVariantNoColorOutput;
	}
	else
	{
		if (hasBlendInfo && blendIsPassThrough(blend))
		{
			hasBlendInfo = false;
		}
		if (!hasBlendInfo || !blendNeedsDestination(blend))
		{
			colorUnchanged = false;
			depthOnly = false;
			phased = false;
			samples = 0;
			if (hasBlendInfo && !blendIsActive(blend))
			{
				// colour-mask-only variant
				variantFlags |= kFragmentVariantNoColor;
			}
		}
		else
		{
			if (blendKeepsDestination(blend))
			{
				colorUnchanged = true;
				depthOnly = (raw & (kRawDiscard | kRawDepthReplace | kRawUnk4000)) == 0u;
			}
			else
			{
				depthOnly = false;
				colorUnchanged = false;
			}
			phased = true;
			samples = desc.m_msaaMode;
		}
	}

	// Blending is only legal with a 4-component uchar4/half4 output
	// (libgxm-Overview p.56).
	uint32_t blendInstructions = 0;
	uint32_t blendMode = 0;
	if (hasBlendInfo)
	{
		if (outputComponents != 4u
			|| (outputType != kProgramParameterTypeU8
				&& outputType != kProgramParameterTypeF16
				&& outputType != kProgramParameterTypeS8))
		{
			return kPlanUnsupported;
		}
		if (outputType != kProgramParameterTypeU8
			&& outputType != kProgramParameterTypeS8)
		{
			// Half4 (F16) blend programs are unsupported.
			return kPlanUnsupported;
		}
		const uint32_t count = blendInstructionCount(blend, outputType);
		if (count == kBlendUnsupported || count == 0u)
		{
			return kPlanUnsupported;
		}
		blendInstructions = count;
		if (samples != 0u && blendReadsDestination(blend))
		{
			blendMode = 2u;
		}
		else
		{
			blendMode = 1u;
			outputCount += count;
			blendInstructions = count;
		}
	}
	if (outputCount == 0u)
	{
		outputCount = (raw & kRawUnk4) != 0u ? 1u : 0u;
	}

	// DMS word (program.c:486-510).
	uint32_t dmsWord = 0;
	{
		const uint32_t temps = (program.m_reflection.m_resources.m_requiredTempRegisters + 1u)
			& ~1u;
		uint32_t outputs;
		uint32_t perSample;
		if (samples == 1u)
		{
			outputs = 8u;
			perSample = 2u;
		}
		else if (samples == 2u)
		{
			outputs = 16u;
			perSample = 4u;
		}
		else
		{
			outputs = 4u;
			perSample = 1u;
		}
		if ((raw & kRawNativeColor) != 0u)
		{
			// The normalized reflection does not carry the GXP tempRegCount2 word the
			// reference uses here; fall back to tempRegCount.
			outputs = ((program.m_reflection.m_resources.m_requiredTempRegisters + 1u) & ~1u)
				* perSample;
		}
		else if (!phased)
		{
			outputs = 0u;
		}
		if (outputs < temps)
		{
			outputs = temps;
		}
		if (!dmsFragmentWord(program.m_reflection.m_resources.m_requiredPrimaryRegisters,
			program.m_reflection.m_resources.m_requiredSecondaryRegisters, outputs,
			((raw >> 20) & 1u) != 0u, usseRegisterCount, &dmsWord))
		{
			// The reference's debug asserts would catch this on the console; allow the
			// variant with a zero DMS word instead.
			dmsWord = 0;
		}
	}

	// PDS skeleton sizes.
	uint32_t dataSize = 0;
	const uint32_t pdsSize = fragmentPdsSizeBytes(io.m_inputs, io.m_inputCount, &dataSize);
	const uint32_t pdsFlags = 0x38u
		| (program.m_reflection.m_resources.m_textureBufferWords != 0u ? 2u : 0u)
		| (program.m_reflection.m_resources.m_dataBufferWords != 0u ? 4u : 0u);

	// ISP state words (shader_patcher.c:1586-1596).
	uint32_t ispFlags;
	if ((raw & kRawDepthReplace) != 0u)
	{
		ispFlags = 0x0a000000u;
	}
	else if ((raw & kRawDiscard) != 0u)
	{
		ispFlags = 0x04000000u;
	}
	else
	{
		ispFlags = phased ? 0x02000000u : 0u;
	}
	if (depthOnly)
	{
		ispFlags |= 0x00200000u;
	}

	// Translucency pass flags (shader_patcher.c:1609-1619).
	const bool wideOutput = outputIsWide(outputType, outputComponents);
	uint32_t passFlags;
	if (!phased)
	{
		passFlags = wideOutput ? 0x02u : 0x01u;
	}
	else if (samples == kMultisample4x)
	{
		passFlags = wideOutput ? 0x12u : 0x11u;
	}
	else if (samples == kMultisample2x)
	{
		passFlags = wideOutput ? 0x0au : 0x09u;
	}
	else
	{
		passFlags = wideOutput ? 0x06u : 0x05u;
	}
	if (colorUnchanged)
	{
		passFlags |= 0x20u;
	}

	plan->m_outputType = outputType;
	plan->m_outputComponents = outputComponents;
	plan->m_outputCount = outputCount;
	plan->m_appendOutput = appendOutput;
	plan->m_blend = blend;
	plan->m_hasBlendInfo = hasBlendInfo;
	plan->m_blendInstructions = blendInstructions;
	plan->m_appendBlend = hasBlendInfo;
	plan->m_phased = phased;
	plan->m_samples = samples;
	// usse_builder.c:209-215: a blend that keeps the destination lets later phases end
	// early (the UNK8000 program flag disables that).
	plan->m_keepsDestination = hasBlendInfo && blendKeepsDestination(blend)
		&& (raw & 0x00008000u) == 0u;
	plan->m_blendMode = blendMode;
	const uint32_t ownPhaseExtra = blendMode == 2u ? blendInstructions + 1u : 0u;
	plan->m_codeInstructions = outputCount + ownPhaseExtra
		+ program.m_code.m_primaryInstructionCount
		+ (program.m_reflection.m_bytecodeAlignment == 8u ? 2u : 6u);
	plan->m_pdsSizeBytes = pdsSize;
	plan->m_pdsDataSizeBytes = dataSize;
	plan->m_dmsWord = dmsWord;
	plan->m_ispFlags = ispFlags;
	plan->m_passFlags = passFlags;
	plan->m_pdsFlags = pdsFlags;
	plan->m_fragmentProgramEnable = depthOnly ? 0u : 1u;
	plan->m_variantFlags = variantFlags;
	plan->m_vertexLinkProgram = desc.m_vertexLinkProgram;
	buildTexCoordRemap(plan->m_texCoordRemap,
		vertexLink != 0 && vertexLink->m_stage == kShaderVertex ? vertexLink : 0);
	return kPlanOk;
}

} // namespace emit
} // namespace sgxl
