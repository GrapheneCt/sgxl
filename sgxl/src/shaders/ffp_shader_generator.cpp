#include "utils/dbg.h"
#include "shaders/ffp_shader_generator.h"

#include <new>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "shaders/shader_pipeline.h"
#include "shaders/translator/ffp_templates.h"

namespace sgxl {

namespace {

static const uint32_t kFfpVertexBufferSize = 8192u;
static const uint32_t kFfpFragmentBufferSize = 16384u;
static const uint32_t kFfpTexEnvBufferSize = 6144u;

// VitaGL texenv_mode / texenv_op / texenv_op_mode values (shared.h:647-675).
enum FfpTexEnvModeValue
{
	kTexEnvModulate = 0,
	kTexEnvDecal = 1,
	kTexEnvBlend = 2,
	kTexEnvAdd = 3,
	kTexEnvReplace = 4,
	kTexEnvCombine = 6
};

enum FfpTexEnvOp
{
	kTexEnvOpTexture = 0,
	kTexEnvOpConstant = 1,
	kTexEnvOpPrimaryColor = 2,
	kTexEnvOpPrevious = 3
};

enum FfpTexEnvOpMode
{
	kTexEnvOpModeSrcColor = 0,
	kTexEnvOpModeOneMinusSrcColor = 1,
	kTexEnvOpModeSrcAlpha = 2,
	kTexEnvOpModeOneMinusSrcAlpha = 3
};

// combiner_state.raw bit layout (shared.h:572-590).
struct CombinerState
{
	uint32_t m_rgbFunc;
	uint32_t m_aFunc;
	uint32_t m_opModeRgb[3];
	uint32_t m_opModeA[3];
	uint32_t m_opRgb[3];
	uint32_t m_opA[3];
};

CombinerState decodeCombiner(uint32_t raw)
{
	CombinerState state;
	state.m_rgbFunc = raw & 0x7u;
	state.m_aFunc = (raw >> 3) & 0x7u;
	state.m_opModeRgb[0] = (raw >> 6) & 0x3u;
	state.m_opModeA[0] = (raw >> 8) & 0x3u;
	state.m_opRgb[0] = (raw >> 10) & 0x3u;
	state.m_opA[0] = (raw >> 12) & 0x3u;
	state.m_opModeRgb[1] = (raw >> 14) & 0x3u;
	state.m_opModeA[1] = (raw >> 16) & 0x3u;
	state.m_opRgb[1] = (raw >> 18) & 0x3u;
	state.m_opA[1] = (raw >> 20) & 0x3u;
	state.m_opModeRgb[2] = (raw >> 22) & 0x3u;
	state.m_opModeA[2] = (raw >> 24) & 0x3u;
	state.m_opRgb[2] = (raw >> 26) & 0x3u;
	state.m_opA[2] = (raw >> 28) & 0x3u;
	return state;
}

void appendText(char *buffer, uint32_t bufferSize, const char *text)
{
	if (buffer == 0 || text == 0)
	{
		return;
	}
	const uint32_t length = stringLength(buffer);
	const uint32_t textLength = stringLength(text);
	if (length >= bufferSize - 1u)
	{
		return;
	}
	uint32_t copyLength = textLength;
	if (copyLength > bufferSize - 1u - length)
	{
		copyLength = bufferSize - 1u - length;
	}
	copyMemory(buffer + length, text, copyLength);
	buffer[length + copyLength] = '\0';
}

// sprintf(tmp, op_modes[opMode], operands[op]) equivalent.
void buildOperand(char *buffer, uint32_t bufferSize, uint32_t opMode, uint32_t op)
{
	snprintf(buffer, bufferSize, ffp_templates::kOpModes[opMode & 3u],
		ffp_templates::kOperands[op & 3u]);
}

const char *envModeSource(uint32_t mode)
{
	switch (mode)
	{
	case kTexEnvModulate: return ffp_templates::kTexEnvModulateSrc;
	case kTexEnvDecal: return ffp_templates::kTexEnvDecalSrc;
	case kTexEnvBlend: return ffp_templates::kTexEnvBlendSrc;
	case kTexEnvAdd: return ffp_templates::kTexEnvAddSrc;
	case kTexEnvReplace: return ffp_templates::kTexEnvReplaceSrc;
	default: return 0;
	}
}

// Port of VitaGL ffp.c:496-572 (setup_combiner_pass).
void buildCombinePass(uint32_t passIndex, uint32_t combinerRaw, char *destination,
	uint32_t destinationSize)
{
	char tmp[2048];
	char tmpExpand[2048];
	char arg0Rgb[32];
	char arg1Rgb[32];
	char arg2Rgb[32];
	char arg0A[32];
	char arg1A[32];
	char arg2A[32];
	const char *args[7] = { 0, 0, 0, 0, 0, 0, 0 };
	uint32_t extraArgsCount = 0;

	const CombinerState state = decodeCombiner(combinerRaw);
	const char envId = (char)('O' + passIndex);

	if (state.m_rgbFunc == 2u) // INTERPOLATE
	{
		buildOperand(arg2Rgb, sizeof(arg2Rgb), state.m_opModeRgb[2], state.m_opRgb[2]);
		buildOperand(arg1Rgb, sizeof(arg1Rgb), state.m_opModeRgb[1], state.m_opRgb[1]);
		buildOperand(arg0Rgb, sizeof(arg0Rgb), state.m_opModeRgb[0], state.m_opRgb[0]);
		buildOperand(arg0A, sizeof(arg0A), state.m_opModeA[0], state.m_opA[0]);
		args[0] = arg2Rgb;
		args[1] = arg1Rgb;
		args[2] = arg2Rgb;
		args[3] = arg0A;
		extraArgsCount = 4;
	}
	else if (state.m_rgbFunc != 4u) // != REPLACE
	{
		buildOperand(arg1Rgb, sizeof(arg1Rgb), state.m_opModeRgb[1], state.m_opRgb[1]);
		buildOperand(arg0Rgb, sizeof(arg0Rgb), state.m_opModeRgb[0], state.m_opRgb[0]);
		buildOperand(arg0A, sizeof(arg0A), state.m_opModeA[0], state.m_opA[0]);
		args[0] = arg1Rgb;
		args[1] = arg0A;
		extraArgsCount = 2;
	}
	else
	{
		buildOperand(arg0Rgb, sizeof(arg0Rgb), state.m_opModeRgb[0], state.m_opRgb[0]);
		buildOperand(arg0A, sizeof(arg0A), state.m_opModeA[0], state.m_opA[0]);
		args[0] = arg0A;
		extraArgsCount = 1;
	}

	if (state.m_aFunc == 2u) // INTERPOLATE
	{
		buildOperand(arg2A, sizeof(arg2A), state.m_opModeA[2], state.m_opA[2]);
		buildOperand(arg1A, sizeof(arg1A), state.m_opModeA[1], state.m_opA[1]);
		args[extraArgsCount++] = arg2A;
		args[extraArgsCount++] = arg1A;
		args[extraArgsCount++] = arg2A;
	}
	else if (state.m_aFunc != 4u) // != REPLACE
	{
		buildOperand(arg1A, sizeof(arg1A), state.m_opModeA[1], state.m_opA[1]);
		args[extraArgsCount++] = arg1A;
	}

	if (state.m_rgbFunc == 7u) // DOT3_RGBA overloads the alpha mode
	{
		snprintf(tmpExpand, sizeof(tmpExpand), ffp_templates::kCombineDot3RgbaSrc,
			(int)passIndex, ffp_templates::kCalcFuncs[6], envId, (int)passIndex, envId,
			(int)passIndex);
	}
	else
	{
		snprintf(tmpExpand, sizeof(tmpExpand), ffp_templates::kCombineSrc,
			(int)passIndex, ffp_templates::kCalcFuncs[state.m_rgbFunc & 7u], envId,
			(int)passIndex, ffp_templates::kCalcFuncs[state.m_aFunc & 7u], envId,
			(int)passIndex);
	}

	switch (extraArgsCount)
	{
	case 1: snprintf(tmp, sizeof(tmp), tmpExpand, arg0Rgb, args[0]); break;
	case 2: snprintf(tmp, sizeof(tmp), tmpExpand, arg0Rgb, args[0], args[1]); break;
	case 3: snprintf(tmp, sizeof(tmp), tmpExpand, arg0Rgb, args[0], args[1], args[2]); break;
	case 4:
		snprintf(tmp, sizeof(tmp), tmpExpand, arg0Rgb, args[0], args[1], args[2], args[3]);
		break;
	case 5:
		snprintf(tmp, sizeof(tmp), tmpExpand, arg0Rgb, args[0], args[1], args[2], args[3],
			args[4]);
		break;
	case 6:
		snprintf(tmp, sizeof(tmp), tmpExpand, arg0Rgb, args[0], args[1], args[2], args[3],
			args[4], args[5]);
		break;
	case 7:
		snprintf(tmp, sizeof(tmp), tmpExpand, arg0Rgb, args[0], args[1], args[2], args[3],
			args[4], args[5], args[6]);
		break;
	default:
		tmp[0] = '\0';
		break;
	}
	copyString(destination, destinationSize, tmp);
}

// Port of the texenv_shad assembly in VitaGL ffp.c:1075-1123.
void buildTexEnvSource(const FfpStateSnapshot &state, char *buffer, uint32_t bufferSize)
{
	buffer[0] = '\0';
	uint32_t usedModes = 0;
	for (uint32_t i = 0; i < state.m_numTextures && i < kFfpMaxTextureUnits; i++)
	{
		const uint32_t mode = state.m_texEnvMode[i];
		if (mode == kTexEnvCombine)
		{
			char tmp[2048];
			buildCombinePass(i, state.m_combinerRaw[i], tmp, sizeof(tmp));
			appendText(buffer, bufferSize, tmp);
			appendText(buffer, bufferSize, "\n");
			continue;
		}
		const uint32_t bit = mode < 32u ? (1u << mode) : 0u;
		if (bit != 0 && (usedModes & bit) == 0)
		{
			usedModes |= bit;
			const char *source = envModeSource(mode);
			if (source != 0)
			{
				appendText(buffer, bufferSize, source);
				appendText(buffer, bufferSize, "\n");
			}
		}
	}
}

uint32_t combinePassId(uint32_t envMode, uint32_t passIndex)
{
	if (envMode == kTexEnvCombine)
	{
		return ffp_templates::kCombinePassBase + passIndex;
	}
	return envMode;
}

// Packs the VitaGL-compatible shader mask from an FFP state snapshot. Shared by
// DefaultFfpShaderGenerator::buildMask() and buildFfpProgramDescriptor() so the program
// cache key and the descriptor's mask can never diverge.
ShaderResult packFfpMask(const FfpStateSnapshot &state, uint32_t generatorFlags,
	FfpProgramMask *outMask)
{
	if (outMask == 0)
	{
		return kShaderResultInvalidArgument;
	}

	uint32_t raw = 0;
	raw |= (state.m_alphaTestMode & 0x7u) << 0;
	raw |= (state.m_numTextures & 0x3u) << 3;
	raw |= (state.m_hasColors & 0x1u) << 5;
	raw |= (state.m_fogMode & 0x3u) << 6;
	raw |= (state.m_clipPlanesNum & 0x7u) << 8;
	raw |= (state.m_lightsNum & 0xfu) << 11;
	raw |= (state.m_texEnvMode[0] & 0x7u) << 15;
	raw |= (state.m_texEnvMode[1] & 0x7u) << 18;
	raw |= (state.m_shadingMode & 0x1u) << 21;
	raw |= (state.m_normalize & 0x1u) << 22;
	raw |= (state.m_fixedMask & 0x7u) << 23;
	raw |= (state.m_posFixedMask & 0x3u) << 26;
	raw |= (state.m_pointSprite & 0x1u) << 28;
	raw |= (state.m_fastPerspectiveCorrection & 0x1u) << 29;
	raw |= (state.m_srgbMode & 0x1u) << 30;
	raw |= (state.m_lighting & 0x1u) << 31;

	zeroMemory(outMask, sizeof(*outMask));
	// GL_FIXED vertex-colour conversion changes the generated vertex source but the
	// VitaGL-compatible mask has no spare bit: keep it in the mask's reserved word so the
	// generator/shader caches cannot reuse a program compiled with different colour code.
	outMask->m_reserved = state.m_colorFixed & 0x7u;
	outMask->m_vertexMask = raw & kFfpVertexShaderMaskBits;
	outMask->m_fragmentMask = raw & kFfpFragmentShaderMaskBits;
	outMask->m_combinerMask = state.m_combinerMask;
	for (uint32_t i = 0; i < kFfpMaxTextureUnits; i++)
	{
		outMask->m_combinerRaw[i] = state.m_combinerRaw[i];
	}
	if (state.m_combinerMask != 0 && (generatorFlags & kFfpGeneratorDisableCombiner) == 0)
	{
		outMask->m_flags |= kFfpMaskHasCombiner;
	}
	if (state.m_clipPlanesNum != 0)
	{
		outMask->m_flags |= kFfpMaskHasClipPlanes;
	}
	if (state.m_lightsNum != 0 && state.m_lighting != 0)
	{
		outMask->m_flags |= kFfpMaskHasLights;
	}
	if (state.m_numTextures != 0)
	{
		outMask->m_flags |= kFfpMaskHasTextures;
	}
	return kShaderResultOk;
}

// Adds one binding to a descriptor; silently drops when the table is full.
void addBinding(FfpProgramDescriptor *descriptor, uint32_t stage, uint32_t kind,
	uint32_t semantic, uint32_t componentCount, uint32_t arrayCount, const char *gxpName)
{
	if (descriptor == 0 || descriptor->m_bindingCount >= kFfpMaxDescriptorBindings)
	{
		return;
	}
	FfpBindingDesc &binding = descriptor->m_bindings[descriptor->m_bindingCount++];
	binding.m_stage = stage;
	binding.m_kind = kind;
	binding.m_semantic = semantic;
	binding.m_componentCount = componentCount;
	binding.m_arrayCount = arrayCount;
	binding.m_gxpName = gxpName;
}

void setUnsupported(FfpProgramDescriptor *descriptor, const char *format, ...)
{
	if (descriptor != 0)
	{
		va_list args;
		va_start(args, format);
		vsnprintf(descriptor->m_diagnostic, sizeof(descriptor->m_diagnostic), format, args);
		va_end(args);
		descriptor->m_flags &= ~(uint32_t)kFfpDescriptorSupported;
	}
}

// Finds a GXP parameter by its generated name in a compiled stage reflection.
bool reflectionHasParameter(const CompiledProgram &program, const char *name)
{
	const ReflectionMetadata &metadata = program.m_reflection;
	for (uint32_t i = 0; i < metadata.m_parameterCount; i++)
	{
		const ProgramParameter &parameter = metadata.m_parameters[i];
		if (parameter.m_name != 0 && strcmp(parameter.m_name, name) == 0)
		{
			return true;
		}
	}
	return false;
}

class DefaultFfpShaderGenerator : public FfpShaderGenerator
{
public:

	DefaultFfpShaderGenerator() :
		m_initialized(0)
	{
		zeroMemory(&m_config, sizeof(m_config));
		zeroMemory(&m_allocator, sizeof(m_allocator));
	}

	ShaderResult initialize(const FfpShaderGeneratorConfig &config) override
	{
		m_config = config;
		m_allocator = config.m_allocator;
		if (!isAllocatorValid(m_allocator))
		{
			zeroMemory(&m_allocator, sizeof(m_allocator));
		}
		m_initialized = 1;
		return kShaderResultOk;
	}

	void shutdown() override
	{
		m_initialized = 0;
	}

	ShaderResult buildMask(const FfpStateSnapshot &state, uint32_t generatorFlags,
		FfpProgramMask *outMask) const override
	{
		return packFfpMask(state, generatorFlags, outMask);
	}

	ShaderResult generate(const FfpProgramRequest &request, OwnedText *outSource) override
	{
		if (outSource == 0 || request.m_state == 0 || m_initialized == 0)
		{
			return kShaderResultInvalidArgument;
		}
		if (request.m_stage >= kShaderStageCount)
		{
			return kShaderResultInvalidArgument;
		}

		const FfpStateSnapshot &state = *request.m_state;
		const bool extended = state.m_numTextures > 2u;
		const uint32_t bufferSize = request.m_stage == kShaderVertex
			? kFfpVertexBufferSize : kFfpFragmentBufferSize;
		char *buffer = (char *)allocateMemory(m_allocator, bufferSize, 8);
		if (buffer == 0)
		{
			return kShaderResultOutOfMemory;
		}
		buffer[0] = '\0';

		if (request.m_stage == kShaderVertex)
		{
			const char *source = extended ? ffp_templates::kFfpExtVertSrc
				: ffp_templates::kFfpVertSrc;
			snprintf(buffer, bufferSize, source, (int)state.m_clipPlanesNum,
				(int)state.m_numTextures, (int)state.m_hasColors,
				(int)state.m_lightsNum, (int)state.m_lighting,
				(int)state.m_shadingMode, (int)state.m_normalize,
				(int)state.m_fixedMask, (int)state.m_posFixedMask,
				(int)state.m_wvpOnGpu, (int)state.m_fastPerspectiveCorrection,
				(int)state.m_isPointPrimitive, (int)state.m_colorFixed);
		}
		else
		{
			char texEnv[kFfpTexEnvBufferSize];
			buildTexEnvSource(state, texEnv, sizeof(texEnv));
			const uint32_t pass0 = combinePassId(state.m_texEnvMode[0], 0);
			const uint32_t pass1 = combinePassId(state.m_texEnvMode[1], 1);
			if (extended)
			{
				const char *source = ffp_templates::kFfpExtFragSrc;
				snprintf(buffer, bufferSize, source, texEnv,
					(int)state.m_alphaTestMode, (int)state.m_numTextures,
					(int)state.m_hasColors, (int)state.m_fogMode,
					(int)pass0, (int)pass1,
					(int)combinePassId(state.m_texEnvMode[2], 2),
					(int)state.m_lightsNum, (int)state.m_lighting,
					(int)state.m_shadingMode, (int)state.m_pointSprite,
					(int)state.m_fastPerspectiveCorrection, (int)state.m_srgbMode);
			}
			else
			{
				const char *source = ffp_templates::kFfpFragSrc;
				snprintf(buffer, bufferSize, source, texEnv,
					(int)state.m_alphaTestMode, (int)state.m_numTextures,
					(int)state.m_hasColors, (int)state.m_fogMode,
					(int)pass0, (int)pass1,
					(int)state.m_lightsNum, (int)state.m_lighting,
					(int)state.m_shadingMode, (int)state.m_pointSprite,
					(int)state.m_fastPerspectiveCorrection, (int)state.m_srgbMode);
			}
		}

		outSource->m_data = buffer;
		outSource->m_size = stringLength(buffer);
		outSource->m_capacity = bufferSize;
		return kShaderResultOk;
	}

	void releaseSource(OwnedText &source) override
	{
		if (source.m_data != 0)
		{
			freeMemory(m_allocator, source.m_data);
		}
		zeroMemory(&source, sizeof(source));
	}

	uint32_t getVersion() const override
	{
		// Bump when the templates or the mask packing change (program cache key).
		// Current version 4: Lnormal_mat is float4[4], matching real VitaGL's sheared
		// normal matrix.
		return 4;
	}

	const char *getCacheNamespace() const override
	{
		return "ffp";
	}

private:

	FfpShaderGeneratorConfig m_config;
	Allocator m_allocator;
	uint32_t m_initialized;
};

} // namespace

FfpShaderGenerator::~FfpShaderGenerator()
{
}

FfpShaderGenerator *createDefaultFfpShaderGenerator(const Allocator &allocator)
{
	void *storage = allocateMemory(allocator, sizeof(DefaultFfpShaderGenerator), 8);
	if (storage == 0)
	{
		return 0;
	}
	return new(storage) DefaultFfpShaderGenerator();
}

void destroyFfpShaderGenerator(FfpShaderGenerator *generator, const Allocator &allocator)
{
	if (generator == 0)
	{
		return;
	}
	generator->shutdown();
	generator->~FfpShaderGenerator();
	freeMemory(allocator, generator);
}

// File-local diagnostics helper (ShaderPipeline::setDiagnostics is protected).
void addDiagnostic(ShaderDiagnostics *diagnostics, uint32_t level, uint32_t code,
	uint32_t line, const char *message)
{
	if (diagnostics == 0 || message == 0 || diagnostics->m_count >= kMaxShaderDiagnostics)
	{
		return;
	}
	ShaderDiagnostic &diagnostic = diagnostics->m_items[diagnostics->m_count++];
	zeroMemory(&diagnostic, sizeof(diagnostic));
	diagnostic.m_level = level;
	diagnostic.m_code = code;
	diagnostic.m_line = line;
	copyString(diagnostic.m_message, kMaxShaderDiagnosticLength, message);
}

ShaderResult buildFfpProgramDescriptor(const FfpStateSnapshot &state,
	uint32_t generatorFlags, FfpProgramDescriptor *outDescriptor)
{
	if (outDescriptor == 0)
	{
		return kShaderResultInvalidArgument;
	}
	zeroMemory(outDescriptor, sizeof(*outDescriptor));
	outDescriptor->m_structVersion = kCompiledProgramVersion;
	ShaderResult result = packFfpMask(state, generatorFlags, &outDescriptor->m_mask);
	if (result != kShaderResultOk)
	{
		return result;
	}

	// Supported tier validation (see ffp_shader_generator.h mapping table comments).
	// GL1 lighting is supported (stage 2): the templates contain the lighting section and the
	// descriptor below binds the material attributes and light/material uniforms. The flat
	// (no vertex colour) lighting variant binds Pcolor as the material ambient colour.
	// GL fog is supported: WPOS encoding is retail-correct, fog math is literal-free
	// (uniform clamp bounds + Hlog2e), the fragment-uniform base offset is applied in
	// the kick, and the fog colour is passed as scalar uniforms.
	if (state.m_numTextures > 3u)
	{
		setUnsupported(outDescriptor, "FFP state unsupported: %u texture units (max 3)",
			(unsigned)state.m_numTextures);
		return kShaderResultUnsupported;
	}
	for (uint32_t i = 0; i < state.m_numTextures && i < kFfpMaxTextureUnits; i++)
	{
		const uint32_t mode = state.m_texEnvMode[i];
		if (mode > kFfpTexEnvReplace && mode != kFfpTexEnvCombine)
		{
			setUnsupported(outDescriptor,
				"FFP state unsupported: texture env mode %u (modulate/decal/blend/add/replace only)",
				(unsigned)mode);
			return kShaderResultUnsupported;
		}
	}
	// Tint-only draws (no per-vertex colour array; the current glColor feeds the whole
	// primitive) are supported by the ported templates through the LtintColor uniform.

	if (state.m_alphaTestMode > 7u)
	{
		setUnsupported(outDescriptor, "FFP state unsupported: alpha test mode %u",
			(unsigned)state.m_alphaTestMode);
		return kShaderResultUnsupported;
	}

	outDescriptor->m_flags = kFfpDescriptorSupported;
	outDescriptor->m_templateFamily = state.m_numTextures == 0
		? kFfpTemplateUnlit : kFfpTemplateTextured;
	if (state.m_numTextures != 0)
	{
		outDescriptor->m_flags |= kFfpDescriptorHasTextures;
	}
	if (state.m_hasColors != 0)
	{
		outDescriptor->m_flags |= kFfpDescriptorHasVertexColors;
	}

	// Vertex stage attributes: position always, texcoords per unit, colour when enabled.
	addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingAttribute,
		kFfpAttributePosition, 4u, 1u, "Nposition");
	if (state.m_numTextures > 0)
	{
		addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingAttribute,
			kFfpAttributeTexCoord0, 4u, 1u, "Otexcoord0");
		if (state.m_numTextures > 1)
		{
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingAttribute,
				kFfpAttributeTexCoord1, 4u, 1u, "Utexcoord1");
		}
		if (state.m_numTextures > 2)
		{
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingAttribute,
				kFfpAttributeTexCoord2, 4u, 1u, "Vtexcoord2");
		}
	}
	if (state.m_hasColors != 0 || state.m_lighting != 0)
	{
		// With lighting enabled Pcolor carries the material ambient colour (constant
		// attribute); the template reuses it as the ambient term.
		addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingAttribute,
			kFfpAttributeColor, 4u, 1u, "Pcolor");
	}
	if (state.m_lighting != 0)
	{
		// Only the normal remains a vertex attribute; Qdiff/Rspec/Semission are uniforms.
		if (state.m_lightsNum > 0 && state.m_hasNormals != 0)
		{
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingAttribute,
				kFfpAttributeNormal, 3u, 1u, "Tnormals");
		}
		addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
			kFfpUniformMaterialDiffuse, 4u, 1u, "Qdiff");
		addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
			kFfpUniformMaterialEmission, 4u, 1u, "Semission");
		if (state.m_lightsNum > 0)
		{
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
				kFfpUniformMaterialSpecular, 4u, 1u, "Rspec");
		}
	}

	// Vertex stage uniforms: MVP (wvpOnGpu=0 -> Jwvp = modelview*projection), texture
	// matrices, point size.
	addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform, kFfpUniformMvp, 4u, 4u,
		"Jwvp");
	if (state.m_numTextures > 0)
	{
		addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
			kFfpUniformTextureMatrix, 4u, 4u * state.m_numTextures, "Ktexmat");
	}
	addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform, kFfpUniformPointSize,
		1u, 1u, "Mpoint_size");
	if (state.m_lighting != 0)
	{
		// Lnormal_mat is declared float4[4] and carries Context::updateFfpLightingUniforms'
		// M^-1 rows; the vertex template rebuilds real VitaGL's sheared normal matrix from
		// them (see ffp_templates.cpp). The GXP layout is identical to real's float3x3
		// (comps 4, array 4, resource 32), so the 12-float upload lands in the same slots.
		addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
			kFfpUniformNormalMatrix, 4u, 4u, "Lnormal_mat");
		addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
			kFfpUniformGlobalAmbient, 4u, 1u, "Flight_global_ambient");
		if (state.m_lightsNum > 0)
		{
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
				kFfpUniformLightAmbient, 4u, state.m_lightsNum, "Alights_ambients");
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
				kFfpUniformLightDiffuse, 4u, state.m_lightsNum, "Blights_diffuses");
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
				kFfpUniformLightSpecular, 4u, state.m_lightsNum, "Clights_speculars");
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
				kFfpUniformLightPosition, 4u, state.m_lightsNum, "Dlights_positions");
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
				kFfpUniformLightAttenuation, 3u, state.m_lightsNum, "Elights_attenuations");
			addBinding(outDescriptor, kFfpBindingVertex, kFfpBindingUniform,
				kFfpUniformShininess, 1u, 1u, "Gshininess");
		}
	}

	// Fragment stage: JalphaCut is declared unconditionally by the template and appears in
	// the GXP even when the alpha-test branch is compiled out (ALWAYS=7).
	addBinding(outDescriptor, kFfpBindingFragment, kFfpBindingUniform, kFfpUniformAlphaCut,
		1u, 1u, "JalphaCut");
	for (uint32_t unit = 0; unit < state.m_numTextures; unit++)
	{
		addBinding(outDescriptor, kFfpBindingFragment, kFfpBindingSampler,
			kFfpUniformTextureSampler, 4u, state.m_numTextures,
			unit == 0 ? "tex[0]" : (unit == 1 ? "tex[1]" : "tex[2]"));
	}
	return kShaderResultOk;
}

ShaderResult validateFfpProgramReflection(const FfpProgramDescriptor &descriptor,
	const CompiledProgram &vertexProgram, const CompiledProgram &fragmentProgram,
	FfpProgramDescriptor *outDescriptor)
{
	if ((descriptor.m_flags & kFfpDescriptorSupported) == 0)
	{
		return kShaderResultUnsupported;
	}
	// Work on a copy: outDescriptor may alias the input descriptor, and the real shader
	// compiler legitimately drops uniforms/samplers that the generated program does not
	// use (SceShaccCg -> GXP; e.g. JalphaCut with alpha_test_mode ALWAYS). Attributes are
	// structural and always fail validation; missing uniforms/samplers are removed from
	// the descriptor so the GL uniform layout matches the GXP.
	FfpProgramDescriptor working = descriptor;
	uint32_t writeIndex = 0;
	for (uint32_t i = 0; i < working.m_bindingCount; i++)
	{
		const FfpBindingDesc &binding = working.m_bindings[i];
		const CompiledProgram &program = binding.m_stage == kFfpBindingVertex
			? vertexProgram : fragmentProgram;
		if (!reflectionHasParameter(program, binding.m_gxpName))
		{
			if (binding.m_kind == kFfpBindingUniform ||
				binding.m_kind == kFfpBindingSampler)
			{
				continue;
			}
			if (outDescriptor != 0)
			{
				snprintf(outDescriptor->m_diagnostic, sizeof(outDescriptor->m_diagnostic),
					"FFP reflection mismatch: %s missing from %s program (binding %u)",
					binding.m_gxpName,
					binding.m_stage == kFfpBindingVertex ? "vertex" : "fragment",
					(unsigned)i);
			}
			return kShaderResultError;
		}
		if (outDescriptor != 0 && writeIndex != i)
		{
			outDescriptor->m_bindings[writeIndex] = binding;
		}
		writeIndex++;
	}
	if (outDescriptor != 0)
	{
		while (writeIndex < working.m_bindingCount)
		{
			memset(&outDescriptor->m_bindings[writeIndex], 0,
				sizeof(outDescriptor->m_bindings[writeIndex]));
			writeIndex++;
		}
		outDescriptor->m_bindingCount = descriptor.m_bindingCount;
		// Recompute the count from the bindings actually kept.
		uint32_t kept = 0;
		for (uint32_t i = 0; i < descriptor.m_bindingCount; i++)
		{
			const CompiledProgram &program = working.m_bindings[i].m_stage == kFfpBindingVertex
				? vertexProgram : fragmentProgram;
			if (reflectionHasParameter(program, working.m_bindings[i].m_gxpName))
			{
				kept++;
			}
		}
		outDescriptor->m_bindingCount = kept;
	}
	return kShaderResultOk;
}

ShaderResult compileFfpProgram(FfpShaderGenerator &generator, ShaderPipeline &pipeline,
	const FfpStateSnapshot &state, uint32_t generatorFlags,
	FfpProgramDescriptor *outDescriptor, FfpProgramMask *outMask,
	CompiledProgram *outVertex, CompiledProgram *outFragment)
{
	if (outVertex == 0 || outFragment == 0)
	{
		return kShaderResultInvalidArgument;
	}
	outVertex->reset();
	outFragment->reset();

	FfpProgramDescriptor descriptor;
	zeroMemory(&descriptor, sizeof(descriptor));
	ShaderResult result = buildFfpProgramDescriptor(state, generatorFlags, &descriptor);
	if (outDescriptor != 0)
	{
		*outDescriptor = descriptor;
	}
	if (result != kShaderResultOk)
	{
		return result;
	}
	FfpProgramMask mask = descriptor.m_mask;
	if (outMask != 0)
	{
		*outMask = mask;
	}

	CompiledProgram *outputs[2] = { outVertex, outFragment };
	for (uint32_t stage = 0; stage < kShaderStageCount; stage++)
	{
		FfpProgramRequest request;
		zeroMemory(&request, sizeof(request));
		request.m_structVersion = kCompiledProgramVersion;
		request.m_stage = stage;
		request.m_mask = mask;
		request.m_state = &state;
		request.m_flags = generatorFlags;

		OwnedText source;
		zeroMemory(&source, sizeof(source));
		result = generator.generate(request, &source);
		if (result != kShaderResultOk)
		{
			if (stage == 1)
			{
				pipeline.releaseProgram(*outVertex);
			}
			return result;
		}

		ShaderCompileRequest compileRequest;
		zeroMemory(&compileRequest, sizeof(compileRequest));
		compileRequest.m_structVersion = kCompiledProgramVersion;
		compileRequest.m_unitCount = 1;
		compileRequest.m_units[0].m_stage = stage;
		compileRequest.m_units[0].m_language = kShaderLanguageCg;
		compileRequest.m_units[0].m_text = source.m_data;
		compileRequest.m_units[0].m_length = source.m_size;
		compileRequest.m_units[0].m_debugName = stage == kShaderVertex
			? "ffp_vertex" : "ffp_fragment";
		compileRequest.m_linkHash = hashCombine(mask.m_vertexMask,
			hashCombine(mask.m_fragmentMask, mask.m_combinerMask));
		compileRequest.m_sourceHash = compileRequest.m_linkHash;
		if ((generatorFlags & kFfpGeneratorLowPrecision) != 0)
		{
			compileRequest.m_options.m_flags |= kShaderCompilePreferLowPrecision;
		}

		result = pipeline.compileProgram(compileRequest, outputs[stage]);
		generator.releaseSource(source);
		if (result != kShaderResultOk)
		{
			if (stage == 1)
			{
				pipeline.releaseProgram(*outVertex);
			}
			return result;
		}
	}

	result = validateFfpProgramReflection(descriptor, *outVertex, *outFragment,
		outDescriptor != 0 ? outDescriptor : &descriptor);
	if (result != kShaderResultOk)
	{
		pipeline.releaseProgram(*outVertex);
		pipeline.releaseProgram(*outFragment);
		outVertex->reset();
		outFragment->reset();
		if (outDescriptor != 0 && outDescriptor->m_diagnostic[0] == '\0')
		{
			buildFfpProgramDescriptor(state, generatorFlags, outDescriptor);
		}
		return result;
	}
	return kShaderResultOk;
}

ShaderResult compileFfpProgram(FfpShaderGenerator &generator, ShaderPipeline &pipeline,
	const FfpStateSnapshot &state, uint32_t generatorFlags, FfpProgramMask *outMask,
	CompiledProgram *outVertex, CompiledProgram *outFragment)
{
	FfpProgramDescriptor descriptor;
	zeroMemory(&descriptor, sizeof(descriptor));
	const ShaderResult result = compileFfpProgram(generator, pipeline, state, generatorFlags,
		&descriptor, outMask, outVertex, outFragment);
	if (result != kShaderResultOk && outVertex != 0
		&& outVertex->m_diagnostics.m_count == 0 && descriptor.m_diagnostic[0] != '\0')
	{
		addDiagnostic(&outVertex->m_diagnostics, kShaderDiagnosticError, 900, 0,
			descriptor.m_diagnostic);
	}
	return result;
}

} // namespace sgxl
