#include "core/gl_extra.h"

#include <string.h>

#include "sgxl/enums.h"

namespace sgxl {

namespace {

bool isTexEnvModeValid(uint32_t mode)
{
	switch (mode)
	{
	case GL_MODULATE:
	case GL_DECAL:
	case GL_BLEND:
	case GL_REPLACE:
	case GL_ADD:
	case GL_COMBINE:
		return true;
	default:
		return false;
	}
}

bool isCombineFuncValid(uint32_t value)
{
	switch (value)
	{
	case GL_REPLACE:
	case GL_MODULATE:
	case GL_ADD:
	case GL_ADD_SIGNED:
	case GL_INTERPOLATE:
	case GL_SUBTRACT:
	case GL_DOT3_RGB:
	case GL_DOT3_RGBA:
		return true;
	default:
		return false;
	}
}

bool isCombineSrcValid(uint32_t value)
{
	switch (value)
	{
	case GL_TEXTURE:
	case GL_CONSTANT:
	case GL_PRIMARY_COLOR:
	case GL_PREVIOUS:
		return true;
	default:
		return false;
	}
}

bool isCombineOperandValid(uint32_t value)
{
	switch (value)
	{
	case GL_SRC_COLOR:
	case GL_ONE_MINUS_SRC_COLOR:
	case GL_SRC_ALPHA:
	case GL_ONE_MINUS_SRC_ALPHA:
		return true;
	default:
		return false;
	}
}

bool isCombineScaleValid(uint32_t value)
{
	return value == 1u || value == 2u || value == 4u;
}

void copyName(char *destination, uint32_t destinationSize, const char *source,
	int32_t *length)
{
	if (destination == 0 || destinationSize == 0)
	{
		if (length != 0)
		{
			*length = 0;
		}
		return;
	}
	uint32_t written = 0;
	if (source != 0)
	{
		while (source[written] != '\0' && written + 1 < destinationSize)
		{
			destination[written] = source[written];
			written++;
		}
	}
	destination[written] = '\0';
	if (length != 0)
	{
		*length = (int32_t)written;
	}
}

} // namespace

void resetTexEnvState(TexEnvStateStore *store)
{
	if (store == 0)
	{
		return;
	}
	for (uint32_t unit = 0; unit < kTexEnvMaxUnits; unit++)
	{
		TexEnvUnitState &state = store->m_units[unit];
		state.m_mode = GL_MODULATE;
		state.m_combineRgb = GL_MODULATE;
		state.m_combineAlpha = GL_MODULATE;
		// GL defaults: SRC0 = TEXTURE, SRC1 = PREVIOUS, SRC2 = CONSTANT, operands
		// SRC_COLOR/SRC_ALPHA, scales 1.
		state.m_srcRgb[0] = GL_TEXTURE;
		state.m_srcRgb[1] = GL_PREVIOUS;
		state.m_srcRgb[2] = GL_CONSTANT;
		state.m_srcAlpha[0] = GL_TEXTURE;
		state.m_srcAlpha[1] = GL_PREVIOUS;
		state.m_srcAlpha[2] = GL_CONSTANT;
		state.m_operandRgb[0] = GL_SRC_COLOR;
		state.m_operandRgb[1] = GL_SRC_COLOR;
		state.m_operandRgb[2] = GL_SRC_COLOR;
		state.m_operandAlpha[0] = GL_SRC_ALPHA;
		state.m_operandAlpha[1] = GL_SRC_ALPHA;
		state.m_operandAlpha[2] = GL_SRC_ALPHA;
		state.m_rgbScale = 1u;
		state.m_alphaScale = 1u;
		state.m_color[0] = 0.0f;
		state.m_color[1] = 0.0f;
		state.m_color[2] = 0.0f;
		state.m_color[3] = 0.0f;
		state.m_coordReplace = 0u;
	}
}

bool setTexEnvIntegerState(TexEnvStateStore *store, uint32_t unit, uint32_t pname, int32_t value)
{
	if (store == 0 || unit >= kTexEnvMaxUnits)
	{
		return false;
	}
	TexEnvUnitState &state = store->m_units[unit];
	const uint32_t unsignedValue = (uint32_t)value;
	switch (pname)
	{
	case GL_TEXTURE_ENV_MODE:
		if (!isTexEnvModeValid(unsignedValue))
		{
			return false;
		}
		state.m_mode = unsignedValue;
		return true;
	case GL_COMBINE_RGB:
		if (!isCombineFuncValid(unsignedValue))
		{
			return false;
		}
		state.m_combineRgb = unsignedValue;
		return true;
	case GL_COMBINE_ALPHA:
		if (!isCombineFuncValid(unsignedValue))
		{
			return false;
		}
		state.m_combineAlpha = unsignedValue;
		return true;
	case GL_SRC0_RGB:
	case GL_SRC1_RGB:
	case GL_SRC2_RGB:
		{
			const uint32_t index = (pname == GL_SRC0_RGB) ? 0u
				: (pname == GL_SRC1_RGB) ? 1u : 2u;
			if (!isCombineSrcValid(unsignedValue))
			{
				return false;
			}
			state.m_srcRgb[index] = unsignedValue;
			return true;
		}
	case GL_SRC0_ALPHA:
	case GL_SRC1_ALPHA:
	case GL_SRC2_ALPHA:
		{
			const uint32_t index = (pname == GL_SRC0_ALPHA) ? 0u
				: (pname == GL_SRC1_ALPHA) ? 1u : 2u;
			if (!isCombineSrcValid(unsignedValue))
			{
				return false;
			}
			state.m_srcAlpha[index] = unsignedValue;
			return true;
		}
	case GL_OPERAND0_RGB:
	case GL_OPERAND1_RGB:
	case GL_OPERAND2_RGB:
		{
			const uint32_t index = (pname == GL_OPERAND0_RGB) ? 0u
				: (pname == GL_OPERAND1_RGB) ? 1u : 2u;
			if (!isCombineOperandValid(unsignedValue))
			{
				return false;
			}
			state.m_operandRgb[index] = unsignedValue;
			return true;
		}
	case GL_OPERAND0_ALPHA:
	case GL_OPERAND1_ALPHA:
	case GL_OPERAND2_ALPHA:
		{
			const uint32_t index = (pname == GL_OPERAND0_ALPHA) ? 0u
				: (pname == GL_OPERAND1_ALPHA) ? 1u : 2u;
			if (!isCombineOperandValid(unsignedValue))
			{
				return false;
			}
			state.m_operandAlpha[index] = unsignedValue;
			return true;
		}
	case GL_RGB_SCALE:
		if (!isCombineScaleValid(unsignedValue))
		{
			return false;
		}
		state.m_rgbScale = unsignedValue;
		return true;
	case GL_ALPHA_SCALE:
		if (!isCombineScaleValid(unsignedValue))
		{
			return false;
		}
		state.m_alphaScale = unsignedValue;
		return true;
	case GL_COORD_REPLACE_OES:
		state.m_coordReplace = (value != 0) ? 1u : 0u;
		return true;
	default:
		return false;
	}
}

bool setTexEnvColorState(TexEnvStateStore *store, uint32_t unit, const float color[4])
{
	if (store == 0 || unit >= kTexEnvMaxUnits || color == 0)
	{
		return false;
	}
	TexEnvUnitState &state = store->m_units[unit];
	state.m_color[0] = color[0];
	state.m_color[1] = color[1];
	state.m_color[2] = color[2];
	state.m_color[3] = color[3];
	return true;
}

bool getTexEnvIntegerState(const TexEnvStateStore &store, uint32_t unit, uint32_t pname,
	int32_t *value)
{
	if (unit >= kTexEnvMaxUnits || value == 0)
	{
		return false;
	}
	const TexEnvUnitState &state = store.m_units[unit];
	switch (pname)
	{
	case GL_TEXTURE_ENV_MODE:
		*value = (int32_t)state.m_mode;
		return true;
	case GL_COMBINE_RGB:
		*value = (int32_t)state.m_combineRgb;
		return true;
	case GL_COMBINE_ALPHA:
		*value = (int32_t)state.m_combineAlpha;
		return true;
	case GL_SRC0_RGB:
	case GL_SRC1_RGB:
	case GL_SRC2_RGB:
		*value = (int32_t)state.m_srcRgb[(pname == GL_SRC0_RGB) ? 0u
			: (pname == GL_SRC1_RGB) ? 1u : 2u];
		return true;
	case GL_SRC0_ALPHA:
	case GL_SRC1_ALPHA:
	case GL_SRC2_ALPHA:
		*value = (int32_t)state.m_srcAlpha[(pname == GL_SRC0_ALPHA) ? 0u
			: (pname == GL_SRC1_ALPHA) ? 1u : 2u];
		return true;
	case GL_OPERAND0_RGB:
	case GL_OPERAND1_RGB:
	case GL_OPERAND2_RGB:
		*value = (int32_t)state.m_operandRgb[(pname == GL_OPERAND0_RGB) ? 0u
			: (pname == GL_OPERAND1_RGB) ? 1u : 2u];
		return true;
	case GL_OPERAND0_ALPHA:
	case GL_OPERAND1_ALPHA:
	case GL_OPERAND2_ALPHA:
		*value = (int32_t)state.m_operandAlpha[(pname == GL_OPERAND0_ALPHA) ? 0u
			: (pname == GL_OPERAND1_ALPHA) ? 1u : 2u];
		return true;
	case GL_RGB_SCALE:
		*value = (int32_t)state.m_rgbScale;
		return true;
	case GL_ALPHA_SCALE:
		*value = (int32_t)state.m_alphaScale;
		return true;
	case GL_COORD_REPLACE_OES:
		*value = (int32_t)state.m_coordReplace;
		return true;
	default:
		return false;
	}
}

bool getTexEnvColorState(const TexEnvStateStore &store, uint32_t unit, float color[4])
{
	if (unit >= kTexEnvMaxUnits || color == 0)
	{
		return false;
	}
	const TexEnvUnitState &state = store.m_units[unit];
	color[0] = state.m_color[0];
	color[1] = state.m_color[1];
	color[2] = state.m_color[2];
	color[3] = state.m_color[3];
	return true;
}

namespace {

// GL enum -> VitaGL calc_funcs index (ffp_templates kCalcFuncs order).
uint32_t combineRgbFuncIndex(uint32_t glValue)
{
	switch (glValue)
	{
	case GL_MODULATE: return 0u;
	case GL_ADD_SIGNED: return 1u;
	case GL_INTERPOLATE: return 2u;
	case GL_ADD: return 3u;
	case GL_REPLACE: return 4u;
	case GL_SUBTRACT: return 5u;
	case GL_DOT3_RGB:
	case GL_DOT3_RGBA: return 6u;
	default: return 4u; // GL_REPLACE fallback
	}
}

// GL enum -> VitaGL operands index (kOperands: TEXTURE/CONSTANT/PRIMARY_COLOR/PREVIOUS).
uint32_t combineSrcIndex(uint32_t glValue)
{
	switch (glValue)
	{
	case GL_TEXTURE: return 0u;
	case GL_CONSTANT: return 1u;
	case GL_PRIMARY_COLOR: return 2u;
	case GL_PREVIOUS: return 3u;
	default: return 0u;
	}
}

// GL enum -> VitaGL op-modes index (kOpModes: SRC_COLOR/1-SRC_COLOR/SRC_ALPHA/1-SRC_ALPHA).
uint32_t combineOperandIndex(uint32_t glValue)
{
	switch (glValue)
	{
	case GL_SRC_COLOR: return 0u;
	case GL_ONE_MINUS_SRC_COLOR: return 1u;
	case GL_SRC_ALPHA: return 2u;
	case GL_ONE_MINUS_SRC_ALPHA: return 3u;
	default: return 0u;
	}
}

} // namespace

bool encodeTexEnvCombiner(const TexEnvUnitState &state, uint32_t *outRaw)
{
	if (outRaw == 0)
	{
		return false;
	}
	uint32_t raw = combineRgbFuncIndex(state.m_combineRgb) & 0x7u;
	raw |= (combineRgbFuncIndex(state.m_combineAlpha) & 0x7u) << 3;
	for (uint32_t i = 0; i < 3u; i++)
	{
		// combiner_state.raw layout (shared.h:572-590): per operand pair, 3-bit fields at
		// 6+8*i (rgb op mode), 8+8*i (alpha op mode), 10+8*i (rgb op), 12+8*i (alpha op).
		const uint32_t shift = 6u + i * 8u;
		raw |= (combineOperandIndex(state.m_operandRgb[i]) & 0x3u) << shift;
		raw |= (combineOperandIndex(state.m_operandAlpha[i]) & 0x3u) << (shift + 2u);
		raw |= (combineSrcIndex(state.m_srcRgb[i]) & 0x3u) << (shift + 4u);
		raw |= (combineSrcIndex(state.m_srcAlpha[i]) & 0x3u) << (shift + 6u);
	}
	*outRaw = raw;
	return true;
}

bool getTexEnvCombineScale(const TexEnvStateStore &store, uint32_t unit, float out[2])
{
	if (unit >= kTexEnvMaxUnits || out == 0)
	{
		return false;
	}
	const TexEnvUnitState &state = store.m_units[unit];
	out[0] = state.m_rgbScale != 0u ? (float)state.m_rgbScale : 1.0f;
	out[1] = state.m_alphaScale != 0u ? (float)state.m_alphaScale : 1.0f;
	return true;
}

bool setConstantVertexAttribute(VertexAttributeState *attributes, uint32_t attributeCount,
	uint32_t index, uint32_t components, const float *values)
{
	if (attributes == 0 || values == 0 || index >= attributeCount
		|| components < 1 || components > 4)
	{
		return false;
	}
	VertexAttributeState &attribute = attributes[index];
	attribute.m_usesFixedValue = 1;
	attribute.m_fixedValue[0] = 0.0f;
	attribute.m_fixedValue[1] = 0.0f;
	attribute.m_fixedValue[2] = 0.0f;
	attribute.m_fixedValue[3] = 0.0f;
	for (uint32_t i = 0; i < components; i++)
	{
		attribute.m_fixedValue[i] = values[i];
	}
	if (components < 4)
	{
		attribute.m_fixedValue[3] = 1.0f;
	}
	return true;
}

bool queryVertexAttribute(const VertexAttributeState &attribute, uint32_t pname,
	int32_t *integerOut, float *floatOut, const void **pointerOut)
{
	switch (pname)
	{
	case GL_VERTEX_ATTRIB_ARRAY_ENABLED:
		if (integerOut == 0)
		{
			return false;
		}
		*integerOut = attribute.m_enabled != 0 ? 1 : 0;
		return true;
	case GL_VERTEX_ATTRIB_ARRAY_SIZE:
		if (integerOut == 0)
		{
			return false;
		}
		*integerOut = (int32_t)attribute.m_size;
		return true;
	case GL_VERTEX_ATTRIB_ARRAY_STRIDE:
		if (integerOut == 0)
		{
			return false;
		}
		*integerOut = (int32_t)attribute.m_stride;
		return true;
	case GL_VERTEX_ATTRIB_ARRAY_TYPE:
		if (integerOut == 0)
		{
			return false;
		}
		*integerOut = (int32_t)attribute.m_type;
		return true;
	case GL_VERTEX_ATTRIB_ARRAY_NORMALIZED:
		if (integerOut == 0)
		{
			return false;
		}
		*integerOut = attribute.m_normalized != 0 ? 1 : 0;
		return true;
	case GL_VERTEX_ATTRIB_ARRAY_POINTER:
		if (pointerOut == 0)
		{
			return false;
		}
		*pointerOut = attribute.m_usesFixedValue != 0 ? 0 : attribute.m_clientPointer;
		return true;
	case GL_CURRENT_VERTEX_ATTRIB:
		if (floatOut == 0)
		{
			return false;
		}
		floatOut[0] = attribute.m_fixedValue[0];
		floatOut[1] = attribute.m_fixedValue[1];
		floatOut[2] = attribute.m_fixedValue[2];
		floatOut[3] = attribute.m_fixedValue[3];
		return true;
	default:
		return false;
	}
}

bool fillActiveAttribute(const ProgramReflection &reflection, uint32_t index,
	char *name, uint32_t nameCapacity, int32_t *size, uint32_t *glType, int32_t *length)
{
	if (index >= reflection.m_attributeCount || size == 0 || glType == 0)
	{
		return false;
	}
	const ReflectedAttribute &attribute = reflection.m_attributes[index];
	*size = 1;
	*glType = (uint32_t)attribute.m_type;
	copyName(name, nameCapacity, attribute.m_name, length);
	return true;
}

bool fillActiveUniform(const ProgramReflection &reflection, uint32_t index,
	char *name, uint32_t nameCapacity, int32_t *size, uint32_t *glType, int32_t *length)
{
	if (index >= reflection.m_uniformCount || size == 0 || glType == 0)
	{
		return false;
	}
	const ReflectedUniform &uniform = reflection.m_uniforms[index];
	if (uniform.m_isSampler != 0u)
	{
		// VitaGL compatibility: sampler uniforms report GL_SAMPLER_2D / GL_SAMPLER_CUBE, size 1.
		*size = 1;
		*glType = uniform.m_samplerCube != 0u ? GL_SAMPLER_CUBE : GL_SAMPLER_2D;
	}
	else
	{
		*size = (int32_t)uniform.m_arraySize;
		*glType = uniform.m_type;
	}
	copyName(name, nameCapacity, uniform.m_name, length);
	return true;
}

} // namespace sgxl
