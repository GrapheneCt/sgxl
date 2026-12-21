#include "core/program_uniforms.h"

#include <string.h>

#include "sgxl/enums.h"

namespace sgxl {

namespace {

const uint32_t kg_uniformBufferAlignment = 16;

void copyBounded(char *destination, uint32_t destinationSize, const char *source)
{
	if (destination == 0 || destinationSize == 0)
	{
		return;
	}
	uint32_t index = 0;
	if (source != 0)
	{
		while (source[index] != '\0' && index + 1 < destinationSize)
		{
			destination[index] = source[index];
			index++;
		}
	}
	destination[index] = '\0';
}

uint32_t glTypeFromParameterType(uint32_t parameterType, uint32_t componentCount)
{
	const bool isInteger = parameterType == kProgramParameterTypeU32
		|| parameterType == kProgramParameterTypeS32
		|| parameterType == kProgramParameterTypeU16
		|| parameterType == kProgramParameterTypeS16
		|| parameterType == kProgramParameterTypeU8
		|| parameterType == kProgramParameterTypeS8;
	if (isInteger)
	{
		switch (componentCount)
		{
		case 1:
			return GL_INT;
		case 2:
			return GL_INT_VEC2;
		case 3:
			return GL_INT_VEC3;
		default:
			return GL_INT_VEC4;
		}
	}
	switch (componentCount)
	{
	case 1:
		return GL_FLOAT;
	case 2:
		return GL_FLOAT_VEC2;
	case 3:
		return GL_FLOAT_VEC3;
	default:
		return GL_FLOAT_VEC4;
	}
}

uint32_t uniformComponentCount(uint32_t glType)
{
	switch (glType)
	{
	case GL_FLOAT:
	case GL_INT:
	case GL_BOOL:
		return 1;
	case GL_FLOAT_VEC2:
	case GL_INT_VEC2:
	case GL_BOOL_VEC2:
		return 2;
	case GL_FLOAT_VEC3:
	case GL_INT_VEC3:
	case GL_BOOL_VEC3:
		return 3;
	case GL_FLOAT_VEC4:
	case GL_INT_VEC4:
	case GL_BOOL_VEC4:
		return 4;
	default:
		return 0;
	}
}

uint32_t matrixDimension(uint32_t glType)
{
	switch (glType)
	{
	case GL_FLOAT_MAT2:
		return 2;
	case GL_FLOAT_MAT3:
		return 3;
	case GL_FLOAT_MAT4:
		return 4;
	default:
		return 0;
	}
}

// Byte size of one reflected uniform element (works for scalar/vector and for the GXP
// matrix representation as a vec4 array: caller passes the effective array size).
uint32_t uniformElementSize(const ReflectedUniform &slot)
{
	const uint32_t components = uniformComponentCount(slot.m_type);
	if (components != 0)
	{
		return components * 4;
	}
	const uint32_t dimension = matrixDimension(slot.m_type);
	if (dimension != 0)
	{
		return dimension * dimension * 4;
	}
	return slot.m_size != 0 ? slot.m_size : 4;
}

bool slotAcceptsFloatType(const ReflectedUniform &slot, uint32_t glType, uint32_t *outComponents)
{
	if (slot.m_type == glType)
	{
		*outComponents = uniformComponentCount(glType);
		return *outComponents != 0;
	}
	// A matrix may be exposed by the pipeline as its GXP representation: a vec4 array
	// whose number of elements equals the matrix dimension (one vec4 per column). This
	// keeps glUniformMatrix* working for Cg shaders without a GL-type hint in GXP.
	const uint32_t dimension = matrixDimension(glType);
	// GXP reflects matrices as an array of N vectors whose component count may be 3 (float3x3
	// -> vec3[3] in the parameter table, with a 16-byte row stride in the default uniform
	// buffer) or 4. Accept any vector array whose component count can hold a matrix row.
	const uint32_t slotComponents = uniformComponentCount(slot.m_type);
	if (dimension != 0 && slotComponents >= dimension && slotComponents <= 4u &&
		slot.m_arraySize >= dimension)
	{
		*outComponents = 0; // matrix path
		return true;
	}
	return false;
}

} // namespace

void convertCompiledReflection(const CompiledProgram &compiled,
	ProgramReflection *reflection, uint32_t *uniformLocationCursor, bool vertexStage)
{
	if (reflection == 0 || uniformLocationCursor == 0)
	{
		return;
	}

	const ReflectionMetadata &metadata = compiled.m_reflection;
	if (metadata.m_defaultUniformBufferSize > reflection->m_defaultUniformBufferSize)
	{
		reflection->m_defaultUniformBufferSize = metadata.m_defaultUniformBufferSize;
	}
	for (uint32_t i = 0; i < metadata.m_parameterCount; i++)
	{
		const ProgramParameter &parameter = metadata.m_parameters[i];
		if (parameter.m_name == 0)
		{
			continue;
		}
		if (parameter.m_category == kProgramParameterAttribute && vertexStage
			&& reflection->m_attributeCount < kMaxReflectedAttributes)
		{
			ReflectedAttribute &attribute = reflection->m_attributes[reflection->m_attributeCount];
			memset(&attribute, 0, sizeof(attribute));
			attribute.m_location = reflection->m_attributeCount;
			attribute.m_componentCount = parameter.m_componentCount;
			attribute.m_type = glTypeFromParameterType(parameter.m_type,
				parameter.m_componentCount);
			copyBounded(attribute.m_name, sizeof(attribute.m_name), parameter.m_name);
			reflection->m_attributeCount++;
		}
		else if ((parameter.m_category == kProgramParameterUniform
			|| parameter.m_category == kProgramParameterSampler)
			&& reflection->m_uniformCount < kMaxReflectedUniforms)
		{
			ReflectedUniform &uniform = reflection->m_uniforms[reflection->m_uniformCount];
			memset(&uniform, 0, sizeof(uniform));
			uniform.m_location = (int32_t)(*uniformLocationCursor);
			// An array (and a matrix reflected as a vec4 array, arraySize=4) occupies its full range
			// of consecutive uniform locations, so the location cursor advances by the full element
			// count. Advancing by only one would let the next uniform overlap that range, so
			// findUniformSlot() could match its location to the earlier array slot (a fragment
			// glUniform4f would then write into the vertex matrix). Host test:
			// tests/host/frontend_uniform_test.cpp case 3.
			uniform.m_arraySize = parameter.m_arraySize != 0 ? parameter.m_arraySize : 1u;
			(*uniformLocationCursor) += uniform.m_arraySize;
			uniform.m_componentCount = parameter.m_componentCount;
			uniform.m_type = parameter.m_category == kProgramParameterSampler
				? (parameter.m_componentCount > 1 ? GL_INT_VEC2 : GL_INT)
				: glTypeFromParameterType(parameter.m_type, parameter.m_componentCount);
			if (parameter.m_category == kProgramParameterSampler)
			{
				// The sampler's GL_INT value selects the GL texture unit; the GXP
				// resourceIndex identifies the program texture slot it feeds.
				uniform.m_isSampler = 1;
				uniform.m_samplerTextureIndex = parameter.m_resourceIndex;
				uniform.m_samplerCube = (parameter.m_flags &
					kProgramParameterFlagSamplerCube) != 0u ? 1u : 0u;
			}
			uniform.m_stage = vertexStage ? 0u : 1u;
			// GXP parameter resourceIndex is the word offset inside the stage's default
			// uniform buffer (libgxm defaultUniformBufferCount is in words).
			// Per-stage resource indices: vertex uniforms live at the start of the merged
			// shadow, fragment uniforms after the (aligned) vertex section. Both stages get
			// their own default-uniform-buffer base address at kick build time.
			uniform.m_offset = parameter.m_resourceIndex * 4;
			if (!vertexStage)
			{
				uniform.m_offset += reflection->m_vertexUniformBufferSize;
			}
			uniform.m_size = uniformElementSize(uniform) * uniform.m_arraySize;
			copyBounded(uniform.m_name, sizeof(uniform.m_name), parameter.m_name);
			reflection->m_uniformCount++;
		}
	}
	if (vertexStage)
	{
		uint32_t vertexEnd = 0;
		for (uint32_t i = 0; i < reflection->m_uniformCount; i++)
		{
			const uint32_t end = reflection->m_uniforms[i].m_offset
				+ reflection->m_uniforms[i].m_size;
			if (end > vertexEnd)
			{
				vertexEnd = end;
			}
		}
		const uint32_t alignment = reflection->m_uniformBufferAlignment != 0
			? reflection->m_uniformBufferAlignment : 16u;
		reflection->m_vertexUniformBufferSize =
			(vertexEnd + (alignment - 1u)) & ~(alignment - 1u);
	}
}

uint32_t getRequiredUniformBufferSize(const ProgramReflection &reflection)
{
	uint32_t required = reflection.m_defaultUniformBufferSize;
	for (uint32_t i = 0; i < reflection.m_uniformCount; i++)
	{
		const ReflectedUniform &uniform = reflection.m_uniforms[i];
		const uint32_t end = uniform.m_offset + uniform.m_size;
		if (end > required)
		{
			required = end;
		}
	}
	return (required + (kg_uniformBufferAlignment - 1u)) & ~(kg_uniformBufferAlignment - 1u);
}

void finalizeUniformLayout(ProgramReflection *reflection)
{
	if (reflection == 0)
	{
		return;
	}
	const uint32_t required = getRequiredUniformBufferSize(*reflection);
	if (required > reflection->m_defaultUniformBufferSize)
	{
		reflection->m_defaultUniformBufferSize = required;
	}
}

bool findUniformSlot(ProgramReflection *reflection, int32_t location,
	ReflectedUniform **outSlot, uint32_t *outElementIndex)
{
	if (reflection == 0 || location < 0)
	{
		return false;
	}
	for (uint32_t i = 0; i < reflection->m_uniformCount; i++)
	{
		ReflectedUniform &uniform = reflection->m_uniforms[i];
		if (location < uniform.m_location
			|| location >= uniform.m_location + (int32_t)uniform.m_arraySize)
		{
			continue;
		}
		if (outSlot != 0)
		{
			*outSlot = &uniform;
		}
		if (outElementIndex != 0)
		{
			*outElementIndex = (uint32_t)(location - uniform.m_location);
		}
		return true;
	}
	return false;
}

UniformApplyResult applyUniformFloat(ProgramObject *program, int32_t location,
	uint32_t glType, uint32_t componentCount, uint32_t count, const float *values)
{
	if (program == 0 || values == 0 || componentCount == 0 || count == 0)
	{
		return kUniformApplyInvalid;
	}
	if (location < 0)
	{
		return kUniformApplyInactive;
	}
	if (program->m_reflection == 0 || program->m_reflection->m_uniformCount == 0)
	{
		// No linked reflection or no reflected uniforms (unlinked program, empty reflection, or
		// uniforms optimized away): harmless no-op.
		return kUniformApplyInactive;
	}

	ReflectedUniform *slot = 0;
	uint32_t elementIndex = 0;
	if (!findUniformSlot(program->m_reflection, location, &slot, &elementIndex))
	{
		return kUniformApplyInvalid;
	}
	uint32_t acceptedComponents = 0;
	if (!slotAcceptsFloatType(*slot, glType, &acceptedComponents) || acceptedComponents == 0)
	{
		return kUniformApplyInvalid;
	}
	if (count > slot->m_arraySize - elementIndex)
	{
		return kUniformApplyInvalid;
	}
	if (program->m_uniformData == 0)
	{
		return kUniformApplyInvalid;
	}

	// GXP default-uniform layout: array elements are padded to 16 bytes for vec3 and to
	// 8 bytes for scalars (VitaGL vglSetUniformData: componentCount 3 -> align 16,
	// componentCount 1 -> align 8; vec2/vec4 stay packed). Arrays are padded here exactly
	// like the FFP matrix path; a tight 12-byte vec3 array would misplace every element after
	// [0] (e.g. SSAO kernel[64], FFP light arrays).
	const bool paddedArray = slot->m_arraySize > 1u &&
		(acceptedComponents == 1u || acceptedComponents == 3u);
	const uint32_t elementStride = paddedArray
		? (acceptedComponents == 1u ? 8u : 16u) : (acceptedComponents * 4u);
	const uint32_t destinationOffset = slot->m_offset + elementIndex * elementStride;
	const uint32_t bytes = paddedArray
		? ((count - 1u) * elementStride + acceptedComponents * 4u)
		: (acceptedComponents * 4u * count);
	if (destinationOffset + bytes > program->m_uniformDataSize)
	{
		return kUniformApplyInvalid;
	}
	if (paddedArray)
	{
		uint8_t *destination = program->m_uniformData + destinationOffset;
		for (uint32_t element = 0; element < count; element++)
		{
			uint8_t *elementDestination = destination + element * elementStride;
			memset(elementDestination, 0, elementStride);
			memcpy(elementDestination, values + element * acceptedComponents,
				acceptedComponents * 4u);
		}
	}
	else
	{
		memcpy(program->m_uniformData + destinationOffset, values, bytes);
	}
	program->m_uniformsDirty = 1;
	return kUniformApplyOk;
}

UniformApplyResult applyUniformInt(ProgramObject *program, int32_t location,
	uint32_t glType, uint32_t componentCount, uint32_t count, const int32_t *values)
{
	if (program == 0 || values == 0 || componentCount == 0 || count == 0)
	{
		return kUniformApplyInvalid;
	}
	if (location < 0)
	{
		return kUniformApplyInactive;
	}
	if (program->m_reflection == 0 || program->m_reflection->m_uniformCount == 0)
	{
		return kUniformApplyInactive;
	}

	ReflectedUniform *slot = 0;
	uint32_t elementIndex = 0;
	if (!findUniformSlot(program->m_reflection, location, &slot, &elementIndex))
	{
		return kUniformApplyInvalid;
	}
	const bool samplerSlot = slot->m_isSampler != 0u;
	if (slot->m_type != glType)
	{
		// GL allows glUniform1i to set sampler uniforms (the value is the texture unit).
		if (!(glType == GL_INT && samplerSlot))
		{
			return kUniformApplyInvalid;
		}
	}
	if (count > slot->m_arraySize - elementIndex)
	{
		return kUniformApplyInvalid;
	}

	const uint32_t destinationOffset = slot->m_offset
		+ elementIndex * (componentCount * 4);
	const uint32_t bytes = componentCount * 4 * count;
	const bool hasStorage = program->m_uniformData != 0
		&& destinationOffset + bytes <= program->m_uniformDataSize;
	if (!hasStorage && !samplerSlot)
	{
		return kUniformApplyInvalid;
	}
	if (samplerSlot && values != 0 && count >= 1u && slot->m_samplerTextureIndex < 16u)
	{
		// glUniform1i(sampler, unit): remember the selected GL texture unit for the draw
		// path (program texture index -> GL unit), per program.
		int32_t unit = values[0];
		if (unit < 0) { unit = 0; }
		int32_t *overrideTable = slot->m_stage == 0u
			? program->m_vertexSamplerUnitOverride : program->m_samplerUnitOverride;
		overrideTable[slot->m_samplerTextureIndex] = unit;
	}
	if (hasStorage)
	{
		memcpy(program->m_uniformData + destinationOffset, values, bytes);
		program->m_uniformsDirty = 1;
	}
	return kUniformApplyOk;
}

UniformApplyResult applyUniformMatrix(ProgramObject *program, int32_t location,
	uint32_t glType, uint32_t dimension, uint32_t count, const float *values,
	uint8_t transpose)
{
	if (program == 0 || values == 0 || dimension < 2 || dimension > 4 || count == 0)
	{
		return kUniformApplyInvalid;
	}
	if (location < 0)
	{
		return kUniformApplyInactive;
	}
	if (program->m_reflection == 0 || program->m_reflection->m_uniformCount == 0)
	{
		return kUniformApplyInactive;
	}

	ReflectedUniform *slot = 0;
	uint32_t elementIndex = 0;
	if (!findUniformSlot(program->m_reflection, location, &slot, &elementIndex))
	{
		return kUniformApplyInvalid;
	}

	// Accept either the explicit matrix GL type or the GXP vector-array representation
	// (float3x3 commonly reflects as vec3[3] with a 16-byte row stride, float4x4 as vec4[4]).
	uint32_t storageColumns = 0;
	bool paddedVec4Rows = false;
	if (slot->m_type == glType)
	{
		storageColumns = dimension;
	}
	else
	{
		const uint32_t slotComponents = uniformComponentCount(slot->m_type);
		if (slotComponents < dimension || slotComponents > 4u ||
			slot->m_arraySize < dimension)
		{
			return kUniformApplyInvalid;
		}
		storageColumns = dimension;
		paddedVec4Rows = true;
	}

	if (count > slot->m_arraySize - elementIndex)
	{
		return kUniformApplyInvalid;
	}
	if (program->m_uniformData == 0)
	{
		return kUniformApplyInvalid;
	}

	// GXP stores matrix rows at a 16-byte stride: float3x3 occupies 3 x vec4 = 48 bytes even
	// though its parameter table reports vec3[3] / 36 bytes. GL callers pass the standard 9
	// column-major floats, so each column is expanded into a 4-float row (4th component 0).
	// This matches the FFP normal-matrix upload (context_draw.cpp) and VitaGL's
	// glUniformMatrix*vf padding.
	const uint32_t sourceFloats = storageColumns * storageColumns;
	const uint32_t destinationFloats = storageColumns * (paddedVec4Rows ? 4u : storageColumns);
	const uint32_t destinationOffset = slot->m_offset
		+ elementIndex * (destinationFloats * 4u);
	if (destinationOffset + destinationFloats * 4u * count > program->m_uniformDataSize)
	{
		return kUniformApplyInvalid;
	}

	float *destination = (float *)(program->m_uniformData + destinationOffset);
	if (!paddedVec4Rows)
	{
		if (transpose == 0)
		{
			memcpy(destination, values, destinationFloats * 4u * count);
		}
		else
		{
			for (uint32_t matrix = 0; matrix < count; matrix++)
			{
				const float *source = values + matrix * sourceFloats;
				float *target = destination + matrix * destinationFloats;
				for (uint32_t column = 0; column < storageColumns; column++)
				{
					for (uint32_t row = 0; row < storageColumns; row++)
					{
						target[column * storageColumns + row] =
							source[row * storageColumns + column];
					}
				}
			}
		}
	}
	else
	{
		for (uint32_t matrix = 0; matrix < count; matrix++)
		{
			const float *source = values + matrix * sourceFloats;
			float *target = destination + matrix * destinationFloats;
			for (uint32_t column = 0; column < storageColumns; column++)
			{
				// Copy the real rows and zero only the padding rows beyond the matrix
				// dimension. For mat4 (dimension 4) row 3 is real data; zeroing it would
				// wipe the perspective -1 / w row and clip all scene geometry.
				for (uint32_t row = 0; row < 4u; row++)
				{
					target[column * 4u + row] = row < storageColumns
						? (transpose != 0 ? source[row * storageColumns + column]
							: source[column * storageColumns + row])
						: 0.0f;
				}
			}
		}
	}
	program->m_uniformsDirty = 1;
	return kUniformApplyOk;
}

} // namespace sgxl
