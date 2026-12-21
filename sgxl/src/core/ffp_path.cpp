#include "core/ffp_path.h"

#include <string.h>

#include "core/program_uniforms.h"
#include "core/state.h"
#include "sgxl/enums.h"

namespace sgxl {

namespace {

const char *const kg_ffpPositionNames[] = { "Nposition", "aPosition" };
const char *const kg_ffpColorNames[] = { "Pcolor", "aColor" };
const char *const kg_ffpTexCoord0Names[] = { "Otexcoord0" };
// GL1 lighting stage 2: normal stream + constant material attributes.
const char *const kg_ffpNormalNames[] = { "Tnormals" };
const char *const kg_ffpDiffuseNames[] = { "Qdiff" };
const char *const kg_ffpSpecularNames[] = { "Rspec" };
const char *const kg_ffpEmissionNames[] = { "Semission" };
const char *const kg_ffpTexCoord1Names[] = { "Utexcoord1" };
const char *const kg_ffpTexCoord2Names[] = { "Vtexcoord2" };
bool nameEquals(const char *left, const char *right)
{
	return left != 0 && right != 0 && strcmp(left, right) == 0;
}

bool nameInList(const char *name, const char *const *names, uint32_t count)
{
	for (uint32_t i = 0; i < count; i++)
	{
		if (nameEquals(name, names[i]))
		{
			return true;
		}
	}
	return false;
}

uint32_t uniformComponents(uint32_t glType)
{
	switch (glType)
	{
	case GL_FLOAT:
		return 1;
	case GL_FLOAT_VEC2:
		return 2;
	case GL_FLOAT_VEC3:
		return 3;
	case GL_FLOAT_VEC4:
		return 4;
	// Matrix uniforms are packed as one vec4 per row (float3x3 -> 3 x vec4 = 12 floats,
	// float4x4 -> 4 x vec4 = 16). Each matrix type reports 4 components per row so the
	// capacity check counts that padded size.
	case GL_FLOAT_MAT2:
		return 4;
	case GL_FLOAT_MAT3:
		return 4;
	case GL_FLOAT_MAT4:
		return 4;
	default:
		return 0;
	}
}

uint32_t uniformTotalFloats(const ReflectedUniform &uniform)
{
	uint32_t components = uniformComponents(uniform.m_type);
	if (components == 0)
	{
		return 0;
	}
	return components * uniform.m_arraySize;
}

} // namespace

FfpProgramCache::FfpProgramCache() :
	m_entries(0),
	m_count(0),
	m_capacity(0),
	m_buildCount(0),
	m_initialized(0)
{
	memset(&m_config, 0, sizeof(m_config));
}

FfpProgramCache::~FfpProgramCache()
{
	shutdown();
}

bool FfpProgramCache::initialize(const FfpProgramCacheConfig &config)
{
	if (m_initialized != 0)
	{
		shutdown();
	}
	if (config.m_backend == 0 || config.m_mask == 0 || config.m_compile == 0
		|| config.m_allocate == 0 || config.m_free == 0 || config.m_capacity == 0)
	{
		return false;
	}
	m_config = config;
	m_capacity = config.m_capacity;
	m_entries = (FfpProgramEntry *)config.m_allocate(config.m_allocatorUserData,
		sizeof(FfpProgramEntry) * m_capacity, 8);
	if (m_entries == 0)
	{
		m_capacity = 0;
		return false;
	}
	memset(m_entries, 0, sizeof(FfpProgramEntry) * m_capacity);
	m_count = 0;
	m_buildCount = 0;
	m_initialized = 1;
	return true;
}

void FfpProgramCache::shutdown()
{
	if (m_initialized != 0)
	{
		releaseAll();
	}
	if (m_entries != 0 && m_config.m_free != 0)
	{
		m_config.m_free(m_config.m_allocatorUserData, m_entries);
	}
	m_entries = 0;
	m_count = 0;
	m_capacity = 0;
	m_buildCount = 0;
	m_initialized = 0;
}

bool FfpProgramCache::isInitialized() const
{
	return m_initialized != 0;
}

uint32_t FfpProgramCache::getProgramCount() const
{
	return m_count;
}

uint32_t FfpProgramCache::getBuildCount() const
{
	return m_buildCount;
}

void FfpProgramCache::releaseEntry(FfpProgramEntry *entry)
{
	if (entry == 0 || entry->m_valid == 0)
	{
		return;
	}
	if (m_config.m_backend != 0 && entry->m_backendProgram != 0)
	{
		m_config.m_backend->destroyProgram(entry->m_backendProgram);
	}
	if (m_config.m_releaseCompiled != 0)
	{
		m_config.m_releaseCompiled(m_config.m_userData, entry->m_vertex);
		m_config.m_releaseCompiled(m_config.m_userData, entry->m_fragment);
	}
	if (entry->m_uniformData != 0 && m_config.m_free != 0)
	{
		m_config.m_free(m_config.m_allocatorUserData, entry->m_uniformData);
	}
	memset(entry, 0, sizeof(*entry));
}

void FfpProgramCache::releaseAll()
{
	for (uint32_t i = 0; i < m_count; i++)
	{
		releaseEntry(&m_entries[i]);
	}
	m_count = 0;
}

FfpProgramEntry *FfpProgramCache::findByKey(const FfpProgramKey &key) const
{
	for (uint32_t i = 0; i < m_count; i++)
	{
		if (ffpProgramKeysEqual(m_entries[i].m_key, key))
		{
			return &m_entries[i];
		}
	}
	return 0;
}

FfpProgramEntry *FfpProgramCache::acquire(const FfpState &state)
{
	if (m_initialized == 0 || m_entries == 0 || m_config.m_backend == 0)
	{
		return 0;
	}

	FfpProgramKey key;
	memset(&key, 0, sizeof(key));
	if (!m_config.m_mask(m_config.m_userData, state, &key))
	{
		return 0;
	}

	FfpProgramEntry *existing = findByKey(key);
	if (existing != 0)
	{
		return existing;
	}
	if (m_count >= m_capacity)
	{
		// Fixed-size cache like VitaGL's FFP program table: evict the oldest entry.
		releaseEntry(&m_entries[0]);
		for (uint32_t i = 1; i < m_count; i++)
		{
			m_entries[i - 1] = m_entries[i];
		}
		m_count--;
	}

	FfpProgramEntry *entry = &m_entries[m_count];
	memset(entry, 0, sizeof(*entry));
	entry->m_key = key;
	entry->m_state = state;
	if (!m_config.m_compile(m_config.m_userData, state, key, &entry->m_reflection,
		&entry->m_vertex, &entry->m_fragment))
	{
		memset(entry, 0, sizeof(*entry));
		return 0;
	}

	finalizeUniformLayout(&entry->m_reflection);
	entry->m_uniformDataSize = entry->m_reflection.m_defaultUniformBufferSize;
	if (entry->m_uniformDataSize != 0)
	{
		entry->m_uniformData = (uint8_t *)m_config.m_allocate(m_config.m_allocatorUserData,
			entry->m_uniformDataSize, 8);
		if (entry->m_uniformData == 0)
		{
			m_config.m_releaseCompiled(m_config.m_userData, entry->m_vertex);
			m_config.m_releaseCompiled(m_config.m_userData, entry->m_fragment);
			memset(entry, 0, sizeof(*entry));
			return 0;
		}
		memset(entry->m_uniformData, 0, entry->m_uniformDataSize);
	}

	ProgramDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_vertexBinary = entry->m_vertex.m_binary.m_data;
	desc.m_vertexBinarySize = entry->m_vertex.m_binary.m_size;
	desc.m_fragmentBinary = entry->m_fragment.m_binary.m_data;
	desc.m_fragmentBinarySize = entry->m_fragment.m_binary.m_size;
	desc.m_debugName = "sgxl-ffp";
	desc.m_flags = 0;
	desc.m_fragmentUniformOffset = entry->m_reflection.m_vertexUniformBufferSize;
	entry->m_backendProgram = m_config.m_backend->createProgram(desc);
	if (entry->m_backendProgram == 0)
	{
		m_config.m_releaseCompiled(m_config.m_userData, entry->m_vertex);
		m_config.m_releaseCompiled(m_config.m_userData, entry->m_fragment);
		if (entry->m_uniformData != 0)
		{
			m_config.m_free(m_config.m_allocatorUserData, entry->m_uniformData);
		}
		memset(entry, 0, sizeof(*entry));
		return 0;
	}

	entry->m_valid = 1;
	m_count++;
	m_buildCount++;
	return entry;
}

uint32_t buildFfpAttributes(const ProgramReflection &reflection,
	const FfpVertexStream &stream, VertexAttributeDesc *attributes, uint32_t capacity)
{
	if (attributes == 0 || capacity == 0)
	{
		return 0;
	}
	uint32_t count = 0;
	for (uint32_t i = 0; i < reflection.m_attributeCount && count < capacity; i++)
	{
		const ReflectedAttribute &attribute = reflection.m_attributes[i];
		VertexAttributeDesc description;
		memset(&description, 0, sizeof(description));
		description.m_registerIndex = attribute.m_location;
		description.m_buffer = 0;
		description.m_divisor = 0;
		description.m_normalized = 0;

		if (nameInList(attribute.m_name, kg_ffpPositionNames, 2))
		{
			if (stream.m_position == 0)
			{
				continue;
			}
			description.m_clientPointer = stream.m_position;
			description.m_stride = stream.m_positionStride;
			description.m_size = stream.m_positionSize;
			description.m_type = stream.m_positionType;
		}
		else if (nameInList(attribute.m_name, kg_ffpColorNames, 2))
		{
			// With GL1 lighting the Pcolor input carries the material ambient colour; it is a
			// constant (stride 0) when no per-vertex colour stream is supplied.
			if (stream.m_color != 0)
			{
				description.m_clientPointer = stream.m_color;
				description.m_stride = stream.m_colorStride;
				description.m_size = stream.m_colorSize;
				description.m_type = stream.m_colorType;
			}
			else if (stream.m_lighting != 0 && stream.m_lighting->m_ambient != 0)
			{
				description.m_clientPointer = stream.m_lighting->m_ambient;
				description.m_stride = stream.m_lighting->m_stride;
				description.m_size = 4;
				description.m_type = GL_FLOAT;
			}
			else
			{
				continue;
			}
		}
		else if (nameInList(attribute.m_name, kg_ffpNormalNames, 1))
		{
			if (stream.m_normal == 0)
			{
				continue;
			}
			description.m_clientPointer = stream.m_normal;
			description.m_stride = stream.m_normalStride;
			description.m_size = stream.m_normalSize;
			description.m_type = stream.m_normalType;
		}
		else if (nameInList(attribute.m_name, kg_ffpDiffuseNames, 1) ||
			nameInList(attribute.m_name, kg_ffpSpecularNames, 1) ||
			nameInList(attribute.m_name, kg_ffpEmissionNames, 1))
		{
			if (stream.m_lighting == 0)
			{
				continue;
			}
			const void *constant = nameInList(attribute.m_name, kg_ffpDiffuseNames, 1)
				? stream.m_lighting->m_diffuse
				: (nameInList(attribute.m_name, kg_ffpSpecularNames, 1)
					? stream.m_lighting->m_specular : stream.m_lighting->m_emission);
			if (constant == 0)
			{
				continue;
			}
			description.m_clientPointer = constant;
			description.m_stride = stream.m_lighting->m_stride;
			description.m_size = 4;
			description.m_type = GL_FLOAT;
		}
		else if (nameInList(attribute.m_name, kg_ffpTexCoord0Names, 1))
		{
			if (stream.m_texCoord[0] == 0)
			{
				continue;
			}
			description.m_clientPointer = stream.m_texCoord[0];
			description.m_stride = stream.m_texCoordStride[0];
			description.m_size = stream.m_texCoordSize[0];
			description.m_type = stream.m_texCoordType[0];
		}
		else if (nameInList(attribute.m_name, kg_ffpTexCoord1Names, 1))
		{
			if (stream.m_texCoord[1] == 0)
			{
				continue;
			}
			description.m_clientPointer = stream.m_texCoord[1];
			description.m_stride = stream.m_texCoordStride[1];
			description.m_size = stream.m_texCoordSize[1];
			description.m_type = stream.m_texCoordType[1];
		}
		else if (nameInList(attribute.m_name, kg_ffpTexCoord2Names, 1))
		{
			if (stream.m_texCoord[2] == 0)
			{
				continue;
			}
			description.m_clientPointer = stream.m_texCoord[2];
			description.m_stride = stream.m_texCoordStride[2];
			description.m_size = stream.m_texCoordSize[2];
			description.m_type = stream.m_texCoordType[2];
		}
		else
		{
			// Attributes not produced by the GL1 path (lighting/fog/etc.) stay unbound.
			continue;
		}
		attributes[count] = description;
		count++;
	}
	return count;
}

uint32_t buildFfpClearVertices(const float color[4], float depthNdc,
	FfpClearVertex *vertices, uint32_t capacity)
{
	if (color == 0 || vertices == 0 || capacity < 3)
	{
		return 0;
	}
	// One oversized triangle covering the whole viewport in NDC (same trick as VitaGL's
	// full-screen clear draws); w = 1 with an identity MVP keeps positions in NDC.
	static const float positions[3][2] =
	{
		{ -1.0f, -1.0f },
		{  3.0f, -1.0f },
		{ -1.0f,  3.0f }
	};
	for (uint32_t i = 0; i < 3; i++)
	{
		memset(&vertices[i], 0, sizeof(vertices[i]));
		vertices[i].m_position[0] = positions[i][0];
		vertices[i].m_position[1] = positions[i][1];
		vertices[i].m_position[2] = depthNdc;
		vertices[i].m_position[3] = 1.0f;
		vertices[i].m_color[0] = color[0];
		vertices[i].m_color[1] = color[1];
		vertices[i].m_color[2] = color[2];
		vertices[i].m_color[3] = color[3];
	}
	return 3;
}

void applyFfpClearState(StateCache *state, FfpSavedDrawState *saved)
{
	if (state == 0 || saved == 0)
	{
		return;
	}
	saved->m_state = *state;
	saved->m_valid = 1;
	state->setCapability(kCapabilityCullFace, false);
	state->setCapability(kCapabilityDepthTest, false);
	state->setCapability(kCapabilityBlend, false);
	state->setCapability(kCapabilityScissorTest, false);
	state->getDepth().m_writeEnabled = 0;
	// The clear draw must be emitted through the normal dirty-block path, and the
	// restored user state afterwards must be re-sent as well.
	state->markAllDirty();
}

void restoreFfpState(StateCache *state, const FfpSavedDrawState &saved)
{
	if (state == 0 || saved.m_valid == 0)
	{
		return;
	}
	*state = saved.m_state;
	state->markAllDirty();
}

bool writeFfpUniformFloats(const ProgramReflection &reflection, uint8_t *uniformData,
	uint32_t uniformDataSize, const char *name, const float *values,
	uint32_t valueCount)
{
	if (uniformData == 0 || values == 0 || name == 0)
	{
		return false;
	}
	for (uint32_t i = 0; i < reflection.m_uniformCount; i++)
	{
		const ReflectedUniform &uniform = reflection.m_uniforms[i];
		if (!nameEquals(uniform.m_name, name))
		{
			continue;
		}
		const uint32_t capacity = uniformTotalFloats(uniform);
		if (capacity == 0 || valueCount > capacity)
		{
			return false;
		}
		// GXP pads vec3 array elements to 16 bytes and scalar elements to 8 bytes (see
		// VitaGL vglSetUniformData). The FFP light arrays (e.g. Elights_attenuations[8]) are
		// vec3 arrays, so each element is written to its padded slot here.
		const uint32_t components = uniformComponents(uniform.m_type);
		const bool paddedArray = uniform.m_arraySize > 1u &&
			(components == 1u || components == 3u);
		if (paddedArray && components != 0u)
		{
			const uint32_t elementCount = valueCount / components;
			const uint32_t elementStride = components == 1u ? 8u : 16u;
			const uint32_t endOffset = uniform.m_offset +
				(elementCount > 0u ? (elementCount - 1u) * elementStride : 0u) + components * 4u;
			if (elementCount == 0u || valueCount != elementCount * components ||
				endOffset > uniformDataSize)
			{
				return false;
			}
			uint8_t *destination = uniformData + uniform.m_offset;
			for (uint32_t element = 0; element < elementCount; element++)
			{
				uint8_t *elementDestination = destination + element * elementStride;
				memset(elementDestination, 0, elementStride);
				memcpy(elementDestination, values + element * components, components * 4u);
			}
			return true;
		}
		if (uniform.m_offset + valueCount * 4 > uniformDataSize)
		{
			return false;
		}
		memcpy(uniformData + uniform.m_offset, values, valueCount * 4);
		return true;
	}
	return false;
}

} // namespace sgxl
