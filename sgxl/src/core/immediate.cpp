#include "core/immediate.h"

#include <string.h>

#include "sgxl/enums.h"
#include "utils/dbg.h"
#include "utils/mem.h"

namespace sgxl {

void ClientArray::reset()
{
	m_enabled = 0;
	m_size = 0;
	m_type = 0;
	m_stride = 0;
	m_normalized = 0;
	m_pointer = 0;
	m_buffer = 0;
	m_bufferOffset = 0;
}

void ClientArrayState::reset()
{
	m_vertex.reset();
	m_color.reset();
	m_normal.reset();
	for (uint32_t i = 0; i < kMaxVertexTextureUnits; i++)
	{
		m_texCoord[i].reset();
	}
	m_clientActiveTextureUnit = 0;
}

// ---------------------------------------------------------------------------
// ImmediateBuffer
// ---------------------------------------------------------------------------

bool ImmediateBuffer::initialize(uint32_t initialCapacityBytes)
{
	// No init-time allocation: the implementation captures the initial capacity target
	// here and allocates the buffer on the first glBegin. Subsequent growth is on demand
	// from the internal CPU heap. 256 KiB is the default when no value is supplied.
	m_initialCapacityBytes = initialCapacityBytes != 0 ? initialCapacityBytes
		: (256u * 1024u);
	m_vertices = 0;
	m_capacity = 0;
	reset();
	// GL2/GL1 current vertex state is context state: initialise it once here, and see
	// reset() for why it must NOT be reset per glEnd/frame.
	resetCurrentState();
	return true;
}

bool ImmediateBuffer::ensureCapacity(uint32_t requiredVertices)
{
	if (requiredVertices <= m_capacity)
	{
		return true;
	}
	uint32_t newCapacity = m_capacity != 0 ? m_capacity * 2u : 1024u;
	while (newCapacity < requiredVertices)
	{
		newCapacity *= 2u;
	}
	const uint32_t newBytes = newCapacity * sizeof(ImmediateVertex);
	ImmediateVertex *grown = (ImmediateVertex *)mem::allocate(newBytes, 16);
	if (grown == 0)
	{
		SGXL_LOG_ERROR("sgxl::ImmediateBuffer: buffer grow failed (%u bytes)", newBytes);
		return false;
	}
	if (m_vertices != 0 && m_count != 0)
	{
		memcpy(grown, m_vertices, m_count * sizeof(ImmediateVertex));
	}
	if (m_vertices != 0)
	{
		mem::deallocate(m_vertices);
	}
	m_vertices = grown;
	m_capacity = newCapacity;
	return true;
}

void ImmediateBuffer::shutdown()
{
	if (m_vertices != 0)
	{
		mem::deallocate(m_vertices);
	}
	m_vertices = 0;
	m_capacity = 0;
	m_initialCapacityBytes = 0;
	m_count = 0;
	m_primitiveStart = 0;
	m_primitiveVertexCount = 0;
	m_mode = GL_TRIANGLES;
	m_active = 0;
	m_overflow = 0;
}

void ImmediateBuffer::reset()
{
	m_count = 0;
	m_primitiveStart = 0;
	m_primitiveVertexCount = 0;
	m_mode = GL_TRIANGLES;
	m_active = 0;
	m_overflow = 0;
	// IMPORTANT: do NOT reset the current colour/normal/texcoord here. This is called after
	// every batch flush and at every frame boundary, while the GL current vertex values are
	// context state that must persist across primitives (and frames). Initialisation happens
	// in initialize().
}

void ImmediateBuffer::resetCurrentState()
{
	m_currentColor[0] = 1.0f;
	m_currentColor[1] = 1.0f;
	m_currentColor[2] = 1.0f;
	m_currentColor[3] = 1.0f;
	m_currentNormal[0] = 0.0f;
	m_currentNormal[1] = 0.0f;
	m_currentNormal[2] = 1.0f;
	for (uint32_t i = 0; i < kMaxVertexTextureUnits; i++)
	{
		m_currentTexCoord[i][0] = 0.0f;
		m_currentTexCoord[i][1] = 0.0f;
	}
	m_normalSet = 0;
	m_texCoordSetMask = 0;
}

bool ImmediateBuffer::begin(uint32_t glMode)
{
	if (m_active)
	{
		return false;
	}
	if (m_vertices == 0 || m_capacity == 0)
	{
		// Allocate the initial buffer on first use. The initial size is rounded up to a
		// whole number of vertices and clamped to the immediate batch range: at least
		// 1024 vertices, at most the 8192-vertex batch chunk (8190 for triangles). The
		// buffer can still grow beyond that when one glBegin/glEnd sequence is larger
		// than a batch chunk.
		// AppendVertex is the only other growth site and cannot run while the buffer is
		// inactive, so without this begin() the first glBegin on a fresh context would
		// fail.
		const uint32_t initialBytes = m_initialCapacityBytes != 0 ? m_initialCapacityBytes
			: (256u * 1024u);
		uint32_t initialVertices = (initialBytes + (uint32_t)sizeof(ImmediateVertex) - 1u) /
			(uint32_t)sizeof(ImmediateVertex);
		if (initialVertices < 1024u)
		{
			initialVertices = 1024u;
		}
		if (initialVertices > 8192u)
		{
			initialVertices = 8192u;
		}
		if (!ensureCapacity(initialVertices))
		{
			return false;
		}
	}

	// Batching: append this primitive at the end of the current batch instead of clearing
	// the buffer. Context only calls begin() after it has flushed an incompatible pending
	// batch (different primitive mode or draw state), so m_count is either 0 or holds
	// completed primitives of the same batch. m_primitiveStart is where the new primitive's
	// vertices begin; end() records its vertex count and abortPrimitive() can roll it back.
	m_active = 1;
	m_mode = glMode;
	m_primitiveStart = m_count;
	m_primitiveVertexCount = 0;
	m_overflow = 0;
	// GL semantics: the current colour/normal/texcoord values are context state and PERSIST
	// across glBegin/glEnd (they are only initialised by the context/reset).
	return true;
}

bool ImmediateBuffer::appendVertex(float x, float y, float z, float w)
{
	if (!m_active || m_overflow)
	{
		return false;
	}
	if (m_count >= m_capacity && !ensureCapacity(m_count + 1u))
	{
		m_overflow = 1;
		return false;
	}

	ImmediateVertex &vertex = m_vertices[m_count++];
	vertex.m_position[0] = x;
	vertex.m_position[1] = y;
	vertex.m_position[2] = z;
	vertex.m_position[3] = w;
	vertex.m_color[0] = m_currentColor[0];
	vertex.m_color[1] = m_currentColor[1];
	vertex.m_color[2] = m_currentColor[2];
	vertex.m_color[3] = m_currentColor[3];
	vertex.m_normal[0] = m_currentNormal[0];
	vertex.m_normal[1] = m_currentNormal[1];
	vertex.m_normal[2] = m_currentNormal[2];
	for (uint32_t i = 0; i < kMaxVertexTextureUnits; i++)
	{
		vertex.m_texCoord[i][0] = m_currentTexCoord[i][0];
		vertex.m_texCoord[i][1] = m_currentTexCoord[i][1];
	}
	return true;
}

} // namespace sgxl
