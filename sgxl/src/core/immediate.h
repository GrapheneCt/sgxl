#ifndef SGXL_CORE_IMMEDIATE_H
#define SGXL_CORE_IMMEDIATE_H

#include "backend/backend_api.h"
#include "utils/common_types.h"
#include "sgxl/enums.h"

// GL1 fixed-function input plumbing:
//
//  * ClientArrayState - the glVertexPointer/glColorPointer/glNormalPointer/
//    glTexCoordPointer array pointers and glEnableClientState/glDisableClientState
//    masks, including the client active texture unit.
//  * ImmediateBuffer - the glBegin/glEnd vertex accumulator. Vertices are written in a
//    canonical interleaved format into a lazily allocated buffer that grows on demand
//    from the internal CPU heap. Its initial capacity comes from
//    SgxlOptions.immediate_buffer_initial_size (mapped from VitaGL's vglInit argument),
//    and the completed batch is handed to the backend as an FfpDrawDesc when the owning
//    Context flushes it.
//
// Both only *collect* data. Selecting/generating the actual FFP shader program and
// converting the descriptor to hardware state happens behind IBackend::drawFfp.

namespace sgxl {

struct ClientArray
{
	uint32_t m_enabled;
	uint32_t m_size;
	uint32_t m_type;
	uint32_t m_stride;
	uint32_t m_normalized;
	const void *m_pointer;
	// Raw GL1 client arrays may come from a bound GL_ARRAY_BUFFER (VBO). The front end
	// records the buffer handle + byte offset here and resolves the CPU shadow pointer at
	// draw time (needed by the FFP client-array paths, which read CPU data).
	uint32_t m_buffer;
	uint32_t m_bufferOffset;

	void reset();
};

// Bits returned by ClientArrayState::getEnabledMask().
enum ClientArrayBit
{
	kClientArrayVertex = 1u << 0,
	kClientArrayColor = 1u << 1,
	kClientArrayNormal = 1u << 2,
	kClientArrayTexCoord0 = 1u << 3,
	kClientArrayTexCoord1 = 1u << 4,
	kClientArrayTexCoord2 = 1u << 5
};

class ClientArrayState
{
public:

	void reset();

	void enableArray(uint32_t glArrayCapability, bool enable)
	{
		ClientArray *array = 0;
		switch (glArrayCapability)
		{
		case GL_VERTEX_ARRAY: array = &m_vertex; break;
		case GL_COLOR_ARRAY: array = &m_color; break;
		case GL_NORMAL_ARRAY: array = &m_normal; break;
		case GL_TEXTURE_COORD_ARRAY: array = &m_texCoord[m_clientActiveTextureUnit]; break;
		default: return;
		}
		array->m_enabled = enable ? 1u : 0u;
	}
	bool isArrayEnabled(uint32_t glArrayCapability) const
	{
		switch (glArrayCapability)
		{
		case GL_VERTEX_ARRAY: return m_vertex.m_enabled != 0;
		case GL_COLOR_ARRAY: return m_color.m_enabled != 0;
		case GL_NORMAL_ARRAY: return m_normal.m_enabled != 0;
		case GL_TEXTURE_COORD_ARRAY: return m_texCoord[m_clientActiveTextureUnit].m_enabled != 0;
		default: return false;
		}
	}

	void setVertexPointer(int32_t size, uint32_t type, int32_t stride, const void *pointer,
		uint32_t buffer = 0u, uint32_t bufferOffset = 0u)
	{
		m_vertex.m_size = (uint32_t)size; m_vertex.m_type = type;
		m_vertex.m_stride = (uint32_t)stride; m_vertex.m_pointer = pointer;
		m_vertex.m_buffer = buffer; m_vertex.m_bufferOffset = bufferOffset;
	}
	void setColorPointer(int32_t size, uint32_t type, int32_t stride, const void *pointer,
		uint32_t buffer = 0u, uint32_t bufferOffset = 0u)
	{
		m_color.m_size = (uint32_t)size; m_color.m_type = type;
		m_color.m_stride = (uint32_t)stride; m_color.m_pointer = pointer;
		m_color.m_buffer = buffer; m_color.m_bufferOffset = bufferOffset;
	}
	void setNormalPointer(uint32_t type, int32_t stride, const void *pointer,
		uint32_t buffer = 0u, uint32_t bufferOffset = 0u)
	{
		m_normal.m_size = 3; m_normal.m_type = type;
		m_normal.m_stride = (uint32_t)stride; m_normal.m_pointer = pointer;
		m_normal.m_buffer = buffer; m_normal.m_bufferOffset = bufferOffset;
	}
	void setTexCoordPointer(int32_t size, uint32_t type, int32_t stride, const void *pointer,
		uint32_t buffer = 0u, uint32_t bufferOffset = 0u)
	{
		ClientArray &array = m_texCoord[m_clientActiveTextureUnit];
		array.m_size = (uint32_t)size; array.m_type = type;
		array.m_stride = (uint32_t)stride; array.m_pointer = pointer;
		array.m_buffer = buffer; array.m_bufferOffset = bufferOffset;
	}
	void setInterleavedArrays(uint32_t glFormat, int32_t stride, const void *pointer)
	{
		SGXL_UNUSED(glFormat); SGXL_UNUSED(stride); SGXL_UNUSED(pointer);
	}

	void setClientActiveTexture(uint32_t glTextureUnit)
	{
		if (glTextureUnit < GL_TEXTURE0 || glTextureUnit >= GL_TEXTURE0 + kMaxVertexTextureUnits)
		{
			return;
		}
		m_clientActiveTextureUnit = glTextureUnit - GL_TEXTURE0;
	}
	uint32_t getClientActiveTexture() const { return m_clientActiveTextureUnit; }

	void setClientActiveTextureUnit(uint32_t unit)
	{
		if (unit >= kMaxVertexTextureUnits) { return; }
		m_clientActiveTextureUnit = unit;
	}
	uint32_t getClientActiveTextureUnit() const { return m_clientActiveTextureUnit; }

	const ClientArray &getVertexArray() const { return m_vertex; }
	const ClientArray &getColorArray() const { return m_color; }
	const ClientArray &getNormalArray() const { return m_normal; }
	const ClientArray &getTexCoordArray(uint32_t unit) const
	{
		return m_texCoord[unit < kMaxVertexTextureUnits ? unit : 0];
	}

	uint32_t getEnabledMask() const
	{
		uint32_t mask = 0;
		if (m_vertex.m_enabled) { mask |= kClientArrayVertex; }
		if (m_color.m_enabled) { mask |= kClientArrayColor; }
		if (m_normal.m_enabled) { mask |= kClientArrayNormal; }
		if (m_texCoord[0].m_enabled) { mask |= kClientArrayTexCoord0; }
		if (m_texCoord[1].m_enabled) { mask |= kClientArrayTexCoord1; }
		if (m_texCoord[2].m_enabled) { mask |= kClientArrayTexCoord2; }
		return mask;
	}

	// Resolves the stride/size of an array; dense arrays (stride == 0) get the natural
	// stride. Returns 0 when the type/size cannot be used.
	static uint32_t resolveStride(const ClientArray &array)
	{
		if (array.m_stride != 0) { return array.m_stride; }
		const uint32_t elementSize = typeSize(array.m_type);
		if (elementSize == 0) { return 0; }
		return array.m_size * elementSize;
	}
	static uint32_t typeSize(uint32_t glType)
	{
		switch (glType)
		{
		case GL_BYTE: case GL_UNSIGNED_BYTE: return 1;
		case GL_SHORT: case GL_UNSIGNED_SHORT: case GL_HALF_FLOAT_OES: return 2;
		case GL_FLOAT: case GL_FIXED: case GL_UNSIGNED_INT: case GL_INT: return 4;
		case GL_DOUBLE: return 8;
		default: return 0;
		}
	}

private:

	ClientArray m_vertex;
	ClientArray m_color;
	ClientArray m_normal;
	ClientArray m_texCoord[kMaxVertexTextureUnits];
	uint32_t m_clientActiveTextureUnit;
};

// Canonical interleaved immediate-mode vertex. Kept at 16-byte alignment-friendly size
// so the backend can consume it with simple strided loads; the FFP layer may also feed
// it to a vertex unpacker.
struct ImmediateVertex
{
	float m_position[4];
	float m_color[4];
	float m_normal[3];
	float m_texCoord[kMaxVertexTextureUnits][2];
};

class ImmediateBuffer
{
public:

	static const uint32_t kImmediateMaxTextureUnits = kMaxVertexTextureUnits;

	bool initialize(uint32_t initialCapacityBytes);
	void shutdown();

	void reset();
	void beginFrame()
	{
		if (!m_active) { reset(); }
	}

	// glBegin/glEnd. A primitive is appended at the end of the current batch; the batch is
	// only cleared by reset()/beginFrame()/Context flush. begin() returns false when
	// another begin is active or the buffer cannot grow (GL_OUT_OF_MEMORY).
	bool begin(uint32_t glMode);
	bool isActive() const { return m_active != 0; }
	uint32_t getMode() const { return m_mode; }
	void end()
	{
		if (m_active)
		{
			m_primitiveVertexCount = m_count - m_primitiveStart;
			m_active = 0;
		}
	}
	// Drops the primitive currently being built (if any) and keeps the completed prefix.
	void abortPrimitive()
	{
		m_active = 0;
		if (m_count > m_primitiveStart)
		{
			m_count = m_primitiveStart;
		}
		m_primitiveVertexCount = 0;
		m_overflow = 0;
	}

	// Current values applied to the following glVertex* calls (GL semantics).
	void setColor(float r, float g, float b, float a)
	{
		m_currentColor[0] = r; m_currentColor[1] = g;
		m_currentColor[2] = b; m_currentColor[3] = a;
	}
	void setNormal(float x, float y, float z)
	{
		m_currentNormal[0] = x; m_currentNormal[1] = y; m_currentNormal[2] = z;
		m_normalSet = 1;
	}
	void setTexCoord(uint32_t unit, float s, float t)
	{
		if (unit >= kMaxVertexTextureUnits) { return; }
		m_currentTexCoord[unit][0] = s; m_currentTexCoord[unit][1] = t;
		m_texCoordSetMask |= (1u << unit);
	}

	// Appends a vertex with the current color/normal/texcoord state. Returns false when
	// the buffer cannot grow (the current glBegin/glEnd sequence is then marked overflowed).
	bool addVertex(float x, float y, float z, float w) { return appendVertex(x, y, z, w); }
	bool addVertex2(float x, float y) { return appendVertex(x, y, 0.0f, 1.0f); }
	bool addVertex3(float x, float y, float z) { return appendVertex(x, y, z, 1.0f); }
	bool addVertex4(float x, float y, float z, float w) { return appendVertex(x, y, z, w); }

	// Total vertices accumulated in the current batch (completed primitives plus the
	// primitive currently being built, if any).
	uint32_t getVertexCount() const { return m_count; }
	uint32_t getPrimitiveStart() const { return m_primitiveStart; }
	uint32_t getPrimitiveVertexCount() const { return m_primitiveVertexCount; }
	bool hasPendingVertices() const { return m_count != 0u; }
	ImmediateVertex *getVertices() { return m_vertices; }
	const ImmediateVertex *getVertices() const { return m_vertices; }

	// Grows the vertex buffer on demand from the internal CPU heap.
	bool ensureCapacity(uint32_t requiredVertices);
	bool hasOverflowed() const { return m_overflow != 0; }

private:

	void resetCurrentState();
	bool appendVertex(float x, float y, float z, float w);

	ImmediateVertex *m_vertices;
	uint32_t m_capacity;
	uint32_t m_count;                 // total vertices in the batch (completed + active)
	uint32_t m_primitiveStart;        // index where the current/last primitive starts
	uint32_t m_primitiveVertexCount;  // vertices of the last completed primitive
	uint32_t m_mode;
	uint32_t m_active;
	uint32_t m_overflow;
	uint32_t m_initialCapacityBytes;  // initial capacity target; allocation happens at first begin

	float m_currentColor[4];
	float m_currentNormal[3];
	float m_currentTexCoord[kImmediateMaxTextureUnits][2];
	uint32_t m_normalSet;
	uint32_t m_texCoordSetMask;
};

} // namespace sgxl

#endif // SGXL_CORE_IMMEDIATE_H
