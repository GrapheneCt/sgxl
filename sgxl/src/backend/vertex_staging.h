#ifndef SGXL_BACKEND_VERTEX_STAGING_H
#define SGXL_BACKEND_VERTEX_STAGING_H

#include <stdint.h>

#include "sgxl/enums.h"

// Pure client-array staging math shared by the render backend and the host vertex-staging test.
//
// GL permits separate client arrays (position, colour, texcoord, ...) with stride 0 meaning
// "tightly packed" per array. The SGX single-stream ProgramLayer path needs one common stride
// and one staged vertex span, so the backend derives:
//   * the tight stride from component count x component size when GL stride is 0;
//   * a single common stride (interleaved data or equally sized tightly packed arrays);
//   * the exact byte span touched by the attributes over vertexSpan vertices.
// Mixed strides (e.g. a 3-float position array plus a 4-float colour array, each stride 0) are
// not representable by the single-stream path and are rejected by m_valid = 0.

namespace sgxl {
namespace backend {

struct ClientVertexAttribute
{
	const uint8_t *m_pointer;
	uint32_t m_size;   // component count
	uint32_t m_type;   // GL type constant
	uint32_t m_stride; // GL stride (0 = tightly packed)
};

struct ClientVertexStaging
{
	uint32_t m_valid;
	const uint8_t *m_base; // lowest client pointer; staged bytes start here
	uint32_t m_stride;     // common stride in bytes
	uint32_t m_bytes;      // exact span to stage/copy from m_base
};

inline uint32_t vertexAttributeTypeBytes(uint32_t type)
{
	switch (type)
	{
	case GL_FLOAT:
	case GL_FIXED:
		return 4u;
	case GL_HALF_FLOAT_OES:
	case GL_SHORT:
	case GL_UNSIGNED_SHORT:
		return 2u;
	case GL_BYTE:
	case GL_UNSIGNED_BYTE:
		return 1u;
	default:
		return 4u;
	}
}

inline uint32_t vertexAttributeTightBytes(const ClientVertexAttribute &attribute)
{
	uint32_t tight = attribute.m_size * vertexAttributeTypeBytes(attribute.m_type);
	return tight != 0u ? tight : 4u;
}

inline ClientVertexStaging computeClientVertexStaging(const ClientVertexAttribute *attributes,
	uint32_t attributeCount, uint32_t vertexSpan)
{
	ClientVertexStaging result;
	result.m_valid = 0u;
	result.m_base = 0;
	result.m_stride = 0u;
	result.m_bytes = 0u;
	if (attributes == 0 || attributeCount == 0u)
	{
		return result;
	}
	const uint8_t *base = 0;
	uint32_t commonStride = 0u;
	uint32_t clientCount = 0u;
	for (uint32_t i = 0; i < attributeCount; i++)
	{
		const ClientVertexAttribute &attribute = attributes[i];
		if (attribute.m_pointer == 0)
		{
			continue;
		}
		const uint32_t tight = vertexAttributeTightBytes(attribute);
		const uint32_t stride = attribute.m_stride != 0u ? attribute.m_stride : tight;
		if (clientCount == 0u)
		{
			base = attribute.m_pointer;
			commonStride = stride;
		}
		else
		{
			if (stride != commonStride)
			{
				return result;
			}
			if (attribute.m_pointer < base)
			{
				base = attribute.m_pointer;
			}
		}
		clientCount++;
	}
	if (clientCount == 0u || commonStride == 0u)
	{
		return result;
	}
	uint32_t bytes = 0u;
	for (uint32_t i = 0; i < attributeCount; i++)
	{
		const ClientVertexAttribute &attribute = attributes[i];
		if (attribute.m_pointer == 0)
		{
			continue;
		}
		const uint32_t tight = vertexAttributeTightBytes(attribute);
		const uint32_t offset = (uint32_t)(attribute.m_pointer - base);
		const uint32_t end = offset + (vertexSpan > 0u ? (vertexSpan - 1u) * commonStride : 0u)
			+ tight;
		if (end > bytes)
		{
			bytes = end;
		}
	}
	result.m_valid = 1u;
	result.m_base = base;
	result.m_stride = commonStride;
	result.m_bytes = bytes;
	return result;
}

} // namespace backend
} // namespace sgxl

#endif // SGXL_BACKEND_VERTEX_STAGING_H
