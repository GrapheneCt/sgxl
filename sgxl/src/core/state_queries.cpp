#include "core/state_queries.h"

#include "sgxl/enums.h"

namespace sgxl {

uint32_t queryComponentCount(uint32_t pname)
{
	switch (pname)
	{
	case GL_VIEWPORT:
	case GL_SCISSOR_BOX:
	case GL_COLOR_CLEAR_VALUE:
	case GL_BLEND_COLOR:
	case GL_COLOR_WRITEMASK:
		return 4;
	case GL_POLYGON_MODE:
	case GL_MAX_VIEWPORT_DIMS:
	case GL_DEPTH_RANGE:
		return 2;
	case GL_MODELVIEW_MATRIX:
	case GL_PROJECTION_MATRIX:
	case GL_TEXTURE_MATRIX:
		return 16;
	case GL_CURRENT_COLOR:
		return 4;
	default:
		return 1;
	}
}

bool queryLimitValue(const QueryLimits &limits, uint32_t pname, int32_t *out)
{
	if (out == 0)
	{
		return false;
	}
	const int32_t maxTextureSize = (int32_t)limits.m_maxTextureSize;
	const int32_t maxTextureUnits = (int32_t)limits.m_maxTextureUnits;
	const int32_t maxVertexUniformVectors = (int32_t)limits.m_maxVertexUniformVectors;
	const int32_t maxFragmentUniformVectors = (int32_t)limits.m_maxFragmentUniformVectors;
	switch (pname)
	{
	case GL_MAX_TEXTURE_SIZE:
		out[0] = maxTextureSize;
		return true;
	case GL_MAX_RENDERBUFFER_SIZE:
		out[0] = (int32_t)limits.m_maxRenderTargetSize;
		return true;
	case GL_MAX_VIEWPORT_DIMS:
		out[0] = (int32_t)limits.m_maxRenderTargetSize;
		out[1] = (int32_t)limits.m_maxRenderTargetSize;
		return true;
	case GL_MAX_VERTEX_ATTRIBS:
		out[0] = (int32_t)limits.m_maxVertexAttributes;
		return true;
	case GL_MAX_TEXTURE_IMAGE_UNITS:
	case GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS:
		out[0] = maxTextureUnits;
		return true;
	case GL_MAX_VERTEX_UNIFORM_VECTORS:
		out[0] = maxVertexUniformVectors;
		return true;
	case GL_MAX_FRAGMENT_UNIFORM_VECTORS:
		out[0] = maxFragmentUniformVectors;
		return true;
	// GL1/GL2 compatibility limits (values match VitaGL's get_info.c where it defines them).
	case GL_MAX_VERTEX_UNIFORM_COMPONENTS:
		out[0] = maxVertexUniformVectors * 4;
		return true;
	case GL_MAX_FRAGMENT_UNIFORM_COMPONENTS:
		out[0] = maxFragmentUniformVectors * 4;
		return true;
	case GL_MAX_CUBE_MAP_TEXTURE_SIZE:
		out[0] = maxTextureSize < 1024 ? maxTextureSize : 1024; // VitaGL: GXM max / 4
		return true;
	case GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT:
		out[0] = 1; // no anisotropic filtering (VitaGL reports 1)
		return true;
	case GL_MAX_CLIP_PLANES:
		out[0] = 7; // capabilities GL_CLIP_PLANE0..6 (matches VitaGL)
		return true;
	case GL_MAX_LIGHTS:
		out[0] = 8; // capabilities GL_LIGHT0..7
		return true;
	case GL_MAX_MODELVIEW_STACK_DEPTH:
		out[0] = 32; // MatrixStack::kg_modelViewDepth
		return true;
	case GL_MAX_PROJECTION_STACK_DEPTH:
	case GL_MAX_TEXTURE_STACK_DEPTH:
		out[0] = 8; // MatrixStack::kg_genericDepth
		return true;
	case GL_MAX_TEXTURE_UNITS:
	case GL_MAX_TEXTURE_COORDS:
		out[0] = 4; // kMaxVertexTextureUnits (FFP client texture units)
		return true;
	case GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS:
		out[0] = (int32_t)limits.m_maxVertexTextureUnits;
		return true;
	case GL_MAX_VARYING_FLOATS:
		out[0] = 40; // matches VitaGL
		return true;
	case GL_MAX_VARYING_VECTORS:
		out[0] = 8; // matches VitaGL
		return true;
	case GL_MAX_ELEMENTS_INDICES:
	case GL_MAX_ELEMENTS_VERTICES:
		out[0] = 0x7FFFFFFF; // matches VitaGL
		return true;
	case GL_MAX_COLOR_ATTACHMENTS:
	case GL_MAX_DRAW_BUFFERS:
		out[0] = 1;
		return true;
	case GL_MAX_SAMPLES: // GL_MAX_SAMPLES; also GL_MAX_SAMPLES_EXT
		out[0] = 4; // GXM 4x maximum
		return true;
	case GL_NUM_PROGRAM_BINARY_FORMATS:
		out[0] = 1; // portable source-based program binary
		return true;
	case GL_NUM_SHADER_BINARY_FORMATS:
		out[0] = 0;
		return true;
	case GL_SHADER_COMPILER:
		out[0] = 1;
		return true;
	case GL_MAJOR_VERSION:
		out[0] = 2;
		return true;
	case GL_MINOR_VERSION:
		out[0] = 0;
		return true;
	case GL_DOUBLEBUFFER:
		out[0] = 1;
		return true;
	default:
		return false;
	}
}

} // namespace sgxl
