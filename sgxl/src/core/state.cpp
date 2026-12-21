#include "core/state.h"

#include "sgxl/enums.h"

namespace sgxl {

void ViewportState::reset()
{
	m_x = 0;
	m_y = 0;
	m_width = 0;
	m_height = 0;
	m_nearZ = 0.0f;
	m_farZ = 1.0f;
}

void ScissorState::reset()
{
	m_x = 0;
	m_y = 0;
	m_width = 0;
	m_height = 0;
	m_enabled = 0;
}

void ClearState::reset()
{
	m_red = 0.0f;
	m_green = 0.0f;
	m_blue = 0.0f;
	m_alpha = 0.0f;
	m_depth = 1.0f;
	m_stencil = 0;
}

void BlendState::reset()
{
	m_enabled = 0;
	m_srcFactorRgb = GL_ONE;
	m_dstFactorRgb = GL_ZERO;
	m_srcFactorAlpha = GL_ONE;
	m_dstFactorAlpha = GL_ZERO;
	m_equationRgb = GL_FUNC_ADD;
	m_equationAlpha = GL_FUNC_ADD;
	m_colorMask = 0xFu;
	m_constantColor[0] = 0.0f;
	m_constantColor[1] = 0.0f;
	m_constantColor[2] = 0.0f;
	m_constantColor[3] = 0.0f;
}

void DepthState::reset()
{
	m_testEnabled = 0;
	m_writeEnabled = 1;
	m_func = GL_LESS;
	m_rangeNear = 0.0f;
	m_rangeFar = 1.0f;
}

void FogState::reset()
{
	m_mode = 0u; // GL_LINEAR default in GLES1 when fog is enabled
	m_color[0] = 0.0f;
	m_color[1] = 0.0f;
	m_color[2] = 0.0f;
	m_color[3] = 0.0f;
	m_start = 0.0f;
	m_end = 1.0f;
	m_density = 1.0f;
}

void AlphaTestState::reset()
{
	m_func = GL_ALWAYS;
	m_ref = 0.0f;
}

void StencilFaceState::reset()
{
	m_func = GL_ALWAYS;
	m_ref = 0;
	m_mask = 0xFFu;
	m_writeMask = 0xFFu;
	m_opFail = GL_KEEP;
	m_opDepthFail = GL_KEEP;
	m_opPass = GL_KEEP;
}

void StencilState::reset()
{
	m_enabled = 0;
	m_front.reset();
	m_back.reset();
}

void RasterizerState::reset()
{
	m_cullEnabled = 0;
	m_cullFace = GL_BACK;
	m_frontFace = GL_CCW;
	m_polygonMode = GL_FILL;
	m_polygonOffsetFill = 0;
	m_polygonOffsetPoint = 0;
	m_polygonOffsetLine = 0;
	m_polygonOffsetFactor = 0.0f;
	m_polygonOffsetUnits = 0.0f;
	m_lineWidth = 1.0f;
	m_pointSize = 1.0f;
}

void PixelStoreState::reset()
{
	m_unpackAlignment = 4;
	m_packAlignment = 4;
	m_unpackRowLength = 0;
	m_packRowLength = 0;
	m_unpackSkipRows = 0;
	m_unpackSkipPixels = 0;
	m_packSkipRows = 0;
	m_packSkipPixels = 0;
}

void StateCache::reset()
{
	m_viewport.reset();
	m_scissor.reset();
	m_clear.reset();
	m_blend.reset();
	m_depth.reset();
	m_alphaTest.reset();
	m_fog.reset();
	m_stencil.reset();
	m_rasterizer.reset();
	m_pixelStore.reset();
	m_capabilityMask = 0;
	m_dirtyBlocks = kStateBlockAll;
}

bool isValidStencilFuncEnum(uint32_t glFunc)
{
	switch (glFunc)
	{
	case GL_NEVER:
	case GL_LESS:
	case GL_EQUAL:
	case GL_LEQUAL:
	case GL_GREATER:
	case GL_NOTEQUAL:
	case GL_GEQUAL:
	case GL_ALWAYS:
		return true;
	default:
		return false;
	}
}

bool isValidStencilOpEnum(uint32_t glOp)
{
	switch (glOp)
	{
	case GL_KEEP:
	case GL_ZERO:
	case GL_REPLACE:
	case GL_INCR:
	case GL_INCR_WRAP:
	case GL_DECR:
	case GL_DECR_WRAP:
	case GL_INVERT:
		return true;
	default:
		return false;
	}
}

bool isValidFaceEnum(uint32_t glFace)
{
	return glFace == GL_FRONT || glFace == GL_BACK || glFace == GL_FRONT_AND_BACK;
}

} // namespace sgxl
