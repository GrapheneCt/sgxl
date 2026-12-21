#include "core/matrices.h"

#include <math.h>

#include "sgxl/enums.h"

namespace sgxl {

namespace {

math::Mat4 makeRotation(float angleRadians, float x, float y, float z)
{
	const float lengthSqr = x * x + y * y + z * z;
	if (lengthSqr <= 0.0f)
	{
		return math::identity4();
	}

	const float scale = 1.0f / sqrtf(lengthSqr);
	return math::vm::Matrix4::rotation(angleRadians,
		math::vm::Vector3(x * scale, y * scale, z * scale));
}

} // namespace

void MatrixStack::rotate(float angleDegrees, float x, float y, float z)
{
	const math::Mat4 matrix = makeRotation(math::radians(angleDegrees), x, y, z);
	current() = current() * matrix;
}

void MatrixStack::reset()
{
	m_mode = kModeModelView;
	m_projectionTop = 0;
	m_modelViewTop = 0;
	m_textureTop = 0;

	for (uint32_t i = 0; i < kg_genericDepth; i++)
	{
		m_projection[i] = math::identity4();
		m_texture[i] = math::identity4();
	}
	for (uint32_t i = 0; i < kg_modelViewDepth; i++)
	{
		m_modelView[i] = math::identity4();
	}
}

bool MatrixStack::setMode(uint32_t glMatrixMode)
{
	switch (glMatrixMode)
	{
	case GL_PROJECTION:
		m_mode = kModeProjection;
		return true;
	case GL_MODELVIEW:
		m_mode = kModeModelView;
		return true;
	case GL_TEXTURE:
		m_mode = kModeTexture;
		return true;
	default:
		return false;
	}
}

bool MatrixStack::pushStack()
{
	switch (m_mode)
	{
	case kModeProjection:
		if (m_projectionTop + 1 >= kg_genericDepth)
		{
			return false;
		}
		m_projection[m_projectionTop + 1] = m_projection[m_projectionTop];
		m_projectionTop++;
		return true;
	case kModeModelView:
		if (m_modelViewTop + 1 >= kg_modelViewDepth)
		{
			return false;
		}
		m_modelView[m_modelViewTop + 1] = m_modelView[m_modelViewTop];
		m_modelViewTop++;
		return true;
	default:
		if (m_textureTop + 1 >= kg_genericDepth)
		{
			return false;
		}
		m_texture[m_textureTop + 1] = m_texture[m_textureTop];
		m_textureTop++;
		return true;
	}
}

bool MatrixStack::popStack()
{
	switch (m_mode)
	{
	case kModeProjection:
		if (m_projectionTop == 0)
		{
			return false;
		}
		m_projectionTop--;
		return true;
	case kModeModelView:
		if (m_modelViewTop == 0)
		{
			return false;
		}
		m_modelViewTop--;
		return true;
	default:
		if (m_textureTop == 0)
		{
			return false;
		}
		m_textureTop--;
		return true;
	}
}

void MatrixStack::toFloats(const math::Mat4 &matrix, float *out16)
{
	const math::vm::Vector4 col0 = matrix.getCol0();
	const math::vm::Vector4 col1 = matrix.getCol1();
	const math::vm::Vector4 col2 = matrix.getCol2();
	const math::vm::Vector4 col3 = matrix.getCol3();

	out16[0] = col0.getX();
	out16[1] = col0.getY();
	out16[2] = col0.getZ();
	out16[3] = col0.getW();
	out16[4] = col1.getX();
	out16[5] = col1.getY();
	out16[6] = col1.getZ();
	out16[7] = col1.getW();
	out16[8] = col2.getX();
	out16[9] = col2.getY();
	out16[10] = col2.getZ();
	out16[11] = col2.getW();
	out16[12] = col3.getX();
	out16[13] = col3.getY();
	out16[14] = col3.getZ();
	out16[15] = col3.getW();
}

void MatrixStack::fromFloats(const float *values16, math::Mat4 *outMatrix)
{
	*outMatrix = math::vm::Matrix4(
		math::makeVec4(values16[0], values16[1], values16[2], values16[3]),
		math::makeVec4(values16[4], values16[5], values16[6], values16[7]),
		math::makeVec4(values16[8], values16[9], values16[10], values16[11]),
		math::makeVec4(values16[12], values16[13], values16[14], values16[15]));
}

void MatrixStack::fromDoubles(const double *values16, math::Mat4 *outMatrix)
{
	float values[16];
	for (uint32_t i = 0; i < 16; i++)
	{
		values[i] = (float)values16[i];
	}
	fromFloats(values, outMatrix);
}

math::Mat4 makePerspective(float fovyDegrees, float aspect, float nearZ, float farZ)
{
	return math::vm::Matrix4::perspective(math::radians(fovyDegrees), aspect, nearZ, farZ);
}

math::Mat4 makeFrustum(float left, float right, float bottom, float top,
	float nearZ, float farZ)
{
	return math::vm::Matrix4::frustum(left, right, bottom, top, nearZ, farZ);
}

math::Mat4 makeOrtho(float left, float right, float bottom, float top,
	float nearZ, float farZ)
{
	return math::vm::Matrix4::orthographic(left, right, bottom, top, nearZ, farZ);
}

math::Mat4 makeLookAt(float eyeX, float eyeY, float eyeZ, float centerX,
	float centerY, float centerZ, float upX, float upY, float upZ)
{
	return math::vm::Matrix4::lookAt(
		math::makePoint3(eyeX, eyeY, eyeZ),
		math::makePoint3(centerX, centerY, centerZ),
		math::makeVec3(upX, upY, upZ));
}

} // namespace sgxl
