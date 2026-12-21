#ifndef SGXL_CORE_MATRICES_H
#define SGXL_CORE_MATRICES_H

#include "utils/common_types.h"
#include "utils/math.h"
#include "sgxl/enums.h"

// GL1 matrix stacks (projection / modelview / texture), implemented on top of the
// official SCE vectormath NEON library. Matrices are column-major, matching both GL and
// vectormath, so no transpose is needed anywhere.
//
// Only the current implicit stack is modelled: `glMatrixMode` selects the mode and the
// GL matrix entry points operate on the selected stack. The raw matrix helpers below
// are also used by the api layer for fixed-point / double variants.

namespace sgxl {

class MatrixStack
{
public:

	enum Mode
	{
		kModeProjection = 0,
		kModeModelView = 1,
		kModeTexture = 2,
		kModeCount = 3
	};

	static const uint32_t kg_modelViewDepth = 32;
	static const uint32_t kg_genericDepth = 8;

	void reset();

	// GL matrix mode; returns false for an unsupported mode (caller sets
	// GL_INVALID_ENUM).
	bool setMode(uint32_t glMatrixMode);
	uint32_t getMode() const    // current GL matrix mode value
	{
		switch (m_mode)
		{
		case kModeProjection: return GL_PROJECTION;
		case kModeModelView: return GL_MODELVIEW;
		default: return GL_TEXTURE;
		}
	}
	Mode getModeIndex() const { return m_mode; }

	// GL-style stack operations (current = ...).
	void loadIdentity() { current() = math::identity4(); }
	void load(const float *values16)
	{
		math::Mat4 matrix;
		fromFloats(values16, &matrix);
		current() = matrix;
	}
	void loadTranspose(const float *values16)
	{
		math::Mat4 matrix;
		fromFloats(values16, &matrix);
		current() = math::transpose4(matrix);
	}
	void mult(const float *values16)
	{
		math::Mat4 matrix;
		fromFloats(values16, &matrix);
		current() = current() * matrix;
	}
	void multTranspose(const float *values16)
	{
		math::Mat4 matrix;
		fromFloats(values16, &matrix);
		current() = current() * math::transpose4(matrix);
	}
	void translate(float x, float y, float z)
	{
		const math::Mat4 matrix = math::translation4(math::makeVec3(x, y, z));
		current() = current() * matrix;
	}
	void scale(float x, float y, float z)
	{
		const math::Mat4 matrix = math::scale4(math::makeVec3(x, y, z));
		current() = current() * matrix;
	}
	void rotate(float angleDegrees, float x, float y, float z);

	// Push/pop on the current stack. Returns false on stack overflow/underflow.
	bool push() { return pushStack(); }
	bool pop() { return popStack(); }

	// Per-mode access (used by FFP draw descriptors and tests).
	const math::Mat4 &getMatrix(Mode mode) const
	{
		switch (mode)
		{
		case kModeProjection: return m_projection[m_projectionTop];
		case kModeModelView: return m_modelView[m_modelViewTop];
		default: return m_texture[m_textureTop];
		}
	}
	math::Mat4 getModelViewProjection() const // projection * modelview
	{
		return m_projection[m_projectionTop] * m_modelView[m_modelViewTop];
	}

	// Raw conversion helpers (column-major, GL layout).
	static void toFloats(const math::Mat4 &matrix, float *out16);
	static void fromFloats(const float *values16, math::Mat4 *outMatrix);
	static void fromDoubles(const double *values16, math::Mat4 *outMatrix);

private:

	math::Mat4 &current()
	{
		switch (m_mode)
		{
		case kModeProjection: return m_projection[m_projectionTop];
		case kModeModelView: return m_modelView[m_modelViewTop];
		default: return m_texture[m_textureTop];
		}
	}
	const math::Mat4 &current() const
	{
		switch (m_mode)
		{
		case kModeProjection: return m_projection[m_projectionTop];
		case kModeModelView: return m_modelView[m_modelViewTop];
		default: return m_texture[m_textureTop];
		}
	}
	bool pushStack();
	bool popStack();

	Mode m_mode;
	math::Mat4 m_projection[kg_genericDepth];
	math::Mat4 m_modelView[kg_modelViewDepth];
	math::Mat4 m_texture[kg_genericDepth];
	uint32_t m_projectionTop;
	uint32_t m_modelViewTop;
	uint32_t m_textureTop;
};

// Projection / view helpers used by glOrtho/glFrustum/gluPerspective/gluLookAt.
// Column-major like GL; fovy is in degrees (GL convention).
math::Mat4 makePerspective(float fovyDegrees, float aspect, float nearZ, float farZ);
math::Mat4 makeFrustum(float left, float right, float bottom, float top,
	float nearZ, float farZ);
math::Mat4 makeOrtho(float left, float right, float bottom, float top,
	float nearZ, float farZ);
math::Mat4 makeLookAt(float eyeX, float eyeY, float eyeZ, float centerX,
	float centerY, float centerZ, float upX, float upY, float upZ);

// GL fixed point (16.16) -> float conversion, shared by all gl*x entry points.
SGXL_FORCE_INLINE float fixedToFloat(int32_t value)
{
	return (float)value * (1.0f / 65536.0f);
}

SGXL_FORCE_INLINE float fixedToFloatSlow(int32_t value)
{
	// Matches the SCE fixed point conversion exactly (round to nearest for negative
	// values); the fast variant above truncates. Kept for places where exactness
	// matters more than speed.
	if (value >= 0)
	{
		return (float)(value >> 16) + (float)(value & 0xFFFF) * (1.0f / 65536.0f);
	}
	int64_t extended = (int64_t)value + ((int64_t)1 << 32);
	return (float)(extended >> 16) + (float)(extended & 0xFFFF) * (1.0f / 65536.0f);
}

} // namespace sgxl

#endif // SGXL_CORE_MATRICES_H
