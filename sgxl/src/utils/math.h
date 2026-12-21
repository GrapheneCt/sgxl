#ifndef SGXL_UTILS_MATH_H
#define SGXL_UTILS_MATH_H

#include <vectormath.h>

#include "common_types.h"

// Thin wrappers over the official SCE vectormath library (NEON-optimised SIMD Aos
// implementation on PS Vita). Header-only on purpose: every helper inlines down to the
// same code a direct vectormath call would produce.
//
// Units follow the rest of the library: angles in radians, matrices column-major
// (vectormath convention, identical to GL).

namespace sgxl {
namespace math {

namespace vm = sce::Vectormath::Simd::Aos;

typedef vm::Vector2 Vec2;
typedef vm::Vector3 Vec3;
typedef vm::Vector4 Vec4;
typedef vm::Point3 Point3;
typedef vm::Quat Quat;
typedef vm::Matrix3 Mat3;
typedef vm::Matrix4 Mat4;
typedef vm::Transform3 Transform3;

static const float kg_pi = 3.14159265358979323846f;
static const float kg_twoPi = 6.28318530717958647692f;
static const float kg_degToRad = kg_pi / 180.0f;
static const float kg_radToDeg = 180.0f / kg_pi;

SGXL_FORCE_INLINE float radians(float degrees)
{
	return degrees * kg_degToRad;
}

SGXL_FORCE_INLINE float degrees(float radians)
{
	return radians * kg_radToDeg;
}

SGXL_FORCE_INLINE float clampf(float value, float low, float high)
{
	return value < low ? low : (value > high ? high : value);
}

SGXL_FORCE_INLINE float lerpf(float from, float to, float factor)
{
	return from + (to - from) * factor;
}

SGXL_FORCE_INLINE float square(float value)
{
	return value * value;
}

SGXL_FORCE_INLINE Vec3 makeVec3(float x, float y, float z)
{
	return Vec3(x, y, z);
}

SGXL_FORCE_INLINE Vec4 makeVec4(float x, float y, float z, float w)
{
	return Vec4(x, y, z, w);
}

SGXL_FORCE_INLINE Point3 makePoint3(float x, float y, float z)
{
	return Point3(x, y, z);
}

SGXL_FORCE_INLINE float dot3(const Vec3 &lhs, const Vec3 &rhs)
{
	return vm::dot(lhs, rhs);
}

SGXL_FORCE_INLINE float dot4(const Vec4 &lhs, const Vec4 &rhs)
{
	return vm::dot(lhs, rhs);
}

SGXL_FORCE_INLINE Vec3 cross3(const Vec3 &lhs, const Vec3 &rhs)
{
	return vm::cross(lhs, rhs);
}

SGXL_FORCE_INLINE float lengthSqr3(const Vec3 &value)
{
	return vm::lengthSqr(value);
}

SGXL_FORCE_INLINE float length3(const Vec3 &value)
{
	return vm::length(value);
}

SGXL_FORCE_INLINE Vec3 normalize3(const Vec3 &value)
{
	return vm::normalize(value);
}

SGXL_FORCE_INLINE Vec3 lerp3(const Vec3 &from, const Vec3 &to, float factor)
{
	return from + (to - from) * factor;
}

SGXL_FORCE_INLINE Vec4 lerp4(const Vec4 &from, const Vec4 &to, float factor)
{
	return from + (to - from) * factor;
}

SGXL_FORCE_INLINE Mat4 identity4()
{
	return Mat4::identity();
}

SGXL_FORCE_INLINE Mat4 translation4(const Vec3 &translate)
{
	return Mat4::translation(translate);
}

SGXL_FORCE_INLINE Mat4 scale4(const Vec3 &scale)
{
	return Mat4::scale(scale);
}

SGXL_FORCE_INLINE Mat4 rotationX4(float angle)
{
	return Mat4::rotationX(angle);
}

SGXL_FORCE_INLINE Mat4 rotationY4(float angle)
{
	return Mat4::rotationY(angle);
}

SGXL_FORCE_INLINE Mat4 rotationZ4(float angle)
{
	return Mat4::rotationZ(angle);
}

SGXL_FORCE_INLINE Mat4 mul4(const Mat4 &lhs, const Mat4 &rhs)
{
	return lhs * rhs;
}

SGXL_FORCE_INLINE Vec4 mul4(const Mat4 &matrix, const Vec4 &vector)
{
	return matrix * vector;
}

// Transforms a point by a matrix, ignoring the resulting w component (w == 1 input).
SGXL_FORCE_INLINE Vec3 transformPoint(const Mat4 &matrix, const Point3 &point)
{
	Vec4 result = matrix * point;
	return result.getXYZ();
}

// Transforms a direction by a matrix (w == 0 input).
SGXL_FORCE_INLINE Vec3 transformVector(const Mat4 &matrix, const Vec3 &vector)
{
	Vec4 result = matrix * vector;
	return result.getXYZ();
}

SGXL_FORCE_INLINE Mat4 transpose4(const Mat4 &matrix)
{
	return vm::transpose(matrix);
}

} // namespace math
} // namespace sgxl

#endif // SGXL_UTILS_MATH_H
