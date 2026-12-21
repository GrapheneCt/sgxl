#ifndef SGXL_SAMPLE_MATH_H
#define SGXL_SAMPLE_MATH_H

// Small math helpers for the ported VitaGL samples, built directly on the official SCE
// Vectormath (SIMD Aos) library from the SDK. They provide the GLM operations the samples
// use (perspective/lookAt/translate/rotate/scale/inverse/normal matrix, column-major
// store for glUniformMatrix*) without any external GLM dependency.
//
// SCE Vectormath stores matrices column-major (same as GLSL / glUniformMatrix4fv with
// transpose=GL_FALSE); Matrix3 is 3 x 16-byte SIMD columns, so it must be packed with
// store() before uploading 9 floats.

#include <math.h>
#include <vectormath.h>

namespace sm
{
	using sce::Vectormath::Simd::Aos::Vector3;
	using sce::Vectormath::Simd::Aos::Vector4;
	using sce::Vectormath::Simd::Aos::Point3;
	using sce::Vectormath::Simd::Aos::Matrix3;
	using sce::Vectormath::Simd::Aos::Matrix4;
	using sce::Vectormath::Simd::Aos::Vector3_arg;
	using sce::Vectormath::Simd::Aos::Vector4_arg;
	using sce::Vectormath::Simd::Aos::Point3_arg;
	using sce::Vectormath::Simd::Aos::Matrix3_arg;
	using sce::Vectormath::Simd::Aos::Matrix4_arg;

	inline float radians(float degrees)
	{
		return degrees * (3.14159265358979323846f / 180.0f);
	}

	inline Vector3 vec3(float x, float y, float z) { return Vector3(x, y, z); }
	// NOTE: SCE Vectormath's Matrix4(float)/Matrix3(float) scalar constructor fills EVERY
	// element with that value (it is not a diagonal/identity constructor like GLM's mat4(1.0f)).
	// Use identity() for the identity matrix; a scalar-constructed model/view matrix is all-ones
	// and puts geometry off-screen.
	inline Matrix4 identity4() { return Matrix4::identity(); }
	inline Matrix3 identity3() { return Matrix3::identity(); }

	inline Vector3 normalize(Vector3_arg v) { return sce::Vectormath::Simd::Aos::normalize(v); }
	inline Vector3 cross(Vector3_arg a, Vector3_arg b) { return sce::Vectormath::Simd::Aos::cross(a, b); }
	inline float length(Vector3_arg v) { return (float)sce::Vectormath::Simd::Aos::length(v); }
	inline float dot(Vector3_arg a, Vector3_arg b) { return (float)sce::Vectormath::Simd::Aos::dot(a, b); }

	inline Matrix4 perspective(float fovyDegrees, float aspect, float nearZ, float farZ)
	{
		return Matrix4::perspective(radians(fovyDegrees), aspect, nearZ, farZ);
	}

	inline Matrix4 lookAt(Vector3_arg eye, Vector3_arg target, Vector3_arg up)
	{
		return Matrix4::lookAt(Point3(eye), Point3(target), up);
	}

	inline Matrix4 translate(Matrix4_arg m, Vector3_arg t)
	{
		return m * Matrix4::translation(t);
	}

	inline Matrix4 rotate(Matrix4_arg m, float radiansAngle, Vector3_arg axis)
	{
		return m * Matrix4::rotation(radiansAngle, axis);
	}

	inline Matrix4 scale(Matrix4_arg m, Vector3_arg s)
	{
		return m * Matrix4::scale(s);
	}

	inline Matrix3 upper3x3(Matrix4_arg m)
	{
		return m.getUpper3x3();
	}

	// Inverse-transpose of the upper 3x3, as used for normal matrices.
	inline Matrix3 inverseTranspose(Matrix3_arg m)
	{
		return sce::Vectormath::Simd::Aos::transpose(sce::Vectormath::Simd::Aos::inverse(m));
	}

	inline Matrix3 inverseTranspose(Matrix4_arg m)
	{
		return inverseTranspose(m.getUpper3x3());
	}

	// Column-major element access (row r, column c).
	inline float mat4At(Matrix4_arg m, int r, int c)
	{
		const Vector4 col = c == 0 ? m.getCol0() : (c == 1 ? m.getCol1() : (c == 2 ? m.getCol2() : m.getCol3()));
		return r == 0 ? (float)col.getX() : (r == 1 ? (float)col.getY() : (r == 2 ? (float)col.getZ() : (float)col.getW()));
	}

	inline void store(Matrix4_arg m, float *out)
	{
		out[0] = (float)m.getCol0().getX(); out[1] = (float)m.getCol0().getY();
		out[2] = (float)m.getCol0().getZ(); out[3] = (float)m.getCol0().getW();
		out[4] = (float)m.getCol1().getX(); out[5] = (float)m.getCol1().getY();
		out[6] = (float)m.getCol1().getZ(); out[7] = (float)m.getCol1().getW();
		out[8] = (float)m.getCol2().getX(); out[9] = (float)m.getCol2().getY();
		out[10] = (float)m.getCol2().getZ(); out[11] = (float)m.getCol2().getW();
		out[12] = (float)m.getCol3().getX(); out[13] = (float)m.getCol3().getY();
		out[14] = (float)m.getCol3().getZ(); out[15] = (float)m.getCol3().getW();
	}

	inline void store(Matrix3_arg m, float *out)
	{
		out[0] = (float)m.getCol0().getX(); out[1] = (float)m.getCol0().getY(); out[2] = (float)m.getCol0().getZ();
		out[3] = (float)m.getCol1().getX(); out[4] = (float)m.getCol1().getY(); out[5] = (float)m.getCol1().getZ();
		out[6] = (float)m.getCol2().getX(); out[7] = (float)m.getCol2().getY(); out[8] = (float)m.getCol2().getZ();
	}

	inline void store(Vector3_arg v, float *out)
	{
		out[0] = (float)v.getX(); out[1] = (float)v.getY(); out[2] = (float)v.getZ();
	}

	inline void store(Vector4_arg v, float *out)
	{
		out[0] = (float)v.getX(); out[1] = (float)v.getY(); out[2] = (float)v.getZ(); out[3] = (float)v.getW();
	}

	// General (non-affine) 4x4 inverse via Gauss-Jordan elimination. SCE Vectormath's
	// inverse(Matrix4) only supports affine matrices; projection matrices need this.
	inline Matrix4 inverseGeneral(Matrix4_arg m)
	{
		float a[4][8];
		for (int r = 0; r < 4; r++)
		{
			for (int c = 0; c < 4; c++) { a[r][c] = mat4At(m, r, c); a[r][4 + c] = 0.0f; }
			a[r][4 + r] = 1.0f;
		}
		for (int col = 0; col < 4; col++)
		{
			int pivot = col;
			for (int r = col + 1; r < 4; r++)
			{
				if (fabsf(a[r][col]) > fabsf(a[pivot][col])) { pivot = r; }
			}
			if (fabsf(a[pivot][col]) < 1e-12f) { return Matrix4(1.0f); }
			if (pivot != col)
			{
				for (int c = 0; c < 8; c++) { float t = a[col][c]; a[col][c] = a[pivot][c]; a[pivot][c] = t; }
			}
			const float inv = 1.0f / a[col][col];
			for (int c = 0; c < 8; c++) { a[col][c] *= inv; }
			for (int r = 0; r < 4; r++)
			{
				if (r == col) { continue; }
				const float factor = a[r][col];
				if (factor == 0.0f) { continue; }
				for (int c = 0; c < 8; c++) { a[r][c] -= factor * a[col][c]; }
			}
		}
		return Matrix4(
			Vector4(a[0][4], a[1][4], a[2][4], a[3][4]),
			Vector4(a[0][5], a[1][5], a[2][5], a[3][5]),
			Vector4(a[0][6], a[1][6], a[2][6], a[3][6]),
			Vector4(a[0][7], a[1][7], a[2][7], a[3][7]));
	}
} // namespace sm

#endif // SGXL_SAMPLE_MATH_H
