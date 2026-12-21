#ifndef SGXL_BACKEND_UPLOAD_CONVERT_H
#define SGXL_BACKEND_UPLOAD_CONVERT_H

#include <stdint.h>
#include <string.h>

// NEON converters for texture-upload formats whose memory layout differs from the
// destination A8B8G8R8 order. Uploads write into uncached texture/staging memory, where a
// per-pixel byte loop costs tens of milliseconds for a 384x384 level; 128-bit NEON
// loads/stores plus byte permutes/bit swaps cut that by an order of magnitude.
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SGXL_UPLOAD_NEON 1
#endif

namespace sgxl {
namespace backend {

inline uint32_t loadU32Unaligned(const uint8_t *p)
{
	uint32_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

inline void storeU32Unaligned(uint8_t *p, uint32_t v)
{
	memcpy(p, &v, sizeof(v));
}

// GL_BGRA source memory [B,G,R,A] -> destination [R,G,B,A].
inline void convertUploadRowBgra(const uint8_t *source, uint8_t *target, uint32_t pixels)
{
	uint32_t bytes = pixels * 4u;
#if defined(SGXL_UPLOAD_NEON)
	static const uint8_t kSwapIndex[8] = { 2u, 1u, 0u, 3u, 6u, 5u, 4u, 7u };
	const uint8x8_t table = vld1_u8(kSwapIndex);
	while (bytes >= 16u)
	{
		const uint8x8_t lo = vtbl1_u8(vld1_u8(source), table);
		const uint8x8_t hi = vtbl1_u8(vld1_u8(source + 8u), table);
		vst1q_u8(target, vcombine_u8(lo, hi));
		source += 16u;
		target += 16u;
		bytes -= 16u;
	}
	while (bytes >= 8u)
	{
		vst1_u8(target, vtbl1_u8(vld1_u8(source), table));
		source += 8u;
		target += 8u;
		bytes -= 8u;
	}
#endif
	while (bytes >= 4u)
	{
		const uint32_t v = loadU32Unaligned(source);
		storeU32Unaligned(target,
			(v & 0xFF00FF00u) | ((v >> 16u) & 0xFFu) | ((v & 0xFFu) << 16u));
		source += 4u;
		target += 4u;
		bytes -= 4u;
	}
}

// GL_ABGR source memory [A,B,G,R] -> destination [R,G,B,A] (full byte reversal).
inline void convertUploadRowAbgr(const uint8_t *source, uint8_t *target, uint32_t pixels)
{
	uint32_t bytes = pixels * 4u;
#if defined(SGXL_UPLOAD_NEON)
	while (bytes >= 16u)
	{
		vst1q_u8(target, vrev32q_u8(vld1q_u8(source)));
		source += 16u;
		target += 16u;
		bytes -= 16u;
	}
#endif
	while (bytes >= 4u)
	{
		const uint32_t v = loadU32Unaligned(source);
		storeU32Unaligned(target,
			((v >> 24u) & 0xFFu) | ((v >> 8u) & 0xFF00u) |
			((v << 8u) & 0xFF0000u) | ((v & 0xFFu) << 24u));
		source += 4u;
		target += 4u;
		bytes -= 4u;
	}
}

// GL_UNSIGNED_SHORT_5_6_5: GL R[15:11] G[10:5] B[4:0] -> hw B[15:11] G[10:5] R[4:0].
// Converts from the caller's (cached) source directly into the uncached staging block, so the
// PTLA upload path needs only one uncached write pass (no memcpy-then-swizzle read-back).
inline void swizzleUpload565(const uint16_t *source, uint16_t *target, uint32_t count)
{
	uint32_t t = 0u;
#if defined(SGXL_UPLOAD_NEON)
	const uint16x8_t rMask = vdupq_n_u16(0x001Fu);
	const uint16x8_t gMask = vdupq_n_u16(0x07E0u);
	for (; t + 8u <= count; t += 8u)
	{
		const uint16x8_t v = vld1q_u16(source + t);
		const uint16x8_t out = vorrq_u16(
			vshlq_n_u16(vandq_u16(v, rMask), 11),
			vorrq_u16(vandq_u16(v, gMask), vshrq_n_u16(v, 11)));
		vst1q_u16(target + t, out);
	}
#endif
	for (; t < count; t++)
	{
		const uint32_t value = source[t];
		const uint32_t r = (value >> 11u) & 0x1Fu;
		const uint32_t g = (value >> 5u) & 0x3Fu;
		const uint32_t b = value & 0x1Fu;
		target[t] = (uint16_t)((b << 11u) | (g << 5u) | r);
	}
}

// GL_UNSIGNED_SHORT_4_4_4_4: GL R[15:12] G[11:8] B[7:4] A[3:0] ->
// hw A[15:12] B[11:8] G[7:4] R[3:0] (reverse the four nibbles).
inline void swizzleUpload4444(const uint16_t *source, uint16_t *target, uint32_t count)
{
	uint32_t t = 0u;
#if defined(SGXL_UPLOAD_NEON)
	const uint16x8_t m0 = vdupq_n_u16(0x000Fu);
	const uint16x8_t m1 = vdupq_n_u16(0x00F0u);
	const uint16x8_t m2 = vdupq_n_u16(0x0F00u);
	for (; t + 8u <= count; t += 8u)
	{
		const uint16x8_t v = vld1q_u16(source + t);
		const uint16x8_t out = vorrq_u16(
			vshlq_n_u16(vandq_u16(v, m0), 12),
			vorrq_u16(vshlq_n_u16(vandq_u16(v, m1), 4),
				vorrq_u16(vshrq_n_u16(vandq_u16(v, m2), 4),
					vshrq_n_u16(v, 12))));
		vst1q_u16(target + t, out);
	}
#endif
	for (; t < count; t++)
	{
		const uint32_t value = source[t];
		const uint32_t r = (value >> 12u) & 0xFu;
		const uint32_t g = (value >> 8u) & 0xFu;
		const uint32_t b = (value >> 4u) & 0xFu;
		const uint32_t a = value & 0xFu;
		target[t] = (uint16_t)((a << 12u) | (b << 8u) | (g << 4u) | r);
	}
}

// GL_UNSIGNED_SHORT_5_5_5_1: GL R[15:11] G[10:6] B[5:1] A[0] ->
// hw A[15] B[14:10] G[9:5] R[4:0].
inline void swizzleUpload5551(const uint16_t *source, uint16_t *target, uint32_t count)
{
	uint32_t t = 0u;
#if defined(SGXL_UPLOAD_NEON)
	const uint16x8_t mB = vdupq_n_u16(0x003Eu);
	const uint16x8_t mG = vdupq_n_u16(0x07C0u);
	for (; t + 8u <= count; t += 8u)
	{
		const uint16x8_t v = vld1q_u16(source + t);
		const uint16x8_t out = vorrq_u16(
			vshlq_n_u16(vandq_u16(v, vdupq_n_u16(0x0001u)), 15),
			vorrq_u16(vshlq_n_u16(vandq_u16(v, mB), 9),
				vorrq_u16(vshrq_n_u16(vandq_u16(v, mG), 1),
					vshrq_n_u16(v, 11))));
		vst1q_u16(target + t, out);
	}
#endif
	for (; t < count; t++)
	{
		const uint32_t value = source[t];
		const uint32_t r = (value >> 11u) & 0x1Fu;
		const uint32_t g = (value >> 6u) & 0x1Fu;
		const uint32_t b = (value >> 1u) & 0x1Fu;
		const uint32_t a = value & 0x1u;
		target[t] = (uint16_t)((a << 15u) | (b << 10u) | (g << 5u) | r);
	}
}

} // namespace backend
} // namespace sgxl

#endif // SGXL_BACKEND_UPLOAD_CONVERT_H
