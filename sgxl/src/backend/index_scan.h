#ifndef SGXL_BACKEND_INDEX_SCAN_H
#define SGXL_BACKEND_INDEX_SCAN_H

#include <stdint.h>

// Exact maximum-index scan for indexed draws (vertexSpan = maxIndex + 1). The input can
// live in uncached staging/arena memory, where a scalar 16-bit loop is dominated by
// per-load latency; NEON 128-bit loads reduce the number of memory transactions. The
// scalar tail (and the non-ARM host build) keeps the result identical.
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SGXL_INDEX_SCAN_NEON 1
#endif

namespace sgxl {
namespace backend {

inline uint32_t maxIndex16(const uint16_t *data, uint32_t count)
{
	uint32_t maxValue = 0u;
#if defined(SGXL_INDEX_SCAN_NEON)
	uint16x8_t vmax = vdupq_n_u16(0u);
	while (count >= 8u)
	{
		vmax = vmaxq_u16(vmax, vld1q_u16(data));
		data += 8;
		count -= 8u;
	}
	uint16_t lanes[8];
	vst1q_u16(lanes, vmax);
	for (uint32_t i = 0; i < 8u; i++)
	{
		if ((uint32_t)lanes[i] > maxValue)
		{
			maxValue = (uint32_t)lanes[i];
		}
	}
#endif
	for (uint32_t i = 0; i < count; i++)
	{
		const uint32_t value = (uint32_t)data[i];
		if (value > maxValue)
		{
			maxValue = value;
		}
	}
	return maxValue;
}

inline uint32_t maxIndex32(const uint32_t *data, uint32_t count)
{
	uint32_t maxValue = 0u;
#if defined(SGXL_INDEX_SCAN_NEON)
	uint32x4_t vmax = vdupq_n_u32(0u);
	while (count >= 4u)
	{
		vmax = vmaxq_u32(vmax, vld1q_u32(data));
		data += 4;
		count -= 4u;
	}
	uint32_t lanes[4];
	vst1q_u32(lanes, vmax);
	for (uint32_t i = 0; i < 4u; i++)
	{
		if (lanes[i] > maxValue)
		{
			maxValue = lanes[i];
		}
	}
#endif
	for (uint32_t i = 0; i < count; i++)
	{
		if (data[i] > maxValue)
		{
			maxValue = data[i];
		}
	}
	return maxValue;
}

} // namespace backend
} // namespace sgxl

#endif // SGXL_BACKEND_INDEX_SCAN_H
