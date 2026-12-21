#ifndef SGXL_BACKEND_HALF_FLOAT_H
#define SGXL_BACKEND_HALF_FLOAT_H

#include <stdint.h>
#include <string.h>

// IEEE 754 half-float conversion helpers shared by the backend upload paths and host
// tests. Header-only so both the PSVita build and host unit tests use the exact same
// conversion math (no Vita SDK dependency).

namespace sgxl {

inline uint16_t floatToHalf(float value)
{
	uint32_t bits = 0u;
	memcpy(&bits, &value, sizeof(bits));
	const uint32_t sign = (bits >> 16u) & 0x8000u;
	int32_t exponent = (int32_t)((bits >> 23u) & 0xFFu) - 127 + 15;
	uint32_t mantissa = bits & 0x7FFFFFu;
	if (exponent <= 0)
	{
		if (exponent < -10)
		{
			return (uint16_t)sign;
		}
		mantissa = (mantissa | 0x800000u) >> (uint32_t)(1 - exponent);
		return (uint16_t)(sign | (mantissa >> 13u));
	}
	if (exponent >= 31)
	{
		return (uint16_t)(sign | 0x7C00u);
	}
	return (uint16_t)(sign | ((uint32_t)exponent << 10u) | (mantissa >> 13u));
}

inline float halfToFloat(uint16_t value)
{
	const uint32_t sign = (uint32_t)(value & 0x8000u) << 16u;
	const uint32_t exponent = (uint32_t)((value >> 10u) & 0x1Fu);
	const uint32_t mantissa = (uint32_t)(value & 0x3FFu);
	uint32_t bits = 0u;
	if (exponent == 0u)
	{
		if (mantissa == 0u)
		{
			bits = sign;
		}
		else
		{
			// Denormal: normalize into a binary32 normal number.
			uint32_t exp = 127u - 15u + 1u;
			uint32_t frac = mantissa;
			while ((frac & 0x400u) == 0u)
			{
				frac <<= 1u;
				exp--;
			}
			bits = sign | (exp << 23u) | ((frac & 0x3FFu) << 13u);
		}
	}
	else if (exponent == 31u)
	{
		bits = sign | 0x7F800000u | (mantissa << 13u);
	}
	else
	{
		bits = sign | ((exponent + (127u - 15u)) << 23u) | (mantissa << 13u);
	}
	float result = 0.0f;
	memcpy(&result, &bits, sizeof(result));
	return result;
}

} // namespace sgxl

#endif // SGXL_BACKEND_HALF_FLOAT_H
