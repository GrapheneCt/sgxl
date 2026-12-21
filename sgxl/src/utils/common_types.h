#ifndef SGXL_UTILS_COMMON_TYPES_H
#define SGXL_UTILS_COMMON_TYPES_H

#include <stdint.h>
#include <stddef.h>

// Baseline types and small helpers shared by all sgxl modules. Header-only: this is
// included nearly everywhere inside the library for zero runtime cost.

namespace sgxl {

// Device virtual address as seen by the GPU (32 bit on SGX543/PSP2).
typedef uint32_t GpuAddress;

// Opaque backend handle (texture, program, render target, sync object, ...).
typedef uint32_t Handle;

static const uint32_t kInvalidGpuAddress = 0xFFFFFFFFu;
static const uint32_t kInvalidHandle = 0xFFFFFFFFu;

// Number of GL1 texture coordinate / vertex-texture units supported by the fixed
// function path.
static const uint32_t kMaxVertexTextureUnits = 4;
static const uint32_t kMaxFfpTextureUnits = 3;

template <typename T>
inline T alignUp(T value, uint32_t alignment)
{
	return (T)(((uint32_t)value + (alignment - 1u)) & ~(alignment - 1u));
}

template <typename T>
inline T alignDown(T value, uint32_t alignment)
{
	return (T)((uint32_t)value & ~(alignment - 1u));
}

inline bool isAligned(uint32_t value, uint32_t alignment)
{
	return (value & (alignment - 1u)) == 0;
}

inline bool isAlignedPtr(const void *pointer, uint32_t alignment)
{
	// uintptr_t keeps this host-buildable (PC regressions) while being identical to the
	// 32-bit Vita pointer arithmetic in the target build.
	return (((uintptr_t)pointer) & (alignment - 1u)) == 0;
}

template <typename T>
inline T minValue(T lhs, T rhs)
{
	return lhs < rhs ? lhs : rhs;
}

template <typename T>
inline T maxValue(T lhs, T rhs)
{
	return lhs > rhs ? lhs : rhs;
}

template <typename T>
inline T clampValue(T value, T low, T high)
{
	return value < low ? low : (value > high ? high : value);
}

// Base class for objects that own resources and must never be copied implicitly.
class NonCopyable
{
protected:

	NonCopyable()
	{
	}

	~NonCopyable()
	{
	}

private:

	NonCopyable(const NonCopyable &);
	NonCopyable &operator =(const NonCopyable &);
};

} // namespace sgxl

// Compile-time array size.
#define SGXL_ARRAY_COUNT(array) (sizeof(array) / sizeof((array)[0]))

// Silences unused-argument warnings in stub/placeholder code.
#define SGXL_UNUSED(value) ((void)(value))

// Byte offset of a member (no RTTI/offsetof limitations for non-POD use).
#define SGXL_OFFSETOF(type, member) ((uint32_t)(&(((type *)0)->member)))

// Force-inline helper; keeps the cheap utils from generating stack frames.
#if defined(__SNC__)
#define SGXL_FORCE_INLINE inline __attribute__((always_inline))
#else
#define SGXL_FORCE_INLINE __forceinline
#endif

#endif // SGXL_UTILS_COMMON_TYPES_H
