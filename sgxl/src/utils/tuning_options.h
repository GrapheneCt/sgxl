#ifndef SGXL_UTILS_TUNING_OPTIONS_H
#define SGXL_UTILS_TUNING_OPTIONS_H

// Fine-grain GPU/resource tuning limits and sanitizers shared by SgxlOptions parsing,
// the Driver and the RenderBackend. Host-testable: no SDK headers are included here.
//
// Defaults are applied explicitly by sgxlInitOptions(); there is no implicit "0 selects the
// default" rule. Zero/negative/out-of-range requests below the documented minimum are clamped
// to the minimum and reported as "adjusted" so callers can log a warning (never silently
// trusted). PVR apphint analogues are noted next to each limit; sgxl's own staging knobs have
// no PVR equivalent.

#include <stdint.h>

namespace sgxl {
namespace tuning {

struct SizeLimit
{
	uint32_t m_defaultValue;
	uint32_t m_minValue;
	uint32_t m_maxValue;
	uint32_t m_alignment;
};

struct RangeLimit
{
	uint32_t m_defaultValue;
	uint32_t m_minValue;
	uint32_t m_maxValue;
};

static const uint32_t kKiB = 1024u;
static const uint32_t kMiB = 1024u * 1024u;

// PVR parameter buffer size. The SDK default (gxm/init.h:35) uses
// 16 MiB (usable 15.5 MiB after the 512 KiB hardware reserve); Default: 16 MiB.
static const SizeLimit kParameterBufferSize = { 16u * kMiB, 1u * kMiB, 16u * kMiB, 256u * kKiB };
// PVR apphint ui32DriverMemorySize (retail GXM 1 MiB; PVR apphint default 4 MiB).
static const SizeLimit kDriverMemorySize = { 1u * kMiB, 1u * kMiB, 8u * kMiB, 4u * kKiB };
// sgxl VDM kick stream (4 ring slots, 16 KiB per slot at the default). Larger values allow
// bigger single kicks; must stay a multiple of 4 * 16 KiB for clean ring slots.
static const SizeLimit kVdmStreamSize = { 64u * kKiB, 32u * kKiB, 1u * kMiB, 16u * kKiB };
// sgxl per-frame client vertex/index staging (PVR vertex-buffer growth analog).
static const SizeLimit kFrameStagingSize = { 2u * kMiB, 256u * kKiB, 32u * kMiB, 4u * kKiB };
// sgxl texture upload / PTLA staging.
static const SizeLimit kUploadStagingSize = { 256u * kKiB, 64u * kKiB, 8u * kMiB, 4u * kKiB };
// sgxl per-draw PDS/state staging (needed for high-draw one-shot kicks).
static const SizeLimit kPdsStagingSize = { 64u * kKiB, 16u * kKiB, 1u * kMiB, 4u * kKiB };
// PVR apphint ui32PrimitiveSplitThreshold (default 1000, hardware 16-bit field).
static const RangeLimit kPrimitiveSplitThreshold = { 1000u, 1u, 65535u };
// PVR apphint ui32MaxDrawCallsPerCore (default 0 = hardware default, 16-bit field).
static const RangeLimit kMaxDrawCallsPerCore = { 0u, 0u, 65535u };

inline uint32_t sanitizeSize(int32_t requested, const SizeLimit &limit, bool *adjusted)
{
	bool changed = false;
	uint64_t value = 0;
	if (requested <= 0)
	{
		// No implicit default: a non-positive request is below the minimum and is clamped.
		value = limit.m_minValue;
		changed = true;
	}
	else
	{
		value = (uint64_t)(uint32_t)requested;
		if (value < limit.m_minValue)
		{
			value = limit.m_minValue;
			changed = true;
		}
		if (value > limit.m_maxValue)
		{
			value = limit.m_maxValue;
			changed = true;
		}
		const uint64_t alignment = limit.m_alignment;
		value = (value + alignment - 1u) & ~(alignment - 1u);
		if (value > limit.m_maxValue)
		{
			value = limit.m_maxValue;
			changed = true;
		}
		if (value != (uint64_t)(uint32_t)requested)
		{
			changed = true;
		}
	}
	if (adjusted != 0)
	{
		*adjusted = changed;
	}
	return (uint32_t)value;
}

inline uint32_t sanitizeRange(int32_t requested, const RangeLimit &limit, bool *adjusted)
{
	bool changed = false;
	uint32_t value = 0u;
	if (requested <= 0)
	{
		// 0 is valid only when the range itself includes 0 (e.g. max_draw_calls_per_core);
		// otherwise the request is clamped to the minimum (no implicit default).
		value = limit.m_minValue;
		changed = (requested != 0) || (limit.m_minValue != 0u);
	}
	else
	{
		value = (uint32_t)requested;
		if (value < limit.m_minValue)
		{
			value = limit.m_minValue;
			changed = true;
		}
		if (value > limit.m_maxValue)
		{
			value = limit.m_maxValue;
			changed = true;
		}
		if (value != (uint32_t)requested)
		{
			changed = true;
		}
	}
	if (adjusted != 0)
	{
		*adjusted = changed;
	}
	return value;
}

} // namespace tuning
} // namespace sgxl

#endif // SGXL_UTILS_TUNING_OPTIONS_H
