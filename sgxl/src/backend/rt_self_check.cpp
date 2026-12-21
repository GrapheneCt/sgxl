#include "backend/rt_self_check.h"

#include "utils/dbg.h"

#include <string.h>

namespace sgxl {

namespace {
uint32_t s_quiet = 0;
}

void setRenderTargetSelfCheckQuiet(uint32_t quiet)
{
	s_quiet = quiet;
}

uint32_t isRenderTargetSelfCheckQuiet()
{
	return s_quiet;
}

uint32_t getRenderTargetFormatBytesPerPixel(uint32_t format)
{
	// Base format occupies the high byte of the format value (SGXL_TEXTURE_FORMAT_*,
	// docs/recon/07 section 1.5 and include/sgxl/sgxl_hw_formats.h).
	switch (format & 0xFF000000u)
	{
		case 0x00000000u: return 1; // U8
		case 0x01000000u: return 1; // S8
		case 0x02000000u: return 2; // U4U4U4U4
		case 0x03000000u: return 2; // U8U3U3U2
		case 0x04000000u: return 2; // U1U5U5U5
		case 0x05000000u: return 2; // U5U6U5
		case 0x07000000u: return 2; // U8U8
		case 0x08000000u: return 2; // S8S8
		case 0x0C000000u: return 4; // U8U8U8U8 / A8B8G8R8
		case 0x0D000000u: return 4; // S8S8S8S8
		case 0x0E000000u: return 4; // U2U10U10U10
		case 0x12000000u: return 4; // F32
		case 0x13000000u: return 4; // F32M
		case 0x14000000u: return 4; // X8S8S8U8
		case 0x15000000u: return 4; // X8U24
		case 0x19000000u: return 4; // SE5M9M9M9
		case 0x1B000000u: return 8; // F16F16F16F16
		case 0x1E000000u: return 8; // F32F32
		case 0x98000000u: return 4; // U8U8U8 (24-bit packed, 4-byte granularity)
		default:
			// Unknown/representational formats are treated as 4 bpp (retail driver
			// behaviour); this is a diagnostic, not a failure.
			if (s_quiet == 0)
			{
				SGXL_LOG_WARN("sgxl::RenderTarget: unknown format 0x%08X, assuming 4 bpp",
					format);
			}
			return 4;
	}
}

namespace {

// One layout case: builds RtLayoutParams the same way RenderTarget::buildLayoutParams
// does for a display target, then validates/computes. Returns false on failure.
bool checkLayoutCase(const RtLayoutConstants &constants, uint32_t width, uint32_t height,
	uint32_t msaaMode, uint32_t scenesPerFrame, uint32_t expectedNumRTData,
	uint32_t expectedMaxQueued)
{
	uint32_t samplesX = 1;
	uint32_t samplesY = 1;
	if (!msaaModeSampleCounts(msaaMode, &samplesX, &samplesY))
	{
		return true; // builder must reject it (e.g. mode 3)
	}

	RtLayoutParams params;
	memset(&params, 0, sizeof(params));
	params.m_width = width;
	params.m_height = height;
	params.m_msaaSamplesX = samplesX;
	params.m_msaaSamplesY = samplesY;
	params.m_numRTData = scenesPerFrame * 2u;
	params.m_maxQueuedRenders = scenesPerFrame * 3u;
	params.m_customMacrotileCounts = 0;

	if (!validateRtLayoutParams(params))
	{
		return false;
	}

	uint32_t size = 0;
	RtLayoutDetail detail;
	memset(&detail, 0, sizeof(detail));
	if (!computeRenderTargetMemSize(params, constants, &size, &detail))
	{
		return false;
	}
	if (size == 0 || size != detail.m_total)
	{
		return false;
	}
	if (params.m_numRTData != expectedNumRTData ||
		params.m_maxQueuedRenders != expectedMaxQueued)
	{
		return false;
	}
	// Display-recognised dimensions: 960x544 must produce 32-pixel tile counts 30/17.
	if (width == 960 && height == 544)
	{
		if (detail.m_tilesX != 30u || detail.m_tilesY != 17u)
		{
			return false;
		}
	}
	return true;
}

} // namespace

uint32_t runRenderTargetLayoutSelfChecks(const RtLayoutConstants &constants)
{
	uint32_t failures = 0;
	const uint32_t previousQuiet = s_quiet;
	s_quiet = 1; // expected-rejection cases: counted, not logged as hardware errors

	// Format base -> bytes per pixel (docs/recon/07 section 1.5). Unknown formats map
	// to 4 bpp (diagnostic only, never a failure).
	if (getRenderTargetFormatBytesPerPixel(0x0C000000u) != 4 ||
		getRenderTargetFormatBytesPerPixel(0x05000000u) != 2 ||
		getRenderTargetFormatBytesPerPixel(0x1B000000u) != 8 ||
		getRenderTargetFormatBytesPerPixel(0xDEADBEEFu) != 4)
	{
		failures++;
	}

	// Default display target: 960x544, no MSAA, one scene per frame.
	if (!checkLayoutCase(constants, 960, 544, 0, 1, 2, 3))
	{
		failures++;
	}
	// MSAA display targets: 2x (1x2 sample grid) and 4x (2x2), one scene per frame.
	if (!checkLayoutCase(constants, 960, 544, 1, 1, 2, 3) ||
		!checkLayoutCase(constants, 960, 544, 2, 1, 2, 3))
	{
		failures++;
	}

	// Expected rejections must NOT increment the failure count when they behave as
	// specified; each is a boolean contract.
	RtLayoutParams params;
	memset(&params, 0, sizeof(params));
	params.m_width = 0;
	params.m_height = 544;
	params.m_msaaSamplesX = 1;
	params.m_msaaSamplesY = 1;
	params.m_numRTData = 2;
	params.m_maxQueuedRenders = 3;
	if (validateRtLayoutParams(params))
	{
		failures++; // zero width must be rejected
	}

	memset(&params, 0, sizeof(params));
	params.m_width = 960;
	params.m_height = 544;
	params.m_msaaSamplesX = 5;
	params.m_msaaSamplesY = 1;
	params.m_numRTData = 2;
	params.m_maxQueuedRenders = 3;
	if (validateRtLayoutParams(params))
	{
		failures++; // invalid sample count must be rejected
	}

	memset(&params, 0, sizeof(params));
	params.m_width = 960;
	params.m_height = 544;
	params.m_msaaSamplesX = 1;
	params.m_msaaSamplesY = 1;
	params.m_numRTData = 0;
	params.m_maxQueuedRenders = 3;
	if (validateRtLayoutParams(params))
	{
		failures++; // zero numRTData must be rejected
	}

	// Formula sanity: a larger target is not smaller than a smaller one.
	uint32_t smallSize = 0;
	uint32_t largeSize = 0;
	memset(&params, 0, sizeof(params));
	params.m_width = 480;
	params.m_height = 272;
	params.m_msaaSamplesX = 1;
	params.m_msaaSamplesY = 1;
	params.m_numRTData = 2;
	params.m_maxQueuedRenders = 3;
	if (!computeRenderTargetMemSize(params, constants, &smallSize, 0))
	{
		failures++;
	}
	params.m_width = 960;
	params.m_height = 544;
	if (!computeRenderTargetMemSize(params, constants, &largeSize, 0))
	{
		failures++;
	}
	if (smallSize == 0 || largeSize <= smallSize)
	{
		failures++;
	}

	s_quiet = previousQuiet;
	return failures;
}

} // namespace sgxl
