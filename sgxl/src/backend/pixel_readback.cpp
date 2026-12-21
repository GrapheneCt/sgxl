#include "backend/pixel_readback.h"

#include "utils/dbg.h"

namespace sgxl {

namespace {

uint32_t alignUp(uint32_t value, uint32_t alignment)
{
	return (value + alignment - 1u) & ~(alignment - 1u);
}

} // namespace

bool convertA8B8G8R8ToRgba8(const void *source, uint32_t sourcePitchPixels, int32_t x,
	int32_t y, uint32_t width, uint32_t height, void *destination,
	uint32_t rowLengthBytes, uint32_t packAlignment, uint32_t displayWidth,
	uint32_t displayHeight)
{
	if (source == 0 || destination == 0 || sourcePitchPixels == 0 || width == 0 ||
		height == 0 || x < 0 || y < 0)
	{
		SGXL_LOG_ERROR("sgxl::readback: invalid readPixels arguments");
		return false;
	}
	if ((uint64_t)(uint32_t)x + width > displayWidth ||
		(uint64_t)(uint32_t)y + height > displayHeight)
	{
		SGXL_LOG_ERROR("sgxl::readback: readPixels rect %d,%d %ux%u outside %ux%u",
			x, y, width, height, displayWidth, displayHeight);
		return false;
	}
	if (packAlignment != 1u && packAlignment != 2u && packAlignment != 4u &&
		packAlignment != 8u)
	{
		SGXL_LOG_ERROR("sgxl::readback: unsupported pack alignment %u", packAlignment);
		return false;
	}

	const uint32_t rowStrideBytes = rowLengthBytes != 0u ? rowLengthBytes :
		alignUp(width * 4u, packAlignment);
	if (rowLengthBytes != 0u && rowLengthBytes < width * 4u)
	{
		SGXL_LOG_ERROR("sgxl::readback: row length %u < width*4 (%u)",
			rowLengthBytes, width * 4u);
		return false;
	}
	const uint64_t required = (uint64_t)(height - 1u) * rowStrideBytes + width * 4u;
	if (required > 0x7FFFFFFFu)
	{
		SGXL_LOG_ERROR("sgxl::readback: destination size overflow");
		return false;
	}

	const uint32_t *sourcePixels = (const uint32_t *)source;
	uint8_t *destinationBytes = (uint8_t *)destination;
	for (uint32_t row = 0; row < height; row++)
	{
		// GL row 0 is the window's bottom row; the display surface is top-down.
		const uint32_t sourceRow = displayHeight - 1u - ((uint32_t)y + row);
		const uint32_t *sourceLine = sourcePixels + sourceRow * sourcePitchPixels;
		uint8_t *destinationLine = destinationBytes + row * rowStrideBytes;
		for (uint32_t col = 0; col < width; col++)
		{
			const uint32_t pixel = sourceLine[(uint32_t)x + col];
			// A8B8G8R8 little-endian memory order: R, G, B, A.
			const uint32_t r = pixel & 0xFFu;
			const uint32_t g = (pixel >> 8) & 0xFFu;
			const uint32_t b = (pixel >> 16) & 0xFFu;
			const uint32_t a = (pixel >> 24) & 0xFFu;
			uint8_t *out = destinationLine + col * 4u;
			out[0] = (uint8_t)r;
			out[1] = (uint8_t)g;
			out[2] = (uint8_t)b;
			out[3] = (uint8_t)a;
		}
	}
	return true;
}

} // namespace sgxl
