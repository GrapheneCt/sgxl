#ifndef SGXL_CORE_READBACK_H
#define SGXL_CORE_READBACK_H

#include "utils/common_types.h"

// glReadPixels front-end validation (host-testable, no backend/SDK dependency).
//
// The GL front end normalizes the supported readback paths here and only then calls
// IBackend::readPixels(). Keeping the argument/packing rules in a plain module lets the
// host tests (tests/host/frontend_readpixels_test.cpp) cover them without a
// console: the backend contract is documented in backend_api.h and GL_API_STATUS §7.

namespace sgxl {

enum ReadPixelsValidationResult
{
	kReadPixelsValidationOk = 0,
	kReadPixelsValidationInvalidOperation
};

struct ReadPixelsRequest
{
	int32_t m_x;
	int32_t m_y;
	int32_t m_width;
	int32_t m_height;
	uint32_t m_format;             // GL_RGBA / GL_RGB / GL_BGRA / GL_BGR / GL_RED / GL_R8 /
	                               // GL_RG / GL_RG8 / GL_DEPTH_COMPONENT / GL_STENCIL_INDEX /
	                               // GL_DEPTH_STENCIL
	uint32_t m_type;               // GL_UNSIGNED_BYTE / GL_UNSIGNED_SHORT_5_6_5 /
	                               // GL_UNSIGNED_SHORT_4_4_4_4 / GL_UNSIGNED_SHORT_5_5_5_1 /
	                               // GL_UNSIGNED_INT_8_8_8_8_REV / GL_UNSIGNED_SHORT / GL_FLOAT
	uint32_t m_packAlignment;      // 1 / 2 / 4 / 8
	uint32_t m_packRowLength;      // GL_PACK_ROW_LENGTH in pixels (0 = width)
};

struct ReadPixelsLayout
{
	uint32_t m_components;   // 3 for GL_RGB, 4 for GL_RGBA, 1 for GL_DEPTH_COMPONENT
	uint32_t m_elementBytes; // 1 for UNORM8 colour, 2/4 for packed/depth (USHORT/FLOAT)
	uint32_t m_pixelBytes;   // destination bytes per pixel (components*elementBytes, except
	                         // packed types: RGB565/4444/5551 = 2, BGRA U8U8U8U8_REV = 4)
	uint32_t m_rowLength;    // pixels used per row (packRowLength or width; 0-sized allowed)
	uint32_t m_rowBytes;     // destination row stride incl. GL_PACK_ALIGNMENT padding
	uint32_t m_byteCount;    // total destination bytes (rowBytes * height)
};

// Validates a glReadPixels request: supported format/type, non-negative extents, pack
// alignment in {1,2,4,8}, rowLength >= width when set, and no 32-bit overflow. A zero
// width or height is a valid no-op (byteCount 0).
ReadPixelsValidationResult validateReadPixels(const ReadPixelsRequest &request,
	ReadPixelsLayout *outLayout);

// Byte stride for the intermediate RGBA8 read used to implement GL_RGB requests
// (IBackend::readPixels only accepts GL_RGBA). Rows are aligned to GL_PACK_ALIGNMENT.
uint32_t getRgbaReadRowBytes(uint32_t width, uint32_t alignment);

} // namespace sgxl

#endif // SGXL_CORE_READBACK_H
