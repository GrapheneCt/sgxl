#include "core/readback.h"

#include <string.h>

#include "sgxl/enums.h"

namespace sgxl {

ReadPixelsValidationResult validateReadPixels(const ReadPixelsRequest &request,
	ReadPixelsLayout *outLayout)
{
	if (outLayout == 0)
	{
		return kReadPixelsValidationInvalidOperation;
	}
	memset(outLayout, 0, sizeof(*outLayout));

	uint32_t components = 0;
	uint32_t elementBytes = 1;
	uint32_t pixelBytes = 0;
	const bool depthRequest = request.m_format == GL_DEPTH_COMPONENT;
	const bool stencilRequest = request.m_format == GL_STENCIL_INDEX;
	const bool depthStencilRequest = request.m_format == GL_DEPTH_STENCIL;
	if (stencilRequest)
	{
		// Stencil readback: one byte per pixel (GL_UNSIGNED_BYTE).
		if (request.m_type != GL_UNSIGNED_BYTE)
		{
			return kReadPixelsValidationInvalidOperation;
		}
		components = 1;
		elementBytes = 1;
	}
	else if (depthStencilRequest)
	{
		// Packed depth/stencil readback: GL_UNSIGNED_INT_24_8 (stencil [31:24], depth [23:0]).
		if (request.m_type != GL_UNSIGNED_INT_24_8)
		{
			return kReadPixelsValidationInvalidOperation;
		}
		components = 1;
		elementBytes = 4;
	}
	else if (depthRequest)
	{
		// Depth readback: GL_UNSIGNED_SHORT (D16 raw) or GL_FLOAT (normalized 0..1).
		if (request.m_type == GL_UNSIGNED_SHORT)
		{
			elementBytes = 2;
		}
		else if (request.m_type == GL_FLOAT)
		{
			elementBytes = 4;
		}
		else
		{
			return kReadPixelsValidationInvalidOperation;
		}
		components = 1;
	}
	else
	{
		// Colour readback. UNORM8 is accepted for every colour format; the packed 16/32-bit
		// types are accepted for the exact format/type pairings GL and VitaGL define.
		const bool isRgba = request.m_format == GL_RGBA || request.m_format == GL_RGBA8;
		const bool isRgb = request.m_format == GL_RGB || request.m_format == GL_RGB8;
		const bool isBgra = request.m_format == GL_BGRA;
		const bool isBgr = request.m_format == GL_BGR;
		const bool isRed = request.m_format == GL_RED || request.m_format == GL_R8;
		const bool isRg = request.m_format == GL_RG || request.m_format == GL_RG8;
		if (isRgba) { components = 4; }
		else if (isRgb) { components = 3; }
		else if (isBgra) { components = 4; }
		else if (isBgr) { components = 3; }
		else if (isRed) { components = 1; }
		else if (isRg) { components = 2; }
		else
		{
			return kReadPixelsValidationInvalidOperation;
		}
		if (request.m_type == GL_UNSIGNED_BYTE)
		{
			elementBytes = 1;
			pixelBytes = components;
		}
		else if (request.m_type == GL_UNSIGNED_SHORT_5_6_5 && isRgb)
		{
			elementBytes = 2;
			pixelBytes = 2;
		}
		else if (request.m_type == GL_UNSIGNED_SHORT_4_4_4_4 && isRgba)
		{
			elementBytes = 2;
			pixelBytes = 2;
		}
		else if (request.m_type == GL_UNSIGNED_SHORT_5_5_5_1 && isRgba)
		{
			elementBytes = 2;
			pixelBytes = 2;
		}
		else if (request.m_type == GL_UNSIGNED_INT_8_8_8_8_REV && isBgra)
		{
			elementBytes = 4;
			pixelBytes = 4;
		}
		else if (isRgba && request.m_type == GL_FLOAT) // GL_FLOAT (F16 FBO readback)
		{
			elementBytes = 4;
			pixelBytes = 16;
		}
		else if (isRgba && (request.m_type == GL_HALF_FLOAT_OES || request.m_type == GL_HALF_FLOAT))
		{
			// GL_HALF_FLOAT_OES / GL_HALF_FLOAT (F16 FBO readback)
			elementBytes = 2;
			pixelBytes = 8;
		}
		else
		{
			return kReadPixelsValidationInvalidOperation;
		}
	}
	if (pixelBytes == 0u)
	{
		pixelBytes = components * elementBytes;
	}
	if (request.m_packAlignment != 1u && request.m_packAlignment != 2u
		&& request.m_packAlignment != 4u && request.m_packAlignment != 8u)
	{
		return kReadPixelsValidationInvalidOperation;
	}
	if (request.m_width < 0 || request.m_height < 0)
	{
		return kReadPixelsValidationInvalidOperation;
	}

	const uint32_t width = (uint32_t)request.m_width;
	const uint32_t height = (uint32_t)request.m_height;
	uint32_t rowLength = request.m_packRowLength;
	if (rowLength == 0)
	{
		rowLength = width;
	}
	else if (rowLength < width)
	{
		// GL_PACK_ROW_LENGTH must be >= width when set.
		return kReadPixelsValidationInvalidOperation;
	}

	// GL row alignment: each row starts aligned to GL_PACK_ALIGNMENT relative to the
	// buffer start. With GL_PACK_ROW_LENGTH the row length is in pixels.
	const uint64_t rowPixels = (uint64_t)rowLength * pixelBytes;
	const uint64_t rowBytes64 = ((rowPixels + (request.m_packAlignment - 1u))
		/ request.m_packAlignment) * request.m_packAlignment;
	if (rowBytes64 > 0xFFFFFFFFull)
	{
		return kReadPixelsValidationInvalidOperation;
	}
	const uint64_t byteCount64 = rowBytes64 * height;
	if (byteCount64 > 0xFFFFFFFFull)
	{
		return kReadPixelsValidationInvalidOperation;
	}

	outLayout->m_components = components;
	outLayout->m_elementBytes = elementBytes;
	outLayout->m_pixelBytes = pixelBytes;
	outLayout->m_rowLength = rowLength;
	outLayout->m_rowBytes = (uint32_t)rowBytes64;
	outLayout->m_byteCount = (uint32_t)byteCount64;
	return kReadPixelsValidationOk;
}

uint32_t getRgbaReadRowBytes(uint32_t width, uint32_t alignment)
{
	if (alignment == 0)
	{
		alignment = 1;
	}
	const uint64_t rowPixels = (uint64_t)width * 4u;
	return (uint32_t)(((rowPixels + (alignment - 1u)) / alignment) * alignment);
}

} // namespace sgxl
