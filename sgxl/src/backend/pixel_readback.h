#ifndef SGXL_BACKEND_PIXEL_READBACK_H
#define SGXL_BACKEND_PIXEL_READBACK_H

#include "utils/common_types.h"

// sgxl::readback - CPU-side glReadPixels conversion for the identity-mapped display
// surface. The display buffer is A8B8G8R8 in memory order R,G,B,A top-down; GL
// framebuffer coordinates are bottom-left origin. This module is SDK-free so the
// conversion/origin/row-length cases are host-tested by tools/pixelreadtest.
//
// Request normalization (front end): GL_RGB/GL_BGRA are converted to RGBA before the
// backend call; only RGBA8 is accepted here. m_rowLength is BYTES per destination row
// (0 = width*4); packAlignment is used only when rowLength == 0.

namespace sgxl
{

// COHERENCY: display surfaces are CDRAM; the official SDK docs
// (Tutorial/Memory_Management-Tutorial_e.pdf, "Memory Caching Modes") state CDRAM is
// always allocated uncached, so CPU reads always observe GPU writes and repeated
// readbacks need no cache maintenance. GPU/CPU-shared LPDDR blocks are NC allocations.
//
// Converts a window from 'source' (A8B8G8R8, top-down, sourcePitchPixels per row) into
// GL bottom-up RGBA8 rows. x/y are GL lower-left window coordinates; the rectangle must
// lie inside displayWidth x displayHeight. Returns false on invalid arguments.
bool convertA8B8G8R8ToRgba8(const void *source, uint32_t sourcePitchPixels, int32_t x,
	int32_t y, uint32_t width, uint32_t height, void *destination,
	uint32_t rowLengthBytes, uint32_t packAlignment, uint32_t displayWidth,
	uint32_t displayHeight);

} // namespace sgxl

#endif // SGXL_BACKEND_PIXEL_READBACK_H
