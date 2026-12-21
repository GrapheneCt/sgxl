#ifndef SGXL_SHADERS_VIEWPORT_WORDS_H
#define SGXL_SHADERS_VIEWPORT_WORDS_H

#include <stdint.h>
#include <string.h>

// MTE viewport word derivation shared by the program layer and host regressions.
//
// The six words are the hardware viewport transform:
//   [0] x offset, [1] x scale, [2] y offset, [3] y scale, [4] z offset bits, [5] z scale bits.
//
// The derivation encodes two GL semantics:
//   * the viewport is derived from the render-surface dimensions (so HalfHD/FullHD display
//     modes and arbitrary FBO sizes rasterise correctly instead of hard-coded 960x544 extents),
//   * the display surface is rendered flipped (GXM-style top-down memory: GL window y is mapped
//     as surfaceHeight - y - height and the y scale is negative) while off-screen framebuffers
//     (FBOs) stay unflipped with a positive y scale, which makes FBO-attached textures sample
//     with normal GL orientation (VitaGL default framebuffer semantics). The F16 render-target
//     path depends on this distinction.

namespace sgxl {
namespace shaders {

struct MteViewportInputs
{
	// Render-surface extent (already inclusive maxima; +1 is applied here).
	uint32_t m_regionXMax;
	uint32_t m_regionYMax;
	// 1 = current kick renders into an off-screen framebuffer (unflipped viewport).
	uint32_t m_surfaceIsFramebuffer;
	// glViewport snapshot (GL window coords, origin bottom-left). Ignored when invalid/zero.
	uint32_t m_viewportValid;
	int32_t m_viewportX;
	int32_t m_viewportY;
	uint32_t m_viewportWidth;
	uint32_t m_viewportHeight;
	// glDepthRange override (float bits); when m_viewportZValid the last two words are these.
	uint32_t m_viewportZValid;
	uint32_t m_viewportZOffsetBits;
	uint32_t m_viewportZScaleBits;
};

inline void buildMteViewportWords(const MteViewportInputs &inputs, uint32_t outWords[6])
{
	union FloatBits
	{
		float m_float;
		uint32_t m_bits;
	};
	const float surfaceWidth = (float)(inputs.m_regionXMax + 1u);
	const float surfaceHeight = (float)(inputs.m_regionYMax + 1u);
	float viewportX = 0.0f;
	float viewportY = 0.0f;
	float viewportWidth = surfaceWidth;
	float viewportHeight = surfaceHeight;
	if (inputs.m_viewportValid != 0u && inputs.m_viewportWidth != 0u &&
		inputs.m_viewportHeight != 0u)
	{
		// GL window coords have their origin at the bottom-left; the MTE viewport transform maps
		// NDC onto top-left framebuffer coordinates.
		viewportX = (float)inputs.m_viewportX;
		viewportWidth = (float)inputs.m_viewportWidth;
		viewportHeight = (float)inputs.m_viewportHeight;
		if (inputs.m_surfaceIsFramebuffer != 0u)
		{
			// Off-screen framebuffer: unflipped (positive y scale), so FBO-attached textures
			// sample with normal GL orientation.
			viewportY = (float)inputs.m_viewportY;
		}
		else
		{
			// Display surface: rendered flipped (GXM-style top-down memory).
			viewportY = surfaceHeight - (float)inputs.m_viewportY - (float)inputs.m_viewportHeight;
		}
	}
	const float halfWidth = 0.5f * viewportWidth;
	const float halfHeight = 0.5f * viewportHeight;
	FloatBits converted;
	converted.m_float = viewportX + halfWidth;
	outWords[0] = converted.m_bits;
	converted.m_float = halfWidth;
	outWords[1] = converted.m_bits;
	converted.m_float = viewportY + halfHeight;
	outWords[2] = converted.m_bits;
	converted.m_float = inputs.m_surfaceIsFramebuffer != 0u ? halfHeight : -halfHeight;
	outWords[3] = converted.m_bits;
	outWords[4] = 0x3F000000u; // 0.5f
	outWords[5] = 0x3F000000u; // 0.5f
	if (inputs.m_viewportZValid != 0u)
	{
		// glDepthRange: override the default 0..1 depth-range viewport transform.
		outWords[4] = inputs.m_viewportZOffsetBits;
		outWords[5] = inputs.m_viewportZScaleBits;
	}
}

} // namespace shaders
} // namespace sgxl

#endif // SGXL_SHADERS_VIEWPORT_WORDS_H
