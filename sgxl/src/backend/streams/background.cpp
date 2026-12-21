#include "backend/streams/background.h"

#include <string.h>

#include "utils/dbg.h"

namespace sgxl
{
namespace streams
{

namespace
{

void zeroBytes(void *memory, uint32_t size)
{
	// Background/colour-surface words are zeroed on every frame bundle build.
	if (memory != 0 && size != 0u)
	{
		memset(memory, 0, size);
	}
}

uint32_t log2Floor(uint32_t value)
{
	uint32_t result = 0;
	while (value > 1u)
	{
		value >>= 1;
		result++;
	}

	return result;
}

// pds_sce.c:66-78: PDS state words for a (vertex/filter, fragment/texture) program pair.
void writePdsStateWords(uint32_t *words, uint32_t vertexAddress, uint32_t vertexSize,
	uint32_t fragmentAddress, uint32_t fragmentSize, uint32_t flags)
{
	words[0] = ((vertexAddress << 1) >> 5) | ((vertexSize >> 4) << 27);
	words[1] = (((int32_t)vertexAddress < 0) ? 0x4000u : 0u) | flags |
		(((int32_t)fragmentAddress < 0) ? 0x2000u : 0u);
	words[2] = ((fragmentAddress << 1) >> 5) | ((fragmentSize >> 4) << 27);
}

} // namespace

ColorSurfaceWords buildColorSurfaceWords(uint32_t width, uint32_t height,
	uint32_t stridePixels, GpuAddress dataAddress, uint32_t outputMode,
	uint32_t colorFormat, uint32_t scaleMode)
{
	// surface.c:169-177, masks surface.c:20-30. SCE_GXM_COLOR_FORMAT_A8B8G8R8 is the
	// legacy alias of SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR (SDK gxm/constants.h:385) and its
	// value is 0x00000000 (U8U8U8U8 base 0x00000000 | ABGR swizzle 0x00000000), so the
	// format word carries no base-format bits: outputMode | PBE_ENABLE only.
	ColorSurfaceWords words;
	zeroBytes(&words, sizeof(words));
	words.m_reserved = 0;
	words.m_clipMax = (width - 1u) | ((height - 1u) << 12);
	// GXM_COLOR0_ENABLED | scale mode. MSAA render targets use the PBE downscale resolve
	// (SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE = 1; libgxm surface.c:27/171): the colour
	// surface stays pixel-rate and PBE resolves samples on tile store. An sRGB render target
	// (GL_SRGB8_ALPHA8 FBO colour attachment) uses the same U8U8U8U8 surface with gamma
	// correction on pixel write: PBE converts the shader's linear output to sRGB-encoded bytes
	// (SCE_GXM_COLOR_SURFACE_GAMMA_BGR = 0x1000 for the ABGR byte order), which the sRGB
	// texture read then decodes again.
	words.m_control = 0x00000004u | (scaleMode & 3u);
	if (colorFormat == 2u)
	{
		words.m_control |= 0x00001000u;
	}
	words.m_clipMin = (log2Floor((width + 15u) >> 4) << 24) |
		(log2Floor((height + 15u) >> 4) << 28);
	// The generated EOT USSE path loads the raw PBE S0LO format word, not GXM's logical colour
	// format: PVR_PSP2 codegen/pixfmts/sgx543pixfmts.h gives
	//   ABGR16F -> EURASIA_PIXELBES0LO_PACKMODE_EXTMODE2_F16F16F16F16 | SWIZ_ARGB
	//   ABGR8888 -> PACKMODE_U8888 | SWIZ_ABGR (== 0, matching the A8 path below).
	// EXT_MODE2 is (2 << 23) and SWIZ_ARGB is (1 << 20), so the F16 base word is 0x01100000.
	// U8_R (GL_RED colour target): PACKMODE_EXTMODE1_U8 | SWIZ_R = 0x80800000
	// (sgxdefs.h PIXELBES0LO: PMODEEXT_MODE1 <<23 | PACKMODE 8<<28; SWIZ_R=0).
	// For A8B8G8R8 the extra 0x0C000000 bits are the U8U8U8U8 colour-surface type: the
	// API-level A8B8G8R8 enum is U8U8U8U8_ABGR = 0x00000000 (no base-format bits), and with
	// 0x00000000 the EOT path makes the PBE stop writing entirely (whole buffer stays
	// stale, no fault/error), while 0x0C000000 renders correctly.
	const uint32_t baseFormat = colorFormat == 1u ? 0x01000000u
		: (colorFormat == 3u ? 0x80800000u : 0u);
	words.m_format = outputMode | 0x00010000u /*PBE_ENABLE*/ | baseFormat |
		(colorFormat == 3u ? 0u : (0x0C000000u & 0xf1b00000u));
	words.m_data = (uint32_t)dataAddress & ~3u;
	words.m_stride = (((stridePixels + 1u) >> 1) - 1u) & 0x3fffu;
	return words;
}

bool BackgroundObjectBuilder::initialize(const BackgroundObjectOps &ops)
{
	m_ops = ops;
	m_state = 1;
	return true;
}

void BackgroundObjectBuilder::terminate()
{
	zeroBytes(&m_ops, sizeof(m_ops));
	m_state = 0;
}

bool BackgroundObjectBuilder::isInitialized() const
{
	return m_state != 0;
}

bool BackgroundObjectBuilder::build(const BackgroundObjectParams &params,
	const UsseHeapInfo &heaps, BackgroundObjectBundle *bundle)
{
	if (bundle == 0)
	{
		return false;
	}

	// Regardless of whether the builder is initialized, the caller's output bundle must end up
	// invalid on failure: KickBuilder consumes bundle->m_valid and must never see stale data
	// from a previous frame if a caller ignores the return value.
	zeroBytes(bundle, sizeof(*bundle));
	if (m_state == 0)
	{
		return false;
	}
	bundle->m_colorEnabled = 1;
	bundle->m_bgWidth = params.m_width;
	bundle->m_bgHeight = params.m_height;
	bundle->m_zlsControl = 0; // background object carries no depth/stencil state
	bundle->m_ispBGObjDepth = 0x3f800000u;
	bundle->m_ispBGObj = (1u << 12) | (1u << 16); // mask+bgtag enable placeholder
	bundle->m_ispSceneBGObj = 0;

	bundle->m_surface = buildColorSurfaceWords(params.m_width, params.m_height,
		params.m_stridePixels, params.m_colorDataAddress, params.m_outputMode);

	if (params.m_samples > 1 || params.m_outputRegisterSize != 0)
	{
		SGXL_LOG_WARN("sgxl::BackgroundObject: only samples=1 half4 clear is ported");
		return false;
	}

	// background USSE program, fixed 0x40 B literal (background_object.c:21-35).
	static const uint32_t kg_backgroundUsse[4] = { 0x00000000u, 0xFA440700u, 0xA0000000u,
		0x50A50009u };
	for (uint32_t i = 0; i < 4; i++)
	{
		bundle->m_backgroundUsseWords[i] = kg_backgroundUsse[i];
	}

	bundle->m_backgroundUsseSize = 0x40;
	if (params.m_backgroundBlockAddress != kInvalidGpuAddress)
	{
		bundle->m_backgroundUsseProgram = makeCodeRef(params.m_backgroundBlockAddress,
			params.m_backgroundBlockAddress, heaps.m_vertexHeapBase, 10u);
	}

	// Filter (simple) + texture (fragment) PDS blocks: supplied by the caller.
	if (params.m_filterBlock.m_data == 0 || params.m_textureBlock.m_data == 0)
	{
		return false;
	}

	bundle->m_specObject[0] = 0;
	bundle->m_specObject[1] = 0;
	bundle->m_specObject[2] = 0;
	writePdsStateWords(bundle->m_specObject, (uint32_t)(uintptr_t)params.m_filterBlock.m_data,
		params.m_filterBlock.m_dataSize, (uint32_t)(uintptr_t)params.m_textureBlock.m_data,
		params.m_textureBlock.m_dataSize, params.m_dmsWord);

	if (params.m_pixelEventBlock.m_data == 0)
	{
		return false;
	}

	bundle->m_pixelEventBlock = params.m_pixelEventBlock;
	bundle->m_edmPixelPdsAddress = (GpuAddress)(uintptr_t)params.m_pixelEventBlock.m_data;
	bundle->m_edmPixelPdsDataSize = params.m_pixelEventBlock.m_dataSize >> 4;
	bundle->m_edmPixelPdsInfo = 0; // pixel-event PDS flags word; the PDS builder supplies 0x4000

	bundle->m_valid = 1;
	return true;
}

uint32_t BackgroundObjectBuilder::runSelfChecks()
{
#if defined(SGXL_DEBUG)
	uint32_t failures = 0;
	// A8 colour surface: PBE_ENABLE only (the U8U8U8U8 colour-surface type bits mask to zero
	// with the GXM format mask - see the format-word note in buildColorSurfaceWords). The F16
	// variant additionally carries the F16 base-format bits.
	const ColorSurfaceWords words = buildColorSurfaceWords(960, 544, 960, 0x40000000u, 0,
		0);
	if (words.m_stride != 479u || words.m_data != 0x40000000u ||
		words.m_clipMax != (959u | (543u << 12)) ||
		words.m_format != 0x00010000u || (words.m_control & 4u) == 0)
	{
		failures++;
	}

	const ColorSurfaceWords f16Words = buildColorSurfaceWords(960, 544, 960, 0x40000000u, 0,
		1);
	if (f16Words.m_format != 0x01010000u)
	{
		failures++;
	}

	// sRGB render target: A8 format word + gamma-on-write bit in the control word.
	const ColorSurfaceWords srgbWords = buildColorSurfaceWords(960, 544, 960, 0x40000000u, 0,
		2);
	if (srgbWords.m_format != 0x00010000u ||
		(srgbWords.m_control & 0x00001000u) == 0u)
	{
		failures++;
	}

	if (words.m_clipMin != (log2Floor((960 + 15) >> 4) << 24) +
		(log2Floor((544 + 15) >> 4) << 28))
	{
		failures++;
	}

	BackgroundObjectBuilder builder;
	// A builder without generator ops still initializes; only build() must reject missing
	// mandatory pieces (and leave the caller's bundle invalid).
	if (!builder.initialize(BackgroundObjectOps()))
	{
		failures++;
	}

	BackgroundObjectParams params;
	zeroBytes(&params, sizeof(params));
	UsseHeapInfo heaps;
	zeroBytes(&heaps, sizeof(heaps));
	BackgroundObjectBundle bundle;
	if (builder.build(params, heaps, &bundle) || bundle.m_valid != 0)
	{
		failures++;
	}

	builder.terminate();
	return failures;
#else
	return 0;
#endif
}

} // namespace streams
} // namespace sgxl
