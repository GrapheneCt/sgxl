#ifndef SGXL_CORE_STATE_H
#define SGXL_CORE_STATE_H

#include "utils/common_types.h"
#include "sgxl/enums.h"

// GL state cache.
//
// The state blocks below mirror GL pipeline state grouped the way the SGX backend
// consumes it. Everything is plain data (POD) and the default values match the GL
// defaults, so resets are cheap and there is no static initialization cost.
//
// The api/ layer only validates arguments; the actual state transitions and the
// dirty tracking live here and in Context (src/core/context.cpp).

namespace sgxl {

struct ViewportState
{
	int32_t m_x;
	int32_t m_y;
	int32_t m_width;
	int32_t m_height;
	float m_nearZ;
	float m_farZ;

	void reset();
};

struct ScissorState
{
	int32_t m_x;
	int32_t m_y;
	int32_t m_width;
	int32_t m_height;
	uint32_t m_enabled;

	void reset();
};

struct ClearState
{
	float m_red;
	float m_green;
	float m_blue;
	float m_alpha;
	float m_depth;
	int32_t m_stencil;

	void reset();
};

struct BlendState
{
	uint32_t m_enabled;
	uint32_t m_srcFactorRgb;
	uint32_t m_dstFactorRgb;
	uint32_t m_srcFactorAlpha;
	uint32_t m_dstFactorAlpha;
	uint32_t m_equationRgb;
	uint32_t m_equationAlpha;
	uint32_t m_colorMask;
	float m_constantColor[4];

	void reset();
};

struct DepthState
{
	uint32_t m_testEnabled;
	uint32_t m_writeEnabled;
	uint32_t m_func;
	float m_rangeNear;
	float m_rangeFar;

	void reset();
};

// GL fog (GL1): enabled lives in the capability mask (kCapabilityFog); this keeps the
// mode/colour/start/end/density parameters. Mode values match FfpFogModeValue
// (0 = GL_LINEAR, 1 = GL_EXP, 2 = GL_EXP2, 3 = disabled).
struct FogState
{
	uint32_t m_mode;
	float m_color[4];
	float m_start;
	float m_end;
	float m_density;

	void reset();
};

// GL alpha test (GL1): disabled/enabled lives in the capability mask
// (kCapabilityAlphaTest); this keeps the function and reference value.
struct AlphaTestState
{
	uint32_t m_func;
	float m_ref;

	void reset();
};

struct StencilFaceState
{
	uint32_t m_func;
	int32_t m_ref;
	uint32_t m_mask;
	uint32_t m_writeMask;
	uint32_t m_opFail;
	uint32_t m_opDepthFail;
	uint32_t m_opPass;

	void reset();
};

struct StencilState
{
	uint32_t m_enabled;
	StencilFaceState m_front;
	StencilFaceState m_back;

	void reset();
};

struct RasterizerState
{
	uint32_t m_cullEnabled;
	uint32_t m_cullFace;
	uint32_t m_frontFace;
	uint32_t m_polygonMode;   // GL_FILL / GL_LINE / GL_POINT (GL1 glPolygonMode)
	uint32_t m_polygonOffsetFill;
	uint32_t m_polygonOffsetPoint;
	uint32_t m_polygonOffsetLine;
	float m_polygonOffsetFactor;
	float m_polygonOffsetUnits;
	float m_lineWidth;
	float m_pointSize;

	void reset();
};

// Pixel store state used by texture upload and readback paths.
struct PixelStoreState
{
	int32_t m_unpackAlignment;
	int32_t m_packAlignment;
	int32_t m_unpackRowLength;
	int32_t m_packRowLength;
	int32_t m_unpackSkipRows;
	int32_t m_unpackSkipPixels;
	int32_t m_packSkipRows;
	int32_t m_packSkipPixels;

	void reset();
};

// Capability bits for glEnable/glDisable/glIsEnabled. The values are internal; the
// GL enum -> bit mapping lives in StateCache::capabilityFromEnum().
enum Capability
{
	kCapabilityBlend = 0,
	kCapabilityDepthTest,
	kCapabilityStencilTest,
	kCapabilityCullFace,
	kCapabilityScissorTest,
	kCapabilityTexture2D,
	kCapabilityTexture1D,
	kCapabilityTextureCubeMap,
	kCapabilityAlphaTest,
	kCapabilityLighting,
	kCapabilityFog,
	kCapabilityNormalize,
	kCapabilityColorMaterial,
	kCapabilityPolygonOffsetFill,
	kCapabilityPolygonOffsetPoint,
	kCapabilityPolygonOffsetLine,
	kCapabilityMultisample,
	kCapabilitySampleAlphaToCoverage,
	kCapabilitySampleCoverage,
	kCapabilityPointSprite,
	kCapabilityLight0,
	kCapabilityLight1,
	kCapabilityLight2,
	kCapabilityLight3,
	kCapabilityLight4,
	kCapabilityLight5,
	kCapabilityLight6,
	kCapabilityLight7,
	kCapabilityClipPlane0,
	kCapabilityClipPlane1,
	kCapabilityClipPlane2,
	kCapabilityClipPlane3,
	kCapabilityClipPlane4,
	kCapabilityClipPlane5,
	kCapabilityClipPlane6,
	kCapabilityCount
};

// Dirty-block mask: only the state that actually changed since the previous draw is
// emitted (a core performance rule of the backend).
enum StateBlock
{
	// Bit values: markDirty()/getDirtyBlocks() use this as a mask, so each block must be a
	// distinct bit.
	kStateBlockViewport = 1u << 0,
	kStateBlockScissor = 1u << 1,
	kStateBlockBlend = 1u << 2,
	kStateBlockDepth = 1u << 3,
	kStateBlockStencil = 1u << 4,
	kStateBlockRasterizer = 1u << 5,
	kStateBlockClear = 1u << 6,
	kStateBlockPixelStore = 1u << 7,
	kStateBlockCount = 8
};

static const uint32_t kStateBlockAll = (1u << kStateBlockCount) - 1u;

class StateCache
{
public:

	// No constructor on purpose: the library singleton must stay trivially
	// initializable. Call reset() from the library/context initialization.
	void reset();

	uint32_t getDirtyBlocks() const { return m_dirtyBlocks; }
	void clearDirtyBlocks() { m_dirtyBlocks = 0; }
	void markDirty(uint32_t blocks) { m_dirtyBlocks |= blocks; }
	void markAllDirty() { m_dirtyBlocks = kStateBlockAll; }

	ViewportState &getViewport() { return m_viewport; }
	ScissorState &getScissor() { return m_scissor; }
	ClearState &getClear() { return m_clear; }
	BlendState &getBlend() { return m_blend; }
	DepthState &getDepth() { return m_depth; }
	AlphaTestState &getAlphaTest() { return m_alphaTest; }
	FogState &getFog() { return m_fog; }
	StencilState &getStencil() { return m_stencil; }
	RasterizerState &getRasterizer() { return m_rasterizer; }
	PixelStoreState &getPixelStore() { return m_pixelStore; }

	const ViewportState &getViewport() const { return m_viewport; }
	const ScissorState &getScissor() const { return m_scissor; }
	const ClearState &getClear() const { return m_clear; }
	const BlendState &getBlend() const { return m_blend; }
	const DepthState &getDepth() const { return m_depth; }
	const AlphaTestState &getAlphaTest() const { return m_alphaTest; }
	const FogState &getFog() const { return m_fog; }
	const StencilState &getStencil() const { return m_stencil; }
	const RasterizerState &getRasterizer() const { return m_rasterizer; }
	const PixelStoreState &getPixelStore() const { return m_pixelStore; }

	// Capability helpers. capabilityFromEnum() returns -1 for unknown GL caps.
static int32_t capabilityFromEnum(uint32_t glCapability)
	{
	switch (glCapability)
	{
	case GL_BLEND:
		return kCapabilityBlend;
	case GL_DEPTH_TEST:
		return kCapabilityDepthTest;
	case GL_STENCIL_TEST:
		return kCapabilityStencilTest;
	case GL_CULL_FACE:
		return kCapabilityCullFace;
	case GL_SCISSOR_TEST:
		return kCapabilityScissorTest;
	case GL_TEXTURE_2D:
		return kCapabilityTexture2D;
	case GL_TEXTURE_1D:
		return kCapabilityTexture1D;
	case GL_TEXTURE_CUBE_MAP:
		return kCapabilityTextureCubeMap;
	case GL_ALPHA_TEST:
		return kCapabilityAlphaTest;
	case GL_LIGHTING:
		return kCapabilityLighting;
	case GL_FOG:
		return kCapabilityFog;
	case GL_NORMALIZE:
		return kCapabilityNormalize;
	case GL_COLOR_MATERIAL:
		return kCapabilityColorMaterial;
	case GL_POLYGON_OFFSET_FILL:
		return kCapabilityPolygonOffsetFill;
	case GL_POLYGON_OFFSET_POINT:
		return kCapabilityPolygonOffsetPoint;
	case GL_POLYGON_OFFSET_LINE:
		return kCapabilityPolygonOffsetLine;
	case GL_MULTISAMPLE:
		return kCapabilityMultisample;
	case GL_SAMPLE_ALPHA_TO_COVERAGE:
		return kCapabilitySampleAlphaToCoverage;
	case GL_SAMPLE_COVERAGE:
		return kCapabilitySampleCoverage;
	case GL_POINT_SPRITE_OES:
		return kCapabilityPointSprite;
	case GL_LIGHT0:
		return kCapabilityLight0;
	case GL_LIGHT1:
		return kCapabilityLight1;
	case GL_LIGHT2:
		return kCapabilityLight2;
	case GL_LIGHT3:
		return kCapabilityLight3;
	case GL_LIGHT4:
		return kCapabilityLight4;
	case GL_LIGHT5:
		return kCapabilityLight5;
	case GL_LIGHT6:
		return kCapabilityLight6;
	case GL_LIGHT7:
		return kCapabilityLight7;
	case GL_CLIP_PLANE0:
		return kCapabilityClipPlane0;
	case GL_CLIP_PLANE1:
		return kCapabilityClipPlane1;
	case GL_CLIP_PLANE2:
		return kCapabilityClipPlane2;
	case GL_CLIP_PLANE3:
		return kCapabilityClipPlane3;
	case GL_CLIP_PLANE4:
		return kCapabilityClipPlane4;
	case GL_CLIP_PLANE5:
		return kCapabilityClipPlane5;
	case GL_CLIP_PLANE6:
		return kCapabilityClipPlane6;
	default:
		return -1;
	}
}

	bool isCapabilityEnabled(uint32_t capability) const
	{
		if (capability >= kCapabilityCount) { return false; }
		return (m_capabilityMask & (1ull << capability)) != 0;
	}
	void setCapability(uint32_t capability, bool enabled)
	{
		if (capability >= kCapabilityCount) { return; }
		const uint64_t bit = 1ull << capability;
		if (enabled) { m_capabilityMask |= bit; } else { m_capabilityMask &= ~bit; }
	}
	uint64_t getCapabilityMask() const { return m_capabilityMask; }
	void setCapabilityMask(uint64_t mask) { m_capabilityMask = mask; }

private:

	ViewportState m_viewport;
	ScissorState m_scissor;
	ClearState m_clear;
	BlendState m_blend;
	DepthState m_depth;
	AlphaTestState m_alphaTest;
	FogState m_fog;
	StencilState m_stencil;
	RasterizerState m_rasterizer;
	PixelStoreState m_pixelStore;
	uint64_t m_capabilityMask;
	uint32_t m_dirtyBlocks;
};

// GL enum validation used by the glStencil*/glDepthRangex front-end setters. Kept
// here (host-testable) so the state round-trip tests can cover the accepted/
// rejected enum sets without the GL context.
bool isValidStencilFuncEnum(uint32_t glFunc);
bool isValidStencilOpEnum(uint32_t glOp);
bool isValidFaceEnum(uint32_t glFace);

} // namespace sgxl

#endif // SGXL_CORE_STATE_H
