#ifndef SGXL_BACKEND_PROGRAM_BUNDLE_PROVIDER_H
#define SGXL_BACKEND_PROGRAM_BUNDLE_PROVIDER_H

#include "backend/program_bundle_provider_api.h"
#include <string.h>
#include "backend/streams/background.h"
#include "shaders/frame_kick_bundle.h"
#include "shaders/gxp_reflector.h"
#include "shaders/program_layer.h"

namespace sgxl {

// Owns the ProgramLayer instance and turns a linked GL program pair + draw state into a
// FrameKickBundle, then maps it onto the backend POD contract (BundleFrameOutputPOD).
// Clear-only frames build only the background-object/EDM bundle.
class ProgramLayerBundleProvider
{
public:

	// Zero-initialized default state: isInitialized() false and every API fails safely
	// before initialize() (the singleton is static, but the class is also usable by value).
	ProgramLayerBundleProvider()
		: m_layer(0)
		, m_state(0u)
		, m_variantCacheNext(0u)
		, m_frameBundleCacheNext(0u)
	{
		memset(&m_heaps, 0, sizeof(m_heaps));
		memset(&m_bundle, 0, sizeof(m_bundle));
		memset(&m_backgroundView, 0, sizeof(m_backgroundView));
		memset(m_variantCache, 0, sizeof(m_variantCache));
		memset(m_frameBundleCache, 0, sizeof(m_frameBundleCache));
	}

	bool initialize(const BundleHeapConfigPOD &heaps);
	// Driver-reported USSE attribute-register count; set before initialize().
	void setUsseRegisterCount(uint32_t count) { m_usseRegisterCount = count; }
	uint32_t m_usseRegisterCount = 0u;
	void shutdown();
	bool isInitialized() const;

	bool registerProgramPair(const void *vertexBinary, uint32_t vertexBinarySize,
		const void *fragmentBinary, uint32_t fragmentBinarySize,
		uint32_t *outVertexProgram, uint32_t *outFragmentProgram);

	bool buildFrameBundle(const BundleFrameInputPOD &input, BundleFrameOutputPOD *out);
	// True when a previously emitted bundle can be reused as-is (all inputs match and the
	// bundle's heap addresses are still valid). Only enabled for inputs that assert
	// m_oneShotRepatch, where the backend re-patches dynamic state/uniform addresses.
	bool peekFrameBundleCache(const BundleFrameInputPOD &input) const;
	// Overlap scheduling probe: 0 = cache hit (no emission), 1 = cache miss that
	// can be emitted above the current per-frame heap cursor and stored (variants already
	// exist, a cache slot and store headroom are available) without waiting/reclaiming,
	// 2 = miss that needs the previous-frame wait and heap reclaim before emission.
	uint32_t probeFrameBundleCache(const BundleFrameInputPOD &input) const;
	// Called once per logical frame: reclaims the previous frame's per-frame programs.
	void beginFrame();
	// Called once per logical frame after the last kick: marks the reclaim watermark.
	void endFrame();

private:

	bool reflect(const void *binary, uint32_t size, CompiledProgram *program);

	bool ensureDrawVariants(const BundleFrameInputPOD &input,
		VariantId *outVertexVariant, VariantId *outFragmentVariant);
	uint32_t layoutHash(const BundleFrameInputPOD &input) const;

	ProgramLayer *m_layer;
	BundleHeapConfigPOD m_heaps;
	GxpReflector m_reflector;
	uint32_t m_state;

	// Precomputed program-variant cache: a multi-entry table keyed by the full
	// variant identity (vertex/fragment program, vertex layout, output format, blend state).
	// Keying on blend/output-format and holding several entries lets two-group frames
	// (app + clear) reuse variants instead of re-planning/re-looking-up every group every
	// frame.
	struct VariantCacheEntry
	{
		uint32_t m_valid;
		uint32_t m_vertexProgram;
		uint32_t m_fragmentProgram;
		uint32_t m_layoutHash;
		uint32_t m_colorSurfaceFormat;
		uint32_t m_msaaMode;
		uint32_t m_blendState[8];
		VariantId m_vertexVariant;
		VariantId m_fragmentVariant;
	};
	static const uint32_t kg_variantCacheEntries = 64u;
	VariantCacheEntry m_variantCache[kg_variantCacheEntries];
	uint32_t m_variantCacheNext;

	uint32_t m_frameWatermarkCaptured = 0u;
	FrameKickBundle m_bundle;
	streams::BackgroundObjectBundle m_backgroundView;

	// Frame-bundle cache: emitted per-frame programs are kept alive by raising the
	// per-frame heap watermark after each cached build. A cache hit performs no heap
	// emission, so the backend can assemble and submit the next frame before waiting the
	// previous GPU frame (the cached programs are read-only and shared across frames).
	// Only one-shot frames with m_oneShotRepatch set are cached: the backend re-patches
	// state-slot and uniform-device addresses per state group, so those addresses are not
	// part of the key and the cache stays small (display-buffer x group combinations).
	struct FrameBundleCacheEntry
	{
		uint32_t m_valid;
		uint32_t m_vertexProgramId;
		uint32_t m_fragmentProgramId;
		uint32_t m_width;
		uint32_t m_height;
		uint32_t m_pitch;
		uint32_t m_colorSurfaceAddress;
		uint32_t m_colorSurfaceFormat;
		uint32_t m_surfaceIsFramebuffer;
		uint32_t m_msaaMode;
		uint32_t m_mteStateDataDeviceAddress;
		uint32_t m_uniformDataDeviceAddress;
		uint32_t m_uniformBufferAddresses[16];
		uint32_t m_uniformFragmentOffsetBytes;
		BundleAttributePOD m_attributes[kMaxVertexAttributes];
		uint32_t m_attributeCount;
		uint32_t m_clearValid;
		uint32_t m_surfaceCleared;
		uint32_t m_fixMask;
		uint32_t m_backgroundTextureAddress;
		uint32_t m_backgroundTextureWidth;
		uint32_t m_backgroundTextureHeight;
		float m_clearColor[4];
		uint32_t m_drawCount;
		uint32_t m_blendState[8];
		uint32_t m_scissorState[5];
		uint32_t m_viewportState[5];
		uint32_t m_depthState[5];
		uint32_t m_stencilState[16];
		uint32_t m_polygonOffsetState[3];
		uint32_t m_ispObjectType;
		uint32_t m_ispObjectTypeValid;
		uint32_t m_ispPointLineWidth;
		uint32_t m_ispVisibilityEnable;
		uint32_t m_ispVisibilityIndex;
		uint32_t m_ispVisibilityOp;
		uint32_t m_streamAddresses[4];
		uint32_t m_streamAddressCount;
		uint32_t m_vertexPdsWords[FrameKickBundle::kg_maxVertexPdsWords];
		streams::BackgroundObjectBundle m_background;
		BundleFrameOutputPOD m_output;
	};
	// 32 entries cover up to 10 program groups across the three display back buffers
	// (illumination/camera/skybox scenes use 5/3/3 groups); storeFrameBundleCache() still
	// refuses entries that would leave too little ProgramLayer heap headroom for later
	// variants/emissions.
	static const uint32_t kg_frameBundleCacheEntries = 32u;
	FrameBundleCacheEntry m_frameBundleCache[kg_frameBundleCacheEntries];
	uint32_t m_frameBundleCacheNext;
	bool cacheEntryMatches(const FrameBundleCacheEntry &entry,
		const BundleFrameInputPOD &input) const;
	bool variantsCached(const BundleFrameInputPOD &input) const;
	const FrameBundleCacheEntry *findFrameBundleCacheEntry(
		const BundleFrameInputPOD &input) const;
	void storeFrameBundleCache(const BundleFrameInputPOD &input,
		const BundleFrameOutputPOD &out);
};

} // namespace sgxl

#endif // SGXL_BACKEND_PROGRAM_BUNDLE_PROVIDER_H
