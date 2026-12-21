#include "backend/program_bundle_provider.h"
#include "shaders/shaccg_compiler.h"
#include "backend/hw_bits.h"

#include <stdio.h>
#include <stdarg.h>
#include "backend/streams/background.h"
#include "backend/gxm_constants.h"
#include "sgxl/enums.h"

#include "shaders/frame_kick_bundle_adapter.h"

#include "utils/dbg.h"
#include "utils/mem.h"
#include "utils/runtime_options.h"

#include <string.h>

namespace sgxl {

// GL blend equations/factors -> ProgramLayer BlendState constants (program_layer.h).
// The front end stores raw GL enum values in the draw snapshot; the generated fragment
// program takes gxm's compact constants (ref/vita_re blending.c).
static uint32_t glEquationToBlendFunc(uint32_t equation)
{
	switch (equation)
	{
	case GL_FUNC_ADD: return kBlendFuncAdd;
	case GL_FUNC_SUBTRACT: return kBlendFuncSubtract;
	case GL_FUNC_REVERSE_SUBTRACT: return kBlendFuncReverseSubtract;
	case GL_MIN: return kBlendFuncMin;
	case GL_MAX: return kBlendFuncMax;
	default: return kBlendFuncAdd;
	}
}

static uint32_t glFactorToBlendFactor(uint32_t factor)
{
	switch (factor)
	{
	case GL_ZERO: return kBlendFactorZero;
	case GL_ONE: return kBlendFactorOne;
	case GL_SRC_COLOR: return kBlendFactorSrcColor;
	case GL_ONE_MINUS_SRC_COLOR: return kBlendFactorOneMinusSrcColor;
	case GL_SRC_ALPHA: return kBlendFactorSrcAlpha;
	case GL_ONE_MINUS_SRC_ALPHA: return kBlendFactorOneMinusSrcAlpha;
	case GL_DST_ALPHA: return kBlendFactorDstAlpha;
	case GL_ONE_MINUS_DST_ALPHA: return kBlendFactorOneMinusDstAlpha;
	case GL_DST_COLOR: return kBlendFactorDstColor;
	case GL_ONE_MINUS_DST_COLOR: return kBlendFactorOneMinusDstColor;
	case GL_SRC_ALPHA_SATURATE: return kBlendFactorSrcAlphaSaturate;
	default: return kBlendFactorOne;
	}
}

namespace {

// Backed by the library's private internal heap; filled in ProgramLayerBundleProvider::
// initialize() so all program-layer state (variants, program tables, code buffers) uses the
// same heap as the rest of the library.
Allocator g_layerAllocator;

void zeroBytes(void *memory, uint32_t size)
{
	// Hot: FrameKickBundle (4.6 KB), BundleFrameInputPOD (1.6 KB) and draw records are zeroed
	// every frame/group. stdlib memset is NEON-optimised and handles unaligned/small sizes.
	if (memory != 0 && size != 0u)
	{
		memset(memory, 0, size);
	}
}

// Frame-bundle cache switch: enabled by default; SgxlOptionsExt::frame_bundle_cache = 0
// disables it. The cache is only used for one-shot frames whose inputs assert
// m_oneShotRepatch.
bool frameBundleCacheEnabled()
{
	return runtime::ext().frame_bundle_cache != 0;
}

// Cache diagnostics: SgxlOptionsExt::cache_debug enables ux0:data/sgxl_bundle_cache_log.txt
// (per-build hit/miss, key summary, entry count and ProgramLayer heap usage; shutdown writes
// a summary). The backend writes ux0:data/sgxl_overlap_log.txt under the same option.
bool cacheDebugEnabled()
{
	return runtime::ext().cache_debug != 0;
}

FILE *cacheDebugFile()
{
	static FILE *s_file = 0;
	static int s_tried = 0;
	if (!s_tried)
	{
		s_tried = 1;
		if (cacheDebugEnabled())
		{
			dbg::warnFileWrite("ux0:data/sgxl_bundle_cache_log.txt", "bundle-cache diagnostics");
			s_file = fopen("ux0:data/sgxl_bundle_cache_log.txt", "wb");
		}
	}
	return s_file;
}

uint32_t g_cacheDebugCalls = 0u;
uint32_t g_cacheDebugHits = 0u;
uint32_t g_cacheDebugMisses = 0u;
uint32_t g_cacheDebugStores = 0u;
uint32_t g_cacheDebugSkipFull = 0u;
uint32_t g_cacheDebugSkipHeap = 0u;

void cacheDebugLog(const char *fmt, ...)
{
	FILE *file = cacheDebugFile();
	if (file == 0 || g_cacheDebugCalls > 1200u)
	{
		return;
	}
	va_list args;
	va_start(args, fmt);
	vfprintf(file, fmt, args);
	va_end(args);
	fputc('\n', file);
	fflush(file);
}

void cacheDebugSummary()
{
	FILE *file = cacheDebugFile();
	if (file == 0)
	{
		return;
	}
	fprintf(file, "SUMMARY calls=%u hits=%u misses=%u stores=%u skipFull=%u skipHeap=%u\n",
		g_cacheDebugCalls, g_cacheDebugHits, g_cacheDebugMisses, g_cacheDebugStores,
		g_cacheDebugSkipFull, g_cacheDebugSkipHeap);
	fflush(file);
}

// GL vertex attribute type -> ProgramLayer attribute format.
uint32_t toAttributeFormat(uint32_t glType, uint32_t normalized, uint32_t fixedPvr)
{
	switch (glType)
	{
	case GL_UNSIGNED_BYTE: return normalized != 0u ? kAttributeFormatU8N : kAttributeFormatU8;
	case GL_BYTE: return normalized != 0u ? kAttributeFormatS8N : kAttributeFormatS8;
	case GL_UNSIGNED_SHORT: return normalized != 0u ? kAttributeFormatU16N : kAttributeFormatU16;
	case GL_SHORT: return normalized != 0u ? kAttributeFormatS16N : kAttributeFormatS16;
	case GL_FIXED:
	{
		if (fixedPvr != 0u)
		{
			// GL2/GLSL GL_FIXED has no shader-side bitcast conversion: unpack in the PDS.
			return kAttributeFormatFixed;
		}
		// GL1 FFP: default VitaGL bitcast model when SceShaccCgExt is available (faster);
		// automatic PVR fallback otherwise, or forced with
		// SgxlOptions::fixed_pvr_attributes.
		return (runtime::options().fixed_pvr_attributes != 0 || !shaccgExtensionsAvailable())
			? kAttributeFormatFixed : kAttributeFormatF32;
	}
	case GL_HALF_FLOAT_OES: // GL_OES_vertex_half_float
	case GL_HALF_FLOAT:           // GL_HALF_FLOAT (ES3 name)
		return kAttributeFormatF16;
	case GL_FLOAT:
	default: return kAttributeFormatF32;
	}
}

} // namespace

bool ProgramLayerBundleProvider::initialize(const BundleHeapConfigPOD &heaps)
{
	if (m_state != 0)
	{
		return true;
	}
	m_heaps = heaps;

	g_layerAllocator = createInternalHeapAllocator();
	m_layer = createProgramLayer(g_layerAllocator);
	if (m_layer == 0)
	{
		return false;
	}

	ProgramLayerConfig config;
	zeroBytes(&config, sizeof(config));
	config.m_structVersion = kCompiledProgramVersion;
	config.m_vertexUsseCpu = heaps.m_vertexUsseCpu;
	config.m_vertexUsseBase = heaps.m_vertexUsseBase;
	config.m_vertexUsseSize = heaps.m_vertexUsseSize;
	// PVR layout: app USSE heaps 5/4 encode code banks 0 / 4.
	config.m_vertexUsseFirstBank = 0u;
	config.m_fragmentUsseCpu = heaps.m_fragmentUsseCpu;
	config.m_fragmentUsseBase = heaps.m_fragmentUsseBase;
	config.m_fragmentUsseSize = heaps.m_fragmentUsseSize;
	config.m_fragmentUsseFirstBank = 4u;
	config.m_vertexPdsCpu = heaps.m_vertexPdsCpu;
	config.m_vertexPdsBase = heaps.m_vertexPdsBase;
	config.m_vertexPdsSize = heaps.m_vertexPdsSize;
	config.m_fragmentPdsCpu = heaps.m_fragmentPdsCpu;
	config.m_fragmentPdsBase = heaps.m_fragmentPdsBase;
	config.m_fragmentPdsSize = heaps.m_fragmentPdsSize;
	config.m_bufferMemoryCpu = heaps.m_bufferMemoryCpu;
	config.m_bufferMemoryBase = heaps.m_bufferMemoryBase;
	config.m_bufferMemorySize = heaps.m_bufferMemorySize;
	// USSE register file budget: the real driver value (0x8C0 = 2240 on retail SGX543,
	// client-info word 42) is supplied by the backend before initialize(); 2240 fallback.
	// Large vertex shaders need this budget (GL1 lighting needs 90 secondary registers).
	config.m_usseRegisterCount = m_usseRegisterCount != 0u ? m_usseRegisterCount : 2240u;
	config.m_usseAlignment = 16u;
	// 256 GL programs x 2 stages = 512 registered programs; allow one variant per
	// stage/program plus layout/blend variations.
	// The tables are fixed-size allocations from the internal heap (about 5 MiB at full
	// size). Under a fixed (non-auto-extending) heap, scale them down so a small explicit
	// heap (e.g. core_heapfixed's 2 MiB) can still initialize the renderer; the default
	// auto-extending heap keeps the full capacities.
	uint32_t maxPrograms = 512u;
	uint32_t maxVariants = 1024u;
	if (mem::isInternalHeapActive() && !mem::getRequestedInternalHeapAutoExtend())
	{
		const uint32_t freeBytes = mem::getInternalHeapFreeBytes();
		uint32_t reserve = freeBytes / 4u;
		if (reserve < 256u * 1024u)
		{
			reserve = 256u * 1024u;
		}
		const uint32_t budget = freeBytes > reserve ? freeBytes - reserve : 0u;
		while ((maxPrograms > 16u || maxVariants > 32u) &&
			programLayerTableBytes(maxPrograms, maxVariants) > budget)
		{
			if (maxVariants > maxPrograms * 2u)
			{
				maxVariants /= 2u;
			}
			else if (maxPrograms > 16u)
			{
				maxPrograms /= 2u;
			}
			else
			{
				maxVariants /= 2u;
			}
		}
		SGXL_LOG_WARN("sgxl: ProgramLayer tables scaled for fixed internal heap: "
			"programs=%u variants=%u tableBytes=%u free=%u budget=%u",
			maxPrograms, maxVariants,
			programLayerTableBytes(maxPrograms, maxVariants), freeBytes, budget);
	}
	config.m_maxRegisteredPrograms = maxPrograms;
	config.m_maxVariants = maxVariants;
	config.m_flags = kProgramLayerReusePrograms;

	if (m_layer->initialize(config) != kShaderResultOk)
	{
		destroyProgramLayer(m_layer, g_layerAllocator);
		m_layer = 0;
		return false;
	}
	memset(m_variantCache, 0, sizeof(m_variantCache));
	m_variantCacheNext = 0u;
	// Cache entries point into this ProgramLayer instance's heaps; drop any entries left from
	// an earlier initialize() in the same process.
	memset(m_frameBundleCache, 0, sizeof(m_frameBundleCache));
	m_frameBundleCacheNext = 0u;
	m_state = 1;
	return true;
}

void ProgramLayerBundleProvider::shutdown()
{
	if (m_layer != 0)
	{
		m_layer->shutdown();
		destroyProgramLayer(m_layer, g_layerAllocator);
		m_layer = 0;
	}
	cacheDebugSummary();
	memset(m_frameBundleCache, 0, sizeof(m_frameBundleCache));
	m_frameBundleCacheNext = 0u;
	m_state = 0;
}

bool ProgramLayerBundleProvider::isInitialized() const
{
	return m_state != 0;
}

bool ProgramLayerBundleProvider::reflect(const void *binary, uint32_t size,
	CompiledProgram *program)
{
	if (binary == 0 || size == 0 || program == 0)
	{
		return false;
	}
	ProgramBinary programBinary;
	zeroBytes(&programBinary, sizeof(programBinary));
	programBinary.m_format = kProgramBinaryGxp;
	programBinary.m_size = size;
	programBinary.m_data = const_cast<void *>(binary);

	ReflectionMetadata reflection;
	ProgramCode code;
	zeroBytes(&reflection, sizeof(reflection));
	zeroBytes(&code, sizeof(code));
	if (m_reflector.reflect(programBinary, &reflection, &code) != kShaderResultOk)
	{
		return false;
	}
	zeroBytes(program, sizeof(*program));
	program->m_structVersion = kCompiledProgramVersion;
	program->m_stage = reflection.m_stage;
	program->m_binary = programBinary;
	program->m_reflection = reflection;
	program->m_code = code;
	return true;
}

bool ProgramLayerBundleProvider::registerProgramPair(const void *vertexBinary,
	uint32_t vertexBinarySize, const void *fragmentBinary, uint32_t fragmentBinarySize,
	uint32_t *outVertexProgram, uint32_t *outFragmentProgram)
{
	if (m_layer == 0 || outVertexProgram == 0 || outFragmentProgram == 0)
	{
		return false;
	}
	CompiledProgram vertexProgram;
	if (!reflect(vertexBinary, vertexBinarySize, &vertexProgram))
	{
		SGXL_LOG_ERROR("sgxl: provider: vertex GXP reflection failed (%u bytes)",
			vertexBinarySize);
		return false;
	}
	CompiledProgram fragmentProgram;
	if (!reflect(fragmentBinary, fragmentBinarySize, &fragmentProgram))
	{
		SGXL_LOG_ERROR("sgxl: provider: fragment GXP reflection failed (%u bytes)",
			fragmentBinarySize);
		return false;
	}

	ProgramId vertexId = kInvalidProgramId;
	ProgramId fragmentId = kInvalidProgramId;
	const ShaderResult vertexRegister = m_layer->registerProgram(vertexProgram, &vertexId);
	if (vertexRegister != kShaderResultOk)
	{
		SGXL_LOG_ERROR("sgxl: provider: ProgramLayer vertex registerProgram failed (%d)",
			(int)vertexRegister);
		return false;
	}
	const ShaderResult fragmentRegister = m_layer->registerProgram(fragmentProgram,
		&fragmentId);
	if (fragmentRegister != kShaderResultOk)
	{
		SGXL_LOG_ERROR("sgxl: provider: ProgramLayer fragment registerProgram failed (%d)",
			(int)fragmentRegister);
		return false;
	}
	*outVertexProgram = vertexId;
	*outFragmentProgram = fragmentId;
	return true;
}

uint32_t ProgramLayerBundleProvider::layoutHash(const BundleFrameInputPOD &input) const
{
	uint32_t hash = 2166136261u;
	hash = (hash ^ input.m_attributeCount) * 16777619u;
	for (uint32_t i = 0; i < input.m_attributeCount; i++)
	{
		const BundleAttributePOD &attribute = input.m_attributes[i];
		hash = (hash ^ attribute.m_registerIndex) * 16777619u;
		hash = (hash ^ attribute.m_size) * 16777619u;
		hash = (hash ^ attribute.m_type) * 16777619u;
		hash = (hash ^ attribute.m_normalized) * 16777619u;
		hash = (hash ^ attribute.m_stride) * 16777619u;
		hash = (hash ^ attribute.m_offset) * 16777619u;
	}
	return hash;
}

bool ProgramLayerBundleProvider::ensureDrawVariants(const BundleFrameInputPOD &input,
	VariantId *outVertexVariant, VariantId *outFragmentVariant)
{
	const uint32_t hash = layoutHash(input);
	for (uint32_t cacheIndex = 0; cacheIndex < kg_variantCacheEntries; cacheIndex++)
	{
		const VariantCacheEntry &entry = m_variantCache[cacheIndex];
		if (entry.m_valid != 0u &&
			entry.m_vertexProgram == input.m_vertexProgramId &&
			entry.m_fragmentProgram == input.m_fragmentProgramId &&
			entry.m_layoutHash == hash &&
			entry.m_colorSurfaceFormat == input.m_colorSurfaceFormat &&
			entry.m_msaaMode == input.m_msaaMode &&
			memcmp(entry.m_blendState, input.m_blendState,
				sizeof(entry.m_blendState)) == 0 &&
			entry.m_vertexVariant != kInvalidVariantId &&
			entry.m_fragmentVariant != kInvalidVariantId)
		{
			*outVertexVariant = entry.m_vertexVariant;
			*outFragmentVariant = entry.m_fragmentVariant;
			return true;
		}
	}

	VertexLayoutDesc layout;
	zeroBytes(&layout, sizeof(layout));
	layout.m_structVersion = kCompiledProgramVersion;
	const uint32_t attributeCount = input.m_attributeCount < kMaxVertexAttributes ?
		input.m_attributeCount : kMaxVertexAttributes;
	if (attributeCount == 0 || input.m_attributes == 0)
	{
		SGXL_LOG_ERROR("sgxl: ProgramLayerBundleProvider: no vertex attributes "
			"(count=%u ptr=%p program=%u/%u)", attributeCount, (const void *)input.m_attributes,
			input.m_vertexProgramId, input.m_fragmentProgramId);
		return false;
	}
	// One interleaved vertex stream: the backend stages a single span and records each
	// attribute's byte offset/stride inside it; ProgramLayer patches the stream base.
	for (uint32_t i = 0; i < attributeCount; i++)
	{
		const BundleAttributePOD &source = input.m_attributes[i];
		VertexAttributeDesc &target = layout.m_attributes[i];
		// Attribute order maps to hardware input registers in 4-register blocks: the
		// front end's reflection exposes sequential GL locations, not GXP register
		// indices, while ProgramLayer's planning validates the real input registers.
		// (cgc lays out float4 vertex attributes contiguously in attribute order.)
		target.m_registerIndex = i * 4u;
		target.m_streamIndex = 0;
		target.m_byteOffset = source.m_offset;
		target.m_format = toAttributeFormat(source.m_type, source.m_normalized,
			source.m_fixedPvr);
		target.m_componentCount = source.m_size;
	}
	layout.m_attributeCount = attributeCount;
	uint32_t stride = input.m_attributes[0].m_stride;
	if (stride == 0)
	{
		stride = 12;
	}
	layout.m_streamCount = 1;
	layout.m_streams[0].m_strideBytes = stride;
	// The vertex PDS fetches the vertex stream DIRECTLY (PDS 0x67800072, as PVR does); the
	// VDM primitive object's index list supplies the vertex order to the TA. The backend
	// supplies a 16-bit index list for every draw (glDrawArrays is converted to a synthetic
	// index list), and the gxm GXP INDEXED flag does not mean an indexed PDS stream fetch
	// in this path. The PDS builder reads the index-source flags from m_indexSource
	// (pds_program.cpp: flag & 2 -> GXM_PDS_FETCH_STREAM_INDEXED; bit 0 selects the
	// instanced divide); 0 = direct.
	layout.m_streams[0].m_indexSource = 0x00000000u; // direct
	layout.m_layoutHash = hash;

	VariantId vertexVariant = kInvalidVariantId;
	const ShaderResult vertexVariantResult = m_layer->createVertexVariant(
		(ProgramId)input.m_vertexProgramId, layout, &vertexVariant);
	if (vertexVariantResult != kShaderResultOk)
	{
		SGXL_LOG_ERROR("sgxl: ProgramLayerBundleProvider: vertex variant creation failed "
			"(%d) program=%u attrs=%u stride=%u", (int)vertexVariantResult,
			input.m_vertexProgramId, layout.m_attributeCount,
			input.m_attributes != 0 ? input.m_attributes[0].m_stride : 0u);
		return false;
	}

	FragmentVariantDesc fragmentDesc;
	zeroBytes(&fragmentDesc, sizeof(fragmentDesc));
	fragmentDesc.m_structVersion = kCompiledProgramVersion;
	// sRGB render targets use the 64-bit output register path (F16x4 pixel output) so the
	// PBE can run the F16->U8 conversion with gamma-on-write: GXM's U8U8U8U8 gamma capability
	// is only exposed for the 64-bit output register size.
	const bool wideFragmentOutput = input.m_colorSurfaceFormat == 1u ||
		input.m_colorSurfaceFormat == 2u;
	fragmentDesc.m_outputFormat = wideFragmentOutput
		? kOutputFormatHalf4 : kOutputFormatUChar4;
	fragmentDesc.m_msaaMode = input.m_msaaMode <= 2u ? input.m_msaaMode : kMultisampleNone;
	fragmentDesc.m_blend.m_colorMask = kColorMaskRGBA;
	if (input.m_blendState[0] != 0u || input.m_blendState[7] != 0xFu)
	{
		fragmentDesc.m_blend.m_enable = input.m_blendState[0];
		fragmentDesc.m_blend.m_colorFunc = glEquationToBlendFunc(input.m_blendState[1]);
		fragmentDesc.m_blend.m_alphaFunc = glEquationToBlendFunc(input.m_blendState[2]);
		fragmentDesc.m_blend.m_colorSrc = glFactorToBlendFactor(input.m_blendState[3]);
		fragmentDesc.m_blend.m_colorDst = glFactorToBlendFactor(input.m_blendState[4]);
		fragmentDesc.m_blend.m_alphaSrc = glFactorToBlendFactor(input.m_blendState[5]);
		fragmentDesc.m_blend.m_alphaDst = glFactorToBlendFactor(input.m_blendState[6]);
		fragmentDesc.m_blend.m_colorMask = input.m_blendState[7] & 0xFu;
	}
	fragmentDesc.m_vertexLinkProgram = (ProgramId)input.m_vertexProgramId;

	VariantId fragmentVariant = kInvalidVariantId;
	const ShaderResult fragmentVariantResult = m_layer->createFragmentVariant(
		(ProgramId)input.m_fragmentProgramId, fragmentDesc, &fragmentVariant);
	if (fragmentVariantResult != kShaderResultOk)
	{
		SGXL_LOG_ERROR("sgxl: ProgramLayerBundleProvider: fragment variant creation "
			"failed (%d) program=%u", (int)fragmentVariantResult,
			input.m_fragmentProgramId);
		return false;
	}

	{
		VariantCacheEntry &entry = m_variantCache[m_variantCacheNext % kg_variantCacheEntries];
		m_variantCacheNext++;
		entry.m_valid = 1u;
		entry.m_vertexProgram = input.m_vertexProgramId;
		entry.m_fragmentProgram = input.m_fragmentProgramId;
		entry.m_layoutHash = hash;
		entry.m_colorSurfaceFormat = input.m_colorSurfaceFormat;
		entry.m_msaaMode = input.m_msaaMode;
		memcpy(entry.m_blendState, input.m_blendState, sizeof(entry.m_blendState));
		entry.m_vertexVariant = vertexVariant;
		entry.m_fragmentVariant = fragmentVariant;
	}
	*outVertexVariant = vertexVariant;
	*outFragmentVariant = fragmentVariant;
	return true;
}

void ProgramLayerBundleProvider::beginFrame()
{
	if (m_layer != 0)
	{
		m_layer->resetFrameProgramHeaps();
		m_frameWatermarkCaptured = 0u;
	}
}

void ProgramLayerBundleProvider::endFrame()
{
	if (m_layer != 0)
	{
		// No-op: the reclaim watermark is recorded once per frame right after variant
		// creation (recording it here, after per-kick emissions, would move the watermark
		// up every frame).
	}
}

bool ProgramLayerBundleProvider::cacheEntryMatches(const FrameBundleCacheEntry &entry,
	const BundleFrameInputPOD &input) const
{
	if (entry.m_valid == 0u || input.m_oneShotRepatch == 0u)
	{
		return false;
	}
	// The cache contract requires the backend to re-patch all dynamic addresses (state slot
	// data word 0, per-state uniform DMA/constant-block words, UBO refs) in the one-shot
	// append path. Samplers are not used by the current backend (always 0); avoid caching if
	// that ever changes. At most four vertex stream addresses are tracked.
	if (input.m_samplerCount != 0u || input.m_samplers != 0 ||
		input.m_vertexStreamAddressCount > 4u ||
		input.m_attributeCount != entry.m_attributeCount ||
		input.m_attributeCount > kMaxVertexAttributes)
	{
		return false;
	}
	if (input.m_attributeCount != 0u && input.m_attributes == 0)
	{
		return false;
	}
	if (input.m_vertexProgramId != entry.m_vertexProgramId ||
		input.m_fragmentProgramId != entry.m_fragmentProgramId ||
		input.m_width != entry.m_width || input.m_height != entry.m_height ||
		input.m_pitch != entry.m_pitch ||
		input.m_colorSurfaceAddress != entry.m_colorSurfaceAddress ||
		input.m_colorSurfaceFormat != entry.m_colorSurfaceFormat ||
		input.m_surfaceIsFramebuffer != entry.m_surfaceIsFramebuffer ||
		input.m_msaaMode != entry.m_msaaMode ||
		input.m_uniformFragmentOffsetBytes != entry.m_uniformFragmentOffsetBytes ||
		input.m_clearValid != entry.m_clearValid ||
		input.m_surfaceCleared != entry.m_surfaceCleared ||
		input.m_fixMask != entry.m_fixMask ||
		input.m_backgroundTextureAddress != entry.m_backgroundTextureAddress ||
		input.m_backgroundTextureWidth != entry.m_backgroundTextureWidth ||
		input.m_backgroundTextureHeight != entry.m_backgroundTextureHeight ||
		input.m_drawCount != entry.m_drawCount ||
		input.m_ispObjectType != entry.m_ispObjectType ||
		input.m_ispObjectTypeValid != entry.m_ispObjectTypeValid ||
		input.m_ispPointLineWidth != entry.m_ispPointLineWidth ||
		input.m_ispVisibilityEnable != entry.m_ispVisibilityEnable ||
		input.m_ispVisibilityIndex != entry.m_ispVisibilityIndex ||
		input.m_ispVisibilityOp != entry.m_ispVisibilityOp)
	{
		return false;
	}
	// m_vertexStreamDeviceAddresses is intentionally not compared: for client-array draws the
	// stream base is a per-frame frame-staging address. In the one-shot append the vertex-PDS
	// template is re-patched with every draw's own stream address, so the provider's staged
	// stream words (and first-draw stream base) are not part of the submitted kick.
	// m_mteStateDataDeviceAddress and m_uniformDataDeviceAddress are intentionally not
	// compared: the one-shot append re-patches them per state group.
	if (memcmp(input.m_uniformBufferAddresses, entry.m_uniformBufferAddresses,
		sizeof(entry.m_uniformBufferAddresses)) != 0 ||
		memcmp(input.m_blendState, entry.m_blendState, sizeof(entry.m_blendState)) != 0 ||
		memcmp(input.m_scissorState, entry.m_scissorState, sizeof(entry.m_scissorState)) != 0 ||
		memcmp(input.m_viewportState, entry.m_viewportState, sizeof(entry.m_viewportState)) != 0 ||
		memcmp(input.m_depthState, entry.m_depthState, sizeof(entry.m_depthState)) != 0 ||
		memcmp(input.m_stencilState, entry.m_stencilState, sizeof(entry.m_stencilState)) != 0 ||
		memcmp(input.m_polygonOffsetState, entry.m_polygonOffsetState,
			sizeof(entry.m_polygonOffsetState)) != 0 ||
		memcmp(input.m_clearColor, entry.m_clearColor, sizeof(entry.m_clearColor)) != 0)
	{
		return false;
	}
	for (uint32_t i = 0u; i < input.m_attributeCount; i++)
	{
		const BundleAttributePOD &a = input.m_attributes[i];
		const BundleAttributePOD &b = entry.m_attributes[i];
		if (a.m_registerIndex != b.m_registerIndex || a.m_size != b.m_size ||
			a.m_type != b.m_type || a.m_normalized != b.m_normalized ||
			a.m_stride != b.m_stride || a.m_offset != b.m_offset ||
			a.m_fixedPvr != b.m_fixedPvr)
		{
			return false;
		}
	}
	return true;
}

const ProgramLayerBundleProvider::FrameBundleCacheEntry *
ProgramLayerBundleProvider::findFrameBundleCacheEntry(const BundleFrameInputPOD &input) const
{
	if (m_layer == 0 || !frameBundleCacheEnabled() || input.m_oneShotRepatch == 0u ||
		input.m_samplerCount != 0u || input.m_samplers != 0 ||
		input.m_vertexStreamAddressCount > 4u ||
		input.m_attributeCount > kMaxVertexAttributes)
	{
		return 0;
	}
	for (uint32_t i = 0u; i < kg_frameBundleCacheEntries; i++)
	{
		if (cacheEntryMatches(m_frameBundleCache[i], input))
		{
			return &m_frameBundleCache[i];
		}
	}
	return 0;
}

bool ProgramLayerBundleProvider::peekFrameBundleCache(const BundleFrameInputPOD &input) const
{
	return findFrameBundleCacheEntry(input) != 0;
}

bool ProgramLayerBundleProvider::variantsCached(const BundleFrameInputPOD &input) const
{
	if (input.m_vertexProgramId == SGXL_INVALID_HANDLE ||
		input.m_fragmentProgramId == SGXL_INVALID_HANDLE)
	{
		return true; // clear-only bundle: no draw variants needed
	}
	const uint32_t hash = layoutHash(input);
	for (uint32_t i = 0u; i < kg_variantCacheEntries; i++)
	{
		const VariantCacheEntry &entry = m_variantCache[i];
		if (entry.m_valid != 0u &&
			entry.m_vertexProgram == input.m_vertexProgramId &&
			entry.m_fragmentProgram == input.m_fragmentProgramId &&
			entry.m_layoutHash == hash &&
			entry.m_colorSurfaceFormat == input.m_colorSurfaceFormat &&
			entry.m_msaaMode == input.m_msaaMode &&
			memcmp(entry.m_blendState, input.m_blendState,
				sizeof(entry.m_blendState)) == 0 &&
			entry.m_vertexVariant != kInvalidVariantId &&
			entry.m_fragmentVariant != kInvalidVariantId)
		{
			return true;
		}
	}
	return false;
}

uint32_t ProgramLayerBundleProvider::probeFrameBundleCache(
	const BundleFrameInputPOD &input) const
{
	if (m_layer == 0 || !frameBundleCacheEnabled() || input.m_oneShotRepatch == 0u)
	{
		// Cache disabled / not an overlap one-shot input: take the wait-and-reclaim path.
		return 2u;
	}
	if (findFrameBundleCacheEntry(input) != 0)
	{
		return 0u; // hit: no heap writes, no wait needed
	}
	// A miss can stay overlapped only when it will also be STORED (watermark raised): the
	// backend may later hit a cache-full miss in the same frame and reclaim the heaps to the
	// watermark, and resetting below an uncached emission made earlier in the frame would
	// corrupt it. Requiring a free entry + store headroom guarantees the emission becomes
	// part of the persistent cached region. Variants must already exist (variant creation is
	// the large allocation); cache-full/heap-full misses take the wait-and-reclaim path.
	if (!variantsCached(input))
	{
		return 2u;
	}
	if (m_frameBundleCacheNext >= kg_frameBundleCacheEntries ||
		input.m_attributeCount > kMaxVertexAttributes ||
		(input.m_attributeCount != 0u && input.m_attributes == 0) ||
		input.m_samplerCount != 0u || input.m_samplers != 0 ||
		input.m_vertexStreamAddressCount > 4u)
	{
		return 2u;
	}
	ProgramLayerStats hs;
	m_layer->getStats(&hs);
	const uint32_t kUsseEmit = 2048u;
	const uint32_t kUsseStoreReserve = 4096u;
	const uint32_t kPdsEmit = 4096u;
	const uint32_t kPdsStoreReserve = 8192u;
	if (hs.m_vertexUsseBytesUsed + kUsseEmit + kUsseStoreReserve > m_heaps.m_vertexUsseSize ||
		hs.m_fragmentUsseBytesUsed + kUsseEmit + kUsseStoreReserve >
			m_heaps.m_fragmentUsseSize ||
		hs.m_vertexPdsBytesUsed + kPdsEmit + kPdsStoreReserve > m_heaps.m_vertexPdsSize ||
		hs.m_fragmentPdsBytesUsed + kPdsEmit + kPdsStoreReserve >
			m_heaps.m_fragmentPdsSize)
	{
		return 2u;
	}
	return 1u;
}

void ProgramLayerBundleProvider::storeFrameBundleCache(const BundleFrameInputPOD &input,
	const BundleFrameOutputPOD &out)
{
	if (m_layer == 0 || !frameBundleCacheEnabled() || input.m_oneShotRepatch == 0u ||
		input.m_samplerCount != 0u || input.m_samplers != 0 ||
		input.m_vertexStreamAddressCount > 4u ||
		input.m_attributeCount > kMaxVertexAttributes)
	{
		return;
	}
	if (input.m_attributeCount != 0u && input.m_attributes == 0)
	{
		return;
	}
	// Keep headroom in the ProgramLayer emit heaps for later variants/uncached emissions:
	// cached bundles are never reclaimed, so refuse a new entry once the heaps are close to
	// full. This bounds cached-program memory even for apps with many shader variants.
	ProgramLayerStats heapStats;
	m_layer->getStats(&heapStats);
	const uint32_t kUsseReserve = 4096u;
	const uint32_t kPdsReserve = 8192u;
	if (heapStats.m_vertexUsseBytesUsed + kUsseReserve > m_heaps.m_vertexUsseSize ||
		heapStats.m_fragmentUsseBytesUsed + kUsseReserve > m_heaps.m_fragmentUsseSize ||
		heapStats.m_vertexPdsBytesUsed + kPdsReserve > m_heaps.m_vertexPdsSize ||
		heapStats.m_fragmentPdsBytesUsed + kPdsReserve > m_heaps.m_fragmentPdsSize)
	{
		g_cacheDebugSkipHeap++;
		cacheDebugLog("  store=skip-heap uV=%u/%u uF=%u/%u pV=%u/%u pF=%u/%u entries=%u",
			heapStats.m_vertexUsseBytesUsed, m_heaps.m_vertexUsseSize,
			heapStats.m_fragmentUsseBytesUsed, m_heaps.m_fragmentUsseSize,
			heapStats.m_vertexPdsBytesUsed, m_heaps.m_vertexPdsSize,
			heapStats.m_fragmentPdsBytesUsed, m_heaps.m_fragmentPdsSize,
			m_frameBundleCacheNext);
		return;
	}
	FrameBundleCacheEntry *entry = 0;
	for (uint32_t i = 0u; i < kg_frameBundleCacheEntries; i++)
	{
		if (m_frameBundleCache[i].m_valid == 0u)
		{
			entry = &m_frameBundleCache[i];
			break;
		}
	}
	if (entry == 0)
	{
		g_cacheDebugSkipFull++;
		cacheDebugLog("  store=skip-full entries=%u", m_frameBundleCacheNext);
		return;
	}
	zeroBytes(entry, sizeof(*entry));
	entry->m_vertexProgramId = input.m_vertexProgramId;
	entry->m_fragmentProgramId = input.m_fragmentProgramId;
	entry->m_width = input.m_width;
	entry->m_height = input.m_height;
	entry->m_pitch = input.m_pitch;
	entry->m_colorSurfaceAddress = input.m_colorSurfaceAddress;
	entry->m_colorSurfaceFormat = input.m_colorSurfaceFormat;
	entry->m_surfaceIsFramebuffer = input.m_surfaceIsFramebuffer;
	entry->m_msaaMode = input.m_msaaMode;
	entry->m_mteStateDataDeviceAddress = input.m_mteStateDataDeviceAddress;
	entry->m_uniformDataDeviceAddress = input.m_uniformDataDeviceAddress;
	for (uint32_t i = 0u; i < 16u; i++)
	{
		entry->m_uniformBufferAddresses[i] = input.m_uniformBufferAddresses[i];
	}
	entry->m_uniformFragmentOffsetBytes = input.m_uniformFragmentOffsetBytes;
	entry->m_attributeCount = input.m_attributeCount;
	for (uint32_t i = 0u; i < input.m_attributeCount; i++)
	{
		entry->m_attributes[i] = input.m_attributes[i];
	}
	entry->m_clearValid = input.m_clearValid;
	entry->m_surfaceCleared = input.m_surfaceCleared;
	entry->m_fixMask = input.m_fixMask;
	entry->m_backgroundTextureAddress = input.m_backgroundTextureAddress;
	entry->m_backgroundTextureWidth = input.m_backgroundTextureWidth;
	entry->m_backgroundTextureHeight = input.m_backgroundTextureHeight;
	for (uint32_t i = 0u; i < 4u; i++)
	{
		entry->m_clearColor[i] = input.m_clearColor[i];
	}
	entry->m_drawCount = input.m_drawCount;
	for (uint32_t i = 0u; i < 8u; i++)
	{
		entry->m_blendState[i] = input.m_blendState[i];
	}
	for (uint32_t i = 0u; i < 5u; i++)
	{
		entry->m_scissorState[i] = input.m_scissorState[i];
		entry->m_viewportState[i] = input.m_viewportState[i];
		entry->m_depthState[i] = input.m_depthState[i];
	}
	for (uint32_t i = 0u; i < 16u; i++)
	{
		entry->m_stencilState[i] = input.m_stencilState[i];
	}
	for (uint32_t i = 0u; i < 3u; i++)
	{
		entry->m_polygonOffsetState[i] = input.m_polygonOffsetState[i];
	}
	entry->m_ispObjectType = input.m_ispObjectType;
	entry->m_ispObjectTypeValid = input.m_ispObjectTypeValid;
	entry->m_ispPointLineWidth = input.m_ispPointLineWidth;
	entry->m_ispVisibilityEnable = input.m_ispVisibilityEnable;
	entry->m_ispVisibilityIndex = input.m_ispVisibilityIndex;
	entry->m_ispVisibilityOp = input.m_ispVisibilityOp;
	for (uint32_t i = 0u; i < FrameKickBundle::kg_maxVertexPdsWords; i++)
	{
		entry->m_vertexPdsWords[i] = m_bundle.m_vertexPdsWords[i];
	}
	entry->m_background = m_backgroundView;
	entry->m_output = out;
	entry->m_output.m_stateDataWords = entry->m_output.m_stateWordsCopy;
	entry->m_output.m_vertexPdsProgramWords = entry->m_vertexPdsWords;
	entry->m_output.m_backgroundBundle = out.m_backgroundBundle != 0 ? &entry->m_background : 0;
	entry->m_valid = 1u;
	m_frameBundleCacheNext++;
	// Keep the cached programs alive across beginFrame()'s heap reset: raise the reclaim
	// watermark to the end of this emission. Uncached emissions stay above the raised
	// watermark and are truncated by the next reset.
	m_layer->captureFrameProgramHeapBase();
	m_frameWatermarkCaptured = 1u;
	g_cacheDebugStores++;
	cacheDebugLog("  store=ok entries=%u heap uV=%u uF=%u pV=%u pF=%u",
		m_frameBundleCacheNext, heapStats.m_vertexUsseBytesUsed,
		heapStats.m_fragmentUsseBytesUsed, heapStats.m_vertexPdsBytesUsed,
		heapStats.m_fragmentPdsBytesUsed);
}

bool ProgramLayerBundleProvider::buildFrameBundle(const BundleFrameInputPOD &input,
	BundleFrameOutputPOD *out)
{
	if (m_layer == 0 || out == 0)
	{
		return false;
	}
	zeroBytes(out, sizeof(*out));

	// Frame-bundle cache hit: reuse the emitted programs and staged blocks unchanged.
	if (cacheDebugEnabled())
	{
		g_cacheDebugCalls++;
	}
	const FrameBundleCacheEntry *cached = findFrameBundleCacheEntry(input);
	const bool cacheDbg = cacheDebugEnabled();
	if (cacheDbg)
	{
		uint32_t sameProgSurface = 0u;
		for (uint32_t i = 0u; i < m_frameBundleCacheNext; i++)
		{
			const FrameBundleCacheEntry &e = m_frameBundleCache[i];
			if (e.m_valid != 0u &&
				e.m_vertexProgramId == input.m_vertexProgramId &&
				e.m_fragmentProgramId == input.m_fragmentProgramId &&
				e.m_colorSurfaceAddress == input.m_colorSurfaceAddress)
			{
				sameProgSurface++;
			}
		}
		if (cached != 0)
		{
			g_cacheDebugHits++;
		}
		else
		{
			g_cacheDebugMisses++;
		}
		ProgramLayerStats hs;
		m_layer->getStats(&hs);
		cacheDebugLog("call=%u %s prog=%u/%u surf=0x%08X %ux%u pitch=%u draws=%u attrs=%u "
			"clear=%u cleared=%u bgTex=0x%08X ubo0=0x%08X uboOff=%u color=%.2f/%.2f/%.2f/%u "
			"streams=%u entries=%u samePS=%u heap uV=%u/%u uF=%u/%u pV=%u/%u pF=%u/%u",
			g_cacheDebugCalls, cached != 0 ? "HIT " : "MISS", input.m_vertexProgramId,
			input.m_fragmentProgramId, input.m_colorSurfaceAddress, input.m_width,
			input.m_height, input.m_pitch, input.m_drawCount, input.m_attributeCount,
			input.m_clearValid, input.m_surfaceCleared, input.m_backgroundTextureAddress,
			input.m_uniformBufferAddresses[0], input.m_uniformFragmentOffsetBytes,
			input.m_clearColor[0], input.m_clearColor[1], input.m_clearColor[2],
			(unsigned)(input.m_clearColor[3] * 255.0f), input.m_vertexStreamAddressCount,
			m_frameBundleCacheNext, sameProgSurface, hs.m_vertexUsseBytesUsed,
			m_heaps.m_vertexUsseSize, hs.m_fragmentUsseBytesUsed,
			m_heaps.m_fragmentUsseSize, hs.m_vertexPdsBytesUsed, m_heaps.m_vertexPdsSize,
			hs.m_fragmentPdsBytesUsed, m_heaps.m_fragmentPdsSize);
	}
	if (cached != 0)
	{
		*out = cached->m_output;
		out->m_stateDataWords = out->m_stateWordsCopy;
		out->m_vertexPdsProgramWords = cached->m_vertexPdsWords;
		out->m_backgroundBundle = 0;
		if (cached->m_output.m_backgroundBundle != 0)
		{
			m_backgroundView = cached->m_background;
			out->m_backgroundBundle = &m_backgroundView;
		}
		return true;
	}

	const bool clearOnly = input.m_vertexProgramId == SGXL_INVALID_HANDLE ||
		input.m_fragmentProgramId == SGXL_INVALID_HANDLE;

	// Per-frame programs are reclaimed once at the frame boundary (beginFrame), not per
	// kick: resetting the heaps between two kicks of the same frame would overwrite the
	// previous kick's USSE/PDS programs while the GPU may still be executing them (e.g. a
	// GL2 clear followed by a GLSL draw in the same frame).
	VariantId vertexVariant = kInvalidVariantId;
	VariantId fragmentVariant = kInvalidVariantId;
	if (!clearOnly &&
		!ensureDrawVariants(input, &vertexVariant, &fragmentVariant))
	{
		SGXL_LOG_ERROR("sgxl::ProgramLayerBundleProvider: variant creation failed");
		return false;
	}
	if (m_frameWatermarkCaptured == 0u)
	{
		// Reclaim watermark: cached variants up to here survive to the next frame;
		// the per-kick programs emitted below are truncated by the next beginFrame().
		m_layer->captureFrameProgramHeapBase();
		m_frameWatermarkCaptured = 1u;
	}

	FrameKickBundleDesc desc;
	zeroBytes(&desc, sizeof(desc));
	desc.m_structVersion = kCompiledProgramVersion;
	desc.m_msaaMode = input.m_msaaMode <= 2u ? input.m_msaaMode : 0u;
	desc.m_forcePdsState = input.m_samplerCount != 0u ? 1u : 0u;
	for (uint32_t uboSlot = 0; uboSlot < 16u; uboSlot++)
	{
		desc.m_uniformBufferAddresses[uboSlot] = input.m_uniformBufferAddresses[uboSlot];
	}
	desc.m_vertexVariant = vertexVariant;
	desc.m_fragmentVariant = fragmentVariant;
	// The hardware background object is mandatory for colour-enabled kicks: without it
	// the PBE does not complete colour tiles, so include it unconditionally.
	desc.m_flags = kFrameBundleIncludeBackground |
		(clearOnly ? kFrameBundleClearOnly : 0u);

	desc.m_regionXMax = input.m_width - 1u;
	desc.m_regionYMax = input.m_height - 1u;
	if (input.m_viewportState[0] != 0u)
	{
		desc.m_viewportValid = 1u;
		desc.m_viewportX = input.m_viewportState[1];
		desc.m_viewportY = input.m_viewportState[2];
		desc.m_viewportWidth = input.m_viewportState[3];
		desc.m_viewportHeight = input.m_viewportState[4];
	}
	{
		// GL scissor -> MTE region clip (gxm context_state.c sceGxmSetRegionClip: 32-pixel
		// tile units, OUTSIDE clip mode in bit 31; y is flipped from GL bottom-left window
		// coordinates to the surface's top-left tile coordinates).
		const uint32_t *scissor = input.m_scissorState;
		uint32_t clip0;
		uint32_t clip1;
		const int32_t width = (int32_t)input.m_width;
		const int32_t height = (int32_t)input.m_height;
		if (scissor[0] != 0u && scissor[3] != 0u && scissor[4] != 0u)
		{
			int32_t x = (int32_t)scissor[1];
			int32_t y = height - (int32_t)scissor[2] - (int32_t)scissor[4];
			int32_t w = (int32_t)scissor[3];
			int32_t h = (int32_t)scissor[4];
			if (x < 0) { w += x; x = 0; }
			if (y < 0) { h += y; y = 0; }
			if (x + w > width) { w = width - x; }
			if (y + h > height) { h = height - y; }
			if (w <= 0 || h <= 0)
			{
				// Empty scissor: clip everything by using an outside region of zero tiles.
				w = 1;
				h = 1;
				x = 0;
				y = 0;
			}
			const uint32_t tileXMin = (uint32_t)x >> 5;
			const uint32_t tileYMin = (uint32_t)y >> 5;
			const uint32_t tileXMax = ((uint32_t)x + (uint32_t)w - 1u) >> 5;
			const uint32_t tileYMax = ((uint32_t)y + (uint32_t)h - 1u) >> 5;
			clip0 = (tileXMax & SGXL_ISP_REGION_CLIP_TILE_MAX_MASK) | SGXL_ISP_REGION_CLIP_HEADER_BIT |
				((tileXMin << SGXL_ISP_REGION_CLIP_TILE_MIN_SHIFT) & SGXL_ISP_REGION_CLIP_TILE_MIN_MASK);
			clip1 = (tileYMax & SGXL_ISP_REGION_CLIP_TILE_MAX_MASK) |
				((tileYMin << SGXL_ISP_REGION_CLIP_TILE_MIN_SHIFT) & SGXL_ISP_REGION_CLIP_TILE_MIN_MASK);
		}
		else
		{
			clip0 = SGXL_ISP_REGION_CLIP_HEADER_BIT | (((input.m_width - 1u) >> 5) & 0xffu);
			clip1 = ((input.m_height - 1u) >> 5) & 0xffu;
		}
		desc.m_regionClip[0] = clip0;
		desc.m_regionClip[1] = clip1;
		desc.m_regionClipValid = 1u;
	}
	{
		// Primitive-class ISP object type (lines need OBJTYPE_LINE, points/sprite modes).
		desc.m_ispObjectType = input.m_ispObjectType;
		desc.m_ispObjectTypeValid = input.m_ispObjectTypeValid;
		desc.m_ispPointLineWidth = input.m_ispPointLineWidth;
		desc.m_ispPointLineWidthValid = 1u;
	}
	// Occlusion-query visibility test of the group's first draw (core/query_state.h): the
	// ProgramLayer writes the GXM enable/index/op bits into the group's MTE ISP state words.
	desc.m_ispVisibilityEnable = input.m_ispVisibilityEnable;
	desc.m_ispVisibilityIndex = input.m_ispVisibilityIndex;
	desc.m_ispVisibilityOp = input.m_ispVisibilityOp;
	{
		// GL depth state -> MTE ISP depth bits (gxm context_state.c). Depth test disabled:
		// func ALWAYS and writes disabled (GLES does not update the depth buffer without the
		// depth test). The gxm func values are the official SCE_GXM_DEPTH_FUNC_* constants.
		static const uint32_t kGxmDepthFuncs[8] =
		{
			SGXL_GXM_DEPTH_FUNC_NEVER, // GL_NEVER
			SGXL_GXM_DEPTH_FUNC_LESS, // GL_LESS
			SGXL_GXM_DEPTH_FUNC_EQUAL, // GL_EQUAL
			SGXL_GXM_DEPTH_FUNC_LESS_EQUAL, // GL_LEQUAL
			SGXL_GXM_DEPTH_FUNC_GREATER, // GL_GREATER
			SGXL_GXM_DEPTH_FUNC_NOT_EQUAL, // GL_NOTEQUAL
			SGXL_GXM_DEPTH_FUNC_GREATER_EQUAL, // GL_GEQUAL
			SGXL_GXM_DEPTH_FUNC_ALWAYS // GL_ALWAYS
		};
		const uint32_t *depth = input.m_depthState;
		if (depth[0] != 0u)
		{
			// Depth test enabled for this draw: publish the gxm depth func + write-disable
			// bits.
			uint32_t index = depth[2] >= 0x0200u ? depth[2] - 0x0200u : 1u;
			if (index > 7u) { index = 1u; }
			uint32_t bits = kGxmDepthFuncs[index];
			if (depth[1] == 0u) { bits |= SGXL_ISP_DEPTH_WRITE_DISABLE; }
			desc.m_ispDepthBits = bits;
			desc.m_ispDepthValid = 1u;
			// glDepthRange: MTE viewport z words are zOffset = (near+far)/2 and
			// zScale = (far-near)/2 (gxm sceGxmSetViewport order: x,y,z offset/scale).
			union FloatBits5 { uint32_t m_bits; float m_float; };
			FloatBits5 nearValue;
			FloatBits5 farValue;
			FloatBits5 scaleValue;
			FloatBits5 offsetValue;
			nearValue.m_bits = depth[3];
			farValue.m_bits = depth[4];
			float nearZ = nearValue.m_float;
			float farZ = farValue.m_float;
			if (!(nearZ >= 0.0f && nearZ <= 1.0f)) { nearZ = 0.0f; }
			if (!(farZ >= 0.0f && farZ <= 1.0f)) { farZ = 1.0f; }
			scaleValue.m_float = (farZ - nearZ) * 0.5f;
			offsetValue.m_float = (nearZ + farZ) * 0.5f;
			desc.m_viewportZScale = scaleValue.m_bits;
			desc.m_viewportZOffset = offsetValue.m_bits;
			desc.m_viewportZValid = 1u;
		}
		else
		{
			// GL: when the depth test is disabled no depth writes happen and no compare is
			// performed. The gxm default MTE ISP state (0x00C00200) is LESS_EQUAL with depth
			// writes ENABLED, which would make a colour-clear triangle write depth 0.5
			// full-screen and depth-occlude every later draw with depth > 0.5. Publish
			// ALWAYS + DEPTH_WRITE_DISABLE for depth-disabled draws.
			desc.m_ispDepthBits = (SGXL_GXM_DEPTH_FUNC_ALWAYS | SGXL_ISP_DEPTH_WRITE_DISABLE); // SCE_GXM_DEPTH_FUNC_ALWAYS | DEPTH_WRITE_DISABLE
			desc.m_ispDepthValid = 1u;
		}
	}
	{
		// GL_POLYGON_OFFSET_FILL -> PVR SGX543/544 ISP control word B depth-bias fields
		// (PVR GLES2 validate.c:3633-3653; SGX_FEATURE_VISTEST_IN_MEMORY layout):
		//   DBIASUNITS  bits [20:16] (5-bit signed)
		//   DBIASFACTOR bits [25:21] (5-bit signed)
		// Clamped to [-16, 15] like PVR; the same word is written to the MTE front/back bias
		// words (GXM_BIAS_UNITS/SLOPE shifts 16/21 match this layout). Groups with the
		// fill-offset disabled emit word B bias bits 0, which resets the bias for later draws.
		if (input.m_polygonOffsetState[0] != 0u)
		{
			union FloatBits { float m_float; uint32_t m_bits; };
			FloatBits factorBits;
			FloatBits unitsBits;
			factorBits.m_bits = input.m_polygonOffsetState[1];
			unitsBits.m_bits = input.m_polygonOffsetState[2];
			int32_t units = (int32_t)unitsBits.m_float;
			int32_t factor = (int32_t)factorBits.m_float;
			if (units < -16) { units = -16; }
			if (units > 15) { units = 15; }
			if (factor < -16) { factor = -16; }
			if (factor > 15) { factor = 15; }
			const uint32_t biasWord = (((uint32_t)units & 0x1Fu) << 16u) |
				(((uint32_t)factor & 0x1Fu) << 21u);
			desc.m_ispBiasWord = biasWord;
			desc.m_ispBiasValid = 1u;
		}
	}
	{
		// GL stencil state -> ISP A stencil bits + ISPC words (gxm context_state.c:184-234).
		// GXM_ISP_STENCIL_ENABLE (ISPA bit8 CPRES) gates the test; SREF is bits [7:0]; the
		// 2-sided bit is ISPA bit11. Func values are SCE_GXM_STENCIL_FUNC_* = (func-GL_NEVER)
		// << 25; ops are the GL order mapped to the gxm SOP numbering.
		static const uint32_t kGxmStencilFuncs[8] =
		{
			SGXL_GXM_STENCIL_FUNC_NEVER, // GL_NEVER
			SGXL_GXM_STENCIL_FUNC_LESS, // GL_LESS
			SGXL_GXM_STENCIL_FUNC_EQUAL, // GL_EQUAL
			SGXL_GXM_STENCIL_FUNC_LESS_EQUAL, // GL_LEQUAL
			SGXL_GXM_STENCIL_FUNC_GREATER, // GL_GREATER
			SGXL_GXM_STENCIL_FUNC_NOT_EQUAL, // GL_NOTEQUAL
			SGXL_GXM_STENCIL_FUNC_GREATER_EQUAL, // GL_GEQUAL
			SGXL_GXM_STENCIL_FUNC_ALWAYS // GL_ALWAYS
		};
		const uint32_t *stencil = input.m_stencilState;
		if (stencil[0] != 0u)
		{
			auto encodeFace = [](const uint32_t *face, uint32_t ref, bool twoSided) -> uint32_t
			{
				uint32_t index = face[0] >= 0x0200u ? face[0] - 0x0200u : 7u;
				if (index > 7u) { index = 7u; }
				const uint32_t compareMask = face[2] & 0xFFu;
				const uint32_t writeMask = face[3] & 0xFFu;
				uint32_t word = kGxmStencilFuncs[index] |
					(compareMask << 8u) | writeMask;
				auto encodeOp = [](uint32_t glOp) -> uint32_t
				{
					switch (glOp)
					{
					case GL_KEEP: return 0u;
					case GL_ZERO: return 1u;
					case GL_REPLACE: return 2u;
					case GL_INCR: return 3u;
					case GL_DECR: return 4u;
					case GL_INVERT: return 5u;
					case GL_INCR_WRAP: return 6u;
					case GL_DECR_WRAP: return 7u;
					default: return 0u;
					}
				};
				word |= (encodeOp(face[4]) << 22u) | (encodeOp(face[5]) << 19u) |
					(encodeOp(face[6]) << 16u);
				(void)ref;
				(void)twoSided;
				return word;
			};
			const uint32_t frontRef = stencil[2] & 0xFFu;
			const uint32_t backRef = stencil[9] & 0xFFu;
			const bool twoSided = stencil[15] != 0u;
			desc.m_ispStencilWordFront = encodeFace(&stencil[1], frontRef, twoSided);
			desc.m_ispStencilWordBack = encodeFace(&stencil[8], backRef, twoSided);
			desc.m_ispStencilIspBits = (frontRef & 0xFFu) | 0x100u /*CPRES*/ |
				(twoSided ? 0x800u : 0u);
			desc.m_ispStencilValid = 1u;
		}
	}
	desc.m_mteStateDataDeviceAddress = input.m_mteStateDataDeviceAddress;
	desc.m_fixMask = input.m_fixMask;

	// Colour surface / background words: the six words the EOT USSE program loads as PBE
	// state. These carry PBE_ENABLE (COUNT), the tile-relative control bit and the
	// <<12-encoded clip rectangle; wrong values make the PBE emit no pixels at all
	// (ref/vita_re libgpu_es4/surface.c:169-177, codegen pixevent).
	if ((input.m_fixMask & 0x04u) != 0u)
	{
		// input.m_pitch is the surface pitch in PIXELS (display getPitch() and FBO
		// stride are both pixels); do NOT divide by bytes-per-pixel here.
		const uint32_t colorSurfaceStridePixels =
			input.m_pitch != 0u ? input.m_pitch : input.m_width;
		// F16 targets use the native F16 PBE format on draws (convert only for the clear
		// program, which outputs 32-bit values); sRGB targets always convert from the 64-bit
		// (F16x4) pixel output into the A8B8G8R8 surface with gamma-on-write.
		const uint32_t pbeOutputMode =
			((input.m_colorSurfaceFormat == 1u && clearOnly) ||
				input.m_colorSurfaceFormat == 2u) ? 0x02000000u : 0u;
		const streams::ColorSurfaceWords surfaceWords = streams::buildColorSurfaceWords(
			input.m_width, input.m_height, colorSurfaceStridePixels,
			input.m_colorSurfaceAddress, pbeOutputMode, input.m_colorSurfaceFormat,
			input.m_msaaMode != 0u ? 1u : 0u);
		if (input.m_colorSurfaceFormat != 0u)
		{
			SGXL_LOG_WARN("sgxl: float colour surface fmt=%u format=0x%08X stride=0x%X "
				"clearOnly=%u "
				"convert=%u %ux%u", input.m_colorSurfaceFormat, surfaceWords.m_format,
				surfaceWords.m_stride, clearOnly ? 1u : 0u, pbeOutputMode != 0u ? 1u : 0u,
				input.m_width, input.m_height);
		}
		desc.m_colorSurface.m_format = surfaceWords.m_format;
		desc.m_colorSurface.m_data = surfaceWords.m_data;
		desc.m_colorSurface.m_stride = surfaceWords.m_stride;
		desc.m_colorSurface.m_control = surfaceWords.m_control;
		desc.m_colorSurface.m_reserved = surfaceWords.m_reserved;
		desc.m_colorSurface.m_clipMin = surfaceWords.m_clipMin;
		desc.m_colorSurface.m_clipMax = surfaceWords.m_clipMax;
		if ((input.m_fixMask & 0x800u) != 0u)
		{
			// Internal mask bit11: disable PBE writes (format PBE_ENABLE off, data 0,
			// control 0), leaving only pixel-stage program execution so a draw-path GPU
			// fault can be attributed to either the PBE memory write or the pixel stage.
			desc.m_colorSurface.m_format &= ~SGXL_ISP_PBE_WRITE_ENABLE;
			desc.m_colorSurface.m_data = 0u;
			desc.m_colorSurface.m_control = 0u;
			SGXL_LOG_INFO("sgxl: PBE writes disabled for experiment (mask bit11)");
		}
	}
	else
	{
		// Fallback colour-surface words used when internal mask bit2 is off.
		desc.m_colorSurface.m_format = SGXL_PBE_FORMAT_ABGR8;
		desc.m_colorSurface.m_data = input.m_colorSurfaceAddress;
		desc.m_colorSurface.m_stride =
			((input.m_pitch != 0u ? input.m_pitch : input.m_width) >> 1) - 1u;
		desc.m_colorSurface.m_control = input.m_msaaMode != 0u ? 1u : 0u;
		desc.m_colorSurface.m_reserved = 0u;
		desc.m_colorSurface.m_clipMin = 0u;
		desc.m_colorSurface.m_clipMax = (input.m_width - 1u) |
			((input.m_height - 1u) << 16);
	}
	desc.m_background.m_format = input.m_colorSurfaceFormat == 3u
		? 0x80800000u : SGXL_PBE_FORMAT_ABGR8;
	const bool wideOutputRegisters = input.m_colorSurfaceFormat == 1u ||
		input.m_colorSurfaceFormat == 2u;
	desc.m_background.m_outputRegisterSize = wideOutputRegisters ? 1u : 0u;
	desc.m_doublePixelPartitions = wideOutputRegisters ? 1u : 0u;
	desc.m_surfaceIsFramebuffer = input.m_surfaceIsFramebuffer;

	// The background object samples the colour surface through a linear A8B8G8R8 TAG
	// texture descriptor (encoding: backend/texture_desc.cpp encodeTextureHardware;
	// A8B8G8R8 = U8U8U8U8 0x0C000000, linear 0x60000000, clamp addressing).
	if ((input.m_fixMask & 0x08u) != 0u)
	{
		// gxm sceGxmColorSurfaceInit initialises backgroundTex from
		// gxmColorFormatGetTextureFormat(A8B8G8R8): SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8
		// (0x0C000000) with the ABGR swizzle (0, SDK gxm/texture.h/constants.h), because
		// A8B8G8R8 is the legacy alias of U8U8U8U8_ABGR. The BGRA swizzle would rotate
		// every sampled channel by one byte (blue tile rings, wrong clear colour through
		// the background object).
		// U8_R colour targets are sampled by the background object with a U8_R LINEAR
		// descriptor (base format 0, SWIZ_R); other targets keep the A8B8G8R8 background
		// texture.
		const uint32_t format = input.m_colorSurfaceFormat == 3u
			? 0x00000000u : SGXL_TEX_FORMAT_U8U8U8U8_ABGR;
		const bool solidTexture = (input.m_fixMask & 0x10u) != 0u &&
			input.m_backgroundTextureAddress != 0u &&
			input.m_backgroundTextureWidth != 0u && input.m_backgroundTextureHeight != 0u;
		const uint32_t texWidth = solidTexture ? input.m_backgroundTextureWidth : input.m_width;
		const uint32_t texHeight = solidTexture ? input.m_backgroundTextureHeight : input.m_height;
		const uint32_t texAddress = solidTexture ? input.m_backgroundTextureAddress :
			input.m_colorSurfaceAddress;
		{
			static uint32_t s_bgLogs = 0u;
			if (s_bgLogs < 12u)
			{
				SGXL_LOG_INFO("sgxl: bg bundle: clearValid=%u solid=%u texAddr=0x%08X "
					"texW=%u texH=%u colorSurface=0x%08X bgW=%u bgH=%u",
					input.m_clearValid, solidTexture ? 1u : 0u, texAddress, texWidth,
					texHeight, input.m_colorSurfaceAddress, input.m_width, input.m_height);
				s_bgLogs++;
			}
		}

		desc.m_background.m_textureControl[0] = SGXL_TEX_CONTROL0_ABGR8888;
		desc.m_background.m_textureControl[1] = (texHeight - 1u) | SGXL_TEX_CONTROL_LINEAR |
			((texWidth - 1u) << 12) | (format & SGXL_TEX_FORMAT_HI_MASK);
		desc.m_background.m_textureControl[2] = texAddress & SGXL_TEX_ADDRESS_MASK;
		desc.m_background.m_textureControl[3] = ((format & SGXL_TEX_FORMAT_LO_MASK) << 16) |
			SGXL_TEX_CONTROL_DIMENSIONS_BIT;
	}
	else
	{
		desc.m_background.m_textureControl[0] = SGXL_PBE_FORMAT_ABGR8;
		desc.m_background.m_textureControl[1] = input.m_colorSurfaceAddress;
		desc.m_background.m_textureControl[2] = desc.m_colorSurface.m_stride;
		desc.m_background.m_textureControl[3] = 0u;
	}
	desc.m_background.m_width = input.m_width;
	desc.m_background.m_height = input.m_height;

	zeroBytes(&m_bundle, sizeof(m_bundle));
	if (m_layer->buildFrameKickBundle(desc, &m_bundle) != kShaderResultOk)
	{
		SGXL_LOG_ERROR("sgxl::ProgramLayerBundleProvider: buildFrameKickBundle failed");
		return false;
	}
	{
		static uint32_t s_providerBaseLog2 = 0u;
		if (s_providerBaseLog2 < 8u)
		{
			SGXL_LOG_INFO("sgxl: provider bundle built clearOnly=%u base=%u word2=%u "
				"fragDmaWords=%u entries=%u", clearOnly ? 1u : 0u,
				m_bundle.m_pdsStateBaseWordIndex, m_bundle.m_pdsStateWordIndex,
				m_bundle.m_fragmentUniformDmaWordCount,
				m_bundle.m_fragmentUniformDmaEntryCount);
			s_providerBaseLog2++;
		}
	}

out->m_valid = 1u;
	out->m_stateJobProgramAddress = m_bundle.m_vertexStateJob.m_pdsDeviceAddress;
	out->m_stateJobProgramDataSize = m_bundle.m_vertexStateJob.m_pdsDataSizeBytes;
	out->m_stateJobProgramWordCount = m_bundle.m_vertexStateJob.m_pdsWordCount;
	for (uint32_t stateWord = 0; stateWord < 11u; stateWord++)
	{
		out->m_stateJobProgramWords[stateWord] =
			stateWord < m_bundle.m_vertexStateJob.m_pdsWordCount ?
				m_bundle.m_vertexStateJob.m_pdsWords[stateWord] : 0u;
	}
	// Stable copy of the MTE state words for backend patching (pdsState[2]).

	out->m_stateWordCount = m_bundle.m_mteStateWordCount;
	out->m_pdsStateWordIndex = m_bundle.m_pdsStateWordIndex;
	for (uint32_t stateWord = 0; stateWord < 25u; stateWord++)
	{
		out->m_stateWordsCopy[stateWord] = stateWord < out->m_stateWordCount ?
			m_bundle.m_mteStateWords[stateWord] : 0u;
	}
	out->m_stateDataWords = out->m_stateWordsCopy;
	out->m_stateDataWordCount = out->m_stateWordCount;
	out->m_stateJobUsePipe = m_bundle.m_vertexStateJob.m_usePipe;
	out->m_stateJobPartitions = m_bundle.m_vertexStateJob.m_partitions;
	// gxm context_flush.c: gxmVdmWriteVertexState(..., program->secondaryRegCount, ...):
	// the vertex-state object's USEATTRIBUTESIZE is the program's secondary register
	// count (rounded up to dwords), NOT the MTE state-word count (which would make the
	// TA read too many attribute dwords and fault the GPU).
	out->m_vertexStateJobUseAttributeWords =
		(m_bundle.m_vertexVariant.m_secondaryRegisterCount + 3u) >> 2u;
	out->m_vertexPdsAddress = m_bundle.m_vertexVariant.m_pdsProgramAddress;
	out->m_vertexPdsDataSize = m_bundle.m_vertexVariant.m_pdsDataSizeBytes;
	out->m_vertexPdsDataSizeBytes = m_bundle.m_vertexVariant.m_pdsDataSizeBytes;
	if (m_bundle.m_vertexVariant.m_pdsProgramAddress != kInvalidGpuAddress &&
		m_bundle.m_vertexVariant.m_pdsProgramAddress >= m_heaps.m_vertexPdsBase &&
		m_bundle.m_vertexVariant.m_pdsProgramAddress - m_heaps.m_vertexPdsBase <
			m_heaps.m_vertexPdsSize)
	{
		out->m_vertexPdsDataWords = (const uint32_t *)(m_heaps.m_vertexPdsCpu +
			(m_bundle.m_vertexVariant.m_pdsProgramAddress - m_heaps.m_vertexPdsBase));
		out->m_vertexPdsDataWordCount = m_bundle.m_vertexVariant.m_pdsDataSizeBytes / 4u;
	out->m_vertexPdsProgramWords = m_bundle.m_vertexPdsWords;
	out->m_vertexPdsProgramWordCount = m_bundle.m_vertexPdsWordCount;
	}
	const uint32_t patchCount = m_bundle.m_vertexVariant.m_streamPatchCount < 8u ?
		m_bundle.m_vertexVariant.m_streamPatchCount : 8u;
	out->m_streamPatchCount = m_bundle.m_vertexVariant.m_streamPatches != 0 ? patchCount : 0u;
	for (uint32_t i = 0; i < out->m_streamPatchCount; i++)
	{
		out->m_streamPatches[i].m_streamIndex =
			m_bundle.m_vertexVariant.m_streamPatches[i].m_streamIndex;
		out->m_streamPatches[i].m_byteOffset =
			m_bundle.m_vertexVariant.m_streamPatches[i].m_byteOffset;
		out->m_streamPatches[i].m_dataWord =
			m_bundle.m_vertexVariant.m_streamPatches[i].m_dataWord;
	}
	out->m_vertexAttributePayloadBytes = m_bundle.m_vertexVariant.m_attributePayloadBytes;
	out->m_vertexDmsMaxInputInstances = m_bundle.m_vertexDmsMaxInputInstances;
	out->m_vertexDmsMaxVerticesPerPartition = m_bundle.m_vertexDmsMaxVerticesPerPartition;
	out->m_vertexDmsWord = m_bundle.m_vertexDmsWord;
	out->m_terminateProgramAddress = m_bundle.m_terminateJob.m_placeholder;
	out->m_terminateDataSize = m_bundle.m_terminateJob.m_dataSizeBytes;
	out->m_edmPixelPdsAddress = m_bundle.m_edmPixelPdsAddress;
	out->m_edmPixelPdsDataSize = m_bundle.m_edmPixelPdsDataSize;
	out->m_edmPixelPdsInfo = m_bundle.m_edmPixelPdsInfo;
	out->m_doublePixelPartitions = m_bundle.m_doublePixelPartitions;
	for (uint32_t i = 0; i < 3u; i++)
	{
		out->m_specObject[i] = m_bundle.m_specObject[i];
		out->m_backgroundPdsState[i] = m_bundle.m_specObject[i];
	}
	out->m_hasBackground = m_bundle.m_hasBackground;

	// Per-frame uniform DMA patch: the annotated word carrying the default uniform
	// buffer device address gets the backend's uniform block address.
	out->m_uniformDmaWordCount = m_bundle.m_uniformDmaWordCount;
	if (m_bundle.m_uniformDmaWordCount <= 16u)
	{
		for (uint32_t i = 0; i < m_bundle.m_uniformDmaWordCount; i++)
		{
			out->m_uniformDmaBlock[i] = m_bundle.m_uniformDmaBlock[i];
		}
	}
	if (input.m_uniformDataDeviceAddress != 0u)
	{
		for (uint32_t i = 0; i < m_bundle.m_annotationCount; i++)
		{
			const emit::KickWordAnnotation &annotation = m_bundle.m_annotations[i];
			if (annotation.m_wordKind == emit::kKickWordUniformAddress &&
				annotation.m_blockOffsetWords < 16u)
			{
				out->m_uniformDmaBlock[annotation.m_blockOffsetWords] =
					input.m_uniformDataDeviceAddress + annotation.m_targetOffsetBytes;
			}
		}
	}

	// Stage the two per-draw blocks from the ProgramLayer bundle: uniform
	// DMA (word0 patched with the default-UB device address) and vertex PDS (stream
	// address words patched with the draw stream addresses).
	out->m_uniformDmaStagedWordCount = 0;
	out->m_uniformDmaDefaultUbWordCount = m_bundle.m_uniformDmaDefaultUbWordCount;
	for (uint32_t i = 0; i < m_bundle.m_uniformDmaDefaultUbWordCount && i < 8u; i++)
	{
		out->m_uniformDmaDefaultUbWords[i] = m_bundle.m_uniformDmaDefaultUbWords[i];
	}
	if (input.m_uniformDataDeviceAddress != 0u)
	{
		sgxl::stageUniformDmaBlock(m_bundle, out->m_uniformDmaStagedWords, 16u,
			input.m_uniformDataDeviceAddress, &out->m_uniformDmaStagedWordCount);
		// stageUniformDmaBlock rebinds the first default-UB word; rebind all split entries.
		for (uint32_t i = 0; i < out->m_uniformDmaDefaultUbWordCount && i < 8u; i++)
		{
			const uint32_t word = out->m_uniformDmaDefaultUbWords[i];
			if (word < out->m_uniformDmaStagedWordCount)
			{
				out->m_uniformDmaStagedWords[word] = input.m_uniformDataDeviceAddress;
			}
		}
	}
	else if (m_bundle.m_uniformDmaWordCount != 0u &&
		m_bundle.m_uniformDmaWordCount <= 16u)
	{
		// VTF-only programs (no default uniform block): still stage the DMA block so the
		// bufferIndex-19 constant-texture block reaches the vertex stage. The backend patches
		// the constant-block device address word.
		for (uint32_t i = 0; i < m_bundle.m_uniformDmaWordCount; i++)
		{
			out->m_uniformDmaStagedWords[i] = m_bundle.m_uniformDmaBlock[i];
		}
		out->m_uniformDmaStagedWordCount = m_bundle.m_uniformDmaWordCount;
	}

	// Stage the GXP literal/constant block: literals verbatim, default-uniform-buffer refs
	// patched with this draw's uniform buffer address.
	out->m_constantBlockStagedWordCount = 0;
	out->m_constantBlockDmaWordIndex = m_bundle.m_constantBlockDmaWordIndex;
	out->m_constantTextureCount = m_bundle.m_constantTextureCount;
	for (uint32_t i = 0; i < m_bundle.m_constantTextureCount &&
		i < FrameKickBundle::kg_maxConstantTextureRefs; i++)
	{
		out->m_constantTextureDataWord[i] = m_bundle.m_constantTextureDataWord[i];
		out->m_constantTextureWord[i] = m_bundle.m_constantTextureWord[i];
	}
	out->m_constantUboRefCount = m_bundle.m_constantUboRefCount;
	for (uint32_t i = 0; i < m_bundle.m_constantUboRefCount && i < 8u; i++)
	{
		out->m_constantUboRefDataWord[i] = m_bundle.m_constantUboRefDataWord[i];
		out->m_constantUboRefBufferIndex[i] = m_bundle.m_constantUboRefBufferIndex[i];
		out->m_constantUboRefOffset[i] = m_bundle.m_constantUboRefOffset[i];
	}
	if (m_bundle.m_constantBlockWordCount != 0u &&
		m_bundle.m_constantBlockWordCount <= FrameKickBundle::kg_maxConstantBlockWords)
	{
		const uint32_t blockWords = m_bundle.m_constantBlockWordCount;
		for (uint32_t i = 0; i < blockWords; i++)
		{
			out->m_constantBlockStagedWords[i] = m_bundle.m_constantBlockWords[i];
		}
		if (input.m_uniformDataDeviceAddress != 0u)
		{
			for (uint32_t i = 0; i < m_bundle.m_constantBlockDefaultUbPatchCount && i < 8u; i++)
			{
				const uint32_t word = m_bundle.m_constantBlockDefaultUbPatchWord[i];
				if (word < blockWords)
				{
					out->m_constantBlockStagedWords[word] =
						input.m_uniformDataDeviceAddress +
						m_bundle.m_constantBlockDefaultUbPatchByteOffset[i];
				}
			}
		}
		out->m_constantBlockStagedWordCount = blockWords;
		out->m_constantBlockDefaultUbPatchCount =
			m_bundle.m_constantBlockDefaultUbPatchCount;
		for (uint32_t i = 0; i < m_bundle.m_constantBlockDefaultUbPatchCount && i < 8u; i++)
		{
			out->m_constantBlockDefaultUbPatchWord[i] =
				m_bundle.m_constantBlockDefaultUbPatchWord[i];
			out->m_constantBlockDefaultUbPatchByteOffset[i] =
				m_bundle.m_constantBlockDefaultUbPatchByteOffset[i];
		}
		static uint32_t s_constBlockLogs = 0u;
		if (s_constBlockLogs < 8u)
		{
			s_constBlockLogs++;
			SGXL_LOG_INFO("sgxl: constant block staged words=%u dmaWord=%u ubPatches=%u",
				blockWords, out->m_constantBlockDmaWordIndex,
				m_bundle.m_constantBlockDefaultUbPatchCount);
		}
	}
	out->m_vertexPdsStagedWordCount = 0;
	out->m_vertexPdsStagedDataSize = 0;
	if (input.m_vertexStreamDeviceAddresses != 0 && input.m_vertexStreamAddressCount != 0)
	{
		uint32_t patched = 0;
		const bool pdsStaged = sgxl::stageVertexPdsForDraw(m_bundle,
			out->m_vertexPdsStagedWords, 32u, input.m_vertexStreamDeviceAddresses,
			input.m_vertexStreamAddressCount, &out->m_vertexPdsStagedWordCount, &patched);
		if (pdsStaged)
		{
			out->m_vertexPdsStagedDataSize = m_bundle.m_vertexPdsDataSizeBytes;
		}
		SGXL_LOG_DEBUG("sgxl: bundle vertexPDS staged=%u words=%u patches=%u/%u data=0x%X "
			"streamCount=%u attrCount=%u", pdsStaged ? 1u : 0u,
			out->m_vertexPdsStagedWordCount, patched, m_bundle.m_vertexStreamPatchCount,
			m_bundle.m_vertexPdsDataSizeBytes, input.m_vertexStreamAddressCount,
			m_bundle.m_vertexVariant.m_attributeCount);
	}

	// Fragment-side PDS_STATE support: stage the fragment uniform DMA block; the backend
	// patches PDS_STATE word 0 with its device address (gxm gxmPdsWriteStateWords).
	out->m_fragmentUniformDmaStagedWordCount = 0;
	out->m_fragmentUniformDmaDefaultUbWordCount =
		m_bundle.m_fragmentUniformDmaDefaultUbWordCount;
	for (uint32_t i = 0;
		i < m_bundle.m_fragmentUniformDmaDefaultUbWordCount && i < 8u; i++)
	{
		out->m_fragmentUniformDmaDefaultUbWords[i] =
			m_bundle.m_fragmentUniformDmaDefaultUbWords[i];
	}
	{
		static uint32_t s_fragDmaLogs = 0u;
		if (s_fragDmaLogs < 4u)
		{
			SGXL_LOG_INFO("sgxl: provider fragment dma: bundleWords=%u entryCount=%u",
				m_bundle.m_fragmentUniformDmaWordCount,
				m_bundle.m_fragmentUniformDmaEntryCount);
			s_fragDmaLogs++;
		}
	}
	out->m_fragmentUniformDmaDataSizeBytes = m_bundle.m_fragmentUniformDmaDataSizeBytes;
	out->m_fragmentPdsStateWord = m_bundle.m_fragmentPdsStateGroupWord;
	out->m_fragmentUniformOffsetBytes = input.m_uniformFragmentOffsetBytes;
	out->m_fragmentDmsWord = m_bundle.m_fragmentDmsWord;
	out->m_pdsStateBaseWordIndex = m_bundle.m_pdsStateBaseWordIndex;
	if (m_bundle.m_fragmentUniformDmaWordCount != 0u &&
		m_bundle.m_fragmentUniformDmaWordCount <= 16u)
	{
		for (uint32_t i = 0; i < m_bundle.m_fragmentUniformDmaWordCount; i++)
		{
			out->m_fragmentUniformDmaStagedWords[i] =
				m_bundle.m_fragmentUniformDmaBlock[i];
		}
		if (input.m_uniformDataDeviceAddress != 0u &&
			m_bundle.m_fragmentUniformDmaEntryCount != 0u)
		{
			// The default-UB rebind below is bounded by the staged word count; set it BEFORE
			// patching (otherwise every data[0] rebind is skipped and >512 B live-UB groups
			// leave the DMA source address at 0).
			out->m_fragmentUniformDmaStagedWordCount =
				m_bundle.m_fragmentUniformDmaWordCount;
			const sgxl::GpuAddress fragmentUb = input.m_uniformDataDeviceAddress +
				input.m_uniformFragmentOffsetBytes;
			// One or more default-UB DMA entries (a large default UB is split at the
			// hardware 256-word entry limit). Rebind every recorded data[0] word; fall back
			// to word 0 when the program has no explicit list (legacy single-entry path).
			if (out->m_fragmentUniformDmaDefaultUbWordCount != 0u)
			{
				for (uint32_t i = 0; i < out->m_fragmentUniformDmaDefaultUbWordCount && i < 8u; i++)
				{
					const uint32_t word = out->m_fragmentUniformDmaDefaultUbWords[i];
					if (word < out->m_fragmentUniformDmaStagedWordCount)
					{
						out->m_fragmentUniformDmaStagedWords[word] = fragmentUb;
					}
				}
			}
			else
			{
				out->m_fragmentUniformDmaStagedWords[0] = fragmentUb;
			}
		}
		out->m_fragmentUniformDmaStagedWordCount =
			m_bundle.m_fragmentUniformDmaWordCount;
	}

	// Fragment-stage GXP literal/constant block: stage the words and (like the vertex
	// path) patch default-uniform-buffer refs with this draw's fragment uniform address.
	out->m_fragmentConstantBlockStagedWordCount = 0;
	out->m_fragmentConstantBlockDmaWordIndex = m_bundle.m_fragmentConstantBlockDmaWordIndex;
	out->m_fragmentConstantTextureCount = m_bundle.m_fragmentConstantTextureCount;
	for (uint32_t i = 0; i < m_bundle.m_fragmentConstantTextureCount &&
		i < FrameKickBundle::kg_maxConstantTextureRefs; i++)
	{
		out->m_fragmentConstantTextureDataWord[i] = m_bundle.m_fragmentConstantTextureDataWord[i];
		out->m_fragmentConstantTextureWord[i] = m_bundle.m_fragmentConstantTextureWord[i];
	}
	out->m_fragmentConstantUboRefCount = m_bundle.m_fragmentConstantUboRefCount;
	for (uint32_t i = 0; i < m_bundle.m_fragmentConstantUboRefCount && i < 8u; i++)
	{
		out->m_fragmentConstantUboRefDataWord[i] = m_bundle.m_fragmentConstantUboRefDataWord[i];
		out->m_fragmentConstantUboRefBufferIndex[i] = m_bundle.m_fragmentConstantUboRefBufferIndex[i];
		out->m_fragmentConstantUboRefOffset[i] = m_bundle.m_fragmentConstantUboRefOffset[i];
	}
	if (m_bundle.m_fragmentConstantBlockWordCount != 0u &&
		m_bundle.m_fragmentConstantBlockWordCount <= FrameKickBundle::kg_maxConstantBlockWords)
	{
		const uint32_t blockWords = m_bundle.m_fragmentConstantBlockWordCount;
		for (uint32_t i = 0; i < blockWords; i++)
		{
			out->m_fragmentConstantBlockStagedWords[i] =
				m_bundle.m_fragmentConstantBlockWords[i];
		}
		if (input.m_uniformDataDeviceAddress != 0u)
		{
			const sgxl::GpuAddress fragmentUb =
				input.m_uniformDataDeviceAddress + input.m_uniformFragmentOffsetBytes;
			for (uint32_t i = 0; i < m_bundle.m_fragmentConstantBlockDefaultUbPatchCount &&
				i < 8u; i++)
			{
				const uint32_t word = m_bundle.m_fragmentConstantBlockDefaultUbPatchWord[i];
				if (word < blockWords)
				{
					out->m_fragmentConstantBlockStagedWords[word] = fragmentUb +
						m_bundle.m_fragmentConstantBlockDefaultUbPatchByteOffset[i];
				}
			}
		}
		out->m_fragmentConstantBlockStagedWordCount = blockWords;
		out->m_fragmentConstantBlockDefaultUbPatchCount =
			m_bundle.m_fragmentConstantBlockDefaultUbPatchCount;
		for (uint32_t i = 0;
			i < m_bundle.m_fragmentConstantBlockDefaultUbPatchCount && i < 8u; i++)
		{
			out->m_fragmentConstantBlockDefaultUbPatchWord[i] =
				m_bundle.m_fragmentConstantBlockDefaultUbPatchWord[i];
			out->m_fragmentConstantBlockDefaultUbPatchByteOffset[i] =
				m_bundle.m_fragmentConstantBlockDefaultUbPatchByteOffset[i];
		}
		if (m_bundle.m_fragmentConstantBlockDefaultUbPatchCount != 0u)
		{
			static uint32_t s_fragUbLogs = 0u;
			if (s_fragUbLogs < 8u)
			{
				s_fragUbLogs++;
				SGXL_LOG_INFO("sgxl: fragment constant block ubPatches=%u words=%u dmaWord=%u",
					m_bundle.m_fragmentConstantBlockDefaultUbPatchCount, blockWords,
					out->m_fragmentConstantBlockDmaWordIndex);
			}
		}
	}

	// Sampler plumbing: pack bound samplers and expose the fragment sampler mapping
	// (texture unit per sampled fragment input, GXP order) for the backend texture-state
	// block builder.
	out->m_samplerCount = input.m_samplerCount;
	out->m_samplerBindingWordCount = 0;
	if (input.m_samplers != 0 && input.m_samplerCount != 0)
	{
		out->m_samplerBindingWordCount = buildSamplerBindingWords(input.m_samplers,
			input.m_samplerCount, out->m_samplerBindingWords,
			kg_maxBundleSamplers * kg_samplerBindingWordsPerSampler);
	}
	const ProgramVariantInfo &fragmentProgramInfo = m_bundle.m_fragmentVariant;
	out->m_fragmentSamplerCount = fragmentProgramInfo.m_textureIndexCount;
	for (uint32_t i = 0; i < 16u && i < fragmentProgramInfo.m_textureIndexCount; i++)
	{
		out->m_fragmentTextureIndices[i] = fragmentProgramInfo.m_textureIndices[i];
		out->m_fragmentSamplerBits[i] = fragmentProgramInfo.m_samplerBits[i];
		out->m_fragmentIteratorBits[i] = fragmentProgramInfo.m_iteratorBits[i];
		out->m_fragmentInputWords[i] = fragmentProgramInfo.m_inputWords[i];
	}
	out->m_fragmentInputCount = fragmentProgramInfo.m_fragmentInputCount;

	for (uint32_t i = 0; i < 32u; i++)
	{
		out->m_fragmentInputSampled[i] = fragmentProgramInfo.m_fragmentInputSampled[i];
		out->m_fragmentInputTextureIndices[i] =
			fragmentProgramInfo.m_fragmentInputTextureIndices[i];
		out->m_fragmentInputSamplerBits[i] =
			fragmentProgramInfo.m_fragmentInputSamplerBits[i];
		out->m_fragmentInputIteratorBits[i] =
			fragmentProgramInfo.m_fragmentInputIteratorBits[i];
		out->m_fragmentInputWordsAll[i] = fragmentProgramInfo.m_fragmentInputWords[i];
	}
	out->m_fragmentCodeAddress = fragmentProgramInfo.m_primaryCodeAddress;
	out->m_fragmentTaskControl = fragmentProgramInfo.m_taskControl[1];
	for (uint32_t i = 0; i < 10u; i++)
	{
		out->m_fragmentTexCoordRemap[i] = fragmentProgramInfo.m_texCoordRemap[i];
	}

	m_backgroundView = streams::BackgroundObjectBundle();
	if (adapter::fillBackgroundObjectBundle(m_bundle, &m_backgroundView))
	{
		out->m_backgroundBundle = &m_backgroundView;
	}
	// Cache the finished bundle for repeated inputs. The watermark raise happens only when
	// the entry is actually stored, so uncached inputs keep the per-frame reclaim.
	storeFrameBundleCache(input, *out);
	return true;
}

// ---------------------------------------------------------------------------
// Default provider bridge (see program_bundle_provider_api.h)
// ---------------------------------------------------------------------------

namespace {
ProgramLayerBundleProvider s_defaultProvider;
}

void *createDefaultProgramBundleProvider()
{
	return &s_defaultProvider;
}

void setDefaultProgramBundleProviderUsseRegisterCount(void *provider, uint32_t count)
{
	if (provider != 0)
	{
		((ProgramLayerBundleProvider *)provider)->setUsseRegisterCount(count);
	}
}

bool initializeDefaultProgramBundleProvider(void *provider, const BundleHeapConfigPOD &heaps)
{
	return ((ProgramLayerBundleProvider *)provider)->initialize(heaps);
}

void shutdownDefaultProgramBundleProvider(void *provider)
{
	((ProgramLayerBundleProvider *)provider)->shutdown();
}

bool registerProgramPairWithProvider(void *provider, const void *vertexBinary,
	uint32_t vertexBinarySize, const void *fragmentBinary, uint32_t fragmentBinarySize,
	uint32_t *outVertexProgram, uint32_t *outFragmentProgram)
{
	return ((ProgramLayerBundleProvider *)provider)->registerProgramPair(vertexBinary,
		vertexBinarySize, fragmentBinary, fragmentBinarySize, outVertexProgram,
		outFragmentProgram);
}

void beginFrameDefaultProgramBundleProvider(void *provider)
{
	if (provider != 0)
	{
		static_cast<ProgramLayerBundleProvider *>(provider)->beginFrame();
	}
}

void endFrameDefaultProgramBundleProvider(void *provider)
{
	if (provider != 0)
	{
		static_cast<ProgramLayerBundleProvider *>(provider)->endFrame();
	}
}

bool buildFrameBundleWithProvider(void *provider, const BundleFrameInputPOD &input,
	BundleFrameOutputPOD *outBundle)
{
	return ((ProgramLayerBundleProvider *)provider)->buildFrameBundle(input, outBundle);
}

bool frameBundleCacheHitWithProvider(void *provider, const BundleFrameInputPOD &input)
{
	if (provider == 0)
	{
		return false;
	}
	return ((ProgramLayerBundleProvider *)provider)->peekFrameBundleCache(input);
}

uint32_t frameBundleCacheProbeWithProvider(void *provider, const BundleFrameInputPOD &input)
{
	if (provider == 0)
	{
		return 2u;
	}
	return ((ProgramLayerBundleProvider *)provider)->probeFrameBundleCache(input);
}

} // namespace sgxl
