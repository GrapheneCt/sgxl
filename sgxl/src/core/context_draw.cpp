#include <stdio.h>
#include "core/context.h"
#include "shaders/shaccg_compiler.h"

#include <stdlib.h>
#include <string.h>

#include "sgxl/enums.h"
#include "utils/dbg.h"
#include "utils/mem.h"
#include "utils/runtime_options.h"

// Draw submission: GL2 (program) and GL1 (fixed-function) paths.
//
// Both paths end in the IBackend interface. The GL2 path resolves the current vertex
// array state into backend vertex attribute descriptors and issues one draw. The GL1
// path builds an FfpDrawDesc (client arrays or the glBegin/glEnd immediate buffer) and
// leaves program selection to the FFP layer behind IBackend::drawFfp().
//
// Reference for the fixed-function descriptor' colour/attribute conventions:
// libgxm-Overview (SGX vertex processing) and the GL 1.1/ES2 attribute rules. The
// backend (not the front end) owns the hardware mapping.

namespace sgxl {

namespace {
void logImmediateTrace(const char *what, uint32_t a, uint32_t b, uint32_t c)
{
	static uint32_t s_traceLogs = 0u;
	if (s_traceLogs < 30u)
	{
		SGXL_LOG_INFO("sgxl: immediate trace %s %u/%u/%u", what, a, b, c);
		s_traceLogs++;
	}
}
} // namespace

namespace {

bool isPrimitiveMode(uint32_t mode)
{
	switch (mode)
	{
	case GL_POINTS:
	case GL_LINES:
	case GL_LINE_STRIP:
	case GL_LINE_LOOP:
	case GL_TRIANGLES:
	case GL_TRIANGLE_STRIP:
	case GL_TRIANGLE_FAN:
	case GL_QUADS:
	case GL_QUAD_STRIP:
	case GL_POLYGON:
		return true;
	default:
		return false;
	}
}

bool isIndexType(uint32_t type)
{
	return type == GL_UNSIGNED_BYTE || type == GL_UNSIGNED_SHORT
		|| type == GL_UNSIGNED_INT;
}

} // namespace

// ---------------------------------------------------------------------------
// Draw-time state submission helpers
// ---------------------------------------------------------------------------

void Context::applyStateForDraw()
{
	if (m_backend == 0)
	{
		return;
	}
	if (m_state.getDirtyBlocks() != 0)
	{
		m_backend->applyState(m_state);
		m_state.clearDirtyBlocks();
	}
}

void Context::flushUniformData()
{
	if (m_backend == 0)
	{
		return;
	}
	ProgramObject *program = getCurrentProgramObject();
	if (program == 0 || program->m_backendHandle == 0 || program->m_uniformData == 0
		|| program->m_uniformsDirty == 0 || program->m_uniformDataSize == 0)
	{
		return;
	}
	m_backend->setUniformData(program->m_backendHandle, program->m_uniformData,
		program->m_uniformDataSize);
	program->m_uniformsDirty = 0;
}

void Context::flushTextureBindings()
{
	if (m_backend == 0)
	{
		return;
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	// Live GXM texture views: an app may mutate the SceGxmTexture returned by
	// vglGetGxmTexture (e.g. sceGxmTextureInitLinear to an external YUV frame) without any
	// GL texture call, so detect word changes on the currently bound textures as well.
	// Skip the whole bound-view scan while no live GXM view has ever been created, so normal
	// sgxl rendering pays nothing for vglGetGxmTexture/vglSetupTexture.
	uint32_t viewDirtyMask = 0u;
	if (m_gxmViewAnyActive != 0u)
	for (uint32_t unit = 0; unit < kMaxTextureUnits; unit++)
	{
		TextureObject *viewTexture = 0;
		if ((m_cubeSamplerUnitMask & (1u << unit)) != 0u &&
			getBoundTextureName(unit, GL_TEXTURE_CUBE_MAP) != 0u)
		{
			viewTexture = getBoundTexture(unit, GL_TEXTURE_CUBE_MAP);
		}
		else if (getBoundTextureName(unit, GL_TEXTURE_2D) != 0u)
		{
			viewTexture = getBoundTexture(unit, GL_TEXTURE_2D);
		}
		else if (getBoundTextureName(unit, GL_TEXTURE_CUBE_MAP) != 0u)
		{
			viewTexture = getBoundTexture(unit, GL_TEXTURE_CUBE_MAP);
		}
		if (viewTexture != 0 && viewTexture->m_gxmViewActive != 0 &&
			(viewTexture->m_gxmViewExternal == 2u || viewTexture->m_gxmViewExternal == 3u ||
			 memcmp(viewTexture->m_gxmViewWords, viewTexture->m_gxmViewSyncedWords,
				sizeof(viewTexture->m_gxmViewWords)) != 0))
		{
			viewDirtyMask |= (1u << unit);
		}
	}
#else
	const uint32_t viewDirtyMask = 0u;
#endif
	if (m_textureBindingDirtyMask == 0 && m_textureParamDirtyMask == 0 &&
		viewDirtyMask == 0)
	{
		return;
	}

	for (uint32_t unit = 0; unit < kMaxTextureUnits; unit++)
	{
		const uint32_t dirty = (1u << unit);
		if ((m_textureBindingDirtyMask & dirty) == 0
			&& (m_textureParamDirtyMask & dirty) == 0
			&& (viewDirtyMask & dirty) == 0)
		{
			continue;
		}

		// NOTE: getTextureObject(0) returns the default texture object (not null), so decide
		// by the bound NAME which target is active: prefer a 2D binding, fall back to cube.
		TextureObject *texture = 0;
		const bool preferCube = (m_cubeSamplerUnitMask & dirty) != 0u;
		if (preferCube && getBoundTextureName(unit, GL_TEXTURE_CUBE_MAP) != 0u)
		{
			texture = getBoundTexture(unit, GL_TEXTURE_CUBE_MAP);
		}
		else if (getBoundTextureName(unit, GL_TEXTURE_2D) != 0u)
		{
			texture = getBoundTexture(unit, GL_TEXTURE_2D);
		}
		else if (getBoundTextureName(unit, GL_TEXTURE_CUBE_MAP) != 0u)
		{
			texture = getBoundTexture(unit, GL_TEXTURE_CUBE_MAP);
		}

		TextureParameters params;
		memset(&params, 0, sizeof(params));
		SamplerObject *sampler = m_samplers.get(m_boundSamplers[unit]);
		if (sampler != 0)
		{
			params.m_minFilter = sampler->m_minFilter;
			params.m_magFilter = sampler->m_magFilter;
			params.m_wrapS = sampler->m_wrapS;
			params.m_wrapT = sampler->m_wrapT;
			params.m_lodBias = sampler->m_lodBias;
		}
		else if (texture != 0)
		{
			params.m_minFilter = texture->m_minFilter;
			params.m_magFilter = texture->m_magFilter;
			params.m_wrapS = texture->m_wrapS;
			params.m_wrapT = texture->m_wrapT;
			params.m_useMips = texture->m_useMips;
			params.m_lodBias = texture->m_lodBias;
		}
		// Mip filtering is derived from the GL min filter by the backend sampler encoder, but
		// only when the texture actually has mip data (glGenerateMipmap or explicit level
		// uploads). Textures without mips downgrade a mip min filter to its base filter so the
		// hardware never samples uninitialised levels (GL default min filter is a mip variant).
		if (texture == 0 || texture->m_useMips == 0u)
		{
			switch (params.m_minFilter)
			{
			case GL_NEAREST_MIPMAP_NEAREST: params.m_minFilter = GL_NEAREST; break; // NEAREST_MIPMAP_NEAREST
			case GL_LINEAR_MIPMAP_NEAREST: params.m_minFilter = GL_LINEAR; break; // LINEAR_MIPMAP_NEAREST
			case GL_NEAREST_MIPMAP_LINEAR: params.m_minFilter = GL_NEAREST; break; // NEAREST_MIPMAP_LINEAR
			case GL_LINEAR_MIPMAP_LINEAR: params.m_minFilter = GL_LINEAR; break; // LINEAR_MIPMAP_LINEAR
			default: break;
			}
		}
		params.m_mipFilter = 0u;

		const uint32_t handle = (texture != 0) ? texture->m_backendHandle : 0;
#ifdef SGXL_OPTION_VGL_COMPAT
		// External GXM YUV frames are copied into the planar arena before the bind encodes
		// the sampler descriptor; other app-mutated GXM descriptors are forwarded raw.
		bool gxmConverted = false;
		if (texture != 0 && texture->m_gxmViewActive != 0 &&
			((viewDirtyMask & dirty) != 0u || texture->m_gxmViewExternal == 2u))
		{
			gxmConverted = syncGxmTextureView(texture, unit);
		}
#endif
		m_backend->bindTexture(unit, handle, params);
#ifdef SGXL_OPTION_VGL_COMPAT
		if (texture != 0 && handle != 0u && texture->m_gxmViewActive != 0 &&
			!gxmConverted)
		{
			const bool appChanged = memcmp(texture->m_gxmViewWords,
				texture->m_gxmViewSyncedWords, sizeof(texture->m_gxmViewWords)) != 0;
			const uint32_t externalMode = texture->m_gxmViewExternal;
			if (appChanged || externalMode == 1u || externalMode == 3u)
			{
				if (appChanged)
				{
					memcpy(texture->m_gxmViewSyncedWords, texture->m_gxmViewWords,
						sizeof(texture->m_gxmViewSyncedWords));
					texture->m_gxmViewExternal = 1u;
				}
				// Re-apply after bindTexture: bindTexture re-encodes word0 from GL sampler
				// state, while an app-owned GXM descriptor carries its own filters/address.
				// Mode 3 uses the mapped GPU address in word2 (zero-copy external memory).
				const uint32_t *applyWords = externalMode == 3u
					? texture->m_gxmViewMappedWords : texture->m_gxmViewWords;
				m_backend->setTextureControlWords(handle, applyWords);
			}
		}
#endif
	}

	m_textureBindingDirtyMask = 0;
	m_textureParamDirtyMask = 0;
}

// ---------------------------------------------------------------------------
// GL2 vertex attribute resolution
// ---------------------------------------------------------------------------

bool Context::buildVertexAttributes(VertexAttributeDesc *attributes, uint32_t *count)
{
	VertexArrayObject *array = currentVertexArrayObject();
	uint32_t attributeCount = 0;
	ProgramObject *program = getCurrentProgramObject();
	const bool haveReflection = program != 0 && program->m_reflection != 0;
	uint32_t fixedCount = 0u;
	if (haveReflection)
	{
		// Walk the program's REFLECTED attributes in compiler order. That order drives the
		// hardware input-register layout (the bundle provider maps attribute i to register
		// block i*4), so a disabled leading attribute must still occupy its slot with the
		// GL generic-attribute constant value instead of being dropped.
		const ProgramReflection &reflection = *program->m_reflection;
		for (uint32_t a = 0; a < reflection.m_attributeCount && attributeCount < kMaxVertexAttributes;
			a++)
		{
			const ReflectedAttribute &reflected = reflection.m_attributes[a];
			const uint32_t location = reflected.m_location < kMaxVertexAttributes
				? reflected.m_location : 0u;
			const VertexAttributeState &state = array->m_attributes[location];
			VertexAttributeDesc &desc = attributes[attributeCount];
			memset(&desc, 0, sizeof(desc));
			desc.m_registerIndex = location;
			bool emitRuntime = false;
			uint32_t sourceHandle = 0u;
			const void *clientPointer = 0;
			if (state.m_enabled)
			{
				if (state.m_buffer != 0)
				{
					BufferObject *buffer = m_buffers.get(state.m_buffer);
					if (buffer != 0)
					{
						sourceHandle = buffer->m_backendHandle;
						if (sourceHandle == 0)
						{
							clientPointer = buffer->m_shadow != 0
								? buffer->m_shadow + state.m_offset : 0;
						}
						emitRuntime = sourceHandle != 0 || clientPointer != 0;
					}
				}
				else if (state.m_clientPointer != 0)
				{
					clientPointer = state.m_clientPointer;
					emitRuntime = true;
				}
			}
			if (emitRuntime)
			{
				desc.m_buffer = sourceHandle;
				desc.m_size = state.m_size;
				desc.m_type = state.m_type;
				desc.m_normalized = state.m_normalized;
				desc.m_stride = state.m_stride;
				desc.m_offset = state.m_offset;
				desc.m_divisor = state.m_divisor;
				desc.m_clientPointer = clientPointer;
				desc.m_fixedPvr = state.m_type == GL_FIXED ? 1u : 0u;
			}
			else
			{
				// Disabled array (or no usable source): GL generic vertex attribute constant.
				// glVertexAttrib4f stores the value; the GL default is (0, 0, 0, 1).
				desc.m_size = 4u;
				desc.m_type = GL_FLOAT;
				desc.m_normalized = 0u;
				desc.m_stride = 0u;
				desc.m_offset = 0u;
				desc.m_divisor = 0u;
				desc.m_hasFixedValue = 1u;
				if (state.m_usesFixedValue != 0u)
				{
					desc.m_fixedValue[0] = state.m_fixedValue[0];
					desc.m_fixedValue[1] = state.m_fixedValue[1];
					desc.m_fixedValue[2] = state.m_fixedValue[2];
					desc.m_fixedValue[3] = state.m_fixedValue[3];
				}
				else
				{
					desc.m_fixedValue[0] = 0.0f;
					desc.m_fixedValue[1] = 0.0f;
					desc.m_fixedValue[2] = 0.0f;
					desc.m_fixedValue[3] = 1.0f;
				}
				fixedCount++;
			}
			attributeCount++;
		}
	}
	else
	{
		// No linked reflection (placeholder/stub pipeline): fall back to the enabled-array path.
		for (uint32_t index = 0; index < kMaxVertexAttributes; index++)
		{
			const VertexAttributeState &state = array->m_attributes[index];
			if (!state.m_enabled)
			{
				continue;
			}
			VertexAttributeDesc &desc = attributes[attributeCount];
			memset(&desc, 0, sizeof(desc));
			desc.m_registerIndex = index;
			desc.m_size = state.m_size;
			desc.m_type = state.m_type;
			desc.m_normalized = state.m_normalized;
			desc.m_stride = state.m_stride;
			desc.m_offset = state.m_offset;
			desc.m_divisor = state.m_divisor;
			desc.m_fixedPvr = state.m_type == GL_FIXED ? 1u : 0u;

			if (state.m_buffer != 0)
			{
				BufferObject *buffer = m_buffers.get(state.m_buffer);
				if (buffer == 0)
				{
					continue;
				}
				desc.m_buffer = buffer->m_backendHandle;
				if (desc.m_buffer == 0)
				{
					desc.m_clientPointer = buffer->m_shadow != 0
						? buffer->m_shadow + state.m_offset : 0;
				}
			}
			else
			{
				desc.m_clientPointer = state.m_clientPointer;
			}

			if (desc.m_buffer == 0 && desc.m_clientPointer == 0)
			{
				continue;
			}

			attributeCount++;
		}
	}

	*count = attributeCount;
	{
		// Diagnostic (SgxlOptionsExt::kick_debug): which attributes were included.
		static uint32_t s_attrLogs = 0u;
		if (runtime::ext().kick_debug != 0 && s_attrLogs < 32u)
		{
			s_attrLogs++;
			uint32_t enabledMask = 0u;
			uint32_t includedMask = 0u;
			for (uint32_t i = 0; i < kMaxVertexAttributes; i++)
			{
				if (array->m_attributes[i].m_enabled)
				{
					enabledMask |= 1u << i;
				}
			}
			for (uint32_t i = 0; i < attributeCount; i++)
			{
				if (attributes[i].m_registerIndex < 32u)
				{
					includedMask |= 1u << attributes[i].m_registerIndex;
				}
			}
			SGXL_LOG_WARN("sgxl: ATTRS refl=%u enabled=0x%04X included=0x%04X fixed=%u count=%u",
				(unsigned)(haveReflection ? program->m_reflection->m_attributeCount : 0u),
				(unsigned)enabledMask, (unsigned)includedMask, (unsigned)fixedCount,
				(unsigned)attributeCount);
			for (uint32_t i = 0; i < attributeCount; i++)
			{
				SGXL_LOG_WARN("sgxl: ATTR[%u] reg=%u fixed=%u size=%u type=0x%X stride=%u "
					"offset=%u buf=%u ptr=%p", (unsigned)i,
					(unsigned)attributes[i].m_registerIndex,
					(unsigned)attributes[i].m_hasFixedValue,
					(unsigned)attributes[i].m_size, (unsigned)attributes[i].m_type,
					(unsigned)attributes[i].m_stride, (unsigned)attributes[i].m_offset,
					(unsigned)attributes[i].m_buffer, attributes[i].m_clientPointer);
			}
		}
	}
	return true;
}

// Fills the backend DrawDesc blend snapshot from the current GL blend state. The
// backend turns it into the fragment variant's BlendState (gxm constants) and flushes
// the pending group when it changes, so each generated fragment program has the right
// blend code baked in.
static void fillDrawScissorState(const ScissorState &scissor, uint32_t out[5])
{
	out[0] = scissor.m_enabled;
	out[1] = (uint32_t)scissor.m_x;
	out[2] = (uint32_t)scissor.m_y;
	out[3] = (uint32_t)scissor.m_width;
	out[4] = (uint32_t)scissor.m_height;
}

static void fillDrawViewportState(const ViewportState &viewport, uint32_t out[5])
{
	out[0] = 1u;
	out[1] = (uint32_t)viewport.m_x;
	out[2] = (uint32_t)viewport.m_y;
	out[3] = (uint32_t)viewport.m_width;
	out[4] = (uint32_t)viewport.m_height;
}

static void fillDrawDepthState(const DepthState &depth, uint32_t out[5])
{
	union FloatBits { float m_float; uint32_t m_bits; };
	FloatBits nearBits;
	FloatBits farBits;
	nearBits.m_float = depth.m_rangeNear;
	farBits.m_float = depth.m_rangeFar;
	out[0] = depth.m_testEnabled;
	out[1] = depth.m_writeEnabled;
	out[2] = depth.m_func;
	out[3] = nearBits.m_bits;
	out[4] = farBits.m_bits;
}

static void fillDrawPolygonOffsetState(const RasterizerState &rasterizer, uint32_t out[3])
{
	union FloatBits { float m_float; uint32_t m_bits; };
	FloatBits factor;
	FloatBits units;
	factor.m_float = rasterizer.m_polygonOffsetFactor;
	units.m_float = rasterizer.m_polygonOffsetUnits;
	out[0] = rasterizer.m_polygonOffsetFill;
	out[1] = factor.m_bits;
	out[2] = units.m_bits;
}

static void fillDrawStencilState(const StencilState &stencil, uint32_t out[16])
{
	out[0] = stencil.m_enabled;
	out[1] = stencil.m_front.m_func;
	out[2] = (uint32_t)stencil.m_front.m_ref;
	out[3] = stencil.m_front.m_mask;
	out[4] = stencil.m_front.m_writeMask;
	out[5] = stencil.m_front.m_opFail;
	out[6] = stencil.m_front.m_opDepthFail;
	out[7] = stencil.m_front.m_opPass;
	out[8] = stencil.m_back.m_func;
	out[9] = (uint32_t)stencil.m_back.m_ref;
	out[10] = stencil.m_back.m_mask;
	out[11] = stencil.m_back.m_writeMask;
	out[12] = stencil.m_back.m_opFail;
	out[13] = stencil.m_back.m_opDepthFail;
	out[14] = stencil.m_back.m_opPass;
	out[15] = (stencil.m_front.m_func != stencil.m_back.m_func ||
		stencil.m_front.m_ref != stencil.m_back.m_ref ||
		stencil.m_front.m_mask != stencil.m_back.m_mask ||
		stencil.m_front.m_writeMask != stencil.m_back.m_writeMask ||
		stencil.m_front.m_opFail != stencil.m_back.m_opFail ||
		stencil.m_front.m_opDepthFail != stencil.m_back.m_opDepthFail ||
		stencil.m_front.m_opPass != stencil.m_back.m_opPass) ? 1u : 0u;
}

static void fillDrawBlendState(const BlendState &blend, uint32_t out[8])
{
	out[0] = blend.m_enabled;
	out[1] = blend.m_equationRgb;
	out[2] = blend.m_equationAlpha;
	out[3] = blend.m_srcFactorRgb;
	out[4] = blend.m_dstFactorRgb;
	out[5] = blend.m_srcFactorAlpha;
	out[6] = blend.m_dstFactorAlpha;
	out[7] = blend.m_colorMask;
}

// ---------------------------------------------------------------------------
// GL2 draw path
// ---------------------------------------------------------------------------

void Context::drawShader(DrawDesc &desc, uint32_t instanceCount, bool indexed,
	int32_t baseVertex)
{
	// `desc` is passed by reference so the draw-time fields are filled in place, avoiding the
	// 424-byte by-value parameter copy and a local `DrawDesc` copy; callers build a fresh
	// stack DrawDesc and do not reuse it after the call.
	DrawDesc &drawDesc = desc;
	if (m_backend == 0)
	{
		return;
	}
	// A pending immediate-mode batch must be recorded before this draw so primitive order is
	// preserved when both GL1 and GL2/array draws appear in one frame.
	flushPendingImmediate();

	ProgramObject *program = getCurrentProgramObject();
	if (program == 0 || program->m_status != kProgramStatusLinked)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (program->m_backendHandle == 0)
	{
		return;
	}

	// Primitive conversion for the GL2 shader path. The backend consumes native
	// triangle/line/point primitive types only, so quads, quad strips, polygons and line
	// loops/strips are expanded into triangle/line index lists here (the same CPU-side index
	// expansion the GL1 FFP paths use; no vertex transforms happen on the CPU).
	if (desc.m_mode == GL_QUADS || desc.m_mode == GL_QUAD_STRIP ||
		desc.m_mode == GL_POLYGON || desc.m_mode == GL_LINE_LOOP ||
		desc.m_mode == GL_LINE_STRIP)
	{
		const bool indexedDraw = desc.m_indexType != 0u;
		const void *sourceIndices = indexedDraw ? desc.m_indices : 0;
		if (indexedDraw && sourceIndices == 0)
		{
			SGXL_LOG_ERROR("sgxl: GL2 primitive expansion needs the element-buffer CPU shadow "
				"(mode=0x%X count=%u)", desc.m_mode, desc.m_count);
			setError(GL_INVALID_OPERATION);
			return;
		}
		uint32_t expandedCount = desc.m_count;
		uint32_t expandedMode = desc.m_mode;
		const void *expandedIndices = 0;
		// Non-indexed arrays: fold first+baseVertex into the generated indices.
		// Indexed draws: baseVertex is added to each source index.
		const int32_t expansionFirst = indexedDraw ? desc.m_baseVertex
			: (desc.m_first + desc.m_baseVertex);
		if (!expandPrimitiveTriangles(desc.m_mode, desc.m_count, expansionFirst,
				desc.m_indexType, sourceIndices, &expandedCount, &expandedIndices,
				&expandedMode))
		{
			return;
		}
		if (expandedCount == 0u)
		{
			return;
		}
		desc.m_mode = expandedMode;
		desc.m_count = expandedCount;
		desc.m_first = 0;
		if (expandedIndices != 0)
		{
			desc.m_indices = expandedIndices;
			desc.m_indexType = GL_UNSIGNED_SHORT;
			desc.m_indexBuffer = 0;
			desc.m_indexOffset = 0;
		}
		desc.m_baseVertex = 0;
	}

	// Sampler-cube units: if a program samples a cube map on unit U while a 2D texture is
	// also bound there, bind/flush the cube descriptor for U. Computed from the program's
	// reflected sampler types and per-stage glUniform1i overrides.
	m_cubeSamplerUnitMask = 0u;
	if (program->m_reflection != 0)
	{
		for (uint32_t uniformIndex = 0;
			uniformIndex < program->m_reflection->m_uniformCount; uniformIndex++)
		{
			const ReflectedUniform &uniform = program->m_reflection->m_uniforms[uniformIndex];
			if (uniform.m_isSampler == 0u || uniform.m_samplerCube == 0u ||
				uniform.m_samplerTextureIndex >= kMaxTextureUnits)
			{
				continue;
			}
			const int32_t selected = uniform.m_stage == 0u
				? program->m_vertexSamplerUnitOverride[uniform.m_samplerTextureIndex]
				: program->m_samplerUnitOverride[uniform.m_samplerTextureIndex];
			const uint32_t unit = selected >= 0 && (uint32_t)selected < kMaxTextureUnits
				? (uint32_t)selected : uniform.m_samplerTextureIndex;
			m_cubeSamplerUnitMask |= (1u << unit);
		}
	}
	flushTextureBindings();

#ifdef SGXL_OPTION_GLSL_TEXTURE_SIZE
	// textureSize() support: the translator maps each call to a hidden float2 uniform;
	// feed it the current base-level dimensions of the texture bound to the sampler's
	// (possibly remapped) texture unit. Runs only for programs that actually used textureSize.
	for (uint32_t sizedIndex = 0; sizedIndex < program->m_sizedSamplerCount; sizedIndex++)
	{
		const ProgramSizedSamplerBinding &binding = program->m_sizedSamplers[sizedIndex];
		const int32_t samplerIndex = binding.m_samplerTextureIndex;
		if (samplerIndex < 0 || samplerIndex >= 16 ||
			program->m_uniformData == 0 ||
			binding.m_uniformOffset < 0 ||
			(uint32_t)binding.m_uniformOffset + 8u > program->m_uniformDataSize)
		{
			continue;
		}
		const int32_t selected = binding.m_stage == 0u
			? program->m_vertexSamplerUnitOverride[samplerIndex]
			: program->m_samplerUnitOverride[samplerIndex];
		const uint32_t unit = selected >= 0 && (uint32_t)selected < kMaxTextureUnits
			? (uint32_t)selected : (uint32_t)samplerIndex;
		TextureObject *texture = 0;
		if (getBoundTextureName(unit, GL_TEXTURE_2D) != 0u)
		{
			texture = getBoundTexture(unit, GL_TEXTURE_2D);
		}
		else if (getBoundTextureName(unit, GL_TEXTURE_CUBE_MAP) != 0u)
		{
			texture = getBoundTexture(unit, GL_TEXTURE_CUBE_MAP);
		}
		const float dimensions[2] =
		{
			texture != 0 ? (float)texture->m_width : 0.0f,
			texture != 0 ? (float)texture->m_height : 0.0f
		};
		uint8_t *destination = program->m_uniformData + binding.m_uniformOffset;
		if (memcmp(destination, dimensions, sizeof(dimensions)) != 0)
		{
			memcpy(destination, dimensions, sizeof(dimensions));
			program->m_uniformsDirty = 1;
		}
	}
#endif

	// gl_FragCoord support: the translator injects a float2 "vgl_FragCoordFlip" uniform and
	// defines gl_FragCoord.y = WPOS.y * flip.x + flip.y. The hardware WPOS origin is the
	// top-left of the render target, while GL window coordinates have their origin at the
	// bottom-left, so display/FBO targets use flip = (-1, targetHeight) (same convention as
	// the reference VitaGL implementation for display rendering).
	if (program->m_fragCoordFlipOffset >= 0 && program->m_uniformData != 0 &&
		(uint32_t)program->m_fragCoordFlipOffset + 8u <= program->m_uniformDataSize)
	{
		uint32_t targetHeight = m_displayHeight;
		FramebufferObject *drawFramebuffer = m_framebuffers.get(m_drawFramebuffer);
		if (drawFramebuffer != 0 && drawFramebuffer->m_height != 0u)
		{
			targetHeight = drawFramebuffer->m_height;
		}
		const float fragCoordFlip[2] = { -1.0f, (float)targetHeight };
		uint8_t *destination = program->m_uniformData + program->m_fragCoordFlipOffset;
		if (memcmp(destination, fragCoordFlip, sizeof(fragCoordFlip)) != 0)
		{
			memcpy(destination, fragCoordFlip, sizeof(fragCoordFlip));
			program->m_uniformsDirty = 1;
		}
	}

	if (m_boundProgramHandle != program->m_backendHandle)
	{
		m_backend->bindProgram(program->m_backendHandle);
		m_boundProgramHandle = program->m_backendHandle;
		m_vertexAttributesDirty = 1;
	}
	flushUniformData();
	applyStateForDraw();

	if (m_vertexAttributesDirty)
	{
		VertexAttributeDesc attributes[kMaxVertexAttributes];
		uint32_t attributeCount = 0;
		buildVertexAttributes(attributes, &attributeCount);
		m_backend->setVertexAttributes(attributes, attributeCount);
		m_vertexAttributesDirty = 0;
	}

	drawDesc.m_instanceCount = instanceCount;
	drawDesc.m_baseVertex = baseVertex;
	// Explicit uniform blocks (glBindBufferBase/Range + glUniformBlockBinding): resolve each
	// reflected block's GL binding point to the bound buffer's GPU device address (+ range
	// offset) and pass it at the block's GXP uniform-buffer index. Unbound blocks stay 0;
	// the backend substitutes a valid fallback address so the DMA never reads address 0.
	memset(drawDesc.m_uniformBufferAddresses, 0, sizeof(drawDesc.m_uniformBufferAddresses));
	if (program->m_reflection != 0 && m_backend != 0)
	{
		const ProgramReflection &reflection = *program->m_reflection;
		for (uint32_t blockIndex = 0; blockIndex < reflection.m_uniformBlockCount; blockIndex++)
		{
			const ReflectedUniformBlock &block = reflection.m_uniformBlocks[blockIndex];
			const uint32_t bindingIndex = program->m_uniformBlockBindings[blockIndex];
			if (bindingIndex >= 16u || block.m_bufferIndex >= 16u)
			{
				continue;
			}
			const UniformBufferBinding &binding = m_uniformBufferBindings[bindingIndex];
			if (binding.m_buffer == 0)
			{
				SGXL_LOG_DEBUG("sgxl: UBO block[%u] '%s' bufferIndex=%u binding=%u: no buffer",
					(unsigned)blockIndex, block.m_blockName, (unsigned)block.m_bufferIndex,
					(unsigned)bindingIndex);
				continue;
			}
			BufferObject *buffer = m_buffers.get(binding.m_buffer);
			if (buffer == 0 || buffer->m_backendHandle == 0)
			{
				SGXL_LOG_DEBUG("sgxl: UBO block[%u] '%s' bufferIndex=%u binding=%u: buffer %u "
					"not ready", (unsigned)blockIndex, block.m_blockName,
					(unsigned)block.m_bufferIndex, (unsigned)bindingIndex,
					(unsigned)binding.m_buffer);
				continue;
			}
			uint32_t address = 0;
			if (m_backend->getBufferDeviceAddress(buffer->m_backendHandle, &address))
			{
				drawDesc.m_uniformBufferAddresses[block.m_bufferIndex] =
					address + binding.m_offset;
				SGXL_LOG_DEBUG("sgxl: UBO block[%u] '%s' bufferIndex=%u binding=%u addr=0x%08X",
					(unsigned)blockIndex, block.m_blockName, (unsigned)block.m_bufferIndex,
					(unsigned)bindingIndex, (unsigned)address);
			}
			else
			{
				SGXL_LOG_DEBUG("sgxl: UBO block[%u] '%s': getBufferDeviceAddress failed "
					"(handle=0x%08X)", (unsigned)blockIndex, block.m_blockName,
					(unsigned)buffer->m_backendHandle);
			}
		}
	}
	// GL2 gl_PointCoord / GXM SPRITECOORD (ref/PVR_PSP2 validate.c:4342-4347): a GL_POINTS
	// draw whose fragment program uses the point-coord special is rasterised with the
	// sprite-UV ISP object type (OBJTYPE_SPRITE01UV). The sprite-coord marker (bit 30) is
	// already encoded by the SCE Cg compiler in the fragment input word; no PDS force bit
	// may be added (it corrupts the PDS instruction-group field and faults the GPU).
	if (desc.m_mode == GL_POINTS && program->m_usesPointCoord != 0)
	{
		drawDesc.m_pointSprite = 1;
	}
	// glUniform1i(sampler, unit) support: map the program's texture slots to the GL texture
	// units selected by the sampler uniforms (program texture index -> GL unit). Without
	// overrides the mapping stays identity (the mapping used by FFP programs).
	drawDesc.m_textureUnitRemapValid = 0u;
	drawDesc.m_vertexTextureUnitRemapValid = 0u;
	for (uint32_t remapIndex = 0; remapIndex < 16u; remapIndex++)
	{
		drawDesc.m_textureUnitRemap[remapIndex] = remapIndex;
		drawDesc.m_vertexTextureUnitRemap[remapIndex] = remapIndex;
	}
	if (program->m_reflection != 0)
	{
		for (uint32_t uniformIndex = 0;
			uniformIndex < program->m_reflection->m_uniformCount; uniformIndex++)
		{
			const ReflectedUniform &uniform = program->m_reflection->m_uniforms[uniformIndex];
			if (uniform.m_isSampler == 0u || uniform.m_samplerTextureIndex >= 16u)
			{
				continue;
			}
			const bool vertexStage = uniform.m_stage == 0u;
			const int32_t selectedUnit = vertexStage
				? program->m_vertexSamplerUnitOverride[uniform.m_samplerTextureIndex]
				: program->m_samplerUnitOverride[uniform.m_samplerTextureIndex];
			if (selectedUnit >= 0 && (uint32_t)selectedUnit < kMaxTextureUnits)
			{
				if (vertexStage)
				{
					drawDesc.m_vertexTextureUnitRemap[uniform.m_samplerTextureIndex] =
						(uint32_t)selectedUnit;
					drawDesc.m_vertexTextureUnitRemapValid = 1u;
				}
				else
				{
					drawDesc.m_textureUnitRemap[uniform.m_samplerTextureIndex] =
						(uint32_t)selectedUnit;
					drawDesc.m_textureUnitRemapValid = 1u;
				}
			}
		}
	}
	fillDrawBlendState(m_state.getBlend(), drawDesc.m_blendState);
	fillDrawScissorState(m_state.getScissor(), drawDesc.m_scissorState);
	fillDrawViewportState(m_state.getViewport(), drawDesc.m_viewportState);
	fillDrawDepthState(m_state.getDepth(), drawDesc.m_depthState);
	fillDrawStencilState(m_state.getStencil(), drawDesc.m_stencilState);
	fillDrawPolygonOffsetState(m_state.getRasterizer(), drawDesc.m_polygonOffsetState);
	drawDesc.m_polygonMode = m_state.getRasterizer().m_polygonMode;
	SGXL_UNUSED(indexed);
	// GL_PRIMITIVES_GENERATED is a CPU count of the draws a query spans (the GPU visibility
	// counters only cover occlusion queries). glClear does not go through this path.
	trackQueryPrimitives(drawDesc.m_mode, drawDesc.m_count, drawDesc.m_instanceCount);
	m_backend->draw(drawDesc);
	m_cubeSamplerUnitMask = 0u;
}

void Context::drawArrays(uint32_t mode, int32_t first, uint32_t count)
{
	if (!validateDrawMode(mode))
	{
		return;
	}
	if (first < 0 || count == 0)
	{
		if (first < 0)
		{
			setError(GL_INVALID_VALUE);
		}
		return;
	}
	if (m_immediate.isActive())
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	if (m_currentProgram != 0)
	{
		DrawDesc desc;
		memset(&desc, 0, sizeof(desc));
		desc.m_mode = mode;
		desc.m_first = first;
		desc.m_count = count;
		desc.m_instanceCount = 1;
		drawShader(desc, 1, false, 0);
		return;
	}
	drawFfpArrays(mode, first, count, 1);
}

void Context::drawElements(uint32_t mode, uint32_t count, uint32_t type,
	const void *indices)
{
	if (!validateDrawMode(mode))
	{
		return;
	}
	if (!isIndexType(type))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (count == 0)
	{
		return;
	}
	if (m_immediate.isActive())
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	if (m_currentProgram != 0)
	{
		DrawDesc desc;
		memset(&desc, 0, sizeof(desc));
		desc.m_mode = mode;
		desc.m_count = count;
		desc.m_indexType = type;
		desc.m_instanceCount = 1;

		const uint32_t elementBuffer = currentVertexArrayObject()->m_elementBuffer;
		BufferObject *buffer = m_buffers.get(elementBuffer);
		if (buffer != 0)
		{
			desc.m_indexBuffer = buffer->m_backendHandle;
			desc.m_indexOffset = (uint32_t)(uintptr_t)indices;
			if (buffer->m_shadow != 0)
			{
				desc.m_indices = buffer->m_shadow + desc.m_indexOffset;
			}
		}
		else
		{
			if (indices == 0)
			{
				setError(GL_INVALID_VALUE);
				return;
			}
			desc.m_indices = indices;
		}
		drawShader(desc, 1, true, 0);
		return;
	}
	drawFfpElements(mode, count, type, indices, 1);
}

void Context::drawArraysInstanced(uint32_t mode, int32_t first, uint32_t count,
	uint32_t instanceCount)
{
	if (!validateDrawMode(mode))
	{
		return;
	}
	if (first < 0 || count == 0)
	{
		if (first < 0)
		{
			setError(GL_INVALID_VALUE);
		}
		return;
	}
	if (instanceCount == 0)
	{
		return;
	}
	if (m_currentProgram == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	DrawDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_mode = mode;
	desc.m_first = first;
	desc.m_count = count;
	drawShader(desc, instanceCount, false, 0);
}

void Context::drawElementsInstanced(uint32_t mode, uint32_t count, uint32_t type,
	const void *indices, uint32_t instanceCount)
{
	if (!validateDrawMode(mode))
	{
		return;
	}
	if (!isIndexType(type))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (count == 0 || instanceCount == 0)
	{
		return;
	}
	if (m_currentProgram == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	DrawDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_mode = mode;
	desc.m_count = count;
	desc.m_indexType = type;

	const uint32_t elementBuffer = currentVertexArrayObject()->m_elementBuffer;
	BufferObject *buffer = m_buffers.get(elementBuffer);
	if (buffer != 0)
	{
		desc.m_indexBuffer = buffer->m_backendHandle;
		desc.m_indexOffset = (uint32_t)(uintptr_t)indices;
		// Kept even when the backend uses the GPU index buffer: index expansion for quad/polygon
		// and line-loop primitives runs on the CPU and needs the shadow copy.
		if (buffer->m_shadow != 0)
		{
			desc.m_indices = buffer->m_shadow + desc.m_indexOffset;
		}
	}
	else
	{
		if (indices == 0)
		{
			setError(GL_INVALID_VALUE);
			return;
		}
		desc.m_indices = indices;
	}
	drawShader(desc, instanceCount, true, 0);
}

void Context::multiDrawArrays(uint32_t mode, const int32_t *first, const uint32_t *counts,
	uint32_t drawCount)
{
	if (first == 0 || counts == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (uint32_t i = 0; i < drawCount; i++)
	{
		drawArrays(mode, first[i], counts[i]);
	}
}

void Context::multiDrawElements(uint32_t mode, const uint32_t *counts, uint32_t type,
	const void *const *indices, uint32_t drawCount)
{
	if (counts == 0 || indices == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (uint32_t i = 0; i < drawCount; i++)
	{
		drawElements(mode, counts[i], type, indices[i]);
	}
}

void Context::drawRangeElements(uint32_t mode, uint32_t start, uint32_t end, uint32_t count,
	uint32_t type, const void *indices)
{
	if (end < start)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	SGXL_UNUSED(end);
	drawElements(mode, count, type, indices);
}

void Context::drawElementsBaseVertex(uint32_t mode, uint32_t count, uint32_t type,
	const void *indices, int32_t baseVertex)
{
	if (!validateDrawMode(mode))
	{
		return;
	}
	if (type != GL_UNSIGNED_SHORT && type != GL_UNSIGNED_INT)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (count == 0)
	{
		return;
	}
	if (m_currentProgram == 0)
	{
		// The FFP path cannot express a base vertex without index rewriting.
		setError(GL_INVALID_OPERATION);
		return;
	}

	DrawDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_mode = mode;
	desc.m_count = count;
	desc.m_indexType = type;

	const uint32_t elementBuffer = currentVertexArrayObject()->m_elementBuffer;
	BufferObject *buffer = m_buffers.get(elementBuffer);
	if (buffer != 0)
	{
		desc.m_indexBuffer = buffer->m_backendHandle;
		desc.m_indexOffset = (uint32_t)(uintptr_t)indices;
		if (buffer->m_shadow != 0)
		{
			desc.m_indices = buffer->m_shadow + desc.m_indexOffset;
		}
	}
	else
	{
		if (indices == 0)
		{
			setError(GL_INVALID_VALUE);
			return;
		}
		desc.m_indices = indices;
	}
	drawShader(desc, 1, true, baseVertex);
}

// ---------------------------------------------------------------------------
// GL1 fixed-function draw path
// ---------------------------------------------------------------------------

void Context::fillFfpCommon(FfpDrawDesc *desc) const
{
	memset(desc, 0, sizeof(*desc));

	float mvp[16];
	MatrixStack::toFloats(m_matrices.getModelViewProjection(), mvp);
	memcpy(desc->m_modelViewProjection, mvp, sizeof(mvp));

	float textureMatrix[16];
	MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeTexture), textureMatrix);
	memcpy(desc->m_textureMatrix, textureMatrix, sizeof(textureMatrix));

	const uint32_t textureBase = ffpBaseTextureUnit();
	desc->m_textureUnitCount = ffpTextureUnitCount();

	// GL1 current values: used by the backend/FFP layer when the matching array flag
	// is clear (no per-vertex data supplied).
	desc->m_currentColor[0] = m_currentFfpColor[0];
	desc->m_currentColor[1] = m_currentFfpColor[1];
	desc->m_currentColor[2] = m_currentFfpColor[2];
	desc->m_currentColor[3] = m_currentFfpColor[3];
	desc->m_currentNormal[0] = m_currentFfpNormal[0];
	desc->m_currentNormal[1] = m_currentFfpNormal[1];
	desc->m_currentNormal[2] = m_currentFfpNormal[2];
	desc->m_currentTexCoord[0] = m_currentFfpTexCoord[textureBase][0];
	desc->m_currentTexCoord[1] = m_currentFfpTexCoord[textureBase][1];
	desc->m_shadingMode = m_shadingMode;
	desc->m_polygonMode = m_state.getRasterizer().m_polygonMode;
}

void Context::fillFfpAttribute(FfpDrawDesc *desc, uint32_t attribute, uint32_t arrayIndex,
	uint32_t size, uint32_t type, uint32_t stride, const void *pointer)
{
	if (desc->m_attributeCount >= kFfpAttributeCount)
	{
		return;
	}
	FfpAttributeDesc &entry = desc->m_attributes[desc->m_attributeCount++];
	entry.m_arrayIndex = arrayIndex;
	entry.m_size = size;
	entry.m_type = type;
	entry.m_normalized = 0;
	entry.m_stride = stride;
	entry.m_buffer = 0;
	entry.m_data = pointer;
	SGXL_UNUSED(attribute);
}

uint32_t Context::ffpBaseTextureUnit() const
{
#ifdef SGXL_OPTION_UNPURE_TEXCOORDS
	// UNPURE_TEXCOORDS: the first unit with a bound 2D texture becomes FFP pass 0 (VitaGL
	// base_texture_id), so unit 1/2 can drive the pipeline while unit 0 is unbound/disabled.
	if (m_state.isCapabilityEnabled(kCapabilityTexture2D))
	{
		for (uint32_t unit = 0; unit < 3u; unit++)
		{
			if (getBoundTextureName(unit, GL_TEXTURE_2D) != 0)
			{
				return unit;
			}
		}
	}
#endif
	return 0;
}

uint32_t Context::ffpTextureUnitCount() const
{
	// GL1 texture units feeding the generated FFP program: unit 0 when 2D texturing is
	// enabled and a texture is bound; unit 1 additionally when it is bound (the FFP
	// templates support up to two units in the normal variants).
	uint32_t count = 0;
	if (!m_state.isCapabilityEnabled(kCapabilityTexture2D))
	{
		return 0;
	}
	const uint32_t base = ffpBaseTextureUnit();
	for (uint32_t unit = base; unit < 3u; unit++)
	{
		if (getBoundTextureName(unit, GL_TEXTURE_2D) != 0)
		{
			count = unit - base + 1u;
		}
	}
	return count;
}

namespace {

// GL_FIXED vertex-data conversion model (GL1 FFP):
//  * default: VitaGL bitcast model - fetch 16.16 words in F32 slots and convert in the FFP
//    vertex template with the psp2cgc bit_cast extension (needs SceShaccCgExt);
//  * automatic PVR fallback when SceShaccCgExt is unavailable, or forced with
//    SgxlOptions::fixed_pvr_attributes: kAttributeFormatFixed, the shader sees plain floats.
// GL2/GLSL GL_FIXED attributes always use the PVR unpack model (VertexAttributeDesc::m_fixedPvr).
// FFP WVP mode: 0 = a single Jwvp uniform carries modelview*projection (default).
// 1 = split mode (template calculate_wvp == 1): Jwvp carries the projection matrix and the
// vertex program multiplies it with Imodelview on the GPU. Selected by
// SgxlOptions::ffp_wvp_gpu.
bool wvpOnGpuEnabled()
{
	return runtime::options().ffp_wvp_gpu != 0;
}

bool fixedPointPvrModel()
{
	return runtime::options().fixed_pvr_attributes != 0 || !shaccgExtensionsAvailable();
}

} // namespace

void Context::fillFfpSnapshot(FfpState *state, uint32_t hasColors) const
{
	memset(state, 0, sizeof(*state));
	// GL alpha test: the FFP fragment template discards when the fragment alpha fails the
	// compare. Mode encoding (ffp_templates.cpp): 0 = discard a<cut (GL_GEQUAL), 1 = a<=cut
	// (GL_GREATER), 2 = a==cut (GL_NOTEQUAL), 3 = a!=cut (GL_EQUAL), 4 = a>cut (GL_LEQUAL),
	// 5 = a>=cut (GL_LESS), 6 = discard always (GL_NEVER), 7 = no test (GL_ALWAYS/disabled).
	state->m_alphaTestMode = 7;
	if ((m_state.getCapabilityMask() & (1u << kCapabilityAlphaTest)) != 0u)
	{
		switch (m_state.getAlphaTest().m_func)
		{
		case GL_NEVER: state->m_alphaTestMode = 6u; break;
		case GL_LESS: state->m_alphaTestMode = 5u; break;
		case GL_EQUAL: state->m_alphaTestMode = 3u; break;
		case GL_LEQUAL: state->m_alphaTestMode = 4u; break;
		case GL_GREATER: state->m_alphaTestMode = 1u; break;
		case GL_NOTEQUAL: state->m_alphaTestMode = 2u; break;
		case GL_GEQUAL: state->m_alphaTestMode = 0u; break;
		default: state->m_alphaTestMode = 7u; break; // GL_ALWAYS / invalid
		}
	}
	// GL fog: template fog_mode 0 = linear, 1 = exp, 2 = exp2, >=3 disabled.
	state->m_fogMode = 3u;
	if ((m_state.getCapabilityMask() & (1u << kCapabilityFog)) != 0u)
	{
		const uint32_t fogMode = m_state.getFog().m_mode;
		state->m_fogMode = fogMode <= 2u ? fogMode : 3u;
	}
	state->m_shadingMode = (m_shadingMode == GL_SMOOTH) ? 0u : 1u;
	state->m_hasColors = hasColors != 0 ? 1u : 0u;
	// GL1 clip planes: the template declares exactly clip_planes_num outputs (CLP0..N-1).
	// Use the highest enabled plane + 1 so gaps are filled with no-op planes (w=1).
	for (uint32_t plane = 0; plane < 7u; plane++)
	{
		if (m_state.isCapabilityEnabled(kCapabilityClipPlane0 + plane))
		{
			state->m_clipPlanesNum = plane + 1u;
		}
	}
	// Lighting stage 2: snapshot the GL1 lighting state. Only ENABLED lights are packed
	// (the template declares arrays of exactly lights_num entries).
	state->m_lighting = m_state.isCapabilityEnabled(kCapabilityLighting) ? 1u : 0u;
	if (state->m_lighting != 0u)
	{
		state->m_normalize = m_state.isCapabilityEnabled(kCapabilityNormalize) ? 1u : 0u;
		for (uint32_t c = 0; c < 4u; c++)
		{
			state->m_globalAmbient[c] = m_lightModelAmbient[c];
			state->m_materialAmbient[c] = m_materialAmbient[0][c];
			state->m_materialDiffuse[c] = m_materialDiffuse[0][c];
			state->m_materialSpecular[c] = m_materialSpecular[0][c];
			state->m_materialEmission[c] = m_materialEmission[0][c];
		}
		state->m_materialShininess = m_materialShininess[0];
		uint32_t packed = 0u;
		for (uint32_t light = 0; light < 8u && packed < FfpState::kg_maxLights; light++)
		{
			if (!m_state.isCapabilityEnabled(kCapabilityLight0 + light))
			{
				continue;
			}
			for (uint32_t c = 0; c < 4u; c++)
			{
				state->m_lightAmbient[packed][c] = m_lightAmbient[light][c];
				state->m_lightDiffuse[packed][c] = m_lightDiffuse[light][c];
				state->m_lightSpecular[packed][c] = m_lightSpecular[light][c];
				state->m_lightPosition[packed][c] = m_lightPosition[light][c];
			}
			for (uint32_t c = 0; c < 3u; c++)
			{
				state->m_lightAttenuation[packed][c] = m_lightAttenuation[light][c];
			}
			packed++;
		}
		state->m_lightsNum = packed;
		state->m_hasNormals = 1u;
	}
	state->m_wvpOnGpu = wvpOnGpuEnabled() ? 1u : 0u; // Jwvp carries the full MVP in mode 0
	state->m_numTextures = ffpTextureUnitCount();
	const uint32_t textureBase = ffpBaseTextureUnit();
	// GL_OES_point_sprite: with the capability enabled and unit-0 coord replace active, the
	// FFP fragment template takes the hardware SPRITECOORD input and replaces the unit-0
	// texture coordinate with the per-point UV (texture is sampled across the point sprite).
	state->m_pointSprite = 0u;
	if (state->m_numTextures > 0u &&
		m_state.isCapabilityEnabled(kCapabilityPointSprite) &&
		m_texEnv.m_units[textureBase].m_coordReplace != 0u)
	{
		state->m_pointSprite = 1u;
	}
	for (uint32_t unit = 0; unit < state->m_numTextures && unit < 3u; unit++)
	{
		const uint32_t sourceUnit = textureBase + unit;
		int32_t glMode = GL_MODULATE;
		if (!getTexEnvIntegerState(m_texEnv, sourceUnit, GL_TEXTURE_ENV_MODE, &glMode))
		{
			glMode = GL_MODULATE;
		}
		uint32_t mode = 0u; // kFfpTexEnvModulate
		switch (glMode)
		{
		case GL_DECAL: mode = 1u; break;
		case GL_BLEND: mode = 2u; break;
		case GL_ADD: mode = 3u; break;
		case GL_REPLACE: mode = 4u; break;
		case GL_COMBINE: mode = 6u; break;
		default: mode = 0u; break;
		}
		state->m_texEnvMode[unit] = mode;
		if (mode == 6u)
		{
			// GL_COMBINE: encode the unit's combine state into the VitaGL combiner word the
			// generator templates decode (and mark the pass in the program cache key).
			uint32_t combinerRaw = 0u;
			if (encodeTexEnvCombiner(m_texEnv.m_units[sourceUnit], &combinerRaw))
			{
				state->m_combinerRaw[unit] = combinerRaw;
				state->m_combinerMask |= (uint64_t)1u << unit;
			}
		}
	}
}

namespace {

// The generated FFP Cg programs consume matrices in the opposite (column/row) order from
// the GL matrix stack: symmetric/diagonal matrices (identity, plain ortho, rotation) look
// correct either way, but matrices with translation land off-screen unless transposed.
void transpose4x4(const float *source, float *destination)
{
	for (uint32_t row = 0; row < 4u; row++)
	{
		for (uint32_t column = 0; column < 4u; column++)
		{
			destination[column * 4u + row] = source[row * 4u + column];
		}
	}
}

} // namespace

namespace {

// Inverse-transpose of the upper 3x3 of a GL (column-major) matrix, written row-major.
void computeNormalMatrix3x3(const float *modelviewColumnMajor, float *outRowMajor)
{
	const float m00 = modelviewColumnMajor[0], m01 = modelviewColumnMajor[4],
		m02 = modelviewColumnMajor[8];
	const float m10 = modelviewColumnMajor[1], m11 = modelviewColumnMajor[5],
		m12 = modelviewColumnMajor[9];
	const float m20 = modelviewColumnMajor[2], m21 = modelviewColumnMajor[6],
		m22 = modelviewColumnMajor[10];
	const float c00 = m11 * m22 - m12 * m21;
	const float c01 = -(m10 * m22 - m12 * m20);
	const float c02 = m10 * m21 - m11 * m20;
	const float det = m00 * c00 + m01 * c01 + m02 * c02;
	if (det > -1.0e-12f && det < 1.0e-12f)
	{
		// Degenerate matrix: identity normal matrix.
		outRowMajor[0] = 1.0f; outRowMajor[1] = 0.0f; outRowMajor[2] = 0.0f;
		outRowMajor[3] = 0.0f; outRowMajor[4] = 1.0f; outRowMajor[5] = 0.0f;
		outRowMajor[6] = 0.0f; outRowMajor[7] = 0.0f; outRowMajor[8] = 1.0f;
		return;
	}
	const float inv = 1.0f / det;
	// Inverse (row-major).
	float i00 = c00 * inv, i01 = c01 * inv, i02 = c02 * inv;
	float i10 = -(m01 * m22 - m02 * m21) * inv;
	float i11 = (m00 * m22 - m02 * m20) * inv;
	float i12 = -(m00 * m21 - m01 * m20) * inv;
	float i20 = (m01 * m12 - m02 * m11) * inv;
	float i21 = -(m00 * m12 - m02 * m10) * inv;
	float i22 = (m00 * m11 - m01 * m10) * inv;
	// Transpose for the uploaded normal matrix.
	outRowMajor[0] = i00; outRowMajor[1] = i10; outRowMajor[2] = i20;
	outRowMajor[3] = i01; outRowMajor[4] = i11; outRowMajor[5] = i21;
	outRowMajor[6] = i02; outRowMajor[7] = i12; outRowMajor[8] = i22;
}

} // namespace

void Context::updateFfpLightingUniforms(FfpProgramEntry *entry)
{
	if (entry == 0 || entry->m_uniformData == 0 || entry->m_uniformDataSize == 0)
	{
		return;
	}
	if (!m_state.isCapabilityEnabled(kCapabilityLighting))
	{
		return;
	}
	float modelview[16];
	MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeModelView), modelview);
	// float3x3 uniforms are reflected as three vec4 rows (12 floats): upload the row-major
	// inverse-transpose with per-row padding, otherwise the shader's mul(Lnormal_mat, normal)
	// reads a shifted/zero matrix and lighting goes black.
	float normalMatrix[9];
	computeNormalMatrix3x3(modelview, normalMatrix);
	float normalRows[12] =
	{
		normalMatrix[0], normalMatrix[1], normalMatrix[2], 0.0f,
		normalMatrix[3], normalMatrix[4], normalMatrix[5], 0.0f,
		normalMatrix[6], normalMatrix[7], normalMatrix[8], 0.0f
	};
	writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
		entry->m_uniformDataSize, "Lnormal_mat", normalRows, 12u);
	writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
		entry->m_uniformDataSize, "Flight_global_ambient", m_lightModelAmbient, 4u);
	float shininess = m_materialShininess[0];
	writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
		entry->m_uniformDataSize, "Gshininess", &shininess, 1u);
	float ambient[8 * 4];
	float diffuse[8 * 4];
	float specular[8 * 4];
	float position[8 * 4];
	float attenuation[8 * 3];
	uint32_t packed = 0u;
	for (uint32_t light = 0; light < 8u && packed < 8u; light++)
	{
		if (!m_state.isCapabilityEnabled(kCapabilityLight0 + light))
		{
			continue;
		}
		for (uint32_t c = 0; c < 4u; c++)
		{
			ambient[packed * 4u + c] = m_lightAmbient[light][c];
			diffuse[packed * 4u + c] = m_lightDiffuse[light][c];
			specular[packed * 4u + c] = m_lightSpecular[light][c];
			position[packed * 4u + c] = m_lightPosition[light][c];
		}
		for (uint32_t c = 0; c < 3u; c++)
		{
			attenuation[packed * 3u + c] = m_lightAttenuation[light][c];
		}
		packed++;
	}
	if (packed != 0u)
	{
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Alights_ambients", ambient, packed * 4u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Blights_diffuses", diffuse, packed * 4u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Clights_speculars", specular, packed * 4u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Dlights_positions", position, packed * 4u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Elights_attenuations", attenuation, packed * 3u);
	}
	// Material values are per-draw constants uploaded as uniforms rather than per-vertex
	// attributes.
	writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
		entry->m_uniformDataSize, "Qdiff", m_materialDiffuse[0], 4u);
	writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
		entry->m_uniformDataSize, "Rspec", m_materialSpecular[0], 4u);
	writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
		entry->m_uniformDataSize, "Semission", m_materialEmission[0], 4u);
}

void Context::updateFfpProgramUniforms(FfpProgramEntry *entry, uint32_t hasColors,
	const float *mvpOverride)
{
	if (entry == 0 || entry->m_uniformData == 0 || entry->m_uniformDataSize == 0)
	{
		return;
	}
	// Jwvp carries the FULL model-view-projection matrix for the flat variants: the
	// template only folds Imodelview into it when calculate_wvp == 1 (see
	// ffp_templates.cpp:164-166). Imodelview is written as well for the variants that
	// declare it (lighting/clip planes/calculate_wvp).
	float mvp[16];
	float modelview[16];
	if (mvpOverride != 0)
	{
		memcpy(mvp, mvpOverride, sizeof(mvp));
		memcpy(modelview, mvpOverride, sizeof(modelview));
	}
	else if (wvpOnGpuEnabled())
	{
		// calculate_wvp == 1: Jwvp is the projection matrix; the vertex template folds
		// Imodelview into it on the GPU (see ffp_templates.cpp calculate_wvp).
		MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeProjection), mvp);
		MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeModelView),
			modelview);
	}
	else
	{
		MatrixStack::toFloats(m_matrices.getModelViewProjection(), mvp);
		MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeModelView),
			modelview);
	}
	float mvpUpload[16];
	float modelviewUpload[16];
	transpose4x4(mvp, mvpUpload);
	transpose4x4(modelview, modelviewUpload);
	const bool wroteModelview = writeFfpUniformFloats(entry->m_reflection,
		entry->m_uniformData, entry->m_uniformDataSize, "Imodelview", modelviewUpload, 16);
	const bool wroteProjection = writeFfpUniformFloats(entry->m_reflection,
		entry->m_uniformData, entry->m_uniformDataSize, "Jwvp", mvpUpload, 16);

	uint32_t clipPlaneCount = 0;
	for (uint32_t plane = 0; plane < 7u; plane++)
	{
		if (m_state.isCapabilityEnabled(kCapabilityClipPlane0 + plane))
		{
			clipPlaneCount = plane + 1u;
		}
	}
	if (entry->m_uniformData != 0 && clipPlaneCount > 0u)
	{
		// Disabled planes are filled with (0,0,0,1): dot(eyePos, eq) = w, which never
		// clips a vertex that survived the normal frustum clip.
		float equations[7 * 4];
		for (uint32_t plane = 0; plane < clipPlaneCount && plane < 7u; plane++)
		{
			for (uint32_t component = 0; component < 4u; component++)
			{
				equations[plane * 4u + component] = m_clipPlanes[plane][component];
			}
		}
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Hclip_planes_eq", equations, clipPlaneCount * 4u);
	}
	{
		// GL fog uniforms (declared only by fog-enabled template variants; the writer
		// silently ignores names that were optimized away).
		const FogState &fog = m_state.getFog();
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "KfogColorR", &fog.m_color[0], 1u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "KfogColorG", &fog.m_color[1], 1u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "KfogColorB", &fog.m_color[2], 1u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "KfogColorA", &fog.m_color[3], 1u);
		const float fogRange = fog.m_end - fog.m_start;
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Mfog_range", &fogRange, 1u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Nfog_far", &fog.m_end, 1u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Hfog_density", &fog.m_density, 1u);
		// The fog template needs clamp bounds and log2(e) as uniforms instead of literals:
		// compile-time literals would require the GXP constant-block DMA, which is not used here.
		const float fogLo = 0.0f;
		const float fogHi = 1.0f;
		const float fogLog2E = 1.4426950408889634f;
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "JfogLo", &fogLo, 1u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "JfogHi", &fogHi, 1u);
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Hlog2e", &fogLog2E, 1u);

	}
	{
		// Alpha test reference (declared unconditionally by the FFP fragment template).
		const float alphaCut = m_state.getAlphaTest().m_ref;
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "JalphaCut", &alphaCut, 1);
	}
	{
		static uint32_t s_uniformLogs = 0u;
		if (s_uniformLogs < 10u)
		{
			s_uniformLogs++;
			SGXL_LOG_INFO("sgxl: FFP uniform write mv=%u proj=%u mv[0..3]=%.3f %.3f %.3f %.3f",
				wroteModelview ? 1u : 0u, wroteProjection ? 1u : 0u,
				(double)modelview[0], (double)modelview[1], (double)modelview[2],
				(double)modelview[3]);
		}
	}

	// glPointSize() feeds the FFP vertex program's PSIZE output (SGX543 point draws require
	// it).
	float pointSize = m_state.getRasterizer().m_pointSize;
	if (!(pointSize >= 1.0f))
	{
		pointSize = 1.0f;
	}
	if (pointSize > 511.0f)
	{
		pointSize = 511.0f;
	}
	writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
		entry->m_uniformDataSize, "Mpoint_size", &pointSize, 1);

	// Textured variants: Ktexmat[unit] is the GL texture matrix per unit (templates do
	// mul(Ktexmat[i], vec4(texcoord,0,1))) and ItexEnvColor holds the texture env colour.
	const uint32_t textureUnits = entry->m_state.m_numTextures;
	if (textureUnits != 0u)
	{
		float textureMatrices[3 * 16];
		float textureMatrix[16];
		MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeTexture),
			textureMatrix);
		{
			float textureMatrixT[16];
			transpose4x4(textureMatrix, textureMatrixT);
			memcpy(textureMatrix, textureMatrixT, sizeof(textureMatrix));
		}
		for (uint32_t unit = 0; unit < textureUnits && unit < 3u; unit++)
		{
			memcpy(&textureMatrices[unit * 16u], textureMatrix, sizeof(textureMatrix));
		}
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "Ktexmat", textureMatrices,
			16u * textureUnits);
		float envColors[3 * 4];
		const uint32_t textureBase = ffpBaseTextureUnit();
		for (uint32_t unit = 0; unit < textureUnits && unit < 3u; unit++)
		{
			if (!getTexEnvColorState(m_texEnv, textureBase + unit,
				&envColors[unit * 4u]))
			{
				envColors[unit * 4u + 0u] = 1.0f;
				envColors[unit * 4u + 1u] = 1.0f;
				envColors[unit * 4u + 2u] = 1.0f;
				envColors[unit * 4u + 3u] = 1.0f;
			}
		}
		writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
			entry->m_uniformDataSize, "ItexEnvColor", envColors, 4u * textureUnits);
		// GL_COMBINE pass scales (float2 per pass: x = GL_RGB_SCALE, y = GL_ALPHA_SCALE).
		// The fragment templates declare Opass0_scale/Ppass1_scale (and Qpass2_scale in the
		// extended 3-unit template) unconditionally; the writer skips names the compiled
		// program does not use.
		{
			float scale0[2] = { 1.0f, 1.0f };
			float scale1[2] = { 1.0f, 1.0f };
			float scale2[2] = { 1.0f, 1.0f };
			getTexEnvCombineScale(m_texEnv, textureBase + 0u, scale0);
			getTexEnvCombineScale(m_texEnv, textureBase + 1u, scale1);
			getTexEnvCombineScale(m_texEnv, textureBase + 2u, scale2);
			writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
				entry->m_uniformDataSize, "Opass0_scale", scale0, 2u);
			writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
				entry->m_uniformDataSize, "Ppass1_scale", scale1, 2u);
			writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
				entry->m_uniformDataSize, "Qpass2_scale", scale2, 2u);
		}
		{
			static uint32_t s_texUniformLogs = 0u;
			if (s_texUniformLogs < 4u)
			{
				s_texUniformLogs++;
				SGXL_LOG_INFO("sgxl: FFP texture uniforms units=%u envColor0=%.2f %.2f %.2f %.2f",
					textureUnits, (double)envColors[0], (double)envColors[1],
					(double)envColors[2], (double)envColors[3]);
			}
		}
	}

	const float normalMatrix[9] =
	{
		1.0f, 0.0f, 0.0f,
		0.0f, 1.0f, 0.0f,
		0.0f, 0.0f, 1.0f
	};
	writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
		entry->m_uniformDataSize, "Lnormal_mat", normalMatrix, 9);

	const float tint[4] =
	{
		m_currentFfpColor[0], m_currentFfpColor[1],
		m_currentFfpColor[2], m_currentFfpColor[3]
	};
	writeFfpUniformFloats(entry->m_reflection, entry->m_uniformData,
		entry->m_uniformDataSize, "LtintColor", tint, 4);

	SGXL_UNUSED(hasColors);
}

bool Context::clearThroughFfp(uint32_t mask)
{
	const bool clearColor = (mask & (uint32_t)GL_COLOR_BUFFER_BIT) != 0u;
	const bool clearDepthRequested = (mask & (uint32_t)GL_DEPTH_BUFFER_BIT) != 0u;
	const bool clearStencil = (mask & (uint32_t)GL_STENCIL_BUFFER_BIT) != 0u;
	// GL: glClear honours the depth write mask - with glDepthMask(false) the depth buffer is
	// not cleared (and later draws must still load the previous depth).
	const bool clearDepth = clearDepthRequested &&
		m_state.getDepth().m_writeEnabled != 0u;
	if (!clearColor && !clearDepth && !clearStencil)
	{
		// Nothing effective to do (e.g. glClear(GL_DEPTH_BUFFER_BIT) with the depth mask off);
		// report success so the front end does not fall through to the backend clear path.
		return true;
	}
	{
		static uint32_t s_clearLogs = 0u;
		if (s_clearLogs < 8u)
		{
			SGXL_LOG_INFO("sgxl: clearThroughFfp enter");
			s_clearLogs++;
		}
	}
	if (m_backend == 0 || m_ffpGenerator == 0 || m_shaderPipeline == 0
		|| !m_ffpPrograms.isInitialized())
	{
		return false;
	}
	// The clear must always use the colour-only flat program, even when 2D texturing is
	// enabled for the user's draws (the textured variant would sample unbound samplers
	// and write black).
	FfpState ffpState;
	fillFfpSnapshot(&ffpState, 1);
	ffpState.m_numTextures = 0;
	ffpState.m_texEnvMode[0] = 0;
	ffpState.m_texEnvMode[1] = 0;
	ffpState.m_texEnvMode[2] = 0;
	// glClear is unaffected by lighting/fog/alpha-test: force a position+colour-only clear
	// program. Without this, a frame that clears while GL_LIGHTING is enabled would compile a
	// lighting clear program expecting Tnormals, while the clear triangle only provides
	// position+colour.
	ffpState.m_lighting = 0;
	ffpState.m_lightsNum = 0;
	ffpState.m_hasNormals = 0;
	ffpState.m_normalize = 0;
	// Template encodings: fog_mode >= 3 is disabled (0 = LINEAR, 1 = EXP, 2 = EXP2) and
	// alpha_test_mode 7 is disabled (0 is GL_GEQUAL discard!). The clear triangle must use the
	// disabled encodings.
	ffpState.m_fogMode = 3;
	ffpState.m_alphaTestMode = 7;
	// glClear is not affected by user clip planes (GL: clip planes clip primitives, not
	// clears). The full-screen clear triangle goes through the FFP program path, so the clear
	// must disable clip planes; otherwise enabled planes would clip the clear itself and leave
	// parts of the surface unwritten.
	ffpState.m_clipPlanesNum = 0;
	FfpProgramEntry *entry = m_ffpPrograms.acquire(ffpState);
	if (entry == 0 || entry->m_backendProgram == 0)
	{
		return false;
	}

	const ClearState &clearState = m_state.getClear();
	const float color[4] =
	{
		clearState.m_red, clearState.m_green, clearState.m_blue, clearState.m_alpha
	};
	// The clear triangle can also write depth: glClear ignores the depth test and depth mask,
	// so the draw uses ALWAYS + write enabled and z = clearDepth mapped to NDC. A depth-only
	// clear keeps the triangle but masks all colour writes.
	float depthForClear = clearState.m_depth;
	// Clear depth must reach exactly 1.0: skybox-style passes draw at z==w (NDC z == 1.0)
	// with GL_LEQUAL, so a clear value just below 1.0 (0.999999 -> D16 0xFFFE) would reject
	// them. The full-screen clear triangle is clipped against z <= w inclusively, so z = w = 1
	// still rasterises on the SGX rasteriser.
	if (depthForClear > 1.0f) { depthForClear = 1.0f; }
	const float clearDepthNdc = clearDepth ? (2.0f * depthForClear - 1.0f) : 0.0f;
	FfpClearVertex vertices[3];
	if (buildFfpClearVertices(color, clearDepthNdc, vertices, 3) != 3)
	{
		return false;
	}

	FfpVertexStream stream;
	memset(&stream, 0, sizeof(stream));
	stream.m_position = &vertices[0].m_position[0];
	stream.m_positionStride = sizeof(FfpClearVertex);
	stream.m_positionSize = 4;
	stream.m_positionType = GL_FLOAT;
	stream.m_color = &vertices[0].m_color[0];
	stream.m_colorStride = sizeof(FfpClearVertex);
	stream.m_colorSize = 4;
	stream.m_colorType = GL_FLOAT;

	VertexAttributeDesc attributes[12];
	memset(attributes, 0, sizeof(attributes));
	const uint32_t attributeCount = buildFfpAttributes(entry->m_reflection, stream,
		attributes, 12);
	if (attributeCount == 0)
	{
		return false;
	}

	// Identity MVP: the triangle positions are already NDC.
	static const float identity[16] =
	{
		1.0f, 0.0f, 0.0f, 0.0f,
		0.0f, 1.0f, 0.0f, 0.0f,
		0.0f, 0.0f, 1.0f, 0.0f,
		0.0f, 0.0f, 0.0f, 1.0f
	};
	updateFfpProgramUniforms(entry, 1, identity);

	// glClear IS affected by the scissor box (GL): capture the scissor state before the FFP
	// clear state temporarily disables it, and hand it to the clear draw's state snapshot.
	uint32_t clearScissorState[5];
	fillDrawScissorState(m_state.getScissor(), clearScissorState);
	// Temporarily disable cull/depth-test/depth-write/blend/scissor; restore afterwards.
	FfpSavedDrawState savedState;
	applyFfpClearState(&m_state, &savedState);
	applyStateForDraw();

	m_backend->bindProgram(entry->m_backendProgram);
	m_backend->setVertexAttributes(attributes, attributeCount);
	if (entry->m_uniformData != 0 && entry->m_uniformDataSize != 0)
	{
		m_backend->setUniformData(entry->m_backendProgram, entry->m_uniformData,
			entry->m_uniformDataSize);
	}

	DrawDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_mode = GL_TRIANGLES;
	desc.m_first = 0;
	desc.m_count = 3;
	desc.m_instanceCount = 1;
	fillDrawBlendState(m_state.getBlend(), desc.m_blendState);
	memcpy(desc.m_scissorState, clearScissorState, sizeof(clearScissorState));
	fillDrawDepthState(m_state.getDepth(), desc.m_depthState);
	fillDrawStencilState(m_state.getStencil(), desc.m_stencilState);
		desc.m_lineWidth = m_state.getRasterizer().m_lineWidth;
	desc.m_lineWidth = m_state.getRasterizer().m_lineWidth;
	// glClear semantics: the depth TEST is always bypassed (ALWAYS). Depth writes are forced
	// on only when the depth bit is actually being cleared (and the depth mask allows it);
	// a colour-only clear must not write depth, and colour writes are masked off for a
	// depth-only clear.
	{
		union FloatBits2 { float m_float; uint32_t m_bits; };
		FloatBits2 depthZero;
		FloatBits2 depthOne;
		depthZero.m_float = 0.0f;
		depthOne.m_float = 1.0f;
		desc.m_depthState[0] = 1u;
		desc.m_depthState[1] = clearDepth ? 1u : 0u;
		desc.m_depthState[2] = GL_ALWAYS;
		if (clearDepth)
		{
			// glClear ignores glDepthRange: use the identity range so the clear triangle
			// writes exactly the glClearDepth value (z = 2*clearDepth-1 through the 0..1
			// transform).
			desc.m_depthState[3] = depthZero.m_bits;
			desc.m_depthState[4] = depthOne.m_bits;
		}
	}
	desc.m_blendState[7] = clearColor ? 0xFu : 0u;
	// glClear is not a drawing command for GL query purposes (occlusion counters and
	// PRIMITIVES_GENERATED only cover draws), so the full-screen clear triangle is excluded
	// from the backend's query bookkeeping. All clear masks (colour/depth/stencil) set this.
	desc.m_queryExclude = 1u;
	if (clearStencil)
	{
		// GL clear semantics: stencil test ALWAYS, write glClearStencil with REPLACE on both
		// faces, honouring the per-face stencil write masks (glStencilMask / Separate).
		const uint32_t stencilValue = (uint32_t)m_state.getClear().m_stencil & 0xFFu;
		const StencilState &stencilState = m_state.getStencil();
		desc.m_stencilState[0] = 1u;
		desc.m_stencilState[1] = GL_ALWAYS;
		desc.m_stencilState[2] = stencilValue;
		desc.m_stencilState[3] = 0xFFu;
		desc.m_stencilState[4] = stencilState.m_front.m_writeMask & 0xFFu;
		desc.m_stencilState[5] = GL_KEEP;
		desc.m_stencilState[6] = GL_KEEP;
		desc.m_stencilState[7] = GL_REPLACE;
		desc.m_stencilState[8] = GL_ALWAYS;
		desc.m_stencilState[9] = stencilValue;
		desc.m_stencilState[10] = 0xFFu;
		desc.m_stencilState[11] = stencilState.m_back.m_writeMask & 0xFFu;
		desc.m_stencilState[12] = GL_KEEP;
		desc.m_stencilState[13] = GL_KEEP;
		desc.m_stencilState[14] = GL_REPLACE;
		desc.m_stencilState[15] = 0u;
	}
	m_backend->draw(desc);
	// The clear triangle stays recorded as the first program group of this logical frame.
	// The backend submits it together with the frame's other program groups from
	// endFrame()/flushFrame() using the draw-time state snapshot; when a frame needs more
	// scenes than the render-target budget allows, the backend replaces this group with a
	// CPU surface fill, so mark it.
	if (clearColor)
	{
		m_backend->markLastDrawGroupAsClear();
		m_backend->markSurfaceCleared();
	}
	if (clearDepth)
	{
		m_backend->setDepthClearValue(clearState.m_depth);
		m_backend->markDepthCleared();
	}
	{
		static uint32_t s_clearOkLogs = 0u;
		if (s_clearOkLogs < 8u)
		{
			SGXL_LOG_INFO("sgxl: clearThroughFfp submitted + flushed");
			s_clearOkLogs++;
		}
	}

	restoreFfpState(&m_state, savedState);
	// The clear draw changed the backend's bound program; force the next GL draw to
	// rebind the user program.
	m_boundProgramHandle = 0;
	return true;
}

namespace {

uint32_t primitiveExpandedCount(uint32_t mode, uint32_t count, bool *ok)
{
	*ok = true;
	switch (mode)
	{
	case GL_TRIANGLES:
		return count;
	case GL_QUADS:
		*ok = (count % 4u) == 0u;
		return (count / 4u) * 6u;
	case GL_QUAD_STRIP:
		return count >= 4u ? ((count - 2u) / 2u) * 6u + ((count - 2u) % 2u) * 0u : 0u;
	case GL_POLYGON:
		return count >= 3u ? (count - 2u) * 3u : 0u;
	case GL_TRIANGLE_STRIP:
		return count >= 3u ? (count - 2u) * 3u : 0u;
	case GL_TRIANGLE_FAN:
		return count >= 3u ? (count - 2u) * 3u : 0u;
	default:
		*ok = false;
		return 0u;
	}
}

uint32_t readSourceIndex(const void *source, uint32_t type, uint32_t index)
{
	if (type == GL_UNSIGNED_BYTE)
	{
		return ((const uint8_t *)source)[index];
	}
	if (type == GL_UNSIGNED_SHORT)
	{
		return ((const uint16_t *)source)[index];
	}
	return ((const uint32_t *)source)[index];
}

} // namespace

bool Context::expandPrimitiveTriangles(uint32_t mode, uint32_t count, int32_t first,
	uint32_t indexType, const void *sourceIndices, uint32_t *outCount,
	const void **outIndices, uint32_t *outMode)
{
	if (outCount == 0 || outIndices == 0 || outMode == 0)
	{
		return false;
	}
	*outCount = count;
	*outIndices = 0;
	*outMode = mode;
	switch (mode)
	{
	case GL_TRIANGLES:
	case GL_LINES:
	case GL_TRIANGLE_STRIP:
	case GL_TRIANGLE_FAN:
		// Native VDM STRIP/FAN primitive types (ISP object type stays triangle).
		return true;
	case GL_POINTS:
		return true;
	case GL_LINE_STRIP:
	case GL_LINE_LOOP:
	{
		// SGX543 has no hardware line-strip primitive (EURASIA_VDM_LINESTRIP is SGX545-only),
		// so strips/loops are expanded to a line list of duplicated index pairs, exactly as
		// PVR (WriteLineStripOrLoop16Indices) and VitaGL do. The GPU still rasterizes native
		// LINES; only the index list is generated on the CPU (allowed per the primitive
		// policy: no CPU vertex/geometry transforms).
		const uint32_t pairCount = mode == GL_LINE_LOOP
			? (count >= 2u ? count : 0u)
			: (count >= 2u ? count - 1u : 0u);
		if (pairCount == 0u)
		{
			*outMode = GL_LINES;
			*outCount = 0u;
			return true;
		}
		if (pairCount * 2u > kg_maxPrimitiveIndices)
		{
			setError(GL_INVALID_OPERATION);
			return false;
		}
		for (uint32_t pair = 0u; pair < pairCount; pair++)
		{
			const uint32_t a = pair;
			const uint32_t b = (mode == GL_LINE_LOOP && pair + 1u == count) ? 0u : pair + 1u;
			const auto srcAt = [&](uint32_t position) -> uint32_t
			{
				if (indexType == 0)
				{
					return (uint32_t)first + position;
				}
				return readSourceIndex(sourceIndices, indexType, position) + (uint32_t)first;
			};
			const uint32_t ia = srcAt(a);
			const uint32_t ib = srcAt(b);
			if (ia > 65535u || ib > 65535u)
			{
				setError(GL_INVALID_OPERATION);
				return false;
			}
			m_primitiveIndexScratch[pair * 2u] = (uint16_t)ia;
			m_primitiveIndexScratch[pair * 2u + 1u] = (uint16_t)ib;
		}
		*outMode = GL_LINES;
		*outCount = pairCount * 2u;
		*outIndices = m_primitiveIndexScratch;
		return true;
	}
	default:
		break;
	}
	bool ok = false;
	const uint32_t expanded = primitiveExpandedCount(mode, count, &ok);
	if (!ok)
	{
		static uint32_t s_primitiveWarned = 0u;
		if (s_primitiveWarned < 4u)
		{
			SGXL_LOG_WARN("sgxl: primitive mode 0x%X is not supported", mode);
			s_primitiveWarned++;
		}
		setError(GL_INVALID_OPERATION);
		return false;
	}
	if (expanded == 0u)
	{
		*outCount = 0u;
		return true;
	}
	if (expanded > kg_maxPrimitiveIndices)
	{
		SGXL_LOG_WARN("sgxl: primitive expansion overflow (%u indices)", expanded);
		setError(GL_INVALID_OPERATION);
		return false;
	}
	uint16_t *destination = m_primitiveIndexScratch;
	uint32_t written = 0u;
	uint32_t maxIndex = 0u;
	const auto sourceAt = [&](uint32_t position) -> uint32_t
	{
		if (indexType == 0)
		{
			return (uint32_t)first + position;
		}
		return readSourceIndex(sourceIndices, indexType, position) + (uint32_t)first;
	};
	const auto emit = [&](uint32_t a, uint32_t b, uint32_t c)
	{
		destination[written++] = (uint16_t)a;
		destination[written++] = (uint16_t)b;
		destination[written++] = (uint16_t)c;
		if (a > maxIndex) { maxIndex = a; }
		if (b > maxIndex) { maxIndex = b; }
		if (c > maxIndex) { maxIndex = c; }
	};
	if (mode == GL_QUADS)
	{
		for (uint32_t q = 0u; q < count; q += 4u)
		{
			const uint32_t i0 = sourceAt(q);
			const uint32_t i1 = sourceAt(q + 1u);
			const uint32_t i2 = sourceAt(q + 2u);
			const uint32_t i3 = sourceAt(q + 3u);
			// GL_QUADS triangulation matches VitaGL and the official samples: diagonal v1-v3
			// (TL,TR,BL + TR,BR,BL), not the spec's v0-v2 diagonal. This is observable whenever
			// attributes vary across the quad (immediate_mode's corner colours,
			// lighting_fog_ffp's lit quad faces).
			emit(i0, i1, i3);
			emit(i1, i2, i3);
		}
	}
	else if (mode == GL_QUAD_STRIP)
	{
		for (uint32_t i = 0u; i + 3u < count; i += 2u)
		{
			const uint32_t i0 = sourceAt(i);
			const uint32_t i1 = sourceAt(i + 1u);
			const uint32_t i2 = sourceAt(i + 2u);
			const uint32_t i3 = sourceAt(i + 3u);
			emit(i0, i1, i2);
			emit(i1, i3, i2);
		}
	}
	else if (mode == GL_POLYGON || mode == GL_TRIANGLE_FAN)
	{
		const uint32_t i0 = sourceAt(0u);
		for (uint32_t i = 1u; i + 1u < count; i++)
		{
			emit(i0, sourceAt(i), sourceAt(i + 1u));
		}
	}
	else // GL_TRIANGLE_STRIP
	{
		for (uint32_t i = 0u; i + 2u < count; i++)
		{
			if ((i & 1u) == 0u)
			{
				emit(sourceAt(i), sourceAt(i + 1u), sourceAt(i + 2u));
			}
			else
			{
				emit(sourceAt(i + 1u), sourceAt(i), sourceAt(i + 2u));
			}
		}
	}
	if (maxIndex > 65535u)
	{
		SGXL_LOG_WARN("sgxl: expanded primitive index %u exceeds 16-bit index range",
			maxIndex);
		setError(GL_INVALID_OPERATION);
		return false;
	}
	*outCount = written;
	*outIndices = destination;
	*outMode = GL_TRIANGLES;
	return true;
}

namespace {
void logFfpDrawBail(int line)
{
	static uint32_t s_bailLogs = 0u;
	if (s_bailLogs < 24u)
	{
		SGXL_LOG_INFO("sgxl: drawFfpThroughProgram bail at line %d", line);
		s_bailLogs++;
	}
}
} // namespace

bool Context::drawFfpThroughProgram(uint32_t mode, int32_t first, uint32_t count,
	uint32_t indexType, uint32_t indexCount, uint32_t indexBuffer,
	uint32_t indexOffset, const void *indices, uint32_t instanceCount,
	uint32_t hasColors, const void *position, uint32_t positionStride,
	uint32_t positionSize, uint32_t positionType, const void *color,
	uint32_t colorStride, uint32_t colorSize, uint32_t colorType,
	uint32_t numTextures, const void *texCoord0, uint32_t texCoord0Stride,
	uint32_t texCoord0Size, uint32_t texCoord0Type, const void *texCoord1,
	uint32_t texCoord1Stride, uint32_t texCoord1Size, uint32_t texCoord1Type,
	const void *texCoord2, uint32_t texCoord2Stride, uint32_t texCoord2Size,
	uint32_t texCoord2Type, const void *normal, uint32_t normalStride,
	uint32_t normalSize, uint32_t normalType, const FfpLightingStreams *lighting)
{
	logImmediateTrace("ffpDraw", count, hasColors, instanceCount);
	if (mode != GL_TRIANGLES && mode != GL_LINES && mode != GL_TRIANGLE_STRIP &&
		mode != GL_TRIANGLE_FAN && mode != GL_POINTS)
	{
		// Callers must run primitives through expandPrimitiveTriangles first; the backend maps
		// triangle/line/point primitive types into the kick.
		setError(GL_INVALID_OPERATION);
		return false;
	}
	if (m_backend == 0 || m_ffpGenerator == 0 || m_shaderPipeline == 0
		|| !m_ffpPrograms.isInitialized())
	{
		logFfpDrawBail(__LINE__);
		return false;
	}
	// The generated FFP templates cover up to three texture units (the extended template
	// variant handles num_textures == 3); more units fall back to IBackend::drawFfp().
	if (numTextures > 3u)
	{
		logFfpDrawBail(__LINE__);
		return false;
	}

	FfpState ffpState;
	fillFfpSnapshot(&ffpState, hasColors);
	// GL_FIXED vertex data model selector:
	//  * default (VitaGL model): fetch the 16.16 words in F32 slots and convert in the
	//    vertex shader via the psp2cgc bit_cast extension (requires SceShaccCgExt);
	//    SgxlOptions::disable_shacccg_ext forces the PVR model;
	//  * SgxlOptions::fixed_pvr_attributes: PVR model - raw fetch + conversion in the PDS vertex
	//    unpack code (kAttributeFormatFixed), shader sees plain floats.
	if (!fixedPointPvrModel())
	{
		uint32_t fixedMask = 0u;
		uint32_t positionFixed = 0u;
		if (positionType == GL_FIXED && positionSize >= 2u && positionSize <= 4u)
		{
			positionFixed = (positionSize - 1u) & 3u;
		}
		if (ffpState.m_lighting != 0u && normal != 0 && normalType == GL_FIXED)
		{
			fixedMask |= 0x1u;
		}
		if (numTextures > 0u && texCoord0Type == GL_FIXED && texCoord0Size == 2u)
		{
			fixedMask |= 0x2u;
		}
		if (numTextures > 1u && texCoord1Type == GL_FIXED && texCoord1Size == 2u)
		{
			fixedMask |= 0x4u;
		}
		if (hasColors != 0u && color != 0 && colorType == GL_FIXED &&
			(colorSize == 3u || colorSize == 4u))
		{
			ffpState.m_colorFixed = colorSize;
		}
		ffpState.m_fixedMask = fixedMask;
		ffpState.m_posFixedMask = positionFixed;
	}
	// GL_POINTS draws must be compiled at runtime so glPointSize reaches the PSIZE output.
	ffpState.m_isPointPrimitive = (mode == GL_POINTS) ? 1u : 0u;
	FfpProgramEntry *entry = m_ffpPrograms.acquire(ffpState);
	if (entry == 0 || entry->m_backendProgram == 0)
	{
		if (m_ffpFallbackLogged == 0)
		{
			m_ffpFallbackLogged = 1;
			SGXL_LOG_WARN("sgxl: GL1 FFP program unavailable; draws use legacy FFP path");
		}
		logFfpDrawBail(__LINE__);
		return false;
	}

	if (m_boundProgramHandle != 0)
	{
		m_backend->bindProgram(0);
		m_boundProgramHandle = 0;
	}
	flushTextureBindings();
	applyStateForDraw();

	FfpVertexStream stream;
	memset(&stream, 0, sizeof(stream));
	stream.m_position = position;
	stream.m_positionStride = positionStride;
	stream.m_positionSize = positionSize;
	stream.m_positionType = positionType;
	stream.m_color = color;
	stream.m_colorStride = colorStride;
	stream.m_colorSize = colorSize;
	stream.m_colorType = colorType;
	stream.m_texCoord[0] = texCoord0;
	stream.m_texCoordStride[0] = texCoord0Stride;
	stream.m_texCoordSize[0] = texCoord0Size;
	stream.m_texCoordType[0] = texCoord0Type;
	stream.m_texCoord[1] = texCoord1;
	stream.m_texCoordStride[1] = texCoord1Stride;
	stream.m_texCoordSize[1] = texCoord1Size;
	stream.m_texCoordType[1] = texCoord1Type;
	stream.m_texCoord[2] = texCoord2;
	stream.m_texCoordStride[2] = texCoord2Stride;
	stream.m_texCoordSize[2] = texCoord2Size;
	stream.m_texCoordType[2] = texCoord2Type;
	stream.m_normal = normal;
	stream.m_normalStride = normalStride;
	stream.m_normalSize = normalSize;
	stream.m_normalType = normalType;
	stream.m_lighting = lighting;

	VertexAttributeDesc attributes[12];
	memset(attributes, 0, sizeof(attributes));
	const uint32_t attributeCount = buildFfpAttributes(entry->m_reflection, stream,
		attributes, 12);
	if (attributeCount == 0)
	{
		logFfpDrawBail(__LINE__);
		return false;
	}

	updateFfpProgramUniforms(entry, hasColors);
	updateFfpLightingUniforms(entry);

	m_backend->bindProgram(entry->m_backendProgram);
	m_backend->setVertexAttributes(attributes, attributeCount);
	if (entry->m_uniformData != 0 && entry->m_uniformDataSize != 0)
	{
		m_backend->setUniformData(entry->m_backendProgram, entry->m_uniformData,
			entry->m_uniformDataSize);
	}

	DrawDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_mode = mode;
	desc.m_first = first;
	desc.m_count = count;
	desc.m_indexType = indexType;
	desc.m_indexBuffer = indexBuffer;
	desc.m_indexOffset = indexOffset;
	desc.m_indices = indices;
	desc.m_instanceCount = instanceCount;
	desc.m_baseVertex = 0;
	desc.m_pointSprite = ffpState.m_pointSprite;
	desc.m_pointSpriteUv10 = ffpState.m_pointSprite;
	desc.m_polygonMode = m_state.getRasterizer().m_polygonMode;
	fillDrawBlendState(m_state.getBlend(), desc.m_blendState);
	fillDrawScissorState(m_state.getScissor(), desc.m_scissorState);
	fillDrawDepthState(m_state.getDepth(), desc.m_depthState);
	fillDrawStencilState(m_state.getStencil(), desc.m_stencilState);
	fillDrawPolygonOffsetState(m_state.getRasterizer(), desc.m_polygonOffsetState);
		desc.m_lineWidth = m_state.getRasterizer().m_lineWidth;
#ifdef SGXL_OPTION_UNPURE_TEXCOORDS
	// Shader texture units 0..numTextures-1 sample the GL units starting at base (the first
	// enabled/bound unit); the backend resolves the remap when snapshotting draw state.
	if (numTextures != 0u)
	{
		const uint32_t textureBase = ffpBaseTextureUnit();
		if (textureBase != 0u)
		{
			for (uint32_t unit = 0; unit < 16u; unit++)
			{
				desc.m_textureUnitRemap[unit] = unit;
			}
			for (uint32_t unit = 0; unit < numTextures && unit < 16u; unit++)
			{
				const uint32_t sourceUnit = textureBase + unit;
				desc.m_textureUnitRemap[unit] = sourceUnit < 16u ? sourceUnit : unit;
			}
			desc.m_textureUnitRemapValid = 1u;
		}
	}
#endif
	{
		static uint32_t s_ffpDrawCalls = 0u;
		if (s_ffpDrawCalls < 20u)
		{
			SGXL_LOG_INFO("sgxl: FFP draw -> backend (mode=0x%X count=%u)", desc.m_mode,
				desc.m_count);
			s_ffpDrawCalls++;
		}
	}
	trackQueryPrimitives(desc.m_mode, desc.m_count, desc.m_instanceCount);
	m_backend->draw(desc);
	SGXL_UNUSED(indexCount);
	return true;
}

void Context::drawFfpImmediateVertices(const ImmediateVertex *vertices, uint32_t mode,
	uint32_t vertexCount)
{
	logImmediateTrace("immediateDraw", mode, vertexCount, 0u);
	if (m_backend == 0 || vertices == 0 || vertexCount == 0u)
	{
		return;
	}

	FfpDrawDesc desc;
	fillFfpCommon(&desc);
	desc.m_mode = mode;
	desc.m_first = 0;
	desc.m_count = vertexCount;
	desc.m_flags = kFfpDrawFlagImmediate;
	desc.m_indexType = 0;
	desc.m_instanceCount = 1;

	const uint32_t immediateTextureUnits = ffpTextureUnitCount();
	const uint32_t immediateTextureBase = ffpBaseTextureUnit();
	uint32_t expandedCount = desc.m_count;
	uint32_t expandedMode = desc.m_mode;
	const void *expandedIndices = 0;
	if (!expandPrimitiveTriangles(desc.m_mode, desc.m_count, 0, 0, 0, &expandedCount,
		&expandedIndices, &expandedMode))
	{
		return;
	}
	if (expandedCount == 0u)
	{
		return;
	}
	// GL1 lighting stage 2: the backend stages ONE interleaved client span per draw, so the
	// material/normal/texture-coordinate streams must share a common stride. Build a temporary
	// interleaved vertex buffer (position, ambient, normal, diffuse, specular, emission,
	// texcoord0, texcoord1) for lighting draws; up to two texture units are supported.
	const bool lightingEnabled = m_state.isCapabilityEnabled(kCapabilityLighting);
	if (lightingEnabled && immediateTextureUnits > 2u)
	{
		logFfpDrawBail(__LINE__);
		return;
	}
	uint8_t *lightingScratch = 0;
	uint32_t lightingStride = 108u; // pos4/ambient4/normal3/diffuse4/specular4/emission4/uv0/uv1
	FfpLightingStreams lightingStreams;
	memset(&lightingStreams, 0, sizeof(lightingStreams));
	const void *streamPosition = &vertices[0].m_position[0];
	const void *streamColor = &vertices[0].m_color[0];
	const void *streamNormal = &vertices[0].m_normal[0];
	uint32_t streamStride = sizeof(ImmediateVertex);
	uint32_t streamHasColors = 1u;
	if (lightingEnabled)
	{
		const uint32_t lightingVertexCount = desc.m_count;
		lightingScratch = (uint8_t *)mem::allocate(lightingVertexCount * lightingStride + 16u,
			16u);
		if (lightingScratch == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			return;
		}
		for (uint32_t vi = 0; vi < lightingVertexCount; vi++)
		{
			float *dst = (float *)(lightingScratch + vi * lightingStride);
			memcpy(dst + 0, vertices[vi].m_position, 4u * sizeof(float));
			memcpy(dst + 4, m_materialAmbient[0], 4u * sizeof(float));
			memcpy(dst + 8, vertices[vi].m_normal, 3u * sizeof(float));
			memcpy(dst + 11, m_materialDiffuse[0], 4u * sizeof(float));
			memcpy(dst + 15, m_materialSpecular[0], 4u * sizeof(float));
			memcpy(dst + 19, m_materialEmission[0], 4u * sizeof(float));
			if (immediateTextureUnits > 0u)
			{
				memcpy(dst + 23, vertices[vi].m_texCoord[immediateTextureBase], 2u * sizeof(float));
			}
			else
			{
				dst[23] = m_currentFfpTexCoord[immediateTextureBase][0];
				dst[24] = m_currentFfpTexCoord[immediateTextureBase][1];
			}
			if (immediateTextureUnits > 1u)
			{
				memcpy(dst + 25, vertices[vi].m_texCoord[immediateTextureBase + 1u], 2u * sizeof(float));
			}
			else
			{
				dst[25] = m_currentFfpTexCoord[immediateTextureBase + 1u][0];
				dst[26] = m_currentFfpTexCoord[immediateTextureBase + 1u][1];
			}
		}
		lightingStreams.m_ambient = lightingScratch + 4u * sizeof(float);
		lightingStreams.m_diffuse = lightingScratch + 11u * sizeof(float);
		lightingStreams.m_specular = lightingScratch + 15u * sizeof(float);
		lightingStreams.m_emission = lightingScratch + 19u * sizeof(float);
		lightingStreams.m_stride = lightingStride;
		streamPosition = lightingScratch;
		streamColor = 0;
		streamNormal = lightingScratch + 8u * sizeof(float);
		streamStride = lightingStride;
		streamHasColors = 0u;
	}
	// Texture-coordinate streams: the lighting scratch owns them when lighting is on (the
	// backend stages one interleaved span); otherwise use the immediate vertex buffer.
	const void *uv0Stream = 0;
	const void *uv1Stream = 0;
	const void *uv2Stream = 0;
	uint32_t uv0StreamStride = sizeof(ImmediateVertex);
	uint32_t uv1StreamStride = sizeof(ImmediateVertex);
	uint32_t uv2StreamStride = sizeof(ImmediateVertex);
	if (lightingEnabled)
	{
		uv0StreamStride = lightingStride;
		uv1StreamStride = lightingStride;
		uv2StreamStride = lightingStride;
		if (immediateTextureUnits >= 1u) { uv0Stream = lightingScratch + 23u * sizeof(float); }
		if (immediateTextureUnits >= 2u) { uv1Stream = lightingScratch + 25u * sizeof(float); }
		// A third texture unit under lighting is not staged.
	}
	else
	{
		if (immediateTextureUnits >= 1u) { uv0Stream = &vertices[0].m_texCoord[immediateTextureBase][0]; }
		if (immediateTextureUnits >= 2u) { uv1Stream = &vertices[0].m_texCoord[immediateTextureBase + 1u][0]; }
		if (immediateTextureUnits >= 3u) { uv2Stream = &vertices[0].m_texCoord[immediateTextureBase + 2u][0]; }
	}
	const bool lightingDrawOk = drawFfpThroughProgram(expandedMode, 0, expandedCount,
		expandedIndices != 0 ? GL_UNSIGNED_SHORT : 0u, expandedCount, 0, 0,
		expandedIndices, 1, streamHasColors, streamPosition, streamStride, 4, GL_FLOAT,
		streamColor, streamStride, 4, GL_FLOAT, immediateTextureUnits,
		uv0Stream, uv0StreamStride, 2, GL_FLOAT,
		uv1Stream, uv1StreamStride, 2, GL_FLOAT,
		uv2Stream, uv2StreamStride, 2, GL_FLOAT,
		streamNormal, streamStride, 3, GL_FLOAT,
		lightingEnabled ? &lightingStreams : 0);
	if (lightingScratch != 0)
	{
		mem::deallocate(lightingScratch);
	}
	if (lightingDrawOk)
	{
		return;
	}
	fillFfpAttribute(&desc, kFfpAttributePosition, kFfpAttributePosition, 4, GL_FLOAT,
		sizeof(ImmediateVertex), &vertices[0].m_position[0]);
	fillFfpAttribute(&desc, kFfpAttributeColor, kFfpAttributeColor, 4, GL_FLOAT,
		sizeof(ImmediateVertex), &vertices[0].m_color[0]);
	desc.m_flags |= kFfpDrawFlagHasColor;

	m_vertexAttributesDirty = 1;
	if (m_boundProgramHandle != 0)
	{
		m_backend->bindProgram(0);
		m_boundProgramHandle = 0;
	}
	flushTextureBindings();
	applyStateForDraw();
	m_backend->drawFfp(desc);
}

// ---------------------------------------------------------------------------
// GL1 immediate-mode batching
// ---------------------------------------------------------------------------

namespace {

// Maximum vertices in one coalesced immediate FFP draw. The backend stages one interleaved
// client stream per draw in the 2 MiB frame-staging block (lighting immediate draws use a
// 108-byte per-vertex stride, ~885 KiB at 8190 vertices) and non-indexed draws are limited
// to 65535 vertices by the persistent U16 index list. 8192 also matches the ImmediateBuffer
// pool growth step used by the sphere sample (capacity 8192 = 557 KiB). Triangle chunks are
// 8190 so every split point is on a whole-primitive boundary.
const uint32_t kg_immediateBatchMaxVertices = 8192u;

// Only primitive modes whose per-glBegin runs can be concatenated into one vertex list are
// batched. Strips/fans/loops/polygons keep the one-draw-per-glEnd path (their
// connectivity depends on each glBegin/glEnd boundary).
bool isBatchableImmediateMode(uint32_t mode)
{
	return mode == GL_TRIANGLES || mode == GL_QUADS || mode == GL_LINES ||
		mode == GL_POINTS;
}

uint32_t immediatePrimitiveVertices(uint32_t mode)
{
	switch (mode)
	{
	case GL_TRIANGLES: return 3u;
	case GL_QUADS: return 4u;
	case GL_LINES: return 2u;
	case GL_POINTS: return 1u;
	default: return 0u;
	}
}

bool immediateRunIsWholePrimitives(uint32_t mode, uint32_t count)
{
	const uint32_t primitiveVertices = immediatePrimitiveVertices(mode);
	return primitiveVertices != 0u && count != 0u &&
		(count % primitiveVertices) == 0u;
}

uint32_t immediateBatchChunkVertices(uint32_t mode)
{
	return mode == GL_TRIANGLES ? 8190u : kg_immediateBatchMaxVertices;
}

uint32_t immediateBatchFlushThreshold(uint32_t mode)
{
	return immediateBatchChunkVertices(mode);
}

// StateCache blocks that affect FFP/MTE rendering. Clear colour and pixel-store state are
// intentionally excluded: changing them cannot alter an immediate draw, so it must not split
// a batch.
bool immediateRenderStateEqual(const StateCache &a, const StateCache &b)
{
	if (a.getCapabilityMask() != b.getCapabilityMask())
	{
		return false;
	}
	return memcmp(&a.getViewport(), &b.getViewport(), sizeof(ViewportState)) == 0 &&
		memcmp(&a.getScissor(), &b.getScissor(), sizeof(ScissorState)) == 0 &&
		memcmp(&a.getBlend(), &b.getBlend(), sizeof(BlendState)) == 0 &&
		memcmp(&a.getDepth(), &b.getDepth(), sizeof(DepthState)) == 0 &&
		memcmp(&a.getAlphaTest(), &b.getAlphaTest(), sizeof(AlphaTestState)) == 0 &&
		memcmp(&a.getFog(), &b.getFog(), sizeof(FogState)) == 0 &&
		memcmp(&a.getStencil(), &b.getStencil(), sizeof(StencilState)) == 0 &&
		memcmp(&a.getRasterizer(), &b.getRasterizer(), sizeof(RasterizerState)) == 0;
}

// The FFP draw reads only the current projection/modelview/texture matrices, never the
// deeper stack entries, so comparing those three (plus keeping the full stack in the
// snapshot for safe temporary restore) is sufficient to decide whether a batch can extend.
bool immediateMatricesEqual(const MatrixStack &a, const MatrixStack &b)
{
	static const MatrixStack::Mode modes[3] =
	{
		MatrixStack::kModeProjection, MatrixStack::kModeModelView, MatrixStack::kModeTexture
	};
	for (uint32_t i = 0u; i < 3u; i++)
	{
		if (memcmp(&a.getMatrix(modes[i]), &b.getMatrix(modes[i]),
			sizeof(math::Mat4)) != 0)
		{
			return false;
		}
	}
	return true;
}

} // namespace

void Context::captureImmediateBatchState(ImmediateBatchState *out) const
{
	if (out == 0)
	{
		return;
	}
	memset(out, 0, sizeof(*out));
	out->m_state = m_state;
	out->m_matrices = m_matrices;
	memcpy(out->m_clipPlanes, m_clipPlanes, sizeof(m_clipPlanes));
	out->m_activeTextureUnit = m_activeTextureUnit;
	memcpy(out->m_boundTextures, m_boundTextures, sizeof(m_boundTextures));
	memcpy(out->m_boundCubeTextures, m_boundCubeTextures, sizeof(m_boundCubeTextures));
	memcpy(out->m_boundSamplers, m_boundSamplers, sizeof(m_boundSamplers));
	out->m_texEnv = m_texEnv;
	memcpy(out->m_lightAmbient, m_lightAmbient, sizeof(m_lightAmbient));
	memcpy(out->m_lightDiffuse, m_lightDiffuse, sizeof(m_lightDiffuse));
	memcpy(out->m_lightSpecular, m_lightSpecular, sizeof(m_lightSpecular));
	memcpy(out->m_lightPosition, m_lightPosition, sizeof(m_lightPosition));
	memcpy(out->m_lightAttenuation, m_lightAttenuation, sizeof(m_lightAttenuation));
	memcpy(out->m_lightSpotDirection, m_lightSpotDirection, sizeof(m_lightSpotDirection));
	memcpy(out->m_lightSpotExponent, m_lightSpotExponent, sizeof(m_lightSpotExponent));
	memcpy(out->m_lightSpotCutoff, m_lightSpotCutoff, sizeof(m_lightSpotCutoff));
	memcpy(out->m_lightModelAmbient, m_lightModelAmbient, sizeof(m_lightModelAmbient));
	out->m_lightModelLocalViewer = m_lightModelLocalViewer;
	out->m_lightModelTwoSide = m_lightModelTwoSide;
	memcpy(out->m_materialAmbient, m_materialAmbient, sizeof(m_materialAmbient));
	memcpy(out->m_materialDiffuse, m_materialDiffuse, sizeof(m_materialDiffuse));
	memcpy(out->m_materialSpecular, m_materialSpecular, sizeof(m_materialSpecular));
	memcpy(out->m_materialEmission, m_materialEmission, sizeof(m_materialEmission));
	memcpy(out->m_materialShininess, m_materialShininess, sizeof(m_materialShininess));
	out->m_colorMaterialFace = m_colorMaterialFace;
	out->m_colorMaterialMode = m_colorMaterialMode;
	out->m_shadingMode = m_shadingMode;
	out->m_cubeSamplerUnitMask = m_cubeSamplerUnitMask;
	out->m_drawFramebuffer = m_drawFramebuffer;
	out->m_readFramebuffer = m_readFramebuffer;
}

bool Context::immediateBatchStateMatchesCurrent() const
{
	const ImmediateBatchState &saved = m_immediateBatchState;
	if (!immediateRenderStateEqual(saved.m_state, m_state) ||
		!immediateMatricesEqual(saved.m_matrices, m_matrices))
	{
		return false;
	}
	if (memcmp(saved.m_clipPlanes, m_clipPlanes, sizeof(m_clipPlanes)) != 0 ||
		memcmp(saved.m_boundTextures, m_boundTextures, sizeof(m_boundTextures)) != 0 ||
		memcmp(saved.m_boundCubeTextures, m_boundCubeTextures,
			sizeof(m_boundCubeTextures)) != 0 ||
		memcmp(saved.m_boundSamplers, m_boundSamplers, sizeof(m_boundSamplers)) != 0 ||
		memcmp(&saved.m_texEnv, &m_texEnv, sizeof(m_texEnv)) != 0 ||
		memcmp(saved.m_lightAmbient, m_lightAmbient, sizeof(m_lightAmbient)) != 0 ||
		memcmp(saved.m_lightDiffuse, m_lightDiffuse, sizeof(m_lightDiffuse)) != 0 ||
		memcmp(saved.m_lightSpecular, m_lightSpecular, sizeof(m_lightSpecular)) != 0 ||
		memcmp(saved.m_lightPosition, m_lightPosition, sizeof(m_lightPosition)) != 0 ||
		memcmp(saved.m_lightAttenuation, m_lightAttenuation,
			sizeof(m_lightAttenuation)) != 0 ||
		memcmp(saved.m_lightSpotDirection, m_lightSpotDirection,
			sizeof(m_lightSpotDirection)) != 0 ||
		memcmp(saved.m_lightSpotExponent, m_lightSpotExponent,
			sizeof(m_lightSpotExponent)) != 0 ||
		memcmp(saved.m_lightSpotCutoff, m_lightSpotCutoff,
			sizeof(m_lightSpotCutoff)) != 0 ||
		memcmp(saved.m_lightModelAmbient, m_lightModelAmbient,
			sizeof(m_lightModelAmbient)) != 0 ||
		memcmp(saved.m_materialAmbient, m_materialAmbient, sizeof(m_materialAmbient)) != 0 ||
		memcmp(saved.m_materialDiffuse, m_materialDiffuse, sizeof(m_materialDiffuse)) != 0 ||
		memcmp(saved.m_materialSpecular, m_materialSpecular, sizeof(m_materialSpecular)) != 0 ||
		memcmp(saved.m_materialEmission, m_materialEmission,
			sizeof(m_materialEmission)) != 0 ||
		memcmp(saved.m_materialShininess, m_materialShininess,
			sizeof(m_materialShininess)) != 0)
	{
		return false;
	}
	if (saved.m_lightModelLocalViewer != m_lightModelLocalViewer ||
		saved.m_lightModelTwoSide != m_lightModelTwoSide ||
		saved.m_colorMaterialFace != m_colorMaterialFace ||
		saved.m_colorMaterialMode != m_colorMaterialMode ||
		saved.m_shadingMode != m_shadingMode ||
		saved.m_cubeSamplerUnitMask != m_cubeSamplerUnitMask ||
		saved.m_drawFramebuffer != m_drawFramebuffer)
	{
		return false;
	}
	return true;
}

void Context::applyImmediateBatchState(const ImmediateBatchState &state)
{
	m_state = state.m_state;
	// The backend must receive the complete state for this snapshot (it may differ from
	// the live state that was last applied); the dirty-block fast path cannot be trusted.
	m_state.markAllDirty();
	m_matrices = state.m_matrices;
	memcpy(m_clipPlanes, state.m_clipPlanes, sizeof(m_clipPlanes));
	m_activeTextureUnit = state.m_activeTextureUnit;
	memcpy(m_boundTextures, state.m_boundTextures, sizeof(m_boundTextures));
	memcpy(m_boundCubeTextures, state.m_boundCubeTextures, sizeof(m_boundCubeTextures));
	memcpy(m_boundSamplers, state.m_boundSamplers, sizeof(m_boundSamplers));
	m_texEnv = state.m_texEnv;
	memcpy(m_lightAmbient, state.m_lightAmbient, sizeof(m_lightAmbient));
	memcpy(m_lightDiffuse, state.m_lightDiffuse, sizeof(m_lightDiffuse));
	memcpy(m_lightSpecular, state.m_lightSpecular, sizeof(m_lightSpecular));
	memcpy(m_lightPosition, state.m_lightPosition, sizeof(m_lightPosition));
	memcpy(m_lightAttenuation, state.m_lightAttenuation, sizeof(m_lightAttenuation));
	memcpy(m_lightSpotDirection, state.m_lightSpotDirection, sizeof(m_lightSpotDirection));
	memcpy(m_lightSpotExponent, state.m_lightSpotExponent, sizeof(m_lightSpotExponent));
	memcpy(m_lightSpotCutoff, state.m_lightSpotCutoff, sizeof(m_lightSpotCutoff));
	memcpy(m_lightModelAmbient, state.m_lightModelAmbient, sizeof(m_lightModelAmbient));
	m_lightModelLocalViewer = state.m_lightModelLocalViewer;
	m_lightModelTwoSide = state.m_lightModelTwoSide;
	memcpy(m_materialAmbient, state.m_materialAmbient, sizeof(m_materialAmbient));
	memcpy(m_materialDiffuse, state.m_materialDiffuse, sizeof(m_materialDiffuse));
	memcpy(m_materialSpecular, state.m_materialSpecular, sizeof(m_materialSpecular));
	memcpy(m_materialEmission, state.m_materialEmission, sizeof(m_materialEmission));
	memcpy(m_materialShininess, state.m_materialShininess, sizeof(m_materialShininess));
	m_colorMaterialFace = state.m_colorMaterialFace;
	m_colorMaterialMode = state.m_colorMaterialMode;
	m_shadingMode = state.m_shadingMode;
	m_cubeSamplerUnitMask = state.m_cubeSamplerUnitMask;
	// Force texture bindings/params and GL2 program/attributes to be re-established: the
	// batch draw binds its own FFP program and texture set.
	m_textureBindingDirtyMask = 0xFFFFFFFFu;
	m_textureParamDirtyMask = 0xFFFFFFFFu;
	m_boundProgramHandle = 0u;
	m_vertexAttributesDirty = 1u;
	m_drawFramebuffer = state.m_drawFramebuffer;
	m_readFramebuffer = state.m_readFramebuffer;
	if (m_backend != 0)
	{
		uint32_t backendFramebuffer = 0u;
		if (state.m_drawFramebuffer != 0u)
		{
			FramebufferObject *framebuffer = m_framebuffers.get(state.m_drawFramebuffer);
			if (framebuffer != 0)
			{
				ensureFramebufferBackend(framebuffer);
				backendFramebuffer = framebuffer->m_backendHandle;
			}
		}
		m_backend->bindFramebuffer(backendFramebuffer);
	}
}

void Context::resetImmediateBatchState()
{
	m_immediateBatchActive = 0u;
	m_immediateBatchMode = 0u;
	m_immediateBatchPrimitives = 0u;
}

void Context::drawImmediateBatchVertices(const ImmediateVertex *vertices,
	uint32_t vertexCount)
{
	if (vertices == 0 || vertexCount == 0u)
	{
		return;
	}
	const uint32_t mode = m_immediateBatchMode;
	const uint32_t chunkVertices = immediateBatchChunkVertices(mode);
	uint32_t offset = 0u;
	while (offset < vertexCount)
	{
		uint32_t count = vertexCount - offset;
		if (count > chunkVertices)
		{
			count = chunkVertices;
		}
		drawFfpImmediateVertices(vertices + offset, mode, count);
		offset += count;
	}
}

void Context::flushImmediateBatchRange(uint32_t vertexCount, bool resetVertices)
{
	if (m_backend == 0 || vertexCount == 0u || m_immediate.getVertices() == 0)
	{
		if (resetVertices)
		{
			m_immediate.reset();
		}
		resetImmediateBatchState();
		return;
	}
	// If the live GL state changed since the batch started, temporarily restore the batch's
	// snapshot so the coalesced draw is recorded with the state that was current at its
	// glBegin calls (the backend snapshots state per draw record). The live state is
	// captured here and restored afterwards for the next draw.
	ImmediateBatchState liveState;
	captureImmediateBatchState(&liveState);
	bool stateSwapped = false;
	if (m_immediateBatchActive != 0u && !immediateBatchStateMatchesCurrent())
	{
		applyImmediateBatchState(m_immediateBatchState);
		stateSwapped = true;
	}
	const uint32_t mode = m_immediateBatchActive != 0u ? m_immediateBatchMode
		: m_immediate.getMode();
	{
		static uint32_t s_immediateBatchLogs = 0u;
		if (s_immediateBatchLogs < 32u)
		{
			s_immediateBatchLogs++;
			SGXL_LOG_INFO("sgxl: immediate batch flush mode=0x%X primitives=%u vertices=%u "
				"stateSwapped=%u", mode, m_immediateBatchPrimitives, vertexCount,
				stateSwapped ? 1u : 0u);
		}
	}
	const ImmediateVertex *vertices = m_immediate.getVertices();
	if (m_immediateBatchActive != 0u && isBatchableImmediateMode(mode) &&
		immediateRunIsWholePrimitives(mode, vertexCount))
	{
		drawImmediateBatchVertices(vertices, vertexCount);
	}
	else
	{
		drawFfpImmediateVertices(vertices, mode, vertexCount);
	}
	if (stateSwapped)
	{
		applyImmediateBatchState(liveState);
	}
	if (resetVertices)
	{
		m_immediate.reset();
	}
	resetImmediateBatchState();
}

void Context::flushPendingImmediate()
{
	if (m_immediate.isActive())
	{
		// A non-immediate operation between glBegin and glEnd is invalid GL; never flush a
		// half-built primitive.
		return;
	}
	if (m_immediateBatchActive == 0u || m_immediate.getVertexCount() == 0u)
	{
		if (m_immediateBatchActive != 0u)
		{
			resetImmediateBatchState();
		}
		return;
	}
	flushImmediateBatchRange(m_immediate.getVertexCount(), true);
}

ClientArray Context::resolveClientArray(const ClientArray &array) const
{
	// Raw GL1 client arrays may reference a VBO (GL_ARRAY_BUFFER) with a byte offset; FFP
	// draws read CPU data, so resolve the buffer's shadow pointer at draw time. Plain client
	// arrays keep their caller pointer.
	ClientArray resolved = array;
	if (resolved.m_buffer != 0)
	{
		const BufferObject *buffer = m_buffers.get(resolved.m_buffer);
		resolved.m_pointer = (buffer != 0 && buffer->m_shadow != 0)
			? (const void *)(buffer->m_shadow + resolved.m_bufferOffset) : 0;
	}
	return resolved;
}

void Context::drawFfpArrays(uint32_t mode, int32_t first, uint32_t count,
	uint32_t instanceCount)
{
	if (m_backend == 0 || instanceCount == 0)
	{
		return;
	}
	flushPendingImmediate();

	const ClientArrayState &arrays = m_clientArrays;
	ClientArray position = resolveClientArray(arrays.getVertexArray());
	ClientArray color = resolveClientArray(arrays.getColorArray());
	ClientArray normalArray = resolveClientArray(arrays.getNormalArray());
	const uint32_t textureBaseUnit = ffpBaseTextureUnit();
	ClientArray texCoord0 = resolveClientArray(arrays.getTexCoordArray(textureBaseUnit));
	ClientArray texCoord1 = resolveClientArray(arrays.getTexCoordArray(
		textureBaseUnit + 1u <= 2u ? textureBaseUnit + 1u : 0u));
	ClientArray texCoord2 = resolveClientArray(arrays.getTexCoordArray(
		textureBaseUnit + 2u <= 2u ? textureBaseUnit + 2u : 0u));
	if (!position.m_enabled || position.m_pointer == 0)
	{
		return;
	}

	FfpDrawDesc desc;
	fillFfpCommon(&desc);
	desc.m_mode = mode;
	desc.m_first = first;
	desc.m_count = count;
	desc.m_instanceCount = instanceCount;

	const uint32_t positionStride = ClientArrayState::resolveStride(position);
	if (positionStride == 0)
	{
		return;
	}
	const uint8_t *positionData = (const uint8_t *)position.m_pointer
		+ (uint32_t)first * positionStride;

	const bool hasColor = color.m_enabled && color.m_pointer != 0;
	const uint32_t colorStride = hasColor ? ClientArrayState::resolveStride(color) : 0;
	const uint8_t *colorData = hasColor
		? (const uint8_t *)color.m_pointer + (uint32_t)first * colorStride : 0;
	if (hasColor && colorStride == 0)
	{
		return;
	}
	const uint32_t textureUnits = ffpTextureUnitCount();
	const bool hasTexCoord0 = textureUnits >= 1u && texCoord0.m_enabled &&
		texCoord0.m_pointer != 0;
	const uint32_t texCoord0Stride = hasTexCoord0
		? ClientArrayState::resolveStride(texCoord0) : 0;
	const uint8_t *texCoord0Data = hasTexCoord0
		? (const uint8_t *)texCoord0.m_pointer + (uint32_t)first * texCoord0Stride : 0;
	if (hasTexCoord0 && texCoord0Stride == 0)
	{
		return;
	}
	const bool hasTexCoord1 = textureUnits >= 2u && texCoord1.m_enabled &&
		texCoord1.m_pointer != 0;
	const uint32_t texCoord1Stride = hasTexCoord1
		? ClientArrayState::resolveStride(texCoord1) : 0;
	const uint8_t *texCoord1Data = hasTexCoord1
		? (const uint8_t *)texCoord1.m_pointer + (uint32_t)first * texCoord1Stride : 0;
	if (hasTexCoord1 && texCoord1Stride == 0)
	{
		return;
	}
	const bool hasTexCoord2 = textureUnits >= 3u && texCoord2.m_enabled &&
		texCoord2.m_pointer != 0;
	const uint32_t texCoord2Stride = hasTexCoord2
		? ClientArrayState::resolveStride(texCoord2) : 0;
	const uint8_t *texCoord2Data = hasTexCoord2
		? (const uint8_t *)texCoord2.m_pointer + (uint32_t)first * texCoord2Stride : 0;
	if (hasTexCoord2 && texCoord2Stride == 0)
	{
		return;
	}
	// Client-array data pointers are already advanced by first, so the expansion indices
	// are relative to them (first = 0 for the triangle-list call).
	uint32_t expandedCount = count;
	uint32_t expandedMode = mode;
	const void *expandedIndices = 0;
	if (!expandPrimitiveTriangles(mode, count, 0, 0, 0, &expandedCount, &expandedIndices,
		&expandedMode))
	{
		return;
	}
	if (expandedCount == 0u)
	{
		return;
	}
	// GL1 lighting on the client-array path: the renderer stages one interleaved client
	// span, so build the reference-tier lighting stream (object-space position + material
	// constants + object-space normal); the GPU vertex shader does the transform/lighting.
	const bool arraysLighting = m_state.isCapabilityEnabled(kCapabilityLighting);
	if (arraysLighting)
	{
		// Lighting together with up to THREE texture units is supported: their texcoords are
		// copied into the interleaved lighting scratch (the backend stages one client span, so
		// every stream must share the scratch stride). Material constants are uniforms, so the
		// vertex attribute count stays low (6 with three textures).
		if (textureUnits > 3u)
		{
			logFfpDrawBail(__LINE__);
			return;
		}
		if (textureUnits > 0u && !(hasTexCoord0 && texCoord0.m_size == 2u &&
			(texCoord0.m_type == GL_FLOAT || texCoord0.m_type == GL_FIXED)))
		{
			logFfpDrawBail(__LINE__);
			return;
		}
		if (textureUnits > 1u && !(hasTexCoord1 && texCoord1.m_size == 2u &&
			(texCoord1.m_type == GL_FLOAT || texCoord1.m_type == GL_FIXED)))
		{
			logFfpDrawBail(__LINE__);
			return;
		}
		if (textureUnits > 2u && !(hasTexCoord2 && texCoord2.m_size == 2u &&
			(texCoord2.m_type == GL_FLOAT || texCoord2.m_type == GL_FIXED)))
		{
			logFfpDrawBail(__LINE__);
			return;
		}
		const bool positionOk = (position.m_type == GL_FLOAT ||
			position.m_type == GL_FIXED) && position.m_size >= 2u && position.m_size <= 4u;
		if (!positionOk)
		{
			logFfpDrawBail(__LINE__);
			return;
		}
		const bool hasNormalArray = normalArray.m_enabled && normalArray.m_pointer != 0 &&
			(normalArray.m_type == GL_FLOAT || normalArray.m_type == GL_FIXED) &&
			normalArray.m_size == 3u;
		const uint32_t normalStride = hasNormalArray
			? ClientArrayState::resolveStride(normalArray) : 0;
		const uint8_t *normalData = hasNormalArray
			? (const uint8_t *)normalArray.m_pointer + (uint32_t)first * normalStride : 0;
		const uint32_t lightingStride = 116u; // pos4/ambient4/normal3/diffuse4/specular4/emission4/uv0/uv1/uv2
		uint8_t *lightingScratch = (uint8_t *)mem::allocate(count * lightingStride + 16u, 16u);
		if (lightingScratch == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			return;
		}
		for (uint32_t vi = 0; vi < count; vi++)
		{
			uint8_t *vertexDst = lightingScratch + vi * lightingStride;
			float *dst = (float *)vertexDst;
			const uint8_t *srcPos = positionData + (size_t)vi * positionStride;
			if (position.m_type == GL_FIXED)
			{
				// Raw 16.16 words: the vertex template converts them (fixed_mode_pos).
				memcpy(vertexDst, srcPos, position.m_size * sizeof(uint32_t));
			}
			else
			{
				const float *src = (const float *)srcPos;
				dst[0] = src[0];
				dst[1] = position.m_size >= 2u ? src[1] : 0.0f;
				dst[2] = position.m_size >= 3u ? src[2] : 0.0f;
				dst[3] = position.m_size >= 4u ? src[3] : 1.0f;
			}
			memcpy(dst + 4, m_materialAmbient[0], 4u * sizeof(float));
			if (hasNormalArray)
			{
				const uint8_t *nRaw = normalData + (size_t)vi * normalStride;
				if (normalArray.m_type == GL_FIXED)
				{
					memcpy(dst + 8, nRaw, 3u * sizeof(uint32_t));
				}
				else
				{
					const float *n = (const float *)nRaw;
					dst[8] = n[0];
					dst[9] = n[1];
					dst[10] = n[2];
				}
			}
			else
			{
				dst[8] = m_currentFfpNormal[0];
				dst[9] = m_currentFfpNormal[1];
				dst[10] = m_currentFfpNormal[2];
			}
			memcpy(dst + 11, m_materialDiffuse[0], 4u * sizeof(float));
			memcpy(dst + 15, m_materialSpecular[0], 4u * sizeof(float));
			memcpy(dst + 19, m_materialEmission[0], 4u * sizeof(float));
			if (textureUnits > 0u)
			{
				const uint8_t *tcRaw = texCoord0Data + (size_t)vi * texCoord0Stride;
				if (texCoord0.m_type == GL_FIXED)
				{
					memcpy(dst + 23, tcRaw, 2u * sizeof(uint32_t));
				}
				else
				{
					const float *tc = (const float *)tcRaw;
					dst[23] = tc[0];
					dst[24] = tc[1];
				}
			}
			else
			{
				dst[23] = m_currentFfpTexCoord[textureBaseUnit][0];
				dst[24] = m_currentFfpTexCoord[textureBaseUnit][1];
			}
			if (textureUnits > 1u)
			{
				const uint8_t *tc1Raw = texCoord1Data + (size_t)vi * texCoord1Stride;
				if (texCoord1.m_type == GL_FIXED)
				{
					memcpy(dst + 25, tc1Raw, 2u * sizeof(uint32_t));
				}
				else
				{
					const float *tc1 = (const float *)tc1Raw;
					dst[25] = tc1[0];
					dst[26] = tc1[1];
				}
			}
			else
			{
				dst[25] = m_currentFfpTexCoord[textureBaseUnit + 1u <= 2u ? textureBaseUnit + 1u : 0u][0];
				dst[26] = m_currentFfpTexCoord[textureBaseUnit + 1u <= 2u ? textureBaseUnit + 1u : 0u][1];
			}
			if (textureUnits > 2u)
			{
				const uint8_t *tc2Raw = texCoord2Data + (size_t)vi * texCoord2Stride;
				if (texCoord2.m_type == GL_FIXED)
				{
					memcpy(dst + 27, tc2Raw, 2u * sizeof(uint32_t));
				}
				else
				{
					const float *tc2 = (const float *)tc2Raw;
					dst[27] = tc2[0];
					dst[28] = tc2[1];
				}
			}
			else
			{
				dst[27] = m_currentFfpTexCoord[textureBaseUnit + 2u <= 2u ? textureBaseUnit + 2u : 0u][0];
				dst[28] = m_currentFfpTexCoord[textureBaseUnit + 2u <= 2u ? textureBaseUnit + 2u : 0u][1];
			}
		}
		FfpLightingStreams lightingStreams;
		memset(&lightingStreams, 0, sizeof(lightingStreams));
		lightingStreams.m_ambient = lightingScratch + 4u * sizeof(float);
		lightingStreams.m_diffuse = lightingScratch + 11u * sizeof(float);
		lightingStreams.m_specular = lightingScratch + 15u * sizeof(float);
		lightingStreams.m_emission = lightingScratch + 19u * sizeof(float);
		lightingStreams.m_stride = lightingStride;
		const bool drawn = drawFfpThroughProgram(expandedMode, 0, expandedCount,
			expandedIndices != 0 ? GL_UNSIGNED_SHORT : 0u, expandedCount, 0, 0,
			expandedIndices, instanceCount, 0u, lightingScratch, lightingStride,
			position.m_size, position.m_type,
			0, lightingStride, 4, GL_FLOAT, textureUnits,
			textureUnits > 0u ? lightingScratch + 23u * sizeof(float) : 0,
			lightingStride, 2, textureUnits > 0u ? texCoord0.m_type : GL_FLOAT,
			textureUnits > 1u ? lightingScratch + 25u * sizeof(float) : 0,
			lightingStride, 2, textureUnits > 1u ? texCoord1.m_type : GL_FLOAT,
			textureUnits > 2u ? lightingScratch + 27u * sizeof(float) : 0,
			lightingStride, 2, textureUnits > 2u ? texCoord2.m_type : GL_FLOAT,
			lightingScratch + 8u * sizeof(float), lightingStride, 3,
			hasNormalArray ? normalArray.m_type : GL_FLOAT, &lightingStreams);
		mem::deallocate(lightingScratch);
		if (drawn)
		{
			return;
		}
	}
	else if (drawFfpThroughProgram(expandedMode, 0, expandedCount, expandedIndices != 0
		? GL_UNSIGNED_SHORT : 0u, expandedCount, 0, 0, expandedIndices, instanceCount,
		hasColor ? 1u : 0u, positionData, positionStride, position.m_size,
		position.m_type, colorData, colorStride, color.m_size, color.m_type,
		textureUnits, texCoord0Data, texCoord0Stride, texCoord0.m_size,
		texCoord0.m_type, texCoord1Data, texCoord1Stride, texCoord1.m_size,
		texCoord1.m_type, texCoord2Data, texCoord2Stride, texCoord2.m_size,
		texCoord2.m_type, m_currentFfpNormal, 0, 3, GL_FLOAT, 0))
	{
		return;
	}
	fillFfpAttribute(&desc, kFfpAttributePosition, kFfpAttributePosition, position.m_size,
		position.m_type, positionStride, positionData);
	if (hasColor)
	{
		fillFfpAttribute(&desc, kFfpAttributeColor, kFfpAttributeColor, color.m_size,
			color.m_type, colorStride, colorData);
		desc.m_flags |= kFfpDrawFlagHasColor;
	}

	const ClientArray &normal = normalArray;
	if (normal.m_enabled && normal.m_pointer != 0)
	{
		const uint32_t stride = ClientArrayState::resolveStride(normal);
		const uint8_t *data = (const uint8_t *)normal.m_pointer + (uint32_t)first * stride;
		fillFfpAttribute(&desc, kFfpAttributeNormal, kFfpAttributeNormal, 3, normal.m_type,
			stride, data);
		desc.m_flags |= kFfpDrawFlagHasNormal;
	}

	const ClientArray *texCoords[3] = { &texCoord0, &texCoord1, &texCoord2 };
	for (uint32_t unit = 0; unit < 3; unit++)
	{
		const ClientArray &texCoord = *texCoords[unit];
		if (!texCoord.m_enabled || texCoord.m_pointer == 0)
		{
			continue;
		}
		const uint32_t stride = ClientArrayState::resolveStride(texCoord);
		const uint8_t *data = (const uint8_t *)texCoord.m_pointer + (uint32_t)first * stride;
		fillFfpAttribute(&desc, kFfpAttributeTexCoord0 + unit,
			kFfpAttributeTexCoord0 + unit, texCoord.m_size, texCoord.m_type, stride, data);
		desc.m_flags |= kFfpDrawFlagHasTexCoord0 << unit;
	}

	m_vertexAttributesDirty = 1;
	if (m_boundProgramHandle != 0)
	{
		m_backend->bindProgram(0);
		m_boundProgramHandle = 0;
	}
	flushTextureBindings();
	applyStateForDraw();
	m_backend->drawFfp(desc);
}

void Context::drawFfpElements(uint32_t mode, uint32_t count, uint32_t type,
	const void *indices, uint32_t instanceCount)
{
	if (m_backend == 0 || instanceCount == 0)
	{
		return;
	}
	flushPendingImmediate();

	const ClientArrayState &arrays = m_clientArrays;
	ClientArray position = resolveClientArray(arrays.getVertexArray());
	ClientArray color = resolveClientArray(arrays.getColorArray());
	ClientArray normalResolved = resolveClientArray(arrays.getNormalArray());
	const uint32_t textureBaseUnit = ffpBaseTextureUnit();
	ClientArray texCoord0 = resolveClientArray(arrays.getTexCoordArray(textureBaseUnit));
	ClientArray texCoord1 = resolveClientArray(arrays.getTexCoordArray(
		textureBaseUnit + 1u <= 2u ? textureBaseUnit + 1u : 0u));
	ClientArray texCoord2 = resolveClientArray(arrays.getTexCoordArray(
		textureBaseUnit + 2u <= 2u ? textureBaseUnit + 2u : 0u));
	if (!position.m_enabled || position.m_pointer == 0)
	{
		return;
	}

	FfpDrawDesc desc;
	fillFfpCommon(&desc);
	desc.m_mode = mode;
	desc.m_first = 0;
	desc.m_count = count;
	desc.m_indexType = type;
	desc.m_indexCount = count;
	desc.m_instanceCount = instanceCount;

	const uint32_t elementBuffer = currentVertexArrayObject()->m_elementBuffer;
	BufferObject *buffer = m_buffers.get(elementBuffer);
	if (buffer != 0)
	{
		desc.m_indexBuffer = buffer->m_backendHandle;
		if (desc.m_indexBuffer == 0 && buffer->m_shadow != 0)
		{
			desc.m_indices = buffer->m_shadow + (uint32_t)(uintptr_t)indices;
		}
	}
	else
	{
		if (indices == 0)
		{
			setError(GL_INVALID_VALUE);
			return;
		}
		desc.m_indices = indices;
	}

	const uint32_t positionStride = ClientArrayState::resolveStride(position);
	if (positionStride == 0)
	{
		return;
	}
	const bool hasColor = color.m_enabled && color.m_pointer != 0;
	const uint32_t colorStride = hasColor ? ClientArrayState::resolveStride(color) : 0;
	if (hasColor && colorStride == 0)
	{
		return;
	}
	const uint32_t indexOffset = (desc.m_indexBuffer != 0 && desc.m_indices != 0)
		? (uint32_t)(uintptr_t)desc.m_indices : 0;
	const uint32_t textureUnits = ffpTextureUnitCount();
	const bool hasTexCoord0 = textureUnits >= 1u && texCoord0.m_enabled &&
		texCoord0.m_pointer != 0;
	const uint32_t texCoord0Stride = hasTexCoord0
		? ClientArrayState::resolveStride(texCoord0) : 0;
	if (hasTexCoord0 && texCoord0Stride == 0)
	{
		return;
	}
	const bool hasTexCoord1 = textureUnits >= 2u && texCoord1.m_enabled &&
		texCoord1.m_pointer != 0;
	const uint32_t texCoord1Stride = hasTexCoord1
		? ClientArrayState::resolveStride(texCoord1) : 0;
	if (hasTexCoord1 && texCoord1Stride == 0)
	{
		return;
	}
	const bool hasTexCoord2 = textureUnits >= 3u && texCoord2.m_enabled &&
		texCoord2.m_pointer != 0;
	const uint32_t texCoord2Stride = hasTexCoord2
		? ClientArrayState::resolveStride(texCoord2) : 0;
	if (hasTexCoord2 && texCoord2Stride == 0)
	{
		return;
	}
	const void *sourceIndices = desc.m_indices;
	if (buffer != 0 && buffer->m_shadow != 0)
	{
		sourceIndices = buffer->m_shadow + indexOffset;
	}
	uint32_t expandedCount = count;
	uint32_t expandedMode = mode;
	const void *expandedIndices = 0;
	if (!expandPrimitiveTriangles(mode, count, 0, type, sourceIndices, &expandedCount,
		&expandedIndices, &expandedMode))
	{
		return;
	}
	if (expandedCount == 0u)
	{
		return;
	}
	// Plain triangle lists are not expanded (outIndices == 0): the ORIGINAL index data must be
	// passed through, otherwise the draw silently reads the first `count` vertices as if it
	// were glDrawArrays (dropping the caller's indices).
	const bool expandedIndexList = expandedIndices != 0;
	const uint32_t forwardedIndexType = expandedIndexList ? GL_UNSIGNED_SHORT : type;
	const void *forwardedIndices = expandedIndexList ? expandedIndices : sourceIndices;
	const uint32_t forwardedIndexCount = expandedCount;
	const uint32_t forwardedIndexBuffer = expandedIndexList ? 0u : desc.m_indexBuffer;
	const uint32_t forwardedIndexOffset = expandedIndexList ? 0u : indexOffset;
	if (drawFfpThroughProgram(expandedMode, 0, expandedCount, forwardedIndexType,
		forwardedIndexCount, forwardedIndexBuffer, forwardedIndexOffset, forwardedIndices,
		instanceCount, hasColor ? 1u : 0u, position.m_pointer, positionStride,
		position.m_size, position.m_type, hasColor ? color.m_pointer : 0,
		colorStride, color.m_size, color.m_type, textureUnits,
		hasTexCoord0 ? texCoord0.m_pointer : 0, texCoord0Stride, texCoord0.m_size,
		texCoord0.m_type, hasTexCoord1 ? texCoord1.m_pointer : 0, texCoord1Stride,
		texCoord1.m_size, texCoord1.m_type, hasTexCoord2 ? texCoord2.m_pointer : 0,
		texCoord2Stride, texCoord2.m_size, texCoord2.m_type,
		m_currentFfpNormal, 0, 3, GL_FLOAT, 0))
	{
		return;
	}
	fillFfpAttribute(&desc, kFfpAttributePosition, kFfpAttributePosition, position.m_size,
		position.m_type, positionStride, position.m_pointer);
	if (hasColor)
	{
		fillFfpAttribute(&desc, kFfpAttributeColor, kFfpAttributeColor, color.m_size,
			color.m_type, colorStride, color.m_pointer);
		desc.m_flags |= kFfpDrawFlagHasColor;
	}

	const ClientArray &normal = normalResolved;
	if (normal.m_enabled && normal.m_pointer != 0)
	{
		const uint32_t stride = ClientArrayState::resolveStride(normal);
		fillFfpAttribute(&desc, kFfpAttributeNormal, kFfpAttributeNormal, 3, normal.m_type,
			stride, normal.m_pointer);
		desc.m_flags |= kFfpDrawFlagHasNormal;
	}

	const ClientArray *texCoords[3] = { &texCoord0, &texCoord1, &texCoord2 };
	for (uint32_t unit = 0; unit < 3; unit++)
	{
		const ClientArray &texCoord = *texCoords[unit];
		if (!texCoord.m_enabled || texCoord.m_pointer == 0)
		{
			continue;
		}
		const uint32_t stride = ClientArrayState::resolveStride(texCoord);
		fillFfpAttribute(&desc, kFfpAttributeTexCoord0 + unit,
			kFfpAttributeTexCoord0 + unit, texCoord.m_size, texCoord.m_type, stride,
			texCoord.m_pointer);
		desc.m_flags |= kFfpDrawFlagHasTexCoord0 << unit;
	}

	m_vertexAttributesDirty = 1;
	if (m_boundProgramHandle != 0)
	{
		m_backend->bindProgram(0);
		m_boundProgramHandle = 0;
	}
	flushTextureBindings();
	applyStateForDraw();
	m_backend->drawFfp(desc);
}

// ---------------------------------------------------------------------------
// GL1 immediate mode
// ---------------------------------------------------------------------------

static uint32_t s_beginPrimitiveLogs = 0u;

void Context::beginPrimitive(uint32_t mode)
{
	if (s_beginPrimitiveLogs < 6u)
	{
		SGXL_LOG_INFO("sgxl: beginPrimitive mode=0x%X active=%u pool=%u batch=%u",
			mode, (uint32_t)m_immediate.isActive(),
			(uint32_t)m_immediate.getVertexCount(),
			(uint32_t)m_immediateBatchActive);
		s_beginPrimitiveLogs++;
	}
	if (!isPrimitiveMode(mode))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (m_immediate.isActive())
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	// A pending batch can be extended only by another primitive of the same concatenable
	// mode with unchanged draw-relevant state. Otherwise flush it first under its captured
	// state snapshot; a coalesced batch captures that state at its glBegin calls.
	if (m_immediateBatchActive != 0u && m_immediate.getVertexCount() != 0u)
	{
		const bool sameBatchMode = isBatchableImmediateMode(mode) &&
			mode == m_immediateBatchMode;
		if (!sameBatchMode || !immediateBatchStateMatchesCurrent())
		{
			flushPendingImmediate();
		}
	}
	else if (m_immediateBatchActive != 0u)
	{
		resetImmediateBatchState();
	}
	if (!m_immediate.begin(mode))
	{
		setError(GL_OUT_OF_MEMORY);
		return;
	}
	if (m_immediateBatchActive == 0u)
	{
		// First primitive of a new batch: snapshot the draw-relevant state. Per-vertex
		// color/normal/texcoords are captured in the vertex pool as glVertex* runs.
		captureImmediateBatchState(&m_immediateBatchState);
		m_immediateBatchActive = 1u;
		m_immediateBatchMode = mode;
		m_immediateBatchPrimitives = 0u;
	}
}

void Context::endPrimitive()
{
	if (!m_immediate.isActive())
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	logImmediateTrace("endPrimitive", m_immediate.isActive() ? 1u : 0u,
		m_immediate.getVertexCount(), m_immediate.hasOverflowed() ? 1u : 0u);
	const bool overflowed = m_immediate.hasOverflowed();
	const uint32_t mode = m_immediate.getMode();
	const uint32_t primitiveStart = m_immediate.getPrimitiveStart();
	m_immediate.end();
	const uint32_t primitiveCount = m_immediate.getPrimitiveVertexCount();
	if (overflowed)
	{
		setError(GL_OUT_OF_MEMORY);
		// Drop the primitive whose vertices could not be stored, but keep (and flush) the
		// completed prefix so earlier primitives of the batch are not silently lost.
		m_immediate.abortPrimitive();
		if (m_immediate.getVertexCount() != 0u)
		{
			flushImmediateBatchRange(m_immediate.getVertexCount(), true);
		}
		else
		{
			resetImmediateBatchState();
			m_immediate.reset();
		}
		return;
	}
	if (primitiveCount == 0u)
	{
		if (m_immediate.getVertexCount() == 0u)
		{
			// Empty glBegin/glEnd batch: nothing to draw and no snapshot to keep.
			resetImmediateBatchState();
		}
		return;
	}
	const bool batchable = isBatchableImmediateMode(mode) &&
		immediateRunIsWholePrimitives(mode, primitiveCount);
	if (!batchable)
	{
		if (primitiveStart != 0u)
		{
			// Completed prefix of the same mode exists, but this glBegin/glEnd is not a
			// whole number of primitives: flush the prefix under its snapshot, then draw
			// this run standalone with the live state.
			const ImmediateVertex *vertices = m_immediate.getVertices();
			flushImmediateBatchRange(primitiveStart, false);
			drawFfpImmediateVertices(vertices + primitiveStart, mode, primitiveCount);
			m_immediate.reset();
			resetImmediateBatchState();
			return;
		}
		const ImmediateVertex *vertices = m_immediate.getVertices();
		drawFfpImmediateVertices(vertices + primitiveStart, mode, primitiveCount);
		m_immediate.reset();
		resetImmediateBatchState();
		return;
	}
	if (m_immediateBatchActive == 0u)
	{
		// Defensive: a batch normally starts in beginPrimitive.
		captureImmediateBatchState(&m_immediateBatchState);
		m_immediateBatchActive = 1u;
		m_immediateBatchMode = mode;
		m_immediateBatchPrimitives = 0u;
	}
	m_immediateBatchPrimitives++;
	if (m_immediate.getVertexCount() >= immediateBatchFlushThreshold(mode))
	{
		flushImmediateBatchRange(m_immediate.getVertexCount(), true);
	}
}

// ---------------------------------------------------------------------------
// GL1 client arrays
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared validation helpers
// ---------------------------------------------------------------------------

bool Context::validateDrawMode(uint32_t mode) const
{
	if (!isPrimitiveMode(mode))
	{
		const_cast<Context *>(this)->setError(GL_INVALID_ENUM);
		return false;
	}
	return true;
}

uint32_t Context::typeToIndexSize(uint32_t type) const
{
	switch (type)
	{
	case GL_UNSIGNED_BYTE:
		return 1;
	case GL_UNSIGNED_SHORT:
		return 2;
	case GL_UNSIGNED_INT:
		return 4;
	default:
		return 0;
	}
}

} // namespace sgxl
