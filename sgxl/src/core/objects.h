#ifndef SGXL_CORE_OBJECTS_H
#define SGXL_CORE_OBJECTS_H

#include <string.h>

#include "shaders/shader_types.h"
#include "utils/common_types.h"
#include "utils/options.h"

// GL object model and the generation-handle resource tables.
//
// GL names are `uint32_t` values handed to the app. sgxl encodes an index plus a
// generation counter into each name (index in the low 16 bits, generation in the high
// bits) so a stale name kept by the app after glDelete* is detected instead of silently
// aliasing a newly created object. The object structs below are plain data (POD, no
// constructors) and are stored inline in their table, which keeps allocation out of the
// GL call path; large, variable-size payloads (shader source, program reflection,
// uniform data, shader pipeline results) are owned by the object through explicit
// sgxl::mem allocations and released when the object is deleted.

namespace sgxl {

static const uint32_t kMaxVertexAttributes = 16;

// Front-end view of a linked program's reflection. The shader subsystem exposes a much
// richer type set (shaders/shader_types.h: CompiledProgram/ReflectionMetadata); the GL
// front end only needs the GL-visible attribute/uniform table and default uniform
// buffer layout, which are normalized into this compact structure at link time.
struct ReflectedAttribute
{
	char m_name[32];
	uint32_t m_location;
	uint32_t m_componentCount;
	uint32_t m_type;
};

struct ReflectedUniform
{
	char m_name[64];
	int32_t m_location;
	uint32_t m_type;         // GL_FLOAT / GL_FLOAT_VEC4 / GL_FLOAT_MAT4 / ...
	uint32_t m_componentCount;
	uint32_t m_arraySize;
	uint32_t m_offset;       // byte offset inside the default uniform buffer
	uint32_t m_size;         // bytes in the default uniform buffer
	uint32_t m_reserved;
	uint32_t m_isSampler;          // 1 = sampler uniform (GL_INT value = texture unit)
	uint32_t m_samplerTextureIndex; // program texture index this sampler selects
	uint32_t m_stage;              // 0 = vertex stage, 1 = fragment stage
	uint32_t m_samplerCube;        // 1 = samplerCube (GL_SAMPLER_CUBE)
};

static const uint32_t kMaxReflectedAttributes = 16;
static const uint32_t kMaxReflectedUniforms = 64;
static const uint32_t kMaxReflectedUniformBlocks = 8;
static const uint32_t kMaxUniformBlockNameBytes = 64;

// GXP uniform buffer block (category UNIFORM_BUFFER / Cg `BUFFER[n]`, GLSL uniform block).
// m_name is the instance name and m_blockName the type/block name, matching
// glGetUniformBlockIndex which accepts either (VitaGL custom_shaders.c:2839).
struct ReflectedUniformBlock
{
	char m_name[kMaxUniformBlockNameBytes];
	char m_blockName[kMaxUniformBlockNameBytes];
	uint32_t m_bufferIndex; // GXP uniform buffer slot 0..13 (Cg BUFFER[n])
	uint32_t m_sizeBytes;   // GXP arraySize for the aggregate (block size in bytes)
};

struct ProgramReflection
{
	uint32_t m_defaultUniformBufferSize;
	// Fragment-stage uniform offsets are stored relative to this byte offset inside the
	// merged default-UBO shadow (vertex uniforms occupy [0, m_vertexUniformBufferSize)).
	uint32_t m_vertexUniformBufferSize;
	uint32_t m_uniformBufferAlignment;
	uint32_t m_attributeCount;
	uint32_t m_uniformCount;
	ReflectedAttribute m_attributes[kMaxReflectedAttributes];
	ReflectedUniform m_uniforms[kMaxReflectedUniforms];
	uint32_t m_uniformBlockCount;
	ReflectedUniformBlock m_uniformBlocks[kMaxReflectedUniformBlocks];
};

enum ObjectCapacity
{
	// Object table sizes cover realistic app workloads. The backend tables
	// (render_backend.h kg_max*) are sized to match the backend-bound kinds.
	kMaxBufferObjects = 2048,
	kMaxTextureObjects = 2048,
	kMaxShaderObjects = 256,
	kMaxProgramObjects = 256,
	kMaxVertexArrayObjects = 128,
	kMaxFramebufferObjects = 64,
	kMaxRenderbufferObjects = 64,
	kMaxSamplerObjects = 64,
	kMaxQueryObjects = 64
};

enum ShaderObjectStatus
{
	kShaderStatusEmpty = 0,
	kShaderStatusSourceSet,
	kShaderStatusCompiled,
	kShaderStatusFailed
};

enum ProgramObjectStatus
{
	kProgramStatusEmpty = 0,
	kProgramStatusLinked,
	kProgramStatusFailed
};

static const uint32_t kMaxProgramAttributeBindings = 16;
static const uint32_t kProgramInfoLogLength = 1024;
static const uint32_t kShaderInfoLogLength = 1024;
static const uint32_t kUniformTypeUnknown = 0;

// Generic generation-handle resource table. `Name 0` is reserved for "none".
//
// Intentionally no user-declared constructor: the table (and everything containing it)
// stays trivially default-constructible so the sgxl::Library singleton has no static
// constructor/guard cost. The static storage is zero-initialized and reset() is called
// from the library/context lifecycle.
template <typename TObject, uint32_t Capacity>
class ResourceTable
{
public:

	void reset()
	{
		m_freeCount = Capacity;
		m_liveCount = 0;
		m_nextGeneration = 1;
		for (uint32_t i = 0; i < Capacity; i++)
		{
			m_freeList[i] = i;
			m_generations[i] = 1;
			m_inUse[i] = 0;
			memset(&m_objects[i], 0, sizeof(TObject));
		}
	}

	uint32_t create()
	{
		if (m_freeCount == 0)
		{
			return 0;
		}

		m_freeCount--;
		const uint32_t index = m_freeList[m_freeCount];
		m_inUse[index] = 1;
		m_liveCount++;
		memset(&m_objects[index], 0, sizeof(TObject));
		return encodeName(index, m_generations[index]);
	}

	TObject *get(uint32_t name)
	{
		const uint32_t index = indexFromName(name);
		if (index >= Capacity || m_inUse[index] == 0)
		{
			return 0;
		}
		if (generationFromName(name) != m_generations[index])
		{
			return 0;
		}
		return &m_objects[index];
	}

	const TObject *get(uint32_t name) const
	{
		const uint32_t index = indexFromName(name);
		if (index >= Capacity || m_inUse[index] == 0)
		{
			return 0;
		}
		if (generationFromName(name) != m_generations[index])
		{
			return 0;
		}
		return &m_objects[index];
	}

	bool remove(uint32_t name)
	{
		const uint32_t index = indexFromName(name);
		if (index >= Capacity || m_inUse[index] == 0)
		{
			return false;
		}
		if (generationFromName(name) != m_generations[index])
		{
			return false;
		}

		m_inUse[index] = 0;
		m_generations[index]++;
		if (m_generations[index] == 0)
		{
			m_generations[index] = 1;
		}
		m_liveCount--;
		m_freeList[m_freeCount] = index;
		m_freeCount++;
		memset(&m_objects[index], 0, sizeof(TObject));
		return true;
	}

	bool isName(uint32_t name) const
	{
		return get(name) != 0;
	}

	uint32_t getLiveCount() const
	{
		return m_liveCount;
	}

	// Iteration helper for shutdown/context reset: returns the object for a table slot.
	uint32_t getNameAt(uint32_t index) const
	{
		if (index >= Capacity || m_inUse[index] == 0)
		{
			return 0;
		}
		return encodeName(index, m_generations[index]);
	}

	static const uint32_t kg_capacity = Capacity;

private:

	static uint32_t encodeName(uint32_t index, uint32_t generation)
	{
		return (generation << 16) | (index + 1u);
	}

	static uint32_t indexFromName(uint32_t name)
	{
		const uint32_t encodedIndex = name & 0xFFFFu;
		if (encodedIndex == 0)
		{
			return Capacity;
		}
		return encodedIndex - 1u;
	}

	static uint32_t generationFromName(uint32_t name)
	{
		return name >> 16;
	}

	TObject m_objects[Capacity];
	uint32_t m_freeList[Capacity];
	uint32_t m_generations[Capacity];
	uint32_t m_inUse[Capacity];
	uint32_t m_freeCount;
	uint32_t m_liveCount;
	uint32_t m_nextGeneration;
};

// ---------------------------------------------------------------------------
// Buffer object (VBO/EBO/UBO)
// ---------------------------------------------------------------------------

struct BufferObject
{
	uint32_t m_target;        // GL_ARRAY_BUFFER / GL_ELEMENT_ARRAY_BUFFER / ...
	uint32_t m_size;          // bytes
	uint32_t m_usage;         // GL_STATIC_DRAW / ...
	uint32_t m_backendHandle; // IBackend buffer handle
	uint8_t *m_shadow;        // CPU copy (kept because GL exposes map/sub-data)
	uint32_t m_flags;         // bit0 = mapped (glMapBuffer / glMapBufferRange)
	// Mapped range (whole buffer for glMapBuffer). glMapBufferRange maps a subrange; unmap
	// uploads exactly this range and glFlushMappedBufferRange flushes a subrange of it.
	uint32_t m_mapOffset;
	uint32_t m_mapLength;
	uint32_t m_mapAccess;     // GL_MAP_* access bits (0 for glMapBuffer)
};

// ---------------------------------------------------------------------------
// Texture object
// ---------------------------------------------------------------------------

struct TextureObject
{
	uint32_t m_target;        // GL_TEXTURE_2D / GL_TEXTURE_CUBE_MAP
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_levels;
	uint32_t m_internalFormat;
	uint32_t m_format;
	uint32_t m_type;
	uint32_t m_backendHandle;
	uint32_t m_minFilter;
	uint32_t m_magFilter;
	uint32_t m_wrapS;
	uint32_t m_wrapT;
	uint32_t m_lodBias;
	uint32_t m_useMips;
	uint32_t m_flags;
#ifdef SGXL_OPTION_UNPURE_TEXTURES
	// First uploaded level (VitaGL UNPURE_TEXTURES mip_start). -1 until the first upload;
	// subsequent upload levels are shifted by -m_mipStart so that level becomes the base.
	int32_t m_mipStart;
#endif
#ifdef SGXL_OPTION_VGL_COMPAT
	// VitaGL vglTexImageDepthBuffer alias state. An alias texture is a real F32M_R (DF32M)
	// texture whose R channel is refreshed from the depth surface of the source framebuffer
	// (GL framebuffer name; 0 = display) before it can be sampled after leaving that
	// framebuffer. sgxl has no SceGxm texture/pointer interop, so the depth surface is
	// copied through a CPU readback instead of aliasing raw GXM memory
	// (the source depth format is S8D24, not the DF32M texture format VitaGL points at).
	uint32_t m_depthAlias;             // 1 = alias active
	uint32_t m_depthAliasFramebuffer;  // source GL framebuffer name
	uint32_t m_depthAliasWidth;
	uint32_t m_depthAliasHeight;
	uint32_t m_depthAliasDirty;        // 1 = source may have changed since the last refresh
	uint32_t m_depthAliasRefreshed;    // 0 until the first successful refresh (diagnostics)
	// Live GXM texture view (vglGetGxmTexture): stable 16-byte SceGxmTexture control words the
	// app may mutate directly (e.g. sceGxmTextureInitLinear to an AvPlayer YUV frame buffer,
	// filter setters). When the words change from the last applied snapshot the backend
	// sampler descriptor is replaced with these raw words (external address/model intact).
	uint32_t m_gxmViewWords[4];
	uint32_t m_gxmViewMappedWords[4];   // view words with word2 replaced by the mapped GPU VA
	uint32_t m_gxmViewSyncedWords[4];
	uint32_t m_gxmViewActive;          // 1 once vglGetGxmTexture exposed the live view
	// 1 = raw app-mutated GXM words drive the sampler; 2 = external YUV frame was copied into
	// the planar texture arena; 3 = raw GXM words with a sgxlMapMemoryToGpu-mapped GPU address.
	uint32_t m_gxmViewExternal;
#endif
};

// ---------------------------------------------------------------------------
// Shader object
// ---------------------------------------------------------------------------

struct ShaderObject
{
	uint32_t m_stage;     // GL_VERTEX_SHADER / GL_FRAGMENT_SHADER
	uint32_t m_status;    // ShaderObjectStatus
	uint32_t m_language;  // ShaderSourceLanguage (GLSL ES or Cg)
	uint32_t m_length;
	char *m_source;       // sgxl::mem allocation, NUL terminated
#ifdef SGXL_OPTION_VGL_COMPAT
	// Precompiled GXP binary attached via vglShaderGxpBinary (owned; null for source shaders).
	void *m_gxpData;
	uint32_t m_gxpSize;
#endif
	char m_infoLog[kShaderInfoLogLength];
	uint32_t m_refCount;
	uint32_t m_deletePending;
};

// ---------------------------------------------------------------------------
// Program object
// ---------------------------------------------------------------------------

struct ProgramAttributeBinding
{
	char m_name[32];
	uint32_t m_index;
	uint32_t m_bound;
};

#ifdef SGXL_OPTION_GLSL_TEXTURE_SIZE
// Link-time map from a translator-injected hidden textureSize uniform (float2) to the
// sampler uniform whose bound texture dimensions feed it. Offsets are in the program's
// default-UBO shadow; m_samplerTextureIndex is the reflected GXP sampler resource index
// (the same key used by m_samplerUnitOverride).
struct ProgramSizedSamplerBinding
{
	int32_t m_uniformOffset;
	int32_t m_samplerTextureIndex;
	uint32_t m_stage;
};
#endif

struct ProgramObject
{
	uint32_t m_status;          // ProgramObjectStatus
	uint32_t m_vertexShader;    // GL shader name (0 = none)
	uint32_t m_fragmentShader;  // GL shader name (0 = none)
	uint32_t m_backendHandle;   // IBackend program handle
	uint32_t m_attributeCount;
	ProgramAttributeBinding m_attributeBindings[kMaxProgramAttributeBindings];
	ProgramReflection *m_reflection; // sgxl::mem allocation, null until linked
	uint8_t *m_uniformData;          // default uniform buffer shadow
	uint32_t m_uniformDataSize;
	CompiledProgram *m_vertexCompiled;   // owned shader-pipeline result (or null)
	CompiledProgram *m_fragmentCompiled; // owned shader-pipeline result (or null)
#ifdef SGXL_OPTION_VGL_COMPAT
	// Program-owned copies of GXP binaries supplied through vglShaderGxpBinary. Copied at
	// link time so the compiled stages stay valid even if the shader objects are deleted.
	uint8_t *m_gxpVertexData;
	uint32_t m_gxpVertexSize;
	uint8_t *m_gxpFragmentData;
	uint32_t m_gxpFragmentSize;
#endif
	char m_infoLog[kProgramInfoLogLength];
	uint32_t m_uniformsDirty;
	uint32_t m_validateStatus;
	uint32_t m_usesPointCoord;   // fragment shader reads gl_PointCoord
	// Per-program-texture-index override of the GL texture unit selected by a sampler
	// uniform (glUniform1i(sampler, unit)); -1 = identity (program texture index). The two
	// stages have independent resource-index spaces (VTF), so overrides are per stage.
	int32_t m_samplerUnitOverride[16];
	int32_t m_vertexSamplerUnitOverride[16];
	// Byte offset of the translator-injected "vgl_FragCoordFlip" float2 uniform inside
	// m_uniformData (-1 = program does not use gl_FragCoord). Fed automatically per draw.
	int32_t m_fragCoordFlipOffset;
#ifdef SGXL_OPTION_VGL_COMPAT
	// vglBindPackedAttribLocation(): next attribute register index assigned by the packed
	// binding helper (VitaGL assigns packed attributes in binding order).
	uint32_t m_packedAttribNextIndex;
#endif
	// GL uniform-block binding points (glUniformBlockBinding); GL block index -> binding.
	// Initialized to 0 like VitaGL (custom_shaders.c u->bind = 0).
	uint32_t m_uniformBlockBindings[kMaxReflectedUniformBlocks];
#ifdef SGXL_OPTION_GLSL_TEXTURE_SIZE
	uint32_t m_sizedSamplerCount;
	ProgramSizedSamplerBinding m_sizedSamplers[16];
#endif
};

// ---------------------------------------------------------------------------
// Vertex array object / per-attribute state
// ---------------------------------------------------------------------------

struct VertexAttributeState
{
	uint32_t m_enabled;
	uint32_t m_buffer;   // GL buffer name (0 = client memory)
	uint32_t m_size;
	uint32_t m_type;
	uint32_t m_normalized;
	uint32_t m_stride;
	uint32_t m_offset;
	uint32_t m_divisor;
	uint32_t m_usesFixedValue;
	const void *m_clientPointer; // valid when m_buffer == 0
	float m_fixedValue[4];
};

struct VertexArrayObject
{
	uint32_t m_elementBuffer; // GL buffer name bound to GL_ELEMENT_ARRAY_BUFFER
	VertexAttributeState m_attributes[kMaxVertexAttributes];
};

// ---------------------------------------------------------------------------
// Framebuffer / renderbuffer objects
// ---------------------------------------------------------------------------

struct FramebufferObject
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_colorTexture;  // GL texture name
	uint32_t m_depthTexture;  // GL texture name
	uint32_t m_colorRenderbuffer;  // GL renderbuffer name (colour attachment fallback)
	uint32_t m_depthRenderbuffer;  // GL renderbuffer name (depth attachment)
	uint32_t m_backendHandle;
	uint32_t m_hasDepth;
	uint32_t m_hasStencil;
	uint32_t m_dirty;
	// Requested MSAA sample counts (0 = single-sample, 2, or 4) for the colour/depth
	// attachments. glFramebufferTexture2DMultisample / renderbuffer multisample storage set
	// these; the backend FBO is created with the higher attachment count (GXM uses one
	// multisample mode for the whole render target; PBE downscales into the attached
	// pixel-rate colour texture/depth storage).
	uint32_t m_colorSamples;
	uint32_t m_depthSamples;
};

struct RenderbufferObject
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_internalFormat;
	uint32_t m_backendHandle;
	uint32_t m_samples;
	// Hidden 2D texture that backs the renderbuffer (render-to-texture and FBO
	// attachment use the engine's colour-texture surface path).
	uint32_t m_textureName;
};

// ---------------------------------------------------------------------------
// Sampler / query objects
// ---------------------------------------------------------------------------

struct SamplerObject
{
	uint32_t m_minFilter;
	uint32_t m_magFilter;
	uint32_t m_wrapS;
	uint32_t m_wrapT;
	uint32_t m_lodBias;
};

// GL query object. The active-query working state (counter mode, shared-counter
// accumulation, deleted-while-active state) lives in Context's per-target slots; this
// struct holds the GL-visible state that survives EndQuery: the target, result and
// QUERY_RESULT_AVAILABLE flag. A query object is created with result 0 available (GLES3
// initial state); BeginQuery sets the result to 0 and marks it unavailable.
struct QueryObject
{
	uint32_t m_target;          // target passed to the most recent BeginQuery (0 = never begun)
	uint32_t m_active;          // 1 between BeginQuery and EndQuery
	uint32_t m_type;            // query::QueryTargetClass (0 = never begun)
	uint32_t m_ended;           // 1 after EndQuery
	uint32_t m_available;       // GL_QUERY_RESULT_AVAILABLE (1 initially / after completion)
	uint32_t m_result;          // query result (reset to 0 by BeginQuery)
	uint32_t m_counterIndex;    // SGX visibility counter index (0 = none / non-occlusion)
	uint32_t m_reserved;
};

} // namespace sgxl

#endif // SGXL_CORE_OBJECTS_H
