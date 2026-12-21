#ifndef SGXL_BACKEND_BACKEND_API_H
#define SGXL_BACKEND_BACKEND_API_H

#include "core/state.h"
#include "sgxl/types.h"
#include "utils/common_types.h"
#include "utils/options.h"

// sgxl::IBackend - the abstract contract between the GL front end (src/core, src/api)
// and the driver backend (src/backend).
//
// This header is deliberately driver-detail-free: no PVRSRV/SGX/GXM types appear here.
// Handles are opaque uint32_t values (0 == "none"); the backend maps them to its own
// objects. Enumerations and literal values that describe GL state are the public
// GL_* values so the front end does not have to translate them twice; the backend
// owns the mapping to hardware state.
//
// Ownership and lifetime rules
// ----------------------------
// * The singleton sgxl::Library owns exactly one IBackend. The backend is installed
//   with Library::setBackend() (or left as the built-in sgxl::NullBackend) and is
//   destroyed after the GL front end has shut down.
// * All calls are made on the GL/command thread in submission order, except
//   waitVblank()/present(), which the backend may route to its own display thread.
//   No front-end object is touched by the backend after it returns from a call.
// * Handles returned by create*() stay valid until the matching destroy*() call. The
//   front end guarantees destroy*() is never called while a handle is referenced by
//   a later pending call. NullBackend ignores them.
// * Every pointer passed into the backend is only valid for the duration of that
//   call; the backend must copy whatever it needs to keep.
// * The backend must never call back into the GL front end.
// * A backend that has no GPU (NullBackend) returns true from initialize() and
//   silently accepts all resource/state/draw calls so the front end remains fully
//   usable for GL semantics testing without hardware.
//
// This interface is intentionally small and close to GL: the backend owns the
// SGX-specific translation (command stream, PDS state, USSE images), and the program
// layer plugs in behind createProgram()/draw().

namespace sgxl {

// ---------------------------------------------------------------------------
// Backend capabilities / configuration
// ---------------------------------------------------------------------------

struct BackendConfig
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_bufferCount;
	uint32_t m_msaaMode;
	uint32_t m_flags;
	// GPU heap configuration (SgxlOptions.*_heap_size / *_heap_auto_extend): 0 bytes =
	// documented default; auto-extend 0 = default, 1 = enabled.
	uint32_t m_arenaHeapBytes;
	uint32_t m_arenaHeapAutoExtend;
	uint32_t m_arenaHeapSpillover;  // 0/1 extension spillover CDRAM -> USER_NC -> PHYCONT
	uint32_t m_depthHeapBytes;      // shared display + FBO depth heap (0 = default)
	uint32_t m_depthHeapAutoExtend; // 0/1 (default in SgxlOptions: enabled)
	uint32_t m_depthHeapSpillover;  // 0/1 extension spillover CDRAM -> USER_NC -> PHYCONT
	uint32_t m_textureHeapBytes;      // initial texture heap bytes (0 = default 16 MiB)
	uint32_t m_textureHeapAutoExtend;
	uint32_t m_textureHeapSpillover;  // 0/1 extension spillover CDRAM -> USER_NC -> PHYCONT
	// Global per-memblock-type spillover thresholds in bytes (0 = no threshold).
	uint32_t m_userNcSpilloverThreshold;
	uint32_t m_cdramSpilloverThreshold;
	uint32_t m_phycontSpilloverThreshold;
	// Fine-grain staging sizes (SgxlOptions; 0 = default): per-frame client vertex/index
	// staging, texture upload/PTLA staging and per-draw PDS/state staging.
	uint32_t m_frameStagingBytes;
	uint32_t m_uploadStagingBytes;
	uint32_t m_pdsStagingBytes;
};

struct BackendCaps
{
	uint32_t m_maxTextureSize;
	uint32_t m_maxRenderTargetSize;
	uint32_t m_maxVertexAttributes;
	uint32_t m_maxTextureUnits;
	uint32_t m_maxVertexTextureUnits;
	uint32_t m_maxVertexUniformVectors;
	uint32_t m_maxFragmentUniformVectors;
	uint32_t m_uniformBufferAlignment;
	uint32_t m_supportsNpotTextures;
	uint32_t m_supportsDepthStencil;
	uint32_t m_supportsInstancing;
	uint32_t m_flags;
};

// ---------------------------------------------------------------------------
// Resource descriptions
// ---------------------------------------------------------------------------

struct BufferDesc
{
	uint32_t m_target;      // GL_ARRAY_BUFFER / GL_ELEMENT_ARRAY_BUFFER / GL_UNIFORM_BUFFER
	uint32_t m_size;        // bytes
	uint32_t m_usage;       // GL_STATIC_DRAW / GL_DYNAMIC_DRAW / GL_STREAM_DRAW
};

struct TextureDesc
{
	uint32_t m_target;      // GL_TEXTURE_2D / GL_TEXTURE_CUBE_MAP
	uint32_t m_format;      // GL_RGBA / GL_RGB / ... (source format of level 0)
	uint32_t m_internalFormat; // GL_RGBA8 / GL_RGBA / ... (as passed by the app)
	uint32_t m_type;        // GL_UNSIGNED_BYTE / GL_FLOAT / ...
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_levels;
	uint32_t m_flags;
	// Paletted textures (backend-internal, filled in by the backend before descriptor encoding):
	// 64-byte aligned palette device address embedded in control word 3.
	uint32_t m_paletteAddress;
};

struct TextureInfo
{
	GpuAddress m_deviceAddress; // texture arena device address (A8B8G8R8)
	uint32_t m_sizeBytes;
	uint32_t m_pitchBytes;
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_format;          // backend format (A8B8G8R8)
	uint32_t m_controlWords[4]; // gxm-style texture control words
	uint32_t m_dirty;           // 1 = CPU pixels uploaded but not yet submitted
};

struct TextureDescOut
{
	SgxlTextureDesc m_desc; // 4 hardware control words (VitaGL vglGetGxmTexture view)
};

struct TextureUploadDesc
{
	uint32_t m_level;
	// Compressed uploads: exact byte size of the source image (0 for uncompressed uploads).
	uint32_t m_imageSize;
	// Cube-map face index (0=+X .. 5=-Z); ignored for 2D textures.
	uint32_t m_face;
	int32_t m_xoffset;
	int32_t m_yoffset;
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_format;
	uint32_t m_type;
	const void *m_data;
	uint32_t m_dataSize;
};

struct TextureParameters
{
	uint32_t m_minFilter;
	uint32_t m_magFilter;
	uint32_t m_wrapS;
	uint32_t m_wrapT;
	uint32_t m_mipFilter;   // 0 = none
	uint32_t m_useMips;
	uint32_t m_lodBias;
	uint32_t m_maxAniso;
};

// A linked GL program as handed to the backend. The shader binaries are the GXP blobs
// produced by the shader pipeline; a null blob means "pipeline unavailable" and
// the backend may create a placeholder program.
struct ProgramDesc
{
	const void *m_vertexBinary;
	uint32_t m_vertexBinarySize;
	const void *m_fragmentBinary;
	uint32_t m_fragmentBinarySize;
	const char *m_debugName;
	uint32_t m_flags;
	// Byte offset of the fragment stage's default uniform buffer inside the merged uniform
	// block uploaded with setUniformData (0 when the program only has vertex uniforms).
	uint32_t m_fragmentUniformOffset;
};

// Per-draw vertex attribute binding. The front end resolves GL attribute locations to
// program attribute registers before filling this (see ProgramAttributeInfo).
struct VertexAttributeDesc
{
	uint32_t m_registerIndex; // program attribute register/`location`
	uint32_t m_buffer;        // backend buffer handle, 0 = client/CPU memory
	uint32_t m_size;          // components
	uint32_t m_type;          // GL_FLOAT, GL_UNSIGNED_BYTE, ...
	uint32_t m_normalized;
	uint32_t m_stride;
	uint32_t m_offset;
	uint32_t m_divisor;
	const void *m_clientPointer; // only when m_buffer == 0
	// Constant generic attribute (disabled GL array): the backend materialises these
	// values per vertex in the single staged vertex stream (GL default 0,0,0,1 or the
	// last glVertexAttrib4f value).
	uint32_t m_hasFixedValue;
	float m_fixedValue[4];
	// 1 = GL2/GLSL GL_FIXED attribute: use the PVR PDS unpack model (the shader receives
	// plain floats; GL2 does not inject the psp2cgc bit_cast conversion).
	uint32_t m_fixedPvr;
};

struct DrawDesc
{
	uint32_t m_mode;          // GL_TRIANGLES / GL_TRIANGLE_STRIP / ...
	// GL_OES_point_sprite: draw the GL_POINTS with PVR's sprite rasterisation object type
	// (SPRITE01UV) instead of the plain point object type (SPRITEUV), which makes the
	// hardware generate SPRITECOORD per-point UVs for the fragment program.
	uint32_t m_pointSprite;
	// GL1 GL_OES_point_sprite draws use the POINT_10UV ISP convention (V=0 at the bottom of
	// the point); GL2 gl_PointCoord draws use POINT_01UV (V=0 at the top, GLSL ES origin).
	uint32_t m_pointSpriteUv10;
	// Program texture index -> GL texture unit remap (glUniform1i on sampler uniforms).
	// Only consulted when m_textureUnitRemapValid != 0; entries default to identity.
	// Fragment and vertex samplers have independent resource-index spaces (VTF).
	uint32_t m_textureUnitRemap[16];
	uint32_t m_textureUnitRemapValid;
	uint32_t m_vertexTextureUnitRemap[16];
	uint32_t m_vertexTextureUnitRemapValid;
	int32_t m_first;
	uint32_t m_count;
	// Blend state snapshot at draw time (front end fills it): enabled, equation RGB,
	// equation alpha, src RGB, dst RGB, src alpha, dst alpha, colour mask. Becomes the
	// fragment-variant blend descriptor so the generated USSE blend code matches GL.
	uint32_t m_blendState[8];
	// GL scissor snapshot: enabled, x, y, width, height (GL window coords, y up from the
	// bottom). Mapped to the MTE region clip (32-pixel tile units, OUTSIDE mode) so the TA
	// clips geometry per state group, exactly like gxm's sceGxmSetRegionClip.
	uint32_t m_scissorState[5];
	// GL viewport snapshot: [0]=valid, [1..4]=x, y, width, height as int32 bit patterns in GL
	// window coordinates (y up from the bottom). Mapped to the MTE viewport transform
	// (xOffset/xScale/yOffset/yScale) per state group, exactly like gxm's sceGxmSetViewport.
	uint32_t m_viewportState[5];
	// GL depth state snapshot: test enabled, write enabled, GL depth-func enum, depth-range
	// near/far as float bits. Mapped to the MTE front/back ISP depth bits and the MTE viewport
	// z scale/offset words per state group.
	uint32_t m_depthState[5];
	// GL stencil snapshot: [0]=enabled; front face [1]=func, [2]=ref, [3]=compareMask,
	// [4]=writeMask, [5]=opFail, [6]=opDepthFail, [7]=opPass; back face in [8..14] with the
	// same order; [15]=two-sided (front != back).
	uint32_t m_stencilState[16];
	// GL polygon offset snapshot: [0]=GL_POLYGON_OFFSET_FILL enabled, [1]=factor float bits,
	// [2]=units float bits. Mapped to the MTE front/back ISP word B depth-bias fields (PVR
	// GLES2 validate.c:3633-3653: DBIASUNITS bits [20:16], DBIASFACTOR bits [25:21]).
	uint32_t m_polygonOffsetState[3];
	// GL1 glPolygonMode snapshot (GL_FILL / GL_LINE / GL_POINT). For triangle primitives this
	// selects GXM's TRIANGLE_FILL / TRIANGLE_LINE / TRIANGLE_POINT ISP object type; line/point
	// primitives ignore it.
	uint32_t m_polygonMode;
	// GL line width snapshot (glLineWidth); mapped to ISP control word A PLWIDTH bits
	// [31:28] = (quantized width - 1) << 28 (gxm sceGxmSetFrontPointLineWidth).
	float m_lineWidth;
	uint32_t m_indexType;     // 0 = glDrawArrays, else GL_UNSIGNED_SHORT / GL_UNSIGNED_INT
	uint32_t m_indexBuffer;   // backend buffer handle or 0
	uint32_t m_indexOffset;   // byte offset into m_indexBuffer
	const void *m_indices;    // client index pointer when m_indexBuffer == 0
	uint32_t m_instanceCount;
	int32_t m_baseVertex;
	// Device addresses of the GL uniform buffer bound at each GXP uniform-buffer slot
	// (GL_UNIFORM_BUFFER bindings mapped through the program's uniform blocks): entry
	// [bufferIndex] = buffer device address + range offset, 0 = unbound. Used to patch the
	// GXP DMA block entries for explicit Cg BUFFER[n]/GLSL uniform blocks.
	uint32_t m_uniformBufferAddresses[16];
	// 1 = this draw is an internal glClear triangle, which GL does not count as a drawing
	// command for occlusion queries. The backend records it with query counting disabled.
	uint32_t m_queryExclude;
};

struct ClearDesc
{
	uint32_t m_mask;          // GL_COLOR_BUFFER_BIT / GL_DEPTH_BUFFER_BIT / GL_STENCIL_BUFFER_BIT
	float m_color[4];
	float m_depth;
	int32_t m_stencil;
};

struct FramebufferDesc
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_colorTexture;  // backend texture handle or 0
	uint32_t m_depthTexture;  // backend texture handle or 0
	uint32_t m_hasDepth;
	uint32_t m_hasStencil;
	uint32_t m_flags;
	// SceGxmMultisampleMode for this framebuffer (0 none, 1 2x, 2 4x). Color/depth
	// attachments are resolved/downscaled on store; see GL_EXT_multisampled_render_to_texture.
	uint32_t m_msaaMode;
};

// ---------------------------------------------------------------------------
// Fixed-function (GL1) draw descriptor
// ---------------------------------------------------------------------------
//
// The GL1 front end collects immediate-mode/client-array data into this descriptor and
// hands it to the backend. Selecting/generating the FFP shader program is the FFP
// layer's job (the backend may forward the descriptor to the FFP layer). Attribute data
// pointers are CPU-visible and only valid for the duration of drawFfp().
//
// Attribute indices (m_arrayIndex) use the GL1 client-array numbering defined here:
enum FfpAttribute
{
	kFfpAttributePosition = 0, // glVertexPointer
	kFfpAttributeColor,        // glColorPointer
	kFfpAttributeNormal,       // glNormalPointer
	kFfpAttributeTexCoord0,    // glTexCoordPointer (client active texture unit 0)
	kFfpAttributeTexCoord1,
	kFfpAttributeTexCoord2,
	kFfpAttributeCount
};

struct FfpAttributeDesc
{
	uint32_t m_arrayIndex;   // FfpAttribute
	uint32_t m_size;         // components (1..4)
	uint32_t m_type;         // GL_FLOAT / GL_SHORT / GL_UNSIGNED_BYTE ...
	uint32_t m_normalized;
	uint32_t m_stride;       // bytes
	uint32_t m_buffer;       // backend buffer handle, 0 = client/CPU memory
	const void *m_data;      // base pointer (already offset for `first`)
};

struct FfpDrawDesc
{
	uint32_t m_mode;         // GL_TRIANGLES / GL_TRIANGLE_STRIP / ...
	int32_t m_first;
	uint32_t m_count;        // vertex count
	uint32_t m_indexType;    // 0 = arrays, else GL_UNSIGNED_SHORT / GL_UNSIGNED_BYTE / GL_UNSIGNED_INT
	uint32_t m_indexCount;
	uint32_t m_indexBuffer;  // backend buffer handle, 0 = client indices
	const void *m_indices;
	uint32_t m_attributeCount;
	FfpAttributeDesc m_attributes[kFfpAttributeCount];
	float m_modelViewProjection[16]; // column-major (GL layout), MVP for the draw
	float m_textureMatrix[16];       // column-major, texture unit 0
	// GL1 current values. When the corresponding FfpDrawFlag is clear no array is
	// supplied for that attribute and the backend must use these constants for all
	// vertices (GL fixed-function "current colour/normal/texcoord" semantics).
	float m_currentColor[4];
	float m_currentNormal[3];
	float m_currentTexCoord[2];      // texture unit 0
	uint32_t m_shadingMode;          // GL_SMOOTH / GL_FLAT
	uint32_t m_flags;        // FfpDrawFlag bits
	uint32_t m_textureUnitCount;    // enabled FFP texture units (0..3)
	uint32_t m_instanceCount;       // 0/1 = regular draw
	uint32_t m_polygonMode;         // GL_FILL / GL_LINE / GL_POINT (GL1 glPolygonMode)
	uint32_t m_reserved;
};

enum FfpDrawFlag
{
	kFfpDrawFlagImmediate = 1u << 0, // data came from the glBegin/glEnd immediate buffer
	kFfpDrawFlagHasColor = 1u << 1,
	kFfpDrawFlagHasNormal = 1u << 2,
	kFfpDrawFlagHasTexCoord0 = 1u << 3,
	kFfpDrawFlagHasTexCoord1 = 1u << 4,
	kFfpDrawFlagHasTexCoord2 = 1u << 5
};

// ---------------------------------------------------------------------------
// IBackend
// ---------------------------------------------------------------------------

// CPU readback request for glReadPixels. The backend reads the last presented
// frame (display front buffer after the flip; before the first flip the current back
// buffer), converts A8B8G8R8 -> RGBA8 and writes GL bottom-up rows.
struct ReadPixelsDesc
{
	int32_t m_x;
	int32_t m_y;              // GL lower-left window coordinates
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_format;        // GL_RGBA / GL_RGB / GL_BGRA for colour readback; depth/stencil
	                          // formats are routed to the dedicated backend methods
	uint32_t m_type;          // GL_UNSIGNED_BYTE (colour), or depth/stencil type
	uint32_t m_packAlignment; // 1/2/4/8, destination row padding
	uint32_t m_rowLength;     // bytes per destination row incl. padding (0 = width*4)
	void *m_pixels;           // CPU destination; row 0 = lower-left GL row
};

// Memory reporting for vglMemFree/vglMemTotal and GL_NVX_gpu_memory_info.
struct MemoryStatsPOD
{
	uint32_t m_textureHeapTotal;   // committed bytes of sgxl_texture_heap (VRAM pool)
	uint32_t m_textureHeapFree;    // free bytes inside sgxl_texture_heap
	uint32_t m_memblockBytes[4];   // per-memblock-type bytes (index 1/2/3)
};

// Lightweight frame-time counters for performance work (sgxlDebugGetFrameStats).
// All times are microseconds of process time; counters are cumulative since the previous
// query and are reset by the query.
struct FrameStatsPOD
{
	uint32_t m_frameCount;
	uint32_t m_drawCalls;
	uint32_t m_kicks;
	uint32_t m_presents;
	uint64_t m_cpuSubmitUs;
	uint64_t m_gpuWaitUs;
	uint64_t m_bundleUs;      // frame program-bundle build (PDS/USSE/background emission)
	uint64_t m_beginFrameUs;  // backend beginFrame (heap/staging reset + render target refresh)
	uint64_t m_endFrameUs;    // backend endFrame (input assembly + bundle build + kick submit)
	uint64_t m_presentUs;     // backend present (deferred scene + GPU completion wait)
	uint64_t m_submitWaitUs;  // sum of per-frame submit/prepare waits (endFrame path)
	uint64_t m_queueWaitUs;   // CPU time blocked on display queue backpressure (main thread)
	uint64_t m_displayBusyUs; // display queue thread time waiting GPU + flipping
};

class IBackend
{
public:

	virtual ~IBackend()
	{
	}

	// -- lifecycle -------------------------------------------------------
	virtual bool initialize(const BackendConfig &config) = 0;
	virtual void shutdown() = 0;
	virtual bool isInitialized() const = 0;
	virtual const BackendCaps &getCaps() const = 0;

	// -- frame / presentation -------------------------------------------
	virtual void beginFrame() = 0;
	virtual void endFrame() = 0;
	// Submits the recorded frame content as its own complete kick and resets the
	// per-frame draw records WITHOUT presenting (used e.g. to flush the glClear
	// full-screen triangle as one kick before the user draws are recorded). The default
	// is a no-op so NullBackend and backends that do not batch per kick stay valid.
	virtual void flushFrame() {}
	// A full-surface colour clear was submitted for this frame; subsequently recorded
	// kicks can skip the hardware background object (no prior content to preserve).
	virtual void markSurfaceCleared() {}
	// The front end calls this when the frame's clear includes GL_DEPTH_BUFFER_BIT: the
	// external ZLS depth surface then skips its depth load for this scene (the clear triangle
	// initialises the whole depth buffer), matching PVR's fullscreen-clear optimisation.
	virtual void markDepthCleared() {}
	// Depth clear value (glClearDepth) and an explicit force-store request (depth readback /
	// depth-texture alias) used by the automatic lazy-ZLS policy.
	virtual void setDepthClearValue(float value) { (void)value; }
	virtual void setDepthStoreRequired(bool required) { (void)required; }
	// The front end calls this when the frame's clear includes GL_STENCIL_BUFFER_BIT: the
	// backend skips the external stencil plane's forced load so tiles initialise from the ISP
	// background stencil value (0).
	// The front end requests a stencil clear to `value` (GL clear stencil, masked to 8 bits);
	// the backend applies it through the kick's ISP background stencil value.
	virtual void markStencilCleared(uint32_t value, bool scissored) { (void)value; (void)scissored; }
	virtual bool present() = 0;
	// Optional performance counters (default: zeros; RenderBackend implements them).
	virtual void getFrameStats(FrameStatsPOD *outStats)
	{
		(void)outStats;
	}
	// Memory reporting; returns zeroed stats when unavailable.
	virtual void getMemoryStats(MemoryStatsPOD *outStats)
	{
		if (outStats != 0)
		{
			outStats->m_textureHeapTotal = 0u;
			outStats->m_textureHeapFree = 0u;
			for (uint32_t i = 0; i < 4u; i++) { outStats->m_memblockBytes[i] = 0u; }
		}
	}
	// Runtime display-mode switch (vglSwapResolution compatibility): the backend
	// reallocates the display surfaces, the main render target and the display depth surface.
	// Default false keeps non-texturing backends valid.
	virtual bool resizeDisplay(uint32_t width, uint32_t height)
	{
		(void)width;
		(void)height;
		return false;
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	// VitaGL vglSetDisplayCallback compatibility: callback invoked per presented frame with
	// the CPU address of the next display buffer (default: unsupported no-op).
	virtual void setDisplayCallback(void (*callback)(void *framebuffer)) { (void)callback; }
#endif
	// Debug: fill every display buffer with a known 0xAARRGGBB colour.
	virtual void debugFillDisplayBuffers(uint32_t argb) { (void)argb; }

	virtual bool waitVblank(uint32_t count) = 0;

	// -- buffers ---------------------------------------------------------
	virtual Handle createBuffer(const BufferDesc &desc, const void *initialData,
		uint32_t initialDataSize) = 0;
	virtual void destroyBuffer(Handle buffer) = 0;
	virtual bool updateBuffer(Handle buffer, uint32_t offset, uint32_t size,
		const void *data) = 0;
	virtual void *mapBuffer(Handle buffer, uint32_t offset, uint32_t size,
		bool forWriting) = 0;
	virtual void unmapBuffer(Handle buffer) = 0;
	// GPU device address backing a buffer (for explicit uniform blocks / UBO DMA).
	virtual bool getBufferDeviceAddress(Handle buffer, uint32_t *outAddress)
	{
		(void)buffer; (void)outAddress; return false;
	}

	// -- textures --------------------------------------------------------
	virtual Handle createTexture(const TextureDesc &desc) = 0;
	virtual void destroyTexture(Handle texture) = 0;
	virtual bool updateTexture(Handle texture, const TextureUploadDesc &upload) = 0;
	// Paletted textures: uploads the 32-bit hardware palette entries (16 for P4, 256 for P8).
	// Default false keeps non-texturing backends valid.
	virtual bool updateTexturePalette(Handle texture, const uint32_t *paletteWords,
		uint32_t paletteCount)
	{
		(void)texture;
		(void)paletteWords;
		(void)paletteCount;
		return false;
	}
	virtual void getTextureDesc(Handle texture, TextureDescOut *outDesc) = 0;

#ifdef SGXL_OPTION_VGL_COMPAT
	// VitaGL compatibility accessors (vglGetTextureDataPointer / vglGetTexPaletteDataPointer):
	// return the CPU mapping of the backend-owned texture data and (for paletted textures) the
	// palette, when the backend keeps them in a CPU-mapped arena. Default: not available.
	virtual bool getTextureCpuPointer(Handle texture, void **outData, uint32_t *outPitchBytes)
	{
		(void)texture;
		(void)outData;
		(void)outPitchBytes;
		return false;
	}
	virtual bool getTexturePaletteCpuPointer(Handle texture, void **outPalette,
		uint32_t *outEntryCount)
	{
		(void)texture;
		(void)outPalette;
		(void)outEntryCount;
		return false;
	}
#endif
	// Frame-builder accessor: arena device address + gxm control words for a texture.
	// Default false keeps non-texturing backends valid.
	virtual bool getTextureInfo(Handle texture, TextureInfo *outInfo)
	{
		(void)texture;
		(void)outInfo;
		return false;
	}
	virtual bool generateMipmaps(Handle texture) = 0;

	// -- programs --------------------------------------------------------
	virtual Handle createProgram(const ProgramDesc &desc) = 0;
	virtual void destroyProgram(Handle program) = 0;

	// -- render targets / framebuffers ----------------------------------
	// handle 0 (kInvalidHandle semantics: 0) binds the default display target.
	virtual void bindFramebuffer(Handle framebuffer) = 0;
	virtual Handle createFramebuffer(const FramebufferDesc &desc) = 0;
	virtual void destroyFramebuffer(Handle framebuffer) = 0;

	// -- state / bindings ------------------------------------------------
	// Applies the GL state blocks that changed since the last call. The front end
	// passes the whole StateCache; the backend may diff it or emit unconditionally.
	virtual void applyState(const StateCache &state) = 0;
	virtual void bindProgram(Handle program) = 0;
	virtual void bindTexture(uint32_t unit, Handle texture,
		const TextureParameters &params) = 0;
#ifdef SGXL_OPTION_VGL_COMPAT
	// Live SceGxmTexture interop: replace a texture's raw hardware descriptor words (used by
	// vglGetGxmTexture when the app mutates the returned view, e.g. sceGxmTextureInitLinear
	// pointing at an external YUV frame buffer). Default no-op.
	virtual void setTextureControlWords(Handle texture, const uint32_t words[4])
	{
		(void)texture;
		(void)words;
	}
#endif
#ifdef SGXL_OPTION_VGL_COMPAT
	// Translate a CPU address that was mapped with sgxlMapMemoryToGpu() to its GPU address.
	// Returns false when the range is not mapped (caller falls back to a CPU copy path).
	virtual bool translateTextureAddress(uint32_t cpuAddress, uint32_t *outGpuAddress)
	{
		(void)cpuAddress;
		(void)outGpuAddress;
		return false;
	}
#endif // SGXL_OPTION_VGL_COMPAT
	// The draw path reports the texture bound to a sampler unit. The backend keeps
	// the handles for the pending program group and resolves them to arena device
	// addresses/control words when the frame bundle is built. Default no-op.
	virtual void setTextureUnit(uint32_t unit, Handle texture)
	{
		(void)unit;
		(void)texture;
	}
	virtual void setVertexAttributes(const VertexAttributeDesc *attributes,
		uint32_t count) = 0;
	// Writes the program's default uniform buffer (whole block; the program layer defines the layout).
	virtual bool setUniformData(Handle program, const void *data, uint32_t size) = 0;

	// -- rendering -------------------------------------------------------
	virtual void clear(const ClearDesc &desc) = 0;

	// Optional CPU-side colour clear of the current back buffer. Used only by the
	// scene-budget fallback (a frame that would need more scenes than the RT
	// dataset supports), never in the normal fast path. Returns false if unsupported.
	// Colour-clear bookkeeping: setPendingClearColour records the GL clear colour; the FFP
	// clear path calls markLastDrawGroupAsClear() after drawing its clear triangle so a
	// backend can replace that whole program group with a CPU surface fill when a logical
	// frame has more program groups than the render-target scene budget allows.
	virtual void setPendingClearColour(float red, float green, float blue, float alpha)
	{
		(void)red; (void)green; (void)blue; (void)alpha;
	}
	virtual void markLastDrawGroupAsClear() {}
	virtual void draw(const DrawDesc &desc) = 0;
	virtual void drawFfp(const FfpDrawDesc &desc) = 0;

	// -- readback (CPU-visible display buffer) ---------------------------
	// Reads the last presented frame (display front buffer after flip; before the
	// first flip the current back buffer), converts A8B8G8R8 -> RGBA8 and writes GL
	// bottom-up rows. The front end normalizes the GL arguments (GL_RGB -> RGBA,
	// pack alignment/overflow validation); the backend returns false for unsupported
	// format/type, out-of-range rectangles or when no frame buffer is available.
	// COHERENCY: display surfaces are CDRAM and the official SDK docs
	// (Tutorial/Memory_Management-Tutorial_e.pdf, "Memory Caching Modes") state that
	// CDRAM is ALWAYS allocated uncached ("LPDDR can be cached or uncached; however CDRAM
	// is always allocated as uncached"). CPU reads therefore always see GPU-written
	// pixels: repeated readPixels calls need no cache maintenance. LPDDR blocks that are
	// both GPU-written and CPU-read are allocated NC (USER_RW_UNCACHE) for the same
	// reason.
	// Debug (host/console diagnostics only): dump the colour surface of the currently bound
	// off-screen framebuffer as raw A8B8G8R8 rows. 0 = ok; default backend returns -100.
	virtual int debugWriteBoundFramebuffer(const char *path) { (void)path; return -100; }

	// GL glBlitFramebuffer: PTLA 1:1 colour copy between framebuffer colour surfaces
	// (framebuffer handle 0 = default framebuffer/display). Returns false when the blit
	// cannot be expressed (different formats, scaling, unsupported mask).
	virtual bool blitFramebufferSurfaces(uint32_t readFramebuffer, uint32_t drawFramebuffer,
		int32_t srcX0, int32_t srcY0, int32_t srcX1, int32_t srcY1,
		int32_t dstX0, int32_t dstY0, int32_t dstX1, int32_t dstY1, uint32_t mask)
	{
		(void)readFramebuffer; (void)drawFramebuffer;
		(void)srcX0; (void)srcY0; (void)srcX1; (void)srcY1;
		(void)dstX0; (void)dstY0; (void)dstX1; (void)dstY1; (void)mask;
		return false;
	}

	// Debug: fill the current display back buffer through the PTLA/2D hardware transfer
	// queue (returns 0 on success; negative when unavailable).
	virtual int debugPtlaFill(uint32_t fillWord) { (void)fillWord; return -100; }
	// Debug: write a texture's raw A8B8G8R8 arena surface to a file (diagnostics).
	virtual bool debugDumpTexture(Handle texture, const char *path)
	{
		(void)texture;
		(void)path;
		return false;
	}
	// Debug: PTLA fill of the current back buffer, then a PTLA 1:1 copy to the other
	// display buffer; samples both centres on the CPU (raw A8B8G8R8 words).
	virtual int debugPtlaCopyFill(uint32_t fillWord, uint32_t *outSourceCentre,
		uint32_t *outDestinationCentre) { (void)fillWord; (void)outSourceCentre;
		(void)outDestinationCentre; return -100; }

	// Debug: sample one pixel of the bound off-screen framebuffer's colour surface from the
	// CPU-visible texture allocation (timing-independent FBO verification).
	virtual int debugSampleBoundFramebuffer(uint32_t x, uint32_t y, uint32_t *outArgb)
	{
		(void)x; (void)y; (void)outArgb;
		return -100;
	}

	// Debug: measure memory-copy/fill paths (CPU vs sceDmacMemcpy/Memset vs PTLA/2D) across
	// sizes and memblock types, writing a CSV to `path` (docs/design/MEMORY_COPY_STRATEGY.md).
	virtual bool debugRunMemoryBenchmark(const char *path)
	{
		(void)path;
		return false;
	}
	// Depth readback: the source is the backend's external depth surface (D16 tiled Z).
	// The descriptor uses m_format = GL_DEPTH_COMPONENT with m_type GL_UNSIGNED_SHORT
	// (raw D16) or GL_FLOAT (normalized 0..1); rows are written in GL order (bottom-up).
	virtual bool readDepthPixels(const ReadPixelsDesc &desc)
	{
		(void)desc;
		return false;
	}
	// Stencil / packed depth-stencil readback from the bound framebuffer's depth attachment (or
	// the display depth surface): m_format = GL_STENCIL_INDEX (0x1901, GL_UNSIGNED_BYTE) writes
	// one stencil byte per pixel; m_format = GL_DEPTH_STENCIL (0x84F9, GL_UNSIGNED_INT_24_8)
	// writes the packed S8D24 word (depth bits [23:0], stencil bits [31:24]). Rows are written
	// in GL order (bottom-up) with m_rowLength bytes per row.
	virtual bool readStencilPixels(const ReadPixelsDesc &desc)
	{
		(void)desc;
		return false;
	}
	virtual bool readPixels(const ReadPixelsDesc &desc)
	{
		(void)desc;
		return false;
	}

	// glReadPixels-style read from the CURRENT DRAW target (display back buffer, or the
	// bound draw framebuffer's colour surface). Used by glCopyTex*Image2D so the copy sees
	// the frame being rendered rather than the last presented one.
	virtual bool readDrawBufferPixels(const ReadPixelsDesc &desc)
	{
		(void)desc;
		return false;
	}

	// glReadPixels from the bound READ framebuffer (off-screen colour texture). Same
	// contract as readPixels() but the source is the framebuffer's colour surface;
	// framebuffer 0 is invalid here (use readPixels() for the display).
	virtual bool readFramebufferPixels(uint32_t framebuffer, const ReadPixelsDesc &desc)
	{
		(void)framebuffer;
		(void)desc;
		return false;
	}

	// -- GPU queries (occlusion / sample counters) -----------------------
	// The GL front end owns query objects and target semantics. For occlusion queries it
	// drives the backend's SGX visibility-test path (the route GXM/VitaGL use; see
	// core/query_state.h for the counter layout and MTE encodings):
	//  * setQueryVisibility(counterIndex, opBits): subsequently recorded draws carry this
	//    visibility index/op in their MTE ISP state. kNoCounterIndex (0xFFFFFFFF) disables
	//    counting. opBits are the GXM visibility op bits (0 = increment/count,
	//    0x40000 = set/boolean).
	//  * queryResetCounter(index): zero the four per-core counters for index. If GPU work
	//    may still write that counter (a previous query's draws are pending or in flight),
	//    the backend flushes and waits first.
	//  * querySync(): submit pending draws and wait for all GPU work to complete.
	//  * queryReadCounter(index, out): sum the four per-core counters (no implicit sync).
	//  * queryReadResult(index, wait, out): wait=true syncs before reading; wait=false
	//    returns false without blocking when the counter may still be updated.
	// The defaults describe a backend without GPU counters: resets are no-ops and every
	// result reads 0, so the GL query lifecycle works unchanged on NullBackend.
	virtual void setQueryVisibility(uint32_t counterIndex, uint32_t opBits)
	{
		(void)counterIndex; (void)opBits;
	}
	virtual bool queryResetCounter(uint32_t counterIndex)
	{
		(void)counterIndex;
		return true;
	}
	virtual bool querySync() { return true; }
	virtual bool queryReadCounter(uint32_t counterIndex, uint32_t *outSum)
	{
		(void)counterIndex;
		if (outSum != 0) { *outSum = 0u; }
		return true;
	}
	virtual bool queryReadResult(uint32_t counterIndex, bool wait, uint32_t *outSum)
	{
		(void)counterIndex; (void)wait;
		if (outSum != 0) { *outSum = 0u; }
		return true;
	}

	// -- sync ------------------------------------------------------------
	virtual void flush() = 0;
	// Waits every kick submitted since the last wait/present (default: no batching).
	virtual void waitSubmittedKicks() {}
	virtual void finish() = 0;
};

} // namespace sgxl

#endif // SGXL_BACKEND_BACKEND_API_H
