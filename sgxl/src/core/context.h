#ifndef SGXL_CORE_CONTEXT_H
#define SGXL_CORE_CONTEXT_H

#include "backend/backend_api.h"
#include "core/ffp_path.h"
#include "core/display_list.h"
#include "core/gl_extra.h"
#include "core/immediate.h"
#include "core/matrices.h"
#include "core/objects.h"
#include "core/query_state.h"
#include "shaders/shader_pipeline.h"
#include "core/state.h"
#include "sgxl/enums.h"
#include "utils/common_types.h"
#include "utils/options.h"

// sgxl::Context - GL object model, state cache and draw submission for one implicit GL
// context (the VitaGL usage model has exactly one; everything here is written so a
// second context would only need a second instance).
//
// The api/ layer (src/api) does argument validation and marshalling only; all GL
// semantics live here. The context never talks to the driver directly: every GPU-side
// operation goes through sgxl::IBackend (src/backend/backend_api.h) and every shader
// compile/link through sgxl::ShaderPipeline (src/shaders/shader_pipeline.h).
//
// The class has no constructor on purpose: it lives inside the trivially-initialized
// sgxl::Library singleton (zeroed static storage, no C++ runtime constructor cost).
// initialize()/shutdown() manage the non-trivial resources.

namespace sgxl {

static const uint32_t kMaxTextureUnits = 16;
static const uint32_t kMaxFramebufferAttachments = 4;

// glPushAttrib/glPopAttrib snapshot. The snapshot always captures the full set of state the
// front end knows about; the saved GL attribute mask selects which groups glPopAttrib restores:
// GL_ENABLE_BIT restores all capability bits; GL_COLOR_BUFFER_BIT restores blend/alpha-test/
// colour mask/clear colour; GL_DEPTH_BUFFER_BIT depth + depth clear value;
// GL_STENCIL_BUFFER_BIT stencil + stencil clear value; GL_FOG_BIT fog; GL_LINE_BIT line width;
// GL_POINT_BIT point size; GL_POLYGON_BIT cull/polygon mode/offset; GL_SCISSOR_BIT scissor;
// GL_VIEWPORT_BIT viewport + depth range; GL_TRANSFORM_BIT matrices + clip planes + clip-plane
// enables; GL_LIGHTING_BIT lights/materials/light model/colour material; GL_TEXTURE_BIT
// bindings/active unit/texenv; GL_CURRENT_BIT current colour/normal/texcoords;
// GL_CLIENT_VERTEX_ARRAY_BIT client arrays + array-buffer binding; GL_PIXEL_MODE_BIT /
// GL_CLIENT_PIXEL_STORE_BIT pixel store.
struct AttribSnapshot
{
	uint32_t m_mask;
	StateCache m_state;
	MatrixStack m_matrices;
	float m_clipPlanes[7][4];
	float m_currentColor[4];
	float m_currentNormal[3];
	float m_currentTexCoord[kMaxVertexTextureUnits][2];
	uint32_t m_activeTextureUnit;
	uint32_t m_boundTextures[kMaxTextureUnits];
	uint32_t m_boundCubeTextures[kMaxTextureUnits];
	uint32_t m_boundSamplers[kMaxTextureUnits];
	TexEnvStateStore m_texEnv;
	ClientArrayState m_clientArrays;
	uint32_t m_arrayBuffer;
	float m_lightAmbient[8][4];
	float m_lightDiffuse[8][4];
	float m_lightSpecular[8][4];
	float m_lightPosition[8][4];
	float m_lightAttenuation[8][3];
	float m_lightSpotDirection[8][3];
	float m_lightSpotExponent[8];
	float m_lightSpotCutoff[8];
	float m_lightModelAmbient[4];
	uint32_t m_lightModelLocalViewer;
	uint32_t m_lightModelTwoSide;
	float m_materialAmbient[2][4];
	float m_materialDiffuse[2][4];
	float m_materialSpecular[2][4];
	float m_materialEmission[2][4];
	float m_materialShininess[2];
	uint32_t m_colorMaterialFace;
	uint32_t m_colorMaterialMode;
};

// Snapshot of the draw-relevant GL state for a pending immediate-mode batch. Consecutive
// glBegin/glEnd primitives are coalesced into one FFP draw while none of the state below
// changes; if the application changes any of it, Context flushes the pending batch under
// this snapshot before starting the next one. Per-vertex color/normal/texcoord values are
// baked into ImmediateVertex at glVertex* time and are deliberately NOT part of the
// snapshot. GL1 current values (m_currentFfpColor/Normal/TexCoord) are also excluded: the
// immediate FFP path always supplies per-vertex color (or lighting), so LtintColor (the
// only consumer of the current color) is never used by it.
struct ImmediateBatchState
{
	StateCache m_state;
	MatrixStack m_matrices;
	float m_clipPlanes[7][4];
	uint32_t m_activeTextureUnit;
	uint32_t m_boundTextures[kMaxTextureUnits];
	uint32_t m_boundCubeTextures[kMaxTextureUnits];
	uint32_t m_boundSamplers[kMaxTextureUnits];
	TexEnvStateStore m_texEnv;
	float m_lightAmbient[8][4];
	float m_lightDiffuse[8][4];
	float m_lightSpecular[8][4];
	float m_lightPosition[8][4];
	float m_lightAttenuation[8][3];
	float m_lightSpotDirection[8][3];
	float m_lightSpotExponent[8];
	float m_lightSpotCutoff[8];
	float m_lightModelAmbient[4];
	uint32_t m_lightModelLocalViewer;
	uint32_t m_lightModelTwoSide;
	float m_materialAmbient[2][4];
	float m_materialDiffuse[2][4];
	float m_materialSpecular[2][4];
	float m_materialEmission[2][4];
	float m_materialShininess[2];
	uint32_t m_colorMaterialFace;
	uint32_t m_colorMaterialMode;
	uint32_t m_shadingMode;
	uint32_t m_cubeSamplerUnitMask;
	uint32_t m_drawFramebuffer;
	uint32_t m_readFramebuffer;
};

struct ContextConfig
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_immediateBufferSize;
};

class Driver;

// GL indexed uniform-buffer binding point (glBindBufferBase/Range GL_UNIFORM_BUFFER).
struct UniformBufferBinding
{
	uint32_t m_buffer; // GL buffer name (0 = unbound)
	uint32_t m_offset;
	uint32_t m_size;
};

class Context
{
public:

	// -- lifecycle -------------------------------------------------------
	void initialize(Driver *driver, IBackend *backend, ShaderPipeline *shaderPipeline,
		const ContextConfig &config);
	void shutdown();

	void setForceBackendClear(uint32_t enable) { m_forceBackendClear = enable != 0u ? 1u : 0u; }
	uint32_t getForceBackendClear() const { return m_forceBackendClear; }

	bool isInitialized() const { return m_initialized != 0; }

	IBackend *getBackend() const { return m_backend; }
	Driver *getDriver() const { return m_driver; }
	StateCache &getState() { return m_state; }
	MatrixStack &getMatrices() { return m_matrices; }
	ClientArrayState &getClientArrays() { return m_clientArrays; }
	ImmediateBuffer &getImmediate() { return m_immediate; }
	ShaderPipeline *getShaderPipeline() { return m_shaderPipeline; }

	uint32_t getDisplayWidth() const { return m_displayWidth; }
	uint32_t getDisplayHeight() const { return m_displayHeight; }

	// Frame bookkeeping; advances when a frame is submitted/presented. A pending
	// immediate-mode batch is never silently dropped at a frame boundary: it is flushed
	// first (normally already done by flush()/present()).
	void beginFrame()
	{
		flushPendingImmediate();
		m_immediate.reset();
		resetImmediateBatchState();
	}
	void endFrame()
	{
		flushPendingImmediate();
		m_frameIndex++;
	}
	uint64_t getFrameIndex() const { return m_frameIndex; }

	// -- GL error state (first error is sticky until glGetError) ---------
	void setError(uint32_t glError) { if (m_error == GL_NO_ERROR) { m_error = glError; } }
	uint32_t getError() const { return m_error; }
	uint32_t consumeError()
	{
		const uint32_t error = m_error;
		m_error = GL_NO_ERROR;
		return error;
	}

	// -- state setters (hot per-frame GL state traffic: inlined) ---------
	void setViewport(int32_t x, int32_t y, int32_t width, int32_t height)
	{
		ViewportState &viewport = m_state.getViewport();
		viewport.m_x = x; viewport.m_y = y;
		viewport.m_width = width; viewport.m_height = height;
		m_state.markDirty(kStateBlockViewport);
	}
	void setScissor(int32_t x, int32_t y, int32_t width, int32_t height)
	{
		ScissorState &scissor = m_state.getScissor();
		scissor.m_x = x; scissor.m_y = y;
		scissor.m_width = width; scissor.m_height = height;
		m_state.markDirty(kStateBlockScissor);
	}
	void setClearColor(float red, float green, float blue, float alpha)
	{
		ClearState &clear = m_state.getClear();
		clear.m_red = red; clear.m_green = green;
		clear.m_blue = blue; clear.m_alpha = alpha;
		m_state.markDirty(kStateBlockClear);
	}
	void setClearDepth(float depth)
	{
		m_state.getClear().m_depth = depth;
		m_state.markDirty(kStateBlockClear);
	}
	void setClearStencil(int32_t stencil)
	{
		m_state.getClear().m_stencil = stencil;
		m_state.markDirty(kStateBlockClear);
	}
	void setBlendFunc(uint32_t srcFactor, uint32_t dstFactor)
	{
		BlendState &blend = m_state.getBlend();
		blend.m_srcFactorRgb = srcFactor; blend.m_dstFactorRgb = dstFactor;
		blend.m_srcFactorAlpha = srcFactor; blend.m_dstFactorAlpha = dstFactor;
		m_state.markDirty(kStateBlockBlend);
	}
	void setBlendFuncSeparate(uint32_t srcRgb, uint32_t dstRgb, uint32_t srcAlpha,
		uint32_t dstAlpha)
	{
		BlendState &blend = m_state.getBlend();
		blend.m_srcFactorRgb = srcRgb; blend.m_dstFactorRgb = dstRgb;
		blend.m_srcFactorAlpha = srcAlpha; blend.m_dstFactorAlpha = dstAlpha;
		m_state.markDirty(kStateBlockBlend);
	}
	void setBlendEquation(uint32_t equation)
	{
		BlendState &blend = m_state.getBlend();
		blend.m_equationRgb = equation; blend.m_equationAlpha = equation;
		m_state.markDirty(kStateBlockBlend);
	}
	void setBlendEquationSeparate(uint32_t equationRgb, uint32_t equationAlpha)
	{
		BlendState &blend = m_state.getBlend();
		blend.m_equationRgb = equationRgb; blend.m_equationAlpha = equationAlpha;
		m_state.markDirty(kStateBlockBlend);
	}
	void setBlendColor(float red, float green, float blue, float alpha)
	{
		BlendState &blend = m_state.getBlend();
		blend.m_constantColor[0] = red; blend.m_constantColor[1] = green;
		blend.m_constantColor[2] = blue; blend.m_constantColor[3] = alpha;
		m_state.markDirty(kStateBlockBlend);
	}
	void setColorMask(uint8_t red, uint8_t green, uint8_t blue, uint8_t alpha)
	{
		uint32_t mask = 0;
		if (red) { mask |= 1u << 0; }
		if (green) { mask |= 1u << 1; }
		if (blue) { mask |= 1u << 2; }
		if (alpha) { mask |= 1u << 3; }
		m_state.getBlend().m_colorMask = mask;
		m_state.markDirty(kStateBlockBlend);
	}
	void setFogMode(uint32_t mode) { m_state.getFog().m_mode = mode; }
	void setFogColor(const float color[4])
	{
		if (color == 0) { return; }
		FogState &fog = m_state.getFog();
		fog.m_color[0] = color[0]; fog.m_color[1] = color[1];
		fog.m_color[2] = color[2]; fog.m_color[3] = color[3];
	}
	void setFogStart(float start) { m_state.getFog().m_start = start; }
	void setFogEnd(float end) { m_state.getFog().m_end = end; }
	void setFogDensity(float density) { m_state.getFog().m_density = density; }
	void setAlphaFunc(uint32_t func) { m_state.getAlphaTest().m_func = func; }
	void setAlphaRef(float ref)
	{
		if (ref < 0.0f) { ref = 0.0f; }
		if (ref > 1.0f) { ref = 1.0f; }
		m_state.getAlphaTest().m_ref = ref;
	}
	void setDepthFunc(uint32_t func)
	{
		m_state.getDepth().m_func = func;
		m_state.markDirty(kStateBlockDepth);
	}
	void setDepthMask(uint8_t enabled)
	{
		m_state.getDepth().m_writeEnabled = enabled != 0 ? 1u : 0u;
		m_state.markDirty(kStateBlockDepth);
	}
	void setDepthRange(float nearZ, float farZ)
	{
		DepthState &depth = m_state.getDepth();
		depth.m_rangeNear = nearZ; depth.m_rangeFar = farZ;
		m_state.markDirty(kStateBlockDepth);
	}
	void setStencilFunc(uint32_t func, int32_t ref, uint32_t mask)
	{
		StencilState &stencil = m_state.getStencil();
		stencil.m_front.m_func = func; stencil.m_front.m_ref = ref;
		stencil.m_front.m_mask = mask; stencil.m_back = stencil.m_front;
		m_state.markDirty(kStateBlockStencil);
	}
	void setStencilOp(uint32_t fail, uint32_t depthFail, uint32_t pass)
	{
		StencilState &stencil = m_state.getStencil();
		stencil.m_front.m_opFail = fail; stencil.m_front.m_opDepthFail = depthFail;
		stencil.m_front.m_opPass = pass; stencil.m_back = stencil.m_front;
		m_state.markDirty(kStateBlockStencil);
	}
	void setStencilMask(uint32_t mask)
	{
		StencilState &stencil = m_state.getStencil();
		stencil.m_front.m_writeMask = mask; stencil.m_back.m_writeMask = mask;
		m_state.markDirty(kStateBlockStencil);
	}
	void setCullFace(uint32_t mode)
	{
		m_state.getRasterizer().m_cullFace = mode;
		m_state.markDirty(kStateBlockRasterizer);
	}
	void setFrontFace(uint32_t mode)
	{
		m_state.getRasterizer().m_frontFace = mode;
		m_state.markDirty(kStateBlockRasterizer);
	}
	void setLineWidth(float width)
	{
		m_state.getRasterizer().m_lineWidth = width;
		m_state.markDirty(kStateBlockRasterizer);
	}
	void setPointSize(float size)
	{
		m_state.getRasterizer().m_pointSize = size;
		m_state.markDirty(kStateBlockRasterizer);
	}
	void setPolygonOffset(float factor, float units)
	{
		RasterizerState &rasterizer = m_state.getRasterizer();
		rasterizer.m_polygonOffsetFactor = factor; rasterizer.m_polygonOffsetUnits = units;
		m_state.markDirty(kStateBlockRasterizer);
	}
	void setPolygonMode(uint32_t mode)
	{
		m_state.getRasterizer().m_polygonMode = mode;
		m_state.markDirty(kStateBlockRasterizer);
	}
	void setShadingModel(uint32_t mode) { m_shadingMode = mode; }
	void setPixelStore(uint32_t pname, int32_t value)
{
	PixelStoreState &pixelStore = m_state.getPixelStore();
	switch (pname)
	{
	case GL_UNPACK_ALIGNMENT:
		pixelStore.m_unpackAlignment = value;
		break;
	case GL_PACK_ALIGNMENT:
		pixelStore.m_packAlignment = value;
		break;
	case GL_UNPACK_ROW_LENGTH:
		pixelStore.m_unpackRowLength = value;
		break;
	case GL_PACK_ROW_LENGTH:
		pixelStore.m_packRowLength = value;
		break;
	case GL_UNPACK_SKIP_ROWS:
		pixelStore.m_unpackSkipRows = value;
		break;
	case GL_UNPACK_SKIP_PIXELS:
		pixelStore.m_unpackSkipPixels = value;
		break;
	case GL_PACK_SKIP_ROWS:
		pixelStore.m_packSkipRows = value;
		break;
	case GL_PACK_SKIP_PIXELS:
		pixelStore.m_packSkipPixels = value;
		break;
	default:
		setError(GL_INVALID_ENUM);
		return;
	}
	m_state.markDirty(kStateBlockPixelStore);
}
	void enableCapability(uint32_t glCapability)
{
	const int32_t capability = StateCache::capabilityFromEnum(glCapability);
	if (capability < 0)
	{
		setError(GL_INVALID_ENUM);
		return;
	}

	m_state.setCapability((uint32_t)capability, true);

	switch (glCapability)
	{
	case GL_BLEND:
		m_state.getBlend().m_enabled = 1;
		m_state.markDirty(kStateBlockBlend);
		break;
	case GL_DEPTH_TEST:
		m_state.getDepth().m_testEnabled = 1;
		m_state.markDirty(kStateBlockDepth);
		break;
	case GL_STENCIL_TEST:
		m_state.getStencil().m_enabled = 1;
		m_state.markDirty(kStateBlockStencil);
		break;
	case GL_CULL_FACE:
		m_state.getRasterizer().m_cullEnabled = 1;
		m_state.markDirty(kStateBlockRasterizer);
		break;
	case GL_SCISSOR_TEST:
		m_state.getScissor().m_enabled = 1;
		m_state.markDirty(kStateBlockScissor);
		break;
	case GL_POLYGON_OFFSET_FILL:
		m_state.getRasterizer().m_polygonOffsetFill = 1;
		m_state.markDirty(kStateBlockRasterizer);
		break;
	case GL_POLYGON_OFFSET_POINT:
		m_state.getRasterizer().m_polygonOffsetPoint = 1;
		m_state.markDirty(kStateBlockRasterizer);
		break;
	case GL_POLYGON_OFFSET_LINE:
		m_state.getRasterizer().m_polygonOffsetLine = 1;
		m_state.markDirty(kStateBlockRasterizer);
		break;
	default:
		break;
	}
}
	void disableCapability(uint32_t glCapability)
{
	const int32_t capability = StateCache::capabilityFromEnum(glCapability);
	if (capability < 0)
	{
		setError(GL_INVALID_ENUM);
		return;
	}

	m_state.setCapability((uint32_t)capability, false);

	switch (glCapability)
	{
	case GL_BLEND:
		m_state.getBlend().m_enabled = 0;
		m_state.markDirty(kStateBlockBlend);
		break;
	case GL_DEPTH_TEST:
		m_state.getDepth().m_testEnabled = 0;
		m_state.markDirty(kStateBlockDepth);
		break;
	case GL_STENCIL_TEST:
		m_state.getStencil().m_enabled = 0;
		m_state.markDirty(kStateBlockStencil);
		break;
	case GL_CULL_FACE:
		m_state.getRasterizer().m_cullEnabled = 0;
		m_state.markDirty(kStateBlockRasterizer);
		break;
	case GL_SCISSOR_TEST:
		m_state.getScissor().m_enabled = 0;
		m_state.markDirty(kStateBlockScissor);
		break;
	case GL_POLYGON_OFFSET_FILL:
		m_state.getRasterizer().m_polygonOffsetFill = 0;
		m_state.markDirty(kStateBlockRasterizer);
		break;
	case GL_POLYGON_OFFSET_POINT:
		m_state.getRasterizer().m_polygonOffsetPoint = 0;
		m_state.markDirty(kStateBlockRasterizer);
		break;
	case GL_POLYGON_OFFSET_LINE:
		m_state.getRasterizer().m_polygonOffsetLine = 0;
		m_state.markDirty(kStateBlockRasterizer);
		break;
	default:
		break;
	}
}
	bool isCapabilityEnabled(uint32_t glCapability) const
{
	const int32_t capability = StateCache::capabilityFromEnum(glCapability);
	if (capability < 0)
	{
		return false;
	}
	return m_state.isCapabilityEnabled((uint32_t)capability);
}

	// -- clears ----------------------------------------------------------
	void clear(uint32_t mask);

	// -- buffers ---------------------------------------------------------
	void genBuffers(int32_t count, uint32_t *names);
	void createBuffers(int32_t count, uint32_t *names);
	void bindBuffer(uint32_t target, uint32_t buffer);
	void bindBufferBase(uint32_t target, uint32_t index, uint32_t buffer);
	void bindBufferRange(uint32_t target, uint32_t index, uint32_t buffer, intptr_t offset,
		intptr_t size);
	void deleteBuffers(int32_t count, const uint32_t *names);
	void bufferData(uint32_t target, uint32_t size, const void *data, uint32_t usage);
	void bufferSubData(uint32_t target, uint32_t offset, uint32_t size, const void *data);
	void getBufferSubData(uint32_t target, uint32_t offset, uint32_t size, void *data);
	// Direct-state-access (named) buffer variants; implemented with a temporary array-buffer bind.
	void namedBufferData(uint32_t buffer, uint32_t size, const void *data, uint32_t usage);
	void namedBufferSubData(uint32_t buffer, uint32_t offset, uint32_t size, const void *data);
	void getNamedBufferSubData(uint32_t buffer, uint32_t offset, uint32_t size, void *data);
	bool isBuffer(uint32_t buffer) const { return buffer != 0 && m_buffers.get(buffer) != 0; }
	bool getBufferParameter(uint32_t target, uint32_t pname, int32_t *value) const;
	void *mapBuffer(uint32_t target, uint32_t access);
	// GL_EXT_map_buffer_range: map a byte range of the bound buffer over the CPU shadow.
	// Negative offset/length and values outside the buffer are rejected (GL_INVALID_VALUE).
	void *mapBufferRange(uint32_t target, int32_t offset, int32_t length, uint32_t access);
	// Makes the modifications in [offset, offset+length) of the currently mapped range
	// visible. offset/length are relative to the start of the mapped range (as in the EXT
	// spec); requires a mapping created with GL_MAP_FLUSH_EXPLICIT_BIT.
	void flushMappedBufferRange(uint32_t target, int32_t offset, int32_t length);
	// glGetBufferPointerv(GL_BUFFER_MAP_POINTER): CPU mapping while mapped, else 0.
	void *getBufferPointer(uint32_t target) const;
	bool unmapBuffer(uint32_t target);

	// -- vertex arrays / attributes --------------------------------------
	void genVertexArrays(int32_t count, uint32_t *names);
	void bindVertexArray(uint32_t array);
	void deleteVertexArrays(int32_t count, const uint32_t *names);
	bool isVertexArray(uint32_t array) const { return array != 0 && m_vertexArrays.get(array) != 0; }
	void enableVertexAttribArray(uint32_t index);
	void disableVertexAttribArray(uint32_t index);
#ifdef SGXL_OPTION_VGL_COMPAT
	void vertexAttribPointerMapped(uint32_t index, const void *pointer);
#endif
	void vertexAttribPointer(uint32_t index, int32_t size, uint32_t type,
		uint8_t normalized, int32_t stride, const void *pointer);
	void vertexAttribDivisor(uint32_t index, uint32_t divisor);
	void vertexAttrib4f(uint32_t index, float x, float y, float z, float w);

	// -- shaders / programs ----------------------------------------------
	uint32_t createShader(uint32_t type);
	void deleteShader(uint32_t shader);
	void shaderSource(uint32_t shader, int32_t count, const char *const *strings,
		const int32_t *lengths);
	void compileShader(uint32_t shader);
#ifdef SGXL_OPTION_VGL_COMPAT
	// Precompiled GXP support: vglShaderGxpBinary attaches a native GXP blob to a shader;
	// glLinkProgram registers it directly (reflection + ProgramLayer) without compiling
	// source. getProgramGxpBinary exposes the linked stage binaries for diagnostics/tests.
	void setShaderGxpBinary(uint32_t shader, const void *binary, int32_t length);
	bool getProgramGxpBinary(uint32_t program, uint32_t stage, const void **outData,
		uint32_t *outSize);
#endif
	bool isShader(uint32_t shader) const { return shader != 0 && m_shaders.get(shader) != 0; }
	bool getShaderParameter(uint32_t shader, uint32_t pname, int32_t *value) const;
	void getShaderInfoLog(uint32_t shader, int32_t maxLength, int32_t *length,
		char *infoLog) const;
	void getShaderSource(uint32_t shader, int32_t maxLength, int32_t *length,
		char *source) const;

	uint32_t createProgram();
	void deleteProgram(uint32_t program);
	void attachShader(uint32_t program, uint32_t shader);
	void detachShader(uint32_t program, uint32_t shader);
	void bindAttribLocation(uint32_t program, uint32_t index, const char *name);
	void linkProgram(uint32_t program);
	void useProgram(uint32_t program);
	void validateProgram(uint32_t program);
	bool isProgram(uint32_t program) const { return program != 0 && m_programs.get(program) != 0; }
	bool getProgramParameter(uint32_t program, uint32_t pname, int32_t *value) const;
	void getProgramInfoLog(uint32_t program, int32_t maxLength, int32_t *length,
		char *infoLog) const;
	void getAttachedShaders(uint32_t program, int32_t maxCount, int32_t *count,
		uint32_t *shaders) const;
	int32_t getUniformLocation(uint32_t program, const char *name) const;
	int32_t getAttribLocation(uint32_t program, const char *name) const;
	uint32_t getUniformBlockIndex(uint32_t program, const char *name) const;
	void uniformBlockBinding(uint32_t program, uint32_t blockIndex, uint32_t binding);

	void setUniformFloat(int32_t location, uint32_t glType, uint32_t componentCount,
		uint32_t count, const float *values);
	void setUniformInt(int32_t location, uint32_t glType, uint32_t componentCount,
		uint32_t count, const int32_t *values);
	void setUniformMatrix(int32_t location, uint32_t glType, uint32_t dimension,
		uint32_t count, const float *values, uint8_t transpose);

	// -- textures --------------------------------------------------------
	void genTextures(int32_t count, uint32_t *names);
	void createTextures(int32_t count, uint32_t *names);
	void bindTexture(uint32_t target, uint32_t texture);
	void deleteTextures(int32_t count, const uint32_t *names);
	void activeTexture(uint32_t unit);
	uint32_t getCurrentTexture2D() const { return getBoundTextureName(m_activeTextureUnit, GL_TEXTURE_2D); }
	uint32_t getCurrentArrayBuffer() const { return getBoundBufferName(GL_ARRAY_BUFFER); }
	uint32_t getCurrentElementArrayBuffer() const
	{
		return currentVertexArrayObject()->m_elementBuffer;
	}
	bool isTexture(uint32_t texture) const { return texture != 0 && m_textures.get(texture) != 0; }
	void texImage2D(uint32_t target, int32_t level, int32_t internalFormat,
		int32_t width, int32_t height, int32_t border, uint32_t format, uint32_t type,
		const void *data);
	// GL_COLOR_TABLE (GL_EXT_paletted_texture / VitaGL glColorTable): the engine keeps only one
	// global RGBA8 colour table, matching VitaGL's single global color_table.
	void setColorTable(uint32_t target, uint32_t internalFormat, int32_t width, uint32_t format,
		uint32_t type, const void *data);
	// GL_OES_get_program_binary support: linked status + original GLSL sources of a program.
	bool getProgramBinarySources(uint32_t programName, bool *outLinked,
		const char **outVertexSource, const char **outFragmentSource);

#ifdef SGXL_OPTION_VGL_COMPAT
	// vglSetDisplayCallback compatibility: forward to the backend display callback.
	void setDisplayCallback(void (*callback)(void *framebuffer));
#endif

	// Runtime display-mode switch: update the context's display dimensions and the default
	// viewport when it still covers the full (old) display surface.
	void setDisplaySize(uint32_t width, uint32_t height);

#ifdef SGXL_OPTION_VGL_COMPAT
	// VitaGL legacy pipeline helpers: vglBufferData() sets the data pointer of the currently
	// bound buffer (used by the vgl*Pointer entry points when they receive NULL). Purely
	// front-end bookkeeping - the legacy pointer is a client/GPU-mapped address.
	void setLegacyBufferPointer(uint32_t target, const void *data);
	const void *getLegacyBufferPointer(uint32_t target) const;
	// vglBindPackedAttribLocation(): assigns the next attribute index of `program` to `name`
	// (VitaGL's packed-attribute equivalent of glBindAttribLocation).
	bool bindPackedAttribLocation(uint32_t program, const char *name);
#endif

	void compressedTexImage2D(uint32_t target, int32_t level, uint32_t internalFormat,
		int32_t width, int32_t height, int32_t border, int32_t imageSize, const void *data);
#ifdef SGXL_OPTION_VGL_COMPAT
	// VitaGL vglSetupTexture: attach an app-owned GXM texture descriptor (external data, no
	// copy) to the texture bound on the active unit. Supports swizzled/linear/arbitrary/cube
	// descriptor types; the raw descriptor words drive the backend sampler.
	bool setupTextureFromGxm(uint32_t target, void *data, uint32_t gxmFormat, uint32_t gxmType,
		int32_t width, int32_t height, int32_t mipCount);
#endif
	void texSubImage2D(uint32_t target, int32_t level, int32_t xoffset, int32_t yoffset,
		int32_t width, int32_t height, uint32_t format, uint32_t type, const void *data);
	void texParameteri(uint32_t target, uint32_t pname, int32_t param);
	void texParameterf(uint32_t target, uint32_t pname, float param);
	void generateMipmap(uint32_t target);
	bool debugRunMemoryBenchmark(const char *path);
	bool getTextureParameter(uint32_t target, uint32_t pname, int32_t *value) const;
	void getTextureDesc(uint32_t target, SgxlTextureDesc *outDesc) const;
#ifdef SGXL_OPTION_VGL_COMPAT
	void *getTextureDataPointer(uint32_t target) const;
	void *getTexPaletteDataPointer(uint32_t target) const;

	// -- VitaGL depth-surface alias (vglTexImageDepthBuffer) -------------
	// Replaces the bound GL_TEXTURE_2D texture with an F32M_R (DF32M) depth view of the
	// current depth surface: a 1-component float texture whose R channel holds depth.
	// Source selection follows VitaGL: the bound READ framebuffer when one is set, otherwise
	// the DRAW framebuffer (0 = display). The view is refreshed from the source depth surface
	// whenever rendering leaves that framebuffer (and, for the display depth, at present).
	bool texImageDepthBuffer(uint32_t target);
	// Refresh every alias texture sourced from `sourceFramebuffer` (0 = display). Flushes
	// and waits pending draws, reads the source depth surface while its framebuffer is the
	// backend-bound one, and uploads the depth rows as the F32M_R level. Returns false when
	// an alias could not be refreshed (the failure is logged once/throttled).
	bool refreshDepthAliases(uint32_t sourceFramebuffer);
	// Refresh aliases sourced from the display depth (called by Library::present; a no-op
	// that touches no GPU state when no display-depth alias exists).
	bool refreshDisplayDepthAliases();
	// Fills outControlWords with the bound target texture's current 4 GXM control words
	// (vglGetGxmTexture). The target must be GL_TEXTURE_2D or GL_TEXTURE_CUBE_MAP; unbound
	// textures/dummy names produce zeros. Callers treat the result as a snapshot view.
	void getGxmTextureControlWords(uint32_t target, uint32_t outControlWords[4]) const;
	// Returns the stable live SceGxmTexture control words for the bound texture (initialised
	// from the current backend descriptor on first exposure). vglGetGxmTexture returns this
	// pointer; mutations are picked up by flushTextureBindings and sent to the backend.
	uint32_t *acquireGxmTextureViewWords(uint32_t target);
	// Stable zeroed GXM view returned for a valid target with no bound texture (VitaGL
	// exposes a non-null live slot for every bound-texture target; index 0=2D, 1=CUBE).
	uint32_t m_gxmUnboundViewWords[2][4] = { { 0u, 0u, 0u, 0u }, { 0u, 0u, 0u, 0u } };
	// If the live view words describe an external GXM YUV420P2 texture, copy the frame from CPU
	// memory into sgxl's planar texture arena (AvPlayer memory is not GPU-mapped in sgxl's
	// direct-driver path) and update the GL texture/sampler state. Returns true when converted.
	bool syncGxmTextureView(TextureObject *texture, uint32_t unit);
#endif // SGXL_OPTION_VGL_COMPAT

	// -- framebuffers / renderbuffers ------------------------------------
	void genFramebuffers(int32_t count, uint32_t *names);
	void bindFramebuffer(uint32_t target, uint32_t framebuffer);
	// GL1 display lists (recorded command subset, replayed through the Context methods).
	void newDisplayList(uint32_t name, uint32_t mode);
	void endDisplayList();
	void callDisplayList(uint32_t name);
	void callDisplayLists(int32_t count, uint32_t type, const void *lists);
	uint32_t genDisplayLists(int32_t range);
	void deleteDisplayLists(uint32_t list, int32_t range);
	void setDisplayListBase(uint32_t base);
	bool recordDisplayListCommand(uint32_t op, const uint32_t *args, uint32_t argCount);
	// Copies compile-time client data (index arrays) into the active list; returns the byte
	// offset inside the list's data block, or 0xFFFFFFFF when not compiling / out of memory.
	uint32_t recordDisplayListData(const void *data, uint32_t size);
	bool isCompilingDisplayList() const { return m_compilingDisplayList != 0u; }
	// Shadow element-array-buffer binding during list compilation, so draws recorded after
	// a recorded glBindBuffer(GL_ELEMENT_ARRAY_BUFFER) choose the element-buffer path even
	// though the recorded bind has not executed against live state yet.
	uint32_t getCompileElementArrayBuffer() const { return m_compileElementArrayBuffer; }
	void noteRecordedBufferBinding(uint32_t target, uint32_t buffer);

	// GL2 glBlitFramebuffer (colour-only 1:1 blit; executed by the PTLA/2D hardware).
	void blitFramebuffer(int32_t srcX0, int32_t srcY0, int32_t srcX1, int32_t srcY1,
		int32_t dstX0, int32_t dstY0, int32_t dstX1, int32_t dstY1, uint32_t mask,
		uint32_t filter);
	void deleteFramebuffers(int32_t count, const uint32_t *names);
	bool isFramebuffer(uint32_t framebuffer) const
	{
		return framebuffer != 0 && m_framebuffers.get(framebuffer) != 0;
	}
	void framebufferTexture2D(uint32_t target, uint32_t attachment,
		uint32_t textarget, uint32_t texture, int32_t level);
	void framebufferTexture2DMultisample(uint32_t target, uint32_t attachment,
		uint32_t textarget, uint32_t texture, int32_t level, int32_t samples);
	uint32_t checkFramebufferStatus(uint32_t target) const;
	void genRenderbuffers(int32_t count, uint32_t *names);
	void bindRenderbuffer(uint32_t target, uint32_t renderbuffer);
	void deleteRenderbuffers(int32_t count, const uint32_t *names);
	bool isRenderbuffer(uint32_t renderbuffer) const
	{
		return renderbuffer != 0 && m_renderbuffers.get(renderbuffer) != 0;
	}
	void getRenderbufferParameteriv(uint32_t target, uint32_t pname, int32_t *params);
	void getFramebufferAttachmentParameteriv(uint32_t target, uint32_t attachment,
		uint32_t pname, int32_t *params);
	void framebufferRenderbuffer(uint32_t target, uint32_t attachment,
		uint32_t renderbufferTarget, uint32_t renderbuffer);
	void renderbufferStorage(uint32_t target, uint32_t internalFormat, int32_t width,
		int32_t height);
	void renderbufferStorageMultisample(uint32_t target, int32_t samples,
		uint32_t internalFormat, int32_t width, int32_t height);

	// -- queries ---------------------------------------------------------
	void genQueries(int32_t count, uint32_t *names);
	void deleteQueries(int32_t count, const uint32_t *names);
	void beginQuery(uint32_t target, uint32_t id);
	void endQuery(uint32_t target);
	void getQueryiv(uint32_t target, uint32_t pname, int32_t *params) const;
	// Non-const: reading an ended query may submit/wait GPU work and caches the result.
	void getQueryObjectuiv(uint32_t id, uint32_t pname, uint32_t *params);
	bool isQuery(uint32_t id) const { return id != 0 && m_queries.get(id) != 0; }
	// Current bindings (needed by the DSA/named entry points which temporarily bind).
	uint32_t getCurrentFramebuffer() const { return m_drawFramebuffer; }
	uint32_t getCurrentReadFramebuffer() const { return m_readFramebuffer; }
	uint32_t getCurrentRenderbuffer() const { return m_currentRenderbuffer; }
	uint32_t getCurrentProgram() const { return m_currentProgram; }

	// -- samplers --------------------------------------------------------
	void genSamplers(int32_t count, uint32_t *names);
	void deleteSamplers(int32_t count, const uint32_t *names);
	void bindSampler(uint32_t unit, uint32_t sampler);
	void samplerParameteri(uint32_t sampler, uint32_t pname, int32_t param);
	void samplerParameterf(uint32_t sampler, uint32_t pname, float param);

	// -- draw calls ------------------------------------------------------
	void drawArrays(uint32_t mode, int32_t first, uint32_t count);
	void drawElements(uint32_t mode, uint32_t count, uint32_t type, const void *indices);
#ifdef SGXL_OPTION_VGL_COMPAT
	// VitaGL legacy object API: vglIndexPointer/vglDrawObjects.
	void legacyIndexPointer(uint32_t type, int32_t stride, uint32_t count,
		const void *pointer);
	void legacyIndexPointerDefault();
	void legacyIndexPointerMapped(const void *pointer);
	void drawObjects(uint32_t mode, uint32_t count);
#endif
	void drawArraysInstanced(uint32_t mode, int32_t first, uint32_t count,
		uint32_t instanceCount);
	void drawElementsInstanced(uint32_t mode, uint32_t count, uint32_t type,
		const void *indices, uint32_t instanceCount);
	void multiDrawArrays(uint32_t mode, const int32_t *first, const uint32_t *counts,
		uint32_t drawCount);
	void multiDrawElements(uint32_t mode, const uint32_t *counts, uint32_t type,
		const void *const *indices, uint32_t drawCount);
	void drawRangeElements(uint32_t mode, uint32_t start, uint32_t end, uint32_t count,
		uint32_t type, const void *indices);
	void drawElementsBaseVertex(uint32_t mode, uint32_t count, uint32_t type,
		const void *indices, int32_t baseVertex);

	// -- GL1 fixed function ----------------------------------------------
	void beginPrimitive(uint32_t mode);
	void endPrimitive();
	// Hot immediate-mode / client-array entry points: inlined so glVertex*/glColor*/
	// glNormal*/glTexCoord* and gl*Pointer calls do not pay an out-of-line call per vertex
	// in Release builds.
	void immediateColor4f(float red, float green, float blue, float alpha)
	{
		m_currentFfpColor[0] = red; m_currentFfpColor[1] = green;
		m_currentFfpColor[2] = blue; m_currentFfpColor[3] = alpha;
		m_immediate.setColor(red, green, blue, alpha);
	}
	void immediateNormal3f(float x, float y, float z)
	{
		m_currentFfpNormal[0] = x; m_currentFfpNormal[1] = y; m_currentFfpNormal[2] = z;
		m_immediate.setNormal(x, y, z);
	}
	void immediateTexCoord2f(uint32_t unit, float s, float t)
	{
		if (unit < kMaxVertexTextureUnits)
		{
			m_currentFfpTexCoord[unit][0] = s; m_currentFfpTexCoord[unit][1] = t;
		}
		m_immediate.setTexCoord(unit, s, t);
	}
	void immediateVertex2f(float x, float y)
	{
		if (!m_immediate.isActive()) { setError(GL_INVALID_OPERATION); return; }
		if (!m_immediate.addVertex2(x, y)) { setError(GL_OUT_OF_MEMORY); }
	}
	void immediateVertex3f(float x, float y, float z)
	{
		if (!m_immediate.isActive()) { setError(GL_INVALID_OPERATION); return; }
		if (!m_immediate.addVertex3(x, y, z)) { setError(GL_OUT_OF_MEMORY); }
	}
	void immediateVertex4f(float x, float y, float z, float w)
	{
		if (!m_immediate.isActive()) { setError(GL_INVALID_OPERATION); return; }
		if (!m_immediate.addVertex4(x, y, z, w)) { setError(GL_OUT_OF_MEMORY); }
	}
	void setClientActiveTexture(uint32_t unit)
	{
		if (unit < GL_TEXTURE0 || unit >= GL_TEXTURE0 + kMaxVertexTextureUnits)
		{
			setError(GL_INVALID_ENUM);
			return;
		}
		m_clientArrays.setClientActiveTexture(unit);
	}
	void enableClientState(uint32_t glArrayCapability, bool enable)
	{
		if (glArrayCapability != GL_VERTEX_ARRAY && glArrayCapability != GL_COLOR_ARRAY
			&& glArrayCapability != GL_NORMAL_ARRAY
			&& glArrayCapability != GL_TEXTURE_COORD_ARRAY)
		{
			setError(GL_INVALID_ENUM);
			return;
		}
		m_clientArrays.enableArray(glArrayCapability, enable);
	}
	void clientVertexPointer(int32_t size, uint32_t type, int32_t stride, const void *pointer)
	{
		if (size < 2 || size > 4) { setError(GL_INVALID_VALUE); return; }
		if (ClientArrayState::typeSize(type) == 0) { setError(GL_INVALID_ENUM); return; }
		if (stride < 0) { setError(GL_INVALID_VALUE); return; }
		m_clientArrays.setVertexPointer(size, type, stride, pointer, m_arrayBuffer,
			(uint32_t)(uintptr_t)pointer);
	}
	void clientColorPointer(int32_t size, uint32_t type, int32_t stride, const void *pointer)
	{
		if (size < 3 || size > 4) { setError(GL_INVALID_VALUE); return; }
		if (ClientArrayState::typeSize(type) == 0) { setError(GL_INVALID_ENUM); return; }
		if (stride < 0) { setError(GL_INVALID_VALUE); return; }
		m_clientArrays.setColorPointer(size, type, stride, pointer, m_arrayBuffer,
			(uint32_t)(uintptr_t)pointer);
	}
	void clientNormalPointer(uint32_t type, int32_t stride, const void *pointer)
	{
		if (ClientArrayState::typeSize(type) == 0) { setError(GL_INVALID_ENUM); return; }
		if (stride < 0) { setError(GL_INVALID_VALUE); return; }
		m_clientArrays.setNormalPointer(type, stride, pointer, m_arrayBuffer,
			(uint32_t)(uintptr_t)pointer);
	}
	void clientTexCoordPointer(int32_t size, uint32_t type, int32_t stride, const void *pointer)
	{
		if (size < 1 || size > 4) { setError(GL_INVALID_VALUE); return; }
		if (ClientArrayState::typeSize(type) == 0) { setError(GL_INVALID_ENUM); return; }
		if (stride < 0) { setError(GL_INVALID_VALUE); return; }
		m_clientArrays.setTexCoordPointer(size, type, stride, pointer, m_arrayBuffer,
			(uint32_t)(uintptr_t)pointer);
	}

	// -- GL1 matrix stack -------------------------------------------------
	bool setMatrixMode(uint32_t mode);
	void loadIdentity();
	void loadMatrixf(const float *matrix);
	void loadMatrixd(const double *matrix);
	void multMatrixf(const float *matrix);
	void multMatrixd(const double *matrix);
	bool pushMatrix();
	bool popMatrix();
	void translatef(float x, float y, float z);
	void translated(double x, double y, double z);
	void rotatef(float angle, float x, float y, float z);
	void rotated(double angle, double x, double y, double z);
	void scalef(float x, float y, float z);
	void scaled(double x, double y, double z);
	void orthof(float left, float right, float bottom, float top, float nearZ, float farZ);
	void orthod(double left, double right, double bottom, double top, double nearZ,
		double farZ);
	void frustumf(float left, float right, float bottom, float top, float nearZ,
		float farZ);
	void frustumd(double left, double right, double bottom, double top, double nearZ,
		double farZ);
	void perspective(double fovyDegrees, double aspect, double nearZ, double farZ);
	void lookAt(double eyeX, double eyeY, double eyeZ, double centerX, double centerY,
		double centerZ, double upX, double upY, double upZ);

	// -- getters ---------------------------------------------------------
	void getIntegerv(uint32_t pname, int32_t *data) const;
	void getFloatv(uint32_t pname, float *data) const;
	void getBooleanv(uint32_t pname, uint8_t *data) const;
	void getDoublev(uint32_t pname, double *data) const;
	void setStencilFuncSeparate(uint32_t face, uint32_t glFunc, int32_t ref,
		uint32_t mask);
	void setStencilMaskSeparate(uint32_t face, uint32_t mask);
	// GL1 clip planes: plane is 0..6 (GL_CLIP_PLANE0 + i); equation is (A,B,C,D) in
	// eye coordinates. Enable/disable goes through the capability mask.
	void clipPlane(uint32_t plane, const float *equation);
	// GL1 lighting / material state (the FFP templates consume it once the lighting
	// program variants are enabled).
	void lightf(uint32_t light, uint32_t pname, const float *params, uint32_t count);
	void lightModelfv(uint32_t pname, const float *params, uint32_t count);
	void materialf(uint32_t face, uint32_t pname, float value);
	void materialfv(uint32_t face, uint32_t pname, const float *params, uint32_t count);
	void colorMaterial(uint32_t face, uint32_t mode);
	// glPushAttrib/glPopAttrib: fixed-depth snapshot restored according to the GL attribute
	// mask (see AttribSnapshot above).
	bool pushAttribState(uint32_t mask);
	bool popAttribState();
	void setStencilOpSeparate(uint32_t face, uint32_t fail, uint32_t depthFail,
		uint32_t pass);

	// Compatibility batch: constant vertex attribs, introspection, GL1 texenv.
	void setConstantAttribute(uint32_t index, uint32_t components, const float *values);
	bool queryVertexAttributeState(uint32_t index, uint32_t pname, int32_t *integerOut,
		float *floatOut, const void **pointerOut);
	void getActiveAttrib(uint32_t program, uint32_t index, int32_t bufferSize,
		int32_t *length, int32_t *size, uint32_t *type, char *name);
	void getActiveUniform(uint32_t program, uint32_t index, int32_t bufferSize,
		int32_t *length, int32_t *size, uint32_t *type, char *name);
	void setTexEnvInteger(uint32_t target, uint32_t pname, int32_t value);
	void setTexEnvFloat(uint32_t target, uint32_t pname, const float *values,
		uint32_t valueCount);
	void getTexEnvInteger(uint32_t target, uint32_t pname, int32_t *value);

	// -- sync ------------------------------------------------------------
	void finish();
	// Flush any pending coalesced GL1 immediate-mode batch into the backend. Needed by
	// paths that submit the backend frame directly (e.g. sgxlDebugFlushFrame()) so pending
	// immediate primitives are recorded before the kick is built. GL draw/clear/readback/
	// finish/flush entry points call this internally as well.
	void flushPendingImmediate();

	// glReadBuffer/glDrawBuffer: default-framebuffer only (GL_BACK default; the other
	// modes are accepted for compatibility and recorded for queries).
	void setReadBuffer(uint32_t mode);
	void setDrawBuffer(uint32_t mode);

	// glReadPixels for the default framebuffer (GL_RGBA/GL_RGB + GL_UNSIGNED_BYTE,
	// GL_PACK_ALIGNMENT/GL_PACK_ROW_LENGTH honoured; other combinations raise
	// GL_INVALID_OPERATION). Reads through IBackend::readPixels.
	// Read RGBA8 pixels from the current DRAW target (display back buffer or bound draw
	// framebuffer) with GL bottom-up row order. Used by glCopyTex*Image2D.
	// Debug helper: dump a texture's backend surface bytes to a file.
	bool debugDumpTexture(uint32_t textureName, const char *path);
	// GL-correct framebuffer blit for off-screen sources: samples the source texture with an
	// internal pass-through program (orientation, scaling and NEAREST/LINEAR filtering handled
	// by the texture unit). Returns false when the blit cannot be performed.
	bool blitFramebufferThroughTexture(uint32_t sourceTexture, uint32_t destinationFramebuffer,
		int32_t srcX0, int32_t srcY0, int32_t srcX1, int32_t srcY1, int32_t dstX0,
		int32_t dstY0, int32_t dstX1, int32_t dstY1, uint32_t filter);
	uint32_t m_blitProgram;
	uint32_t m_blitVbo;
	bool readDrawPixels(int32_t x, int32_t y, int32_t width, int32_t height,
		void *rgbaPixels);
	void readPixels(int32_t x, int32_t y, int32_t width, int32_t height,
		uint32_t format, uint32_t type, void *pixels);
	void flush();

private:

	// Rendering helpers.
	void applyStateForDraw();
	void flushUniformData();
	void flushTextureBindings();
	void drawShader(DrawDesc &desc, uint32_t instanceCount, bool indexed,
		int32_t baseVertex);
	ClientArray resolveClientArray(const ClientArray &array) const;
	void drawFfpArrays(uint32_t mode, int32_t first, uint32_t count, uint32_t instanceCount);
	void drawFfpElements(uint32_t mode, uint32_t count, uint32_t type, const void *indices,
		uint32_t instanceCount);
	// GL1 immediate-mode batching. Consecutive glBegin/glEnd primitives with unchanged draw
	// state accumulate in the ImmediateBuffer and are flushed as one (or a few, when the
	// vertex cap or staging budget requires it) FFP draws. The helpers live in
	// context_draw.cpp; flushPendingImmediate() is also called before every non-immediate
	// draw, clear, readback, finish/flush and frame boundary so recorded order is preserved.
	void drawFfpImmediateVertices(const ImmediateVertex *vertices, uint32_t mode,
		uint32_t vertexCount);
	void drawImmediateBatchVertices(const ImmediateVertex *vertices, uint32_t vertexCount);
	void flushImmediateBatchRange(uint32_t vertexCount, bool resetVertices);
	void captureImmediateBatchState(ImmediateBatchState *out) const;
	bool immediateBatchStateMatchesCurrent() const;
	void applyImmediateBatchState(const ImmediateBatchState &state);
	void resetImmediateBatchState();
	bool buildVertexAttributes(VertexAttributeDesc *attributes, uint32_t *count);
	void fillFfpCommon(FfpDrawDesc *desc) const;

	// GL1 fixed-function render path (FFP shaders through the shader pipeline).
	void fillFfpSnapshot(FfpState *state, uint32_t hasColors) const;
	// GL1 fixed-function primitive expansion: QUADS/QUAD_STRIP/POLYGON (and
	// TRIANGLE_STRIP/FAN) are expanded to a triangle list because the backend emits every
	// draw as a triangle list. Returns the expanded index list (uint16) or, for a plain
	// triangle list, outIndices == 0 and outCount == count.
	bool expandPrimitiveTriangles(uint32_t mode, uint32_t count, int32_t first,
		uint32_t indexType, const void *sourceIndices, uint32_t *outCount,
		const void **outIndices, uint32_t *outMode);
	bool drawFfpThroughProgram(uint32_t mode, int32_t first, uint32_t count,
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
		uint32_t normalSize, uint32_t normalType, const FfpLightingStreams *lighting);
	void updateFfpLightingUniforms(FfpProgramEntry *entry);
	void updateFfpProgramUniforms(FfpProgramEntry *entry, uint32_t hasColors,
		const float *mvpOverride = 0);
	bool clearThroughFfp(uint32_t mask);
public:
	void debugGetImmediateState(uint32_t *active, uint32_t *count,
		uint32_t *mode) const;
private:
	static bool ffpMaskCallback(void *userData, const FfpState &state,
		FfpProgramKey *outKey);
	static bool ffpCompileCallback(void *userData, const FfpState &state,
		const FfpProgramKey &key, ProgramReflection *outReflection,
		CompiledProgram *outVertex, CompiledProgram *outFragment);
	static void ffpReleaseCallback(void *userData, CompiledProgram &program);
	static void *ffpAllocateCallback(void *userData, uint32_t size, uint32_t alignment);
	static void ffpFreeCallback(void *userData, void *pointer);
	void fillFfpAttribute(FfpDrawDesc *desc, uint32_t attribute,
		uint32_t arrayIndex, uint32_t size, uint32_t type, uint32_t stride,
		const void *pointer);
	void fillFfpFromClientArrays(FfpDrawDesc *desc, int32_t first);
	void markAllBindingsDirty();

	// Object helpers (hot per-draw/per-call lookups: inlined).
	BufferObject *getBufferObject(uint32_t name) { return m_buffers.get(name); }
	const BufferObject *getBufferObject(uint32_t name) const { return m_buffers.get(name); }
	TextureObject *getTextureObject(uint32_t name)
	{
		return name == 0 ? &m_defaultTexture : m_textures.get(name);
	}
	const TextureObject *getTextureObject(uint32_t name) const
	{
		return name == 0 ? &m_defaultTexture : m_textures.get(name);
	}
	TextureObject *getBoundTexture(uint32_t unit, uint32_t target)
	{
		if (unit >= kMaxTextureUnits) { return 0; }
		const uint32_t name = (target == GL_TEXTURE_CUBE_MAP) ? m_boundCubeTextures[unit]
			: m_boundTextures[unit];
		return getTextureObject(name);
	}
	const TextureObject *getBoundTexture(uint32_t unit, uint32_t target) const
	{
		if (unit >= kMaxTextureUnits) { return 0; }
		const uint32_t name = (target == GL_TEXTURE_CUBE_MAP) ? m_boundCubeTextures[unit]
			: m_boundTextures[unit];
		return getTextureObject(name);
	}
	uint32_t getBoundTextureName(uint32_t unit, uint32_t target) const
	{
		if (unit >= kMaxTextureUnits) { return 0; }
		return (target == GL_TEXTURE_CUBE_MAP) ? m_boundCubeTextures[unit]
			: m_boundTextures[unit];
	}
	ProgramObject *getProgramObject(uint32_t name) { return m_programs.get(name); }
	const ProgramObject *getProgramObject(uint32_t name) const { return m_programs.get(name); }
	ProgramObject *getCurrentProgramObject()
	{
		return m_currentProgram == 0 ? 0 : m_programs.get(m_currentProgram);
	}
	ShaderObject *getShaderObject(uint32_t name) { return m_shaders.get(name); }
	const ShaderObject *getShaderObject(uint32_t name) const { return m_shaders.get(name); }
	VertexArrayObject *getVertexArrayObject(uint32_t name)
	{
		return name == 0 ? &m_defaultVertexArray : m_vertexArrays.get(name);
	}
	const VertexArrayObject *getVertexArrayObject(uint32_t name) const
	{
		return name == 0 ? &m_defaultVertexArray : m_vertexArrays.get(name);
	}
	VertexArrayObject *currentVertexArrayObject()
	{
		return getVertexArrayObject(m_currentVertexArray);
	}
	const VertexArrayObject *currentVertexArrayObject() const
	{
		return getVertexArrayObject(m_currentVertexArray);
	}
	FramebufferObject *getFramebufferObject(uint32_t name)
	{
		return name == 0 ? &m_defaultFramebuffer : m_framebuffers.get(name);
	}
	RenderbufferObject *getRenderbufferObject(uint32_t name)
	{
		return name != 0 ? m_renderbuffers.get(name) : 0;
	}
	FramebufferObject *currentFramebufferObject()
	{
		return getFramebufferObject(m_drawFramebuffer);
	}
	BufferObject *getBoundBuffer(uint32_t target)
	{
		const uint32_t name = getBoundBufferName(target);
		return name != 0 ? m_buffers.get(name) : &m_defaultBuffer;
	}
	uint32_t getBoundBufferName(uint32_t target) const
	{
		switch (target)
		{
		case GL_ARRAY_BUFFER: return m_arrayBuffer;
		case GL_ELEMENT_ARRAY_BUFFER: return currentVertexArrayObject()->m_elementBuffer;
		case GL_UNIFORM_BUFFER: return m_uniformBuffer; // glBufferData/SubData for UBOs
		case GL_PIXEL_PACK_BUFFER: return m_pixelPackBuffer; // GL_PIXEL_PACK_BUFFER
		case GL_PIXEL_UNPACK_BUFFER: return m_pixelUnpackBuffer; // GL_PIXEL_UNPACK_BUFFER
		default: return 0;
		}
	}
	uint32_t getBoundRenderbufferName() const { return m_currentRenderbuffer; }

	ProgramObject *getProgramForEdit(uint32_t name) { return m_programs.get(name); }
	bool ensureProgramReflection(ProgramObject *program);
	void releaseProgramResources(ProgramObject *program, bool detachShaders = true);
	void releaseShaderResources(ShaderObject *shader);
	void ensureFramebufferBackend(FramebufferObject *framebuffer);
	// Re-sync attached framebuffers after a renderbuffer's storage (and sample count) changes.
	void refreshRenderbufferAttachmentSamples(uint32_t renderbufferName);
	void ensureTextureBackend(TextureObject *texture, int32_t level);

#ifdef SGXL_OPTION_VGL_COMPAT
	// Depth-alias helpers (core/context_objects.cpp). resolveDepthAliasSource validates
	// that the source framebuffer has a depth surface and reports its dimensions for the
	// alias; clearDepthAliasState drops the alias when the app redefines the texture;
	// markDepthAliasesDirty flags aliases whose source framebuffer became the draw target.
	bool resolveDepthAliasSource(uint32_t sourceFramebuffer, uint32_t *outWidth,
		uint32_t *outHeight) const;
	void clearDepthAliasState(TextureObject *texture);
	void markDepthAliasesDirty(uint32_t sourceFramebuffer);
	bool ensureDepthAliasScratch(uint32_t pixels);
	void releaseDepthAliasScratch();
#endif

	// Uniform slot lookup.
	ReflectedUniform *findUniformSlot(ProgramObject *program, int32_t location);
	const ReflectedUniform *findUniformSlot(const ProgramObject *program,
		int32_t location) const;

	// Validation helpers.
	bool validateDrawMode(uint32_t mode) const;
	uint32_t typeToIndexSize(uint32_t type) const;
	bool isTextureTarget(uint32_t target) const;
	TextureObject *boundTextureForTarget(uint32_t target);

	// Query helpers (context_objects.cpp).
	uint32_t allocQueryCounter();
	void freeQueryCounter(uint32_t counterIndex);
	// Resolves an ended occlusion query's hardware counter (submitting pending draws and
	// waiting for GPU completion when wait != 0). Returns false when the result is not yet
	// available and wait == 0 (GL_QUERY_RESULT_NO_WAIT).
	bool finalizeEndedQuery(QueryObject &query, bool wait);
	// GL_PRIMITIVES_GENERATED is a CPU-side count of the draws a query spans; called by the
	// draw paths right before the backend records the draw (glClear is not a draw).
	void trackQueryPrimitives(uint32_t mode, uint32_t count, uint32_t instances);

private:

	Driver *m_driver;
	IBackend *m_backend;
	ShaderPipeline *m_shaderPipeline;

	StateCache m_state;
	MatrixStack m_matrices;
	ClientArrayState m_clientArrays;
	ImmediateBuffer m_immediate;
	// Pending immediate-mode batch: vertices live in m_immediate, the snapshot/primitive
	// count describe the completed primitives waiting to be flushed.
	ImmediateBatchState m_immediateBatchState;
	uint32_t m_immediateBatchActive;
	uint32_t m_immediateBatchMode;
	uint32_t m_immediateBatchPrimitives;

	// GL1 fixed-function shader path: generator (opaque, bridge-owned) + program cache.
	Allocator m_ffpAllocator;
	void *m_ffpGenerator;
	FfpProgramCache m_ffpPrograms;
	uint32_t m_ffpFallbackLogged;
	// Set after repeated FFP compile failures: skip further runtime compile attempts (and
	// the expensive per-frame retry loop) for the rest of the session.
	uint32_t m_ffpRuntimeCompileDisabled;
	// Debug/validation hook: force the pre-FFP backend clear path (background clear object
	// only, no clear draw) so state/terminate/background submission can be tested alone.
	uint32_t m_forceBackendClear;

	ResourceTable<BufferObject, kMaxBufferObjects> m_buffers;
	ResourceTable<TextureObject, kMaxTextureObjects> m_textures;
	ResourceTable<ShaderObject, kMaxShaderObjects> m_shaders;
	ResourceTable<ProgramObject, kMaxProgramObjects> m_programs;
	ResourceTable<VertexArrayObject, kMaxVertexArrayObjects> m_vertexArrays;
	ResourceTable<FramebufferObject, kMaxFramebufferObjects> m_framebuffers;
	ResourceTable<RenderbufferObject, kMaxRenderbufferObjects> m_renderbuffers;
	ResourceTable<SamplerObject, kMaxSamplerObjects> m_samplers;
	ResourceTable<QueryObject, kMaxQueryObjects> m_queries;

	// Objects with GL name 0 ("the default object").
	BufferObject m_defaultBuffer;
	TextureObject m_defaultTexture;
	VertexArrayObject m_defaultVertexArray;
	FramebufferObject m_defaultFramebuffer;
	SamplerObject m_defaultSampler;

	// Active query working state, one slot per GL target (ANY_SAMPLES_PASSED and
	// ANY_SAMPLES_PASSED_CONSERVATIVE share a slot). Kept separate from QueryObject so a
	// deleted-while-active query keeps counting until EndQuery (GL: the name becomes unused
	// immediately but the underlying object stays active), and so the shared hardware
	// counter mode can accumulate per-query sample totals while SAMPLES_PASSED and
	// ANY_SAMPLES_PASSED overlap.
	struct ActiveQueryState
	{
		uint32_t m_name;          // GL name passed to BeginQuery (kept if the name is deleted)
		uint32_t m_target;        // GL target passed to BeginQuery
		uint32_t m_counterIndex;  // own SGX visibility counter index (occlusion targets)
		uint32_t m_mode;          // 0 = own counter, 1 = shared counter (overlap)
		uint32_t m_accumulated;   // raw sample/primitive count accumulated so far
		uint32_t m_live;          // 1 while the QueryObject still exists in m_queries
	};
	ActiveQueryState m_activeQueries[query::kSlotCount];
	// Bitmap of per-query SGX visibility counter indices in use (indices 1..127; index 0 is
	// the shared overlap counter). Counters survive object deletion while still active and
	// are held by a QueryObject until it is deleted/ended as appropriate.
	uint32_t m_queryCounterUsed[4];
	uint32_t m_currentProgram;
	uint32_t m_currentVertexArray;
	// GL2 keeps separate read and draw framebuffer bindings; GL_FRAMEBUFFER sets both.
	uint32_t m_readFramebuffer;
	uint32_t m_drawFramebuffer;

	// GL_PIXEL_UNPACK_BUFFER support: resolves upload data from the bound buffer's shadow
	// copy (data is a byte offset when a PBO is bound). Returns false and sets an error when
	// the source range is invalid; *outData receives the CPU upload pointer.
	bool resolveUnpackBufferData(const void *data, int32_t width, int32_t height,
		uint32_t format, uint32_t type, const void **outData);

	DisplayList m_displayLists[kMaxDisplayListNames];
	uint32_t m_compilingDisplayList;
	uint32_t m_compileAndExecute;
	uint32_t m_compileElementArrayBuffer;
	uint32_t m_displayListBase;
	void resetDisplayLists();
	uint32_t m_currentRenderbuffer;
	uint32_t m_arrayBuffer;
	uint32_t m_uniformBuffer;
	UniformBufferBinding m_uniformBufferBindings[16];
	uint32_t m_pixelPackBuffer;
	uint32_t m_pixelUnpackBuffer;
	// Number of GL1 texture units that feed the FFP textured variant (0..2).
	uint32_t ffpTextureUnitCount() const;
	// First GL texture unit feeding the FFP path (0, or the first bound unit when
	// SGXL_OPTION_UNPURE_TEXCOORDS is enabled).
	uint32_t ffpBaseTextureUnit() const;

	uint32_t m_activeTextureUnit;
	// Global colour table (GL_COLOR_TABLE) for GL_COLOR_INDEX8_EXT textures.
	uint32_t m_colorTableWords[256];
	uint32_t m_colorTableCount;
#ifdef SGXL_OPTION_VGL_COMPAT
	// Depth-alias refresh scratch (internal heap; grown on demand, freed in shutdown()).
	// m_depthAliasReadback holds GL_FLOAT depth rows (GL bottom-up) uploaded as the F32M_R
	// alias; m_depthAliasHalf is the RGBA16F packing scratch allocated alongside it.
	float *m_depthAliasReadback;
	uint16_t *m_depthAliasHalf;
	uint32_t m_depthAliasScratchPixels;
	// Number of live alias textures; lets framebuffer switches and present skip the alias
	// table scans entirely (the common no-alias case).
	uint32_t m_depthAliasCount;
	// Set once a live GXM texture view exists (vglGetGxmTexture / vglSetupTexture). The
	// per-draw view-dirty scan in flushTextureBindings is skipped while this is zero, so the
	// optional vgl* GXM-view feature costs nothing when the application never uses it.
	uint32_t m_gxmViewAnyActive;
#endif
	uint32_t m_boundTextures[kMaxTextureUnits];      // per unit: 2D binding
	uint32_t m_boundCubeTextures[kMaxTextureUnits];  // per unit: cube binding
	uint32_t m_boundSamplers[kMaxTextureUnits];
	uint32_t m_textureBindingDirtyMask;
	uint32_t m_textureParamDirtyMask;
	// Units whose shader sampler is a samplerCube: flushTextureBindings prefers the cube
	// target binding on those units when a 2D texture is also bound.
	uint32_t m_cubeSamplerUnitMask;

	// Draw-side tracking.
	// GL1 fixed-function current values (GL semantics: glColor/glNormal/glTexCoord
	// affect subsequent vertices and the FFP draw descriptor when no array is enabled).
	float m_currentFfpColor[4];
	float m_currentFfpNormal[3];
	float m_currentFfpTexCoord[kMaxVertexTextureUnits][2];
	float m_clipPlanes[7][4];
#ifdef SGXL_OPTION_VGL_COMPAT
	// VitaGL legacy index object (vglIndexPointer + vglDrawObjects).
	// vglBufferData() data pointers per buffer target (used by the vgl*Pointer entry points
	// when the application passes NULL to reference the bound buffer's data pointer).
	const void *m_legacyArrayPointer;
	const void *m_legacyElementPointer;
	const void *m_legacyUniformPointer;
	const void *m_legacyIndexPointer;
	uint32_t m_legacyIndexStride;
	uint32_t m_legacyIndexType;
	uint32_t m_legacyIndexCount;
	uint32_t m_legacyIndexMapped;
#endif
	// Per-light state (index 0..7 = GL_LIGHT0..7).
	float m_lightAmbient[8][4];
	float m_lightDiffuse[8][4];
	float m_lightSpecular[8][4];
	float m_lightPosition[8][4];   // eye space, w = 1 point / 0 directional
	float m_lightAttenuation[8][3]; // constant, linear, quadratic
	float m_lightSpotDirection[8][3];
	float m_lightSpotExponent[8];
	float m_lightSpotCutoff[8];
	float m_lightModelAmbient[4];
	uint32_t m_lightModelLocalViewer;
	uint32_t m_lightModelTwoSide;
	// Per-face material state (0 = front, 1 = back), matching the GL_FRONT/GL_BACK use.
	float m_materialAmbient[2][4];
	float m_materialDiffuse[2][4];
	float m_materialSpecular[2][4];
	float m_materialEmission[2][4];
	float m_materialShininess[2];
	uint32_t m_colorMaterialFace;
	uint32_t m_colorMaterialMode;
	static const uint32_t kg_attribStateStackDepth = 8;
	AttribSnapshot m_attribStateStack[kg_attribStateStackDepth];
	uint32_t m_attribStateStackDepth;
	uint32_t m_shadingMode;
	uint32_t m_boundProgramHandle;
	uint32_t m_vertexAttributesDirty;
	uint32_t m_lastVertexArrayName;
	uint32_t m_lastProgramName;

	TexEnvStateStore m_texEnv;
	uint32_t m_readBuffer;
	uint32_t m_drawBuffer;
	uint32_t m_error;
	uint32_t m_initialized;
	// Expanded triangle indices for non-triangle GL1 primitives (scratch, backend copies
	// the data synchronously inside draw()).
	static const uint32_t kg_maxPrimitiveIndices = 65536;
	uint16_t m_primitiveIndexScratch[kg_maxPrimitiveIndices];
	uint32_t m_displayWidth;
	uint32_t m_displayHeight;
	uint64_t m_frameIndex;
};

} // namespace sgxl

#endif // SGXL_CORE_CONTEXT_H
