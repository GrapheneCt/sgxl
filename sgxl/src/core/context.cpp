#include <stdio.h>
#include "core/context.h"
#include "utils/options.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "backend/driver.h"
#include "core/ffp_generator_bridge.h"
#include "core/gl_extra.h"
#include "core/readback.h"
#include "core/state_queries.h"
#include "sgxl/enums.h"
#include "utils/dbg.h"
#include "utils/mem.h"

namespace sgxl {

namespace {

// Inverse-transpose of the upper 3x3 of a GL column-major modelview matrix, written row-major
// (the same transform used for the FFP normal matrix). Used to bring a glClipPlane equation
// from object space into eye space at call time.
void clipPlaneNormalMatrix(const float *modelviewColumnMajor, float *outRowMajor)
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
		outRowMajor[0] = 1.0f; outRowMajor[1] = 0.0f; outRowMajor[2] = 0.0f;
		outRowMajor[3] = 0.0f; outRowMajor[4] = 1.0f; outRowMajor[5] = 0.0f;
		outRowMajor[6] = 0.0f; outRowMajor[7] = 0.0f; outRowMajor[8] = 1.0f;
		return;
	}
	const float inv = 1.0f / det;
	const float i00 = c00 * inv, i01 = c01 * inv, i02 = c02 * inv;
	const float i10 = -(m01 * m22 - m02 * m21) * inv;
	const float i11 = (m00 * m22 - m02 * m20) * inv;
	const float i12 = -(m00 * m21 - m01 * m20) * inv;
	const float i20 = (m01 * m12 - m02 * m11) * inv;
	const float i21 = -(m00 * m12 - m02 * m10) * inv;
	const float i22 = (m00 * m11 - m01 * m10) * inv;
	// Row r of the inverse-transpose is column r of the inverse.
	outRowMajor[0] = i00; outRowMajor[1] = i10; outRowMajor[2] = i20;
	outRowMajor[3] = i01; outRowMajor[4] = i11; outRowMajor[5] = i21;
	outRowMajor[6] = i02; outRowMajor[7] = i12; outRowMajor[8] = i22;
}

} // namespace

void Context::initialize(Driver *driver, IBackend *backend, ShaderPipeline *shaderPipeline,
	const ContextConfig &config)
{
	m_driver = driver;
	m_backend = backend;
	m_shaderPipeline = shaderPipeline;

	m_state.reset();
	m_matrices.reset();
	m_clientArrays.reset();
	for (uint32_t plane = 0; plane < 7u; plane++)
	{
		m_clipPlanes[plane][0] = 0.0f;
		m_clipPlanes[plane][1] = 0.0f;
		m_clipPlanes[plane][2] = 0.0f;
		m_clipPlanes[plane][3] = 1.0f;
	}
	m_attribStateStackDepth = 0u;
#ifdef SGXL_OPTION_VGL_COMPAT
	m_legacyIndexPointer = 0;
	m_legacyIndexStride = 2u;
	m_legacyIndexType = GL_UNSIGNED_SHORT;
	m_legacyIndexCount = 0u;
	m_legacyIndexMapped = 0u;
#endif
	{
		const float defaultLightAmbient[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
		const float defaultLightDiffuse[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
		const float defaultLightSpecular[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
		const float defaultLightPosition[4] = { 0.0f, 0.0f, 1.0f, 0.0f };
		const float defaultAttenuation[3] = { 1.0f, 0.0f, 0.0f };
		for (uint32_t light = 0; light < 8u; light++)
		{
			for (uint32_t i = 0; i < 4u; i++)
			{
				m_lightAmbient[light][i] = defaultLightAmbient[i];
				m_lightDiffuse[light][i] = defaultLightDiffuse[i];
				m_lightSpecular[light][i] = defaultLightSpecular[i];
				m_lightPosition[light][i] = defaultLightPosition[i];
			}
			m_lightAttenuation[light][0] = defaultAttenuation[0];
			m_lightAttenuation[light][1] = defaultAttenuation[1];
			m_lightAttenuation[light][2] = defaultAttenuation[2];
			m_lightSpotDirection[light][0] = 0.0f;
			m_lightSpotDirection[light][1] = 0.0f;
			m_lightSpotDirection[light][2] = -1.0f;
			m_lightSpotExponent[light] = 0.0f;
			m_lightSpotCutoff[light] = 180.0f;
		}
		m_lightModelAmbient[0] = 0.2f;
		m_lightModelAmbient[1] = 0.2f;
		m_lightModelAmbient[2] = 0.2f;
		m_lightModelAmbient[3] = 1.0f;
		m_lightModelLocalViewer = 0u;
		m_lightModelTwoSide = 0u;
		for (uint32_t face = 0; face < 2u; face++)
		{
			const float defaultMaterialAmbient[4] = { 0.2f, 0.2f, 0.2f, 1.0f };
			const float defaultMaterialDiffuse[4] = { 0.8f, 0.8f, 0.8f, 1.0f };
			const float defaultMaterialSpecular[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			const float defaultMaterialEmission[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			for (uint32_t i = 0; i < 4u; i++)
			{
				m_materialAmbient[face][i] = defaultMaterialAmbient[i];
				m_materialDiffuse[face][i] = defaultMaterialDiffuse[i];
				m_materialSpecular[face][i] = defaultMaterialSpecular[i];
				m_materialEmission[face][i] = defaultMaterialEmission[i];
			}
			m_materialShininess[face] = 0.0f;
		}
		m_colorMaterialFace = GL_FRONT_AND_BACK;
		m_colorMaterialMode = GL_AMBIENT_AND_DIFFUSE;
	}

	m_immediate.initialize(config.m_immediateBufferSize);
	resetImmediateBatchState();

	// GL1 fixed-function render path: generator bridge + per-state program cache.
	m_ffpAllocator.m_allocate = &Context::ffpAllocateCallback;
	m_ffpAllocator.m_free = &Context::ffpFreeCallback;
	m_ffpAllocator.m_userData = this;
	m_ffpGenerator = createFfpGenerator(m_ffpAllocator);
	if (m_ffpGenerator != 0 && !initializeFfpGenerator(m_ffpGenerator, m_ffpAllocator))
	{
		SGXL_LOG_WARN("sgxl: FFP generator initialization failed");
		destroyFfpGenerator(m_ffpGenerator, m_ffpAllocator);
		m_ffpGenerator = 0;
	}
	m_ffpFallbackLogged = 0;
	m_ffpRuntimeCompileDisabled = 0;
	m_forceBackendClear = 0;
	resetTexEnvState(&m_texEnv);
	m_readBuffer = GL_BACK;
	m_drawBuffer = GL_BACK;
	if (m_backend != 0 && m_shaderPipeline != 0 && m_ffpGenerator != 0)
	{
		FfpProgramCacheConfig cacheConfig;
		memset(&cacheConfig, 0, sizeof(cacheConfig));
		cacheConfig.m_backend = m_backend;
		cacheConfig.m_mask = &Context::ffpMaskCallback;
		cacheConfig.m_compile = &Context::ffpCompileCallback;
		cacheConfig.m_releaseCompiled = &Context::ffpReleaseCallback;
		cacheConfig.m_userData = this;
		cacheConfig.m_allocate = &Context::ffpAllocateCallback;
		cacheConfig.m_free = &Context::ffpFreeCallback;
		cacheConfig.m_allocatorUserData = this;
		cacheConfig.m_capacity = 16;
		if (!m_ffpPrograms.initialize(cacheConfig))
		{
			SGXL_LOG_WARN("sgxl: FFP program cache initialization failed");
		}
	}

	m_buffers.reset();
	m_textures.reset();
	m_shaders.reset();
	m_programs.reset();
	m_vertexArrays.reset();
	m_framebuffers.reset();
	m_renderbuffers.reset();
	m_samplers.reset();
	m_queries.reset();
	// Query state is not part of the trivially-zeroed singleton contract: reset it here so a
	// re-initialized context never inherits stale active/counter state.
	memset(m_activeQueries, 0, sizeof(m_activeQueries));
	memset(m_queryCounterUsed, 0, sizeof(m_queryCounterUsed));

	memset(&m_defaultBuffer, 0, sizeof(m_defaultBuffer));
	memset(&m_defaultTexture, 0, sizeof(m_defaultTexture));
	memset(&m_defaultVertexArray, 0, sizeof(m_defaultVertexArray));
	memset(&m_defaultFramebuffer, 0, sizeof(m_defaultFramebuffer));
	memset(&m_defaultSampler, 0, sizeof(m_defaultSampler));

	m_defaultTexture.m_target = GL_TEXTURE_2D;
	m_defaultTexture.m_minFilter = GL_NEAREST_MIPMAP_LINEAR;
	m_defaultTexture.m_magFilter = GL_LINEAR;
	m_defaultTexture.m_wrapS = GL_REPEAT;
	m_defaultTexture.m_wrapT = GL_REPEAT;
	m_defaultTexture.m_useMips = 0;
#ifdef SGXL_OPTION_UNPURE_TEXTURES
	m_defaultTexture.m_mipStart = -1;
#endif

	m_defaultSampler.m_minFilter = GL_NEAREST_MIPMAP_LINEAR;
	m_defaultSampler.m_magFilter = GL_LINEAR;
	m_defaultSampler.m_wrapS = GL_REPEAT;
	m_defaultSampler.m_wrapT = GL_REPEAT;

	m_currentProgram = 0;
#ifdef SGXL_OPTION_VGL_COMPAT
	m_legacyArrayPointer = 0;
	m_legacyElementPointer = 0;
	m_legacyUniformPointer = 0;
#endif
	m_currentVertexArray = 0;
	m_readFramebuffer = 0;
	m_drawFramebuffer = 0;
	resetDisplayLists();
	m_pixelPackBuffer = 0;
	m_pixelUnpackBuffer = 0;
	m_blitProgram = 0;
	m_blitVbo = 0;
	m_currentRenderbuffer = 0;
	m_arrayBuffer = 0;
	m_activeTextureUnit = 0;
	for (uint32_t i = 0; i < kMaxTextureUnits; i++)
	{
		m_boundTextures[i] = 0;
		m_boundCubeTextures[i] = 0;
		m_boundSamplers[i] = 0;
	}
	m_textureBindingDirtyMask = 0xFFFFFFFFu;
	m_textureParamDirtyMask = 0;
	m_cubeSamplerUnitMask = 0u;
	m_colorTableCount = 0;
	memset(m_colorTableWords, 0, sizeof(m_colorTableWords));
#ifdef SGXL_OPTION_VGL_COMPAT
	// Depth-alias refresh scratch is allocated lazily; a re-initialized context starts empty.
	m_depthAliasReadback = 0;
	m_depthAliasHalf = 0;
	m_depthAliasScratchPixels = 0;
	m_depthAliasCount = 0;
	m_gxmViewAnyActive = 0;
#endif

	m_currentFfpColor[0] = 1.0f;
	m_currentFfpColor[1] = 1.0f;
	m_currentFfpColor[2] = 1.0f;
	m_currentFfpColor[3] = 1.0f;
	m_currentFfpNormal[0] = 0.0f;
	m_currentFfpNormal[1] = 0.0f;
	m_currentFfpNormal[2] = 1.0f;
	for (uint32_t i = 0; i < kMaxVertexTextureUnits; i++)
	{
		m_currentFfpTexCoord[i][0] = 0.0f;
		m_currentFfpTexCoord[i][1] = 0.0f;
	}
	m_shadingMode = GL_SMOOTH;

	m_boundProgramHandle = 0;
	m_vertexAttributesDirty = 1;
	m_lastVertexArrayName = 0xFFFFFFFFu;
	m_lastProgramName = 0xFFFFFFFFu;

	m_error = GL_NO_ERROR;
	m_displayWidth = config.m_width != 0 ? config.m_width : 960;
	m_displayHeight = config.m_height != 0 ? config.m_height : 544;
	m_frameIndex = 0;

	m_defaultFramebuffer.m_width = m_displayWidth;
	m_defaultFramebuffer.m_height = m_displayHeight;

	m_state.getViewport().m_width = (int32_t)m_displayWidth;
	m_state.getViewport().m_height = (int32_t)m_displayHeight;
	m_state.getScissor().m_width = (int32_t)m_displayWidth;
	m_state.getScissor().m_height = (int32_t)m_displayHeight;

	m_initialized = 1;
	SGXL_LOG_INFO("sgxl::Context: initialized (%ux%u, immediate buffer %u bytes, backend %s)",
		m_displayWidth, m_displayHeight, config.m_immediateBufferSize,
		(m_backend != 0 && m_backend->isInitialized()) ? "available" : "null");
}

void Context::shutdown()
{
	if (m_initialized == 0)
	{
		return;
	}

	// Release every live GL object. Programs go first: they own pipeline binaries and
	// backend program handles that must be destroyed before shaders/context state.
	for (uint32_t i = 0; i < kMaxProgramObjects; i++)
	{
		const uint32_t name = m_programs.getNameAt(i);
		if (name != 0)
		{
			ProgramObject *program = m_programs.get(name);
			if (program != 0)
			{
				releaseProgramResources(program);
			}
			m_programs.remove(name);
		}
	}
	for (uint32_t i = 0; i < kMaxShaderObjects; i++)
	{
		const uint32_t name = m_shaders.getNameAt(i);
		if (name != 0)
		{
			releaseShaderResources(m_shaders.get(name));
			m_shaders.remove(name);
		}
	}
	for (uint32_t i = 0; i < kMaxBufferObjects; i++)
	{
		const uint32_t name = m_buffers.getNameAt(i);
		if (name != 0)
		{
			BufferObject *buffer = m_buffers.get(name);
			if (buffer != 0)
			{
				if (buffer->m_backendHandle != 0 && m_backend != 0)
				{
					m_backend->destroyBuffer(buffer->m_backendHandle);
				}
				if (buffer->m_shadow != 0)
				{
					mem::deallocate(buffer->m_shadow);
				}
			}
			m_buffers.remove(name);
		}
	}
	for (uint32_t i = 0; i < kMaxTextureObjects; i++)
	{
		const uint32_t name = m_textures.getNameAt(i);
		if (name != 0)
		{
			TextureObject *texture = m_textures.get(name);
			if (texture != 0 && texture->m_backendHandle != 0 && m_backend != 0)
			{
				m_backend->destroyTexture(texture->m_backendHandle);
			}
			m_textures.remove(name);
		}
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	m_depthAliasCount = 0;
	m_gxmViewAnyActive = 0;
#endif
	for (uint32_t i = 0; i < kMaxFramebufferObjects; i++)
	{
		const uint32_t name = m_framebuffers.getNameAt(i);
		if (name != 0)
		{
			FramebufferObject *framebuffer = m_framebuffers.get(name);
			if (framebuffer != 0 && framebuffer->m_backendHandle != 0 && m_backend != 0)
			{
				m_backend->destroyFramebuffer(framebuffer->m_backendHandle);
			}
			m_framebuffers.remove(name);
		}
	}

	m_immediate.shutdown();
	resetImmediateBatchState();
	m_ffpPrograms.shutdown();
	if (m_ffpGenerator != 0)
	{
		destroyFfpGenerator(m_ffpGenerator, m_ffpAllocator);
		m_ffpGenerator = 0;
	}

	if (m_defaultTexture.m_backendHandle != 0 && m_backend != 0)
	{
		m_backend->destroyTexture(m_defaultTexture.m_backendHandle);
	}
	if (m_defaultBuffer.m_backendHandle != 0 && m_backend != 0)
	{
		m_backend->destroyBuffer(m_defaultBuffer.m_backendHandle);
	}
	if (m_defaultBuffer.m_shadow != 0)
	{
		mem::deallocate(m_defaultBuffer.m_shadow);
	}

	memset(&m_defaultBuffer, 0, sizeof(m_defaultBuffer));
	memset(&m_defaultTexture, 0, sizeof(m_defaultTexture));
	memset(&m_defaultVertexArray, 0, sizeof(m_defaultVertexArray));
	memset(&m_defaultFramebuffer, 0, sizeof(m_defaultFramebuffer));
	memset(&m_defaultSampler, 0, sizeof(m_defaultSampler));

	// Stop hardware visibility counting for any query that is still active and release the
	// query bookkeeping (the backend owns the counter buffer and is torn down separately).
	if (m_backend != 0)
	{
		m_backend->setQueryVisibility(query::kNoCounterIndex, 0u);
	}
	memset(m_activeQueries, 0, sizeof(m_activeQueries));
	memset(m_queryCounterUsed, 0, sizeof(m_queryCounterUsed));
	m_queries.reset();
#ifdef SGXL_OPTION_VGL_COMPAT
	releaseDepthAliasScratch();
#endif

	m_backend = 0;
	m_driver = 0;
	m_shaderPipeline = 0;
	m_initialized = 0;
}

void Context::debugGetImmediateState(uint32_t *active, uint32_t *count,
	uint32_t *mode) const
{
	if (active != 0)
	{
		*active = m_immediate.isActive() ? 1u : 0u;
	}
	if (count != 0)
	{
		*count = m_immediate.getVertexCount();
	}
	if (mode != 0)
	{
		*mode = m_immediate.getMode();
	}
}

// ---------------------------------------------------------------------------
// State setters
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Clear
// ---------------------------------------------------------------------------

void Context::clear(uint32_t mask)
{
	if (m_backend == 0)
	{
		return;
	}
	// Any pending immediate-mode batch was emitted before this clear: glClear must be
	// ordered after the draws that preceded it (the FFP clear path records a draw).
	flushPendingImmediate();

	// GL-correct colour clear: a full-screen flat-colour triangle through the normal
	// FFP draw path (the ProgramLayer background/clear bundle cannot carry an arbitrary
	// glClearColor). The clear is part of the same backend frame as the following
	// draws; if the FFP path is unavailable fall back to IBackend::clear silently.
	// Colour, depth and stencil clears all go through the FFP clear triangle when available
	// (the stencil path writes glClearStencil with ALWAYS/REPLACE and masks colour/depth writes
	// off). The ISP background-stencil fallback below is used only when that path is unavailable.
	const bool ffpClearAttempt =
		(mask & (GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT |
			GL_STENCIL_BUFFER_BIT)) != 0 &&
		m_forceBackendClear == 0;
	bool ffpClearOk = false;
	if ((mask & GL_COLOR_BUFFER_BIT) != 0 && m_backend != 0)
	{
		const ClearState &clearState = m_state.getClear();
		m_backend->setPendingClearColour(clearState.m_red, clearState.m_green,
			clearState.m_blue, clearState.m_alpha);
	}
	if (ffpClearAttempt)
	{
		ffpClearOk = clearThroughFfp(mask);
		static uint32_t s_clearPathLogs = 0u;
		if (s_clearPathLogs < 12u)
		{
			SGXL_LOG_INFO("sgxl: glClear path: ffpClear=%u mask=0x%X", ffpClearOk ? 1u : 0u,
				mask);
			s_clearPathLogs++;
		}
	}
	if ((mask & (GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT |
			GL_STENCIL_BUFFER_BIT)) != 0 &&
		m_forceBackendClear == 0 && ffpClearOk)
	{
		mask &= ~(uint32_t)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT |
			GL_STENCIL_BUFFER_BIT);
		if (mask == 0)
		{
			return;
		}
	}
	if ((mask & (uint32_t)GL_STENCIL_BUFFER_BIT) != 0u && m_backend != 0)
	{
		// Fallback when the FFP clear path is unavailable: initialise stencil tiles from the
		// ISP background stencil value (glClearStencil, 8 bits) on the next kick.
		m_backend->markStencilCleared((uint32_t)m_state.getClear().m_stencil & 0xFFu,
			m_state.getScissor().m_enabled != 0u);
		mask &= ~(uint32_t)GL_STENCIL_BUFFER_BIT;
		if (mask == 0)
		{
			return;
		}
	}

	applyStateForDraw();

	ClearDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_mask = mask;
	const ClearState &clearState = m_state.getClear();
	desc.m_color[0] = clearState.m_red;
	desc.m_color[1] = clearState.m_green;
	desc.m_color[2] = clearState.m_blue;
	desc.m_color[3] = clearState.m_alpha;
	desc.m_depth = clearState.m_depth;
	desc.m_stencil = clearState.m_stencil;
	m_backend->clear(desc);
}

// ---------------------------------------------------------------------------
// GL1 matrix stack
// ---------------------------------------------------------------------------

bool Context::setMatrixMode(uint32_t mode)
{
	if (!m_matrices.setMode(mode))
	{
		setError(GL_INVALID_ENUM);
		return false;
	}
	return true;
}

void Context::loadIdentity()
{
	m_matrices.loadIdentity();
}

void Context::loadMatrixf(const float *matrix)
{
	if (matrix == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	m_matrices.load(matrix);
}

void Context::loadMatrixd(const double *matrix)
{
	if (matrix == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	float values[16];
	for (uint32_t i = 0; i < 16; i++)
	{
		values[i] = (float)matrix[i];
	}
	m_matrices.load(values);
}

void Context::multMatrixf(const float *matrix)
{
	if (matrix == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	m_matrices.mult(matrix);
}

void Context::multMatrixd(const double *matrix)
{
	if (matrix == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	float values[16];
	for (uint32_t i = 0; i < 16; i++)
	{
		values[i] = (float)matrix[i];
	}
	m_matrices.mult(values);
}

bool Context::pushMatrix()
{
	if (!m_matrices.push())
	{
		setError(GL_STACK_OVERFLOW);
		return false;
	}
	return true;
}

bool Context::popMatrix()
{
	if (!m_matrices.pop())
	{
		setError(GL_STACK_UNDERFLOW);
		return false;
	}
	return true;
}

void Context::translatef(float x, float y, float z)
{
	m_matrices.translate(x, y, z);
}

void Context::translated(double x, double y, double z)
{
	m_matrices.translate((float)x, (float)y, (float)z);
}

void Context::rotatef(float angle, float x, float y, float z)
{
	m_matrices.rotate(angle, x, y, z);
}

void Context::rotated(double angle, double x, double y, double z)
{
	m_matrices.rotate((float)angle, (float)x, (float)y, (float)z);
}

void Context::scalef(float x, float y, float z)
{
	m_matrices.scale(x, y, z);
}

void Context::scaled(double x, double y, double z)
{
	m_matrices.scale((float)x, (float)y, (float)z);
}

void Context::orthof(float left, float right, float bottom, float top, float nearZ,
	float farZ)
{
	math::Mat4 matrix = makeOrtho(left, right, bottom, top, nearZ, farZ);
	float values[16];
	MatrixStack::toFloats(matrix, values);
	m_matrices.mult(values);
}

void Context::orthod(double left, double right, double bottom, double top, double nearZ,
	double farZ)
{
	orthof((float)left, (float)right, (float)bottom, (float)top, (float)nearZ, (float)farZ);
}

void Context::frustumf(float left, float right, float bottom, float top, float nearZ,
	float farZ)
{
	math::Mat4 matrix = makeFrustum(left, right, bottom, top, nearZ, farZ);
	float values[16];
	MatrixStack::toFloats(matrix, values);
	m_matrices.mult(values);
}

void Context::frustumd(double left, double right, double bottom, double top, double nearZ,
	double farZ)
{
	frustumf((float)left, (float)right, (float)bottom, (float)top, (float)nearZ, (float)farZ);
}

void Context::perspective(double fovyDegrees, double aspect, double nearZ, double farZ)
{
	math::Mat4 matrix = makePerspective((float)fovyDegrees, (float)aspect, (float)nearZ,
		(float)farZ);
	float values[16];
	MatrixStack::toFloats(matrix, values);
	m_matrices.mult(values);
}

void Context::lookAt(double eyeX, double eyeY, double eyeZ, double centerX, double centerY,
	double centerZ, double upX, double upY, double upZ)
{
	math::Mat4 matrix = makeLookAt((float)eyeX, (float)eyeY, (float)eyeZ, (float)centerX,
		(float)centerY, (float)centerZ, (float)upX, (float)upY, (float)upZ);
	float values[16];
	MatrixStack::toFloats(matrix, values);
	m_matrices.mult(values);
}

// ---------------------------------------------------------------------------
// Getters
// ---------------------------------------------------------------------------

void Context::getIntegerv(uint32_t pname, int32_t *data) const
{
	if (data == 0)
	{
		return;
	}

	// Limit/capability queries (GL_MAX_*, GL_NUM_*_BINARY_FORMATS, GL_MAJOR_VERSION, ...):
	// resolved from the backend capabilities by the host-testable limit table before the
	// per-state switch.
	{
		QueryLimits limits;
		if (m_backend != 0)
		{
			const BackendCaps &caps = m_backend->getCaps();
			limits.m_maxTextureSize = caps.m_maxTextureSize;
			limits.m_maxRenderTargetSize = caps.m_maxRenderTargetSize;
			limits.m_maxVertexAttributes = caps.m_maxVertexAttributes;
			limits.m_maxTextureUnits = caps.m_maxTextureUnits;
			limits.m_maxVertexTextureUnits = caps.m_maxVertexTextureUnits;
			limits.m_maxVertexUniformVectors = caps.m_maxVertexUniformVectors;
			limits.m_maxFragmentUniformVectors = caps.m_maxFragmentUniformVectors;
		}
		else
		{
			limits.m_maxTextureSize = 4096;
			limits.m_maxRenderTargetSize = 4096;
			limits.m_maxVertexAttributes = kMaxVertexAttributes;
			limits.m_maxTextureUnits = kMaxTextureUnits;
			limits.m_maxVertexTextureUnits = kMaxTextureUnits;
			limits.m_maxVertexUniformVectors = 256;
			limits.m_maxFragmentUniformVectors = 256;
		}
		int32_t limitValues[4] = { 0, 0, 0, 0 };
		if (queryLimitValue(limits, pname, limitValues))
		{
			const uint32_t components = queryComponentCount(pname);
			for (uint32_t i = 0; i < components && i < 4u; i++)
			{
				data[i] = limitValues[i];
			}
			return;
		}
	}

	// Capability enables queried through the integer/float families (GL_BLEND, GL_ALPHA_TEST,
	// GL_LIGHTING, GL_FOG, GL_LIGHT0..7, GL_CLIP_PLANE0..5, GL_TEXTURE_*, ...).
	{
		const int32_t capability = StateCache::capabilityFromEnum(pname);
		if (capability >= 0)
		{
			data[0] = m_state.isCapabilityEnabled((uint32_t)capability) ? 1 : 0;
			return;
		}
	}

	switch (pname)
	{
	case GL_PROGRAM_BINARY_FORMATS: // portable source-based format id
		data[0] = 0x53584C31; // 'SXL1' (kProgramBinaryFormat / glGetProgramBinary)
		return;
	case GL_SHADER_BINARY_FORMATS:
		// GL_NUM_SHADER_BINARY_FORMATS is 0; the list query succeeds without writing.
		return;
	case GL_VERTEX_ARRAY:
	case GL_COLOR_ARRAY:
	case GL_NORMAL_ARRAY:
	case GL_TEXTURE_COORD_ARRAY:
		data[0] = m_clientArrays.isArrayEnabled(pname) ? 1 : 0;
		return;
	case GL_VERTEX_ARRAY_SIZE:
		data[0] = (int32_t)m_clientArrays.getVertexArray().m_size;
		return;
	case GL_VERTEX_ARRAY_TYPE:
		data[0] = (int32_t)m_clientArrays.getVertexArray().m_type;
		return;
	case GL_VERTEX_ARRAY_STRIDE:
		data[0] = (int32_t)m_clientArrays.getVertexArray().m_stride;
		return;
	case GL_COLOR_ARRAY_SIZE:
		data[0] = (int32_t)m_clientArrays.getColorArray().m_size;
		return;
	case GL_COLOR_ARRAY_TYPE:
		data[0] = (int32_t)m_clientArrays.getColorArray().m_type;
		return;
	case GL_COLOR_ARRAY_STRIDE:
		data[0] = (int32_t)m_clientArrays.getColorArray().m_stride;
		return;
	case GL_NORMAL_ARRAY_TYPE:
		data[0] = (int32_t)m_clientArrays.getNormalArray().m_type;
		return;
	case GL_NORMAL_ARRAY_STRIDE:
		data[0] = (int32_t)m_clientArrays.getNormalArray().m_stride;
		return;
	case GL_TEXTURE_COORD_ARRAY_SIZE:
		data[0] = (int32_t)m_clientArrays.getTexCoordArray(
			m_clientArrays.getClientActiveTextureUnit()).m_size;
		return;
	case GL_TEXTURE_COORD_ARRAY_TYPE:
		data[0] = (int32_t)m_clientArrays.getTexCoordArray(
			m_clientArrays.getClientActiveTextureUnit()).m_type;
		return;
	case GL_TEXTURE_COORD_ARRAY_STRIDE:
		data[0] = (int32_t)m_clientArrays.getTexCoordArray(
			m_clientArrays.getClientActiveTextureUnit()).m_stride;
		return;
	case GL_CLIENT_ACTIVE_TEXTURE:
		data[0] = (int32_t)(GL_TEXTURE0 + m_clientArrays.getClientActiveTextureUnit());
		return;
	case GL_MATRIX_MODE:
		data[0] = (int32_t)m_matrices.getMode();
		return;
	case GL_SHADE_MODEL:
		data[0] = (int32_t)m_shadingMode;
		return;
	case GL_STENCIL_CLEAR_VALUE:
		data[0] = m_state.getClear().m_stencil;
		return;
	case GL_ALPHA_TEST_REF:
		data[0] = (int32_t)m_state.getAlphaTest().m_ref;
		return;
	case GL_BLEND_SRC:
		data[0] = (int32_t)m_state.getBlend().m_srcFactorRgb;
		return;
	case GL_BLEND_DST:
		data[0] = (int32_t)m_state.getBlend().m_dstFactorRgb;
		return;
	// GL_BLEND_EQUATION (0x8009) is an alias of GL_BLEND_EQUATION_RGB (same enum value),
	// handled by the existing RGB case below.
	case GL_PROGRAM_ERROR_POSITION_ARB:
		data[0] = -1;
		return;
	case GL_VIEWPORT:
		data[0] = m_state.getViewport().m_x;
		data[1] = m_state.getViewport().m_y;
		data[2] = m_state.getViewport().m_width;
		data[3] = m_state.getViewport().m_height;
		return;
	case GL_SCISSOR_BOX:
		data[0] = m_state.getScissor().m_x;
		data[1] = m_state.getScissor().m_y;
		data[2] = m_state.getScissor().m_width;
		data[3] = m_state.getScissor().m_height;
		return;
	case GL_NUM_COMPRESSED_TEXTURE_FORMATS:
		// Native hardware compressed formats (ETC1 + S3TC/DXT) plus the CPU-decoded ones
		// (ETC2/EAC, ATITC) that VitaGL also supports.
		data[0] = 27;
		return;
	case GL_COMPRESSED_TEXTURE_FORMATS:
		data[0] = GL_ETC1_RGB8_OES;
		data[1] = GL_COMPRESSED_RGB_S3TC_DXT1_EXT;
		data[2] = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
		data[3] = GL_COMPRESSED_RGBA_S3TC_DXT3_EXT;
		data[4] = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT;
		data[5] = GL_COMPRESSED_RGBA8_ETC2_EAC;
		data[6] = GL_ATC_RGB_AMD;
		data[7] = GL_ATC_RGBA_EXPLICIT_ALPHA_AMD;
		data[8] = GL_ATC_RGBA_INTERPOLATED_ALPHA_AMD;
		data[9] = GL_COMPRESSED_RED_RGTC1;
		data[10] = GL_COMPRESSED_RG_RGTC2;
		// GL_OES_compressed_paletted_texture (P4/P8 hardware palette formats).
		data[11] = GL_PALETTE4_RGB8_OES;
		data[12] = GL_PALETTE4_RGBA8_OES;
		data[13] = GL_PALETTE4_R5_G6_B5_OES;
		data[14] = GL_PALETTE4_RGBA4_OES;
		data[15] = GL_PALETTE4_RGB5_A1_OES;
		data[16] = GL_PALETTE8_RGB8_OES;
		data[17] = GL_PALETTE8_RGBA8_OES;
		data[18] = GL_PALETTE8_R5_G6_B5_OES;
		data[19] = GL_PALETTE8_RGBA4_OES;
		data[20] = GL_PALETTE8_RGB5_A1_OES;
		// GL_IMG_texture_compression_pvrtc (V1 + V2 2/4bpp; VitaGL lists all six).
		data[21] = GL_COMPRESSED_RGB_PVRTC_4BPPV1_IMG;
		data[22] = GL_COMPRESSED_RGB_PVRTC_2BPPV1_IMG;
		data[23] = GL_COMPRESSED_RGBA_PVRTC_4BPPV1_IMG;
		data[24] = GL_COMPRESSED_RGBA_PVRTC_2BPPV1_IMG;
		data[25] = GL_COMPRESSED_RGBA_PVRTC_2BPPV2_IMG;
		data[26] = GL_COMPRESSED_RGBA_PVRTC_4BPPV2_IMG;
		return;
	case GL_MAX_TEXTURE_SIZE:
		data[0] = m_backend != 0 ? (int32_t)m_backend->getCaps().m_maxTextureSize : 4096;
		return;
	case GL_MAX_RENDERBUFFER_SIZE:
		data[0] = m_backend != 0 ? (int32_t)m_backend->getCaps().m_maxRenderTargetSize : 4096;
		return;
	case GL_MAX_VERTEX_ATTRIBS:
		data[0] = m_backend != 0 ? (int32_t)m_backend->getCaps().m_maxVertexAttributes
			: (int32_t)kMaxVertexAttributes;
		return;
	case GL_MAX_COLOR_ATTACHMENTS: // VitaGL-compatible single colour attachment
	case GL_MAX_DRAW_BUFFERS:
		data[0] = 1;
		return;
	case GL_MAX_TEXTURE_IMAGE_UNITS:
	case GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS:
		data[0] = m_backend != 0 ? (int32_t)m_backend->getCaps().m_maxTextureUnits
			: (int32_t)kMaxTextureUnits;
		return;
	case GL_MAX_VERTEX_UNIFORM_VECTORS:
		data[0] = m_backend != 0 ? (int32_t)m_backend->getCaps().m_maxVertexUniformVectors : 256;
		return;
	case GL_MAX_FRAGMENT_UNIFORM_VECTORS:
		data[0] = m_backend != 0 ? (int32_t)m_backend->getCaps().m_maxFragmentUniformVectors : 256;
		return;
	case GL_CURRENT_PROGRAM:
		data[0] = (int32_t)m_currentProgram;
		return;
	case GL_ACTIVE_TEXTURE:
		data[0] = (int32_t)(GL_TEXTURE0 + m_activeTextureUnit);
		return;
	case GL_ARRAY_BUFFER_BINDING:
		data[0] = (int32_t)m_arrayBuffer;
		return;
	case GL_ELEMENT_ARRAY_BUFFER_BINDING:
		data[0] = (int32_t)currentVertexArrayObject()->m_elementBuffer;
		return;
	case GL_TEXTURE_BINDING_2D:
		data[0] = (int32_t)m_boundTextures[m_activeTextureUnit];
		return;
	case GL_TEXTURE_BINDING_CUBE_MAP:
		data[0] = (int32_t)m_boundCubeTextures[m_activeTextureUnit];
		return;
	case GL_FRAMEBUFFER_BINDING: /* == GL_DRAW_FRAMEBUFFER_BINDING */
		data[0] = (int32_t)m_drawFramebuffer;
		return;
	case GL_READ_FRAMEBUFFER_BINDING:
		data[0] = (int32_t)m_readFramebuffer;
		return;
	case GL_RENDERBUFFER_BINDING:
		data[0] = (int32_t)m_currentRenderbuffer;
		return;
	case GL_SAMPLER_BINDING:
		data[0] = (int32_t)m_boundSamplers[m_activeTextureUnit];
		return;
	case GL_VERTEX_ARRAY_BINDING_OES:
		data[0] = (int32_t)m_currentVertexArray;
		return;
	case GL_UNPACK_ALIGNMENT:
		data[0] = m_state.getPixelStore().m_unpackAlignment;
		return;
	case GL_PACK_ALIGNMENT:
		data[0] = m_state.getPixelStore().m_packAlignment;
		return;
	case GL_PACK_ROW_LENGTH:
		data[0] = m_state.getPixelStore().m_packRowLength;
		return;
	case GL_PACK_SKIP_ROWS:
		data[0] = m_state.getPixelStore().m_packSkipRows;
		return;
	case GL_PACK_SKIP_PIXELS:
		data[0] = m_state.getPixelStore().m_packSkipPixels;
		return;
	case GL_UNPACK_ROW_LENGTH:
		data[0] = m_state.getPixelStore().m_unpackRowLength;
		return;
	case GL_UNPACK_SKIP_ROWS:
		data[0] = m_state.getPixelStore().m_unpackSkipRows;
		return;
	case GL_UNPACK_SKIP_PIXELS:
		data[0] = m_state.getPixelStore().m_unpackSkipPixels;
		return;
	case GL_RED_BITS:
	case GL_GREEN_BITS:
	case GL_BLUE_BITS:
	case GL_ALPHA_BITS:
		data[0] = 8;
		return;
	case GL_DEPTH_BITS:
		data[0] = 24;
		return;
	case GL_STENCIL_BITS:
		data[0] = 8;
		return;
	case GL_POLYGON_MODE:
		// GL1 polygon mode query: face, then mode. Both faces rasterize the same.
		data[0] = (int32_t)GL_FRONT;
		data[1] = (int32_t)m_state.getRasterizer().m_polygonMode;
		return;
	case GL_DEPTH_FUNC:
		data[0] = (int32_t)m_state.getDepth().m_func;
		return;
	case GL_DEPTH_WRITEMASK:
		data[0] = (int32_t)m_state.getDepth().m_writeEnabled;
		return;
	case GL_CULL_FACE_MODE:
		data[0] = (int32_t)m_state.getRasterizer().m_cullFace;
		return;
	case GL_FRONT_FACE:
		data[0] = (int32_t)m_state.getRasterizer().m_frontFace;
		return;
	case GL_BLEND_SRC_RGB:
		data[0] = (int32_t)m_state.getBlend().m_srcFactorRgb;
		return;
	case GL_BLEND_DST_RGB:
		data[0] = (int32_t)m_state.getBlend().m_dstFactorRgb;
		return;
	case GL_BLEND_SRC_ALPHA:
		data[0] = (int32_t)m_state.getBlend().m_srcFactorAlpha;
		return;
	case GL_BLEND_DST_ALPHA:
		data[0] = (int32_t)m_state.getBlend().m_dstFactorAlpha;
		return;
	case GL_BLEND_EQUATION_RGB:
		data[0] = (int32_t)m_state.getBlend().m_equationRgb;
		return;
	case GL_BLEND_EQUATION_ALPHA:
		data[0] = (int32_t)m_state.getBlend().m_equationAlpha;
		return;
	case GL_STENCIL_FUNC:
	case GL_STENCIL_BACK_FUNC:
		data[0] = (int32_t)m_state.getStencil().m_front.m_func;
		return;
	case GL_STENCIL_REF:
	case GL_STENCIL_BACK_REF:
		data[0] = m_state.getStencil().m_front.m_ref;
		return;
	case GL_STENCIL_VALUE_MASK:
	case GL_STENCIL_BACK_VALUE_MASK:
		data[0] = (int32_t)m_state.getStencil().m_front.m_mask;
		return;
	case GL_STENCIL_WRITEMASK:
		data[0] = (int32_t)m_state.getStencil().m_front.m_writeMask;
		return;
	case GL_STENCIL_BACK_WRITEMASK:
		data[0] = (int32_t)m_state.getStencil().m_back.m_writeMask;
		return;
	case GL_STENCIL_FAIL:
		data[0] = (int32_t)m_state.getStencil().m_front.m_opFail;
		return;
	case GL_STENCIL_PASS_DEPTH_FAIL:
		data[0] = (int32_t)m_state.getStencil().m_front.m_opDepthFail;
		return;
	case GL_STENCIL_PASS_DEPTH_PASS:
		data[0] = (int32_t)m_state.getStencil().m_front.m_opPass;
		return;
	default:
		// Getters are only queried by apps; unsupported queries are a no-op with
		// GL_INVALID_ENUM to match GL semantics.
		const_cast<Context *>(this)->setError(GL_INVALID_ENUM);
		return;
	}
}

void Context::getFloatv(uint32_t pname, float *data) const
{
	if (data == 0)
	{
		return;
	}

	switch (pname)
	{
	case GL_COLOR_CLEAR_VALUE:
		data[0] = m_state.getClear().m_red;
		data[1] = m_state.getClear().m_green;
		data[2] = m_state.getClear().m_blue;
		data[3] = m_state.getClear().m_alpha;
		return;
	case GL_DEPTH_CLEAR_VALUE:
		data[0] = m_state.getClear().m_depth;
		return;
	case GL_DEPTH_RANGE:
		data[0] = m_state.getDepth().m_rangeNear;
		data[1] = m_state.getDepth().m_rangeFar;
		return;
	case GL_LINE_WIDTH:
		data[0] = m_state.getRasterizer().m_lineWidth;
		return;
	case GL_MODELVIEW_MATRIX:
		MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeModelView), data);
		return;
	case GL_PROJECTION_MATRIX:
		MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeProjection), data);
		return;
	case GL_TEXTURE_MATRIX:
		MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeTexture), data);
		return;
	case GL_POLYGON_OFFSET_FACTOR:
		data[0] = m_state.getRasterizer().m_polygonOffsetFactor;
		return;
	case GL_POLYGON_OFFSET_UNITS:
		data[0] = m_state.getRasterizer().m_polygonOffsetUnits;
		return;
	case GL_BLEND_COLOR:
		data[0] = m_state.getBlend().m_constantColor[0];
		data[1] = m_state.getBlend().m_constantColor[1];
		data[2] = m_state.getBlend().m_constantColor[2];
		data[3] = m_state.getBlend().m_constantColor[3];
		return;
	case GL_ALPHA_TEST_REF:
		data[0] = m_state.getAlphaTest().m_ref;
		return;
	case GL_CURRENT_COLOR:
		data[0] = m_currentFfpColor[0];
		data[1] = m_currentFfpColor[1];
		data[2] = m_currentFfpColor[2];
		data[3] = m_currentFfpColor[3];
		return;
	default:
		{
			// Integer state exposed through the float query family (GL semantics:
			// glGetFloatv converts the same state to float).
			const uint32_t count = queryComponentCount(pname);
			int32_t values[16];
			for (uint32_t i = 0; i < 16; i++)
			{
				values[i] = 0;
			}
			getIntegerv(pname, values);
			for (uint32_t i = 0; i < count && i < 16; i++)
			{
				data[i] = (float)values[i];
			}
		}
		return;
	}
}

void Context::getBooleanv(uint32_t pname, uint8_t *data) const
{
	if (data == 0)
	{
		return;
	}

	const int32_t capability = StateCache::capabilityFromEnum(pname);
	if (capability >= 0)
	{
		data[0] = m_state.isCapabilityEnabled((uint32_t)capability) ? 1 : 0;
		return;
	}

	switch (pname)
	{
	case GL_COLOR_WRITEMASK:
	{
		const uint32_t mask = m_state.getBlend().m_colorMask;
		data[0] = (mask & 1u) != 0;
		data[1] = (mask & 2u) != 0;
		data[2] = (mask & 4u) != 0;
		data[3] = (mask & 8u) != 0;
		return;
	}
	case GL_DEPTH_WRITEMASK:
		data[0] = m_state.getDepth().m_writeEnabled != 0;
		return;
	default:
	{
		const uint32_t count = queryComponentCount(pname);
		int32_t values[16];
		for (uint32_t i = 0; i < 16; i++)
		{
			values[i] = 0;
		}
		getIntegerv(pname, values);
		for (uint32_t i = 0; i < count && i < 16; i++)
		{
			data[i] = values[i] != 0 ? 1 : 0;
		}
		return;
	}
	}
}

// ---------------------------------------------------------------------------
// Sync
// ---------------------------------------------------------------------------

void Context::setStencilFuncSeparate(uint32_t face, uint32_t glFunc, int32_t ref,
	uint32_t mask)
{
	if (!isValidStencilFuncEnum(glFunc))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (face != GL_FRONT && face != GL_BACK && face != GL_FRONT_AND_BACK)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	StencilState &stencil = m_state.getStencil();
	if (face != GL_BACK)
	{
		stencil.m_front.m_func = glFunc;
		stencil.m_front.m_ref = ref;
		stencil.m_front.m_mask = mask;
	}
	if (face != GL_FRONT)
	{
		stencil.m_back.m_func = glFunc;
		stencil.m_back.m_ref = ref;
		stencil.m_back.m_mask = mask;
	}
	m_state.markDirty(kStateBlockStencil);
}

void Context::setStencilMaskSeparate(uint32_t face, uint32_t mask)
{
	if (face != GL_FRONT && face != GL_BACK && face != GL_FRONT_AND_BACK)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	StencilState &stencil = m_state.getStencil();
	if (face != GL_BACK)
	{
		stencil.m_front.m_writeMask = mask;
	}
	if (face != GL_FRONT)
	{
		stencil.m_back.m_writeMask = mask;
	}
	m_state.markDirty(kStateBlockStencil);
}

void Context::setStencilOpSeparate(uint32_t face, uint32_t fail, uint32_t depthFail,
	uint32_t pass)
{
	if (!isValidStencilOpEnum(fail) || !isValidStencilOpEnum(depthFail)
		|| !isValidStencilOpEnum(pass))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (face != GL_FRONT && face != GL_BACK && face != GL_FRONT_AND_BACK)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	StencilState &stencil = m_state.getStencil();
	if (face != GL_BACK)
	{
		stencil.m_front.m_opFail = fail;
		stencil.m_front.m_opDepthFail = depthFail;
		stencil.m_front.m_opPass = pass;
	}
	if (face != GL_FRONT)
	{
		stencil.m_back.m_opFail = fail;
		stencil.m_back.m_opDepthFail = depthFail;
		stencil.m_back.m_opPass = pass;
	}
	m_state.markDirty(kStateBlockStencil);
}

void Context::getDoublev(uint32_t pname, double *data) const
{
	if (data == 0)
	{
		return;
	}
	const uint32_t count = queryComponentCount(pname);
	float values[16];
	for (uint32_t i = 0; i < 16; i++)
	{
		values[i] = 0.0f;
	}
	getFloatv(pname, values);
	for (uint32_t i = 0; i < count && i < 16; i++)
	{
		data[i] = (double)values[i];
	}
}

void Context::setConstantAttribute(uint32_t index, uint32_t components,
	const float *values)
{
	VertexArrayObject *vertexArray = currentVertexArrayObject();
	if (vertexArray == 0 || index >= kMaxVertexAttributes)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (!setConstantVertexAttribute(vertexArray->m_attributes, kMaxVertexAttributes,
		index, components, values))
	{
		setError(GL_INVALID_VALUE);
	}
}

bool Context::queryVertexAttributeState(uint32_t index, uint32_t pname,
	int32_t *integerOut, float *floatOut, const void **pointerOut)
{
	VertexArrayObject *vertexArray = currentVertexArrayObject();
	if (vertexArray == 0 || index >= kMaxVertexAttributes)
	{
		setError(GL_INVALID_VALUE);
		return false;
	}
	if (!queryVertexAttribute(vertexArray->m_attributes[index], pname, integerOut,
		floatOut, pointerOut))
	{
		setError(GL_INVALID_ENUM);
		return false;
	}
	return true;
}

void Context::getActiveAttrib(uint32_t programName, uint32_t index, int32_t bufferSize,
	int32_t *length, int32_t *size, uint32_t *type, char *name)
{
	ProgramObject *program = m_programs.get(programName);
	if (program == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (bufferSize < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (length != 0)
	{
		*length = 0;
	}
	if (program->m_reflection == 0
		|| !fillActiveAttribute(*program->m_reflection, index, name,
			(uint32_t)bufferSize, size, type, length))
	{
		setError(GL_INVALID_VALUE);
	}
}

void Context::getActiveUniform(uint32_t programName, uint32_t index, int32_t bufferSize,
	int32_t *length, int32_t *size, uint32_t *type, char *name)
{
	ProgramObject *program = m_programs.get(programName);
	if (program == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (bufferSize < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (length != 0)
	{
		*length = 0;
	}
	if (program->m_reflection == 0
		|| !fillActiveUniform(*program->m_reflection, index, name, (uint32_t)bufferSize,
			size, type, length))
	{
		setError(GL_INVALID_VALUE);
	}
}

void Context::setTexEnvInteger(uint32_t target, uint32_t pname, int32_t value)
{
	// GL_OES_point_sprite: glTexEnvi(GL_POINT_SPRITE_OES, GL_COORD_REPLACE_OES, x) stores
	// the per-texture-unit point sprite coordinate replacement mode.
	if (target == GL_POINT_SPRITE_OES)
	{
		if (pname != GL_COORD_REPLACE_OES
			|| !setTexEnvIntegerState(&m_texEnv, m_activeTextureUnit,
				GL_COORD_REPLACE_OES, value != 0 ? 1 : 0))
		{
			setError(GL_INVALID_ENUM);
		}
		return;
	}
	if (target != GL_TEXTURE_ENV)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (!setTexEnvIntegerState(&m_texEnv, m_activeTextureUnit, pname, value))
	{
		setError(GL_INVALID_ENUM);
	}
}

void Context::setTexEnvFloat(uint32_t target, uint32_t pname, const float *values,
	uint32_t valueCount)
{
	if (target == GL_POINT_SPRITE_OES)
	{
		if (pname != GL_COORD_REPLACE_OES || values == 0 || valueCount < 1)
		{
			setError(GL_INVALID_ENUM);
			return;
		}
		setTexEnvInteger(target, pname, values[0] != 0.0f ? 1 : 0);
		return;
	}
	if (target != GL_TEXTURE_ENV)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (pname == GL_TEXTURE_ENV_COLOR)
	{
		if (values == 0 || valueCount < 4
			|| !setTexEnvColorState(&m_texEnv, m_activeTextureUnit, values))
		{
			setError(GL_INVALID_VALUE);
		}
		return;
	}
	if (values == 0 || valueCount < 1)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (!setTexEnvIntegerState(&m_texEnv, m_activeTextureUnit, pname, (int32_t)values[0]))
	{
		setError(GL_INVALID_ENUM);
	}
}

void Context::getTexEnvInteger(uint32_t target, uint32_t pname, int32_t *value)
{
	if (target == GL_POINT_SPRITE_OES)
	{
		if (value == 0 || pname != GL_COORD_REPLACE_OES
			|| !getTexEnvIntegerState(m_texEnv, m_activeTextureUnit,
				GL_COORD_REPLACE_OES, value))
		{
			setError(GL_INVALID_ENUM);
		}
		return;
	}
	if (target != GL_TEXTURE_ENV)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (value == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (!getTexEnvIntegerState(m_texEnv, m_activeTextureUnit, pname, value))
	{
		setError(GL_INVALID_ENUM);
	}
}

bool Context::debugRunMemoryBenchmark(const char *path)
{
	return m_backend != 0 ? m_backend->debugRunMemoryBenchmark(path) : false;
}

bool Context::debugDumpTexture(uint32_t textureName, const char *path)
{
	TextureObject *texture = getTextureObject(textureName);
	if (texture == 0 || m_backend == 0)
	{
		return false;
	}
	ensureTextureBackend(texture, 0);
	if (texture->m_backendHandle == 0)
	{
		return false;
	}
	return m_backend->debugDumpTexture(texture->m_backendHandle, path);
}

bool Context::readDrawPixels(int32_t x, int32_t y, int32_t width, int32_t height,
	void *rgbaPixels)
{
	if (m_backend == 0 || rgbaPixels == 0 || width <= 0 || height <= 0)
	{
		return false;
	}
	// Make sure the recorded draws for the current frame are submitted and finished before
	// reading the draw target.
	flushPendingImmediate();
	m_backend->flushFrame();
	m_backend->finish();
	ReadPixelsDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_x = x;
	desc.m_y = y;
	desc.m_width = (uint32_t)width;
	desc.m_height = (uint32_t)height;
	desc.m_format = GL_RGBA;
	desc.m_type = GL_UNSIGNED_BYTE;
	desc.m_packAlignment = 4u;
	desc.m_rowLength = (uint32_t)width * 4u;
	desc.m_pixels = rgbaPixels;
	return m_backend->readDrawBufferPixels(desc);
}

void Context::readPixels(int32_t x, int32_t y, int32_t width, int32_t height,
	uint32_t format, uint32_t type, void *pixels)
{
	ReadPixelsRequest request;
	memset(&request, 0, sizeof(request));
	request.m_x = x;
	request.m_y = y;
	request.m_width = width;
	request.m_height = height;
	request.m_format = format;
	request.m_type = type;
	const PixelStoreState &pixelStore = m_state.getPixelStore();
	request.m_packAlignment = (uint32_t)pixelStore.m_packAlignment;
	request.m_packRowLength = (uint32_t)pixelStore.m_packRowLength;

	ReadPixelsLayout layout;
	if (validateReadPixels(request, &layout) != kReadPixelsValidationOk)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (layout.m_byteCount == 0)
	{
		return;
	}
	if (m_backend == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	// glReadPixels destination: with GL_PIXEL_PACK_BUFFER bound the pixels pointer is a byte
	// offset into that buffer; otherwise it is a client address.
	uint8_t *destinationPixels = (uint8_t *)pixels;
	const uint32_t packBufferName = getBoundBufferName(GL_PIXEL_PACK_BUFFER);
	if (packBufferName != 0)
	{
		BufferObject *packBuffer = m_buffers.get(packBufferName);
		const uint64_t offset = (uint64_t)(uintptr_t)pixels;
		if (packBuffer == 0 || packBuffer->m_shadow == 0 ||
			offset + (uint64_t)layout.m_byteCount > (uint64_t)packBuffer->m_size)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
		destinationPixels = packBuffer->m_shadow + offset;
	}
	else if (pixels == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	// Make sure draws recorded for the current frame are submitted and finished before the
	// read (a game may call glReadPixels mid-frame; the previous draws must be visible).
	if (m_backend != 0)
	{
		flushPendingImmediate();
		m_backend->flushFrame();
		m_backend->finish();
	}

	// Off-screen colour readback: when a READ framebuffer is bound, read its colour
	// texture surface instead of the display front buffer.
	uint32_t readFramebufferHandle = 0;
	if (m_readFramebuffer != 0)
	{
		FramebufferObject *readFramebuffer = m_framebuffers.get(m_readFramebuffer);
		if (readFramebuffer == 0)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
		ensureFramebufferBackend(readFramebuffer);
		readFramebufferHandle = readFramebuffer->m_backendHandle;
		if (readFramebufferHandle == 0)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
	}
	auto readPixelsFromSource = [this, readFramebufferHandle](const ReadPixelsDesc &desc) -> bool
	{
		return readFramebufferHandle != 0
			? m_backend->readFramebufferPixels(readFramebufferHandle, desc)
			: m_backend->readPixels(desc);
	};

	if (format == GL_STENCIL_INDEX || format == GL_DEPTH_STENCIL)
	{
		// Stencil readback (or packed depth/stencil): display depth surface or the bound
		// framebuffer's depth attachment (packed S8D24 only).
		ReadPixelsDesc stencilDesc;
		memset(&stencilDesc, 0, sizeof(stencilDesc));
		stencilDesc.m_x = x;
		stencilDesc.m_y = y;
		stencilDesc.m_width = (uint32_t)width;
		stencilDesc.m_height = (uint32_t)height;
		stencilDesc.m_format = format;
		stencilDesc.m_type = type;
		stencilDesc.m_rowLength = layout.m_rowBytes;
		stencilDesc.m_pixels = destinationPixels;
		if (!m_backend->readStencilPixels(stencilDesc))
		{
			setError(GL_INVALID_OPERATION);
		}
		return;
	}

	if (format == GL_DEPTH_COMPONENT)
	{
		// Depth readback: the display depth surface for the default framebuffer, or the bound
		// read framebuffer's own depth attachment (per-FBO depth surface).
		ReadPixelsDesc depthDesc;
		memset(&depthDesc, 0, sizeof(depthDesc));
		depthDesc.m_x = x;
		depthDesc.m_y = y;
		depthDesc.m_width = (uint32_t)width;
		depthDesc.m_height = (uint32_t)height;
		depthDesc.m_format = format;
		depthDesc.m_type = type;
		depthDesc.m_rowLength = layout.m_rowBytes;
		depthDesc.m_pixels = destinationPixels;
		if (!m_backend->readDepthPixels(depthDesc))
		{
			setError(GL_INVALID_OPERATION);
		}
		return;
	}

	ReadPixelsDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_x = x;
	desc.m_y = y;
	desc.m_width = (uint32_t)width;
	desc.m_height = (uint32_t)height;
	desc.m_format = GL_RGBA;
	desc.m_type = GL_UNSIGNED_BYTE;
	desc.m_packAlignment = request.m_packAlignment;

	if ((format == GL_RGBA || format == GL_RGBA8) &&
		(type == GL_FLOAT || type == GL_HALF_FLOAT_OES || type == GL_HALF_FLOAT))
	{
		// Float/half-float RGBA readback (e.g. from an RGBA16F FBO): the backend writes the
		// requested representation directly (HDR half-float values are preserved).
		desc.m_type = type;
		desc.m_rowLength = layout.m_rowBytes;
		desc.m_pixels = destinationPixels;
		if (!readPixelsFromSource(desc))
		{
			setError(GL_INVALID_OPERATION);
		}
		return;
	}
	if ((format == GL_RGBA || format == GL_RGBA8) && type == GL_UNSIGNED_BYTE)
	{
		desc.m_rowLength = layout.m_rowBytes;
		desc.m_pixels = destinationPixels;
		if (!readPixelsFromSource(desc))
		{
			setError(GL_INVALID_OPERATION);
		}
		return;
	}

	// GL_BGRA: read RGBA into a temporary buffer and write B,G,R,A rows. The packed
	// GL_UNSIGNED_INT_8_8_8_8_REV memory layout is identical (B,G,R,A bytes).
	if (format == GL_BGRA)
	{
		const uint32_t readRowBytes = getRgbaReadRowBytes((uint32_t)width,
			request.m_packAlignment);
		const uint32_t readBytes = readRowBytes * (uint32_t)height;
		uint8_t *temporary = (uint8_t *)mem::allocate(readBytes, 16);
		if (temporary == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			return;
		}
		memset(temporary, 0, readBytes);
		desc.m_rowLength = readRowBytes;
		desc.m_pixels = temporary;
		const bool readOk = readPixelsFromSource(desc);
		if (readOk)
		{
			uint8_t *destination = destinationPixels;
			for (int32_t row = 0; row < height; row++)
			{
				const uint8_t *source = temporary + (uint32_t)row * readRowBytes;
				uint8_t *target = destination + (uint32_t)row * layout.m_rowBytes;
				for (uint32_t column = 0; column < (uint32_t)width; column++)
				{
					target[column * 4u + 0u] = source[column * 4u + 2u];
					target[column * 4u + 1u] = source[column * 4u + 1u];
					target[column * 4u + 2u] = source[column * 4u + 0u];
					target[column * 4u + 3u] = source[column * 4u + 3u];
				}
			}
		}
		mem::deallocate(temporary);
		if (!readOk)
		{
			setError(GL_INVALID_OPERATION);
		}
		return;
	}

	// GL_RGB / GL_BGR / GL_RED / GL_R8 / GL_RG / GL_RG8: read RGBA into an aligned temporary
	// buffer, then pack the requested channels into the caller's rows (GL_PACK_ALIGNMENT and
	// GL_PACK_ROW_LENGTH apply to the requested component count). The source storage is
	// A8B8G8R8 for all of these (R,G,B,A bytes), so the packing is a pure byte selection.
	const uint32_t readRowBytes = getRgbaReadRowBytes((uint32_t)width,
		request.m_packAlignment);
	const uint32_t readBytes = readRowBytes * (uint32_t)height;
	uint8_t *temporary = (uint8_t *)mem::allocate(readBytes, 16);
	if (temporary == 0)
	{
		setError(GL_OUT_OF_MEMORY);
		return;
	}
	memset(temporary, 0, readBytes);
	desc.m_rowLength = readRowBytes;
	desc.m_pixels = temporary;
	const bool readOk = readPixelsFromSource(desc);
	if (readOk)
	{
		uint8_t *destination = destinationPixels;
		for (int32_t row = 0; row < height; row++)
		{
			const uint8_t *source = temporary + (uint32_t)row * readRowBytes;
			uint8_t *target = destination + (uint32_t)row * layout.m_rowBytes;
			for (uint32_t column = 0; column < (uint32_t)width; column++)
			{
				const uint8_t *pixel = source + column * 4u;
				uint8_t *dst = target + (uint64_t)column * layout.m_pixelBytes;
				if ((format == GL_RGB || format == GL_RGB8) &&
					type == GL_UNSIGNED_BYTE)
				{
					dst[0] = pixel[0];
					dst[1] = pixel[1];
					dst[2] = pixel[2];
				}
				else if (format == GL_BGR)
				{
					dst[0] = pixel[2];
					dst[1] = pixel[1];
					dst[2] = pixel[0];
				}
				else if ((format == GL_RED || format == GL_R8) &&
					type == GL_UNSIGNED_BYTE)
				{
					dst[0] = pixel[0];
				}
				else if ((format == GL_RG || format == GL_RG8) &&
					type == GL_UNSIGNED_BYTE)
				{
					dst[0] = pixel[0];
					dst[1] = pixel[1];
				}
				else if (type == GL_UNSIGNED_SHORT_5_6_5) // GL_UNSIGNED_SHORT_5_6_5 (RGB)
				{
					const uint16_t packed = (uint16_t)(((pixel[0] >> 3u) << 11u) |
						((pixel[1] >> 2u) << 5u) | (pixel[2] >> 3u));
					dst[0] = (uint8_t)(packed & 0xFFu);
					dst[1] = (uint8_t)(packed >> 8u);
				}
				else if (type == GL_UNSIGNED_SHORT_4_4_4_4) // GL_UNSIGNED_SHORT_4_4_4_4 (RGBA)
				{
					const uint16_t packed = (uint16_t)(((pixel[0] >> 4u) << 12u) |
						((pixel[1] >> 4u) << 8u) | ((pixel[2] >> 4u) << 4u) |
						(pixel[3] >> 4u));
					dst[0] = (uint8_t)(packed & 0xFFu);
					dst[1] = (uint8_t)(packed >> 8u);
				}
				else if (type == GL_UNSIGNED_SHORT_5_5_5_1) // GL_UNSIGNED_SHORT_5_5_5_1 (RGBA)
				{
					const uint16_t packed = (uint16_t)(((pixel[0] >> 3u) << 11u) |
						((pixel[1] >> 3u) << 6u) | ((pixel[2] >> 3u) << 1u) |
						(pixel[3] >> 7u));
					dst[0] = (uint8_t)(packed & 0xFFu);
					dst[1] = (uint8_t)(packed >> 8u);
				}
			}
		}
	}
	mem::deallocate(temporary);
	if (!readOk)
	{
		setError(GL_INVALID_OPERATION);
	}
}

void Context::setReadBuffer(uint32_t mode)
{
	if (mode != GL_FRONT && mode != GL_BACK && mode != GL_FRONT_AND_BACK
		&& mode != GL_NONE)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	m_readBuffer = mode;
}

void Context::setDrawBuffer(uint32_t mode)
{
	if (mode != GL_FRONT && mode != GL_BACK && mode != GL_FRONT_AND_BACK
		&& mode != GL_NONE)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	m_drawBuffer = mode;
}

#ifdef SGXL_OPTION_VGL_COMPAT
void Context::setLegacyBufferPointer(uint32_t target, const void *data)
{
	if (target == GL_ARRAY_BUFFER)
	{
		m_legacyArrayPointer = data;
	}
	else if (target == GL_ELEMENT_ARRAY_BUFFER)
	{
		m_legacyElementPointer = data;
	}
	else if (target == GL_UNIFORM_BUFFER)
	{
		m_legacyUniformPointer = data;
	}
	else
	{
		setError(GL_INVALID_ENUM);
	}
}

const void *Context::getLegacyBufferPointer(uint32_t target) const
{
	if (target == GL_ARRAY_BUFFER)
	{
		return m_legacyArrayPointer;
	}
	if (target == GL_ELEMENT_ARRAY_BUFFER)
	{
		return m_legacyElementPointer;
	}
	if (target == GL_UNIFORM_BUFFER)
	{
		return m_legacyUniformPointer;
	}
	return 0;
}

bool Context::bindPackedAttribLocation(uint32_t program, const char *name)
{
	ProgramObject *object = getProgramForEdit(program);
	if (object == 0 || name == 0)
	{
		setError(GL_INVALID_VALUE);
		return false;
	}
	if (object->m_packedAttribNextIndex >= kMaxProgramAttributeBindings)
	{
		setError(GL_INVALID_OPERATION);
		return false;
	}
	const uint32_t index = object->m_packedAttribNextIndex++;
	bindAttribLocation(program, index, name);
	return true;
}

#endif // SGXL_OPTION_VGL_COMPAT

void Context::setDisplaySize(uint32_t width, uint32_t height)
{
	if (width == 0u || height == 0u)
	{
		return;
	}
	const int32_t oldWidth = (int32_t)m_displayWidth;
	const int32_t oldHeight = (int32_t)m_displayHeight;
	m_displayWidth = width;
	m_displayHeight = height;
	ViewportState &viewport = m_state.getViewport();
	if (viewport.m_x == 0 && viewport.m_y == 0 && viewport.m_width == oldWidth &&
		viewport.m_height == oldHeight)
	{
		viewport.m_width = (int32_t)width;
		viewport.m_height = (int32_t)height;
		m_state.markDirty(kStateBlockViewport);
	}
}

#ifdef SGXL_OPTION_VGL_COMPAT
void Context::setDisplayCallback(void (*callback)(void *framebuffer))
{
	if (m_backend != 0)
	{
		m_backend->setDisplayCallback(callback);
	}
}
#endif

void Context::finish()
{
	if (m_backend != 0)
	{
		// glFinish must observe every draw issued so far, including a pending coalesced
		// immediate-mode batch.
		flushPendingImmediate();
		m_backend->finish();
	}
}

void Context::flush()
{
	if (m_backend != 0)
	{
		// The logical frame's immediate-mode batch belongs before this flush (present())
		// submits the recorded draws).
		flushPendingImmediate();
		flushUniformData();
		flushTextureBindings();
		applyStateForDraw();
		m_backend->flush();
	}
}

// ---------------------------------------------------------------------------
// Small object helpers (shared by the other context translation units)
// ---------------------------------------------------------------------------

bool Context::ffpMaskCallback(void *userData, const FfpState &state,
	FfpProgramKey *outKey)
{
	Context *context = (Context *)userData;
	if (context == 0 || context->m_ffpGenerator == 0)
	{
		return false;
	}
	return buildFfpGeneratorMask(context->m_ffpGenerator, state, outKey);
}

bool Context::ffpCompileCallback(void *userData, const FfpState &state,
	const FfpProgramKey &key, ProgramReflection *outReflection,
	CompiledProgram *outVertex, CompiledProgram *outFragment)
{
	Context *context = (Context *)userData;
	if (context == 0 || context->m_ffpGenerator == 0
		|| context->m_shaderPipeline == 0)
	{
		return false;
	}
	if (context->m_ffpRuntimeCompileDisabled != 0)
	{
		return false;
	}
	const bool compiled = compileFfpGeneratorProgram(context->m_ffpGenerator,
		context->m_shaderPipeline, state, key, outReflection, outVertex, outFragment);
	if (compiled)
	{
		SGXL_LOG_INFO("sgxl: new GL1 FFP program variant compiled (attrs %u, uniforms %u)",
			outReflection->m_attributeCount, outReflection->m_uniformCount);
	}
	else
	{
		if (context->m_ffpRuntimeCompileDisabled == 0)
		{
			context->m_ffpRuntimeCompileDisabled = 1;
			SGXL_LOG_WARN("sgxl: GL1 FFP program compilation failed; using legacy FFP "
				"path (no further runtime compile attempts this session)");
		}
		// Diagnostics are the only way to see why the hardware compiler rejected the
		// generated FFP Cg; log the first few entries.
		const ShaderDiagnostics *diagnostics[2] = { 0, 0 };
		diagnostics[0] = outVertex != 0 ? &outVertex->m_diagnostics : 0;
		diagnostics[1] = outFragment != 0 ? &outFragment->m_diagnostics : 0;
		for (uint32_t programIndex = 0; programIndex < 2; programIndex++)
		{
			const ShaderDiagnostics *source = diagnostics[programIndex];
			if (source == 0)
			{
				continue;
			}
			for (uint32_t i = 0; i < source->m_count && i < 4u; i++)
			{
				SGXL_LOG_ERROR("sgxl: FFP %s diagnostic level=%u code=%u line=%u: %s",
					programIndex == 0 ? "vertex" : "fragment",
					source->m_items[i].m_level, source->m_items[i].m_code,
					source->m_items[i].m_line, source->m_items[i].m_message);
			}
		}
	}
	return compiled;
}

void Context::ffpReleaseCallback(void *userData, CompiledProgram &program)
{
	Context *context = (Context *)userData;
	if (context != 0 && context->m_shaderPipeline != 0)
	{
		context->m_shaderPipeline->releaseProgram(program);
	}
}

void *Context::ffpAllocateCallback(void *userData, uint32_t size, uint32_t alignment)
{
	SGXL_UNUSED(userData);
	return mem::allocate(size, alignment);
}

void Context::ffpFreeCallback(void *userData, void *pointer)
{
	SGXL_UNUSED(userData);
	mem::deallocate(pointer);
}

bool Context::pushAttribState(uint32_t mask)
{
	if (m_attribStateStackDepth >= kg_attribStateStackDepth)
	{
		setError(GL_STACK_OVERFLOW);
		return false;
	}
	AttribSnapshot &snap = m_attribStateStack[m_attribStateStackDepth++];
	snap.m_mask = mask;
	snap.m_state = m_state;
	snap.m_matrices = m_matrices;
	memcpy(snap.m_clipPlanes, m_clipPlanes, sizeof(m_clipPlanes));
	memcpy(snap.m_currentColor, m_currentFfpColor, sizeof(m_currentFfpColor));
	memcpy(snap.m_currentNormal, m_currentFfpNormal, sizeof(m_currentFfpNormal));
	memcpy(snap.m_currentTexCoord, m_currentFfpTexCoord, sizeof(m_currentFfpTexCoord));
	snap.m_activeTextureUnit = m_activeTextureUnit;
	memcpy(snap.m_boundTextures, m_boundTextures, sizeof(m_boundTextures));
	memcpy(snap.m_boundCubeTextures, m_boundCubeTextures, sizeof(m_boundCubeTextures));
	memcpy(snap.m_boundSamplers, m_boundSamplers, sizeof(m_boundSamplers));
	snap.m_texEnv = m_texEnv;
	snap.m_clientArrays = m_clientArrays;
	snap.m_arrayBuffer = m_arrayBuffer;
	memcpy(snap.m_lightAmbient, m_lightAmbient, sizeof(m_lightAmbient));
	memcpy(snap.m_lightDiffuse, m_lightDiffuse, sizeof(m_lightDiffuse));
	memcpy(snap.m_lightSpecular, m_lightSpecular, sizeof(m_lightSpecular));
	memcpy(snap.m_lightPosition, m_lightPosition, sizeof(m_lightPosition));
	memcpy(snap.m_lightAttenuation, m_lightAttenuation, sizeof(m_lightAttenuation));
	memcpy(snap.m_lightSpotDirection, m_lightSpotDirection, sizeof(m_lightSpotDirection));
	memcpy(snap.m_lightSpotExponent, m_lightSpotExponent, sizeof(m_lightSpotExponent));
	memcpy(snap.m_lightSpotCutoff, m_lightSpotCutoff, sizeof(m_lightSpotCutoff));
	memcpy(snap.m_lightModelAmbient, m_lightModelAmbient, sizeof(m_lightModelAmbient));
	snap.m_lightModelLocalViewer = m_lightModelLocalViewer;
	snap.m_lightModelTwoSide = m_lightModelTwoSide;
	memcpy(snap.m_materialAmbient, m_materialAmbient, sizeof(m_materialAmbient));
	memcpy(snap.m_materialDiffuse, m_materialDiffuse, sizeof(m_materialDiffuse));
	memcpy(snap.m_materialSpecular, m_materialSpecular, sizeof(m_materialSpecular));
	memcpy(snap.m_materialEmission, m_materialEmission, sizeof(m_materialEmission));
	memcpy(snap.m_materialShininess, m_materialShininess, sizeof(m_materialShininess));
	snap.m_colorMaterialFace = m_colorMaterialFace;
	snap.m_colorMaterialMode = m_colorMaterialMode;
	return true;
}

bool Context::popAttribState()
{
	if (m_attribStateStackDepth == 0u)
	{
		setError(GL_STACK_UNDERFLOW);
		return false;
	}
	const AttribSnapshot &snap = m_attribStateStack[--m_attribStateStackDepth];
	const uint32_t mask = snap.m_mask;
	auto restoreCapability = [this, &snap](int capability) -> void
	{
		m_state.setCapability(capability,
			snap.m_state.isCapabilityEnabled(capability));
	};
	// GL_ENABLE_BIT restores the complete enable mask; the per-group blocks below also
	// restore the enables that conceptually belong to their group (GL spec behaviour).
	if ((mask & (uint32_t)GL_ENABLE_BIT) != 0u)
	{
		m_state.setCapabilityMask(snap.m_state.getCapabilityMask());
	}
	if ((mask & (uint32_t)GL_COLOR_BUFFER_BIT) != 0u)
	{
		m_state.getBlend() = snap.m_state.getBlend();
		m_state.getAlphaTest() = snap.m_state.getAlphaTest();
		ClearState &clear = m_state.getClear();
		clear.m_red = snap.m_state.getClear().m_red;
		clear.m_green = snap.m_state.getClear().m_green;
		clear.m_blue = snap.m_state.getClear().m_blue;
		clear.m_alpha = snap.m_state.getClear().m_alpha;
		restoreCapability(kCapabilityBlend);
		restoreCapability(kCapabilityAlphaTest);
	}
	if ((mask & (uint32_t)GL_DEPTH_BUFFER_BIT) != 0u)
	{
		m_state.getDepth() = snap.m_state.getDepth();
		m_state.getClear().m_depth = snap.m_state.getClear().m_depth;
		restoreCapability(kCapabilityDepthTest);
	}
	if ((mask & (uint32_t)GL_STENCIL_BUFFER_BIT) != 0u)
	{
		m_state.getStencil() = snap.m_state.getStencil();
		m_state.getClear().m_stencil = snap.m_state.getClear().m_stencil;
		restoreCapability(kCapabilityStencilTest);
	}
	if ((mask & (uint32_t)GL_FOG_BIT) != 0u)
	{
		m_state.getFog() = snap.m_state.getFog();
		restoreCapability(kCapabilityFog);
	}
	if ((mask & (uint32_t)GL_LINE_BIT) != 0u)
	{
		m_state.getRasterizer().m_lineWidth = snap.m_state.getRasterizer().m_lineWidth;
	}
	if ((mask & (uint32_t)GL_POINT_BIT) != 0u)
	{
		m_state.getRasterizer().m_pointSize = snap.m_state.getRasterizer().m_pointSize;
	}
	if ((mask & (uint32_t)GL_POLYGON_BIT) != 0u)
	{
		RasterizerState &rasterizer = m_state.getRasterizer();
		const RasterizerState &saved = snap.m_state.getRasterizer();
		rasterizer.m_cullEnabled = saved.m_cullEnabled;
		rasterizer.m_cullFace = saved.m_cullFace;
		rasterizer.m_frontFace = saved.m_frontFace;
		rasterizer.m_polygonMode = saved.m_polygonMode;
		rasterizer.m_polygonOffsetFill = saved.m_polygonOffsetFill;
		rasterizer.m_polygonOffsetPoint = saved.m_polygonOffsetPoint;
		rasterizer.m_polygonOffsetLine = saved.m_polygonOffsetLine;
		rasterizer.m_polygonOffsetFactor = saved.m_polygonOffsetFactor;
		rasterizer.m_polygonOffsetUnits = saved.m_polygonOffsetUnits;
		restoreCapability(kCapabilityCullFace);
		restoreCapability(kCapabilityPolygonOffsetFill);
		restoreCapability(kCapabilityPolygonOffsetPoint);
		restoreCapability(kCapabilityPolygonOffsetLine);
	}
	if ((mask & (uint32_t)GL_SCISSOR_BIT) != 0u)
	{
		m_state.getScissor() = snap.m_state.getScissor();
		restoreCapability(kCapabilityScissorTest);
	}
	if ((mask & (uint32_t)GL_VIEWPORT_BIT) != 0u)
	{
		m_state.getViewport() = snap.m_state.getViewport();
	}
	if ((mask & (uint32_t)GL_TRANSFORM_BIT) != 0u)
	{
		m_matrices = snap.m_matrices;
		memcpy(m_clipPlanes, snap.m_clipPlanes, sizeof(m_clipPlanes));
		for (uint32_t plane = 0u; plane < 7u; plane++)
		{
			restoreCapability((int)kCapabilityClipPlane0 + (int)plane);
		}
	}
	if ((mask & (uint32_t)GL_LIGHTING_BIT) != 0u)
	{
		memcpy(m_lightAmbient, snap.m_lightAmbient, sizeof(m_lightAmbient));
		memcpy(m_lightDiffuse, snap.m_lightDiffuse, sizeof(m_lightDiffuse));
		memcpy(m_lightSpecular, snap.m_lightSpecular, sizeof(m_lightSpecular));
		memcpy(m_lightPosition, snap.m_lightPosition, sizeof(m_lightPosition));
		memcpy(m_lightAttenuation, snap.m_lightAttenuation, sizeof(m_lightAttenuation));
		memcpy(m_lightSpotDirection, snap.m_lightSpotDirection,
			sizeof(m_lightSpotDirection));
		memcpy(m_lightSpotExponent, snap.m_lightSpotExponent, sizeof(m_lightSpotExponent));
		memcpy(m_lightSpotCutoff, snap.m_lightSpotCutoff, sizeof(m_lightSpotCutoff));
		memcpy(m_lightModelAmbient, snap.m_lightModelAmbient, sizeof(m_lightModelAmbient));
		m_lightModelLocalViewer = snap.m_lightModelLocalViewer;
		m_lightModelTwoSide = snap.m_lightModelTwoSide;
		memcpy(m_materialAmbient, snap.m_materialAmbient, sizeof(m_materialAmbient));
		memcpy(m_materialDiffuse, snap.m_materialDiffuse, sizeof(m_materialDiffuse));
		memcpy(m_materialSpecular, snap.m_materialSpecular, sizeof(m_materialSpecular));
		memcpy(m_materialEmission, snap.m_materialEmission, sizeof(m_materialEmission));
		memcpy(m_materialShininess, snap.m_materialShininess, sizeof(m_materialShininess));
		m_colorMaterialFace = snap.m_colorMaterialFace;
		m_colorMaterialMode = snap.m_colorMaterialMode;
		restoreCapability(kCapabilityLighting);
		restoreCapability(kCapabilityColorMaterial);
		for (int light = 0; light < 8; light++)
		{
			restoreCapability((int)kCapabilityLight0 + light);
		}
	}
	if ((mask & (uint32_t)GL_CURRENT_BIT) != 0u)
	{
		memcpy(m_currentFfpColor, snap.m_currentColor, sizeof(m_currentFfpColor));
		memcpy(m_currentFfpNormal, snap.m_currentNormal, sizeof(m_currentFfpNormal));
		memcpy(m_currentFfpTexCoord, snap.m_currentTexCoord, sizeof(m_currentFfpTexCoord));
		// Immediate mode keeps its own current colour/normal/texcoords (captured when
		// glVertex* runs); keep those in sync with the restored GL current values.
		m_immediate.setColor(snap.m_currentColor[0], snap.m_currentColor[1],
			snap.m_currentColor[2], snap.m_currentColor[3]);
		m_immediate.setNormal(snap.m_currentNormal[0], snap.m_currentNormal[1],
			snap.m_currentNormal[2]);
		for (uint32_t unit = 0u; unit < kMaxVertexTextureUnits; unit++)
		{
			m_immediate.setTexCoord(unit, snap.m_currentTexCoord[unit][0],
				snap.m_currentTexCoord[unit][1]);
		}
	}
	if ((mask & (uint32_t)GL_TEXTURE_BIT) != 0u)
	{
		m_activeTextureUnit = snap.m_activeTextureUnit;
		memcpy(m_boundTextures, snap.m_boundTextures, sizeof(m_boundTextures));
		memcpy(m_boundCubeTextures, snap.m_boundCubeTextures, sizeof(m_boundCubeTextures));
		memcpy(m_boundSamplers, snap.m_boundSamplers, sizeof(m_boundSamplers));
		m_texEnv = snap.m_texEnv;
		restoreCapability(kCapabilityTexture2D);
		restoreCapability(kCapabilityTextureCubeMap);
		restoreCapability(kCapabilityTexture1D);
		m_textureBindingDirtyMask = 0xFFFFFFFFu;
		m_textureParamDirtyMask = 0xFFFFFFFFu;
	}
	if ((mask & (uint32_t)GL_CLIENT_VERTEX_ARRAY_BIT) != 0u)
	{
		m_clientArrays = snap.m_clientArrays;
		m_arrayBuffer = snap.m_arrayBuffer;
		m_vertexAttributesDirty = 1u;
	}
	if ((mask & ((uint32_t)GL_PIXEL_MODE_BIT | (uint32_t)GL_CLIENT_PIXEL_STORE_BIT)) != 0u)
	{
		m_state.getPixelStore() = snap.m_state.getPixelStore();
	}
	m_state.markAllDirty();
	return true;
}

void Context::lightf(uint32_t light, uint32_t pname, const float *params,
	uint32_t count)
{
	if (light >= 8u || params == 0)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	SGXL_UNUSED(count);
	switch (pname)
	{
	case GL_AMBIENT:
		for (uint32_t i = 0; i < 4u; i++) { m_lightAmbient[light][i] = params[i]; }
		break;
	case GL_DIFFUSE:
		for (uint32_t i = 0; i < 4u; i++) { m_lightDiffuse[light][i] = params[i]; }
		break;
	case GL_SPECULAR:
		for (uint32_t i = 0; i < 4u; i++) { m_lightSpecular[light][i] = params[i]; }
		break;
	case GL_POSITION:
	{
		// The position is transformed by the current modelview matrix when specified.
		float modelview[16];
		MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeModelView),
			modelview);
		float position[4] = { params[0], params[1], params[2],
			count >= 4u ? params[3] : 1.0f };
		// GL matrices are stored column-major (MatrixStack::toFloats), so element
		// (row,column) is modelview[column * 4 + row]. Indexing row-major would compute
		// modelview^T * position and put directional lights in the wrong eye-space direction.
		for (uint32_t row = 0; row < 4u; row++)
		{
			m_lightPosition[light][row] = modelview[0u * 4u + row] * position[0]
				+ modelview[1u * 4u + row] * position[1]
				+ modelview[2u * 4u + row] * position[2]
				+ modelview[3u * 4u + row] * position[3];
		}
		break;
	}
	case GL_SPOT_DIRECTION:
		for (uint32_t i = 0; i < 3u; i++) { m_lightSpotDirection[light][i] = params[i]; }
		break;
	case GL_SPOT_EXPONENT:
		m_lightSpotExponent[light] = params[0];
		break;
	case GL_SPOT_CUTOFF:
		m_lightSpotCutoff[light] = params[0];
		break;
	case GL_CONSTANT_ATTENUATION:
		m_lightAttenuation[light][0] = params[0];
		break;
	case GL_LINEAR_ATTENUATION:
		m_lightAttenuation[light][1] = params[0];
		break;
	case GL_QUADRATIC_ATTENUATION:
		m_lightAttenuation[light][2] = params[0];
		break;
	default:
		setError(GL_INVALID_ENUM);
		break;
	}
}

void Context::lightModelfv(uint32_t pname, const float *params, uint32_t count)
{
	if (params == 0)
	{
		return;
	}
	SGXL_UNUSED(count);
	switch (pname)
	{
	case GL_LIGHT_MODEL_AMBIENT:
		for (uint32_t i = 0; i < 4u; i++) { m_lightModelAmbient[i] = params[i]; }
		break;
	case GL_LIGHT_MODEL_LOCAL_VIEWER:
		m_lightModelLocalViewer = params[0] != 0.0f ? 1u : 0u;
		break;
	case GL_LIGHT_MODEL_TWO_SIDE:
		m_lightModelTwoSide = params[0] != 0.0f ? 1u : 0u;
		break;
	default:
		setError(GL_INVALID_ENUM);
		break;
	}
}

void Context::materialf(uint32_t face, uint32_t pname, float value)
{
	const float values[4] = { value, value, value, value };
	materialfv(face, pname, values, 4u);
}

void Context::materialfv(uint32_t face, uint32_t pname, const float *params,
	uint32_t count)
{
	if (params == 0)
	{
		return;
	}
	SGXL_UNUSED(count);
	const uint32_t faces = (face == GL_FRONT) ? 0u : (face == GL_BACK) ? 1u : 2u;
	const uint32_t firstFace = faces == 2u ? 0u : faces;
	const uint32_t lastFace = faces == 2u ? 1u : faces;
	for (uint32_t currentFace = firstFace; currentFace <= lastFace; currentFace++)
	{
		switch (pname)
		{
		case GL_AMBIENT:
			for (uint32_t i = 0; i < 4u; i++) { m_materialAmbient[currentFace][i] = params[i]; }
			break;
		case GL_DIFFUSE:
			for (uint32_t i = 0; i < 4u; i++) { m_materialDiffuse[currentFace][i] = params[i]; }
			break;
		case GL_SPECULAR:
			for (uint32_t i = 0; i < 4u; i++) { m_materialSpecular[currentFace][i] = params[i]; }
			break;
		case GL_EMISSION:
			for (uint32_t i = 0; i < 4u; i++) { m_materialEmission[currentFace][i] = params[i]; }
			break;
		case GL_SHININESS:
			m_materialShininess[currentFace] = params[0];
			break;
		case GL_AMBIENT_AND_DIFFUSE:
			for (uint32_t i = 0; i < 4u; i++)
			{
				m_materialAmbient[currentFace][i] = params[i];
				m_materialDiffuse[currentFace][i] = params[i];
			}
			break;
		default:
			setError(GL_INVALID_ENUM);
			return;
		}
	}
}

void Context::colorMaterial(uint32_t face, uint32_t mode)
{
	if (face != GL_FRONT && face != GL_BACK && face != GL_FRONT_AND_BACK)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	m_colorMaterialFace = face;
	m_colorMaterialMode = mode;
}

#ifdef SGXL_OPTION_VGL_COMPAT
void Context::legacyIndexPointer(uint32_t type, int32_t stride, uint32_t count,
	const void *pointer)
{
	if (stride < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (type != GL_SHORT && type != GL_UNSIGNED_SHORT)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	m_legacyIndexPointer = pointer;
	m_legacyIndexStride = stride != 0 ? (uint32_t)stride : 2u;
	m_legacyIndexType = type;
	m_legacyIndexCount = count;
	m_legacyIndexMapped = 0u;
}

void Context::legacyIndexPointerDefault()
{
	m_legacyIndexPointer = 0;
	m_legacyIndexStride = 2u;
	m_legacyIndexType = GL_UNSIGNED_SHORT;
	m_legacyIndexCount = 0u;
	m_legacyIndexMapped = 0u;
}

void Context::legacyIndexPointerMapped(const void *pointer)
{
	m_legacyIndexPointer = pointer;
	m_legacyIndexStride = 2u;
	m_legacyIndexType = GL_UNSIGNED_SHORT;
	m_legacyIndexCount = 0u;
	m_legacyIndexMapped = 1u;
}

void Context::drawObjects(uint32_t mode, uint32_t count)
{
	if (count == 0u)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (m_legacyIndexPointer == 0)
	{
		drawArrays(mode, 0, count);
		return;
	}
	if (m_legacyIndexType == GL_UNSIGNED_SHORT && m_legacyIndexStride == 2u)
	{
		drawElements(mode, count, GL_UNSIGNED_SHORT, m_legacyIndexPointer);
		return;
	}
	// VitaGL accepts GL_SHORT (and strided) index arrays; rebase them to unsigned short.
	// The temporary index buffer comes from the internal heap like every other library
	// allocation (no direct libc malloc/free on the draw path).
	if (count > 0x7FFFFFFFu)
	{
		setError(GL_OUT_OF_MEMORY);
		return;
	}
	const uint32_t indexBytes = count * (uint32_t)sizeof(uint16_t);
	uint16_t *indices = (uint16_t *)mem::allocate(indexBytes, 2);
	if (indices == 0)
	{
		setError(GL_OUT_OF_MEMORY);
		return;
	}
	const uint8_t *source = (const uint8_t *)m_legacyIndexPointer;
	for (uint32_t i = 0; i < count; i++)
	{
		const uint8_t *entry = source + (size_t)i * m_legacyIndexStride;
		int32_t value = 0;
		if (m_legacyIndexType == GL_SHORT)
		{
			value = (int32_t)(*(const int16_t *)entry);
		}
		else
		{
			value = (int32_t)(*(const uint16_t *)entry);
		}
		indices[i] = (uint16_t)value;
	}
	drawElements(mode, count, GL_UNSIGNED_SHORT, indices);
	mem::deallocate(indices);
}

#endif // SGXL_OPTION_VGL_COMPAT

void Context::clipPlane(uint32_t plane, const float *equation)
{
	if (plane >= 7u || equation == 0)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	// OpenGL stores clip planes in EYE coordinates: the caller's object-space equation
	// (A,B,C,D) is transformed by the inverse-transpose of the current modelview matrix at
	// call time and remains fixed until glClipPlane is called again. With M = [R t; 0 1]:
	//   n_eye = (R^-1)^T n_obj,  D_eye = D_obj - n_eye . t
	// The FFP shader then evaluates dot(eyePosition, plane) as CLP0..CLP6.
	float modelview[16];
	MatrixStack::toFloats(m_matrices.getMatrix(MatrixStack::kModeModelView), modelview);
	float normal[9];
	clipPlaneNormalMatrix(modelview, normal);
	const float n0 = normal[0] * equation[0] + normal[1] * equation[1] +
		normal[2] * equation[2];
	const float n1 = normal[3] * equation[0] + normal[4] * equation[1] +
		normal[5] * equation[2];
	const float n2 = normal[6] * equation[0] + normal[7] * equation[1] +
		normal[8] * equation[2];
	m_clipPlanes[plane][0] = n0;
	m_clipPlanes[plane][1] = n1;
	m_clipPlanes[plane][2] = n2;
	m_clipPlanes[plane][3] = equation[3] - (n0 * modelview[12] + n1 * modelview[13] +
		n2 * modelview[14]);
}

} // namespace sgxl
