#include "sgxl/gl1.h"
#include "sgxl/gl2.h"

#include <math.h>

#include "core/context.h"
#include "core/library.h"
#include "core/matrices.h"
#include "sgxl/enums.h"
#include "utils/common_types.h"
#include "utils/dbg.h"
#include "utils/mem.h"
#include "utils/options.h"
#include "utils/time.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

// Implemented GL entry points.
//
// Thin marshalling layer only: argument validation that belongs to the GL API is done
// here; all semantics live in sgxl::Context. These definitions cover the entry points
// listed in sgxl/tools/api_implemented.txt, which the public-API generator skips.
//
// Reference for the GL/ES rules quoted below: docs/project/SDK_DOCS_INDEX.md points at
// the official libgxm Reference/Overview for the GXM-level equivalents; GL-level rules
// follow GL 1.1 / GL ES 2.0.

namespace sgxl {
namespace api {

#ifdef SGXL_OPTION_PROFILE
struct GlProfSlot
{
	uint64_t m_us;
	uint64_t m_calls;
};
static GlProfSlot g_glProf[10] = {};
struct GlProfTimer
{
	int m_slot;
	uint64_t m_start;
	explicit GlProfTimer(int slot) : m_slot(slot), m_start(sgxl::time::getProcessTimeUs()) {}
	~GlProfTimer()
	{
		const uint64_t now = sgxl::time::getProcessTimeUs();
		g_glProf[m_slot].m_us += (now >= m_start) ? (now - m_start) : 0u;
		g_glProf[m_slot].m_calls++;
	}
};
#define SGXL_GLPROF(slot) sgxl::api::GlProfTimer sgxlGlProfTimer(slot)
#else
#define SGXL_GLPROF(slot)
#endif

Context *currentContext()
{
	Library &library = Library::get();
	if (!library.isInitialized())
	{
		library.setLastError(SGXL_ERROR_NOT_INITIALIZED);
		return 0;
	}
	return &library.getContext();
}

void reportContextError(uint32_t glError)
{
	Context *context = currentContext();
	if (context != 0)
	{
		context->setError(glError);
	}
}

bool isValidBlendFactor(uint32_t factor)
{
	switch (factor)
	{
	case GL_ZERO:
	case GL_ONE:
	case GL_SRC_COLOR:
	case GL_ONE_MINUS_SRC_COLOR:
	case GL_DST_COLOR:
	case GL_ONE_MINUS_DST_COLOR:
	case GL_SRC_ALPHA:
	case GL_ONE_MINUS_SRC_ALPHA:
	case GL_DST_ALPHA:
	case GL_ONE_MINUS_DST_ALPHA:
	case GL_SRC_ALPHA_SATURATE:
		return true;
	default:
		return false;
	}
}

bool isValidBlendEquation(uint32_t equation)
{
	return equation == GL_FUNC_ADD || equation == GL_FUNC_SUBTRACT
		|| equation == GL_FUNC_REVERSE_SUBTRACT;
}

bool isValidDepthFunc(uint32_t func)
{
	switch (func)
	{
	case GL_NEVER:
	case GL_LESS:
	case GL_EQUAL:
	case GL_LEQUAL:
	case GL_GREATER:
	case GL_NOTEQUAL:
	case GL_GEQUAL:
	case GL_ALWAYS:
		return true;
	default:
		return false;
	}
}

bool isValidStencilOp(uint32_t op)
{
	switch (op)
	{
	case GL_KEEP:
	case GL_ZERO:
	case GL_REPLACE:
	case GL_INCR:
	case GL_INCR_WRAP:
	case GL_DECR:
	case GL_DECR_WRAP:
	case GL_INVERT:
		return true;
	default:
		return false;
	}
}

} // namespace api
} // namespace sgxl

using sgxl::api::currentContext;
using sgxl::api::reportContextError;

// ---------------------------------------------------------------------------
// Errors / state
// ---------------------------------------------------------------------------

GLenum glGetError(void)
{
	sgxl::Context *context = currentContext();
	return context != 0 ? context->consumeError() : GL_NO_ERROR;
}

void glEnable(GLenum cap)
{
	{
		sgxl::Context *sgxlListContext = currentContext();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)cap };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpEnable, sgxlListArgs, 1u)) { return; }
		}
	}

	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	context->enableCapability(cap);
}

void glDisable(GLenum cap)
{
	{
		sgxl::Context *sgxlListContext = currentContext();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)cap };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpDisable, sgxlListArgs, 1u)) { return; }
		}
	}

	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	context->disableCapability(cap);
}

GLboolean glIsEnabled(GLenum cap)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return GL_FALSE;
	}
	if (sgxl::StateCache::capabilityFromEnum(cap) < 0)
	{
		context->setError(GL_INVALID_ENUM);
		return GL_FALSE;
	}
	return context->isCapabilityEnabled(cap) ? GL_TRUE : GL_FALSE;
}

void glViewport(GLint x, GLint y, GLsizei width, GLsizei height)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (width < 0 || height < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	{
		uint32_t listArgs[4] = { (uint32_t)x, (uint32_t)y, (uint32_t)width, (uint32_t)height };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpViewport, listArgs, 4u)) { return; }
	}
	context->setViewport(x, y, width, height);
}

void glScissor(GLint x, GLint y, GLsizei width, GLsizei height)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (width < 0 || height < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	{
		uint32_t listArgs[4] = { (uint32_t)x, (uint32_t)y, (uint32_t)width, (uint32_t)height };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpScissor, listArgs, 4u)) { return; }
	}
	context->setScissor(x, y, width, height);
}

void glClearColor(GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha)
{
	{
		sgxl::Context *sgxlListContext = currentContext();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(red), sgxl::displayListFloatBits(green), sgxl::displayListFloatBits(blue), sgxl::displayListFloatBits(alpha) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpClearColor, sgxlListArgs, 4u)) { return; }
		}
	}

	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setClearColor(red, green, blue, alpha);
	}
}

void glClearColorx(GLclampx red, GLclampx green, GLclampx blue, GLclampx alpha)
{
	// GL fixed point is 16.16; coordinates are clamped to [0,1] by GL.
	const float rf = sgxl::fixedToFloat(red);
	const float gf = sgxl::fixedToFloat(green);
	const float bf = sgxl::fixedToFloat(blue);
	const float af = sgxl::fixedToFloat(alpha);
	glClearColor(sgxl::math::clampf(rf, 0.0f, 1.0f), sgxl::math::clampf(gf, 0.0f, 1.0f),
		sgxl::math::clampf(bf, 0.0f, 1.0f), sgxl::math::clampf(af, 0.0f, 1.0f));
}

void glClearDepth(GLdouble depth)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setClearDepth((float)depth);
	}
}

void glClearDepthf(GLclampf depth)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		{
				uint32_t listArgs[1] = { sgxl::displayListFloatBits(depth) };
				if (context->recordDisplayListCommand(sgxl::kDisplayListOpClearDepth, listArgs, 1u)) { return; }
		}
		context->setClearDepth(depth);
	}
}

void glClearDepthx(GLclampx depth)
{
	glClearDepth((GLdouble)sgxl::fixedToFloat(depth));
}

void glClearStencil(GLint stencil)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setClearStencil(stencil);
	}
}

void glClear(GLbitfield mask)
{
	SGXL_GLPROF(0);
	{
		sgxl::Context *sgxlListContext = currentContext();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)mask };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpClear, sgxlListArgs, 1u)) { return; }
		}
	}

	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	const GLbitfield validMask = GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT
		| GL_STENCIL_BUFFER_BIT;
	if ((mask & ~validMask) != 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->clear(mask);
}

void glBlendFunc(GLenum sfactor, GLenum dfactor)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (!sgxl::api::isValidBlendFactor(sfactor) || !sgxl::api::isValidBlendFactor(dfactor))
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	{
		uint32_t listArgs[2] = { (uint32_t)sfactor, (uint32_t)dfactor };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpBlendFunc, listArgs, 2u)) { return; }
	}
	context->setBlendFunc(sfactor, dfactor);
}

void glBlendFuncSeparate(GLenum srcRGB, GLenum dstRGB, GLenum srcAlpha, GLenum dstAlpha)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (!sgxl::api::isValidBlendFactor(srcRGB) || !sgxl::api::isValidBlendFactor(dstRGB)
		|| !sgxl::api::isValidBlendFactor(srcAlpha) || !sgxl::api::isValidBlendFactor(dstAlpha))
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	{
		uint32_t listArgs[4] = { (uint32_t)srcRGB, (uint32_t)dstRGB, (uint32_t)srcAlpha,
			(uint32_t)dstAlpha };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpBlendFuncSeparate,
			listArgs, 4u)) { return; }
	}
	context->setBlendFuncSeparate(srcRGB, dstRGB, srcAlpha, dstAlpha);
}

void glBlendEquation(GLenum mode)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (!sgxl::api::isValidBlendEquation(mode))
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	{
		uint32_t listArgs[1] = { (uint32_t)mode };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpBlendEquation,
			listArgs, 1u)) { return; }
	}
	context->setBlendEquation(mode);
}

void glBlendEquationSeparate(GLenum modeRGB, GLenum modeAlpha)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (!sgxl::api::isValidBlendEquation(modeRGB) || !sgxl::api::isValidBlendEquation(modeAlpha))
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	{
		uint32_t listArgs[2] = { (uint32_t)modeRGB, (uint32_t)modeAlpha };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpBlendEquationSeparate,
			listArgs, 2u)) { return; }
	}
	context->setBlendEquationSeparate(modeRGB, modeAlpha);
}

void glColorMask(GLboolean red, GLboolean green, GLboolean blue, GLboolean alpha)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		{
				uint32_t listArgs[4] = { (uint32_t)(red ? 1u : 0u), (uint32_t)(green ? 1u : 0u), (uint32_t)(blue ? 1u : 0u), (uint32_t)(alpha ? 1u : 0u) };
				if (context->recordDisplayListCommand(sgxl::kDisplayListOpColorMask, listArgs, 4u)) { return; }
		}
		context->setColorMask(red, green, blue, alpha);
	}
}

void glDepthFunc(GLenum func)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (!sgxl::api::isValidDepthFunc(func))
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	{
		uint32_t listArgs[1] = { (uint32_t)func };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpDepthFunc, listArgs, 1u)) { return; }
	}
	context->setDepthFunc(func);
}

void glDepthMask(GLboolean flag)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		{
				uint32_t listArgs[1] = { (uint32_t)(flag ? 1u : 0u) };
				if (context->recordDisplayListCommand(sgxl::kDisplayListOpDepthMask, listArgs, 1u)) { return; }
		}
		context->setDepthMask(flag);
	}
}

void glDepthRangef(GLclampf nearVal, GLclampf farVal)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setDepthRange(nearVal, farVal);
	}
}

void glCullFace(GLenum mode)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (mode != GL_FRONT && mode != GL_BACK && mode != GL_FRONT_AND_BACK)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	{
		uint32_t listArgs[1] = { (uint32_t)mode };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpCullFace, listArgs, 1u)) { return; }
	}
	context->setCullFace(mode);
}

void glFrontFace(GLenum mode)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (mode != GL_CW && mode != GL_CCW)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	{
		uint32_t listArgs[1] = { (uint32_t)mode };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpFrontFace, listArgs, 1u)) { return; }
	}
	context->setFrontFace(mode);
}

void glHint(GLenum target, GLenum mode)
{
	// GL1 hint hints are performance-only; sgxl records nothing. Accepted so GL1 apps
	// that call glHint() do not hit the unimplemented stub error path.
	SGXL_UNUSED(target);
	SGXL_UNUSED(mode);
}

void glLineWidth(GLfloat width)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (width <= 0.0f)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	{
		uint32_t listArgs[1] = { sgxl::displayListFloatBits(width) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpLineWidth, listArgs, 1u)) { return; }
	}
	context->setLineWidth(width);
}

void glPixelStorei(GLenum pname, GLint param)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setPixelStore(pname, param);
	}
}

// ---------------------------------------------------------------------------
// Extension advertising.
// GL_EXT_packed_float is advertised for the implemented GL_R11F_G11F_B10F texture path;
// its renderable use is not supported.
// ---------------------------------------------------------------------------
namespace {

const char *const kSgxlExtensions[] = {
	"GL_AMD_compressed_ATC_texture",
	"GL_ARB_fragment_shader",
	"GL_ARB_framebuffer_object",
	"GL_ARB_get_program_binary",
	"GL_ARB_multitexture",
	"GL_ARB_sampler_objects",
	"GL_ARB_shading_language_100",
	"GL_ARB_texture_compression",
	"GL_ARB_texture_compression_rgtc",
	"GL_ARB_texture_env_dot3",
	"GL_ARB_vertex_buffer_object",
	"GL_EXT_abgr",
	"GL_EXT_bgra",
	"GL_EXT_debug_marker",
	"GL_EXT_direct_state_access",
	"GL_EXT_draw_instanced",
	"GL_EXT_framebuffer_object",
	"GL_EXT_map_buffer_range",
	"GL_EXT_multisampled_render_to_texture",
	"GL_EXT_packed_depth_stencil",
	"GL_EXT_packed_float",
	"GL_EXT_read_format_bgra",
	"GL_EXT_texture_compression_dxt1",
	"GL_EXT_texture_compression_dxt3",
	"GL_EXT_texture_compression_dxt5",
	"GL_EXT_texture_compression_s3tc",
	"GL_EXT_texture_env_add",
	"GL_EXT_texture_env_combine",
	"GL_EXT_texture_format_BGRA8888",
	"GL_EXT_Cg_shader",
	"GL_EXT_color_buffer_half_float",
	"GL_IMG_texture_compression_pvrtc",
	"GL_IMG_user_clip_plane",
	"GL_NVX_gpu_memory_info",
	// Advertise GL_NV_fbo_color_attachments while reporting MAX_COLOR_ATTACHMENTS=1 and
	// rejecting non-zero colour attachments.
	"GL_NV_fbo_color_attachments",
	"GL_OES_compressed_ETC1_RGB8_texture",
	"GL_OES_compressed_paletted_texture",
	"GL_OES_depth24",
	"GL_OES_framebuffer_object",
	"GL_OES_get_program_binary",
	"GL_OES_mapbuffer",
	"GL_OES_packed_depth_stencil",
	"GL_OES_rgb8_rgba8",
	"GL_OES_texture_float",
	"GL_OES_texture_half_float",
	"GL_OES_texture_half_float_linear",
	"GL_OES_texture_npot",
	"GL_OES_vertex_array_object",
	"GL_OES_vertex_half_float",
	"GL_WIN_phong_shading",
};

const uint32_t kSgxlExtensionCount =
	sizeof(kSgxlExtensions) / sizeof(kSgxlExtensions[0]);

const char *extensionString()
{
	static char *cached = 0;
	if (cached != 0)
	{
		return cached;
	}
	uint32_t size = 0;
	for (uint32_t i = 0; i < kSgxlExtensionCount; i++)
	{
		size += (uint32_t)strlen(kSgxlExtensions[i]) + 1u;
	}
	cached = (char *)sgxl::mem::allocate(size + 1u, 8);
	if (cached == 0)
	{
		return "";
	}
	cached[0] = 0;
	for (uint32_t i = 0; i < kSgxlExtensionCount; i++)
	{
		strcat(cached, kSgxlExtensions[i]);
		if (i + 1u < kSgxlExtensionCount)
		{
			strcat(cached, " ");
		}
	}
	return cached;
}

} // namespace

namespace {

// GL_EXT_debug_marker: markers only matter to external profilers; accepted as no-ops.
void debugMarkerNoop()
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		(void)context;
	}
}

} // namespace

void glPushGroupMarkerEXT(GLsizei length, const GLchar *marker)
{
	(void)length;
	(void)marker;
	debugMarkerNoop();
}

void glPopGroupMarkerEXT(void)
{
	debugMarkerNoop();
}

void glInsertEventMarkerEXT(GLsizei length, const GLchar *marker)
{
	(void)length;
	(void)marker;
	debugMarkerNoop();
}

// GL ES 2.0 core query: sgxl lowers shaders with a fixed precision model; report the GLES2
// minimum guarantees (mediump) and highp availability.
void glGetShaderPrecisionFormat(GLenum shaderType, GLenum precisionType, GLint *range,
	GLint *precision)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (shaderType != GL_VERTEX_SHADER && shaderType != GL_FRAGMENT_SHADER)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	GLint outRange = 0;
	GLint outPrecision = 0;
	switch (precisionType)
	{
	case GL_LOW_FLOAT:
	case GL_MEDIUM_FLOAT:
		outRange = 15;
		outPrecision = 10;
		break;
	case GL_HIGH_FLOAT:
		outRange = 127;
		outPrecision = 23;
		break;
	case GL_LOW_INT:
		outRange = 8;
		outPrecision = 0;
		break;
	case GL_MEDIUM_INT:
		outRange = 15;
		outPrecision = 0;
		break;
	case GL_HIGH_INT:
		outRange = 31;
		outPrecision = 0;
		break;
	default:
		context->setError(GL_INVALID_ENUM);
		return;
	}
	if (range != 0) { *range = outRange; }
	if (precision != 0) { *precision = outPrecision; }
}

const GLubyte *glGetString(GLenum name)
{
	switch (name)
	{
	case GL_VENDOR:
		return (const GLubyte *)"sgxl";
	case GL_RENDERER:
		return (const GLubyte *)"SGX543MP4+";
	case GL_VERSION:
		return (const GLubyte *)"OpenGL ES 2.0 sgxl";
	case GL_SHADING_LANGUAGE_VERSION:
		return (const GLubyte *)"1.00 ES";
	case GL_EXTENSIONS:
		return (const GLubyte *)extensionString();
	default:
		reportContextError(GL_INVALID_ENUM);
		return 0;
	}
}

void glStencilFunc(GLenum func, GLint ref, GLuint mask)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setStencilFuncSeparate(GL_FRONT_AND_BACK, func, ref, mask);
	}
}

void glStencilFuncSeparate(GLenum face, GLenum func, GLint ref, GLuint mask)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setStencilFuncSeparate(face, func, ref, mask);
	}
}

void glStencilMask(GLuint mask)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setStencilMaskSeparate(GL_FRONT_AND_BACK, mask);
	}
}

void glStencilMaskSeparate(GLenum face, GLuint mask)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setStencilMaskSeparate(face, mask);
	}
}

void glStencilOp(GLenum sfail, GLenum dpfail, GLenum dppass)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setStencilOpSeparate(GL_FRONT_AND_BACK, sfail, dpfail, dppass);
	}
}

void glStencilOpSeparate(GLenum face, GLenum sfail, GLenum dpfail, GLenum dppass)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setStencilOpSeparate(face, sfail, dpfail, dppass);
	}
}

void glDepthRangex(GLfixed nearVal, GLfixed farVal)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setDepthRange((float)nearVal * (1.0f / 65536.0f),
			(float)farVal * (1.0f / 65536.0f));
	}
}

void glGetDoublev(GLenum pname, GLdouble *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getDoublev(pname, data);
	}
}

void glReadBuffer(GLenum mode)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setReadBuffer(mode);
	}
}

void glDrawBuffer(GLenum mode)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setDrawBuffer(mode);
	}
}

void glReadPixels(GLint x, GLint y, GLsizei width, GLsizei height, GLenum format,
	GLenum type, GLvoid *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->readPixels(x, y, width, height, format, type, data);
	}
}

void glGetIntegerv(GLenum pname, GLint *data)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || data == 0)
	{
		return;
	}
	switch (pname)
	{
	case GL_NUM_EXTENSIONS:
		data[0] = (GLint)kSgxlExtensionCount;
		return;
	case GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX: // KiB: VRAM pool total
		data[0] = (GLint)(sgxl::Library::get().getMemoryTotal(0u) / 1024u);
		return;
	case GL_GPU_MEMORY_INFO_TOTAL_AVAILABLE_MEMORY_NVX: // KiB: all pools
		data[0] = (GLint)(sgxl::Library::get().getMemoryTotal(5u) / 1024u);
		return;
	case GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX: // KiB: VRAM free
		data[0] = (GLint)(sgxl::Library::get().getMemoryFree(0u) / 1024u);
		return;
	default:
		break;
	}
	context->getIntegerv(pname, data);
}

void glGetFloatv(GLenum pname, GLfloat *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getFloatv(pname, data);
	}
}

void glGetBooleanv(GLenum pname, GLboolean *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getBooleanv(pname, data);
	}
}

void glFinish(void)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->finish();
	}
#ifdef SGXL_OPTION_PROFILE
	{
		unsigned long long total = 0u;
		for (int i = 0; i < 10; i++) { total += sgxl::api::g_glProf[i].m_us; }
		printf("GLPROF clear=%llu/%llu bind=%llu/%llu ena=%llu/%llu dis=%llu/%llu ptr=%llu/%llu use=%llu/%llu u4=%llu/%llu m3=%llu/%llu m4=%llu/%llu draw=%llu/%llu total=%llu\n",
			(unsigned long long)sgxl::api::g_glProf[0].m_us,(unsigned long long)sgxl::api::g_glProf[0].m_calls,
			(unsigned long long)sgxl::api::g_glProf[1].m_us,(unsigned long long)sgxl::api::g_glProf[1].m_calls,
			(unsigned long long)sgxl::api::g_glProf[2].m_us,(unsigned long long)sgxl::api::g_glProf[2].m_calls,
			(unsigned long long)sgxl::api::g_glProf[3].m_us,(unsigned long long)sgxl::api::g_glProf[3].m_calls,
			(unsigned long long)sgxl::api::g_glProf[4].m_us,(unsigned long long)sgxl::api::g_glProf[4].m_calls,
			(unsigned long long)sgxl::api::g_glProf[5].m_us,(unsigned long long)sgxl::api::g_glProf[5].m_calls,
			(unsigned long long)sgxl::api::g_glProf[6].m_us,(unsigned long long)sgxl::api::g_glProf[6].m_calls,
			(unsigned long long)sgxl::api::g_glProf[7].m_us,(unsigned long long)sgxl::api::g_glProf[7].m_calls,
			(unsigned long long)sgxl::api::g_glProf[8].m_us,(unsigned long long)sgxl::api::g_glProf[8].m_calls,
			(unsigned long long)sgxl::api::g_glProf[9].m_us,(unsigned long long)sgxl::api::g_glProf[9].m_calls,
			total);
		fflush(stdout);
		for (int i = 0; i < 10; i++) { sgxl::api::g_glProf[i].m_us = 0u; sgxl::api::g_glProf[i].m_calls = 0u; }
	}
#endif
}

void glFlush(void)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->flush();
	}
}

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------

void glGenBuffers(GLsizei n, GLuint *buffers)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->genBuffers(n, buffers);
	}
}

void glBindBuffer(GLenum target, GLuint buffer)
{
	SGXL_GLPROF(1);
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[2] = { (uint32_t)target, (uint32_t)buffer };
		context->noteRecordedBufferBinding((uint32_t)target, (uint32_t)buffer);
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpBindBuffer, listArgs, 2u))
		{
			return;
		}
		context->bindBuffer(target, buffer);
	}
}

void glDeleteBuffers(GLsizei n, const GLuint *buffers)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->deleteBuffers(n, buffers);
	}
}

void glBufferData(GLenum target, GLsizei size, const GLvoid *data, GLenum usage)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (size < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->bufferData(target, (uint32_t)size, data, usage);
}

void glBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void *data)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (offset < 0 || (int32_t)size < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->bufferSubData(target, (uint32_t)offset, size, data);
}

GLboolean glIsBuffer(GLuint buffer)
{
	sgxl::Context *context = currentContext();
	return (context != 0 && context->isBuffer(buffer)) ? GL_TRUE : GL_FALSE;
}

// ---------------------------------------------------------------------------
// Vertex attributes
// ---------------------------------------------------------------------------

void glEnableVertexAttribArray(GLuint index)
{
	SGXL_GLPROF(2);
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[1] = { (uint32_t)index };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpEnableVertexAttribArray,
			listArgs, 1u))
		{
			return;
		}
		context->enableVertexAttribArray(index);
	}
}

void glDisableVertexAttribArray(GLuint index)
{
	SGXL_GLPROF(3);
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[1] = { (uint32_t)index };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpDisableVertexAttribArray,
			listArgs, 1u))
		{
			return;
		}
		context->disableVertexAttribArray(index);
	}
}

void glVertexAttribPointer(GLuint index, GLint size, GLenum type, GLboolean normalized,
	GLsizei stride, const void *pointer)
{
	SGXL_GLPROF(4);
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[6] = { (uint32_t)index, (uint32_t)size, (uint32_t)type,
			(uint32_t)(normalized ? 1u : 0u), (uint32_t)stride,
			(uint32_t)(uintptr_t)pointer };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpVertexAttribPointer,
			listArgs, 6u))
		{
			return;
		}
		context->vertexAttribPointer(index, size, type, normalized, stride, pointer);
	}
}

void glVertexAttribDivisor(GLuint index, GLuint divisor)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->vertexAttribDivisor(index, divisor);
	}
}

void glVertexAttrib4f(GLuint index, GLfloat x, GLfloat y, GLfloat z, GLfloat w)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->vertexAttrib4f(index, x, y, z, w);
	}
}

// ---------------------------------------------------------------------------
// Shaders / programs
// ---------------------------------------------------------------------------

GLuint glCreateShader(GLenum shaderType)
{
	sgxl::Context *context = currentContext();
	return context != 0 ? context->createShader(shaderType) : 0;
}

void glDeleteShader(GLuint shader)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->deleteShader(shader);
	}
}

void glShaderSource(GLuint handle, GLsizei count, const GLchar *const *string,
	const GLint *length)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->shaderSource(handle, count, string, length);
	}
}

void glCompileShader(GLuint shader)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->compileShader(shader);
	}
}

void glGetShaderiv(GLuint handle, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getShaderParameter(handle, pname, params);
	}
}

void glGetShaderInfoLog(GLuint handle, GLsizei maxLength, GLsizei *length,
	GLchar *infoLog)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getShaderInfoLog(handle, maxLength, length, infoLog);
	}
}

GLboolean glIsShader(GLuint shader)
{
	sgxl::Context *context = currentContext();
	return (context != 0 && context->isShader(shader)) ? GL_TRUE : GL_FALSE;
}

GLuint glCreateProgram(void)
{
	sgxl::Context *context = currentContext();
	return context != 0 ? context->createProgram() : 0;
}

void glDeleteProgram(GLuint program)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->deleteProgram(program);
	}
}

void glAttachShader(GLuint program, GLuint shader)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->attachShader(program, shader);
	}
}

void glBindAttribLocation(GLuint program, GLuint index, const GLchar *name)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->bindAttribLocation(program, index, name);
	}
}

void glLinkProgram(GLuint program)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->linkProgram(program);
	}
}

void glUseProgram(GLuint program)
{
	SGXL_GLPROF(5);
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[1] = { (uint32_t)program };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpUseProgram, listArgs, 1u))
		{
			return;
		}
		context->useProgram(program);
	}
}

GLboolean glIsProgram(GLuint program)
{
	sgxl::Context *context = currentContext();
	return (context != 0 && context->isProgram(program)) ? GL_TRUE : GL_FALSE;
}

void glGetProgramiv(GLuint program, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getProgramParameter(program, pname, params);
	}
}

void glGetProgramInfoLog(GLuint program, GLsizei maxLength, GLsizei *length,
	GLchar *infoLog)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getProgramInfoLog(program, maxLength, length, infoLog);
	}
}

GLint glGetUniformLocation(GLuint program, const GLchar *name)
{
	sgxl::Context *context = currentContext();
	return context != 0 ? context->getUniformLocation(program, name) : -1;
}

GLint glGetAttribLocation(GLuint program, const GLchar *name)
{
	sgxl::Context *context = currentContext();
	return context != 0 ? context->getAttribLocation(program, name) : -1;
}

// ---------------------------------------------------------------------------
// Uniforms (float / int setters and matrices)
// ---------------------------------------------------------------------------

void glUniform1f(GLint location, GLfloat v0)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[2] = { (uint32_t)location, sgxl::displayListFloatBits(v0) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpUniform1f, listArgs, 2u))
		{
			return;
		}
		context->setUniformFloat(location, GL_FLOAT, 1, 1, &v0);
	}
}

void glUniform1fv(GLint location, GLsizei count, const GLfloat *value)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || value == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->setUniformFloat(location, GL_FLOAT, 1, (uint32_t)count, value);
}

void glUniform1i(GLint location, GLint v0)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[2] = { (uint32_t)location, (uint32_t)v0 };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpUniform1i, listArgs, 2u))
		{
			return;
		}
		context->setUniformInt(location, GL_INT, 1, 1, &v0);
	}
}

void glUniform1iv(GLint location, GLsizei count, const GLint *value)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || value == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->setUniformInt(location, GL_INT, 1, (uint32_t)count, value);
}

void glUniform2f(GLint location, GLfloat v0, GLfloat v1)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[3] = { (uint32_t)location, sgxl::displayListFloatBits(v0),
			sgxl::displayListFloatBits(v1) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpUniform2f, listArgs, 3u))
		{
			return;
		}
		const GLfloat values[2] = { v0, v1 };
		context->setUniformFloat(location, GL_FLOAT_VEC2, 2, 1, values);
	}
}

void glUniform2fv(GLint location, GLsizei count, const GLfloat *value)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || value == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->setUniformFloat(location, GL_FLOAT_VEC2, 2, (uint32_t)count, value);
}

void glUniform3f(GLint location, GLfloat v0, GLfloat v1, GLfloat v2)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[4] = { (uint32_t)location, sgxl::displayListFloatBits(v0),
			sgxl::displayListFloatBits(v1), sgxl::displayListFloatBits(v2) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpUniform3f, listArgs, 4u))
		{
			return;
		}
		const GLfloat values[3] = { v0, v1, v2 };
		context->setUniformFloat(location, GL_FLOAT_VEC3, 3, 1, values);
	}
}

void glUniform3fv(GLint location, GLsizei count, const GLfloat *value)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || value == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->setUniformFloat(location, GL_FLOAT_VEC3, 3, (uint32_t)count, value);
}

void glUniform4f(GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[5] = { (uint32_t)location, sgxl::displayListFloatBits(v0),
			sgxl::displayListFloatBits(v1), sgxl::displayListFloatBits(v2),
			sgxl::displayListFloatBits(v3) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpUniform4f, listArgs, 5u))
		{
			return;
		}
		const GLfloat values[4] = { v0, v1, v2, v3 };
		context->setUniformFloat(location, GL_FLOAT_VEC4, 4, 1, values);
	}
}

void glUniform4fv(GLint location, GLsizei count, const GLfloat *value)
{
	SGXL_GLPROF(6);
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || value == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->setUniformFloat(location, GL_FLOAT_VEC4, 4, (uint32_t)count, value);
}

void glUniformMatrix2fv(GLint location, GLsizei count, GLboolean transpose,
	const GLfloat *value)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || value == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->setUniformMatrix(location, GL_FLOAT_MAT2, 2, (uint32_t)count, value, transpose);
}

void glUniformMatrix3fv(GLint location, GLsizei count, GLboolean transpose,
	const GLfloat *value)
{
	SGXL_GLPROF(7);
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || value == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->setUniformMatrix(location, GL_FLOAT_MAT3, 3, (uint32_t)count, value, transpose);
}

void glUniformMatrix4fv(GLint location, GLsizei count, GLboolean transpose,
	const GLfloat *value)
{
	SGXL_GLPROF(8);
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || value == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->setUniformMatrix(location, GL_FLOAT_MAT4, 4, (uint32_t)count, value, transpose);
}

// ---------------------------------------------------------------------------
// Draw calls
// ---------------------------------------------------------------------------

void glDrawArrays(GLenum mode, GLint first, GLsizei count)
{
	SGXL_GLPROF(9);
	{
		sgxl::Context *sgxlListContext = currentContext();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)mode, (uint32_t)first, (uint32_t)count };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpDrawArrays, sgxlListArgs, 3u)) { return; }
		}
	}

	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->drawArrays(mode, first, (uint32_t)count);
}

void glDrawArraysInstanced(GLenum mode, GLint first, GLsizei count, GLsizei primcount)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || primcount < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->drawArraysInstanced(mode, first, (uint32_t)count, (uint32_t)primcount);
}

void glDrawElements(GLenum mode, GLsizei count, GLenum type, const GLvoid *indices)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	const bool compilingList = context->isCompilingDisplayList();
	const uint32_t elementBuffer = compilingList ? context->getCompileElementArrayBuffer()
		: context->getCurrentElementArrayBuffer();
	if (count > 0 && compilingList && elementBuffer != 0u)
	{
		// Indexed draw from an element-array buffer: record the offset; the list's recorded
		// BindBuffer(ELEMENT_ARRAY_BUFFER) restores the buffer binding on replay.
		uint32_t listArgs[4] = { (uint32_t)mode, (uint32_t)count, (uint32_t)type,
			(uint32_t)(uintptr_t)indices };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpDrawElementsBuffer,
			listArgs, 4u))
		{
			return;
		}
	}
	if (count > 0 && indices != 0 && compilingList && elementBuffer == 0u)
	{
		uint32_t elementBytes = 0u;
		if (type == GL_UNSIGNED_BYTE) { elementBytes = 1u; }
		else if (type == GL_UNSIGNED_SHORT) { elementBytes = 2u; }
		else if (type == GL_UNSIGNED_INT) { elementBytes = 4u; }
		const uint64_t byteCount = (uint64_t)(uint32_t)count * elementBytes;
		if (elementBytes != 0u && byteCount <= 0xFFFFFFFFull)
		{
			const uint32_t dataOffset = context->recordDisplayListData(indices,
				(uint32_t)byteCount);
			if (dataOffset != sgxl::kInvalidDisplayListOffset)
			{
				uint32_t listArgs[4] = { (uint32_t)mode, (uint32_t)count,
					(uint32_t)type, dataOffset };
				if (context->recordDisplayListCommand(
					sgxl::kDisplayListOpDrawElements, listArgs, 4u))
				{
					return;
				}
			}
		}
	}
	context->drawElements(mode, (uint32_t)count, type, indices);
}

void glDrawElementsInstanced(GLenum mode, GLsizei count, GLenum type,
	const void *indices, GLsizei primcount)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0 || primcount < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->drawElementsInstanced(mode, (uint32_t)count, type, indices, (uint32_t)primcount);
}

void glDrawElementsBaseVertex(GLenum mode, GLsizei count, GLenum type,
	const GLvoid *indices, GLint baseVertex)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->drawElementsBaseVertex(mode, (uint32_t)count, type, indices, baseVertex);
}

void glDrawRangeElements(GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type,
	const void *indices)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->drawRangeElements(mode, start, end, (uint32_t)count, type, indices);
}

void glMultiDrawArrays(GLenum mode, const GLint *first, const GLsizei *count,
	GLsizei drawcount)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (first == 0 || count == 0 || drawcount < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->multiDrawArrays(mode, first, (const uint32_t *)count, (uint32_t)drawcount);
}

void glMultiDrawElements(GLenum mode, const GLsizei *count, GLenum type,
	const GLvoid *const *indices, GLsizei drawcount)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count == 0 || indices == 0 || drawcount < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->multiDrawElements(mode, (const uint32_t *)count, type, indices,
		(uint32_t)drawcount);
}

// ---------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------

void glGenTextures(GLsizei n, GLuint *textures)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->genTextures(n, textures);
	}
}

void glBindTexture(GLenum target, GLuint texture)
{
	{
		sgxl::Context *sgxlListContext = currentContext();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)target, (uint32_t)texture };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpBindTexture, sgxlListArgs, 2u)) { return; }
		}
	}

	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->bindTexture(target, texture);
	}
}

void glDeleteTextures(GLsizei n, const GLuint *textures)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->deleteTextures(n, textures);
	}
}

void glActiveTexture(GLenum texture)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->activeTexture(texture);
	}
}

// Display-list texture uploads: copy the caller's pixel data into the active list at compile
// time (GL copies image data into display lists) when the source layout can be captured with
// the current unpack state. Returns false when the call should execute normally (not compiling,
// unsupported format/type, or nonzero unpack skip state).
static bool displayListTexUploadBytes(sgxl::Context *context, GLsizei width, GLsizei height,
	GLenum format, GLenum type, const void *data, uint32_t *outBytes)
{
	if (context == 0 || !context->isCompilingDisplayList() || data == 0 || width <= 0 ||
		height <= 0)
	{
		return false;
	}
	uint32_t bytesPerPixel = 0u;
	if (type == GL_UNSIGNED_BYTE)
	{
		switch (format)
		{
		case GL_RGBA: case GL_RGBA8_OES: case GL_BGRA: bytesPerPixel = 4u; break; // RGBA/BGRA
		case GL_RGB: case GL_RGB8_OES: case GL_BGR: bytesPerPixel = 3u; break;  // RGB/BGR
		case GL_RED: case GL_R8: case GL_ALPHA: case GL_LUMINANCE:
			bytesPerPixel = 1u; break;
		case GL_RG: case GL_RG8: case GL_LUMINANCE_ALPHA: bytesPerPixel = 2u; break;
		default: break;
		}
	}
	else if (type == GL_UNSIGNED_SHORT_5_6_5 && (format == GL_RGB || format == GL_RGB8_OES))
	{
		bytesPerPixel = 2u; // RGB565
	}
	else if ((type == GL_UNSIGNED_SHORT_4_4_4_4 || type == GL_UNSIGNED_SHORT_5_5_5_1) &&
		(format == GL_RGBA || format == GL_RGBA8))
	{
		bytesPerPixel = 2u; // RGBA4444 / RGBA5551
	}
	else if (type == GL_UNSIGNED_INT_8_8_8_8_REV && format == GL_BGRA)
	{
		bytesPerPixel = 4u; // BGRA U8U8U8U8_REV
	}
	else if (type == GL_FLOAT && (format == GL_RGBA || format == GL_RGB))
	{
		bytesPerPixel = format == GL_RGBA ? 16u : 12u;
	}
	if (bytesPerPixel == 0u)
	{
		return false;
	}
	int32_t alignment = 4;
	int32_t rowLength = 0;
	int32_t skipRows = 0;
	int32_t skipPixels = 0;
	context->getIntegerv(GL_UNPACK_ALIGNMENT, &alignment);
	context->getIntegerv(GL_UNPACK_ROW_LENGTH, &rowLength);
	context->getIntegerv(GL_UNPACK_SKIP_ROWS, &skipRows);
	context->getIntegerv(GL_UNPACK_SKIP_PIXELS, &skipPixels);
	if (alignment <= 0 || alignment > 8 || skipRows != 0 || skipPixels != 0)
	{
		return false;
	}
	const uint32_t rowPixels = rowLength > 0 ? (uint32_t)rowLength : (uint32_t)width;
	if (rowLength > 0 && rowLength < width)
	{
		return false;
	}
	const uint64_t rowBytes = (uint64_t)rowPixels * bytesPerPixel;
	const uint64_t rowStride = ((rowBytes + (uint64_t)alignment - 1u) /
		(uint64_t)alignment) * (uint64_t)alignment;
	const uint64_t total = rowStride * (uint64_t)height;
	if (total == 0u || total > 0xFFFFFFFFull)
	{
		return false;
	}
	*outBytes = (uint32_t)total;
	return true;
}

void glTexImage2D(GLenum target, GLint level, GLint internalFormat, GLsizei width,
	GLsizei height, GLint border, GLenum format, GLenum type, const GLvoid *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t imageBytes = 0u;
		if (displayListTexUploadBytes(context, width, height, format, type, data,
			&imageBytes))
		{
			const uint32_t dataOffset = context->recordDisplayListData(data, imageBytes);
			if (dataOffset != sgxl::kInvalidDisplayListOffset)
			{
				uint32_t listArgs[10] = { (uint32_t)target, (uint32_t)level,
					(uint32_t)internalFormat, (uint32_t)width, (uint32_t)height,
					(uint32_t)border, (uint32_t)format, (uint32_t)type, dataOffset,
					imageBytes };
				if (context->recordDisplayListCommand(sgxl::kDisplayListOpTexImage2D,
					listArgs, 10u))
				{
					return;
				}
			}
		}
		context->texImage2D(target, level, internalFormat, width, height, border, format,
			type, data);
	}
}

void glTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset,
	GLsizei width, GLsizei height, GLenum format, GLenum type, const GLvoid *pixels)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t imageBytes = 0u;
		if (displayListTexUploadBytes(context, width, height, format, type, pixels,
			&imageBytes))
		{
			const uint32_t dataOffset = context->recordDisplayListData(pixels, imageBytes);
			if (dataOffset != sgxl::kInvalidDisplayListOffset)
			{
				uint32_t listArgs[10] = { (uint32_t)target, (uint32_t)level,
					(uint32_t)xoffset, (uint32_t)yoffset, (uint32_t)width,
					(uint32_t)height, (uint32_t)format, (uint32_t)type, dataOffset,
					imageBytes };
				if (context->recordDisplayListCommand(sgxl::kDisplayListOpTexSubImage2D,
					listArgs, 10u))
				{
					return;
				}
			}
		}
		context->texSubImage2D(target, level, xoffset, yoffset, width, height, format, type,
			pixels);
	}
}

void glTexParameteri(GLenum target, GLenum pname, GLint param)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->texParameteri(target, pname, param);
	}
}

void glTexParameterf(GLenum target, GLenum pname, GLfloat param)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->texParameterf(target, pname, param);
	}
}

void glTexParameteriv(GLenum target, GLenum pname, GLint *param)
{
	if (param == 0) { return; }
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->texParameteri(target, pname, param[0]);
	}
}

void glTexParameterx(GLenum target, GLenum pname, GLfixed param)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->texParameterf(target, pname, (GLfloat)((GLfloat)param / 65536.0f));
	}
}

void glPolygonOffsetx(GLfixed factor, GLfixed units)
{
	GLfloat factorFloat = (GLfloat)((GLfloat)factor / 65536.0f);
	GLfloat unitsFloat = (GLfloat)((GLfloat)units / 65536.0f);
	glPolygonOffset(factorFloat, unitsFloat);
}

void glGenerateMipmap(GLenum target)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->generateMipmap(target);
	}
}

GLboolean glIsTexture(GLuint texture)
{
	sgxl::Context *context = currentContext();
	return (context != 0 && context->isTexture(texture)) ? GL_TRUE : GL_FALSE;
}

// ---------------------------------------------------------------------------
// Framebuffers / samplers
// ---------------------------------------------------------------------------

void glGenFramebuffers(GLsizei n, GLuint *framebuffers)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->genFramebuffers(n, framebuffers);
	}
}

void glBindFramebuffer(GLenum target, GLuint framebuffer)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[2] = { (uint32_t)target, (uint32_t)framebuffer };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpBindFramebuffer, listArgs,
			2u))
		{
			return;
		}
		context->bindFramebuffer(target, framebuffer);
	}
}

void glBlitFramebuffer(GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0,
	GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	context->blitFramebuffer(srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1,
		(uint32_t)mask, (uint32_t)filter);
}

void glBlitNamedFramebuffer(GLuint readFramebuffer, GLuint drawFramebuffer, GLint srcX0,
	GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1,
	GLint dstY1, GLbitfield mask, GLenum filter)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	const uint32_t savedRead = context->getCurrentReadFramebuffer();
	const uint32_t savedDraw = context->getCurrentFramebuffer();
	context->bindFramebuffer(GL_READ_FRAMEBUFFER, readFramebuffer);
	context->bindFramebuffer(GL_DRAW_FRAMEBUFFER, drawFramebuffer);
	context->blitFramebuffer(srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1,
		(uint32_t)mask, (uint32_t)filter);
	context->bindFramebuffer(GL_READ_FRAMEBUFFER, savedRead);
	context->bindFramebuffer(GL_DRAW_FRAMEBUFFER, savedDraw);
}

void glDeleteFramebuffers(GLsizei n, const GLuint *framebuffers)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->deleteFramebuffers(n, framebuffers);
	}
}

void glFramebufferTexture2D(GLenum target, GLenum attachment, GLenum textarget,
	GLuint texture, GLint level)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->framebufferTexture2D(target, attachment, textarget, texture, level);
	}
}

GLenum glCheckFramebufferStatus(GLenum target)
{
	sgxl::Context *context = currentContext();
	return context != 0 ? context->checkFramebufferStatus(target) : 0;
}

GLboolean glIsFramebuffer(GLuint framebuffer)
{
	sgxl::Context *context = currentContext();
	return (context != 0 && context->isFramebuffer(framebuffer)) ? GL_TRUE : GL_FALSE;
}

// Direct-state-access (named) variants: implemented as temporary-binding aliases over the
// existing framebuffer/renderbuffer objects.
void glNamedFramebufferTexture(GLuint framebuffer, GLenum attachment, GLuint texture,
	GLint level)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	const uint32_t previous = context->getCurrentFramebuffer();
	context->bindFramebuffer(GL_FRAMEBUFFER, framebuffer);
	context->framebufferTexture2D(GL_FRAMEBUFFER, attachment, GL_TEXTURE_2D, texture, level);
	if (context->getCurrentFramebuffer() != previous)
	{
		context->bindFramebuffer(GL_FRAMEBUFFER, previous);
	}
}

void glNamedFramebufferRenderbuffer(GLuint framebuffer, GLenum attachment,
	GLenum renderbuffertarget, GLuint renderbuffer)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	const uint32_t previous = context->getCurrentFramebuffer();
	context->bindFramebuffer(GL_FRAMEBUFFER, framebuffer);
	context->framebufferRenderbuffer(GL_FRAMEBUFFER, attachment, renderbuffertarget,
		renderbuffer);
	if (context->getCurrentFramebuffer() != previous)
	{
		context->bindFramebuffer(GL_FRAMEBUFFER, previous);
	}
}

void glNamedRenderbufferStorage(GLuint renderbuffer, GLenum internalformat, GLsizei width,
	GLsizei height)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	const uint32_t previous = context->getCurrentRenderbuffer();
	context->bindRenderbuffer(GL_RENDERBUFFER, renderbuffer);
	context->renderbufferStorage(GL_RENDERBUFFER, internalformat, width, height);
	if (context->getCurrentRenderbuffer() != previous)
	{
		context->bindRenderbuffer(GL_RENDERBUFFER, previous);
	}
}

GLenum glCheckNamedFramebufferStatus(GLuint framebuffer, GLenum target)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return 0;
	}
	const uint32_t previous = context->getCurrentFramebuffer();
	context->bindFramebuffer(target, framebuffer);
	const uint32_t status = context->checkFramebufferStatus(target);
	if (context->getCurrentFramebuffer() != previous)
	{
		context->bindFramebuffer(target, previous);
	}
	return (GLenum)status;
}

void glGenSamplers(GLsizei n, GLuint *samplers)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->genSamplers(n, samplers);
	}
}

void glDeleteSamplers(GLsizei n, const GLuint *samplers)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->deleteSamplers(n, samplers);
	}
}

void glBindSampler(GLuint unit, GLuint sampler)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->bindSampler(unit, sampler);
	}
}

void glSamplerParameteri(GLuint sampler, GLenum pname, GLint param)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->samplerParameteri(sampler, pname, param);
	}
}

// ---------------------------------------------------------------------------
// Front-end wiring for program introspection, VAO objects, buffer query/mapping,
// texture parameter query and blend/raster setters.
// ---------------------------------------------------------------------------

void glGetAttachedShaders(GLuint program, GLsizei maxCount, GLsizei *count,
	GLuint *shaders)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getAttachedShaders(program, maxCount, count, shaders);
	}
}

void glGetShaderSource(GLuint shader, GLsizei bufSize, GLsizei *length,
	GLchar *source)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getShaderSource(shader, bufSize, length, source);
	}
}

void glGenVertexArrays(GLsizei n, GLuint *arrays)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->genVertexArrays(n, arrays);
	}
}

void glBindVertexArray(GLuint array)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->bindVertexArray(array);
	}
}

void glDeleteVertexArrays(GLsizei n, const GLuint *arrays)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->deleteVertexArrays(n, arrays);
	}
}

void glGetBufferParameteriv(GLenum target, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getBufferParameter(target, pname, params);
	}
}

void glGetBufferPointerv(GLenum target, GLenum pname, void **params)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || params == 0)
	{
		return;
	}
	if (pname != GL_BUFFER_MAP_POINTER)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	*params = context->getBufferPointer(target);
}

void glGetBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, void *data)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (offset < 0 || (int32_t)size < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->getBufferSubData(target, (uint32_t)offset, size, data);
}

void *glMapBuffer(GLenum target, GLenum access)
{
	sgxl::Context *context = currentContext();
	return context != 0 ? context->mapBuffer(target, access) : 0;
}

GLboolean glUnmapBuffer(GLenum target)
{
	sgxl::Context *context = currentContext();
	return (context != 0 && context->unmapBuffer(target)) ? GL_TRUE : GL_FALSE;
}

void glPolygonOffset(GLfloat factor, GLfloat units)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setPolygonOffset(factor, units);
	}
}

void glPointSize(GLfloat size)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (size <= 0.0f)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	{
		uint32_t listArgs[1] = { sgxl::displayListFloatBits(size) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpPointSize, listArgs, 1u)) { return; }
	}
	context->setPointSize(size);
}

void glDepthRange(GLdouble nearVal, GLdouble farVal)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setDepthRange((float)nearVal, (float)farVal);
	}
}
void glTexImage1D(GLenum target, GLint level, GLint internalFormat, GLsizei width, GLint border, GLenum format, GLenum type, const GLvoid *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setError(GL_INVALID_ENUM);
	}
}
void glTexSubImage1D(GLenum target, GLint level, GLint xoffset, GLsizei width, GLenum format, GLenum type, const GLvoid *pixels)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setError(GL_INVALID_ENUM);
	}
}
void glTextureImage1D(GLuint texture, GLint level, GLint internalFormat, GLsizei width, GLint border, GLenum format, GLenum type, const GLvoid *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setError(GL_INVALID_ENUM);
	}
}
void glTextureSubImage1D(GLuint texture, GLint level, GLint xoffset, GLsizei width, GLenum format, GLenum type, const GLvoid *pixels)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setError(GL_INVALID_ENUM);
	}
}
void glFramebufferTexture(GLenum target, GLenum attachment, GLuint texture, GLint level)
{
	// GL 3.2 direct-state-access form of glFramebufferTexture2D. The samples (and VitaGL
	// apps) use it on the currently bound framebuffer with a 2D texture attachment; the
	// named variant already existed, so forward through the same Context operation.
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->framebufferTexture2D(target, attachment, GL_TEXTURE_2D, texture, level);
	}
}
void glFramebufferTexture2DMultisample(GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level, GLsizei samples)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->framebufferTexture2DMultisample(target, attachment, textarget, texture,
			level, samples);
	}
}

// GL_EXT_multisampled_render_to_texture entry point (alias of the VitaGL-named function).
void glFramebufferTexture2DMultisampleEXT(GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level, GLsizei samples)
{
	glFramebufferTexture2DMultisample(target, attachment, textarget, texture, level, samples);
}
void glFramebufferRenderbuffer(GLenum target, GLenum attachment, GLenum renderbuffertarget, GLuint renderbuffer)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->framebufferRenderbuffer(target, attachment, renderbuffertarget, renderbuffer);
	}
}

// ---------------------------------------------------------------------------
// Renderbuffer objects + framebuffer attachment queries (FBO completeness).
// ---------------------------------------------------------------------------

void glGenRenderbuffers(GLsizei n, GLuint *renderbuffers)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->genRenderbuffers(n, renderbuffers);
	}
}

void glBindRenderbuffer(GLenum target, GLuint renderbuffer)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->bindRenderbuffer(target, renderbuffer);
	}
}

void glDeleteRenderbuffers(GLsizei n, const GLuint *renderbuffers)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->deleteRenderbuffers(n, renderbuffers);
	}
}

GLboolean glIsRenderbuffer(GLuint renderbuffer)
{
	sgxl::Context *context = currentContext();
	return (context != 0 && context->isRenderbuffer(renderbuffer)) ? GL_TRUE : GL_FALSE;
}

void glRenderbufferStorage(GLenum target, GLenum internalformat, GLsizei width, GLsizei height)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->renderbufferStorage(target, internalformat, width, height);
	}
}

void glRenderbufferStorageMultisample(GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->renderbufferStorageMultisample(target, samples, internalformat, width,
			height);
	}
}

void glRenderbufferStorageMultisampleEXT(GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height)
{
	glRenderbufferStorageMultisample(target, samples, internalformat, width, height);
}

void glGetRenderbufferParameteriv(GLenum target, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context != 0 && params != 0)
	{
		context->getRenderbufferParameteriv(target, pname, params);
	}
}

void glGetFramebufferAttachmentParameteriv(GLenum target, GLenum attachment,
	GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context != 0 && params != 0)
	{
		context->getFramebufferAttachmentParameteriv(target, attachment, pname, params);
	}
}

void glCreateFramebuffers(GLsizei n, GLuint *framebuffers)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->genFramebuffers(n, framebuffers);
	}
}

void glInvalidateFramebuffer(GLenum target, GLsizei numAttachments, const GLenum *attachments)
{
	SGXL_UNUSED(target);
	SGXL_UNUSED(numAttachments);
	SGXL_UNUSED(attachments);
	// Safe no-op: the tile-based renderer flushes full surfaces; nothing to invalidate.
}

void glDiscardFramebufferEXT(GLenum target, GLsizei numAttachments, const GLenum *attachments)
{
	glInvalidateFramebuffer(target, numAttachments, attachments);
}
void * glMapBufferRange(GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield access)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return 0;
	}
	// GLsizeiptr is an unsigned 32-bit type in the public header, so a
	// caller passing a negative length arrives as a large unsigned value: narrow to int32 so
	// the range validation reports GL_INVALID_VALUE like a signed GLsizeiptr would.
	return context->mapBufferRange(target, (int32_t)offset, (int32_t)length, access);
}
void glFlushMappedBufferRange(GLenum target, GLintptr offset, GLsizeiptr length)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->flushMappedBufferRange(target, (int32_t)offset, (int32_t)length);
	}
}
void glBindBufferBase(GLenum target, GLuint index, GLuint buffer)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->bindBufferBase(target, index, buffer);
	}
}
void glBindBufferRange(GLenum target, GLuint index, GLuint buffer, GLintptr offset, GLsizeiptr size)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->bindBufferRange(target, index, buffer, (intptr_t)offset, (intptr_t)size);
	}
}

void glUniform2i(GLint location, GLint v0, GLint v1)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		const GLint values[2] = { v0, v1 };
		context->setUniformInt(location, GL_INT_VEC2, 2, 1, values);
	}
}

void glUniform3i(GLint location, GLint v0, GLint v1, GLint v2)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		const GLint values[3] = { v0, v1, v2 };
		context->setUniformInt(location, GL_INT_VEC3, 3, 1, values);
	}
}

void glUniform4i(GLint location, GLint v0, GLint v1, GLint v2, GLint v3)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		const GLint values[4] = { v0, v1, v2, v3 };
		context->setUniformInt(location, GL_INT_VEC4, 4, 1, values);
	}
}

void glUniform2iv(GLint location, GLsizei count, const GLint *value)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setUniformInt(location, GL_INT_VEC2, 2, (uint32_t)count, value);
	}
}

void glUniform3iv(GLint location, GLsizei count, const GLint *value)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setUniformInt(location, GL_INT_VEC3, 3, (uint32_t)count, value);
	}
}

void glUniform4iv(GLint location, GLsizei count, const GLint *value)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setUniformInt(location, GL_INT_VEC4, 4, (uint32_t)count, value);
	}
}

void glVertexAttrib1f(GLuint index, GLfloat v0)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		const GLfloat values[1] = { v0 };
		context->setConstantAttribute(index, 1, values);
	}
}

void glVertexAttrib2f(GLuint index, GLfloat v0, GLfloat v1)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		const GLfloat values[2] = { v0, v1 };
		context->setConstantAttribute(index, 2, values);
	}
}

void glVertexAttrib3f(GLuint index, GLfloat v0, GLfloat v1, GLfloat v2)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		const GLfloat values[3] = { v0, v1, v2 };
		context->setConstantAttribute(index, 3, values);
	}
}

void glVertexAttrib1fv(GLuint index, const GLfloat *v)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setConstantAttribute(index, 1, v);
	}
}

void glVertexAttrib2fv(GLuint index, const GLfloat *v)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setConstantAttribute(index, 2, v);
	}
}

void glVertexAttrib3fv(GLuint index, const GLfloat *v)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setConstantAttribute(index, 3, v);
	}
}

void glVertexAttrib4fv(GLuint index, const GLfloat *v)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setConstantAttribute(index, 4, v);
	}
}

void glGetVertexAttribfv(GLuint index, GLenum pname, GLfloat *params)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	int32_t integerValues[4] = { 0, 0, 0, 0 };
	GLfloat floatValues[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	if (context->queryVertexAttributeState(index, pname, integerValues, floatValues, 0))
	{
		if (pname == GL_CURRENT_VERTEX_ATTRIB)
		{
			for (uint32_t i = 0; i < 4; i++)
			{
				params[i] = floatValues[i];
			}
		}
		else
		{
			params[0] = (GLfloat)integerValues[0];
		}
	}
}

void glGetVertexAttribiv(GLuint index, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	int32_t integerValues[4] = { 0, 0, 0, 0 };
	GLfloat floatValues[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	if (context->queryVertexAttributeState(index, pname, integerValues, floatValues, 0))
	{
		if (pname == GL_CURRENT_VERTEX_ATTRIB)
		{
			for (uint32_t i = 0; i < 4; i++)
			{
				params[i] = (GLint)floatValues[i];
			}
		}
		else
		{
			params[0] = (GLint)integerValues[0];
		}
	}
}

void glGetVertexAttribPointerv(GLuint index, GLenum pname, void **pointer)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || pointer == 0)
	{
		return;
	}
	const void *value = 0;
	if (context->queryVertexAttributeState(index, pname, 0, 0, &value))
	{
		*pointer = (void *)value;
	}
}

void glGetActiveAttrib(GLuint program, GLuint index, GLsizei bufSize, GLsizei *length,
	GLint *size, GLenum *type, GLchar *name)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	int32_t writtenLength = 0;
	int32_t attributeSize = 0;
	uint32_t attributeType = 0;
	context->getActiveAttrib(program, index, bufSize, &writtenLength, &attributeSize,
		&attributeType, name);
	if (length != 0)
	{
		*length = (GLsizei)writtenLength;
	}
	if (size != 0)
	{
		*size = (GLint)attributeSize;
	}
	if (type != 0)
	{
		*type = (GLenum)attributeType;
	}
}

void glGetActiveUniform(GLuint program, GLuint index, GLsizei bufSize, GLsizei *length,
	GLint *size, GLenum *type, GLchar *name)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	int32_t writtenLength = 0;
	int32_t uniformSize = 0;
	uint32_t uniformType = 0;
	context->getActiveUniform(program, index, bufSize, &writtenLength, &uniformSize,
		&uniformType, name);
	if (length != 0)
	{
		*length = (GLsizei)writtenLength;
	}
	if (size != 0)
	{
		*size = (GLint)uniformSize;
	}
	if (type != 0)
	{
		*type = (GLenum)uniformType;
	}
}

void glTexEnvi(GLenum target, GLenum pname, GLint param)
{
	{
		sgxl::Context *sgxlListContext = currentContext();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)target, (uint32_t)pname, (uint32_t)param };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpTexEnvi, sgxlListArgs, 3u)) { return; }
		}
	}

	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setTexEnvInteger(target, pname, param);
	}
}

void glTexEnvf(GLenum target, GLenum pname, GLfloat param)
{
	{
		sgxl::Context *sgxlListContext = currentContext();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)target, (uint32_t)pname, sgxl::displayListFloatBits(param) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpTexEnvf, sgxlListArgs, 3u)) { return; }
		}
	}

	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setTexEnvInteger(target, pname, (GLint)param);
	}
}

void glTexEnvfv(GLenum target, GLenum pname, GLfloat *param)
{
	if (param == 0)
	{
		return;
	}
	{
		sgxl::Context *sgxlListContext = currentContext();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)target, (uint32_t)pname,
				sgxl::displayListFloatBits(param[0]), sgxl::displayListFloatBits(param[1]),
				sgxl::displayListFloatBits(param[2]), sgxl::displayListFloatBits(param[3]) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpTexEnvfv,
				sgxlListArgs, 6u)) { return; }
		}
	}
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setTexEnvFloat(target, pname, param, 4);
	}
}

void glTexEnvx(GLenum target, GLenum pname, GLfixed param)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setTexEnvInteger(target, pname, (GLint)(param / 65536));
	}
}

void glTexEnvxv(GLenum target, GLenum pname, GLfixed *param)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || param == 0)
	{
		return;
	}
	float color[4];
	for (uint32_t i = 0; i < 4; i++)
	{
		color[i] = (float)param[i] * (1.0f / 65536.0f);
	}
	{
		uint32_t listArgs[6] = { (uint32_t)target, (uint32_t)pname,
			sgxl::displayListFloatBits(color[0]), sgxl::displayListFloatBits(color[1]),
			sgxl::displayListFloatBits(color[2]), sgxl::displayListFloatBits(color[3]) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpTexEnvxv,
			listArgs, 6u)) { return; }
	}
	context->setTexEnvFloat(target, pname, color, 4);
}

void glGetTexEnviv(GLenum target, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || params == 0)
	{
		return;
	}
	int32_t value = 0;
	context->getTexEnvInteger(target, pname, &value);
	params[0] = (GLint)value;
}

void glGetTexParameteriv(GLenum target, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || params == 0)
	{
		return;
	}
	int32_t value = 0;
	if (context->getTextureParameter(target, pname, &value))
	{
		params[0] = (GLint)value;
	}
}

void glGetTexParameterfv(GLenum target, GLenum pname, GLfloat *params)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || params == 0)
	{
		return;
	}
	int32_t value = 0;
	if (context->getTextureParameter(target, pname, &value))
	{
		params[0] = (GLfloat)value;
	}
}

// ---------------------------------------------------------------------------
// ProgramUniform (DSA) variants: temporarily bind the named program, reuse the
// standard glUniform* path, then restore the previous binding.
// ---------------------------------------------------------------------------
namespace {

struct ScopedProgram
{
	explicit ScopedProgram(GLuint program)
	{
		sgxl::Context *context = currentContext();
		m_context = context;
		m_previous = context != 0 ? context->getCurrentProgram() : 0u;
		if (program != m_previous)
		{
			glUseProgram(program);
		}
	}
	~ScopedProgram()
	{
		sgxl::Context *context = currentContext();
		if (context != 0 && context->getCurrentProgram() != m_previous)
		{
			glUseProgram(m_previous);
		}
	}
	sgxl::Context *m_context;
	uint32_t m_previous;
};

} // namespace

void glProgramUniform1f(GLuint program, GLint location, GLfloat v0)
{
	ScopedProgram scope(program);
	glUniform1f(location, v0);
}

void glProgramUniform1i(GLuint program, GLint location, GLint v0)
{
	ScopedProgram scope(program);
	glUniform1i(location, v0);
}

void glProgramUniform2f(GLuint program, GLint location, GLfloat v0, GLfloat v1)
{
	ScopedProgram scope(program);
	glUniform2f(location, v0, v1);
}

void glProgramUniform2i(GLuint program, GLint location, GLint v0, GLint v1)
{
	ScopedProgram scope(program);
	glUniform2i(location, v0, v1);
}

void glProgramUniform3f(GLuint program, GLint location, GLfloat v0, GLfloat v1, GLfloat v2)
{
	ScopedProgram scope(program);
	glUniform3f(location, v0, v1, v2);
}

void glProgramUniform3i(GLuint program, GLint location, GLint v0, GLint v1, GLint v2)
{
	ScopedProgram scope(program);
	glUniform3i(location, v0, v1, v2);
}

void glProgramUniform4f(GLuint program, GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3)
{
	ScopedProgram scope(program);
	glUniform4f(location, v0, v1, v2, v3);
}

void glProgramUniform4i(GLuint program, GLint location, GLint v0, GLint v1, GLint v2, GLint v3)
{
	ScopedProgram scope(program);
	glUniform4i(location, v0, v1, v2, v3);
}

void glProgramUniform1fv(GLuint program, GLint location, GLsizei count, const GLfloat *value)
{
	ScopedProgram scope(program);
	glUniform1fv(location, count, value);
}

void glProgramUniform1iv(GLuint program, GLint location, GLsizei count, const GLint *value)
{
	ScopedProgram scope(program);
	glUniform1iv(location, count, value);
}

void glProgramUniform2fv(GLuint program, GLint location, GLsizei count, const GLfloat *value)
{
	ScopedProgram scope(program);
	glUniform2fv(location, count, value);
}

void glProgramUniform2iv(GLuint program, GLint location, GLsizei count, const GLint *value)
{
	ScopedProgram scope(program);
	glUniform2iv(location, count, value);
}

void glProgramUniform3fv(GLuint program, GLint location, GLsizei count, const GLfloat *value)
{
	ScopedProgram scope(program);
	glUniform3fv(location, count, value);
}

void glProgramUniform3iv(GLuint program, GLint location, GLsizei count, const GLint *value)
{
	ScopedProgram scope(program);
	glUniform3iv(location, count, value);
}

void glProgramUniform4fv(GLuint program, GLint location, GLsizei count, const GLfloat *value)
{
	ScopedProgram scope(program);
	glUniform4fv(location, count, value);
}

void glProgramUniform4iv(GLuint program, GLint location, GLsizei count, const GLint *value)
{
	ScopedProgram scope(program);
	glUniform4iv(location, count, value);
}

void glProgramUniformMatrix2fv(GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
	ScopedProgram scope(program);
	glUniformMatrix2fv(location, count, transpose, value);
}

void glProgramUniformMatrix3fv(GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
	ScopedProgram scope(program);
	glUniformMatrix3fv(location, count, transpose, value);
}

void glProgramUniformMatrix4fv(GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
	ScopedProgram scope(program);
	glUniformMatrix4fv(location, count, transpose, value);
}

// Named (DSA) buffer variants.
void glNamedBufferData(GLuint buffer, GLsizei size, const void *data, GLenum usage)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->namedBufferData(buffer, (uint32_t)size, data, usage);
	}
}

void glNamedBufferSubData(GLuint buffer, GLintptr offset, GLsizeiptr size, const void *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->namedBufferSubData(buffer, (uint32_t)offset, (uint32_t)size, data);
	}
}

void glGetNamedBufferSubData(GLuint buffer, GLintptr offset, GLsizeiptr size, void *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->getNamedBufferSubData(buffer, (uint32_t)offset, (uint32_t)size, data);
	}
}

// Copy-from-framebuffer texture uploads (GL2). GL copies from the current READ framebuffer
// (which may differ from the DRAW framebuffer); readDrawPixels reads the backend-bound draw
// target, so when READ != DRAW the code temporarily binds READ as the draw framebuffer, reads it
// (flushing + waiting), then restore the original draw binding. Rows are GL bottom-up, and the
// pixels are uploaded through glTexImage2D/glTexSubImage2D.
static bool copyFramebufferToRgba(GLint x, GLint y, GLsizei width, GLsizei height,
	uint32_t **outPixels)
{
	*outPixels = 0;
	if (width <= 0 || height <= 0)
	{
		return false;
	}
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return false;
	}
	const size_t bytes = (size_t)width * (size_t)height * 4u;
	if (bytes > 0xFFFFFFFFu)
	{
		return false;
	}
	uint32_t *pixels = (uint32_t *)sgxl::mem::allocate((uint32_t)bytes, 16);
	if (pixels == 0)
	{
		return false;
	}
	const uint32_t readFramebuffer = context->getCurrentReadFramebuffer();
	const uint32_t drawFramebuffer = context->getCurrentFramebuffer();
	const bool swapDrawFramebuffer = readFramebuffer != drawFramebuffer;
	if (swapDrawFramebuffer)
	{
		context->bindFramebuffer(GL_DRAW_FRAMEBUFFER, readFramebuffer);
	}
	const bool readOk = context->readDrawPixels(x, y, width, height, pixels);
	if (swapDrawFramebuffer)
	{
		context->bindFramebuffer(GL_DRAW_FRAMEBUFFER, drawFramebuffer);
	}
	if (!readOk)
	{
		sgxl::mem::deallocate(pixels);
		return false;
	}
	*outPixels = pixels;
	return true;
}

void glCopyTexImage2D(GLenum target, GLint level, GLenum internalformat, GLint x, GLint y,
	GLsizei width, GLsizei height, GLint border)
{
	if (border != 0)
	{
		return;
	}
	uint32_t *pixels = 0;
	if (!copyFramebufferToRgba(x, y, width, height, &pixels))
	{
		return;
	}
	glTexImage2D(target, level, internalformat, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE,
		pixels);
	sgxl::mem::deallocate(pixels);
}

void glCopyTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint x,
	GLint y, GLsizei width, GLsizei height)
{
	uint32_t *pixels = 0;
	if (!copyFramebufferToRgba(x, y, width, height, &pixels))
	{
		return;
	}
	glTexSubImage2D(target, level, xoffset, yoffset, width, height, GL_RGBA, GL_UNSIGNED_BYTE,
		pixels);
	sgxl::mem::deallocate(pixels);
}

// Named (DSA) copy-from-framebuffer variants: temporarily bind the named texture, reuse the
// classic glCopyTex*Image2D path, then restore the previous 2D binding.
void glCopyTextureImage2D(GLuint texture, GLint level, GLenum internalformat, GLint x,
	GLint y, GLsizei width, GLsizei height, GLint border)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	const uint32_t previous = context->getCurrentTexture2D();
	context->bindTexture(GL_TEXTURE_2D, texture);
	glCopyTexImage2D(GL_TEXTURE_2D, level, internalformat, x, y, width, height, border);
	if (context->getCurrentTexture2D() != previous)
	{
		context->bindTexture(GL_TEXTURE_2D, previous);
	}
}

void glCopyTextureSubImage2D(GLuint texture, GLint level, GLint xoffset, GLint yoffset,
	GLint x, GLint y, GLsizei width, GLsizei height)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	const uint32_t previous = context->getCurrentTexture2D();
	context->bindTexture(GL_TEXTURE_2D, texture);
	glCopyTexSubImage2D(GL_TEXTURE_2D, level, xoffset, yoffset, x, y, width, height);
	if (context->getCurrentTexture2D() != previous)
	{
		context->bindTexture(GL_TEXTURE_2D, previous);
	}
}

// ---------------------------------------------------------------------------
// Direct-state-access (DSA) texture/buffer creation, parameter and image entry
// points. All are temporary-bind aliases over the standard classic paths.
// ---------------------------------------------------------------------------
static bool beginTextureDsa(GLuint texture, uint32_t *outPrevious)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return false;
	}
	*outPrevious = context->getCurrentTexture2D();
	context->bindTexture(GL_TEXTURE_2D, texture);
	return true;
}

static void endTextureDsa(uint32_t previous)
{
	sgxl::Context *context = currentContext();
	if (context != 0 && context->getCurrentTexture2D() != previous)
	{
		context->bindTexture(GL_TEXTURE_2D, previous);
	}
}

void glCreateBuffers(GLsizei n, GLuint *buffers)
{
	glGenBuffers(n, buffers);
}

void glCreateTextures(GLenum target, GLsizei n, GLuint *textures)
{
	(void)target;
	glGenTextures(n, textures);
}

void glGenerateTextureMipmap(GLuint texture)
{
	uint32_t previous = 0;
	if (!beginTextureDsa(texture, &previous))
	{
		return;
	}
	glGenerateMipmap(GL_TEXTURE_2D);
	endTextureDsa(previous);
}

void glTextureParameterf(GLuint texture, GLenum pname, GLfloat param)
{
	uint32_t previous = 0;
	if (!beginTextureDsa(texture, &previous))
	{
		return;
	}
	glTexParameterf(GL_TEXTURE_2D, pname, param);
	endTextureDsa(previous);
}

void glTextureParameteri(GLuint texture, GLenum pname, GLint param)
{
	uint32_t previous = 0;
	if (!beginTextureDsa(texture, &previous))
	{
		return;
	}
	glTexParameteri(GL_TEXTURE_2D, pname, param);
	endTextureDsa(previous);
}

void glTextureParameteriv(GLuint texture, GLenum pname, GLint *param)
{
	uint32_t previous = 0;
	if (!beginTextureDsa(texture, &previous))
	{
		return;
	}
	glTexParameteriv(GL_TEXTURE_2D, pname, param);
	endTextureDsa(previous);
}

void glTextureParameterx(GLuint texture, GLenum pname, GLfixed param)
{
	uint32_t previous = 0;
	if (!beginTextureDsa(texture, &previous))
	{
		return;
	}
	glTexParameterx(GL_TEXTURE_2D, pname, param);
	endTextureDsa(previous);
}

void glTextureImage2D(GLuint texture, GLint level, GLint internalformat, GLsizei width,
	GLsizei height, GLint border, GLenum format, GLenum type, const void *pixels)
{
	uint32_t previous = 0;
	if (!beginTextureDsa(texture, &previous))
	{
		return;
	}
	glTexImage2D(GL_TEXTURE_2D, level, internalformat, width, height, border, format, type,
		pixels);
	endTextureDsa(previous);
}

void glTextureSubImage2D(GLuint texture, GLint level, GLint xoffset, GLint yoffset,
	GLsizei width, GLsizei height, GLenum format, GLenum type, const void *pixels)
{
	uint32_t previous = 0;
	if (!beginTextureDsa(texture, &previous))
	{
		return;
	}
	glTexSubImage2D(GL_TEXTURE_2D, level, xoffset, yoffset, width, height, format, type,
		pixels);
	endTextureDsa(previous);
}

void glGetNamedBufferParameteriv(GLuint buffer, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || params == 0)
	{
		return;
	}
	const uint32_t previous = context->getCurrentArrayBuffer();
	context->bindBuffer(GL_ARRAY_BUFFER, buffer);
	glGetBufferParameteriv(GL_ARRAY_BUFFER, pname, params);
	if (context->getCurrentArrayBuffer() != previous)
	{
		context->bindBuffer(GL_ARRAY_BUFFER, previous);
	}
}

// Named (DSA) buffer mapping + GL2 extension-index query. Mapping is temporary-bind aliases over
// the standard glMapBuffer/glMapBufferRange/glUnmapBuffer paths; the mapping itself belongs to
// the buffer object, so the restored binding does not affect it.
void *glMapNamedBuffer(GLuint buffer, GLenum access)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return 0;
	}
	if (!context->isBuffer(buffer))
	{
		context->setError(GL_INVALID_OPERATION);
		return 0;
	}
	const uint32_t previous = context->getCurrentArrayBuffer();
	context->bindBuffer(GL_ARRAY_BUFFER, buffer);
	void *mapped = glMapBuffer(GL_ARRAY_BUFFER, access);
	if (context->getCurrentArrayBuffer() != previous)
	{
		context->bindBuffer(GL_ARRAY_BUFFER, previous);
	}
	return mapped;
}

void *glMapNamedBufferRange(GLuint buffer, GLintptr offset, GLsizeiptr length, GLbitfield access)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return 0;
	}
	if (!context->isBuffer(buffer))
	{
		context->setError(GL_INVALID_OPERATION);
		return 0;
	}
	const uint32_t previous = context->getCurrentArrayBuffer();
	context->bindBuffer(GL_ARRAY_BUFFER, buffer);
	void *mapped = glMapBufferRange(GL_ARRAY_BUFFER, offset, length, access);
	if (context->getCurrentArrayBuffer() != previous)
	{
		context->bindBuffer(GL_ARRAY_BUFFER, previous);
	}
	return mapped;
}

GLboolean glUnmapNamedBuffer(GLuint buffer)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return GL_FALSE;
	}
	if (!context->isBuffer(buffer))
	{
		context->setError(GL_INVALID_OPERATION);
		return GL_FALSE;
	}
	const uint32_t previous = context->getCurrentArrayBuffer();
	context->bindBuffer(GL_ARRAY_BUFFER, buffer);
	const GLboolean ok = glUnmapBuffer(GL_ARRAY_BUFFER);
	if (context->getCurrentArrayBuffer() != previous)
	{
		context->bindBuffer(GL_ARRAY_BUFFER, previous);
	}
	return ok;
}

const GLubyte *glGetStringi(GLenum name, GLuint index)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return 0;
	}
	if (name != GL_EXTENSIONS)
	{
		context->setError(GL_INVALID_ENUM);
		return 0;
	}
	if (index >= kSgxlExtensionCount)
	{
		context->setError(GL_INVALID_VALUE);
		return 0;
	}
	return (const GLubyte *)kSgxlExtensions[index];
}

// Query objects: client-side lifecycle with no GPU sample counters yet; results report the query
// as passed (1) and always available. Documented limitation, better than an error for apps that
// merely gate rendering on queries.
void glGenQueries(GLsizei n, GLuint *ids)
{
	sgxl::Context *context = currentContext();
	if (context != 0) { context->genQueries(n, ids); }
}

void glDeleteQueries(GLsizei n, const GLuint *ids)
{
	sgxl::Context *context = currentContext();
	if (context != 0) { context->deleteQueries(n, ids); }
}

void glBeginQuery(GLenum target, GLuint id)
{
	sgxl::Context *context = currentContext();
	if (context != 0) { context->beginQuery(target, id); }
}

void glEndQuery(GLenum target)
{
	sgxl::Context *context = currentContext();
	if (context != 0) { context->endQuery(target); }
}

void glGetQueryiv(GLenum target, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context != 0) { context->getQueryiv(target, pname, params); }
}

void glGetQueryObjectiv(GLuint id, GLenum pname, GLint *params)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || params == 0) { return; }
	if (pname == GL_QUERY_RESULT_NO_WAIT) // leave *params untouched when unavailable
	{
		context->getQueryObjectuiv(id, pname, reinterpret_cast<GLuint *>(params));
		return;
	}
	uint32_t value = 0;
	context->getQueryObjectuiv(id, pname, &value);
	*params = (GLint)value;
}

void glGetQueryObjectuiv(GLuint id, GLenum pname, GLuint *params)
{
	sgxl::Context *context = currentContext();
	if (context != 0) { context->getQueryObjectuiv(id, pname, params); }
}

GLboolean glIsQuery(GLuint id)
{
	sgxl::Context *context = currentContext();
	return (context != 0 && context->isQuery(id)) ? GL_TRUE : GL_FALSE;
}

void glSamplerParameterf(GLuint sampler, GLenum pname, GLfloat param)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->samplerParameterf(sampler, pname, param);
	}
}

// Debug group markers: no debug layer is installed, so they are accepted and ignored.
void glPushGroupMarker(GLsizei length, const GLchar *marker)
{
	(void)length;
	(void)marker;
}

void glPopGroupMarker(void)
{
}

// GLU mipmap helper: upload level 0 and let the backend generate the chain.
void gluBuild2DMipmaps(GLenum target, GLint internalFormat, GLsizei width, GLsizei height,
	GLenum format, GLenum type, const void *data)
{
	glTexImage2D(target, 0, internalFormat, width, height, 0, format, type, data);
	glGenerateMipmap(target);
}

// GL1 client-array helpers.
void glInterleavedArrays(GLenum format, GLsizei stride, const void *pointer)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (stride < 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->getClientArrays().setInterleavedArrays(format, stride, pointer);
}

void glGetPointerv(GLenum pname, void **params)
{
	sgxl::Context *context = currentContext();
	if (context == 0 || params == 0)
	{
		return;
	}
	const sgxl::ClientArrayState &arrays = context->getClientArrays();
	switch (pname)
	{
	case GL_VERTEX_ARRAY_POINTER:
		*params = const_cast<void *>(arrays.getVertexArray().m_pointer);
		break;
	case GL_COLOR_ARRAY_POINTER:
		*params = const_cast<void *>(arrays.getColorArray().m_pointer);
		break;
	case GL_NORMAL_ARRAY_POINTER:
		*params = const_cast<void *>(arrays.getNormalArray().m_pointer);
		break;
	case GL_TEXTURE_COORD_ARRAY_POINTER:
		*params = const_cast<void *>(arrays.getTexCoordArray(
			arrays.getClientActiveTextureUnit()).m_pointer);
		break;
	default:
		context->setError(GL_INVALID_ENUM);
		break;
	}
}

// Base-vertex draw (GL3.2 / VitaGL extension): rebase the index values on the CPU and reuse
// the standard glDrawElements path.
void glDrawRangeElementsBaseVertex(GLenum mode, GLuint start, GLuint end, GLsizei count,
	GLenum type, void *indices, GLint basevertex)
{
	(void)start;
	(void)end;
	if (count < 0 || indices == 0)
	{
		return;
	}
	uint32_t elementSize = 0;
	switch (type)
	{
	case GL_UNSIGNED_BYTE: elementSize = 1; break;
	case GL_UNSIGNED_SHORT: elementSize = 2; break;
	case GL_UNSIGNED_INT: elementSize = 4; break;
	default:
		return;
	}
	const size_t bytes = (size_t)count * elementSize;
	if (bytes > 0xFFFFFFFFu)
	{
		return;
	}
	void *rebase = sgxl::mem::allocate((uint32_t)bytes, 8);
	if (rebase == 0)
	{
		return;
	}
	for (GLsizei i = 0; i < count; i++)
	{
		if (elementSize == 1)
		{
			((uint8_t *)rebase)[i] = (uint8_t)((uint32_t)((const uint8_t *)indices)[i]
				+ (uint32_t)basevertex);
		}
		else if (elementSize == 2)
		{
			((uint16_t *)rebase)[i] = (uint16_t)((uint32_t)((const uint16_t *)indices)[i]
				+ (uint32_t)basevertex);
		}
		else
		{
			((uint32_t *)rebase)[i] = ((const uint32_t *)indices)[i] + (uint32_t)basevertex;
		}
	}
	glDrawElements(mode, count, type, rebase);
	sgxl::mem::deallocate(rebase);
}

// Program binaries and uniform blocks are not supported by the current on-device shader
// pipeline: report the GL-required errors instead of GL_INVALID_OPERATION stubs.
// sgxl program binary: a portable "recompile" cache. The payload stores the original GLSL
// sources so the program can be regenerated anywhere (sgxl keeps the source-based contract,
// which is functionally equivalent for apps that only persist and reload the binary).
namespace {

const uint32_t kProgramBinaryMagic = 0x4C584753u; // "SGXL"
const uint32_t kProgramBinaryVersion = 1u;
const uint32_t kProgramBinaryFormat = 0x53584C31u;

uint32_t readU32LE(const uint8_t *bytes)
{
	return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8u) | ((uint32_t)bytes[2] << 16u) |
		((uint32_t)bytes[3] << 24u);
}

void writeU32LE(uint8_t *bytes, uint32_t value)
{
	bytes[0] = (uint8_t)value;
	bytes[1] = (uint8_t)(value >> 8u);
	bytes[2] = (uint8_t)(value >> 16u);
	bytes[3] = (uint8_t)(value >> 24u);
}

} // namespace

void glGetProgramBinary(GLuint program, GLsizei bufSize, GLsizei *length, GLenum *binaryFormat,
	void *binary)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (length != 0)
	{
		*length = 0;
	}
	bool linked = false;
	const char *vertexSourceText = 0;
	const char *fragmentSourceText = 0;
	if (!context->getProgramBinarySources(program, &linked, &vertexSourceText,
		&fragmentSourceText))
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	if (!linked || vertexSourceText == 0 || fragmentSourceText == 0)
	{
		context->setError(GL_INVALID_OPERATION);
		return;
	}
	const uint32_t vertexSize = (uint32_t)strlen(vertexSourceText) + 1u;
	const uint32_t fragmentSize = (uint32_t)strlen(fragmentSourceText) + 1u;
	const uint32_t totalSize = 16u + vertexSize + fragmentSize;
	if (length != 0)
	{
		*length = (GLsizei)totalSize;
	}
	if (binary == 0 || bufSize < (GLsizei)totalSize)
	{
		context->setError(GL_INVALID_OPERATION);
		return;
	}
	uint8_t *bytes = (uint8_t *)binary;
	writeU32LE(bytes + 0u, kProgramBinaryMagic);
	writeU32LE(bytes + 4u, kProgramBinaryVersion);
	writeU32LE(bytes + 8u, vertexSize);
	writeU32LE(bytes + 12u, fragmentSize);
	memcpy(bytes + 16u, vertexSourceText, vertexSize);
	memcpy(bytes + 16u + vertexSize, fragmentSourceText, fragmentSize);
	if (binaryFormat != 0)
	{
		*binaryFormat = kProgramBinaryFormat;
	}
}

void glProgramBinary(GLuint program, GLenum binaryFormat, const void *binary, GLsizei length)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (binaryFormat != kProgramBinaryFormat)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	if (binary == 0 || length < 16)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	const uint8_t *bytes = (const uint8_t *)binary;
	if (readU32LE(bytes + 0u) != kProgramBinaryMagic ||
		readU32LE(bytes + 4u) != kProgramBinaryVersion)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	const uint32_t vertexSize = readU32LE(bytes + 8u);
	const uint32_t fragmentSize = readU32LE(bytes + 12u);
	if (vertexSize == 0u || fragmentSize == 0u ||
		(uint64_t)16u + vertexSize + fragmentSize > (uint64_t)length ||
		bytes[16u + vertexSize - 1u] != 0u ||
		bytes[16u + vertexSize + fragmentSize - 1u] != 0u)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	const GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);
	const GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
	if (vertexShader == 0u || fragmentShader == 0u)
	{
		context->setError(GL_OUT_OF_MEMORY);
		return;
	}
	const char *vertexSource = (const char *)(bytes + 16u);
	const char *fragmentSource = (const char *)(bytes + 16u + vertexSize);
	const GLint vertexLength = (GLint)vertexSize - 1;
	const GLint fragmentLength = (GLint)fragmentSize - 1;
	glShaderSource(vertexShader, 1, &vertexSource, &vertexLength);
	glShaderSource(fragmentShader, 1, &fragmentSource, &fragmentLength);
	glCompileShader(vertexShader);
	glCompileShader(fragmentShader);
	glAttachShader(program, vertexShader);
	glAttachShader(program, fragmentShader);
	glLinkProgram(program);
	glDeleteShader(vertexShader);
	glDeleteShader(fragmentShader);
}

GLuint glGetUniformBlockIndex(GLuint program, const GLchar *uniformBlockName)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return GL_INVALID_INDEX;
	}
	return context->getUniformBlockIndex(program, uniformBlockName);
}

void glUniformBlockBinding(GLuint program, GLuint uniformBlockIndex, GLuint uniformBlockBinding)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->uniformBlockBinding(program, uniformBlockIndex, uniformBlockBinding);
	}
}

void glReleaseShaderCompiler(void)
{
	// The shader compiler is persistent on this platform; releasing it is a no-op.
}

void glShaderBinary(GLsizei count, const GLuint *handles, GLenum binaryFormat,
	const void *binary, GLsizei length)
{
	(void)count;
	(void)handles;
	(void)binaryFormat;
	(void)binary;
	(void)length;
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setError(GL_INVALID_OPERATION);
	}
}

// VitaGL-compatible client-array extension entry points. The "count" argument of the
// non-mapped variants is a draw-size hint in vitaGL; the pointer/stride state maps directly
// onto the engine's existing client-array state. The *Mapped variants take pointers into
// mapped GPU memory and therefore use the natural (packed) stride.

// GL attribute stack: the mask selects which attribute groups glPopAttrib restores (see
// AttribSnapshot in context.h). Unknown bits are ignored, as in GL.
void glPushAttrib(GLbitfield mask)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		uint32_t listArgs[1] = { (uint32_t)mask };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpPushAttrib, listArgs, 1u))
		{
			return;
		}
		context->pushAttribState((uint32_t)mask);
	}
}

void glPopAttrib(void)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpPopAttrib, 0, 0u))
		{
			return;
		}
		context->popAttribState();
	}
}

// GL_EXT_paletted_texture / GL_COLOR_TABLE: the engine keeps one global RGBA8 colour table
// used by GL_COLOR_INDEX8_EXT textures.
void glColorTable(GLenum target, GLenum internalformat, GLsizei width, GLenum format,
	GLenum type, const GLvoid *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setColorTable((uint32_t)target, (uint32_t)internalformat, (int32_t)width,
			(uint32_t)format, (uint32_t)type, data);
	}
}

// GLU image scaling: nearest-neighbour RGBA8 resampler (the common usage for mipmap
// generation). Returns 0 on success, 1 for unsupported formats/sizes.
GLint gluScaleImage(GLenum format, GLsizei wIn, GLsizei hIn, GLenum typeIn,
	const void *dataIn, GLsizei wOut, GLsizei hOut, GLenum typeOut, void *dataOut)
{
	if (format != GL_RGBA || typeIn != GL_UNSIGNED_BYTE || typeOut != GL_UNSIGNED_BYTE
		|| wIn <= 0 || hIn <= 0 || wOut <= 0 || hOut <= 0 || dataIn == 0 || dataOut == 0)
	{
		return 1;
	}
	const uint8_t *source = (const uint8_t *)dataIn;
	uint8_t *destination = (uint8_t *)dataOut;
	for (GLsizei y = 0; y < hOut; y++)
	{
		const GLsizei sourceY = (GLsizei)((int64_t)y * hIn / hOut);
		for (GLsizei x = 0; x < wOut; x++)
		{
			const GLsizei sourceX = (GLsizei)((int64_t)x * wIn / wOut);
			const size_t sourceOffset = ((size_t)sourceY * (size_t)wIn + (size_t)sourceX) * 4u;
			const size_t destinationOffset = ((size_t)y * (size_t)wOut + (size_t)x) * 4u;
			destination[destinationOffset + 0u] = source[sourceOffset + 0u];
			destination[destinationOffset + 1u] = source[sourceOffset + 1u];
			destination[destinationOffset + 2u] = source[sourceOffset + 2u];
			destination[destinationOffset + 3u] = source[sourceOffset + 3u];
		}
	}
	return 0;
}

void glCompressedTexImage2D(GLenum target, GLint level, GLenum internalformat,
	GLsizei width, GLsizei height, GLint border, GLsizei imageSize, const void *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->compressedTexImage2D((uint32_t)target, level, (uint32_t)internalformat,
			width, height, border, imageSize, data);
	}
}

void glCompressedTextureImage2D(GLuint texture, GLint level, GLenum internalFormat,
	GLsizei width, GLsizei height, GLint border, GLsizei imageSize, const void *data)
{
	// DSA-style helper: bind the texture temporarily so compressedTexImage2D can target it.
	if (texture == 0)
	{
		sgxl::Context *context = currentContext();
		if (context != 0)
		{
			context->setError(GL_INVALID_OPERATION);
		}
		return;
	}
	GLint previousTexture = 0;
	glGetIntegerv(GL_TEXTURE_BINDING_2D, &previousTexture);
	glBindTexture(GL_TEXTURE_2D, texture);
	glCompressedTexImage2D(GL_TEXTURE_2D, level, internalFormat, width, height, border,
		imageSize, data);
	glBindTexture(GL_TEXTURE_2D, (GLuint)previousTexture);
}

void glCopyTexImage1D(GLenum target, GLint level, GLenum internalformat, GLint x, GLint y,
	GLsizei width, GLint border)
{
	(void)target; (void)level; (void)internalformat; (void)x; (void)y; (void)width;
	(void)border;
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setError(GL_INVALID_ENUM); // 1D textures are not supported
	}
}

void glCopyTexSubImage1D(GLenum target, GLint level, GLint xoffset, GLint x, GLint y,
	GLsizei width)
{
	(void)target; (void)level; (void)xoffset; (void)x; (void)y; (void)width;
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setError(GL_INVALID_ENUM);
	}
}

void glCopyTextureImage1D(GLuint texture, GLint level, GLenum internalformat, GLint x,
	GLint y, GLsizei width, GLint border)
{
	(void)texture;
	glCopyTexImage1D(GL_TEXTURE_2D, level, internalformat, x, y, width, border);
}

void glCopyTextureSubImage1D(GLuint texture, GLint level, GLint xoffset, GLint x, GLint y,
	GLsizei width)
{
	(void)texture;
	glCopyTexSubImage1D(GL_TEXTURE_2D, level, xoffset, x, y, width);
}

void glNamedFramebufferTexture2D(GLuint framebuffer, GLenum attachment, GLenum textarget,
	GLuint texture, GLint level)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	const uint32_t previous = context->getCurrentFramebuffer();
	context->bindFramebuffer(GL_FRAMEBUFFER, framebuffer);
	context->framebufferTexture2D(GL_FRAMEBUFFER, attachment, textarget, texture, level);
	if (context->getCurrentFramebuffer() != previous)
	{
		context->bindFramebuffer(GL_FRAMEBUFFER, previous);
	}
}

// Named (DSA) flush: same temporary-bind alias as the other named buffer entry points. The
// flush/validation itself is owned by the buffer object, so restoring the binding afterwards
// does not affect the mapping.
void glFlushMappedNamedBufferRange(GLuint buffer, GLintptr offset, GLsizeiptr length)
{
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (!context->isBuffer(buffer))
	{
		context->setError(GL_INVALID_OPERATION);
		return;
	}
	const uint32_t previous = context->getCurrentArrayBuffer();
	context->bindBuffer(GL_ARRAY_BUFFER, buffer);
	context->flushMappedBufferRange(GL_ARRAY_BUFFER, (int32_t)offset, (int32_t)length);
	if (context->getCurrentArrayBuffer() != previous)
	{
		context->bindBuffer(GL_ARRAY_BUFFER, previous);
	}
}
