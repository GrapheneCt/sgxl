#include "sgxl/gl1.h"
#include "sgxl/gl2.h"

#include "core/context.h"
#include "core/library.h"
#include "core/matrices.h"
#include "sgxl/enums.h"
#include "utils/common_types.h"
#include "utils/dbg.h"

// GL1 fixed-function entry points (matrix stacks, immediate mode, client arrays).
// The deferred FFP draw descriptor is produced by sgxl::Context (context_draw.cpp);
// program selection/generation lives behind IBackend::drawFfp().

namespace sgxl {
namespace api {

Context *gl1Context()
{
	Library &library = Library::get();
	if (!library.isInitialized())
	{
		library.setLastError(SGXL_ERROR_NOT_INITIALIZED);
		return 0;
	}
	return &library.getContext();
}

// Runs an operation on a caller-specified matrix stack without perturbing the current
// GL matrix mode (these are the glMatrix* direct-state-access style entry points).
bool pushMode(Context *context, uint32_t mode, uint32_t *previousMode)
{
	*previousMode = context->getMatrices().getMode();
	return context->setMatrixMode(mode);
}

void popMode(Context *context, uint32_t previousMode)
{
	context->setMatrixMode(previousMode);
}

} // namespace api
} // namespace sgxl

using sgxl::api::gl1Context;

#define SGXL_GL1_CONTEXT() \
	sgxl::Context *context = gl1Context(); \
	if (context == 0) \
	{ \
		return; \
	}

// ---------------------------------------------------------------------------
// Matrix stack
// ---------------------------------------------------------------------------

void glMatrixMode(GLenum mode)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)mode };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpMatrixMode, sgxlListArgs, 1u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->setMatrixMode(mode);
}

void glLoadIdentity(void)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = {  };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpLoadIdentity, sgxlListArgs, 0u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->loadIdentity();
}

void glLoadMatrixf(const GLfloat *m)
{
	SGXL_GL1_CONTEXT()
	if (m == 0)
	{
		return;
	}
	uint32_t listArgs[16];
	for (uint32_t i = 0u; i < 16u; i++)
	{
		listArgs[i] = sgxl::displayListFloatBits(m[i]);
	}
	if (context->recordDisplayListCommand(sgxl::kDisplayListOpLoadMatrixf, listArgs, 16u))
	{
		return;
	}
	context->loadMatrixf(m);
}

void glLoadMatrixd(const GLdouble *m)
{
	SGXL_GL1_CONTEXT()
	if (m == 0)
	{
		return;
	}
	uint32_t listArgs[16];
	for (uint32_t i = 0u; i < 16u; i++)
	{
		listArgs[i] = sgxl::displayListFloatBits((GLfloat)m[i]);
	}
	if (context->recordDisplayListCommand(sgxl::kDisplayListOpLoadMatrixf, listArgs, 16u))
	{
		return;
	}
	context->loadMatrixd(m);
}

void glMultMatrixf(const GLfloat *m)
{
	SGXL_GL1_CONTEXT()
	if (m == 0)
	{
		return;
	}
	uint32_t listArgs[16];
	for (uint32_t i = 0u; i < 16u; i++)
	{
		listArgs[i] = sgxl::displayListFloatBits(m[i]);
	}
	if (context->recordDisplayListCommand(sgxl::kDisplayListOpMultMatrixf, listArgs, 16u))
	{
		return;
	}
	context->multMatrixf(m);
}

void glMultMatrixd(const GLdouble *m)
{
	SGXL_GL1_CONTEXT()
	if (m == 0)
	{
		return;
	}
	uint32_t listArgs[16];
	for (uint32_t i = 0u; i < 16u; i++)
	{
		listArgs[i] = sgxl::displayListFloatBits((GLfloat)m[i]);
	}
	if (context->recordDisplayListCommand(sgxl::kDisplayListOpMultMatrixf, listArgs, 16u))
	{
		return;
	}
	context->multMatrixd(m);
}

void glPushMatrix(void)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = {  };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpPushMatrix, sgxlListArgs, 0u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->pushMatrix();
}

void glPopMatrix(void)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = {  };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpPopMatrix, sgxlListArgs, 0u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->popMatrix();
}

void glTranslatef(GLfloat x, GLfloat y, GLfloat z)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(x), sgxl::displayListFloatBits(y), sgxl::displayListFloatBits(z) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpTranslatef, sgxlListArgs, 3u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->translatef(x, y, z);
}

void glRotatef(GLfloat angle, GLfloat x, GLfloat y, GLfloat z)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(angle), sgxl::displayListFloatBits(x), sgxl::displayListFloatBits(y), sgxl::displayListFloatBits(z) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpRotatef, sgxlListArgs, 4u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->rotatef(angle, x, y, z);
}

void glScalef(GLfloat x, GLfloat y, GLfloat z)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(x), sgxl::displayListFloatBits(y), sgxl::displayListFloatBits(z) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpScalef, sgxlListArgs, 3u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->scalef(x, y, z);
}

void glOrthof(GLfloat left, GLfloat right, GLfloat bottom, GLfloat top, GLfloat nearVal,
	GLfloat farVal)
{
	SGXL_GL1_CONTEXT()
	{
		uint32_t listArgs[6] = { sgxl::displayListFloatBits(left),
			sgxl::displayListFloatBits(right), sgxl::displayListFloatBits(bottom),
			sgxl::displayListFloatBits(top), sgxl::displayListFloatBits(nearVal),
			sgxl::displayListFloatBits(farVal) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpOrthof, listArgs, 6u))
		{
			return;
		}
	}
	context->orthof(left, right, bottom, top, nearVal, farVal);
}

void glFrustumf(GLfloat left, GLfloat right, GLfloat bottom, GLfloat top, GLfloat nearVal,
	GLfloat farVal)
{
	SGXL_GL1_CONTEXT()
	if (nearVal <= 0.0f || farVal <= nearVal)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	{
		uint32_t listArgs[6] = { sgxl::displayListFloatBits(left),
			sgxl::displayListFloatBits(right), sgxl::displayListFloatBits(bottom),
			sgxl::displayListFloatBits(top), sgxl::displayListFloatBits(nearVal),
			sgxl::displayListFloatBits(farVal) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpFrustumf, listArgs, 6u))
		{
			return;
		}
	}
	context->frustumf(left, right, bottom, top, nearVal, farVal);
}

void gluPerspective(GLdouble fovy, GLdouble aspect, GLdouble zNear, GLdouble zFar)
{
	SGXL_GL1_CONTEXT()
	if (aspect == 0.0 || zNear <= 0.0 || zFar <= zNear || fovy <= 0.0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->perspective(fovy, aspect, zNear, zFar);
}

void gluLookAt(GLdouble eyeX, GLdouble eyeY, GLdouble eyeZ, GLdouble centerX,
	GLdouble centerY, GLdouble centerZ, GLdouble upX, GLdouble upY, GLdouble upZ)
{
	SGXL_GL1_CONTEXT()
	context->lookAt(eyeX, eyeY, eyeZ, centerX, centerY, centerZ, upX, upY, upZ);
}

// glMatrix* direct-state-access variants.
void glMatrixLoadf(GLenum mode, const GLfloat *matrix)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->loadMatrixf(matrix);
	sgxl::api::popMode(context, previous);
}

void glMatrixLoadd(GLenum mode, const GLdouble *matrix)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->loadMatrixd(matrix);
	sgxl::api::popMode(context, previous);
}

void glMatrixMultf(GLenum mode, const GLfloat *matrix)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->multMatrixf(matrix);
	sgxl::api::popMode(context, previous);
}

void glMatrixMultd(GLenum mode, const GLdouble *matrix)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->multMatrixd(matrix);
	sgxl::api::popMode(context, previous);
}

void glMatrixLoadIdentity(GLenum mode)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->loadIdentity();
	sgxl::api::popMode(context, previous);
}

void glMatrixPush(GLenum mode)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->pushMatrix();
	sgxl::api::popMode(context, previous);
}

void glMatrixPop(GLenum mode)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->popMatrix();
	sgxl::api::popMode(context, previous);
}

void glMatrixTranslatef(GLenum mode, GLfloat x, GLfloat y, GLfloat z)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->translatef(x, y, z);
	sgxl::api::popMode(context, previous);
}

void glMatrixRotatef(GLenum mode, GLfloat angle, GLfloat x, GLfloat y, GLfloat z)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->rotatef(angle, x, y, z);
	sgxl::api::popMode(context, previous);
}

void glMatrixScalef(GLenum mode, GLfloat x, GLfloat y, GLfloat z)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->scalef(x, y, z);
	sgxl::api::popMode(context, previous);
}

void glMatrixTranslated(GLenum mode, GLdouble x, GLdouble y, GLdouble z)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->translated(x, y, z);
	sgxl::api::popMode(context, previous);
}

void glMatrixRotated(GLenum mode, GLdouble angle, GLdouble x, GLdouble y, GLdouble z)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->rotated(angle, x, y, z);
	sgxl::api::popMode(context, previous);
}

void glMatrixScaled(GLenum mode, GLdouble x, GLdouble y, GLdouble z)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, mode, &previous))
	{
		return;
	}
	context->scaled(x, y, z);
	sgxl::api::popMode(context, previous);
}

void glMatrixOrtho(GLenum matrixMode, GLdouble left, GLdouble right, GLdouble bottom,
	GLdouble top, GLdouble nearVal, GLdouble farVal)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, matrixMode, &previous))
	{
		return;
	}
	context->orthod(left, right, bottom, top, nearVal, farVal);
	sgxl::api::popMode(context, previous);
}

void glMatrixFrustum(GLenum matrixMode, GLdouble left, GLdouble right, GLdouble bottom,
	GLdouble top, GLdouble nearVal, GLdouble farVal)
{
	SGXL_GL1_CONTEXT()
	uint32_t previous = 0;
	if (!sgxl::api::pushMode(context, matrixMode, &previous))
	{
		return;
	}
	context->frustumd(left, right, bottom, top, nearVal, farVal);
	sgxl::api::popMode(context, previous);
}

void glShadeModel(GLenum mode)
{
	// GL_SMOOTH and GL_PHONG_WIN are supported;
	// GL_FLAT is not supported and falls back to GL_SMOOTH with a warning; the query
	// GL_SHADE_MODEL never returns GL_FLAT (SMOOTH or PHONG_WIN only). Record the effective
	// mode in display lists so replay does not turn GL_FLAT into the PHONG branch.
	GLenum effectiveMode = mode;
	if (mode == GL_FLAT)
	{
		SGXL_LOG_WARN("sgxl: glShadeModel: GL_FLAT is not supported; using GL_SMOOTH instead");
		effectiveMode = GL_SMOOTH;
	}
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)effectiveMode };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpShadeModel, sgxlListArgs, 1u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	if (mode != GL_SMOOTH && mode != GL_FLAT && mode != GL_PHONG_WIN)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	context->setShadingModel(effectiveMode);
}

void glPolygonMode(GLenum face, GLenum mode)
{
	SGXL_GL1_CONTEXT()
	if (mode != GL_POINT && mode != GL_LINE && mode != GL_FILL)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	SGXL_UNUSED(face);
	{
		uint32_t listArgs[1] = { (uint32_t)mode };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpPolygonMode, listArgs, 1u))
		{
			return;
		}
	}
	context->setPolygonMode(mode);
}

// ---------------------------------------------------------------------------
// Immediate mode
// ---------------------------------------------------------------------------

void glBegin(GLenum mode)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)mode };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpBegin, sgxlListArgs, 1u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->beginPrimitive(mode);
}

void glEnd(void)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = {  };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpEnd, sgxlListArgs, 0u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->endPrimitive();
}

void glVertex2f(GLfloat x, GLfloat y)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(x), sgxl::displayListFloatBits(y) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpVertex2f, sgxlListArgs, 2u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->immediateVertex2f(x, y);
}

void glVertex3f(GLfloat x, GLfloat y, GLfloat z)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(x), sgxl::displayListFloatBits(y), sgxl::displayListFloatBits(z) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpVertex3f, sgxlListArgs, 3u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->immediateVertex3f(x, y, z);
}

void glVertex2fv(const GLfloat *v)
{
	SGXL_GL1_CONTEXT()
	if (v == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->immediateVertex2f(v[0], v[1]);
}

void glVertex3fv(const GLfloat *v)
{
	SGXL_GL1_CONTEXT()
	if (v == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->immediateVertex3f(v[0], v[1], v[2]);
}

void glVertex2d(GLdouble x, GLdouble y)
{
	glVertex2f((GLfloat)x, (GLfloat)y);
}

void glVertex3d(GLdouble x, GLdouble y, GLdouble z)
{
	glVertex3f((GLfloat)x, (GLfloat)y, (GLfloat)z);
}

void glVertex2dv(const GLdouble *v)
{
	SGXL_GL1_CONTEXT()
	if (v == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	glVertex2f((GLfloat)v[0], (GLfloat)v[1]);
}

void glVertex3dv(const GLdouble *v)
{
	SGXL_GL1_CONTEXT()
	if (v == 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	glVertex3f((GLfloat)v[0], (GLfloat)v[1], (GLfloat)v[2]);
}

void glVertex2i(GLint x, GLint y)
{
	glVertex2f((GLfloat)x, (GLfloat)y);
}

void glVertex3i(GLint x, GLint y, GLint z)
{
	glVertex3f((GLfloat)x, (GLfloat)y, (GLfloat)z);
}

static void setImmediateColor(GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha)
{
	sgxl::Context *context = gl1Context();
	if (context != 0)
	{
		context->immediateColor4f(red, green, blue, alpha);
	}
}

static bool fogPNameValid(GLenum pname)
{
	switch (pname)
	{
	case GL_FOG_MODE: case GL_FOG_COLOR: case GL_FOG_START: case GL_FOG_END:
	case GL_FOG_DENSITY:
		return true;
	default:
		return false;
	}
}

static void applyFogFloat(GLenum pname, GLfloat param)
{
	sgxl::Context *context = gl1Context();
	if (context == 0) { return; }
	if (!fogPNameValid(pname))
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	switch (pname)
	{
	case GL_FOG_MODE:
	{
		uint32_t mode = 0u; // GL_LINEAR
		if (param == (GLfloat)GL_EXP) { mode = 1u; }
		else if (param == (GLfloat)GL_EXP2) { mode = 2u; }
		context->setFogMode(mode);
		break;
	}
	case GL_FOG_START: context->setFogStart(param); break;
	case GL_FOG_END: context->setFogEnd(param); break;
	case GL_FOG_DENSITY: context->setFogDensity(param); break;
	default: break;
	}
}

void glFogf(GLenum pname, GLfloat param)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t listArgs[2] = { (uint32_t)pname,
				sgxl::displayListFloatBits(param) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpFogf,
				listArgs, 2u))
			{
				return;
			}
		}
	}
	applyFogFloat(pname, param);
}

void glFogx(GLenum pname, GLfixed param)
{
	glFogf(pname, (GLfloat)((GLfloat)param / 65536.0f));
}

void glFogfv(GLenum pname, const GLfloat *params)
{
	if (params == 0) { return; }
	sgxl::Context *context = gl1Context();
	if (context == 0) { return; }
	{
		const uint32_t valueCount = pname == GL_FOG_COLOR ? 4u : 1u;
		float values[4] = { params[0], 0.0f, 0.0f, 0.0f };
		for (uint32_t i = 1u; i < valueCount; i++)
		{
			values[i] = params[i];
		}
		uint32_t listArgs[5] = { (uint32_t)pname,
			sgxl::displayListFloatBits(values[0]),
			sgxl::displayListFloatBits(values[1]),
			sgxl::displayListFloatBits(values[2]),
			sgxl::displayListFloatBits(values[3]) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpFogfv, listArgs, 5u))
		{
			return;
		}
	}
	if (pname == GL_FOG_COLOR)
	{
		context->setFogColor(params);
		return;
	}
	applyFogFloat(pname, params[0]);
}

void glFogxv(GLenum pname, const GLfixed *params)
{
	if (params == 0) { return; }
	float values[4] = { (GLfloat)((GLfloat)params[0] / 65536.0f), 0.0f, 0.0f, 0.0f };
	if (pname == GL_FOG_COLOR)
	{
		for (uint32_t i = 1u; i < 4u; i++)
		{
			values[i] = (GLfloat)((GLfloat)params[i] / 65536.0f);
		}
	}
	glFogfv(pname, values);
}

void glFogi(GLenum pname, GLint param)
{
	glFogf(pname, (GLfloat)param);
}

static void setAlphaTestFunc(GLenum func, GLfloat ref)
{
	switch (func)
	{
	case GL_NEVER: case GL_LESS: case GL_EQUAL: case GL_LEQUAL:
	case GL_GREATER: case GL_NOTEQUAL: case GL_GEQUAL: case GL_ALWAYS:
		break;
	default:
		if (gl1Context() != 0) { gl1Context()->setError(GL_INVALID_ENUM); }
		return;
	}
	sgxl::Context *context = gl1Context();
	if (context != 0)
	{
		context->setAlphaFunc(func);
		context->setAlphaRef(ref);
	}
}

void glAlphaFunc(GLenum func, GLfloat ref)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t listArgs[2] = { (uint32_t)func,
				sgxl::displayListFloatBits(ref) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpAlphaFunc,
				listArgs, 2u))
			{
				return;
			}
		}
	}
	setAlphaTestFunc(func, ref);
}

void glAlphaFuncx(GLenum func, GLfixed ref)
{
	// GL fixed point 16.16 -> [0,1]
	glAlphaFunc(func, (GLfloat)((GLfloat)ref / 65536.0f));
}

void glColor3f(GLfloat red, GLfloat green, GLfloat blue)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(red), sgxl::displayListFloatBits(green), sgxl::displayListFloatBits(blue) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpColor3f, sgxlListArgs, 3u)) { return; }
		}
	}

	setImmediateColor(red, green, blue, 1.0f);
}

void glColor4f(GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(red), sgxl::displayListFloatBits(green), sgxl::displayListFloatBits(blue), sgxl::displayListFloatBits(alpha) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpColor4f, sgxlListArgs, 4u)) { return; }
		}
	}

	setImmediateColor(red, green, blue, alpha);
}

void glColor3fv(const GLfloat *v)
{
	if (v != 0)
	{
		glColor3f(v[0], v[1], v[2]);
	}
}

void glColor4fv(const GLfloat *v)
{
	if (v != 0)
	{
		glColor4f(v[0], v[1], v[2], v[3]);
	}
}

void glColor3ub(GLubyte red, GLubyte green, GLubyte blue)
{
	glColor3f(red / 255.0f, green / 255.0f, blue / 255.0f);
}

void glColor4ub(GLubyte red, GLubyte green, GLubyte blue, GLubyte alpha)
{
	glColor4f(red / 255.0f, green / 255.0f, blue / 255.0f, alpha / 255.0f);
}

void glColor3ubv(const GLubyte *v)
{
	if (v != 0)
	{
		glColor3ub(v[0], v[1], v[2]);
	}
}

void glColor4ubv(const GLubyte *v)
{
	if (v != 0)
	{
		glColor4ub(v[0], v[1], v[2], v[3]);
	}
}

void glColor3us(GLushort red, GLushort green, GLushort blue)
{
	glColor3f(red / 65535.0f, green / 65535.0f, blue / 65535.0f);
}

void glColor4us(GLushort red, GLushort green, GLushort blue, GLushort alpha)
{
	glColor4f(red / 65535.0f, green / 65535.0f, blue / 65535.0f,
		alpha / 65535.0f);
}

void glColor3usv(const GLushort *v)
{
	if (v != 0)
	{
		glColor3us(v[0], v[1], v[2]);
	}
}

void glColor4usv(const GLushort *v)
{
	if (v != 0)
	{
		glColor4us(v[0], v[1], v[2], v[3]);
	}
}

void glColor4x(GLfixed red, GLfixed green, GLfixed blue, GLfixed alpha)
{
	glColor4f(sgxl::fixedToFloat(red), sgxl::fixedToFloat(green),
		sgxl::fixedToFloat(blue), sgxl::fixedToFloat(alpha));
}

void glNormal3f(GLfloat x, GLfloat y, GLfloat z)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(x), sgxl::displayListFloatBits(y), sgxl::displayListFloatBits(z) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpNormal3f, sgxlListArgs, 3u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->immediateNormal3f(x, y, z);
}

void glNormal3fv(const GLfloat *v)
{
	if (v != 0)
	{
		glNormal3f(v[0], v[1], v[2]);
	}
}

void glNormal3s(GLshort x, GLshort y, GLshort z)
{
	glNormal3f(x / 32767.0f, y / 32767.0f, z / 32767.0f);
}

void glNormal3x(GLfixed x, GLfixed y, GLfixed z)
{
	glNormal3f(sgxl::fixedToFloat(x), sgxl::fixedToFloat(y), sgxl::fixedToFloat(z));
}

void glTexCoord2f(GLfloat s, GLfloat t)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { sgxl::displayListFloatBits(s), sgxl::displayListFloatBits(t) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpTexCoord2f, sgxlListArgs, 2u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->immediateTexCoord2f(0, s, t);
}

void glTexCoord2fv(GLfloat *f)
{
	if (f != 0)
	{
		glTexCoord2f(f[0], f[1]);
	}
}

void glTexCoord2i(GLint s, GLint t)
{
	glTexCoord2f((GLfloat)s, (GLfloat)t);
}

void glTexCoord2iv(const GLint *v)
{
	if (v != 0)
	{
		glTexCoord2f((GLfloat)v[0], (GLfloat)v[1]);
	}
}

void glTexCoord2s(GLshort s, GLshort t)
{
	glTexCoord2f((GLfloat)s, (GLfloat)t);
}

void glMultiTexCoord2f(GLenum target, GLfloat s, GLfloat t)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)(target - GL_TEXTURE0), sgxl::displayListFloatBits(s), sgxl::displayListFloatBits(t) };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpMultiTexCoord2f, sgxlListArgs, 3u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	if (target < GL_TEXTURE0 || target >= GL_TEXTURE0 + sgxl::kMaxVertexTextureUnits)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	context->immediateTexCoord2f(target - GL_TEXTURE0, s, t);
}

void glMultiTexCoord2fv(GLenum target, GLfloat *f)
{
	if (f != 0)
	{
		glMultiTexCoord2f(target, f[0], f[1]);
	}
}

void glMultiTexCoord2i(GLenum target, GLint s, GLint t)
{
	glMultiTexCoord2f(target, (GLfloat)s, (GLfloat)t);
}

// ---------------------------------------------------------------------------
// Client arrays
// ---------------------------------------------------------------------------

void glEnableClientState(GLenum array)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)array, 1u };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpEnableClientState, sgxlListArgs, 2u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->enableClientState(array, true);
}

void glDisableClientState(GLenum array)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)array, 0u };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpEnableClientState, sgxlListArgs, 2u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->enableClientState(array, false);
}

void glVertexPointer(GLint size, GLenum type, GLsizei stride, const GLvoid *pointer)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)size, (uint32_t)type, (uint32_t)stride, (uint32_t)(uintptr_t)pointer };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpClientVertexPointer, sgxlListArgs, 4u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->clientVertexPointer(size, type, stride, pointer);
}

void glColorPointer(GLint size, GLenum type, GLsizei stride, const GLvoid *pointer)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)size, (uint32_t)type, (uint32_t)stride, (uint32_t)(uintptr_t)pointer };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpClientColorPointer, sgxlListArgs, 4u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->clientColorPointer(size, type, stride, pointer);
}

void glNormalPointer(GLenum type, GLsizei stride, const void *pointer)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)type, (uint32_t)stride, (uint32_t)(uintptr_t)pointer };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpClientNormalPointer, sgxlListArgs, 3u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->clientNormalPointer(type, stride, pointer);
}

void glTexCoordPointer(GLint size, GLenum type, GLsizei stride, const GLvoid *pointer)
{
	{
		sgxl::Context *sgxlListContext = gl1Context();
		if (sgxlListContext != 0)
		{
			uint32_t sgxlListArgs[6] = { (uint32_t)size, (uint32_t)type, (uint32_t)stride, (uint32_t)(uintptr_t)pointer };
			if (sgxlListContext->recordDisplayListCommand(sgxl::kDisplayListOpClientTexCoordPointer, sgxlListArgs, 4u)) { return; }
		}
	}

	SGXL_GL1_CONTEXT()
	context->clientTexCoordPointer(size, type, stride, pointer);
}

void glClientActiveTexture(GLenum texture)
{
	SGXL_GL1_CONTEXT()
	context->setClientActiveTexture(texture);
}

// ---------------------------------------------------------------------------
// GL1 compatibility basics: double/fixed-point matrix + immediate forwards,
// rect helpers, line/point/polygon-offset fixed-point variants.
// ---------------------------------------------------------------------------

namespace {

float fixedToFloat(GLfixed value)
{
	return (float)((float)value / 65536.0f);
}

void loadTransposedFloat(const float *source)
{
	float transposed[16];
	for (uint32_t row = 0; row < 4u; row++)
	{
		for (uint32_t column = 0; column < 4u; column++)
		{
			transposed[row * 4u + column] = source[column * 4u + row];
		}
	}
	SGXL_GL1_CONTEXT()
	context->loadMatrixf(transposed);
}

void multTransposedFloat(const float *source)
{
	float transposed[16];
	for (uint32_t row = 0; row < 4u; row++)
	{
		for (uint32_t column = 0; column < 4u; column++)
		{
			transposed[row * 4u + column] = source[column * 4u + row];
		}
	}
	SGXL_GL1_CONTEXT()
	context->multMatrixf(transposed);
}

} // namespace

void glRectf(GLfloat x1, GLfloat y1, GLfloat x2, GLfloat y2)
{
	glBegin(GL_QUADS);
	glVertex2f(x1, y1);
	glVertex2f(x2, y1);
	glVertex2f(x2, y2);
	glVertex2f(x1, y2);
	glEnd();
}

void glRecti(GLint x1, GLint y1, GLint x2, GLint y2)
{
	glRectf((GLfloat)x1, (GLfloat)y1, (GLfloat)x2, (GLfloat)y2);
}

void glTranslated(GLdouble x, GLdouble y, GLdouble z)
{
	SGXL_GL1_CONTEXT()
	context->translated(x, y, z);
}

void glRotated(GLdouble angle, GLdouble x, GLdouble y, GLdouble z)
{
	SGXL_GL1_CONTEXT()
	context->rotated(angle, x, y, z);
}

void glScaled(GLdouble x, GLdouble y, GLdouble z)
{
	SGXL_GL1_CONTEXT()
	context->scaled(x, y, z);
}

void glTranslatex(GLfixed x, GLfixed y, GLfixed z)
{
	glTranslatef(fixedToFloat(x), fixedToFloat(y), fixedToFloat(z));
}

void glRotatex(GLfixed angle, GLfixed x, GLfixed y, GLfixed z)
{
	glRotatef(fixedToFloat(angle), fixedToFloat(x), fixedToFloat(y), fixedToFloat(z));
}

void glScalex(GLfixed x, GLfixed y, GLfixed z)
{
	glScalef(fixedToFloat(x), fixedToFloat(y), fixedToFloat(z));
}

void glOrtho(GLdouble left, GLdouble right, GLdouble bottom, GLdouble top, GLdouble nearVal,
	GLdouble farVal)
{
	glOrthof((GLfloat)left, (GLfloat)right, (GLfloat)bottom, (GLfloat)top, (GLfloat)nearVal,
		(GLfloat)farVal);
}

void glOrthox(GLfixed left, GLfixed right, GLfixed bottom, GLfixed top, GLfixed nearVal,
	GLfixed farVal)
{
	glOrthof(fixedToFloat(left), fixedToFloat(right), fixedToFloat(bottom),
		fixedToFloat(top), fixedToFloat(nearVal), fixedToFloat(farVal));
}

void glFrustum(GLdouble left, GLdouble right, GLdouble bottom, GLdouble top, GLdouble nearVal,
	GLdouble farVal)
{
	glFrustumf((GLfloat)left, (GLfloat)right, (GLfloat)bottom, (GLfloat)top, (GLfloat)nearVal,
		(GLfloat)farVal);
}

void glFrustumx(GLfixed left, GLfixed right, GLfixed bottom, GLfixed top, GLfixed nearVal,
	GLfixed farVal)
{
	glFrustumf(fixedToFloat(left), fixedToFloat(right), fixedToFloat(bottom),
		fixedToFloat(top), fixedToFloat(nearVal), fixedToFloat(farVal));
}

void glLoadMatrixx(const GLfixed *m)
{
	if (m == 0) { return; }
	float floats[16];
	for (uint32_t i = 0; i < 16u; i++) { floats[i] = fixedToFloat(m[i]); }
	glLoadMatrixf(floats);
}

void glMultMatrixx(const GLfixed *m)
{
	if (m == 0) { return; }
	float floats[16];
	for (uint32_t i = 0; i < 16u; i++) { floats[i] = fixedToFloat(m[i]); }
	glMultMatrixf(floats);
}

void glLoadTransposeMatrixf(const GLfloat *m)
{
	if (m == 0) { return; }
	loadTransposedFloat(m);
}

void glLoadTransposeMatrixd(const GLdouble *m)
{
	if (m == 0) { return; }
	float floats[16];
	for (uint32_t i = 0; i < 16u; i++) { floats[i] = (float)m[i]; }
	loadTransposedFloat(floats);
}

void glLoadTransposeMatrixx(const GLfixed *m)
{
	if (m == 0) { return; }
	float floats[16];
	for (uint32_t i = 0; i < 16u; i++) { floats[i] = fixedToFloat(m[i]); }
	loadTransposedFloat(floats);
}

void glMultTransposeMatrixf(const GLfloat *m)
{
	if (m == 0) { return; }
	multTransposedFloat(m);
}

void glMultTransposeMatrixd(const GLdouble *m)
{
	if (m == 0) { return; }
	float floats[16];
	for (uint32_t i = 0; i < 16u; i++) { floats[i] = (float)m[i]; }
	multTransposedFloat(floats);
}

void glMultTransposeMatrixx(const GLfixed *m)
{
	if (m == 0) { return; }
	float floats[16];
	for (uint32_t i = 0; i < 16u; i++) { floats[i] = fixedToFloat(m[i]); }
	multTransposedFloat(floats);
}

void glLineWidthx(GLfixed width)
{
	glLineWidth(fixedToFloat(width));
}

void glPointSizex(GLfixed size)
{
	glPointSize(fixedToFloat(size));
}

void glClipPlanef(GLenum plane, const GLfloat *equation)
{
	SGXL_GL1_CONTEXT()
	if (equation == 0 || plane < (GLenum)GL_CLIP_PLANE0 || plane > (GLenum)GL_CLIP_PLANE6)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	{
		uint32_t listArgs[5] = { (uint32_t)(plane - GL_CLIP_PLANE0),
			sgxl::displayListFloatBits(equation[0]),
			sgxl::displayListFloatBits(equation[1]),
			sgxl::displayListFloatBits(equation[2]),
			sgxl::displayListFloatBits(equation[3]) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpClipPlane, listArgs, 5u))
		{
			return;
		}
	}
	context->clipPlane((uint32_t)(plane - GL_CLIP_PLANE0), equation);
}

void glClipPlane(GLenum plane, const GLdouble *equation)
{
	if (equation == 0)
	{
		return;
	}
	const GLfloat equationF[4] = { (GLfloat)equation[0], (GLfloat)equation[1],
		(GLfloat)equation[2], (GLfloat)equation[3] };
	glClipPlanef(plane, equationF);
}

void glClipPlanex(GLenum plane, const GLfixed *equation)
{
	if (equation == 0)
	{
		return;
	}
	const GLfloat equationF[4] = { fixedToFloat(equation[0]), fixedToFloat(equation[1]),
		fixedToFloat(equation[2]), fixedToFloat(equation[3]) };
	glClipPlanef(plane, equationF);
}

// GL1 lighting / material entry points. The state is consumed by the FFP templates once the
// lighting program variants are enabled.
void glLightfv(GLenum light, GLenum pname, const GLfloat *params)
{
	SGXL_GL1_CONTEXT()
	if (light < (GLenum)GL_LIGHT0 || light > (GLenum)(GL_LIGHT0 + 7) || params == 0)
	{
		context->setError(GL_INVALID_ENUM);
		return;
	}
	{
		uint32_t valueCount = 4u;
		if (pname == GL_SPOT_DIRECTION)
		{
			valueCount = 3u;
		}
		else if (pname == GL_SPOT_EXPONENT || pname == GL_SPOT_CUTOFF ||
			pname == GL_CONSTANT_ATTENUATION || pname == GL_LINEAR_ATTENUATION ||
			pname == GL_QUADRATIC_ATTENUATION)
		{
			valueCount = 1u;
		}
		float values[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		for (uint32_t i = 0u; i < valueCount; i++)
		{
			values[i] = params[i];
		}
		uint32_t listArgs[7] = { (uint32_t)(light - GL_LIGHT0), (uint32_t)pname, valueCount,
			sgxl::displayListFloatBits(values[0]),
			sgxl::displayListFloatBits(values[1]),
			sgxl::displayListFloatBits(values[2]),
			sgxl::displayListFloatBits(values[3]) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpLightfv, listArgs, 7u))
		{
			return;
		}
	}
	context->lightf((uint32_t)(light - GL_LIGHT0), pname, params, 4u);
}

void glLightxv(GLenum light, GLenum pname, const GLfixed *params)
{
	if (params == 0)
	{
		return;
	}
	GLfloat values[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	uint32_t count = 4u;
	switch (pname)
	{
	case GL_SPOT_DIRECTION: count = 3u; break;
	case GL_SPOT_EXPONENT:
	case GL_SPOT_CUTOFF:
	case GL_CONSTANT_ATTENUATION:
	case GL_LINEAR_ATTENUATION:
	case GL_QUADRATIC_ATTENUATION: count = 1u; break;
	default: break;
	}
	for (uint32_t i = 0; i < count; i++)
	{
		values[i] = fixedToFloat(params[i]);
	}
	glLightfv(light, pname, values);
}

void glLightModelfv(GLenum pname, const GLfloat *params)
{
	SGXL_GL1_CONTEXT()
	if (params == 0)
	{
		return;
	}
	{
		const uint32_t valueCount = pname == GL_LIGHT_MODEL_AMBIENT ? 4u : 1u;
		float values[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		for (uint32_t i = 0u; i < valueCount; i++)
		{
			values[i] = params[i];
		}
		uint32_t listArgs[6] = { (uint32_t)pname, valueCount,
			sgxl::displayListFloatBits(values[0]),
			sgxl::displayListFloatBits(values[1]),
			sgxl::displayListFloatBits(values[2]),
			sgxl::displayListFloatBits(values[3]) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpLightModelfv, listArgs,
			6u))
		{
			return;
		}
	}
	context->lightModelfv(pname, params, 4u);
}

void glLightModelxv(GLenum pname, const GLfixed *params)
{
	if (params == 0)
	{
		return;
	}
	GLfloat values[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	const uint32_t count = (pname == GL_LIGHT_MODEL_AMBIENT) ? 4u : 1u;
	for (uint32_t i = 0; i < count; i++)
	{
		values[i] = fixedToFloat(params[i]);
	}
	glLightModelfv(pname, values);
}

void glMaterialf(GLenum face, GLenum pname, GLfloat param)
{
	SGXL_GL1_CONTEXT()
	{
		uint32_t listArgs[3] = { (uint32_t)face, (uint32_t)pname,
			sgxl::displayListFloatBits(param) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpMaterialf, listArgs, 3u))
		{
			return;
		}
	}
	context->materialf(face, pname, param);
}

void glMateriali(GLenum face, GLenum pname, GLint param)
{
	glMaterialf(face, pname, (GLfloat)param);
}

void glMaterialfv(GLenum face, GLenum pname, const GLfloat *params)
{
	SGXL_GL1_CONTEXT()
	if (params == 0)
	{
		return;
	}
	{
		const uint32_t valueCount = pname == GL_SHININESS ? 1u : 4u;
		float values[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		for (uint32_t i = 0u; i < valueCount; i++)
		{
			values[i] = params[i];
		}
		uint32_t listArgs[7] = { (uint32_t)face, (uint32_t)pname, valueCount,
			sgxl::displayListFloatBits(values[0]),
			sgxl::displayListFloatBits(values[1]),
			sgxl::displayListFloatBits(values[2]),
			sgxl::displayListFloatBits(values[3]) };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpMaterialfv, listArgs, 7u))
		{
			return;
		}
	}
	context->materialfv(face, pname, params, 4u);
}

void glMaterialx(GLenum face, GLenum pname, GLfixed param)
{
	glMaterialf(face, pname, fixedToFloat(param));
}

void glMaterialxv(GLenum face, GLenum pname, const GLfixed *params)
{
	if (params == 0)
	{
		return;
	}
	GLfloat values[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	for (uint32_t i = 0; i < 4u; i++)
	{
		values[i] = fixedToFloat(params[i]);
	}
	glMaterialfv(face, pname, values);
}

void glColorMaterial(GLenum face, GLenum mode)
{
	SGXL_GL1_CONTEXT()
	{
		uint32_t listArgs[2] = { (uint32_t)face, (uint32_t)mode };
		if (context->recordDisplayListCommand(sgxl::kDisplayListOpColorMaterial, listArgs,
			2u))
		{
			return;
		}
	}
	context->colorMaterial(face, mode);
}

// ---------------------------------------------------------------------------
// Display lists (GL1). The recorder lives in core/display_list.cpp; these entry points
// only validate/forward. The supported recorded subset is documented in
// core/display_list.h (immediate primitives, matrix stack, capabilities, texture binding,
// clear state, client arrays and glDrawArrays).
// ---------------------------------------------------------------------------
void glNewList(GLuint list, GLenum mode)
{
	sgxl::Context *context = gl1Context();
	if (context != 0)
	{
		context->newDisplayList(list, mode);
	}
}

void glEndList(void)
{
	sgxl::Context *context = gl1Context();
	if (context != 0)
	{
		context->endDisplayList();
	}
}

void glCallList(GLuint list)
{
	sgxl::Context *context = gl1Context();
	if (context != 0)
	{
		context->callDisplayList(list);
	}
}

void glCallLists(GLsizei n, GLenum type, const GLvoid *lists)
{
	sgxl::Context *context = gl1Context();
	if (context != 0)
	{
		context->callDisplayLists(n, type, lists);
	}
}

GLuint glGenLists(GLsizei range)
{
	sgxl::Context *context = gl1Context();
	return context != 0 ? context->genDisplayLists(range) : 0;
}

void glDeleteLists(GLuint list, GLsizei range)
{
	sgxl::Context *context = gl1Context();
	if (context != 0)
	{
		context->deleteDisplayLists(list, range);
	}
}

void glListBase(GLuint base)
{
	sgxl::Context *context = gl1Context();
	if (context != 0)
	{
		context->setDisplayListBase(base);
	}
}
