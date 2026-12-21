// Core entry-point dispatch table (gl* lookup by name). Part of the CORE layer: both the core
// EGL facade (eglGetProcAddress) and the optional VitaGL compatibility layer (vglGetProcAddress)
// use it.
#include <stdint.h>
#include <string.h>

#include "api/api_dispatch.h"

#include "sgxl/gl1.h"
#include "sgxl/gl2.h"
#include "sgxl/egl.h"

namespace sgxl {
namespace api {

namespace {

union FunctionPointer
{
	void (*m_function)();
	void *m_pointer;
};

struct ProcEntry
{
	const char *m_name;
	void (*m_function)();
};

const ProcEntry kg_procTable[] =
{
	{ "glActiveTexture", (void (*)())glActiveTexture },
	{ "glAlphaFunc", (void (*)())glAlphaFunc },
	{ "glAlphaFuncx", (void (*)())glAlphaFuncx },
	{ "glAttachShader", (void (*)())glAttachShader },
	{ "glBegin", (void (*)())glBegin },
	{ "glBeginQuery", (void (*)())glBeginQuery },
	{ "glBindAttribLocation", (void (*)())glBindAttribLocation },
	{ "glBindBuffer", (void (*)())glBindBuffer },
	{ "glBindBufferBase", (void (*)())glBindBufferBase },
	{ "glBindBufferRange", (void (*)())glBindBufferRange },
	{ "glBindFramebuffer", (void (*)())glBindFramebuffer },
	{ "glBindRenderbuffer", (void (*)())glBindRenderbuffer },
	{ "glBindSampler", (void (*)())glBindSampler },
	{ "glBindTexture", (void (*)())glBindTexture },
	{ "glBindVertexArray", (void (*)())glBindVertexArray },
	{ "glBlendEquation", (void (*)())glBlendEquation },
	{ "glBlendEquationSeparate", (void (*)())glBlendEquationSeparate },
	{ "glBlendFunc", (void (*)())glBlendFunc },
	{ "glBlendFuncSeparate", (void (*)())glBlendFuncSeparate },
	{ "glBlitFramebuffer", (void (*)())glBlitFramebuffer },
	{ "glBlitNamedFramebuffer", (void (*)())glBlitNamedFramebuffer },
	{ "glBufferData", (void (*)())glBufferData },
	{ "glBufferSubData", (void (*)())glBufferSubData },
	{ "glCallList", (void (*)())glCallList },
	{ "glCallLists", (void (*)())glCallLists },
	{ "glCheckFramebufferStatus", (void (*)())glCheckFramebufferStatus },
	{ "glCheckNamedFramebufferStatus", (void (*)())glCheckNamedFramebufferStatus },
	{ "glClear", (void (*)())glClear },
	{ "glClearColor", (void (*)())glClearColor },
	{ "glClearColorx", (void (*)())glClearColorx },
	{ "glClearDepth", (void (*)())glClearDepth },
	{ "glClearDepthf", (void (*)())glClearDepthf },
	{ "glClearDepthx", (void (*)())glClearDepthx },
	{ "glClearStencil", (void (*)())glClearStencil },
	{ "glClientActiveTexture", (void (*)())glClientActiveTexture },
	{ "glClipPlane", (void (*)())glClipPlane },
	{ "glClipPlanef", (void (*)())glClipPlanef },
	{ "glClipPlanex", (void (*)())glClipPlanex },
	{ "glColor3f", (void (*)())glColor3f },
	{ "glColor3fv", (void (*)())glColor3fv },
	{ "glColor3ub", (void (*)())glColor3ub },
	{ "glColor3ubv", (void (*)())glColor3ubv },
	{ "glColor3us", (void (*)())glColor3us },
	{ "glColor3usv", (void (*)())glColor3usv },
	{ "glColor4f", (void (*)())glColor4f },
	{ "glColor4fv", (void (*)())glColor4fv },
	{ "glColor4ub", (void (*)())glColor4ub },
	{ "glColor4ubv", (void (*)())glColor4ubv },
	{ "glColor4us", (void (*)())glColor4us },
	{ "glColor4usv", (void (*)())glColor4usv },
	{ "glColor4x", (void (*)())glColor4x },
	{ "glColorMask", (void (*)())glColorMask },
	{ "glColorMaterial", (void (*)())glColorMaterial },
	{ "glColorPointer", (void (*)())glColorPointer },
	{ "glColorTable", (void (*)())glColorTable },
	{ "glCompileShader", (void (*)())glCompileShader },
	{ "glCompressedTexImage2D", (void (*)())glCompressedTexImage2D },
	{ "glCompressedTextureImage2D", (void (*)())glCompressedTextureImage2D },
	{ "glCopyTexImage1D", (void (*)())glCopyTexImage1D },
	{ "glCopyTexImage2D", (void (*)())glCopyTexImage2D },
	{ "glCopyTexSubImage1D", (void (*)())glCopyTexSubImage1D },
	{ "glCopyTexSubImage2D", (void (*)())glCopyTexSubImage2D },
	{ "glCopyTextureImage1D", (void (*)())glCopyTextureImage1D },
	{ "glCopyTextureImage2D", (void (*)())glCopyTextureImage2D },
	{ "glCopyTextureSubImage1D", (void (*)())glCopyTextureSubImage1D },
	{ "glCopyTextureSubImage2D", (void (*)())glCopyTextureSubImage2D },
	{ "glCreateBuffers", (void (*)())glCreateBuffers },
	{ "glCreateFramebuffers", (void (*)())glCreateFramebuffers },
	{ "glCreateProgram", (void (*)())glCreateProgram },
	{ "glCreateShader", (void (*)())glCreateShader },
	{ "glCreateTextures", (void (*)())glCreateTextures },
	{ "glCullFace", (void (*)())glCullFace },
	{ "glDeleteBuffers", (void (*)())glDeleteBuffers },
	{ "glDeleteFramebuffers", (void (*)())glDeleteFramebuffers },
	{ "glDeleteLists", (void (*)())glDeleteLists },
	{ "glDeleteProgram", (void (*)())glDeleteProgram },
	{ "glDeleteQueries", (void (*)())glDeleteQueries },
	{ "glDeleteRenderbuffers", (void (*)())glDeleteRenderbuffers },
	{ "glDeleteSamplers", (void (*)())glDeleteSamplers },
	{ "glDeleteShader", (void (*)())glDeleteShader },
	{ "glDeleteTextures", (void (*)())glDeleteTextures },
	{ "glDeleteVertexArrays", (void (*)())glDeleteVertexArrays },
	{ "glDepthFunc", (void (*)())glDepthFunc },
	{ "glDepthMask", (void (*)())glDepthMask },
	{ "glDepthRange", (void (*)())glDepthRange },
	{ "glDepthRangef", (void (*)())glDepthRangef },
	{ "glDepthRangex", (void (*)())glDepthRangex },
	{ "glDisable", (void (*)())glDisable },
	{ "glDisableClientState", (void (*)())glDisableClientState },
	{ "glDisableVertexAttribArray", (void (*)())glDisableVertexAttribArray },
	{ "glDrawArrays", (void (*)())glDrawArrays },
	{ "glDrawArraysInstanced", (void (*)())glDrawArraysInstanced },
	{ "glDrawElements", (void (*)())glDrawElements },
	{ "glDrawElementsBaseVertex", (void (*)())glDrawElementsBaseVertex },
	{ "glDrawElementsInstanced", (void (*)())glDrawElementsInstanced },
	{ "glDrawRangeElements", (void (*)())glDrawRangeElements },
	{ "glDrawRangeElementsBaseVertex", (void (*)())glDrawRangeElementsBaseVertex },
	{ "glEnable", (void (*)())glEnable },
	{ "glEnableClientState", (void (*)())glEnableClientState },
	{ "glEnableVertexAttribArray", (void (*)())glEnableVertexAttribArray },
	{ "glEnd", (void (*)())glEnd },
	{ "glEndQuery", (void (*)())glEndQuery },
	{ "glEndList", (void (*)())glEndList },
	{ "glFinish", (void (*)())glFinish },
	{ "glFlush", (void (*)())glFlush },
	{ "glFlushMappedBufferRange", (void (*)())glFlushMappedBufferRange },
	{ "glFogf", (void (*)())glFogf },
	{ "glFogfv", (void (*)())glFogfv },
	{ "glFogi", (void (*)())glFogi },
	{ "glFogx", (void (*)())glFogx },
	{ "glFogxv", (void (*)())glFogxv },
	{ "glFramebufferRenderbuffer", (void (*)())glFramebufferRenderbuffer },
	{ "glFramebufferTexture", (void (*)())glFramebufferTexture },
	{ "glFramebufferTexture2D", (void (*)())glFramebufferTexture2D },
	{ "glFramebufferTexture2DMultisample", (void (*)())glFramebufferTexture2DMultisample },
	{ "glFramebufferTexture2DMultisampleEXT", (void (*)())glFramebufferTexture2DMultisampleEXT },
	{ "glFrontFace", (void (*)())glFrontFace },
	{ "glFrustum", (void (*)())glFrustum },
	{ "glFrustumf", (void (*)())glFrustumf },
	{ "glFrustumx", (void (*)())glFrustumx },
	{ "glGenBuffers", (void (*)())glGenBuffers },
	{ "glGenerateMipmap", (void (*)())glGenerateMipmap },
	{ "glGenerateTextureMipmap", (void (*)())glGenerateTextureMipmap },
	{ "glGenFramebuffers", (void (*)())glGenFramebuffers },
	{ "glGenLists", (void (*)())glGenLists },
	{ "glGenQueries", (void (*)())glGenQueries },
	{ "glGenRenderbuffers", (void (*)())glGenRenderbuffers },
	{ "glGenSamplers", (void (*)())glGenSamplers },
	{ "glGenTextures", (void (*)())glGenTextures },
	{ "glGenVertexArrays", (void (*)())glGenVertexArrays },
	{ "glGetActiveAttrib", (void (*)())glGetActiveAttrib },
	{ "glGetActiveUniform", (void (*)())glGetActiveUniform },
	{ "glGetAttachedShaders", (void (*)())glGetAttachedShaders },
	{ "glGetAttribLocation", (void (*)())glGetAttribLocation },
	{ "glGetBooleanv", (void (*)())glGetBooleanv },
	{ "glGetBufferParameteriv", (void (*)())glGetBufferParameteriv },
	{ "glGetBufferSubData", (void (*)())glGetBufferSubData },
	{ "glGetDoublev", (void (*)())glGetDoublev },
	{ "glGetError", (void (*)())glGetError },
	{ "glGetFloatv", (void (*)())glGetFloatv },
	{ "glGetFramebufferAttachmentParameteriv", (void (*)())glGetFramebufferAttachmentParameteriv },
	{ "glGetIntegerv", (void (*)())glGetIntegerv },
	{ "glGetNamedBufferSubData", (void (*)())glGetNamedBufferSubData },
	{ "glGetPointerv", (void (*)())glGetPointerv },
	{ "glGetProgramBinary", (void (*)())glGetProgramBinary },
	{ "glGetProgramInfoLog", (void (*)())glGetProgramInfoLog },
	{ "glGetProgramiv", (void (*)())glGetProgramiv },
	{ "glGetQueryiv", (void (*)())glGetQueryiv },
	{ "glGetQueryObjectiv", (void (*)())glGetQueryObjectiv },
	{ "glGetQueryObjectuiv", (void (*)())glGetQueryObjectuiv },
	{ "glGetShaderInfoLog", (void (*)())glGetShaderInfoLog },
	{ "glGetShaderiv", (void (*)())glGetShaderiv },
	{ "glGetShaderSource", (void (*)())glGetShaderSource },
	{ "glGetString", (void (*)())glGetString },
	{ "glGetStringi", (void (*)())glGetStringi },
	{ "glGetTexEnviv", (void (*)())glGetTexEnviv },
	{ "glGetUniformBlockIndex", (void (*)())glGetUniformBlockIndex },
	{ "glGetUniformLocation", (void (*)())glGetUniformLocation },
	{ "glGetVertexAttribfv", (void (*)())glGetVertexAttribfv },
	{ "glGetVertexAttribiv", (void (*)())glGetVertexAttribiv },
	{ "glGetVertexAttribPointerv", (void (*)())glGetVertexAttribPointerv },
	{ "glHint", (void (*)())glHint },
	{ "glInterleavedArrays", (void (*)())glInterleavedArrays },
	{ "glIsEnabled", (void (*)())glIsEnabled },
	{ "glIsFramebuffer", (void (*)())glIsFramebuffer },
	{ "glIsProgram", (void (*)())glIsProgram },
	{ "glIsQuery", (void (*)())glIsQuery },
	{ "glIsRenderbuffer", (void (*)())glIsRenderbuffer },
	{ "glIsShader", (void (*)())glIsShader },
	{ "glIsTexture", (void (*)())glIsTexture },
	{ "glLightfv", (void (*)())glLightfv },
	{ "glLightModelfv", (void (*)())glLightModelfv },
	{ "glLightModelxv", (void (*)())glLightModelxv },
	{ "glLightxv", (void (*)())glLightxv },
	{ "glLineWidth", (void (*)())glLineWidth },
	{ "glLineWidthx", (void (*)())glLineWidthx },
	{ "glLinkProgram", (void (*)())glLinkProgram },
	{ "glListBase", (void (*)())glListBase },
	{ "glLoadIdentity", (void (*)())glLoadIdentity },
	{ "glLoadMatrixd", (void (*)())glLoadMatrixd },
	{ "glLoadMatrixf", (void (*)())glLoadMatrixf },
	{ "glLoadMatrixx", (void (*)())glLoadMatrixx },
	{ "glLoadTransposeMatrixf", (void (*)())glLoadTransposeMatrixf },
	{ "glLoadTransposeMatrixx", (void (*)())glLoadTransposeMatrixx },
	{ "glMapBuffer", (void (*)())glMapBuffer },
	{ "glMapBufferRange", (void (*)())glMapBufferRange },
	{ "glMaterialf", (void (*)())glMaterialf },
	{ "glMaterialfv", (void (*)())glMaterialfv },
	{ "glMateriali", (void (*)())glMateriali },
	{ "glMaterialx", (void (*)())glMaterialx },
	{ "glMaterialxv", (void (*)())glMaterialxv },
	{ "glMatrixFrustum", (void (*)())glMatrixFrustum },
	{ "glMatrixLoadd", (void (*)())glMatrixLoadd },
	{ "glMatrixLoadf", (void (*)())glMatrixLoadf },
	{ "glMatrixLoadIdentity", (void (*)())glMatrixLoadIdentity },
	{ "glMatrixMode", (void (*)())glMatrixMode },
	{ "glMatrixMultd", (void (*)())glMatrixMultd },
	{ "glMatrixMultf", (void (*)())glMatrixMultf },
	{ "glMatrixOrtho", (void (*)())glMatrixOrtho },
	{ "glMatrixPop", (void (*)())glMatrixPop },
	{ "glMatrixPush", (void (*)())glMatrixPush },
	{ "glMatrixRotated", (void (*)())glMatrixRotated },
	{ "glMatrixRotatef", (void (*)())glMatrixRotatef },
	{ "glMatrixScaled", (void (*)())glMatrixScaled },
	{ "glMatrixScalef", (void (*)())glMatrixScalef },
	{ "glMatrixTranslated", (void (*)())glMatrixTranslated },
	{ "glMatrixTranslatef", (void (*)())glMatrixTranslatef },
	{ "glMultiDrawArrays", (void (*)())glMultiDrawArrays },
	{ "glMultiDrawElements", (void (*)())glMultiDrawElements },
	{ "glMultiTexCoord2f", (void (*)())glMultiTexCoord2f },
	{ "glMultiTexCoord2fv", (void (*)())glMultiTexCoord2fv },
	{ "glMultiTexCoord2i", (void (*)())glMultiTexCoord2i },
	{ "glMultMatrixd", (void (*)())glMultMatrixd },
	{ "glMultMatrixf", (void (*)())glMultMatrixf },
	{ "glMultMatrixx", (void (*)())glMultMatrixx },
	{ "glMultTransposeMatrixd", (void (*)())glMultTransposeMatrixd },
	{ "glMultTransposeMatrixf", (void (*)())glMultTransposeMatrixf },
	{ "glMultTransposeMatrixx", (void (*)())glMultTransposeMatrixx },
	{ "glNamedFramebufferRenderbuffer", (void (*)())glNamedFramebufferRenderbuffer },
	{ "glNamedFramebufferTexture", (void (*)())glNamedFramebufferTexture },
	{ "glNamedFramebufferTexture2D", (void (*)())glNamedFramebufferTexture2D },
	{ "glNamedRenderbufferStorage", (void (*)())glNamedRenderbufferStorage },
	{ "glNewList", (void (*)())glNewList },
	{ "glNormal3f", (void (*)())glNormal3f },
	{ "glNormal3fv", (void (*)())glNormal3fv },
	{ "glNormal3s", (void (*)())glNormal3s },
	{ "glNormal3x", (void (*)())glNormal3x },
	{ "glNormalPointer", (void (*)())glNormalPointer },
	{ "glOrtho", (void (*)())glOrtho },
	{ "glOrthof", (void (*)())glOrthof },
	{ "glOrthox", (void (*)())glOrthox },
	{ "glPixelStorei", (void (*)())glPixelStorei },
	{ "glPointSize", (void (*)())glPointSize },
	{ "glPointSizex", (void (*)())glPointSizex },
	{ "glPolygonMode", (void (*)())glPolygonMode },
	{ "glPolygonOffset", (void (*)())glPolygonOffset },
	{ "glPolygonOffsetx", (void (*)())glPolygonOffsetx },
	{ "glPopAttrib", (void (*)())glPopAttrib },
	{ "glPopGroupMarker", (void (*)())glPopGroupMarker },
	{ "glPopMatrix", (void (*)())glPopMatrix },
	{ "glProgramBinary", (void (*)())glProgramBinary },
	{ "glProgramUniform1f", (void (*)())glProgramUniform1f },
	{ "glProgramUniform1fv", (void (*)())glProgramUniform1fv },
	{ "glProgramUniform1i", (void (*)())glProgramUniform1i },
	{ "glProgramUniform1iv", (void (*)())glProgramUniform1iv },
	{ "glProgramUniform2f", (void (*)())glProgramUniform2f },
	{ "glProgramUniform2fv", (void (*)())glProgramUniform2fv },
	{ "glProgramUniform2i", (void (*)())glProgramUniform2i },
	{ "glProgramUniform2iv", (void (*)())glProgramUniform2iv },
	{ "glProgramUniform3f", (void (*)())glProgramUniform3f },
	{ "glProgramUniform3fv", (void (*)())glProgramUniform3fv },
	{ "glProgramUniform3i", (void (*)())glProgramUniform3i },
	{ "glProgramUniform3iv", (void (*)())glProgramUniform3iv },
	{ "glProgramUniform4f", (void (*)())glProgramUniform4f },
	{ "glProgramUniform4fv", (void (*)())glProgramUniform4fv },
	{ "glProgramUniform4i", (void (*)())glProgramUniform4i },
	{ "glProgramUniform4iv", (void (*)())glProgramUniform4iv },
	{ "glProgramUniformMatrix2fv", (void (*)())glProgramUniformMatrix2fv },
	{ "glProgramUniformMatrix3fv", (void (*)())glProgramUniformMatrix3fv },
	{ "glProgramUniformMatrix4fv", (void (*)())glProgramUniformMatrix4fv },
	{ "glPushAttrib", (void (*)())glPushAttrib },
	{ "glPushGroupMarker", (void (*)())glPushGroupMarker },
	{ "glPushMatrix", (void (*)())glPushMatrix },
	{ "glReadBuffer", (void (*)())glReadBuffer },
	{ "glReadPixels", (void (*)())glReadPixels },
	{ "glRectf", (void (*)())glRectf },
	{ "glRecti", (void (*)())glRecti },
	{ "glReleaseShaderCompiler", (void (*)())glReleaseShaderCompiler },
	{ "glRenderbufferStorage", (void (*)())glRenderbufferStorage },
	{ "glRenderbufferStorageMultisample", (void (*)())glRenderbufferStorageMultisample },
	{ "glRenderbufferStorageMultisampleEXT", (void (*)())glRenderbufferStorageMultisampleEXT },
	{ "glRotated", (void (*)())glRotated },
	{ "glRotatef", (void (*)())glRotatef },
	{ "glRotatex", (void (*)())glRotatex },
	{ "glSamplerParameterf", (void (*)())glSamplerParameterf },
	{ "glSamplerParameteri", (void (*)())glSamplerParameteri },
	{ "glScaled", (void (*)())glScaled },
	{ "glScalef", (void (*)())glScalef },
	{ "glScalex", (void (*)())glScalex },
	{ "glScissor", (void (*)())glScissor },
	{ "glShadeModel", (void (*)())glShadeModel },
	{ "glShaderBinary", (void (*)())glShaderBinary },
	{ "glShaderSource", (void (*)())glShaderSource },
	{ "glStencilFunc", (void (*)())glStencilFunc },
	{ "glStencilFuncSeparate", (void (*)())glStencilFuncSeparate },
	{ "glStencilMask", (void (*)())glStencilMask },
	{ "glStencilMaskSeparate", (void (*)())glStencilMaskSeparate },
	{ "glStencilOp", (void (*)())glStencilOp },
	{ "glStencilOpSeparate", (void (*)())glStencilOpSeparate },
	{ "glTexCoord2f", (void (*)())glTexCoord2f },
	{ "glTexCoord2fv", (void (*)())glTexCoord2fv },
	{ "glTexCoord2i", (void (*)())glTexCoord2i },
	{ "glTexCoord2iv", (void (*)())glTexCoord2iv },
	{ "glTexCoord2s", (void (*)())glTexCoord2s },
	{ "glTexCoordPointer", (void (*)())glTexCoordPointer },
	{ "glTexEnvf", (void (*)())glTexEnvf },
	{ "glTexEnvfv", (void (*)())glTexEnvfv },
	{ "glTexEnvi", (void (*)())glTexEnvi },
	{ "glTexEnvx", (void (*)())glTexEnvx },
	{ "glTexEnvxv", (void (*)())glTexEnvxv },
	{ "glTexImage1D", (void (*)())glTexImage1D },
	{ "glTexImage2D", (void (*)())glTexImage2D },
	{ "glTexParameterf", (void (*)())glTexParameterf },
	{ "glTexParameteri", (void (*)())glTexParameteri },
	{ "glTexParameteriv", (void (*)())glTexParameteriv },
	{ "glTexParameterx", (void (*)())glTexParameterx },
	{ "glTexSubImage1D", (void (*)())glTexSubImage1D },
	{ "glTexSubImage2D", (void (*)())glTexSubImage2D },
	{ "glTextureImage1D", (void (*)())glTextureImage1D },
	{ "glTextureImage2D", (void (*)())glTextureImage2D },
	{ "glTextureParameterf", (void (*)())glTextureParameterf },
	{ "glTextureParameteri", (void (*)())glTextureParameteri },
	{ "glTextureParameteriv", (void (*)())glTextureParameteriv },
	{ "glTextureParameterx", (void (*)())glTextureParameterx },
	{ "glTextureSubImage1D", (void (*)())glTextureSubImage1D },
	{ "glTextureSubImage2D", (void (*)())glTextureSubImage2D },
	{ "glTranslated", (void (*)())glTranslated },
	{ "glTranslatef", (void (*)())glTranslatef },
	{ "glTranslatex", (void (*)())glTranslatex },
	{ "glUniform1f", (void (*)())glUniform1f },
	{ "glUniform1fv", (void (*)())glUniform1fv },
	{ "glUniform1i", (void (*)())glUniform1i },
	{ "glUniform1iv", (void (*)())glUniform1iv },
	{ "glUniform2f", (void (*)())glUniform2f },
	{ "glUniform2fv", (void (*)())glUniform2fv },
	{ "glUniform2i", (void (*)())glUniform2i },
	{ "glUniform2iv", (void (*)())glUniform2iv },
	{ "glUniform3f", (void (*)())glUniform3f },
	{ "glUniform3fv", (void (*)())glUniform3fv },
	{ "glUniform3i", (void (*)())glUniform3i },
	{ "glUniform3iv", (void (*)())glUniform3iv },
	{ "glUniform4f", (void (*)())glUniform4f },
	{ "glUniform4fv", (void (*)())glUniform4fv },
	{ "glUniform4i", (void (*)())glUniform4i },
	{ "glUniform4iv", (void (*)())glUniform4iv },
	{ "glUniformBlockBinding", (void (*)())glUniformBlockBinding },
	{ "glUniformMatrix2fv", (void (*)())glUniformMatrix2fv },
	{ "glUniformMatrix3fv", (void (*)())glUniformMatrix3fv },
	{ "glUniformMatrix4fv", (void (*)())glUniformMatrix4fv },
	{ "glUnmapBuffer", (void (*)())glUnmapBuffer },
	{ "glUseProgram", (void (*)())glUseProgram },
	{ "glVertex2d", (void (*)())glVertex2d },
	{ "glVertex2f", (void (*)())glVertex2f },
	{ "glVertex2i", (void (*)())glVertex2i },
	{ "glVertex2dv", (void (*)())glVertex2dv },
	{ "glVertex2fv", (void (*)())glVertex2fv },
	{ "glVertex3d", (void (*)())glVertex3d },
	{ "glVertex3f", (void (*)())glVertex3f },
	{ "glVertex3dv", (void (*)())glVertex3dv },
	{ "glVertex3fv", (void (*)())glVertex3fv },
	{ "glVertex3i", (void (*)())glVertex3i },
	{ "glVertexAttrib1f", (void (*)())glVertexAttrib1f },
	{ "glVertexAttrib1fv", (void (*)())glVertexAttrib1fv },
	{ "glVertexAttrib2f", (void (*)())glVertexAttrib2f },
	{ "glVertexAttrib2fv", (void (*)())glVertexAttrib2fv },
	{ "glVertexAttrib3f", (void (*)())glVertexAttrib3f },
	{ "glVertexAttrib3fv", (void (*)())glVertexAttrib3fv },
	{ "glVertexAttrib4f", (void (*)())glVertexAttrib4f },
	{ "glVertexAttrib4fv", (void (*)())glVertexAttrib4fv },
	{ "glVertexAttribDivisor", (void (*)())glVertexAttribDivisor },
	{ "glVertexAttribPointer", (void (*)())glVertexAttribPointer },
	{ "glVertexPointer", (void (*)())glVertexPointer },
	{ "glViewport", (void (*)())glViewport },
	{ "gluBuild2DMipmaps", (void (*)())gluBuild2DMipmaps },
	{ "gluLookAt", (void (*)())gluLookAt },
	{ "gluPerspective", (void (*)())gluPerspective },
	{ "gluScaleImage", (void (*)())gluScaleImage },
	{ "eglBindAPI", (void (*)())eglBindAPI },
	{ "eglChooseConfig", (void (*)())eglChooseConfig },
	{ "eglCreateContext", (void (*)())eglCreateContext },
	{ "eglCreatePbufferSurface", (void (*)())eglCreatePbufferSurface },
	{ "eglCreateWindowSurface", (void (*)())eglCreateWindowSurface },
	{ "eglDestroyContext", (void (*)())eglDestroyContext },
	{ "eglDestroySurface", (void (*)())eglDestroySurface },
	{ "eglGetConfigAttrib", (void (*)())eglGetConfigAttrib },
	{ "eglGetConfigs", (void (*)())eglGetConfigs },
	{ "eglGetCurrentContext", (void (*)())eglGetCurrentContext },
	{ "eglGetCurrentDisplay", (void (*)())eglGetCurrentDisplay },
	{ "eglGetCurrentSurface", (void (*)())eglGetCurrentSurface },
	{ "eglGetDisplay", (void (*)())eglGetDisplay },
	{ "eglGetError", (void (*)())eglGetError },
	{ "eglGetProcAddress", (void (*)())eglGetProcAddress },
	{ "eglGetSystemTimeFrequencyNV", (void (*)())eglGetSystemTimeFrequencyNV },
	{ "eglGetSystemTimeNV", (void (*)())eglGetSystemTimeNV },
	{ "eglInitialize", (void (*)())eglInitialize },
	{ "eglMakeCurrent", (void (*)())eglMakeCurrent },
	{ "eglQueryAPI", (void (*)())eglQueryAPI },
	{ "eglQueryContext", (void (*)())eglQueryContext },
	{ "eglQueryString", (void (*)())eglQueryString },
	{ "eglQuerySurface", (void (*)())eglQuerySurface },
	{ "eglSwapInterval", (void (*)())eglSwapInterval },
	{ "eglSwapBuffers", (void (*)())eglSwapBuffers },
	{ "eglTerminate", (void (*)())eglTerminate },
};
} // namespace

void *getProcAddress(const char *name)
{
	if (name == 0 || name[0] == '\0')
	{
		return 0;
	}
	const uint32_t count = (uint32_t)(sizeof(kg_procTable) / sizeof(kg_procTable[0]));
	// VitaGL's vglGetProcAddress strips EXT/ARB/OES extension markers before lookup
	// (lookup.c:437-450). Accept the exact name first, then the stripped form.
	for (uint32_t pass = 0; pass < 2u; pass++)
	{
		const char *lookup = name;
		char stripped[256];
		if (pass == 1u)
		{
			const size_t length = strlen(name);
			if (length < 4u || length >= sizeof(stripped))
			{
				break;
			}
			memcpy(stripped, name, length + 1u);
			const char *suffix = stripped + length - 3u;
			if (strcmp(suffix, "EXT") == 0 || strcmp(suffix, "ARB") == 0 ||
				strcmp(suffix, "OES") == 0)
			{
				stripped[length - 3u] = '\0';
			}
			else
			{
				break;
			}
			lookup = stripped;
		}
		for (uint32_t i = 0; i < count; i++)
		{
			if (strcmp(kg_procTable[i].m_name, lookup) == 0)
			{
				FunctionPointer value;
				value.m_pointer = 0;
				value.m_function = kg_procTable[i].m_function;
				return value.m_pointer;
			}
		}
	}
	return 0;
}

uint32_t getProcCount(void)
{
	return (uint32_t)(sizeof(kg_procTable) / sizeof(kg_procTable[0]));
}

const char *getProcName(uint32_t index)
{
	return index < getProcCount() ? kg_procTable[index].m_name : 0;
}

void *getProcAddressByIndex(uint32_t index)
{
	if (index >= getProcCount())
	{
		return 0;
	}
	FunctionPointer value;
	value.m_pointer = 0;
	value.m_function = kg_procTable[index].m_function;
	return value.m_pointer;
}

} // namespace api
} // namespace sgxl
