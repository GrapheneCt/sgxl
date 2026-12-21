/*
 * sgxl - graphics library for PS Vita with a VitaGL-compatible public API.
 *
 * Public C API. Entry point names/signatures and GL/EGL constant values are
 * compatible with VitaGL, so existing VitaGL game code can use this header unchanged.
 * Non-standard additions use the sgxl/SGXL_ prefixes.
 */

#ifndef SGXL_GL2_H
#define SGXL_GL2_H

#include "types.h"
#include "enums.h"

/*
 * Core OpenGL ES 2.0 / GL 2 style entry points (shared GL state, objects, draw
 * calls, shaders, FBOs, buffers). The GL1 fixed-function additions live in gl1.h.
 */
#ifdef __cplusplus
extern "C" {
#endif

SGXL_API void glActiveTexture(GLenum texture);
SGXL_API void glAttachShader(GLuint prog, GLuint shad);
SGXL_API void glBindAttribLocation(GLuint program, GLuint index, const GLchar *name);
SGXL_API void glBindBuffer(GLenum target, GLuint buffer);
SGXL_API void glBindBufferBase(GLenum target, GLuint index, GLuint buffer);
SGXL_API void glBindBufferRange(GLenum target, GLuint index, GLuint buffer, GLintptr offset, GLsizeiptr size);
SGXL_API void glBindFramebuffer(GLenum target, GLuint framebuffer);
SGXL_API void glBindRenderbuffer(GLenum target, GLuint renderbuffer);
SGXL_API void glBindSampler(GLuint unit, GLuint smp);
SGXL_API void glBindTexture(GLenum target, GLuint texture);
SGXL_API void glBindVertexArray(GLuint array);
SGXL_API void glBlendEquation(GLenum mode);
SGXL_API void glBlendEquationSeparate(GLenum modeRGB, GLenum modeAlpha);
SGXL_API void glBlendFunc(GLenum sfactor, GLenum dfactor);
SGXL_API void glBlendFuncSeparate(GLenum srcRGB, GLenum dstRGB, GLenum srcAlpha, GLenum dstAlpha);
SGXL_API void glBlitFramebuffer(GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter);
SGXL_API void glBlitNamedFramebuffer(GLuint readFramebuffer, GLuint drawFramebuffer, GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter);
SGXL_API void glBufferData(GLenum target, GLsizei size, const GLvoid *data, GLenum usage);
SGXL_API void glBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void *data);
SGXL_API GLenum glCheckFramebufferStatus(GLenum target);
SGXL_API GLenum glCheckNamedFramebufferStatus(GLuint target, GLenum dummy);
SGXL_API void glClear(GLbitfield mask);
SGXL_API void glClearColor(GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha);
SGXL_API void glClearDepth(GLdouble depth);
SGXL_API void glClearDepthf(GLclampf depth);
SGXL_API void glClearStencil(GLint s);
SGXL_API void glCompileShader(GLuint shader);
SGXL_API void glCompressedTexImage2D(GLenum target, GLint level, GLenum internalformat, GLsizei width, GLsizei height, GLint border, GLsizei imageSize, const void *data);
SGXL_API void glCompressedTextureImage2D(GLuint texture, GLint level, GLenum internalFormat, GLsizei width, GLsizei height, GLint border, GLsizei imageSize, const void *data);
SGXL_API void glCopyTexImage1D(GLenum target, GLint level, GLenum internalformat, GLint x, GLint y, GLsizei width, GLint border);
SGXL_API void glCopyTexImage2D(GLenum target, GLint level, GLenum internalformat, GLint x, GLint y, GLsizei width, GLsizei height, GLint border);
SGXL_API void glCopyTexSubImage1D(GLenum target, GLint level, GLint xoffset, GLint x, GLint y, GLsizei width);
SGXL_API void glCopyTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint x, GLint y, GLsizei width, GLsizei height);
SGXL_API void glCopyTextureImage1D(GLuint texture, GLint level, GLenum internalformat, GLint x, GLint y, GLsizei width, GLint border);
SGXL_API void glCopyTextureImage2D(GLuint texture, GLint level, GLenum internalformat, GLint x, GLint y, GLsizei width, GLsizei height, GLint border);
SGXL_API void glCopyTextureSubImage1D(GLuint texture, GLint level, GLint xoffset, GLint x, GLint y, GLsizei width);
SGXL_API void glCopyTextureSubImage2D(GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint x, GLint y, GLsizei width, GLsizei height);
SGXL_API void glCreateBuffers(GLsizei n, GLuint *buffers);
SGXL_API void glCreateFramebuffers(GLsizei n, GLuint *framebuffers);
SGXL_API GLuint glCreateProgram(void);
SGXL_API GLuint glCreateShader(GLenum shaderType);
SGXL_API void glCreateTextures(GLenum target, GLsizei n, GLuint *textures);
SGXL_API void glCullFace(GLenum mode);
SGXL_API void glDeleteBuffers(GLsizei n, const GLuint *gl_buffers);
SGXL_API void glDeleteFramebuffers(GLsizei n, const GLuint *framebuffers);
SGXL_API void glDeleteProgram(GLuint prog);
SGXL_API void glDeleteQueries(GLsizei n, const GLuint *ids);
SGXL_API void glDeleteRenderbuffers(GLsizei n, const GLuint *renderbuffers);
SGXL_API void glDeleteSamplers(GLsizei n, const GLuint *smp);
SGXL_API void glDeleteShader(GLuint shad);
SGXL_API void glDeleteTextures(GLsizei n, const GLuint *textures);
SGXL_API void glDeleteVertexArrays(GLsizei n, const GLuint *gl_arrays);
SGXL_API void glDepthFunc(GLenum func);
SGXL_API void glDepthMask(GLboolean flag);
SGXL_API void glDepthRange(GLdouble nearVal, GLdouble farVal);
SGXL_API void glDepthRangef(GLfloat nearVal, GLfloat farVal);
SGXL_API void glDepthRangex(GLfixed nearVal, GLfixed farVal);
SGXL_API void glDisable(GLenum cap);
SGXL_API void glDisableVertexAttribArray(GLuint index);
SGXL_API void glDrawArrays(GLenum mode, GLint first, GLsizei count);
SGXL_API void glDrawArraysInstanced(GLenum mode, GLint first, GLsizei count, GLsizei primcount);
SGXL_API void glDrawElements(GLenum mode, GLsizei count, GLenum type, const GLvoid *indices);
SGXL_API void glDrawElementsBaseVertex(GLenum mode, GLsizei count, GLenum type, const GLvoid *gl_indices, GLint baseVertex);
SGXL_API void glDrawElementsInstanced(GLenum mode, GLsizei count, GLenum type, const void *gl_indices, GLsizei primcount);
SGXL_API void glDrawRangeElements(GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices);
SGXL_API void glDrawRangeElementsBaseVertex(GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, void *indices, GLint basevertex);
SGXL_API void glEnable(GLenum cap);
SGXL_API void glEnableVertexAttribArray(GLuint index);
SGXL_API void glEndQuery(GLenum target);
SGXL_API void glFinish(void);
SGXL_API void glFlush(void);
SGXL_API void glFlushMappedBufferRange(GLenum target, GLintptr offset, GLsizeiptr length);
SGXL_API void glFlushMappedNamedBufferRange(GLuint buffer, GLintptr offset, GLsizeiptr length);
SGXL_API void glFramebufferRenderbuffer(GLenum target, GLenum attachment, GLenum renderbuffertarget, GLuint renderbuffer);
SGXL_API void glFramebufferTexture(GLenum target, GLenum attachment, GLuint texture, GLint level);
SGXL_API void glFramebufferTexture2D(GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level);
SGXL_API void glFramebufferTexture2DMultisample(GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level, GLsizei samples);
SGXL_API void glFramebufferTexture2DMultisampleEXT(GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level, GLsizei samples);
SGXL_API void glFrontFace(GLenum mode);
SGXL_API void glGenBuffers(GLsizei n, GLuint *buffers);
SGXL_API void glGenerateMipmap(GLenum target);
SGXL_API void glGenerateTextureMipmap(GLuint target);
SGXL_API void glGenFramebuffers(GLsizei n, GLuint *framebuffers);
SGXL_API void glGenQueries(GLsizei n, GLuint *ids);
SGXL_API void glGenRenderbuffers(GLsizei n, GLuint *renderbuffers);
SGXL_API void glGenSamplers(GLsizei n, GLuint *smps);
SGXL_API void glGenTextures(GLsizei n, GLuint *textures);
SGXL_API void glGenVertexArrays(GLsizei n, GLuint *res);
SGXL_API void glGetActiveAttrib(GLuint prog, GLuint index, GLsizei bufSize, GLsizei *length, GLint *size, GLenum *type, GLchar *name);
SGXL_API void glGetActiveUniform(GLuint prog, GLuint index, GLsizei bufSize, GLsizei *length, GLint *size, GLenum *type, GLchar *name);
SGXL_API void glGetAttachedShaders(GLuint prog, GLsizei maxCount, GLsizei *count, GLuint *shads);
SGXL_API GLint glGetAttribLocation(GLuint prog, const GLchar *name);
SGXL_API void glGetBooleanv(GLenum pname, GLboolean *params);
SGXL_API void glGetBufferParameteriv(GLenum target, GLenum pname, GLint *params);
SGXL_API void glGetBufferPointerv(GLenum target, GLenum pname, void **params);
SGXL_API void glGetBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, void *data);
SGXL_API void glGetDoublev(GLenum pname, GLdouble *data);
SGXL_API GLenum glGetError(void);
SGXL_API void glGetFloatv(GLenum pname, GLfloat *data);
SGXL_API void glGetFramebufferAttachmentParameteriv(GLenum target, GLenum attachment, GLenum pname, GLint *params);
SGXL_API void glGetRenderbufferParameteriv(GLenum target, GLenum pname, GLint *params);
SGXL_API void glGetIntegerv(GLenum pname, GLint *data);
SGXL_API void glGetNamedBufferParameteriv(GLuint buffer, GLenum pname, GLint *params);
SGXL_API void glGetNamedBufferSubData(GLuint buffer, GLintptr offset, GLsizeiptr size, void *data);
SGXL_API void glGetShaderPrecisionFormat(GLenum shaderType, GLenum precisionType,
	GLint *range, GLint *precision);
SGXL_API void glPushGroupMarkerEXT(GLsizei length, const GLchar *marker);
SGXL_API void glPopGroupMarkerEXT(void);
SGXL_API void glInsertEventMarkerEXT(GLsizei length, const GLchar *marker);
SGXL_API void glGetProgramBinary(GLuint program, GLsizei bufSize, GLsizei *length, GLenum *binaryFormat, void *binary);
SGXL_API void glGetProgramInfoLog(GLuint program, GLsizei maxLength, GLsizei *length, GLchar *infoLog);
SGXL_API void glGetProgramiv(GLuint program, GLenum pname, GLint *params);
SGXL_API void glGetQueryiv(GLenum target, GLenum pname, GLint *params);
SGXL_API void glGetQueryObjectiv(GLuint id, GLenum pname, GLint *params);
SGXL_API void glGetQueryObjectuiv(GLuint id, GLenum pname, GLuint *params);
SGXL_API void glGetShaderInfoLog(GLuint handle, GLsizei maxLength, GLsizei *length, GLchar *infoLog);
SGXL_API void glGetShaderiv(GLuint handle, GLenum pname, GLint *params);
SGXL_API void glGetShaderSource(GLuint handle, GLsizei bufSize, GLsizei *length, GLchar *source);
SGXL_API void glGetTexParameterfv(GLenum target, GLenum pname, GLfloat *params);
SGXL_API void glGetTexParameteriv(GLenum target, GLenum pname, GLint *params);
SGXL_API const GLubyte *glGetString(GLenum name);
SGXL_API const GLubyte *glGetStringi(GLenum name, GLuint index);
SGXL_API GLuint glGetUniformBlockIndex(GLuint prog, const GLchar *uniformBlockName);
SGXL_API GLint glGetUniformLocation(GLuint prog, const GLchar *name);
SGXL_API void glGetVertexAttribfv(GLuint index, GLenum pname, GLfloat *params);
SGXL_API void glGetVertexAttribiv(GLuint index, GLenum pname, GLint *params);
SGXL_API void glGetVertexAttribPointerv(GLuint index, GLenum pname, void **pointer);
SGXL_API void glHint(GLenum target, GLenum mode);
SGXL_API GLboolean glIsEnabled(GLenum cap);
SGXL_API GLboolean glIsFramebuffer(GLuint fb);
SGXL_API GLboolean glIsProgram(GLuint program);
SGXL_API GLboolean glIsQuery(GLuint id);
SGXL_API GLboolean glIsRenderbuffer(GLuint rb);
SGXL_API GLboolean glIsShader(GLuint shader);
SGXL_API GLboolean glIsTexture(GLuint texture);
SGXL_API void glLinkProgram(GLuint progr);
SGXL_API void *glMapBuffer(GLenum target, GLbitfield access);
SGXL_API void *glMapBufferRange(GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield access);
SGXL_API void *glMapNamedBuffer(GLuint buffer, GLenum access);
SGXL_API void *glMapNamedBufferRange(GLuint buffer, GLintptr offset, GLsizeiptr length, GLbitfield access);
SGXL_API void glMultiDrawArrays(GLenum mode, const GLint *first, const GLsizei *count, GLsizei drawcount);
SGXL_API void glMultiDrawElements(GLenum mode, const GLsizei *count, GLenum type, const GLvoid *const *indices, GLsizei drawcount);
SGXL_API void glNamedBufferData(GLuint buffer, GLsizei size, const void *data, GLenum usage);
SGXL_API void glNamedBufferSubData(GLuint buffer, GLintptr offset, GLsizeiptr size, const void *data);
SGXL_API void glNamedFramebufferRenderbuffer(GLuint framebuffer, GLenum attachment, GLenum renderbuffertarget, GLuint renderbuffer);
SGXL_API void glNamedFramebufferTexture(GLuint target, GLenum attachment, GLuint texture, GLint level);
SGXL_API void glNamedFramebufferTexture2D(GLuint target, GLenum attachment, GLenum textarget, GLuint texture, GLint level);
SGXL_API void glNamedRenderbufferStorage(GLuint target, GLenum internalformat, GLsizei width, GLsizei height);
SGXL_API void glPixelStorei(GLenum pname, GLint param);
SGXL_API void glPolygonOffset(GLfloat factor, GLfloat units);
SGXL_API void glPolygonOffsetx(GLfixed factor, GLfixed units);
SGXL_API void glProgramBinary(GLuint program, GLenum binaryFormat, const void *binary, GLsizei length);
SGXL_API void glProgramUniform1f(GLuint program, GLint location, GLfloat v0);
SGXL_API void glProgramUniform1fv(GLuint program, GLint location, GLsizei count, const GLfloat *value);
SGXL_API void glProgramUniform1i(GLuint program, GLint location, GLint v0);
SGXL_API void glProgramUniform1iv(GLuint program, GLint location, GLsizei count, const GLint *value);
SGXL_API void glProgramUniform2f(GLuint program, GLint location, GLfloat v0, GLfloat v1);
SGXL_API void glProgramUniform2fv(GLuint program, GLint location, GLsizei count, const GLfloat *value);
SGXL_API void glProgramUniform2i(GLuint program, GLint location, GLint v0, GLint v1);
SGXL_API void glProgramUniform2iv(GLuint program, GLint location, GLsizei count, const GLint *value);
SGXL_API void glProgramUniform3f(GLuint program, GLint location, GLfloat v0, GLfloat v1, GLfloat v2);
SGXL_API void glProgramUniform3fv(GLuint program, GLint location, GLsizei count, const GLfloat *value);
SGXL_API void glProgramUniform3i(GLuint program, GLint location, GLint v0, GLint v1, GLint v2);
SGXL_API void glProgramUniform3iv(GLuint program, GLint location, GLsizei count, const GLint *value);
SGXL_API void glProgramUniform4f(GLuint program, GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3);
SGXL_API void glProgramUniform4fv(GLuint program, GLint location, GLsizei count, const GLfloat *value);
SGXL_API void glProgramUniform4i(GLuint program, GLint location, GLint v0, GLint v1, GLint v2, GLint v3);
SGXL_API void glProgramUniform4iv(GLuint program, GLint location, GLsizei count, const GLint *value);
SGXL_API void glProgramUniformMatrix2fv(GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
SGXL_API void glProgramUniformMatrix3fv(GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
SGXL_API void glProgramUniformMatrix4fv(GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
SGXL_API void glReadBuffer(GLenum mode);
SGXL_API void glReadPixels(GLint x, GLint y, GLsizei width, GLsizei height, GLenum format, GLenum type, GLvoid *data);
SGXL_API void glReleaseShaderCompiler(void);
SGXL_API void glRenderbufferStorage(GLenum target, GLenum internalformat, GLsizei width, GLsizei height);
SGXL_API void glRenderbufferStorageMultisample(GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height);
SGXL_API void glRenderbufferStorageMultisampleEXT(GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height);
SGXL_API void glSamplerParameterf(GLuint sampler, GLenum pname, GLfloat param);
SGXL_API void glSamplerParameteri(GLuint target, GLenum pname, GLint param);
SGXL_API void glScissor(GLint x, GLint y, GLsizei width, GLsizei height);
SGXL_API void glShaderBinary(GLsizei count, const GLuint *handles, GLenum binaryFormat, const void *binary, GLsizei length);
SGXL_API void glShaderSource(GLuint handle, GLsizei count, const GLchar *const *string, const GLint *length);
SGXL_API void glStencilFunc(GLenum func, GLint ref, GLuint mask);
SGXL_API void glStencilFuncSeparate(GLenum face, GLenum func, GLint ref, GLuint mask);
SGXL_API void glStencilMask(GLuint mask);
SGXL_API void glStencilMaskSeparate(GLenum face, GLuint mask);
SGXL_API void glStencilOp(GLenum sfail, GLenum dpfail, GLenum dppass);
SGXL_API void glStencilOpSeparate(GLenum face, GLenum sfail, GLenum dpfail, GLenum dppass);
SGXL_API void glTexImage2D(GLenum target, GLint level, GLint internalFormat, GLsizei width, GLsizei height, GLint border, GLenum format, GLenum type, const GLvoid *data);
SGXL_API void glTexParameterf(GLenum target, GLenum pname, GLfloat param);
SGXL_API void glTexParameteri(GLenum target, GLenum pname, GLint param);
SGXL_API void glTexParameteriv(GLenum target, GLenum pname, GLint *param);
SGXL_API void glTexParameterx(GLenum target, GLenum pname, GLfixed param);
SGXL_API void glTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLenum type, const GLvoid *pixels);
SGXL_API void glTextureImage1D(GLuint texture, GLint level, GLint internalFormat, GLsizei width, GLint border, GLenum format, GLenum type, const GLvoid *data);
SGXL_API void glTextureImage2D(GLuint texture, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLint border, GLenum format, GLenum type, const GLvoid *pixels);
SGXL_API void glTextureParameterf(GLuint texture, GLenum pname, GLfloat param);
SGXL_API void glTextureParameteri(GLuint texture, GLenum pname, GLint param);
SGXL_API void glTextureParameteriv(GLuint texture, GLenum pname, GLint *param);
SGXL_API void glTextureParameterx(GLuint texture, GLenum pname, GLfixed param);
SGXL_API void glTextureSubImage1D(GLuint texture, GLint level, GLint xoffset, GLsizei width, GLenum format, GLenum type, const GLvoid *pixels);
SGXL_API void glTextureSubImage2D(GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLenum type, const GLvoid *pixels);
SGXL_API void glUniform1f(GLint location, GLfloat v0);
SGXL_API void glUniform1fv(GLint location, GLsizei count, const GLfloat *value);
SGXL_API void glUniform1i(GLint location, GLint v0);
SGXL_API void glUniform1iv(GLint location, GLsizei count, const GLint *value);
SGXL_API void glUniform2f(GLint location, GLfloat v0, GLfloat v1);
SGXL_API void glUniform2fv(GLint location, GLsizei count, const GLfloat *value);
SGXL_API void glUniform2i(GLint location, GLint v0, GLint v1);
SGXL_API void glUniform2iv(GLint location, GLsizei count, const GLint *value);
SGXL_API void glUniform3f(GLint location, GLfloat v0, GLfloat v1, GLfloat v2);
SGXL_API void glUniform3fv(GLint location, GLsizei count, const GLfloat *value);
SGXL_API void glUniform3i(GLint location, GLint v0, GLint v1, GLint v2);
SGXL_API void glUniform3iv(GLint location, GLsizei count, const GLint *value);
SGXL_API void glUniform4f(GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3);
SGXL_API void glUniform4fv(GLint location, GLsizei count, const GLfloat *value);
SGXL_API void glUniform4i(GLint location, GLint v0, GLint v1, GLint v2, GLint v3);
SGXL_API void glUniform4iv(GLint location, GLsizei count, const GLint *value);
SGXL_API void glUniformBlockBinding(GLuint prog, GLuint uniformBlockIndex, GLuint uniformBlockBinding);
SGXL_API void glUniformMatrix2fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
SGXL_API void glUniformMatrix3fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
SGXL_API void glUniformMatrix4fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
SGXL_API GLboolean glUnmapBuffer(GLenum target);
SGXL_API GLboolean glUnmapNamedBuffer(GLuint buffer);
SGXL_API void glUseProgram(GLuint program);
SGXL_API void glViewport(GLint x, GLint y, GLsizei width, GLsizei height);

#ifdef __cplusplus
}
#endif

#endif /* SGXL_GL2_H */
