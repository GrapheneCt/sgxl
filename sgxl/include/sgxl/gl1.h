/*
 * sgxl - graphics library for PS Vita with a VitaGL-compatible public API.
 *
 * Public C API. Entry point names/signatures and GL/EGL constant values are
 * compatible with VitaGL, so existing VitaGL game code can use this header unchanged.
 * Non-standard additions use the sgxl/SGXL_ prefixes.
 */

#ifndef SGXL_GL1_H
#define SGXL_GL1_H

#include "gl2.h"

/*
 * GL1 fixed-function additions: matrix stacks, immediate mode, lighting/material,
 * fog, texture environment, clip planes, display lists and the glu helpers.
 * gl1.h includes gl2.h: GL1 apps get the whole shared GL API from this header.
 */
#ifdef __cplusplus
extern "C" {
#endif

SGXL_API void glAlphaFunc(GLenum func, GLfloat ref);
SGXL_API void glAlphaFuncx(GLenum func, GLfixed ref);
SGXL_API void glBegin(GLenum mode);
SGXL_API void glBeginQuery(GLenum target, GLuint id);
SGXL_API void glCallList(GLuint list);
SGXL_API void glCallLists(GLsizei n, GLenum type, const void *lists);
SGXL_API void glClearColorx(GLclampx red, GLclampx green, GLclampx blue, GLclampx alpha);
SGXL_API void glClearDepthx(GLclampx depth);
SGXL_API void glClientActiveTexture(GLenum texture);
SGXL_API void glClipPlane(GLenum plane, const GLdouble *equation);
SGXL_API void glClipPlanef(GLenum plane, const GLfloat *equation);
SGXL_API void glClipPlanex(GLenum plane, const GLfixed *equation);
SGXL_API void glColor3f(GLfloat red, GLfloat green, GLfloat blue);
SGXL_API void glColor3fv(const GLfloat *v);
SGXL_API void glColor3ub(GLubyte red, GLubyte green, GLubyte blue);
SGXL_API void glColor3ubv(const GLubyte *v);
SGXL_API void glColor3us(GLushort red, GLushort green, GLushort blue);
SGXL_API void glColor3usv(const GLushort *c);
SGXL_API void glColor4f(GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha);
SGXL_API void glColor4fv(const GLfloat *v);
SGXL_API void glColor4ub(GLubyte red, GLubyte green, GLubyte blue, GLubyte alpha);
SGXL_API void glColor4ubv(const GLubyte *v);
SGXL_API void glColor4us(GLushort red, GLushort green, GLushort blue, GLushort alpha);
SGXL_API void glColor4usv(const GLushort *c);
SGXL_API void glColor4x(GLfixed red, GLfixed green, GLfixed blue, GLfixed alpha);
SGXL_API void glColorMask(GLboolean red, GLboolean green, GLboolean blue, GLboolean alpha);
SGXL_API void glColorMaterial(GLenum face, GLenum mode);
SGXL_API void glColorPointer(GLint size, GLenum type, GLsizei stride, const GLvoid *pointer);
SGXL_API void glColorTable(GLenum target, GLenum internalformat, GLsizei width, GLenum format, GLenum type, const GLvoid *data);
SGXL_API void glDeleteLists(GLuint list, GLsizei range);
SGXL_API void glDisableClientState(GLenum array);
SGXL_API void glEnableClientState(GLenum array);
SGXL_API void glEnd(void);
SGXL_API void glEndList(void);
SGXL_API void glFogf(GLenum pname, GLfloat param);
SGXL_API void glFogfv(GLenum pname, const GLfloat *params);
SGXL_API void glFogi(GLenum pname, const GLint param);
SGXL_API void glFogx(GLenum pname, GLfixed param);
SGXL_API void glFogxv(GLenum pname, const GLfixed *params);
SGXL_API void glFrustum(GLdouble left, GLdouble right, GLdouble bottom, GLdouble top, GLdouble nearVal, GLdouble farVal);
SGXL_API void glFrustumf(GLfloat left, GLfloat right, GLfloat bottom, GLfloat top, GLfloat nearVal, GLfloat farVal);
SGXL_API void glFrustumx(GLfixed left, GLfixed right, GLfixed bottom, GLfixed top, GLfixed nearVal, GLfixed farVal);
SGXL_API GLuint glGenLists(GLsizei range);
SGXL_API void glGetPointerv(GLenum pname, void **params);
SGXL_API void glGetTexEnviv(GLenum target, GLenum pname, GLint *params);
SGXL_API void glInterleavedArrays(GLenum format, GLsizei stride, const void *pointer);
SGXL_API void glLightfv(GLenum light, GLenum pname, const GLfloat *params);
SGXL_API void glLightModelfv(GLenum pname, const GLfloat *params);
SGXL_API void glLightModelxv(GLenum pname, const GLfixed *params);
SGXL_API void glLightxv(GLenum light, GLenum pname, const GLfixed *params);
SGXL_API void glLineWidth(GLfloat width);
SGXL_API void glLineWidthx(GLfixed width);
SGXL_API void glListBase(GLuint base);
SGXL_API void glLoadIdentity(void);
SGXL_API void glLoadMatrixd(const GLdouble *m);
SGXL_API void glLoadMatrixf(const GLfloat *m);
SGXL_API void glLoadMatrixx(const GLfixed *m);
SGXL_API void glLoadTransposeMatrixf(const GLfloat *m);
SGXL_API void glLoadTransposeMatrixx(const GLfixed *m);
SGXL_API void glMaterialf(GLenum face, GLenum pname, GLfloat param);
SGXL_API void glMaterialfv(GLenum face, GLenum pname, const GLfloat *params);
SGXL_API void glMateriali(GLenum face, GLenum pname, GLint param);
SGXL_API void glMaterialx(GLenum face, GLenum pname, const GLfixed param);
SGXL_API void glMaterialxv(GLenum face, GLenum pname, const GLfixed *params);
SGXL_API void glMatrixFrustum(GLenum matrixMode, GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f);
SGXL_API void glMatrixLoadd(GLenum mode, const GLdouble *matrix);
SGXL_API void glMatrixLoadf(GLenum mode, const GLfloat *matrix);
SGXL_API void glMatrixLoadIdentity(GLenum mode);
SGXL_API void glMatrixMode(GLenum mode);
SGXL_API void glMatrixMultd(GLenum mode, const GLdouble *matrix);
SGXL_API void glMatrixMultf(GLenum mode, const GLfloat *matrix);
SGXL_API void glMatrixOrtho(GLenum matrixMode, GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f);
SGXL_API void glMatrixPop(GLenum matrixMode);
SGXL_API void glMatrixPush(GLenum matrixMode);
SGXL_API void glMatrixRotated(GLenum matrixMode, GLdouble angle, GLdouble x, GLdouble y, GLdouble z);
SGXL_API void glMatrixRotatef(GLenum matrixMode, GLfloat angle, GLfloat x, GLfloat y, GLfloat z);
SGXL_API void glMatrixScaled(GLenum matrixMode, GLdouble x, GLdouble y, GLdouble z);
SGXL_API void glMatrixScalef(GLenum matrixMode, GLfloat x, GLfloat y, GLfloat z);
SGXL_API void glMatrixTranslated(GLenum matrixMode, GLdouble x, GLdouble y, GLdouble z);
SGXL_API void glMatrixTranslatef(GLenum matrixMode, GLfloat x, GLfloat y, GLfloat z);
SGXL_API void glMultiTexCoord2f(GLenum target, GLfloat s, GLfloat t);
SGXL_API void glMultiTexCoord2fv(GLenum target, GLfloat *f);
SGXL_API void glMultiTexCoord2i(GLenum target, GLint s, GLint t);
SGXL_API void glMultMatrixd(const GLdouble *m);
SGXL_API void glMultMatrixf(const GLfloat *m);
SGXL_API void glMultMatrixx(const GLfixed *m);
SGXL_API void glMultTransposeMatrixd(const GLdouble *m);
SGXL_API void glMultTransposeMatrixf(const GLfloat *m);
SGXL_API void glMultTransposeMatrixx(const GLfixed *m);
SGXL_API void glNewList(GLuint list, GLenum mode);
SGXL_API void glNormal3f(GLfloat x, GLfloat y, GLfloat z);
SGXL_API void glNormal3fv(const GLfloat *v);
SGXL_API void glNormal3s(GLshort x, GLshort y, GLshort z);
SGXL_API void glNormal3x(GLfixed x, GLfixed y, GLfixed z);
SGXL_API void glNormalPointer(GLenum type, GLsizei stride, const void *pointer);
SGXL_API void glOrtho(GLdouble left, GLdouble right, GLdouble bottom, GLdouble top, GLdouble nearVal, GLdouble farVal);
SGXL_API void glOrthof(GLfloat left, GLfloat right, GLfloat bottom, GLfloat top, GLfloat nearVal, GLfloat farVal);
SGXL_API void glOrthox(GLfixed left, GLfixed right, GLfixed bottom, GLfixed top, GLfixed nearVal, GLfixed farVal);
SGXL_API void glPointSize(GLfloat size);
SGXL_API void glPointSizex(GLfixed size);
SGXL_API void glPolygonMode(GLenum face, GLenum mode);
SGXL_API void glPopAttrib(void);
SGXL_API void glPopGroupMarker(void);
SGXL_API void glPopMatrix(void);
SGXL_API void glPushAttrib(GLbitfield mask);
SGXL_API void glPushGroupMarker(GLsizei length, const GLchar *marker);
SGXL_API void glPushMatrix(void);
SGXL_API void glRectf(GLfloat x1, GLfloat y1, GLfloat x2, GLfloat y2);
SGXL_API void glRecti(GLint x1, GLint y1, GLint x2, GLint y2);
SGXL_API void glRotated(GLdouble angle, GLdouble x, GLdouble y, GLdouble z);
SGXL_API void glRotatef(GLfloat angle, GLfloat x, GLfloat y, GLfloat z);
SGXL_API void glRotatex(GLfixed angle, GLfixed x, GLfixed y, GLfixed z);
SGXL_API void glScaled(GLdouble x, GLdouble y, GLdouble z);
SGXL_API void glScalef(GLfloat x, GLfloat y, GLfloat z);
SGXL_API void glScalex(GLfixed x, GLfixed y, GLfixed z);
SGXL_API void glShadeModel(GLenum mode);
SGXL_API void glTexCoord2f(GLfloat s, GLfloat t);
SGXL_API void glTexCoord2fv(GLfloat *f);
SGXL_API void glTexCoord2i(GLint s, GLint t);
SGXL_API void glTexCoord2iv(const GLint *v);
SGXL_API void glTexCoord2s(GLshort s, GLshort t);
SGXL_API void glTexCoordPointer(GLint size, GLenum type, GLsizei stride, const GLvoid *pointer);
SGXL_API void glTexEnvf(GLenum target, GLenum pname, GLfloat param);
SGXL_API void glTexEnvfv(GLenum target, GLenum pname, GLfloat *param);
SGXL_API void glTexEnvi(GLenum target, GLenum pname, GLint param);
SGXL_API void glTexEnvx(GLenum target, GLenum pname, GLfixed param);
SGXL_API void glTexEnvxv(GLenum target, GLenum pname, GLfixed *param);
SGXL_API void glTexImage1D(GLenum target, GLint level, GLint internalFormat, GLsizei width, GLint border, GLenum format, GLenum type, const GLvoid *data);
SGXL_API void glTexSubImage1D(GLenum target, GLint level, GLint xoffset, GLsizei width, GLenum format, GLenum type, const GLvoid *pixels);
SGXL_API void glTranslated(GLdouble x, GLdouble y, GLdouble z);
SGXL_API void glTranslatef(GLfloat x, GLfloat y, GLfloat z);
SGXL_API void glTranslatex(GLfixed x, GLfixed y, GLfixed z);
SGXL_API void glVertex2d(GLdouble x, GLdouble y);
SGXL_API void glVertex2f(GLfloat x, GLfloat y);
SGXL_API void glVertex2i(GLint x, GLint y);
SGXL_API void glVertex2dv(const GLdouble *v);
SGXL_API void glVertex2fv(const GLfloat *v);
SGXL_API void glVertex3d(GLdouble x, GLdouble y, GLdouble z);
SGXL_API void glVertex3f(GLfloat x, GLfloat y, GLfloat z);
SGXL_API void glVertex3i(GLint x, GLint y, GLint z);
SGXL_API void glVertex3dv(const GLdouble *v);
SGXL_API void glVertex3fv(const GLfloat *v);
SGXL_API void glVertexAttrib1f(GLuint index, GLfloat v0);
SGXL_API void glVertexAttrib1fv(GLuint index, const GLfloat *v);
SGXL_API void glVertexAttrib2f(GLuint index, GLfloat v0, GLfloat v1);
SGXL_API void glVertexAttrib2fv(GLuint index, const GLfloat *v);
SGXL_API void glVertexAttrib3f(GLuint index, GLfloat v0, GLfloat v1, GLfloat v2);
SGXL_API void glVertexAttrib3fv(GLuint index, const GLfloat *v);
SGXL_API void glVertexAttrib4f(GLuint index, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3);
SGXL_API void glVertexAttrib4fv(GLuint index, const GLfloat *v);
SGXL_API void glVertexAttribDivisor(GLuint index, GLuint divisor);
SGXL_API void glVertexAttribPointer(GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, const void *pointer);
SGXL_API void glVertexPointer(GLint size, GLenum type, GLsizei stride, const GLvoid *pointer);
SGXL_API void gluBuild2DMipmaps(GLenum target, GLint internalFormat, GLsizei width, GLsizei height, GLenum format, GLenum type, const void *data);
SGXL_API void gluLookAt(GLdouble eyeX, GLdouble eyeY, GLdouble eyeZ, GLdouble centerX, GLdouble centerY, GLdouble centerZ, GLdouble upX, GLdouble upY, GLdouble upZ);
SGXL_API void gluPerspective(GLdouble fovy, GLdouble aspect, GLdouble zNear, GLdouble zFar);
SGXL_API GLint gluScaleImage(GLenum format, GLsizei wIn, GLsizei hIn, GLenum typeIn, const void * dataIn, GLsizei wOut, GLsizei hOut, GLenum typeOut, void* dataOut);

#ifdef __cplusplus
}
#endif

#endif /* SGXL_GL1_H */
