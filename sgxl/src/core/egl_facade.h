#ifndef SGXL_CORE_EGL_FACADE_H
#define SGXL_CORE_EGL_FACADE_H

#include "sgxl/egl.h"
#include "utils/common_types.h"

// Honest minimal EGL 1.4 facade (host-testable core).
//
// There is exactly ONE GPU/display owner: the sgxl Library. The EGL layer is a facade
// that maps EGL objects onto the library's single implicit display/context and never
// initializes the GPU itself (initialization/termination/present/getProcAddress are
// injected callbacks). This module contains the pure handle/config/error logic and is
// covered by host tests on a PC (tests/host/frontend_egl_test.cpp); src/api/egl_impl.cpp
// is the thin binding to the real library.
//
// Supported surfaces: one window surface (the display) and offscreen pbuffer surfaces (mapped by
// the binding onto lazily created RGBA8 framebuffers; contents are read back with glReadPixels and
// eglSwapBuffers on a pbuffer is a no-op). Unsupported by design (honest failures, documented):
// multiple displays, MSAA and depth/stencil configs, texture surfaces, EGL_KHR_* extensions.

namespace sgxl {

struct EglFacadeCallbacks
{
	void *m_userData;
	// Idempotent library start/stop: returns false if the GPU/library cannot start.
	EGLBoolean (*m_libraryInitialize)(void *userData);
	void (*m_libraryTerminate)(void *userData);
	EGLBoolean (*m_libraryIsInitialized)(void *userData);
	// Presents exactly once (Library::present / vglSwapBuffers), returns success.
	EGLBoolean (*m_present)(void *userData);
	// GL/GLES entry point lookup (vglGetProcAddress); null result = not implemented.
	void *(*m_getProcAddress)(void *userData, const char *name);
	// Called by eglMakeCurrent when the draw surface changes: the implementation binds the
	// surface as the default framebuffer (window = display, pbuffer = offscreen FBO).
	void (*m_bindDrawSurface)(void *userData, EGLSurface surface, EGLint width, EGLint height,
		uint32_t isPbuffer);
	// Called when a surface is destroyed so the implementation can free pbuffer FBOs.
	void (*m_destroySurface)(void *userData, EGLSurface surface, uint32_t isPbuffer);
};

struct EglFacadeConfig
{
	EGLint m_displayWidth;
	EGLint m_displayHeight;
};

struct EglSurfaceRecord
{
	EGLSurface m_handle;
	EGLConfig m_config;
	EGLint m_width;
	EGLint m_height;
	uint32_t m_valid;
	uint32_t m_isPbuffer;
};

struct EglContextRecord
{
	EGLContext m_handle;
	uint32_t m_valid;
};

static const uint32_t kEglMaxSurfaces = 4u;
static const uint32_t kEglMaxContexts = 4u;
static const uint32_t kEglMaxConfigs = 1u;

struct EglFacade
{
	EglFacadeCallbacks m_callbacks;
	EglFacadeConfig m_config;
	EGLDisplay m_display;
	uint32_t m_initialized;
	uint32_t m_refCount;
	EGLint m_swapInterval;
	EGLenum m_boundApi;
	EGLint m_error;
	EGLSurface m_currentDraw;
	// Read surface of the current context (may differ from the draw surface); set by
	// eglMakeCurrent and reported by eglGetCurrentSurface(EGL_READ).
	EGLSurface m_currentRead;
	EGLContext m_currentContext;
	EglSurfaceRecord m_surfaces[kEglMaxSurfaces];
	EglContextRecord m_contexts[kEglMaxContexts];
	uint32_t m_surfaceCount;
	uint32_t m_contextCount;
	uint32_t m_nextHandle;
};

void eglFacadeInitialize(EglFacade *facade, const EglFacadeConfig &config,
	const EglFacadeCallbacks &callbacks);
void eglFacadeReset(EglFacade *facade);

EGLDisplay eglFacadeGetDisplay(EglFacade *facade, NativeDisplayType nativeDisplay);
EGLBoolean eglFacadeInitializeDisplay(EglFacade *facade, EGLDisplay display,
	EGLint *major, EGLint *minor);
EGLBoolean eglFacadeTerminateDisplay(EglFacade *facade, EGLDisplay display);
EGLint eglFacadeGetError(EglFacade *facade);
const char *eglFacadeQueryString(EglFacade *facade, EGLDisplay display, EGLint name);
EGLBoolean eglFacadeChooseConfig(EglFacade *facade, EGLDisplay display,
	const EGLint *attribList, EGLConfig *configs, EGLint configSize, EGLint *numConfig);
EGLBoolean eglFacadeGetConfigs(EglFacade *facade, EGLDisplay display,
	EGLConfig *configs, EGLint configSize, EGLint *numConfig);
EGLBoolean eglFacadeGetConfigAttrib(EglFacade *facade, EGLDisplay display,
	EGLConfig config, EGLint attribute, EGLint *value);
EGLSurface eglFacadeCreateWindowSurface(EglFacade *facade, EGLDisplay display,
	EGLConfig config, void *win, const EGLint *attribList);
EGLSurface eglFacadeCreatePbufferSurface(EglFacade *facade, EGLDisplay display,
	EGLConfig config, const EGLint *attribList);
EGLBoolean eglFacadeDestroySurface(EglFacade *facade, EGLDisplay display,
	EGLSurface surface);
EGLContext eglFacadeCreateContext(EglFacade *facade, EGLDisplay display,
	EGLConfig config, EGLContext shareContext, const EGLint *attribList);
EGLBoolean eglFacadeDestroyContext(EglFacade *facade, EGLDisplay display,
	EGLContext context);
EGLBoolean eglFacadeMakeCurrent(EglFacade *facade, EGLDisplay display,
	EGLSurface draw, EGLSurface read, EGLContext context);
EGLBoolean eglFacadeSwapBuffers(EglFacade *facade, EGLDisplay display, EGLSurface surface);
EGLBoolean eglFacadeSwapInterval(EglFacade *facade, EGLDisplay display, EGLint interval);
EGLBoolean eglFacadeBindAPI(EglFacade *facade, EGLenum api);
EGLenum eglFacadeQueryAPI(EglFacade *facade);
EGLBoolean eglFacadeQueryContext(EglFacade *facade, EGLDisplay display,
	EGLContext context, EGLint attribute, EGLint *value);
EGLBoolean eglFacadeQuerySurface(EglFacade *facade, EGLDisplay display,
	EGLSurface surface, EGLint attribute, EGLint *value);
EGLContext eglFacadeGetCurrentContext(EglFacade *facade);
EGLDisplay eglFacadeGetCurrentDisplay(EglFacade *facade);
// readdraw is EGL_DRAW or EGL_READ; any other value returns EGL_NO_SURFACE (EGL 1.4).
EGLSurface eglFacadeGetCurrentSurface(EglFacade *facade, EGLint readdraw);
void *eglFacadeGetProcAddress(EglFacade *facade, const char *name);

// Shared synthetic config id (single 960x544 A8B8G8R8 window config).
static const EGLint kEglConfigId = 1;

} // namespace sgxl

#endif // SGXL_CORE_EGL_FACADE_H
