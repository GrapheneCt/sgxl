// Honest minimal EGL facade binding: all objects map onto the single sgxl Library
// display/context. There is no second GPU init path: eglInitialize() starts the library
// only when it is not already running (so vglInit + EGL can be mixed), eglTerminate()
// stops it only when the facade ref-count drops to zero AND it started the library here.
#include "core/egl_facade.h"
#include "core/library.h"
#include "api/api_dispatch.h"
#include "sgxl/types.h"
#include "sgxl/egl.h"
#include "sgxl/gl1.h"
#include "sgxl/gl2.h"

#include <string.h>
#include <rtc.h>

namespace sgxl {

namespace {

EglFacade g_eglFacade;
uint32_t g_eglFacadeReady = 0;
uint32_t g_eglStartedLibrary = 0;

EGLBoolean eglLibraryInitialize(void *)
{
	Library &library = Library::get();
	if (library.isInitialized())
	{
		return EGL_TRUE;
	}
	if (!library.initialize(0))
	{
		return EGL_FALSE;
	}
	g_eglStartedLibrary = 1;
	return EGL_TRUE;
}

void eglLibraryTerminate(void *)
{
	if (g_eglStartedLibrary != 0 && Library::get().isInitialized())
	{
		Library::get().terminate();
	}
	g_eglStartedLibrary = 0;
}

EGLBoolean eglLibraryIsInitialized(void *)
{
	return Library::get().isInitialized() ? EGL_TRUE : EGL_FALSE;
}

EGLBoolean eglLibraryPresent(void *)
{
	Library::get().present();
	return EGL_TRUE;
}

void *eglLibraryProcAddress(void *, const char *name)
{
	return sgxl::api::getProcAddress(name);
}

// Pbuffer support: an EGL pbuffer is mapped to a lazily created offscreen framebuffer with an
// RGBA8 colour texture. The pbuffer contents stay on the GPU and are read back with glReadPixels;
// eglSwapBuffers on a pbuffer is a no-op. The registry is keyed by the EGL surface handle.
namespace {

struct PbufferRecord
{
	EGLSurface m_handle;
	GLuint m_framebuffer;
	GLuint m_texture;
	EGLint m_width;
	EGLint m_height;
	uint32_t m_valid;
};

PbufferRecord g_pbuffers[8];
EGLSurface g_boundSurface = EGL_NO_SURFACE;

PbufferRecord *findPbuffer(EGLSurface surface)
{
	for (uint32_t i = 0; i < 8u; i++)
	{
		if (g_pbuffers[i].m_valid != 0u && g_pbuffers[i].m_handle == surface)
		{
			return &g_pbuffers[i];
		}
	}
	return 0;
}

PbufferRecord *createPbuffer(EGLSurface surface, EGLint width, EGLint height)
{
	PbufferRecord *record = 0;
	for (uint32_t i = 0; i < 8u; i++)
	{
		if (g_pbuffers[i].m_valid == 0u)
		{
			record = &g_pbuffers[i];
			break;
		}
	}
	if (record == 0)
	{
		return 0;
	}
	GLuint texture = 0;
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindTexture(GL_TEXTURE_2D, 0);
	GLuint framebuffer = 0;
	glGenFramebuffers(1, &framebuffer);
	glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
	const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if (texture == 0 || framebuffer == 0 || status != GL_FRAMEBUFFER_COMPLETE)
	{
		if (framebuffer != 0) { glDeleteFramebuffers(1, &framebuffer); }
		if (texture != 0) { glDeleteTextures(1, &texture); }
		return 0;
	}
	record->m_handle = surface;
	record->m_framebuffer = framebuffer;
	record->m_texture = texture;
	record->m_width = width;
	record->m_height = height;
	record->m_valid = 1;
	return record;
}

void eglBindDrawSurface(void *, EGLSurface surface, EGLint width, EGLint height,
	uint32_t isPbuffer)
{
	if (isPbuffer != 0u)
	{
		PbufferRecord *record = findPbuffer(surface);
		if (record == 0)
		{
			record = createPbuffer(surface, width, height);
		}
		if (record != 0)
		{
			glBindFramebuffer(GL_FRAMEBUFFER, record->m_framebuffer);
			glViewport(0, 0, record->m_width, record->m_height);
			g_boundSurface = surface;
			return;
		}
	}
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glViewport(0, 0, width, height);
	g_boundSurface = surface;
}

void eglDestroyDrawSurface(void *, EGLSurface surface, uint32_t isPbuffer)
{
	if (isPbuffer == 0u)
	{
		return;
	}
	PbufferRecord *record = findPbuffer(surface);
	if (record == 0)
	{
		return;
	}
	if (g_boundSurface == surface)
	{
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		g_boundSurface = EGL_NO_SURFACE;
	}
	if (record->m_framebuffer != 0) { glDeleteFramebuffers(1, &record->m_framebuffer); }
	if (record->m_texture != 0) { glDeleteTextures(1, &record->m_texture); }
	memset(record, 0, sizeof(*record));
}

} // namespace

EglFacade *eglFacade()
{
	if (g_eglFacadeReady == 0)
	{
		EglFacadeCallbacks callbacks;
		memset(&callbacks, 0, sizeof(callbacks));
		callbacks.m_userData = 0;
		callbacks.m_libraryInitialize = &eglLibraryInitialize;
		callbacks.m_libraryTerminate = &eglLibraryTerminate;
		callbacks.m_libraryIsInitialized = &eglLibraryIsInitialized;
		callbacks.m_present = &eglLibraryPresent;
		callbacks.m_getProcAddress = &eglLibraryProcAddress;
		callbacks.m_bindDrawSurface = &eglBindDrawSurface;
		callbacks.m_destroySurface = &eglDestroyDrawSurface;

		EglFacadeConfig config;
		config.m_displayWidth = 960;
		config.m_displayHeight = 544;
		eglFacadeInitialize(&g_eglFacade, config, callbacks);
		g_eglFacadeReady = 1;
	}
	return &g_eglFacade;
}

} // namespace

} // namespace sgxl

extern "C" {

EGLBoolean eglBindAPI(EGLenum api)
{
	return sgxl::eglFacadeBindAPI(sgxl::eglFacade(), api);
}

EGLBoolean eglChooseConfig(EGLDisplay dpy, const EGLint *attrib_list,
	EGLConfig *configs, EGLint config_size, EGLint *num_config)
{
	return sgxl::eglFacadeChooseConfig(sgxl::eglFacade(), dpy, attrib_list, configs,
		config_size, num_config);
}

EGLContext eglCreateContext(EGLDisplay dpy, EGLConfig config, EGLContext share_context,
	const EGLint *attrib_list)
{
	return sgxl::eglFacadeCreateContext(sgxl::eglFacade(), dpy, config, share_context,
		attrib_list);
}

EGLSurface eglCreateWindowSurface(EGLDisplay dpy, EGLConfig config, void *win,
	const EGLint *attrib_list)
{
	return sgxl::eglFacadeCreateWindowSurface(sgxl::eglFacade(), dpy, config, win,
		attrib_list);
}

EGLSurface eglCreatePbufferSurface(EGLDisplay dpy, EGLConfig config,
	const EGLint *attrib_list)
{
	return sgxl::eglFacadeCreatePbufferSurface(sgxl::eglFacade(), dpy, config,
		attrib_list);
}

EGLBoolean eglDestroyContext(EGLDisplay dpy, EGLContext ctx)
{
	return sgxl::eglFacadeDestroyContext(sgxl::eglFacade(), dpy, ctx);
}

EGLBoolean eglDestroySurface(EGLDisplay dpy, EGLSurface surface)
{
	return sgxl::eglFacadeDestroySurface(sgxl::eglFacade(), dpy, surface);
}

EGLBoolean eglGetConfigAttrib(EGLDisplay display, EGLConfig config, EGLint attribute,
	EGLint *value)
{
	return sgxl::eglFacadeGetConfigAttrib(sgxl::eglFacade(), display, config, attribute,
		value);
}

EGLBoolean eglGetConfigs(EGLDisplay display, EGLConfig *configs, EGLint config_size,
	EGLint *num_config)
{
	return sgxl::eglFacadeGetConfigs(sgxl::eglFacade(), display, configs, config_size,
		num_config);
}

EGLContext eglGetCurrentContext(void)
{
	return sgxl::eglFacadeGetCurrentContext(sgxl::eglFacade());
}

EGLDisplay eglGetCurrentDisplay(void)
{
	return sgxl::eglFacadeGetCurrentDisplay(sgxl::eglFacade());
}

EGLSurface eglGetCurrentSurface(EGLint readdraw)
{
	return sgxl::eglFacadeGetCurrentSurface(sgxl::eglFacade(), readdraw);
}

EGLDisplay eglGetDisplay(NativeDisplayType native_display)
{
	return sgxl::eglFacadeGetDisplay(sgxl::eglFacade(), native_display);
}

EGLint eglGetError(void)
{
	return sgxl::eglFacadeGetError(sgxl::eglFacade());
}

void (*eglGetProcAddress(char const *procname))(void)
{
	void *address = sgxl::eglFacadeGetProcAddress(sgxl::eglFacade(), procname);
	return (void (*)(void))address;
}

EGLuint64 eglGetSystemTimeFrequencyNV(void)
{
	return (EGLuint64)sceRtcGetTickResolution();
}

EGLuint64 eglGetSystemTimeNV(void)
{
	SceRtcTick tick;
	memset(&tick, 0, sizeof(tick));
	if (sceRtcGetCurrentTick(&tick) < 0)
	{
		return 0;
	}
	return (EGLuint64)tick.tick;
}

EGLBoolean eglInitialize(EGLDisplay dpy, EGLint *major, EGLint *minor)
{
	return sgxl::eglFacadeInitializeDisplay(sgxl::eglFacade(), dpy, major, minor);
}

EGLBoolean eglMakeCurrent(EGLDisplay dpy, EGLSurface draw, EGLSurface read,
	EGLContext ctx)
{
	return sgxl::eglFacadeMakeCurrent(sgxl::eglFacade(), dpy, draw, read, ctx);
}

EGLenum eglQueryAPI(void)
{
	return sgxl::eglFacadeQueryAPI(sgxl::eglFacade());
}

EGLBoolean eglQueryContext(EGLDisplay dpy, EGLContext ctx, EGLint attribute,
	EGLint *value)
{
	return sgxl::eglFacadeQueryContext(sgxl::eglFacade(), dpy, ctx, attribute, value);
}

EGLBoolean eglQuerySurface(EGLDisplay dpy, EGLSurface eglSurface, EGLint attribute,
	EGLint *value)
{
	return sgxl::eglFacadeQuerySurface(sgxl::eglFacade(), dpy, eglSurface, attribute,
		value);
}

const char *eglQueryString(EGLDisplay display, EGLint name)
{
	return sgxl::eglFacadeQueryString(sgxl::eglFacade(), display, name);
}

EGLBoolean eglSwapInterval(EGLDisplay display, EGLint interval)
{
	return sgxl::eglFacadeSwapInterval(sgxl::eglFacade(), display, interval);
}

EGLBoolean eglSwapBuffers(EGLDisplay display, EGLSurface surface)
{
	return sgxl::eglFacadeSwapBuffers(sgxl::eglFacade(), display, surface);
}

EGLBoolean eglTerminate(EGLDisplay dpy)
{
	return sgxl::eglFacadeTerminateDisplay(sgxl::eglFacade(), dpy);
}

} // extern "C"
