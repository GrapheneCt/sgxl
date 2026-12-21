#include "core/egl_facade.h"

#include <string.h>

namespace sgxl {

namespace {

const EGLint kg_eglVersionMajor = 1;
const EGLint kg_eglVersionMinor = 4;
const EGLint kg_colorBits = 8;
// One synthetic 32-bit RGBA config that supports both window and pbuffer surfaces.
const EGLint kg_supportedSurfaceType = EGL_WINDOW_BIT | EGL_PBUFFER_BIT;
const EGLint kg_renderableType = EGL_OPENGL_ES2_BIT;
// The sgxl default framebuffer carries an S8D24 depth/stencil surface; advertise it so typical
// VitaGL app attribute lists (DEPTH_SIZE 16/24, STENCIL_SIZE 8) select a config.
const EGLint kg_depthBits = 24;
const EGLint kg_stencilBits = 8;

EGLDisplay displayHandle()
{
	return (EGLDisplay)(uintptr_t)0xE61D15u;
}

EGLConfig configHandle()
{
	return (EGLConfig)(uintptr_t)kEglConfigId;
}

EGLSurface surfaceHandle(uint32_t index)
{
	return (EGLSurface)(uintptr_t)(0x1000u + index * 0x10u);
}

EGLContext contextHandle(uint32_t index)
{
	return (EGLContext)(uintptr_t)(0x2000u + index * 0x10u);
}

void setError(EglFacade *facade, EGLint error)
{
	if (facade != 0)
	{
		facade->m_error = error;
	}
}

bool displayIsValid(const EglFacade *facade, EGLDisplay display)
{
	return facade != 0 && display == displayHandle();
}

EglSurfaceRecord *findSurface(EglFacade *facade, EGLSurface surface)
{
	for (uint32_t i = 0; i < kEglMaxSurfaces; i++)
	{
		if (facade->m_surfaces[i].m_valid != 0
			&& facade->m_surfaces[i].m_handle == surface)
		{
			return &facade->m_surfaces[i];
		}
	}
	return 0;
}

EglContextRecord *findContext(EglFacade *facade, EGLContext context)
{
	for (uint32_t i = 0; i < kEglMaxContexts; i++)
	{
		if (facade->m_contexts[i].m_valid != 0
			&& facade->m_contexts[i].m_handle == context)
		{
			return &facade->m_contexts[i];
		}
	}
	return 0;
}

// Matches VitaGL: eglChooseConfig ignores the attribute list entirely and always
// returns its single config (count 1). Unknown attributes and EGL_SAMPLES>0 must not fail
// the call, otherwise typical engine startup code (asking for 4x MSAA or vendor
// attributes) cannot obtain a config at all.
EGLBoolean chooseConfigInternal(EglFacade *facade, const EGLint *attribList)
{
	(void)facade;
	(void)attribList;
	return EGL_TRUE;
}

} // namespace

void eglFacadeInitialize(EglFacade *facade, const EglFacadeConfig &config,
	const EglFacadeCallbacks &callbacks)
{
	if (facade == 0)
	{
		return;
	}
	memset(facade, 0, sizeof(*facade));
	facade->m_callbacks = callbacks;
	facade->m_config = config;
	facade->m_display = displayHandle();
	facade->m_swapInterval = 1;
	facade->m_boundApi = EGL_OPENGL_ES_API;
	facade->m_error = EGL_SUCCESS;
}

void eglFacadeReset(EglFacade *facade)
{
	if (facade == 0)
	{
		return;
	}
	memset(facade, 0, sizeof(*facade));
}

EGLDisplay eglFacadeGetDisplay(EglFacade *facade, NativeDisplayType nativeDisplay)
{
	if (facade == 0)
	{
		return EGL_NO_DISPLAY;
	}
	if (nativeDisplay != EGL_DEFAULT_DISPLAY)
	{
		setError(facade, EGL_BAD_PARAMETER);
		return EGL_NO_DISPLAY;
	}
	return facade->m_display;
}

EGLBoolean eglFacadeInitializeDisplay(EglFacade *facade, EGLDisplay display,
	EGLint *major, EGLint *minor)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		if (facade->m_callbacks.m_libraryInitialize == 0
			|| !facade->m_callbacks.m_libraryInitialize(facade->m_callbacks.m_userData))
		{
			setError(facade, EGL_NOT_INITIALIZED);
			return EGL_FALSE;
		}
		facade->m_initialized = 1;
		facade->m_refCount = 1;
	}
	else
	{
		facade->m_refCount++;
	}
	if (major != 0)
	{
		*major = kg_eglVersionMajor;
	}
	if (minor != 0)
	{
		*minor = kg_eglVersionMinor;
	}
	return EGL_TRUE;
}

EGLBoolean eglFacadeTerminateDisplay(EglFacade *facade, EGLDisplay display)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	if (facade->m_refCount > 1)
	{
		facade->m_refCount--;
		return EGL_TRUE;
	}
	facade->m_currentDraw = EGL_NO_SURFACE;
	facade->m_currentRead = EGL_NO_SURFACE;
	facade->m_currentContext = EGL_NO_CONTEXT;
	facade->m_surfaceCount = 0;
	facade->m_contextCount = 0;
	memset(facade->m_surfaces, 0, sizeof(facade->m_surfaces));
	memset(facade->m_contexts, 0, sizeof(facade->m_contexts));
	facade->m_initialized = 0;
	facade->m_refCount = 0;
	if (facade->m_callbacks.m_libraryTerminate != 0)
	{
		facade->m_callbacks.m_libraryTerminate(facade->m_callbacks.m_userData);
	}
	return EGL_TRUE;
}

EGLint eglFacadeGetError(EglFacade *facade)
{
	if (facade == 0)
	{
		return EGL_SUCCESS;
	}
	const EGLint error = facade->m_error;
	facade->m_error = EGL_SUCCESS;
	return error;
}

const char *eglFacadeQueryString(EglFacade *facade, EGLDisplay display, EGLint name)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return 0;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return 0;
	}
	switch (name)
	{
	case EGL_VERSION:
		return "1.4 sgxl";
	case EGL_VENDOR:
		return "sgxl";
	case EGL_EXTENSIONS:
		// Honest extension list: only what is actually implemented (NV system time).
		return "EGL_NV_system_time";
	case EGL_CLIENT_APIS:
		return "OpenGL_ES";
	default:
		setError(facade, EGL_BAD_PARAMETER);
		return 0;
	}
}

EGLBoolean eglFacadeChooseConfig(EglFacade *facade, EGLDisplay display,
	const EGLint *attribList, EGLConfig *configs, EGLint configSize, EGLint *numConfig)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	if (numConfig == 0 || configSize < 0)
	{
		setError(facade, EGL_BAD_PARAMETER);
		return EGL_FALSE;
	}
	const EGLBoolean matches = chooseConfigInternal(facade, attribList);
	*numConfig = matches == EGL_TRUE ? 1 : 0;
	if (matches == EGL_TRUE && configs != 0 && configSize > 0)
	{
		configs[0] = configHandle();
	}
	return EGL_TRUE;
}

EGLBoolean eglFacadeGetConfigs(EglFacade *facade, EGLDisplay display, EGLConfig *configs,
	EGLint configSize, EGLint *numConfig)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	if (numConfig == 0 || configSize < 0)
	{
		setError(facade, EGL_BAD_PARAMETER);
		return EGL_FALSE;
	}
	*numConfig = 1;
	if (configs != 0 && configSize > 0)
	{
		configs[0] = configHandle();
	}
	return EGL_TRUE;
}

EGLBoolean eglFacadeGetConfigAttrib(EglFacade *facade, EGLDisplay display,
	EGLConfig config, EGLint attribute, EGLint *value)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	if (config != configHandle() || value == 0)
	{
		setError(facade, EGL_BAD_CONFIG);
		return EGL_FALSE;
	}
	switch (attribute)
	{
	case EGL_CONFIG_ID:
		*value = kEglConfigId;
		return EGL_TRUE;
	case EGL_SURFACE_TYPE:
		*value = kg_supportedSurfaceType;
		return EGL_TRUE;
	case EGL_RENDERABLE_TYPE:
		*value = kg_renderableType;
		return EGL_TRUE;
	case EGL_BUFFER_SIZE:
		*value = 32;
		return EGL_TRUE;
	case EGL_RED_SIZE:
	case EGL_GREEN_SIZE:
	case EGL_BLUE_SIZE:
	case EGL_ALPHA_SIZE:
		*value = kg_colorBits;
		return EGL_TRUE;
	case EGL_DEPTH_SIZE:
		*value = kg_depthBits;
		return EGL_TRUE;
	case EGL_STENCIL_SIZE:
		*value = kg_stencilBits;
		return EGL_TRUE;
	case EGL_SAMPLES:
	case EGL_SAMPLE_BUFFERS:
	case EGL_LEVEL:
	case EGL_LUMINANCE_SIZE:
		*value = 0;
		return EGL_TRUE;
	case EGL_TRANSPARENT_TYPE:
		*value = EGL_NONE;
		return EGL_TRUE;
	case EGL_CONFIG_CAVEAT:
	case EGL_NATIVE_RENDERABLE:
		*value = 0;
		return EGL_TRUE;
	case EGL_MAX_PBUFFER_WIDTH:
		*value = facade->m_config.m_displayWidth;
		return EGL_TRUE;
	case EGL_MAX_PBUFFER_HEIGHT:
		*value = facade->m_config.m_displayHeight;
		return EGL_TRUE;
	case EGL_MAX_PBUFFER_PIXELS:
		*value = facade->m_config.m_displayWidth * facade->m_config.m_displayHeight;
		return EGL_TRUE;
	case EGL_COLOR_BUFFER_TYPE:
		*value = EGL_RGB_BUFFER;
		return EGL_TRUE;
	case EGL_MIN_SWAP_INTERVAL:
		*value = 0;
		return EGL_TRUE;
	case EGL_MAX_SWAP_INTERVAL:
		*value = 1;
		return EGL_TRUE;
	default:
		setError(facade, EGL_BAD_ATTRIBUTE);
		return EGL_FALSE;
	}
}

EGLSurface eglFacadeCreateWindowSurface(EglFacade *facade, EGLDisplay display,
	EGLConfig config, void *win, const EGLint *attribList)
{
	(void)win;
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_NO_SURFACE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_NO_SURFACE;
	}
	if (config != configHandle())
	{
		setError(facade, EGL_BAD_CONFIG);
		return EGL_NO_SURFACE;
	}
	// Matches VitaGL: the attribute list is ignored for window surfaces (VitaGL's egl.c
	// returns its default surface without inspecting it).
	(void)attribList;
	if (facade->m_surfaceCount >= kEglMaxSurfaces)
	{
		setError(facade, EGL_BAD_SURFACE);
		return EGL_NO_SURFACE;
	}
	EglSurfaceRecord *record = 0;
	for (uint32_t i = 0; i < kEglMaxSurfaces; i++)
	{
		if (facade->m_surfaces[i].m_valid == 0)
		{
			record = &facade->m_surfaces[i];
			record->m_handle = surfaceHandle(i);
			break;
		}
	}
	if (record == 0)
	{
		setError(facade, EGL_BAD_SURFACE);
		return EGL_NO_SURFACE;
	}
	record->m_config = config;
	record->m_width = facade->m_config.m_displayWidth;
	record->m_height = facade->m_config.m_displayHeight;
	record->m_valid = 1;
	record->m_isPbuffer = 0;
	facade->m_surfaceCount++;
	return record->m_handle;
}

EGLSurface eglFacadeCreatePbufferSurface(EglFacade *facade, EGLDisplay display,
	EGLConfig config, const EGLint *attribList)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_NO_SURFACE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_NO_SURFACE;
	}
	if (config != configHandle())
	{
		setError(facade, EGL_BAD_CONFIG);
		return EGL_NO_SURFACE;
	}
	EGLint width = facade->m_config.m_displayWidth;
	EGLint height = facade->m_config.m_displayHeight;
	if (attribList != 0)
	{
		for (uint32_t i = 0; attribList[i] != EGL_NONE; i += 2)
		{
			if (attribList[i] == EGL_WIDTH)
			{
				width = attribList[i + 1];
			}
			else if (attribList[i] == EGL_HEIGHT)
			{
				height = attribList[i + 1];
			}
			else
			{
				setError(facade, EGL_BAD_ATTRIBUTE);
				return EGL_NO_SURFACE;
			}
		}
	}
	if (width <= 0 || height <= 0 || width > facade->m_config.m_displayWidth ||
		height > facade->m_config.m_displayHeight)
	{
		setError(facade, EGL_BAD_ATTRIBUTE);
		return EGL_NO_SURFACE;
	}
	if (facade->m_surfaceCount >= kEglMaxSurfaces)
	{
		setError(facade, EGL_BAD_SURFACE);
		return EGL_NO_SURFACE;
	}
	EglSurfaceRecord *record = 0;
	for (uint32_t i = 0; i < kEglMaxSurfaces; i++)
	{
		if (facade->m_surfaces[i].m_valid == 0)
		{
			record = &facade->m_surfaces[i];
			record->m_handle = surfaceHandle(i);
			break;
		}
	}
	if (record == 0)
	{
		setError(facade, EGL_BAD_SURFACE);
		return EGL_NO_SURFACE;
	}
	record->m_config = config;
	record->m_width = width;
	record->m_height = height;
	record->m_valid = 1;
	record->m_isPbuffer = 1;
	facade->m_surfaceCount++;
	return record->m_handle;
}

EGLBoolean eglFacadeDestroySurface(EglFacade *facade, EGLDisplay display,
	EGLSurface surface)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	EglSurfaceRecord *record = findSurface(facade, surface);
	if (record == 0)
	{
		setError(facade, EGL_BAD_SURFACE);
		return EGL_FALSE;
	}
	if (facade->m_currentDraw == surface)
	{
		facade->m_currentDraw = EGL_NO_SURFACE;
	}
	if (facade->m_currentRead == surface)
	{
		facade->m_currentRead = EGL_NO_SURFACE;
	}
	if (record->m_isPbuffer != 0 && facade->m_callbacks.m_destroySurface != 0)
	{
		facade->m_callbacks.m_destroySurface(facade->m_callbacks.m_userData, surface, 1u);
	}
	memset(record, 0, sizeof(*record));
	facade->m_surfaceCount--;
	return EGL_TRUE;
}

EGLContext eglFacadeCreateContext(EglFacade *facade, EGLDisplay display,
	EGLConfig config, EGLContext shareContext, const EGLint *attribList)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_NO_CONTEXT;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_NO_CONTEXT;
	}
	if (config != configHandle())
	{
		setError(facade, EGL_BAD_CONFIG);
		return EGL_NO_CONTEXT;
	}
	// Matches VitaGL: eglCreateContext ignores both the share context and the attribute
	// list (it always returns its single default context). Context sharing is not
	// implemented; the returned context is independent, which is safe for the single-context
	// apps sgxl supports.
	(void)shareContext;
	(void)attribList;
	if (facade->m_contextCount >= kEglMaxContexts)
	{
		setError(facade, EGL_BAD_CONTEXT);
		return EGL_NO_CONTEXT;
	}
	EglContextRecord *record = 0;
	for (uint32_t i = 0; i < kEglMaxContexts; i++)
	{
		if (facade->m_contexts[i].m_valid == 0)
		{
			record = &facade->m_contexts[i];
			record->m_handle = contextHandle(i);
			break;
		}
	}
	if (record == 0)
	{
		setError(facade, EGL_BAD_CONTEXT);
		return EGL_NO_CONTEXT;
	}
	record->m_valid = 1;
	facade->m_contextCount++;
	return record->m_handle;
}

EGLBoolean eglFacadeDestroyContext(EglFacade *facade, EGLDisplay display,
	EGLContext context)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	EglContextRecord *record = findContext(facade, context);
	if (record == 0)
	{
		setError(facade, EGL_BAD_CONTEXT);
		return EGL_FALSE;
	}
	if (facade->m_currentContext == context)
	{
		facade->m_currentContext = EGL_NO_CONTEXT;
	}
	memset(record, 0, sizeof(*record));
	facade->m_contextCount--;
	return EGL_TRUE;
}

EGLBoolean eglFacadeMakeCurrent(EglFacade *facade, EGLDisplay display, EGLSurface draw,
	EGLSurface read, EGLContext context)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	if (draw == EGL_NO_SURFACE && read == EGL_NO_SURFACE && context == EGL_NO_CONTEXT)
	{
		facade->m_currentDraw = EGL_NO_SURFACE;
		facade->m_currentRead = EGL_NO_SURFACE;
		facade->m_currentContext = EGL_NO_CONTEXT;
		return EGL_TRUE;
	}
	if (findSurface(facade, draw) == 0 || findSurface(facade, read) == 0)
	{
		setError(facade, EGL_BAD_SURFACE);
		return EGL_FALSE;
	}
	if (findContext(facade, context) == 0)
	{
		setError(facade, EGL_BAD_CONTEXT);
		return EGL_FALSE;
	}
	facade->m_currentDraw = draw;
	facade->m_currentRead = read;
	facade->m_currentContext = context;
	if (facade->m_callbacks.m_bindDrawSurface != 0)
	{
		EglSurfaceRecord *record = findSurface(facade, draw);
		if (record != 0)
		{
			facade->m_callbacks.m_bindDrawSurface(facade->m_callbacks.m_userData, draw,
				record->m_width, record->m_height, record->m_isPbuffer);
		}
	}
	return EGL_TRUE;
}

EGLBoolean eglFacadeSwapBuffers(EglFacade *facade, EGLDisplay display, EGLSurface surface)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	EglSurfaceRecord *surfaceRecord = findSurface(facade, surface);
	if (surfaceRecord == 0)
	{
		setError(facade, EGL_BAD_SURFACE);
		return EGL_FALSE;
	}
	if (surfaceRecord->m_isPbuffer != 0)
	{
		// A pbuffer has no presentation target: its contents stay in the offscreen FBO and can
		// be read back with glReadPixels; eglSwapBuffers is a successful no-op.
		return EGL_TRUE;
	}
	if (facade->m_callbacks.m_present == 0
		|| !facade->m_callbacks.m_present(facade->m_callbacks.m_userData))
	{
		setError(facade, EGL_BAD_SURFACE);
		return EGL_FALSE;
	}
	return EGL_TRUE;
}

EGLBoolean eglFacadeSwapInterval(EglFacade *facade, EGLDisplay display, EGLint interval)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	if (interval < 0 || interval > 1)
	{
		setError(facade, EGL_BAD_PARAMETER);
		return EGL_FALSE;
	}
	facade->m_swapInterval = interval;
	return EGL_TRUE;
}

EGLBoolean eglFacadeBindAPI(EglFacade *facade, EGLenum api)
{
	if (facade == 0)
	{
		return EGL_FALSE;
	}
	if (api != EGL_OPENGL_ES_API && api != EGL_OPENGL_API)
	{
		setError(facade, EGL_BAD_PARAMETER);
		return EGL_FALSE;
	}
	// Matches VitaGL: eglBindAPI accepts both EGL_OPENGL_API and EGL_OPENGL_ES_API and
	// records the selected API; the actual rendering API remains the GL2/GL1 surface.
	facade->m_boundApi = api;
	return EGL_TRUE;
}

EGLenum eglFacadeQueryAPI(EglFacade *facade)
{
	return facade != 0 ? facade->m_boundApi : EGL_OPENGL_ES_API;
}

EGLBoolean eglFacadeQueryContext(EglFacade *facade, EGLDisplay display,
	EGLContext context, EGLint attribute, EGLint *value)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	if (findContext(facade, context) == 0 || value == 0)
	{
		setError(facade, EGL_BAD_CONTEXT);
		return EGL_FALSE;
	}
	switch (attribute)
	{
	case EGL_CONFIG_ID:
		*value = kEglConfigId;
		return EGL_TRUE;
	case EGL_CONTEXT_CLIENT_TYPE:
		*value = facade->m_boundApi;
		return EGL_TRUE;
	case EGL_CONTEXT_CLIENT_VERSION:
		*value = 2;
		return EGL_TRUE;
	case EGL_RENDER_BUFFER:
		*value = EGL_BACK_BUFFER;
		return EGL_TRUE;
	default:
		setError(facade, EGL_BAD_ATTRIBUTE);
		return EGL_FALSE;
	}
}

EGLBoolean eglFacadeQuerySurface(EglFacade *facade, EGLDisplay display,
	EGLSurface surface, EGLint attribute, EGLint *value)
{
	if (!displayIsValid(facade, display))
	{
		setError(facade, EGL_BAD_DISPLAY);
		return EGL_FALSE;
	}
	if (facade->m_initialized == 0)
	{
		setError(facade, EGL_NOT_INITIALIZED);
		return EGL_FALSE;
	}
	EglSurfaceRecord *record = findSurface(facade, surface);
	if (record == 0 || value == 0)
	{
		setError(facade, EGL_BAD_SURFACE);
		return EGL_FALSE;
	}
	switch (attribute)
	{
	case EGL_WIDTH:
		*value = record->m_width;
		return EGL_TRUE;
	case EGL_HEIGHT:
		*value = record->m_height;
		return EGL_TRUE;
	case EGL_CONFIG_ID:
		*value = kEglConfigId;
		return EGL_TRUE;
	case EGL_RENDER_BUFFER:
		*value = EGL_BACK_BUFFER;
		return EGL_TRUE;
	case EGL_SWAP_BEHAVIOR:
		*value = EGL_BUFFER_PRESERVED;
		return EGL_TRUE;
	// VitaGL reports RGBA window/pbuffer textures; the sgxl surfaces are colour
	// surfaces with texture-compatible RGBA format, so report the same.
	case EGL_TEXTURE_FORMAT:
		*value = EGL_TEXTURE_RGBA;
		return EGL_TRUE;
	case EGL_TEXTURE_TARGET:
		*value = EGL_TEXTURE_2D;
		return EGL_TRUE;
	case EGL_LARGEST_PBUFFER:
	case EGL_MIPMAP_TEXTURE:
		*value = EGL_FALSE;
		return EGL_TRUE;
	case EGL_MIPMAP_LEVEL:
		*value = 0;
		return EGL_TRUE;
	case EGL_MULTISAMPLE_RESOLVE:
		*value = EGL_MULTISAMPLE_RESOLVE_DEFAULT;
		return EGL_TRUE;
	case EGL_HORIZONTAL_RESOLUTION:
		*value = (EGLint)(((float)record->m_width / 110.7f) * (float)EGL_DISPLAY_SCALING);
		return EGL_TRUE;
	case EGL_VERTICAL_RESOLUTION:
		*value = (EGLint)(((float)record->m_height / 62.7f) * (float)EGL_DISPLAY_SCALING);
		return EGL_TRUE;
	case EGL_PIXEL_ASPECT_RATIO:
		*value = EGL_DISPLAY_SCALING;
		return EGL_TRUE;
	case EGL_VG_COLORSPACE:
		*value = EGL_VG_COLORSPACE_LINEAR;
		return EGL_TRUE;
	case EGL_VG_ALPHA_FORMAT:
		*value = EGL_VG_ALPHA_FORMAT_NONPRE;
		return EGL_TRUE;
	case EGL_TIMESTAMPS_ANDROID:
		*value = EGL_FALSE;
		return EGL_TRUE;
	default:
		setError(facade, EGL_BAD_ATTRIBUTE);
		return EGL_FALSE;
	}
}

EGLContext eglFacadeGetCurrentContext(EglFacade *facade)
{
	return facade != 0 ? facade->m_currentContext : EGL_NO_CONTEXT;
}

EGLDisplay eglFacadeGetCurrentDisplay(EglFacade *facade)
{
	return facade != 0 ? facade->m_display : EGL_NO_DISPLAY;
}

EGLSurface eglFacadeGetCurrentSurface(EglFacade *facade, EGLint readdraw)
{
	if (facade == 0)
	{
		return EGL_NO_SURFACE;
	}
	if (readdraw == EGL_DRAW)
	{
		return facade->m_currentDraw;
	}
	if (readdraw == EGL_READ)
	{
		return facade->m_currentRead;
	}
	return EGL_NO_SURFACE;
}

void *eglFacadeGetProcAddress(EglFacade *facade, const char *name)
{
	if (facade == 0 || name == 0 || facade->m_callbacks.m_getProcAddress == 0)
	{
		return 0;
	}
	return facade->m_callbacks.m_getProcAddress(facade->m_callbacks.m_userData, name);
}

} // namespace sgxl
