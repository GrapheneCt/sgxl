/*
 * gl2platform.h - GLES2 platform definitions for standard-path GLES2 includes.
 */
#ifndef __gl2platform_h_
#define __gl2platform_h_

#include <KHR/khrplatform.h>

#ifndef GL_APICALL
#define GL_APICALL KHRONOS_APICALL
#endif
#ifndef GL_APIENTRY
#define GL_APIENTRY KHRONOS_APIENTRY
#endif
#ifndef GL_APIENTRYP
#define GL_APIENTRYP GL_APIENTRY*
#endif

#endif /* __gl2platform_h_ */
