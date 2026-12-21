/*
 * Port of the official VitaGL sample blit_framebuffer to the sgxl sample harness.
 *
 * Loads bunny.obj with libtoloader, renders the spinning model into a 960x544 FBO colour
 * texture, and stretches the (200,50)-(760,494) part of that texture to the full display
 * with glBlitNamedFramebuffer. The original app loop is split into
 * sample_blit_framebuffer_init()/sample_blit_framebuffer_frame(); all globals and helpers are
 * file-static. The original MSAA 4x init request is kept; the FBO setup and named blit calls
 * are the same as upstream.
 */
#include <stdio.h>
#include <gxm/constants.h>
#include <vitaGL.h>
#include "sample_vgl_compat.h"
#include <libtoloader.h>

// Deployed by tools/hw_regress.py from samples/blit_framebuffer.assets.
static const char k_bunny_path[] = "ux0:data/sgxl_samples/blit_framebuffer/bunny.obj";

static to_model s_bunny;
static GLuint s_fbo = 0;

int sample_blit_framebuffer_init(void)
{
	GLuint fbo_tex = 0;
	GLenum fbo_status;
	int load_result;

	// Initializing graphics device (original sample requests 4x MSAA; sgxl falls back to no
	// MSAA with a warning while keeping the same 960x544 display configuration).
	if (!SAMPLE_VGL_INIT_OK(vglInitExtended(0, 960, 544, 4 * 1024 * 1024, SCE_GXM_MULTISAMPLE_4X)))
	{
		printf("blit_framebuffer: vglInitExtended(960x544, MSAA_4X) failed\n");
		return 1;
	}

	// Setting screen clear color
	glClearColor(0.26f, 0.46f, 0.98f, 1.0f);

	// Enabling depth test
	glEnable(GL_DEPTH_TEST);

	// Initializing mvp matrix with a perspective full screen matrix
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	gluPerspective(90.0f, 960.f / 544.0f, 0.01f, 10000.0f);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();
	glScalef(0.3f, 0.3f, 0.3f);
	glTranslatef(0.0f, 0.0f, -10.0f);
	glViewport(0, 0, 960, 544);

	// Loading 3D model
	load_result = to_loadObj(k_bunny_path, &s_bunny);
	if (load_result != TO_OK || s_bunny.pos == NULL || s_bunny.num_vertices <= 0)
	{
		printf("blit_framebuffer: to_loadObj failed for %s (result=%d, vertices=%d)\n",
			k_bunny_path, load_result, (int)s_bunny.num_vertices);
		return 1;
	}
	printf("blit_framebuffer: loaded %s (%d vertices)\n", k_bunny_path,
		(int)s_bunny.num_vertices);

	// Create a fullscreen fbo with an attached texture to draw on
	glGenTextures(1, &fbo_tex);
	glBindTexture(GL_TEXTURE_2D, fbo_tex);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 960, 544, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
	glGenFramebuffers(1, &s_fbo);
	glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
	glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, fbo_tex, 0);

	// Diagnostic only: the frame path still runs so the wrapper's glGetError()/readback reports
	// the real FBO/blit behaviour instead of init failing here.
	fbo_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
	if (fbo_status != GL_FRAMEBUFFER_COMPLETE)
	{
		printf("blit_framebuffer: FBO incomplete after glFramebufferTexture (status=0x%04X)\n",
			(unsigned)fbo_status);
	}
	return 0;
}

void sample_blit_framebuffer_frame(void)
{
	// Clear color and depth buffers
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

	// Drawing our model with vertex arrays
	glEnableClientState(GL_VERTEX_ARRAY);
	glVertexPointer(3, GL_FLOAT, 0, s_bunny.pos);
	glRotatef(1.0f, 0.0f, 0.0f, 1.0f); // Rotating model at each frame by 1 on axis x and axis w
	glRotatef(0.5f, 0.0f, 1.0f, 0.0f); // Rotating model at each frame by 0.5 on axis x and 1.0 on axis z
	glDrawArrays(GL_TRIANGLES, 0, s_bunny.num_vertices);
	glDisableClientState(GL_VERTEX_ARRAY);

	// Blit part of the framebuffer on screen stretched to fullscreen
	glBlitNamedFramebuffer(s_fbo, 0, 200, 50, 760, 494, 0, 0, 960, 544, GL_COLOR_BUFFER_BIT, GL_LINEAR);

	// Performing buffer swap
	vglSwapBuffers(GL_FALSE);
}
