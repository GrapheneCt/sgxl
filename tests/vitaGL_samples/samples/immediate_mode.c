/*
 * Port of the official VitaGL sample immediate_mode
 * (ref/vitagl and stuff/vitaGL/samples/immediate_mode/main.c).
 *
 * Split into init/frame for the sgxl sample harness (render ONE frame per call, no main loop);
 * all state/helpers are file-static. The sample itself is unchanged: a GL1 orthographic
 * projection and one glBegin(GL_QUADS)/glEnd gradient quad covering x=[400,800], y=[0,400].
 */
#include <stdio.h>

#include <vitaGL.h>
#include "sample_vgl_compat.h"

int sample_immediate_mode_init(void)
{
	/* Initializing graphics device */
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x800000)))
	{
		printf("sample_immediate_mode: vglInit(0x800000) failed\n");
		return 1;
	}

	/* Setting screen clear color */
	glClearColor(0.0f, 0.0f, 0.0f, 0.0f);

	/* Initializing mvp matrix with an orthogonal full screen matrix */
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glOrtho(0, 960, 544, 0, -1, 1);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();

	return 0;
}

void sample_immediate_mode_frame(void)
{
	/* Clearing screen */
	glClear(GL_COLOR_BUFFER_BIT);

	/* Drawing a quad with immediate mode */
	glBegin(GL_QUADS);
	glColor3f(1.0f, 0.0f, 0.0f);
	glVertex3f(400.0f, 0.0f, 0.0f);
	glColor3f(1.0f, 1.0f, 0.0f);
	glVertex3f(800.0f, 0.0f, 0.0f);
	glColor3f(0.0f, 1.0f, 0.0f);
	glVertex3f(800.0f, 400.0f, 0.0f);
	glColor3f(1.0f, 0.0f, 1.0f);
	glVertex3f(400.0f, 400.0f, 0.0f);
	glEnd();

	/* Performing buffer swap */
	vglSwapBuffers(GL_FALSE);
}
