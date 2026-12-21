/*
 * Port of the official VitaGL sample vertex_array
 * (ref/vitagl and stuff/vitaGL/samples/vertex_array/main.c).
 *
 * Split into init/frame for the sgxl sample harness (render ONE frame per call, no main loop);
 * all state/helpers are file-static. The sample itself is unchanged: a GL1 orthographic
 * projection, client-side vertex/color arrays and glDrawArrays(GL_TRIANGLES, 0, 3) drawing a
 * 50x50 gradient triangle near the top-left corner.
 */
#include <stdio.h>

#include <vitaGL.h>
#include "sample_vgl_compat.h"

static const GLfloat colors[9] = { 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f };
static const GLfloat vertices[9] = { 100.0f, 100.0f, 0.0f, 150.0f, 100.0f, 0.0f, 100.0f, 150.0f, 0.0f };

int sample_vertex_array_init(void)
{
	/* Initializing graphics device */
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x800000)))
	{
		printf("sample_vertex_array: vglInit(0x800000) failed\n");
		return 1;
	}

	/* Setting screen clear color */
	glClearColor(0.50f, 0.0f, 0.0f, 1.0f);

	/* Initializing mvp matrix with an orthogonal full screen matrix */
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glOrtho(0, 960, 544, 0, -1, 1);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();

	return 0;
}

void sample_vertex_array_frame(void)
{
	/* Clearing screen */
	glClear(GL_COLOR_BUFFER_BIT);

	/* Drawing a triangle with vertex arrays */
	glEnableClientState(GL_VERTEX_ARRAY);
	glEnableClientState(GL_COLOR_ARRAY);
	glVertexPointer(3, GL_FLOAT, 0, vertices);
	glColorPointer(3, GL_FLOAT, 0, colors);
	glDrawArrays(GL_TRIANGLES, 0, 3);
	glDisableClientState(GL_VERTEX_ARRAY);
	glDisableClientState(GL_COLOR_ARRAY);

	/* Performing buffer swap */
	vglSwapBuffers(GL_FALSE);
}
