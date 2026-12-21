/*
 * Port of the official VitaGL sample draw_elements
 * (ref/vitagl and stuff/vitaGL/samples/draw_elements/main.c).
 *
 * Split into init/frame for the sgxl sample harness (render ONE frame per call, no main loop);
 * all state/helpers are file-static. The sample itself is unchanged: a GL1 orthographic
 * projection, client-side vertex/color arrays and glDrawElements(GL_TRIANGLES, 6,
 * GL_UNSIGNED_SHORT, ...) drawing a 50x50 quad near the top-left corner.
 */
#include <stdint.h>
#include <stdio.h>

#include <vitaGL.h>
#include "sample_vgl_compat.h"

static const GLfloat colors[12] = { 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const GLfloat vertices[12] = { 100.0f, 100.0f, 0.0f, 150.0f, 100.0f, 0.0f, 100.0f, 150.0f, 0.0f, 150.0f, 150.0f, 0.0f };
static const uint16_t indices[6] = { 0, 1, 2, 1, 2, 3 };

int sample_draw_elements_init(void)
{
	/* Initializing graphics device */
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x800000)))
	{
		printf("sample_draw_elements: vglInit(0x800000) failed\n");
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

void sample_draw_elements_frame(void)
{
	/* Clearing screen */
	glClear(GL_COLOR_BUFFER_BIT);

	/* Enabling vertex and color arrays */
	glEnableClientState(GL_VERTEX_ARRAY);
	glEnableClientState(GL_COLOR_ARRAY);

	/* Loading vertex and color arrays */
	glVertexPointer(3, GL_FLOAT, 0, vertices);
	glColorPointer(3, GL_FLOAT, 0, colors);

	/* Performing drawing */
	glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, indices);

	/* Disabling vertex and color arrays */
	glDisableClientState(GL_VERTEX_ARRAY);
	glDisableClientState(GL_COLOR_ARRAY);

	/* Performing buffer swap */
	vglSwapBuffers(GL_FALSE);
}
