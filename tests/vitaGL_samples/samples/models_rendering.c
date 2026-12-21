/*
 * Port of the official VitaGL sample models_rendering
 * (ref/vitagl and stuff/vitaGL/samples/models_rendering/main.c).
 *
 * Split into init/frame for the sgxl sample harness (render ONE frame per call, no main loop);
 * all state/helpers are file-static. The sample itself is unchanged: load bunny.obj with the
 * vendored Tiniest Obj Loader (to_loadObj from libtoloader.h/.c), set up a GL1 perspective
 * matrix (90 deg fov, scale 0.3, translate z=-10), enable depth test and draw the triangle list
 * as a vertex array with glDrawArrays(GL_TRIANGLES, 0, bunny.num_vertices).
 *
 * Asset: ux0:data/sgxl_samples/models_rendering/bunny.obj (10192 triangles, 30576 vertices;
 * faces are all "f v/vt/vn v/vt/vn v/vt/vn", which is what to_loadObj parses).
 * Load failure is reported and fails init (non-zero) instead of dereferencing an empty model.
 */
#include <stdio.h>

#include <vitaGL.h>
#include "sample_vgl_compat.h"
#include <libtoloader.h>

#define SAMPLE_MODEL_PATH "ux0:data/sgxl_samples/models_rendering/bunny.obj"

static to_model bunny;

int sample_models_rendering_init(void)
{
	int load_result;

	/* Initializing graphics device */
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x800000)))
	{
		printf("sample_models_rendering: vglInit(0x800000) failed\n");
		return 1;
	}

	/* Setting screen clear color */
	glClearColor(0.26f, 0.46f, 0.98f, 1.0f);

	/* Enabling depth test */
	glEnable(GL_DEPTH_TEST);

	/* Initializing mvp matrix with a perspective full screen matrix */
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	gluPerspective(90.0f, 960.0f / 544.0f, 0.01f, 10000.0f);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();
	glScalef(0.3f, 0.3f, 0.3f);
	glTranslatef(0.0f, 0.0f, -10.0f);

	/* Loading the bunny model (static storage stays zeroed if the file is missing) */
	load_result = to_loadObj(SAMPLE_MODEL_PATH, &bunny);
	if (load_result != TO_OK)
	{
		printf("sample_models_rendering: to_loadObj(%s) failed: %s (%d)\n",
			SAMPLE_MODEL_PATH,
			load_result == TO_NOFILE ? "file not found" : "out of memory",
			load_result);
		return 1;
	}
	if (bunny.pos == 0 || bunny.num_vertices <= 0)
	{
		printf("sample_models_rendering: bunny.obj produced no geometry\n");
		to_freeObj(&bunny);
		return 1;
	}

	printf("sample_models_rendering: loaded bunny.obj (%d vertices)\n", bunny.num_vertices);
	return 0;
}

void sample_models_rendering_frame(void)
{
	/* Clear color and depth buffers */
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

	/* Drawing our model with vertex arrays */
	glEnableClientState(GL_VERTEX_ARRAY);
	glVertexPointer(3, GL_FLOAT, 0, bunny.pos);
	glRotatef(1.0f, 0.0f, 0.0f, 1.0f); /* Rotating model at each frame by 1 on axis x and axis w */
	glRotatef(0.5f, 0.0f, 1.0f, 0.0f); /* Rotating model at each frame by 0.5 on axis x and 1.0 on axis z */
	glDrawArrays(GL_TRIANGLES, 0, bunny.num_vertices);
	glDisableClientState(GL_VERTEX_ARRAY);

	/* Performing buffer swap */
	vglSwapBuffers(GL_FALSE);
}
