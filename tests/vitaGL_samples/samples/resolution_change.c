/*
 * Port of the official VitaGL sample resolution_change to the sgxl sample harness.
 *
 * FFP rotating cube with runtime display-resolution switching: LEFT/RIGHT cycle the four
 * display modes through vglSwapResolution(). The original app loop is split into
 * sample_resolution_change_init()/sample_resolution_change_frame(); all globals and helpers
 * are file-static. The harness injects no controller input, so the default 960x544 mode is
 * used and the wrapper's >= 960x544 readback keeps working.
 */
#include <stdio.h>
#include <string.h>
#include <ctrl.h>
#include <vitaGL.h>

#include "sample_capture.h"
#include "sample_vgl_compat.h"

static const float k_colors[12] = {1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f}; // Colors for a face
static const float k_vertices_front[12] = {-0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, -0.5f}; // Front Face
static const float k_vertices_back[12] = {-0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}; // Back Face
static const float k_vertices_left[12] = {-0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f}; // Left Face
static const float k_vertices_right[12] = {0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f}; // Right Face
static const float k_vertices_top[12] = {-0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f}; // Top Face
static const float k_vertices_bottom[12] = {-0.5f, 0.5f, -0.5f, 0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}; // Bottom Face

static const uint16_t k_indices[36] = {
	0, 1, 2, 1, 2, 3, // Front
	4, 5, 6, 5, 6, 7, // Back
	8, 9, 10, 9, 10, 11, // Left
	12, 13, 14, 13, 14, 15, // Right
	16, 17, 18, 17, 18, 19, // Top
	20, 21, 22, 21, 22, 23 // Bottom
};

// Allowed resolutions, in the same order as the original sample; index 3 is 960x544.
static const uint32_t k_resolutions[4][2] = {
	{480, 272},
	{640, 368},
	{720, 408},
	{960, 544}
};

static float s_vertex_array[12 * 6];
static float s_color_array[12 * 6];
static int s_cur_res = 3;
static uint32_t s_old_pad = 0;

static void reset_wvp(float w, float h)
{
	// Initializing mvp matrix with a perspective full screen matrix
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	gluPerspective(90.0f, w / h, 0.01f, 100.0f);
	glMatrixMode(GL_MODELVIEW);
}

static void switch_resolution(int index)
{
	const uint32_t width = k_resolutions[index][0];
	const uint32_t height = k_resolutions[index][1];
	const GLboolean swapped = vglSwapResolution((int)width, (int)height);

	s_cur_res = index;
	printf("resolution_change: switching to %ux%u (vglSwapResolution=%d)\n",
		(unsigned)width, (unsigned)height, (int)swapped);
	reset_wvp((float)width, (float)height);
	glViewport(0, 0, (GLsizei)width, (GLsizei)height);
}

int sample_resolution_change_init(void)
{
	int i;

	// Initializing graphics device
	if (!SAMPLE_VGL_INIT_OK(vglInit(0)))
	{
		printf("resolution_change: vglInit(0) failed\n");
		return 1;
	}

	// Enabling V-Sync
	vglWaitVblankStart(GL_TRUE);

	// Creating colors array for all faces
	for (i = 0; i < 12 * 6; i++)
	{
		s_color_array[i] = k_colors[i % 12];
	}

	// Creating vertex array for all faces
	memcpy(&s_vertex_array[12 * 0], k_vertices_front, sizeof(float) * 12);
	memcpy(&s_vertex_array[12 * 1], k_vertices_back, sizeof(float) * 12);
	memcpy(&s_vertex_array[12 * 2], k_vertices_left, sizeof(float) * 12);
	memcpy(&s_vertex_array[12 * 3], k_vertices_right, sizeof(float) * 12);
	memcpy(&s_vertex_array[12 * 4], k_vertices_top, sizeof(float) * 12);
	memcpy(&s_vertex_array[12 * 5], k_vertices_bottom, sizeof(float) * 12);

	// Setting clear color
	glClearColor(0.0f, 0.0f, 0.0f, 0.0f);

	// Initializing mvp matrix with a perspective full screen matrix
	reset_wvp(960.0f, 544.0f);
	glLoadIdentity();
	glTranslatef(0.0f, 0.0f, -3.0f); // Centering the cube

	// Enabling depth test
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_LESS);

	s_cur_res = 3;
	s_old_pad = 0;
	return 0;
}

void sample_resolution_change_frame(void)
{
	SceCtrlData pad;

	// Set viewport
	glViewport(0, 0, (GLsizei)k_resolutions[s_cur_res][0], (GLsizei)k_resolutions[s_cur_res][1]);

	// Clear color and depth buffers
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

	// Drawing our cube with vertex arrays
	glEnableClientState(GL_VERTEX_ARRAY);
	glEnableClientState(GL_COLOR_ARRAY);
	glVertexPointer(3, GL_FLOAT, 0, s_vertex_array);
	glColorPointer(3, GL_FLOAT, 0, s_color_array);
	glRotatef(1.0f, 0.0f, 0.0f, 1.0f); // Rotating cube at each frame by 1 on axis x and axis w
	glRotatef(0.5f, 0.0f, 1.0f, 0.0f); // Rotating cube at each frame by 0.5 on axis x and 1.0 on axis z
	glDrawElements(GL_TRIANGLES, 6 * 6, GL_UNSIGNED_SHORT, k_indices);
	glDisableClientState(GL_VERTEX_ARRAY);
	glDisableClientState(GL_COLOR_ARRAY);

	// Resolution change handling: capture mode pins a neutral pad; otherwise the
	// zero-initialized pad keeps the default mode when no controller data is available.
	memset(&pad, 0, sizeof(pad));
	if (sample_capture_active())
	{
		pad.buttons = 0u;
		pad.lx = 127u;
		pad.ly = 127u;
		pad.rx = 127u;
		pad.ry = 127u;
	}
	else if (sceCtrlPeekBufferPositive(0, &pad, 1) > 0)
	{
		if ((pad.buttons & SCE_CTRL_LEFT) && (!(s_old_pad & SCE_CTRL_LEFT)))
		{
			int next = s_cur_res - 1;
			if (next < 0)
			{
				next = 3;
			}
			switch_resolution(next);
		}
		else if ((pad.buttons & SCE_CTRL_RIGHT) && (!(s_old_pad & SCE_CTRL_RIGHT)))
		{
			int next = s_cur_res + 1;
			if (next > 3)
			{
				next = 0;
			}
			switch_resolution(next);
		}
		s_old_pad = pad.buttons;
	}

	// Performing buffer swap
	vglSwapBuffers(GL_FALSE);
}
