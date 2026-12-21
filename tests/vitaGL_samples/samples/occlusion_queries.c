/*
 * Port of the official VitaGL sample occlusion_queries to the sgxl sample harness.
 *
 * Two FFP cubes (front at z=-3, back at z=-10) with per-cube occlusion queries; CROSS toggles
 * GL_SAMPLES_PASSED / GL_ANY_SAMPLES_PASSED and CIRCLE shows/hides the front cube. The
 * original app loop is split into sample_occlusion_queries_init()/
 * sample_occlusion_queries_frame() and all globals/helpers are file-static.
 *
 * The query results are still read on every frame (as in the original), but only the first
 * k_result_log_frames frames print them so the UART log stays inside the 256 KB budget.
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

// Only the first few frames are logged (UART budget); results are still read every frame.
static const uint32_t k_result_log_frames = 5;

static float s_vertex_array[12 * 6];
static float s_color_array[12 * 6];
static GLuint s_queries[2] = {0, 0};
static GLint s_samples_passed[2] = {0, 0};
static GLenum s_query_mode = GL_SAMPLES_PASSED;
static float s_cur_rot[2] = {1.0f, 0.5f};
static GLboolean s_show_front_cube = GL_TRUE;
static uint32_t s_old_pad = 0;
static uint32_t s_frame_count = 0;

int sample_occlusion_queries_init(void)
{
	int i;

	// Initializing graphics device
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x800000)))
	{
		printf("occlusion_queries: vglInit(0x800000) failed\n");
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
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	gluPerspective(90.0f, 960.f / 544.0f, 0.01f, 100.0f);

	// Initing occlusion query
	glGenQueries(2, s_queries);
	if (s_queries[0] == 0u || s_queries[1] == 0u)
	{
		printf("occlusion_queries: glGenQueries failed (ids=%u,%u)\n",
			(unsigned)s_queries[0], (unsigned)s_queries[1]);
		return 1;
	}
	s_samples_passed[0] = 0;
	s_samples_passed[1] = 0;
	s_query_mode = GL_SAMPLES_PASSED;

	// Enabling depth test
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_LESS);
	glDepthMask(GL_TRUE);

	s_cur_rot[0] = 1.0f;
	s_cur_rot[1] = 0.5f;
	s_show_front_cube = GL_TRUE;
	s_old_pad = 0;
	s_frame_count = 0;

	printf("occlusion_queries: init ok, queries=%u,%u, logging first %u frames\n",
		(unsigned)s_queries[0], (unsigned)s_queries[1], (unsigned)k_result_log_frames);
	return 0;
}

void sample_occlusion_queries_frame(void)
{
	const uint32_t frame = s_frame_count;
	SceCtrlData pad;

	// Clear color and depth buffers
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

	// Change occlusion query mode by pressing X and enable/disable front cube by pressing O.
	// Capture mode pins a neutral pad; otherwise the zero-initialized pad keeps the defaults
	// when no controller data is available.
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
		if ((pad.buttons & SCE_CTRL_CROSS) && !(s_old_pad & SCE_CTRL_CROSS))
		{
			s_query_mode = (s_query_mode == GL_SAMPLES_PASSED) ? GL_ANY_SAMPLES_PASSED : GL_SAMPLES_PASSED;
		}
		if ((pad.buttons & SCE_CTRL_CIRCLE) && !(s_old_pad & SCE_CTRL_CIRCLE))
		{
			s_show_front_cube = (s_show_front_cube != GL_FALSE) ? GL_FALSE : GL_TRUE;
		}
		s_old_pad = pad.buttons;
	}

	// Drawing our cube with vertex arrays
	glEnableClientState(GL_VERTEX_ARRAY);
	glEnableClientState(GL_COLOR_ARRAY);
	glVertexPointer(3, GL_FLOAT, 0, s_vertex_array);
	glColorPointer(3, GL_FLOAT, 0, s_color_array);

	// Draw a big rotating cube
	if (s_show_front_cube != GL_FALSE)
	{
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		glTranslatef(0.0f, 0.0f, -3.0f); // Centering the cube
		glRotatef(s_cur_rot[0], 0.0f, 0.0f, s_cur_rot[0]); // Rotating cube at each frame by 1 on axis x and axis w
		glRotatef(s_cur_rot[1], 0.0f, s_cur_rot[0], 0.0f); // Rotating cube at each frame by 0.5 on axis x and 1.0 on axis z
		glBeginQuery(s_query_mode, s_queries[0]);
		glDrawElements(GL_TRIANGLES, 6 * 6, GL_UNSIGNED_SHORT, k_indices);
		glEndQuery(s_query_mode);
	}

	// Draw a cube behind the front one with higher depth
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();
	glTranslatef(0.0f, 0.0f, -10.0f); // Centering the cube
	glRotatef(s_cur_rot[0], 0.0f, 0.0f, s_cur_rot[0]); // Rotating cube at each frame by 1 on axis x and axis w
	glRotatef(s_cur_rot[1], 0.0f, s_cur_rot[0], 0.0f); // Rotating cube at each frame by 0.5 on axis x and 1.0 on axis z
	glBeginQuery(s_query_mode, s_queries[1]);
	glDrawElements(GL_TRIANGLES, 6 * 6, GL_UNSIGNED_SHORT, k_indices);
	glEndQuery(s_query_mode);

	s_cur_rot[0] += 1.0f;
	s_cur_rot[1] += 0.5f;

	glDisableClientState(GL_VERTEX_ARRAY);
	glDisableClientState(GL_COLOR_ARRAY);

	// Getting passed samples result and printing on console (first frames only)
	if (s_show_front_cube != GL_FALSE)
	{
		glGetQueryObjectiv(s_queries[0], GL_QUERY_RESULT, &s_samples_passed[0]);
	}
	glGetQueryObjectiv(s_queries[1], GL_QUERY_RESULT, &s_samples_passed[1]);

	if (frame < k_result_log_frames)
	{
		printf("occlusion_queries: frame=%u mode=%s front_cube=%d front_samples=%d back_samples=%d\n",
			(unsigned)frame,
			(s_query_mode == GL_SAMPLES_PASSED) ? "GL_SAMPLES_PASSED" : "GL_ANY_SAMPLES_PASSED",
			(int)s_show_front_cube,
			(int)s_samples_passed[0], (int)s_samples_passed[1]);
	}

	s_samples_passed[0] = 0;
	s_samples_passed[1] = 0;
	s_frame_count++;

	// Performing buffer swap
	vglSwapBuffers(GL_FALSE);
}
