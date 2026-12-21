/*
 * Port of VitaGL sample rotating_cube (FFP client arrays + glDrawElements, depth test).
 * Split into init/frame for the sgxl sample harness; globals are file-static.
 */
#include <math.h>
#include <string.h>
#include <vitaGL.h>

static const float colors[12] = {1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
static const float vertices_front[12] = {-0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, -0.5f};
static const float vertices_back[12] = {-0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
static const float vertices_left[12] = {-0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f};
static const float vertices_right[12] = {0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
static const float vertices_top[12] = {-0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f};
static const float vertices_bottom[12] = {-0.5f, 0.5f, -0.5f, 0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};

static const uint16_t indices[36] = {
	0, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7,
	8, 9, 10, 9, 10, 11, 12, 13, 14, 13, 14, 15,
	16, 17, 18, 17, 18, 19, 20, 21, 22, 21, 22, 23
};

static float vertex_array[12 * 6];
static float color_array[12 * 6];

int sample_rotating_cube_init(void)
{
	vglInit(0x800000);
	vglWaitVblankStart(GL_TRUE);
	for (int i = 0; i < 12 * 6; i++)
	{
		color_array[i] = colors[i % 12];
	}
	memcpy(&vertex_array[12 * 0], vertices_front, sizeof(float) * 12);
	memcpy(&vertex_array[12 * 1], vertices_back, sizeof(float) * 12);
	memcpy(&vertex_array[12 * 2], vertices_left, sizeof(float) * 12);
	memcpy(&vertex_array[12 * 3], vertices_right, sizeof(float) * 12);
	memcpy(&vertex_array[12 * 4], vertices_top, sizeof(float) * 12);
	memcpy(&vertex_array[12 * 5], vertices_bottom, sizeof(float) * 12);
	glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	gluPerspective(90.0f, 960.0f / 544.0f, 0.01f, 100.0f);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();
	glTranslatef(0.0f, 0.0f, -3.0f);
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_LESS);
	return 0;
}

void sample_rotating_cube_frame(void)
{
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glEnableClientState(GL_VERTEX_ARRAY);
	glEnableClientState(GL_COLOR_ARRAY);
	glVertexPointer(3, GL_FLOAT, 0, vertex_array);
	glColorPointer(3, GL_FLOAT, 0, color_array);
	glRotatef(1.0f, 0.0f, 0.0f, 1.0f);
	glRotatef(0.5f, 0.0f, 1.0f, 0.0f);
	glDrawElements(GL_TRIANGLES, 6 * 6, GL_UNSIGNED_SHORT, indices);
	glDisableClientState(GL_VERTEX_ARRAY);
	glDisableClientState(GL_COLOR_ARRAY);
	vglSwapBuffers(GL_FALSE);
}
