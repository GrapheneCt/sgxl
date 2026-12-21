/*
 * Port of the official VitaGL sample immediate_mode_texture_yuv
 * (ref/vitagl and stuff/vitaGL/samples/immediate_mode_texture_yuv/main.c).
 *
 * Split into init/frame for the sgxl sample harness (render ONE frame per call, no main loop);
 * all state/helpers are file-static. The sample itself is unchanged: load the raw YUV420p
 * (planar Y + U + V) image, upload it with
 *     glCompressedTexImage2D(GL_TEXTURE_2D, 0, VGL_YUV420P_BT601, 594, 418, 0, 372438, buffer)
 * with GL_LINEAR filtering, then draw it as a full-screen immediate-mode quad.
 *
 * Asset: ux0:data/sgxl_samples/immediate_mode_texture_yuv/texture.yuv
 *        594x418, 594*418*3/2 = 372438 bytes (matches the official file size).
 *
 * VGL_YUV420P_BT601 is defined in VitaGL's own vitaGL.h (0x18E74). sgxl's compatibility header
 * exposes the same value as SGXL_YUV420P_BT601 but not the VitaGL spelling, so provide the
 * original macro spelling as a fallback; the sampled upload call stays exactly as in the
 * original sample.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <kernel.h>
#include <vitaGL.h>
#include "sample_vgl_compat.h"

#ifndef VGL_YUV420P_BT601
#define VGL_YUV420P_BT601 0x18E74
#endif

#define SAMPLE_TEXTURE_PATH "ux0:data/sgxl_samples/immediate_mode_texture_yuv/texture.yuv"

static const GLenum texture_format = VGL_YUV420P_BT601;
static GLuint texture = 0;
static uint8_t *texture_buffer = 0;

int sample_immediate_mode_texture_yuv_init(void)
{
	SceUID fd;
	uint16_t w = 594;
	uint16_t h = 418;
	uint32_t data_size = ((uint32_t)w * (uint32_t)h * 3u) / 2u;
	uint8_t *buffer;

	/* Initializing graphics device */
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x100000)))
	{
		printf("sample_immediate_mode_texture_yuv: vglInit(0x100000) failed\n");
		return 1;
	}

	/* Loading YUV420p image to use as texture */
	fd = sceIoOpen(SAMPLE_TEXTURE_PATH, SCE_O_RDONLY, 0777);
	if (fd < 0)
	{
		printf("sample_immediate_mode_texture_yuv: cannot open %s (0x%08X)\n",
			SAMPLE_TEXTURE_PATH, (unsigned)fd);
		return 1;
	}
	buffer = (uint8_t *)malloc((size_t)data_size);
	if (buffer == 0)
	{
		printf("sample_immediate_mode_texture_yuv: out of memory for %u bytes\n",
			(unsigned)data_size);
		sceIoClose(fd);
		return 1;
	}
	if (sceIoRead(fd, buffer, (SceSize)data_size) != (SceSSize)data_size)
	{
		printf("sample_immediate_mode_texture_yuv: failed to read %u bytes from %s\n",
			(unsigned)data_size, SAMPLE_TEXTURE_PATH);
		free(buffer);
		sceIoClose(fd);
		return 1;
	}
	sceIoClose(fd);
	texture_buffer = buffer;

	/* Setting screen clear color */
	glClearColor(0.50f, 0.0f, 0.0f, 0.0f);
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glOrtho(0, 960, 544, 0, -1, 1);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();

	/* Initializing an openGL texture */
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);

	/* Uploading the loaded image as texture */
	glCompressedTexImage2D(GL_TEXTURE_2D, 0, texture_format, w, h, 0, (w * h * 3) / 2,
		texture_buffer);

	/* Enabling linear filtering on the texture */
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

	/* Enabling texturing */
	glEnable(GL_TEXTURE_2D);

	printf("sample_immediate_mode_texture_yuv: loaded texture.yuv (%ux%u, VGL_YUV420P_BT601=0x%X, "
		"%u bytes)\n", (unsigned)w, (unsigned)h, (unsigned)VGL_YUV420P_BT601,
		(unsigned)data_size);
	return 0;
}

void sample_immediate_mode_texture_yuv_frame(void)
{
	/* Clearing screen */
	glClear(GL_COLOR_BUFFER_BIT);

	/* Binding texture to use for the draw */
	glBindTexture(GL_TEXTURE_2D, texture);

	/* Drawing the texture with immediate mode */
	glBegin(GL_QUADS);
	glTexCoord2i(0, 0);
	glVertex3f(0.0f, 0.0f, 0.0f);
	glTexCoord2i(1, 0);
	glVertex3f(960.0f, 0.0f, 0.0f);
	glTexCoord2i(1, 1);
	glVertex3f(960.0f, 544.0f, 0.0f);
	glTexCoord2i(0, 1);
	glVertex3f(0.0f, 544.0f, 0.0f);
	glEnd();

	/* Performing buffer swap */
	vglSwapBuffers(GL_FALSE);
}
