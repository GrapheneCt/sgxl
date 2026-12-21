/*
 * Port of the official VitaGL sample immediate_mode_texture
 * (ref/vitagl and stuff/vitaGL/samples/immediate_mode_texture/main.c).
 *
 * Split into init/frame for the sgxl sample harness (render ONE frame per call, no main loop);
 * all state/helpers are file-static. The sample itself is unchanged: read the 24-bit BMP header
 * + pixels straight from the file (no image library), upload it with glTexImage2D as
 * GL_RGB/GL_UNSIGNED_BYTE, enable GL_LINEAR filtering and draw it as a full-screen immediate-mode
 * quad (texcoords flipped because BMP rows are bottom-up).
 *
 * Asset: ux0:data/sgxl_samples/immediate_mode_texture/texture.bmp (960x544 24bpp, pixel data
 * offset 0x36, 1566720 byte payload). The original sample reads the 960*544*3 byte payload from
 * file offset 0x26 (16 bytes before the BMP's pixel-data offset, inside the BITMAPINFOHEADER);
 * that read offset is kept verbatim so the port matches the official sample's behaviour, and
 * the buffer is kept alive for the lifetime of the app like the original (never freed).
 * The BMP width/height fields at 0x12/0x16 are read with the same two 16-bit reads as the
 * original.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <kernel.h>
#include <vitaGL.h>
#include "sample_vgl_compat.h"

#define SAMPLE_TEXTURE_PATH "ux0:data/sgxl_samples/immediate_mode_texture/texture.bmp"

static const GLenum texture_format = GL_RGB;
static GLuint texture = 0;
static uint8_t *texture_buffer = 0;

int sample_immediate_mode_texture_init(void)
{
	SceUID fd;
	uint16_t w = 0;
	uint16_t h = 0;
	uint32_t data_size;
	uint8_t *buffer;

	/* Initializing graphics device */
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x100000)))
	{
		printf("sample_immediate_mode_texture: vglInit(0x100000) failed\n");
		return 1;
	}

	/* Loading BMP image to use as texture */
	fd = sceIoOpen(SAMPLE_TEXTURE_PATH, SCE_O_RDONLY, 0777);
	if (fd < 0)
	{
		printf("sample_immediate_mode_texture: cannot open %s (0x%08X)\n",
			SAMPLE_TEXTURE_PATH, (unsigned)fd);
		return 1;
	}
	if (sceIoLseek(fd, 0x12, SCE_SEEK_SET) != 0x12 ||
		sceIoRead(fd, &w, sizeof(uint16_t)) != (SceSSize)sizeof(uint16_t) ||
		sceIoLseek(fd, 0x16, SCE_SEEK_SET) != 0x16 ||
		sceIoRead(fd, &h, sizeof(uint16_t)) != (SceSSize)sizeof(uint16_t))
	{
		printf("sample_immediate_mode_texture: failed to read BMP header from %s\n",
			SAMPLE_TEXTURE_PATH);
		sceIoClose(fd);
		return 1;
	}
	if (w == 0 || h == 0)
	{
		printf("sample_immediate_mode_texture: invalid BMP dimensions %ux%u\n",
			(unsigned)w, (unsigned)h);
		sceIoClose(fd);
		return 1;
	}
	data_size = (uint32_t)w * (uint32_t)h * 3u;
	buffer = (uint8_t *)malloc((size_t)data_size);
	if (buffer == 0)
	{
		printf("sample_immediate_mode_texture: out of memory for %ux%u BMP (%u bytes)\n",
			(unsigned)w, (unsigned)h, (unsigned)data_size);
		sceIoClose(fd);
		return 1;
	}
	if (sceIoLseek(fd, 0x26, SCE_SEEK_SET) != 0x26 ||
		sceIoRead(fd, buffer, (SceSize)data_size) != (SceSSize)data_size)
	{
		printf("sample_immediate_mode_texture: failed to read %u BMP pixel bytes from %s\n",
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
	glTexImage2D(GL_TEXTURE_2D, 0, texture_format, w, h, 0, texture_format, GL_UNSIGNED_BYTE,
		texture_buffer);

	/* Enabling linear filtering on the texture */
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

	/* Enabling texturing */
	glEnable(GL_TEXTURE_2D);

	printf("sample_immediate_mode_texture: loaded texture.bmp (%ux%u, GL_RGB, %u bytes)\n",
		(unsigned)w, (unsigned)h, (unsigned)data_size);
	return 0;
}

void sample_immediate_mode_texture_frame(void)
{
	/* Clearing screen */
	glClear(GL_COLOR_BUFFER_BIT);

	/* Binding texture to use for the draw */
	glBindTexture(GL_TEXTURE_2D, texture);

	/* Drawing the texture with immediate mode (Note: BMP images are vertically flipped) */
	glBegin(GL_QUADS);
	glTexCoord2i(0, 1);
	glVertex3f(0.0f, 0.0f, 0.0f);
	glTexCoord2i(1, 1);
	glVertex3f(960.0f, 0.0f, 0.0f);
	glTexCoord2i(1, 0);
	glVertex3f(960.0f, 544.0f, 0.0f);
	glTexCoord2i(0, 0);
	glVertex3f(0.0f, 544.0f, 0.0f);
	glEnd();

	/* Performing buffer swap */
	vglSwapBuffers(GL_FALSE);
}
