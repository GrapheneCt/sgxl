/*
 * Port of the official VitaGL sample immediate_mode_texture_compressed
 * (ref/vitagl and stuff/vitaGL/samples/immediate_mode_texture_compressed/main.c).
 *
 * Split into init/frame for the sgxl sample harness (render ONE frame per call, no main loop);
 * all state/helpers are file-static. The sample itself is unchanged: parse the PVR v3 header by
 * hand, allocate the image with vglMalloc (so it stays in GPU-visible memory, like the original
 * externalized-texture path), read the image payload and upload it with
 * glCompressedTexImage2D using the full original format switch, then draw it as a full-screen
 * immediate-mode quad.
 *
 * The official texture.pvr is a 960x544 PVR v3 file with format 0x06 (ETC1, payload 261120 bytes,
 * metadata 16 bytes), so the sampled call is:
 *     glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_ETC1_RGB8_OES, 960, 544, 0, 261120, ext_data)
 * All original PVRTC/S3TC/ETC1/ETC2 cases are preserved verbatim in the switch; only the
 * default branch now fails init instead of continuing with no texture.
 *
 * Asset: ux0:data/sgxl_samples/immediate_mode_texture_compressed/texture.pvr
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <vitaGL.h>
#include "sample_vgl_compat.h"

#define SAMPLE_TEXTURE_PATH "ux0:data/sgxl_samples/immediate_mode_texture_compressed/texture.pvr"

static GLuint texture = 0;
static uint32_t *ext_data = 0;

int sample_immediate_mode_texture_compressed_init(void)
{
	FILE *f;
	long file_size;
	uint32_t size;
	uint32_t metadata_size = 0;
	uint64_t format = 0;
	int width = 0;
	int height = 0;

	/* Initializing graphics device */
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x100000)))
	{
		printf("sample_immediate_mode_texture_compressed: vglInit(0x100000) failed\n");
		return 1;
	}

	/* Loading PVR image to use as texture */
	f = fopen(SAMPLE_TEXTURE_PATH, "rb");
	if (f == 0)
	{
		printf("sample_immediate_mode_texture_compressed: cannot open %s\n",
			SAMPLE_TEXTURE_PATH);
		return 1;
	}
	if (fseek(f, 0, SEEK_END) != 0)
	{
		printf("sample_immediate_mode_texture_compressed: fseek(END) failed on %s\n",
			SAMPLE_TEXTURE_PATH);
		fclose(f);
		return 1;
	}
	file_size = ftell(f);
	if (file_size < 0x34)
	{
		printf("sample_immediate_mode_texture_compressed: %s is too small (%ld bytes)\n",
			SAMPLE_TEXTURE_PATH, file_size);
		fclose(f);
		return 1;
	}
	size = (uint32_t)file_size - 0x34u;
	if (fseek(f, 0x08, SEEK_SET) != 0 || fread(&format, 1, 8, f) != 8)
	{
		printf("sample_immediate_mode_texture_compressed: failed to read PVR format\n");
		fclose(f);
		return 1;
	}
	if (fseek(f, 0x18, SEEK_SET) != 0 ||
		fread(&height, 1, 4, f) != 4 || fread(&width, 1, 4, f) != 4)
	{
		printf("sample_immediate_mode_texture_compressed: failed to read PVR dimensions\n");
		fclose(f);
		return 1;
	}
	if (fseek(f, 0x30, SEEK_SET) != 0 || fread(&metadata_size, 1, 4, f) != 4)
	{
		printf("sample_immediate_mode_texture_compressed: failed to read PVR metadata size\n");
		fclose(f);
		return 1;
	}
	if (width <= 0 || height <= 0 || metadata_size > size)
	{
		printf("sample_immediate_mode_texture_compressed: invalid PVR header "
			"(%dx%d, format=0x%llX, metadata=%u, payload=%u)\n",
			width, height, (unsigned long long)format, (unsigned)metadata_size,
			(unsigned)size);
		fclose(f);
		return 1;
	}
	size -= metadata_size;
	ext_data = (uint32_t *)vglMalloc(size);
	if (ext_data == 0)
	{
		printf("sample_immediate_mode_texture_compressed: vglMalloc(%u) failed\n",
			(unsigned)size);
		fclose(f);
		return 1;
	}
	if (fseek(f, (long)metadata_size, SEEK_CUR) != 0 || fread(ext_data, 1, size, f) != size)
	{
		printf("sample_immediate_mode_texture_compressed: failed to read %u PVR payload bytes\n",
			(unsigned)size);
		fclose(f);
		return 1;
	}
	fclose(f);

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
	switch (format)
	{
	case 0x00:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB_PVRTC_2BPPV1_IMG, width, height, 0, size, ext_data);
		break;
	case 0x01:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_PVRTC_2BPPV1_IMG, width, height, 0, size, ext_data);
		break;
	case 0x02:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB_PVRTC_4BPPV1_IMG, width, height, 0, size, ext_data);
		break;
	case 0x03:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_PVRTC_4BPPV1_IMG, width, height, 0, size, ext_data);
		break;
	case 0x04:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_PVRTC_2BPPV2_IMG, width, height, 0, size, ext_data);
		break;
	case 0x05:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_PVRTC_4BPPV2_IMG, width, height, 0, size, ext_data);
		break;
	case 0x06:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_ETC1_RGB8_OES, width, height, 0, size, ext_data);
		break;
	case 0x07:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, width, height, 0, size, ext_data);
		break;
	case 0x09:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, width, height, 0, size, ext_data);
		break;
	case 0x0B:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, width, height, 0, size, ext_data);
		break;
	case 0x17:
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA8_ETC2_EAC, width, height, 0, size, ext_data);
		break;
	default:
		printf("Unsupported externalized texture format (0x%llX).\n", (unsigned long long)format);
		vglFree(ext_data);
		ext_data = 0;
		return 1;
	}

	/* Enabling linear filtering on the texture */
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

	/* Enabling texturing */
	glEnable(GL_TEXTURE_2D);

	printf("sample_immediate_mode_texture_compressed: loaded texture.pvr (%ux%d, format=0x%llX, "
		"%u bytes)\n", width, height, (unsigned long long)format, (unsigned)size);
	return 0;
}

void sample_immediate_mode_texture_compressed_frame(void)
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
