/*
 * ETC1 texture decoder,
 * originally Copyright 2009 Google Inc., Apache License 2.0.
 * sgxl keeps every texture in A8B8G8R8, so compressed uploads are
 * decoded on the CPU once and then follow the normal texture path.
 */
#ifndef SGXL_UTIL_COMPRESSED_TEXTURE_H
#define SGXL_UTIL_COMPRESSED_TEXTURE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Decodes a full ETC1 (GL_ETC1_RGB8_OES) image into tightly packed RGBA8 (R,G,B,A bytes).
 * Returns 1 on success, 0 for invalid arguments. The output buffer must hold width*height*4
 * bytes. */
int sgxlDecodeEtc1ToRgba(const void *data, uint32_t width, uint32_t height, uint8_t *outRgba);

/* Decodes a GL_COMPRESSED_RGBA8_ETC2_EAC image (16-byte ETC2 colour + EAC alpha blocks) into
 * tightly packed RGBA8. Width/height must be multiples of 4. Returns 1 on success. */
int sgxlDecodeEtc2EacToRgba(const void *data, uint32_t width, uint32_t height, uint8_t *outRgba);

/* ATC decode flags (GL_AMD_compressed_ATC_texture): 0 = ATC_RGB (8-byte blocks),
 * 1 = ATC_RGBA_EXPLICIT_ALPHA, 2 = ATC_RGBA_INTERPOLATED_ALPHA (16-byte blocks). */
int sgxlDecodeAtcToRgba(const void *data, uint32_t width, uint32_t height, uint32_t mode,
	uint8_t *outRgba);

#ifdef __cplusplus
}
#endif

#endif /* SGXL_UTIL_COMPRESSED_TEXTURE_H */
