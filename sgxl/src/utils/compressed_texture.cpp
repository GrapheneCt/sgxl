#include "utils/compressed_texture.h"
#include "utils/eac_utils.h"

#include <stdlib.h>
#include <string.h>

typedef unsigned char etc1_byte;
typedef int etc1_bool;
typedef unsigned int etc1_uint32;

#define ETC1_ENCODED_BLOCK_SIZE 8
#define ETC1_DECODED_BLOCK_SIZE 48

extern "C"
{

// Copyright 2009 Google Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.


static const int kModifierTable[] = {
/* 0 */2, 8, -2, -8,
/* 1 */5, 17, -5, -17,
/* 2 */9, 29, -9, -29,
/* 3 */13, 42, -13, -42,
/* 4 */18, 60, -18, -60,
/* 5 */24, 80, -24, -80,
/* 6 */33, 106, -33, -106,
/* 7 */47, 183, -47, -183
};

static const int kLookup[8] = { 0, 1, 2, 3, -4, -3, -2, -1 };

static inline etc1_byte clamp(int x) {
    return (etc1_byte) (x >= 0 ? (x < 255 ? x : 255) : 0);
}

static inline int convert4To8(int b) {
    int c = b & 0xf;
    return (c << 4) | c;
}

static inline int convert5To8(int b) {
    int c = b & 0x1f;
    return (c << 3) | (c >> 2);
}

static inline int convert6To8(int b) {
    int c = b & 0x3f;
    return (c << 2) | (c >> 4);
}

static inline int divideBy255(int d) {
    return (d + 128 + (d >> 8)) >> 8;
}

static inline int convert8To4(int b) {
    int c = b & 0xff;
    return divideBy255(c * 15);
}

static inline int convert8To5(int b) {
    int c = b & 0xff;
    return divideBy255(c * 31);
}

static inline int convertDiff(int base, int diff) {
    return convert5To8((0x1f & base) + kLookup[0x7 & diff]);
}

static
void decode_subblock(etc1_byte* pOut, int r, int g, int b, const int* table,
        etc1_uint32 low, int second, int flipped) {
    int baseX = 0;
    int baseY = 0;
    if (second) {
        if (flipped) {
            baseY = 2;
        } else {
            baseX = 2;
        }
    }
    for (int i = 0; i < 8; i++) {
        int x, y;
        if (flipped) {
            x = baseX + (i >> 1);
            y = baseY + (i & 1);
        } else {
            x = baseX + (i >> 2);
            y = baseY + (i & 3);
        }
        int k = y + (x * 4);
        int offset = ((low >> k) & 1) | ((low >> (k + 15)) & 2);
        int delta = table[offset];
        etc1_byte* q = pOut + 3 * (x + 4 * y);
        *q++ = clamp(r + delta);
        *q++ = clamp(g + delta);
        *q++ = clamp(b + delta);
    }
}

// Input is an ETC1 compressed version of the data.
// Output is a 4 x 4 square of 3-byte pixels in form R, G, B
void etc1_decode_block(const etc1_byte* pIn, etc1_byte* pOut) {
    etc1_uint32 high = (pIn[0] << 24) | (pIn[1] << 16) | (pIn[2] << 8) | pIn[3];
    etc1_uint32 low = (pIn[4] << 24) | (pIn[5] << 16) | (pIn[6] << 8) | pIn[7];
    int r1, r2, g1, g2, b1, b2;
    if (high & 2) {
        // differential
        int rBase = high >> 27;
        int gBase = high >> 19;
        int bBase = high >> 11;
        r1 = convert5To8(rBase);
        r2 = convertDiff(rBase, high >> 24);
        g1 = convert5To8(gBase);
        g2 = convertDiff(gBase, high >> 16);
        b1 = convert5To8(bBase);
        b2 = convertDiff(bBase, high >> 8);
    } else {
        // not differential
        r1 = convert4To8(high >> 28);
        r2 = convert4To8(high >> 24);
        g1 = convert4To8(high >> 20);
        g2 = convert4To8(high >> 16);
        b1 = convert4To8(high >> 12);
        b2 = convert4To8(high >> 8);
    }
    int tableIndexA = 7 & (high >> 5);
    int tableIndexB = 7 & (high >> 2);
    const int* tableA = kModifierTable + tableIndexA * 4;
    const int* tableB = kModifierTable + tableIndexB * 4;
    int flipped = (high & 1) != 0;
    decode_subblock(pOut, r1, g1, b1, tableA, low, 0, flipped);
    decode_subblock(pOut, r2, g2, b2, tableB, low, 1, flipped);
}


// Decode an entire image.
// pIn - pointer to encoded data.
// pOut - pointer to the image data. Will be written such that the Red component of
//       pixel (x,y) is at pIn + pixelSize * x + stride * y + redOffset. Must be
//        large enough to store entire image.
int etc1_decode_image(const etc1_byte* pIn, etc1_byte* pOut,
        etc1_uint32 width, etc1_uint32 height,
        etc1_uint32 pixelSize, etc1_uint32 stride) {
    if (pixelSize < 2 || pixelSize > 3) {
        return -1;
    }
    etc1_byte block[ETC1_DECODED_BLOCK_SIZE];

    etc1_uint32 encodedWidth = (width + 3) & ~3;
    etc1_uint32 encodedHeight = (height + 3) & ~3;

    for (etc1_uint32 y = 0; y < encodedHeight; y += 4) {
        etc1_uint32 yEnd = height - y;
        if (yEnd > 4) {
            yEnd = 4;
        }
        for (etc1_uint32 x = 0; x < encodedWidth; x += 4) {
            etc1_uint32 xEnd = width - x;
            if (xEnd > 4) {
                xEnd = 4;
            }
            etc1_decode_block(pIn, block);
            pIn += ETC1_ENCODED_BLOCK_SIZE;
            for (etc1_uint32 cy = 0; cy < yEnd; cy++) {
                const etc1_byte* q = block + (cy * 4) * 3;
                etc1_byte* p = pOut + pixelSize * x + stride * (y + cy);
                if (pixelSize == 3) {
                    memcpy(p, q, xEnd * 3);
                } else {
                    for (etc1_uint32 cx = 0; cx < xEnd; cx++) {
                        etc1_byte r = *q++;
                        etc1_byte g = *q++;
                        etc1_byte b = *q++;
                        etc1_uint32 pixel = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
                        *p++ = (etc1_byte) pixel;
                        *p++ = (etc1_byte) (pixel >> 8);
                    }
                }
            }
        }
    }
    return 0;
}


int sgxlDecodeEtc1ToRgba(const void *data, uint32_t width, uint32_t height, uint8_t *outRgba)
{
	if (data == 0 || outRgba == 0 || width == 0u || height == 0u)
	{
		return 0;
	}
	const uint32_t pixelCount = width * height;
	uint8_t *rgb = (uint8_t *)malloc((size_t)pixelCount * 3u);
	if (rgb == 0)
	{
		return 0;
	}
	if (etc1_decode_image((const etc1_byte *)data, (etc1_byte *)rgb, width, height, 3u,
		width * 3u) != 0)
	{
		free(rgb);
		return 0;
	}
	for (uint32_t i = 0; i < pixelCount; i++)
	{
		outRgba[i * 4u + 0u] = rgb[i * 3u + 0u];
		outRgba[i * 4u + 1u] = rgb[i * 3u + 1u];
		outRgba[i * 4u + 2u] = rgb[i * 3u + 2u];
		outRgba[i * 4u + 3u] = 255u;
	}
	free(rgb);
	return 1;
}

}


extern "C" {

int sgxlDecodeEtc2EacToRgba(const void *data, uint32_t width, uint32_t height, uint8_t *outRgba)
{
	if (data == 0 || outRgba == 0 || width == 0u || height == 0u ||
		(width & 3u) != 0u || (height & 3u) != 0u)
	{
		return 0;
	}
	uint8_t *decoded = (uint8_t *)malloc((size_t)width * height * 4u);
	if (decoded == 0)
	{
		return 0;
	}
	eac_decode((uint8_t *)data, decoded, (int)width, (int)height, EAC_ETC2);
	// detex writes 32-bit ARGB words per texel; sgxl stores A8B8G8R8 memory order R,G,B,A.
	for (uint32_t i = 0; i < width * height; i++)
	{
		const uint32_t word = ((const uint32_t *)decoded)[i];
		outRgba[i * 4u + 0u] = (uint8_t)(word & 0xFFu);
		outRgba[i * 4u + 1u] = (uint8_t)((word >> 8u) & 0xFFu);
		outRgba[i * 4u + 2u] = (uint8_t)((word >> 16u) & 0xFFu);
		outRgba[i * 4u + 3u] = (uint8_t)((word >> 24u) & 0xFFu);
	}
	free(decoded);
	return 1;
}

static void atcDecodeBlock(const uint8_t *block, uint32_t mode, uint8_t *outRgba)
{
	const uint16_t color0 = (uint16_t)(block[0] | (block[1] << 8u));
	const uint16_t color1 = (uint16_t)(block[2] | (block[3] << 8u));
	const uint32_t indices = (uint32_t)block[4] | ((uint32_t)block[5] << 8u) |
		((uint32_t)block[6] << 16u) | ((uint32_t)block[7] << 24u);
	auto expand5 = [](uint32_t v) { return (uint8_t)((v << 3u) | (v >> 2u)); };
	auto expand6 = [](uint32_t v) { return (uint8_t)((v << 2u) | (v >> 4u)); };
	auto expandColour = [&](uint16_t colour, uint8_t out[3])
	{
		out[0] = expand5((colour >> 11u) & 0x1Fu);
		out[1] = expand6((colour >> 5u) & 0x3Fu);
		out[2] = expand5(colour & 0x1Fu);
	};
	uint8_t c0[3], c1[3];
	expandColour(color0, c0);
	expandColour(color1, c1);
	uint8_t colours[4][3];
	if ((color0 & 0x8000u) == 0u)
	{
		// Four-colour block: c0, c1, (2*c0+c1)/3, (c0+2*c1)/3.
		for (uint32_t c = 0u; c < 3u; c++)
		{
			colours[0][c] = c0[c];
			colours[1][c] = (uint8_t)((2u * c0[c] + c1[c]) / 3u);
			colours[2][c] = (uint8_t)((c0[c] + 2u * c1[c]) / 3u);
			colours[3][c] = c1[c];
		}
	}
	else
	{
		// Three-colour block: c1 with index 3, c0 with index 2, index 0 transparent black.
		for (uint32_t c = 0u; c < 3u; c++)
		{
			colours[0][c] = 0u;
			colours[1][c] = (uint8_t)(c0[c] - (c1[c] >> 2u));
			colours[2][c] = c0[c];
			colours[3][c] = c1[c];
		}
	}
	// Alpha part (only for the 16-byte ATC variants; the colour block is 8 bytes).
	uint8_t alphas[16];
	for (uint32_t i = 0u; i < 16u; i++) { alphas[i] = 255u; }
	if (mode == 1u)
	{
		// Explicit alpha: 4-bit alpha per texel (8 bytes, LSB first).
		for (uint32_t i = 0u; i < 16u; i++)
		{
			const uint32_t byte = block[8u + i / 2u];
			const uint32_t nibble = (i & 1u) != 0u ? (byte >> 4u) : (byte & 0xFu);
			alphas[i] = (uint8_t)(nibble * 17u);
		}
	}
	else if (mode == 2u)
	{
		// Interpolated alpha: alpha0/alpha1 + 3-bit indices.
		const uint32_t alpha0 = block[8];
		const uint32_t alpha1 = block[9];
		uint32_t alphaTable[8];
		if (alpha0 >= alpha1)
		{
			for (uint32_t i = 0u; i < 8u; i++)
			{
				alphaTable[i] = (alpha0 * (7u - i) + alpha1 * i + 3u) / 7u;
			}
		}
		else
		{
			for (uint32_t i = 0u; i < 6u; i++)
			{
				alphaTable[i] = (alpha0 * (5u - i) + alpha1 * i + 2u) / 5u;
			}
			alphaTable[6] = 0u;
			alphaTable[7] = 255u;
		}
		uint64_t alphaIndices = 0u;
		for (uint32_t i = 0u; i < 6u; i++)
		{
			alphaIndices |= (uint64_t)block[10u + i] << (8u * i);
		}
		for (uint32_t i = 0u; i < 16u; i++)
		{
			alphas[i] = (uint8_t)alphaTable[(alphaIndices >> (3u * i)) & 0x7u];
		}
	}
	for (uint32_t i = 0u; i < 16u; i++)
	{
		const uint32_t index = (indices >> (2u * i)) & 0x3u;
		uint8_t *pixel = outRgba + i * 4u;
		pixel[0] = colours[index][0];
		pixel[1] = colours[index][1];
		pixel[2] = colours[index][2];
		pixel[3] = alphas[i];
	}
}

int sgxlDecodeAtcToRgba(const void *data, uint32_t width, uint32_t height, uint32_t mode,
	uint8_t *outRgba)
{
	if (data == 0 || outRgba == 0 || width == 0u || height == 0u ||
		(width & 3u) != 0u || (height & 3u) != 0u || mode > 2u)
	{
		return 0;
	}
	const uint8_t *source = (const uint8_t *)data;
	const uint32_t blockBytes = mode == 0u ? 8u : 16u;
	const uint32_t blocksX = width / 4u;
	const uint32_t blocksY = height / 4u;
	uint8_t blockRgba[16 * 4];
	for (uint32_t by = 0u; by < blocksY; by++)
	{
		for (uint32_t bx = 0u; bx < blocksX; bx++)
		{
			atcDecodeBlock(source + (by * blocksX + bx) * blockBytes, mode, blockRgba);
			for (uint32_t y = 0u; y < 4u; y++)
			{
				for (uint32_t x = 0u; x < 4u; x++)
				{
					memcpy(outRgba + (((by * 4u + y) * width) + bx * 4u + x) * 4u,
						blockRgba + (y * 4u + x) * 4u, 4u);
				}
			}
		}
	}
	return 1;
}

}
