#include "backend/texture_desc.h"
#include "backend/upload_convert.h"

#include "backend/half_float.h"
#include "sgxl/enums.h"
#include "sgxl/sgxl_hw_formats.h"
#include "utils/dbg.h"

#include <stdio.h>
#include <string.h>

namespace sgxl {

namespace {

const uint32_t kg_gxmCube = 0x40000000u;
const uint32_t kg_gxmFormatA8B8G8R8 = 0x0C000000u; // U8U8U8U8
// Block-compressed formats (GXM format word: base format bits 28:24, base-ext bit 31, component
// swizzle bits 14:12). SCE_GXM_TEXTURE_FORMAT_ETC1_1BGR == SCE_GXM_TEXTURE_BASE_FORMAT_ETC1
// == 0x84000000 exactly (the 1BGR variant has no extra swizzle bits; checked against the VitaSDK
// psp2/gxm.h enum, which matches ref/vita_re libgxm_es4/gxm_internal.h). ETC1 is a level-1
// (extended, base-ext bit set) format and is only supported by GXM after
// SCE_GXM_INITIALIZE_FLAG_EXTENDED_FORMAT; sgxl builds the hardware words directly, so the
// level-1 format table is implicitly used.
const uint32_t kg_gxmFormatEtc1_1BGR = 0x84000000u;
// GL compressed internal formats supported by the native hardware path (S3TC/DXT groups map to
// GXM UBC1/UBC2/UBC3; base format words from the VitaSDK psp2/gxm.h enum:
// UBC1_ABGR = 0x85000000, UBC2_ABGR = 0x86000000, UBC3_ABGR = 0x87000000).
const uint32_t kg_gxmFormatUbc1Abgr = 0x85000000u;
const uint32_t kg_gxmFormatUbc2Abgr = 0x86000000u;
const uint32_t kg_gxmFormatUbc3Abgr = 0x87000000u;
// RGTC (GLES3 RGTC1/RGTC2; VitaGL maps them to the GXM unsigned BC4/BC5 hardware formats).
// sRGB texture formats: the same hardware formats with the GXM gamma mode enabled in cw0
// (GAMMA_R = 0x08000000, ref/vita_re / vitaSDK SCE_GXM_TEXTURE_GAMMA_R; VitaGL uses
// vglSetTexGammaMode(SCE_GXM_TEXTURE_GAMMA_BGR), which aliases GAMMA_R).
const uint32_t kg_gxmGammaR = 0x08000000u;
const uint32_t kg_gxmFormatUbc4R = 0x88000000u; // BASE_FORMAT_UBC4 | SWIZZLE1_R (0)
const uint32_t kg_gxmFormatUbc5Gr = 0x8A000000u; // BASE_FORMAT_UBC5 | SWIZZLE2_GR (0)
// Native single/dual-channel textures (matches VitaGL: GL_LUMINANCE -> GXM L8,
// GL_LUMINANCE_ALPHA -> GXM A8L8, both LINEAR). Hardware formats: L8 = U8_1RRR (0x00005000),
// A8L8 = U8U8_GRRR (0x07002000).
const uint32_t kg_gxmFormatL8 = 0x00005000u;
const uint32_t kg_gxmFormatA8L8 = 0x07002000u;
// Native half-float texture: GXM F16F16F16F16_ABGR (BASE_FORMAT_F16F16F16F16 0x1B000000).
const uint32_t kg_gxmFormatF16Abgr = 0x1B000000u;

// Paletted texture internal formats (GL_OES_compressed_paletted_texture): P4 group GL_PALETTE4_RGB8_OES..GL_PALETTE4_RGB5_A1_OES,
// P8 group GL_PALETTE8_RGB8_OES..GL_PALETTE8_RGB5_A1_OES. Hardware formats: GXM P8_ABGR (0x95000000) / P4_ABGR (0x94000000).
const uint32_t kg_gxmFormatP8Abgr = 0x95000000u;
const uint32_t kg_gxmFormatP4Abgr = 0x94000000u;
// Compressed textures use the SWIZZLED texture type (block-compressed formats cannot be LINEAR;
// ref/vita_re libgxm_es4/texture.c rejects compressed formats for sceGxmTextureInitLinear).
const uint32_t kg_gxmLinear = 0x60000000u;
// SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY (PDS T1_TEXTYPE 5): swizzled layout with arbitrary
// width/height stored as width-1/height-1 in control word 1. VitaGL uses this type for every
// native ETC1 2D texture (vglInitSwizzledTexture), including non-power-of-two dimensions.
const uint32_t kg_gxmSwizzledArbitrary = 0xA0000000u;
const uint32_t kg_gxmNormalize = 0x80000000u;
const uint32_t kg_gxmUClamp = 2u;
const uint32_t kg_gxmVClamp = 2u;

// T0_MIPCLAMP field (word0 bits 20:17): max mip level for a chain, or 0 for a single-level
// texture (sgxl's single-level encoding; real VitaGL uses 0xF NOTMIPMAP).
uint32_t mipClampField(uint32_t levelCount)
{
	if (levelCount > 1u)
	{
		return (levelCount - 1u) & 0xFu;
	}
	return 0u;
}

uint32_t nearestPowerOfTwo(uint32_t value)
{
	uint32_t power = 1u;
	while (power < value && power < 4096u)
	{
		power <<= 1u;
	}
	return power;
}

uint32_t wrapMode(uint32_t glMode)
{
	switch (glMode)
	{
	case GL_REPEAT: return 0u;      // SCE_GXM_TEXTURE_ADDR_REPEAT
	case GL_CLAMP_TO_EDGE: return 2u; // SCE_GXM_TEXTURE_ADDR_CLAMP
	default: return 2u;
	}
}

uint32_t filterMode(uint32_t glFilter)
{
	return glFilter == GL_LINEAR ? 1u : 0u; // gxm LINEAR = 1, POINT = 0
}

// GL min-filter -> (base filter linear?, mip filter enabled?). The gxm sampler has a
// single MIP_FILTER bit (interpolate between mip levels, otherwise the nearest level is
// selected) plus the point/linear min filter for the within-level filter.

uint32_t minFilterMode(uint32_t glFilter)
{
	switch (glFilter)
	{
	case GL_NEAREST: return 0u;
	case GL_LINEAR: return 1u;
	case GL_NEAREST_MIPMAP_NEAREST: return 0u;
	case GL_LINEAR_MIPMAP_NEAREST: return 1u;
	case GL_NEAREST_MIPMAP_LINEAR: return 0u;
	case GL_LINEAR_MIPMAP_LINEAR: return 1u;
	default: return 1u;
	}
}

bool mipFilterEnabled(uint32_t glFilter)
{
	// The sampler has a single MIP_FILTER bit and hardware only uses the computed LOD (i.e.
	// selects a mip level at all) when that bit is set - a point/linear filter with the bit
	// clear always samples level 0. GLES2 distinguishes four mip min filters, but the gxm
	// sampler can only express "mipmapping enabled" + base filter, so enable the bit for all
	// four mip variants (nearest-mip variants are approximated by the interpolating mip
	// filter; the alternative would ignore mipmaps entirely and alias badly).
	return glFilter == GL_NEAREST_MIPMAP_NEAREST || glFilter == GL_LINEAR_MIPMAP_NEAREST ||
		glFilter == GL_NEAREST_MIPMAP_LINEAR || glFilter == GL_LINEAR_MIPMAP_LINEAR;
}

} // namespace

namespace {

uint8_t expand5(uint32_t value)
{
	return (uint8_t)((value << 3u) | (value >> 2u));
}

uint8_t expand6(uint32_t value)
{
	return (uint8_t)((value << 2u) | (value >> 4u));
}

uint8_t expand4(uint32_t value)
{
	return (uint8_t)((value << 4u) | value);
}

} // namespace

// IEEE 754 binary16 -> binary32 (for GL_HALF_FLOAT_OES uploads and OES_vertex_half_float).
float halfBitsToFloat(uint16_t half)
{
	const uint32_t sign = (uint32_t)(half & 0x8000u) << 16u;
	const uint32_t exponent = (half >> 10u) & 0x1Fu;
	uint32_t mantissa = half & 0x3FFu;
	uint32_t bits = 0u;
	if (exponent == 0u)
	{
		if (mantissa == 0u)
		{
			bits = sign;
		}
		else
		{
			int32_t shift = 0;
			while ((mantissa & 0x400u) == 0u) { mantissa <<= 1u; shift++; }
			mantissa &= 0x3FFu;
			bits = sign | ((uint32_t)(127 - 15 - shift) << 23u) | (mantissa << 13u);
		}
	}
	else if (exponent == 31u)
	{
		bits = sign | 0x7F800000u | (mantissa << 13u);
	}
	else
	{
		bits = sign | ((exponent + 127u - 15u) << 23u) | (mantissa << 13u);
	}
	float value = 0.0f;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

// Components per texel for the non-packed upload formats (RGBA/RGB/RED/L/ALPHA/LA/BGRA/ABGR).
uint32_t uploadFormatComponents(uint32_t format)
{
	switch (format)
	{
	case GL_RED:
	case GL_R8:
	case GL_LUMINANCE:
	case GL_ALPHA:
		return 1u;
	case GL_LUMINANCE_ALPHA:
	case GL_RG:
	case GL_RG8:
		return 2u;
	case GL_RGB:
	case GL_BGR:
		return 3u;
	default:
		return 4u;
	}
}

bool isFloatUploadType(uint32_t type)
{
	return type == GL_FLOAT || type == GL_HALF_FLOAT || type == GL_HALF_FLOAT_OES; // FLOAT / HALF_FLOAT / HALF_OES
}

bool isSupportedUploadFormat(uint32_t format, uint32_t type)
{
	if (type == GL_UNSIGNED_BYTE)
	{
		return format == GL_RGBA || format == GL_RGB || format == GL_RED ||
			format == GL_R8 || format == GL_RG || format == GL_RG8 ||
			format == GL_BGR || format == GL_LUMINANCE || format == GL_ALPHA ||
			format == GL_LUMINANCE_ALPHA || format == GL_BGRA ||
			format == GL_ABGR_EXT;
	}
	if (isFloatUploadType(type))
	{
		// GL_OES_texture_float / GL_OES_texture_half_float: CPU-converted to A8B8G8R8.
		return format == GL_RGBA || format == GL_RGB || format == GL_LUMINANCE ||
			format == GL_ALPHA || format == GL_LUMINANCE_ALPHA;
	}
	if (type == GL_UNSIGNED_SHORT_5_6_5)
	{
		return format == GL_RGB;
	}
	if (type == GL_UNSIGNED_SHORT_4_4_4_4 || type == GL_UNSIGNED_SHORT_5_5_5_1)
	{
		return format == GL_RGBA;
	}
	return false;
}

uint32_t alignTexturePitch(uint32_t width)
{
	// Textures use a tight RGBA8 row pitch (width * 4 bytes); no padding.
	return width * 4u;
}

bool compressedTextureFormatInfo(uint32_t internalFormat, CompressedFormatInfo *outInfo)
{
	if (outInfo == 0)
	{
		return false;
	}
	CompressedFormatInfo info;
	memset(&info, 0, sizeof(info));
	info.m_blockWidth = 4u;
	info.m_blockHeight = 4u;
	switch (internalFormat)
	{
	case GL_ETC1_RGB8_OES:
		info.m_hardware = true;
		info.m_byteSwapWords = true;
		info.m_blockBytes = 8u;
		info.m_hardwareFormat = kg_gxmFormatEtc1_1BGR;
		break;
	case GL_COMPRESSED_RGB_S3TC_DXT1_EXT:
	case GL_COMPRESSED_RGBA_S3TC_DXT1_EXT:
	case GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1:
		info.m_hardware = true;
		info.m_blockBytes = 8u;
		info.m_hardwareFormat = kg_gxmFormatUbc1Abgr;
		break;
	case GL_COMPRESSED_RGBA_S3TC_DXT3_EXT:
	case GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT3:
		info.m_hardware = true;
		info.m_blockBytes = 16u;
		info.m_hardwareFormat = kg_gxmFormatUbc2Abgr;
		break;
	case GL_COMPRESSED_RGBA_S3TC_DXT5_EXT:
	case GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5:
		info.m_hardware = true;
		info.m_blockBytes = 16u;
		info.m_hardwareFormat = kg_gxmFormatUbc3Abgr;
		break;
	case GL_COMPRESSED_RED_RGTC1:
		info.m_hardware = true;
		info.m_blockBytes = 8u;
		info.m_hardwareFormat = kg_gxmFormatUbc4R;
		break;
	case GL_COMPRESSED_RG_RGTC2:
		info.m_hardware = true;
		info.m_blockBytes = 16u;
		info.m_hardwareFormat = kg_gxmFormatUbc5Gr;
		break;
	case GL_COMPRESSED_RGB_PVRTC_4BPPV1_IMG:
		info.m_hardware = true;
		info.m_rawLevel = true;
		info.m_bitsPerPixel = 4u;
		info.m_hardwareFormat = SGXL_TEXTURE_FORMAT_PVRT4BPP_1BGR;
		break;
	case GL_COMPRESSED_RGB_PVRTC_2BPPV1_IMG:
		info.m_hardware = true;
		info.m_rawLevel = true;
		info.m_bitsPerPixel = 2u;
		info.m_hardwareFormat = SGXL_TEXTURE_FORMAT_PVRT2BPP_1BGR;
		break;
	case GL_COMPRESSED_RGBA_PVRTC_4BPPV1_IMG:
		info.m_hardware = true;
		info.m_rawLevel = true;
		info.m_bitsPerPixel = 4u;
		info.m_hardwareFormat = SGXL_TEXTURE_FORMAT_PVRT4BPP_ABGR;
		break;
	case GL_COMPRESSED_RGBA_PVRTC_2BPPV1_IMG:
		info.m_hardware = true;
		info.m_rawLevel = true;
		info.m_bitsPerPixel = 2u;
		info.m_hardwareFormat = SGXL_TEXTURE_FORMAT_PVRT2BPP_ABGR;
		break;
	case GL_COMPRESSED_RGBA_PVRTC_2BPPV2_IMG:
		info.m_hardware = true;
		info.m_blockWidth = 8u;
		info.m_blockHeight = 4u;
		info.m_blockBytes = 8u;
		info.m_hardwareFormat = SGXL_TEXTURE_FORMAT_PVRTII2BPP_ABGR;
		break;
	case GL_COMPRESSED_RGBA_PVRTC_4BPPV2_IMG:
		info.m_hardware = true;
		info.m_blockBytes = 8u;
		info.m_hardwareFormat = SGXL_TEXTURE_FORMAT_PVRTII4BPP_ABGR;
		break;
	case GL_COMPRESSED_RGBA8_ETC2_EAC: // CPU-decoded
		info.m_valid = true;
		info.m_blockBytes = 16u;
		*outInfo = info;
		return true;
	case GL_ATC_RGB_AMD: // CPU-decoded, 8-byte blocks
		info.m_valid = true;
		info.m_blockBytes = 8u;
		*outInfo = info;
		return true;
	case GL_ATC_RGBA_EXPLICIT_ALPHA_AMD: // ATC explicit alpha
	case GL_ATC_RGBA_INTERPOLATED_ALPHA_AMD: // ATC interpolated alpha
		info.m_valid = true;
		info.m_blockBytes = 16u;
		*outInfo = info;
		return true;
	default:
		return false;
	}
	info.m_valid = true;
	*outInfo = info;
	return true;
}

uint32_t compressedLevelBytesFor(const CompressedFormatInfo &info, uint32_t width,
	uint32_t height)
{
	if (width == 0u || height == 0u)
	{
		return 0u;
	}
	if (info.m_rawLevel)
	{
		// PVRTC V1: 4bpp levels are max(w,8)*max(h,8)/2 bytes, 2bpp max(w,16)*max(h,8)/4.
		const uint32_t blockWidth = info.m_bitsPerPixel == 2u ? 16u : 8u;
		const uint32_t blockHeight = 8u;
		const uint32_t levelWidth = width > blockWidth ? width : blockWidth;
		const uint32_t levelHeight = height > blockHeight ? height : blockHeight;
		return (levelWidth * levelHeight * info.m_bitsPerPixel) / 8u;
	}
	if (info.m_blockBytes == 0u)
	{
		return 0u;
	}
	return ((width + info.m_blockWidth - 1u) / info.m_blockWidth) *
		((height + info.m_blockHeight - 1u) / info.m_blockHeight) * info.m_blockBytes;
}

// --- ETC1 non-power-of-two ("arbitrary") native layout ---------------------------------------
//
// VitaGL uploads ETC1 with SCE_GXM_TEXTURE_FORMAT_ETC1_1BGR and
// SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY for GL_TEXTURE_2D at any size (textures.c ->
// gpu_alloc_compressed_texture -> SwizzleTexDataETC1). The SGX GPU User's Guide states that a
// swizzled-arbitrary texture uses the memory footprint of the same swizzled texture rounded up
// to the next power of two per dimension, so the allocation is POT-padded (1024x1024 pixels'
// worth, 256x256 blocks, for 960x544) while blocks are placed in Morton order at their actual
// coordinates.
// The ordinary native compressed path only accepts power-of-two dimensions (SWIZZLED with
// log2 sizes); this path covers block-aligned non-POT ETC1 with the hardware block layout
// (2x2 tile slots are [B00,B01,B10,B11]).
bool etc1ArbitraryLayout(uint32_t width, uint32_t height)
{
	if (width < 4u || height < 4u || (width & 3u) != 0u || (height & 3u) != 0u)
	{
		return false;
	}
	const bool potWidth = (width & (width - 1u)) == 0u;
	const bool potHeight = (height & (height - 1u)) == 0u;
	return !(potWidth && potHeight);
}

uint32_t etc1ArbitraryLevelBytes(uint32_t width, uint32_t height, uint32_t level)
{
	// Same chain as VitaGL gpu_get_compressed_mipchain_size()/gpu_get_compressed_mip_offset()
	// evaluated on the POT-rounded dimensions (minimum one 4x4 block = 8 bytes per level).
	const uint32_t potWidth = nearestPowerOfTwo(width);
	const uint32_t potHeight = nearestPowerOfTwo(height);
	uint32_t levelWidth = level < 32u ? (potWidth >> level) : 0u;
	uint32_t levelHeight = level < 32u ? (potHeight >> level) : 0u;
	if (levelWidth == 0u) { levelWidth = 1u; }
	if (levelHeight == 0u) { levelHeight = 1u; }
	return ((levelWidth + 3u) / 4u) * ((levelHeight + 3u) / 4u) * 8u;
}

namespace {

void copyBlockSwapped(uint8_t *destination, const uint8_t *source)
{
	// ETC1 blocks are two big-endian 32-bit words in the PVR payload; the hardware reads them
	// little-endian (VitaGL CopyETCBlock byte-swaps each word).
	for (uint32_t word = 0u; word < 2u; word++)
	{
		destination[word * 4u + 0u] = source[word * 4u + 3u];
		destination[word * 4u + 1u] = source[word * 4u + 2u];
		destination[word * 4u + 2u] = source[word * 4u + 1u];
		destination[word * 4u + 3u] = source[word * 4u + 0u];
	}
}

} // namespace

void swizzleEtc1ArbitraryLevel(uint8_t *destination, const uint8_t *source, uint32_t width,
	uint32_t height)
{
	if (destination == 0 || source == 0 || width == 0u || height == 0u)
	{
		return;
	}
	const uint32_t blocksX = (width + 3u) / 4u;
	const uint32_t blocksY = (height + 3u) / 4u;
	const uint32_t strideBlocks = blocksX;
	// VitaGL: tileSize = ALIGNBLOCK(MIN(nearest_po2(w), nearest_po2(h)), 4) blocks.
	const uint32_t alignedWidth = nearestPowerOfTwo(width);
	const uint32_t alignedHeight = nearestPowerOfTwo(height);
	const uint32_t tileSize = ((alignedWidth < alignedHeight ? alignedWidth : alignedHeight) + 3u) /
		4u;
	const uint32_t tileSizeSquared = tileSize * tileSize;
	auto blockAt = [&](uint32_t x, uint32_t y) -> const uint8_t *
	{
		return source + (size_t)(y * strideBlocks + x) * 8u;
	};
	if (((blocksX | blocksY) & 1u) == 0u)
	{
		// 2x2 block tile, stored in Morton element order [B00,B01,B10,B11] where Bxy is the
		// source block at tile offset (x,y). This is the layout the hardware expects (GPU User's
		// Guide: block-compressed blocks are stored in Morton order).
		const uint32_t xMask = 0xAAAAAAA8u | ~(tileSizeSquared - 1u);
		const uint32_t yMask = 0x55555554u | ~(tileSizeSquared - 1u);
		uint32_t yTwiddle = 0u;
		for (uint32_t yPos = 0u; yPos < blocksY; yPos += 2u)
		{
			uint32_t xTwiddle = 0u;
			for (uint32_t xPos = 0u; xPos < blocksX; xPos += 2u)
			{
				uint8_t *tile = destination +
					(size_t)(xTwiddle + yTwiddle) * 8u;
				copyBlockSwapped(tile + 0u * 8u, blockAt(xPos, yPos));
				copyBlockSwapped(tile + 1u * 8u, blockAt(xPos, yPos + 1u));
				copyBlockSwapped(tile + 2u * 8u, blockAt(xPos + 1u, yPos));
				copyBlockSwapped(tile + 3u * 8u, blockAt(xPos + 1u, yPos + 1u));
				xTwiddle = (xTwiddle - xMask) & xMask;
			}
			yTwiddle = (yTwiddle - yMask) & yMask;
		}
	}
	else
	{
		// 1x1 block path (odd block dimensions: e.g. mip levels such as 120x68 -> 30x17 blocks):
		// same byte swap and Morton element addressing as VitaGL SwizzleTexData1x1.
		const uint32_t xMask = 0xAAAAAAAAu | ~(tileSizeSquared - 1u);
		const uint32_t yMask = 0x55555555u | ~(tileSizeSquared - 1u);
		uint32_t yTwiddle = 0u;
		for (uint32_t yPos = 0u; yPos < blocksY; yPos++)
		{
			uint32_t xTwiddle = 0u;
			for (uint32_t xPos = 0u; xPos < blocksX; xPos++)
			{
				copyBlockSwapped(destination + (size_t)(xTwiddle + yTwiddle) * 8u,
					blockAt(xPos, yPos));
				xTwiddle = (xTwiddle - xMask) & xMask;
			}
			yTwiddle = (yTwiddle - yMask) & yMask;
		}
	}
}

bool palettedTextureHardwareInfo(uint32_t internalFormat, uint32_t *outBitsPerIndex,
	uint32_t *outHardwareFormat)
{
	if (internalFormat >= GL_PALETTE4_RGB8_OES && internalFormat <= GL_PALETTE4_RGB5_A1_OES)
	{
		if (outBitsPerIndex != 0) { *outBitsPerIndex = 4u; }
		if (outHardwareFormat != 0) { *outHardwareFormat = kg_gxmFormatP4Abgr; }
		return true;
	}
	if (internalFormat >= GL_PALETTE8_RGB8_OES && internalFormat <= GL_PALETTE8_RGB5_A1_OES)
	{
		if (outBitsPerIndex != 0) { *outBitsPerIndex = 8u; }
		if (outHardwareFormat != 0) { *outHardwareFormat = kg_gxmFormatP8Abgr; }
		return true;
	}
	return false;
}

uint32_t palettedLevelBytes(uint32_t width, uint32_t height, uint32_t bitsPerIndex)
{
	if (width == 0u || height == 0u)
	{
		return 0u;
	}
	const uint32_t alignedWidth = (width + 7u) & ~7u;
	return bitsPerIndex == 8u ? alignedWidth * height : (alignedWidth / 2u) * height;
}

// Native single/dual-channel storage for LUMINANCE/LUMINANCE_ALPHA/INTENSITY and
// GL_RED/GL_R8.
//
// GL_RED/GL_R8 use GXM U8_R (1 component, 1 bpp, LINEAR): U8_R supports the raw-Cg
// tex2D<float> 1-component query and matches the GL_RED colour-surface format
// (SCE_GXM_COLOR_FORMAT_U8_R = 0x80800000); an A8B8G8R8 backing makes tex2D<float> an
// invalid 1-component query on a 4-component texture and faults the GPU (SSAO lighting
// pass). GXM L8 (U8_1RRR) and A8L8 are texture-only formats with no matching colour
// surface, so LUMINANCE/LUMINANCE_ALPHA textures cannot be FBO colour targets.
bool singleChannelTextureHardwareInfo(uint32_t internalFormat, uint32_t type,
	uint32_t *outBytesPerPixel, uint32_t *outHardwareFormat)
{
	if (type != GL_UNSIGNED_BYTE)
	{
		return false;
	}
	if (internalFormat == GL_RED || internalFormat == GL_R8)
	{
		// Faithful VitaGL mapping: GL_RED/GL_R8 == GXM U8_R (1 component, 1 bpp, LINEAR).
		// U8_R supports the raw-Cg tex2D<float> 1-component query and matches the real
		// GL_RED colour-surface format (SCE_GXM_COLOR_FORMAT_U8_R = 0x80800000); an
		// A8B8G8R8 backing makes tex2D<float> an invalid 1-component query on a
		// 4-component texture and faults the GPU (SSAO lighting pass).
		if (outBytesPerPixel != 0) { *outBytesPerPixel = 1u; }
		if (outHardwareFormat != 0) { *outHardwareFormat = 0x00000000u; } // U8_R
		return true;
	}
	if (internalFormat == GL_LUMINANCE)
	{
		if (outBytesPerPixel != 0) { *outBytesPerPixel = 1u; }
		if (outHardwareFormat != 0) { *outHardwareFormat = kg_gxmFormatL8; }
		return true;
	}
	if (internalFormat == GL_LUMINANCE_ALPHA)
	{
		if (outBytesPerPixel != 0) { *outBytesPerPixel = 2u; }
		if (outHardwareFormat != 0) { *outHardwareFormat = kg_gxmFormatA8L8; }
		return true;
	}
	if (internalFormat == GL_INTENSITY) // GXM U8_RRRR
	{
		if (outBytesPerPixel != 0) { *outBytesPerPixel = 1u; }
		if (outHardwareFormat != 0) { *outHardwareFormat = 0x00003000u; }
		return true;
	}
	return false;
}

bool planarTextureHardwareInfo(uint32_t internalFormat, uint32_t *outHardwareFormat,
	uint32_t *outPlanarKind)
{
	// VitaGL VGL_YUV420P_* internal formats (also exposed as SGXL_YUV420P_*).
	uint32_t hardwareFormat = 0u;
	uint32_t kind = 0u;
	switch (internalFormat)
	{
	case SGXL_YUV420P_NV12_BT601: hardwareFormat = SGXL_TEXTURE_FORMAT_YVU420P2_CSC0; kind = 2u; break;
	case SGXL_YVU420P_NV21_BT601: hardwareFormat = SGXL_TEXTURE_FORMAT_YUV420P2_CSC0; kind = 2u; break;
	case SGXL_YUV420P_NV12_BT709: hardwareFormat = SGXL_TEXTURE_FORMAT_YVU420P2_CSC1; kind = 2u; break;
	case SGXL_YVU420P_NV21_BT709: hardwareFormat = SGXL_TEXTURE_FORMAT_YUV420P2_CSC1; kind = 2u; break;
	case SGXL_YUV420P_BT601: hardwareFormat = SGXL_TEXTURE_FORMAT_YUV420P3_CSC0; kind = 3u; break;
	case SGXL_YVU420P_BT601: hardwareFormat = SGXL_TEXTURE_FORMAT_YVU420P3_CSC0; kind = 3u; break;
	case SGXL_YUV420P_BT709: hardwareFormat = SGXL_TEXTURE_FORMAT_YUV420P3_CSC1; kind = 3u; break;
	case SGXL_YVU420P_BT709: hardwareFormat = SGXL_TEXTURE_FORMAT_YVU420P3_CSC1; kind = 3u; break;
	default:
		return false;
	}
	if (outHardwareFormat != 0) { *outHardwareFormat = hardwareFormat; }
	if (outPlanarKind != 0) { *outPlanarKind = kind; }
	return true;
}

void planarTexturePlaneSizes(uint32_t width, uint32_t height, uint32_t *outPlaneWidth,
	uint32_t *outPlaneHeight, uint32_t *outHalfPlaneWidth, uint32_t *outHalfPlaneHeight)
{
	auto nearestPot = [](uint32_t v) { uint32_t p = 1u; while (p < v && p < 4096u) { p <<= 1u; } return p; };
	const uint32_t planeWidth = nearestPot(width) < 8u ? 8u : nearestPot(width);
	const uint32_t planeHeight = nearestPot(height);
	uint32_t halfWidth = nearestPot(width / 2u);
	uint32_t halfHeight = nearestPot(height / 2u);
	if (halfWidth < 8u) { halfWidth = 8u; }
	if (halfHeight < 8u) { halfHeight = 8u; }
	if (outPlaneWidth != 0) { *outPlaneWidth = planeWidth; }
	if (outPlaneHeight != 0) { *outPlaneHeight = planeHeight; }
	if (outHalfPlaneWidth != 0) { *outHalfPlaneWidth = halfWidth; }
	if (outHalfPlaneHeight != 0) { *outHalfPlaneHeight = halfHeight; }
}

uint32_t planarTextureBytes(uint32_t width, uint32_t height)
{
	uint32_t planeWidth = 0u, planeHeight = 0u, halfWidth = 0u, halfHeight = 0u;
	planarTexturePlaneSizes(width, height, &planeWidth, &planeHeight, &halfWidth, &halfHeight);
	return planeWidth * planeHeight + halfWidth * halfHeight * 2u;
}

bool floatTextureHardwareInfo(uint32_t internalFormat, uint32_t type,
	uint32_t *outBytesPerPixel, uint32_t *outHardwareFormat)
{
	// Native float texture storage:
	//   - GL_RGBA16F (8 bpp, F16F16F16F16_ABGR) - the native storage for every GL float
	//     internal format (GL_RGB16F/GL_RGBA32F/GL_RGB32F are converted to it),
	//   - GL_R11F_G11F_B10F (4 bpp, F11F11F10_RGB) for GL_EXT_packed_float.
	// Both are LINEAR with rows padded to align8(width) texels and sampled as float.
	const bool rgba16f = internalFormat == GL_RGBA16F ||
		internalFormat == GL_RGB16F ||
		internalFormat == GL_RGBA32F ||
		internalFormat == GL_RGB32F;
	const bool packedFloat = internalFormat == GL_R11F_G11F_B10F;
	const bool df32m = internalFormat == kg_glDepthAliasF32m; // GXM DF32M / F32M_R
	if (!rgba16f && !packedFloat && !df32m)
	{
		return false;
	}
	if (df32m)
	{
		if (type != GL_FLOAT)
		{
			return false;
		}
		if (outBytesPerPixel != 0) { *outBytesPerPixel = 4u; }
		if (outHardwareFormat != 0) { *outHardwareFormat = SGXL_TEXTURE_FORMAT_F32M_R; }
		return true;
	}
	if (type != GL_HALF_FLOAT_OES && type != GL_FLOAT && type != GL_UNSIGNED_BYTE) // HALF_FLOAT / FLOAT / UBYTE
	{
		return false;
	}
	if (outBytesPerPixel != 0) { *outBytesPerPixel = rgba16f ? 8u : 4u; }
	if (outHardwareFormat != 0)
	{
		// F10F11F11_BGR = hardware memory layout B10G11R11F (PVR_PSP2 sgx543pixfmts.h
		// PVRSRV_PIXEL_FORMAT_B10G11R11F: TAG swizzle 0 = BGR).
		*outHardwareFormat = rgba16f ? kg_gxmFormatF16Abgr : SGXL_TEXTURE_FORMAT_F10F11F11_BGR;
	}
	return true;
}

bool floatTextureUploadInfo(uint32_t internalFormat, uint32_t format, uint32_t type,
	FloatTextureUploadInfo *outInfo)
{
	if (outInfo == 0)
	{
		return false;
	}
	if (internalFormat == kg_glDepthAliasF32m)
	{
		if (format != GL_RED || type != GL_FLOAT)
		{
			return false;
		}
		outInfo->m_storageFormat = kg_glDepthAliasF32m;
		outInfo->m_sourceComponents = 1u;
		outInfo->m_sourceComponentBytes = 4u;
		outInfo->m_hasAlpha = false;
		outInfo->m_rawCopy = true;
		return true;
	}
	const bool floatStorage = internalFormat == GL_RGBA16F ||
		internalFormat == GL_RGB16F || internalFormat == GL_RGBA32F ||
		internalFormat == GL_RGB32F;
	if (!floatStorage || (format != GL_RGBA && format != GL_RGB))
	{
		return false;
	}
	if (type != GL_HALF_FLOAT_OES && type != GL_FLOAT && type != GL_UNSIGNED_BYTE) // HALF / FLOAT / UBYTE
	{
		return false;
	}
	outInfo->m_storageFormat = GL_RGBA16F;
	outInfo->m_sourceComponents = format == GL_RGB ? 3u : 4u;
	outInfo->m_sourceComponentBytes = type == GL_HALF_FLOAT_OES ? 2u : (type == GL_FLOAT ? 4u : 1u);
	outInfo->m_hasAlpha = format == GL_RGBA;
	// GL_HALF_FLOAT_OES RGBA data is already the native RGBA16F texel layout.
	outInfo->m_rawCopy = internalFormat == GL_RGBA16F && type == GL_HALF_FLOAT_OES &&
		format == GL_RGBA;
	return true;
}

bool convertFloatUploadRow(const FloatTextureUploadInfo &info, uint32_t type, uint32_t width,
	const uint8_t *sourceRow, uint8_t *destRow)
{
	if (sourceRow == 0 || destRow == 0)
	{
		return false;
	}
	if (info.m_sourceComponents != 3u && info.m_sourceComponents != 4u)
	{
		return false;
	}
	for (uint32_t x = 0; x < width; x++)
	{
		float rgba[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
		for (uint32_t c = 0; c < info.m_sourceComponents; c++)
		{
			const uint8_t *component = sourceRow +
				((size_t)x * info.m_sourceComponents + c) * info.m_sourceComponentBytes;
			if (type == GL_HALF_FLOAT_OES)
			{
				uint16_t half = 0u;
				memcpy(&half, component, sizeof(half));
				rgba[c] = halfToFloat(half);
			}
			else if (type == GL_FLOAT)
			{
				memcpy(&rgba[c], component, sizeof(float));
			}
			else if (type == GL_UNSIGNED_BYTE)
			{
				rgba[c] = (float)*component / 255.0f;
			}
			else
			{
				return false;
			}
		}
		uint16_t *pixel = (uint16_t *)(destRow + (size_t)x * 8u);
		for (uint32_t c = 0; c < 4u; c++)
		{
			pixel[c] = floatToHalf(rgba[c]);
		}
	}
	return true;
}

bool encodeTextureHardware(const TextureDesc &desc, GpuAddress deviceAddress,
	TextureHardwareDesc *out)
{
	// GL textures describe their full mip chain in m_levels; a mip count > 1 is valid and
	// encoded in T0_MIPCLAMP. Rejecting it would leave every glTexImage2D texture
	// uncreated and sampler draws would run with no texture state.
	const bool cube = desc.m_target == GL_TEXTURE_CUBE_MAP;
	// Native block-compressed textures (ETC1, DXT1/DXT3/DXT5): SWIZZLED texture type, POT
	// dimensions. Block data is swizzled per the PVR twiddle rules and (for ETC1) each 32-bit
	// block word is byte-swapped; the hardware reads compressed blocks little-endian.
	CompressedFormatInfo compressedInfo;
	if (compressedTextureFormatInfo(desc.m_internalFormat, &compressedInfo) &&
		compressedInfo.m_hardware)
	{
		if (out == 0 || (desc.m_target != GL_TEXTURE_2D && !cube) || desc.m_width == 0 ||
			desc.m_height == 0)
		{
			return false;
		}
		// Non-power-of-two ETC1: SWIZZLED_ARBITRARY descriptor (width-1/height-1) with the
		// POT-padded level chain and correct Morton block placement (see
		// etc1ArbitraryLayout/swizzleEtc1ArbitraryLevel). Other native formats keep the
		// power-of-two SWIZZLED encoding; non-POT ETC1 cubes take the CPU cube path.
		if (!cube && desc.m_internalFormat == GL_ETC1_RGB8_OES &&
			etc1ArbitraryLayout(desc.m_width, desc.m_height))
		{
			const uint32_t format = compressedInfo.m_hardwareFormat;
			uint32_t levelCount = desc.m_levels > 1u
				? (desc.m_levels > 13u ? 13u : desc.m_levels) : 1u;
			uint32_t chainBytes = 0u;
			uint32_t level0Bytes = 0u;
			for (uint32_t level = 0u; level < levelCount; level++)
			{
				const uint32_t levelBytes = etc1ArbitraryLevelBytes(desc.m_width,
					desc.m_height, level);
				if (level == 0u) { level0Bytes = levelBytes; }
				chainBytes += levelBytes;
			}
			out->m_pitchBytes = level0Bytes;
			out->m_sizeBytes = chainBytes;
			out->m_controlWords[0] = mipClampField(levelCount) << 17 | 0x1Fu << 21 |
				kg_gxmUClamp << 6 | kg_gxmVClamp << 3 | (format & 0x80000000u);
			out->m_controlWords[1] = (desc.m_height - 1u) | kg_gxmSwizzledArbitrary |
				((desc.m_width - 1u) << 12u) | (format & 0x1F000000u);
			out->m_controlWords[2] = deviceAddress & 0xFFFFFFFCu;
			out->m_controlWords[3] = ((format & 0x7000u) << 16u) | 0x80000000u;
			return true;
		}
		if (((desc.m_width & (desc.m_width - 1u)) != 0u) ||
			((desc.m_height & (desc.m_height - 1u)) != 0u) || desc.m_width < 4u ||
			desc.m_height < 4u)
		{
			// SWIZZLED textures require power-of-two dimensions; smaller/odd textures take
			// the CPU decode fallback path.
			return false;
		}
		if (cube && desc.m_width != desc.m_height)
		{
			return false;
		}
		const uint32_t format = compressedInfo.m_hardwareFormat;
		uint32_t levelCount = desc.m_levels > 1u
			? (desc.m_levels > 13u ? 13u : desc.m_levels) : 1u;
		uint32_t chainBytes = 0u;
		uint32_t level0Bytes = 0u;
		uint32_t levelWidth = desc.m_width;
		uint32_t levelHeight = desc.m_height;
		for (uint32_t level = 0; level < levelCount; level++)
		{
			const uint32_t levelBytes = compressedLevelBytesFor(compressedInfo, levelWidth,
				levelHeight);
			if (level == 0u) { level0Bytes = levelBytes; }
			chainBytes += levelBytes;
			if (levelWidth > 1u) { levelWidth >>= 1u; }
			if (levelHeight > 1u) { levelHeight >>= 1u; }
		}
		out->m_pitchBytes = level0Bytes;
		out->m_sizeBytes = chainBytes;
		const bool sRGBCompressed = desc.m_internalFormat == GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1 ||
			desc.m_internalFormat == GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT3 ||
			desc.m_internalFormat == GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5;
		out->m_controlWords[0] = mipClampField(levelCount) << 17 | 0x1Fu << 21 |
			kg_gxmUClamp << 6 | kg_gxmVClamp << 3 | (format & 0x80000000u) |
			(sRGBCompressed ? kg_gxmGammaR : 0u);
		uint32_t log2Width = 0u;
		uint32_t log2Height = 0u;
		while ((1u << log2Width) < desc.m_width) { log2Width++; }
		while ((1u << log2Height) < desc.m_height) { log2Height++; }
		out->m_controlWords[1] = log2Height | (format & 0x1F000000u) |
			(log2Width << 16u) | (cube ? kg_gxmCube : 0u);
		out->m_controlWords[2] = deviceAddress & 0xFFFFFFFCu;
		out->m_controlWords[3] = ((format & 0x7000u) << 16u) | 0x80000000u;
		return true;
	}
	uint32_t planarFormat = 0u;
	uint32_t planarKind = 0u;
	if (planarTextureHardwareInfo(desc.m_internalFormat, &planarFormat, &planarKind))
	{
		(void)planarKind;
		if (out == 0 || desc.m_target != GL_TEXTURE_2D || desc.m_width == 0 ||
			desc.m_height == 0)
		{
			return false;
		}
		out->m_pitchBytes = desc.m_width;
		out->m_sizeBytes = planarTextureBytes(desc.m_width, desc.m_height);
		out->m_controlWords[0] = 0x1Fu << 21 | kg_gxmUClamp << 6 | kg_gxmVClamp << 3 |
			(planarFormat & 0x80000000u);
		out->m_controlWords[1] = (desc.m_height - 1u) | kg_gxmLinear |
			(desc.m_width - 1u) << 12 | (planarFormat & 0x1F000000u);
		out->m_controlWords[2] = deviceAddress & 0xFFFFFFFCu;
		out->m_controlWords[3] = ((planarFormat & 0x7000u) << 16u) | 0x80000000u;
		return true;
	}
	uint32_t floatBpp = 0u;
	uint32_t floatFormat = 0u;
	if (floatTextureHardwareInfo(desc.m_internalFormat, desc.m_type, &floatBpp, &floatFormat))
	{
		if (out == 0 || desc.m_target != GL_TEXTURE_2D || desc.m_width == 0 ||
			desc.m_height == 0)
		{
			return false;
		}
		const uint32_t pitch = ((desc.m_width + 7u) & ~7u) * floatBpp;
		const uint32_t levelCount = desc.m_levels > 1u
			? (desc.m_levels > 13u ? 13u : desc.m_levels) : 1u;
		uint32_t chainBytes = 0u;
		uint32_t levelWidth = desc.m_width;
		uint32_t levelHeight = desc.m_height;
		for (uint32_t level = 0; level < levelCount; level++)
		{
			chainBytes += (((levelWidth + 7u) & ~7u) * floatBpp) * levelHeight;
			if (levelWidth > 1u) { levelWidth >>= 1u; }
			if (levelHeight > 1u) { levelHeight >>= 1u; }
		}
		out->m_pitchBytes = pitch;
		out->m_sizeBytes = chainBytes;
		out->m_controlWords[0] = mipClampField(levelCount) << 17 | 0x1Fu << 21 |
			kg_gxmUClamp << 6 | kg_gxmVClamp << 3 | (floatFormat & 0x80000000u);
		out->m_controlWords[1] = (desc.m_height - 1u) | kg_gxmLinear |
			(desc.m_width - 1u) << 12 | (floatFormat & 0x1F000000u);
		out->m_controlWords[2] = deviceAddress & 0xFFFFFFFCu;
		// F16 formats use the ARGB TAG swizzle (PDS_DOUTT3_SWIZ_ARGB = 1 << 28) on SGX543:
		// PVR_PSP2 sgx543pixfmts.h maps ABGR16F to TAG {., TEXFORMAT_F16F16F16F16, .,
		// SWIZ_ARGB} and PBE {EXTMODE2_F16F16F16F16 | SWIZ_ARGB}. The GXM texture-format
		// swizzle bits (0x7000) are 0 for the ABGR variant, so add the ARGB bit explicitly.
		out->m_controlWords[3] = ((floatFormat & 0x7000u) << 16u) | 0x80000000u;
		return true;
	}
	uint32_t singleChannelBpp = 0u;
	uint32_t singleChannelFormat = 0u;
	if (singleChannelTextureHardwareInfo(desc.m_internalFormat, desc.m_type, &singleChannelBpp,
		&singleChannelFormat))
	{
		if (out == 0 || desc.m_target != GL_TEXTURE_2D || desc.m_width == 0 ||
			desc.m_height == 0)
		{
			return false;
		}
		const uint32_t pitch = ((desc.m_width + 7u) & ~7u) * singleChannelBpp;
		const uint32_t levelCount = desc.m_levels > 1u
			? (desc.m_levels > 13u ? 13u : desc.m_levels) : 1u;
		uint32_t chainBytes = 0u;
		uint32_t levelWidth = desc.m_width;
		uint32_t levelHeight = desc.m_height;
		for (uint32_t level = 0; level < levelCount; level++)
		{
			chainBytes += (((levelWidth + 7u) & ~7u) * singleChannelBpp) * levelHeight;
			if (levelWidth > 1u) { levelWidth >>= 1u; }
			if (levelHeight > 1u) { levelHeight >>= 1u; }
		}
		out->m_pitchBytes = pitch;
		out->m_sizeBytes = chainBytes;
		out->m_controlWords[0] = mipClampField(levelCount) << 17 | 0x1Fu << 21 |
			kg_gxmUClamp << 6 | kg_gxmVClamp << 3 | (singleChannelFormat & 0x80000000u);
		out->m_controlWords[1] = (desc.m_height - 1u) | kg_gxmLinear |
			(desc.m_width - 1u) << 12 | (singleChannelFormat & 0x1F000000u);
		out->m_controlWords[2] = deviceAddress & 0xFFFFFFFCu;
		out->m_controlWords[3] = ((singleChannelFormat & 0x7000u) << 16u) | 0x80000000u;
		return true;
	}
	uint32_t palettedBits = 0u;
	uint32_t palettedFormat = 0u;
	if (palettedTextureHardwareInfo(desc.m_internalFormat, &palettedBits, &palettedFormat))
	{
		if (out == 0 || desc.m_target != GL_TEXTURE_2D || desc.m_width == 0 ||
			desc.m_height == 0)
		{
			return false;
		}
		const uint32_t levelCount = desc.m_levels > 1u
			? (desc.m_levels > 13u ? 13u : desc.m_levels) : 1u;
		uint32_t chainBytes = 0u;
		uint32_t levelWidth = desc.m_width;
		uint32_t levelHeight = desc.m_height;
		for (uint32_t level = 0; level < levelCount; level++)
		{
			chainBytes += palettedLevelBytes(levelWidth, levelHeight, palettedBits);
			if (levelWidth > 1u) { levelWidth >>= 1u; }
			if (levelHeight > 1u) { levelHeight >>= 1u; }
		}
		out->m_pitchBytes = palettedLevelBytes(desc.m_width, desc.m_height, palettedBits);
		out->m_sizeBytes = chainBytes;
		out->m_controlWords[0] = mipClampField(levelCount) << 17 | 0x1Fu << 21 |
			kg_gxmUClamp << 6 | kg_gxmVClamp << 3 | (palettedFormat & 0x80000000u);
		out->m_controlWords[1] = (desc.m_height - 1u) | kg_gxmLinear |
			(desc.m_width - 1u) << 12 | (palettedFormat & 0x1F000000u);
		out->m_controlWords[2] = deviceAddress & 0xFFFFFFFCu;
		// Control word 3: palette address in bits 25:0 (64-byte aligned, stored >>6 - see
		// ref/vita_re libgxm_es4/texture.c sceGxmTextureSetPalette) plus the component
		// swizzle/normalize bits.
		out->m_controlWords[3] = ((palettedFormat & 0x7000u) << 16u) | 0x80000000u |
			((desc.m_paletteAddress >> 6u) & 0x03FFFFFFu);
		return true;
	}
	if (out == 0 || (desc.m_target != GL_TEXTURE_2D && !cube) || desc.m_width == 0 ||
		desc.m_height == 0 || !isSupportedUploadFormat(desc.m_format, desc.m_type))
	{
		return false;
	}
	if (cube && (desc.m_width != desc.m_height ||
		((desc.m_width & (desc.m_width - 1u)) != 0u)))
	{
		// The hardware cube type uses log2 size fields: power-of-two square faces only.
		return false;
	}
	// Destination is always A8B8G8R8 (4 bytes/pixel); RGB source rows are expanded.
	out->m_pitchBytes = alignTexturePitch(desc.m_width);
	out->m_sizeBytes = out->m_pitchBytes * desc.m_height;
	// T0_MIPCLAMP (bits 20:17) = max mip level (mipCount-1); a single-level texture uses 0
	// (sgxl's single-level encoding; real VitaGL uses 0xF NOTMIPMAP).
	const uint32_t levelCount = desc.m_levels > 1u
		? (desc.m_levels > 13u ? 13u : desc.m_levels) : 1u;
	const bool sRGBBase = desc.m_internalFormat == GL_SRGB ||
		desc.m_internalFormat == GL_SRGB8 ||
		desc.m_internalFormat == GL_SRGB_ALPHA ||
		desc.m_internalFormat == GL_SRGB8_ALPHA8;
	out->m_controlWords[0] = mipClampField(levelCount) << 17 | 0x1Fu << 21 |
		kg_gxmUClamp << 6 | kg_gxmVClamp << 3 | (sRGBBase ? kg_gxmGammaR : 0u);
	if (cube)
	{
		// Cube type: log2(width) in bits 19:16, log2(height) in bits 3:0 (gxm
		// sceGxmTextureInitCube layout; the face data is stored swizzled by the backend).
		uint32_t log2Width = 0u;
		uint32_t log2Height = 0u;
		while ((1u << log2Width) < desc.m_width) { log2Width++; }
		while ((1u << log2Height) < desc.m_height) { log2Height++; }
		out->m_controlWords[1] = (kg_gxmFormatA8B8G8R8 & 0x1F000000u) | kg_gxmCube |
			log2Height | (log2Width << 16u);
	}
	else
	{
		out->m_controlWords[1] = (desc.m_height - 1u) | kg_gxmLinear |
			(desc.m_width - 1u) << 12 | (kg_gxmFormatA8B8G8R8 & 0x1F000000u);
	}
	out->m_controlWords[2] = deviceAddress & 0xFFFFFFFCu;
	out->m_controlWords[3] = (kg_gxmFormatA8B8G8R8 & 0x7000u) << 16 | kg_gxmNormalize;
	return true;
}

bool encodeTextureSampler(const TextureDesc &desc, uint32_t minFilter, uint32_t magFilter,
	uint32_t wrapS, uint32_t wrapT, uint32_t outWords[4])
{
	if (outWords == 0)
	{
		return false;
	}
	TextureHardwareDesc base;
	if (!encodeTextureHardware(desc, 0u, &base))
	{
		return false;
	}
	outWords[0] = base.m_controlWords[0] & ~(0x3u << 10) & ~(0x3u << 12) &
		~(0x7u << 3) & ~(0x7u << 6) & ~0x200u;
	outWords[0] |= minFilterMode(minFilter) << 10 | filterMode(magFilter) << 12 |
		(mipFilterEnabled(minFilter) ? 0x200u : 0u) |
		wrapMode(wrapT) << 3 | wrapMode(wrapS) << 6;
	outWords[1] = base.m_controlWords[1];
	outWords[2] = base.m_controlWords[2];
	outWords[3] = base.m_controlWords[3];
	return true;
}

bool copyTextureUpload(const TextureUploadDesc &upload, const TextureDesc &desc,
	uint8_t *destination, uint32_t destinationPitchBytes)
{
	// Source format/type come from the upload request (e.g. a GL_BGR glTexSubImage2D
	// on a texture created with GL_RGB); the descriptor only owns destination geometry and
	// storage. Fall back to the descriptor for callers that leave the upload fields unset.
	const uint32_t sourceFormat = upload.m_format != 0u ? upload.m_format : desc.m_format;
	const uint32_t sourceType = upload.m_type != 0u ? upload.m_type : desc.m_type;
	if (destination == 0 || upload.m_data == 0)
	{
		return false;
	}
	if (!isSupportedUploadFormat(sourceFormat, sourceType))
	{
		return false;
	}
	// The destination view describes ONE level of the texture: reject uploads that start
	// outside it or extend past its size instead of writing past the arena block.
	if (upload.m_xoffset < 0 || upload.m_yoffset < 0 || upload.m_width == 0u ||
		upload.m_height == 0u ||
		(uint32_t)upload.m_xoffset + upload.m_width > desc.m_width ||
		(uint32_t)upload.m_yoffset + upload.m_height > desc.m_height)
	{
		return false;
	}
	uint32_t sourceBpp = 4u;
	switch (sourceType)
	{
	case GL_UNSIGNED_SHORT_5_6_5:
	case GL_UNSIGNED_SHORT_4_4_4_4:
	case GL_UNSIGNED_SHORT_5_5_5_1:
		sourceBpp = 2u;
		break;
	default:
		if (isFloatUploadType(sourceType))
		{
			const uint32_t componentBytes = sourceType == GL_FLOAT ? 4u : 2u;
			sourceBpp = uploadFormatComponents(sourceFormat) * componentBytes;
		}
		else if (sourceFormat == GL_RGB || sourceFormat == GL_BGR)
		{
			sourceBpp = 3u;
		}
		else if (sourceFormat == GL_RED || sourceFormat == GL_R8 ||
			sourceFormat == GL_LUMINANCE || sourceFormat == GL_ALPHA)
		{
			sourceBpp = 1u;
		}
		else if (sourceFormat == GL_LUMINANCE_ALPHA || sourceFormat == GL_RG ||
			sourceFormat == GL_RG8)
		{
			sourceBpp = 2u;
		}
		break;
	}
	const uint32_t rowBytes = upload.m_width * sourceBpp;
	// RGBA8888 is already the destination A8B8G8R8 memory order: copy whole rows with the
	// (NEON-optimised) stdlib memcpy instead of a per-pixel byte loop. The destination texture
	// arena is uncached, where a 4-byte-per-iteration loop costs ~36 ms for a 384x384 level.
	if (sourceType == GL_UNSIGNED_BYTE && sourceFormat == GL_RGBA)
	{
		for (uint32_t row = 0; row < upload.m_height; row++)
		{
			const uint8_t *source = (const uint8_t *)upload.m_data + (size_t)row * rowBytes;
			uint8_t *target = destination +
				(upload.m_yoffset + row) * destinationPitchBytes + upload.m_xoffset * 4u;
			memcpy(target, source, (size_t)upload.m_width * 4u);
		}
		return true;
	}
	// BGRA/ABGR byte-order conversions: NEON row converter into the uncached destination.
	if (sourceType == GL_UNSIGNED_BYTE &&
		(sourceFormat == GL_BGRA || sourceFormat == GL_ABGR_EXT))
	{
		const bool abgr = sourceFormat == GL_ABGR_EXT;
		for (uint32_t row = 0; row < upload.m_height; row++)
		{
			const uint8_t *source = (const uint8_t *)upload.m_data + (size_t)row * rowBytes;
			uint8_t *target = destination +
				(upload.m_yoffset + row) * destinationPitchBytes + upload.m_xoffset * 4u;
			if (abgr)
			{
				backend::convertUploadRowAbgr(source, target, upload.m_width);
			}
			else
			{
				backend::convertUploadRowBgra(source, target, upload.m_width);
			}
		}
		return true;
	}
	for (uint32_t row = 0; row < upload.m_height; row++)
	{
		const uint8_t *source = (const uint8_t *)upload.m_data + row * rowBytes;
		uint8_t *target = destination +
			(upload.m_yoffset + row) * destinationPitchBytes + upload.m_xoffset * 4u;
		for (uint32_t col = 0; col < upload.m_width; col++)
		{
			const uint8_t *pixel = source + col * sourceBpp;
			uint8_t *out = target + col * 4u;
			if (sourceType == GL_UNSIGNED_SHORT_5_6_5)
			{
				const uint32_t packed = (uint32_t)pixel[0] | ((uint32_t)pixel[1] << 8u);
				out[0] = expand5((packed >> 11u) & 0x1Fu);
				out[1] = expand6((packed >> 5u) & 0x3Fu);
				out[2] = expand5(packed & 0x1Fu);
				out[3] = 0xFFu;
			}
			else if (sourceType == GL_UNSIGNED_SHORT_4_4_4_4)
			{
				const uint32_t packed = (uint32_t)pixel[0] | ((uint32_t)pixel[1] << 8u);
				out[0] = expand4((packed >> 12u) & 0xFu);
				out[1] = expand4((packed >> 8u) & 0xFu);
				out[2] = expand4((packed >> 4u) & 0xFu);
				out[3] = expand4(packed & 0xFu);
			}
			else if (sourceType == GL_UNSIGNED_SHORT_5_5_5_1)
			{
				const uint32_t packed = (uint32_t)pixel[0] | ((uint32_t)pixel[1] << 8u);
				out[0] = expand5((packed >> 11u) & 0x1Fu);
				out[1] = expand5((packed >> 6u) & 0x1Fu);
				out[2] = expand5((packed >> 1u) & 0x1Fu);
				out[3] = (packed & 1u) != 0u ? 0xFFu : 0x00u;
			}
			else if (isFloatUploadType(sourceType))
			{
				// GL_OES_texture_float / GL_OES_texture_half_float: clamp to [0,1] and store
				// as 8-bit (VitaGL also lowers float textures to 8-bit when not RGBA16F).
				const uint32_t components = uploadFormatComponents(sourceFormat);
				float rgba[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
				for (uint32_t c = 0; c < components; c++)
				{
					if (sourceType == GL_FLOAT)
					{
						memcpy(&rgba[c], pixel + c * 4u, sizeof(float));
					}
					else
					{
						uint16_t half = (uint16_t)(pixel[c * 2u] | (pixel[c * 2u + 1u] << 8u));
						rgba[c] = halfBitsToFloat(half);
					}
				}
				float outR = rgba[0];
				float outG = rgba[1];
				float outB = rgba[2];
				float outA = rgba[3];
				if (sourceFormat == GL_LUMINANCE)
				{
					outG = outB = outR;
					outA = 1.0f;
				}
				else if (sourceFormat == GL_ALPHA)
				{
					outR = outG = outB = 0.0f;
					outA = rgba[0];
				}
				else if (sourceFormat == GL_LUMINANCE_ALPHA)
				{
					outG = outB = outR;
					outA = rgba[1];
				}
				else if (sourceFormat == GL_RGB)
				{
					outA = 1.0f;
				}
				auto toByte = [](float value)
				{
					if (value <= 0.0f) { return (uint8_t)0; }
					if (value >= 1.0f) { return (uint8_t)255; }
					return (uint8_t)(value * 255.0f + 0.5f);
				};
				out[0] = toByte(outR);
				out[1] = toByte(outG);
				out[2] = toByte(outB);
				out[3] = toByte(outA);
			}
			else if (sourceFormat == GL_ABGR_EXT)
			{
				out[0] = pixel[3];
				out[1] = pixel[2];
				out[2] = pixel[1];
				out[3] = pixel[0];
			}
			else if (sourceFormat == GL_RED || sourceFormat == GL_R8)
			{
				// GL_RED/GL_R8 upload into A8B8G8R8 storage: expand to (R, 0, 0, 1), so
				// sampling returns R in the red channel with G/B=0 and A=1. This fallback
				// covers destinations that are not native U8_R single-channel textures.
				out[0] = pixel[0];
				out[1] = 0u;
				out[2] = 0u;
				out[3] = 0xFFu;
			}
			else if (sourceFormat == GL_RG || sourceFormat == GL_RG8)
			{
				// GL_RG/GL_RG8 upload: expand to A8B8G8R8 (R, G, 0, 1). GL_RG/GL_RG8 are
				// stored this way: sampling returns R in red and G in green with B=0/A=1,
				// and the texture works as an FBO colour target on the A8B8G8R8 path.
				out[0] = pixel[0];
				out[1] = pixel[1];
				out[2] = 0u;
				out[3] = 0xFFu;
			}
			else if (sourceFormat == GL_BGR)
			{
				// GL_BGR upload: source bytes are B,G,R; A8B8G8R8 memory order is R,G,B,A, so
				// sampling returns the caller's R,G,B in the expected channels and alpha=1.
				out[0] = pixel[2];
				out[1] = pixel[1];
				out[2] = pixel[0];
				out[3] = 0xFFu;
			}
			else if (sourceFormat == GL_LUMINANCE)
			{
				out[0] = pixel[0];
				out[1] = pixel[0];
				out[2] = pixel[0];
				out[3] = 0xFFu;
			}
			else if (sourceFormat == GL_ALPHA)
			{
				out[0] = 0u;
				out[1] = 0u;
				out[2] = 0u;
				out[3] = pixel[0];
			}
			else if (sourceFormat == GL_LUMINANCE_ALPHA)
			{
				out[0] = pixel[0];
				out[1] = pixel[0];
				out[2] = pixel[0];
				out[3] = pixel[1];
			}
			else if (sourceFormat == GL_BGRA)
			{
				out[0] = pixel[2];
				out[1] = pixel[1];
				out[2] = pixel[0];
				out[3] = pixel[3];
			}
			else
			{
				out[0] = pixel[0];
				out[1] = pixel[1];
				out[2] = pixel[2];
				out[3] = sourceBpp == 4u ? pixel[3] : 0xFFu;
			}
		}
	}
	return true;
}

} // namespace sgxl
