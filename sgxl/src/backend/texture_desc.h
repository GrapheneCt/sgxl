#ifndef SGXL_BACKEND_TEXTURE_DESC_H
#define SGXL_BACKEND_TEXTURE_DESC_H

#include "backend/backend_api.h"

namespace sgxl {

// Internal pseudo-GL format for vglTexImageDepthBuffer: GXM DF32M == F32M_R (0x13000000),
// a 1-component float format that supports the raw-Cg `tex2D<float>` query (unlike RGBA16F).
static const uint32_t kg_glDepthAliasF32m = 0x13000000u;

// sgxl::texdesc - texture hardware descriptor encoding + CPU upload copy.
//
// Encoding reproduces the gxm reference (ref/vita_re/.../libgxm_es4/texture.c
// sceGxmTextureInitLinear + gxmTextureWord0/Word3; bit macros from gxm_internal.h):
//   word0: mipCount-1<<17 | 0x1f<<21 (neutral LOD bias) | U-modes<<6/3 | format-ext
//   word1: (height-1) | LINEAR(0x60000000) | (width-1)<<12 | format&0x1F000000
//   word2: device address & 0xFFFFFFFC
//   word3: (format&0x7000)<<16 | normalize(0x80000000)
// A8B8G8R8 = base format U8U8U8U8 (0x0C000000); memory bytes R,G,B,A.
struct TextureHardwareDesc
{
	uint32_t m_controlWords[4];
	uint32_t m_sizeBytes;
	uint32_t m_pitchBytes;
};

// Encodes the hardware descriptor for a texture: block-compressed (including non-POT
// ETC1), planar, float, single/dual-channel, paletted and A8B8G8R8 upload formats.
// Cube maps use the block-grid or A8B8G8R8 path; the other formats are GL_TEXTURE_2D only.
bool encodeTextureHardware(const TextureDesc &desc, GpuAddress deviceAddress,
	TextureHardwareDesc *out);

// Compressed texture format description. Supported formats:
//  - block-grid hardware formats (GXM SWIZZLED, POT dims): ETC1, DXT1/3/5, RGTC1/2, PVRTC V2
//  - PVRTC V1 formats: the compressed data is already in the hardware layout (raw level copy),
//    block dimensions only matter for size computation
//  - CPU-decoded formats: ETC2/EAC (16-byte blocks) and ATITC (8/16-byte blocks); these never reach
//    the hardware descriptor path (the front end decodes them to A8B8G8R8 first) but the block
//    size is needed for upload validation.
struct CompressedFormatInfo
{
	bool m_valid;
	bool m_hardware;     // true: natively supported by the SGX hardware format path
	bool m_rawLevel;     // PVRTC V1: copy the whole level verbatim (no block swizzle)
	bool m_byteSwapWords;// ETC1: swap each 32-bit block word (hardware reads LE)
	uint32_t m_blockBytes;
	uint32_t m_hardwareFormat;
	uint32_t m_blockWidth;  // pixels per block along x (PVRTC V2 2bpp uses 8)
	uint32_t m_blockHeight; // pixels per block along y
	uint32_t m_bitsPerPixel; // PVRTC V1 raw-level size formula
};

bool compressedTextureFormatInfo(uint32_t internalFormat, CompressedFormatInfo *outInfo);

// Byte size of one compressed level for the given format description.
uint32_t compressedLevelBytesFor(const CompressedFormatInfo &info, uint32_t width,
	uint32_t height);

// ETC1 non-power-of-two native layout. The SGX hardware supports native ETC1 at arbitrary
// sizes via SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY (the type VitaGL uses for every ETC1 2D
// texture: vglInitSwizzledTexture). sgxl's ordinary compressed path only accepts power-of-two
// dimensions, so block-aligned non-POT ETC1 textures (multiple of 4, >= 4x4) use this layout:
// - SWIZZLED_ARBITRARY descriptor with width-1/height-1 dimensions;
// - per-level allocation of the POT-rounded ETC1 size (GPU guide: SWIZZLED_ARBITRARY uses the
//   footprint of the same swizzled texture rounded up to the next power of two; VitaGL
//   gpu_get_compressed_mipchain_size/gpu_get_compressed_mip_offset use that POT chain);
// - blocks are byte-swapped and stored in Morton order (tile size and 2x2/1x1 block grouping
//   follow VitaGL SwizzleTexDataETC1; 2x2 tile slots are [B00,B01,B10,B11], matching the GPU
//   User's Guide block Morton order and the 8x8 POT layout). Power-of-two ETC1 keeps the
//   SWIZZLED path.
bool etc1ArbitraryLayout(uint32_t width, uint32_t height);

// Allocation bytes for one level of the ETC1 arbitrary layout (POT-rounded dimensions halved
// per mip level; minimum one 8-byte block).
uint32_t etc1ArbitraryLevelBytes(uint32_t width, uint32_t height, uint32_t level);

// Swizzles one ETC1 level (width/height pixels, multiples of 4) into the hardware layout.
// destination must be large enough for etc1ArbitraryLevelBytes(width, height, 0) (or the
// matching level size).
void swizzleEtc1ArbitraryLevel(uint8_t *destination, const uint8_t *source, uint32_t width,
	uint32_t height);

// Native single/dual-channel unsigned-byte formats: GL_LUMINANCE (GXM L8),
// GL_LUMINANCE_ALPHA (GXM A8L8), GL_RED/GL_R8 (GXM U8_R) and GL_INTENSITY (U8_RRRR),
// LINEAR layout with rows aligned to 8 texels.
// NOTE: GL_RG / GL_RG8 are intentionally not mapped here. GXM U8U8_GR is texture-only
// (no matching colour surface in sgxl's EOT/PBE path), so those textures are stored as
// A8B8G8R8 via the normal upload path: GL_RG data expands to (R, G, 0, 1), sampling
// returns R in red and G in green with B=0 and A=1, and FBO targets use the A8B8G8R8
// render-target path. (A native U8U8_GR colour target would need a separate PBE path.)
bool singleChannelTextureHardwareInfo(uint32_t internalFormat, uint32_t type,
	uint32_t *outBytesPerPixel, uint32_t *outHardwareFormat);

// YUV420 planar textures (VitaGL VGL_YUV420P_* internal formats, GXM YUV420P2/P3 YUV/YVU CSC0/1
// formats): returns the hardware format word and the planar kind (2 = semi-planar NV12/NV21,
// 3 = fully planar YUV/YVU). Data layout follows VitaGL gpu_alloc_planar_texture.
bool planarTextureHardwareInfo(uint32_t internalFormat, uint32_t *outHardwareFormat,
	uint32_t *outPlanarKind);

// Plane geometry: power-of-two Y plane (min 8) plus two half-size chroma planes.
void planarTexturePlaneSizes(uint32_t width, uint32_t height, uint32_t *outPlaneWidth,
	uint32_t *outPlaneHeight, uint32_t *outHalfPlaneWidth, uint32_t *outHalfPlaneHeight);

// Total bytes for a planar texture (Y plane + two chroma planes).
uint32_t planarTextureBytes(uint32_t width, uint32_t height);

// Native half-float textures: GL_RGBA16F (GXM F16F16F16F16_ABGR, LINEAR, 8 bytes/texel).
// Accepts GL_HALF_FLOAT_OES data directly and GL_FLOAT/GL_UNSIGNED_BYTE sources converted by the
// backend upload path.
bool floatTextureHardwareInfo(uint32_t internalFormat, uint32_t type,
	uint32_t *outBytesPerPixel, uint32_t *outHardwareFormat);

// How a GL float texture upload maps to the native half-float storage:
//   - m_rawCopy: source is already RGBA half-float data that can be copied verbatim
//   - m_sourceComponents: components per texel in the source (3 = RGB, 4 = RGBA)
//   - m_sourceComponentBytes: 2/4/1 for GL_HALF_FLOAT_OES / GL_FLOAT / GL_UNSIGNED_BYTE
//   - m_hasAlpha: false for RGB sources (storage alpha is 1.0)
//   - m_storageFormat: internal format of the native storage (RGBA16F)
struct FloatTextureUploadInfo
{
	uint32_t m_storageFormat;
	uint32_t m_sourceComponents;
	uint32_t m_sourceComponentBytes;
	bool m_hasAlpha;
	bool m_rawCopy;
};
bool floatTextureUploadInfo(uint32_t internalFormat, uint32_t format, uint32_t type,
	FloatTextureUploadInfo *outInfo);

// Converts one source row of a GL float texture upload into the native RGBA16F row layout.
// destRow must hold width*8 bytes (tightly packed R,G,B,A half floats); RGB sources get alpha
// 1.0 and every source type is converted through float. Returns false for unsupported types.
bool convertFloatUploadRow(const FloatTextureUploadInfo &info, uint32_t type, uint32_t width,
	const uint8_t *sourceRow, uint8_t *destRow);

// Paletted (GL_OES_compressed_paletted_texture) formats: returns 1 for P8, 0 for P4 and false
// for any other internal format. The hardware formats are GXM P8/P4 with the ABGR component
// swizzle and a LINEAR texture layout (VitaGL: gpu_alloc_paletted_texture + InitLinear).
bool palettedTextureHardwareInfo(uint32_t internalFormat, uint32_t *outBitsPerIndex,
	uint32_t *outHardwareFormat);

// Byte size of one paletted level: P8 = align(width,8)*height, P4 = align(width,8)/2*height
// (linear implicit stride, rows aligned to 8 texels).
uint32_t palettedLevelBytes(uint32_t width, uint32_t height, uint32_t bitsPerIndex);

// Recomputes word0 filter/address-mode bits from sampler state.
bool encodeTextureSampler(const TextureDesc &desc, uint32_t minFilter, uint32_t magFilter,
	uint32_t wrapS, uint32_t wrapT, uint32_t outWords[4]);

// Copies RGBA8/RGB8 upload rows into the A8B8G8R8 arena destination (pitch may be
// larger than the row; only the source row width is read). Returns false on bad args.
// True when copyTextureUpload() can convert this GL format/type pair into the A8B8G8R8
// destination (RGBA/RGB/GL_RED/GL_R8/GL_RG/GL_RG8/GL_BGR/UNORM8, RGB565, RGBA4, RGB5_A1,
// LUMINANCE/ALPHA/LUMINANCE_ALPHA/BGRA/ABGR). GL_RED expands to (R, 0, 0, 1), GL_RG to
// (R, G, 0, 1), GL_BGR to (R, G, B, 1). The source format is taken from the upload request
// (upload.m_format/m_type), not the texture's creation format.
bool isSupportedUploadFormat(uint32_t format, uint32_t type);

bool copyTextureUpload(const TextureUploadDesc &upload, const TextureDesc &desc,
	uint8_t *destination, uint32_t destinationPitchBytes);

} // namespace sgxl

#endif // SGXL_BACKEND_TEXTURE_DESC_H
