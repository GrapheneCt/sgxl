#ifndef SGXL_BACKEND_RT_LAYOUT_H
#define SGXL_BACKEND_RT_LAYOUT_H

#include "utils/common_types.h"

// sgxl::RenderTargetLayout - hardware math for SGX render targets and surfaces.
//
// This module is intentionally free of SDK types so the math can be exercised on the host
// (and in Debug self checks on target). The constants the formula needs are supplied in
// RtLayoutConstants; getRtLayoutConstants() fills them from the DDK headers at runtime.
//
// Formula source: ref/PVR_PSP2/gpu_es4_ext/.../sgxrender_targets.c:47-238 (the non-GXM
// branch), which is the only known implementation of the driver-memory layout that the
// PSP2 SGX kernel driver expects. Cross-checks: docs/recon/06 section 4.2-4.3 and
// docs/recon/07 section 1.4 (macrotiles, 2x2/4x4 internal modes).

namespace sgxl
{

// Parameters of one SGX_ADDRENDTARG (the subset that affects driver-memory size).
struct RtLayoutParams
{
	uint32_t m_width;               // pixels, 1..4096
	uint32_t m_height;              // pixels, 1..4096
	// Physical sample grid: (1,1) none, (1,2) 2xMSAA, (2,2) 4xMSAA (libgxm render_target.c).
	uint32_t m_msaaSamplesX;
	uint32_t m_msaaSamplesY;
	uint32_t m_macrotileCountX;     // 0 = auto; 1..4 when custom counts are flagged
	uint32_t m_macrotileCountY;
	uint32_t m_customMacrotileCounts;
	uint32_t m_numRTData;           // rendersPerFrame * 2 in the retail driver
	uint32_t m_maxQueuedRenders;    // rendersPerFrame * 3 in the retail driver
};

// Hardware constants used by the formula. Filled from the DDK headers by
// getRtLayoutConstants(); tests may pass their own copy.
struct RtLayoutConstants
{
	uint32_t m_ispRegionSizeX;      // EURASIA_ISPREGION_SIZEX
	uint32_t m_ispRegionSizeY;      // EURASIA_ISPREGION_SIZEY
	uint32_t m_tailPointerSize;     // EURASIA_TAILPOINTER_SIZE
	uint32_t m_regionHeaderSize;    // EURASIA_REGIONHEADER_SIZE
	uint32_t m_specialObjectSize;   // SGX_SPECIALOBJECT_SIZE
	uint32_t m_coreCountTa;         // SGX_FEATURE_MP_CORE_COUNT_TA (4)
	uint32_t m_pageSize;            // PVRSRV_4K_PAGE_SIZE (4096)
	uint32_t m_macrotileSyncThreshold; // SGX_MT_DEFAULT_THRESHOLD (640*480), PVR heuristic
	uint32_t m_paramManageTpcGran;
	uint32_t m_paramManageControlSize;
	uint32_t m_paramManageControlGran;
	uint32_t m_paramManageOtpmSize;
	uint32_t m_paramManageOtpmGran;
	uint32_t m_paramManagePimSize;
	uint32_t m_paramManagePimGran;
	uint32_t m_paramManageRegionGran;
	uint32_t m_paramManageStateSize;
	uint32_t m_paramManageStateGran;
	uint32_t m_sizeofHwRenderDetails;
	uint32_t m_sizeofHwDeviceSyncList;
	uint32_t m_sizeofDeviceSyncObject;
	uint32_t m_sizeofResource;
	uint32_t m_sizeofHwRTDataSet;
	uint32_t m_sizeofHwRTData;
};

// Intermediate values, kept for Debug logs and layout self checks.
struct RtLayoutDetail
{
	uint32_t m_tilesX;
	uint32_t m_tilesY;
	uint32_t m_macrotilesX;
	uint32_t m_macrotilesY;
	uint32_t m_tilesPerMacrotileX;
	uint32_t m_tilesPerMacrotileY;
	uint32_t m_tailPointersSize;
	uint32_t m_regionSize;
	uint32_t m_macrotileRegionLutSize;
	uint32_t m_param3D[2];
	uint32_t m_kernelData[2];
	uint32_t m_syncData;
	uint32_t m_taData;
	uint32_t m_total;
};

// Returns the DDK-header constant set for this console (SGX543MP4+).
const RtLayoutConstants &getRtLayoutConstants();

// SceGxmMultisampleMode (0 none, 1 2x, 2 4x) -> physical (samplesX, samplesY):
// NONE (1,1), 2X (1,2), 4X (2,2), matching libgxm render_target.c:210-219/360-369.
bool msaaModeSampleCounts(uint32_t msaaMode, uint32_t *samplesX, uint32_t *samplesY);

// Validates the parameter block (dimensions, MSAA pattern, macrotile counts, queue sizes).
bool validateRtLayoutParams(const RtLayoutParams &params);

// Suppress the expected validation failures of the negative self-check cases.
void setRtLayoutValidationQuiet(bool quiet);

// Port of SGXGetRenderTargetMemSize. Returns the 4 KiB-aligned driver-memory byte size
// the kernel expects for SGXAddRenderTarget, plus the intermediate layout when requested.
bool computeRenderTargetMemSize(const RtLayoutParams &params,
	const RtLayoutConstants &constants, uint32_t *size, RtLayoutDetail *detail);

// Convenience wrapper using the DDK constants for this console.
bool computeRenderTargetMemSize(const RtLayoutParams &params, uint32_t *size,
	RtLayoutDetail *detail);

// Retail libgxm reference formula: gxmRenderTargetGetDriverMemSize
// (ref/vita_re/.../libgxm_es4/render_target.c:192-295). This is the minimum driver memory
// the kernel checks against (retail only checks provided >= required,
// render_target.c:336-341), so the allocation used by sgxl takes the max of this and the
// PVR port below.
bool computeRetailRenderTargetMemSize(const RtLayoutParams &params, uint32_t *size);

// Final memblock size: alignUp(max(pvrPort, retailReference) + extraBytes, 4 KiB).
// 'extraBytes' is over-allocation slack (the kernel only enforces a lower bound); pass 0
// for the exact minimum.
bool resolveRenderTargetMemSize(const RtLayoutParams &params, uint32_t extraBytes,
	uint32_t *size, uint32_t *pvrSize, uint32_t *retailSize);

// ---------------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------------

enum SurfaceLayout : uint32_t
{
	kSurfaceLayoutLinear = 0,
	kSurfaceLayoutTiled = 1,
	kSurfaceLayoutSwizzled = 2,
	kSurfaceLayoutCount
};

struct ColorSurfaceDesc
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_stridePixels;
	uint32_t m_bytesPerPixel;
	uint32_t m_layout;
	GpuAddress m_dataAddress;
	// Output clip (sceGxmColorSurfaceSetClip equivalent); inclusive.
	uint32_t m_clipMinX;
	uint32_t m_clipMinY;
	uint32_t m_clipMaxX;
	uint32_t m_clipMaxY;
};

struct DepthStencilSurfaceDesc
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_bytesPerPixel;   // 4 (DF32/S8D24), 2 (D16), 5 (DF32_S8), ...
	uint32_t m_layout;
	GpuAddress m_dataAddress;
};

// Official surface rules (docs/recon/07 section 4.1/4.4):
//  - colour data 4-byte aligned, stride a multiple of 2 pixels, max 4096x4096,
//  - linear layout required for the PBE/display path; tiled needs >=32x32 and whole tiles,
//    swizzled needs power-of-two (or the arbitrary variant) and >=16x16,
//  - depth/stencil data 16-byte aligned, linear stride a whole number of 32x32 tiles.
bool validateColorSurface(const ColorSurfaceDesc &desc, uint32_t *failures);
bool validateDepthStencilSurface(const DepthStencilSurfaceDesc &desc, uint32_t *failures);

// Byte size of a linear surface (stride * height), rounded to 4 KiB for memblocks.
uint32_t computeLinearSurfaceBytes(uint32_t stridePixels, uint32_t height,
	uint32_t bytesPerPixel);
// Footprint of a tiled surface (32x32 tiles, whole tiles).
uint32_t computeTiledSurfaceBytes(uint32_t width, uint32_t height, uint32_t bytesPerPixel);
// Morton/swizzled footprint: power-of-two dimensions.
uint32_t computeSwizzledSurfaceBytes(uint32_t width, uint32_t height, uint32_t bytesPerPixel);

// DEBUG-only self checks; returns number of failures (0 == pass).
uint32_t runRtLayoutSelfChecks();

} // namespace sgxl

#endif // SGXL_BACKEND_RT_LAYOUT_H
