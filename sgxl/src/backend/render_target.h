#ifndef SGXL_BACKEND_RENDER_TARGET_H
#define SGXL_BACKEND_RENDER_TARGET_H

#include "backend/memory.h"
#include "backend/rt_layout.h"
#include "utils/common_types.h"

// sgxl::RenderTarget - an SGX render-target dataset plus its driver-memory block.
//
// On SGX the render-target dataset describes tiling/parameter-manager resources and the
// render dimensions; it contains no colour-surface address or format. The colour target
// address/format/stride are written per kick into the End-Of-Tile PBE state
// (docs/recon/06 section 4.1, docs/recon/07 section 1.4). The dataset is therefore
// persistent per dimensions and can be reused for any rotating display buffer.
//
// This class owns the hardware math, the driver-memory memblock and the SGX_ADDRENDTARG
// population. The actual SGXAddRenderTarget call is made by the driver integration:
// it asks buildAddrEndTarg() for the struct and passes it to the firmware together with
// the RT dataset handle, which is then stored here for the kick builder.

namespace sgxl
{

class Driver;

struct RenderTargetDesc
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_stride;
	uint32_t m_format;      // SgxlTextureFormat value (base format part is used)
	uint32_t m_type;        // SgxlTextureType value
	uint32_t m_msaaMode;
	uint32_t m_hasDepth;
	uint32_t m_hasStencil;
	uint32_t m_isDisplayBuffer;
};

// Values the driver must supply when creating the dataset.
struct RenderTargetBindings
{
	uint32_t m_hDevCookie;
	uint32_t m_hRenderContext;
	uint32_t m_scenesPerFrame;       // 1..8; 0 = 1
	uint32_t m_flags;                // SGX_ADDRENDTARG flags; 0 = retail default 2
	uint32_t m_extraDriverMemBytes;  // over-allocation slack; 0 = 64 KiB default
};

class RenderTarget
{
public:

	bool initialize(DeviceMemory &memory, const RenderTargetDesc &desc,
		const RenderTargetBindings &bindings);
	bool initialize(Driver &driver, const RenderTargetDesc &desc); // legacy stub
	void terminate();

	bool isInitialized() const;
	const RenderTargetDesc &getDesc() const;

	uint32_t getWidth() const;
	uint32_t getHeight() const;
	uint32_t getBytesPerPixel() const;

	// Device virtual address of the colour surface (set by Display / FBO code).
	GpuAddress getGpuAddress() const;
	void setGpuAddress(GpuAddress address);

	// Colour surface geometry ready for the PBE emit words.
	bool getColorSurface(ColorSurfaceDesc *surface) const;

	// Driver-memory block and layout, for diagnostics and hardware self checks.
	const MemBlockAllocation &getDriverMemory() const;
	const RtLayoutDetail &getLayout() const;
	uint32_t getDriverMemorySize() const;
	// Driver-memory size breakdown (docs/recon/09): PVR port / retail GXM reference /
	// resolved allocation (max + slack, page aligned).
	uint32_t getPvrDriverMemorySize() const;
	uint32_t getRetailDriverMemorySize() const;

	// SGX_ADDRENDTARG population. 'out' must point to a caller-owned SGX_ADDRENDTARG
	// (outSize == sizeof(SGX_ADDRENDTARG)); SGX types stay out of this header.
	bool buildAddrEndTarg(void *out, uint32_t outSize) const;

	// RT dataset handle returned by SGXAddRenderTarget (the driver stores it here).
	void setRTDataSetHandle(uint32_t handle);
	uint32_t getRTDataSetHandle() const;

	// Base format -> bytes-per-pixel (colour/depth formats, docs/recon/07 section 1.5).
	static uint32_t getFormatBytesPerPixel(uint32_t format);
	// DEBUG self checks (pure math/validation, no hardware). Returns failure count.
	static uint32_t runSelfChecks();

private:

	bool buildLayoutParams(const RenderTargetDesc &desc, RtLayoutParams *params) const;

	DeviceMemory *m_memory;
	RenderTargetDesc m_desc;
	RenderTargetBindings m_bindings;
	RtLayoutParams m_layoutParams;
	RtLayoutDetail m_layout;
	MemBlockAllocation m_driverMemory;
	uint32_t m_pvrDriverMemSize;
	uint32_t m_retailDriverMemSize;
	uint32_t m_resolvedDriverMemSize;
	GpuAddress m_surfaceAddress;
	uint32_t m_rtDataSetHandle;
	uint32_t m_bytesPerPixel;
	uint32_t m_state;
};

} // namespace sgxl

#endif // SGXL_BACKEND_RENDER_TARGET_H
