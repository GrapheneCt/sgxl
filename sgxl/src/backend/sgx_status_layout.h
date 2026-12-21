#ifndef SGXL_BACKEND_SGX_STATUS_LAYOUT_H
#define SGXL_BACKEND_SGX_STATUS_LAYOUT_H

#include <stdint.h>

// Client-visible hardware status/notification layout constants.
//
// The SDK eurasia header set does NOT ship the SGXMKIF_* kernel structures (its
// sgx_mkif_km.h only has register/command definitions); including the PVR DDK or RE'd
// kernel headers directly from sgxl is not allowed. The render-target driver-memory
// formula nevertheless needs their sizes, so this header defines the minimal size-only
// mirror and pins it with static_asserts.
//
// Layout sources:
//  - ref/vita_re/sys/internal/driver/src/gpu_es4/srvkm/render_sce.h (PSP2 kernel
//    structures, lines 122-181 with _Static_assert):
//        SGXMKIF_HWRENDERDETAILS = 544, SGXMKIF_HWRTDATA = 132,
//        SGXMKIF_HWRTDATASET = 24, SGX_BGOBJ = 512, SGX_RENDERREGISTERS = 260.
//  - ref/PVR_PSP2/include/gpu_es4/eurasia/services4/include/sgx_mkif_km.h (DDK 1.8
//    interface field lists):
//        SGXMKIF_HWDEVICE_SYNC_LIST = IMG_DEV_VIRTADDR + ui32NumSyncObjects +
//                                    PVRSRV_DEVICE_SYNC_OBJECT[1] = 4 + 4 + 24 = 32,
//        PVRSRV_DEVICE_SYNC_OBJECT  = 3 x (pending value + complete device address)
//                                    = 3 x (4 + 4) = 24.
//  - DDK services.h / servicesext.h: PVRSRV_RESOURCE = {ui32Lock, ui32ID} = 8.
//
// The sizes are used by the SGXGetRenderTargetMemSize formula (docs/recon/06 section 4.3).
// If a firmware revision changes these layouts, the static_asserts below make the mismatch
// a compile error instead of silent corruption.

namespace sgxl
{

// Hardware render details, one per queued render in the RT driver block.
static const uint32_t kSgxHwRenderDetailsSize = 544;
// One RT data-set header; the flexible array of SGXMKIF_HWRTDATA follows at offset 24.
static const uint32_t kSgxHwRTDataSetSize = 24;
// One HW render-target data structure (PSP2 kernel layout).
static const uint32_t kSgxHwRTDataSize = 132;
// Device sync list with one embedded sync object (grown by sizeof(sync object) per entry).
static const uint32_t kSgxHwDeviceSyncListSize = 32;
static const uint32_t kSgxDeviceSyncObjectSize = 24;
static const uint32_t kSgxResourceSize = 8;
// Background object allocation size; the kernel/hw mechanism only needs the PDS state words.
static const uint32_t kSgxBgObjectSize = 512;

// Size-only mirrors. They are intentionally opaque: sgxl never reads kernel fields, only
// allocates and aligns blocks the kernel writes.
struct SgxHwRenderDetails
{
	uint8_t m_bytes[kSgxHwRenderDetailsSize];
};

struct SgxHwRTDataSetHeader
{
	uint8_t m_bytes[kSgxHwRTDataSetSize];
};

struct SgxHwRTData
{
	uint8_t m_bytes[kSgxHwRTDataSize];
};

struct SgxHwDeviceSyncList
{
	uint8_t m_bytes[kSgxHwDeviceSyncListSize];
};

struct SgxDeviceSyncObject
{
	uint8_t m_bytes[kSgxDeviceSyncObjectSize];
};

struct SgxResource
{
	uint8_t m_bytes[kSgxResourceSize];
};

// Kernel-side status-update record written to SGX_STATUS_UPDATE by sgxl and by the retail
// libgxm (docs/recon/09 section 6, docs/recon/10): the GPU writes m_statusValue to
// m_statusAddress when the TA/3D phase that produced it completes; m_memoryHandle is the
// kernel meminfo of the block containing m_statusAddress. Mirrors the kernel
// GpuTransferStatus { statusAddress, statusValue, memoryHandle } (3 x uint32).
struct SgxGpuTransferStatus
{
	uint32_t m_statusAddress;
	uint32_t m_statusValue;
	uint32_t m_memoryHandle;
};

// Client-side notification descriptor, mirroring the libgxm Reference page 62 layout
// (SceGxmNotification): a 32-bit GPU-written value at a device address. sgxl's driver-level
// equivalent is KickStatusUpdate (streams/kick_builder.h) + NotificationPool (notify.h).
struct SgxNotification
{
	volatile uint32_t *m_address;
	uint32_t m_value;
};

static_assert(sizeof(SgxHwRenderDetails) == kSgxHwRenderDetailsSize,
	"SGXMKIF_HWRENDERDETAILS size changed");
static_assert(sizeof(SgxHwRTDataSetHeader) == kSgxHwRTDataSetSize,
	"SGXMKIF_HWRTDATASET header size changed");
static_assert(sizeof(SgxHwRTData) == kSgxHwRTDataSize, "SGXMKIF_HWRTDATA size changed");
static_assert(sizeof(SgxHwDeviceSyncList) == kSgxHwDeviceSyncListSize,
	"SGXMKIF_HWDEVICE_SYNC_LIST size changed");
static_assert(sizeof(SgxDeviceSyncObject) == kSgxDeviceSyncObjectSize,
	"PVRSRV_DEVICE_SYNC_OBJECT size changed");
static_assert(sizeof(SgxResource) == kSgxResourceSize, "PVRSRV_RESOURCE size changed");
static_assert(sizeof(SgxNotification) == 8, "notification descriptor layout changed");
static_assert(sizeof(SgxGpuTransferStatus) == 12, "GpuTransferStatus layout changed");

} // namespace sgxl

#endif // SGXL_BACKEND_SGX_STATUS_LAYOUT_H
