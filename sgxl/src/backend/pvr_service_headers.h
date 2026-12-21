#ifndef SGXL_BACKEND_PVR_SERVICE_HEADERS_H
#define SGXL_BACKEND_PVR_SERVICE_HEADERS_H

// Firmware GPU-services (eurasia DDK) header wrapper - include this from backend C++
// translation units, never the DDK headers directly.
//
// Why: the SDK import stubs export plain C symbols, but several eurasia/PSP2 headers
// declare functions *outside* their own `extern "C"` blocks (notably the PSP2 helper
// prototypes in psp2_pvr_defs.h: PVRSRVMapMemoryToGpu, PVRSRVUnmapMemoryFromGpu,
// PVRSRVRegisterMemBlock, SGXTransferControlStream, ...). In a C++ TU those declarations
// get C++ linkage and the linker fails with mangled references such as
// `PVRSRVMapMemoryToGpu(_PVRSRV_DEV_DATA_*, ...)` while the stub exports
// `PVRSRVMapMemoryToGpu`.
//
// Wrapping the whole include set in one `extern "C"` block makes every declaration
// C-linkage; nested extern "C" blocks inside the DDK headers are harmless.
//
// Keep the include order: psp2_pvr_desc.h must be seen before the DDK headers
// (docs/recon/06 section 0.1).

extern "C" {
#include "sgx_hw.h"
}

#endif // SGXL_BACKEND_PVR_SERVICE_HEADERS_H
