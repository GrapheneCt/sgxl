#ifndef SGXL_BACKEND_SGX_HW_H
#define SGXL_BACKEND_SGX_HW_H

// Central include for the firmware GPU driver headers used by the backend hardware layer.
//
// The full eurasia DDK header closure is vendored under src/backend/hw_port (byte-identical
// copies, provenance in hw_port/PROVENANCE.md). The build includes only hw_port, never the
// ref/ tree or the SDK gpu_es4 header trees; the include order below is mandatory:
// psp2_pvr_desc.h defines SGX543/SUPPORT_SID_INTERFACE/... which the DDK headers test.
//
// Include this header only from src/backend translation units: no public or front-end
// header may see PVRSRV/SGX types.

#include "psp2_pvr_desc.h"
#include "psp2_pvr_defs.h"
#include "services.h"
#include "sgxapi.h"
#include "sgxapi_km.h"
#include "sgxdefs.h"
#include "sgxpdsdefs.h"
#include "img_defs.h"

// PSP2 render-context flags are absent from the SDK sgxapi.h (docs/recon/06 section 0.2,
// docs/recon/07 C-note). Values are kernel API values used by the retail driver.
#ifndef SGX_CREATERCTXTFLAGS_CDRAMPB
#define SGX_CREATERCTXTFLAGS_CDRAMPB				0x00000002U
#endif
#ifndef SGX_CREATERCTXTFLAGS_PERCONTEXT_SYNC_INFO
#define SGX_CREATERCTXTFLAGS_PERCONTEXT_SYNC_INFO	0x00000004U
#endif

#endif // SGXL_BACKEND_SGX_HW_H
