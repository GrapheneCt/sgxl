#ifndef SGXL_BACKEND_RT_SELF_CHECK_H
#define SGXL_BACKEND_RT_SELF_CHECK_H

#include "backend/rt_layout.h"
#include "utils/common_types.h"

// SDK-free render-target self checks shared by RenderTarget::runSelfChecks() (Debug,
// on target) and the host test tools/rttest. Keeping the layout/formula checks here means
// the exact same code is exercised on the PC and on the console; the SDK dependent parts
// (SGX_ADDRENDTARG population) stay in RenderTarget.
//
// IMPORTANT for the checks: every expected-rejection case must be explicit and must NOT
// increment the failure counter when the input is (correctly) rejected. A default-constructed
// RenderTarget has uninitialised m_bindings.scenesPerFrame, so it must be zeroed before
// buildLayoutParams() or valid rejections get miscounted as failures.

namespace sgxl
{

// Expected-rejection cases run quiet (a m_quiet-style flag): the checks count the
// contract violations themselves, so expected rejections must not log as real errors.
void setRenderTargetSelfCheckQuiet(uint32_t quiet);
uint32_t isRenderTargetSelfCheckQuiet();

// Format base byte (high byte of SGXL_TEXTURE_FORMAT_*) -> bytes per pixel.
uint32_t getRenderTargetFormatBytesPerPixel(uint32_t format);

// Runs the layout/formula/format checks with the supplied hardware constants. Returns
// the number of failures (0 == pass).
uint32_t runRenderTargetLayoutSelfChecks(const RtLayoutConstants &constants);

} // namespace sgxl

#endif // SGXL_BACKEND_RT_SELF_CHECK_H
