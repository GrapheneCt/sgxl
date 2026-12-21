#ifndef SGXL_BACKEND_HW_SELF_TEST_H
#define SGXL_BACKEND_HW_SELF_TEST_H

#include "utils/common_types.h"

// sgxl::runHardwareLayerSelfChecks - one entry point for all backend Debug self checks.
//
// The checks are pure encoding/arithmetic/validation tests; they exercise the command
// stream encoders, the render-target sizing formula, the colour/depth surface rules, the
// notification pool and the device-memory accounting against fake firmware bindings.
// They are safe to run on host and on target (Debug builds only; Release returns 0).
//
// Call this once during backend initialization and log the failure count.

namespace sgxl
{

uint32_t runHardwareLayerSelfChecks();

} // namespace sgxl

#endif // SGXL_BACKEND_HW_SELF_TEST_H
