#ifndef SGXL_UTILS_RUNTIME_OPTIONS_H
#define SGXL_UTILS_RUNTIME_OPTIONS_H

// Process-wide runtime options installed by sgxlConfigure() / vglInit*().
//
// Backend and front-end code read them through these accessors. Until the first
// configuration the accessors return default-initialised structs, so early/lazy reads are
// safe and behave like a default configuration.

#include <sgxl/sgxl_core.h>

namespace sgxl {
namespace runtime {

const SgxlOptions &options();
const SgxlOptionsExt &ext();
void setOptions(const SgxlOptions &options, const SgxlOptionsExt &ext);

} // namespace runtime
} // namespace sgxl

#endif // SGXL_UTILS_RUNTIME_OPTIONS_H
