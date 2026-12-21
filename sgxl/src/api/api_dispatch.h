#ifndef SGXL_API_DISPATCH_H
#define SGXL_API_DISPATCH_H

#include <stdint.h>

namespace sgxl {
namespace api {

// Core dispatch helpers shared by EGL and the optional VitaGL compatibility layer.
void *getProcAddress(const char *name);
uint32_t getProcCount(void);
const char *getProcName(uint32_t index);
void *getProcAddressByIndex(uint32_t index);

} // namespace api
} // namespace sgxl

#endif // SGXL_API_DISPATCH_H
