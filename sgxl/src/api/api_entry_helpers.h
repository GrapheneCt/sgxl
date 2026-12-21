#ifndef SGXL_API_ENTRY_HELPERS_H
#define SGXL_API_ENTRY_HELPERS_H

namespace sgxl {

class Context;

namespace api {

// Shared entry-point helpers (defined in gl_impl.cpp / sgxl_ext_impl.cpp).
Context *currentContext();
Context *extContext();

} // namespace api
} // namespace sgxl

#endif // SGXL_API_ENTRY_HELPERS_H
