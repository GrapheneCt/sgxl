#ifndef SGXL_UTILS_EXPORT_H
#define SGXL_UTILS_EXPORT_H

// sgxl is built as a single PRX module (sgxl.suprx). Every public entry point is
// marked with SGXL_EXPORT when the library itself is being built (SGXL_BUILD); the
// same public header is used by games without the macro doing anything.
#ifdef SGXL_BUILD
#define SGXL_EXPORT __declspec (dllexport)
#else
#define SGXL_EXPORT
#endif

#endif // SGXL_UTILS_EXPORT_H
