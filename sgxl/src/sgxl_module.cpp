#include <kernel.h>
#include <moduleinfo.h>

#include "core/library.h"
#include "utils/dbg.h"
#include "utils/export.h"
#include "utils/math.h"

// sgxl library module lifecycle and library-level entry points.
//
// sgxl.suprx is a single PRX module exporting the complete GL/EGL core surface plus the
// optional VitaGL compatibility and sgxl extension layers; it owns the sgxl::Library
// singleton. This file contains only the module lifecycle: the core entry points live
// in src/api/ (sgxlConfigure in sgxl_core_impl.cpp), the optional vgl* API in
// src/api/vgl_api.cpp and the optional sgxl extension entry points in
// src/api/sgxl_ext_impl.cpp.

SCE_MODULE_INFO(sgxl, SCE_MODULE_ATTR_NONE, 1, 0)

extern "C"
{

int module_start(SceSize args, const void *argp)
{
	SGXL_UNUSED(args);
	SGXL_UNUSED(argp);
	return SCE_KERNEL_START_SUCCESS;
}

int module_stop(SceSize args, const void *argp)
{
	SGXL_UNUSED(args);
	SGXL_UNUSED(argp);
	sgxl::Library::get().terminate();
	sgxl::dbg::shutdown();
	return SCE_KERNEL_STOP_SUCCESS;
}

void module_exit(void)
{
	sgxl::Library::get().terminate();
	sgxl::dbg::shutdown();
}

} // extern "C"
