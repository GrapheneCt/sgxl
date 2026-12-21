#include "api_internal.h"

#include "core/context.h"
#include "core/library.h"
#include "sgxl/enums.h"
#include "utils/dbg.h"

namespace sgxl {
namespace api {

void reportUnimplemented(const char *name)
{
	// Unimplemented entry points are no-ops that report a one-time debug diagnostic and
	// raise GL_INVALID_OPERATION so applications polling glGetError() can see that the
	// call was not executed. sgxlGetLastError() is left untouched (it tracks backend/usage
	// errors).
	Library &library = Library::get();
	if (library.isInitialized())
	{
		library.getContext().setError(GL_INVALID_OPERATION);
	}
	dbg::unimplemented(name);
}

} // namespace api
} // namespace sgxl