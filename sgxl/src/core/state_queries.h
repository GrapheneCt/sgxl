#ifndef SGXL_CORE_STATE_QUERIES_H
#define SGXL_CORE_STATE_QUERIES_H

#include "utils/common_types.h"

// Component counts for the GL query families (glGetIntegerv/Floatv/Booleanv/Doublev).
// Host-testable helper so the state round-trip tests cover the count table the
// front end uses to convert between the integer and float/double/boolean views.

namespace sgxl {

// 1..4, 16 for matrices; 0 for unknown pnames.
uint32_t queryComponentCount(uint32_t pname);

// Backend-derived limits used by the GL_MAX_* query family. Kept in a plain struct so the
// limit table is host-testable without a Context/backend (frontend_state_test).
struct QueryLimits
{
	uint32_t m_maxTextureSize;
	uint32_t m_maxRenderTargetSize;
	uint32_t m_maxVertexAttributes;
	uint32_t m_maxTextureUnits;
	uint32_t m_maxVertexTextureUnits;
	uint32_t m_maxVertexUniformVectors;
	uint32_t m_maxFragmentUniformVectors;
};

// Resolves a GL limit/capability constant (GL_MAX_TEXTURE_SIZE, GL_MAX_LIGHTS,
// GL_MAX_VARYING_VECTORS, GL_NUM_PROGRAM_BINARY_FORMATS, GL_MAJOR_VERSION, ...). Returns
// false when pname is not a limit-table entry (caller falls through to per-object state).
bool queryLimitValue(const QueryLimits &limits, uint32_t pname, int32_t *out);

} // namespace sgxl

#endif // SGXL_CORE_STATE_QUERIES_H
