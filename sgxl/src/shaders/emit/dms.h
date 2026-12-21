#ifndef SGXL_SHADERS_EMIT_DMS_H
#define SGXL_SHADERS_EMIT_DMS_H

#include "utils/common_types.h"

// sgxl program emit layer - USSE resource allocation (DMS) words.
//
// Port of ref/vita_re/libgxm_es4/dms.c. How many tasks of a program fit in the USSE
// register file decides the DMS word the GPU takes with the program (gxmDmsVertexInfo
// for vertex programs, gxmDmsFragmentInfo for fragment programs). The register count
// comes from the SGX client info (libgxm reads driverState[42]).
//
// The reference relies on debug assertions for inputs the hardware never sees; the port
// returns false instead of dividing by zero and leaves the word untouched.

namespace sgxl {
namespace emit {

// Everything the VDM index-list (primitive packet) needs from the vertex DMS calc:
// maxInstancesPerTask / maxVerticesPerPartition go into the packet words and m_word is
// gxm's packed DMS word (VERTEXSIZE/VTXADVANCE/USEATTRIBUTESIZE).
struct VertexDmsInfo
{
	uint32_t m_maxInputInstancesPerTask;
	uint32_t m_maxVerticesPerPartition;
	uint32_t m_word;
};

bool dmsVertexInfo(uint32_t primaryRegisters, uint32_t secondaryRegisters,
	uint32_t tempRegisters, uint32_t outputRegisterCount, bool phased,
	uint32_t usseRegisterCount, VertexDmsInfo *outInfo);

bool dmsVertexWord(uint32_t primaryRegisters, uint32_t secondaryRegisters,
	uint32_t tempRegisters, uint32_t outputRegisterCount, bool phased,
	uint32_t usseRegisterCount, uint32_t *outWord);

bool dmsFragmentWord(uint32_t primaryRegisters, uint32_t secondaryRegisters,
	uint32_t tempRegisters, bool phased, uint32_t usseRegisterCount, uint32_t *outWord);

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_DMS_H
