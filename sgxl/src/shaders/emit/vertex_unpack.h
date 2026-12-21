#ifndef SGXL_SHADERS_EMIT_VERTEX_UNPACK_H
#define SGXL_SHADERS_EMIT_VERTEX_UNPACK_H

#include "shaders/program_layer.h"

// sgxl program emit layer - vertex attribute unpack USSE code.
//
// Port of ref/vita_re/libgxm_es4/vertex_unpack.c. Vertex programs assume their input
// attributes are canonical 32-bit floats in the attribute registers; the PDS only DMAs
// the stream bytes, so a short USSE sequence converts the compressed formats and fills
// the components the stream does not supply (libgxm-Overview p.15).
//
// The generated sequence starts with a phase instruction whose jump word (word 0) is
// patched by the vertex code builder to the primary program entry
// (program.c:671-682).

namespace sgxl {
namespace emit {

// gxmVertexUnpackSize: instruction count of the unpack sequence, including its phase
// instruction, header and the four reserved instructions the reference keeps spare.
uint32_t vertexUnpackInstructionCount(const ProgramVertexIo &io,
	const VertexAttributeDesc *attributes, uint32_t attributeCount, bool oldHeader);

// gxmVertexUnpackBuild: writes the unpack instructions (instruction count returned by
// vertexUnpackInstructionCount, though only part is filled - the rest is the reference's
// spare room). Returns the instruction count written after the header; the entry-patch
// word (word 0 of the sequence) is left zero for the caller to patch.
uint32_t vertexUnpackWrite(uint32_t *words, uint32_t wordCapacity, const ProgramVertexIo &io,
	const VertexAttributeDesc *attributes, uint32_t attributeCount, bool oldHeader,
	uint32_t rawProgramFlags);

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_VERTEX_UNPACK_H
