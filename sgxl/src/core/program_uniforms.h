#ifndef SGXL_CORE_PROGRAM_UNIFORMS_H
#define SGXL_CORE_PROGRAM_UNIFORMS_H

#include "core/objects.h"
#include "utils/common_types.h"

// GL program uniform reflection normalization and uniform-value application.
//
// This module is deliberately host-buildable (no SDK/driver/mem dependencies, only the
// plain shader_types + objects structs and public GL enums) so the uniform path can be
// tested on a PC without a Vita. The GL context (src/core/context_objects.cpp)
// is a thin wrapper: it validates GL argument-level rules, calls into these functions and
// maps the result to glGetError state.
//
// The shader pipeline reflects uniforms in GXP terms: a matrix uniform arrives as a
// componentCount=4 parameter with arraySize=2/3/4 (one vec4 register per column), a
// uniform array arrives as componentCount=N with arraySize=M, and `resourceIndex` is the
// word (4-byte) offset inside the stage's default uniform buffer (GXP field semantics:
// libgxm `defaultUniformBufferCount` is in words and the buffer size is `<<2`; see
// docs/recon/04-gxp-and-gxm-driver-path.md). The GL front end normalizes this into
// ReflectedUniform slots with byte offsets and GL-visible locations, then applies
// glUniform* values into the default-UBO shadow that IBackend::setUniformData uploads.

namespace sgxl {

enum UniformApplyResult
{
	kUniformApplyOk = 0,
	kUniformApplyInactive,       // no such location / inactive uniform: silently ignore
	kUniformApplyInvalid         // genuine GL_INVALID_OPERATION (type/size mismatch)
};

// Converts the pipeline's reflection for one compiled stage into the GL front-end view
// (attributes from the vertex stage, uniforms from both stages), assigning progressive
// GL uniform locations. `uniformLocationCursor` is shared across the two stages.
void convertCompiledReflection(const CompiledProgram &compiled,
	ProgramReflection *reflection, uint32_t *uniformLocationCursor, bool vertexStage);

// Ensures the default uniform buffer size covers every reflected uniform slot (the GXP
// metadata size can be zero for shaders whose uniforms were optimized/never written or
// when the pipeline stage is a stub). Rounds up to 16 bytes.
void finalizeUniformLayout(ProgramReflection *reflection);

// Looks up the uniform slot + array element for a GL uniform location.
bool findUniformSlot(ProgramReflection *reflection, int32_t location,
	ReflectedUniform **outSlot, uint32_t *outElementIndex);

// Default-UBO byte size required by the reflected slots.
uint32_t getRequiredUniformBufferSize(const ProgramReflection &reflection);

// GL glUniform* application (writes into program->m_uniformData at the slot's offset and
// marks program->m_uniformsDirty on success). Float/int setters accept the exact GL type
// advertised by the reflection; the matrix setter additionally accepts the GXP-style
// representation of a matrix as a GL_FLOAT_VEC4 array with arraySize == dimension
// (one vec4 per column), which is what the GXP reflector produces for Cg shaders.
UniformApplyResult applyUniformFloat(ProgramObject *program, int32_t location,
	uint32_t glType, uint32_t componentCount, uint32_t count, const float *values);
UniformApplyResult applyUniformInt(ProgramObject *program, int32_t location,
	uint32_t glType, uint32_t componentCount, uint32_t count, const int32_t *values);
UniformApplyResult applyUniformMatrix(ProgramObject *program, int32_t location,
	uint32_t glType, uint32_t dimension, uint32_t count, const float *values,
	uint8_t transpose);

} // namespace sgxl

#endif // SGXL_CORE_PROGRAM_UNIFORMS_H
