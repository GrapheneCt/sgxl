#ifndef SGXL_CORE_FFP_GENERATOR_BRIDGE_H
#define SGXL_CORE_FFP_GENERATOR_BRIDGE_H

#include "core/ffp_types.h"
#include "core/objects.h"

// Shader-generator bridge for the GL1 fixed-function path.
//
// This is the only translation unit that includes the FFP generator headers
// (shaders/ffp_shader_generator.h) together with the shader pipeline; backend_api.h and
// ffp_path.h own the other side of the seam (see ffp_types.h for why they cannot share
// a TU). Callers treat the generator as an opaque pointer.

namespace sgxl {

class ShaderPipeline;

void *createFfpGenerator(const Allocator &allocator);
// Initializes the generator (createFfpGenerator only allocates it; generate()/buildMask()
// return kShaderResultInvalidArgument until initialize() has run).
bool initializeFfpGenerator(void *generator, const Allocator &allocator);
void destroyFfpGenerator(void *generator, const Allocator &allocator);

// buildMask() wrapper: returns false when the generator is unavailable/rejects the state.
bool buildFfpGeneratorMask(void *generator, const FfpState &state, FfpProgramKey *outKey);

// compileFfpProgram() wrapper: generates the VS+FS Cg for `state`, compiles both stages
// through `pipeline` (Cg, cache-backed), converts the resulting reflections into the GL
// front-end view and finalizes the default-uniform-buffer layout. The caller owns the
// CompiledProgram pair (release through ShaderPipeline::releaseProgram).
bool compileFfpGeneratorProgram(void *generator, ShaderPipeline *pipeline,
	const FfpState &state, const FfpProgramKey &key, ProgramReflection *outReflection,
	CompiledProgram *outVertex, CompiledProgram *outFragment);

} // namespace sgxl

#endif // SGXL_CORE_FFP_GENERATOR_BRIDGE_H
