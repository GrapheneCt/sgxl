#ifndef SGXL_SHADERS_VITA_GL_PIPELINE_H
#define SGXL_SHADERS_VITA_GL_PIPELINE_H

#include "shaders/shader_pipeline.h"

// Default VitaGL-compatible shader pipeline (registered as id 1 "vitagl").
//
// The pipeline implements the compile path end to end: GLSL preprocessing and
// GLSL->Cg translation, SceShaccCg compilation (host builds use a GXP fixture compiler),
// GXP reflection, the program cache and the precompiled-binary path.
//
// Compile-option plumbing: vglSetupRuntimeShaderCompiler() and the sgxl API store the
// process-wide defaults here; they are merged into per-compile options
// (SGXL_SHADER_COMPILE_* flags map 1:1).

namespace sgxl {

void setDefaultShaderCompileOptions(const ShaderCompileOptions &options);
ShaderCompileOptions getDefaultShaderCompileOptions();
void setDefaultShaderCompileOptionsFromApi(uint32_t optimizationLevel, int32_t fastMath,
	int32_t fastPrecision, int32_t fastInt);
void setDefaultShaderCachePath(const char *path);
const char *getDefaultShaderCachePath();

// Flags on the VitaglShaderPipeline config.
enum VitaGlPipelineFlag
{
	kVitaGlPipelineFlagCompilerStub = 1u << 0
};

} // namespace sgxl

#endif // SGXL_SHADERS_VITA_GL_PIPELINE_H
