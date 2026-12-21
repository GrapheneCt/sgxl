#ifndef SGXL_SHADERS_PROVIDER_PIPELINE_H
#define SGXL_SHADERS_PROVIDER_PIPELINE_H

#include "shaders/shader_pipeline.h"
#include "sgxl/sgxl_shader_pipeline.h"

// Adapter that exposes a user provider registered through the public C API
// (SgxlShaderPipelineProvider) as an internal sgxl::ShaderPipeline.
//
// The provider ABI is C-only on purpose (no C++ ABI crosses the PRX boundary): the
// adapter copies the provider table, converts compile requests to the public structs,
// validates the returned GXP blob and runs the stock GxpReflector on it.

namespace sgxl {

struct ProviderPipelineDesc
{
	char m_name[kShaderPipelineNameLength];
	uint32_t m_version;
	uint32_t m_capabilities;
	SgxlShaderPipelineProvider m_provider; // copied by value from the public descriptor
	void *m_userData;
};

} // namespace sgxl

#endif // SGXL_SHADERS_PROVIDER_PIPELINE_H
