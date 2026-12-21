#ifndef SGXL_BACKEND_PROGRAM_H
#define SGXL_BACKEND_PROGRAM_H

#include "utils/common_types.h"

// sgxl::BackendProgram - a GPU-executable program.
//
// Owns the uploaded vertex/fragment program images: USE microcode, PDS control words,
// the patch table of the GXP blob and the per-variant state (vertex layout, output
// format, blend/depth configuration). Provides the shader patcher role without the
// GXM layer on top (docs/plan/IMPLEMENTATION_PLAN.md section 2).
//
// The GL-side shader object (source/compile state) lives in src/shaders/.

namespace sgxl {

class Driver;

struct BackendProgramDesc
{
	const void *m_gxpBinary;
	uint32_t m_gxpSize;
	uint32_t m_isVertexStage;
	uint32_t m_outputFormat;
	uint32_t m_vertexLayoutHash;
};

class BackendProgram
{
public:

	bool initialize(Driver &driver, const BackendProgramDesc &desc);
	void terminate();

	bool isInitialized() const { return m_state != 0; }

	GpuAddress getVertexUsseAddress() const { return m_vertexUsse; }
	GpuAddress getFragmentUsseAddress() const { return m_fragmentUsse; }
	GpuAddress getPdsStateAddress() const { return m_pdsState; }

	bool patchVariant(uint32_t vertexLayoutHash, uint32_t outputFormat);

private:

	Driver *m_driver;
	BackendProgramDesc m_desc;
	GpuAddress m_vertexUsse;
	GpuAddress m_fragmentUsse;
	GpuAddress m_pdsState;
	uint32_t m_state;
};

} // namespace sgxl

#endif // SGXL_BACKEND_PROGRAM_H
