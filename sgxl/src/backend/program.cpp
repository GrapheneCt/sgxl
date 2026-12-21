#include "backend/program.h"

#include "backend/driver.h"
#include "utils/dbg.h"

namespace sgxl {

bool BackendProgram::initialize(Driver &driver, const BackendProgramDesc &desc)
{
	m_driver = &driver;
	m_desc = desc;
	m_vertexUsse = kInvalidGpuAddress;
	m_fragmentUsse = kInvalidGpuAddress;
	m_pdsState = kInvalidGpuAddress;
	SGXL_LOG_WARN("sgxl::BackendProgram::initialize: not implemented yet (WP3)");
	return false;
}

void BackendProgram::terminate()
{
	m_state = 0;
	m_driver = 0;
	m_vertexUsse = kInvalidGpuAddress;
	m_fragmentUsse = kInvalidGpuAddress;
	m_pdsState = kInvalidGpuAddress;
}

bool BackendProgram::patchVariant(uint32_t vertexLayoutHash, uint32_t outputFormat)
{
	SGXL_UNUSED(vertexLayoutHash);
	SGXL_UNUSED(outputFormat);
	return false;
}

} // namespace sgxl
