#include "shaders/shader_program.h"

#include <string.h>

#include "utils/dbg.h"

namespace sgxl {

ShaderProgram::ShaderProgram() :
	m_stage(kStageVertex),
	m_status(kStatusEmpty),
	m_sourceLength(0),
	m_gxpSize(0),
	m_gxpBinary(0)
{
	m_source[0] = '\0';
	m_infoLog[0] = '\0';
}

void ShaderProgram::reset()
{
	m_stage = kStageVertex;
	m_status = kStatusEmpty;
	m_sourceLength = 0;
	m_gxpSize = 0;
	m_gxpBinary = 0;
	m_source[0] = '\0';
	m_infoLog[0] = '\0';
}

void ShaderProgram::setStage(Stage stage)
{
	m_stage = stage;
}

ShaderProgram::Stage ShaderProgram::getStage() const
{
	return m_stage;
}

void ShaderProgram::setSource(const char *source, uint32_t length)
{
	if (source == 0 || length >= kg_maxSourceLength)
	{
		m_sourceLength = 0;
		m_source[0] = '\0';
		m_status = kStatusFailed;
		return;
	}

	memcpy(m_source, source, length);
	m_source[length] = '\0';
	m_sourceLength = length;
	if (m_status == kStatusEmpty)
	{
		m_status = kStatusSourceSet;
	}
}

const char *ShaderProgram::getSource() const
{
	return m_source;
}

uint32_t ShaderProgram::getSourceLength() const
{
	return m_sourceLength;
}

ShaderProgram::Status ShaderProgram::getStatus() const
{
	return m_status;
}

void ShaderProgram::setStatus(Status status)
{
	m_status = status;
}

const char *ShaderProgram::getInfoLog() const
{
	return m_infoLog;
}

void ShaderProgram::setInfoLog(const char *log)
{
	if (log == 0)
	{
		m_infoLog[0] = '\0';
		return;
	}

	uint32_t index = 0;
	while (log[index] != '\0' && index + 1 < kg_maxInfoLogLength)
	{
		m_infoLog[index] = log[index];
		index++;
	}
	m_infoLog[index] = '\0';
}

const void *ShaderProgram::getGxpBinary() const
{
	return m_gxpBinary;
}

uint32_t ShaderProgram::getGxpBinarySize() const
{
	return m_gxpSize;
}

bool ShaderProgram::compile()
{
	SGXL_LOG_WARN("sgxl::ShaderProgram::compile: not implemented yet (WP3)");
	m_status = kStatusFailed;
	return false;
}

} // namespace sgxl
