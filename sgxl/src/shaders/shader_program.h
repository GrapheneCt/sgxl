#ifndef SGXL_SHADERS_SHADER_PROGRAM_H
#define SGXL_SHADERS_SHADER_PROGRAM_H

#include "utils/common_types.h"

// sgxl::ShaderProgram - standalone GL-side shader object stub.
//
// Holds the GLSL source, an info log and a GXP binary slot. It is not used by the
// pluggable shader pipeline (shader_pipeline.h); compile() reports failure. The
// pipeline's GPU-side executable object is sgxl::BackendProgram (src/backend/program.*).

namespace sgxl {

class ShaderProgram
{
public:

	enum Stage
	{
		kStageVertex = 0,
		kStageFragment,
		kStageCount
	};

	enum Status
	{
		kStatusEmpty = 0,
		kStatusSourceSet,
		kStatusCompiled,
		kStatusFailed
	};

	ShaderProgram();

	void reset();

	void setStage(Stage stage);
	Stage getStage() const;

	void setSource(const char *source, uint32_t length);
	const char *getSource() const;
	uint32_t getSourceLength() const;

	Status getStatus() const;
	void setStatus(Status status);

	const char *getInfoLog() const;
	void setInfoLog(const char *log);

	const void *getGxpBinary() const;
	uint32_t getGxpBinarySize() const;

	bool compile();

private:

	static const uint32_t kg_maxSourceLength = 64 * 1024;
	static const uint32_t kg_maxInfoLogLength = 1024;

	Stage m_stage;
	Status m_status;
	uint32_t m_sourceLength;
	uint32_t m_gxpSize;
	char m_source[kg_maxSourceLength];
	char m_infoLog[kg_maxInfoLogLength];
	void *m_gxpBinary;
};

} // namespace sgxl

#endif // SGXL_SHADERS_SHADER_PROGRAM_H
