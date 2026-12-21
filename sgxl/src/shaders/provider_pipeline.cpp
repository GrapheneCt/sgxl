#include "shaders/provider_pipeline.h"

#include <new>

#include "shaders/gxp_reflector.h"

namespace sgxl {

namespace {

uint32_t toPublicStage(uint32_t stage)
{
	return stage == kShaderFragment ? 1u : 0u;
}

uint32_t toPublicLanguage(uint32_t language)
{
	switch (language)
	{
	case kShaderLanguageGlslDesktop:
		return SGXL_SHADER_LANGUAGE_GLSL_DESKTOP;
	case kShaderLanguageCg:
		return SGXL_SHADER_LANGUAGE_CG;
	case kShaderLanguagePrecompiled:
		return SGXL_SHADER_LANGUAGE_PRECOMPILED;
	default:
		return SGXL_SHADER_LANGUAGE_GLSL_ES;
	}
}

uint32_t toPublicOptions(uint32_t flags)
{
	uint32_t result = 0;
	if (flags & kShaderCompileFastMath)
	{
		result |= SGXL_SHADER_COMPILE_FAST_MATH;
	}
	if (flags & kShaderCompileFastPrecision)
	{
		result |= SGXL_SHADER_COMPILE_FAST_PRECISION;
	}
	if (flags & kShaderCompileFastInt)
	{
		result |= SGXL_SHADER_COMPILE_FAST_INT;
	}
	if (flags & kShaderCompileWarningsAsErrors)
	{
		result |= SGXL_SHADER_COMPILE_WARN_AS_ERROR;
	}
	if (flags & kShaderCompilePedantic)
	{
		result |= SGXL_SHADER_COMPILE_PEDANTIC;
	}
	if (flags & kShaderCompileStripSymbols)
	{
		result |= SGXL_SHADER_COMPILE_STRIP_SYMBOLS;
	}
	if (flags & kShaderCompilePairTranslation)
	{
		result |= SGXL_SHADER_COMPILE_PAIR_TRANSLATE;
	}
	if (flags & kShaderCompilePreferLowPrecision)
	{
		result |= SGXL_SHADER_COMPILE_LOW_PRECISION;
	}
	if (flags & kShaderCompileAllowDiskCache)
	{
		result |= SGXL_SHADER_COMPILE_ALLOW_DISK_CACHE;
	}
	return result;
}

const uint32_t kProviderOwnerKind = 0x50525644u; // "PRVD"

class ProviderShaderPipeline : public ShaderPipeline
{
public:

	ProviderShaderPipeline() :
		m_initialized(0)
	{
		zeroMemory(&m_desc, sizeof(m_desc));
	}

	const char *getName() const override
	{
		return m_desc.m_name;
	}

	uint32_t getVersion() const override
	{
		return m_desc.m_version;
	}

	uint32_t getCapabilities() const override
	{
		return m_desc.m_capabilities;
	}

	ShaderResult initialize(const ShaderPipelineConfig &config) override
	{
		if (m_initialized != 0)
		{
			return kShaderResultOk;
		}
		if (m_desc.m_provider.compileStage == 0)
		{
			return kShaderResultUnsupported;
		}

		m_config = config;
		if (!isAllocatorValid(m_config.m_allocator))
		{
			zeroMemory(&m_config.m_allocator, sizeof(m_config.m_allocator));
		}

		GxpReflectorConfig reflectorConfig;
		zeroMemory(&reflectorConfig, sizeof(reflectorConfig));
		reflectorConfig.m_structVersion = kCompiledProgramVersion;
		reflectorConfig.m_allocator = m_config.m_allocator;
		reflectorConfig.m_usseAlignment = 16;
		ShaderResult result = m_reflector.initialize(reflectorConfig);
		if (result != kShaderResultOk)
		{
			return result;
		}
		m_initialized = 1;
		return kShaderResultOk;
	}

	void shutdown() override
	{
		if (m_initialized == 0)
		{
			return;
		}
		m_reflector.shutdown();
		m_initialized = 0;
	}

	ProgramReflector *getReflector() override
	{
		return &m_reflector;
	}

	ShaderResult compileProgram(const ShaderCompileRequest &request,
		CompiledProgram *outProgram) override
	{
		if (outProgram == 0 || m_initialized == 0) {
			return kShaderResultInvalidArgument;
		}
		outProgram->reset();

		// Precompiled path needs no provider call: the caller supplies the GXP bytes.
		if (request.m_precompiledBinary != 0)
		{
			uint32_t stage = kShaderVertex;
			if (request.m_unitCount != 0 && request.m_units[0].m_stage < kShaderStageCount)
			{
				stage = request.m_units[0].m_stage;
			}
			ShaderResult result = reflectProgram(*request.m_precompiledBinary, stage,
				outProgram);
			if (result != kShaderResultOk && outProgram->m_diagnostics.m_count == 0)
			{
				setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 20, 0,
					"provider precompiled GXP reflection failed");
			}
			return result;
		}

		if (request.m_unitCount == 0 || request.m_unitCount > kShaderStageCount)
		{
			return kShaderResultInvalidArgument;
		}

		const ShaderSource &unit = request.m_units[0];
		if (unit.m_stage >= kShaderStageCount || unit.m_text == 0)
		{
			return kShaderResultInvalidArgument;
		}
		if (unit.m_language == kShaderLanguageGlslEs
			&& (m_desc.m_capabilities & kShaderPipelineCapGlslSource) == 0)
		{
			return kShaderResultUnsupported;
		}
		if (unit.m_language == kShaderLanguageCg
			&& (m_desc.m_capabilities & kShaderPipelineCapCgSource) == 0)
		{
			return kShaderResultUnsupported;
		}

		SgxlShaderCompileRequest publicRequest;
		zeroMemory(&publicRequest, sizeof(publicRequest));
		publicRequest.sStructSize = (uint32_t)sizeof(publicRequest);
		publicRequest.sStage = toPublicStage(unit.m_stage);
		publicRequest.sSourceLanguage = toPublicLanguage(unit.m_language);
		publicRequest.sOptionsFlags = toPublicOptions(request.m_options.m_flags);
		publicRequest.sSource = unit.m_text;
		publicRequest.sSourceLength = unit.m_length;
		publicRequest.sOptimizationLevel = request.m_options.m_optimizationLevel;
		publicRequest.sWarningLevel = request.m_options.m_warningLevel;
		publicRequest.sSourceHash = request.m_sourceHash;
		publicRequest.sLinkHash = request.m_linkHash;
		publicRequest.sDebugName = request.m_debugName;

		SgxlShaderCompileResult publicResult;
		zeroMemory(&publicResult, sizeof(publicResult));
		publicResult.sStructSize = (uint32_t)sizeof(publicResult);

		ShaderResult result = kShaderResultOk;
		const bool fromProvider = m_desc.m_provider.compileStage(m_desc.m_userData,
			&publicRequest, &publicResult) != 0;
		if (!fromProvider)
		{
			setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 21, 0,
				"shader pipeline provider compileStage failed");
			if (publicResult.sDiagnostics != 0 && publicResult.sDiagnosticsLength != 0)
			{
				setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 22, 0,
					publicResult.sDiagnostics);
			}
			return kShaderResultCompileFailed;
		}

		if (publicResult.sBinaryFormat != SGXL_PROGRAM_BINARY_GXP
			|| publicResult.sBinaryData == 0 || publicResult.sBinarySize < 0x9cu
			|| publicResult.sStage != publicRequest.sStage)
		{
			setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 23, 0,
				"shader pipeline provider returned an invalid binary");
			if (m_desc.m_provider.releaseResult != 0)
			{
				m_desc.m_provider.releaseResult(m_desc.m_userData, &publicResult);
			}
			return kShaderResultReflectFailed;
		}

		ProgramBinary binary;
		zeroMemory(&binary, sizeof(binary));
		binary.m_format = kProgramBinaryGxp;
		binary.m_size = publicResult.sBinarySize;
		binary.m_data = publicResult.sBinaryData;
		binary.m_flags = publicResult.sFlags;

		outProgram->m_structVersion = kCompiledProgramVersion;
		outProgram->m_stage = unit.m_stage;
		outProgram->m_pipelineId = m_config.m_pipelineId;
		outProgram->m_pipelineVersion = m_desc.m_version;
		outProgram->m_sourceHash = request.m_sourceHash;
		outProgram->m_linkHash = request.m_linkHash;
		outProgram->m_binary = binary;
		outProgram->m_flags |= kCompiledProgramBinaryShared;
		outProgram->m_ownerData = &publicResult;
		outProgram->m_ownerKind = kProviderOwnerKind;

		result = m_reflector.reflect(binary, &outProgram->m_reflection, &outProgram->m_code);
		if (result != kShaderResultOk)
		{
			if (m_desc.m_provider.releaseResult != 0)
			{
				m_desc.m_provider.releaseResult(m_desc.m_userData, &publicResult);
			}
			outProgram->reset();
			setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 24, 0,
				"provider GXP reflection failed");
			return result;
		}
		outProgram->m_flags |= kCompiledProgramReflectionDecoded;
		return kShaderResultOk;
	}

	void releaseProgram(CompiledProgram &program) override
	{
		if (program.m_reflection.m_owner != 0)
		{
			m_reflector.releaseReflection(program.m_reflection, program.m_code);
		}
		if (program.m_ownerKind == kProviderOwnerKind && program.m_ownerData != 0)
		{
			if (m_desc.m_provider.releaseResult != 0)
			{
				m_desc.m_provider.releaseResult(m_desc.m_userData,
					(SgxlShaderCompileResult *)program.m_ownerData);
			}
		}
		program.reset();
	}

	void setDesc(const ProviderPipelineDesc &desc)
	{
		m_desc = desc;
	}

private:

	ProviderPipelineDesc m_desc;
	GxpReflector m_reflector;
	uint32_t m_initialized;
};

} // namespace

ShaderPipeline *createProviderShaderPipeline(const ProviderPipelineDesc &desc,
	const Allocator &allocator)
{
	void *storage = allocateMemory(allocator, sizeof(ProviderShaderPipeline), 8);
	if (storage == 0)
	{
		return 0;
	}
	ProviderShaderPipeline *pipeline = new(storage) ProviderShaderPipeline();
	pipeline->setDesc(desc);
	return pipeline;
}

} // namespace sgxl
