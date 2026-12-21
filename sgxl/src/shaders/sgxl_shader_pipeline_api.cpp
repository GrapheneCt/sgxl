#include "sgxl/sgxl_ext.h"
#include "sgxl/sgxl_shader_pipeline.h"

#include "core/library.h"
#include "shaders/provider_pipeline.h"
#include "shaders/shader_pipeline.h"

// Public C API implementation for the pluggable shader pipeline selection/registration
// (docs/design/SHADER_PIPELINE_API.md).
//
// The registry is a file-scope object (constructed at module load, lock included); the
// C entry points lazily register the built-in default pipeline on first use. Per-context
// selections are kept in a small table (sgxlSetContextShaderPipeline() /
// sgxlGetContextShaderPipeline()); the library compiles with the registry default
// acquired when it initializes.

namespace sgxl {

// The registry itself is owned by the library singleton (core/library.cpp); the front
// end and this C API must share the same instance so that pipeline selection affects
// actual shader compilations.
ShaderPipelineRegistry &getShaderPipelineRegistry();

namespace {

ShaderPipelineRegistry &registry()
{
	return getShaderPipelineRegistry();
}

static const uint32_t kMaxContextOverrides = 8u;

struct ContextOverride
{
	EGLContext m_context;
	SgxlShaderPipelineId m_pipeline;
};

ShaderLock s_contextLock;
ContextOverride s_contextOverrides[kMaxContextOverrides];

bool ensureRegistry()
{
	return registry().ensureInitialized();
}

void ensureContextTable()
{
	static uint32_t initialized = 0;
	if (initialized == 0)
	{
		for (uint32_t i = 0; i < kMaxContextOverrides; i++)
		{
			s_contextOverrides[i].m_context = 0;
			s_contextOverrides[i].m_pipeline = SGXL_SHADER_PIPELINE_INVALID;
		}
		initialized = 1;
	}
}

void setApiError(int32_t error)
{
	Library::get().setLastError(error);
}

void clearApiError()
{
	Library::get().setLastError(SGXL_ERROR_NONE);
}

uint32_t mapPublicCapabilities(uint32_t capabilities)
{
	// Public and internal capability bit layouts are identical by design.
	return capabilities;
}

bool validatePipelineDesc(const SgxlShaderPipelineDesc *desc)
{
	if (desc == 0 || desc->sName == 0 || desc->sProvider == 0)
	{
		return false;
	}
	const uint32_t nameLength = stringLength(desc->sName);
	if (nameLength == 0 || nameLength >= SGXL_SHADER_PIPELINE_NAME_MAX)
	{
		return false;
	}
	if (desc->sProvider->sStructSize != (uint32_t)sizeof(SgxlShaderPipelineProvider))
	{
		return false;
	}
	if (desc->sProvider->sVersion != 1 || desc->sProvider->compileStage == 0)
	{
		return false;
	}
	return true;
}

ContextOverride *findContextOverride(EGLContext context)
{
	for (uint32_t i = 0; i < kMaxContextOverrides; i++)
	{
		if (s_contextOverrides[i].m_context == context
			&& s_contextOverrides[i].m_pipeline != SGXL_SHADER_PIPELINE_INVALID)
		{
			return &s_contextOverrides[i];
		}
	}
	return 0;
}

ContextOverride *allocateContextOverride(EGLContext context)
{
	ContextOverride *existing = findContextOverride(context);
	if (existing != 0)
	{
		return existing;
	}
	for (uint32_t i = 0; i < kMaxContextOverrides; i++)
	{
		if (s_contextOverrides[i].m_pipeline == SGXL_SHADER_PIPELINE_INVALID)
		{
			s_contextOverrides[i].m_context = context;
			return &s_contextOverrides[i];
		}
	}
	return 0;
}

} // namespace
} // namespace sgxl

using namespace sgxl;

SGXL_API SgxlShaderPipelineId sgxlRegisterShaderPipeline(const SgxlShaderPipelineDesc *desc)
{
	clearApiError();
	ensureRegistry();
	if (!validatePipelineDesc(desc))
	{
		setApiError(SGXL_ERROR_SHADER_PIPELINE);
		return SGXL_SHADER_PIPELINE_INVALID;
	}

	ProviderPipelineDesc internalDesc;
	zeroMemory(&internalDesc, sizeof(internalDesc));
	copyString(internalDesc.m_name, kShaderPipelineNameLength, desc->sName);
	internalDesc.m_version = desc->sVersion;
	internalDesc.m_capabilities = mapPublicCapabilities(desc->sCapabilities);
	internalDesc.m_provider = *desc->sProvider;
	internalDesc.m_userData = desc->sUserData;

	Allocator allocator; // zeroed: sgxl internal allocator
	zeroMemory(&allocator, sizeof(allocator));
	ShaderPipeline *pipeline = createProviderShaderPipeline(internalDesc, allocator);
	if (pipeline == 0)
	{
		setApiError(SGXL_ERROR_OUT_OF_MEMORY);
		return SGXL_SHADER_PIPELINE_INVALID;
	}

	SgxlShaderPipelineId id = SGXL_SHADER_PIPELINE_INVALID;
	const ShaderResult result = registry().registerPipeline(pipeline, desc->sName, 0,
		allocator, &id);
	if (result != kShaderResultOk)
	{
		setApiError(result == kShaderResultInvalidArgument
			? SGXL_ERROR_INVALID_ARGUMENT : SGXL_ERROR_OUT_OF_MEMORY);
		return SGXL_SHADER_PIPELINE_INVALID;
	}
	return id;
}

SGXL_API SgxlBool sgxlUnregisterShaderPipeline(SgxlShaderPipelineId pipeline)
{
	clearApiError();
	ensureRegistry();
	if (pipeline == SGXL_SHADER_PIPELINE_DEFAULT)
	{
		setApiError(SGXL_ERROR_SHADER_PIPELINE_BUSY);
		return 0;
	}
	const ShaderResult result = registry().unregisterPipeline(pipeline);
	if (result == kShaderResultError)
	{
		setApiError(SGXL_ERROR_SHADER_PIPELINE_BUSY);
		return 0;
	}
	if (result != kShaderResultOk)
	{
		setApiError(SGXL_ERROR_SHADER_PIPELINE_NOT_FOUND);
		return 0;
	}
	return 1;
}

SGXL_API SgxlBool sgxlSetShaderPipeline(SgxlShaderPipelineId pipeline)
{
	clearApiError();
	ensureRegistry();
	const ShaderResult result = registry().setDefaultPipeline(pipeline);
	if (result != kShaderResultOk)
	{
		setApiError(SGXL_ERROR_SHADER_PIPELINE_NOT_FOUND);
		return 0;
	}
	return 1;
}

SGXL_API SgxlShaderPipelineId sgxlGetShaderPipeline(void)
{
	clearApiError();
	ensureRegistry();
	const SgxlShaderPipelineId id = registry().getDefaultPipeline();
	return id != SGXL_SHADER_PIPELINE_INVALID ? id : SGXL_SHADER_PIPELINE_DEFAULT;
}

SGXL_API SgxlBool sgxlSetContextShaderPipeline(EGLContext context,
	SgxlShaderPipelineId pipeline)
{
	clearApiError();
	ensureRegistry();
	if (pipeline != SGXL_SHADER_PIPELINE_DEFAULT)
	{
		ShaderPipelineInfo info;
		if (registry().getPipelineInfo(pipeline, &info) != kShaderResultOk)
		{
			setApiError(SGXL_ERROR_SHADER_PIPELINE_NOT_FOUND);
			return 0;
		}
	}

	s_contextLock.lock();
	ensureContextTable();
	SgxlBool result = 1;
	if (pipeline == SGXL_SHADER_PIPELINE_DEFAULT)
	{
		ContextOverride *override = findContextOverride(context);
		if (override != 0)
		{
			override->m_pipeline = SGXL_SHADER_PIPELINE_INVALID;
		}
	}
	else
	{
		ContextOverride *override = allocateContextOverride(context);
		if (override == 0)
		{
			result = 0;
		}
		else
		{
			override->m_pipeline = pipeline;
		}
	}
	s_contextLock.unlock();

	if (result == 0)
	{
		setApiError(SGXL_ERROR_SHADER_PIPELINE_BUSY);
	}
	return result;
}

SGXL_API SgxlShaderPipelineId sgxlGetContextShaderPipeline(EGLContext context)
{
	clearApiError();
	ensureRegistry();
	s_contextLock.lock();
	ensureContextTable();
	const ContextOverride *override = findContextOverride(context);
	const SgxlShaderPipelineId id = override != 0 ? override->m_pipeline
		: registry().getDefaultPipeline();
	s_contextLock.unlock();
	return id != SGXL_SHADER_PIPELINE_INVALID ? id : SGXL_SHADER_PIPELINE_DEFAULT;
}

SGXL_API SgxlBool sgxlGetShaderPipelineInfo(SgxlShaderPipelineId pipeline,
	SgxlShaderPipelineInfo *info)
{
	clearApiError();
	ensureRegistry();
	if (info == 0 || info->sStructSize != (uint32_t)sizeof(SgxlShaderPipelineInfo))
	{
		setApiError(SGXL_ERROR_INVALID_ARGUMENT);
		return 0;
	}

	ShaderPipelineInfo internalInfo;
	const ShaderResult result = registry().getPipelineInfo(pipeline, &internalInfo);
	if (result != kShaderResultOk)
	{
		setApiError(SGXL_ERROR_SHADER_PIPELINE_NOT_FOUND);
		return 0;
	}

	info->sPipeline = pipeline;
	info->sVersion = internalInfo.m_version;
	info->sCapabilities = internalInfo.m_capabilities;
	info->sProviderFlags = internalInfo.m_flags;
	info->sName = registry().getPipelineName(pipeline);
	return 1;
}

SGXL_API SgxlShaderPipelineId sgxlFindShaderPipeline(const char *name)
{
	clearApiError();
	ensureRegistry();
	return registry().findPipeline(name);
}

SGXL_API uint32_t sgxlGetShaderPipelineCount(void)
{
	clearApiError();
	ensureRegistry();
	return registry().getPipelineCount();
}

SGXL_API SgxlShaderPipelineId sgxlGetShaderPipelineByIndex(uint32_t index)
{
	clearApiError();
	ensureRegistry();
	return registry().getPipelineByIndex(index);
}
