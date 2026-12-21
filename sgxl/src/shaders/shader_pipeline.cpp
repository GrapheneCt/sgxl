#include "utils/dbg.h"
#include <stdio.h>
#include "shaders/shader_pipeline.h"

#include <new>

namespace sgxl {

// ---------------------------------------------------------------------------
// Stage interface defaults
// ---------------------------------------------------------------------------

ShaderPreprocessor::~ShaderPreprocessor()
{
}

ShaderTranslator::~ShaderTranslator()
{
}

ShaderCompiler::~ShaderCompiler()
{
}

ProgramReflector::~ProgramReflector()
{
}

ProgramBinaryCache::~ProgramBinaryCache()
{
}

// ---------------------------------------------------------------------------
// ShaderPipeline defaults
// ---------------------------------------------------------------------------

ShaderPipeline::~ShaderPipeline()
{
}

ShaderPreprocessor *ShaderPipeline::getPreprocessor()
{
	return 0;
}

ShaderTranslator *ShaderPipeline::getTranslator()
{
	return 0;
}

ShaderCompiler *ShaderPipeline::getCompiler()
{
	return 0;
}

ProgramReflector *ShaderPipeline::getReflector()
{
	return 0;
}

ProgramBinaryCache *ShaderPipeline::getBinaryCache()
{
	return 0;
}

void ShaderPipeline::setDiagnostics(ShaderDiagnostics *diagnostics, uint32_t level,
	uint32_t code, uint32_t line, const char *message)
{
	if (diagnostics == 0 || diagnostics->m_count >= kMaxShaderDiagnostics)
	{
		return;
	}

	ShaderDiagnostic &diagnostic = diagnostics->m_items[diagnostics->m_count];
	zeroMemory(&diagnostic, sizeof(diagnostic));
	diagnostic.m_level = level;
	diagnostic.m_code = code;
	diagnostic.m_line = line;
	copyString(diagnostic.m_message, kMaxShaderDiagnosticLength, message);
	diagnostics->m_count++;
}

ShaderResult ShaderPipeline::compileThroughStages(const ShaderCompileRequest &request,
	CompiledProgram *outProgram)
{
	if (outProgram == 0)
	{
		return kShaderResultInvalidArgument;
	}

	outProgram->reset();
	outProgram->m_structVersion = kCompiledProgramVersion;
	outProgram->m_pipelineId = m_config.m_pipelineId;
	outProgram->m_pipelineVersion = getVersion();
	outProgram->m_sourceHash = request.m_sourceHash;
	outProgram->m_linkHash = request.m_linkHash;

	// Stage accessors are allowed to be null for monolithic pipelines; the default
	// VitaGL-compatible pipeline overrides compileProgram() entirely.
	ShaderPreprocessor *preprocessor = getPreprocessor();
	ShaderTranslator *translator = getTranslator();
	ShaderCompiler *compiler = getCompiler();
	ProgramReflector *reflector = getReflector();
	if (preprocessor == 0 || translator == 0 || compiler == 0 || reflector == 0)
	{
		setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 1, 0,
			"shader pipeline stages are not implemented");
		return kShaderResultUnsupported;
	}

	// One-shot request resolution: the GL front end provides either one stage or a
	// vertex+fragment pair. Emit pipeline materializes one stage per call.
	if (request.m_unitCount == 0 || request.m_unitCount > kShaderStageCount)
	{
		setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 2, 0,
			"invalid shader unit count");
		return kShaderResultInvalidArgument;
	}

	// Cg sources are already in the compiler's input language: skip preprocessing and
	// translation (VitaGL's GL_CG_*_SHADER_EXT and the FFP generator path).
	if (request.m_unitCount == 1 && request.m_units[0].m_language == kShaderLanguageCg)
	{
		const ShaderSource &unit = request.m_units[0];
		ShaderCompilerInput input;
		zeroMemory(&input, sizeof(input));
		input.m_structVersion = kCompiledProgramVersion;
		input.m_stage = unit.m_stage;
		input.m_sourceLanguage = kShaderLanguageCg;
		input.m_source = unit.m_text;
		input.m_sourceLength = unit.m_length;
		input.m_sourceHash = request.m_sourceHash;
		input.m_linkHash = request.m_linkHash;
		input.m_options = request.m_options;
		input.m_debugName = unit.m_debugName != 0 ? unit.m_debugName
			: request.m_debugName;
		input.m_diagnostics = &outProgram->m_diagnostics;

		ProgramBinary binary;
		zeroMemory(&binary, sizeof(binary));
		ShaderResult result = compiler->compile(input, &binary);
		if (result != kShaderResultOk)
		{
			return result;
		}

		outProgram->m_binary = binary;
		outProgram->m_stage = unit.m_stage;
		result = reflector->reflect(binary, &outProgram->m_reflection, &outProgram->m_code);
		if (result != kShaderResultOk)
		{
			compiler->releaseBinary(outProgram->m_binary);
			outProgram->reset();
			return result;
		}
		outProgram->m_flags |= kCompiledProgramReflectionDecoded;
		return kShaderResultOk;
	}

	// Pair translation: the translator always receives the vertex stage first and the
	// fragment stage second, independent of which stage this call wants to produce. This
	// keeps the VS->FS varying binding session consistent for both halves of a linked
	// program (the GL link issues one pair request per output stage).
	uint32_t orderedIndex[kShaderStageCount] = { 0u, 0u };
	uint32_t outputIndex = 0u;
	{
		const uint32_t requestedStage = request.m_units[0].m_stage;
		for (uint32_t i = 0; i < request.m_unitCount; i++)
		{
			if (request.m_unitCount == 2 && request.m_units[0].m_stage == kShaderFragment
				&& request.m_units[1].m_stage == kShaderVertex)
			{
				orderedIndex[0] = 1u;
				orderedIndex[1] = 0u;
			}
			else
			{
				orderedIndex[i] = i;
			}
		}
		for (uint32_t i = 0; i < request.m_unitCount; i++)
		{
			if (request.m_units[orderedIndex[i]].m_stage == requestedStage)
			{
				outputIndex = i;
				break;
			}
		}
	}

	ShaderSource orderedUnits[kShaderStageCount];
	for (uint32_t i = 0; i < request.m_unitCount; i++)
	{
		orderedUnits[i] = request.m_units[orderedIndex[i]];
	}

	OwnedText preprocessed[kShaderStageCount];
	zeroMemory(preprocessed, sizeof(preprocessed));
	OwnedText translated[kShaderStageCount];
	zeroMemory(translated, sizeof(translated));

	ShaderResult result = preprocessor->preprocess(orderedUnits, request.m_unitCount,
		request.m_options, preprocessed);
	if (result != kShaderResultOk)
	{
		for (uint32_t i = 0; i < request.m_unitCount; i++)
		{
			preprocessor->releaseText(preprocessed[i]);
		}
		setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 3, 0,
			"shader preprocessing failed");
		return result;
	}

	// Translation works on source views; feed the preprocessed buffers back in.
	ShaderSource translatedUnits[kShaderStageCount];
	for (uint32_t i = 0; i < request.m_unitCount; i++)
	{
		translatedUnits[i] = orderedUnits[i];
		translatedUnits[i].m_text = preprocessed[i].m_data;
		translatedUnits[i].m_length = preprocessed[i].m_size;
	}

	result = translator->translate(translatedUnits, request.m_unitCount,
		request.m_options, translated);
	for (uint32_t i = 0; i < request.m_unitCount; i++)
	{
		preprocessor->releaseText(preprocessed[i]);
	}
	if (result != kShaderResultOk)
	{
		for (uint32_t i = 0; i < request.m_unitCount; i++)
		{
			translator->releaseText(translated[i]);
		}
		setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 4, 0,
			"shader translation failed");
		return result;
	}

	const uint32_t stage = request.m_units[0].m_stage < kShaderStageCount
		? request.m_units[0].m_stage : 0u;

	ShaderCompilerInput input;
	zeroMemory(&input, sizeof(input));
	input.m_structVersion = kCompiledProgramVersion;
	input.m_stage = stage;
	input.m_sourceLanguage = orderedUnits[outputIndex].m_language;
	input.m_source = translated[outputIndex].m_data;
	input.m_sourceLength = translated[outputIndex].m_size;
	input.m_sourceHash = request.m_sourceHash;
	input.m_linkHash = request.m_linkHash;
	input.m_options = request.m_options;
	input.m_debugName = request.m_debugName;
	input.m_diagnostics = &outProgram->m_diagnostics;

	ProgramBinary binary;
	zeroMemory(&binary, sizeof(binary));
	result = compiler->compile(input, &binary);
	for (uint32_t i = 0; i < request.m_unitCount; i++)
	{
		translator->releaseText(translated[i]);
	}
	if (result != kShaderResultOk)
	{
		return result;
	}

	outProgram->m_binary = binary;
	outProgram->m_stage = stage;
	result = reflector->reflect(binary, &outProgram->m_reflection, &outProgram->m_code);
	if (result != kShaderResultOk)
	{
		compiler->releaseBinary(outProgram->m_binary);
		outProgram->reset();
		return result;
	}

	outProgram->m_flags |= kCompiledProgramReflectionDecoded;
	return kShaderResultOk;
}

ShaderResult ShaderPipeline::reflectProgram(const ProgramBinary &binary, uint32_t stage,
	CompiledProgram *outProgram)
{
	if (outProgram == 0 || binary.m_data == 0 || binary.m_size == 0)
	{
		return kShaderResultInvalidArgument;
	}

	ProgramReflector *reflector = getReflector();
	if (reflector == 0 || reflector->getFormat() != binary.m_format)
	{
		return kShaderResultUnsupported;
	}

	outProgram->reset();
	outProgram->m_structVersion = kCompiledProgramVersion;
	outProgram->m_stage = stage;
	outProgram->m_pipelineId = m_config.m_pipelineId;
	outProgram->m_pipelineVersion = getVersion();
	outProgram->m_binary = binary;
	outProgram->m_flags |= kCompiledProgramBinaryShared;

	ShaderResult result = reflector->reflect(binary, &outProgram->m_reflection,
		&outProgram->m_code);
	if (result != kShaderResultOk)
	{
		outProgram->reset();
		return result;
	}

	outProgram->m_flags |= kCompiledProgramReflectionDecoded;
	return kShaderResultOk;
}

ShaderResult ShaderPipeline::getProgramBinary(const CompiledProgram &program,
	ProgramBinary *outBinary)
{
	if (outBinary == 0 || program.m_binary.m_data == 0)
	{
		return kShaderResultInvalidArgument;
	}

	*outBinary = program.m_binary;
	return kShaderResultOk;
}

ShaderResult ShaderPipeline::beginCompile(const ShaderCompileRequest &request,
	CompileJobId *outJob)
{
	SGXL_UNUSED(request);
	if (outJob != 0)
	{
		*outJob = kInvalidCompileJobId;
	}
	return kShaderResultUnsupported;
}

CompileJobState ShaderPipeline::getCompileJobState(CompileJobId job)
{
	SGXL_UNUSED(job);
	return kCompileJobInvalid;
}

ShaderResult ShaderPipeline::takeCompileResult(CompileJobId job, CompiledProgram *outProgram)
{
	SGXL_UNUSED(job);
	SGXL_UNUSED(outProgram);
	return kShaderResultUnsupported;
}

void ShaderPipeline::cancelCompile(CompileJobId job)
{
	SGXL_UNUSED(job);
}

ProgramLayer *ShaderPipeline::createProgramLayer(const ProgramLayerConfig &config)
{
	SGXL_UNUSED(config);
	return 0;
}

void ShaderPipeline::destroyProgramLayer(ProgramLayer *layer)
{
	SGXL_UNUSED(layer);
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

ShaderPipelineRegistry::ShaderPipelineRegistry() :
	m_slotCount(0),
	m_defaultId(kInvalidShaderPipelineId),
	m_initialized(0)
{
	zeroMemory(&m_entries[0], sizeof(m_entries));
	zeroMemory(&m_allocator, sizeof(m_allocator));
}

ShaderPipelineRegistry::~ShaderPipelineRegistry()
{
	shutdown();
}

ShaderPipelineId ShaderPipelineRegistry::idForSlot(uint32_t slot) const
{
	return (slot == 0) ? kDefaultShaderPipelineId
		: (kFirstUserShaderPipelineId + (slot - 1));
}

ShaderPipelineRegistry::Entry *ShaderPipelineRegistry::findEntryLocked(
	ShaderPipelineId pipeline)
{
	for (uint32_t i = 0; i < kMaxRegisteredShaderPipelines; i++)
	{
		if (m_entries[i].m_pipeline != 0 && idForSlot(i) == pipeline)
		{
			return &m_entries[i];
		}
	}
	return 0;
}

const ShaderPipelineRegistry::Entry *ShaderPipelineRegistry::findEntryLocked(
	ShaderPipelineId pipeline) const
{
	for (uint32_t i = 0; i < kMaxRegisteredShaderPipelines; i++)
	{
		if (m_entries[i].m_pipeline != 0 && idForSlot(i) == pipeline)
		{
			return &m_entries[i];
		}
	}
	return 0;
}

ShaderPipelineId ShaderPipelineRegistry::findPipelineLocked(const char *name) const
{
	if (name == 0)
	{
		return kInvalidShaderPipelineId;
	}

	for (uint32_t i = 0; i < kMaxRegisteredShaderPipelines; i++)
	{
		const Entry &entry = m_entries[i];
		if (entry.m_pipeline == 0)
		{
			continue;
		}

		const char *a = entry.m_name;
		const char *b = name;
		while (*a != '\0' && *a == *b)
		{
			a++;
			b++;
		}
		if (*a == '\0' && *b == '\0')
		{
			return idForSlot(i);
		}
	}
	return kInvalidShaderPipelineId;
}

int32_t ShaderPipelineRegistry::findFreeSlotLocked() const
{
	// Slot 0 is reserved for the default pipeline; user pipelines start at slot 1.
	for (uint32_t i = 1; i < kMaxRegisteredShaderPipelines; i++)
	{
		if (m_entries[i].m_pipeline == 0)
		{
			return (int32_t)i;
		}
	}
	return -1;
}

void ShaderPipelineRegistry::initializeLocked(const Allocator &allocator)
{
	if (m_initialized != 0)
	{
		return;
	}

	m_allocator = allocator;
	zeroMemory(&m_entries[0], sizeof(m_entries));
	m_slotCount = 0;
	m_defaultId = kInvalidShaderPipelineId;
	m_initialized = 1;
}

void ShaderPipelineRegistry::initialize(const Allocator &allocator)
{
	m_lock.lock();
	initializeLocked(allocator);
	m_lock.unlock();
}

ShaderResult ShaderPipelineRegistry::registerDefaultPipelineLocked()
{
	if (m_entries[0].m_pipeline != 0)
	{
		return kShaderResultOk;
	}

	ShaderPipeline *pipeline = createVitaGlShaderPipeline(m_allocator);
	if (pipeline == 0)
	{
		return kShaderResultOutOfMemory;
	}

	ShaderPipelineConfig config;
	zeroMemory(&config, sizeof(config));
	config.m_structVersion = kCompiledProgramVersion;
	config.m_pipelineId = kDefaultShaderPipelineId;
	config.m_allocator = m_allocator;

	ShaderResult result = pipeline->initialize(config);
	if (result != kShaderResultOk)
	{
		pipeline->~ShaderPipeline();
		freeMemory(m_allocator, pipeline);
		return result;
	}

	Entry &entry = m_entries[0];
	zeroMemory(&entry, sizeof(entry));
	entry.m_pipeline = pipeline;
	entry.m_refCount = 1; // registry reference
	entry.m_version = pipeline->getVersion();
	entry.m_allocator = m_allocator;
	copyString(entry.m_name, kShaderPipelineNameLength, pipeline->getName());
	m_slotCount++;
	m_defaultId = kDefaultShaderPipelineId;
	return kShaderResultOk;
}

bool ShaderPipelineRegistry::ensureInitialized()
{
	m_lock.lock();
	if (m_initialized == 0)
	{
		initializeLocked(createInternalHeapAllocator());
	}
	const ShaderResult result = registerDefaultPipelineLocked();
	m_lock.unlock();
	return result == kShaderResultOk;
}

void ShaderPipelineRegistry::shutdown()
{
	m_lock.lock();
	for (uint32_t i = 0; i < kMaxRegisteredShaderPipelines; i++)
	{
		destroyEntryLocked(&m_entries[i]);
	}
	m_slotCount = 0;
	m_defaultId = kInvalidShaderPipelineId;
	m_initialized = 0;
	m_lock.unlock();
}

void ShaderPipelineRegistry::destroyEntryLocked(Entry *entry)
{
	if (entry->m_pipeline != 0)
	{
		entry->m_pipeline->shutdown();
		entry->m_pipeline->~ShaderPipeline();
		freeMemory(entry->m_allocator, entry->m_pipeline);
	}
	zeroMemory(entry, sizeof(*entry));
}

void ShaderPipelineRegistry::destroyEntry(Entry *entry)
{
	destroyEntryLocked(entry);
}

ShaderResult ShaderPipelineRegistry::registerPipeline(ShaderPipeline *pipeline,
	const char *name, uint32_t flags, const Allocator &allocator, ShaderPipelineId *outId)
{
	if (pipeline == 0 || name == 0 || name[0] == '\0' || outId == 0)
	{
		return kShaderResultInvalidArgument;
	}

	m_lock.lock();
	if (m_initialized == 0)
	{
		initializeLocked(Allocator());
	}
	registerDefaultPipelineLocked();

	ShaderResult result = kShaderResultOk;
	const int32_t slot = findFreeSlotLocked();
	if (slot < 0)
	{
		result = kShaderResultOutOfMemory;
	}
	else if (findPipelineLocked(name) != kInvalidShaderPipelineId)
	{
		result = kShaderResultInvalidArgument;
	}

	if (result == kShaderResultOk)
	{
		Entry &entry = m_entries[slot];
		zeroMemory(&entry, sizeof(entry));
		entry.m_pipeline = pipeline;
		entry.m_refCount = 1; // registry reference
		entry.m_flags = flags;
		entry.m_version = pipeline->getVersion();
		entry.m_allocator = allocator;
		copyString(entry.m_name, kShaderPipelineNameLength, name);
		m_slotCount++;
		*outId = idForSlot((uint32_t)slot);
	}
	m_lock.unlock();

	if (result != kShaderResultOk)
	{
		pipeline->shutdown();
		pipeline->~ShaderPipeline();
		freeMemory(allocator, pipeline);
	}
	return result;
}

ShaderResult ShaderPipelineRegistry::unregisterPipeline(ShaderPipelineId pipeline)
{
	if (pipeline == kDefaultShaderPipelineId)
	{
		return kShaderResultInvalidArgument;
	}

	m_lock.lock();
	Entry *entry = findEntryLocked(pipeline);
	ShaderResult result = kShaderResultOk;
	if (entry == 0)
	{
		result = kShaderResultInvalidArgument;
	}
	else if (entry->m_refCount > 1)
	{
		// Pipelines still referenced by live contexts cannot be destroyed; the caller
		// must drop the references first (see ShaderPipelineRegistry::releasePipeline).
		// kShaderResultError is used for "busy" here; the C API maps it to SGXL_ERROR_-
		// SHADER_PIPELINE_BUSY.
		result = kShaderResultError;
	}
	else
	{
		destroyEntryLocked(entry);
		m_slotCount--;
		if (m_defaultId == pipeline)
		{
			m_defaultId = kDefaultShaderPipelineId;
		}
	}
	m_lock.unlock();
	return result;
}

ShaderPipelineId ShaderPipelineRegistry::findPipeline(const char *name) const
{
	m_lock.lock();
	const ShaderPipelineId result = findPipelineLocked(name);
	m_lock.unlock();
	return result;
}

ShaderPipeline *ShaderPipelineRegistry::acquirePipeline(ShaderPipelineId pipeline)
{
	m_lock.lock();
	Entry *entry = findEntryLocked(pipeline);
	ShaderPipeline *result = 0;
	if (entry != 0 && entry->m_pipeline != 0)
	{
		entry->m_refCount++;
		result = entry->m_pipeline;
	}
	m_lock.unlock();
	return result;
}

void ShaderPipelineRegistry::releasePipeline(ShaderPipeline *pipeline)
{
	if (pipeline == 0)
	{
		return;
	}

	m_lock.lock();
	for (uint32_t i = 0; i < kMaxRegisteredShaderPipelines; i++)
	{
		Entry &entry = m_entries[i];
		if (entry.m_pipeline != pipeline)
		{
			continue;
		}
		if (entry.m_refCount > 1)
		{
			entry.m_refCount--;
		}
		break;
	}
	m_lock.unlock();
}

ShaderResult ShaderPipelineRegistry::setDefaultPipeline(ShaderPipelineId pipeline)
{
	m_lock.lock();
	const Entry *entry = findEntryLocked(pipeline);
	const ShaderResult result = (entry != 0) ? kShaderResultOk : kShaderResultInvalidArgument;
	if (result == kShaderResultOk)
	{
		m_defaultId = pipeline;
	}
	m_lock.unlock();
	return result;
}

ShaderPipelineId ShaderPipelineRegistry::getDefaultPipeline() const
{
	m_lock.lock();
	const ShaderPipelineId result = m_defaultId;
	m_lock.unlock();
	return result;
}

ShaderResult ShaderPipelineRegistry::getPipelineInfo(ShaderPipelineId pipeline,
	ShaderPipelineInfo *outInfo) const
{
	if (outInfo == 0)
	{
		return kShaderResultInvalidArgument;
	}

	m_lock.lock();
	const Entry *entry = findEntryLocked(pipeline);
	ShaderResult result = (entry != 0) ? kShaderResultOk : kShaderResultInvalidArgument;
	if (result == kShaderResultOk)
	{
		zeroMemory(outInfo, sizeof(*outInfo));
		copyString(outInfo->m_name, kShaderPipelineNameLength, entry->m_name);
		outInfo->m_nameLength = stringLength(entry->m_name);
		outInfo->m_pipelineId = pipeline;
		outInfo->m_version = entry->m_version;
		outInfo->m_capabilities = entry->m_pipeline->getCapabilities();
		outInfo->m_flags = entry->m_flags;
	}
	m_lock.unlock();
	return result;
}

const char *ShaderPipelineRegistry::getPipelineName(ShaderPipelineId pipeline) const
{
	m_lock.lock();
	const Entry *entry = findEntryLocked(pipeline);
	const char *result = entry != 0 ? entry->m_name : 0;
	m_lock.unlock();
	return result;
}

ShaderPipelineId ShaderPipelineRegistry::getPipelineByIndex(uint32_t index) const
{
	m_lock.lock();
	ShaderPipelineId result = kInvalidShaderPipelineId;
	uint32_t seen = 0;
	for (uint32_t i = 0; i < kMaxRegisteredShaderPipelines; i++)
	{
		if (m_entries[i].m_pipeline == 0)
		{
			continue;
		}
		if (seen == index)
		{
			result = idForSlot(i);
			break;
		}
		seen++;
	}
	m_lock.unlock();
	return result;
}

uint32_t ShaderPipelineRegistry::getPipelineCount() const
{
	m_lock.lock();
	uint32_t count = 0;
	for (uint32_t i = 0; i < kMaxRegisteredShaderPipelines; i++)
	{
		if (m_entries[i].m_pipeline != 0)
		{
			count++;
		}
	}
	m_lock.unlock();
	return count;
}

} // namespace sgxl