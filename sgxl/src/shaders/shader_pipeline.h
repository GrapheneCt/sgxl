#ifndef SGXL_SHADERS_SHADER_PIPELINE_H
#define SGXL_SHADERS_SHADER_PIPELINE_H

#include "shaders/shader_lock.h"
#include "shaders/shader_types.h"

// sgxl shader subsystem - pluggable pipeline interface.
//
// DESIGN: docs/design/drafts/shader_pipeline.h. The pipeline keeps the split
// preprocess / translate / compile / reflect / binary cache:
//   * registry + selection + provider adapter;
//   * GXP reflection;
//   * SceShaccCg compiler stage (host builds substitute a GXP fixture compiler);
//   * GLSL preprocessor / translator;
//   * binary cache and precompiled-binary path.

namespace sgxl {

class ProgramLayer;
struct ProgramLayerConfig;

// ---------------------------------------------------------------------------
// Capabilities
// ---------------------------------------------------------------------------

enum ShaderPipelineCapability
{
	kShaderPipelineCapGlslSource = 1u << 0,
	kShaderPipelineCapCgSource = 1u << 1,
	kShaderPipelineCapPrecompiledBlob = 1u << 2,
	kShaderPipelineCapDiskCache = 1u << 3,
	kShaderPipelineCapAsyncCompile = 1u << 4,
	kShaderPipelineCapCustomEmitLayer = 1u << 5,
	kShaderPipelineCapThreadSafeCompile = 1u << 6,
	kShaderPipelineCapExposedStages = 1u << 7,
	kShaderPipelineCapStrippedBinary = 1u << 8
};

// ---------------------------------------------------------------------------
// Configuration passed to ShaderPipeline::initialize()
// ---------------------------------------------------------------------------

struct ShaderPipelineConfig
{
	uint32_t m_structVersion;
	ShaderPipelineId m_pipelineId;
	Allocator m_allocator; // zeroed = internal allocator
	ShaderLogCallback m_log;
	void *m_logUserData;
	ProgramCacheConfig m_cache;
	const char *m_cachePathOverride;
	const char *m_compilerModulePath;
	uint32_t m_flags;
	uint32_t m_reserved[3];
};

// ---------------------------------------------------------------------------
// Compile request / job state
// ---------------------------------------------------------------------------

struct ShaderCompileRequest
{
	uint32_t m_structVersion;
	uint32_t m_unitCount; // 1 or 2
	ShaderSource m_units[kShaderStageCount];
	ShaderCompileOptions m_options;
	const char *m_debugName;
	const char *m_cachePath;
	uint64_t m_sourceHash;
	uint64_t m_linkHash;
	const ProgramBinary *m_precompiledBinary; // binary API path, optional
	uint32_t m_flags;
	uint32_t m_reserved[3];
};

enum CompileJobState
{
	kCompileJobInvalid = 0,
	kCompileJobPending = 1,
	kCompileJobRunning = 2,
	kCompileJobSucceeded = 3,
	kCompileJobFailed = 4,
	kCompileJobCancelled = 5
};

typedef uint32_t CompileJobId;
static const CompileJobId kInvalidCompileJobId = 0xFFFFFFFFu;

// ---------------------------------------------------------------------------
// Stage interfaces
// ---------------------------------------------------------------------------

class ShaderPreprocessor
{
public:

	virtual ~ShaderPreprocessor();

	virtual ShaderResult initialize(const ShaderPipelineConfig &config) = 0;
	virtual void shutdown() = 0;
	virtual ShaderResult preprocess(const ShaderSource *units, uint32_t unitCount,
		const ShaderCompileOptions &options, OwnedText *outTexts) = 0;
	virtual void releaseText(OwnedText &text) = 0;
	virtual uint32_t getVersion() const = 0;
};

class ShaderTranslator
{
public:

	virtual ~ShaderTranslator();

	virtual ShaderResult initialize(const ShaderPipelineConfig &config) = 0;
	virtual void shutdown() = 0;
	virtual ShaderResult translate(const ShaderSource *units, uint32_t unitCount,
		const ShaderCompileOptions &options, OwnedText *outTexts) = 0;
	virtual void releaseText(OwnedText &text) = 0;
	virtual bool getOutputLanguage(uint32_t *outLanguagePerUnit) const = 0;
	virtual uint32_t getRequiredUnitCount() const = 0;
	virtual uint32_t getVersion() const = 0;
};

struct ShaderCompilerInput
{
	uint32_t m_structVersion;
	uint32_t m_stage;
	uint32_t m_sourceLanguage;
	const char *m_source;
	uint32_t m_sourceLength;
	uint64_t m_sourceHash;
	uint64_t m_linkHash;
	const ProgramBinary *m_precompiledBinary;
	ShaderCompileOptions m_options;
	const char *m_debugName;
	ShaderDiagnostics *m_diagnostics;
	uint32_t m_reserved[3];
};

class ShaderCompiler
{
public:

	virtual ~ShaderCompiler();

	virtual ShaderResult initialize(const ShaderPipelineConfig &config) = 0;
	virtual void shutdown() = 0;
	virtual ShaderResult compile(const ShaderCompilerInput &input, ProgramBinary *outBinary) = 0;
	virtual void releaseBinary(ProgramBinary &binary) = 0;
	virtual uint32_t getVersion() const = 0;
	virtual uint32_t getCapabilities() const = 0;
};

class ProgramReflector
{
public:

	virtual ~ProgramReflector();

	// Fills outReflection/outCode owned by this reflector until releaseReflection().
	virtual ShaderResult reflect(const ProgramBinary &binary, ReflectionMetadata *outReflection,
		ProgramCode *outCode) = 0;
	virtual void releaseReflection(ReflectionMetadata &reflection, ProgramCode &code) = 0;
	virtual uint32_t getFormat() const = 0;
	virtual uint32_t getVersion() const = 0;
};

class ProgramBinaryCache
{
public:

	virtual ~ProgramBinaryCache();

	virtual ShaderResult initialize(const ProgramCacheConfig &config,
		const ShaderPipelineConfig &pipelineConfig) = 0;
	virtual void shutdown() = 0;
	virtual ShaderResult load(const ProgramCacheKey &key, ProgramBinary *outBinary) = 0;
	virtual ShaderResult store(const ProgramCacheKey &key, const ProgramBinary &binary) = 0;
	virtual void releaseBinary(ProgramBinary &binary) = 0;
	virtual void flush() = 0;
	virtual uint32_t getFlags() const = 0;
};

// ---------------------------------------------------------------------------
// ShaderPipeline
// ---------------------------------------------------------------------------

class ShaderPipeline
{
public:

	virtual ~ShaderPipeline();

	virtual const char *getName() const = 0;
	virtual uint32_t getVersion() const = 0;
	virtual uint32_t getCapabilities() const = 0;

	virtual ShaderResult initialize(const ShaderPipelineConfig &config) = 0;
	virtual void shutdown() = 0;

	virtual ShaderPreprocessor *getPreprocessor();
	virtual ShaderTranslator *getTranslator();
	virtual ShaderCompiler *getCompiler();
	virtual ProgramReflector *getReflector();
	virtual ProgramBinaryCache *getBinaryCache();

	// Runs the stage sequence for one stage and fills outProgram.
	virtual ShaderResult compileProgram(const ShaderCompileRequest &request,
		CompiledProgram *outProgram) = 0;
	virtual void releaseProgram(CompiledProgram &program) = 0;

	// Builds a CompiledProgram from a compiler binary without invoking the compiler.
	virtual ShaderResult reflectProgram(const ProgramBinary &binary, uint32_t stage,
		CompiledProgram *outProgram);
	// Non-owning view of the compiler blob (for the GL binary API / cache writes).
	virtual ShaderResult getProgramBinary(const CompiledProgram &program,
		ProgramBinary *outBinary);

	// Optional async API (kShaderPipelineCapAsyncCompile); defaults are unsupported.
	virtual ShaderResult beginCompile(const ShaderCompileRequest &request,
		CompileJobId *outJob);
	virtual CompileJobState getCompileJobState(CompileJobId job);
	virtual ShaderResult takeCompileResult(CompileJobId job, CompiledProgram *outProgram);
	virtual void cancelCompile(CompileJobId job);

	// Optional custom emit layer (kShaderPipelineCapCustomEmitLayer); null = stock.
	virtual ProgramLayer *createProgramLayer(const ProgramLayerConfig &config);
	virtual void destroyProgramLayer(ProgramLayer *layer);

protected:

	ShaderResult compileThroughStages(const ShaderCompileRequest &request,
		CompiledProgram *outProgram);
	// Attaches diagnostics text to the compiled program result.
	void setDiagnostics(ShaderDiagnostics *diagnostics, uint32_t level, uint32_t code,
		uint32_t line, const char *message);

	ShaderPipelineConfig m_config;
};

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

struct ShaderPipelineInfo
{
	char m_name[kShaderPipelineNameLength];
	uint32_t m_nameLength;
	uint32_t m_pipelineId;
	uint32_t m_version;
	uint32_t m_capabilities;
	uint32_t m_flags;
	uint32_t m_reserved;
};

class ShaderPipelineRegistry
{
public:

	ShaderPipelineRegistry();
	~ShaderPipelineRegistry();

	void initialize(const Allocator &allocator);
	void shutdown();

	// Lazy initialization for the C API entry points: registers the default pipeline on
	// first use. Thread-safe (takes m_lock).
	bool ensureInitialized();

	ShaderResult registerPipeline(ShaderPipeline *pipeline, const char *name,
		uint32_t flags, const Allocator &allocator, ShaderPipelineId *outId);
	ShaderResult unregisterPipeline(ShaderPipelineId pipeline);

	ShaderPipelineId findPipeline(const char *name) const;

	ShaderPipeline *acquirePipeline(ShaderPipelineId pipeline);
	void releasePipeline(ShaderPipeline *pipeline);

	ShaderResult setDefaultPipeline(ShaderPipelineId pipeline);
	ShaderPipelineId getDefaultPipeline() const;

	ShaderResult getPipelineInfo(ShaderPipelineId pipeline, ShaderPipelineInfo *outInfo) const;
	// Name pointer owned by the registry; valid until the pipeline is unregistered.
	const char *getPipelineName(ShaderPipelineId pipeline) const;
	ShaderPipelineId getPipelineByIndex(uint32_t index) const;
	uint32_t getPipelineCount() const;

private:

	struct Entry
	{
		ShaderPipeline *m_pipeline;
		uint32_t m_refCount;
		uint32_t m_flags;
		uint32_t m_version;
		Allocator m_allocator;
		char m_name[kShaderPipelineNameLength];
	};

	Entry *findEntryLocked(ShaderPipelineId pipeline);
	const Entry *findEntryLocked(ShaderPipelineId pipeline) const;
	ShaderPipelineId findPipelineLocked(const char *name) const;
	int32_t findFreeSlotLocked() const;
	ShaderPipelineId idForSlot(uint32_t slot) const;
	void destroyEntryLocked(Entry *entry);
	void destroyEntry(Entry *entry);
	void initializeLocked(const Allocator &allocator);
	ShaderResult registerDefaultPipelineLocked();

	Entry m_entries[kMaxRegisteredShaderPipelines];
	uint32_t m_slotCount;
	ShaderPipelineId m_defaultId;
	Allocator m_allocator;
	uint32_t m_initialized;
	mutable ShaderLock m_lock;
};

// ---------------------------------------------------------------------------
// Factories
// ---------------------------------------------------------------------------

// Provider-backed pipeline (public C provider ABI). Implemented in provider_pipeline.*.
struct ProviderPipelineDesc;
ShaderPipeline *createProviderShaderPipeline(const ProviderPipelineDesc &desc,
	const Allocator &allocator);

// Default VitaGL-compatible pipeline (id 1, name "vitagl"): GLSL -> Cg translation,
// SceShaccCg compilation, GXP reflection, program cache and the precompiled-binary path.
ShaderPipeline *createVitaGlShaderPipeline(const Allocator &allocator);

} // namespace sgxl

#endif // SGXL_SHADERS_SHADER_PIPELINE_H
