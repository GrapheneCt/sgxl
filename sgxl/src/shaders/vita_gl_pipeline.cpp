#include "shaders/vita_gl_pipeline.h"

#include <new>
#include <stdio.h>
#if defined(SGXL_HOST_BUILD)
#include <stdlib.h>
#include <string.h>
#endif

#include "shaders/gxp_reflector.h"
#include "shaders/shader_types.h"
#include "shaders/translator/glsl_stage.h"
#include "utils/dbg.h"

#include "shaders/program_cache.h"
#include "shaders/shaccg_compiler.h"

namespace sgxl {

namespace {

// Compile options / cache path configured through the public sgxl* API. Guarded by a
// small lock because compile options may be set from the main thread while a
// compilation runs on another thread.
ShaderLock s_optionLock;
ShaderCompileOptions s_compileOptions;
char s_cachePath[256];
uint32_t s_compileOptionsInitialized = 0;

void ensureCompileOptions()
{
	if (s_compileOptionsInitialized == 0)
	{
		zeroMemory(&s_compileOptions, sizeof(s_compileOptions));
		s_compileOptions.m_optimizationLevel = 3; // SgxlShaderOptLevel FAST (VitaGL default)
		s_compileOptions.m_warningLevel = 1;
		// Real VitaGL defaults (custom_shaders.c:295-297): fastmath on, fastprecision off,
		// fastint on. Match all three so Cg/GLSL shaders compile with the same optimization
		// flags as the real port.
		s_compileOptions.m_flags = kShaderCompileFastMath | kShaderCompileFastInt;
		s_cachePath[0] = '\0';
		s_compileOptionsInitialized = 1;
	}
}

// ---------------------------------------------------------------------------
// Compiler stage: real SceShaccCg on console, stub for the host parser test.
// ---------------------------------------------------------------------------

#if defined(SGXL_HOST_BUILD)

class HostCompilerStub : public ShaderCompiler
{
public:

	ShaderResult initialize(const ShaderPipelineConfig &config) override
	{
		SGXL_UNUSED(config);
		return kShaderResultOk;
	}

	void shutdown() override
	{
	}

	ShaderResult compile(const ShaderCompilerInput &input, ProgramBinary *outBinary) override
	{
		if (outBinary == 0)
		{
			return kShaderResultInvalidArgument;
		}
		zeroMemory(outBinary, sizeof(*outBinary));
		outBinary->m_format = kProgramBinaryGxp;

		// Host test compiler: return a real psp2cgc GXP generated from the matching
		// asset, so the pipeline's compile path (Cg bypass, GLSL pair translation,
		// reflection) can be validated without SceShaccCg. FFP-generated Cg is matched by
		// its template markers and served from the ffp_* GXP assets.
		const char *path = input.m_stage == kShaderFragment
			? "assets/shaders/generated/triangle_f.gxp"
			: "assets/shaders/generated/triangle_v.gxp";
		if (strstr(input.m_source, "#define num_textures ") != 0
			&& (strstr(input.m_source, "#define clip_planes_num ") != 0
				|| strstr(input.m_source, "#define alpha_test_mode ") != 0))
		{
			uint32_t textureUnits = 0;
			const char *define = strstr(input.m_source, "#define num_textures ");
			if (define != 0)
			{
				textureUnits = (uint32_t)atoi(define + strlen("#define num_textures "));
			}
			if (input.m_stage == kShaderFragment)
			{
				path = textureUnits != 0
					? "assets/shaders/generated/ffp_tex_f.gxp"
					: "assets/shaders/generated/ffp_flat_f.gxp";
			}
			else
			{
				path = textureUnits != 0
					? "assets/shaders/generated/ffp_tex_v.gxp"
					: "assets/shaders/generated/ffp_flat_v.gxp";
			}
		}
		FILE *file = fopen(path, "rb");
		if (file == 0)
		{
			SGXL_UNUSED(input);
			return kShaderResultCompileFailed;
		}
		fseek(file, 0, SEEK_END);
		const long size = ftell(file);
		fseek(file, 0, SEEK_SET);
		if (size <= 0)
		{
			fclose(file);
			return kShaderResultCompileFailed;
		}
		void *data = malloc((size_t)size);
		if (data == 0)
		{
			fclose(file);
			return kShaderResultOutOfMemory;
		}
		if (fread(data, 1, (size_t)size, file) != (size_t)size)
		{
			free(data);
			fclose(file);
			return kShaderResultCompileFailed;
		}
		fclose(file);
		outBinary->m_data = data;
		outBinary->m_size = (uint32_t)size;
		return kShaderResultOk;
	}

	void releaseBinary(ProgramBinary &binary) override
	{
		if (binary.m_data != 0)
		{
			free(const_cast<void *>(binary.m_data));
		}
		zeroMemory(&binary, sizeof(binary));
	}

	uint32_t getVersion() const override
	{
		return 0;
	}

	uint32_t getCapabilities() const override
	{
		return 0;
	}
};

typedef HostCompilerStub CompilerStage;

class HostNullCache : public ProgramBinaryCache
{
public:

	ShaderResult initialize(const ProgramCacheConfig &config,
		const ShaderPipelineConfig &pipelineConfig) override
	{
		SGXL_UNUSED(config);
		SGXL_UNUSED(pipelineConfig);
		return kShaderResultOk;
	}

	void shutdown() override
	{
	}

	ShaderResult load(const ProgramCacheKey &key, ProgramBinary *outBinary) override
	{
		SGXL_UNUSED(key);
		if (outBinary != 0)
		{
			zeroMemory(outBinary, sizeof(*outBinary));
		}
		return kShaderResultCacheMiss;
	}

	ShaderResult store(const ProgramCacheKey &key, const ProgramBinary &binary) override
	{
		SGXL_UNUSED(key);
		SGXL_UNUSED(binary);
		return kShaderResultOk;
	}

	void releaseBinary(ProgramBinary &binary) override
	{
		zeroMemory(&binary, sizeof(binary));
	}

	void flush() override
	{
	}

	uint32_t getFlags() const override
	{
		return 0;
	}
};

typedef HostNullCache CacheStage;

#else

typedef ShaccgCompiler CompilerStage;
typedef ProgramBinaryCacheImpl CacheStage;

#endif

// Owner kinds for CompiledProgram::m_ownerKind (binary lifetime).
enum BinaryOwnerKind
{
	kBinaryOwnerNone = 0,
	kBinaryOwnerCompiler = 0x434F4D50u, // "COMP": release through the compiler stage
	kBinaryOwnerCache = 0x43414348u // "CACH": release through the binary cache
};

uint64_t hashSourceUnits(const ShaderSource *units, uint32_t unitCount)
{
	uint64_t hash = 0xcbf29ce484222325ull;
	for (uint32_t i = 0; i < unitCount; i++)
	{
		hash = hashCombine(hash, units[i].m_language);
		hash = hashCombine(hash, units[i].m_stage);
		hash = hashCombine(hash, units[i].m_length);
		hash = hashCombine(hash, hashBytes(units[i].m_text, units[i].m_length));
	}
	return hash;
}

uint64_t hashCompileOptions(const ShaderCompileOptions &options)
{
	uint64_t hash = 0xcbf29ce484222325ull;
	hash = hashCombine(hash, options.m_optimizationLevel);
	hash = hashCombine(hash, options.m_warningLevel);
	hash = hashCombine(hash, options.m_flags);
	return hash;
}

class VitaGlShaderPipeline : public ShaderPipeline
{
public:

	VitaGlShaderPipeline() :
		m_preprocessor(0),
		m_translator(0),
		m_initialized(0)
	{
		zeroMemory(&m_config, sizeof(m_config));
		zeroMemory(&m_allocator, sizeof(m_allocator));
	}

	~VitaGlShaderPipeline() override
	{
		shutdown();
	}

	const char *getName() const override
	{
		return "vitagl";
	}

	uint32_t getVersion() const override
	{
		// Bump when the emitted compiler input or reflection decoding changes; this is
		// part of every ProgramCacheKey.
		return 2;
	}

	uint32_t getCapabilities() const override
	{
		if (m_initialized == 0)
		{
			return 0;
		}
		return kShaderPipelineCapGlslSource | kShaderPipelineCapCgSource
			| kShaderPipelineCapPrecompiledBlob | kShaderPipelineCapDiskCache;
	}

	ShaderResult initialize(const ShaderPipelineConfig &config) override
	{
		if (m_initialized != 0)
		{
			return kShaderResultOk;
		}

		m_config = config;
		if (!isAllocatorValid(m_config.m_allocator))
		{
			zeroMemory(&m_config.m_allocator, sizeof(m_config.m_allocator));
		}
		m_allocator = m_config.m_allocator;

		GxpReflectorConfig reflectorConfig;
		zeroMemory(&reflectorConfig, sizeof(reflectorConfig));
		reflectorConfig.m_structVersion = kCompiledProgramVersion;
		reflectorConfig.m_allocator = m_allocator;
		reflectorConfig.m_usseAlignment = 16; // current firmware: 16-byte USSE headers (8 = old-SDK compatibility)
		ShaderResult result = m_reflector.initialize(reflectorConfig);
		if (result != kShaderResultOk)
		{
			return result;
		}

		m_preprocessor = createGlslPreprocessor(m_allocator);
		m_translator = createGlslTranslator(m_allocator);
		if (m_preprocessor == 0 || m_translator == 0)
		{
			destroyStages();
			return kShaderResultOutOfMemory;
		}

		result = m_preprocessor->initialize(m_config);
		if (result == kShaderResultOk)
		{
			result = m_translator->initialize(m_config);
		}
		if (result == kShaderResultOk)
		{
			result = m_compiler.initialize(m_config);
		}
		if (result != kShaderResultOk)
		{
			destroyStages();
			return result;
		}

		ProgramCacheConfig cacheConfig;
		zeroMemory(&cacheConfig, sizeof(cacheConfig));
		cacheConfig.m_flags = kProgramCacheEnableMemory | kProgramCacheEnableDisk;
		cacheConfig.m_maxMemoryBytes = 4u * 1024u * 1024u;
		cacheConfig.m_maxEntryBytes = 256u * 1024u;
		cacheConfig.m_maxEntries = 64u;
		cacheConfig.m_diskPath = getDefaultShaderCachePath();
		m_cache.initialize(cacheConfig, m_config);

		SGXL_LOG_INFO("pipeline: initialize name=%s version=%u cachePath=%s", getName(),
			(unsigned)getVersion(),
			getDefaultShaderCachePath() != 0 ? getDefaultShaderCachePath() : "(none)");
		m_initialized = 1;
		return kShaderResultOk;
	}

	void shutdown() override
	{
		if (m_initialized == 0)
		{
			return;
		}
		m_cache.shutdown();
		m_compiler.shutdown();
		destroyStages();
		m_reflector.shutdown();
		m_initialized = 0;
	}

	ShaderPreprocessor *getPreprocessor() override
	{
		return m_preprocessor;
	}

	ShaderTranslator *getTranslator() override
	{
		return m_translator;
	}

	ShaderCompiler *getCompiler() override
	{
		return &m_compiler;
	}

	ProgramReflector *getReflector() override
	{
		return &m_reflector;
	}

	ProgramBinaryCache *getBinaryCache() override
	{
		return &m_cache;
	}

	ShaderResult compileProgram(const ShaderCompileRequest &request,
		CompiledProgram *outProgram) override
	{
		if (outProgram == 0)
		{
			return kShaderResultInvalidArgument;
		}
		outProgram->reset();

		// Binary API / precompiled-blob path: no source processing, no cache.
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
				setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 10, 0,
					"precompiled GXP reflection failed");
			}
			outProgram->m_sourceHash = request.m_sourceHash;
			outProgram->m_linkHash = request.m_linkHash;
			return result;
		}

		if (request.m_unitCount == 0 || request.m_unitCount > kShaderStageCount
			|| request.m_units[0].m_text == 0)
		{
			return kShaderResultInvalidArgument;
		}

		// Merge the program-wide vglSetupRuntimeShaderCompiler() defaults into the
		// per-call options: global flags (fastmath/fastprecision/fastint) always apply,
		// while an explicit per-call optimization/warning level wins when non-zero.
		ShaderCompileRequest effectiveRequest = request;
		{
			const ShaderCompileOptions defaults = getDefaultShaderCompileOptions();
			ShaderCompileOptions merged = effectiveRequest.m_options;
			if (merged.m_optimizationLevel == 0)
			{
				merged.m_optimizationLevel = defaults.m_optimizationLevel;
			}
			if (merged.m_warningLevel == 0)
			{
				merged.m_warningLevel = defaults.m_warningLevel;
			}
			merged.m_flags |= defaults.m_flags;
			effectiveRequest.m_options = merged;
		}

		// Cache key: raw source + options + pipeline/compiler/translator versions. The
		// pair/link context is included through m_linkHash (set by the GL linker).
		const uint64_t sourceHash = hashSourceUnits(effectiveRequest.m_units, effectiveRequest.m_unitCount);
		const uint64_t optionsHash = hashCompileOptions(effectiveRequest.m_options);
		ProgramCacheKey cacheKey;
		zeroMemory(&cacheKey, sizeof(cacheKey));
		cacheKey.m_sourceHash = hashCombine(sourceHash, request.m_sourceHash);
		cacheKey.m_linkHash = effectiveRequest.m_linkHash;
		cacheKey.m_pipelineId = m_config.m_pipelineId;
		cacheKey.m_pipelineVersion = getVersion();
		cacheKey.m_stage = request.m_units[0].m_stage;
		const uint64_t versionsHash = hashCombine(m_compiler.getVersion(),
			hashCombine(m_translator != 0 ? m_translator->getVersion() : 0u,
				m_preprocessor != 0 ? m_preprocessor->getVersion() : 0u));
		cacheKey.m_optionsHash = (uint32_t)hashCombine(optionsHash, versionsHash);
		cacheKey.m_formatTag = kProgramBinaryGxp;

		SGXL_LOG_DEBUG("pipeline: compile stage=%u units=%u srcHash=0x%08X linkHash=0x%08X opt=%d flags=0x%X",
			(unsigned)effectiveRequest.m_units[0].m_stage,
			(unsigned)effectiveRequest.m_unitCount,
			(unsigned)cacheKey.m_sourceHash, (unsigned)cacheKey.m_linkHash,
			(int)effectiveRequest.m_options.m_optimizationLevel,
			(unsigned)effectiveRequest.m_options.m_flags);

		ProgramBinary cachedBinary;
		zeroMemory(&cachedBinary, sizeof(cachedBinary));
		SGXL_LOG_DEBUG("pipeline: cache load begin");
		const ShaderResult cacheResult = m_cache.load(cacheKey, &cachedBinary);
		SGXL_LOG_DEBUG("pipeline: cache load result=%d size=%u", (int)cacheResult,
			(unsigned)cachedBinary.m_size);
		if (cacheResult == kShaderResultOk)
		{
			CompiledProgram program;
			zeroMemory(&program, sizeof(program));
			const ShaderResult reflectResult = reflectProgram(cachedBinary,
				request.m_units[0].m_stage, &program);
			if (reflectResult == kShaderResultOk)
			{
				program.m_flags |= kCompiledProgramLoadedFromCache;
				program.m_sourceHash = cacheKey.m_sourceHash;
				program.m_linkHash = request.m_linkHash;
				program.m_ownerKind = kBinaryOwnerCache;
				*outProgram = program;
				return kShaderResultOk;
			}
			m_cache.releaseBinary(cachedBinary);
		}
		else if (cacheResult != kShaderResultCacheMiss)
		{
			// Corrupt entry was dropped; fall through and recompile.
			if (m_config.m_log != 0)
			{
				m_config.m_log(m_config.m_logUserData, kShaderDiagnosticWarning,
					"shader cache entry rejected; recompiling");
			}
		}

		ShaderResult result = compileThroughStages(effectiveRequest, outProgram);
		SGXL_LOG_DEBUG("pipeline: compile result=%d gxp=%u bytes diagnostics=%u",
			(int)result, (unsigned)outProgram->m_binary.m_size,
			(unsigned)outProgram->m_diagnostics.m_count);
		if (result == kShaderResultOk)
		{
			outProgram->m_ownerKind = kBinaryOwnerCompiler;
			if (outProgram->m_binary.m_data != 0)
			{
				const ShaderResult storeResult = m_cache.store(cacheKey,
					outProgram->m_binary);
				SGXL_UNUSED(storeResult); // only read by the debug log below
				SGXL_LOG_DEBUG("pipeline: cache store result=%d size=%u", (int)storeResult,
					(unsigned)outProgram->m_binary.m_size);
			}
		}
		else
		{
			for (uint32_t i = 0; i < outProgram->m_diagnostics.m_count && i < 4u; i++)
			{
				SGXL_LOG_INFO("pipeline: diagnostic[%u] level=%d line=%u msg=%.200s",
					(unsigned)i, (int)outProgram->m_diagnostics.m_items[i].m_level,
					(unsigned)outProgram->m_diagnostics.m_items[i].m_line,
					outProgram->m_diagnostics.m_items[i].m_message);
			}
			if (outProgram->m_diagnostics.m_count == 0)
			{
				setDiagnostics(&outProgram->m_diagnostics, kShaderDiagnosticError, 11, 0,
					"shader compilation failed");
			}
		}
		return result;
	}

	void releaseProgram(CompiledProgram &program) override
	{
		if (program.m_reflection.m_owner != 0)
		{
			m_reflector.releaseReflection(program.m_reflection, program.m_code);
		}
		if (program.m_ownerKind == kBinaryOwnerCompiler)
		{
			m_compiler.releaseBinary(program.m_binary);
		}
		else if (program.m_ownerKind == kBinaryOwnerCache)
		{
			m_cache.releaseBinary(program.m_binary);
		}
		program.reset();
	}

private:

	void destroyStages()
	{
		if (m_translator != 0)
		{
			destroyGlslTranslator(m_translator, m_allocator);
			m_translator = 0;
		}
		if (m_preprocessor != 0)
		{
			destroyGlslPreprocessor(m_preprocessor, m_allocator);
			m_preprocessor = 0;
		}
	}

	ShaderPreprocessor *m_preprocessor;
	ShaderTranslator *m_translator;
	CompilerStage m_compiler;
	GxpReflector m_reflector;
	CacheStage m_cache;
	Allocator m_allocator;
	uint32_t m_initialized;
};

} // namespace

void setDefaultShaderCompileOptions(const ShaderCompileOptions &options)
{
	s_optionLock.lock();
	s_compileOptions = options;
	s_compileOptionsInitialized = 1;
	s_optionLock.unlock();
}

ShaderCompileOptions getDefaultShaderCompileOptions()
{
	s_optionLock.lock();
	ensureCompileOptions();
	const ShaderCompileOptions result = s_compileOptions;
	s_optionLock.unlock();
	return result;
}

void setDefaultShaderCompileOptionsFromApi(uint32_t optimizationLevel, int32_t fastMath,
	int32_t fastPrecision, int32_t fastInt)
{
	s_optionLock.lock();
	ensureCompileOptions();
	s_compileOptions.m_optimizationLevel = optimizationLevel;
	s_compileOptions.m_flags = 0;
	if (fastMath != 0)
	{
		s_compileOptions.m_flags |= kShaderCompileFastMath;
	}
	if (fastPrecision != 0)
	{
		s_compileOptions.m_flags |= kShaderCompileFastPrecision;
	}
	if (fastInt != 0)
	{
		s_compileOptions.m_flags |= kShaderCompileFastInt;
	}
	s_compileOptionsInitialized = 1;
	s_optionLock.unlock();
}

void setDefaultShaderCachePath(const char *path)
{
	s_optionLock.lock();
	ensureCompileOptions();
	copyString(s_cachePath, sizeof(s_cachePath), path);
	s_compileOptionsInitialized = 1;
	s_optionLock.unlock();
}

const char *getDefaultShaderCachePath()
{
	s_optionLock.lock();
	ensureCompileOptions();
	const char *result = s_cachePath[0] != '\0' ? s_cachePath : 0;
	s_optionLock.unlock();
	return result;
}

ShaderPipeline *createVitaGlShaderPipeline(const Allocator &allocator)
{
	void *storage = allocateMemory(allocator, sizeof(VitaGlShaderPipeline), 8);
	if (storage == 0)
	{
		return 0;
	}
	return new(storage) VitaGlShaderPipeline();
}

} // namespace sgxl
