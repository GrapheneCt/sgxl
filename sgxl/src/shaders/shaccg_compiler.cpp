#include "utils/mem.h"
#include "shaders/shaccg_compiler.h"
#include "utils/options.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "utils/dbg.h"
#include "utils/runtime_options.h"

#include <kernel/modulemgr.h>
#include <shacccg.h>

namespace sgxl {

namespace {

// SceShaccCgExt (taiHEN module patches + the psp2cgc extension pragmas) is enabled by
// default: raw-Cg template syntax (e.g. tex2D<float>) and extension pragmas need it.
// Without taiHEN the enable call fails and the stock compiler is used (feature-detect,
// never fatal). Apps can opt out with SgxlOptions::disable_shacccg_ext.
static uint32_t sceShaccCgExtensionRequested()
{
	return runtime::options().disable_shacccg_ext != 0 ? 0u : 1u;
}

// One process-wide SceShaccCg module instance, refcounted by compiler stage instances.
struct ModuleState
{
	SceUID m_uid;
	uint32_t m_refCount;
	uint32_t m_extensionEnabled;
	uint32_t m_allocatorSet;
	uint32_t m_externalLoad; // loaded by the app/another module; never unload it
	char m_path[256];
};

// sceKernelLoadStartModule() returns this when the module is already loaded in the
// process (e.g. the app or another library loaded libshacccg before vglInit). The
// compiler can reuse the loaded module; only the module owner may unload it.
static const int32_t kAlreadyLoadedError = (int32_t)0x80020013;

ModuleState s_module;
ShaderLock s_moduleLock;

// Memory allocator accounting: SceShaccCg needs user allocation callbacks on target
// (see SceShaccCgSetMemAllocator); the first 16 allocations/frees are logged and the
// totals record what the compiler requested.
uint32_t s_allocCount;
uint32_t s_freeCount;
uint32_t s_allocBytes;

void logLine(const char *format, ...)
{
	char buffer[384];
	va_list args;
	va_start(args, format);
	vsnprintf(buffer, sizeof(buffer), format, args);
	va_end(args);
	SGXL_LOG_DEBUG("%s", buffer);
}

void logDebugLine(const char *format, ...)
{
	char buffer[384];
	va_list args;
	va_start(args, format);
	vsnprintf(buffer, sizeof(buffer), format, args);
	va_end(args);
	SGXL_LOG_DEBUG("%s", buffer);
}

void *shaccgAllocate(size_t size)
{
	void *pointer = sgxl::mem::allocate((uint32_t)size, 16);
	s_allocCount++;
	s_allocBytes += (uint32_t)size;
	if (s_allocCount <= 16u)
	{
		logDebugLine("shaccg alloc[%u] size=%u -> %p", (unsigned)s_allocCount,
			(unsigned)size, pointer);
	}
	return pointer;
}

void shaccgDeallocate(void *pointer)
{
	s_freeCount++;
	if (s_freeCount <= 16u)
	{
		logDebugLine("shaccg free[%u] %p", (unsigned)s_freeCount, pointer);
	}
	sgxl::mem::deallocate(pointer);
}

// SceShaccCgExt (optional, LGPL-2.1 vendored sources under shacccg_ext/). The weak
// taiHEN imports used by the extension resolve to zero when taiHEN is absent; the
// enable function is called and any failure is treated as "capability unavailable".
#ifdef SGXL_OPTION_SHACCCG_EXT
extern "C" int sceShaccCgExtEnableExtensions(void);
extern "C" void sceShaccCgExtDisableExtensions(void);
#endif

const char *const kModuleProbePaths[] =
{
	"ur0:data/libshacccg.suprx",
	"ur0:data/external/libshacccg.suprx",
	"ux0:data/libshacccg.suprx",
	"app0:libshacccg.suprx",
	"app0:data/libshacccg.suprx"
};

const char *const kMainSourceName = "sgxl_shader_main.cg";

// Compiler callback context: the preprocessed source of one stage.
struct SourceContext
{
	SceShaccCgSourceFile m_file;
	const char *m_name;
	const char *m_text;
	uint32_t m_size;
};

SceShaccCgSourceFile *openFileCallback(const char *fileName,
	const SceShaccCgSourceLocation *includedFrom,
	const SceShaccCgCompileOptions *compileOptions, void *userData,
	const char **errorString)
{
	SGXL_UNUSED(compileOptions);

	logDebugLine("callback openFile name=\"%s\" includedFrom=%p userData=%p",
		fileName != 0 ? fileName : "(null)", (void *)includedFrom, userData);

	if (userData == 0)
	{
		logLine("callback openFile missing userData");
		if (errorString != 0)
		{
			*errorString = "compiler callback context is null";
		}
		return 0;
	}

	SourceContext *context = (SourceContext *)userData;
	// The pipeline preprocesses before compiling, so the compiler only sees the main
	// source file; any #include request is a bug in the preprocessor output.
	if (includedFrom != 0)
	{
		logLine("callback openFile rejected include \"%s\" (line %u)",
			fileName != 0 ? fileName : "(null)",
			(unsigned)includedFrom->lineNumber);
		if (errorString != 0)
		{
			*errorString = "includes are not supported after preprocessing";
		}
		return 0;
	}

	logDebugLine("callback openFile -> \"%s\" size=%u first=%.40s",
		context->m_name, (unsigned)context->m_size, context->m_text);
	return &context->m_file;
}

void logInitializationDiagnostics(ShaderLogCallback log, void *userData, const char *message)
{
	if (log != 0)
	{
		log(userData, kShaderDiagnosticError, message);
	}
}

} // namespace

ShaccgCompiler::ShaccgCompiler() :
	m_log(0),
	m_logUserData(0),
	m_flags(0),
	m_warningLevel(0),
	m_initialized(0),
	m_extensionEnabled(0),
	m_lastError(""),
	m_lastErrorLine(0)
{
	zeroMemory(&m_allocator, sizeof(m_allocator));
	m_modulePath[0] = '\0';
}

ShaccgCompiler::~ShaccgCompiler()
{
	shutdown();
}

void ShaccgCompiler::setError(const char *message, uint32_t line)
{
	m_lastError = message != 0 ? message : "";
	m_lastErrorLine = line;
}

const char *ShaccgCompiler::getLastError() const
{
	return m_lastError;
}

uint32_t ShaccgCompiler::getLastErrorLine() const
{
	return m_lastErrorLine;
}

bool ShaccgCompiler::isRuntimeAvailable()
{
	s_moduleLock.lock();
	const bool available = s_module.m_uid > 0 || s_module.m_externalLoad != 0;
	s_moduleLock.unlock();
	return available;
}

const char *ShaccgCompiler::getLoadedModulePath()
{
	return s_module.m_path[0] != '\0' ? s_module.m_path : 0;
}

uint32_t ShaccgCompiler::getLoadedModuleUid()
{
	return (uint32_t)s_module.m_uid;
}

ShaderResult ShaccgCompiler::loadModule()
{
	logLine("compiler stage: acquiring libshacccg module");

	s_moduleLock.lock();

	if (s_module.m_uid > 0 || s_module.m_externalLoad != 0)
	{
		s_module.m_refCount++;
		m_extensionEnabled = s_module.m_extensionEnabled;
		s_moduleLock.unlock();
		logLine("compiler stage: module already loaded uid=%d external=%u refcount=%u",
			(int)s_module.m_uid, (unsigned)s_module.m_externalLoad,
			(unsigned)s_module.m_refCount);
		return kShaderResultOk;
	}

	const char *explicitPath = m_modulePath[0] != '\0' ? m_modulePath : 0;
	const char *loadedPath = 0;
	int result = 0;

	if (explicitPath != 0)
	{
		logLine("compiler stage: load explicit path \"%s\"", explicitPath);
		const SceUID uid = sceKernelLoadStartModule(explicitPath, 0, 0, 0, 0, &result);
		logLine("compiler stage: load \"%s\" -> uid=%d startRc=%d", explicitPath,
			(int)uid, result);
		if (uid > 0)
		{
			loadedPath = explicitPath;
			s_module.m_uid = uid;
		}
		else if ((int32_t)uid == kAlreadyLoadedError)
		{
			loadedPath = explicitPath;
			s_module.m_uid = 0;
			s_module.m_externalLoad = 1;
		}
	}

	if (s_module.m_uid <= 0)
	{
		for (uint32_t i = 0; i < SGXL_ARRAY_COUNT(kModuleProbePaths); i++)
		{
			logLine("compiler stage: probing \"%s\"", kModuleProbePaths[i]);
			const SceUID uid = sceKernelLoadStartModule(kModuleProbePaths[i], 0, 0, 0, 0,
				&result);
			logLine("compiler stage: probe \"%s\" -> uid=%d startRc=%d",
				kModuleProbePaths[i], (int)uid, result);
			if (uid > 0)
			{
				loadedPath = kModuleProbePaths[i];
				s_module.m_uid = uid;
				break;
			}
			if ((int32_t)uid == kAlreadyLoadedError)
			{
				logLine("compiler stage: libshacccg already loaded by another module; reusing it");
				loadedPath = kModuleProbePaths[i];
				s_module.m_uid = 0;
				s_module.m_externalLoad = 1;
				break;
			}
		}
	}

	if (s_module.m_uid <= 0 && s_module.m_externalLoad == 0)
	{
		s_moduleLock.unlock();
		setError("libshacccg.suprx was not found (deploy it to ur0:data/ or app0:)", 0);
		logInitializationDiagnostics(m_log, m_logUserData,
			"shader compiler: libshacccg.suprx not found");
		logLine("compiler stage: FAILED to load libshacccg");
		return kShaderResultUnsupported;
	}

	copyString(s_module.m_path, sizeof(s_module.m_path), loadedPath);
	s_module.m_refCount = 1;
	s_moduleLock.unlock();

	logLine("compiler stage: module loaded uid=%d external=%u path=\"%s\" refcount=1",
		(int)s_module.m_uid, (unsigned)s_module.m_externalLoad, s_module.m_path);

	// The target compiler needs user-supplied heap callbacks; the official API is
	// sceShaccCgSetMemAllocator (SceShaccCgAllocator/SceShaccCgDeallocator). The known
	// good VitaGL/vitaShaRK sequence sets the allocator right after loading the module,
	// before the first compile.
	s_module.m_allocatorSet = 0;
	logLine("compiler stage: BEFORE sceShaccCgSetMemAllocator(alloc=%p free=%p)",
		(void *)shaccgAllocate, (void *)shaccgDeallocate);
	const int32_t allocatorResult = sceShaccCgSetMemAllocator(shaccgAllocate,
		shaccgDeallocate);
	logLine("compiler stage: AFTER sceShaccCgSetMemAllocator rc=%d",
		(int)allocatorResult);
	if (allocatorResult != 0)
	{
		setError("sceShaccCgSetMemAllocator failed", 0);
		logInitializationDiagnostics(m_log, m_logUserData,
			"shader compiler: sceShaccCgSetMemAllocator failed");
		if (s_module.m_uid > 0)
		{
			int stopResult = 0;
			sceKernelStopUnloadModule(s_module.m_uid, 0, 0, 0, 0, &stopResult);
		}
		s_module.m_uid = -1;
		s_module.m_refCount = 0;
		s_module.m_externalLoad = 0;
		s_module.m_path[0] = '\0';
		return kShaderResultUnsupported;
	}
	s_module.m_allocatorSet = 1;

	// The extension patches the just-loaded module by name/offset; it is best effort
	// because it needs taiHEN and an exact libshacccg build. It runs when compiled in,
	// SgxlOptions::disable_shacccg_ext is clear and kShaccgCompilerEnableExtensions is set.
	int extensionResult = -1;
#ifdef SGXL_OPTION_SHACCCG_EXT
	logLine("compiler stage: SceShaccCgExt compiled-in=1 enabledByDefault=%u",
		(unsigned)sceShaccCgExtensionRequested());
	if (sceShaccCgExtensionRequested() != 0
		&& (m_flags & kShaccgCompilerEnableExtensions) != 0)
	{
		logLine("compiler stage: BEFORE sceShaccCgExtEnableExtensions");
		extensionResult = sceShaccCgExtEnableExtensions();
		logLine("compiler stage: AFTER sceShaccCgExtEnableExtensions rc=%d",
			extensionResult);
	}
#else
	logLine("compiler stage: SceShaccCgExt compiled-in=0");
#endif
	m_extensionEnabled = extensionResult == 0 ? 1u : 0u;
	SGXL_LOG_WARN("sgxl: SceShaccCgExt requested=%u enabled=%u rc=%d",
		(unsigned)sceShaccCgExtensionRequested(), (unsigned)m_extensionEnabled,
		extensionResult);

	s_moduleLock.lock();
	s_module.m_extensionEnabled = m_extensionEnabled;
	s_moduleLock.unlock();

	logLine("compiler stage: init done (extEnabled=%u allocatorSet=%u)", 
		(unsigned)m_extensionEnabled, (unsigned)s_module.m_allocatorSet);

	if (m_log != 0 && m_extensionEnabled == 0)
	{
		m_log(m_logUserData, kShaderDiagnosticInfo,
			"SceShaccCgExt unavailable; stock compiler features only");
	}
	return kShaderResultOk;
}

void ShaccgCompiler::unloadModule()
{
	s_moduleLock.lock();
	if (s_module.m_uid <= 0 && s_module.m_externalLoad == 0)
	{
		s_moduleLock.unlock();
		return;
	}
	if (s_module.m_refCount > 1)
	{
		s_module.m_refCount--;
		s_moduleLock.unlock();
		return;
	}

	const uint32_t extensionEnabled = s_module.m_extensionEnabled;
	SGXL_UNUSED(extensionEnabled);
	const uint32_t externalLoad = s_module.m_externalLoad;
	const SceUID uid = s_module.m_uid;
	s_module.m_uid = -1;
	s_module.m_externalLoad = 0;
	s_module.m_refCount = 0;
	s_module.m_extensionEnabled = 0;
	s_module.m_allocatorSet = 0;
	s_module.m_path[0] = '\0';
	s_moduleLock.unlock();

	logLine("compiler stage: releasing libshacccg uid=%d external=%u (ext=%u)", (int)uid,
		(unsigned)externalLoad, (unsigned)extensionEnabled);

#ifdef SGXL_OPTION_SHACCCG_EXT
	if (extensionEnabled != 0)
	{
		logLine("compiler stage: BEFORE sceShaccCgExtDisableExtensions");
		sceShaccCgExtDisableExtensions();
		logLine("compiler stage: AFTER sceShaccCgExtDisableExtensions");
	}
#endif
	if (externalLoad == 0 && uid > 0)
	{
		int result = 0;
		const int stopRc = sceKernelStopUnloadModule(uid, 0, 0, 0, 0, &result);
		logLine("compiler stage: sceKernelStopUnloadModule rc=%d stopRc=%d", stopRc,
			result);
	}
	else
	{
		logLine("compiler stage: externally loaded module left loaded (refcount unchanged)");
	}
}

bool shaccgExtensionsAvailable()
{
	return s_module.m_extensionEnabled != 0;
}

ShaderResult ShaccgCompiler::initialize(const ShaderPipelineConfig &config)
{
	if (m_initialized != 0)
	{
		return kShaderResultOk;
	}

	m_allocator = config.m_allocator;
	if (!isAllocatorValid(m_allocator))
	{
		zeroMemory(&m_allocator, sizeof(m_allocator));
	}
	m_log = config.m_log;
	m_logUserData = config.m_logUserData;
	m_flags = 0;
#ifdef SGXL_OPTION_SHACCCG_EXT
	m_flags |= kShaccgCompilerEnableExtensions;
#endif
	m_warningLevel = 1;
	if (config.m_compilerModulePath != 0)
	{
		copyString(m_modulePath, sizeof(m_modulePath), config.m_compilerModulePath);
	}

	logLine("compiler stage: initialize (modulePathOverride=\"%s\" structVersion=%u)",
		m_modulePath[0] != '\0' ? m_modulePath : "(none)",
		(unsigned)config.m_structVersion);

	const ShaderResult result = loadModule();
	if (result != kShaderResultOk)
	{
		logLine("compiler stage: initialize FAILED result=%d (%s)", (int)result,
			m_lastError);
		return result;
	}
	m_initialized = 1;
	setError("", 0);
	return kShaderResultOk;
}

void ShaccgCompiler::shutdown()
{
	if (m_initialized == 0)
	{
		return;
	}
	unloadModule();
	m_initialized = 0;
}

uint32_t ShaccgCompiler::getVersion() const
{
	// SceShaccCg module version is not exposed through the API; this constant is part of
	// ProgramCacheKey and must be bumped when the option mapping changes.
	return 2;
}

uint32_t ShaccgCompiler::getCapabilities() const
{
	return 0;
}

ShaderResult ShaccgCompiler::compile(const ShaderCompilerInput &input,
	ProgramBinary *outBinary)
{
	if (outBinary == 0)
	{
		return kShaderResultInvalidArgument;
	}
	zeroMemory(outBinary, sizeof(*outBinary));
	outBinary->m_format = kProgramBinaryGxp;

	if (m_initialized == 0 || !isRuntimeAvailable())
	{
		setError("SceShaccCg runtime is not initialized", 0);
		logLine("compile: FAILED runtime not initialized");
		return kShaderResultNotInitialized;
	}
	if (input.m_source == 0 || input.m_sourceLength == 0
		|| input.m_stage >= kShaderStageCount)
	{
		setError("invalid shader compiler input", 0);
		logLine("compile: FAILED invalid input");
		return kShaderResultInvalidArgument;
	}

	logLine("compile: BEGIN stage=%u lang=%u sourceLen=%u debugName=\"%s\" opt=%d warn=%d flags=0x%X",
		(unsigned)input.m_stage, (unsigned)input.m_sourceLanguage,
		(unsigned)input.m_sourceLength,
		input.m_debugName != 0 ? input.m_debugName : "(null)",
		(int)input.m_options.m_optimizationLevel,
		(int)input.m_options.m_warningLevel, (unsigned)input.m_options.m_flags);

	// Make a NUL-terminated copy: the compiler API takes a text pointer without an
	// explicit length; the caller's view is not guaranteed to be terminated.
	char *sourceCopy = (char *)allocateMemory(m_allocator, input.m_sourceLength + 1u, 8);
	if (sourceCopy == 0)
	{
		setError("out of memory for shader source", 0);
		logLine("compile: FAILED source copy allocation");
		return kShaderResultOutOfMemory;
	}
	copyMemory(sourceCopy, input.m_source, input.m_sourceLength);
	sourceCopy[input.m_sourceLength] = '\0';

	SourceContext context;
	zeroMemory(&context, sizeof(context));
	context.m_name = input.m_debugName != 0 ? input.m_debugName : kMainSourceName;
	context.m_text = sourceCopy;
	context.m_size = input.m_sourceLength;
	context.m_file.fileName = context.m_name;
	context.m_file.text = sourceCopy;
	context.m_file.size = input.m_sourceLength;

	SceShaccCgCallbackList callbacks;
	zeroMemory(&callbacks, sizeof(callbacks));
	logLine("compile: BEFORE sceShaccCgInitializeCallbackList(&callbacks=%p, TRIVIAL)",
		(void *)&callbacks);
	sceShaccCgInitializeCallbackList(&callbacks, SCE_SHACCCG_TRIVIAL);
	callbacks.openFile = openFileCallback;
	logLine("compile: AFTER sceShaccCgInitializeCallbackList openFile=%p",
		(void *)callbacks.openFile);

	SceShaccCgCompileOptions options;
	zeroMemory(&options, sizeof(options));
	logLine("compile: BEFORE sceShaccCgInitializeCompileOptions(&options=%p)",
		(void *)&options);
	sceShaccCgInitializeCompileOptions(&options);
	options.mainSourceFile = context.m_name;
	options.targetProfile = input.m_stage == kShaderVertex ? SCE_SHACCCG_PROFILE_VP
		: SCE_SHACCCG_PROFILE_FP;
	options.entryFunctionName = "main";
	options.optimizationLevel = (int32_t)input.m_options.m_optimizationLevel;
	options.useFastmath = (input.m_options.m_flags & kShaderCompileFastMath) != 0 ? 1 : 0;
	options.useFastprecision =
		(input.m_options.m_flags & kShaderCompileFastPrecision) != 0 ? 1 : 0;
	options.useFastint = (input.m_options.m_flags & kShaderCompileFastInt) != 0 ? 1 : 0;
	options.warningsAsErrors =
		(input.m_options.m_flags & kShaderCompileWarningsAsErrors) != 0 ? 1 : 0;
	options.warningLevel = (int32_t)(input.m_options.m_warningLevel != 0
		? input.m_options.m_warningLevel : m_warningLevel);
	options.pedantic = (input.m_options.m_flags & kShaderCompilePedantic) != 0 ? 1 : 0;
	options.pedanticError =
		(input.m_options.m_flags & kShaderCompilePedantic) != 0 ? 1 : 0;
	options.stripSymbols =
		(input.m_options.m_flags & kShaderCompileStripSymbols) != 0 ? 1 : 0;
	options.locale = SCE_SHACCCG_ENGLISH;
	// Real VitaGL compiles with useFx=1 (-fx; vitashark.c:173). Match the real compiler
	// invocation so Cg/GLSL shaders are expected to produce equivalent GXP.
	options.useFx = 1;
	options.noStdlib = 0;
	options.positionInvariant = 0;
	options.performanceWarnings = 0;
	options.xmlCache = 0;

	logLine("compile: options profile=%d mainSource=\"%s\" entry=\"%s\" opt=%d warn=%d fastmath=%d fastprecision=%d fastint=%d pedantic=%d strip=%d",
		(int)options.targetProfile, options.mainSourceFile, options.entryFunctionName,
		(int)options.optimizationLevel, (int)options.warningLevel,
		(int)options.useFastmath, (int)options.useFastprecision, (int)options.useFastint,
		(int)options.pedantic, (int)options.stripSymbols);

	s_allocCount = 0;
	s_freeCount = 0;
	s_allocBytes = 0;
	logLine("compile: BEFORE sceShaccCgCompileProgram options=%p callbacks=%p userData=%p",
		(void *)&options, (void *)&callbacks, (void *)&context);
	const SceShaccCgCompileOutput *output = sceShaccCgCompileProgram(&options, &callbacks,
		&context);
	logLine("compile: AFTER sceShaccCgCompileProgram output=%p", (void *)output);
	if (output == 0)
	{
		freeMemory(m_allocator, sourceCopy);
		setError("sceShaccCgCompileProgram returned a null output", 0);
		logLine("compile: FAILED null output (allocCount=%u freeCount=%u)",
			(unsigned)s_allocCount, (unsigned)s_freeCount);
		return kShaderResultCompileFailed;
	}

	logLine("compile: output programData=%p programSize=%u diagnosticCount=%d",
		(void *)output->programData, (unsigned)output->programSize,
		(int)output->diagnosticCount);

	const bool success = output->programData != 0 && output->programSize >= 4u;
	if (success)
	{
		void *binary = allocateMemory(m_allocator, output->programSize, 8);
		if (binary == 0)
		{
			sceShaccCgDestroyCompileOutput(output);
			freeMemory(m_allocator, sourceCopy);
			setError("out of memory for GXP copy", 0);
			logLine("compile: FAILED GXP copy allocation");
			return kShaderResultOutOfMemory;
		}
		copyMemory(binary, output->programData, output->programSize);
		outBinary->m_size = output->programSize;
		outBinary->m_data = binary;
		logLine("compile: copied GXP %u bytes -> %p", (unsigned)output->programSize,
			binary);
	}

	// Copy diagnostics before the output is destroyed.
	uint32_t errorCount = 0;
	if (input.m_diagnostics != 0)
	{
		for (uint32_t i = 0; i < (uint32_t)output->diagnosticCount; i++)
		{
			if (input.m_diagnostics->m_count >= kMaxShaderDiagnostics)
			{
				break;
			}
			const SceShaccCgDiagnosticMessage &message = output->diagnostics[i];
			ShaderDiagnostic &diagnostic =
				input.m_diagnostics->m_items[input.m_diagnostics->m_count];
			zeroMemory(&diagnostic, sizeof(diagnostic));
			diagnostic.m_level = message.level == SCE_SHACCCG_DIAGNOSTIC_LEVEL_ERROR
				? kShaderDiagnosticError
				: (message.level == SCE_SHACCCG_DIAGNOSTIC_LEVEL_WARNING
					? kShaderDiagnosticWarning : kShaderDiagnosticInfo);
			diagnostic.m_code = message.code;
			if (message.location != 0)
			{
				diagnostic.m_line = message.location->lineNumber;
			}
			copyString(diagnostic.m_message, kMaxShaderDiagnosticLength, message.message);
			input.m_diagnostics->m_count++;
			if (i < 8u)
			{
				logLine("compile: diagnostic[%u] level=%d code=%u line=%u text=\"%.200s\"",
					(unsigned)i, (int)message.level, (unsigned)message.code,
					message.location != 0 ? (unsigned)message.location->lineNumber : 0u,
					message.message != 0 ? message.message : "(null)");
			}
			if (diagnostic.m_level == kShaderDiagnosticError)
			{
				errorCount++;
				if (errorCount == 1)
				{
					setError(diagnostic.m_message, diagnostic.m_line);
				}
			}
		}
	}

	logLine("compile: BEFORE sceShaccCgDestroyCompileOutput(%p)", (void *)output);
	sceShaccCgDestroyCompileOutput(output);
	logLine("compile: AFTER sceShaccCgDestroyCompileOutput");
	freeMemory(m_allocator, sourceCopy);

	logLine("compile: END success=%u errors=%u allocCount=%u freeCount=%u allocBytes=%u",
		success ? 1u : 0u, (unsigned)errorCount, (unsigned)s_allocCount,
		(unsigned)s_freeCount, (unsigned)s_allocBytes);

	if (!success)
	{
		if (errorCount == 0)
		{
			setError("SceShaccCg compilation failed", 0);
		}
		return kShaderResultCompileFailed;
	}

	setError("", 0);
	return kShaderResultOk;
}

void ShaccgCompiler::releaseBinary(ProgramBinary &binary)
{
	if (binary.m_data != 0 && binary.m_format == kProgramBinaryGxp)
	{
		logDebugLine("compiler stage: release GXP %u bytes %p", (unsigned)binary.m_size,
			(void *)binary.m_data);
		freeMemory(m_allocator, const_cast<void *>(binary.m_data));
	}
	zeroMemory(&binary, sizeof(binary));
}

} // namespace sgxl
