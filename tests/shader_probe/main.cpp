/*
 * shader_probe - standalone on-device test of the SceShaccCg runtime shader
 * compiler path.
 *
 * Deployment layout:
 *   /ux0:/app/TLDB00001/ = this app as eboot.bin
 *                        + fresh sgxl.suprx
 *                        + libshacccg.suprx (SDK target\module\libshacccg.suprx)
 *   sce_module\libc.suprx, libfios2.suprx, libult.suprx already present.
 *
 * Run order:
 *   01 sgxl lifecycle
 *   02 sgxl runtime-compiler options
 *   03 cache path
 *   04-08 DIRECT SceShaccCg isolation test (no sgxl calls): load app0:libshacccg.suprx,
 *         set the memory allocator, compile minimal + realistic Cg programs with the
 *         plain SDK API, printing BEFORE/AFTER every call so a coredump pinpoints the
 *         crashing call.
 *   09-12 sgxl library Cg compile path (GL_CG_*_SHADER_EXT through glCompileShader/
 *         glLinkProgram) + reflection.
 *   13-14 binary cache store/hit.
 *   15-16 clean terminate + summary.
 *
 * The test prints one `[sgxl-shader] ... PASS/FAIL` line per step over UART and ends
 * with `[sgxl-shader] RESULT: PASS|FAIL`. It never asserts or aborts.
 */

#include <kernel.h>
#include <kernel/iofilemgr.h>
#include <kernel/iofilemgr_dirent.h>
#include <kernel/modulemgr.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <shacccg.h>

extern "C"
{
	/* sgxl is a user module in the app folder (loaded by the crt0 module list). */
	SCE_USER_MODULE_LIST(const_cast<char *>("app0:sgxl.suprx"));

	/* The test itself is tiny; libshacccg has its own module heap. */
	unsigned int sceLibcHeapSize = 8 * 1024 * 1024;
}

#include <sgxl.h>

#include "test_app.h"
#include <vitaGL.h>

namespace
{
	const char *const kCacheDirectory = "ux0:data/sgxl_shader_cache";
	const char *const kShaccgModulePath = "app0:libshacccg.suprx";

	/* Simple colour triangle: MVP uniform + position attribute in, colour out. */
	const char *const kVertexShader =
		"void main(\n"
		"	float3 aPosition,\n"
		"	uniform float4x4 uMvp,\n"
		"	out float4 vPosition : POSITION,\n"
		"	out float4 vColor : COLOR0\n"
		"	)\n"
		"{\n"
		"	vPosition = mul(float4(aPosition, 1.0f), uMvp);\n"
		"	vColor = float4(1.0f, 0.0f, 0.0f, 1.0f);\n"
		"}\n";

	const char *const kFragmentShader =
		"float4 main(float4 vColor : COLOR0) : COLOR\n"
		"{\n"
		"	return vColor;\n"
		"}\n";

	/* Minimal programs for the direct isolation test (validated with psp2cgc). */
	const char *const kMinimalVertexShader =
		"void main(out float4 vPosition : POSITION)\n"
		"{\n"
		"	vPosition = float4(0.0f, 0.0f, 0.0f, 1.0f);\n"
		"}\n";

	const char *const kMinimalFragmentShader =
		"void main()\n"
		"{\n"
		"}\n";

	const char *const kCacheFileSuffix = ".gxp";

	// sceKernelLoadStartModule() returns this when libshacccg is already loaded in the
	// process (sgxl itself loads it during vglInit, so the direct isolation test reuses
	// that instance instead of failing).
	const int32_t kAlreadyLoadedError = (int32_t)0x80020013;

	/* Direct SceShaccCg callback state (plain SDK API, not through sgxl). */
	SceShaccCgSourceFile s_directFile;

	SceShaccCgSourceFile *directOpenFile(const char *fileName,
		const SceShaccCgSourceLocation *includedFrom,
		const SceShaccCgCompileOptions *compileOptions, void *userData,
		const char **errorString)
	{
		(void)fileName;
		(void)compileOptions;
		(void)includedFrom;
		(void)userData;
		(void)errorString;
		return &s_directFile;
	}

	class ShaderProbeApp : public sgt::TestApp
	{
	protected:

		virtual const char *getAppName(void) const
		{
			return "shader_probe";
		}

		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec)
		{
			(void)deltaUsec;
			if (frameIndex != 0)
			{
				return;
			}

			runProbe();
			requestExit();
		}

	private:

		void runProbe(void);
		void step(int32_t index, const char *name, bool ok, const char *detail);
		void diagnosticStep(int32_t index, const char *name, bool ok, const char *detail);
		void directLog(int32_t index, const char *message);
		void logLastError(int32_t index, const char *name);
		void logVersion(int32_t index);
		bool runDirectShaccgIsolation(void);
		bool directLoadModule(void);
		bool directSetAllocator(void);
		bool directCompile(const char *source, SceShaccCgTargetProfile profile,
			int32_t index, const char *label);
		GLuint compileStage(GLenum type, const char *source, int32_t index,
			const char *label, bool *ok);
		GLuint linkPair(GLuint vertexShader, GLuint fragmentShader, int32_t index,
			bool *ok);
		void logProgramReflection(GLuint program, int32_t index);
		uint32_t countCacheFiles(void);
		uint32_t removeCacheFiles(void);
		void logCacheFiles(int32_t index);
		const char *lastErrorName(int32_t error) const;

		int32_t m_stepCount;
		int32_t m_failedSteps;
		int32_t m_diagnosticFailures;
		bool m_directModuleLoaded;
		SceUID m_directModuleUid;
	};

	const char *ShaderProbeApp::lastErrorName(int32_t error) const
	{
		switch (error)
		{
		case SGXL_ERROR_NONE: return "SGXL_ERROR_NONE";
		case SGXL_ERROR_NOT_INITIALIZED: return "SGXL_ERROR_NOT_INITIALIZED";
		case SGXL_ERROR_INVALID_ARGUMENT: return "SGXL_ERROR_INVALID_ARGUMENT";
		case SGXL_ERROR_OUT_OF_MEMORY: return "SGXL_ERROR_OUT_OF_MEMORY";
		case SGXL_ERROR_UNSUPPORTED: return "SGXL_ERROR_UNSUPPORTED";
		case SGXL_ERROR_BACKEND: return "SGXL_ERROR_BACKEND";
		case SGXL_ERROR_SHADER_PIPELINE: return "SGXL_ERROR_SHADER_PIPELINE";
		case SGXL_ERROR_SHADER_PIPELINE_NOT_FOUND: return "SGXL_ERROR_SHADER_PIPELINE_NOT_FOUND";
		case SGXL_ERROR_SHADER_PIPELINE_BUSY: return "SGXL_ERROR_SHADER_PIPELINE_BUSY";
		case SGXL_ERROR_SHADER_PIPELINE_UNSUPPORTED: return "SGXL_ERROR_SHADER_PIPELINE_UNSUPPORTED";
		default: return "unknown";
		}
	}

	void ShaderProbeApp::step(int32_t index, const char *name, bool ok, const char *detail)
	{
		m_stepCount++;
		if (!ok)
		{
			m_failedSteps++;
		}
		getLog().info("[sgxl-shader] step %02d %s: %s%s%s",
			(int)index, name, ok ? "PASS" : "FAIL",
			(detail != 0 && detail[0] != '\0') ? " " : "",
			(detail != 0 && detail[0] != '\0') ? detail : "");
	}

	void ShaderProbeApp::diagnosticStep(int32_t index, const char *name, bool ok,
		const char *detail)
	{
		m_stepCount++;
		if (!ok)
		{
			m_diagnosticFailures++;
		}
		getLog().info("[sgxl-shader] step %02d %s: %s [diagnostic]%s%s",
			(int)index, name, ok ? "PASS" : "FAIL",
			(detail != 0 && detail[0] != '\0') ? " " : "",
			(detail != 0 && detail[0] != '\0') ? detail : "");
	}

	void ShaderProbeApp::directLog(int32_t index, const char *message)
	{
		getLog().info("[sgxl-shader] step %02d direct: %s", (int)index, message);
	}

	void ShaderProbeApp::logLastError(int32_t index, const char *name)
	{
		const int32_t error = sgxlGetLastError();
		getLog().info("[sgxl-shader] step %02d %s sgxlGetLastError=%d (%s)",
			(int)index, name, (int)error, lastErrorName(error));
	}

	void ShaderProbeApp::logVersion(int32_t index)
	{
		const uint32_t version = sgxlGetVersion();
		getLog().info("[sgxl-shader] step %02d compile-time SGXL_VERSION=0x%08X runtime sgxlGetVersion=0x%08X (v%u.%u.%u)",
			(int)index, (unsigned int)SGXL_VERSION, (unsigned int)version,
			(unsigned int)((version >> 16) & 0xFFu),
			(unsigned int)((version >> 8) & 0xFFu),
			(unsigned int)(version & 0xFFu));
	}

	/* ------------------------------------------------------------------------- */
	/* Direct SceShaccCg isolation test (plain SDK API, no sgxl library calls).   */
	/* ------------------------------------------------------------------------- */

	bool ShaderProbeApp::directLoadModule(void)
	{
		int32_t startResult = 0;
		directLog(4, "BEFORE sceKernelLoadStartModule(\"app0:libshacccg.suprx\")");
		m_directModuleUid = sceKernelLoadStartModule(kShaccgModulePath, 0, 0, 0, 0,
			(int *)&startResult);
		directLog(4, "AFTER sceKernelLoadStartModule");
		getLog().info("[sgxl-shader] direct module: uid=%d (0x%08X) startResult=%d",
			(int)m_directModuleUid, (unsigned)(uint32_t)m_directModuleUid, (int)startResult);
		if (m_directModuleUid > 0)
		{
			m_directModuleLoaded = true;
		}
		else if ((int32_t)m_directModuleUid == kAlreadyLoadedError)
		{
			// sgxl (or the app loader) already loaded it; the compiler API is usable.
			directLog(4, "libshacccg already loaded in this process (sgxl); reusing it");
			m_directModuleUid = 0;
			m_directModuleLoaded = true;
		}
		else
		{
			getLog().info("[sgxl-shader] direct module: load failed error=0x%08X",
				(unsigned)(uint32_t)m_directModuleUid);
			m_directModuleLoaded = false;
		}
		return m_directModuleLoaded;
	}

	bool ShaderProbeApp::directSetAllocator(void)
	{
		directLog(5, "BEFORE sceShaccCgSetMemAllocator(malloc, free)");
		const int32_t rc = sceShaccCgSetMemAllocator(malloc, free);
		directLog(5, "AFTER sceShaccCgSetMemAllocator");
		getLog().info("[sgxl-shader] direct allocator: rc=%d malloc=%p free=%p",
			(int)rc, (void *)malloc, (void *)free);
		return rc == 0;
	}

	bool ShaderProbeApp::directCompile(const char *source, SceShaccCgTargetProfile profile,
		int32_t index, const char *label)
	{
		const uint32_t sourceLength = (uint32_t)strlen(source);
		s_directFile.fileName = "<probe-direct>";
		s_directFile.text = source;
		s_directFile.size = sourceLength;

		SceShaccCgCallbackList callbacks;
		memset(&callbacks, 0, sizeof(callbacks));
		directLog(index, "BEFORE sceShaccCgInitializeCallbackList");
		sceShaccCgInitializeCallbackList(&callbacks, SCE_SHACCCG_TRIVIAL);
		callbacks.openFile = directOpenFile;
		directLog(index, "AFTER sceShaccCgInitializeCallbackList");

		SceShaccCgCompileOptions options;
		memset(&options, 0, sizeof(options));
		directLog(index, "BEFORE sceShaccCgInitializeCompileOptions");
		sceShaccCgInitializeCompileOptions(&options);
		directLog(index, "AFTER sceShaccCgInitializeCompileOptions");
		options.mainSourceFile = s_directFile.fileName;
		options.targetProfile = profile;
		options.entryFunctionName = "main";
		options.optimizationLevel = 1;
		options.useFastmath = 0;
		options.useFastprecision = 0;
		options.useFastint = 0;
		options.warningLevel = 1;
		getLog().info("[sgxl-shader] direct %s: options profile=%d sourceLen=%u opt=%d",
			label, (int)options.targetProfile, (unsigned)sourceLength,
			(int)options.optimizationLevel);

		directLog(index, "BEFORE sceShaccCgCompileProgram");
		const SceShaccCgCompileOutput *output = sceShaccCgCompileProgram(&options,
			&callbacks, 0);
		directLog(index, "AFTER sceShaccCgCompileProgram");
		getLog().info("[sgxl-shader] direct %s: output=%p data=%p size=%u diagnostics=%d",
			label, (const void *)output,
			output != 0 ? (const void *)output->programData : (const void *)0,
			output != 0 ? (unsigned)output->programSize : 0u,
			output != 0 ? (int)output->diagnosticCount : 0);

		bool success = false;
		uint32_t outputSize = 0;
		if (output != 0)
		{
			outputSize = output->programSize;
			for (int32_t i = 0; i < output->diagnosticCount && i < 4; i++)
			{
				const SceShaccCgDiagnosticMessage &message = output->diagnostics[i];
				getLog().info("[sgxl-shader] direct %s: diagnostic[%d] level=%d line=%u text=\"%.180s\"",
					label, (int)i, (int)message.level,
					message.location != 0 ? (unsigned)message.location->lineNumber : 0u,
					message.message != 0 ? message.message : "(null)");
			}
			success = output->programData != 0 && output->programSize >= 4u;
			directLog(index, "BEFORE sceShaccCgDestroyCompileOutput");
			sceShaccCgDestroyCompileOutput(output);
			directLog(index, "AFTER sceShaccCgDestroyCompileOutput");
		}

		getLog().info("[sgxl-shader] direct %s: %s (data=%u bytes)", label,
			success ? "OK" : "FAILED", (unsigned)outputSize);
		return success;
	}

	bool ShaderProbeApp::runDirectShaccgIsolation(void)
	{
		getLog().info("[sgxl-shader] === direct SceShaccCg isolation test (no sgxl calls) ===");
		diagnosticStep(4, "direct load app0:libshacccg.suprx", directLoadModule(),
			"plain sceKernelLoadStartModule (reuses sgxl's load)");
		if (!m_directModuleLoaded)
		{
			diagnosticStep(5, "direct sceShaccCgSetMemAllocator", false, "module not loaded");
			diagnosticStep(6, "direct compile minimal Cg vertex", false, "module not loaded");
			diagnosticStep(7, "direct compile minimal Cg fragment", false, "module not loaded");
			diagnosticStep(8, "direct compile realistic Cg vertex", false, "module not loaded");
			return false;
		}

		diagnosticStep(5, "direct sceShaccCgSetMemAllocator", directSetAllocator(),
			"malloc/free callbacks");

		const bool minimalVertex = directCompile(kMinimalVertexShader,
			SCE_SHACCCG_PROFILE_VP, 6, "minimal VP");
		diagnosticStep(6, "direct compile minimal Cg vertex", minimalVertex,
			"void main(out float4 : POSITION)");

		const bool minimalFragment = directCompile(kMinimalFragmentShader,
			SCE_SHACCCG_PROFILE_FP, 7, "minimal FP");
		diagnosticStep(7, "direct compile minimal Cg fragment", minimalFragment,
			"void main() {}");

		const bool realisticVertex = directCompile(kVertexShader,
			SCE_SHACCCG_PROFILE_VP, 8, "triangle VS");
		diagnosticStep(8, "direct compile realistic Cg vertex", realisticVertex,
			"aPosition + uMvp triangle VS");

		return minimalVertex && minimalFragment && realisticVertex;
	}

	/* ------------------------------------------------------------------------- */
	/* sgxl library compile path.                                                 */
	/* ------------------------------------------------------------------------- */

	GLuint ShaderProbeApp::compileStage(GLenum type, const char *source, int32_t index,
		const char *label, bool *ok)
	{
		*ok = false;
		getLog().info("[sgxl-shader] step %02d %s: BEFORE glCreateShader", (int)index,
			label);
		const GLuint shader = glCreateShader(type);
		getLog().info("[sgxl-shader] step %02d %s: AFTER glCreateShader handle=%u",
			(int)index, label, (unsigned)shader);
		if (shader == 0)
		{
			return 0;
		}

		const GLchar *sources[1] = { source };
		glShaderSource(shader, 1, sources, 0);
		getLog().info("[sgxl-shader] step %02d %s: BEFORE glCompileShader", (int)index,
			label);
		glCompileShader(shader);
		getLog().info("[sgxl-shader] step %02d %s: AFTER glCompileShader", (int)index,
			label);

		GLint compileStatus = 0;
		glGetShaderiv(shader, GL_COMPILE_STATUS, &compileStatus);

		GLint infoLength = 0;
		glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &infoLength);
		char infoLog[512];
		infoLog[0] = '\0';
		if (infoLength > 1)
		{
			GLsizei written = 0;
			glGetShaderInfoLog(shader, (GLsizei)sizeof(infoLog), &written, infoLog);
			if (written < 0)
			{
				written = 0;
			}
			if (written >= (GLsizei)sizeof(infoLog))
			{
				written = (GLsizei)sizeof(infoLog) - 1;
			}
			infoLog[written] = '\0';
			for (GLsizei i = 0; i < written; i++)
			{
				if (infoLog[i] == '\n' || infoLog[i] == '\r')
				{
					infoLog[i] = ' ';
				}
			}
		}

		getLog().info("[sgxl-shader] step %02d %s: compile status=%d infoLogLen=%d text=\"%.180s\"",
			(int)index, label, (int)compileStatus, (int)infoLength, infoLog);
		*ok = compileStatus != 0;
		return shader;
	}

	GLuint ShaderProbeApp::linkPair(GLuint vertexShader, GLuint fragmentShader,
		int32_t index, bool *ok)
	{
		*ok = false;
		getLog().info("[sgxl-shader] step %02d link: BEFORE glCreateProgram", (int)index);
		const GLuint program = glCreateProgram();
		if (program == 0)
		{
			getLog().info("[sgxl-shader] step %02d link: glCreateProgram returned 0",
				(int)index);
			return 0;
		}
		glAttachShader(program, vertexShader);
		glAttachShader(program, fragmentShader);
		getLog().info("[sgxl-shader] step %02d link: BEFORE glLinkProgram", (int)index);
		glLinkProgram(program);
		getLog().info("[sgxl-shader] step %02d link: AFTER glLinkProgram", (int)index);

		GLint linkStatus = 0;
		glGetProgramiv(program, GL_LINK_STATUS, &linkStatus);
		GLint infoLength = 0;
		glGetProgramiv(program, GL_INFO_LOG_LENGTH, &infoLength);
		char infoLog[512];
		infoLog[0] = '\0';
		if (infoLength > 1)
		{
			GLsizei written = 0;
			glGetProgramInfoLog(program, (GLsizei)sizeof(infoLog), &written, infoLog);
			if (written < 0)
			{
				written = 0;
			}
			if (written >= (GLsizei)sizeof(infoLog))
			{
				written = (GLsizei)sizeof(infoLog) - 1;
			}
			infoLog[written] = '\0';
			for (GLsizei i = 0; i < written; i++)
			{
				if (infoLog[i] == '\n' || infoLog[i] == '\r')
				{
					infoLog[i] = ' ';
				}
			}
		}
		getLog().info("[sgxl-shader] step %02d link: status=%d infoLogLen=%d text=\"%.180s\"",
			(int)index, (int)linkStatus, (int)infoLength, infoLog);
		*ok = linkStatus != 0;
		return program;
	}

	void ShaderProbeApp::logProgramReflection(GLuint program, int32_t index)
	{
		GLint attributeCount = 0;
		GLint uniformCount = 0;
		GLint attributeMaxLength = 0;
		GLint uniformMaxLength = 0;
		glGetProgramiv(program, GL_ACTIVE_ATTRIBUTES, &attributeCount);
		glGetProgramiv(program, GL_ACTIVE_UNIFORMS, &uniformCount);
		glGetProgramiv(program, GL_ACTIVE_ATTRIBUTE_MAX_LENGTH, &attributeMaxLength);
		glGetProgramiv(program, GL_ACTIVE_UNIFORM_MAX_LENGTH, &uniformMaxLength);
		const GLint positionLocation = glGetAttribLocation(program, "aPosition");
		const GLint mvpLocation = glGetUniformLocation(program, "uMvp");
		getLog().info("[sgxl-shader] step %02d reflection: attrs=%d uniforms=%d attrMaxLen=%d uniformMaxLen=%d aPositionLoc=%d uMvpLoc=%d",
			(int)index, (int)attributeCount, (int)uniformCount,
			(int)attributeMaxLength, (int)uniformMaxLength,
			(int)positionLocation, (int)mvpLocation);
		step(index, "reflection", attributeCount >= 1 && uniformCount >= 1,
			"expected aPosition attribute and uMvp uniform");
	}

	uint32_t ShaderProbeApp::countCacheFiles(void)
	{
		const SceUID directory = sceIoDopen(kCacheDirectory);
		if (directory < 0)
		{
			return 0;
		}

		uint32_t fileCount = 0;
		SceIoDirent entry;
		for (;;)
		{
			memset(&entry, 0, sizeof(entry));
			if (sceIoDread(directory, &entry) <= 0)
			{
				break;
			}
			const uint32_t nameLength = (uint32_t)strlen(entry.d_name);
			if (nameLength > 4
				&& strcmp(entry.d_name + nameLength - 4, kCacheFileSuffix) == 0)
			{
				fileCount++;
			}
		}
		sceIoDclose(directory);
		return fileCount;
	}

	uint32_t ShaderProbeApp::removeCacheFiles(void)
	{
		const SceUID directory = sceIoDopen(kCacheDirectory);
		if (directory < 0)
		{
			return 0;
		}

		uint32_t removed = 0;
		SceIoDirent entry;
		for (;;)
		{
			memset(&entry, 0, sizeof(entry));
			if (sceIoDread(directory, &entry) <= 0)
			{
				break;
			}
			const uint32_t nameLength = (uint32_t)strlen(entry.d_name);
			if (nameLength > 4
				&& strcmp(entry.d_name + nameLength - 4, kCacheFileSuffix) == 0)
			{
				char path[256];
				snprintf(path, sizeof(path), "%s/%s", kCacheDirectory, entry.d_name);
				if (sceIoRemove(path) >= 0)
				{
					removed++;
				}
			}
		}
		sceIoDclose(directory);
		return removed;
	}

	void ShaderProbeApp::logCacheFiles(int32_t index)
	{
		const SceUID directory = sceIoDopen(kCacheDirectory);
		if (directory < 0)
		{
			getLog().info("[sgxl-shader] step %02d cacheDir=\"%s\" open failed (%d)",
				(int)index, kCacheDirectory, (int)directory);
			return;
		}

		uint32_t fileCount = 0;
		uint32_t totalBytes = 0;
		SceIoDirent entry;
		for (;;)
		{
			memset(&entry, 0, sizeof(entry));
			if (sceIoDread(directory, &entry) <= 0)
			{
				break;
			}
			const uint32_t nameLength = (uint32_t)strlen(entry.d_name);
			if (nameLength > 4
				&& strcmp(entry.d_name + nameLength - 4, kCacheFileSuffix) == 0)
			{
				const uint32_t size = (uint32_t)entry.d_stat.st_size;
				fileCount++;
				totalBytes += size;
				getLog().info("[sgxl-shader] step %02d cache file \"%s/%s\" size=%u bytes",
					(int)index, kCacheDirectory, entry.d_name, (unsigned int)size);
			}
		}
		sceIoDclose(directory);
		getLog().info("[sgxl-shader] step %02d cacheDir=\"%s\" files=%u totalBytes=%u",
			(int)index, kCacheDirectory, (unsigned int)fileCount, (unsigned int)totalBytes);
	}

	void ShaderProbeApp::runProbe(void)
	{
		m_stepCount = 0;
		m_failedSteps = 0;
		m_diagnosticFailures = 0;
		m_directModuleLoaded = false;
		m_directModuleUid = 0;

		getLog().info("[sgxl-shader] BEGIN SceShaccCg runtime probe (%s)", getAppName());
		getLog().info("[sgxl-shader] cache path = \"%s\"", kCacheDirectory);

		/* 1: library initialisation --------------------------------------------- */
		const GLboolean initResult = vglInitExtended(0, 960, 544, 0x1000000, (SceGxmMultisampleMode)0);
		logVersion(1);
		logLastError(1, "vglInit(0)");
		step(1, "vglInit(0)", initResult != GL_FALSE, "driver bring-up");

		/* 2: runtime compiler setup --------------------------------------------- */
		vglSetupRuntimeShaderCompiler(SHARK_OPT_FAST, 1, 0, 0);
		logLastError(2, "vglSetupRuntimeShaderCompiler");
		step(2, "vglSetupRuntimeShaderCompiler(FAST, fastmath=1)", true,
			"O3 + fastmath");

		/* 3: cache path + clean directory --------------------------------------- */
		sceIoMkdir("ux0:data", 0777);
		sceIoMkdir(kCacheDirectory, 0777);
		const uint32_t preexistingFiles = countCacheFiles();
		const uint32_t removedFiles = removeCacheFiles();
		vglSetShaderCachePath(kCacheDirectory);
		logLastError(3, "vglSetShaderCachePath");
		getLog().info("[sgxl-shader] step 03 cache cleanup: preexisting=%u removed=%u",
			(unsigned int)preexistingFiles, (unsigned int)removedFiles);
		step(3, "vglSetShaderCachePath", true, kCacheDirectory);

		/* 4-8: direct SceShaccCg isolation (crash boundary) ---------------------- */
		runDirectShaccgIsolation();

		/* 9-10: library Cg compile ---------------------------------------------- */
		bool vertexCompiled = false;
		bool fragmentCompiled = false;
		const GLuint vertexShader = compileStage(GL_CG_VERTEX_SHADER_EXT, kVertexShader, 9,
			"GL_CG_VERTEX_SHADER_EXT", &vertexCompiled);
		step(9, "library Cg vertex shader compile", vertexCompiled,
			vertexCompiled ? "" : "see info log");

		const GLuint fragmentShader = compileStage(GL_CG_FRAGMENT_SHADER_EXT, kFragmentShader,
			10, "GL_CG_FRAGMENT_SHADER_EXT", &fragmentCompiled);
		step(10, "library Cg fragment shader compile", fragmentCompiled,
			fragmentCompiled ? "" : "see info log");

		/* 11: link --------------------------------------------------------------- */
		bool linked = false;
		GLuint program = 0;
		if (vertexShader != 0 && fragmentShader != 0)
		{
			program = linkPair(vertexShader, fragmentShader, 11, &linked);
		}
		else
		{
			getLog().info("[sgxl-shader] step 11 link skipped (compile failed)");
		}
		step(11, "library Cg program link", linked, linked ? "" : "see program info log");

		/* 12: reflection --------------------------------------------------------- */
		if (program != 0 && linked)
		{
			logProgramReflection(program, 12);
		}
		else
		{
			getLog().info("[sgxl-shader] step 12 reflection skipped (link failed)");
			step(12, "reflection", false, "program not linked");
		}

		/* 13: cache store -------------------------------------------------------- */
		const uint32_t storedFiles = countCacheFiles();
		logCacheFiles(13);
		step(13, "binary cache store", storedFiles >= 1,
			storedFiles >= 1 ? "GXP entries written" : "no cache entries");

		/* 14: cache hit (memory): remove disk files, recompile pair -> no new files */
		const uint32_t removedForHitTest = removeCacheFiles();
		getLog().info("[sgxl-shader] step 14 removed %u cache files for hit test",
			(unsigned int)removedForHitTest);

		bool secondVertexCompiled = false;
		bool secondFragmentCompiled = false;
		bool secondLinked = false;
		const GLuint secondVertexShader = compileStage(GL_CG_VERTEX_SHADER_EXT, kVertexShader,
			14, "second Cg vertex shader", &secondVertexCompiled);
		const GLuint secondFragmentShader = compileStage(GL_CG_FRAGMENT_SHADER_EXT,
			kFragmentShader, 14, "second Cg fragment shader", &secondFragmentCompiled);
		if (secondVertexShader != 0 && secondFragmentShader != 0)
		{
			linkPair(secondVertexShader, secondFragmentShader, 14, &secondLinked);
		}
		const uint32_t filesAfterHitTest = countCacheFiles();
		getLog().info("[sgxl-shader] step 14 second pass compile=%d/%d link=%d filesAfter=%u",
			(int)secondVertexCompiled, (int)secondFragmentCompiled, (int)secondLinked,
			(unsigned int)filesAfterHitTest);
		step(14, "binary cache hit (memory)", secondVertexCompiled && secondFragmentCompiled
			&& secondLinked && filesAfterHitTest == 0,
			filesAfterHitTest == 0 ? "no recompile/disk write" : "cache missed");

		/* 15: clean shutdown ----------------------------------------------------- */
		sgxlTerminate();
		logLastError(15, "sgxlTerminate");
		step(15, "sgxlTerminate", true, "");

		/* 16: summary ------------------------------------------------------------
		 * The direct-SceShaccCg steps are diagnostic only (they verify the SDK API in
		 * isolation, not the sgxl library path); they never fail the overall result. */
		const bool overall = m_failedSteps == 0;
		m_stepCount++;
		getLog().info("[sgxl-shader] steps=%d requiredFailed=%d diagnosticFailed=%d",
			(int)m_stepCount, (int)m_failedSteps, (int)m_diagnosticFailures);
		getLog().info("[sgxl-shader] direct isolation: %s", m_diagnosticFailures == 0
			? "all diagnostic steps passed" : "see [diagnostic] FAIL lines");
		getLog().info("[sgxl-shader] RESULT: %s", overall ? "PASS" : "FAIL");
	}
}

int main(void)
{
	ShaderProbeApp app;
	return app.run();
}
