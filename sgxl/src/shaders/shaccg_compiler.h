#ifndef SGXL_SHADERS_SHACCG_COMPILER_H
#define SGXL_SHADERS_SHACCG_COMPILER_H

#include "shaders/shader_pipeline.h"

// SceShaccCg runtime compiler stage.
//
// Loads `libshacccg.suprx` once (refcounted, shared by all pipeline instances),
// optionally enables the SceShaccCgExt taiHEN patches (best effort), initializes the
// official compiler options/callback list, compiles one Cg stage at a time and copies
// the GXP output before destroying the compiler output.
//
// Lifetime rules (Shader Compiler User's Guide p.34/p.42):
//   * sceShaccCgCompileProgram returns a SceShaccCgCompileOutput that must be released
//     with sceShaccCgDestroyCompileOutput;
//   * creation and destruction may happen on different threads, so copying the GXP out
//     before destroying the output is safe regardless of the releasing thread;
//   * the GXP bytes are copied into an allocator block owned by the caller and released
//     through releaseBinary().

namespace sgxl {

struct ShaccgCompilerConfig
{
	uint32_t m_structVersion;
	Allocator m_allocator;
	ShaderLogCallback m_log;
	void *m_logUserData;
	const char *m_modulePath; // explicit override; null = search the default paths
	uint32_t m_flags; // ShaccgCompilerFlag
	uint32_t m_warningLevel;
	uint32_t m_reserved[2];
};

enum ShaccgCompilerFlag
{
	kShaccgCompilerEnableExtensions = 1u << 0
};

// True when the SceShaccCgExt patches were enabled successfully on this console. Without
// them the compiler has no psp2cgc extensions (notably no bit_cast), so GL_FIXED vertex data
// must use the PVR PDS-unpack conversion instead of the shader bit_cast conversion.
bool shaccgExtensionsAvailable();

class ShaccgCompiler : public ShaderCompiler
{
public:

	ShaccgCompiler();
	~ShaccgCompiler() override;

	ShaderResult initialize(const ShaderPipelineConfig &config) override;
	void shutdown() override;

	ShaderResult compile(const ShaderCompilerInput &input, ProgramBinary *outBinary) override;
	void releaseBinary(ProgramBinary &binary) override;

	uint32_t getVersion() const override;
	uint32_t getCapabilities() const override;

	// Diagnostics for the last failed initialize()/compile() (valid until next call).
	const char *getLastError() const;
	uint32_t getLastErrorLine() const;

	// Module probing helpers, also used by the console smoke test hook.
	static const char *getLoadedModulePath();
	static uint32_t getLoadedModuleUid();
	static bool isRuntimeAvailable();

private:

	ShaderResult loadModule();
	void unloadModule();
	void setError(const char *message, uint32_t line);

	Allocator m_allocator;
	ShaderLogCallback m_log;
	void *m_logUserData;
	uint32_t m_flags;
	uint32_t m_warningLevel;
	uint32_t m_initialized;
	uint32_t m_extensionEnabled;
	char m_modulePath[256];
	const char *m_lastError;
	uint32_t m_lastErrorLine;
};

} // namespace sgxl

#endif // SGXL_SHADERS_SHACCG_COMPILER_H
