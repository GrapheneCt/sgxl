#ifndef SGXL_SHADERS_GXP_REFLECTOR_H
#define SGXL_SHADERS_GXP_REFLECTOR_H

#include "shaders/shader_pipeline.h"

// GXP (SceGxmProgram) parser/reflector.
//
// Decodes the SceShaccCg compiler output into the compiler-agnostic
// ReflectionMetadata/ProgramCode contract consumed by the backend program layer. This
// is the only place in sgxl that knows the GXP layout.
//
// Layout authority:
//   * ref/vita_re/sys/internal/usermode/src/libgxm_es4/gxm_internal.h (structs, flags)
//   * ref/vita_re/sys/internal/usermode/src/libgxm_es4/program.c (variant decoding)
//   * docs/recon/04-gxp-and-gxm-driver-path.md (field table)
//   * SDK docs: libgxm-Overview_e.pdf p.52-53 (parameter semantics),
//     Shader_Compiler-Users_Guide_e.pdf p.32-39 (GXP tooling/stripping)
//
// Design notes:
//   * every table/count/offset is bounds-checked against the blob size; malformed or
//     stripped blobs are rejected with a clear result instead of crashing;
//   * the output arrays live in one reflector-owned arena (Allocator) and are released
//     with releaseReflection();
//   * the USSE instruction arrays are copied into 8-byte aligned storage because the
//     compiler blob is only guaranteed 4-byte aligned.

namespace sgxl {

struct GxpReflectorConfig
{
	uint32_t m_structVersion;
	Allocator m_allocator;
	uint32_t m_usseAlignment; // 0 = default (16); 8 = old-SDK compatibility
	uint32_t m_flags;
};

enum GxpResultFlag
{
	kGxpFlagSymbolsStripped = 1u << 0
};

class GxpReflector : public ProgramReflector
{
public:

	GxpReflector();

	ShaderResult initialize(const GxpReflectorConfig &config);
	void shutdown();

	ShaderResult reflect(const ProgramBinary &binary, ReflectionMetadata *outReflection,
		ProgramCode *outCode) override;
	void releaseReflection(ReflectionMetadata &reflection, ProgramCode &code) override;
	uint32_t getFormat() const override;
	uint32_t getVersion() const override;

	// Diagnostics for the last failed reflect() call (valid until the next call).
	const char *getLastError() const;
	uint32_t getLastErrorOffset() const;
	uint32_t getResultFlags() const;

private:

	bool reflectInternal(const ProgramBinary &binary, ReflectionMetadata *outReflection,
		ProgramCode *outCode);
	bool fail(const char *message, uint32_t offset);

	Allocator m_allocator;
	uint32_t m_usseAlignment;
	uint32_t m_initialized;
	uint32_t m_resultFlags;
	const char *m_lastError;
	uint32_t m_lastErrorOffset;
};

} // namespace sgxl

#endif // SGXL_SHADERS_GXP_REFLECTOR_H
