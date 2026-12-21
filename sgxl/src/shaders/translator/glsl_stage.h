#ifndef SGXL_SHADERS_TRANSLATOR_GLSL_STAGE_H
#define SGXL_SHADERS_TRANSLATOR_GLSL_STAGE_H

#include "shaders/shader_pipeline.h"
#include "shaders/translator/glsl_preprocessor.h"
#include "shaders/translator/glsl_translator.h"
#include "utils/options.h"

// Pipeline-stage adapters for the GLSL front end.
//
// The default VitaGL-compatible pipeline consumes the stages through the abstract
// ShaderPreprocessor / ShaderTranslator interfaces (shader_pipeline.h):
//
//   preprocess: strip #version/#extension, run the GLSL preprocessor on each unit
//   translate:  prepend the Cg preamble, map attributes/varyings/samplers, run the
//               post passes and return SceShaccCg-ready Cg source
//
// The factories below allocate the stage objects through the pipeline allocator; the
// matching destroy function releases them. The concrete classes are also declared in
// case a pipeline wants to embed them directly as members.
//
// Custom semantic bindings mirror VitaGL's vglAddSemanticBinding* /
// vglSetSemanticBindingMode / vglUseLowPrecision process-wide state: they affect every
// subsequent translation and are expected to be set outside of a compile (VitaGL
// semantics). The C API layer maps the sgxl* equivalents onto these functions.

namespace sgxl {

class GlslPreprocessorStage : public ShaderPreprocessor
{
public:

	explicit GlslPreprocessorStage(const Allocator &allocator);

	ShaderResult initialize(const ShaderPipelineConfig &config) override;
	void shutdown() override;
	ShaderResult preprocess(const ShaderSource *units, uint32_t unitCount,
		const ShaderCompileOptions &options, OwnedText *outTexts) override;
	void releaseText(OwnedText &text) override;
	uint32_t getVersion() const override;

private:

	GlslPreprocessorStage(const GlslPreprocessorStage &);
	GlslPreprocessorStage &operator =(const GlslPreprocessorStage &);

	Allocator m_allocator;
	shader::GlslPreprocessor m_preprocessor;
};

class GlslTranslatorStage : public ShaderTranslator
{
public:

	explicit GlslTranslatorStage(const Allocator &allocator);

	ShaderResult initialize(const ShaderPipelineConfig &config) override;
	void shutdown() override;
	ShaderResult translate(const ShaderSource *units, uint32_t unitCount,
		const ShaderCompileOptions &options, OwnedText *outTexts) override;
	void releaseText(OwnedText &text) override;
	bool getOutputLanguage(uint32_t *outLanguagePerUnit) const override;
	uint32_t getRequiredUnitCount() const override;
	uint32_t getVersion() const override;

private:

	GlslTranslatorStage(const GlslTranslatorStage &);
	GlslTranslatorStage &operator =(const GlslTranslatorStage &);

	Allocator m_allocator;
	shader::GlslTranslator m_translator;
};

// Stage factories (objects are placement-constructed through the allocator).
ShaderPreprocessor *createGlslPreprocessor(const Allocator &allocator);
void destroyGlslPreprocessor(ShaderPreprocessor *stage, const Allocator &allocator);
ShaderTranslator *createGlslTranslator(const Allocator &allocator);
void destroyGlslTranslator(ShaderTranslator *stage, const Allocator &allocator);

// --- Shader translation state ------------------------------------------------
// Low precision is part of the core shader options (SgxlOptions / vglUseLowPrecision).
void setGlslLowPrecision(uint32_t enabled);
uint32_t getGlslLowPrecision();

#ifdef SGXL_OPTION_VGL_COMPAT
// --- VitaGL vgl* equivalents -------------------------------------------------
// vglAddSemanticBinding / vglAddSemanticBindingHint / vglSetSemanticBindingMode must call
// these. Types use the SgxlSemanticType / SgxlSemanticMode numeric values (identical to
// VitaGL's VGL_TYPE_* / VGL_MODE_*).
void addGlslSemanticBinding(const char *name, int32_t index, uint32_t type);
void addGlslSemanticBindingHint(const char *name, uint32_t type);
void setGlslSemanticBindingMode(uint32_t mode);
void clearGlslSemanticBindings();

// Current state snapshot (for the pipeline to build GlslTranslateOptions).
uint32_t getGlslSemanticBindingCount();
bool getGlslSemanticBinding(uint32_t index, shader::GlslSemanticBinding *outBinding);
uint32_t getGlslSemanticBindingMode();
#endif // SGXL_OPTION_VGL_COMPAT

} // namespace sgxl

#endif // SGXL_SHADERS_TRANSLATOR_GLSL_STAGE_H
