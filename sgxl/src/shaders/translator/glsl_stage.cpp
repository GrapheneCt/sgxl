#include "shaders/translator/glsl_stage.h"

#include <new>

#include "shaders/translator/glsl_preprocessor.h"
#include "utils/dbg.h"
#include "utils/options.h"

namespace sgxl {

namespace {

// Process-wide state mirroring VitaGL's vglAddSemanticBinding* globals.
struct SemanticState
{
	SemanticState() :
#ifdef SGXL_OPTION_VGL_COMPAT
		m_count(0),
		m_mode(shader::kGlslModeShaderPair),
#endif
		m_lowPrecision(0)
	{
#ifdef SGXL_OPTION_VGL_COMPAT
		for (uint32_t i = 0; i < shader::kGlslMaxCustomBindings; i++)
		{
			m_bindings[i] = shader::GlslSemanticBinding();
		}
#endif
	}

#ifdef SGXL_OPTION_VGL_COMPAT
	shader::GlslSemanticBinding m_bindings[shader::kGlslMaxCustomBindings];
	uint32_t m_count;
	uint32_t m_mode;
#endif
	uint32_t m_lowPrecision;
	ShaderLock m_lock;
};

SemanticState s_semanticState;

uint32_t stageToInternal(uint32_t stage)
{
	return stage == kShaderFragment ? shader::kGlslStageFragment : shader::kGlslStageVertex;
}

// Allocates a null terminated OwnedText copy through the pipeline allocator.
ShaderResult allocateText(const Allocator &allocator, const char *text, uint32_t length,
	OwnedText *outText)
{
	if (outText == 0)
	{
		return kShaderResultInvalidArgument;
	}
	char *data = (char *)allocateMemory(allocator, length + 1, 8);
	if (data == 0)
	{
		return kShaderResultOutOfMemory;
	}
	if (length != 0 && text != 0)
	{
		copyMemory(data, text, length);
	}
	data[length] = '\0';
	outText->m_data = data;
	outText->m_size = length;
	outText->m_capacity = length + 1;
	return kShaderResultOk;
}

// Removes #version and #extension directives before the preprocessor runs (VitaGL
// glsl_translator_process does this by replacing the leading '#' with '/').
void nukeVersionAndExtensions(const char *source, uint32_t length, shader::String *out)
{
	out->assign(source, length);
	char *text = out->data();
	if (text == 0)
	{
		return;
	}

	char *version = shader::hsFindText(text, "#version");
	if (version != 0)
	{
		version[0] = '/';
		version[1] = '/';
	}
	char *extension = shader::hsFindText(text, "#extension");
	while (extension != 0)
	{
		extension[0] = '/';
		extension[1] = '/';
		extension = shader::hsFindText(extension, "#extension");
	}
}

ShaderResult copyThrough(const Allocator &allocator, const ShaderSource &unit,
	OwnedText *outText)
{
	const uint32_t length = unit.m_length;
	if (unit.m_text == 0 && length != 0)
	{
		return kShaderResultInvalidArgument;
	}
	return allocateText(allocator, unit.m_text, length, outText);
}

} // namespace

// ---------------------------------------------------------------------------
// Semantic binding registry (VitaGL vgl* equivalents)
// ---------------------------------------------------------------------------

#ifdef SGXL_OPTION_VGL_COMPAT
void addGlslSemanticBinding(const char *name, int32_t index, uint32_t type)
{
	if (name == 0)
	{
		return;
	}
	s_semanticState.m_lock.lock();
	if (s_semanticState.m_count < shader::kGlslMaxCustomBindings)
	{
		shader::GlslSemanticBinding &binding =
			s_semanticState.m_bindings[s_semanticState.m_count];
		copyString(binding.m_name, shader::kGlslBindingNameLength, name);
		binding.m_index = index;
		binding.m_type = type;
		binding.m_refIndex = 0;
		s_semanticState.m_count++;
	}
	else
	{
		SGXL_LOG_WARN("GLSL translator: too many custom semantic bindings");
	}
	s_semanticState.m_lock.unlock();
}

void addGlslSemanticBindingHint(const char *name, uint32_t type)
{
	addGlslSemanticBinding(name, -1, type);
}

void setGlslSemanticBindingMode(uint32_t mode)
{
	s_semanticState.m_lock.lock();
	s_semanticState.m_mode = mode;
	s_semanticState.m_lock.unlock();
}

#endif // SGXL_OPTION_VGL_COMPAT

void setGlslLowPrecision(uint32_t enabled)
{
	s_semanticState.m_lock.lock();
	s_semanticState.m_lowPrecision = enabled != 0 ? 1 : 0;
	s_semanticState.m_lock.unlock();
}

#ifdef SGXL_OPTION_VGL_COMPAT
void clearGlslSemanticBindings()
{
	s_semanticState.m_lock.lock();
	s_semanticState.m_count = 0;
	s_semanticState.m_lock.unlock();
}

uint32_t getGlslSemanticBindingCount()
{
	s_semanticState.m_lock.lock();
	const uint32_t count = s_semanticState.m_count;
	s_semanticState.m_lock.unlock();
	return count;
}

bool getGlslSemanticBinding(uint32_t index, shader::GlslSemanticBinding *outBinding)
{
	if (outBinding == 0)
	{
		return false;
	}
	s_semanticState.m_lock.lock();
	bool result = false;
	if (index < s_semanticState.m_count)
	{
		*outBinding = s_semanticState.m_bindings[index];
		result = true;
	}
	s_semanticState.m_lock.unlock();
	return result;
}

uint32_t getGlslSemanticBindingMode()
{
	s_semanticState.m_lock.lock();
	const uint32_t mode = s_semanticState.m_mode;
	s_semanticState.m_lock.unlock();
	return mode;
}

#endif // SGXL_OPTION_VGL_COMPAT

uint32_t getGlslLowPrecision()
{
	s_semanticState.m_lock.lock();
	const uint32_t lowPrecision = s_semanticState.m_lowPrecision;
	s_semanticState.m_lock.unlock();
	return lowPrecision;
}

// ---------------------------------------------------------------------------
// GlslPreprocessorStage
// ---------------------------------------------------------------------------

GlslPreprocessorStage::GlslPreprocessorStage(const Allocator &allocator) :
	m_allocator(allocator)
{
	if (!isAllocatorValid(m_allocator))
	{
		zeroMemory(&m_allocator, sizeof(m_allocator));
	}
}

ShaderResult GlslPreprocessorStage::initialize(const ShaderPipelineConfig &config)
{
	m_allocator = config.m_allocator;
	if (!isAllocatorValid(m_allocator))
	{
		zeroMemory(&m_allocator, sizeof(m_allocator));
	}
	return kShaderResultOk;
}

void GlslPreprocessorStage::shutdown()
{
}

ShaderResult GlslPreprocessorStage::preprocess(const ShaderSource *units,
	uint32_t unitCount, const ShaderCompileOptions &options, OwnedText *outTexts)
{
	SGXL_UNUSED(options);
	if (units == 0 || outTexts == 0 || unitCount == 0 || unitCount > kShaderStageCount)
	{
		return kShaderResultInvalidArgument;
	}

	zeroMemory(outTexts, sizeof(OwnedText) * kShaderStageCount);

	for (uint32_t i = 0; i < unitCount; i++)
	{
		const ShaderSource &unit = units[i];
		if (unit.m_language == kShaderLanguageCg
			|| unit.m_language == kShaderLanguagePrecompiled)
		{
			// Already in compiler source form: nothing to preprocess.
			const ShaderResult copyResult = copyThrough(m_allocator, unit, &outTexts[i]);
			if (copyResult != kShaderResultOk)
			{
				for (uint32_t j = 0; j < i; j++)
				{
					releaseText(outTexts[j]);
				}
				return copyResult;
			}
			continue;
		}
		if (unit.m_text == 0)
		{
			for (uint32_t j = 0; j < i; j++)
			{
				releaseText(outTexts[j]);
			}
			return kShaderResultInvalidArgument;
		}

		shader::String nuked;
		nukeVersionAndExtensions(unit.m_text, unit.m_length, &nuked);

		shader::String preprocessed;
		if (!m_preprocessor.run(nuked.c_str(), nuked.size(), &preprocessed))
		{
			SGXL_LOG_ERROR("GLSL preprocessor: %s", m_preprocessor.getError().c_str());
			for (uint32_t j = 0; j < i; j++)
			{
				releaseText(outTexts[j]);
			}
			return kShaderResultCompileFailed;
		}

		const ShaderResult result = allocateText(m_allocator, preprocessed.c_str(),
			preprocessed.size(), &outTexts[i]);
		if (result != kShaderResultOk)
		{
			for (uint32_t j = 0; j < i; j++)
			{
				releaseText(outTexts[j]);
			}
			return result;
		}
	}
	return kShaderResultOk;
}

void GlslPreprocessorStage::releaseText(OwnedText &text)
{
	if (text.m_data != 0)
	{
		freeMemory(m_allocator, text.m_data);
	}
	zeroMemory(&text, sizeof(text));
}

uint32_t GlslPreprocessorStage::getVersion() const
{
	// Bump when the preprocessing behavior changes (part of ProgramCacheKey).
	return 1;
}

// ---------------------------------------------------------------------------
// GlslTranslatorStage
// ---------------------------------------------------------------------------

GlslTranslatorStage::GlslTranslatorStage(const Allocator &allocator) :
	m_allocator(allocator)
{
	if (!isAllocatorValid(m_allocator))
	{
		zeroMemory(&m_allocator, sizeof(m_allocator));
	}
}

ShaderResult GlslTranslatorStage::initialize(const ShaderPipelineConfig &config)
{
	m_allocator = config.m_allocator;
	if (!isAllocatorValid(m_allocator))
	{
		zeroMemory(&m_allocator, sizeof(m_allocator));
	}
	m_translator.reset();
	return kShaderResultOk;
}

void GlslTranslatorStage::shutdown()
{
	m_translator.reset();
}

ShaderResult GlslTranslatorStage::translate(const ShaderSource *units, uint32_t unitCount,
	const ShaderCompileOptions &options, OwnedText *outTexts)
{
	SGXL_UNUSED(options);
	if (units == 0 || outTexts == 0 || unitCount == 0 || unitCount > kShaderStageCount)
	{
		return kShaderResultInvalidArgument;
	}

	zeroMemory(outTexts, sizeof(OwnedText) * kShaderStageCount);

	shader::GlslShaderUnitInput inputs[kShaderStageCount];
	for (uint32_t i = 0; i < unitCount; i++)
	{
		const ShaderSource &unit = units[i];
		if (unit.m_language == kShaderLanguageCg)
		{
			const ShaderResult copyResult = copyThrough(m_allocator, unit, &outTexts[i]);
			if (copyResult != kShaderResultOk)
			{
				for (uint32_t j = 0; j < i; j++)
				{
					releaseText(outTexts[j]);
				}
				return copyResult;
			}
			continue;
		}
		if (unit.m_language == kShaderLanguagePrecompiled)
		{
			for (uint32_t j = 0; j < i; j++)
			{
				releaseText(outTexts[j]);
			}
			return kShaderResultUnsupported;
		}
		inputs[i].m_stage = stageToInternal(unit.m_stage);
		inputs[i].m_source = unit.m_text;
		inputs[i].m_length = unit.m_length;
	}

	shader::GlslTranslateOptions translateOptions;
#ifdef SGXL_OPTION_VGL_COMPAT
	translateOptions.m_semanticMode = getGlslSemanticBindingMode();
#else
	translateOptions.m_semanticMode = shader::kGlslModeShaderPair;
#endif
	translateOptions.m_lowPrecision = getGlslLowPrecision();
	translateOptions.m_ffpShaderSupport = 0;
	translateOptions.m_fixedAttributes = 0;
#ifdef SGXL_OPTION_GLSL_UBOS
	translateOptions.m_glslUbos = 1;
#else
	translateOptions.m_glslUbos = 0;
#endif
#ifdef SGXL_OPTION_GLSL_TEXTURE_SIZE
	translateOptions.m_glslTextureSize = 1;
#else
	translateOptions.m_glslTextureSize = 0;
#endif

#ifdef SGXL_OPTION_VGL_COMPAT
	shader::GlslSemanticBinding customBindings[shader::kGlslMaxCustomBindings];
	const uint32_t customCount = getGlslSemanticBindingCount();
	for (uint32_t i = 0; i < customCount; i++)
	{
		getGlslSemanticBinding(i, &customBindings[i]);
	}
	translateOptions.m_customBindings = customCount != 0 ? customBindings : 0;
	translateOptions.m_customBindingCount = customCount;
#else
	translateOptions.m_customBindings = 0;
	translateOptions.m_customBindingCount = 0;
#endif

	shader::GlslTranslatedUnit translated[kShaderStageCount];
	if (!m_translator.translate(inputs, unitCount, translateOptions, translated))
	{
		SGXL_LOG_ERROR("GLSL translator: %s", m_translator.getError().c_str());
		return kShaderResultTranslateFailed;
	}

	for (uint32_t i = 0; i < unitCount; i++)
	{
		const shader::String &source = translated[i].m_source;
		const ShaderResult result = allocateText(m_allocator, source.c_str(),
			source.size(), &outTexts[i]);
		if (result != kShaderResultOk)
		{
			for (uint32_t j = 0; j < unitCount; j++)
			{
				releaseText(outTexts[j]);
			}
			return result;
		}
	}
	return kShaderResultOk;
}

void GlslTranslatorStage::releaseText(OwnedText &text)
{
	if (text.m_data != 0)
	{
		freeMemory(m_allocator, text.m_data);
	}
	zeroMemory(&text, sizeof(text));
}

bool GlslTranslatorStage::getOutputLanguage(uint32_t *outLanguagePerUnit) const
{
	if (outLanguagePerUnit == 0)
	{
		return false;
	}
	for (uint32_t i = 0; i < kShaderStageCount; i++)
	{
		outLanguagePerUnit[i] = kShaderLanguageCg;
	}
	return true;
}

uint32_t GlslTranslatorStage::getRequiredUnitCount() const
{
	// Pair translation: the VS+FS sources must be translated together so varying
	// semantic slots match between the two stages.
	return 2;
}

uint32_t GlslTranslatorStage::getVersion() const
{
	// Bump when translation output changes (part of ProgramCacheKey). Current version 2
	// adds the optional GLSL textureSize()/UBO rewrites
	// (SGXL_OPTION_GLSL_TEXTURE_SIZE / SGXL_OPTION_GLSL_UBOS).
	return 2;
}

// ---------------------------------------------------------------------------
// Factories
// ---------------------------------------------------------------------------

ShaderPreprocessor *createGlslPreprocessor(const Allocator &allocator)
{
	void *storage = allocateMemory(allocator, sizeof(GlslPreprocessorStage), 8);
	if (storage == 0)
	{
		return 0;
	}
	return new(storage) GlslPreprocessorStage(allocator);
}

void destroyGlslPreprocessor(ShaderPreprocessor *stage, const Allocator &allocator)
{
	if (stage == 0)
	{
		return;
	}
	stage->shutdown();
	stage->~ShaderPreprocessor();
	freeMemory(allocator, stage);
}

ShaderTranslator *createGlslTranslator(const Allocator &allocator)
{
	void *storage = allocateMemory(allocator, sizeof(GlslTranslatorStage), 8);
	if (storage == 0)
	{
		return 0;
	}
	return new(storage) GlslTranslatorStage(allocator);
}

void destroyGlslTranslator(ShaderTranslator *stage, const Allocator &allocator)
{
	if (stage == 0)
	{
		return;
	}
	stage->shutdown();
	stage->~ShaderTranslator();
	freeMemory(allocator, stage);
}

} // namespace sgxl
