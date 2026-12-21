#ifndef SGXL_SHADERS_TRANSLATOR_GLSL_TRANSLATOR_H
#define SGXL_SHADERS_TRANSLATOR_GLSL_TRANSLATOR_H

#include "shaders/translator/cg_templates.h"
#include "shaders/translator/glsl_token.h"

// GLSL -> Cg shader translator.
//
// Port of VitaGL source/utils/glsl_utils.c (+ the glsl_translator_hdr.h preamble in
// cg_templates.h). It consumes *preprocessed* GLSL (see glsl_preprocessor.h) and
// produces the Cg source that SceShaccCg compiles.
//
// What the translator does (same as VitaGL, in this order):
//   * prepends the Cg compatibility preamble (kg_glslHeader), optional low precision
//     variant, optional legacy FFP built-in uniforms and shader built-in varyings
//     (gl_PointSize / gl_VertexID / gl_InstanceID / gl_FragCoord / ...);
//   * rewrites GLSL declarations to Cg semantics: attributes -> "vgl in" (and
//     vglUnpack() unpacking when GL_FIXED attributes are enabled), varyings ->
//     VOUT()/VIN()/COUT()/CIN()/FOUT()/FIN()/... semantic macros with TEXCOORD/COLOR
//     slot assignment shared between the vertex and fragment shader of a pair;
//   * renames the "texture" sampler uniform and rewrites gl_FrontFacing;
//   * replaces '*' with vglMul() for correct GLSL matrix/projection semantics;
//   * adds "static" to global GLSL variables (Cg would treat them as uniforms);
//   * optional uniform block -> BUFFER[] and textureSize() -> vgl_smpN rewrites.
//
// Feature gates: the optional VitaGL build flags (HAVE_FFP_SHADER_SUPPORT,
// HAVE_FIXED_ATTRIBUTES, HAVE_GLSL_UBOS, HAVE_GLSL_TEXTURE_SIZE) are runtime fields of
// GlslTranslateOptions. They default to the VitaGL default build (all off) so the
// observable behavior matches the reference; flipping them reproduces the optional
// VitaGL feature build.

namespace sgxl {
namespace shader {

// VitaGL MAX_CG_TEXCOORD_ID / MAX_CG_COLOR_ID / MAX_CUSTOM_BINDINGS.
static const uint32_t kGlslMaxTexcoordBindings = 10;
static const uint32_t kGlslMaxColorBindings = 2;
static const uint32_t kGlslMaxCustomBindings = 64;
// SCE_GXM_MAX_TEXTURE_UNITS (VitaGL sized samplers array size).
static const uint32_t kGlslMaxTextureUnits = 16;
static const uint32_t kGlslBindingNameLength = 64;

static const uint32_t kGlslStageVertex = 0;
static const uint32_t kGlslStageFragment = 1;

// Same numeric values as SgxlSemanticType (VitaGL VGL_TYPE_*).
enum GlslSemanticType
{
	kGlslTypeNone = 0,
	kGlslTypeTexcoord = 1,
	kGlslTypeTexcoordCentroid = 2,
	kGlslTypeColor = 3,
	kGlslTypeColorCentroid = 4,
	kGlslTypeFog = 5,
	kGlslTypeFogCentroid = 6,
	kGlslTypeClip = 7
};

// Same numeric values as SgxlSemanticMode (VitaGL VGL_MODE_*).
enum GlslSemanticMode
{
	kGlslModeShaderPair = 0,
	kGlslModeGlobal = 1,
	kGlslModePostponed = 2
};

struct GlslSemanticBinding
{
	GlslSemanticBinding() :
		m_index(-1),
		m_type(kGlslTypeTexcoord),
		m_refIndex(0)
	{
		m_name[0] = '\0';
	}

	char m_name[kGlslBindingNameLength];
	int32_t m_index;
	uint32_t m_type;
	int32_t m_refIndex;
};

// Per-stage semantic mapping result (VitaGL shader::semantics / binds_map).
struct GlslBindingsMap
{
	GlslBindingsMap()
	{
		clear();
	}

	void clear()
	{
		for (uint32_t i = 0; i < kGlslMaxTexcoordBindings; i++)
		{
			m_texcoordNames[i][0] = '\0';
			m_texcoordUsed[i] = 0;
		}
		for (uint32_t i = 0; i < kGlslMaxColorBindings; i++)
		{
			m_colorNames[i][0] = '\0';
			m_colorUsed[i] = 0;
		}
	}

	char m_texcoordNames[kGlslMaxTexcoordBindings][kGlslBindingNameLength];
	char m_colorNames[kGlslMaxColorBindings][kGlslBindingNameLength];
	uint8_t m_texcoordUsed[kGlslMaxTexcoordBindings];
	uint8_t m_colorUsed[kGlslMaxColorBindings];
};

struct GlslSamplerInfo
{
	char m_name[kGlslBindingNameLength];
};

struct GlslTranslateOptions
{
	GlslTranslateOptions() :
		m_semanticMode(kGlslModeShaderPair),
		m_lowPrecision(0),
		m_ffpShaderSupport(0),
		m_fixedAttributes(0),
		m_glslUbos(0),
		m_glslTextureSize(0),
		m_customBindings(0),
		m_customBindingCount(0)
	{
	}

	uint32_t m_semanticMode; // GlslSemanticMode
	uint32_t m_lowPrecision;
	uint32_t m_ffpShaderSupport;
	uint32_t m_fixedAttributes;
	uint32_t m_glslUbos;
	uint32_t m_glslTextureSize;
	const GlslSemanticBinding *m_customBindings;
	uint32_t m_customBindingCount;
};

struct GlslShaderUnitInput
{
	GlslShaderUnitInput() :
		m_stage(kGlslStageVertex),
		m_source(0),
		m_length(0)
	{
	}

	uint32_t m_stage; // kGlslStageVertex / kGlslStageFragment
	const char *m_source; // preprocessed GLSL
	uint32_t m_length;
};

struct GlslTranslatedUnit
{
	GlslTranslatedUnit() :
		m_sizedSamplerCount(0)
	{
	}

	String m_source; // Cg output
	GlslBindingsMap m_bindings;
	uint32_t m_sizedSamplerCount;
	GlslSamplerInfo m_sizedSamplers[kGlslMaxTextureUnits];
};

class GlslTranslator
{
public:

	GlslTranslator();
	~GlslTranslator();

	void reset();

	// Translates one unit (standalone) or a vertex+fragment pair. For unitCount == 2
	// the two units are translated in vertex-then-fragment order regardless of input
	// order, sharing the semantic binding map (VitaGL VGL_MODE_SHADER_PAIR behavior).
	bool translate(const GlslShaderUnitInput *units, uint32_t unitCount,
		const GlslTranslateOptions &options, GlslTranslatedUnit *outUnits);

	const String &getError() const
	{
		return m_error;
	}

	uint32_t getErrorLine() const
	{
		return m_errorLine;
	}

	const GlslBindingsMap &getBindings() const
	{
		return m_bindings;
	}

private:

	bool translateUnit(const GlslShaderUnitInput &unit, GlslTranslatedUnit *out);
	bool prependPreamble(const char *preprocessed, uint32_t preprocessedLength,
		bool isVertex, uint32_t *outPreambleLength, TextBuffer *work);
	void translateWithShaderPair(char *text, uint32_t stage, bool hasFrontFacing);
	void translateWithGlobal(char *text, uint32_t stage, bool hasFrontFacing);

	bool fail(const char *message);

	int32_t findExistingTexcoordBinding(const String &name) const;
	int32_t findExistingColorBinding(const String &name) const;
	int32_t reserveTexcoordBinding(const String &name);
	int32_t reserveColorBinding(const String &name);
	void assignTexcoordName(uint32_t index, const String &name);
	void assignColorName(uint32_t index, const String &name);
	void addCustomBinding(const String &name, int32_t index, uint32_t type);
	int32_t findCustomBinding(const String &name) const;
	void resolveBindingMarkers(TextBuffer *source);

	bool runPostPasses(TextBuffer *source, uint32_t preambleSize, bool isVertex,
		GlslTranslatedUnit *out);

	String m_error;
	uint32_t m_errorLine;
	GlslTranslateOptions m_options;
	GlslBindingsMap m_bindings;
	GlslSemanticBinding m_customBindings[kGlslMaxCustomBindings];
	uint32_t m_customBindingCount;
	char m_fixedAttributeNames[16][128];
	uint32_t m_fixedAttributeCount;
	GlslSamplerInfo m_sizedSamplers[kGlslMaxTextureUnits];
	uint32_t m_sizedSamplerCount;
	int32_t m_currentRefIndex;
	bool m_isFirstShader;
	bool m_precisionLow;
	uint32_t m_semanticMode;
};

} // namespace shader
} // namespace sgxl

#endif // SGXL_SHADERS_TRANSLATOR_GLSL_TRANSLATOR_H
