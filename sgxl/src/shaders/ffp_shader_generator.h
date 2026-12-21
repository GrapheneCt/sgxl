#ifndef SGXL_SHADERS_FFP_SHADER_GENERATOR_H
#define SGXL_SHADERS_FFP_SHADER_GENERATOR_H

#include "shaders/shader_types.h"

// sgxl shader subsystem - fixed-function pipeline (GL1) shader generation.
//
// The generator maps GL1 fixed-function state to a VitaGL-compatible FFP state mask
// (ffp.c:285-335 bit layout, ffp.c:600-751 mask assembly), selects the Cg source
// template set generated from that mask (translator/ffp_templates.*) and compiles the
// pair through the selected ShaderPipeline, never directly.

namespace sgxl {

class ShaderPipeline;

static const uint32_t kFfpMaxLights = 8u;
static const uint32_t kFfpMaxClipPlanes = 7u;
static const uint32_t kFfpMaxTextureUnits = 3u; // 2 in normal templates, 3 with ext templates
static const uint32_t kFfpDefaultProgramCacheSize = 256u;

// Values match VitaGL texenv_mode (shared.h:647-660): SUBTRACT (5) is not supported
// by the FFP generator, GL_COMBINE is 6.
enum FfpTextureEnvMode
{
	kFfpTexEnvModulate = 0,
	kFfpTexEnvDecal = 1,
	kFfpTexEnvBlend = 2,
	kFfpTexEnvAdd = 3,
	kFfpTexEnvReplace = 4,
	kFfpTexEnvSubtract = 5,
	kFfpTexEnvCombine = 6
};

// VitaGL shader_mask bit layout (32-bit variant, ffp.c:312-334).
struct FfpShaderMask
{
	uint32_t m_alphaTestMode : 3;
	uint32_t m_numTextures : 2;
	uint32_t m_hasColors : 1;
	uint32_t m_fogMode : 2;
	uint32_t m_clipPlanesNum : 3;
	uint32_t m_lightsNum : 4;
	uint32_t m_texEnvModePass0 : 3;
	uint32_t m_texEnvModePass1 : 3;
	uint32_t m_shadingMode : 1;
	uint32_t m_normalize : 1;
	uint32_t m_fixedMask : 3;
	uint32_t m_posFixedMask : 2;
	uint32_t m_pointSprite : 1;
	uint32_t m_fastPerspectiveCorrection : 1;
	uint32_t m_srgbMode : 1;
	uint32_t m_lighting : 1;
};

static const uint32_t kFfpVertexShaderMaskBits = 0xAFF07F38u;
static const uint32_t kFfpFragmentShaderMaskBits = 0xF03FF8FFu;

// Fog-mode encoding matching VitaGL fog_type (shared.h:546-551): DISABLED is 3, matching
// the "fog_mode < 3" template guards. Default GL1 state must use kFfpFogDisabled.
enum FfpFogModeValue
{
	kFfpFogLinear = 0,
	kFfpFogExp = 1,
	kFfpFogExp2 = 2,
	kFfpFogDisabled = 3
};

// Template family selected for a GL1 FFP state (mapping table rows).
enum FfpTemplateFamily
{
	kFfpTemplateUnlit = 0, // no lighting, no textures: flat/material colour triangle
	kFfpTemplateTextured = 1 // no lighting, 1-2 texture units (GL_MODULATE & friends)
};

// Which stage owns a generated parameter (used for reflection validation).
enum FfpBindingStage
{
	kFfpBindingVertex = 0,
	kFfpBindingFragment = 1
};

enum FfpBindingKind
{
	kFfpBindingAttribute = 0,
	kFfpBindingUniform = 1,
	kFfpBindingSampler = 2
};

// Attribute semantics the FFP generator understands (match backend FfpAttribute order).
enum FfpAttributeSemantic
{
	kFfpAttributePosition = 0,
	kFfpAttributeColor = 1,
	kFfpAttributeNormal = 2,
	kFfpAttributeTexCoord0 = 3,
	kFfpAttributeTexCoord1 = 4,
	kFfpAttributeTexCoord2 = 5,
	// Lighting stage 2 constant vertex attributes (material values, same for every vertex).
	kFfpAttributeDiffuse = 6,
	kFfpAttributeSpecular = 7,
	kFfpAttributeEmission = 8
};

// Uniform semantics: stable enum for the front end/backend; names are informational.
enum FfpUniformSemantic
{
	kFfpUniformMvp = 0,            // Jwvp (4x4, GL layout)
	kFfpUniformTextureMatrix = 1,  // Ktexmat[unit] (4x4 per enabled unit)
	kFfpUniformPointSize = 2,      // Mpoint_size
	kFfpUniformAlphaCut = 3,       // JalphaCut (0 disables the LESS alpha test)
	kFfpUniformTintColor = 4,      // LtintColor (has_colors == 0)
	kFfpUniformTextureSampler = 5, // tex[unit]
	kFfpUniformFogColor = 6,       // KfogColor
	kFfpUniformFogRange = 7,       // Mfog_range
	kFfpUniformFogFar = 8,         // Nfog_far
	kFfpUniformFogDensity = 9,     // Hfog_density
	// Lighting stage 2 uniforms (FFP template lighting section).
	kFfpUniformNormalMatrix = 10,  // Lnormal_mat (matches real VitaGL's sheared 3x3, float4[4])
	kFfpUniformGlobalAmbient = 11, // Flight_global_ambient
	kFfpUniformLightAmbient = 12,  // Alights_ambients[lights_num] (float4)
	kFfpUniformLightDiffuse = 13,  // Blights_diffuses[lights_num] (float4)
	kFfpUniformLightSpecular = 14, // Clights_speculars[lights_num] (float4)
	kFfpUniformLightPosition = 15, // Dlights_positions[lights_num] (float4)
	kFfpUniformLightAttenuation = 16, // Elights_attenuations[lights_num] (float3)
	kFfpUniformShininess = 17,     // Gshininess
	// Material values (per-draw constants, uploaded instead of per-vertex attributes).
	kFfpUniformMaterialDiffuse = 18,   // Qdiff
	kFfpUniformMaterialSpecular = 19,  // Rspec
	kFfpUniformMaterialEmission = 20   // Semission
};

static const uint32_t kFfpMaxDescriptorBindings = 40u;

// One generated parameter the front end/backend must bind: stage + kind + semantic +
// the exact GXP parameter name (as reported by the reflector) + layout hint.
struct FfpBindingDesc
{
	uint32_t m_stage;         // FfpBindingStage
	uint32_t m_kind;          // FfpBindingKind
	uint32_t m_semantic;      // FfpAttributeSemantic / FfpUniformSemantic
	uint32_t m_componentCount;
	uint32_t m_arrayCount;
	const char *m_gxpName;
};

enum FfpDescriptorFlag
{
	kFfpDescriptorSupported = 1u << 0,
	kFfpDescriptorHasTextures = 1u << 1,
	kFfpDescriptorHasVertexColors = 1u << 2
};

// Everything that influences generated fixed-function code (subset of GL1 state).
struct FfpStateSnapshot
{
	uint32_t m_alphaTestMode;
	uint32_t m_fogMode;
	uint32_t m_shadingMode;
	uint32_t m_pointSprite;
	uint32_t m_normalize;
	uint32_t m_lighting;
	uint32_t m_srgbMode;
	uint32_t m_fastPerspectiveCorrection;
	uint32_t m_hasColors;
	uint32_t m_fixedMask;
	uint32_t m_posFixedMask;
	uint32_t m_clipPlanesNum;
	uint32_t m_lightsNum;
	// Lighting stage 2 snapshot (same layout as FfpState::kg_maxLights data).
	float m_globalAmbient[4];
	float m_lightAmbient[8][4];
	float m_lightDiffuse[8][4];
	float m_lightSpecular[8][4];
	float m_lightPosition[8][4];
	float m_lightAttenuation[8][3];
	float m_materialAmbient[4];
	float m_materialDiffuse[4];
	float m_materialSpecular[4];
	float m_materialEmission[4];
	float m_materialShininess;
	uint32_t m_hasNormals;
	uint32_t m_numTextures;
	uint32_t m_texEnvMode[kFfpMaxTextureUnits];
	uint32_t m_combinerRaw[kFfpMaxTextureUnits]; // per-pass GL_COMBINE state (combiner_state.raw)
	uint64_t m_combinerMask;
	uint32_t m_wvpOnGpu;
	uint32_t m_isPointPrimitive;
	// GL_FIXED vertex colours (0 none, 3/4 component count) - vertex template conversion.
	uint32_t m_colorFixed;
	uint32_t m_reserved[3];
};

// Computed generator key: same mask -> identical Cg source.
struct FfpProgramMask
{
	uint32_t m_vertexMask;
	uint32_t m_fragmentMask;
	uint64_t m_combinerMask;
	uint32_t m_flags;
	uint32_t m_reserved;
	// Per-pass combiner_state.raw words: two GL_COMBINE programs can share the same
	// texture/env modes and combiner mask while differing in their combine function or
	// operand selection, so these words are part of the FFP program cache key.
	uint32_t m_combinerRaw[kFfpMaxTextureUnits];
};

// Mapping table result: GL1 FFP state -> template family + the attributes/uniforms the
// generated GXP will expose. No compilation happens here (fast enough for per-draw state
// classification); compileFfpProgram() consumes it. Unsupported state combinations
// return kShaderResultUnsupported and fill m_diagnostic with a human-readable reason.
struct FfpProgramDescriptor
{
	uint32_t m_structVersion;
	uint32_t m_flags; // FfpDescriptorFlag
	uint32_t m_templateFamily;
	uint32_t m_bindingCount;
	uint32_t m_reserved[4];
	FfpProgramMask m_mask;
	FfpBindingDesc m_bindings[kFfpMaxDescriptorBindings];
	char m_diagnostic[192];
};

enum FfpProgramMaskFlag
{
	kFfpMaskHasCombiner = 1u << 0,
	kFfpMaskHasClipPlanes = 1u << 1,
	kFfpMaskHasLights = 1u << 2,
	kFfpMaskHasTextures = 1u << 3
};

enum FfpGeneratorFlag
{
	kFfpGeneratorLowPrecision = 1u << 0,
	kFfpGeneratorDisableCombiner = 1u << 1
};

struct FfpShaderGeneratorConfig
{
	uint32_t m_structVersion;
	Allocator m_allocator;
	ShaderLogCallback m_log;
	void *m_logUserData;
	uint32_t m_flags;
	uint32_t m_reserved[3];
};

struct FfpProgramRequest
{
	uint32_t m_structVersion;
	uint32_t m_stage; // ShaderStage
	FfpProgramMask m_mask;
	const FfpStateSnapshot *m_state;
	ShaderCompileOptions m_options;
	uint32_t m_flags;
	uint32_t m_reserved[3];
};

class FfpShaderGenerator
{
public:

	virtual ~FfpShaderGenerator();

	virtual ShaderResult initialize(const FfpShaderGeneratorConfig &config) = 0;
	virtual void shutdown() = 0;

	virtual ShaderResult buildMask(const FfpStateSnapshot &state, uint32_t generatorFlags,
		FfpProgramMask *outMask) const = 0;
	virtual ShaderResult generate(const FfpProgramRequest &request,
		OwnedText *outSource) = 0;
	virtual void releaseSource(OwnedText &source) = 0;
	virtual uint32_t getVersion() const = 0;
	virtual const char *getCacheNamespace() const = 0;
};

// Default implementation. Allocated through the allocator and placement-constructed;
// destroy with destroyFfpShaderGenerator().
FfpShaderGenerator *createDefaultFfpShaderGenerator(const Allocator &allocator);
void destroyFfpShaderGenerator(FfpShaderGenerator *generator, const Allocator &allocator);

// --- GL1 FFP mapping table / program bridge ---------------------------------
//
// Supported state: lighting (up to kFfpMaxLights lights), fog, clip planes (up to
// kFfpMaxClipPlanes), point sprites, fixed-point positions/colours, numTextures 0..3,
// texture env modes MODULATE/DECAL/BLEND/ADD/REPLACE/GL_COMBINE (SUBTRACT is
// unsupported), alpha test modes 0..7, hasColors 0/1. Unsupported combinations return
// kShaderResultUnsupported and fill m_diagnostic.
//
//   state                                      -> family            -> GXP parameters
//   no textures (glColor/material; optionally lighting, fog, clip planes, point
//   sprite)                                      -> kFfpTemplateUnlit  -> VS: Nposition,
//     [Tnormals], Pcolor; uniforms Jwvp, Mpoint_size and, with lighting, Lnormal_mat
//     plus the light/material uniforms; FS: JalphaCut (with JalphaCut=0 the template's
//     LESS alpha test is disabled), fog uniforms
//   1-3 textures, modulate/decal/blend/add/replace/combine (optionally colours,
//   lighting, fog, clip planes, point sprite)
//                                               -> kFfpTemplateTextured -> VS: Nposition,
//     Otexcoord0[, Utexcoord1[, Vtexcoord2]], [Pcolor], [Tnormals]; uniforms Jwvp,
//     Ktexmat, Mpoint_size and, with lighting, Lnormal_mat plus the light/material
//     uniforms; FS: JalphaCut, tex[0..2], fog uniforms
//
// buildFfpProgramDescriptor() resolves the table without compiling.
ShaderResult buildFfpProgramDescriptor(const FfpStateSnapshot &state,
	uint32_t generatorFlags, FfpProgramDescriptor *outDescriptor);

// Checks that every descriptor binding exists in the compiled GXP reflection (used by
// compileFfpProgram(); exposed for tests). Returns kShaderResultOk on match, otherwise
// kShaderResultError with a diagnostic in outDescriptor->m_diagnostic.
ShaderResult validateFfpProgramReflection(const FfpProgramDescriptor &descriptor,
	const CompiledProgram &vertexProgram, const CompiledProgram &fragmentProgram,
	FfpProgramDescriptor *outDescriptor);

// Compiles one fixed-function state through the selected pluggable pipeline:
//   state -> descriptor/mask -> generate(vertex)+generate(fragment) -> ShaderPipeline
//   (language Cg, directly to the compiler stage, using the pipeline program cache)
//   -> reflection validation -> CompiledProgram pair.
// Unsupported state returns kShaderResultUnsupported with outDescriptor->m_diagnostic;
// pipeline compile failures return the pipeline result and the stage diagnostics are in
// the returned CompiledPrograms (m_diagnostics). The caller owns the programs and
// releases them with ShaderPipeline::releaseProgram().
ShaderResult compileFfpProgram(FfpShaderGenerator &generator, ShaderPipeline &pipeline,
	const FfpStateSnapshot &state, uint32_t generatorFlags,
	FfpProgramDescriptor *outDescriptor, FfpProgramMask *outMask,
	CompiledProgram *outVertex, CompiledProgram *outFragment);

// Backward-compatible convenience overload (no descriptor output): fills a local
// descriptor internally and reports unsupported states through outVertex diagnostics.
ShaderResult compileFfpProgram(FfpShaderGenerator &generator, ShaderPipeline &pipeline,
	const FfpStateSnapshot &state, uint32_t generatorFlags, FfpProgramMask *outMask,
	CompiledProgram *outVertex, CompiledProgram *outFragment);

} // namespace sgxl

#endif // SGXL_SHADERS_FFP_SHADER_GENERATOR_H
