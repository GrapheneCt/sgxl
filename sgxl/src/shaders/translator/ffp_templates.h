#ifndef SGXL_SHADERS_TRANSLATOR_FFP_TEMPLATES_H
#define SGXL_SHADERS_TRANSLATOR_FFP_TEMPLATES_H

#include <stdint.h>

// Fixed-function pipeline (GL1) Cg source template assets.
//
// Port of VitaGL source/shaders/ffp_v.h, ffp_f.h, ffp_ext_v.h, ffp_ext_f.h and
// tex_env.h. The strings are byte-identical to the reference because they are Cg
// source sprintf() format strings fed to SceShaccCg; only the documented %d/%s/%c
// placeholders are substituted. They are used by sgxl::FfpShaderGenerator (see
// ffp_shader_generator.h) and kept here so the translator assets are in one place.
//
// NOTE on printf format safety: the templates contain Cg text with '%' only in the
// documented placeholders, so passing them as the format string is safe (same usage
// as VitaGL's ffp.c).

namespace sgxl {
namespace ffp_templates {

// Number added to the env-mode id for GL_COMBINE passes: the fragment template maps
// pass functions with "#define passN_func texenv%d"; the combiner snippets from
// tex_env.h define texenv5<pass>, so the ids are 50, 51, 52.
static const uint32_t kCombinePassBase = 50;

// Vertex shader template, 2 texture coordinate units (VitaGL ffp_v.h).
// sprintf(dst, kFfpVertSrc, clip_planes_num, num_textures, has_colors, lights_num,
//   lighting, shading_mode, normalization, fixed_mode_mask, fixed_mode_pos,
//   calculate_wvp, interp)
extern const char *const kFfpVertSrc;

// Vertex shader template, 3 texture coordinate units (VitaGL ffp_ext_v.h).
// Same argument list as kFfpVertSrc.
extern const char *const kFfpExtVertSrc;

// Fragment shader template, 2 texture units (VitaGL ffp_f.h).
// sprintf(dst, kFfpFragSrc, texenv_shad, alpha_test_mode, num_textures, has_colors,
//   fog_mode, pass0_func_id, pass1_func_id, lights_num, lighting, shading_mode,
//   point_sprite, interp(fast_perspective_correction), srgb_mode)
extern const char *const kFfpFragSrc;

// Fragment shader template, 3 texture units (VitaGL ffp_ext_f.h).
// sprintf(dst, kFfpExtFragSrc, texenv_shad, alpha_test_mode, num_textures, has_colors,
//   fog_mode, pass0_func_id, pass1_func_id, pass2_func_id, lights_num, lighting,
//   shading_mode, point_sprite, interp, srgb_mode)
extern const char *const kFfpExtFragSrc;

// Texture environment snippets: each defines one texenvN() helper used by passN_func.
// Concatenate the ones referenced by the active env modes into the texenv_shad source
// passed as the first %s of the fragment templates.
extern const char *const kTexEnvModulateSrc; // texenv0
extern const char *const kTexEnvDecalSrc;    // texenv1
extern const char *const kTexEnvBlendSrc;    // texenv2
extern const char *const kTexEnvAddSrc;      // texenv3
extern const char *const kTexEnvReplaceSrc;  // texenv4

// GL_COMBINE snippet. Format: sprintf(dst, kCombineSrc, passIndex, rgbExpr, scaleChar,
//   passIndex, alphaExpr, scaleChar, passIndex) - see VitaGL setup_combiner_pass().
// 'scaleChar' is 'O' for pass 0, 'P' for pass 1, 'Q' for pass 2 (the
// <scaleChar>pass<N>_scale uniform name). It defines texenv5<passIndex>.
extern const char *const kCombineSrc;

// GL_COMBINE dot3-rgba variant, same argument list as kCombineSrc.
extern const char *const kCombineDot3RgbaSrc;

// GL_COMBINE expression composition tables (VitaGL tex_env.h calc_funcs/operands/
// op_modes). kCalcFuncs has 7 entries (GL_MODULATE, GL_ADD_SIGNED, GL_INTERPOLATE,
// GL_ADD, GL_REPLACE, GL_SUBTRACT, GL_DOT3_RGB); kOperands 4 (GL_TEXTURE,
// GL_CONSTANT, GL_PRIMARY_COLOR, GL_PREVIOUS); kOpModes 4 (GL_SRC_COLOR,
// GL_ONE_MINUS_SRC_COLOR, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA).
static const uint32_t kCalcFuncCount = 7;
static const uint32_t kOperandCount = 4;
static const uint32_t kOpModeCount = 4;
extern const char *const kCalcFuncs[kCalcFuncCount];
extern const char *const kOperands[kOperandCount];
extern const char *const kOpModes[kOpModeCount];

} // namespace ffp_templates
} // namespace sgxl

#endif // SGXL_SHADERS_TRANSLATOR_FFP_TEMPLATES_H
