#ifndef SGXL_CORE_FFP_TYPES_H
#define SGXL_CORE_FFP_TYPES_H

#include "shaders/shader_types.h"
#include "utils/common_types.h"

// Plain FFP render-path value types shared between the GL context, the host-testable
// program cache (ffp_path.h) and the generator bridge (ffp_generator_bridge.h).
//
// This header intentionally has no backend_api.h dependency: the generator headers and
// backend_api.h both declare kFfpAttribute* enums in namespace sgxl, so a translation
// unit must never include both. The bridge TU owns the generator/shader-pipeline
// includes; the context/cache TUs own backend_api.h. These PODs are the seam.

namespace sgxl {

// Everything in the GL1 state that influences the generated fixed-function code (the
// subset of FfpStateSnapshot the front end fills; the bridge copies it field by field).
struct FfpState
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
	// Lighting stage 2: compacted light data (enabled lights only, in GL light order) plus the
	// light-model global ambient and the FRONT material values. Uploaded as the FFP template's
	// lights/material uniform arrays and constant vertex attributes.
	static const uint32_t kg_maxLights = 8u;
	float m_globalAmbient[4];
	float m_lightAmbient[kg_maxLights][4];
	float m_lightDiffuse[kg_maxLights][4];
	float m_lightSpecular[kg_maxLights][4];
	float m_lightPosition[kg_maxLights][4];
	float m_lightAttenuation[kg_maxLights][3];
	float m_materialAmbient[4];
	float m_materialDiffuse[4];
	float m_materialSpecular[4];
	float m_materialEmission[4];
	float m_materialShininess;
	// 1 when vertex normals are available (normal array enabled or immediate-mode normals
	// were set); lighting programs bind the Tnormals attribute only in that case, otherwise
	// the current normal is used as a constant attribute.
	uint32_t m_hasNormals;
	uint32_t m_numTextures;
	uint32_t m_texEnvMode[3];
	uint32_t m_combinerRaw[3];
	uint64_t m_combinerMask;
	uint32_t m_wvpOnGpu;
	// 1 when the draw is a GL_POINTS primitive: such draws must use the runtime-compiled
	// FFP program (the precompiled flat GXP bakes a constant PSIZE and would render 1 px).
	uint32_t m_isPointPrimitive;
	// GL_FIXED vertex colours: 0 = float colours, 3/4 = fixed 16.16 colour arrays of that
	// component count (vertex template converts them via the bit_cast path).
	uint32_t m_colorFixed;
};

// Stable program cache key: the VitaGL-compatible per-stage shader masks plus the
// combiner mask/flags, flattened to words so this header stays generator-header-free.
// (Computed by the generator bridge from FfpProgramMask; see ffp_generator_bridge.h.)
struct FfpProgramKey
{
	uint32_t m_words[8];
};

inline bool ffpProgramKeysEqual(const FfpProgramKey &left, const FfpProgramKey &right)
{
	for (uint32_t i = 0; i < 8; i++)
	{
		if (left.m_words[i] != right.m_words[i])
		{
			return false;
		}
	}
	return true;
}

typedef void *(*FfpAllocFn)(void *userData, uint32_t size, uint32_t alignment);
typedef void (*FfpFreeFn)(void *userData, void *pointer);

} // namespace sgxl

#endif // SGXL_CORE_FFP_TYPES_H
