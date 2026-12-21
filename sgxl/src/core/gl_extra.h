#ifndef SGXL_CORE_GL_EXTRA_H
#define SGXL_CORE_GL_EXTRA_H

#include "core/objects.h"
#include "utils/common_types.h"

// Additional GL front-end state/introspection helpers (host-testable).
//
// Covers the compatibility batch that does not touch rendering internals:
//  * constant vertex attributes (GL current attribute value, used when the array for an
//    index is disabled) and the glGetVertexAttrib* query mapping,
//  * GL1 texture environment state (mode/combine/colour per unit; consumed by the FFP
//    combiner and env-colour uniforms),
//  * glGetActiveAttrib/glGetActiveUniform name/size/type extraction from
//    ProgramReflection (consistent with glGetAttribLocation/glGetUniformLocation).
// The GL context wraps these; host tests (tests/host/frontend_glext_test.cpp) cover
// the state store and reflection mapping without the Vita SDK.

namespace sgxl {

// GL_OES_point_sprite coordinate replacement (per texture unit, applied to the active unit).
#ifndef GL_COORD_REPLACE_OES
#define GL_COORD_REPLACE_OES 0x8862u
#endif

static const uint32_t kTexEnvMaxUnits = 3u;

struct TexEnvUnitState
{
	uint32_t m_mode;          // GL_MODULATE default
	uint32_t m_combineRgb;    // GL_COMBINE_RGB function (GL_MODULATE default)
	uint32_t m_combineAlpha;  // GL_COMBINE_ALPHA function
	uint32_t m_srcRgb[3];     // GL_SRC0_RGB..SRC2_RGB (GL_TEXTURE/PRIMARY/PREVIOUS/CONSTANT)
	uint32_t m_srcAlpha[3];   // GL_SRC0_ALPHA..SRC2_ALPHA
	uint32_t m_operandRgb[3]; // GL_OPERAND0_RGB..OPERAND2_RGB
	uint32_t m_operandAlpha[3];
	uint32_t m_rgbScale;      // GL_RGB_SCALE (1/2/4)
	uint32_t m_alphaScale;    // GL_ALPHA_SCALE (1/2/4)
	float m_color[4];         // GL_TEXTURE_ENV_COLOR
	uint32_t m_coordReplace;  // GL_POINT_SPRITE_OES/GL_COORD_REPLACE_OES for this unit
};

struct TexEnvStateStore
{
	TexEnvUnitState m_units[kTexEnvMaxUnits];
};

void resetTexEnvState(TexEnvStateStore *store);
bool setTexEnvIntegerState(TexEnvStateStore *store, uint32_t unit, uint32_t pname, int32_t value);
bool setTexEnvColorState(TexEnvStateStore *store, uint32_t unit, const float color[4]);
bool getTexEnvIntegerState(const TexEnvStateStore &store, uint32_t unit, uint32_t pname,
	int32_t *value);
bool getTexEnvColorState(const TexEnvStateStore &store, uint32_t unit, float color[4]);

// Encodes one unit's GL_COMBINE state into the VitaGL combiner_state.raw word layout
// (shared.h:572-590; decoded by sgxl's FFP generator). Raw GL enums are mapped to the
// VitaGL calc-func / operand / op-mode indices.
bool encodeTexEnvCombiner(const TexEnvUnitState &state, uint32_t *outRaw);

// GL_RGB_SCALE / GL_ALPHA_SCALE for one unit as the fragment template's float2
// (x = rgb scale, y = alpha scale).
bool getTexEnvCombineScale(const TexEnvStateStore &store, uint32_t unit, float out[2]);

// Writes the constant (current) value for attribute `index` into the VAO attribute slot;
// attributes without an enabled array use this value (m_usesFixedValue/m_fixedValue).
bool setConstantVertexAttribute(VertexAttributeState *attributes, uint32_t attributeCount,
	uint32_t index, uint32_t components, const float *values);

// glGetVertexAttribfv/iv/pointerv mapping for one attribute:
//  * integer pnames (ENABLED/SIZE/STRIDE/TYPE/NORMALIZED) fill integerOut,
//  * CURRENT_VERTEX_ATTRIB fills floatOut[4],
//  * POINTER fills pointerOut (null for VBO-backed/disabled-array states).
bool queryVertexAttribute(const VertexAttributeState &attribute, uint32_t pname,
	int32_t *integerOut, float *floatOut, const void **pointerOut);

// glGetActiveAttrib/glGetActiveUniform reflection extraction. Name is truncated to
// `nameCapacity` (including NUL); `length` receives the written name length.
bool fillActiveAttribute(const ProgramReflection &reflection, uint32_t index,
	char *name, uint32_t nameCapacity, int32_t *size, uint32_t *glType, int32_t *length);
bool fillActiveUniform(const ProgramReflection &reflection, uint32_t index,
	char *name, uint32_t nameCapacity, int32_t *size, uint32_t *glType, int32_t *length);

} // namespace sgxl

#endif // SGXL_CORE_GL_EXTRA_H
