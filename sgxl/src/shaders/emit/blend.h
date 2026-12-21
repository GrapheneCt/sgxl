#ifndef SGXL_SHADERS_EMIT_BLEND_H
#define SGXL_SHADERS_EMIT_BLEND_H

#include "shaders/program_layer.h"

// sgxl program emit layer - fragment blending as USSE code.
//
// Port of ref/vita_re/libgxm_es4/blending.c and blend_code_u8.c. On SGX the blend
// equation is shader code, not state (libgxm-Overview p.16,18); the shader patcher
// appends it to the fragment program. The 8-bit (uchar4) path is implemented; half4
// (float16) blend programs are unsupported (kBlendUnsupported).

namespace sgxl {
namespace emit {

static const uint32_t kBlendUnsupported = 0xFFFFFFFFu;

// gxmBlendInfoIsActive: the colour or alpha function is set.
bool blendIsActive(const BlendState &blend);

// The first word of the reference SceGxmBlendInfo (libgxm stores it in the program
// trailer when blending is appended).
uint32_t blendPackedWord(const BlendState &blend);

// gxmBlendIsPassThrough: the blend equation changes nothing (the reference then clears
// the blend info and emits no blend code).
bool blendIsPassThrough(const BlendState &blend);

// gxmBlendNeedsDestination: the result reads the colour already in the output buffer.
bool blendNeedsDestination(const BlendState &blend);

// gxmBlendKeepsDestination: colour and alpha keep the destination (the patcher may let
// later phases end early).
bool blendKeepsDestination(const BlendState &blend);

// gxmBlendGetInstructionCount (blend_code_u8.c semantics). Returns kBlendUnsupported for
// half4 outputs (float16 blend programs are unsupported).
uint32_t blendInstructionCount(const BlendState &blend, uint32_t outputType);

// gxmBlendWriteCode for uchar4 outputs; returns the instruction count written.
uint32_t blendWriteCode(uint32_t *code, uint32_t reg, const BlendState &blend,
	uint32_t outputType, uint32_t outputComponentCount);

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_BLEND_H
