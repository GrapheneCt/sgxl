#ifndef SGXL_SHADERS_EMIT_OUTPUT_FORMAT_H
#define SGXL_SHADERS_EMIT_OUTPUT_FORMAT_H

#include "shaders/emit/emit_buffer.h"
#include "shaders/program_layer.h"

// sgxl program emit layer - fragment output-register format conversion.
//
// Port of ref/vita_re/libgxm_es4/output_format.c. A fragment program declares its
// output in some format (normally half4); the patcher appends a short USSE sequence that
// converts it to the format the colour surface needs (gxmOutputFormatWriteConversion).
// Only programs that declare 4-component half4 output can be converted
// (libgxm-Overview p.55-56).

namespace sgxl {
namespace emit {

// Max instruction pairs one conversion can emit (CHAR4 writes two pairs).
static const uint32_t kMaxOutputConversionInstrs = 2u;

struct OutputFormatPlan
{
	uint32_t m_type; // ProgramParameterType after resolution
	uint32_t m_componentCount;
	uint32_t m_mode; // reference "mode": 1 = fits as-is, 2 = convert half4
};

// gxmOutputIsWide: 64-bit output register.
bool outputIsWide(uint32_t type, uint32_t componentCount);

// gxmOutputFormatResolve. Returns false when the requested format cannot be produced
// from the declared output format (blend/format combination unsupported).
bool resolveOutputFormat(uint32_t format, uint32_t declaredType, uint32_t declaredComponentCount,
	OutputFormatPlan *plan);

// gxmOutputFormatWriteConversion: writes the conversion instructions and updates the
// output type/component count to the requested format's. Returns the instruction count;
// 'secondary' is true when the caller wants the conversion emitted as the secondary
// variant (blend code follows).
uint32_t writeOutputConversion(uint32_t *code, uint32_t reg, uint32_t format,
	uint32_t *type, uint32_t *componentCount, bool secondary);

// Actual instruction count the conversion would write (dry-run through a local sink);
// used to size the fragment code block exactly like the reference instruction count.
uint32_t outputConversionInstructionCount(uint32_t format, uint32_t declaredType,
	uint32_t declaredComponentCount, bool secondary, uint32_t *resultType,
	uint32_t *resultComponentCount);

// gxmUsseWriteOutputMove: the plain move of the output register to the output buffer.
uint32_t writeOutputMove(uint32_t *code, uint32_t reg, bool wide);

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_OUTPUT_FORMAT_H
