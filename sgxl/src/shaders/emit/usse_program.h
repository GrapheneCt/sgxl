#ifndef SGXL_SHADERS_EMIT_USSE_PROGRAM_H
#define SGXL_SHADERS_EMIT_USSE_PROGRAM_H

#include "shaders/emit/emit_buffer.h"
#include "shaders/emit/variant_plan.h"
#include "shaders/program_layer.h"

// sgxl program emit layer - USSE program assembly.
//
// Port of ref/vita_re/libgxm_es4/program.c (vertex code, secondary code) and
// usse_builder.c (fragment code). Produces the final per-variant USSE images:
//
//   vertex:   [unpack code with phase+header][primary code][trailer]
//             entry branch patched to the primary program entry
//   fragment: [primary code][output conversion][optional blend][trailer]
//             phase instructions retargeted and, for multi-phase/translucency, an extra
//             phase inserted exactly like the reference
//   secondary: [phase+header][secondary code] (or the empty program when there is none)
//
// Every produced image ends with the GXM trailer words; the address reported is the
// hardware code-ref address the PDS task-control words must carry (bank in bits 24..31,
// instruction index in bits 4..23).

namespace sgxl {
namespace emit {

struct VertexCodeResult
{
	GpuAddress m_codeAddress; // what the PDS state command / task control points at
	uint32_t m_taskControl;
	uint32_t m_instructionCount; // whole image (including the reference's spare room)
	uint32_t m_unpackOffset; // buffer byte offset of the unpack sequence
	uint32_t m_unpackInstructions;
	uint32_t m_primaryOffset; // buffer byte offset of the primary code
	GpuAddress m_entryAddress; // primary entry address (patched into the unpack branch)
};

struct SecondaryCodeResult
{
	GpuAddress m_codeAddress;
	uint32_t m_taskControl;
	uint32_t m_instructionCount;
	uint32_t m_offset;
};

struct FragmentCodeResult
{
	GpuAddress m_codeAddress; // entry address (first phase)
	uint32_t m_taskControl;
	uint32_t m_instructionCount; // reserved image size in instructions
	uint32_t m_primaryOffset;
};

bool buildVertexCode(CodeBuffer &buffer, const CompiledProgram &program,
	const VertexLayoutDesc &layout, const VertexEmitPlan &plan, uint32_t usseAlignment,
	uint32_t usseFirstBank, uint32_t programTag, VertexCodeResult *outResult);

// Instruction count reserved for the secondary program image (0 when the program has no
// secondary code: the reference emits the empty program instead).
uint32_t secondaryCodeInstructionCount(const CompiledProgram &program, uint32_t usseAlignment);

bool buildSecondaryCode(CodeBuffer &buffer, const CompiledProgram &program,
	uint32_t usseAlignment, uint32_t usseFirstBank, SecondaryCodeResult *outResult);

bool buildFragmentCode(CodeBuffer &buffer, const CompiledProgram &program,
	const FragmentEmitPlan &plan, uint32_t usseAlignment, uint32_t usseFirstBank,
	uint32_t programTag, FragmentCodeResult *outResult);

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_USSE_PROGRAM_H
