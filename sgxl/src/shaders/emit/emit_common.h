#ifndef SGXL_SHADERS_EMIT_EMIT_COMMON_H
#define SGXL_SHADERS_EMIT_EMIT_COMMON_H

#include "shaders/program_layer.h"

// sgxl program emit layer - shared hardware encodings.
//
// Port of the small fixed pieces of the sanctioned ref/vita_re libgxm_es4
// reconstruction: usse.c (instruction headers, code-ref address encoding) and the
// attribute-format size table from features.c. All values are hardware encodings; keep
// them byte-exact and do not "clean up" the constants.

namespace sgxl {
namespace emit {

// USSE instruction size (EURASIA_USE_INSTRUCTION_SIZE).
static const uint32_t kUsseInstructionSize = 8u;

// USSE header instruction counts: the modern header is 4 instruction pairs (8 words)
// preceded by the program's own phase instruction; the old-SDK header is 3 pairs.
static const uint32_t kUsseHeaderWords = 8u;
static const uint32_t kUsseOldHeaderWords = 6u;

// GXM program trailer words appended after a patched program (program.c:664-669,
// usse_builder.c:264-273).
static const uint32_t kProgramTrailer = 0xdeadc0deu;
static const uint32_t kProgramTrailerVertex = 0xa50c0001u; // also unblended fragment
static const uint32_t kProgramTrailerBlend = 0xa50c0002u;

// End-of-program marker OR'ed into the last instruction's word 1
// (vertex_unpack.c GXM_USSE_END / usse_builder.c out[-1] |= 0x40000).
static const uint32_t kUsseEndOfProgram = 0x00040000u;

// gxmAttributeFormatGetSize() table (features.c): bytes per component by
// SceGxmAttributeFormat. UNTYPED_REG transfers whole words; the caller handles it.
uint32_t attributeFormatSize(uint32_t format);

// Encodes a byte position in a USSE heap into the hardware "code address" form used by
// GxmCodeRef.address (gxmCodeRefSetAddress, usse.c:11-14): bank in bits 24..31,
// instruction index in bank in bits 4..23.
GpuAddress usseCodeAddress(uint32_t positionBytes, uint32_t firstBank);

// Instruction index within the USSE bank (the low 23-bit position / 8), which is the
// value phase instructions and the unpack entry branch carry (program.c:680,
// usse_builder.c:222).
uint32_t usseInstructionIndex(uint32_t positionBytes);

// Writes the modern 4-pair USSE program header (usse.c:29-41) and returns the word count.
uint32_t writeUsseHeader(uint32_t *words);
// Writes the old-SDK 3-pair header (usse.c:17-26) and returns the word count.
uint32_t writeUsseOldHeader(uint32_t *words);
// Word count of the header selected by alignment (16 -> 8 words, 8 -> 6 words).
uint32_t usseHeaderWordCount(uint32_t usseAlignment);

// USSE task-control word of a fragment program (usse_builder.c:276-282), from the raw
// GXP programFlags bits (the normalized ProgramFlag mask does not carry these).
uint32_t fragmentTaskControl(uint32_t rawProgramFlags);

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_EMIT_COMMON_H
