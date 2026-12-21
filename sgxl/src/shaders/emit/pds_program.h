#ifndef SGXL_SHADERS_EMIT_PDS_PROGRAM_H
#define SGXL_SHADERS_EMIT_PDS_PROGRAM_H

#include "shaders/emit/emit_buffer.h"
#include "shaders/program_layer.h"

// sgxl program emit layer - PDS (Programmable Data Sequencer) programs.
//
// Port of ref/vita_re/libgxm_es4/pds_sce.c. The PDS fetches a program's inputs before the
// USSE runs: vertex attributes from the streams (with de-indexing / instancing), fragment
// iterators and texture fetches. The instruction words are hardware encodings.
//
// Each PDS program is a data segment (the constants/patches the PDS reads) followed by
// the instruction words; the task-control block at the end of the data segment carries
// the USSE program address and task control. The vertex program's data segment is
// patched per draw with the stream addresses (ProgramStreamPatch / patchVertexStreams).

namespace sgxl {
namespace emit {

struct PdsProgram
{
	uint32_t m_dataSizeBytes; // data segment (VdmEncoder/PDS state command size)
	uint32_t m_totalSizeBytes; // data + instruction words
	uint32_t m_offset; // offset in the buffer
	GpuAddress m_address; // GPU address of the data segment
	uint32_t m_instructionAddress; // GPU address of the first PDS instruction
};

// gxmPdsVertexProgramSize: total size of the vertex PDS program.
uint32_t vertexPdsSizeBytes(uint32_t attributeCount, const VertexStreamDesc *streams,
	uint32_t streamCount, uint32_t *outDataSizeBytes, bool instanced, bool indexed);

// gxmPdsBuildVertexProgram. Patches are filled with where each attribute's stream address
// goes in the data segment (patchVertexStreams does the per-draw patch).
bool buildVertexPds(CodeBuffer &buffer, const VertexAttributeDesc *attributes,
	uint32_t attributeCount, const VertexStreamDesc *streams, uint32_t streamCount,
	GpuAddress codeAddress, uint32_t taskControl, uint32_t instanceData, uint32_t indexData,
	bool instanced, bool indexed, PdsProgram *outProgram, ProgramStreamPatch *patches,
	uint32_t *outPatchCount);

// Per-draw: data[patches[i].m_dataWord] = streamAddresses[stream] + byteOffset
// (gxmPdsPatchAttributes, pds_sce.c:288-295).
void patchVertexStreams(uint32_t *data, const ProgramStreamPatch *patches, uint32_t patchCount,
	const GpuAddress *streamAddresses);

// gxmPdsFragmentProgramSize: total size of the fragment PDS program skeleton.
uint32_t fragmentPdsSizeBytes(const ProgramFragmentInput *inputs, uint32_t inputCount,
	uint32_t *outDataSizeBytes);

// gxmPdsBuildFragmentProgram with no bound textures: the skeleton the draw path copies and
// patches with the current texture control words (context_flush.c:242-264).
bool buildFragmentPds(CodeBuffer &buffer, const ProgramFragmentInput *inputs, uint32_t inputCount,
	const uint32_t *texCoordRemap, GpuAddress codeAddress, uint32_t taskControl,
	PdsProgram *outProgram);

// gxmPdsSimpleProgramSize: the per-draw secondary PDS block (uniform DMA list + USSE code
// reference) for 'dmaCount' program DMA entries.
uint32_t secondaryPdsSizeBytes(uint32_t dmaCount, uint32_t *outDataSizeBytes);

// gxmProgramWriteDmaBlock: writes the per-draw secondary PDS block. uniformBuffers is the
// context's array of 16 uniform-buffer GPU addresses (index 14 is the default buffer).
// Returns the number of words written.
uint32_t writeSecondaryPdsBlock(uint32_t *words, uint32_t wordCapacity,
	const ProgramSecondaryDmaEntry *entries, uint32_t dmaCount,
	const GpuAddress *uniformBuffers, GpuAddress secondaryCodeAddress,
	uint32_t secondaryTaskControl, PdsProgram *outProgram);

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_PDS_PROGRAM_H
