#ifndef SGXL_SHADERS_EMIT_VARIANT_PLAN_H
#define SGXL_SHADERS_EMIT_VARIANT_PLAN_H

#include "shaders/program_layer.h"

// sgxl program emit layer - variant planning and validation.
//
// Turns a registered program + a variant descriptor into the exact emission plan the
// code/PDS builders consume: resolved output format, blend plan, instruction counts,
// PDS sizes, DMS word and the per-draw patch table. The validation rules are a port of
// sceGxmShaderPatcherCreateVertexProgram/CreateFragmentProgram from the sanctioned
// ref/vita_re libgxm_es4 reconstruction (shader_patcher.c:1001-1638, program.c:584-644,
// vertex_unpack.c, output_format.c, blending.c); SDK doc citations are the libgxm
// Overview pp.15-18,54-56.

namespace sgxl {
namespace emit {

// Planning failure classes (the caller maps them to ShaderResult).
enum PlanResult
{
	kPlanOk = 0,
	kPlanInvalidArgument,
	kPlanUnsupported,
	kPlanOutOfMemory
};

struct VertexEmitPlan
{
	uint32_t m_primaryInstructions;
	uint32_t m_unpackInstructions;
	uint32_t m_unpackBytes;
	uint32_t m_codeInstructions; // unpack + primary + trailer instructions
	uint32_t m_pdsSizeBytes;
	uint32_t m_pdsDataSizeBytes;
	uint32_t m_patchCount;
	ProgramStreamPatch m_patches[kMaxVertexAttributes];
	uint32_t m_dmsWord;
	uint32_t m_maxInputInstancesPerTask;
	uint32_t m_maxVerticesPerPartition;
	uint32_t m_taskControl;
	uint32_t m_streamMask;
	uint32_t m_flags;
};

struct FragmentEmitPlan
{
	uint32_t m_primaryInstructions;
	uint32_t m_phaseCount;

	// Output-format resolution. m_outputCount is the reference "outputCount"
	// contribution (mode 1 or 2), not the actual instruction count written.
	uint32_t m_outputFormat;
	uint32_t m_outputType;
	uint32_t m_outputComponents;
	uint32_t m_outputCount;
	uint32_t m_declaredOutputRegister;
	bool m_appendOutput;

	// Blend resolution.
	BlendState m_blend;
	bool m_hasBlendInfo;
	uint32_t m_blendInstructions;
	bool m_appendBlend; // blend code is emitted (merged or own phase)
	bool m_phased;
	uint32_t m_samples;
	bool m_keepsDestination;
	uint32_t m_blendMode; // 0 none, 1 merged into output write, 2 own phase

	uint32_t m_codeInstructions; // reserved instruction count (reference formula)
	uint32_t m_pdsSizeBytes;
	uint32_t m_pdsDataSizeBytes;
	uint32_t m_dmsWord;
	uint32_t m_ispFlags;
	uint32_t m_passFlags;
	uint32_t m_pdsFlags;
	uint32_t m_fragmentProgramEnable;
	uint32_t m_variantFlags;
	uint32_t m_texCoordRemap[kMaxFragmentTexCoords];
	uint32_t m_vertexLinkProgram;
};

// Validates the layout against the vertex program inputs and fills the emission plan.
PlanResult planVertexVariant(const CompiledProgram &program, const VertexLayoutDesc &layout,
	uint32_t usseRegisterCount, uint32_t usseAlignment, VertexEmitPlan *plan);

// Validates the fragment descriptor and fills the emission plan. 'vertexLink' is the
// reflection of the registered vertex program to link with (texcoord remap); may be null
// when the fragment program's texture coordinates are contiguous from TEXCOORD0.
PlanResult planFragmentVariant(const CompiledProgram &program, const FragmentVariantDesc &desc,
	const ReflectionMetadata *vertexLink, uint32_t usseRegisterCount, FragmentEmitPlan *plan);

// Deterministic variant cache keys.
uint64_t hashVertexLayout(const VertexLayoutDesc &layout);
uint64_t hashFragmentVariant(const FragmentVariantDesc &desc);

// gxmTexCoordRemap: which vertex texture coordinate feeds each fragment texture
// coordinate (shader_patcher.c:1185-1210). vertexLink may be null.
void buildTexCoordRemap(uint32_t remap[kMaxFragmentTexCoords],
	const ReflectionMetadata *vertexLink);

// gxmBlendReadsDestination (blending.c:74-85): the emitted blend code needs the colour
// already in the output buffer.
bool blendReadsDestination(const BlendState &blend);

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_VARIANT_PLAN_H
