#ifndef SGXL_SHADERS_PROGRAM_LAYER_H
#define SGXL_SHADERS_PROGRAM_LAYER_H

#include "shaders/shader_pipeline.h"

// sgxl backend - program/emit layer interface (replaces the SceGxm shader patcher).
//
// DESIGN: docs/design/drafts/program_layer.h. The layer:
//   * registers, copies, validates and refcounts compiled programs;
//   * places USSE code and PDS programs and emits entry/phase patches, vertex unpack,
//     output-format and u8 blend code (src/shaders/emit/);
//   * builds the per-kick program bundle (MTE state-copy job, terminate job,
//     pixel-event/EDM programs, background object, uniform DMA) the backend consumes;
//   * never parses GXP and never talks to a driver: it consumes the normalized
//     CompiledProgram/ReflectionMetadata contract and writes words into GPU-visible
//     buffers supplied by the backend through ProgramLayerConfig.
//
// HARDWARE WORD REFERENCE: the algorithms are a clean port of the sanctioned
// ref/vita_re libgxm_es4 reconstruction:
//   program.c (USSE code build), usse_builder.c (fragment code assembly),
//   output_format.c (output conversion), blending.c + blend_code_u8.c (blending),
//   vertex_unpack.c (attribute unpack), pds_sce.c (vertex/fragment PDS programs),
//   dms.c (USSE resource words), usse.c (headers / code-ref address encoding).
// Not implemented: f16 (half4) blending, the mask-update fragment program, GXP
// literal-buffer programs, and per-variant heap reclamation (destroyVariant drops
// bookkeeping only).
//
// HEAP CONTRACT: the backend gives the layer the CPU mirror and the GPU address of four
// GPU-visible heaps (vertex USSE, fragment USSE, vertex PDS, fragment PDS) plus an
// optional shared literal/scratch/thread buffer. The layer sub-allocates with a
// monotonic bump allocator; the provider resets the per-frame heap base around variant
// creation so per-frame programs do not exhaust the heaps.
//
// PLACEMENT NOTE: this file lives under src/shaders/ because the shader subsystem owns
// the emit layer; it has no dependency on src/backend and is host-testable.

namespace sgxl {

typedef uint32_t ProgramId;
typedef uint32_t VariantId;

static const ProgramId kInvalidProgramId = 0xFFFFFFFFu;
static const VariantId kInvalidVariantId = 0xFFFFFFFFu;

// Mirror of SceGxmOutputRegisterFormat (values match the official SDK header).
enum OutputRegisterFormat
{
	kOutputFormatDeclared = 0,
	kOutputFormatUChar4 = 1,
	kOutputFormatChar4 = 2,
	kOutputFormatUShort2 = 3,
	kOutputFormatShort2 = 4,
	kOutputFormatHalf4 = 5,
	kOutputFormatHalf2 = 6,
	kOutputFormatFloat2 = 7,
	kOutputFormatFloat = 8
};

enum MultisampleMode
{
	kMultisampleNone = 0,
	kMultisample2x = 1,
	kMultisample4x = 2
};

enum AttributeFormat
{
	kAttributeFormatU8 = 0,
	kAttributeFormatS8 = 1,
	kAttributeFormatU16 = 2,
	kAttributeFormatS16 = 3,
	kAttributeFormatU8N = 4,
	kAttributeFormatS8N = 5,
	kAttributeFormatU16N = 6,
	kAttributeFormatS16N = 7,
	kAttributeFormatF16 = 8,
	kAttributeFormatF32 = 9,
	kAttributeFormatUntyped = 10,
	// 16.16 fixed-point vertex data (GL_FIXED): 4 raw bytes per component. The PDS vertex
	// unpack code converts it to float (PVR GLES1 driver model, vertex_unpack.c):
	//   unpckf32 tmp0, PA[reg].i, S16, comp 2   (high 16, signed)
	//   unpckf32 PA[reg], PA[reg].i, U16, comp 0 (low 16, unsigned)
	//   mad PA[reg] = PA[reg] * (1/65536) + tmp0
	// which needs 3 USSE instructions and one temp per component.
	kAttributeFormatFixed = 11
};

enum IndexSource
{
	kIndexSource16Bit = 0x00000000u,
	kIndexSource32Bit = 0x00000001u,
	kIndexSourceInstance16Bit = 0x00000002u,
	kIndexSourceInstance32Bit = 0x00000003u
};

enum BlendFunc
{
	kBlendFuncNone = 0,
	kBlendFuncAdd = 1,
	kBlendFuncSubtract = 2,
	kBlendFuncReverseSubtract = 3,
	kBlendFuncMin = 4,
	kBlendFuncMax = 5
};

enum BlendFactor
{
	kBlendFactorZero = 0,
	kBlendFactorOne = 1,
	kBlendFactorSrcColor = 2,
	kBlendFactorOneMinusSrcColor = 3,
	kBlendFactorSrcAlpha = 4,
	kBlendFactorOneMinusSrcAlpha = 5,
	kBlendFactorDstColor = 6,
	kBlendFactorOneMinusDstColor = 7,
	kBlendFactorDstAlpha = 8,
	kBlendFactorOneMinusDstAlpha = 9,
	kBlendFactorSrcAlphaSaturate = 10,
	kBlendFactorDstAlphaSaturate = 11
};

enum ColorMask
{
	kColorMaskR = 1u << 0,
	kColorMaskG = 1u << 1,
	kColorMaskB = 1u << 2,
	kColorMaskA = 1u << 3,
	kColorMaskRGBA = 0xFu
};

struct BlendState
{
	uint32_t m_enable;
	uint32_t m_colorFunc;
	uint32_t m_alphaFunc;
	uint32_t m_colorSrc;
	uint32_t m_colorDst;
	uint32_t m_alphaSrc;
	uint32_t m_alphaDst;
	uint32_t m_colorMask;
	uint32_t m_reserved[2];
};

struct ProgramLayerConfig
{
	uint32_t m_structVersion;
	void *m_driver; // opaque backend driver pointer; the emit layer never uses it
	Allocator m_allocator;

	// GPU-visible USSE code heaps (vertex programs / fragment programs). The CPU
	// pointer is the host mirror the layer writes through; the GPU address is what
	// the emitted code-ref/task-control words encode.
	uint8_t *m_vertexUsseCpu;
	GpuAddress m_vertexUsseBase;
	uint32_t m_vertexUsseSize;
	uint32_t m_vertexUsseFirstBank; // USSE bank the heap starts in (0 normally)

	uint8_t *m_fragmentUsseCpu;
	GpuAddress m_fragmentUsseBase;
	uint32_t m_fragmentUsseSize;
	uint32_t m_fragmentUsseFirstBank; // 4 normally (banks 4..7 are fragment USSE)

	// GPU-visible PDS program heaps (PDS control words + data segment).
	uint8_t *m_vertexPdsCpu;
	GpuAddress m_vertexPdsBase;
	uint32_t m_vertexPdsSize;

	uint8_t *m_fragmentPdsCpu;
	GpuAddress m_fragmentPdsBase;
	uint32_t m_fragmentPdsSize;

	// Shared GPU-visible buffer for literal buffers / scratch / thread data.
	uint8_t *m_bufferMemoryCpu;
	GpuAddress m_bufferMemoryBase;
	uint32_t m_bufferMemorySize;

	uint32_t m_usseRegisterCount; // driverState[42]; 0 = default 512
	uint32_t m_usseAlignment; // 0 = default 16; 8 for the old-SDK USSE header

	uint32_t m_maxRegisteredPrograms;
	uint32_t m_maxVariants;
	uint32_t m_supportedOutputFormats; // bitmask of 1 << OutputRegisterFormat
	uint32_t m_supportedMsaaModes; // bitmask of 1 << MultisampleMode
	uint32_t m_flags;
	uint32_t m_reserved[3];
};

enum ProgramLayerFlag
{
	kProgramLayerReusePrograms = 1u << 0,
	kProgramLayerUseVramForUsse = 1u << 1,
	kProgramLayerDebugDump = 1u << 2,
	kProgramLayerOldUsseHeader = 1u << 3 // 8-byte USSE alignment, short header
};

static const uint32_t kMaxVertexAttributes = 16u;
static const uint32_t kMaxVertexStreams = 16u;
static const uint32_t kMaxFragmentInputs = 64u;
static const uint32_t kMaxFragmentTexCoords = 10u;

struct VertexAttributeDesc
{
	uint32_t m_registerIndex;
	uint32_t m_streamIndex;
	uint32_t m_byteOffset;
	uint32_t m_format;
	uint32_t m_componentCount;
	uint32_t m_reserved;
};

struct VertexStreamDesc
{
	uint32_t m_strideBytes;
	uint32_t m_indexSource;
};

struct VertexLayoutDesc
{
	uint32_t m_structVersion;
	VertexAttributeDesc m_attributes[kMaxVertexAttributes];
	uint32_t m_attributeCount;
	VertexStreamDesc m_streams[kMaxVertexStreams];
	uint32_t m_streamCount;
	uint64_t m_layoutHash;
	uint32_t m_flags;
	uint32_t m_reserved;
};

struct FragmentVariantDesc
{
	uint32_t m_structVersion;
	uint32_t m_outputFormat;
	uint32_t m_msaaMode;
	uint32_t m_flags;
	BlendState m_blend;
	ProgramId m_vertexLinkProgram;
	uint32_t m_reserved[2];
};

enum FragmentVariantFlag
{
	kFragmentVariantFloatTarget = 1u << 0,
	kFragmentVariantDepthOnly = 1u << 1,
	kFragmentVariantMsaaTranslucent = 1u << 2,
	kFragmentVariantNoColor = 1u << 3,
	kFragmentVariantNoColorOutput = 1u << 4,
	kFragmentVariantNativeColor = 1u << 5,
	kFragmentVariantProgrammableBlend = 1u << 6
};

// Where one vertex attribute address goes in the vertex PDS data segment; the draw
// path patches data[m_dataWord] = streamAddress + m_byteOffset (pds_sce.c semantics).
struct ProgramStreamPatch
{
	uint32_t m_streamIndex;
	uint32_t m_byteOffset;
	uint32_t m_dataWord;
};

// Everything the draw path needs to emit VDM/PDS/kick words for one variant.
struct ProgramVariantInfo
{
	uint32_t m_structVersion;
	uint32_t m_stage; // ShaderStage
	uint32_t m_flags; // variant flags (FragmentVariantFlag / class flags)
	uint32_t m_reserved0;

	// USSE microcode (absolute GPU addresses as the driver takes them).
	GpuAddress m_primaryCodeAddress;
	uint32_t m_primaryInstructionCount;
	GpuAddress m_secondaryCodeAddress;
	uint32_t m_secondaryInstructionCount;

	// PDS programs (GPU addresses) and their data segment sizes in bytes.
	GpuAddress m_pdsProgramAddress;
	uint32_t m_pdsDataSizeBytes;
	uint32_t m_pdsTotalSizeBytes; // data segment + PDS instructions
	uint32_t m_pdsBlockAlignment; // 16
	GpuAddress m_secondaryPdsAddress;
	uint32_t m_secondaryPdsDataSizeBytes;

	// PDS task-control words: [0] USSE code ref for the primary program, [1] task
	// control, [2] reserved (the reference keeps a 3-word GxmCommandBlock state).
	uint32_t m_taskControl[3];
	uint32_t m_dmsWord;
	// Vertex variants: per-program DMS values for the VDM index-list primitive packet
	// (gxm GxmDmsInfo; the packet must not hard-code them).
	uint32_t m_maxInputInstancesPerTask;
	uint32_t m_maxVerticesPerPartition;

	// Register budget, from reflection.
	uint32_t m_tempRegisterCount;
	uint32_t m_primaryRegisterCount;
	uint32_t m_secondaryRegisterCount;

	// Fragment variants only: how output/blending is resolved.
	uint32_t m_outputFormat;
	uint32_t m_msaaMode;
	uint32_t m_blendMode; // 0 = none, 1 = merged output phase, 2 = own phase
	uint32_t m_phaseCount;

	// Fragment program enable for the ISP state (0 = depth-only / no colour effect).
	uint32_t m_fragmentProgramEnable;

	// -------------------------------------------------------------------
	// Draw-path emission inputs (the backend kick/VDM path consumes these and must
	// not re-derive them).
	// -------------------------------------------------------------------
	GpuAddress m_codeEntryAddress; // USSE entry the PDS state command points at
	uint32_t m_codeInstructionCount; // total instructions placed for this variant
	uint32_t m_secondaryPdsSizeBytes; // whole per-draw uniform DMA block size
	uint32_t m_streamMask; // streams used by the attributes (bit per stream)
	uint32_t m_attributeCount;
	uint32_t m_streamCount;
	uint32_t m_attributePayloadBytes; // PDS attribute DMA payload (kick::PrimitiveInput pas)
	const ProgramStreamPatch *m_streamPatches; // borrowed, variant lifetime
	uint32_t m_streamPatchCount;
	uint32_t m_texCoordRemap[kMaxFragmentTexCoords]; // fragment: texcoord selectors
	uint32_t m_ispFlags; // fragment: ISP control bits of the program
	uint32_t m_passFlags; // fragment: GXM_PASS_* equivalent (translucency/MSAA)
	uint32_t m_vertexLinkProgram; // fragment: linked registered vertex program
	// Fragment sampler mapping (GXP textureIndex per sampled fragment input, in input
	// order). m_textureIndices[i] = texture unit U sampled by fragment input i.
	static const uint32_t kMaxFragmentSamplers = 16u;
	// GXM fragment input table (ALL inputs, GXP order): non-sampled inputs (word&0xF == 0xF,
	// e.g. SPRITECOORD) get an iterator-only DOUTI entry, sampled inputs additionally get a
	// texture fetch. This mirrors gxmPdsBuildFragmentProgram in the GXM reference driver.
	static const uint32_t kMaxFragmentInputs = 32u;
	uint32_t m_textureIndexCount;
	uint32_t m_textureIndices[kMaxFragmentSamplers];
	uint32_t m_iteratorBits[kMaxFragmentSamplers];
	uint32_t m_samplerBits[kMaxFragmentSamplers];
	uint32_t m_inputWords[kMaxFragmentSamplers];
	uint32_t m_fragmentInputCount;
	uint32_t m_fragmentInputSampled[kMaxFragmentInputs];
	uint32_t m_fragmentInputTextureIndices[kMaxFragmentInputs];
	uint32_t m_fragmentInputIteratorBits[kMaxFragmentInputs];
	uint32_t m_fragmentInputSamplerBits[kMaxFragmentInputs];
	uint32_t m_fragmentInputWords[kMaxFragmentInputs];

	uint32_t m_pdsFlags; // fragment: pds state-block flag bits
	uint32_t m_reserved1[4];
};

struct ProgramUniformLayout
{
	uint32_t m_structVersion;
	uint32_t m_defaultUniformBufferSize;
	const ProgramParameter *m_parameters;
	uint32_t m_parameterCount;
	const ProgramLiteral *m_literals;
	uint32_t m_literalCount;
	const ProgramBufferRef *m_bufferRefs;
	uint32_t m_bufferRefCount;
	const ProgramTextureRef *m_textureRefs;
	uint32_t m_textureRefCount;
	const ProgramConstantTexture *m_constantTextures;
	uint32_t m_constantTextureCount;
	const ProgramSecondaryDmaEntry *m_secondaryDmaEntries;
	uint32_t m_secondaryDmaEntryCount;
	uint32_t m_constantBlockWords;
	uint32_t m_textureBlockWords;
	uint32_t m_literalBufferWords;
	uint32_t m_scratchBufferWords;
	uint32_t m_threadBufferWords;
	uint32_t m_secondaryPdsSizeBytes; // per-draw DMA block size
	uint32_t m_secondaryPdsDataWords;
	uint32_t m_reserved;
};

struct ProgramLayerStats
{
	uint32_t m_registeredPrograms;
	uint32_t m_liveVariants;
	uint32_t m_variantCacheHits;
	uint32_t m_variantCacheMisses;
	uint32_t m_vertexUsseBytesUsed;
	uint32_t m_fragmentUsseBytesUsed;
	uint32_t m_vertexPdsBytesUsed;
	uint32_t m_fragmentPdsBytesUsed;
	uint32_t m_bufferBytesUsed;
	uint32_t m_reserved[3];
};

struct FrameKickBundle;
struct FrameKickBundleDesc;

class ProgramLayer
{
public:

	virtual ~ProgramLayer();

	virtual ShaderResult initialize(const ProgramLayerConfig &config) = 0;
	virtual void shutdown() = 0;

	virtual ShaderResult registerProgram(const CompiledProgram &program,
		ProgramId *outProgram) = 0;
	virtual void unregisterProgram(ProgramId program) = 0;

	virtual ShaderResult createVertexVariant(ProgramId program,
		const VertexLayoutDesc &layout, VariantId *outVariant) = 0;
	virtual ShaderResult createFragmentVariant(ProgramId program,
		const FragmentVariantDesc &desc, VariantId *outVariant) = 0;
	virtual void destroyVariant(VariantId variant) = 0;

	virtual ShaderResult getMaskUpdateProgram(VariantId *outVariant) = 0;

	// Per-kick program bundle (docs/design/PRODUCTION_DRAW_PATH.md section 3): MTE/vertex
	// state-copy job, A5E331FA terminate job, pixel-event/EDM programs, background-object
	// bundle and the uniform patch table, every device-address word annotated.
	virtual ShaderResult buildFrameKickBundle(const FrameKickBundleDesc &desc,
		FrameKickBundle *outBundle) = 0;

	// Per-frame emit-heap reclamation. The pixel-event, MTE-state-update and background
	// programs are rebuilt every frame; without reclamation the monotonic emit heaps fill
	// up after a few dozen frames. The provider calls resetFrameProgramHeaps() before it
	// creates any new variants for the frame and captureFrameProgramHeapBase() after the
	// (possibly new) variants are in place.
	virtual void resetFrameProgramHeaps() {}
	virtual void captureFrameProgramHeapBase() {}

	virtual ShaderResult getVariantInfo(VariantId variant,
		ProgramVariantInfo *outInfo) const = 0;
	virtual ShaderResult getUniformLayout(ProgramId program,
		ProgramUniformLayout *outLayout) const = 0;
	virtual void getStats(ProgramLayerStats *outStats) const = 0;
};

// Stock ProgramLayer implementation. Allocated through allocator and
// placement-constructed; destroy with destroyProgramLayer().
ProgramLayer *createProgramLayer(const Allocator &allocator);
// Bytes required for the fixed-size ProgramEntry/VariantEntry tables. Used by the bundle
// provider to size them to a fixed (non-auto-extending) internal heap instead of failing.
uint32_t programLayerTableBytes(uint32_t maxPrograms, uint32_t maxVariants);
void destroyProgramLayer(ProgramLayer *layer, const Allocator &allocator);

} // namespace sgxl

#endif // SGXL_SHADERS_PROGRAM_LAYER_H
