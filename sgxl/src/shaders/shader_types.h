#ifndef SGXL_SHADERS_SHADER_TYPES_H
#define SGXL_SHADERS_SHADER_TYPES_H

#include "utils/common_types.h"

// sgxl shader subsystem - compiler-agnostic value types.
//
// Contract between the pluggable pipeline (shader_pipeline.h), the fixed-function
// generator (ffp_shader_generator.h) and the backend program layer (program_layer.h).
// See docs/design/SHADER_PIPELINE.md sections 3 and 4.
//
// Plain data only: no STL, no exceptions, no constructors with work. Buffers that
// cross an interface are const views owned by a CompiledProgram / ShaderPipeline /
// ProgramLayer object and stay valid until the matching release call.

namespace sgxl {

typedef uint32_t ShaderPipelineId;

// ---------------------------------------------------------------------------
// Limits and version stamp
// ---------------------------------------------------------------------------

static const uint32_t kMaxShaderSourceLength = 256u * 1024u;
static const uint32_t kMaxShaderDiagnostics = 32u;
static const uint32_t kMaxShaderDiagnosticLength = 192u;
static const uint32_t kMaxProgramParameterNameLength = 64u;
static const uint32_t kCompiledProgramVersion = 1u;
static const uint32_t kMaxRegisteredShaderPipelines = 8u;
static const uint32_t kShaderPipelineNameLength = 32u;
static const uint32_t kFirstUserShaderPipelineId = 0x100u;
static const ShaderPipelineId kInvalidShaderPipelineId = 0xFFFFFFFFu;
static const ShaderPipelineId kDefaultShaderPipelineId = 1u;

static const uint32_t kProgramInstructionSize = 8u;
static const uint32_t kInvalidTextureIndex = 0xFFFFFFFFu;
static const uint32_t kProgramUniformBufferDefault = 14u;
static const uint32_t kMaxReflectedParameters = 4096u;
static const uint32_t kMaxReflectedPhases = 64u;
static const uint32_t kMaxReflectionArenaBytes = 32u * 1024u * 1024u;

// ---------------------------------------------------------------------------
// Stages and source description
// ---------------------------------------------------------------------------

enum ShaderStage
{
	kShaderVertex = 0,
	kShaderFragment = 1,
	kShaderStageCount = 2
};

enum ShaderSourceLanguage
{
	kShaderLanguageGlslEs = 0, // GLSL ES 1.00 (precision qualifiers accepted)
	kShaderLanguageGlslDesktop = 1, // desktop GLSL 1.10/1.20 (FFP built-ins)
	kShaderLanguageCg = 2, // already translated Cg (GL_CG_*_SHADER_EXT)
	kShaderLanguagePrecompiled = 3, // resolve a binary, no source
	kShaderLanguageCount
};

// Non-owning source view; m_text stays alive for the duration of the call.
struct ShaderSource
{
	const char *m_text;
	uint32_t m_length;
	uint32_t m_stage; // ShaderStage
	uint32_t m_language; // ShaderSourceLanguage
	const char *m_debugName; // optional, for diagnostics
};

// ---------------------------------------------------------------------------
// Compile options and diagnostics
// ---------------------------------------------------------------------------

enum ShaderCompileFlag
{
	kShaderCompileFastMath = 1u << 0,
	kShaderCompileFastPrecision = 1u << 1,
	kShaderCompileFastInt = 1u << 2,
	kShaderCompileWarningsAsErrors = 1u << 3,
	kShaderCompilePedantic = 1u << 4,
	kShaderCompileStripSymbols = 1u << 5,
	kShaderCompilePairTranslation = 1u << 8,
	kShaderCompilePreferLowPrecision = 1u << 9,
	kShaderCompileAllowDiskCache = 1u << 10
};

struct ShaderCompileOptions
{
	uint32_t m_optimizationLevel; // 0..4, SgxlShaderOptLevel
	uint32_t m_warningLevel; // 0..4
	uint32_t m_flags; // ShaderCompileFlag mask
	uint32_t m_reserved;
};

enum ShaderDiagnosticLevel
{
	kShaderDiagnosticInfo = 0,
	kShaderDiagnosticWarning = 1,
	kShaderDiagnosticError = 2
};

struct ShaderDiagnostic
{
	uint32_t m_level;
	uint32_t m_code;
	uint32_t m_line;
	uint32_t m_reserved;
	char m_message[kMaxShaderDiagnosticLength];
};

struct ShaderDiagnostics
{
	uint32_t m_count;
	uint32_t m_reserved[3];
	ShaderDiagnostic m_items[kMaxShaderDiagnostics];
};

// Result of any shader subsystem call. No exceptions are used in sgxl.
enum ShaderResult
{
	kShaderResultOk = 0,
	kShaderResultError = 1,
	kShaderResultInvalidArgument = 2,
	kShaderResultOutOfMemory = 3,
	kShaderResultUnsupported = 4,
	kShaderResultNotInitialized = 5,
	kShaderResultCompileFailed = 6,
	kShaderResultTranslateFailed = 7,
	kShaderResultReflectFailed = 8,
	kShaderResultCacheMiss = 9,
	kShaderResultCacheCorrupt = 10
};

// ---------------------------------------------------------------------------
// Allocators, logging, owned buffers
// ---------------------------------------------------------------------------

// Zeroed allocator means "use sgxl's internal allocator".
struct Allocator
{
	void *(*m_allocate)(void *userData, uint32_t size, uint32_t alignment);
	void (*m_free)(void *userData, void *pointer);
	void *m_userData;
};

typedef void (*ShaderLogCallback)(void *userData, uint32_t level, const char *message);

// Owned text produced by a pipeline stage; release with the producing stage.
struct OwnedText
{
	char *m_data;
	uint32_t m_size;
	uint32_t m_capacity;
};

// Allocate/copy helpers shared by the subsystem (host-friendly, no STL).
void *allocateMemory(const Allocator &allocator, uint32_t size, uint32_t alignment);
void freeMemory(const Allocator &allocator, void *pointer);
void zeroMemory(void *pointer, uint32_t size);
void copyMemory(void *destination, const void *source, uint32_t size);
uint32_t stringLength(const char *text);
void copyString(char *destination, uint32_t destinationSize, const char *source);
bool isAllocatorValid(const Allocator &allocator);

// Allocator backed by sgxl's single private internal heap (utils/mem.h). Subsystems that take
// an Allocator (shader pipeline, program layer, FFP generator, reflector) use this so every
// library-internal CPU allocation goes through the one libheap heap. On host
// builds (shader tools) it returns an empty allocator so the subsystem default allocator is
// used.
Allocator createInternalHeapAllocator();

// ---------------------------------------------------------------------------
// Program binary and normalized flags
// ---------------------------------------------------------------------------

enum ProgramBinaryFormat
{
	kProgramBinaryGxp = 1,
	kProgramBinarySgxUsp = 2, // reserved (PVR codegen path)
	kProgramBinaryCustomBase = 0x10000u
};

struct ProgramBinary
{
	uint32_t m_format; // ProgramBinaryFormat
	uint32_t m_size; // bytes
	const void *m_data;
	uint32_t m_flags;
	uint32_t m_reserved;
};

enum ProgramFlag
{
	kProgramFlagFragment = 1u << 0,
	kProgramFlagDiscardUsed = 1u << 1,
	kProgramFlagDepthReplace = 1u << 2,
	kProgramFlagSpriteCoord = 1u << 3,
	kProgramFlagNativeColor = 1u << 4,
	kProgramFlagFragColor = 1u << 5,
	kProgramFlagMsaa2x = 1u << 6,
	kProgramFlagMsaa4x = 1u << 7,
	kProgramFlagOutputUndefined = 1u << 8,
	kProgramFlagInstanced = 1u << 9,
	kProgramFlagIndexed = 1u << 10,
	kProgramFlagNeedsVertexUnpack = 1u << 11,
	kProgramFlagFragCoordUsed = 1u << 12,
	kProgramFlagFrontFacingUsed = 1u << 13
};

// ---------------------------------------------------------------------------
// Reflection metadata
// ---------------------------------------------------------------------------

enum ProgramParameterCategory
{
	kProgramParameterAttribute = 0,
	kProgramParameterUniform = 1,
	kProgramParameterSampler = 2,
	kProgramParameterUniformBuffer = 4,
	kProgramParameterUnknown = 0xFF
};

enum ProgramParameterType
{
	kProgramParameterTypeF32 = 0,
	kProgramParameterTypeF16 = 1,
	kProgramParameterTypeC10 = 2,
	kProgramParameterTypeU32 = 3,
	kProgramParameterTypeS32 = 4,
	kProgramParameterTypeU16 = 5,
	kProgramParameterTypeS16 = 6,
	kProgramParameterTypeU8 = 7,
	kProgramParameterTypeS8 = 8,
	kProgramParameterTypeAggregate = 9,
	kProgramParameterTypeUnknown = 0xFF
};

enum ProgramParameterSemantic
{
	kProgramSemanticNone = 0,
	kProgramSemanticAttr = 1,
	kProgramSemanticBcol = 2,
	kProgramSemanticBinormal = 3,
	kProgramSemanticBlendIndices = 4,
	kProgramSemanticBlendWeight = 5,
	kProgramSemanticColor = 6,
	kProgramSemanticDiffuse = 7,
	kProgramSemanticFogCoord = 8,
	kProgramSemanticNormal = 9,
	kProgramSemanticPointSize = 10,
	kProgramSemanticPosition = 11,
	kProgramSemanticSpecular = 12,
	kProgramSemanticTangent = 13,
	kProgramSemanticTexCoord = 14,
	kProgramSemanticUnknown = 0xFF
};

enum ProgramParameterFlag
{
	kProgramParameterFlagSamplerCube = 1u << 0,
	kProgramParameterFlagRegFormat = 1u << 1,
	kProgramParameterFlagReferenced = 1u << 2,
	kProgramParameterFlagArray = 1u << 3
};

struct ProgramParameter
{
	const char *m_name; // owned by CompiledProgram metadata arena
	const char *m_semanticName; // Cg semantic string, may be null
	uint32_t m_category; // ProgramParameterCategory
	uint32_t m_type; // ProgramParameterType
	uint32_t m_semantic; // ProgramParameterSemantic
	uint32_t m_semanticIndex;
	uint32_t m_componentCount;
	uint32_t m_arraySize;
	uint32_t m_resourceIndex;
	uint32_t m_containerIndex;
	uint32_t m_flags; // ProgramParameterFlag
	uint32_t m_reserved;
};

struct ProgramFragmentInput
{
	uint32_t m_inputWord;
	uint32_t m_textureIndex;
	uint32_t m_iteratorBits;
	uint32_t m_samplerBits;
};

struct ProgramVertexIo
{
	uint32_t m_inputMask[2];
	uint32_t m_inputRegFormatMask[2];
	uint32_t m_outputMask; // ProgramIoBit mask
	uint32_t m_outputTexCoordMask;
	uint32_t m_outputRegisterMask[2];
	uint32_t m_instanceData;
	uint32_t m_indexData;
};

struct ProgramFragmentIo
{
	uint32_t m_outputRegister;
	uint32_t m_outputRegisterType; // ProgramParameterType
	uint32_t m_outputComponentCount;
	uint32_t m_inputMask; // ProgramIoBit mask
	uint32_t m_inputCount;
	uint32_t m_reserved;
	const ProgramFragmentInput *m_inputs;
};

// Mirrors SceGxmVertexProgramOutput / SceGxmFragmentProgramInput bit sets.
enum ProgramIoBit
{
	kProgramOutputPosition = 1u << 0,
	kProgramOutputFog = 1u << 1,
	kProgramOutputColor0 = 1u << 2,
	kProgramOutputColor1 = 1u << 3,
	kProgramOutputTexCoord0 = 1u << 4,
	kProgramOutputTexCoord9 = 1u << 13,
	kProgramOutputPointSize = 1u << 14,
	kProgramOutputClip0 = 1u << 15,
	kProgramOutputClip7 = 1u << 22,

	kProgramInputWPos = kProgramOutputPosition,
	kProgramInputFog = kProgramOutputFog,
	kProgramInputColor0 = kProgramOutputColor0,
	kProgramInputColor1 = kProgramOutputColor1,
	kProgramInputTexCoord0 = kProgramOutputTexCoord0,
	kProgramInputSpriteCoord = 1u << 14
};

struct ProgramLiteral
{
	uint32_t m_dataWord;
	uint32_t m_value;
};

struct ProgramBufferRef
{
	uint32_t m_bufferIndex;
	uint32_t m_dataWord;
	uint32_t m_byteOffset;
	uint32_t m_reserved;
};

struct ProgramTextureRef
{
	uint32_t m_textureWord;
	uint32_t m_dataWord;
};

struct ProgramConstantTexture
{
	uint32_t m_textureWord;
	uint32_t m_dataWord;
};

struct ProgramSecondaryDmaEntry
{
	uint32_t m_bufferIndex;
	uint32_t m_offsetWords;
	uint32_t m_destinationRegister;
	uint32_t m_wordCount;
};

struct ProgramResourceInfo
{
	uint32_t m_scratchBufferWords;
	uint32_t m_threadBufferWords;
	uint32_t m_literalBufferWords;
	uint32_t m_dataBufferWords;
	uint32_t m_textureBufferWords;
	uint32_t m_defaultUniformBufferWords;
	uint32_t m_constantTextureCount;
	uint32_t m_secondaryDmaEntryCount;
	uint32_t m_textureQueries[16]; // per-texture-unit query bits (GXP 1.5)
	uint32_t m_requiredTempRegisters;
	uint32_t m_requiredPrimaryRegisters;
	uint32_t m_requiredSecondaryRegisters;
	uint32_t m_primaryPhaseCount;
	uint32_t m_reserved;
};

struct ReflectionMetadata
{
	uint32_t m_structVersion;
	uint32_t m_stage;
	uint32_t m_programFlags; // ProgramFlag mask
	uint32_t m_bytecodeAlignment; // 8 or 16
	uint32_t m_rawProgramFlags;
	uint32_t m_bufferFlags;
	uint32_t m_texUnitFlags[2];
	uint32_t m_flagsReserved;
	uint32_t m_defaultUniformBufferSize; // bytes
	const ProgramParameter *m_parameters;
	uint32_t m_parameterCount;
	ProgramVertexIo m_vertex;
	ProgramFragmentIo m_fragment;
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
	ProgramResourceInfo m_resources;
	// Base of the metadata arena that owns the pointers above; set by the reflector,
	// used only by its releaseReflection(). Not part of the public contract.
	void *m_owner;

	const ProgramParameter *findParameter(const char *name) const;
	const ProgramParameter *findParameterBySemantic(uint32_t semantic,
		uint32_t semanticIndex) const;
	const ProgramParameter *findFirstByCategory(uint32_t category) const;
};

// ---------------------------------------------------------------------------
// Normalized program code
// ---------------------------------------------------------------------------

struct ProgramCode
{
	// 8-byte USSE instructions. The reflector copies/normalizes them into
	// 8-byte aligned pipeline-owned storage (blobs are only 4-byte aligned).
	const uint64_t *m_primaryInstructions;
	uint32_t m_primaryInstructionCount;
	const uint64_t *m_secondaryInstructions;
	uint32_t m_secondaryInstructionCount;
	uint32_t m_entryInstructionIndex;
	const uint32_t *m_phaseEntryIndices;
	uint32_t m_phaseCount;
	uint32_t m_codeFlags;
	uint32_t m_reserved;
};

enum ProgramCodeFlag
{
	kProgramCodeHasSecondary = 1u << 0,
	kProgramCodeHasPhases = 1u << 1,
	kProgramCodeNeedsEntryPatch = 1u << 2
};

// ---------------------------------------------------------------------------
// CompiledProgram
// ---------------------------------------------------------------------------

enum CompiledProgramFlag
{
	kCompiledProgramLoadedFromCache = 1u << 0,
	kCompiledProgramBinaryShared = 1u << 1,
	kCompiledProgramReflectionDecoded = 1u << 2,
	kCompiledProgramSymbolsStripped = 1u << 3
};

struct CompiledProgram
{
	uint32_t m_structVersion;
	uint32_t m_flags;
	uint32_t m_stage;
	uint32_t m_reserved0;

	ShaderPipelineId m_pipelineId;
	uint32_t m_pipelineVersion;
	uint64_t m_sourceHash;
	uint64_t m_linkHash;

	ProgramBinary m_binary;
	ReflectionMetadata m_reflection;
	ProgramCode m_code;
	ShaderDiagnostics m_diagnostics;

	uint32_t m_compileTimeMicros;
	uint32_t m_reserved1;

	// Implementation-owned hook for a pipeline that must keep a compiler/provider
	// allocation alive together with the compiled program. Not part of the contract.
	void *m_ownerData;
	uint32_t m_ownerKind;
	uint32_t m_ownerReserved;

	bool isValid() const;
	void reset();
};

// ---------------------------------------------------------------------------
// Cache contract
// ---------------------------------------------------------------------------

struct ProgramCacheKey
{
	uint64_t m_sourceHash;
	uint64_t m_linkHash;
	uint32_t m_pipelineId;
	uint32_t m_pipelineVersion;
	uint32_t m_stage;
	uint32_t m_optionsHash;
	uint32_t m_formatTag;
	uint32_t m_reserved;
};

enum ProgramCacheFlag
{
	kProgramCacheEnableMemory = 1u << 0,
	kProgramCacheEnableDisk = 1u << 1,
	kProgramCacheReadOnly = 1u << 2,
	kProgramCacheNoValidate = 1u << 3
};

struct ProgramCacheConfig
{
	const char *m_diskPath;
	uint32_t m_flags; // ProgramCacheFlag
	uint32_t m_maxMemoryBytes;
	uint32_t m_maxEntryBytes;
	uint32_t m_maxEntries;
	uint32_t m_reserved[3];
};

// Simple 64-bit FNV-1a hash used for cache keys/diagnostics. Deterministic and
// dependency free.
uint64_t hashBytes(const void *data, uint32_t size);
uint64_t hashString(const char *text);
uint64_t hashCombine(uint64_t hash, uint64_t value);

} // namespace sgxl

#endif // SGXL_SHADERS_SHADER_TYPES_H
