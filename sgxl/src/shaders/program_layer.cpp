#include "utils/dbg.h"
#include "shaders/program_layer.h"
#include "backend/hw_bits.h"
#include <stdio.h>
#include <stdlib.h>

#include <new>

#include "shaders/emit/emit_buffer.h"
#include "shaders/emit/pds_program.h"
#include "shaders/emit/usse_program.h"
#include "shaders/emit/variant_plan.h"
#include "shaders/emit/emit_common.h"
#include "shaders/emit/kick_programs.h"
#include "shaders/frame_kick_bundle.h"

#include "shaders/viewport_words.h"
#include "backend/gxm_constants.h"
#include "core/query_state.h"

namespace sgxl {

ProgramLayer::~ProgramLayer()
{
}

namespace {

static const uint32_t kDefaultMaxPrograms = 256u;
static const uint32_t kDefaultMaxVariants = 1024u;
static const uint32_t kDefaultUsseRegisterCount = 2240u; // retail SGX543
static const uint32_t kDefaultUsseAlignment = 16u;

using emit::CodeBuffer;

uint32_t mapPlanResult(emit::PlanResult result)
{
	switch (result)
	{
	case emit::kPlanOk:
		return 0u;
	case emit::kPlanOutOfMemory:
		return kShaderResultOutOfMemory;
	case emit::kPlanUnsupported:
		return kShaderResultUnsupported;
	case emit::kPlanInvalidArgument:
	default:
		return kShaderResultInvalidArgument;
	}
}

} // namespace

class StockProgramLayer : public ProgramLayer
{
public:

	StockProgramLayer() :
		m_programs(0),
		m_variants(0),
		m_maxPrograms(0),
		m_maxVariants(0),
		m_initialized(0),
		m_usseAlignment(kDefaultUsseAlignment),
		m_oldHeader(false)
	{
		zeroMemory(&m_config, sizeof(m_config));
		zeroMemory(&m_stats, sizeof(m_stats));
	}

	ShaderResult initialize(const ProgramLayerConfig &config) override;
	void shutdown() override;

	ShaderResult registerProgram(const CompiledProgram &program,
		ProgramId *outProgram) override;
	void unregisterProgram(ProgramId program) override;

	ShaderResult createVertexVariant(ProgramId program, const VertexLayoutDesc &layout,
		VariantId *outVariant) override;
	ShaderResult createFragmentVariant(ProgramId program, const FragmentVariantDesc &desc,
		VariantId *outVariant) override;
	void destroyVariant(VariantId variant) override;

	ShaderResult getMaskUpdateProgram(VariantId *outVariant) override;
	ShaderResult buildFrameKickBundle(const FrameKickBundleDesc &desc,
		FrameKickBundle *outBundle) override;
	void resetFrameProgramHeaps() override;
	void captureFrameProgramHeapBase() override;
	// Raises the per-frame reclaim watermark to the end of the stage's freshly emitted
	// variant code/PDS. Called after every successful variant creation so that variants
	// created later in the frame (or by later program groups) survive the next reset.
	void raiseVariantHeapWatermark(bool vertexStage);

	ShaderResult getVariantInfo(VariantId variant, ProgramVariantInfo *outInfo) const override;
	ShaderResult getUniformLayout(ProgramId program,
		ProgramUniformLayout *outLayout) const override;
	void getStats(ProgramLayerStats *outStats) const override;

	static uint32_t tableBytes(uint32_t maxPrograms, uint32_t maxVariants);

private:

	// Deep-copies a CompiledProgram (metadata tables + code words) into one arena.
	static bool copyCompiledProgram(const Allocator &allocator, const CompiledProgram &source,
		CompiledProgram *destination, void **outArena);

	struct ProgramEntry
	{
		uint32_t m_used;
		uint32_t m_stage;
		CompiledProgram m_program;
		void *m_arena;
		uint32_t m_programTag; // trailer tag written into the USSE images
		uint32_t m_hasLiteralBuffer;
	};

	struct VariantEntry
	{
		uint32_t m_used;
		uint32_t m_stage;
		uint32_t m_refCount;
		uint64_t m_hash;
		uint64_t m_hash2; // second key component (vertex link program)
		uint32_t m_program;
		uint64_t m_layoutHash;
		ProgramVariantInfo m_info;
		ProgramStreamPatch m_patches[kMaxVertexAttributes];
	};

	ProgramEntry *allocProgramEntry();
	VariantEntry *findVariant(ProgramId program, uint32_t stage, uint64_t hash,
		uint64_t hash2) const;
	VariantEntry *allocVariant();
	void fillProgramCommonInfo(ProgramVariantInfo *info, const CompiledProgram &program) const;
	uint32_t heapAlignment() const;
	uint32_t heapFirstBank(bool vertex) const;

	ProgramEntry *m_programs;
	VariantEntry *m_variants;
	ProgramLayerConfig m_config;
	ProgramLayerStats m_stats;
	Allocator m_allocator;
	uint32_t m_maxPrograms;
	uint32_t m_maxVariants;
	uint32_t m_initialized;
	uint32_t m_usseAlignment;
	bool m_oldHeader;
	CodeBuffer m_vertexUsse;
	CodeBuffer m_fragmentUsse;
	CodeBuffer m_vertexPds;
	CodeBuffer m_fragmentPds;
	// Per-frame emit-heap bases (captured after variant creation, before the per-frame
	// pixel-event/state/background programs are emitted).
	uint32_t m_frameHeapBase[4];
	uint32_t m_frameHeapBaseValid;
	CodeBuffer m_bufferMemory;
	uint32_t m_usseRegisterCount;
};

ShaderResult StockProgramLayer::initialize(const ProgramLayerConfig &config)
{
	if (m_initialized != 0)
	{
		return kShaderResultOk;
	}

	m_config = config;
	m_allocator = config.m_allocator;
	m_maxPrograms = config.m_maxRegisteredPrograms != 0 ? config.m_maxRegisteredPrograms
		: kDefaultMaxPrograms;
	m_maxVariants = config.m_maxVariants != 0 ? config.m_maxVariants
		: kDefaultMaxVariants;
	m_usseAlignment = config.m_usseAlignment != 0 ? config.m_usseAlignment
		: kDefaultUsseAlignment;
	m_oldHeader = (config.m_flags & kProgramLayerOldUsseHeader) != 0
		|| m_usseAlignment == 8u;
	m_usseRegisterCount = config.m_usseRegisterCount != 0 ? config.m_usseRegisterCount
		: kDefaultUsseRegisterCount;

	// The four code heaps are mandatory; the shared literal/scratch/thread buffer is
	// optional (no emission path writes into it yet).
	if (config.m_vertexUsseCpu == 0 || config.m_vertexUsseSize == 0
		|| config.m_fragmentUsseCpu == 0 || config.m_fragmentUsseSize == 0
		|| config.m_vertexPdsCpu == 0 || config.m_vertexPdsSize == 0
		|| config.m_fragmentPdsCpu == 0 || config.m_fragmentPdsSize == 0)
	{
		return kShaderResultInvalidArgument;
	}

	m_vertexUsse.initialize(config.m_vertexUsseCpu, config.m_vertexUsseSize,
		config.m_vertexUsseBase);
	m_fragmentUsse.initialize(config.m_fragmentUsseCpu, config.m_fragmentUsseSize,
		config.m_fragmentUsseBase);
	m_vertexPds.initialize(config.m_vertexPdsCpu, config.m_vertexPdsSize,
		config.m_vertexPdsBase);
	m_fragmentPds.initialize(config.m_fragmentPdsCpu, config.m_fragmentPdsSize,
		config.m_fragmentPdsBase);
	if (config.m_bufferMemoryCpu != 0 && config.m_bufferMemorySize != 0)
	{
		m_bufferMemory.initialize(config.m_bufferMemoryCpu, config.m_bufferMemorySize,
			config.m_bufferMemoryBase);
	}

	m_programs = (ProgramEntry *)allocateMemory(m_allocator,
		m_maxPrograms * (uint32_t)sizeof(ProgramEntry), 8);
	m_variants = (VariantEntry *)allocateMemory(m_allocator,
		m_maxVariants * (uint32_t)sizeof(VariantEntry), 8);
	if (m_programs == 0 || m_variants == 0)
	{
		if (m_programs != 0)
		{
			freeMemory(m_allocator, m_programs);
		}
		if (m_variants != 0)
		{
			freeMemory(m_allocator, m_variants);
		}
		m_programs = 0;
		m_variants = 0;
		return kShaderResultOutOfMemory;
	}

	zeroMemory(m_programs, m_maxPrograms * (uint32_t)sizeof(ProgramEntry));
	zeroMemory(m_variants, m_maxVariants * (uint32_t)sizeof(VariantEntry));
	zeroMemory(&m_stats, sizeof(m_stats));
	m_frameHeapBaseValid = 0u;
	zeroMemory(m_frameHeapBase, sizeof(m_frameHeapBase));
	m_initialized = 1;
	return kShaderResultOk;
}

void StockProgramLayer::shutdown()
{
	if (m_initialized == 0)
	{
		return;
	}

	for (uint32_t i = 0; i < m_maxPrograms; i++)
	{
		if (m_programs[i].m_arena != 0)
		{
			freeMemory(m_allocator, m_programs[i].m_arena);
		}
	}
	freeMemory(m_allocator, m_programs);
	freeMemory(m_allocator, m_variants);
	m_programs = 0;
	m_variants = 0;
	m_initialized = 0;
	m_stats.m_registeredPrograms = 0;
	m_stats.m_liveVariants = 0;
	m_vertexUsse.reset();
	m_fragmentUsse.reset();
	m_vertexPds.reset();
	m_fragmentPds.reset();
	m_bufferMemory.reset();
}

uint32_t StockProgramLayer::heapAlignment() const
{
	return m_usseAlignment;
}

uint32_t StockProgramLayer::heapFirstBank(bool vertex) const
{
	const uint32_t bank = vertex ? m_config.m_vertexUsseFirstBank
		: m_config.m_fragmentUsseFirstBank;
	return bank;
}

StockProgramLayer::ProgramEntry *StockProgramLayer::allocProgramEntry()
{
	for (uint32_t i = 0; i < m_maxPrograms; i++)
	{
		if (m_programs[i].m_used == 0)
		{
			return &m_programs[i];
		}
	}
	return 0;
}

StockProgramLayer::VariantEntry *StockProgramLayer::findVariant(ProgramId program,
	uint32_t stage, uint64_t hash, uint64_t hash2) const
{
	for (uint32_t i = 0; i < m_maxVariants; i++)
	{
		const VariantEntry &entry = m_variants[i];
		if (entry.m_used != 0 && entry.m_program == program && entry.m_stage == stage
			&& entry.m_hash == hash && entry.m_hash2 == hash2)
		{
			return &m_variants[i];
		}
	}
	return 0;
}

StockProgramLayer::VariantEntry *StockProgramLayer::allocVariant()
{
	for (uint32_t i = 0; i < m_maxVariants; i++)
	{
		if (m_variants[i].m_used == 0)
		{
			return &m_variants[i];
		}
	}
	return 0;
}

void StockProgramLayer::fillProgramCommonInfo(ProgramVariantInfo *info,
	const CompiledProgram &program) const
{
	info->m_structVersion = kCompiledProgramVersion;
	info->m_tempRegisterCount = program.m_reflection.m_resources.m_requiredTempRegisters;
	info->m_primaryRegisterCount =
		program.m_reflection.m_resources.m_requiredPrimaryRegisters;
	info->m_secondaryRegisterCount =
		program.m_reflection.m_resources.m_requiredSecondaryRegisters;
	info->m_phaseCount = program.m_code.m_phaseCount;
}

ShaderResult StockProgramLayer::registerProgram(const CompiledProgram &program,
	ProgramId *outProgram)
{
	if (outProgram == 0 || m_initialized == 0)
	{
		return kShaderResultInvalidArgument;
	}
	*outProgram = kInvalidProgramId;

	if (!program.isValid() || program.m_structVersion != kCompiledProgramVersion)
	{
		return kShaderResultInvalidArgument;
	}
	if (program.m_stage >= kShaderStageCount || program.m_reflection.m_stage != program.m_stage)
	{
		return kShaderResultInvalidArgument;
	}
	if (program.m_reflection.m_parameterCount > kMaxReflectedParameters
		|| program.m_code.m_phaseCount > kMaxReflectedPhases)
	{
		return kShaderResultInvalidArgument;
	}
	if (program.m_code.m_primaryInstructionCount == 0
		|| program.m_code.m_primaryInstructions == 0)
	{
		return kShaderResultInvalidArgument;
	}
	// Entry/phase indices must address the primary code (defensive: the emit path patches
	// branch words from them).
	if (program.m_code.m_entryInstructionIndex >= program.m_code.m_primaryInstructionCount)
	{
		return kShaderResultInvalidArgument;
	}
	if (program.m_code.m_phaseCount != 0)
	{
		if (program.m_code.m_phaseEntryIndices == 0)
		{
			return kShaderResultInvalidArgument;
		}
		for (uint32_t i = 0; i < program.m_code.m_phaseCount; i++)
		{
			if (program.m_code.m_phaseEntryIndices[i]
				>= program.m_code.m_primaryInstructionCount)
			{
				return kShaderResultInvalidArgument;
			}
		}
	}

	ProgramEntry *slot = allocProgramEntry();
	if (slot == 0)
	{
		return kShaderResultOutOfMemory;
	}

	CompiledProgram copy;
	zeroMemory(&copy, sizeof(copy));
	void *arena = 0;
	if (!copyCompiledProgram(m_allocator, program, &copy, &arena))
	{
		return kShaderResultOutOfMemory;
	}

	slot->m_used = 1;
	slot->m_stage = program.m_stage;
	slot->m_program = copy;
	slot->m_arena = arena;
	slot->m_programTag = (uint32_t)(uintptr_t)slot;
	slot->m_hasLiteralBuffer =
		copy.m_reflection.m_resources.m_literalBufferWords != 0u ? 1u : 0u;
	m_stats.m_registeredPrograms++;
	*outProgram = (ProgramId)(slot - m_programs);
	SGXL_LOG_INFO("sgxl: ProgramLayer registerProgram id=%u stage=%u attrs=%u "
		"literalWords=%u", (unsigned)*outProgram, (unsigned)slot->m_stage,
		(unsigned)copy.m_reflection.m_parameterCount,
		(unsigned)copy.m_reflection.m_resources.m_literalBufferWords);
	return kShaderResultOk;
}

void StockProgramLayer::unregisterProgram(ProgramId program)
{
	if (m_initialized == 0 || program >= m_maxPrograms || m_programs[program].m_used == 0)
	{
		return;
	}

	// Destroy variants that reference this program first.
	for (uint32_t i = 0; i < m_maxVariants; i++)
	{
		if (m_variants[i].m_used != 0 && m_variants[i].m_program == program)
		{
			m_variants[i].m_used = 0;
			if (m_stats.m_liveVariants != 0)
			{
				m_stats.m_liveVariants--;
			}
		}
	}

	if (m_programs[program].m_arena != 0)
	{
		freeMemory(m_allocator, m_programs[program].m_arena);
	}
	zeroMemory(&m_programs[program], sizeof(m_programs[program]));
	if (m_stats.m_registeredPrograms != 0)
	{
		m_stats.m_registeredPrograms--;
	}
}

ShaderResult StockProgramLayer::createVertexVariant(ProgramId program,
	const VertexLayoutDesc &layout, VariantId *outVariant)
{
	if (outVariant == 0 || m_initialized == 0)
	{
		return kShaderResultInvalidArgument;
	}
	*outVariant = kInvalidVariantId;

	if (program >= m_maxPrograms || m_programs[program].m_used == 0)
	{
		return kShaderResultInvalidArgument;
	}
	const CompiledProgram &source = m_programs[program].m_program;
	if (m_programs[program].m_stage != kShaderVertex)
	{
		return kShaderResultInvalidArgument;
	}
	if (m_programs[program].m_hasLiteralBuffer != 0)
	{
		// Literal-buffer programs (GXP literalBufferCount != 0) are unsupported: the
		// literal buffer bytes are not part of the reflection contract.
		return kShaderResultUnsupported;
	}

	const uint64_t hash = emit::hashVertexLayout(layout);
	if ((m_config.m_flags & kProgramLayerReusePrograms) != 0)
	{
		VariantEntry *cached = findVariant(program, kShaderVertex, hash, 0);
		if (cached != 0)
		{
			cached->m_refCount++;
			m_stats.m_variantCacheHits++;
			*outVariant = (VariantId)(cached - m_variants);
			return kShaderResultOk;
		}
	}

	emit::VertexEmitPlan plan;
	{
		const emit::PlanResult planResult = emit::planVertexVariant(source, layout,
			m_usseRegisterCount, heapAlignment(), &plan);
		if (planResult != emit::kPlanOk)
		{
			SGXL_LOG_ERROR("sgxl: ProgramLayer planVertexVariant failed code=%d "
				"(attrs=%u streams=%u stride=%u)", (int)planResult,
				(unsigned)layout.m_attributeCount, (unsigned)layout.m_streamCount,
				(unsigned)(layout.m_streamCount != 0
					? layout.m_streams[0].m_strideBytes : 0u));
			return (ShaderResult)mapPlanResult(planResult);
		}
	}

	VariantEntry *slot = allocVariant();
	if (slot == 0)
	{
		return kShaderResultOutOfMemory;
	}
	zeroMemory(slot, sizeof(*slot));

	emit::VertexCodeResult codeResult;
	zeroMemory(&codeResult, sizeof(codeResult));
	if (!emit::buildVertexCode(m_vertexUsse, source, layout, plan, heapAlignment(),
		heapFirstBank(true), m_programs[program].m_programTag, &codeResult))
	{
		return kShaderResultOutOfMemory;
	}
	emit::SecondaryCodeResult secondaryResult;
	zeroMemory(&secondaryResult, sizeof(secondaryResult));
	if (!emit::buildSecondaryCode(m_vertexUsse, source, heapAlignment(),
		heapFirstBank(true), &secondaryResult))
	{
		return kShaderResultOutOfMemory;
	}

	// The backend contract always uses a 16-bit index list (glDrawArrays is converted to
	// a synthetic index list), so the vertex PDS must be built for an indexed stream.
	// Derive that from the layout the caller supplied: the compiled GXP from
	// SceShaccCg never carries the gxm patcher's INDEXED/INSTANCED program flags.
	bool instanced = (source.m_reflection.m_rawProgramFlags & 0x00020000u) != 0u;
	bool indexed = false; // PVR-proven path: direct stream fetch, index list in the VDM object
	for (uint32_t streamIndex = 0; streamIndex < layout.m_streamCount; streamIndex++)
	{
		if ((layout.m_streams[streamIndex].m_indexSource & 1u) != 0u)
		{
			instanced = true;
		}
	}
	{
		static uint32_t s_vertexCodeLogs = 0u;
		if (s_vertexCodeLogs < 2u)
		{
			s_vertexCodeLogs++;
			SGXL_LOG_INFO("sgxl: vertex code: primary=%u secondary=%u codeAddr=0x%X "
				"task=%u", source.m_code.m_primaryInstructionCount,
				source.m_code.m_secondaryInstructionCount,
				codeResult.m_codeAddress, codeResult.m_taskControl);
			const uint32_t *sec = (const uint32_t *)source.m_code.m_secondaryInstructions;
			if (sec != 0)
			{
				for (uint32_t w = 0; w < 10u
					&& w < source.m_code.m_secondaryInstructionCount * 2u; w++)
				{
					SGXL_LOG_INFO("sgxl: vertex SEC[%u] = 0x%08X", w, sec[w]);
				}
			}
			const uint32_t *pri = (const uint32_t *)source.m_code.m_primaryInstructions;
			if (pri != 0)
			{
				for (uint32_t w = 0; w < 10u
					&& w < source.m_code.m_primaryInstructionCount * 2u; w++)
				{
					SGXL_LOG_INFO("sgxl: vertex PRI[%u] = 0x%08X", w, pri[w]);
				}
			}
		}
	}
	emit::PdsProgram pds;
	zeroMemory(&pds, sizeof(pds));
	uint32_t patchCount = 0;
	if (!emit::buildVertexPds(m_vertexPds, layout.m_attributes, layout.m_attributeCount,
		layout.m_streams, layout.m_streamCount, codeResult.m_codeAddress,
		codeResult.m_taskControl, instanced ? source.m_reflection.m_vertex.m_instanceData : 0u,
		indexed ? source.m_reflection.m_vertex.m_indexData : 0u, instanced, indexed, &pds,
		slot->m_patches, &patchCount))
	{
		return kShaderResultOutOfMemory;
	}
	if (patchCount > kMaxVertexAttributes)
	{
		return kShaderResultInvalidArgument;
	}
	raiseVariantHeapWatermark(true);

	uint32_t secondaryDataSize = 0;
	{
		static uint32_t s_vertexVariantLogs = 0u;
		if (s_vertexVariantLogs < 3u)
		{
			SGXL_LOG_INFO("sgxl: vertex variant indexData=0x%X indexedFlag=%u attrs=%u "
				"streams=%u stride=%u reg0=%u reg1=%u off0=%u off1=%u code=0x%X "
				"inputMask=%08X/%08X formatMask=%08X/%08X outMask=%08X",
				source.m_reflection.m_vertex.m_indexData, indexed ? 1u : 0u,
				layout.m_attributeCount, layout.m_streamCount,
				layout.m_streamCount != 0u ? layout.m_streams[0].m_strideBytes : 0u,
				layout.m_attributeCount > 0u ? layout.m_attributes[0].m_registerIndex : 0u,
				layout.m_attributeCount > 1u ? layout.m_attributes[1].m_registerIndex : 0u,
				layout.m_attributeCount > 0u ? layout.m_attributes[0].m_byteOffset : 0u,
				layout.m_attributeCount > 1u ? layout.m_attributes[1].m_byteOffset : 0u,
				codeResult.m_codeAddress,
				source.m_reflection.m_vertex.m_inputMask[0],
				source.m_reflection.m_vertex.m_inputMask[1],
				source.m_reflection.m_vertex.m_inputRegFormatMask[0],
				source.m_reflection.m_vertex.m_inputRegFormatMask[1],
				source.m_reflection.m_vertex.m_outputMask);
			s_vertexVariantLogs++;
		}
	}
	const uint32_t secondarySize = emit::secondaryPdsSizeBytes(
		source.m_reflection.m_secondaryDmaEntryCount, &secondaryDataSize);

	slot->m_used = 1;
	slot->m_stage = kShaderVertex;
	slot->m_refCount = 1;
	slot->m_hash = hash;
	slot->m_hash2 = 0;
	slot->m_program = program;
	slot->m_layoutHash = hash;

	ProgramVariantInfo &info = slot->m_info;
	fillProgramCommonInfo(&info, source);
	info.m_stage = kShaderVertex;
	info.m_flags = plan.m_flags;
	info.m_primaryCodeAddress = codeResult.m_codeAddress;
	info.m_primaryInstructionCount = codeResult.m_instructionCount;
	info.m_secondaryCodeAddress = secondaryResult.m_codeAddress;
	info.m_secondaryInstructionCount = secondaryResult.m_instructionCount;
	info.m_pdsProgramAddress = pds.m_address;
	info.m_pdsDataSizeBytes = pds.m_dataSizeBytes;
	info.m_pdsTotalSizeBytes = pds.m_totalSizeBytes;
	info.m_pdsBlockAlignment = 16u;
	info.m_secondaryPdsAddress = kInvalidGpuAddress;
	info.m_secondaryPdsDataSizeBytes = secondaryDataSize;
	info.m_secondaryPdsSizeBytes = secondarySize;
	info.m_taskControl[0] = codeResult.m_codeAddress;
	info.m_taskControl[1] = codeResult.m_taskControl;
	info.m_taskControl[2] = 0;
	info.m_dmsWord = plan.m_dmsWord;
	info.m_maxInputInstancesPerTask = plan.m_maxInputInstancesPerTask;
	info.m_maxVerticesPerPartition = plan.m_maxVerticesPerPartition;
	info.m_codeEntryAddress = codeResult.m_codeAddress;
	info.m_codeInstructionCount = codeResult.m_instructionCount;
	info.m_streamMask = plan.m_streamMask;
	info.m_attributeCount = layout.m_attributeCount;
	info.m_streamCount = layout.m_streamCount;
	info.m_streamPatches = slot->m_patches;
	info.m_streamPatchCount = patchCount;
	{
		uint32_t payloadBytes = 0;
		for (uint32_t i = 0; i < layout.m_attributeCount; i++)
		{
			const uint32_t formatSize = emit::attributeFormatSize(layout.m_attributes[i].m_format);
			payloadBytes += ((layout.m_attributes[i].m_componentCount * formatSize + 3u)
				>> 2) * 4u;
		}
		info.m_attributePayloadBytes = payloadBytes;
	}
	info.m_pdsFlags = 0x700u;
	if (source.m_reflection.m_resources.m_textureBufferWords != 0)
	{
		info.m_pdsFlags = 0x740u;
	}
	if (source.m_reflection.m_resources.m_dataBufferWords != 0)
	{
		info.m_pdsFlags = source.m_reflection.m_resources.m_textureBufferWords != 0 ? 0x7c0u
			: 0x780u;
	}

	m_stats.m_liveVariants++;
	m_stats.m_variantCacheMisses++;
	*outVariant = (VariantId)(slot - m_variants);
	return kShaderResultOk;
}

ShaderResult StockProgramLayer::createFragmentVariant(ProgramId program,
	const FragmentVariantDesc &desc, VariantId *outVariant)
{
	if (outVariant == 0 || m_initialized == 0)
	{
		return kShaderResultInvalidArgument;
	}
	*outVariant = kInvalidVariantId;

	if (program >= m_maxPrograms || m_programs[program].m_used == 0)
	{
		return kShaderResultInvalidArgument;
	}
	const CompiledProgram &source = m_programs[program].m_program;
	if (m_programs[program].m_stage != kShaderFragment)
	{
		return kShaderResultInvalidArgument;
	}
	if (m_programs[program].m_hasLiteralBuffer != 0)
	{
		return kShaderResultUnsupported;
	}

	// Resolve the vertex link program (texcoord remap source).
	const ReflectionMetadata *vertexLink = 0;
	if (desc.m_vertexLinkProgram != kInvalidProgramId)
	{
		if (desc.m_vertexLinkProgram >= m_maxPrograms
			|| m_programs[desc.m_vertexLinkProgram].m_used == 0
			|| m_programs[desc.m_vertexLinkProgram].m_stage != kShaderVertex)
		{
			return kShaderResultInvalidArgument;
		}
		vertexLink = &m_programs[desc.m_vertexLinkProgram].m_program.m_reflection;
	}

	// Look up the cached variant before planning: planning is only needed to emit a miss.
	const uint64_t hash = emit::hashFragmentVariant(desc);
	const uint64_t hash2 = desc.m_vertexLinkProgram;
	if ((m_config.m_flags & kProgramLayerReusePrograms) != 0)
	{
		VariantEntry *cached = findVariant(program, kShaderFragment, hash, hash2);
		if (cached != 0)
		{
			cached->m_refCount++;
			m_stats.m_variantCacheHits++;
			*outVariant = (VariantId)(cached - m_variants);
			return kShaderResultOk;
		}
	}

	emit::FragmentEmitPlan plan;
	{
		const emit::PlanResult planResult = emit::planFragmentVariant(source, desc, vertexLink,
			m_usseRegisterCount, &plan);
		if (planResult != emit::kPlanOk)
		{
			return (ShaderResult)mapPlanResult(planResult);
		}
	}

	VariantEntry *slot = allocVariant();
	if (slot == 0)
	{
		return kShaderResultOutOfMemory;
	}

	emit::FragmentCodeResult codeResult;
	zeroMemory(&codeResult, sizeof(codeResult));
	if (!emit::buildFragmentCode(m_fragmentUsse, source, plan, heapAlignment(),
		heapFirstBank(false), m_programs[program].m_programTag, &codeResult))
	{
		return kShaderResultOutOfMemory;
	}
	emit::SecondaryCodeResult secondaryResult;
	zeroMemory(&secondaryResult, sizeof(secondaryResult));
	if (!emit::buildSecondaryCode(m_fragmentUsse, source, heapAlignment(),
		heapFirstBank(false), &secondaryResult))
	{
		return kShaderResultOutOfMemory;
	}
	emit::PdsProgram pds;
	zeroMemory(&pds, sizeof(pds));
	if (!emit::buildFragmentPds(m_fragmentPds, source.m_reflection.m_fragment.m_inputs,
		source.m_reflection.m_fragment.m_inputCount, plan.m_texCoordRemap,
		codeResult.m_codeAddress, codeResult.m_taskControl, &pds))
	{
		return kShaderResultOutOfMemory;
	}
	raiseVariantHeapWatermark(false);
	{
		static uint32_t s_fpdsDumps = 0u;
		if (s_fpdsDumps < 6u && source.m_reflection.m_fragment.m_inputCount <= 2u)
		{
			s_fpdsDumps++;
			const uint32_t *words = m_fragmentPds.wordsAt(pds.m_offset);
			SGXL_UNUSED(words); // only read by the debug log below
			const uint32_t total = pds.m_totalSizeBytes / 4u;
			SGXL_LOG_INFO("sgxl: FPDS dump raw=0x%08X inputs=%u total=%u dataSize=%u "
				"codeAddr=0x%X task=%u", source.m_reflection.m_rawProgramFlags,
				source.m_reflection.m_fragment.m_inputCount, total,
				pds.m_dataSizeBytes, codeResult.m_codeAddress,
				codeResult.m_taskControl);
			for (uint32_t w = 0; w < total && w < 48u; w++)
			{
				SGXL_LOG_INFO("sgxl: FPDS[%02u] = 0x%08X", w, words[w]);
			}
		}
	}

	uint32_t secondaryDataSize = 0;
	const uint32_t secondarySize = emit::secondaryPdsSizeBytes(
		source.m_reflection.m_secondaryDmaEntryCount, &secondaryDataSize);

	zeroMemory(slot, sizeof(*slot));
	slot->m_used = 1;
	slot->m_stage = kShaderFragment;
	slot->m_refCount = 1;
	slot->m_hash = hash;
	slot->m_hash2 = hash2;
	slot->m_program = program;

	ProgramVariantInfo &info = slot->m_info;
	fillProgramCommonInfo(&info, source);
	info.m_stage = kShaderFragment;
	info.m_flags = plan.m_variantFlags;
	info.m_primaryCodeAddress = codeResult.m_codeAddress;
	info.m_primaryInstructionCount = codeResult.m_instructionCount;
	info.m_secondaryCodeAddress = secondaryResult.m_codeAddress;
	info.m_secondaryInstructionCount = secondaryResult.m_instructionCount;
	info.m_pdsProgramAddress = pds.m_address;
	info.m_pdsDataSizeBytes = pds.m_dataSizeBytes;
	info.m_pdsTotalSizeBytes = pds.m_totalSizeBytes;
	info.m_pdsBlockAlignment = 16u;
	info.m_secondaryPdsAddress = kInvalidGpuAddress;
	info.m_secondaryPdsDataSizeBytes = secondaryDataSize;
	info.m_secondaryPdsSizeBytes = secondarySize;
	info.m_taskControl[0] = codeResult.m_codeAddress;
	info.m_taskControl[1] = codeResult.m_taskControl;
	info.m_taskControl[2] = 0;
	info.m_dmsWord = plan.m_dmsWord;
	info.m_outputFormat = plan.m_outputFormat;
	info.m_msaaMode = desc.m_msaaMode;
	info.m_blendMode = plan.m_blendMode;
	info.m_codeEntryAddress = codeResult.m_codeAddress;
	info.m_codeInstructionCount = codeResult.m_instructionCount;
	{
		static uint32_t s_fragInfoLogs = 0u;
		if (s_fragInfoLogs < 8u)
		{
			s_fragInfoLogs++;
			SGXL_LOG_INFO("sgxl: FRAGINFO raw=0x%08X outReg=%u outType=%u outComps=%u "
				"inCount=%u planOutFmt=%u blendMode=%u isp=0x%X pdsFlags=0x%X dms=0x%X",
				source.m_reflection.m_rawProgramFlags,
				source.m_reflection.m_fragment.m_outputRegister,
				source.m_reflection.m_fragment.m_outputRegisterType,
				source.m_reflection.m_fragment.m_outputComponentCount,
				source.m_reflection.m_fragment.m_inputCount, plan.m_outputFormat,
				plan.m_blendMode, plan.m_ispFlags, plan.m_pdsFlags, plan.m_dmsWord);
			const ProgramFragmentInput *finputs = source.m_reflection.m_fragment.m_inputs;
			SGXL_UNUSED(finputs);
			for (uint32_t fi = 0; fi < source.m_reflection.m_fragment.m_inputCount && fi < 3u; fi++)
			{
				SGXL_LOG_INFO("sgxl: FRAGIN[%u] word=0x%08X tex=%u iter=0x%X samp=0x%X", fi,
					finputs[fi].m_inputWord, finputs[fi].m_textureIndex,
					finputs[fi].m_iteratorBits, finputs[fi].m_samplerBits);
			}
		}
	}
	info.m_ispFlags = plan.m_ispFlags;
	info.m_passFlags = plan.m_passFlags;
	info.m_pdsFlags = plan.m_pdsFlags;
	info.m_fragmentProgramEnable = plan.m_fragmentProgramEnable;

	info.m_vertexLinkProgram = desc.m_vertexLinkProgram;
	info.m_textureIndexCount = 0;
	info.m_fragmentInputCount = 0;

	{
		const ProgramFragmentInput *inputs = source.m_reflection.m_fragment.m_inputs;
		const uint32_t inputCount = source.m_reflection.m_fragment.m_inputCount;
		// All fragment inputs in GXP order (gxmPdsBuildFragmentProgram consumes every input;
		// low nibble 0xf marks a non-sampled input that only gets a DOUTI iterator).
		for (uint32_t inputIndex = 0; inputIndex < inputCount &&
			info.m_fragmentInputCount < ProgramVariantInfo::kMaxFragmentInputs;
			inputIndex++)
		{
			const uint32_t fragmentSlot = info.m_fragmentInputCount++;
			const bool sampled = (inputs[inputIndex].m_inputWord & 0xFu) != 0xFu;
			info.m_fragmentInputSampled[fragmentSlot] = sampled ? 1u : 0u;
			info.m_fragmentInputTextureIndices[fragmentSlot] = inputs[inputIndex].m_textureIndex;
			info.m_fragmentInputIteratorBits[fragmentSlot] = inputs[inputIndex].m_iteratorBits;
			info.m_fragmentInputSamplerBits[fragmentSlot] = inputs[inputIndex].m_samplerBits;
			info.m_fragmentInputWords[fragmentSlot] = inputs[inputIndex].m_inputWord;
			if (!sampled)
			{
				continue;
			}
			if (info.m_textureIndexCount < ProgramVariantInfo::kMaxFragmentSamplers)
			{
				const uint32_t samplerSlot = info.m_textureIndexCount++;
				info.m_textureIndices[samplerSlot] = inputs[inputIndex].m_textureIndex;
				info.m_iteratorBits[samplerSlot] = inputs[inputIndex].m_iteratorBits;
				info.m_samplerBits[samplerSlot] = inputs[inputIndex].m_samplerBits;
				info.m_inputWords[samplerSlot] = inputs[inputIndex].m_inputWord;
			}
		}
	}
	for (uint32_t i = 0; i < kMaxFragmentTexCoords; i++)
	{
		info.m_texCoordRemap[i] = plan.m_texCoordRemap[i];
	}

	m_stats.m_liveVariants++;
	m_stats.m_variantCacheMisses++;
	*outVariant = (VariantId)(slot - m_variants);
	return kShaderResultOk;
}

void StockProgramLayer::destroyVariant(VariantId variant)
{
	if (m_initialized == 0 || variant >= m_maxVariants || m_variants[variant].m_used == 0)
	{
		return;
	}

	if (m_variants[variant].m_refCount > 1)
	{
		m_variants[variant].m_refCount--;
		return;
	}

	// The USSE/PDS heap bytes of a dead variant are not reclaimed: the emit heaps are
	// monotonic, so destroyVariant drops the bookkeeping only (per-frame programs are
	// reclaimed by resetFrameProgramHeaps).
	zeroMemory(&m_variants[variant], sizeof(m_variants[variant]));
	if (m_stats.m_liveVariants != 0)
	{
		m_stats.m_liveVariants--;
	}
}

void StockProgramLayer::resetFrameProgramHeaps()
{
	if (m_frameHeapBaseValid == 0u)
	{
		return;
	}
	m_vertexUsse.commitTo(m_frameHeapBase[0]);
	m_fragmentUsse.commitTo(m_frameHeapBase[1]);
	m_vertexPds.commitTo(m_frameHeapBase[2]);
	m_fragmentPds.commitTo(m_frameHeapBase[3]);
}

void StockProgramLayer::captureFrameProgramHeapBase()
{
	m_frameHeapBase[0] = m_vertexUsse.used();
	m_frameHeapBase[1] = m_fragmentUsse.used();
	m_frameHeapBase[2] = m_vertexPds.used();
	m_frameHeapBase[3] = m_fragmentPds.used();
	m_frameHeapBaseValid = 1u;
}

void StockProgramLayer::raiseVariantHeapWatermark(bool vertexStage)
{
	// Use() is the heap cursor right after the variant's code/PDS was emitted (and before
	// this frame's per-kick programs). Keeping the watermark at/above it guarantees the
	// next beginFrame() reset never truncates a cached variant, including when a frame
	// mixes variants from multiple programs (e.g. GL1 FFP and GL2 Cg).
	if (vertexStage)
	{
		m_frameHeapBase[0] = m_vertexUsse.used();
		m_frameHeapBase[2] = m_vertexPds.used();
	}
	else
	{
		m_frameHeapBase[1] = m_fragmentUsse.used();
		m_frameHeapBase[3] = m_fragmentPds.used();
	}
	m_frameHeapBaseValid = 1u;
}

ShaderResult StockProgramLayer::buildFrameKickBundle(const FrameKickBundleDesc &desc,
	FrameKickBundle *outBundle)
{
	// docs/design/PRODUCTION_DRAW_PATH.md section 3 hand-off. All blocks are emitted into
	// the configured heaps; annotations record every device-address-bearing word.
	if (outBundle == 0 || m_initialized == 0)
	{
		SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (InvalidArgument)", __LINE__);
		return kShaderResultInvalidArgument;
	}
	zeroMemory(outBundle, sizeof(*outBundle));
	outBundle->m_structVersion = kCompiledProgramVersion;
	outBundle->m_constantBlockDmaWordIndex = 0xFFFFFFFFu;
	outBundle->m_fragmentConstantBlockDmaWordIndex = 0xFFFFFFFFu;
	const bool clearOnly = (desc.m_flags & kFrameBundleClearOnly) != 0;

	const ProgramEntry *vertexProgram = 0;
	const ProgramEntry *fragmentProgram = 0;
	const ProgramVariantInfo *fragmentInfo = 0;
	if (!clearOnly)
	{
		if (desc.m_vertexVariant >= m_maxVariants
			|| m_variants[desc.m_vertexVariant].m_used == 0
			|| m_variants[desc.m_vertexVariant].m_stage != kShaderVertex)
		{
			SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (InvalidArgument)", __LINE__);
			return kShaderResultInvalidArgument;
		}
		if (desc.m_fragmentVariant >= m_maxVariants
			|| m_variants[desc.m_fragmentVariant].m_used == 0
			|| m_variants[desc.m_fragmentVariant].m_stage != kShaderFragment)
		{
			SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (InvalidArgument)", __LINE__);
			return kShaderResultInvalidArgument;
		}
		vertexProgram = &m_programs[m_variants[desc.m_vertexVariant].m_program];
		fragmentProgram = &m_programs[m_variants[desc.m_fragmentVariant].m_program];
		if (fragmentProgram->m_stage != kShaderFragment)
		{
			SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (InvalidArgument)", __LINE__);
			return kShaderResultInvalidArgument;
		}
		fragmentInfo = &m_variants[desc.m_fragmentVariant].m_info;
		outBundle->m_vertexVariant = m_variants[desc.m_vertexVariant].m_info;
		outBundle->m_fragmentVariant = m_variants[desc.m_fragmentVariant].m_info;

		// GXP literal/constant block (gxm context_flush.c gxmContextWriteConstantBlock):
		// the compiler references literals and buffer addresses through a constant block
		// that a bufferIndex==19 DMA entry copies into USSE registers. Build its words
		// here from the reflection: literals go in directly, default-uniform-buffer refs
		// are patched per draw by the provider.
		{
			const ReflectionMetadata &vertexReflection = vertexProgram->m_program.m_reflection;
			uint32_t blockWords = vertexReflection.m_resources.m_dataBufferWords;
			if (blockWords > FrameKickBundle::kg_maxConstantBlockWords)
			{
				blockWords = FrameKickBundle::kg_maxConstantBlockWords;
			}
			if (blockWords != 0u)
			{
				for (uint32_t word = 0; word < blockWords; word++)
				{
					outBundle->m_constantBlockWords[word] = 0u;
				}
				for (uint32_t i = 0; i < vertexReflection.m_literalCount; i++)
				{
					const ProgramLiteral &literal = vertexReflection.m_literals[i];
					if (literal.m_dataWord < blockWords)
					{
						outBundle->m_constantBlockWords[literal.m_dataWord] = literal.m_value;
					}
				}
				for (uint32_t i = 0; i < vertexReflection.m_bufferRefCount; i++)
				{
					const ProgramBufferRef &ref = vertexReflection.m_bufferRefs[i];
					// gxm buffer index 14 is the default (app written) uniform buffer.
					if (ref.m_bufferIndex == 14u && ref.m_dataWord < blockWords &&
						outBundle->m_constantBlockDefaultUbPatchCount < 8u)
					{
						const uint32_t patchIndex = outBundle->m_constantBlockDefaultUbPatchCount++;
						outBundle->m_constantBlockDefaultUbPatchWord[patchIndex] = ref.m_dataWord;
						outBundle->m_constantBlockDefaultUbPatchByteOffset[patchIndex] =
							ref.m_byteOffset;
					}
					else if (ref.m_bufferIndex < 14u && ref.m_dataWord < blockWords &&
						outBundle->m_constantUboRefCount < 8u)
					{
						const uint32_t uboRef = outBundle->m_constantUboRefCount++;
						outBundle->m_constantUboRefDataWord[uboRef] = ref.m_dataWord;
						outBundle->m_constantUboRefBufferIndex[uboRef] = ref.m_bufferIndex;
						outBundle->m_constantUboRefOffset[uboRef] = ref.m_byteOffset;
						SGXL_LOG_DEBUG("sgxl: vertex UBO ref bufferIndex=%u dataWord=%u offset=%u",
							(unsigned)ref.m_bufferIndex, (unsigned)ref.m_dataWord,
							(unsigned)ref.m_byteOffset);
					}
				}
				for (uint32_t i = 0; i < vertexReflection.m_constantTextureCount &&
					outBundle->m_constantTextureCount < FrameKickBundle::kg_maxConstantTextureRefs; i++)
				{
					const ProgramConstantTexture &ref = vertexReflection.m_constantTextures[i];
					if (ref.m_dataWord < blockWords)
					{
						const uint32_t slot = outBundle->m_constantTextureCount++;
						outBundle->m_constantTextureDataWord[slot] = ref.m_dataWord;
						outBundle->m_constantTextureWord[slot] = ref.m_textureWord;
					}
				}
				outBundle->m_constantBlockWordCount = blockWords;
			}
		}

		// Fragment-stage GXP literal/constant block (same gxmContextWriteConstantBlock
		// contract). A discard/fragment-data-buffer program (e.g. the GL1 alpha-test
		// variant: 1 literal word) reads it through its bufferIndex==19 DMA entry, so it
		// must be staged and its device address patched exactly like the vertex block.
		{
			const ReflectionMetadata &fragmentReflection = fragmentProgram->m_program.m_reflection;
			uint32_t blockWords = fragmentReflection.m_resources.m_dataBufferWords;
			if (blockWords > FrameKickBundle::kg_maxConstantBlockWords)
			{
				blockWords = FrameKickBundle::kg_maxConstantBlockWords;
			}
			if (blockWords != 0u)
			{
				for (uint32_t word = 0; word < blockWords; word++)
				{
					outBundle->m_fragmentConstantBlockWords[word] = 0u;
				}
				for (uint32_t i = 0; i < fragmentReflection.m_literalCount; i++)
				{
					const ProgramLiteral &literal = fragmentReflection.m_literals[i];
					if (literal.m_dataWord < blockWords)
					{
						outBundle->m_fragmentConstantBlockWords[literal.m_dataWord] =
							literal.m_value;
					}
				}
				for (uint32_t i = 0; i < fragmentReflection.m_bufferRefCount; i++)
				{
					const ProgramBufferRef &ref = fragmentReflection.m_bufferRefs[i];
					if (ref.m_bufferIndex == 14u && ref.m_dataWord < blockWords &&
						outBundle->m_fragmentConstantBlockDefaultUbPatchCount < 8u)
					{
						const uint32_t patchIndex =
							outBundle->m_fragmentConstantBlockDefaultUbPatchCount++;
						outBundle->m_fragmentConstantBlockDefaultUbPatchWord[patchIndex] =
							ref.m_dataWord;
						outBundle->m_fragmentConstantBlockDefaultUbPatchByteOffset[patchIndex] =
							ref.m_byteOffset;
					}
					else if (ref.m_bufferIndex < 14u && ref.m_dataWord < blockWords &&
						outBundle->m_fragmentConstantUboRefCount < 8u)
					{
						const uint32_t uboRef = outBundle->m_fragmentConstantUboRefCount++;
						outBundle->m_fragmentConstantUboRefDataWord[uboRef] = ref.m_dataWord;
						outBundle->m_fragmentConstantUboRefBufferIndex[uboRef] = ref.m_bufferIndex;
						outBundle->m_fragmentConstantUboRefOffset[uboRef] = ref.m_byteOffset;
						SGXL_LOG_DEBUG("sgxl: fragment UBO ref bufferIndex=%u dataWord=%u offset=%u",
							(unsigned)ref.m_bufferIndex, (unsigned)ref.m_dataWord,
							(unsigned)ref.m_byteOffset);
					}
				}
				for (uint32_t i = 0; i < fragmentReflection.m_constantTextureCount &&
					outBundle->m_fragmentConstantTextureCount < FrameKickBundle::kg_maxConstantTextureRefs; i++)
				{
					const ProgramConstantTexture &ref = fragmentReflection.m_constantTextures[i];
					if (ref.m_dataWord < blockWords)
					{
						const uint32_t slot = outBundle->m_fragmentConstantTextureCount++;
						outBundle->m_fragmentConstantTextureDataWord[slot] = ref.m_dataWord;
						outBundle->m_fragmentConstantTextureWord[slot] = ref.m_textureWord;
					}
				}
				outBundle->m_fragmentConstantBlockWordCount = blockWords;
			}
		}

		// Vertex PDS staging image + per-draw stream patch descriptors (draw-path
		// contract: stageVertexPdsForDraw copies then patches these words).
		const ProgramVariantInfo &vertexInfo = outBundle->m_vertexVariant;
		outBundle->m_vertexPdsDataSizeBytes = vertexInfo.m_pdsDataSizeBytes;
		outBundle->m_vertexPdsTotalSizeBytes = vertexInfo.m_pdsTotalSizeBytes;
		outBundle->m_vertexPdsBlockAlignment = 16u;
		outBundle->m_vertexAttributePayloadBytes = vertexInfo.m_attributePayloadBytes;
	outBundle->m_vertexDmsMaxInputInstances = vertexInfo.m_maxInputInstancesPerTask;
	outBundle->m_vertexDmsMaxVerticesPerPartition = vertexInfo.m_maxVerticesPerPartition;
	outBundle->m_vertexDmsWord = vertexInfo.m_dmsWord;
		const uint32_t pdsWordCount = vertexInfo.m_pdsTotalSizeBytes / 4u;
		const uint32_t pdsOffset = vertexInfo.m_pdsProgramAddress
			- m_config.m_vertexPdsBase;
		if (vertexInfo.m_pdsProgramAddress != kInvalidGpuAddress
			&& pdsWordCount != 0u && pdsWordCount <= FrameKickBundle::kg_maxVertexPdsWords
			&& m_vertexPds.isValid() && pdsOffset < m_vertexPds.size())
		{
			const uint32_t *pdsWords = m_vertexPds.wordsAt(pdsOffset);
			for (uint32_t i = 0; i < pdsWordCount; i++)
			{
				outBundle->m_vertexPdsWords[i] = pdsWords[i];
			}
			outBundle->m_vertexPdsWordCount = pdsWordCount;
		}
		const uint32_t streamPatchCount = vertexInfo.m_streamPatchCount;
		if (streamPatchCount <= kMaxVertexAttributes && vertexInfo.m_streamPatches != 0)
		{
			for (uint32_t i = 0; i < streamPatchCount; i++)
			{
				FrameVertexStreamPatch &patch = outBundle->m_vertexStreamPatches[i];
				patch.m_dataWord = vertexInfo.m_streamPatches[i].m_dataWord;
				patch.m_streamIndex = vertexInfo.m_streamPatches[i].m_streamIndex;
				patch.m_byteOffset = vertexInfo.m_streamPatches[i].m_byteOffset;
				patch.m_valueKind = kFramePatchVertexStreamDeviceAddress;
			}
			outBundle->m_vertexStreamPatchCount = streamPatchCount;
		}
	}

	// MTE/ISP state: the context defaults plus the program/region derived words.
	emit::MteState mteState;
	emit::initializeMteState(&mteState);
	// gxm context_state.c:305-326: region clip is in 32-pixel tile units with the ALL
	// flag in bit 31; the viewport is half-extent floats (960x544 -> 480,480,272,-272).
	if (desc.m_regionClipValid != 0u)
	{
		// GL scissor: caller-provided region clip (gxm sceGxmSetRegionClip encoding).
		mteState.m_regionClip[0] = desc.m_regionClip[0];
		mteState.m_regionClip[1] = desc.m_regionClip[1];
	}
	else if ((desc.m_fixMask & 0x01u) != 0u)
	{
		// gxm context_state.c sceGxmSetDefaultRegionClipAndViewport: the clip words carry
		// the LAST tile index (xMax>>5, yMax>>5), not the tile count.
		mteState.m_regionClip[0] = 0x80000000u | ((desc.m_regionXMax >> 5) & 0xffu);
		mteState.m_regionClip[1] = (desc.m_regionYMax >> 5) & 0xffu;
	}
	else
	{
		// Alternate encoding (internal mask bit0 off): raw pixel maxima, no viewport publish, no WRAP word.
		mteState.m_regionClip[0] = desc.m_regionXMax;
		mteState.m_regionClip[1] = desc.m_regionYMax;
	}
	if ((desc.m_fixMask & 0x01u) != 0u)
	{
		// gxm sceGxmSetViewport(xOffset, xScale, yOffset, yScale, zOffset, zScale): the default
		// full-surface viewport is derived from the current render surface (display mode or FBO
		// size). The display surface is flipped and off-screen FBOs are unflipped; the exact
		// derivation is shared with a host regression via shaders/viewport_words.h.
		sgxl::shaders::MteViewportInputs viewportInputs;
		memset(&viewportInputs, 0, sizeof(viewportInputs));
		viewportInputs.m_regionXMax = desc.m_regionXMax;
		viewportInputs.m_regionYMax = desc.m_regionYMax;
		viewportInputs.m_surfaceIsFramebuffer = desc.m_surfaceIsFramebuffer;
		viewportInputs.m_viewportValid = desc.m_viewportValid;
		viewportInputs.m_viewportX = (int32_t)desc.m_viewportX;
		viewportInputs.m_viewportY = (int32_t)desc.m_viewportY;
		viewportInputs.m_viewportWidth = desc.m_viewportWidth;
		viewportInputs.m_viewportHeight = desc.m_viewportHeight;
		viewportInputs.m_viewportZValid = desc.m_viewportZValid;
		viewportInputs.m_viewportZOffsetBits = desc.m_viewportZOffset;
		viewportInputs.m_viewportZScaleBits = desc.m_viewportZScale;
		sgxl::shaders::buildMteViewportWords(viewportInputs, mteState.m_viewport);
	}
	else
	{
		// Alternate path (internal mask bit0 off): leave the WRAP/reserved words out of the dirty mask.
		mteState.m_dirty &= ~(emit::kMteDirtyReserved0 | emit::kMteDirtyReserved1);
	}
	if (fragmentInfo != 0)
	{
		// gxm context_state.c gxmContextUpdateFront/BackFragmentProgram: the ISP words
		// carry the fragment program's pass-type bits inside GXM_ISP_FRAGMENT_PROGRAM_MASK.
		const uint32_t kIspFragmentProgramMask = 0x0e200000u;
		mteState.m_frontIsp = (mteState.m_frontIsp & ~kIspFragmentProgramMask)
			| fragmentInfo->m_ispFlags;
		mteState.m_backIsp = (mteState.m_backIsp & ~kIspFragmentProgramMask)
			| fragmentInfo->m_ispFlags;
	}
	if (desc.m_ispDepthValid != 0u)
	{
		// gxm context_state.c:80-134 keeps the depth function and depth-write enable in the
		// front/back ISP words (masks GXM_ISP_DEPTH_FUNC 0x01c00000 and
		// GXM_ISP_DEPTH_WRITE_DISABLE 0x00100000; glDepthFunc/glDepthMask mapping is done by
		// the bundle provider).
		const uint32_t kIspDepthMask = 0x01c00000u | 0x00100000u;
		mteState.m_frontIsp = (mteState.m_frontIsp & ~kIspDepthMask) | desc.m_ispDepthBits;
		mteState.m_backIsp = (mteState.m_backIsp & ~kIspDepthMask) | desc.m_ispDepthBits;
	}
	if (desc.m_ispBiasValid != 0u)
	{
		// GL_POLYGON_OFFSET_FILL: PVR SGX543/544 ISP control word B depth-bias fields
		// (DBIASUNITS [20:16], DBIASFACTOR [25:21]) in the MTE front/back bias words.
		mteState.m_frontBias = desc.m_ispBiasWord;
		mteState.m_backBias = desc.m_ispBiasWord;
		mteState.m_dirty |= emit::kMteDirtyFrontBias | emit::kMteDirtyBackBias;
	}
	if (desc.m_ispVisibilityEnable != 0u)
	{
		// Occlusion-query visibility test in memory (core/query_state.h): ISP word A carries
		// enable + index-high + op; ISP word B carries the low 12 index bits. GXM encodes the op
		// in ISP word A (INCREMENT 0, SET 0x40000); the index split matches
		// sceGxmSetFront/BackVisibilityTestIndex. Each state group's words are emitted from
		// defaults, so a group without query state leaves the visibility bits clear.
		const uint32_t index = desc.m_ispVisibilityIndex & query::kVisibilityIndexLowMask;
		const uint32_t ispMask = query::kVisibilityIndexHighMask |
			query::kVisibilityEnableBit | query::kVisibilityOpBit;
		const uint32_t ispBits = query::visibilityIspBits(index, desc.m_ispVisibilityOp);
		mteState.m_frontIsp = (mteState.m_frontIsp & ~ispMask) | ispBits;
		mteState.m_backIsp = (mteState.m_backIsp & ~ispMask) | ispBits;
		mteState.m_frontBias = query::visibilityBiasWord(mteState.m_frontBias, index);
		mteState.m_backBias = query::visibilityBiasWord(mteState.m_backBias, index);
		mteState.m_dirty |= emit::kMteDirtyFrontIsp | emit::kMteDirtyBackIsp |
			emit::kMteDirtyFrontBias | emit::kMteDirtyBackBias;
	}
	if (desc.m_ispStencilValid != 0u)
	{
		// gxm context_state.c:184-234: the stencil test lives in ISP word C (front/back)
		// and in ISP word A (SREF bits [7:0], CPRES bit8 = enable, 2SIDED bit11).
		const uint32_t kIspStencilMask = 0x000009FFu;
		mteState.m_frontIsp = (mteState.m_frontIsp & ~kIspStencilMask) |
			(desc.m_ispStencilIspBits & kIspStencilMask);
		mteState.m_backIsp = (mteState.m_backIsp & ~kIspStencilMask) |
			(desc.m_ispStencilIspBits & kIspStencilMask);
		mteState.m_frontStencil = desc.m_ispStencilWordFront;
		mteState.m_backStencil = desc.m_ispStencilWordBack;
		mteState.m_dirty |= emit::kMteDirtyFrontIsp | emit::kMteDirtyBackIsp |
			emit::kMteDirtyFrontStencil | emit::kMteDirtyBackStencil;
	}
	if (desc.m_ispObjectTypeValid != 0u)
	{
		// ISP control word A object type [18:15]: triangles = 0, lines = 1, point/sprite modes
		// 2..4. Without this a line/point draw keeps the triangle object type and the ISP
		// rasterizes nothing (PVR aui32GLESPrimToISPPrim / ISPA_OBJTYPE_*). This is independent
		// of the depth state, so it must NOT live inside the depth-bits branch.
		const uint32_t kIspObjectTypeMask = SGXL_ISP_POLYGON_MODE_MASK;
		mteState.m_frontIsp = (mteState.m_frontIsp & ~kIspObjectTypeMask) |
			(desc.m_ispObjectType & kIspObjectTypeMask);
		mteState.m_backIsp = (mteState.m_backIsp & ~kIspObjectTypeMask) |
			(desc.m_ispObjectType & kIspObjectTypeMask);
	}

	if (desc.m_ispPointLineWidthValid != 0u)
	{
		mteState.m_frontIsp = (mteState.m_frontIsp & 0x0FFFFFFFu) | desc.m_ispPointLineWidth;
		mteState.m_backIsp = (mteState.m_backIsp & 0x0FFFFFFFu) | desc.m_ispPointLineWidth;
	}

	if (vertexProgram != 0)
	{
		// MTE vertex-output words: the raw GXP outputs word is the hardware encoding
		// (gxmContextUpdateVertexOutputs, context.c:23-40 stores these words).
		const ReflectionMetadata &reflection = vertexProgram->m_program.m_reflection;
		mteState.m_vertexOutputs = reflection.m_vertex.m_outputRegisterMask[0];
		mteState.m_vertexOutputs2 = reflection.m_vertex.m_outputRegisterMask[1];
		mteState.m_texCoordOutputs = reflection.m_vertex.m_outputTexCoordMask;

		{
			static const void *s_lastVoutProgram = 0;
			static uint32_t s_voutLogs = 0u;
			if (s_lastVoutProgram != vertexProgram && s_voutLogs < 40u)
			{
				s_lastVoutProgram = vertexProgram;
				s_voutLogs++;
				SGXL_LOG_INFO("sgxl: VOUT outputs=0x%08X outputs2=0x%08X texCoord=0x%08X "
					"inMask=0x%08X/0x%08X regFmt=0x%08X/0x%08X",
					reflection.m_vertex.m_outputRegisterMask[0],
					reflection.m_vertex.m_outputRegisterMask[1],
					reflection.m_vertex.m_outputTexCoordMask,
					reflection.m_vertex.m_inputMask[0], reflection.m_vertex.m_inputMask[1],
					reflection.m_vertex.m_inputRegFormatMask[0],
					reflection.m_vertex.m_inputRegFormatMask[1]);
			}
		}
	}
	const bool publishPdsState = desc.m_forcePdsState != 0u || fragmentInfo != 0;
	if (publishPdsState)
	{
		// gxm context_flush.c gxmPdsWriteStateWords: PDS_STATE = fragment DMA block
		// address/size, DMS flags, fragment PDS (texture-state) block address/size.
		// Zero words here made the 3D stage dereference address 0 as soon as the pixel
		// event program actually started shading tiles.
		mteState.m_dirty |= emit::kMteDirtyPdsState;
		mteState.m_pdsState[0] = 0u; // patched by the backend with the staged DMA block
		mteState.m_pdsState[1] = fragmentInfo != 0 ? fragmentInfo->m_dmsWord : 0u;
		uint32_t fragmentPdsWord = 0u;
		if (fragmentInfo != 0)
		{
			fragmentPdsWord = ((fragmentInfo->m_pdsProgramAddress >> 4u) & 0x0fffffffu)
				| (((fragmentInfo->m_pdsDataSizeBytes >> 4u) & 0x1fu) << 27u);
		}
		mteState.m_pdsState[2] = fragmentPdsWord;
		{
			static uint32_t s_pdsLogs = 0u;
			if (s_pdsLogs < 4u)
			{
				SGXL_LOG_INFO("sgxl: pdsState words = 0x%08X 0x%08X 0x%08X (fragmentPdsWord=0x%08X)",
					mteState.m_pdsState[0], mteState.m_pdsState[1],
					mteState.m_pdsState[2], fragmentPdsWord);
				s_pdsLogs++;
			}
		}
		outBundle->m_fragmentPdsStateGroupWord = fragmentPdsWord;
		outBundle->m_fragmentDmsWord = mteState.m_pdsState[1];
	}
	// EURASIA_MTE_DRAWCLIPPEDEDGES (TACTLPRES MTECTRL bit 19 = 0x00080000): the TA
	// otherwise drops the clipped edge parts of primitives. A large point sprite spans
	// many 32-pixel tiles, so without this bit only its interior tiles survive and the
	// sprite collapses to ~1 px. PVR programs 0x00088000 = W_CLAMP|DRAWCLIPPEDEDGES for
	// every draw; gxm's default cull state carries only W_CLAMP.
	if ((desc.m_ispObjectType & SGXL_ISP_POLYGON_MODE_MASK) >=
		SGXL_GXM_POLYGON_MODE_POINT_10UV)
	{
		mteState.m_cull |= SGXL_MTE_DRAWCLIPPEDEDGES;
	}
	outBundle->m_mteState = mteState;
	{
		static uint32_t s_baseLog = 0u;
		if (s_baseLog < 4u)
		{
			SGXL_LOG_INFO("sgxl: program layer pdsState base/dirty: dirty=0x%X base=%u word2=%u",
				mteState.m_dirty, outBundle->m_pdsStateBaseWordIndex,
				outBundle->m_pdsStateWordIndex);
			s_baseLog++;
		}
	}
	outBundle->m_pdsStateWordIndex = 0xFFFFFFFFu;
	if ((mteState.m_dirty & emit::kMteDirtyPdsState) != 0u)
	{
		uint32_t index = 1u; // dirty header word
		index += (mteState.m_dirty & emit::kMteDirtyFrontIsp) != 0u ? 1u : 0u;
		index += (mteState.m_dirty & emit::kMteDirtyFrontBias) != 0u ? 1u : 0u;
		index += (mteState.m_dirty & emit::kMteDirtyFrontStencil) != 0u ? 1u : 0u;
		index += (mteState.m_dirty & emit::kMteDirtyBackIsp) != 0u ? 1u : 0u;
		index += (mteState.m_dirty & emit::kMteDirtyBackBias) != 0u ? 1u : 0u;
		index += (mteState.m_dirty & emit::kMteDirtyBackStencil) != 0u ? 1u : 0u;
		outBundle->m_pdsStateWordIndex = index + 2u; // pdsState[0..1] then [2]
		outBundle->m_pdsStateBaseWordIndex = index; // pdsState[0]
	}
	else
	{
		outBundle->m_pdsStateBaseWordIndex = 0xFFFFFFFFu;
	}

	// 1) MTE state-copy job (the TA STATE object payload).
	if (desc.m_mteStateDataDeviceAddress == 0u
		|| !emit::buildStateJob(m_vertexUsse, heapFirstBank(true), mteState,
			desc.m_mteStateDataDeviceAddress, outBundle->m_mteStateWords, 25u,
			m_vertexPds, &outBundle->m_vertexStateJob))
	{
		SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (InvalidArgument)", __LINE__);
		return kShaderResultInvalidArgument;
	}
	outBundle->m_mteStateWordCount = outBundle->m_vertexStateJob.m_stateWordCount;

	// 2) A5E331FA terminate job: a 2-register copy program then the state-update program
	// (gxmContextWriteKickFence uses gxmMteGetCopyProgram(copyPrograms, 2)).
	GpuAddress terminateCopyAddress = 0;
	uint32_t terminateCopyInstructions = 0;
	if (!emit::emitMteCopyProgram(m_vertexUsse, heapFirstBank(true), 2u,
		&terminateCopyAddress, &terminateCopyInstructions))
	{
		SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (OutOfMemory)", __LINE__);
		return kShaderResultOutOfMemory;
	}
	if (!emit::buildStateUpdateProgram(m_vertexPds, 0u, 0u, desc.m_regionXMax,
		desc.m_regionYMax, terminateCopyAddress, 0u, &outBundle->m_terminateJob))
	{
		SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (OutOfMemory)", __LINE__);
		return kShaderResultOutOfMemory;
	}

	{
		static uint32_t s_surfaceLogs = 0u;
		if (s_surfaceLogs < 24u)
		{
			s_surfaceLogs++;
			SGXL_LOG_INFO("sgxl: bundle surface: eotData=0x%08X stride=0x%X clip=0x%X/0x%X "
				"control=0x%X msaa=%u flags=0x%X", desc.m_colorSurface.m_data,
				desc.m_colorSurface.m_stride, desc.m_colorSurface.m_clipMin,
				desc.m_colorSurface.m_clipMax, desc.m_colorSurface.m_control,
				desc.m_msaaMode, desc.m_flags);
		}
	}
	// 3) pixel-event (EDM) USSE programs + PDS program and the kick EDM fields.
	if (!emit::buildPixelEventUsse(m_fragmentUsse, heapFirstBank(false),
		desc.m_colorSurface, &outBundle->m_pixelEventUsse)
		|| !emit::buildPixelEventPds(m_fragmentPds, outBundle->m_pixelEventUsse,
			&outBundle->m_pixelEventPds, desc.m_fixMask, desc.m_msaaMode,
			desc.m_colorSurface.m_control & 3u))
	{
		SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (OutOfMemory)", __LINE__);
		return kShaderResultOutOfMemory;
	}
	outBundle->m_edmPixelPdsAddress = outBundle->m_pixelEventPds.m_pdsPlaceholder;
	outBundle->m_edmPixelPdsDataSize = outBundle->m_pixelEventPds.m_edmDataSize;
	outBundle->m_edmPixelPdsInfo = outBundle->m_pixelEventPds.m_info;

	// 4) hardware background object (mandatory for colour-enabled kicks).
	if ((desc.m_flags & kFrameBundleIncludeBackground) != 0)
	{
		if (!emit::buildBackgroundBundle(m_fragmentUsse, heapFirstBank(false),
			m_fragmentPds, desc.m_background, &outBundle->m_background))
		{
			SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (OutOfMemory)", __LINE__);
			return kShaderResultOutOfMemory;
		}
		for (uint32_t i = 0; i < 3u; i++)
		{
			outBundle->m_specObject[i] = outBundle->m_background.m_specObject[i];
		}
		outBundle->m_hasBackground = 1u;
	outBundle->m_doublePixelPartitions = desc.m_doublePixelPartitions;
	outBundle->m_surfaceIsFramebuffer = desc.m_surfaceIsFramebuffer;
		outBundle->m_fixMask = desc.m_fixMask;
	outBundle->m_backgroundWidth = desc.m_background.m_width;
		outBundle->m_backgroundHeight = desc.m_background.m_height;

	}

	// 5) uniform patch table: the constant-block references and the per-draw DMA block.
	if (vertexProgram != 0)
	{
		ProgramUniformLayout layout;
		if (getUniformLayout(m_variants[desc.m_vertexVariant].m_program, &layout)
			!= kShaderResultOk)
		{
			SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (Error)", __LINE__);
			return kShaderResultError;
		}
		outBundle->m_uniformLayout = layout;
		if (layout.m_secondaryDmaEntryCount != 0u)
		{
			// Validate the reflection's DMA table before it reaches hardware: the
			// SceShaccCg GXP can yield entries outside the gxm uniform-buffer range
			// (slots 0..14, 14 = the default buffer) or with fields the hardware format
			// cannot encode. Keep only entries the emitter can encode; keep buffer 19
			// (constant block) for the address patch below.
			ProgramSecondaryDmaEntry validEntries[8];
			zeroMemory(validEntries, sizeof(validEntries));
			uint32_t validCount = 0;
			for (uint32_t dmaIndex = 0; dmaIndex < layout.m_secondaryDmaEntryCount &&
				validCount < 8u; dmaIndex++)
			{
				const ProgramSecondaryDmaEntry &entry = layout.m_secondaryDmaEntries[dmaIndex];
				// gxmProgramWriteDmaBlock packs (wordCount-1) into 8 bits and the
				// destination USSE register into the next 8 bits, so the hardware format
				// accepts up to 256 words per entry and destination registers 0..255.
				// GL1 lighting needs a 70-word default-uniform-buffer block plus a 6-word
				// constant-block entry at register 70, so the caps must allow both.
				if (entry.m_bufferIndex < 20u && entry.m_offsetWords < 4096u &&
					entry.m_wordCount >= 1u && entry.m_wordCount <= 256u &&
					entry.m_destinationRegister < 256u)
				{
					// Entry 19 (gxm buffer index for the constant block) addresses a block
					// whose device address is staged later; its address word is index
					// 2*validCount in the DMA block (entries are two words each).
					if (entry.m_bufferIndex == 19u &&
						outBundle->m_constantBlockDmaWordIndex == 0xFFFFFFFFu)
					{
						outBundle->m_constantBlockDmaWordIndex = validCount * 2u;
					}
					validEntries[validCount++] = entry;
				}
				else
				{
					static uint32_t s_invalidDmaLogs = 0u;
					if (s_invalidDmaLogs < 4u)
					{
						s_invalidDmaLogs++;
						SGXL_LOG_WARN("sgxl: dropping invalid DMA entry %u (buf=%u off=%u "
							"dest=%u words=%u)", dmaIndex, entry.m_bufferIndex,
							entry.m_offsetWords, entry.m_destinationRegister,
							entry.m_wordCount);
					}
				}
			}
			// Record every default-UB (bufferIndex 14) DMA address word so the provider can
			// rebind all of them (a large default UB is split across multiple DMA entries).
			for (uint32_t dmaIndex = 0; dmaIndex < validCount; dmaIndex++)
			{
				if (validEntries[dmaIndex].m_bufferIndex == 14u &&
					outBundle->m_uniformDmaDefaultUbWordCount < 8u)
				{
					outBundle->m_uniformDmaDefaultUbWords[
						outBundle->m_uniformDmaDefaultUbWordCount++] = dmaIndex * 2u;
				}
			}
			sgxl::GpuAddress uniformBuffers[20];
			zeroMemory(uniformBuffers, sizeof(uniformBuffers));
			// Explicit GL uniform blocks: the draw path resolved each block's GL binding point
			// to a buffer device address (+ range offset) at its GXP buffer slot. The default
			// buffer (slot 14) still comes from the per-draw uniform address patched later.
			// Slots 15..19 are GXP special blocks (15 = texture block, 19 = constant block);
			// bufferIndex 19 is valid for vertex programs too (VTF constant block).
			for (uint32_t uboSlot = 0; uboSlot < 14u && uboSlot < 20u; uboSlot++)
			{
				uniformBuffers[uboSlot] = desc.m_uniformBufferAddresses[uboSlot];
			}
			emit::PdsProgram dmaProgram;
			const uint32_t dmaWords = validCount != 0u ? emit::writeSecondaryPdsBlock(
				outBundle->m_uniformDmaBlock, 16u, validEntries,
				validCount, uniformBuffers,
				outBundle->m_vertexVariant.m_secondaryCodeAddress, 2u, &dmaProgram) : 0u;
			if (dmaWords == 0u)
			{
				SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (Error)", __LINE__);
				return kShaderResultError;
			}
			SGXL_LOG_DEBUG("sgxl: uniform DMA layout count=%u/%u entries=%p dmaWords=%u "
				"secondaryCode=0x%08X", layout.m_secondaryDmaEntryCount, validCount,
				(const void *)layout.m_secondaryDmaEntries, dmaWords,
				outBundle->m_vertexVariant.m_secondaryCodeAddress);
			for (uint32_t dmaIndex = 0; dmaIndex < layout.m_secondaryDmaEntryCount &&
				dmaIndex < 8u; dmaIndex++)
			{
				SGXL_LOG_DEBUG("sgxl: DMAENTRY[%u] buf=%u off=%u dest=%u words=%u",
					dmaIndex, layout.m_secondaryDmaEntries[dmaIndex].m_bufferIndex,
					layout.m_secondaryDmaEntries[dmaIndex].m_offsetWords,
					layout.m_secondaryDmaEntries[dmaIndex].m_destinationRegister,
					layout.m_secondaryDmaEntries[dmaIndex].m_wordCount);
			}
			for (uint32_t dmaWord = 0; dmaWord < dmaWords && dmaWord < 16u; dmaWord++)
			{
				SGXL_LOG_DEBUG("sgxl: DMABLOCK[%02u] = 0x%08X", dmaWord,
					outBundle->m_uniformDmaBlock[dmaWord]);
			}
			if ((desc.m_fixMask & 0x100u) != 0u && dmaWords >= 6u)
			{
				// Internal mask bit8 (diagnostic, off by default): replace the DMA block's
				// secondary USSE code-ref with the primary vertex code address, isolating
				// the emitted secondary program from the DMA itself.
				outBundle->m_uniformDmaBlock[4] =
					outBundle->m_vertexVariant.m_primaryCodeAddress;
				outBundle->m_uniformDmaBlock[5] = 2u;
				SGXL_LOG_DEBUG("sgxl: DMA code-ref override -> primary code=0x%08X",
					outBundle->m_vertexVariant.m_primaryCodeAddress);
			}
			outBundle->m_uniformDmaWordCount = dmaWords;
			outBundle->m_uniformDmaDataSizeBytes = layout.m_secondaryPdsDataWords * 4u;
			outBundle->m_uniformDmaTotalSizeBytes = layout.m_secondaryPdsSizeBytes;
			outBundle->m_uniformDmaBlockAlignment = 16u;
			outBundle->m_uniformDmaPatchedWord = 0u;
			outBundle->m_uniformDmaPatchedWordKind =
				kFramePatchUniformBufferDeviceAddress;
		}
	}

	// 5b) fragment uniform DMA block: gxm context_flush.c writes the fragmentDmaBlock
	// and publishes it through MTE PDS_STATE word 0. Same block layout/validation as
	// the vertex-side block above.
	if (fragmentInfo != 0)
	{
		ProgramUniformLayout fragmentLayout;
		if (getUniformLayout(m_variants[desc.m_fragmentVariant].m_program, &fragmentLayout)
			!= kShaderResultOk)
		{
			SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (Error)", __LINE__);
			return kShaderResultError;
		}

		{
			// gxm always writes the fragmentDmaBlock, even for a program with no
			// secondary-DMA entries (then it carries only the secondary-code ref).
			// MTE PDS_STATE word 0 must not stay zero: the 3D stage then skips the
			// fragment program entirely (black pixels).
			ProgramSecondaryDmaEntry validEntries[8];
			zeroMemory(validEntries, sizeof(validEntries));
			uint32_t validCount = 0;
			for (uint32_t dmaIndex = 0; dmaIndex < fragmentLayout.m_secondaryDmaEntryCount &&
				validCount < 8u; dmaIndex++)
			{
				const ProgramSecondaryDmaEntry &entry =
					fragmentLayout.m_secondaryDmaEntries[dmaIndex];
				// Buffer 19 is the GXP constant block (literals / uniform-buffer refs): the
				// backend stages it and patches its device address into this DMA entry.
				if (entry.m_bufferIndex < 20u && entry.m_offsetWords < 4096u &&
					entry.m_wordCount >= 1u && entry.m_wordCount <= 256u &&
					entry.m_destinationRegister < 256u)
				{
					if (entry.m_bufferIndex == 19u &&
						outBundle->m_fragmentConstantBlockDmaWordIndex == 0xFFFFFFFFu)
					{
						outBundle->m_fragmentConstantBlockDmaWordIndex = validCount * 2u;
					}
					validEntries[validCount++] = entry;
				}
			}
			for (uint32_t dmaIndex = 0; dmaIndex < validCount; dmaIndex++)
			{
				if (validEntries[dmaIndex].m_bufferIndex == 14u &&
					outBundle->m_fragmentUniformDmaDefaultUbWordCount < 8u)
				{
					outBundle->m_fragmentUniformDmaDefaultUbWords[
						outBundle->m_fragmentUniformDmaDefaultUbWordCount++] = dmaIndex * 2u;
				}
			}
			sgxl::GpuAddress uniformBuffers[20];
			zeroMemory(uniformBuffers, sizeof(uniformBuffers));
			// Explicit GL uniform blocks in the fragment stage use the same GXP buffer slots
			// as the vertex stage; fill them from the desc addresses.
			for (uint32_t uboSlot = 0; uboSlot < 14u && uboSlot < 20u; uboSlot++)
			{
				uniformBuffers[uboSlot] = desc.m_uniformBufferAddresses[uboSlot];
			}
			emit::PdsProgram fragmentDmaProgram;
			const uint32_t fragmentDmaWords = emit::writeSecondaryPdsBlock(
				outBundle->m_fragmentUniformDmaBlock, 16u, validEntries, validCount,
				uniformBuffers, fragmentInfo->m_secondaryCodeAddress, 2u,
				&fragmentDmaProgram);
			SGXL_LOG_DEBUG("sgxl: fragment DMA block valid=%u words=%u dataSize=%u",
				validCount, fragmentDmaWords,
				fragmentLayout.m_secondaryPdsDataWords * 4u);
			if (fragmentDmaWords == 0u || fragmentDmaWords > 16u)
			{
				SGXL_LOG_ERROR("sgxl: buildFrameKickBundle failure at line %d (Error)", __LINE__);
				return kShaderResultError;
			}
			outBundle->m_fragmentUniformDmaWordCount = fragmentDmaWords;
			outBundle->m_fragmentUniformDmaEntryCount = validCount;
			outBundle->m_fragmentUniformDmaDataSizeBytes =
				fragmentLayout.m_secondaryPdsDataWords * 4u;
		}
	}

	// 6) named stream-object words (docs/design/KICK_FAILURE_ANALYSIS.md section 5).
	outBundle->m_vertexStateJobStreamWord =
		((outBundle->m_vertexStateJob.m_pdsDataSizeBytes >> 4) << 27)
		| 0x02022200u | outBundle->m_vertexStateJob.m_useAttributeWords;
	outBundle->m_terminateJobStreamWord =
		((outBundle->m_terminateJob.m_dataSizeBytes >> 4) << 27) | 0x02022201u;

	// 7) merge the annotation tables (device-address-bearing words).
	uint32_t annotationCount = 0;
#define COPY_ANNOTATIONS(source, count) \
	do { \
		for (uint32_t i = 0; i < (count) && annotationCount < emit::kMaxKickAnnotations; i++) \
			outBundle->m_annotations[annotationCount++] = (source)[i]; \
	} while (0)
	COPY_ANNOTATIONS(outBundle->m_vertexStateJob.m_annotations,
		outBundle->m_vertexStateJob.m_annotationCount);
	COPY_ANNOTATIONS(outBundle->m_terminateJob.m_annotations,
		outBundle->m_terminateJob.m_annotationCount);
	COPY_ANNOTATIONS(outBundle->m_pixelEventPds.m_annotations,
		outBundle->m_pixelEventPds.m_annotationCount);
	COPY_ANNOTATIONS(outBundle->m_background.m_annotations,
		outBundle->m_background.m_annotationCount);
#undef COPY_ANNOTATIONS
	if (outBundle->m_uniformDmaWordCount != 0u && annotationCount < emit::kMaxKickAnnotations)
	{
		// The per-draw DMA block word 0 is the default uniform buffer device address the
		// draw path patches from its uniform state (word 4/5 carry the secondary USSE
		// code-ref, which is not a device VA).
		emit::KickWordAnnotation &annotation = outBundle->m_annotations[annotationCount++];
		zeroMemory(&annotation, sizeof(annotation));
		annotation.m_blockKind = emit::kKickBlockNone;
		annotation.m_wordKind = emit::kKickWordUniformAddress;
		annotation.m_targetBlockKind = emit::kKickBlockUniformData;
		annotation.m_targetOffsetBytes = 0u;
		annotation.m_note = "uniform DMA block word 0: default uniform buffer address";
	}
	outBundle->m_annotationCount = annotationCount;
	return kShaderResultOk;
}

ShaderResult StockProgramLayer::getMaskUpdateProgram(VariantId *outVariant)
{
	if (outVariant != 0)
	{
		*outVariant = kInvalidVariantId;
	}
	// The built-in mask-update fragment program (sceGxmShaderPatcherCreateMaskUpdate-
	// FragmentProgram, shader_patcher.c:1674-1731) is not implemented.
	return kShaderResultUnsupported;
}

ShaderResult StockProgramLayer::getVariantInfo(VariantId variant,
	ProgramVariantInfo *outInfo) const
{
	if (outInfo == 0 || m_initialized == 0 || variant >= m_maxVariants
		|| m_variants[variant].m_used == 0)
	{
		return kShaderResultInvalidArgument;
	}
	*outInfo = m_variants[variant].m_info;
	return kShaderResultOk;
}

ShaderResult StockProgramLayer::getUniformLayout(ProgramId program,
	ProgramUniformLayout *outLayout) const
{
	if (outLayout == 0 || m_initialized == 0 || program >= m_maxPrograms
		|| m_programs[program].m_used == 0)
	{
		return kShaderResultInvalidArgument;
	}

	const CompiledProgram &source = m_programs[program].m_program;
	const ReflectionMetadata &reflection = source.m_reflection;
	zeroMemory(outLayout, sizeof(*outLayout));
	outLayout->m_structVersion = kCompiledProgramVersion;
	outLayout->m_defaultUniformBufferSize = reflection.m_defaultUniformBufferSize;
	outLayout->m_parameters = reflection.m_parameters;
	outLayout->m_parameterCount = reflection.m_parameterCount;
	outLayout->m_literals = reflection.m_literals;
	outLayout->m_literalCount = reflection.m_literalCount;
	outLayout->m_bufferRefs = reflection.m_bufferRefs;
	outLayout->m_bufferRefCount = reflection.m_bufferRefCount;
	outLayout->m_textureRefs = reflection.m_textureRefs;
	outLayout->m_textureRefCount = reflection.m_textureRefCount;
	outLayout->m_constantTextures = reflection.m_constantTextures;
	outLayout->m_constantTextureCount = reflection.m_constantTextureCount;
	outLayout->m_secondaryDmaEntries = reflection.m_secondaryDmaEntries;
	outLayout->m_secondaryDmaEntryCount = reflection.m_secondaryDmaEntryCount;
	outLayout->m_constantBlockWords = reflection.m_resources.m_dataBufferWords;
	outLayout->m_textureBlockWords = reflection.m_resources.m_textureBufferWords;
	outLayout->m_literalBufferWords = reflection.m_resources.m_literalBufferWords;
	outLayout->m_scratchBufferWords = reflection.m_resources.m_scratchBufferWords;
	outLayout->m_threadBufferWords = reflection.m_resources.m_threadBufferWords;
	uint32_t dataWords = 0;
	outLayout->m_secondaryPdsSizeBytes = emit::secondaryPdsSizeBytes(
		reflection.m_secondaryDmaEntryCount, &dataWords);
	outLayout->m_secondaryPdsDataWords = dataWords / 4u;
	return kShaderResultOk;
}

void StockProgramLayer::getStats(ProgramLayerStats *outStats) const
{
	if (outStats == 0)
	{
		return;
	}
	*outStats = m_stats;
	outStats->m_vertexUsseBytesUsed = m_vertexUsse.used();
	outStats->m_fragmentUsseBytesUsed = m_fragmentUsse.used();
	outStats->m_vertexPdsBytesUsed = m_vertexPds.used();
	outStats->m_fragmentPdsBytesUsed = m_fragmentPds.used();
	outStats->m_bufferBytesUsed = m_bufferMemory.used();
}

namespace {

// Deep-copies a CompiledProgram (metadata tables + code words) into one arena.
bool copyCompiledProgramImpl(const Allocator &allocator, const CompiledProgram &source,
	CompiledProgram *destination, void **outArena)
{
	if (destination == 0 || outArena == 0)
	{
		return false;
	}

	const ReflectionMetadata &reflection = source.m_reflection;
	const ProgramCode &code = source.m_code;

	uint64_t sizes[7];
	uint64_t cursor = 0;
	const uint32_t parameterCount = reflection.m_parameterCount;
	const uint32_t inputCount = reflection.m_fragment.m_inputCount;

	sizes[0] = (uint64_t)parameterCount * sizeof(ProgramParameter);
	uint64_t nameBytes = 0;
	for (uint32_t i = 0; i < parameterCount; i++)
	{
		nameBytes += stringLength(reflection.m_parameters[i].m_name) + 1u;
	}
	sizes[1] = nameBytes;
	sizes[2] = (uint64_t)inputCount * sizeof(ProgramFragmentInput);
	sizes[3] = (uint64_t)reflection.m_literalCount * sizeof(ProgramLiteral)
		+ (uint64_t)reflection.m_bufferRefCount * sizeof(ProgramBufferRef)
		+ (uint64_t)reflection.m_textureRefCount * sizeof(ProgramTextureRef)
		+ (uint64_t)reflection.m_constantTextureCount * sizeof(ProgramConstantTexture)
		+ (uint64_t)reflection.m_secondaryDmaEntryCount * sizeof(ProgramSecondaryDmaEntry);
	sizes[4] = (uint64_t)code.m_phaseCount * sizeof(uint32_t);
	sizes[5] = (uint64_t)code.m_primaryInstructionCount * 8u;
	sizes[6] = (uint64_t)code.m_secondaryInstructionCount * 8u;

	for (uint32_t i = 0; i < 7; i++)
	{
		cursor = (cursor + 7u) & ~(uint64_t)7u;
		cursor += sizes[i];
	}
	if (cursor == 0 || cursor > kMaxReflectionArenaBytes)
	{
		return false;
	}

	uint8_t *arena = (uint8_t *)allocateMemory(allocator, (uint32_t)cursor, 8);
	if (arena == 0)
	{
		return false;
	}
	zeroMemory(arena, (uint32_t)cursor);

	uint8_t *cursorPtr = arena;
	ProgramParameter *parameters = 0;
	char *names = 0;
	ProgramFragmentInput *inputs = 0;
	ProgramLiteral *literals = 0;
	ProgramBufferRef *bufferRefs = 0;
	ProgramTextureRef *textureRefs = 0;
	ProgramConstantTexture *constantTextures = 0;
	ProgramSecondaryDmaEntry *dmaEntries = 0;
	uint32_t *phases = 0;
	uint64_t *primary = 0;
	uint64_t *secondary = 0;

	cursorPtr = (uint8_t *)(((uintptr_t)cursorPtr + 7u) & ~(uintptr_t)7u);
	if (sizes[0] != 0)
	{
		parameters = (ProgramParameter *)cursorPtr;
		cursorPtr += sizes[0];
	}
	cursorPtr = (uint8_t *)(((uintptr_t)cursorPtr + 7u) & ~(uintptr_t)7u);
	if (sizes[1] != 0)
	{
		names = (char *)cursorPtr;
		cursorPtr += sizes[1];
	}
	cursorPtr = (uint8_t *)(((uintptr_t)cursorPtr + 7u) & ~(uintptr_t)7u);
	if (sizes[2] != 0)
	{
		inputs = (ProgramFragmentInput *)cursorPtr;
		cursorPtr += sizes[2];
	}
	cursorPtr = (uint8_t *)(((uintptr_t)cursorPtr + 7u) & ~(uintptr_t)7u);
	if (sizes[3] != 0)
	{
		literals = (ProgramLiteral *)cursorPtr;
		cursorPtr += (uint64_t)reflection.m_literalCount * sizeof(ProgramLiteral);
		bufferRefs = (ProgramBufferRef *)cursorPtr;
		cursorPtr += (uint64_t)reflection.m_bufferRefCount * sizeof(ProgramBufferRef);
		textureRefs = (ProgramTextureRef *)cursorPtr;
		cursorPtr += (uint64_t)reflection.m_textureRefCount * sizeof(ProgramTextureRef);
		constantTextures = (ProgramConstantTexture *)cursorPtr;
		cursorPtr += (uint64_t)reflection.m_constantTextureCount
			* sizeof(ProgramConstantTexture);
		dmaEntries = (ProgramSecondaryDmaEntry *)cursorPtr;
		cursorPtr += (uint64_t)reflection.m_secondaryDmaEntryCount
			* sizeof(ProgramSecondaryDmaEntry);
	}
	cursorPtr = (uint8_t *)(((uintptr_t)cursorPtr + 7u) & ~(uintptr_t)7u);
	if (sizes[4] != 0)
	{
		phases = (uint32_t *)cursorPtr;
		cursorPtr += sizes[4];
	}
	cursorPtr = (uint8_t *)(((uintptr_t)cursorPtr + 7u) & ~(uintptr_t)7u);
	if (sizes[5] != 0)
	{
		primary = (uint64_t *)cursorPtr;
		cursorPtr += sizes[5];
	}
	cursorPtr = (uint8_t *)(((uintptr_t)cursorPtr + 7u) & ~(uintptr_t)7u);
	if (sizes[6] != 0)
	{
		secondary = (uint64_t *)cursorPtr;
	}

	*destination = source;
	destination->m_flags |= kCompiledProgramBinaryShared;

	ReflectionMetadata &copyReflection = destination->m_reflection;
	if (parameterCount != 0)
	{
		char *nameCursor = names;
		for (uint32_t i = 0; i < parameterCount; i++)
		{
			parameters[i] = reflection.m_parameters[i];
			const char *name = reflection.m_parameters[i].m_name;
			if (name != 0)
			{
				const uint32_t length = stringLength(name) + 1u;
				copyMemory(nameCursor, name, length);
				parameters[i].m_name = nameCursor;
				nameCursor += length;
			}
		}
		copyReflection.m_parameters = parameters;
	}
	if (inputCount != 0)
	{
		copyMemory(inputs, reflection.m_fragment.m_inputs,
			inputCount * sizeof(ProgramFragmentInput));
		copyReflection.m_fragment.m_inputs = inputs;
	}
	if (reflection.m_literalCount != 0)
	{
		copyMemory(literals, reflection.m_literals,
			reflection.m_literalCount * sizeof(ProgramLiteral));
		copyReflection.m_literals = literals;
	}
	if (reflection.m_bufferRefCount != 0)
	{
		copyMemory(bufferRefs, reflection.m_bufferRefs,
			reflection.m_bufferRefCount * sizeof(ProgramBufferRef));
		copyReflection.m_bufferRefs = bufferRefs;
	}
	if (reflection.m_textureRefCount != 0)
	{
		copyMemory(textureRefs, reflection.m_textureRefs,
			reflection.m_textureRefCount * sizeof(ProgramTextureRef));
		copyReflection.m_textureRefs = textureRefs;
	}
	if (reflection.m_constantTextureCount != 0)
	{
		copyMemory(constantTextures, reflection.m_constantTextures,
			reflection.m_constantTextureCount * sizeof(ProgramConstantTexture));
		copyReflection.m_constantTextures = constantTextures;
	}
	if (reflection.m_secondaryDmaEntryCount != 0)
	{
		copyMemory(dmaEntries, reflection.m_secondaryDmaEntries,
			reflection.m_secondaryDmaEntryCount * sizeof(ProgramSecondaryDmaEntry));
		copyReflection.m_secondaryDmaEntries = dmaEntries;
	}
	if (code.m_phaseCount != 0)
	{
		copyMemory(phases, code.m_phaseEntryIndices, code.m_phaseCount * sizeof(uint32_t));
		destination->m_code.m_phaseEntryIndices = phases;
	}
	if (code.m_primaryInstructionCount != 0)
	{
		copyMemory(primary, code.m_primaryInstructions,
			code.m_primaryInstructionCount * 8u);
		destination->m_code.m_primaryInstructions = primary;
	}
	if (code.m_secondaryInstructionCount != 0)
	{
		copyMemory(secondary, code.m_secondaryInstructions,
			code.m_secondaryInstructionCount * 8u);
		destination->m_code.m_secondaryInstructions = secondary;
	}

	copyReflection.m_owner = 0;
	*outArena = arena;
	return true;
}

} // namespace

bool StockProgramLayer::copyCompiledProgram(const Allocator &allocator,
	const CompiledProgram &source, CompiledProgram *destination, void **outArena)
{
	return copyCompiledProgramImpl(allocator, source, destination, outArena);
}

uint32_t StockProgramLayer::tableBytes(uint32_t maxPrograms, uint32_t maxVariants)
{
	return maxPrograms * (uint32_t)sizeof(ProgramEntry) +
		maxVariants * (uint32_t)sizeof(VariantEntry);
}

uint32_t programLayerTableBytes(uint32_t maxPrograms, uint32_t maxVariants)
{
	return StockProgramLayer::tableBytes(maxPrograms, maxVariants);
}

ProgramLayer *createProgramLayer(const Allocator &allocator)
{
	void *storage = allocateMemory(allocator, sizeof(StockProgramLayer), 8);
	if (storage == 0)
	{
		return 0;
	}
	return new(storage) StockProgramLayer();
}

void destroyProgramLayer(ProgramLayer *layer, const Allocator &allocator)
{
	if (layer == 0)
	{
		return;
	}
	layer->shutdown();
	layer->~ProgramLayer();
	freeMemory(allocator, layer);
}

} // namespace sgxl
