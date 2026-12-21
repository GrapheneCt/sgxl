#include "backend/streams/vdm_encoder.h"
#include "backend/hw_bits.h"

#include "backend/pvr_service_headers.h"
#include "utils/dbg.h"

namespace sgxl
{
namespace streams
{

namespace
{

// SGXUT_ALIGNFIELD: value / (1 << shift), rounded up (sgx_render_flip_test.c helper).
uint32_t alignField(uint32_t value, uint32_t shift)
{
	const uint32_t ones = (1u << shift) - 1u;
	return (value + ones) >> shift;
}

uint32_t indexPrimitiveType(uint32_t primitiveType)
{
	switch (primitiveType)
	{
		case kPrimitiveTriangles: return EURASIA_VDM_TRIS;
		case kPrimitiveLines: return EURASIA_VDM_LINES;
		case kPrimitivePoints: return EURASIA_VDM_POINTS;
		case kPrimitiveTriangleStrip: return EURASIA_VDM_STRIP;
		case kPrimitiveTriangleFan: return EURASIA_VDM_FAN;
		case kPrimitiveTriangleEdges: return EURASIA_VDM_EDGETRIS;
#if defined(EURASIA_VDM_LINESTRIP)
		case kPrimitiveLineStrip: return EURASIA_VDM_LINESTRIP;
#endif
		default: return EURASIA_VDM_TRIS;
	}
}

uint32_t stateFixedBits(uint32_t stateKind)
{
	// Retail GXM fixed words (ref/vita_re/.../vdm.c:35-37,53-55). The generic form is
	// assembled from the DDK macros below and equals the fragment word for the default
	// configuration (USEPIPE_1, one partition).
	switch (stateKind)
	{
		case kStateVertex: return SGXL_VDM_STATE_VERTEX_TYPE;
		case kStateFragment: return SGXL_VDM_STATE_FRAGMENT_TYPE;
		case kStateGeneric:
		default: return 0;
	}
}

} // namespace

bool VdmEncoder::writeStateCommand(WordSink &sink, const StateCommand &command)
{
	uint32_t *words = sink.reserve(2);
	if (words == 0)
	{
		return false;
	}

	uint32_t addressField = (command.m_pdsAddress >> EURASIA_TAPDSSTATE_BASEADDR_ALIGNSHIFT) <<
		EURASIA_TAPDSSTATE_BASEADDR_SHIFT;
	addressField &= ~EURASIA_TAPDSSTATE_BASEADDR_CLRMSK;

	words[0] = EURASIA_TAOBJTYPE_STATE | addressField;
	if (command.m_lastTask != 0)
	{
		words[0] |= EURASIA_TAPDSSTATE_LASTTASK;
	}

	uint32_t dataSizeField = ((command.m_pdsDataBytes >>
		EURASIA_TAPDSSTATE_DATASIZE_ALIGNSHIFT) << EURASIA_TAPDSSTATE_DATASIZE_SHIFT);
	dataSizeField &= ~EURASIA_TAPDSSTATE_DATASIZE_CLRMSK;

	uint32_t word1 = dataSizeField;
	word1 |= stateFixedBits(command.m_stateKind);
	if (command.m_stateKind == kStateGeneric)
	{
		word1 |= (EURASIA_TAPDSSTATE_USEPIPE_1 + command.m_usePipe) |
			(command.m_partitions << EURASIA_TAPDSSTATE_PARTITIONS_SHIFT) |
			EURASIA_TAPDSSTATE_SD | EURASIA_TAPDSSTATE_MTE_EMIT;
	}

	word1 |= (alignField(command.m_useAttributeWords,
		(EURASIA_TAPDSSTATE_USEATTRIBUTESIZE_ALIGNSHIFT - 2u)) <<
		EURASIA_TAPDSSTATE_USEATTRIBUTESIZE_SHIFT);
	word1 &= ~EURASIA_TAPDSSTATE_USEATTRIBUTESIZE_CLRMSK;

	if (command.m_secondary != 0)
	{
		// The DDK exposes the secondary flag at bit 8; retail GXM uses bit 26 for its
		// own secondary state path. Only the DDK meaning is used here (the current paths
		// have no secondary programs); see docs/recon/07 C11.
		word1 |= EURASIA_TAPDSSTATE_SECONDARY;
	}

	words[1] = word1;
	SGXL_LOG_DEBUG("sgxl::VdmEncoder: state word1=0x%08X (kind=%u dataBytes=0x%X "
		"attrWords=%u usePipe=%u partitions=%u lastTask=%u)", word1,
		command.m_stateKind, command.m_pdsDataBytes, command.m_useAttributeWords,
		command.m_usePipe, command.m_partitions,
		command.m_lastTask);
	return true;
}

bool VdmEncoder::writeTerminateCommand(WordSink &sink, const StateCommand &command)
{
	uint32_t *words = sink.reserve(3);
	if (words == 0)
	{
		return false;
	}

	StateCommand state = command;
	state.m_lastTask = 1;

	// Reuse the state encoder against a temporary two-word view.
	LinearWordSink temporary;
	if (!temporary.initialize(words, 2, 0))
	{
		return false;
	}

	if (!writeStateCommand(temporary, state))
	{
		return false;
	}

	words[2] = EURASIA_TAOBJTYPE_TERMINATE;
	return true;
}

bool VdmEncoder::writeIndexListCommand(WordSink &sink, const IndexListCommand &command)
{
	if (command.m_indexCount == 0 || command.m_indexCount > 0x3FFFFFu)
	{
		SGXL_LOG_ERROR("sgxl::VdmEncoder: index count %u out of range", command.m_indexCount);
		return false;
	}

	uint32_t *words = sink.reserve(6);
	if (words == 0)
	{
		return false;
	}

	uint32_t word0 = EURASIA_TAOBJTYPE_INDEXLIST |
		EURASIA_VDM_IDXPRES2 | EURASIA_VDM_IDXPRES3 | EURASIA_VDM_IDXPRES45 |
		(command.m_indexCount & ~EURASIA_VDM_IDXCOUNT_CLRMSK) |
		indexPrimitiveType(command.m_primitiveType);
	words[0] = word0;

	const uint32_t addressShift = command.m_indexFormat32 != 0 ?
		EURASIA_VDM_IDXBASE32_SHIFT : EURASIA_VDM_IDXBASE16_SHIFT;
	const uint32_t addressAlignShift = command.m_indexFormat32 != 0 ?
		EURASIA_VDM_IDXBASE32_ALIGNSHIFT : EURASIA_VDM_IDXBASE16_ALIGNSHIFT;
	words[1] = (command.m_indexAddress >> addressAlignShift) << addressShift;

	const uint32_t indexSize = command.m_indexFormat32 != 0 ?
		EURASIA_VDM_IDXSIZE_32BIT : EURASIA_VDM_IDXSIZE_16BIT;
	words[2] = (((command.m_maxInputInstances - 1u) <<
		EURASIA_VDMPDS_MAXINPUTINSTANCES_SHIFT) & ~EURASIA_VDMPDS_MAXINPUTINSTANCES_CLRMSK) |
		indexSize;
	words[3] = ~EURASIA_VDM_WRAPCOUNT_CLRMSK;

	uint32_t pdsAddressField = (command.m_vertexPdsAddress >>
		EURASIA_VDMPDS_BASEADDR_ALIGNSHIFT) << EURASIA_VDMPDS_BASEADDR_SHIFT;
	pdsAddressField &= ~EURASIA_VDMPDS_BASEADDR_CLRMSK;
	words[4] = ((command.m_partSize << EURASIA_VDMPDS_PARTSIZE_SHIFT) &
		~EURASIA_VDMPDS_PARTSIZE_CLRMSK) | pdsAddressField;

	uint32_t pdsDataSizeField = ((command.m_pdsDataBytes >>
		EURASIA_VDMPDS_DATASIZE_ALIGNSHIFT) << EURASIA_VDMPDS_DATASIZE_SHIFT) &
		~EURASIA_VDMPDS_DATASIZE_CLRMSK;
	words[5] = ((command.m_vertexSizeField << EURASIA_VDMPDS_VERTEXSIZE_SHIFT) &
		~EURASIA_VDMPDS_VERTEXSIZE_CLRMSK) |
		((command.m_vertexAdvance << EURASIA_VDMPDS_VTXADVANCE_SHIFT) &
			~EURASIA_VDMPDS_VTXADVANCE_CLRMSK) |
		((alignField(command.m_useAttributeBytes,
			EURASIA_VDMPDS_USEATTRIBUTESIZE_ALIGNSHIFT) <<
			EURASIA_VDMPDS_USEATTRIBUTESIZE_SHIFT) &
			~EURASIA_VDMPDS_USEATTRIBUTESIZE_CLRMSK) |
		pdsDataSizeField;
	return true;
}

bool VdmEncoder::writeLinkCommand(WordSink &sink, GpuAddress targetAddress,
	const uint32_t *returnWords)
{
	if (targetAddress == kInvalidGpuAddress)
	{
		return false;
	}

	const uint32_t wordCount = returnWords != 0 ? 3u : 1u;
	uint32_t *words = sink.reserve(wordCount);
	if (words == 0)
	{
		return false;
	}

	// EURASIA_TAOBJTYPE_LINK is zero: the link word is the target address only.
	words[0] = targetAddress >> 2;
	if (returnWords != 0)
	{
		words[1] = returnWords[0];
		words[2] = returnWords[1];
	}

	return true;
}

// Semantic TA job writers. Every bit below names its eurasia field; the only raw literals are
// the object-type tokens (TAOBJTYPE_STATE/INDEXLIST/TERMINATE) and the fixed SD/MTE_EMIT/
// USEPIPE_1 field values, which are protocol constants, not magic words.
namespace
{
uint32_t pdsField(uint32_t value, uint32_t alignShift, uint32_t shift, uint32_t clrMask)
{
	return (((value >> alignShift) << shift) & ~clrMask);
}

uint32_t stateJobWord0(GpuAddress pdsProgram)
{
	// object type + PDS program base address (>> base-align, << base-shift).
	return EURASIA_TAOBJTYPE_STATE |
		pdsField((uint32_t)pdsProgram, EURASIA_TAPDSSTATE_BASEADDR_ALIGNSHIFT,
			EURASIA_TAPDSSTATE_BASEADDR_SHIFT, EURASIA_TAPDSSTATE_BASEADDR_CLRMSK);
}

// Fallbacks used when a primitive job carries no per-program DMS word (unit-test triangle and
// legacy call sites). 0x05800200 is the 8-dword-block encoding; real draws carry the
// gxm-derived per-program GxmDmsInfo word.
const uint32_t kFallbackVertexDmsWord = 0x05800200u;
const uint32_t kFallbackMaxVerticesPerPartition = 8u;
// The VDM index-list object carries the primitive count in a 22-bit field (gxm vdm.c writes the
// index count into these bits; no DDK macro names the field).
const uint32_t kIndexCountFieldMask = 0x3FFFFFu;

uint32_t stateJobWord1(uint32_t dataSizeBytes, uint32_t usePipe, uint32_t mteEmit,
	uint32_t partitions, uint32_t stateWordCount)
{
	// EXACT gxm MTE-state-update encoding (ref/vita_re libgpu_es4/vdm.c
	// gxmVdmWriteFragmentState): word1 = blockSize | 0x02022200 | ((dwords + 3) >> 2)
	// where blockSize = (dataSize >> 4) << 27. gxm writes the per-draw MTE state block
	// produced by gxmMteWriteUpdateBlock with this fragment-state command (context_flush.c:
	// gxmMteWriteUpdateBlock -> gxmVdmWriteFragmentState), NOT with the vertex-state form.
	// 0x02022200 = MTE_EMIT | USEPIPE_1 | partitions(1<<9) | bit25.
	uint32_t word = pdsField(dataSizeBytes, EURASIA_TAPDSSTATE_DATASIZE_ALIGNSHIFT,
		EURASIA_TAPDSSTATE_DATASIZE_SHIFT, EURASIA_TAPDSSTATE_DATASIZE_CLRMSK);
	word |= 0x02022200u; // gxm fragment-state fixed bits (GXM_VDM_WORD1_FRAGMENT mask)
	word |= (stateWordCount + 3u) >> 2u;
	(void)usePipe;
	(void)mteEmit;
	(void)partitions;
	return word;
}
} // namespace

bool VdmEncoder::writeStateJob(WordSink &sink, const StateJob &job)
{
	if (job.m_pdsProgramDeviceAddress == kInvalidGpuAddress ||
		job.m_pdsProgramDataSize == 0)
	{
		return false;
	}

	uint32_t *words = sink.reserve(2);
	if (words == 0)
	{
		return false;
	}

	words[0] = stateJobWord0(job.m_pdsProgramDeviceAddress);
	words[1] = stateJobWord1(job.m_pdsProgramDataSize, job.m_usePipe, job.m_mteEmit,
		job.m_partitions, job.m_stateWordCount != 0 ? job.m_stateWordCount :
			job.m_useAttributeSize);
	SGXL_LOG_INFO("sgxl::VdmEncoder: state object word1=0x%08X stateWords=%u useAttr=%u "
		"dataSize=0x%X blocksize=0x%X", words[1], job.m_stateWordCount,
		job.m_useAttributeSize, job.m_pdsProgramDataSize, job.m_pdsProgramDataSize >> 4);
	return true;
}

bool VdmEncoder::writePrimitiveJob(WordSink &sink, const PrimitiveJob &job)
{
	if (job.m_indexDataDeviceAddress == kInvalidGpuAddress ||
		job.m_vertexPdsProgramDeviceAddress == kInvalidGpuAddress ||
		job.m_indexCount == 0 || job.m_vertexPdsProgramDataSize == 0)
	{
		return false;
	}

	uint32_t *words = sink.reserve(6);
	if (words == 0)
	{
		return false;
	}

	words[0] = EURASIA_TAOBJTYPE_INDEXLIST | EURASIA_VDM_IDXPRES2 | EURASIA_VDM_IDXPRES3 |
		EURASIA_VDM_IDXPRES45 | (job.m_indexCount & kIndexCountFieldMask) |
		indexPrimitiveType(job.m_primitiveType);
	words[1] = ((uint32_t)job.m_indexDataDeviceAddress >>
		EURASIA_VDM_IDXBASE16_ALIGNSHIFT) << EURASIA_VDM_IDXBASE16_SHIFT;
	// Per-program DMS from gxm's GxmDmsInfo (dms.c:16-53): the vertex block size and
	// partition count come from the vertex program's register budget and emitted output
	// size. Every vertex program gets maxInputInstancesPerTask / maxVerticesPerPartition /
	// the packed DMS word; hard-coded constants only fit the unit-test triangle's 8-dword
	// block and cause out-of-bounds fetches (GPU faults) or mis-fetched varyings for other
	// programs (e.g. position+colour+PSIZE = 9 dwords).
	uint32_t maxInputInstances = EURASIA_VDMPDS_MAXINPUTINSTANCES_MAX;
	uint32_t maxVerticesPerPartition = kFallbackMaxVerticesPerPartition;
	uint32_t dmsWord = kFallbackVertexDmsWord;
	if (job.m_vertexDmsWord != 0u && job.m_vertexDmsMaxInputInstances != 0u &&
		job.m_vertexDmsMaxVerticesPerPartition != 0u)
	{
		const uint32_t vertexSizeQuads = (job.m_vertexDmsWord >> 25) & 0x7u;
		if (vertexSizeQuads != 0u)
		{
			maxInputInstances = job.m_vertexDmsMaxInputInstances;
			maxVerticesPerPartition = job.m_vertexDmsMaxVerticesPerPartition;
			dmsWord = job.m_vertexDmsWord;
		}
	}
	words[2] = ((maxInputInstances - 1u) << EURASIA_VDMPDS_MAXINPUTINSTANCES_SHIFT) |
		(job.m_indexSize16Bit != 0 ? EURASIA_VDM_IDXSIZE_16BIT : 0u);
	words[3] = ~EURASIA_VDM_WRAPCOUNT_CLRMSK;
	words[4] = ((maxVerticesPerPartition - 1u) << EURASIA_VDMPDS_PARTSIZE_SHIFT) |
		(((uint32_t)job.m_vertexPdsProgramDeviceAddress >> EURASIA_VDMPDS_BASEADDR_ALIGNSHIFT) <<
			EURASIA_VDMPDS_BASEADDR_SHIFT);
	{
		static uint32_t s_primLogs = 0u;
		if (s_primLogs < 12u)
		{
			s_primLogs++;
			SGXL_LOG_INFO("sgxl: primitive DMS: maxInst=%u maxVerts=%u dmsWord=0x%08X "
				"pas=%u pdsSize=%u idxCount=%u", maxInputInstances,
				maxVerticesPerPartition, dmsWord, job.m_vertexShaderPasInBytes,
				job.m_vertexPdsProgramDataSize, job.m_indexCount);
		}
	}
	words[5] = dmsWord |
		((job.m_vertexShaderPasInBytes >> EURASIA_VDMPDS_USEATTRIBUTESIZE_ALIGNSHIFT) <<
			EURASIA_VDMPDS_USEATTRIBUTESIZE_SHIFT) |
		((job.m_vertexPdsProgramDataSize >> EURASIA_VDMPDS_DATASIZE_ALIGNSHIFT) <<
			EURASIA_VDMPDS_DATASIZE_SHIFT);
	return true;
}

bool VdmEncoder::writeTerminateJob(WordSink &sink, GpuAddress pdsProgramDeviceAddress,
	uint32_t pdsProgramDataSize)
{
	if (pdsProgramDeviceAddress == kInvalidGpuAddress || pdsProgramDataSize == 0)
	{
		return false;
	}

	uint32_t *words = sink.reserve(2);
	if (words == 0)
	{
		return false;
	}

	// LASTTASK | STATE | PDS base, then DATASIZE | USEPIPE | PARTITIONS | SD | MTE_EMIT |
	// USEATTRIBUTESIZE (2 attribute DWORDs, as the terminate-state program needs).
	words[0] = EURASIA_TAOBJTYPE_STATE | EURASIA_TAPDSSTATE_LASTTASK |
		pdsField((uint32_t)pdsProgramDeviceAddress, EURASIA_TAPDSSTATE_BASEADDR_ALIGNSHIFT,
			EURASIA_TAPDSSTATE_BASEADDR_SHIFT, EURASIA_TAPDSSTATE_BASEADDR_CLRMSK);
	words[1] = stateJobWord1(pdsProgramDataSize, 0u, 1u, 1u, 2u);
	return true;
}

bool VdmEncoder::writeTerminateToken(WordSink &sink)
{
	uint32_t *words = sink.reserve(1);
	if (words == 0)
	{
		return false;
	}

	*words = EURASIA_TAOBJTYPE_TERMINATE;
	return true;
}

bool VdmEncoder::writeMteStateObject(WordSink &sink, const MteStateObject &object)
{
	StateJob job;
	job.m_pdsProgramDeviceAddress = object.m_pdsProgramAddress;
	job.m_pdsProgramDataSize = object.m_pdsProgramDataSize;
	job.m_usePipe = 0;
	job.m_mteEmit = 1;
	job.m_partitions = 1;
	job.m_useAttributeSize = object.m_stateUpdateDwordCount;
	return writeStateJob(sink, job);
}

bool VdmEncoder::writeIndexListObject(WordSink &sink, const IndexListObject &object)
{
	PrimitiveJob job;
	job.m_indexDataDeviceAddress = object.m_indexDataAddress;
	job.m_vertexPdsProgramDeviceAddress = object.m_vertexPdsProgramAddress;
	job.m_vertexPdsProgramDataSize = object.m_vertexPdsProgramDataSize;
	job.m_indexCount = 3u * object.m_numTriangles;
	job.m_vertexShaderPasInBytes = object.m_vertexShaderPasInBytes;
	job.m_indexSize16Bit = 1;
	return writePrimitiveJob(sink, job);
}

bool VdmEncoder::writeTaTerminateObject(WordSink &sink, const TaTerminateObject &object)
{
	return writeTerminateJob(sink, object.m_terminatePdsProgramAddress,
		object.m_terminatePdsProgramDataSize);
}

bool VdmEncoder::writeKickFence(WordSink &sink, const KickFenceDesc &fence)
{
	if (fence.m_emptyProgramPdsAddress == kInvalidGpuAddress ||
		fence.m_regionPdsAddress == kInvalidGpuAddress ||
		fence.m_emptyProgramDataBytes == 0 || fence.m_regionDataBytes == 0)
	{
		SGXL_LOG_ERROR("sgxl::VdmEncoder: invalid kick-fence descriptor");
		return false;
	}

	// 1) empty vertex program state (no geometry is shaded); retail word pair 0xE100 form.
	StateCommand emptyState;
	emptyState.m_pdsAddress = fence.m_emptyProgramPdsAddress;
	emptyState.m_pdsDataBytes = fence.m_emptyProgramDataBytes;
	emptyState.m_useAttributeWords = 0;
	emptyState.m_secondary = 0;
	emptyState.m_stateKind = kStateVertex;
	emptyState.m_lastTask = 0;
	emptyState.m_usePipe = 0;
	emptyState.m_partitions = 1;
	if (!writeStateCommand(sink, emptyState))
	{
		return false;
	}

	// 2) fence behind the whole region: retail gxmVdmWriteFence encoding
	// (ref/vita_re vdm.c:81-97): 0x60000000 state form, word1 (dataSize>>4)<<27 | 0x02022201,
	// terminator word 0xC0000000 (the VDM terminate command).
	uint32_t *words = sink.reserve(3);
	if (words == 0)
	{
		return false;
	}

	words[0] = (fence.m_regionPdsAddress >> 4) | SGXL_VDM_FENCE_ADDR_FORM;
	words[1] = (((fence.m_regionDataBytes >> 4) << 27) & SGXL_VDM_FENCE_DATA_WORDS_MASK) |
			SGXL_VDM_FENCE_DATA_FORM;
	words[2] = SGXL_VDM_TERMINATE;
	return true;
}

bool VdmEncoder::writeEmptyProgramKick(WordSink &sink, const EmptyProgramKick &kick)
{
	KickFenceDesc fence;
	fence.m_emptyProgramPdsAddress = kick.m_emptyProgramAddress;
	fence.m_emptyProgramDataBytes = kick.m_emptyProgramBytes;
	fence.m_regionPdsAddress = kick.m_regionFenceProgramAddress;
	fence.m_regionDataBytes = kick.m_regionFenceProgramBytes;
	return writeKickFence(sink, fence);
}

uint32_t VdmEncoder::runSelfChecks()
{
#if defined(SGXL_DEBUG)
	uint32_t failures = 0;
	uint32_t storage[64];
	LinearWordSink sink;
	if (!sink.initialize(storage, 64, 0x40000000u))
	{
		return 1;
	}

	VdmEncoder encoder;

	// Fragment state object: compare against the retail GXM word formula
	// (ref/vita_re/.../vdm.c:35-38).
	StateCommand fragment;
	fragment.m_pdsAddress = 0x30000200u;
	fragment.m_pdsDataBytes = 0x40u;
	fragment.m_useAttributeWords = 13u;
	fragment.m_secondary = 0;
	fragment.m_stateKind = kStateFragment;
	fragment.m_lastTask = 0;
	fragment.m_usePipe = 0;
	fragment.m_partitions = 1;

	if (!encoder.writeStateCommand(sink, fragment) || sink.getUsedWords() != 2)
	{
		return 1;
	}

	const uint32_t expectedState0 = 0x40000000u | (0x30000200u >> 4);
	const uint32_t expectedState1 = ((0x40u >> 4) << 27) | 0x02022200u | ((13u + 3u) >> 2);
	if (storage[0] != expectedState0 || storage[1] != expectedState1)
	{
		SGXL_LOG_ERROR("sgxl::VdmEncoder: state encode mismatch 0x%08X/0x%08X",
			storage[0], storage[1]);
		failures++;
	}

	// Index list: 3 indices for one triangle.
	sink.reset();
	IndexListCommand indexList;
	indexList.m_indexAddress = 0x40000010u;
	indexList.m_indexCount = 3;
	indexList.m_primitiveType = kPrimitiveTriangles;
	indexList.m_indexFormat32 = 0;
	indexList.m_vertexPdsAddress = 0x18000100u;
	indexList.m_maxInputInstances = EURASIA_VDMPDS_MAXINPUTINSTANCES_MAX;
	indexList.m_partSize = 7;
	indexList.m_vertexSizeField = 2;
	indexList.m_vertexAdvance = 3;
	indexList.m_useAttributeBytes = 28;
	indexList.m_pdsDataBytes = 0x30;

	if (!encoder.writeIndexListCommand(sink, indexList) || sink.getUsedWords() != 6)
	{
		return 1;
	}

	if (storage[0] != (EURASIA_TAOBJTYPE_INDEXLIST | EURASIA_VDM_IDXPRES2 |
		EURASIA_VDM_IDXPRES3 | EURASIA_VDM_IDXPRES45 | 3u | EURASIA_VDM_TRIS))
	{
		failures++;
	}

	if ((storage[2] & ~EURASIA_VDMPDS_MAXINPUTINSTANCES_CLRMSK) != 0 ||
		(storage[2] & EURASIA_VDM_IDXSIZE_16BIT) == 0)
	{
		failures++;
	}

	if (storage[3] != ~EURASIA_VDM_WRAPCOUNT_CLRMSK)
	{
		failures++;
	}

	// Terminate object: state words followed by the terminate command.
	sink.reset();
	StateCommand terminate = fragment;
	terminate.m_lastTask = 1;
	if (!encoder.writeTerminateCommand(sink, terminate) || sink.getUsedWords() != 3)
	{
		return 1;
	}

	if ((storage[0] & EURASIA_TAPDSSTATE_LASTTASK) == 0 ||
		storage[2] != EURASIA_TAOBJTYPE_TERMINATE)
	{
		failures++;
	}

	// Stream link: target address only when no return words are given.
	sink.reset();
	if (!encoder.writeLinkCommand(sink, 0x40001000u, 0) || sink.getUsedWords() != 1)
	{
		return 1;
	}

	if (storage[0] != (0x40001000u >> 2))
	{
		failures++;
	}

	// Errors must be rejected without consuming words.
	sink.reset();
	IndexListCommand bad = indexList;
	bad.m_indexCount = 0;
	if (encoder.writeIndexListCommand(sink, bad) || sink.getUsedWords() != 0)
	{
		failures++;
	}

	if (sink.getGpuAddress(storage) != 0x40000000u)
	{
		failures++;
	}

	// Minimal clear stream: state(empty program) + state(fence) + terminate = 5 words.
	sink.reset();
	EmptyProgramKick m1b;
	m1b.m_emptyProgramAddress = 0x34000100u;
	m1b.m_emptyProgramBytes = 0x50u;
	m1b.m_emptyProgramUseAttributeWords = 0;
	m1b.m_regionFenceProgramAddress = 0x18000200u;
	m1b.m_regionFenceProgramBytes = 0x20u;
	m1b.m_regionFenceUseAttributeWords = 2;
	if (!encoder.writeEmptyProgramKick(sink, m1b) || sink.getUsedWords() != 5)
	{
		failures++;
	}
	else if (storage[0] != (EURASIA_TAOBJTYPE_STATE | (m1b.m_emptyProgramAddress >> 4)) ||
		storage[1] != 0x0000E100u ||
		storage[2] != ((m1b.m_regionFenceProgramAddress >> 4) | 0x60000000u) ||
		storage[3] != (((m1b.m_regionFenceProgramBytes >> 4) << 27) | 0x02022201u) ||
		storage[4] != 0xC0000000u)
	{
		failures++;
	}

	m1b.m_emptyProgramAddress = kInvalidGpuAddress;
	if (encoder.writeEmptyProgramKick(sink, m1b))
	{
		failures++;
	}

	return failures;
#else
	return 0;
#endif
}

} // namespace streams
} // namespace sgxl
