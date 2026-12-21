#include "shaders/emit/kick_programs.h"

#include "shaders/emit/dms.h"
#include "shaders/emit/emit_common.h"
#include "utils/dbg.h"

namespace sgxl {
namespace emit {

namespace {

#if defined(SGXL_HOST_BUILD)
// --- USSE load-sequence encodings (port of ref/vita_re libgpu_es4/usse.c:19-25) -------
//
// The pixel-event programs are USE assembly sequences: a phase instruction pair, one
// mov.skipinv per task-control slot, then an emitpix/end instruction. The constants
// below are the encodings the assembler produced.

const uint32_t kLoadSequencePhase0 = 0x00000000u; // phas #0, #0, pixel, end, parallel
const uint32_t kLoadSequencePhase1 = 0xfa440700u;
const uint32_t kLoadSequenceEmit0 = 0x81200000u; // emitpix.end.freep #0, r0, #0, r0, #4
const uint32_t kLoadSequenceEmit1 = 0xfb260000u;
const uint32_t kProgramEnd0 = 0x00000000u; // phas.end (1A575DFD output)
const uint32_t kProgramEnd1 = 0xfa4c0700u;

uint32_t loadLow(uint32_t slot, uint32_t address)
{
	return (address & 0x1fffffu) | (slot << 21);
}

uint32_t loadHigh(uint32_t address)
{
	return ((((address >> 21) << 4) & 0x1f0u)
		| ((((address >> 26) << 12) & 0x3f000u)) | 0xfca00000u);
}

uint32_t loadEndLow(uint32_t count)
{
	return (((count << 22) & 0x0fc00000u) | 0x200082u);
}

uint32_t loadEndHigh(uint32_t count)
{
	return (((count << 10) & 0x00c00000u) | ((count >> 3) & 0x1f8u) | 0xfb240000u);
}

#endif // SGXL_HOST_BUILD

// Fixed A5E331FA state-update program words. The reference implementation keeps them as
// immediates in libgpu_es4/pds.c A5E331FA (assembled from
// libgpu_es4/pds/stateupdate.pds.asm).
const uint32_t kStateUpdateCode[6] =
{
	0x070181a6u, 0x070581a6u, 0x070581a6u, 0x070581a6u, 0x070801a5u, 0xaf000000u
};

#if defined(SGXL_HOST_BUILD)
// Pixel-event PDS template and its fixed data words. The patched words are the gxm
// E98914E4 contract (libgpu_es4/pds.c:63-100): EOT code-ref, task control, flags, nop
// and kick code-refs.
const uint32_t kPixelEventCode[3] =
{
	0x93800003u, 0x07020185u, 0xaf000000u
};
const uint32_t kPixelEventFixed7 = 0xfffeffffu;
const uint32_t kPixelEventFixed8 = 0x00000100u;

#endif // SGXL_HOST_BUILD

#if !defined(SGXL_HOST_BUILD)
// Firmware PDS/USSE builders exported by SceGpuEs4User (not in the vdsuite stub; the
// project links lib/libSceGpuEs4User_pds_stub.a, generated from
// ref/PVR_PSP2/lib/SceGpuEs4User.emd). libgxm uses exactly these to build the
// pixel-event programs (ref/vita_re .../libgxm_es4/pixel_event.c), so calling them
// produces the same hardware bytes on device instead of the host emulation below.
extern "C" uint32_t SceGpuEs4User_53CACDAB(void *usseData, const uint32_t *params,
	uint32_t control);
extern "C" uint32_t SceGpuEs4User_1A575DFD(void *usseData);
extern "C" uint32_t SceGpuEs4User_86FC3202(void *usseData);
extern "C" uint32_t SceGpuEs4User_E98914E4(void *params, void *code, int textured,
	int perspective, int count);
#endif

// gxm_es4/usse.c: gxmCodeRefSetAddress - encode a program's GPU address into the PDS
// code-reference field (the high byte is preserved from the input ref).
// SGX_PIXSHADER_USE_CODE_BASE_INDEX (ref/PVR_PSP2 include/gpu_es4/eurasia/include4/sgxapi.h)
const uint32_t kPixelShaderUseCodeBaseIndex = 4u;

uint32_t makeCodeRef(GpuAddress address, GpuAddress heapBase)
{
	const uint32_t byteOffset = (uint32_t)(address - heapBase);
	return kPixelShaderUseCodeBaseIndex | (((byteOffset >> 3) << 4) & 0x00FFFFFFu);
}

} // namespace

// ---------------------------------------------------------------------------------
// MTE state
// ---------------------------------------------------------------------------------

// mte.c:235-259 (gxmMteStateInit) default MTE/ISP state words.
const uint32_t kDefaultWClamp = 0x3727C5ACu;    // 1e-5f
const uint32_t kDefaultCull = 0x00008000u;      // GXM_CULL_W_CLAMP
const uint32_t kDefaultFrontIsp = 0x00C00200u;
const uint32_t kDefaultBackIsp = 0x00C00200u;
const uint32_t kDefaultFrontStencil = 0x0E000000u;
const uint32_t kDefaultBackStencil = 0x0E000000u;

// USSE instructions of the generated MTE copy/update programs (gxmMteGetCopyProgram /
// gxmMteWriteUpdateBlock): the word forms are fixed instruction encodings, the address/count
// fields are patched by the emitters.
const uint32_t kCopyProgramPreambleWord1 = 0xFA440700u; // phas #0, #0, pixel, end, parallel
const uint32_t kCopyProgramMoveWord0 = 0xA0000000u;
const uint32_t kCopyProgramMoveWord1 = 0x50A10009u;
const uint32_t kCopyProgramEndWord0 = 0xA0200000u;
const uint32_t kCopyProgramEndWord1 = 0xFB274000u;
const uint32_t kPdsUpdateInstruction0 = 0x07000103u;
const uint32_t kPdsUpdateInstruction1 = 0x07040B25u;
const uint32_t kPdsUpdateInstruction2 = 0xAF000000u;

void initializeMteState(MteState *state)
{
	if (state == 0)
	{
		return;
	}
	// mte.c:235-259 (gxmMteStateInit).
	zeroMemory(state, sizeof(*state));
	state->m_dirty = kMteDirtyAll;
	state->m_wClampValue = kDefaultWClamp;
	state->m_cull = kDefaultCull;
	state->m_frontIsp = kDefaultFrontIsp;
	state->m_backIsp = kDefaultBackIsp;
	state->m_frontStencil = kDefaultFrontStencil;
	state->m_backStencil = kDefaultBackStencil;
}

uint32_t writeMteStateWords(const MteState &state, uint32_t *words, uint32_t capacityWords)
{
	// mte.c:137-199 (gxmMteWriteStateWords).
	if (words == 0)
	{
		return 0;
	}
	uint32_t count = 0;
	const uint32_t header = state.m_dirty;
	if (capacityWords < 1u)
	{
		return 0;
	}
	words[count++] = header;
#define APPEND_IF(bit, value) \
	do { if ((header & (bit)) != 0u) { if (count >= capacityWords) { return 0; } words[count++] = (value); } } while (0)
	APPEND_IF(kMteDirtyFrontIsp, state.m_frontIsp);
	APPEND_IF(kMteDirtyFrontBias, state.m_frontBias);
	APPEND_IF(kMteDirtyFrontStencil, state.m_frontStencil);
	APPEND_IF(kMteDirtyBackIsp, state.m_backIsp);
	APPEND_IF(kMteDirtyBackBias, state.m_backBias);
	APPEND_IF(kMteDirtyBackStencil, state.m_backStencil);
	if ((header & kMteDirtyPdsState) != 0u)
	{
		if (count + 3u > capacityWords)
		{
			return 0;
		}
		words[count++] = state.m_pdsState[0];
		words[count++] = state.m_pdsState[1];
		words[count++] = state.m_pdsState[2];
	}
	if ((header & kMteDirtyRegionClip) != 0u)
	{
		if (count + 2u > capacityWords)
		{
			return 0;
		}
		words[count++] = state.m_regionClip[0];
		words[count++] = state.m_regionClip[1];
	}
	if ((header & kMteDirtyViewport) != 0u)
	{
		if (count + 6u > capacityWords)
		{
			return 0;
		}
		for (uint32_t i = 0; i < 6u; i++)
		{
			words[count++] = state.m_viewport[i];
		}
	}
	APPEND_IF(kMteDirtyReserved0, state.m_reserved0);
	APPEND_IF(kMteDirtyVertexOutputs, state.m_vertexOutputs);
	APPEND_IF(kMteDirtyWClamp, state.m_wClampValue);
	APPEND_IF(kMteDirtyCull, state.m_cull);
	APPEND_IF(kMteDirtyReserved1, state.m_reserved1);
	APPEND_IF(kMteDirtyTexCoordOutputs, state.m_texCoordOutputs);
	APPEND_IF(kMteDirtyVertexOutputs2, state.m_vertexOutputs2);
#undef APPEND_IF
	return count;
}

// ---------------------------------------------------------------------------------
// MTE register-copy programs (gxmMteBuildCopyProgram, mte.c:41-73)
// ---------------------------------------------------------------------------------

uint32_t mteCopyProgramInstructionCount(uint32_t wordCount)
{
	return ((wordCount + 15u) >> 4) + 6u;
}

bool emitMteCopyProgram(CodeBuffer &vertexUsse, uint32_t usseFirstBank, uint32_t wordCount,
	GpuAddress *outCodeAddress, uint32_t *outInstructionCount)
{
	if (!vertexUsse.isValid() || wordCount == 0u || wordCount > 25u)
	{
		return false;
	}
	const uint32_t instructionCount = mteCopyProgramInstructionCount(wordCount);
	const uint32_t offset = vertexUsse.reserve(instructionCount * kUsseInstructionSize,
		kUsseInstructionSize * 2u >= 16u ? 16u : 8u);
	if (offset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *code = vertexUsse.wordsAt(offset);
	if (code == 0)
	{
		return false;
	}
	code[0] = 0;
	code[1] = kCopyProgramPreambleWord1;
	uint32_t *out = code + 2 + writeUsseHeader(code + 2);
	uint32_t done = 0;
	while (done < wordCount)
	{
		const uint32_t step = wordCount - done < 16u ? wordCount - done : 16u;
		out[0] = (done << 21) | (done << 7) | kCopyProgramMoveWord0;
		out[1] = ((step - 1u) << 12) | kCopyProgramMoveWord1;
		out += 2;
		done += step;
	}
	out[0] = kCopyProgramEndWord0;
	out[1] = kCopyProgramEndWord1;
	if (outCodeAddress != 0)
	{
		*outCodeAddress = usseCodeAddress(offset, usseFirstBank);
	}
	if (outInstructionCount != 0)
	{
		*outInstructionCount = instructionCount;
	}
	return true;
}

// ---------------------------------------------------------------------------------
// Vertex state-copy job (gxmMteWriteUpdateBlock, mte.c:75-100)
// ---------------------------------------------------------------------------------

bool buildStateJob(CodeBuffer &vertexUsse, uint32_t usseFirstBank, const MteState &state,
	GpuAddress stateDataDeviceAddress, uint32_t *outStateWords, uint32_t stateWordsCapacity,
	CodeBuffer &vertexPds, VertexStateJob *outJob)
{
	if (outJob == 0 || !vertexUsse.isValid() || !vertexPds.isValid()
		|| stateDataDeviceAddress == 0u)
	{
		return false;
	}
	zeroMemory(outJob, sizeof(*outJob));

	// 1) the MTE/ISP state data: a CPU copy for the driver's state-data block.
	const uint32_t stateWordCount = writeMteStateWords(state, outJob->m_stateWords, 25u);
	if (stateWordCount == 0u || stateWordCount > stateWordsCapacity)
	{
		return false;
	}
	for (uint32_t i = 0; i < stateWordCount; i++)
	{
		outStateWords[i] = outJob->m_stateWords[i];
	}

	// 2) the USSE register-copy program for that word count.
	GpuAddress copyCodeAddress = 0;
	uint32_t copyInstructions = 0;
	if (!emitMteCopyProgram(vertexUsse, usseFirstBank, stateWordCount, &copyCodeAddress,
		&copyInstructions))
	{
		return false;
	}

	// 3) the 11-word PDS update program pointing at the driver's MTE state-data block
	// (gxmMteWriteUpdateBlock, mte.c:75-100).
	const uint32_t pdsOffset = vertexPds.reserve(0x2cu, 16u);
	if (pdsOffset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *pds = vertexPds.wordsAt(pdsOffset);
	pds[0] = stateDataDeviceAddress;
	pds[1] = stateWordCount - 1u;
	pds[2] = copyCodeAddress;
	pds[3] = 0u;
	pds[8] = kPdsUpdateInstruction0;
	pds[9] = kPdsUpdateInstruction1;
	pds[10] = kPdsUpdateInstruction2;
	for (uint32_t i = 0; i < 11u; i++)
	{
		outJob->m_pdsWords[i] = pds[i];
	}
	outJob->m_pdsWordCount = 11u;
	outJob->m_pdsDataSizeBytes = 0x20u;
	outJob->m_stateWordCount = stateWordCount;
	outJob->m_copyProgramInstructions = copyInstructions;
	outJob->m_copyProgramCodeAddress = copyCodeAddress;
	outJob->m_stateDataPlaceholder = stateDataDeviceAddress;
	outJob->m_usePipe = 0u; // USEPIPE_1 (field 0; field 1 selects USEPIPE_2)
	outJob->m_mteEmit = 1u;
	outJob->m_partitions = 1u;
	outJob->m_useAttributeWords = (stateWordCount + 3u) >> 2;
	outJob->m_pdsDeviceAddress = vertexPds.addressAt(pdsOffset);
	outJob->m_annotations[0].m_blockKind = kKickBlockVertexPds;
	outJob->m_annotations[0].m_blockOffsetWords = pdsOffset / 4u;
	outJob->m_annotations[0].m_wordKind = kKickWordDeviceAddress;
	outJob->m_annotations[0].m_targetBlockKind = kKickBlockStateData;
	outJob->m_annotations[0].m_targetOffsetBytes = 0u;
	outJob->m_annotations[0].m_note = "driver MTE state-data block device VA";
	outJob->m_annotations[1].m_blockKind = kKickBlockVertexPds;
	outJob->m_annotations[1].m_blockOffsetWords = pdsOffset / 4u + 2u;
	outJob->m_annotations[1].m_wordKind = kKickWordUsseCodeAddress;
	outJob->m_annotations[1].m_targetBlockKind = kKickBlockVertexUsse;
	outJob->m_annotations[1].m_targetOffsetBytes =
		((copyCodeAddress >> 4) & 0x1fffffu) * 8u;
	outJob->m_annotations[1].m_note = "MTE register-copy USSE code address";
	outJob->m_annotations[2].m_blockKind = kKickBlockVertexPds;
	outJob->m_annotations[2].m_blockOffsetWords = pdsOffset / 4u + 3u;
	outJob->m_annotations[2].m_wordKind = kKickWordProgramTaskControl;
	outJob->m_annotations[2].m_targetBlockKind = kKickBlockVertexUsse;
	outJob->m_annotations[2].m_targetOffsetBytes = 0u;
	outJob->m_annotations[2].m_note = "MTE register-copy task control";
	outJob->m_annotationCount = 3u;
	return true;
}

// ---------------------------------------------------------------------------------
// A5E331FA state-update program (terminate job / region fence)
// ---------------------------------------------------------------------------------

bool buildStateUpdateProgram(CodeBuffer &pdsBuffer, uint32_t xMin, uint32_t yMin,
	uint32_t xMax, uint32_t yMax, GpuAddress copyProgramCodeAddress,
	uint32_t copyProgramTaskControl, StateUpdateProgram *outProgram)
{
	// Port of libgpu_es4/pds.c A5E331FA + libgxm mte.c gxmMteWriteRegionBlock.
	if (outProgram == 0 || !pdsBuffer.isValid())
	{
		return false;
	}
	zeroMemory(outProgram, sizeof(*outProgram));
	const uint32_t offset = pdsBuffer.reserve(18u * 4u, 16u);
	if (offset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *words = pdsBuffer.wordsAt(offset);
	words[0] = 0x00002000u;
	words[1] = 0u;
	words[2] = 0u;
	words[3] = 0u;
	words[4] = (yMax >> 5) | ((yMin >> 5) << 8) | ((xMax >> 5) << 16) | ((xMin >> 5) << 24);
	words[5] = 0x00000100u;
	words[6] = 0u;
	words[7] = 0u;
	words[8] = copyProgramCodeAddress;
	words[9] = copyProgramTaskControl;
	words[10] = 0u;
	words[11] = 0u;
	for (uint32_t i = 0; i < 6u; i++)
	{
		words[12u + i] = kStateUpdateCode[i];
	}
	for (uint32_t i = 0; i < 18u; i++)
	{
		outProgram->m_words[i] = words[i];
	}
	outProgram->m_wordCount = 18u;
	outProgram->m_dataSizeBytes = 0x30u;
	outProgram->m_placeholder = pdsBuffer.addressAt(offset);
	outProgram->m_annotations[0].m_blockKind = kKickBlockVertexPds;
	outProgram->m_annotations[0].m_blockOffsetWords = offset / 4u + 8u;
	outProgram->m_annotations[0].m_wordKind = kKickWordUsseCodeAddress;
	outProgram->m_annotations[0].m_targetBlockKind = kKickBlockVertexUsse;
	outProgram->m_annotations[0].m_targetOffsetBytes =
		((copyProgramCodeAddress >> 4) & 0x1fffffu) * 8u;
	outProgram->m_annotations[0].m_note = "state-update copy USSE code address";
	outProgram->m_annotations[1].m_blockKind = kKickBlockVertexPds;
	outProgram->m_annotations[1].m_blockOffsetWords = offset / 4u + 9u;
	outProgram->m_annotations[1].m_wordKind = kKickWordProgramTaskControl;
	outProgram->m_annotations[1].m_targetBlockKind = kKickBlockVertexUsse;
	outProgram->m_annotations[1].m_targetOffsetBytes = 0;
	outProgram->m_annotations[1].m_note = "state-update copy task control";
	outProgram->m_annotationCount = 2u;
	return true;
}

// ---------------------------------------------------------------------------------
// Pixel-event (EDM) programs
// ---------------------------------------------------------------------------------

bool buildPixelEventUsse(CodeBuffer &fragmentUsse, uint32_t usseFirstBank,
	const ColorSurfaceWords &surface, PixelEventUsse *outPrograms)
{
	// gxm_es4/pixel_event.c: EOT (53CACDAB), nop (1A575DFD), kick (86FC3202) built by the
	// firmware; on the host the deterministic emulation below is used instead.
	if (outPrograms == 0 || !fragmentUsse.isValid())
	{
		return false;
	}
	zeroMemory(outPrograms, sizeof(*outPrograms));

#if !defined(SGXL_HOST_BUILD)
	const uint32_t eotOffset = fragmentUsse.reserve(0x40u, 0x10u);
	if (eotOffset == kInvalidBufferOffset)
	{
		return false;
	}
	{
		uint32_t surfaceWords[6];
		surfaceWords[0] = surface.m_format;
		surfaceWords[1] = surface.m_data;
		surfaceWords[2] = surface.m_stride;
		surfaceWords[3] = surface.m_reserved;
		surfaceWords[4] = surface.m_clipMin;
		surfaceWords[5] = surface.m_clipMax;
		uint8_t *eotData = fragmentUsse.bytesAt(eotOffset);
		uint8_t *eotEnd = (uint8_t *)SceGpuEs4User_53CACDAB(eotData, surfaceWords,
			surface.m_control);
		if (eotEnd < eotData)
		{
			SGXL_LOG_ERROR("sgxl: emit: 53CACDAB returned 0x%08X (dout program)",
				(uint32_t)(uintptr_t)eotEnd);
			return false;
		}
		SGXL_LOG_DEBUG("sgxl: emit: dout USSE program bytes=%u control=0x%08X "
			"format=0x%08X data=0x%08X stride=0x%08X clip=0x%X/0x%X",
			(uint32_t)(eotEnd - eotData), surface.m_control, surface.m_format,
			surface.m_data, surface.m_stride, surface.m_clipMin, surface.m_clipMax);
		if ((uint32_t)(eotEnd - eotData) > 0x40u)
		{
			SGXL_LOG_ERROR("sgxl: emit: dout USSE program too long (%u)",
				(uint32_t)(eotEnd - eotData));
			return false;
		}
		const uint32_t used = (uint32_t)(eotEnd - eotData);
		if (!fragmentUsse.commitTo(eotOffset + used))
		{
			return false;
		}
#if defined(SGXL_DEBUG)
		{
			const uint32_t *eotWords = (const uint32_t *)eotData;
			for (uint32_t wi = 0; wi < used / 4u && wi < 16u; wi++)
			{
				SGXL_LOG_DEBUG("sgxl: emit: EOTW[%02u] = 0x%08X", wi, eotWords[wi]);
			}
		}
#endif
		outPrograms->m_eotWordCount = used / 4u;
		outPrograms->m_eotAddress = fragmentUsse.addressAt(eotOffset);
	}

	const uint32_t nopOffset = fragmentUsse.reserve(8u, 0x10u);
	if (nopOffset == kInvalidBufferOffset)
	{
		return false;
	}
	{
		uint8_t *nopData = fragmentUsse.bytesAt(nopOffset);
		uint8_t *nopEnd = (uint8_t *)SceGpuEs4User_1A575DFD(nopData);
		SGXL_LOG_DEBUG("sgxl: emit: nop USSE program bytes=%u",
			nopEnd >= nopData ? (uint32_t)(nopEnd - nopData) : 0u);
		if (nopEnd < nopData || (uint32_t)(nopEnd - nopData) > 8u)
		{
			return false;
		}
		const uint32_t used = (uint32_t)(nopEnd - nopData);
		if (!fragmentUsse.commitTo(nopOffset + used))
		{
			return false;
		}
		outPrograms->m_nopWordCount = used / 4u;
		outPrograms->m_nopAddress = fragmentUsse.addressAt(nopOffset);
	}

	const uint32_t kickOffset = fragmentUsse.reserve(0x20u, 0x10u);
	if (kickOffset == kInvalidBufferOffset)
	{
		return false;
	}
	{
		uint8_t *kickData = fragmentUsse.bytesAt(kickOffset);
		uint8_t *kickEnd = (uint8_t *)SceGpuEs4User_86FC3202(kickData);
		SGXL_LOG_DEBUG("sgxl: emit: kick USSE program bytes=%u",
			kickEnd >= kickData ? (uint32_t)(kickEnd - kickData) : 0u);
		if (kickEnd < kickData || (uint32_t)(kickEnd - kickData) > 0x20u)
		{
			return false;
		}
		const uint32_t used = (uint32_t)(kickEnd - kickData);
		if (!fragmentUsse.commitTo(kickOffset + used))
		{
			return false;
		}
		outPrograms->m_kickWordCount = used / 4u;
		outPrograms->m_kickAddress = fragmentUsse.addressAt(kickOffset);
	}
	outPrograms->m_eotCodeRef = makeCodeRef(outPrograms->m_eotAddress,
		fragmentUsse.gpuBase());
	outPrograms->m_nopCodeRef = makeCodeRef(outPrograms->m_nopAddress,
		fragmentUsse.gpuBase());
	outPrograms->m_kickCodeRef = makeCodeRef(outPrograms->m_kickAddress,
		fragmentUsse.gpuBase());
	return true;
#else
	// Host emulation (deterministic bytes used by the host unit tests).
	const uint32_t eotOffset = fragmentUsse.reserve(16u * 4u, 16u);
	if (eotOffset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *eot = fragmentUsse.wordsAt(eotOffset);
	const uint32_t surfaceWords[6] =
	{
		surface.m_format, surface.m_data, surface.m_stride, surface.m_reserved,
		surface.m_clipMin, surface.m_clipMax
	};
	eot[0] = kLoadSequencePhase0;
	eot[1] = kLoadSequencePhase1;
	for (uint32_t i = 0; i < 6u; i++)
	{
		eot[2u + i * 2u] = loadLow(i, surfaceWords[i]);
		eot[3u + i * 2u] = loadHigh(surfaceWords[i]);
	}
	eot[14] = loadEndLow(surface.m_control);
	eot[15] = loadEndHigh(surface.m_control);
	outPrograms->m_eotWordCount = 16u;
	outPrograms->m_eotAddress = usseCodeAddress(eotOffset, usseFirstBank);

	const uint32_t nopOffset = fragmentUsse.reserve(2u * 4u, 16u);
	if (nopOffset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *nop = fragmentUsse.wordsAt(nopOffset);
	nop[0] = kProgramEnd0;
	nop[1] = kProgramEnd1;
	outPrograms->m_nopWordCount = 2u;
	outPrograms->m_nopAddress = usseCodeAddress(nopOffset, usseFirstBank);

	const uint32_t kickOffset = fragmentUsse.reserve(8u * 4u, 16u);
	if (kickOffset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *kick = fragmentUsse.wordsAt(kickOffset);
	kick[0] = kLoadSequencePhase0;
	kick[1] = kLoadSequencePhase1;
	kick[2] = loadLow(0, 0u);
	kick[3] = loadHigh(0u);
	kick[4] = loadLow(1, 0u);
	kick[5] = loadHigh(0u);
	kick[6] = kLoadSequenceEmit0;
	kick[7] = kLoadSequenceEmit1;
	outPrograms->m_kickWordCount = 8u;
	outPrograms->m_kickAddress = usseCodeAddress(kickOffset, usseFirstBank);
	outPrograms->m_eotCodeRef = makeCodeRef(outPrograms->m_eotAddress,
		fragmentUsse.gpuBase());
	outPrograms->m_nopCodeRef = makeCodeRef(outPrograms->m_nopAddress,
		fragmentUsse.gpuBase());
	outPrograms->m_kickCodeRef = makeCodeRef(outPrograms->m_kickAddress,
		fragmentUsse.gpuBase());
	return true;
#endif
}

bool buildPixelEventPds(CodeBuffer &fragmentPds, const PixelEventUsse &programs,
	PixelEventPds *outPds, uint32_t fixMask, uint32_t msaaMode, uint32_t scaleMode)
{
	// gxm_es4/pixel_event.c gxmPdsBuildPixelProgram: 12 data words then the E98914E4 code.
	// Code refs are passed in gxm's encoded form (gxm_es4/usse.c gxmCodeRefSetAddress).
	if (outPds == 0 || !fragmentPds.isValid())
	{
		return false;
	}
	zeroMemory(outPds, sizeof(*outPds));

#if !defined(SGXL_HOST_BUILD)
	const uint32_t offset = fragmentPds.reserve(0x90u, 0x10u);
	if (offset == kInvalidBufferOffset)
	{
		return false;
	}
	struct PdsPixelParams
	{
		uint32_t program;
		uint32_t dataSize;
		uint32_t firstAddress;
		uint32_t firstTaskControl;
		uint32_t firstFlags;
		uint32_t secondAddress;
		uint32_t secondTaskControl;
		uint32_t secondFlags;
		uint32_t thirdAddress;
		uint32_t thirdTaskControl;
		uint32_t thirdFlags;
	} params;
	zeroMemory(&params, sizeof(params));
	// The USE work-interface word is
	//   [15:0]=CBASE|EXE, [31:24]=task register count (TRC),
	// with the following word 0 (CodeRef.taskControl unused). EOT consumes the six
	// colour-surface words plus control (TRC=7); nop/kick consume one.
	params.firstAddress = programs.m_eotCodeRef | (7u << 24);
	if ((fixMask & 0x2000u) != 0u)
	{
		// Internal mask bit13 (diagnostic): run the nop program in the EOT slot. The pixel stage still
		// executes and tiles are shaded, but no end-of-tile surface program runs. Splits an
		// EOT-program fault from fragment-shader/DMS faults.
		params.firstAddress = programs.m_nopCodeRef | (1u << 24);
		SGXL_LOG_INFO("sgxl: pixel-event EOT slot neutralized (mask bit13)");
	}
	if ((fixMask & 0x4000u) != 0u)
	{
		// Internal mask bit14 (diagnostic): override the EOT task-register count (TRC). Bits 16..18 of the
		// mask carry the value.
		const uint32_t trc = (fixMask >> 16) & 0x7u;
		params.firstAddress = programs.m_eotCodeRef | (trc << 24);
		SGXL_LOG_INFO("sgxl: pixel-event EOT TRC override -> %u", trc);
	}
	params.firstTaskControl = 0u;
	params.firstFlags = 0x00020000u;
	params.secondAddress = programs.m_nopCodeRef | (1u << 24);
	params.secondTaskControl = 0u;
	params.secondFlags = 0u;
	params.thirdAddress = programs.m_kickCodeRef | (1u << 24);
	params.thirdTaskControl = 0u;
	params.thirdFlags = 0x00030000u;
	uint8_t *code = fragmentPds.bytesAt(offset);
	// gxmPdsBuildPixelProgram (pixel_event.c:92-124):
	//   count      = (mode == 1 && samples == 1) ? 4 : samples
	//   textured   = (samples != 1 && mode == 0)  // MSAA without downscale
	//   perspective= (mode == 1 && samples == 1)  // downscale without MSAA
	// With MSAA + PBE downscale (mode 1, samples 2/4) both flags are 0 and count = samples.
	const uint32_t samples = msaaMode == 1u ? 2u : (msaaMode == 2u ? 4u : 1u);
	const int textured = (samples != 1u && (scaleMode & 3u) == 0u) ? 1 : 0;
	const int perspective = ((scaleMode & 3u) == 1u && samples == 1u) ? 1 : 0;
	const uint32_t count = ((scaleMode & 3u) == 1u && samples == 1u) ? 4u : samples;
	uint8_t *codeEnd = (uint8_t *)SceGpuEs4User_E98914E4(&params, code, textured,
		perspective, (int)count);
	SGXL_LOG_DEBUG("sgxl: emit: E98914E4 bytes=%u dataSize=0x%X first=0x%08X "
		"second=0x%08X third=0x%08X msaa=%u scale=%u samples=%u",
		codeEnd >= code ? (uint32_t)(codeEnd - code) : 0u,
		params.dataSize, params.firstAddress, params.secondAddress, params.thirdAddress,
		msaaMode, scaleMode & 3u, samples);
	if (codeEnd < code || (uint32_t)(codeEnd - code) > 0x90u)
	{
		return false;
	}
	const uint32_t used = (uint32_t)(codeEnd - code);
	if (!fragmentPds.commitTo(offset + used))
	{
		return false;
	}
	const uint32_t wordCount = used / 4u;
	for (uint32_t i = 0; i < wordCount && i < 16u; i++)
	{
		outPds->m_words[i] = fragmentPds.wordsAt(offset)[i];
	}
	outPds->m_wordCount = wordCount;
	outPds->m_dataSizeBytes = params.dataSize;
	outPds->m_info = 0x4000u;
	outPds->m_edmDataSize = params.dataSize >> 4;
	outPds->m_pdsPlaceholder = fragmentPds.addressAt(offset);
	return true;
#else
	const uint32_t offset = fragmentPds.reserve(16u * 4u, 16u);
	if (offset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *words = fragmentPds.wordsAt(offset);
	words[0] = programs.m_eotAddress;
	words[1] = 0u; // EOT task control
	words[2] = programs.m_nopAddress; // gxm passes the nop program second
	words[3] = 0u;
	words[4] = programs.m_kickAddress; // and the EOR kick third
	words[5] = 0u;
	words[6] = 0u;
	words[7] = kPixelEventFixed7;
	words[8] = kPixelEventFixed8;
	words[9] = 0x00030000u;
	words[10] = 0x00020000u;
	words[11] = 0u;
	for (uint32_t i = 0; i < 3u; i++)
	{
		words[12u + i] = kPixelEventCode[i];
	}
	for (uint32_t i = 0; i < 15u; i++)
	{
		outPds->m_words[i] = words[i];
	}
	outPds->m_wordCount = 15u;
	outPds->m_dataSizeBytes = 0x30u;
	outPds->m_info = 0x4000u;
	outPds->m_edmDataSize = outPds->m_dataSizeBytes >> 4;
	outPds->m_pdsPlaceholder = fragmentPds.addressAt(offset);
	return true;
#endif
}

// ---------------------------------------------------------------------------------
// Background object (gxm background_object.c)
// ---------------------------------------------------------------------------------

namespace {

// gxmPdsWriteStateWords (pds_sce.c:66-78): three PDS state words for a program pair.
void pdsStateWords(uint32_t *words, const PdsProgram &vertexBlock, uint32_t flags,
	const PdsProgram &fragmentBlock)
{
	const uint32_t vertexSize = vertexBlock.m_dataSizeBytes;
	const uint32_t fragmentSize = fragmentBlock.m_dataSizeBytes;
	const uint32_t vertexAddress = vertexBlock.m_address;
	const uint32_t fragmentAddress = fragmentBlock.m_address;
	// The reference uses the raw chunk-buffer pointers and tests their sign; the
	// placeholders are always positive (device VAs below 2 GiB for the MTL heaps), so the
	// sign bits are zero.
	words[0] = ((vertexAddress << 1) >> 5) | ((vertexSize >> 4) << 27);
	words[1] = flags;
	words[2] = ((fragmentAddress << 1) >> 5) | ((fragmentSize >> 4) << 27);
}

// gxmPdsBuildSimpleProgram with value 0/count 0 (pds_sce.c:467-508): 6 words,
// 4 data words, one USSE task control + PDS halt.
bool buildSimpleProgram(CodeBuffer &buffer, GpuAddress programAddress, uint32_t taskControl,
	PdsProgram *outProgram)
{
	if (!buffer.isValid())
	{
		return false;
	}
	const uint32_t offset = buffer.reserve(0x18u, 16u);
	if (offset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *words = buffer.wordsAt(offset);
	words[0] = programAddress;
	words[1] = taskControl;
	words[2] = 0u;
	words[3] = 0u;
	words[4] = 0x07000185u; // DOUTD MOVS control (pdsDataWord(dst=5, slot=0, count=3))
	words[5] = 0xaf000000u;
	outProgram->m_dataSizeBytes = 0x10u;
	outProgram->m_totalSizeBytes = 0x18u;
	outProgram->m_offset = offset;
	outProgram->m_address = buffer.addressAt(offset);
	outProgram->m_instructionAddress = buffer.addressAt(offset + 0x10u);
	return true;
}

} // namespace

bool buildBackgroundBundle(CodeBuffer &fragmentUsse, uint32_t usseFirstBank,
	CodeBuffer &fragmentPds, const BackgroundSurface &surface, BackgroundBundle *outBundle)
{
	// Port of ref/vita_re libgxm_es4/background_object.c (samples <= 1 path), the path
	// used by clears. The runtime downscale-filter path (samples > 1, multi-sample
	// resolve) is not emitted.
	if (outBundle == 0 || !fragmentUsse.isValid() || !fragmentPds.isValid())
	{
		return false;
	}
	zeroMemory(outBundle, sizeof(*outBundle));

	// --- background USSE program (background_object.c:10-75) ---
	const uint32_t usseOffset = fragmentUsse.reserve(0x40u, 16u);
	if (usseOffset == kInvalidBufferOffset)
	{
		return false;
	}
	uint32_t *code = fragmentUsse.wordsAt(usseOffset);
	code[0] = 0x00000000u;
	code[1] = 0xfa440700u;
	if (surface.m_outputRegisterSize != 0u)
	{
		code[2] = 0x83000000u;
		code[3] = 0x38840541u;
	}
	else
	{
		code[2] = 0xa0000000u;
		code[3] = 0x50a50009u;
	}
	for (uint32_t i = 0; i < 4u; i++)
	{
		outBundle->m_usseProgramWords[i] = code[i];
	}
	outBundle->m_usseProgramWordCount = 4u;
	outBundle->m_taskControl = 10u;
	uint32_t dmsWord = 0;
	(void)dmsFragmentWord(4u, 0u, 0u, false, 0u, &dmsWord);
	outBundle->m_dmsWord = dmsWord;
	const GpuAddress backgroundCode = usseCodeAddress(usseOffset, usseFirstBank);

	// --- background texture PDS (background_object.c:77-105) ---
	ProgramFragmentInput input;
	zeroMemory(&input, sizeof(input));
	input.m_inputWord = 0xf800u;
	input.m_textureIndex = 0u;
	const uint32_t wide = surface.m_outputRegisterSize == 1u ? 1u : 0u;
	input.m_iteratorBits = wide << 6;
	input.m_samplerBits = 0u; // RGBA8 default-uniform path (gxmColorFormatGetFloatMode4 = 0)
	PdsProgram texturePds;
	zeroMemory(&texturePds, sizeof(texturePds));
	if (!buildFragmentPds(fragmentPds, &input, 1u, 0, backgroundCode,
		outBundle->m_taskControl, &texturePds))
	{
		return false;
	}
	// Patch the background texture control words into the PDS data segment (gxm passes
	// &surface->backgroundTex so the sampler slot holds them from the start).
	{
		uint32_t *textureWords = fragmentPds.wordsAt(texturePds.m_offset);
		for (uint32_t i = 0; i < 4u; i++)
		{
			textureWords[i] = surface.m_textureControl[i];
		}
	}
	outBundle->m_texturePdsWordCount = texturePds.m_totalSizeBytes / 4u;
	outBundle->m_textureDataSizeBytes = texturePds.m_dataSizeBytes;
	{
		const uint32_t *source = fragmentPds.wordsAt(texturePds.m_offset);
		for (uint32_t i = 0; i < outBundle->m_texturePdsWordCount && i < 16u; i++)
		{
			outBundle->m_texturePdsWords[i] = source[i];
		}
	}

	// --- background filter PDS (background_object.c:113-152, samples <= 1 path) ---
	PdsProgram filterPds;
	zeroMemory(&filterPds, sizeof(filterPds));
	if (!buildSimpleProgram(fragmentPds, backgroundCode, outBundle->m_taskControl, &filterPds))
	{
		return false;
	}
	{
		const uint32_t *source = fragmentPds.wordsAt(filterPds.m_offset);
		outBundle->m_filterPdsWordCount = filterPds.m_totalSizeBytes / 4u;
		for (uint32_t i = 0; i < outBundle->m_filterPdsWordCount && i < 16u; i++)
		{
			outBundle->m_filterPdsWords[i] = source[i];
		}
	}
	outBundle->m_filterDataSizeBytes = filterPds.m_dataSizeBytes;

	// --- hardware BG-object PDS state words (gxmPdsWriteStateWords) ---
	pdsStateWords(outBundle->m_specObject, filterPds, outBundle->m_dmsWord, texturePds);

	{
		// Diagnostic: addresses the background object will use, so they can be
		// compared with the heaps' emission addresses (spec words encode addr/size pairs).
		static uint32_t s_bgAddrLogs = 0u;
		if (s_bgAddrLogs < 24u)
		{
			s_bgAddrLogs++;
			SGXL_LOG_INFO("sgxl: BGADDR bank=%u usseOff=0x%X usseCode=0x%08X "
				"filterAddr=0x%08X filterOff=0x%X filterSize=0x%X "
				"textureAddr=0x%08X textureOff=0x%X textureSize=0x%X dms=0x%08X "
				"spec={0x%08X,0x%08X,0x%08X}",
				usseFirstBank, usseOffset, backgroundCode,
				filterPds.m_address, filterPds.m_offset, filterPds.m_totalSizeBytes,
				texturePds.m_address, texturePds.m_offset, texturePds.m_totalSizeBytes,
				outBundle->m_dmsWord, outBundle->m_specObject[0],
				outBundle->m_specObject[1], outBundle->m_specObject[2]);
		}
	}

	// Annotations for the address-bearing words.
	uint32_t annotationCount = 0;
	// filter PDS data word 0: background USSE code address
	outBundle->m_annotations[annotationCount].m_blockKind = kKickBlockFragmentPds;
	outBundle->m_annotations[annotationCount].m_blockOffsetWords = filterPds.m_offset / 4u;
	outBundle->m_annotations[annotationCount].m_wordKind = kKickWordUsseCodeAddress;
	outBundle->m_annotations[annotationCount].m_targetBlockKind = kKickBlockFragmentUsse;
	outBundle->m_annotations[annotationCount].m_targetOffsetBytes = usseOffset;
	outBundle->m_annotations[annotationCount].m_note = "background-object USSE code address";
	annotationCount++;
	// texture PDS data word 4 (program address) and 5 (task control)
	outBundle->m_annotations[annotationCount].m_blockKind = kKickBlockFragmentPds;
	outBundle->m_annotations[annotationCount].m_blockOffsetWords = texturePds.m_offset / 4u + 4u;
	outBundle->m_annotations[annotationCount].m_wordKind = kKickWordUsseCodeAddress;
	outBundle->m_annotations[annotationCount].m_targetBlockKind = kKickBlockFragmentUsse;
	outBundle->m_annotations[annotationCount].m_targetOffsetBytes = usseOffset;
	outBundle->m_annotations[annotationCount].m_note =
		"background texture PDS program USSE code address";
	annotationCount++;
	outBundle->m_annotations[annotationCount].m_blockKind = kKickBlockFragmentPds;
	outBundle->m_annotations[annotationCount].m_blockOffsetWords = texturePds.m_offset / 4u + 5u;
	outBundle->m_annotations[annotationCount].m_wordKind = kKickWordProgramTaskControl;
	outBundle->m_annotations[annotationCount].m_targetBlockKind = kKickBlockFragmentUsse;
	outBundle->m_annotations[annotationCount].m_targetOffsetBytes = 0u;
	outBundle->m_annotations[annotationCount].m_note = "background texture task control";
	annotationCount++;
	// specObject[0]/[2]: encoded PDS state addresses of the filter/texture programs.
	outBundle->m_annotations[annotationCount].m_blockKind = kKickBlockNone; // kick field
	outBundle->m_annotations[annotationCount].m_blockOffsetWords = 0u;
	outBundle->m_annotations[annotationCount].m_wordKind = kKickWordPdsStateAddress;
	outBundle->m_annotations[annotationCount].m_targetBlockKind = kKickBlockFragmentPds;
	outBundle->m_annotations[annotationCount].m_targetOffsetBytes = filterPds.m_offset;
	outBundle->m_annotations[annotationCount].m_note =
		"aui32SpecObject[0]: filter PDS encoded address/data size";
	annotationCount++;
	outBundle->m_annotations[annotationCount].m_blockKind = kKickBlockNone; // kick field
	outBundle->m_annotations[annotationCount].m_blockOffsetWords = 2u;
	outBundle->m_annotations[annotationCount].m_wordKind = kKickWordPdsStateAddress;
	outBundle->m_annotations[annotationCount].m_targetBlockKind = kKickBlockFragmentPds;
	outBundle->m_annotations[annotationCount].m_targetOffsetBytes = texturePds.m_offset;
	outBundle->m_annotations[annotationCount].m_note =
		"aui32SpecObject[2]: texture PDS encoded address/data size";
	annotationCount++;
	outBundle->m_annotationCount = annotationCount;
	return true;
}

} // namespace emit
} // namespace sgxl
