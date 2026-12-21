#include "backend/kick_submission.h"

#include "core/query_state.h"
#include "utils/dbg.h"

namespace sgxl
{
namespace kick
{

namespace
{

void zeroBytes(void *memory, uint32_t size)
{
	// Hot: FrameKickBundle (4.6 KB), BundleFrameInputPOD (1.6 KB) and draw records are zeroed
	// every frame/group. stdlib memset is NEON-optimised and handles unaligned/small sizes.
	if (memory != 0 && size != 0u)
	{
		memset(memory, 0, size);
	}
}

const uint32_t kg_pdsProgramAlignment = 16u;   // TAPDSSTATE_BASEADDR align field
const uint32_t kg_indexDataAlignment = 4u;
const uint32_t kg_maxStateWordCount = 128u;
// kg_maxDraws is shared with RenderBackend (declared in kick_submission.h).

bool checkDeviceRange(const AddressMap &addressMap, GpuAddress address, uint32_t size,
	const char *what)
{
	if (address == 0 || address == kInvalidGpuAddress)
	{
		SGXL_LOG_ERROR("sgxl::kick: %s device address is null", what);
		return false;
	}
	if (size == 0)
	{
		size = 1;
	}
	if (!addressMap.containsDevice(address, size))
	{
		SGXL_LOG_ERROR("sgxl::kick: %s device address 0x%08X+0x%X is not a known "
			"device range", what, address, size);
		return false;
	}
	return true;
}

bool checkPdsProgram(const AddressMap &addressMap, GpuAddress address, uint32_t size,
	const char *what)
{
	if (address == 0 || size == 0)
	{
		SGXL_LOG_ERROR("sgxl::kick: %s PDS program missing", what);
		return false;
	}
	if ((address & (kg_pdsProgramAlignment - 1u)) != 0u)
	{
		SGXL_LOG_ERROR("sgxl::kick: %s PDS base 0x%08X is not 16-byte aligned", what,
			address);
		return false;
	}
	if ((size & (kg_pdsProgramAlignment - 1u)) != 0u)
	{
		SGXL_LOG_ERROR("sgxl::kick: %s PDS data size 0x%X is not a multiple of 16", what,
			size);
		return false;
	}
	return checkDeviceRange(addressMap, address, size, what);
}

} // namespace

uint32_t getSubmissionStateCount(const Submission &submission)
{
	return submission.m_stateCount > 1u ? submission.m_stateCount : 1u;
}

const StateJobInput *getSubmissionState(const Submission &submission, uint32_t index)
{
	if (submission.m_stateCount > 1u)
	{
		if (submission.m_states == 0 || index >= submission.m_stateCount)
		{
			return 0;
		}
		return &submission.m_states[index];
	}
	return index == 0u ? submission.m_state : 0;
}

StreamPlan planStream(const Submission &submission)
{
	StreamPlan plan;
	zeroBytes(&plan, sizeof(plan));
	const uint32_t stateCount = getSubmissionStateCount(submission);
	if (stateCount > 1u)
	{
		// Multi-state kick: a state job (and its optional vertex-state object) is emitted
		// each time a primitive switches to a different state group.
		uint32_t lastState = 0xFFFFFFFFu;
		for (uint32_t i = 0; i < submission.m_primitiveCount; i++)
		{
			const PrimitiveInput &primitive = submission.m_primitives[i];
			if (primitive.m_stateIndex == lastState)
			{
				continue;
			}
			lastState = primitive.m_stateIndex;
			const StateJobInput *state = getSubmissionState(submission,
				primitive.m_stateIndex);
			if (state == 0 || state->m_skipMteStateJob == 0u)
			{
				plan.m_stateWords += 2u;
			}
			if (state != 0 && state->m_vertexStateDmaEnabled != 0)
			{
				plan.m_vertexStateWords += 2u;
			}
		}
	}
	else
	{
		if (submission.m_state != 0)
		{
			plan.m_stateWords = 2;
		}
		if (submission.m_vertexStateDmaEnabled != 0)
		{
			plan.m_vertexStateWords = 2;
		}
	}
	plan.m_drawCount = submission.m_primitiveCount;
	plan.m_primitiveWords = 6u * submission.m_primitiveCount;
	if (submission.m_terminate != 0)
	{
		plan.m_terminateWords = 2;
		plan.m_tokenWords = 1;
	}
	plan.m_totalWords = plan.m_stateWords + plan.m_vertexStateWords +
		plan.m_primitiveWords + plan.m_terminateWords + plan.m_tokenWords;
	return plan;
}

uint32_t stateJobDataSizeUnits(uint32_t pdsProgramDataSize)
{
	return pdsProgramDataSize >> 4;
}

uint32_t primitiveIndexCount(uint32_t triangleCount)
{
	return triangleCount * 3u;
}

uint32_t stateJobAttributeDwords(uint32_t stateWordCount)
{
	return (stateWordCount + 3u) >> 2;
}

bool validateSubmission(const AddressMap &addressMap, const Submission &submission)
{
	// --- mandatory complete-job state step (KICK_FAILURE_ANALYSIS 3b/4) ----
	const uint32_t stateCount = getSubmissionStateCount(submission);
	if (stateCount > kg_maxStatesPerKick)
	{
		SGXL_LOG_ERROR("sgxl::kick: too many state groups (%u)", stateCount);
		return false;
	}
	for (uint32_t group = 0; group < stateCount; group++)
	{
		const StateJobInput *state = getSubmissionState(submission, group);
		if (state == 0)
		{
			SGXL_LOG_ERROR("sgxl::kick: submission has no MTE/ISP state job (group %u)",
				group);
			return false;
		}
		if (!checkPdsProgram(addressMap, state->m_pdsProgramDeviceAddress,
				state->m_pdsProgramDataSize, "state-update"))
		{
			return false;
		}
		if (state->m_stateWordCount == 0 ||
			state->m_stateWordCount > kg_maxStateWordCount ||
			state->m_stateWords == 0)
		{
			SGXL_LOG_ERROR("sgxl::kick: invalid MTE state word block (%u words, group %u)",
				state->m_stateWordCount, group);
			return false;
		}
		if (state->m_usePipe > 1u || state->m_partitions == 0u)
		{
			SGXL_LOG_ERROR("sgxl::kick: invalid state job pipes/partitions (%u/%u, "
				"group %u)", state->m_usePipe, state->m_partitions, group);
			return false;
		}
	}

	// --- draw objects ---------------------------------------------------------
	if (submission.m_primitiveCount > kg_maxDraws)
	{
		SGXL_LOG_ERROR("sgxl::kick: too many draw objects (%u)",
			submission.m_primitiveCount);
		return false;
	}
	if (submission.m_primitiveCount != 0 && submission.m_primitives == 0)
	{
		SGXL_LOG_ERROR("sgxl::kick: draw objects missing");
		return false;
	}
	// Per-submission dedupe of repeated address checks: one-shot frames point many
	// primitives at the same patched vertex-PDS image (glesgear: 280 draws over 3 VBOs) and
	// often reuse an index-list base (persistent sequential list); validating an identical
	// (address, size) pair once is sufficient.
	GpuAddress lastPdsAddress = 0u;
	uint32_t lastPdsSize = 0u;
	bool lastPdsValid = false;
	GpuAddress lastIndexAddress = 0u;
	uint32_t lastIndexCount = 0u;
	uint32_t lastIndexSize16Bit = 0u;
	bool lastIndexValid = false;
	for (uint32_t i = 0; i < submission.m_primitiveCount; i++)
	{
		const PrimitiveInput &primitive = submission.m_primitives[i];
		const bool sameIndex = lastIndexValid &&
			primitive.m_indexDataDeviceAddress == lastIndexAddress &&
			primitive.m_indexCount == lastIndexCount &&
			primitive.m_indexSize16Bit == lastIndexSize16Bit;
		if (!sameIndex &&
			(primitive.m_indexCount == 0 ||
				(primitive.m_indexDataDeviceAddress & (kg_indexDataAlignment - 1u)) != 0u ||
				!checkDeviceRange(addressMap, primitive.m_indexDataDeviceAddress,
					primitive.m_indexCount * (primitive.m_indexSize16Bit != 0 ? 2u : 4u),
					"index list")))
		{
			SGXL_LOG_ERROR("sgxl::kick: invalid index list in draw %u (addr 0x%08X "
				"count %u)", i, primitive.m_indexDataDeviceAddress,
				primitive.m_indexCount);
			return false;
		}
		if (!sameIndex)
		{
			lastIndexValid = true;
			lastIndexAddress = primitive.m_indexDataDeviceAddress;
			lastIndexCount = primitive.m_indexCount;
			lastIndexSize16Bit = primitive.m_indexSize16Bit;
		}
		const bool samePds = lastPdsValid &&
			primitive.m_vertexPdsProgramDeviceAddress == lastPdsAddress &&
			primitive.m_vertexPdsProgramDataSize == lastPdsSize;
		if (!samePds &&
			!checkPdsProgram(addressMap, primitive.m_vertexPdsProgramDeviceAddress,
				primitive.m_vertexPdsProgramDataSize, "vertex-PDS"))
		{
			return false;
		}
		if (!samePds)
		{
			lastPdsValid = true;
			lastPdsAddress = primitive.m_vertexPdsProgramDeviceAddress;
			lastPdsSize = primitive.m_vertexPdsProgramDataSize;
		}
		if (stateCount > 1u && primitive.m_stateIndex >= stateCount)
		{
			SGXL_LOG_ERROR("sgxl::kick: draw %u names state group %u of %u", i,
				primitive.m_stateIndex, stateCount);
			return false;
		}
	}

	// --- VDM vertex-state object: staged uniform-DMA block --------------------
	for (uint32_t group = 0; group < stateCount; group++)
	{
		const StateJobInput *state = getSubmissionState(submission, group);
		const uint32_t enabled = stateCount > 1u ? state->m_vertexStateDmaEnabled :
			submission.m_vertexStateDmaEnabled;
		const GpuAddress program = stateCount > 1u ?
			state->m_vertexStateDmaProgramDeviceAddress :
			submission.m_vertexStateDmaProgramDeviceAddress;
		const uint32_t dataSize = stateCount > 1u ? state->m_vertexStateDmaDataSize :
			submission.m_vertexStateDmaDataSize;
		if (enabled != 0)
		{
			// gxm's VDM vertex-state object carries the DMA block's gxm dataSize
			// (controlOffset*4): 0x10 for zero DMA entries (no-uniform vertex program),
			// 0x20 for one/two entries, 0x30 for three/four. The ProgramLayer stages at
			// most two entries; accept the full gxm range here.
			const bool dataSizeValid = dataSize == 0x2Cu || dataSize == 0x10u ||
				dataSize == 0x20u || dataSize == 0x30u;
			if (program == 0 || (program & 15u) != 0u || !dataSizeValid ||
				(dataSize >> 4) == 0u ||
				!checkDeviceRange(addressMap, program, dataSize,
					"uniform-DMA vertex state"))
			{
				SGXL_LOG_ERROR("sgxl::kick: invalid staged uniform-DMA vertex state "
					"block (group %u)", group);
				return false;
			}
		}
		else if (program != 0 || dataSize != 0)
		{
			SGXL_LOG_ERROR("sgxl::kick: DMA vertex state set but not enabled (group %u)",
				group);
			return false;
		}
	}

	// --- depth/stencil surface + ZLS extent checks ----------------------------
	// A depth-enabled kick must name an aligned, mapped depth surface and a coherent ZLS
	// control word: tiled/enabled base bits, a non-zero format field, and a stride that covers
	// the kick width. A separate S8 stencil plane (when allocated) must be aligned and mapped.
	if (submission.m_depthEnabled != 0u)
	{
		if (submission.m_depthSurfaceAddress == 0u ||
			(submission.m_depthSurfaceAddress & 15u) != 0u ||
			!checkDeviceRange(addressMap, submission.m_depthSurfaceAddress, 16u, "depth surface"))
		{
			SGXL_LOG_ERROR("sgxl::kick: invalid depth surface address 0x%08X",
				submission.m_depthSurfaceAddress);
			return false;
		}
		const uint32_t zls = submission.m_depthZlsControl;
		const uint32_t zlsStridePixels = ((((zls & 0x7F8u) >> 3u) + 1u) << 5u);
		// Known depth formats and their ZLS layout: packed S8D24 (and D16) are TILED
		// (0x11000); real VitaGL's DF32M_S8 display depth is LINEAR (tile bits 0) with the
		// separate S8 stencil plane, so the format field is read from 0x07EEE000
		// (DF32M's format lives at 0xEE000) and DF32M_S8 kicks are accepted.
		const uint32_t zlsFormat = zls & 0x07EEE000u;
		const uint32_t zlsTile = zls & 0x00011000u;
		const bool knownFormat = zlsFormat == 0x01266000u || zlsFormat == 0x000EE000u ||
			zlsFormat == 0x02444000u || zlsFormat == 0x000CC000u ||
			zlsFormat == 0x00066000u;
		const bool layoutOk = (zlsTile == 0x00011000u) ||
			(zlsFormat == 0x000EE000u && zlsTile == 0u);
		if (!knownFormat || !layoutOk ||
			zlsStridePixels < submission.m_width || zlsStridePixels > 4096u)
		{
			SGXL_LOG_ERROR("sgxl::kick: invalid depth ZLS control 0x%08X (format 0x%X tile 0x%X "
				"stride %u px, kick width %u)", zls, zlsFormat, zlsTile, zlsStridePixels,
				submission.m_width);
			return false;
		}
	}
	if (submission.m_stencilSurfaceAddress != 0u &&
		((submission.m_stencilSurfaceAddress & 15u) != 0u ||
			!checkDeviceRange(addressMap, submission.m_stencilSurfaceAddress, 16u,
				"stencil surface")))
	{
		SGXL_LOG_ERROR("sgxl::kick: invalid stencil surface address 0x%08X",
			submission.m_stencilSurfaceAddress);
		return false;
	}

	// --- occlusion-query visibility result buffer (core/query_state.h) ---------
	// The kernel programs one per-core result address as base + core*4*count, so the buffer
	// must be 16-byte aligned and mapped for the full 4-core span; count is dwords per core
	// and must be a 16-byte-aligned stride (multiple of 4).
	if (submission.m_visTestResultAddress != 0u || submission.m_visTestCount != 0u)
	{
		if (submission.m_visTestResultAddress == 0u ||
			submission.m_visTestResultAddress == kInvalidGpuAddress ||
			(submission.m_visTestResultAddress & 15u) != 0u ||
			submission.m_visTestCount == 0u ||
			submission.m_visTestCount > query::kVisibilityStrideWords ||
			(submission.m_visTestCount & 3u) != 0u ||
			!checkDeviceRange(addressMap, submission.m_visTestResultAddress,
				query::kVisibilityCoreCount * submission.m_visTestCount * 4u,
				"visibility results"))
		{
			SGXL_LOG_ERROR("sgxl::kick: invalid visibility result buffer 0x%08X/%u "
				"(16-byte aligned base, multiple-of-4 stride <= %u required)",
				submission.m_visTestResultAddress, submission.m_visTestCount,
				query::kVisibilityStrideWords);
			return false;
		}
	}

	// --- terminate job consistency (optional, mandatory iff scene ends) -------
	if (submission.m_terminate != 0)
	{
		if (!checkPdsProgram(addressMap, submission.m_terminatePdsProgramDeviceAddress,
				submission.m_terminatePdsProgramDataSize, "terminate-state"))
		{
			return false;
		}
	}
	else if (submission.m_terminatePdsProgramDeviceAddress != 0 ||
		submission.m_terminatePdsProgramDataSize != 0)
	{
		SGXL_LOG_ERROR("sgxl::kick: terminate program set on a non-terminating kick");
		return false;
	}

	// --- kick field invariants (KICK_FAILURE_ANALYSIS 5.4) --------------------
	if (submission.m_rtDataSetHandle == 0)
	{
		SGXL_LOG_ERROR("sgxl::kick: missing render-target dataset");
		return false;
	}
	if (submission.m_width == 0 || submission.m_height == 0 ||
		submission.m_width > 4096u || submission.m_height > 4096u)
	{
		SGXL_LOG_ERROR("sgxl::kick: invalid scene dimensions %ux%u",
			submission.m_width, submission.m_height);
		return false;
	}

	const uint32_t colour = submission.m_colourEnabled != 0 ? 1u : 0u;
	const uint32_t zOnly = submission.m_zOnlyRender != 0 ? 1u : 0u;
	if (colour + zOnly != 1u)
	{
		SGXL_LOG_ERROR("sgxl::kick: kick must be exactly one of colour/z-only");
		return false;
	}

	if (colour != 0)
	{
		if (submission.m_edmPixelPdsAddress == 0 ||
			submission.m_edmPixelPdsDataSize == 0 ||
			submission.m_edmPixelPdsInfo == 0)
		{
			SGXL_LOG_ERROR("sgxl::kick: colour kick requires the EDM pixel PDS program");
			return false;
		}
		if (!checkDeviceRange(addressMap, submission.m_edmPixelPdsAddress,
				submission.m_edmPixelPdsDataSize << 4, "EDM pixel-PDS"))
		{
			return false;
		}
		if (submission.m_backgroundBundle == 0 ||
			submission.m_specObjectFromBackgroundBuilder == 0 ||
			(submission.m_specObject[0] | submission.m_specObject[1] |
				submission.m_specObject[2]) == 0u)
		{
			SGXL_LOG_ERROR("sgxl::kick: colour kick requires real background-object "
				"PDS state words");
			return false;
		}
	}

	// --- stream plan sanity ---------------------------------------------------
	const StreamPlan plan = planStream(submission);
	if (plan.m_stateWords == 0)
	{
		SGXL_LOG_ERROR("sgxl::kick: empty stream plan");
		return false;
	}
	return true;
}

uint32_t runSelfChecks()
{
	uint32_t failures = 0;

	if (stateJobDataSizeUnits(0x240u) != 0x24u ||
		stateJobAttributeDwords(20u) != 5u ||
		stateJobAttributeDwords(17u) != 5u ||
		stateJobAttributeDwords(16u) != 4u)
	{
		failures++;
	}

	AddressMap addressMap;
	addressMap.reset();
	if (!addressMap.add(0x18000000u, 0x18000000u, 0x1000u, kAddressRangeMemblock) ||
		!addressMap.add(0x18001000u, 0x18001000u, 0x1000u, kAddressRangeMemblock) ||
		!addressMap.add(0x18002000u, 0x18002000u, 0x1000u, kAddressRangeMemblock) ||
		!addressMap.add(0x10000000u, 0x10000000u, 0x1000u, kAddressRangeMemblock) ||
		!addressMap.add(0x40001000u, 0x40001000u, 0x1000u, kAddressRangeMemblock) ||
		!addressMap.add(0x18003000u, 0x18003000u, 0x1000u, kAddressRangeMemblock))
	{
		failures++;
	}

	uint32_t stateWords[4] = { 0u, 0u, 0u, 0u };
	StateJobInput state;
	zeroBytes(&state, sizeof(state));
	state.m_pdsProgramDeviceAddress = 0x18000000u;
	state.m_pdsProgramDataSize = 0x240u;
	state.m_stateWordCount = 20u;
	state.m_stateWords = stateWords;
	state.m_partitions = 1u;

	PrimitiveInput primitives[2];
	zeroBytes(primitives, sizeof(primitives));
	for (uint32_t i = 0; i < 2; i++)
	{
		primitives[i].m_indexDataDeviceAddress = 0x40001000u;
		primitives[i].m_indexCount = 18u;
		primitives[i].m_indexSize16Bit = 1u;
		primitives[i].m_vertexPdsProgramDeviceAddress = 0x18001000u;
		primitives[i].m_vertexPdsProgramDataSize = 0x100u;
		primitives[i].m_vertexShaderPasInBytes = 0x40u;
	}

	Submission submission;
	zeroBytes(&submission, sizeof(submission));
	submission.m_state = &state;
	submission.m_primitives = primitives;
	submission.m_primitiveCount = 2u;
	submission.m_terminate = 1u;
	submission.m_terminatePdsProgramDeviceAddress = 0x18002000u;
	submission.m_terminatePdsProgramDataSize = 0x100u;
	submission.m_rtDataSetHandle = 0x1Cu;
	submission.m_width = 960u;
	submission.m_height = 544u;
	submission.m_colourEnabled = 1u;
	submission.m_firstKick = 1u;
	submission.m_edmPixelPdsAddress = 0x10000000u;
	submission.m_edmPixelPdsDataSize = 3u;
	submission.m_edmPixelPdsInfo = 0x4000u;
	submission.m_specObject[0] = 0x0900000Au;
	submission.m_specObject[1] = 0x08018000u;
	submission.m_specObject[2] = 0x11000007u;
	submission.m_backgroundPdsState[0] = 0x0900000Au;
	submission.m_backgroundPdsState[1] = 0x08018000u;
	submission.m_backgroundPdsState[2] = 0x11000007u;
	submission.m_specObjectFromBackgroundBuilder = 1u;
	submission.m_backgroundBundle = &state; // non-null opaque marker for the check
	submission.m_depthEnabled = 1u;
	submission.m_depthSurfaceAddress = 0x18003000u;
	// Display depth ZLS control for width 960: tiled/enabled base, S8D24 format, stride 960.
	submission.m_depthZlsControl = 0x013770EEu;

	if (!validateSubmission(addressMap, submission))
	{
		failures++;
	}

	const StreamPlan plan = planStream(submission);
	if (plan.m_totalWords != 2u + 12u + 2u + 1u || plan.m_drawCount != 2u)
	{
		failures++;
	}

	// Negative checks: each must be rejected.
	Submission invalid = submission;
	invalid.m_state = 0;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_state = &state;
	state.m_stateWords = 0;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	state.m_stateWords = stateWords;
	invalid = submission;
	invalid.m_colourEnabled = 0u;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_edmPixelPdsAddress = 0u;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_specObject[0] = invalid.m_specObject[1] = invalid.m_specObject[2] = 0u;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_terminate = 0u;
	invalid.m_terminatePdsProgramDeviceAddress = 0u;
	invalid.m_terminatePdsProgramDataSize = 0u;
	if (!validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	const GpuAddress savedIndexAddress = primitives[0].m_indexDataDeviceAddress;
	primitives[0].m_indexDataDeviceAddress = 0x50000000u;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	primitives[0].m_indexDataDeviceAddress = savedIndexAddress;
	invalid = submission;
	invalid.m_rtDataSetHandle = 0u;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_depthSurfaceAddress = 0u;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_depthSurfaceAddress = 0x50000000u;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_depthZlsControl = 0u;
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_depthZlsControl = 0x01377000u; // stride 32 px < 960
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_stencilSurfaceAddress = 0x18004000u; // unmapped
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}
	invalid = submission;
	invalid.m_stencilSurfaceAddress = 0x18003002u; // misaligned
	if (validateSubmission(addressMap, invalid))
	{
		failures++;
	}

	return failures;
}

} // namespace kick
} // namespace sgxl
