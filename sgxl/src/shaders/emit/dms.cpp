#include "shaders/emit/dms.h"

namespace sgxl {
namespace emit {

namespace {

// Retail SGX543 USSE attribute-register count from the driver client info
// (SGX_DEV_DATA[NUM_USE_ATTRIBUTE_REGS] = 0x8C0 = 2240). This also makes the PVR
// background DMS word decode as 0x08018000.
const uint32_t kDefaultUsseRegisterCount = 2240u;
const uint32_t kPdsChunkSize = 32u; // EURASIA_PDS_CHUNK_SIZE
const uint32_t kAttributeRegisters = 0x7eu; // the register window the reference subtracts

} // namespace

bool dmsVertexInfo(uint32_t primaryRegisters, uint32_t secondaryRegisters,
	uint32_t tempRegisters, uint32_t outputRegisterCount, bool phased,
	uint32_t usseRegisterCount, VertexDmsInfo *outInfo)
{
	if (outInfo == 0 || outputRegisterCount == 0u)
	{
		return false;
	}
	if (usseRegisterCount == 0u)
	{
		usseRegisterCount = kDefaultUsseRegisterCount;
	}

	// dms.c:16-53 (gxmDmsVertexInfo).
	uint32_t maxInstancesPerTask;
	uint32_t taskWords;
	const uint32_t regs = primaryRegisters + 3u + ((tempRegisters + 1u) & ~1u);
	uint32_t paRequired = regs & ~3u;
	if (paRequired == 0u)
	{
		maxInstancesPerTask = 8u;
		taskWords = 0u;
	}
	else
	{
		const uint32_t secondaryChunks = (secondaryRegisters + 0x1fu) & ~0x1fu;
		if (usseRegisterCount <= kAttributeRegisters + secondaryChunks)
		{
			return false;
		}
		const uint32_t paAvailableInSubdiv =
			(usseRegisterCount - kAttributeRegisters - secondaryChunks) / 3u;
		if (paAvailableInSubdiv == 0u || paRequired > paAvailableInSubdiv)
		{
			return false;
		}
		if (phased && (regs & 0x1cu) == 0u && paRequired + 4u <= paAvailableInSubdiv)
		{
			paRequired += 4u;
		}
		taskWords = paRequired << 7;
		maxInstancesPerTask = paAvailableInSubdiv / paRequired;
		if (maxInstancesPerTask > 7u)
		{
			maxInstancesPerTask = 8u;
		}
	}

	const uint32_t outputs = (outputRegisterCount + 3u) & ~3u;
	uint32_t maxVerticesPerPartition = 0x80u / outputs;
	if (maxVerticesPerPartition > 15u)
	{
		maxVerticesPerPartition = 16u;
	}
	if (maxInstancesPerTask <= maxVerticesPerPartition)
	{
		maxVerticesPerPartition = maxInstancesPerTask;
	}
	uint32_t perBuffer = maxVerticesPerPartition;
	if (perBuffer > 3u)
	{
		perBuffer = 4u;
	}
	if (maxInstancesPerTask == 0u || maxVerticesPerPartition == 0u || perBuffer == 0u)
	{
		return false;
	}
	outInfo->m_word = taskWords | (outputs << 23) | ((perBuffer - 1u) << 23);
	outInfo->m_maxInputInstancesPerTask = maxInstancesPerTask;
	outInfo->m_maxVerticesPerPartition = maxVerticesPerPartition;
	return true;
}

bool dmsVertexWord(uint32_t primaryRegisters, uint32_t secondaryRegisters,
	uint32_t tempRegisters, uint32_t outputRegisterCount, bool phased,
	uint32_t usseRegisterCount, uint32_t *outWord)
{
	if (outWord == 0)
	{
		return false;
	}
	VertexDmsInfo info;
	info.m_maxInputInstancesPerTask = 0u;
	info.m_maxVerticesPerPartition = 0u;
	info.m_word = 0u;
	if (!dmsVertexInfo(primaryRegisters, secondaryRegisters, tempRegisters,
		outputRegisterCount, phased, usseRegisterCount, &info))
	{
		return false;
	}
	*outWord = info.m_word;
	return true;
}

bool dmsFragmentWord(uint32_t primaryRegisters, uint32_t secondaryRegisters,
	uint32_t tempRegisters, bool phased, uint32_t usseRegisterCount, uint32_t *outWord)
{
	if (outWord == 0)
	{
		return false;
	}
	if (usseRegisterCount == 0u)
	{
		usseRegisterCount = kDefaultUsseRegisterCount;
	}

	// dms.c:55-104 (gxmDmsFragmentInfo).
	const uint32_t regs = tempRegisters + 3u + primaryRegisters;
	uint32_t pixelSize = regs & ~3u;
	if (pixelSize > 31u * 4u)
	{
		return false;
	}
	uint32_t paRegRequired = pixelSize * 4u;
	const uint32_t secondary = (secondaryRegisters + 0x1fu) >> 5;
	uint32_t size;
	uint32_t tasks;
	if (paRegRequired == 0u)
	{
		size = 0x18000u;
		tasks = 0u;
	}
	else
	{
		if ((usseRegisterCount >> 5) <= secondary + 2u)
		{
			return false;
		}
		const uint32_t available = (usseRegisterCount >> 5) - secondary;
		const uint32_t paRegionSizeInChunks = (available - 2u) / 3u;
		if (paRegionSizeInChunks == 0u)
		{
			return false;
		}
		if (phased && (regs & 0x1cu) == 0u && pixelSize + 4u < 0x7du
			&& paRegRequired + 0x10u <= paRegionSizeInChunks * kPdsChunkSize)
		{
			pixelSize += 4u;
			paRegRequired += 0x10u;
		}
		const uint32_t limit = ((available - 4u) >> 2) * 32u;
		tasks = (paRegionSizeInChunks * kPdsChunkSize) / paRegRequired;
		if (tasks > 3u)
		{
			tasks = 4u;
		}
		const uint32_t maxUsseTaskSizeInChunks = (paRegRequired * tasks + 0x1fu) >> 5;
		if (available < 4u + (maxUsseTaskSizeInChunks - 1u) * 2u)
		{
			return false;
		}
		const uint32_t maxUsseTaskChunksAvailable =
			available - 4u - (maxUsseTaskSizeInChunks - 1u) * 2u;
		if (limit < paRegRequired)
		{
			if (tasks == 0u)
			{
				return false;
			}
			size = (tasks - 1u) << 15;
			tasks = ((tasks & 0x3fffffffu) != 0u) ? (1u << 22) : 0u;
		}
		else
		{
			const uint32_t perLine = maxUsseTaskChunksAvailable / maxUsseTaskSizeInChunks;
			uint32_t count = limit / paRegRequired;
			if (count > 15u)
			{
				count = 16u;
			}
			if (tasks << 2 <= count)
			{
				count = tasks << 2;
			}
			const uint32_t extra = ((maxUsseTaskChunksAvailable
				- maxUsseTaskSizeInChunks * perLine) * 32u) / paRegRequired;
			size = (tasks - 1u) << 15;
			if (tasks * perLine + extra <= count)
			{
				count = tasks * perLine + extra;
			}
			tasks = (count & 0xfu) << 22;
		}
	}
	*outWord = tasks | size | (secondary << 17) | ((pixelSize >> 2) << 27);
	return true;
}

} // namespace emit
} // namespace sgxl
