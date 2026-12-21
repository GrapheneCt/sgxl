#include "backend/memory.h"

#include "backend/driver.h"
#include "utils/dbg.h"

namespace sgxl
{

namespace
{

void zeroBytes(void *memory, uint32_t size)
{
	// Hot: FrameKickBundle (4.6 KB), BundleFrameInputPOD (1.6 KB) and draw records are zeroed
	// every frame/group. stdlib memset is NEON-optimised and handles the same unaligned/small
	// sizes.
	if (memory != 0 && size != 0u)
	{
		memset(memory, 0, size);
	}
}

bool isPowerOfTwo(uint32_t value)
{
	return value != 0 && (value & (value - 1u)) == 0;
}

} // namespace

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

uint32_t DeviceMemory::alignPowerOfTwo(uint32_t value, uint32_t alignment)
{
	if (alignment == 0)
	{
		return value;
	}

	return (value + alignment - 1u) & ~(alignment - 1u);
}

uint32_t DeviceMemory::nextPowerOfTwo(uint32_t value)
{
	if (value <= 1u)
	{
		return 1u;
	}

	uint32_t result = 1u;
	while (result < value)
	{
		result <<= 1;
	}

	return result;
}

MemBlockKind DeviceMemory::toMemBlockKind(mem::Type type)
{
	switch (type)
	{
		case mem::kTypeCdram: return kMemBlockCdram;
		case mem::kTypePhycont: return kMemBlockPhycontCached;
			case mem::kTypeRam:
		default: return kMemBlockMainCached;
	}
}

uint32_t DeviceMemory::getMemBlockGranularity(MemBlockKind kind)
{
	// Video memory blocks are 256 KiB granular; all LPDDR/phycont blocks 4 KiB
	// (docs/recon/07 section 4.1, libgxm Overview page 50).
	return kind == kMemBlockCdram ? kCdramMemBlockGranularity : kMainMemBlockGranularity;
}

uint32_t DeviceMemory::alignMemBlockSize(MemBlockKind kind, uint32_t size)
{
	return alignPowerOfTwo(size, getMemBlockGranularity(kind));
}

uint32_t DeviceMemory::alignMemBlockAlignment(MemBlockKind kind, uint32_t alignment)
{
	const uint32_t granularity = getMemBlockGranularity(kind);

	uint32_t rounded = alignment;
	if (rounded == 0)
	{
		return granularity;
	}

	if (!isPowerOfTwo(rounded))
	{
		rounded = nextPowerOfTwo(rounded);
	}

	if (rounded < granularity)
	{
		rounded = granularity;
	}

	return rounded;
}

uint32_t DeviceMemory::alignMemBlockSize(mem::Type type, uint32_t size)
{
	return alignMemBlockSize(toMemBlockKind(type), size);
}

uint32_t DeviceMemory::alignMemBlockAlignment(mem::Type type, uint32_t alignment)
{
	return alignMemBlockAlignment(toMemBlockKind(type), alignment);
}

uint32_t DeviceMemory::getHeapIndex(uint32_t heapId)
{
	return heapId & 0xffu;
}

// SGX heap ids on this console are the kernel-provided range base OR'd with the heap index
// (kernel SGXRegisterDevice heap table).
const uint32_t kSgxHeapIdBase = 0x07000000u;
const uint32_t kSgxHeapIdIndexMask = 0xFFu;

uint32_t DeviceMemory::getExpectedHeapId(uint32_t purpose)
{
	return kSgxHeapIdBase | (purpose & kSgxHeapIdIndexMask);
}

const char *DeviceMemory::getHeapName(uint32_t purpose)
{
	switch (purpose)
	{
		case kHeapGeneral: return "General";
		case kHeapTaData: return "TAData";
		case kHeapKernelCode: return "KernelCode";
		case kHeapKernelData: return "KernelData";
		case kHeapPixelShaderUsse: return "PixelShaderUSSE";
		case kHeapVertexShaderUsse: return "VertexShaderUSSE";
		case kHeapPdsPixelCode: return "PDSPixelCode";
		case kHeapPdsVertexCode: return "PDSVertexCode";
		case kHeapSyncInfo: return "SyncInfo";
		case kHeapShared3DParams: return "Shared3DParams";
		case kHeapPerContext3DParams: return "PerContext3DParams";
		case kHeapGeneralMapping: return "GeneralMapping";
		case kHeap2D: return "2D";
		case kHeapCgBuffer: return "CGBuffer";
		case kHeapTexture: return "Texture";
		case kHeapPsp2Reserved15: return "PSP2Reserved15";
		case kHeapPsp2Reserved16: return "PSP2Reserved16";
		case kHeapPsp2Reserved17: return "PSP2Reserved17";
		case kHeapFragmentUsseInternal: return "FragmentUSSEInternal";
		case kHeapVertexUsseInternal: return "VertexUSSEInternal";
		case kHeapPsp2Reserved20: return "PSP2Reserved20";
		case kHeapPerfMon: return "PerfMon";
		default: return "Unknown";
	}
}

// ---------------------------------------------------------------------------
// AddressMap - CPU <-> device virtual address translation
// ---------------------------------------------------------------------------

void AddressMap::reset()
{
	zeroBytes(m_ranges, sizeof(m_ranges));
	zeroBytes(m_slots, sizeof(m_slots));
	m_count = 0;
	m_quiet = 0;
}

AddressRange *AddressMap::findFreeRange()
{
	for (uint32_t i = 0; i < kg_maxRanges; i++)
	{
		if (m_ranges[i].m_valid == 0)
		{
			return &m_ranges[i];
		}
	}
	return 0;
}

bool AddressMap::overlaps(const AddressRange &candidate) const
{
	for (uint32_t slot = 0; slot < m_count; slot++)
	{
		const AddressRange &range = m_ranges[m_slots[slot]];
		// CPU-space and device-space overlap are both fatal: a pointer must translate
		// unambiguously in both directions.
		uint64_t cpuEnd = (uint64_t)range.m_cpuBase + range.m_size;
		uint64_t devEnd = (uint64_t)range.m_deviceBase + range.m_size;
		uint64_t candCpuEnd = (uint64_t)candidate.m_cpuBase + candidate.m_size;
		uint64_t candDevEnd = (uint64_t)candidate.m_deviceBase + candidate.m_size;
		bool cpuOverlap = candidate.m_cpuBase < cpuEnd && range.m_cpuBase < candCpuEnd;
		bool devOverlap = candidate.m_deviceBase < devEnd &&
			range.m_deviceBase < candDevEnd;
		if (cpuOverlap || devOverlap)
		{
			SGXL_UNUSED(cpuOverlap);
			SGXL_UNUSED(devOverlap);
			return true;
		}
	}
	return false;
}

bool AddressMap::add(uint32_t cpuBase, uint32_t deviceBase, uint32_t size, uint32_t kind)
{
	if (cpuBase == 0 || size == 0 || kind >= kAddressRangeCount)
	{
		if (m_quiet == 0)
		{
			SGXL_LOG_ERROR("sgxl::AddressMap: invalid range cpu=0x%08X dev=0x%08X "
				"size=%u", cpuBase, deviceBase, size);
		}
		return false;
	}
	AddressRange candidate;
	zeroBytes(&candidate, sizeof(candidate));
	candidate.m_cpuBase = cpuBase;
	candidate.m_deviceBase = deviceBase;
	candidate.m_size = size;
	candidate.m_kind = kind;
	candidate.m_valid = 1;
	if (overlaps(candidate))
	{
		if (m_quiet == 0)
		{
			SGXL_LOG_ERROR("sgxl::AddressMap: overlapping range cpu=0x%08X dev=0x%08X "
				"size=0x%08X kind=%u", cpuBase, deviceBase, size, kind);
		}
		return false;
	}
	AddressRange *slot = findFreeRange();
	if (slot == 0)
	{
		if (m_quiet == 0)
		{
			SGXL_LOG_ERROR("sgxl::AddressMap: range pool exhausted (%u)", kg_maxRanges);
		}
		return false;
	}
	*slot = candidate;
	m_slots[m_count] = (uint16_t)(slot - m_ranges);
	m_count++;
	return true;
}

bool AddressMap::removeByCpu(uint32_t cpuBase)
{
	for (uint32_t i = 0; i < kg_maxRanges; i++)
	{
		if (m_ranges[i].m_valid != 0 && m_ranges[i].m_cpuBase == cpuBase)
		{
			zeroBytes(&m_ranges[i], sizeof(m_ranges[i]));
			for (uint32_t slot = 0; slot < m_count; slot++)
			{
				if (m_slots[slot] == (uint16_t)i)
				{
					m_slots[slot] = m_slots[m_count - 1u];
					m_slots[m_count - 1u] = 0u;
					break;
				}
			}
			m_count--;
			return true;
		}
	}
	return false;
}

void AddressMap::removeByDevice(uint32_t deviceBase)
{
	for (uint32_t i = 0; i < kg_maxRanges; i++)
	{
		if (m_ranges[i].m_valid != 0 && m_ranges[i].m_deviceBase == deviceBase)
		{
			zeroBytes(&m_ranges[i], sizeof(m_ranges[i]));
			for (uint32_t slot = 0; slot < m_count; slot++)
			{
				if (m_slots[slot] == (uint16_t)i)
				{
					m_slots[slot] = m_slots[m_count - 1u];
					m_slots[m_count - 1u] = 0u;
					break;
				}
			}
			m_count--;
			return;
		}
	}
}

const AddressRange *AddressMap::findCpuRange(uint32_t cpuAddress) const
{
	for (uint32_t slot = 0; slot < m_count; slot++)
	{
		const AddressRange &range = m_ranges[m_slots[slot]];
		if (cpuAddress >= range.m_cpuBase &&
			(uint64_t)cpuAddress < (uint64_t)range.m_cpuBase + range.m_size)
		{
			return &range;
		}
	}
	return 0;
}

const AddressRange *AddressMap::findDeviceRange(uint32_t deviceAddress) const
{
	for (uint32_t slot = 0; slot < m_count; slot++)
	{
		const AddressRange &range = m_ranges[m_slots[slot]];
		if (deviceAddress >= range.m_deviceBase &&
			(uint64_t)deviceAddress < (uint64_t)range.m_deviceBase + range.m_size)
		{
			return &range;
		}
	}
	return 0;
}

uint32_t AddressMap::cpuToDeviceAddress(uint32_t cpuAddress) const
{
	const AddressRange *range = findCpuRange(cpuAddress);
	if (range == 0)
	{
		return 0;
	}
	return range->m_deviceBase + (cpuAddress - range->m_cpuBase);
}

uint32_t AddressMap::deviceToCpuAddress(uint32_t deviceAddress) const
{
	const AddressRange *range = findDeviceRange(deviceAddress);
	if (range == 0)
	{
		return 0;
	}
	return range->m_cpuBase + (deviceAddress - range->m_deviceBase);
}

bool AddressMap::containsCpu(uint32_t cpuAddress, uint32_t size) const
{
	if (size == 0)
	{
		size = 1;
	}
	const AddressRange *range = findCpuRange(cpuAddress);
	if (range == 0)
	{
		return false;
	}
	return (uint64_t)cpuAddress + size <= (uint64_t)range->m_cpuBase + range->m_size;
}

bool AddressMap::containsDevice(uint32_t deviceAddress, uint32_t size) const
{
	if (size == 0)
	{
		size = 1;
	}
	const AddressRange *range = findDeviceRange(deviceAddress);
	if (range == 0)
	{
		return false;
	}
	return (uint64_t)deviceAddress + size <=
		(uint64_t)range->m_deviceBase + range->m_size;
}

uint32_t AddressMap::getCount() const
{
	return m_count;
}

const AddressRange *AddressMap::getRange(uint32_t index) const
{
	uint32_t seen = 0;
	for (uint32_t i = 0; i < kg_maxRanges; i++)
	{
		if (m_ranges[i].m_valid != 0)
		{
			if (seen == index)
			{
				return &m_ranges[i];
			}
			seen++;
		}
	}
	return 0;
}

uint32_t AddressMap::runSelfChecks() const
{
	uint32_t failures = 0;
	AddressMap map;
	map.reset();
	// Expected-failure cases below must not spam the hardware log.
	map.m_quiet = 1;

	// identity-mapped surface block: cpu == dev
	if (!map.add(0x60000000u, 0x60000000u, 0x200000u, kAddressRangeMemblock))
	{
		failures++;
	}
	// device-memory block: distinct cpu/dev ranges (example values)
	if (!map.add(0x70026000u, 0x40001000u, 0x10000u, kAddressRangeDeviceMem))
	{
		failures++;
	}
	if (map.cpuToDeviceAddress(0x60000000u) != 0x60000000u ||
		map.cpuToDeviceAddress(0x60100000u) != 0x60100000u)
	{
		failures++;
	}
	if (map.cpuToDeviceAddress(0x70026000u) != 0x40001000u ||
		map.cpuToDeviceAddress(0x70026FFCu) != 0x40001FFCu)
	{
		failures++;
	}
	if (map.deviceToCpuAddress(0x40001000u) != 0x70026000u ||
		map.deviceToCpuAddress(0x40001FFCu) != 0x70026FFCu)
	{
		failures++;
	}
	// outside every range -> invalid (0)
	if (map.cpuToDeviceAddress(0x70036000u) != 0u ||
		map.deviceToCpuAddress(0x40011000u) != 0u)
	{
		failures++;
	}
	// range-containment checks catch partially mapped spans
	if (!map.containsDevice(0x40001000u, 0x10000u) ||
		map.containsDevice(0x40001000u, 0x10004u))
	{
		failures++;
	}
	// overlap in either address space must be rejected
	if (map.add(0x70026000u, 0x50000000u, 0x1000u, kAddressRangeDeviceMem) ||
		map.add(0x700FF000u, 0x40001000u, 0x1000u, kAddressRangeDeviceMem))
	{
		failures++;
	}
	if (!map.removeByCpu(0x70026000u) ||
		map.cpuToDeviceAddress(0x70026000u) != 0u || map.getCount() != 1u)
	{
		failures++;
	}
	if (!map.removeByCpu(0x60000000u) || map.getCount() != 0u)
	{
		failures++;
	}
	return failures;
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

bool DeviceMemory::initialize(const DeviceMemOps &ops, const DeviceHeapInfo *heaps,
	uint32_t heapCount)
{
	zeroBytes(this, sizeof(*this));

	SGXL_LOG_INFO("sgxl::DeviceMemory: initialize enter (heaps=%u, ops ctx=0x%08X)",
		heapCount, (uint32_t)(size_t)ops.m_context);
	m_ops = ops;
	if (m_ops.m_allocDeviceMem == 0 || m_ops.m_allocMemBlock == 0 ||
		m_ops.m_registerMemBlock == 0 || m_ops.m_mapMemory == 0)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: incomplete DeviceMemOps binding");
		return false;
	}

	if (heaps == 0 || heapCount == 0)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: empty heap table");
		return false;
	}

	if (heapCount > kHeapPurposeCount)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: %u heaps exceed the %u-slot table",
			heapCount, kHeapPurposeCount);
		heapCount = kHeapPurposeCount;
	}

	m_heapCount = heapCount;
	for (uint32_t i = 0; i < m_heapCount; i++)
	{
		const DeviceHeapInfo &source = heaps[i];
		const uint32_t index = getHeapIndex(source.m_heapId);
		if (index >= kHeapPurposeCount)
		{
			SGXL_LOG_ERROR("sgxl::DeviceMemory: heap id 0x%08X out of range",
				source.m_heapId);
			return false;
		}

		DeviceHeapInfo &target = m_heaps[index];
		if (target.m_present != 0)
		{
			SGXL_LOG_ERROR("sgxl::DeviceMemory: duplicate heap index %u", index);
			return false;
		}

		target = source;
		target.m_index = index;
		target.m_purpose = index;
		target.m_present = 1;

		if (index != kHeapGeneralMapping && index != kHeapCgBuffer)
		{
			const uint32_t expectedId = getExpectedHeapId(index);
			if (source.m_heapId != expectedId)
			{
				SGXL_LOG_WARN("sgxl::DeviceMemory: heap %u has id 0x%08X, expected 0x%08X",
					index, source.m_heapId, expectedId);
			}
		}
	}

	// The general and syncinfo heaps are required (docs/recon/06 section 1.4).
	if (m_heaps[kHeapGeneral].m_present == 0 || m_heaps[kHeapSyncInfo].m_present == 0)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: general/syncinfo heaps missing");
		return false;
	}

	m_state = 1;

#if defined(SGXL_DEBUG)
	SGXL_LOG_INFO("sgxl::DeviceMemory: heap table accepted (%u heaps), running self checks",
		m_heapCount);
	const uint32_t failures = runSelfChecks();
	if (failures != 0)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: self checks failed (%u)", failures);
		return false;
	}
	SGXL_LOG_INFO("sgxl::DeviceMemory: self checks passed");
#endif

	return true;
}

void DeviceMemory::terminate()
{
	if (m_state != 0)
	{
		if (m_liveDeviceMem != 0 || m_liveMemBlocks != 0 || m_liveSyncInfos != 0)
		{
			SGXL_LOG_WARN("sgxl::DeviceMemory: terminate with live records: "
				"devmem=%u memblocks=%u syncinfo=%u",
				m_liveDeviceMem, m_liveMemBlocks, m_liveSyncInfos);
		}
	}

	zeroBytes(this, sizeof(*this));
}

bool DeviceMemory::isInitialized() const
{
	return m_state != 0;
}

uint32_t DeviceMemory::getHeapCount() const
{
	return m_heapCount;
}

const DeviceHeapInfo *DeviceMemory::getHeapInfo(uint32_t purpose) const
{
	if (purpose >= kHeapPurposeCount || m_heaps[purpose].m_present == 0)
	{
		return 0;
	}

	return &m_heaps[purpose];
}

const DeviceHeapInfo *DeviceMemory::getHeapInfoByIndex(uint32_t index) const
{
	return getHeapInfo(index);
}

uint32_t DeviceMemory::hasHeap(uint32_t purpose) const
{
	return getHeapInfo(purpose) != 0 ? 1u : 0u;
}

// ---------------------------------------------------------------------------
// Device memory
// ---------------------------------------------------------------------------

DeviceMemAllocation *DeviceMemory::findFreeDeviceMem()
{
	for (uint32_t i = 0; i < kg_maxDeviceMemRecords; i++)
	{
		if (m_deviceMem[i].m_valid == 0)
		{
			return &m_deviceMem[i];
		}
	}

	return 0;
}

bool DeviceMemory::allocateDeviceMem(uint32_t purpose, uint32_t size, uint32_t alignment,
	uint32_t flags, DeviceMemAllocation *out)
{
	if (m_state == 0 || out == 0)
	{
		return false;
	}

	SGXL_LOG_INFO("sgxl::DeviceMemory: allocateDeviceMem purpose=%u (%s) size=%u "
		"align=%u flags=0x%08X", purpose, getHeapName(purpose), size, alignment, flags);
	const DeviceHeapInfo *heap = getHeapInfo(purpose);
	if (heap == 0)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: allocate from missing heap %u (%s) "
			"(present=0) heaps in table=%u", purpose, getHeapName(purpose),
			m_heapCount);
		return false;
	}
	SGXL_LOG_INFO("sgxl::DeviceMemory: heap purpose=%u id=0x%08X index=%u handle=0x%08X "
		"base=0x%08X size=0x%08X attribs=0x%08X", purpose, heap->m_heapId,
		heap->m_index, heap->m_handle, heap->m_devBase, heap->m_size,
		heap->m_attribs);

	DeviceMemAllocation *record = findFreeDeviceMem();
	if (record == 0)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: device-memory record pool exhausted");
		return false;
	}

	if (alignment == 0)
	{
		alignment = 4;
	}

	if (!isPowerOfTwo(alignment))
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: non-power-of-two alignment %u", alignment);
		return false;
	}

	// Hardware alignment requirements (docs/recon/07 section 4.1).
	if ((purpose == kHeapPixelShaderUsse || purpose == kHeapVertexShaderUsse ||
		 purpose == kHeapFragmentUsseInternal || purpose == kHeapVertexUsseInternal) &&
		alignment < kUsseProgramAlignment)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: USSE code alignment %u < %u",
			alignment, kUsseProgramAlignment);
		return false;
	}

	if ((purpose == kHeapPdsPixelCode || purpose == kHeapPdsVertexCode) &&
		alignment < kPdsCacheLineBytes)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: PDS code alignment %u < %u",
			alignment, kPdsCacheLineBytes);
		return false;
	}

	void *cpu = 0;
	GpuAddress gpu = kInvalidGpuAddress;
	uint32_t kernelMemHandle = 0;
	uint32_t memInfoHandle = 0;
	if (!m_ops.m_allocDeviceMem(m_ops.m_context, heap->m_handle, flags, size,
			alignment, 0, &cpu, &gpu, &kernelMemHandle, &memInfoHandle))
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: PVRSRVAllocDeviceMem failed heap=%s size=%u align=%u",
			getHeapName(purpose), size, alignment);
		return false;
	}

	zeroBytes(record, sizeof(*record));
	record->m_cpu = cpu;
	record->m_gpu = gpu;
	record->m_size = size;
	record->m_alignment = alignment;
	record->m_flags = flags;
	record->m_heapHandle = heap->m_handle;
	record->m_memInfoHandle = memInfoHandle;
	record->m_kernelMemHandle = kernelMemHandle;
	record->m_purpose = purpose;
	record->m_valid = 1;

	m_liveDeviceMem++;
	m_liveDeviceMemBytes += size;
	SGXL_LOG_INFO("sgxl::DeviceMemory: allocated purpose=%u cpu=0x%08X dev=0x%08X "
		"size=0x%08X kernel=0x%08X", purpose, (uint32_t)(size_t)cpu, gpu, size,
		kernelMemHandle);

	// Register the CPU<->device range so kick/stream code can translate safely. Any
	// allocation whose device address cannot be registered is rejected to keep the
	// translation table complete.
	if (!m_addressMap.add((uint32_t)(size_t)cpu, gpu, size, kAddressRangeDeviceMem))
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: address-map registration failed "
			"cpu=0x%08X dev=0x%08X size=%u", (uint32_t)(size_t)cpu, gpu, size);
		if (m_ops.m_freeDeviceMem != 0)
		{
			m_ops.m_freeDeviceMem(m_ops.m_context, record->m_memInfoHandle);
		}
		m_liveDeviceMem--;
		m_liveDeviceMemBytes -= size;
		zeroBytes(record, sizeof(*record));
		return false;
	}

	*out = *record;
	return true;
}

bool DeviceMemory::freeDeviceMem(DeviceMemAllocation &allocation)
{
	if (m_state == 0 || allocation.m_valid == 0)
	{
		return false;
	}

	DeviceMemAllocation *record = 0;
	for (uint32_t i = 0; i < kg_maxDeviceMemRecords; i++)
	{
		if (m_deviceMem[i].m_valid != 0 &&
			m_deviceMem[i].m_memInfoHandle == allocation.m_memInfoHandle)
		{
			record = &m_deviceMem[i];
			break;
		}
	}

	if (record == 0)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: free of unknown device memory handle=0x%08X "
			"cpu=0x%08X dev=0x%08X size=0x%X live=%u",
			allocation.m_memInfoHandle, (uint32_t)(size_t)allocation.m_cpu,
			allocation.m_gpu, allocation.m_size, m_liveDeviceMem);
		return false;
	}

	if (m_ops.m_freeDeviceMem != 0)
	{
		m_ops.m_freeDeviceMem(m_ops.m_context, record->m_memInfoHandle);
	}

	m_addressMap.removeByCpu((uint32_t)(size_t)record->m_cpu);
	m_liveDeviceMem--;
	m_liveDeviceMemBytes -= record->m_size;
	zeroBytes(record, sizeof(*record));
	zeroBytes(&allocation, sizeof(allocation));
	return true;
}

const DeviceMemAllocation *DeviceMemory::getDeviceMemRecord(uint32_t memInfoHandle) const
{
	for (uint32_t i = 0; i < kg_maxDeviceMemRecords; i++)
	{
		if (m_deviceMem[i].m_valid != 0 && m_deviceMem[i].m_memInfoHandle == memInfoHandle)
		{
			return &m_deviceMem[i];
		}
	}

	return 0;
}

// ---------------------------------------------------------------------------
// Memblocks
// ---------------------------------------------------------------------------

MemBlockAllocation *DeviceMemory::findFreeMemBlock()
{
	for (uint32_t i = 0; i < kg_maxMemblockRecords; i++)
	{
		if (m_memBlocks[i].m_valid == 0)
		{
			return &m_memBlocks[i];
		}
	}

	return 0;
}

bool DeviceMemory::allocateMemBlock(mem::Type type, const char *name, uint32_t size,
	uint32_t alignment, uint32_t mapFlags, uint32_t registerBlock,
	uint32_t unmapFromCpu, uint32_t mapToGpu, MemBlockAllocation *out)
{
	if (type == mem::kTypeUser)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: memblock requested from user heap type");
		return false;
	}

	return allocateMemBlock(toMemBlockKind(type), name, size, alignment, mapFlags,
		registerBlock, unmapFromCpu, mapToGpu, out);
}

bool DeviceMemory::allocateMemBlock(MemBlockKind kind, const char *name, uint32_t size,
	uint32_t alignment, uint32_t mapFlags, uint32_t registerBlock,
	uint32_t unmapFromCpu, uint32_t mapToGpu, MemBlockAllocation *out)
{
	if (m_state == 0 || out == 0 || size == 0 || kind >= kMemBlockKindCount)
	{
		return false;
	}

	MemBlockAllocation *record = findFreeMemBlock();
	if (record == 0)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: memblock record pool exhausted");
		return false;
	}

	const uint32_t roundedSize = alignMemBlockSize(kind, size);
	const uint32_t roundedAlignment = alignMemBlockAlignment(kind, alignment);

	void *cpu = 0;
	int32_t uid = -1;
	bool allocated = false;
	if (m_ops.m_allocMemBlockEx != 0)
	{
		allocated = m_ops.m_allocMemBlockEx(m_ops.m_context, (uint32_t)kind,
			name != 0 ? name : "sgxl_block", roundedSize, roundedAlignment, &cpu, &uid);
	}
	else if (m_ops.m_allocMemBlock != 0)
	{
		mem::Type legacyType = mem::kTypeRam;
		switch (kind)
		{
			case kMemBlockCdram: legacyType = mem::kTypeCdram; break;
			case kMemBlockPhycontCached:
			case kMemBlockPhycontUncached: legacyType = mem::kTypePhycont; break;
			case kMemBlockMainCached:
			case kMemBlockMainUncached:
			default:
				legacyType = mem::kTypeRam;
				break;
		}

		if (kind == kMemBlockMainUncached || kind == kMemBlockPhycontUncached)
		{
			SGXL_LOG_WARN("sgxl::DeviceMemory: no kind-aware memblock binding; "
				"uncached request %u falls back to cached block", (uint32_t)kind);
		}

		allocated = m_ops.m_allocMemBlock(m_ops.m_context, legacyType,
			name != 0 ? name : "sgxl_block", roundedSize, roundedAlignment, &cpu, &uid);
	}

	if (!allocated)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: sceKernelAllocMemBlock failed size=%u kind=%u",
			roundedSize, (uint32_t)kind);
		return false;
	}

	zeroBytes(record, sizeof(*record));
	record->m_type = (uint32_t)kind;
	record->m_granularity = getMemBlockGranularity(kind);
	record->m_cpu = cpu;
	record->m_gpu = kInvalidGpuAddress;
	record->m_size = roundedSize;
	record->m_requestedSize = size;
	record->m_requiredAlignment = roundedAlignment;
	record->m_mapFlags = mapFlags;
	record->m_uid = uid;
	record->m_unmapFromCpu = unmapFromCpu;
	record->m_valid = 1;

	if (registerBlock != 0)
	{
		if (!registerMemBlock(*record, unmapFromCpu))
		{
			m_ops.m_freeMemBlock(m_ops.m_context, uid);
			zeroBytes(record, sizeof(*record));
			return false;
		}
	}

	if (mapToGpu != 0)
	{
		if (!mapMemBlockToGpu(*record, mapFlags))
		{
			freeMemBlock(*record);
			return false;
		}
	}

	m_liveMemBlocks++;
	m_liveMemBlockBytes += roundedSize;
	*out = *record;
	return true;
}

bool DeviceMemory::registerMemBlock(MemBlockAllocation &block, uint32_t unmapFromCpu)
{
	if (m_state == 0 || block.m_valid == 0 || block.m_registered != 0)
	{
		return false;
	}

	if (m_ops.m_registerMemBlock == 0)
	{
		return false;
	}

	uint32_t procRef = 0;
	if (!m_ops.m_registerMemBlock(m_ops.m_context, block.m_uid, unmapFromCpu, &procRef))
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: register memblock uid=0x%08X failed",
			(uint32_t)block.m_uid);
		return false;
	}

	block.m_procRef = procRef;
	block.m_registered = 1;
	block.m_unmapFromCpu = unmapFromCpu;

	for (uint32_t i = 0; i < kg_maxMemblockRecords; i++)
	{
		if (m_memBlocks[i].m_valid != 0 && m_memBlocks[i].m_uid == block.m_uid)
		{
			m_memBlocks[i] = block;
			break;
		}
	}

	return true;
}

bool DeviceMemory::mapMemBlockToGpu(MemBlockAllocation &block, uint32_t flags)
{
	if (m_state == 0 || block.m_valid == 0 || block.m_mapped != 0 ||
		m_ops.m_mapMemory == 0)
	{
		return false;
	}

	if (!isAligned((uint32_t)(uintptr_t)block.m_cpu, kGpuMappingGranularity) ||
		!isAligned(block.m_size, kGpuMappingGranularity))
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: memblock 0x%08X/%u not 4 KiB aligned",
			(uint32_t)(uintptr_t)block.m_cpu, block.m_size);
		return false;
	}

	GpuAddress gpu = kInvalidGpuAddress;
	if (!m_ops.m_mapMemory(m_ops.m_context, block.m_cpu, block.m_size, flags, &gpu))
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: PVRSRVMapMemoryToGpu failed for uid=0x%08X",
			(uint32_t)block.m_uid);
		return false;
	}

	block.m_gpu = gpu;
	block.m_mapFlags = flags;
	block.m_mapped = 1;

	// Every GPU-visible memblock range must be translatable (identity map: dev == cpu;
	// driver-assigned VA: dev != cpu). Do not leave a mapped block unregistered.
	if (!m_addressMap.add((uint32_t)(size_t)block.m_cpu, gpu, block.m_size,
			kAddressRangeMemblock))
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: address-map registration failed for "
			"memblock uid=0x%08X cpu=0x%08X dev=0x%08X", (uint32_t)block.m_uid,
			(uint32_t)(size_t)block.m_cpu, gpu);
		if (m_ops.m_unmapMemory != 0)
		{
			m_ops.m_unmapMemory(m_ops.m_context, block.m_cpu);
		}
		block.m_gpu = kInvalidGpuAddress;
		block.m_mapped = 0;
		return false;
	}

	for (uint32_t i = 0; i < kg_maxMemblockRecords; i++)
	{
		if (m_memBlocks[i].m_valid != 0 && m_memBlocks[i].m_uid == block.m_uid)
		{
			m_memBlocks[i] = block;
			break;
		}
	}

	return true;
}

bool DeviceMemory::mapHostMemoryToGpu(void *cpuBase, uint32_t size, uint32_t flags,
	GpuAddress *outGpu)
{
	if (m_state == 0 || m_ops.m_mapMemory == 0 || cpuBase == 0 || size == 0 || outGpu == 0)
	{
		return false;
	}
	if (!isAligned((uint32_t)(uintptr_t)cpuBase, kGpuMappingGranularity) ||
		!isAligned(size, kGpuMappingGranularity))
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: host mapping 0x%08X/%u not 4 KiB aligned",
			(uint32_t)(uintptr_t)cpuBase, size);
		return false;
	}
	const uint32_t existing = m_addressMap.cpuToDeviceAddress((uint32_t)(uintptr_t)cpuBase);
	if (existing != 0u)
	{
		*outGpu = existing;
		return true;
	}
	GpuAddress gpu = kInvalidGpuAddress;
	if (!m_ops.m_mapMemory(m_ops.m_context, cpuBase, size, flags, &gpu) || gpu == 0u)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: PVRSRVMapMemoryToGpu failed for host 0x%08X/%u",
			(uint32_t)(uintptr_t)cpuBase, size);
		return false;
	}
	if (!m_addressMap.add((uint32_t)(uintptr_t)cpuBase, gpu, size, kAddressRangeMemblock))
	{
		if (m_ops.m_unmapMemory != 0)
		{
			m_ops.m_unmapMemory(m_ops.m_context, cpuBase);
		}
		SGXL_LOG_ERROR("sgxl::DeviceMemory: address-map registration failed for host "
			"0x%08X/0x%08X", (uint32_t)(uintptr_t)cpuBase, gpu);
		return false;
	}
	*outGpu = gpu;
	return true;
}

void DeviceMemory::unmapHostMemoryFromGpu(void *cpuBase)
{
	if (m_state == 0 || cpuBase == 0)
	{
		return;
	}
	if (m_addressMap.removeByCpu((uint32_t)(uintptr_t)cpuBase) && m_ops.m_unmapMemory != 0)
	{
		m_ops.m_unmapMemory(m_ops.m_context, cpuBase);
	}
}

bool DeviceMemory::unmapMemBlockFromGpu(MemBlockAllocation &block)
{
	if (block.m_valid == 0 || block.m_mapped == 0 || m_ops.m_unmapMemory == 0)
	{
		return false;
	}

	m_ops.m_unmapMemory(m_ops.m_context, block.m_cpu);
	m_addressMap.removeByCpu((uint32_t)(size_t)block.m_cpu);
	block.m_gpu = kInvalidGpuAddress;
	block.m_mapped = 0;
	return true;
}

bool DeviceMemory::freeMemBlock(MemBlockAllocation &block)
{
	if (m_state == 0 || block.m_valid == 0)
	{
		return false;
	}

	if (block.m_mapped != 0)
	{
		unmapMemBlockFromGpu(block);
	}

	if (block.m_registered != 0 && m_ops.m_unregisterMemBlock != 0)
	{
		m_ops.m_unregisterMemBlock(m_ops.m_context, block.m_uid);
	}

	m_ops.m_freeMemBlock(m_ops.m_context, block.m_uid);

	m_liveMemBlocks--;
	m_liveMemBlockBytes -= block.m_size;

	for (uint32_t i = 0; i < kg_maxMemblockRecords; i++)
	{
		if (m_memBlocks[i].m_valid != 0 && m_memBlocks[i].m_uid == block.m_uid)
		{
			zeroBytes(&m_memBlocks[i], sizeof(m_memBlocks[i]));
			break;
		}
	}

	zeroBytes(&block, sizeof(block));
	return true;
}

const MemBlockAllocation *DeviceMemory::getMemBlockRecord(int32_t uid) const
{
	for (uint32_t i = 0; i < kg_maxMemblockRecords; i++)
	{
		if (m_memBlocks[i].m_valid != 0 && m_memBlocks[i].m_uid == uid)
		{
			return &m_memBlocks[i];
		}
	}

	return 0;
}

// ---------------------------------------------------------------------------
// CPU <-> device address translation
// ---------------------------------------------------------------------------

const AddressMap &DeviceMemory::getAddressMap() const
{
	return m_addressMap;
}

uint32_t DeviceMemory::cpuToDeviceAddress(uint32_t cpuAddress) const
{
	return m_addressMap.cpuToDeviceAddress(cpuAddress);
}

uint32_t DeviceMemory::deviceToCpuAddress(uint32_t deviceAddress) const
{
	return m_addressMap.deviceToCpuAddress(deviceAddress);
}

bool DeviceMemory::validateDeviceRange(uint32_t deviceAddress, uint32_t size) const
{
	return m_addressMap.containsDevice(deviceAddress, size);
}

bool DeviceMemory::validateCpuRange(uint32_t cpuAddress, uint32_t size) const
{
	return m_addressMap.containsCpu(cpuAddress, size);
}

uint32_t DeviceMemory::getAddressRangeCount() const
{
	return m_addressMap.getCount();
}

const AddressRange *DeviceMemory::getAddressRange(uint32_t index) const
{
	return m_addressMap.getRange(index);
}

bool DeviceMemory::registerAddressRange(uint32_t cpuBase, uint32_t deviceBase, uint32_t size,
	uint32_t kind)
{
	return m_addressMap.add(cpuBase, deviceBase, size, kind);
}

void DeviceMemory::unregisterAddressRangeByCpu(uint32_t cpuBase)
{
	m_addressMap.removeByCpu(cpuBase);
}

// ---------------------------------------------------------------------------
// Sync info
// ---------------------------------------------------------------------------

SyncInfoAllocation *DeviceMemory::findFreeSyncInfo()
{
	for (uint32_t i = 0; i < kg_maxSyncInfoRecords; i++)
	{
		if (m_syncInfos[i].m_valid == 0)
		{
			return &m_syncInfos[i];
		}
	}

	return 0;
}

bool DeviceMemory::allocateSyncInfo(SyncInfoAllocation *out)
{
	if (m_state == 0 || out == 0 || m_ops.m_allocSyncInfo == 0)
	{
		return false;
	}

	SyncInfoAllocation *record = findFreeSyncInfo();
	if (record == 0)
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: syncinfo record pool exhausted");
		return false;
	}

	uint32_t handle = 0;
	uint32_t kernel = 0;
	if (!m_ops.m_allocSyncInfo(m_ops.m_context, &handle, &kernel))
	{
		SGXL_LOG_ERROR("sgxl::DeviceMemory: PVRSRVAllocSyncInfo failed");
		return false;
	}

	record->m_syncInfoHandle = handle;
	record->m_kernelSyncInfo = kernel;
	record->m_valid = 1;
	m_liveSyncInfos++;

	*out = *record;
	return true;
}

bool DeviceMemory::freeSyncInfo(SyncInfoAllocation &syncInfo)
{
	if (m_state == 0 || syncInfo.m_valid == 0)
	{
		return false;
	}

	for (uint32_t i = 0; i < kg_maxSyncInfoRecords; i++)
	{
		if (m_syncInfos[i].m_valid != 0 &&
			m_syncInfos[i].m_syncInfoHandle == syncInfo.m_syncInfoHandle)
		{
			if (m_ops.m_freeSyncInfo != 0)
			{
				m_ops.m_freeSyncInfo(m_ops.m_context, m_syncInfos[i].m_syncInfoHandle);
			}

			zeroBytes(&m_syncInfos[i], sizeof(m_syncInfos[i]));
			m_liveSyncInfos--;
			zeroBytes(&syncInfo, sizeof(syncInfo));
			return true;
		}
	}

	SGXL_LOG_ERROR("sgxl::DeviceMemory: free of unknown sync info 0x%08X",
		syncInfo.m_syncInfoHandle);
	return false;
}

uint32_t DeviceMemory::getLiveDeviceMemCount() const
{
	return m_liveDeviceMem;
}

uint32_t DeviceMemory::getLiveMemBlockCount() const
{
	return m_liveMemBlocks;
}

uint32_t DeviceMemory::getLiveSyncInfoCount() const
{
	return m_liveSyncInfos;
}

uint32_t DeviceMemory::getLiveDeviceMemBytes() const
{
	return m_liveDeviceMemBytes;
}

uint32_t DeviceMemory::getLiveMemBlockBytes() const
{
	return m_liveMemBlockBytes;
}

// ---------------------------------------------------------------------------
// Self checks (host-testable: no hardware calls)
// ---------------------------------------------------------------------------

uint32_t DeviceMemory::runSelfChecks()
{
#if defined(SGXL_DEBUG)
	// Re-entrancy guard: the self checks below create a temporary DeviceMemory and call
	// initialize() on it, which in Debug calls runSelfChecks() again. Without this guard
	// that recurses until the thread stack overflows. Only the outermost call runs the checks.
	static uint32_t s_selfCheckDepth = 0;
	if (s_selfCheckDepth != 0)
	{
		return 0;
	}
	s_selfCheckDepth++;
	SGXL_LOG_DEBUG("sgxl::DeviceMemory: self checks start");

	uint32_t failures = 0;

	// 256 KiB video-memory granularity, 4 KiB main-memory granularity (recon 07 4.1).
	struct Check
	{
		static uint32_t run()
		{
			uint32_t local = 0;

			if (alignMemBlockSize(kMemBlockCdram, 1) != kCdramMemBlockGranularity)
			{
				local++;
			}

			if (alignMemBlockSize(kMemBlockCdram, kCdramMemBlockGranularity + 1) !=
				(2u * kCdramMemBlockGranularity))
			{
				local++;
			}

			if (alignMemBlockSize(kMemBlockMainUncached, 1) != kMainMemBlockGranularity)
			{
				local++;
			}

			if (alignMemBlockSize(kMemBlockPhycontCached, 5000) != 8192)
			{
				local++;
			}

			if (alignMemBlockAlignment(kMemBlockCdram, 16) != kCdramMemBlockGranularity)
			{
				local++;
			}

			if (alignMemBlockAlignment(kMemBlockMainCached, 0) != kMainMemBlockGranularity)
			{
				local++;
			}

			if (alignPowerOfTwo(17, 16) != 32)
			{
				local++;
			}

			if (nextPowerOfTwo(48) != 64 || nextPowerOfTwo(1) != 1)
			{
				local++;
			}

			if (getHeapIndex(0x07000012) != 18 || getExpectedHeapId(18) != 0x07000012)
			{
				local++;
			}

			if (kMapFlagsIdentity != 0x103u || toMemBlockKind(mem::kTypeCdram) !=
				kMemBlockCdram || getMemBlockGranularity(kMemBlockMainUncached) !=
				kMainMemBlockGranularity)
			{
				local++;
			}

			for (uint32_t i = 0; i < kHeapPurposeCount; i++)
			{
				if (getHeapName(i) == 0)
				{
					local++;
				}
			}

			return local;
		}
	};

	failures += Check::run();

	// Fake firmware bindings: exercise record accounting without hardware.
	struct FakeState
	{
		int32_t m_nextUid;
		uint32_t m_nextHandle;
	};

	FakeState state;
	zeroBytes(&state, sizeof(state));
	state.m_nextUid = 1;
	state.m_nextHandle = 0x1000;

	struct Fake
	{
		static bool allocMemBlock(void *context, mem::Type, const char *, uint32_t,
			uint32_t, void **cpuBase, int32_t *uid)
		{
			FakeState *s = (FakeState *)context;
			*cpuBase = (void *)0x81000000u;
			*uid = s->m_nextUid++;
			return true;
		}

		static void freeMemBlock(void *, int32_t) {}
		static bool registerMemBlock(void *context, int32_t, uint32_t, uint32_t *procRef)
		{
			*procRef = ((FakeState *)context)->m_nextHandle++;
			return true;
		}
		static void unregisterMemBlock(void *, int32_t) {}
		static bool mapMemory(void *context, void *, uint32_t, uint32_t, GpuAddress *gpu)
		{
			*gpu = ((FakeState *)context)->m_nextHandle++;
			return true;
		}
		static void unmapMemory(void *, void *) {}
		static bool allocDeviceMem(void *context, uint32_t, uint32_t, uint32_t size,
			uint32_t, uint32_t, void **cpu, GpuAddress *gpu, uint32_t *kernel,
			uint32_t *memInfo)
		{
			FakeState *s = (FakeState *)context;
			*cpu = (void *)0x40000000u;
			*gpu = 0x40000000u;
			*kernel = s->m_nextHandle++;
			*memInfo = s->m_nextHandle++;
			return size != 0;
		}
		static void freeDeviceMem(void *, uint32_t) {}
		static bool allocSyncInfo(void *context, uint32_t *handle, uint32_t *kernel)
		{
			FakeState *s = (FakeState *)context;
			*handle = s->m_nextHandle++;
			*kernel = s->m_nextHandle++;
			return true;
		}
		static void freeSyncInfo(void *, uint32_t) {}
	};

	DeviceMemOps ops;
	zeroBytes(&ops, sizeof(ops));
	ops.m_context = &state;
	ops.m_allocMemBlock = &Fake::allocMemBlock;
	ops.m_freeMemBlock = &Fake::freeMemBlock;
	ops.m_registerMemBlock = &Fake::registerMemBlock;
	ops.m_unregisterMemBlock = &Fake::unregisterMemBlock;
	ops.m_mapMemory = &Fake::mapMemory;
	ops.m_unmapMemory = &Fake::unmapMemory;
	ops.m_allocDeviceMem = &Fake::allocDeviceMem;
	ops.m_freeDeviceMem = &Fake::freeDeviceMem;
	ops.m_allocSyncInfo = &Fake::allocSyncInfo;
	ops.m_freeSyncInfo = &Fake::freeSyncInfo;

	DeviceHeapInfo heaps[3];
	zeroBytes(heaps, sizeof(heaps));
	heaps[0].m_heapId = getExpectedHeapId(kHeapGeneral);
	heaps[0].m_handle = 0x10;
	heaps[0].m_present = 1;
	heaps[1].m_heapId = getExpectedHeapId(kHeapSyncInfo);
	heaps[1].m_handle = 0x11;
	heaps[1].m_present = 1;
	// Required for the USSE 16-byte alignment rejection check below.
	heaps[2].m_heapId = getExpectedHeapId(kHeapVertexShaderUsse);
	heaps[2].m_handle = 0x12;
	heaps[2].m_present = 1;

	DeviceMemory memory;
	if (!memory.initialize(ops, heaps, 3))
	{
		failures++;
	}
	else
	{
		DeviceMemAllocation dev;
		if (!memory.allocateDeviceMem(kHeapGeneral, 4096, 4, kAttribGeneralReadWrite, &dev))
		{
			failures++;
		}
		else if (memory.getLiveDeviceMemCount() != 1 || memory.getLiveDeviceMemBytes() != 4096)
		{
			failures++;
			memory.freeDeviceMem(dev);
		}
		else
		{
			memory.freeDeviceMem(dev);
			if (memory.getLiveDeviceMemCount() != 0 || memory.getLiveDeviceMemBytes() != 0)
			{
				failures++;
			}
		}

		// USSE alignment rule: 4-byte aligned code allocation must be rejected by the
		// alignment validator (the heap used here is a USSE heap on purpose).
		if (memory.allocateDeviceMem(kHeapVertexShaderUsse, 4096, 4, kAttribCode, &dev))
		{
			failures++;
			memory.freeDeviceMem(dev);
		}

		MemBlockAllocation block;
		if (!memory.allocateMemBlock(kMemBlockCdram, "selfcheck", 1, 0,
				kMapFlagsIdentity, 1, 1, 1, &block))
		{
			failures++;
		}
		else
		{
			if (block.m_size != kCdramMemBlockGranularity || block.m_registered == 0 ||
				block.m_mapped == 0 || block.m_gpu == kInvalidGpuAddress)
			{
				failures++;
			}

			memory.freeMemBlock(block);
			if (memory.getLiveMemBlockCount() != 0)
			{
				failures++;
			}
		}

		SyncInfoAllocation syncInfo;
		if (!memory.allocateSyncInfo(&syncInfo))
		{
			failures++;
		}
		else
		{
			memory.freeSyncInfo(syncInfo);
			if (memory.getLiveSyncInfoCount() != 0)
			{
				failures++;
			}
		}

		// CPU <-> device address translation table. Use a fresh local registry: the
		// self-check must not touch/pollute a live AddressMap.
		{
			AddressMap addressCheck;
			addressCheck.reset();
			failures += addressCheck.runSelfChecks();
		}
		if (memory.getAddressRangeCount() != 0)
		{
			failures++; // allocator hooks must have retired every range
		}

		memory.terminate();
	}

	s_selfCheckDepth--;
	SGXL_LOG_DEBUG("sgxl::DeviceMemory: self checks done (%u failures)", failures);
	return failures;
#else
	return 0;
#endif
}

// ---------------------------------------------------------------------------
// MemoryPool
// ---------------------------------------------------------------------------

bool MemoryPool::initialize(DeviceMemory &memory, uint32_t heapPurpose, uint32_t flags,
	const Config &config, uint32_t procRef)
{
	SGXL_UNUSED(procRef);

	zeroBytes(this, sizeof(*this));
	m_memory = &memory;

	uint32_t alignment = config.m_alignment;
	if (alignment == 0)
	{
		alignment = 4;
	}

	if (!memory.allocateDeviceMem(heapPurpose, config.m_size, alignment, flags,
			&m_allocation))
	{
		SGXL_LOG_ERROR("sgxl::MemoryPool: failed to allocate %u bytes (%s)",
			config.m_size, config.m_name != 0 ? config.m_name : "sgxl_pool");
		return false;
	}

	m_cpuBase = (uint8_t *)m_allocation.m_cpu;
	m_gpuBase = m_allocation.m_gpu;
	m_size = config.m_size;
	m_usedBytes = 0;
	m_state = 1;
	return true;
}

bool MemoryPool::initialize(Driver &driver, mem::Type type, const Config &config)
{
	SGXL_UNUSED(driver);
	SGXL_UNUSED(type);
	SGXL_UNUSED(config);
	zeroBytes(this, sizeof(*this));
	SGXL_LOG_WARN("sgxl::MemoryPool: legacy initialize path needs the WP1 driver binding");
	return false;
}

void MemoryPool::terminate()
{
	if (m_state != 0 && m_memory != 0)
	{
		m_memory->freeDeviceMem(m_allocation);
	}

	zeroBytes(this, sizeof(*this));
}

bool MemoryPool::isInitialized() const
{
	return m_state != 0;
}

void *MemoryPool::getCpuBase() const
{
	return m_cpuBase;
}

GpuAddress MemoryPool::getGpuBase() const
{
	return m_gpuBase;
}

uint32_t MemoryPool::getSize() const
{
	return m_size;
}

uint32_t MemoryPool::getUsedBytes() const
{
	return m_usedBytes;
}

void *MemoryPool::allocate(uint32_t size, uint32_t alignment)
{
	if (m_state == 0 || size == 0)
	{
		return 0;
	}

	if (alignment == 0)
	{
		alignment = 4;
	}

	const uint32_t offset = DeviceMemory::alignPowerOfTwo(m_usedBytes, alignment);
	if (offset > m_size || size > m_size - offset)
	{
		SGXL_LOG_ERROR("sgxl::MemoryPool: out of pool space (used=%u size=%u request=%u)",
			m_usedBytes, m_size, size);
		return 0;
	}

	void *result = m_cpuBase + offset;
	m_usedBytes = offset + size;
	return result;
}

void MemoryPool::deallocate(void *pointer)
{
	// Bump allocator: individual frees are not supported; reset() rewinds the pool.
	SGXL_UNUSED(pointer);
}

void MemoryPool::reset()
{
	m_usedBytes = 0;
}

} // namespace sgxl
