#ifndef SGXL_BACKEND_MEMORY_H
#define SGXL_BACKEND_MEMORY_H

#include <string.h>

#include "utils/common_types.h"
#include "utils/mem.h"

// sgxl::DeviceMemory - device-memory and memblock bookkeeping for the SGX backend.
//
// The layer owns no SDK types: every firmware call goes through DeviceMemOps, a small
// function-pointer table bound by sgxl::Driver. That keeps the allocator, the alignment
// rules and the leak accounting host-testable and lets Driver bind the real PVRSRV calls
// without touching this logic.
//
// Sources of truth:
//  - docs/recon/06 sections 1.4, 2, 4.2-4.3, 5.1 (minimal driver blueprint)
//  - docs/recon/07 sections 2.1, 4.1, 4.2 (GPU hardware guide, official alignments)
//  - docs/recon/08 (hardware heap enumeration: 20 client heaps)
//
// Heap table (vita_re kernel SGXRegisterDevice): 22 kernel slots, 20 exported to clients;
// heap id = 0x07000000 | index. The purpose mapping below is the DDK heap naming
// (sgxapi_km.h) extended with the four PSP2-only heaps that GXM leaves unused.

namespace sgxl {

class Driver;

// Heap purposes, indexed by the low 8 bits of PVRSRV_HEAP_INFO::ui32HeapID.
enum HeapPurpose : uint32_t
{
	kHeapGeneral = 0,             // SGX_GENERAL_HEAP_ID: vertex/index/VDM/stream buffers
	kHeapTaData = 1,              // SGX_TADATA_HEAP_ID: kernel-only
	kHeapKernelCode = 2,          // SGX_KERNEL_CODE_HEAP_ID: kernel-only
	kHeapKernelData = 3,          // SGX_KERNEL_DATA_HEAP_ID: kernel-only
	kHeapPixelShaderUsse = 4,     // SGX_PIXELSHADER_HEAP_ID: fragment USSE code
	kHeapVertexShaderUsse = 5,    // SGX_VERTEXSHADER_HEAP_ID: vertex USSE code
	kHeapPdsPixelCode = 6,        // SGX_PDSPIXEL_CODEDATA_HEAP_ID: fragment PDS code
	kHeapPdsVertexCode = 7,       // SGX_PDSVERTEX_CODEDATA_HEAP_ID: vertex PDS code
	kHeapSyncInfo = 8,            // SGX_SYNCINFO_HEAP_ID: sync slots / notifications
	kHeapShared3DParams = 9,      // SGX_SHARED_3DPARAMETERS_HEAP_ID (unused on PSP2)
	kHeapPerContext3DParams = 10, // SGX_PERCONTEXT_3DPARAMETERS_HEAP_ID (unused on PSP2)
	kHeapGeneralMapping = 11,     // SGX_GENERAL_MAPPING_HEAP_ID (absent on PSP2)
	kHeap2D = 12,                 // SGX_2D_HEAP_ID: 2D hardware
	kHeapCgBuffer = 13,           // SGX_CGBUFFER_HEAP_ID (absent on PSP2)
	kHeapTexture = 14,            // SGX_VPB_TILED/TEXTURE heap: 2 GiB alias window at 0x80000000
	kHeapPsp2Reserved15 = 15,     // PSP2-only, 128 MiB @0x60000000 (purpose unknown)
	kHeapPsp2Reserved16 = 16,     // PSP2-only, 64 MiB @0x24000000, GC-MMU attribute
	kHeapPsp2Reserved17 = 17,     // PSP2-only, 64 MiB @0x2C000000, GPU-pageable
	kHeapFragmentUsseInternal = 18, // USE code base 9; GXM's internal fragment USSE heap
	kHeapVertexUsseInternal = 19,   // USE code base 8; GXM's internal vertex USSE heap
	kHeapPsp2Reserved20 = 20,     // PSP2-only, 384 MiB @0x68000000 (purpose unknown)
	kHeapPerfMon = 21,            // PSP2-only, 8 KiB, kernel perfmon block
	kHeapPurposeCount = 22
};

// Host-side mirror of one PVRSRV_HEAP_INFO entry plus the purpose mapping.
struct DeviceHeapInfo
{
	uint32_t m_heapId;       // PVRSRV_HEAP_INFO.ui32HeapID (0x07000000 | index)
	uint32_t m_index;        // low 8 bits
	uint32_t m_handle;       // PVRSRV_HEAP_INFO.hDevMemHeap (opaque client handle)
	GpuAddress m_devBase;    // PVRSRV_HEAP_INFO.sDevVAddrBase
	uint32_t m_size;         // PVRSRV_HEAP_INFO.ui32HeapByteSize
	uint32_t m_attribs;      // PVRSRV_HEAP_INFO.ui32Attribs
	uint32_t m_tileStride;   // PVRSRV_HEAP_INFO.ui32XTileStride
	uint32_t m_present;      // 1 when the heap was enumerated
	uint32_t m_purpose;      // HeapPurpose
};

// OS memblock classes. Kept separate from sgxl::mem::Type because the backend needs the
// cached/uncached distinction for the GPU-visible blocks (docs/recon/09):
//  - display/user surfaces: CDRAM, mapped to the GPU (identity mapping, see below),
//  - render-target driver memory: uncached LPDDR (libgxm Reference page 74/232),
//  - parameter buffer / USSE-adjacent blocks: CDRAM.
// The driver integration maps these to SceKernel memblock types.
enum MemBlockKind : uint32_t
{
	kMemBlockCdram = 0,             // SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW
	kMemBlockMainCached = 1,        // SCE_KERNEL_MEMBLOCK_TYPE_USER_RW
	kMemBlockMainUncached = 2,      // SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE (NC_RW)
	kMemBlockPhycontCached = 3,     // SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW
	kMemBlockPhycontUncached = 4,   // SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW
	kMemBlockKindCount
};

// A device-memory allocation from one of the SGX heaps (PVRSRVAllocDeviceMem).
struct DeviceMemAllocation
{
	void *m_cpu;
	GpuAddress m_gpu;
	uint32_t m_size;
	uint32_t m_alignment;
	uint32_t m_flags;          // PVRSRV_MEM_* attributes
	uint32_t m_heapHandle;     // hDevMemHeap the record came from
	uint32_t m_memInfoHandle;  // opaque record handle for freeDeviceMem
	uint32_t m_kernelMemHandle;// PVRSRV_CLIENT_MEM_INFO.hKernelMemInfo (status updates)
	uint32_t m_purpose;
	uint32_t m_valid;
};

// An OS memblock registered with the GPU driver (driver mem, CDRAM parameter buffer,
// display surfaces, RT driver memory).
struct MemBlockAllocation
{
	uint32_t m_type;          // MemBlockKind
	uint32_t m_granularity;
	void *m_cpu;
	GpuAddress m_gpu;
	uint32_t m_size;
	uint32_t m_requestedSize;
	uint32_t m_requiredAlignment;
	uint32_t m_mapFlags;
	int32_t m_uid;
	uint32_t m_procRef;      // PVRSRVMapMemoryToGpuByUID result (a.k.a. register memblock)
	uint32_t m_registered;
	uint32_t m_mapped;
	uint32_t m_unmapFromCpu;
	uint32_t m_valid;
};

// Opaque sync-info object (PVRSRV_CLIENT_SYNC_INFO is a 4-byte kernel SID on PSP2).
struct SyncInfoAllocation
{
	uint32_t m_syncInfoHandle;
	uint32_t m_kernelSyncInfo;
	uint32_t m_valid;
};

// Firmware bindings. All functions return false/0 on error; the layer reports through
// SGXL_LOG_ERROR and stays consistent (records are only committed on success).
struct DeviceMemOps
{
	void *m_context;

	// Legacy binding: SGX mem::Type -> SceKernel memblock type. A driver may bind only
	// this; uncached-LPDDR blocks (render-target driver memory) then fall back to a cached
	// main-memory block with a warning.
	bool (*m_allocMemBlock)(void *context, mem::Type type, const char *name,
		uint32_t size, uint32_t alignment, void **cpuBase, int32_t *uid);
	// Preferred binding: MemBlockKind -> SceKernel memblock type (Cdram, MainCached,
	// MainUncached, PhycontCached, PhycontUncached). Bind this to satisfy docs/recon/09
	// (RT driver memory = USER_RW_UNCACHE).
	bool (*m_allocMemBlockEx)(void *context, uint32_t blockKind, const char *name,
		uint32_t size, uint32_t alignment, void **cpuBase, int32_t *uid);
	void (*m_freeMemBlock)(void *context, int32_t uid);

	// PVRSRVMapMemoryToGpuByUID / PVRSRVUnmapMemoryFromGpuByUID (docs/recon/06 section 0.3).
	bool (*m_registerMemBlock)(void *context, int32_t uid, uint32_t unmapFromCpu,
		uint32_t *procRef);
	void (*m_unregisterMemBlock)(void *context, int32_t uid);

	// PVRSRVMapMemoryToGpu / PVRSRVUnmapMemoryFromGpu on a CPU memblock address.
	bool (*m_mapMemory)(void *context, void *cpuBase, uint32_t size, uint32_t flags,
		GpuAddress *gpuAddr);
	void (*m_unmapMemory)(void *context, void *cpuBase);

	// PVRSRVAllocDeviceMem / PVRSRVFreeDeviceMem (PSP2 overload with the per-proc ref).
	bool (*m_allocDeviceMem)(void *context, uint32_t heapHandle, uint32_t flags,
		uint32_t size, uint32_t alignment, uint32_t procRef, void **cpuAddr,
		GpuAddress *gpuAddr, uint32_t *kernelMemHandle, uint32_t *memInfoHandle);
	void (*m_freeDeviceMem)(void *context, uint32_t memInfoHandle);

	// PVRSRVAllocSyncInfo / PVRSRVFreeSyncInfo.
	bool (*m_allocSyncInfo)(void *context, uint32_t *syncInfoHandle,
		uint32_t *kernelSyncInfo);
	void (*m_freeSyncInfo)(void *context, uint32_t syncInfoHandle);
};

// Device-memory attribute bits (PVRSRV_MEM_* values from the DDK services.h; mirrored
// here so this layer stays SDK-free). Only the values used by the backend are listed.
enum DeviceMemFlags : uint32_t
{
	kMemFlagRead = 1u << 0,
	kMemFlagWrite = 1u << 1,
	kMemFlagCacheConsistent = 1u << 2,
	kMemFlagNoSyncObject = 1u << 3,
	kMemFlagUserSuppliedDevVaddr = 1u << 8,
	kMemFlagNoGpuVirtualOnAlloc = 1u << 22
};

// Common attribute combinations (docs/recon/06 section 2.3).
static const uint32_t kAttribGeneralReadOnly =
	kMemFlagRead | kMemFlagNoSyncObject | kMemFlagNoGpuVirtualOnAlloc;
static const uint32_t kAttribGeneralReadWrite =
	kMemFlagRead | kMemFlagWrite | kMemFlagNoSyncObject | kMemFlagNoGpuVirtualOnAlloc;
static const uint32_t kAttribStreaming =
	kMemFlagRead | kMemFlagWrite | kMemFlagCacheConsistent | kMemFlagNoSyncObject;
static const uint32_t kAttribStatusValue =
	kMemFlagRead | kMemFlagWrite | kMemFlagCacheConsistent | kMemFlagNoSyncObject;
static const uint32_t kAttribCode = kMemFlagRead | kMemFlagNoSyncObject;
// PSP2 generic allocations (PVRSRV_PSP2_GENERIC_MEMORY_ATTRIB):
// READ|WRITE|CACHE_CONSISTENT|NO_SYNCOBJ|NO_GPU_VIRTUAL_ON_ALLOC. General-heap
// device allocations must use this combination (uncached NC variant drops
// CACHE_CONSISTENT).
static const uint32_t kAttribPsp2Generic =
	kMemFlagRead | kMemFlagWrite | kMemFlagCacheConsistent | kMemFlagNoSyncObject |
	kMemFlagNoGpuVirtualOnAlloc;
// USSE code-heap blocks: gxm uses attr 0x400009 (READ|NO_SYNCOBJ|NO_GPU_VIRTUAL).
static const uint32_t kAttribUsseCode =
	kMemFlagRead | kMemFlagNoSyncObject | kMemFlagNoGpuVirtualOnAlloc;
static const uint32_t kAttribPsp2GenericNc =
	kMemFlagRead | kMemFlagWrite | kMemFlagNoSyncObject | kMemFlagNoGpuVirtualOnAlloc;

// PVRSRVMapMemoryToGpu flags for a plain user surface (docs/recon/09, retail GXM
// memory.c): heap 0 + PVRSRV_MEM_USER_SUPPLIED_DEVVADDR gives an identity mapping, i.e.
// the device address equals the CPU memblock address. No RegisterMemBlock is needed for
// user surfaces; unmap before destroying the device memory context.
static const uint32_t kMapFlagsIdentity = 0x103u; // READ | WRITE | USER_SUPPLIED_DEVVADDR

// Official granularities (docs/recon/07 section 4.1 and gxm defs.h).
static const uint32_t kCdramMemBlockGranularity = 256u * 1024u;
static const uint32_t kMainMemBlockGranularity = 4u * 1024u;
static const uint32_t kGpuMappingGranularity = 4u * 1024u;
static const uint32_t kUsseProgramAlignment = 16u;
static const uint32_t kColorSurfaceAlignment = 4u;
static const uint32_t kColorStrideAlignmentPixels = 2u;
static const uint32_t kDepthStencilAlignment = 16u;
static const uint32_t kPdsCacheLineBytes = 32u;
static const uint32_t kSyncInfoHeapSlotBytes = 4u;

// Smallest/largest values accepted by the SGX render-target/heap paths.
static const uint32_t kMaxRenderTargetDimension = 4096u;
static const uint32_t kMaxScenesPerRenderTarget = 8u;
static const uint32_t kMaxRenderTargets = 48u;

// CPU <-> GPU device virtual address translation: firmware template generators and every
// other "address you can dereference from the CPU" return USER virtual addresses, while
// anything written into VDM streams / SGX_KICKTA / GPU program words must be a DEVICE
// virtual address; the GPU cannot dereference CPU VAs.
//
// Example ranges:
//   aux block        cpu 0x70026000 <-> dev 0x40001000   (memblock mapped via PVRSRV)
//   USSE block       cpu 0x7002E000 <-> dev 0x38000000   (PVRSRVAllocDeviceMem heap alloc)
//   display surface  cpu == dev (identity map, flags 0x103 / heap 0)
//
// AddressRangeKind classifies where a range came from (diagnostics only).
enum AddressRangeKind : uint32_t
{
	kAddressRangeMemblock = 0, // mapped OS memblock (identity or driver-assigned VA)
	kAddressRangeDeviceMem = 1,// PVRSRVAllocDeviceMem allocation from an SGX heap
	kAddressRangeCount
};

struct AddressRange
{
	uint32_t m_cpuBase;
	uint32_t m_deviceBase;
	uint32_t m_size;
	uint32_t m_kind;    // AddressRangeKind
	uint32_t m_valid;
};

// Fixed-pool CPU<->device range registry. Host-testable (no hardware calls); it is the
// single source of truth for address translation used by the kick/stream/program layers.
// Overlap policy: one CPU range maps to exactly one device range and vice versa; adding
// an overlapping range is rejected so silent aliasing is impossible.
class AddressMap
{
public:

	static const uint32_t kg_maxRanges = 256;

	// Default-constructed state is deterministic (empty map); classes below are owned as plain
	// members, so relying on static/zero initialization is not enough.
	AddressMap() : m_count(0u), m_quiet(0u)
	{
		memset(m_ranges, 0, sizeof(m_ranges));
		memset(m_slots, 0, sizeof(m_slots));
	}

	void reset();

	// Returns false on overflow/overlap/zero-size/invalid bases.
	bool add(uint32_t cpuBase, uint32_t deviceBase, uint32_t size, uint32_t kind);
	// Removes the range whose CPU base matches (also validates the device base).
	bool removeByCpu(uint32_t cpuBase);
	void removeByDevice(uint32_t deviceBase);

	// 0 if the address is not inside any registered range.
	uint32_t cpuToDeviceAddress(uint32_t cpuAddress) const;
	uint32_t deviceToCpuAddress(uint32_t deviceAddress) const;

	// True only when [address, address+size) lies fully inside one range of the same kind.
	bool containsCpu(uint32_t cpuAddress, uint32_t size) const;
	bool containsDevice(uint32_t deviceAddress, uint32_t size) const;

	uint32_t getCount() const;
	const AddressRange *getRange(uint32_t index) const;

	// DEBUG self checks (pure logic; returns failure count).
	uint32_t runSelfChecks() const;

private:

	AddressRange *findFreeRange();
	const AddressRange *findCpuRange(uint32_t cpuAddress) const;
	const AddressRange *findDeviceRange(uint32_t deviceAddress) const;
	bool overlaps(const AddressRange &candidate) const;

	AddressRange m_ranges[kg_maxRanges];
	// Compact list of valid range indices (m_slots[0..m_count)): every lookup is a hot path
	// (kick validation checks 2-3 addresses per primitive), so range searches walk only the
	// live ranges instead of all 256 table slots. getRange() still reports registration order.
	uint16_t m_slots[kg_maxRanges];
	uint32_t m_count;
	uint32_t m_quiet;   // 1 while running self-checks: expected failures must not log
};

class DeviceMemory
{
public:

	static const uint32_t kg_maxMemblockRecords = 64;
	static const uint32_t kg_maxDeviceMemRecords = 512;
	static const uint32_t kg_maxSyncInfoRecords = 128;

	// Zero-initialized default state: isInitialized() must be false and every allocation must
	// fail cleanly before initialize() (the backend owns instances as plain members).
	DeviceMemory()
		: m_state(0u)
		, m_heapCount(0u)
		, m_liveDeviceMem(0u)
		, m_liveMemBlocks(0u)
		, m_liveSyncInfos(0u)
		, m_liveDeviceMemBytes(0u)
		, m_liveMemBlockBytes(0u)
	{
		memset(&m_ops, 0, sizeof(m_ops));
		memset(m_heaps, 0, sizeof(m_heaps));
		memset(m_deviceMem, 0, sizeof(m_deviceMem));
		memset(m_memBlocks, 0, sizeof(m_memBlocks));
		memset(m_syncInfos, 0, sizeof(m_syncInfos));
	}

	bool initialize(const DeviceMemOps &ops, const DeviceHeapInfo *heaps,
		uint32_t heapCount);
	void terminate();

	bool isInitialized() const;

	uint32_t getHeapCount() const;
	const DeviceHeapInfo *getHeapInfo(uint32_t purpose) const;
	const DeviceHeapInfo *getHeapInfoByIndex(uint32_t index) const;
	uint32_t hasHeap(uint32_t purpose) const;

	// Device memory from an SGX heap. Alignment 0 means 4 bytes for general data; code
	// allocations must pass kUsseProgramAlignment (USSE) or kPdsCacheLineBytes (PDS).
	bool allocateDeviceMem(uint32_t purpose, uint32_t size, uint32_t alignment,
		uint32_t flags, DeviceMemAllocation *out);
	bool freeDeviceMem(DeviceMemAllocation &allocation);
	const DeviceMemAllocation *getDeviceMemRecord(uint32_t memInfoHandle) const;

	// OS memblock with the official granularity: CDRAM rounds size and alignment to
	// 256 KiB, main memory to 4 KiB. Registration obtains the per-process reference used
	// by device-memory allocations and context creation; mapping to the GPU is optional.
	bool allocateMemBlock(MemBlockKind kind, const char *name, uint32_t size,
		uint32_t alignment, uint32_t mapFlags, uint32_t registerBlock,
		uint32_t unmapFromCpu, uint32_t mapToGpu, MemBlockAllocation *out);
	// Compatibility overload for the legacy sgxl::mem::Type users.
	bool allocateMemBlock(mem::Type type, const char *name, uint32_t size,
		uint32_t alignment, uint32_t mapFlags, uint32_t registerBlock,
		uint32_t unmapFromCpu, uint32_t mapToGpu, MemBlockAllocation *out);
	bool registerMemBlock(MemBlockAllocation &block, uint32_t unmapFromCpu);
	bool mapMemBlockToGpu(MemBlockAllocation &block, uint32_t flags);
	bool unmapMemBlockFromGpu(MemBlockAllocation &block);
	// Map arbitrary CPU-accessible memory (e.g. an AvPlayer/AvPlayer-style memblock or another
	// subsystem's buffer) into the GPU address space via PVRSRVMapMemoryToGpu, registering the
	// CPU<->device translation. cpuBase and size must be 4 KiB aligned. Returns the GPU address.
	bool mapHostMemoryToGpu(void *cpuBase, uint32_t size, uint32_t flags, GpuAddress *outGpu);
	void unmapHostMemoryFromGpu(void *cpuBase);
	bool freeMemBlock(MemBlockAllocation &block);
	const MemBlockAllocation *getMemBlockRecord(int32_t uid) const;

	bool allocateSyncInfo(SyncInfoAllocation *out);
	bool freeSyncInfo(SyncInfoAllocation &syncInfo);

	// -- CPU <-> device virtual address translation ------------------------
	// Every record created by allocateDeviceMem()/mapMemBlockToGpu() registers its
	// (cpu, device) range automatically; free/unmap removes it. Backend, kick and
	// program code MUST use these when filling any GPU-referenced word and must fail
	// (never silently write a CPU address) when a pointer is not mapped.
	const AddressMap &getAddressMap() const;
	uint32_t cpuToDeviceAddress(uint32_t cpuAddress) const;
	uint32_t deviceToCpuAddress(uint32_t deviceAddress) const;
	bool validateDeviceRange(uint32_t deviceAddress, uint32_t size) const;
	bool validateCpuRange(uint32_t cpuAddress, uint32_t size) const;
	uint32_t getAddressRangeCount() const;
	const AddressRange *getAddressRange(uint32_t index) const;
	// Explicit registration is only needed for ranges the allocator does not see.
	bool registerAddressRange(uint32_t cpuBase, uint32_t deviceBase, uint32_t size,
		uint32_t kind);
	void unregisterAddressRangeByCpu(uint32_t cpuBase);

	// Leak accounting for Debug builds and self checks.
	uint32_t getLiveDeviceMemCount() const;
	uint32_t getLiveMemBlockCount() const;
	uint32_t getLiveSyncInfoCount() const;
	uint32_t getLiveDeviceMemBytes() const;
	uint32_t getLiveMemBlockBytes() const;

	// Pure helpers (host-testable, no hardware): official rounding rules.
	static uint32_t alignMemBlockSize(MemBlockKind kind, uint32_t size);
	static uint32_t alignMemBlockAlignment(MemBlockKind kind, uint32_t alignment);
	static uint32_t alignMemBlockSize(mem::Type type, uint32_t size);
	static uint32_t alignMemBlockAlignment(mem::Type type, uint32_t alignment);
	static MemBlockKind toMemBlockKind(mem::Type type);
	static uint32_t getMemBlockGranularity(MemBlockKind kind);
	static uint32_t alignPowerOfTwo(uint32_t value, uint32_t alignment);
	static uint32_t nextPowerOfTwo(uint32_t value);
	static uint32_t getHeapIndex(uint32_t heapId);
	// Heap purpose -> expected DDK heap id (for validation against enumeration).
	static uint32_t getExpectedHeapId(uint32_t purpose);
	static const char *getHeapName(uint32_t purpose);

	// DEBUG-only self checks; returns number of failures (0 == pass).
	static uint32_t runSelfChecks();

private:

	DeviceMemAllocation *findFreeDeviceMem();
	MemBlockAllocation *findFreeMemBlock();
	SyncInfoAllocation *findFreeSyncInfo();

	DeviceMemOps m_ops;
	uint32_t m_state;
	uint32_t m_heapCount;
	DeviceHeapInfo m_heaps[kHeapPurposeCount];
	AddressMap m_addressMap;
	DeviceMemAllocation m_deviceMem[kg_maxDeviceMemRecords];
	MemBlockAllocation m_memBlocks[kg_maxMemblockRecords];
	SyncInfoAllocation m_syncInfos[kg_maxSyncInfoRecords];
	uint32_t m_liveDeviceMem;
	uint32_t m_liveMemBlocks;
	uint32_t m_liveSyncInfos;
	uint32_t m_liveDeviceMemBytes;
	uint32_t m_liveMemBlockBytes;
};

// ---------------------------------------------------------------------------
// sgxl::MemoryPool - compatibility pool used by texture/stream objects.
// ---------------------------------------------------------------------------
// Bump allocator over one device-memory allocation (or one mapped memblock). The pool is
// not meant to survive exhaustion: callers either reserve a correctly sized pool or create
// a new one (chunk buffers are handled by CommandStream, not here).
class MemoryPool
{
public:

	struct Config
	{
		uint32_t m_size;
		uint32_t m_alignment;
		uint32_t m_uncached;
		const char *m_name;
	};

	// Zero-initialized default state: isInitialized() false, getters empty, allocate() null
	// and deallocate(nullptr)/reset() harmless.
	MemoryPool()
		: m_memory(0)
		, m_cpuBase(0)
		, m_gpuBase(0u)
		, m_size(0u)
		, m_usedBytes(0u)
		, m_state(0u)
	{
		memset(&m_allocation, 0, sizeof(m_allocation));
	}

	bool initialize(DeviceMemory &memory, uint32_t heapPurpose, uint32_t flags,
		const Config &config, uint32_t procRef);
	bool initialize(Driver &driver, mem::Type type, const Config &config); // legacy stub
	void terminate();

	bool isInitialized() const;

	void *getCpuBase() const;
	GpuAddress getGpuBase() const;
	uint32_t getSize() const;
	uint32_t getUsedBytes() const;

	void *allocate(uint32_t size, uint32_t alignment);
	void deallocate(void *pointer);
	void reset();

private:

	DeviceMemory *m_memory;
	DeviceMemAllocation m_allocation;
	uint8_t *m_cpuBase;
	GpuAddress m_gpuBase;
	uint32_t m_size;
	uint32_t m_usedBytes;
	uint32_t m_state;
};

} // namespace sgxl

#endif // SGXL_BACKEND_MEMORY_H
