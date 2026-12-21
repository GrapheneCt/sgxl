#ifndef SGXL_BACKEND_DRIVER_H
#define SGXL_BACKEND_DRIVER_H

#include "backend/kick_submission.h"
#include "backend/memory.h"
#include "backend/notify.h"
#include "utils/common_types.h"

// sgxl::Driver - the only object that talks to the firmware GPU driver
// (SceGpuEs4User: PVRSRV services client + SGX client API).
//
// initialize() implements the firmware sequence required by
// docs/design/VALIDATED_DRIVER_SEQUENCE.md. Order is mandatory: connect -> GetMiscInfo(word 8)
// -> enumerate -> acquire -> client info -> alloc/register driver block + CDRAM parameter
// buffer through ONE shared block group -> CreateDeviceMemContext (20 heaps) ->
// CreateRenderContext -> CreateTransferContext.
//
// The class is intentionally SDK-free: every PVRSRV/SGX type stays in driver.cpp, heap
// and allocation bookkeeping goes through sgxl::DeviceMemory (DeviceMemOps binding). That
// keeps this header usable by Display/Library and host-testable code without eurasia
// headers. Firmware handles are stored as plain 32-bit values.
//
// Render-target dataset creation: Driver::addRenderTarget() asks the sgxl::RenderTarget for
// the SGX_ADDRENDTARG struct and makes the SGXAddRenderTarget call.

namespace sgxl {

class RenderTarget;

struct DriverConfig
{
	uint32_t m_parameterBufferSize; // SgxlOptions.parameter_buffer_size; 0 -> 16 MiB
	uint32_t m_driverMemorySize;    // SgxlOptions.driver_memory_size; 0 -> 1 MiB
	uint32_t m_initialWidth;
	uint32_t m_initialHeight;
	uint32_t m_msaaMode;            // SceGxmMultisampleMode: 0 none, 1 2x, 2 4x
	uint32_t m_flags;
	uint32_t m_vdmStreamSize;       // SgxlOptions.vdm_stream_size; 0 -> 64 KiB
	uint32_t m_primitiveSplitThreshold; // SgxlOptions.primitive_split_threshold; 0 -> 1000
	uint32_t m_maxDrawCallsPerCore; // SgxlOptions.max_draw_calls_per_core; 0 -> 0
};

struct RendererCaps
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_maxTextureSize;
	uint32_t m_maxRenderTargets;
	uint32_t m_supportsNpot;
	uint32_t m_supportsDepth;
};

class Driver
{
public:

	Driver() = default;

	// Brings up services + SGX device + memblocks + device memory context + render
	// and transfer contexts. Returns false and stays safe-to-terminate on failure;
	// the failure code is available through getLastError().
	bool initialize(const DriverConfig &config);
	void terminate();

	bool isInitialized() const;
	void waitIdle();

	const DriverConfig &getConfig() const;
	const RendererCaps &getCaps() const { return m_caps; }

	// Device memory context used by all allocations, opaque to callers.
	uint32_t getDeviceMemContextHandle() const;

	// -- PVR-style display swapchain support (per-buffer GPU sync objects + kernel sync
	// modification objects). The Display queue thread waits on a mod object until the GPU
	// finishes writing the queued buffer, flips it, then completes the pending sync ops.
	static const uint32_t kg_displaySyncCount = 3u;
	bool createDisplaySyncModObj(uint32_t *outModObj);
	void destroyDisplaySyncModObj(uint32_t modObj);
	bool queueDisplaySync(uint32_t modObj, uint32_t oldBufferIndex, uint32_t newBufferIndex);
	bool waitDisplaySync(uint32_t modObj);
	bool completeDisplaySync(uint32_t modObj);

	// Frame/kick submission. The submission is a complete TA job: MTE/ISP state job,
	// 0..N draw objects and (iff the scene ends) a terminate job + token. Driver builds
	// the VDM stream with the semantic writers, fills SGX_KICKTA from the driver bindings,
	// re-validates every embedded device address and calls SGXKickTA.
	// With SGXL_OPTION_KICK_DRY_RUN defined the stream/kick are built, validated and logged but
	// SGXKickTA is not called.
	bool submit(const kick::Submission &submission);
	// Waits for the completion token of the most recent kick (notify pool); frees the
	// buffers for reuse only after the GPU signalled completion. Returns false on timeout.
	bool finish(uint32_t timeoutUs = 1000000u);
	// Non-blocking completion poll: reaps every outstanding kick token only when all have
	// signaled; returns false while any is still in flight (used by query availability).
	bool pollIdle();
	// Async submission: submit() records a completion token and returns without waiting.
	// finish()/waitIdle() wait every outstanding token (glFinish semantics); waitToken()
	// waits one specific kick token before its ring/state slot or a backend staging
	// block is reused. getLastKickToken() returns the token of the most recent submit
	// (0 when the kick did not request completion).
	uint32_t getLastKickToken() const { return m_lastTokenId; }
	bool waitToken(uint32_t token, uint32_t timeoutUs = 1000000u);

	// -- Kick/program integration surface ----------------------------------

	// Per-context GPU blocks the kick/program path uses (allocated at init, freed before
	// PVRSRVDestroyDeviceMemContext). Everything is DEVICE-addressed via the address map.
	const DeviceMemAllocation &getVdmStream() const { return m_vdmStream; }
	// MTE state-data block: ProgramLayer builds the A5E331FA state-update PDS program
	// with this block's device address, then passes the state words in the submission.
	const DeviceMemAllocation &getMteStateData() const { return m_mteStateData; }
	// MTE state-data block is split into two slots that the driver ping-pongs between
	// kicks; the state-update PDS program must be built against the slot the driver will
	// write, otherwise every second kick runs with the previous kick's state.
	uint32_t getNextMteStateSlot() const { return m_stateSlot; }
	uint32_t getMteStateSlotStrideBytes() const { return 0x400u; }
	// A kick may carry up to kg_mteStateSlotsPerKick MTE state groups (gxm emits a state
	// update per draw-group inside one VDM stream). The state-update PDS program of a
	// group must be built against the device address returned here for its group index;
	// Driver::submit copies the group's state words to that exact slot.
	static const uint32_t kg_mteStateSlotsPerKick = 16u;
	GpuAddress getMteStateSlotAddress(uint32_t kickSlot, uint32_t groupIndex) const;
	// PDS/USSE staging blocks for the ProgramLayer (unless it allocates its own).
	const DeviceMemAllocation &getPdsStaging() const { return m_pdsStaging; }
	const DeviceMemAllocation &getUsseStaging() const { return m_usseStaging; }
	// SGXKickTA submission copies the kick struct into this caller-provided mapped NC
	// block before the firmware call (the app stack is not device-visible memory).
	void setKickSubmitMemory(void *cpuAddress, uint32_t sizeBytes);
	uint32_t getKickCount() const { return m_kickCount; }

	// Heap table + allocation bookkeeping (valid after initialize()).
	DeviceMemory &getMemory();

	// SGX render-target dataset creation/removal for sgxl::RenderTarget (the RT owns the
	// math/struct population; the SGXAddRenderTarget call itself lives here).
	bool addRenderTarget(RenderTarget &target);
	void removeRenderTarget(uint32_t rtDataSetHandle);

	// Shared block group of the driver + parameter-buffer memblocks (the value that
	// SGXCreateRenderContext/SGXAddRenderTarget/SGXCreateTransferContext take).
	uint32_t getMemBlockProcRef() const { return m_memBlockProcRef; }

	uint32_t getParameterBufferCpu() const { return m_paramBlockCpu; }
	uint32_t getParameterBufferSize() const { return m_paramBlockSize; }

	uint32_t getRenderContextHandle() const { return m_renderContext; }
	uint32_t getTransferContextHandle() const { return m_transferContext; }

	// Host-visible memory class for the CPU/DMA/PTLA copy selector (see
	// docs/design/MEMORY_COPY_STRATEGY.md). Uncached main memory and CDRAM are the GPU-visible
	// classes; cached memory always takes the CPU path (DMA would need cache maintenance).
	enum MemoryKind
	{
		kMemoryCached = 0,
		kMemoryUncached = 1,
		kMemoryCdram = 2
	};
	// Copy/fill host-visible memory using the best host copy path: CPU for small transfers,
	// sceDmacMemcpy/sceDmacMemset for large ones, and (for large cross UNCACHED<->CDRAM
	// copies) the PTLA/2D engine when GPU addresses are supplied. The GPU addresses are only
	// required for the PTLA path (0 falls back to DMA/CPU). SgxlOptionsExt::force_copy_path
	// (0 auto, 1 cpu, 2 dma, 3 ptla) overrides the choice.
	void copyHostMemory(void *destination, const void *source, uint32_t bytes,
		MemoryKind sourceKind, MemoryKind destinationKind, uint32_t sourceGpuAddress = 0u,
		uint32_t destinationGpuAddress = 0u);
	void fillHostMemory(void *destination, uint32_t bytes, uint8_t value,
		MemoryKind destinationKind, uint32_t destinationGpuAddress = 0u);
	// 2D/PTLA hardware transfer: submit a PTLA control stream on the transfer queue and
	// wait for completion. Used for hardware fills/blits (the PTLA path PVR2D uses).
	bool submitTransferControlStream(const uint32_t *commands, uint32_t commandCount);
	// Convenience: PTLA colour fill of a rectangle in an A8B8G8R8 strided surface.
	bool submitPtlaFill(uint32_t destinationGpuAddress, uint32_t strideBytes, uint32_t colour,
		int32_t x, int32_t y, int32_t width, int32_t height);
	// Convenience: PTLA 1:1 same-format copy of a rectangle (A8B8G8R8 strided surfaces).
	// srcStrideBytes/dstStrideBytes may differ; no scaling/rotation/colour-key.
	// PTLA scaled blit: upscale (bilinear alpha command) or downscale (0.5x box filter).
	bool submitPtlaBlit(uint32_t sourceGpuAddress, uint32_t sourceStrideBytes,
		int32_t sourceX, int32_t sourceY, int32_t sourceWidth, int32_t sourceHeight,
		uint32_t destinationGpuAddress, uint32_t destinationStrideBytes,
		int32_t destinationX, int32_t destinationY, int32_t destinationWidth,
		int32_t destinationHeight);
	// PTLA 1:1 copy with pixel-format conversion (source/destination formats are
	// EURASIA_PTLA_FORMAT_* values; used by the texture-upload conversion path).
	bool submitPtlaFormatCopy(uint32_t sourceGpuAddress, uint32_t sourceStrideBytes,
		uint32_t sourcePixelFormat, uint32_t destinationGpuAddress,
		uint32_t destinationStrideBytes, uint32_t destinationPixelFormat, int32_t width,
		int32_t height);
	// Hardware mip generation on the 2D engine: repeated 0.5x PTLA downscale blits from
	// each level into the next (the mip chain must be stored consecutively after level 0).
	// Levels with an odd/smaller dimension follow GL's floor halving. Returns false if any
	// blit is unsupported (the caller falls back to the CPU box filter).
	bool generateMipmaps2D(uint32_t baseGpuAddress, const uint32_t *levelOffsets,
		const uint32_t *levelPitches, const uint32_t *levelWidths,
		const uint32_t *levelHeights, uint32_t levelCount);
	bool submitPtlaCopy(uint32_t sourceGpuAddress, uint32_t sourceStrideBytes,
		int32_t sourceX, int32_t sourceY, uint32_t destinationGpuAddress,
		uint32_t destinationStrideBytes, int32_t destinationX, int32_t destinationY,
		int32_t width, int32_t height);

		uint32_t getDeviceCookie() const;
	// Driver-reported USSE attribute-register count (client-info word 42 / offset 0xA8,
	// kernel SGX_DEV_DATA[NUM_USE_ATTRIBUTE_REGS] = 0x8C0 = 2240 on retail SGX543).
	// Falls back to 2240 when the client-info record is unavailable/implausible.
	uint32_t getUsseRegisterCount() const;
	uint32_t getClientProcess() const;
	uint32_t getHeapCount() const;

	// -- GPU-mapped heaps (vendored libheap) --------------------------------
	// Creates a heap whose memblocks are additionally mapped to the GPU through the
	// PVRSRV device context (identity mapping: the returned device address of an
	// allocation equals the range's device virtual address). memblockType is one of
	// SCE_HEAP_OPT_MEMBLOCK_TYPE_USER / _USER_NC / _CDRAM / _PHYCONT. Returns false when the
	// heap could not be created; the caller keeps its PVRSRVAllocDeviceMem fallback.
	// Optional spillover chain: when auto-extend tries to grow the heap and the primary
	// memblock type fails, these types are tried in order (used by the arena and depth heaps).
	bool createGpuHeap(const char *name, uint32_t sizeBytes, uint32_t memblockType,
		uint32_t autoExtend, uint32_t *outHeapHandle,
		const uint32_t *spilloverTypes = 0, uint32_t spilloverTypeCount = 0);
	void destroyGpuHeap(uint32_t heapHandle);
	// Committed bytes + free bytes inside a GPU heap (for vglMem*/NVX memory reporting).
	bool getGpuHeapStats(uint32_t heapHandle, uint32_t *outTotalBytes,
		uint32_t *outFreeBytes) const;
	// Combined bytes currently allocated across all heaps for a memblock type
	// (1=USER_NC, 2=CDRAM, 3=PHYCONT).
	uint32_t getMemblockTypeBytes(uint32_t memblockType) const;
	// Global per-memblock-type spillover budgets in bytes (0 = no threshold for that type).
	// Shared across ALL sgxl GPU heaps; once the combined bytes for a memblock type would
	// exceed its budget, heaps using that type switch to the next type in their spillover
	// chain, which is then checked against its own budget, and so on. Must be called before
	// GPU heaps are created.
	void setHeapSpilloverThresholds(uint32_t userNcBytes, uint32_t cdramBytes,
		uint32_t phycontBytes);
	// Allocates from the heap and registers the range for CPU<->device translation.
	// Returns 0 on failure (outDeviceAddress untouched).
	void *gpuHeapAllocate(uint32_t heapHandle, uint32_t sizeBytes, uint32_t alignment,
		uint32_t *outDeviceAddress);
	void gpuHeapFree(uint32_t heapHandle, void *pointer);
	// Map arbitrary host memory to the GPU (PVRSRVMapMemoryToGpu, identity mapping flags 0x103
	// like GXM's user-surface mapping) and register CPU<->device translation for the range.
	bool mapHostMemoryToGpu(void *cpuBase, uint32_t size, uint32_t *outGpuAddress);
	void unmapHostMemoryFromGpu(void *cpuBase);
	// -- CPU <-> device virtual address translation ------------------------
	// Firmware helpers (PDS/USSE template generators, etc.) return CPU virtual
	// addresses; every address written into a VDM stream / SGX_KICKTA / GPU program word
	// must be a DEVICE virtual address. All kick/program code must translate through
	// these and fail closed (0 == not mapped).
	uint32_t cpuToDeviceAddress(uint32_t cpuAddress) const;
	uint32_t deviceToCpuAddress(uint32_t deviceAddress) const;
	// Debug: asserts (SGXL_VERIFY) that [deviceAddress, +size) is a known device range.
	bool validateDeviceRange(uint32_t deviceAddress, uint32_t size) const;
	// Batch validator for kick/stream word lists; logs every bad entry in Debug.
	bool validateKickDevicePointers(const uint32_t *deviceAddresses, const uint32_t *sizes,
		uint32_t count) const;
	// One-time diagnostic dump of the translation table (called at init end).
	void logAddressMap() const;

	int32_t getLastError() const { return m_lastError; }

private:

	Driver(const Driver &) = delete;
	Driver &operator=(const Driver &) = delete;

	// DeviceMemOps firmware bindings (function-pointer table for sgxl::DeviceMemory).
	static uint32_t getKernelMemBlockType(mem::Type type);
	static bool opAllocMemBlock(void *context, mem::Type type, const char *name,
		uint32_t size, uint32_t alignment, void **cpuBase, int32_t *uid);
	static bool opAllocMemBlockEx(void *context, uint32_t blockKind, const char *name,
		uint32_t size, uint32_t alignment, void **cpuBase, int32_t *uid);
	static void opFreeMemBlock(void *context, int32_t uid);
	static bool opRegisterMemBlock(void *context, int32_t uid, uint32_t unmapFromCpu,
		uint32_t *procRef);
	static void opUnregisterMemBlock(void *context, int32_t uid);
	static bool opMapMemory(void *context, void *cpuBase, uint32_t size, uint32_t flags,
		GpuAddress *gpuAddr);
	static void opUnmapMemory(void *context, void *cpuBase);
	static bool opAllocDeviceMem(void *context, uint32_t heapHandle, uint32_t flags,
		uint32_t size, uint32_t alignment, uint32_t procRef, void **cpuAddr,
		GpuAddress *gpuAddr, uint32_t *kernelMemHandle, uint32_t *memInfoHandle);
	static void opFreeDeviceMem(void *context, uint32_t memInfoHandle);
	static bool opAllocSyncInfo(void *context, uint32_t *syncInfoHandle,
		uint32_t *kernelSyncInfo);
	static void opFreeSyncInfo(void *context, uint32_t syncInfoHandle);

	bool connectServices();
	bool createMemblocks();
	bool createMemoryContext();
	bool createContexts();
	// Persistent kick resources (VDM stream, MTE state data, PDS/USSE staging, notify
	// pool); allocated in initialize() and freed in releaseResources() BEFORE the device
	// memory context is destroyed (leaked blocks fail context destroy with PVRSRV 0xA1).
	bool allocateKickResources();
	void releaseKickResources();

	// Reverse-order teardown of everything acquired so far (safe on partial init).
	void releaseResources();
	void destroyAllGpuHeaps();
	int32_t reportFailure(int32_t error);

	uint32_t m_state;
	int32_t m_lastError;

	DriverConfig m_config;
	RendererCaps m_caps;

	void *m_connection;          // PVRSRV_CONNECTION*
	uint32_t m_deviceCookie;     // PVRSRV_DEV_DATA.hDevCookie
	// SCE (ForUser) PVRSRV_CONNECTION layout starts with a GpuServices* whose second word
	// is the kernel services handle. Used for the GXM-style mod-object wait bridge
	// (CHECK_SYNC_INFO_MOD_OBJ + event flag) instead of PVRSRVWaitSyncOp, which busy-waits
	// at priority 0x40 and starves CPU0. 0 = layout not recognised -> fall back.
	uint32_t m_sceServicesHandle;
	uint32_t m_clientProcess;    // SGXGetClientInfo pvProcess (opaque, for debug logs)
	uint32_t m_clientInfo[64];   // raw 256-byte client-info record
	uint32_t m_hasClientInfo;

	int32_t m_driverBlockUid;
	uint32_t m_driverBlockCpu;
	uint32_t m_driverBlockSize;
	uint32_t m_driverBlockRegistered;

	int32_t m_paramBlockUid;
	uint32_t m_paramBlockCpu;
	uint32_t m_paramBlockSize;
	uint32_t m_paramBlockRegistered;

	static const uint32_t kg_maxGpuHeaps = 4;

	struct GpuHeapRecord
	{
		void *m_heap;
		uint32_t m_valid;
		uint32_t m_autoExtend;
	};
	GpuHeapRecord m_gpuHeaps[kg_maxGpuHeaps];
	struct GpuHeapAllocation
	{
		uint32_t m_cpu;          // returned (aligned) CPU pointer
		uint32_t m_device;
		uint32_t m_size;
		uint32_t m_heapIndex;
		uint32_t m_heapPointer;  // exact libheap pointer (differs for manually aligned allocations)
	};
	static const uint32_t kg_maxGpuHeapAllocations = 64;
	GpuHeapAllocation m_gpuHeapAllocations[kg_maxGpuHeapAllocations];

	uint32_t m_memBlockProcRef;   // shared block group of the two memblocks above

	// Optional private block group (SGXL_USE_PRIVATE_ALLOC_GROUP) for general client
	// allocations (frame staging, kick arena, buffer memory, ...). Keeping them out of the
	// shared group leaves its 1 MiB NC memblock free for USSE code + notifications:
	// PVRSRVAllocDeviceMem allocations in one group share that group's registered memblock
	// space, and USSE code allocations fail with OUT_OF_MEMORY once the shared block is
	// consumed by the backend arena.
	int32_t m_allocBlockUid;
	uint32_t m_allocBlockSize;
	uint32_t m_allocBlockRegistered;
	uint32_t m_allocGroup;

	// Handles of the USSE heaps (ids 4/5/18/19) so opAllocDeviceMem can keep USSE
	// allocations in the shared group.
	uint32_t m_usseHeapHandles[4];
	uint32_t m_usseHeapHandleCount;

	uint32_t m_deviceMemContext;
	uint32_t m_heapCount;
	uint32_t m_renderContext;
	uint32_t m_transferContext;
	// Set when a PTLA/transfer-queue operation touched a resource the 3D pipe also uses:
	// the next kick then signals TQ3D sync (SGX_KICKTA_FLAGS_TQ3D_SYNC + hTQContext), as
	// PVR does on scene-terminate kicks (ref/PVR_PSP2 eurasiacon/opengles1/sgxif.c:1980-1984).
	uint32_t m_transferQueueDirty;
	uint32_t m_visTestMemInfo;    // PVRSRV_CLIENT_MEM_INFO* (retail returns NULL)

	DeviceMemory m_memory;
	DeviceMemOps m_memOps;

	// Kick path (see submit()). The VDM stream + MTE state-data blocks are carved from
	// ONE device-memory arena to stay well under the kernel per-group allocation limit;
	// the pds/usse staging views are empty (ProgramLayer owns those heaps in the backend).
	DeviceMemAllocation m_kickArena;
	DeviceMemAllocation m_vdmStream;
	DeviceMemAllocation m_mteStateData;
	DeviceMemAllocation m_pdsStaging;
	DeviceMemAllocation m_usseStaging;
	NotificationPool m_notifications;
	NotificationPool::Notification m_pendingNotification;
	uint32_t m_pendingNotificationValid;
	void *m_kickSubmitCpu = nullptr;
	uint32_t m_kickSubmitSize = 0;

	uint32_t m_kickSerial;
	uint32_t m_kickCount;
	uint32_t m_kickDumpSequence = 0;
	// PVRSRV sync-info handle used as the render-surface sync for every kick: it lets the
	// kernel order the PBE stores of one kick against the next kick's TAG reads of the
	// same colour surface (gxm does the same via its fragment sync object).
	uint32_t m_renderSurfaceSync = 0;
	void *m_renderSurfaceSyncObject = nullptr;
	// One PVRSRV sync-info object per display buffer (PVR DC swapchain / GXM sync-object
	// analogue): kicks render into buffer i with sync i; the display queue waits on it.
	void *m_displaySyncObjects[kg_displaySyncCount] = { nullptr, nullptr, nullptr };
	// 4 x 16 KiB ring slots inside the 64 KiB VDM block; each slot holds a full scene stream
	// (4096 VDM words, enough for the 512-draw budget). Four slots cover the typical 2-3
	// in-flight scene kicks per frame; submit() waits when the next slot is still in flight.
	static const uint32_t kg_vdmRingSlots = 4;
	static const uint32_t kg_maxKickTokens = 16;

	uint32_t m_streamSlot;                        // next VDM ring slot
	uint32_t m_streamSlotToken[kg_vdmRingSlots];  // in-flight token occupying the slot
	uint32_t m_stateSlot;                         // ping-pong MTE state-data slot
	uint32_t m_stateSlotToken[2];
	uint32_t m_nextTokenId;
	uint32_t m_lastTokenId;

	struct InFlightKick
	{
		uint32_t m_tokenId;
		NotificationPool::Notification m_notification;   // 3D completion token
		NotificationPool::Notification m_taNotification; // TA token (tracked, not waited)
		uint32_t m_taValid;
		uint32_t m_streamSlot;
		uint32_t m_stateSlot;
		uint32_t m_valid;
	};
	InFlightKick m_inFlight[kg_maxKickTokens];
	uint32_t m_inFlightCount;
};

} // namespace sgxl

#endif // SGXL_BACKEND_DRIVER_H
