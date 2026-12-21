#ifndef SGXL_UTILS_MEM_H
#define SGXL_UTILS_MEM_H

#include "common_types.h"

// Memory utilities.
//
// Two layers:
//   * plain process-heap allocation helpers (user heap) with alignment support,
//   * MemoryBlock: RAII wrapper around an SceKernel memory block (CDRAM / main phycont)
//     as used by the backend pools.
//
// The actual GPU memory pool logic (splitting, mapping, sync) lives in
// src/backend/memory.*; these helpers stay generic and allocation-free.

namespace sgxl {
namespace mem {

enum Type
{
	kTypeUser = 0,  // newlib process heap
	kTypeRam,       // main memory (LPDDR2, cacheable)
	kTypeCdram,     // CDRAM
	kTypePhycont,   // physical continuous main memory
	kTypeCount
};

// sgxl internal heap (official SDK libheap / SceHeap).
//
// Every CPU-side allocation of the library (GL objects, shader sources/caches, immediate
// mode buffer, ...) comes from ONE private heap created on demand via
// sceHeapCreateHeap(SCE_HEAP_AUTO_EXTEND). It grows through the kernel memory-block API
// only when actually needed, so vglInit does not grab a large system-memory pool (that
// VitaGL design - preallocate system memory, map it whole to the GPU and hand allocators
// back to the app - is explicitly not used here).
// Initial internal-heap size in bytes. Applications set this through
// SgxlOptions.heap_size in sgxlConfigure() (0 selects the default 64 KiB). The heap
// auto-extends on demand unless SgxlOptions.heap_auto_extend disables it, so this is
// only the first block's size.
void setRequestedInitialHeapSize(uint32_t bytes);
uint32_t getRequestedInitialHeapSize();
// Auto-extend policy for the internal heap (SgxlOptions.heap_auto_extend). Default true;
// when false the heap has a fixed size and an exhausted heap is a hard allocation failure
// (there is no process-heap fallback in device builds).
void setRequestedInternalHeapAutoExtend(bool enabled);
bool getRequestedInternalHeapAutoExtend();

bool initializeInternalHeap(uint32_t initialBytes, bool autoExtend);
void shutdownInternalHeap();
bool isInternalHeapActive();
// Monotonic generation of the internal heap. Incremented whenever the heap is shut down, so
// owners of heap pointers kept in module-level tables (e.g. the vgl* compatibility allocation
// registry) can discard them instead of dereferencing memory from a previous heap instance.
uint32_t getInternalHeapGeneration();
// Free bytes currently available in the internal heap (0 when not active).
uint32_t getInternalHeapFreeBytes();
// Maximum heap size reached so far (sum of the initial block + all auto-extended blocks).
uint32_t getInternalHeapTotalBytes();

void *allocate(uint32_t size, uint32_t alignment);
void *reallocate(void *pointer, uint32_t oldSize, uint32_t newSize, uint32_t alignment);
void deallocate(void *pointer);

// Returns the size that was requested for an allocation made by allocate().
uint32_t getAllocationSize(const void *pointer);

// RAII wrapper for an SceKernel memory block. The block is not mapped to the GPU here;
// the backend does that explicitly (PVRSRVMapMemoryToGpu) when it needs GPU access.
class MemoryBlock
{
public:

	MemoryBlock();
	~MemoryBlock();

	bool allocate(const char *name, Type type, uint32_t size, uint32_t alignment);
	void release();

	void *getBase() const;
	uint32_t getSize() const;
	uint32_t getUid() const;
	Type getType() const;
	bool isValid() const;

private:

	MemoryBlock(const MemoryBlock &);
	MemoryBlock &operator =(const MemoryBlock &);

	void *m_base;
	uint32_t m_size;
	int32_t m_uid;
	Type m_type;
};

// Kernel memory block type constant for a pool type (0 for kTypeUser).
uint32_t getMemBlockType(Type type);

} // namespace mem
} // namespace sgxl

#endif // SGXL_UTILS_MEM_H
