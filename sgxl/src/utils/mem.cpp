#include "mem.h"

#include "utils/dbg.h"

#include <kernel.h>
#include <stdlib.h>
#include <string.h>

#if !defined(SGXL_HOST_BUILD)
#include "utils/heap.h" // vendored libheap (memblock types + PVR GPU mapping)
#endif

namespace sgxl {
namespace mem {

namespace {

// Header stored right before every pointer handed out by allocate(). Keeps the base
// pointer, the requested size and the owning allocator (internal heap vs libc fallback)
// so free()/getAllocationSize() are self-contained.
struct AllocHeader
{
	void *m_base;
	uint32_t m_size;
	uint32_t m_flags;
};

enum AllocFlag
{
	kAllocFromHeap = 1u << 0
};

// Internal libheap heap. Created on demand (small initial block, auto-extended), never
// used directly by the application.
void *s_internalHeap;
uint32_t s_internalHeapState; // 0 = not created, 1 = active, 2 = creation failed
uint32_t s_internalHeapInitialBytes;
uint32_t s_internalHeapGeneration; // bumped in shutdownInternalHeap()
bool s_internalHeapAutoExtend = true;

const char *const kInternalHeapName = "sgxl_internal";
const uint32_t kInternalHeapDefaultBytes = 64u * 1024u;

uint32_t s_requestedInitialHeapBytes;
bool s_requestedInternalHeapAutoExtend = true;

void tryCreateInternalHeap()
{
	if (s_internalHeapState != 0)
	{
		return;
	}
#if defined(SGXL_HOST_BUILD)
	s_internalHeapState = 2;
	return;
#else
	uint32_t initialBytes = s_internalHeapInitialBytes != 0
		? s_internalHeapInitialBytes : s_requestedInitialHeapBytes;
	if (initialBytes == 0)
	{
		initialBytes = kInternalHeapDefaultBytes;
	}
	if (initialBytes < 4096u)
	{
		initialBytes = 4096u;
	}
	const bool autoExtend = s_internalHeapAutoExtend;
	s_internalHeap = sceHeapCreateHeap(kInternalHeapName, initialBytes,
		autoExtend ? SCE_HEAP_AUTO_EXTEND : 0, 0);
	if (s_internalHeap == 0)
	{
		SGXL_LOG_ERROR("sgxl::mem: internal heap creation failed (%u bytes, auto-extend=%u); "
			"no process-heap fallback", initialBytes, autoExtend ? 1u : 0u);
		s_internalHeapState = 2;
		return;
	}
	s_internalHeapState = 1;
	SGXL_LOG_INFO("sgxl::mem: internal heap ready (initial=%u bytes, auto-extend=%u)",
		initialBytes, autoExtend ? 1u : 0u);
#endif
}

} // namespace

void setRequestedInitialHeapSize(uint32_t bytes)
{
	s_requestedInitialHeapBytes = bytes;
}

uint32_t getRequestedInitialHeapSize()
{
	return s_requestedInitialHeapBytes;
}

void setRequestedInternalHeapAutoExtend(bool enabled)
{
	s_requestedInternalHeapAutoExtend = enabled;
}

bool getRequestedInternalHeapAutoExtend()
{
	return s_requestedInternalHeapAutoExtend;
}

bool initializeInternalHeap(uint32_t initialBytes, bool autoExtend)
{
	if (s_internalHeapState == 1)
	{
		return true;
	}
	s_internalHeapInitialBytes = initialBytes;
	// The requested policy is global (SgxlOptions.heap_auto_extend sets it before init);
	// the explicit parameter overrides it for this initialization call.
	s_internalHeapAutoExtend = autoExtend;
	s_internalHeapState = 0;
	tryCreateInternalHeap();
	return s_internalHeapState == 1;
}

void shutdownInternalHeap()
{
	// Any pointer into the old heap is invalid from here on; bump the generation so tables
	// holding such pointers can discard them safely.
	s_internalHeapGeneration++;
#if !defined(SGXL_HOST_BUILD)
	if (s_internalHeapState == 1 && s_internalHeap != 0)
	{
		sceHeapDeleteHeap(s_internalHeap);
		s_internalHeap = 0;
		SGXL_LOG_INFO("sgxl::mem: internal heap deleted");
	}
#endif
	s_internalHeap = 0;
	s_internalHeapState = 0;
	s_internalHeapInitialBytes = 0;
}

bool isInternalHeapActive()
{
	return s_internalHeapState == 1;
}

uint32_t getInternalHeapGeneration()
{
	return s_internalHeapGeneration;
}

uint32_t getInternalHeapFreeBytes()
{
#if defined(SGXL_HOST_BUILD)
	return 0;
#else
	return s_internalHeapState == 1 && s_internalHeap != 0
		? (uint32_t)sceHeapGetTotalFreeSize(s_internalHeap) : 0;
#endif
}

uint32_t getInternalHeapTotalBytes()
{
#if defined(SGXL_HOST_BUILD)
	return 0;
#else
	if (s_internalHeapState != 1 || s_internalHeap == 0)
	{
		return 0;
	}
	SceHeapMallinfo info;
	memset(&info, 0, sizeof(info));
	if (sceHeapGetMallinfo(s_internalHeap, &info) != 0)
	{
		return 0;
	}
	return (uint32_t)info.arena;
#endif
}

uint32_t getMemBlockType(Type type)
{
	switch (type)
	{
	case kTypeRam:
		return SCE_KERNEL_MEMBLOCK_TYPE_USER_RW;
	case kTypeCdram:
		return SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW;
	case kTypePhycont:
		return SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW;
	default:
		return 0;
	}
}

void *allocate(uint32_t size, uint32_t alignment)
{
	if (size == 0)
	{
		return 0;
	}

	if (alignment < sizeof(uint32_t))
	{
		alignment = sizeof(uint32_t);
	}

	tryCreateInternalHeap();
	const uint32_t total = size + alignment - 1u + sizeof(AllocHeader);
	void *base = 0;
	uint32_t flags = 0;
#if defined(SGXL_HOST_BUILD)
	base = malloc(total);
	if (base == 0)
	{
		SGXL_LOG_ERROR("sgxl::mem: host allocation failed (%u bytes)", size);
		return 0;
	}
#else
	// Hard error policy: when the internal heap is unavailable or exhausted the allocator must not
	// fall back to the process heap. The allocation fails and the caller reports the error.
	if (s_internalHeapState != 1 || s_internalHeap == 0)
	{
		SGXL_LOG_ERROR("sgxl::mem: allocation failed (%u bytes): internal heap unavailable; "
			"no process-heap fallback", size);
		return 0;
	}
	base = sceHeapAllocHeapMemory(s_internalHeap, total);
	if (base == 0)
	{
		SGXL_LOG_ERROR("sgxl::mem: internal heap exhausted (%u bytes requested, %u free, "
			"auto-extend=%u); no process-heap fallback", size, getInternalHeapFreeBytes(),
			s_internalHeapAutoExtend ? 1u : 0u);
		return 0;
	}
	flags = kAllocFromHeap;
#endif

	uint8_t *aligned = (uint8_t *)(((uint32_t)base + sizeof(AllocHeader) + alignment - 1u)
		& ~(alignment - 1u));
	AllocHeader *header = (AllocHeader *)(aligned - sizeof(AllocHeader));
	header->m_base = base;
	header->m_size = size;
	header->m_flags = flags;
	return aligned;
}

void *reallocate(void *pointer, uint32_t oldSize, uint32_t newSize, uint32_t alignment)
{
	uint32_t copySize = oldSize < newSize ? oldSize : newSize;
	void *result = allocate(newSize, alignment);
	if (result == 0)
	{
		return 0;
	}
	if (pointer != 0 && copySize != 0)
	{
		memcpy(result, pointer, copySize);
	}
	deallocate(pointer);
	return result;
}

void deallocate(void *pointer)
{
	if (pointer == 0)
	{
		return;
	}

	AllocHeader *header = (AllocHeader *)((uint8_t *)pointer - sizeof(AllocHeader));
#if defined(SGXL_HOST_BUILD)
	free(header->m_base);
#else
	if ((header->m_flags & kAllocFromHeap) != 0)
	{
		if (s_internalHeapState == 1 && s_internalHeap != 0)
		{
			sceHeapFreeHeapMemory(s_internalHeap, header->m_base);
		}
		else
		{
			SGXL_LOG_ERROR("sgxl::mem: internal heap already shut down; allocation of %u "
				"bytes cannot be released", header->m_size);
		}
		return;
	}
	SGXL_LOG_ERROR("sgxl::mem: pointer was not allocated from the internal heap (size=%u)",
		header->m_size);
#endif
}

uint32_t getAllocationSize(const void *pointer)
{
	if (pointer == 0)
	{
		return 0;
	}

	const AllocHeader *header = (const AllocHeader *)((const uint8_t *)pointer - sizeof(AllocHeader));
	return header->m_size;
}

MemoryBlock::MemoryBlock() :
	m_base(0),
	m_size(0),
	m_uid(-1),
	m_type(kTypeUser)
{
}

MemoryBlock::~MemoryBlock()
{
	release();
}

bool MemoryBlock::allocate(const char *name, Type type, uint32_t size, uint32_t alignment)
{
	if (isValid())
	{
		return false;
	}

	if (type == kTypeUser || size == 0)
	{
		return false;
	}

	SceKernelAllocMemBlockOpt option;
	memset(&option, 0, sizeof(option));
	option.size = sizeof(option);
	if (alignment != 0)
	{
		option.attr = SCE_KERNEL_ALLOC_MEMBLOCK_ATTR_HAS_ALIGNMENT;
		option.alignment = alignment;
	}

	int32_t uid = sceKernelAllocMemBlock(name, getMemBlockType(type), size, &option);
	if (uid < 0)
	{
		return false;
	}

	void *base = 0;
	if (sceKernelGetMemBlockBase((SceUID)uid, &base) < 0 || base == 0)
	{
		sceKernelFreeMemBlock((SceUID)uid);
		return false;
	}

	m_uid = uid;
	m_base = base;
	m_size = size;
	m_type = type;
	return true;
}

void MemoryBlock::release()
{
	if (!isValid())
	{
		return;
	}

	sceKernelFreeMemBlock((SceUID)m_uid);
	m_uid = -1;
	m_base = 0;
	m_size = 0;
	m_type = kTypeUser;
}

void *MemoryBlock::getBase() const
{
	return m_base;
}

uint32_t MemoryBlock::getSize() const
{
	return m_size;
}

uint32_t MemoryBlock::getUid() const
{
	return (uint32_t)m_uid;
}

Type MemoryBlock::getType() const
{
	return m_type;
}

bool MemoryBlock::isValid() const
{
	return m_uid >= 0;
}

} // namespace mem
} // namespace sgxl
