#include "backend/notify.h"

#include "utils/dbg.h"

#include <string.h>

#if !defined(SGXL_HOST_BUILD)
#include <kernel.h>
// Reimplementation of libgxm's internal notification/event wait (notification.c): the
// per-thread GPU signal is the TLS slot at 0x44, and SceGpuEs4ForUser's
// sceGpuSignalWait(signal, timeout) blocks until the GPU signals a completed job. No
// SceGxm dependency is needed. This is the only wait path (no user-mode spin).
extern "C" int sceGpuSignalWait(void *signal, uint32_t timeoutUs);
#endif

namespace sgxl
{

namespace
{

const uint32_t kg_notificationBlockBytes = 0x820u; // GXM_NOTIFICATION_BLOCK_SIZE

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

} // namespace

bool NotificationPool::initialize(DeviceMemory &memory, uint32_t slotCount,
	uint32_t heapPurpose, uint32_t flags)
{
	zeroBytes(this, sizeof(*this));

	if (slotCount == 0)
	{
		slotCount = kg_maxSlots;
	}

	if (slotCount > kg_maxSlots)
	{
		SGXL_LOG_ERROR("sgxl::NotificationPool: %u slots exceed %u", slotCount, kg_maxSlots);
		return false;
	}

	// gxm reference (ref/vita_re libgxm_es4/init.c:295-308): the notification block is
	// ONE 0x820-byte allocation from the slot/notification heap (id 8, purpose
	// kHeapSyncInfo) with attr 0x40000F and 4-byte alignment; status words are
	// sub-sliced from it (no separate sync-info allocation on this path).
	SGXL_UNUSED(heapPurpose);
	SGXL_UNUSED(flags);
	DeviceMemAllocation allocation;
	SGXL_LOG_INFO("sgxl::NotificationPool: allocating notification block heap=8 "
		"(slot/notification) size=0x%X align=4 flags=0x%08X (liveDevMem=%u)",
		kg_notificationBlockBytes, kAttribPsp2Generic,
		memory.getLiveDeviceMemCount());
	if (!memory.allocateDeviceMem(kHeapSyncInfo, kg_notificationBlockBytes, 4u,
			kAttribPsp2Generic, &allocation))
	{
		SGXL_LOG_WARN("sgxl::NotificationPool: notification block recipe failed; "
			"retrying align=4096 (liveDevMem=%u)", memory.getLiveDeviceMemCount());
		if (!memory.allocateDeviceMem(kHeapSyncInfo, kg_notificationBlockBytes, 4096u,
				kAttribPsp2Generic, &allocation))
		{
			SGXL_LOG_ERROR("sgxl::NotificationPool: slot block allocation failed "
				"(heap=SyncInfo size=0x%X, liveDevMem=%u)", kg_notificationBlockBytes,
				memory.getLiveDeviceMemCount());
			return false;
		}
	}
	SGXL_LOG_INFO("sgxl::NotificationPool: notification block ok cpu=0x%08X "
		"dev=0x%08X size=0x%08X kernel=0x%08X", (uint32_t)(size_t)allocation.m_cpu,
		allocation.m_gpu, allocation.m_size, allocation.m_kernelMemHandle);
	if (slotCount * sizeof(uint32_t) > allocation.m_size)
	{
		slotCount = allocation.m_size / sizeof(uint32_t);
	}

	// CPU-side initialization only: the kernel writes status words later; no waiting is
	// allowed during allocation/init. Slot state lives CPU-side (m_slotUsed + expected
	// value in the Notification); only finish() waits for one slot value.
	memset(allocation.m_cpu, 0, allocation.m_size);
	m_memory = &memory;
	m_allocation = allocation;
	m_cpuBase = (volatile uint32_t *)allocation.m_cpu;
	m_deviceBase = allocation.m_gpu;
	m_slotCount = slotCount;
	m_kernelMemHandle = allocation.m_kernelMemHandle;
	m_ownedBlock = 1;
	m_state = 1;

	for (uint32_t i = 0; i < (kg_maxSlots / 32); i++)
	{
		m_slotUsed[i] = 0;
	}

#if defined(SGXL_DEBUG)
	const uint32_t failures = runSelfChecks();
	if (failures != 0)
	{
		SGXL_LOG_ERROR("sgxl::NotificationPool: self checks failed (%u)", failures);
		memory.freeDeviceMem(m_allocation);
		zeroBytes(this, sizeof(*this));
		return false;
	}
#endif

	return true;
}

bool NotificationPool::initializeExternal(volatile uint32_t *cpuAddress,
	GpuAddress deviceAddress, uint32_t slotCount, uint32_t kernelMemHandle)
{
	zeroBytes(this, sizeof(*this));

	if (cpuAddress == 0 || deviceAddress == kInvalidGpuAddress || slotCount == 0 ||
		slotCount > kg_maxSlots)
	{
		return false;
	}

	m_cpuBase = cpuAddress;
	m_deviceBase = deviceAddress;
	m_slotCount = slotCount;
	m_kernelMemHandle = kernelMemHandle;
	m_ownedBlock = 0;
	m_state = 1;
	return true;
}

void NotificationPool::terminate()
{
	if (m_memory != 0 && m_ownedBlock != 0 && m_state != 0)
	{
		m_memory->freeDeviceMem(m_allocation);
	}

	zeroBytes(this, sizeof(*this));
}

bool NotificationPool::isInitialized() const
{
	return m_state != 0;
}

uint32_t NotificationPool::getSlotCount() const
{
	return m_slotCount;
}

uint32_t NotificationPool::getFreeSlotCount() const
{
	uint32_t count = 0;
	for (uint32_t slot = 0; slot < m_slotCount; slot++)
	{
		if ((m_slotUsed[slot / 32] & (1u << (slot % 32))) == 0)
		{
			count++;
		}
	}

	return count;
}

uint32_t NotificationPool::getKernelMemHandle() const
{
	return m_kernelMemHandle;
}

GpuAddress NotificationPool::getBaseDeviceAddress() const
{
	return m_deviceBase;
}

uint32_t NotificationPool::findFreeSlot() const
{
	for (uint32_t slot = 0; slot < m_slotCount; slot++)
	{
		if ((m_slotUsed[slot / 32] & (1u << (slot % 32))) == 0)
		{
			return slot;
		}
	}

	return kg_maxSlots;
}

bool NotificationPool::markSlotUsed(uint32_t slot)
{
	if (slot >= m_slotCount)
	{
		return false;
	}

	const uint32_t mask = 1u << (slot % 32);
	if ((m_slotUsed[slot / 32] & mask) != 0)
	{
		return false;
	}

	m_slotUsed[slot / 32] |= mask;
	return true;
}

void NotificationPool::clearSlot(uint32_t slot)
{
	if (slot < m_slotCount)
	{
		m_slotUsed[slot / 32] &= ~(1u << (slot % 32));
	}
}

bool NotificationPool::allocate(Notification *notification, uint32_t expectedValue)
{
	if (m_state == 0 || notification == 0)
	{
		return false;
	}

	const uint32_t slot = findFreeSlot();
	if (slot >= m_slotCount || !markSlotUsed(slot))
	{
		if (m_quiet == 0)
		{
			SGXL_LOG_ERROR("sgxl::NotificationPool: out of slots");
		}
		return false;
	}

	notification->m_slot = slot;
	notification->m_value = expectedValue;
	notification->m_cpuAddress = m_cpuBase + slot;
	notification->m_deviceAddress = m_deviceBase + slot * sizeof(uint32_t);
	notification->m_kernelMemHandle = m_kernelMemHandle;
	notification->m_valid = 1;

	// Start from an impossible value so a stale write cannot signal early.
	*notification->m_cpuAddress = expectedValue - 1u;
	return true;
}

bool NotificationPool::release(Notification &notification)
{
	if (m_state == 0 || notification.m_valid == 0)
	{
		return false;
	}

	clearSlot(notification.m_slot);
	zeroBytes(&notification, sizeof(notification));
	return true;
}

bool NotificationPool::isSignaled(const Notification &notification) const
{
	if (notification.m_valid == 0 || notification.m_cpuAddress == 0)
	{
		return false;
	}

	return *notification.m_cpuAddress == notification.m_value;
}

bool NotificationPool::wait(const Notification &notification, uint32_t timeoutUs) const
{
	if (notification.m_valid == 0)
	{
		return false;
	}
	if (*notification.m_cpuAddress == notification.m_value)
	{
		return true;
	}
	if (timeoutUs == 0u)
	{
		return false;
	}
#if defined(SGXL_HOST_BUILD)
	// Host builds have no GPU signal; never spin. Callers only rely on the already-signaled
	// or zero-timeout poll paths host-side.
	return false;
#else
	// PVR_PSP2 algorithm (ref/PVR_PSP2/eurasiacon/opengles2/sgxif.c:103-126 WaitForRender,
	// common/buffers.c:522-546 CBUF_GetBufferSpace, common/kickresource.c:675-696,
	// srvclient/common/resources.c:25-55 PVRSRVPollForValue):
	//   while (value not reached) {
	//       if (no retries) -> timeout;
	//       if (sceGpuSignalWait(sceKernelGetTLSAddr(0x44), 100000) != OK) retries--;
	//   }
	// The GPU signal wait itself blocks the thread; there is no user-mode spin and no
	// ceKernelDelayThread fallback. The caller timeout bounds the whole wait.
	const uint32_t kSignalWaitUs = 100000u; // PVR's fixed per-call timeout
	uint32_t triesLeft = 10000u;            // PVR CLIENT_DRIVER_DEFAULT_WAIT_RETRIES
	const uint64_t startUs = time::getProcessTimeUs();
	for (;;)
	{
		if (*notification.m_cpuAddress == notification.m_value)
		{
			return true;
		}
		const uint64_t elapsedUs = time::getProcessTimeUs() - startUs;
		if (elapsedUs >= timeoutUs)
		{
			if (m_quiet == 0)
			{
				SGXL_LOG_WARN("sgxl::NotificationPool: timeout slot=%u value=0x%08X "
					"curr=0x%08X", notification.m_slot, notification.m_value,
					*notification.m_cpuAddress);
			}
			return false;
		}
		void *gpuSignal = sceKernelGetTLSAddr(0x44);
		if (gpuSignal == 0)
		{
			return false;
		}
		const uint64_t remainingUs = timeoutUs - elapsedUs;
		const uint32_t waitUs = remainingUs < kSignalWaitUs
			? (remainingUs > 0u ? (uint32_t)remainingUs : 1u) : kSignalWaitUs;
		const int rc = sceGpuSignalWait(gpuSignal, waitUs);
		if (rc != 0)
		{
			if (triesLeft == 0u)
			{
				if (m_quiet == 0)
				{
					SGXL_LOG_WARN("sgxl::NotificationPool: GPU signal wait failed "
						"slot=%u value=0x%08X curr=0x%08X", notification.m_slot,
						notification.m_value, *notification.m_cpuAddress);
				}
				return false;
			}
			triesLeft--;
		}
	}
#endif
}

void NotificationPool::writeCpu(const Notification &notification, uint32_t value)
{
	if (notification.m_cpuAddress != 0)
	{
		*notification.m_cpuAddress = value;
	}
}

uint32_t NotificationPool::runSelfChecks()
{
#if defined(SGXL_DEBUG)
	uint32_t failures = 0;
	uint32_t storage[8];
	for (uint32_t i = 0; i < 8; i++)
	{
		storage[i] = 0;
	}

	NotificationPool pool;
	if (!pool.initializeExternal((volatile uint32_t *)storage, 0x40000000u, 4, 0x1234))
	{
		return 1;
	}
	pool.m_quiet = 1; // expected-rejection self-check cases (exhaustion/timeout) must not log

	if (pool.getSlotCount() != 4 || pool.getFreeSlotCount() != 4 ||
		pool.getKernelMemHandle() != 0x1234)
	{
		failures++;
	}

	Notification first;
	if (!pool.allocate(&first, 0x11111111u))
	{
		pool.terminate();
		return 1;
	}

	if (pool.getFreeSlotCount() != 3 || pool.isSignaled(first) ||
		first.m_deviceAddress != 0x40000000u || first.m_cpuAddress != &storage[0])
	{
		failures++;
	}

	pool.writeCpu(first, 0x11111111u);
	if (!pool.isSignaled(first) || !pool.wait(first, 1000))
	{
		failures++;
	}

	// Stale values must not signal a new allocation with a different expected value.
	Notification second;
	if (!pool.allocate(&second, 0x22222222u) || pool.isSignaled(second))
	{
		failures++;
	}

	if (second.m_deviceAddress != 0x40000004u || second.m_cpuAddress != &storage[1])
	{
		failures++;
	}

	if (pool.wait(second, 0)) // expected-rejection case: poll once, never block
	{
		failures++;
	}

	// Exhaustion is reported, not silently wrapped.
	Notification third;
	Notification fourth;
	Notification fifth;
	if (!pool.allocate(&third, 1) || !pool.allocate(&fourth, 1) ||
		pool.allocate(&fifth, 1))
	{
		failures++;
	}

	pool.release(first);
	pool.release(second);
	pool.release(third);
	pool.release(fourth);
	if (pool.getFreeSlotCount() != 4)
	{
		failures++;
	}

	pool.terminate();
	return failures;
#else
	return 0;
#endif
}

} // namespace sgxl
