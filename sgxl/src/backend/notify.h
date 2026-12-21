#ifndef SGXL_BACKEND_NOTIFY_H
#define SGXL_BACKEND_NOTIFY_H

#include "backend/memory.h"
#include "utils/common_types.h"
#include "utils/time.h"

// sgxl::NotificationPool - GPU-written completion values (the official sync model).
//
// The GPU writes a 32-bit value to a device-visible word when vertex or fragment
// processing completes; the CPU polls/waits for that value. On PS Vita this is the DDK
// SGX_STATUS_UPDATE mechanism (CTL_STATUS device address + kernel meminfo), which the
// kernel updates when the TA/3D stages finish. libgxm exposes the same idea as
// SceGxmNotification (official docs: GPU UG pages 31-33; libgxm Reference page 62, 219,
// 227, 239; docs/recon/07 sections 2.3, 5.1 C9).
//
// The pool owns one device-memory block holding up to SCE_GXM_NOTIFICATION_COUNT (512)
// 32-bit slots on the syncinfo heap. No GPU calls happen here: the kernel writes the
// values, this class only allocates slots and polls.
//
// This is a core component, not an optimisation: it is how VDM/vertex data and display
// buffers are recycled without sceGxmFinish-style full stops.

namespace sgxl
{

class NotificationPool
{
public:

	static const uint32_t kg_maxSlots = 512;
	static const uint32_t kg_defaultTimeoutUs = 1000000;

	struct Notification
	{
		uint32_t m_slot;
		uint32_t m_value;
		volatile uint32_t *m_cpuAddress;
		GpuAddress m_deviceAddress;
		uint32_t m_kernelMemHandle;
		uint32_t m_valid;
	};

	// Allocates the slot block from DeviceMemory (syncinfo heap by default).
	bool initialize(DeviceMemory &memory, uint32_t slotCount,
		uint32_t heapPurpose = kHeapSyncInfo, uint32_t flags = kAttribStatusValue);
	// Uses an already mapped block (driver-owned notification memory, host tests).
	bool initializeExternal(volatile uint32_t *cpuAddress, GpuAddress deviceAddress,
		uint32_t slotCount, uint32_t kernelMemHandle);
	void terminate();

	bool isInitialized() const;
	uint32_t getSlotCount() const;
	uint32_t getFreeSlotCount() const;
	uint32_t getKernelMemHandle() const;
	GpuAddress getBaseDeviceAddress() const;

	// Requests one slot with the expected completion value; the caller stores the
	// resulting KickStatusUpdate in the kick that produces the event.
	bool allocate(Notification *notification, uint32_t expectedValue);
	bool release(Notification &notification);

	bool isSignaled(const Notification &notification) const;
	// Blocks until the value is written or the timeout expires (0 = poll once). On device
	// this sleeps on the per-thread GPU signal (sceGpuSignalWait, the same mechanism libgxm's
	// notification wait uses); there is no user-mode spin path.
	bool wait(const Notification &notification,
		uint32_t timeoutUs = kg_defaultTimeoutUs) const;

	// CPU-side convenience for tests/diagnostics only; not part of the GPU protocol.
	void writeCpu(const Notification &notification, uint32_t value);

	// DEBUG self checks (host-testable: uses a local array).
	static uint32_t runSelfChecks();

private:

	bool markSlotUsed(uint32_t slot);
	void clearSlot(uint32_t slot);
	uint32_t findFreeSlot() const;

	DeviceMemory *m_memory;
	DeviceMemAllocation m_allocation;
	volatile uint32_t *m_cpuBase;
	GpuAddress m_deviceBase;
	uint32_t m_slotCount;
	uint32_t m_kernelMemHandle;
	uint32_t m_slotUsed[kg_maxSlots / 32];
	uint32_t m_state;
	uint32_t m_ownedBlock;
	uint32_t m_quiet; // 1 while running expected-rejection self-check cases
};

} // namespace sgxl

#endif // SGXL_BACKEND_NOTIFY_H
