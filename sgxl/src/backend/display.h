#ifndef SGXL_BACKEND_DISPLAY_H
#define SGXL_BACKEND_DISPLAY_H

#include "backend/memory.h"
#include "utils/common_types.h"

// sgxl::Display - presentation path (SceDisplayUser + own CDRAM framebuffers).
//
// Presentation contract (docs/design/VALIDATED_DRIVER_SEQUENCE.md section 2): CDRAM
// buffers of pitch*height*4 bytes (CDRAM 256 KiB size granularity, pitch = alignUp(width, 64),
// base 256-byte aligned), SceDisplayFrameBuf with A8B8G8R8, sceDisplaySetFrameBuf(...,
// NEXTVSYNC) + sceDisplayWaitVblankStartMulti(1) per flip, blank-on-shutdown
// (SetFrameBuf(NULL) + 2 vblanks) before freeing memory.
//
// GPU mapping of these surfaces for rendering uses the identity-map primitive
// (PVRSRVMapMemoryToGpu, heap 0 + flags 0x103): getBackBufferGpuAddress() returns the
// DEVICE address (== CPU address for identity maps).
//
// COHERENCY: CDRAM is always allocated uncached per the official SDK docs
// (Tutorial/Memory_Management-Tutorial_e.pdf, "Memory Caching Modes"), so CPU reads of
// the display surfaces always see GPU-written pixels; no cache maintenance is needed.
// initialize() does not CPU-touch the buffers (surfaces are GPU-written only; the
// first frame may be uninitialised if the app does not clear it - cosmetic).

namespace sgxl {

class Driver;

struct DisplayConfig
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_bufferCount; // 2 = double, 3 = triple buffering
	uint32_t m_msaaMode;    // SceGxmMultisampleMode: 0 none, 1 2x, 2 4x
	uint32_t m_waitVblank;  // vblanks to wait per presented frame (1 = vsync)
};

class Display
{
public:

	static const uint32_t kg_maxBuffers = 3;

	Display() = default;

	bool initialize(Driver &driver, const DisplayConfig &config);
	void terminate();
	// Runtime display-mode switch: frees the current display buffers and re-initializes the
	// display with the same configuration but a new resolution (vglSwapResolution). The
	// resolution must be allowed for this device (see probeResolutionSupport).
	bool resize(uint32_t width, uint32_t height);
	// True when the mode is in the SGX display-controller table for this device; the HD modes
	// (1280x725, 1920x1088) require a PS TV (sceDisplayGetMaximumFrameBufResolution width>960).
	static bool probeResolutionSupport(uint32_t width, uint32_t height, bool *outDeviceOk);

	bool isInitialized() const;

	uint32_t getWidth() const;
	uint32_t getHeight() const;
	uint32_t getPitch() const;
	uint32_t getBufferCount() const;

	// Back buffer index that should be rendered into next.
	uint32_t getBackBufferIndex() const;
	uint32_t getFrontBufferIndex() const;
	uint32_t getFrameIndex() const;

	// CPU address of a buffer (always valid after initialize()).
	void *getBufferCpuAddress(uint32_t index) const;
	void *getBackBufferCpuAddress() const;

	// GPU address of a buffer (identity-mapped in initialize(), GPU address == CPU
	// address per docs/recon/09). Used by the kick/PBE state for rendering.
	uint32_t getBackBufferGpuAddress() const;

	// Queue the current back buffer for presentation: SetFrameBuf(NEXTVSYNC), optional
	// vblank wait, then rotate back/front. Returns false on SceDisplay error.
	//
	// Pipelined mode (SgxlOptionsExt::pipelined_present and >=3 display buffers): present()
	// completes the flip queued by the previous present() and queues the current back buffer
	// without blocking on it; flushPendingPresent() completes the queued flip immediately (used by
	// RenderBackend::finish()/display readback). This mirrors real VitaGL's async GXM
	// display queue (3 buffers, flip issued when the frame's GPU work completes) and adds
	// one frame of display latency; readback must flush before reading the display.
	bool present();
	// True when the deferred/pipelined display path is active (flag + triple buffering).
	bool isPipelinedPresent() const;
	// True when the dedicated display-queue thread (PVR DC swapchain style) is active.
	bool isAsyncQueue() const;
	// Switch from the async display-queue thread to the main-thread deferred flip (keeps the
	// pipelined 3-buffer flip but removes the queue thread). Used for multi-kick/FBO frames
	// where the async path has to wait all GPU work and serializes CPU/GPU.
	void disableAsyncQueue();
	// Block until at most maxPending queued entries remain (the oldest ones flipped and
	// their sync ops completed). Used before reusing a display buffer's staging/sync in a
	// later frame; the event wait also yields the render core to lower-priority workers.
	bool waitQueuePendingAtMost(uint32_t maxPending);
	uint64_t takeQueueWaitUs();
	uint64_t takeQueueBusyUs();
	// Complete a queued (pipelined) flip now (SetFrameBuf + configured vblank wait). No-op
	// when no flip is queued or the display is not in pipelined mode.
	bool flushPendingPresent();
#ifdef SGXL_OPTION_VGL_COMPAT
	// Optional VitaGL-style display callback: invoked once per present with the CPU address of
	// the next display buffer, before it is handed to sceDisplaySetFrameBuf. The callback may
	// draw overlays directly into the framebuffer memory (matches VitaGL's vglSetDisplayCallback).
	void setDisplayCallback(void (*callback)(void *framebuffer));
#endif
	bool waitVblank(uint32_t count);

	void setVsyncEnabled(bool enabled);
	bool isVsyncEnabled() const;

	static uint32_t getPitchForWidth(uint32_t width);

private:

	Display(const Display &) = delete;
	Display &operator =(const Display &) = delete;

	bool isSupportedResolution(uint32_t width, uint32_t height) const;
	// SetFrameBuf(NEXTVSYNC) + optional vblank wait for one buffer (shared by the immediate
	// and the pipelined paths) and the display-callback hook.
	bool flipToBuffer(uint32_t bufferIndex);
	// Pipelined mode: flip the queued buffer and update the front index.
	bool completePendingPresent();
	// Display queue thread (PVR DC swapchain style): waits the GPU sync of each queued
	// buffer, flips it, completes the sync ops and signals the queue slot free. Thread
	// priority 0x40 (highest user), 4 KiB stack, pinned to CPU0 like GXM's display queue.
	static int queueThreadEntry(uint32_t args, void *argp);
	void queueThreadMain();
	bool startQueueThread();
	void stopQueueThread();
	bool queueEnqueue(uint32_t oldIndex, uint32_t newIndex);
	bool queueDrain();

	Driver *m_driver;
	DisplayConfig m_config;
	MemBlockAllocation m_buffers[kg_maxBuffers];
	uint32_t m_bufferCount;
	uint32_t m_pitch;
	uint32_t m_backIndex;
	uint32_t m_frontIndex;
	// Pipelined presentation state: buffer queued for the next flip and whether the last
	// present() deferred it. Only used when m_pipelined != 0.
	uint32_t m_pipelined;
	uint32_t m_pendingPresentValid;
	uint32_t m_pendingPresentIndex;
#ifdef SGXL_OPTION_VGL_COMPAT
	void (*m_displayCallback)(void *framebuffer) = nullptr;
#endif
	uint32_t m_frameIndex;
	// Dedicated display queue (pipelined-present default; 3 buffers -> 2 pending).
	static const uint32_t kg_queueMaxPending = 2u;
	static const uint32_t kg_queueEntries = 4u;
	struct QueueEntry
	{
		uint32_t m_syncModObj;
		uint32_t m_oldIndex;
		uint32_t m_newIndex;
		uint32_t m_valid;
	};
	QueueEntry m_queueEntries[kg_queueEntries];
	int32_t m_queueThread;
	int32_t m_queueReadyEvf;
	int32_t m_queueCompleteEvf;
	volatile uint32_t m_queueRead;
	volatile uint32_t m_queueWrite;
	volatile uint32_t m_queueExit;
	uint32_t m_queueStarted;
	uint32_t m_queueAsync;
	uint32_t m_queuedFrontIndex;
	uint64_t m_queueWaitUs;
	uint64_t m_queueBusyUs;
	uint32_t m_state;
	uint32_t m_vsyncEnabled;
	uint32_t m_displaySet;
};

} // namespace sgxl

#endif // SGXL_BACKEND_DISPLAY_H
