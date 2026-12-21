#ifndef SGXL_CORE_LIBRARY_H
#define SGXL_CORE_LIBRARY_H

#include "backend/display.h"
#include "backend/driver.h"
#include "core/context.h"
#include "utils/common_types.h"

// sgxl::Library - the module singleton.
//
// One object owns the Driver, the Display, the Backend and the current Context. Nothing
// else in the library keeps mutable device-level state, and all access goes through
// Library::get().
//
// Backend / shader-pipeline plugging:
//   * The driver backend is installed with Library::get().setBackend(&backend) before
//     vglInit(); while no backend is installed the library runs on the built-in
//     sgxl::NullBackend (full GL front-end semantics, no GPU work).
//   * The shader pipeline is installed with setShaderPipeline(); otherwise the library
//     acquires the registry's default (VitaGL-compatible) pipeline.
// See src/backend/backend_api.h for the ownership and threading rules of both.
//
// The class (and everything it contains by value) is trivially default-constructible:
// the function-local singleton in library.cpp is zero-initialized at module load with
// no C++ runtime constructor cost for the GL state.

namespace sgxl {

class IBackend;
class ShaderPipeline;

struct LibraryConfig
{
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_bufferCount;
	uint32_t m_msaaMode;
	uint32_t m_immediateBufferSize;
	// GPU heap configuration (0 = library default; auto-extend 0 = default, 1 = on).
	uint32_t m_arenaHeapBytes;
	uint32_t m_arenaHeapAutoExtend;
	uint32_t m_arenaHeapSpillover;    // extension spillover: CDRAM -> USER_NC -> PHYCONT
	uint32_t m_depthHeapBytes;        // shared display + FBO depth heap
	uint32_t m_depthHeapAutoExtend;   // default: 1 (enabled)
	uint32_t m_depthHeapSpillover;    // extension spillover: CDRAM -> USER_NC -> PHYCONT
	uint32_t m_textureHeapBytes;      // initial texture heap bytes (per-texture allocations)
	uint32_t m_textureHeapAutoExtend; // default: 1 (enabled; per-texture heap blocks)
	uint32_t m_textureHeapSpillover;  // extension spillover: CDRAM -> USER_NC -> PHYCONT
	// Global per-memblock-type spillover thresholds (bytes; 0 = no threshold). Shared across
	// every heap: once the combined total for a type would exceed its threshold, heaps using
	// that type switch to the next type in their spillover chain, respecting each type's
	// threshold in turn.
	uint32_t m_userNcSpilloverThreshold;
	uint32_t m_cdramSpilloverThreshold;
	uint32_t m_phycontSpilloverThreshold;
	// Fine-grain GPU/resource tuning (SgxlOptions; 0 = safe default). Byte sizes:
	uint32_t m_parameterBufferSize;    // PVR PB analog
	uint32_t m_driverMemorySize;       // PVR driver block analog
	uint32_t m_vdmStreamSize;
	uint32_t m_frameStagingBytes;
	uint32_t m_uploadStagingBytes;
	uint32_t m_pdsStagingBytes;
	uint32_t m_primitiveSplitThreshold;
	uint32_t m_maxDrawCallsPerCore;
};

class Library
{
public:

	// Explicitly defaulted => trivial: the singleton storage is zero-initialized at
	// module load with no static constructor or guard variable emitted.
	Library() = default;

	static Library &get();

	// VitaGL-compatible vglInit(legacy_pool_size) plus the extended sizing variants
	// (vglInitExtended / vglInitWithCustomSizes / vglInitWithCustomThreshold).
	// immediateBufferSize <= 0 selects the default immediate-mode buffer initial size.
	bool initialize(int32_t immediateBufferSize);
	bool initialize(const LibraryConfig &config);
	void terminate();

	bool isInitialized() const { return m_initialized != 0; }

	// Backend / shader pipeline installation (must happen before initialize(); after
	// initialize() the backend is initialized immediately).
	void setBackend(IBackend *backend);
	IBackend *getBackend() { return m_backend; }
	bool isBackendAvailable() const { return m_backendAvailable != 0; }

	void setShaderPipeline(ShaderPipeline *pipeline) { m_shaderPipeline = pipeline; }
	ShaderPipeline *getShaderPipeline() { return m_shaderPipeline; }

	Driver &getDriver() { return m_driver; }
	Display &getDisplay() { return m_display; }
	Context &getContext() { return m_context; }

	// Presents the current frame through the backend (vglSwapBuffers equivalent).
	bool present();
	// Headless/benchmark: skip the SceDisplay flip (SgxlOptionsExt::skip_present) to isolate the
	// GPU job from the presentation/flip path.
	bool getSkipPresent() const { return m_skipPresent != 0u; }
	void waitVblank(uint32_t count);
	void setVsyncEnabled(bool enabled);
	bool isVsyncEnabled() const { return m_vsyncEnabled != 0; }

	// Display configuration used by vglInit* variants and resolution changes.
	uint32_t getDisplayWidth() const { return m_displayWidth; }
	uint32_t getDisplayHeight() const { return m_displayHeight; }
	bool requestResolution(uint32_t width, uint32_t height);
	uint32_t getDisplayBufferCount() const { return m_displayBufferCount; }
	void setDisplayBufferCount(uint32_t count)
	{
		if (count >= 2u && count <= 3u) { m_displayBufferCount = count; }
	}
	void setTripleBuffering(bool enabled) { m_displayBufferCount = enabled ? 3u : 2u; }

	uint32_t getVersion() const;
	// Compatibility memory-pool reporting used by vglMemTotal/vglMemFree and
	// GL_NVX_gpu_memory_info. memType values follow VitaGL vglMemType:
	// 0=VRAM (texture heap), 1=RAM (internal heap), 2=PHYCONT, 4=EXTERNAL, 5=ALL.
	// Returns 0 for unsupported (BUDGET) or unknown selectors.
	size_t getMemoryTotal(uint32_t memType) const;
	size_t getMemoryFree(uint32_t memType) const;
	// Debug: fill both display buffers with a known colour.
	void debugFillDisplayBuffers(uint32_t argb);
	int debugSampleDisplayBuffer(uint32_t bufferIndex, uint32_t x, uint32_t y, uint32_t *outArgb);
	int32_t getLastError() const { return m_lastError; }
	void setLastError(int32_t error) { m_lastError = error; }

private:

	Library(const Library &) = delete;
	Library &operator =(const Library &) = delete;

	Driver m_driver;
	Display m_display;
	Context m_context;
	IBackend *m_backend;
	ShaderPipeline *m_shaderPipeline;
	uint32_t m_initialized;
	uint32_t m_skipPresent = 0;
	uint32_t m_flags;
	uint32_t m_backendAvailable;
	uint32_t m_vsyncEnabled;
	uint32_t m_displayWidth;
	uint32_t m_displayHeight;
	uint32_t m_displayBufferCount;
	uint32_t m_pendingWidth;
	uint32_t m_pendingHeight;
	int32_t m_lastError;
};

} // namespace sgxl

#endif // SGXL_CORE_LIBRARY_H
