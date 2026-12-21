#ifndef SGXL_BACKEND_RENDER_BACKEND_H
#define SGXL_BACKEND_RENDER_BACKEND_H

#include "backend/backend_api.h"
#include "utils/options.h"
#include "core/query_state.h"
#include "shaders/fragment_texture_state.h"
#include "backend/display.h"
#include "backend/driver.h"
#include "backend/kick_submission.h"
#include "backend/program_bundle_provider_api.h"
#include "backend/render_target.h"
#include "utils/common_types.h"

// sgxl::RenderBackend - the concrete IBackend that renders through Driver::submit().
//
// Frame model (docs/design/PRODUCTION_DRAW_PATH.md):
//   beginFrame()  bind the display back buffer as RenderTarget 0 (identity-mapped
//                 surface GPU address from Display), reset the per-frame staging area
//   clear()/draw() record the frame's draw list; buffers/textures/programs are
//                 registered here and their device memory comes from DeviceMemory
//   endFrame()    build the frame's TA job(s) (state job -> draws -> terminate
//                 job/token) through the ProgramLayer bundle adapter and Driver::submit()
//   present()     Driver::finish() (completion token) so buffers are not reused while
//                 the GPU still reads them; Library then flips through Display.
//                 With SgxlOptionsExt::pipelined_present (+ triple buffering) the wait moves
//                 to the next frame's first submit/flush (preparePipelineFrame) and Display
//                 completes the previous frame's flip, overlapping CPU recording with GPU
//                 execution (one frame of display latency; readback must flush).
//
// Every TA job needs the ProgramLayer's FrameProgramBundle (EDM pixel PDS, background
// specObject, A5E331FA state-update program + MTE state words, uniform patch table,
// terminate program). The backend uses the default ProgramLayer provider created in
// initialize(), or an externally installed ProgramBundleProvider (setProgramBundleProvider()).
// When no provider is available the backend still initializes, records frames and logs
// the gap; no kick is submitted.

namespace sgxl {

// Device-address-bearing outputs the backend needs for one complete TA job. Mirrors
// docs/design/PRODUCTION_DRAW_PATH.md section 3; every address must already be a DEVICE
// address in Driver's AddressMap (backend re-validates through kick::validateSubmission).
struct FrameProgramBundle
{
	uint32_t m_valid;

	GpuAddress m_vertexUsseAddress;
	uint32_t m_vertexUsseBytes;
	GpuAddress m_vertexPdsAddress;
	uint32_t m_vertexPdsDataSize;

	// MTE/ISP state-binding step (docs/design/KICK_FAILURE_ANALYSIS.md 3b/4): A5E331FA
	// state-update program + the MTE state words the backend copies into
	// Driver::getMteStateData().
	GpuAddress m_stateJobProgramAddress;
	uint32_t m_stateJobProgramDataSize;
	const uint32_t *m_stateDataWords;
	uint32_t m_stateDataWordCount;
	uint32_t m_stateWordsCopy[25];
	uint32_t m_stateWordCount;
	uint32_t m_pdsStateWordIndex;
	uint32_t m_pdsStateBaseWordIndex;
	uint32_t m_fragmentUniformDmaDataSizeBytes;
	uint32_t m_stateJobUsePipe;
	uint32_t m_stateJobPartitions;

	GpuAddress m_terminatePdsProgramAddress;
	uint32_t m_terminatePdsDataSize;
	// SGX_KICKTA_COMMON ui32DoublePixelPartitions (1 = 64-bit F16x4 fragment outputs).
	uint32_t m_doublePixelPartitions;

	uint32_t m_edmPixelPdsAddress;
	uint32_t m_edmPixelPdsDataSize;
	uint32_t m_edmPixelPdsInfo;
	uint32_t m_specObject[3];
	uint32_t m_backgroundPdsState[3];
	const void *m_backgroundBundle;   // streams::BackgroundObjectBundle*

	uint32_t m_vertexAttributeBytes;  // per-vertex attribute payload for the draw object
	uint32_t m_vertexDmsMaxInputInstances;
	uint32_t m_vertexDmsMaxVerticesPerPartition;
	uint32_t m_vertexDmsWord;

	// Staged uniform-DMA block bound by the VDM vertex-state object.
	uint32_t m_vertexStateDmaEnabled;
	GpuAddress m_vertexStateDmaAddress;
	uint32_t m_vertexStateDmaDataSize;       // 0x2C total bytes (DATASIZE = 2)
	uint32_t m_vertexStateDmaUseAttributeWords;

	uint32_t m_flags;

	// Fragment sampler mapping (from ProgramLayer variant reflection via the provider):
	// sampled fragment inputs in GXP order with their texture units + DOUTI/DOUTT bits.
	uint32_t m_fragmentSamplerCount;
	uint32_t m_fragmentTextureIndices[16];
	uint32_t m_fragmentSamplerBits[16];
	uint32_t m_fragmentIteratorBits[16];
	uint32_t m_fragmentInputWords[16];
	uint32_t m_fragmentInputCount;
	uint32_t m_fragmentInputSampled[32];
	uint32_t m_fragmentInputTextureIndices[32];
	uint32_t m_fragmentInputSamplerBits[32];
	uint32_t m_fragmentInputIteratorBits[32];
	uint32_t m_fragmentInputWordsAll[32];

	uint32_t m_fragmentCodeAddress;
	uint32_t m_fragmentTaskControl;
	uint32_t m_fragmentTexCoordRemap[10];

	// Per-draw fragment texture-state block (fragment PDS data + DOUTI/DOUTT
	// instructions, published through the MTE PDS state word before the draws).
	uint32_t m_fragmentTextureStateWords[160];
	uint32_t m_fragmentTextureStateWordCount;
	uint32_t m_fragmentTextureStateDataSizeBytes;
	uint32_t m_fragmentTextureStateTotalSizeBytes;
	uint32_t m_fragmentPdsStateWord;
};

struct ProgramBundleInput
{
	uint32_t m_programHandle;         // 0 = clear-only frame
	const void *m_vertexBinary;
	uint32_t m_vertexBinarySize;
	const void *m_fragmentBinary;
	uint32_t m_fragmentBinarySize;
	const void *m_uniformData;        // last setUniformData() block
	uint32_t m_uniformDataSize;
	const StateCache *m_state;
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_colorSurfaceAddress;   // identity-mapped render surface (display back buffer or FBO colour attachment)
	uint32_t m_pitch;
	uint32_t m_clearValid;
	uint32_t m_surfaceCleared; // a full-surface clear was submitted this frame
	float m_clearColor[4];
	// Query visibility test for the group's first draw (see core/query_state.h). Disabled
	// when m_ispVisibilityEnable == 0; otherwise the MTE state words carry the GXM
	// visibility enable/index/op bits for that counter and op.
	uint32_t m_ispVisibilityEnable;
	uint32_t m_ispVisibilityIndex;
	uint32_t m_ispVisibilityOp;
	// Active render-target MSAA mode (SceGxmMultisampleMode: 0 none, 1 2x, 2 4x).
	uint32_t m_msaaMode;
};

class ProgramBundleProvider
{
public:

	virtual ~ProgramBundleProvider()
	{
	}

	// Fills the complete frame bundle for the current program/state/clear. Called on
	// the GL thread once per endFrame(); the returned addresses must stay valid for the
	// duration of the submit.
	virtual bool buildFrameProgramBundle(const ProgramBundleInput &input,
		FrameProgramBundle *outBundle) = 0;
};

class RenderBackend : public IBackend
{
public:

	// Sized to the front-end object tables.
	static const uint32_t kg_maxBuffers = 2048;
	static const uint32_t kg_maxTextures = 2048;
	static const uint32_t kg_maxPrograms = 256;
	static const uint32_t kg_maxFramebuffers = 64;
	static const uint32_t kg_maxDraws = kick::kg_maxDraws;
	static const uint32_t kg_maxVertexAttributes = 16;
	// Client vertex/index staging is runtime-configurable via SgxlOptions.frame_staging_size
	// (default 2 MiB; see utils/tuning_options.h). Real OBJ models (bunny = 30,576 vertices
	// with separate pos/normal arrays) need ~1.04 MiB of client-vertex + synthesized-index
	// staging per draw; PVR's driver grows its vertex buffer from 200 KiB toward 800 KiB.
	static const uint32_t kg_programPoolBytes = 1024u * 1024u;
	// Default initial size of the texture heap (SgxlOptions.texture_heap_size overrides it);
	// the heap is backed by a large memblock, so the ~0.55 MiB PVRSRV allocation limit does
	// not apply.
	static const uint32_t kg_gpuHeapTextureInitialBytes = 16u * 1024u * 1024u;
	static const uint32_t kg_maxUniformBytes = 4096u;
	// Per-draw uniform snapshot cap for grouped frame submission (FFP/GLSL uniforms are
	// far below this; bigger programs fall back to the live uniform buffer).
	static const uint32_t kg_maxDrawUniformBytes = 512u;

	RenderBackend() = default;

	// Real initialization: binds Driver + Display (both must be validated/initialized)
	// and creates the persistent RT dataset + per-frame staging block.
	bool initialize(const BackendConfig &config, Driver &driver, Display &display);

	void setProgramBundleProvider(ProgramBundleProvider *provider);

	// IBackend
	bool initialize(const BackendConfig &config) override;
	void shutdown() override;
	bool isInitialized() const override;
	// Debug: fill every display buffer with a known 0xAARRGGBB colour.
	void debugFillDisplayBuffers(uint32_t argb) override;
	const BackendCaps &getCaps() const override;

	void beginFrame() override;
	void endFrame() override;
	void flushFrame() override;
	void markSurfaceCleared() override;
	void markDepthCleared() override;
	void setDepthClearValue(float value) override;
	void setDepthStoreRequired(bool required) override;
	void markStencilCleared(uint32_t value, bool scissored) override;
	bool present() override;
	void getFrameStats(FrameStatsPOD *outStats) override;
	void getMemoryStats(MemoryStatsPOD *outStats) override;
	bool resizeDisplay(uint32_t width, uint32_t height) override;
#ifdef SGXL_OPTION_VGL_COMPAT
	void setDisplayCallback(void (*callback)(void *framebuffer)) override;
#endif
	bool waitVblank(uint32_t count) override;

	Handle createBuffer(const BufferDesc &desc, const void *initialData,
		uint32_t initialDataSize) override;
	void destroyBuffer(Handle buffer) override;
	bool updateBuffer(Handle buffer, uint32_t offset, uint32_t size,
		const void *data) override;
	void *mapBuffer(Handle buffer, uint32_t offset, uint32_t size, bool forWriting) override;
	void unmapBuffer(Handle buffer) override;
	bool getBufferDeviceAddress(Handle buffer, uint32_t *outAddress) override;

	Handle createTexture(const TextureDesc &desc) override;
	void destroyTexture(Handle texture) override;
	bool updateTexture(Handle texture, const TextureUploadDesc &upload) override;
	bool updateTexturePalette(Handle texture, const uint32_t *paletteWords,
		uint32_t paletteCount) override;
	void getTextureDesc(Handle texture, TextureDescOut *outDesc) override;
#ifdef SGXL_OPTION_VGL_COMPAT
	bool getTextureCpuPointer(Handle texture, void **outData,
		uint32_t *outPitchBytes) override;
	bool getTexturePaletteCpuPointer(Handle texture, void **outPalette,
		uint32_t *outEntryCount) override;
#endif
	bool getTextureInfo(Handle texture, TextureInfo *outInfo) override;
	bool generateMipmaps(Handle texture) override;

	Handle createProgram(const ProgramDesc &desc) override;
	void destroyProgram(Handle program) override;

	void bindFramebuffer(Handle framebuffer) override;
	int debugWriteBoundFramebuffer(const char *path) override;
	int debugSampleBoundFramebuffer(uint32_t x, uint32_t y, uint32_t *outArgb) override;
	int debugPtlaFill(uint32_t fillWord) override;
	int debugPtlaCopyFill(uint32_t fillWord, uint32_t *outSourceCentre,
		uint32_t *outDestinationCentre) override;
	bool readFramebufferPixels(uint32_t framebuffer, const ReadPixelsDesc &desc) override;
	bool readDrawBufferPixels(const ReadPixelsDesc &desc) override;
	bool debugDumpTexture(Handle texture, const char *path) override;
	bool blitFramebufferSurfaces(uint32_t readFramebuffer, uint32_t drawFramebuffer,
		int32_t srcX0, int32_t srcY0, int32_t srcX1, int32_t srcY1,
		int32_t dstX0, int32_t dstY0, int32_t dstX1, int32_t dstY1, uint32_t mask) override;
	Handle createFramebuffer(const FramebufferDesc &desc) override;
	void destroyFramebuffer(Handle framebuffer) override;

	void applyState(const StateCache &state) override;
	void bindProgram(Handle program) override;
	void bindTexture(uint32_t unit, Handle texture,
		const TextureParameters &params) override;
#ifdef SGXL_OPTION_VGL_COMPAT
	void setTextureControlWords(Handle texture, const uint32_t words[4]) override;
	bool translateTextureAddress(uint32_t cpuAddress, uint32_t *outGpuAddress) override;
#endif
	void setTextureUnit(uint32_t unit, Handle texture) override;
	void setVertexAttributes(const VertexAttributeDesc *attributes, uint32_t count) override;
	bool setUniformData(Handle program, const void *data, uint32_t size) override;

	void clear(const ClearDesc &desc) override;
	void setPendingClearColour(float red, float green, float blue, float alpha) override;
	void markLastDrawGroupAsClear() override;
	void draw(const DrawDesc &desc) override;
	void drawFfp(const FfpDrawDesc &desc) override;

	bool readDepthPixels(const ReadPixelsDesc &desc) override;
	bool readStencilPixels(const ReadPixelsDesc &desc) override;
	bool debugRunMemoryBenchmark(const char *path) override;
	bool readPixels(const ReadPixelsDesc &desc) override;

	void flush() override;
	void finish() override;
	// Waits the completion tokens of every kick submitted since the last wait/present.
	// Needed when a caller flushes several kicks per logical frame (e.g. one kick per
	// fixed-function draw) and must not have more than one in flight on the RT dataset.
	void waitSubmittedKicks() override;

	// IBackend query counters (SGX543 visibility test in memory; see core/query_state.h).
	void setQueryVisibility(uint32_t counterIndex, uint32_t opBits) override;
	bool queryResetCounter(uint32_t counterIndex) override;
	bool querySync() override;
	bool queryReadCounter(uint32_t counterIndex, uint32_t *outSum) override;
	bool queryReadResult(uint32_t counterIndex, bool wait, uint32_t *outSum) override;

	// Diagnostics.
	uint32_t getFrameCount() const;
	uint32_t getSubmittedKickCount() const;

private:

	struct BufferRecord
	{
		uint32_t m_handle;
		uint32_t m_size;
		uint32_t m_arenaOffset;   // byte offset inside m_generalArena (0 = none)
		uint32_t m_state;
		// Last indexed-draw max-index scan for this buffer (same range/type). Static VBO
		// index lists are drawn every frame; reusing the scan avoids re-reading the arena.
		uint32_t m_indexCacheOffset;
		uint32_t m_indexCacheCount;
		uint32_t m_indexCacheSize16;
		uint32_t m_indexCacheMax;
		uint32_t m_indexCacheValid;
	};

	struct TextureRecord
	{
		uint32_t m_handle;
		TextureDesc m_desc;
		uint32_t m_state;
		uint8_t *m_arenaCpu;      // CPU base of this texture's own sgxl_texture_heap block
		GpuAddress m_deviceAddress;
		uint32_t m_sizeBytes;
		uint32_t m_pitchBytes;
		uint32_t m_controlWords[4];
		uint32_t m_dirty;
		// Mip chain (A8B8G8R8 levels stored consecutively from m_arenaCpu/m_deviceAddress).
		uint32_t m_levelCount;
		// Number of CONTIGUOUS mip levels (from level 0) whose content is valid; the sampler
		// must only advertise this many levels, otherwise LOD selection can read an
		// uninitialised level from the allocated chain (textures without glGenerateMipmap).
		uint32_t m_mipLevelsValid;
		// Cube-map texture (six swizzled POT faces stored consecutively from m_arenaCpu).
		uint32_t m_cube;
		uint32_t m_cubeFaceBytes;
		uint32_t m_faceOffsets[6];
		uint32_t m_levelOffsets[13];
		uint32_t m_levelPitch[13];
		uint32_t m_levelWidth[13];
		uint32_t m_levelHeight[13];
		// Paletted textures (P4/P8): palette lives at the start of the arena block (64-byte
		// aligned) and its device address is embedded in control word 3.
		uint32_t m_paletteAddress;
		uint32_t m_paletteEntryCount;
	};

	struct ProgramRecord
	{
		uint32_t m_handle;
		uint32_t m_state;
		uint32_t m_vertexProgramId;
		uint32_t m_fragmentProgramId;
		uint32_t m_vertexOffset;
		uint32_t m_vertexSize;
		uint32_t m_fragmentOffset;
		uint32_t m_fragmentSize;
		uint32_t m_uniformSize;
		uint32_t m_fragmentUniformOffset; // fragment default-UBO base inside m_uniformData
		uint8_t m_uniformData[kg_maxUniformBytes];
	};

	struct FramebufferRecord
	{
		uint32_t m_handle;
		FramebufferDesc m_desc;
		uint32_t m_state;
		// Resolved off-screen colour surface (from the attached texture), used by the frame
		// kick while this framebuffer is bound. m_surfaceValid == 0 -> fall back to display.
		uint32_t m_surfaceValid;
		uint32_t m_surfaceAddress;
		uint8_t *m_surfaceCpu;    // CPU view of the attached colour texture block (readback)
		uint32_t m_surfaceStridePixels;
		uint32_t m_surfaceWidth;
		uint32_t m_surfaceHeight;
		// 0 = A8B8G8R8, 1 = F16F16F16F16_ABGR, 2 = sRGB-on-A8B8G8R8, 3 = U8_R (1 bpp).
		uint32_t m_surfaceColorFormat;
		// Optional per-framebuffer depth surface (packed S8D24, tiled, CDRAM) allocated from
		// the shared depth heap when the framebuffer has a depth attachment. m_depthValid == 0
		// -> use the display depth surface.
		uint32_t m_depthValid;
		void *m_depthCpu;
		uint32_t m_depthGpu;
		uint32_t m_depthSize;
		uint32_t m_depthStridePixels;
		uint32_t m_depthWidth;
		uint32_t m_depthHeight;
		uint32_t m_depthZlsControl;
		// SceGxmMultisampleMode for this framebuffer (0 = none; set by
		// glFramebufferTexture2DMultisample). Selects the FBO RT dataset and depth layout.
		uint32_t m_msaaMode;
	};

	// Returns the currently bound off-screen framebuffer record, or 0 for the display.
	const FramebufferRecord *getBoundFramebufferRecord() const;

	struct DrawRecord
	{
		DrawDesc m_desc;
		uint32_t m_program; // bound program handle at draw time (program-group kicks)
		// Framebuffer handle bound when this draw was recorded (0 = display). The kick's
		// render surface is derived from this snapshot, not from the live binding at
		// submission time (glClear is submitted as its own kick via a mid-frame flush).
		uint32_t m_framebuffer;
		GpuAddress m_indexDeviceAddress;
		uint32_t m_indexCount;
		uint32_t m_indexSize16Bit;
		uint32_t m_attributeCount;
		// One interleaved vertex stream: device address of the staged span and each
		// attribute's byte offset/stride inside it (ProgramLayer patches one stream base).
		GpuAddress m_streamDeviceAddress;
		// Texture-unit bindings at draw time: a multi-state kick rebuilds each draw group's
		// fragment texture-state block from its own snapshot instead of the last binding.
		Handle m_textureHandles[16];
	Handle m_vertexTextureHandles[16];
		// Draw-time GL state and program uniform data. Grouped frame submission builds each
		// program group's kick AFTER the app recorded all draws, so the live backend state
		// and the program record's uniform buffer may already belong to a later draw; the
		// kick must be built from the snapshot taken when this draw was recorded. The
		// StateCache snapshot is only read by an externally installed ProgramBundleProvider
		// (m_provider != 0); the default provider consumes the explicit state snapshots, so
		// RenderBackend::draw() skips this 336-byte copy in the normal path.
		StateCache m_stateSnapshot;
		uint32_t m_uniformSize; // snapshot bytes; 0 = no uniform data, >cap = unsupported
		uint32_t m_attributeOffsets[kg_maxVertexAttributes];
		uint32_t m_attributeStrides[kg_maxVertexAttributes];
		uint32_t m_attributeRegisters[kg_maxVertexAttributes];
		uint32_t m_attributeSizes[kg_maxVertexAttributes];
		uint32_t m_attributeTypes[kg_maxVertexAttributes];
		uint32_t m_attributeNormalized[kg_maxVertexAttributes];
		uint32_t m_attributeFixedPvr[kg_maxVertexAttributes];
		// Blend/scissor/depth/stencil/polygon-offset snapshots live inside m_desc (the full
		// DrawDesc captured at draw time); consumers read m_desc.m_* directly. A separate
		// copy would duplicate 148 bytes of writes per draw.
		// Query visibility test at draw time: [0] = SGX visibility counter index (or
		// query::kNoCounterIndex), [1] = GXM visibility op bits (increment/set). Draws with
		// different query state must not share an MTE state group; the clear triangle is
		// excluded from counting (markLastDrawGroupAsClear clears these words).
		uint32_t m_queryState[2];
		uint32_t m_state;
		// Draw-time epochs (matching RenderBackend::m_stateEpoch/m_uniformEpoch): equal values
		// on two consecutive records prove the GL state snapshot (and, for the uniform epoch,
		// the program's uniform bytes) are identical, so the group scan and state batching can
		// skip their multi-hundred-byte snapshot memcmps. Different values fall back to the
		// full comparison (an epoch can change even when the bytes end up identical).
		uint32_t m_stateEpoch;
		uint32_t m_uniformEpoch;
		// Triangle-strip merging: this record owns a staged index list (absolute vertex
		// indices) that consecutive compatible strips append to; m_vboStream marks a
		// non-client VBO stream eligible for merging.
		uint32_t m_vboStream;
		uint32_t m_mergedStrip;
		uint32_t m_mergedCapacity;
		uint32_t m_mergedCount;
		uint32_t m_mergedLastIndex;
		uint16_t *m_mergedIndexCpu;
	};

	RenderBackend(const RenderBackend &) = delete;
	RenderBackend &operator =(const RenderBackend &) = delete;

	bool createRenderTarget();
	// Runtime resolution switching support (see resizeDisplay()).
	void destroyDisplayDepthSurface();
	bool createDisplayDepthSurface();
	// Lazily creates the single shared depth heap (display depth + all FBO depth surfaces).
	bool ensureDepthHeap(uint32_t minimumBytes);

// GXM-accurate fragment input gathering: fills the fragment texture-state input (all inputs
// in GXP order, sampled flag) and gathers the sampler control words for the sampled inputs.
// Returns false when a required texture unit is not usable.
bool getDefaultTextureInfo(TextureInfo *outInfo);
bool gatherFragmentTextureState(uint32_t inputCount, const uint32_t *inputSampled,
	const uint32_t *inputTextureIndices, const uint32_t *inputIteratorBits,
	const uint32_t *inputSamplerBits, const uint32_t *inputWords,
	uint32_t legacySamplerCount, const uint32_t *legacyTextureIndices,
	const uint32_t *legacySamplerBits, const uint32_t *legacyIteratorBits,
	const uint32_t *legacyInputWords, const uint32_t *textureHandles,
	uint32_t textureUnitLimit, FragmentTextureStateInput &out,
	uint32_t controlWords[64]);
	// Patches a GXP constant-texture table into a constant block from the draw's texture
	// handles (fragment or vertex program texture slots).
	void patchConstantTextureRefs(uint32_t count, const uint32_t *dataWords,
		const uint32_t *textureWords, const uint32_t *textureHandles,
		uint32_t blockWords, uint32_t *block);
	bool ensureFboRenderTarget(uint32_t width, uint32_t height, uint32_t stridePixels,
		uint32_t msaaMode = 0u);
	void destroyFboRenderTarget();
	// Device-memory block allocation: try the requested attributes/alignment, then fall back
	// to PSP2 generic attributes + 4096 alignment (the combination PVRSRVAllocDeviceMem
	// accepts on this firmware).
	bool allocateBlock(uint32_t purpose, uint32_t size, uint32_t alignment,
		uint32_t flags, const char *name, DeviceMemAllocation *out);
	// Carves a view out of m_generalArena (16-byte aligned); views are never freed
	// individually, the arena is.
	bool carveArena(uint32_t size, uint32_t alignment, DeviceMemAllocation *view);
	// USSE code-block allocation: app USSE heaps (vertex 5 / fragment 4), NC attribute and
	// 4096-byte alignment first, then the USSE-code (0x400009) / generic attributes with
	// 16-byte alignment; sizes fall back preferred -> 16 KiB -> 8 KiB -> 4 KiB (the heaps
	// may reject large blocks).
	bool allocateUsseBlock(uint32_t purpose, uint32_t preferredSize, const char *name,
		DeviceMemAllocation *out);
	void destroyRenderTarget();
	void resetFrame();
	bool reserveStaging(uint32_t bytes, uint32_t alignment, GpuAddress *deviceAddress,
		void **cpuAddress);
	uint32_t nextHandle();
	BufferRecord *findBuffer(uint32_t handle);
	ProgramRecord *findProgram(uint32_t handle);
	bool buildFrameSubmission(const FrameProgramBundle &bundle,
		kick::Submission &submission);
	// Shared submission path for endFrame()/flushFrame(): builds the complete TA job,
	// submits it and waits for the completion token. Returns true when a kick was
	// submitted. Increments m_frameIndex (kick index), not the presented-frame count.
	// Submits ALL recorded program groups of the logical frame as up to two complete
	// scenes (the RT dataset budget). When the frame would need more scenes than that, the
	// colour clear is replaced by a CPU surface fill and the clear program group is dropped
	// so the remaining groups fit. Called by endFrame() and flushFrame().
	void submitPendingFrame(bool finalKick);
	bool submitRecordedFrame(bool lastKickOfFrame);
	void softwareClearBackBuffer();
	// The second complete scene of a frame (two program groups) is submitted from
	// present() instead of endFrame(): two Driver::submit calls back-to-back inside one
	// frame submission fault the GPU; submits separated by the app's frame boundary are
	// the supported pattern.
	void submitDeferredScene();
	void resetPendingFrameRecords();
	// Pipelined present (SgxlOptionsExt::pipelined_present + triple-buffered Display): the previous
	// frame's GPU work is waited at the current frame's first submit/flush instead of in
	// present(), so the app can record the next frame while the GPU executes the previous
	// one. Frame staging is double-buffered (record-time GPU-visible data); the per-frame
	// ProgramLayer heaps are reclaimed in preparePipelineFrame(), after that wait.
	void preparePipelineFrame();
	bool waitPipelineTokens();
	void waitParityKickTokens(uint32_t parity);
	// Waits only the tokens of frames BEFORE the one currently being recorded, which is what
	// the pipelined Display flip needs (the current frame's kick stays queued). Used by
	// present() when the overlap path deferred the previous-frame wait past endFrame.
	void waitPipelinePreviousForFlip();
	void waitPipelineForResourceWrite();
	void retirePipelineAfterWait(bool flushDisplay);
	// Submit-time staging rotation: when the pipeline is active, the PDS/DMA/
	// fragment-texture/uniform blocks are carved twice; frame parity selects which copy
	// submitRecordedFrame()/appendGroupToMultiSubmission() write. A cached-bundle frame can
	// therefore be assembled before the previous GPU frame (which last used the other copy).
	void selectSubmitStagingSlot(uint32_t parity);
	GpuAddress uniformFallbackAddress() const;
	// GL instancing (glDrawArraysInstanced / glDrawElementsInstanced and glVertexAttribDivisor):
	// expands the draw into one staged vertex stream (per-vertex attributes repeated for every
	// instance, divisor attributes advancing per instance) and one explicit index list, then
	// records it as a regular single-stream draw. The regular SGX single-stream/PDS path is
	// therefore untouched for non-instanced draws. Returns false (draw skipped, error logged)
	// when the expanded data does not fit the per-frame staging block or an attribute source
	// is invalid.
	bool recordInstancedDraw(DrawRecord &record, const DrawDesc &desc);
	bool tryMergeTriangleStrip(DrawRecord &record);
	bool appendMergedStrip(DrawRecord &prev, uint32_t first, uint32_t count);
	bool fastMergeTriangleStrip(const DrawDesc &desc);
	// Flushes and waits for any recorded/deferred draws before an object that they may
	// reference (FBO, texture, program) is released; prevents GPU use-after-free when an app
	// deletes an object mid-frame (e.g. right after a draw/readback).
	void flushPendingDrawsForRelease();
	uint32_t m_deferredPending;
	uint32_t m_deferredFirstDraw;
	uint32_t m_deferredDrawCount;
	uint32_t m_deferredClearValid;
	// Draw range of the kick currently being submitted inside m_draws.
	uint32_t m_kickFirstDraw;
	uint32_t m_kickDrawCount;
	uint32_t m_kickClearValid;
	// Clear bookkeeping used by the CPU fallback.
	uint32_t m_clearColourValid;
	float m_clearColour[4];
	uint32_t m_clearDrawIndex;
	uint32_t m_hasClearDrawGroup;
	bool fillClearColorTexture(uint32_t *outAddress, uint32_t *outWidth,
		uint32_t *outHeight);

	Driver *m_driver;
	Display *m_display;
	ProgramBundleProvider *m_provider;
	BackendCaps m_caps;
	uint32_t m_initialized;
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_frameIndex;
	uint32_t m_frameCount;
	// Performance counters (sgxlDebugGetFrameStats); cumulative until queried.
	uint32_t m_statsDrawCalls = 0u;
	uint32_t m_statsKicks = 0u;
	uint32_t m_statsPresents = 0u;
	uint64_t m_statsCpuSubmitUs = 0u;
	uint64_t m_statsGpuWaitUs = 0u;
	uint64_t m_statsBundleUs = 0u;
	uint64_t m_statsBeginFrameUs = 0u;
	uint64_t m_statsEndFrameUs = 0u;
	uint64_t m_statsPresentUs = 0u;
	uint64_t m_statsSubmitWaitUs = 0u;
	uint32_t m_submittedKicks;

	RenderTarget m_renderTarget;
	uint32_t m_renderTargetHandle;
	uint32_t m_renderTargetValid;
	// Off-screen (FBO) render-target dataset: lazily created for the active FBO surface.
	// The display dataset's dimensions/tiling cannot describe a different-sized surface.
	RenderTarget m_fboRenderTarget;
	uint32_t m_fboRenderTargetHandle;
	uint32_t m_fboRenderTargetValid;
	uint32_t m_fboRenderTargetWidth;
	uint32_t m_fboRenderTargetHeight;
	uint32_t m_fboRenderTargetStride;
	uint32_t m_fboRenderTargetMsaaMode;

	// Display MSAA mode (SceGxmMultisampleMode: 0 none, 1 2x, 2 4x) from BackendConfig.
	uint32_t m_msaaMode;
	// Packed S8D24 tiled depth/stencil surface (4 bytes per sample; display pitch x height,
	// scaled by the MSAA sample grid), allocated once per backend and referenced by kicks
	// that use depth. Identity CPU==GPU address (see docs/design/DEPTH_BUFFER.md).
	DeviceMemAllocation m_depthSurface;
	uint32_t m_depthHeapHandle;
	uint32_t m_depthSurfaceAddress;
	uint32_t m_depthZlsControl;
	uint32_t m_depthStencilAddress;  // separate S8 stencil plane (external surface)
	uint32_t m_depthStencilSize;
	uint32_t m_stencilZlsBits;       // SLOADEN|SSTOREEN
	uint32_t m_stencilFrameEnabled;
	uint32_t m_stencilCleared;
	uint32_t m_stencilClearedFramebuffer; // surface cleared by the fallback stencil clear (0 = display)
	uint32_t m_stencilClearedFull;        // 1 = clear covers the whole surface (not scissored)
	uint32_t m_stencilClearedKickPending; // reset m_stencilCleared after this clear kick submits
	uint32_t m_clearStencilValue;   // GL clear stencil value (background stencil, 8-bit)
	// GPU heap configuration from BackendConfig (0 = library default; auto-extend 0/1).
	uint32_t m_arenaHeapBytesCfg;
	uint32_t m_arenaHeapAutoExtendCfg;
	uint32_t m_arenaHeapSpilloverCfg;
	uint32_t m_depthHeapBytesCfg;
	uint32_t m_depthHeapAutoExtendCfg;
	uint32_t m_depthHeapSpilloverCfg;
	uint32_t m_textureHeapBytesCfg;
	uint32_t m_textureHeapAutoExtendCfg;
	uint32_t m_textureHeapSpilloverCfg;
	uint32_t m_textureHeapHandle;
	uint32_t m_depthFrameEnabled;
	DeviceMemAllocation m_frameStaging;
	uint32_t m_frameStagingUsed;
	// Pipelined present (SgxlOptionsExt::pipelined_present): per-frame staging is carved twice
	// (two halves); frame N records into one half while the GPU still reads the other.
	uint32_t m_pipelinePresent;
	uint32_t m_pipelineFramePrepared;   // provider heaps reclaimed + prev frame waited
	uint32_t m_pipelineHasPending;      // a presented frame's tokens await the next prepare
	uint32_t m_frameStagingParity;
	uint32_t m_frameStagingOffset;      // byte offset of the current frame's half
	uint32_t m_frameStagingPerFrameBytes;
	// Persistent sequential index lists in CDRAM: two 65536-entry uint16 lists (256 KiB).
	// List 0 holds 0..65535; list 1 holds 1..65535 (shifted by one). Non-indexed draws read
	// them directly instead of copying/synthesising an index list into USER_NC staging every
	// frame: first==0 uses list0 at offset 0, even first>0 uses list0 at first*2, odd first>0
	// uses list1 at (first-1)*2. Both addresses are 4-byte aligned (the VDM index-list
	// validation requirement) and the VDM reads indices first..first+count-1 from the VDM
	// field base>>1; without the shifted list odd first values would need a 2-byte-aligned
	// base. Runtime disable: SgxlOptionsExt::persistent_index = 0 (whole mechanism) or
	// SgxlOptionsExt::persistent_index_first = 0 (first>0 extension only). Falls back to
	// the cached-template + staging copy when the small CDRAM heap cannot be allocated.
	uint32_t m_persistentIndexHeapHandle;
	uint32_t m_persistentIndexGpu;
	uint32_t m_persistentIndexShiftGpu;
	uint32_t m_persistentIndexCapacity;
	uint32_t m_persistentIndexEnabled;
	uint32_t m_persistentIndexFirstEnabled;
	// PTLA texture-upload conversion staging (256 KiB): raw source-format rows are copied
	// here, then the 2D engine converts them into the A8B8G8R8 texture arena.
	DeviceMemAllocation m_uploadStaging;

	// ONE general-heap arena carved for frame staging + buffer memory + uniform + DMA
	// staging + GL buffers (fewer PVRSRVAllocDeviceMem calls: the hardware rejects a 9th
	// live general-heap allocation with OUT_OF_MEMORY despite free space).

	DeviceMemAllocation m_generalArena;
	// General arena GPU-heap backing (vendored libheap identity-mapped memblock); 0 when
	// the arena uses the PVRSRVAllocDeviceMem fallback path.
	uint32_t m_arenaHeapHandle;
	uint32_t m_arenaFromHeap;
	uint32_t m_arenaUsed;

	// ProgramLayer GPU heaps (owned here, configured through the bundle provider bridge).
	DeviceMemAllocation m_vertexUsseHeap;
	DeviceMemAllocation m_fragmentUsseHeap;
	DeviceMemAllocation m_vertexPdsHeap;
	DeviceMemAllocation m_fragmentPdsHeap;
	DeviceMemAllocation m_bufferMemory;
	DeviceMemAllocation m_uniformBuffer;
	DeviceMemAllocation m_pdsStagingBlock;
	// Fragment texture-state block staging (16 KiB per slot, token-owned like the PDS staging).
	DeviceMemAllocation m_fragmentTextureStateStaging;
	uint32_t m_fragmentTextureStateToken;
	uint32_t m_fragmentTextureStateStagedThisKick;   // 1 when this kick staged a fragment texture-state block
	DeviceMemAllocation m_dmaStagingBlock;   // per-frame uniform DMA block words
	DeviceMemAllocation m_fragmentDmaStagingBlock; // fragment-side uniform DMA block
	// Two-way submit staging copies (only the pipeline carves the second copy) plus the
	// active views above. selectSubmitStagingSlot() swaps the active views to the frame's
	// parity; a cached-bundle frame can write its half while the previous GPU frame reads
	// the other. Also a tiny permanent zero block used as the unbound-UBO fallback address
	// so that address is independent of the staging parity (and of the bundle-cache key).
	DeviceMemAllocation m_uniformBufferSlots[2];
	DeviceMemAllocation m_pdsStagingSlots[2];
	DeviceMemAllocation m_fragmentTextureStateSlots[2];
	DeviceMemAllocation m_dmaStagingSlots[2];
	DeviceMemAllocation m_fragmentDmaStagingSlots[2];
	DeviceMemAllocation m_uniformFallbackSlot;
	uint32_t m_submitStagingSlot;
	// 1 while the current submitPendingFrame() assembly takes the overlap path (cached
	// bundle, no previous-frame wait before assembly). Set per submit, never across frames.
	uint32_t m_overlapFrame;
	// Diagnostics for SgxlOptionsExt::kick_debug/cache_debug (zero/unused otherwise): wait time spent
	// inside this frame's submitPendingFrame (prepare waits on miss/non-overlap + 3rd-kick
	// wait) and the last frame's grouping/eligibility state for sgxl_overlap_log.txt.
	uint64_t m_frameSubmitWaitUs;
	uint32_t m_diagDraws;
	uint32_t m_diagAppGroups;
	uint32_t m_diagOneShot;
	uint32_t m_diagOverlapEligible;
	// Pixel last written into the solid clear-colour background texture; identical pixels
	// skip the write so an in-flight previous frame cannot observe a torn colour texture.
	uint32_t m_clearTexturePixel;
	uint32_t m_clearTexturePixelValid;
	// CPU-side cached template for the synthetic sequential index list of non-indexed
	// draws: generated once per (first, count) and memcpy'd into the per-frame staging span
	// with 32-bit stores instead of writing 16-bit indices into uncached memory one by one.
	uint16_t *m_sequentialIndexTemplate;
	uint32_t m_sequentialIndexTemplateCapacity;
	uint32_t m_sequentialIndexTemplateFirst;
	uint32_t m_sequentialIndexTemplateCount;
	void *m_defaultProvider;
	uint32_t m_defaultProviderReady;

	BufferRecord m_buffers[kg_maxBuffers];
	TextureRecord m_textures[kg_maxTextures];
	// Texture handles reported by the draw path (sampler units), per program group.
	static const uint32_t kg_maxTextureUnits = 16;
	Handle m_textureUnitHandles[kg_maxTextureUnits];
	ProgramRecord m_programs[kg_maxPrograms];
	FramebufferRecord m_framebuffers[kg_maxFramebuffers];
	uint8_t m_programPool[kg_programPoolBytes];
	uint32_t m_programPoolUsed;

	StateCache m_state;
	uint32_t m_stateValid;
	uint32_t m_boundProgram;
	uint32_t m_boundFramebuffer;
	// Monotonic draw epochs (see DrawRecord::m_stateEpoch/m_uniformEpoch): bumped by
	// applyState()/setQueryVisibility()/bindProgram() and by an actual uniform-content change
	// in setUniformData(). Never reset per frame; equality is all that matters.
	uint32_t m_stateEpoch;
	uint32_t m_uniformEpoch;

	// Surface that was bound when the frame's first command was recorded. The framebuffer
	// binding can be reset before the deferred kick assembly builds the bundles, so the
	// submit path must use the captured surface rather than the live binding.
	uint32_t m_frameSurfaceCaptured;
	uint32_t m_frameSurfaceIsFramebuffer;
	uint32_t m_frameSurfaceAddress;
	uint32_t m_frameSurfaceWidth;
	uint32_t m_frameSurfaceHeight;
	uint32_t m_frameSurfacePitch;
	// Colour surface format of the captured frame surface (0 = A8B8G8R8, 1 = F16F16F16F16, 2 = sRGB-on-A8, 3 = U8_R).
	uint32_t m_frameSurfaceColorFormat;
	// MSAA mode of the captured frame surface (display config, or the FBO's mode).
	uint32_t m_frameSurfaceMsaaMode;
	// Depth surface of the captured frame surface (per-FBO depth attachment); valid only when
	// m_frameSurfaceIsFramebuffer and the framebuffer has a depth attachment.
	uint32_t m_frameDepthValid;
	uint32_t m_frameDepthAddress;
	uint32_t m_frameDepthZlsControl;
	void captureFrameSurface();
	VertexAttributeDesc m_attributes[kg_maxVertexAttributes];
	uint32_t m_attributeCount;

	// Solid-colour texture sampled by the hardware background object: the GL clear
	// colour (the HW background object copies a texture, it is not a clear command).
	MemBlockAllocation m_clearTexture;
	DeviceMemAllocation m_clearTextureDev; // fallback when memblock GPU mapping fails
	uint32_t m_clearTextureValid;
	// Internal behavior mask passed to the bundle builders (fixed at 0xFD; see initialize()).
	uint32_t m_fixMask;

	ClearDesc m_clear;
	uint32_t m_clearValid;
	DrawRecord m_draws[kg_maxDraws];
	uint8_t m_drawUniformData[kg_maxDraws * kg_maxDrawUniformBytes];
	uint32_t m_drawCount;
	uint32_t m_missingBundleLogged;
	// Async kick tokens: tokens submitted for this logical frame (waited once by
	// present) and the tokens owning the DMA/PDS staging blocks being reused.
	static const uint32_t kg_maxFrameKickTokens = 16;
	uint32_t m_frameKickTokens[kg_maxFrameKickTokens];
	uint32_t m_frameKickTokenCount;
	// Per-staging-parity kick tokens: with the async display queue, frame N+2 reuses frame
	// N's staging half, so beginFrame waits the tokens of the frame that last used the
	// target parity (two frames back) before recording into it (PVR/GXM 2-deep swapchain).
	uint32_t m_parityKickTokens[2][kg_maxFrameKickTokens];
	uint32_t m_parityKickTokenCount[2];
	// Set when any draw in this frame renders to an off-screen framebuffer (FBO frames use
	// extra RT data/scene slots; the async queue falls back to a full wait for them).
	uint32_t m_frameUsedFramebuffer;
	// Index in m_frameKickTokens where the current logical frame's kicks start. Tokens
	// before it belong to frames whose buffers are still awaiting the pipelined flip;
	// present() waits exactly that prefix and keeps the current frame's kicks queued.
	uint32_t m_frameKickTokenStart;
	uint32_t m_dmaStagingToken;
	uint32_t m_fragmentDmaStagingToken;
	uint32_t m_pdsStagingToken;
	uint32_t m_frameSubmitted;
	uint32_t m_frameKickCount;
	uint32_t m_surfaceCleared; // a full-surface clear was submitted this frame
	uint32_t m_depthCleared;   // the frame's glClear includes the depth bit (skip ZLS load)
	uint32_t m_depthClearedFramebuffer; // surface cleared by that glClear (0 = display)
	uint32_t m_depthClearedFull;        // 1 = clear covered the whole depth surface
	uint32_t m_depthClearedKickPending; // reset m_depthCleared after this depth-clear kick submits
	float m_depthClearValue;          // glClearDepth for the current clear (1.0 default)
	uint32_t m_depthStoreRequired;    // explicit force-store (depth readback/alias active)
	uint32_t m_prevDepthFullClearOne; // previous display depth kick fully cleared to 1.0

	// Storage for the submission built from a FrameProgramBundle (must outlive submit()).
	kick::StateJobInput m_stateJobInput;
	kick::PrimitiveInput m_primitiveInputs[kg_maxDraws];
	// Multi-state kick scratch: one MTE state group per draw group (max kg_maxStatesPerKick)
	// plus the mutable state-word copies the groups point at.
	kick::StateJobInput m_multiStates[kick::kg_maxStatesPerKick];
	uint32_t m_multiStateWords[kick::kg_maxStatesPerKick][32];
	// One-shot frame assembly: ONE kick per logical frame with one state group per draw
	// and the clear program group first.
	uint32_t m_multiStateCount;
	uint32_t m_multiPrimitiveCount;
	uint32_t m_multiFrameActive;
	uint32_t m_groupSlotIndex;
	uint32_t m_pdsStagingUsed;
	uint32_t m_textureStagingUsed;
	// Content-verified client-array staging cache: a compact client span is copied once into
	// a persistent GPU-visible block plus a cached CPU shadow; later draws reuse the
	// persistent address when the compact layout and every source byte still match. Any
	// content mismatch disables that entry and falls back to the normal frame-staging copy,
	// so the persistent GPU copy is never rewritten while an in-flight frame reads it.
	// Enabled only with pipelined present and SgxlOptionsExt::client_stage_cache (default
	// off). Best-effort: heap/shadow allocation failure falls back silently.
	struct ClientStageCacheEntry
	{
		uint32_t m_valid;
		uint32_t m_stride;
		uint32_t m_totalBytes;
		uint32_t m_regionCount;
		uint32_t m_regionBytes[kg_maxVertexAttributes];
		uint32_t m_regionStagedOffsets[kg_maxVertexAttributes];
		uint32_t m_attrCount;
		uint32_t m_attrOffsets[kg_maxVertexAttributes];
		GpuAddress m_gpuAddress;
		uint32_t m_gpuOffset;
		uint32_t m_shadowOffset;
	};
	static const uint32_t kg_clientStageCacheEntries = 16u;
	// The OBJ bunny used by camera/illumination/skybox/models/blit is 30,576 vertices:
	// position+normal compact spans are ~734 KiB, so a 512 KiB budget would not cache it.
	// 1 MiB also covers illumination's plane+cube+sphere+bunny layouts (~800 KiB).
	static const uint32_t kg_clientStageCacheBytes = 1024u * 1024u;
	ClientStageCacheEntry m_clientStageCache[kg_clientStageCacheEntries];
	uint32_t m_clientStageCacheEntryCount;
	uint32_t m_clientStageCacheUsedBytes;
	uint8_t *m_clientStageShadow;
	DeviceMemAllocation m_clientStageCacheSlot; // client staging cache arena carve (1 MiB)
	GpuAddress m_clientStageCacheGpu;
	uint8_t *m_clientStageCacheCpu;
	uint32_t m_clientStageCacheEnabled;
	bool tryClientStageCache(const void *const *sources, const uint32_t *regionBytes,
		const uint32_t *stagedOffsets, uint32_t regionCount, uint32_t totalBytes,
		uint32_t stride, const uint32_t *attrOffsets, uint32_t attrCount,
		GpuAddress *outAddress);
	// 8x8 white placeholder bound for sampler units that have no texture at draw time, so an
	// unbound sampler produces white samples instead of an invalid/missing texture state
	// (which would skip the fragment texture block and fault the GPU). Created lazily.
	Handle m_defaultTexture;
	uint32_t m_defaultTextureValid;
	uint32_t m_stateSlotBase;
	uint32_t m_multiStateDrawIndex[kick::kg_maxStatesPerKick];
	// Backend-owned copy of the first program group's background object bundle: the
	// provider reuses its internal bundle for every build within the frame, so the kick
	// must reference a stable copy (otherwise the BG spec/EDM values belong to the last
	// built group and the driver's kick validation rejects the EDM address).
	uint8_t m_multiBackgroundBundle[256];
	kick::Submission m_multiSubmission;
	// SGX visibility-test query counters: 4 pixel cores x 128 dwords, carved once from the
	// USER_NC general arena (CPU-coherent, GPU-writable). See core/query_state.h.
	DeviceMemAllocation m_queryResultBuffer;
	// Visibility index/op applied to subsequently recorded draws (kNoCounterIndex = none).
	uint32_t m_queryVisibilityIndex;
	uint32_t m_queryVisibilityOp;
	// Bit per counter index: GPU work may still write that counter (set when a draw with the
	// counter is recorded or a kick carrying it is submitted; cleared after querySync()).
	uint32_t m_queryIndexOutstanding[query::kVisibilityStrideWords];
	// Appends one program group's state group(s) + primitives to m_multiSubmission
	// (one-shot frame assembly). Returns false on staging overflow.
	bool appendGroupToMultiSubmission(const FrameProgramBundle &bundle,
		const BundleFrameOutputPOD &output);
	// Query visibility helpers (query_state.h / render_backend.cpp).
	// True when any draw in [firstDraw, firstDraw+drawCount) carries a visibility counter.
	bool kickHasQueryVisibility(uint32_t firstDraw, uint32_t drawCount) const;
	// True when a recorded (not yet submitted) draw uses this counter index.
	bool queryIndexHasPendingDraws(uint32_t counterIndex) const;
	// Sets the kick's visibility result buffer/count and the SLC flush needed for coherent
	// visibility writes when the kick's draws carry query visibility state.
	void applyQueryKickFields(kick::Submission &submission, uint32_t firstDraw,
		uint32_t drawCount);
	// Clears the per-counter "GPU may still write this counter" flags after a full wait.
	void clearQueryOutstanding();
	// Multi-state (one-scene, per-draw MTE state) kicks: SgxlOptionsExt::multistate_kicks
	// (default on; 0 switches to the single-state stream).
	uint32_t m_multiStateEnabled;
};

} // namespace sgxl

#endif // SGXL_BACKEND_RENDER_BACKEND_H
