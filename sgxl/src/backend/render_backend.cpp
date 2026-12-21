#include <stdlib.h>
#include "backend/upload_convert.h"
#include "backend/index_scan.h"
#include <stdio.h>
#include <stdarg.h>
#include "backend/render_backend.h"
#include "utils/options.h"
#include "backend/vertex_staging.h"

#include "backend/draw_state_group.h"
#include "backend/pixel_readback.h"
#include "backend/program_bundle_provider_api.h"
#include "utils/mem.h"
#include "backend/texture_desc.h"

#include "backend/streams/kick_builder.h"
#include "backend/streams/vdm_encoder.h"
#include "shaders/fragment_texture_state.h"
#include "sgxl/enums.h"
#include "sgxl/sgxl_hw_formats.h"
#include "backend/gxm_constants.h"
#include "backend/hw_port/sgxptladefs.h"
#include "utils/dbg.h"
#include "utils/runtime_options.h"
#include "utils/tuning_options.h"
#include "utils/time.h"

#include <stdio.h>
#include <string.h>
#include "backend/half_float.h"

#include <math.h>
#include <kernel/dmacmgr.h>
#include <kernel.h>

// In-memory profiler for SGXL_OPTION_PROFILE (no file IO during timing).
#ifdef SGXL_OPTION_PROFILE
static uint64_t g_profBeginEndUs = 0u;
static uint64_t g_profRecordUs = 0u;
static uint64_t g_profRecordFrames = 0u;
static uint64_t g_profBuildSubUs = 0u;
static uint64_t g_profAppendUs = 0u;
static uint64_t g_profOneShotGroups = 0u;
static uint64_t g_profDriverSubmitUs = 0u;
static uint64_t g_profDriverSubmitCount = 0u;
static uint64_t g_profRecArr[64];
static uint64_t g_profEndArr[64];
static uint64_t g_profPresArr[64];
static uint32_t g_profArrN = 0u;
static uint64_t g_profGpuWaitUs = 0u;
static uint64_t g_profGpuFrames = 0u;
static uint64_t g_profClientCopyUs = 0u;
static uint64_t g_profClientCopyBytes = 0u;
static uint64_t g_profClientCopyCalls = 0u;
#endif

#ifdef SGXL_OPTION_THREADED_STAGING
// ---------------------------------------------------------------------------
// Optional persistent CPU worker pool (SGXL_OPTION_THREADED_STAGING): three kernel worker
// threads created once at first use (4 KiB stacks); a lwmutex publishes the job and event
// flags wake the workers/return completion. Used by the threaded client staging copy and
// the parallel client-cache verification. No kernel objects are created per frame.
// ---------------------------------------------------------------------------
namespace
{
// Word-wise exact byte compare used by the parallel client-cache verification. Mirrors
// clientSpanBytesEqual (which lives further down in a nested anonymous namespace) without
// depending on its linkage.
bool fastBytesEqual(const uint8_t *a, const uint8_t *b, uint32_t bytes)
{
	if (a == 0 || b == 0)
	{
		return bytes == 0u;
	}
	if ((((uintptr_t)a ^ (uintptr_t)b) & 3u) != 0u)
	{
		return memcmp(a, b, bytes) == 0;
	}
	while (bytes != 0u && (((uintptr_t)a & 3u) != 0u))
	{
		if (*a++ != *b++)
		{
			return false;
		}
		bytes--;
	}
	const uint32_t *wa = (const uint32_t *)a;
	const uint32_t *wb = (const uint32_t *)b;
	while (bytes >= 16u)
	{
		if (wa[0] != wb[0] || wa[1] != wb[1] || wa[2] != wb[2] || wa[3] != wb[3])
		{
			return false;
		}
		wa += 4;
		wb += 4;
		bytes -= 16u;
	}
	while (bytes >= 4u)
	{
		if (*wa++ != *wb++)
		{
			return false;
		}
		bytes -= 4u;
	}
	a = (const uint8_t *)wa;
	b = (const uint8_t *)wb;
	while (bytes != 0u)
	{
		if (*a++ != *b++)
		{
			return false;
		}
		bytes--;
	}
	return true;
}

constexpr uint32_t kCpuWorkers = 3u;
constexpr uint32_t kCpuWorkerAllBits = (1u << kCpuWorkers) - 1u;

struct CpuWorkerJob
{
	uint32_t m_kind;		// 0 = none, 2 = parallel memcpy, 3 = parallel compare
	uint32_t m_shutdown;
	uint8_t *m_copyDst;
	const uint8_t *m_copySrc;
	uint32_t m_copyBytes;
};

SceKernelLwMutexWork g_cpuWorkerLwMutex __attribute__((aligned(8)));
SceUID g_cpuWorkerStartEvf = -1;
SceUID g_cpuWorkerDoneEvf = -1;
SceUID g_cpuWorkerThreads[kCpuWorkers] = { -1, -1, -1 };
CpuWorkerJob g_cpuWorkerJob;
uint32_t g_cpuWorkerPoolStarted = 0u;
uint32_t g_cpuWorkerPending = 0u;
uint32_t g_cpuCompareMismatch[kCpuWorkers] = { 0u, 0u, 0u };

int cpuWorkerEntry(SceSize args, void *argp)
{
	(void)args;
	uint32_t index = 0u;
	if (argp != 0 && args >= sizeof(index))
	{
		index = *(const uint32_t *)argp;
	}
	if (index >= kCpuWorkers)
	{
		index = 0u;
	}
	const uint32_t bit = 1u << index;
	for (;;)
	{
		if (sceKernelWaitEventFlag(g_cpuWorkerStartEvf, bit,
				SCE_KERNEL_EVF_WAITMODE_OR | SCE_KERNEL_EVF_WAITMODE_CLEAR_PAT,
				0, 0) < 0)
		{
			break;
		}
		CpuWorkerJob job;
		sceKernelLockLwMutex(&g_cpuWorkerLwMutex, 1, 0);
		job = g_cpuWorkerJob;
		sceKernelUnlockLwMutex(&g_cpuWorkerLwMutex, 1);
		if (job.m_shutdown != 0u)
		{
			break;
		}
		if (job.m_kind == 3u && job.m_copyDst != 0 && job.m_copySrc != 0 &&
			job.m_copyBytes != 0u)
		{
			const uint32_t chunk = (job.m_copyBytes + 3u) / 4u;
			const uint32_t begin = index * chunk;
			uint32_t end = begin + chunk;
			if (end > job.m_copyBytes)
			{
				end = job.m_copyBytes;
			}
			g_cpuCompareMismatch[index] = (begin < end &&
				!fastBytesEqual(job.m_copySrc + begin,
					job.m_copyDst + begin, end - begin)) ? 1u : 0u;
		}
		else if (job.m_kind == 2u && job.m_copyDst != 0 && job.m_copySrc != 0 &&
			job.m_copyBytes != 0u)
		{
			const uint32_t chunk = (job.m_copyBytes + 3u) / 4u;
			const uint32_t begin = index * chunk;
			uint32_t end = begin + chunk;
			if (end > job.m_copyBytes)
			{
				end = job.m_copyBytes;
			}
			if (begin < end)
			{
				memcpy(job.m_copyDst + begin, job.m_copySrc + begin, end - begin);
			}
		}
		sceKernelSetEventFlag(g_cpuWorkerDoneEvf, bit);
	}
	return 0;
}

bool cpuWorkerPoolStart()
{
	if (g_cpuWorkerPoolStarted != 0u)
	{
		return true;
	}
	if (sceKernelCreateLwMutex(&g_cpuWorkerLwMutex, "sgxlWorkerLock", 0u, 0, 0) < 0)
	{
		return false;
	}
	g_cpuWorkerStartEvf = sceKernelCreateEventFlag("sgxlWorkerStart",
		SCE_KERNEL_EVF_ATTR_MULTI, 0u, 0);
	g_cpuWorkerDoneEvf = sceKernelCreateEventFlag("sgxlWorkerDone",
		SCE_KERNEL_EVF_ATTR_MULTI, 0u, 0);
	if (g_cpuWorkerStartEvf < 0 || g_cpuWorkerDoneEvf < 0)
	{
		return false;
	}
	for (uint32_t i = 0u; i < kCpuWorkers; i++)
	{
		g_cpuWorkerThreads[i] = sceKernelCreateThread("sgxlWorker",
			cpuWorkerEntry, SCE_KERNEL_DEFAULT_PRIORITY_USER, 0x1000u, 0, 0, 0);
		if (g_cpuWorkerThreads[i] < 0)
		{
			return false;
		}
	}
	for (uint32_t i = 0u; i < kCpuWorkers; i++)
	{
		uint32_t index = i;
		if (sceKernelStartThread(g_cpuWorkerThreads[i], sizeof(index), &index) < 0)
		{
			return false;
		}
	}
	g_cpuWorkerPoolStarted = 1u;
	return true;
}

// Parallel copy using 3 workers + the calling thread (4 chunks). Returns false when the
// range is too small to amortise the event-flag handoff (caller falls back to memcpy).
bool cpuCopyPoolSubmit(uint8_t *dst, const uint8_t *src, uint32_t bytes)
{
	if (dst == 0 || src == 0 || bytes < 32u * 1024u)
	{
		return false;
	}
	if (!cpuWorkerPoolStart())
	{
		return false;
	}
	if (g_cpuWorkerPending != 0u)
	{
		(void)sceKernelWaitEventFlag(g_cpuWorkerDoneEvf, kCpuWorkerAllBits,
			SCE_KERNEL_EVF_WAITMODE_AND | SCE_KERNEL_EVF_WAITMODE_CLEAR_ALL,
			0, 0);
		g_cpuWorkerPending = 0u;
	}
	sceKernelLockLwMutex(&g_cpuWorkerLwMutex, 1, 0);
	g_cpuWorkerJob.m_kind = 2u;
	g_cpuWorkerJob.m_shutdown = 0u;
	g_cpuWorkerJob.m_copyDst = dst;
	g_cpuWorkerJob.m_copySrc = src;
	g_cpuWorkerJob.m_copyBytes = bytes;
	sceKernelUnlockLwMutex(&g_cpuWorkerLwMutex, 1);
	g_cpuWorkerPending = 1u;
	sceKernelSetEventFlag(g_cpuWorkerStartEvf, kCpuWorkerAllBits);
	const uint32_t chunk = (bytes + 3u) / 4u;
	const uint32_t mainBegin = 3u * chunk;
	if (mainBegin < bytes)
	{
		memcpy(dst + mainBegin, src + mainBegin, bytes - mainBegin);
	}
	(void)sceKernelWaitEventFlag(g_cpuWorkerDoneEvf, kCpuWorkerAllBits,
		SCE_KERNEL_EVF_WAITMODE_AND | SCE_KERNEL_EVF_WAITMODE_CLEAR_ALL,
		0, 0);
	g_cpuWorkerPending = 0u;
	return true;
}

// Parallel exact byte comparison (3 workers + calling thread). Used by the persistent client
// staging cache so verifying unchanged arrays is cheaper than recopying them.
bool cpuComparePoolEqual(const uint8_t *a, const uint8_t *b, uint32_t bytes)
{
	if (a == 0 || b == 0)
	{
		return false;
	}
	if (bytes < 32u * 1024u)
	{
		return fastBytesEqual(a, b, bytes);
	}
	if (!cpuWorkerPoolStart())
	{
		return fastBytesEqual(a, b, bytes);
	}
	if (g_cpuWorkerPending != 0u)
	{
		(void)sceKernelWaitEventFlag(g_cpuWorkerDoneEvf, kCpuWorkerAllBits,
			SCE_KERNEL_EVF_WAITMODE_AND | SCE_KERNEL_EVF_WAITMODE_CLEAR_ALL,
			0, 0);
		g_cpuWorkerPending = 0u;
	}
	sceKernelLockLwMutex(&g_cpuWorkerLwMutex, 1, 0);
	g_cpuWorkerJob.m_kind = 3u;
	g_cpuWorkerJob.m_shutdown = 0u;
	g_cpuWorkerJob.m_copyDst = const_cast<uint8_t *>(a);
	g_cpuWorkerJob.m_copySrc = b;
	g_cpuWorkerJob.m_copyBytes = bytes;
	sceKernelUnlockLwMutex(&g_cpuWorkerLwMutex, 1);
	g_cpuWorkerPending = 1u;
	sceKernelSetEventFlag(g_cpuWorkerStartEvf, kCpuWorkerAllBits);
	const uint32_t chunk = (bytes + 3u) / 4u;
	const uint32_t mainBegin = 3u * chunk;
	bool mainEqual = true;
	if (mainBegin < bytes)
	{
		mainEqual = fastBytesEqual(a + mainBegin, b + mainBegin, bytes - mainBegin);
	}
	(void)sceKernelWaitEventFlag(g_cpuWorkerDoneEvf, kCpuWorkerAllBits,
		SCE_KERNEL_EVF_WAITMODE_AND | SCE_KERNEL_EVF_WAITMODE_CLEAR_ALL,
		0, 0);
	g_cpuWorkerPending = 0u;
	return mainEqual && g_cpuCompareMismatch[0] == 0u &&
		g_cpuCompareMismatch[1] == 0u && g_cpuCompareMismatch[2] == 0u;
}

void cpuWorkerPoolWait()
{
	if (g_cpuWorkerPending == 0u)
	{
		return;
	}
	(void)sceKernelWaitEventFlag(g_cpuWorkerDoneEvf, kCpuWorkerAllBits,
		SCE_KERNEL_EVF_WAITMODE_AND | SCE_KERNEL_EVF_WAITMODE_CLEAR_ALL,
		0, 0);
	g_cpuWorkerPending = 0u;
}

void cpuWorkerPoolShutdown()
{
	if (g_cpuWorkerPoolStarted == 0u)
	{
		return;
	}
	cpuWorkerPoolWait();
	sceKernelLockLwMutex(&g_cpuWorkerLwMutex, 1, 0);
	g_cpuWorkerJob.m_shutdown = 1u;
	sceKernelUnlockLwMutex(&g_cpuWorkerLwMutex, 1);
	sceKernelSetEventFlag(g_cpuWorkerStartEvf, kCpuWorkerAllBits);
	for (uint32_t i = 0u; i < kCpuWorkers; i++)
	{
		if (g_cpuWorkerThreads[i] >= 0)
		{
			SceInt32 exitStatus = 0;
			SceUInt32 timeoutUs = 0u;
			sceKernelWaitThreadEnd(g_cpuWorkerThreads[i], &exitStatus, &timeoutUs);
			g_cpuWorkerThreads[i] = -1;
		}
	}
	if (g_cpuWorkerStartEvf >= 0) { sceKernelDeleteEventFlag(g_cpuWorkerStartEvf); g_cpuWorkerStartEvf = -1; }
	if (g_cpuWorkerDoneEvf >= 0) { sceKernelDeleteEventFlag(g_cpuWorkerDoneEvf); g_cpuWorkerDoneEvf = -1; }
	sceKernelDeleteLwMutex(&g_cpuWorkerLwMutex);
	g_cpuWorkerPoolStarted = 0u;
}
} // namespace
#endif // SGXL_OPTION_THREADED_STAGING

namespace sgxl {

// Uniform buffer layout: 32 x 512 B snapshot slots (16 per-state + 16 build-time) for programs
// with <=512 B default UB, followed by 16 x 4096 B live slots for programs with larger default
// UB. The live slots MUST NOT alias the snapshot slots: overwriting the merged clear's
// 80 B Jvjp snapshot at slot 0 with a later >512 B group's uniform data would give the
// clear w=0 clip coordinates and fault the GPU.
static const uint32_t kg_snapshotUniformBytes = 32u * RenderBackend::kg_maxDrawUniformBytes;
static const uint32_t kg_liveUniformSlotBytes = RenderBackend::kg_maxUniformBytes;
static const uint32_t kg_liveUniformBytes =
	kick::kg_maxStatesPerKick * kg_liveUniformSlotBytes;
static const uint32_t kg_uniformBufferBytes = kg_snapshotUniformBytes + kg_liveUniformBytes;

namespace {
// Depth ZLS force-bit policy (SgxlOptions::force_depth_store / SgxlOptionsExt::zls_mode):
//   0: legacy force bits (force-store always; force-load unless the kick fully clears depth)
//   1: drop FORCE_STORE (keep FORCE_LOAD policy)
//   2: drop FORCE_LOAD (keep FORCE_STORE)
//   3: drop both force bits (best MSAA performance)
//   4: automatic policy (default) - lazy store only for consecutive full clears to depth 1.0
//      (the common app pattern), force store otherwise; see buildFrameSubmission().
// SgxlOptions::force_depth_store (the STORE_DEPTH_STENCIL analog) forces mode 0 for depth
// persistence/readback and takes precedence over zls_mode.
uint32_t readPerfZlsMode()
{
	if (runtime::options().force_depth_store != 0)
	{
		return 0u;
	}
	const int32_t requested = runtime::ext().zls_mode;
	if (requested >= 0 && requested <= 4)
	{
		return (uint32_t)requested;
	}
	SGXL_LOG_WARN("sgxl::RenderBackend: SgxlOptionsExt.zls_mode=%d invalid; using automatic (4)",
		(int)requested);
	return 4u;
}

// Legacy frame-level depth-enable rule (SgxlOptionsExt::legacy_depth_rule): any draw with
// depthState[0] != 0 attaches the depth surface, including the colour-only clear triangle.
// Off by default; the fixed rule keeps the colour-only clear triangle depth-free.
bool readPerfLegacyDepthFlag()
{
	return runtime::ext().legacy_depth_rule != 0;
}

// Texture row pitch: tight RGBA8 layout (width * 4 bytes); no padding.
uint32_t alignTexturePitch32(uint32_t width)
{
	return width * 4u;
}

// SGX swizzled texture layout for power-of-two dimensions: texels are stored in Morton
// order with the y bit of each level in the even bit and the x bit in the odd bit
// (PVR eurasiacon/common/twiddle.c TwiddleCoord / TwiddleSmallTexture32bpp).
uint32_t swizzledTexelIndex(uint32_t x, uint32_t y, uint32_t log2Dim)
{
	uint32_t index = 0u;
	for (uint32_t bit = 0u; bit < log2Dim; bit++)
	{
		index |= ((y >> bit) & 1u) << (2u * bit);
		index |= ((x >> bit) & 1u) << (2u * bit + 1u);
	}
	return index;
}

// Compressed block layout (ETC1/DXT): the hardware swizzles block-compressed textures per the
// PVR twiddle rules (eurasiacon/common/twiddle.c DeTwiddleAddressETC1): blocks are grouped into
// tiles of min(4, GetTileSize(blocksX, blocksY)) blocks (so at most 4x4 blocks = 16x16 pixels),
// the tiles are stored linearly and block coordinates inside a tile are Morton-interleaved
// (HybridTwiddleBlockCoord: y bit i -> bit 2i, x bit i -> bit 2i+1). Returns the element index
// (in blocks) of compressed block (blockX, blockY).
uint32_t compressedBlockIndex(uint32_t blockX, uint32_t blockY, uint32_t blocksX,
	uint32_t blocksY)
{
	const uint32_t minBlocks = blocksX < blocksY ? blocksX : blocksY;
	uint32_t tileSize = 2u;
	if (minBlocks >= 4u) { tileSize = 4u; }
	else if (minBlocks == 1u) { tileSize = 1u; }
	const uint32_t tilesX = (blocksX + tileSize - 1u) / tileSize;
	const uint32_t tileX = blockX / tileSize;
	const uint32_t tileY = blockY / tileSize;
	const uint32_t tileIndex = tileY * tilesX + tileX;
	const uint32_t inTileX = blockX - tileX * tileSize;
	const uint32_t inTileY = blockY - tileY * tileSize;
	uint32_t within = 0u;
	for (uint32_t bit = 0u; bit < 2u; bit++)
	{
		within |= ((inTileY >> bit) & 1u) << (2u * bit);
		within |= ((inTileX >> bit) & 1u) << (2u * bit + 1u);
	}
	return tileIndex * tileSize * tileSize + within;
}

// Non-power-of-two ETC1 uses the native SWIZZLED_ARBITRARY upload layout (see
// etc1ArbitraryLayout/swizzleEtc1ArbitraryLevel in texture_desc.cpp). The other native
// compressed formats keep the power-of-two SWIZZLED layout.
bool isEtc1ArbitraryTexture(const TextureDesc &desc)
{
	return desc.m_target == GL_TEXTURE_2D &&
		desc.m_internalFormat == GL_ETC1_RGB8_OES /* GL_ETC1_RGB8_OES */ &&
		etc1ArbitraryLayout(desc.m_width, desc.m_height);
}

// GL_EXT_packed_float helpers: encode a positive float into the SGX mini-float layouts used by
// the F11F11F10 hardware format (s0e5m6 for R/G, s0e5m5 for B; bias 15, no sign support needed
// for the colour render-target path).
uint32_t encodeMiniFloat(float value, uint32_t mantissaBits)
{
	if (!(value > 0.0f))
	{
		return 0u;
	}
	int exponent = 0;
	const float fraction = frexpf(value, &exponent);
	int e = exponent - 1;
	float normalized = fraction * 2.0f; // [1, 2)
	while (normalized >= 2.0f)
	{
		normalized *= 0.5f;
		e++;
	}
	if (e < -15)
	{
		return 0u;
	}
	if (e > 15)
	{
		e = 15;
		normalized = 2.0f - 1.0f / (float)(1u << mantissaBits);
	}
	uint32_t mantissa = (uint32_t)((normalized - 1.0f) * (float)(1u << mantissaBits) + 0.5f);
	if (mantissa >= (1u << mantissaBits))
	{
		mantissa = 0u;
		e++;
		if (e > 15)
		{
			e = 15;
			mantissa = (1u << mantissaBits) - 1u;
		}
	}
	return ((uint32_t)(e + 15) << mantissaBits) | mantissa;
}

uint32_t encodeMiniFloat11(float value) { return encodeMiniFloat(value, 6u); }
uint32_t encodeMiniFloat10(float value) { return encodeMiniFloat(value, 5u); }

// Expand one GL upload texel into A8B8G8R8 (the backend's texture format).
float halfBitsToFloatValue(uint16_t half)
{
	const uint32_t sign = (uint32_t)(half & 0x8000u) << 16u;
	const uint32_t exponent = (half >> 10u) & 0x1Fu;
	uint32_t mantissa = half & 0x3FFu;
	uint32_t bits = 0u;
	if (exponent == 0u)
	{
		if (mantissa == 0u)
		{
			bits = sign;
		}
		else
		{
			int32_t shift = 0;
			while ((mantissa & 0x400u) == 0u) { mantissa <<= 1u; shift++; }
			mantissa &= 0x3FFu;
			bits = sign | ((uint32_t)(127 - 15 - shift) << 23u) | (mantissa << 13u);
		}
	}
	else if (exponent == 31u)
	{
		bits = sign | 0x7F800000u | (mantissa << 13u);
	}
	else
	{
		bits = sign | ((exponent + 127u - 15u) << 23u) | (mantissa << 13u);
	}
	float value = 0.0f;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

bool expandUploadTexel(uint32_t format, uint32_t type, const uint8_t *pixel, uint8_t out[4])
{
	auto expand5 = [](uint32_t v) { return (uint8_t)((v << 3u) | (v >> 2u)); };
	auto expand6 = [](uint32_t v) { return (uint8_t)((v << 2u) | (v >> 4u)); };
	auto expand4 = [](uint32_t v) { return (uint8_t)((v << 4u) | v); };
	if (type == GL_FLOAT || type == GL_HALF_FLOAT || type == GL_HALF_FLOAT_OES)
	{
		// GL_OES_texture_float / GL_OES_texture_half_float: convert to 8-bit A8B8G8R8.
		const uint32_t components = (format == GL_RGBA || format == GL_BGRA ||
			format == GL_ABGR_EXT) ? 4u : (format == GL_RGB ? 3u
			: (format == GL_LUMINANCE_ALPHA ? 2u : 1u));
		const uint32_t componentBytes = type == GL_FLOAT ? 4u : 2u;
		float rgba[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
		for (uint32_t c = 0; c < components; c++)
		{
			if (type == GL_FLOAT)
			{
				memcpy(&rgba[c], pixel + c * 4u, sizeof(float));
			}
			else
			{
				uint16_t half = (uint16_t)(pixel[c * 2u] | (pixel[c * 2u + 1u] << 8u));
				rgba[c] = halfBitsToFloatValue(half);
			}
		}
		(void)componentBytes;
		float outR = rgba[0], outG = rgba[1], outB = rgba[2], outA = rgba[3];
		if (format == GL_LUMINANCE) { outG = outB = outR; outA = 1.0f; }
		else if (format == GL_ALPHA) { outR = outG = outB = 0.0f; outA = rgba[0]; }
		else if (format == GL_LUMINANCE_ALPHA) { outG = outB = outR; outA = rgba[1]; }
		else if (format == GL_RGB) { outA = 1.0f; }
		auto toByte = [](float value)
		{
			if (value <= 0.0f) { return (uint8_t)0; }
			if (value >= 1.0f) { return (uint8_t)255; }
			return (uint8_t)(value * 255.0f + 0.5f);
		};
		if (format == GL_ABGR_EXT) // float channel order
		{
			out[0] = toByte(rgba[3]);
			out[1] = toByte(rgba[2]);
			out[2] = toByte(rgba[1]);
			out[3] = toByte(rgba[0]);
			return true;
		}
		out[0] = toByte(outR);
		out[1] = toByte(outG);
		out[2] = toByte(outB);
		out[3] = toByte(outA);
		return true;
	}
	switch (type)
	{
	case GL_UNSIGNED_SHORT_5_6_5:
	{
		const uint32_t packed = (uint32_t)pixel[0] | ((uint32_t)pixel[1] << 8u);
		out[0] = expand5((packed >> 11u) & 0x1Fu);
		out[1] = expand6((packed >> 5u) & 0x3Fu);
		out[2] = expand5(packed & 0x1Fu);
		out[3] = 0xFFu;
		return true;
	}
	case GL_UNSIGNED_SHORT_4_4_4_4:
	{
		const uint32_t packed = (uint32_t)pixel[0] | ((uint32_t)pixel[1] << 8u);
		out[0] = expand4((packed >> 12u) & 0xFu);
		out[1] = expand4((packed >> 8u) & 0xFu);
		out[2] = expand4((packed >> 4u) & 0xFu);
		out[3] = expand4(packed & 0xFu);
		return true;
	}
	case GL_UNSIGNED_SHORT_5_5_5_1:
	{
		const uint32_t packed = (uint32_t)pixel[0] | ((uint32_t)pixel[1] << 8u);
		out[0] = expand5((packed >> 11u) & 0x1Fu);
		out[1] = expand5((packed >> 6u) & 0x1Fu);
		out[2] = expand5((packed >> 1u) & 0x1Fu);
		out[3] = (packed & 1u) != 0u ? 0xFFu : 0u;
		return true;
	}
	default: break;
	}
	if (type != GL_UNSIGNED_BYTE)
	{
		return false;
	}
	switch (format)
	{
	case GL_RGBA:
		out[0] = pixel[0]; out[1] = pixel[1]; out[2] = pixel[2]; out[3] = pixel[3];
		return true;
	case GL_RGB:
		out[0] = pixel[0]; out[1] = pixel[1]; out[2] = pixel[2]; out[3] = 0xFFu;
		return true;
	case GL_LUMINANCE:
		out[0] = pixel[0]; out[1] = pixel[0]; out[2] = pixel[0]; out[3] = 0xFFu;
		return true;
	case GL_ALPHA:
		out[0] = 0u; out[1] = 0u; out[2] = 0u; out[3] = pixel[0];
		return true;
	case GL_LUMINANCE_ALPHA:
		out[0] = pixel[0]; out[1] = pixel[0]; out[2] = pixel[0]; out[3] = pixel[1];
		return true;
	case GL_BGRA: // GL_EXT_texture_format_BGRA8888
		out[0] = pixel[2]; out[1] = pixel[1]; out[2] = pixel[0]; out[3] = pixel[3];
		return true;
	case GL_ABGR_EXT:
		out[0] = pixel[3]; out[1] = pixel[2]; out[2] = pixel[1]; out[3] = pixel[0];
		return true;
	default:
		return false;
	}
}

uint32_t uploadFormatBytesPerPixel(uint32_t format, uint32_t type)
{
	switch (type)
	{
	case GL_UNSIGNED_SHORT_5_6_5: case GL_UNSIGNED_SHORT_4_4_4_4: case GL_UNSIGNED_SHORT_5_5_5_1: return 2u;
	default: break;
	}
	uint32_t components = 0u;
	switch (format)
	{
	case GL_RGBA: components = 4u; break;
	case GL_RGB: components = 3u; break;
	case GL_LUMINANCE: case GL_ALPHA: components = 1u; break;
	case GL_LUMINANCE_ALPHA: components = 2u; break;
	case GL_BGRA: case GL_ABGR_EXT: components = 4u; break;
	default: return 0u;
	}
	if (type == GL_UNSIGNED_BYTE) { return components; }
	if (type == GL_FLOAT) { return components * 4u; }
	if (type == GL_HALF_FLOAT || type == GL_HALF_FLOAT_OES) { return components * 2u; } // GL_HALF_FLOAT(_OES)
	return 0u;
}

// GL draw mode -> VDM primitive type. The front end expands quads/strips/fans to triangle
// lists; native line/point modes keep their primitive type here so the kick tells the TA
// what to assemble (streams::PrimitiveType values, 0 = triangles).
// ISP control-word A object type (bits [18:15]); PVR aui32GLESPrimToISPPrim / ISPA_OBJTYPE_*.
uint32_t backendIspObjectType(uint32_t glMode, uint32_t pointSprite, uint32_t pointSpriteUv10,
	uint32_t polygonMode)
{
	const uint32_t kgGlPoints = GL_POINTS;
	const uint32_t kgGlLines = GL_LINES;
	const uint32_t kgGlLineStrip = GL_LINE_STRIP;
	const uint32_t kgGlLineLoop = GL_LINE_LOOP;
	switch (glMode)
	{
	case kgGlLines:
	case kgGlLineStrip:
	case kgGlLineLoop: return SGXL_GXM_POLYGON_MODE_LINE;
	case kgGlPoints:
		// PVR aui32GLESPrimToISPPrim: plain points use OBJTYPE_SPRITEUV (3); with
		// GL_OES_point_sprite enabled the primitive type becomes GLES1_PRIMTYPE_SPRITE and
		// the ISP object type becomes OBJTYPE_SPRITE01UV (4). The SPRITEUV/sprite switch is
		// what makes the ISP produce per-point SPRITECOORD UVs for the pixel program.
		if (pointSprite != 0u)
		{
			// GL1 GL_OES_point_sprite samples its texture with V=0 at the point's bottom
			// edge (POINT_10UV); GL2 gl_PointCoord uses the GLSL ES upper-left origin,
			// which POINT_01UV provides.
			return pointSpriteUv10 != 0u ? SGXL_GXM_POLYGON_MODE_POINT_10UV
				: SGXL_GXM_POLYGON_MODE_POINT_01UV;
		}
		return SGXL_GXM_POLYGON_MODE_POINT;
	default:
		// GL1 glPolygonMode (VitaGL uses GXM TRIANGLE_LINE / TRIANGLE_POINT for polygons):
		// triangle primitives render as wireframe/points when the polygon mode says so; the
		// ISP object type encodes the GXM polygon mode bits directly. GL_FILL (or any
		// non-polygon mode value) keeps OBJTYPE_TRI (TRIANGLE_FILL).
		if (polygonMode == GL_LINE)
		{
			return SGXL_GXM_POLYGON_MODE_TRIANGLE_LINE;
		}
		if (polygonMode == GL_POINT)
		{
			return SGXL_GXM_POLYGON_MODE_TRIANGLE_POINT;
		}
		return 0u;                     // OBJTYPE_TRI (TRIANGLE_FILL)
	}
}

// Grouping class: draws of different ISP object types (including polygon mode) must live in
// different MTE state groups.
uint32_t backendPrimitiveClass(uint32_t glMode, uint32_t pointSprite,
	uint32_t pointSpriteUv10, uint32_t polygonMode)
{
	return backendIspObjectType(glMode, pointSprite, pointSpriteUv10, polygonMode);
}

uint32_t backendPrimitiveType(uint32_t glMode)
{
	const uint32_t kgGlPoints = 0x0000u;
	const uint32_t kgGlLines = 0x0001u;
	const uint32_t kgGlLineStrip = 0x0003u;
	const uint32_t kgGlTriangleStrip = GL_TRIANGLE_STRIP;
	const uint32_t kgGlTriangleFan = GL_TRIANGLE_FAN;
	switch (glMode)
	{
	case kgGlPoints: return streams::kPrimitivePoints;
	case kgGlLines: return streams::kPrimitiveLines;
	case kgGlLineStrip: return streams::kPrimitiveLineStrip;
	case kgGlTriangleStrip: return streams::kPrimitiveTriangleStrip;
	case kgGlTriangleFan: return streams::kPrimitiveTriangleFan;
	default: return streams::kPrimitiveTriangles;
	}
}

// SCE_HEAP_OPT_MEMBLOCK_TYPE_* values for the vendored libheap heaps:
// 1 = uncached main memory, 2 = CDRAM, 3 = physically-continuous uncached main memory.
const uint32_t kMemblockTypeUserNc = 1u;
const uint32_t kMemblockTypeCdram = 2u;
const uint32_t kMemblockTypePhycont = 3u;
// Spillover chains when enabled. The arena is CPU/GPU shared staging and starts in USER_NC
// (~8% faster draws than CDRAM staging), spilling to CDRAM then PHYCONT. The depth heap
// holds GPU ZLS surfaces and starts in CDRAM, spilling to USER_NC then PHYCONT. The
// texture heap is GPU-sampled texture storage and starts in CDRAM, spilling to USER_NC
// then PHYCONT.
const uint32_t kArenaSpilloverTypes[2] = { kMemblockTypeCdram, kMemblockTypePhycont };
const uint32_t kDepthSpilloverTypes[2] = { kMemblockTypeUserNc, kMemblockTypePhycont };
const uint32_t kTextureSpilloverTypes[2] = { kMemblockTypeUserNc, kMemblockTypePhycont };
} // namespace

namespace {

void zeroBytes(void *memory, uint32_t size)
{
	// Hot: FrameKickBundle (4.6 KB), BundleFrameOutputPOD and input PODs are zeroed every
	// frame/group. stdlib memset is NEON-optimised and handles the same unaligned/small
	// sizes.
	if (memory != 0 && size != 0u)
	{
		memset(memory, 0, size);
	}
}

// ---------------------------------------------------------------------------
// Client-array staging regions
// ---------------------------------------------------------------------------
// The ProgramLayer bundle fetches every attribute from ONE stream base with one shared
// stride. GL client arrays can be interleaved (position/colour in one struct) or separate
// tightly packed arrays. Staging one span from the lowest client pointer to the highest
// end would copy the unrelated memory between separate arrays (for the OBJ models pos and
// normals are allocated apart from the texcoord array: ~245 KB extra per bunny draw) and
// assume the allocations are adjacent. The actual byte ranges are coalesced instead:
// overlapping/interleaved attributes share one region/copy, separate arrays are copied
// tightly and get per-attribute offsets inside their own staged region.
// Draw-epoch fast path (SgxlOptionsExt::state_epoch_fast_path): consecutive records whose
// draw-time epochs match skip the state/uniform snapshot memcmps in the group scan and state
// batching.
bool stateEpochFastPathEnabled()
{
	return runtime::ext().state_epoch_fast_path != 0;
}

// Submit-overlap switch (SgxlOptionsExt::overlap_submit): enabled by default when the
// pipeline is active; without a bundle-cache hit the overlap path falls back to waiting
// for the previous frame before assembly.
bool overlapSubmitEnabled()
{
	return runtime::ext().overlap_submit != 0;
}

// Overlap/cache diagnostics (SgxlOptionsExt::cache_debug): per-frame logging to
// ux0:data/sgxl_overlap_log.txt (endFrame wait inside submit, grouping and overlap
// eligibility). The bundle provider writes its own hit/miss log under the same option.
bool overlapDebugEnabled()
{
	return runtime::ext().cache_debug != 0;
}

uint32_t g_overlapDebugLines = 0u;

void overlapDebugLog(const char *fmt, ...)
{
	static FILE *s_file = 0;
	static int s_tried = 0;
	if (!s_tried)
	{
		s_tried = 1;
		if (overlapDebugEnabled())
		{
			dbg::warnFileWrite("ux0:data/sgxl_overlap_log.txt", "overlap/cache diagnostics");
			s_file = fopen("ux0:data/sgxl_overlap_log.txt", "wb");
		}
	}
	if (s_file == 0 || g_overlapDebugLines >= 400u)
	{
		return;
	}
	g_overlapDebugLines++;
	va_list args;
	va_start(args, fmt);
	vfprintf(s_file, fmt, args);
	va_end(args);
	fputc('\n', s_file);
	fflush(s_file);
}

// Client-array staging cache switch (SgxlOptionsExt::client_stage_cache, default off):
// verifying the 734 KiB bunny span (source + cached shadow = 1.47 MB) costs more than the
// USER_NC staging copy it replaces, so the cache is opt-in.
bool clientStageCacheFlagEnabled()
{
	return runtime::ext().client_stage_cache != 0;
}

// Heavy-frame deferred flip (SgxlOptionsExt::heavy_deferred_flip, default on): when a
// multi-kick/FBO frame is presented while the async display queue is active, switch the
// display to the main-thread deferred flip for the rest of the run. Deferred flip overlaps
// CPU recording with the previous frame's GPU work and avoids the async queue's wait-all
// serialization for FBO+blit frames.
bool heavyDeferredFlipEnabled()
{
	return runtime::ext().heavy_deferred_flip != 0;
}

// Async mid-frame flush (SgxlOptionsExt::async_midframe_flush, default on): when enabled and
// pipelined, flushFrame() skips its trailing waitToken so a following kick of the same frame
// can be assembled into the other submit-staging slot while the first kick executes.
// Frame-staging offsets are kept across the frame's kicks so record-time vertex data stays
// intact (matches real VitaGL's multi-scene FIFO submission).
bool asyncMidFrameFlushEnabled()
{
	return runtime::ext().async_midframe_flush != 0;
}

struct ClientStageRegion
{
	const uint8_t *m_source;
	uint32_t m_bytes;
	uint32_t m_stagedOffset;
};

struct ClientStageAttrRange
{
	uint32_t m_attribute;
	uintptr_t m_begin;
	uintptr_t m_end;
};

// Fast byte-compare for the client staging cache. The Vita's newlib memcmp runs at roughly
// 300 MB/s (byte-wise), so comparing the 734 KiB bunny span (source + shadow = 1.47 MB) that
// way costs more than the USER_NC staging copy the cache avoids. This word-wise unrolled loop
// reads both sides 4 bytes at a time; both sides are aligned to 4 first (the shadow is
// 16-aligned, the source is normally malloc-aligned). If the two sides have different
// alignment mod 4, fall back to memcmp to keep unaligned word accesses out of the hot path.
bool clientSpanBytesEqual(const uint8_t *a, const uint8_t *b, uint32_t bytes)
{
	if (a == 0 || b == 0)
	{
		return bytes == 0u;
	}
	if ((((uintptr_t)a ^ (uintptr_t)b) & 3u) != 0u)
	{
		return memcmp(a, b, bytes) == 0;
	}
	while (bytes != 0u && (((uintptr_t)a & 3u) != 0u))
	{
		if (*a++ != *b++)
		{
			return false;
		}
		bytes--;
	}
	const uint32_t *wa = (const uint32_t *)a;
	const uint32_t *wb = (const uint32_t *)b;
	while (bytes >= 16u)
	{
		const uint32_t d0 = wa[0] ^ wb[0];
		const uint32_t d1 = wa[1] ^ wb[1];
		const uint32_t d2 = wa[2] ^ wb[2];
		const uint32_t d3 = wa[3] ^ wb[3];
		if ((d0 | d1 | d2 | d3) != 0u)
		{
			return false;
		}
		wa += 4;
		wb += 4;
		bytes -= 16u;
	}
	while (bytes >= 4u)
	{
		if ((*wa++ ^ *wb++) != 0u)
		{
			return false;
		}
		bytes -= 4u;
	}
	const uint8_t *ta = (const uint8_t *)wa;
	const uint8_t *tb = (const uint8_t *)wb;
	while (bytes != 0u)
	{
		if (*ta++ != *tb++)
		{
			return false;
		}
		bytes--;
	}
	return true;
}

// Fills `regions[0..regionCount)` and maps each client attribute index to its region. The
// caller copies each region to `stagingCpu + region.m_stagedOffset` and sets each attribute's
// stream offset to `region.m_stagedOffset + (attributePtr - region.m_source)`.
bool buildClientStageRegions(const backend::ClientVertexAttribute *attributes,
	uint32_t attributeCount, uint32_t vertexSpan, uint32_t commonStride,
	ClientStageRegion *regions, uint32_t regionCapacity, uint32_t *outRegionCount,
	uint32_t *outTotalBytes, uint32_t *outRegionOfAttribute)
{
	if (attributes == 0 || regions == 0 || outRegionCount == 0 || outTotalBytes == 0 ||
		outRegionOfAttribute == 0 || attributeCount == 0u || attributeCount > 16u ||
		regionCapacity == 0u || commonStride == 0u)
	{
		return false;
	}
	const uint64_t spanVertices = vertexSpan > 0u ? (uint64_t)(vertexSpan - 1u) : 0u;
	ClientStageAttrRange ranges[16];
	for (uint32_t i = 0u; i < attributeCount; i++)
	{
		const backend::ClientVertexAttribute &attribute = attributes[i];
		if (attribute.m_pointer == 0)
		{
			return false;
		}
		const uint32_t tight = backend::vertexAttributeTightBytes(attribute);
		const uint32_t stride = attribute.m_stride != 0u ? attribute.m_stride : tight;
		if (stride != commonStride)
		{
			return false;
		}
		const uint64_t length = spanVertices * (uint64_t)stride + (uint64_t)tight;
		if (length == 0u || length > 0xFFFFFFFFull)
		{
			return false;
		}
		const uintptr_t begin = (uintptr_t)attribute.m_pointer;
		const uint64_t end64 = (uint64_t)begin + length;
		if (end64 < (uint64_t)begin ||
			end64 > (uint64_t)(~(uintptr_t)0))
		{
			return false; // pointer range overflow (corrupt/hostile attribute pointer)
		}
		ranges[i].m_attribute = i;
		ranges[i].m_begin = begin;
		ranges[i].m_end = (uintptr_t)end64;
	}
	// Insertion sort by start address (attributeCount <= 16).
	for (uint32_t i = 1u; i < attributeCount; i++)
	{
		const ClientStageAttrRange key = ranges[i];
		uint32_t j = i;
		while (j > 0u && ranges[j - 1u].m_begin > key.m_begin)
		{
			ranges[j] = ranges[j - 1u];
			j--;
		}
		ranges[j] = key;
	}
	uintptr_t regionBegin[16];
	uintptr_t regionEnd[16];
	uint32_t regionCount = 0u;
	for (uint32_t i = 0u; i < attributeCount; i++)
	{
		if (regionCount == 0u || ranges[i].m_begin > regionEnd[regionCount - 1u])
		{
			if (regionCount >= regionCapacity)
			{
				return false;
			}
			regionBegin[regionCount] = ranges[i].m_begin;
			regionEnd[regionCount] = ranges[i].m_end;
			regionCount++;
		}
		else if (ranges[i].m_end > regionEnd[regionCount - 1u])
		{
			regionEnd[regionCount - 1u] = ranges[i].m_end;
		}
		outRegionOfAttribute[ranges[i].m_attribute] = regionCount - 1u;
	}
	uint32_t totalBytes = 0u;
	for (uint32_t r = 0u; r < regionCount; r++)
	{
		const uint64_t regionBytes = (uint64_t)(regionEnd[r] - regionBegin[r]);
		if (regionBytes == 0u || regionBytes > 0xFFFFFFFFull)
		{
			return false;
		}
		const uint32_t stagedOffset = (totalBytes + 15u) & ~15u;
		if (stagedOffset < totalBytes || (uint64_t)stagedOffset + regionBytes > 0xFFFFFFFFull)
		{
			return false;
		}
		regions[r].m_source = (const uint8_t *)regionBegin[r];
		regions[r].m_bytes = (uint32_t)regionBytes;
		regions[r].m_stagedOffset = stagedOffset;
		totalBytes = stagedOffset + (uint32_t)regionBytes;
	}
	const uint32_t alignedTotal = (totalBytes + 15u) & ~15u;
	if (alignedTotal < totalBytes)
	{
		return false;
	}
	*outRegionCount = regionCount;
	*outTotalBytes = alignedTotal;
	return true;
}

} // namespace

bool RenderBackend::initialize(const BackendConfig &config)
{
	SGXL_UNUSED(config);
	// The real backend must be bound to an already-initialized Driver + Display.
	SGXL_LOG_WARN("sgxl::RenderBackend: initialize() needs a Driver/Display binding");
	return false;
}

void RenderBackend::debugFillDisplayBuffers(uint32_t argb)
{
	if (m_initialized == 0 || m_display == 0)
	{
		return;
	}
	// A8B8G8R8 memory bytes are R,G,B,A; the input is 0xAARRGGBB.
	const uint32_t red = (argb >> 16) & 0xffu;
	const uint32_t green = (argb >> 8) & 0xffu;
	const uint32_t blue = argb & 0xffu;
	const uint32_t alpha = (argb >> 24) & 0xffu;
	// A8B8G8R8 display memory bytes are R,G,B,A, so the little-endian word is
	// 0xAABBGGRR (R in the low byte).
	const uint32_t word = (alpha << 24) | (blue << 16) | (green << 8) | red;
	const uint32_t count = m_display->getBufferCount();
	for (uint32_t i = 0; i < count; i++)
	{
		uint32_t *pixels = (uint32_t *)m_display->getBufferCpuAddress(i);
		const size_t pixelCount = (size_t)m_width * (size_t)m_height;
		if (pixels != 0)
		{
			for (size_t p = 0; p < pixelCount; p++)
			{
				pixels[p] = word;
			}
		}
	}
	SGXL_LOG_WARN("sgxl::RenderBackend: debug-filled %u display buffers with 0x%08X",
		count, argb);
}

bool RenderBackend::initialize(const BackendConfig &config, Driver &driver,
	Display &display)
{
	// Display MSAA mode (SceGxmMultisampleMode: 0 none, 1 2x, 2 4x).
	m_msaaMode = config.m_msaaMode <= 2u ? config.m_msaaMode : 0u;
	if (config.m_msaaMode != 0u && m_msaaMode == 0u)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: invalid MSAA mode %u; using no MSAA",
			config.m_msaaMode);
	}
	// Fine-grain staging sizes from SgxlOptions. Sanitize here as well so direct
	// BackendConfig users get the same bounds/alignment as sgxlConfigure.
	auto sanitizeStaging = [](uint32_t requested, const tuning::SizeLimit &limit,
		const char *name) -> uint32_t
	{
		bool adjusted = false;
		const int32_t request = requested <= 0x7FFFFFFFu ? (int32_t)requested : -1;
		const uint32_t effective = tuning::sanitizeSize(request, limit, &adjusted);
		if (adjusted)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: %s=%d invalid/unaligned; using %u", name,
				(int)request, effective);
		}
		return effective;
	};
	uint32_t frameStagingBytes = sanitizeStaging(config.m_frameStagingBytes,
		tuning::kFrameStagingSize, "frame_staging_size");
	const uint32_t uploadStagingBytes = sanitizeStaging(config.m_uploadStagingBytes,
		tuning::kUploadStagingSize, "upload_staging_size");
	const uint32_t pdsStagingBytes = sanitizeStaging(config.m_pdsStagingBytes,
		tuning::kPdsStagingSize, "pds_staging_size");
	// GPU heap configuration from SgxlOptions (0 = library default; auto-extend 0/1;
	// spillover 0/1).
	m_arenaHeapBytesCfg = config.m_arenaHeapBytes;
	m_arenaHeapAutoExtendCfg = config.m_arenaHeapAutoExtend;
	m_arenaHeapSpilloverCfg = config.m_arenaHeapSpillover;
	m_depthHeapBytesCfg = config.m_depthHeapBytes;
	m_depthHeapAutoExtendCfg = config.m_depthHeapAutoExtend;
	m_depthHeapSpilloverCfg = config.m_depthHeapSpillover;
	m_textureHeapBytesCfg = config.m_textureHeapBytes;
	m_textureHeapAutoExtendCfg = config.m_textureHeapAutoExtend;
	m_textureHeapSpilloverCfg = config.m_textureHeapSpillover;
	// Global per-memblock-type spillover budgets shared by all sgxl GPU heaps.
	m_driver->setHeapSpilloverThresholds(config.m_userNcSpilloverThreshold,
		config.m_cdramSpilloverThreshold, config.m_phycontSpilloverThreshold);
	// Internal behavior mask passed to the bundle builders: 0xFD keeps the default behavior
	// bits on (0x01 region-clip/viewport, 0x04 colour-surface words, 0x08 background-object
	// setup, 0x10 solid clear-colour texture, 0x40 background dimensions), while the
	// debug-only bits 0x100/0x200/0x800 stay off.
	m_fixMask = 0xFDu;

	if (m_initialized != 0)
	{
		return true;
	}
	if (!driver.isInitialized() || !display.isInitialized() ||
		!driver.getMemory().isInitialized())
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: driver/display not initialized");
		return false;
	}

	zeroBytes(&m_caps, sizeof(m_caps));
	m_defaultProvider = 0;
	m_defaultProviderReady = 0;
	m_frameSubmitted = 0u;
	// Multi-state kicks are the default path (one scene can switch MTE state between draws).
	// SgxlOptionsExt::multistate_kicks = 0 switches to the single-state stream.
	m_multiStateEnabled = runtime::ext().multistate_kicks != 0 ? 1u : 0u;
	m_frameKickCount = 0u;
	zeroBytes(&m_depthSurface, sizeof(m_depthSurface));
	m_depthHeapHandle = 0u;
	m_textureHeapHandle = 0u;
	m_persistentIndexHeapHandle = 0u;
	m_persistentIndexGpu = 0u;
	m_persistentIndexShiftGpu = 0u;
	m_persistentIndexCapacity = 0u;
	m_persistentIndexEnabled = 0u;
	m_persistentIndexFirstEnabled = 0u;
	m_depthSurfaceAddress = 0u;
	m_depthStencilAddress = 0u;
	m_depthStencilSize = 0u;
	m_stencilZlsBits = 0u;
	m_depthZlsControl = 0u;
	m_stencilFrameEnabled = 0u;
	m_stencilCleared = 0u;
	m_stencilClearedFramebuffer = 0u;
	m_stencilClearedFull = 1u;
	m_stencilClearedKickPending = 0u;
	m_clearStencilValue = 0u;
	m_depthCleared = 0u;
	m_depthClearedFramebuffer = 0u;
	m_depthClearedFull = 1u;
	m_depthClearedKickPending = 0u;
	m_depthFrameEnabled = 0u;
	m_depthClearValue = 1.0f;
	m_depthStoreRequired = 0u;
	m_prevDepthFullClearOne = 0u;
	zeroBytes(&m_vertexUsseHeap, sizeof(m_vertexUsseHeap));
	zeroBytes(&m_fragmentUsseHeap, sizeof(m_fragmentUsseHeap));
	zeroBytes(&m_vertexPdsHeap, sizeof(m_vertexPdsHeap));
	zeroBytes(&m_fragmentPdsHeap, sizeof(m_fragmentPdsHeap));
	zeroBytes(&m_bufferMemory, sizeof(m_bufferMemory));
	zeroBytes(&m_uniformBuffer, sizeof(m_uniformBuffer));
	zeroBytes(&m_pdsStagingBlock, sizeof(m_pdsStagingBlock));
	zeroBytes(&m_fragmentTextureStateStaging, sizeof(m_fragmentTextureStateStaging));
	zeroBytes(&m_dmaStagingBlock, sizeof(m_dmaStagingBlock));
	zeroBytes(&m_fragmentDmaStagingBlock, sizeof(m_fragmentDmaStagingBlock));
	zeroBytes(m_uniformBufferSlots, sizeof(m_uniformBufferSlots));
	zeroBytes(m_pdsStagingSlots, sizeof(m_pdsStagingSlots));
	zeroBytes(m_fragmentTextureStateSlots, sizeof(m_fragmentTextureStateSlots));
	zeroBytes(m_dmaStagingSlots, sizeof(m_dmaStagingSlots));
	zeroBytes(m_fragmentDmaStagingSlots, sizeof(m_fragmentDmaStagingSlots));
	zeroBytes(&m_uniformFallbackSlot, sizeof(m_uniformFallbackSlot));
	m_submitStagingSlot = 0u;
	m_overlapFrame = 0u;
	m_frameSubmitWaitUs = 0u;
	m_diagDraws = 0u;
	m_diagAppGroups = 0u;
	m_diagOneShot = 0u;
	m_diagOverlapEligible = 0u;
	m_clearTexturePixel = 0u;
	m_clearTexturePixelValid = 0u;
	m_frameKickTokenStart = 0u;
	m_clientStageCacheEntryCount = 0u;
	m_clientStageCacheUsedBytes = 0u;
	m_clientStageShadow = 0;
	zeroBytes(&m_clientStageCacheSlot, sizeof(m_clientStageCacheSlot));
	m_clientStageCacheGpu = 0u;
	m_clientStageCacheCpu = 0;
	m_clientStageCacheEnabled = 0u;
	zeroBytes(m_clientStageCache, sizeof(m_clientStageCache));
	m_driver = &driver;
	m_display = &display;
	m_provider = 0;
	m_width = config.m_width != 0 ? config.m_width : display.getWidth();
	m_height = config.m_height != 0 ? config.m_height : display.getHeight();
	// Pipelined present (SgxlOptionsExt::pipelined_present): Display must have
	// accepted it (triple buffering + flag); RenderBackend then double-buffers frame
	// staging and defers the previous frame's wait to the next frame's first submit.
	m_pipelinePresent = display.isPipelinedPresent() ? 1u : 0u;
	m_pipelineFramePrepared = 0u;
	m_pipelineHasPending = 0u;
	m_frameStagingParity = 0u;
	m_frameStagingOffset = 0u;
	m_frameStagingPerFrameBytes = frameStagingBytes;
	const uint32_t frameStagingAllocBytes = (m_pipelinePresent != 0u)
		? (frameStagingBytes * 2u) : frameStagingBytes;
	// Submit-time staging slot (uniform snapshot/live + PDS + vertex/fragment DMA +
	// fragment texture-state). With pipelining, carve a second copy for frame-parity
	// rotation so a cached-bundle frame can assemble before the previous GPU frame waits.
	const uint32_t submitStagingSlotBytes = kg_uniformBufferBytes + 32u * 1024u +
		32u * 1024u + pdsStagingBytes + 16u * 1024u;
	const uint32_t submitStagingAllocBytes = (m_pipelinePresent != 0u)
		? (submitStagingSlotBytes * 2u) : submitStagingSlotBytes;
	// Client staging cache region: carved from the arena only in pipelined mode (where the
	// arena already doubles frame staging); non-pipeline/fixed-heap configurations are
	// unchanged. A separate driver GPU heap would exceed the 4-slot heap table (arena,
	// persistent index, depth, texture are already allocated).
	const uint32_t clientStageCacheAllocBytes =
		(m_pipelinePresent != 0u && clientStageCacheFlagEnabled())
			? kg_clientStageCacheBytes : 0u;
	m_frameIndex = 0;
	m_frameCount = 0;
	m_submittedKicks = 0;
	m_missingBundleLogged = 0;
	m_frameSubmitted = 0;
	m_frameKickTokenCount = 0;
	m_frameKickTokenStart = 0;
	m_parityKickTokenCount[0] = 0u;
	m_parityKickTokenCount[1] = 0u;
	memset(m_parityKickTokens, 0, sizeof(m_parityKickTokens));
	m_dmaStagingToken = 0;
	m_pdsStagingToken = 0;
	m_fragmentTextureStateToken = 0;
	m_programPoolUsed = 0;
	m_frameStagingUsed = 0;
	m_sequentialIndexTemplate = 0;
	m_sequentialIndexTemplateCapacity = 0;
	m_sequentialIndexTemplateFirst = 0;
	m_sequentialIndexTemplateCount = 0;
	m_drawCount = 0;
	m_clearValid = 0;
	m_kickFirstDraw = 0;
	m_kickDrawCount = 0;
	m_kickClearValid = 0;
	m_multiFrameActive = 0;
	m_multiStateCount = 0;
	m_multiPrimitiveCount = 0;
	m_groupSlotIndex = 0;
	m_pdsStagingUsed = 0;
	m_textureStagingUsed = 0;
	m_stateSlotBase = 0;
	zeroBytes(&m_multiSubmission, sizeof(m_multiSubmission));
	zeroBytes(m_multiStateDrawIndex, sizeof(m_multiStateDrawIndex));
	m_clearColourValid = 0;
	m_clearColour[0] = 0.0f;
	m_clearColour[1] = 0.0f;
	m_clearColour[2] = 0.0f;
	m_clearColour[3] = 1.0f;
	m_clearDrawIndex = 0;
	m_hasClearDrawGroup = 0;
	m_deferredPending = 0;
	m_deferredFirstDraw = 0;
	m_deferredDrawCount = 0;
	m_attributeCount = 0;
	m_boundProgram = 0;
	m_boundFramebuffer = 0;
	m_frameSurfaceCaptured = 0;
	m_frameSurfaceIsFramebuffer = 0;
	m_frameSurfaceAddress = 0;
	m_frameUsedFramebuffer = 0u;
	m_frameSurfaceWidth = 0;
	m_frameSurfaceHeight = 0;
	m_frameSurfacePitch = 0;
	m_frameSurfaceColorFormat = 0;
	m_frameSurfaceMsaaMode = 0;
	m_stateValid = 0;
	m_stateEpoch = 0u;
	m_uniformEpoch = 0u;
	zeroBytes(&m_generalArena, sizeof(m_generalArena));
	m_arenaUsed = 0;
	zeroBytes(&m_vertexUsseHeap, sizeof(m_vertexUsseHeap));
	zeroBytes(&m_fragmentUsseHeap, sizeof(m_fragmentUsseHeap));
	zeroBytes(&m_vertexPdsHeap, sizeof(m_vertexPdsHeap));
	zeroBytes(&m_fragmentPdsHeap, sizeof(m_fragmentPdsHeap));
	zeroBytes(&m_pdsStagingBlock, sizeof(m_pdsStagingBlock));
	zeroBytes(&m_fragmentTextureStateStaging, sizeof(m_fragmentTextureStateStaging));
	zeroBytes(m_buffers, sizeof(m_buffers));
	zeroBytes(m_textures, sizeof(m_textures));
	zeroBytes(m_textureUnitHandles, sizeof(m_textureUnitHandles));
	zeroBytes(m_programs, sizeof(m_programs));
	// FBO depth surfaces live in the shared depth heap; release them here (the heap itself is
	// destroyed later together with the display depth surface).
	if (m_depthHeapHandle != 0u && m_driver != 0)
	{
		for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
		{
			if (m_framebuffers[i].m_depthCpu != 0)
			{
				m_driver->gpuHeapFree(m_depthHeapHandle, m_framebuffers[i].m_depthCpu);
				m_framebuffers[i].m_depthCpu = 0;
			}
		}
	}
	zeroBytes(m_framebuffers, sizeof(m_framebuffers));

	const RendererCaps &caps = driver.getCaps();
	m_caps.m_maxTextureSize = caps.m_maxTextureSize;
	// GXM/VitaGL GL_MAX_RENDERBUFFER_SIZE / GL_MAX_VIEWPORT_DIMS = GXM_TEX_MAX_SIZE (4096);
	// the display scanout dimensions are unrelated to the offscreen RT limit.
	m_caps.m_maxRenderTargetSize = 4096u;
	m_caps.m_maxVertexAttributes = kg_maxVertexAttributes;
	m_caps.m_maxTextureUnits = 16;
	m_caps.m_maxVertexTextureUnits = 16;
	m_caps.m_maxVertexUniformVectors = 128;
	m_caps.m_maxFragmentUniformVectors = 128;
	m_caps.m_uniformBufferAlignment = 16;
	m_caps.m_supportsNpotTextures = 1;
	m_caps.m_supportsDepthStencil = 0;
	m_caps.m_supportsInstancing = 0;

	if (!createRenderTarget())
	{
		// Teardown is owned by installBackendOrFallback() (exactly one shutdown() call
		// on a failed requested backend); initialize() itself never tears down.
		SGXL_LOG_ERROR("sgxl::RenderBackend: render-target dataset creation failed");
		return false;
	}
	// ONE general-heap arena for everything that does not need a dedicated code heap:
	// runtime-sized frame/upload/PDS staging (defaults 2 MiB / 256 KiB / 64 KiB), buffer
	// memory, default uniform block, vertex/fragment DMA and fragment texture-state
	// staging, the 4 KiB clear-texture fallback, the query result buffer, a 64 KiB
	// reserve for each PDS code-block fallback and the optional client staging cache.
	// Keeping one arena keeps the live PVRSRVAllocDeviceMem count small (kernel per-group
	// allocation bookkeeping limit).
	// USSE code allocations are made BEFORE the general arena: every allocation from the
	// shared group's memblock draws on the same budget, and the firmware rejects USSE code
	// allocations once that budget is consumed, so code must be allocated before the arena.
	m_defaultProvider = 0;
	m_defaultProviderReady = 0;
	// USSE code heaps: code lives in the app USSE heaps (vertex heap id 5 base 0x34000000,
	// fragment heap id 4 base 0x30000000) and ProgramLayer encodes code refs with firstBank
	// 0 (vertex) / 4 (fragment). gxm's internal heaps 18/19 use bank-8 encoding and are not
	// used by this PVR-scheme emit path.
	if (!allocateUsseBlock(kHeapVertexShaderUsse, 16u * 1024u, "vertex_usse",
			&m_vertexUsseHeap) ||
		!allocateUsseBlock(kHeapPixelShaderUsse, 16u * 1024u, "fragment_usse",
			&m_fragmentUsseHeap))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: USSE code heap allocation failed");
		return false;
	}

	// PDS programs go into the PDS code heaps (purpose 6 fragment / 7 vertex, device bases
	// 0x10000000 / 0x18000000): the TA/PDS fetches these programs through the PDS heap
	// banks, and background/tile rendering stalls when they live in the general arena.
	// If the retail firmware rejects the allocation, fall back to carving from the general
	// arena.
	bool pdsHeapsAllocated = false;
	{
		const uint32_t pdsAttributes[3] = { 0u, 0x0040000Bu, 0x00400009u };
		for (uint32_t a = 0; a < 3u && m_vertexPdsHeap.m_valid == 0u; a++)
		{
			allocateBlock(kHeapPdsVertexCode, 64u * 1024u, 16u, pdsAttributes[a],
				"vertex_pds", &m_vertexPdsHeap);
		}
		for (uint32_t a = 0; a < 3u && m_fragmentPdsHeap.m_valid == 0u; a++)
		{
			allocateBlock(kHeapPdsPixelCode, 64u * 1024u, 16u, pdsAttributes[a],
				"fragment_pds", &m_fragmentPdsHeap);
		}
		pdsHeapsAllocated = m_vertexPdsHeap.m_valid != 0u &&
			m_fragmentPdsHeap.m_valid != 0u;
	}

	// Arena storage: prefer a GPU-mapped memblock heap from the vendored libheap. The
	// heap maps its memblock at identity (device address == CPU address), which gives the
	// backend one large CPU-writable, GPU-visible arena and avoids the PVRSRV general-heap
	// limit (0x108000 B single allocations are rejected OUT_OF_MEMORY; the practical
	// ceiling is ~0.55 MiB).
	// The arena's address range is registered by Driver::gpuHeapAllocate so kick address
	// validation and CPU<->device translation keep working unchanged.
	// Staging sizes are runtime-configurable (SgxlOptions.frame_staging_size /
	// upload_staging_size / pds_staging_size; defaults 2 MiB / 256 KiB / 64 KiB).
	// Per-draw vertex-PDS/state-program copies live in pdsStagingBytes; at the 512-draw
	// budget a frame can need >16 KiB (each copy is ~48-128 B).
	const uint32_t baseArenaBytes = frameStagingAllocBytes + uploadStagingBytes +
		64u * 1024u + 8192u + 8192u + 64u * 1024u + 64u * 1024u +
		submitStagingAllocBytes + 64u * 1024u + 4096u + query::kVisibilityBufferBytes +
		64u + clientStageCacheAllocBytes;
	m_arenaHeapHandle = 0u;
	m_arenaFromHeap = 0u;
	m_textureHeapHandle = 0u;
	// The heap reserves its own header + mspace bookkeeping out of the first memblock, so
	// ask for a little slack on top of the arena being allocated. A user
	// override (SgxlOptions.arena_heap_size) is used verbatim as the initial heap size.
	const uint32_t heapSlackBytes = 64u * 1024u;
	const uint32_t arenaRequiredBytes = baseArenaBytes;
	const uint32_t arenaInitialBytes = m_arenaHeapBytesCfg != 0u
		? m_arenaHeapBytesCfg : (arenaRequiredBytes + heapSlackBytes);
	// Hard error policy: the arena MUST come from the sgxl arena heap. No PVRSRVAllocDeviceMem
	// and no reduced (texture-less) fallback when the heap cannot be created or the carve
	// fails; the user controls the initial size, auto-extend and spillover policy via
	// SgxlOptions. The arena is CPU/GPU shared staging, so it starts in USER_NC (uncached
	// main memory); when spillover is enabled, failed extensions fall back to CDRAM and
	// finally PHYCONT.
	const uint32_t arenaSpilloverCount = m_arenaHeapSpilloverCfg != 0u ? 2u : 0u;
	const uint32_t arenaMemblockType = kMemblockTypeUserNc;
	if (!m_driver->createGpuHeap("sgxl_arena_heap", arenaInitialBytes, arenaMemblockType,
			m_arenaHeapAutoExtendCfg, &m_arenaHeapHandle,
			arenaSpilloverCount != 0u ? kArenaSpilloverTypes : 0, arenaSpilloverCount))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: arena heap creation failed (initial=%u "
			"auto-extend=%u spillover=%u); no fallback", arenaInitialBytes,
			m_arenaHeapAutoExtendCfg, m_arenaHeapSpilloverCfg);
		m_arenaHeapHandle = 0u;
		return false;
	}
	{
		uint32_t arenaDeviceAddress = 0;
		void *arenaCpu = m_driver->gpuHeapAllocate(m_arenaHeapHandle, arenaRequiredBytes,
			4096u, &arenaDeviceAddress);
		if (arenaCpu == 0 || arenaDeviceAddress == 0)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: arena heap allocation failed (need=%u, "
				"heap initial=%u, auto-extend=%u); no fallback", arenaRequiredBytes,
				arenaInitialBytes, m_arenaHeapAutoExtendCfg);
			m_driver->destroyGpuHeap(m_arenaHeapHandle);
			m_arenaHeapHandle = 0u;
			return false;
		}
		// Large one-time arena clear: the DMA filler is ~2x faster than CPU memset for
		// this size/kind pair (docs/design/MEMORY_COPY_STRATEGY.md).
		m_driver->fillHostMemory(arenaCpu, arenaRequiredBytes, 0u,
			Driver::kMemoryUncached);
		zeroBytes(&m_generalArena, sizeof(m_generalArena));
		m_generalArena.m_cpu = arenaCpu;
		m_generalArena.m_gpu = arenaDeviceAddress;
		m_generalArena.m_size = arenaRequiredBytes;
		m_generalArena.m_alignment = 4096u;
		m_generalArena.m_valid = 1u;
		m_arenaFromHeap = 1u;
		SGXL_LOG_INFO("sgxl::RenderBackend: general arena from GPU heap cpu=0x%08X "
			"dev=0x%08X size=0x%08X (identity=%u, heapInitial=0x%08X, "
			"autoExtend=%u spillover=%u)", (uint32_t)(size_t)m_generalArena.m_cpu,
			m_generalArena.m_gpu, m_generalArena.m_size,
			(uint32_t)(size_t)m_generalArena.m_cpu == m_generalArena.m_gpu ? 1u : 0u,
			arenaInitialBytes, m_arenaHeapAutoExtendCfg, m_arenaHeapSpilloverCfg);
	}
	// Persistent sequential index lists in CDRAM: list0 = 0..65535 and list1 = 1..65535
	// (shifted by one, so odd first values still produce a 4-byte-aligned index base).
	// Non-indexed draws read the pre-built lists directly instead of copying 2*count bytes
	// into USER_NC staging every frame. Best-effort: if the small CDRAM heap cannot be
	// created, the template + staging copy remains the fallback (correctness is unaffected).
	m_persistentIndexHeapHandle = 0u;
	m_persistentIndexGpu = 0u;
	m_persistentIndexShiftGpu = 0u;
	m_persistentIndexCapacity = 0u;
	m_persistentIndexEnabled = 0u;
	m_persistentIndexFirstEnabled = 0u;
	{
		const uint32_t kListEntries = 65536u;
		const uint32_t kListBytes = kListEntries * 2u;          // 128 KiB per list
		const uint32_t kPersistentIndexBytes = kListBytes * 2u; // list0 + shifted list1
		const uint32_t kHeapBytes = kPersistentIndexBytes + 64u * 1024u;
		uint32_t heapHandle = 0u;
		if (m_driver->createGpuHeap("sgxl_persistent_index", kHeapBytes, kMemblockTypeCdram,
				0u, &heapHandle))
		{
			uint32_t gpuAddress = 0u;
			void *cpuAddress = m_driver->gpuHeapAllocate(heapHandle, kPersistentIndexBytes,
				4096u, &gpuAddress);
			if (cpuAddress != 0 && gpuAddress != 0u)
			{
				// Fill both lists through cached memory + DMA so the CDRAM mapping is coherent
				// with GPU reads.
				uint16_t *indices = (uint16_t *)mem::allocate(kPersistentIndexBytes, 16u);
				if (indices != 0)
				{
					uint16_t *list0 = indices;
					uint16_t *list1 = indices + kListEntries;
					for (uint32_t i = 0u; i < kListEntries; i++)
					{
						list0[i] = (uint16_t)i;
						list1[i] = (uint16_t)((i + 1u) & 0xFFFFu);
					}
					m_driver->copyHostMemory(cpuAddress, indices, kPersistentIndexBytes,
						Driver::kMemoryCached, Driver::kMemoryCdram, 0u, gpuAddress);
					mem::deallocate(indices);
					m_persistentIndexHeapHandle = heapHandle;
					m_persistentIndexGpu = gpuAddress;
					m_persistentIndexShiftGpu = gpuAddress + kListBytes;
					m_persistentIndexCapacity = kListEntries;
					m_persistentIndexEnabled =
						runtime::ext().persistent_index != 0 ? 1u : 0u;
					m_persistentIndexFirstEnabled =
						runtime::ext().persistent_index_first != 0 ? 1u : 0u;
					SGXL_LOG_INFO("sgxl::RenderBackend: persistent index lists heap dev=0x%08X "
						"%u entries (2 lists) enabled=%u firstEnabled=%u", gpuAddress,
						kListEntries, m_persistentIndexEnabled,
						m_persistentIndexFirstEnabled);
				}
				else
				{
					m_driver->destroyGpuHeap(heapHandle);
					SGXL_LOG_WARN("sgxl::RenderBackend: persistent index list allocation failed; "
						"using per-frame index copies");
				}
			}
			else
			{
				m_driver->destroyGpuHeap(heapHandle);
				SGXL_LOG_WARN("sgxl::RenderBackend: persistent index list allocation failed; "
					"using per-frame index copies");
			}
		}
		else
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: persistent index heap creation failed; "
				"using per-frame index copies");
		}
	}
	m_arenaUsed = 0;
	bool arenaCarveOk =
		carveArena(uploadStagingBytes, 64u, &m_uploadStaging) &&
		carveArena(frameStagingAllocBytes, 16u, &m_frameStaging) &&
		carveArena(64u * 1024u, 16u, &m_bufferMemory);
	if (arenaCarveOk)
	{
		arenaCarveOk = carveArena(kg_uniformBufferBytes, 16u, &m_uniformBufferSlots[0]);
	}
	if (arenaCarveOk)
	{
		arenaCarveOk =
			carveArena(32u * 1024u, 16u, &m_dmaStagingSlots[0]) &&
			carveArena(32u * 1024u, 16u, &m_fragmentDmaStagingSlots[0]) &&
			carveArena(pdsStagingBytes, 16u, &m_pdsStagingSlots[0]) &&
			carveArena(16u * 1024u, 16u, &m_fragmentTextureStateSlots[0]);
	}
	if (arenaCarveOk && m_pipelinePresent != 0u)
	{
		arenaCarveOk = carveArena(kg_uniformBufferBytes, 16u, &m_uniformBufferSlots[1]);
		if (arenaCarveOk)
		{
			arenaCarveOk =
				carveArena(32u * 1024u, 16u, &m_dmaStagingSlots[1]) &&
				carveArena(32u * 1024u, 16u, &m_fragmentDmaStagingSlots[1]) &&
				carveArena(pdsStagingBytes, 16u, &m_pdsStagingSlots[1]) &&
				carveArena(16u * 1024u, 16u, &m_fragmentTextureStateSlots[1]);
		}
	}
	if (arenaCarveOk)
	{
		arenaCarveOk =
			carveArena(64u, 16u, &m_uniformFallbackSlot) &&
			carveArena(4u * 1024u, 64u, &m_clearTextureDev) &&
			// SGX visibility-test query results: 4 pixel cores x 128 counters x 4 bytes. The
			// general arena is USER_NC identity-mapped memory, so the CPU can zero/read the
			// counters the GPU writes (docs/design/MEMORY_COPY_STRATEGY.md). 64-byte aligned;
			// the kernel requires the result base to be 16-byte aligned.
			carveArena(query::kVisibilityBufferBytes, 64u, &m_queryResultBuffer);
	}
	if (!arenaCarveOk)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: general arena carve failed");
		return false;
	}
	if (clientStageCacheAllocBytes != 0u)
	{
		if (carveArena(kg_clientStageCacheBytes, 16u, &m_clientStageCacheSlot) &&
			m_clientStageCacheSlot.m_valid != 0u && m_clientStageCacheSlot.m_gpu != 0u &&
			m_clientStageCacheSlot.m_cpu != 0)
		{
			m_clientStageCacheCpu = (uint8_t *)m_clientStageCacheSlot.m_cpu;
			m_clientStageCacheGpu = m_clientStageCacheSlot.m_gpu;
			m_clientStageCacheEnabled = 1u;
			SGXL_LOG_INFO("sgxl::RenderBackend: client staging cache arena dev=0x%08X "
				"bytes=%u", m_clientStageCacheGpu, kg_clientStageCacheBytes);
		}
		else
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: client staging cache carve failed; "
				"using per-frame client staging");
		}
	}
	selectSubmitStagingSlot(0u);
	if (overlapDebugEnabled())
	{
		overlapDebugLog("init pipeline=%u clientCache=%u clientCacheBytes=%u arena=%u",
			m_pipelinePresent, m_clientStageCacheEnabled,
			m_clientStageCacheEnabled != 0u ? kg_clientStageCacheBytes : 0u,
			m_generalArena.m_size);
	}
	if (m_uniformFallbackSlot.m_valid != 0u && m_uniformFallbackSlot.m_cpu != 0)
	{
		memset(m_uniformFallbackSlot.m_cpu, 0, m_uniformFallbackSlot.m_size);
	}
	SGXL_LOG_INFO("sgxl::RenderBackend: staging sizes frame=%u (alloc=%u, pipeline=%u) "
		"upload=%u pds=%u bytes", frameStagingBytes, frameStagingAllocBytes,
		m_pipelinePresent, uploadStagingBytes, pdsStagingBytes);
	if (m_queryResultBuffer.m_valid != 0u && m_queryResultBuffer.m_cpu != 0)
	{
		memset(m_queryResultBuffer.m_cpu, 0, m_queryResultBuffer.m_size);
	}
	m_queryVisibilityIndex = query::kNoCounterIndex;
	m_queryVisibilityOp = 0u;
	memset(m_queryIndexOutstanding, 0, sizeof(m_queryIndexOutstanding));
	// Texture heap: every backend texture gets its own allocation directly from this heap
	// (no slab arena). It starts in CDRAM and the allocations are GPU-sampled by device
	// address. texture_heap_size selects the initial heap size (default 16 MiB); runtime
	// growth is driven by texture_heap_auto_extend, texture_heap_spillover and the global
	// per-memblock-type spillover thresholds.
	{
		// SgxlOptionsExt::texture_heap_nc starts the texture heap in USER_NC main memory
		// instead of CDRAM (spill chain CDRAM -> PHYCONT).
		const bool textureHeapNcTrial = runtime::ext().texture_heap_nc != 0;
		if (textureHeapNcTrial)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: texture heap diagnostic: starting in USER_NC "
				"instead of CDRAM (SgxlOptionsExt::texture_heap_nc)");
		}
		const uint32_t texturePrimaryType = textureHeapNcTrial
			? kMemblockTypeUserNc : kMemblockTypeCdram;
		const uint32_t *textureChain = textureHeapNcTrial
			? kArenaSpilloverTypes : kTextureSpilloverTypes;
		const uint32_t textureInitialBytes = m_textureHeapBytesCfg != 0u
			? m_textureHeapBytesCfg : kg_gpuHeapTextureInitialBytes;
		const uint32_t textureSpilloverCount = m_textureHeapSpilloverCfg != 0u ? 2u : 0u;
		if (!m_driver->createGpuHeap("sgxl_texture_heap", textureInitialBytes,
				texturePrimaryType, m_textureHeapAutoExtendCfg, &m_textureHeapHandle,
				textureSpilloverCount != 0u ? textureChain : 0,
				textureSpilloverCount))
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: texture heap creation failed (initial=%u "
				"auto-extend=%u spillover=%u); no fallback", textureInitialBytes,
				m_textureHeapAutoExtendCfg, m_textureHeapSpilloverCfg);
			m_textureHeapHandle = 0u;
			return false;
		}
		SGXL_LOG_INFO("sgxl::RenderBackend: texture heap created (initial=%u memblockType=%u "
			"auto-extend=%u spillover=%u; per-texture allocations)", textureInitialBytes,
			texturePrimaryType, m_textureHeapAutoExtendCfg, m_textureHeapSpilloverCfg);
	}

	if (!pdsHeapsAllocated)
	{
		if (!carveArena(64u * 1024u, 32u, &m_vertexPdsHeap) ||
			!carveArena(64u * 1024u, 32u, &m_fragmentPdsHeap))
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: PDS heap fallback carve failed");
			return false;
		}
		SGXL_LOG_INFO("sgxl::RenderBackend: PDS heaps carved from the general arena");
	}
	SGXL_LOG_WARN("sgxl: ARENAS arena=0x%08X+0x%X frameStage=0x%08X+0x%X bufArea=0x%08X+0x%X "
		"uniform=0x%08X+0x%X vUsse=0x%08X+0x%X fUsse=0x%08X+0x%X vPds=0x%08X+0x%X "
		"fPds=0x%08X+0x%X arenaUsed=0x%X",
		(unsigned)m_generalArena.m_gpu, (unsigned)m_generalArena.m_size,
		(unsigned)m_frameStaging.m_gpu, (unsigned)m_frameStaging.m_size,
		(unsigned)m_bufferMemory.m_gpu, (unsigned)m_bufferMemory.m_size,
		(unsigned)m_uniformBuffer.m_gpu, (unsigned)m_uniformBuffer.m_size,
		(unsigned)m_vertexUsseHeap.m_gpu, (unsigned)m_vertexUsseHeap.m_size,
		(unsigned)m_fragmentUsseHeap.m_gpu, (unsigned)m_fragmentUsseHeap.m_size,
		(unsigned)m_vertexPdsHeap.m_gpu, (unsigned)m_vertexPdsHeap.m_size,
		(unsigned)m_fragmentPdsHeap.m_gpu, (unsigned)m_fragmentPdsHeap.m_size,
		(unsigned)m_arenaUsed);
	SGXL_LOG_INFO("sgxl::RenderBackend: general arena dev=0x%08X size=0x%08X used=0x%08X "
		"(staging=0x%08X bufmem=0x%08X uniform=0x%08X dma=0x%08X vPds=0x%08X fPds=0x%08X "
		"pdsStage=0x%08X)", m_generalArena.m_gpu, m_generalArena.m_size, m_arenaUsed,
		m_frameStaging.m_gpu, m_bufferMemory.m_gpu, m_uniformBuffer.m_gpu,
		m_dmaStagingBlock.m_gpu, m_vertexPdsHeap.m_gpu, m_fragmentPdsHeap.m_gpu,
		m_pdsStagingBlock.m_gpu);

	// Depth surface: packed S8D24, one allocation for the whole display resolution (also
	// recreated by resizeDisplay()). Hard error: the depth heap is one of the configured
	// sgxl heaps and has no fallback.
	if (!createDisplayDepthSurface())
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: display depth heap setup failed");
		return false;
	}

	// Clear-colour texture for the hardware background object (the BG object samples a
	// texture, so a GL clear colour is delivered as a solid texture).
	// The texture lives in the general arena: it is already GPU-mapped and CPU-writable
	// through the same view; a separate CDRAM memblock would need PVRSRVMapMemoryToGpu,
	// which fails on retail (the driver only maps the display blocks) and cascades into
	// device-heap fallbacks and kernel-heap OOM errors.
	zeroBytes(&m_clearTexture, sizeof(m_clearTexture));
	m_clearTextureValid = 0;
	if (m_clearTextureDev.m_valid != 0u)
	{
		zeroBytes(m_clearTextureDev.m_cpu, m_clearTextureDev.m_size);
		m_clearTextureValid = 1u;
	}
	if (m_clearTextureValid == 0u)
	{
		const MemBlockKind kinds[2] = { kMemBlockCdram, kMemBlockMainUncached };
		for (uint32_t k = 0; k < 2u && m_clearTextureValid == 0u; k++)
		{
			if (m_driver->getMemory().allocateMemBlock(kinds[k], "sgxl_clear_tex",
					0x1000u, 0x1000u, 0u, 1u, 1u, 0u, &m_clearTexture))
			{
				if (m_driver->getMemory().mapMemBlockToGpu(m_clearTexture,
						kMapFlagsIdentity))
				{
					zeroBytes(m_clearTexture.m_cpu, m_clearTexture.m_size);
					m_clearTextureValid = 1u;
				}
				else
				{
					m_driver->getMemory().freeMemBlock(m_clearTexture);
				}
			}
		}
		if (m_clearTextureValid == 0u)
		{
			// Fallback: a plain device-heap allocation is GPU-visible without a mapping
			// call (the memblock identity-map path fails on retail).
			zeroBytes(&m_clearTextureDev, sizeof(m_clearTextureDev));
			const uint32_t attributeList[3] = { 0u, 0x0040000Bu, 0x00400009u };
			for (uint32_t a = 0; a < 3u && m_clearTextureDev.m_valid == 0u; a++)
			{
				m_driver->getMemory().allocateDeviceMem(0u, 0x1000u, 0x1000u,
					attributeList[a], &m_clearTextureDev);
			}
			if (m_clearTextureDev.m_valid != 0u)
			{
				zeroBytes(m_clearTextureDev.m_cpu, m_clearTextureDev.m_size);
				m_clearTextureValid = 1u;
			}
		}
		if (m_clearTextureValid != 0u)
		{
			SGXL_LOG_INFO("sgxl::RenderBackend: clear-colour texture ready (memblock=%u "
				"cpu=0x%08X dev=0x%08X)", m_clearTexture.m_valid,
				(uint32_t)(size_t)(m_clearTexture.m_valid != 0u ?
					m_clearTexture.m_cpu : m_clearTextureDev.m_cpu),
				m_clearTexture.m_valid != 0u ? m_clearTexture.m_gpu :
					m_clearTextureDev.m_gpu);
		}
		else
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: clear-colour texture allocation failed");
		}
	}

	BundleHeapConfigPOD heaps;
	memset(&heaps, 0, sizeof(heaps));
	heaps.m_vertexUsseCpu = (uint8_t *)m_vertexUsseHeap.m_cpu;
	heaps.m_vertexUsseBase = m_vertexUsseHeap.m_gpu;
	heaps.m_vertexUsseSize = m_vertexUsseHeap.m_size;
	heaps.m_fragmentUsseCpu = (uint8_t *)m_fragmentUsseHeap.m_cpu;
	heaps.m_fragmentUsseBase = m_fragmentUsseHeap.m_gpu;
	heaps.m_fragmentUsseSize = m_fragmentUsseHeap.m_size;
	heaps.m_vertexPdsCpu = (uint8_t *)m_vertexPdsHeap.m_cpu;
	heaps.m_vertexPdsBase = m_vertexPdsHeap.m_gpu;
	heaps.m_vertexPdsSize = m_vertexPdsHeap.m_size;
	heaps.m_fragmentPdsCpu = (uint8_t *)m_fragmentPdsHeap.m_cpu;
	heaps.m_fragmentPdsBase = m_fragmentPdsHeap.m_gpu;
	heaps.m_fragmentPdsSize = m_fragmentPdsHeap.m_size;
	heaps.m_bufferMemoryCpu = (uint8_t *)m_bufferMemory.m_cpu;
	heaps.m_bufferMemoryBase = m_bufferMemory.m_gpu;
	heaps.m_bufferMemorySize = m_bufferMemory.m_size;
	m_defaultProvider = createDefaultProgramBundleProvider();
	if (m_defaultProvider != 0)
	{
		// The DMS vertex/fragment planners need the real USSE attribute-register budget the
		// driver reports (SGX543: 0x8C0 = 2240); a smaller fixed budget rejects large vertex
		// shaders such as GL1 lighting.
		setDefaultProgramBundleProviderUsseRegisterCount(m_defaultProvider,
			m_driver->getUsseRegisterCount());
	}
	if (m_defaultProvider != 0 &&
		initializeDefaultProgramBundleProvider(m_defaultProvider, heaps))
	{
		m_defaultProviderReady = 1;
	}
	else
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: ProgramLayer bundle provider unavailable; "
			"frames will be recorded but not submitted");
	}

	m_initialized = 1;
	SGXL_LOG_INFO("sgxl::RenderBackend: initialized (%ux%u, RT dataset 0x%08X, staging "
		"cpu=0x%08X dev=0x%08X)", m_width, m_height, m_renderTargetHandle,
		(uint32_t)(size_t)m_frameStaging.m_cpu, m_frameStaging.m_gpu);
	return true;
}

void RenderBackend::setProgramBundleProvider(ProgramBundleProvider *provider)
{
	m_provider = provider;
}

bool RenderBackend::ensureDepthHeap(uint32_t minimumBytes)
{
	if (m_depthHeapHandle != 0u)
	{
		return true;
	}
	if (m_driver == 0)
	{
		return false;
	}
	// Default initial size: the display depth surface + 64 KiB slack. FBO depth surfaces
	// join the same heap and grow it when auto-extend is enabled (the default).
	uint32_t defaultBytes = 0u;
	if (m_display != 0 && m_height != 0u)
	{
		defaultBytes = m_display->getPitch() * m_height * 4u + 0x10000u;
	}
	if (minimumBytes > defaultBytes)
	{
		// MSAA display depth (or a large fixed requirement) must fit the initial block when
		// the depth heap is fixed-size; auto-extend grows it otherwise.
		defaultBytes = minimumBytes;
	}
	const uint32_t initialBytes = m_depthHeapBytesCfg != 0u ? m_depthHeapBytesCfg
		: (defaultBytes != 0u ? defaultBytes : (minimumBytes != 0u ? minimumBytes : 0x10000u));
	// Depth/stencil surfaces must live in CDRAM: PVR allocates its ZS buffer with
	// SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW and maps it to the GPU (opengles1/sgxif.c
	// ZS overflow path), while ISP ZLS reads/writes cannot use the LPDDR user heap
	// (with USER_NC, every depth-tested group renders black with no crash).
	// libheap memblockType 2 = SCE_HEAP_OPT_MEMBLOCK_TYPE_CDRAM. When spillover is enabled,
	// failed CDRAM extension blocks fall back to USER_NC and finally PHYCONT.
	const uint32_t depthSpilloverCount = m_depthHeapSpilloverCfg != 0u ? 2u : 0u;
	if (!m_driver->createGpuHeap("sgxl_depth_heap", initialBytes, kMemblockTypeCdram,
			m_depthHeapAutoExtendCfg, &m_depthHeapHandle,
			depthSpilloverCount != 0u ? kDepthSpilloverTypes : 0, depthSpilloverCount))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: shared depth heap creation failed (initial=%u "
			"auto-extend=%u spillover=%u); no fallback", initialBytes,
			m_depthHeapAutoExtendCfg, m_depthHeapSpilloverCfg);
		m_depthHeapHandle = 0u;
		return false;
	}
	SGXL_LOG_INFO("sgxl::RenderBackend: shared depth heap created (initial=%u auto-extend=%u "
		"spillover=%u; display + FBO depth surfaces)", initialBytes,
		m_depthHeapAutoExtendCfg, m_depthHeapSpilloverCfg);
	return true;
}

void RenderBackend::destroyDisplayDepthSurface()
{
	// Frees only the display depth surface allocation; the shared depth heap (and any FBO
	// depth surfaces in it) stays alive.
	if (m_depthSurface.m_valid != 0u && m_depthHeapHandle != 0u && m_driver != 0)
	{
		m_driver->gpuHeapFree(m_depthHeapHandle, m_depthSurface.m_cpu);
	}
	zeroBytes(&m_depthSurface, sizeof(m_depthSurface));
	m_depthSurfaceAddress = 0u;
	m_depthStencilAddress = 0u;
	m_depthStencilSize = 0u;
	m_stencilZlsBits = 0u;
	m_depthZlsControl = 0u;
}

bool RenderBackend::createDisplayDepthSurface()
{
	if (m_driver == 0 || m_display == 0 || m_height == 0u)
	{
		return false;
	}
	destroyDisplayDepthSurface();
	// Packed S8D24 depth/stencil surface: 4 bytes per sample, depth D24 + stencil S8 in
	// the high byte. The hardware format word carries the stencil load/store enables, so
	// no separate stencil plane/base is needed (GXM SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24).
	// MSAA depth is sample-rate: 4X = 2x2 sample grid (stride 2*width, 2*height rows),
	// 2X = 1x2 (stride width, 2*height rows); see libgxm gxm.c init_depth_stencil_buffer.
	uint32_t samplesX = 1u, samplesY = 1u;
	if (m_msaaMode != 0u && !msaaModeSampleCounts(m_msaaMode, &samplesX, &samplesY))
	{
		samplesX = 1u;
		samplesY = 1u;
	}
	const uint32_t alignedWidth = (m_width + 31u) & ~31u;
	const uint32_t alignedHeight = (m_height + 31u) & ~31u;
	uint32_t depthStride = m_display->getPitch();
	uint32_t depthSize = depthStride * m_height * 4u;
	if (m_msaaMode != 0u)
	{
		depthStride = alignedWidth * samplesX;
		depthSize = depthStride * alignedHeight * 4u * samplesY;
	}
	if (!ensureDepthHeap(depthSize + 0x10000u))
	{
		return false;
	}
	uint32_t depthDeviceAddress = 0;
	void *depthCpu = m_driver->gpuHeapAllocate(m_depthHeapHandle, depthSize,
		4096u, &depthDeviceAddress);
	if (depthCpu == 0 || depthDeviceAddress == 0)
	{
		// Hard error: no fallback surface and no other heap. The shared heap (and any FBO
		// depth surfaces already allocated from it) is left intact.
		SGXL_LOG_ERROR("sgxl::RenderBackend: shared depth heap allocation failed for the "
			"display depth (need=%u auto-extend=%u); no fallback", depthSize,
			m_depthHeapAutoExtendCfg);
		return false;
	}
	zeroBytes(depthCpu, depthSize);
	zeroBytes(&m_depthSurface, sizeof(m_depthSurface));
	m_depthSurface.m_cpu = depthCpu;
	m_depthSurface.m_gpu = depthDeviceAddress;
	m_depthSurface.m_size = depthSize;
	m_depthSurface.m_valid = 1u;
	m_depthSurfaceAddress = depthDeviceAddress;
	m_depthStencilAddress = 0u;
	m_depthStencilSize = 0u;
	m_stencilZlsBits = 0u; // SLOADEN/SSTOREEN come from the format word
	m_depthZlsControl = 0x00011000u | 0x00100000u | 0x01266000u |
		((((depthStride >> 5u) - 1u) << 3u) & 0x7F8u);
	SGXL_LOG_INFO("sgxl::RenderBackend: depth surface dev=0x%08X size=0x%08X "
		"zls=0x%08X (stride %u samples, S8D24 tiled)", depthDeviceAddress,
		depthSize, m_depthZlsControl, depthStride);
	return true;
}

bool RenderBackend::createRenderTarget()
{
	if (m_driver == 0 || m_display == 0)
	{
		return false;
	}

	RenderTargetDesc desc;
	zeroBytes(&desc, sizeof(desc));
	desc.m_width = m_width;
	desc.m_height = m_height;
	desc.m_stride = m_display->getPitch();
	desc.m_format = SGXL_TEXTURE_FORMAT_A8B8G8R8;
	desc.m_type = 0;
	desc.m_msaaMode = m_msaaMode;
	desc.m_hasDepth = 0;
	desc.m_hasStencil = 0;
	desc.m_isDisplayBuffer = 1;

	RenderTargetBindings bindings;
	zeroBytes(&bindings, sizeof(bindings));
	bindings.m_hDevCookie = m_driver->getDeviceCookie();
	bindings.m_hRenderContext = m_driver->getRenderContextHandle();
	// Multi-kick logical frames: one logical frame uses one RT dataset scene.
	bindings.m_scenesPerFrame = 1u;
	bindings.m_flags = 0;
	// RT data/sync block: the kernel's internal RT data/sync structures are backed by
	// this block, which is deliberately over-allocated (4 MiB) instead of relying on the
	// exact retail lower-bound computation. An undersized block makes the 3D stage fetch
	// RT data outside the mapped block and fault right after SGXKickTA returns.
	bindings.m_extraDriverMemBytes = 0x400000;

	SGXL_LOG_INFO("sgxl::RenderBackend: creating RT dataset (%ux%u, stride %u, "
		"A8B8G8R8, scenesPerFrame=1)", m_width, m_height, desc.m_stride);
	if (!m_renderTarget.initialize(m_driver->getMemory(), desc, bindings))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: RenderTarget::initialize failed");
		return false;
	}
	SGXL_LOG_INFO("sgxl::RenderBackend: RT memblock ready, calling Driver::addRenderTarget");
	if (!m_driver->addRenderTarget(m_renderTarget))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: Driver::addRenderTarget failed "
			"(SGXAddRenderTarget rc above)");
		m_renderTarget.terminate();
		return false;
	}
	m_renderTargetHandle = m_renderTarget.getRTDataSetHandle();
	m_renderTarget.setGpuAddress(m_display->getBackBufferGpuAddress());
	m_renderTargetValid = 1;
	SGXL_LOG_INFO("sgxl::RenderBackend: RT dataset handle 0x%08X ready", 
		m_renderTargetHandle);
	return true;
}

bool RenderBackend::resizeDisplay(uint32_t width, uint32_t height)
{
	if (m_initialized == 0 || m_display == 0 || m_driver == 0 ||
		width == 0u || height == 0u)
	{
		return false;
	}
	if (width == m_width && height == m_height)
	{
		return true;
	}
	bool deviceOk = false;
	if (!Display::probeResolutionSupport(width, height, &deviceOk) || !deviceOk)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: resizeDisplay unsupported mode %ux%u",
			width, height);
		return false;
	}
	finish();
	// Drop the render targets that depend on the previous display geometry; the FBO render
	// target is recreated lazily, the display render target right below.
	if (m_renderTargetValid != 0u && m_driver != 0)
	{
		m_driver->removeRenderTarget(m_renderTargetHandle);
		m_renderTarget.terminate();
		m_renderTargetHandle = 0u;
		m_renderTargetValid = 0u;
	}
	destroyFboRenderTarget();
	destroyDisplayDepthSurface();
	if (!m_display->resize(width, height))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: resizeDisplay could not reallocate the "
			"display surfaces (%ux%u)", width, height);
		return false;
	}
	m_width = width;
	m_height = height;
	if (!createDisplayDepthSurface())
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: resizeDisplay depth surface allocation failed");
	}
	if (!createRenderTarget())
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: resizeDisplay render target creation failed "
			"(%ux%u)", width, height);
		return false;
	}
	m_surfaceCleared = 0u;
	m_boundFramebuffer = 0u;
	m_frameSurfaceCaptured = 0u;
	m_frameSurfaceColorFormat = 0u;
	m_frameSurfaceAddress = 0u;
	SGXL_LOG_INFO("sgxl::RenderBackend: display resized to %ux%u (pitch %u)",
		width, height, m_display->getPitch());
	return true;
}

void RenderBackend::destroyFboRenderTarget()
{
	if (m_fboRenderTargetValid != 0u)
	{
		m_driver->removeRenderTarget(m_fboRenderTargetHandle);
		m_fboRenderTarget.terminate();
		m_fboRenderTargetValid = 0u;
		m_fboRenderTargetHandle = 0u;
		m_fboRenderTargetWidth = 0u;
		m_fboRenderTargetHeight = 0u;
		m_fboRenderTargetStride = 0u;
		m_fboRenderTargetMsaaMode = 0u;
	}
}

bool RenderBackend::ensureFboRenderTarget(uint32_t width, uint32_t height,
	uint32_t stridePixels, uint32_t msaaMode)
{
	if (width == 0u || height == 0u || stridePixels < width || m_driver == 0)
	{
		return false;
	}
	if (m_fboRenderTargetValid != 0u &&
		m_fboRenderTargetWidth == width && m_fboRenderTargetHeight == height &&
		m_fboRenderTargetStride == stridePixels &&
		m_fboRenderTargetMsaaMode == msaaMode)
	{
		return true;
	}
	destroyFboRenderTarget();
	RenderTargetDesc desc;
	zeroBytes(&desc, sizeof(desc));
	desc.m_width = width;
	desc.m_height = height;
	desc.m_stride = stridePixels;
	desc.m_format = SGXL_TEXTURE_FORMAT_A8B8G8R8;
	desc.m_type = 0;
	desc.m_msaaMode = msaaMode <= 2u ? msaaMode : 0u;
	desc.m_hasDepth = 0;
	desc.m_hasStencil = 0;
	desc.m_isDisplayBuffer = 0;
	RenderTargetBindings bindings;
	zeroBytes(&bindings, sizeof(bindings));
	bindings.m_hDevCookie = m_driver->getDeviceCookie();
	bindings.m_hRenderContext = m_driver->getRenderContextHandle();
	bindings.m_scenesPerFrame = 1u;
	bindings.m_flags = 0;
	bindings.m_extraDriverMemBytes = 0x400000;
	if (!m_fboRenderTarget.initialize(m_driver->getMemory(), desc, bindings))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: FBO RenderTarget::initialize failed (%ux%u)",
			(unsigned)width, (unsigned)height);
		return false;
	}
	if (!m_driver->addRenderTarget(m_fboRenderTarget))
	{
		m_fboRenderTarget.terminate();
		SGXL_LOG_ERROR("sgxl::RenderBackend: Driver::addRenderTarget(FBO) failed");
		return false;
	}
	m_fboRenderTargetHandle = m_fboRenderTarget.getRTDataSetHandle();
	m_fboRenderTargetValid = 1u;
	m_fboRenderTargetWidth = width;
	m_fboRenderTargetHeight = height;
	m_fboRenderTargetStride = stridePixels;
	m_fboRenderTargetMsaaMode = msaaMode <= 2u ? msaaMode : 0u;
	SGXL_LOG_WARN("sgxl::RenderBackend: FBO RT dataset handle=0x%08X %ux%u stride=%u msaa=%u",
		(unsigned)m_fboRenderTargetHandle, (unsigned)width, (unsigned)height,
		(unsigned)stridePixels, m_fboRenderTargetMsaaMode);
	return true;
}

bool RenderBackend::allocateBlock(uint32_t purpose, uint32_t size, uint32_t alignment,
	uint32_t flags, const char *name, DeviceMemAllocation *out)
{
	if (m_driver == 0 || out == 0)
	{
		return false;
	}
	DeviceMemory &memory = m_driver->getMemory();
	SGXL_LOG_INFO("sgxl::RenderBackend: allocating %s (purpose=%u size=%u align=%u "
		"flags=0x%08X, liveDevMem=%u)", name, purpose, size, alignment, flags,
		memory.getLiveDeviceMemCount());
	if (memory.allocateDeviceMem(purpose, size, alignment, flags, out))
	{
		SGXL_LOG_INFO("sgxl::RenderBackend: %s ok cpu=0x%08X dev=0x%08X size=0x%08X "
			"(liveDevMem=%u)", name, (uint32_t)(size_t)out->m_cpu, out->m_gpu,
			out->m_size, memory.getLiveDeviceMemCount());
		return true;
	}

	// Block-allocation retry recipe: 4096-byte alignment; the NC generic attribute set
	// (READ|WRITE|NO_SYNCOBJ|NO_GPU_VIRTUAL_ON_ALLOC = 0x40000B) first, then the
	// cache-consistent generic set. The first failure is expected for some heaps
	// (e.g. align=32/flags=0x9 is rejected with INVALID_PARAMS) and is retried quietly.
	const uint32_t retryFlags[2] = { kAttribPsp2GenericNc, kAttribPsp2Generic };
	for (uint32_t i = 0; i < 2; i++)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: %s recipe flags=0x%08X align=%u rejected; "
			"retrying flags=0x%08X align=4096 (liveDevMem=%u)", name, flags, alignment,
			retryFlags[i], memory.getLiveDeviceMemCount());
		if (memory.allocateDeviceMem(purpose, size, 4096u, retryFlags[i], out))
		{
			SGXL_LOG_INFO("sgxl::RenderBackend: %s ok (retry flags=0x%08X) cpu=0x%08X "
				"dev=0x%08X size=0x%08X (liveDevMem=%u)", name, retryFlags[i],
				(uint32_t)(size_t)out->m_cpu, out->m_gpu, out->m_size,
				memory.getLiveDeviceMemCount());
			return true;
		}
	}
	SGXL_LOG_ERROR("sgxl::RenderBackend: %s allocation failed (all recipes, "
		"liveDevMem=%u)", name, memory.getLiveDeviceMemCount());
	return false;
}

bool RenderBackend::carveArena(uint32_t size, uint32_t alignment,
	DeviceMemAllocation *view)
{
	if (m_generalArena.m_valid == 0u || view == 0 || alignment == 0u)
	{
		return false;
	}
	const uint32_t offset = (m_arenaUsed + alignment - 1u) & ~(alignment - 1u);
	if (offset > m_generalArena.m_size || size > m_generalArena.m_size - offset)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: general arena exhausted (%u+%u > %u)",
			offset, size, m_generalArena.m_size);
		return false;
	}
	memset(view, 0, sizeof(*view));
	view->m_cpu = (uint8_t *)m_generalArena.m_cpu + offset;
	view->m_gpu = m_generalArena.m_gpu + offset;
	view->m_size = size;
	// Every consumer guarded by m_valid (vertex-PDS staging, uniform-DMA staging, buffer
	// memory) skips its work when the flag is clear: the patched vertex PDS with the
	// stream addresses would not be uploaded, which faults the draw path.
	view->m_valid = 1u;
	m_arenaUsed = offset + size;
	return true;
}

bool RenderBackend::allocateUsseBlock(uint32_t purpose, uint32_t preferredSize,
	const char *name, DeviceMemAllocation *out)
{
	if (m_driver == 0 || out == 0)
	{
		return false;
	}
	DeviceMemory &memory = m_driver->getMemory();
	// USSE code-block recipe: the PVR VUSSE/FUSSE blocks come from heaps 5/4 with
	// PVRSRV_PSP2_GENERIC_MEMORY_ATTRIB_NC and USSE-page alignment (size/align 0x1000);
	// gxm's align 0x10 / 0x400009 internal-heap recipe is kept as fallback (retail
	// firmware rejects it from both heap sets).
	const uint32_t attributes[3] = { kAttribPsp2GenericNc, kAttribUsseCode,
		kAttribPsp2Generic };
	const uint32_t sizes[4] = { preferredSize, 16u * 1024u, 8u * 1024u,
		4u * 1024u };
	const uint32_t alignments[2] = { 4096u, 16u };
	for (uint32_t al = 0; al < 2; al++)
	{
		for (uint32_t s = 0; s < 4; s++)
		{
			for (uint32_t a = 0; a < 3; a++)
			{
				const uint32_t alignment = alignments[al];
				const uint32_t size = (sizes[s] + alignment - 1u) & ~(alignment - 1u);
				SGXL_LOG_INFO("sgxl::RenderBackend: allocating %s (purpose=%u size=%u "
					"align=%u flags=0x%08X, liveDevMem=%u)", name, purpose, size,
					alignment, attributes[a], memory.getLiveDeviceMemCount());
				if (memory.allocateDeviceMem(purpose, size, alignment, attributes[a],
					out))
				{
				// The ProgramLayer encodes USSE code refs bank-relative to the heap base
				// with firstBank 0 (vertex heap 5) / 4 (fragment heap 4); verify the
				// allocation really landed inside that heap so the base the provider
				// gets is the same device region the hardware expects.
				const DeviceHeapInfo *heap = memory.getHeapInfo(purpose);
				if (heap != 0 &&
					(out->m_gpu < heap->m_devBase ||
					 out->m_gpu >= heap->m_devBase + heap->m_size))
				{
					SGXL_LOG_ERROR("sgxl::RenderBackend: %s dev=0x%08X outside heap "
						"base=0x%08X size=0x%08X", name, out->m_gpu, heap->m_devBase,
						heap->m_size);
				}
				SGXL_LOG_INFO("sgxl::RenderBackend: %s ok cpu=0x%08X dev=0x%08X "
					"size=0x%08X flags=0x%08X heapId=0x%08X heapBase=0x%08X "
					"(liveDevMem=%u)", name, (uint32_t)(size_t)out->m_cpu, out->m_gpu,
					out->m_size, attributes[a], heap != 0 ? heap->m_heapId : 0u,
					heap != 0 ? heap->m_devBase : 0u, memory.getLiveDeviceMemCount());
				return true;
			}
				SGXL_LOG_WARN("sgxl::RenderBackend: %s size=%u align=%u flags=0x%08X "
					"rejected (liveDevMem=%u); trying next recipe", name, size,
					alignment, attributes[a], memory.getLiveDeviceMemCount());
			}
		}
	}
	SGXL_LOG_ERROR("sgxl::RenderBackend: %s allocation failed (all attrs/sizes, "
		"liveDevMem=%u)", name, memory.getLiveDeviceMemCount());
	return false;
}

void RenderBackend::destroyRenderTarget()
{
	if (m_renderTargetValid != 0 && m_driver != 0)
	{
		m_driver->removeRenderTarget(m_renderTarget.getRTDataSetHandle());
		m_renderTarget.terminate();
	destroyFboRenderTarget();
	}
	m_renderTargetValid = 0;
	m_fboRenderTargetHandle = 0;
	m_fboRenderTargetValid = 0;
	m_fboRenderTargetWidth = 0;
	m_fboRenderTargetHeight = 0;
	m_fboRenderTargetStride = 0;
	m_fboRenderTargetMsaaMode = 0;
	m_renderTargetHandle = 0;
}

void RenderBackend::shutdown()
{
#ifdef SGXL_OPTION_THREADED_STAGING
	cpuWorkerPoolShutdown();
#endif
	// Failure-safe unwind: initialize() calls this on every error path (possibly before
	// m_initialized is set), so it must free whatever was partially created and leave no
	// dangling handles (a partial init must not leak the RT dataset and device allocations
	// or crash on the NullBackend fallback path).
	if (m_defaultProviderReady != 0 && m_defaultProvider != 0)
	{
		shutdownDefaultProgramBundleProvider(m_defaultProvider);
		m_defaultProviderReady = 0;
	}
	if (m_driver != 0)
	{
		m_driver->finish();
		if (m_driver->getMemory().isInitialized())
		{
			if (m_generalArena.m_valid != 0u)
			{
				if (m_arenaFromHeap != 0u && m_arenaHeapHandle != 0u)
				{
					m_driver->gpuHeapFree(m_arenaHeapHandle, m_generalArena.m_cpu);
					m_driver->destroyGpuHeap(m_arenaHeapHandle);
					m_arenaHeapHandle = 0u;
					m_arenaFromHeap = 0u;
					zeroBytes(&m_generalArena, sizeof(m_generalArena));
				}
				else
				{
					m_driver->getMemory().freeDeviceMem(m_generalArena);
				}
			}
			if (m_depthSurface.m_valid != 0u && m_depthHeapHandle != 0u)
			{
				m_driver->gpuHeapFree(m_depthHeapHandle, m_depthSurface.m_cpu);
				zeroBytes(&m_depthSurface, sizeof(m_depthSurface));
				m_depthSurfaceAddress = 0u;
				m_depthZlsControl = 0u;
			}
			if (m_depthHeapHandle != 0u && m_driver != 0)
			{
				m_driver->destroyGpuHeap(m_depthHeapHandle);
				m_depthHeapHandle = 0u;
			}
			if (m_textureHeapHandle != 0u && m_driver != 0)
			{
				// Texture blocks are individual heap allocations; destroying the heap releases
				// any blocks still live (textures are normally freed before this point).
				m_driver->destroyGpuHeap(m_textureHeapHandle);
				m_textureHeapHandle = 0u;
			}
			if (m_persistentIndexHeapHandle != 0u && m_driver != 0)
			{
				m_driver->destroyGpuHeap(m_persistentIndexHeapHandle);
			}
			m_persistentIndexHeapHandle = 0u;
			m_persistentIndexGpu = 0u;
			m_persistentIndexShiftGpu = 0u;
			m_persistentIndexCapacity = 0u;
			m_persistentIndexEnabled = 0u;
			m_persistentIndexFirstEnabled = 0u;
			zeroBytes(m_uniformBufferSlots, sizeof(m_uniformBufferSlots));
			zeroBytes(m_pdsStagingSlots, sizeof(m_pdsStagingSlots));
			zeroBytes(m_fragmentTextureStateSlots, sizeof(m_fragmentTextureStateSlots));
			zeroBytes(m_dmaStagingSlots, sizeof(m_dmaStagingSlots));
			zeroBytes(m_fragmentDmaStagingSlots, sizeof(m_fragmentDmaStagingSlots));
			m_clientStageCacheGpu = 0u;
			m_clientStageCacheCpu = 0;
			m_clientStageCacheEnabled = 0u;
			if (m_vertexUsseHeap.m_valid != 0u) { m_driver->getMemory().freeDeviceMem(m_vertexUsseHeap); }
			if (m_fragmentUsseHeap.m_valid != 0u) { m_driver->getMemory().freeDeviceMem(m_fragmentUsseHeap); }
	if (m_clearTexture.m_valid != 0u)
	{
		m_driver->getMemory().unmapMemBlockFromGpu(m_clearTexture);
		m_driver->getMemory().freeMemBlock(m_clearTexture);
	}
	if (m_clearTextureDev.m_valid != 0u)
	{
		// m_clearTextureDev may be a general-arena carve rather than its own device
		// allocation: carved views have no memInfo handle and must not be passed to
		// freeDeviceMem (the arena itself is freed above); just drop the view.
		if (m_clearTextureDev.m_memInfoHandle == 0u)
		{
			zeroBytes(&m_clearTextureDev, sizeof(m_clearTextureDev));
		}
		else
		{
			m_driver->getMemory().freeDeviceMem(m_clearTextureDev);
		}
	}
	if (m_vertexPdsHeap.m_valid != 0u) { m_driver->getMemory().freeDeviceMem(m_vertexPdsHeap); }
			if (m_fragmentPdsHeap.m_valid != 0u) { m_driver->getMemory().freeDeviceMem(m_fragmentPdsHeap); }
		}
	}
	zeroBytes(&m_generalArena, sizeof(m_generalArena));
	m_arenaUsed = 0;
	zeroBytes(&m_uploadStaging, sizeof(m_uploadStaging));
	// Query result buffer is a view into m_generalArena; drop the view and active query state.
	zeroBytes(&m_queryResultBuffer, sizeof(m_queryResultBuffer));
	m_queryVisibilityIndex = query::kNoCounterIndex;
	m_queryVisibilityOp = 0u;
	clearQueryOutstanding();
	if (m_sequentialIndexTemplate != 0)
	{
		mem::deallocate(m_sequentialIndexTemplate);
	}
	m_sequentialIndexTemplate = 0;
	m_sequentialIndexTemplateCapacity = 0;
	m_sequentialIndexTemplateFirst = 0;
	m_sequentialIndexTemplateCount = 0;
	if (m_clientStageShadow != 0)
	{
		mem::deallocate(m_clientStageShadow);
		m_clientStageShadow = 0;
	}
	m_clientStageCacheEntryCount = 0u;
	m_clientStageCacheUsedBytes = 0u;
	zeroBytes(m_clientStageCache, sizeof(m_clientStageCache));
	zeroBytes(&m_clientStageCacheSlot, sizeof(m_clientStageCacheSlot));
	zeroBytes(&m_frameStaging, sizeof(m_frameStaging));
	m_pipelinePresent = 0u;
	m_pipelineFramePrepared = 0u;
	m_pipelineHasPending = 0u;
	m_frameStagingParity = 0u;
	m_frameStagingOffset = 0u;
	m_frameStagingPerFrameBytes = 0u;
	zeroBytes(&m_bufferMemory, sizeof(m_bufferMemory));
	zeroBytes(&m_uniformBuffer, sizeof(m_uniformBuffer));
	zeroBytes(&m_dmaStagingBlock, sizeof(m_dmaStagingBlock));
	zeroBytes(&m_fragmentDmaStagingBlock, sizeof(m_fragmentDmaStagingBlock));
	zeroBytes(&m_pdsStagingBlock, sizeof(m_pdsStagingBlock));
	zeroBytes(&m_vertexUsseHeap, sizeof(m_vertexUsseHeap));
	zeroBytes(&m_fragmentUsseHeap, sizeof(m_fragmentUsseHeap));
	zeroBytes(&m_vertexPdsHeap, sizeof(m_vertexPdsHeap));
	zeroBytes(&m_fragmentPdsHeap, sizeof(m_fragmentPdsHeap));
	zeroBytes(m_buffers, sizeof(m_buffers));
	zeroBytes(m_textures, sizeof(m_textures));
	zeroBytes(m_textureUnitHandles, sizeof(m_textureUnitHandles));
	zeroBytes(m_programs, sizeof(m_programs));
	zeroBytes(m_framebuffers, sizeof(m_framebuffers));
	destroyRenderTarget();
	m_driver = 0;
	m_display = 0;
	m_provider = 0;
	m_defaultProvider = 0;
	m_initialized = 0;
	// Failure-safe unwind invariant: every owned handle/allocation is zeroed here, so the
	// Library NullBackend fallback and later terminate can never touch stale state.
	SGXL_VERIFY(m_driver == 0 && m_display == 0 && m_generalArena.m_valid == 0u &&
		m_vertexUsseHeap.m_valid == 0u && m_fragmentUsseHeap.m_valid == 0u &&
		m_vertexPdsHeap.m_valid == 0u && m_fragmentPdsHeap.m_valid == 0u &&
		m_renderTargetValid == 0u && m_defaultProvider == 0);
	SGXL_LOG_INFO("sgxl::RenderBackend: shut down (partial init safe; all handles zeroed)");
}

bool RenderBackend::isInitialized() const
{
	return m_initialized != 0;
}

const BackendCaps &RenderBackend::getCaps() const
{
	return m_caps;
}

void RenderBackend::resetFrame()
{
	m_frameStagingUsed = 0;
	m_drawCount = 0;
	m_clearValid = 0;
	m_frameSubmitted = 0;
	m_clearColourValid = 0;
	m_clearDrawIndex = 0;
	m_hasClearDrawGroup = 0;
	m_deferredPending = 0;
	m_deferredFirstDraw = 0;
	m_deferredDrawCount = 0;
	m_attributeCount = 0;
	// m_draws is NOT cleared here: RenderBackend::draw() initialises every field a consumer
	// can read, and no consumer reads beyond m_drawCount. Zeroing the whole 512-record table
	// (uncached memory) every frame would add a large per-frame memset.
}

bool RenderBackend::reserveStaging(uint32_t bytes, uint32_t alignment,
	GpuAddress *deviceAddress, void **cpuAddress)
{
	if (alignment == 0)
	{
		alignment = 4;
	}
	const uint32_t perFrameBytes = m_frameStagingPerFrameBytes != 0u
		? m_frameStagingPerFrameBytes : m_frameStaging.m_size;
	const uint32_t offset = (m_frameStagingUsed + alignment - 1u) & ~(alignment - 1u);
	if ((uint64_t)offset + bytes > perFrameBytes)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: frame staging exhausted (%u + %u > %u)",
			offset, bytes, perFrameBytes);
		return false;
	}
	m_frameStagingUsed = offset + bytes;
	const uint32_t frameOffset = m_frameStagingOffset;
	*deviceAddress = m_frameStaging.m_gpu + frameOffset + offset;
	*cpuAddress = (uint8_t *)m_frameStaging.m_cpu + frameOffset + offset;
	return true;
}

uint32_t RenderBackend::nextHandle()
{
	static uint32_t s_next = 1;
	return s_next++;
}

void RenderBackend::beginFrame()
{
	const sgxl::time::ProcessTimer beginFrameTimer;
	// Tokens already queued belong to frames whose buffers are pending the pipelined flip;
	// any kick submitted during this frame starts at this index.
	m_frameKickTokenStart = m_frameKickTokenCount;
	m_overlapFrame = 0u;
	m_surfaceCleared = 0u;
	m_frameUsedFramebuffer = 0u;
	m_frameSurfaceCaptured = 0u;
	m_frameDepthValid = 0u;
	m_frameDepthAddress = 0u;
	m_frameDepthZlsControl = 0u;
	m_depthCleared = 0u;
	m_depthClearedFramebuffer = 0u;
	m_depthClearedFull = 1u;
	m_depthClearedKickPending = 0u;
	m_stencilCleared = 0u;
	m_stencilClearedFramebuffer = 0u;
	m_stencilClearedFull = 1u;
	m_stencilClearedKickPending = 0u;
	m_clearStencilValue = 0u;
	m_frameKickCount = 0u;
	if (m_pipelinePresent != 0u)
	{
		// Pipelined present: the previous frames' GPU work may still be running while the
		// CPU records this frame. Switch to the other frame-staging half; before reusing
		// that half, wait the tokens of the frame that last used it (two frames back).
		// With the async display queue this is the depth-2 swapchain wait point (GXM/PVR DC
		// model) and it runs here instead of in present().
		const uint32_t nextParity = m_frameStagingParity ^ 1u;
		waitParityKickTokens(nextParity);
		m_frameStagingParity = nextParity;
		m_frameStagingOffset = ((m_frameStagingParity & 1u) != 0u)
			? m_frameStagingPerFrameBytes : 0u;
		m_pipelineFramePrepared = 0u;
	}
	else
	{
		m_frameStagingOffset = 0u;
		if (m_defaultProviderReady != 0u && m_defaultProvider != 0)
		{
			// Program-layer per-frame program heaps are reclaimed once here, not per kick:
			// resetting them between two kicks of the same frame would overwrite the previous
			// kick's programs while the GPU could still be executing them.
			beginFrameDefaultProgramBundleProvider(m_defaultProvider);
		}
	}
	if (m_initialized == 0 || m_driver == 0 || m_display == 0)
	{
		return;
	}
	resetFrame();
	// RenderTarget 0 is the display back buffer; the dataset itself is dimension-only
	// (the colour surface address goes to the PBE kick fields each frame).
	if (m_renderTargetValid != 0)
	{
		const uint32_t gpuAddress = m_display->getBackBufferGpuAddress();
		m_renderTarget.setGpuAddress(gpuAddress);
		if (gpuAddress == 0)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: display back buffer is not GPU-mapped");
		}
	}
	m_statsBeginFrameUs += beginFrameTimer.getElapsedUs();
#ifdef SGXL_OPTION_PROFILE
	g_profBeginEndUs = sgxl::time::getProcessTimeUs();
#endif
}

bool RenderBackend::fillClearColorTexture(uint32_t *outAddress, uint32_t *outWidth,
	uint32_t *outHeight)
{
	if (outAddress == 0 || outWidth == 0 || outHeight == 0 || m_clearTextureValid == 0u)
	{
		return false;
	}
	void *textureCpu = m_clearTexture.m_valid != 0u ? m_clearTexture.m_cpu :
		m_clearTextureDev.m_cpu;
	const GpuAddress textureGpu = m_clearTexture.m_valid != 0u ? m_clearTexture.m_gpu :
		m_clearTextureDev.m_gpu;
	if (textureCpu == 0 || textureGpu == 0u)
	{
		return false;
	}
	// A8B8G8R8 memory bytes are R,G,B,A; the source colour is 0xAARRGGBB (R in bits
	// 16..23). The texel word written must be 0xAABBGGRR so byte0=R, byte1=G, byte2=B,
	// byte3=A; the reference background texture format is also U8U8U8U8_ARGB.
	uint32_t channel[4];
	for (uint32_t i = 0; i < 4u; i++)
	{
		float value = m_clear.m_color[i];
		if (value < 0.0f) { value = 0.0f; }
		if (value > 1.0f) { value = 1.0f; }
		channel[i] = (uint32_t)(value * 255.0f + 0.5f);
	}
	const uint32_t pixel = (channel[3] << 24) | (channel[2] << 16) |
		(channel[1] << 8) | channel[0];
	*outAddress = textureGpu;
	*outWidth = 4u;
	*outHeight = 4u;
	// Overlap safety: the background object of an in-flight previous frame may still sample
	// this solid-colour texture. Writing the identical pixel is a no-op, so skip it; only a
	// real clear-colour change waits the in-flight frames before overwriting the texture.
	if (m_clearTexturePixelValid != 0u && m_clearTexturePixel == pixel)
	{
		return true;
	}
	if (m_clearTexturePixelValid != 0u && m_pipelinePresent != 0u &&
		(m_frameKickTokenCount != 0u || m_pipelineHasPending != 0u))
	{
		const sgxl::time::ProcessTimer waitTimer;
		(void)waitPipelineTokens();
		m_statsGpuWaitUs += waitTimer.getElapsedUs();
	}
	uint32_t *texels = (uint32_t *)textureCpu;
	for (uint32_t i = 0; i < 16u; i++)
	{
		texels[i] = pixel;
	}
	m_clearTexturePixel = pixel;
	m_clearTexturePixelValid = 1u;
	return true;
}

void RenderBackend::markSurfaceCleared()
{
	m_surfaceCleared = 1u;
}

void RenderBackend::setDepthClearValue(float value)
{
	m_depthClearValue = value;
}

void RenderBackend::setDepthStoreRequired(bool required)
{
	m_depthStoreRequired = required ? 1u : 0u;
}

void RenderBackend::markDepthCleared()
{
	m_depthCleared = 1u;
	m_depthClearedFramebuffer = m_boundFramebuffer;
	// A scissored depth clear only initialises part of the surface: the rest must still be
	// loaded, so force a ZLS load unless the clear covers the full target (PVR does the same).
	m_depthClearedFull = 1u;
	if (m_drawCount > 0u)
	{
		const DrawRecord &clearDraw = m_draws[m_drawCount - 1u];
		if (clearDraw.m_desc.m_scissorState[0] != 0u)
		{
			m_depthClearedFull = 0u;
		}
	}
}

void RenderBackend::markStencilCleared(uint32_t value, bool scissored)
{
	m_stencilCleared = 1u;
	m_clearStencilValue = value & 0xFFu;
	m_stencilClearedFramebuffer = m_boundFramebuffer;
	// A scissored stencil clear only initialises part of the surface: the rest must still be
	// loaded, so force a ZLS load unless the clear covers the full target.
	m_stencilClearedFull = scissored ? 0u : 1u;
}

namespace
{
// Diagnostic: frame-bundle word dumps are written to ux0:data/sgxl_bundle.txt when
// SgxlOptionsExt::dump_bundle is set (a single kick can be hundreds of lines; UART transfer
// is far too slow and truncates the dump). Announced with a WARN line containing the path.
FILE *g_bundleFile = 0;
bool g_bundleEnabled = false;
bool g_bundleChecked = false;

void bundleLog(const char *fmt, ...)
{
	if (!g_bundleChecked)
	{
		g_bundleChecked = true;
		if (runtime::ext().dump_bundle != 0)
		{
			dbg::warnFileWrite("ux0:data/sgxl_bundle.txt", "frame-bundle dump");
			g_bundleEnabled = true;
			g_bundleFile = fopen("ux0:data/sgxl_bundle.txt", "wb");
		}
	}
	if (!g_bundleEnabled || g_bundleFile == 0)
	{
		return;
	}
	va_list args;
	va_start(args, fmt);
	vfprintf(g_bundleFile, fmt, args);
	va_end(args);
	fputc('\n', g_bundleFile);
	fflush(g_bundleFile);
}
} // namespace

bool RenderBackend::submitRecordedFrame(bool lastKickOfFrame)
{
	const sgxl::time::ProcessTimer submitTimer;
	const uint32_t drawCount = m_kickDrawCount;
	const uint32_t clearValid = m_kickClearValid;
	const uint32_t firstDrawIndex = m_kickFirstDraw;

	{
		static uint32_t s_entryLogs = 0u;
		if (s_entryLogs < 20u)
		{
			SGXL_LOG_INFO("sgxl::RenderBackend: submitRecordedFrame enter submitted=%u "
				"draws=%u clear=%u frame=%u", m_frameSubmitted, drawCount, clearValid,
				m_frameIndex);
			s_entryLogs++;
		}
	}
	if (m_initialized == 0)
	{
		return false;
	}
	if (m_frameSubmitted != 0)
	{
		SGXL_LOG_INFO("sgxl::RenderBackend: submitRecordedFrame early return (kick in flight)");
		return true;
	}
	if (clearValid == 0 && drawCount == 0)
	{
		return false;
	}
	const uint32_t groupProgram = drawCount > 0 ? m_draws[firstDrawIndex].m_program : m_boundProgram;
	ProgramRecord *program = findProgram(groupProgram);

	FrameProgramBundle bundle;
	zeroBytes(&bundle, sizeof(bundle));
	// Provider output is hoisted: the default provider fills it for the frame; the
	// external-provider path leaves it zeroed (sampler bindings handled externally).
	BundleFrameOutputPOD output;
	zeroBytes(&output, sizeof(output));
	// Render-surface selection: an off-screen framebuffer redirects the kick to its
	// attached colour texture; otherwise the display back buffer is used.
	uint32_t surfaceWidth = m_width;
	uint32_t surfaceHeight = m_height;
	uint32_t surfacePitch = m_display->getPitch();
	uint32_t surfaceAddress = m_display->getBackBufferGpuAddress();
	uint32_t surfaceCleared = m_surfaceCleared;
	uint32_t surfaceColorFormat = 0u;
	uint32_t surfaceIsFramebuffer = 0u;
	uint32_t surfaceMsaaMode = m_msaaMode;
	{
		const FramebufferRecord *framebuffer = getBoundFramebufferRecord();
		if (framebuffer != 0 && framebuffer->m_surfaceValid != 0)
		{
			surfaceWidth = framebuffer->m_surfaceWidth;
			surfaceHeight = framebuffer->m_surfaceHeight;
			// ProgramBundleInput / provider pitch is in PIXELS (display getPitch() is
			// pixels too); the FBO stride is already stored in pixels.
			surfacePitch = framebuffer->m_surfaceStridePixels;
			surfaceAddress = framebuffer->m_surfaceAddress;
			// Colour-surface format: 0 = A8B8G8R8, 1 = F16F16F16F16, 2 = sRGB-on-A8,
			// 3 = U8_R (1 bpp, GL_RED/GL_R8). buildFrameSubmission/ProgramBundleInput select the
			// RT/PBE path from this format; the scalar for a U8_R target is in the R channel.
			surfaceColorFormat = framebuffer->m_surfaceColorFormat;
			surfaceIsFramebuffer = 1u;
			surfaceMsaaMode = framebuffer->m_msaaMode;
			// The display-buffer "already cleared" tracking does not apply to FBO surfaces:
			// each clear request must be honoured on the FBO.
			surfaceCleared = 0u;
		}
	}
	if (m_frameSurfaceCaptured != 0u && m_frameSurfaceWidth != 0u && m_frameSurfaceHeight != 0u)
	{
		// Use the surface snapshot of the frame's FIRST draw, not the live binding: a
		// mid-frame flush triggered by a framebuffer change runs after glBindFramebuffer, so
		// the live binding already points at the NEW target. Building the pending display
		// clear's ProgramLayer bundle with the new FBO surface would mismatch the display RT
		// dataset/width used by buildFrameSubmission and fault the GPU.
		surfaceWidth = m_frameSurfaceWidth;
		surfaceHeight = m_frameSurfaceHeight;
		surfacePitch = m_frameSurfacePitch;
		surfaceAddress = m_frameSurfaceAddress;
		surfaceColorFormat = m_frameSurfaceColorFormat;
		surfaceIsFramebuffer = m_frameSurfaceIsFramebuffer;
		surfaceMsaaMode = m_frameSurfaceMsaaMode;
		surfaceCleared = 0u;
	}
	if (m_provider != 0)
	{
		// Externally installed provider (test/alternative ProgramLayer).
		ProgramBundleInput input;
		zeroBytes(&input, sizeof(input));
		input.m_programHandle = m_boundProgram;
		input.m_state = drawCount > 0u ? &m_draws[firstDrawIndex].m_stateSnapshot : 0;
		if (drawCount > 0u && firstDrawIndex < m_drawCount)
		{
			const uint32_t *queryState = m_draws[firstDrawIndex].m_queryState;
			if (queryState[0] != query::kNoCounterIndex &&
				queryState[0] < query::kVisibilityStrideWords)
			{
				input.m_ispVisibilityEnable = 1u;
				input.m_ispVisibilityIndex = queryState[0];
				input.m_ispVisibilityOp = queryState[1];
			}
		}
		input.m_width = surfaceWidth;
		input.m_height = surfaceHeight;
		input.m_colorSurfaceAddress = surfaceAddress;
		input.m_msaaMode = surfaceMsaaMode;
		{
			static uint32_t s_surfaceLogs = 0u;
			if (s_surfaceLogs < 12u)
			{
				SGXL_LOG_INFO("sgxl: kick surface frame=%u back=%u front=%u addr=0x%08X",
					m_frameIndex, m_display->getBackBufferIndex(),
					m_display->getFrontBufferIndex(),
					(uint32_t)input.m_colorSurfaceAddress);
				s_surfaceLogs++;
			}
		}
		input.m_pitch = surfacePitch;
		input.m_clearValid = clearValid;
		input.m_surfaceCleared = surfaceCleared;
		for (uint32_t i = 0; i < 4; i++)
		{
			input.m_clearColor[i] = m_clear.m_color[i];
		}
		if (program != 0)
		{
			input.m_vertexBinary = program->m_vertexOffset != 0 ?
				m_programPool + program->m_vertexOffset : 0;
			input.m_vertexBinarySize = program->m_vertexSize;
			input.m_fragmentBinary = program->m_fragmentOffset != 0 ?
				m_programPool + program->m_fragmentOffset : 0;
			input.m_fragmentBinarySize = program->m_fragmentSize;
			input.m_uniformData = program->m_uniformSize != 0 ? program->m_uniformData : 0;
			input.m_uniformDataSize = program->m_uniformSize;
		}
		if (!m_provider->buildFrameProgramBundle(input, &bundle) ||
			bundle.m_valid == 0)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: ProgramLayer bundle build failed; frame "
				"not submitted");
			return false;
		}
	}
	else if (m_defaultProviderReady != 0 && m_defaultProvider != 0)
	{
		// Default ProgramLayer provider: map GL program + draw state onto the bundle.
		BundleFrameInputPOD input;
		zeroBytes(&input, sizeof(input));
		input.m_vertexProgramId = program != 0 ? program->m_vertexProgramId : 0xFFFFFFFFu;
		input.m_fragmentProgramId = program != 0 ? program->m_fragmentProgramId :
			0xFFFFFFFFu;
		input.m_width = surfaceWidth;
		input.m_height = surfaceHeight;
		input.m_pitch = surfacePitch;
		input.m_colorSurfaceAddress = surfaceAddress;
		input.m_colorSurfaceFormat = surfaceColorFormat;
		input.m_surfaceIsFramebuffer = surfaceIsFramebuffer;
		input.m_msaaMode = surfaceMsaaMode;
		{
			static uint32_t s_colorFmtLogs = 0u;
			if (s_colorFmtLogs < 8u)
			{
				s_colorFmtLogs++;
				SGXL_LOG_WARN("sgxl: kick surface colorFormat=%u addr=0x%08X %ux%u "
					"draws=%u first=%u clearValid=%u", surfaceColorFormat, surfaceAddress,
					surfaceWidth, surfaceHeight, m_kickDrawCount, m_kickFirstDraw,
					clearValid);
			}
		}

		{
			static uint32_t s_defaultSurfaceLogs = 0u;
			if (s_defaultSurfaceLogs < 64u)
			{
				SGXL_LOG_INFO("sgxl: KICK frame=%u back=%u front=%u addr=0x%08X draws=%u "
					"clearValid=%u program=%u bgTex=0x%08X vprog=%d fprog=%d "
					"recorded=%u",
					m_frameIndex, m_display->getBackBufferIndex(),
					m_display->getFrontBufferIndex(),
					(uint32_t)input.m_colorSurfaceAddress, drawCount, clearValid,
					m_boundProgram, (uint32_t)input.m_backgroundTextureAddress,
					(int32_t)input.m_vertexProgramId, (int32_t)input.m_fragmentProgramId,
					drawCount > 0u ? m_draws[firstDrawIndex].m_program : 0u);
				s_defaultSurfaceLogs++;
			}
		}		// Group 0's state-data slot for the kick the driver is about to submit (multi-state
		// kicks build the remaining groups against getMteStateSlotAddress(slot, g)).
		input.m_mteStateDataDeviceAddress =
			m_driver->getMteStateSlotAddress(m_driver->getNextMteStateSlot(), 0u);
		input.m_clearValid = clearValid;
		input.m_surfaceCleared = surfaceCleared;
		input.m_fixMask = m_fixMask;
		if (m_kickFirstDraw < m_drawCount)
		{
			// Multi-group kicks build one bundle per program group: the group's blend and
			// scissor state is the one of its FIRST draw (both are baked into the group's
			// MTE state; submitPendingFrame starts a new group on either change).
			memcpy(input.m_blendState, m_draws[m_kickFirstDraw].m_desc.m_blendState,
				sizeof(input.m_blendState));
			memcpy(input.m_scissorState, m_draws[m_kickFirstDraw].m_desc.m_scissorState,
				sizeof(input.m_scissorState));
			memcpy(input.m_viewportState, m_draws[m_kickFirstDraw].m_desc.m_viewportState,
				sizeof(input.m_viewportState));
			memcpy(input.m_depthState, m_draws[m_kickFirstDraw].m_desc.m_depthState,
				sizeof(input.m_depthState));
			memcpy(input.m_stencilState, m_draws[m_kickFirstDraw].m_desc.m_stencilState,
				sizeof(input.m_stencilState));
			memcpy(input.m_polygonOffsetState,
				m_draws[m_kickFirstDraw].m_desc.m_polygonOffsetState,
				sizeof(input.m_polygonOffsetState));
			input.m_ispObjectType = backendIspObjectType(
				m_draws[m_kickFirstDraw].m_desc.m_mode,
				m_draws[m_kickFirstDraw].m_desc.m_pointSprite,
				m_draws[m_kickFirstDraw].m_desc.m_pointSpriteUv10,
				m_draws[m_kickFirstDraw].m_desc.m_polygonMode);
			input.m_ispObjectTypeValid = 1u;
			{
				const float lineWidth = m_draws[m_kickFirstDraw].m_desc.m_lineWidth;
				uint32_t width = (uint32_t)(lineWidth + 0.5f);
				if (width < 1u) { width = 1u; }
				if (width > 16u) { width = 16u; }
				input.m_ispPointLineWidth = (width - 1u) << 28u;
			}
			// Occlusion-query visibility state of the group's first draw (core/query_state.h):
			// the ProgramLayer writes the GXM visibility enable/index/op bits into the group's
			// MTE ISP words. Draws with different query state are split into their own group.
			{
				const uint32_t *queryState = m_draws[m_kickFirstDraw].m_queryState;
				if (queryState[0] != query::kNoCounterIndex &&
					queryState[0] < query::kVisibilityStrideWords)
				{
					input.m_ispVisibilityEnable = 1u;
					input.m_ispVisibilityIndex = queryState[0];
					input.m_ispVisibilityOp = queryState[1];
				}
			}
		}
		for (uint32_t i = 0; i < 4u; i++)
		{
			input.m_clearColor[i] = m_clear.m_color[i];
		}
		if (clearValid != 0u)
		{
			fillClearColorTexture(&input.m_backgroundTextureAddress,
				&input.m_backgroundTextureWidth, &input.m_backgroundTextureHeight);
		}
		input.m_drawCount = drawCount;
		const DrawRecord *uniformSource = drawCount > 0u ? &m_draws[firstDrawIndex] : 0;
		const bool useUniformSnapshot = uniformSource != 0 &&
			uniformSource->m_uniformSize != 0 && uniformSource->m_uniformSize <= kg_maxDrawUniformBytes;
		if (useUniformSnapshot && m_uniformBuffer.m_valid != 0)
		{
			const uint32_t uniformBytes = uniformSource->m_uniformSize;
			// One-shot frame assembly: one uniform slot per program group (16 x 512 B). Append-time
			// state slots are 0..kg_maxStatesPerKick-1 (stateIndex), so build-time per-group staging
			// must live above that range or a later program group's build overwrites an earlier
			// group's appended state data (e.g. a GL2 group build clobbering a GL1 group's slot).
			const uint32_t uniformSlot = m_multiFrameActive != 0u
				? (kick::kg_maxStatesPerKick + m_groupSlotIndex) : 0u;
			uint8_t *uniformCpu = (uint8_t *)m_uniformBuffer.m_cpu +
				uniformSlot * kg_maxDrawUniformBytes;
			memcpy(uniformCpu,
				&m_drawUniformData[firstDrawIndex * kg_maxDrawUniformBytes], uniformBytes);
			if (m_frameIndex == 0u && drawCount != 0u)
			{
#if defined(SGXL_DEBUG)
				{
					const uint32_t *uw = (const uint32_t *)m_uniformBuffer.m_cpu;
					SGXL_LOG_INFO("sgxl: uniform block (snapshot) size=%u addr=0x%08X "
						"words=%08X %08X %08X %08X", uniformBytes,
						(uint32_t)m_uniformBuffer.m_gpu, uw[0], uw[1], uw[2], uw[3]);
				}
#endif
			}
			input.m_uniformData = uniformCpu;
			input.m_uniformDataSize = uniformBytes;
			input.m_uniformDataDeviceAddress = m_uniformBuffer.m_gpu +
				uniformSlot * kg_maxDrawUniformBytes;
		}
		else if (program != 0 && program->m_uniformSize != 0 && m_uniformBuffer.m_valid != 0)
		{
			// >512 B default UB goes to a dedicated live slot outside the snapshot region.
			const uint32_t liveSlot = m_multiFrameActive != 0u
				? (m_groupSlotIndex % kick::kg_maxStatesPerKick) : 0u;
			const uint32_t liveOffset = kg_snapshotUniformBytes +
				liveSlot * kg_liveUniformSlotBytes;
			uint8_t *liveCpu = (uint8_t *)m_uniformBuffer.m_cpu + liveOffset;
			memcpy(liveCpu, program->m_uniformData, program->m_uniformSize);
			const GpuAddress liveAddress = m_uniformBuffer.m_gpu + liveOffset;
			input.m_uniformData = liveCpu;
			input.m_uniformDataSize = program->m_uniformSize;
			input.m_uniformDataDeviceAddress = liveAddress;
		}
		input.m_uniformFragmentOffsetBytes = 0u;
		if (drawCount != 0u)
		{
			const ProgramRecord *groupProgram = findProgram(
				m_draws[firstDrawIndex].m_program);
			if (groupProgram != 0)
			{
				input.m_uniformFragmentOffsetBytes = groupProgram->m_fragmentUniformOffset;
			}
		}
		BundleAttributePOD attributes[kg_maxVertexAttributes];
		zeroBytes(attributes, sizeof(attributes));
		uint32_t attributeCount = 0;
		uint32_t singleStream = 0;
		if (drawCount > 0)
		{
			const DrawRecord &firstDraw = m_draws[firstDrawIndex];
			attributeCount = firstDraw.m_attributeCount < kg_maxVertexAttributes
				? firstDraw.m_attributeCount : kg_maxVertexAttributes;
			singleStream = firstDraw.m_streamDeviceAddress;
			for (uint32_t i = 0; i < attributeCount; i++)
			{
				attributes[i].m_registerIndex = firstDraw.m_attributeRegisters[i];
				attributes[i].m_size = firstDraw.m_attributeSizes[i];
				attributes[i].m_type = firstDraw.m_attributeTypes[i];
				attributes[i].m_normalized = firstDraw.m_attributeNormalized[i];
				attributes[i].m_stride = firstDraw.m_attributeStrides[i];
				attributes[i].m_offset = firstDraw.m_attributeOffsets[i];
				attributes[i].m_fixedPvr = firstDraw.m_attributeFixedPvr[i];
			}
		}
		input.m_attributes = attributes;
		input.m_attributeCount = attributeCount;
		// Explicit uniform block addresses from the group's first draw snapshot. Unbound
		// slots fall back to the default uniform buffer base (valid device memory) so a
		// shader that reads an unbound UBO gets zeros instead of faulting the GPU.
		if (drawCount > 0u)
		{
			for (uint32_t uboSlot = 0; uboSlot < 16u; uboSlot++)
			{
				uint32_t address = m_draws[firstDrawIndex].m_desc.m_uniformBufferAddresses[uboSlot];
				if (address == 0u && m_uniformBuffer.m_valid != 0u)
				{
					address = uniformFallbackAddress();
				}
				input.m_uniformBufferAddresses[uboSlot] = address;
			}
		}
		uint32_t streamAddresses[1] = { singleStream };
		input.m_vertexStreamDeviceAddresses = singleStream != 0 ? streamAddresses : 0;
		input.m_vertexStreamAddressCount = singleStream != 0 ? 1u : 0u;
		// End-frame overlap: one-shot frames assert that append re-patches dynamic state-slot
		// and uniform addresses. The provider cache reuses an emitted bundle when all other
		// inputs match; only a cache MISS must wait the previous frame and reclaim the
		// per-frame ProgramLayer heaps before emitting.
		const bool overlapRepatch = m_overlapFrame != 0u && m_multiFrameActive != 0u;
		input.m_oneShotRepatch = overlapRepatch ? 1u : 0u;
		if (overlapRepatch)
		{
			// 0 = cache hit, 1 = miss that can emit above the current heap cursor without
			// waiting the previous frame, 2 = miss that needs the previous-frame wait + heap reclaim.
			const uint32_t probe = frameBundleCacheProbeWithProvider(m_defaultProvider, input);
			if (probe == 2u)
			{
				const sgxl::time::ProcessTimer missWaitTimer;
				preparePipelineFrame();
				m_frameSubmitWaitUs += missWaitTimer.getElapsedUs();
			}
		}

		const sgxl::time::ProcessTimer bundleTimer;
		const bool bundleBuilt = buildFrameBundleWithProvider(m_defaultProvider, input,
			&output);
		m_statsBundleUs += bundleTimer.getElapsedUs();
		if (!bundleBuilt || output.m_valid == 0)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: ProgramLayer bundle build failed "
				"(clear=%u draws=%u); frame not submitted", clearValid, drawCount);
			return false;
		}
		// Patch constant-block texture words (GXP constantTexture table): raw-Cg samplers
		// on computed coordinates (texCUBE with reflect(), etc.) read their sampler control
		// words from the constant block instead of a PDS sampled input. Fill each dataWord
		// from the texture bound at the draw's texture-unit snapshot; unit = textureWord/4,
		// control word = textureWord%4. Unbound units use the white placeholder.
		if (drawCount > 0u)
		{
			// The vertex/texture stage use independent program texture slots; constant-texture
			// words reference the program slot (VTF GXP constantTexture table).
			patchConstantTextureRefs(output.m_constantTextureCount,
				output.m_constantTextureDataWord, output.m_constantTextureWord,
				m_draws[firstDrawIndex].m_vertexTextureHandles,
				output.m_constantBlockStagedWordCount, output.m_constantBlockStagedWords);
			patchConstantTextureRefs(output.m_fragmentConstantTextureCount,
				output.m_fragmentConstantTextureDataWord, output.m_fragmentConstantTextureWord,
				m_draws[firstDrawIndex].m_textureHandles,
				output.m_fragmentConstantBlockStagedWordCount,
				output.m_fragmentConstantBlockStagedWords);
		}
		// Explicit uniform-block bufferRefs: the constant block word receives the UBO
		// device address + the GXP byte offset (GXM gxmContextWriteConstantBlock:
		// block[ref->dataWord] = uniformBuffers[ref->bufferIndex] + ref->offset).
		{
			auto patchUboRefs = [&](uint32_t count, const uint32_t *dataWords,
				const uint32_t *bufferIndices, const uint32_t *offsets,
				uint32_t *block, uint32_t blockWords)
			{
				for (uint32_t i = 0; i < count && i < 8u; i++)
				{
					if (dataWords[i] >= blockWords || bufferIndices[i] >= 16u)
					{
						continue;
					}
					uint32_t base = m_draws[firstDrawIndex].m_desc
						.m_uniformBufferAddresses[bufferIndices[i]];
					if (base == 0u && m_uniformBuffer.m_valid != 0u)
					{
						// Unbound block: use the permanent zero fallback block (valid memory and
						// independent of the rotate staging copy / bundle-cache key).
						base = uniformFallbackAddress();
					}
					block[dataWords[i]] = base + offsets[i];
				}
			};
			patchUboRefs(output.m_constantUboRefCount,
				output.m_constantUboRefDataWord, output.m_constantUboRefBufferIndex,
				output.m_constantUboRefOffset, output.m_constantBlockStagedWords,
				output.m_constantBlockStagedWordCount);
			patchUboRefs(output.m_fragmentConstantUboRefCount,
				output.m_fragmentConstantUboRefDataWord,
				output.m_fragmentConstantUboRefBufferIndex,
				output.m_fragmentConstantUboRefOffset,
				output.m_fragmentConstantBlockStagedWords,
				output.m_fragmentConstantBlockStagedWordCount);
		}
		bundle.m_valid = 1;
		bundle.m_stateJobProgramAddress = output.m_stateJobProgramAddress;
		bundle.m_stateJobProgramDataSize = output.m_stateJobProgramDataSize;
		bundle.m_stateDataWords = output.m_stateDataWords;
		bundle.m_stateDataWordCount = output.m_stateDataWordCount;
		bundle.m_stateJobUsePipe = output.m_stateJobUsePipe;
		bundle.m_stateJobPartitions = output.m_stateJobPartitions;
		bundle.m_vertexPdsAddress = output.m_vertexPdsAddress;
		bundle.m_vertexPdsDataSize = output.m_vertexPdsDataSize;
		bundle.m_vertexAttributeBytes = output.m_vertexAttributePayloadBytes;
	bundle.m_vertexDmsMaxInputInstances = output.m_vertexDmsMaxInputInstances;
	bundle.m_vertexDmsMaxVerticesPerPartition = output.m_vertexDmsMaxVerticesPerPartition;
	bundle.m_vertexDmsWord = output.m_vertexDmsWord;
		bundle.m_terminatePdsProgramAddress = output.m_terminateProgramAddress;
		bundle.m_terminatePdsDataSize = output.m_terminateDataSize;
		bundle.m_edmPixelPdsAddress = output.m_edmPixelPdsAddress;
		bundle.m_edmPixelPdsDataSize = output.m_edmPixelPdsDataSize;
		bundle.m_edmPixelPdsInfo = output.m_edmPixelPdsInfo;
	bundle.m_doublePixelPartitions = output.m_doublePixelPartitions;
		for (uint32_t i = 0; i < 3; i++)
		{
			bundle.m_specObject[i] = output.m_specObject[i];
			bundle.m_backgroundPdsState[i] = output.m_backgroundPdsState[i];
		}
		bundle.m_backgroundBundle = output.m_backgroundBundle;

		// Upload the two per-draw staged blocks (ProgramLayer recipe helpers):
		//  * uniform DMA block -> general-heap staging (word 0 already patched with the
		//    default-uniform-buffer DEVICE address by the provider);
		//  * patched vertex-PDS block -> PDS staging (stream-address words patched).
		if (output.m_uniformDmaStagedWordCount != 0 && m_dmaStagingBlock.m_valid != 0)
		{
			if (m_multiFrameActive == 0u)
			{
				if (m_dmaStagingToken != 0u)
				{
					m_driver->waitToken(m_dmaStagingToken);
					m_dmaStagingToken = 0u;
				}
			}
			const uint32_t dmaSlot = m_multiFrameActive != 0u
				? (kick::kg_maxStatesPerKick + m_groupSlotIndex) : 0u;
			uint8_t *dmaBlockCpu = (uint8_t *)m_dmaStagingBlock.m_cpu + dmaSlot * 0x40u;
			memcpy(dmaBlockCpu, output.m_uniformDmaStagedWords,
				output.m_uniformDmaStagedWordCount * 4u);
			// Cached bundles carry the uniform address of the frame that emitted them; for
			// a single-state kick the driver binds this build-time block through the
			// submission-level DMA fields, so rebind its default-UB words to this frame's
			// uniform snapshot slot. (The one-shot append re-patches multi-state groups.)
			if (m_overlapFrame != 0u && input.m_uniformDataDeviceAddress != 0u)
			{
				for (uint32_t ubWord = 0;
					ubWord < output.m_uniformDmaDefaultUbWordCount && ubWord < 8u; ubWord++)
				{
					const uint32_t word = output.m_uniformDmaDefaultUbWords[ubWord];
					if (word < output.m_uniformDmaStagedWordCount)
					{
						((uint32_t *)dmaBlockCpu)[word] = input.m_uniformDataDeviceAddress;
					}
				}
			}
			if (output.m_constantBlockStagedWordCount != 0u &&
				output.m_constantBlockDmaWordIndex != 0xFFFFFFFFu &&
				output.m_constantBlockDmaWordIndex < output.m_uniformDmaStagedWordCount)
			{
				// Constant blocks live above the per-state DMA slots (word 0 is valid: a
				// program whose only DMA entry is buffer 19 puts the constant block there; its
				// word 0 carries the default-UB address, patched by the provider). Constant slot =
				// 0x1000 + dmaSlot*0x200 (up to 128 dwords = 0x200 bytes per block), keeping every
				// slot inside the 32 KiB staging block.
				const uint32_t constantSlot = 0x1000u + dmaSlot * 0x200u;
				if (constantSlot + output.m_constantBlockStagedWordCount * 4u <=
					m_dmaStagingBlock.m_size)
				{
					memcpy((uint8_t *)m_dmaStagingBlock.m_cpu + constantSlot,
						output.m_constantBlockStagedWords,
						output.m_constantBlockStagedWordCount * 4u);
					if (m_overlapFrame != 0u && input.m_uniformDataDeviceAddress != 0u)
					{
						uint32_t *constWords =
							(uint32_t *)((uint8_t *)m_dmaStagingBlock.m_cpu + constantSlot);
						for (uint32_t pi = 0;
							pi < output.m_constantBlockDefaultUbPatchCount && pi < 8u; pi++)
						{
							const uint32_t word = output.m_constantBlockDefaultUbPatchWord[pi];
							if (word < output.m_constantBlockStagedWordCount)
							{
								constWords[word] = input.m_uniformDataDeviceAddress +
									output.m_constantBlockDefaultUbPatchByteOffset[pi];
							}
						}
					}
					((uint32_t *)((uint8_t *)m_dmaStagingBlock.m_cpu + dmaSlot * 0x40u))
						[output.m_constantBlockDmaWordIndex] =
						m_dmaStagingBlock.m_gpu + constantSlot;
				}
			}
			// The VDM vertex-state object binds this staged block: DATASIZE = total>>4
			// (0x2C >> 4 = 2), USEATTRIBUTESIZE from the ProgramLayer state job.
			bundle.m_vertexStateDmaEnabled = 1u;
			bundle.m_vertexStateDmaAddress = m_dmaStagingBlock.m_gpu + dmaSlot * 0x40u;
			bundle.m_vertexStateDmaDataSize = 0x2Cu;
			bundle.m_vertexStateDmaUseAttributeWords =
				output.m_vertexStateJobUseAttributeWords;
		}
		if (output.m_vertexPdsStagedWordCount != 0 && m_pdsStagingBlock.m_valid != 0)
		{
			if (m_multiFrameActive == 0u)
			{
				if (m_pdsStagingToken != 0u)
				{
					m_driver->waitToken(m_pdsStagingToken);
					m_pdsStagingToken = 0u;
				}
			}
			const uint32_t stagedBytes = output.m_vertexPdsStagedWordCount * 4u;
			uint32_t pdsOffset = 0u;
			if (m_multiFrameActive != 0u)
			{
				pdsOffset = (m_pdsStagingUsed + 15u) & ~15u;
				if (pdsOffset + stagedBytes > m_pdsStagingBlock.m_size)
				{
					SGXL_LOG_ERROR("sgxl::RenderBackend: PDS staging overflow");
					return false;
				}
				m_pdsStagingUsed = pdsOffset + stagedBytes;
			}
			memcpy((uint8_t *)m_pdsStagingBlock.m_cpu + pdsOffset,
				output.m_vertexPdsStagedWords, stagedBytes);
			bundle.m_vertexPdsAddress = m_pdsStagingBlock.m_gpu + pdsOffset;
			bundle.m_vertexPdsDataSize = output.m_vertexPdsStagedDataSize;
		}
		{
			static uint32_t s_fragDmaCondLogs = 0u;
			if (s_fragDmaCondLogs < 4u)
			{
				SGXL_LOG_INFO("sgxl: backend fragment dma staged=%u valid=%u base=%u",
					output.m_fragmentUniformDmaStagedWordCount,
					m_fragmentDmaStagingBlock.m_valid,
					bundle.m_pdsStateBaseWordIndex);
				s_fragDmaCondLogs++;
			}
		}
		if (m_frameIndex < 4u || (m_frameIndex % 60u) == 0u)
	{
		bundleLog("KICKDUMP frame=%u draws=%u program=%u vprog=%d fprog=%d attrs=%u",
			m_frameIndex, drawCount, m_boundProgram,
			(int32_t)(drawCount > 0u ? 0 : 0), 0, m_attributeCount);
		// Fragment heaps: the pixel-event/EOT, fragment PDS state, texture/filter PDS and
		// the background-object PDS programs all live here. Dump the used prefix so the
		// FFP and GLSL kicks can be compared word for word.
		if (m_fragmentPdsHeap.m_cpu != 0)
		{
			const uint32_t *pds = (const uint32_t *)m_fragmentPdsHeap.m_cpu;
			bundleLog("FRAGPDS base=0x%08X:", m_fragmentPdsHeap.m_gpu);
			for (uint32_t w = 0; w < 0x300u; w++)
			{
				bundleLog("FRAGPDS_W[%03u] = 0x%08X", w, pds[w]);
			}
		}
		if (m_fragmentUsseHeap.m_cpu != 0)
		{
			const uint32_t *usse = (const uint32_t *)m_fragmentUsseHeap.m_cpu;
			bundleLog("FRAGUSSE base=0x%08X:", m_fragmentUsseHeap.m_gpu);
			for (uint32_t w = 0; w < 0x200u; w++)
			{
				bundleLog("FRAGUSSE_W[%03u] = 0x%08X", w, usse[w]);
			}
		}
	#if defined(SGXL_DEBUG)
		if (m_frameIndex == 0u && output.m_stateDataWords != 0)
		{
			SGXL_LOG_INFO("sgxl: generated MTE state words count=%u",
				output.m_stateDataWordCount);
			for (uint32_t stateIndex = 0;
				stateIndex < output.m_stateDataWordCount && stateIndex < 25u;
				stateIndex++)
			{
				SGXL_LOG_INFO("sgxl: STATEW[%02u] = 0x%08X", stateIndex,
					output.m_stateDataWords[stateIndex]);
			}
		}
#endif
		#if defined(SGXL_DEBUG)
		if (m_frameIndex == 0u && output.m_stateJobProgramAddress != 0u)
		{
			const uint32_t stateCpu =
				m_driver->deviceToCpuAddress(output.m_stateJobProgramAddress);
			if (stateCpu != 0u)
			{
				const uint32_t *stateWords = (const uint32_t *)stateCpu;
				SGXL_LOG_INFO("sgxl: state PDS dev=0x%08X dataSize=0x%X words:",
					output.m_stateJobProgramAddress, output.m_stateJobProgramDataSize);
				for (uint32_t i = 0; i < 12u; i++)
				{
					SGXL_LOG_INFO("sgxl: STATE_PDS[%02u] = 0x%08X", i, stateWords[i]);
				}
			}
		}
#endif
		#if defined(SGXL_DEBUG)
		if (m_frameIndex == 0u && m_fragmentUsseHeap.m_cpu != 0)
		{
			const uint32_t *fragUsse = (const uint32_t *)m_fragmentUsseHeap.m_cpu;
			SGXL_LOG_INFO("sgxl: generated fragment USSE (dev 0x%08X):",
				m_fragmentUsseHeap.m_gpu);
			for (uint32_t i = 0; i < 20u; i++)
			{
				SGXL_LOG_INFO("sgxl: FUSSEW[%02u] = 0x%08X", i, fragUsse[i]);
			}
		}
#endif
		#if defined(SGXL_DEBUG)
		if (m_frameIndex < 4u)
		{
			// Draw-path audit: the staged vertex-PDS block and the uniform-DMA block are
			// what the VDM primitive/vertex-state objects point at; dump them once.
			const uint32_t vertexPdsCpu =
				m_driver->deviceToCpuAddress(bundle.m_vertexPdsAddress);
			if (vertexPdsCpu != 0u)
			{
				const uint32_t *vertexPds = (const uint32_t *)vertexPdsCpu;
				bundleLog("sgxl: VERTPDS dev=0x%08X dataSize=0x%X:",
					bundle.m_vertexPdsAddress, bundle.m_vertexPdsDataSize);
				for (uint32_t i = 0; i < 16u; i++)
				{
					bundleLog("sgxl: VERTPDS_DUMP[%02u] = 0x%08X", i, vertexPds[i]);
				}
			}
			if (m_dmaStagingBlock.m_cpu != 0)
			{
				const uint32_t *dma = (const uint32_t *)m_dmaStagingBlock.m_cpu;
				bundleLog("sgxl: UNIFORMDMA dev=0x%08X:",
					bundle.m_vertexStateDmaAddress);
				for (uint32_t i = 0; i < 16u; i++)
				{
					bundleLog("sgxl: DMAWORD[%02u] = 0x%08X", i, dma[i]);
				}
			}
			if (bundle.m_vertexStateDmaEnabled != 0u)
			{
				bundleLog("sgxl: vertex-state DMA enabled addr=0x%08X dataSize=0x%X "
					"attrWords=%u", bundle.m_vertexStateDmaAddress,
					bundle.m_vertexStateDmaDataSize,
					bundle.m_vertexStateDmaUseAttributeWords);
			}
		}
#endif
		bundleLog("sgxl::RenderBackend: frame %u job built (draws=%u clear=%u "
			"statePDS=0x%08X/0x%X vertexPDS=0x%08X/0x%X vtXattrs=0x%X terminatePDS="
			"0x%08X/0x%X edm=0x%08X/0x%X/0x%X spec={0x%08X,0x%08X,0x%08X} dmaWords=%u "
			"dstagedDma=0x%08X)", m_frameIndex, drawCount, clearValid,
			output.m_stateJobProgramAddress, output.m_stateJobProgramDataSize,
			bundle.m_vertexPdsAddress, bundle.m_vertexPdsDataSize,
			bundle.m_vertexAttributeBytes, output.m_terminateProgramAddress,
			output.m_terminateDataSize, output.m_edmPixelPdsAddress,
			output.m_edmPixelPdsDataSize, output.m_edmPixelPdsInfo,
			output.m_specObject[0], output.m_specObject[1], output.m_specObject[2],
			output.m_uniformDmaStagedWordCount, m_dmaStagingBlock.m_gpu);
	}
	else
	{
		SGXL_LOG_DEBUG("sgxl::RenderBackend: frame %u job built (draws=%u clear=%u)",
			m_frameIndex, drawCount, clearValid);
	}
	}
	else
	{
		if (m_missingBundleLogged == 0)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: no ProgramLayer bundle provider; frames "
				"are recorded but not submitted (M1b/M2 gap)");
			m_missingBundleLogged = 1;
		}
		return false;
	}

	// Provider output fragment sampler mapping -> backend bundle (consumed by the
	// texture-state block builder below).
	bundle.m_fragmentSamplerCount = output.m_fragmentSamplerCount;
	for (uint32_t samplerIndex = 0; samplerIndex < 16u; samplerIndex++)
	{
		bundle.m_fragmentTextureIndices[samplerIndex] =
			output.m_fragmentTextureIndices[samplerIndex];
		bundle.m_fragmentSamplerBits[samplerIndex] = output.m_fragmentSamplerBits[samplerIndex];
		bundle.m_fragmentIteratorBits[samplerIndex] =
			output.m_fragmentIteratorBits[samplerIndex];
		bundle.m_fragmentInputWords[samplerIndex] = output.m_fragmentInputWords[samplerIndex];
	}
	bundle.m_fragmentInputCount = output.m_fragmentInputCount;

	for (uint32_t inputIndex = 0; inputIndex < 32u; inputIndex++)
	{
		bundle.m_fragmentInputSampled[inputIndex] = output.m_fragmentInputSampled[inputIndex];
		bundle.m_fragmentInputTextureIndices[inputIndex] =
			output.m_fragmentInputTextureIndices[inputIndex];
		bundle.m_fragmentInputSamplerBits[inputIndex] =
			output.m_fragmentInputSamplerBits[inputIndex];
		bundle.m_fragmentInputIteratorBits[inputIndex] =
			output.m_fragmentInputIteratorBits[inputIndex];
		bundle.m_fragmentInputWordsAll[inputIndex] =
			output.m_fragmentInputWordsAll[inputIndex];
	}
	bundle.m_fragmentCodeAddress = output.m_fragmentCodeAddress;
	bundle.m_fragmentTaskControl = output.m_fragmentTaskControl;
	for (uint32_t remapIndex = 0; remapIndex < 10u; remapIndex++)
	{
		bundle.m_fragmentTexCoordRemap[remapIndex] =
			output.m_fragmentTexCoordRemap[remapIndex];
	}
	// Copy the provider's MTE state words into the bundle (stable storage for pdsState[2]
	// patching) and remember the pdsState[2] word index.
	bundle.m_stateWordCount = output.m_stateDataWordCount;
	bundle.m_pdsStateWordIndex = output.m_pdsStateWordIndex;
	bundle.m_pdsStateBaseWordIndex = output.m_pdsStateBaseWordIndex;
	{
		static uint32_t s_mapLog = 0u;
		if (s_mapLog < 4u)
		{
			bundleLog("sgxl: mapped pdsState base output=%u bundle=%u",
				output.m_pdsStateBaseWordIndex, bundle.m_pdsStateBaseWordIndex);
			s_mapLog++;
		}
	}
	bundle.m_fragmentUniformDmaDataSizeBytes =
		output.m_fragmentUniformDmaDataSizeBytes;
	for (uint32_t stateWord = 0; stateWord < 25u; stateWord++)
	{
		bundle.m_stateWordsCopy[stateWord] = stateWord < bundle.m_stateWordCount ?
			output.m_stateDataWords[stateWord] : 0u;
	}
	bundle.m_stateDataWords = bundle.m_stateWordsCopy;
		if (output.m_fragmentUniformDmaStagedWordCount != 0 &&
			m_fragmentDmaStagingBlock.m_valid != 0)
		{
			if (m_multiFrameActive == 0u)
			{
				if (m_fragmentDmaStagingToken != 0u)
				{
					m_driver->waitToken(m_fragmentDmaStagingToken);
					m_fragmentDmaStagingToken = 0u;
				}
			}
			const uint32_t fragDmaSlot = m_multiFrameActive != 0u
				? (kick::kg_maxStatesPerKick + m_groupSlotIndex) : 0u;
			uint8_t *fragDmaCpu = (uint8_t *)m_fragmentDmaStagingBlock.m_cpu +
				fragDmaSlot * 0x40u;
			memcpy(fragDmaCpu, output.m_fragmentUniformDmaStagedWords,
				output.m_fragmentUniformDmaStagedWordCount * 4u);
			// Fragment constant block (bufferIndex==19 entry, e.g. the alpha-test discard
			// variant's literal): stage it above the DMA slots and patch the DMA entry's
			// device-address word, exactly like the vertex-side constant block.
			if (output.m_fragmentConstantBlockStagedWordCount != 0u &&
				output.m_fragmentConstantBlockDmaWordIndex != 0xFFFFFFFFu &&
				output.m_fragmentConstantBlockDmaWordIndex <
					output.m_fragmentUniformDmaStagedWordCount)
			{
				const uint32_t fragConstSlot = 0x1000u + fragDmaSlot * 0x200u;
				if (fragConstSlot + output.m_fragmentConstantBlockStagedWordCount * 4u <=
					m_fragmentDmaStagingBlock.m_size)
				{
					memcpy((uint8_t *)m_fragmentDmaStagingBlock.m_cpu + fragConstSlot,
						output.m_fragmentConstantBlockStagedWords,
						output.m_fragmentConstantBlockStagedWordCount * 4u);
					((uint32_t *)fragDmaCpu)[output.m_fragmentConstantBlockDmaWordIndex] =
						m_fragmentDmaStagingBlock.m_gpu + fragConstSlot;
				}
			}
			// MTE PDS_STATE word 0 = (fragment DMA block addr >> 4) | (dataSize>>4)<<27
			// (gxm context_flush.c gxmPdsWriteStateWords).
			if (bundle.m_pdsStateBaseWordIndex != 0xFFFFFFFFu &&
				bundle.m_pdsStateBaseWordIndex < bundle.m_stateWordCount)
			{
				static uint32_t s_pdsPatchLogs = 0u;
				if (s_pdsPatchLogs < 4u)
				{
					bundleLog("sgxl: pdsState[0] patch base=%u count=%u staged=0x%08X "
						"dstaged=0x%08X words=%u", bundle.m_pdsStateBaseWordIndex,
						bundle.m_stateWordCount,
						((uint32_t)(m_fragmentDmaStagingBlock.m_gpu >> 4u) & 0x0fffffffu) |
						(((output.m_fragmentUniformDmaDataSizeBytes >> 4u) & 0x1fu) << 27u),
						output.m_fragmentUniformDmaStagedWordCount);
					s_pdsPatchLogs++;
				}
			}
			{
				const uint32_t stagedWord =
					((uint32_t)((m_fragmentDmaStagingBlock.m_gpu + fragDmaSlot * 0x40u) >> 4u) &
						0x0fffffffu) |
					(((output.m_fragmentUniformDmaDataSizeBytes >> 4u) & 0x1fu) << 27u);
				bundle.m_stateWordsCopy[bundle.m_pdsStateBaseWordIndex] = stagedWord;
			}
		}

	// Build the per-draw fragment texture-state block from the program group's fragment
	// sampler mapping and the texture units bound by the draw path.
	{
		const uint32_t samplerCount = bundle.m_fragmentSamplerCount;
		const uint32_t inputCount = bundle.m_fragmentInputCount;
		if ((samplerCount != 0u || inputCount != 0u) && samplerCount <= 16u)
		{
			uint32_t controlWords[64];
			FragmentTextureStateInput textureInput;
			// Use the texture-unit binding snapshot taken when the group's first draw was
			// RECORDED, not the live bindings: the app may unbind (or rebind) textures after
			// issuing the draw but before the frame is submitted, and the draw must still
			// sample the texture that was bound at draw time.
			const uint32_t *groupTextureHandles = drawCount > 0u
				? m_draws[firstDrawIndex].m_textureHandles : m_textureUnitHandles;
			const bool gathered = gatherFragmentTextureState(inputCount,
				bundle.m_fragmentInputSampled,
				bundle.m_fragmentInputTextureIndices, bundle.m_fragmentInputIteratorBits,
				bundle.m_fragmentInputSamplerBits, bundle.m_fragmentInputWordsAll,
				samplerCount, bundle.m_fragmentTextureIndices, bundle.m_fragmentSamplerBits,
				bundle.m_fragmentIteratorBits, bundle.m_fragmentInputWords,
				groupTextureHandles, kg_maxTextureUnits, textureInput, controlWords);
			if (gathered)
			{

				textureInput.m_codeAddress =
					bundle.m_fragmentCodeAddress;
				textureInput.m_taskControl = bundle.m_fragmentTaskControl;
				textureInput.m_textureControlWords = controlWords;
				textureInput.m_texCoordRemap = bundle.m_fragmentTexCoordRemap;
				bundle.m_fragmentTextureStateWordCount =
					buildFragmentTextureStateBlock(textureInput,
						bundle.m_fragmentTextureStateWords, 160u,
						&bundle.m_fragmentTextureStateDataSizeBytes,
						&bundle.m_fragmentTextureStateTotalSizeBytes);
				if (bundle.m_fragmentTextureStateWordCount != 0u &&
					m_fragmentTextureStateStaging.m_valid != 0u)
				{
					// Token-owned staging block: the previous kick must have finished
					// reading it before it is overwritten (same rule as the PDS/DMA
					// staging blocks).
					if (m_multiFrameActive == 0u && m_fragmentTextureStateToken != 0u)
					{
						m_driver->waitToken(m_fragmentTextureStateToken);
						m_fragmentTextureStateToken = 0u;
					}
					uint32_t textureSlotOffset = 0u;
					if (m_multiFrameActive != 0u)
					{
						textureSlotOffset = m_textureStagingUsed;
						if (textureSlotOffset + 0x200u >
							m_fragmentTextureStateStaging.m_size)
						{
							SGXL_LOG_ERROR("sgxl::RenderBackend: texture-state staging "
								"overflow");
							return false;
						}
						m_textureStagingUsed = textureSlotOffset + 0x200u;
					}
					memcpy((uint8_t *)m_fragmentTextureStateStaging.m_cpu +
						textureSlotOffset,
						bundle.m_fragmentTextureStateWords,
						bundle.m_fragmentTextureStateWordCount * 4u);
					// gxm publishes the PDS **data** size here (fragmentProgram->pds.dataSize,
					// the texture control words + code-ref/iterator data), NOT the whole block
					// size: the hardware starts executing at addr+dataSize, so a total-size
					// value makes it execute instruction words as data (GPU fault).
					bundle.m_fragmentPdsStateWord = fragmentPdsStateWord(
						m_fragmentTextureStateStaging.m_gpu + textureSlotOffset,
						bundle.m_fragmentTextureStateDataSizeBytes);
					m_fragmentTextureStateStagedThisKick = 1u;
					if (bundle.m_pdsStateWordIndex != 0xFFFFFFFFu &&
						bundle.m_pdsStateWordIndex < bundle.m_stateWordCount)
					{
						bundle.m_stateWordsCopy[bundle.m_pdsStateWordIndex] =
							bundle.m_fragmentPdsStateWord;
					}
					else
					{
						SGXL_LOG_WARN("sgxl::RenderBackend: no pdsState[2] slot in state "
							"words; fragment texture-state block not published");
					}
					{
						static uint32_t s_texBlockLogs = 0u;
						if (s_texBlockLogs < 4u)
						{
							s_texBlockLogs++;
							SGXL_LOG_INFO("sgxl: TEXBLOCK n=%u desc={0x%08X,0x%08X,0x%08X,"
								"0x%08X} code=0x%08X task=0x%X iter=0x%08X stateIdx=%u/%u "
								"patched=0x%08X texState=0x%08X",
								samplerCount, controlWords[0], controlWords[1],
								controlWords[2], controlWords[3],
								textureInput.m_codeAddress, textureInput.m_taskControl,
								textureInput.m_iteratorDataWord[0],
								bundle.m_pdsStateWordIndex, bundle.m_stateWordCount,
								bundle.m_pdsStateWordIndex < bundle.m_stateWordCount ?
									bundle.m_stateWordsCopy[bundle.m_pdsStateWordIndex] : 0u,
								(bundle.m_pdsStateWordIndex < bundle.m_stateWordCount ?
									bundle.m_stateWordsCopy[bundle.m_pdsStateWordIndex] : 0u));
							for (uint32_t w = 0; w < bundle.m_fragmentTextureStateWordCount; w++)
							{
								SGXL_LOG_INFO("sgxl: TEXBLOCK[%02u] = 0x%08X", w,
									bundle.m_fragmentTextureStateWords[w]);
							}
						}
					}
					bundleLog("sgxl::RenderBackend: fragment texture-state block staged "
						"words=%u data=0x%X total=0x%X pdsState2=0x%08X", 
						bundle.m_fragmentTextureStateWordCount,
						bundle.m_fragmentTextureStateDataSizeBytes,
						bundle.m_fragmentTextureStateTotalSizeBytes,
						bundle.m_fragmentPdsStateWord);

				}
			}
			else
			{
				SGXL_LOG_WARN("sgxl::RenderBackend: sampler units not fully bound; "
					"fragment texture-state block skipped");
			}
		}
	}

	// One-shot frame assembly: append this program group's state group(s) and primitives to
	// the frame's single kick instead of building/submitting a per-group kick.
	if (m_multiFrameActive != 0u)
	{
#ifdef SGXL_OPTION_PROFILE
		const uint64_t profQa = sgxl::time::getProcessTimeUs();
#endif
		// Group 0's bundle supplies the kick's global fields (RT dataset, EDM/pixel-event
		// PDS, background spec, terminate job). buildFrameSubmission() fills the primitive
		// array, so it MUST run BEFORE appendGroupToMultiSubmission(): appending first and
		// then building would overwrite the appended primitives (all state indices become 0,
		// collapsing two texture states into one state object).
		if (m_groupSlotIndex == 0u)
		{
			kick::Submission globalSubmission;
			zeroBytes(&globalSubmission, sizeof(globalSubmission));
			if (!buildFrameSubmission(bundle, globalSubmission))
			{
				return false;
			}
			m_multiSubmission = globalSubmission;
			if (bundle.m_backgroundBundle != 0)
			{
				static_assert(sizeof(m_multiBackgroundBundle) >=
					sizeof(streams::BackgroundObjectBundle), "BG bundle copy buffer too small");
				memcpy(m_multiBackgroundBundle, bundle.m_backgroundBundle,
					sizeof(streams::BackgroundObjectBundle));
				m_multiSubmission.m_backgroundBundle = m_multiBackgroundBundle;
			}
		}
#ifdef SGXL_OPTION_PROFILE
		const uint64_t profQb = sgxl::time::getProcessTimeUs();
#endif
		if (!appendGroupToMultiSubmission(bundle, output))
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: one-shot frame assembly failed");
			return false;
		}
#ifdef SGXL_OPTION_PROFILE
		{
			const uint64_t profQc = sgxl::time::getProcessTimeUs();
			g_profBuildSubUs += profQb - profQa;
			g_profAppendUs += profQc - profQb;
			g_profOneShotGroups++;
		}
#endif
		return true;
	}

	kick::Submission submission;
	zeroBytes(&submission, sizeof(submission));
	if (!buildFrameSubmission(bundle, submission))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: frame submission build failed");
		return false;
	}
	// Occlusion queries: this kick needs the visibility result buffer/count + GETVISRESULTS
	// (and the post-render SLC flush) when any of its draws carries query visibility state.
	applyQueryKickFields(submission, firstDrawIndex, drawCount);

	// Multi-state texture groups (gxm model): when several draws of this program group use
	// different texture bindings, one kick cannot carry them with a single MTE state. Each
	// draw becomes its own state group inside the SAME kick: [state0][draw0][state1][draw1]
	// ...[terminate]. Each group clones the state words (patching pdsState[2] to a
	// per-group fragment texture-state block), stage a state-update program copy pointing
	// at the group's MTE state-data slot, and stage a per-draw vertex-PDS copy whose stream
	// base is that draw's vertex data. This keeps the frame at two scenes (clear + one
	// draw kick) while supporting arbitrary texture switches between draws.
	if (m_multiStateEnabled != 0u && drawCount >= 2u &&
		drawCount <= kick::kg_maxStatesPerKick &&
		output.m_fragmentSamplerCount != 0u && output.m_fragmentSamplerCount <= 16u &&
		output.m_vertexPdsDataWords != 0u && output.m_vertexPdsDataWordCount != 0u &&
		output.m_streamPatchCount != 0u &&
		bundle.m_pdsStateWordIndex < bundle.m_stateWordCount &&
		bundle.m_stateJobProgramAddress != 0u && bundle.m_stateJobProgramDataSize != 0u &&
		m_pdsStagingBlock.m_valid != 0u && m_fragmentTextureStateStaging.m_valid != 0u)
	{
		const uint32_t samplerCount = output.m_fragmentSamplerCount;
		bool bindingsDiffer = false;
		for (uint32_t drawIndex = 1u; drawIndex < drawCount && !bindingsDiffer;
			drawIndex++)
		{
			for (uint32_t sampler = 0; sampler < samplerCount; sampler++)
			{
				const uint32_t unit = output.m_fragmentTextureIndices[sampler];
				if (unit < kg_maxTextureUnits &&
					m_draws[firstDrawIndex + drawIndex].m_textureHandles[unit] !=
						m_draws[firstDrawIndex].m_textureHandles[unit])
				{
					bindingsDiffer = true;
					break;
				}
			}
		}
		if (bindingsDiffer && output.m_stateJobProgramWordCount != 0u)
		{
			const uint32_t stateProgramWords = output.m_stateJobProgramWordCount;
			const uint32_t stateProgramBytes = output.m_stateJobProgramDataSize;
			const uint32_t stateSlotBase = m_driver->getNextMteStateSlot();
			uint32_t pdsOffset = (output.m_vertexPdsStagedWordCount * 4u + 15u) & ~15u;
			uint32_t groupCount = 0u;
			bool groupsOk = true;
			for (; groupCount < drawCount && groupsOk; groupCount++)
			{
				uint32_t controlWords[64];
				FragmentTextureStateInput textureInput;
				if (!gatherFragmentTextureState(output.m_fragmentInputCount,
					output.m_fragmentInputSampled, output.m_fragmentInputTextureIndices,
					output.m_fragmentInputIteratorBits, output.m_fragmentInputSamplerBits,
					output.m_fragmentInputWordsAll, samplerCount,
					output.m_fragmentTextureIndices, output.m_fragmentSamplerBits,
					output.m_fragmentIteratorBits, output.m_fragmentInputWords,
					m_draws[firstDrawIndex + groupCount].m_textureHandles, kg_maxTextureUnits,
					textureInput, controlWords))
				{
					groupsOk = false;
					break;
				}

				textureInput.m_codeAddress = bundle.m_fragmentCodeAddress;
				textureInput.m_taskControl = bundle.m_fragmentTaskControl;
				textureInput.m_textureControlWords = controlWords;
				textureInput.m_texCoordRemap = bundle.m_fragmentTexCoordRemap;
				uint32_t textureWords[160];
				uint32_t textureDataSize = 0u;
				uint32_t textureTotalSize = 0u;
				const uint32_t textureWordCount = buildFragmentTextureStateBlock(
					textureInput, textureWords, 160u, &textureDataSize,
					&textureTotalSize);
				const uint32_t textureStride = 0x200u;
				const uint32_t textureOffset = groupCount * textureStride;
				if (textureWordCount == 0u ||
					textureOffset + textureTotalSize > m_fragmentTextureStateStaging.m_size)
				{
					groupsOk = false;
					break;
				}
				memcpy((uint8_t *)m_fragmentTextureStateStaging.m_cpu + textureOffset,
					textureWords, textureWordCount * 4u);

				const uint32_t programCopyBytes = stateProgramWords * 4u;
				pdsOffset = (pdsOffset + 15u) & ~15u;
				if (pdsOffset + programCopyBytes > m_pdsStagingBlock.m_size)
				{
					groupsOk = false;
					break;
				}
				uint8_t *programCopy = (uint8_t *)m_pdsStagingBlock.m_cpu + pdsOffset;
				memcpy(programCopy, output.m_stateJobProgramWords, programCopyBytes);
				const uint32_t stateSlotAddress =
					m_driver->getMteStateSlotAddress(stateSlotBase, groupCount);
				((uint32_t *)programCopy)[0] = stateSlotAddress;
				const GpuAddress groupProgramAddress = m_pdsStagingBlock.m_gpu + pdsOffset;
				pdsOffset += programCopyBytes;

				kick::StateJobInput &groupState = m_multiStates[groupCount];
				zeroBytes(&groupState, sizeof(groupState));
				groupState.m_pdsProgramDeviceAddress = groupProgramAddress;
				groupState.m_pdsProgramDataSize = stateProgramBytes;
				groupState.m_stateWordCount = bundle.m_stateWordCount;
				uint32_t *stateWords = m_multiStateWords[groupCount];
				zeroBytes(stateWords, sizeof(m_multiStateWords[groupCount]));
				memcpy(stateWords, bundle.m_stateWordsCopy, bundle.m_stateWordCount * 4u);
				stateWords[bundle.m_pdsStateWordIndex] = fragmentPdsStateWord(
					m_fragmentTextureStateStaging.m_gpu + textureOffset,
					textureDataSize);
				groupState.m_stateWords = stateWords;
				groupState.m_usePipe = m_stateJobInput.m_usePipe;
				groupState.m_partitions = m_stateJobInput.m_partitions;
				groupState.m_vertexStateDmaEnabled = submission.m_vertexStateDmaEnabled;
				groupState.m_vertexStateDmaProgramDeviceAddress =
					submission.m_vertexStateDmaProgramDeviceAddress;
				groupState.m_vertexStateDmaDataSize =
					submission.m_vertexStateDmaDataSize;
				groupState.m_vertexStateDmaUseAttributeWords =
					submission.m_vertexStateDmaUseAttributeWords;
			}
			if (groupsOk && groupCount == drawCount)
			{
				// Copy the whole staged PDS program (data + instruction words), exactly like
				// stageVertexPdsForDraw(); only the data words are stream-patched.
				const uint32_t templateWords = output.m_vertexPdsProgramWordCount;
				const uint32_t templateBytes = templateWords * 4u;
				const uint32_t templateDataWords = output.m_vertexPdsDataWordCount;
				if (templateWords == 0u || output.m_vertexPdsProgramWords == 0)
				{
					groupsOk = false;
				}
				for (uint32_t drawIndex = 0; drawIndex < drawCount; drawIndex++)
				{
					pdsOffset = (pdsOffset + 15u) & ~15u;
					if (pdsOffset + templateBytes > m_pdsStagingBlock.m_size)
					{
						groupsOk = false;
						break;
					}
					uint32_t *words = (uint32_t *)((uint8_t *)m_pdsStagingBlock.m_cpu +
						pdsOffset);
					memcpy(words, output.m_vertexPdsProgramWords, templateBytes);
					const GpuAddress streamAddress =
						m_draws[firstDrawIndex + drawIndex].m_streamDeviceAddress;
					for (uint32_t patchIndex = 0;
						patchIndex < output.m_streamPatchCount; patchIndex++)
					{
						const uint32_t dataWord =
							output.m_streamPatches[patchIndex].m_dataWord;
						if (dataWord < templateDataWords)
						{
							words[dataWord] = streamAddress +
								output.m_streamPatches[patchIndex].m_byteOffset;
						}
					}
					m_primitiveInputs[drawIndex].m_vertexPdsProgramDeviceAddress =
						m_pdsStagingBlock.m_gpu + pdsOffset;
					m_primitiveInputs[drawIndex].m_vertexPdsProgramDataSize =
						bundle.m_vertexPdsDataSize;
					m_primitiveInputs[drawIndex].m_stateIndex = drawIndex;
					pdsOffset += templateBytes;
				}
			}
			if (groupsOk && groupCount == drawCount)
			{
				submission.m_stateCount = drawCount;
				submission.m_states = m_multiStates;
				m_fragmentTextureStateStagedThisKick = 1u;
				{
					static uint32_t s_multiStateLogs = 0u;
					if (s_multiStateLogs < 8u)
					{
						s_multiStateLogs++;
						SGXL_LOG_INFO("sgxl: multi-state kick: %u texture groups in one "
							"scene (state slots %u..%u)", drawCount, stateSlotBase,
							stateSlotBase + drawCount - 1u);
					}
				}
			}
			else
			{
				SGXL_LOG_WARN("sgxl::RenderBackend: multi-state staging failed "
					"(groups=%u/%u); using single-state submission", groupCount,
					drawCount);
			}
		}
	}
	// Every kick is its own complete scene (own state job, own terminate); the kernel
	// new-render-details path requires FIRSTTAPROD + TERMINATE on each kick.
	submission.m_firstKick = 1u;
	submission.m_terminate = 1u;
	SGXL_LOG_DEBUG("sgxl::RenderBackend: flushFrame calling Driver::submit "
		"(draws=%u clear=%u)", drawCount, clearValid);
	// Async display queue: keep at most one entry pending before the kick submit so the
	// display thread has completed the oldest buffer's sync ops (otherwise SGXKickTA waits
	// on stale display sync ops, making end_frame much slower) and the event wait yields
	// core0 to CPU workers. Placed before submit so recording this frame still overlaps the
	// previous frame's GPU work.
	if (m_pipelinePresent != 0u && m_display != 0 && m_display->isAsyncQueue())
	{
		(void)m_display->waitQueuePendingAtMost(1u);
	}
	const bool submitOk = m_driver->submit(submission);
	if (submitOk)
	{
		m_statsKicks++;
		m_statsDrawCalls += submission.m_primitiveCount;
		m_statsCpuSubmitUs += submitTimer.getElapsedUs();
	}
	SGXL_LOG_INFO("sgxl::RenderBackend: Driver::submit returned %u (last error %d)",
		submitOk ? 1u : 0u, m_driver->getLastError());
	if (!submitOk)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: Driver::submit failed (last error %d)",
			m_driver->getLastError());
		return false;
	}
	m_frameSubmitted = 1;
	m_submittedKicks++;
	m_frameKickCount++;
	if (m_depthClearedKickPending != 0u)
	{
		// This kick both cleared and stored depth: later kicks in the same frame must load it.
		m_depthCleared = 0u;
		m_depthClearedFramebuffer = 0u;
		m_depthClearedFull = 1u;
		m_depthClearedKickPending = 0u;
	}
	if (m_stencilClearedKickPending != 0u)
	{
		// This kick delivered the fallback stencil clear; later kicks in the same frame must
		// load the stored stencil plane rather than relying on the background value.
		m_stencilCleared = 0u;
		m_stencilClearedFramebuffer = 0u;
		m_stencilClearedFull = 1u;
		m_stencilClearedKickPending = 0u;
	}
	// Async submission: record the kick token; the completion is waited by finish(),
	// by present() once per logical frame, or before a staging block/ring slot is
	// reused - never synchronously here.
	const uint32_t token = m_driver->getLastKickToken();
	if (token != 0u && m_frameKickTokenCount < kg_maxFrameKickTokens)
	{
		m_frameKickTokens[m_frameKickTokenCount++] = token;
	}
	if (token != 0u && m_pipelinePresent != 0u && m_frameStagingParity < 2u &&
		m_parityKickTokenCount[m_frameStagingParity] < kg_maxFrameKickTokens)
	{
		m_parityKickTokens[m_frameStagingParity]
			[m_parityKickTokenCount[m_frameStagingParity]++] = token;
	}
	if (drawCount > 0)
	{
		m_pdsStagingToken = token;
		m_dmaStagingToken = token;
	}
	if (m_fragmentTextureStateStagedThisKick != 0u)
	{
		m_fragmentTextureStateToken = token;
		m_fragmentTextureStateStagedThisKick = 0u;
	}
	SGXL_LOG_DEBUG("sgxl::RenderBackend: frame %u kick submitted async (draws=%u "
		"clear=%u kick=%u token=%u inFrame=%u)", m_frameIndex, drawCount,
		clearValid, m_driver->getKickCount(), token, m_frameKickTokenCount);
	m_frameIndex++;
	return true;
}

bool RenderBackend::appendGroupToMultiSubmission(const FrameProgramBundle &bundle,
	const BundleFrameOutputPOD &output)
{
	const uint32_t groupDraws = m_kickDrawCount;
	// Diagnostic: per-state-group bundle fields for one-shot multi-group kicks. The global
	// KICKDETAIL only shows group 0's bundle; each group's attribute payload and stream
	// layout are logged here (SgxlOptionsExt::kick_debug, up to 16 groups).
	{
		static uint32_t s_kickGroupLogs = 0u;
		if (runtime::ext().kick_debug != 0 && s_kickGroupLogs < 16u)
		{
			s_kickGroupLogs++;
			const DrawRecord *firstDraw = m_kickFirstDraw < m_drawCount
				? &m_draws[m_kickFirstDraw] : 0;
			SGXL_LOG_WARN("sgxl: KICKGROUP group=%u draws=%u first=%u attrs=%u "
				"stride0=%u off0=%u stream=0x%08X payload=%u vpds=0x%08X/%u/%u "
				"fragCode=%08X/%08X statePds=%08X/%u edm=%08X/%u/%08X dblPart=%u "
				"bundleFlags=0x%X",
				(unsigned)m_groupSlotIndex, (unsigned)groupDraws,
				(unsigned)m_kickFirstDraw,
				(unsigned)(firstDraw != 0 ? firstDraw->m_attributeCount : 0u),
				(unsigned)(firstDraw != 0 ? firstDraw->m_attributeStrides[0] : 0u),
				(unsigned)(firstDraw != 0 ? firstDraw->m_attributeOffsets[0] : 0u),
				(unsigned)(firstDraw != 0 ? firstDraw->m_streamDeviceAddress : 0u),
				(unsigned)bundle.m_vertexAttributeBytes,
				(unsigned)bundle.m_vertexPdsAddress, (unsigned)bundle.m_vertexPdsDataSize,
				(unsigned)output.m_vertexPdsDataSize,
				(unsigned)bundle.m_fragmentCodeAddress,
				(unsigned)bundle.m_fragmentTaskControl,
				(unsigned)bundle.m_stateJobProgramAddress,
				(unsigned)bundle.m_stateJobProgramDataSize,
				(unsigned)bundle.m_edmPixelPdsAddress,
				(unsigned)bundle.m_edmPixelPdsDataSize,
				(unsigned)bundle.m_edmPixelPdsInfo,
				(unsigned)bundle.m_doublePixelPartitions,
				(unsigned)bundle.m_flags);
			// Raw MTE state-copy payload words (dirty mask + dirty groups) for the group, to
			// compare two groups (e.g. FFP against a shader group).
			const uint32_t count = bundle.m_stateWordCount < 25u ? bundle.m_stateWordCount : 25u;
			for (uint32_t w = 0; w < count; w += 8u)
			{
				const uint32_t n = (count - w) < 8u ? (count - w) : 8u;
				SGXL_LOG_WARN("sgxl: KICKSTATE group=%u w=%u/%u: %08X %08X %08X %08X "
					"%08X %08X %08X %08X", (unsigned)m_groupSlotIndex, (unsigned)w,
					(unsigned)count, (unsigned)(n > 0u ? bundle.m_stateWordsCopy[w + 0u] : 0u),
					(unsigned)(n > 1u ? bundle.m_stateWordsCopy[w + 1u] : 0u),
					(unsigned)(n > 2u ? bundle.m_stateWordsCopy[w + 2u] : 0u),
					(unsigned)(n > 3u ? bundle.m_stateWordsCopy[w + 3u] : 0u),
					(unsigned)(n > 4u ? bundle.m_stateWordsCopy[w + 4u] : 0u),
					(unsigned)(n > 5u ? bundle.m_stateWordsCopy[w + 5u] : 0u),
					(unsigned)(n > 6u ? bundle.m_stateWordsCopy[w + 6u] : 0u),
					(unsigned)(n > 7u ? bundle.m_stateWordsCopy[w + 7u] : 0u));
			}
		}
	}
	// State batching must never cross an app-group boundary: different groups exist precisely
	// because their draw state differs (depth/stencil/blend/viewport/scissor/polygon offset).
	// Without this base check a later group whose program/uniforms match the previous group
	// would silently inherit the earlier group's MTE state (e.g. a polygon-offset pass reusing
	// the unbiased state, letting red win the coplanar depth test).
	const uint32_t groupStateBase = m_multiStateCount;
	// Per-draw vertex-PDS dedupe (SgxlOptionsExt::pds_dedupe, default on): the patched
	// vertex-PDS copy differs between consecutive draws only by the stream base address it
	// carries. Draws that share a stream base (glesgear: 280 strips over 3 VBOs, i.e.
	// 140/70/70 strips per gear) point at the SAME staged PDS program instead of emitting a
	// fresh copy per draw. That avoids 277 memcpy/patch copies per glesgear frame and lets
	// the TA reuse one vertex-PDS image per gear instead of 280 distinct ones.
	const bool pdsDedupeEnabled = runtime::ext().pds_dedupe != 0;
	const bool stateEpochFast = stateEpochFastPathEnabled();
	bool pdsCachedValid = false;
	GpuAddress pdsCachedStream = 0u;
	uint32_t pdsCachedAddress = 0u;
	for (uint32_t d = 0; d < groupDraws; d++)
	{
		if (m_multiStateCount >= kick::kg_maxStatesPerKick ||
			m_multiPrimitiveCount >= kg_maxDraws)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: one-shot frame exceeds the state-group cap "
				"(%u states / %u draws); remaining draws of this frame are dropped",
				m_multiStateCount, m_multiPrimitiveCount);
			return false;
		}
		const DrawRecord &draw = m_draws[m_kickFirstDraw + d];
		uint32_t stateIndex = m_multiStateCount;
		// Batch consecutive draws that have identical program, uniforms and texture
		// bindings into one state group: they only differ by their per-draw vertex PDS.
		if (stateIndex > groupStateBase && stateIndex != 0u &&
			m_multiStateDrawIndex[stateIndex - 1u] != 0xFFFFFFFFu)
		{
			const DrawRecord &previous =
				m_draws[m_multiStateDrawIndex[stateIndex - 1u]];
			// Draw-epoch fast path: equal state + uniform epochs (same program) prove the
			// state and uniform snapshots are byte-identical, so the ~250-byte memcmps are
			// skipped. Texture handles and UBO addresses are still compared: their remaps
			// travel in the DrawDesc, not in the epochs.
			const bool epochSame = stateEpochFast &&
				previous.m_program == draw.m_program &&
				previous.m_stateEpoch == draw.m_stateEpoch &&
				previous.m_uniformEpoch == draw.m_uniformEpoch;
			bool sameState;
			if (epochSame)
			{
				// The per-draw query words are derived from desc.m_queryExclude as well as the
				// backend visibility state, so they are compared directly even on the fast path.
				sameState =
					memcmp(previous.m_queryState, draw.m_queryState,
						sizeof(draw.m_queryState)) == 0 &&
					backendPrimitiveClass(previous.m_desc.m_mode, previous.m_desc.m_pointSprite,
						previous.m_desc.m_pointSpriteUv10, previous.m_desc.m_polygonMode) ==
						backendPrimitiveClass(draw.m_desc.m_mode, draw.m_desc.m_pointSprite,
							draw.m_desc.m_pointSpriteUv10, draw.m_desc.m_polygonMode) &&
					memcmp(previous.m_textureHandles, draw.m_textureHandles,
						sizeof(draw.m_textureHandles)) == 0 &&
					memcmp(previous.m_vertexTextureHandles, draw.m_vertexTextureHandles,
						sizeof(draw.m_vertexTextureHandles)) == 0 &&
					memcmp(previous.m_desc.m_uniformBufferAddresses,
						draw.m_desc.m_uniformBufferAddresses,
						sizeof(draw.m_desc.m_uniformBufferAddresses)) == 0;
			}
			else
			{
				sameState = previous.m_program == draw.m_program &&
					memcmp(previous.m_desc.m_stencilState, draw.m_desc.m_stencilState,
						sizeof(draw.m_desc.m_stencilState)) == 0 &&
					backendPrimitiveClass(previous.m_desc.m_mode, previous.m_desc.m_pointSprite,
						previous.m_desc.m_pointSpriteUv10, previous.m_desc.m_polygonMode) ==
						backendPrimitiveClass(draw.m_desc.m_mode, draw.m_desc.m_pointSprite,
							draw.m_desc.m_pointSpriteUv10, draw.m_desc.m_polygonMode) &&
					previous.m_uniformSize == draw.m_uniformSize &&
					memcmp(previous.m_desc.m_polygonOffsetState,
						draw.m_desc.m_polygonOffsetState,
						sizeof(draw.m_desc.m_polygonOffsetState)) == 0 &&
					memcmp(previous.m_queryState, draw.m_queryState,
						sizeof(draw.m_queryState)) == 0 &&
					memcmp(previous.m_textureHandles, draw.m_textureHandles,
						sizeof(draw.m_textureHandles)) == 0 &&
					memcmp(previous.m_vertexTextureHandles, draw.m_vertexTextureHandles,
						sizeof(draw.m_vertexTextureHandles)) == 0 &&
					memcmp(previous.m_desc.m_uniformBufferAddresses,
						draw.m_desc.m_uniformBufferAddresses,
						sizeof(draw.m_desc.m_uniformBufferAddresses)) == 0;
				if (sameState && draw.m_uniformSize != 0u &&
					draw.m_uniformSize <= kg_maxDrawUniformBytes)
				{
					sameState = memcmp(
						&m_drawUniformData[m_multiStateDrawIndex[stateIndex - 1u] *
							kg_maxDrawUniformBytes],
						&m_drawUniformData[(m_kickFirstDraw + d) * kg_maxDrawUniformBytes],
						draw.m_uniformSize) == 0;
				}
			}
			if (sameState)
			{
				stateIndex = stateIndex - 1u;
			}
		}
		if (stateIndex >= kick::kg_maxStatesPerKick)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: one-shot frame needs more state groups than "
				"the cap (%u); remaining draws are dropped for this frame",
				kick::kg_maxStatesPerKick);
			return false;
		}
		const bool newState = stateIndex == m_multiStateCount;
		if (newState)
		{
			m_multiStateDrawIndex[stateIndex] = m_kickFirstDraw + d;
		}
		uint32_t drawUniformAddress = 0u;
		if (newState && draw.m_uniformSize != 0u &&
			draw.m_uniformSize <= kg_maxDrawUniformBytes && m_uniformBuffer.m_valid != 0u)
		{
			uint8_t *uniformCpu = (uint8_t *)m_uniformBuffer.m_cpu +
				stateIndex * kg_maxDrawUniformBytes;
			memcpy(uniformCpu,
				&m_drawUniformData[(m_kickFirstDraw + d) * kg_maxDrawUniformBytes],
				draw.m_uniformSize);
			drawUniformAddress = m_uniformBuffer.m_gpu +
				stateIndex * kg_maxDrawUniformBytes;
		}

		// --- state words: clone the group's patched MTE state, then replace the fragment
		// texture-state word with this draw's own texture-state block (new states only) ---
		uint32_t *stateWords = m_multiStateWords[stateIndex];
		// GXM-style fragment state reuse (gxmContextWriteState skips fragment/MTE state when
		// only vertex defaults changed): a new state whose program, fragment default
		// uniform bytes, textures and uniform-buffer addresses match the previous state can
		// reuse the previous state's fragment DMA/constant/texture staging. Only the
		// per-state vertex DMA (inline VDM vertex state) changes. If the resulting MTE
		// state words are then identical to the previous state, the VDM stream skips the
		// MTE state job entirely (m_skipMteStateJob).
		bool reuseFragmentState = false;
		if (newState && stateIndex > 0u &&
			m_multiStateDrawIndex[stateIndex - 1u] != 0xFFFFFFFFu)
		{
			const DrawRecord &prevDraw =
				m_draws[m_multiStateDrawIndex[stateIndex - 1u]];
			ProgramRecord *program = findProgram(draw.m_program);
			if (program != 0 && prevDraw.m_program == draw.m_program &&
				prevDraw.m_uniformSize == draw.m_uniformSize &&
				draw.m_uniformSize <= kg_maxDrawUniformBytes &&
				bundle.m_pdsStateBaseWordIndex != 0xFFFFFFFFu &&
				// Fragment variant key: same program alone is not enough (the official
				// patcher also keys on blend state, MSAA mode, output format and
				// framebuffer type). Code addresses are per app group, so compare the
				// semantic inputs instead.
				prevDraw.m_framebuffer == draw.m_framebuffer &&
				memcmp(prevDraw.m_desc.m_blendState, draw.m_desc.m_blendState,
					sizeof(draw.m_desc.m_blendState)) == 0 &&
				m_multiStates[stateIndex - 1u].m_stateWordCount == bundle.m_stateWordCount &&
				memcmp(prevDraw.m_desc.m_uniformBufferAddresses,
					draw.m_desc.m_uniformBufferAddresses,
					sizeof(draw.m_desc.m_uniformBufferAddresses)) == 0 &&
				memcmp(prevDraw.m_textureHandles, draw.m_textureHandles,
					sizeof(draw.m_textureHandles)) == 0 &&
				memcmp(prevDraw.m_vertexTextureHandles, draw.m_vertexTextureHandles,
					sizeof(draw.m_vertexTextureHandles)) == 0)
			{
				const uint32_t fragmentOffset = program->m_fragmentUniformOffset;
				if (fragmentOffset <= draw.m_uniformSize)
				{
					const uint32_t fragmentBytes = draw.m_uniformSize - fragmentOffset;
					const uint32_t prevUniformIndex =
						m_multiStateDrawIndex[stateIndex - 1u];
					const uint32_t curUniformIndex = m_kickFirstDraw + d;
					reuseFragmentState = fragmentBytes == 0u ||
						memcmp(&m_drawUniformData[prevUniformIndex * kg_maxDrawUniformBytes +
								fragmentOffset],
							&m_drawUniformData[curUniformIndex * kg_maxDrawUniformBytes +
								fragmentOffset],
							fragmentBytes) == 0;
				}
			}
		}
		if (newState)
		{
			zeroBytes(stateWords, sizeof(m_multiStateWords[stateIndex]));
			memcpy(stateWords, bundle.m_stateWordsCopy, bundle.m_stateWordCount * 4u);
			if (reuseFragmentState)
			{
				const uint32_t base = bundle.m_pdsStateBaseWordIndex;
				if (base != 0xFFFFFFFFu && base + 2u < bundle.m_stateWordCount)
				{
					const uint32_t *prevWords = m_multiStateWords[stateIndex - 1u];
					stateWords[base + 0u] = prevWords[base + 0u];
					stateWords[base + 1u] = prevWords[base + 1u];
					stateWords[base + 2u] = prevWords[base + 2u];
				}
			}
		}
		if (newState && (drawUniformAddress != 0u ||
			output.m_constantBlockStagedWordCount != 0u) &&
			output.m_uniformDmaStagedWordCount != 0u && m_dmaStagingBlock.m_valid != 0u)
		{
			// Vertex-state (secondary PDS) object: the provider's staged uniform-DMA words
			// with word 0 rebound to this draw's uniform buffer slot.
			const uint32_t dmaSlot = stateIndex * 0x40u;
			if (dmaSlot + output.m_uniformDmaStagedWordCount * 4u <= m_dmaStagingBlock.m_size)
			{
				uint32_t *dmaWords = (uint32_t *)((uint8_t *)m_dmaStagingBlock.m_cpu +
					dmaSlot);
				memcpy(dmaWords, output.m_uniformDmaStagedWords,
					output.m_uniformDmaStagedWordCount * 4u);
				if (drawUniformAddress != 0u)
				{
					for (uint32_t ubWord = 0;
						ubWord < output.m_uniformDmaDefaultUbWordCount && ubWord < 8u; ubWord++)
					{
						const uint32_t word = output.m_uniformDmaDefaultUbWords[ubWord];
						if (word < output.m_uniformDmaStagedWordCount)
						{
							dmaWords[word] = drawUniformAddress;
						}
					}
				}
				if (output.m_constantBlockStagedWordCount != 0u &&
					output.m_constantBlockDmaWordIndex != 0xFFFFFFFFu &&
					output.m_constantBlockDmaWordIndex < output.m_uniformDmaStagedWordCount)
				{
					const uint32_t constantSlot = 0x1000u + stateIndex * 0x200u;
					if (constantSlot + output.m_constantBlockStagedWordCount * 4u <=
						m_dmaStagingBlock.m_size)
					{
						uint8_t *constBlockCpu = (uint8_t *)m_dmaStagingBlock.m_cpu +
							constantSlot;
						memcpy(constBlockCpu, output.m_constantBlockStagedWords,
							output.m_constantBlockStagedWordCount * 4u);
						// Multi-state groups may share a program with different uniforms: the
						// provider patched default-UB words with the group's first draw address;
						// re-patch with THIS state's uniform address. A constant block in DMA
						// word 0 must stay in word 0 (its own word 0 points at the UB).
						if (drawUniformAddress != 0u)
						{
							for (uint32_t pi = 0;
								pi < output.m_constantBlockDefaultUbPatchCount && pi < 8u; pi++)
							{
								const uint32_t word =
									output.m_constantBlockDefaultUbPatchWord[pi];
								if (word < output.m_constantBlockStagedWordCount)
								{
									((uint32_t *)constBlockCpu)[word] = drawUniformAddress +
										output.m_constantBlockDefaultUbPatchByteOffset[pi];
								}
							}
						}
						patchConstantTextureRefs(output.m_constantTextureCount,
							output.m_constantTextureDataWord, output.m_constantTextureWord,
							m_draws[m_multiStateDrawIndex[stateIndex]].m_vertexTextureHandles,
							output.m_constantBlockStagedWordCount,
							(uint32_t *)constBlockCpu);
						dmaWords[output.m_constantBlockDmaWordIndex] =
							m_dmaStagingBlock.m_gpu + constantSlot;
					}
				}
			}
		}
		if (newState && !reuseFragmentState && (drawUniformAddress != 0u ||
			output.m_fragmentConstantBlockStagedWordCount != 0u) &&
			output.m_fragmentUniformDmaStagedWordCount != 0u &&
			m_fragmentDmaStagingBlock.m_valid != 0u &&
			bundle.m_pdsStateBaseWordIndex != 0xFFFFFFFFu &&
			bundle.m_pdsStateBaseWordIndex < bundle.m_stateWordCount)
		{
			const uint32_t fragDmaSlot = stateIndex * 0x40u;
			if (fragDmaSlot + output.m_fragmentUniformDmaStagedWordCount * 4u <=
				m_fragmentDmaStagingBlock.m_size)
			{
				uint32_t *fragWords =
					(uint32_t *)((uint8_t *)m_fragmentDmaStagingBlock.m_cpu +
						fragDmaSlot);
				memcpy(fragWords, output.m_fragmentUniformDmaStagedWords,
					output.m_fragmentUniformDmaStagedWordCount * 4u);
				if (drawUniformAddress != 0u)
				{
					for (uint32_t ubWord = 0;
						ubWord < output.m_fragmentUniformDmaDefaultUbWordCount && ubWord < 8u;
						ubWord++)
					{
						const uint32_t word =
							output.m_fragmentUniformDmaDefaultUbWords[ubWord];
						if (word < output.m_fragmentUniformDmaStagedWordCount)
						{
							fragWords[word] = drawUniformAddress +
								output.m_fragmentUniformOffsetBytes;
						}
					}
				}
				// Fragment constant block (see the single-state path): stage it above the
				// state slots and patch its DMA entry address word.
				bool fragConstAtWord0 = false;
				if (output.m_fragmentConstantBlockStagedWordCount != 0u &&
					output.m_fragmentConstantBlockDmaWordIndex != 0xFFFFFFFFu &&
					output.m_fragmentConstantBlockDmaWordIndex <
						output.m_fragmentUniformDmaStagedWordCount)
				{
					const uint32_t fragConstSlot = 0x1000u + stateIndex * 0x200u;
					if (fragConstSlot + output.m_fragmentConstantBlockStagedWordCount * 4u <=
						m_fragmentDmaStagingBlock.m_size)
					{
						uint8_t *fragConstCpu =
							(uint8_t *)m_fragmentDmaStagingBlock.m_cpu + fragConstSlot;
						memcpy(fragConstCpu, output.m_fragmentConstantBlockStagedWords,
							output.m_fragmentConstantBlockStagedWordCount * 4u);
						// Per-state default-UB re-patch: the fragment uniform base is
						// drawUniformAddress + the program's fragment-uniform offset.
						if (drawUniformAddress != 0u)
						{
							for (uint32_t pi = 0;
								pi < output.m_fragmentConstantBlockDefaultUbPatchCount && pi < 8u;
								pi++)
							{
								const uint32_t word =
									output.m_fragmentConstantBlockDefaultUbPatchWord[pi];
								if (word < output.m_fragmentConstantBlockStagedWordCount)
								{
									((uint32_t *)fragConstCpu)[word] = drawUniformAddress +
										output.m_fragmentUniformOffsetBytes +
										output.m_fragmentConstantBlockDefaultUbPatchByteOffset[pi];
								}
							}
						}
						patchConstantTextureRefs(output.m_fragmentConstantTextureCount,
							output.m_fragmentConstantTextureDataWord,
							output.m_fragmentConstantTextureWord,
							m_draws[m_multiStateDrawIndex[stateIndex]].m_textureHandles,
							output.m_fragmentConstantBlockStagedWordCount,
							(uint32_t *)fragConstCpu);
						fragWords[output.m_fragmentConstantBlockDmaWordIndex] =
							m_fragmentDmaStagingBlock.m_gpu + fragConstSlot;
						fragConstAtWord0 =
							output.m_fragmentConstantBlockDmaWordIndex == 0u;
					}
				}
				// The fragment default-UBO base is the uniform block base plus the program's
				// fragment-uniform offset (vertex uniforms occupy the first section). When the
				// constant block itself lives in DMA word 0, word 0 must stay the constant-block
				// address; its own word 0 was patched to the UB address above.
				if (drawUniformAddress != 0u && !fragConstAtWord0 &&
					output.m_fragmentUniformDmaDefaultUbWordCount == 0u)
				{
					// Compatibility fallback for a buf14 entry 0 whose default-UB word list was
					// not recorded; never write this over a UBO address word or a code ref.
					fragWords[0] = drawUniformAddress + output.m_fragmentUniformOffsetBytes;
				}
				stateWords[bundle.m_pdsStateBaseWordIndex] =
					((uint32_t)((m_fragmentDmaStagingBlock.m_gpu + fragDmaSlot) >> 4u) &
						0x0FFFFFFFu) |
					(((output.m_fragmentUniformDmaDataSizeBytes >> 4u) & 0x1Fu) << 27u);
			}
		}
		if (newState && !reuseFragmentState && bundle.m_fragmentSamplerCount <= 16u &&
			(bundle.m_fragmentSamplerCount != 0u || bundle.m_fragmentInputCount != 0u) &&
			bundle.m_pdsStateWordIndex != 0xFFFFFFFFu &&
			bundle.m_pdsStateWordIndex < bundle.m_stateWordCount &&
			m_fragmentTextureStateStaging.m_valid != 0u)
		{
			uint32_t controlWords[64];
			FragmentTextureStateInput textureInput;
			if (gatherFragmentTextureState(bundle.m_fragmentInputCount,
				bundle.m_fragmentInputSampled, bundle.m_fragmentInputTextureIndices,
				bundle.m_fragmentInputIteratorBits, bundle.m_fragmentInputSamplerBits,
				bundle.m_fragmentInputWordsAll, bundle.m_fragmentSamplerCount,
				bundle.m_fragmentTextureIndices, bundle.m_fragmentSamplerBits,
				bundle.m_fragmentIteratorBits, bundle.m_fragmentInputWords,
				draw.m_textureHandles, kg_maxTextureUnits, textureInput, controlWords))
			{
				textureInput.m_codeAddress = bundle.m_fragmentCodeAddress;
				textureInput.m_taskControl = bundle.m_fragmentTaskControl;
				textureInput.m_textureControlWords = controlWords;
				textureInput.m_texCoordRemap = bundle.m_fragmentTexCoordRemap;
				uint32_t textureWords[160];
				uint32_t textureDataSize = 0u;
				uint32_t textureTotalSize = 0u;
				const uint32_t textureWordCount = buildFragmentTextureStateBlock(
					textureInput, textureWords, 160u, &textureDataSize, &textureTotalSize);
				const uint32_t textureOffset = m_textureStagingUsed;
				if (textureWordCount == 0u || textureOffset + 0x200u >
					m_fragmentTextureStateStaging.m_size)
				{
					SGXL_LOG_ERROR("sgxl::RenderBackend: per-draw texture-state staging "
						"overflow");
					return false;
				}
				memcpy((uint8_t *)m_fragmentTextureStateStaging.m_cpu + textureOffset,
					textureWords, textureWordCount * 4u);
				m_textureStagingUsed = textureOffset + 0x200u;
				stateWords[bundle.m_pdsStateWordIndex] = fragmentPdsStateWord(
					m_fragmentTextureStateStaging.m_gpu + textureOffset, textureDataSize);
			}
		}

		// --- state-update program copy pointed at this state's MTE state-data slot ---
		// (only for newly created states; batched draws reuse the previous state group)
		if (newState)
		{
		const uint32_t programWords = output.m_stateJobProgramWordCount;
		const uint32_t programBytes = programWords * 4u;
		if (programWords == 0u || output.m_stateJobProgramWords == 0)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: missing state-update program block");
			return false;
		}
		uint32_t pdsOffset = (m_pdsStagingUsed + 15u) & ~15u;
		if (pdsOffset + programBytes > m_pdsStagingBlock.m_size)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: state program staging overflow");
			return false;
		}
		uint8_t *programCopy = (uint8_t *)m_pdsStagingBlock.m_cpu + pdsOffset;
		memcpy(programCopy, output.m_stateJobProgramWords, programBytes);
		// One-shot frame assembly: every state group has its own MTE state-data slot in the
		// driver's per-kick slot array; the state-update program's data word 0 is its address.
		const uint32_t stateSlotAddress =
			m_driver->getMteStateSlotAddress(m_stateSlotBase, stateIndex);
		((uint32_t *)programCopy)[0] = stateSlotAddress;
		m_pdsStagingUsed = pdsOffset + programBytes;

		kick::StateJobInput &groupState = m_multiStates[stateIndex];
		if (newState)
		{
			zeroBytes(&groupState, sizeof(groupState));
		}
		groupState.m_pdsProgramDeviceAddress = m_pdsStagingBlock.m_gpu + pdsOffset;
		groupState.m_pdsProgramDataSize = output.m_stateJobProgramDataSize;
		groupState.m_stateWordCount = bundle.m_stateWordCount;
		groupState.m_stateWords = stateWords;
		groupState.m_usePipe = bundle.m_stateJobUsePipe;
		groupState.m_partitions = bundle.m_stateJobPartitions;
		groupState.m_vertexStateDmaEnabled = bundle.m_vertexStateDmaEnabled;
		// MTE dirty-state parity with gxmContextWriteState: if this state's MTE words are
		// byte-identical to the previous emitted state's words, the VDM stream keeps the
		// previous MTE state and only emits the inline vertex-state object for this draw.
		groupState.m_skipMteStateJob = 0u;
		if (stateIndex > 0u &&
			m_multiStates[stateIndex - 1u].m_stateWordCount == bundle.m_stateWordCount &&
			memcmp(stateWords, m_multiStateWords[stateIndex - 1u],
				bundle.m_stateWordCount * 4u) == 0)
		{
			groupState.m_skipMteStateJob = 1u;
			static uint32_t s_skipStateLogs = 0u;
			if (s_skipStateLogs < 8u)
			{
				s_skipStateLogs++;
				SGXL_LOG_INFO("sgxl: skip MTE state job for state %u (identical to state %u)",
					(unsigned)stateIndex, (unsigned)(stateIndex - 1u));
			}
		}
		// The staged uniform-DMA block only exists when the group's bundle enables the
		// vertex-state DMA job; the kick validator rejects an address with the flag off.
		groupState.m_vertexStateDmaProgramDeviceAddress =
			(bundle.m_vertexStateDmaEnabled != 0u && drawUniformAddress != 0u &&
				m_dmaStagingBlock.m_valid != 0u) ?
				(m_dmaStagingBlock.m_gpu + stateIndex * 0x40u) :
				(bundle.m_vertexStateDmaEnabled != 0u ? bundle.m_vertexStateDmaAddress : 0u);
		groupState.m_vertexStateDmaDataSize = bundle.m_vertexStateDmaDataSize;
		groupState.m_vertexStateDmaUseAttributeWords =
			bundle.m_vertexStateDmaUseAttributeWords;
		}

		// --- per-draw vertex-PDS program copy (data segment patched with this draw's
		// staged vertex stream base) ---
		const uint32_t templateWords = output.m_vertexPdsProgramWordCount;
		const uint32_t templateBytes = templateWords * 4u;
		const uint32_t templateDataWords = output.m_vertexPdsDataWordCount;
		if (templateWords == 0u || output.m_vertexPdsProgramWords == 0)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: missing vertex-PDS program block");
			return false;
		}
		const GpuAddress streamAddress = draw.m_streamDeviceAddress;
		const bool reusePds = pdsDedupeEnabled && pdsCachedValid &&
			(output.m_streamPatchCount == 0u || streamAddress == pdsCachedStream);
		GpuAddress vertexPdsAddress;
		if (reusePds)
		{
			// Same patched vertex-PDS image as the previous draw in this group.
			vertexPdsAddress = pdsCachedAddress;
		}
		else
		{
		uint32_t pdsOffset = (m_pdsStagingUsed + 15u) & ~15u;
		if (pdsOffset + templateBytes > m_pdsStagingBlock.m_size)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: vertex-PDS staging overflow");
			return false;
		}
		uint32_t *vertexPds = (uint32_t *)((uint8_t *)m_pdsStagingBlock.m_cpu + pdsOffset);
		memcpy(vertexPds, output.m_vertexPdsProgramWords, templateBytes);
		for (uint32_t patchIndex = 0; patchIndex < output.m_streamPatchCount;
			patchIndex++)
		{
			const uint32_t dataWord = output.m_streamPatches[patchIndex].m_dataWord;
			if (dataWord < templateDataWords)
			{
				vertexPds[dataWord] = streamAddress +
					output.m_streamPatches[patchIndex].m_byteOffset;
			}
		}
		m_pdsStagingUsed = pdsOffset + templateBytes;
		vertexPdsAddress = m_pdsStagingBlock.m_gpu + pdsOffset;
		pdsCachedValid = true;
		pdsCachedStream = streamAddress;
		pdsCachedAddress = vertexPdsAddress;
		{
			static uint32_t s_pdsLogs = 0u;
			if (runtime::ext().kick_debug != 0 && s_pdsLogs < 16u)
			{
				s_pdsLogs++;
				const uint32_t wc = templateDataWords < 16u ? templateDataWords : 16u;
				SGXL_LOG_WARN("sgxl: KICKPDS group=%u add=0x%08X words=%u/%u dataWords=%u "
					"stream=0x%08X: %08X %08X %08X %08X %08X %08X %08X %08X",
					(unsigned)m_groupSlotIndex, (unsigned)(m_pdsStagingBlock.m_gpu + pdsOffset),
					(unsigned)wc, (unsigned)templateBytes, (unsigned)templateDataWords,
					(unsigned)streamAddress,
					(unsigned)(wc > 0u ? vertexPds[0] : 0u), (unsigned)(wc > 1u ? vertexPds[1] : 0u),
					(unsigned)(wc > 2u ? vertexPds[2] : 0u), (unsigned)(wc > 3u ? vertexPds[3] : 0u),
					(unsigned)(wc > 4u ? vertexPds[4] : 0u), (unsigned)(wc > 5u ? vertexPds[5] : 0u),
					(unsigned)(wc > 6u ? vertexPds[6] : 0u), (unsigned)(wc > 7u ? vertexPds[7] : 0u));
			}
		}
		}
		// Every PrimitiveInput field is written below; no zero-fill needed (44 B * 280 draws).
		kick::PrimitiveInput &primitive = m_primitiveInputs[m_multiPrimitiveCount];
		primitive.m_indexDataDeviceAddress = draw.m_indexDeviceAddress;
		primitive.m_indexCount = draw.m_indexCount;
		primitive.m_indexSize16Bit = draw.m_indexSize16Bit;
		primitive.m_vertexPdsProgramDeviceAddress = vertexPdsAddress;
		primitive.m_vertexPdsProgramDataSize = bundle.m_vertexPdsDataSize;
		primitive.m_vertexShaderPasInBytes = bundle.m_vertexAttributeBytes;
		primitive.m_vertexDmsMaxInputInstances = bundle.m_vertexDmsMaxInputInstances;
		primitive.m_vertexDmsMaxVerticesPerPartition =
			bundle.m_vertexDmsMaxVerticesPerPartition;
		primitive.m_vertexDmsWord = bundle.m_vertexDmsWord;
		primitive.m_primitiveType = backendPrimitiveType(draw.m_desc.m_mode);
		primitive.m_stateIndex = stateIndex;
		m_multiPrimitiveCount++;
		if (newState)
		{
			m_multiStateCount++;
		}
	}
	return true;
}

void RenderBackend::setPendingClearColour(float red, float green, float blue, float alpha)
{
	m_clearColour[0] = red;
	m_clearColour[1] = green;
	m_clearColour[2] = blue;
	m_clearColour[3] = alpha;
	m_clearColourValid = 1u;
	// The kicks' solid clear-colour background texture is filled from m_clear: keep it in
	// sync with the GL clear colour even when no backend clear (depth/stencil fallback)
	// follows (a zero background texture paints black border tiles around geometry).
	m_clear.m_color[0] = red;
	m_clear.m_color[1] = green;
	m_clear.m_color[2] = blue;
	m_clear.m_color[3] = alpha;
}

void RenderBackend::markLastDrawGroupAsClear()
{
	if (m_drawCount != 0u)
	{
		m_clearDrawIndex = m_drawCount - 1u;
		m_hasClearDrawGroup = 1u;
		// glClear never contributes to occlusion queries or PRIMITIVES_GENERATED, even when
		// the clear happens inside a query's Begin/End interval.
		m_draws[m_drawCount - 1u].m_queryState[0] = query::kNoCounterIndex;
		m_draws[m_drawCount - 1u].m_queryState[1] = 0u;
	}
}

void RenderBackend::softwareClearBackBuffer()
{
	if (m_display == 0)
	{
		return;
	}
	const uint32_t bufferIndex = m_display->getBackBufferIndex();
	void *cpuBuffer = m_display->getBufferCpuAddress(bufferIndex);
	const uint32_t width = m_display->getWidth();
	const uint32_t height = m_display->getHeight();
	const uint32_t pitch = m_display->getPitch();
	if (cpuBuffer == 0 || width == 0 || height == 0 || pitch < width)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: software fallback clear unavailable (buffer %u)", bufferIndex);
		return;
	}
	float channels[4];
	for (uint32_t i = 0; i < 4u; i++)
	{
		float value = m_clearColour[i];
		channels[i] = value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
	}
	const uint32_t red = (uint32_t)(channels[0] * 255.0f + 0.5f);
	const uint32_t green = (uint32_t)(channels[1] * 255.0f + 0.5f);
	const uint32_t blue = (uint32_t)(channels[2] * 255.0f + 0.5f);
	const uint32_t alpha = (uint32_t)(channels[3] * 255.0f + 0.5f);
	// Display format A8B8G8R8: byte order R,G,B,A in memory (little-endian word A<<24|B<<16|G<<8|R).
	const uint32_t packed = red | (green << 8) | (blue << 16) | (alpha << 24);
	// Prefer the 2D engine for the fallback fill: the PTLA fill runs at ~1.5 GB/s on CDRAM vs
	// ~0.63 GB/s for the CPU loop (docs/design/MEMORY_COPY_STRATEGY.md). The PTLA fill colour
	// word is memory-ordered RGBA (0xFF604020 fills A=FF, R=0x20, G=0x40, B=0x60), i.e.
	// A<<24|B<<16|G<<8|R.
	const uint32_t backBufferGpu = m_display->getBackBufferGpuAddress();
	if (m_driver != 0 && backBufferGpu != 0 &&
		m_driver->submitPtlaFill(backBufferGpu, pitch * 4u,
			(alpha << 24) | (blue << 16) | (green << 8) | red, 0, 0,
			(int32_t)width, (int32_t)height))
	{
		SGXL_LOG_INFO("sgxl::RenderBackend: software fallback colour clear via PTLA 2D fill buffer=%u "
			"colour=0x%08X (%ux%u)", bufferIndex, packed, width, height);
		return;
	}
	uint32_t *row = (uint32_t *)cpuBuffer;
	for (uint32_t y = 0; y < height; y++)
	{
		for (uint32_t x = 0; x < width; x++)
		{
			row[x] = packed;
		}
		row += pitch;
	}
	SGXL_LOG_INFO("sgxl::RenderBackend: software fallback clear buffer=%u colour=0x%08X (%ux%u)",
		bufferIndex, packed, width, height);
}

void RenderBackend::submitPendingFrame(bool finalKick)
{
	const sgxl::time::ProcessTimer submitTimer;
	m_frameSubmitWaitUs = 0u;
	m_diagDraws = m_drawCount;
	m_diagAppGroups = 0u;
	m_diagOneShot = 0u;
	m_diagOverlapEligible = 0u;

	// The render surface is a property of ONE kick: re-derive it from the current
	// front-end framebuffer binding every time a kick is submitted. A mid-frame flush
	// (glClear is submitted as its own kick) can happen while an FBO is bound, and the
	// following display kick must then target the default surface again.
	m_frameSurfaceCaptured = 0u;
	captureFrameSurface();
	if (m_initialized == 0 || m_driver == 0)
	{
		return;
	}
	if (m_frameSubmitted != 0)
	{
	
		return;
	}
	if (m_clearValid == 0 && m_drawCount == 0)
	{
	
		return;
	}

	// Frame-level depth enable. Only draws that actually read or write depth/stencil may
	// attach the (sample-rate, 4x MSAA: 8.4 MiB) depth surface:
	//   - a stencil-tested draw needs the packed S8D24 surface;
	//   - depth writes always need the surface;
	//   - a depth compare other than ALWAYS reads depth;
	//   - depth test disabled, or ALWAYS with writes off (the colour-only FFP clear triangle
	//     sets exactly that state), is a no-op for depth and must NOT attach it.
	// Attaching the surface for a colour-only clear would move the whole sample-rate depth
	// surface through the force-load/force-store ZLS bits (4x: 16.7 MiB per frame) even when
	// no depth is used. SgxlOptionsExt::legacy_depth_rule attaches the surface for any draw
	// with depthState[0] != 0 (the colour-only clear triangle included).
	m_depthFrameEnabled = 0u;
	m_stencilFrameEnabled = 0u;
	const bool legacyDepthAttach = readPerfLegacyDepthFlag();
	for (uint32_t depthScan = 0; depthScan < m_drawCount; depthScan++)
	{
		const DrawDesc &scanDesc = m_draws[depthScan].m_desc;
		if (scanDesc.m_stencilState[0] != 0u)
		{
			m_depthFrameEnabled = 1u;
			m_stencilFrameEnabled = 1u;
			continue;
		}
		if (scanDesc.m_depthState[0] != 0u &&
			(legacyDepthAttach || scanDesc.m_depthState[1] != 0u ||
				scanDesc.m_depthState[2] != (uint32_t)GL_ALWAYS))
		{
			m_depthFrameEnabled = 1u;
		}
	}
	if (m_depthCleared != 0u)
	{
		// The frame requested a depth clear (e.g. glClear(GL_DEPTH_BUFFER_BIT)); the depth
		// surface must be attached even when the clear draw itself is merged into the
		// hardware background/background-depth path and no app draw uses depth.
		m_depthFrameEnabled = 1u;
	}
	if (m_stencilCleared != 0u)
	{
		// A stencil clear is delivered through the first kick's ISP background stencil value,
		// so the kick must carry the depth/stencil surface even if no stencil-tested draw is in
		// the frame (e.g. glClear(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)).
		m_depthFrameEnabled = 1u;
		m_stencilFrameEnabled = 1u;
	}

	const bool stateEpochFast = stateEpochFastPathEnabled();

	// 1) The program-group split (groupCount/groupStart) is only consumed by the non-one-shot
	// path below and by the kick-debug log. It is computed AFTER the app-group classification,
	// and only when the one-shot path is not taken: glesgear-like frames (clear + one program
	// group) skip a second pass over all 280 draw records (attribute-layout + state-snapshot
	// comparisons) in endFrame().
	static const uint32_t kMaxProgramGroups = 8u;
	uint32_t groupStart[kMaxProgramGroups];
	uint32_t groupCount = 0u;

	// Hybrid kicks (SgxlOptionsExt::hybrid_kicks): the colour clear keeps its own kick when
	// the frame has two or more app program groups; those app groups then share ONE
	// multi-state kick (two complete scenes per frame, the render-target dataset budget).
	// Frames with zero or one app program group keep the per-program kick path.
	const bool clearRequested = m_clearColourValid != 0u || m_clearValid != 0u;
	uint32_t appIndices[kg_maxDraws];
	uint32_t appDrawCount = 0u;
	uint32_t clearDrawIndex = (m_hasClearDrawGroup != 0u) ? m_clearDrawIndex : 0xFFFFFFFFu;
	// Clear merge: the clear program group is merged into the SAME multi-state kick as every
	// app group, so a logical frame is exactly ONE complete kick/scene (the scene starts with
	// the background object + clear triangle and continues with the app draws, matching gxm's
	// single scene kick). SgxlOptionsExt::hybrid_kicks selects the separate clear-kick +
	// app-kick model instead.
	const bool hybridKicks = runtime::ext().hybrid_kicks != 0;
	// Trailing-clear merge (PVR stream-append model): when glClear is the frame's last
	// recorded draw, append its group to the same one-shot multi-state kick after the app
	// groups instead of submitting a separate clear kick. SgxlOptionsExt::clear_merge = 0
	// disables the merge and submits a separate clear kick.
	const bool clearMerge = runtime::ext().clear_merge != 0;
	const bool mergeTrailingClear = clearMerge && !hybridKicks &&
		clearDrawIndex != 0xFFFFFFFFu && clearDrawIndex > 0u &&
		clearDrawIndex + 1u == m_drawCount;
	bool mergedClear = !hybridKicks && clearDrawIndex != 0xFFFFFFFFu &&
		m_drawCount > 1u;
	if (mergedClear && clearDrawIndex != 0u)
	{
		// An app may clear once during setup and again in frame 0 (gl1_test does): the frame then
		// has a leading run of clear-program draws and the recognized clear is not draw 0. Treat
		// the leading clear run as the merged clear group when every earlier draw is the same
		// clear program on the same framebuffer; mixed-framebuffer clear runs stay non-merged.
		const DrawRecord &clearDraw = m_draws[clearDrawIndex];
		for (uint32_t i = 0; i < clearDrawIndex; i++)
		{
			const DrawRecord &prior = m_draws[i];
			if (prior.m_program != clearDraw.m_program ||
				prior.m_framebuffer != clearDraw.m_framebuffer)
			{
				mergedClear = false;
				break;
			}
		}
	}
	for (uint32_t i = 0; i < m_drawCount; i++)
	{
		if (!mergedClear && !mergeTrailingClear && i == clearDrawIndex)
		{
			continue;
		}
		appIndices[appDrawCount++] = i;
	}
	const bool trailingClearMerged = mergeTrailingClear && appDrawCount >= 2u &&
		appIndices[appDrawCount - 1u] == clearDrawIndex;
	uint32_t appGroupStart[8];
	uint32_t appGroupCount = 0u;
	bool appGroupsContiguous = true;
	for (uint32_t i = 0; i < appDrawCount; i++)
	{
		const uint32_t drawIndex = appIndices[i];
		bool newGroup = i == 0u;
		if (!newGroup)
		{
			const DrawRecord &current = m_draws[drawIndex];
			const DrawRecord &previous = m_draws[appIndices[i - 1u]];
			// The group's MTE/ISP state comes from its first draw, so different
			// blend/viewport/scissor/depth/stencil snapshots must start a new group. Equal
			// draw-time state epochs prove those snapshots are identical (fast path); a
			// different epoch still falls back to the byte comparison so an applyState() call
			// with unchanged data does not split the group.
			const bool stateDiffers = (!stateEpochFast ||
				current.m_stateEpoch != previous.m_stateEpoch) &&
				backend::drawStateSnapshotsDiffer(
					current.m_desc.m_blendState, previous.m_desc.m_blendState,
					current.m_desc.m_viewportState, previous.m_desc.m_viewportState,
					current.m_desc.m_scissorState, previous.m_desc.m_scissorState,
					current.m_desc.m_depthState, previous.m_desc.m_depthState,
					current.m_desc.m_stencilState, previous.m_desc.m_stencilState,
					current.m_desc.m_polygonOffsetState, previous.m_desc.m_polygonOffsetState,
					current.m_queryState, previous.m_queryState);
			newGroup = current.m_program != previous.m_program ||
				stateDiffers ||
				backendPrimitiveClass(current.m_desc.m_mode, current.m_desc.m_pointSprite,
					current.m_desc.m_pointSpriteUv10, current.m_desc.m_polygonMode) !=
					backendPrimitiveClass(previous.m_desc.m_mode, previous.m_desc.m_pointSprite,
						previous.m_desc.m_pointSpriteUv10, previous.m_desc.m_polygonMode);
			if (!newGroup && current.m_attributeCount != previous.m_attributeCount)
			{
				newGroup = true;
			}
			for (uint32_t a = 0; a < current.m_attributeCount && !newGroup &&
				a < kg_maxVertexAttributes; a++)
			{
				newGroup =
					current.m_attributeRegisters[a] != previous.m_attributeRegisters[a] ||
					current.m_attributeSizes[a] != previous.m_attributeSizes[a] ||
					current.m_attributeTypes[a] != previous.m_attributeTypes[a] ||
					current.m_attributeNormalized[a] != previous.m_attributeNormalized[a] ||
					current.m_attributeStrides[a] != previous.m_attributeStrides[a] ||
					current.m_attributeOffsets[a] != previous.m_attributeOffsets[a];
			}
			// A group must be a contiguous run of draw records for the append path. A single
			// skipped clear draw may sit inside a preceding clear-program group on the same
			// framebuffer (the one-shot clear group then covers both clears); any other gap (or a
			// gap crossing framebuffers/programs) forces the non-one-shot path.
			bool contiguous = appIndices[i] == appIndices[i - 1u] + 1u;
			if (!contiguous && appIndices[i] == appIndices[i - 1u] + 2u &&
				clearDrawIndex == appIndices[i - 1u] + 1u)
			{
				const DrawRecord &clearDraw = m_draws[clearDrawIndex];
				const uint32_t prevStart = (appGroupCount > 0u && appGroupCount <= 8u) ?
					appGroupStart[appGroupCount - 1u] : appIndices[i - 1u];
				bool gapInClearGroup = true;
				for (uint32_t d = prevStart; d < appIndices[i]; d++)
				{
					if (m_draws[d].m_program != clearDraw.m_program ||
						m_draws[d].m_framebuffer != clearDraw.m_framebuffer)
					{
						gapInClearGroup = false;
						break;
					}
				}
				contiguous = gapInClearGroup;
			}
			appGroupsContiguous = appGroupsContiguous && contiguous;
		}
		if (newGroup)
		{
			if (appGroupCount < 8u)
			{
				appGroupStart[appGroupCount] = i;
			}
			appGroupCount++;
		}
	}
	if (appGroupCount > 8u)
	{
		appGroupCount = 8u;
		appGroupsContiguous = false;
	}
	// The one-shot gate is kg_maxDraws draw records (512), not kg_maxStatesPerKick (16): a
	// state group may contain many draws, and a trailing-clear merge adds one draw record
	// (e.g. the 16-pass textured benchmark becomes 17). The actual capacities are kg_maxDraws
	// primitives and at most 8 state groups (appGroupCount), so the full draw budget is
	// allowed. This also matters for correctness: the non-one-shot per-group path builds ONE
	// vertex PDS from the group's first draw and shares it across all primitives, which is
	// wrong when a group mixes VBOs/streams (glesgear's 3 gears / 280 strips); the one-shot
	// path stages a per-draw vertex-PDS copy patched with each draw's stream address.
	const uint32_t maxOneShotDraws = kg_maxDraws;
	const bool oneShot = appGroupCount >= 1u && appGroupsContiguous &&
		appDrawCount <= maxOneShotDraws;

	// Program-group split: only the non-one-shot path (and the debug log) consumes it.
	// The one-shot path works from the app-group run starts computed above, so glesgear-like
	// frames (clear + one program group) skip a second walk over all 280 draw records
	// comparing attribute layouts and state snapshots.
	if (!oneShot)
	{
		for (uint32_t i = 0; i < m_drawCount; i++)
		{
			// A program change starts a new group. Per-draw state groups inside the kick carry
			// each draw's own uniforms/textures, so the clear triangle can share a group with an
			// app draw that happens to use the same FFP program.
			bool layoutDiffers = false;
			if (i != 0u)
			{
				const DrawRecord &current = m_draws[i];
				const DrawRecord &previous = m_draws[i - 1u];
				layoutDiffers = current.m_attributeCount != previous.m_attributeCount;
				for (uint32_t a = 0; a < current.m_attributeCount && !layoutDiffers &&
					a < kg_maxVertexAttributes; a++)
				{
					layoutDiffers =
						current.m_attributeRegisters[a] != previous.m_attributeRegisters[a] ||
						current.m_attributeSizes[a] != previous.m_attributeSizes[a] ||
						current.m_attributeTypes[a] != previous.m_attributeTypes[a] ||
						current.m_attributeNormalized[a] != previous.m_attributeNormalized[a] ||
						current.m_attributeStrides[a] != previous.m_attributeStrides[a] ||
						current.m_attributeOffsets[a] != previous.m_attributeOffsets[a];
				}
			}
			// A group's ProgramLayer bundle is built from its first draw, so the vertex
			// attribute layout must match inside a group (the clear triangle and the app's
			// triangles use different position/colour stream layouts). The GL blend state is
			// baked into the fragment variant, so a blend change also starts a new group.
			const bool stateDiffers = (!stateEpochFast ||
				m_draws[i].m_stateEpoch != m_draws[i - 1u].m_stateEpoch) &&
				backend::drawStateSnapshotsDiffer(
					m_draws[i].m_desc.m_blendState, m_draws[i - 1u].m_desc.m_blendState,
					m_draws[i].m_desc.m_viewportState, m_draws[i - 1u].m_desc.m_viewportState,
					m_draws[i].m_desc.m_scissorState, m_draws[i - 1u].m_desc.m_scissorState,
					m_draws[i].m_desc.m_depthState, m_draws[i - 1u].m_desc.m_depthState,
					m_draws[i].m_desc.m_stencilState, m_draws[i - 1u].m_desc.m_stencilState,
					m_draws[i].m_desc.m_polygonOffsetState,
					m_draws[i - 1u].m_desc.m_polygonOffsetState,
					m_draws[i].m_queryState, m_draws[i - 1u].m_queryState);
			const bool newGroup = i == 0u ||
				m_draws[i].m_program != m_draws[i - 1u].m_program || layoutDiffers ||
				stateDiffers;
			if (newGroup)
			{
				if (groupCount < kMaxProgramGroups)
				{
					groupStart[groupCount] = i;
				}
				groupCount++;
			}
		}
		if (groupCount > kMaxProgramGroups)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: %u program groups exceed the %u-group table",
				groupCount, kMaxProgramGroups);
			groupCount = kMaxProgramGroups;
		}
	}
	else
	{
		// Diagnostic only: the one-shot path's app groups can be finer than program groups.
		groupCount = appGroupCount;
	}

	// Diagnostic (SgxlOptionsExt::kick_debug): dump the recorded draw list and kick plan so a
	// GPU fault can be matched to a specific framebuffer/program/depth state sequence.
	{
		static uint32_t s_kickDebugLogs = 0u;
		if (runtime::ext().kick_debug != 0 && s_kickDebugLogs < 8u)
		{
			s_kickDebugLogs++;
			SGXL_LOG_WARN("sgxl: KICKPLAN frame=%u draws=%u groups=%u appGroups=%u "
				"clearIdx=%u merged=%u clearMerged=%u oneShot=%u depthFrame=%u "
				"stencilFrame=%u",
				(unsigned)m_frameIndex, (unsigned)m_drawCount, (unsigned)groupCount,
				(unsigned)appGroupCount, (unsigned)clearDrawIndex,
				(unsigned)(mergedClear ? 1u : 0u), (unsigned)(trailingClearMerged ? 1u : 0u),
				(unsigned)(oneShot ? 1u : 0u), (unsigned)m_depthFrameEnabled,
				(unsigned)m_stencilFrameEnabled);
			for (uint32_t di = 0; di < m_drawCount && di < 16u; di++)
			{
				const DrawRecord &dr = m_draws[di];
				SGXL_LOG_WARN("sgxl: DRAW %u fb=%u prog=%u depth=%u/%u/%u stencil=%u "
					"poly=%u mode=0x%X count=%u vp=%u/%u",
					(unsigned)di, (unsigned)dr.m_framebuffer, (unsigned)dr.m_program,
					(unsigned)dr.m_desc.m_depthState[0],
					(unsigned)dr.m_desc.m_depthState[1],
					(unsigned)dr.m_desc.m_depthState[2],
					(unsigned)dr.m_desc.m_stencilState[0],
					(unsigned)dr.m_desc.m_polygonOffsetState[0],
					(unsigned)dr.m_desc.m_mode,
					(unsigned)dr.m_indexCount,
					(unsigned)(dr.m_desc.m_viewportState[3]),
					(unsigned)(dr.m_desc.m_viewportState[4]));
			}
		}
	}

	// End-frame overlap eligibility: a one-shot, single-kick frame whose app draws all carry
	// a <=512 B uniform snapshot. In that case the one-shot append re-patches the state-slot
	// address (state-job data word 0), every state's vertex/fragment uniform DMA and
	// constant-block words, and the UBO refs, so the provider's cached ProgramBundle can be
	// shared across frames and the frame assembled before waiting the previous GPU frame.
	// Query counters, live (>512 B) uniforms, separate clear kicks and deferred scenes wait
	// for the previous GPU frame before assembly.
	bool overlapEligible = m_pipelinePresent != 0u && finalKick && oneShot &&
		overlapSubmitEnabled() && m_defaultProviderReady != 0u &&
		m_defaultProvider != 0 && m_provider == 0 && m_frameKickCount == 0u &&
		m_deferredPending == 0u && m_frameSubmitted == 0u && appDrawCount != 0u &&
		(mergedClear || trailingClearMerged || clearDrawIndex == 0xFFFFFFFFu);
	if (overlapEligible)
	{
		for (uint32_t ai = 0u; ai < appDrawCount; ai++)
		{
			const DrawRecord &dr = m_draws[appIndices[ai]];
			if (dr.m_queryState[0] != query::kNoCounterIndex ||
				dr.m_uniformSize == 0u || dr.m_uniformSize > kg_maxDrawUniformBytes)
			{
				overlapEligible = false;
				break;
			}
		}
	}
	m_diagAppGroups = appGroupCount;
	m_diagOneShot = oneShot ? 1u : 0u;
	m_diagOverlapEligible = overlapEligible ? 1u : 0u;
	m_overlapFrame = overlapEligible ? 1u : 0u;
	if (!overlapEligible)
	{
		// Non-overlap contract: wait the previous frame and reclaim the provider heaps before
		// any submit-time staging is written. flushFrame() may already have prepared this frame.
		const sgxl::time::ProcessTimer prepareTimer;
		preparePipelineFrame();
		m_frameSubmitWaitUs += prepareTimer.getElapsedUs();
		if (m_pipelinePresent != 0u && m_frameKickCount >= 2u)
		{
			// Third or later kick of one frame would reuse the first kick's staging slot;
			// wait the in-flight kicks before writing it (the 2-kick case alternates slots).
			const sgxl::time::ProcessTimer waitTimer;
			(void)waitPipelineTokens();
			m_statsGpuWaitUs += waitTimer.getElapsedUs();
			m_frameSubmitWaitUs += waitTimer.getElapsedUs();
		}
	}
	// Staging-slot rotation: a single-kick frame uses its frame parity; a second kick in
	// the same frame uses the other copy (first kick's slot stays untouched while it runs).
	selectSubmitStagingSlot(m_pipelinePresent != 0u
		? ((m_frameStagingParity + m_frameKickCount) & 1u) : 0u);

	if (oneShot)
	{
		// A trailing clear must execute AFTER the app draws. When it is not merged into the
		// one-shot app kick (SgxlOptionsExt::clear_merge = 0 or hybrid mode), submit the app kick
		// first and the clear kick afterwards; a clear kick submitted first would run
		// clear-before-draw. Middle clears keep the clear-before-draw order.
		const bool deferClearKick = !mergedClear && !trailingClearMerged &&
			clearDrawIndex != 0xFFFFFFFFu && appDrawCount > 0u &&
			clearDrawIndex + 1u == m_drawCount;
		// The clear keeps its own complete scene (clear triangle kick) unless clear merging puts
		// it in the app kick as the first state group.
		if (!mergedClear && !trailingClearMerged && clearDrawIndex != 0xFFFFFFFFu &&
			!deferClearKick)
		{
			m_kickFirstDraw = clearDrawIndex;
			m_kickDrawCount = 1u;
			m_kickClearValid = 1u;
			m_frameSubmitted = 0u;
			if (!submitRecordedFrame(false))
			{
				SGXL_LOG_ERROR("sgxl::RenderBackend: clear kick submission failed");
				resetPendingFrameRecords();
				return;
			}
			m_driver->waitToken(m_driver->getLastKickToken());
			m_frameSubmitted = 0u;
		}
		// Then assemble ONE multi-state kick with every app program group.
		m_multiFrameActive = 1u;
		m_multiStateCount = 0u;
		m_multiPrimitiveCount = 0u;
		m_pdsStagingUsed = 0u;
		m_textureStagingUsed = 0u;
		m_stateSlotBase = m_driver->getNextMteStateSlot();
		zeroBytes(&m_multiSubmission, sizeof(m_multiSubmission));
		zeroBytes(m_multiStateDrawIndex, sizeof(m_multiStateDrawIndex));
		for (uint32_t i = 0; i < kick::kg_maxStatesPerKick; i++)
		{
			m_multiStateDrawIndex[i] = 0xFFFFFFFFu;
		}
		bool assembled = true;
		for (uint32_t g = 0; g < appGroupCount && assembled; g++)
		{
			const uint32_t first = appIndices[appGroupStart[g]];
			const uint32_t lastAppDraw = appIndices[appDrawCount - 1u];
			const uint32_t end = (g + 1u < appGroupCount) ?
				appIndices[appGroupStart[g + 1u]] : (lastAppDraw + 1u);
			m_kickFirstDraw = first;
			m_kickDrawCount = end - first;
			m_groupSlotIndex = g;
			// Single-kick model: the first group carries the solid clear-colour background
			// (gxm scene begin); later groups preserve the already-cleared surface with the
			// self-present BG (clearValid=0). With the hybrid model the separate clear kick
			// provides the background, so every app group uses the self-present BG.
			m_kickClearValid = (mergedClear && g == 0u) ? 1u : 0u;
			for (uint32_t unit = 0; unit < kg_maxTextureUnits; unit++)
			{
				m_textureUnitHandles[unit] = m_draws[first].m_textureHandles[unit];
			}
			m_frameSubmitted = 0u;
			if (!submitRecordedFrame(false))
			{
				assembled = false;
			}
		}
		m_multiFrameActive = 0u;
		bool oneShotSubmitted = false;
		if (assembled && m_multiStateCount != 0u)
		{
			m_multiSubmission.m_stateCount = m_multiStateCount;
			m_multiSubmission.m_states = m_multiStates;
			if (m_multiStateCount == 1u)
			{
				m_multiSubmission.m_state = &m_multiStates[0];
			}
			m_multiSubmission.m_primitiveCount = m_multiPrimitiveCount;
			m_multiSubmission.m_primitives = m_primitiveInputs;
			m_multiSubmission.m_completionRequested = 1u;
			// All app groups share this one kick: attach the visibility result buffer/count and
			// post-render SLC flush if any recorded draw of the logical frame carries query state
			// (the clear group is excluded).
			applyQueryKickFields(m_multiSubmission, 0u, m_drawCount);
#ifdef SGXL_OPTION_PROFILE
			const uint64_t profSubStart = sgxl::time::getProcessTimeUs();
#endif
			const bool submitOk = m_driver->submit(m_multiSubmission);
#ifdef SGXL_OPTION_PROFILE
			g_profDriverSubmitUs += sgxl::time::getProcessTimeUs() - profSubStart;
			g_profDriverSubmitCount++;
#endif
			static uint32_t s_hybridKickLogs = 0u;
			if (s_hybridKickLogs < 16u)
			{
				s_hybridKickLogs++;
				SGXL_LOG_INFO("sgxl: hybrid frame kick frame=%u states=%u draws=%u "
					"appGroups=%u submit=%u", m_frameIndex, m_multiStateCount,
					m_multiPrimitiveCount, appGroupCount, submitOk ? 1u : 0u);
			}
			if (submitOk)
			{
				oneShotSubmitted = true;
				m_frameSubmitted = 1u;
				if (m_depthClearedKickPending != 0u)
				{
					m_depthCleared = 0u;
					m_depthClearedFramebuffer = 0u;
					m_depthClearedFull = 1u;
					m_depthClearedKickPending = 0u;
				}
				if (m_stencilClearedKickPending != 0u)
				{
					m_stencilCleared = 0u;
					m_stencilClearedFramebuffer = 0u;
					m_stencilClearedFull = 1u;
					m_stencilClearedKickPending = 0u;
				}
				m_statsKicks++;
				m_statsDrawCalls += m_multiPrimitiveCount;
				m_statsCpuSubmitUs += submitTimer.getElapsedUs();
				m_submittedKicks++;
				m_frameKickCount++;
				const uint32_t token = m_driver->getLastKickToken();
				if (token != 0u && m_frameKickTokenCount < kg_maxFrameKickTokens)
				{
					m_frameKickTokens[m_frameKickTokenCount++] = token;
				}
				if (m_multiPrimitiveCount != 0u)
				{
					m_pdsStagingToken = token;
					m_dmaStagingToken = token;
				}
				m_fragmentTextureStateToken = token;
			}
			else
			{
				SGXL_LOG_ERROR("sgxl::RenderBackend: hybrid frame kick submission failed");
			}
		}
		bool clearKickSubmitted = false;
		if (deferClearKick)
		{
			// Wait the app kick before the clear kick stages into the same blocks; then submit the
			// trailing clear as its own complete kick so it runs last.
			if (oneShotSubmitted && m_driver->getLastKickToken() != 0u)
			{
				m_driver->waitToken(m_driver->getLastKickToken());
			}
			m_frameSubmitted = 0u;
			m_kickFirstDraw = clearDrawIndex;
			m_kickDrawCount = 1u;
			m_kickClearValid = 1u;
			m_groupSlotIndex = 0u;
			if (!submitRecordedFrame(true))
			{
				SGXL_LOG_ERROR("sgxl::RenderBackend: deferred trailing clear kick failed");
			}
			else
			{
				clearKickSubmitted = true;
			}
		}
		// submitRecordedFrame() returns before its usual m_frameIndex++ in the one-shot path;
		// advance once here so frame-numbered diagnostic paths run only on the first frame
		// (otherwise the index stays 0 and they re-run every frame). A trailing clear kick runs
		// through submitRecordedFrame(), which already advanced it.
		if (!clearKickSubmitted)
		{
			m_frameIndex++;
		}
		// Only a FINAL submission marks the logical frame as submitted. A mid-frame flush
		// (blit-through-texture, readback, FBO switch) submits the pending kick(s) and then
		// records more draws in the same frame; an unconditional m_frameSubmitted=1 would make
		// flushFrame()'s next submitPendingFrame() early-return and drop the blit quad.
		m_frameSubmitted = (finalKick && (oneShotSubmitted || clearKickSubmitted)) ? 1u : 0u;
		resetPendingFrameRecords();
		return;
	}

	// 2) Locate the clear program group (the FFP clear triangle drawn by Context::clear).
	uint32_t clearGroup = 0xFFFFFFFFu;
	if (m_hasClearDrawGroup != 0u)
	{
		for (uint32_t g = 0; g < groupCount; g++)
		{
			const uint32_t start = groupStart[g];
			const uint32_t end = (g + 1u < groupCount) ? groupStart[g + 1u] : m_drawCount;
			if (m_clearDrawIndex >= start && m_clearDrawIndex < end)
			{
				clearGroup = g;
				break;
			}
		}
	}

	// 3) Scene budget: the RT dataset can hold two complete scenes per logical frame.
	// Frames with more program groups than that are made to fit by replacing the colour
	// clear group with a CPU surface fill.
		bool useSoftwareClear = clearRequested && clearGroup == 0xFFFFFFFFu;
	if (clearGroup != 0xFFFFFFFFu && groupCount > 2u)
	{
		useSoftwareClear = true;
	}
	if (useSoftwareClear)
	{
		softwareClearBackBuffer();
	}

	uint32_t selected[2];
	uint32_t selectedCount = 0;
	uint32_t skippable = (useSoftwareClear && clearGroup != 0xFFFFFFFFu) ? 1u : 0u;
	const uint32_t wanted = groupCount - skippable;
	for (uint32_t g = 0; g < groupCount && selectedCount < wanted; g++)
	{
		if (useSoftwareClear && g == clearGroup)
		{
			continue;
		}
		if (selectedCount < 2u)
		{
			selected[selectedCount++] = g;
		}
	}
	if (wanted > selectedCount)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: frame %u has %u program groups; only the first "
			"%u complete scenes fit the render-target budget", m_frameIndex, groupCount,
			selectedCount);
	}
	SGXL_LOG_INFO("sgxl::RenderBackend: submitting frame %u: %u group(s), %u scene(s), "
		"softwareClear=%u clearGroup=%d", m_frameIndex, groupCount, selectedCount,
		useSoftwareClear ? 1u : 0u, (int32_t)clearGroup);

	// 4) Submit the first scene now. A second complete scene is submitted from present():
	// two Driver::submit calls back-to-back inside one frame submission fault the GPU,
	// while multi-kick frames submit their kicks at separate points in the app's frame
	// (clear during glClear, draws at endFrame/present).
	if (selectedCount > 0u)
	{
		const uint32_t g = selected[0];
		const uint32_t start = groupStart[g];
		const uint32_t end = (g + 1u < groupCount) ? groupStart[g + 1u] : m_drawCount;
		m_kickFirstDraw = start;
		m_kickDrawCount = end - start;
		// Multi-kick frames carry the solid clear-colour background object on EVERY kick of a
		// cleared frame: the self-present BG path (clearValid=0) GPU-faults. CPU-clear frames
		// need no BG clear.
		m_kickClearValid = (clearRequested && !useSoftwareClear) ? 1u : 0u;
		m_frameSubmitted = 0u;
		if (!submitRecordedFrame(finalKick && selectedCount == 1u))
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: scene 0 submission failed");
			m_frameSubmitted = 0u;
		}
	}
	if (selectedCount > 1u)
	{
		const uint32_t g = selected[1];
		m_deferredFirstDraw = groupStart[g];
		m_deferredDrawCount = ((g + 1u < groupCount) ? groupStart[g + 1u] : m_drawCount) -
			m_deferredFirstDraw;
		m_deferredClearValid = (clearRequested && !useSoftwareClear) ? 1u : 0u;
		m_deferredPending = 1u;
		m_frameSubmitted = 0u;
		SGXL_LOG_INFO("sgxl::RenderBackend: deferred second scene (%u draws) to present",
			m_deferredDrawCount);
		return; // keep the draw records until present() submits the deferred scene
	}
	// A mid-frame flush (flushFrame) only submits what was recorded so far: the frame is
	// NOT submitted yet, so later draws must be able to form the next kick. Only a final
	// submission (endFrame) marks the logical frame as submitted for present().
	m_frameSubmitted = (finalKick && selectedCount != 0u) ? 1u : 0u;
	resetPendingFrameRecords();
}

void RenderBackend::resetPendingFrameRecords()
{
	// No record clearing: RenderBackend::draw() explicitly initialises every DrawRecord field
	// a consumer can read (m_draws[] is only ever read in [0, m_drawCount)), so resetting the
	// used prefix here would be redundant writes.
	m_drawCount = 0;
	m_clearValid = 0;
	m_clearColourValid = 0;
	m_clearDrawIndex = 0;
	m_hasClearDrawGroup = 0;
	if (!(m_pipelinePresent != 0u && asyncMidFrameFlushEnabled()))
	{
		m_frameStagingUsed = 0;
	}
	// The render surface is a property of ONE kick, not of the whole frame: a mid-frame
	// flush (glClear is submitted as its own kick via IBackend::flushFrame) followed by
	// more draws with a different framebuffer binding must latch the new binding for the
	// next kick. Without this the first kick's surface (e.g. an FBO) would leak into the
	// following display-scene kick.
	m_frameSurfaceCaptured = 0u;
	m_deferredPending = 0;
	m_deferredFirstDraw = 0;
	m_deferredDrawCount = 0;
}

void RenderBackend::submitDeferredScene()
{
	if (m_deferredPending == 0u)
	{
		return;
	}
	m_deferredPending = 0u;
	// Wait the first scene before building the second one: its staged uniform/PDS/texture
	// blocks and driver state-data slots must not be rewritten while the GPU is reading them.
	if (m_driver->getLastKickToken() != 0u)
	{
		m_driver->waitToken(m_driver->getLastKickToken());
	}
	m_kickFirstDraw = m_deferredFirstDraw;
	m_kickDrawCount = m_deferredDrawCount;
	m_kickClearValid = m_deferredClearValid;
	m_frameSubmitted = 0u;
	if (!submitRecordedFrame(true))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: deferred scene submission failed");
	}
	m_frameSubmitted = 1u;
	resetPendingFrameRecords();
}

void RenderBackend::selectSubmitStagingSlot(uint32_t parity)
{
	uint32_t slot = parity & 1u;
	if (slot != 0u && m_uniformBufferSlots[1].m_valid == 0u)
	{
		slot = 0u;
	}
	m_submitStagingSlot = slot;
	m_uniformBuffer = m_uniformBufferSlots[slot];
	m_pdsStagingBlock = m_pdsStagingSlots[slot];
	m_dmaStagingBlock = m_dmaStagingSlots[slot];
	m_fragmentDmaStagingBlock = m_fragmentDmaStagingSlots[slot];
	m_fragmentTextureStateStaging = m_fragmentTextureStateSlots[slot];
}

GpuAddress RenderBackend::uniformFallbackAddress() const
{
	return m_uniformFallbackSlot.m_valid != 0u ? m_uniformFallbackSlot.m_gpu :
		m_uniformBuffer.m_gpu;
}

void RenderBackend::waitPipelinePreviousForFlip()
{
	if (m_pipelinePresent == 0u || m_driver == 0)
	{
		m_frameKickTokenStart = 0u;
		return;
	}
	// The pipelined Display flips the PREVIOUS frame's buffer inside Display::present();
	// its GPU work must be complete first. Tokens from the current frame (>= start) stay
	// queued so the frame just submitted can execute while the app records the next one.
	const uint32_t waitCount = m_frameKickTokenStart <= m_frameKickTokenCount
		? m_frameKickTokenStart : m_frameKickTokenCount;
	if (waitCount == 0u)
	{
		m_frameKickTokenStart = 0u;
		return;
	}
	const sgxl::time::ProcessTimer waitTimer;
	bool allSignaled = true;
	for (uint32_t i = 0u; i < waitCount; i++)
	{
		if (m_frameKickTokens[i] != 0u &&
			!m_driver->waitToken(m_frameKickTokens[i]))
		{
			allSignaled = false;
		}
	}
	if (!allSignaled)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: pipelined flip wait timed out");
	}
	const uint32_t remaining = m_frameKickTokenCount - waitCount;
	for (uint32_t i = 0u; i < remaining; i++)
	{
		m_frameKickTokens[i] = m_frameKickTokens[waitCount + i];
	}
	m_frameKickTokenCount = remaining;
	m_frameKickTokenStart = 0u;
	if (remaining == 0u)
	{
		m_pipelineHasPending = 0u;
	}
	m_statsGpuWaitUs += waitTimer.getElapsedUs();
}

void RenderBackend::waitParityKickTokens(uint32_t parity)
{
	if (parity >= 2u || m_driver == 0)
	{
		return;
	}
	const sgxl::time::ProcessTimer waitTimer;
	for (uint32_t i = 0u; i < m_parityKickTokenCount[parity]; i++)
	{
		if (m_parityKickTokens[parity][i] != 0u)
		{
			(void)m_driver->waitToken(m_parityKickTokens[parity][i]);
		}
	}
	m_parityKickTokenCount[parity] = 0u;
	m_statsGpuWaitUs += waitTimer.getElapsedUs();
}

bool RenderBackend::waitPipelineTokens()
{
	if (m_driver == 0)
	{
		m_frameKickTokenCount = 0u;
		m_frameKickTokenStart = 0u;
		m_parityKickTokenCount[0] = 0u;
		m_parityKickTokenCount[1] = 0u;
		m_pipelineHasPending = 0u;
		return false;
	}
	bool allSignaled = true;
	for (uint32_t i = 0u; i < m_frameKickTokenCount; i++)
	{
		if (m_frameKickTokens[i] != 0u &&
			!m_driver->waitToken(m_frameKickTokens[i]))
		{
			allSignaled = false;
		}
	}
	for (uint32_t p = 0u; p < 2u; p++)
	{
		for (uint32_t i = 0u; i < m_parityKickTokenCount[p]; i++)
		{
			if (m_parityKickTokens[p][i] != 0u &&
				!m_driver->waitToken(m_parityKickTokens[p][i]))
			{
				allSignaled = false;
			}
		}
		m_parityKickTokenCount[p] = 0u;
	}
	m_frameKickTokenCount = 0u;
	m_frameKickTokenStart = 0u;
	m_parityKickTokenCount[0] = 0u;
	m_parityKickTokenCount[1] = 0u;
	m_dmaStagingToken = 0u;
	m_fragmentDmaStagingToken = 0u;
	m_pdsStagingToken = 0u;
	m_fragmentTextureStateToken = 0u;
	m_pipelineHasPending = 0u;
	return allSignaled;
}

void RenderBackend::preparePipelineFrame()
{
	if (m_pipelinePresent == 0u || m_pipelineFramePrepared != 0u)
	{
		return;
	}
	// Wait the previous frame's kick tokens here (not in present()) so the app could record
	// this frame into the other staging half while the GPU executed the previous one. Once
	// the wait succeeds, the per-frame ProgramLayer heaps and every submit-time staging
	// block are safe to reclaim/overwrite.
	const sgxl::time::ProcessTimer waitTimer;
	const bool waited = waitPipelineTokens();
	m_statsGpuWaitUs += waitTimer.getElapsedUs();
	if (waited)
	{
		if (m_defaultProviderReady != 0u && m_defaultProvider != 0)
		{
			beginFrameDefaultProgramBundleProvider(m_defaultProvider);
		}
	}
	else
	{
		// Timeout: do not reclaim the heaps (the previous frame may still read them); the
		// frame's programs will be appended above the previous frame's programs instead of
		// overwriting them.
		SGXL_LOG_ERROR("sgxl::RenderBackend: pipelined frame wait timed out; per-frame "
			"program heaps are not reclaimed for this frame");
	}
	m_pipelineFramePrepared = 1u;
}

void RenderBackend::waitPipelineForResourceWrite()
{
	if (m_pipelinePresent == 0u || m_driver == 0)
	{
		return;
	}
	if (m_pipelineHasPending == 0u && m_frameKickTokenCount == 0u)
	{
		return;
	}
	const sgxl::time::ProcessTimer waitTimer;
	(void)waitPipelineTokens();
	m_statsGpuWaitUs += waitTimer.getElapsedUs();
}

void RenderBackend::retirePipelineAfterWait(bool flushDisplay)
{
	if (m_pipelinePresent == 0u)
	{
		return;
	}
	m_frameKickTokenCount = 0u;
	m_frameKickTokenStart = 0u;
	// driver.finish() has already waited and retired every in-flight kick token; drop the
	// per-parity (two-frames-back) token bookkeeping too. Leaving it set would make the next
	// beginFrame() wait on already-retired tokens after a glFinish/readback drain.
	m_parityKickTokenCount[0] = 0u;
	m_parityKickTokenCount[1] = 0u;
	m_dmaStagingToken = 0u;
	m_fragmentDmaStagingToken = 0u;
	m_pdsStagingToken = 0u;
	m_fragmentTextureStateToken = 0u;
	m_pipelineHasPending = 0u;
	if (flushDisplay && m_display != 0)
	{
		m_display->flushPendingPresent();
	}
}

void RenderBackend::endFrame()
{
	if (m_initialized == 0)
	{
		return;
	}
	// End-frame overlap: submitPendingFrame() decides whether this frame can assemble
	// against a cached ProgramBundle and 2-way rotated submit staging without waiting the
	// previous GPU frame (the wait then happens in present() before the flip, or inside
	// Driver::submit's state-slot wait). Non-overlap frames still wait/reclaim up front
	// inside submitPendingFrame().
	const sgxl::time::ProcessTimer endFrameTimer;
#ifdef SGXL_OPTION_PROFILE
	if (g_profBeginEndUs != 0u)
	{
		const uint64_t profRec = sgxl::time::getProcessTimeUs() - g_profBeginEndUs;
		g_profRecordUs += profRec;
		g_profRecordFrames++;
		g_profBeginEndUs = 0u;
		if (g_profArrN < 64u)
		{
			g_profRecArr[g_profArrN] = profRec;
		}
	}
	const uint64_t profEndStart = sgxl::time::getProcessTimeUs();
#endif
	submitPendingFrame(true);
#ifdef SGXL_OPTION_PROFILE
	{
		const uint64_t profEndNow = sgxl::time::getProcessTimeUs();
		if (g_profArrN < 64u)
		{
			g_profEndArr[g_profArrN] = profEndNow - profEndStart;
			g_profPresArr[g_profArrN] = 0u;
			g_profArrN++;
		}
	}
#endif
	const uint64_t endFrameUs = endFrameTimer.getElapsedUs();
	m_statsEndFrameUs += endFrameUs;
	m_statsSubmitWaitUs += m_frameSubmitWaitUs;
	if (overlapDebugEnabled())
	{
		overlapDebugLog("frame=%u draws=%u groups=%u oneShot=%u eligible=%u overlap=%u "
			"endUs=%llu waitUs=%llu kicks=%u tokens=%u start=%u prepared=%u",
			m_frameCount, m_diagDraws, m_diagAppGroups, m_diagOneShot,
			m_diagOverlapEligible, m_overlapFrame, (unsigned long long)endFrameUs,
			(unsigned long long)m_frameSubmitWaitUs, m_frameKickCount,
			m_frameKickTokenCount, m_frameKickTokenStart, m_pipelineFramePrepared);
	}
}

void RenderBackend::flushFrame()
{
	if (m_initialized == 0)
	{
		return;
	}
	// A mid-frame flush is this frame's first submit when no endFrame ran yet: prepare the
	// pipeline exactly once per frame (previous frame waited, provider heaps reclaimed).
	preparePipelineFrame();
	submitPendingFrame(false);
	// A mid-frame flush must submit every recorded draw, including a second complete scene
	// deferred by the two-scene budget. Without this the deferred scene only runs at present(),
	// after the caller may have read the target or deleted the FBO it renders into, and draws
	// recorded after the flush could be discarded when the deferred scene reset the pending
	// records. SgxlOptionsExt::flush_deferred = 0 disables it.
	if (runtime::ext().flush_deferred != 0 && m_deferredPending != 0u)
	{
		static uint32_t s_flushDeferredLogs = 0u;
		if (s_flushDeferredLogs < 8u)
		{
			s_flushDeferredLogs++;
			SGXL_LOG_WARN("sgxl: flushFrame submitting deferred scene (draws=%u)",
				(unsigned)m_deferredDrawCount);
		}
		submitDeferredScene();
	}
	// A mid-frame flush (framebuffer change) is followed by more draws that reuse the frame
	// staging block, uniform/PDS/texture staging and driver state slots from offset 0. Wait the
	// flushed kick(s) before returning so the GPU is no longer reading those blocks (the one-shot
	// path below deliberately skips the per-block staging token waits). PVR/GXM avoid this by
	// keeping state in ring buffers and waiting on the ring read offset before reuse.
	if (!(m_pipelinePresent != 0u && asyncMidFrameFlushEnabled()) &&
		m_driver != 0 && m_driver->getLastKickToken() != 0u)
	{
		// Account for this wait in gpu_wait_us: blit_framebuffer's two mid-frame flushes
		// block here and must show up in the stats split.
		const sgxl::time::ProcessTimer flushWaitTimer;
		m_driver->waitToken(m_driver->getLastKickToken());
		m_statsGpuWaitUs += flushWaitTimer.getElapsedUs();
	}
}

bool RenderBackend::buildFrameSubmission(const FrameProgramBundle &bundle,
	kick::Submission &submission)
{
	// Render surface for THIS kick: derived from the draw records' framebuffer snapshot
	// (the first draw of the kick). The live binding cannot be used here because the
	// clear is submitted as its own kick by a mid-frame flush, after which later draws may
	// have changed the binding.
	uint32_t kickFramebuffer = m_boundFramebuffer;
	if (m_kickDrawCount != 0u && m_kickFirstDraw < kg_maxDraws)
	{
		kickFramebuffer = m_draws[m_kickFirstDraw].m_framebuffer;
	}
	{
		m_frameSurfaceCaptured = 1u;
		m_frameSurfaceIsFramebuffer = 0u;
		m_frameSurfaceAddress = 0u;
		m_frameSurfaceWidth = 0u;
		m_frameSurfaceHeight = 0u;
		m_frameSurfacePitch = 0u;
		m_frameSurfaceColorFormat = 0u;
		m_frameSurfaceMsaaMode = m_msaaMode;
		m_frameDepthValid = 0u;
		m_frameDepthAddress = 0u;
		m_frameDepthZlsControl = 0u;
		if (kickFramebuffer != 0u)
		{
			for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
			{
				const FramebufferRecord &fb = m_framebuffers[i];
				if (fb.m_state != 0 && fb.m_handle == kickFramebuffer &&
					fb.m_surfaceValid != 0u)
				{
					m_frameSurfaceIsFramebuffer = 1u;
					m_frameSurfaceAddress = fb.m_surfaceAddress;
					m_frameSurfaceWidth = fb.m_surfaceWidth;
					m_frameSurfaceHeight = fb.m_surfaceHeight;
					m_frameSurfacePitch = fb.m_surfaceStridePixels;
					m_frameSurfaceColorFormat = fb.m_surfaceColorFormat;
					m_frameSurfaceMsaaMode = fb.m_msaaMode;
					if (fb.m_depthValid != 0u)
					{
						m_frameDepthValid = 1u;
						m_frameDepthAddress = fb.m_depthGpu;
						m_frameDepthZlsControl = fb.m_depthZlsControl;
					}
					break;
				}
			}
		}
	}
	// MTE/ISP state-binding step (own state writer + A5E331FA program).
	zeroBytes(&m_stateJobInput, sizeof(m_stateJobInput));
	m_stateJobInput.m_pdsProgramDeviceAddress = bundle.m_stateJobProgramAddress;
	m_stateJobInput.m_pdsProgramDataSize = bundle.m_stateJobProgramDataSize;
	m_stateJobInput.m_stateWordCount = bundle.m_stateDataWordCount;
	m_stateJobInput.m_stateWords = bundle.m_stateDataWords;

	m_stateJobInput.m_usePipe = bundle.m_stateJobUsePipe;
	m_stateJobInput.m_partitions = bundle.m_stateJobPartitions != 0 ?
		bundle.m_stateJobPartitions : 1u;

	// One-shot frame assembly (m_multiFrameActive != 0): appendGroupToMultiSubmission() fills
	// the primitive records itself (one state group per draw, per-draw patched vertex PDS) and
	// globalSubmission's primitive array is overwritten before submit; skip the 22.5 KiB
	// table clear + per-draw fill for the first group in that mode.
	if (m_multiFrameActive == 0u)
	{
		zeroBytes(m_primitiveInputs, sizeof(m_primitiveInputs));
		for (uint32_t i = 0; i < m_kickDrawCount && i < kg_maxDraws; i++)
		{
			const DrawRecord &draw = m_draws[m_kickFirstDraw + i];
			if (draw.m_state == 0)
			{
				continue;
			}
			kick::PrimitiveInput &primitive = m_primitiveInputs[i];
			primitive.m_indexDataDeviceAddress = draw.m_indexDeviceAddress;
			primitive.m_indexCount = draw.m_indexCount;
			primitive.m_indexSize16Bit = draw.m_indexSize16Bit;
			primitive.m_vertexPdsProgramDeviceAddress = bundle.m_vertexPdsAddress;
			primitive.m_vertexPdsProgramDataSize = bundle.m_vertexPdsDataSize;
			primitive.m_vertexShaderPasInBytes = bundle.m_vertexAttributeBytes;
			primitive.m_vertexDmsMaxInputInstances = bundle.m_vertexDmsMaxInputInstances;
			primitive.m_vertexDmsMaxVerticesPerPartition =
				bundle.m_vertexDmsMaxVerticesPerPartition;
			primitive.m_vertexDmsWord = bundle.m_vertexDmsWord;
			primitive.m_primitiveType = backendPrimitiveType(draw.m_desc.m_mode);
		}
	}

	zeroBytes(&submission, sizeof(submission));
	submission.m_state = &m_stateJobInput;
	submission.m_primitives = m_primitiveInputs;
	submission.m_primitiveCount = m_kickDrawCount;
	submission.m_terminate = 1;
	submission.m_terminatePdsProgramDeviceAddress = bundle.m_terminatePdsProgramAddress;
	submission.m_terminatePdsProgramDataSize = bundle.m_terminatePdsDataSize;
	submission.m_rtDataSetHandle = m_renderTargetHandle;
	submission.m_renderSyncIndex = (m_display != 0) ? m_display->getBackBufferIndex() : 0u;
	submission.m_width = m_width;
	submission.m_height = m_height;
	if (m_frameSurfaceIsFramebuffer != 0u &&
		m_frameSurfaceWidth != 0u && m_frameSurfaceHeight != 0u &&
		m_frameSurfacePitch >= m_frameSurfaceWidth &&
		ensureFboRenderTarget(m_frameSurfaceWidth, m_frameSurfaceHeight,
			m_frameSurfacePitch, m_frameSurfaceMsaaMode))
	{
		// The kick renders into an off-screen framebuffer: the display dataset cannot
		// describe that surface (tiling/dimensions), so use the FBO's own dataset.
		m_fboRenderTarget.setGpuAddress(m_frameSurfaceAddress);
		submission.m_rtDataSetHandle = m_fboRenderTargetHandle;
		submission.m_width = m_frameSurfaceWidth;
		submission.m_height = m_frameSurfaceHeight;
	}
	submission.m_colourEnabled = 1;
	// Depth stays disabled until the front end/clear path sets m_depthFrameEnabled; the
	// fields are still populated so a kick can enable depth without touching the driver.
	const bool kickIsFramebuffer = m_frameSurfaceIsFramebuffer != 0u;
	const bool kickFboHasDepth = kickIsFramebuffer && m_frameDepthValid != 0u;
	const bool kickFboNoDepth = kickIsFramebuffer && m_frameDepthValid == 0u;
	submission.m_depthEnabled = m_depthFrameEnabled;
	if (kickFboNoDepth)
	{
		// GL semantics: an FBO without a depth attachment has no depth buffer, so depth test
		// always passes and depth writes do nothing. Never attach the display-sized depth
		// surface to an FBO kick (mismatched dimensions/extent; this also avoids corrupting
		// the display depth buffer from off-screen rendering).
		submission.m_depthEnabled = 0u;
	}
	// Depth surface selection: an off-screen framebuffer with a depth attachment renders depth
	// into its own S8D24 surface; the default framebuffer uses the display-sized depth surface.
	uint32_t depthSurfaceAddress = 0u;
	uint32_t depthZlsSurfaceBits = 0u;
	if (submission.m_depthEnabled != 0u)
	{
		if (kickFboHasDepth)
		{
			depthSurfaceAddress = m_frameDepthAddress;
			depthZlsSurfaceBits = m_frameDepthZlsControl;
		}
		else
		{
			depthSurfaceAddress = m_depthSurfaceAddress;
			depthZlsSurfaceBits = m_depthZlsControl;
		}
	}
	submission.m_depthSurfaceAddress = depthSurfaceAddress;
	// ZLS control: surface bits (TILED|EXTERNALZ|S8D24|extent) plus the external-depth
	// load/store/force bits from the PVR reference recipe (SGX543 ZLSCTL layout: FORCEZLOAD
	// bit1, FORCEZSTORE bit2, ZLOADEN bit14, ZSTOREEN bit18). The S8D24 format word already
	// carries ZLOADEN|ZSTOREEN; the FORCE bits force every tile to load/store. Real libgxm
	// never sets the force bits, so SgxlOptionsExt::zls_mode selects the load/store policy
	// (modes in readPerfZlsMode()); the default automatic mode is described below.
	const uint32_t kZlsForceStore = 0x00000004u;
	const uint32_t kZlsZStoreEnable = 0x00040000u;
	const uint32_t kZlsForceLoad = 0x00000002u;
	const uint32_t kZlsZLoadEnable = 0x00004000u;
	const uint32_t zlsMode = readPerfZlsMode();
	// Skip the ZLS load only when THIS kick both clears depth on THIS surface and covers the
	// whole surface. Any later kick in the same frame (mid-frame flush/deferred scene) or a
	// clear on another surface (display vs FBO) must load the depth written earlier.
	// A standalone depth-only clear (glClear(GL_DEPTH_BUFFER_BIT)) has no colour clear
	// group, so m_kickClearValid is 0; the full-screen depth clear triangle still writes
	// every depth tile in this kick, so it can skip the ZLS load and (after a previous
	// full-cleared kick) the force-store exactly like a merged colour+depth clear.
	const bool depthClearedInThisKick = m_depthCleared != 0u &&
		m_depthClearedFramebuffer == kickFramebuffer && m_depthClearedFull != 0u &&
		(m_kickClearValid != 0u || m_depthCleared != 0u);
	// Automatic lazy-ZLS policy (mode 4, default): a display kick that fully clears depth to
	// the background value (1.0) is skipped for force-store only when the previous display
	// depth kick also fully cleared to 1.0. The background object re-initialises every tile's
	// depth to 1.0, so the cleared state is reproduced without reading memory; an earlier
	// force-store left 1.0 in memory for any later frame that needs to load depth. Any other
	// pattern (partial clear, clear value != 1.0, FBO depth, stencil, depth readback/alias)
	// force-stores. Explicit SgxlOptionsExt::zls_mode modes 0..3 select the fixed force-bit policies.
	const bool autoZls = zlsMode == 4u;
	const bool depthClearIsOne = m_depthClearValue >= 0.999999f;
	const bool autoLazyStore = autoZls && !kickIsFramebuffer &&
		m_stencilFrameEnabled == 0u && m_depthStoreRequired == 0u &&
		depthClearedInThisKick && depthClearIsOne && m_prevDepthFullClearOne != 0u;
	uint32_t zlsControl = depthZlsSurfaceBits | kZlsZStoreEnable;
	const bool skipForceStore = autoZls ? autoLazyStore : ((zlsMode & 1u) != 0u);
	const bool skipForceLoad = autoZls ? false : ((zlsMode & 2u) != 0u);
	if (!skipForceStore)
	{
		zlsControl |= kZlsForceStore;
	}
	if (!depthClearedInThisKick)
	{
		zlsControl |= kZlsZLoadEnable;
		if (!skipForceLoad)
		{
			zlsControl |= kZlsForceLoad;
		}
	}
	else
	{
		m_depthClearedKickPending = 1u;
	}
	if (!kickIsFramebuffer && submission.m_depthEnabled != 0u)
	{
		m_prevDepthFullClearOne =
			(depthClearedInThisKick && depthClearIsOne) ? 1u : 0u;
	}
	submission.m_depthZlsControl = zlsControl;
	submission.m_depthBackgroundValue = 0x3F800000u; // 1.0f clear depth (float bits)
	// Real VitaGL initialises its depth surface backgroundControl to 0x200 (background mask
	// initial value 0); libgxm/sgxl use 0x300 (mask initial value 1). The real-VitaGL 0x200
	// path would additionally require the clear/draw state to write the mask plane to 1;
	// keep 0x300 (with 0x200 the mask test discards clear/draw geometry).
	submission.m_depthBackgroundControl = 0x00000300u;
	// Packed S8D24 display depth carries stencil in the high byte; no separate stencil
	// plane is attached (STENCILBUFFER is only used for explicit stencil work).
	submission.m_stencilEnabled = m_stencilFrameEnabled != 0u ? 1u : 0u;
	if (submission.m_stencilEnabled != 0u)
	{
		// Separate external S8 stencil plane: force-store it every kick; force-load unless THIS
		// kick clears the stencil on THIS surface and covers the whole target (mirrors the depth
		// per-kick ZLS tracking; a later same-frame kick or a different surface must load).
		const bool stencilClearedInThisKick = m_stencilCleared != 0u &&
			m_stencilClearedFramebuffer == kickFramebuffer && m_stencilClearedFull != 0u &&
			m_kickClearValid != 0u;
		submission.m_stencilSurfaceAddress = m_depthStencilAddress; // 0 for packed S8D24
		submission.m_stencilZlsBits = m_stencilZlsBits;
		if (submission.m_stencilSurfaceAddress != 0u)
		{
			submission.m_stencilZlsBits |= kZlsForceStore;
			if (!stencilClearedInThisKick)
			{
				submission.m_stencilZlsBits |= kZlsForceLoad;
			}
		}
		// ui32ISPBGObj = stencil[7:0] | mask<<8 | bgtag<<9. The GL clear stencil value rides in
		// bits [7:0]; it initialises stencil tiles only on the kick that performs the clear.
		submission.m_stencilBackgroundControl = 0x00000300u |
			(stencilClearedInThisKick ? (m_clearStencilValue & 0xFFu) : 0u);
		if (stencilClearedInThisKick)
		{
			m_stencilClearedKickPending = 1u;
		}
	}
	// Every sgxl kick is a self-contained complete render (own state job, own terminate),
	// so EVERY kick takes the kernel new-render-details path: FIRSTTAPROD on every kick,
	// not just the first of the session; TERMINATE (scene end) likewise on every kick.
	// Two or more kicks into the same display RT dataset are valid: the dataset is
	// created with numRTData=2/maxQueuedRenders=3 and the kernel advances RT-data
	// selection per kick; each kick is its own terminated scene (scene flags 0).
	submission.m_firstKick = 1u;
	submission.m_dirtyProgramMemory = 1;
	// ProgramLayer writes USSE microcode/PDS images into the code heaps on variant
	// creation; the USSE caches must be flushed on the kick that first uses them
	// (the PVR reference job always carries FLUSHUSECACHE; without it the GPU faults).
	submission.m_dirtyUsseHeap = 1u;
	// Optional SGX_KICKTA_FLAGS_POST_RENDER_SLC_FLUSH on every kick (diagnostic).
	submission.m_postRenderSlcFlush = runtime::ext().slc_flush != 0 ? 1u : 0u;
	// Optional extra kick flags OR'ed into every kick (diagnostic).
	submission.m_extraKickFlags = (uint32_t)runtime::ext().extra_kick_flags;
	// VDM vertex-state object: binds the staged uniform-DMA block (DATASIZE total>>4=2,
	// USEATTRIBUTESIZE from FrameKickBundle.m_vertexStateJob.m_useAttributeWords).
	submission.m_vertexStateDmaEnabled = 0;
	submission.m_vertexStateDmaProgramDeviceAddress = 0;
	submission.m_vertexStateDmaDataSize = 0;
	submission.m_vertexStateDmaUseAttributeWords = 0;
	submission.m_edmPixelPdsAddress = bundle.m_edmPixelPdsAddress;
	submission.m_edmPixelPdsDataSize = bundle.m_edmPixelPdsDataSize;
	submission.m_edmPixelPdsInfo = bundle.m_edmPixelPdsInfo;
	submission.m_doublePixelPartitions = bundle.m_doublePixelPartitions;
	for (uint32_t i = 0; i < 3; i++)
	{
		submission.m_specObject[i] = bundle.m_specObject[i];
		submission.m_backgroundPdsState[i] = bundle.m_backgroundPdsState[i];
	}
	submission.m_specObjectFromBackgroundBuilder = 1;
	submission.m_backgroundBundle = bundle.m_backgroundBundle;
	submission.m_frameIndex = m_frameIndex;
	submission.m_vertexStateDmaEnabled = bundle.m_vertexStateDmaEnabled;
	submission.m_vertexStateDmaProgramDeviceAddress = bundle.m_vertexStateDmaAddress;
	submission.m_vertexStateDmaDataSize = bundle.m_vertexStateDmaDataSize;
	submission.m_vertexStateDmaUseAttributeWords =
		bundle.m_vertexStateDmaUseAttributeWords;
	submission.m_completionRequested = 1;
	// Diagnostic (SgxlOptionsExt::kick_debug): full kick-level fields for comparing two kicks
	// (e.g. FFP against a shader kick) on the same FBO/depth setup.
	{
		static uint32_t s_kickDetailLogs = 0u;
		if (runtime::ext().kick_debug != 0 && s_kickDetailLogs < 12u)
		{
			s_kickDetailLogs++;
			SGXL_LOG_WARN("sgxl: KICKDETAIL fb=%u %ux%u rt=0x%X depthEn=%u depthAddr=0x%08X "
				"zls=0x%08X dblPart=%u flags=0x%X edm=%08X/%u/%08X vpds=%08X/%u/%u "
				"statePds=%08X/%u vtxDma=%u fragSamples=%u bg=%u fragCode=%08X/%08X "
				"bundleFlags=0x%X draws=%u first=%u",
				(unsigned)m_frameSurfaceIsFramebuffer, (unsigned)submission.m_width,
				(unsigned)submission.m_height, (unsigned)submission.m_rtDataSetHandle,
				(unsigned)submission.m_depthEnabled,
				(unsigned)submission.m_depthSurfaceAddress,
				(unsigned)submission.m_depthZlsControl,
				(unsigned)submission.m_doublePixelPartitions,
				(unsigned)submission.m_extraKickFlags,
				(unsigned)submission.m_edmPixelPdsAddress,
				(unsigned)submission.m_edmPixelPdsDataSize,
				(unsigned)submission.m_edmPixelPdsInfo,
				(unsigned)bundle.m_vertexPdsAddress,
				(unsigned)bundle.m_vertexPdsDataSize,
				(unsigned)bundle.m_vertexAttributeBytes,
				(unsigned)bundle.m_stateJobProgramAddress,
				(unsigned)bundle.m_stateJobProgramDataSize,
				(unsigned)submission.m_vertexStateDmaEnabled,
				(unsigned)bundle.m_fragmentSamplerCount,
				(unsigned)(submission.m_backgroundBundle != 0 ? 1u : 0u),
				(unsigned)bundle.m_fragmentCodeAddress,
				(unsigned)bundle.m_fragmentTaskControl,
				(unsigned)bundle.m_flags, (unsigned)m_kickDrawCount,
				(unsigned)m_kickFirstDraw);
		}
	}
	return true;
}

#ifdef SGXL_OPTION_VGL_COMPAT
void RenderBackend::setDisplayCallback(void (*callback)(void *framebuffer))
{
	if (m_display != 0)
	{
		m_display->setDisplayCallback(callback);
	}
}
#endif

bool RenderBackend::present()
{
	SGXL_LOG_DEBUG("sgxl::RenderBackend: present enter");
	if (m_initialized == 0 || m_driver == 0)
	{
		return false;
	}
	const sgxl::time::ProcessTimer presentTimer;
	uint64_t flipWaitUs = 0u;
	const bool heavyFrame = (m_frameKickCount > 1u || m_frameUsedFramebuffer != 0u);
	if (heavyFrame && m_pipelinePresent != 0u && m_display != 0 &&
		m_display->isAsyncQueue() && heavyDeferredFlipEnabled())
	{
		m_display->disableAsyncQueue();
		SGXL_LOG_INFO("sgxl::RenderBackend: heavy frame (kicks=%u fbo=%u) switched to deferred "
			"flip", (unsigned)m_frameKickCount, (unsigned)m_frameUsedFramebuffer);
	}
	if (m_pipelinePresent != 0u)
	{
		if (m_deferredPending != 0u)
		{
			// Deferred second scene: wait the frame's first kick (and any earlier frames)
			// before building it; deferred frames are not overlapped.
			preparePipelineFrame();
		}
		else if (m_display == 0 || !m_display->isAsyncQueue())
		{
			// Main-thread deferred flip: Display::present() completes the previous frame's queued
			// flip right after this call, so the PREVIOUS frame's GPU work must be done; the current
			// frame's kicks stay queued for the next flip.
			const sgxl::time::ProcessTimer flipTimer;
			waitPipelinePreviousForFlip();
			flipWaitUs = flipTimer.getElapsedUs();
		}
		else
		{
			// Async display queue: the display thread waits the queued buffer's GPU sync
			// and flips it; main only waits the staging half two frames back in beginFrame.
		}
	}
	// A second complete scene deferred by submitPendingFrame() is submitted here, at the
	// app's frame boundary (separate from endFrame's submission, the supported pattern).
	submitDeferredScene();
	if (m_pipelinePresent != 0u && m_display != 0 && m_display->isAsyncQueue() &&
		(m_frameKickCount > 1u || m_frameUsedFramebuffer != 0u))
	{
		// Multi-kick / off-screen-FBO frames exceed the 2-deep single-kick resource contract
		// (2 MTE state slots, per-buffer RT data). Wait all GPU work before queueing these
		// frames so only one such frame's kicks are in flight; single-kick display-only
		// frames keep the full async depth-2 pipeline. Waiting only the previous parity is not
		// sufficient for an FBO+blit frame pair, so this path waits all work.
		(void)waitPipelineTokens();
	}
	if (m_pipelinePresent != 0u)
	{
		// Pipelined present: do NOT wait this frame's kicks here. The next present() waits
		// them before flipping their buffer (waitPipelinePreviousForFlip), and a cache-miss
		// assembly waits them via preparePipelineFrame(). Display::present() completes the
		// previous frame's flip and queues this frame's buffer. This overlaps the app's CPU
		// recording + end-frame assembly of frame N+1 with the GPU execution of frame N
		// (real VitaGL's display queue does the same; the flip is one frame behind).
		m_pipelineHasPending = (m_frameKickCount != 0u) ? 1u : 0u;
		if (m_display != 0 && m_display->isAsyncQueue())
		{
			// Tokens are kept per staging parity for the beginFrame two-back wait; the
			// cumulative present list is not used on this path.
			m_frameKickTokenCount = 0u;
			m_frameKickTokenStart = 0u;
		}
		m_statsPresents++;
		if (overlapDebugEnabled())
		{
			overlapDebugLog("present frame=%u waitUs=%llu tokens=%u start=%u",
				m_frameCount, (unsigned long long)flipWaitUs, m_frameKickTokenCount,
				m_frameKickTokenStart);
		}
		m_frameCount++;
		m_statsPresentUs += presentTimer.getElapsedUs();
#ifdef SGXL_OPTION_PROFILE
		if (g_profArrN > 0u && g_profPresArr[g_profArrN - 1u] == 0u)
		{
			g_profPresArr[g_profArrN - 1u] = presentTimer.getElapsedUs();
		}
#endif
		SGXL_LOG_DEBUG("sgxl::RenderBackend: present queued frame (pipeline, %u kick token(s), "
			"%u previous waited)", m_frameKickTokenCount, m_frameKickTokenStart);
		return true;
	}
	// Present path waits the logical frame's outstanding kicks exactly once before the
	// flip (then Driver::finish clears its in-flight table; staging blocks are free).
	const sgxl::time::ProcessTimer waitTimer;
	const bool finished = m_driver->finish();
	m_statsGpuWaitUs += waitTimer.getElapsedUs();
	m_statsPresents++;
	if (!finished)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: present frame completion timeout");
	}
	else if (m_drawCount == 0u && m_deferredPending == 0u)
	{
		// Every kick submitted for this frame has completed and no pending draw still needs
		// the GPU: query counters are no longer being written by in-flight work.
		clearQueryOutstanding();
	}
	SGXL_LOG_DEBUG("sgxl::RenderBackend: present waited %u frame kick tokens",
		m_frameKickTokenCount);
	m_frameKickTokenCount = 0u;
	m_frameKickTokenStart = 0u;
	m_dmaStagingToken = 0u;
	m_fragmentDmaStagingToken = 0u;
	m_pdsStagingToken = 0u;
	m_fragmentTextureStateToken = 0u;
	m_frameCount++;
	m_statsPresentUs += presentTimer.getElapsedUs();
	return finished;
}

void RenderBackend::getMemoryStats(MemoryStatsPOD *outStats)
{
	if (outStats == 0)
	{
		return;
	}
	memset(outStats, 0, sizeof(*outStats));
	if (m_driver == 0)
	{
		return;
	}
	if (m_textureHeapHandle != 0u)
	{
		m_driver->getGpuHeapStats(m_textureHeapHandle, &outStats->m_textureHeapTotal,
			&outStats->m_textureHeapFree);
	}
	for (uint32_t type = 0; type < 4u; type++)
	{
		outStats->m_memblockBytes[type] = m_driver->getMemblockTypeBytes(type);
	}
}

void RenderBackend::getFrameStats(FrameStatsPOD *outStats)
{
	if (outStats == 0)
	{
		return;
	}
	outStats->m_frameCount = m_frameCount;
	outStats->m_drawCalls = m_statsDrawCalls;
	outStats->m_kicks = m_statsKicks;
	outStats->m_presents = m_statsPresents;
	outStats->m_cpuSubmitUs = m_statsCpuSubmitUs;
	outStats->m_gpuWaitUs = m_statsGpuWaitUs;
	outStats->m_bundleUs = m_statsBundleUs;
	outStats->m_beginFrameUs = m_statsBeginFrameUs;
	outStats->m_endFrameUs = m_statsEndFrameUs;
	outStats->m_presentUs = m_statsPresentUs;
	outStats->m_submitWaitUs = m_statsSubmitWaitUs;
	outStats->m_queueWaitUs = (m_display != 0) ? m_display->takeQueueWaitUs() : 0u;
	outStats->m_displayBusyUs = (m_display != 0) ? m_display->takeQueueBusyUs() : 0u;
	m_statsDrawCalls = 0u;
	m_statsKicks = 0u;
	m_statsPresents = 0u;
#ifdef SGXL_OPTION_PROFILE
	{
		const uint64_t frames = (g_profRecordFrames != 0u) ? g_profRecordFrames : 1u;
		{
			const uint32_t rows = (g_profArrN < 32u) ? g_profArrN : 32u;
			for (uint32_t i = 0u; i < rows; i++)
			{
				printf("SGXL_PROF_ROW i=%u rec=%llu end=%llu pres=%llu\n", (unsigned)i,
					(unsigned long long)g_profRecArr[i],
					(unsigned long long)g_profEndArr[i],
					(unsigned long long)g_profPresArr[i]);
			}
		}
		printf("SGXL_PROF_CLIENTCOPY calls=%llu bytes=%llu us=%llu\n",
			(unsigned long long)g_profClientCopyCalls,
			(unsigned long long)g_profClientCopyBytes,
			(unsigned long long)g_profClientCopyUs);
		fflush(stdout);
		printf("SGXL_PROF_FRAME frames=%llu recordAvg=%llu endAvg=%llu cpuAvg=%llu "
			"presentAvg=%llu gpuWaitAvg=%llu buildSubAvg=%llu appendAvg=%llu "
			"driverSubAvg=%llu oneShotGroups=%llu gpuSerialAvg=%llu gpuFrames=%llu\n",
			(unsigned long long)g_profRecordFrames,
			(unsigned long long)(g_profRecordUs / frames),
			(unsigned long long)(outStats->m_endFrameUs / (outStats->m_presents ? outStats->m_presents : 1u)),
			(unsigned long long)(outStats->m_cpuSubmitUs / (outStats->m_presents ? outStats->m_presents : 1u)),
			(unsigned long long)(outStats->m_presentUs / (outStats->m_presents ? outStats->m_presents : 1u)),
			(unsigned long long)(outStats->m_gpuWaitUs / (outStats->m_presents ? outStats->m_presents : 1u)),
			(unsigned long long)(g_profBuildSubUs / (g_profOneShotGroups ? g_profOneShotGroups : 1u)),
			(unsigned long long)(g_profAppendUs / (g_profOneShotGroups ? g_profOneShotGroups : 1u)),
			(unsigned long long)(g_profDriverSubmitUs / (g_profDriverSubmitCount ? g_profDriverSubmitCount : 1u)),
			(unsigned long long)g_profOneShotGroups,
			(unsigned long long)(g_profGpuWaitUs / (g_profGpuFrames ? g_profGpuFrames : 1u)),
			(unsigned long long)g_profGpuFrames);
		fflush(stdout);
	}
	g_profRecordUs = 0u;
	g_profRecordFrames = 0u;
	g_profBuildSubUs = 0u;
	g_profAppendUs = 0u;
	g_profOneShotGroups = 0u;
	g_profDriverSubmitUs = 0u;
	g_profDriverSubmitCount = 0u;
	g_profArrN = 0u;
	g_profGpuWaitUs = 0u;
	g_profGpuFrames = 0u;
	g_profClientCopyUs = 0u;
	g_profClientCopyBytes = 0u;
	g_profClientCopyCalls = 0u;
#endif
	m_statsCpuSubmitUs = 0u;
	m_statsGpuWaitUs = 0u;
	m_statsBundleUs = 0u;
	m_statsBeginFrameUs = 0u;
	m_statsEndFrameUs = 0u;
	m_statsPresentUs = 0u;
	m_statsSubmitWaitUs = 0u;
}

bool RenderBackend::waitVblank(uint32_t count)
{
	if (m_display != 0)
	{
		return m_display->waitVblank(count);
	}
	return false;
}

RenderBackend::BufferRecord *RenderBackend::findBuffer(uint32_t handle)
{
	for (uint32_t i = 0; i < kg_maxBuffers; i++)
	{
		if (m_buffers[i].m_state != 0 && m_buffers[i].m_handle == handle)
		{
			return &m_buffers[i];
		}
	}
	return 0;
}

RenderBackend::ProgramRecord *RenderBackend::findProgram(uint32_t handle)
{
	for (uint32_t i = 0; i < kg_maxPrograms; i++)
	{
		if (m_programs[i].m_state != 0 && m_programs[i].m_handle == handle)
		{
			return &m_programs[i];
		}
	}
	return 0;
}

Handle RenderBackend::createBuffer(const BufferDesc &desc, const void *initialData,
	uint32_t initialDataSize)
{
	if (m_initialized == 0 || m_driver == 0 || desc.m_size == 0 ||
		m_generalArena.m_valid == 0u)
	{
		return 0;
	}
	for (uint32_t i = 0; i < kg_maxBuffers; i++)
	{
		if (m_buffers[i].m_state != 0)
		{
			continue;
		}
		const uint32_t offset = (m_arenaUsed + 15u) & ~15u;
		if (offset > m_generalArena.m_size || desc.m_size > m_generalArena.m_size - offset)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: general arena exhausted for %u-byte "
				"buffer (used=0x%08X/0x%08X)", desc.m_size, m_arenaUsed,
				m_generalArena.m_size);
			return 0;
		}
		uint8_t *cpu = (uint8_t *)m_generalArena.m_cpu + offset;
		if (initialData != 0 && initialDataSize != 0)
		{
			const uint32_t copySize = initialDataSize < desc.m_size ? initialDataSize :
				desc.m_size;
			memcpy(cpu, initialData, copySize);
		}
		m_buffers[i].m_handle = nextHandle();
		m_buffers[i].m_size = desc.m_size;
		m_buffers[i].m_arenaOffset = offset;
		m_buffers[i].m_state = 1;
		m_buffers[i].m_indexCacheValid = 0u;
		m_arenaUsed = offset + ((desc.m_size + 15u) & ~15u);
		SGXL_LOG_INFO("sgxl::RenderBackend: buffer 0x%08X (%u bytes) carved at "
			"dev=0x%08X", m_buffers[i].m_handle, desc.m_size,
			m_generalArena.m_gpu + offset);
		{
			static uint32_t s_bufferLogs = 0u;
			if (s_bufferLogs < 32u)
			{
				s_bufferLogs++;
				SGXL_LOG_WARN("sgxl: BUFFER handle=%u size=%u off=0x%X dev=0x%08X",
					(unsigned)m_buffers[i].m_handle, (unsigned)desc.m_size,
					(unsigned)offset, (unsigned)(m_generalArena.m_gpu + offset));
			}
		}
		return m_buffers[i].m_handle;
	}
	SGXL_LOG_ERROR("sgxl::RenderBackend: buffer table full");
	return 0;
}

bool RenderBackend::getBufferDeviceAddress(Handle buffer, uint32_t *outAddress)
{
	if (outAddress == 0 || buffer == 0 || m_generalArena.m_valid == 0u)
	{
		return false;
	}
	BufferRecord *record = findBuffer(buffer);
	if (record == 0 || record->m_state == 0 || record->m_size == 0)
	{
		return false;
	}
	*outAddress = (uint32_t)(m_generalArena.m_gpu + record->m_arenaOffset);
	return true;
}

void RenderBackend::destroyBuffer(Handle buffer)
{
	BufferRecord *record = findBuffer(buffer);
	if (record == 0)
	{
		return;
	}
	zeroBytes(record, sizeof(*record)); // arena space is reclaimed only at shutdown
}

bool RenderBackend::updateBuffer(Handle buffer, uint32_t offset, uint32_t size,
	const void *data)
{
	// Pipelined present: the previous frame's GPU work may still read this buffer (or the
	// arena it lives in); wait for it before the CPU overwrites the data.
	waitPipelineForResourceWrite();
	BufferRecord *record = findBuffer(buffer);
	if (record == 0 || data == 0 || offset > record->m_size ||
		size > record->m_size - offset)
	{
		return false;
	}
	memcpy((uint8_t *)m_generalArena.m_cpu + record->m_arenaOffset + offset, data, size);
	record->m_indexCacheValid = 0u; // indices may have changed
	return true;
}

void *RenderBackend::mapBuffer(Handle buffer, uint32_t offset, uint32_t size,
	bool forWriting)
{
	SGXL_UNUSED(size);
	if (forWriting)
	{
		// Pipelined present: the app may write through the returned pointer; make sure the
		// previous frame's GPU work is complete first.
		waitPipelineForResourceWrite();
	}
	BufferRecord *record = findBuffer(buffer);
	if (record == 0 || offset > record->m_size)
	{
		return 0;
	}
	record->m_indexCacheValid = 0u; // mapped data may be modified
	return (uint8_t *)m_generalArena.m_cpu + record->m_arenaOffset + offset;
}

void RenderBackend::unmapBuffer(Handle buffer)
{
	SGXL_UNUSED(buffer);
}
Handle RenderBackend::createTexture(const TextureDesc &desc)
{
	if (m_initialized == 0 || desc.m_width == 0 || desc.m_height == 0)
	{
		return 0;
	}
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		if (m_textures[i].m_state != 0)
		{
			continue;
		}
		TextureRecord &record = m_textures[i];
		zeroBytes(&record, sizeof(record));
		record.m_handle = nextHandle();
		record.m_desc = desc;
		record.m_state = 1;
		record.m_dirty = 1;
		// Tight A8B8G8R8 storage: 4 bytes/pixel (RGB sources are expanded on upload).
		// A mip chain stores the levels consecutively (level 0 first), each level's rows
		// tightly packed at its own pitch.
		const uint32_t kgGlTextureCubeMap = GL_TEXTURE_CUBE_MAP;
		const bool cubeTexture = desc.m_target == kgGlTextureCubeMap;
		uint32_t levelCount = cubeTexture ? 1u : desc.m_levels;
		if (levelCount == 0u) { levelCount = 1u; }
		if (levelCount > 13u) { levelCount = 13u; }
		record.m_pitchBytes = alignTexturePitch32(desc.m_width);
		CompressedFormatInfo compressedInfo;
		uint32_t palettedBits = 0u;
		uint32_t palettedHardwareFormat = 0u;
		uint32_t singleChannelBpp = 0u;
		uint32_t singleChannelFormat = 0u;
		uint32_t chainBytes = 0u;
		uint32_t levelWidth = desc.m_width;
		uint32_t levelHeight = desc.m_height;
		if (cubeTexture)
		{
			// Cube-map: six power-of-two square faces stored consecutively, each in the SGX
			// swizzled (Morton) layout the hardware cube type expects (compressed cube faces
			// use the compressed per-level layout instead).
			if (desc.m_width != desc.m_height ||
				((desc.m_width & (desc.m_width - 1u)) != 0u))
			{
				SGXL_LOG_ERROR("sgxl::RenderBackend: cube texture must be power-of-two square");
				zeroBytes(&record, sizeof(record));
				return 0;
			}
			record.m_cube = 1u;
			CompressedFormatInfo cubeCompressedInfo;
			const bool compressedCube = compressedTextureFormatInfo(desc.m_internalFormat,
				&cubeCompressedInfo) && cubeCompressedInfo.m_hardware;
			if (compressedCube)
			{
				// Compressed cube: each face owns its full compressed mip chain; levels are
				// stored consecutively, face stride is aligned to 2048 bytes for top levels
				// larger than 8 (same PVR cube face-align rule as uncompressed faces).
				uint32_t chainOffset = 0u;
				uint32_t levelDim = desc.m_width;
				uint32_t level = 0u;
				while (level < 13u)
				{
					const uint32_t levelBytes = compressedLevelBytesFor(cubeCompressedInfo,
						levelDim, levelDim);
					record.m_levelOffsets[level] = chainOffset;
					record.m_levelPitch[level] = levelBytes;
					record.m_levelWidth[level] = levelDim;
					record.m_levelHeight[level] = levelDim;
					chainOffset += levelBytes;
					levelCount = level + 1u;
					if (levelDim == 1u) { break; }
					levelDim >>= 1u;
					level++;
				}
				uint32_t faceBytes = chainOffset;
				if (desc.m_width > 8u)
				{
					faceBytes = (faceBytes + 2047u) & ~2047u;
				}
				record.m_cubeFaceBytes = faceBytes;
				record.m_pitchBytes = record.m_levelPitch[0];
				for (uint32_t face = 0; face < 6u; face++)
				{
					record.m_faceOffsets[face] = face * faceBytes;
				}
				chainBytes = faceBytes * 6u;
			}
			else
			{
				// The hardware CUBE layout addresses each face at the size of its FULL mip
				// chain (PVR: faceOffset = bytesPerTexel * GetMipMapOffset(numLevels)), even
				// when only level 0 is supplied, and aligns that stride to 2048 bytes when the
				// top level is larger than 8 (PVR EURASIA_TAG_CUBEMAP_FACE_ALIGN / NO_ALIGN_SIZE
				// rules). Hardware-decoded strides: 4x4 -> 84 B (chain 64+16+4), 8x8 -> 340 B
				// (256+64+16+4), 16x16 -> 1364 B aligned to 2048 B.
				{
					uint32_t chainBytesPerFace = 0u;
					uint32_t levelDim = desc.m_width;
					while (true)
					{
						chainBytesPerFace += levelDim * levelDim * 4u;
						if (levelDim == 1u) { break; }
						levelDim >>= 1u;
					}
					if (desc.m_width > 8u)
					{
						chainBytesPerFace = (chainBytesPerFace + 2047u) & ~2047u;
					}
					record.m_cubeFaceBytes = chainBytesPerFace;
				}
				{
					uint32_t chainOffset = 0u;
					uint32_t levelDim = desc.m_width;
					uint32_t level = 0u;
					while (level < 13u)
					{
						const uint32_t levelBytes = levelDim * levelDim * 4u;
						record.m_levelOffsets[level] = chainOffset;
						record.m_levelPitch[level] = levelBytes;
						record.m_levelWidth[level] = levelDim;
						record.m_levelHeight[level] = levelDim;
						chainOffset += levelBytes;
						levelCount = level + 1u;
						if (levelDim == 1u) { break; }
						levelDim >>= 1u;
						level++;
					}
				}
				for (uint32_t face = 0; face < 6u; face++)
				{
					record.m_faceOffsets[face] = face * record.m_cubeFaceBytes;
				}
				chainBytes = record.m_cubeFaceBytes * 6u;
			}
		}
		else if (planarTextureHardwareInfo(desc.m_internalFormat, &singleChannelFormat,
			&palettedBits))
		{
			// YUV420 planar texture: single level, Y plane followed by two chroma planes
			// (VitaGL gpu_alloc_planar_texture layout).
			(void)singleChannelFormat;
			(void)palettedBits;
			record.m_levelOffsets[0] = 0u;
			record.m_levelPitch[0] = desc.m_width;
			record.m_levelWidth[0] = desc.m_width;
			record.m_levelHeight[0] = desc.m_height;
			chainBytes = planarTextureBytes(desc.m_width, desc.m_height);
			record.m_pitchBytes = record.m_levelPitch[0];
		}
		else if (floatTextureHardwareInfo(desc.m_internalFormat, desc.m_type,
			&singleChannelBpp, &singleChannelFormat))
		{
			// Native RGBA16F LINEAR texture: 8 bytes per texel, rows aligned to 8 texels.
			(void)singleChannelFormat;
			for (uint32_t level = 0; level < levelCount; level++)
			{
				const uint32_t levelPitch = ((levelWidth + 7u) & ~7u) * singleChannelBpp;
				const uint32_t levelBytes = levelPitch * levelHeight;
				record.m_levelOffsets[level] = chainBytes;
				record.m_levelPitch[level] = levelPitch;
				record.m_levelWidth[level] = levelWidth;
				record.m_levelHeight[level] = levelHeight;
				chainBytes += levelBytes;
				if (levelWidth > 1u) { levelWidth >>= 1u; }
				if (levelHeight > 1u) { levelHeight >>= 1u; }
			}
			record.m_pitchBytes = record.m_levelPitch[0];
		}
		else if ((desc.m_format == desc.m_internalFormat ||
			(((desc.m_internalFormat == GL_RED || desc.m_internalFormat == GL_R8)) &&
			 (desc.m_format == GL_RED || desc.m_format == GL_R8))) &&
			singleChannelTextureHardwareInfo(desc.m_internalFormat, desc.m_type,
				&singleChannelBpp, &singleChannelFormat))
		{
			// Native single/dual-channel LINEAR texture (L8 / A8L8): rows are padded to
			// align(width,8) texels, matching the hardware implicit stride.
			(void)singleChannelFormat;
			for (uint32_t level = 0; level < levelCount; level++)
			{
				const uint32_t levelPitch = ((levelWidth + 7u) & ~7u) * singleChannelBpp;
				const uint32_t levelBytes = levelPitch * levelHeight;
				record.m_levelOffsets[level] = chainBytes;
				record.m_levelPitch[level] = levelPitch;
				record.m_levelWidth[level] = levelWidth;
				record.m_levelHeight[level] = levelHeight;
				chainBytes += levelBytes;
				if (levelWidth > 1u) { levelWidth >>= 1u; }
				if (levelHeight > 1u) { levelHeight >>= 1u; }
			}
			record.m_pitchBytes = record.m_levelPitch[0];
		}
		else if (palettedTextureHardwareInfo(desc.m_internalFormat, &palettedBits,
			&palettedHardwareFormat))
		{
			// Paletted (P4/P8): the palette occupies the first (64-byte aligned) part of the
			// arena block, the index data follows; hardware layout is LINEAR with an implicit
			// stride of align(width,8) texels.
			(void)palettedHardwareFormat;
			const uint32_t entryCount = palettedBits == 8u ? 256u : 16u;
			const uint32_t paletteBytes = entryCount * 4u;
			const uint32_t paletteOffset = (paletteBytes + 63u) & ~63u;
			uint32_t indexOffset = paletteOffset;
			for (uint32_t level = 0; level < levelCount; level++)
			{
				const uint32_t levelBytes = palettedLevelBytes(levelWidth, levelHeight,
					palettedBits);
				record.m_levelOffsets[level] = indexOffset;
				record.m_levelPitch[level] = levelBytes;
				record.m_levelWidth[level] = levelWidth;
				record.m_levelHeight[level] = levelHeight;
				indexOffset += levelBytes;
				if (levelWidth > 1u) { levelWidth >>= 1u; }
				if (levelHeight > 1u) { levelHeight >>= 1u; }
			}
			record.m_pitchBytes = record.m_levelPitch[0];
			record.m_paletteEntryCount = entryCount;
			chainBytes = indexOffset;
		}
		else if (compressedTextureFormatInfo(desc.m_internalFormat, &compressedInfo) &&
			compressedInfo.m_hardware)
		{
			// Native compressed texture (ETC1/DXT/RGTC/PVRTC): per-level images stored
			// consecutively; each level is independently stored in the hardware layout.
			// Non-power-of-two ETC1 is SWIZZLED_ARBITRARY: levels are POT-padded and their
			// offsets match VitaGL's gpu_get_compressed_mip_offset() chain.
			const bool etc1Arbitrary = isEtc1ArbitraryTexture(desc);
			for (uint32_t level = 0; level < levelCount; level++)
			{
				const uint32_t levelBytes = etc1Arbitrary
					? etc1ArbitraryLevelBytes(desc.m_width, desc.m_height, level)
					: compressedLevelBytesFor(compressedInfo, levelWidth, levelHeight);
				record.m_levelOffsets[level] = chainBytes;
				record.m_levelPitch[level] = levelBytes;
				record.m_levelWidth[level] = levelWidth;
				record.m_levelHeight[level] = levelHeight;
				chainBytes += levelBytes;
				if (levelWidth > 1u) { levelWidth >>= 1u; }
				if (levelHeight > 1u) { levelHeight >>= 1u; }
			}
			record.m_pitchBytes = record.m_levelPitch[0];
		}
		else
		{
			for (uint32_t level = 0; level < levelCount; level++)
			{
				record.m_levelOffsets[level] = chainBytes;
				record.m_levelPitch[level] = alignTexturePitch32(levelWidth);
				record.m_levelWidth[level] = levelWidth;
				record.m_levelHeight[level] = levelHeight;
				chainBytes += record.m_levelPitch[level] * levelHeight;
				if (levelWidth > 1u) { levelWidth >>= 1u; }
				if (levelHeight > 1u) { levelHeight >>= 1u; }
			}
		}
		record.m_levelCount = levelCount;
		record.m_mipLevelsValid = 1u;
		record.m_sizeBytes = chainBytes;
		// One heap allocation per texture (no slab arena). The allocation is 64-byte aligned
		// and the heap handles fragmentation, auto-extend, spillover and the global per-type
		// thresholds. A failure here is an out-of-memory/hard-policy failure (no fallback).
		record.m_deviceAddress = 0u;
		record.m_arenaCpu = (uint8_t *)m_driver->gpuHeapAllocate(m_textureHeapHandle,
			record.m_sizeBytes, 64u, &record.m_deviceAddress);
		if (record.m_arenaCpu == 0 || record.m_deviceAddress == 0u)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: texture heap allocation failed (size=%u "
				"heapInitial=%u auto-extend=%u spillover=%u)", record.m_sizeBytes,
				m_textureHeapBytesCfg != 0u ? m_textureHeapBytesCfg
					: kg_gpuHeapTextureInitialBytes,
				m_textureHeapAutoExtendCfg, m_textureHeapSpilloverCfg);
			zeroBytes(&record, sizeof(record));
			return 0;
		}
		if (record.m_paletteEntryCount != 0u)
		{
			// Palette is stored at the beginning of the texture block (the heap allocation is
			// 64-byte aligned, satisfying the palette alignment).
			record.m_paletteAddress = record.m_deviceAddress;
		}
		if (isEtc1ArbitraryTexture(desc))
		{
			// The ETC1 NPOT layout is POT-padded, so the swizzled address space has holes
			// (240x136 blocks in a 256x256-block Morton image) and mip levels are POT-sized.
			// Zero the allocation so unwritten padding and unreferenced mip levels are
			// deterministic.
			memset(record.m_arenaCpu, 0, record.m_sizeBytes);
		}
		TextureHardwareDesc hardware;
		zeroBytes(&hardware, sizeof(hardware));
		TextureDesc chainDesc = desc;
		// The chain is allocated for `levelCount` levels but only level 0 is valid yet; the
		// sampler state is re-encoded on every bind with m_mipLevelsValid.
		chainDesc.m_levels = 1u;
		chainDesc.m_paletteAddress = record.m_paletteAddress;
		GpuAddress descriptorAddress = record.m_deviceAddress;
		if (record.m_paletteEntryCount != 0u && record.m_levelCount > 0u)
		{
			// Paletted blocks start with the palette; the index image follows at the level-0
			// offset (64-byte aligned), so the descriptor data address must point there.
			descriptorAddress = record.m_deviceAddress + record.m_levelOffsets[0];
		}
		if (!encodeTextureHardware(chainDesc, descriptorAddress, &hardware))
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: unsupported texture format 0x%08X",
				desc.m_format);
			m_driver->gpuHeapFree(m_textureHeapHandle, record.m_arenaCpu);
			zeroBytes(&record, sizeof(record));
			return 0;
		}
		memcpy(record.m_controlWords, hardware.m_controlWords, sizeof(record.m_controlWords));
		SGXL_LOG_INFO("sgxl::RenderBackend: texture 0x%08X created %ux%u dev=0x%08X "
			"cpu=0x%08X size=%u (heap block)", record.m_handle, desc.m_width,
			desc.m_height, record.m_deviceAddress, (uint32_t)(size_t)record.m_arenaCpu,
			record.m_sizeBytes);
		return record.m_handle;
	}
	return 0;
}

bool RenderBackend::updateTexturePalette(Handle texture, const uint32_t *paletteWords,
	uint32_t paletteCount)
{
	waitPipelineForResourceWrite();
	if (paletteWords == 0 || paletteCount == 0)
	{
		return false;
	}
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		TextureRecord &record = m_textures[i];
		if (record.m_state == 0 || record.m_handle != texture ||
			record.m_paletteEntryCount == 0u || record.m_paletteAddress == 0u)
		{
			continue;
		}
		uint8_t *cpu = record.m_arenaCpu;
		if (cpu == 0)
		{
			return false;
		}
		const uint32_t count = paletteCount < record.m_paletteEntryCount
			? paletteCount : record.m_paletteEntryCount;
		const uint32_t bytes = count * 4u;
		memcpy(cpu, paletteWords, bytes);
		// Zero the remaining entries so unused indices sample as transparent black.
		const uint32_t remaining = record.m_paletteEntryCount * 4u - bytes;
		if (remaining != 0u)
		{
			memset(cpu + bytes, 0, remaining);
		}
		return true;
	}
	return false;
}

void RenderBackend::destroyTexture(Handle texture)
{
	// Pipelined present: a previous-frame kick may still sample this texture; release it
	// only after that GPU work completed.
	waitPipelineForResourceWrite();
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		if (m_textures[i].m_state != 0 && m_textures[i].m_handle == texture)
		{
			// Pending/deferred draws may sample this texture, or render into an FBO whose
			// colour attachment is this texture (its device surface lives in the texture arena).
			bool referenced = false;
			for (uint32_t d = 0; d < m_drawCount && !referenced; d++)
			{
				for (uint32_t unit = 0; unit < kg_maxTextureUnits; unit++)
				{
					if (m_draws[d].m_textureHandles[unit] == texture)
					{
						referenced = true;
						break;
					}
				}
			}
			for (uint32_t fb = 0; fb < kg_maxFramebuffers && !referenced; fb++)
			{
				const FramebufferRecord &record = m_framebuffers[fb];
				if (record.m_state != 0u && record.m_desc.m_colorTexture == texture)
				{
					for (uint32_t d = 0; d < m_drawCount; d++)
					{
						if (m_draws[d].m_framebuffer == record.m_handle)
						{
							referenced = true;
							break;
						}
					}
				}
			}
			if (referenced)
			{
				flushPendingDrawsForRelease();
			}
			if (m_textures[i].m_arenaCpu != 0 && m_textureHeapHandle != 0u && m_driver != 0)
			{
				m_driver->gpuHeapFree(m_textureHeapHandle, m_textures[i].m_arenaCpu);
			}
			zeroBytes(&m_textures[i], sizeof(m_textures[i]));
			return;
		}
	}
}

bool RenderBackend::debugDumpTexture(Handle texture, const char *path)
{
	TextureRecord *record = 0;
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		if (m_textures[i].m_state != 0 && m_textures[i].m_handle == texture)
		{
			record = &m_textures[i];
			break;
		}
	}
	if (record == 0 || path == 0 || record->m_arenaCpu == 0)
	{
		return false;
	}
	const uint8_t *source = record->m_arenaCpu;
	if (source == 0)
	{
		return false;
	}
	dbg::warnFileWrite(path, "texture dump API");
	FILE *file = fopen(path, "wb");
	if (file == 0)
	{
		return false;
	}
	const uint32_t bytes = record->m_pitchBytes * record->m_desc.m_height;
	const bool written = fwrite(source, 1, bytes, file) == bytes;
	fclose(file);
	return written;
}

bool RenderBackend::updateTexture(Handle texture, const TextureUploadDesc &upload)
{
	// Pipelined present: the previous frame's GPU work may still sample this texture; wait
	// before overwriting the texture heap block (upload staging is CPU->heap here).
	waitPipelineForResourceWrite();
	TextureRecord *record = 0;
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		if (m_textures[i].m_state != 0 && m_textures[i].m_handle == texture)
		{
			record = &m_textures[i];
			break;
		}
	}
	if (record == 0 || record->m_arenaCpu == 0)
	{
		return false;
	}
	uint8_t *destination = record->m_arenaCpu;
	if (destination == 0 || upload.m_level >= record->m_levelCount)
	{
		return false;
	}
	uint32_t planarFormat = 0u;
	uint32_t planarKind = 0u;
	if (planarTextureHardwareInfo(record->m_desc.m_internalFormat, &planarFormat, &planarKind))
	{
		// YUV420 upload: source layout = Y plane, then (kind 2) interleaved UV pairs or
		// (kind 3) U plane followed by V plane. Rows are copied with VitaGL's strides
		// (Y: align(width,8); chroma: align(width/2,8)) inside the power-of-two planes.
		(void)planarFormat;
		const uint32_t level = upload.m_level;
		const uint32_t dimWidth = record->m_levelWidth[level];
		const uint32_t dimHeight = record->m_levelHeight[level];
		uint32_t planeWidth = 0u, planeHeight = 0u, halfPlaneWidth = 0u, halfPlaneHeight = 0u;
		planarTexturePlaneSizes(dimWidth, dimHeight, &planeWidth, &planeHeight,
			&halfPlaneWidth, &halfPlaneHeight);
		const uint32_t halfWidth = dimWidth / 2u;
		const uint32_t halfHeight = dimHeight / 2u;
		if (upload.m_data == 0 || upload.m_xoffset != 0 || upload.m_yoffset != 0 ||
			upload.m_width != dimWidth || upload.m_height != dimHeight || halfWidth == 0u ||
			halfHeight == 0u)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: YUV420 upload must be a full level");
			return false;
		}
		const uint8_t *source = (const uint8_t *)upload.m_data;
		uint8_t *levelBase = destination + record->m_levelOffsets[level];
		uint8_t *dstY = levelBase;
		const uint32_t yStride = (dimWidth + 7u) & ~7u;
		const uint32_t chromaStride = (halfWidth + 7u) & ~7u;
		for (uint32_t row = 0; row < dimHeight; row++)
		{
			memcpy(dstY + (size_t)row * yStride, source + (size_t)row * dimWidth, dimWidth);
		}
		const uint8_t *chromaSource = source + (size_t)dimWidth * dimHeight;
		uint8_t *chromaBase = levelBase + (size_t)planeWidth * planeHeight;
		if (planarKind == 2u)
		{
			// Interleaved UV 16-bit pairs: source rows of halfWidth uint16 values.
			for (uint32_t row = 0; row < halfHeight; row++)
			{
				memcpy(chromaBase + (size_t)row * (chromaStride * 2u),
					chromaSource + (size_t)row * (halfWidth * 2u), halfWidth * 2u);
			}
		}
		else
		{
			// Separate U then V planes.
			uint8_t *dstU = chromaBase;
			uint8_t *dstV = chromaBase + (size_t)halfPlaneWidth * halfPlaneHeight;
			const uint8_t *srcU = chromaSource;
			const uint8_t *srcV = chromaSource + (size_t)halfWidth * halfHeight;
			for (uint32_t row = 0; row < halfHeight; row++)
			{
				memcpy(dstU + (size_t)row * chromaStride, srcU + (size_t)row * halfWidth,
					halfWidth);
				memcpy(dstV + (size_t)row * chromaStride, srcV + (size_t)row * halfWidth,
					halfWidth);
			}
		}
		if (level == record->m_mipLevelsValid && record->m_mipLevelsValid < record->m_levelCount)
		{
			record->m_mipLevelsValid++;
		}
		record->m_dirty = 0;
		SGXL_LOG_WARN("sgxl::RenderBackend: YUV420P%u hardware upload 0x%08X %ux%u",
			planarKind, record->m_handle, dimWidth, dimHeight);
		return true;
	}
	if (record->m_desc.m_internalFormat == GL_R11F_G11F_B10F)
	{
		// Allocation-only uploads (data == 0) are used for FBO colour attachments. Uploaded
		// GL_FLOAT RGB data is converted to the packed s0e5m6/s0e5m6/s0e5m5 hardware layout.
		const uint32_t level = upload.m_level;
		const uint32_t dimWidth = record->m_levelWidth[level];
		const uint32_t dimHeight = record->m_levelHeight[level];
		if (upload.m_data == 0)
		{
			return true;
		}
		if (upload.m_xoffset != 0 || upload.m_yoffset != 0 || upload.m_width != dimWidth ||
			upload.m_height != dimHeight || record->m_desc.m_type != GL_FLOAT ||
			record->m_desc.m_format != GL_RGB) // FLOAT / GL_RGB
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: R11F_G11F_B10F upload must be full-level "
				"GL_FLOAT GL_RGB");
			return false;
		}
		const uint32_t destRowBytes = ((dimWidth + 7u) & ~7u) * 4u;
		const float *source = (const float *)upload.m_data;
		uint8_t *levelBase = destination + record->m_levelOffsets[level];
		for (uint32_t row = 0; row < dimHeight; row++)
		{
			uint32_t *dst = (uint32_t *)(levelBase + (size_t)row * destRowBytes);
			for (uint32_t x = 0; x < dimWidth; x++)
			{
				// GL_EXT_packed_float type GL_UNSIGNED_INT_10F_11F_11F_REV places the first
				// component (R) in the low 11 bits, G in the next 11 and B in the high 10;
				// the PVR B10G11R11F descriptor (TAG format F11F11F10, swizzle BGR) then
				// exposes R/G/B in that order to the shader.
				const float *rgb = source + ((size_t)row * dimWidth + x) * 3u;
				dst[x] = encodeMiniFloat11(rgb[0]) | (encodeMiniFloat11(rgb[1]) << 11u) |
					(encodeMiniFloat10(rgb[2]) << 22u);
			}
		}
		if (level == record->m_mipLevelsValid &&
			record->m_mipLevelsValid < record->m_levelCount)
		{
			record->m_mipLevelsValid++;
		}
		record->m_dirty = 0;
		SGXL_LOG_WARN("sgxl::RenderBackend: R11F_G11F_B10F hardware upload 0x%08X level "
			"%u %ux%u", record->m_handle, level, dimWidth, dimHeight);
		return true;
	}
	uint32_t floatBpp = 0u;
	uint32_t floatFormat = 0u;
	FloatTextureUploadInfo floatUpload;
	if (floatTextureUploadInfo(record->m_desc.m_internalFormat, record->m_desc.m_format,
			record->m_desc.m_type, &floatUpload) &&
		floatTextureHardwareInfo(record->m_desc.m_internalFormat, record->m_desc.m_type,
			&floatBpp, &floatFormat))
	{
		// Native half-float storage for every GL float internal format: RGBA16F data is copied
		// verbatim, RGB16F/RGBA32F/RGB32F sources are converted to RGBA16F (RGB gets alpha=1).
		// Memory order is R,G,B,A halves (ABGR component naming).
		(void)floatFormat;
		const uint32_t level = upload.m_level;
		const uint32_t dimWidth = record->m_levelWidth[level];
		const uint32_t dimHeight = record->m_levelHeight[level];
		const uint32_t destRowBytes = ((dimWidth + 7u) & ~7u) * floatBpp;
		const uint32_t type = record->m_desc.m_type;
		const uint32_t sourceRowBytes = dimWidth * floatUpload.m_sourceComponents *
			floatUpload.m_sourceComponentBytes;
		if (upload.m_data == 0 || upload.m_xoffset != 0 || upload.m_yoffset != 0 ||
			upload.m_width != dimWidth || upload.m_height != dimHeight)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: float texture upload must be a full level");
			return false;
		}
		const uint8_t *source = (const uint8_t *)upload.m_data;
		uint8_t *levelBase = destination + record->m_levelOffsets[level];
		for (uint32_t row = 0; row < dimHeight; row++)
		{
			uint8_t *dst = levelBase + (size_t)row * destRowBytes;
			const uint8_t *src = source + (size_t)row * sourceRowBytes;
			if (floatUpload.m_rawCopy)
			{
				memcpy(dst, src, dimWidth * floatBpp);
				continue;
			}
			if (!convertFloatUploadRow(floatUpload, type, dimWidth, src, dst))
			{
				SGXL_LOG_WARN("sgxl::RenderBackend: unsupported float upload source type "
					"0x%08X", type);
				return false;
			}
		}
		if (level == record->m_mipLevelsValid && record->m_mipLevelsValid < record->m_levelCount)
		{
			record->m_mipLevelsValid++;
		}
		record->m_dirty = 0;
		SGXL_LOG_WARN("sgxl::RenderBackend: float texture upload 0x%08X (0x%08X) level %u "
			"%ux%u", record->m_handle, record->m_desc.m_internalFormat, level, dimWidth,
			dimHeight);
		return true;
	}
	uint32_t singleChannelBpp = 0u;
	uint32_t singleChannelFormat = 0u;
	const bool redNative = (record->m_desc.m_internalFormat == GL_RED ||
		record->m_desc.m_internalFormat == GL_R8) &&
		(record->m_desc.m_format == GL_RED || record->m_desc.m_format == GL_R8);
	if ((record->m_desc.m_format == record->m_desc.m_internalFormat || redNative) &&
		singleChannelTextureHardwareInfo(record->m_desc.m_internalFormat,
			record->m_desc.m_type, &singleChannelBpp, &singleChannelFormat))
	{
		// Native single-channel upload (L8/A8L8/U8_R): copy rows/rects into the
		// 8-texel-aligned LINEAR layout. Partial glTexSubImage2D rects are supported.
		(void)singleChannelFormat;
		const uint32_t level = upload.m_level;
		const uint32_t dimWidth = record->m_levelWidth[level];
		const uint32_t dimHeight = record->m_levelHeight[level];
		const uint32_t destRowBytes = ((dimWidth + 7u) & ~7u) * singleChannelBpp;
		if (upload.m_data == 0 || upload.m_width > dimWidth || upload.m_height > dimHeight ||
			upload.m_xoffset > dimWidth - upload.m_width ||
			upload.m_yoffset > dimHeight - upload.m_height)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: single-channel upload rect out of range");
			return false;
		}
		const uint32_t sourceRowBytes = upload.m_width * singleChannelBpp;
		const uint8_t *source = (const uint8_t *)upload.m_data;
		uint8_t *levelBase = destination + record->m_levelOffsets[level];
		for (uint32_t row = 0; row < upload.m_height; row++)
		{
			memcpy(levelBase + (size_t)(upload.m_yoffset + row) * destRowBytes +
				(size_t)upload.m_xoffset * singleChannelBpp,
				source + (size_t)row * sourceRowBytes, sourceRowBytes);
		}
		if (level == record->m_mipLevelsValid && record->m_mipLevelsValid < record->m_levelCount)
		{
			record->m_mipLevelsValid++;
		}
		record->m_dirty = 0;
		SGXL_LOG_WARN("sgxl::RenderBackend: %s hardware upload 0x%08X level %u %ux%u",
			singleChannelBpp == 2u ? "L8A8" : "L8", record->m_handle, level, dimWidth,
			dimHeight);
		return true;
	}
	uint32_t palettedBits = 0u;
	uint32_t palettedHardwareFormat = 0u;
	if (palettedTextureHardwareInfo(record->m_desc.m_internalFormat, &palettedBits,
		&palettedHardwareFormat))
	{
		// Paletted texture index data: LINEAR layout, rows padded to align(width,8) texels.
		// P4 index bytes are nibble-swapped on upload (VitaGL gpu_alloc_paletted_texture
		// convention: dst = (src & 0x0F) << 4 | src >> 4).
		(void)palettedHardwareFormat;
		const uint32_t level = upload.m_level;
		const uint32_t dimWidth = record->m_levelWidth[level];
		const uint32_t dimHeight = record->m_levelHeight[level];
		const uint32_t sourceRowBytes = palettedBits == 8u ? dimWidth : (dimWidth + 1u) / 2u;
		const uint32_t destRowBytes = palettedBits == 8u ? ((dimWidth + 7u) & ~7u)
			: (((dimWidth + 7u) & ~7u) / 2u);
		if (upload.m_data == 0 || upload.m_xoffset != 0 || upload.m_yoffset != 0 ||
			upload.m_width != dimWidth || upload.m_height != dimHeight)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: paletted upload must be a full level");
			return false;
		}
		const uint8_t *source = (const uint8_t *)upload.m_data;
		uint8_t *levelBase = destination + record->m_levelOffsets[level];
		for (uint32_t row = 0; row < dimHeight; row++)
		{
			uint8_t *dst = levelBase + (size_t)row * destRowBytes;
			if (palettedBits == 8u)
			{
				memcpy(dst, source + (size_t)row * sourceRowBytes, sourceRowBytes);
			}
			else
			{
				for (uint32_t i = 0; i < sourceRowBytes; i++)
				{
					const uint8_t byte = source[(size_t)row * sourceRowBytes + i];
					dst[i] = (uint8_t)(((byte & 0x0Fu) << 4u) | (byte >> 4u));
				}
			}
		}
		if (level == record->m_mipLevelsValid && record->m_mipLevelsValid < record->m_levelCount)
		{
			record->m_mipLevelsValid++;
		}
		record->m_dirty = 0;
		SGXL_LOG_WARN("sgxl::RenderBackend: P%u paletted hardware upload 0x%08X level %u "
			"%ux%u", palettedBits, record->m_handle, level, dimWidth, dimHeight);
		return true;
	}
	// Native compressed cube face upload: per-face compressed mip chain (see createTexture).
	{
		CompressedFormatInfo compressedCubeInfo;
		if (record->m_cube != 0u && compressedTextureFormatInfo(
			record->m_desc.m_internalFormat, &compressedCubeInfo) &&
			compressedCubeInfo.m_hardware)
		{
			const uint32_t level = upload.m_level;
			if (upload.m_data == 0 || upload.m_face > 5u || level >= record->m_levelCount)
			{
				SGXL_LOG_WARN("sgxl::RenderBackend: compressed cube upload rejected "
					"(face %u level %u)", upload.m_face, level);
				return false;
			}
			const uint32_t dimWidth = record->m_levelWidth[level];
			const uint32_t dimHeight = record->m_levelHeight[level];
			const uint32_t blocksX = (dimWidth + compressedCubeInfo.m_blockWidth - 1u) /
				compressedCubeInfo.m_blockWidth;
			const uint32_t blocksY = (dimHeight + compressedCubeInfo.m_blockHeight - 1u) /
				compressedCubeInfo.m_blockHeight;
			const uint32_t expectedBytes = compressedLevelBytesFor(compressedCubeInfo,
				dimWidth, dimHeight);
			if (upload.m_xoffset != 0 || upload.m_yoffset != 0 ||
				upload.m_width != dimWidth || upload.m_height != dimHeight ||
				(upload.m_imageSize != 0u && upload.m_imageSize != expectedBytes))
			{
				SGXL_LOG_WARN("sgxl::RenderBackend: compressed cube upload must be a full "
					"level (face %u %ux%u size %u/%u)", upload.m_face, upload.m_width,
					upload.m_height, upload.m_imageSize, expectedBytes);
				return false;
			}
			const uint8_t *source = (const uint8_t *)upload.m_data;
			uint8_t *levelBase = destination + record->m_faceOffsets[upload.m_face] +
				record->m_levelOffsets[level];
			if (compressedCubeInfo.m_rawLevel)
			{
				memcpy(levelBase, source, expectedBytes);
			}
			else
			{
				for (uint32_t by = 0u; by < blocksY; by++)
				{
					for (uint32_t bx = 0u; bx < blocksX; bx++)
					{
						const uint8_t *block = source +
							((by * blocksX) + bx) * compressedCubeInfo.m_blockBytes;
						uint8_t *out = levelBase +
							compressedBlockIndex(bx, by, blocksX, blocksY) *
							compressedCubeInfo.m_blockBytes;
						if (compressedCubeInfo.m_byteSwapWords)
						{
							for (uint32_t word = 0u; word < 2u; word++)
							{
								out[word * 4u + 0u] = block[word * 4u + 3u];
								out[word * 4u + 1u] = block[word * 4u + 2u];
								out[word * 4u + 2u] = block[word * 4u + 1u];
								out[word * 4u + 3u] = block[word * 4u + 0u];
							}
						}
						else
						{
							memcpy(out, block, compressedCubeInfo.m_blockBytes);
						}
					}
				}
			}
			if (level == record->m_mipLevelsValid &&
				record->m_mipLevelsValid < record->m_levelCount)
			{
				record->m_mipLevelsValid++;
			}
			record->m_dirty = 0;
			SGXL_LOG_WARN("sgxl::RenderBackend: compressed cube upload 0x%08X face %u "
				"level %u %ux%u", record->m_handle, upload.m_face, level, dimWidth,
				dimHeight);
			return true;
		}
	}
	CompressedFormatInfo compressedInfo;
	if (compressedTextureFormatInfo(record->m_desc.m_internalFormat, &compressedInfo) &&
		compressedInfo.m_hardware)
	{
		// Native compressed upload (ETC1/DXT/RGTC/PVRTC): full-level image. Block-grid formats
		// are swizzled per the PVR twiddle rules (4x4-block tiles stored linearly, Morton order
		// inside each tile); PVRTC V1 levels are already in the hardware layout (raw copy).
		// ETC1 block words are additionally byte-swapped (hardware reads them little-endian).
		const uint32_t internalFormat = record->m_desc.m_internalFormat;
		const bool etc1 = compressedInfo.m_byteSwapWords;
		const bool rgtc = internalFormat == GL_COMPRESSED_RED_RGTC1 || internalFormat == GL_COMPRESSED_RG_RGTC2;
		const bool pvrtc = compressedInfo.m_rawLevel || internalFormat == GL_COMPRESSED_RGBA_PVRTC_2BPPV2_IMG ||
			internalFormat == GL_COMPRESSED_RGBA_PVRTC_4BPPV2_IMG;
		const bool etc1Arbitrary = isEtc1ArbitraryTexture(record->m_desc);
		const uint32_t level = upload.m_level;
		const uint32_t dimWidth = record->m_levelWidth[level];
		const uint32_t dimHeight = record->m_levelHeight[level];
		const uint32_t blocksX = (dimWidth + compressedInfo.m_blockWidth - 1u) /
			compressedInfo.m_blockWidth;
		const uint32_t blocksY = (dimHeight + compressedInfo.m_blockHeight - 1u) /
			compressedInfo.m_blockHeight;
		const uint32_t expectedBytes = compressedLevelBytesFor(compressedInfo, dimWidth,
			dimHeight);
		if (upload.m_data == 0 || upload.m_xoffset != 0 || upload.m_yoffset != 0 ||
			upload.m_width != dimWidth || upload.m_height != dimHeight ||
			(upload.m_imageSize != 0u && upload.m_imageSize != expectedBytes))
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: compressed upload must be a full level "
				"(%ux%u at %u,%u, size %u/%u)", upload.m_width, upload.m_height,
				upload.m_xoffset, upload.m_yoffset, upload.m_imageSize, expectedBytes);
			return false;
		}
		const uint8_t *source = (const uint8_t *)upload.m_data;
		uint8_t *levelBase = destination + record->m_levelOffsets[level];
		if (etc1Arbitrary)
		{
			// ETC1 non-POT native layout: POT-padded Morton block placement without the
			// reference's 2x2 tile slot miscompile (see swizzleEtc1ArbitraryLevel).
			swizzleEtc1ArbitraryLevel(levelBase, source, dimWidth, dimHeight);
		}
		else if (compressedInfo.m_rawLevel)
		{
			memcpy(levelBase, source, expectedBytes);
		}
		else
		{
			for (uint32_t by = 0; by < blocksY; by++)
			{
				for (uint32_t bx = 0; bx < blocksX; bx++)
				{
					const uint8_t *block = source +
						((by * blocksX) + bx) * compressedInfo.m_blockBytes;
					uint8_t *out = levelBase +
						compressedBlockIndex(bx, by, blocksX, blocksY) *
						compressedInfo.m_blockBytes;
					if (etc1)
					{
						// Byte-swap each 32-bit word of the 8-byte ETC1 block.
						for (uint32_t word = 0; word < 2u; word++)
						{
							out[word * 4u + 0u] = block[word * 4u + 3u];
							out[word * 4u + 1u] = block[word * 4u + 2u];
							out[word * 4u + 2u] = block[word * 4u + 1u];
							out[word * 4u + 3u] = block[word * 4u + 0u];
						}
					}
					else
					{
						memcpy(out, block, compressedInfo.m_blockBytes);
					}
				}
			}
		}
		if (level == record->m_mipLevelsValid && record->m_mipLevelsValid < record->m_levelCount)
		{
			record->m_mipLevelsValid++;
		}
		record->m_dirty = 0;
		SGXL_LOG_WARN("sgxl::RenderBackend: %s hardware upload 0x%08X level %u %ux%u "
			"(%u blocks)", etc1 ? "ETC1" : (rgtc ? "RGTC" : (pvrtc ? "PVRTC" : "DXT")),
			record->m_handle, level, dimWidth, dimHeight, blocksX * blocksY);
		return true;
	}
	if (record->m_cube != 0u)
	{
		// Cube face upload (any mip level, optionally a sub-rectangle): convert the source
		// format to A8B8G8R8 and write it in the SGX swizzled (Morton) layout at
		// faceBase + levelOffset. The per-face slot is sized for the full mip chain.
		const uint32_t level = upload.m_level;
		if (upload.m_data == 0 || upload.m_face > 5u || level >= record->m_levelCount)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: cube upload rejected (face %u level %u)",
				upload.m_face, level);
			return false;
		}
		const uint32_t dim = record->m_levelWidth[level];
		const uint32_t xoffset = (uint32_t)upload.m_xoffset;
		const uint32_t yoffset = (uint32_t)upload.m_yoffset;
		if (xoffset + upload.m_width > dim || yoffset + upload.m_height > dim)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: cube sub-rect out of range (face %u level %u "
				"%ux%u at %u,%u)", upload.m_face, level, upload.m_width,
				upload.m_height, xoffset, yoffset);
			return false;
		}
		uint32_t log2Dim = 0u;
		while ((1u << log2Dim) < dim) { log2Dim++; }
		const uint32_t sourceBpp = uploadFormatBytesPerPixel(upload.m_format, upload.m_type);
		if (sourceBpp == 0u)
		{
			return false;
		}
		uint32_t *face = (uint32_t *)(destination + record->m_faceOffsets[upload.m_face] +
			record->m_levelOffsets[level]);
		for (uint32_t y = 0; y < upload.m_height; y++)
		{
			const uint8_t *row = (const uint8_t *)upload.m_data +
				(size_t)y * upload.m_width * sourceBpp;
			for (uint32_t x = 0; x < upload.m_width; x++)
			{
				uint8_t texel[4];
				if (!expandUploadTexel(upload.m_format, upload.m_type,
					row + (size_t)x * sourceBpp, texel))
				{
					return false;
				}
				// A8B8G8R8 memory order is R,G,B,A: assemble that little-endian word.
				face[swizzledTexelIndex(xoffset + x, yoffset + y, log2Dim)] =
					(uint32_t)texel[0] | ((uint32_t)texel[1] << 8u) |
					((uint32_t)texel[2] << 16u) | ((uint32_t)texel[3] << 24u);
			}
		}
		if (level == record->m_mipLevelsValid && record->m_mipLevelsValid < record->m_levelCount)
		{
			record->m_mipLevelsValid++;
		}
		record->m_dirty = 0;
		// Diagnostics (SgxlOptionsExt::dump_cube): after the last face, dump the whole cube
		// storage so the per-face offsets/contents can be checked from the host.
		if (upload.m_face == 5u && runtime::ext().dump_cube != 0)
		{
			{
				dbg::warnFileWrite("ux0:data/cubedump.raw", "cube storage dump");
				FILE *dumpFile = fopen("ux0:data/cubedump.raw", "wb");
				if (dumpFile != 0)
				{
					const uint32_t total = record->m_cubeFaceBytes * 6u;
					fwrite(destination, 1, total, dumpFile);
					fclose(dumpFile);
					SGXL_LOG_INFO("sgxl: CUBEDUMP bytes=%u faceBytes=%u", total,
						record->m_cubeFaceBytes);
				}
			}
		}
		SGXL_LOG_INFO("sgxl::RenderBackend: cube texture 0x%08X face %u uploaded (%ux%u)",
			texture, upload.m_face, dim, dim);
		return true;
	}
	// Preferred path for format-converting uploads (RGB565 / RGBA4 / RGB5_A1 / RGB888):
	// stage the raw source rows in GPU memory and let the 2D engine convert them into the
	// A8B8G8R8 texture arena (PTLA format copy). Any unsupported case falls back to the
	// CPU conversion below. SgxlOptionsExt::cpu_texupload forces the CPU path.
	if (upload.m_data != 0 && m_uploadStaging.m_valid != 0u && m_driver != 0 &&
		runtime::ext().cpu_texupload == 0)
	{
		uint32_t ptlaSourceFormat = 0xFFFFFFFFu;
		uint32_t sourceBytesPerPixel = 0u;
		switch (upload.m_type)
		{
		case GL_UNSIGNED_SHORT_5_6_5:
			ptlaSourceFormat = EURASIA_PTLA_FORMAT_565RGB;
			sourceBytesPerPixel = 2u;
			break;
		case GL_UNSIGNED_SHORT_4_4_4_4:
			ptlaSourceFormat = EURASIA_PTLA_FORMAT_4444ARGB;
			sourceBytesPerPixel = 2u;
			break;
		case GL_UNSIGNED_SHORT_5_5_5_1:
			ptlaSourceFormat = EURASIA_PTLA_FORMAT_1555ARGB;
			sourceBytesPerPixel = 2u;
			break;
		case GL_UNSIGNED_BYTE:
			if (upload.m_format == GL_RGB)
			{
				ptlaSourceFormat = EURASIA_PTLA_FORMAT_888RGB;
				sourceBytesPerPixel = 3u;
			}
			break;
		default: break;
		}
		if (ptlaSourceFormat != 0xFFFFFFFFu &&
			sourceBytesPerPixel != 0u)
		{
			const uint32_t rowBytes = upload.m_width * sourceBytesPerPixel;
			uint32_t rowsPerBatch = rowBytes != 0u
				? (m_uploadStaging.m_size - 64u) / rowBytes : 0u;
			if (rowsPerBatch > upload.m_height) { rowsPerBatch = upload.m_height; }
			bool converted = rowsPerBatch != 0u && rowBytes <= 0x1FFF;
			const uint32_t levelPitch = record->m_levelPitch[upload.m_level];
			const uint32_t destinationStride = levelPitch & EURASIA_PTLA_SURF_STRIDE_MASK;
			for (uint32_t row = 0; converted && row < upload.m_height; row += rowsPerBatch)
			{
				const uint32_t batchRows = (upload.m_height - row) < rowsPerBatch
					? (upload.m_height - row) : rowsPerBatch;
				// PTLA source-format channel order differs from the GL packed formats; the
				// staged words are swizzled into the layout the 2D engine expects:
				//   565 : hw = B[15:11] G[10:5] R[4:0]      (GL: R[15:11] G[10:5] B[4:0])
				//   4444: hw = A[15:12] B[11:8] G[7:4] R[3:0] (GL: R[15:12] G[11:8] B[7:4] A[3:0])
				//   5551: hw = A[15] B[14:10] G[9:5] R[4:0]   (GL: R[15:11] G[10:6] B[5:1] A[0])
				uint16_t *texels = (uint16_t *)m_uploadStaging.m_cpu;
				const uint32_t texelCount = batchRows * upload.m_width;
				const uint16_t *sourceTexels =
					(const uint16_t *)((const uint8_t *)upload.m_data + (size_t)row * rowBytes);
				if (ptlaSourceFormat == EURASIA_PTLA_FORMAT_565RGB)
				{
					// Direct cached-source -> uncached-staging NEON conversion (one write pass).
					backend::swizzleUpload565(sourceTexels, texels, texelCount);
				}
				else if (ptlaSourceFormat == EURASIA_PTLA_FORMAT_4444ARGB)
				{
					backend::swizzleUpload4444(sourceTexels, texels, texelCount);
				}
				else if (ptlaSourceFormat == EURASIA_PTLA_FORMAT_1555ARGB)
				{
					backend::swizzleUpload5551(sourceTexels, texels, texelCount);
				}
				else
				{
					memcpy(m_uploadStaging.m_cpu,
						(const uint8_t *)upload.m_data + (size_t)row * rowBytes,
						(size_t)batchRows * rowBytes);
				}
				const uint32_t destinationAddress = record->m_deviceAddress +
					record->m_levelOffsets[upload.m_level] +
					(upload.m_yoffset + row) * levelPitch + upload.m_xoffset * 4u;
				if (!m_driver->submitPtlaFormatCopy(m_uploadStaging.m_gpu,
					rowBytes & EURASIA_PTLA_SURF_STRIDE_MASK, ptlaSourceFormat,
					destinationAddress, destinationStride,
					(uint32_t)EURASIA_PTLA_FORMAT_8888ARGB, (int32_t)upload.m_width,
					(int32_t)batchRows))
				{
					converted = false;
					break;
				}
			}
			if (converted)
			{
				record->m_dirty = 0;
				if (upload.m_level == record->m_mipLevelsValid &&
					record->m_mipLevelsValid < record->m_levelCount)
				{
					record->m_mipLevelsValid++;
				}
				static uint32_t s_ptlaUploadLogs = 0u;
				if (s_ptlaUploadLogs < 8u)
				{
					s_ptlaUploadLogs++;
					SGXL_LOG_INFO("sgxl::RenderBackend: texture 0x%08X uploaded via PTLA "
						"(fmt %u -> 8888, %ux%u)", texture, ptlaSourceFormat,
						upload.m_width, upload.m_height);
				}
				return true;
			}
		}
	}
	destination += record->m_levelOffsets[upload.m_level];
	TextureDesc levelDesc = record->m_desc;
	levelDesc.m_width = record->m_levelWidth[upload.m_level];
	levelDesc.m_height = record->m_levelHeight[upload.m_level];
	// Large full-level RGBA8888 uploads: route the cached caller buffer straight into the
	// uncached CDRAM texture arena through the host-copy selector (DMA for 64 KiB..4 MiB;
	// see docs/design/MEMORY_COPY_STRATEGY.md). CPU memcpy into uncached memory is much
	// slower for a 1024x1024 RGBA level; DMA is 2-4x faster there while CPU memcpy remains
	// best for small or non-contiguous uploads.
	if (upload.m_data != 0 && record->m_desc.m_type == GL_UNSIGNED_BYTE &&
		record->m_desc.m_format == GL_RGBA &&
		upload.m_xoffset == 0 && upload.m_yoffset == 0 &&
		upload.m_width == levelDesc.m_width &&
		upload.m_height == levelDesc.m_height &&
		record->m_levelPitch[upload.m_level] == levelDesc.m_width * 4u)
	{
		const uint64_t totalBytes = (uint64_t)levelDesc.m_width * levelDesc.m_height * 4u;
		if (totalBytes >= 64u * 1024u && totalBytes <= 4u * 1024u * 1024u &&
			(totalBytes & 3u) == 0u)
		{
			m_driver->copyHostMemory(destination, upload.m_data, (uint32_t)totalBytes,
				Driver::kMemoryCached, Driver::kMemoryCdram, 0u, 0u);
			record->m_dirty = 0;
			if (upload.m_level == record->m_mipLevelsValid &&
				record->m_mipLevelsValid < record->m_levelCount)
			{
				record->m_mipLevelsValid++;
			}
			return true;
		}
	}
	if (!copyTextureUpload(upload, levelDesc, destination,
		record->m_levelPitch[upload.m_level]))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: texture 0x%08X upload rejected (level %u)",
			texture, upload.m_level);
		return false;
	}
	record->m_dirty = 0;
	if (upload.m_level == record->m_mipLevelsValid &&
		record->m_mipLevelsValid < record->m_levelCount)
	{
		record->m_mipLevelsValid++;
	}
	{
		// Diagnostics (SgxlOptionsExt::dump_textures): dump each uploaded level 0 image with
		// its storage pitch, to compare the stored row layout against what each draw path samples.
		if (runtime::ext().dump_textures != 0 && upload.m_level == 0u)
		{
			char dumpPath[64];
			snprintf(dumpPath, sizeof(dumpPath), "ux0:data/texdump_%08X.raw", texture);
			const uint8_t *bytes = record->m_arenaCpu;
			if (bytes != 0)
			{
				const uint32_t dumpBytes = record->m_levelPitch[0] * record->m_levelHeight[0];
				dbg::warnFileWrite(dumpPath, "texture level-0 dump");
				FILE *dumpFile = fopen(dumpPath, "wb");
				if (dumpFile != 0)
				{
					fwrite(bytes, 1, dumpBytes, dumpFile);
					fclose(dumpFile);
					SGXL_LOG_INFO("sgxl: TEXDUMP 0x%08X pitch=%u %ux%u bytes=%u",
						texture, record->m_levelPitch[0], record->m_desc.m_width,
						record->m_desc.m_height, dumpBytes);
				}
			}
		}
	}
	SGXL_LOG_INFO("sgxl::RenderBackend: texture 0x%08X uploaded %ux%u at %d,%d",
		texture, upload.m_width, upload.m_height, upload.m_xoffset, upload.m_yoffset);
	return true;
}

void RenderBackend::getTextureDesc(Handle texture, TextureDescOut *outDesc)
{
	if (outDesc == 0)
	{
		return;
	}
	zeroBytes(outDesc, sizeof(*outDesc));
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		if (m_textures[i].m_state != 0 && m_textures[i].m_handle == texture)
		{
			memcpy(outDesc->m_desc.controlWords, m_textures[i].m_controlWords,
				sizeof(outDesc->m_desc.controlWords));
			return;
		}
	}
}

#ifdef SGXL_OPTION_VGL_COMPAT
bool RenderBackend::getTextureCpuPointer(Handle texture, void **outData,
	uint32_t *outPitchBytes)
{
	if (outData == 0 || outPitchBytes == 0 || texture == 0)
	{
		return false;
	}
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		const TextureRecord &record = m_textures[i];
		if (record.m_state == 0 || record.m_handle != texture)
		{
			continue;
		}
		if (record.m_arenaCpu == 0 || record.m_desc.m_width == 0)
		{
			return false;
		}
		void *cpu = record.m_arenaCpu;
		if (cpu == 0)
		{
			return false;
		}
		*outData = cpu;
		*outPitchBytes = record.m_pitchBytes;
		return true;
	}
	return false;
}

bool RenderBackend::getTexturePaletteCpuPointer(Handle texture, void **outPalette,
	uint32_t *outEntryCount)
{
	if (outPalette == 0 || outEntryCount == 0 || texture == 0)
	{
		return false;
	}
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		const TextureRecord &record = m_textures[i];
		if (record.m_state == 0 || record.m_handle != texture)
		{
			continue;
		}
		if (record.m_paletteAddress == 0u || record.m_paletteEntryCount == 0u ||
			record.m_arenaCpu == 0)
		{
			return false;
		}
		void *cpu = record.m_arenaCpu;
		if (cpu == 0)
		{
			return false;
		}
		*outPalette = cpu;
		*outEntryCount = record.m_paletteEntryCount;
		return true;
	}
	return false;
}
#endif // SGXL_OPTION_VGL_COMPAT

bool RenderBackend::getTextureInfo(Handle texture, TextureInfo *outInfo)
{
	if (outInfo == 0)
	{
		return false;
	}
	zeroBytes(outInfo, sizeof(*outInfo));
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		if (m_textures[i].m_state == 0 || m_textures[i].m_handle != texture)
		{
			continue;
		}
		outInfo->m_deviceAddress = m_textures[i].m_deviceAddress;
		outInfo->m_sizeBytes = m_textures[i].m_sizeBytes;
		outInfo->m_pitchBytes = m_textures[i].m_pitchBytes;
		outInfo->m_width = m_textures[i].m_desc.m_width;
		outInfo->m_height = m_textures[i].m_desc.m_height;
		outInfo->m_format = m_textures[i].m_desc.m_format;
		memcpy(outInfo->m_controlWords, m_textures[i].m_controlWords,
			sizeof(outInfo->m_controlWords));
		outInfo->m_dirty = m_textures[i].m_dirty;
		return true;
	}
	return false;
}

bool RenderBackend::debugRunMemoryBenchmark(const char *path)
{
	if (m_driver == 0 || path == 0)
	{
		return false;
	}
	struct BenchKind
	{
		const char *m_name;
		uint32_t m_memblockType;
		uint32_t m_heap;
		uint8_t *m_srcCpu;
		uint8_t *m_dstCpu;
		uint32_t m_srcGpu;
		uint32_t m_dstGpu;
		int32_t m_memblock; // kernel memblock for the cached kind (0 = none)
		uint32_t m_available; // heap or memblock allocated and usable
	};
	BenchKind kinds[3] =
	{
		{ "NC", 1u, 0u, 0, 0, 0u, 0u, 0, 0u },
		{ "CDRAM", 2u, 0u, 0, 0, 0u, 0u, 0, 0u },
		{ "CACHED", 0u, 0u, 0, 0, 0u, 0u, 0, 0u }
	};
	const uint32_t kMaxBytes = 16u * 1024u * 1024u;
	bool heapsOk = true;
	for (uint32_t k = 0; k < 3u; k++)
	{
		char heapName[32];
		snprintf(heapName, sizeof(heapName), "sgxl_bench_%s", kinds[k].m_name);
		if (k == 2u)
		{
			// Cached main memory: a plain USER_RW kernel memblock (CPU + DMA only; PTLA is
			// skipped for cached memory because the 2D engine has no cache coherency).
			kinds[k].m_memblock = sceKernelAllocMemBlock(heapName,
				SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, 2u * kMaxBytes + 0x20000u, 0);
			void *base = 0;
			if (kinds[k].m_memblock < 0 ||
				sceKernelGetMemBlockBase(kinds[k].m_memblock, &base) < 0 || base == 0)
			{
				SGXL_LOG_WARN("sgxl::RenderBackend: benchmark heap %s unavailable",
					kinds[k].m_name);
				kinds[k].m_memblock = -1;
				continue;
			}
			kinds[k].m_srcCpu = (uint8_t *)base;
			kinds[k].m_dstCpu = kinds[k].m_srcCpu + kMaxBytes + 0x10000u;
			kinds[k].m_srcGpu = 0u;
			kinds[k].m_dstGpu = 0u;
			kinds[k].m_available = 1u;
			continue;
		}
		if (!m_driver->createGpuHeap(heapName, 2u * kMaxBytes + 0x20000u,
			kinds[k].m_memblockType, 0u, &kinds[k].m_heap))
		{
			// Missing kind: skip its rows.
			SGXL_LOG_WARN("sgxl::RenderBackend: benchmark heap %s unavailable",
				kinds[k].m_name);
			kinds[k].m_heap = 0u;
			continue;
		}
		kinds[k].m_available = 1u;
		uint32_t srcGpu = 0u;
		uint32_t dstGpu = 0u;
		kinds[k].m_srcCpu = (uint8_t *)m_driver->gpuHeapAllocate(kinds[k].m_heap,
			kMaxBytes, 4096u, &srcGpu);
		kinds[k].m_dstCpu = (uint8_t *)m_driver->gpuHeapAllocate(kinds[k].m_heap,
			kMaxBytes, 4096u, &dstGpu);
		kinds[k].m_srcGpu = srcGpu;
		kinds[k].m_dstGpu = dstGpu;
		if (kinds[k].m_srcCpu == 0 || kinds[k].m_dstCpu == 0 || srcGpu == 0u ||
			dstGpu == 0u)
		{
			heapsOk = false;
		}
	}
	dbg::warnFileWrite(path, "memory benchmark CSV");
	FILE *csv = fopen(path, "wb");
	if (csv == 0)
	{
		for (uint32_t k = 0; k < 3u; k++)
		{
			if (kinds[k].m_heap != 0u) { m_driver->destroyGpuHeap(kinds[k].m_heap); }
			if (kinds[k].m_memblock > 0) { sceKernelFreeMemBlock(kinds[k].m_memblock); }
		}
		return false;
	}
	fprintf(csv, "# sgxl memory benchmark: op,path,src,dst,sizeBytes,nanos,mbps,verify\n");
	SGXL_LOG_INFO("sgxl::RenderBackend: memory benchmark started (heapsOk=%u)", heapsOk ? 1u : 0u);
	static const uint32_t kg_sizes[] =
	{
		4096u, 16384u, 65536u, 262144u, 1048576u, 2097152u, 4194304u, 8388608u,
		16777216u
	};
	static const uint32_t kg_sizeCount = sizeof(kg_sizes) / sizeof(kg_sizes[0]);
	// Repeated operation timing: warm up once, then best-of-3 runs with an iteration count
	// that keeps each run at roughly >= 4 MiB of traffic (bounded).
	auto benchLoop = [](uint32_t passes, uint32_t bytes, bool dma, bool ptla, bool fill,
		uint8_t *cpuSrc, uint8_t *cpuDst, uint32_t gpuSrc, uint32_t gpuDst) -> uint64_t
	{
		uint64_t best = 0xFFFFFFFFFFFFFFFFull;
		for (uint32_t run = 0; run < 3u; run++)
		{
			const uint64_t start = time::getProcessTimeUs();
			for (uint32_t i = 0; i < passes; i++)
			{
				if (fill)
				{
					if (ptla)
					{
						(void)gpuSrc; (void)gpuDst;
					}
					else if (dma)
					{
						sceDmacMemset(cpuDst, 0x5A, bytes);
					}
					else
					{
						memset(cpuDst, 0x5A, bytes);
					}
				}
				else
				{
					if (dma)
					{
						sceDmacMemcpy(cpuDst, cpuSrc, bytes);
					}
					else
					{
						memcpy(cpuDst, cpuSrc, bytes);
					}
				}
			}
			(void)ptla;
			const uint64_t elapsedUs = time::getProcessTimeUs() - start;
			const uint64_t nanos = (elapsedUs * 1000ull) / passes;
			if (nanos < best) { best = nanos; }
		}
		return best;
	};
	(void)benchLoop;
	for (uint32_t sizeIndex = 0; sizeIndex < kg_sizeCount; sizeIndex++)
	{
		const uint32_t bytes = kg_sizes[sizeIndex];
		uint32_t passes = (4u * 1024u * 1024u) / bytes;
		if (passes < 4u) { passes = 4u; }
		if (passes > 4096u) { passes = 4096u; }
		const char *sizeName = 0;
		(void)sizeName;
		for (uint32_t srcKind = 0; srcKind < 3u; srcKind++)
		{
			for (uint32_t dstKind = 0; dstKind < 3u; dstKind++)
			{
				BenchKind &src = kinds[srcKind];
				BenchKind &dst = kinds[dstKind];
				if (src.m_available == 0u || dst.m_available == 0u) { continue; }
				// Prepare source/target contents once (CPU).
				memset(src.m_srcCpu, 0x33, bytes);
				memset(dst.m_dstCpu, 0x00, bytes);
				// CPU copy.
				uint64_t nanos = benchLoop(passes, bytes, false, false, false,
					src.m_srcCpu, dst.m_dstCpu, src.m_srcGpu, dst.m_dstGpu);
				bool verify = memcmp(src.m_srcCpu, dst.m_dstCpu, bytes) == 0;
				fprintf(csv, "copy,CPU,%s,%s,%u,%llu,%.2f,%u\n", src.m_name, dst.m_name,
					bytes, (unsigned long long)nanos,
					nanos != 0u ? (double)bytes * 1000.0 / (double)nanos : 0.0,
					verify ? 1u : 0u);
				// DMA copy.
				memset(dst.m_dstCpu, 0x00, bytes);
				nanos = benchLoop(passes, bytes, true, false, false, src.m_srcCpu,
					dst.m_dstCpu, src.m_srcGpu, dst.m_dstGpu);
				verify = memcmp(src.m_srcCpu, dst.m_dstCpu, bytes) == 0;
				fprintf(csv, "copy,DMA,%s,%s,%u,%llu,%.2f,%u\n", src.m_name, dst.m_name,
					bytes, (unsigned long long)nanos,
					nanos != 0u ? (double)bytes * 1000.0 / (double)nanos : 0.0,
					verify ? 1u : 0u);
				// PTLA cannot maintain CPU cache coherency: skip it for cached-memory pairs
				// (the 2D engine reads/writes physical memory behind the cache).
				if (srcKind == 2u || dstKind == 2u)
				{
					continue;
				}
				// PTLA copy (one-row-chunked rectangular surface copy through the 2D engine).
				memset(dst.m_dstCpu, 0x00, bytes);
				{
					const uint32_t width = 1024u;
					const uint32_t height = bytes / (width * 4u);
					uint64_t best = 0xFFFFFFFFFFFFFFFFull;
					for (uint32_t run = 0; run < 3u; run++)
					{
						const uint64_t start = time::getProcessTimeUs();
						for (uint32_t i = 0; i < passes; i++)
						{
							(void)m_driver->submitPtlaCopy(src.m_srcGpu, width * 4u, 0, 0,
								dst.m_dstGpu, width * 4u, 0, 0, (int32_t)width,
								(int32_t)height);
						}
						const uint64_t elapsedUs = time::getProcessTimeUs() - start;
						const uint64_t candidate = (elapsedUs * 1000ull) / passes;
						if (candidate < best) { best = candidate; }
					}
					nanos = best;
				}
				verify = memcmp(src.m_srcCpu, dst.m_dstCpu, bytes) == 0;
				fprintf(csv, "copy,PTLA,%s,%s,%u,%llu,%.2f,%u\n", src.m_name, dst.m_name,
					bytes, (unsigned long long)nanos,
					nanos != 0u ? (double)bytes * 1000.0 / (double)nanos : 0.0,
					verify ? 1u : 0u);
			}
		}
		// Fill operations on every destination kind (CACHED fill is CPU-only in the engine;
		// the benchmark still measures the DMA+cache-sync cost for the record).
		for (uint32_t dstKind = 0; dstKind < 3u; dstKind++)
		{
			BenchKind &dst = kinds[dstKind];
			if (dst.m_available == 0u) { continue; }
			uint64_t nanos = 0u;
			memset(dst.m_dstCpu, 0x00, bytes);
			nanos = benchLoop(passes, bytes, false, false, true, 0, dst.m_dstCpu, 0u,
				dst.m_dstGpu);
			bool verify = true;
			for (uint32_t i = 0; i < bytes; i += 512u)
			{
				if (dst.m_dstCpu[i] != 0x5A) { verify = false; break; }
			}
			fprintf(csv, "fill,CPU,NA,%s,%u,%llu,%.2f,%u\n", dst.m_name, bytes,
				(unsigned long long)nanos,
				nanos != 0u ? (double)bytes * 1000.0 / (double)nanos : 0.0,
				verify ? 1u : 0u);
			memset(dst.m_dstCpu, 0x00, bytes);
			nanos = benchLoop(passes, bytes, true, false, true, 0, dst.m_dstCpu, 0u,
				dst.m_dstGpu);
			verify = true;
			for (uint32_t i = 0; i < bytes; i += 512u)
			{
				if (dst.m_dstCpu[i] != 0x5A) { verify = false; break; }
			}
			fprintf(csv, "fill,DMA,NA,%s,%u,%llu,%.2f,%u\n", dst.m_name, bytes,
				(unsigned long long)nanos,
				nanos != 0u ? (double)bytes * 1000.0 / (double)nanos : 0.0,
				verify ? 1u : 0u);
			// PTLA fill of the same rectangular surface (not for cached destinations: the 2D
			// engine does not maintain CPU cache coherency).
			if (dstKind == 2u)
			{
				continue;
			}
			memset(dst.m_dstCpu, 0x00, bytes);
			{
				const uint32_t width = 1024u;
				const uint32_t height = bytes / (width * 4u);
				uint64_t best = 0xFFFFFFFFFFFFFFFFull;
				for (uint32_t run = 0; run < 3u; run++)
				{
					const uint64_t start = time::getProcessTimeUs();
					for (uint32_t i = 0; i < passes; i++)
					{
						(void)m_driver->submitPtlaFill(dst.m_dstGpu, width * 4u, 0x005A5A5Au,
							0, 0, (int32_t)width, (int32_t)height);
					}
					const uint64_t elapsedUs = time::getProcessTimeUs() - start;
					const uint64_t candidate = (elapsedUs * 1000ull) / passes;
					if (candidate < best) { best = candidate; }
				}
				nanos = best;
			}
			verify = true;
			for (uint32_t i = 0; i < bytes; i += 512u)
			{
				if (dst.m_dstCpu[i] != 0x5Au) { verify = false; break; }
			}
			fprintf(csv, "fill,PTLA,NA,%s,%u,%llu,%.2f,%u\n", dst.m_name, bytes,
				(unsigned long long)nanos,
				nanos != 0u ? (double)bytes * 1000.0 / (double)nanos : 0.0,
				verify ? 1u : 0u);
		}
	}
	fclose(csv);
	for (uint32_t k = 0; k < 2u; k++)
	{
		if (kinds[k].m_heap != 0u)
		{
			m_driver->destroyGpuHeap(kinds[k].m_heap);
			kinds[k].m_heap = 0u;
		}
		if (kinds[k].m_memblock > 0)
		{
			sceKernelFreeMemBlock(kinds[k].m_memblock);
			kinds[k].m_memblock = 0;
		}
	}
	SGXL_LOG_INFO("sgxl::RenderBackend: memory benchmark finished -> %s", path);
	return true;
}

bool RenderBackend::generateMipmaps(Handle texture)
{
	waitPipelineForResourceWrite();
	TextureRecord *record = 0;
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		if (m_textures[i].m_state != 0 && m_textures[i].m_handle == texture)
		{
			record = &m_textures[i];
			break;
		}
	}
	if (record == 0 || record->m_levelCount <= 1u || record->m_arenaCpu == 0)
	{
		return false;
	}
	uint8_t *base = record->m_arenaCpu;
	if (base == 0)
	{
		return false;
	}
	if (record->m_cube != 0u)
	{
		// Cube mip generation (CPU box filter over the swizzled per-face chains). The 2D/PTLA
		// downscaler cannot be used here because the face data is stored Morton-swizzled.
		for (uint32_t face = 0; face < 6u; face++)
		{
			uint32_t *faceBase = (uint32_t *)(base + record->m_faceOffsets[face]);
			for (uint32_t level = 1; level < record->m_levelCount; level++)
			{
				const uint32_t srcDim = record->m_levelWidth[level - 1u];
				const uint32_t dstDim = record->m_levelWidth[level];
				uint32_t srcLog2 = 0u;
				uint32_t dstLog2 = 0u;
				while ((1u << srcLog2) < srcDim) { srcLog2++; }
				while ((1u << dstLog2) < dstDim) { dstLog2++; }
				uint32_t *src = (uint32_t *)((uint8_t *)faceBase +
					record->m_levelOffsets[level - 1u]);
				uint32_t *dst = (uint32_t *)((uint8_t *)faceBase +
					record->m_levelOffsets[level]);
				for (uint32_t y = 0; y < dstDim; y++)
				{
					for (uint32_t x = 0; x < dstDim; x++)
					{
						const uint32_t sx = x * 2u;
						const uint32_t sy = y * 2u;
						uint32_t r = 0u, g = 0u, b = 0u, a = 0u;
						for (uint32_t dy = 0; dy < 2u; dy++)
						{
							for (uint32_t dx = 0; dx < 2u; dx++)
							{
								const uint32_t srcX = (sx + dx) < srcDim ? (sx + dx) : srcDim - 1u;
								const uint32_t srcY = (sy + dy) < srcDim ? (sy + dy) : srcDim - 1u;
								const uint32_t texel = src[swizzledTexelIndex(srcX, srcY, srcLog2)];
								r += texel & 0xFFu;
								g += (texel >> 8u) & 0xFFu;
								b += (texel >> 16u) & 0xFFu;
								a += (texel >> 24u) & 0xFFu;
							}
						}
						dst[swizzledTexelIndex(x, y, dstLog2)] =
							((r / 4u) & 0xFFu) | (((g / 4u) & 0xFFu) << 8u) |
							(((b / 4u) & 0xFFu) << 16u) | (((a / 4u) & 0xFFu) << 24u);
					}
				}
			}
		}
		record->m_mipLevelsValid = record->m_levelCount;
		SGXL_LOG_INFO("sgxl::RenderBackend: cube texture 0x%08X mipmaps generated on CPU "
			"(%u levels)", texture, record->m_levelCount);
		return true;
	}
	// Preferred path: generate the levels on the 2D engine as repeated 0.5x PTLA downscale
	// blits (the accessible 2D hardware; PVR's HWTQ mipgen performs the same per-level
	// downscale passes). Requirements: power-of-two dimensions and the contiguous level
	// layout used by the backend. SgxlOptionsExt::cpu_mipgen forces the CPU box filter.
	bool generatedOn2D = false;
	{
		const uint32_t width = record->m_desc.m_width;
		const uint32_t height = record->m_desc.m_height;
		const bool pow2 = width != 0u && height != 0u &&
			((width & (width - 1u)) == 0u) && ((height & (height - 1u)) == 0u);
		if (runtime::ext().cpu_mipgen == 0 && pow2 && m_driver != 0 &&
			record->m_deviceAddress != 0u)
		{
			generatedOn2D = m_driver->generateMipmaps2D(record->m_deviceAddress,
				record->m_levelOffsets, record->m_levelPitch, record->m_levelWidth,
				record->m_levelHeight, record->m_levelCount);
		}
	}
	if (generatedOn2D)
	{
		record->m_mipLevelsValid = record->m_levelCount;
		SGXL_LOG_INFO("sgxl::RenderBackend: texture 0x%08X mipmaps generated by the 2D "
			"engine (%u levels)", texture, record->m_levelCount);
		return true;
	}
	// CPU box filter: each level's pixel is the average of the 2x2 block at the next
	// larger level (A8B8G8R8, 4 bytes/pixel, levels stored consecutively).
	for (uint32_t level = 1; level < record->m_levelCount; level++)
	{
		const uint32_t sourceWidth = record->m_levelWidth[level - 1u];
		const uint32_t sourceHeight = record->m_levelHeight[level - 1u];
		const uint32_t sourcePitch = record->m_levelPitch[level - 1u];
		const uint32_t width = record->m_levelWidth[level];
		const uint32_t height = record->m_levelHeight[level];
		const uint32_t pitch = record->m_levelPitch[level];
		const uint8_t *source = base + record->m_levelOffsets[level - 1u];
		uint8_t *destination = base + record->m_levelOffsets[level];
		for (uint32_t y = 0; y < height; y++)
		{
			for (uint32_t x = 0; x < width; x++)
			{
				const uint32_t sx = x * 2u;
				const uint32_t sy = y * 2u;
				uint32_t sum[4] = { 0u, 0u, 0u, 0u };
				uint32_t samples = 0u;
				for (uint32_t dy = 0; dy < 2u; dy++)
				{
					const uint32_t py = sy + dy;
					if (py >= sourceHeight) { continue; }
					for (uint32_t dx = 0; dx < 2u; dx++)
					{
						const uint32_t px = sx + dx;
						if (px >= sourceWidth) { continue; }
						const uint8_t *texel = source + py * sourcePitch + px * 4u;
						sum[0] += texel[0];
						sum[1] += texel[1];
						sum[2] += texel[2];
						sum[3] += texel[3];
						samples++;
					}
				}
				uint8_t *out = destination + y * pitch + x * 4u;
				if (samples == 0u) { samples = 1u; }
				out[0] = (uint8_t)(sum[0] / samples);
				out[1] = (uint8_t)(sum[1] / samples);
				out[2] = (uint8_t)(sum[2] / samples);
				out[3] = (uint8_t)(sum[3] / samples);
			}
		}
	}
	record->m_mipLevelsValid = record->m_levelCount;
	SGXL_LOG_INFO("sgxl::RenderBackend: texture 0x%08X mipmaps generated (%u levels)",
		texture, record->m_levelCount);
	return true;
}

Handle RenderBackend::createProgram(const ProgramDesc &desc)
{
	if (m_initialized == 0)
	{
		return 0;
	}
	const uint32_t vertexSize = desc.m_vertexBinary != 0 ? desc.m_vertexBinarySize : 0;
	const uint32_t fragmentSize = desc.m_fragmentBinary != 0 ? desc.m_fragmentBinarySize : 0;
	const uint32_t needed = vertexSize + fragmentSize;
	if (needed > kg_programPoolBytes - m_programPoolUsed)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: program pool exhausted (%u bytes needed)",
			needed);
		return 0;
	}
	for (uint32_t i = 0; i < kg_maxPrograms; i++)
	{
		if (m_programs[i].m_state != 0)
		{
			continue;
		}
		ProgramRecord &program = m_programs[i];
		zeroBytes(&program, sizeof(program));
		program.m_handle = nextHandle();
		program.m_vertexOffset = vertexSize != 0 ? m_programPoolUsed : 0;
		program.m_vertexSize = vertexSize;
		if (vertexSize != 0)
		{
			memcpy(m_programPool + m_programPoolUsed, desc.m_vertexBinary, vertexSize);
			m_programPoolUsed += vertexSize;
		}
		program.m_fragmentOffset = fragmentSize != 0 ? m_programPoolUsed : 0;
		program.m_fragmentSize = fragmentSize;
		if (fragmentSize != 0)
		{
			memcpy(m_programPool + m_programPoolUsed, desc.m_fragmentBinary, fragmentSize);
			m_programPoolUsed += fragmentSize;
		}
		program.m_fragmentUniformOffset = desc.m_fragmentUniformOffset;
		program.m_vertexProgramId = 0xFFFFFFFFu;
		program.m_fragmentProgramId = 0xFFFFFFFFu;
		// Offsets are relative to the program pool, so offset 0 is valid for the first
		// program; presence is described by the binary sizes, never by the offsets.
		if (m_defaultProviderReady != 0 && m_defaultProvider != 0 &&
			program.m_vertexSize != 0 && program.m_fragmentSize != 0)
		{
			uint32_t vertexId = 0xFFFFFFFFu;
			uint32_t fragmentId = 0xFFFFFFFFu;
			if (registerProgramPairWithProvider(m_defaultProvider,
					m_programPool + program.m_vertexOffset, vertexSize,
					m_programPool + program.m_fragmentOffset, fragmentSize,
					&vertexId, &fragmentId))
			{
				program.m_vertexProgramId = vertexId;
				program.m_fragmentProgramId = fragmentId;
				SGXL_LOG_INFO("sgxl::RenderBackend: program pair registered (vs=%u fs=%u)",
					vertexId, fragmentId);
			}
			else
			{
				SGXL_LOG_WARN("sgxl::RenderBackend: ProgramLayer registration failed; "
					"draw submissions will be skipped");
			}
		}

		// Diagnostics (SgxlOptionsExt::dump_gxp): dump the registered GXP binaries so the
		// PC-side SDK tool psp2shaderperf can decode the actual USSE code (first 16 programs).
		{
			static uint32_t s_gxpDumpCount = 0u;
			if (runtime::ext().dump_gxp != 0 && s_gxpDumpCount < 16u &&
				program.m_vertexSize != 0 && program.m_fragmentSize != 0)
			{
				char name[64];
				FILE *out;
				snprintf(name, sizeof(name), "ux0:data/sgxl_gxp_%u_v.bin",
					(unsigned)s_gxpDumpCount);
				dbg::warnFileWrite(name, "vertex GXP dump");
				out = fopen(name, "wb");
				if (out != 0)
				{
					fwrite(m_programPool + program.m_vertexOffset, 1,
						program.m_vertexSize, out);
					fclose(out);
				}
				snprintf(name, sizeof(name), "ux0:data/sgxl_gxp_%u_f.bin",
					(unsigned)s_gxpDumpCount);
				dbg::warnFileWrite(name, "fragment GXP dump");
				out = fopen(name, "wb");
				if (out != 0)
				{
					fwrite(m_programPool + program.m_fragmentOffset, 1,
						program.m_fragmentSize, out);
					fclose(out);
				}
				s_gxpDumpCount++;
			}
		}

		program.m_state = 1;
		SGXL_LOG_INFO("sgxl::RenderBackend: program 0x%08X registered (vs %u B, fs %u B)",
			program.m_handle, vertexSize, fragmentSize);
		return program.m_handle;
	}
	return 0;
}

void RenderBackend::destroyProgram(Handle program)
{
	for (uint32_t i = 0; i < kg_maxPrograms; i++)
	{
		if (m_programs[i].m_state != 0 && m_programs[i].m_handle == program)
		{
			bool referenced = false;
			for (uint32_t d = 0; d < m_drawCount && !referenced; d++)
			{
				referenced = m_draws[d].m_program == program;
			}
			if (referenced)
			{
				flushPendingDrawsForRelease();
			}
			m_programs[i].m_state = 0;
			if (m_boundProgram == program)
			{
				m_boundProgram = 0;
			}
			return;
		}
	}
}

void RenderBackend::captureFrameSurface()
{
	if (m_frameSurfaceCaptured != 0u)
	{
		return;
	}
	m_frameSurfaceCaptured = 1u;
	m_frameSurfaceIsFramebuffer = 0u;
	m_frameSurfaceAddress = 0u;
	m_frameSurfaceWidth = 0u;
	m_frameSurfaceHeight = 0u;
	m_frameSurfacePitch = 0u;
	m_frameSurfaceColorFormat = 0u;
	m_frameSurfaceMsaaMode = m_msaaMode;
	m_frameDepthValid = 0u;
	m_frameDepthAddress = 0u;
	m_frameDepthZlsControl = 0u;
	// The frame surface is the surface of the FIRST recorded draw, not the live binding: a
	// flush triggered by a framebuffer change happens after glBindFramebuffer, so the live
	// binding can already be the next target (mixing/incorrect RT selection).
	uint32_t firstFramebuffer = m_boundFramebuffer;
	if (m_drawCount > 0u && m_draws[0].m_framebuffer != firstFramebuffer)
	{
		firstFramebuffer = m_draws[0].m_framebuffer;
	}
	const FramebufferRecord *framebuffer = 0;
	if (firstFramebuffer != 0u)
	{
		for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
		{
			if (m_framebuffers[i].m_state != 0 && m_framebuffers[i].m_handle == firstFramebuffer)
			{
				framebuffer = &m_framebuffers[i];
				break;
			}
		}
	}
	if (framebuffer == 0 || framebuffer->m_surfaceValid == 0u)
	{
		// Default (display) surface: fill the snapshot so ProgramLayer builds the bundle for
		// the display target even when the live binding is already an FBO.
		m_frameSurfaceAddress = m_display != 0 ? m_display->getBackBufferGpuAddress() : 0u;
		m_frameSurfaceWidth = m_width;
		m_frameSurfaceHeight = m_height;
		m_frameSurfacePitch = m_display != 0 ? m_display->getPitch() : 0u;
		m_frameSurfaceColorFormat = 0u;
	}
	if (framebuffer != 0 && framebuffer->m_surfaceValid != 0u)
	{
		m_frameSurfaceIsFramebuffer = 1u;
		m_frameSurfaceAddress = framebuffer->m_surfaceAddress;
		m_frameSurfaceWidth = framebuffer->m_surfaceWidth;
		m_frameSurfaceHeight = framebuffer->m_surfaceHeight;
		m_frameSurfacePitch = framebuffer->m_surfaceStridePixels;
		m_frameSurfaceColorFormat = framebuffer->m_surfaceColorFormat;
		m_frameSurfaceMsaaMode = framebuffer->m_msaaMode;
		if (framebuffer->m_depthValid != 0u)
		{
			m_frameDepthValid = 1u;
			m_frameDepthAddress = framebuffer->m_depthGpu;
			m_frameDepthZlsControl = framebuffer->m_depthZlsControl;
		}
	}

}

int RenderBackend::debugSampleBoundFramebuffer(uint32_t x, uint32_t y, uint32_t *outArgb)
{
	if (outArgb == 0)
	{
		return -1;
	}
	const FramebufferRecord *framebuffer = getBoundFramebufferRecord();
	if (framebuffer == 0 || framebuffer->m_surfaceValid == 0u)
	{
		return -2;
	}
	if (framebuffer->m_surfaceCpu == 0 || x >= framebuffer->m_surfaceWidth ||
		y >= framebuffer->m_surfaceHeight)
	{
		return -3;
	}
	const uint8_t *src = framebuffer->m_surfaceCpu;
	if (src == 0)
	{
		return -8;
	}
	const uint32_t strideBytes = framebuffer->m_surfaceStridePixels * 4u;
	const uint8_t *pixel = src + (size_t)y * (size_t)strideBytes + (size_t)x * 4u;
	*outArgb = ((uint32_t)pixel[3] << 24) | ((uint32_t)pixel[2] << 16) |
		((uint32_t)pixel[1] << 8) | (uint32_t)pixel[0];
	return 0;
}

int RenderBackend::debugPtlaFill(uint32_t fillWord)
{
	if (m_display == 0 || m_driver == 0)
	{
		return -1;
	}
	const uint32_t gpuAddress = m_display->getBackBufferGpuAddress();
	const uint32_t pitchBytes = m_display->getPitch() * 4u;
	const uint32_t width = m_display->getWidth();
	const uint32_t height = m_display->getHeight();
	if (gpuAddress == 0 || width == 0 || height == 0)
	{
		return -2;
	}
	if (!m_driver->submitPtlaFill(gpuAddress, pitchBytes, fillWord, 0, 0,
		(int32_t)width, (int32_t)height))
	{
		return -3;
	}
	return 0;
}

// ---------------------------------------------------------------------------
// Colour readback conversion helpers (RGBA8 / F16 FBO surfaces and display).
// ---------------------------------------------------------------------------
namespace {

enum ReadbackSourceKind
{
	kReadbackSourceA8B8G8R8 = 0,
	kReadbackSourceF16 = 1,
	kReadbackSourceU8R = 3
};

float readbackHalfToFloat(uint16_t half)
{
	const uint32_t sign = ((uint32_t)half >> 15u) & 1u;
	const uint32_t exponent = ((uint32_t)half >> 10u) & 0x1Fu;
	const uint32_t mantissa = (uint32_t)half & 0x3FFu;
	uint32_t bits = 0u;
	if (exponent == 0u)
	{
		if (mantissa == 0u)
		{
			bits = sign << 31u;
		}
		else
		{
			// Subnormal half: normalize the mantissa.
			uint32_t m = mantissa;
			uint32_t e = 127u - 15u + 1u;
			while ((m & 0x400u) == 0u)
			{
				m <<= 1u;
				e--;
			}
			m &= 0x3FFu;
			bits = (sign << 31u) | (e << 23u) | (m << 13u);
		}
	}
	else if (exponent == 0x1Fu)
	{
		bits = (sign << 31u) | 0x7F800000u | (mantissa << 13u);
	}
	else
	{
		bits = (sign << 31u) | ((exponent - 15u + 127u) << 23u) | (mantissa << 13u);
	}
	float value = 0.0f;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

uint16_t readbackFloatToHalf(float value)
{
	uint32_t bits = 0u;
	memcpy(&bits, &value, sizeof(bits));
	const uint32_t sign = (bits >> 16u) & 0x8000u;
	const int32_t exponent = (int32_t)((bits >> 23u) & 0xFFu) - 127;
	uint32_t mantissa = bits & 0x7FFFFFu;
	if (exponent > 15)
	{
		return (uint16_t)(sign | 0x7C00u); // infinity
	}
	if (exponent < -14)
	{
		if (exponent < -24)
		{
			return (uint16_t)sign;
		}
		mantissa |= 0x800000u;
		const uint32_t shift = (uint32_t)(-14 - exponent) + 13u;
		uint32_t rounded = mantissa >> shift;
		if ((mantissa >> (shift - 1u)) & 1u) { rounded++; }
		return (uint16_t)(sign | rounded);
	}
	uint32_t roundedMantissa = mantissa + 0x1000u;
	if (roundedMantissa & 0x800000u)
	{
		roundedMantissa = 0u;
		if (exponent + 1 > 15)
		{
			return (uint16_t)(sign | 0x7C00u);
		}
		return (uint16_t)(sign | ((uint32_t)(exponent + 1 + 15) << 10u) |
			(roundedMantissa >> 13u));
	}
	return (uint16_t)(sign | ((uint32_t)(exponent + 15) << 10u) |
		(roundedMantissa >> 13u));
}

uint8_t readbackClampByte(float value)
{
	if (value <= 0.0f) { return 0u; }
	if (value >= 1.0f) { return 255u; }
	return (uint8_t)(value * 255.0f + 0.5f);
}

void readbackWriteRow(const uint8_t *source, uint32_t sourceKind, uint32_t width,
	uint32_t type, uint8_t *destination, uint32_t destinationRowBytes)
{
	(void)destinationRowBytes;
	const uint32_t destinationBpp = type == GL_FLOAT ? 16u
		: ((type == GL_HALF_FLOAT_OES || type == GL_HALF_FLOAT) ? 8u : 4u);
	if (type == GL_UNSIGNED_BYTE && sourceKind == kReadbackSourceA8B8G8R8)
	{
		memcpy(destination, source, (size_t)width * 4u);
		return;
	}
	for (uint32_t x = 0u; x < width; x++)
	{
		float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
		uint16_t sourceHalf[4] = { 0u, 0u, 0u, 0u };
		if (sourceKind == kReadbackSourceF16)
		{
			memcpy(sourceHalf, source + (size_t)x * 8u, 8u);
			r = readbackHalfToFloat(sourceHalf[0]);
			g = readbackHalfToFloat(sourceHalf[1]);
			b = readbackHalfToFloat(sourceHalf[2]);
			a = readbackHalfToFloat(sourceHalf[3]);
		}
		else if (sourceKind == kReadbackSourceU8R)
		{
			r = (float)source[x] * (1.0f / 255.0f);
			g = 0.0f;
			b = 0.0f;
			a = 1.0f;
		}
		else
		{
			const uint8_t *pixel = source + (size_t)x * 4u;
			r = (float)pixel[0] * (1.0f / 255.0f);
			g = (float)pixel[1] * (1.0f / 255.0f);
			b = (float)pixel[2] * (1.0f / 255.0f);
			a = (float)pixel[3] * (1.0f / 255.0f);
		}
		uint8_t *dst = destination + (size_t)x * destinationBpp;
		if (type == GL_FLOAT)
		{
			const float values[4] = { r, g, b, a };
			memcpy(dst, values, 16u);
		}
		else if (type == GL_HALF_FLOAT_OES || type == GL_HALF_FLOAT)
		{
			uint16_t values[4] = { sourceHalf[0], sourceHalf[1], sourceHalf[2], sourceHalf[3] };
			if (sourceKind != kReadbackSourceF16)
			{
				values[0] = readbackFloatToHalf(r);
				values[1] = readbackFloatToHalf(g);
				values[2] = readbackFloatToHalf(b);
				values[3] = readbackFloatToHalf(a);
			}
			memcpy(dst, values, 8u);
		}
		else
		{
			uint8_t values[4] = { readbackClampByte(r), readbackClampByte(g),
				readbackClampByte(b), readbackClampByte(a) };
			memcpy(dst, values, 4u);
		}
	}
}

} // namespace

bool RenderBackend::readDrawBufferPixels(const ReadPixelsDesc &desc)
{
	if (m_initialized == 0 || m_driver == 0 || m_display == 0 || desc.m_pixels == 0 ||
		desc.m_width == 0 || desc.m_height == 0 ||
		desc.m_format != GL_RGBA || desc.m_type != GL_UNSIGNED_BYTE)
	{
		return false;
	}
	m_driver->finish();

	// Off-screen draw target: read the bound framebuffer's colour surface from the arena.
	FramebufferRecord *framebuffer = 0;
	for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
	{
		if (m_framebuffers[i].m_state != 0 && m_framebuffers[i].m_handle == m_boundFramebuffer)
		{
			framebuffer = &m_framebuffers[i];
			break;
		}
	}
	if (framebuffer != 0 && framebuffer->m_surfaceValid != 0u &&
		framebuffer->m_surfaceCpu != 0)
	{
		const uint32_t width = framebuffer->m_surfaceWidth;
		const uint32_t height = framebuffer->m_surfaceHeight;
		const bool u8rSurface = framebuffer->m_surfaceColorFormat == 3u;
		const uint32_t sourceBpp = u8rSurface ? 1u : 4u;
		const uint32_t pitchBytes = framebuffer->m_surfaceStridePixels * sourceBpp;
		if (desc.m_x < 0 || desc.m_y < 0 ||
			(uint32_t)(desc.m_x + (int32_t)desc.m_width) > width ||
			(uint32_t)(desc.m_y + (int32_t)desc.m_height) > height)
		{
			return false;
		}
		const uint8_t *source = framebuffer->m_surfaceCpu;
		if (source == 0)
		{
			return false;
		}
		const uint32_t rowBytes = desc.m_width * 4u;
		const uint32_t destinationRowBytes = desc.m_rowLength != 0
			? desc.m_rowLength : rowBytes;
		uint8_t *destination = (uint8_t *)desc.m_pixels;
		for (uint32_t row = 0; row < desc.m_height; row++)
		{
			// GL window rows are bottom-up; surface memory is top-down.
			const int32_t glY = desc.m_y + (int32_t)row;
			const uint32_t memoryRow = height - 1u - (uint32_t)glY;
			const uint8_t *src = source + (size_t)memoryRow * pitchBytes +
				(size_t)desc.m_x * sourceBpp;
			if (u8rSurface)
			{
				// Expand the U8_R target to RGBA8 (R,0,0,255); the front end then applies the
				// requested GL_RED/GL_RGBA readback format conversion.
				uint8_t *dst = destination + (size_t)row * destinationRowBytes;
				for (uint32_t x = 0; x < desc.m_width; x++)
				{
					dst[x * 4u + 0u] = src[x];
					dst[x * 4u + 1u] = 0u;
					dst[x * 4u + 2u] = 0u;
					dst[x * 4u + 3u] = 0xFFu;
				}
			}
			else
			{
				memcpy(destination + (size_t)row * destinationRowBytes, src, rowBytes);
			}
		}
		return true;
	}

	// Default framebuffer: the current back buffer is the draw target being rendered into.
	void *cpuBuffer = m_display->getBufferCpuAddress(m_display->getBackBufferIndex());
	if (cpuBuffer == 0 || m_display->getPitch() == 0)
	{
		return false;
	}
	return convertA8B8G8R8ToRgba8(cpuBuffer, m_display->getPitch(), desc.m_x, desc.m_y,
		desc.m_width, desc.m_height, desc.m_pixels, desc.m_rowLength,
		desc.m_packAlignment, m_display->getWidth(), m_display->getHeight());
}

bool RenderBackend::readFramebufferPixels(uint32_t framebuffer, const ReadPixelsDesc &desc)
{
	const bool ubyteOutput = desc.m_type == GL_UNSIGNED_BYTE;
	const bool floatOutput = desc.m_type == GL_FLOAT;
	const bool halfOutput = desc.m_type == GL_HALF_FLOAT_OES || desc.m_type == GL_HALF_FLOAT;
	if (framebuffer == 0 || desc.m_format != GL_RGBA ||
		(!ubyteOutput && !floatOutput && !halfOutput) ||
		desc.m_pixels == 0 || desc.m_width == 0 || desc.m_height == 0)
	{
		return false;
	}
	for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
	{
		const FramebufferRecord &fb = m_framebuffers[i];
		if (fb.m_state == 0 || fb.m_handle != framebuffer)
		{
			continue;
		}
		const uint32_t textureHandle = fb.m_desc.m_colorTexture;
		for (uint32_t t = 0; t < kg_maxTextures; t++)
		{
			const TextureRecord &texture = m_textures[t];
			if (texture.m_state == 0 || texture.m_handle != textureHandle ||
				texture.m_deviceAddress == 0 || texture.m_pitchBytes == 0)
			{
				continue;
			}
			const uint32_t width = texture.m_desc.m_width;
			const uint32_t height = texture.m_desc.m_height;
			const uint32_t internalFormat = texture.m_desc.m_internalFormat;
			const bool u8rTexture = internalFormat == GL_RED || internalFormat == GL_R8;
			// RGBA16F/RGBA32F/RGB16F/RGB32F FBO targets use native F16F16F16F16 storage
			// (8 bytes per texel, memory order R,G,B,A halves, rows padded to 8 texels).
			const bool floatTexture = !u8rTexture &&
				(internalFormat == GL_RGBA16F || internalFormat == GL_RGB16F ||
				 internalFormat == GL_RGBA32F || internalFormat == GL_RGB32F ||
				 internalFormat == GL_HALF_FLOAT_OES ||
				 texture.m_pitchBytes == ((width + 7u) & ~7u) * 8u);
			const uint32_t expectedPitch = u8rTexture ? ((width + 7u) & ~7u)
				: (floatTexture ? ((width + 7u) & ~7u) * 8u : width * 4u);
			if (texture.m_pitchBytes != expectedPitch ||
				desc.m_x < 0 || desc.m_y < 0 ||
				(uint32_t)(desc.m_x + (int32_t)desc.m_width) > width ||
				(uint32_t)(desc.m_y + (int32_t)desc.m_height) > height)
			{
				return false;
			}
			const uint8_t *source = texture.m_arenaCpu;
			if (source == 0)
			{
				return false;
			}
			const uint32_t destinationBpp = floatOutput ? 16u : (halfOutput ? 8u : 4u);
			const uint32_t defaultRowBytes = desc.m_width * destinationBpp;
			const uint32_t destinationRowBytes = desc.m_rowLength != 0
				? desc.m_rowLength : defaultRowBytes;
			uint8_t *destination = (uint8_t *)desc.m_pixels;
			const uint32_t sourceKind = floatTexture ? (uint32_t)kReadbackSourceF16
				: (u8rTexture ? (uint32_t)kReadbackSourceU8R : (uint32_t)kReadbackSourceA8B8G8R8);
			for (uint32_t row = 0; row < desc.m_height; row++)
			{
				// GL window rows are bottom-up; the texture surface memory is top-down.
				const int32_t glY = desc.m_y + (int32_t)row;
				const uint32_t memoryRow = height - 1u - (uint32_t)glY;
				const uint8_t *src = source + (size_t)memoryRow * texture.m_pitchBytes +
					(size_t)desc.m_x * (floatTexture ? 8u : (u8rTexture ? 1u : 4u));
				uint8_t *dst = destination + (size_t)row * destinationRowBytes;
				readbackWriteRow(src, sourceKind, desc.m_width, desc.m_type, dst,
					destinationRowBytes);
			}
			return true;
		}
		return false;
	}
	return false;
}

int RenderBackend::debugPtlaCopyFill(uint32_t fillWord, uint32_t *outSourceCentre,
	uint32_t *outDestinationCentre)
{
	if (m_display == 0 || m_driver == 0 || outSourceCentre == 0 ||
		outDestinationCentre == 0)
	{
		return -1;
	}
	const uint32_t bufferCount = m_display->getBufferCount();
	if (bufferCount < 2u)
	{
		return -2;
	}
	const uint32_t sourceIndex = m_display->getBackBufferIndex();
	const uint32_t destinationIndex = (sourceIndex + 1u) % bufferCount;
	void *sourceCpu = m_display->getBufferCpuAddress(sourceIndex);
	void *destinationCpu = m_display->getBufferCpuAddress(destinationIndex);
	const uint32_t width = m_display->getWidth();
	const uint32_t height = m_display->getHeight();
	const uint32_t pitchBytes = m_display->getPitch() * 4u;
	if (sourceCpu == 0 || destinationCpu == 0 || width == 0 || height == 0)
	{
		return -3;
	}
	// Identity-mapped CDRAM: CPU address == GPU address for display surfaces.
	const uint32_t sourceGpu = (uint32_t)(uintptr_t)sourceCpu;
	const uint32_t destinationGpu = (uint32_t)(uintptr_t)destinationCpu;
	if (!m_driver->submitPtlaFill(sourceGpu, pitchBytes, fillWord, 0, 0,
		(int32_t)width, (int32_t)height))
	{
		return -4;
	}
	if (!m_driver->submitPtlaCopy(sourceGpu, pitchBytes, 0, 0, destinationGpu,
		pitchBytes, 0, 0, (int32_t)width, (int32_t)height))
	{
		return -5;
	}
	const uint32_t centreX = width / 2u;
	const uint32_t centreY = height / 2u;
	*outSourceCentre = *(const uint32_t *)((const uint8_t *)sourceCpu +
		(size_t)centreY * pitchBytes + (size_t)centreX * 4u);
	*outDestinationCentre = *(const uint32_t *)((const uint8_t *)destinationCpu +
		(size_t)centreY * pitchBytes + (size_t)centreX * 4u);
	return 0;
}

namespace {
// Resolve a framebuffer handle (0 = default display) to a 32-bpp PTLA-copyable surface.
struct BlitSurface
{
	uint32_t m_deviceAddress;
	uint32_t m_strideBytes;
	uint32_t m_width;
	uint32_t m_height;
	bool m_valid;
};
} // namespace

bool RenderBackend::getDefaultTextureInfo(TextureInfo *outInfo)
{
	if (outInfo == 0)
	{
		return false;
	}
	if (m_defaultTextureValid == 0u)
	{
		TextureDesc desc;
		memset(&desc, 0, sizeof(desc));
		desc.m_target = GL_TEXTURE_2D;
		desc.m_format = GL_RGBA;
		desc.m_internalFormat = GL_RGBA;
		desc.m_type = GL_UNSIGNED_BYTE;
		desc.m_width = 8u;
		desc.m_height = 8u;
		desc.m_levels = 1u;
		m_defaultTexture = createTexture(desc);
		if (m_defaultTexture == 0)
		{
			return false;
		}
		uint8_t white[8u * 8u * 4u];
		for (uint32_t i = 0u; i < 8u * 8u; i++)
		{
			white[i * 4u + 0u] = 255u;
			white[i * 4u + 1u] = 255u;
			white[i * 4u + 2u] = 255u;
			white[i * 4u + 3u] = 255u;
		}
		TextureUploadDesc upload;
		memset(&upload, 0, sizeof(upload));
		upload.m_level = 0u;
		upload.m_width = 8u;
		upload.m_height = 8u;
		upload.m_format = desc.m_format;
		upload.m_type = desc.m_type;
		upload.m_data = white;
		if (!updateTexture(m_defaultTexture, upload))
		{
			return false;
		}
		m_defaultTextureValid = 1u;
		SGXL_LOG_INFO("sgxl::RenderBackend: unbound-sampler white placeholder texture 0x%08X",
			m_defaultTexture);
	}
	return getTextureInfo(m_defaultTexture, outInfo);
}

void RenderBackend::patchConstantTextureRefs(uint32_t count, const uint32_t *dataWords,
	const uint32_t *textureWords, const uint32_t *textureHandles,
	uint32_t blockWords, uint32_t *block)
{
	if (dataWords == 0 || textureWords == 0 || textureHandles == 0 || block == 0)
	{
		return;
	}
	for (uint32_t i = 0; i < count && i < 64u; i++)
	{
		const uint32_t unit = textureWords[i] >> 2u;
		const uint32_t controlWord = textureWords[i] & 3u;
		if (dataWords[i] >= blockWords)
		{
			continue;
		}
		TextureInfo info;
		bool resolved = unit < kg_maxTextureUnits &&
			getTextureInfo(textureHandles[unit], &info);
		if (!resolved && !getDefaultTextureInfo(&info))
		{
			continue;
		}
		block[dataWords[i]] = info.m_controlWords[controlWord];
	}
}

bool RenderBackend::gatherFragmentTextureState(uint32_t inputCount,
	const uint32_t *inputSampled, const uint32_t *inputTextureIndices,
	const uint32_t *inputIteratorBits, const uint32_t *inputSamplerBits,
	const uint32_t *inputWords, uint32_t legacySamplerCount,
	const uint32_t *legacyTextureIndices, const uint32_t *legacySamplerBits,
	const uint32_t *legacyIteratorBits, const uint32_t *legacyInputWords,
	const uint32_t *textureHandles, uint32_t textureUnitLimit,
	FragmentTextureStateInput &out, uint32_t controlWords[64])
{
	zeroBytes(&out, sizeof(out));
	zeroBytes(controlWords, 64u * sizeof(uint32_t));
	uint32_t gathered = 0u;
	if (inputCount != 0u)
	{
		out.m_inputCount = inputCount > 32u ? 32u : inputCount;
		for (uint32_t inputIndex = 0; inputIndex < out.m_inputCount; inputIndex++)
		{
			out.m_inputSampled[inputIndex] = inputSampled[inputIndex];
			out.m_inputIteratorBits[inputIndex] = inputIteratorBits[inputIndex];
			out.m_inputSamplerBits[inputIndex] = inputSamplerBits[inputIndex];
			out.m_inputWords[inputIndex] = inputWords[inputIndex];
			if (inputSampled[inputIndex] == 0u)
			{
				continue;
			}
			const uint32_t unit = inputTextureIndices[inputIndex];
			TextureInfo info;
			if (unit >= textureUnitLimit || !getTextureInfo(textureHandles[unit], &info))
			{
				// Unbound/invalid sampler: use the white placeholder instead of skipping the
				// whole texture-state block (a missing block faults the GPU).
				SGXL_LOG_WARN("sgxl: unbound sampler input=%u unit=%u handle=%u; using white "
					"placeholder", inputIndex, unit,
					unit < textureUnitLimit ? textureHandles[unit] : 0u);
				if (!getDefaultTextureInfo(&info))
				{
					return false;
				}
			}
			if (gathered >= 16u)
			{
				return false;
			}
			memcpy(&controlWords[gathered * 4u], info.m_controlWords,
				4u * sizeof(uint32_t));
			gathered++;
		}
		out.m_textureControlWords = controlWords;
		return true;
	}
	if (legacySamplerCount == 0u || legacySamplerCount > 16u)
	{
		return false;
	}
	out.m_samplerCount = legacySamplerCount;
	for (uint32_t sampler = 0; sampler < legacySamplerCount; sampler++)
	{
		out.m_samplerBits[sampler] = legacySamplerBits[sampler];
		out.m_iteratorBits[sampler] = legacyIteratorBits[sampler];
		out.m_iteratorDataWord[sampler] = legacyInputWords[sampler];
		const uint32_t unit = legacyTextureIndices[sampler];
		TextureInfo info;
		if (unit >= textureUnitLimit || !getTextureInfo(textureHandles[unit], &info))
		{
			SGXL_LOG_WARN("sgxl: unbound sampler (legacy) unit=%u handle=%u; using white "
				"placeholder", unit, unit < textureUnitLimit ? textureHandles[unit] : 0u);
			if (!getDefaultTextureInfo(&info))
			{
				return false;
			}
		}
		if (gathered >= 16u)
		{
			return false;
		}
		memcpy(&controlWords[gathered * 4u], info.m_controlWords, 4u * sizeof(uint32_t));
		gathered++;
	}
	out.m_textureControlWords = controlWords;
	return true;
}

bool RenderBackend::blitFramebufferSurfaces(uint32_t readFramebuffer,
	uint32_t drawFramebuffer, int32_t srcX0, int32_t srcY0, int32_t srcX1, int32_t srcY1,
	int32_t dstX0, int32_t dstY0, int32_t dstX1, int32_t dstY1, uint32_t mask)
{
	// Pipelined present: a PTLA copy is ordered relative to kicks, so the previous frame's
	// GPU render into either surface must complete before the copy reads/writes it.
	waitPipelineForResourceWrite();
	// Colour only (depth/stencil framebuffer blits are not supported by this path).
	if ((mask & GL_COLOR_BUFFER_BIT) == 0u || (mask & ~GL_COLOR_BUFFER_BIT) != 0u)
	{
		return false;
	}
	if (m_display == 0 || m_driver == 0)
	{
		return false;
	}
	auto resolveSurface = [this](uint32_t framebuffer, BlitSurface *out) -> bool
	{
		out->m_valid = false;
		if (framebuffer == 0)
		{
			out->m_deviceAddress = m_display->getBackBufferGpuAddress();
			out->m_strideBytes = m_display->getPitch() * 4u;
			out->m_width = m_display->getWidth();
			out->m_height = m_display->getHeight();
			out->m_valid = out->m_deviceAddress != 0 && out->m_width != 0;
			return out->m_valid;
		}
		for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
		{
			const FramebufferRecord &fb = m_framebuffers[i];
			if (fb.m_state == 0 || fb.m_handle != framebuffer)
			{
				continue;
			}
			const uint32_t textureHandle = fb.m_desc.m_colorTexture;
			for (uint32_t t = 0; t < kg_maxTextures; t++)
			{
				const TextureRecord &texture = m_textures[t];
				if (texture.m_state == 0 || texture.m_handle != textureHandle ||
					texture.m_deviceAddress == 0 || texture.m_pitchBytes == 0)
				{
					continue;
				}

				out->m_deviceAddress = (uint32_t)texture.m_deviceAddress;
				out->m_strideBytes = texture.m_pitchBytes;
				out->m_width = texture.m_desc.m_width;
				out->m_height = texture.m_desc.m_height;
				// PTLA raw-word copy requires 32 bpp on both sides.
				out->m_valid = out->m_strideBytes == out->m_width * 4u &&
					out->m_width != 0 && out->m_height != 0;
				return out->m_valid;
			}
			return false;
		}
		return false;
	};

	BlitSurface source;
	BlitSurface destination;
	if (!resolveSurface(readFramebuffer, &source) ||
		!resolveSurface(drawFramebuffer, &destination))
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: blitFramebuffer: unsupported colour surface");
		return false;
	}
	int32_t width = srcX1 - srcX0;
	int32_t height = srcY1 - srcY0;
	const int32_t destinationWidth = dstX1 - dstX0;
	const int32_t destinationHeight = dstY1 - dstY0;
	if (width <= 0 || height <= 0 || destinationWidth <= 0 || destinationHeight <= 0)
	{
		return true; // empty rect: nothing to do
	}
	const bool oneToOne = destinationWidth == width && destinationHeight == height;
	const bool upscale = destinationWidth > width && destinationHeight > height;
	const bool downscale = destinationWidth < width && destinationHeight < height;
	if (!oneToOne)
	{
		if (!upscale && !downscale)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: blitFramebuffer: both axes must scale in "
				"the same direction (src %dx%d dst %dx%d)", width, height,
				destinationWidth, destinationHeight);
			return false;
		}
		// The PTLA scaled blit has no clipping: reject rectangles outside either surface.
		if (srcX0 < 0 || srcY0 < 0 || dstX0 < 0 || dstY0 < 0 ||
			srcX0 + width > (int32_t)source.m_width ||
			srcY0 + height > (int32_t)source.m_height ||
			dstX0 + destinationWidth > (int32_t)destination.m_width ||
			dstY0 + destinationHeight > (int32_t)destination.m_height)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: blitFramebuffer: scaled blit rectangle "
				"outside the surfaces");
			return false;
		}
		// GL framebuffer coordinates have their origin at the bottom-left; the PTLA rects
		// are expressed from the top-left memory row, so convert the y origin.
		const int32_t sourceMemoryY = (int32_t)source.m_height - (srcY0 + height);
		const int32_t destinationMemoryY =
			(int32_t)destination.m_height - (dstY0 + destinationHeight);
		const bool scaledOk = m_driver->submitPtlaBlit(source.m_deviceAddress,
			source.m_strideBytes, srcX0, sourceMemoryY, width, height,
			destination.m_deviceAddress, destination.m_strideBytes, dstX0,
			destinationMemoryY, destinationWidth, destinationHeight);
		SGXL_LOG_INFO("sgxl::RenderBackend: blitFramebuffer %dx%d->%dx%d src=0x%08X "
			"dst=0x%08X ok=%u", width, height, destinationWidth, destinationHeight,
			source.m_deviceAddress, destination.m_deviceAddress, scaledOk ? 1u : 0u);
		return scaledOk;
	}
	// Clip the blit against both surfaces, keeping the source/destination rectangles aligned.
	if (srcX0 < 0) { dstX0 -= srcX0; width += srcX0; srcX0 = 0; }
	if (srcY0 < 0) { dstY0 -= srcY0; height += srcY0; srcY0 = 0; }
	if (dstX0 < 0) { srcX0 -= dstX0; width += dstX0; dstX0 = 0; }
	if (dstY0 < 0) { srcY0 -= dstY0; height += dstY0; dstY0 = 0; }
	if (srcX0 + width > (int32_t)source.m_width)
	{
		width = (int32_t)source.m_width - srcX0;
	}
	if (srcY0 + height > (int32_t)source.m_height)
	{
		height = (int32_t)source.m_height - srcY0;
	}
	if (dstX0 + width > (int32_t)destination.m_width)
	{
		width = (int32_t)destination.m_width - dstX0;
	}
	if (dstY0 + height > (int32_t)destination.m_height)
	{
		height = (int32_t)destination.m_height - dstY0;
	}
	if (width <= 0 || height <= 0)
	{
		return true; // fully clipped: nothing to do
	}
	// GL framebuffer coordinates have their origin at the bottom-left; the PTLA rects are
	// expressed from the top-left memory row, so convert the y origin.
	const int32_t sourceMemoryY = (int32_t)source.m_height - (srcY0 + height);
	const int32_t destinationMemoryY = (int32_t)destination.m_height - (dstY0 + height);
	if (sourceMemoryY < 0 || destinationMemoryY < 0)
	{
		return false;
	}
	const bool ok = m_driver->submitPtlaCopy(source.m_deviceAddress, source.m_strideBytes,
		srcX0, sourceMemoryY, destination.m_deviceAddress, destination.m_strideBytes,
		dstX0, destinationMemoryY, width, height);
	SGXL_LOG_INFO("sgxl::RenderBackend: blitFramebuffer %dx%d src=0x%08X(%d,%d) "
		"dst=0x%08X(%d,%d) ok=%u", width, height, source.m_deviceAddress, srcX0,
		sourceMemoryY, destination.m_deviceAddress, dstX0, destinationMemoryY,
		ok ? 1u : 0u);
	return ok;
}

int RenderBackend::debugWriteBoundFramebuffer(const char *path)
{
	if (path == 0)
	{
		return -1;
	}
	const FramebufferRecord *framebuffer = getBoundFramebufferRecord();
	if (framebuffer == 0 || framebuffer->m_surfaceValid == 0u)
	{
		return -2;
	}
	if (framebuffer->m_surfaceCpu == 0)
	{
		return -3;
	}
	const uint8_t *src = framebuffer->m_surfaceCpu;
	if (src == 0)
	{
		return -8;
	}
	const uint32_t width = framebuffer->m_surfaceWidth;
	const uint32_t height = framebuffer->m_surfaceHeight;
	// F16 colour attachments are 8 bytes per texel; the default surface is A8B8G8R8.
	const uint32_t bytesPerPixel = framebuffer->m_surfaceColorFormat == 3u ? 1u
		: (framebuffer->m_surfaceColorFormat == 1u ? 8u : 4u);
	const uint32_t strideBytes = framebuffer->m_surfaceStridePixels * bytesPerPixel;
	if (width == 0u || height == 0u || strideBytes < width * bytesPerPixel)
	{
		return -9;
	}
	dbg::warnFileWrite(path, "bound-framebuffer dump API");
	FILE *file = fopen(path, "wb");
	if (file == 0)
	{
		return -4;
	}
	const uint32_t rowBytes = width * bytesPerPixel;
	for (uint32_t y = 0; y < height; y++)
	{
		if (fwrite(src + (size_t)y * (size_t)strideBytes, 1u, rowBytes, file) != rowBytes)
		{
			fclose(file);
			return -5;
		}
	}
	fclose(file);
	SGXL_LOG_WARN("sgxl: debug dump bound framebuffer surface=0x%08X %ux%u stride=%u",
		(unsigned)framebuffer->m_surfaceAddress, (unsigned)width, (unsigned)height,
		(unsigned)strideBytes);
	return 0;
}

void RenderBackend::bindFramebuffer(Handle framebuffer)
{
	m_boundFramebuffer = framebuffer;
	if (framebuffer == 0)
	{
		return;
	}
	// Resolve the attached colour texture into a renderable surface. Draws submitted while
	// this framebuffer is bound render into that surface instead of the display buffer.
	for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
	{
		FramebufferRecord &record = m_framebuffers[i];
		if (record.m_state == 0 || record.m_handle != framebuffer)
		{
			continue;
		}
		record.m_surfaceValid = 0;
		const uint32_t textureHandle = record.m_desc.m_colorTexture;
		if (textureHandle != 0)
		{
			for (uint32_t t = 0; t < kg_maxTextures; t++)
			{
				const TextureRecord &texture = m_textures[t];
				if (texture.m_state != 0 && texture.m_handle == textureHandle &&
					texture.m_deviceAddress != 0 && texture.m_pitchBytes != 0)
				{
					record.m_surfaceAddress = texture.m_deviceAddress;
					record.m_surfaceCpu = texture.m_arenaCpu;
					// Hardware colour formats: RGBA16F targets are native F16F16F16F16 (F16x4,
					// 8 bytes per texel); GL_RED/GL_R8 targets are native GXM U8_R surfaces
					// (1 byte per pixel); GL_RG/GL_RG8 targets stay on the A8B8G8R8 surface (R,G in
					// the low channels, remaining colour channels 0, A=1); GL_EXT_sRGB targets use
					// the A8B8G8R8 byte layout with PBE gamma-on-write (surface format 2);
					// everything else is the default A8B8G8R8 (4 bytes per texel). The front end
					// stores the GL upload format in m_format; the target format lives in
					// m_internalFormat.
					const bool halfFloatTarget =
						texture.m_desc.m_internalFormat == GL_RGBA16F;
					// GL_RED/GL_R8 colour targets: native GXM U8_R surface (1 bpp) so
					// raw-Cg tex2D<float> is a valid 1-component query and matches VitaGL's
					// GL_RED mapping (SCE_GXM_COLOR_FORMAT_U8_R). GL_RG/GL_RG8 stay on the
					// A8B8G8R8 surface (R,G in the low channels, A=1).
					const bool u8rTarget = texture.m_desc.m_internalFormat == GL_RED ||
						texture.m_desc.m_internalFormat == GL_R8;
					const bool a8b8g8r8ChannelTarget =
						texture.m_desc.m_internalFormat == GL_RG ||
						texture.m_desc.m_internalFormat == GL_RG8;
					// GL_EXT_sRGB render targets: SRGB8_ALPHA8 uses the A8B8G8R8 surface
					// with PBE gamma-on-write, so the colour surface format is 2 (sRGB) while
					// the byte layout stays 4 bytes per texel.
					const bool srgbTarget = texture.m_desc.m_internalFormat == GL_SRGB8_ALPHA8 ||
						texture.m_desc.m_internalFormat == GL_SRGB ||
						texture.m_desc.m_internalFormat == GL_SRGB8;
					if (u8rTarget &&
						texture.m_pitchBytes != ((texture.m_desc.m_width + 7u) & ~7u))
					{
						SGXL_LOG_ERROR("sgxl::RenderBackend: GL_RED framebuffer attachment has "
							"%u-byte pitch (expected %u for U8_R storage)",
							(unsigned)texture.m_pitchBytes,
							(unsigned)((texture.m_desc.m_width + 7u) & ~7u));
						break;
					}
					if (a8b8g8r8ChannelTarget &&
						texture.m_pitchBytes != texture.m_desc.m_width * 4u)
					{
						SGXL_LOG_ERROR("sgxl::RenderBackend: GL_RG framebuffer attachment has "
							"%u-byte pitch (expected %u for A8B8G8R8 storage)",
							(unsigned)texture.m_pitchBytes,
							(unsigned)(texture.m_desc.m_width * 4u));
						break;
					}
					record.m_surfaceStridePixels = u8rTarget
						? texture.m_pitchBytes
						: (halfFloatTarget ? (texture.m_pitchBytes >> 3)
							: (texture.m_pitchBytes >> 2));
					record.m_surfaceColorFormat = u8rTarget ? 3u
						: (halfFloatTarget ? 1u : (srgbTarget ? 2u : 0u));
					record.m_surfaceWidth = texture.m_desc.m_width;
					record.m_surfaceHeight = texture.m_desc.m_height;
					record.m_surfaceValid = 1;
					const char *const surfaceFormatName = u8rTarget ? "U8_R(GL_RED)"
						: (a8b8g8r8ChannelTarget ? "A8B8G8R8(GL_RG)"
							: (halfFloatTarget ? "F16" : (srgbTarget ? "sRGB8A8" : "A8B8G8R8")));
					SGXL_LOG_WARN("sgxl: FBO surface detect fmt=%s internal=0x%08X "
						"stride=%u %ux%u",
						surfaceFormatName, texture.m_desc.m_internalFormat,
						record.m_surfaceStridePixels, record.m_surfaceWidth,
						record.m_surfaceHeight);
					SGXL_LOG_INFO("sgxl: FBO bound surface=0x%08X stride=%u %ux%u "
						"fmt=%s internal=0x%08X pitch=%u", (uint32_t)record.m_surfaceAddress,
						record.m_surfaceStridePixels, record.m_surfaceWidth,
						record.m_surfaceHeight, surfaceFormatName,
						texture.m_desc.m_internalFormat, texture.m_pitchBytes);
					break;
				}
			}
		}
		if (record.m_surfaceValid == 0)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: framebuffer %u has no usable colour "
				"texture surface; rendering to the display", framebuffer);
		}
		return;
	}
}

const RenderBackend::FramebufferRecord *RenderBackend::getBoundFramebufferRecord() const
{
	if (m_boundFramebuffer == 0)
	{
		return 0;
	}
	for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
	{
		if (m_framebuffers[i].m_state != 0 &&
			m_framebuffers[i].m_handle == m_boundFramebuffer)
		{
			return &m_framebuffers[i];
		}
	}
	return 0;
}

Handle RenderBackend::createFramebuffer(const FramebufferDesc &desc)
{
	for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
	{
		if (m_framebuffers[i].m_state == 0)
		{
			m_framebuffers[i].m_handle = nextHandle();
			m_framebuffers[i].m_desc = desc;
			m_framebuffers[i].m_state = 1;
			// FBO MSAA mode applies to the whole render target, including framebuffers without
			// a depth attachment (glFramebufferTexture2DMultisample on colour only).
			m_framebuffers[i].m_msaaMode = desc.m_msaaMode <= 2u ? desc.m_msaaMode : 0u;
			// Per-framebuffer depth attachment: packed S8D24 tiled depth surface in CDRAM,
			// sized to the render target. The kick only needs m_depthSurfaceAddress /
			// m_depthZlsControl, so a different surface per FBO is sufficient (the FBO RT
			// dataset itself is colour-only).
			if (desc.m_hasDepth != 0u && desc.m_width != 0u && desc.m_height != 0u &&
				m_driver != 0)
			{
				FramebufferRecord &record = m_framebuffers[i];
				const uint32_t stridePixels = (desc.m_width + 31u) & ~31u;
				uint32_t depthStrideSamples = stridePixels;
				uint32_t depthSize = stridePixels * desc.m_height * 4u;
				if (desc.m_msaaMode != 0u)
				{
					uint32_t samplesX = 1u, samplesY = 1u;
					if (msaaModeSampleCounts(desc.m_msaaMode, &samplesX, &samplesY))
					{
						const uint32_t alignedHeight = (desc.m_height + 31u) & ~31u;
						depthStrideSamples = stridePixels * samplesX;
						depthSize = depthStrideSamples * alignedHeight * 4u * samplesY;
					}
				}
				// The FBO depth surface is allocated from the single shared depth heap
				// (same heap as the display depth). Hard error: a failed allocation fails
				// framebuffer creation; there is no per-FBO heap and no fallback.
				if (!ensureDepthHeap(depthSize + 0x10000u))
				{
					SGXL_LOG_ERROR("sgxl::RenderBackend: FBO depth allocation failed "
						"(%ux%u): shared depth heap unavailable", desc.m_width, desc.m_height);
					zeroBytes(&record, sizeof(record));
					return 0u;
				}
				uint32_t depthDeviceAddress = 0u;
				void *depthCpu = m_driver->gpuHeapAllocate(m_depthHeapHandle,
					depthSize, 4096u, &depthDeviceAddress);
				if (depthCpu == 0 || depthDeviceAddress == 0u)
				{
					SGXL_LOG_ERROR("sgxl::RenderBackend: FBO depth allocation failed "
						"(%ux%u need=%u auto-extend=%u) from the shared depth heap; no fallback",
						desc.m_width, desc.m_height, depthSize, m_depthHeapAutoExtendCfg);
					zeroBytes(&record, sizeof(record));
					return 0u;
				}
				zeroBytes(depthCpu, depthSize);
				record.m_depthValid = 1u;
				record.m_depthCpu = depthCpu;
				record.m_depthGpu = depthDeviceAddress;
				record.m_depthSize = depthSize;
				record.m_depthStridePixels = depthStrideSamples;
				record.m_depthWidth = desc.m_width;
				record.m_depthHeight = desc.m_height;
				record.m_depthZlsControl = 0x00011000u | 0x00100000u | 0x01266000u |
					((((depthStrideSamples >> 5u) - 1u) << 3u) & 0x7F8u);
				record.m_msaaMode = desc.m_msaaMode <= 2u ? desc.m_msaaMode : 0u;
				SGXL_LOG_INFO("sgxl::RenderBackend: framebuffer %u depth surface "
					"dev=0x%08X %ux%u stride=%u zls=0x%08X msaa=%u "
					"(shared depth heap, autoExtend=%u)",
					record.m_handle, depthDeviceAddress, desc.m_width, desc.m_height,
					depthStrideSamples, record.m_depthZlsControl, record.m_msaaMode,
					m_depthHeapAutoExtendCfg);
			}
			return m_framebuffers[i].m_handle;
		}
	}
	return 0;
}

void RenderBackend::destroyFramebuffer(Handle framebuffer)
{
	// Pipelined present: a previous-frame kick may still render into this FBO (and use its
	// depth surface in the shared depth heap); release it only after that work completed.
	waitPipelineForResourceWrite();
	for (uint32_t i = 0; i < kg_maxFramebuffers; i++)
	{
		if (m_framebuffers[i].m_state != 0 && m_framebuffers[i].m_handle == framebuffer)
		{
			FramebufferRecord &record = m_framebuffers[i];
			// A pending/deferred draw may still render into this FBO (its colour surface is
			// the attached texture; its depth surface is freed below from the shared heap).
			// Finish those draws before releasing the depth surface.
			bool referenced = false;
			for (uint32_t d = 0; d < m_drawCount && !referenced; d++)
			{
				referenced = m_draws[d].m_framebuffer == framebuffer;
			}
			if (referenced)
			{
				flushPendingDrawsForRelease();
			}
			// Return the depth surface to the shared depth heap (the heap stays alive for
			// the display depth and other FBOs).
			if (record.m_depthCpu != 0 && m_depthHeapHandle != 0u && m_driver != 0)
			{
				m_driver->gpuHeapFree(m_depthHeapHandle, record.m_depthCpu);
			}
			zeroBytes(&m_framebuffers[i], sizeof(m_framebuffers[i]));
			return;
		}
	}
}

void RenderBackend::applyState(const StateCache &state)
{
	m_state = state;
	m_stateValid = 1;
	// Any state-snapshot change invalidates the consecutive-draw equality fast path; the
	// epoch is compared for equality only (wrapping is harmless for that purpose).
	m_stateEpoch++;
}

void RenderBackend::bindProgram(Handle program)
{
	if (m_boundProgram != program)
	{
		m_boundProgram = program;
		// Program/bound-state change: the draw-time snapshots may differ even if the GL
		// state bytes are identical; treat both epochs as changed.
		m_stateEpoch++;
		m_uniformEpoch++;
	}
}

void RenderBackend::bindTexture(uint32_t unit, Handle texture,
	const TextureParameters &params)
{
	if (texture != 0)
	{
		for (uint32_t i = 0; i < kg_maxTextures; i++)
		{
			TextureRecord &record = m_textures[i];
			if (record.m_state == 0 || record.m_handle != texture)
			{
				continue;
			}
			// Re-encode the sampler word from the GL texture/sampler state (filters, wrap
			// modes and the mip filter). Only the contiguous VALID mip levels are advertised
			// (glGenerateMipmap / explicit level uploads), never the allocated chain length:
			// advertising uninitialised levels lets LOD selection read garbage.
			uint32_t words[4];
			TextureDesc samplerDesc = record.m_desc;
			samplerDesc.m_levels = record.m_mipLevelsValid;
			if (encodeTextureSampler(samplerDesc, params.m_minFilter,
				params.m_magFilter, params.m_wrapS, params.m_wrapT, words))
			{
				// Only word0 is sampler state; keep the texture's size/format/address words
				// (encodeTextureSampler is called without a device address).
				words[1] = record.m_controlWords[1];
				words[2] = record.m_controlWords[2];
				words[3] = record.m_controlWords[3];
				memcpy(record.m_controlWords, words, sizeof(record.m_controlWords));
			}
			break;
		}
	}
	setTextureUnit(unit, texture);
}

#ifdef SGXL_OPTION_VGL_COMPAT
void RenderBackend::setTextureControlWords(Handle texture, const uint32_t words[4])
{
	if (texture == 0 || words == 0)
	{
		return;
	}
	for (uint32_t i = 0; i < kg_maxTextures; i++)
	{
		TextureRecord &record = m_textures[i];
		if (record.m_state != 0 && record.m_handle == texture)
		{
			memcpy(record.m_controlWords, words, 4u * sizeof(uint32_t));
			return;
		}
	}
}

bool RenderBackend::translateTextureAddress(uint32_t cpuAddress, uint32_t *outGpuAddress)
{
	if (outGpuAddress == 0 || cpuAddress == 0u || m_driver == 0)
	{
		return false;
	}
	const uint32_t gpu = m_driver->cpuToDeviceAddress(cpuAddress);
	if (gpu == 0u)
	{
		return false;
	}
	*outGpuAddress = gpu;
	return true;
}

#endif // SGXL_OPTION_VGL_COMPAT

void RenderBackend::setTextureUnit(uint32_t unit, Handle texture)
{
	if (unit >= kg_maxTextureUnits)
	{
		return;
	}
	// Record the unit binding for the pending program group; texture resolution to
	// arena device address/control words happens when the frame bundle is built.
	m_textureUnitHandles[unit] = texture;
}

void RenderBackend::setVertexAttributes(const VertexAttributeDesc *attributes,
	uint32_t count)
{
	if (attributes == 0 || count > kg_maxVertexAttributes)
	{
		m_attributeCount = 0;
		return;
	}
	memcpy(m_attributes, attributes, count * sizeof(VertexAttributeDesc));
	m_attributeCount = count;
}

bool RenderBackend::setUniformData(Handle program, const void *data, uint32_t size)
{
	ProgramRecord *record = findProgram(program);
	if (record == 0 || data == 0 || size > kg_maxUniformBytes)
	{
		return false;
	}
	const bool unchanged = record->m_uniformSize == size &&
		(size == 0u || memcmp(record->m_uniformData, data, size) == 0);
	if (!unchanged)
	{
		memcpy(record->m_uniformData, data, size);
		record->m_uniformSize = size;
		// Only an actual content change invalidates the per-draw uniform snapshot equality
		// fast path (FFP/GL2 callers often re-upload identical bytes).
		m_uniformEpoch++;
	}
	return true;
}

void RenderBackend::clear(const ClearDesc &desc)
{
	captureFrameSurface();
	{
		static uint32_t s_backendClearLogs = 0u;
		if (s_backendClearLogs < 8u)
		{
			SGXL_LOG_INFO("sgxl::RenderBackend: backend clear called (fallback path)");
			s_backendClearLogs++;
		}
	}
	m_clear = desc;
	m_clearValid = 1;
	m_depthClearValue = desc.m_depth;
}

bool RenderBackend::recordInstancedDraw(DrawRecord &record, const DrawDesc &desc)
{
	uint32_t instanceCount = desc.m_instanceCount > 1u ? desc.m_instanceCount : 1u;
	// GL_EXT_draw_instanced/GLES3: glDrawArraysInstanced/glDrawElementsInstanced with count>0.
	const uint32_t drawIndexCount = desc.m_count;
	if (drawIndexCount == 0u || instanceCount == 0u)
	{
		return false;
	}
	const bool indexedBuffer = desc.m_indexBuffer != 0u;
	const bool indexedClient = !indexedBuffer && desc.m_indexType != 0u && desc.m_indices != 0;
	const bool indexed = indexedBuffer || indexedClient;
	const uint8_t *indexData = 0;
	uint32_t sourceIndexBytes = 0u;
	uint32_t sourceVertexCount = drawIndexCount;
	uint32_t sourceFirst = 0u;
	if (indexedBuffer)
	{
		BufferRecord *buffer = findBuffer(desc.m_indexBuffer);
		if (buffer == 0 || m_generalArena.m_cpu == 0)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw with unknown index buffer");
			return false;
		}
		sourceIndexBytes = desc.m_indexType == GL_UNSIGNED_BYTE ? 1u
			: (desc.m_indexType == GL_UNSIGNED_SHORT ? 2u : 4u);
		const uint64_t indexEnd = (uint64_t)desc.m_indexOffset +
			(uint64_t)drawIndexCount * sourceIndexBytes;
		if (indexEnd > (uint64_t)buffer->m_size)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw index range out of bounds "
				"(buffer=%u size=%u offset=%u count=%u)",
				(unsigned)desc.m_indexBuffer, (unsigned)buffer->m_size,
				(unsigned)desc.m_indexOffset, (unsigned)drawIndexCount);
			return false;
		}
		indexData = (const uint8_t *)m_generalArena.m_cpu + buffer->m_arenaOffset +
			desc.m_indexOffset;
	}
	else if (indexedClient)
	{
		indexData = (const uint8_t *)desc.m_indices;
		sourceIndexBytes = desc.m_indexType == GL_UNSIGNED_BYTE ? 1u
			: (desc.m_indexType == GL_UNSIGNED_SHORT ? 2u : 4u);
	}
	auto readSourceIndex = [indexData, sourceIndexBytes](uint32_t i) -> uint32_t
	{
		if (sourceIndexBytes == 1u)
		{
			return indexData[i];
		}
		if (sourceIndexBytes == 2u)
		{
			uint16_t value = 0u;
			memcpy(&value, indexData + (size_t)i * 2u, sizeof(value));
			return value;
		}
		uint32_t value = 0u;
		memcpy(&value, indexData + (size_t)i * 4u, sizeof(value));
		return value;
	};
	if (indexed)
	{
		uint32_t maxIndex = 0u;
		for (uint32_t i = 0u; i < drawIndexCount; i++)
		{
			const uint32_t value = readSourceIndex(i);
			if (value > maxIndex)
			{
				maxIndex = value;
			}
		}
		sourceVertexCount = maxIndex + 1u;
		sourceFirst = 0u;
	}
	else
	{
		// glDrawArraysInstanced: vertex indices are first .. first+count-1. The expanded copy
		// renumbers them from 0, so attribute reads start at `first` (handles glDrawArrays
		// with a non-zero first, which the regular client-array path does not cover).
		sourceFirst = (uint32_t)desc.m_first;
		sourceVertexCount = drawIndexCount;
	}
	if (sourceVertexCount == 0u)
	{
		return false;
	}
	const uint64_t totalVertices64 = (uint64_t)sourceVertexCount * (uint64_t)instanceCount;
	const uint64_t totalIndices64 = (uint64_t)drawIndexCount * (uint64_t)instanceCount;
	if (totalVertices64 > 0xFFFFFFFFull || totalIndices64 > 0x3FFFFFull)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw too large (verts=%llu indices=%llu "
			"per-instance=%u instances=%u)", (unsigned long long)totalVertices64,
			(unsigned long long)totalIndices64, (unsigned)drawIndexCount,
			(unsigned)instanceCount);
		return false;
	}
	const uint32_t totalVertices = (uint32_t)totalVertices64;
	const uint32_t totalIndices = (uint32_t)totalIndices64;

	struct InstancedAttribute
	{
		uint32_t m_registerIndex;
		uint32_t m_size;
		uint32_t m_type;
		uint32_t m_normalized;
		uint32_t m_tightBytes;
		uint32_t m_slotOffset;
		uint32_t m_sourceStride;
		uint32_t m_divisor;
		uint32_t m_instance;
		uint32_t m_fixed;
		uint32_t m_fixedPvr;
		float m_fixedValue[4];
		const uint8_t *m_source;
	};
	InstancedAttribute attributes[kg_maxVertexAttributes];
	zeroBytes(attributes, sizeof(attributes));
	uint32_t attributeCount = 0u;
	uint32_t streamStride = 0u;
	for (uint32_t i = 0u; i < m_attributeCount && i < kg_maxVertexAttributes; i++)
	{
		const VertexAttributeDesc &source = m_attributes[i];
		InstancedAttribute &attribute = attributes[attributeCount];
		attribute.m_registerIndex = source.m_registerIndex;
		attribute.m_divisor = source.m_divisor;
		attribute.m_fixedPvr = source.m_fixedPvr;
		if (source.m_hasFixedValue != 0u)
		{
			// Disabled array: GL generic attribute constant, materialised per vertex. The
			// divisor is irrelevant for a constant, so it repeats for every instance.
			attribute.m_fixed = 1u;
			attribute.m_size = 4u;
			attribute.m_type = GL_FLOAT;
			attribute.m_normalized = 0u;
			attribute.m_tightBytes = 16u;
			for (uint32_t k = 0u; k < 4u; k++)
			{
				attribute.m_fixedValue[k] = source.m_fixedValue[k];
			}
		}
		else
		{
			const uint32_t tight = source.m_size *
				backend::vertexAttributeTypeBytes(source.m_type);
			if (tight == 0u)
			{
				SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw invalid attribute format "
					"(type=0x%X size=%u)", (unsigned)source.m_type,
					(unsigned)source.m_size);
				return false;
			}
			attribute.m_size = source.m_size;
			attribute.m_type = source.m_type;
			attribute.m_normalized = source.m_normalized;
			attribute.m_tightBytes = tight;
			attribute.m_instance = source.m_divisor != 0u ? 1u : 0u;
			if (source.m_buffer != 0u)
			{
				BufferRecord *vertexBuffer = findBuffer(source.m_buffer);
				if (vertexBuffer == 0 || m_generalArena.m_cpu == 0)
				{
					SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw with missing vertex "
						"buffer %u", (unsigned)source.m_buffer);
					return false;
				}
				const uint32_t stride = source.m_stride != 0u ? source.m_stride : tight;
				uint32_t maxSourceIndex = 0u;
				if (attribute.m_instance != 0u)
				{
					maxSourceIndex = (instanceCount - 1u) /
						(source.m_divisor != 0u ? source.m_divisor : 1u);
				}
				else if (indexed)
				{
					maxSourceIndex = sourceVertexCount - 1u;
				}
				else
				{
					maxSourceIndex = sourceFirst + drawIndexCount - 1u;
				}
				const uint64_t end = (uint64_t)source.m_offset +
					(uint64_t)maxSourceIndex * stride + tight;
				if (end > (uint64_t)vertexBuffer->m_size)
				{
					SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw vertex attribute out "
						"of buffer bounds (buffer=%u size=%u offset=%u stride=%u maxIndex=%u "
						"tight=%u)", (unsigned)source.m_buffer, (unsigned)vertexBuffer->m_size,
						(unsigned)source.m_offset, (unsigned)stride, (unsigned)maxSourceIndex,
						(unsigned)tight);
					return false;
				}
				attribute.m_source = (const uint8_t *)m_generalArena.m_cpu +
					vertexBuffer->m_arenaOffset + source.m_offset;
				attribute.m_sourceStride = stride;
			}
			else if (source.m_clientPointer != 0)
			{
				attribute.m_source = (const uint8_t *)source.m_clientPointer;
				attribute.m_sourceStride = source.m_stride != 0u ? source.m_stride : tight;
			}
			else
			{
				// No source: keep the regular path's behaviour and omit the attribute.
				continue;
			}
		}
		attribute.m_slotOffset = streamStride;
		streamStride = (streamStride + attribute.m_tightBytes + 3u) & ~3u;
		attributeCount++;
	}
	if (attributeCount == 0u || streamStride == 0u)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw has no usable vertex attributes");
		return false;
	}
	const uint64_t streamBytes = (uint64_t)totalVertices * (uint64_t)streamStride;
	if (streamBytes > 0xFFFFFFFFull)
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw vertex stream too large (%llu)",
			(unsigned long long)streamBytes);
		return false;
	}
	GpuAddress streamAddress = 0u;
	void *streamCpu = 0;
	if (!reserveStaging((uint32_t)streamBytes, 16u, &streamAddress, &streamCpu))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw vertex staging failed "
			"(bytes=%llu attrs=%u stride=%u verts=%u instances=%u)",
			(unsigned long long)streamBytes, (unsigned)attributeCount,
			(unsigned)streamStride, (unsigned)totalVertices, (unsigned)instanceCount);
		return false;
	}
	for (uint32_t instance = 0u; instance < instanceCount; instance++)
	{
		for (uint32_t vertex = 0u; vertex < sourceVertexCount; vertex++)
		{
			uint8_t *destination = (uint8_t *)streamCpu +
				((size_t)instance * sourceVertexCount + vertex) * streamStride;
			for (uint32_t a = 0u; a < attributeCount; a++)
			{
				const InstancedAttribute &attribute = attributes[a];
				uint8_t *out = destination + attribute.m_slotOffset;
				if (attribute.m_fixed != 0u)
				{
					memcpy(out, attribute.m_fixedValue, 16u);
					continue;
				}
				uint64_t sourceIndex = 0u;
				if (attribute.m_instance != 0u)
				{
					// GL divisor semantics: the attribute advances once every `divisor`
					// instances (divisor=1 => one value per instance; divisor=2 => two
					// consecutive instances share a value).
					sourceIndex = instance /
						(attribute.m_divisor != 0u ? attribute.m_divisor : 1u);
				}
				else
				{
					sourceIndex = indexed ? vertex : (sourceFirst + vertex);
				}
				memcpy(out, attribute.m_source +
					(size_t)sourceIndex * attribute.m_sourceStride, attribute.m_tightBytes);
			}
		}
	}

	// Expanded index list: every instance repeats the original indices, offset into that
	// instance's vertex copy. 16-bit indices when the expanded vertex count fits, else 32-bit.
	const bool wideIndices = totalVertices > 65535u;
	const uint32_t indexBytes = wideIndices ? 4u : 2u;
	GpuAddress indexAddress = 0u;
	void *indexCpu = 0;
	if (!reserveStaging(totalIndices * indexBytes, 4u, &indexAddress, &indexCpu))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw index staging failed "
			"(indices=%u bytes=%u instances=%u)", (unsigned)totalIndices,
			(unsigned)(totalIndices * indexBytes), (unsigned)instanceCount);
		return false;
	}
	for (uint32_t instance = 0u; instance < instanceCount; instance++)
	{
		const uint32_t baseVertex = instance * sourceVertexCount;
		for (uint32_t i = 0u; i < drawIndexCount; i++)
		{
			uint32_t localIndex = i;
			if (indexed)
			{
				localIndex = readSourceIndex(i);
				if (localIndex >= sourceVertexCount)
				{
					SGXL_LOG_ERROR("sgxl::RenderBackend: instanced draw index %u out of range",
						(unsigned)localIndex);
					return false;
				}
			}
			const uint32_t expanded = baseVertex + localIndex;
			if (wideIndices)
			{
				((uint32_t *)indexCpu)[instance * drawIndexCount + i] = expanded;
			}
			else
			{
				((uint16_t *)indexCpu)[instance * drawIndexCount + i] =
					(uint16_t)expanded;
			}
		}
	}

	record.m_indexDeviceAddress = indexAddress;
	record.m_indexCount = totalIndices;
	record.m_indexSize16Bit = wideIndices ? 0u : 1u;
	record.m_streamDeviceAddress = streamAddress;
	record.m_attributeCount = attributeCount;
	for (uint32_t a = 0u; a < attributeCount; a++)
	{
		const InstancedAttribute &attribute = attributes[a];
		record.m_attributeOffsets[a] = attribute.m_slotOffset;
		record.m_attributeStrides[a] = streamStride;
		record.m_attributeRegisters[a] = attribute.m_registerIndex;
		record.m_attributeSizes[a] = attribute.m_size;
		record.m_attributeTypes[a] = attribute.m_type;
		record.m_attributeFixedPvr[a] = attribute.m_fixedPvr;
		record.m_attributeNormalized[a] = attribute.m_normalized;
	}
	{
		static uint32_t s_instancedDrawLogs = 0u;
		if (s_instancedDrawLogs < 12u)
		{
			s_instancedDrawLogs++;
			SGXL_LOG_INFO("sgxl::RenderBackend: instanced draw expanded to one stream "
				"(instances=%u vertices=%u indices=%u attrs=%u stride=%u stream=0x%08X "
				"index=0x%08X wide=%u)", (unsigned)instanceCount, (unsigned)totalVertices,
				(unsigned)totalIndices, (unsigned)attributeCount, (unsigned)streamStride,
				(unsigned)streamAddress, (unsigned)indexAddress, wideIndices ? 1u : 0u);
		}
	}
	return true;
}

bool RenderBackend::tryClientStageCache(const void *const *sources,
	const uint32_t *regionBytes, const uint32_t *stagedOffsets, uint32_t regionCount,
	uint32_t totalBytes, uint32_t stride, const uint32_t *attrOffsets, uint32_t attrCount,
	GpuAddress *outAddress)
{
	static uint32_t s_clientLogs = 0u;
	if (m_clientStageCacheEnabled == 0u || m_clientStageCacheCpu == 0 || outAddress == 0 ||
		sources == 0 || regionBytes == 0 || stagedOffsets == 0 || attrOffsets == 0 ||
		regionCount == 0u || regionCount > kg_maxVertexAttributes ||
		attrCount > kg_maxVertexAttributes || totalBytes == 0u)
	{
		if (overlapDebugEnabled() && s_clientLogs < 4u)
		{
			s_clientLogs++;
			overlapDebugLog("clientcache DISABLED bytes=%u enabled=%u cpu=%u", totalBytes,
				m_clientStageCacheEnabled, m_clientStageCacheCpu != 0 ? 1u : 0u);
		}
		return false;
	}
	if (m_clientStageShadow == 0)
	{
		m_clientStageShadow = (uint8_t *)mem::allocate(kg_clientStageCacheBytes, 16u);
		if (m_clientStageShadow == 0)
		{
			m_clientStageCacheEnabled = 0u;
			return false;
		}
	}
	// A layout whose content changed is disabled rather than rewritten: an in-flight frame
	// may still be sampling the persistent copy, so the changed draw falls back to the normal
	// per-frame staging path instead of stalling the pipeline or corrupting that frame.
	bool layoutFound = false;
	for (uint32_t i = 0u; i < m_clientStageCacheEntryCount; i++)
	{
		ClientStageCacheEntry &entry = m_clientStageCache[i];
		if (entry.m_valid == 0u || entry.m_stride != stride ||
			entry.m_totalBytes != totalBytes || entry.m_regionCount != regionCount ||
			entry.m_attrCount != attrCount)
		{
			continue;
		}
		bool layoutMatches = true;
		for (uint32_t r = 0u; r < regionCount; r++)
		{
			if (entry.m_regionBytes[r] != regionBytes[r] ||
				entry.m_regionStagedOffsets[r] != stagedOffsets[r])
			{
				layoutMatches = false;
				break;
			}
		}
		for (uint32_t c = 0u; c < attrCount && layoutMatches; c++)
		{
			if (entry.m_attrOffsets[c] != attrOffsets[c])
			{
				layoutMatches = false;
			}
		}
		if (!layoutMatches)
		{
			continue;
		}
		layoutFound = true;
		if (entry.m_valid != 1u)
		{
			// Tombstone from an earlier content mismatch: keep the layout known so changed
			// (dynamic) vertex arrays do not allocate a fresh persistent copy every frame.
			continue;
		}
		const uint8_t *shadow = m_clientStageShadow + entry.m_shadowOffset;
		bool contentMatches = true;
		for (uint32_t r = 0u; r < regionCount; r++)
		{
#ifdef SGXL_OPTION_THREADED_STAGING
			bool regionEqual = false;
			if (sources[r] != 0)
			{
				regionEqual = cpuComparePoolEqual((const uint8_t *)sources[r],
					shadow + stagedOffsets[r], regionBytes[r]);
			}
			if (!regionEqual)
#else
			if (sources[r] == 0 ||
				!clientSpanBytesEqual((const uint8_t *)sources[r],
					shadow + stagedOffsets[r], regionBytes[r]))
#endif
			{
				contentMatches = false;
				break;
			}
		}
		if (!contentMatches)
		{
			entry.m_valid = 2u;
			continue;
		}
		*outAddress = entry.m_gpuAddress;
		if (overlapDebugEnabled() && s_clientLogs < 40u)
		{
			s_clientLogs++;
			overlapDebugLog("clientcache HIT bytes=%u regions=%u entry=%u", totalBytes,
				regionCount, (uint32_t)(&entry - m_clientStageCache));
		}
		return true;
	}
	// Same layout but changed bytes: fall back to the caller's normal frame-staging copy
	// instead of allocating a fresh persistent copy every frame (dynamic vertex arrays).
	if (layoutFound)
	{
		if (overlapDebugEnabled() && s_clientLogs < 40u)
		{
			s_clientLogs++;
			overlapDebugLog("clientcache MISMATCH->fallback bytes=%u regions=%u", totalBytes,
				regionCount);
		}
		return false;
	}
	// New layout: allocate a fresh persistent span. It is never re-used by older frames,
	// so writing it needs no GPU wait.
	const uint32_t alignedBytes = (totalBytes + 15u) & ~15u;
	if (m_clientStageCacheEntryCount >= kg_clientStageCacheEntries ||
		m_clientStageCacheUsedBytes + alignedBytes > kg_clientStageCacheBytes)
	{
		if (overlapDebugEnabled() && s_clientLogs < 40u)
		{
			s_clientLogs++;
			overlapDebugLog("clientcache FULL->fallback bytes=%u used=%u entries=%u", totalBytes,
				m_clientStageCacheUsedBytes, m_clientStageCacheEntryCount);
		}
		return false;
	}
	const uint32_t offset = m_clientStageCacheUsedBytes;
	m_clientStageCacheUsedBytes += alignedBytes;
	ClientStageCacheEntry &entry = m_clientStageCache[m_clientStageCacheEntryCount];
	zeroBytes(&entry, sizeof(entry));
	entry.m_stride = stride;
	entry.m_totalBytes = totalBytes;
	entry.m_regionCount = regionCount;
	entry.m_attrCount = attrCount;
	for (uint32_t r = 0u; r < regionCount; r++)
	{
		entry.m_regionBytes[r] = regionBytes[r];
		entry.m_regionStagedOffsets[r] = stagedOffsets[r];
	}
	for (uint32_t c = 0u; c < attrCount; c++)
	{
		entry.m_attrOffsets[c] = attrOffsets[c];
	}
	entry.m_gpuOffset = offset;
	entry.m_shadowOffset = offset;
	entry.m_gpuAddress = m_clientStageCacheGpu + offset;
	uint8_t *shadow = m_clientStageShadow + offset;
	uint8_t *gpu = m_clientStageCacheCpu + offset;
	for (uint32_t r = 0u; r < regionCount; r++)
	{
		memcpy(shadow + stagedOffsets[r], sources[r], regionBytes[r]);
		memcpy(gpu + stagedOffsets[r], sources[r], regionBytes[r]);
	}
	entry.m_valid = 1u;
	m_clientStageCacheEntryCount++;
	*outAddress = entry.m_gpuAddress;
	if (overlapDebugEnabled() && s_clientLogs < 40u)
	{
		s_clientLogs++;
		overlapDebugLog("clientcache CREATE bytes=%u regions=%u used=%u entries=%u",
			totalBytes, regionCount, m_clientStageCacheUsedBytes,
			m_clientStageCacheEntryCount);
	}
	return true;
}

static bool mergeStripsEnabled()
{
	return runtime::ext().strip_merge != 0;
}

// Append one more strip to prev's merged index list. Returns false without modifying prev
// when the staged index capacity cannot hold the bridge and strip.
bool RenderBackend::appendMergedStrip(DrawRecord &prev, uint32_t first, uint32_t count)
{
	if (count < 3u || first + count > 65536u)
	{
		return false;
	}
	const uint32_t prevCount = prev.m_mergedStrip != 0u ? prev.m_mergedCount
		: prev.m_desc.m_count;
	const uint32_t prevFirstCheck = (uint32_t)prev.m_desc.m_first;
	if (prev.m_mergedStrip == 0u && (prevCount < 3u || prevFirstCheck + prevCount > 65536u))
	{
		return false;
	}
	const uint32_t prevLast = prev.m_mergedStrip != 0u ? prev.m_mergedLastIndex
		: prevFirstCheck + prevCount - 1u;
	const uint32_t bridgeCopies = ((prevCount & 1u) != 0u) ? 3u : 2u;
	const uint32_t added = 1u + bridgeCopies + (count - 1u);
	if (prevCount + added > 65536u)
	{
		return false;
	}
	uint16_t *indices = prev.m_mergedStrip != 0u ? prev.m_mergedIndexCpu : 0;
	uint32_t lane = prevCount;
	if (indices == 0)
	{
		const uint32_t newCapacity = 65536u;
		GpuAddress address = 0u;
		void *cpu = 0;
		if (!reserveStaging(newCapacity * (uint32_t)sizeof(uint16_t), 4u, &address, &cpu))
		{
			return false;
		}
		indices = (uint16_t *)cpu;
		const uint32_t prevFirst = (uint32_t)prev.m_desc.m_first;
		const uint32_t prevN = prev.m_desc.m_count;
		for (uint32_t i = 0u; i < prevN; i++)
		{
			indices[i] = (uint16_t)(prevFirst + i);
		}
		prev.m_indexDeviceAddress = address;
		prev.m_indexSize16Bit = 1u;
		prev.m_mergedStrip = 1u;
		prev.m_mergedCapacity = newCapacity;
		prev.m_mergedIndexCpu = indices;
	}
	indices[lane++] = (uint16_t)prevLast;
	for (uint32_t i = 0u; i < bridgeCopies; i++)
	{
		indices[lane++] = (uint16_t)first;
	}
	for (uint32_t i = 1u; i < count; i++)
	{
		indices[lane++] = (uint16_t)(first + i);
	}
	prev.m_indexCount = lane;
	prev.m_mergedCount = lane;
	prev.m_mergedLastIndex = first + count - 1u;
	prev.m_desc.m_first = 0;
	prev.m_desc.m_count = lane;
	return true;
}

// Fast path: while a VBO triangle-strip run is being recorded, check the live backend state
// and attribute layout directly against the previous record instead of building a full
// DrawRecord only to discover that it merges into that record.
bool RenderBackend::fastMergeTriangleStrip(const DrawDesc &desc)
{
	if (!mergeStripsEnabled()) { return false; }
	if (m_drawCount == 0u || m_boundProgram == 0u ||
		desc.m_mode != GL_TRIANGLE_STRIP || desc.m_instanceCount > 1u ||
		desc.m_indexBuffer != 0u || desc.m_indices != 0 || desc.m_queryExclude != 0u ||
		m_queryVisibilityIndex != query::kNoCounterIndex || desc.m_first < 0 ||
		desc.m_count < 3)
	{
		return false;
	}
	const uint32_t first = (uint32_t)desc.m_first;
	const uint32_t count = (uint32_t)desc.m_count;
	if (first + count > 65536u) { return false; }
	DrawRecord &prev = m_draws[m_drawCount - 1u];
	if (prev.m_vboStream == 0u || prev.m_program != m_boundProgram ||
		prev.m_framebuffer != m_boundFramebuffer ||
		prev.m_desc.m_mode != GL_TRIANGLE_STRIP || prev.m_desc.m_instanceCount > 1u ||
		prev.m_desc.m_indexBuffer != 0u || prev.m_desc.m_indices != 0 ||
		prev.m_desc.m_queryExclude != 0u || prev.m_queryState[0] != query::kNoCounterIndex ||
		prev.m_desc.m_textureUnitRemapValid != 0u ||
		prev.m_desc.m_vertexTextureUnitRemapValid != 0u ||
		desc.m_textureUnitRemapValid != 0u ||
		desc.m_vertexTextureUnitRemapValid != 0u ||
		prev.m_stateEpoch != m_stateEpoch || prev.m_uniformEpoch != m_uniformEpoch ||
		prev.m_attributeCount == 0u || prev.m_attributeCount != m_attributeCount ||
		m_attributeCount > kg_maxVertexAttributes)
	{
		return false;
	}
	for (uint32_t i = 0u; i < kg_maxTextureUnits; i++)
	{
		if (prev.m_textureHandles[i] != m_textureUnitHandles[i]) { return false; }
	}
	const uint32_t vertexSpan = first + count;
	GpuAddress stream = 0u;
	for (uint32_t i = 0u; i < m_attributeCount; i++)
	{
		const VertexAttributeDesc &attribute = m_attributes[i];
		if (attribute.m_buffer == 0u || attribute.m_hasFixedValue != 0u ||
			attribute.m_clientPointer != 0)
		{
			return false;
		}
		if (prev.m_attributeRegisters[i] != attribute.m_registerIndex ||
			prev.m_attributeSizes[i] != attribute.m_size ||
			prev.m_attributeTypes[i] != attribute.m_type ||
			prev.m_attributeFixedPvr[i] != attribute.m_fixedPvr ||
			prev.m_attributeNormalized[i] != attribute.m_normalized)
		{
			return false;
		}
		const uint32_t tight = attribute.m_size *
			backend::vertexAttributeTypeBytes(attribute.m_type);
		const uint32_t effectiveStride = attribute.m_stride != 0u ? attribute.m_stride : tight;
		if (prev.m_attributeOffsets[i] != attribute.m_offset ||
			prev.m_attributeStrides[i] != effectiveStride)
		{
			return false;
		}
		BufferRecord *vertexBuffer = findBuffer(attribute.m_buffer);
		if (vertexBuffer == 0)
		{
			return false;
		}
		uint64_t end = attribute.m_offset;
		if (vertexSpan > 1u)
		{
			end += (uint64_t)(vertexSpan - 1u) * effectiveStride;
		}
		end += tight;
		if (attribute.m_offset > vertexBuffer->m_size || end > vertexBuffer->m_size)
		{
			return false;
		}
		if (stream == 0u)
		{
			stream = m_generalArena.m_gpu + vertexBuffer->m_arenaOffset;
		}
	}
	if (stream == 0u || stream != prev.m_streamDeviceAddress)
	{
		return false;
	}
	return appendMergedStrip(prev, first, count);
}

// Merge consecutive compatible non-indexed triangle-strip draws into the previous record's
// staged index list using degenerate bridge triangles. Only VBO streams are merged (client
// arrays stage to different spans). All indices are absolute; bridge parity is chosen so the
// first triangle of the appended strip has the same winding as a fresh strip.
bool RenderBackend::tryMergeTriangleStrip(DrawRecord &record)
{
#ifndef SGXL_OPTION_MERGE_TRIANGLE_STRIPS
	(void)record;
	return false;
#else
	if (!mergeStripsEnabled() || m_drawCount == 0u || m_boundProgram == 0u)
	{
		return false;
	}
	if (record.m_vboStream == 0u || record.m_streamDeviceAddress == 0u ||
		record.m_desc.m_mode != GL_TRIANGLE_STRIP || record.m_desc.m_instanceCount > 1u ||
		record.m_desc.m_indexBuffer != 0u || record.m_desc.m_indices != 0 ||
		record.m_desc.m_queryExclude != 0u || record.m_queryState[0] != query::kNoCounterIndex)
	{
		return false;
	}
	const uint32_t first = (uint32_t)record.m_desc.m_first;
	const uint32_t count = record.m_desc.m_count;
	if (count < 3u || first + count > 65536u)
	{
		return false;
	}
	DrawRecord &prev = m_draws[m_drawCount - 1u];
	if (prev.m_vboStream == 0u || prev.m_streamDeviceAddress != record.m_streamDeviceAddress ||
		prev.m_program != record.m_program || prev.m_framebuffer != record.m_framebuffer ||
		prev.m_desc.m_mode != GL_TRIANGLE_STRIP || prev.m_desc.m_instanceCount > 1u ||
		prev.m_desc.m_indexBuffer != 0u || prev.m_desc.m_indices != 0 ||
		prev.m_desc.m_queryExclude != 0u || prev.m_queryState[0] != query::kNoCounterIndex ||
		prev.m_stateEpoch != record.m_stateEpoch || prev.m_uniformEpoch != record.m_uniformEpoch ||
		prev.m_uniformSize != record.m_uniformSize ||
		prev.m_attributeCount != record.m_attributeCount ||
		prev.m_indexSize16Bit != record.m_indexSize16Bit)
	{
		return false;
	}
	if (prev.m_attributeCount == 0u ||
		memcmp(prev.m_attributeOffsets, record.m_attributeOffsets,
			prev.m_attributeCount * sizeof(uint32_t)) != 0 ||
		memcmp(prev.m_attributeStrides, record.m_attributeStrides,
			prev.m_attributeCount * sizeof(uint32_t)) != 0 ||
		memcmp(prev.m_attributeRegisters, record.m_attributeRegisters,
			prev.m_attributeCount * sizeof(uint32_t)) != 0 ||
		memcmp(prev.m_attributeSizes, record.m_attributeSizes,
			prev.m_attributeCount * sizeof(uint32_t)) != 0 ||
		memcmp(prev.m_attributeTypes, record.m_attributeTypes,
			prev.m_attributeCount * sizeof(uint32_t)) != 0 ||
		memcmp(prev.m_attributeNormalized, record.m_attributeNormalized,
			prev.m_attributeCount * sizeof(uint32_t)) != 0 ||
		memcmp(prev.m_attributeFixedPvr, record.m_attributeFixedPvr,
			prev.m_attributeCount * sizeof(uint32_t)) != 0 ||
		memcmp(prev.m_textureHandles, record.m_textureHandles,
			sizeof(prev.m_textureHandles)) != 0 ||
		memcmp(prev.m_vertexTextureHandles, record.m_vertexTextureHandles,
			sizeof(prev.m_vertexTextureHandles)) != 0)
	{
		return false;
	}
	return appendMergedStrip(prev, first, count);
#endif
}

void RenderBackend::draw(const DrawDesc &desc)
{
	// A kick has ONE render surface, so recorded draws must not span framebuffer bindings: a
	// pending display clear followed by FBO draws would otherwise produce a mixed one-shot
	// kick, and a subsequent FBO read/delete could run before that kick completed. Flush
	// pending draws whenever the bound framebuffer differs from the frame's first draw.
	// SgxlOptionsExt::flush_on_fbchange = 0 disables the flush.
	{
		static uint32_t s_flushOnFbChangeLogs = 0u;
		if (runtime::ext().flush_on_fbchange != 0 && m_drawCount > 0u &&
			m_draws[0].m_framebuffer != m_boundFramebuffer)
		{
			if (s_flushOnFbChangeLogs < 8u)
			{
				s_flushOnFbChangeLogs++;
				SGXL_LOG_WARN("sgxl: flush pending frame on framebuffer change %u -> %u "
					"(draws=%u)", (unsigned)m_draws[0].m_framebuffer,
					(unsigned)m_boundFramebuffer, (unsigned)m_drawCount);
			}
			flushFrame();
		}
	}
	captureFrameSurface();
	{
		static uint32_t s_drawLogs = 0u;
		if (s_drawLogs < 40u)
		{
			SGXL_LOG_INFO("sgxl::RenderBackend: draw enter mode=0x%X count=%u first=%d "
				"program=%u attrs=%u draws=%u", desc.m_mode, desc.m_count, (int)desc.m_first,
				m_boundProgram, m_attributeCount, m_drawCount);
			s_drawLogs++;
		}
	}
	if (m_initialized == 0)
	{
		return;
	}
	if (m_boundProgram == 0)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: draw without a bound program");
		return;
	}
	// Non-triangle VDM primitive types crash the GPU (the line/point primitive-job word
	// layout is not verified); skip the draw safely rather than corrupting the kick.
	const uint32_t requestedPrimitive = backendPrimitiveType(desc.m_mode);
	if (requestedPrimitive != streams::kPrimitiveTriangles &&
		requestedPrimitive != streams::kPrimitiveLines &&
		requestedPrimitive != streams::kPrimitiveTriangleStrip &&
		requestedPrimitive != streams::kPrimitiveTriangleFan &&
		requestedPrimitive != streams::kPrimitivePoints)
	{
		static uint32_t s_nonTriangleWarned = 0u;
		if (s_nonTriangleWarned < 2u)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: non-triangle primitive mode 0x%X skipped "
				"(under debug)", desc.m_mode);
			s_nonTriangleWarned++;
		}
		return;
	}
	// Draws are recorded with their program; submitPendingFrame() splits them into
	// program groups and submits those as complete scenes (up to the RT scene budget).
	// A program change must NOT flush here: the whole logical frame is submitted at once.
	if (m_drawCount >= kg_maxDraws)
	{
		// The draw-record table is a real kick/staging budget (kg_maxDraws = 512 draws per
		// kick), not just an array size. Instead of silently dropping draws past the cap,
		// submit the recorded draws as a mid-frame kick and continue recording into a fresh
		// table. flushFrame() waits for the submitted kick, so the frame staging block and
		// driver state slots can be reused safely by this and following draws. Immediate-
		// mode heavy scenes are coalesced by the front end and normally never reach this.
		static uint32_t s_drawTableFlushLogs = 0u;
		if (s_drawTableFlushLogs < 8u)
		{
			s_drawTableFlushLogs++;
			SGXL_LOG_WARN("sgxl: draw record table full (%u draws); submitting mid-frame kick "
				"and continuing", (unsigned)kg_maxDraws);
		}
		flushFrame();
		if (m_drawCount >= kg_maxDraws || m_frameSubmitted != 0u)
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: draw record table full after mid-frame flush; "
				"draw dropped");
			return;
		}
	}
	if (fastMergeTriangleStrip(desc))
	{
		return;
	}
	DrawRecord &record = m_draws[m_drawCount];
	// Initialise only the fields the recording paths do not overwrite unconditionally. A
	// whole-record zero (sizeof ~1.4 KB) would add ~1.2 MB of writes per glesgear frame
	// (280 draws); every consumer is bounded by m_drawCount and reads only fields initialised
	// here or written by the branch that records the draw.
	record.m_desc = desc;
	record.m_framebuffer = m_boundFramebuffer;
	if (m_boundFramebuffer != 0u)
	{
		m_frameUsedFramebuffer = 1u;
	}
	record.m_program = m_boundProgram;
	record.m_indexDeviceAddress = 0u;
	record.m_indexCount = 0u;
	record.m_indexSize16Bit = 0u;
	record.m_attributeCount = 0u;
	record.m_streamDeviceAddress = 0u;
	record.m_uniformSize = 0u;
	record.m_state = 0u;
	record.m_stateEpoch = m_stateEpoch;
	record.m_uniformEpoch = m_uniformEpoch;
	record.m_vboStream = 0u;
	record.m_mergedStrip = 0u;
	record.m_mergedCapacity = 0u;
	record.m_mergedCount = 0u;
	record.m_mergedLastIndex = 0u;
	record.m_mergedIndexCpu = 0;
	// Number of source vertices referenced by the draw (indexed draws can reference fewer
	// vertices than their index count; primitive expansion can reference more).
	uint32_t vertexSpan = desc.m_count;
	// Query visibility state at draw time: snapshot the backend's active visibility counter
	// (set by Context::beginQuery/endQuery via IBackend::setQueryVisibility). The internal
	// glClear triangle is excluded: GL clears are not drawing commands for query purposes.
	record.m_queryState[0] = desc.m_queryExclude != 0u ? query::kNoCounterIndex
		: m_queryVisibilityIndex;
	record.m_queryState[1] = (record.m_queryState[0] == query::kNoCounterIndex)
		? 0u : m_queryVisibilityOp;
	if (record.m_queryState[0] < query::kVisibilityStrideWords)
	{
		// Conservative "GPU may still write this counter" mark: a later BeginQuery of a
		// query reusing the index will flush/wait before zeroing it.
		m_queryIndexOutstanding[record.m_queryState[0]] = 1u;
	}
	// Draw-time state/uniform snapshots (see DrawRecord): grouped submission builds the
	// kick later, so the live state/uniforms must not be used for it. The StateCache snapshot
	// is consumed only by an externally installed ProgramBundleProvider (m_provider != 0);
	// the default provider reads the explicit state snapshots already captured in m_desc, so
	// the normal path skips the 336-byte copy.
	if (m_provider != 0)
	{
		memcpy(&record.m_stateSnapshot, &m_state, sizeof(StateCache));
	}
	{
		ProgramRecord *drawProgram = findProgram(m_boundProgram);
		if (drawProgram != 0 && drawProgram->m_uniformSize != 0 &&
			drawProgram->m_uniformSize <= kg_maxDrawUniformBytes)
		{
			record.m_uniformSize = drawProgram->m_uniformSize;
			memcpy(&m_drawUniformData[m_drawCount * kg_maxDrawUniformBytes],
				drawProgram->m_uniformData, drawProgram->m_uniformSize);
		}
		else if (drawProgram != 0 && drawProgram->m_uniformSize > kg_maxDrawUniformBytes)
		{
			record.m_uniformSize = 0xFFFFFFFFu; // too big to snapshot: use the live buffer
		}
	}
	// Texture-unit snapshots. In the common case (no glUniform1i sampler remap) both arrays
	// are a plain copy of the backend's 16 unit handles; only draws with a valid remap walk
	// the mapping.
	if (desc.m_textureUnitRemapValid == 0u && desc.m_vertexTextureUnitRemapValid == 0u)
	{
		memcpy(record.m_textureHandles, m_textureUnitHandles,
			sizeof(record.m_textureHandles));
		memcpy(record.m_vertexTextureHandles, m_textureUnitHandles,
			sizeof(record.m_vertexTextureHandles));
	}
	else
	{
		for (uint32_t unit = 0; unit < kg_maxTextureUnits; unit++)
		{
			uint32_t sourceUnit = unit;
			if (desc.m_textureUnitRemapValid != 0u && unit < 16u)
			{
				const uint32_t mappedUnit = desc.m_textureUnitRemap[unit];
				if (mappedUnit < kg_maxTextureUnits)
				{
					sourceUnit = mappedUnit;
				}
			}
			record.m_textureHandles[unit] = m_textureUnitHandles[sourceUnit];
		}
		for (uint32_t unit = 0; unit < kg_maxTextureUnits; unit++)
		{
			uint32_t sourceUnit = unit;
			if (desc.m_vertexTextureUnitRemapValid != 0u && unit < 16u)
			{
				const uint32_t mappedUnit = desc.m_vertexTextureUnitRemap[unit];
				if (mappedUnit < kg_maxTextureUnits)
				{
					sourceUnit = mappedUnit;
				}
			}
			record.m_vertexTextureHandles[unit] = m_textureUnitHandles[sourceUnit];
		}
	}

	// GL instancing (glDrawArraysInstanced / glDrawElementsInstanced / glVertexAttribDivisor):
	// regular draws (instanceCount 0/1 and no divisor attributes) keep the regular path
	// below unchanged. Instanced draws are expanded into one stream + explicit index list.
	{
		bool hasDivisorAttribute = false;
		for (uint32_t i = 0u; i < m_attributeCount && i < kg_maxVertexAttributes; i++)
		{
			if (m_attributes[i].m_divisor != 0u)
			{
				hasDivisorAttribute = true;
				break;
			}
		}
		if (desc.m_instanceCount > 1u || hasDivisorAttribute)
		{
			if (!recordInstancedDraw(record, desc))
			{
				// recordInstancedDraw logged the concrete reason; skip the draw instead of
				// drawing a single instance with wrong per-instance attributes.
				return;
			}
			record.m_state = 1;
			m_drawCount++;
			return;
		}
	}

	if (desc.m_indexBuffer != 0)
	{
		BufferRecord *buffer = findBuffer(desc.m_indexBuffer);
		if (buffer == 0)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: draw with unknown index buffer");
			return;
		}
		record.m_indexDeviceAddress = m_generalArena.m_gpu + buffer->m_arenaOffset +
			desc.m_indexOffset;
		record.m_indexCount = desc.m_count;
		record.m_indexSize16Bit = desc.m_indexType == GL_UNSIGNED_SHORT ? 1u : 0u;
		if (m_generalArena.m_cpu != 0)
		{
			const uint32_t cacheOffset = desc.m_indexOffset;
			const uint32_t cacheCount = desc.m_count;
			const uint32_t cacheSize16 = record.m_indexSize16Bit;
			uint32_t maxIndex = 0u;
			if (buffer->m_indexCacheValid != 0u &&
				buffer->m_indexCacheOffset == cacheOffset &&
				buffer->m_indexCacheCount == cacheCount &&
				buffer->m_indexCacheSize16 == cacheSize16)
			{
				maxIndex = buffer->m_indexCacheMax;
			}
			else
			{
				const uint8_t *indexCpu = (const uint8_t *)m_generalArena.m_cpu +
					buffer->m_arenaOffset + desc.m_indexOffset;
				maxIndex = record.m_indexSize16Bit != 0u
					? backend::maxIndex16((const uint16_t *)indexCpu, desc.m_count)
					: backend::maxIndex32((const uint32_t *)indexCpu, desc.m_count);
				buffer->m_indexCacheOffset = cacheOffset;
				buffer->m_indexCacheCount = cacheCount;
				buffer->m_indexCacheSize16 = cacheSize16;
				buffer->m_indexCacheMax = maxIndex;
				buffer->m_indexCacheValid = 1u;
			}
			vertexSpan = maxIndex + 1u;
		}
	}
	else if (desc.m_indexType != 0 && desc.m_indices != 0)
	{
		const uint32_t indexBytes = desc.m_indexType == GL_UNSIGNED_SHORT ? 2u : 4u;

		void *cpu = 0;
		if (!reserveStaging(desc.m_count * indexBytes, 4u,
				&record.m_indexDeviceAddress, &cpu))
		{
			return;
		}

		// Scan the caller's (usually cached) index array, not the uncached staging copy:
		// per-load latency on uncached 16-bit reads dominated indexed draws.
		const uint32_t maxIndex = indexBytes == 2u
			? backend::maxIndex16((const uint16_t *)desc.m_indices, desc.m_count)
			: backend::maxIndex32((const uint32_t *)desc.m_indices, desc.m_count);
		memcpy(cpu, desc.m_indices, desc.m_count * indexBytes);
		record.m_indexCount = desc.m_count;
		record.m_indexSize16Bit = indexBytes == 2u ? 1u : 0u;
		vertexSpan = maxIndex + 1u;
	}
	else
	{
		// Non-indexed glDrawArrays: synthesize a sequential index list.
		const uint32_t indexCount = desc.m_count;
		const uint32_t firstIndex = (uint32_t)desc.m_first;
		if (desc.m_count > 65535u)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: non-indexed draw > 65535 vertices "
				"unsupported");
			return;
		}
		if (firstIndex + indexCount > 65536u)
		{
			SGXL_LOG_WARN("sgxl::RenderBackend: non-indexed draw range [%u,%u) exceeds "
				"the 16-bit index range; draw skipped", firstIndex, firstIndex + indexCount);
			return;
		}
		// Synthesized indices are first..first+count-1 and the PDS fetches vertices by that
		// absolute index from the stream base. VBO streams are addressed from the buffer
		// base, but client/fixed/assembled streams are copies starting at vertex 0, so
		// they must include the prefix vertices [0, first) as well.
		vertexSpan = firstIndex + indexCount;
		// Persistent sequential index lists in CDRAM: the VDM reads indices
		// first..first+count-1 from indexBase + i*2, so with an absolute-index PDS stream
		// (VBO base or staged span base) the pre-built list serves ANY first value, not just
		// first==0. Even first values use list0 at first*2; odd first values use the shifted
		// list1 (1..65535) at (first-1)*2, keeping the index base 4-byte aligned. This avoids
		// the per-draw index copy + sequential template for glesgear's 277 first>0 strips and
		// the 60 KB/frame copy at 30k vertices. Disable with
		// SgxlOptionsExt::persistent_index_first = 0.
		const bool persistentBase = m_persistentIndexEnabled != 0u &&
			m_persistentIndexGpu != 0u && firstIndex + indexCount <= m_persistentIndexCapacity;
		const bool persistentFirstOk = firstIndex == 0u ||
			(m_persistentIndexFirstEnabled != 0u && m_persistentIndexShiftGpu != 0u);
		if (persistentBase && persistentFirstOk)
		{
			GpuAddress indexBase;
			if (firstIndex == 0u)
			{
				indexBase = m_persistentIndexGpu;
			}
			else if ((firstIndex & 1u) == 0u)
			{
				indexBase = m_persistentIndexGpu + firstIndex * 2u;
			}
			else
			{
				indexBase = m_persistentIndexShiftGpu + (firstIndex - 1u) * 2u;
			}
			record.m_indexDeviceAddress = indexBase;
			record.m_indexCount = desc.m_count;
			record.m_indexSize16Bit = 1u;
			static uint32_t s_persistentIndexLogs = 0u;
			if (s_persistentIndexLogs < 2u)
			{
				s_persistentIndexLogs++;
				SGXL_LOG_INFO("sgxl::RenderBackend: non-indexed draw uses persistent index "
					"list first=%u count=%u addr=0x%08X", firstIndex, indexCount, indexBase);
			}
		}
		else
		{
			void *cpu = 0;
			if (!reserveStaging(desc.m_count * 2u, 4u, &record.m_indexDeviceAddress, &cpu))
			{
				return;
			}
			// Generate the ascending index run in a cached template and copy it to the
			// uncached staging span as 32-bit words. Writing 16-bit indices straight into
			// uncached memory is slow (~0.4-0.8 ms/frame at 30k vertices); the template is
			// refilled only when the first index changes or a longer run is requested.
			if (m_sequentialIndexTemplateCapacity < indexCount)
			{
				const uint32_t newCapacity = (indexCount + 4095u) & ~4095u;
				uint16_t *grown = (uint16_t *)mem::allocate(
					newCapacity * (uint32_t)sizeof(uint16_t), 16u);
				if (grown != 0)
				{
					if (m_sequentialIndexTemplate != 0)
					{
						mem::deallocate(m_sequentialIndexTemplate);
					}
					m_sequentialIndexTemplate = grown;
					m_sequentialIndexTemplateCapacity = newCapacity;
					m_sequentialIndexTemplateCount = 0;
					m_sequentialIndexTemplateFirst = firstIndex;
				}
			}
			if (m_sequentialIndexTemplate != 0 &&
				m_sequentialIndexTemplateCapacity >= indexCount)
			{
				if (m_sequentialIndexTemplateFirst != firstIndex ||
					m_sequentialIndexTemplateCount < indexCount)
				{
					uint32_t fillStart = (m_sequentialIndexTemplateFirst == firstIndex)
						? m_sequentialIndexTemplateCount : 0u;
					for (uint32_t i = fillStart; i < indexCount; i++)
					{
						m_sequentialIndexTemplate[i] = (uint16_t)(firstIndex + i);
					}
					m_sequentialIndexTemplateFirst = firstIndex;
					m_sequentialIndexTemplateCount = indexCount;
				}
				memcpy(cpu, m_sequentialIndexTemplate,
					indexCount * (uint32_t)sizeof(uint16_t));
			}
			else
			{
				// Allocation failure fallback: synthesize directly into staging.
				uint16_t *indices = (uint16_t *)cpu;
				for (uint32_t i = 0; i < indexCount; i++)
				{
					indices[i] = (uint16_t)(desc.m_first + (int32_t)i);
				}
			}
			record.m_indexCount = desc.m_count;
			record.m_indexSize16Bit = 1u;
		}
	}

	// Client-side vertex attributes are only valid for this call: stage one vertex span into
	// the frame staging block and record per-attribute offsets/strides. The stride/span
	// derivation is pure and host-tested in backend/vertex_staging.h.
	record.m_attributeCount = 0;
	record.m_streamDeviceAddress = 0;
	bool hasFixedAttributes = false;
	for (uint32_t i = 0; i < m_attributeCount && i < kg_maxVertexAttributes; i++)
	{
		if (m_attributes[i].m_hasFixedValue != 0u)
		{
			hasFixedAttributes = true;
			break;
		}
	}
	if (hasFixedAttributes)
	{
		// A disabled GL attribute (leading or otherwise) is materialised as its GL generic
		// constant value. The single-stream ProgramLayer layout cannot express per-attribute
		// stride-0 fetches, so assemble one interleaved span (VBO/client/fixed sources) in
		// the frame staging block. Only draws with fixed attributes pay this copy.
		struct FixedStageSlot
		{
			uint32_t m_offset;
			uint32_t m_bytes;
			uint32_t m_stride;
			const uint8_t *m_source;
			uint32_t m_fixed;
			float m_fixedValue[4];
		};
		FixedStageSlot slots[kg_maxVertexAttributes];
		zeroBytes(slots, sizeof(slots));
		uint32_t slotCount = 0;
		uint32_t streamStride = 0;
		bool assemblyOk = true;
		const uint32_t vertices = vertexSpan != 0u ? vertexSpan : 1u;
		for (uint32_t i = 0; i < m_attributeCount && i < kg_maxVertexAttributes; i++)
		{
			const VertexAttributeDesc &attribute = m_attributes[i];
			FixedStageSlot &slot = slots[slotCount];
			slot.m_fixed = attribute.m_hasFixedValue;
			slot.m_offset = streamStride;
			uint32_t bytes = 0;
			if (slot.m_fixed != 0u)
			{
				bytes = 16u;
				slot.m_stride = 16u;
				for (uint32_t k = 0; k < 4u; k++) { slot.m_fixedValue[k] = attribute.m_fixedValue[k]; }
			}
			else
			{
				bytes = attribute.m_size *
					backend::vertexAttributeTypeBytes(attribute.m_type);
				if (bytes == 0u)
				{
					SGXL_LOG_ERROR("sgxl::RenderBackend: fixed-attribute assembly: invalid "
						"attribute format (type=0x%X size=%u)", attribute.m_type,
						attribute.m_size);
					assemblyOk = false;
					break;
				}
				if (attribute.m_buffer != 0u)
				{
					BufferRecord *vertexBuffer = findBuffer(attribute.m_buffer);
					if (vertexBuffer == 0 || m_generalArena.m_cpu == 0)
					{
						SGXL_LOG_ERROR("sgxl::RenderBackend: fixed-attribute assembly: missing "
							"vertex buffer %u", (unsigned)attribute.m_buffer);
						assemblyOk = false;
						break;
					}
					const uint32_t tight = bytes;
					const uint32_t effStride = attribute.m_stride != 0u
						? attribute.m_stride : tight;
					uint64_t boundsEnd = attribute.m_offset;
					if (vertexSpan > 1u)
					{
						boundsEnd += (uint64_t)(vertexSpan - 1u) * effStride;
					}
					boundsEnd += tight;
					if (attribute.m_offset > vertexBuffer->m_size ||
						boundsEnd > vertexBuffer->m_size)
					{
						SGXL_LOG_ERROR("sgxl::RenderBackend: fixed-attribute assembly: vertex "
							"attribute out of buffer bounds (buffer=%u size=%u offset=%u "
							"stride=%u span=%u)", (unsigned)attribute.m_buffer,
							(unsigned)vertexBuffer->m_size, (unsigned)attribute.m_offset,
							(unsigned)effStride, (unsigned)vertexSpan);
						assemblyOk = false;
						break;
					}
					slot.m_source = (const uint8_t *)m_generalArena.m_cpu +
						vertexBuffer->m_arenaOffset + attribute.m_offset;
					slot.m_stride = effStride;
				}
				else if (attribute.m_clientPointer != 0)
				{
					slot.m_source = (const uint8_t *)attribute.m_clientPointer;
					slot.m_stride = attribute.m_stride != 0u ? attribute.m_stride : bytes;
				}
				else
				{
					assemblyOk = false;
					break;
				}
			}
			slot.m_bytes = bytes;
			streamStride = (streamStride + bytes + 3u) & ~3u;
			slotCount++;
		}
		const uint64_t totalBytes = (uint64_t)vertices * (uint64_t)streamStride;
		GpuAddress streamAddress = 0u;
		void *cpu = 0;
		if (!assemblyOk || streamStride == 0u || totalBytes == 0u ||
			totalBytes > 0xFFFFFFFFu ||
			!reserveStaging((uint32_t)totalBytes, 16u, &streamAddress, &cpu))
		{
			SGXL_LOG_ERROR("sgxl::RenderBackend: fixed-attribute vertex stream assembly "
				"failed (attrs=%u slots=%u verts=%u stride=%u bytes=%llu)", m_attributeCount,
				(unsigned)slotCount, (unsigned)vertices, (unsigned)streamStride,
				(unsigned long long)totalBytes);
			return;
		}
		uint8_t *dst = (uint8_t *)cpu;
		for (uint32_t v = 0; v < vertices; v++)
		{
			uint8_t *dstVertex = dst + (size_t)v * streamStride;
			for (uint32_t s = 0; s < slotCount; s++)
			{
				const FixedStageSlot &slot = slots[s];
				uint8_t *out = dstVertex + slot.m_offset;
				if (slot.m_fixed != 0u)
				{
					memcpy(out, slot.m_fixedValue, 16u);
				}
				else
				{
					memcpy(out, slot.m_source + (size_t)v * slot.m_stride, slot.m_bytes);
				}
			}
		}
		record.m_streamDeviceAddress = streamAddress;
		for (uint32_t i = 0; i < slotCount; i++)
		{
			const VertexAttributeDesc &attribute = m_attributes[i];
			const uint32_t index = record.m_attributeCount++;
			record.m_attributeOffsets[index] = slots[i].m_offset;
			record.m_attributeStrides[index] = streamStride;
			record.m_attributeRegisters[index] = attribute.m_registerIndex;
			record.m_attributeSizes[index] = attribute.m_size;
			record.m_attributeTypes[index] = attribute.m_type;
			record.m_attributeFixedPvr[index] = attribute.m_fixedPvr;
			record.m_attributeNormalized[index] = attribute.m_normalized;
		}
	}
	else
	{
		backend::ClientVertexAttribute clientAttrs[kg_maxVertexAttributes];
		uint32_t clientAttrIndices[kg_maxVertexAttributes];
		uint32_t clientAttrCount = 0u;
		for (uint32_t i = 0; i < m_attributeCount && i < kg_maxVertexAttributes; i++)
		{
			const VertexAttributeDesc &attribute = m_attributes[i];
			if (attribute.m_buffer != 0 || attribute.m_clientPointer == 0)
			{
				continue;
			}
			clientAttrIndices[clientAttrCount] = i;
			backend::ClientVertexAttribute &entry = clientAttrs[clientAttrCount++];
			entry.m_pointer = (const uint8_t *)attribute.m_clientPointer;
			entry.m_size = attribute.m_size;
			entry.m_type = attribute.m_type;
			entry.m_stride = attribute.m_stride;
		}
		const backend::ClientVertexStaging staging = backend::computeClientVertexStaging(clientAttrs,
			clientAttrCount, vertexSpan);
		// The ProgramLayer bundle fetches every attribute from ONE interleaved vertex stream:
		// (stream base + attribute byte offset) with a single shared stream stride (see
		// program_bundle_provider.cpp ensureDrawVariants and emit/pds_program.cpp). GL state,
		// however, stores a buffer + byte offset + stride PER attribute. Keep the zero-copy
		// single-stream path only when all active attributes share one source base (one VBO,
		// or the staged client span) and one effective stride. Otherwise -- separate VBOs
		// (uniform_buffers), a VBO/client mix, or per-attribute tight arrays with different
		// element sizes -- assemble one interleaved staging stream below so every attribute
		// keeps its own bound VBO + byte offset + stride.
		bool singleStreamOk = true;
		uint32_t singleStreamCommonStride = 0u;
		{
			uint32_t commonStride = 0u;
			uint32_t commonBuffer = 0u;
			bool sawVbo = false;
			bool sawClient = false;
			for (uint32_t i = 0; i < m_attributeCount && i < kg_maxVertexAttributes; i++)
			{
				const VertexAttributeDesc &attribute = m_attributes[i];
				if (attribute.m_hasFixedValue != 0u)
				{
					singleStreamOk = false;
					break;
				}
				const uint32_t tight = attribute.m_size *
					backend::vertexAttributeTypeBytes(attribute.m_type);
				const uint32_t effectiveStride = attribute.m_stride != 0u ?
					attribute.m_stride : tight;
				if (effectiveStride == 0u ||
					(commonStride != 0u && effectiveStride != commonStride))
				{
					singleStreamOk = false;
					break;
				}
				commonStride = effectiveStride;
				if (attribute.m_buffer != 0u)
				{
					if (sawClient || (sawVbo && attribute.m_buffer != commonBuffer))
					{
						singleStreamOk = false;
						break;
					}
					sawVbo = true;
					commonBuffer = attribute.m_buffer;
				}
				else if (attribute.m_clientPointer != 0u)
				{
					if (sawVbo)
					{
						singleStreamOk = false;
						break;
					}
					sawClient = true;
				}
				else
				{
					singleStreamOk = false;
					break;
				}
			}
			singleStreamCommonStride = commonStride;
		}
		// Separate client arrays are only safe on the single-stream path when
		// computeClientVertexStaging checked their span and the common stride matches the
		// staging stride. Equal tight strides alone are not enough (separate allocations with
		// a gap are not one contiguous span). The compact client staging path below rebuilds
		// the ranges itself and patches per-attribute offsets; when that path is unavailable,
		// fall through to the mixed assembler instead of using an unchecked span.
		if (singleStreamOk && clientAttrCount != 0u &&
			(staging.m_valid == 0u || staging.m_stride != singleStreamCommonStride))
		{
			singleStreamOk = false;
		}
		bool mixedAssembled = false;
		if (!singleStreamOk)
		{
			// Heterogeneous attribute sources/strides: assemble one interleaved vertex stream
			// in frame staging (multiple VBOs, VBO+client mix, mixed client strides, ...).
			// The single-stream ProgramLayer layout cannot express per-attribute addresses or
			// per-attribute strides directly.
			struct MixSlot
			{
				uint32_t m_attributeIndex;
				uint32_t m_offset;
				uint32_t m_bytes;
				uint32_t m_stride;
				const uint8_t *m_source;
			};
			MixSlot mixSlots[kg_maxVertexAttributes];
			zeroBytes(mixSlots, sizeof(mixSlots));
			uint32_t mixCount = 0u;
			uint32_t mixStride = 0u;
			bool mixOk = true;
			const uint32_t mixVertices = vertexSpan != 0u ? vertexSpan : 1u;
			for (uint32_t i = 0; i < m_attributeCount && i < kg_maxVertexAttributes; i++)
			{
				const VertexAttributeDesc &attribute = m_attributes[i];
				if (attribute.m_hasFixedValue != 0u)
				{
					mixOk = false;
					break;
				}
				if (attribute.m_buffer == 0u && attribute.m_clientPointer == 0)
				{
					continue;
				}
				const uint32_t bytes = attribute.m_size *
					backend::vertexAttributeTypeBytes(attribute.m_type);
				if (bytes == 0u)
				{
					mixOk = false;
					break;
				}
				MixSlot &slot = mixSlots[mixCount];
				slot.m_attributeIndex = i;
				slot.m_bytes = bytes;
				slot.m_offset = mixStride;
				if (attribute.m_buffer != 0u)
				{
					BufferRecord *vertexBuffer = findBuffer(attribute.m_buffer);
					if (vertexBuffer == 0 || m_generalArena.m_cpu == 0)
					{
						mixOk = false;
						break;
					}
					const uint32_t effStride = attribute.m_stride != 0u
						? attribute.m_stride : bytes;
					uint64_t end = attribute.m_offset;
					if (mixVertices > 1u)
					{
						end += (uint64_t)(mixVertices - 1u) * effStride;
					}
					end += bytes;
					if (attribute.m_offset > vertexBuffer->m_size ||
						end > vertexBuffer->m_size)
					{
						mixOk = false;
						break;
					}
					slot.m_source = (const uint8_t *)m_generalArena.m_cpu +
						vertexBuffer->m_arenaOffset + attribute.m_offset;
					slot.m_stride = effStride;
				}
				else
				{
					slot.m_source = (const uint8_t *)attribute.m_clientPointer;
					slot.m_stride = attribute.m_stride != 0u ? attribute.m_stride : bytes;
				}
				mixStride = (mixStride + bytes + 3u) & ~3u;
				mixCount++;
			}
			if (!mixOk || mixCount == 0u || mixStride == 0u)
			{
				SGXL_LOG_ERROR("sgxl::RenderBackend: vertex attribute stream assembly failed "
					"(attrs=%u slots=%u stride=%u)", m_attributeCount, mixCount, mixStride);
				return;
			}
			const uint64_t totalBytes = (uint64_t)mixVertices * (uint64_t)mixStride;
			GpuAddress mixAddress = 0u;
			void *mixCpu = 0;
			if (totalBytes > 0xFFFFFFFFu ||
				!reserveStaging((uint32_t)totalBytes, 16u, &mixAddress, &mixCpu))
			{
				SGXL_LOG_ERROR("sgxl::RenderBackend: vertex attribute stream staging failed "
					"(bytes=%llu); draw skipped", (unsigned long long)totalBytes);
				return;
			}
			uint8_t *dst = (uint8_t *)mixCpu;
			for (uint32_t v = 0; v < mixVertices; v++)
			{
				uint8_t *dstVertex = dst + (size_t)v * mixStride;
				for (uint32_t s = 0; s < mixCount; s++)
				{
					memcpy(dstVertex + mixSlots[s].m_offset,
						mixSlots[s].m_source + (size_t)v * mixSlots[s].m_stride,
						mixSlots[s].m_bytes);
				}
			}
			{
				static uint32_t s_streamAssemblyLogs = 0u;
				if (s_streamAssemblyLogs < 8u)
				{
					s_streamAssemblyLogs++;
					SGXL_LOG_INFO("sgxl: vertex stream assembly attrs=%u slots=%u stride=%u "
						"verts=%u bytes=%llu addr=0x%08X (per-attribute VBO/offset/stride)",
						(unsigned)m_attributeCount, (unsigned)mixCount, (unsigned)mixStride,
						(unsigned)mixVertices, (unsigned long long)totalBytes,
						(unsigned)mixAddress);
				}
			}
			record.m_streamDeviceAddress = mixAddress;
			for (uint32_t s = 0; s < mixCount; s++)
			{
				const VertexAttributeDesc &attribute = m_attributes[mixSlots[s].m_attributeIndex];
				const uint32_t index = record.m_attributeCount++;
				record.m_attributeOffsets[index] = mixSlots[s].m_offset;
				record.m_attributeStrides[index] = mixStride;
				record.m_attributeRegisters[index] = attribute.m_registerIndex;
				record.m_attributeSizes[index] = attribute.m_size;
				record.m_attributeTypes[index] = attribute.m_type;
				record.m_attributeFixedPvr[index] = attribute.m_fixedPvr;
				record.m_attributeNormalized[index] = attribute.m_normalized;
			}
			mixedAssembled = true;
		}
		if (!mixedAssembled)
		{
			// Single-stream path. With compact client staging (default;
			// SgxlOptionsExt::client_span_compact) the client arrays' actual byte ranges are
			// packed tightly (buildClientStageRegions): this handles interleaved and separate
			// arrays correctly and avoids copying the gaps between separate arrays
			// (camera/illumination/skybox bunny pos+normals: ~245 KB less copied per draw).
			bool clientCompactStaged = false;
			if (clientAttrCount != 0u && runtime::ext().client_span_compact != 0)
			{
				ClientStageRegion regions[kg_maxVertexAttributes];
				uint32_t attrRegion[kg_maxVertexAttributes];
				uint32_t regionCount = 0u;
				uint32_t totalBytes = 0u;
				if (buildClientStageRegions(clientAttrs, clientAttrCount, vertexSpan,
						singleStreamCommonStride, regions, kg_maxVertexAttributes,
						&regionCount, &totalBytes, attrRegion))
				{
					uint32_t compactAttrOffsets[kg_maxVertexAttributes];
					for (uint32_t c = 0u; c < clientAttrCount; c++)
					{
						const VertexAttributeDesc &attribute =
							m_attributes[clientAttrIndices[c]];
						const ClientStageRegion &region = regions[attrRegion[c]];
						// region.m_source is the lowest client pointer of the coalesced range,
						// so this pointer delta is the attribute's byte position inside the
						// copied region (same arithmetic the single-span path uses).
						compactAttrOffsets[c] = region.m_stagedOffset +
							(uint32_t)((const uint8_t *)attribute.m_clientPointer -
								region.m_source);
					}
					GpuAddress compactAddress = 0u;
					bool compactCached = false;
					if ((m_fixMask & 0x200u) == 0u)
					{
						// Content-verified persistent copy: unchanged client arrays skip the
						// per-frame USER_NC staging write entirely.
						const void *regionSources[kg_maxVertexAttributes];
						uint32_t regionBytes[kg_maxVertexAttributes];
						uint32_t regionOffsets[kg_maxVertexAttributes];
						for (uint32_t r = 0u; r < regionCount; r++)
						{
							regionSources[r] = regions[r].m_source;
							regionBytes[r] = regions[r].m_bytes;
							regionOffsets[r] = regions[r].m_stagedOffset;
						}
						compactCached = tryClientStageCache(regionSources, regionBytes,
							regionOffsets, regionCount, totalBytes,
							(uint32_t)staging.m_stride, compactAttrOffsets,
							clientAttrCount, &compactAddress);
					}
					if (!compactCached)
					{
						void *cpu = 0;
						if (!reserveStaging(totalBytes, 16u, &compactAddress, &cpu))
						{
							SGXL_LOG_ERROR("sgxl::RenderBackend: compact client vertex staging "
								"failed (bytes=%u attrs=%u); draw skipped", totalBytes,
								(unsigned)clientAttrCount);
							return;
						}
						const bool threadCopy = runtime::ext().threaded_staging != 0;
#ifdef SGXL_OPTION_PROFILE
						const uint64_t profCopyStart = sgxl::time::getProcessTimeUs();
#endif
						for (uint32_t r = 0u; r < regionCount; r++)
						{
							uint8_t *dst = (uint8_t *)cpu + regions[r].m_stagedOffset;
							const uint8_t *src = (const uint8_t *)regions[r].m_source;
							const uint32_t bytes = regions[r].m_bytes;
#ifdef SGXL_OPTION_THREADED_STAGING
							if (threadCopy)
							{
								const bool aligned = ((bytes & 3u) == 0u) &&
									(((uintptr_t)src & 3u) == 0u) &&
									(((uintptr_t)dst & 3u) == 0u);
								if (aligned && cpuCopyPoolSubmit(dst, src, bytes))
								{
									continue;
								}
							}
#endif
							memcpy(dst, src, bytes);
						}
#ifdef SGXL_OPTION_PROFILE
						g_profClientCopyUs += sgxl::time::getProcessTimeUs() - profCopyStart;
						g_profClientCopyBytes += totalBytes;
						g_profClientCopyCalls++;
#endif
						// Mask bit 0x200 (off in the fixed 0xFD mask) disables the content-verified client
						// cache and forces this per-frame staging copy.
					}
					record.m_streamDeviceAddress = compactAddress;
					for (uint32_t c = 0u; c < clientAttrCount; c++)
					{
						const VertexAttributeDesc &attribute =
							m_attributes[clientAttrIndices[c]];
						const uint32_t index = record.m_attributeCount++;
						record.m_attributeOffsets[index] = compactAttrOffsets[c];
						record.m_attributeStrides[index] = staging.m_stride;
						record.m_attributeRegisters[index] = attribute.m_registerIndex;
						record.m_attributeSizes[index] = attribute.m_size;
						record.m_attributeTypes[index] = attribute.m_type;
						record.m_attributeFixedPvr[index] = attribute.m_fixedPvr;
						record.m_attributeNormalized[index] = attribute.m_normalized;
					}
					clientCompactStaged = true;
				}
			}
			if (!clientCompactStaged)
			{
				// VBO-only zero-copy single stream, or the single-span client staging path.
				GpuAddress streamAddress = 0u;
				if (clientAttrCount != 0u)
				{
					if (staging.m_valid == 0u || staging.m_bytes == 0u)
					{
						SGXL_LOG_ERROR("sgxl::RenderBackend: client span staging invalid "
							"(attrs=%u bytes=%u); draw skipped", (unsigned)clientAttrCount,
							(unsigned)staging.m_bytes);
						return;
					}
					void *cpu = 0;
					if (!reserveStaging(staging.m_bytes, 16u, &streamAddress, &cpu))
					{
						SGXL_LOG_ERROR("sgxl::RenderBackend: client vertex staging failed "
							"(bytes=%u); draw skipped", staging.m_bytes);
						return;
					}
					memcpy(cpu, staging.m_base, staging.m_bytes);
					record.m_streamDeviceAddress = streamAddress;
				}
				for (uint32_t i = 0; i < m_attributeCount && i < kg_maxVertexAttributes; i++)
				{
					const VertexAttributeDesc &attribute = m_attributes[i];
					uint32_t offset = attribute.m_offset;
					const uint32_t tight = attribute.m_size *
						backend::vertexAttributeTypeBytes(attribute.m_type);
					const uint32_t effectiveStride = attribute.m_stride != 0u ?
						attribute.m_stride : tight;
					uint32_t stride = effectiveStride;
					if (attribute.m_buffer != 0)
					{
						BufferRecord *vertexBuffer = findBuffer(attribute.m_buffer);
						if (vertexBuffer != 0)
						{
							// Defensive bounds check: an attribute offset/stride outside the buffer would
							// make the vertex PDS fetch from an invalid address and fault the GPU.
							uint64_t end = attribute.m_offset;
							if (vertexSpan > 1u)
							{
								end += (uint64_t)(vertexSpan - 1u) * effectiveStride;
							}
							end += tight;
							if (attribute.m_offset > vertexBuffer->m_size ||
								end > vertexBuffer->m_size)
							{
								SGXL_LOG_ERROR("sgxl::RenderBackend: vertex attribute out of buffer "
									"bounds (buffer=%u size=%u offset=%u stride=%u span=%u tight=%u)",
									(unsigned)attribute.m_buffer, (unsigned)vertexBuffer->m_size,
									(unsigned)attribute.m_offset, (unsigned)effectiveStride,
									(unsigned)vertexSpan, (unsigned)tight);
								return;
							}
							if (record.m_streamDeviceAddress == 0u)
							{
								// The PDS patches each attribute word as streamBase + attribute
								// byte offset, so the stream base is the buffer start. Folding the
								// first attribute's own offset into the base would double-count it
								// for VBO+offset draws.
								record.m_streamDeviceAddress =
									m_generalArena.m_gpu + vertexBuffer->m_arenaOffset;
							}
						}
					}
					else if (attribute.m_clientPointer != 0)
					{
						offset = (uint32_t)((const uint8_t *)attribute.m_clientPointer -
							staging.m_base);
						stride = staging.m_stride;
					}
					else
					{
						continue;
					}
					const uint32_t index = record.m_attributeCount;
					record.m_attributeOffsets[index] = offset;
					record.m_attributeStrides[index] = stride;
					record.m_attributeRegisters[index] = attribute.m_registerIndex;
					record.m_attributeSizes[index] = attribute.m_size;
					record.m_attributeTypes[index] = attribute.m_type;
					record.m_attributeFixedPvr[index] = attribute.m_fixedPvr;
					record.m_attributeNormalized[index] = attribute.m_normalized;
					record.m_attributeCount++;
				}
			}
		}
		}
	// A non-client VBO stream can be merged with a following compatible triangle strip.
	record.m_vboStream = 1u;
	if (hasFixedAttributes)
	{
		record.m_vboStream = 0u;
	}
	{
		bool allVbo = record.m_attributeCount != 0u;
		for (uint32_t i = 0; i < m_attributeCount && i < kg_maxVertexAttributes; i++)
		{
			if (m_attributes[i].m_buffer == 0u || m_attributes[i].m_hasFixedValue != 0u ||
				m_attributes[i].m_clientPointer != 0)
			{
				allVbo = false;
				break;
			}
		}
		record.m_vboStream = allVbo ? 1u : 0u;
	}
	if (tryMergeTriangleStrip(record))
	{
		return;
	}
	record.m_state = 1;
	m_drawCount++;
	if (m_drawCount == 1u && m_frameIndex == 0u)
	{
		SGXL_LOG_INFO("sgxl: draw recorded attrs=%u off0=%u stride0=%u count=%u "
			"index=0x%08X", record.m_attributeCount, record.m_attributeOffsets[0],
			record.m_attributeStrides[0], record.m_desc.m_count,
			record.m_indexDeviceAddress);
	}
}

void RenderBackend::drawFfp(const FfpDrawDesc &desc)
{
	SGXL_UNUSED(desc);
	if (m_missingBundleLogged == 0)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: GL1 fixed-function draws are not wired yet "
			"(FFP program generation is WP5)");
		m_missingBundleLogged = 1;
	}
}

bool RenderBackend::readDepthPixels(const ReadPixelsDesc &desc)
{
	if (m_initialized == 0 || m_driver == 0 || desc.m_pixels == 0 ||
		desc.m_width == 0 || desc.m_height == 0)
	{
		return false;
	}
	// Depth source: the bound framebuffer's depth attachment when it has one, else the display
	// depth surface.
	const FramebufferRecord *framebuffer = getBoundFramebufferRecord();
	const bool fboDepth = framebuffer != 0 && framebuffer->m_depthValid != 0u &&
		framebuffer->m_depthCpu != 0;
	if (!fboDepth && (m_display == 0 || m_depthSurface.m_valid == 0u ||
		m_depthSurface.m_cpu == 0))
	{
		return false;
	}
	const uint32_t depthMsaa = fboDepth ? framebuffer->m_msaaMode : m_msaaMode;
	if (depthMsaa != 0u)
	{
		// Sample-rate depth layout is not addressed by the pixel-rate readback path yet.
		SGXL_LOG_WARN("sgxl::RenderBackend: depth readback is not supported on an MSAA "
			"surface (mode=%u)", depthMsaa);
		return false;
	}
	const uint32_t depthZlsControl = fboDepth ? framebuffer->m_depthZlsControl
		: m_depthZlsControl;
	// Supported external-Z surface formats: packed S8D24 (I24ZI8S) and D16 (I16ZI16Z).
	const uint32_t depthFormat = depthZlsControl & 0x07E00000u;
	const bool packedS8D24 = depthFormat == 0x01200000u;
	const bool depth16 = depthFormat == 0x02400000u;
	if (!packedS8D24 && !depth16)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: depth readback unsupported surface (zls=0x%08X)",
			depthZlsControl);
		return false;
	}
	const uint32_t bytesPerSample = packedS8D24 ? 4u : 2u;
	const uint32_t displayWidth = fboDepth ? framebuffer->m_depthWidth
		: m_display->getWidth();
	const uint32_t displayHeight = fboDepth ? framebuffer->m_depthHeight
		: m_display->getHeight();
	const uint32_t strideSamples = fboDepth ? framebuffer->m_depthStridePixels
		: m_display->getPitch();
	const int32_t x = desc.m_x;
	const int32_t y = desc.m_y;
	if (x < 0 || y < 0 || (uint32_t)x + desc.m_width > displayWidth ||
		(uint32_t)y + desc.m_height > displayHeight || strideSamples < displayWidth ||
		(strideSamples & 31u) != 0u)
	{
		return false;
	}
	const bool floatOutput = desc.m_type == GL_FLOAT; // GL_FLOAT (else GL_UNSIGNED_SHORT)
	const uint32_t elementBytes = floatOutput ? 4u : 2u;
	const uint32_t rowBytes = desc.m_rowLength != 0u ? desc.m_rowLength
		: desc.m_width * elementBytes;
	if (rowBytes < desc.m_width * elementBytes)
	{
		return false;
	}
	// Wait for the GPU and read the CPU-mapped external depth surface. Layout (GPU Users
	// Guide): 32x32 tiles in scanline order, 32x32 values in scanline order inside a tile;
	// D16 = little-endian uint16 (depth 0..1 scaled by 65535).
	m_driver->finish();
	static uint32_t s_depthReadLogs = 0u;
	if (s_depthReadLogs < 4u)
	{
		s_depthReadLogs++;
		SGXL_LOG_INFO("sgxl::RenderBackend: depth readback %d,%d %ux%u type=%s stride=%u",
			x, y, desc.m_width, desc.m_height, floatOutput ? "float" : "ushort",
			strideSamples);
	}
	const uint32_t tilesPerRow = strideSamples / 32u;
	const uint32_t kTileBytes = 32u * 32u * bytesPerSample;
	const uint8_t *depthBase = (const uint8_t *)(fboDepth
		? framebuffer->m_depthCpu : m_depthSurface.m_cpu);
	for (uint32_t row = 0; row < desc.m_height; row++)
	{
		const uint32_t glY = (uint32_t)y + row;
		// GL rows are bottom-up. Display depth surfaces are top-down in memory (scanout row 0
		// is the screen top), while off-screen FBO surfaces render with the unflipped viewport
		// (fixing the FBO texture orientation, docs/design/F16_RENDER_TARGET.md), so their
		// memory row 0 is the GL bottom row. Convert to the surface's memory row accordingly.
		const uint32_t memoryY = fboDepth ? glY : (displayHeight - 1u - glY);
		uint8_t *destinationRow = (uint8_t *)desc.m_pixels + (size_t)row * rowBytes;
		for (uint32_t column = 0; column < desc.m_width; column++)
		{
			const uint32_t pixelX = (uint32_t)x + column;
			const uint32_t tileIndex = (memoryY / 32u) * tilesPerRow + (pixelX / 32u);
			const uint32_t tileOffset = tileIndex * kTileBytes +
				(((memoryY & 31u) * 32u + (pixelX & 31u)) * bytesPerSample);
			if (packedS8D24)
			{
				// S8D24: 4-byte word, depth in bits [23:0] (stencil in [31:24]).
				const uint32_t word = *(const uint32_t *)(depthBase + tileOffset);
				const uint32_t depth24 = word & 0x00FFFFFFu;
				if (floatOutput)
				{
					((float *)destinationRow)[column] = (float)depth24 / 16777215.0f;
				}
				else
				{
					((uint16_t *)destinationRow)[column] = (uint16_t)(depth24 >> 8u);
				}
			}
			else
			{
				const uint16_t raw = *(const uint16_t *)(depthBase + tileOffset);
				if (floatOutput)
				{
					((float *)destinationRow)[column] = (float)raw / 65535.0f;
				}
				else
				{
					((uint16_t *)destinationRow)[column] = raw;
				}
			}
		}
	}
	return true;
}

bool RenderBackend::readStencilPixels(const ReadPixelsDesc &desc)
{
	if (m_initialized == 0 || m_driver == 0 || desc.m_pixels == 0 ||
		desc.m_width == 0 || desc.m_height == 0)
	{
		return false;
	}
	// GL_STENCIL_INDEX writes one byte per pixel; GL_DEPTH_STENCIL/UNSIGNED_INT_24_8 writes the
	// packed S8D24 word (depth [23:0], stencil [31:24]).
	const bool packedOutput = desc.m_format == GL_DEPTH_STENCIL;
	if (desc.m_format != GL_STENCIL_INDEX && !packedOutput)
	{
		return false;
	}
	// Source: the bound framebuffer's depth attachment when it has one, else the display depth
	// surface (same selection as readDepthPixels).
	const FramebufferRecord *framebuffer = getBoundFramebufferRecord();
	const bool fboDepth = framebuffer != 0 && framebuffer->m_depthValid != 0u &&
		framebuffer->m_depthCpu != 0;
	if (!fboDepth && (m_display == 0 || m_depthSurface.m_valid == 0u ||
		m_depthSurface.m_cpu == 0))
	{
		return false;
	}
	const uint32_t depthMsaa = fboDepth ? framebuffer->m_msaaMode : m_msaaMode;
	if (depthMsaa != 0u)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: stencil readback is not supported on an MSAA "
			"surface (mode=%u)", depthMsaa);
		return false;
	}
	const uint32_t depthZlsControl = fboDepth ? framebuffer->m_depthZlsControl
		: m_depthZlsControl;
	// Stencil exists only in the packed S8D24 surface (I24ZI8S); D16 has no stencil plane.
	const uint32_t depthFormat = depthZlsControl & 0x07E00000u;
	if (depthFormat != 0x01200000u)
	{
		SGXL_LOG_WARN("sgxl::RenderBackend: stencil readback unsupported surface (zls=0x%08X)",
			depthZlsControl);
		return false;
	}
	const uint32_t displayWidth = fboDepth ? framebuffer->m_depthWidth
		: m_display->getWidth();
	const uint32_t displayHeight = fboDepth ? framebuffer->m_depthHeight
		: m_display->getHeight();
	const uint32_t strideSamples = fboDepth ? framebuffer->m_depthStridePixels
		: m_display->getPitch();
	const int32_t x = desc.m_x;
	const int32_t y = desc.m_y;
	if (x < 0 || y < 0 || (uint32_t)x + desc.m_width > displayWidth ||
		(uint32_t)y + desc.m_height > displayHeight || strideSamples < displayWidth ||
		(strideSamples & 31u) != 0u)
	{
		return false;
	}
	const uint32_t elementBytes = packedOutput ? 4u : 1u;
	const uint32_t rowBytes = desc.m_rowLength != 0u ? desc.m_rowLength
		: desc.m_width * elementBytes;
	if (rowBytes < desc.m_width * elementBytes)
	{
		return false;
	}
	m_driver->finish();
	static uint32_t s_stencilReadLogs = 0u;
	if (s_stencilReadLogs < 4u)
	{
		s_stencilReadLogs++;
		SGXL_LOG_INFO("sgxl::RenderBackend: stencil readback %d,%d %ux%u type=%s stride=%u",
			x, y, desc.m_width, desc.m_height, packedOutput ? "packed24_8" : "byte",
			strideSamples);
	}
	const uint32_t tilesPerRow = strideSamples / 32u;
	const uint32_t kTileBytes = 32u * 32u * 4u;
	const uint8_t *depthBase = (const uint8_t *)(fboDepth
		? framebuffer->m_depthCpu : m_depthSurface.m_cpu);
	for (uint32_t row = 0; row < desc.m_height; row++)
	{
		const uint32_t glY = (uint32_t)y + row;
		// Same row convention as readDepthPixels: display surfaces are top-down, FBO surfaces
		// are bottom-up (unflipped FBO viewport).
		const uint32_t memoryY = fboDepth ? glY : (displayHeight - 1u - glY);
		uint8_t *destinationRow = (uint8_t *)desc.m_pixels + (size_t)row * rowBytes;
		for (uint32_t column = 0; column < desc.m_width; column++)
		{
			const uint32_t pixelX = (uint32_t)x + column;
			const uint32_t tileIndex = (memoryY / 32u) * tilesPerRow + (pixelX / 32u);
			const uint32_t tileOffset = tileIndex * kTileBytes +
				(((memoryY & 31u) * 32u + (pixelX & 31u)) * 4u);
			const uint32_t word = *(const uint32_t *)(depthBase + tileOffset);
			if (packedOutput)
			{
				((uint32_t *)destinationRow)[column] = word;
			}
			else
			{
				destinationRow[column] = (uint8_t)(word >> 24u);
			}
		}
	}
	return true;
}

bool RenderBackend::readPixels(const ReadPixelsDesc &desc)
{
	if (m_initialized == 0 || m_driver == 0 || m_display == 0 || desc.m_pixels == 0 ||
		desc.m_width == 0 || desc.m_height == 0)
	{
		return false;
	}
	const bool ubyteOutput = desc.m_type == GL_UNSIGNED_BYTE;
	const bool floatOutput = desc.m_type == GL_FLOAT;
	const bool halfOutput = desc.m_type == GL_HALF_FLOAT_OES || desc.m_type == GL_HALF_FLOAT;
	if (desc.m_format != GL_RGBA || (!ubyteOutput && !floatOutput && !halfOutput))
	{
		SGXL_LOG_ERROR("sgxl::RenderBackend: readPixels unsupported format/type "
			"0x%08X/0x%08X", desc.m_format, desc.m_type);
		return false;
	}

	// CPU readback of the display surface: make sure the GPU finished writing it (the
	// kick completion was already waited in endFrame/present; finish() is a no-op then).
	m_driver->finish();
	if (m_pipelinePresent != 0u)
	{
		// Pipelined present: the just-presented frame is a queued flip. Complete it now so
		// the read samples the frame the app just swapped (front buffer), not the previous one.
		retirePipelineAfterWait(true);
	}

	// Read the buffer that is valid after presentation: the display front buffer (the
	// last presented frame); before the first flip there is no front buffer yet, so the
	// current back buffer is read instead.
	const uint32_t bufferIndex = m_display->getFrameIndex() != 0u
		? m_display->getFrontBufferIndex() : m_display->getBackBufferIndex();
	void *cpuBuffer = m_display->getBufferCpuAddress(bufferIndex);
	if (cpuBuffer == 0 || m_display->getPitch() == 0)
	{
		return false;
	}

	bool converted = false;
	if (ubyteOutput)
	{
		converted = convertA8B8G8R8ToRgba8(cpuBuffer, m_display->getPitch(),
			desc.m_x, desc.m_y, desc.m_width, desc.m_height, desc.m_pixels,
			desc.m_rowLength, desc.m_packAlignment, m_display->getWidth(),
			m_display->getHeight());
	}
	else
	{
		// Float/half-float readback from the default framebuffer: expand the A8B8G8R8 display
		// surface to the requested representation (normalized 0..1 floats/halves).
		const uint32_t displayWidth = m_display->getWidth();
		const uint32_t displayHeight = m_display->getHeight();
		if (desc.m_x < 0 || desc.m_y < 0 ||
			(uint32_t)(desc.m_x + (int32_t)desc.m_width) > displayWidth ||
			(uint32_t)(desc.m_y + (int32_t)desc.m_height) > displayHeight)
		{
			return false;
		}
		const uint32_t destinationBpp = floatOutput ? 16u : 8u;
		const uint32_t destinationRowBytes = desc.m_rowLength != 0
			? desc.m_rowLength : desc.m_width * destinationBpp;
		const uint32_t pitchBytes = m_display->getPitch() * 4u;
		const uint8_t *source = (const uint8_t *)cpuBuffer;
		uint8_t *destination = (uint8_t *)desc.m_pixels;
		for (uint32_t row = 0u; row < desc.m_height; row++)
		{
			const uint32_t memoryRow = displayHeight - 1u -
				(uint32_t)(desc.m_y + (int32_t)row);
			const uint8_t *src = source + (size_t)memoryRow * pitchBytes +
				(size_t)desc.m_x * 4u;
			uint8_t *dst = destination + (size_t)row * destinationRowBytes;
			readbackWriteRow(src, (uint32_t)kReadbackSourceA8B8G8R8, desc.m_width,
				desc.m_type, dst, destinationRowBytes);
		}
		converted = true;
	}
	SGXL_LOG_DEBUG("sgxl::RenderBackend: readPixels %d,%d %ux%u from buffer %u -> %u",
		desc.m_x, desc.m_y, desc.m_width, desc.m_height, bufferIndex,
		converted ? 1u : 0u);
	return converted;
}

void RenderBackend::flush()
{
	{
		static uint32_t s_flushLogs = 0u;
		if (s_flushLogs < 24u)
		{
			SGXL_LOG_INFO("sgxl::RenderBackend: flush enter submitted=%u draws=%u clear=%u",
				m_frameSubmitted, m_drawCount, m_clearValid);
			s_flushLogs++;
		}
	}
	if (m_initialized == 0)
	{
		return;
	}
	if (m_frameSubmitted == 0 && (m_clearValid != 0 || m_drawCount != 0))
	{
		endFrame();
	}
}

void RenderBackend::waitSubmittedKicks()
{
	if (m_driver == 0)
	{
		return;
	}
	if (m_pipelinePresent != 0u)
	{
		(void)waitPipelineTokens();
		return;
	}
	for (uint32_t i = 0; i < m_frameKickTokenCount; i++)
	{
		if (m_frameKickTokens[i] != 0u)
		{
			m_driver->waitToken(m_frameKickTokens[i]);
		}
	}
	m_frameKickTokenCount = 0u;
}

void RenderBackend::flushPendingDrawsForRelease()
{
	if (m_driver == 0)
	{
		return;
	}
	// Pipelined present: wait the previous frame before submitting/reusing per-frame
	// ProgramLayer heaps and submit-time staging for the draws flushed here.
	preparePipelineFrame();
	// Deferred scene first: it owns the draw snapshot from the endFrame/flush that deferred it,
	// and submitting it resets the pending records. Then submit any newly recorded draws.
	if (m_deferredPending != 0u)
	{
		submitDeferredScene();
	}
	if (m_drawCount != 0u)
	{
		submitPendingFrame(true);
	}
	const bool finished = m_driver->finish();
	if (m_pipelinePresent != 0u && finished)
	{
		retirePipelineAfterWait(true);
	}
}

void RenderBackend::finish()
{
	if (m_initialized != 0 && m_driver != 0)
	{
		// SgxlOptionsExt::finish_deferred: a mid-frame flush/readback must not leave a deferred
		// second scene queued until present() - the caller may read the target or delete the
		// FBO before present. Submit the deferred scene (after waiting the first kick, as
		// submitDeferredScene does) before waiting for idle.
		if (runtime::ext().finish_deferred != 0 && m_deferredPending != 0u)
		{
			static uint32_t s_finishDeferredLogs = 0u;
			if (s_finishDeferredLogs < 8u)
			{
				s_finishDeferredLogs++;
				SGXL_LOG_WARN("sgxl: finish() submitting deferred scene (draws=%u)",
					(unsigned)m_deferredDrawCount);
			}
			submitDeferredScene();
		}
		const bool finished = m_driver->finish();
		if (m_pipelinePresent != 0u && finished)
		{
			// glFinish/glReadPixels complete the queued pipelined flip so the front buffer is
			// the frame the app last presented.
			retirePipelineAfterWait(true);
		}
		if (finished && m_drawCount == 0u && m_deferredPending == 0u)
		{
			clearQueryOutstanding();
		}
	}
}

// ---------------------------------------------------------------------------
// Occlusion queries: SGX543 visibility test in memory (core/query_state.h)
//
// The hardware writes one 32-bit visibility counter per pixel core (4 on the Vita) at
// m_queryResultBuffer + core*stride*4 + index*4; the front end sums the four per-core
// values. GXM/VitaGL use the same per-core layout. A draw carries the counter index/op in
// its MTE ISP front/back words (ProgramLayer), and every kick with such a draw programs the
// result buffer + GETVISRESULTS|DISABLE_ACCUMVISRESULTS + POST_RENDER_SLC_FLUSH so the HSR
// writes are flushed before the 3D completion token signals.
// ---------------------------------------------------------------------------

bool RenderBackend::queryIndexHasPendingDraws(uint32_t counterIndex) const
{
	if (counterIndex >= query::kVisibilityStrideWords)
	{
		return false;
	}
	for (uint32_t i = 0u; i < m_drawCount; i++)
	{
		if (m_draws[i].m_queryState[0] == counterIndex)
		{
			return true;
		}
	}
	return false;
}

bool RenderBackend::kickHasQueryVisibility(uint32_t firstDraw, uint32_t drawCount) const
{
	if (m_queryResultBuffer.m_valid == 0u || firstDraw >= m_drawCount)
	{
		return false;
	}
	uint32_t end = firstDraw + drawCount;
	if (end > m_drawCount)
	{
		end = m_drawCount;
	}
	for (uint32_t i = firstDraw; i < end; i++)
	{
		if (m_draws[i].m_queryState[0] != query::kNoCounterIndex &&
			m_draws[i].m_queryState[0] < query::kVisibilityStrideWords)
		{
			return true;
		}
	}
	return false;
}

void RenderBackend::clearQueryOutstanding()
{
	memset(m_queryIndexOutstanding, 0, sizeof(m_queryIndexOutstanding));
}

void RenderBackend::applyQueryKickFields(kick::Submission &submission, uint32_t firstDraw,
	uint32_t drawCount)
{
	if (!kickHasQueryVisibility(firstDraw, drawCount))
	{
		return;
	}
	submission.m_visTestResultAddress = m_queryResultBuffer.m_gpu;
	submission.m_visTestCount = query::kVisibilityStrideWords;
	// GXM's fragment-kick flags include POST_RENDER_SLC_FLUSH (0x04000000); the 3D
	// microkernel only runs its SLC flush before writing the completion status when that bit
	// is present (ref/vita_re 3d.asm RenderFinished_12), so the CPU-visible query counters
	// are coherent by the time the kick's token signals.
	submission.m_postRenderSlcFlush = 1u;
	static uint32_t s_queryKickLogs = 0u;
	if (s_queryKickLogs < 8u)
	{
		s_queryKickLogs++;
		SGXL_LOG_INFO("sgxl: query visibility kick buffer=0x%08X strideWords=%u draws=%u "
			"first=%u", m_queryResultBuffer.m_gpu, query::kVisibilityStrideWords,
			drawCount, firstDraw);
	}
}

void RenderBackend::setQueryVisibility(uint32_t counterIndex, uint32_t opBits)
{
	const uint32_t newIndex = (counterIndex < query::kVisibilityStrideWords)
		? counterIndex : (uint32_t)query::kNoCounterIndex;
	const uint32_t newOp = (counterIndex < query::kVisibilityStrideWords)
		? (opBits & query::kVisibilityOpBit) : 0u;
	if (newIndex != m_queryVisibilityIndex || newOp != m_queryVisibilityOp)
	{
		m_queryVisibilityIndex = newIndex;
		m_queryVisibilityOp = newOp;
		m_stateEpoch++;
	}
}

bool RenderBackend::queryResetCounter(uint32_t counterIndex)
{
	if (counterIndex >= query::kVisibilityStrideWords ||
		m_queryResultBuffer.m_valid == 0u || m_queryResultBuffer.m_cpu == 0)
	{
		return false;
	}
	// A previous query may have left draws using this counter pending or in flight: wait for
	// them before zeroing so late GPU increments cannot corrupt the new query's count.
	if (queryIndexHasPendingDraws(counterIndex) || m_queryIndexOutstanding[counterIndex] != 0u)
	{
		if (!querySync())
		{
			SGXL_LOG_WARN("sgxl: queryResetCounter(%u): GPU sync failed", counterIndex);
			return false;
		}
	}
	volatile uint32_t *base = (volatile uint32_t *)m_queryResultBuffer.m_cpu;
	for (uint32_t core = 0u; core < query::kVisibilityCoreCount; core++)
	{
		base[core * query::kVisibilityStrideWords + counterIndex] = 0u;
	}
	return true;
}

bool RenderBackend::querySync()
{
	if (m_initialized == 0u || m_driver == 0)
	{
		return false;
	}
	if (m_drawCount != 0u || m_deferredPending != 0u || m_clearValid != 0u)
	{
		// Submit the pending draw records (and any deferred scene) and wait their tokens.
		flushFrame();
	}
	const bool finished = m_driver->finish();
	if (finished)
	{
		// All submitted GPU work has completed: no in-flight kick can still write a counter.
		clearQueryOutstanding();
	}
	return finished;
}

bool RenderBackend::queryReadCounter(uint32_t counterIndex, uint32_t *outSum)
{
	if (outSum == 0 || counterIndex >= query::kVisibilityStrideWords ||
		m_queryResultBuffer.m_valid == 0u || m_queryResultBuffer.m_cpu == 0)
	{
		return false;
	}
	const volatile uint32_t *base = (const volatile uint32_t *)m_queryResultBuffer.m_cpu;
	uint32_t total = 0u;
	for (uint32_t core = 0u; core < query::kVisibilityCoreCount; core++)
	{
		total += base[core * query::kVisibilityStrideWords + counterIndex];
	}
	*outSum = total;
	return true;
}

bool RenderBackend::queryReadResult(uint32_t counterIndex, bool wait, uint32_t *outSum)
{
	if (outSum == 0 || counterIndex >= query::kVisibilityStrideWords)
	{
		return false;
	}
	if (wait)
	{
		if (!querySync())
		{
			return false;
		}
		return queryReadCounter(counterIndex, outSum);
	}
	// Non-blocking poll: only read once no unsubmitted work remains and every submitted kick
	// token has signaled (reaped without waiting). False means "not available yet".
	if (m_drawCount != 0u || m_deferredPending != 0u || m_clearValid != 0u ||
		queryIndexHasPendingDraws(counterIndex))
	{
		return false;
	}
	if (m_driver != 0 && !m_driver->pollIdle())
	{
		return false;
	}
	clearQueryOutstanding();
	return queryReadCounter(counterIndex, outSum);
}

uint32_t RenderBackend::getFrameCount() const
{
	return m_frameCount;
}

uint32_t RenderBackend::getSubmittedKickCount() const
{
	return m_submittedKicks;
}

} // namespace sgxl
