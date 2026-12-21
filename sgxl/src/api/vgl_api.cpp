// VitaGL compatibility layer: the vgl* compatibility entry points live here.
//
// This is an OPTIONAL transition layer (see docs/project/API_LAYERS.md and DIRECTIVES.md #12).
// sgxl-native projects use the GLES/EGL-compliant core API plus the single sgxl options entry
// point; nothing in the core depends on this file. The vgl* declarations/types come from the
// optional public header <vitaGL.h>.
#include <vitaGL.h>
#include <sgxl/sgxl_core.h>
#include <sgxl/sgxl_ext.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(SGXL_HOST_BUILD)
#include <kernel.h>
#endif

#include "api/api_dispatch.h"
#include "api/api_entry_helpers.h"
#include "core/context.h"
#include "core/library.h"
#include "shaders/vita_gl_pipeline.h"
#include "shaders/translator/glsl_stage.h"
#include "utils/dbg.h"
#include "utils/mem.h"
#include "utils/options.h"
#include "utils/runtime_options.h"

#ifdef SGXL_OPTION_VGL_COMPAT
// The vgl* bodies call the shared entry-point helpers unqualified;
// the public vgl* symbols themselves stay at global scope with C
// linkage so they keep the VitaGL export names.
using sgxl::api::currentContext;
using sgxl::api::extContext;

namespace
{
// sgxl deliberately does not support VitaGL's common-dialog (CDLG) memory pool. The vglMemType
// enumerator and the vglInitWithCustomSizes/Threshold parameters stay in the compatibility API
// for source compatibility, but any attempt to actually use that memory type will fail loudly
// with a logged error.
bool isUnsupportedMemType(vglMemType type)
{
	return type == VGL_MEM_BUDGET;
}

void reportUnsupportedCdlg(const char *function)
{
	SGXL_LOG_ERROR("sgxl: %s: common-dialog (CDLG/BUDGET) memory is not supported by sgxl; "
		"failing the call", function);
	sgxl::Library::get().setLastError(SGXL_ERROR_UNSUPPORTED);
}

// sgxl has no splashscreen: every VitaGL splashscreen-related entry point logs a warning and
// continues safely as a no-op. No error is recorded, and callbacks are never invoked.
void reportUnsupportedSplash(const char *function)
{
	SGXL_LOG_WARN("sgxl: %s: splashscreen is not supported by sgxl; ignoring the call", function);
}

// No-op vgl* tuning hooks: log the call attempt only at verbose (debug) log level so normal
// runs and non-vgl applications pay nothing.
void logVglNoOp(const char *function)
{
	SGXL_LOG_DEBUG("sgxl: %s: VitaGL compatibility no-op called; ignoring", function);
}

// vgl* entry points sgxl deliberately does not implement (texture data/palette/format
// overloads): fail safely with a normal-level log and GL_INVALID_OPERATION.
void reportUnsupportedVgl(const char *function)
{
	SGXL_LOG_WARN("sgxl: %s: unsupported by sgxl; failing safely (call ignored)", function);
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setError(GL_INVALID_OPERATION);
	}
	else
	{
		sgxl::Library::get().setLastError(SGXL_ERROR_UNSUPPORTED);
	}
}

// vgl* allocators accept a for_gpu flag for source compatibility, but every vgl* block is an
// internal CPU-heap allocation. Warn once when the caller asked for GPU memory, then stay quiet
// (debug-level only) to avoid spamming hot allocation paths.
void logVglGpuOptionIgnored(const char *function, uint32_t *warned)
{
	if (warned != 0 && *warned == 0u)
	{
		*warned = 1u;
		SGXL_LOG_WARN("sgxl: %s: for_gpu was set but is ignored; vgl* allocations are internal "
			"CPU-heap blocks (not GPU-mapped)", function);
	}
	else
	{
		SGXL_LOG_DEBUG("sgxl: %s: for_gpu ignored (vgl* allocations are CPU-heap blocks)",
			function);
	}
}

// VitaGL pool/threshold sizing. VitaGL pre-allocates fixed memblock pools sized as
// (system free memory - threshold); sgxl heaps are dynamic (initial size + auto-extend +
// spillover), so the VGL pool sizes map onto the global per-memblock-type growth budgets:
//   RAM pool     -> user_nc_spillover_threshold
//   CDRAM pool   -> cdram_spillover_threshold
//   PHYCONT pool -> phycont_spillover_threshold
// A non-zero pool size becomes that type's byte budget; zero keeps sgxl's default (no budget).
// This makes vglInit/vglInitExtended/vglInitWithCustomSizes/vglInitWithCustomThreshold influence
// backend pool growth without pre-allocating large memblocks at init.
bool queryFreeMemoryPools(uint32_t *mainFree, uint32_t *cdramFree, uint32_t *phycontFree)
{
	if (mainFree != 0) { *mainFree = 0; }
	if (cdramFree != 0) { *cdramFree = 0; }
	if (phycontFree != 0) { *phycontFree = 0; }
#if defined(SGXL_HOST_BUILD)
	return false;
#else
	SceKernelFreeMemorySizeInfo info;
	memset(&info, 0, sizeof(info));
	info.size = sizeof(info);
	if (sceKernelGetFreeMemorySize(&info) < 0)
	{
		return false;
	}
	if (mainFree != 0) { *mainFree = (uint32_t)info.sizeMain; }
	if (cdramFree != 0) { *cdramFree = (uint32_t)info.sizeCdram; }
	if (phycontFree != 0) { *phycontFree = (uint32_t)info.sizePhycont; }
	return true;
#endif
}

int32_t poolBudgetFromSize(int poolSize)
{
	if (poolSize <= 0)
	{
		return 0;
	}
	return poolSize;
}

int32_t poolBudgetFromThreshold(uint32_t freeBytes, int32_t threshold)
{
	if (threshold < 0)
	{
		threshold = 0;
	}
	if (freeBytes <= (uint32_t)threshold)
	{
		return 0;
	}
	const uint64_t budget = (uint64_t)freeBytes - (uint64_t)threshold;
	return budget > 0x7FFFFFFFull ? 0x7FFFFFFF : (int32_t)budget;
}

// Base options for the next vglInit*(): set through vglSetSgxlOptions() before init so VGL
// applications can use the same SgxlOptions/SgxlOptionsExt surface as sgxl-native projects.
// vglInit* arguments (immediate-mode buffer size, display size, MSAA and pool budgets)
// override the corresponding fields; all
// other fields, and the whole extended struct, are preserved.
bool g_pendingOptionsSet = false;
SgxlOptions g_pendingOptions;
SgxlOptionsExt g_pendingExt;
bool g_pendingExtSet = false;

GLboolean configureFromVglInit(int immediateBufferSize, int width, int height,
	int ramPoolSize, int cdramPoolSize, int phycontPoolSize, int msaaMode)
{
	SgxlOptions options;
	if (g_pendingOptionsSet)
	{
		options = g_pendingOptions;
	}
	else
	{
		sgxlInitOptions(&options);
	}
	SgxlOptionsExt ext;
	if (g_pendingExtSet)
	{
		ext = g_pendingExt;
	}
	else
	{
		sgxlInitOptionsExt(&ext);
	}
	// VGL-compatible argument clamping: invalid/zero dimensions and MSAA fall back to the
	// library defaults; a non-positive immediate-buffer argument keeps the configured value.
	if (width > 0) { options.width = width; }
	if (height > 0) { options.height = height; }
	if (immediateBufferSize > 0) { options.immediate_buffer_initial_size = immediateBufferSize; }
	options.msaa_mode = (msaaMode >= 0 && msaaMode <= 2) ? msaaMode : 0;
	options.user_nc_spillover_threshold = poolBudgetFromSize(ramPoolSize);
	options.cdram_spillover_threshold = poolBudgetFromSize(cdramPoolSize);
	options.phycont_spillover_threshold = poolBudgetFromSize(phycontPoolSize);
	SGXL_LOG_INFO("sgxl: VGL init mapping: immediate_buffer=%u ram=%d cdram=%d phycont=%d -> "
		"budgets USER_NC=%d CDRAM=%d PHYCONT=%d", (unsigned)options.immediate_buffer_initial_size, ramPoolSize,
		cdramPoolSize, phycontPoolSize, options.user_nc_spillover_threshold,
		options.cdram_spillover_threshold, options.phycont_spillover_threshold);
	if (ext.log_vgl_init != 0)
	{
		// Diagnostic: expose the mapped pool budgets on the UART so tests can assert the
		// mapping.
		SGXL_LOG_WARN("sgxl: VGL init mapping: immediate_buffer=%u USER_NC=%d CDRAM=%d "
			"PHYCONT=%d", (unsigned)options.immediate_buffer_initial_size, options.user_nc_spillover_threshold,
			options.cdram_spillover_threshold, options.phycont_spillover_threshold);
	}
	const GLboolean configured = sgxlConfigure(&options, &ext);
	if (configured == GL_FALSE)
	{
		return GL_FALSE;
	}
	// vglInit* will fail when the display could not be created (e.g. an unsupported framebuffer
	// size): Library::initialize keeps GL semantics alive for headless/host use, but the
	// VitaGL init APIs promise a usable display.
	sgxl::Library &library = sgxl::Library::get();
	if (library.getDriver().isInitialized() && !library.getDisplay().isInitialized())
	{
		SGXL_LOG_WARN("sgxl: vglInit*: display initialization failed for %dx%d; "
			"returning GL_FALSE", width, height);
		return GL_FALSE;
	}
	return GL_TRUE;
}
} // namespace

/* sgxl extension: set the base options for subsequent vglInit*() calls. Both structs must be
 * initialised with sgxlInitOptions()/sgxlInitOptionsExt(); NULL leaves that part unchanged
 * (defaults if never set). vglInit* arguments override the display size, MSAA,
 * immediate-buffer initial size and pool budgets, while the whole extended struct
 * (diagnostics and advanced controls) is passed through to
 * sgxlConfigure(). Must be called before the first vglInit*. */
GLboolean vglSetSgxlOptions(const SgxlOptions *options, const SgxlOptionsExt *ext)
{
	if (options != 0)
	{
		if (options->struct_size != (uint32_t)sizeof(SgxlOptions))
		{
			SGXL_LOG_WARN("sgxl: vglSetSgxlOptions ignored SgxlOptions with bad struct_size");
			return GL_FALSE;
		}
		g_pendingOptions = *options;
		g_pendingOptionsSet = true;
	}
	if (ext != 0)
	{
		if (ext->struct_size != (uint32_t)sizeof(SgxlOptionsExt))
		{
			SGXL_LOG_WARN("sgxl: vglSetSgxlOptions ignored SgxlOptionsExt with bad struct_size");
			return GL_FALSE;
		}
		g_pendingExt = *ext;
		g_pendingExtSet = true;
	}
	return GL_TRUE;
}

GLboolean vglInit(int legacy_pool_size)
{
	// Matches VitaGL's vglInit: 960x544, 16 MiB RAM reserve threshold and 4x MSAA (real
	// vgl.c: vglInit -> vglInitExtended(..., SCE_GXM_MULTISAMPLE_4X)). The first argument
	// sets SgxlOptions.immediate_buffer_initial_size. Tests that need a non-MSAA baseline
	// call vglInitExtended/WithCustomSizes with SCE_GXM_MULTISAMPLE_NONE.
	return vglInitExtended(legacy_pool_size, 960, 544, 0x1000000,
		SCE_GXM_MULTISAMPLE_4X);
}

void vglBindAttribLocation(GLuint prog, GLuint index, const GLchar *name,
	const GLuint num, const GLenum type)
{
	(void)num;
	(void)type;
	glBindAttribLocation(prog, index, name);
}

GLint vglBindPackedAttribLocation(GLuint prog, const GLchar *name, const GLuint num,
	const GLenum type, GLuint offset, GLint stride)
{
	(void)num;
	(void)type;
	(void)offset;
	(void)stride;
	sgxl::Context *context = currentContext();
	if (context == 0 || name == 0)
	{
		return 0;
	}
	return context->bindPackedAttribLocation(prog, name) ? 1 : 0;
}

void vglBufferData(GLenum target, const GLvoid *data)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setLegacyBufferPointer((uint32_t)target, data);
	}
}

void vglColorPointer(GLint size, GLenum type, GLsizei stride, GLuint count,
	const GLvoid *pointer)
{
	(void)count;
	sgxl::Context *context = currentContext();
	if (pointer == 0 && context != 0)
	{
		pointer = context->getLegacyBufferPointer(GL_ARRAY_BUFFER);
	}
	glColorPointer(size, type, stride, pointer);
}

void vglColorPointerMapped(GLenum type, const GLvoid *pointer)
{
	glColorPointer(4, type, 0, pointer);
}

void vglDrawObjects(GLenum mode, GLsizei count)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->drawObjects(mode, count > 0 ? (uint32_t)count : 0u);
	}
}

void vglGetShaderBinary(GLuint index, GLsizei bufSize, GLsizei *length, void *binary)
{
	(void)index;
	(void)binary;
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	SGXL_LOG_DEBUG("sgxl: vglGetShaderBinary: stub called; no shader binary is exported");
	if (bufSize < 0)
	{
		context->setError(GL_INVALID_VALUE);
	}
	if (length != 0)
	{
		*length = 0;
	}
}

void *vglGetTexPaletteDataPointer(GLenum target)
{
	sgxl::Context *context = currentContext();
	return context != 0 ? context->getTexPaletteDataPointer((uint32_t)target) : 0;
}

void vglIndexPointer(GLenum type, GLsizei stride, GLuint count, const GLvoid *pointer)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		if (pointer == 0)
		{
			pointer = context->getLegacyBufferPointer(GL_ELEMENT_ARRAY_BUFFER);
		}
		context->legacyIndexPointer(type, stride, count, pointer);
	}
}

void vglIndexPointerDefault(void)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->legacyIndexPointerDefault();
	}
}

void vglIndexPointerMapped(const GLvoid *pointer)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->legacyIndexPointerMapped(pointer);
	}
}

void vglOverloadTexDataPointer(GLenum target, void *data)
{
	(void)target;
	(void)data;
	reportUnsupportedVgl("vglOverloadTexDataPointer");
}

void vglOverloadTexPaletteDataPointer(GLenum target, void *data)
{
	(void)target;
	(void)data;
	reportUnsupportedVgl("vglOverloadTexPaletteDataPointer");
}

void vglOverrideTexFormat(GLenum target)
{
	(void)target;
	reportUnsupportedVgl("vglOverrideTexFormat");
}

void vglReadPixels(GLint x, GLint y, GLsizei width, GLsizei height, GLenum format,
	GLenum type, GLvoid *data)
{
	glReadPixels(x, y, width, height, format, type, data);
}

void vglSetupTexture(GLenum target, void *data, SceGxmTextureFormat format,
	SceGxmTextureType type, GLsizei width, GLsizei height, GLsizei mip_count)
{
	// VitaGL compat: attach an app-owned GXM texture descriptor to the bound texture without
	// copying the pixels. The raw descriptor words drive the backend sampler; caller memory
	// must be GPU-visible (mapped with sgxlMapMemoryToGpu; vglMalloc is the internal CPU heap).
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->setupTextureFromGxm((uint32_t)target, data, (uint32_t)format,
			(uint32_t)type, (int32_t)width, (int32_t)height, (int32_t)mip_count);
	}
}

void vglShaderGxpBinary(GLsizei count, const GLuint *handles, const void *binary,
	GLsizei length)
{
	// VitaGL compat: attach a precompiled GXP blob (e.g. loaded from a shader cache) to the
	// first shader handle. glLinkProgram then reflects/registers the GXP directly without
	// compiling source; see Context::setShaderGxpBinary.
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	if (count <= 0 || handles == 0 || binary == 0 || length <= 0)
	{
		context->setError(GL_INVALID_VALUE);
		return;
	}
	context->setShaderGxpBinary(handles[0], binary, length);
}

void vglTexCoordPointer(GLint size, GLenum type, GLsizei stride, GLuint count,
	const GLvoid *pointer)
{
	(void)count;
	sgxl::Context *context = currentContext();
	if (pointer == 0 && context != 0)
	{
		pointer = context->getLegacyBufferPointer(GL_ARRAY_BUFFER);
	}
	glTexCoordPointer(size, type, stride, pointer);
}

void vglTexCoordPointerMapped(const GLvoid *pointer)
{
	glTexCoordPointer(2, GL_FLOAT, 0, pointer);
}

void vglTexImageDepthBuffer(GLenum target)
{
	// Replaces the bound GL_TEXTURE_2D texture with an RGBA16F alias of the current
	// read/draw framebuffer's depth surface; the Context refreshes it from the depth surface
	// whenever rendering leaves that framebuffer (and at present for the display depth).
	sgxl::Context *context = currentContext();
	if (context == 0)
	{
		return;
	}
	context->texImageDepthBuffer((uint32_t)target);
}

void vglVertexAttribPointer(GLuint index, GLint size, GLenum type,
	GLboolean normalized, GLsizei stride, GLuint count, const GLvoid *pointer)
{
	(void)count; // draw size comes from vglDrawObjects/glDrawArrays
	sgxl::Context *context = currentContext();
	if (pointer == 0 && context != 0 && context->getCurrentArrayBuffer() == 0)
	{
		pointer = context->getLegacyBufferPointer(GL_ARRAY_BUFFER);
	}
	glVertexAttribPointer(index, size, type, normalized, stride, pointer);
}

void vglVertexAttribPointerMapped(GLuint index, const GLvoid *pointer)
{
	sgxl::Context *context = currentContext();
	if (context != 0)
	{
		context->vertexAttribPointerMapped(index, pointer);
	}
}

void vglVertexPointer(GLint size, GLenum type, GLsizei stride, GLuint count,
	const GLvoid *pointer)
{
	(void)count;
	sgxl::Context *context = currentContext();
	if (pointer == 0 && context != 0)
	{
		pointer = context->getLegacyBufferPointer(GL_ARRAY_BUFFER);
	}
	glVertexPointer(size, type, stride, pointer);
}

void vglVertexPointerMapped(GLint size, const GLvoid *pointer)
{
	glVertexPointer(size, GL_FLOAT, 0, pointer);
}

void vglAddSemanticBinding(const GLchar *const *varying, GLint index, GLenum type)
{
	// VitaGL passes the name through the odd `const GLchar *const *` signature as a
	// cast string pointer (vglAddSemanticBinding does strcpy on it).
	if (varying != 0)
	{
		sgxl::addGlslSemanticBinding((const char *)varying, (int32_t)index, (uint32_t)type);
	}
}

void vglAddSemanticBindingHint(const GLchar *const *varying, GLenum type)
{
	if (varying != 0)
	{
		sgxl::addGlslSemanticBindingHint((const char *)varying, (uint32_t)type);
	}
}

namespace
{
// vglAlloc/vglMallocUsableSize compatibility: VitaGL returns the usable size of a pool
// allocation, so every allocation carries a small header with the requested size.
// ALL vgl* compat allocators - vglMalloc, vglAlloc, vglCalloc, vglForceAlloc,
// vglForceAllocAligned, vglAllocFromScratch, vglRealloc and vglFree - come
// from sgxl's single private internal heap (sgxl::mem / libheap).
// Pointers returned here must be released with vglFree/vglLazyFree/vglRealloc, matching the
// VitaGL allocation contract; free() on them is not supported.
struct VglAllocHeader
{
	uint32_t m_magic;
	uint32_t m_size;
	// Byte offset from the returned block header back to the internal-heap base pointer. 0
	// for ordinary blocks; >0 for aligned blocks whose header sits at an aligned address inside
	// an over-allocated block. vglFree/vglRealloc release the base, not the header.
	uint32_t m_baseOffset;
	uint32_t m_reserved;
	// Intrusive list of live vgl* allocations. vglFree/vglMallocUsableSize/vglRealloc only
	// accept pointers found in this list, so a foreign pointer (notably the backend-owned
	// texture-arena pointer returned by vglGetTexDataPointer and passed to vglFree by the
	// original SSAO/video samples) is ignored instead of reading the bytes before it as if
	// they were a header (which could free a bogus block or fault at a page boundary).
	VglAllocHeader *m_next;
	VglAllocHeader *m_prev;
};
const uint32_t kVglAllocMagic = 0x56474C41u; // "ALGV"
const uint32_t kVglAllocHeaderSize = sizeof(VglAllocHeader);
VglAllocHeader *s_vglAllocHead;
uint32_t s_vglRegistryGeneration;

// The internal heap is destroyed on library termination (all vgl* blocks are freed with it).
// Drop the list when the heap generation changes so a later vglInit never walks stale headers.
void syncVglRegistryGeneration()
{
	const uint32_t generation = sgxl::mem::getInternalHeapGeneration();
	if (generation != s_vglRegistryGeneration)
	{
		s_vglAllocHead = 0;
		s_vglRegistryGeneration = generation;
	}
}

void unlinkVglAllocHeader(VglAllocHeader *header)
{
	if (header == 0)
	{
		return;
	}
	if (header->m_prev != 0)
	{
		header->m_prev->m_next = header->m_next;
	}
	else if (s_vglAllocHead == header)
	{
		s_vglAllocHead = header->m_next;
	}
	if (header->m_next != 0)
	{
		header->m_next->m_prev = header->m_prev;
	}
	header->m_next = 0;
	header->m_prev = 0;
}

// Allocates a VglAllocHeader block from the internal heap. The returned pointer is aligned to
// at least 16 bytes (or `alignment` for the aligned variant); the header sits directly before
// it and records the distance back to the internal-heap base so vglFree can release it.
void *vglAllocateInternal(uint32_t size, uint32_t alignment)
{
	syncVglRegistryGeneration();
	uint32_t align = alignment < 16u ? 16u : alignment;
	// Round up to the next power of two (bounded so the over-allocation stays small); a
	// non-power-of-two request larger than the bound is served at the 64 KiB bound.
	if ((align & (align - 1u)) != 0u || align > 0x10000u)
	{
		uint32_t power = 16u;
		while (power < align && power < 0x10000u)
		{
			power <<= 1;
		}
		align = power;
	}
	const uint64_t total = (uint64_t)size + (uint64_t)align + (uint64_t)kVglAllocHeaderSize;
	// Keep headroom for sgxl::mem's own alignment header so its uint32 size arithmetic cannot
	// wrap; anything this large is refused rather than truncated.
	if (total > 0xFFFFFF00ull)
	{
		return 0;
	}
	uint8_t *base = (uint8_t *)sgxl::mem::allocate((uint32_t)total, 16u);
	if (base == 0)
	{
		return 0;
	}
	// Place the header so the returned pointer (header + header size) is aligned to `align`.
	const uintptr_t returnedAddress = ((uintptr_t)base + kVglAllocHeaderSize + (uintptr_t)align - 1u)
		& ~((uintptr_t)align - 1u);
	const uintptr_t headerAddress = returnedAddress - kVglAllocHeaderSize;
	VglAllocHeader *header = (VglAllocHeader *)headerAddress;
	header->m_magic = kVglAllocMagic;
	header->m_size = size;
	header->m_baseOffset = (uint32_t)(headerAddress - (uintptr_t)base);
	header->m_reserved = 0u;
	header->m_next = s_vglAllocHead;
	header->m_prev = 0;
	if (s_vglAllocHead != 0)
	{
		s_vglAllocHead->m_prev = header;
	}
	s_vglAllocHead = header;
	return (uint8_t *)header + kVglAllocHeaderSize;
}

void *vglAllocateBlock(uint32_t size)
{
	return vglAllocateInternal(size, 16u);
}

// vglForceAllocAligned: internal-heap block whose returned pointer honours the requested
// alignment. Carries the same header contract as vglAllocateBlock, so
// vglFree/vglMallocUsableSize/vglRealloc work on it too.
void *vglAllocateAlignedBlock(uint32_t size, uint32_t alignment)
{
	return vglAllocateInternal(size, alignment);
}

VglAllocHeader *vglHeaderOf(void *ptr)
{
	if (ptr == 0)
	{
		return 0;
	}
	syncVglRegistryGeneration();
	VglAllocHeader *candidate =
		(VglAllocHeader *)((uint8_t *)ptr - kVglAllocHeaderSize);
	// Only pointers present in the live-allocation list are accepted: never dereference a
	// candidate header for a foreign/backend-owned pointer.
	for (VglAllocHeader *header = s_vglAllocHead; header != 0; header = header->m_next)
	{
		if (header == candidate)
		{
			return header;
		}
	}
	return 0;
}

void releaseVglAllocation(VglAllocHeader *header)
{
	if (header == 0)
	{
		return;
	}
	unlinkVglAllocHeader(header);
	sgxl::mem::deallocate((uint8_t *)header - header->m_baseOffset);
}
} // namespace

void *vglAlloc(uint32_t size, vglMemType type)
{
	if (isUnsupportedMemType(type))
	{
		reportUnsupportedCdlg("vglAlloc");
		return 0;
	}
	SGXL_UNUSED(type);
	return vglAllocateBlock(size);
}

void *vglAllocFromScratch(size_t size)
{
	// Public compat allocator: internal heap with the VglAllocHeader contract, so
	// vglFree/vglMallocUsableSize work on the block.
	if (size > 0xFFFFFF00ull)
	{
		return 0;
	}
	return vglAllocateBlock((uint32_t)size);
}

void *vglCalloc(uint32_t nmember, uint32_t size)
{
	const uint64_t total = (uint64_t)nmember * (uint64_t)size;
	if (total > 0xFFFFFFFFull)
	{
		return 0;
	}
	void *memory = vglAllocateBlock((uint32_t)total);
	if (memory != 0)
	{
		memset(memory, 0, (size_t)total);
	}
	return memory;
}

void *vglForceAlloc(uint32_t size, GLboolean for_gpu)
{
	if (for_gpu != GL_FALSE)
	{
		static uint32_t s_forceAllocGpuWarned = 0u;
		logVglGpuOptionIgnored("vglForceAlloc", &s_forceAllocGpuWarned);
	}
	return vglAllocateBlock(size);
}

void *vglForceAllocAligned(uint32_t alignment, uint32_t size, GLboolean for_gpu)
{
	if (for_gpu != GL_FALSE)
	{
		static uint32_t s_forceAllocAlignedGpuWarned = 0u;
		logVglGpuOptionIgnored("vglForceAllocAligned", &s_forceAllocAlignedGpuWarned);
	}
	// Public compat allocator: internal heap with the VglAllocHeader contract (see
	// vglAllocFromScratch); the returned pointer is aligned to at least `alignment`.
	return vglAllocateAlignedBlock(size, alignment);
}

void vglFree(void *addr)
{
	if (addr == 0)
	{
		return;
	}
	VglAllocHeader *header = vglHeaderOf(addr);
	if (header != 0)
	{
		releaseVglAllocation(header);
		return;
	}
	// Not a vgl* allocation: ignore safely. The original SSAO/video samples call
	// vglFree(vglGetTexDataPointer(...)), where vglGetTexDataPointer returns the backend's
	// live texture-arena pointer; that memory is owned by the texture and freed when the
	// texture is deleted or redefined (the alias path redefines it in
	// vglTexImageDepthBuffer). Reading a header before a foreign pointer would risk
	// corrupting memory or faulting, so such pointers are never dereferenced.
	static uint32_t s_foreignFreeLogs = 0u;
	if (s_foreignFreeLogs < 8u)
	{
		s_foreignFreeLogs++;
		SGXL_LOG_WARN("sgxl: vglFree(%p): not a vgl* allocation; ignored (texture-arena memory "
			"returned by vglGetTexDataPointer is owned by the texture)", addr);
	}
}

void *vglGetCaveBuffer(size_t *sz)
{
	if (sz != 0)
	{
		*sz = 0;
	}
	reportUnsupportedSplash("vglGetCaveBuffer");
	return 0;
}

uint32_t vglGetFrameNumber(void)
{
	sgxl::Context *context = extContext();
	return context != 0 ? (uint32_t)context->getFrameIndex() : 0;
}

char *vglGetFuncName(uint32_t function)
{
	if (function == 0)
	{
		return 0;
	}
	const uint32_t count = sgxl::api::getProcCount();
	for (uint32_t i = 0; i < count; i++)
	{
		const void *address = sgxl::api::getProcAddressByIndex(i);
		if ((uint32_t)(uintptr_t)address == function)
		{
			return (char *)sgxl::api::getProcName(i);
		}
	}
	return 0;
}

void *vglGetProcAddress(const char *name)
{
	return sgxl::api::getProcAddress(name);
}

void *vglGetTexDataPointer(GLenum target)
{
	sgxl::Context *context = extContext();
	return context != 0 ? context->getTextureDataPointer(target) : 0;
}

GLboolean vglInitExtended(int legacy_pool_size, int width, int height, int ram_threshold,
	SceGxmMultisampleMode msaa)
{
	uint32_t mainFree = 0u, cdramFree = 0u, phycontFree = 0u;
	queryFreeMemoryPools(&mainFree, &cdramFree, &phycontFree);
	// ram_pool = free_user - ram_threshold; cdram/phycont thresholds are 0.
	const int ramPool = poolBudgetFromThreshold(mainFree, ram_threshold);
	const int cdramPool = poolBudgetFromThreshold(cdramFree, 0);
	const int phycontPool = poolBudgetFromThreshold(phycontFree, 0);
	return configureFromVglInit(legacy_pool_size, width, height, ramPool, cdramPool,
		phycontPool, (int)msaa);
}

GLboolean vglInitWithCustomSizes(int legacy_pool_size, int width, int height,
	int ram_pool_size, int cdram_pool_size, int phycont_pool_size, int cdlg_pool_size,
	SceGxmMultisampleMode msaa)
{
	if (cdlg_pool_size > 0)
	{
		reportUnsupportedCdlg("vglInitWithCustomSizes");
		return GL_FALSE;
	}
	// Explicit pool sizes become the per-memblock-type growth budgets (see helper above).
	return configureFromVglInit(legacy_pool_size, width, height, ram_pool_size,
		cdram_pool_size, phycont_pool_size, (int)msaa);
}

GLboolean vglInitWithCustomThreshold(int pool_size, int width, int height,
	int ram_threshold, int cdram_threshold, int phycont_threshold, int cdlg_threshold,
	SceGxmMultisampleMode msaa)
{
	if (cdlg_threshold > 0)
	{
		reportUnsupportedCdlg("vglInitWithCustomThreshold");
		return GL_FALSE;
	}
	uint32_t mainFree = 0u, cdramFree = 0u, phycontFree = 0u;
	queryFreeMemoryPools(&mainFree, &cdramFree, &phycontFree);
	// pool_size sets the immediate-mode buffer initial size; each threshold subtracts from
	// the corresponding free-memory pool to produce its spillover budget.
	const int ramPool = poolBudgetFromThreshold(mainFree, ram_threshold);
	const int cdramPool = poolBudgetFromThreshold(cdramFree, cdram_threshold);
	const int phycontPool = poolBudgetFromThreshold(phycontFree, phycont_threshold);
	return configureFromVglInit(pool_size, width, height, ramPool, cdramPool,
		phycontPool, (int)msaa);
}

void vglLazyFree(void *addr)
{
	vglFree(addr);
}

void *vglMalloc(uint32_t size)
{
	// Internal-heap allocation with the VglAllocHeader contract, so
	// vglFree/vglRealloc/vglMallocUsableSize work on the block; free() is not supported.
	return vglAllocateBlock(size);
}

size_t vglMallocUsableSize(void *ptr)
{
	const VglAllocHeader *header = vglHeaderOf(ptr);
	return header != 0 ? (size_t)header->m_size : 0u;
}

size_t vglMemFree(vglMemType type)
{
	if (isUnsupportedMemType(type))
	{
		reportUnsupportedCdlg("vglMemFree");
		return 0;
	}
	if ((uint32_t)type > (uint32_t)VGL_MEM_ALL)
	{
		return 0;
	}
	if (!sgxl::Library::get().isInitialized())
	{
		return 0;
	}
	return sgxl::Library::get().getMemoryFree((uint32_t)type);
}

size_t vglMemTotal(vglMemType type)
{
	if (isUnsupportedMemType(type))
	{
		reportUnsupportedCdlg("vglMemTotal");
		return 0;
	}
	if ((uint32_t)type > (uint32_t)VGL_MEM_ALL)
	{
		return 0;
	}
	if (!sgxl::Library::get().isInitialized())
	{
		return 0;
	}
	return sgxl::Library::get().getMemoryTotal((uint32_t)type);
}

void *vglMemalign(uint32_t alignment, uint32_t size)
{
	// VitaGL pool allocator: use the same VglAllocHeader contract as vglMalloc/vglAlloc so
	// vglFree/vglRealloc/vglMallocUsableSize work on the returned block.
	return vglAllocateAlignedBlock(size, alignment != 0 ? alignment : 16);
}

void vglPhycontMemLazyInit(size_t size)
{
	logVglNoOp("vglPhycontMemLazyInit");
	SGXL_UNUSED(size);
}

void *vglRealloc(void *ptr, uint32_t size)
{
	if (ptr == 0)
	{
		return vglAllocateBlock(size);
	}
	VglAllocHeader *header = vglHeaderOf(ptr);
	if (header == 0)
	{
		return 0;
	}
	void *memory = vglAllocateBlock(size);
	if (memory == 0)
	{
		return 0;
	}
	const uint32_t copySize = header->m_size < size ? header->m_size : size;
	memcpy(memory, ptr, (size_t)copySize);
	releaseVglAllocation(header);
	return memory;
}

void vglSetCircularPoolSize(uint32_t size) {
	logVglNoOp("vglSetCircularPoolSize"); SGXL_UNUSED(size); }

// No splashscreen in sgxl: logs a warning, no-op, no error.
void vglSetCustomSplashscreenHashColor(float r, float g, float b, float a)
{
	SGXL_UNUSED(r);
	SGXL_UNUSED(g);
	SGXL_UNUSED(b);
	SGXL_UNUSED(a);
	reportUnsupportedSplash("vglSetCustomSplashscreenHashColor");
}

void vglSetDisplayBufferCount(int count)
{
	// VitaGL accepts 0..5 here (gxm.c only rejects negative counts); sgxl's hardware display
	// path supports double and triple buffering, so 0/1/2 select double buffering and 3/4/5
	// select triple buffering (never silently ignoring the request inside the valid range).
	if (count < 0 || count > 5)
	{
		SGXL_LOG_WARN("sgxl: vglSetDisplayBufferCount: invalid count %d; ignoring request",
			count);
		return;
	}
	sgxl::Library::get().setDisplayBufferCount(count >= 3 ? 3u : 2u);
}

void vglSetDisplayCallback(void (*cb)(void *framebuf))
{
	// VitaGL compat: invoked once per presented frame with the CPU address of the next display
	// buffer (before SetFrameBuf), so apps can draw overlays directly into it.
	sgxl::Context *context = extContext();
	if (context != 0)
	{
		context->setDisplayCallback(cb);
	}
}

void vglSetFragmentBufferSize(uint32_t size) {
	logVglNoOp("vglSetFragmentBufferSize"); SGXL_UNUSED(size); }

void vglSetFramebufferStoreLoadMode(GLuint id, GLboolean store, GLboolean load)
{
	logVglNoOp("vglSetFramebufferStoreLoadMode");
	SGXL_UNUSED(id);
	SGXL_UNUSED(store);
	SGXL_UNUSED(load);
}

void vglSetParamBufferSize(uint32_t size) {
	logVglNoOp("vglSetParamBufferSize"); SGXL_UNUSED(size); }

void vglSetSemanticBindingMode(GLenum mode)
{
	// Affects every subsequent translation.
	sgxl::setGlslSemanticBindingMode((uint32_t)mode);
}

void vglSetShaderAssociationPath(const char *path) {
	logVglNoOp("vglSetShaderAssociationPath"); SGXL_UNUSED(path); }

void vglSetShaderCachePath(const char *path)
{
	// Default pipeline disk cache path. Passing NULL disables disk caching; the
	// in-memory cache keeps working.
	sgxl::setDefaultShaderCachePath(path);
}

void vglSetTextureCacheFrequency(GLuint freq) {
	logVglNoOp("vglSetTextureCacheFrequency"); SGXL_UNUSED(freq); }

void vglSetUSSEBufferSize(uint32_t size) {
	logVglNoOp("vglSetUSSEBufferSize"); SGXL_UNUSED(size); }

void vglSetVDMBufferSize(uint32_t size) {
	logVglNoOp("vglSetVDMBufferSize"); SGXL_UNUSED(size); }

void vglSetVertexAttribPoolSize(uint32_t main_size, uint32_t aux_size)
{
	logVglNoOp("vglSetVertexAttribPoolSize");
	SGXL_UNUSED(main_size);
	SGXL_UNUSED(aux_size);
}

void vglSetVertexBufferSize(uint32_t size) {
	logVglNoOp("vglSetVertexBufferSize"); SGXL_UNUSED(size); }

// No splashscreen in sgxl: logs a warning, no-op, no error; callbacks are never invoked.
void vglSetupCustomSplashscreen(vglSplashCallback init_callback,
	vglSplashCallback term_callback, vglSplashCallback main_callback,
	GLboolean clear_screen)
{
	SGXL_UNUSED(init_callback);
	SGXL_UNUSED(term_callback);
	SGXL_UNUSED(main_callback);
	SGXL_UNUSED(clear_screen);
	reportUnsupportedSplash("vglSetupCustomSplashscreen");
}

void vglSetupGarbageCollector(int priority, int affinity)
{
	logVglNoOp("vglSetupGarbageCollector");
	SGXL_UNUSED(priority);
	SGXL_UNUSED(affinity);
}

void vglSetupRenderTargetScenesNum(uint8_t display_size, uint8_t fbo_size)
{
	logVglNoOp("vglSetupRenderTargetScenesNum");
	SGXL_UNUSED(display_size);
	SGXL_UNUSED(fbo_size);
}

void vglSetupRuntimeShaderCompiler(shark_opt opt_level, int32_t use_fastmath,
	int32_t use_fastprecision, int32_t use_fastint)
{
	// Stored by the default pipeline and mapped onto SceShaccCgCompileOptions fields
	// takes effect for subsequent compilations.
	sgxl::setDefaultShaderCompileOptionsFromApi((uint32_t)opt_level, use_fastmath,
		use_fastprecision, use_fastint);
}

void vglSetupScratchMemory(GLboolean scratch_for_dynamic, GLboolean scratch_for_stream)
{
	logVglNoOp("vglSetupScratchMemory");
	SGXL_UNUSED(scratch_for_dynamic);
	SGXL_UNUSED(scratch_for_stream);
}

void vglSetupShaderPatcher(uint32_t buffer_mem_size, uint32_t vertex_usse_mem_size,
	uint32_t fragment_usse_mem_size)
{
	logVglNoOp("vglSetupShaderPatcher");
	SGXL_UNUSED(buffer_mem_size);
	SGXL_UNUSED(vertex_usse_mem_size);
	SGXL_UNUSED(fragment_usse_mem_size);
}

void vglSwapBuffers(GLboolean has_commondialog)
{
	SGXL_UNUSED(has_commondialog);
	sgxl::Library &library = sgxl::Library::get();
	if (!library.isInitialized())
	{
		library.setLastError(SGXL_ERROR_NOT_INITIALIZED);
		return;
	}
	library.present();
}

GLboolean vglSwapResolution(int width, int height)
{
	return sgxl::Library::get().requestResolution((uint32_t)width, (uint32_t)height)
		? GL_TRUE : GL_FALSE;
}

void vglUseCachedMem(GLboolean use) {
	logVglNoOp("vglUseCachedMem"); SGXL_UNUSED(use); }

void vglUseExtraMem(GLboolean usage) {
	logVglNoOp("vglUseExtraMem"); SGXL_UNUSED(usage); }

void vglUseLowPrecision(GLboolean val)
{
	// Process-wide translation option.
	sgxl::setGlslLowPrecision(val != GL_FALSE ? 1u : 0u);
}

void vglUseTripleBuffering(GLboolean usage)
{
	sgxl::Library::get().setTripleBuffering(usage != 0);
}

void vglUseVramForUSSE(GLboolean usage) {
	logVglNoOp("vglUseVramForUSSE"); SGXL_UNUSED(usage); }

void vglWaitVblankStart(GLboolean enable)
{
	sgxl::Library::get().setVsyncEnabled(enable != 0);
}

/* Returns a stable live per-texture SceGxmTexture word block (the same memory the sampler
 * consumes) for GL_TEXTURE_2D / GL_TEXTURE_CUBE_MAP. Mutations made through
 * sceGxmTextureInitLinear / GXM filter setters on the returned view are picked up at the next
 * bind and drive the backend sampler directly (zero-copy external textures). A valid target
 * with no bound texture returns a stable zeroed view (non-null, matching VitaGL's slot).
 * Any other target returns NULL and sets GL_INVALID_ENUM. */
SceGxmTexture *vglGetGxmTexture(GLenum target)
{
	sgxl::Context *context = extContext();
	if (context == 0)
	{
		return 0;
	}
	if (target != GL_TEXTURE_2D && target != GL_TEXTURE_CUBE_MAP)
	{
		context->setError(GL_INVALID_ENUM);
		return 0;
	}
	// Live per-texture view: `SceGxmTexture` is exactly four control words. Mutating the
	// returned object (sceGxmTextureInitLinear / filter setters) changes the sampler
	// descriptor on the next bind/draw, matching VitaGL's &tex->gxm_tex handle.
	uint32_t *words = context->acquireGxmTextureViewWords((uint32_t)target);
	if (words == 0)
	{
		return 0;
	}
	return reinterpret_cast<SceGxmTexture *>(words);
}

#endif // SGXL_OPTION_VGL_COMPAT
