#include "core/context.h"
#include "sgxl/sgxl_hw_formats.h"
#ifdef SGXL_OPTION_GLSL_TEXTURE_SIZE
#include "shaders/translator/glsl_texture_size_name.h"
#endif
#include "utils/options.h"
#include "utils/compressed_texture.h"
#include "backend/half_float.h"
#include "backend/texture_desc.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/program_uniforms.h"
#include "sgxl/enums.h"
#include "utils/dbg.h"
#include "utils/mem.h"
#include "shaders/shader_pipeline.h"

// GL object creation / binding / deletion and shader-program linking.
// See docs/project/GL_API_STATUS.md for the exact implemented entry-point set and
// docs/project/SDK_DOCS_INDEX.md for the official documentation used as reference.
//
// Behaviour notes (doc-backed where a GL choice had to be made):
//  * GL ES 2.0 requires a vertex and a fragment shader for a successful link; a missing
//    stage fails the link with an info log (libgxm-Reference "Shader patcher" has the
//    equivalent GXM rule: CreateVertexProgram/CreateFragmentProgram need both programs).
//  * Texture targets follow GL ES 2.0 (+ VitaGL's GL1 additions), including cube maps.
//  * Names are generation handles (objects.h): stale ids after glDelete* are rejected.

namespace sgxl {

namespace
{
// Minimal uniform-block declaration scanner for the original Cg/GLSL source. Extracts
// the block type name, instance name and Cg BUFFER[n] index (GLSL blocks are mapped to
// BUFFER[n] sequentially by glsl_translator.cpp handleUbos). Used at link time to name
// the GXP UNIFORM_BUFFER parameters (the raw GXP parameter omits block names; VitaGL gets
// them from SceShaccCg metadata).
struct ParsedUniformBlockDecl
{
	uint32_t m_bufferIndex;
	char m_blockName[kMaxUniformBlockNameBytes];
	char m_instanceName[kMaxUniformBlockNameBytes];
};

bool uboIsIdentStart(char c)
{
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}
bool uboIsIdentChar(char c)
{
	return uboIsIdentStart(c) || (c >= '0' && c <= '9');
}
void uboCopyIdent(char *dst, uint32_t capacity, const char *start, const char *end)
{
	uint32_t length = (uint32_t)(end - start);
	if (length >= capacity) { length = capacity - 1u; }
	memcpy(dst, start, length);
	dst[length] = '\0';
}
const char *uboSkipSpace(const char *p, const char *end)
{
	while (p < end)
	{
		if (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') { p++; continue; }
		if (p + 1 < end && p[0] == '/' && p[1] == '/')
		{
			p += 2;
			while (p < end && *p != '\n') { p++; }
			continue;
		}
		if (p + 1 < end && p[0] == '/' && p[1] == '*')
		{
			p += 2;
			while (p + 1 < end && !(p[0] == '*' && p[1] == '/')) { p++; }
			if (p + 1 < end) { p += 2; }
			continue;
		}
		break;
	}
	return p;
}
const char *uboPrevIdent(const char *begin, const char *p)
{
	while (p > begin && !uboIsIdentChar(p[-1])) { p--; }
	const char *end = p;
	while (p > begin && uboIsIdentChar(p[-1])) { p--; }
	return (p < end) ? p : 0;
}
uint32_t scanUniformBlockDeclarations(const char *source, uint32_t length,
	ParsedUniformBlockDecl *out, uint32_t maxOut)
{
	if (source == 0 || length == 0 || out == 0 || maxOut == 0) { return 0; }
	const char *begin = source;
	const char *end = source + length;
	const char *p = source;
	uint32_t count = 0;
	uint32_t nextGlslIndex = 0;
	while (p < end && count < maxOut)
	{
		const char *uni = p;
		while (uni + 7 <= end && memcmp(uni, "uniform", 7) != 0) { uni++; }
		if (uni + 7 > end) { break; }
		if ((uni > begin && (uboIsIdentChar(uni[-1]) || uni[-1] == '.')) ||
			(uni + 7 < end && uboIsIdentChar(uni[7])))
		{
			p = uni + 7;
			continue;
		}
		const char *q = uboSkipSpace(uni + 7, end);
		const char *brace = q;
		while (brace < end && *brace != '{' && *brace != ';' && *brace != '(' && *brace != '=')
		{
			if (brace + 1 < end && brace[0] == '/' && (brace[1] == '/' || brace[1] == '*'))
			{
				brace = uboSkipSpace(brace, end);
				continue;
			}
			brace++;
		}
		if (brace >= end || *brace != '{')
		{
			p = (uni + 7 < end) ? uni + 7 : end;
			continue;
		}
		const char *nameStart = uboPrevIdent(q, brace);
		if (nameStart == 0) { p = brace + 1; continue; }
		const char *nameEnd = nameStart;
		while (nameEnd < brace && uboIsIdentChar(*nameEnd)) { nameEnd++; }
		char blockNameBuf[kMaxUniformBlockNameBytes];
		uboCopyIdent(blockNameBuf, sizeof(blockNameBuf), nameStart, nameEnd);
		const char *rb = brace + 1;
		int depth = 1;
		while (rb < end && depth > 0)
		{
			rb = uboSkipSpace(rb, end);
			if (rb >= end) { break; }
			if (*rb == '{') { depth++; }
			else if (*rb == '}') { depth--; if (depth == 0) { break; } }
			rb++;
		}
		if (rb >= end || *rb != '}') { p = brace + 1; continue; }
		const char *after = uboSkipSpace(rb + 1, end);
		char instanceBuf[kMaxUniformBlockNameBytes];
		instanceBuf[0] = '\0';
		uint32_t bufferIndex = 0;
		bool cgStyle = false;
		if (after < end && *after == ':')
		{
			const char *colon = after;
			const char *prev = uboPrevIdent(rb + 1, colon);
			if (prev != 0)
			{
				const char *pe = prev;
				while (pe < colon && uboIsIdentChar(*pe)) { pe++; }
				uboCopyIdent(instanceBuf, sizeof(instanceBuf), prev, pe);
			}
			const char *buf = colon + 1;
			while (buf + 6 <= end && memcmp(buf, "BUFFER", 6) != 0) { buf++; }
			if (buf + 6 < end && buf[6] == '[')
			{
				const char *digit = buf + 7;
				uint32_t value = 0;
				bool any = false;
				while (digit < end && *digit >= '0' && *digit <= '9')
				{
					value = value * 10u + (uint32_t)(*digit - '0');
					digit++; any = true;
				}
				if (any) { bufferIndex = value; cgStyle = true; }
			}
		}
		else if (after < end && uboIsIdentStart(*after))
		{
			const char *ie = after;
			while (ie < end && uboIsIdentChar(*ie)) { ie++; }
			uboCopyIdent(instanceBuf, sizeof(instanceBuf), after, ie);
		}
		if (!cgStyle)
		{
			bufferIndex = nextGlslIndex++;
		}
		ParsedUniformBlockDecl &decl = out[count++];
		decl.m_bufferIndex = bufferIndex;
		uboCopyIdent(decl.m_blockName, sizeof(decl.m_blockName), nameStart, nameEnd);
		if (instanceBuf[0] == '\0')
		{
			memcpy(decl.m_instanceName, decl.m_blockName, sizeof(decl.m_instanceName));
		}
		else
		{
			memcpy(decl.m_instanceName, instanceBuf, sizeof(decl.m_instanceName));
		}
		p = rb + 1;
	}
	return count;
}
} // namespace

// Defined after the texture-upload implementations (uses the internal-heap allocator).
namespace {

// Computes the planar YUV420 upload size (defined with the texture-upload helpers below).
uint32_t yuv420TextureBytes(uint32_t width, uint32_t height);

void copyInfoLog(char *destination, uint32_t destinationSize, const char *source)
{
	if (destination == 0 || destinationSize == 0)
	{
		return;
	}

	uint32_t index = 0;
	if (source != 0)
	{
		while (source[index] != '\0' && index + 1 < destinationSize)
		{
			destination[index] = source[index];
			index++;
		}
	}
	destination[index] = '\0';
}

bool isShaderType(uint32_t type)
{
	// GL_CG_*_SHADER_EXT: pre-translated Cg accepted by VitaGL/GLES2 extension.
	return type == GL_VERTEX_SHADER || type == GL_FRAGMENT_SHADER
		|| type == GL_CG_VERTEX_SHADER_EXT || type == GL_CG_FRAGMENT_SHADER_EXT;
}

bool isBufferTarget(uint32_t target)
{
	// Standard buffer targets, including the PBO targets used for texture upload/readback.
	return target == GL_ARRAY_BUFFER || target == GL_ELEMENT_ARRAY_BUFFER
		|| target == GL_UNIFORM_BUFFER || target == GL_PIXEL_PACK_BUFFER
		|| target == GL_PIXEL_UNPACK_BUFFER;
}

bool isBufferUsage(uint32_t usage)
{
	// Draw/read/copy usage hints (GL 1.5/2.0/3.0); the engine treats them as hints.
	return usage == GL_STREAM_DRAW || usage == GL_STREAM_READ || usage == GL_STREAM_COPY
		|| usage == GL_STATIC_DRAW || usage == GL_STATIC_READ || usage == GL_STATIC_COPY
		|| usage == GL_DYNAMIC_DRAW || usage == GL_DYNAMIC_READ || usage == GL_DYNAMIC_COPY;
}

bool isTextureFormat(uint32_t format)
{
	switch (format)
	{
	case GL_RGBA:
	case GL_RGB:
	case GL_RGBA4:
	case GL_RGB5_A1:
	case GL_RGB565:
	case GL_RGBA8:
	case GL_RGB8:
	case GL_LUMINANCE:
	case GL_LUMINANCE_ALPHA:
	case GL_ALPHA:
	case GL_RED:
	case GL_R8:
	case GL_RG:
	case GL_RG8:
	case GL_BGR:
	case GL_BGRA:
	case GL_ABGR_EXT:
	case GL_RGB10_A2:
	case GL_R11F_G11F_B10F: // GL_EXT_packed_float
	case GL_RGBA16F:
	case GL_RGB16F:
	case GL_RGBA32F:
	case GL_RGB32F:
	case GL_ALPHA8_OES:
	case GL_LUMINANCE8_OES:
	case GL_LUMINANCE4_ALPHA4_OES:
	case GL_INTENSITY:
		return true;
	default:
		return false;
	}
}

// Single-channel R internal formats. GL_RED (unsized R8) and GL_R8 (sized R8) use native
// GXM U8_R storage (1 byte per texel, LINEAR): U8_R has a matching colour surface and
// supports raw-Cg 1-component queries. The depth-alias F32M_R format also lives here.
// See backend/texture_desc.cpp for the full mapping note.
bool isRedInternalFormat(uint32_t format)
{
	// 0x13000000 is sgxl's internal GXM DF32M/F32M_R format used by vglTexImageDepthBuffer
	// (a real 1-component float texture so raw-Cg tex2D<float> queries are valid).
	return format == GL_RED || format == GL_R8 || format == kg_glDepthAliasF32m;
}

// Dual-channel RG internal formats. GL_RG (unsized R8G8) and GL_RG8 are A8B8G8R8-backed:
// GL_RG uploads expand to (R, G, 0, 1), sampling exposes R/G in the red/green channels with
// B=0/A=1, and the texture can be an FBO colour target on the A8B8G8R8 render-target path
// (GXM U8U8_GR has no matching colour surface in sgxl's current PBE/EOT path).
bool isRgInternalFormat(uint32_t format)
{
	return format == GL_RG || format == GL_RG8;
}

// Upload source formats for the single/dual-channel paths. VitaGL accepts both the
// unsized (GL_RED/GL_RG) and sized (GL_R8/GL_RG8) names as the source format; the data
// layout is identical (1 or 2 bytes per texel), so accept both for compatibility.
bool isRedUploadFormat(uint32_t format)
{
	return format == GL_RED || format == GL_R8;
}

bool isRgUploadFormat(uint32_t format)
{
	return format == GL_RG || format == GL_RG8;
}

bool isTextureDataType(uint32_t type)
{
	switch (type)
	{
	case GL_UNSIGNED_BYTE:
	case GL_BYTE:
	case GL_UNSIGNED_SHORT:
	case GL_SHORT:
	case GL_UNSIGNED_INT:
	case GL_INT:
	case GL_FLOAT:
	case GL_HALF_FLOAT_OES:
	case GL_FLOAT_32_UNSIGNED_INT_24_8_REV:
	// Packed 16-bit pixel types (not in the stripped GLES2 headers):
	// GL_UNSIGNED_SHORT_5_6_5, _4_4_4_4 and _5_5_5_1.
	case GL_UNSIGNED_SHORT_5_6_5:
	case GL_UNSIGNED_SHORT_4_4_4_4:
	case GL_UNSIGNED_SHORT_5_5_5_1:
		return true;
	default:
		return false;
	}
}

bool isDepthAttachment(uint32_t attachment)
{
	return attachment == GL_DEPTH_ATTACHMENT || attachment == GL_STENCIL_ATTACHMENT
		|| attachment == GL_DEPTH_STENCIL_ATTACHMENT;
}

// GL_OES_packed_depth_stencil / GL_EXT_packed_depth_stencil renderbuffer formats.
bool isDepthStencilFormat(uint32_t internalFormat)
{
	switch (internalFormat)
	{
	case GL_DEPTH_COMPONENT:
	case GL_DEPTH_COMPONENT16:
	case GL_DEPTH_COMPONENT24: // GL_OES_depth24
	case GL_DEPTH_COMPONENT32F:
	case GL_STENCIL_INDEX8:
	case GL_DEPTH_STENCIL:
	case GL_DEPTH24_STENCIL8:
		return true;
	default:
		return false;
	}
}

bool isPackedDepthStencilFormat(uint32_t internalFormat)
{
	return internalFormat == GL_DEPTH_STENCIL || internalFormat == GL_DEPTH24_STENCIL8;
}

uint32_t estimateMipLevels(uint32_t width, uint32_t height)
{
	uint32_t levels = 1;
	uint32_t size = width > height ? width : height;
	while (size > 1)
	{
		size >>= 1;
		levels++;
	}
	return levels;
}

// Element size in bytes of one array element of a reflected uniform.
} // namespace

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------

void Context::genBuffers(int32_t count, uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t name = m_buffers.create();
		if (name == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			names[i] = 0;
			continue;
		}
		names[i] = name;
	}
}

void Context::createBuffers(int32_t count, uint32_t *names)
{
	genBuffers(count, names);
}

void Context::bindBuffer(uint32_t target, uint32_t buffer)
{
	if (!isBufferTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return;
	}

	if (buffer != 0 && m_buffers.get(buffer) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	if (target == GL_ARRAY_BUFFER)
	{
		m_arrayBuffer = buffer;
	}
	else if (target == GL_ELEMENT_ARRAY_BUFFER)
	{
		currentVertexArrayObject()->m_elementBuffer = buffer;
	}
	else if (target == GL_PIXEL_PACK_BUFFER)
	{
		m_pixelPackBuffer = buffer;
	}
	else if (target == GL_PIXEL_UNPACK_BUFFER)
	{
		m_pixelUnpackBuffer = buffer;
	}
	else
	{
		m_uniformBuffer = buffer;
	}
}

void Context::deleteBuffers(int32_t count, const uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t name = names[i];
		BufferObject *buffer = m_buffers.get(name);
		if (buffer == 0)
		{
			continue;
		}

		if (buffer->m_backendHandle != 0 && m_backend != 0)
		{
			m_backend->destroyBuffer(buffer->m_backendHandle);
		}
		if (buffer->m_shadow != 0)
		{
			mem::deallocate(buffer->m_shadow);
		}
		m_buffers.remove(name);

		if (m_arrayBuffer == name)
		{
			m_arrayBuffer = 0;
		}
		if (m_uniformBuffer == name)
		{
			m_uniformBuffer = 0;
		}
		for (uint32_t v = 0; v < kMaxVertexArrayObjects; v++)
		{
			const uint32_t arrayName = m_vertexArrays.getNameAt(v);
			VertexArrayObject *array = m_vertexArrays.get(arrayName);
			if (array != 0 && array->m_elementBuffer == name)
			{
				array->m_elementBuffer = 0;
			}
		}
	}
}

void Context::bufferData(uint32_t target, uint32_t size, const void *data, uint32_t usage)
{
	if (!isBufferTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (!isBufferUsage(usage))
	{
		setError(GL_INVALID_ENUM);
		return;
	}

	const uint32_t name = getBoundBufferName(target);
	BufferObject *buffer = m_buffers.get(name);
	if (buffer == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	if (buffer->m_shadow != 0)
	{
		mem::deallocate(buffer->m_shadow);
		buffer->m_shadow = 0;
	}
	const uint32_t previousSize = buffer->m_size;
	buffer->m_shadow = (uint8_t *)mem::allocate(size, 4);
	if (size != 0 && buffer->m_shadow == 0)
	{
		setError(GL_OUT_OF_MEMORY);
		return;
	}
	if (data != 0 && size != 0)
	{
		memcpy(buffer->m_shadow, data, size);
	}
	buffer->m_target = target;
	buffer->m_size = size;
	buffer->m_usage = usage;

	if (m_backend != 0)
	{
		// glBufferData replaces the data store. A larger store must be reallocated in the
		// backend: updateBuffer only writes within the existing backend size, so growing without
		// reallocation leaves the backend record at the previous size and later draws fail the
		// bounds check (e.g. a 3-instance VBO grown to 4 instances).
		if (buffer->m_backendHandle != 0 && size > previousSize)
		{
			m_backend->destroyBuffer(buffer->m_backendHandle);
			buffer->m_backendHandle = 0;
		}
		if (buffer->m_backendHandle == 0)
		{
			BufferDesc desc;
			desc.m_target = target;
			desc.m_size = size;
			desc.m_usage = usage;
			buffer->m_backendHandle = m_backend->createBuffer(desc, data, size);
		}
		else
		{
			m_backend->updateBuffer(buffer->m_backendHandle, 0, size, data);
		}
	}
	SGXL_UNUSED(name);
}

void Context::bufferSubData(uint32_t target, uint32_t offset, uint32_t size,
	const void *data)
{
	if (!isBufferTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (size != 0 && data == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	const uint32_t name = getBoundBufferName(target);
	BufferObject *buffer = m_buffers.get(name);
	if (buffer == 0 || buffer->m_size < offset || buffer->m_size - offset < size)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	if (buffer->m_shadow != 0 && data != 0 && size != 0)
	{
		memcpy(buffer->m_shadow + offset, data, size);
	}
	if (m_backend != 0 && buffer->m_backendHandle != 0)
	{
		m_backend->updateBuffer(buffer->m_backendHandle, offset, size, data);
	}
}

void Context::getBufferSubData(uint32_t target, uint32_t offset, uint32_t size, void *data)
{
	if (!isBufferTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (data == 0 && size != 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	BufferObject *buffer = m_buffers.get(getBoundBufferName(target));
	if (buffer == 0 || buffer->m_shadow == 0 || buffer->m_size < offset
		|| buffer->m_size - offset < size)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	memcpy(data, buffer->m_shadow + offset, size);
}

bool Context::getBufferParameter(uint32_t target, uint32_t pname, int32_t *value) const
{
	if (value == 0)
	{
		return false;
	}

	const BufferObject *buffer = m_buffers.get(getBoundBufferName(target));
	if (buffer == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return false;
	}

	switch (pname)
	{
	case GL_BUFFER_SIZE:
		*value = (int32_t)buffer->m_size;
		return true;
	case GL_BUFFER_USAGE:
		*value = (int32_t)buffer->m_usage;
		return true;
	case GL_BUFFER_MAPPED:
		*value = (buffer->m_flags & 1u) != 0 ? 1 : 0;
		return true;
	default:
		const_cast<Context *>(this)->setError(GL_INVALID_ENUM);
		return false;
	}
}

void *Context::getBufferPointer(uint32_t target) const
{
	if (!isBufferTarget(target))
	{
		const_cast<Context *>(this)->setError(GL_INVALID_ENUM);
		return 0;
	}
	const BufferObject *buffer = m_buffers.get(getBoundBufferName(target));
	if (buffer == 0)
	{
		return 0;
	}
	if ((buffer->m_flags & 1u) == 0 || buffer->m_shadow == 0)
	{
		return 0;
	}
	return buffer->m_shadow + buffer->m_mapOffset;
}

void *Context::mapBuffer(uint32_t target, uint32_t access)
{
	if (!isBufferTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return 0;
	}
	if (access != GL_READ_ONLY && access != GL_WRITE_ONLY && access != GL_READ_WRITE)
	{
		setError(GL_INVALID_ENUM);
		return 0;
	}

	BufferObject *buffer = m_buffers.get(getBoundBufferName(target));
	if (buffer == 0 || buffer->m_shadow == 0)
	{
		setError(GL_INVALID_OPERATION);
		return 0;
	}
	if ((buffer->m_flags & 1u) != 0)
	{
		setError(GL_INVALID_OPERATION);
		return 0;
	}

	buffer->m_flags |= 1u; // mapped
	buffer->m_mapOffset = 0u;
	buffer->m_mapLength = buffer->m_size;
	buffer->m_mapAccess = 0u;
	return buffer->m_shadow;
}

void *Context::mapBufferRange(uint32_t target, int32_t offset, int32_t length,
	uint32_t access)
{
	if (!isBufferTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return 0;
	}
	BufferObject *buffer = m_buffers.get(getBoundBufferName(target));
	if (buffer == 0)
	{
		setError(GL_INVALID_OPERATION);
		return 0;
	}
	// GL_EXT_map_buffer_range error contract:
	//  INVALID_VALUE: negative offset/length, offset+length > BUFFER_SIZE, or access bits
	//                 outside the six defined flags.
	//  INVALID_OPERATION: length == 0, already mapped, neither READ nor WRITE, READ combined
	//                 with INVALIDATE_RANGE/INVALIDATE_BUFFER/UNSYNCHRONIZED, or
	//                 FLUSH_EXPLICIT without WRITE.
	const uint32_t kAccessMask = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT |
		GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT |
		GL_MAP_FLUSH_EXPLICIT_BIT | GL_MAP_UNSYNCHRONIZED_BIT;
	if (offset < 0 || length < 0 || (access & ~kAccessMask) != 0u)
	{
		setError(GL_INVALID_VALUE);
		return 0;
	}
	const uint64_t end = (uint64_t)(uint32_t)offset + (uint64_t)(uint32_t)length;
	if (end > (uint64_t)buffer->m_size)
	{
		setError(GL_INVALID_VALUE);
		return 0;
	}
	const bool read = (access & GL_MAP_READ_BIT) != 0u;
	const bool write = (access & GL_MAP_WRITE_BIT) != 0u;
	if (length == 0 || (buffer->m_flags & 1u) != 0 || (!read && !write) ||
		(read && (access & (GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT |
			GL_MAP_UNSYNCHRONIZED_BIT)) != 0u) ||
		((access & GL_MAP_FLUSH_EXPLICIT_BIT) != 0u && !write))
	{
		setError(GL_INVALID_OPERATION);
		return 0;
	}
	if (buffer->m_shadow == 0)
	{
		setError(GL_INVALID_OPERATION);
		return 0;
	}

	buffer->m_flags |= 1u; // mapped
	buffer->m_mapOffset = (uint32_t)offset;
	buffer->m_mapLength = (uint32_t)length;
	buffer->m_mapAccess = access;
	return buffer->m_shadow + buffer->m_mapOffset;
}

void Context::flushMappedBufferRange(uint32_t target, int32_t offset, int32_t length)
{
	if (!isBufferTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	BufferObject *buffer = m_buffers.get(getBoundBufferName(target));
	if (buffer == 0 || (buffer->m_flags & 1u) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (offset < 0 || length < 0 ||
		(uint64_t)(uint32_t)offset + (uint64_t)(uint32_t)length >
			(uint64_t)buffer->m_mapLength)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if ((buffer->m_mapAccess & GL_MAP_FLUSH_EXPLICIT_BIT) == 0u)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (m_backend != 0 && buffer->m_backendHandle != 0 && buffer->m_shadow != 0 &&
		length != 0)
	{
		const uint32_t bufferOffset = buffer->m_mapOffset + (uint32_t)offset;
		m_backend->updateBuffer(buffer->m_backendHandle, bufferOffset,
			(uint32_t)length, buffer->m_shadow + bufferOffset);
	}
}

bool Context::unmapBuffer(uint32_t target)
{
	if (!isBufferTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return false;
	}

	BufferObject *buffer = m_buffers.get(getBoundBufferName(target));
	if (buffer == 0 || (buffer->m_flags & 1u) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return false;
	}

	buffer->m_flags &= ~1u;
	if (m_backend != 0 && buffer->m_backendHandle != 0 && buffer->m_shadow != 0 &&
		buffer->m_mapLength != 0)
	{
		// Upload the mapped range (whole buffer for glMapBuffer). With FLUSH_EXPLICIT the
		// flushed subranges were already uploaded; uploading the range again is harmless.
		m_backend->updateBuffer(buffer->m_backendHandle, buffer->m_mapOffset,
			buffer->m_mapLength, buffer->m_shadow + buffer->m_mapOffset);
	}
	buffer->m_mapOffset = 0u;
	buffer->m_mapLength = 0u;
	buffer->m_mapAccess = 0u;
	return true;
}

// ---------------------------------------------------------------------------
// Vertex arrays / attributes
// ---------------------------------------------------------------------------

void Context::genVertexArrays(int32_t count, uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t name = m_vertexArrays.create();
		if (name == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			names[i] = 0;
			continue;
		}
		names[i] = name;
	}
}

void Context::bindVertexArray(uint32_t array)
{
	if (array != 0 && m_vertexArrays.get(array) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	m_currentVertexArray = array;
	m_vertexAttributesDirty = 1;
}

void Context::deleteVertexArrays(int32_t count, const uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	for (int32_t i = 0; i < count; i++)
	{
		if (names[i] == m_currentVertexArray)
		{
			m_currentVertexArray = 0;
			m_vertexAttributesDirty = 1;
		}
		m_vertexArrays.remove(names[i]);
	}
}

void Context::enableVertexAttribArray(uint32_t index)
{
	if (index >= kMaxVertexAttributes)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	currentVertexArrayObject()->m_attributes[index].m_enabled = 1;
	m_vertexAttributesDirty = 1;
}

void Context::disableVertexAttribArray(uint32_t index)
{
	if (index >= kMaxVertexAttributes)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	currentVertexArrayObject()->m_attributes[index].m_enabled = 0;
	m_vertexAttributesDirty = 1;
}

#ifdef SGXL_OPTION_VGL_COMPAT
void Context::vertexAttribPointerMapped(uint32_t index, const void *pointer)
{
	if (index >= kMaxVertexAttributes)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	// The mapped pointer already lives in GPU-visible memory; reuse the attribute format
	// that was set by the previous glVertexAttribPointer call.
	const VertexAttributeState &attribute = currentVertexArrayObject()->m_attributes[index];
	vertexAttribPointer(index, (int32_t)attribute.m_size, attribute.m_type,
		(uint8_t)attribute.m_normalized, (int32_t)attribute.m_stride, pointer);
}
#endif

void Context::vertexAttribPointer(uint32_t index, int32_t size, uint32_t type,
	uint8_t normalized, int32_t stride, const void *pointer)
{
	if (index >= kMaxVertexAttributes)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (size < 1 || size > 4)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (type != GL_FLOAT && type != GL_BYTE && type != GL_UNSIGNED_BYTE
		&& type != GL_SHORT && type != GL_UNSIGNED_SHORT && type != GL_FIXED
		&& type != GL_HALF_FLOAT_OES)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (stride < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	VertexAttributeState &attribute = currentVertexArrayObject()->m_attributes[index];
	attribute.m_size = (uint32_t)size;
	attribute.m_type = type;
	attribute.m_normalized = normalized != 0 ? 1u : 0u;
	attribute.m_stride = (uint32_t)stride;
	// glVertexAttribPointer does not change GL_VERTEX_ATTRIB_ARRAY_DIVISOR (GLES3/GL 3.3;
	// VitaGL keeps vertex_attrib_divisor untouched here too). Only the initial VAO
	// state and glVertexAttribDivisor set it. Instancing depends on this: apps commonly set
	// glVertexAttribDivisor before or after the pointer call.
	attribute.m_usesFixedValue = 0;
	if (m_arrayBuffer != 0)
	{
		attribute.m_buffer = m_arrayBuffer;
		attribute.m_offset = (uint32_t)(uintptr_t)pointer;
		attribute.m_clientPointer = 0;
	}
	else
	{
		attribute.m_buffer = 0;
		attribute.m_offset = 0;
		attribute.m_clientPointer = pointer;
	}
	m_vertexAttributesDirty = 1;
}

void Context::vertexAttribDivisor(uint32_t index, uint32_t divisor)
{
	if (index >= kMaxVertexAttributes)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	currentVertexArrayObject()->m_attributes[index].m_divisor = divisor;
	m_vertexAttributesDirty = 1;
}

void Context::vertexAttrib4f(uint32_t index, float x, float y, float z, float w)
{
	if (index >= kMaxVertexAttributes)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	VertexAttributeState &attribute = currentVertexArrayObject()->m_attributes[index];
	attribute.m_fixedValue[0] = x;
	attribute.m_fixedValue[1] = y;
	attribute.m_fixedValue[2] = z;
	attribute.m_fixedValue[3] = w;
	attribute.m_usesFixedValue = 1;
	m_vertexAttributesDirty = 1;
}

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------

void Context::releaseShaderResources(ShaderObject *shader)
{
	if (shader == 0)
	{
		return;
	}
	if (shader->m_source != 0)
	{
		mem::deallocate(shader->m_source);
		shader->m_source = 0;
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	if (shader->m_gxpData != 0)
	{
		mem::deallocate(shader->m_gxpData);
		shader->m_gxpData = 0;
	}
	shader->m_gxpSize = 0;
#endif
	shader->m_length = 0;
}

uint32_t Context::createShader(uint32_t type)
{
	if (!isShaderType(type))
	{
		setError(GL_INVALID_ENUM);
		return 0;
	}

	uint32_t stage = type;
	uint32_t language = kShaderLanguageGlslEs;
	if (type == GL_CG_VERTEX_SHADER_EXT)
	{
		stage = GL_VERTEX_SHADER;
		language = kShaderLanguageCg;
	}
	else if (type == GL_CG_FRAGMENT_SHADER_EXT)
	{
		stage = GL_FRAGMENT_SHADER;
		language = kShaderLanguageCg;
	}

	const uint32_t name = m_shaders.create();
	if (name == 0)
	{
		setError(GL_OUT_OF_MEMORY);
		return 0;
	}

	ShaderObject *shader = m_shaders.get(name);
	shader->m_stage = stage;
	shader->m_language = language;
	shader->m_status = kShaderStatusEmpty;
#ifdef SGXL_OPTION_VGL_COMPAT
	shader->m_gxpData = 0;
	shader->m_gxpSize = 0;
#endif
	shader->m_infoLog[0] = '\0';
	return name;
}

void Context::deleteShader(uint32_t shader)
{
	ShaderObject *object = m_shaders.get(shader);
	if (object == 0)
	{
		return;
	}

	if (object->m_refCount != 0)
	{
		object->m_deletePending = 1;
		return;
	}

	releaseShaderResources(object);
	m_shaders.remove(shader);
}

void Context::shaderSource(uint32_t shader, int32_t count, const char *const *strings,
	const int32_t *lengths)
{
	if (count < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (count > 0 && strings == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	ShaderObject *object = m_shaders.get(shader);
	if (object == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	uint32_t totalLength = 1;
	for (int32_t i = 0; i < count; i++)
	{
		if (strings[i] == 0)
		{
			setError(GL_INVALID_VALUE);
			return;
		}
		const uint32_t length = (lengths != 0 && lengths[i] >= 0)
			? (uint32_t)lengths[i] : (uint32_t)strlen(strings[i]);
		totalLength += length;
	}

	if (object->m_source != 0)
	{
		mem::deallocate(object->m_source);
		object->m_source = 0;
	}
	object->m_source = (char *)mem::allocate(totalLength, 4);
	if (object->m_source == 0)
	{
		setError(GL_OUT_OF_MEMORY);
		return;
	}

	uint32_t offset = 0;
	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t length = (lengths != 0 && lengths[i] >= 0)
			? (uint32_t)lengths[i] : (uint32_t)strlen(strings[i]);
		if (length != 0)
		{
			memcpy(object->m_source + offset, strings[i], length);
		}
		offset += length;
	}
	object->m_source[offset] = '\0';
	object->m_length = offset;
	object->m_status = kShaderStatusSourceSet;
}

namespace {

// Fills the pipeline compile request for one GL shader stage. Shared by the immediate
// Cg compile path (glCompileShader) and the deferred pair-compile path (glLinkProgram).
void fillShaderCompileRequest(ShaderCompileRequest *request, const ShaderObject *shader,
	uint32_t gpuStage, const char *debugName)
{
	memset(request, 0, sizeof(*request));
	request->m_structVersion = kCompiledProgramVersion;
	request->m_unitCount = 1;
	request->m_units[0].m_text = shader->m_source;
	request->m_units[0].m_length = shader->m_length;
	request->m_units[0].m_stage = gpuStage;
	request->m_units[0].m_language = shader->m_language;
	request->m_units[0].m_debugName = debugName;
	request->m_debugName = debugName;
	request->m_options.m_optimizationLevel = 3;
	request->m_options.m_warningLevel = 2;
	request->m_options.m_flags = 0;
}

bool diagnosticsHaveErrors(const ShaderDiagnostics &diagnostics)
{
	for (uint32_t i = 0; i < diagnostics.m_count; i++)
	{
		if (diagnostics.m_items[i].m_level == kShaderDiagnosticError)
		{
			return true;
		}
	}
	return false;
}

// Renders the first pipeline diagnostic (or a generic message) into a GL info log so
// console apps see the actual SceShaccCg error (missing module, compile error, ...).
void writeDiagnostics(char *destination, uint32_t destinationSize,
	const ShaderDiagnostics &diagnostics, const char *prefix)
{
	if (destination == 0 || destinationSize == 0)
	{
		return;
	}
	if (diagnostics.m_count == 0)
	{
		copyInfoLog(destination, destinationSize, prefix);
		return;
	}

	const ShaderDiagnostic &item = diagnostics.m_items[0];
	char buffer[320];
	if (item.m_message[0] != '\0')
	{
		snprintf(buffer, sizeof(buffer), "%sline %u: %s", prefix,
			(unsigned)item.m_line, item.m_message);
	}
	else
	{
		snprintf(buffer, sizeof(buffer), "%sline %u (diagnostic code %u)", prefix,
			(unsigned)item.m_line, (unsigned)item.m_code);
	}
	copyInfoLog(destination, destinationSize, buffer);
}

void appendInfoLog(char *destination, uint32_t destinationSize, const char *text)
{
	if (destination == 0 || destinationSize == 0 || text == 0 || text[0] == '\0')
	{
		return;
	}
	uint32_t length = (uint32_t)strlen(destination);
	if (length + 1 < destinationSize)
	{
		snprintf(destination + length, destinationSize - length, ": %s", text);
	}
}

} // namespace

void Context::compileShader(uint32_t shader)
{
	ShaderObject *object = m_shaders.get(shader);
	if (object == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (object->m_source == 0)
	{
#ifdef SGXL_OPTION_VGL_COMPAT
		if (object->m_gxpData != 0 && object->m_gxpSize != 0)
		{
			// Precompiled GXP attached through vglShaderGxpBinary: nothing to compile.
			object->m_status = kShaderStatusCompiled;
			object->m_infoLog[0] = '\0';
			return;
		}
#endif
		setError(GL_INVALID_OPERATION);
		return;
	}

	// VitaGL postponement semantics apply to GLSL only: Cg shaders
	// (GL_CG_*_SHADER_EXT) are compiled immediately so glGetShaderiv(GL_COMPILE_STATUS)
	// and glGetShaderInfoLog report the actual SceShaccCg result. GLSL stays deferred to
	// glLinkProgram so the vertex and fragment stages can be translated together.
	object->m_status = kShaderStatusCompiled;
	object->m_infoLog[0] = '\0';

	if (object->m_language == kShaderLanguageCg && m_shaderPipeline != 0)
	{
		const uint32_t gpuStage = (object->m_stage == GL_VERTEX_SHADER)
			? kShaderVertex : kShaderFragment;
		ShaderCompileRequest request;
		fillShaderCompileRequest(&request, object, gpuStage, "sgxl-cg-shader");

		CompiledProgram *compiled = (CompiledProgram *)mem::allocate(
			sizeof(CompiledProgram), 8);
		if (compiled == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			return;
		}
		memset(compiled, 0, sizeof(*compiled));
		compiled->reset();

		const ShaderResult result = m_shaderPipeline->compileProgram(request, compiled);
		if (result == kShaderResultOk && !diagnosticsHaveErrors(compiled->m_diagnostics))
		{
			object->m_status = kShaderStatusCompiled;
			object->m_infoLog[0] = '\0';
		}
		else
		{
			object->m_status = kShaderStatusFailed;
			writeDiagnostics(object->m_infoLog, sizeof(object->m_infoLog),
				compiled->m_diagnostics, "Cg compile failed: ");
		}

		// The link step recompiles through the pipeline (memory cache hit); the shader
		// object only keeps the compile status/diagnostics.
		m_shaderPipeline->releaseProgram(*compiled);
		mem::deallocate(compiled);
	}
}

bool Context::getShaderParameter(uint32_t shader, uint32_t pname, int32_t *value) const
{
	if (value == 0)
	{
		return false;
	}

	const ShaderObject *object = m_shaders.get(shader);
	if (object == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return false;
	}

	switch (pname)
	{
	case GL_COMPILE_STATUS:
		*value = object->m_status == kShaderStatusCompiled ? 1 : 0;
		return true;
	case GL_SHADER_TYPE:
		*value = (int32_t)object->m_stage;
		return true;
	case GL_DELETE_STATUS:
		*value = object->m_deletePending != 0 ? 1 : 0;
		return true;
	case GL_INFO_LOG_LENGTH:
		*value = (int32_t)strlen(object->m_infoLog) + 1;
		return true;
	case GL_SHADER_SOURCE_LENGTH:
		*value = (int32_t)object->m_length + 1;
		return true;
	default:
		const_cast<Context *>(this)->setError(GL_INVALID_ENUM);
		return false;
	}
}

void Context::getShaderInfoLog(uint32_t shader, int32_t maxLength, int32_t *length,
	char *infoLog) const
{
	const ShaderObject *object = m_shaders.get(shader);
	if (object == 0)
	{
		if (infoLog != 0 && maxLength > 0)
		{
			infoLog[0] = '\0';
		}
		if (length != 0)
		{
			*length = 0;
		}
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return;
	}

	const uint32_t logLength = (uint32_t)strlen(object->m_infoLog);
	uint32_t copied = logLength + 1;
	if (maxLength <= 0 || infoLog == 0)
	{
		copied = 0;
	}
	else if (copied > (uint32_t)maxLength)
	{
		copied = (uint32_t)maxLength;
	}
	if (copied != 0)
	{
		memcpy(infoLog, object->m_infoLog, copied - 1);
		infoLog[copied - 1] = '\0';
	}
	if (length != 0)
	{
		*length = (int32_t)copied;
	}
}

void Context::getShaderSource(uint32_t shader, int32_t maxLength, int32_t *length,
	char *source) const
{
	const ShaderObject *object = m_shaders.get(shader);
	if (object == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return;
	}
	if (source != 0 && maxLength > 0)
	{
		const uint32_t copyLength = (uint32_t)maxLength - 1 < object->m_length
			? (uint32_t)maxLength - 1 : object->m_length;
		memcpy(source, object->m_source, copyLength);
		source[copyLength] = '\0';
		if (length != 0)
		{
			*length = (int32_t)copyLength;
		}
	}
	else if (length != 0)
	{
		*length = 0;
	}
}

// ---------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------

#ifdef SGXL_OPTION_VGL_COMPAT
void Context::setShaderGxpBinary(uint32_t shader, const void *binary, int32_t length)
{
	ShaderObject *object = m_shaders.get(shader);
	if (object == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (binary == 0 || length <= 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	uint8_t *copy = (uint8_t *)mem::allocate((uint32_t)length, 8);
	if (copy == 0)
	{
		setError(GL_OUT_OF_MEMORY);
		return;
	}
	memcpy(copy, binary, (size_t)length);
	if (object->m_gxpData != 0)
	{
		mem::deallocate(object->m_gxpData);
	}
	object->m_gxpData = copy;
	object->m_gxpSize = (uint32_t)length;
	object->m_status = kShaderStatusCompiled;
	object->m_language = kShaderLanguageCg;
	object->m_infoLog[0] = '\0';
}

bool Context::getProgramGxpBinary(uint32_t program, uint32_t stage, const void **outData,
	uint32_t *outSize)
{
	if (outData == 0 || outSize == 0)
	{
		return false;
	}
	*outData = 0;
	*outSize = 0;
	ProgramObject *object = m_programs.get(program);
	if (object == 0)
	{
		return false;
	}
	const CompiledProgram *compiled = stage == kShaderVertex ? object->m_vertexCompiled
		: (stage == kShaderFragment ? object->m_fragmentCompiled : 0);
	if (compiled == 0 || compiled->m_binary.m_data == 0 || compiled->m_binary.m_size == 0)
	{
		return false;
	}
	*outData = compiled->m_binary.m_data;
	*outSize = compiled->m_binary.m_size;
	return true;
}

#endif // SGXL_OPTION_VGL_COMPAT

void Context::releaseProgramResources(ProgramObject *program, bool detachShaders)
{
	if (program == 0)
	{
		return;
	}

	if (m_shaderPipeline != 0)
	{
		if (program->m_vertexCompiled != 0)
		{
			m_shaderPipeline->releaseProgram(*program->m_vertexCompiled);
		}
		if (program->m_fragmentCompiled != 0)
		{
			m_shaderPipeline->releaseProgram(*program->m_fragmentCompiled);
		}
	}
	if (program->m_vertexCompiled != 0)
	{
		mem::deallocate(program->m_vertexCompiled);
		program->m_vertexCompiled = 0;
	}
	if (program->m_fragmentCompiled != 0)
	{
		mem::deallocate(program->m_fragmentCompiled);
		program->m_fragmentCompiled = 0;
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	if (program->m_gxpVertexData != 0)
	{
		mem::deallocate(program->m_gxpVertexData);
		program->m_gxpVertexData = 0;
	}
	program->m_gxpVertexSize = 0;
	if (program->m_gxpFragmentData != 0)
	{
		mem::deallocate(program->m_gxpFragmentData);
		program->m_gxpFragmentData = 0;
	}
	program->m_gxpFragmentSize = 0;
#endif

	// Detach shaders (the GL delete-pending rule applies here too). Relinking a program
	// must keep its attached shaders, so linkProgram() calls this with detachShaders
	// false and captures the shader objects before releasing the previous link objects.
	if (detachShaders)
	{
		const uint32_t stages[2] = { program->m_vertexShader, program->m_fragmentShader };
		for (uint32_t i = 0; i < 2; i++)
		{
			if (stages[i] == 0)
			{
				continue;
			}
			ShaderObject *shader = m_shaders.get(stages[i]);
			if (shader != 0)
			{
				if (shader->m_refCount > 0)
				{
					shader->m_refCount--;
				}
				if (shader->m_refCount == 0 && shader->m_deletePending)
				{
					releaseShaderResources(shader);
					m_shaders.remove(stages[i]);
				}
			}
		}
		program->m_vertexShader = 0;
		program->m_fragmentShader = 0;
	}

	if (program->m_backendHandle != 0 && m_backend != 0)
	{
		m_backend->destroyProgram(program->m_backendHandle);
		program->m_backendHandle = 0;
	}
	if (program->m_reflection != 0)
	{
		mem::deallocate(program->m_reflection);
		program->m_reflection = 0;
	}
	if (program->m_uniformData != 0)
	{
		mem::deallocate(program->m_uniformData);
		program->m_uniformData = 0;
	}
	program->m_uniformDataSize = 0;
	program->m_status = kProgramStatusEmpty;
}

uint32_t Context::createProgram()
{
	const uint32_t name = m_programs.create();
	if (name == 0)
	{
		setError(GL_OUT_OF_MEMORY);
		return 0;
	}
	ProgramObject *program = m_programs.get(name);
	program->m_status = kProgramStatusEmpty;
#ifdef SGXL_OPTION_VGL_COMPAT
	program->m_packedAttribNextIndex = 0;
#endif
	return name;
}

void Context::deleteProgram(uint32_t progr)
{
	ProgramObject *program = m_programs.get(progr);
	if (program == 0)
	{
		return;
	}

	if (m_currentProgram == progr)
	{
		useProgram(0);
	}
	releaseProgramResources(program);
	m_programs.remove(progr);
}

void Context::attachShader(uint32_t program, uint32_t shader)
{
	ProgramObject *object = m_programs.get(program);
	ShaderObject *shaderObject = m_shaders.get(shader);
	if (object == 0 || shaderObject == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	ShaderObject *previous = 0;
	uint32_t *slot = 0;
	if (shaderObject->m_stage == GL_VERTEX_SHADER)
	{
		slot = &object->m_vertexShader;
	}
	else if (shaderObject->m_stage == GL_FRAGMENT_SHADER)
	{
		slot = &object->m_fragmentShader;
	}
	else
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	if (*slot != 0 && *slot != shader)
	{
		previous = m_shaders.get(*slot);
	}
	if (previous != 0)
	{
		if (previous->m_refCount > 0)
		{
			previous->m_refCount--;
		}
		if (previous->m_refCount == 0 && previous->m_deletePending)
		{
			releaseShaderResources(previous);
			m_shaders.remove(*slot);
		}
	}

	*slot = shader;
	shaderObject->m_refCount++;
}

void Context::detachShader(uint32_t program, uint32_t shader)
{
	ProgramObject *object = m_programs.get(program);
	ShaderObject *shaderObject = m_shaders.get(shader);
	if (object == 0 || shaderObject == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	uint32_t *slot = 0;
	if (object->m_vertexShader == shader)
	{
		slot = &object->m_vertexShader;
	}
	else if (object->m_fragmentShader == shader)
	{
		slot = &object->m_fragmentShader;
	}
	else
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	*slot = 0;
	if (shaderObject->m_refCount > 0)
	{
		shaderObject->m_refCount--;
	}
	if (shaderObject->m_refCount == 0 && shaderObject->m_deletePending)
	{
		releaseShaderResources(shaderObject);
		m_shaders.remove(shader);
	}
}

void Context::bindAttribLocation(uint32_t program, uint32_t index, const char *name)
{
	ProgramObject *object = m_programs.get(program);
	if (object == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (object->m_status == kProgramStatusLinked)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (name == 0 || index >= kMaxVertexAttributes)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	// Replace an existing binding with the same name, if any.
	for (uint32_t i = 0; i < object->m_attributeCount; i++)
	{
		if (strcmp(object->m_attributeBindings[i].m_name, name) == 0)
		{
			object->m_attributeBindings[i].m_index = index;
			object->m_attributeBindings[i].m_bound = 1;
			return;
		}
	}
	if (object->m_attributeCount >= kMaxProgramAttributeBindings)
	{
		setError(GL_OUT_OF_MEMORY);
		return;
	}

	ProgramAttributeBinding &binding = object->m_attributeBindings[object->m_attributeCount++];
	copyInfoLog(binding.m_name, sizeof(binding.m_name), name);
	binding.m_index = index;
	binding.m_bound = 1;
}

void Context::linkProgram(uint32_t progr)
{
	ProgramObject *program = m_programs.get(progr);
	if (program == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	// Relink: release the previous link objects but keep the attached shaders.
	releaseProgramResources(program, false);
	program->m_status = kProgramStatusFailed;
	program->m_infoLog[0] = '\0';

	ShaderObject *vertexShader = m_shaders.get(program->m_vertexShader);
	ShaderObject *fragmentShader = m_shaders.get(program->m_fragmentShader);
	if (vertexShader == 0 || fragmentShader == 0)
	{
		copyInfoLog(program->m_infoLog, sizeof(program->m_infoLog),
			"link failed: both a vertex and a fragment shader are required");
		return;
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	const bool vertexHasGxp = vertexShader->m_gxpData != 0 && vertexShader->m_gxpSize != 0;
	const bool fragmentHasGxp = fragmentShader->m_gxpData != 0 &&
		fragmentShader->m_gxpSize != 0;
	if ((vertexShader->m_source == 0 && !vertexHasGxp) ||
		(fragmentShader->m_source == 0 && !fragmentHasGxp))
#else
	if (vertexShader->m_source == 0 || fragmentShader->m_source == 0)
#endif
	{
		copyInfoLog(program->m_infoLog, sizeof(program->m_infoLog),
			"link failed: a shader has no source");
		return;
	}
	if (vertexShader->m_status == kShaderStatusFailed
		|| fragmentShader->m_status == kShaderStatusFailed)
	{
		const bool vertexFailed = vertexShader->m_status == kShaderStatusFailed;
		copyInfoLog(program->m_infoLog, sizeof(program->m_infoLog),
			vertexFailed ? "link failed: vertex shader failed to compile"
			: "link failed: fragment shader failed to compile");
		appendInfoLog(program->m_infoLog, sizeof(program->m_infoLog),
			vertexFailed ? vertexShader->m_infoLog : fragmentShader->m_infoLog);
		return;
	}

#ifdef SGXL_OPTION_VGL_COMPAT
	// Program-owned copies of any precompiled GXP blobs (vglShaderGxpBinary).
	if (vertexHasGxp)
	{
		program->m_gxpVertexData = (uint8_t *)mem::allocate(vertexShader->m_gxpSize, 8);
		if (program->m_gxpVertexData == 0)
		{
			releaseProgramResources(program, false);
			setError(GL_OUT_OF_MEMORY);
			return;
		}
		memcpy(program->m_gxpVertexData, vertexShader->m_gxpData, vertexShader->m_gxpSize);
		program->m_gxpVertexSize = vertexShader->m_gxpSize;
	}
	if (fragmentHasGxp)
	{
		program->m_gxpFragmentData = (uint8_t *)mem::allocate(fragmentShader->m_gxpSize, 8);
		if (program->m_gxpFragmentData == 0)
		{
			releaseProgramResources(program, false);
			setError(GL_OUT_OF_MEMORY);
			return;
		}
		memcpy(program->m_gxpFragmentData, fragmentShader->m_gxpData,
			fragmentShader->m_gxpSize);
		program->m_gxpFragmentSize = fragmentShader->m_gxpSize;
	}
#endif

	// Compile both stages through the pluggable shader pipeline. With no pipeline
	// installed (backend-less test runs) the program links with an empty reflection and no
	// binaries so the GL object model stays fully usable.
	uint32_t uniformLocationCursor = 0;
	if (m_shaderPipeline != 0)
	{
		ShaderObject *stages[2] = { vertexShader, fragmentShader };
		const uint32_t gpuStages[2] = { kShaderVertex, kShaderFragment };
		// Cg shaders are already complete GXPs (compiled by glCompileShader above); linking them
		// is only the GL-level VS+FS association, so each stage is requested on its own (the
		// pipeline memory cache serves the GXP). GLSL is translated as a VS+FS pair so varying
		// bindings match; the pair is requested once per output stage (the translator always
		// receives vertex first, fragment second - see ShaderPipeline::compileThroughStages).
		const bool cgLink = vertexShader->m_language == kShaderLanguageCg
			&& fragmentShader->m_language == kShaderLanguageCg;
		for (uint32_t i = 0; i < 2; i++)
		{
			ShaderCompileRequest request;
			memset(&request, 0, sizeof(request));
			request.m_structVersion = kCompiledProgramVersion;
#ifdef SGXL_OPTION_VGL_COMPAT
			const uint8_t *stageGxp = (i == 0) ? program->m_gxpVertexData
				: program->m_gxpFragmentData;
			const uint32_t stageGxpSize = (i == 0) ? program->m_gxpVertexSize
				: program->m_gxpFragmentSize;
			ProgramBinary precompiledBinary;
			memset(&precompiledBinary, 0, sizeof(precompiledBinary));
			if (stageGxp != 0 && stageGxpSize != 0)
			{
				precompiledBinary.m_format = kProgramBinaryGxp;
				precompiledBinary.m_size = stageGxpSize;
				precompiledBinary.m_data = const_cast<uint8_t *>(stageGxp);
				request.m_unitCount = 1;
				request.m_units[0].m_stage = gpuStages[i];
				request.m_units[0].m_language = kShaderLanguageCg;
				request.m_precompiledBinary = &precompiledBinary;
			}
			else
#endif
			if (cgLink)
			{
				request.m_unitCount = 1;
				request.m_units[0].m_text = stages[i]->m_source;
				request.m_units[0].m_length = stages[i]->m_length;
				request.m_units[0].m_stage = gpuStages[i];
				request.m_units[0].m_language = stages[i]->m_language;
				request.m_units[0].m_debugName = (i == 0) ? "sgxl-gl-vertex"
					: "sgxl-gl-fragment";
			}
			else
			{
				const uint32_t first = i;
				const uint32_t second = 1u - i;
				request.m_unitCount = 2;
				request.m_units[0].m_text = stages[first]->m_source;
				request.m_units[0].m_length = stages[first]->m_length;
				request.m_units[0].m_stage = gpuStages[first];
				request.m_units[0].m_language = stages[first]->m_language;
				request.m_units[0].m_debugName = (first == 0) ? "sgxl-gl-vertex"
					: "sgxl-gl-fragment";
				request.m_units[1].m_text = stages[second]->m_source;
				request.m_units[1].m_length = stages[second]->m_length;
				request.m_units[1].m_stage = gpuStages[second];
				request.m_units[1].m_language = stages[second]->m_language;
				request.m_units[1].m_debugName = (second == 0) ? "sgxl-gl-vertex"
					: "sgxl-gl-fragment";
			}
			request.m_debugName = request.m_units[0].m_debugName;
			request.m_options.m_optimizationLevel = 3;
			request.m_options.m_warningLevel = 2;
			request.m_options.m_flags = 0;

			CompiledProgram *compiled = (CompiledProgram *)mem::allocate(
				sizeof(CompiledProgram), 8);
			if (compiled == 0)
			{
				releaseProgramResources(program, false);
				setError(GL_OUT_OF_MEMORY);
				return;
			}
			memset(compiled, 0, sizeof(*compiled));
			compiled->reset();

			const ShaderResult stageResult = m_shaderPipeline->compileProgram(request,
				compiled);
			if (stageResult != kShaderResultOk
				|| diagnosticsHaveErrors(compiled->m_diagnostics))
			{
				writeDiagnostics(program->m_infoLog, sizeof(program->m_infoLog),
					compiled->m_diagnostics,
					(i == 0) ? "link failed (vertex stage): "
					: "link failed (fragment stage): ");
				m_shaderPipeline->releaseProgram(*compiled);
				mem::deallocate(compiled);
				releaseProgramResources(program, false);
				return;
			}
			if (i == 0)
			{
				program->m_vertexCompiled = compiled;
			}
			else
			{
				program->m_fragmentCompiled = compiled;
			}
		}
	}

	ProgramReflection *reflection = (ProgramReflection *)mem::allocate(
		sizeof(ProgramReflection), 8);
	if (reflection == 0)
	{
		releaseProgramResources(program, false);
		setError(GL_OUT_OF_MEMORY);
		return;
	}
	memset(reflection, 0, sizeof(*reflection));
	reflection->m_uniformBufferAlignment = 16;
	if (program->m_vertexCompiled != 0)
	{
		convertCompiledReflection(*program->m_vertexCompiled, reflection,
			&uniformLocationCursor, true);
	}
	if (program->m_fragmentCompiled != 0)
	{
		convertCompiledReflection(*program->m_fragmentCompiled, reflection,
			&uniformLocationCursor, false);
	}
	// Name the GXP UNIFORM_BUFFER block parameters (Cg BUFFER[n] / GLSL uniform blocks).
	// GXP parameters carry only buffer index and size; block/instance names come from the
	// shader source declarations (the GLSL translator rewrites blocks to BUFFER[n] in
	// declaration order, see glsl_translator.cpp handleUbos).
	{
		ParsedUniformBlockDecl parsed[8];
		memset(parsed, 0, sizeof(parsed));
		uint32_t parsedCount = 0;
		const ShaderObject *linkStages[2] = { vertexShader, fragmentShader };
		for (uint32_t stageIndex = 0; stageIndex < 2u; stageIndex++)
		{
			const ShaderObject *stage = linkStages[stageIndex];
			if (stage == 0 || stage->m_source == 0 || stage->m_length == 0 ||
				parsedCount >= 8u)
			{
				continue;
			}
			parsedCount += scanUniformBlockDeclarations(stage->m_source,
				(uint32_t)stage->m_length, parsed + parsedCount, 8u - parsedCount);
		}
		const CompiledProgram *compiledStages[2] = {
			program->m_vertexCompiled, program->m_fragmentCompiled };
		uint32_t gxpBlockOrdinal = 0;
		for (uint32_t stageIndex = 0; stageIndex < 2u; stageIndex++)
		{
			const CompiledProgram *compiled = compiledStages[stageIndex];
			if (compiled == 0)
			{
				continue;
			}
			// The GXP parameter's containerIndex is the block ordinal within the stage, while
			// the GXP secondary-DMA/constant-block buffer references carry the actual user
			// buffer index written in the Cg source (BUFFER[n]). Collect the unique non-default
			// buffer indices referenced by this stage, ascending, and assign them to the
			// stage's uniform blocks in order. This makes BUFFER[1] (VitaGL's GLSL UBO
			// translation) resolve to slot 1 instead of accidentally using the ordinal 0.
			uint32_t stageUboBuffers[16];
			uint32_t stageUboBufferCount = 0u;
			for (uint32_t r = 0; r < compiled->m_reflection.m_bufferRefCount; r++)
			{
				const ProgramBufferRef &ref = compiled->m_reflection.m_bufferRefs[r];
				if (ref.m_bufferIndex >= 14u)
				{
					continue;
				}
				bool seen = false;
				for (uint32_t u = 0; u < stageUboBufferCount; u++)
				{
					if (stageUboBuffers[u] == ref.m_bufferIndex) { seen = true; break; }
				}
				if (!seen && stageUboBufferCount < 16u)
				{
					stageUboBuffers[stageUboBufferCount++] = ref.m_bufferIndex;
				}
			}
			for (uint32_t a = 1; a < stageUboBufferCount; a++)
			{
				uint32_t value = stageUboBuffers[a];
				uint32_t b = a;
				while (b > 0 && stageUboBuffers[b - 1] > value)
				{
					stageUboBuffers[b] = stageUboBuffers[b - 1];
					b--;
				}
				stageUboBuffers[b] = value;
			}
			uint32_t stageBlockOrdinal = 0u;
			for (uint32_t p = 0; p < compiled->m_reflection.m_parameterCount; p++)
			{
				const ProgramParameter &parameter = compiled->m_reflection.m_parameters[p];
				if (parameter.m_category != kProgramParameterUniformBuffer)
				{
					continue;
				}
				const uint32_t bufferIndex = parameter.m_containerIndex;
				const uint32_t effectiveBufferIndex = stageBlockOrdinal < stageUboBufferCount
					? stageUboBuffers[stageBlockOrdinal] : bufferIndex;
				stageBlockOrdinal++;
				const ParsedUniformBlockDecl *decl = 0;
				for (uint32_t d = 0; d < parsedCount; d++)
				{
					if (parsed[d].m_bufferIndex == bufferIndex)
					{
						decl = &parsed[d];
						break;
					}
				}
				if (decl == 0 && gxpBlockOrdinal < parsedCount)
				{
					decl = &parsed[gxpBlockOrdinal];
				}
				gxpBlockOrdinal++;
				bool duplicate = false;
				for (uint32_t b = 0; b < reflection->m_uniformBlockCount; b++)
				{
					if (reflection->m_uniformBlocks[b].m_bufferIndex == effectiveBufferIndex)
					{
						duplicate = true;
						break;
					}
				}
				if (duplicate || reflection->m_uniformBlockCount >= kMaxReflectedUniformBlocks)
				{
					continue;
				}
				ReflectedUniformBlock &block =
					reflection->m_uniformBlocks[reflection->m_uniformBlockCount++];
				memset(&block, 0, sizeof(block));
				block.m_bufferIndex = effectiveBufferIndex;
				block.m_sizeBytes = parameter.m_arraySize;
				if (decl != 0)
				{
					memcpy(block.m_blockName, decl->m_blockName, sizeof(block.m_blockName));
					memcpy(block.m_name, decl->m_instanceName, sizeof(block.m_name));
				}
				else
				{
					snprintf(block.m_blockName, sizeof(block.m_blockName),
						"UniformBlock%u", (unsigned)bufferIndex);
					snprintf(block.m_name, sizeof(block.m_name), "%s", block.m_blockName);
				}
				SGXL_LOG_INFO("sgxl: uniform block[%u] name='%s' block='%s' bufferIndex=%u "
					"size=%u", (unsigned)(reflection->m_uniformBlockCount - 1u),
					block.m_name, block.m_blockName, (unsigned)block.m_bufferIndex,
					(unsigned)block.m_sizeBytes);
			}
		}
	}
	// glBindAttribLocation: resolve the GL attribute locations exposed by reflection before
	// the program goes live. Reflected attribute ORDER stays the compiler's order (that drives
	// the hardware input-register layout), while m_location is the GL array index the app
	// uses. Bound indices are honoured; unbound attributes take the lowest unused indices.
	{
		bool locationUsed[kMaxVertexAttributes];
		memset(locationUsed, 0, sizeof(locationUsed));
		bool locationBound[kMaxReflectedAttributes];
		memset(locationBound, 0, sizeof(locationBound));
		bool locationError = false;
		for (uint32_t attributeIndex = 0; attributeIndex < reflection->m_attributeCount;
			attributeIndex++)
		{
			ReflectedAttribute &attribute = reflection->m_attributes[attributeIndex];
			for (uint32_t bindingIndex = 0; bindingIndex < program->m_attributeCount;
				bindingIndex++)
			{
				const ProgramAttributeBinding &binding = program->m_attributeBindings[bindingIndex];
				if (binding.m_bound == 0u || strcmp(binding.m_name, attribute.m_name) != 0)
				{
					continue;
				}
				if (binding.m_index >= kMaxVertexAttributes ||
					locationUsed[binding.m_index])
				{
					locationError = true;
					break;
				}
				attribute.m_location = binding.m_index;
				locationBound[attributeIndex] = true;
				locationUsed[binding.m_index] = true;
				break;
			}
			if (locationError)
			{
				break;
			}
		}
		if (!locationError)
		{
			for (uint32_t attributeIndex = 0; attributeIndex < reflection->m_attributeCount;
				attributeIndex++)
			{
				if (locationBound[attributeIndex])
				{
					continue;
				}
				uint32_t freeLocation = 0u;
				while (freeLocation < kMaxVertexAttributes && locationUsed[freeLocation])
				{
					freeLocation++;
				}
				if (freeLocation >= kMaxVertexAttributes)
				{
					locationError = true;
					break;
				}
				reflection->m_attributes[attributeIndex].m_location = freeLocation;
				locationUsed[freeLocation] = true;
			}
		}
		if (locationError)
		{
			copyInfoLog(program->m_infoLog, sizeof(program->m_infoLog),
				"link failed: attribute location binding conflict or too many attributes");
			mem::deallocate(reflection);
			releaseProgramResources(program, false);
			return;
		}
	}
	program->m_reflection = reflection;
#ifdef SGXL_OPTION_GLSL_TEXTURE_SIZE
	// Map each reflected sampler uniform to its translator-injected textureSize uniform
	// (same generated name, same stage). The hidden uniform is a float2 data uniform; its
	// offset is filled per draw from the bound texture dimensions.
	program->m_sizedSamplerCount = 0u;
	for (uint32_t uniformIndex = 0; uniformIndex < reflection->m_uniformCount; uniformIndex++)
	{
		const ReflectedUniform &logUniform = reflection->m_uniforms[uniformIndex];
		SGXL_LOG_DEBUG("sgxl: textureSize scan uniform[%u] '%s' sampler=%u stage=%u size=%u",
			(unsigned)uniformIndex, logUniform.m_name, (unsigned)logUniform.m_isSampler,
			(unsigned)logUniform.m_stage, (unsigned)logUniform.m_size);
	}
	for (uint32_t uniformIndex = 0; uniformIndex < reflection->m_uniformCount; uniformIndex++)
	{
		const ReflectedUniform &samplerUniform = reflection->m_uniforms[uniformIndex];
		if (samplerUniform.m_isSampler == 0u)
		{
			continue;
		}
		char hiddenName[64];
		sgxl::shader::makeTextureSizeUniformName(samplerUniform.m_name, hiddenName,
			sizeof(hiddenName));
		bool matched = false;
		for (uint32_t dataIndex = 0; dataIndex < reflection->m_uniformCount; dataIndex++)
		{
			const ReflectedUniform &dataUniform = reflection->m_uniforms[dataIndex];
			if (dataUniform.m_isSampler != 0u || dataUniform.m_stage != samplerUniform.m_stage
				|| dataUniform.m_size < 8u || strcmp(dataUniform.m_name, hiddenName) != 0)
			{
				continue;
			}
			if (program->m_sizedSamplerCount < 16u)
			{
				ProgramSizedSamplerBinding &binding =
					program->m_sizedSamplers[program->m_sizedSamplerCount++];
				binding.m_uniformOffset = (int32_t)dataUniform.m_offset;
				binding.m_samplerTextureIndex = (int32_t)samplerUniform.m_samplerTextureIndex;
				binding.m_stage = samplerUniform.m_stage;
			}
			matched = true;
			break;
		}
		SGXL_LOG_DEBUG("sgxl: textureSize sampler '%s' stage=%u hidden='%s' -> %s",
			samplerUniform.m_name, (unsigned)samplerUniform.m_stage, hiddenName,
			matched ? "mapped" : "no hidden uniform");
	}
	// textureSize() on a sampler that is otherwise unused: Cg removes the sampler uniform
	// from the GXP. GL semantics give such a sampler the default value 0 (texture unit 0), so
	// bind any unmatched hidden size uniform to unit 0.
	for (uint32_t dataIndex = 0; dataIndex < reflection->m_uniformCount; dataIndex++)
	{
		const ReflectedUniform &dataUniform = reflection->m_uniforms[dataIndex];
		if (dataUniform.m_isSampler != 0u || dataUniform.m_size < 8u ||
			strncmp(dataUniform.m_name, "vgl_ts_", 7u) != 0)
		{
			continue;
		}
		bool alreadyBound = false;
		for (uint32_t b = 0; b < program->m_sizedSamplerCount; b++)
		{
			if (program->m_sizedSamplers[b].m_uniformOffset == (int32_t)dataUniform.m_offset
				&& program->m_sizedSamplers[b].m_stage == dataUniform.m_stage)
			{
				alreadyBound = true;
				break;
			}
		}
		if (!alreadyBound && program->m_sizedSamplerCount < 16u)
		{
			ProgramSizedSamplerBinding &binding =
				program->m_sizedSamplers[program->m_sizedSamplerCount++];
			binding.m_uniformOffset = (int32_t)dataUniform.m_offset;
			binding.m_samplerTextureIndex = 0;
			binding.m_stage = dataUniform.m_stage;
		}
	}
#endif
	for (uint32_t samplerUnit = 0; samplerUnit < 16u; samplerUnit++)
	{
		program->m_samplerUnitOverride[samplerUnit] = -1;
		program->m_vertexSamplerUnitOverride[samplerUnit] = -1;
	}
	program->m_fragCoordFlipOffset = -1;
	for (uint32_t uniformIndex = 0; uniformIndex < reflection->m_uniformCount; uniformIndex++)
	{
		const ReflectedUniform &uniform = reflection->m_uniforms[uniformIndex];
		if (uniform.m_isSampler == 0u && strcmp(uniform.m_name, "vgl_FragCoordFlip") == 0 &&
			uniform.m_size >= 8u)
		{
			program->m_fragCoordFlipOffset = (int32_t)uniform.m_offset;
			break;
		}
	}
	// Ensure the CPU default-UBO shadow exists even when the GXP metadata reports no
	// default uniform buffer or the backend is NullBackend: GL error semantics must not
	// depend on backend availability, and glUniform* must update CPU state so a later
	// real backend install only needs one upload.
	finalizeUniformLayout(reflection);

	if (reflection->m_defaultUniformBufferSize != 0)
	{
		program->m_uniformData = (uint8_t *)mem::allocate(
			reflection->m_defaultUniformBufferSize, 4);
		if (program->m_uniformData == 0)
		{
			releaseProgramResources(program, false);
			setError(GL_OUT_OF_MEMORY);
			return;
		}
		memset(program->m_uniformData, 0, reflection->m_defaultUniformBufferSize);
		program->m_uniformDataSize = reflection->m_defaultUniformBufferSize;
		// GL default uniform values are zero. Mark the freshly linked program's default
		// uniform block dirty so the first draw uploads it to the backend even when the app
		// never calls glUniform*; otherwise the shader's uniform DMA block is never staged
		// and a shader that reads a uniform faults the GPU.
		program->m_uniformsDirty = 1;
	}
	program->m_status = kProgramStatusLinked;
	program->m_validateStatus = 1;

	if (m_backend != 0)
	{
		ProgramDesc desc;
		memset(&desc, 0, sizeof(desc));
		if (program->m_vertexCompiled != 0)
		{
			desc.m_vertexBinary = program->m_vertexCompiled->m_binary.m_data;
			desc.m_vertexBinarySize = program->m_vertexCompiled->m_binary.m_size;
		}
		if (program->m_fragmentCompiled != 0)
		{
			desc.m_fragmentBinary = program->m_fragmentCompiled->m_binary.m_data;
			desc.m_fragmentBinarySize = program->m_fragmentCompiled->m_binary.m_size;
		}
		desc.m_debugName = "sgxl-gl-program";
		desc.m_fragmentUniformOffset = program->m_reflection != 0
			? program->m_reflection->m_vertexUniformBufferSize : 0u;
		program->m_backendHandle = m_backend->createProgram(desc);
	}
	// gl_PointCoord support: remember that this program samples the hardware point-sprite
	// coordinate so point draws enable the ISP sprite object type.
	program->m_usesPointCoord = 0;
	{
		ShaderObject *fragmentObject = m_shaders.get(program->m_fragmentShader);
		if (fragmentObject != 0 && fragmentObject->m_source != 0 &&
			strstr(fragmentObject->m_source, "gl_PointCoord") != 0)
		{
			program->m_usesPointCoord = 1;
		}
	}
}

void Context::useProgram(uint32_t progr)
{
	if (progr == 0)
	{
		m_currentProgram = 0;
		m_vertexAttributesDirty = 1;
		return;
	}

	ProgramObject *program = m_programs.get(progr);
	if (program == 0 || program->m_status != kProgramStatusLinked)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	m_currentProgram = progr;
	m_vertexAttributesDirty = 1;
}

void Context::validateProgram(uint32_t progr)
{
	ProgramObject *program = m_programs.get(progr);
	if (program == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	program->m_validateStatus = program->m_status == kProgramStatusLinked ? 1u : 0u;
}

bool Context::getProgramParameter(uint32_t program, uint32_t pname, int32_t *value) const
{
	if (value == 0)
	{
		return false;
	}

	const ProgramObject *object = m_programs.get(program);
	if (object == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return false;
	}

	switch (pname)
	{
	case GL_LINK_STATUS:
		*value = object->m_status == kProgramStatusLinked ? 1 : 0;
		return true;
	case GL_VALIDATE_STATUS:
		*value = (int32_t)object->m_validateStatus;
		return true;
	case GL_INFO_LOG_LENGTH:
		*value = (int32_t)strlen(object->m_infoLog) + 1;
		return true;
	case GL_ACTIVE_UNIFORMS:
		*value = object->m_reflection != 0 ? (int32_t)object->m_reflection->m_uniformCount : 0;
		return true;
	case GL_ACTIVE_UNIFORM_MAX_LENGTH:
	{
		int32_t maxLength = 0;
		if (object->m_reflection != 0)
		{
			for (uint32_t i = 0; i < object->m_reflection->m_uniformCount; i++)
			{
				const int32_t length = (int32_t)strlen(object->m_reflection->m_uniforms[i].m_name) + 1;
				maxLength = length > maxLength ? length : maxLength;
			}
		}
		*value = maxLength;
		return true;
	}
	case GL_ACTIVE_ATTRIBUTES:
		*value = object->m_reflection != 0 ? (int32_t)object->m_reflection->m_attributeCount : 0;
		return true;
	case GL_ACTIVE_ATTRIBUTE_MAX_LENGTH:
	{
		int32_t maxLength = 0;
		if (object->m_reflection != 0)
		{
			for (uint32_t i = 0; i < object->m_reflection->m_attributeCount; i++)
			{
				const int32_t length = (int32_t)strlen(object->m_reflection->m_attributes[i].m_name) + 1;
				maxLength = length > maxLength ? length : maxLength;
			}
		}
		*value = maxLength;
		return true;
	}
	case GL_ATTACHED_SHADERS:
		*value = (object->m_vertexShader != 0 ? 1 : 0) + (object->m_fragmentShader != 0 ? 1 : 0);
		return true;
	case GL_PROGRAM_BINARY_LENGTH:
	{
		// Source-based portable program binary: 16-byte header + both NUL-terminated sources
		// (same layout as glGetProgramBinary in gl_impl.cpp). Unlinked programs have length 0.
		bool linked = false;
		const char *vertexSource = 0;
		const char *fragmentSource = 0;
		if (const_cast<Context *>(this)->getProgramBinarySources(program, &linked,
			&vertexSource, &fragmentSource) &&
			linked && vertexSource != 0 && fragmentSource != 0)
		{
			*value = (int32_t)(16u + strlen(vertexSource) + 1u +
				strlen(fragmentSource) + 1u);
		}
		else
		{
			*value = 0;
		}
		return true;
	}
	case GL_DELETE_STATUS:
		*value = 0;
		return true;
	default:
		const_cast<Context *>(this)->setError(GL_INVALID_ENUM);
		return false;
	}
}

void Context::getProgramInfoLog(uint32_t program, int32_t maxLength, int32_t *length,
	char *infoLog) const
{
	const ProgramObject *object = m_programs.get(program);
	if (object == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return;
	}

	if (infoLog != 0 && maxLength > 0)
	{
		const uint32_t logLength = (uint32_t)strlen(object->m_infoLog);
		uint32_t copied = logLength + 1;
		if (copied > (uint32_t)maxLength)
		{
			copied = (uint32_t)maxLength;
		}
		memcpy(infoLog, object->m_infoLog, copied - 1);
		infoLog[copied - 1] = '\0';
		if (length != 0)
		{
			*length = (int32_t)copied;
		}
	}
	else if (length != 0)
	{
		*length = 0;
	}
}

void Context::getAttachedShaders(uint32_t program, int32_t maxCount, int32_t *count,
	uint32_t *shaders) const
{
	const ProgramObject *object = m_programs.get(program);
	if (object == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return;
	}

	int32_t written = 0;
	if (shaders != 0 && maxCount > 0)
	{
		if (object->m_vertexShader != 0)
		{
			shaders[written++] = object->m_vertexShader;
		}
		if (written < maxCount && object->m_fragmentShader != 0)
		{
			shaders[written++] = object->m_fragmentShader;
		}
	}
	if (count != 0)
	{
		*count = written;
	}
}

int32_t Context::getUniformLocation(uint32_t program, const char *name) const
{
	const ProgramObject *object = m_programs.get(program);
	if (object == 0 || name == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return -1;
	}
	const ProgramReflection *reflection = object->m_reflection;
	if (reflection == 0 || object->m_status != kProgramStatusLinked)
	{
		return -1;
	}

	// Accept the "[index]" form of array uniform names (GL allows "u" and "u[0]").
	char baseName[64];
	copyInfoLog(baseName, sizeof(baseName), name);
	uint32_t arrayIndex = 0;
	char *bracket = strchr(baseName, '[');
	if (bracket != 0)
	{
		*bracket = '\0';
		arrayIndex = (uint32_t)atoi(bracket + 1);
	}

	for (uint32_t i = 0; i < reflection->m_uniformCount; i++)
	{
		const ReflectedUniform &uniform = reflection->m_uniforms[i];
		if (strcmp(uniform.m_name, baseName) != 0)
		{
			continue;
		}
		if (uniform.m_location < 0)
		{
			return -1;
		}
		if (arrayIndex >= uniform.m_arraySize)
		{
			return -1;
		}
		return uniform.m_location + (int32_t)arrayIndex;
	}
	return -1;
}

int32_t Context::getAttribLocation(uint32_t program, const char *name) const
{
	const ProgramObject *object = m_programs.get(program);
	if (object == 0 || name == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return -1;
	}

	if (object->m_reflection != 0)
	{
		for (uint32_t i = 0; i < object->m_reflection->m_attributeCount; i++)
		{
			if (strcmp(object->m_reflection->m_attributes[i].m_name, name) == 0)
			{
				return (int32_t)object->m_reflection->m_attributes[i].m_location;
			}
		}
	}

	for (uint32_t i = 0; i < object->m_attributeCount; i++)
	{
		if (strcmp(object->m_attributeBindings[i].m_name, name) == 0)
		{
			return (int32_t)object->m_attributeBindings[i].m_index;
		}
	}

	// Fallback for the stub pipeline: progressive attribute bindings (VitaGL assigned
	// the same way), so a shader that does not query/declare explicit locations still
	// gets a usable mapping.
	for (uint32_t i = 0; i < object->m_attributeCount; i++)
	{
		if (object->m_attributeBindings[i].m_name[0] == '\0')
		{
			return -1;
		}
	}
	return -1;
}

uint32_t Context::getUniformBlockIndex(uint32_t program, const char *name) const
{
	const ProgramObject *object = m_programs.get(program);
	if (object == 0 || object->m_status != kProgramStatusLinked ||
		object->m_reflection == 0 || name == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return GL_INVALID_INDEX;
	}
	const ProgramReflection *reflection = object->m_reflection;
	for (uint32_t i = 0; i < reflection->m_uniformBlockCount; i++)
	{
		const ReflectedUniformBlock &block = reflection->m_uniformBlocks[i];
		if (strcmp(block.m_name, name) == 0 || strcmp(block.m_blockName, name) == 0)
		{
			return i;
		}
	}
	return GL_INVALID_INDEX;
}

void Context::uniformBlockBinding(uint32_t program, uint32_t blockIndex, uint32_t binding)
{
	ProgramObject *object = m_programs.get(program);
	if (object == 0 || object->m_status != kProgramStatusLinked ||
		object->m_reflection == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (blockIndex >= object->m_reflection->m_uniformBlockCount || binding >= 16u)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	object->m_uniformBlockBindings[blockIndex] = binding;
}

void Context::bindBufferBase(uint32_t target, uint32_t index, uint32_t buffer)
{
	if (target != GL_UNIFORM_BUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (index >= 16u)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (buffer != 0 && m_buffers.get(buffer) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	UniformBufferBinding &binding = m_uniformBufferBindings[index];
	binding.m_buffer = buffer;
	binding.m_offset = 0u;
	binding.m_size = 0u;
}

void Context::bindBufferRange(uint32_t target, uint32_t index, uint32_t buffer,
	intptr_t offset, intptr_t size)
{
	if (target != GL_UNIFORM_BUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (index >= 16u)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (buffer == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	BufferObject *object = m_buffers.get(buffer);
	if (object == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (offset < 0 || size <= 0 || (uint64_t)offset + (uint64_t)size > object->m_size ||
		((uint64_t)offset & 3u) != 0u || ((uint64_t)size & 3u) != 0u)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	UniformBufferBinding &binding = m_uniformBufferBindings[index];
	binding.m_buffer = buffer;
	binding.m_offset = (uint32_t)offset;
	binding.m_size = (uint32_t)size;
}

ReflectedUniform *Context::findUniformSlot(ProgramObject *program, int32_t location)
{
	if (program == 0 || program->m_reflection == 0 || location < 0)
	{
		return 0;
	}
	ProgramReflection *reflection = program->m_reflection;
	for (uint32_t i = 0; i < reflection->m_uniformCount; i++)
	{
		ReflectedUniform &uniform = reflection->m_uniforms[i];
		const int32_t first = uniform.m_location;
		const int32_t last = uniform.m_location + (int32_t)uniform.m_arraySize - 1;
		if (location >= first && location <= last)
		{
			return &uniform;
		}
	}
	return 0;
}

const ReflectedUniform *Context::findUniformSlot(const ProgramObject *program,
	int32_t location) const
{
	return const_cast<Context *>(this)->findUniformSlot(
		const_cast<ProgramObject *>(program), location);
}

void Context::setUniformFloat(int32_t location, uint32_t glType, uint32_t componentCount,
	uint32_t count, const float *values)
{
	ProgramObject *program = getCurrentProgramObject();
	if (program == 0 || program->m_status != kProgramStatusLinked)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (values == 0 || componentCount == 0 || count == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	const UniformApplyResult result = applyUniformFloat(program, location, glType,
		componentCount, count, values);
	if (result == kUniformApplyInvalid)
	{
		setError(GL_INVALID_OPERATION);
	}
}

void Context::setUniformInt(int32_t location, uint32_t glType, uint32_t componentCount,
	uint32_t count, const int32_t *values)
{
	ProgramObject *program = getCurrentProgramObject();
	if (program == 0 || program->m_status != kProgramStatusLinked)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (values == 0 || componentCount == 0 || count == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	const UniformApplyResult result = applyUniformInt(program, location, glType,
		componentCount, count, values);
	if (result == kUniformApplyInvalid)
	{
		setError(GL_INVALID_OPERATION);
	}
}

void Context::setUniformMatrix(int32_t location, uint32_t glType, uint32_t dimension,
	uint32_t count, const float *values, uint8_t transpose)
{
	ProgramObject *program = getCurrentProgramObject();
	if (program == 0 || program->m_status != kProgramStatusLinked)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (values == 0 || dimension < 2 || dimension > 4 || count == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (transpose > 1)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	const UniformApplyResult result = applyUniformMatrix(program, location, glType,
		dimension, count, values, transpose);
	if (result == kUniformApplyInvalid)
	{
		setError(GL_INVALID_OPERATION);
	}
}

// ---------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------

void Context::genTextures(int32_t count, uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t name = m_textures.create();
		if (name == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			names[i] = 0;
			continue;
		}
		TextureObject *texture = m_textures.get(name);
		texture->m_target = GL_TEXTURE_2D;
		texture->m_minFilter = GL_NEAREST_MIPMAP_LINEAR;
		texture->m_magFilter = GL_LINEAR;
		texture->m_wrapS = GL_REPEAT;
		texture->m_wrapT = GL_REPEAT;
#ifdef SGXL_OPTION_UNPURE_TEXTURES
		texture->m_mipStart = -1;
#endif
		names[i] = name;
	}
}

void Context::createTextures(int32_t count, uint32_t *names)
{
	genTextures(count, names);
}

bool Context::isTextureTarget(uint32_t target) const
{
	return target == GL_TEXTURE_2D || target == GL_TEXTURE_1D
		|| target == GL_TEXTURE_CUBE_MAP
		|| (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z);
}

TextureObject *Context::boundTextureForTarget(uint32_t target)
{
	if (target == GL_TEXTURE_CUBE_MAP
		|| (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z))
	{
		return getTextureObject(m_boundCubeTextures[m_activeTextureUnit]);
	}
	return getTextureObject(m_boundTextures[m_activeTextureUnit]);
}

void Context::bindTexture(uint32_t target, uint32_t texture)
{
	if (target != GL_TEXTURE_2D && target != GL_TEXTURE_1D
		&& target != GL_TEXTURE_CUBE_MAP)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (texture != 0 && m_textures.get(texture) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	if (target == GL_TEXTURE_CUBE_MAP)
	{
		m_boundCubeTextures[m_activeTextureUnit] = texture;
	}
	else
	{
		m_boundTextures[m_activeTextureUnit] = texture;
	}
	m_textureBindingDirtyMask |= 1u << m_activeTextureUnit;
}

void Context::deleteTextures(int32_t count, const uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t name = names[i];
		TextureObject *texture = m_textures.get(name);
		if (texture == 0)
		{
			continue;
		}
#ifdef SGXL_OPTION_VGL_COMPAT
		clearDepthAliasState(texture);
#endif
		if (texture->m_backendHandle != 0 && m_backend != 0)
		{
			m_backend->destroyTexture(texture->m_backendHandle);
		}

		for (uint32_t unit = 0; unit < kMaxTextureUnits; unit++)
		{
			if (m_boundTextures[unit] == name)
			{
				m_boundTextures[unit] = 0;
				m_textureBindingDirtyMask |= 1u << unit;
			}
			if (m_boundCubeTextures[unit] == name)
			{
				m_boundCubeTextures[unit] = 0;
				m_textureBindingDirtyMask |= 1u << unit;
			}
		}
		m_textures.remove(name);
	}
}

void Context::activeTexture(uint32_t unit)
{
	if (unit < GL_TEXTURE0 || unit >= GL_TEXTURE0 + kMaxTextureUnits)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	m_activeTextureUnit = unit - GL_TEXTURE0;
}

void Context::ensureTextureBackend(TextureObject *texture, int32_t level)
{
	if (m_backend == 0 || texture == 0)
	{
		return;
	}
	(void)level;
	if (texture->m_backendHandle != 0)
	{
		return;
	}

	TextureDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_target = texture->m_target == GL_TEXTURE_CUBE_MAP ? GL_TEXTURE_CUBE_MAP
		: GL_TEXTURE_2D;
	desc.m_format = texture->m_format;
	desc.m_internalFormat = texture->m_internalFormat;
	desc.m_type = texture->m_type;
	desc.m_width = texture->m_width;
	desc.m_height = texture->m_height;
	desc.m_levels = texture->m_levels;
	texture->m_backendHandle = m_backend->createTexture(desc);
}

namespace {

uint32_t unpackFormatComponents(uint32_t format)
{
	switch (format)
	{
	case GL_RGBA:
	case GL_BGRA:
		return 4u;
	case GL_RGB:
		return 3u;
	case GL_LUMINANCE_ALPHA:
	case GL_RG:
	case GL_RG8:
		return 2u;
	case GL_LUMINANCE:
	case GL_ALPHA:
	case GL_RED:
	case GL_R8:
		return 1u;
	case GL_BGR:
		return 3u;
	default:
		return 4u;
	}
}

uint32_t unpackTypeSize(uint32_t type)
{
	switch (type)
	{
	case GL_UNSIGNED_BYTE:
	case GL_BYTE:
		return 1u;
	case GL_UNSIGNED_SHORT:
	case GL_SHORT:
		return 2u;
	case GL_FLOAT:
	case GL_UNSIGNED_INT:
	case GL_INT:
	case GL_FIXED:
		return 4u;
	default:
		return 1u;
	}
}

} // namespace

bool Context::resolveUnpackBufferData(const void *data, int32_t width, int32_t height,
	uint32_t format, uint32_t type, const void **outData)
{
	*outData = data;
	// GL_PIXEL_UNPACK_BUFFER: with a Pixel Unpack Buffer bound, the data pointer is
	// a byte offset into that buffer instead of a client address.
	const uint32_t unpackBufferName = getBoundBufferName(GL_PIXEL_UNPACK_BUFFER);
	if (unpackBufferName == 0)
	{
		return true;
	}
	BufferObject *buffer = m_buffers.get(unpackBufferName);
	if (buffer == 0)
	{
		setError(GL_INVALID_OPERATION);
		return false;
	}
	if (width <= 0 || height <= 0)
	{
		*outData = 0;
		return true;
	}
	const PixelStoreState &pixelStore = m_state.getPixelStore();
	const uint32_t components = unpackFormatComponents(format);
	const uint32_t typeSize = unpackTypeSize(type);
	const uint64_t pixelBytes = (uint64_t)components * typeSize;
	const uint32_t rowPixels = pixelStore.m_unpackRowLength > 0
		? (uint32_t)pixelStore.m_unpackRowLength : (uint32_t)width;
	uint32_t alignment = (uint32_t)(pixelStore.m_unpackAlignment <= 0
		? 1 : pixelStore.m_unpackAlignment);
	uint64_t rowBytes = (uint64_t)rowPixels * pixelBytes;
	rowBytes = (rowBytes + (alignment - 1u)) & ~(uint64_t)(alignment - 1u);
	const uint64_t offset = (uint64_t)(uintptr_t)data;
	const uint64_t required = offset + (uint64_t)(height - 1) * rowBytes +
		(uint64_t)width * pixelBytes;
	if (buffer->m_shadow == 0 || required > (uint64_t)buffer->m_size)
	{
		setError(GL_INVALID_OPERATION);
		return false;
	}
	*outData = buffer->m_shadow + offset;
	return true;
}

bool Context::getProgramBinarySources(uint32_t programName, bool *outLinked,
	const char **outVertexSource, const char **outFragmentSource)
{
	if (outLinked != 0) { *outLinked = false; }
	if (outVertexSource != 0) { *outVertexSource = 0; }
	if (outFragmentSource != 0) { *outFragmentSource = 0; }
	ProgramObject *program = getProgramObject(programName);
	if (program == 0)
	{
		return false;
	}
	const bool linked = program->m_status == kProgramStatusLinked;
	if (outLinked != 0) { *outLinked = linked; }
	const ShaderObject *vertexShader = getShaderObject(program->m_vertexShader);
	const ShaderObject *fragmentShader = getShaderObject(program->m_fragmentShader);
	if (vertexShader != 0 && outVertexSource != 0) { *outVertexSource = vertexShader->m_source; }
	if (fragmentShader != 0 && outFragmentSource != 0)
	{
		*outFragmentSource = fragmentShader->m_source;
	}
	return program->m_vertexShader != 0 && program->m_fragmentShader != 0;
}

void Context::texImage2D(uint32_t target, int32_t level, int32_t internalFormat,
	int32_t width, int32_t height, int32_t border, uint32_t format, uint32_t type,
	const void *data)
{
	if (!isTextureTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (level < 0 || width < 0 || height < 0 || border != 0
		|| (width > 4096) || (height > 4096))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (!isTextureFormat(format) || !isTextureDataType(type))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	// GL_RED/GL_R8 use native U8_R and GL_RG/GL_RG8 are A8B8G8R8-backed (see
	// texture_desc.cpp). Accept the matching GL_RED/GL_RG UNSIGNED_BYTE 2D uploads and reject
	// mismatched internal-format/format/type combinations instead of silently falling back to
	// another storage layout.
	const bool redInternal = isRedInternalFormat((uint32_t)internalFormat);
	const bool rgInternal = isRgInternalFormat((uint32_t)internalFormat);
	if (redInternal)
	{
		const bool depthF32m = (uint32_t)internalFormat == kg_glDepthAliasF32m;
		const bool uploadOk = depthF32m
			? (format == GL_RED && type == GL_FLOAT)
			: (isRedUploadFormat(format) && type == GL_UNSIGNED_BYTE);
		if (!uploadOk || target != GL_TEXTURE_2D)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
	}
	else if (rgInternal)
	{
		if (!isRgUploadFormat(format) || type != GL_UNSIGNED_BYTE ||
			target != GL_TEXTURE_2D)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
	}
	else if (isRedUploadFormat(format) || isRgUploadFormat(format))
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (format == GL_BGR && type != GL_UNSIGNED_BYTE)
	{
		// GL_BGR is an 8-bit packed RGB upload format (expanded into A8B8G8R8 on upload);
		// no float/packed type path exists, so reject it instead of silently failing later.
		setError(GL_INVALID_OPERATION);
		return;
	}
	const bool yuvFormat = internalFormat >= SGXL_YUV420P_NV12_BT601 &&
		internalFormat <= SGXL_YVU420P_BT709;
	if (yuvFormat && (target != GL_TEXTURE_2D || level != 0 || width <= 0 || height <= 0 ||
		(width & 1) != 0 || (height & 1) != 0 || data == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	// NOTE: libgxm's sceGxmTextureInitLinear rejects a single-level YUV420P3 width that is
	// not a multiple of 16, but VitaGL bypasses that software check by writing the texture
	// control words directly, and the official immediate_mode_texture_yuv sample uses a
	// 594x418 planar YUV texture. sgxl likewise writes the hardware descriptor directly and
	// uploads into power-of-two planes with 8-aligned rows, so accept any even dimensions.
	(void)internalFormat;

	const uint32_t textureName = (target == GL_TEXTURE_CUBE_MAP
		|| (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z))
		? m_boundCubeTextures[m_activeTextureUnit] : m_boundTextures[m_activeTextureUnit];
	TextureObject *texture = getTextureObject(textureName);
	if (texture == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
#ifdef SGXL_OPTION_UNPURE_TEXTURES
	// UNPURE_TEXTURES: the first uploaded level establishes the effective base level; later
	// upload levels are shifted so that base becomes 0 (VitaGL mip_start semantics).
	if (texture->m_mipStart < 0)
	{
		texture->m_mipStart = level;
	}
	const int32_t effectiveLevel = level - texture->m_mipStart;
	if (effectiveLevel < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
#else
	const int32_t effectiveLevel = level;
#endif
#ifdef SGXL_OPTION_VGL_COMPAT
	// Re-defining the texture data ends any vglTexImageDepthBuffer alias: the app is
	// supplying its own image from here on.
	clearDepthAliasState(texture);
#endif

	if (yuvFormat)
	{
		if (texture->m_backendHandle != 0 &&
			(texture->m_target != GL_TEXTURE_2D ||
			 texture->m_width != (uint32_t)width ||
			 texture->m_height != (uint32_t)height ||
			 texture->m_internalFormat != (uint32_t)internalFormat))
		{
			m_backend->destroyTexture(texture->m_backendHandle);
			texture->m_backendHandle = 0;
		}
		texture->m_target = GL_TEXTURE_2D;
		texture->m_width = (uint32_t)width;
		texture->m_height = (uint32_t)height;
		texture->m_internalFormat = (uint32_t)internalFormat;
		texture->m_format = format;
		texture->m_type = type;
		texture->m_levels = 1u;
		texture->m_useMips = 0u;
		ensureTextureBackend(texture, 0);
		if (texture->m_backendHandle == 0 || m_backend == 0)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
		TextureUploadDesc upload;
		memset(&upload, 0, sizeof(upload));
		upload.m_level = 0u;
		upload.m_imageSize = yuv420TextureBytes((uint32_t)width, (uint32_t)height);
		upload.m_width = (uint32_t)width;
		upload.m_height = (uint32_t)height;
		upload.m_format = (uint32_t)internalFormat;
		upload.m_type = GL_UNSIGNED_BYTE;
		upload.m_data = data;
		m_backend->updateTexture(texture->m_backendHandle, upload);
		return;
	}

	// GL_COLOR_INDEX8_EXT (GL_EXT_paletted_texture): 8-bit index data sampling the global
	// colour table (glColorTable). Mapped to the native P8 hardware format.
	if (internalFormat == GL_COLOR_INDEX8_EXT)
	{
		if (target != GL_TEXTURE_2D || effectiveLevel < 0 || width <= 0 || height <= 0 ||
			data == 0 || m_colorTableCount == 0u)
		{
			setError(GL_INVALID_VALUE);
			return;
		}
		if (effectiveLevel == 0)
		{
			if (texture->m_backendHandle != 0 &&
				(texture->m_target != GL_TEXTURE_2D ||
				 texture->m_width != (uint32_t)width ||
				 texture->m_height != (uint32_t)height ||
				 texture->m_internalFormat != GL_PALETTE8_RGBA8_OES))
			{
				m_backend->destroyTexture(texture->m_backendHandle);
				texture->m_backendHandle = 0;
			}
			texture->m_target = GL_TEXTURE_2D;
			texture->m_width = (uint32_t)width;
			texture->m_height = (uint32_t)height;
			texture->m_internalFormat = GL_PALETTE8_RGBA8_OES; // hardware P8
			texture->m_format = GL_PALETTE8_RGBA8_OES;
			texture->m_type = GL_UNSIGNED_BYTE;
			texture->m_levels = 1u;
			texture->m_useMips = 0u;
			ensureTextureBackend(texture, 0);
		}
		if (texture->m_backendHandle == 0 || m_backend == 0)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
		m_backend->updateTexturePalette(texture->m_backendHandle, m_colorTableWords,
			m_colorTableCount);
		TextureUploadDesc upload;
		memset(&upload, 0, sizeof(upload));
		upload.m_level = (uint32_t)effectiveLevel;
		upload.m_imageSize = (uint32_t)width * (uint32_t)height;
		upload.m_width = (uint32_t)width;
		upload.m_height = (uint32_t)height;
		upload.m_format = GL_PALETTE8_RGBA8_OES;
		upload.m_type = GL_UNSIGNED_BYTE;
		upload.m_data = data;
		m_backend->updateTexture(texture->m_backendHandle, upload);
		return;
	}

	// Cube faces: glTexImage2D must name one face (GL_TEXTURE_CUBE_MAP_POSITIVE_X..).
	// Level 0 sets the face dimensions; later levels must match faceDim >> level. The
	// backend stores six power-of-two square faces in the SGX swizzled layout.
	const bool cubeFaceTarget = target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X &&
		target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z;
	uint32_t cubeFaceIndex = 0u;
	if (target == GL_TEXTURE_CUBE_MAP)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (target == GL_TEXTURE_1D)
	{
		height = 1;
	}

	if (cubeFaceTarget)
	{
		cubeFaceIndex = target - GL_TEXTURE_CUBE_MAP_POSITIVE_X;
		if (effectiveLevel == 0)
		{
			const uint32_t size = (uint32_t)(width > 0 ? width : 0);
			if (width != height || size == 0u || size > 4096u ||
				(size & (size - 1u)) != 0u)
			{
				setError(GL_INVALID_VALUE);
				return;
			}
			const bool needsRecreate = texture->m_backendHandle == 0 ||
				texture->m_target != GL_TEXTURE_CUBE_MAP ||
				texture->m_width != (uint32_t)width ||
				texture->m_height != (uint32_t)height;
			texture->m_target = GL_TEXTURE_CUBE_MAP;
			texture->m_width = (uint32_t)width;
			texture->m_height = (uint32_t)height;
			texture->m_internalFormat = (uint32_t)internalFormat;
			texture->m_format = format;
			texture->m_type = type;
			texture->m_levels = estimateMipLevels((uint32_t)width, (uint32_t)height);
			texture->m_useMips = 0u;
			if (needsRecreate && texture->m_backendHandle != 0 && m_backend != 0)
			{
				m_backend->destroyTexture(texture->m_backendHandle);
				texture->m_backendHandle = 0;
			}
		}
		else
		{
			// Cube mip level upload: the dimensions must be exactly faceDim >> level.
			const uint32_t baseDim = texture->m_width;
			const uint32_t expectedDim = baseDim >> (uint32_t)effectiveLevel;
			if (texture->m_target != GL_TEXTURE_CUBE_MAP || baseDim == 0u ||
				texture->m_backendHandle == 0 || width != height ||
				(uint32_t)width != expectedDim || expectedDim == 0u ||
				(uint32_t)(effectiveLevel + 1) > texture->m_levels)
			{
				setError(GL_INVALID_VALUE);
				return;
			}
			texture->m_useMips = 1u;
		}
	}
	else if (effectiveLevel == 0)
	{
		texture->m_target = GL_TEXTURE_2D;
		texture->m_width = (uint32_t)width;
		texture->m_height = (uint32_t)height;
		texture->m_internalFormat = (uint32_t)internalFormat;
		texture->m_format = format;
		texture->m_type = type;
		texture->m_levels = estimateMipLevels((uint32_t)(width > 0 ? width : 1),
			(uint32_t)(height > 0 ? height : 1));
		if (texture->m_backendHandle != 0 && m_backend != 0)
		{
			// Re-allocation: size/format changed under an existing backend texture.
			m_backend->destroyTexture(texture->m_backendHandle);
			texture->m_backendHandle = 0;
		}
	}
	else if ((uint32_t)(effectiveLevel + 1) > texture->m_levels)
	{
		texture->m_levels = (uint32_t)(effectiveLevel + 1);
	}
	if (effectiveLevel > 0)
	{
		// Explicit mip level upload: the texture has mip data (the app is expected to
		// define the whole chain, as GL requires for mip-complete textures).
		texture->m_useMips = 1;
	}

	ensureTextureBackend(texture, effectiveLevel);
	if (m_backend != 0 && texture->m_backendHandle == 0)
	{
		SGXL_LOG_ERROR("sgxl::Context: texture backend allocation failed (%ux%u "
			"internalFormat=0x%08X)", (unsigned)width, (unsigned)height,
			(unsigned)internalFormat);
		setError(GL_OUT_OF_MEMORY);
		return;
	}

	// Pixel-unpack buffer upload: `data` is a byte offset into the bound buffer's shadow.
	const void *uploadData = data;
	const bool unpackBufferBound = getBoundBufferName(GL_PIXEL_UNPACK_BUFFER) != 0;
	if (unpackBufferBound &&
		!resolveUnpackBufferData(data, width, height, format, type, &uploadData))
	{
		return;
	}
	if (m_backend != 0 && texture->m_backendHandle == 0 && data != 0)
	{
		// The texture object has no backend storage (e.g. glTexImage2D allocation failed):
		// report it instead of silently ignoring the upload.
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (m_backend != 0 && texture->m_backendHandle != 0 &&
		(unpackBufferBound || data != 0))
	{
		TextureUploadDesc upload;
		memset(&upload, 0, sizeof(upload));
		upload.m_level = (uint32_t)effectiveLevel;
		upload.m_face = cubeFaceIndex;
		upload.m_xoffset = 0;
		upload.m_yoffset = 0;
		upload.m_width = (uint32_t)width;
		upload.m_height = (uint32_t)height;
		upload.m_format = format;
		upload.m_type = type;
		upload.m_data = uploadData;
		upload.m_dataSize = 0;
		m_backend->updateTexture(texture->m_backendHandle, upload);
	}
}

namespace {
// Paletted-texture internal formats (GL_OES_compressed_paletted_texture): palette entry format +
// entry size and the index bit width. The palette is supplied inline at the start of the image
// data (16 entries for P4, 256 for P8), followed by the index data.
bool palettedFormatInfo(uint32_t internalFormat, uint32_t *outPaletteFormat,
	uint32_t *outPaletteType, uint32_t *outPaletteEntryBytes, uint32_t *outBitsPerIndex)
{
	uint32_t paletteFormat = GL_RGBA;
	uint32_t paletteType = GL_UNSIGNED_BYTE;
	uint32_t entryBytes = 4u;
	uint32_t bits = 8u;
	switch (internalFormat)
	{
	case GL_PALETTE4_RGB8_OES: case GL_PALETTE8_RGB8_OES: // GL_PALETTE4/8_RGB8_OES
		paletteFormat = GL_RGB; entryBytes = 3u; break;
	case GL_PALETTE4_RGBA8_OES: case GL_PALETTE8_RGBA8_OES: // GL_PALETTE4/8_RGBA8_OES
		paletteFormat = GL_RGBA; entryBytes = 4u; break;
	case GL_PALETTE4_R5_G6_B5_OES: case GL_PALETTE8_R5_G6_B5_OES: // GL_PALETTE4/8_R5_G6_B5_OES
		paletteFormat = GL_RGB; paletteType = GL_UNSIGNED_SHORT_5_6_5; entryBytes = 2u; break;
	case GL_PALETTE4_RGBA4_OES: case GL_PALETTE8_RGBA4_OES: // GL_PALETTE4/8_RGBA4_OES
		paletteFormat = GL_RGBA; paletteType = GL_UNSIGNED_SHORT_4_4_4_4; entryBytes = 2u; break;
	case GL_PALETTE4_RGB5_A1_OES: case GL_PALETTE8_RGB5_A1_OES: // GL_PALETTE4/8_RGB5_A1_OES
		paletteFormat = GL_RGBA; paletteType = GL_UNSIGNED_SHORT_5_5_5_1; entryBytes = 2u; break;
	default:
		return false;
	}
	bits = internalFormat <= GL_PALETTE4_RGB5_A1_OES ? 4u : 8u;
	if (outPaletteFormat != 0) { *outPaletteFormat = paletteFormat; }
	if (outPaletteType != 0) { *outPaletteType = paletteType; }
	if (outPaletteEntryBytes != 0) { *outPaletteEntryBytes = entryBytes; }
	if (outBitsPerIndex != 0) { *outBitsPerIndex = bits; }
	return true;
}

// Expands one palette entry into an A8B8G8R8 memory-order word (R | G<<8 | B<<16 | A<<24).
uint32_t expandPaletteEntry(uint32_t format, uint32_t type, const uint8_t *entry)
{
	auto expand5 = [](uint32_t v) { return (v << 3u) | (v >> 2u); };
	auto expand6 = [](uint32_t v) { return (v << 2u) | (v >> 4u); };
	auto expand4 = [](uint32_t v) { return (v << 4u) | v; };
	uint32_t red = 0u, green = 0u, blue = 0u, alpha = 255u;
	if (type == GL_UNSIGNED_SHORT_5_6_5)
	{
		const uint32_t packed = (uint32_t)entry[0] | ((uint32_t)entry[1] << 8u);
		red = expand5((packed >> 11u) & 0x1Fu);
		green = expand6((packed >> 5u) & 0x3Fu);
		blue = expand5(packed & 0x1Fu);
	}
	else if (type == GL_UNSIGNED_SHORT_4_4_4_4)
	{
		const uint32_t packed = (uint32_t)entry[0] | ((uint32_t)entry[1] << 8u);
		red = expand4((packed >> 12u) & 0xFu);
		green = expand4((packed >> 8u) & 0xFu);
		blue = expand4((packed >> 4u) & 0xFu);
		alpha = expand4(packed & 0xFu);
	}
	else if (type == GL_UNSIGNED_SHORT_5_5_5_1)
	{
		const uint32_t packed = (uint32_t)entry[0] | ((uint32_t)entry[1] << 8u);
		red = expand5((packed >> 11u) & 0x1Fu);
		green = expand5((packed >> 6u) & 0x1Fu);
		blue = expand5((packed >> 1u) & 0x1Fu);
		alpha = (packed & 0x1u) != 0u ? 255u : 0u;
	}
	else
	{
		red = entry[0];
		green = entry[1];
		blue = entry[2];
		if (format == GL_RGBA) { alpha = entry[3]; }
	}
	return red | (green << 8u) | (blue << 16u) | (alpha << 24u);
}

// YUV420 planar total bytes: power-of-two Y plane (min 8) + two half planes (min 8).
uint32_t yuv420TextureBytes(uint32_t width, uint32_t height)
{
	auto nearestPot = [](uint32_t v)
	{
		uint32_t p = 1u;
		while (p < v && p < 4096u) { p <<= 1u; }
		return p;
	};
	uint32_t planeWidth = nearestPot(width);
	uint32_t planeHeight = nearestPot(height);
	uint32_t halfWidth = nearestPot(width / 2u);
	uint32_t halfHeight = nearestPot(height / 2u);
	if (planeWidth < 8u) { planeWidth = 8u; }
	if (halfWidth < 8u) { halfWidth = 8u; }
	if (halfHeight < 8u) { halfHeight = 8u; }
	return planeWidth * planeHeight + halfWidth * halfHeight * 2u;
}

} // namespace

// GL_EXT_paletted_texture colour table: keep a single global RGBA8 table (VitaGL semantics).
void Context::setColorTable(uint32_t target, uint32_t internalFormat, int32_t width,
	uint32_t format, uint32_t type, const void *data)
{
	if (target != GL_COLOR_TABLE || internalFormat != GL_RGBA || width <= 0 || width > 256 ||
		format != GL_RGBA || type != GL_UNSIGNED_BYTE || data == 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	m_colorTableCount = (uint32_t)width;
	memset(m_colorTableWords, 0, sizeof(m_colorTableWords));
	const uint8_t *source = (const uint8_t *)data;
	for (int32_t entry = 0; entry < width; entry++)
	{
		m_colorTableWords[entry] = (uint32_t)source[entry * 4 + 0] |
			((uint32_t)source[entry * 4 + 1] << 8u) |
			((uint32_t)source[entry * 4 + 2] << 16u) |
			((uint32_t)source[entry * 4 + 3] << 24u);
	}
}

void Context::compressedTexImage2D(uint32_t target, int32_t level, uint32_t internalFormat,
	int32_t width, int32_t height, int32_t border, int32_t imageSize, const void *data)
{
	// VitaGL's YUV420 internal formats (SGXL_YUV420P_*) are uploaded through
	// glCompressedTexImage2D in the official samples (immediate_mode_texture_yuv, video).
	// Route them to the planar Y vertex-format upload in texImage2D.
	if (internalFormat >= SGXL_YUV420P_NV12_BT601 && internalFormat <= SGXL_YVU420P_BT709)
	{
		if (target != GL_TEXTURE_2D || level != 0 || border != 0 || width <= 0 || height <= 0 ||
			(width & 1) != 0 || (height & 1) != 0 || data == 0 || imageSize <= 0)
		{
			setError(GL_INVALID_VALUE);
			return;
		}
		texImage2D(target, level, internalFormat, width, height, border, GL_RGBA,
			GL_UNSIGNED_BYTE, data);
		return;
	}
	// Paletted texture upload (GL_OES_compressed_paletted_texture): data = inline palette
	// (16 entries for P4 / 256 for P8) followed by the index data. Native hardware P4/P8
	// LINEAR textures with the palette address in control word 3 (VitaGL route).
	{
		uint32_t paletteFormat = 0u;
		uint32_t paletteType = 0u;
		uint32_t paletteEntryBytes = 0u;
		uint32_t bitsPerIndex = 0u;
		if (palettedFormatInfo(internalFormat, &paletteFormat, &paletteType, &paletteEntryBytes,
			&bitsPerIndex))
		{
			if (target != GL_TEXTURE_2D || border != 0 || width <= 0 || height <= 0 ||
				level != 0 || data == 0 || imageSize <= 0)
			{
				setError(GL_INVALID_VALUE);
				return;
			}
			const uint32_t paletteCount = bitsPerIndex == 8u ? 256u : 16u;
			const uint32_t paletteBytes = paletteCount * paletteEntryBytes;
			const uint32_t indexBytes = bitsPerIndex == 8u
				? (uint32_t)width * (uint32_t)height
				: (((uint32_t)width + 1u) / 2u) * (uint32_t)height;
			if ((uint32_t)imageSize != paletteBytes + indexBytes)
			{
				setError(GL_INVALID_VALUE);
				return;
			}
			TextureObject *texture = getTextureObject(m_boundTextures[m_activeTextureUnit]);
			if (texture == 0 || m_backend == 0)
			{
				setError(GL_INVALID_OPERATION);
				return;
			}
			uint32_t paletteWords[256];
			const uint8_t *source = (const uint8_t *)data;
			for (uint32_t entry = 0; entry < paletteCount; entry++)
			{
				paletteWords[entry] = expandPaletteEntry(paletteFormat, paletteType,
					source + (size_t)entry * paletteEntryBytes);
			}
			if (texture->m_backendHandle != 0 &&
				(texture->m_target != GL_TEXTURE_2D ||
				 texture->m_width != (uint32_t)width ||
				 texture->m_height != (uint32_t)height ||
				 texture->m_internalFormat != internalFormat))
			{
				m_backend->destroyTexture(texture->m_backendHandle);
				texture->m_backendHandle = 0;
			}
			texture->m_target = GL_TEXTURE_2D;
			texture->m_width = (uint32_t)width;
			texture->m_height = (uint32_t)height;
			texture->m_internalFormat = internalFormat;
			texture->m_format = internalFormat;
			texture->m_type = GL_UNSIGNED_BYTE;
			texture->m_levels = 1u;
			texture->m_useMips = 0u;
			ensureTextureBackend(texture, 0);
			if (texture->m_backendHandle == 0 && m_backend != 0)
			{
				setError(GL_OUT_OF_MEMORY);
				return;
			}
			if (texture->m_backendHandle != 0)
			{
				m_backend->updateTexturePalette(texture->m_backendHandle, paletteWords,
					paletteCount);
				TextureUploadDesc upload;
				memset(&upload, 0, sizeof(upload));
				upload.m_level = 0u;
				upload.m_imageSize = indexBytes;
				upload.m_width = (uint32_t)width;
				upload.m_height = (uint32_t)height;
				upload.m_format = internalFormat;
				upload.m_type = GL_UNSIGNED_BYTE;
				upload.m_data = source + paletteBytes;
				m_backend->updateTexture(texture->m_backendHandle, upload);
			}
			return;
		}
	}
	// Compressed upload. Preferred route: native hardware block-compressed texture (GXM
	// SWIZZLED type) for 2D power-of-two level images - ETC1, DXT1, DXT3, DXT5. ETC1 also keeps
	// the CPU decode fallback (VitaGL's ported decoder) for non-POT/cube targets; other formats
	// honestly report unsupported values in that case.
	CompressedFormatInfo compressedInfo;
	const bool knownFormat = compressedTextureFormatInfo(internalFormat, &compressedInfo);
	const bool nativeSupported = knownFormat && compressedInfo.m_hardware;
	const bool cpuSupported = knownFormat && !compressedInfo.m_hardware;
	if (!nativeSupported && !cpuSupported)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	// Compressed cube maps: the CPU-decoded formats (ETC1, ETC2/EAC, ATITC) decode each face
	// and upload it through the cube-face RGBA path; native hardware compressed formats
	// (DXT/PVRTC/RGTC) continue to the native compressed upload path below, where the
	// backend stores each face's compressed mip chain.
	const bool compressedCubeFace = target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X &&
		target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z;
	if (compressedCubeFace)
	{
		uint32_t cubeBlockBytes = 0u;
		uint32_t cubeAtcMode = 0xFFFFFFFFu;
		bool cubeEtc2Eac = false;
		if (internalFormat == GL_ETC1_RGB8_OES)
		{
			cubeBlockBytes = 8u;
		}
		else if (internalFormat == GL_COMPRESSED_RGBA8_ETC2_EAC)
		{
			cubeBlockBytes = 16u;
			cubeEtc2Eac = true;
		}
		else if (internalFormat == GL_ATC_RGB_AMD)
		{
			cubeBlockBytes = 8u;
			cubeAtcMode = 0u;
		}
		else if (internalFormat == GL_ATC_RGBA_EXPLICIT_ALPHA_AMD)
		{
			cubeBlockBytes = 16u;
			cubeAtcMode = 1u;
		}
		else if (internalFormat == GL_ATC_RGBA_INTERPOLATED_ALPHA_AMD)
		{
			cubeBlockBytes = 16u;
			cubeAtcMode = 2u;
		}
		if (cubeBlockBytes != 0u)
		{
			const bool cubePowerOfTwo = ((uint32_t)width & ((uint32_t)width - 1u)) == 0u;
			if (border != 0 || width <= 0 || height <= 0 || width != height ||
				!cubePowerOfTwo || level < 0 || data == 0 || imageSize <= 0 ||
				(((uint32_t)width & 3u) != 0u))
			{
				setError(GL_INVALID_VALUE);
				return;
			}
			const uint32_t cubeExpected = compressedLevelBytesFor(compressedInfo,
				(uint32_t)width, (uint32_t)height);
			if (cubeExpected == 0u || (uint32_t)imageSize < cubeExpected)
			{
				setError(GL_INVALID_VALUE);
				return;
			}
			const uint32_t cubeByteCount = (uint32_t)width * (uint32_t)height * 4u;
			uint8_t *cubeDecoded = (uint8_t *)malloc(cubeByteCount);
			if (cubeDecoded == 0)
			{
				setError(GL_OUT_OF_MEMORY);
				return;
			}
			bool cubeDecodeOk = false;
			if (internalFormat == GL_ETC1_RGB8_OES)
			{
				cubeDecodeOk = sgxlDecodeEtc1ToRgba(data, (uint32_t)width,
					(uint32_t)height, cubeDecoded) != 0;
			}
			else if (cubeEtc2Eac)
			{
				cubeDecodeOk = sgxlDecodeEtc2EacToRgba(data, (uint32_t)width,
					(uint32_t)height, cubeDecoded) != 0;
			}
			else
			{
				cubeDecodeOk = sgxlDecodeAtcToRgba(data, (uint32_t)width, (uint32_t)height,
					cubeAtcMode, cubeDecoded) != 0;
			}
			if (!cubeDecodeOk)
			{
				free(cubeDecoded);
				setError(GL_INVALID_VALUE);
				return;
			}
			texImage2D(target, level, (int32_t)GL_RGBA, width, height, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, cubeDecoded);
			free(cubeDecoded);
			return;
		}
	}
	const bool compressedCubeTarget = compressedCubeFace;
	if ((target != GL_TEXTURE_2D && !compressedCubeTarget) || border != 0 ||
		width <= 0 || height <= 0 || level < 0 || data == 0 || imageSize <= 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	const bool powerOfTwo = ((uint32_t)width & ((uint32_t)width - 1u)) == 0u &&
		((uint32_t)height & ((uint32_t)height - 1u)) == 0u;
	if (compressedCubeTarget && (width != height || !powerOfTwo))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	const uint32_t cubeFaceIndex = compressedCubeTarget
		? (uint32_t)(target - GL_TEXTURE_CUBE_MAP_POSITIVE_X) : 0u;
	TextureObject *nativeTexture = getTextureObject(compressedCubeTarget
		? m_boundCubeTextures[m_activeTextureUnit] : m_boundTextures[m_activeTextureUnit]);
#ifdef SGXL_OPTION_UNPURE_TEXTURES
	// Native compressed uploads use the same effective-level shift as uncompressed uploads:
	// the first uploaded level becomes the base (VitaGL mip_start). The CPU-decoded fallback
	// below delegates to texImage2D, which applies the shift itself, so only commit mipStart
	// when a native upload path is actually taken.
	const int32_t nativeBaseLevel = (nativeSupported && nativeTexture != 0 &&
		nativeTexture->m_mipStart >= 0) ? nativeTexture->m_mipStart : level;
	const int32_t nativeLevel = level - nativeBaseLevel;
	if (nativeSupported && nativeLevel < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
#else
	const int32_t nativeLevel = level;
#endif
	uint32_t levelWidth = (uint32_t)width;
	uint32_t levelHeight = (uint32_t)height;
	if (nativeLevel > 0 && nativeTexture != 0 && nativeTexture->m_width != 0u)
	{
		levelWidth = nativeTexture->m_width >> (uint32_t)nativeLevel;
		levelHeight = nativeTexture->m_height >> (uint32_t)nativeLevel;
	}
	const uint32_t expectedSize = compressedLevelBytesFor(compressedInfo, levelWidth,
		levelHeight);
	// Non-power-of-two ETC1 is uploaded natively with the SWIZZLED_ARBITRARY layout (POT-padded
	// allocation and correct Morton block placement); the other native compressed formats keep
	// the power-of-two SWIZZLED route and their CPU fallbacks.
	const bool nativeArbitraryEtc1 = nativeSupported && internalFormat == GL_ETC1_RGB8_OES &&
		etc1ArbitraryLayout((uint32_t)width, (uint32_t)height);
	const bool nativeLevelCreate = nativeSupported && nativeLevel == 0 &&
		(powerOfTwo || nativeArbitraryEtc1) && width >= 4 && height >= 4 &&
		nativeTexture != 0;
	if (nativeSupported && nativeLevel == 0 && (uint32_t)imageSize != expectedSize)
	{
		SGXL_LOG_WARN("sgxl: compressed upload 0x%08X %dx%d imageSize=%d expected=%u",
			internalFormat, width, height, imageSize, expectedSize);
	}
	const bool expectedNativeTarget = compressedCubeTarget
		? (nativeTexture != 0 && nativeTexture->m_target == GL_TEXTURE_CUBE_MAP)
		: (nativeTexture != 0 && nativeTexture->m_target == GL_TEXTURE_2D);
	const bool nativeLevelUpload = nativeSupported && nativeLevel > 0 && nativeTexture != 0 &&
		nativeTexture->m_backendHandle != 0 && expectedNativeTarget &&
		nativeTexture->m_internalFormat == internalFormat && levelWidth == (uint32_t)width &&
		levelHeight == (uint32_t)height && (uint32_t)nativeLevel < nativeTexture->m_levels;
	const bool nativeCubeFaceUpload = nativeSupported && compressedCubeTarget &&
		nativeLevel == 0 && nativeTexture != 0 && nativeTexture->m_backendHandle != 0 &&
		expectedNativeTarget && nativeTexture->m_internalFormat == internalFormat &&
		nativeTexture->m_width == (uint32_t)width &&
		nativeTexture->m_height == (uint32_t)height;
	if ((nativeLevelCreate || nativeLevelUpload || nativeCubeFaceUpload) &&
		(uint32_t)imageSize == expectedSize)
	{
#ifdef SGXL_OPTION_UNPURE_TEXTURES
		nativeTexture->m_mipStart = nativeBaseLevel;
#endif
		if (nativeLevelUpload || nativeCubeFaceUpload)
		{
			TextureUploadDesc upload;
			memset(&upload, 0, sizeof(upload));
			upload.m_level = (uint32_t)nativeLevel;
			upload.m_face = compressedCubeTarget ? cubeFaceIndex : 0u;
			upload.m_imageSize = (uint32_t)imageSize;
			upload.m_width = (uint32_t)width;
			upload.m_height = (uint32_t)height;
			upload.m_format = internalFormat;
			upload.m_type = GL_UNSIGNED_BYTE;
			upload.m_data = data;
			m_backend->updateTexture(nativeTexture->m_backendHandle, upload);
			nativeTexture->m_useMips = 1u;
			return;
		}
		const uint32_t expectedTarget = compressedCubeTarget ? GL_TEXTURE_CUBE_MAP
			: GL_TEXTURE_2D;
		if (nativeTexture->m_backendHandle != 0 &&
			(nativeTexture->m_target != expectedTarget ||
			 nativeTexture->m_width != (uint32_t)width ||
			 nativeTexture->m_height != (uint32_t)height ||
			 nativeTexture->m_internalFormat != internalFormat))
		{
			m_backend->destroyTexture(nativeTexture->m_backendHandle);
			nativeTexture->m_backendHandle = 0;
		}
		nativeTexture->m_target = expectedTarget;
		nativeTexture->m_width = (uint32_t)width;
		nativeTexture->m_height = (uint32_t)height;
		nativeTexture->m_internalFormat = internalFormat;
		nativeTexture->m_format = internalFormat;
		nativeTexture->m_type = GL_UNSIGNED_BYTE;
		nativeTexture->m_levels = estimateMipLevels((uint32_t)width, (uint32_t)height);
		nativeTexture->m_useMips = 0u;
		ensureTextureBackend(nativeTexture, 0);
		if (nativeTexture->m_backendHandle == 0 && m_backend != 0)
		{
			SGXL_LOG_ERROR("sgxl::Context: compressed texture backend allocation failed");
			setError(GL_OUT_OF_MEMORY);
			return;
		}
		if (nativeTexture->m_backendHandle != 0 && m_backend != 0)
		{
			TextureUploadDesc upload;
			memset(&upload, 0, sizeof(upload));
			upload.m_level = 0u;
			upload.m_face = compressedCubeTarget ? cubeFaceIndex : 0u;
			upload.m_imageSize = (uint32_t)imageSize;
			upload.m_width = (uint32_t)width;
			upload.m_height = (uint32_t)height;
			upload.m_format = internalFormat;
			upload.m_type = GL_UNSIGNED_BYTE;
			upload.m_data = data;
			m_backend->updateTexture(nativeTexture->m_backendHandle, upload);
		}
		return;
	}
	// CPU-decoded formats (VitaGL compatibility): ETC1 (fallback), ETC2/EAC and ATITC are
	// decoded to A8B8G8R8 and then follow the normal 2D texture path.
	uint32_t atcMode = 0xFFFFFFFFu;
	const bool etc2Eac = internalFormat == GL_COMPRESSED_RGBA8_ETC2_EAC;
	if (internalFormat == GL_ATC_RGB_AMD) { atcMode = 0u; }
	else if (internalFormat == GL_ATC_RGBA_EXPLICIT_ALPHA_AMD) { atcMode = 1u; }
	else if (internalFormat == GL_ATC_RGBA_INTERPOLATED_ALPHA_AMD) { atcMode = 2u; }
	else if (internalFormat != GL_ETC1_RGB8_OES && !etc2Eac)
	{
		// No fallback for the remaining formats: only power-of-two full-level uploads are
		// supported natively (honest error otherwise).
		setError(GL_INVALID_VALUE);
		return;
	}
	if (((uint32_t)width & 3u) != 0u || ((uint32_t)height & 3u) != 0u)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	const uint32_t blockImageBytes = compressedLevelBytesFor(compressedInfo, (uint32_t)width,
		(uint32_t)height);
	if ((uint32_t)imageSize < blockImageBytes)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	const uint32_t byteCount = (uint32_t)width * (uint32_t)height * 4u;
	uint8_t *decoded = (uint8_t *)malloc(byteCount);
	if (decoded == 0)
	{
		setError(GL_OUT_OF_MEMORY);
		return;
	}
	bool decodeOk = false;
	if (internalFormat == GL_ETC1_RGB8_OES)
	{
		decodeOk = sgxlDecodeEtc1ToRgba(data, (uint32_t)width, (uint32_t)height, decoded) != 0;
	}
	else if (etc2Eac)
	{
		decodeOk = sgxlDecodeEtc2EacToRgba(data, (uint32_t)width, (uint32_t)height, decoded) != 0;
	}
	else
	{
		decodeOk = sgxlDecodeAtcToRgba(data, (uint32_t)width, (uint32_t)height, atcMode,
			decoded) != 0;
	}
	if (!decodeOk)
	{
		free(decoded);
		setError(GL_INVALID_VALUE);
		return;
	}
	texImage2D(target, level, (int32_t)GL_RGBA, width, height, 0, GL_RGBA,
		GL_UNSIGNED_BYTE, decoded);
	free(decoded);
}
#ifdef SGXL_OPTION_VGL_COMPAT
bool Context::setupTextureFromGxm(uint32_t target, void *data, uint32_t gxmFormat,
	uint32_t gxmType, int32_t width, int32_t height, int32_t mipCount)
{
	if (m_backend == 0)
	{
		setError(GL_INVALID_OPERATION);
		return false;
	}
	if (data == 0 || width <= 0 || height <= 0 || mipCount <= 0 || mipCount > 16)
	{
		setError(GL_INVALID_VALUE);
		return false;
	}
	if (target != GL_TEXTURE_2D && target != GL_TEXTURE_CUBE_MAP)
	{
		setError(GL_INVALID_ENUM);
		return false;
	}
	const bool cube = target == GL_TEXTURE_CUBE_MAP || gxmType == SGXL_TEXTURE_CUBE;
	if (cube && target != GL_TEXTURE_CUBE_MAP)
	{
		setError(GL_INVALID_ENUM);
		return false;
	}
	if (cube && width != height)
	{
		setError(GL_INVALID_VALUE);
		return false;
	}
	if (gxmType != SGXL_TEXTURE_SWIZZLED && gxmType != SGXL_TEXTURE_CUBE &&
		gxmType != SGXL_TEXTURE_LINEAR && gxmType != SGXL_TEXTURE_SWIZZLED_ARBITRARY &&
		gxmType != SGXL_TEXTURE_LINEAR_STRIDED)
	{
		SGXL_LOG_WARN("sgxl: vglSetupTexture: GXM texture type 0x%08X is not supported by the "
			"SGXL descriptor path", gxmType);
		setError(GL_INVALID_ENUM);
		return false;
	}
	const uint32_t cpuAddress = (uint32_t)(uintptr_t)data;
	uint32_t gpuAddress = 0u;
	// Caller memory passed to vglSetupTexture is already GPU-visible GXM-style memory, normally
	// identity-mapped (CPU VA == GPU VA). The sgxl address map only contains ranges sgxl
	// allocated or mapped itself; translate when known, otherwise use the caller's address
	// directly instead of failing the call.
	if (!m_backend->translateTextureAddress(cpuAddress, &gpuAddress) || gpuAddress == 0u)
	{
		gpuAddress = cpuAddress;
		SGXL_LOG_DEBUG("sgxl: vglSetupTexture: data %p is not in the sgxl address map; using "
			"it directly as the GPU address (identity-mapped GXM memory)", data);
	}
	if (gpuAddress == 0u)
	{
		setError(GL_INVALID_VALUE);
		return false;
	}
	uint32_t word1 = 0u;
	if (gxmType == SGXL_TEXTURE_SWIZZLED || gxmType == SGXL_TEXTURE_CUBE)
	{
		if ((((uint32_t)width & ((uint32_t)width - 1u)) != 0u) ||
			(((uint32_t)height & ((uint32_t)height - 1u)) != 0u))
		{
			setError(GL_INVALID_VALUE);
			return false;
		}
		uint32_t log2Width = 0u;
		uint32_t log2Height = 0u;
		while ((1u << log2Width) < (uint32_t)width) { log2Width++; }
		while ((1u << log2Height) < (uint32_t)height) { log2Height++; }
		word1 = (gxmFormat & 0x1F000000u) | (cube ? SGXL_TEXTURE_CUBE : 0u) | log2Height |
			(log2Width << 16u);
	}
	else
	{
		if (cube)
		{
			setError(GL_INVALID_ENUM);
			return false;
		}
		word1 = ((uint32_t)height - 1u) | gxmType | (((uint32_t)width - 1u) << 12u) |
			(gxmFormat & 0x1F000000u);
	}
	TextureObject *texture = getBoundTexture(m_activeTextureUnit, target);
	if (texture == 0)
	{
		setError(GL_INVALID_OPERATION);
		return false;
	}
	// Preserve the GL sampler state (VitaGL's vglSetupTexture copies u/v mode and filters onto the
	// new GXM descriptor).
	auto gxmWrap = [](uint32_t glMode) -> uint32_t
	{
		switch (glMode)
		{
		case GL_REPEAT: return 0u;
		case GL_MIRRORED_REPEAT: return 1u;
		default: return 2u;      // GL_CLAMP_TO_EDGE and friends
		}
	};
	const uint32_t minFilter = texture->m_minFilter;
	const uint32_t magFilter = texture->m_magFilter;
	const uint32_t minMode = (minFilter == GL_NEAREST || minFilter == GL_NEAREST_MIPMAP_NEAREST ||
		minFilter == GL_NEAREST_MIPMAP_LINEAR) ? 0u : 1u;
	const uint32_t magMode = (magFilter == GL_NEAREST) ? 0u : 1u;
	const uint32_t mipMode = (minFilter == GL_NEAREST_MIPMAP_NEAREST || minFilter == GL_LINEAR_MIPMAP_NEAREST ||
		minFilter == GL_NEAREST_MIPMAP_LINEAR || minFilter == GL_LINEAR_MIPMAP_LINEAR) ? 0x200u : 0u;
	uint32_t words[4];
	words[0] = ((((uint32_t)mipCount - 1u) & 0xFu) << 17u) | (0x1Fu << 21u) |
		(minMode << 10u) | (magMode << 12u) | mipMode |
		(gxmWrap(texture->m_wrapT) << 3u) | (gxmWrap(texture->m_wrapS) << 6u) |
		(gxmFormat & 0x80000000u);
	words[1] = word1;
	words[2] = gpuAddress & 0xFFFFFFFCu;
	words[3] = ((gxmFormat & 0x7000u) << 16u) | 0x80000000u;
	// Reserve a backend texture handle (placeholder storage) and drive sampling via the live
	// GXM view words. They are re-applied after every bind (external mode 3).
	const uint32_t expectedTarget = cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
	if (texture->m_backendHandle != 0u)
	{
		m_backend->destroyTexture(texture->m_backendHandle);
		texture->m_backendHandle = 0u;
	}
	static const uint8_t placeholder[4u * 4u * 4u] = { 0u };
	texImage2D(cube ? GL_TEXTURE_CUBE_MAP_POSITIVE_X : GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0,
		GL_RGBA, GL_UNSIGNED_BYTE, placeholder);
	if (texture->m_backendHandle == 0u)
	{
		setError(GL_OUT_OF_MEMORY);
		return false;
	}
	texture->m_target = expectedTarget;
	texture->m_width = (uint32_t)width;
	texture->m_height = (uint32_t)height;
	texture->m_levels = (uint32_t)mipCount;
	texture->m_useMips = (mipCount > 1) ? 1u : 0u;
	texture->m_format = 0u;
	texture->m_type = 0u;
	texture->m_internalFormat = 0u;
	texture->m_gxmViewActive = 1u;
	texture->m_gxmViewExternal = 3u;
	m_gxmViewAnyActive = 1u;
	memcpy(texture->m_gxmViewWords, words, sizeof(words));
	memcpy(texture->m_gxmViewMappedWords, words, sizeof(words));
	memcpy(texture->m_gxmViewSyncedWords, words, sizeof(words));
	m_textureBindingDirtyMask |= (1u << m_activeTextureUnit);
	SGXL_LOG_INFO("sgxl: vglSetupTexture %s %dx%d mips=%d type=0x%08X format=0x%08X "
		"data=%p gpu=0x%08X", cube ? "cube" : "2d", (int)width, (int)height, (int)mipCount,
		gxmType, gxmFormat, data, gpuAddress);
	return true;
}

#endif // SGXL_OPTION_VGL_COMPAT

void Context::texSubImage2D(uint32_t target, int32_t level, int32_t xoffset, int32_t yoffset,
	int32_t width, int32_t height, uint32_t format, uint32_t type, const void *data)
{
	if (!isTextureTarget(target))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (level < 0 || xoffset < 0 || yoffset < 0 || width < 0 || height < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (!isTextureFormat(format) || !isTextureDataType(type))
	{
		setError(GL_INVALID_ENUM);
		return;
	}

	const uint32_t textureName = (target == GL_TEXTURE_CUBE_MAP
		|| (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z))
		? m_boundCubeTextures[m_activeTextureUnit] : m_boundTextures[m_activeTextureUnit];
	TextureObject *texture = getTextureObject(textureName);
	if (texture == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	// A manual sub-upload replaces part of a depth alias with app data, so the alias is no
	// longer a pure view of the depth surface.
	clearDepthAliasState(texture);
#endif
#ifdef SGXL_OPTION_UNPURE_TEXTURES
	// UNPURE_TEXTURES shifts the same way as the image upload: sub-uploads address levels
	// relative to the effective base (the first uploaded level).
	if (texture->m_mipStart < 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	const int32_t effectiveLevel = level - texture->m_mipStart;
	if (effectiveLevel < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
#else
	const int32_t effectiveLevel = level;
#endif
	// GL_RED/GL_R8 (native U8_R) and GL_RG/GL_RG8 (A8B8G8R8-backed) have format-specific
	// storage (see texture_desc.cpp): only matching GL_RED/GL_R8 or GL_RG/GL_RG8 UNSIGNED_BYTE
	// 2D sub-uploads are valid for them, and those source formats cannot be sub-uploaded into
	// any other texture format.
	if (isRedInternalFormat(texture->m_internalFormat))
	{
		if (!isRedUploadFormat(format) || type != GL_UNSIGNED_BYTE ||
			target != GL_TEXTURE_2D)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
	}
	else if (isRgInternalFormat(texture->m_internalFormat))
	{
		if (!isRgUploadFormat(format) || type != GL_UNSIGNED_BYTE ||
			target != GL_TEXTURE_2D)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
	}
	else if (isRedUploadFormat(format) || isRgUploadFormat(format))
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (format == GL_BGR && type != GL_UNSIGNED_BYTE)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	// Cube faces and mip levels use the per-level dimensions, not the base level size.
	const bool cubeFaceSub = target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X &&
		target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z;
	uint32_t cubeFaceIndex = 0u;
	uint32_t levelDim = texture->m_width;
	if (cubeFaceSub)
	{
		cubeFaceIndex = target - GL_TEXTURE_CUBE_MAP_POSITIVE_X;
		if (texture->m_target != GL_TEXTURE_CUBE_MAP || texture->m_width == 0u)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
		levelDim = texture->m_width >> (uint32_t)effectiveLevel;
		if (levelDim == 0u || (uint32_t)effectiveLevel >= texture->m_levels)
		{
			setError(GL_INVALID_VALUE);
			return;
		}
	}
	if ((uint32_t)xoffset + (uint32_t)width > levelDim
		|| (uint32_t)yoffset + (uint32_t)height > levelDim)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	const void *uploadData = data;
	const bool unpackBufferBound = getBoundBufferName(GL_PIXEL_UNPACK_BUFFER) != 0;
	if (unpackBufferBound &&
		!resolveUnpackBufferData(data, width, height, format, type, &uploadData))
	{
		return;
	}
	if (m_backend != 0 && texture->m_backendHandle != 0 &&
		(unpackBufferBound || data != 0))
	{
		TextureUploadDesc upload;
		memset(&upload, 0, sizeof(upload));
		upload.m_level = (uint32_t)effectiveLevel;
		upload.m_face = cubeFaceSub ? cubeFaceIndex : 0u;
		upload.m_xoffset = xoffset;
		upload.m_yoffset = yoffset;
		upload.m_width = (uint32_t)width;
		upload.m_height = (uint32_t)height;
		upload.m_format = format;
		upload.m_type = type;
		upload.m_data = uploadData;
		m_backend->updateTexture(texture->m_backendHandle, upload);
	}
}

void Context::texParameteri(uint32_t target, uint32_t pname, int32_t param)
{
	if (target != GL_TEXTURE_2D && target != GL_TEXTURE_1D
		&& target != GL_TEXTURE_CUBE_MAP)
	{
		setError(GL_INVALID_ENUM);
		return;
	}

	TextureObject *texture = boundTextureForTarget(target);
	if (texture == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	switch (pname)
	{
	case GL_TEXTURE_MIN_FILTER:
		texture->m_minFilter = (uint32_t)param;
		texture->m_useMips = (param == GL_NEAREST || param == GL_LINEAR) ? 0u : 1u;
		break;
	case GL_TEXTURE_MAG_FILTER:
		texture->m_magFilter = (uint32_t)param;
		break;
	case GL_TEXTURE_WRAP_S:
	case GL_TEXTURE_WRAP_T:
		if (param == GL_CLAMP_TO_EDGE || param == GL_REPEAT
			|| param == GL_MIRRORED_REPEAT)
		{
			if (pname == GL_TEXTURE_WRAP_S)
			{
				texture->m_wrapS = (uint32_t)param;
			}
			else
			{
				texture->m_wrapT = (uint32_t)param;
			}
		}
		else
		{
			setError(GL_INVALID_ENUM);
			return;
		}
		break;
	case GL_TEXTURE_LOD_BIAS:
		texture->m_lodBias = (uint32_t)param;
		break;
	case GL_GENERATE_MIPMAP:
		break;
	default:
		setError(GL_INVALID_ENUM);
		return;
	}
	m_textureParamDirtyMask |= 1u << m_activeTextureUnit;
}

void Context::texParameterf(uint32_t target, uint32_t pname, float param)
{
	texParameteri(target, pname, (int32_t)param);
}

void Context::generateMipmap(uint32_t target)
{
	if (target != GL_TEXTURE_2D && target != GL_TEXTURE_CUBE_MAP)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	TextureObject *texture = boundTextureForTarget(target);
	if (texture == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (texture->m_width == 0 || texture->m_height == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	// Mipmap generation redefines the texture content; stop treating it as a depth alias.
	clearDepthAliasState(texture);
#endif
	texture->m_levels = estimateMipLevels(texture->m_width, texture->m_height);
	texture->m_useMips = 1;
	if (m_backend != 0 && texture->m_backendHandle != 0)
	{
		m_backend->generateMipmaps(texture->m_backendHandle);
	}
}

bool Context::getTextureParameter(uint32_t target, uint32_t pname, int32_t *value) const
{
	if (value == 0)
	{
		return false;
	}
	const TextureObject *texture = getBoundTexture(m_activeTextureUnit, target);
	if (texture == 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_OPERATION);
		return false;
	}

	switch (pname)
	{
	case GL_TEXTURE_MIN_FILTER:
		*value = (int32_t)texture->m_minFilter;
		return true;
	case GL_TEXTURE_MAG_FILTER:
		*value = (int32_t)texture->m_magFilter;
		return true;
	case GL_TEXTURE_WRAP_S:
		*value = (int32_t)texture->m_wrapS;
		return true;
	case GL_TEXTURE_WRAP_T:
		*value = (int32_t)texture->m_wrapT;
		return true;
	case GL_TEXTURE_LOD_BIAS:
		*value = (int32_t)texture->m_lodBias;
		return true;
	default:
		const_cast<Context *>(this)->setError(GL_INVALID_ENUM);
		return false;
	}
}

void Context::getTextureDesc(uint32_t target, SgxlTextureDesc *outDesc) const
{
	if (outDesc == 0)
	{
		return;
	}
	const TextureObject *texture = getBoundTexture(m_activeTextureUnit, target);
	if (texture == 0 || m_backend == 0 || texture->m_backendHandle == 0)
	{
		memset(outDesc, 0, sizeof(*outDesc));
		return;
	}
	TextureDescOut descOut;
	m_backend->getTextureDesc(texture->m_backendHandle, &descOut);
	*outDesc = descOut.m_desc;
}

#ifdef SGXL_OPTION_VGL_COMPAT
void *Context::getTextureDataPointer(uint32_t target) const
{
	// VitaGL compatibility: CPU mapping of the currently bound texture's level-0 data.
	if (m_backend == 0 || target != GL_TEXTURE_2D)
	{
		return 0;
	}
	const TextureObject *texture = getTextureObject(m_boundTextures[m_activeTextureUnit]);
	if (texture == 0 || texture->m_backendHandle == 0)
	{
		return 0;
	}
	void *data = 0;
	uint32_t pitchBytes = 0;
	if (!m_backend->getTextureCpuPointer(texture->m_backendHandle, &data, &pitchBytes))
	{
		return 0;
	}
	return data;
}

void *Context::getTexPaletteDataPointer(uint32_t target) const
{
	// VitaGL compatibility: CPU mapping of the palette of the bound paletted texture.
	if (m_backend == 0 || target != GL_TEXTURE_2D)
	{
		return 0;
	}
	const TextureObject *texture = getTextureObject(m_boundTextures[m_activeTextureUnit]);
	if (texture == 0 || texture->m_backendHandle == 0)
	{
		return 0;
	}
	void *palette = 0;
	uint32_t entryCount = 0;
	if (!m_backend->getTexturePaletteCpuPointer(texture->m_backendHandle, &palette,
		&entryCount))
	{
		return 0;
	}
	return palette;
}

// ---------------------------------------------------------------------------
// Depth-surface alias (VitaGL vglTexImageDepthBuffer)
// ---------------------------------------------------------------------------
//
// VitaGL aliases the read framebuffer's DF32M depth surface by rewriting the texture
// control words to point at the depth memory. sgxl's FBO depth attachment is an external
// S8D24 Z surface, not a DF32M texture, and there is no SceGxm pointer/descriptor interop
// to expose. The compatible behaviour is therefore implemented as a real F32M_R (DF32M)
// texture: a 1-component float texture whose R channel is refreshed from the source depth
// surface:
//   * vglTexImageDepthBuffer(GL_TEXTURE_2D) recreates the bound texture as F32M_R at the
//     source framebuffer's dimensions and records the source framebuffer + dimensions;
//   * whenever rendering leaves that framebuffer (Context::bindFramebuffer) the pending
//     draws are flushed/waited, the source depth is read through IBackend::readDepthPixels
//     (GL_FLOAT) while the source framebuffer is the backend-bound one, and the depth rows
//     are uploaded directly as level 0;
//   * aliases sourced from the display depth are refreshed at present.
// The texture is a normal GL texture from then on: unmodified raw-Cg shaders sample it
// with tex2D<float>(gDepthMap, uv) exactly as they sampled the DF32M alias on VitaGL.

void Context::clearDepthAliasState(TextureObject *texture)
{
	if (texture == 0)
	{
		return;
	}
	if (texture->m_depthAlias != 0 && m_depthAliasCount > 0)
	{
		m_depthAliasCount--;
		if (m_backend != 0)
		{
			m_backend->setDepthStoreRequired(m_depthAliasCount != 0);
		}
	}
	texture->m_depthAlias = 0;
	texture->m_depthAliasFramebuffer = 0;
	texture->m_depthAliasWidth = 0;
	texture->m_depthAliasHeight = 0;
	texture->m_depthAliasDirty = 0;
	texture->m_depthAliasRefreshed = 0;
}

void Context::markDepthAliasesDirty(uint32_t sourceFramebuffer)
{
	if (m_depthAliasCount == 0)
	{
		return;
	}
	for (uint32_t i = 0; i < kMaxTextureObjects; i++)
	{
		const uint32_t name = m_textures.getNameAt(i);
		if (name == 0)
		{
			continue;
		}
		TextureObject *texture = m_textures.get(name);
		if (texture != 0 && texture->m_depthAlias != 0 &&
			texture->m_depthAliasFramebuffer == sourceFramebuffer)
		{
			texture->m_depthAliasDirty = 1;
		}
	}
}

bool Context::resolveDepthAliasSource(uint32_t sourceFramebuffer, uint32_t *outWidth,
	uint32_t *outHeight) const
{
	if (outWidth == 0 || outHeight == 0)
	{
		return false;
	}
	*outWidth = 0;
	*outHeight = 0;
	if (sourceFramebuffer == 0)
	{
		// Default framebuffer: the display depth surface always exists once the backend is
		// initialized and is sized like the display.
		if (m_displayWidth == 0 || m_displayHeight == 0)
		{
			return false;
		}
		*outWidth = m_displayWidth;
		*outHeight = m_displayHeight;
		return true;
	}
	const FramebufferObject *framebuffer = m_framebuffers.get(sourceFramebuffer);
	if (framebuffer == 0 || framebuffer->m_hasDepth == 0 || framebuffer->m_width == 0 ||
		framebuffer->m_height == 0)
	{
		return false;
	}
	// A depth attachment must still exist. The backend allocates the per-FBO depth surface
	// from the framebuffer's width/height at creation, so a zero-sized FBO would silently
	// fall back to the display depth in readDepthPixels; reject it instead.
	if (framebuffer->m_depthRenderbuffer != 0)
	{
		const RenderbufferObject *renderbuffer = m_renderbuffers.get(
			framebuffer->m_depthRenderbuffer);
		if (renderbuffer == 0 || renderbuffer->m_width == 0 || renderbuffer->m_height == 0)
		{
			return false;
		}
	}
	else if (framebuffer->m_depthTexture != 0)
	{
		const TextureObject *depthTexture = getTextureObject(framebuffer->m_depthTexture);
		if (depthTexture == 0 || depthTexture->m_width == 0 || depthTexture->m_height == 0)
		{
			return false;
		}
	}
	else if (framebuffer->m_hasDepth != 0)
	{
		return false;
	}
	*outWidth = framebuffer->m_width;
	*outHeight = framebuffer->m_height;
	return true;
}

bool Context::ensureDepthAliasScratch(uint32_t pixels)
{
	if (pixels == 0)
	{
		return false;
	}
	if (pixels <= m_depthAliasScratchPixels && m_depthAliasReadback != 0 &&
		m_depthAliasHalf != 0)
	{
		return true;
	}
	releaseDepthAliasScratch();
	const uint64_t readBytes = (uint64_t)pixels * sizeof(float);
	const uint64_t halfBytes = (uint64_t)pixels * 4u * sizeof(uint16_t);
	if (readBytes > 0x7FFFFFFFull || halfBytes > 0x7FFFFFFFull)
	{
		return false;
	}
	float *readback = (float *)mem::allocate((uint32_t)readBytes, 16u);
	if (readback == 0)
	{
		return false;
	}
	uint16_t *half = (uint16_t *)mem::allocate((uint32_t)halfBytes, 16u);
	if (half == 0)
	{
		mem::deallocate(readback);
		return false;
	}
	m_depthAliasReadback = readback;
	m_depthAliasHalf = half;
	m_depthAliasScratchPixels = pixels;
	return true;
}

void Context::releaseDepthAliasScratch()
{
	if (m_depthAliasReadback != 0)
	{
		mem::deallocate(m_depthAliasReadback);
		m_depthAliasReadback = 0;
	}
	if (m_depthAliasHalf != 0)
	{
		mem::deallocate(m_depthAliasHalf);
		m_depthAliasHalf = 0;
	}
	m_depthAliasScratchPixels = 0;
}

bool Context::texImageDepthBuffer(uint32_t target)
{
	if (target != GL_TEXTURE_2D)
	{
		setError(GL_INVALID_ENUM);
		return false;
	}
	if (m_backend == 0)
	{
		setError(GL_INVALID_OPERATION);
		return false;
	}
	const uint32_t textureName = m_boundTextures[m_activeTextureUnit];
	TextureObject *texture = getTextureObject(textureName);
	if (textureName == 0 || texture == 0)
	{
		setError(GL_INVALID_OPERATION);
		SGXL_LOG_WARN("sgxl: vglTexImageDepthBuffer: no GL_TEXTURE_2D bound on texture unit %u",
			(unsigned)m_activeTextureUnit);
		return false;
	}
	// VitaGL aliases the active READ framebuffer's depth surface (the display depth when no
	// read framebuffer is bound). When only a draw framebuffer is bound, its depth is the
	// useful source; this is the common glBindFramebuffer(GL_FRAMEBUFFER, fbo) case.
	const uint32_t sourceFramebuffer = m_readFramebuffer != 0 ? m_readFramebuffer
		: m_drawFramebuffer;
	uint32_t width = 0;
	uint32_t height = 0;
	if (!resolveDepthAliasSource(sourceFramebuffer, &width, &height))
	{
		setError(GL_INVALID_OPERATION);
		SGXL_LOG_WARN("sgxl: vglTexImageDepthBuffer: framebuffer %u has no usable depth "
			"surface (%ux%u)", (unsigned)sourceFramebuffer, (unsigned)width,
			(unsigned)height);
		return false;
	}
	// Recreate the bound texture as the F32M_R depth view through the normal texImage2D
	// path: this reallocates the backend texture, updates the texture object descriptor and
	// clears any previous alias state.
	// GXM DF32M == F32M_R: a real 1-component float texture, so unmodified raw-Cg shaders
	// using tex2D<float> issue a valid query. RGBA16F would be a 4-component format, and a
	// 1-component query on it overruns the compiler's 1-register PA reservation (GPU fault).
	texImage2D(GL_TEXTURE_2D, 0, (int32_t)kg_glDepthAliasF32m, (int32_t)width,
		(int32_t)height, 0, GL_RED, GL_FLOAT, 0);
	if (m_backend == 0 || texture->m_backendHandle == 0 || texture->m_internalFormat !=
		kg_glDepthAliasF32m || texture->m_width != width || texture->m_height != height ||
		texture->m_type != (uint32_t)GL_FLOAT || texture->m_format != (uint32_t)GL_RED)
	{
		clearDepthAliasState(texture);
		if (getError() == GL_NO_ERROR)
		{
			setError(GL_OUT_OF_MEMORY);
		}
		SGXL_LOG_WARN("sgxl: vglTexImageDepthBuffer: could not create the %ux%u RGBA16F "
			"depth alias texture %u", (unsigned)width, (unsigned)height,
			(unsigned)textureName);
		return false;
	}
	texture->m_depthAlias = 1;
	texture->m_depthAliasFramebuffer = sourceFramebuffer;
	texture->m_depthAliasWidth = width;
	texture->m_depthAliasHeight = height;
	texture->m_depthAliasDirty = 1;
	texture->m_depthAliasRefreshed = 0;
	// The alias carries one level (the refreshed depth image); clear any mip state inherited
	// from the replaced texture so the sampler never enables mip filtering. Match VitaGL's
	// vglTexImageDepthBuffer descriptor defaults (sceGxmTextureInitLinear DF32M: POINT/POINT
	// filters, CLAMP_TO_EDGE wrap). GL defaults (LINEAR mip min filter, REPEAT wrap) on an
	// NPOT F32M_R depth view can make the SGX texture unit fetch outside the allocation and
	// fault the GPU (SSAO path at 960x544).
	texture->m_useMips = 0u;
	texture->m_minFilter = GL_NEAREST;
	texture->m_magFilter = GL_NEAREST;
	texture->m_wrapS = GL_CLAMP_TO_EDGE;
	texture->m_wrapT = GL_CLAMP_TO_EDGE;
	m_textureParamDirtyMask |= 1u << m_activeTextureUnit;
	m_depthAliasCount++;
	if (m_backend != 0)
	{
		// Depth aliases read the depth surface; keep force-store on while any alias exists.
		m_backend->setDepthStoreRequired(true);
	}
	SGXL_LOG_WARN("sgxl: vglTexImageDepthBuffer: texture %u aliases framebuffer %u depth "
		"(%ux%u) as F32M_R (DF32M; R=depth)",
		(unsigned)textureName, (unsigned)sourceFramebuffer, (unsigned)width,
		(unsigned)height);
	return true;
}

bool Context::refreshDepthAliases(uint32_t sourceFramebuffer)
{
	if (m_backend == 0)
	{
		return false;
	}
	if (m_depthAliasCount == 0)
	{
		return true;
	}
	bool anyAlias = false;
	for (uint32_t i = 0; i < kMaxTextureObjects && !anyAlias; i++)
	{
		const uint32_t name = m_textures.getNameAt(i);
		const TextureObject *texture = name != 0 ? m_textures.get(name) : 0;
		anyAlias = texture != 0 && texture->m_depthAlias != 0 &&
			texture->m_depthAliasFramebuffer == sourceFramebuffer;
	}
	if (!anyAlias)
	{
		return true;
	}
	uint32_t sourceWidth = 0;
	uint32_t sourceHeight = 0;
	if (!resolveDepthAliasSource(sourceFramebuffer, &sourceWidth, &sourceHeight))
	{
		SGXL_LOG_WARN("sgxl: depth alias refresh skipped: source framebuffer %u has no "
			"usable depth surface", (unsigned)sourceFramebuffer);
		return false;
	}

	// Submit and wait the pending draws while the source framebuffer is still the backend
	// target, so its depth surface is complete before the CPU read.
	m_backend->flushFrame();
	m_backend->finish();

	// IBackend::readDepthPixels() reads the backend-bound framebuffer. When the source is
	// not the current draw framebuffer (a separate read-framebuffer source, or the display
	// depth at present while an FBO is bound) bind the source temporarily; the original
	// binding is restored before returning so the next draw sees the expected target.
	const uint32_t savedDrawFramebuffer = m_drawFramebuffer;
	bool reboundForRead = false;
	if (sourceFramebuffer != savedDrawFramebuffer)
	{
		if (sourceFramebuffer == 0)
		{
			m_backend->bindFramebuffer(0);
			reboundForRead = true;
		}
		else
		{
			FramebufferObject *sourceObject = m_framebuffers.get(sourceFramebuffer);
			if (sourceObject == 0)
			{
				SGXL_LOG_WARN("sgxl: depth alias refresh skipped: source framebuffer %u is "
					"gone", (unsigned)sourceFramebuffer);
				return false;
			}
			ensureFramebufferBackend(sourceObject);
			if (sourceObject->m_backendHandle == 0)
			{
				SGXL_LOG_WARN("sgxl: depth alias refresh skipped: source framebuffer %u has "
					"no backend surface", (unsigned)sourceFramebuffer);
				return false;
			}
			m_backend->bindFramebuffer(sourceObject->m_backendHandle);
			reboundForRead = true;
		}
	}

	bool allOk = true;
	for (uint32_t i = 0; i < kMaxTextureObjects; i++)
	{
		const uint32_t name = m_textures.getNameAt(i);
		TextureObject *texture = name != 0 ? m_textures.get(name) : 0;
		if (texture == 0 || texture->m_depthAlias == 0 ||
			texture->m_depthAliasFramebuffer != sourceFramebuffer)
		{
			continue;
		}
		const uint32_t width = texture->m_depthAliasWidth;
		const uint32_t height = texture->m_depthAliasHeight;
		if (texture->m_backendHandle == 0 || width == 0 || height == 0 ||
			width > sourceWidth || height > sourceHeight ||
			texture->m_internalFormat != kg_glDepthAliasF32m ||
			texture->m_format != (uint32_t)GL_RED ||
			texture->m_type != (uint32_t)GL_FLOAT)
		{
			SGXL_LOG_WARN("sgxl: depth alias texture %u is stale/incompatible with source "
				"framebuffer %u (%ux%u vs %ux%u)", (unsigned)name,
				(unsigned)sourceFramebuffer, (unsigned)width, (unsigned)height,
				(unsigned)sourceWidth, (unsigned)sourceHeight);
			allOk = false;
			continue;
		}
		if (!ensureDepthAliasScratch(width * height))
		{
			setError(GL_OUT_OF_MEMORY);
			SGXL_LOG_WARN("sgxl: depth alias refresh failed: out of memory for %ux%u "
				"readback scratch", (unsigned)width, (unsigned)height);
			allOk = false;
			continue;
		}
		ReadPixelsDesc depthDesc;
		memset(&depthDesc, 0, sizeof(depthDesc));
		depthDesc.m_x = 0;
		depthDesc.m_y = 0;
		depthDesc.m_width = width;
		depthDesc.m_height = height;
		depthDesc.m_format = GL_DEPTH_COMPONENT;
		depthDesc.m_type = GL_FLOAT;
		depthDesc.m_rowLength = width * 4u;
		depthDesc.m_pixels = m_depthAliasReadback;
		if (!m_backend->readDepthPixels(depthDesc))
		{
			static uint32_t s_depthAliasReadFailLogs = 0u;
			if (s_depthAliasReadFailLogs < 8u)
			{
				s_depthAliasReadFailLogs++;
				SGXL_LOG_WARN("sgxl: depth alias refresh failed: depth readback of "
					"framebuffer %u (%ux%u) returned no data", (unsigned)sourceFramebuffer,
					(unsigned)width, (unsigned)height);
			}
			allOk = false;
			continue;
		}
		// Upload the f32 depth rows directly as F32M_R (R = depth). readDepthPixels returns
		// GL-order (bottom-up) rows for both the display and FBO depth surfaces, which is also
		// the texture v=0..1 order (row 0 = GL bottom for FBO-rendered textures, and row 0 =
		// screen bottom for display-sourced aliases).
		TextureUploadDesc upload;
		memset(&upload, 0, sizeof(upload));
		upload.m_level = 0;
		upload.m_xoffset = 0;
		upload.m_yoffset = 0;
		upload.m_width = width;
		upload.m_height = height;
		upload.m_format = GL_RED;
		upload.m_type = GL_FLOAT;
		upload.m_data = m_depthAliasReadback;
		if (!m_backend->updateTexture(texture->m_backendHandle, upload))
		{
			static uint32_t s_depthAliasUploadFailLogs = 0u;
			if (s_depthAliasUploadFailLogs < 8u)
			{
				s_depthAliasUploadFailLogs++;
				SGXL_LOG_WARN("sgxl: depth alias refresh failed: F32M_R upload to "
					"texture %u (%ux%u) was rejected", (unsigned)name, (unsigned)width,
					(unsigned)height);
			}
			allOk = false;
			continue;
		}
		const bool firstRefresh = texture->m_depthAliasRefreshed == 0;
		texture->m_depthAliasDirty = 0;
		texture->m_depthAliasRefreshed = 1;
		if (firstRefresh)
		{
			SGXL_LOG_WARN("sgxl: depth alias texture %u refreshed from framebuffer %u "
				"(%ux%u; first refresh)", (unsigned)name, (unsigned)sourceFramebuffer,
				(unsigned)width, (unsigned)height);
		}
	}

	if (reboundForRead)
	{
		if (savedDrawFramebuffer == 0)
		{
			m_backend->bindFramebuffer(0);
		}
		else
		{
			FramebufferObject *savedObject = m_framebuffers.get(savedDrawFramebuffer);
			if (savedObject != 0)
			{
				ensureFramebufferBackend(savedObject);
				m_backend->bindFramebuffer(savedObject->m_backendHandle);
			}
			else
			{
				m_backend->bindFramebuffer(0);
			}
		}
	}
	return allOk;
}

bool Context::refreshDisplayDepthAliases()
{
	if (m_depthAliasCount == 0)
	{
		return true;
	}
	for (uint32_t i = 0; i < kMaxTextureObjects; i++)
	{
		const uint32_t name = m_textures.getNameAt(i);
		const TextureObject *texture = name != 0 ? m_textures.get(name) : 0;
		if (texture != 0 && texture->m_depthAlias != 0 &&
			texture->m_depthAliasFramebuffer == 0)
		{
			return refreshDepthAliases(0);
		}
	}
	return true;
}

void Context::getGxmTextureControlWords(uint32_t target, uint32_t outControlWords[4]) const
{
	if (outControlWords == 0)
	{
		return;
	}
	memset(outControlWords, 0, 4u * sizeof(uint32_t));
	if (m_backend == 0)
	{
		return;
	}
	const TextureObject *texture = getBoundTexture(m_activeTextureUnit, target);
	if (texture == 0 || texture->m_backendHandle == 0)
	{
		return;
	}
	TextureDescOut descOut;
	memset(&descOut, 0, sizeof(descOut));
	m_backend->getTextureDesc(texture->m_backendHandle, &descOut);
	memcpy(outControlWords, descOut.m_desc.controlWords, 4u * sizeof(uint32_t));
}

uint32_t *Context::acquireGxmTextureViewWords(uint32_t target)
{
	TextureObject *texture = getBoundTexture(m_activeTextureUnit, target);
	if (texture == 0 || texture->m_backendHandle == 0)
	{
		// VitaGL returns a non-null GXM slot even when nothing is bound; expose a stable
		// zeroed view for valid targets so callers can always inspect/initialize the descriptor.
		const uint32_t index = (target == GL_TEXTURE_CUBE_MAP) ? 1u : 0u;
		memset(m_gxmUnboundViewWords[index], 0, sizeof(m_gxmUnboundViewWords[index]));
		return m_gxmUnboundViewWords[index];
	}
	if (texture->m_gxmViewActive == 0)
	{
		uint32_t initialWords[4] = { 0u, 0u, 0u, 0u };
		getGxmTextureControlWords(target, initialWords);
		memcpy(texture->m_gxmViewWords, initialWords, sizeof(initialWords));
		memcpy(texture->m_gxmViewSyncedWords, initialWords, sizeof(initialWords));
		texture->m_gxmViewExternal = 0u;
		texture->m_gxmViewActive = 1u;
		m_gxmViewAnyActive = 1u;
	}
	return texture->m_gxmViewWords;
}

bool Context::syncGxmTextureView(TextureObject *texture, uint32_t unit)
{
	if (texture == 0 || m_backend == 0 || texture->m_gxmViewActive == 0)
	{
		return false;
	}
	const uint32_t *w = texture->m_gxmViewWords;
	// Decode the raw GXM control words set by sceGxmTextureInitLinear:
	//   format = (word0 bit31) | (word1 bits28:24) | (word3 swizzle bits22:16 as 0x7000)
	//   linear dimensions in word1: height-1 bits11:0, width-1 bits23:12; data address word2.
	const uint32_t gxmFormat = (w[0] & 0x80000000u) | (w[1] & 0x1F000000u) |
		((w[3] >> 16u) & 0x7000u);
	const uint32_t width = ((w[1] >> 12u) & 0xFFFu) + 1u;
	const uint32_t height = (w[1] & 0xFFFu) + 1u;
	const uint32_t sourceAddress = w[2] & 0xFFFFFFFCu;
	// Zero-copy path: if the app mapped the source buffer with sgxlMapMemoryToGpu() (registered
	// in the driver address map), forward the raw GXM descriptor with word2 replaced by the GPU
	// address. AvPlayer YUV frames are then sampled directly without any CPU copy.
	{
		uint32_t mappedGpu = 0u;
		if (sourceAddress != 0u && m_backend->translateTextureAddress(sourceAddress, &mappedGpu) &&
			mappedGpu != 0u)
		{
			memcpy(texture->m_gxmViewMappedWords, w, sizeof(texture->m_gxmViewMappedWords));
			texture->m_gxmViewMappedWords[2] = mappedGpu;
			memcpy(texture->m_gxmViewSyncedWords, w, sizeof(texture->m_gxmViewSyncedWords));
			texture->m_gxmViewExternal = 3u;
			return false;
		}
	}
	// GXM YUV420P2 / YVU420P2 linear formats -> the matching sgxl planar internal formats
	// (SGXL_TEXTURE_FORMAT_YUV420P2_CSC0/1 and YVU420P2_CSC0/1).
	uint32_t glInternal = 0u;
	switch (gxmFormat)
	{
	case SGXL_TEXTURE_FORMAT_YUV420P2_CSC0: glInternal = SGXL_YVU420P_NV21_BT601; break;
	case SGXL_TEXTURE_FORMAT_YVU420P2_CSC0: glInternal = SGXL_YUV420P_NV12_BT601; break;
	case SGXL_TEXTURE_FORMAT_YUV420P2_CSC1: glInternal = SGXL_YVU420P_NV21_BT709; break;
	case SGXL_TEXTURE_FORMAT_YVU420P2_CSC1: glInternal = SGXL_YUV420P_NV12_BT709; break;
	default:
		return false;
	}
	if (sourceAddress == 0u || width < 4u || height < 4u || (width & 1u) != 0u ||
		(height & 1u) != 0u)
	{
		return false;
	}
	const bool needRecreate = texture->m_backendHandle == 0 ||
		texture->m_target != GL_TEXTURE_2D || texture->m_width != width ||
		texture->m_height != height || texture->m_internalFormat != glInternal;
	if (needRecreate)
	{
		if (texture->m_backendHandle != 0)
		{
			m_backend->destroyTexture(texture->m_backendHandle);
			texture->m_backendHandle = 0;
		}
		texture->m_target = GL_TEXTURE_2D;
		texture->m_width = width;
		texture->m_height = height;
		texture->m_internalFormat = glInternal;
		texture->m_format = GL_RGB;
		texture->m_type = GL_UNSIGNED_BYTE;
		texture->m_levels = 1u;
		texture->m_useMips = 0u;
		texture->m_depthAlias = 0u;
		ensureTextureBackend(texture, 0);
		if (texture->m_backendHandle == 0)
		{
			return false;
		}
	}
	// AvPlayer linear YUV420P2 layout: Y plane (width*height) then interleaved VU plane
	// (width*height/2), tightly packed; the backend planar upload builds the 8-aligned
	// power-of-two arena layout the hardware YUV descriptor expects.
	TextureUploadDesc upload;
	memset(&upload, 0, sizeof(upload));
	upload.m_level = 0;
	upload.m_xoffset = 0;
	upload.m_yoffset = 0;
	upload.m_width = width;
	upload.m_height = height;
	upload.m_format = GL_RGB;
	upload.m_type = GL_UNSIGNED_BYTE;
	upload.m_data = (const void *)(uintptr_t)sourceAddress;
	if (!m_backend->updateTexture(texture->m_backendHandle, upload))
	{
		static uint32_t s_yuvCopyFailLogs = 0u;
		if (s_yuvCopyFailLogs < 4u)
		{
			s_yuvCopyFailLogs++;
			SGXL_LOG_WARN("sgxl: external GXM YUV frame copy failed (%ux%u, source=0x%08X, "
				"format=0x%08X)", (unsigned)width, (unsigned)height,
				(unsigned)sourceAddress, (unsigned)gxmFormat);
		}
		return false;
	}
	// Mirror the GXM descriptor's filters/wrap into the GL sampler state (the app uses
	// sceGxmTextureSetMin/MagFilter; word0 carries the filter fields).
	texture->m_minFilter = GL_LINEAR;
	texture->m_magFilter = GL_LINEAR;
	texture->m_wrapS = GL_CLAMP_TO_EDGE;
	texture->m_wrapT = GL_CLAMP_TO_EDGE;
	texture->m_useMips = 0u;
	texture->m_gxmViewExternal = 2u; // external YUV copy path: refresh on every bind
	m_textureParamDirtyMask |= (1u << unit);
	memcpy(texture->m_gxmViewSyncedWords, w, sizeof(texture->m_gxmViewSyncedWords));
	return true;
}

#endif // SGXL_OPTION_VGL_COMPAT

// ---------------------------------------------------------------------------
// Framebuffers / renderbuffers
// ---------------------------------------------------------------------------

void Context::namedBufferData(uint32_t buffer, uint32_t size, const void *data,
	uint32_t usage)
{
	const uint32_t previous = getBoundBufferName(GL_ARRAY_BUFFER);
	bindBuffer(GL_ARRAY_BUFFER, buffer);
	bufferData(GL_ARRAY_BUFFER, size, data, usage);
	if (getBoundBufferName(GL_ARRAY_BUFFER) != previous)
	{
		bindBuffer(GL_ARRAY_BUFFER, previous);
	}
}

void Context::namedBufferSubData(uint32_t buffer, uint32_t offset, uint32_t size,
	const void *data)
{
	const uint32_t previous = getBoundBufferName(GL_ARRAY_BUFFER);
	bindBuffer(GL_ARRAY_BUFFER, buffer);
	bufferSubData(GL_ARRAY_BUFFER, offset, size, data);
	if (getBoundBufferName(GL_ARRAY_BUFFER) != previous)
	{
		bindBuffer(GL_ARRAY_BUFFER, previous);
	}
}

void Context::getNamedBufferSubData(uint32_t buffer, uint32_t offset, uint32_t size,
	void *data)
{
	const uint32_t previous = getBoundBufferName(GL_ARRAY_BUFFER);
	bindBuffer(GL_ARRAY_BUFFER, buffer);
	getBufferSubData(GL_ARRAY_BUFFER, offset, size, data);
	if (getBoundBufferName(GL_ARRAY_BUFFER) != previous)
	{
		bindBuffer(GL_ARRAY_BUFFER, previous);
	}
}

// ---------------------------------------------------------------------------
// Query objects
//
// GL semantics live here; the hardware sample counters live behind IBackend's
// setQueryVisibility/queryResetCounter/querySync/queryReadCounter/queryReadResult
// contract, implemented by RenderBackend with the SGX543 visibility-test-in-memory path
// (the same mechanism GXM/VitaGL use). See core/query_state.h for the counter layout and
// MTE word encodings.
//
// The two occlusion targets GL_ANY_SAMPLES_PASSED and GL_ANY_SAMPLES_PASSED_CONSERVATIVE
// alias one active slot (GLES3 rule), and GL_SAMPLES_PASSED can be active at the same
// time. When both GL_SAMPLES_PASSED and an ANY target are active, both count the same
// event stream, so the backend is switched to one shared hardware counter and each query
// keeps its own BeginQuery..EndQuery share of that counter in m_accumulated. A single
// active occlusion target uses its own per-query counter.
// ---------------------------------------------------------------------------

uint32_t Context::allocQueryCounter()
{
	for (uint32_t index = 1u; index <= query::kMaxOwnCounterIndex; index++)
	{
		const uint32_t word = index >> 5u;
		const uint32_t mask = 1u << (index & 31u);
		if ((m_queryCounterUsed[word] & mask) == 0u)
		{
			m_queryCounterUsed[word] |= mask;
			return index;
		}
	}
	return 0u;
}

void Context::freeQueryCounter(uint32_t counterIndex)
{
	if (counterIndex == 0u || counterIndex > query::kMaxOwnCounterIndex)
	{
		return;
	}
	m_queryCounterUsed[counterIndex >> 5u] &= ~(1u << (counterIndex & 31u));
}

void Context::trackQueryPrimitives(uint32_t mode, uint32_t count, uint32_t instances)
{
	const int32_t slot = query::targetSlot(query::kTargetPrimitivesGenerated);
	if (slot < 0 || m_activeQueries[slot].m_name == 0u)
	{
		return;
	}
	m_activeQueries[slot].m_accumulated += query::primitiveCount(mode, count, instances);
}

bool Context::finalizeEndedQuery(QueryObject &query, bool wait)
{
	if (query.m_available != 0u)
	{
		return true;
	}
	if (query.m_ended == 0u)
	{
		// Never begun (GLES3 initial state) or otherwise complete with no counter.
		query.m_result = 0u;
		query.m_available = 1u;
		return true;
	}
	const query::QueryTargetClass targetClass = query::classifyTarget(query.m_target);
	if (!query::isOcclusionTargetClass(targetClass) || query.m_counterIndex == 0u)
	{
		// CPU-side targets are finalized by EndQuery and never stay pending.
		query.m_available = 1u;
		return true;
	}
	uint32_t rawCount = 0u;
	if (m_backend != 0)
	{
		if (!m_backend->queryReadResult(query.m_counterIndex, wait, &rawCount))
		{
			return false;
		}
	}
	query.m_result = query::applyTargetSemantics(query.m_target, rawCount);
	query.m_available = 1u;
	return true;
}

void Context::genQueries(int32_t count, uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t name = m_queries.create();
		if (name == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			names[i] = 0;
			continue;
		}
		QueryObject *query = m_queries.get(name);
		const uint32_t counterIndex = allocQueryCounter();
		if (query == 0 || counterIndex == 0u)
		{
			if (counterIndex != 0u)
			{
				freeQueryCounter(counterIndex);
			}
			m_queries.remove(name);
			setError(GL_OUT_OF_MEMORY);
			names[i] = 0;
			continue;
		}
		// GLES3: a new query object's result is 0 and QUERY_RESULT_AVAILABLE is TRUE.
		query->m_target = 0;
		query->m_active = 0;
		query->m_type = (uint32_t)query::kTargetClassInvalid;
		query->m_ended = 0;
		query->m_available = 1;
		query->m_result = 0;
		query->m_counterIndex = counterIndex;
		query->m_reserved = 0;
		names[i] = name;
	}
}

void Context::deleteQueries(int32_t count, const uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (int32_t i = 0; i < count; i++)
	{
		QueryObject *query = m_queries.get(names[i]);
		if (query == 0)
		{
			continue;
		}
		bool activeNow = false;
		for (uint32_t slot = 0; slot < (uint32_t)query::kSlotCount; slot++)
		{
			if (m_activeQueries[slot].m_name == names[i] && m_activeQueries[slot].m_live != 0u)
			{
				// GL: deleting an active query makes its name unused immediately but leaves the
				// underlying query active until EndQuery. Keep the active slot (and its counter)
				// alive, but mark it name-less so EndQuery drops the result.
				m_activeQueries[slot].m_live = 0u;
				activeNow = true;
				break;
			}
		}
		if (!activeNow)
		{
			freeQueryCounter(query->m_counterIndex);
		}
		m_queries.remove(names[i]);
	}
}

void Context::beginQuery(uint32_t target, uint32_t id)
{
	const query::QueryTargetClass targetClass = query::classifyTarget(target);
	const int32_t slot = query::targetSlot(target);
	if (slot < 0)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	QueryObject *query = m_queries.get(id);
	if (query == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (query->m_active != 0u)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (m_activeQueries[slot].m_name != 0u)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (!query::targetClassesCompatible((query::QueryTargetClass)query->m_type, targetClass))
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (query::isOcclusionTargetClass(targetClass) && query->m_counterIndex == 0u)
	{
		const uint32_t allocated = allocQueryCounter();
		if (allocated == 0u)
		{
			setError(GL_OUT_OF_MEMORY);
			return;
		}
		query->m_counterIndex = allocated;
	}

	memset(&m_activeQueries[slot], 0, sizeof(m_activeQueries[slot]));
	ActiveQueryState &active = m_activeQueries[slot];
	active.m_name = id;
	active.m_target = target;
	active.m_live = 1u;
	active.m_accumulated = 0u;

	if (query::isOcclusionTargetClass(targetClass))
	{
		active.m_counterIndex = query->m_counterIndex;
		// The other occlusion slot (GL_SAMPLES_PASSED vs the ANY alias family).
		const uint32_t otherSlot = (slot == query::kSlotSamplesPassed)
			? (uint32_t)query::kSlotAnySamplesPassed
			: (uint32_t)query::kSlotSamplesPassed;
		const bool otherActive = m_activeQueries[otherSlot].m_name != 0u;
		if (!otherActive)
		{
			active.m_mode = 0u;
			if (m_backend != 0)
			{
				// Resets (and, only if prior GPU work may still write this counter, syncs and
				// waits) the per-query counter before the first counted draw.
				if (!m_backend->queryResetCounter(active.m_counterIndex))
				{
					SGXL_LOG_WARN("sgxl: query counter %u reset sync failed",
						active.m_counterIndex);
				}
				m_backend->setQueryVisibility(active.m_counterIndex,
					query::occlusionOpBits(target));
			}
		}
		else
		{
			// Concurrent GL_SAMPLES_PASSED + ANY: switch every active occlusion query to the
			// shared counter. Snapshot the samples accumulated so far (and wait for the GPU
			// work that produced them) so each query keeps its own interval accounting.
			if (m_backend != 0)
			{
				if (!m_backend->querySync())
				{
					SGXL_LOG_WARN("sgxl: query overlap transition sync failed");
				}
				bool haveShared = false;
				for (uint32_t s = 0; s < 2u; s++)
				{
					if (s != (uint32_t)slot && m_activeQueries[s].m_name != 0u &&
						m_activeQueries[s].m_mode == 1u)
					{
						haveShared = true;
					}
				}
				uint32_t sharedCount = 0u;
				if (haveShared)
				{
					m_backend->queryReadCounter(query::kSharedCounterIndex, &sharedCount);
				}
				for (uint32_t s = 0; s < 2u; s++)
				{
					if (s == (uint32_t)slot || m_activeQueries[s].m_name == 0u)
					{
						continue;
					}
					ActiveQueryState &other = m_activeQueries[s];
					if (other.m_mode == 0u)
					{
						uint32_t ownCount = 0u;
						m_backend->queryReadCounter(other.m_counterIndex, &ownCount);
						other.m_accumulated += ownCount;
					}
					else
					{
						other.m_accumulated += sharedCount;
					}
					other.m_mode = 1u;
				}
				m_backend->queryResetCounter(query::kSharedCounterIndex);
				m_backend->setQueryVisibility(query::kSharedCounterIndex,
					query::kVisibilityOpIncrement);
			}
			active.m_mode = 1u;
		}
	}
	else
	{
		active.m_counterIndex = 0u;
		active.m_mode = 0u;
	}

	query->m_target = target;
	query->m_type = (uint32_t)targetClass;
	query->m_active = 1u;
	query->m_ended = 0u;
	query->m_available = 0u;
	query->m_result = 0u;
}

void Context::endQuery(uint32_t target)
{
	const int32_t slot = query::targetSlot(target);
	if (slot < 0)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	ActiveQueryState &active = m_activeQueries[slot];
	if (active.m_name == 0u)
	{
		// GLES: EndQuery with no active query for target is INVALID_OPERATION.
		setError(GL_INVALID_OPERATION);
		return;
	}
	QueryObject *query = active.m_live != 0u ? m_queries.get(active.m_name) : 0;
	const query::QueryTargetClass targetClass = query::classifyTarget(active.m_target);

	if (query::isOcclusionTargetClass(targetClass))
	{
		if (active.m_mode == 0u)
		{
			// Own counter: the only active occlusion target just stopped. The counter is read
			// (and pending GPU work submitted/waited) when the result is requested.
			if (m_backend != 0)
			{
				m_backend->setQueryVisibility(query::kNoCounterIndex, 0u);
			}
			if (query != 0)
			{
				query->m_active = 0u;
				query->m_ended = 1u;
				query->m_available = 0u;
			}
			else
			{
				// Deleted while active: no observable result; the counter index may be reused
				// by a later query (whose BeginQuery syncs before zeroing if GPU work is pending).
				freeQueryCounter(active.m_counterIndex);
			}
		}
		else
		{
			// Shared counter: snapshot the samples up to this EndQuery and add them to every
			// active occlusion query (including this one) so each result covers its own
			// BeginQuery..EndQuery interval.
			uint32_t sharedCount = 0u;
			if (m_backend != 0)
			{
				if (!m_backend->querySync())
				{
					SGXL_LOG_WARN("sgxl: query end sync failed");
				}
				if (!m_backend->queryReadCounter(query::kSharedCounterIndex, &sharedCount))
				{
					sharedCount = 0u;
				}
				m_backend->queryResetCounter(query::kSharedCounterIndex);
			}
			for (uint32_t s = 0; s < 2u; s++)
			{
				if (m_activeQueries[s].m_name != 0u)
				{
					m_activeQueries[s].m_accumulated += sharedCount;
				}
			}
			if (query != 0)
			{
				query->m_active = 0u;
				query->m_ended = 1u;
				query->m_result = query::applyTargetSemantics(active.m_target,
					active.m_accumulated);
				query->m_available = 1u;
			}
			else
			{
				freeQueryCounter(active.m_counterIndex);
			}
			bool otherOcclusionActive = false;
			for (uint32_t s = 0; s < 2u; s++)
			{
				if (s != (uint32_t)slot && m_activeQueries[s].m_name != 0u)
				{
					otherOcclusionActive = true;
				}
			}
			if (!otherOcclusionActive && m_backend != 0)
			{
				// All occlusion queries are done: stop counting for future draws. The shared
				// counter is already zeroed for the next overlap interval.
				m_backend->setQueryVisibility(query::kNoCounterIndex, 0u);
			}
		}
	}
	else
	{
		if (query != 0)
		{
			query->m_active = 0u;
			query->m_ended = 1u;
			if (active.m_target == query::kTargetPrimitivesGenerated)
			{
				query->m_result = active.m_accumulated;
			}
			else
			{
				// GL_TIME_ELAPSED: sgxl has no GPU timer; GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN:
				// sgxl's GLES2/GL1 path has no transform feedback. Both report the deterministic
				// value 0.
				query->m_result = 0u;
			}
			query->m_available = 1u;
		}
	}
	memset(&active, 0, sizeof(active));
}

void Context::getQueryiv(uint32_t target, uint32_t pname, int32_t *params) const
{
	if (params == 0)
	{
		return;
	}
	const int32_t slot = query::targetSlot(target);
	if (slot < 0)
	{
		const_cast<Context *>(this)->setError(GL_INVALID_ENUM);
		return;
	}
	switch (pname)
	{
		case query::kPnameCurrentQuery:
			// The active name, even if it was deleted while active (the underlying query is
			// still active until EndQuery; GL's name becomes unused, but the target stays busy).
			*params = (int32_t)m_activeQueries[slot].m_name;
			break;
		case query::kPnameQueryCounterBits:
			*params = 32;
			break;
		default:
			const_cast<Context *>(this)->setError(GL_INVALID_ENUM);
			break;
	}
}

void Context::getQueryObjectuiv(uint32_t id, uint32_t pname, uint32_t *params)
{
	if (params == 0)
	{
		return;
	}
	QueryObject *query = m_queries.get(id);
	if (query == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	const bool knownPname =
		pname == query::kPnameQueryResult ||
		pname == query::kPnameQueryResultAvailable ||
		pname == query::kPnameQueryTarget ||
		pname == query::kPnameQueryResultNoWait;
	if (!knownPname)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (query->m_active != 0u)
	{
		// GLES: GetQueryObject* on a currently active query is INVALID_OPERATION.
		setError(GL_INVALID_OPERATION);
		return;
	}
	switch (pname)
	{
		case query::kPnameQueryResult:
			if (query->m_available == 0u && !finalizeEndedQuery(*query, true))
			{
				// GPU completion timeout: report 0.
				*params = 0u;
				break;
			}
			*params = query->m_result;
			break;
		case query::kPnameQueryResultAvailable:
			// Non-blocking (VitaGL polls a fence): true only when the result can be read now.
			if (query->m_available == 0u && !finalizeEndedQuery(*query, false))
			{
				*params = 0u;
				break;
			}
			*params = 1u;
			break;
		case query::kPnameQueryResultNoWait:
			// GL_QUERY_RESULT_NO_WAIT: write the result only if it is available already;
			// otherwise leave *params untouched and raise no error.
			if (query->m_available == 0u)
			{
				if (finalizeEndedQuery(*query, false))
				{
					*params = query->m_result;
				}
				break;
			}
			*params = query->m_result;
			break;
		case query::kPnameQueryTarget:
			*params = query->m_target;
			break;
		default:
			break;
	}
}

void Context::genFramebuffers(int32_t count, uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t name = m_framebuffers.create();
		if (name == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			names[i] = 0;
			continue;
		}
		names[i] = name;
	}
}

void Context::ensureFramebufferBackend(FramebufferObject *framebuffer)
{
	if (m_backend == 0 || framebuffer == 0)
	{
		return;
	}
	if (framebuffer->m_backendHandle != 0 && framebuffer->m_dirty == 0)
	{
		return;
	}
	if (framebuffer->m_backendHandle != 0)
	{
		m_backend->destroyFramebuffer(framebuffer->m_backendHandle);
		framebuffer->m_backendHandle = 0;
	}

	FramebufferDesc desc;
	memset(&desc, 0, sizeof(desc));
	desc.m_width = framebuffer->m_width;
	desc.m_height = framebuffer->m_height;
	desc.m_hasDepth = framebuffer->m_hasDepth;
	desc.m_hasStencil = framebuffer->m_hasStencil;
	// One GXM multisample mode covers the whole render target: take the higher attachment
	// sample count (0/2/4). PBE downscales MSAA results into the pixel-rate colour texture /
	// depth storage, matching GL_EXT_multisampled_render_to_texture.
	{
		const uint32_t maxSamples = framebuffer->m_colorSamples > framebuffer->m_depthSamples
			? framebuffer->m_colorSamples : framebuffer->m_depthSamples;
		desc.m_msaaMode = maxSamples >= 4u ? 2u : (maxSamples >= 2u ? 1u : 0u);
	}
	if (framebuffer->m_colorTexture != 0)
	{
		const TextureObject *texture = getTextureObject(framebuffer->m_colorTexture);
		if (texture != 0)
		{
			desc.m_colorTexture = texture->m_backendHandle;
		}

	}
	framebuffer->m_backendHandle = m_backend->createFramebuffer(desc);
	framebuffer->m_dirty = 0;
}

void Context::bindFramebuffer(uint32_t target, uint32_t framebuffer)
{
	if (target != GL_FRAMEBUFFER && target != GL_DRAW_FRAMEBUFFER
		&& target != GL_READ_FRAMEBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (framebuffer != 0 && m_framebuffers.get(framebuffer) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

#ifdef SGXL_OPTION_VGL_COMPAT
	// Depth-alias refresh: before leaving the framebuffer whose depth an alias views, make
	// sure its depth surface is complete and copy it into the alias texture(s). This runs
	// while the old framebuffer is still the backend-bound one, so readDepthPixels (which
	// reads the backend-bound framebuffer) sees the correct surface. With no matching
	// alias refreshDepthAliases() returns before touching GPU state.
	if (m_depthAliasCount != 0)
	{
		const uint32_t oldSource = m_readFramebuffer != 0 ? m_readFramebuffer
			: m_drawFramebuffer;
		const uint32_t newReadFramebuffer = (target == GL_FRAMEBUFFER
			|| target == GL_READ_FRAMEBUFFER) ? framebuffer : m_readFramebuffer;
		const uint32_t newDrawFramebuffer = (target == GL_FRAMEBUFFER
			|| target == GL_DRAW_FRAMEBUFFER) ? framebuffer : m_drawFramebuffer;
		const uint32_t newSource = newReadFramebuffer != 0 ? newReadFramebuffer
			: newDrawFramebuffer;
		if (oldSource != newSource)
		{
			refreshDepthAliases(oldSource);
		}
	}
#endif

	if (target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER)
	{
		m_drawFramebuffer = framebuffer;
	}
	if (target == GL_FRAMEBUFFER || target == GL_READ_FRAMEBUFFER)
	{
		m_readFramebuffer = framebuffer;
	}
#ifdef SGXL_OPTION_VGL_COMPAT
	// A source framebuffer that becomes current again may receive new depth writes; mark
	// its aliases dirty for diagnostics/refresh bookkeeping.
	if (m_depthAliasCount != 0)
	{
		const uint32_t newSource = m_readFramebuffer != 0 ? m_readFramebuffer
			: m_drawFramebuffer;
		markDepthAliasesDirty(newSource);
	}
#endif
	if (target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER)
	{
		FramebufferObject *object = currentFramebufferObject();
		if (framebuffer != 0)
		{
			ensureFramebufferBackend(object);
		}
		if (m_backend != 0)
		{
			m_backend->bindFramebuffer(framebuffer != 0 ? object->m_backendHandle : 0);
		}
	}
}

namespace {

const char *const kg_blitVertexShaderSource =
	"attribute vec2 aPosition;\n"
	"attribute vec2 aTexCoord;\n"
	"varying vec2 vTexCoord;\n"
	"void main()\n"
	"{\n"
	"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
	"	vTexCoord = aTexCoord;\n"
	"}\n";

const char *const kg_blitFragmentShaderSource =
	"precision mediump float;\n"
	"uniform sampler2D uTexture;\n"
	"varying vec2 vTexCoord;\n"
	"void main()\n"
	"{\n"
	"	gl_FragColor = texture2D(uTexture, vTexCoord);\n"
	"}\n";

} // namespace

bool Context::blitFramebufferThroughTexture(uint32_t sourceTexture,
	uint32_t destinationFramebuffer, int32_t srcX0, int32_t srcY0, int32_t srcX1,
	int32_t srcY1, int32_t dstX0, int32_t dstY0, int32_t dstX1, int32_t dstY1,
	uint32_t filter)
{
	if (m_backend == 0)
	{
		return false;
	}
	TextureObject *source = getTextureObject(sourceTexture);
	if (source == 0 || source->m_width == 0 || source->m_height == 0)
	{
		SGXL_LOG_WARN("sgxl::Context: 3D blit: source texture unusable");
		return false;
	}
	ensureTextureBackend(source, 0);
	if (source->m_backendHandle == 0)
	{
		SGXL_LOG_WARN("sgxl::Context: 3D blit: source has no backend texture");
		return false;
	}
	if (dstX1 <= dstX0 || dstY1 <= dstY0 || srcX1 <= srcX0 || srcY1 <= srcY0)
	{
		return true; // empty rect
	}
	uint32_t destinationWidth = getDisplayWidth();
	uint32_t destinationHeight = getDisplayHeight();
	if (destinationFramebuffer != 0)
	{
		FramebufferObject *destination = m_framebuffers.get(destinationFramebuffer);
		if (destination == 0)
		{
			SGXL_LOG_WARN("sgxl::Context: 3D blit: destination framebuffer object missing");
			return false;
		}
		if (destination->m_width != 0 && destination->m_height != 0)
		{
			destinationWidth = destination->m_width;
			destinationHeight = destination->m_height;
		}
		else if (destination->m_colorTexture != 0)
		{
			// Attachments may not have cached the dimensions on the framebuffer object: fall back
			// to the attached colour texture, and make sure it has a backend surface.
			TextureObject *destinationTexture = getTextureObject(destination->m_colorTexture);
			if (destinationTexture == 0 || destinationTexture->m_width == 0)
			{
				SGXL_LOG_WARN("sgxl::Context: 3D blit: destination texture missing");
				return false;
			}
			ensureTextureBackend(destinationTexture, 0);
			destinationWidth = destinationTexture->m_width;
			destinationHeight = destinationTexture->m_height;
		}
		else
		{
			SGXL_LOG_WARN("sgxl::Context: 3D blit: destination framebuffer has no attachment");
			return false;
		}
	}
	// The internal program is created once; attribute locations are fixed before linking.
	if (m_blitProgram == 0)
	{
		m_blitProgram = createProgram();
		if (m_blitProgram == 0)
		{
			return false;
		}
		const uint32_t vertexShader = createShader(GL_VERTEX_SHADER);
		shaderSource(vertexShader, 1, &kg_blitVertexShaderSource, 0);
		compileShader(vertexShader);
		const uint32_t fragmentShader = createShader(GL_FRAGMENT_SHADER);
		shaderSource(fragmentShader, 1, &kg_blitFragmentShaderSource, 0);
		compileShader(fragmentShader);
		attachShader(m_blitProgram, vertexShader);
		attachShader(m_blitProgram, fragmentShader);
		bindAttribLocation(m_blitProgram, 0u, "aPosition");
		bindAttribLocation(m_blitProgram, 1u, "aTexCoord");
		linkProgram(m_blitProgram);
	}
	if (m_blitVbo == 0)
	{
		genBuffers(1, &m_blitVbo);
		if (m_blitVbo == 0)
		{
			return false;
		}
	}
	// Clip the destination rectangle against the destination surface and map the source
	// rectangle proportionally into the visible part.
	const float destinationWidthF = (float)destinationWidth;
	const float destinationHeightF = (float)destinationHeight;
	float left = (float)dstX0;
	float right = (float)dstX1;
	float bottom = (float)dstY0;
	float top = (float)dstY1;
	const float scaleS = (float)(srcX1 - srcX0) / (right - left);
	const float scaleT = (float)(srcY1 - srcY0) / (top - bottom);
	float sourceLeft = (float)srcX0;
	float sourceBottom = (float)srcY0;
	if (left < 0.0f) { sourceLeft += -left * scaleS; left = 0.0f; }
	if (bottom < 0.0f) { sourceBottom += -bottom * scaleT; bottom = 0.0f; }
	if (right > destinationWidthF) { right = destinationWidthF; }
	if (top > destinationHeightF) { top = destinationHeightF; }
	if (right <= left || top <= bottom)
	{
		return true;
	}
	const float sourceRight = sourceLeft + (right - left) * scaleS;
	const float sourceTop = sourceBottom + (top - bottom) * scaleT;
	const float ndcLeft = 2.0f * left / destinationWidthF - 1.0f;
	const float ndcRight = 2.0f * right / destinationWidthF - 1.0f;
	const float ndcBottom = 2.0f * bottom / destinationHeightF - 1.0f;
	const float ndcTop = 2.0f * top / destinationHeightF - 1.0f;
	const float u0 = sourceLeft / (float)source->m_width;
	const float u1 = sourceRight / (float)source->m_width;
	const float v0 = sourceBottom / (float)source->m_height;
	const float v1 = sourceTop / (float)source->m_height;
	const float vertices[24] = {
		ndcLeft, ndcBottom, u0, v0,
		ndcRight, ndcBottom, u1, v0,
		ndcRight, ndcTop, u1, v1,
		ndcLeft, ndcBottom, u0, v0,
		ndcRight, ndcTop, u1, v1,
		ndcLeft, ndcTop, u0, v1
	};

	// Submit the recorded 3D work as its own kick before the blit pass. flushFrame() submits
	// the pending draws and drains the submitted kick (its contract: the CPU-visible staging
	// may be reused and the kick's completion token is waited), so the source surface is
	// complete before the blit quad samples it. A separate finish() here would only repeat
	// that wait / force a mid-frame display-flip retire, so it is not called.
	m_backend->flushFrame();

	// Save the state this pass perturbs outside the StateCache snapshot.
	const ViewportState viewportBefore = m_state.getViewport();
	const uint32_t programBefore = m_currentProgram;
	const uint32_t activeUnitBefore = m_activeTextureUnit;
	const uint32_t texture0Before = m_boundTextures[0];
	const uint32_t arrayBufferBefore = m_arrayBuffer;
	const uint32_t minFilterBefore = source->m_minFilter;
	const uint32_t magFilterBefore = source->m_magFilter;
	const uint32_t useMipsBefore = source->m_useMips;
	const bool attrib0Before = currentVertexArrayObject()->m_attributes[0].m_enabled != 0;
	const bool attrib1Before = currentVertexArrayObject()->m_attributes[1].m_enabled != 0;
	const bool pushed = pushAttribState(GL_ALL_ATTRIB_BITS);
	
	const uint32_t filterMode = filter == GL_LINEAR ? GL_LINEAR : GL_NEAREST;
	disableCapability(GL_DEPTH_TEST);
	disableCapability(GL_CULL_FACE);
	disableCapability(GL_BLEND);
	disableCapability(GL_SCISSOR_TEST);
	disableCapability(GL_ALPHA_TEST);
	disableCapability(GL_STENCIL_TEST);
	setColorMask(1u, 1u, 1u, 1u);
	setViewport(0, 0, (int32_t)destinationWidth, (int32_t)destinationHeight);
	useProgram(m_blitProgram);
		// The source texture must be bound before its sampler parameters are changed.
	activeTexture(GL_TEXTURE0);
	bindTexture(GL_TEXTURE_2D, sourceTexture);
	texParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, (int32_t)filterMode);
	texParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, (int32_t)filterMode);
	bindBuffer(GL_ARRAY_BUFFER, m_blitVbo);
	// The blit quad vertices only change when the source/destination rectangles or the
	// attached surface sizes change. A full-screen blit of the same rect every frame (the
	// standard post-process pattern) otherwise rewrites the 96-byte VBO each frame, which
	// also makes RenderBackend::updateBuffer() call waitPipelineForResourceWrite() and can
	// drain the pipelined frame. Skip the upload when the vertices are byte-identical to the
	// previous upload on this VBO (the VBO is private to this blit pass and never exposed to
	// the app, so no external write can invalidate the cache).
	{
		static uint32_t s_lastBlitVbo = 0u;
		static float s_lastBlitVertices[24];
		static int s_lastBlitVerticesValid = 0;
		const bool unchanged = s_lastBlitVerticesValid != 0 &&
			s_lastBlitVbo == m_blitVbo &&
			memcmp(s_lastBlitVertices, vertices, sizeof(vertices)) == 0;
		if (!unchanged)
		{
			bufferData(GL_ARRAY_BUFFER, (uint32_t)sizeof(vertices), vertices,
				GL_DYNAMIC_DRAW);
			memcpy(s_lastBlitVertices, vertices, sizeof(vertices));
			s_lastBlitVbo = m_blitVbo;
			s_lastBlitVerticesValid = 1;
		}
	}
	enableVertexAttribArray(0u);
	vertexAttribPointer(0u, 2, GL_FLOAT, 0u, (int32_t)(4u * sizeof(float)), (const void *)0);
	enableVertexAttribArray(1u);
	vertexAttribPointer(1u, 2, GL_FLOAT, 0u, (int32_t)(4u * sizeof(float)),
		(const void *)(uintptr_t)(2u * sizeof(float)));
		drawArrays(GL_TRIANGLES, 0, 6);
		m_backend->flushFrame();

	// Restore the saved state.
	if (pushed)
	{
		popAttribState();
	}
	setViewport((int32_t)viewportBefore.m_x, (int32_t)viewportBefore.m_y,
		(int32_t)viewportBefore.m_width, (int32_t)viewportBefore.m_height);
	useProgram(programBefore);
	// Restore the sampler parameters while the source texture is still bound, then restore
	// the original unit/binding.
	texParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, (int32_t)minFilterBefore);
	texParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, (int32_t)magFilterBefore);
	activeTexture((uint32_t)GL_TEXTURE0 + activeUnitBefore);
	bindTexture(GL_TEXTURE_2D, m_boundTextures[activeUnitBefore]);
	source->m_useMips = useMipsBefore;
	bindBuffer(GL_ARRAY_BUFFER, arrayBufferBefore);
	if (attrib0Before)
	{
		enableVertexAttribArray(0u);
	}
	else
	{
		disableVertexAttribArray(0u);
	}
	if (attrib1Before)
	{
		enableVertexAttribArray(1u);
	}
	else
	{
		disableVertexAttribArray(1u);
	}
		(void)texture0Before;
	SGXL_LOG_INFO("sgxl::Context: 3D blit tex=%u %dx%d->%dx%d filter=0x%04X dstFbo=%u",
		sourceTexture, (int)(right - left), (int)(top - bottom),
		(int)(right - left), (int)(top - bottom), filter, destinationFramebuffer);
	return true;
}

void Context::blitFramebuffer(int32_t srcX0, int32_t srcY0, int32_t srcX1, int32_t srcY1,
	int32_t dstX0, int32_t dstY0, int32_t dstX1, int32_t dstY1, uint32_t mask,
	uint32_t filter)
{
	if (filter != GL_NEAREST && filter != GL_LINEAR)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if ((mask & ~GL_COLOR_BUFFER_BIT) != 0u || (mask & GL_COLOR_BUFFER_BIT) == 0u)
	{
		// Depth/stencil framebuffer blits are not supported by the PTLA path.
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (m_backend == 0)
	{
		return;
	}
	if (m_readFramebuffer != 0 && m_framebuffers.get(m_readFramebuffer) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (m_drawFramebuffer != 0 && m_framebuffers.get(m_drawFramebuffer) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	uint32_t readBackendHandle = 0;
	if (m_readFramebuffer != 0)
	{
		FramebufferObject *readFramebuffer = m_framebuffers.get(m_readFramebuffer);
		ensureFramebufferBackend(readFramebuffer);
		readBackendHandle = readFramebuffer->m_backendHandle;
	}
	uint32_t drawBackendHandle = 0;
	if (m_drawFramebuffer != 0)
	{
		FramebufferObject *drawFramebuffer = m_framebuffers.get(m_drawFramebuffer);
		ensureFramebufferBackend(drawFramebuffer);
		drawBackendHandle = drawFramebuffer->m_backendHandle;
	}
	const bool scaledBlit = (dstX1 - dstX0) != (srcX1 - srcX0) ||
		(dstY1 - dstY0) != (srcY1 - srcY0);
	if (m_readFramebuffer != 0 && m_drawFramebuffer == 0 && scaledBlit)
	{
		// Off-screen source -> window with scaling: sample the FBO colour texture with the
		// internal pass-through program. This gives GL-correct orientation, scaling and
		// NEAREST/LINEAR filtering (a linear PTLA copy cannot express the texture-row vs
		// window-row flip). 1:1 blits and off-screen -> off-screen blits use the PTLA copy
		// path; the FBO render-target variant of the 3D pass is not implemented.
		FramebufferObject *readFramebuffer = m_framebuffers.get(m_readFramebuffer);
		ensureFramebufferBackend(readFramebuffer);
		if (readFramebuffer->m_colorTexture == 0)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
		if (!blitFramebufferThroughTexture(readFramebuffer->m_colorTexture,
			m_drawFramebuffer, srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1,
			filter))
		{
			setError(GL_INVALID_OPERATION);
		}
		return;
	}
	// Display source: the transfer queue performs the copy. Drain the recorded 3D work first
	// so the source surface is complete, then the driver arms the next kick's TQ sync.
	m_backend->flushFrame();
	m_backend->finish();
	if (!m_backend->blitFramebufferSurfaces(readBackendHandle, drawBackendHandle,
		srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, mask))
	{
		setError(GL_INVALID_OPERATION);
	}
}

void Context::deleteFramebuffers(int32_t count, const uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (int32_t i = 0; i < count; i++)
	{
		FramebufferObject *framebuffer = m_framebuffers.get(names[i]);
		if (framebuffer == 0)
		{
			continue;
		}
#ifdef SGXL_OPTION_VGL_COMPAT
		// A depth alias of this framebuffer cannot be refreshed once its depth surface is
		// freed: detach the alias and leave the last refreshed texture content.
		for (uint32_t t = 0; t < kMaxTextureObjects; t++)
		{
			const uint32_t textureName = m_textures.getNameAt(t);
			TextureObject *texture = textureName != 0 ? m_textures.get(textureName) : 0;
			if (texture != 0 && texture->m_depthAlias != 0 &&
				texture->m_depthAliasFramebuffer == names[i])
			{
				clearDepthAliasState(texture);
			}
		}
#endif
		if (framebuffer->m_backendHandle != 0 && m_backend != 0)
		{
			m_backend->destroyFramebuffer(framebuffer->m_backendHandle);
		}
		if (m_readFramebuffer == names[i] || m_drawFramebuffer == names[i])
		{
			if (m_readFramebuffer == names[i])
			{
				m_readFramebuffer = 0;
			}
			bindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
		}
		m_framebuffers.remove(names[i]);
	}
}

void Context::framebufferTexture2D(uint32_t target, uint32_t attachment,
	uint32_t textarget, uint32_t texture, int32_t level)
{
	if (target != GL_FRAMEBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (attachment != GL_COLOR_ATTACHMENT0 && !isDepthAttachment(attachment))
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (textarget != GL_TEXTURE_2D)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (level != 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}

	FramebufferObject *framebuffer = currentFramebufferObject();
	if (framebuffer == 0 || m_drawFramebuffer == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}

	if (texture != 0)
	{
		const TextureObject *textureObject = getTextureObject(texture);
		if (textureObject == 0 || textureObject->m_width == 0)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
		framebuffer->m_width = textureObject->m_width;
		framebuffer->m_height = textureObject->m_height;
	}

	if (attachment == GL_COLOR_ATTACHMENT0)
	{
		framebuffer->m_colorTexture = texture;
		framebuffer->m_colorSamples = 0u; // plain texture attachment is single-sample
	}
	else if (attachment == GL_DEPTH_ATTACHMENT || attachment == GL_DEPTH_STENCIL_ATTACHMENT)
	{
		framebuffer->m_depthTexture = texture;
		framebuffer->m_depthSamples = 0u;
		framebuffer->m_hasDepth = 1;
		const TextureObject *depthTexture = texture != 0 ? getTextureObject(texture) : 0;
		if (attachment == GL_DEPTH_STENCIL_ATTACHMENT ||
			(depthTexture != 0 && isPackedDepthStencilFormat(depthTexture->m_internalFormat)))
		{
			framebuffer->m_hasStencil = 1;
		}
	}
	else
	{
		framebuffer->m_depthTexture = texture;
		framebuffer->m_depthSamples = 0u;
		framebuffer->m_hasStencil = 1;
	}
	framebuffer->m_dirty = 1;
	ensureFramebufferBackend(framebuffer);
	if (m_backend != 0 && m_drawFramebuffer != 0)
	{
		m_backend->bindFramebuffer(framebuffer->m_backendHandle);
	}
}

void Context::framebufferTexture2DMultisample(uint32_t target, uint32_t attachment,
	uint32_t textarget, uint32_t texture, int32_t level, int32_t samples)
{
	// GL_EXT_multisampled_render_to_texture: attach a single-sample texture for which the
	// driver provides an implicit multisample render target; PBE resolves/downscales into the
	// texture on store. Validation mirrors VitaGL's HAVE_ACCURATE_MSAA implementation.
	if (target != GL_FRAMEBUFFER && target != GL_DRAW_FRAMEBUFFER
		&& target != GL_READ_FRAMEBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (attachment != GL_COLOR_ATTACHMENT0)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (textarget != GL_TEXTURE_2D)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (level != 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (samples < 0 || samples > 4)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	const uint32_t targetFramebuffer = target == GL_READ_FRAMEBUFFER
		? m_readFramebuffer : m_drawFramebuffer;
	FramebufferObject *framebuffer = m_framebuffers.get(targetFramebuffer);
	if (framebuffer == 0 || targetFramebuffer == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (texture != 0)
	{
		const TextureObject *textureObject = getTextureObject(texture);
		if (textureObject == 0 || textureObject->m_width == 0)
		{
			setError(GL_INVALID_OPERATION);
			return;
		}
		framebuffer->m_width = textureObject->m_width;
		framebuffer->m_height = textureObject->m_height;
	}
	framebuffer->m_colorTexture = texture;
	framebuffer->m_colorRenderbuffer = 0;
	framebuffer->m_colorSamples = texture == 0 ? 0u
		: (samples <= 0 ? 0u : (samples > 2 ? 4u : 2u));
	framebuffer->m_dirty = 1;
	// READ_FRAMEBUFFER attachments do not affect drawing; only rebuild/bind when this
	// framebuffer is the current draw target.
	const bool isDrawTarget = target != GL_READ_FRAMEBUFFER
		|| targetFramebuffer == m_drawFramebuffer;
	if (isDrawTarget)
	{
		ensureFramebufferBackend(framebuffer);
		if (m_backend != 0 && m_drawFramebuffer != 0)
		{
			m_backend->bindFramebuffer(framebuffer->m_backendHandle);
		}
	}
}

uint32_t Context::checkFramebufferStatus(uint32_t target) const
{
	if (target != GL_FRAMEBUFFER)
	{
		return GL_INVALID_ENUM;
	}
	if (m_drawFramebuffer == 0)
	{
		return GL_FRAMEBUFFER_COMPLETE;
	}
	const FramebufferObject *framebuffer = m_framebuffers.get(m_drawFramebuffer);
	if (framebuffer == 0)
	{
		return GL_FRAMEBUFFER_COMPLETE;
	}
	if (framebuffer->m_colorTexture == 0 && framebuffer->m_depthTexture == 0)
	{
		return GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT;
	}
	return GL_FRAMEBUFFER_COMPLETE;
}

void Context::framebufferRenderbuffer(uint32_t target, uint32_t attachment,
	uint32_t renderbufferTarget, uint32_t renderbuffer)
{
	if (target != GL_FRAMEBUFFER && target != GL_DRAW_FRAMEBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (renderbufferTarget != GL_RENDERBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	FramebufferObject *framebuffer = currentFramebufferObject();
	if (framebuffer == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	RenderbufferObject *object = renderbuffer != 0 ? m_renderbuffers.get(renderbuffer) : 0;
	if (renderbuffer != 0 && object == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	if (attachment == GL_COLOR_ATTACHMENT0)
	{
		framebuffer->m_colorRenderbuffer = renderbuffer;
		framebuffer->m_colorTexture = object != 0 ? object->m_textureName : 0;
		framebuffer->m_colorSamples = object != 0 ? object->m_samples : 0u;
		framebuffer->m_width = object != 0 ? object->m_width : 0;
		framebuffer->m_height = object != 0 ? object->m_height : 0;
	}
	else if (attachment == GL_DEPTH_ATTACHMENT || attachment == GL_STENCIL_ATTACHMENT ||
		attachment == GL_DEPTH_STENCIL_ATTACHMENT)
	{
		framebuffer->m_depthRenderbuffer = renderbuffer;
		framebuffer->m_depthSamples = object != 0 ? object->m_samples : 0u;
		const bool attached = object != 0;
		const bool packed = attached && isPackedDepthStencilFormat(object->m_internalFormat);
		if (attachment == GL_DEPTH_ATTACHMENT || attachment == GL_DEPTH_STENCIL_ATTACHMENT)
		{
			framebuffer->m_hasDepth = attached ? 1u : 0u;
		}
		if (attachment == GL_STENCIL_ATTACHMENT || attachment == GL_DEPTH_STENCIL_ATTACHMENT ||
			packed)
		{
			framebuffer->m_hasStencil = attached ? 1u : 0u;
		}
	}
	else
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	framebuffer->m_dirty = 1;
	if (framebuffer->m_backendHandle != 0 && m_backend != 0)
	{
		m_backend->destroyFramebuffer(framebuffer->m_backendHandle);
		framebuffer->m_backendHandle = 0;
	}
	// Rebuild the backend framebuffer with the new attachment and keep it bound when this is
	// the current draw framebuffer (matches glFramebufferTexture2D).
	ensureFramebufferBackend(framebuffer);
	if (m_backend != 0 && m_drawFramebuffer != 0)
	{
		m_backend->bindFramebuffer(framebuffer->m_backendHandle);
	}
}

void Context::getRenderbufferParameteriv(uint32_t target, uint32_t pname,
	int32_t *params)
{
	if (target != GL_RENDERBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	const RenderbufferObject *renderbuffer = m_renderbuffers.get(m_currentRenderbuffer);
	if (renderbuffer == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	switch (pname)
	{
	case GL_RENDERBUFFER_WIDTH: params[0] = (int32_t)renderbuffer->m_width; break;
	case GL_RENDERBUFFER_HEIGHT: params[0] = (int32_t)renderbuffer->m_height; break;
	case GL_RENDERBUFFER_INTERNAL_FORMAT:
		params[0] = (int32_t)renderbuffer->m_internalFormat;
		break;
	case GL_RENDERBUFFER_SAMPLES:
		params[0] = (int32_t)renderbuffer->m_samples;
		break;
	default: setError(GL_INVALID_ENUM); break;
	}
}

void Context::getFramebufferAttachmentParameteriv(uint32_t target, uint32_t attachment,
	uint32_t pname, int32_t *params)
{
	if (target != GL_FRAMEBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	const FramebufferObject *framebuffer = currentFramebufferObject();
	uint32_t objectName = 0;
	uint32_t objectType = GL_NONE;
	if (framebuffer == 0)
	{
		if (attachment != GL_COLOR_ATTACHMENT0 && attachment != GL_BACK)
		{
			setError(GL_INVALID_ENUM);
			return;
		}
		objectType = GL_FRAMEBUFFER_DEFAULT;
	}
	else if (attachment == GL_COLOR_ATTACHMENT0)
	{
		objectName = framebuffer->m_colorTexture != 0
			? framebuffer->m_colorTexture : framebuffer->m_colorRenderbuffer;
		objectType = objectName != 0 ? GL_TEXTURE : GL_NONE;
	}
	else if (attachment == GL_DEPTH_ATTACHMENT || attachment == GL_STENCIL_ATTACHMENT)
	{
		objectName = framebuffer->m_depthTexture != 0
			? framebuffer->m_depthTexture : framebuffer->m_depthRenderbuffer;
		objectType = objectName != 0 ? GL_TEXTURE : GL_NONE;
	}
	else
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	switch (pname)
	{
	case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME: params[0] = (int32_t)objectName; break;
	case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE: params[0] = (int32_t)objectType; break;
	case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT:
		if (framebuffer == 0)
		{
			params[0] = 0;
		}
		else if (attachment == GL_COLOR_ATTACHMENT0)
		{
			params[0] = (int32_t)framebuffer->m_colorSamples;
		}
		else
		{
			params[0] = (int32_t)framebuffer->m_depthSamples;
		}
		break;
	default: setError(GL_INVALID_ENUM); break;
	}
}

void Context::genRenderbuffers(int32_t count, uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t name = m_renderbuffers.create();
		if (name == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			names[i] = 0;
			continue;
		}
		RenderbufferObject *object = m_renderbuffers.get(name);
		if (object != 0)
		{
			object->m_width = 0;
			object->m_height = 0;
			object->m_internalFormat = 0;
			object->m_backendHandle = 0;
			object->m_samples = 0;
			object->m_textureName = 0;
		}
		names[i] = name;
	}
}

void Context::bindRenderbuffer(uint32_t target, uint32_t renderbuffer)
{
	if (target != GL_RENDERBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (renderbuffer != 0 && m_renderbuffers.get(renderbuffer) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	m_currentRenderbuffer = renderbuffer;
}

void Context::deleteRenderbuffers(int32_t count, const uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (int32_t i = 0; i < count; i++)
	{
		if (m_currentRenderbuffer == names[i])
		{
			m_currentRenderbuffer = 0;
		}
		RenderbufferObject *object = m_renderbuffers.get(names[i]);
		if (object != 0 && object->m_textureName != 0)
		{
			const uint32_t textureName = object->m_textureName;
			deleteTextures(1, &textureName);
		}
		m_renderbuffers.remove(names[i]);
	}
}

void Context::renderbufferStorage(uint32_t target, uint32_t internalFormat, int32_t width,
	int32_t height)
{
	if (target != GL_RENDERBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (width < 0 || height < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	RenderbufferObject *renderbuffer = m_renderbuffers.get(m_currentRenderbuffer);
	if (renderbuffer == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	renderbuffer->m_width = (uint32_t)width;
	renderbuffer->m_height = (uint32_t)height;
	renderbuffer->m_internalFormat = internalFormat;
	renderbuffer->m_samples = 0u;
	if (isDepthStencilFormat(internalFormat))
	{
		// Depth/stencil renderbuffers are backed by the backend's per-framebuffer S8D24
		// surface, so no colour texture storage is needed.
		refreshRenderbufferAttachmentSamples(m_currentRenderbuffer);
		return;
	}
	if (width > 0 && height > 0)
	{
		if (renderbuffer->m_textureName == 0)
		{
			renderbuffer->m_textureName = m_textures.create();
			if (renderbuffer->m_textureName == 0)
			{
				setError(GL_OUT_OF_MEMORY);
				return;
			}
			TextureObject *texture = m_textures.get(renderbuffer->m_textureName);
			texture->m_target = GL_TEXTURE_2D;
			texture->m_minFilter = GL_NEAREST;
			texture->m_magFilter = GL_NEAREST;
			texture->m_wrapS = GL_CLAMP_TO_EDGE;
			texture->m_wrapT = GL_CLAMP_TO_EDGE;
			texture->m_lodBias = 0;
			texture->m_useMips = 0;
#ifdef SGXL_OPTION_UNPURE_TEXTURES
			texture->m_mipStart = -1;
#endif
		}
		const uint32_t previous = getBoundTextureName(m_activeTextureUnit, GL_TEXTURE_2D);
		bindTexture(GL_TEXTURE_2D, renderbuffer->m_textureName);
		// The render-surface path consumes 32-bit colour pixels; store all supported
		// renderbuffer formats as RGBA8.
		texImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA,
			GL_UNSIGNED_BYTE, 0);
		if (getBoundTextureName(m_activeTextureUnit, GL_TEXTURE_2D) != previous)
		{
			bindTexture(GL_TEXTURE_2D, previous);
		}
	}
	refreshRenderbufferAttachmentSamples(m_currentRenderbuffer);
}

void Context::refreshRenderbufferAttachmentSamples(uint32_t renderbufferName)
{
	if (renderbufferName == 0)
	{
		return;
	}
	const RenderbufferObject *renderbuffer = m_renderbuffers.get(renderbufferName);
	if (renderbuffer == 0)
	{
		return;
	}
	for (uint32_t i = 0; i < kMaxFramebufferObjects; i++)
	{
		const uint32_t name = m_framebuffers.getNameAt(i);
		if (name == 0)
		{
			continue;
		}
		FramebufferObject *framebuffer = m_framebuffers.get(name);
		if (framebuffer == 0)
		{
			continue;
		}
		bool touched = false;
		if (framebuffer->m_colorRenderbuffer == renderbufferName)
		{
			framebuffer->m_colorSamples = renderbuffer->m_samples;
			touched = true;
		}
		if (framebuffer->m_depthRenderbuffer == renderbufferName)
		{
			framebuffer->m_depthSamples = renderbuffer->m_samples;
			touched = true;
		}
		if (!touched)
		{
			continue;
		}
		framebuffer->m_dirty = 1;
		if (name == m_drawFramebuffer && m_backend != 0)
		{
			ensureFramebufferBackend(framebuffer);
			if (framebuffer->m_backendHandle != 0)
			{
				m_backend->bindFramebuffer(framebuffer->m_backendHandle);
			}
		}
	}
}

void Context::renderbufferStorageMultisample(uint32_t target, int32_t samples,
	uint32_t internalFormat, int32_t width, int32_t height)
{
	if (target != GL_RENDERBUFFER)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (samples < 0 || samples > 4)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (m_renderbuffers.get(m_currentRenderbuffer) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	// GXM supports none/2x/4x; GL_EXT allows 0,1,2,4 and VitaGL maps >2 to 4x, otherwise any
	// positive count to 2x. Reuse the normal storage path for the backing texture/depth setup,
	// then apply the requested sample count and refresh any attached framebuffers.
	renderbufferStorage(target, internalFormat, width, height);
	RenderbufferObject *renderbuffer = m_renderbuffers.get(m_currentRenderbuffer);
	if (renderbuffer == 0)
	{
		return;
	}
	renderbuffer->m_samples = samples <= 0 ? 0u : (samples > 2 ? 4u : 2u);
	refreshRenderbufferAttachmentSamples(m_currentRenderbuffer);
}

// ---------------------------------------------------------------------------
// Samplers
// ---------------------------------------------------------------------------

void Context::genSamplers(int32_t count, uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (int32_t i = 0; i < count; i++)
	{
		const uint32_t name = m_samplers.create();
		if (name == 0)
		{
			setError(GL_OUT_OF_MEMORY);
			names[i] = 0;
			continue;
		}
		SamplerObject *sampler = m_samplers.get(name);
		sampler->m_minFilter = GL_NEAREST_MIPMAP_LINEAR;
		sampler->m_magFilter = GL_LINEAR;
		sampler->m_wrapS = GL_REPEAT;
		sampler->m_wrapT = GL_REPEAT;
		names[i] = name;
	}
}

void Context::deleteSamplers(int32_t count, const uint32_t *names)
{
	if (count < 0 || (count > 0 && names == 0))
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	for (int32_t i = 0; i < count; i++)
	{
		for (uint32_t unit = 0; unit < kMaxTextureUnits; unit++)
		{
			if (m_boundSamplers[unit] == names[i])
			{
				m_boundSamplers[unit] = 0;
				m_textureParamDirtyMask |= 1u << unit;
			}
		}
		m_samplers.remove(names[i]);
	}
}

void Context::bindSampler(uint32_t unit, uint32_t sampler)
{
	if (unit >= kMaxTextureUnits)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (sampler != 0 && m_samplers.get(sampler) == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	m_boundSamplers[unit] = sampler;
	m_textureParamDirtyMask |= 1u << unit;
}

void Context::samplerParameteri(uint32_t sampler, uint32_t pname, int32_t param)
{
	SamplerObject *object = m_samplers.get(sampler);
	if (object == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	switch (pname)
	{
	case GL_TEXTURE_MIN_FILTER:
		object->m_minFilter = (uint32_t)param;
		break;
	case GL_TEXTURE_MAG_FILTER:
		object->m_magFilter = (uint32_t)param;
		break;
	case GL_TEXTURE_WRAP_S:
		object->m_wrapS = (uint32_t)param;
		break;
	case GL_TEXTURE_WRAP_T:
		object->m_wrapT = (uint32_t)param;
		break;
	case GL_TEXTURE_LOD_BIAS:
		object->m_lodBias = (uint32_t)param;
		break;
	default:
		setError(GL_INVALID_ENUM);
		return;
	}
	m_textureParamDirtyMask = 0xFFFFFFFFu;
}

void Context::samplerParameterf(uint32_t sampler, uint32_t pname, float param)
{
	// Float sampler parameters follow the same convention as glTexParameterf: enum-valued
	// parameters are converted to integers.
	samplerParameteri(sampler, pname, (int32_t)param);
}

} // namespace sgxl
