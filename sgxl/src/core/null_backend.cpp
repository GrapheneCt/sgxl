#include "core/null_backend.h"

#include "core/objects.h"

namespace sgxl {

bool NullBackend::initialize(const BackendConfig &config)
{
	SGXL_UNUSED(config);
	m_caps.m_maxTextureSize = 4096;
	m_caps.m_maxRenderTargetSize = 4096;
	m_caps.m_maxVertexAttributes = kMaxVertexAttributes;
	m_caps.m_maxTextureUnits = 16;
	m_caps.m_maxVertexTextureUnits = 16;
	m_caps.m_maxVertexUniformVectors = 256;
	m_caps.m_maxFragmentUniformVectors = 256;
	m_caps.m_uniformBufferAlignment = 16;
	m_caps.m_supportsNpotTextures = 1;
	m_caps.m_supportsDepthStencil = 1;
	m_caps.m_supportsInstancing = 1;
	m_caps.m_flags = 0;
	m_state = 1;
	return true;
}

void NullBackend::shutdown()
{
	m_state = 0;
}

bool NullBackend::isInitialized() const
{
	return m_state != 0;
}

const BackendCaps &NullBackend::getCaps() const
{
	return m_caps;
}

void NullBackend::beginFrame()
{
}

void NullBackend::endFrame()
{
}

bool NullBackend::present()
{
	return true;
}

bool NullBackend::waitVblank(uint32_t count)
{
	SGXL_UNUSED(count);
	return true;
}

Handle NullBackend::createBuffer(const BufferDesc &desc, const void *initialData,
	uint32_t initialDataSize)
{
	SGXL_UNUSED(desc);
	SGXL_UNUSED(initialData);
	SGXL_UNUSED(initialDataSize);
	return 1;
}

void NullBackend::destroyBuffer(Handle buffer)
{
	SGXL_UNUSED(buffer);
}

bool NullBackend::updateBuffer(Handle buffer, uint32_t offset, uint32_t size,
	const void *data)
{
	SGXL_UNUSED(buffer);
	SGXL_UNUSED(offset);
	SGXL_UNUSED(size);
	SGXL_UNUSED(data);
	return true;
}

void *NullBackend::mapBuffer(Handle buffer, uint32_t offset, uint32_t size,
	bool forWriting)
{
	SGXL_UNUSED(buffer);
	SGXL_UNUSED(offset);
	SGXL_UNUSED(size);
	SGXL_UNUSED(forWriting);
	return 0;
}

void NullBackend::unmapBuffer(Handle buffer)
{
	SGXL_UNUSED(buffer);
}

Handle NullBackend::createTexture(const TextureDesc &desc)
{
	SGXL_UNUSED(desc);
	return 1;
}

void NullBackend::destroyTexture(Handle texture)
{
	SGXL_UNUSED(texture);
}

bool NullBackend::updateTexture(Handle texture, const TextureUploadDesc &upload)
{
	SGXL_UNUSED(texture);
	SGXL_UNUSED(upload);
	return true;
}

void NullBackend::getTextureDesc(Handle texture, TextureDescOut *outDesc)
{
	SGXL_UNUSED(texture);
	if (outDesc != 0)
	{
		outDesc->m_desc.controlWords[0] = 0;
		outDesc->m_desc.controlWords[1] = 0;
		outDesc->m_desc.controlWords[2] = 0;
		outDesc->m_desc.controlWords[3] = 0;
	}
}

bool NullBackend::generateMipmaps(Handle texture)
{
	SGXL_UNUSED(texture);
	return true;
}

Handle NullBackend::createProgram(const ProgramDesc &desc)
{
	SGXL_UNUSED(desc);
	return 1;
}

void NullBackend::destroyProgram(Handle program)
{
	SGXL_UNUSED(program);
}

void NullBackend::bindFramebuffer(Handle framebuffer)
{
	SGXL_UNUSED(framebuffer);
}

Handle NullBackend::createFramebuffer(const FramebufferDesc &desc)
{
	SGXL_UNUSED(desc);
	return 1;
}

void NullBackend::destroyFramebuffer(Handle framebuffer)
{
	SGXL_UNUSED(framebuffer);
}

void NullBackend::applyState(const StateCache &state)
{
	SGXL_UNUSED(state);
}

void NullBackend::bindProgram(Handle program)
{
	SGXL_UNUSED(program);
}

void NullBackend::bindTexture(uint32_t unit, Handle texture,
	const TextureParameters &params)
{
	SGXL_UNUSED(unit);
	SGXL_UNUSED(texture);
	SGXL_UNUSED(params);
}

void NullBackend::setVertexAttributes(const VertexAttributeDesc *attributes,
	uint32_t count)
{
	SGXL_UNUSED(attributes);
	SGXL_UNUSED(count);
}

bool NullBackend::setUniformData(Handle program, const void *data, uint32_t size)
{
	SGXL_UNUSED(program);
	SGXL_UNUSED(data);
	SGXL_UNUSED(size);
	return true;
}

void NullBackend::clear(const ClearDesc &desc)
{
	SGXL_UNUSED(desc);
}

void NullBackend::draw(const DrawDesc &desc)
{
	SGXL_UNUSED(desc);
}

void NullBackend::drawFfp(const FfpDrawDesc &desc)
{
	SGXL_UNUSED(desc);
}

void NullBackend::flush()
{
}

void NullBackend::finish()
{
}

} // namespace sgxl
