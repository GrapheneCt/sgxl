#include "backend/texture_object.h"

#include "backend/driver.h"
#include "backend/memory.h"
#include "utils/dbg.h"

namespace sgxl {

bool TextureObject::initialize(Driver &driver, MemoryPool &pool, const TextureObjectDesc &desc)
{
	m_driver = &driver;
	m_pool = &pool;
	m_desc = desc;
	m_controlWords[0] = 0;
	m_controlWords[1] = 0;
	m_controlWords[2] = 0;
	m_controlWords[3] = 0;
	m_dataAddress = kInvalidGpuAddress;
	SGXL_LOG_WARN("sgxl::TextureObject::initialize: not implemented yet (WP2)");
	return false;
}

void TextureObject::terminate()
{
	m_state = 0;
	m_driver = 0;
	m_pool = 0;
	m_dataAddress = kInvalidGpuAddress;
}

bool TextureObject::isInitialized() const
{
	return m_state != 0;
}

uint32_t TextureObject::getWidth() const
{
	return m_desc.m_width;
}

uint32_t TextureObject::getHeight() const
{
	return m_desc.m_height;
}

uint32_t TextureObject::getMipCount() const
{
	return m_desc.m_mipCount;
}

const uint32_t *TextureObject::getControlWords() const
{
	return m_controlWords;
}

bool TextureObject::upload(uint32_t mipLevel, const void *data, uint32_t dataSize)
{
	SGXL_UNUSED(mipLevel);
	SGXL_UNUSED(data);
	SGXL_UNUSED(dataSize);
	return false;
}

} // namespace sgxl
