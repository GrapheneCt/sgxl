#ifndef SGXL_BACKEND_TEXTURE_OBJECT_H
#define SGXL_BACKEND_TEXTURE_OBJECT_H

#include "utils/common_types.h"

// sgxl::TextureObject - hardware texture.
//
// Owns the texture control words (the 4-word descriptor that VitaGL exposed as
// SceGxmTexture), the tiled/swizzled pixel data, mip chain and upload state. Uploads go
// through the transfer queue; the GL texture object in the front end points here.

namespace sgxl {

class Driver;
class MemoryPool;

struct TextureObjectDesc
{
	uint32_t m_format;      // SgxlTextureFormat value
	uint32_t m_type;        // SgxlTextureType value
	uint32_t m_width;
	uint32_t m_height;
	uint32_t m_mipCount;
	uint32_t m_stride;
};

class TextureObject
{
public:

	bool initialize(Driver &driver, MemoryPool &pool, const TextureObjectDesc &desc);
	void terminate();

	bool isInitialized() const;

	uint32_t getWidth() const;
	uint32_t getHeight() const;
	uint32_t getMipCount() const;

	// Returns the 4 texture control words (host-endian), valid after a successful upload.
	const uint32_t *getControlWords() const;

	bool upload(uint32_t mipLevel, const void *data, uint32_t dataSize);

private:

	Driver *m_driver;
	MemoryPool *m_pool;
	TextureObjectDesc m_desc;
	uint32_t m_controlWords[4];
	GpuAddress m_dataAddress;
	uint32_t m_state;
};

} // namespace sgxl

#endif // SGXL_BACKEND_TEXTURE_OBJECT_H
