#ifndef SGXL_CORE_NULL_BACKEND_H
#define SGXL_CORE_NULL_BACKEND_H

#include "backend/backend_api.h"

// sgxl::NullBackend - the backend used when no real GPU backend is installed (host
// tests, headless builds, or after backend initialization failure). It accepts the
// whole IBackend contract as a no-op and reports a small set of conservative capabilities
// so the GL front end can run and be exercised (state tracking, object lifetime, draw
// validation) without a live driver.
//
// Install the real backend with Library::setBackend() before vglInit() (or from the
// backend's own initialization path); see backend_api.h for the ownership rules.

namespace sgxl {

class NullBackend : public IBackend
{
public:

	bool initialize(const BackendConfig &config) override;
	void shutdown() override;
	bool isInitialized() const override;
	const BackendCaps &getCaps() const override;

	void beginFrame() override;
	void endFrame() override;
	bool present() override;
	bool waitVblank(uint32_t count) override;

	Handle createBuffer(const BufferDesc &desc, const void *initialData,
		uint32_t initialDataSize) override;
	void destroyBuffer(Handle buffer) override;
	bool updateBuffer(Handle buffer, uint32_t offset, uint32_t size,
		const void *data) override;
	void *mapBuffer(Handle buffer, uint32_t offset, uint32_t size,
		bool forWriting) override;
	void unmapBuffer(Handle buffer) override;

	Handle createTexture(const TextureDesc &desc) override;
	void destroyTexture(Handle texture) override;
	bool updateTexture(Handle texture, const TextureUploadDesc &upload) override;
	void getTextureDesc(Handle texture, TextureDescOut *outDesc) override;
	bool generateMipmaps(Handle texture) override;

	Handle createProgram(const ProgramDesc &desc) override;
	void destroyProgram(Handle program) override;

	void bindFramebuffer(Handle framebuffer) override;
	Handle createFramebuffer(const FramebufferDesc &desc) override;
	void destroyFramebuffer(Handle framebuffer) override;

	void applyState(const StateCache &state) override;
	void bindProgram(Handle program) override;
	void bindTexture(uint32_t unit, Handle texture,
		const TextureParameters &params) override;
	void setVertexAttributes(const VertexAttributeDesc *attributes,
		uint32_t count) override;
	bool setUniformData(Handle program, const void *data, uint32_t size) override;

	void clear(const ClearDesc &desc) override;
	void draw(const DrawDesc &desc) override;
	void drawFfp(const FfpDrawDesc &desc) override;

	void flush() override;
	void finish() override;

private:

	BackendCaps m_caps;
	uint32_t m_state;
};

} // namespace sgxl

#endif // SGXL_CORE_NULL_BACKEND_H
