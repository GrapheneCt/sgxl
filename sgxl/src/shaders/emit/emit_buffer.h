#ifndef SGXL_SHADERS_EMIT_EMIT_BUFFER_H
#define SGXL_SHADERS_EMIT_EMIT_BUFFER_H

#include "shaders/shader_types.h"

// sgxl program emit layer - a GPU-visible byte buffer the layer writes code into.
//
// One instance represents one backend-supplied heap (vertex USSE, fragment USSE, vertex
// PDS, fragment PDS, shared buffer). Allocations are monotonic (bump); the
// GPU address of an allocation is m_gpuBase + byteOffset. The same buffer object is used
// on the host (unit tests pass malloc'd memory with a synthetic GPU base) and on the
// device (the backend passes the mapped heap mirror and its device address).

namespace sgxl {
namespace emit {

static const uint32_t kInvalidBufferOffset = 0xFFFFFFFFu;

class CodeBuffer
{
public:

	CodeBuffer();
	~CodeBuffer();

	void initialize(uint8_t *cpuBase, uint32_t size, GpuAddress gpuBase);
	void reset();

	bool isValid() const;
	uint8_t *data() const;
	uint32_t size() const;
	uint32_t used() const;
	GpuAddress gpuBase() const;

	// Reserves size bytes aligned to alignment; returns the byte offset or
	// kInvalidBufferOffset when the buffer is full/not initialized. The reserved bytes
	// are zeroed so emitted images are deterministic.
	uint32_t reserve(uint32_t size, uint32_t alignment);

	uint8_t *bytesAt(uint32_t offset) const;
	uint32_t *wordsAt(uint32_t offset) const;
	GpuAddress addressAt(uint32_t offset) const;

	// Truncates the buffer used size to offset (used after a firmware builder wrote a
	// variable-length program into a maximum-size reservation). Fails if offset is not
	// aligned down from the current used size.
	bool commitTo(uint32_t offset);

	// Writes 32-bit words at offset (bounds checked).
	bool writeWords(uint32_t offset, const uint32_t *words, uint32_t wordCount);
	// Writes the 8-byte USSE instruction pairs at offset.
	bool writeInstructions(uint32_t offset, const uint64_t *instructions,
		uint32_t instructionCount);

private:

	uint8_t *m_cpuBase;
	uint32_t m_size;
	uint32_t m_used;
	GpuAddress m_gpuBase;
	uint32_t m_initialized;
};

// Small local word sink for the emit helpers that build a fixed-size instruction
// sequence before it is placed (blend/output-format dry runs). Never allocated.
struct WordSink
{
	uint32_t *m_words;
	uint32_t m_capacityWords;
	uint32_t m_countWords;

	void initialize(uint32_t *words, uint32_t capacityWords);
	void reset();
	bool write(uint32_t word);
	bool writePair(uint32_t word0, uint32_t word1);
	uint32_t count() const;
};

} // namespace emit
} // namespace sgxl

#endif // SGXL_SHADERS_EMIT_EMIT_BUFFER_H
