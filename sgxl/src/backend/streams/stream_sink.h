#ifndef SGXL_BACKEND_STREAMS_STREAM_SINK_H
#define SGXL_BACKEND_STREAMS_STREAM_SINK_H

#include "utils/common_types.h"

// sgxl::streams::WordSink - abstract destination for GPU command words.
//
// The command-stream layer encodes VDM/TA words into a sink; it never touches GPU memory
// itself. CommandStream drives a sink owned by the driver integration (linear ring buffer
// mapped to the GPU); host/debug tests use LinearWordSink over a plain array, so every
// encoder can be exercised without hardware.

namespace sgxl
{
namespace streams
{

class WordSink
{
public:

	virtual ~WordSink() {}

	// Reserves 'words' consecutive 32-bit words; returns 0 when the sink cannot grow.
	virtual uint32_t *reserve(uint32_t words) = 0;
	// GPU address of a word previously returned by reserve().
	virtual GpuAddress getGpuAddress(const uint32_t *words) const = 0;
	virtual uint32_t getCapacityWords() const = 0;
	virtual uint32_t getUsedWords() const = 0;
};

// Linear CPU buffer sink (host tests / Debug self checks, and the driver's per-kick VDM
// stream slots).
class LinearWordSink : public WordSink
{
public:

	bool initialize(uint32_t *words, uint32_t capacityWords, GpuAddress gpuBase);
	void reset();

	uint32_t *reserve(uint32_t words) override;
	GpuAddress getGpuAddress(const uint32_t *words) const override;
	uint32_t getCapacityWords() const override;
	uint32_t getUsedWords() const override;

private:

	uint32_t *m_words;
	uint32_t m_capacityWords;
	uint32_t m_usedWords;
	GpuAddress m_gpuBase;
};

} // namespace streams
} // namespace sgxl

#endif // SGXL_BACKEND_STREAMS_STREAM_SINK_H
