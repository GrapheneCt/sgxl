#include "backend/streams/stream_sink.h"

namespace sgxl
{
namespace streams
{

bool LinearWordSink::initialize(uint32_t *words, uint32_t capacityWords, GpuAddress gpuBase)
{
	if (words == 0 || capacityWords == 0)
	{
		return false;
	}

	m_words = words;
	m_capacityWords = capacityWords;
	m_usedWords = 0;
	m_gpuBase = gpuBase;
	return true;
}

void LinearWordSink::reset()
{
	m_usedWords = 0;
}

uint32_t *LinearWordSink::reserve(uint32_t words)
{
	if (m_words == 0 || words > m_capacityWords - m_usedWords)
	{
		return 0;
	}

	uint32_t *result = m_words + m_usedWords;
	m_usedWords += words;
	return result;
}

GpuAddress LinearWordSink::getGpuAddress(const uint32_t *words) const
{
	if (m_words == 0 || words == 0)
	{
		return kInvalidGpuAddress;
	}

	const uint32_t offsetWords = (uint32_t)(words - m_words);
	return m_gpuBase + offsetWords * sizeof(uint32_t);
}

uint32_t LinearWordSink::getCapacityWords() const
{
	return m_capacityWords;
}

uint32_t LinearWordSink::getUsedWords() const
{
	return m_usedWords;
}

} // namespace streams
} // namespace sgxl
