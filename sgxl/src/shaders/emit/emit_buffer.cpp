#include "shaders/emit/emit_buffer.h"

namespace sgxl {
namespace emit {

CodeBuffer::CodeBuffer() :
	m_cpuBase(0),
	m_size(0),
	m_used(0),
	m_gpuBase(0),
	m_initialized(0)
{
}

CodeBuffer::~CodeBuffer()
{
}

void CodeBuffer::initialize(uint8_t *cpuBase, uint32_t size, GpuAddress gpuBase)
{
	m_cpuBase = cpuBase;
	m_size = cpuBase != 0 ? size : 0;
	m_used = 0;
	m_gpuBase = gpuBase;
	m_initialized = cpuBase != 0 && size != 0 ? 1u : 0u;
}

void CodeBuffer::reset()
{
	m_used = 0;
}

bool CodeBuffer::isValid() const
{
	return m_initialized != 0 && m_cpuBase != 0 && m_size != 0;
}

uint8_t *CodeBuffer::data() const
{
	return m_cpuBase;
}

uint32_t CodeBuffer::size() const
{
	return m_size;
}

uint32_t CodeBuffer::used() const
{
	return m_used;
}

GpuAddress CodeBuffer::gpuBase() const
{
	return m_gpuBase;
}

uint32_t CodeBuffer::reserve(uint32_t size, uint32_t alignment)
{
	if (!isValid())
	{
		return kInvalidBufferOffset;
	}
	if (alignment == 0)
	{
		alignment = 1;
	}

	const uint32_t aligned = (uint32_t)(((uint64_t)m_used + (alignment - 1u))
		& ~((uint64_t)alignment - 1u));
	if (aligned < m_used || size > m_size || aligned > m_size - size)
	{
		return kInvalidBufferOffset;
	}

	m_used = aligned + size;
	zeroMemory(m_cpuBase + aligned, size);
	return aligned;
}

uint8_t *CodeBuffer::bytesAt(uint32_t offset) const
{
	if (!isValid() || offset > m_size)
	{
		return 0;
	}
	return m_cpuBase + offset;
}

bool CodeBuffer::commitTo(uint32_t offset)
{
	if (!isValid() || offset > m_used)
	{
		return false;
	}
	m_used = offset;
	return true;
}

uint32_t *CodeBuffer::wordsAt(uint32_t offset) const
{
	return (uint32_t *)bytesAt(offset);
}

GpuAddress CodeBuffer::addressAt(uint32_t offset) const
{
	return m_gpuBase + offset;
}

bool CodeBuffer::writeWords(uint32_t offset, const uint32_t *words, uint32_t wordCount)
{
	if (!isValid() || words == 0)
	{
		return false;
	}
	const uint64_t end = (uint64_t)offset + (uint64_t)wordCount * 4u;
	if (offset > m_size || end > m_size)
	{
		return false;
	}
	copyMemory(m_cpuBase + offset, words, wordCount * 4u);
	return true;
}

bool CodeBuffer::writeInstructions(uint32_t offset, const uint64_t *instructions,
	uint32_t instructionCount)
{
	return writeWords(offset, (const uint32_t *)instructions, instructionCount * 2u);
}

void WordSink::initialize(uint32_t *words, uint32_t capacityWords)
{
	m_words = words;
	m_capacityWords = words != 0 ? capacityWords : 0;
	m_countWords = 0;
}

void WordSink::reset()
{
	m_countWords = 0;
}

bool WordSink::write(uint32_t word)
{
	if (m_words == 0 || m_countWords >= m_capacityWords)
	{
		return false;
	}
	m_words[m_countWords++] = word;
	return true;
}

bool WordSink::writePair(uint32_t word0, uint32_t word1)
{
	// Pairs are USSE instructions: never leave half an instruction in the sink when capacity
	// runs out (callers treat a false return as "nothing was written").
	if (m_words == 0 || m_countWords + 2u > m_capacityWords)
	{
		return false;
	}
	m_words[m_countWords++] = word0;
	m_words[m_countWords++] = word1;
	return true;
}

uint32_t WordSink::count() const
{
	return m_countWords;
}

} // namespace emit
} // namespace sgxl
