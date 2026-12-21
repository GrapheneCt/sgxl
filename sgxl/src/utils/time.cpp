#include "time.h"

#include <kernel.h>

namespace sgxl {
namespace time {

uint64_t getProcessTimeUs()
{
	return (uint64_t)sceKernelGetProcessTimeWide();
}

uint32_t getProcessTimeLow()
{
	return (uint32_t)sceKernelGetProcessTimeLow();
}

ProcessTimer::ProcessTimer() :
	m_startUs(getProcessTimeUs())
{
}

void ProcessTimer::reset()
{
	m_startUs = getProcessTimeUs();
}

uint64_t ProcessTimer::getElapsedUs() const
{
	uint64_t now = getProcessTimeUs();
	return now - m_startUs;
}

float ProcessTimer::getElapsedSeconds() const
{
	return (float)getElapsedUs() * 0.000001f;
}

FrameTimer::FrameTimer() :
	m_lastFrameUs(0),
	m_frameTimeUs(0),
	m_deltaSeconds(0.0f),
	m_smoothedDeltaSeconds(0.0f),
	m_frameCount(0)
{
}

void FrameTimer::reset()
{
	m_lastFrameUs = getProcessTimeUs();
	m_frameTimeUs = 0;
	m_deltaSeconds = 0.0f;
	m_smoothedDeltaSeconds = 0.0f;
	m_frameCount = 0;
}

void FrameTimer::beginFrame()
{
	m_lastFrameUs = getProcessTimeUs();
}

void FrameTimer::endFrame()
{
	uint64_t now = getProcessTimeUs();
	m_frameTimeUs = now - m_lastFrameUs;
	m_deltaSeconds = (float)m_frameTimeUs * 0.000001f;
	m_frameCount++;

	// Exponential smoothing; the alpha matches kg_smoothingWindow samples.
	const float alpha = 1.0f / (float)kg_smoothingWindow;
	if (m_frameCount == 1)
	{
		m_smoothedDeltaSeconds = m_deltaSeconds;
	}
	else
	{
		m_smoothedDeltaSeconds += (m_deltaSeconds - m_smoothedDeltaSeconds) * alpha;
	}
}

uint64_t FrameTimer::getFrameCount() const
{
	return m_frameCount;
}

uint64_t FrameTimer::getFrameTimeUs() const
{
	return m_frameTimeUs;
}

float FrameTimer::getDeltaSeconds() const
{
	return m_deltaSeconds;
}

float FrameTimer::getFramesPerSecond() const
{
	if (m_smoothedDeltaSeconds <= 0.0f)
	{
		return 0.0f;
	}
	return 1.0f / m_smoothedDeltaSeconds;
}

} // namespace time
} // namespace sgxl
