#ifndef SGXL_UTILS_TIME_H
#define SGXL_UTILS_TIME_H

#include "common_types.h"

// Timing helpers.
//
// All timings use the Vita process timer (sceKernelGetProcessTimeWide), which is in
// microseconds and does not advance while the process/system is suspended. That makes
// it the right clock for frame timing and profiling: a suspend/resume does not show up
// as a huge frame delta.

namespace sgxl {
namespace time {

// Process time in microseconds (stops during process/system suspend).
uint64_t getProcessTimeUs();

// Cheap low 32 bits of the process timer; wraps every ~71 minutes, useful for
// relative measurements only.
uint32_t getProcessTimeLow();

// One-shot stopwatch.
class ProcessTimer
{
public:

	ProcessTimer();

	void reset();
	uint64_t getElapsedUs() const;
	float getElapsedSeconds() const;

private:

	uint64_t m_startUs;
};

// Frame timing helper: beginFrame()/endFrame() per frame, with a smoothed frame delta.
class FrameTimer
{
public:

	FrameTimer();

	void reset();
	void beginFrame();
	void endFrame();

	uint64_t getFrameCount() const;
	uint64_t getFrameTimeUs() const;
	float getDeltaSeconds() const;
	float getFramesPerSecond() const;

private:

	static const uint32_t kg_smoothingWindow = 16;

	uint64_t m_lastFrameUs;
	uint64_t m_frameTimeUs;
	float m_deltaSeconds;
	float m_smoothedDeltaSeconds;
	uint64_t m_frameCount;
};

} // namespace time
} // namespace sgxl

#endif // SGXL_UTILS_TIME_H
