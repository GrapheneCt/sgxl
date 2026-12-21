#ifndef SGXL_BACKEND_COMMAND_STREAM_H
#define SGXL_BACKEND_COMMAND_STREAM_H

#include "backend/streams/stream_sink.h"
#include "backend/streams/vdm_encoder.h"
#include "utils/common_types.h"

// sgxl::CommandStream - VDM/TA command-stream builder, job ring bookkeeping and high-water
// tracking. No GPU calls live here: words go to a WordSink owned by the driver integration,
// and submission of SGXKickTA records is done by the driver.
//
// Model (docs/recon/07 sections 1.2, 2.3, 5.2):
//  - one frame is a sequence of jobs; a job is one VDM command stream terminated by a
//    Terminate command and submitted as one SGXKickTA,
//  - jobs are independent chunks, so a frame that does not fit one stream is split into
//    several jobs (job splitting) instead of corrupting the ring,
//  - the official sync model is the fragment/vertex notification written by the GPU; a
//    job carries the notification/status slots it updates (see notify.h),
//  - high-water marks warn before a job has to be split.
//
// Encoders write through the sink; reserve()/getWriteOffsetBytes() are kept for callers
// that emit custom words directly.

namespace sgxl
{

class Driver;

struct CommandStreamConfig
{
	uint32_t m_size;              // bytes available in the sink (0 = query the sink)
	uint32_t m_alignment;         // word alignment of the sink base (informational)
	const char *m_name;
	uint32_t m_maxJobsPerFrame;   // 0 = 32
	uint32_t m_highWaterWords;    // 0 = 3/4 of the sink capacity
};

// One submitted-or-pending job. Word offsets are relative to the sink base.
struct CommandJob
{
	uint32_t m_startWord;
	uint32_t m_endWord;
	uint32_t m_flags;
	uint32_t m_submitted;
};

enum CommandJobFlags : uint32_t
{
	kJobFlagFirstInFrame = 1u << 0,
	kJobFlagLastInFrame = 1u << 1,
	kJobFlagTerminated = 1u << 2,
	kJobFlagHighWater = 1u << 3
};

class CommandStream
{
public:

	static const uint32_t kg_maxJobsPerFrame = 32;

	bool initialize(streams::WordSink &sink, const CommandStreamConfig &config);
	bool initialize(Driver &driver, const CommandStreamConfig &config); // legacy stub
	void terminate();

	bool isInitialized() const;
	streams::WordSink *getSink();
	streams::VdmEncoder &getEncoder();

	void beginFrame();
	bool endFrame();

	// Job lifecycle. beginJob() records the start of a command stream; the caller writes
	// its commands (including the final Terminate) and calls endJob(). Returns false when
	// the job limit is reached (the caller must split work across frames or grow buffers).
	bool beginJob(uint32_t flags);
	bool endJob();

	bool isJobOpen() const;
	uint32_t getJobCount() const;
	const CommandJob *getJob(uint32_t index) const;

	// Raw word reservation (legacy API); fails on sink exhaustion and raises high-water.
	uint32_t *reserve(uint32_t words);
	uint32_t getWriteOffsetBytes() const;

	// Sink wrap: called by the driver before a new frame when the ring restarts at zero.
	// The current implementation requires the sink to be reset externally; this records
	// the event and clears per-frame job state.
	void notifySinkReset();

	// High-water accounting (words).
	uint32_t getHighWaterWords() const;
	uint32_t getCapacityWords() const;
	uint32_t getUsedWords() const;
	bool hasHighWaterBeenHit() const;

	// Legacy submission stub: the driver integration implements SGXKickTA submission and
	// consumes the CommandJob records produced by this class.
	bool kick();

	uint32_t getGpuBase() const;
	uint32_t getSize() const;

	// DEBUG self checks (host-testable through LinearWordSink). Returns failure count.
	static uint32_t runSelfChecks();

private:

	streams::WordSink *m_sink;
	streams::VdmEncoder m_encoder;
	uint32_t m_state;
	uint32_t m_capacityWords;
	uint32_t m_highWaterWords;
	uint32_t m_maxJobsPerFrame;
	uint32_t m_frameActive;
	uint32_t m_jobActive;
	uint32_t m_highWaterHit;
	CommandJob m_jobs[kg_maxJobsPerFrame];
	uint32_t m_jobCount;
	GpuAddress m_gpuBase;
};

} // namespace sgxl

#endif // SGXL_BACKEND_COMMAND_STREAM_H
