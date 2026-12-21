#include "backend/command_stream.h"

#include "backend/driver.h"
#include "utils/dbg.h"

namespace sgxl
{

namespace
{

void zeroJobs(CommandJob *jobs, uint32_t count)
{
	for (uint32_t i = 0; i < count; i++)
	{
		jobs[i].m_startWord = 0;
		jobs[i].m_endWord = 0;
		jobs[i].m_flags = 0;
		jobs[i].m_submitted = 0;
	}
}

} // namespace

bool CommandStream::initialize(streams::WordSink &sink, const CommandStreamConfig &config)
{
	m_sink = &sink;
	m_state = 1;

	m_capacityWords = sink.getCapacityWords();
	if (config.m_size != 0)
	{
		const uint32_t requestedWords = config.m_size / sizeof(uint32_t);
		if (requestedWords < m_capacityWords)
		{
			m_capacityWords = requestedWords;
		}
	}

	if (m_capacityWords < 16)
	{
		SGXL_LOG_ERROR("sgxl::CommandStream: sink too small (%u words)", m_capacityWords);
		m_state = 0;
		return false;
	}

	m_highWaterWords = config.m_highWaterWords != 0 ? config.m_highWaterWords :
		(m_capacityWords / 4u) * 3u;
	if (m_highWaterWords >= m_capacityWords)
	{
		m_highWaterWords = m_capacityWords - 1u;
	}

	m_maxJobsPerFrame = config.m_maxJobsPerFrame != 0 ? config.m_maxJobsPerFrame :
		kg_maxJobsPerFrame;
	if (m_maxJobsPerFrame > kg_maxJobsPerFrame)
	{
		m_maxJobsPerFrame = kg_maxJobsPerFrame;
	}

	m_frameActive = 0;
	m_jobActive = 0;
	m_highWaterHit = 0;
	m_jobCount = 0;
	m_gpuBase = sink.getGpuAddress(0);
	zeroJobs(m_jobs, kg_maxJobsPerFrame);

#if defined(SGXL_DEBUG)
	const uint32_t failures = runSelfChecks();
	if (failures != 0)
	{
		SGXL_LOG_ERROR("sgxl::CommandStream: self checks failed (%u)", failures);
		m_state = 0;
		return false;
	}
#endif

	return true;
}

bool CommandStream::initialize(Driver &driver, const CommandStreamConfig &config)
{
	SGXL_UNUSED(driver);
	SGXL_UNUSED(config);
	m_sink = 0;
	m_state = 0;
	SGXL_LOG_WARN("sgxl::CommandStream: needs a WordSink bound by the WP1 driver");
	return false;
}

void CommandStream::terminate()
{
	m_sink = 0;
	m_state = 0;
	m_capacityWords = 0;
	m_highWaterWords = 0;
	m_maxJobsPerFrame = 0;
	m_frameActive = 0;
	m_jobActive = 0;
	m_highWaterHit = 0;
	m_jobCount = 0;
	m_gpuBase = kInvalidGpuAddress;
	zeroJobs(m_jobs, kg_maxJobsPerFrame);
}

bool CommandStream::isInitialized() const
{
	return m_state != 0 && m_sink != 0;
}

streams::WordSink *CommandStream::getSink()
{
	return m_sink;
}

streams::VdmEncoder &CommandStream::getEncoder()
{
	return m_encoder;
}

void CommandStream::beginFrame()
{
	if (m_state == 0)
	{
		return;
	}

	if (m_jobActive != 0)
	{
		SGXL_LOG_WARN("sgxl::CommandStream: beginFrame with an open job");
	}

	m_frameActive = 1;
	m_jobActive = 0;
	m_jobCount = 0;
	zeroJobs(m_jobs, kg_maxJobsPerFrame);
}

bool CommandStream::endFrame()
{
	if (m_state == 0 || m_frameActive == 0)
	{
		return false;
	}

	if (m_jobActive != 0)
	{
		SGXL_LOG_ERROR("sgxl::CommandStream: endFrame with an open job");
		return false;
	}

	m_frameActive = 0;
	return true;
}

bool CommandStream::beginJob(uint32_t flags)
{
	if (m_state == 0 || m_frameActive == 0 || m_jobActive != 0)
	{
		return false;
	}

	if (m_jobCount >= m_maxJobsPerFrame)
	{
		SGXL_LOG_ERROR("sgxl::CommandStream: per-frame job limit %u reached",
			m_maxJobsPerFrame);
		return false;
	}

	CommandJob &job = m_jobs[m_jobCount];
	job.m_startWord = m_sink->getUsedWords();
	job.m_endWord = job.m_startWord;
	job.m_flags = flags | (m_jobCount == 0 ? kJobFlagFirstInFrame : 0u);
	job.m_submitted = 0;

	m_jobCount++;
	m_jobActive = 1;
	return true;
}

bool CommandStream::endJob()
{
	if (m_state == 0 || m_jobActive == 0 || m_jobCount == 0)
	{
		return false;
	}

	CommandJob &job = m_jobs[m_jobCount - 1];
	job.m_endWord = m_sink->getUsedWords();
	if (job.m_endWord <= job.m_startWord)
	{
		SGXL_LOG_ERROR("sgxl::CommandStream: empty job");
		return false;
	}

	m_jobActive = 0;
	return true;
}

bool CommandStream::isJobOpen() const
{
	return m_jobActive != 0;
}

uint32_t CommandStream::getJobCount() const
{
	return m_jobCount;
}

const CommandJob *CommandStream::getJob(uint32_t index) const
{
	if (index >= m_jobCount)
	{
		return 0;
	}

	return &m_jobs[index];
}

uint32_t *CommandStream::reserve(uint32_t words)
{
	if (m_state == 0 || m_sink == 0 || words == 0)
	{
		return 0;
	}

	uint32_t *result = m_sink->reserve(words);
	if (result == 0)
	{
		m_highWaterHit = 1;
		return 0;
	}

	if (m_sink->getUsedWords() >= m_highWaterWords)
	{
		m_highWaterHit = 1;
	}

	return result;
}

uint32_t CommandStream::getWriteOffsetBytes() const
{
	if (m_sink == 0)
	{
		return 0;
	}

	return m_sink->getUsedWords() * sizeof(uint32_t);
}

void CommandStream::notifySinkReset()
{
	if (m_jobActive != 0)
	{
		SGXL_LOG_WARN("sgxl::CommandStream: sink reset with an open job");
	}

	m_jobActive = 0;
	m_jobCount = 0;
	m_frameActive = 0;
}

uint32_t CommandStream::getHighWaterWords() const
{
	return m_highWaterWords;
}

uint32_t CommandStream::getCapacityWords() const
{
	return m_capacityWords;
}

uint32_t CommandStream::getUsedWords() const
{
	return m_sink != 0 ? m_sink->getUsedWords() : 0;
}

bool CommandStream::hasHighWaterBeenHit() const
{
	return m_highWaterHit != 0;
}

bool CommandStream::kick()
{
	// Submission is the driver's job: SGXKickTA consumes a filled SGX_KICKTA whose stream base is
	// jobs[i].m_startWord. Keeping this a no-op prevents accidental GPU submission from the
	// pure-encoding layer (docs/recon/07 section 5.2).
	SGXL_LOG_WARN("sgxl::CommandStream::kick: submit through sgxl::Driver (WP1)");
	return false;
}

uint32_t CommandStream::getGpuBase() const
{
	return m_gpuBase;
}

uint32_t CommandStream::getSize() const
{
	return m_capacityWords * sizeof(uint32_t);
}

uint32_t CommandStream::runSelfChecks()
{
#if defined(SGXL_DEBUG)
		// Re-entrancy guard: the checks below initialize temporary instances of this class, whose
	// initialize() runs these checks again in Debug. Without the guard that recurses until the
	// stack overflows (same failure mode DeviceMemory::runSelfChecks documents). Only the
	// outermost call runs the checks; nested calls report success.
	static uint32_t s_selfCheckDepth = 0;
	if (s_selfCheckDepth != 0)
	{
		return 0;
	}
	struct SelfCheckDepthGuard
	{
		explicit SelfCheckDepthGuard(uint32_t &depth) : m_depth(depth) { m_depth++; }
		~SelfCheckDepthGuard() { m_depth--; }
		uint32_t &m_depth;
	} selfCheckDepthGuard(s_selfCheckDepth);

	uint32_t failures = 0;
	uint32_t storage[256];
	streams::LinearWordSink sink;
	if (!sink.initialize(storage, 256, 0x40000000u))
	{
		return 1;
	}

	CommandStream stream;
	CommandStreamConfig config;
	config.m_size = 0;
	config.m_alignment = 4;
	config.m_name = "selfcheck";
	config.m_maxJobsPerFrame = 4;
	config.m_highWaterWords = 128;

	if (!stream.initialize(sink, config))
	{
		return 1;
	}

	stream.beginFrame();
	if (!stream.beginJob(kJobFlagFirstInFrame))
	{
		stream.terminate();
		return 1;
	}

	streams::StateCommand state;
	state.m_pdsAddress = 0x18000100u;
	state.m_pdsDataBytes = 0x30;
	state.m_useAttributeWords = 13;
	state.m_secondary = 0;
	state.m_stateKind = streams::kStateGeneric;
	state.m_lastTask = 0;
	state.m_usePipe = 0;
	state.m_partitions = 1;

	streams::IndexListCommand indexList;
	indexList.m_indexAddress = 0x40000010u;
	indexList.m_indexCount = 3;
	indexList.m_primitiveType = streams::kPrimitiveTriangles;
	indexList.m_indexFormat32 = 0;
	indexList.m_vertexPdsAddress = 0x18000100u;
	indexList.m_maxInputInstances = 16;
	indexList.m_partSize = 7;
	indexList.m_vertexSizeField = 2;
	indexList.m_vertexAdvance = 3;
	indexList.m_useAttributeBytes = 28;
	indexList.m_pdsDataBytes = 0x30;

	if (!stream.getEncoder().writeStateCommand(*stream.getSink(), state) ||
		!stream.getEncoder().writeIndexListCommand(*stream.getSink(), indexList))
	{
		stream.terminate();
		return 1;
	}

	// Terminate state object + terminate command finish the job.
	state.m_lastTask = 1;
	if (!stream.getEncoder().writeTerminateCommand(*stream.getSink(), state))
	{
		stream.terminate();
		return 1;
	}

	if (!stream.endJob() || stream.getJobCount() != 1)
	{
		stream.terminate();
		return 1;
	}

	const CommandJob *job = stream.getJob(0);
	if (job == 0 || job->m_startWord != 0 || job->m_endWord != 11)
	{
		failures++;
	}

	if (!stream.endFrame())
	{
		failures++;
	}

	// High-water: a reservation larger than the remaining space must fail and flag it.
	stream.beginFrame();
	if (!stream.beginJob(0))
	{
		failures++;
	}

	if (stream.reserve(250) != 0)
	{
		failures++;
	}

	if (!stream.hasHighWaterBeenHit())
	{
		failures++;
	}

	if (!stream.endJob() && stream.getJob(0) != 0)
	{
		failures++;
	}

	stream.endFrame();

	// Job limit: the fifth job of a frame must be rejected.
	stream.beginFrame();
	for (uint32_t i = 0; i < 4; i++)
	{
		if (!stream.beginJob(0))
		{
			failures++;
		}

		if (stream.reserve(1) == 0)
		{
			failures++;
		}

		if (!stream.endJob())
		{
			failures++;
		}
	}

	if (stream.beginJob(0))
	{
		failures++;
	}

	stream.endFrame();
	stream.terminate();
	return failures;
#else
	return 0;
#endif
}

} // namespace sgxl
