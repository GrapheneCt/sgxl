#include "backend/pds_templates.h"

#include "utils/dbg.h"

namespace sgxl
{
namespace pds
{

bool TemplateProvider::initialize(const TemplateOps &ops)
{
	m_ops = ops;
	m_state = ops.m_generate != 0 ? 1 : 0;
	if (m_state == 0)
	{
		SGXL_LOG_WARN("sgxl::pds::TemplateProvider: no generator bound (M1b templates "
			"need the custom import stub or the RE'd port, see BACKEND_TODO)");
	}

#if defined(SGXL_DEBUG)
	const uint32_t failures = runSelfChecks();
	if (failures != 0)
	{
		SGXL_LOG_ERROR("sgxl::pds::TemplateProvider: self checks failed (%u)", failures);
		return false;
	}
#endif

	return true;
}

void TemplateProvider::terminate()
{
	m_ops.m_context = 0;
	m_ops.m_generate = 0;
	m_state = 0;
}

bool TemplateProvider::isInitialized() const
{
	return m_state != 0;
}

bool TemplateProvider::get(uint32_t kind, uint32_t variant, const void *parameters,
	uint32_t parametersSize, const uint32_t **words, uint32_t *wordCount) const
{
	if (m_state == 0 || m_ops.m_generate == 0 || kind >= kTemplateCount ||
		words == 0 || wordCount == 0)
	{
		return false;
	}

	return m_ops.m_generate(m_ops.m_context, kind, variant, parameters, parametersSize,
		words, wordCount);
}

bool TemplateProvider::buildStateUpdate(const void *codeRef, uint32_t tileRect,
	uint32_t *outWords, uint32_t outCapacityWords, CommandBlock *block) const
{
	if (m_state == 0 || m_ops.m_buildStateUpdate == 0 || codeRef == 0 ||
		outWords == 0 || outCapacityWords == 0 || block == 0)
	{
		return false;
	}

	return m_ops.m_buildStateUpdate(m_ops.m_context, tileRect, codeRef, outWords,
		outCapacityWords, block);
}

bool TemplateProvider::getFixedProgram(uint32_t programKind, const uint32_t **words,
	uint32_t *wordCount) const
{
	// The fixed clear-path literals are produced by the same generator binding: programKind 0
	// is the 0x40-byte background-object program, 1 is the 0x50-byte empty vertex program.
	if (m_state == 0 || m_ops.m_generate == 0 || words == 0 || wordCount == 0)
	{
		return false;
	}

	return m_ops.m_generate(m_ops.m_context, programKind, 0, 0, 0, words, wordCount);
}

uint32_t TemplateProvider::runSelfChecks()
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

	TemplateProvider provider;
	// A provider without a generator is allowed to initialize (stub state): initialize() returns
	// true, isInitialized() must stay false, and no template may be reported. (Note: this runs in
	// Debug builds from initialize() itself; the re-entrancy guard above keeps the nested
	// initialize() from recursing into these checks.)
	if (!provider.initialize(TemplateOps()))
	{
		failures++;
	}
	if (provider.isInitialized())
	{
		failures++;
	}

	if (provider.get(kTemplateTerminateState, 0, 0, 0, 0, 0))
	{
		failures++;
	}

	if (makeTileRect(0, 0, 959, 543) != 0x1D0010u)
	{
		failures++;
	}

	if (sizeof(GpuPdsProgramConstants) != 16 || sizeof(PdsStateUpdateParams) != 24)
	{
		failures++;
	}

	if (kNidTerminateState != 0xA5E331FAu || kNidPixelEvent != 0xE98914E4u ||
		kNidEndOfTile != 0x53CACDABu || kNidPixelToOff != 0x1A575DFDu ||
		kNidEndOfRender != 0x86FC3202u)
	{
		failures++;
	}

	return failures;
#else
	return 0;
#endif
}

} // namespace pds
} // namespace sgxl
