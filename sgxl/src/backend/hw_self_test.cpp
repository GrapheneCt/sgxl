#include "backend/hw_self_test.h"

#include "backend/command_stream.h"
#include "backend/memory.h"
#include "backend/notify.h"
#include "backend/render_target.h"
#include "backend/rt_layout.h"
#include "backend/streams/background.h"
#include "backend/streams/code_ref.h"
#include "backend/streams/kick_builder.h"
#include "backend/streams/vdm_encoder.h"
#include "utils/dbg.h"

namespace sgxl
{

uint32_t runHardwareLayerSelfChecks()
{
#if defined(SGXL_DEBUG)
	uint32_t failures = 0;

	failures += DeviceMemory::runSelfChecks();
	// The layout/RT self-checks include deliberate negative cases; their expected
	// rejections must not be logged as runtime errors.
	setRtLayoutValidationQuiet(true);
	failures += runRtLayoutSelfChecks();
	failures += streams::runCodeRefSelfChecks();
	failures += streams::BackgroundObjectBuilder::runSelfChecks();
	failures += streams::VdmEncoder::runSelfChecks();
	failures += CommandStream::runSelfChecks();
	failures += streams::runKickBuilderSelfChecks();
	failures += NotificationPool::runSelfChecks();
	failures += RenderTarget::runSelfChecks();
	setRtLayoutValidationQuiet(false);

	if (failures == 0)
	{
		SGXL_LOG_INFO("sgxl: hardware-layer self checks passed");
	}
	else
	{
		SGXL_LOG_ERROR("sgxl: hardware-layer self checks failed (%u)", failures);
	}

	return failures;
#else
	return 0;
#endif
}

} // namespace sgxl
