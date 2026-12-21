#include "core/backend_install.h"

#include "sgxl/sgxl_ext.h"

namespace sgxl {

BackendInstallResult installBackendOrFallback(const BackendInstallRequest &request,
	const BackendConfig &config)
{
	BackendInstallResult result;
	result.m_activeBackend = request.m_fallbackBackend;
	result.m_activeInitialized = 0;
	result.m_usingFallback = 1;
	result.m_requestedShutdown = 0;
	result.m_lastError = SGXL_ERROR_BACKEND;

	const bool requestedIsReal = request.m_requestedBackend != 0
		&& request.m_requestedBackend != request.m_fallbackBackend;

	if (requestedIsReal && request.m_driverReady != 0 && request.m_requestedInitialized != 0)
	{
		result.m_activeBackend = request.m_requestedBackend;
		result.m_activeInitialized = 1;
		result.m_usingFallback = 0;
		result.m_lastError = SGXL_ERROR_NONE;
		return result;
	}

	if (requestedIsReal && request.m_requestedAttempted != 0)
	{
		// Initialization was attempted but did not succeed: tear the partially
		// initialized backend down before installing the fallback. Backend shutdown()
		// must be safe in this state (failure-safe teardown contract).
		request.m_requestedBackend->shutdown();
		result.m_requestedShutdown = 1;
	}

	result.m_usingFallback = 1;
	if (request.m_fallbackBackend == 0)
	{
		result.m_activeBackend = 0;
		result.m_activeInitialized = 0;
		return result;
	}

	result.m_activeBackend = request.m_fallbackBackend;
	if (request.m_fallbackInitialized != 0)
	{
		result.m_activeInitialized = 1;
	}
	else if (request.m_requestedAttempted != 0 && !requestedIsReal)
	{
		// The caller already initialized the fallback (requested == fallback path).
		result.m_activeInitialized = request.m_requestedInitialized != 0 ? 1u : 0u;
	}
	else
	{
		result.m_activeInitialized = request.m_fallbackBackend->initialize(config) ? 1u : 0u;
	}
	return result;
}

} // namespace sgxl
