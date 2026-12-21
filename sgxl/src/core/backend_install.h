#ifndef SGXL_CORE_BACKEND_INSTALL_H
#define SGXL_CORE_BACKEND_INSTALL_H

#include "backend/backend_api.h"
#include "utils/common_types.h"

// Backend installation policy (host-testable).
//
// The GL library must stay fully functional when the real rendering backend fails to
// initialize: vglInit() still succeeds, the NullBackend fallback serves every
// beginFrame/clear/draw/present/uniform call as a validated no-op, and the failure is
// reported through sgxlGetLastError() (SGXL_ERROR_BACKEND) instead of crashing the
// application. This module implements that policy so host tests can exercise it on a PC
// with fake backends (tests/host/frontend_backend_fallback_test.cpp).
//
// Failure-safe teardown contract: when a real backend initialization was ATTEMPTED and
// failed, the backend's shutdown() is called exactly once before switching to the
// fallback. A backend must therefore implement shutdown() safely for a partially
// initialized state.

namespace sgxl {

struct BackendInstallRequest
{
	IBackend *m_requestedBackend;   // real backend (may be null or the fallback itself)
	IBackend *m_fallbackBackend;    // NullBackend; must be non-null
	uint32_t m_requestedAttempted;  // caller called the backend-specific initialize
	uint32_t m_requestedInitialized; // ... and it returned true
	uint32_t m_driverReady;         // driver/services initialization succeeded
	uint32_t m_fallbackInitialized; // fallback was already initialized by the caller
};

struct BackendInstallResult
{
	IBackend *m_activeBackend;      // never null if m_fallbackBackend was non-null
	uint32_t m_activeInitialized;   // active backend reports initialized
	uint32_t m_usingFallback;       // 1 when the requested backend is not active
	uint32_t m_requestedShutdown;   // 1 when a failed requested backend was torn down
	int32_t m_lastError;            // SGXL_ERROR_NONE / SGXL_ERROR_BACKEND
};

BackendInstallResult installBackendOrFallback(const BackendInstallRequest &request,
	const BackendConfig &config);

} // namespace sgxl

#endif // SGXL_CORE_BACKEND_INSTALL_H
