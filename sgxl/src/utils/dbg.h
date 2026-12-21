#ifndef SGXL_UTILS_DBG_H
#define SGXL_UTILS_DBG_H

#include "common_types.h"
#include "utils/options.h"

// Debug/testing helpers.
//
// * Two independent compile-time options enable logging:
//     SGXL_OPTION_LOG_ENABLE      - UART / user ring-buffer sink path (and SGXL_LOG_* macros).
//     SGXL_OPTION_FILE_LOG_ENABLE - file-log path via SgxlOptions::log_path (and SGXL_LOG_*
//                                   macros). With FILE_LOG_ENABLE alone, lines go only to the
//                                   file when log_path is valid; both options together write to
//                                   the UART/ring path AND the file.
//   If both are 0, every SGXL_LOG_* macro is ((void)0) and the logging implementation is
//   compiled out entirely. Defaults: 0/0 (project Debug config sets LOG_ENABLE=1).
// * Runtime sink selection: SgxlOptions::log_buffer + log_buffer_size both valid => internal
//   ring buffer writing directly into the caller's buffer (no flush/drain needed); otherwise
//   UART (libdbg in Debug builds, stdout in Release builds). When built with
//   SGXL_OPTION_FILE_LOG_ENABLE and SgxlOptions::log_path is valid, lines are also written to
//   that file and a WARN line with the path is emitted before use.
// * Debug assertions use libdbg; Debug builds also support per-file level rules.
// * The initial log level comes from SgxlOptionsExt::log_level (default info); per-file rules
//   are configured through sgxlSetLogLevelFile().

namespace sgxl {
namespace dbg {

enum Level
{
	kTrace = 0,
	kDebug,
	kInfo,
	kWarning,
	kError
};

// Formats and emits a log line to the current sink (libdbg in Debug builds).
void log(Level level, const char *file, int32_t line, const char *component,
	const char *format, ...);

// Reports a failed assertion through libdbg. Returns false so callers can chain.
bool assertFailed(const char *file, int32_t line, const char *condition);

// Reports a call to an entry point that is not implemented yet. Each unique function
// name is reported once per process to keep the debug channel readable.
void unimplemented(const char *name);

// Initializes the debug backend (log level, optional file log) and the matching
// shutdown. Called from the module lifecycle, never per frame.
void initialize();
void shutdown();

// Runtime log level. Debug builds default to kInfo; lower it to kDebug/kTrace only for
// focused debugging (the UART link is slow, so debug-level logs noticeably slow apps).
void setMinimumLevel(Level level);
Level getMinimumLevel();

// Internal: install/clear the ring-buffer sink from SgxlOptions::log_buffer/log_buffer_size
// (called once by sgxlConfigure). Both pointer and size must be non-zero; otherwise the
// UART sink is selected. Log lines are written directly into the caller's buffer; no drain
// or flush call exists.
void configureLogBuffer(void *buffer, uint32_t sizeBytes);
// Internal: install/clear the optional file-log path from SgxlOptions::log_path (called by
// sgxlConfigure). Only effective when SGXL_OPTION_FILE_LOG_ENABLE is enabled; a NULL/empty
// path or an open failure disables the file sink (the UART/ring path, if compiled, still works).
void configureLogPath(const char *path);

#if defined(SGXL_DEBUG)
// Debug-only per-file log level overrides (the UART link is slow, so verbose per-frame
// messages from one subsystem can be muted while the rest stays at the global level).
// pattern = substring of __FILE__; the first matching rule wins. sgxlSetLogLevelFile()
// exposes the same thing to applications in debug builds; release builds compile it out.
bool addFileLevelRule(const char *fileSubstring, Level level);
void clearFileLevelRules();
#endif

// Logs a WARN line identifying a diagnostic filesystem write and the target path. Used by
// every diagnostic dump/log-file writer. If logging is compiled out, falls back to stdout so
// the warning is never silent.
void warnFileWrite(const char *path, const char *what);

// Number of distinct unimplemented entry points reported so far (test hook).
uint32_t getUnimplementedCount();

#if defined(SGXL_OPTION_LOG_ENABLE) || defined(SGXL_OPTION_FILE_LOG_ENABLE)
void log(Level level, const char *file, int32_t line, const char *component,
	const char *format, ...);
#endif

} // namespace dbg
} // namespace sgxl

#if defined(SGXL_OPTION_LOG_ENABLE) || defined(SGXL_OPTION_FILE_LOG_ENABLE)

#define SGXL_LOG_TRACE(...) sgxl::dbg::log(sgxl::dbg::kTrace, __FILE__, __LINE__, "sgxl", __VA_ARGS__)
#define SGXL_LOG_DEBUG(...) sgxl::dbg::log(sgxl::dbg::kDebug, __FILE__, __LINE__, "sgxl", __VA_ARGS__)
#define SGXL_LOG_INFO(...) sgxl::dbg::log(sgxl::dbg::kInfo, __FILE__, __LINE__, "sgxl", __VA_ARGS__)
#define SGXL_LOG_WARN(...) sgxl::dbg::log(sgxl::dbg::kWarning, __FILE__, __LINE__, "sgxl", __VA_ARGS__)
#define SGXL_LOG_ERROR(...) sgxl::dbg::log(sgxl::dbg::kError, __FILE__, __LINE__, "sgxl", __VA_ARGS__)

#else // logging compiled out

#define SGXL_LOG_TRACE(...) ((void)0)
#define SGXL_LOG_DEBUG(...) ((void)0)
#define SGXL_LOG_INFO(...) ((void)0)
#define SGXL_LOG_WARN(...) ((void)0)
#define SGXL_LOG_ERROR(...) ((void)0)

#endif // logging compiled out

#if defined(SGXL_DEBUG)

// SGXL_ASSERT: debug-only, condition is not evaluated in release builds.
#define SGXL_ASSERT(condition) \
	do \
	{ \
		if (!(condition)) \
		{ \
			sgxl::dbg::assertFailed(__FILE__, __LINE__, #condition); \
		} \
	} while (0)

// SGXL_VERIFY: condition is always evaluated, failure is reported in debug builds.
#define SGXL_VERIFY(condition) \
	do \
	{ \
		if (!(condition)) \
		{ \
			sgxl::dbg::assertFailed(__FILE__, __LINE__, #condition); \
		} \
	} while (0)

#else // SGXL_DEBUG

#define SGXL_ASSERT(condition) ((void)0)
#define SGXL_VERIFY(condition) ((void)(condition))

#endif // SGXL_DEBUG

#endif // SGXL_UTILS_DBG_H
