#include "dbg.h"
#include "utils/options.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#if defined(SGXL_DEBUG)
#include <libdbg.h>
#endif

namespace sgxl {
namespace dbg {

namespace {

// Optional file log (compile-time SGXL_OPTION_FILE_LOG_ENABLE + runtime SgxlOptions.log_path).
#ifdef SGXL_OPTION_FILE_LOG_ENABLE
static const uint32_t kg_maxLogPathLength = 255u;
static char s_logPath[kg_maxLogPathLength + 1u];
static FILE *s_logFile = 0;
#endif

// Keeps the "unimplemented" reports deduplicated without allocating.
static const uint32_t kg_maxReported = 128;
static const char *s_reported[kg_maxReported];
static uint32_t s_reportedCount = 0;

#ifdef SGXL_OPTION_LOG_ENABLE
// Optional ring-buffer log sink configured through SgxlOptions::log_buffer/log_buffer_size.
// State stays module-global: one library, one sink. The storage belongs to the application
// and is never freed or cleared by the library. Writes go directly into the caller's buffer
// (no internal staging, no flush/drain call); once full, the oldest bytes are overwritten.
static char *s_logBuffer = 0;
static uint32_t s_logBufferSize = 0;
static uint32_t s_logBufferHead = 0;
static uint32_t s_logBufferUsed = 0;

void appendToLogBuffer(const char *text, uint32_t length)
{
	if (s_logBuffer == 0 || s_logBufferSize == 0 || text == 0 || length == 0)
	{
		return;
	}
	if (length > s_logBufferSize)
	{
		text += length - s_logBufferSize;
		length = s_logBufferSize;
	}
	for (uint32_t i = 0; i < length; i++)
	{
		if (s_logBufferUsed < s_logBufferSize)
		{
			const uint32_t tail = (s_logBufferHead + s_logBufferUsed) % s_logBufferSize;
			s_logBuffer[tail] = text[i];
			s_logBufferUsed++;
		}
		else
		{
			// Full ring: overwrite the oldest byte and advance the head.
			s_logBuffer[s_logBufferHead] = text[i];
			s_logBufferHead = (s_logBufferHead + 1u) % s_logBufferSize;
		}
	}
}
#endif

// Guards the one-time sink initialization (vglInit/sgxlConfigure is the natural place).
static uint32_t s_initialized = 0;
static Level s_minimumLevel = kInfo;

#if defined(SGXL_DEBUG)
// Per-file level overrides (debug builds only). Fixed storage: no allocation, tiny scan.
static const uint32_t kg_maxFileRules = 8;
struct FileLevelRule
{
	char m_pattern[48];
	Level m_level;
};
static FileLevelRule s_fileRules[kg_maxFileRules];
static uint32_t s_fileRuleCount = 0;

#if defined(SGXL_OPTION_LOG_ENABLE) || defined(SGXL_OPTION_FILE_LOG_ENABLE)
bool fileRuleAllowed(const char *file, Level level)
{
	if (file == 0)
	{
		return true;
	}
	for (uint32_t i = 0; i < s_fileRuleCount; i++)
	{
		if (strstr(file, s_fileRules[i].m_pattern) != 0)
		{
			return level >= s_fileRules[i].m_level;
		}
	}
	return level >= s_minimumLevel;
}
#endif
#endif

} // namespace

void configureLogBuffer(void *buffer, uint32_t sizeBytes)
{
#ifdef SGXL_OPTION_LOG_ENABLE
	// Both fields must be non-zero: a NULL pointer or a zero size selects the UART sink.
	if (buffer == 0 || sizeBytes == 0u)
	{
		s_logBuffer = 0;
		s_logBufferSize = 0u;
	}
	else
	{
		s_logBuffer = (char *)buffer;
		s_logBufferSize = sizeBytes;
	}
	s_logBufferHead = 0u;
	s_logBufferUsed = 0u;
#else
	SGXL_UNUSED(buffer);
	SGXL_UNUSED(sizeBytes);
#endif
}

void configureLogPath(const char *path)
{
#ifdef SGXL_OPTION_FILE_LOG_ENABLE
	if (s_logFile)
	{
		fclose(s_logFile);
		s_logFile = 0;
	}
	s_logPath[0] = 0;
	if (path != 0 && path[0] != 0)
	{
		const size_t length = strlen(path);
		if (length <= kg_maxLogPathLength)
		{
			memcpy(s_logPath, path, length + 1u);
			s_logFile = fopen(s_logPath, "w");
			if (s_logFile != 0)
			{
				// Diagnostic filesystem write: always identify the file and path in the log.
				warnFileWrite(s_logPath, "diagnostic file log");
			}
		}
	}
#else
	SGXL_UNUSED(path);
#endif
}

void initialize()
{
	if (s_initialized != 0)
	{
		return;
	}
	s_initialized = 1;

#if defined(SGXL_DEBUG) && (defined(SGXL_OPTION_LOG_ENABLE) || defined(SGXL_OPTION_FILE_LOG_ENABLE))
	sceDbgSetMinimumLogLevel(SCE_DBG_LOG_LEVEL_INFO);
#endif
}

void shutdown()
{
#ifdef SGXL_OPTION_FILE_LOG_ENABLE
	if (s_logFile)
	{
		fclose(s_logFile);
		s_logFile = 0;
	}
#endif
	s_initialized = 0;
}

void setMinimumLevel(Level level)
{
	s_minimumLevel = level;
#if defined(SGXL_DEBUG) && (defined(SGXL_OPTION_LOG_ENABLE) || defined(SGXL_OPTION_FILE_LOG_ENABLE))
	int32_t severity = SCE_DBG_LOG_LEVEL_INFO;
	switch (level)
	{
	case kTrace: severity = SCE_DBG_LOG_LEVEL_TRACE; break;
	case kDebug: severity = SCE_DBG_LOG_LEVEL_DEBUG; break;
	case kInfo: severity = SCE_DBG_LOG_LEVEL_INFO; break;
	case kWarning: severity = SCE_DBG_LOG_LEVEL_WARNING; break;
	case kError: severity = SCE_DBG_LOG_LEVEL_ERROR; break;
	}
	sceDbgSetMinimumLogLevel(severity);
#else
	SGXL_UNUSED(level);
#endif
}

Level getMinimumLevel()
{
	return s_minimumLevel;
}

#if defined(SGXL_DEBUG)
bool addFileLevelRule(const char *fileSubstring, Level level)
{
	if (fileSubstring == 0 || fileSubstring[0] == 0 || s_fileRuleCount >= kg_maxFileRules)
	{
		return false;
	}
	const size_t length = strlen(fileSubstring);
	if (length >= sizeof(s_fileRules[0].m_pattern))
	{
		return false;
	}
	FileLevelRule &rule = s_fileRules[s_fileRuleCount++];
	memset(rule.m_pattern, 0, sizeof(rule.m_pattern));
	memcpy(rule.m_pattern, fileSubstring, length);
	rule.m_level = level;
	return true;
}

void clearFileLevelRules()
{
	s_fileRuleCount = 0;
}
#endif // SGXL_DEBUG

#if defined(SGXL_OPTION_LOG_ENABLE) || defined(SGXL_OPTION_FILE_LOG_ENABLE)
void log(Level level, const char *file, int32_t line, const char *component,
	const char *format, ...)
{
	// Filter before formatting: the UART link is slow and formatting thousands of skipped
	// lines costs measurable frame time.
#if defined(SGXL_DEBUG)
	if (!fileRuleAllowed(file, level))
	{
		return;
	}
#else
	if (level < s_minimumLevel)
	{
		return;
	}
#endif

#ifdef SGXL_OPTION_LOG_ENABLE
	const bool uartRingEnabled = true;
#else
	const bool uartRingEnabled = false;
#endif
#ifdef SGXL_OPTION_FILE_LOG_ENABLE
	const bool fileSink = s_logFile != 0;
#else
	const bool fileSink = false;
#endif
	if (!uartRingEnabled && !fileSink)
	{
		// Only possible when built with FILE_LOG_ENABLE alone and log_path is unset/invalid:
		// there is no sink to write to.
		return;
	}

	char buffer[1024];
	va_list args;
	va_start(args, format);
	vsnprintf(buffer, sizeof(buffer), format, args);
	va_end(args);

#ifdef SGXL_OPTION_LOG_ENABLE
	const bool ringSink = s_logBuffer != 0 && s_logBufferSize != 0u;
	if (ringSink)
	{
		// Ring sink selected: write the formatted line directly into the caller's buffer
		// (raw bytes, newline terminated). No UART output.
		appendToLogBuffer(buffer, (uint32_t)strlen(buffer));
		appendToLogBuffer("\n", 1u);
	}
	else
	{
#if defined(SGXL_DEBUG)
		int32_t severity = SCE_DBG_LOG_LEVEL_TRACE;
		switch (level)
		{
		case kTrace: severity = SCE_DBG_LOG_LEVEL_TRACE; break;
		case kDebug: severity = SCE_DBG_LOG_LEVEL_DEBUG; break;
		case kInfo: severity = SCE_DBG_LOG_LEVEL_INFO; break;
		case kWarning: severity = SCE_DBG_LOG_LEVEL_WARNING; break;
		case kError: severity = SCE_DBG_LOG_LEVEL_ERROR; break;
		default: break;
		}
		sceDbgLoggingHandler(file, line, severity, component, "%s", buffer);
#else
		// Release builds with LOG_ENABLE: UART sink through the C runtime stdout.
		SGXL_UNUSED(file);
		SGXL_UNUSED(line);
		SGXL_UNUSED(component);
		printf("%s\n", buffer);
		fflush(stdout);
#endif
	}
#endif // SGXL_OPTION_LOG_ENABLE

#ifdef SGXL_OPTION_FILE_LOG_ENABLE
	// Optional file sink: in addition to the UART/ring path when both options are enabled, or
	// the only sink when built with FILE_LOG_ENABLE alone and log_path is valid.
	if (fileSink)
	{
		fprintf(s_logFile, "[%d] %s: %s\n", (int32_t)level, component, buffer);
		fflush(s_logFile);
	}
#endif
}
#endif // SGXL_OPTION_LOG_ENABLE || SGXL_OPTION_FILE_LOG_ENABLE

bool assertFailed(const char *file, int32_t line, const char *condition)
{
#if defined(SGXL_DEBUG)
	sceDbgAssertionHandler(file, line, true, "sgxl", "assertion failed: %s", condition);
#else
	SGXL_UNUSED(file);
	SGXL_UNUSED(line);
	SGXL_UNUSED(condition);
#endif
	return false;
}

void unimplemented(const char *name)
{
	for (uint32_t i = 0; i < s_reportedCount; i++)
	{
		if (s_reported[i] == name)
		{
			return;
		}
	}

	if (s_reportedCount < kg_maxReported)
	{
		s_reported[s_reportedCount] = name;
		s_reportedCount++;
	}

#if defined(SGXL_DEBUG) && (defined(SGXL_OPTION_LOG_ENABLE) || defined(SGXL_OPTION_FILE_LOG_ENABLE))
	log(kDebug, __FILE__, __LINE__, "sgxl", "unimplemented entry point: %s", name);
#endif
}

uint32_t getUnimplementedCount()
{
	return s_reportedCount;
}

} // namespace dbg
} // namespace sgxl

namespace sgxl {
namespace dbg {

void warnFileWrite(const char *path, const char *what)
{
	const char *safePath = path != 0 ? path : "(null)";
	const char *safeWhat = what != 0 ? what : "diagnostic file";
#if defined(SGXL_OPTION_LOG_ENABLE) || defined(SGXL_OPTION_FILE_LOG_ENABLE)
	sgxl::dbg::log(sgxl::dbg::kWarning, __FILE__, __LINE__, "sgxl",
		"sgxl: diagnostic filesystem write: '%s' (%s)", safePath, safeWhat);
#else
	// Logging is compiled out in this build; still emit the warning so a diagnostic write is
	// never silent (opt-in diagnostic features only).
	printf("sgxl: diagnostic filesystem write: '%s' (%s)\n", safePath, safeWhat);
	fflush(stdout);
#endif
}

} // namespace dbg
} // namespace sgxl
