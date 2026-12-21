#ifndef SGXL_SAMPLE_CAPTURE_H
#define SGXL_SAMPLE_CAPTURE_H

/*
 * Shared deterministic-capture switch for the ported VitaGL samples.
 *
 * Capture mode is active when either flag file exists:
 *   - ux0:data/sample_capture.txt : shared flag deployed by both the sgxl sample harness and
 *     the real-VitaGL port harness (the real-port harness also writes the reference frames);
 *   - ux0:data/sgxl_dump.txt      : legacy sgxl-only dump flag (kept so existing
 *     sample_*_capture tests and their goldens keep working unchanged).
 *
 * The lookup is cached: the flag files are created before launch and are not expected to
 * change while the app runs, so every module sees the same answer for the whole run.
 *
 * Header-only and dependency-free (stdio only): the same source compiles against the sgxl
 * vgl compatibility layer and against the user's real VitaGL (VITAGL_SAMPLE_REAL_PORT).
 *
 * Usage:
 *   if (sample_capture_active()) { pin pad neutral / fixed delta / fixed pose ... }
 */
#include <stdio.h>

static inline int sample_capture_active(void)
{
	static int cachedState = -1;
	if (cachedState < 0)
	{
		FILE *file = fopen("ux0:data/sample_capture.txt", "rb");
		if (file != NULL)
		{
			fclose(file);
			cachedState = 1;
		}
		else
		{
			file = fopen("ux0:data/sgxl_dump.txt", "rb");
			if (file != NULL)
			{
				fclose(file);
				cachedState = 1;
			}
			else
			{
				cachedState = 0;
			}
		}
	}
	return cachedState;
}

#endif /* SGXL_SAMPLE_CAPTURE_H */
