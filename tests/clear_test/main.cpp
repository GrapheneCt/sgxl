/*
 * clear_test - minimal live-submission test: clear only, no draws.
 *
 * Loads app0:sgxl.suprx (user module list + import stub), brings the library up
 * with vglInit(0), then for 60 frames performs only:
 *     glViewport + glClearColor(<slow RGB cycle>) + glClear(GL_COLOR_BUFFER_BIT)
 *     + vglSwapBuffers(GL_FALSE)
 *
 * There are no draws at all: this exercises the smallest possible production frame
 * (clear job = state job + terminate + kick + present). If a live submission is
 * going to fault, this app isolates it with the simplest job shape.
 *
 * At frames 20 and 50 the presented display buffer is read back on the CPU
 * (sceDisplayGetFrameBuf; display CDRAM is allocated uncached, so the read is
 * coherent with GPU writes) and the sampled frame is verified to be a uniform
 * clear of the expected colour, logged as PASS/FAIL over UART. FPS/gl_errors are
 * printed at the end and the app terminates cleanly through the harness.
 */

#include <kernel.h>
#include <display.h>

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

extern "C"
{
	/* sgxl is a user module in the app folder; the explicit const_cast keeps the
	 * C macro valid under C++11 (string literals are const). */
	SCE_USER_MODULE_LIST(const_cast<char *>("app0:sgxl.suprx"));

	/* SCE libc heap upper limit for this app (name is fixed by the SDK). */
	unsigned int sceLibcHeapSize = 8 * 1024 * 1024;
}

#include <sgxl.h>
#include <sgxl/sgxl_ext.h>

#include "test_app.h"
#include <vitaGL.h>

namespace
{
	const int32_t kg_targetFrames = 60;
	const uint32_t kg_readbackFrameFirst = 20;
	const uint32_t kg_readbackFrameSecond = 50;
	const int32_t kg_displayWidth = 960;
	const int32_t kg_displayHeight = 544;
	const int32_t kg_readbackTolerance = 10;
	const GLfloat kg_pi = 3.14159265358979f;
	const GLfloat kg_colorCycleRadiansPerFrame = (2.0f * kg_pi) / 60.0f;

	/* A8B8G8R8 is stored in memory as byte0=R byte1=G byte2=B byte3=A (opaque red is the
	 * word 0xFF0000FF); logged values use 0xAARRGGBB. */
	uint32_t packArgb(uint8_t alpha, uint8_t red, uint8_t green, uint8_t blue)
	{
		return ((uint32_t)alpha << 24) | ((uint32_t)red << 16) | ((uint32_t)green << 8)
			| (uint32_t)blue;
	}

	int32_t floatToByte(GLfloat value)
	{
		int32_t result = (int32_t)(value * 255.0f + 0.5f);
		if (result < 0)
		{
			result = 0;
		}
		if (result > 255)
		{
			result = 255;
		}
		return result;
	}

	uint32_t argbFromColor(const GLfloat *color)
	{
		return packArgb((uint8_t)floatToByte(color[3]), (uint8_t)floatToByte(color[0]),
			(uint8_t)floatToByte(color[1]), (uint8_t)floatToByte(color[2]));
	}

	uint32_t sampleDisplayPixel(const uint8_t *base, int32_t strideBytes, int32_t x, int32_t y)
	{
		const uint8_t *pixel = base + ((intptr_t)y * (intptr_t)strideBytes)
			+ ((intptr_t)x * 4);
		return packArgb(pixel[3], pixel[0], pixel[1], pixel[2]);
	}

	/* Largest per-channel (R,G,B) difference between a sampled colour and a reference. */
	int32_t maxChannelDiff(uint32_t color, uint32_t reference)
	{
		int32_t maxDiff = 0;
		for (int32_t shift = 0; shift <= 16; shift += 8)
		{
			const int32_t a = (int32_t)((color >> shift) & 0xFFu);
			const int32_t b = (int32_t)((reference >> shift) & 0xFFu);
			const int32_t diff = (a > b) ? (a - b) : (b - a);
			if (diff > maxDiff)
			{
				maxDiff = diff;
			}
		}
		return maxDiff;
	}

	class ClearTestApp : public sgt::TestApp
	{
	protected:

		virtual const char *getAppName(void) const
		{
			return "clear_test";
		}

		virtual int32_t onInitialize(void);
		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec);
		virtual void onShutdown(void);

	private:

		void logVersion(void);
		void logLastError(const char *what);
		void logGlError(const char *what);
		void computeFrameClearColor(uint32_t frameIndex, GLfloat *color);
		void renderClearFrame(uint32_t frameIndex);
		void verifyPresentedBuffer(uint32_t frameIndex);
		void logReadbackSkip(uint32_t frameNumber, const char *reason);
		void finishTest(void);

		bool m_sgxlInitialized;
		uint64_t m_frameTimeSumUsec;
		uint64_t m_readbackPendingAdjustUsec;
		uint32_t m_frameTimeSamples;
		uint32_t m_frameCount;
		uint32_t m_glErrorCount;
		uint32_t m_expectedClearArgb;
	};

	void ClearTestApp::logVersion(void)
	{
		uint32_t version = sgxlGetVersion();
		getLog().info("clear_test: sgxlGetVersion=0x%08X (v%u.%u.%u)",
			(unsigned int)version,
			(unsigned int)((version >> 16) & 0xFFu),
			(unsigned int)((version >> 8) & 0xFFu),
			(unsigned int)(version & 0xFFu));
	}

	void ClearTestApp::logLastError(const char *what)
	{
		int32_t error = sgxlGetLastError();
		getLog().info("clear_test: %s sgxlGetLastError=%d", what, (int)error);
	}

	void ClearTestApp::logGlError(const char *what)
	{
		GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
		}

		getLog().info("clear_test: %s glGetError=0x%04X", what, (unsigned int)error);
	}

	void ClearTestApp::computeFrameClearColor(uint32_t frameIndex, GLfloat *color)
	{
		/* Deterministic slow RGB cycle: each channel is a 60-frame sine with a 120
		 * degree phase offset, so the clear colour is known for every frame and the
		 * readback frames get distinct, checkable colours. */
		const GLfloat phase = (GLfloat)(frameIndex % (uint32_t)kg_targetFrames)
			* kg_colorCycleRadiansPerFrame;
		color[0] = 0.5f + 0.45f * sinf(phase);
		color[1] = 0.5f + 0.45f * sinf(phase + 2.09439510f);
		color[2] = 0.5f + 0.45f * sinf(phase + 4.18879020f);
		color[3] = 1.0f;

		for (int32_t i = 0; i < 3; i++)
		{
			if (color[i] < 0.0f)
			{
				color[i] = 0.0f;
			}
			if (color[i] > 1.0f)
			{
				color[i] = 1.0f;
			}
		}
	}

	static bool clearAfterTexFlagEnabled()
{
	FILE *flag = fopen("ux0:data/sgxl_clear_after_tex.txt", "rb");
	const bool enabled = flag != 0;
	if (flag != 0) { fclose(flag); }
	return enabled;
}

void ClearTestApp::renderClearFrame(uint32_t frameIndex)
	{
		GLfloat color[4];
		computeFrameClearColor(frameIndex, color);
		m_expectedClearArgb = argbFromColor(color);

		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		if (clearAfterTexFlagEnabled())
		{
			// Textured full-screen quad, then a trailing SCISSORED clear of the left half.
			// The right half keeps the magenta texture; the left half must be the clear colour.
			// Exercises a textured FFP app group followed by a trailing clear group.
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_LIGHTING);
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			static GLuint s_clearTex = 0;
			if (s_clearTex == 0)
			{
				static uint8_t texels[8 * 8 * 4];
				for (uint32_t i = 0; i < 8u * 8u; i++)
				{
					texels[i * 4u + 0u] = 255u;
					texels[i * 4u + 1u] = 0u;
					texels[i * 4u + 2u] = 255u;
					texels[i * 4u + 3u] = 255u;
				}
				glGenTextures(1, &s_clearTex);
				glBindTexture(GL_TEXTURE_2D, s_clearTex);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			glBindTexture(GL_TEXTURE_2D, s_clearTex);
			glEnable(GL_TEXTURE_2D);
			static const GLfloat quad[8] = { -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f };
			static const GLfloat uv[8] = { 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glVertexPointer(2, GL_FLOAT, 0, quad);
			glTexCoordPointer(2, GL_FLOAT, 0, uv);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisable(GL_TEXTURE_2D);
			glEnable(GL_SCISSOR_TEST);
			glScissor(0, 0, kg_displayWidth / 2, kg_displayHeight);
			glClearColor(color[0], color[1], color[2], color[3]);
			glClear(GL_COLOR_BUFFER_BIT);
			glDisable(GL_SCISSOR_TEST);
			glBindTexture(GL_TEXTURE_2D, 0);
			vglSwapBuffers(GL_FALSE);
			return;
		}
		static int s_clearAfterDraw = -1;
		if (s_clearAfterDraw < 0)
		{
			FILE *flag = fopen("ux0:data/sgxl_clear_after_draw.txt", "rb");
			s_clearAfterDraw = flag != 0 ? 1 : 0;
			if (flag != 0) { fclose(flag); }
		}
		if (s_clearAfterDraw != 0)
		{
			// Clear, draw a green full-screen triangle, then clear again: the trailing clear
			// must win (readback checks the uniform clear colour). Exercises the app-then-clear
			// kick order for a trailing glClear.
			glClearColor(color[0], color[1], color[2], color[3]);
			glClear(GL_COLOR_BUFFER_BIT);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			// Enable lighting so the app draw uses a different FFP program than the clear
			// triangle (a plain FFP app draw shares the clear program; the leading-clear check
			// then folds them into one kick). With distinct programs the clear must run last.
			glEnable(GL_LIGHTING);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glBegin(GL_TRIANGLES);
			glVertex3f(-1.0f, -1.0f, 0.0f);
			glVertex3f(3.0f, -1.0f, 0.0f);
			glVertex3f(-1.0f, 3.0f, 0.0f);
			glEnd();
			glDisable(GL_LIGHTING);
		}
		glClearColor(color[0], color[1], color[2], color[3]);
		glClear(GL_COLOR_BUFFER_BIT);
		vglSwapBuffers(GL_FALSE);
	}

	void ClearTestApp::logReadbackSkip(uint32_t frameNumber, const char *reason)
	{
		getLog().info("clear_test: READBACK frame=%u SKIP (%s)",
			(unsigned int)frameNumber, reason);
	}

	/* CPU verification that the presented frame is a uniform clear of the requested
	 * colour. Display CDRAM is uncached in this SDK, so the CPU read is coherent
	 * with the GPU-written pixels. */
	
	/* Debug: dump the whole presented display buffer (raw A8B8G8R8 rows, width*4 bytes
	 * per row) when ux0:data/sgxl_dump.txt exists, so the PC can verify the complete
	 * image instead of a few sampled pixels. */
	void dumpPresentedBuffer(uint32_t frameIndex, const uint8_t *base, int32_t strideBytes,
		int32_t width, int32_t height)
	{
		FILE *flag = fopen("ux0:data/sgxl_dump.txt", "rb");
		if (flag == 0)
		{
			return;
		}
		fclose(flag);
		char name[64];
		snprintf(name, sizeof(name), "ux0:data/dump_%s_f%u.raw", "clear",
			(unsigned int)frameIndex);
		FILE *out = fopen(name, "wb");
		if (out == 0)
		{
			return;
		}
		for (int32_t y = 0; y < height; y++)
		{
			fwrite(base + (intptr_t)y * (intptr_t)strideBytes, 1,
				(size_t)width * 4u, out);
		}
		fclose(out);
	}

void ClearTestApp::verifyPresentedBuffer(uint32_t frameIndex)
	{
		const uint32_t frameNumber = frameIndex + 1u;
		const uint32_t expected = m_expectedClearArgb;

		getLog().info("clear_test: READBACK frame=%u: waiting for vblank, then reading the presented display buffer (display CDRAM is uncached: CPU read coherent with GPU writes)",
			(unsigned int)frameNumber);
glFinish(); // flush a pipelined present so the raw display read observes this frame
		sceDisplayWaitVblankStartMulti(1);

		SceDisplayFrameBuf frameBuffer;
		memset(&frameBuffer, 0, sizeof(frameBuffer));
		frameBuffer.size = sizeof(frameBuffer);
		const int32_t result = sceDisplayGetFrameBuf(&frameBuffer,
			SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
		getLog().info("clear_test: READBACK frame=%u: sceDisplayGetFrameBuf rc=0x%08X base=0x%08X pitch=%u width=%u height=%u pixelformat=0x%08X",
			(unsigned int)frameNumber, (unsigned int)result,
			(unsigned int)(uintptr_t)frameBuffer.base,
			(unsigned int)frameBuffer.pitch,
			(unsigned int)frameBuffer.width,
			(unsigned int)frameBuffer.height,
			(unsigned int)frameBuffer.pixelformat);

		if (result < 0)
		{
			logReadbackSkip(frameNumber, "sceDisplayGetFrameBuf failed");
			return;
		}
		if (frameBuffer.base == 0)
		{
			logReadbackSkip(frameNumber, "frame buffer base is NULL");
			return;
		}
		if (frameBuffer.pixelformat != SCE_DISPLAY_PIXELFORMAT_A8B8G8R8)
		{
			logReadbackSkip(frameNumber, "unsupported display pixel format");
			return;
		}
		dumpPresentedBuffer(frameNumber, (const uint8_t *)frameBuffer.base,
			(int32_t)frameBuffer.pitch, (int32_t)frameBuffer.width,
			(int32_t)frameBuffer.height);
		if (frameBuffer.width == 0 || frameBuffer.height == 0 ||
			frameBuffer.pitch < frameBuffer.width || frameBuffer.width > 4096u ||
			frameBuffer.height > 4096u)
		{
			logReadbackSkip(frameNumber, "invalid frame buffer dimensions/pitch");
			return;
		}

		getLog().info("clear_test: READBACK frame=%u: A8B8G8R8 = 4 bytes/pixel, memory byte order R,G,B,A (byte0=R byte1=G byte2=B byte3=A), word logged as 0xAARRGGBB",
			(unsigned int)frameNumber);

		const int32_t width = (int32_t)frameBuffer.width;
		const int32_t height = (int32_t)frameBuffer.height;
		const int32_t strideBytes = (int32_t)frameBuffer.pitch * 4;
		const uint8_t *base = (const uint8_t *)frameBuffer.base;

		if (clearAfterTexFlagEnabled())
		{
			const uint32_t left = sampleDisplayPixel(base, strideBytes, width / 4, height / 2);
			const uint32_t right = sampleDisplayPixel(base, strideBytes,
				(3 * width) / 4, height / 2);
			const bool pass = maxChannelDiff(left, expected) <= kg_readbackTolerance &&
				maxChannelDiff(right, 0xFFFF00FFu) <= kg_readbackTolerance;
			getLog().info("clear_test: TEXTUREDCLEARTEST frame=%u left=0x%08X exp=0x%08X "
				"right=0x%08X exp=0xFFFF00FF %s", (unsigned int)frameNumber,
				(unsigned int)left, (unsigned int)expected, (unsigned int)right,
				pass ? "PASS" : "FAIL");
			getLog().info("clear_test: READBACK RESULT: %s (textured app + trailing scissored "
				"clear)", pass ? "PASS" : "FAIL");
			return;
		}
		/* 3x3 grid (25/50/75 percent) plus the exact centre pixel. */
		uint32_t samples[10];
		int32_t sampleCount = 0;
		for (int32_t row = 0; row < 3; row++)
		{
			for (int32_t column = 0; column < 3; column++)
			{
				const int32_t x = width * (column + 1) / 4;
				const int32_t y = height * (row + 1) / 4;
				samples[sampleCount] = sampleDisplayPixel(base, strideBytes, x, y);
				sampleCount++;
			}
		}
		samples[sampleCount] = sampleDisplayPixel(base, strideBytes, width / 2, height / 2);
		sampleCount++;

		/* Uniform: all samples agree with each other. Match: all samples agree with
		 * the expected clear colour. A clear-only frame must satisfy both. */
		int32_t maxDiff = 0;
		int32_t uniform = 1;
		for (int32_t i = 0; i < sampleCount; i++)
		{
			const int32_t diff = maxChannelDiff(samples[i], expected);
			if (diff > maxDiff)
			{
				maxDiff = diff;
			}
			if (diff > kg_readbackTolerance)
			{
				uniform = 0;
			}
		}

		char samplesText[160];
		samplesText[0] = '\0';
		int32_t textLength = 0;
		for (int32_t i = 0; i < sampleCount && textLength < (int32_t)sizeof(samplesText); i++)
		{
			const int32_t written = snprintf(samplesText + textLength,
				sizeof(samplesText) - (size_t)textLength, "%s0x%08X",
				(i == 0) ? "" : " ", (unsigned int)samples[i]);
			if (written <= 0)
			{
				break;
			}
			textLength += written;
		}

		getLog().info("clear_test: READBACK frame=%u uniform=%d expected=0x%08X max_diff=%d samples=[%s]",
			(unsigned int)frameNumber, (int)uniform, (unsigned int)expected,
			(int)maxDiff, samplesText);

		const bool pass = (uniform != 0) && (maxDiff <= kg_readbackTolerance);
		char criterion[160];
		if (pass)
		{
			snprintf(criterion, sizeof(criterion),
				"uniform clear 0x%08X, max_diff=%d <= tolerance %d",
				(unsigned int)expected, (int)maxDiff, kg_readbackTolerance);
		}
		else
		{
			snprintf(criterion, sizeof(criterion),
				"frame not a uniform clear of 0x%08X (uniform=%d max_diff=%d > tolerance %d)",
				(unsigned int)expected, (int)uniform, (int)maxDiff,
				kg_readbackTolerance);
		}

		getLog().info("clear_test: READBACK RESULT: %s (%s)", pass ? "PASS" : "FAIL", criterion);

		if (sgxlGetLastError() == SGXL_ERROR_BACKEND)
		{
			getLog().info("clear_test: READBACK note: sgxlGetLastError=SGXL_ERROR_BACKEND (no GPU render backend installed yet), FAIL is expected until the production IBackend submits the clear job");
		}
	}

	int32_t ClearTestApp::onInitialize(void)
	{
		m_sgxlInitialized = false;
		m_frameTimeSumUsec = 0;
		m_readbackPendingAdjustUsec = 0;
		m_frameTimeSamples = 0;
		m_frameCount = 0;
		m_glErrorCount = 0;
		m_expectedClearArgb = 0;

		getLog().info("clear_test: BEGIN clear-only production job test (60 frames, no draws)");
		getLog().info("clear_test: compile-time SGXL_VERSION=0x%08X (v%u.%u.%u)",
			(unsigned int)SGXL_VERSION,
			(unsigned int)SGXL_VERSION_MAJOR,
			(unsigned int)SGXL_VERSION_MINOR,
			(unsigned int)SGXL_VERSION_PATCH);

		getLog().info("clear_test: calling vglInit(0)");
		GLboolean initResult = vglInitExtended(0, 960, 544, 0x1000000, (SceGxmMultisampleMode)0);
		m_sgxlInitialized = true;
		// Debug: mark the buffers so the readback can tell "never written" from
		// "written black".
		sgxlDebugFillDisplayBuffers(0xFFFF00FFu);
		getLog().info("clear_test: vglInit(0) returned %d (%s)",
			(int)initResult, (initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
		logLastError("after vglInit");
		logVersion();

		/* Optional mode: ux0:data/sgxl_clear_mode.txt containing "backend" forces the
		 * backend background-clear job (no clear draw) so the state job / terminate /
		 * background submission can be tested in isolation from the vertex draw path. */
		{
			FILE *modeFile = fopen("ux0:data/sgxl_clear_mode.txt", "rb");
			if (modeFile != 0)
			{
				char mode[16];
				memset(mode, 0, sizeof(mode));
				const size_t count = fread(mode, 1, sizeof(mode) - 1, modeFile);
				fclose(modeFile);
				if (count >= 7 && memcmp(mode, "backend", 7) == 0)
				{
					sgxlSetForceBackendClear(1);
					getLog().info("clear_test: backend-clear mode forced (no clear draw)");
				}
			}
		}

		/* The app-side backend check is sgxlGetLastError (0 = no error, 5 =
		 * SGXL_ERROR_BACKEND). In Debug the library also logs
		 * "sgxl: real RenderBackend installed" when the real backend is installed. */
		const int32_t lastError = sgxlGetLastError();
		getLog().info("clear_test: real backend check: library log shows \"sgxl: real RenderBackend installed\" in Debug; app sgxlGetLastError=%d%s",
			(int)lastError,
			(lastError == SGXL_ERROR_BACKEND) ? " (SGXL_ERROR_BACKEND: NullBackend, no live submission yet)" : "");

		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		logGlError("initial glViewport");

		/* Vsinc/display present paces the loop; the harness should not add its own
		 * frame period on top of the flip wait. */
		setFramePeriodUsec(0);
		getLog().info("clear_test: ready: %u frames target, colour-cycled glClearColor+glClear+vglSwapBuffers, no draws, frame pacing=unlimited (vsync paced)",
			kg_targetFrames);
		getLog().info("clear_test: CPU readback verification at frames %u and %u (display CDRAM is uncached, so repeated CPU readback is coherent)",
			(unsigned int)kg_readbackFrameFirst, (unsigned int)kg_readbackFrameSecond);
		return 0;
	}

	void ClearTestApp::onFrame(uint32_t frameIndex, uint32_t deltaUsec)
	{
		if (m_frameCount >= (uint32_t)kg_targetFrames)
		{
			return;
		}

		renderClearFrame(frameIndex);
		m_frameCount++;

		/* Count unexpected GL errors every frame (only the first few are logged;
		 * the total goes into the final gl_errors= line). */
		GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
			if (m_glErrorCount <= 5)
			{
				getLog().info("clear_test: frame=%u glGetError=0x%04X",
					(unsigned int)frameIndex, (unsigned int)error);
			}
		}

		/* The first frame delta is 0 by the harness contract; every later delta is
		 * the time between two frame starts (= the previous frame's duration). The
		 * readback performed during the previous frame is excluded so it does not
		 * disturb the FPS measurement. */
		if (deltaUsec > 0)
		{
			uint32_t adjustedDelta = deltaUsec;
			if (m_readbackPendingAdjustUsec > 0)
			{
				if ((uint64_t)adjustedDelta > m_readbackPendingAdjustUsec)
				{
					adjustedDelta -= (uint32_t)m_readbackPendingAdjustUsec;
				}
				else
				{
					adjustedDelta = 0;
				}
				m_readbackPendingAdjustUsec = 0;
			}
			if (adjustedDelta > 0)
			{
				m_frameTimeSumUsec += (uint64_t)adjustedDelta;
				m_frameTimeSamples++;
			}
		}

		if (m_frameCount == 1)
		{
			getLog().info("clear_test: first frame: glGetError=0x%04X", (unsigned int)error);
		}

		if (m_frameCount == kg_readbackFrameFirst || m_frameCount == kg_readbackFrameSecond)
		{
			const uint64_t readbackStartUsec = sgt::getProcessTimeUsec();
			verifyPresentedBuffer(frameIndex);
			m_readbackPendingAdjustUsec = sgt::getProcessTimeUsec() - readbackStartUsec;
		}

		if (m_frameCount >= (uint32_t)kg_targetFrames)
		{
			finishTest();
		}
	}

	void ClearTestApp::finishTest(void)
	{
		uint32_t averageUsec = (m_frameTimeSamples > 0)
			? (uint32_t)(m_frameTimeSumUsec / (uint64_t)m_frameTimeSamples) : 0u;
		float fps = (averageUsec > 0) ? (1000000.0f / (float)averageUsec) : 0.0f;

		getLog().info("clear_test: frames=%u avg_us=%u fps=%.1f",
			(unsigned int)m_frameCount, (unsigned int)averageUsec, (double)fps);
		getLog().info("clear_test: gl_errors=%u", (unsigned int)m_glErrorCount);

		{
			/* Diagnostic aid: sample a coarse grid of both display buffers before shutdown
			 * (spatial pattern of GPU writes: full coverage vs strided/sparse writes). */
			for (uint32_t buf = 0u; buf < 2u; buf++)
			{
				char row[8 * 11 + 1];
				for (uint32_t gy = 0u; gy < 6u; gy++)
				{
					uint32_t pos = 0u;
					const uint32_t y = (540u * gy) / 5u;
					for (uint32_t gx = 0u; gx < 8u; gx++)
					{
						const uint32_t x = (956u * gx) / 7u;
						uint32_t value = 0u;
						sgxlDebugSampleDisplayBuffer(buf, x, y, &value);
						row[pos++] = "0123456789ABCDEF"[(value >> 28) & 0xF];
						row[pos++] = "0123456789ABCDEF"[(value >> 24) & 0xF];
						row[pos++] = "0123456789ABCDEF"[(value >> 20) & 0xF];
						row[pos++] = "0123456789ABCDEF"[(value >> 16) & 0xF];
						row[pos++] = "0123456789ABCDEF"[(value >> 12) & 0xF];
						row[pos++] = "0123456789ABCDEF"[(value >> 8) & 0xF];
						row[pos++] = "0123456789ABCDEF"[(value >> 4) & 0xF];
						row[pos++] = "0123456789ABCDEF"[value & 0xF];
						row[pos++] = ' ';
					}
					row[pos] = 0;
					getLog().info("clear_test: grid buf%u y=%u %s", (unsigned int)buf,
						(unsigned int)y, row);
				}
			}
		}

		getLog().info("clear_test: calling sgxlTerminate()");
		sgxlTerminate();
		m_sgxlInitialized = false;
		logLastError("after sgxlTerminate");

		getLog().info("clear_test: DONE (clean exit)");
		requestExit();
	}

	void ClearTestApp::onShutdown(void)
	{
		/* Early exit path (teleport delete/exit command before the test finished):
		 * still release the library so the next run starts clean. */
		if (m_sgxlInitialized)
		{
			getLog().info("clear_test: shutdown before test end, calling sgxlTerminate()");
			sgxlTerminate();
			m_sgxlInitialized = false;
		}
	}
}

int main(void)
{
	ClearTestApp app;
	return app.run();
}
