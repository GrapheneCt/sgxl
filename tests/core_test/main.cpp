/*
 * core_test - CORE sgxl path test: one sgxlConfigure() call, then only EGL + GL calls.
 *
 * This app is deliberately written against the CORE header only (<sgxl/sgxl_core.h>): it does
 * not include the optional VitaGL compatibility header (<vitaGL.h>) or the sgxl extension
 * header (<sgxl/sgxl_ext.h>). It verifies that an sgxl-native project can work with:
 *   sgxlConfigure(&options) -> EGL surface/context -> standard glClear/glViewport ->
 *   eglSwapBuffers
 * The presented framebuffer is read back on the CPU at frames 20 and 50 and verified to be a
 * uniform clear of the colour requested for that frame.
 */

#include <kernel.h>
#include <display.h>

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

extern "C"
{
	SCE_USER_MODULE_LIST(const_cast<char *>("app0:sgxl.suprx"));

	unsigned int sceLibcHeapSize = 8 * 1024 * 1024;
}

#include <sgxl/sgxl_core.h>

#include "test_app.h"
#include "sgxl_test_options.h"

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

	uint32_t packArgb(uint8_t alpha, uint8_t red, uint8_t green, uint8_t blue)
	{
		return ((uint32_t)alpha << 24) | ((uint32_t)red << 16) | ((uint32_t)green << 8)
			| (uint32_t)blue;
	}

	uint32_t sampleDisplayPixel(const uint8_t *base, int32_t strideBytes, int32_t x, int32_t y)
	{
		const uint8_t *pixel = base + ((intptr_t)y * (intptr_t)strideBytes)
			+ ((intptr_t)x * 4);
		return packArgb(pixel[3], pixel[0], pixel[1], pixel[2]);
	}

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

	class CoreTestApp : public sgt::TestApp
	{
	protected:

		virtual const char *getAppName(void) const
		{
			return "core_test";
		}

		virtual int32_t onInitialize(void);
		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec);
		virtual void onShutdown(void);

	private:

		void computeFrameClearColor(uint32_t frameIndex, GLfloat *color);
		void logGlError(const char *what);
		void verifyPresentedBuffer(uint32_t frameIndex);
		void dumpPresentedBuffer(uint32_t frameNumber, const uint8_t *base,
			int32_t strideBytes, int32_t width, int32_t height);
		void finishTest(void);

		EGLDisplay m_eglDisplay;
		EGLSurface m_eglSurface;
		EGLContext m_eglContext;
		bool m_eglReady;
		bool m_coreReady;
		uint32_t m_frameCount;
		uint32_t m_glErrorCount;
		uint32_t m_readbackFailures;
		uint64_t m_frameTimeSumUsec;
		uint64_t m_readbackPendingAdjustUsec;
		uint32_t m_frameTimeSamples;
		uint32_t m_expectedClearArgb;
		bool m_heapOptsSeen;
		bool m_expectConfigureFailure;
	};

	void CoreTestApp::logGlError(const char *what)
	{
		const GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
		}
		getLog().info("core_test: %s glGetError=0x%04X", what, (unsigned int)error);
	}

	void CoreTestApp::computeFrameClearColor(uint32_t frameIndex, GLfloat *color)
	{
		const GLfloat phase = (GLfloat)(frameIndex % (uint32_t)kg_targetFrames)
			* kg_colorCycleRadiansPerFrame;
		color[0] = 0.5f + 0.45f * sinf(phase);
		color[1] = 0.5f + 0.45f * sinf(phase + 2.09439510f);
		color[2] = 0.5f + 0.45f * sinf(phase + 4.18879020f);
		color[3] = 1.0f;
		for (int32_t i = 0; i < 4; i++)
		{
			if (color[i] < 0.0f) { color[i] = 0.0f; }
			if (color[i] > 1.0f) { color[i] = 1.0f; }
		}
	}

	int32_t CoreTestApp::onInitialize(void)
	{
		m_eglReady = false;
		m_coreReady = false;
		m_frameCount = 0;
		m_glErrorCount = 0;
		m_readbackFailures = 0;
		m_frameTimeSumUsec = 0;
		m_readbackPendingAdjustUsec = 0;
		m_frameTimeSamples = 0;
		m_expectedClearArgb = 0;
		m_heapOptsSeen = false;
		m_expectConfigureFailure = false;
		m_eglDisplay = EGL_NO_DISPLAY;
		m_eglSurface = EGL_NO_SURFACE;
		m_eglContext = EGL_NO_CONTEXT;

		getLog().info("core_test: BEGIN core-only path (sgxlConfigure + EGL + GL, no "
			"vitaGL.h / no sgxl extension header)");

		SgxlOptions options;
		SgxlOptionsExt optionsExt;
		sgxlInitOptions(&options);
		sgxlInitOptionsExt(&optionsExt);
		sgt::readLegacyLibraryOptions(&options, &optionsExt);
		{
			FILE *modeFile = fopen("ux0:data/sgxl_core_mode.txt", "rb");
			if (modeFile != 0)
			{
				char mode[16];
				memset(mode, 0, sizeof(mode));
				const size_t count = fread(mode, 1, sizeof(mode) - 1, modeFile);
				fclose(modeFile);
				if (count >= 7 && memcmp(mode, "backend", 7) == 0)
				{
					options.force_backend_clear = 1;
					getLog().info("core_test: backend-clear option enabled");
				}
			}
		}

		{
			// Optional heap configuration test (ux0:data/sgxl_heap_opts.txt): key=value lines
			// overriding the SgxlOptions fields that sgxlInitOptions() filled with defaults.
			// Auto-extend: >0 enabled, <=0 disabled (-1 also disables it).
			// expect_fail=1 makes the app expect a hard sgxlConfigure failure (e.g. an
			// impossibly large internal heap with no fallback).
			const char *heapOptsPath = "ux0:data/sgxl_heap_opts.txt";
			struct HeapOptionKey
			{
				const char *m_key;
				int32_t *m_target;
			};
			HeapOptionKey heapKeys[] =
			{
				{ "heap_size", &options.heap_size },
				{ "heap_auto_extend", &options.heap_auto_extend },
				{ "arena_heap_size", &options.arena_heap_size },
				{ "arena_heap_auto_extend", &options.arena_heap_auto_extend },
				{ "arena_heap_spillover", &options.arena_heap_spillover },
				{ "depth_heap_size", &options.depth_heap_size },
				{ "depth_heap_auto_extend", &options.depth_heap_auto_extend },
				{ "depth_heap_spillover", &options.depth_heap_spillover },
				{ "texture_heap_size", &options.texture_heap_size },
				{ "texture_heap_auto_extend", &options.texture_heap_auto_extend },
				{ "texture_heap_spillover", &options.texture_heap_spillover },
				{ "user_nc_spillover_threshold", &options.user_nc_spillover_threshold },
				{ "cdram_spillover_threshold", &options.cdram_spillover_threshold },
				{ "phycont_spillover_threshold", &options.phycont_spillover_threshold },
				{ "parameter_buffer_size", &options.parameter_buffer_size },
				{ "driver_memory_size", &options.driver_memory_size },
				{ "vdm_stream_size", &options.vdm_stream_size },
				{ "frame_staging_size", &options.frame_staging_size },
				{ "upload_staging_size", &options.upload_staging_size },
				{ "pds_staging_size", &options.pds_staging_size },
				{ "primitive_split_threshold", &options.primitive_split_threshold },
				{ "max_draw_calls_per_core", &options.max_draw_calls_per_core },
			};
			for (uint32_t i = 0; i < sizeof(heapKeys) / sizeof(heapKeys[0]); i++)
			{
				int32_t value = 0;
				if (sgt::readOptionInt(heapOptsPath, heapKeys[i].m_key, &value))
				{
					*heapKeys[i].m_target = value;
					m_heapOptsSeen = true;
					getLog().info("core_test: HEAPOPTS %s=%d", heapKeys[i].m_key, (int)value);
				}
			}
			int32_t expectFail = 0;
			if (sgt::readOptionInt(heapOptsPath, "expect_fail", &expectFail) && expectFail != 0)
			{
				m_expectConfigureFailure = true;
				getLog().info("core_test: HEAPOPTS expect_fail=1");
			}
		}

		getLog().info("core_test: calling sgxlConfigure(%dx%d%s)", (int)options.width,
			(int)options.height, m_heapOptsSeen ? " custom heap options" : " default options");
		const GLboolean configureResult = sgxlConfigure(&options, &optionsExt);
		getLog().info("core_test: sgxlConfigure returned %d (%s)", (int)configureResult,
			(configureResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
		if (configureResult == GL_FALSE)
		{
			if (m_expectConfigureFailure)
			{
				// Let the normal frame loop run once so onFrame logs the PASS and exits
				// cleanly (calling requestExit here would skip onFrame entirely).
				getLog().info("core_test: HEAPOPTS expected-failure configure=GL_FALSE");
				return 0;
			}
			getLog().info("core_test: CORETEST configure=FAIL");
			return -1;
		}
		if (m_expectConfigureFailure)
		{
			getLog().info("core_test: HEAPOPTS expected-failure FAIL (configure=GL_TRUE)");
			return -1;
		}
		if (m_heapOptsSeen)
		{
			getLog().info("core_test: HEAPOPTS configure=GL_TRUE PASS");
		}
		m_coreReady = true;

		m_eglDisplay = eglGetDisplay((NativeDisplayType)0);
		EGLint eglMajor = 0;
		EGLint eglMinor = 0;
		const EGLBoolean eglInitOk = eglInitialize(m_eglDisplay, &eglMajor, &eglMinor);
		getLog().info("core_test: eglInitialize ok=%d version=%d.%d err=0x%04X",
			(int)eglInitOk, (int)eglMajor, (int)eglMinor, (unsigned)eglGetError());
		const EGLint configAttribs[] = {
			EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
			EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
			EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
			EGL_DEPTH_SIZE, 16,
			EGL_NONE
		};
		EGLConfig eglConfig = 0;
		EGLint eglConfigCount = 0;
		const EGLBoolean chooseOk = eglChooseConfig(m_eglDisplay, configAttribs,
			&eglConfig, 1, &eglConfigCount);
		m_eglSurface = eglCreateWindowSurface(m_eglDisplay, eglConfig, (void *)0, 0);
		const EGLint contextAttribs[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE };
		m_eglContext = eglCreateContext(m_eglDisplay, eglConfig, EGL_NO_CONTEXT,
			contextAttribs);
		const EGLBoolean makeCurrentOk = eglMakeCurrent(m_eglDisplay, m_eglSurface,
			m_eglSurface, m_eglContext);
		EGLint surfaceWidth = 0;
		EGLint surfaceHeight = 0;
		eglQuerySurface(m_eglDisplay, m_eglSurface, EGL_WIDTH, &surfaceWidth);
		eglQuerySurface(m_eglDisplay, m_eglSurface, EGL_HEIGHT, &surfaceHeight);
		getLog().info("core_test: EGL choose=%d configs=%d surface=%p context=%p "
			"makeCurrent=%d size=%dx%d err=0x%04X", (int)chooseOk, (int)eglConfigCount,
			(void *)m_eglSurface, (void *)m_eglContext, (int)makeCurrentOk,
			(int)surfaceWidth, (int)surfaceHeight, (unsigned)eglGetError());
		const bool eglPass = eglInitOk != EGL_FALSE && chooseOk != EGL_FALSE &&
			m_eglSurface != EGL_NO_SURFACE && m_eglContext != EGL_NO_CONTEXT &&
			makeCurrentOk != EGL_FALSE;
		if (!eglPass)
		{
			getLog().info("core_test: CORETEST configure=FAIL (EGL setup)");
			return -1;
		}
		m_eglReady = true;
		getLog().info("core_test: CORETEST configure=PASS egl=1 %dx%d",
			(int)surfaceWidth, (int)surfaceHeight);

		// EGL pbuffer surface: render offscreen and read the pixel back, then restore the
		// window surface for the normal presented frames.
		{
			const EGLint pbufferAttribs[] = { EGL_WIDTH, 128, EGL_HEIGHT, 128, EGL_NONE };
			EGLSurface pbuffer = eglCreatePbufferSurface(m_eglDisplay, eglConfig,
				pbufferAttribs);
			EGLint pbufferWidth = 0;
			EGLint pbufferHeight = 0;
			eglQuerySurface(m_eglDisplay, pbuffer, EGL_WIDTH, &pbufferWidth);
			eglQuerySurface(m_eglDisplay, pbuffer, EGL_HEIGHT, &pbufferHeight);
			bool pbufferPass = pbuffer != EGL_NO_SURFACE && pbufferWidth == 128 &&
				pbufferHeight == 128;
			uint8_t pbufferPixel[4] = { 0u, 0u, 0u, 0u };
			if (pbufferPass)
			{
				pbufferPass = eglMakeCurrent(m_eglDisplay, pbuffer, pbuffer,
					m_eglContext) != EGL_FALSE;
				glViewport(0, 0, 128, 128);
				glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT);
				glReadPixels(64, 64, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pbufferPixel);
				pbufferPass = pbufferPass && pbufferPixel[0] > 200 &&
					pbufferPixel[1] < 40 && pbufferPixel[2] < 40;
				pbufferPass = eglMakeCurrent(m_eglDisplay, m_eglSurface, m_eglSurface,
					m_eglContext) != EGL_FALSE && pbufferPass;
				glViewport(0, 0, kg_displayWidth, kg_displayHeight);
			}
			if (pbuffer != EGL_NO_SURFACE)
			{
				eglDestroySurface(m_eglDisplay, pbuffer);
			}
			getLog().info("core_test: CORETEST pbuffer=%s surface=%p size=%dx%d "
				"pixel=%02X%02X%02X%02X err=0x%04X",
				pbufferPass ? "PASS" : "FAIL", (void *)pbuffer, (int)pbufferWidth,
				(int)pbufferHeight, (unsigned)pbufferPixel[0],
				(unsigned)pbufferPixel[1], (unsigned)pbufferPixel[2],
				(unsigned)pbufferPixel[3], (unsigned)eglGetError());
			if (!pbufferPass)
			{
				m_readbackFailures++;
			}
		}

		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		logGlError("initial glViewport");
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		logGlError("initial glClear");

		setFramePeriodUsec(0);
		getLog().info("core_test: ready: %u frames, colour-cycled glClear + "
			"eglSwapBuffers, readback at frames %u and %u", (unsigned int)kg_targetFrames,
			(unsigned int)kg_readbackFrameFirst, (unsigned int)kg_readbackFrameSecond);
		return 0;
	}

	void CoreTestApp::dumpPresentedBuffer(uint32_t frameNumber, const uint8_t *base,
		int32_t strideBytes, int32_t width, int32_t height)
	{
		FILE *flag = fopen("ux0:data/sgxl_dump.txt", "rb");
		if (flag == 0)
		{
			return;
		}
		fclose(flag);
		char name[64];
		snprintf(name, sizeof(name), "ux0:data/dump_%s_f%u.raw", "core",
			(unsigned int)frameNumber);
		FILE *out = fopen(name, "wb");
		if (out == 0)
		{
			return;
		}
		for (int32_t y = 0; y < height; y++)
		{
			fwrite(base + (intptr_t)y * (intptr_t)strideBytes, 1, (size_t)width * 4u, out);
		}
		fclose(out);
	}

	void CoreTestApp::verifyPresentedBuffer(uint32_t frameIndex)
	{
		const uint32_t frameNumber = frameIndex + 1u;
		const uint32_t expected = m_expectedClearArgb;
glFinish(); // flush a pipelined present so the raw display read observes this frame
		sceDisplayWaitVblankStartMulti(1);
		SceDisplayFrameBuf frameBuffer;
		memset(&frameBuffer, 0, sizeof(frameBuffer));
		frameBuffer.size = sizeof(frameBuffer);
		const int32_t result = sceDisplayGetFrameBuf(&frameBuffer,
			SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
		if (result < 0 || frameBuffer.base == 0 ||
			frameBuffer.pixelformat != SCE_DISPLAY_PIXELFORMAT_A8B8G8R8 ||
			frameBuffer.width == 0 || frameBuffer.height == 0 ||
			frameBuffer.pitch < frameBuffer.width)
		{
			getLog().info("core_test: READBACK frame=%u SKIP (frame buffer unavailable)",
				(unsigned int)frameNumber);
			m_readbackFailures++;
			return;
		}
		dumpPresentedBuffer(frameNumber, (const uint8_t *)frameBuffer.base,
			(int32_t)frameBuffer.pitch, (int32_t)frameBuffer.width,
			(int32_t)frameBuffer.height);
		const int32_t width = (int32_t)frameBuffer.width;
		const int32_t height = (int32_t)frameBuffer.height;
		const int32_t strideBytes = (int32_t)frameBuffer.pitch * 4;
		const uint8_t *base = (const uint8_t *)frameBuffer.base;
		uint32_t samples[10];
		int32_t sampleCount = 0;
		for (int32_t row = 0; row < 3; row++)
		{
			for (int32_t column = 0; column < 3; column++)
			{
				samples[sampleCount++] = sampleDisplayPixel(base, strideBytes,
					width * (column + 1) / 4, height * (row + 1) / 4);
			}
		}
		samples[sampleCount++] = sampleDisplayPixel(base, strideBytes, width / 2,
			height / 2);
		int32_t maxDiff = 0;
		for (int32_t i = 0; i < sampleCount; i++)
		{
			const int32_t diff = maxChannelDiff(samples[i], expected);
			if (diff > maxDiff) { maxDiff = diff; }
		}
		const bool pass = maxDiff <= kg_readbackTolerance;
		if (!pass) { m_readbackFailures++; }
		getLog().info("core_test: READBACK frame=%u expected=0x%08X max_diff=%d "
			"tolerance=%d grid=0x%08X/0x%08X/0x%08X", (unsigned int)frameNumber,
			(unsigned int)expected, (int)maxDiff, (int)kg_readbackTolerance,
			(unsigned int)samples[0], (unsigned int)samples[4],
			(unsigned int)samples[8]);
		getLog().info("core_test: READBACK RESULT: %s", pass ? "PASS" : "FAIL");
	}

	void CoreTestApp::onFrame(uint32_t frameIndex, uint32_t deltaUsec)
	{
		if (m_expectConfigureFailure && !m_coreReady)
		{
			if (frameIndex == 0)
			{
				getLog().info("core_test: HEAPOPTS expected-failure PASS (hard error, clean exit)");
			}
			requestExit();
			return;
		}
		if (m_frameCount >= (uint32_t)kg_targetFrames)
		{
			return;
		}
		GLfloat color[4];
		computeFrameClearColor(frameIndex, color);
		m_expectedClearArgb = packArgb((uint8_t)(color[3] * 255.0f + 0.5f),
			(uint8_t)(color[0] * 255.0f + 0.5f), (uint8_t)(color[1] * 255.0f + 0.5f),
			(uint8_t)(color[2] * 255.0f + 0.5f));
		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		glClearColor(color[0], color[1], color[2], color[3]);
		glClear(GL_COLOR_BUFFER_BIT);
		eglSwapBuffers(m_eglDisplay, m_eglSurface);
		m_frameCount++;

		const GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
			if (m_glErrorCount <= 5)
			{
				getLog().info("core_test: frame=%u glGetError=0x%04X",
					(unsigned int)frameIndex, (unsigned int)error);
			}
		}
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
			getLog().info("core_test: first frame: glGetError=0x%04X", (unsigned int)error);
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

	void CoreTestApp::finishTest(void)
	{
		const uint32_t averageUsec = (m_frameTimeSamples > 0)
			? (uint32_t)(m_frameTimeSumUsec / (uint64_t)m_frameTimeSamples) : 0u;
		const float fps = (averageUsec > 0) ? (1000000.0f / (float)averageUsec) : 0.0f;
		const bool pass = m_readbackFailures == 0 && m_glErrorCount == 0;
		getLog().info("core_test: frames=%u avg_us=%u fps=%.1f gl_errors=%u",
			(unsigned int)m_frameCount, (unsigned int)averageUsec, (double)fps,
			(unsigned int)m_glErrorCount);
		getLog().info("core_test: CORETEST %s", pass ? "PASS" : "FAIL");
		requestExit();
	}

	void CoreTestApp::onShutdown(void)
	{
		if (m_eglDisplay != EGL_NO_DISPLAY)
		{
			eglMakeCurrent(m_eglDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
			eglTerminate(m_eglDisplay);
			m_eglDisplay = EGL_NO_DISPLAY;
			m_eglReady = false;
		}
		(void)m_coreReady;
	}
}

int main(void)
{
	CoreTestApp app;
	return app.run();
}
