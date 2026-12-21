/*
 * sgxl smoke test - basic on-hardware test of the sgxl.suprx library module.
 *
 * Load order:
 *   1. The app folder (/ux0:/app/TLDB00001/) contains eboot.bin (this app) and
 *      sgxl.suprx. SCE_USER_MODULE_LIST() makes the crt0 module loader load
 *      "app0:sgxl.suprx" before main(), which resolves the sgxl import stub
 *      symbols linked into this app (sgxl_stub.a from sgxl\sgxl.vcxproj).
 *   2. The tests/basic_test harness brings up apputil + Teleport server +
 *      TCP command service, tears it down cleanly and keeps all UART logging on
 *      the main thread.
 *   3. On the first virtual frame the smoke test runs the sgxl lifecycle and a
 *      few render-target-independent GL calls, printing every step and every
 *      return value over UART. Nothing aborts; the log reports the full library
 *      state on the PS TV.
 */

#include <kernel.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern "C"
{
	/* sgxl is a user module in the app folder. SCE_USER_MODULE_LIST is a C macro;
	 * the explicit const_cast keeps it valid as C++11 (string literals are const). */
	SCE_USER_MODULE_LIST(const_cast<char *>("app0:sgxl.suprx"));

	/* SCE libc heap upper limit for this app (the name is fixed by the SDK). The
	 * smoke app itself needs very little; sgxl.suprx has its own module heap. */
	unsigned int sceLibcHeapSize = 4 * 1024 * 1024;
}

#include <sgxl.h>

#include "test_app.h"
#include "dialog_test.h"
#include "options_test.h"
#include <vitaGL.h>

namespace
{
	/* Small triangle (3 vertices x XYZ) uploaded in the buffer sanity step. */
	const GLfloat kg_triangleVertices[9] =
	{
		 0.0f,  0.5f, 0.0f,
		-0.5f, -0.5f, 0.0f,
		 0.5f, -0.5f, 0.0f
	};

	class SgxlSmokeApp : public sgt::TestApp
	{
	protected:

		virtual const char *getAppName(void) const
		{
			return "sgxl_smoke";
		}

		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec)
		{
			(void)deltaUsec;

			/* Run once the whole harness (apputil, Teleport, TCP service) is up,
			 * then terminate the app through the normal clean-exit path. */
			if (frameIndex != 0)
			{
				return;
			}

			/* ux0:data/sgxl_options_test.txt selects the option/feature test; its first
			 * token names the subtest (fbomsaa, texsize, ubo, unpure_tex, unpure_coords,
			 * all). */
			FILE *optionsFlag = fopen("ux0:data/sgxl_options_test.txt", "rb");
			if (optionsFlag != 0)
			{
				char mode[32];
				memset(mode, 0, sizeof(mode));
				if (fgets(mode, (int)sizeof(mode), optionsFlag) != 0)
				{
					for (int i = 0; mode[i] != '\0'; i++)
					{
						if (mode[i] == ' ' || mode[i] == '\t' || mode[i] == '\r'
							|| mode[i] == '\n')
						{
							mode[i] = '\0';
							break;
						}
					}
				}
				fclose(optionsFlag);
				runOptionsTest(getLog(), mode);
				requestExit();
				return;
			}

			/* ux0:data/sgxl_dialog_test.txt selects the native message dialog test
			 * instead of the library smoke sequence. */
			FILE *dialogFlag = fopen("ux0:data/sgxl_dialog_test.txt", "rb");
			if (dialogFlag != 0)
			{
				fclose(dialogFlag);
				runDialogTest(getLog());
				requestExit();
				return;
			}

			runSmokeTest();
			requestExit();
		}

	private:

		void runSmokeTest(void);
		void logGlString(const char *step, const char *name, GLenum enumName);
		void logGlError(const char *step, const char *what);
		void logLastError(const char *step, const char *what);
		void logVersion(const char *step, const char *what);
		static const char *lastErrorName(int32_t error);
	};

	const char *SgxlSmokeApp::lastErrorName(int32_t error)
	{
		switch (error)
		{
		case SGXL_ERROR_NONE:
			return "SGXL_ERROR_NONE";
		case SGXL_ERROR_NOT_INITIALIZED:
			return "SGXL_ERROR_NOT_INITIALIZED";
		case SGXL_ERROR_INVALID_ARGUMENT:
			return "SGXL_ERROR_INVALID_ARGUMENT";
		case SGXL_ERROR_OUT_OF_MEMORY:
			return "SGXL_ERROR_OUT_OF_MEMORY";
		case SGXL_ERROR_UNSUPPORTED:
			return "SGXL_ERROR_UNSUPPORTED";
		case SGXL_ERROR_BACKEND:
			return "SGXL_ERROR_BACKEND";
		case SGXL_ERROR_SHADER_PIPELINE:
			return "SGXL_ERROR_SHADER_PIPELINE";
		case SGXL_ERROR_SHADER_PIPELINE_NOT_FOUND:
			return "SGXL_ERROR_SHADER_PIPELINE_NOT_FOUND";
		case SGXL_ERROR_SHADER_PIPELINE_BUSY:
			return "SGXL_ERROR_SHADER_PIPELINE_BUSY";
		case SGXL_ERROR_SHADER_PIPELINE_UNSUPPORTED:
			return "SGXL_ERROR_SHADER_PIPELINE_UNSUPPORTED";
		default:
			return "unknown";
		}
	}

	void SgxlSmokeApp::logVersion(const char *step, const char *what)
	{
		uint32_t version = sgxlGetVersion();
		getLog().info("smoke: %s %s=0x%08X (v%u.%u.%u)",
			step,
			what,
			(unsigned int)version,
			(unsigned int)((version >> 16) & 0xFFu),
			(unsigned int)((version >> 8) & 0xFFu),
			(unsigned int)(version & 0xFFu));
	}

	void SgxlSmokeApp::logLastError(const char *step, const char *what)
	{
		int32_t error = sgxlGetLastError();
		getLog().info("smoke: %s %s=%d (%s)",
			step, what, (int)error, lastErrorName(error));
	}

	void SgxlSmokeApp::logGlError(const char *step, const char *what)
	{
		GLenum error = glGetError();
		getLog().info("smoke: %s %s=0x%04X (%s)",
			step, what, (unsigned int)error,
			(error == GL_NO_ERROR) ? "GL_NO_ERROR" : "GL_ERROR");
	}

	void SgxlSmokeApp::logGlString(const char *step, const char *name, GLenum enumName)
	{
		getLog().info("smoke: %s calling glGetString(%s)", step, name);

		const GLubyte *value = glGetString(enumName);
		if (value != 0)
		{
			getLog().info("smoke: %s %s=\"%s\"", step, name, (const char *)value);
		}
		else
		{
			getLog().info("smoke: %s %s=(null)", step, name);
		}

		logGlError(step, "glGetError");
	}

	void SgxlSmokeApp::runSmokeTest(void)
	{
		/* Reaching this point means the user module list worked: the crt0 loader
		 * found and loaded app0:sgxl.suprx and resolved all sgxl import stubs. */
		getLog().info("smoke: BEGIN sgxl smoke test (module app0:sgxl.suprx loaded, imports resolved)");
		getLog().info("smoke: compile-time SGXL_VERSION=0x%08X (v%u.%u.%u)",
			(unsigned int)SGXL_VERSION,
			(unsigned int)SGXL_VERSION_MAJOR,
			(unsigned int)SGXL_VERSION_MINOR,
			(unsigned int)SGXL_VERSION_PATCH);

		/* --- library lifecycle --------------------------------------------------- */

		getLog().info("smoke: 1/9 calling vglInit(0)");
		GLboolean initResult = vglInitExtended(0, 960, 544, 0x1000000, (SceGxmMultisampleMode)0);
		getLog().info("smoke: 1/9 vglInit(0) returned %d (%s)",
			(int)initResult, (initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
		logLastError("1/9", "sgxlGetLastError");

		logVersion("2/9", "sgxlGetVersion");
		logLastError("2/9", "sgxlGetLastError");

		/* --- render-target-independent GL sanity queries ------------------------- */

		logGlString("3/9", "GL_VERSION", GL_VERSION);
		logGlString("4/9", "GL_RENDERER", GL_RENDERER);
		logGlString("5/9", "GL_VENDOR", GL_VENDOR);

		/* --- buffer objects (may be backed by the CPU shadow path only) ----------- */

		getLog().info("smoke: 6/9 calling glGenBuffers(1)");
		GLuint buffer = 0;
		glGenBuffers(1, &buffer);
		getLog().info("smoke: 6/9 glGenBuffers buffer=%u", (unsigned int)buffer);
		logGlError("6/9", "glGetError");

		getLog().info("smoke: 7/9 calling glBindBuffer(GL_ARRAY_BUFFER) + glBufferData(%u triangle bytes)",
			(unsigned int)sizeof(kg_triangleVertices));
		glBindBuffer(GL_ARRAY_BUFFER, buffer);
		logGlError("7/9", "glBindBuffer glGetError");
		glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(kg_triangleVertices), kg_triangleVertices, GL_STATIC_DRAW);
		logGlError("7/9", "glBufferData glGetError");

		/* --- clear operations (front-end state; no live render target required) --- */

		getLog().info("smoke: 8/9 calling glClearColor(0.25, 0.5, 0.75, 1.0) + glClear(GL_COLOR_BUFFER_BIT)");
		glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
		logGlError("8/9", "glClearColor glGetError");
		glClear(GL_COLOR_BUFFER_BIT);
		logGlError("8/9", "glClear glGetError");

		/* --- shutdown ------------------------------------------------------------ */

		getLog().info("smoke: 9/9 calling sgxlTerminate()");
		sgxlTerminate();
		getLog().info("smoke: 9/9 sgxlTerminate() done");
		logLastError("9/9", "sgxlGetLastError");

		getLog().info("SMOKE done");
	}
}

int main(void)
{
	SgxlSmokeApp app;
	return app.run();
}
