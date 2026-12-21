/*
 * multi_program_test - two different GL programs drawn in the same frame.
 *
 * Compatibility case for the production draw path: one frame must be able to use
 * two independent GLSL ES 2.0 programs (different attribute/uniform names, different
 * mat4 MVP uniform, different colour tint uniform) in an interleaved order:
 *     program A -> left triangle
 *     program B -> right triangle
 *
 * Both triangles are per-vertex white and the fragment shader multiplies by a
 * per-program uniform tint (A = red, B = blue), so a program/uniform mix-up is
 * visible: a wrong program would render the left triangle blue (or the right one
 * red). At frame 60 the presented display buffer is read back on the CPU
 * (sceDisplayGetFrameBuf; display CDRAM is uncached, so the read is coherent with
 * GPU writes) and PASS/FAIL is logged: left interior must match A's tint, right
 * interior must match B's tint, each must NOT match the other program's tint, and
 * the corners must be the clear colour.
 *
 * After 120 frames the app logs FPS, gl_errors and programs_switched, calls
 * sgxlTerminate() and exits through the shared test harness clean path.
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

#include "test_app.h"
#include <vitaGL.h>

namespace
{
	const int32_t kg_targetFrames = 120;
	const uint32_t kg_readbackFrameNumber = 60;
	const int32_t kg_displayWidth = 960;
	const int32_t kg_displayHeight = 544;
	const int32_t kg_readbackTolerance = 10;
	const GLfloat kg_pi = 3.14159265358979f;
	const GLfloat kg_rotationDegreesPerFrame = 3.0f;

	/* World space: ortho projection covers x = -2..2, y = -1..1 (the screen is split
	 * into a left and a right half at x = 0). */
	const GLfloat kg_leftCenterX = -1.0f;
	const GLfloat kg_rightCenterX = 1.0f;

	const GLfloat kg_clearColor[4] = { 0.02f, 0.08f, 0.02f, 1.0f };
	const GLfloat kg_tintA[4] = { 1.0f, 0.0f, 0.0f, 1.0f }; /* program A: red */
	const GLfloat kg_tintB[4] = { 0.0f, 0.0f, 1.0f, 1.0f }; /* program B: blue */

	/* Interleaved triangle: position (x, y, z) + colour (r, g, b), 6 floats/vertex.
	 * White per-vertex colour so the fragment tint alone decides the final colour. */
	const GLfloat kg_triangleVertices[18] =
	{
		 0.00f,  0.50f, 0.0f, 1.0f, 1.0f, 1.0f,
		-0.50f, -0.50f, 0.0f, 1.0f, 1.0f, 1.0f,
		 0.50f, -0.50f, 0.0f, 1.0f, 1.0f, 1.0f
	};

	/* Program A: both attribute and uniform names are A-specific. */
	const GLchar *const kg_vertexShaderSourceA =
		"attribute vec3 aPositionA;\n"
		"attribute vec3 aColorA;\n"
		"uniform mat4 uMvpA;\n"
		"varying vec3 vColorA;\n"
		"void main()\n"
		"{\n"
		"	gl_Position = uMvpA * vec4(aPositionA, 1.0);\n"
		"	vColorA = aColorA;\n"
		"}\n";

	const GLchar *const kg_fragmentShaderSourceA =
		"precision mediump float;\n"
		"varying vec3 vColorA;\n"
		"uniform vec4 uTintA;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = vec4(vColorA, 1.0) * uTintA;\n"
		"}\n";

	/* Program B: B-specific names, different tint uniform/value. */
	const GLchar *const kg_vertexShaderSourceB =
		"attribute vec3 aPositionB;\n"
		"attribute vec3 aColorB;\n"
		"uniform mat4 uMvpB;\n"
		"varying vec3 vColorB;\n"
		"void main()\n"
		"{\n"
		"	gl_Position = uMvpB * vec4(aPositionB, 1.0);\n"
		"	vColorB = aColorB;\n"
		"}\n";

	const GLchar *const kg_fragmentShaderSourceB =
		"precision mediump float;\n"
		"varying vec3 vColorB;\n"
		"uniform vec4 uTintB;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = vec4(vColorB, 1.0) * uTintB;\n"
		"}\n";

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

	/* Column-major 4x4 matrix product out = a * b. */
	void multiplyMat4(const GLfloat *a, const GLfloat *b, GLfloat *out)
	{
		for (int32_t column = 0; column < 4; column++)
		{
			for (int32_t row = 0; row < 4; row++)
			{
				GLfloat sum = 0.0f;
				for (int32_t k = 0; k < 4; k++)
				{
					sum += a[(k * 4) + row] * b[(column * 4) + k];
				}
				out[(column * 4) + row] = sum;
			}
		}
	}

	/* MVP = ortho(-2, 2, -1, 1, -1, 1) * translate(centerX, 0, 0) * rotateZ(angle).
	 * Both programs receive a mat4 uniform; the projection part is identical, the
	 * model part separates the triangles into the left/right half of the screen. */
	void buildMvp(GLfloat centerX, GLfloat rotationRadians, GLfloat *matrix)
	{
		GLfloat projection[16];
		memset(projection, 0, sizeof(projection));
		projection[0] = 0.5f;   /* 2 / (right - left) = 2 / 4 */
		projection[5] = 1.0f;   /* 2 / (top - bottom) = 2 / 2 */
		projection[10] = -1.0f; /* -2 / (far - near) = -2 / 2 */
		projection[15] = 1.0f;

		GLfloat model[16];
		memset(model, 0, sizeof(model));
		const GLfloat cosValue = cosf(rotationRadians);
		const GLfloat sinValue = sinf(rotationRadians);
		model[0] = cosValue;
		model[1] = sinValue;
		model[4] = -sinValue;
		model[5] = cosValue;
		model[10] = 1.0f;
		model[12] = centerX;
		model[13] = 0.0f;
		model[15] = 1.0f;

		multiplyMat4(projection, model, matrix);
	}

	class MultiProgramTestApp : public sgt::TestApp
	{
	protected:

		virtual const char *getAppName(void) const
		{
			return "multi_program_test";
		}

		virtual int32_t onInitialize(void);
		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec);
		virtual void onShutdown(void);

	private:

		void logVersion(void);
		void logLastError(const char *what);
		void logGlError(const char *what);
		GLuint compileShader(const char *label, GLenum type, const GLchar *source);
		GLuint linkProgram(const char *label, GLuint vertexShader, GLuint fragmentShader);
		void resolveLocations(const char *label, GLuint program,
			const char *positionName, const char *colorName,
			const char *mvpName, const char *tintName,
			GLint *positionOut, GLint *colorOut, GLint *mvpOut, GLint *tintOut);
		void setupTriangleBuffer(const char *label, GLuint *bufferOut);
		void drawProgram(GLuint program, GLuint vertexBuffer,
			GLint positionLocation, GLint colorLocation,
			GLint mvpLocation, GLint tintLocation,
			const GLfloat *mvp, const GLfloat *tint);
		void renderFrame(uint32_t frameIndex);
		void verifyPresentedBuffer(uint32_t frameIndex);
		void logReadbackSkip(uint32_t frameNumber, const char *reason);
		void releaseResources(void);
		void finishTest(void);

		bool m_sgxlInitialized;
		GLuint m_vertexShaderA;
		GLuint m_fragmentShaderA;
		GLuint m_programA;
		GLuint m_vertexShaderB;
		GLuint m_fragmentShaderB;
		GLuint m_programB;
		GLuint m_vertexBufferA;
		GLuint m_vertexBufferB;
		GLint m_positionLocationA;
		GLint m_colorLocationA;
		GLint m_mvpLocationA;
		GLint m_tintLocationA;
		GLint m_positionLocationB;
		GLint m_colorLocationB;
		GLint m_mvpLocationB;
		GLint m_tintLocationB;
		bool m_drawReadyA;
		bool m_drawReadyB;
		uint64_t m_frameTimeSumUsec;
		uint64_t m_readbackPendingAdjustUsec;
		uint32_t m_frameTimeSamples;
		uint32_t m_frameCount;
		uint32_t m_glErrorCount;
		uint32_t m_programSwitchCount;
		uint32_t m_expectedTintAArgb;
		uint32_t m_expectedTintBArgb;
		uint32_t m_expectedClearArgb;
	};

	void MultiProgramTestApp::logVersion(void)
	{
		uint32_t version = sgxlGetVersion();
		getLog().info("multi_program_test: sgxlGetVersion=0x%08X (v%u.%u.%u)",
			(unsigned int)version,
			(unsigned int)((version >> 16) & 0xFFu),
			(unsigned int)((version >> 8) & 0xFFu),
			(unsigned int)(version & 0xFFu));
	}

	void MultiProgramTestApp::logLastError(const char *what)
	{
		int32_t error = sgxlGetLastError();
		getLog().info("multi_program_test: %s sgxlGetLastError=%d", what, (int)error);
	}

	void MultiProgramTestApp::logGlError(const char *what)
	{
		GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
		}

		getLog().info("multi_program_test: %s glGetError=0x%04X", what, (unsigned int)error);
	}

	GLuint MultiProgramTestApp::compileShader(const char *label, GLenum type,
		const GLchar *source)
	{
		getLog().info("multi_program_test: %s: calling glCreateShader(0x%04X)", label,
			(unsigned int)type);
		GLuint shader = glCreateShader(type);
		getLog().info("multi_program_test: %s: shader=%u", label, (unsigned int)shader);
		if (shader == 0)
		{
			logGlError(label);
			return 0;
		}

		glShaderSource(shader, 1, &source, 0);
		glCompileShader(shader);

		GLint compileStatus = 0;
		glGetShaderiv(shader, GL_COMPILE_STATUS, &compileStatus);

		GLint infoLength = 0;
		glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &infoLength);
		if (infoLength > 1)
		{
			GLchar infoLog[512];
			GLsizei length = 0;
			infoLog[0] = 0;
			glGetShaderInfoLog(shader, (GLsizei)sizeof(infoLog), &length, infoLog);
			infoLog[sizeof(infoLog) - 1] = 0;
			getLog().info("multi_program_test: %s: compile log: %s", label,
				(const char *)infoLog);
		}
		else
		{
			getLog().info("multi_program_test: %s: compile log: (none)", label);
		}

		getLog().info("multi_program_test: %s: compile_status=%d (%s)", label,
			(int)compileStatus, (compileStatus != 0) ? "TRUE" : "FALSE");
		logGlError(label);
		return shader;
	}

	GLuint MultiProgramTestApp::linkProgram(const char *label, GLuint vertexShader,
		GLuint fragmentShader)
	{
		getLog().info("multi_program_test: %s: calling glCreateProgram()", label);
		GLuint program = glCreateProgram();
		getLog().info("multi_program_test: %s: program=%u", label, (unsigned int)program);
		if (program == 0)
		{
			logGlError(label);
			return 0;
		}

		if (vertexShader != 0)
		{
			glAttachShader(program, vertexShader);
		}
		if (fragmentShader != 0)
		{
			glAttachShader(program, fragmentShader);
		}

		glLinkProgram(program);

		GLint linkStatus = 0;
		glGetProgramiv(program, GL_LINK_STATUS, &linkStatus);

		GLint infoLength = 0;
		glGetProgramiv(program, GL_INFO_LOG_LENGTH, &infoLength);
		if (infoLength > 1)
		{
			GLchar infoLog[512];
			GLsizei length = 0;
			infoLog[0] = 0;
			glGetProgramInfoLog(program, (GLsizei)sizeof(infoLog), &length, infoLog);
			infoLog[sizeof(infoLog) - 1] = 0;
			getLog().info("multi_program_test: %s: link log: %s", label,
				(const char *)infoLog);
		}
		else
		{
			getLog().info("multi_program_test: %s: link log: (none)", label);
		}

		getLog().info("multi_program_test: %s: link_status=%d (%s)", label,
			(int)linkStatus, (linkStatus != 0) ? "TRUE" : "FALSE");
		logGlError(label);
		return program;
	}

	void MultiProgramTestApp::resolveLocations(const char *label, GLuint program,
		const char *positionName, const char *colorName,
		const char *mvpName, const char *tintName,
		GLint *positionOut, GLint *colorOut, GLint *mvpOut, GLint *tintOut)
	{
		*positionOut = -1;
		*colorOut = -1;
		*mvpOut = -1;
		*tintOut = -1;
		if (program == 0)
		{
			return;
		}

		*positionOut = glGetAttribLocation(program, positionName);
		*colorOut = glGetAttribLocation(program, colorName);
		*mvpOut = glGetUniformLocation(program, mvpName);
		*tintOut = glGetUniformLocation(program, tintName);
		getLog().info("multi_program_test: %s: locations %s=%d %s=%d %s=%d %s=%d",
			label, positionName, (int)*positionOut, colorName, (int)*colorOut,
			mvpName, (int)*mvpOut, tintName, (int)*tintOut);
		logGlError(label);
	}

	void MultiProgramTestApp::setupTriangleBuffer(const char *label, GLuint *bufferOut)
	{
		*bufferOut = 0;
		glGenBuffers(1, bufferOut);
		getLog().info("multi_program_test: %s: glGenBuffers vbo=%u", label,
			(unsigned int)*bufferOut);
		if (*bufferOut != 0)
		{
			glBindBuffer(GL_ARRAY_BUFFER, *bufferOut);
			glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(kg_triangleVertices),
				kg_triangleVertices, GL_STATIC_DRAW);
		}
		logGlError(label);
	}

	void MultiProgramTestApp::drawProgram(GLuint program, GLuint vertexBuffer,
		GLint positionLocation, GLint colorLocation,
		GLint mvpLocation, GLint tintLocation,
		const GLfloat *mvp, const GLfloat *tint)
	{
		const GLsizei stride = (GLsizei)(6 * sizeof(GLfloat));

		glUseProgram(program);
		m_programSwitchCount++;

		{
			static int s_locLogs = 0;
			if (s_locLogs < 4)
			{
				s_locLogs++;
				getLog().info("LG2 locations prog=%u pos=%d col=%d mvp=%d tint=%d",
					(unsigned)program, (int)positionLocation, (int)colorLocation,
					(int)mvpLocation, (int)tintLocation);
			}
		}
		glUniformMatrix4fv(mvpLocation, 1, GL_FALSE, mvp);
		glUniform4f(tintLocation, tint[0], tint[1], tint[2], tint[3]);

		glBindBuffer(GL_ARRAY_BUFFER, vertexBuffer);
		glVertexAttribPointer(positionLocation, 3, GL_FLOAT, GL_FALSE, stride,
			reinterpret_cast<const void *>(0));
		glEnableVertexAttribArray(positionLocation);
		glVertexAttribPointer(colorLocation, 3, GL_FLOAT, GL_FALSE, stride,
			reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
		glEnableVertexAttribArray(colorLocation);

		glDrawArrays(GL_TRIANGLES, 0, 3);
	}

	void MultiProgramTestApp::renderFrame(uint32_t frameIndex)
	{
		const GLfloat angle = (GLfloat)frameIndex * kg_rotationDegreesPerFrame * kg_pi
			/ 180.0f;

		GLfloat mvpA[16];
		GLfloat mvpB[16];
		buildMvp(kg_leftCenterX, angle, mvpA);
		buildMvp(kg_rightCenterX, -angle, mvpB);

		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2],
			kg_clearColor[3]);
		glClear(GL_COLOR_BUFFER_BIT);

		/* Program A (left triangle), then program B (right triangle), every frame. */
		if (m_drawReadyA)
		{
			drawProgram(m_programA, m_vertexBufferA, m_positionLocationA,
				m_colorLocationA, m_mvpLocationA, m_tintLocationA, mvpA, kg_tintA);
		}

		if (m_drawReadyB)
		{
			drawProgram(m_programB, m_vertexBufferB, m_positionLocationB,
				m_colorLocationB, m_mvpLocationB, m_tintLocationB, mvpB, kg_tintB);
		}

		vglSwapBuffers(GL_FALSE);
	}

	void MultiProgramTestApp::logReadbackSkip(uint32_t frameNumber, const char *reason)
	{
		getLog().info("multi_program_test: READBACK frame=%u SKIP (%s)",
			(unsigned int)frameNumber, reason);
	}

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
		snprintf(name, sizeof(name), "ux0:data/dump_%s_f%u.raw", "multi",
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

void MultiProgramTestApp::verifyPresentedBuffer(uint32_t frameIndex)
	{
		const uint32_t frameNumber = frameIndex + 1u;

		getLog().info("multi_program_test: READBACK frame=%u: waiting for vblank, then reading the presented display buffer (display CDRAM is uncached: CPU read coherent with GPU writes)",
			(unsigned int)frameNumber);
glFinish(); // flush a pipelined present so the raw display read observes this frame
		sceDisplayWaitVblankStartMulti(1);

		SceDisplayFrameBuf frameBuffer;
		memset(&frameBuffer, 0, sizeof(frameBuffer));
		frameBuffer.size = sizeof(frameBuffer);
		const int32_t result = sceDisplayGetFrameBuf(&frameBuffer,
			SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
		getLog().info("multi_program_test: READBACK frame=%u: sceDisplayGetFrameBuf rc=0x%08X base=0x%08X pitch=%u width=%u height=%u pixelformat=0x%08X",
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

		getLog().info("multi_program_test: READBACK frame=%u: A8B8G8R8 = 4 bytes/pixel, memory byte order R,G,B,A (byte0=R byte1=G byte2=B byte3=A), word logged as 0xAARRGGBB",
			(unsigned int)frameNumber);

		const int32_t width = (int32_t)frameBuffer.width;
		const int32_t height = (int32_t)frameBuffer.height;
		const int32_t strideBytes = (int32_t)frameBuffer.pitch * 4;
		const uint8_t *base = (const uint8_t *)frameBuffer.base;

		/* Interior samples: the triangles rotate around their own centres, so points
		 * within +/-20 px of each half's centre are always inside the shape. */
		const int32_t leftCenterX = width / 4;
		const int32_t rightCenterX = (3 * width) / 4;
		const int32_t centerY = height / 2;
		uint32_t leftSamples[3];
		uint32_t rightSamples[3];
		for (int32_t i = 0; i < 3; i++)
		{
			const int32_t offset = (i - 1) * 20;
			leftSamples[i] = sampleDisplayPixel(base, strideBytes,
				leftCenterX + offset, centerY);
			rightSamples[i] = sampleDisplayPixel(base, strideBytes,
				rightCenterX + offset, centerY);
		}

		const uint32_t cornerTl = sampleDisplayPixel(base, strideBytes, 0, 0);
		const uint32_t cornerTr = sampleDisplayPixel(base, strideBytes, width - 1, 0);
		const uint32_t cornerBl = sampleDisplayPixel(base, strideBytes, 0, height - 1);
		const uint32_t cornerBr = sampleDisplayPixel(base, strideBytes, width - 1,
			height - 1);
		const uint32_t corners[4] = { cornerTl, cornerTr, cornerBl, cornerBr };

		getLog().info("multi_program_test: READBACK frame=%u: expected leftA=0x%08X rightB=0x%08X clear=0xFF%02X%02X%02X tolerance=%d (draw_readyA=%d draw_readyB=%d)",
			(unsigned int)frameNumber, (unsigned int)m_expectedTintAArgb,
			(unsigned int)m_expectedTintBArgb,
			(unsigned int)floatToByte(kg_clearColor[0]),
			(unsigned int)floatToByte(kg_clearColor[1]),
			(unsigned int)floatToByte(kg_clearColor[2]),
			kg_readbackTolerance, m_drawReadyA ? 1 : 0, m_drawReadyB ? 1 : 0);

		getLog().info("multi_program_test: READBACK frame=%u left_samples=[0x%08X 0x%08X 0x%08X] right_samples=[0x%08X 0x%08X 0x%08X] corners=[0x%08X 0x%08X 0x%08X 0x%08X]",
			(unsigned int)frameNumber,
			(unsigned int)leftSamples[0], (unsigned int)leftSamples[1],
			(unsigned int)leftSamples[2],
			(unsigned int)rightSamples[0], (unsigned int)rightSamples[1],
			(unsigned int)rightSamples[2],
			(unsigned int)corners[0], (unsigned int)corners[1],
			(unsigned int)corners[2], (unsigned int)corners[3]);

		bool leftMatchesA = true;
		bool rightMatchesB = true;
		bool leftDiffersFromB = true;
		bool rightDiffersFromA = true;
		int32_t leftMaxDiff = 0;
		int32_t rightMaxDiff = 0;
		for (int32_t i = 0; i < 3; i++)
		{
			const int32_t leftDiff = maxChannelDiff(leftSamples[i], m_expectedTintAArgb);
			const int32_t rightDiff = maxChannelDiff(rightSamples[i], m_expectedTintBArgb);
			if (leftDiff > leftMaxDiff)
			{
				leftMaxDiff = leftDiff;
			}
			if (rightDiff > rightMaxDiff)
			{
				rightMaxDiff = rightDiff;
			}
			if (leftDiff > kg_readbackTolerance)
			{
				leftMatchesA = false;
			}
			if (rightDiff > kg_readbackTolerance)
			{
				rightMatchesB = false;
			}
			if (maxChannelDiff(leftSamples[i], m_expectedTintBArgb) <= kg_readbackTolerance)
			{
				leftDiffersFromB = false;
			}
			if (maxChannelDiff(rightSamples[i], m_expectedTintAArgb) <= kg_readbackTolerance)
			{
				rightDiffersFromA = false;
			}
		}

		bool cornersMatch = true;
		int32_t badCorner = -1;
		for (int32_t i = 0; i < 4; i++)
		{
			if (maxChannelDiff(corners[i], m_expectedClearArgb) > kg_readbackTolerance)
			{
				cornersMatch = false;
				badCorner = i;
				break;
			}
		}

		const bool pass = m_drawReadyA && m_drawReadyB && leftMatchesA && rightMatchesB
			&& leftDiffersFromB && rightDiffersFromA && cornersMatch;

		char criterion[224];
		if (pass)
		{
			snprintf(criterion, sizeof(criterion),
				"left=A(0x%08X) right=B(0x%08X), tints distinct, corners=clear(0x%08X)",
				(unsigned int)m_expectedTintAArgb, (unsigned int)m_expectedTintBArgb,
				(unsigned int)m_expectedClearArgb);
		}
		else if (!m_drawReadyA || !m_drawReadyB)
		{
			snprintf(criterion, sizeof(criterion),
				"draw_readyA=%d draw_readyB=%d (program/link/location failure)",
				m_drawReadyA ? 1 : 0, m_drawReadyB ? 1 : 0);
		}
		else if (!leftMatchesA)
		{
			snprintf(criterion, sizeof(criterion),
				"left interior differs from A tint 0x%08X (max_diff=%d > %d)",
				(unsigned int)m_expectedTintAArgb, (int)leftMaxDiff,
				kg_readbackTolerance);
		}
		else if (!rightMatchesB)
		{
			snprintf(criterion, sizeof(criterion),
				"right interior differs from B tint 0x%08X (max_diff=%d > %d)",
				(unsigned int)m_expectedTintBArgb, (int)rightMaxDiff,
				kg_readbackTolerance);
		}
		else if (!leftDiffersFromB)
		{
			snprintf(criterion, sizeof(criterion),
				"left interior matches program B tint 0x%08X (program mix-up)",
				(unsigned int)m_expectedTintBArgb);
		}
		else if (!rightDiffersFromA)
		{
			snprintf(criterion, sizeof(criterion),
				"right interior matches program A tint 0x%08X (program mix-up)",
				(unsigned int)m_expectedTintAArgb);
		}
		else
		{
			const char *cornerNames[4] = { "tl", "tr", "bl", "br" };
			snprintf(criterion, sizeof(criterion),
				"corner %s=0x%08X not clear 0x%08X (tolerance %d)",
				(badCorner >= 0) ? cornerNames[badCorner] : "?",
				(unsigned int)((badCorner >= 0) ? corners[badCorner] : 0),
				(unsigned int)m_expectedClearArgb, kg_readbackTolerance);
		}

		getLog().info("multi_program_test: READBACK RESULT: %s (%s)",
			pass ? "PASS" : "FAIL", criterion);

		if (sgxlGetLastError() == SGXL_ERROR_BACKEND)
		{
			getLog().info("multi_program_test: READBACK note: sgxlGetLastError=SGXL_ERROR_BACKEND (no GPU render backend installed yet), FAIL is expected until the production IBackend renders both programs");
		}
	}

	int32_t MultiProgramTestApp::onInitialize(void)
	{
		m_sgxlInitialized = false;
		m_vertexShaderA = 0;
		m_fragmentShaderA = 0;
		m_programA = 0;
		m_vertexShaderB = 0;
		m_fragmentShaderB = 0;
		m_programB = 0;
		m_vertexBufferA = 0;
		m_vertexBufferB = 0;
		m_positionLocationA = -1;
		m_colorLocationA = -1;
		m_mvpLocationA = -1;
		m_tintLocationA = -1;
		m_positionLocationB = -1;
		m_colorLocationB = -1;
		m_mvpLocationB = -1;
		m_tintLocationB = -1;
		m_drawReadyA = false;
		m_drawReadyB = false;
		m_frameTimeSumUsec = 0;
		m_readbackPendingAdjustUsec = 0;
		m_frameTimeSamples = 0;
		m_frameCount = 0;
		m_glErrorCount = 0;
		m_programSwitchCount = 0;
		m_expectedTintAArgb = argbFromColor(kg_tintA);
		m_expectedTintBArgb = argbFromColor(kg_tintB);
		m_expectedClearArgb = argbFromColor(kg_clearColor);

		getLog().info("multi_program_test: BEGIN two-programs-in-one-frame test (120 frames)");
		getLog().info("multi_program_test: compile-time SGXL_VERSION=0x%08X (v%u.%u.%u)",
			(unsigned int)SGXL_VERSION,
			(unsigned int)SGXL_VERSION_MAJOR,
			(unsigned int)SGXL_VERSION_MINOR,
			(unsigned int)SGXL_VERSION_PATCH);

		getLog().info("multi_program_test: calling vglInit(0)");
		GLboolean initResult = vglInitExtended(0, 960, 544, 0x1000000, (SceGxmMultisampleMode)0);
		m_sgxlInitialized = true;
		getLog().info("multi_program_test: vglInit(0) returned %d (%s)",
			(int)initResult, (initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
		logLastError("after vglInit");
		logVersion();

		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2],
			kg_clearColor[3]);
		glClear(GL_COLOR_BUFFER_BIT);
		logGlError("initial clear");

		/* Program A: left triangle (red tint). */
		m_vertexShaderA = compileShader("A vertex", GL_VERTEX_SHADER,
			kg_vertexShaderSourceA);
		m_fragmentShaderA = compileShader("A fragment", GL_FRAGMENT_SHADER,
			kg_fragmentShaderSourceA);
		m_programA = linkProgram("A", m_vertexShaderA, m_fragmentShaderA);
		resolveLocations("A", m_programA, "aPositionA", "aColorA", "uMvpA", "uTintA",
			&m_positionLocationA, &m_colorLocationA, &m_mvpLocationA, &m_tintLocationA);
		setupTriangleBuffer("A", &m_vertexBufferA);

		/* Program B: right triangle (blue tint). */
		m_vertexShaderB = compileShader("B vertex", GL_VERTEX_SHADER,
			kg_vertexShaderSourceB);
		m_fragmentShaderB = compileShader("B fragment", GL_FRAGMENT_SHADER,
			kg_fragmentShaderSourceB);
		m_programB = linkProgram("B", m_vertexShaderB, m_fragmentShaderB);
		resolveLocations("B", m_programB, "aPositionB", "aColorB", "uMvpB", "uTintB",
			&m_positionLocationB, &m_colorLocationB, &m_mvpLocationB, &m_tintLocationB);
		setupTriangleBuffer("B", &m_vertexBufferB);

		m_drawReadyA = (m_programA != 0) && (m_positionLocationA >= 0)
			&& (m_colorLocationA >= 0) && (m_mvpLocationA >= 0)
			&& (m_tintLocationA >= 0);
		m_drawReadyB = (m_programB != 0) && (m_positionLocationB >= 0)
			&& (m_colorLocationB >= 0) && (m_mvpLocationB >= 0)
			&& (m_tintLocationB >= 0);

		getLog().info("multi_program_test: program A (aPositionA/aColorA, uMvpA/uTintA) draw_ready=%d",
			m_drawReadyA ? 1 : 0);
		getLog().info("multi_program_test: program B (aPositionB/aColorB, uMvpB/uTintB) draw_ready=%d",
			m_drawReadyB ? 1 : 0);
		getLog().info("multi_program_test: tints: A=0x%08X (red) B=0x%08X (blue), clear=0x%08X, tolerance=%d",
			(unsigned int)m_expectedTintAArgb, (unsigned int)m_expectedTintBArgb,
			(unsigned int)m_expectedClearArgb, kg_readbackTolerance);

		/* Vsinc/display present paces the loop; the harness should not add its own
		 * frame period on top of the flip wait. */
		setFramePeriodUsec(0);
		getLog().info("multi_program_test: ready: %u frames, alternating program A (left/red) then program B (right/blue) every frame (2 program switches/frame)",
			kg_targetFrames);
		getLog().info("multi_program_test: CPU readback verification at frame %u (display CDRAM is uncached, so CPU readback is coherent)",
			(unsigned int)kg_readbackFrameNumber);
		return 0;
	}

	void MultiProgramTestApp::onFrame(uint32_t frameIndex, uint32_t deltaUsec)
	{
		if (m_frameCount >= (uint32_t)kg_targetFrames)
		{
			return;
		}

		renderFrame(frameIndex);
		m_frameCount++;

		GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
			if (m_glErrorCount <= 5)
			{
				getLog().info("multi_program_test: frame=%u glGetError=0x%04X",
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
			getLog().info("multi_program_test: first frame: draw_readyA=%d draw_readyB=%d glGetError=0x%04X",
				m_drawReadyA ? 1 : 0, m_drawReadyB ? 1 : 0, (unsigned int)error);
		}

		if (m_frameCount == kg_readbackFrameNumber)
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

	void MultiProgramTestApp::releaseResources(void)
	{
		if (m_vertexBufferA != 0)
		{
			glDeleteBuffers(1, &m_vertexBufferA);
			m_vertexBufferA = 0;
		}
		if (m_vertexBufferB != 0)
		{
			glDeleteBuffers(1, &m_vertexBufferB);
			m_vertexBufferB = 0;
		}
		if (m_programA != 0)
		{
			glDeleteProgram(m_programA);
			m_programA = 0;
		}
		if (m_programB != 0)
		{
			glDeleteProgram(m_programB);
			m_programB = 0;
		}
		if (m_vertexShaderA != 0)
		{
			glDeleteShader(m_vertexShaderA);
			m_vertexShaderA = 0;
		}
		if (m_fragmentShaderA != 0)
		{
			glDeleteShader(m_fragmentShaderA);
			m_fragmentShaderA = 0;
		}
		if (m_vertexShaderB != 0)
		{
			glDeleteShader(m_vertexShaderB);
			m_vertexShaderB = 0;
		}
		if (m_fragmentShaderB != 0)
		{
			glDeleteShader(m_fragmentShaderB);
			m_fragmentShaderB = 0;
		}
		m_drawReadyA = false;
		m_drawReadyB = false;
	}

	void MultiProgramTestApp::finishTest(void)
	{
		uint32_t averageUsec = (m_frameTimeSamples > 0)
			? (uint32_t)(m_frameTimeSumUsec / (uint64_t)m_frameTimeSamples) : 0u;
		float fps = (averageUsec > 0) ? (1000000.0f / (float)averageUsec) : 0.0f;

		getLog().info("multi_program_test: frames=%u avg_us=%u fps=%.1f",
			(unsigned int)m_frameCount, (unsigned int)averageUsec, (double)fps);
		getLog().info("multi_program_test: programs_switched=%u (2 per frame, expected %u)",
			(unsigned int)m_programSwitchCount, (unsigned int)(kg_targetFrames * 2));
		getLog().info("multi_program_test: gl_errors=%u", (unsigned int)m_glErrorCount);

		getLog().info("multi_program_test: releasing GL resources");
		releaseResources();
		logGlError("after resource release");

		getLog().info("multi_program_test: calling sgxlTerminate()");
		sgxlTerminate();
		m_sgxlInitialized = false;
		logLastError("after sgxlTerminate");

		getLog().info("multi_program_test: DONE (clean exit)");
		requestExit();
	}

	void MultiProgramTestApp::onShutdown(void)
	{
		if (m_sgxlInitialized)
		{
			getLog().info("multi_program_test: shutdown before test end, releasing resources");
			releaseResources();
			sgxlTerminate();
			m_sgxlInitialized = false;
		}
	}
}

int main(void)
{
	MultiProgramTestApp app;
	return app.run();
}
