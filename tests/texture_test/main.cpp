/*
 * texture_test - textured rendering test app.
 *
 * Covers the texture path of the production draw back end with the standard public
 * GL API only:
 *   1. two 64x64 GL_RGBA textures are uploaded with glGenTextures/glBindTexture/
 *      glTexImage2D + glTexParameteri (NEAREST/LINEAR, CLAMP_TO_EDGE):
 *        texture 1: red/white 8x8 checkerboard,
 *        texture 2: blue/green 16x16 checkerboard,
 *   2. GL1 fixed-function path: a large centred quad textured with texture 1
 *      (glBegin/glEnd + glTexCoord2f) and a smaller quad textured with texture 2
 *      (texture binding switch inside the same frame),
 *   3. optional/informational GL2 sampler2D path: a small textured quad drawn with a
 *      separate GLSL ES 2.0 program (uniform sampler2D, glUniform1i to unit 0).
 *
 * All quads rotate/scale slightly over 120 frames, stay apart on screen, and the
 * background clear colour is distinct from every checker colour. At frame 60 the
 * presented display buffer is read back on the CPU (sceDisplayGetFrameBuf; display
 * CDRAM is uncached, so the read is coherent with GPU writes). Sample points are
 * mapped from screen space through the current quad transform back to texture space
 * (NEAREST filtering makes the expected texel colour exact), so the app can log a
 * programmatic PASS/FAIL: texture 1 pattern on quad 1, texture 2 pattern on quad 2,
 * and clear colour on the background. FPS/gl_errors are printed and the app exits
 * through the shared harness clean path.
 */

#include <kernel.h>
#include <display.h>

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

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
	const int32_t kg_targetFrames = 120;
	const uint32_t kg_readbackFrameNumber = 60;
	const int32_t kg_displayWidth = 960;
	const int32_t kg_displayHeight = 544;
	const int32_t kg_textureSize = 64;
	const int32_t kg_readbackTolerance = 4;
	const GLfloat kg_pi = 3.14159265358979f;

	/* Screen-space (pixel) coordinate system: the world is mapped 1:1 to pixels via
	 * ortho(0, 960, 544, 0, -1, 1), i.e. world (x, y) = pixel centre (x + 0.5, y + 0.5). */
	const GLfloat kg_clearColor[4] = { 0.1f, 0.0f, 0.2f, 1.0f };

	/* Quad placement/scale base values (pixels). */
	const GLfloat kg_quad1CenterX = 480.0f;
	const GLfloat kg_quad1CenterY = 272.0f;
	const GLfloat kg_quad1HalfSize = 160.0f;
	const GLfloat kg_quad2CenterX = 770.0f;
	const GLfloat kg_quad2CenterY = 430.0f;
	const GLfloat kg_quad2HalfSize = 48.0f;
	const GLfloat kg_gl2QuadCenterX = 170.0f;
	const GLfloat kg_gl2QuadCenterY = 120.0f;
	const GLfloat kg_gl2QuadHalfSize = 60.0f;

	const GLchar *const kg_gl2VertexShaderSource =
		"attribute vec2 aPosition;\n"
		"attribute vec2 aTexCoord;\n"
		"uniform mat4 uMvp;\n"
		"varying vec2 vTexCoord;\n"
		"void main()\n"
		"{\n"
		"	gl_Position = uMvp * vec4(aPosition, 0.0, 1.0);\n"
		"	vTexCoord = aTexCoord;\n"
		"}\n";

	const GLchar *const kg_gl2FragmentShaderSource =
		"precision mediump float;\n"
		"uniform sampler2D uTexture;\n"
		"varying vec2 vTexCoord;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = texture2D(uTexture, vTexCoord);\n"
		"}\n";

	/* Unit quad (6 vertices, 2 triangles): position (x, y) + texcoord (u, v). */
	const GLfloat kg_unitQuadVertices[24] =
	{
		-0.5f, -0.5f, 0.0f, 0.0f,
		 0.5f, -0.5f, 1.0f, 0.0f,
		 0.5f,  0.5f, 1.0f, 1.0f,
		-0.5f, -0.5f, 0.0f, 0.0f,
		 0.5f,  0.5f, 1.0f, 1.0f,
		-0.5f,  0.5f, 0.0f, 1.0f
	};

	struct QuadTransform
	{
		GLfloat m_centerX;
		GLfloat m_centerY;
		GLfloat m_halfSize;
		GLfloat m_angleRadians;
		GLfloat m_scale;
	};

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

	void fillCheckerTexture(uint8_t *pixels, int32_t squareSize,
		const uint8_t *evenColor, const uint8_t *oddColor)
	{
		for (int32_t y = 0; y < kg_textureSize; y++)
		{
			for (int32_t x = 0; x < kg_textureSize; x++)
			{
				const int32_t checker = ((x / squareSize) + (y / squareSize)) & 1;
				const uint8_t *color = (checker != 0) ? oddColor : evenColor;
				uint8_t *pixel = pixels
					+ (((y * kg_textureSize) + x) * 4);
				pixel[0] = color[0];
				pixel[1] = color[1];
				pixel[2] = color[2];
				pixel[3] = color[3];
			}
		}
	}

	/* Expected ARGB colour of the given texture at texel (tx, ty). Texture 1 is a
	 * red/white 8x8 checker, texture 2 a blue/green 16x16 checker. */
	uint32_t checkerColour(int32_t textureIndex, int32_t texelX, int32_t texelY)
	{
		if (textureIndex == 0)
		{
			const int32_t checker = ((texelX >> 3) + (texelY >> 3)) & 1;
			return (checker != 0) ? 0xFFFFFFFFu : 0xFFFF0000u;
		}

		const int32_t checker = ((texelX >> 4) + (texelY >> 4)) & 1;
		return (checker != 0) ? 0xFF00FF00u : 0xFF0000FFu;
	}

	/* Map a texel centre of the quad's texture through the quad transform (same values
	 * used to draw the quad this frame) back to the presented screen pixel. */
	bool texelToScreen(const QuadTransform &transform, int32_t texelX, int32_t texelY,
		int32_t *outPixelX, int32_t *outPixelY)
	{
		const GLfloat u = ((GLfloat)texelX + 0.5f) / (GLfloat)kg_textureSize;
		const GLfloat v = ((GLfloat)texelY + 0.5f) / (GLfloat)kg_textureSize;
		const GLfloat localX = (u - 0.5f) * 2.0f * transform.m_halfSize;
		const GLfloat localY = (v - 0.5f) * 2.0f * transform.m_halfSize;
		const GLfloat cosValue = cosf(transform.m_angleRadians);
		const GLfloat sinValue = sinf(transform.m_angleRadians);
		const GLfloat worldX = transform.m_centerX + transform.m_scale
			* ((cosValue * localX) - (sinValue * localY));
		const GLfloat worldY = transform.m_centerY + transform.m_scale
			* ((sinValue * localX) + (cosValue * localY));

		/* world = pixelCentre = pixel + 0.5 */
		const int32_t pixelX = (int32_t)worldX;
		const int32_t pixelY = (int32_t)worldY;
		if (pixelX < 0 || pixelX >= kg_displayWidth ||
			pixelY < 0 || pixelY >= kg_displayHeight)
		{
			return false;
		}

		*outPixelX = pixelX;
		*outPixelY = pixelY;
		return true;
	}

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

	/* Build the pixel-space ortho * model MVP for the unit quad. */
	void buildQuadMvp(const QuadTransform &transform, GLfloat *matrix)
	{
		GLfloat projection[16];
		memset(projection, 0, sizeof(projection));
		projection[0] = 2.0f / (GLfloat)kg_displayWidth;   /* 2 / (right - left) */
		projection[5] = -2.0f / (GLfloat)kg_displayHeight; /* 2 / (top - bottom), y down */
		projection[10] = -1.0f;
		projection[12] = -1.0f;
		projection[13] = 1.0f;
		projection[15] = 1.0f;

		const GLfloat halfExtent = transform.m_halfSize * 2.0f * transform.m_scale;
		const GLfloat cosValue = cosf(transform.m_angleRadians);
		const GLfloat sinValue = sinf(transform.m_angleRadians);

		GLfloat model[16];
		memset(model, 0, sizeof(model));
		model[0] = cosValue * halfExtent;   /* R * S, column 0 */
		model[1] = sinValue * halfExtent;
		model[4] = -sinValue * halfExtent;  /* R * S, column 1 */
		model[5] = cosValue * halfExtent;
		model[10] = 1.0f;
		model[12] = transform.m_centerX;
		model[13] = transform.m_centerY;
		model[15] = 1.0f;

		multiplyMat4(projection, model, matrix);
	}

	class TextureTestApp : public sgt::TestApp
	{
	protected:

		virtual const char *getAppName(void) const
		{
			return "texture_test";
		}

		virtual int32_t onInitialize(void);
		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec);
		virtual void onShutdown(void);

	private:

		void logVersion(void);
		void logLastError(const char *what);
		void logGlError(const char *what);
		void createTextures(void);
		GLuint compileShader(const char *label, GLenum type, const GLchar *source);
		void createGl2Program(void);
		void drawQuadGL1(const QuadTransform &transform, GLuint texture);
		void drawQuadGl2(const QuadTransform &transform, GLuint texture);
		void computeTransforms(uint32_t frameIndex);
		void renderFrame(uint32_t frameIndex);
		void verifyPresentedBuffer(uint32_t frameIndex);
		void logReadbackSkip(uint32_t frameNumber, const char *reason);
		void releaseResources(void);
		void finishTest(void);

		bool m_sgxlInitialized;
		bool m_texturesReady;
		// Supported by default: the fixed-function GL1 textured scene. The GL2 sampler2D
		// path is opt-in (tex_gl2_only / tex_both): mixing fixed-function and programmable
		// pipelines in one frame is not valid GL usage and is a known stress case.
		bool m_drawGl1 = true;
		bool m_drawGl2 = false;
		uint32_t m_targetFrames = kg_targetFrames;
		uint32_t m_readbackFrameNumber = kg_readbackFrameNumber;
		bool m_simpleTexturedDraw = false;
		bool m_pixelQuadDraw = false;
		GLuint m_texture1;
		GLuint m_texture2;
		uint8_t m_texture1Pixels[kg_textureSize * kg_textureSize * 4];
		uint8_t m_texture2Pixels[kg_textureSize * kg_textureSize * 4];
		GLuint m_gl2VertexShader;
		GLuint m_gl2FragmentShader;
		GLuint m_gl2Program;
		GLuint m_gl2QuadBuffer;
		GLint m_gl2PositionLocation;
		GLint m_gl2TexCoordLocation;
		GLint m_gl2MvpLocation;
		GLint m_gl2TextureLocation;
		bool m_gl2DrawReady;
		QuadTransform m_quad1;
		QuadTransform m_quad2;
		QuadTransform m_quadGl2;
		uint64_t m_frameTimeSumUsec;
		uint64_t m_readbackPendingAdjustUsec;
		uint32_t m_frameTimeSamples;
		uint32_t m_frameCount;
		uint32_t m_glErrorCount;
		uint32_t m_expectedClearArgb;
	};

	void TextureTestApp::logVersion(void)
	{
		uint32_t version = sgxlGetVersion();
		getLog().info("texture_test: sgxlGetVersion=0x%08X (v%u.%u.%u)",
			(unsigned int)version,
			(unsigned int)((version >> 16) & 0xFFu),
			(unsigned int)((version >> 8) & 0xFFu),
			(unsigned int)(version & 0xFFu));
	}

	void TextureTestApp::logLastError(const char *what)
	{
		int32_t error = sgxlGetLastError();
		getLog().info("texture_test: %s sgxlGetLastError=%d", what, (int)error);
	}

	void TextureTestApp::logGlError(const char *what)
	{
		GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
		}

		getLog().info("texture_test: %s glGetError=0x%04X", what, (unsigned int)error);
	}

	void TextureTestApp::createTextures(void)
	{
		static const uint8_t red[4] = { 255, 0, 0, 255 };
		static const uint8_t white[4] = { 255, 255, 255, 255 };
		static const uint8_t blue[4] = { 0, 0, 255, 255 };
		static const uint8_t green[4] = { 0, 255, 0, 255 };

		fillCheckerTexture(m_texture1Pixels, 8, red, white);
		fillCheckerTexture(m_texture2Pixels, 16, blue, green);

		glGenTextures(1, &m_texture1);
		getLog().info("texture_test: texture1 id=%u (red/white 8x8 checker, 64x64 GL_RGBA)",
			(unsigned int)m_texture1);
		if (m_texture1 != 0)
		{
			glBindTexture(GL_TEXTURE_2D, m_texture1);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, kg_textureSize, kg_textureSize, 0,
				GL_RGBA, GL_UNSIGNED_BYTE, m_texture1Pixels);
			logGlError("texture1 upload");
		}

		glGenTextures(1, &m_texture2);
		getLog().info("texture_test: texture2 id=%u (blue/green 16x16 checker, 64x64 GL_RGBA)",
			(unsigned int)m_texture2);
		if (m_texture2 != 0)
		{
			glBindTexture(GL_TEXTURE_2D, m_texture2);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, kg_textureSize, kg_textureSize, 0,
				GL_RGBA, GL_UNSIGNED_BYTE, m_texture2Pixels);
			logGlError("texture2 upload");
		}

		m_texturesReady = (m_texture1 != 0) && (m_texture2 != 0);
		getLog().info("texture_test: textures ready=%d (binding switch tested inside one frame)",
			m_texturesReady ? 1 : 0);
	}

	GLuint TextureTestApp::compileShader(const char *label, GLenum type,
		const GLchar *source)
	{
		getLog().info("texture_test: GL2 %s: calling glCreateShader(0x%04X)", label,
			(unsigned int)type);
		GLuint shader = glCreateShader(type);
		getLog().info("texture_test: GL2 %s: shader=%u", label, (unsigned int)shader);
		if (shader == 0)
		{
			logGlError(label);
			return 0;
		}

		glShaderSource(shader, 1, &source, 0);
		glCompileShader(shader);

		GLint compileStatus = 0;
		glGetShaderiv(shader, GL_COMPILE_STATUS, &compileStatus);
		getLog().info("texture_test: GL2 %s: compile_status=%d (%s)", label,
			(int)compileStatus, (compileStatus != 0) ? "TRUE" : "FALSE");
		logGlError(label);
		return shader;
	}

	void TextureTestApp::createGl2Program(void)
	{
		m_gl2VertexShader = compileShader("vertex", GL_VERTEX_SHADER,
			kg_gl2VertexShaderSource);
		m_gl2FragmentShader = compileShader("fragment", GL_FRAGMENT_SHADER,
			kg_gl2FragmentShaderSource);

		glGenBuffers(1, &m_gl2QuadBuffer);
		getLog().info("texture_test: GL2 quad VBO=%u (6 vertices, pos+texcoord)",
			(unsigned int)m_gl2QuadBuffer);
		if (m_gl2QuadBuffer != 0)
		{
			glBindBuffer(GL_ARRAY_BUFFER, m_gl2QuadBuffer);
			glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(kg_unitQuadVertices),
				kg_unitQuadVertices, GL_STATIC_DRAW);
		}

		m_gl2Program = glCreateProgram();
		getLog().info("texture_test: GL2 program=%u (uniform sampler2D uTexture)",
			(unsigned int)m_gl2Program);
		if (m_gl2Program != 0)
		{
			if (m_gl2VertexShader != 0)
			{
				glAttachShader(m_gl2Program, m_gl2VertexShader);
			}
			if (m_gl2FragmentShader != 0)
			{
				glAttachShader(m_gl2Program, m_gl2FragmentShader);
			}
			glLinkProgram(m_gl2Program);

			GLint linkStatus = 0;
			glGetProgramiv(m_gl2Program, GL_LINK_STATUS, &linkStatus);
			getLog().info("texture_test: GL2 link_status=%d (%s)", (int)linkStatus,
				(linkStatus != 0) ? "TRUE" : "FALSE");
			logGlError("GL2 linkProgram");

			m_gl2PositionLocation = glGetAttribLocation(m_gl2Program, "aPosition");
			m_gl2TexCoordLocation = glGetAttribLocation(m_gl2Program, "aTexCoord");
			m_gl2MvpLocation = glGetUniformLocation(m_gl2Program, "uMvp");
			m_gl2TextureLocation = glGetUniformLocation(m_gl2Program, "uTexture");
			getLog().info("texture_test: GL2 locations aPosition=%d aTexCoord=%d uMvp=%d uTexture=%d",
				(int)m_gl2PositionLocation, (int)m_gl2TexCoordLocation,
				(int)m_gl2MvpLocation, (int)m_gl2TextureLocation);
			logGlError("GL2 locations");

			m_gl2DrawReady = (linkStatus != 0) && (m_gl2PositionLocation >= 0)
				&& (m_gl2TexCoordLocation >= 0) && (m_gl2MvpLocation >= 0)
				&& (m_gl2TextureLocation >= 0) && (m_gl2QuadBuffer != 0);
		}

		getLog().info("texture_test: GL2 sampler2D path draw_ready=%d",
			m_gl2DrawReady ? 1 : 0);
	}

	void TextureTestApp::drawQuadGL1(const QuadTransform &transform, GLuint texture)
	{
		const GLfloat halfSize = transform.m_halfSize;
		const GLfloat cosValue = cosf(transform.m_angleRadians);
		const GLfloat sinValue = sinf(transform.m_angleRadians);

		GLfloat worldX[4];
		GLfloat worldY[4];
		const GLfloat localX[4] = { -halfSize, halfSize, halfSize, -halfSize };
		const GLfloat localY[4] = { -halfSize, -halfSize, halfSize, halfSize };
		for (int32_t i = 0; i < 4; i++)
		{
			worldX[i] = transform.m_centerX + transform.m_scale
				* ((cosValue * localX[i]) - (sinValue * localY[i]));
			worldY[i] = transform.m_centerY + transform.m_scale
				* ((sinValue * localX[i]) + (cosValue * localY[i]));
		}

		glBindTexture(GL_TEXTURE_2D, texture);
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		glBegin(GL_TRIANGLES);
		{
			static const int32_t indices[6] = { 0, 1, 2, 0, 2, 3 };
			static const GLfloat texCoords[4][2] = { { 0.0f, 0.0f }, { 1.0f, 0.0f },
				{ 1.0f, 1.0f }, { 0.0f, 1.0f } };
			for (int32_t i = 0; i < 6; i++)
			{
				const int32_t corner = indices[i];
				glTexCoord2f(texCoords[corner][0], texCoords[corner][1]);
				glVertex2f(worldX[corner], worldY[corner]);
			}
		}
		glEnd();
	}

	void TextureTestApp::drawQuadGl2(const QuadTransform &transform, GLuint texture)
	{
		GLfloat mvp[16];
		buildQuadMvp(transform, mvp);

		glUseProgram(m_gl2Program);
		glUniformMatrix4fv(m_gl2MvpLocation, 1, GL_FALSE, mvp);
		glUniform1i(m_gl2TextureLocation, 0);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, texture);
		glBindBuffer(GL_ARRAY_BUFFER, m_gl2QuadBuffer);

		const GLsizei stride = (GLsizei)(4 * sizeof(GLfloat));
		glVertexAttribPointer(m_gl2PositionLocation, 2, GL_FLOAT, GL_FALSE, stride,
			reinterpret_cast<const void *>(0));
		glEnableVertexAttribArray(m_gl2PositionLocation);
		glVertexAttribPointer(m_gl2TexCoordLocation, 2, GL_FLOAT, GL_FALSE, stride,
			reinterpret_cast<const void *>(static_cast<uintptr_t>(2 * sizeof(GLfloat))));
		glEnableVertexAttribArray(m_gl2TexCoordLocation);

		glDrawArrays(GL_TRIANGLES, 0, 6);
		glUseProgram(0);
	}

	void TextureTestApp::computeTransforms(uint32_t frameIndex)
	{
		const GLfloat phase = (GLfloat)(frameIndex % m_targetFrames)
			* (2.0f * kg_pi) / (GLfloat)kg_targetFrames;

		/* Large centred quad: slight rotation + scale breathing. */
		m_quad1.m_centerX = kg_quad1CenterX;
		m_quad1.m_centerY = kg_quad1CenterY;
		m_quad1.m_halfSize = kg_quad1HalfSize;
		m_quad1.m_angleRadians = (10.0f * kg_pi / 180.0f) * sinf(phase);
		m_quad1.m_scale = 1.0f + 0.06f * cosf(phase);

		/* Small second quad (different phase so the pair is not identical). */
		m_quad2.m_centerX = kg_quad2CenterX;
		m_quad2.m_centerY = kg_quad2CenterY;
		m_quad2.m_halfSize = kg_quad2HalfSize;
		m_quad2.m_angleRadians = (-8.0f * kg_pi / 180.0f) * sinf(phase + 0.6f);
		m_quad2.m_scale = 1.0f + 0.05f * cosf(phase + 0.4f);

		/* GL2 sampler2D quad (top-left, separate area). */
		m_quadGl2.m_centerX = kg_gl2QuadCenterX;
		m_quadGl2.m_centerY = kg_gl2QuadCenterY;
		m_quadGl2.m_halfSize = kg_gl2QuadHalfSize;
		m_quadGl2.m_angleRadians = (6.0f * kg_pi / 180.0f) * sinf(phase + 1.0f);
		m_quadGl2.m_scale = 1.0f + 0.05f * cosf(phase + 1.0f);
	}

	void TextureTestApp::renderFrame(uint32_t frameIndex)
	{
		computeTransforms(frameIndex);

		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2],
			kg_clearColor[3]);
		glClear(GL_COLOR_BUFFER_BIT);

		/* GL1 fixed-function path: quad 1 with texture 1, then quad 2 with texture 2
		 * (texture binding switch inside the same frame). */
		glUseProgram(0);
		glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
		if (m_simpleTexturedDraw && m_texturesReady && m_drawGl1)
		{
			// Identity transforms + NDC quad: isolates the textured FFP draw from the
			// app's pixel-space matrices/texture matrices.
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			if (m_pixelQuadDraw)
			{
				glOrthof(0.0f, (GLfloat)kg_displayWidth, (GLfloat)kg_displayHeight, 0.0f,
					-1.0f, 1.0f);
			}
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glBindTexture(GL_TEXTURE_2D, m_texture1);
			const GLfloat x0 = m_pixelQuadDraw ? 320.0f : -0.8f;
			const GLfloat y0 = m_pixelQuadDraw ? 112.0f : -0.8f;
			const GLfloat x1 = m_pixelQuadDraw ? 640.0f : 0.8f;
			const GLfloat y1 = m_pixelQuadDraw ? 432.0f : 0.8f;
			glBegin(GL_TRIANGLES);
			glTexCoord2f(0.0f, 0.0f); glVertex2f(x0, y0);
			glTexCoord2f(1.0f, 0.0f); glVertex2f(x1, y0);
			glTexCoord2f(1.0f, 1.0f); glVertex2f(x1, y1);
			glTexCoord2f(0.0f, 0.0f); glVertex2f(x0, y0);
			glTexCoord2f(1.0f, 1.0f); glVertex2f(x1, y1);
			glTexCoord2f(0.0f, 1.0f); glVertex2f(x0, y1);
			glEnd();
		}
		else if (m_texturesReady && m_drawGl1)
		{
			drawQuadGL1(m_quad1, m_texture1);
			drawQuadGL1(m_quad2, m_texture2);
		}

		/* GL2 sampler2D path (informational): separate program/texture unit. */
		if (m_gl2DrawReady && m_texturesReady && m_drawGl2)
		{
			drawQuadGl2(m_quadGl2, m_texture1);
		}

		vglSwapBuffers(GL_FALSE);
	}

	void TextureTestApp::logReadbackSkip(uint32_t frameNumber, const char *reason)
	{
		getLog().info("texture_test: READBACK frame=%u SKIP (%s)",
			(unsigned int)frameNumber, reason);
	}

	void TextureTestApp::verifyPresentedBuffer(uint32_t frameIndex)
	{
		// Diagnostic: dump both display buffers so the library and the app presentation
		// path can be told apart from the PC.
glFinish(); // flush a pipelined present before dumping internal display buffers
		sgxlDebugWriteDisplayBuffer(0, "ux0:data/texdump_b0.raw");
glFinish(); // flush a pipelined present before dumping internal display buffers
		sgxlDebugWriteDisplayBuffer(1, "ux0:data/texdump_b1.raw");
		getLog().info("texture_test: display buffers dumped to ux0:data/texdump_b*.raw");

		const uint32_t frameNumber = frameIndex + 1u;

		getLog().info("texture_test: READBACK frame=%u: waiting for vblank, then reading the presented display buffer (display CDRAM is uncached: CPU read coherent with GPU writes)",
			(unsigned int)frameNumber);
glFinish(); // flush a pipelined present so the raw display read observes this frame
		sceDisplayWaitVblankStartMulti(1);

		SceDisplayFrameBuf frameBuffer;
		memset(&frameBuffer, 0, sizeof(frameBuffer));
		frameBuffer.size = sizeof(frameBuffer);
		const int32_t result = sceDisplayGetFrameBuf(&frameBuffer,
			SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
		getLog().info("texture_test: READBACK frame=%u: sceDisplayGetFrameBuf rc=0x%08X base=0x%08X pitch=%u width=%u height=%u pixelformat=0x%08X",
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
		if (frameBuffer.width == 0 || frameBuffer.height == 0 ||
			frameBuffer.pitch < frameBuffer.width || frameBuffer.width > 4096u ||
			frameBuffer.height > 4096u)
		{
			logReadbackSkip(frameNumber, "invalid frame buffer dimensions/pitch");
			return;
		}

		getLog().info("texture_test: READBACK frame=%u: A8B8G8R8 = 4 bytes/pixel, memory byte order R,G,B,A (byte0=R byte1=G byte2=B byte3=A), word logged as 0xAARRGGBB",
			(unsigned int)frameNumber);

		const int32_t width = (int32_t)frameBuffer.width;
		const int32_t height = (int32_t)frameBuffer.height;
		const int32_t strideBytes = (int32_t)frameBuffer.pitch * 4;
		const uint8_t *base = (const uint8_t *)frameBuffer.base;

		if (width != kg_displayWidth || height != kg_displayHeight)
		{
			logReadbackSkip(frameNumber, "unexpected frame buffer resolution");
			return;
		}
		getLog().info("texture_test: READBACK frame=%u: expected tex1=red/white 8x8 checker (NEAREST), tex2=blue/green 16x16 checker, clear=0x%08X, tolerance=%d, textures_ready=%d, gl2_draw_ready=%d",
			(unsigned int)frameNumber, (unsigned int)m_expectedClearArgb,
			kg_readbackTolerance, m_texturesReady ? 1 : 0, m_gl2DrawReady ? 1 : 0);

		/* Sample texel centres that are at least 2 texels away from any checker square
		 * boundary, so NEAREST sampling and the +/-1 texel mapping error are harmless. */
		static const int32_t quad1Texels[6][2] = { { 4, 4 }, { 12, 4 }, { 4, 12 },
			{ 12, 12 }, { 20, 20 }, { 28, 28 } };
		static const int32_t quad2Texels[4][2] = { { 8, 8 }, { 24, 8 }, { 8, 24 },
			{ 24, 24 } };
		static const int32_t gl2Texels[4][2] = { { 4, 4 }, { 12, 4 }, { 4, 12 },
			{ 20, 20 } };
		static const int32_t backgroundPoints[8][2] = { { 10, 10 }, { 950, 10 },
			{ 10, 534 }, { 950, 534 }, { 480, 40 }, { 40, 272 }, { 920, 272 },
			{ 480, 500 } };

		uint32_t quad1Samples[6];
		uint32_t quad1Expected[6];
		int32_t quad1PixelX[6];
		int32_t quad1PixelY[6];
		bool quad1Pass = m_texturesReady;
		for (int32_t i = 0; i < 6; i++)
		{
			quad1Expected[i] = checkerColour(0, quad1Texels[i][0], quad1Texels[i][1]);
			quad1Samples[i] = 0;
			quad1PixelX[i] = 0;
			quad1PixelY[i] = 0;
			if (texelToScreen(m_quad1, quad1Texels[i][0], quad1Texels[i][1],
				&quad1PixelX[i], &quad1PixelY[i]))
			{
				quad1Samples[i] = sampleDisplayPixel(base, strideBytes,
					quad1PixelX[i], quad1PixelY[i]);
			}
			const uint32_t wrongTexture = checkerColour(1, quad1Texels[i][0],
				quad1Texels[i][1]);
			const bool matchesExpected = maxChannelDiff(quad1Samples[i],
				quad1Expected[i]) <= kg_readbackTolerance;
			const bool notSwappedTexture = maxChannelDiff(quad1Samples[i],
				wrongTexture) > kg_readbackTolerance;
			if (!matchesExpected || !notSwappedTexture)
			{
				quad1Pass = false;
			}
		}

		uint32_t quad2Samples[4];
		uint32_t quad2Expected[4];
		int32_t quad2PixelX[4];
		int32_t quad2PixelY[4];
		bool quad2Pass = m_texturesReady;
		for (int32_t i = 0; i < 4; i++)
		{
			quad2Expected[i] = checkerColour(1, quad2Texels[i][0], quad2Texels[i][1]);
			quad2Samples[i] = 0;
			quad2PixelX[i] = 0;
			quad2PixelY[i] = 0;
			if (texelToScreen(m_quad2, quad2Texels[i][0], quad2Texels[i][1],
				&quad2PixelX[i], &quad2PixelY[i]))
			{
				quad2Samples[i] = sampleDisplayPixel(base, strideBytes,
					quad2PixelX[i], quad2PixelY[i]);
			}
			const uint32_t wrongTexture = checkerColour(0, quad2Texels[i][0],
				quad2Texels[i][1]);
			const bool matchesExpected = maxChannelDiff(quad2Samples[i],
				quad2Expected[i]) <= kg_readbackTolerance;
			const bool notSwappedTexture = maxChannelDiff(quad2Samples[i],
				wrongTexture) > kg_readbackTolerance;
			if (!matchesExpected || !notSwappedTexture)
			{
				quad2Pass = false;
			}
		}

		uint32_t backgroundSamples[8];
		bool backgroundPass = true;
		for (int32_t i = 0; i < 8; i++)
		{
			backgroundSamples[i] = sampleDisplayPixel(base, strideBytes,
				backgroundPoints[i][0], backgroundPoints[i][1]);
			if (maxChannelDiff(backgroundSamples[i], m_expectedClearArgb)
				> kg_readbackTolerance)
			{
				backgroundPass = false;
			}
		}

		/* Informational GL2 sampler2D verification (does not gate the main RESULT). */
		uint32_t gl2Samples[4];
		uint32_t gl2Expected[4];
		bool gl2Pass = m_gl2DrawReady && m_texturesReady && m_drawGl2;
		for (int32_t i = 0; i < 4; i++)
		{
			gl2Expected[i] = checkerColour(0, gl2Texels[i][0], gl2Texels[i][1]);
			gl2Samples[i] = 0;
			int32_t pixelX = 0;
			int32_t pixelY = 0;
			if (texelToScreen(m_quadGl2, gl2Texels[i][0], gl2Texels[i][1],
				&pixelX, &pixelY))
			{
				gl2Samples[i] = sampleDisplayPixel(base, strideBytes, pixelX, pixelY);
			}
			if (maxChannelDiff(gl2Samples[i], gl2Expected[i]) > kg_readbackTolerance)
			{
				gl2Pass = false;
			}
		}

		/* Log the sampled values (screen pixel coordinates + got/expected colours). */
		char quad1Text[512];
		int32_t length = 0;
		length += snprintf(quad1Text + length, sizeof(quad1Text) - (size_t)length,
			"quad1(tex1)");
		for (int32_t i = 0; i < 6; i++)
		{
			length += snprintf(quad1Text + length, sizeof(quad1Text) - (size_t)length,
				" px%d=(%d,%d)got=0x%08Xexp=0x%08X", (int)i, (int)quad1PixelX[i],
				(int)quad1PixelY[i], (unsigned int)quad1Samples[i],
				(unsigned int)quad1Expected[i]);
		}
		getLog().info("texture_test: READBACK frame=%u %s", (unsigned int)frameNumber,
			quad1Text);

		char quad2Text[384];
		length = 0;
		length += snprintf(quad2Text + length, sizeof(quad2Text) - (size_t)length,
			"quad2(tex2)");
		for (int32_t i = 0; i < 4; i++)
		{
			length += snprintf(quad2Text + length, sizeof(quad2Text) - (size_t)length,
				" px%d=(%d,%d)got=0x%08Xexp=0x%08X", (int)i, (int)quad2PixelX[i],
				(int)quad2PixelY[i], (unsigned int)quad2Samples[i],
				(unsigned int)quad2Expected[i]);
		}
		getLog().info("texture_test: READBACK frame=%u %s", (unsigned int)frameNumber,
			quad2Text);

		char backgroundText[384];
		length = 0;
		length += snprintf(backgroundText + length, sizeof(backgroundText) - (size_t)length,
			"background exp=0x%08X", (unsigned int)m_expectedClearArgb);
		for (int32_t i = 0; i < 8; i++)
		{
			length += snprintf(backgroundText + length,
				sizeof(backgroundText) - (size_t)length, " got=0x%08X",
				(unsigned int)backgroundSamples[i]);
		}
		getLog().info("texture_test: READBACK frame=%u %s", (unsigned int)frameNumber,
			backgroundText);

		char gl2Text[384];
		length = 0;
		length += snprintf(gl2Text + length, sizeof(gl2Text) - (size_t)length,
			"gl2_sampler2D %s", !m_drawGl2 ? "SKIP" : (gl2Pass ? "PASS" : "FAIL"));
		for (int32_t i = 0; i < 4; i++)
		{
			length += snprintf(gl2Text + length, sizeof(gl2Text) - (size_t)length,
				" got=0x%08Xexp=0x%08X", (unsigned int)gl2Samples[i],
				(unsigned int)gl2Expected[i]);
		}
		getLog().info("texture_test: READBACK frame=%u %s (informational, does not gate the main RESULT)",
			(unsigned int)frameNumber, gl2Text);

		const bool pass = quad1Pass && quad2Pass && backgroundPass;
		char criterion[224];
		if (pass)
		{
			snprintf(criterion, sizeof(criterion),
				"quad1=tex1 red/white pattern, quad2=tex2 blue/green pattern (binding switch ok), background=clear 0x%08X",
				(unsigned int)m_expectedClearArgb);
		}
		else if (!m_texturesReady)
		{
			snprintf(criterion, sizeof(criterion),
				"textures not ready (tex1=%u tex2=%u)",
				(unsigned int)m_texture1, (unsigned int)m_texture2);
		}
		else if (!quad1Pass)
		{
			snprintf(criterion, sizeof(criterion),
				"quad1 (texture 1) samples do not match red/white pattern within %d (or look like texture 2)",
				kg_readbackTolerance);
		}
		else if (!quad2Pass)
		{
			snprintf(criterion, sizeof(criterion),
				"quad2 (texture 2) samples do not match blue/green pattern within %d (or look like texture 1)",
				kg_readbackTolerance);
		}
		else
		{
			snprintf(criterion, sizeof(criterion),
				"background samples not clear colour 0x%08X within %d",
				(unsigned int)m_expectedClearArgb, kg_readbackTolerance);
		}

		getLog().info("texture_test: READBACK RESULT: %s (%s)", pass ? "PASS" : "FAIL",
			criterion);
		getLog().info("texture_test: READBACK note: display buffer is uncached CDRAM, so this CPU read is coherent with the GPU-written pixels");

		if (sgxlGetLastError() == SGXL_ERROR_BACKEND)
		{
			getLog().info("texture_test: READBACK note: sgxlGetLastError=SGXL_ERROR_BACKEND (no GPU render backend installed yet), FAIL is expected until the production IBackend renders the textured quads");
		}
	}

	int32_t TextureTestApp::onInitialize(void)
	{
		{
			// Optional override: ux0:data/sgxl_test_frames.txt shortens the run (and moves
			// the readback frame proportionally) so hardware runs stay quick.
			FILE *frameFile = fopen("ux0:data/sgxl_test_frames.txt", "rb");
			if (frameFile != 0)
			{
				char text[32];
				const size_t got = fread(text, 1, sizeof(text) - 1u, frameFile);
				fclose(frameFile);
				text[got] = 0;
				const long value = strtol(text, 0, 0);
				if (value >= 8)
				{
					m_targetFrames = (uint32_t)value;
					m_readbackFrameNumber = (m_targetFrames * 3u) / 5u;
					if (m_readbackFrameNumber < 2u)
					{
						m_readbackFrameNumber = 2u;
					}
				}
			}
		}
		{
			FILE *gl1Flag = fopen("ux0:data/tex_gl1_only.txt", "rb");
			if (gl1Flag != 0) { fclose(gl1Flag); m_drawGl2 = false; }
			FILE *gl2Flag = fopen("ux0:data/tex_gl2_only.txt", "rb");
			if (gl2Flag != 0) { fclose(gl2Flag); m_drawGl1 = false; m_drawGl2 = true; }
			FILE *bothFlag = fopen("ux0:data/tex_both.txt", "rb");
			if (bothFlag != 0) { fclose(bothFlag); m_drawGl1 = true; m_drawGl2 = true; }
			FILE *noneFlag = fopen("ux0:data/tex_none.txt", "rb");
			if (noneFlag != 0) { fclose(noneFlag); m_drawGl1 = false; m_drawGl2 = false; }
			FILE *simpleFlag = fopen("ux0:data/tex_simple.txt", "rb");
			if (simpleFlag != 0) { fclose(simpleFlag); m_simpleTexturedDraw = true; }
			FILE *pixelFlag = fopen("ux0:data/tex_pixelquad.txt", "rb");
			if (pixelFlag != 0) { fclose(pixelFlag); m_simpleTexturedDraw = true; m_pixelQuadDraw = true; }
			getLog().info("texture_test: isolation flags gl1=%d gl2=%d",
				m_drawGl1 ? 1 : 0, m_drawGl2 ? 1 : 0);
		}

		m_sgxlInitialized = false;
		m_texturesReady = false;
		m_texture1 = 0;
		m_texture2 = 0;
		m_gl2VertexShader = 0;
		m_gl2FragmentShader = 0;
		m_gl2Program = 0;
		m_gl2QuadBuffer = 0;
		m_gl2PositionLocation = -1;
		m_gl2TexCoordLocation = -1;
		m_gl2MvpLocation = -1;
		m_gl2TextureLocation = -1;
		m_gl2DrawReady = false;
		m_frameTimeSumUsec = 0;
		m_readbackPendingAdjustUsec = 0;
		m_frameTimeSamples = 0;
		m_frameCount = 0;
		m_glErrorCount = 0;
		m_expectedClearArgb = argbFromColor(kg_clearColor);
		memset(&m_quad1, 0, sizeof(m_quad1));
		memset(&m_quad2, 0, sizeof(m_quad2));
		memset(&m_quadGl2, 0, sizeof(m_quadGl2));

		getLog().info("texture_test: BEGIN textured rendering test (120 frames, GL1 checker quads + GL2 sampler2D)");
		getLog().info("texture_test: compile-time SGXL_VERSION=0x%08X (v%u.%u.%u)",
			(unsigned int)SGXL_VERSION,
			(unsigned int)SGXL_VERSION_MAJOR,
			(unsigned int)SGXL_VERSION_MINOR,
			(unsigned int)SGXL_VERSION_PATCH);

		getLog().info("texture_test: calling vglInit(0)");
		GLboolean initResult = vglInitExtended(0, 960, 544, 0x1000000, (SceGxmMultisampleMode)0);
		m_sgxlInitialized = true;
		getLog().info("texture_test: vglInit(0) returned %d (%s)",
			(int)initResult, (initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
		logLastError("after vglInit");
		logVersion();

		/* Pixel-space projection: world (x, y) maps 1:1 to screen pixels, y down. */
		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		glMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		glOrthof(0.0f, (GLfloat)kg_displayWidth, (GLfloat)kg_displayHeight, 0.0f,
			-1.0f, 1.0f);
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		glEnable(GL_TEXTURE_2D);
		glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2],
			kg_clearColor[3]);
		glClear(GL_COLOR_BUFFER_BIT);
		logGlError("initial state + clear");

		createTextures();
		createGl2Program();

		setFramePeriodUsec(0);
		getLog().info("texture_test: ready: %u frames, quad1(tex1) + quad2(tex2) GL1 path, GL2 sampler2D quad, animated rotation/scale, frame pacing=unlimited (vsync paced)",
			(unsigned int)m_targetFrames);
		getLog().info("texture_test: CPU readback verification at frame %u (display CDRAM is uncached, so CPU readback is coherent)",
			(unsigned int)m_readbackFrameNumber);
		return 0;
	}

	void TextureTestApp::onFrame(uint32_t frameIndex, uint32_t deltaUsec)
	{
		if (m_frameCount >= m_targetFrames)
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
				getLog().info("texture_test: frame=%u glGetError=0x%04X",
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
			getLog().info("texture_test: first frame: textures_ready=%d gl2_draw_ready=%d glGetError=0x%04X",
				m_texturesReady ? 1 : 0, m_gl2DrawReady ? 1 : 0, (unsigned int)error);
		}

		if (m_frameCount == m_readbackFrameNumber)
		{
			const uint64_t readbackStartUsec = sgt::getProcessTimeUsec();
			verifyPresentedBuffer(frameIndex);
			m_readbackPendingAdjustUsec = sgt::getProcessTimeUsec() - readbackStartUsec;
		}

		if (m_frameCount >= m_targetFrames)
		{
			finishTest();
		}
	}

	void TextureTestApp::releaseResources(void)
	{
		if (m_gl2QuadBuffer != 0)
		{
			glDeleteBuffers(1, &m_gl2QuadBuffer);
			m_gl2QuadBuffer = 0;
		}
		if (m_gl2Program != 0)
		{
			glDeleteProgram(m_gl2Program);
			m_gl2Program = 0;
		}
		if (m_gl2VertexShader != 0)
		{
			glDeleteShader(m_gl2VertexShader);
			m_gl2VertexShader = 0;
		}
		if (m_gl2FragmentShader != 0)
		{
			glDeleteShader(m_gl2FragmentShader);
			m_gl2FragmentShader = 0;
		}
		GLuint textures[2] = { m_texture1, m_texture2 };
		if (textures[0] != 0 || textures[1] != 0)
		{
			glDeleteTextures(2, textures);
		}
		m_texture1 = 0;
		m_texture2 = 0;
		m_texturesReady = false;
		m_gl2DrawReady = false;
	}

	void TextureTestApp::finishTest(void)
	{
		uint32_t averageUsec = (m_frameTimeSamples > 0)
			? (uint32_t)(m_frameTimeSumUsec / (uint64_t)m_frameTimeSamples) : 0u;
		float fps = (averageUsec > 0) ? (1000000.0f / (float)averageUsec) : 0.0f;

		getLog().info("texture_test: frames=%u avg_us=%u fps=%.1f",
			(unsigned int)m_frameCount, (unsigned int)averageUsec, (double)fps);
		getLog().info("texture_test: gl_errors=%u", (unsigned int)m_glErrorCount);

		getLog().info("texture_test: releasing GL resources");
		releaseResources();
		logGlError("after resource release");

		getLog().info("texture_test: calling sgxlTerminate()");
		sgxlTerminate();
		m_sgxlInitialized = false;
		logLastError("after sgxlTerminate");

		getLog().info("texture_test: DONE (clean exit)");
		requestExit();
	}

	void TextureTestApp::onShutdown(void)
	{
		if (m_sgxlInitialized)
		{
			getLog().info("texture_test: shutdown before test end, releasing resources");
			releaseResources();
			sgxlTerminate();
			m_sgxlInitialized = false;
		}
	}
}

int main(void)
{
	TextureTestApp app;
	return app.run();
}
