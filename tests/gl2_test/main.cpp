/*
 * gl2_test - GL2 (GLSL ES 2.0) rotating triangle test for sgxl.
 *
 * Loads app0:sgxl.suprx (user module list + import stub), brings the library up
 * with vglInit(0), creates the default 960x544 display back buffer through
 * the library's Display path (plain GL calls only, no EGL), then renders a
 * per-vertex coloured rotating triangle with a GLSL ES 2.0 program:
 *   vertex shader:   attribute aPosition/aColor, uniform mat4 uMvp
 *   fragment shader: varying vColor -> gl_FragColor
 * The MVP (rotation + ortho projection) is computed on the CPU every frame.
 * After 300 frames it logs average frame time / FPS over UART, calls
 * sgxlTerminate() and exits through the harness clean path.
 *
 * Shader compile/link status and info logs are printed; no hard assertions, so
 * the on-device log reports the full shader pipeline/backend state.
 */

#include <stdlib.h>
#include <kernel.h>
#include <display.h>

// PS TV-only display capability query (declared by the vdsuite user display header; the base
// SDK <display.h> the build resolves does not carry it).
extern "C" int sceDisplayGetMaximumFrameBufResolution(int *width, int *height);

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
#include <sgxl/egl.h>

#include "test_app.h"
#include "sgxl_test_options.h"
#include <vitaGL.h>

namespace
{
	const int32_t kg_targetFrames = 60;
	const int32_t kg_progressIntervalFrames = 60;
	const int32_t kg_displayWidth = 960;
	const int32_t kg_displayHeight = 544;
	const GLfloat kg_aspectRatio = (GLfloat)kg_displayWidth / (GLfloat)kg_displayHeight;
	const GLfloat kg_pi = 3.14159265358979f;
	const GLfloat kg_rotationDegreesPerFrame = 3.0f;
	const GLfloat kg_clearColor[4] = { 0.02f, 0.03f, 0.08f, 1.0f };

/* CPU readback verification of the presented display buffer.
	 * Display buffers are CDRAM; the SCE SDK always allocates CDRAM uncached (Memory
	 * Caching Modes), so CPU reads are coherent with GPU writes and repeated readbacks
	 * are safe. Sampling at frames 120 and 240 gives two independent results. */
	const uint32_t kg_readbackFrameFirst = 30;
	const uint32_t kg_readbackFrameSecond = 45;
	const int32_t kg_readbackTolerance = 10;
	const int32_t kg_readbackGeometryThreshold = 24;

	/* A8B8G8R8 is stored in memory as byte0=R byte1=G byte2=B byte3=A (opaque red is the
	 * word 0xFF0000FF); logged values use 0xAARRGGBB. */
	uint32_t packArgb(uint8_t alpha, uint8_t red, uint8_t green, uint8_t blue)
	{
		return ((uint32_t)alpha << 24) | ((uint32_t)red << 16) | ((uint32_t)green << 8)
			| (uint32_t)blue;
	}

	uint32_t expectedClearColor(void)
	{
		int32_t red = (int32_t)(kg_clearColor[0] * 255.0f + 0.5f);
		int32_t green = (int32_t)(kg_clearColor[1] * 255.0f + 0.5f);
		int32_t blue = (int32_t)(kg_clearColor[2] * 255.0f + 0.5f);
		int32_t alpha = (int32_t)(kg_clearColor[3] * 255.0f + 0.5f);
		if (red < 0) { red = 0; }
		if (red > 255) { red = 255; }
		if (green < 0) { green = 0; }
		if (green > 255) { green = 255; }
		if (blue < 0) { blue = 0; }
		if (blue > 255) { blue = 255; }
		if (alpha < 0) { alpha = 0; }
		if (alpha > 255) { alpha = 255; }
		return packArgb((uint8_t)alpha, (uint8_t)red, (uint8_t)green, (uint8_t)blue);
	}

	/* Debug: dump the whole presented display buffer to ux0:data/dump_<tag>_f<frame>.raw
	 * (raw A8B8G8R8 rows, pitch bytes) when ux0:data/sgxl_dump.txt exists. Lets the PC
	 * analyse the complete image instead of a few sampled pixels. */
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
		snprintf(name, sizeof(name), "ux0:data/dump_gl2_f%u.raw", (unsigned int)frameIndex);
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

	/* Largest amount by which any (R,G,B) channel of color is above reference. */
	int32_t maxChannelAbove(uint32_t color, uint32_t reference)
	{
		int32_t maxAbove = 0;
		for (int32_t shift = 0; shift <= 16; shift += 8)
		{
			const int32_t diff = (int32_t)((color >> shift) & 0xFFu)
				- (int32_t)((reference >> shift) & 0xFFu);
			if (diff > maxAbove)
			{
				maxAbove = diff;
			}
		}
		return maxAbove;
	}

	/* Interleaved triangle: position (x, y, z) + colour (r, g, b), 6 floats/vertex. */
	const GLfloat kg_triangleVertices[18] =
	{
		 0.00f,  0.60f, 0.0f, 1.00f, 0.15f, 0.15f,
		-0.55f, -0.45f, 0.0f, 0.15f, 1.00f, 0.15f,
		 0.55f, -0.45f, 0.0f, 0.15f, 0.25f, 1.00f
	};

	const GLchar *const kg_vertexShaderSource =
		"attribute vec3 aPosition;\n"
		"attribute vec4 aColor;\n"
		"uniform mat4 uMvp;\n"
		"varying vec4 vColor;\n"
		"void main()\n"
		"{\n"
		"	gl_Position = uMvp * vec4(aPosition, 1.0);\n"
		"	gl_PointSize = 120.0;\n"
		"	vColor = aColor;\n"
		"}\n";

	const GLchar *const kg_fragmentShaderSource =
		"precision mediump float;\n"
		"varying vec4 vColor;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = vColor;\n"
		"}\n";

	/* Discard self-test fragment shader (flag ux0:data/sgxl_gl2_discard.txt): Cg/GLSL
	 * `discard` lowers to a two-phase pixel program with a GXP constant block, so this
	 * validates phased user-shader pixels end-to-end (left quad kept, right quad cut). */
	const GLchar *const kg_discardFragmentShaderSource =
		"precision mediump float;\n"
		"varying vec4 vColor;\n"
		"uniform float uCut;\n"
		"void main()\n"
		"{\n"
		"	if (vColor.a < uCut) discard;\n"
		"	gl_FragColor = vColor;\n"
		"}\n";

	/* FBO self-test: textured quad that samples the off-screen render target. */
	const GLchar *const kg_fboVertexShaderSource =
		"attribute vec2 aPosition;\n"
		"attribute vec2 aTexCoord;\n"
		"varying vec2 vTexCoord;\n"
		"void main()\n"
		"{\n"
		"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
		"	vTexCoord = aTexCoord;\n"
		"}\n";

	const GLchar *const kg_fboFragmentShaderSource =
		"precision mediump float;\n"
		"uniform sampler2D uTexture;\n"
		"varying vec2 vTexCoord;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = texture2D(uTexture, vTexCoord);\n"
		"}\n";

	/* WPOS shader: outputs the special WPOS/fragment-coordinate payload so the CPU readback
	 * can decode the actual hardware semantics (window coords vs clip position).
	 *   R = gl_FragCoord.z, G = gl_FragCoord.w, B = gl_FragCoord.z / gl_FragCoord.w. */
	const GLchar *const kg_fragCoordProbeShaderSource =
		"precision highp float;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = vec4(gl_FragCoord.z, gl_FragCoord.w,\n"
		"		gl_FragCoord.z / gl_FragCoord.w, 1.0);\n"
		"}\n";

	// vglSetDisplayCallback compatibility: the callback is invoked once per presented frame.
static volatile uint32_t g_displayCallbackCalls = 0;
static uint32_t g_splashCallbackCalls = 0u;
static GLboolean splashTestCallback(const vglSplashDetails *details)
{
	(void)details;
	g_splashCallbackCalls++;
	return GL_TRUE;
}
static void displayCallbackProbe(void *framebuffer)
{
	(void)framebuffer;
	g_displayCallbackCalls++;
}

class Gl2TestApp : public sgt::TestApp
	{

	/* Optional override: ux0:data/sgxl_test_frames.txt sets the frame count
	 * (and derives the readback frames) so hardware runs stay short. */
	uint32_t m_targetFrames = kg_targetFrames;
	uint32_t m_readbackFirst = kg_readbackFrameFirst;
	uint32_t m_readbackSecond = kg_readbackFrameSecond;
	// FBO self-test: even frames are off-screen-only (no display commands), so a readback
	// due on such a frame is deferred to the next display frame (which presents a complete
	// scene and the sampling quad).
	bool m_readbackPending = false;
	// True when the frame just rendered drew the display scene (false on FBO off-screen
	// frames, which draw nothing to the display).
	bool m_displayFrameDrawn = true;
	bool m_skipDraw = false;
	bool m_useFfp = false;
	bool m_stageDump = false;
	void loadFrameLimit()
	{
		FILE *ffpFlag = fopen("ux0:data/sgxl_gl2_ffp.txt", "rb");
		m_useFfp = ffpFlag != 0;
		if (ffpFlag != 0)
		{
			fclose(ffpFlag);
		}
		FILE *probeEarly = fopen("ux0:data/sgxl_gl2_fragcoord.txt", "rb");
		m_fragCoordProbe = probeEarly != 0;
		if (probeEarly != 0)
		{
			fclose(probeEarly);
		}
		FILE *blendEarly = fopen("ux0:data/sgxl_blend_test.txt", "rb");
		m_blendTest = blendEarly != 0;
		if (blendEarly != 0)
		{
			fclose(blendEarly);
		}
		FILE *pointsProbeEarly = fopen("ux0:data/sgxl_gl2_points.txt", "rb");
	m_pointsProbe = false;
	if (pointsProbeEarly != 0)
	{
		fclose(pointsProbeEarly);
		m_pointsProbe = true;
	}
	FILE *pointsOnlyEarly = fopen("ux0:data/sgxl_gl2_pointsonly.txt", "rb");
		m_pointsOnlyProbe = pointsOnlyEarly != 0;
		if (pointsOnlyEarly != 0)
		{
			fclose(pointsOnlyEarly);
		}
	FILE *skipDrawEarly = fopen("ux0:data/sgxl_skip_draw.txt", "rb");
		m_skipDraw = skipDrawEarly != 0;
		if (skipDrawEarly != 0)
		{
			fclose(skipDrawEarly);
		}
		FILE *stageDumpFlag = fopen("ux0:data/sgxl_gl2_stagedump.txt", "rb");
		m_stageDump = stageDumpFlag != 0;
		if (stageDumpFlag != 0)
		{
			fclose(stageDumpFlag);
		}
		FILE *file = fopen("ux0:data/sgxl_test_frames.txt", "rb");
		if (file == 0)
		{
			return;
		}
		char text[32];
		const size_t got = fread(text, 1, sizeof(text) - 1u, file);
		fclose(file);
		text[got] = 0;
		const long value = strtol(text, 0, 0);
		if (value >= 8)
		{
			m_targetFrames = (uint32_t)value;
			m_readbackFirst = m_targetFrames / 2u;
			m_readbackSecond = (m_targetFrames * 3u) / 4u;
		}
	}

	protected:

		virtual const char *getAppName(void) const
		{
			return "gl2_test";
		}

		virtual int32_t onInitialize(void);
		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec);
		virtual void onShutdown(void);

	private:

		void logVersion(void);
		void logLastError(const char *what);
		void logGlError(const char *what);
		GLuint compileShader(const char *label, GLenum type, const GLchar *source);
		void linkProgram(void);
		void setupTriangleBuffer(void);
		void buildMvp(float rotationRadians, GLfloat *matrix);
		void renderFrame(uint32_t frameIndex);
	void presentFrame(void);
	void runFboDepthSelfTest(void);
	void runGlRedSelfTest(void);
	void runDepthAliasSelfTest(void);
	void runGlRgSelfTest(void);
	void runInstancedSelfTest(void);
	void runStencilSelfTest(void);
	void runDepthDrawSelfTest(void);
	void runPolygonOffsetSelfTest(void);
	void restoreMainVertexState(void);
	void runEtc1SelfTest(void);
	void runObjectLimitPreamble(void);
	void setupFbo16fSelfTest(uint32_t targetInternalFormat);
	void setupPackedFloatTexture(void);
	// GL float-format storage tests: the backend converts these sources to native RGBA16F.
	void setupFloatQuadTexture(uint32_t internalFormat, uint32_t format, const char *tag);
	// GL_EXT_sRGB render target: linear colours rendered into a GL_SRGB8_ALPHA8 FBO, sampled
	// back through the sRGB texture decode path.
	void setupSrgbRenderTargetTest(void);
	void runExtensionSelfTest(void);
		void verifyPresentedBuffer(uint32_t frameIndex);
		void logReadbackSkip(uint32_t frameIndex, const char *reason);
		void logProgress(void);
		void releaseResources(void);
		void finishTest(void);

		bool m_sgxlInitialized;
	// EGL app-path test (flag ux0:data/sgxl_egl.txt): initialise through the EGL
	// display/config/surface/context API and present with eglSwapBuffers.
	bool m_eglTest = false;
	EGLDisplay m_eglDisplay = 0;
	EGLSurface m_eglSurface = 0;
	EGLContext m_eglContext = 0;
		GLuint m_vertexShader;
		GLuint m_fragmentShader;
		GLuint m_program;
	/* Optional FBO self-test (ux0:data/sgxl_gl2_fbo.txt): create a 128x128 colour texture,
	 * attach it to a framebuffer, verify completeness and render a clear into it every frame. */
	bool m_fboTest = false;
	// FBO depth-attachment self-test (runs inside the first rendered frame so the normal
	// frame/kick pipeline is active for the flush and readback).
	bool m_fboDepthTest = false;
	// GL_RED/GL_R8 single-channel texture + FBO colour-target self-test
	// (ux0:data/sgxl_gl2_glred.txt): uploads via glTexImage2D and glTexSubImage2D, attaches
	// GL_RED and GL_R8 textures as FBO colour targets, checks COMPLETE, renders a quad that
	// samples the uploaded GL_RED textures and reads the R channel back with glReadPixels.
	bool m_glRedTest = false;
	bool m_glRedDone = false;
	// vglTexImageDepthBuffer depth-alias self-test (ux0:data/sgxl_gl2_depthalias.txt): renders
	// a two-level depth/colour pattern into an FBO, aliases its depth through
	// vglTexImageDepthBuffer, switches FBO (refresh), samples the alias next to the source
	// colour texture and reads the pair back; also checks the vglGetGxmTexture descriptor view.
	bool m_depthAliasTest = false;
	bool m_depthAliasDone = false;
	// GL_RG/GL_RG8/GL_BGR upload + FBO colour target/readback self-test
	// (ux0:data/sgxl_gl2_glrg.txt): RG/RG8 are A8B8G8R8-backed; BGR uploads expand to
	// A8B8G8R8. Renders RG targets, samples RG/BGR textures and reads the RG,
	// RG8, RED, R8 and BGR readback formats back.
	bool m_glRgTest = false;
	bool m_glRgDone = false;
	// GL_EXT_draw_instanced / glVertexAttribDivisor self-test
	// (ux0:data/sgxl_gl2_instanced.txt): draws 3 instances with a per-instance offset+colour
	// VBO via glDrawArraysInstanced and glDrawElementsInstanced, then 4 instances with a
	// divisor-2 colour attribute, and verifies the FBO readback pixels.
	bool m_instancedTest = false;
	bool m_instancedDone = false;
	// Stencil clear/readback self-test (ux0:data/sgxl_gl2_stencil.txt): clears a packed
	// S8D24 FBO to 0x5A, reads GL_STENCIL_INDEX + GL_DEPTH_STENCIL back, then draws a
	// stencil-tested quad that replaces stencil with 0x3C on the left half.
	bool m_stencilTest = false;
	// Depth test/write into an off-screen FBO (ux0:data/sgxl_gl2_depthdraw.txt).
	// Draws a depth-tested shader or fixed-function quad into an FBO depth attachment (or the
	// display depth surface in the colour-only modes) and reads colour back, plus depth where
	// the FBO has a depth attachment; mode 18 forces a mid-frame flush to check ZLS continuity.
	bool m_depthDrawTest = false;
	// GL2 shader polygon-offset proof (ux0:data/sgxl_gl2_polyoffset.txt): FBO with a depth
	// attachment, green quad at clip z=0.0 (window depth 0.5), then a coplanar red quad with
	// GL_LEQUAL and glPolygonOffset(0,15). Green must survive at the centre; red wins without bias.
	bool m_polyOffsetTest = false;
	// Mode number from the flag file:
	//   1 = single-phase shader depth draw
	//   2 = two-phase shader depth draw (phase 0 clear, phase 1 draw/read)
	//   3 = single-phase FFP (fixed-function) depth draw
	//   4 = single-phase shader draw with depth test disabled (control)
	//   5 = single-phase shader depth test enabled but depth writes disabled
	//   6 = two-phase FFP depth draw (phase 0 clear, phase 1 FFP draw/read)
	//   7 = single-phase shader draw into an FBO with NO depth attachment and NO clear
	//       (prefilled blue texture, depth test disabled): no depth surface is attached to the kick
	//   8 = FBO colour-only (no depth attachment) + clear + shader depth test/write: the kick uses
	//       the display depth surface while colour goes to the FBO
	//   9 = FBO with depth attachment + clear + shader using position+colour attributes (depth on)
	//  10 = single-phase shader depth draw from a VBO (client-staging control for mode 1)
	//  11 = VBO interleaved pos(2)+colour(4) shader, FBO with depth (two-attribute control)
	//  12 = VBO position-only shader, colour-only FBO + clear, depth test/write on display depth
	//  14 = VBO position-only shader, FBO depth, clear split: two draws (green LEQUAL then red
	//       LEQUAL at the same depth) -> two state groups in the shader depth-write kick
	//  15 = client-array shader, FBO depth, clear split, with an unused VBO created/bound first
	//       (isolates VBO allocation from VBO-backed attributes)
	//  16 = VBO-backed attribute (staged for the depth draw) but ARRAY_BUFFER unbound right
	//       after the attribute pointer setup, before the clear (tests bound-buffer state)
	//  17 = VBO position-only shader with a uniform uColor that is NEVER set: GL default
	//       zero must be uploaded and the quad renders black with depth 0.5
	//  18 = same-frame ZLS continuity: FBO A depth cleared to 0.25, then an FBO B clear forces a
	//       mid-frame flush, then A draws a z=0.0 (depth 0.5) quad with LEQUAL; A must load the
	//       0.25 depth and reject the quad (colour stays blue, depth 0.25)
	//  19 = client-array position-only shader with a 32-entry uniform array indexed dynamically;
	//       two draws with different palettes exercise the per-state default-UB re-patch
	int m_depthDrawMode = 1;
	// ETC1 compressed-texture self-test (ux0:data/sgxl_gl2_etc1.txt): uploads an 8x8 ETC1 texture
	// with four known solid-colour blocks and verifies its quadrants on the display.
	bool m_etc1Test = false;
	bool m_etc1Ready = false;
	// GL compressed internal format exercised by the compressed-texture self-test:
	// GL_ETC1_RGB8_OES / GL_COMPRESSED_RGB_S3TC_DXT1_EXT / DXT3 / DXT5.
	uint32_t m_compressedInternalFormat = 0x8D64u;
	// Legacy primitive-mode test (flag ux0:data/sgxl_gl2_legacyprim.txt): reuses the RGBA8
	// quadrant path but draws it with GL_QUADS / GL_QUAD_STRIP / GL_POLYGON (optionally
	// indexed); the quadrant readback verifies the GL2 shader-path expansion.
	GLenum m_quadPrimitiveMode = GL_TRIANGLES;
	GLsizei m_quadVertexCount = 6;
	bool m_quadIndexed = false;
	GLuint m_quadElementBuffer = 0;
	// YUV debug variants: all-white Y plane, or the semi-planar NV12 layout.
	bool m_yuvWhite = false;
	bool m_yuvNv12 = false;
	// ETC2/EAC alpha blocks in the test are not meaningful (only RGB is verified).
	bool m_compressedSkipAlpha = false;
	// GL_EXTENSIONS / misc-API self-test (flag ux0:data/sgxl_gl2_ext.txt).
	bool m_extTest = false;
	// PS TV-only display modes (ux0:data/sgxl_gl2_halfhd.txt / sgxl_gl2_fullhd.txt): the app
	// initialises sgxl with 1280x725 or 1920x1088 and verifies a full-screen RGBA quadrants
	// texture at that resolution. The HALFHD/FULLHD modes only exist on PS TV and the engine
	// rejects them at runtime on a normal Vita.
	bool m_resolutionTest = false;
	uint32_t m_resolutionWidth = 960u;
	uint32_t m_resolutionHeight = 544u;
	// Heap-growth self-test (ux0:data/sgxl_gl2_texgrow.txt): same RGBA8 quadrant path, with a
	// 1920x1088 RGBA texture (~11 MiB with mips) that must extend a smaller initial texture heap.
	bool m_largeQuadTexture = false;
	// Object-table limit self-test (ux0:data/sgxl_gl2_objlimit.txt): creates 40 textures,
	// 10 programs, 80 buffers and 10 FBOs before the RGBA8 quadrant test so the test's own
	// objects land at high table indices, then verifies drawing with the high-index
	// texture/program/buffer and a high-index FBO.
	bool m_objLimitTest = false;
	// Runtime resolution switch (ux0:data/sgxl_gl2_swapres.txt): init at 960x544, switch to
	// 1280x725 with vglSwapResolution() after the first frame and verify the quadrants at
	// the new resolution.
	bool m_swapResTest = false;
	bool m_swapResDone = false;
	// glViewport coverage (ux0:data/sgxl_gl2_viewport.txt): the fullscreen quadrant quad is
	// drawn through glViewport(96, 64, 384, 256); inside samples must be the quadrant colours
	// and outside samples must stay at the clear colour.
	bool m_viewportTest = false;
	GLuint m_etc1Texture = 0;
	GLuint m_etc1Program = 0;
	GLuint m_etc1Vbo = 0;
	GLint m_etc1LinkStatus = 0;
	GLint m_etc1PositionLocation = -1;
	GLint m_etc1TexCoordLocation = -1;
	GLint m_etc1SamplerLocation = -1;
	GLint m_etc1ScaleLocation = -1;
	// GL_EXT_color_buffer_half_float: display sampling scale (F16 FBO test) and F16 texture.
	bool m_fbo16fTest = false;
	// GL_EXT_packed_float texture (GL_R11F_G11F_B10F) upload+sampling test.
	bool m_packedFloatTest = false;
	bool m_rgb16fTest = false;
	bool m_rgba32fTest = false;
	bool m_srgbRtTest = false;
	GLuint m_fbo16fTexture = 0;
	GLuint m_etc1CompressError = 0;
	bool m_fboDepthDone = false;
	int32_t m_fboDepthPhase = 0; // 0=setup+clear1+read, 1=clear2+read+verify, 2=done
	GLuint m_fboDepthStatus = 0;
	uint8_t m_fboDepthColourA[4] = { 0, 0, 0, 0 };
	float m_fboDepthDepthA = -1.0f;
	uint32_t m_fboDepthErrorA = 0;
	GLuint m_fboDepthFramebuffer = 0;
	GLuint m_fboDepthTexture = 0;
	GLuint m_fboDepthRenderbuffer = 0;
	GLuint m_fboDepthProgram = 0;
	GLuint m_fboDepthVbo = 0;
	GLuint m_fboDepthVs = 0;
	GLuint m_fboDepthFs = 0;
	int32_t m_stencilPhase = 0; // 0=clear+read, 1=stencil draw+read+verify, 2=done
	GLuint m_stencilStatus = 0;
	GLuint m_stencilFramebuffer = 0;
	GLuint m_stencilTexture = 0;
	GLuint m_stencilRenderbuffer = 0;
	uint8_t m_stencilClearRead = 0;
	uint32_t m_stencilClearPacked = 0;
	uint8_t m_stencilClearColour[4] = { 0, 0, 0, 0 };
	uint32_t m_stencilErrorA = 0;
	int32_t m_depthDrawPhase = 0;
	GLuint m_depthDrawStatus = 0;
	GLuint m_depthDrawFramebuffer = 0;
	GLuint m_depthDrawTexture = 0;
	GLuint m_depthDrawRenderbuffer = 0;
	uint8_t m_depthDrawColour[4] = { 0, 0, 0, 0 };
	float m_depthDrawDepth = -1.0f;
	uint32_t m_depthDrawError = 0;
	GLuint m_depthDrawVbo = 0;
	int32_t m_polyOffsetPhase = 0;
	GLuint m_polyOffsetStatus = 0;
	GLuint m_polyOffsetFramebuffer = 0;
	GLuint m_polyOffsetTexture = 0;
	GLuint m_polyOffsetRenderbuffer = 0;
	uint8_t m_polyOffsetColour[4] = { 0, 0, 0, 0 };
	float m_polyOffsetDepth = -1.0f;
	uint32_t m_polyOffsetError = 0;
	// glBlitFramebuffer test: render into a display-sized off-screen colour surface, then
	// blit it 1:1 to the default framebuffer (executed by the PTLA/2D hardware).
	bool m_blitTest = false;
	GLuint m_blitFbo = 0;
	GLuint m_blitTexture = 0;
	bool m_blitLogged = false;
	// glReadPixels from the bound READ framebuffer (off-screen colour texture).
	bool m_fboReadTest = false;
	GLuint m_fboReadFbo = 0;
	GLuint m_fboReadTexture = 0;
	// GL2 gl_PointCoord (SPRITECOORD) diagnostic: a point sprite whose fragment colour is
	// (gl_PointCoord.x, gl_PointCoord.y) reveals the hardware point-coordinate mapping.
	bool m_pointCoordTest = false;
	GLuint m_pointCoordProgram = 0;
	GLuint m_pointCoordBuffer = 0;
	GLuint m_pointCoordGradient = 0;
	GLuint m_pointCoordWarmupBuffer = 0;
	GLint m_pointCoordPositionLocation = -1;
	GLint m_pointCoordColorLocation = -1;
	bool m_pointCoordLogged = false;
	// Scaled glBlitFramebuffer through the PTLA (upscale to display + 2x downscale FBO-FBO).
	bool m_blitScaleTest = false;
	GLuint m_blitScaleSrcFbo = 0;
	GLuint m_blitScaleSrcTexture = 0;
	GLuint m_blitScaleDstFbo = 0;
	GLuint m_blitScaleDstTexture = 0;
	bool m_blitScaleLogged = false;
	// GL2 sampler-unit mapping test (flag ux0:data/sgxl_gl2_sampler_units.txt): two 8x8
	// solid textures bound to GL units 1 and 2 and selected by glUniform1i(sampler, unit).
	bool m_samplerUnitTest = false;
	GLuint m_samplerUnitProgram = 0;
	GLuint m_samplerUnitTexA = 0;
	GLuint m_samplerUnitTexB = 0;
	GLuint m_samplerUnitBuffer = 0;
	bool m_samplerUnitLogged = false;
	// Memory benchmark mode (flag ux0:data/sgxl_gl2_membench.txt): run the library's
	// CPU vs DMA vs PTLA/2D memory benchmark once at startup and exit (no rendering).
	bool m_memBenchTest = false;
	// Cube-map sampling (flag ux0:data/sgxl_gl2_cube.txt): six solid-colour 8x8 faces sampled
	// with samplerCube using constant per-quad direction vectors.
	bool m_cubeTest = false;
	bool m_cubeDecode = false;
	uint32_t m_cubeDim = 8u;
	// Cube mip test: explicit level-1 (4x4 solid green) upload on every face + minified
	// sampling of six tiny quads (expected green) alongside the magnified level-0 faces.
	bool m_cubeMip = false;
	// Cube generate-mipmap variant: checker faces + glGenerateMipmap(GL_TEXTURE_CUBE_MAP);
	// minified samples must be the half-intensity mip average.
	bool m_cubeGenMip = false;
	GLuint m_cubeSmallBuffer = 0;
	GLuint m_cubeProgram = 0;
	GLuint m_cubeBuffer = 0;
	GLuint m_cubeTexture = 0;
	// GL2 mipmap test (flag ux0:data/sgxl_gl2_mipmap.txt): checkerboard texture with
	// glGenerateMipmap sampled magnified (level 0 -> pure colour) and minified (averaged).
	bool m_mipmapTest = false;
	GLuint m_mipmapProgram = 0;
	GLuint m_mipmapBuffer = 0;
	GLuint m_mipmapTexture = 0;
	bool m_mipmapLogged = false;
	// GL2 depth-occlusion test (flag ux0:data/sgxl_gl2_depth_occlusion.txt): near quad
	// drawn before a far quad (the far one must be rejected), plus a z=0.95 quad rejected
	// by the glClearDepth(0.9) clear value.
	bool m_depthOcclusionTest = false;
	GLuint m_depthOcclusionProgram = 0;
	GLuint m_depthOcclusionBuffer = 0;
	bool m_depthOcclusionLogged = false;
	// GL2 gl_FragCoord xy test (flag ux0:data/sgxl_gl2_fragcoord_xy.txt): full-screen triangle
	// writing (gl_FragCoord.x/resX, gl_FragCoord.y/resY); the readback verifies the GL window
	// coordinate origin (bottom-left of the framebuffer).
	bool m_fragCoordXyTest = false;
	// Attribute mapping tests (flags sgxl_gl2_attrib_leading.txt,
	// sgxl_gl2_attrib_bind.txt, sgxl_gl2_no_uniform.txt): disabled leading attribute with a
	// glVertexAttrib4f constant, glBindAttribLocation remapping (locations 3/1), and a
	// vertex/fragment program with no uniforms at all (vertex-DMA block with zero entries).
	uint32_t m_attrTestKind = 0u; // 0 = none, 1 = leading disabled, 2 = bound locations, 3 = no uniforms
	GLuint m_attrProgram = 0;
	GLuint m_attrBuffer = 0;
	GLint m_attrColorLoc = -1;
	GLint m_attrPosLoc = -1;
	bool m_attrLogged = false;
	GLuint m_fragCoordXyProgram = 0;
	GLuint m_fragCoordXyBuffer = 0;
	bool m_fragCoordXyLogged = false;
	// GL_PIXEL_UNPACK_BUFFER (PBO) texture upload test.
	bool m_pboTest = false;
	GLuint m_pboTexture = 0;
	GLuint m_pboBuffer = 0;
	bool m_pboLogged = false;
	// glReadPixels into GL_PIXEL_PACK_BUFFER.
	bool m_packPboTest = false;
	GLuint m_packPboBuffer = 0;
	bool m_packPboLogged = false;
	// Mixed-pipeline self-test (ux0:data/sgxl_gl2_mixed.txt): every frame draws the GL2
	// shader scene AND a GL1 fixed-function triangle; the readback verifies both are
	// present in the same presented frame.
	bool m_mixedTest = false;
	// GL2 discard self-test (ux0:data/sgxl_gl2_discard.txt): a GLSL fragment shader using
	// `discard` draws a kept (alpha 1) left quad and a cut (alpha 0) right quad.
	bool m_discardTest = false;
	GLuint m_discardShader = 0;
	GLuint m_discardProgram = 0;
	GLuint m_discardQuadBuffer = 0;
	GLint m_discardPositionLocation = -1;
	GLint m_discardColorLocation = -1;
	GLint m_discardMvpLocation = -1;
	GLint m_discardCutLocation = -1;
	float m_discardCut = 0.5f;
	bool m_discardNoCut = false;
	GLuint m_fbo = 0;
	GLuint m_fboTexture = 0;
	bool m_fboStatusLogged = false;
	GLuint m_fboProgram = 0;
	GLuint m_fboQuadBuffer = 0;
	GLint m_fboPositionLocation = -1;
	GLint m_fboTexCoordLocation = -1;
	GLint m_fboSamplerLocation = -1;
		GLuint m_vertexBuffer;
	// GL2 blend feature test: additive-blended fixed quad drawn with the same GLSL program
	// (validates the fragment-variant blend path for programmable pipes, independent of
	// the FFP fragment program class).
	bool m_blendTest = false;
	// WPOS mode (ux0:data/sgxl_gl2_fragcoord.txt): draws three z-offset bands with
	// the gl_FragCoord shader and reads the hardware WPOS payload back on the CPU.
	bool m_fragCoordProbe = false;
	GLuint m_probeBuffer = 0;
	GLuint m_blendQuadBuffer;
	GLuint m_pointBuffer;
	bool m_pointsProbe;
	// Isolated native-point-size test (ux0:data/sgxl_gl2_pointsonly.txt): only three
	// identity-MVP points with gl_PointSize = 120 are drawn; the readback validates native
	// point rasterisation/size instead of the generic scene rules.
	bool m_pointsOnlyProbe;
		GLint m_positionLocation;
		GLint m_colorLocation;
		GLint m_mvpLocation;
		bool m_drawReady;
		uint64_t m_frameTimeSumUsec;
		uint64_t m_readbackPendingAdjustUsec;
		uint32_t m_frameTimeSamples;
		uint32_t m_frameCount;
		uint32_t m_glErrorCount;
	};

	void Gl2TestApp::logVersion(void)
	{
		uint32_t version = sgxlGetVersion();
		getLog().info("gl2_test: sgxlGetVersion=0x%08X (v%u.%u.%u)",
			(unsigned int)version,
			(unsigned int)((version >> 16) & 0xFFu),
			(unsigned int)((version >> 8) & 0xFFu),
			(unsigned int)(version & 0xFFu));
	}

	void Gl2TestApp::logLastError(const char *what)
	{
		int32_t error = sgxlGetLastError();
		getLog().info("gl2_test: %s sgxlGetLastError=%d", what, (int)error);
	}

	void Gl2TestApp::logGlError(const char *what)
	{
		GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
		}

		getLog().info("gl2_test: %s glGetError=0x%04X", what, (unsigned int)error);
	}

	GLuint Gl2TestApp::compileShader(const char *label, GLenum type, const GLchar *source)
	{
		getLog().info("gl2_test: %s: calling glCreateShader(0x%04X)", label, (unsigned int)type);
		GLuint shader = glCreateShader(type);
		getLog().info("gl2_test: %s: shader=%u", label, (unsigned int)shader);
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
			getLog().info("gl2_test: %s: compile log: %s", label, (const char *)infoLog);
		}
		else
		{
			getLog().info("gl2_test: %s: compile log: (none)", label);
		}

		getLog().info("gl2_test: %s: compile_status=%d (%s)",
			label, (int)compileStatus, (compileStatus != 0) ? "TRUE" : "FALSE");
		logGlError(label);
		return shader;
	}

	void Gl2TestApp::linkProgram(void)
	{
		getLog().info("gl2_test: calling glCreateProgram()");
		m_program = glCreateProgram();
		{
		FILE *mixedFlag = fopen("ux0:data/sgxl_gl2_mixed.txt", "rb");
	m_mixedTest = mixedFlag != 0;
	if (mixedFlag != 0) { fclose(mixedFlag); }
	FILE *packPboFlag = fopen("ux0:data/sgxl_gl2_packpbo.txt", "rb");
	m_packPboTest = packPboFlag != 0;
	if (packPboFlag != 0) { fclose(packPboFlag); }
	FILE *pointCoordFlag = fopen("ux0:data/sgxl_gl2_pointcoord.txt", "rb");
	m_pointCoordTest = pointCoordFlag != 0;
	if (pointCoordFlag != 0) { fclose(pointCoordFlag); }
	FILE *blitScaleFlag = fopen("ux0:data/sgxl_gl2_blitscale.txt", "rb");
	m_blitScaleTest = blitScaleFlag != 0;
	if (blitScaleFlag != 0) { fclose(blitScaleFlag); }
	FILE *pboFlag = fopen("ux0:data/sgxl_gl2_pbo.txt", "rb");
	m_pboTest = pboFlag != 0;
	if (pboFlag != 0) { fclose(pboFlag); }
	FILE *samplerUnitFlag = fopen("ux0:data/sgxl_gl2_sampler_units.txt", "rb");
	m_samplerUnitTest = samplerUnitFlag != 0;
	if (samplerUnitFlag != 0) { fclose(samplerUnitFlag); }
	FILE *fragCoordXyFlag = fopen("ux0:data/sgxl_gl2_fragcoord_xy.txt", "rb");
	m_fragCoordXyTest = fragCoordXyFlag != 0;
	if (fragCoordXyFlag != 0) { fclose(fragCoordXyFlag); }
	FILE *attribLeadingFlag = fopen("ux0:data/sgxl_gl2_attrib_leading.txt", "rb");
	if (attribLeadingFlag != 0) { fclose(attribLeadingFlag); m_attrTestKind = 1u; }
	FILE *attribBindFlag = fopen("ux0:data/sgxl_gl2_attrib_bind.txt", "rb");
	if (attribBindFlag != 0) { fclose(attribBindFlag); m_attrTestKind = 2u; }
	FILE *noUniformFlag = fopen("ux0:data/sgxl_gl2_no_uniform.txt", "rb");
	if (noUniformFlag != 0) { fclose(noUniformFlag); m_attrTestKind = 3u; }
	FILE *depthOcclusionFlag = fopen("ux0:data/sgxl_gl2_depth_occlusion.txt", "rb");
	m_depthOcclusionTest = depthOcclusionFlag != 0;
	if (depthOcclusionFlag != 0) { fclose(depthOcclusionFlag); }
	FILE *mipmapFlag = fopen("ux0:data/sgxl_gl2_mipmap.txt", "rb");
	m_mipmapTest = mipmapFlag != 0;
	if (mipmapFlag != 0) { fclose(mipmapFlag); }
	FILE *memBenchFlag = fopen("ux0:data/sgxl_gl2_membench.txt", "rb");
	m_memBenchTest = memBenchFlag != 0;
	if (memBenchFlag != 0) { fclose(memBenchFlag); }
	FILE *cubeFlag = fopen("ux0:data/sgxl_gl2_cube.txt", "rb");
	m_cubeTest = cubeFlag != 0;
	if (cubeFlag != 0) { fclose(cubeFlag); }
	FILE *cubeDecodeFlag = fopen("ux0:data/sgxl_gl2_cubedecode.txt", "rb");
	m_cubeDecode = cubeDecodeFlag != 0;
	if (cubeDecodeFlag != 0) { fclose(cubeDecodeFlag); m_cubeTest = true; }
	{
		// Optional cube dimension for the decode test (4/8/16).
		FILE *mipFlag = fopen("ux0:data/sgxl_gl2_cubemip.txt", "rb");
		m_cubeMip = mipFlag != 0;
		if (mipFlag != 0) { fclose(mipFlag); m_cubeTest = true; }
		FILE *genMipFlag = fopen("ux0:data/sgxl_gl2_cubegenmip.txt", "rb");
		m_cubeGenMip = genMipFlag != 0;
		if (genMipFlag != 0) { fclose(genMipFlag); m_cubeTest = true; m_cubeMip = true; }
		FILE *dimFlag = fopen("ux0:data/sgxl_gl2_cubedim.txt", "rb");
		if (dimFlag != 0)
		{
			char text[8] = { 0 };
			if (fread(text, 1, sizeof(text) - 1u, dimFlag) > 0u)
			{
				const uint32_t dim = (uint32_t)atoi(text);
				if (dim == 4u || dim == 8u || dim == 16u) { m_cubeDim = dim; }
			}
			fclose(dimFlag);
		}
	}
	FILE *etc1Flag = fopen("ux0:data/sgxl_gl2_etc1.txt", "rb");
	if (etc1Flag != 0)
	{
		fclose(etc1Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = 0x8D64u;
	}
	FILE *dxt1Flag = fopen("ux0:data/sgxl_gl2_dxt1.txt", "rb");
	if (dxt1Flag != 0)
	{
		fclose(dxt1Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = 0x83F0u;
	}
	FILE *dxt3Flag = fopen("ux0:data/sgxl_gl2_dxt3.txt", "rb");
	if (dxt3Flag != 0)
	{
		fclose(dxt3Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = 0x83F2u;
	}
	FILE *dxt5Flag = fopen("ux0:data/sgxl_gl2_dxt5.txt", "rb");
	if (dxt5Flag != 0)
	{
		fclose(dxt5Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = 0x83F3u;
	}
	FILE *etc2Flag = fopen("ux0:data/sgxl_gl2_etc2.txt", "rb");
	if (etc2Flag != 0)
	{
		fclose(etc2Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_COMPRESSED_RGBA8_ETC2_EAC;
		m_compressedSkipAlpha = true;
	}
	FILE *atcRgbFlag = fopen("ux0:data/sgxl_gl2_atc_rgb.txt", "rb");
	if (atcRgbFlag != 0)
	{
		fclose(atcRgbFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_ATC_RGB_AMD;
	}
	FILE *atcExplicitFlag = fopen("ux0:data/sgxl_gl2_atc_explicit.txt", "rb");
	if (atcExplicitFlag != 0)
	{
		fclose(atcExplicitFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_ATC_RGBA_EXPLICIT_ALPHA_AMD;
	}
	FILE *intensityFlag = fopen("ux0:data/sgxl_gl2_intensity.txt", "rb");
	if (intensityFlag != 0)
	{
		fclose(intensityFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_INTENSITY;
		m_compressedSkipAlpha = true;
	}
	FILE *yuvFlag = fopen("ux0:data/sgxl_gl2_yuv420p.txt", "rb");
	if (yuvFlag != 0)
	{
		fclose(yuvFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = SGXL_YUV420P_BT601; // planar YUV420P3 CSC0
	}
	FILE *yuvWhiteFlag = fopen("ux0:data/sgxl_gl2_yuv_white.txt", "rb");
	if (yuvWhiteFlag != 0)
	{
		fclose(yuvWhiteFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = SGXL_YUV420P_BT601;
		m_yuvWhite = true;
	}
	FILE *yuvNv12Flag = fopen("ux0:data/sgxl_gl2_yuv_nv12.txt", "rb");
	if (yuvNv12Flag != 0)
	{
		fclose(yuvNv12Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = SGXL_YUV420P_NV12_BT601; // YVU420P2 CSC0
		m_yuvNv12 = true;
	}
	if (m_resolutionTest || m_swapResTest)
	{
		// Reuse the full-screen textured-quad self-test path with an RGBA8 quadrant texture.
		m_etc1Test = true;
		m_compressedInternalFormat = 0xF004u;
	}
	if (m_viewportTest)
	{
		// Same quadrant texture through a sub-rectangle viewport (glViewport coverage).
		m_etc1Test = true;
		m_compressedInternalFormat = 0xF005u;
	}
	FILE *extFlag = fopen("ux0:data/sgxl_gl2_ext.txt", "rb");
	if (extFlag != 0)
	{
		fclose(extFlag);
		m_extTest = true;
	}
	// Dedicated packed depth/stencil run: the same extension self-test path (its packedds block
	// is part of the ext test in this build).
	FILE *extPackedDsFlag = fopen("ux0:data/sgxl_gl2_ext_packedds.txt", "rb");
	if (extPackedDsFlag != 0)
	{
		fclose(extPackedDsFlag);
		m_extTest = true;
	}
	FILE *texFloatFlag = fopen("ux0:data/sgxl_gl2_texfloat.txt", "rb");
	if (texFloatFlag != 0)
	{
		fclose(texFloatFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = 0xF001u; // pseudo: GL_FLOAT RGBA texture upload
	}
	FILE *texHalfFlag = fopen("ux0:data/sgxl_gl2_texhalf.txt", "rb");
	if (texHalfFlag != 0)
	{
		fclose(texHalfFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = 0xF002u; // pseudo: GL_HALF_FLOAT_OES RGBA upload
	}
	FILE *texAbgrFlag = fopen("ux0:data/sgxl_gl2_texabgr.txt", "rb");
	if (texAbgrFlag != 0)
	{
		fclose(texAbgrFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = 0xF003u; // pseudo: GL_ABGR_EXT RGBA upload
	}
	FILE *packedFloatFlag = fopen("ux0:data/sgxl_gl2_packedfloat.txt", "rb");
	if (packedFloatFlag != 0)
	{
		fclose(packedFloatFlag);
		m_etc1Test = true;
		m_packedFloatTest = true;
		m_compressedInternalFormat = 0xF008u; // pseudo: GL_R11F_G11F_B10F texture
	}
	FILE *rgb16fFlag = fopen("ux0:data/sgxl_gl2_rgb16f.txt", "rb");
	if (rgb16fFlag != 0)
	{
		fclose(rgb16fFlag);
		m_etc1Test = true;
		m_rgb16fTest = true;
		m_compressedInternalFormat = 0xF009u; // pseudo: GL_RGB16F texture upload
	}
	FILE *rgba32fFlag = fopen("ux0:data/sgxl_gl2_rgba32f.txt", "rb");
	if (rgba32fFlag != 0)
	{
		fclose(rgba32fFlag);
		m_etc1Test = true;
		m_rgba32fTest = true;
		m_compressedInternalFormat = 0xF00Au; // pseudo: GL_RGBA32F texture upload
	}
	FILE *srgbRtFlag = fopen("ux0:data/sgxl_gl2_srgbrt.txt", "rb");
	if (srgbRtFlag != 0)
	{
		fclose(srgbRtFlag);
		m_etc1Test = true;
		m_srgbRtTest = true;
		m_compressedInternalFormat = 0xF00Bu; // pseudo: GL_EXT_sRGB render target
	}
	FILE *fbo16fFlag = fopen("ux0:data/sgxl_gl2_fbo16f.txt", "rb");
	if (fbo16fFlag != 0)
	{
		fclose(fbo16fFlag);
		m_etc1Test = true;
		m_fbo16fTest = true;
		m_compressedInternalFormat = 0xF006u; // pseudo: RGBA16F FBO render-target test
	}
	FILE *glRedFlag = fopen("ux0:data/sgxl_gl2_glred.txt", "rb");
	if (glRedFlag != 0)
	{
		fclose(glRedFlag);
		m_glRedTest = true;
	}
	FILE *depthAliasFlag = fopen("ux0:data/sgxl_gl2_depthalias.txt", "rb");
	if (depthAliasFlag != 0)
	{
		fclose(depthAliasFlag);
		m_depthAliasTest = true;
	}
	FILE *instancedFlag = fopen("ux0:data/sgxl_gl2_instanced.txt", "rb");
	if (instancedFlag != 0)
	{
		fclose(instancedFlag);
		m_instancedTest = true;
	}
	FILE *glRgFlag = fopen("ux0:data/sgxl_gl2_glrg.txt", "rb");
	if (glRgFlag != 0)
	{
		fclose(glRgFlag);
		m_glRgTest = true;
	}
	FILE *rgba16fFlag = fopen("ux0:data/sgxl_gl2_rgba16f.txt", "rb");
	if (rgba16fFlag != 0)
	{
		fclose(rgba16fFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_RGBA16F;
	}
	FILE *pvrtc4Flag = fopen("ux0:data/sgxl_gl2_pvrtc4.txt", "rb");
	if (pvrtc4Flag != 0)
	{
		fclose(pvrtc4Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_COMPRESSED_RGBA_PVRTC_4BPPV1_IMG;
	}
	FILE *pvrtc2Flag = fopen("ux0:data/sgxl_gl2_pvrtc2.txt", "rb");
	if (pvrtc2Flag != 0)
	{
		fclose(pvrtc2Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_COMPRESSED_RGBA_PVRTC_2BPPV1_IMG;
	}
	FILE *pvrtcV24Flag = fopen("ux0:data/sgxl_gl2_pvrtcv24.txt", "rb");
	if (pvrtcV24Flag != 0)
	{
		fclose(pvrtcV24Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_COMPRESSED_RGBA_PVRTC_4BPPV2_IMG;
	}
	FILE *pvrtcV22Flag = fopen("ux0:data/sgxl_gl2_pvrtcv22.txt", "rb");
	if (pvrtcV22Flag != 0)
	{
		fclose(pvrtcV22Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_COMPRESSED_RGBA_PVRTC_2BPPV2_IMG;
	}
	FILE *srgbFlag = fopen("ux0:data/sgxl_gl2_srgb.txt", "rb");
	if (srgbFlag != 0)
	{
		fclose(srgbFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_SRGB8_ALPHA8; // GL_SRGB8_ALPHA8 (gamma mode texture)
		m_compressedSkipAlpha = true;
	}
	FILE *bgraFlag = fopen("ux0:data/sgxl_gl2_bgra.txt", "rb");
	if (bgraFlag != 0)
	{
		fclose(bgraFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_BGRA; // GL_BGRA upload format
	}
	FILE *l8Flag = fopen("ux0:data/sgxl_gl2_l8.txt", "rb");
	if (l8Flag != 0)
	{
		fclose(l8Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_LUMINANCE;
		m_compressedSkipAlpha = true;
	}
	FILE *la8Flag = fopen("ux0:data/sgxl_gl2_la8.txt", "rb");
	if (la8Flag != 0)
	{
		fclose(la8Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_LUMINANCE_ALPHA;
		m_compressedSkipAlpha = true;
	}
	FILE *p8Flag = fopen("ux0:data/sgxl_gl2_p8.txt", "rb");
	if (p8Flag != 0)
	{
		fclose(p8Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_PALETTE8_RGBA8_OES;
	}
	FILE *p4Flag = fopen("ux0:data/sgxl_gl2_p4.txt", "rb");
	if (p4Flag != 0)
	{
		fclose(p4Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_PALETTE4_RGBA8_OES;
	}
	FILE *rgtc1Flag = fopen("ux0:data/sgxl_gl2_rgtc1.txt", "rb");
	if (rgtc1Flag != 0)
	{
		fclose(rgtc1Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_COMPRESSED_RED_RGTC1;
		m_compressedSkipAlpha = true;
	}
	FILE *rgtc2Flag = fopen("ux0:data/sgxl_gl2_rgtc2.txt", "rb");
	if (rgtc2Flag != 0)
	{
		fclose(rgtc2Flag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_COMPRESSED_RG_RGTC2;
		m_compressedSkipAlpha = true;
	}
	FILE *atcInterpFlag = fopen("ux0:data/sgxl_gl2_atc_interp.txt", "rb");
	if (atcInterpFlag != 0)
	{
		fclose(atcInterpFlag);
		m_etc1Test = true;
		m_compressedInternalFormat = GL_ATC_RGBA_INTERPOLATED_ALPHA_AMD;
	}
	FILE *fboDepthFlag = fopen("ux0:data/sgxl_gl2_fbodepth.txt", "rb");
	m_fboDepthTest = fboDepthFlag != 0;
	if (fboDepthFlag != 0) { fclose(fboDepthFlag); }
	FILE *stencilFlag = fopen("ux0:data/sgxl_gl2_stencil.txt", "rb");
	m_stencilTest = stencilFlag != 0;
	if (stencilFlag != 0) { fclose(stencilFlag); }
	FILE *polyOffsetFlag = fopen("ux0:data/sgxl_gl2_polyoffset.txt", "rb");
	m_polyOffsetTest = polyOffsetFlag != 0;
	if (polyOffsetFlag != 0) { fclose(polyOffsetFlag); }
	FILE *depthDrawFlag = fopen("ux0:data/sgxl_gl2_depthdraw.txt", "rb");
	m_depthDrawTest = depthDrawFlag != 0;
	if (depthDrawFlag != 0)
	{
		char depthDrawMode[16];
		const size_t depthDrawModeLen = fread(depthDrawMode, 1, sizeof(depthDrawMode) - 1u,
			depthDrawFlag);
		fclose(depthDrawFlag);
		depthDrawMode[depthDrawModeLen] = '\0';
		if (depthDrawModeLen != 0u)
		{
			const int parsed = atoi(depthDrawMode);
			if (parsed >= 1 && parsed <= 19)
			{
				m_depthDrawMode = parsed;
			}
		}
	}
	FILE *fboReadFlag = fopen("ux0:data/sgxl_gl2_fboread.txt", "rb");
	m_fboReadTest = fboReadFlag != 0;
	if (fboReadFlag != 0) { fclose(fboReadFlag); }
	FILE *blitFlag = fopen("ux0:data/sgxl_gl2_blit.txt", "rb");
	m_blitTest = blitFlag != 0;
	if (blitFlag != 0) { fclose(blitFlag); }
	FILE *fboFlag = fopen("ux0:data/sgxl_gl2_fbo.txt", "rb");
		if (fboFlag != 0)
		{
			fclose(fboFlag);
			m_fboTest = true;
			// Heap-spillover test (sgxl_heap_spill_test.txt): forces the texture heap to grow
			// past its initial block. Each texture allocates directly from sgxl_texture_heap,
			// so a 128x128 FBO fits in the initial block; a transient 1024x1024 RGBA allocation
			// exercises the texture spillover chain.
			{
				FILE *spillFlag = fopen("ux0:data/sgxl_heap_spill_test.txt", "rb");
				if (spillFlag != 0)
				{
					fclose(spillFlag);
					GLuint spillTexture = 0u;
					glGenTextures(1, &spillTexture);
					glBindTexture(GL_TEXTURE_2D, spillTexture);
					glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1024, 1024, 0, GL_RGBA,
						GL_UNSIGNED_BYTE, 0);
					const GLenum spillError = glGetError();
					getLog().info("gl2_test: SPILLTEST texture 1024x1024 spillTex=%u err=0x%04X",
						(unsigned)spillTexture, (unsigned)spillError);
					glBindTexture(GL_TEXTURE_2D, 0);
					glDeleteTextures(1, &spillTexture);
				}
			}
			glGenTextures(1, &m_fboTexture);
			glBindTexture(GL_TEXTURE_2D, m_fboTexture);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glBindTexture(GL_TEXTURE_2D, 0);
			glGenFramebuffers(1, &m_fbo);
			glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, m_fboTexture, 0);
			const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
	getLog().info("gl2_test: FBODEPTHSTEP attach status=0x%04X err=0x%04X",
		(unsigned)status, (unsigned)glGetError());
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			getLog().info("gl2_test: FBO self-test fbo=%u tex=%u status=0x%04X%s",
				(unsigned int)m_fbo, (unsigned int)m_fboTexture, (unsigned int)status,
				status == GL_FRAMEBUFFER_COMPLETE ? " (COMPLETE)" : " (INCOMPLETE)");
			m_fboStatusLogged = true;

			/* Textured-quad program to sample the FBO colour texture back to the screen. */
			{
				const GLuint fboVertexShader = compileShader("fbo-vertex", GL_VERTEX_SHADER,
					kg_fboVertexShaderSource);
				const GLuint fboFragmentShader = compileShader("fbo-fragment", GL_FRAGMENT_SHADER,
					kg_fboFragmentShaderSource);
				if (fboVertexShader != 0 && fboFragmentShader != 0)
				{
					m_fboProgram = glCreateProgram();
					glAttachShader(m_fboProgram, fboVertexShader);
					glAttachShader(m_fboProgram, fboFragmentShader);
					glLinkProgram(m_fboProgram);
					GLint fboLinkStatus = 0;
					glGetProgramiv(m_fboProgram, GL_LINK_STATUS, &fboLinkStatus);
					glDeleteShader(fboVertexShader);
					glDeleteShader(fboFragmentShader);
					if (fboLinkStatus != 0)
					{
						m_fboPositionLocation =
							glGetAttribLocation(m_fboProgram, "aPosition");
						m_fboTexCoordLocation =
							glGetAttribLocation(m_fboProgram, "aTexCoord");
						m_fboSamplerLocation =
							glGetUniformLocation(m_fboProgram, "uTexture");
						if (m_fboPositionLocation >= 0)
						{
							glEnableVertexAttribArray(m_fboPositionLocation);
						}
						if (m_fboTexCoordLocation >= 0)
						{
							glEnableVertexAttribArray(m_fboTexCoordLocation);
						}
					}
					/* Top-left area (NDC x -0.9..-0.6, y 0.6..0.9) - away from the rotating
					 * triangle so the readback can verify the FBO content there. */
					const GLfloat fboQuadVertices[] = {
						-0.90f, 0.60f, 0.0f, 1.0f,
						-0.60f, 0.60f, 1.0f, 1.0f,
						-0.90f, 0.90f, 0.0f, 0.0f,
						-0.90f, 0.90f, 0.0f, 0.0f,
						-0.60f, 0.60f, 1.0f, 1.0f,
						-0.60f, 0.90f, 1.0f, 0.0f
					};
					glGenBuffers(1, &m_fboQuadBuffer);
					glBindBuffer(GL_ARRAY_BUFFER, m_fboQuadBuffer);
					glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(fboQuadVertices),
						fboQuadVertices, GL_STATIC_DRAW);
					glBindBuffer(GL_ARRAY_BUFFER, 0);
					getLog().info("gl2_test: FBO sample program=%u link=%d pos=%d uv=%d tex=%d quad=%u",
						(unsigned int)m_fboProgram, (int)fboLinkStatus,
						(int)m_fboPositionLocation, (int)m_fboTexCoordLocation,
						(int)m_fboSamplerLocation, (unsigned int)m_fboQuadBuffer);
				}
			}
		}
	}

	getLog().info("gl2_test: program=%u", (unsigned int)m_program);
		if (m_program == 0)
		{
			logGlError("glCreateProgram");
			return;
		}

		if (m_vertexShader != 0)
		{
			glAttachShader(m_program, m_vertexShader);
		}

		if (m_fragmentShader != 0)
		{
			glAttachShader(m_program, m_fragmentShader);
		}

		glLinkProgram(m_program);

		GLint linkStatus = 0;
		glGetProgramiv(m_program, GL_LINK_STATUS, &linkStatus);

		GLint infoLength = 0;
		glGetProgramiv(m_program, GL_INFO_LOG_LENGTH, &infoLength);
		if (infoLength > 1)
		{
			GLchar infoLog[512];
			GLsizei length = 0;
			infoLog[0] = 0;
			glGetProgramInfoLog(m_program, (GLsizei)sizeof(infoLog), &length, infoLog);
			infoLog[sizeof(infoLog) - 1] = 0;
			getLog().info("gl2_test: link log: %s", (const char *)infoLog);
		}
		else
		{
			getLog().info("gl2_test: link log: (none)");
		}

		getLog().info("gl2_test: link_status=%d (%s)",
			(int)linkStatus, (linkStatus != 0) ? "TRUE" : "FALSE");
		logGlError("glLinkProgram");

		m_positionLocation = glGetAttribLocation(m_program, "aPosition");
		m_colorLocation = glGetAttribLocation(m_program, "aColor");
		m_mvpLocation = glGetUniformLocation(m_program, "uMvp");
		getLog().info("gl2_test: locations: aPosition=%d aColor=%d uMvp=%d",
			(int)m_positionLocation, (int)m_colorLocation, (int)m_mvpLocation);
		logGlError("glGet*Location");

		if (m_pointCoordTest)
		{
			// gl_PointCoord/SPRITECOORD test program: reuse the main vertex shader and the
			// point buffer, only the fragment shader reads SPRITECOORD. Created at init (not
			// lazily in renderFrame) so program creation cannot disturb a recorded frame.
			// Dedicated vertex shader exporting a TEXCOORD varying like PVR's sprite
			// program does (PVR sprite draws: texsel=0x39, 11-dword vertex outputs; normal GL2
			// programs: texsel=0). Only the fragment reads gl_PointCoord.
			static const GLchar *const pointCoordVertexSource =
				"attribute vec3 aPosition;\n"
				"attribute vec4 aColor;\n"
				"uniform mat4 uMvp;\n"
				"varying vec4 vColor;\n"
				"varying vec2 vUV;\n"
				"void main()\n"
				"{\n"
				"	gl_Position = uMvp * vec4(aPosition, 1.0);\n"
				"	gl_PointSize = 120.0;\n"
				"	vColor = aColor;\n"
				"	vUV = aPosition.xy;\n"
				"}\n";
			static const GLchar *const pointCoordFragmentSource =
				"precision mediump float;\n"
				"varying vec2 vUV;\n"
				"void main()\n"
				"{\n"
				"	gl_FragColor = vec4(gl_PointCoord.x, gl_PointCoord.y,\n"
				"		0.25 + vUV.x * 0.001, 1.0);\n"
				"}\n";
			const GLuint vertexShader = compileShader("pointcoord-vertex",
				GL_VERTEX_SHADER, pointCoordVertexSource);
			const GLuint fragmentShader = compileShader("pointcoord-fragment",
				GL_FRAGMENT_SHADER, pointCoordFragmentSource);
			m_pointCoordProgram = glCreateProgram();
			glAttachShader(m_pointCoordProgram, vertexShader);
			glAttachShader(m_pointCoordProgram, fragmentShader);
			glLinkProgram(m_pointCoordProgram);
			m_pointCoordPositionLocation =
				glGetAttribLocation(m_pointCoordProgram, "aPosition");
			m_pointCoordColorLocation =
				glGetAttribLocation(m_pointCoordProgram, "aColor");
			GLint pointCoordLink = 0;
			glGetProgramiv(m_pointCoordProgram, GL_LINK_STATUS, &pointCoordLink);
			getLog().info("gl2_test: POINTCOORD setup prog=%u pos=%d color=%d link=%d "
				"err=0x%04X", (unsigned int)m_pointCoordProgram,
				(int)m_pointCoordPositionLocation, (int)m_pointCoordColorLocation,
				(int)pointCoordLink, (unsigned int)glGetError());
			static uint8_t gradient[256u * 256u * 4u];
			for (uint32_t gy = 0; gy < 256u; gy++)
			{
				for (uint32_t gx = 0; gx < 256u; gx++)
				{
					uint8_t *texel = &gradient[(gy * 256u + gx) * 4u];
					texel[0] = (uint8_t)gx;
					texel[1] = (uint8_t)gy;
					texel[2] = 0u;
					texel[3] = 255u;
				}
			}
			glGenTextures(1, &m_pointCoordGradient);
			glBindTexture(GL_TEXTURE_2D, m_pointCoordGradient);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 256, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, gradient);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glBindTexture(GL_TEXTURE_2D, 0);
		}

		{
			FILE *discardFlag = fopen("ux0:data/sgxl_gl2_discard.txt", "rb");
			m_discardTest = discardFlag != 0;
			if (discardFlag != 0) { fclose(discardFlag); }
		}
		if (m_discardTest && m_vertexShader != 0)
		{
			// Diagnostic flag: discard_nocut sets the cut uniform to 0.0 (no fragment killed)
			// so the phased fragment program can be validated independently of the kill.
			{
				FILE *noCutFlag = fopen("ux0:data/sgxl_gl2_discard_nocut.txt", "rb");
				m_discardNoCut = noCutFlag != 0;
				if (noCutFlag != 0) { fclose(noCutFlag); }
				m_discardCut = m_discardNoCut ? 0.0f : 0.5f;
			}
			m_discardShader = compileShader("discard-fragment", GL_FRAGMENT_SHADER,
				kg_discardFragmentShaderSource);
			if (m_discardShader != 0)
			{
				m_discardProgram = glCreateProgram();
				glAttachShader(m_discardProgram, m_vertexShader);
				glAttachShader(m_discardProgram, m_discardShader);
				glLinkProgram(m_discardProgram);
				GLint discardLink = 0;
				glGetProgramiv(m_discardProgram, GL_LINK_STATUS, &discardLink);
				glDeleteShader(m_discardShader);
				m_discardShader = 0;
				if (discardLink != 0)
				{
					m_discardPositionLocation =
						glGetAttribLocation(m_discardProgram, "aPosition");
					m_discardColorLocation =
						glGetAttribLocation(m_discardProgram, "aColor");
					m_discardMvpLocation =
						glGetUniformLocation(m_discardProgram, "uMvp");
					m_discardCutLocation =
						glGetUniformLocation(m_discardProgram, "uCut");
				}
				getLog().info("gl2_test: DISCARDPROG program=%u link=%d pos=%d color=%d "
					"mvp=%d cut=%d", (unsigned int)m_discardProgram, (int)discardLink,
					(int)m_discardPositionLocation, (int)m_discardColorLocation,
					(int)m_discardMvpLocation, (int)m_discardCutLocation);
			}
		}

		m_drawReady = (linkStatus != 0) && (m_program != 0) &&
			(m_positionLocation >= 0);
		getLog().info("gl2_test: draw_ready=%d (program=%u link_status=%d aPosition=%d aColor=%d uMvp=%d)",
			m_drawReady ? 1 : 0, (unsigned int)m_program, (int)linkStatus,
			(int)m_positionLocation, (int)m_colorLocation, (int)m_mvpLocation);
		if (!m_drawReady)
		{
			/* Do not touch the failed program from the frame loop: glUseProgram on a
			 * program that failed to link would raise GL_INVALID_OPERATION every frame
			 * and mask other diagnostics. */
			getLog().info("gl2_test: draw disabled: glUseProgram/glUniformMatrix4fv/glDrawArrays are not called until link succeeds");
		}
	}

	void Gl2TestApp::setupTriangleBuffer(void)
	{
		const GLsizei stride = (GLsizei)(6 * sizeof(GLfloat));

		glGenBuffers(1, &m_vertexBuffer);
		getLog().info("gl2_test: glGenBuffers vbo=%u (stride=%d)", (unsigned int)m_vertexBuffer, (int)stride);
		if (m_blendQuadBuffer != 0)
		{
			glDeleteBuffers(1, &m_blendQuadBuffer);
			m_blendQuadBuffer = 0;
		}
		if (m_vertexBuffer != 0)
		{
			glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
			glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(kg_triangleVertices),
				kg_triangleVertices, GL_STATIC_DRAW);
		}
		{
			/* GLSL point-size test: two white points at NDC (-0.9,-0.9)/(0.9,-0.9).
			 * The vertex shader writes gl_PointSize = 120.0 for every vertex. */
			static const GLfloat pointVertices[3][7] = {
				{  0.0f,  0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f },
				{  0.9f, -0.9f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f },
				{  0.0f,  0.9f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f },
			};
			glGenBuffers(1, &m_pointBuffer);
			if (m_pointBuffer != 0)
			{
				glBindBuffer(GL_ARRAY_BUFFER, m_pointBuffer);
				glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(pointVertices),
					pointVertices, GL_STATIC_DRAW);
				glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
			}
		}

		if (m_discardTest)
		{
			/* Two quads, interleaved position(3)+colour(4), stride 28:
			 *   left  x -0.85..-0.05, y -0.3..0.3, green alpha 1.0 -> kept
			 *   right x  0.05.. 0.85, y -0.3..0.3, red   alpha 0.0 -> discarded */
			static const GLfloat discardQuadVertices[12][7] =
			{
				{ -0.85f, -0.30f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
				{ -0.05f, -0.30f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
				{ -0.05f,  0.30f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
				{ -0.85f, -0.30f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
				{ -0.05f,  0.30f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
				{ -0.85f,  0.30f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
				{  0.05f, -0.30f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f },
				{  0.85f, -0.30f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f },
				{  0.85f,  0.30f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f },
				{  0.05f, -0.30f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f },
				{  0.85f,  0.30f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f },
				{  0.05f,  0.30f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f }
			};
			glGenBuffers(1, &m_discardQuadBuffer);
			if (m_discardQuadBuffer != 0)
			{
				glBindBuffer(GL_ARRAY_BUFFER, m_discardQuadBuffer);
				glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(discardQuadVertices),
					discardQuadVertices, GL_STATIC_DRAW);
			}
			glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
			getLog().info("gl2_test: DISCARDQUAD buffer=%u verts=12 stride=28",
				(unsigned int)m_discardQuadBuffer);
		}

		if (m_blendTest)
		{
			// Fixed additive-blend quad in projected NDC: x [-0.95,-0.55], y [0.55,0.95],
			// constant red source. Its centre maps to pixel (120,68) of 960x544.
			static const GLfloat blendQuadVertices[6][6] = {
				{ -0.95f, 0.55f, 0.0f, 1.0f, 0.0f, 0.0f },
				{ -0.55f, 0.55f, 0.0f, 1.0f, 0.0f, 0.0f },
				{ -0.55f, 0.95f, 0.0f, 1.0f, 0.0f, 0.0f },
				{ -0.95f, 0.55f, 0.0f, 1.0f, 0.0f, 0.0f },
				{ -0.55f, 0.95f, 0.0f, 1.0f, 0.0f, 0.0f },
				{ -0.95f, 0.95f, 0.0f, 1.0f, 0.0f, 0.0f },
			};
			glGenBuffers(1, &m_blendQuadBuffer);
			if (m_blendQuadBuffer != 0)
			{
				glBindBuffer(GL_ARRAY_BUFFER, m_blendQuadBuffer);
				glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(blendQuadVertices),
					blendQuadVertices, GL_STATIC_DRAW);
			}
			glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
			if (m_positionLocation >= 0)
			{
				glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE, stride,
					reinterpret_cast<const void *>(0));
			}
			if (m_colorLocation >= 0)
			{
				glVertexAttribPointer(m_colorLocation, 3, GL_FLOAT, GL_FALSE, stride,
					reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
			}
		}

		if (m_fragCoordProbe)
		{
			/* Three horizontal bands at z = -0.5 / 0.0 / +0.5 with an identity MVP:
			 * expected window depth 0.25 / 0.5 / 0.75 under the standard clip mapping. */
			static const GLfloat probeVertices[18][6] =
			{
				{ -0.95f,  0.40f, -0.5f, 1.0f, 1.0f, 1.0f },
				{  0.95f,  0.40f, -0.5f, 1.0f, 1.0f, 1.0f },
				{  0.95f,  0.90f, -0.5f, 1.0f, 1.0f, 1.0f },
				{ -0.95f,  0.40f, -0.5f, 1.0f, 1.0f, 1.0f },
				{  0.95f,  0.90f, -0.5f, 1.0f, 1.0f, 1.0f },
				{ -0.95f,  0.90f, -0.5f, 1.0f, 1.0f, 1.0f },
				{ -0.95f, -0.20f,  0.0f, 1.0f, 1.0f, 1.0f },
				{  0.95f, -0.20f,  0.0f, 1.0f, 1.0f, 1.0f },
				{  0.95f,  0.20f,  0.0f, 1.0f, 1.0f, 1.0f },
				{ -0.95f, -0.20f,  0.0f, 1.0f, 1.0f, 1.0f },
				{  0.95f,  0.20f,  0.0f, 1.0f, 1.0f, 1.0f },
				{ -0.95f,  0.20f,  0.0f, 1.0f, 1.0f, 1.0f },
				{ -0.95f, -0.90f,  0.5f, 1.0f, 1.0f, 1.0f },
				{  0.95f, -0.90f,  0.5f, 1.0f, 1.0f, 1.0f },
				{  0.95f, -0.40f,  0.5f, 1.0f, 1.0f, 1.0f },
				{ -0.95f, -0.90f,  0.5f, 1.0f, 1.0f, 1.0f },
				{  0.95f, -0.40f,  0.5f, 1.0f, 1.0f, 1.0f },
				{ -0.95f, -0.40f,  0.5f, 1.0f, 1.0f, 1.0f }
			};
			glGenBuffers(1, &m_probeBuffer);
			if (m_probeBuffer != 0)
			{
				glBindBuffer(GL_ARRAY_BUFFER, m_probeBuffer);
				glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(probeVertices),
					probeVertices, GL_STATIC_DRAW);
				glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
			}
		}

		if (m_positionLocation >= 0)
		{
			glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE, stride,
				reinterpret_cast<const void *>(0));
			glEnableVertexAttribArray(m_positionLocation);
		}

		if (m_colorLocation >= 0)
		{
			glVertexAttribPointer(m_colorLocation, 3, GL_FLOAT, GL_FALSE, stride,
				reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
			glEnableVertexAttribArray(m_colorLocation);
		}

		logGlError("buffer/attribute setup");
	}

	void Gl2TestApp::buildMvp(float rotationRadians, GLfloat *matrix)
	{
		for (int32_t i = 0; i < 16; i++)
		{
			matrix[i] = 0.0f;
		}

		const float cosValue = cosf(rotationRadians);
		const float sinValue = sinf(rotationRadians);

		/* Column-major (OpenGL convention) MVP = ortho(-aspect..aspect, -1..1) * rotZ.
		 * The model triangle is in [-0.55, 0.6] so the ortho projection frames it. */
		const float scaleX = 1.0f / kg_aspectRatio;
		const float scaleY = 1.0f;

		matrix[0] = scaleX * cosValue;
		matrix[1] = scaleY * sinValue;
		matrix[4] = -scaleX * sinValue;
		matrix[5] = scaleY * cosValue;
		matrix[10] = -1.0f;
		matrix[15] = 1.0f;
	}

	void Gl2TestApp::presentFrame(void)
{
	if (m_eglTest && m_eglDisplay != 0 && m_eglSurface != 0)
	{
		eglSwapBuffers(m_eglDisplay, m_eglSurface);
		return;
	}
	vglSwapBuffers(GL_FALSE);
}

void Gl2TestApp::setupFbo16fSelfTest(uint32_t targetInternalFormat)
	{
		// GL_EXT_color_buffer_half_float: render HDR quadrant values into an RGBA16F FBO with a
		// scissored const-colour GL2 program (native F16 fragment output), then let the normal
		// compressed-texture display path sample the F16 texture scaled by 0.25 (values >1 must
		// survive: a clamped LDR target would show 0.25 instead of 1.0 for red).
		static const GLfloat kQuad[16] = {
			-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,
			1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1.0f
		};
		static const char *const kConstVertex =
			"attribute vec2 aPosition;\n"
			"attribute vec2 aTexCoord;\n"
			"varying vec2 vTexCoord;\n"
			"void main()\n"
			"{\n"
			"	vTexCoord = aTexCoord;\n"
			"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
			"}\n";
		static const char *const kConstFragment =
			// mediump makes the fragment output register F16 so the native F16 render target
			// needs no output conversion (highp would need an F32->F16 pack instruction that
			// the emitter does not generate, leaving float bit patterns in the F16 PBE).
			// Quadrants come from the interpolated UV (not gl_FragCoord) so the test measures
			// the GL framebuffer orientation rather than the WPOS convention.
			"precision mediump float;\n"
			"varying vec2 vTexCoord;\n"
			"void main()\n"
			"{\n"
			"	vec4 colour = vec4(1.0, 1.0, 1.0, 1.0);\n"
			"	if (vTexCoord.x < 0.5 && vTexCoord.y < 0.5) { colour = vec4(4.0, 0.0, 0.0, 1.0); }\n"
			"	else if (vTexCoord.x >= 0.5 && vTexCoord.y < 0.5) { colour = vec4(0.0, 2.0, 0.0, 1.0); }\n"
			"	else if (vTexCoord.x < 0.5) { colour = vec4(0.0, 0.0, 1.0, 1.0); }\n"
			"	gl_FragColor = colour;\n"
			"}\n";
		while (glGetError() != GL_NO_ERROR) {}
		glGenTextures(1, &m_fbo16fTexture);
		glBindTexture(GL_TEXTURE_2D, m_fbo16fTexture);
		if (targetInternalFormat == 0x8C3Au)
		{
			glTexImage2D(GL_TEXTURE_2D, 0, 0x8C3A, 64, 64, 0, GL_RGB, GL_FLOAT, 0);
		}
		else
		{
			glTexImage2D(GL_TEXTURE_2D, 0, 0x881A, 64, 64, 0, GL_RGBA, GL_FLOAT, 0);
		}
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindTexture(GL_TEXTURE_2D, 0);
		GLuint fbo = 0;
		glGenFramebuffers(1, &fbo);
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
			m_fbo16fTexture, 0);
		const GLenum fboStatus = glCheckFramebufferStatus(GL_FRAMEBUFFER);
		const GLuint vs = glCreateShader(GL_VERTEX_SHADER);
		const GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
		glShaderSource(vs, 1, &kConstVertex, 0);
		glShaderSource(fs, 1, &kConstFragment, 0);
		glCompileShader(vs);
		glCompileShader(fs);
		GLuint program = glCreateProgram();
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		glLinkProgram(program);
		GLint linked = 0;
		glGetProgramiv(program, GL_LINK_STATUS, &linked);
		GLuint vbo = 0;
		glGenBuffers(1, &vbo);
		glBindBuffer(GL_ARRAY_BUFFER, vbo);
		glBufferData(GL_ARRAY_BUFFER, sizeof(kQuad), kQuad, GL_STATIC_DRAW);
		glViewport(0, 0, 64, 64);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_CULL_FACE);
		glUseProgram(program);
		const GLint positionLocation = glGetAttribLocation(program, "aPosition");
		const GLint texCoordLocation = glGetAttribLocation(program, "aTexCoord");
		if (positionLocation >= 0)
		{
			glEnableVertexAttribArray((GLuint)positionLocation);
			glVertexAttribPointer((GLuint)positionLocation, 2, GL_FLOAT, GL_FALSE, 16,
				(const void *)0);
		}
		if (texCoordLocation >= 0)
		{
			glEnableVertexAttribArray((GLuint)texCoordLocation);
			glVertexAttribPointer((GLuint)texCoordLocation, 2, GL_FLOAT, GL_FALSE, 16,
				(const void *)8);
		}
		glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		// Submit the off-screen kick while the FBO is still bound: the backend resolves the
		// kick surface from the framebuffer bound at submission time.
		sgxlDebugFlushFrame();
		sgxlDebugWaitIdle();

		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
		// Sample the F16 texture through the normal compressed display path.
		if (m_etc1Texture != 0)
		{
			glDeleteTextures(1, &m_etc1Texture);
		}
		m_etc1Texture = m_fbo16fTexture;
		getLog().info("gl2_test: FBO16FTEST setup fbo=%u tex=%u status=0x%04X linked=%d "
			"err=0x%04X", (unsigned int)fbo, (unsigned int)m_fbo16fTexture,
			(unsigned int)fboStatus, (int)linked, (unsigned int)glGetError());
	}

void Gl2TestApp::setupPackedFloatTexture(void)
	{
		// GL_EXT_packed_float texture: upload GL_FLOAT RGB data into a native
		// GL_R11F_G11F_B10F (F11F11F10) LINEAR texture and sample it on the display with the
		// same 0.25 scale as the F16 test, proving values above 1.0 survive the packed encode.
		static float texels[8 * 8 * 3];
		for (uint32_t y = 0; y < 8u; y++)
		{
			for (uint32_t x = 0; x < 8u; x++)
			{
				const bool top = y >= 4u;
				const bool right = x >= 4u;
				float *texel = &texels[(y * 8u + x) * 3u];
				texel[0] = (!top && !right) ? 4.0f : (top && right ? 1.0f : 0.0f);
				texel[1] = (!top && right) ? 2.0f : (top && right ? 1.0f : 0.0f);
				texel[2] = (top && !right) ? 1.0f : (top && right ? 1.0f : 0.0f);
			}
		}
		GLuint texture = 0;
		glGenTextures(1, &texture);
		glBindTexture(GL_TEXTURE_2D, texture);
		glTexImage2D(GL_TEXTURE_2D, 0, 0x8C3A, 8, 8, 0, GL_RGB, GL_FLOAT, texels);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glBindTexture(GL_TEXTURE_2D, 0);
		if (m_etc1Texture != 0)
		{
			glDeleteTextures(1, &m_etc1Texture);
		}
		m_etc1Texture = texture;
		getLog().info("gl2_test: PACKEDFLOATTEST setup texture=%u err=0x%04X",
			(unsigned int)texture, (unsigned int)glGetError());
	}

void Gl2TestApp::setupFloatQuadTexture(uint32_t internalFormat, uint32_t format, const char *tag)
	{
		// GL float-format storage test: upload GL_FLOAT HDR quadrant data with the requested
		// internal format/format pair. The backend converts RGB/RGBA32F sources to the native
		// RGBA16F texture storage (GXM has no 4x32-bit float texture format); the display shader
		// scales by 0.25 exactly like the F16/packed-float tests, so values above 1.0 would show
		// up if the storage clamped to LDR.
		static float rgbTexels[8 * 8 * 3];
		static float rgbaTexels[8 * 8 * 4];
		const uint32_t components = format == GL_RGB ? 3u : 4u;
		for (uint32_t y = 0; y < 8u; y++)
		{
			for (uint32_t x = 0; x < 8u; x++)
			{
				const bool top = y >= 4u;
				const bool right = x >= 4u;
				float *texel = (components == 3u)
					? &rgbTexels[(y * 8u + x) * 3u]
					: &rgbaTexels[(y * 8u + x) * 4u];
				texel[0] = (!top && !right) ? 4.0f : (top && right ? 1.0f : 0.0f);
				texel[1] = (!top && right) ? 2.0f : (top && right ? 1.0f : 0.0f);
				texel[2] = (top && !right) ? 1.0f : (top && right ? 1.0f : 0.0f);
				if (components == 4u)
				{
					texel[3] = 1.0f;
				}
			}
		}
		const void *texels = (components == 3u) ? (const void *)rgbTexels
			: (const void *)rgbaTexels;
		GLuint texture = 0;
		glGenTextures(1, &texture);
		glBindTexture(GL_TEXTURE_2D, texture);
		glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, 8, 8, 0, format, GL_FLOAT, texels);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glBindTexture(GL_TEXTURE_2D, 0);
		if (m_etc1Texture != 0)
		{
			glDeleteTextures(1, &m_etc1Texture);
		}
		m_etc1Texture = texture;
		getLog().info("gl2_test: %s setup texture=%u err=0x%04X", tag,
			(unsigned int)texture, (unsigned int)glGetError());
	}

void Gl2TestApp::setupSrgbRenderTargetTest(void)
	{
		// GL_EXT_sRGB render target: draw linear greys (1.0 / 0.5 / 0.25 / 0.0) into a
		// GL_SRGB8_ALPHA8 texture attached to an FBO. The PBE gamma-on-write encodes them to
		// sRGB bytes and the sRGB texture read decodes them again, so sampling the presented
		// FBO texture reproduces the original linear greys (255/128/64/0). A missing gamma bit
		// on either side of the roundtrip lands far outside the +-8 sample tolerance.
		static const GLfloat kQuad[16] = {
			-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,
			1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1.0f
		};
		static const char *const kConstVertex =
			"attribute vec2 aPosition;\n"
			"attribute vec2 aTexCoord;\n"
			"varying vec2 vTexCoord;\n"
			"void main()\n"
			"{\n"
			"	vTexCoord = aTexCoord;\n"
			"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
			"}\n";
		static const char *const kConstFragment =
			"precision mediump float;\n"
			"varying vec2 vTexCoord;\n"
			"void main()\n"
			"{\n"
			"	vec4 colour = vec4(0.0, 0.0, 0.0, 1.0);\n"
			"	if (vTexCoord.x < 0.5 && vTexCoord.y < 0.5) { colour = vec4(1.0, 1.0, 1.0, 1.0); }\n"
			"	else if (vTexCoord.x >= 0.5 && vTexCoord.y < 0.5) { colour = vec4(0.5, 0.5, 0.5, 1.0); }\n"
			"	else if (vTexCoord.x < 0.5) { colour = vec4(0.25, 0.25, 0.25, 1.0); }\n"
			"	gl_FragColor = colour;\n"
			"}\n";
		while (glGetError() != GL_NO_ERROR) {}
		glGenTextures(1, &m_fbo16fTexture);
		glBindTexture(GL_TEXTURE_2D, m_fbo16fTexture);
		glTexImage2D(GL_TEXTURE_2D, 0, 0x8C43, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindTexture(GL_TEXTURE_2D, 0);
		GLuint fbo = 0;
		glGenFramebuffers(1, &fbo);
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
			m_fbo16fTexture, 0);
		const GLenum fboStatus = glCheckFramebufferStatus(GL_FRAMEBUFFER);
		const GLuint vs = glCreateShader(GL_VERTEX_SHADER);
		const GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
		glShaderSource(vs, 1, &kConstVertex, 0);
		glShaderSource(fs, 1, &kConstFragment, 0);
		glCompileShader(vs);
		glCompileShader(fs);
		GLuint program = glCreateProgram();
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		glLinkProgram(program);
		GLint linked = 0;
		glGetProgramiv(program, GL_LINK_STATUS, &linked);
		GLuint vbo = 0;
		glGenBuffers(1, &vbo);
		glBindBuffer(GL_ARRAY_BUFFER, vbo);
		glBufferData(GL_ARRAY_BUFFER, sizeof(kQuad), kQuad, GL_STATIC_DRAW);
		glViewport(0, 0, 64, 64);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_CULL_FACE);
		glUseProgram(program);
		const GLint positionLocation = glGetAttribLocation(program, "aPosition");
		const GLint texCoordLocation = glGetAttribLocation(program, "aTexCoord");
		if (positionLocation >= 0)
		{
			glEnableVertexAttribArray((GLuint)positionLocation);
			glVertexAttribPointer((GLuint)positionLocation, 2, GL_FLOAT, GL_FALSE, 16,
				(const void *)0);
		}
		if (texCoordLocation >= 0)
		{
			glEnableVertexAttribArray((GLuint)texCoordLocation);
			glVertexAttribPointer((GLuint)texCoordLocation, 2, GL_FLOAT, GL_FALSE, 16,
				(const void *)8);
		}
		glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		sgxlDebugFlushFrame();
		sgxlDebugWaitIdle();
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
		if (m_etc1Texture != 0)
		{
			glDeleteTextures(1, &m_etc1Texture);
		}
		m_etc1Texture = m_fbo16fTexture;
		getLog().info("gl2_test: SRGBRTTEST setup fbo=%u tex=%u status=0x%04X linked=%d "
			"err=0x%04X", (unsigned int)fbo, (unsigned int)m_fbo16fTexture,
			(unsigned int)fboStatus, (int)linked, (unsigned int)glGetError());
	}

void Gl2TestApp::renderFrame(uint32_t frameIndex)
	{
		if (m_etc1Test)
		{
			if (m_swapResTest && !m_swapResDone)
			{
				m_swapResDone = true;
				while (glGetError() != GL_NO_ERROR) {}
				const GLboolean swapOk = vglSwapResolution(1280, 725);
				const GLenum swapError = glGetError();
				m_resolutionWidth = 1280u;
				m_resolutionHeight = 725u;
				m_resolutionTest = true;
				getLog().info("gl2_test: SWAPRESTEST switch 960x544 -> 1280x725 ok=%d "
					"err=0x%04X", (int)swapOk, (unsigned)swapError);
			}
			runEtc1SelfTest();
			{
				static bool s_fbo16fSelfTestDone = false;
				static bool s_packedFloatSetupDone = false;
				if (m_fbo16fTest && !s_fbo16fSelfTestDone)
				{
					s_fbo16fSelfTestDone = true;
					setupFbo16fSelfTest(GL_RGBA16F);
				}
				if (m_packedFloatTest && !s_packedFloatSetupDone)
				{
					s_packedFloatSetupDone = true;
					setupPackedFloatTexture();
				}
				static bool s_rgb16fSetupDone = false;
				if (m_rgb16fTest && !s_rgb16fSetupDone)
				{
					s_rgb16fSetupDone = true;
					setupFloatQuadTexture(0x881Bu, GL_RGB, "RGB16FTEST");
				}
				static bool s_rgba32fSetupDone = false;
				if (m_rgba32fTest && !s_rgba32fSetupDone)
				{
					s_rgba32fSetupDone = true;
					setupFloatQuadTexture(0x8814u, GL_RGBA, "RGBA32FTEST");
				}
				static bool s_srgbRtSetupDone = false;
				if (m_srgbRtTest && !s_srgbRtSetupDone)
				{
					s_srgbRtSetupDone = true;
					setupSrgbRenderTargetTest();
				}
			}
			if (m_viewportTest)
			{
				glViewport(96, 64, 384, 256);
			}
			else
			{
				glViewport(0, 0, m_resolutionTest ? (GLsizei)m_resolutionWidth
					: (GLsizei)kg_displayWidth, m_resolutionTest
					? (GLsizei)m_resolutionHeight : (GLsizei)kg_displayHeight);
			}
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			glUseProgram(m_etc1Program);
			glBindBuffer(GL_ARRAY_BUFFER, m_etc1Vbo);
			if (m_etc1PositionLocation >= 0)
			{
				glVertexAttribPointer((GLuint)m_etc1PositionLocation, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(4 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
			}
			if (m_etc1TexCoordLocation >= 0)
			{
				glVertexAttribPointer((GLuint)m_etc1TexCoordLocation, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(4 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(
						static_cast<uintptr_t>(2 * sizeof(GLfloat))));
			}
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, m_etc1Texture);
			if (m_etc1SamplerLocation >= 0)
			{
				glUniform1i(m_etc1SamplerLocation, 0);
			}
			if (m_etc1ScaleLocation >= 0)
			{
				// F16 render-target test: display samples HDR values scaled by 0.25 so values
				// above 1.0 are distinguishable from an LDR-clamped target.
				glUniform1f(m_etc1ScaleLocation, (m_fbo16fTest || m_packedFloatTest ||
					m_rgb16fTest || m_rgba32fTest) ? 0.25f : 1.0f);
			}
			if (m_quadElementBuffer != 0)
			{
				glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_quadElementBuffer);
				glDrawElements(m_quadPrimitiveMode, m_quadVertexCount, GL_UNSIGNED_SHORT, 0);
				glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
			}
			else
			{
				glDrawArrays(m_quadPrimitiveMode, 0, m_quadVertexCount);
			}
			glBindTexture(GL_TEXTURE_2D, 0);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			presentFrame();
			return;
		}
		if (m_fboDepthTest && m_fboDepthPhase < 2)
		{
			runFboDepthSelfTest();
		}
		if (m_glRedTest && !m_glRedDone)
		{
			runGlRedSelfTest();
			m_glRedDone = true;
		}
		if (m_depthAliasTest && !m_depthAliasDone)
		{
			runDepthAliasSelfTest();
			m_depthAliasDone = true;
		}
		if (m_instancedTest && !m_instancedDone)
		{
			runInstancedSelfTest();
			m_instancedDone = true;
		}
		if (m_glRgTest && !m_glRgDone)
		{
			runGlRgSelfTest();
			m_glRgDone = true;
		}
		if (m_stencilTest && m_stencilPhase < 2)
		{
			runStencilSelfTest();
		}
		if (m_depthDrawTest && m_depthDrawPhase < 2)
		{
			runDepthDrawSelfTest();
		}
		if (m_polyOffsetTest && m_polyOffsetPhase < 2)
		{
			runPolygonOffsetSelfTest();
		}
		const float rotationRadians =
			(float)frameIndex * kg_rotationDegreesPerFrame * kg_pi / 180.0f;
		// FBO self-test: every frame clears a 128x128 off-screen colour texture in its OWN
		// kick (submitted with glFlush so the display is not flipped), then draws the FULL
		// display scene and samples that texture. Two kicks per frame (off-screen + display),
		// and the display scene is presented every frame. No stale buffer is shown: each
		// presented buffer carries fresh display content, so the display does not flicker
		// (including near exit).
		m_displayFrameDrawn = true;
		if (m_blitTest && m_blitFbo == 0 && !m_blitLogged)
		{
			// Lazy creation of the display-sized off-screen colour surface (done here so the
			// normal init path stays untouched).
			glGenTextures(1, &m_blitTexture);
			glBindTexture(GL_TEXTURE_2D, m_blitTexture);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindTexture(GL_TEXTURE_2D, 0);
			glGenFramebuffers(1, &m_blitFbo);
			glBindFramebuffer(GL_FRAMEBUFFER, m_blitFbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, m_blitTexture, 0);
			const GLenum blitStatus = glCheckFramebufferStatus(GL_FRAMEBUFFER);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			m_blitLogged = true;
			getLog().info("gl2_test: BLIT self-test fbo=%u tex=%u status=0x%04X%s",
				(unsigned int)m_blitFbo, (unsigned int)m_blitTexture,
				(unsigned int)blitStatus,
				blitStatus == GL_FRAMEBUFFER_COMPLETE ? " (COMPLETE)" : " (INCOMPLETE)");
		}
		if (m_blitTest && m_blitFbo != 0)
		{
			// Fill the off-screen colour surface with a known colour, submit it, then blit
			// the whole surface 1:1 to the default framebuffer through the PTLA.
			glBindFramebuffer(GL_FRAMEBUFFER, m_blitFbo);
			glViewport(0, 0, 128, 128);
			glClearColor(0.2f, 0.4f, 0.6f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			glBindFramebuffer(GL_READ_FRAMEBUFFER, m_blitFbo);
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
			glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
			// Give the frame a display kick (clear) so the normal present path submits and
			// flips the buffer the PTLA blit writes into.
			glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2],
				kg_clearColor[3]);
			glClear(GL_COLOR_BUFFER_BIT);
			// 1:1 blit of the 128x128 surface into the display's lower-left corner.
			glBlitFramebuffer(0, 0, 128, 128, 0, 0, 128, 128,
				GL_COLOR_BUFFER_BIT, GL_NEAREST);
			const GLenum blitError = glGetError();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			getLog().info("gl2_test: BLIT glBlitFramebuffer err=0x%04X",
				(unsigned int)blitError);
			// Deterministic display content after the blit: a fixed green triangle drawn
			// through the fixed-function path. This also gives the frame a display kick so
			// the back buffer (blit + triangle) is presented and dumped for the golden.
			glUseProgram(0);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_TEXTURE_2D);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glBegin(GL_TRIANGLES);
			glVertex3f(0.0f, 0.6f, 0.0f);
			glVertex3f(-0.5f, -0.5f, 0.0f);
			glVertex3f(0.5f, -0.5f, 0.0f);
			glEnd();
			return;
		}

		if (m_blitScaleTest)
		{
			if (m_blitScaleSrcFbo == 0)
			{
				// Source: 128x128 RGBA quadrant texture (bottom red|green, top blue|white)
				// attached as an FBO colour texture. The 3D blit samples it through the
				// texture unit, so the GL texture orientation is honoured exactly.
				static uint8_t blitScaleTexels[128 * 128 * 4];
				for (uint32_t row = 0; row < 128u; row++)
				{
					for (uint32_t column = 0; column < 128u; column++)
					{
						uint8_t *texel = &blitScaleTexels[(row * 128u + column) * 4u];
						const bool top = row >= 64u;
						const bool right = column >= 64u;
						if (!top && !right) { texel[0] = 255; texel[1] = 0; texel[2] = 0; }
						else if (!top && right) { texel[0] = 0; texel[1] = 255; texel[2] = 0; }
						else if (top && !right) { texel[0] = 0; texel[1] = 0; texel[2] = 255; }
						else { texel[0] = 255; texel[1] = 255; texel[2] = 255; }
						texel[3] = 255;
					}
				}
				glGenTextures(1, &m_blitScaleSrcTexture);
				glBindTexture(GL_TEXTURE_2D, m_blitScaleSrcTexture);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, blitScaleTexels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glBindTexture(GL_TEXTURE_2D, 0);
				glGenFramebuffers(1, &m_blitScaleSrcFbo);
				glBindFramebuffer(GL_FRAMEBUFFER, m_blitScaleSrcFbo);
				glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
					GL_TEXTURE_2D, m_blitScaleSrcTexture, 0);
				const GLenum srcStatus = glCheckFramebufferStatus(GL_FRAMEBUFFER);
				// Destination: empty 64x64 colour texture for the downscale check.
				glGenTextures(1, &m_blitScaleDstTexture);
				glBindTexture(GL_TEXTURE_2D, m_blitScaleDstTexture);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, 0);
				glGenFramebuffers(1, &m_blitScaleDstFbo);
				glBindFramebuffer(GL_FRAMEBUFFER, m_blitScaleDstFbo);
				glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
					GL_TEXTURE_2D, m_blitScaleDstTexture, 0);
				const GLenum dstStatus = glCheckFramebufferStatus(GL_FRAMEBUFFER);
				glBindFramebuffer(GL_FRAMEBUFFER, 0);
				getLog().info("gl2_test: BLITSCALE setup srcFbo=%u dstFbo=%u srcStatus=0x%04X "
					"dstStatus=0x%04X err=0x%04X", (unsigned int)m_blitScaleSrcFbo,
					(unsigned int)m_blitScaleDstFbo, (unsigned int)srcStatus,
					(unsigned int)dstStatus, (unsigned int)glGetError());
			}
			// Hardware upscale blit: 128x128 FBO texture -> full display (nearest).
			glBindFramebuffer(GL_READ_FRAMEBUFFER, m_blitScaleSrcFbo);
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
			glBlitFramebuffer(0, 0, 128, 128, 0, 0, (GLint)kg_displayWidth,
				(GLint)kg_displayHeight, GL_COLOR_BUFFER_BIT, GL_NEAREST);
			{
				uint32_t frameErrors = 0u;
				GLenum firstError = GL_NO_ERROR;
				GLenum error = glGetError();
				while (error != GL_NO_ERROR)
				{
					if (frameErrors == 0u) { firstError = error; }
					frameErrors++;
					error = glGetError();
				}
				static uint32_t s_blitScaleErrLogs = 0u;
				if (frameErrors != 0u && s_blitScaleErrLogs < 4u)
				{
					s_blitScaleErrLogs++;
					getLog().info("gl2_test: BLITSCALE frame errors=%u first=0x%04X",
						(unsigned int)frameErrors, (unsigned int)firstError);
				}
			}
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			presentFrame();
			return;
		}
		if (m_packPboTest)
		{
			// Deterministic display frame for the PACK-buffer readback test: full-screen blue.
			glUseProgram(0);
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_TEXTURE_2D);
			glColor4f(0.0f, 0.0f, 1.0f, 1.0f);
			glBegin(GL_QUADS);
			glVertex2f(0.0f, 0.0f);
			glVertex2f(1.0f, 0.0f);
			glVertex2f(1.0f, 1.0f);
			glVertex2f(0.0f, 1.0f);
			glEnd();
			presentFrame();
			return;
		}
		if (m_cubeTest)
		{
			if (m_cubeProgram == 0)
			{
				static const GLchar *const cubeVertexSource =
					"attribute vec2 aPosition;\n"
					"attribute vec4 aDir;\n"
					"varying vec3 vDir;\n"
					"void main()\n"
					"{\n"
					"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
					"	vDir = aDir.xyz;\n"
					"}\n";
				static const GLchar *const cubeFragmentSource =
					"precision mediump float;\n"
					"uniform samplerCube uCube;\n"
					"varying vec3 vDir;\n"
					"void main()\n"
					"{\n"
					"	gl_FragColor = textureCube(uCube, vDir);\n"
					"}\n";
				const GLuint vs = compileShader("cube-vertex", GL_VERTEX_SHADER,
					cubeVertexSource);
				const GLuint fs = compileShader("cube-fragment", GL_FRAGMENT_SHADER,
					cubeFragmentSource);
				m_cubeProgram = glCreateProgram();
				glAttachShader(m_cubeProgram, vs);
				glAttachShader(m_cubeProgram, fs);
				glLinkProgram(m_cubeProgram);
				// Faces +X red, -X green, +Y blue, -Y yellow, +Z magenta, -Z cyan.
				static const uint8_t kg_faceColours[6][4] = {
					{ 255, 0, 0, 255 }, { 0, 255, 0, 255 }, { 0, 0, 255, 255 },
					{ 255, 255, 0, 255 }, { 255, 0, 255, 255 }, { 0, 255, 255, 255 }
				};
				static uint8_t facePixels[16 * 16 * 4];
				glGenTextures(1, &m_cubeTexture);
				glBindTexture(GL_TEXTURE_CUBE_MAP, m_cubeTexture);
				for (uint32_t face = 0u; face < 6u; face++)
				{
					const uint32_t dim = m_cubeDim;
					for (uint32_t y = 0u; y < dim; y++)
					{
						for (uint32_t x = 0u; x < dim; x++)
						{
							const uint32_t i = y * dim + x;
							if (m_cubeDecode)
							{
								// Decode encoding (dim<=16): R=x*16, G=y*16, B=face*40 shows
								// which source texel/face the hardware reads per direction.
								facePixels[i * 4u + 0u] = (uint8_t)(x * 16u);
								facePixels[i * 4u + 1u] = (uint8_t)(y * 16u);
								facePixels[i * 4u + 2u] = (uint8_t)(face * 40u);
								facePixels[i * 4u + 3u] = 255u;
							}
							else if (m_cubeGenMip)
							{
								// Checkerboard of the face colour and black so the generated mip
								// average is a known half-intensity colour.
								const bool on = ((x + y) & 1u) == 0u;
								facePixels[i * 4u + 0u] = on ? kg_faceColours[face][0] : 0u;
								facePixels[i * 4u + 1u] = on ? kg_faceColours[face][1] : 0u;
								facePixels[i * 4u + 2u] = on ? kg_faceColours[face][2] : 0u;
								facePixels[i * 4u + 3u] = 255u;
							}
							else
							{
								for (uint32_t c = 0u; c < 4u; c++)
								{
									facePixels[i * 4u + c] = kg_faceColours[face][c];
								}
							}
						}
					}
					glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, GL_RGBA,
						(GLsizei)dim, (GLsizei)dim, 0, GL_RGBA, GL_UNSIGNED_BYTE,
						facePixels);
				}
				if (m_cubeGenMip)
				{
					glGenerateMipmap(GL_TEXTURE_CUBE_MAP);
					glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, 0x2700);
				}
				else if (m_cubeMip)
				{
					static uint8_t mipGreen[4 * 4 * 4];
					for (uint32_t i = 0u; i < 4u * 4u; i++)
					{
						mipGreen[i * 4u + 0u] = 0u;
						mipGreen[i * 4u + 1u] = 255u;
						mipGreen[i * 4u + 2u] = 0u;
						mipGreen[i * 4u + 3u] = 255u;
					}
					for (uint32_t face = 0u; face < 6u; face++)
					{
						glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 1, GL_RGBA,
							4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, mipGreen);
					}
					glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, 0x2703);
				}
				else
				{
					glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				}
				glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
				glBindTexture(GL_TEXTURE_CUBE_MAP, 0);
				if (m_cubeMip)
				{
					static float smallVerts[36][5];
					// Direction varies across each tiny quad so the hardware computes a
					// minified LOD (constant directions give zero derivatives -> level 0).
					static const float mipDirs[6][3] = {
						{ 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 },
						{ 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 }
					};
					static const float mipPerp[6][2][3] = {
						{ { 0, 1, 0 }, { 0, 0, 1 } },
						{ { 0, 1, 0 }, { 0, 0, -1 } },
						{ { 0, 0, 1 }, { 1, 0, 0 } },
						{ { 0, 0, 1 }, { -1, 0, 0 } },
						{ { 1, 0, 0 }, { 0, 1, 0 } },
						{ { -1, 0, 0 }, { 0, 1, 0 } }
					};
					for (uint32_t q = 0u; q < 6u; q++)
					{
						const float cx = -1.0f + ((float)q + 0.5f) * (2.0f / 6.0f);
						const float halfW = 2.0f / 960.0f;
						const float halfH = 2.0f / 544.0f;
						const float cy = 0.6f;
						const float quad[6][2] = {
							{ cx - halfW, cy - halfH }, { cx + halfW, cy - halfH },
							{ cx + halfW, cy + halfH }, { cx - halfW, cy - halfH },
							{ cx + halfW, cy + halfH }, { cx - halfW, cy + halfH }
						};
						const float cornerUv[6][2] = {
							{ -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, -1 }, { 1, 1 }, { -1, 1 }
						};
						for (uint32_t v = 0u; v < 6u; v++)
						{
							smallVerts[q * 6u + v][0] = quad[v][0];
							smallVerts[q * 6u + v][1] = quad[v][1];
							for (uint32_t c = 0u; c < 3u; c++)
							{
								smallVerts[q * 6u + v][2u + c] = mipDirs[q][c] +
									1.0f * (cornerUv[v][0] * mipPerp[q][0][c] +
										cornerUv[v][1] * mipPerp[q][1][c]);
							}
						}
					}
					glGenBuffers(1, &m_cubeSmallBuffer);
					glBindBuffer(GL_ARRAY_BUFFER, m_cubeSmallBuffer);
					glBufferData(GL_ARRAY_BUFFER, sizeof(smallVerts), smallVerts,
						GL_STATIC_DRAW);
					glBindBuffer(GL_ARRAY_BUFFER, 0);
				}
				static float cubeVerts[36][6];
				static const float kg_dirs[6][3] = {
					{ 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 },
					{ 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 }
				};
				for (uint32_t q = 0u; q < 6u; q++)
				{
					const float x0 = -1.0f + (float)q * (2.0f / 6.0f);
					const float x1 = -1.0f + (float)(q + 1u) * (2.0f / 6.0f);
					const float quad[6][2] = {
						{ x0, -1.0f }, { x1, -1.0f }, { x1, 1.0f },
						{ x0, -1.0f }, { x1, 1.0f }, { x0, 1.0f }
					};
					for (uint32_t v = 0u; v < 6u; v++)
					{
						cubeVerts[q * 6u + v][0] = quad[v][0];
						cubeVerts[q * 6u + v][1] = quad[v][1];
						cubeVerts[q * 6u + v][2] = kg_dirs[q][0];
						cubeVerts[q * 6u + v][3] = kg_dirs[q][1];
						cubeVerts[q * 6u + v][4] = kg_dirs[q][2];
						cubeVerts[q * 6u + v][5] = 0.0f;
					}
				}
				glGenBuffers(1, &m_cubeBuffer);
				glBindBuffer(GL_ARRAY_BUFFER, m_cubeBuffer);
				glBufferData(GL_ARRAY_BUFFER, sizeof(cubeVerts), cubeVerts, GL_STATIC_DRAW);
				glBindBuffer(GL_ARRAY_BUFFER, 0);
			}
			glViewport(0, 0, kg_displayWidth, kg_displayHeight);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2],
				kg_clearColor[3]);
			glClear(GL_COLOR_BUFFER_BIT);
			glActiveTexture(GL_TEXTURE0);
			glUseProgram(m_cubeProgram);
			glBindBuffer(GL_ARRAY_BUFFER, m_cubeBuffer);
			const GLint cubePos = glGetAttribLocation(m_cubeProgram, "aPosition");
			const GLint cubeDir = glGetAttribLocation(m_cubeProgram, "aDir");
			if (cubePos >= 0)
			{
				glEnableVertexAttribArray((GLuint)cubePos);
				glVertexAttribPointer((GLuint)cubePos, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(6 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
			}
			if (cubeDir >= 0)
			{
				glEnableVertexAttribArray((GLuint)cubeDir);
				glVertexAttribPointer((GLuint)cubeDir, 4, GL_FLOAT, GL_FALSE,
					(GLsizei)(6 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(static_cast<uintptr_t>(2 * sizeof(GLfloat))));
			}
			glBindTexture(GL_TEXTURE_CUBE_MAP, m_cubeTexture);
			glUniform1i(glGetUniformLocation(m_cubeProgram, "uCube"), 0);
			glDrawArrays(GL_TRIANGLES, 0, 36);
			if (m_cubeMip)
			{
				glBindBuffer(GL_ARRAY_BUFFER, m_cubeSmallBuffer);
				if (cubePos >= 0)
				{
					glVertexAttribPointer((GLuint)cubePos, 2, GL_FLOAT, GL_FALSE,
						(GLsizei)(5 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
				}
				if (cubeDir >= 0)
				{
					glVertexAttribPointer((GLuint)cubeDir, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(5 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(
							static_cast<uintptr_t>(2 * sizeof(GLfloat))));
				}
				glBindTexture(GL_TEXTURE_CUBE_MAP, m_cubeTexture);
				glDrawArrays(GL_TRIANGLES, 0, 36);
			}
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindTexture(GL_TEXTURE_CUBE_MAP, 0);
			presentFrame();
			return;
		}
		if (m_mipmapTest)
		{
			if (m_mipmapProgram == 0)
			{
				static const GLchar *const mipmapVertexSource =
					"attribute vec2 aPosition;\n"
					"attribute vec2 aTexCoord;\n"
					"varying vec2 vUV;\n"
					"void main()\n"
					"{\n"
					"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
					"	vUV = aTexCoord;\n"
					"}\n";
				static const GLchar *const mipmapFragmentSource =
					"precision mediump float;\n"
					"uniform sampler2D uTexture;\n"
					"varying vec2 vUV;\n"
					"void main()\n"
					"{\n"
					"	gl_FragColor = texture2D(uTexture, vUV);\n"
					"}\n";
				const GLuint vertexShader = compileShader("mipmap-vertex", GL_VERTEX_SHADER,
					mipmapVertexSource);
				const GLuint fragmentShader = compileShader("mipmap-fragment",
					GL_FRAGMENT_SHADER, mipmapFragmentSource);
				m_mipmapProgram = glCreateProgram();
				glAttachShader(m_mipmapProgram, vertexShader);
				glAttachShader(m_mipmapProgram, fragmentShader);
				glLinkProgram(m_mipmapProgram);
				glGenTextures(1, &m_mipmapTexture);
				glBindTexture(GL_TEXTURE_2D, m_mipmapTexture);
				static uint8_t mipmapTexels[8 * 8 * 4];
				for (uint32_t ty = 0; ty < 8u; ty++)
				{
					for (uint32_t tx = 0; tx < 8u; tx++)
					{
						uint8_t *texel = &mipmapTexels[(ty * 8u + tx) * 4u];
						const bool red = ((tx + ty) & 1u) == 0u;
						texel[0] = red ? 255u : 0u;
						texel[2] = red ? 0u : 255u;
						texel[3] = 255u;
					}
				}
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, mipmapTexels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
					GL_LINEAR_MIPMAP_LINEAR);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
				glGenerateMipmap(GL_TEXTURE_2D);
				static const GLfloat mipmapQuads[12][4] = {
					{ -1.0f, -0.6f, 0.0f, 0.0f },
					{ -0.3f, -0.6f, 1.0f, 0.0f },
					{ -0.3f,  0.6f, 1.0f, 1.0f },
					{ -1.0f, -0.6f, 0.0f, 0.0f },
					{ -0.3f,  0.6f, 1.0f, 1.0f },
					{ -1.0f,  0.6f, 0.0f, 1.0f },
					{  0.5958f, -0.0147f, 0.0f, 0.0f },
					{  0.6042f, -0.0147f, 1.0f, 0.0f },
					{  0.6042f,  0.0147f, 1.0f, 1.0f },
					{  0.5958f, -0.0147f, 0.0f, 0.0f },
					{  0.6042f,  0.0147f, 1.0f, 1.0f },
					{  0.5958f,  0.0147f, 0.0f, 1.0f }
				};
				glGenBuffers(1, &m_mipmapBuffer);
				glBindBuffer(GL_ARRAY_BUFFER, m_mipmapBuffer);
				glBufferData(GL_ARRAY_BUFFER, sizeof(mipmapQuads), mipmapQuads,
					GL_STATIC_DRAW);
				glBindBuffer(GL_ARRAY_BUFFER, 0);
				if (!m_mipmapLogged)
				{
					m_mipmapLogged = true;
					getLog().info("gl2_test: MIPMAP setup prog=%u tex=%u pos=%d uv=%d "
						"sampler=%d err=0x%04X", (unsigned int)m_mipmapProgram,
						(unsigned int)m_mipmapTexture,
						(int)glGetAttribLocation(m_mipmapProgram, "aPosition"),
						(int)glGetAttribLocation(m_mipmapProgram, "aTexCoord"),
						(int)glGetUniformLocation(m_mipmapProgram, "uTexture"),
						(unsigned int)glGetError());
				}
			}
			glViewport(0, 0, kg_displayWidth, kg_displayHeight);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2],
				kg_clearColor[3]);
			glClear(GL_COLOR_BUFFER_BIT);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, m_mipmapTexture);
			glUseProgram(m_mipmapProgram);
			glUniform1i(glGetUniformLocation(m_mipmapProgram, "uTexture"), 0);
			glBindBuffer(GL_ARRAY_BUFFER, m_mipmapBuffer);
			const GLint mipmapPosition =
				glGetAttribLocation(m_mipmapProgram, "aPosition");
			const GLint mipmapTexCoord =
				glGetAttribLocation(m_mipmapProgram, "aTexCoord");
			if (mipmapPosition >= 0)
			{
				glEnableVertexAttribArray((GLuint)mipmapPosition);
				glVertexAttribPointer((GLuint)mipmapPosition, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(4 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
			}
			if (mipmapTexCoord >= 0)
			{
				glEnableVertexAttribArray((GLuint)mipmapTexCoord);
				glVertexAttribPointer((GLuint)mipmapTexCoord, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(4 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(static_cast<uintptr_t>(2 * sizeof(GLfloat))));
			}
			glDrawArrays(GL_TRIANGLES, 0, 12);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			presentFrame();
			return;
		}
		if (m_depthOcclusionTest)
		{
			if (m_depthOcclusionProgram == 0)
			{
				static const GLchar *const depthOcclusionVertexSource =
					"attribute vec3 aPosition;\n"
					"attribute vec4 aColor;\n"
					"varying vec4 vColor;\n"
					"void main()\n"
					"{\n"
					"	gl_Position = vec4(aPosition, 1.0);\n"
					"	vColor = aColor;\n"
					"}\n";
				static const GLchar *const depthOcclusionFragmentSource =
					"precision mediump float;\n"
					"varying vec4 vColor;\n"
					"void main()\n"
					"{\n"
					"	gl_FragColor = vColor;\n"
					"}\n";
				const GLuint vertexShader = compileShader("depth-vertex", GL_VERTEX_SHADER,
					depthOcclusionVertexSource);
				const GLuint fragmentShader = compileShader("depth-fragment",
					GL_FRAGMENT_SHADER, depthOcclusionFragmentSource);
				m_depthOcclusionProgram = glCreateProgram();
				glAttachShader(m_depthOcclusionProgram, vertexShader);
				glAttachShader(m_depthOcclusionProgram, fragmentShader);
				glLinkProgram(m_depthOcclusionProgram);
				// Triangles are emitted per quad: A=left half near green z=0.0,
				// B=left half far red z=0.6 (must be rejected by A), C=right half far red
				// z=0.6 (passes vs cleared depth 0.9), D=top strip blue z=0.95 (rejected
				// by the 0.9 clear value; the clear colour must show through).
				static const GLfloat depthQuads[24][7] = {
					{ -1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
					{  0.0f, -1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
					{  0.0f,  0.7f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
					{ -1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
					{  0.0f,  0.7f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
					{ -1.0f,  0.7f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
					{ -1.0f, -1.0f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  0.0f, -1.0f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  0.0f,  0.7f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{ -1.0f, -1.0f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  0.0f,  0.7f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{ -1.0f,  0.7f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  0.0f, -1.0f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  1.0f, -1.0f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  1.0f,  0.7f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  0.0f, -1.0f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  1.0f,  0.7f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  0.0f,  0.7f, 0.6f, 1.0f, 0.0f, 0.0f, 1.0f },
					{  0.1f,  0.75f, 0.95f, 0.0f, 0.0f, 1.0f, 1.0f },
					{  0.9f,  0.75f, 0.95f, 0.0f, 0.0f, 1.0f, 1.0f },
					{  0.9f,  0.95f, 0.95f, 0.0f, 0.0f, 1.0f, 1.0f },
					{  0.1f,  0.75f, 0.95f, 0.0f, 0.0f, 1.0f, 1.0f },
					{  0.9f,  0.95f, 0.95f, 0.0f, 0.0f, 1.0f, 1.0f },
					{  0.1f,  0.95f, 0.95f, 0.0f, 0.0f, 1.0f, 1.0f }
				};
				glGenBuffers(1, &m_depthOcclusionBuffer);
				glBindBuffer(GL_ARRAY_BUFFER, m_depthOcclusionBuffer);
				glBufferData(GL_ARRAY_BUFFER, sizeof(depthQuads), depthQuads, GL_STATIC_DRAW);
				glBindBuffer(GL_ARRAY_BUFFER, 0);
				if (!m_depthOcclusionLogged)
				{
					m_depthOcclusionLogged = true;
					getLog().info("gl2_test: DEPTHOCCLUSION setup prog=%u pos=%d color=%d "
						"err=0x%04X", (unsigned int)m_depthOcclusionProgram,
						(int)glGetAttribLocation(m_depthOcclusionProgram, "aPosition"),
						(int)glGetAttribLocation(m_depthOcclusionProgram, "aColor"),
						(unsigned int)glGetError());
				}
			}
			glViewport(0, 0, kg_displayWidth, kg_displayHeight);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glEnable(GL_DEPTH_TEST);
			glDepthFunc(GL_LESS);
			glDepthMask(GL_TRUE);
			glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2],
				kg_clearColor[3]);
			glClearDepthf(0.9f);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			glUseProgram(m_depthOcclusionProgram);
			glBindBuffer(GL_ARRAY_BUFFER, m_depthOcclusionBuffer);
			const GLint depthPosition =
				glGetAttribLocation(m_depthOcclusionProgram, "aPosition");
			const GLint depthColor =
				glGetAttribLocation(m_depthOcclusionProgram, "aColor");
			if (depthPosition >= 0)
			{
				glEnableVertexAttribArray((GLuint)depthPosition);
				glVertexAttribPointer((GLuint)depthPosition, 3, GL_FLOAT, GL_FALSE,
					(GLsizei)(7 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
			}
			if (depthColor >= 0)
			{
				glEnableVertexAttribArray((GLuint)depthColor);
				glVertexAttribPointer((GLuint)depthColor, 4, GL_FLOAT, GL_FALSE,
					(GLsizei)(7 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
			}
			glDrawArrays(GL_TRIANGLES, 0, 24);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			presentFrame();
			return;
		}
		if (m_attrTestKind != 0u)
		{
			if (m_attrProgram == 0)
			{
				static const GLchar *const attrLeadingVertexSource =
					"attribute vec4 aColor;\n"
					"attribute vec2 aPosition;\n"
					"uniform vec2 uOffset;\n"
					"varying vec4 vColor;\n"
					"void main()\n"
					"{\n"
					"	vColor = aColor;\n"
					"	gl_Position = vec4(aPosition + uOffset, 0.0, 1.0);\n"
					"}\n";
				static const GLchar *const attrBindVertexSource =
					"attribute vec2 aPos;\n"
					"attribute vec4 aCol;\n"
					"uniform vec2 uOffset;\n"
					"varying vec4 vColor;\n"
					"void main()\n"
					"{\n"
					"	vColor = aCol;\n"
					"	gl_Position = vec4(aPos + uOffset, 0.0, 1.0);\n"
					"}\n";
				static const GLchar *const attrNoUniformVertexSource =
					"attribute vec2 aPosition;\n"
					"attribute vec4 aColor;\n"
					"varying vec4 vColor;\n"
					"void main()\n"
					"{\n"
					"	vColor = aColor;\n"
					"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
					"}\n";
				static const GLchar *const attrFragmentSource =
					"precision mediump float;\n"
					"varying vec4 vColor;\n"
					"uniform vec4 uTint;\n"
					"void main()\n"
					"{\n"
					"	gl_FragColor = vColor * uTint;\n"
					"}\n";
				const GLchar *const vertexSource = m_attrTestKind == 1u ? attrLeadingVertexSource
					: (m_attrTestKind == 2u ? attrBindVertexSource : attrNoUniformVertexSource);
				const GLuint vertexShader = compileShader("attribmap-vertex",
					GL_VERTEX_SHADER, vertexSource);
				// The no-uniform case has NO vertex uniforms (exercises the zero-entry
				// vertex-DMA block); the fragment keeps uTint so a fragment-stage uniform
				// path stays covered. Kinds 1/2 have vertex+fragment uniforms.
				const GLuint fragmentShader = compileShader("attribmap-fragment",
					GL_FRAGMENT_SHADER, attrFragmentSource);
				m_attrProgram = glCreateProgram();
				glAttachShader(m_attrProgram, vertexShader);
				glAttachShader(m_attrProgram, fragmentShader);
				if (m_attrTestKind == 2u)
				{
					// Non-sequential, non-leading locations: the app binds before link and
					// uses the returned locations for the arrays.
					glBindAttribLocation(m_attrProgram, 3u, "aPos");
					glBindAttribLocation(m_attrProgram, 1u, "aCol");
				}
				glLinkProgram(m_attrProgram);
				if (m_attrTestKind == 1u)
				{
					m_attrColorLoc = glGetAttribLocation(m_attrProgram, "aColor");
					m_attrPosLoc = glGetAttribLocation(m_attrProgram, "aPosition");
				}
				else if (m_attrTestKind == 2u)
				{
					m_attrPosLoc = glGetAttribLocation(m_attrProgram, "aPos");
					m_attrColorLoc = glGetAttribLocation(m_attrProgram, "aCol");
					glGenBuffers(1, &m_attrBuffer);
					glBindBuffer(GL_ARRAY_BUFFER, m_attrBuffer);
					static const GLfloat bindVertices[3 * 6] = {
						-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f,
						 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f,
						-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f
					};
					glBufferData(GL_ARRAY_BUFFER, sizeof(bindVertices), bindVertices,
						GL_STATIC_DRAW);
					glBindBuffer(GL_ARRAY_BUFFER, 0);
				}
				else
				{
					m_attrColorLoc = glGetAttribLocation(m_attrProgram, "aColor");
					m_attrPosLoc = glGetAttribLocation(m_attrProgram, "aPosition");
				}
				if (!m_attrLogged)
				{
					m_attrLogged = true;
					GLint attrLinkStatus = 0;
					glGetProgramiv(m_attrProgram, GL_LINK_STATUS, &attrLinkStatus);
					getLog().info("gl2_test: ATTRIBMAP setup kind=%u prog=%u colorLoc=%d "
						"posLoc=%d link=%d err=0x%04X", (unsigned)m_attrTestKind,
						(unsigned)m_attrProgram, (int)m_attrColorLoc, (int)m_attrPosLoc,
						(int)attrLinkStatus, (unsigned)glGetError());
				}
			}
			glViewport(0, 0, kg_displayWidth, kg_displayHeight);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glUseProgram(m_attrProgram);
			{
				const GLint tintLocation = glGetUniformLocation(m_attrProgram, "uTint");
				if (tintLocation >= 0)
				{
					glUniform4f(tintLocation, 1.0f, 1.0f, 1.0f, 1.0f);
				}
			}
			if (m_attrTestKind == 1u || m_attrTestKind == 2u)
			{
				const GLint offsetLocation = glGetUniformLocation(m_attrProgram, "uOffset");
				if (offsetLocation >= 0)
				{
					glUniform2f(offsetLocation, 0.0f, 0.0f);
				}
			}
			if (m_attrTestKind == 1u)
			{
				// Leading aColor is disabled: its value comes from glVertexAttrib4f; only
				// the position array is enabled. The disabled leading attribute must not
				// drop or shift the shader inputs.
				glBindBuffer(GL_ARRAY_BUFFER, 0);
				if (m_attrColorLoc >= 0)
				{
					glDisableVertexAttribArray((GLuint)m_attrColorLoc);
					glVertexAttrib4f((GLuint)m_attrColorLoc, 1.0f, 0.0f, 0.0f, 1.0f);
				}
				if (m_attrPosLoc >= 0)
				{
					static const GLfloat quad[6] = { -1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f };
					glEnableVertexAttribArray((GLuint)m_attrPosLoc);
					glVertexAttribPointer((GLuint)m_attrPosLoc, 2, GL_FLOAT, GL_FALSE, 0, quad);
				}
				glDrawArrays(GL_TRIANGLES, 0, 3);
				if (m_attrPosLoc >= 0)
				{
					glDisableVertexAttribArray((GLuint)m_attrPosLoc);
				}
			}
			else if (m_attrTestKind == 2u)
			{
				glBindBuffer(GL_ARRAY_BUFFER, m_attrBuffer);
				if (m_attrPosLoc >= 0)
				{
					glEnableVertexAttribArray((GLuint)m_attrPosLoc);
					glVertexAttribPointer((GLuint)m_attrPosLoc, 2, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
				}
				if (m_attrColorLoc >= 0)
				{
					glEnableVertexAttribArray((GLuint)m_attrColorLoc);
					glVertexAttribPointer((GLuint)m_attrColorLoc, 4, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(static_cast<uintptr_t>(2 * sizeof(GLfloat))));
				}
				glDrawArrays(GL_TRIANGLES, 0, 3);
				if (m_attrPosLoc >= 0) { glDisableVertexAttribArray((GLuint)m_attrPosLoc); }
				if (m_attrColorLoc >= 0) { glDisableVertexAttribArray((GLuint)m_attrColorLoc); }
				glBindBuffer(GL_ARRAY_BUFFER, 0);
			}
			else
			{
				// One interleaved client stream (pos2 + colour4): the single-stream backend
				// needs a common stride for client arrays.
				static const GLfloat quadColor[18] = {
					-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
					 3.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
					-1.0f,  3.0f, 0.0f, 0.0f, 1.0f, 1.0f
				};
				glBindBuffer(GL_ARRAY_BUFFER, 0);
				if (m_attrPosLoc >= 0)
				{
					glEnableVertexAttribArray((GLuint)m_attrPosLoc);
					glVertexAttribPointer((GLuint)m_attrPosLoc, 2, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)), quadColor);
				}
				if (m_attrColorLoc >= 0)
				{
					glEnableVertexAttribArray((GLuint)m_attrColorLoc);
					glVertexAttribPointer((GLuint)m_attrColorLoc, 4, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						(const void *)((const uint8_t *)quadColor + 2 * sizeof(GLfloat)));
				}
				glDrawArrays(GL_TRIANGLES, 0, 3);
				if (m_attrPosLoc >= 0) { glDisableVertexAttribArray((GLuint)m_attrPosLoc); }
				if (m_attrColorLoc >= 0) { glDisableVertexAttribArray((GLuint)m_attrColorLoc); }
			}
			presentFrame();
			return;
		}
		if (m_fragCoordXyTest)
		{
			if (m_fragCoordXyProgram == 0)
			{
				static const GLchar *const fragCoordXyVertexSource =
					"attribute vec2 aPosition;\n"
					"void main()\n"
					"{\n"
					"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
					"}\n";
				static const GLchar *const fragCoordXyFragmentSource =
					"precision highp float;\n"
					"void main()\n"
					"{\n"
					"	gl_FragColor = vec4(gl_FragCoord.x / 960.0,\n"
					"		gl_FragCoord.y / 544.0, 0.0, 1.0);\n"
					"}\n";
				const GLuint vertexShader = compileShader("fragcoordxy-vertex",
					GL_VERTEX_SHADER, fragCoordXyVertexSource);
				const GLuint fragmentShader = compileShader("fragcoordxy-fragment",
					GL_FRAGMENT_SHADER, fragCoordXyFragmentSource);
				m_fragCoordXyProgram = glCreateProgram();
				glAttachShader(m_fragCoordXyProgram, vertexShader);
				glAttachShader(m_fragCoordXyProgram, fragmentShader);
				glLinkProgram(m_fragCoordXyProgram);
				glGenBuffers(1, &m_fragCoordXyBuffer);
				glBindBuffer(GL_ARRAY_BUFFER, m_fragCoordXyBuffer);
				static const GLfloat fragCoordXyVertices[6] = {
					-1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f
				};
				glBufferData(GL_ARRAY_BUFFER, sizeof(fragCoordXyVertices),
					fragCoordXyVertices, GL_STATIC_DRAW);
				glBindBuffer(GL_ARRAY_BUFFER, 0);
				if (!m_fragCoordXyLogged)
				{
					m_fragCoordXyLogged = true;
					getLog().info("gl2_test: FRAGCOORDXY setup prog=%u pos=%d link=%d "
						"err=0x%04X", (unsigned int)m_fragCoordXyProgram,
						(int)glGetAttribLocation(m_fragCoordXyProgram, "aPosition"),
						(int)0, (unsigned int)glGetError());
				}
			}
			glViewport(0, 0, kg_displayWidth, kg_displayHeight);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glUseProgram(m_fragCoordXyProgram);
			glBindBuffer(GL_ARRAY_BUFFER, m_fragCoordXyBuffer);
			const GLint fragCoordXyPosition =
				glGetAttribLocation(m_fragCoordXyProgram, "aPosition");
			if (fragCoordXyPosition >= 0)
			{
				glEnableVertexAttribArray((GLuint)fragCoordXyPosition);
				glVertexAttribPointer((GLuint)fragCoordXyPosition, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(2 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
			}
			glDrawArrays(GL_TRIANGLES, 0, 3);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			presentFrame();
			return;
		}
		if (m_samplerUnitTest)
		{
			// Two solid 8x8 textures on GL units 1 and 2 selected by glUniform1i(sampler,unit);
			// the fragment sums both samples, so the correct result is magenta.
			if (m_samplerUnitProgram == 0)
			{
				static const GLchar *const samplerUnitVertexSource =
					"attribute vec2 aPosition;\n"
					"varying vec2 vUV;\n"
					"void main()\n"
					"{\n"
					"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
					"	vUV = aPosition * 0.5 + 0.5;\n"
					"}\n";
				static const GLchar *const samplerUnitFragmentSource =
					"precision mediump float;\n"
					"uniform sampler2D uTexA;\n"
					"uniform sampler2D uTexB;\n"
					"varying vec2 vUV;\n"
					"void main()\n"
					"{\n"
					"	gl_FragColor = texture2D(uTexA, vUV) + texture2D(uTexB, vUV);\n"
					"}\n";
				const GLuint vertexShader = compileShader("sampler-unit-vertex",
					GL_VERTEX_SHADER, samplerUnitVertexSource);
				const GLuint fragmentShader = compileShader("sampler-unit-fragment",
					GL_FRAGMENT_SHADER, samplerUnitFragmentSource);
				m_samplerUnitProgram = glCreateProgram();
				glAttachShader(m_samplerUnitProgram, vertexShader);
				glAttachShader(m_samplerUnitProgram, fragmentShader);
				glLinkProgram(m_samplerUnitProgram);
				static uint8_t redTexels[8 * 8 * 4];
				static uint8_t blueTexels[8 * 8 * 4];
				for (uint32_t texel = 0; texel < 8u * 8u; texel++)
				{
					redTexels[texel * 4u + 0u] = 255u;
					redTexels[texel * 4u + 3u] = 255u;
					blueTexels[texel * 4u + 2u] = 255u;
					blueTexels[texel * 4u + 3u] = 255u;
				}
				glGenTextures(1, &m_samplerUnitTexA);
				glBindTexture(GL_TEXTURE_2D, m_samplerUnitTexA);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, redTexels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glGenTextures(1, &m_samplerUnitTexB);
				glBindTexture(GL_TEXTURE_2D, m_samplerUnitTexB);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, blueTexels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glGenBuffers(1, &m_samplerUnitBuffer);
				glBindBuffer(GL_ARRAY_BUFFER, m_samplerUnitBuffer);
				static const GLfloat samplerUnitVertices[6] = {
					-1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f
				};
				glBufferData(GL_ARRAY_BUFFER, sizeof(samplerUnitVertices),
					samplerUnitVertices, GL_STATIC_DRAW);
				glBindBuffer(GL_ARRAY_BUFFER, 0);
				if (!m_samplerUnitLogged)
				{
					m_samplerUnitLogged = true;
					getLog().info("gl2_test: SAMPLERUNIT setup prog=%u pos=%d texA=%d texB=%d "
						"link=%d err=0x%04X", (unsigned int)m_samplerUnitProgram,
						(int)glGetAttribLocation(m_samplerUnitProgram, "aPosition"),
						(int)glGetUniformLocation(m_samplerUnitProgram, "uTexA"),
						(int)glGetUniformLocation(m_samplerUnitProgram, "uTexB"),
						(int)0, (unsigned int)glGetError());
				}
			}
			glViewport(0, 0, kg_displayWidth, kg_displayHeight);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, m_samplerUnitTexA);
			glActiveTexture(GL_TEXTURE2);
			glBindTexture(GL_TEXTURE_2D, m_samplerUnitTexB);
			glActiveTexture(GL_TEXTURE0);
			glUseProgram(m_samplerUnitProgram);
			glUniform1i(glGetUniformLocation(m_samplerUnitProgram, "uTexA"), 1);
			glUniform1i(glGetUniformLocation(m_samplerUnitProgram, "uTexB"), 2);
			glBindBuffer(GL_ARRAY_BUFFER, m_samplerUnitBuffer);
			const GLint samplerUnitPosition =
				glGetAttribLocation(m_samplerUnitProgram, "aPosition");
			if (samplerUnitPosition >= 0)
			{
				glEnableVertexAttribArray((GLuint)samplerUnitPosition);
				glVertexAttribPointer((GLuint)samplerUnitPosition, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(2 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
			}
			glDrawArrays(GL_TRIANGLES, 0, 3);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			presentFrame();
			return;
		}
		if (m_pboTest)
		{
			// Upload a 4x4 solid texture through GL_PIXEL_UNPACK_BUFFER, then sample it
			// full-screen with the fixed-function path.
			static const uint8_t pboTexels[4 * 4 * 4] = {
				128, 255, 64, 255, 128, 255, 64, 255, 128, 255, 64, 255, 128, 255, 64, 255,
				128, 255, 64, 255, 128, 255, 64, 255, 128, 255, 64, 255, 128, 255, 64, 255,
				128, 255, 64, 255, 128, 255, 64, 255, 128, 255, 64, 255, 128, 255, 64, 255,
				128, 255, 64, 255, 128, 255, 64, 255, 128, 255, 64, 255, 128, 255, 64, 255
			};
			if (m_pboTexture == 0)
			{
				glGenBuffers(1, &m_pboBuffer);
				glGenTextures(1, &m_pboTexture);
				glBindBuffer(GL_PIXEL_UNPACK_BUFFER, m_pboBuffer);
				glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof(pboTexels), pboTexels,
					GL_STATIC_DRAW);
				glBindTexture(GL_TEXTURE_2D, m_pboTexture);
				// With a PBO bound the data pointer is a byte offset (0 = whole buffer).
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, reinterpret_cast<const void *>(0));
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
				getLog().info("gl2_test: PBOTEST created tex=%u pbo=%u err=0x%04X",
					(unsigned int)m_pboTexture, (unsigned int)m_pboBuffer,
					(unsigned int)glGetError());
			}
			glUseProgram(0);
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_SCISSOR_TEST);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, m_pboTexture);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glBegin(GL_QUADS);
			glTexCoord2f(0.0f, 0.0f); glVertex2f(0.0f, 0.0f);
			glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, 0.0f);
			glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, 1.0f);
			glTexCoord2f(0.0f, 1.0f); glVertex2f(0.0f, 1.0f);
			glEnd();
			glDisable(GL_TEXTURE_2D);
			presentFrame();
			return;
		}
		if (m_fboReadTest && m_fboReadFbo == 0)
		{
			glGenTextures(1, &m_fboReadTexture);
			glBindTexture(GL_TEXTURE_2D, m_fboReadTexture);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindTexture(GL_TEXTURE_2D, 0);
			glGenFramebuffers(1, &m_fboReadFbo);
			glBindFramebuffer(GL_FRAMEBUFFER, m_fboReadFbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, m_fboReadTexture, 0);
			const GLenum fboReadStatus = glCheckFramebufferStatus(GL_FRAMEBUFFER);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			getLog().info("gl2_test: FBOREAD self-test fbo=%u tex=%u status=0x%04X%s",
				(unsigned int)m_fboReadFbo, (unsigned int)m_fboReadTexture,
				(unsigned int)fboReadStatus,
				fboReadStatus == GL_FRAMEBUFFER_COMPLETE ? " (COMPLETE)" : " (INCOMPLETE)");
		}
		if (m_fboReadTest && m_fboReadFbo != 0)
		{
			// Off-screen-only frame: clear the colour texture; the readback verification
			// (below) reads it back through glReadPixels with the READ framebuffer bound.
			glBindFramebuffer(GL_FRAMEBUFFER, m_fboReadFbo);
			glViewport(0, 0, 128, 128);
			glDisable(GL_SCISSOR_TEST);
			glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
			return;
		}
		if (m_fboTest && m_fbo != 0 && m_frameCount >= 2 && m_frameCount < 60)
		{
			glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
			glViewport(0, 0, 128, 128);
			glClearColor(1.0f, 0.0f, 1.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			// Submit the off-screen kick mid-frame (no present, frame stays open): the full
			// display scene below becomes the frame's second kick and is presented normally,
			// so no stale buffer is ever flipped (no flicker).
			sgxlDebugFlushFrame();
		}
		// GL binding state persists across frames, so the display frame MUST re-bind the
		// default framebuffer before its clear/draws; otherwise the whole display scene
		// renders into the still-bound 128x128 FBO surface.
		if (m_fboTest && m_fbo != 0)
		{
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			// The offscreen frame set a 128x128 viewport; the display frame needs the full
			// display viewport back (otherwise the scene only renders in a 128px corner).
			glViewport(0, 0, kg_displayWidth, kg_displayHeight);
			// Dump the FBO surface once a complete offscreen frame has been submitted and
			// finished (dumping inside the offscreen frame would read before the kick runs).
			if (m_frameCount >= 6u)
			{
				static int s_fboDumped = 0;
				if (s_fboDumped == 0)
				{
					s_fboDumped = 1;
					glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
					sgxlDebugWriteBoundFramebuffer("ux0:data/fbodump_off.raw");
					glBindFramebuffer(GL_FRAMEBUFFER, 0);
				}
			}
		}

		GLfloat mvp[16];
		buildMvp(rotationRadians, mvp);

		glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2], kg_clearColor[3]);
		glClear(GL_COLOR_BUFFER_BIT);

		/* gl_PointCoord/SPRITECOORD test (flag ux0:data/sgxl_gl2_pointcoord.txt): the same
		 * isolated point-frame structure as the points-only test; only the fragment
		 * program reads gl_PointCoord. Points are the only primitive in the frame. */
		if (m_pointCoordTest && m_pointCoordProgram != 0 && m_pointBuffer != 0)
		{
			glViewport(0, 0, kg_displayWidth, kg_displayHeight);
			GLfloat identityMvp[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, m_pointCoordGradient);
			glUseProgram(m_pointCoordProgram);
			const GLint mvpLoc = glGetUniformLocation(m_pointCoordProgram, "uMvp");
			if (mvpLoc >= 0)
			{
				glUniformMatrix4fv(mvpLoc, 1, GL_FALSE, identityMvp);
			}
			glBindBuffer(GL_ARRAY_BUFFER, m_pointBuffer);
			if (m_pointCoordPositionLocation >= 0)
			{
				glEnableVertexAttribArray((GLuint)m_pointCoordPositionLocation);
				glVertexAttribPointer((GLuint)m_pointCoordPositionLocation, 3, GL_FLOAT,
					GL_FALSE, (GLsizei)(7 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(0));
			}
			if (m_pointCoordColorLocation >= 0)
			{
				glEnableVertexAttribArray((GLuint)m_pointCoordColorLocation);
				glVertexAttribPointer((GLuint)m_pointCoordColorLocation, 4, GL_FLOAT,
					GL_FALSE, (GLsizei)(7 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
			}
			glDrawArrays(GL_POINTS, 0, 3);
			glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
			if (frameIndex == 29u || frameIndex == 44u)
			{
				// Ground truth: read the rendered draw target directly (no presentation race).
				static uint8_t readback[960u * 544u * 4u];
				glReadPixels(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight,
					GL_RGBA, GL_UNSIGNED_BYTE, readback);
				char path[64];
				snprintf(path, sizeof(path), "ux0:data/pc_readback_f%u.raw",
					(unsigned int)frameIndex);
				FILE *out = fopen(path, "wb");
				if (out != 0)
				{
					fwrite(readback, 1, sizeof(readback), out);
					fclose(out);
					getLog().info("gl2_test: POINTCOORD readback written %s err=0x%04X",
						path, (unsigned int)glGetError());
				}
			}
			presentFrame();
			return;
		}

		/* Isolated native-point-size test (flag ux0:data/sgxl_gl2_pointsonly.txt):
		 * draw only two identity-MVP points every frame; the presented-buffer readback
		 * then measures pure point coverage. */
		{
			if (m_pointsOnlyProbe && m_program != 0 && m_pointBuffer != 0)
			{
				if (m_fbo != 0)
				{
					glBindFramebuffer(GL_FRAMEBUFFER, 0);
				}
				glViewport(0, 0, kg_displayWidth, kg_displayHeight);
				GLfloat identityMvp[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
				glUseProgram(m_program);
				if (m_mvpLocation >= 0)
				{
					glUniformMatrix4fv(m_mvpLocation, 1, GL_FALSE, identityMvp);
				}
				glBindBuffer(GL_ARRAY_BUFFER, m_pointBuffer);
				if (m_positionLocation >= 0)
				{
					glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(7 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(0));
				}
				if (m_colorLocation >= 0)
				{
					glVertexAttribPointer(m_colorLocation, 4, GL_FLOAT, GL_FALSE,
						(GLsizei)(7 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
				}
				{
					/* Primitive mode selector for kick diffs: ux0:data/sgxl_gl2_primmode.txt
					 * first byte 'T' = triangles, 'L' = lines, anything else = points. */
					static int s_primMode = -1;
					if (s_primMode < 0)
					{
						s_primMode = 0;
						FILE *modeFile = fopen("ux0:data/sgxl_gl2_primmode.txt", "rb");
						if (modeFile != 0)
						{
							int ch = fgetc(modeFile);
							fclose(modeFile);
							if (ch == 'T') s_primMode = 1;
							else if (ch == 'L') s_primMode = 2;
							else if (ch == 'F') s_primMode = 3;
							else if (ch == 'B') s_primMode = 4;
							else if (ch == 'E') s_primMode = 5;
							else if (ch == 'R') s_primMode = 6;
							else if (ch == 'D') s_primMode = 7;
						}
					}
					if (s_primMode == 3)
					{
						/* FFP control: draw the same three points through the GL1 fixed-function
						 * path inside the same isolated frame structure. */
						glMatrixMode(GL_PROJECTION);
						glLoadIdentity();
						glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
						glMatrixMode(GL_MODELVIEW);
						glLoadIdentity();
						glBegin(GL_POINTS);
						glColor3f(1.0f, 1.0f, 1.0f);
						glVertex3f(-0.9f, -0.9f, 0.0f);
						glColor3f(1.0f, 1.0f, 1.0f);
						glVertex3f(0.9f, -0.9f, 0.0f);
						glColor3f(1.0f, 1.0f, 1.0f);
						glVertex3f(0.0f, 0.9f, 0.0f);
						glEnd();
					}
					else if (s_primMode == 2)
					{
						glDrawArrays(GL_LINES, 0, 2);
					}
					else if (s_primMode == 3)
					{
					}
					else if (s_primMode == 4)
					{
						/* Warm-up control: draw lines first, then points from the same buffer. */
						glDrawArrays(GL_LINES, 0, 2);
						glDrawArrays(GL_POINTS, 0, 3);
					}
					else if (s_primMode == 7)
					{
						/* Two consecutive point draws: is the FIRST draw of the kick dropped? */
						glDrawArrays(GL_POINTS, 0, 1);
						glBindBuffer(GL_ARRAY_BUFFER, m_pointBuffer);
						if (m_positionLocation >= 0)
						{
							glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE,
								(GLsizei)(7 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
						}
						glDrawArrays(GL_POINTS, 1, 1);
						glDrawArrays(GL_POINTS, 0, 1);
					}
					else if (s_primMode == 6)
					{
						/* Triangle first, then points: tests draw sequencing in the same kick. */
						glDrawArrays(GL_TRIANGLES, 0, 3);
						glDrawArrays(GL_POINTS, 0, 1);
					}
					else if (s_primMode == 5)
					{
						/* glDrawElements points: isolates the glDrawArrays index-generation path. */
						static const GLushort pointIndices[1] = { 0 };
						glDrawElements(GL_POINTS, 1, GL_UNSIGNED_SHORT, pointIndices);
					}
					else if (s_primMode == 1)
					{
						glDrawArrays(GL_TRIANGLES, 0, 3);
					}
					else if (s_primMode == 2)
					{
						glDrawArrays(GL_LINES, 0, 2);
					}
					else
					{
						glDrawArrays(GL_POINTS, 0, 3);
					}
				}
				glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
				presentFrame();
				return;
			}
		}
		if (m_stageDump && frameIndex >= 1u && frameIndex <= 2u)
		{
			char stagePath[64];
			for (int stageBuffer = 0; stageBuffer < 2; stageBuffer++)
			{
				snprintf(stagePath, sizeof(stagePath), "ux0:data/stage_f%u_c_b%d.raw",
					(unsigned int)frameIndex, stageBuffer);
glFinish(); // flush a pipelined present before dumping internal display buffers
				sgxlDebugWriteDisplayBuffer((uint32_t)stageBuffer, stagePath);
			}
		}
		if (frameIndex == 0u)
		{
			for (uint32_t probeBuffer = 0u; probeBuffer < 2u; probeBuffer++)
			{
				uint32_t probeValue = 0u;
				sgxlDebugSampleDisplayBuffer(probeBuffer, 480u, 272u, &probeValue);
				getLog().info("gl2_test: after glClear buffer[%u] centre = 0x%08X",
					(unsigned int)probeBuffer, (unsigned int)probeValue);
			}
		}

		if (m_fboTest && m_fbo != 0 && m_frameCount >= 2 && m_frameCount < 60)
		{
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(0, 0, kg_displayWidth, kg_displayHeight);

			/* Draw the FBO colour texture back to the screen as a centred quad so the
			 * CPU readback can verify the off-screen content. */
			if (m_fboProgram != 0 && m_fboQuadBuffer != 0 && m_fboTexture != 0 &&
				m_frameCount >= 3)
			{
				static uint32_t s_fboStepLogs = 0u;
				const bool fboStepLog = s_fboStepLogs < 4u;
				while (glGetError() != GL_NO_ERROR) {}
				glUseProgram(m_fboProgram);
				if (fboStepLog) { getLog().info("gl2_test: FBOSTEP useProgram err=0x%04X", (unsigned int)glGetError()); }
				glActiveTexture(GL_TEXTURE0);
				glBindTexture(GL_TEXTURE_2D, m_fboTexture);
				if (fboStepLog) { getLog().info("gl2_test: FBOSTEP bindTex err=0x%04X", (unsigned int)glGetError()); }
				if (m_fboSamplerLocation >= 0)
				{
					glUniform1i(m_fboSamplerLocation, 0);
				}
				if (fboStepLog) { getLog().info("gl2_test: FBOSTEP sampler err=0x%04X", (unsigned int)glGetError()); }
				glBindBuffer(GL_ARRAY_BUFFER, m_fboQuadBuffer);
				if (m_fboPositionLocation >= 0)
				{
					glVertexAttribPointer(m_fboPositionLocation, 2, GL_FLOAT, GL_FALSE,
						(GLsizei)(4 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(0));
				}
				if (m_fboTexCoordLocation >= 0)
				{
					glVertexAttribPointer(m_fboTexCoordLocation, 2, GL_FLOAT, GL_FALSE,
						(GLsizei)(4 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(
							static_cast<uintptr_t>(2 * sizeof(GLfloat))));
				}
				if (fboStepLog) { getLog().info("gl2_test: FBOSTEP bindBuf err=0x%04X", (unsigned int)glGetError()); }
				glDrawArrays(GL_TRIANGLES, 0, 6);
				if (fboStepLog)
				{
					s_fboStepLogs++;
					getLog().info("gl2_test: FBOSTEP draw err=0x%04X", (unsigned int)glGetError());
				}
				static uint32_t s_fboQuadLogs = 0u;
				if (s_fboQuadLogs < 8u)
				{
					s_fboQuadLogs++;
					getLog().info("gl2_test: FBOQUAD frame=%u draw err=0x%04X tex=%u prog=%u",
						(unsigned int)m_frameCount, (unsigned int)glGetError(),
						(unsigned int)m_fboTexture, (unsigned int)m_fboProgram);
				}
				glBindTexture(GL_TEXTURE_2D, 0);
				glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
				if (m_positionLocation >= 0)
				{
					glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(0));
				}
				if (m_colorLocation >= 0)
				{
					glVertexAttribPointer(m_colorLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(
							static_cast<uintptr_t>(3 * sizeof(GLfloat))));
				}
			}
		}

		if (m_discardTest && m_discardProgram != 0 && m_discardQuadBuffer != 0 && !m_skipDraw)
		{
			/* GL2 discard self-test: identity MVP, two 2D quads with per-vertex alpha; the
			 * fragment shader discards alpha < 0.5 (right quad), so the left quad must be
			 * the only geometry in the presented buffer. */
			GLfloat identityMvp[16];
			for (int32_t i = 0; i < 16; i++) { identityMvp[i] = 0.0f; }
			identityMvp[0] = 1.0f;
			identityMvp[5] = 1.0f;
			identityMvp[10] = 1.0f;
			identityMvp[15] = 1.0f;
			glUseProgram(m_discardProgram);
			if (m_discardMvpLocation >= 0)
			{
				glUniformMatrix4fv(m_discardMvpLocation, 1, GL_FALSE, identityMvp);
			}
			if (m_discardCutLocation >= 0)
			{
				glUniform1f(m_discardCutLocation, m_discardCut);
			}
			glBindBuffer(GL_ARRAY_BUFFER, m_discardQuadBuffer);
			if (m_discardPositionLocation >= 0)
			{
				glVertexAttribPointer(m_discardPositionLocation, 3, GL_FLOAT, GL_FALSE,
					(GLsizei)(7 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
			}
			if (m_discardColorLocation >= 0)
			{
				glVertexAttribPointer(m_discardColorLocation, 4, GL_FLOAT, GL_FALSE,
					(GLsizei)(7 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
			}
			{
				static uint32_t s_discardDrawLogs = 0u;
				if (s_discardDrawLogs < 4u)
				{
					s_discardDrawLogs++;
					getLog().info("gl2_test: DISCARDRAW frame=%u err=0x%04X prog=%u",
						(unsigned int)m_frameCount, (unsigned int)glGetError(),
						(unsigned int)m_discardProgram);
				}
			}
			glDrawArrays(GL_TRIANGLES, 0, 12);
			glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
			if (m_program != 0)
			{
				glUseProgram(m_program);
			}
		}
		else if (m_fragCoordProbe && m_drawReady && m_program != 0 && m_probeBuffer != 0)
		{
			// WPOS test: identity MVP for the three z-bands; the fragment shader writes
			// gl_FragCoord.{z,w,z/w} into RGB so the readback can decode WPOS semantics.
			glUseProgram(m_program);
			GLfloat identityMvp[16];
			for (int32_t i = 0; i < 16; i++) { identityMvp[i] = 0.0f; }
			identityMvp[0] = 1.0f;
			identityMvp[5] = 1.0f;
			identityMvp[10] = 1.0f;
			identityMvp[15] = 1.0f;
			if (m_mvpLocation >= 0)
			{
				glUniformMatrix4fv(m_mvpLocation, 1, GL_FALSE, identityMvp);
			}
			glBindBuffer(GL_ARRAY_BUFFER, m_probeBuffer);
			if (m_positionLocation >= 0)
			{
				glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE,
					(GLsizei)(6 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(0));
			}
			if (m_colorLocation >= 0)
			{
				glVertexAttribPointer(m_colorLocation, 3, GL_FLOAT, GL_FALSE,
					(GLsizei)(6 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
			}
			glDrawArrays(GL_TRIANGLES, 0, 18);
			glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
		}
		else if (m_drawReady && m_useFfp && !m_skipDraw)
		{
			/* FFP comparison: draw the same triangle through the fixed-function
			 * path to separate GLSL-program content from the shared kick pipeline. */
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(-kg_aspectRatio, kg_aspectRatio, -1.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glRotatef((GLfloat)frameIndex * kg_rotationDegreesPerFrame, 0.0f, 0.0f, 1.0f);
			glBegin(GL_TRIANGLES);
			glColor3f(1.0f, 0.15f, 0.15f);
			glVertex3f(0.0f, 0.6f, 0.0f);
			glColor3f(0.15f, 1.0f, 0.15f);
			glVertex3f(-0.55f, -0.45f, 0.0f);
			glColor3f(0.15f, 0.25f, 1.0f);
			glVertex3f(0.55f, -0.45f, 0.0f);
			glEnd();
		}
		else if (m_drawReady && m_program != 0 && !m_skipDraw)
		{
			glUseProgram(m_program);

			if (m_mvpLocation >= 0)
			{
				glUniformMatrix4fv(m_mvpLocation, 1, GL_FALSE, mvp);
			}

			if (!m_blendTest)
			{
				glDrawArrays(GL_TRIANGLES, 0, 3);
			}

			if (m_blendTest && m_blendQuadBuffer != 0)
			{
				// Additive blend (ONE, ONE) reads the destination: result = dst + src.
				// Expected centre pixel = clamp(clear + (255,0,0)) = (255, 8, 20).
				GLfloat identityMvp[16];
				for (int32_t i = 0; i < 16; i++)
				{
					identityMvp[i] = 0.0f;
				}
				identityMvp[0] = 1.0f;
				identityMvp[5] = 1.0f;
				identityMvp[10] = -1.0f;
				identityMvp[15] = 1.0f;
				if (m_mvpLocation >= 0)
				{
					glUniformMatrix4fv(m_mvpLocation, 1, GL_FALSE, identityMvp);
				}
				glBindBuffer(GL_ARRAY_BUFFER, m_blendQuadBuffer);
				if (m_positionLocation >= 0)
				{
					glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(0));
				}
				if (m_colorLocation >= 0)
				{
					glVertexAttribPointer(m_colorLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
				}
				glEnable(GL_BLEND);
				glBlendFunc(GL_ONE, GL_ONE);
				glDrawArrays(GL_TRIANGLES, 0, 6);
				glDisable(GL_BLEND);
				// Restore the triangle stream for the next frame.
				glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
				if (m_positionLocation >= 0)
				{
					glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(0));
				}
				if (m_colorLocation >= 0)
				{
					glVertexAttribPointer(m_colorLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
				}
			}

			if (m_pointsProbe && m_pointBuffer != 0)
			{
				GLfloat identityMvp[16];
				for (int32_t mi = 0; mi < 16; mi++) { identityMvp[mi] = 0.0f; }
				identityMvp[0] = 1.0f;
				identityMvp[5] = 1.0f;
				identityMvp[10] = 1.0f;
				identityMvp[15] = 1.0f;
				if (m_mvpLocation >= 0)
				{
					glUniformMatrix4fv(m_mvpLocation, 1, GL_FALSE, identityMvp);
				}
				glBindBuffer(GL_ARRAY_BUFFER, m_pointBuffer);
				if (m_positionLocation >= 0)
				{
					glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(7 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(0));
				}
				if (m_colorLocation >= 0)
				{
					glVertexAttribPointer(m_colorLocation, 4, GL_FLOAT, GL_FALSE,
						(GLsizei)(7 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
				}
				glDrawArrays(GL_POINTS, 0, 2);
				glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
				if (m_positionLocation >= 0)
				{
					glVertexAttribPointer(m_positionLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(0));
				}
				if (m_colorLocation >= 0)
				{
					glVertexAttribPointer(m_colorLocation, 3, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
				}
			}
		}

		if (m_stageDump && frameIndex >= 1u && frameIndex <= 2u)
		{
			char stagePath[64];
			for (int stageBuffer = 0; stageBuffer < 2; stageBuffer++)
			{
				snprintf(stagePath, sizeof(stagePath), "ux0:data/stage_f%u_d_b%d.raw",
					(unsigned int)frameIndex, stageBuffer);
glFinish(); // flush a pipelined present before dumping internal display buffers
				sgxlDebugWriteDisplayBuffer((uint32_t)stageBuffer, stagePath);
			}
		}
		if (m_mixedTest)
		{
			// GL1 fixed-function triangle in the left band, recorded AFTER the GL2 shader
			// scene so the same frame's kick must carry both pipelines.
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glBegin(GL_TRIANGLES);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glVertex2f(-0.85f, -0.6f);
			glVertex2f(-0.25f, -0.6f);
			glVertex2f(-0.55f, 0.6f);
			glEnd();
		}
		presentFrame();

		if (frameIndex < 8u)
		{
			SceDisplayFrameBuf fb;
			memset(&fb, 0, sizeof(fb));
			fb.size = sizeof(fb);
glFinish(); // flush a pipelined present before sampling display buffers
			const int32_t fbRc = sceDisplayGetFrameBuf(&fb, SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
			uint32_t samples[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
			sgxlDebugSampleDisplayBuffer(0u, 0u, 0u, &samples[0]);
			sgxlDebugSampleDisplayBuffer(0u, 480u, 272u, &samples[1]);
			sgxlDebugSampleDisplayBuffer(1u, 0u, 0u, &samples[2]);
			sgxlDebugSampleDisplayBuffer(1u, 480u, 272u, &samples[3]);
			if (fbRc >= 0 && fb.base != 0)
			{
				const uint32_t *pixels = (const uint32_t *)fb.base;
				samples[4] = pixels[0];
				samples[5] = pixels[272u * 960u + 480u];
			}
			getLog().info("gl2_test: f%u front=0x%08X apiB0=(0x%08X,0x%08X) "
				"apiB1=(0x%08X,0x%08X) raw=(0x%08X,0x%08X)", (unsigned int)frameIndex,
				(unsigned int)(uintptr_t)fb.base, (unsigned int)samples[0],
				(unsigned int)samples[1], (unsigned int)samples[2],
				(unsigned int)samples[3], (unsigned int)samples[4],
				(unsigned int)samples[5]);
		}
	}

	void Gl2TestApp::logReadbackSkip(uint32_t frameIndex, const char *reason)
	{
		getLog().info("gl2_test: READBACK frame=%u SKIP (%s)",
			(unsigned int)frameIndex, reason);
	}

	// GL_EXTENSIONS / misc API self-test: extension list, glGetStringi, shader precision,
	// GPU memory info, debug markers, DSA smoke, program-binary roundtrip.
	void Gl2TestApp::runExtensionSelfTest(void)
	{
		while (glGetError() != GL_NO_ERROR) {}
		GLint numExtensions = 0;
		glGetIntegerv(GL_NUM_EXTENSIONS, &numExtensions);
		const char *extensions = (const char *)glGetString(GL_EXTENSIONS);
		const uint32_t extensionLength = extensions != 0 ? (uint32_t)strlen(extensions) : 0u;
		auto hasExtension = [extensions](const char *name)
		{
			return extensions != 0 && strstr(extensions, name) != 0;
		};
		const bool keysOk = hasExtension("GL_OES_compressed_ETC1_RGB8_texture") &&
			hasExtension("GL_EXT_texture_compression_s3tc") &&
			hasExtension("GL_IMG_texture_compression_pvrtc") &&
			hasExtension("GL_AMD_compressed_ATC_texture") &&
			hasExtension("GL_OES_compressed_paletted_texture") &&
			hasExtension("GL_ARB_texture_compression_rgtc") &&
			hasExtension("GL_EXT_texture_format_BGRA8888") &&
			hasExtension("GL_OES_texture_float") &&
			hasExtension("GL_OES_texture_half_float") &&
			hasExtension("GL_EXT_debug_marker") &&
			hasExtension("GL_OES_get_program_binary") &&
			hasExtension("GL_NV_fbo_color_attachments") &&
			hasExtension("GL_EXT_multisampled_render_to_texture");
		const char *firstExtension = numExtensions > 0
			? (const char *)glGetStringi(GL_EXTENSIONS, 0u) : 0;
		GLint maxColorAttachments = 0;
		glGetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &maxColorAttachments);
		GLint maxDrawBuffers = 0;
		glGetIntegerv(GL_MAX_DRAW_BUFFERS, &maxDrawBuffers);
		GLint compressedFormatCount = 0;
		glGetIntegerv(GL_NUM_COMPRESSED_TEXTURE_FORMATS, &compressedFormatCount);
		GLint compressedFormats[64] = { 0 };
		const GLint compressedQueryCount = compressedFormatCount < 64 ? compressedFormatCount : 64;
		if (compressedQueryCount > 0)
		{
			glGetIntegerv(GL_COMPRESSED_TEXTURE_FORMATS, compressedFormats);
		}
		bool pvrtcListed = true;
		static const GLint kPvrtcFormats[6] = {
			0x8C00, 0x8C01, 0x8C02, 0x8C03, 0x9137, 0x9138
		};
		for (uint32_t p = 0u; p < 6u; p++)
		{
			bool found = false;
			for (GLint i = 0; i < compressedQueryCount; i++)
			{
				if (compressedFormats[i] == kPvrtcFormats[p]) { found = true; break; }
			}
			if (!found) { pvrtcListed = false; }
		}
		const bool compressedFormatPass = compressedFormatCount == 27 &&
			compressedQueryCount == 27 && pvrtcListed;
		getLog().info("gl2_test: EXTTEST compformats count=%d pvrtc=%d %s",
			(int)compressedFormatCount, pvrtcListed ? 1 : 0,
			compressedFormatPass ? "PASS" : "FAIL");
		GLint precisionRange = 0;
		GLint precisionBits = 0;
		glGetShaderPrecisionFormat(GL_VERTEX_SHADER, 0x8DF2u, &precisionRange, &precisionBits);
		GLint memoryAvailable = 0;
		glGetIntegerv(0x9049u, &memoryAvailable);
		GLint memoryDedicated = 0;
		GLint memoryTotalAvailable = 0;
		glGetIntegerv(0x9047u, &memoryDedicated);
		glGetIntegerv(0x9048u, &memoryTotalAvailable);
		const uint32_t vramTotal = (uint32_t)vglMemTotal(VGL_MEM_VRAM);
		const uint32_t vramFree = (uint32_t)vglMemFree(VGL_MEM_VRAM);
		const uint32_t ramTotal = (uint32_t)vglMemTotal(VGL_MEM_RAM);
		const uint32_t ramFree = (uint32_t)vglMemFree(VGL_MEM_RAM);
		const uint32_t phycontTotal = (uint32_t)vglMemTotal(VGL_MEM_PHYCONT);
		const uint32_t phycontFree = (uint32_t)vglMemFree(VGL_MEM_PHYCONT);
		const uint32_t allTotal = (uint32_t)vglMemTotal(VGL_MEM_ALL);
		const uint32_t allFree = (uint32_t)vglMemFree(VGL_MEM_ALL);
		const bool memoryPass = vramTotal > 0u && vramFree > 0u && vramFree <= vramTotal &&
			ramTotal > 0u && ramFree > 0u && ramFree <= ramTotal &&
			phycontTotal >= phycontFree &&
			allTotal == vramTotal + ramTotal + phycontTotal &&
			allFree == vramFree + ramFree + phycontFree &&
			memoryDedicated == (GLint)(vramTotal / 1024u) &&
			memoryAvailable == (GLint)(vramFree / 1024u) &&
			memoryTotalAvailable == (GLint)(allTotal / 1024u);
		glPushGroupMarkerEXT(0, "sgxl-ext");
		glInsertEventMarkerEXT(0, "sgxl-ext-event");
		glPopGroupMarkerEXT();
		const GLenum markerError = glGetError();
		// DSA smoke: texture parameter + named buffer data through the DSA entry points.
		GLuint dsaTexture = 0u;
		glGenTextures(1, &dsaTexture);
		glBindTexture(GL_TEXTURE_2D, dsaTexture);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTextureParameteri(dsaTexture, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		const GLint dsaFilter = 0;
		GLuint dsaBuffer = 0u;
		const float dsaData[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		glGenBuffers(1, &dsaBuffer);
		glNamedBufferData(dsaBuffer, (GLsizei)sizeof(dsaData), dsaData, GL_STATIC_DRAW);
		const GLenum dsaError = glGetError();
		glDeleteTextures(1, &dsaTexture);
		glDeleteBuffers(1, &dsaBuffer);
		// Program-binary roundtrip (source-based portable binary).
		static const char *const vertexSource =
			"attribute vec2 aPosition;\n"
			"void main()\n"
			"{\n"
			"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
			"}\n";
		static const char *const fragmentSource =
			"precision mediump float;\n"
			"void main()\n"
			"{\n"
			"	gl_FragColor = vec4(0.0, 1.0, 0.0, 1.0);\n"
			"}\n";
		const GLuint binaryVertex = glCreateShader(GL_VERTEX_SHADER);
		const GLuint binaryFragment = glCreateShader(GL_FRAGMENT_SHADER);
		glShaderSource(binaryVertex, 1, &vertexSource, 0);
		glShaderSource(binaryFragment, 1, &fragmentSource, 0);
		glCompileShader(binaryVertex);
		glCompileShader(binaryFragment);
		const GLuint binaryProgram = glCreateProgram();
		glAttachShader(binaryProgram, binaryVertex);
		glAttachShader(binaryProgram, binaryFragment);
		glLinkProgram(binaryProgram);
		GLint binaryLinked = 0;
		glGetProgramiv(binaryProgram, GL_LINK_STATUS, &binaryLinked);
		static uint8_t binaryData[4096];
		GLsizei binaryLength = 0;
		GLenum binaryFormat = 0;
		glGetProgramBinary(binaryProgram, (GLsizei)sizeof(binaryData), &binaryLength,
			&binaryFormat, binaryData);
		const GLuint binaryProgram2 = glCreateProgram();
		glProgramBinary(binaryProgram2, binaryFormat, binaryData, binaryLength);
		GLint binaryLinked2 = 0;
		glGetProgramiv(binaryProgram2, GL_LINK_STATUS, &binaryLinked2);
		GLint queriedBinaryLength = 0;
		glGetProgramiv(binaryProgram, GL_PROGRAM_BINARY_LENGTH, &queriedBinaryLength);
		const bool binaryLengthOk = binaryLength > 0 &&
			queriedBinaryLength == (GLint)binaryLength;
		const GLenum binaryError = glGetError();
		glDeleteProgram(binaryProgram);
		glDeleteProgram(binaryProgram2);
		glDeleteShader(binaryVertex);
		glDeleteShader(binaryFragment);
		const bool binaryPass = binaryLinked != 0 && binaryLinked2 != 0 &&
			binaryLength > 0 && binaryLengthOk && binaryError == GL_NO_ERROR;
		getLog().info("gl2_test: EXTTEST extensions=%d strlen=%u keys=%d first=%s "
			"maxColorAttachments=%d maxDrawBuffers=%d",
			(int)numExtensions, (unsigned int)extensionLength, (int)keysOk,
			firstExtension != 0 ? firstExtension : "(null)", (int)maxColorAttachments,
			(int)maxDrawBuffers);
		getLog().info("gl2_test: EXTTEST precision_highp=%d/%d mem_kib=%d marker_err=0x%04X "
			"dsa_err=0x%04X dsa_filter=0x%04X",
			(int)precisionRange, (int)precisionBits,
			(int)memoryAvailable, (unsigned int)markerError, (unsigned int)dsaError,
			(unsigned int)dsaFilter);
		getLog().info("gl2_test: EXTTEST memory dedicated=%d/%d total_avail=%d/%d "
			"vram=%u/%u ram=%u/%u phycont=%u/%u all=%u/%u %s",
			(int)memoryDedicated, (int)(vramTotal / 1024u), (int)memoryTotalAvailable,
			(int)(allTotal / 1024u), (unsigned)vramTotal, (unsigned)vramFree,
			(unsigned)ramTotal, (unsigned)ramFree, (unsigned)phycontTotal,
			(unsigned)phycontFree, (unsigned)allTotal, (unsigned)allFree,
			memoryPass ? "PASS" : "FAIL");
		// GL query test: limits/capabilities that apps query during startup.
		// Values follow the backend capabilities and VitaGL's get_info.c where applicable.
		{
			bool queryOk = true;
			uint32_t queryCount = 0;
			auto checkQuery = [&queryOk, &queryCount, this](GLenum pname, GLint expected)
			{
				GLint value = -999;
				glGetIntegerv(pname, &value);
				const GLenum error = glGetError();
				if (value != expected || error != GL_NO_ERROR)
				{
					getLog().info("gl2_test: QUERYMISMATCH pname=0x%04X value=%d expected=%d "
						"err=0x%04X", (unsigned)pname, (int)value, (int)expected,
						(unsigned)error);
					queryOk = false;
				}
				queryCount++;
			};
			checkQuery(GL_MAX_TEXTURE_SIZE, 4096);
			checkQuery(GL_MAX_VERTEX_ATTRIBS, 16);
			checkQuery(GL_MAX_TEXTURE_IMAGE_UNITS, 16);
			checkQuery(GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS, 16);
			checkQuery(GL_MAX_VERTEX_UNIFORM_VECTORS, 128);
			checkQuery(GL_MAX_FRAGMENT_UNIFORM_VECTORS, 128);
			checkQuery(GL_MAX_VERTEX_UNIFORM_COMPONENTS, 512);
			checkQuery(GL_MAX_FRAGMENT_UNIFORM_COMPONENTS, 512);
			checkQuery(GL_MAX_CUBE_MAP_TEXTURE_SIZE, 1024);
			checkQuery(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, 1);
			checkQuery(GL_MAX_CLIP_PLANES, 7);
			checkQuery(GL_MAX_LIGHTS, 8);
			checkQuery(GL_MAX_MODELVIEW_STACK_DEPTH, 32);
			checkQuery(GL_MAX_PROJECTION_STACK_DEPTH, 8);
			checkQuery(GL_MAX_TEXTURE_STACK_DEPTH, 8);
			checkQuery(GL_MAX_TEXTURE_UNITS, 4);
			checkQuery(GL_MAX_TEXTURE_COORDS, 4);
			checkQuery(GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS, 16);
			checkQuery(GL_MAX_VARYING_FLOATS, 40);
			checkQuery(GL_MAX_VARYING_VECTORS, 8);
			checkQuery(GL_MAX_ELEMENTS_INDICES, 0x7FFFFFFF);
			checkQuery(GL_MAX_ELEMENTS_VERTICES, 0x7FFFFFFF);
			checkQuery(GL_MAX_COLOR_ATTACHMENTS, 1);
			checkQuery(GL_MAX_DRAW_BUFFERS, 1);
			checkQuery(GL_NUM_PROGRAM_BINARY_FORMATS, 1);
			checkQuery(GL_NUM_SHADER_BINARY_FORMATS, 0);
			checkQuery(GL_SHADER_COMPILER, 1);
			checkQuery(GL_MAJOR_VERSION, 2);
			checkQuery(GL_MINOR_VERSION, 0);
			checkQuery(GL_DOUBLEBUFFER, 1);
			checkQuery(GL_PROGRAM_BINARY_FORMATS, 0x53584C31); // GL_PROGRAM_BINARY_FORMATS ('SXL1')
			{
				GLint renderbufferMax = 0;
				glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &renderbufferMax);
				if (renderbufferMax != 4096 || glGetError() != GL_NO_ERROR)
				{
					queryOk = false;
				}
				queryCount++;
			}
			{
				GLint viewportDims[2] = { 0, 0 };
				glGetIntegerv(GL_MAX_VIEWPORT_DIMS, viewportDims);
				if (viewportDims[0] != 4096 || viewportDims[1] != 4096 ||
					glGetError() != GL_NO_ERROR)
				{
					queryOk = false;
				}
				queryCount++;
			}
			getLog().info("gl2_test: QUERYTEST count=%u %s", (unsigned int)queryCount,
				queryOk ? "PASS" : "FAIL");
		}
		// GLES2 core texture-parameter and buffer-pointer queries.
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint queryTexture = 0;
			glGenTextures(1, &queryTexture);
			glBindTexture(GL_TEXTURE_2D, queryTexture);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_MIRRORED_REPEAT);
			GLint texMin = 0, texMag = 0, texWrapS = 0, texWrapT = 0;
			glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &texMin);
			glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, &texMag);
			glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, &texWrapS);
			glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, &texWrapT);
			GLfloat texLodBias = 0.0f;
			glGetTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, &texLodBias);
			const GLenum texParamError = glGetError();
			const bool texParamPass = texParamError == GL_NO_ERROR &&
				texMin == GL_LINEAR_MIPMAP_LINEAR && texMag == GL_LINEAR &&
				texWrapS == GL_CLAMP_TO_EDGE && texWrapT == GL_MIRRORED_REPEAT &&
				texLodBias == 0.0f;
			glBindTexture(GL_TEXTURE_2D, 0);
			glDeleteTextures(1, &queryTexture);
			getLog().info("gl2_test: EXTTEST texparam min=0x%04X mag=0x%04X wrap=0x%04X/0x%04X "
				"lod=%.2f err=0x%04X %s", (unsigned)texMin, (unsigned)texMag,
				(unsigned)texWrapS, (unsigned)texWrapT, (double)texLodBias,
				(unsigned)texParamError, texParamPass ? "PASS" : "FAIL");
		}
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint queryBuffer = 0;
			glGenBuffers(1, &queryBuffer);
			glBindBuffer(GL_ARRAY_BUFFER, queryBuffer);
			static const float bufferData[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
			glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(bufferData), bufferData,
				GL_STATIC_DRAW);
			GLint mappedBefore = 0;
			glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAPPED, &mappedBefore);
			void *mappedPointer = glMapBuffer(GL_ARRAY_BUFFER, GL_READ_WRITE);
			GLint mappedAfter = 0;
			glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAPPED, &mappedAfter);
			void *queriedPointer = 0;
			glGetBufferPointerv(GL_ARRAY_BUFFER, GL_BUFFER_MAP_POINTER, &queriedPointer);
			const bool bufferPtrPass = glGetError() == GL_NO_ERROR && mappedBefore == 0 &&
				mappedAfter == 1 && mappedPointer != 0 && queriedPointer == mappedPointer;
			glUnmapBuffer(GL_ARRAY_BUFFER);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glDeleteBuffers(1, &queryBuffer);
			getLog().info("gl2_test: EXTTEST bufferptr map=%p get=%p mapped=%d/%d %s",
				mappedPointer, queriedPointer, (int)mappedBefore, (int)mappedAfter,
				bufferPtrPass ? "PASS" : "FAIL");
		}
		// glCopyTexImage2D must read the READ framebuffer, not the DRAW framebuffer.
		// Render red into A and green into B, bind READ=A / DRAW=B, copy into a texture,
		// attach that texture to FBO C and verify the readback is red (from A).
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint fbos[3] = { 0u, 0u, 0u };
			GLuint rbos[2] = { 0u, 0u };
			GLuint copyTexture = 0u;
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glGenFramebuffers(3, fbos);
			glGenRenderbuffers(2, rbos);
			for (int i = 0; i < 2; i++)
			{
				glBindFramebuffer(GL_FRAMEBUFFER, fbos[i]);
				glBindRenderbuffer(GL_RENDERBUFFER, rbos[i]);
				glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 16, 16);
				glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
					GL_RENDERBUFFER, rbos[i]);
			}
			glViewport(0, 0, 16, 16);
			glBindFramebuffer(GL_FRAMEBUFFER, fbos[0]);
			glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			glBindFramebuffer(GL_FRAMEBUFFER, fbos[1]);
			glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			glGenTextures(1, &copyTexture);
			glBindTexture(GL_TEXTURE_2D, copyTexture);
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbos[0]);
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[1]);
			glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 0, 0, 16, 16, 0);
			glBindFramebuffer(GL_FRAMEBUFFER, fbos[2]);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, copyTexture, 0);
			uint8_t copyPixel[4] = { 0u, 0u, 0u, 0u };
			glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, copyPixel);
			const GLenum copyError = glGetError();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glBindRenderbuffer(GL_RENDERBUFFER, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteFramebuffers(3, fbos);
			glDeleteRenderbuffers(2, rbos);
			glDeleteTextures(1, &copyTexture);
			const bool copyReadSourcePass = copyError == GL_NO_ERROR &&
				copyPixel[0] >= 247u && copyPixel[1] <= 8u && copyPixel[2] <= 8u &&
				copyPixel[3] >= 247u;
			getLog().info("gl2_test: EXTTEST copytex read=%02X%02X%02X%02X err=0x%04X %s",
				copyPixel[0], copyPixel[1], copyPixel[2], copyPixel[3],
				(unsigned)copyError, copyReadSourcePass ? "PASS" : "FAIL");
		}
		// glPolygonMode must rasterise polygons as hardware wireframe/points:
		// draw a 32x32 red triangle quad into an FBO with FILL / LINE / POINT (FFP immediate
		// path) and compare the covered-pixel count plus an off-diagonal interior sample.
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint fbo = 0u, colorTex = 0u;
			glGenFramebuffers(1, &fbo);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			GLint savedPolygon[2] = { 0, 0 };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glGetIntegerv(GL_POLYGON_MODE, savedPolygon);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_LIGHTING);
			glDisable(GL_FOG);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glDepthMask(GL_TRUE);
			const GLint polyFboStatus = (GLint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
			glMatrixMode(GL_PROJECTION);
			glPushMatrix();
			glLoadIdentity();
			glMatrixMode(GL_MODELVIEW);
			glPushMatrix();
			glLoadIdentity();
			uint32_t coverage[3] = { 0u, 0u, 0u };
			uint8_t firstSamples[3][4] = { { 0u, 0u, 0u, 0u }, { 0u, 0u, 0u, 0u },
				{ 0u, 0u, 0u, 0u } };
			static const GLenum modes[3] = { GL_FILL, GL_LINE, GL_POINT };
			for (int m = 0; m < 3; m++)
			{
				glPolygonMode(GL_FRONT_AND_BACK, modes[m]);
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT);
				glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
				glBegin(GL_TRIANGLES);
				glVertex2f(-0.5f, -0.5f);
				glVertex2f(0.5f, -0.5f);
				glVertex2f(-0.5f, 0.5f);
				glVertex2f(0.5f, -0.5f);
				glVertex2f(0.5f, 0.5f);
				glVertex2f(-0.5f, 0.5f);
				glEnd();
				sgxlDebugFlushFrame();
				sgxlDebugWaitIdle();
				static uint8_t pixels[32u * 32u * 4u];
				memset(pixels, 0, sizeof(pixels));
				glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
				glReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
				uint32_t nonBlack = 0u;
				for (uint32_t i = 0u; i < 32u * 32u; i++)
				{
					if (pixels[i * 4u + 0u] > 128u) { nonBlack++; }
				}
				coverage[m] = nonBlack;
				firstSamples[m][0] = pixels[((16u * 32u) + 16u) * 4u + 0u];
				firstSamples[m][1] = pixels[((16u * 32u) + 16u) * 4u + 1u];
				firstSamples[m][2] = pixels[((16u * 32u) + 16u) * 4u + 2u];
				firstSamples[m][3] = pixels[((16u * 32u) + 16u) * 4u + 3u];
			}
			const GLenum polyError = glGetError();
			glMatrixMode(GL_PROJECTION);
			glPopMatrix();
			glMatrixMode(GL_MODELVIEW);
			glPopMatrix();
			glPolygonMode(GL_FRONT_AND_BACK, (GLenum)savedPolygon[1]);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			const bool polygonPass = polyFboStatus == 0x8CD5 && polyError == GL_NO_ERROR &&
				coverage[0] > 200u && coverage[1] > 20u && coverage[1] < coverage[0] &&
				coverage[2] > 0u && coverage[2] < coverage[1];
			getLog().info("gl2_test: EXTTEST polygonmode fbo=0x%04X fill=%u line=%u point=%u "
				"c=%02X%02X%02X/%02X%02X%02X/%02X%02X%02X err=0x%04X %s",
				(unsigned)polyFboStatus, (unsigned)coverage[0], (unsigned)coverage[1],
				(unsigned)coverage[2], firstSamples[0][0], firstSamples[0][1],
				firstSamples[0][2], firstSamples[1][0], firstSamples[1][1],
				firstSamples[1][2], firstSamples[2][0], firstSamples[2][1],
				firstSamples[2][2], (unsigned)polyError,
				polygonPass ? "PASS" : "FAIL");
		}
		// Clip planes: GL_CLIP_PLANE6 must work (7 planes, matching VitaGL) and
		// glClipPlane must transform the caller's object-space equation by the inverse-
		// transpose of the current modelview into eye space at call time.
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint fbo = 0u, colorTex = 0u;
			glGenFramebuffers(1, &fbo);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_LIGHTING);
			glDisable(GL_FOG);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			GLint maxClipPlanes = 0;
			glGetIntegerv(GL_MAX_CLIP_PLANES, &maxClipPlanes);
			glMatrixMode(GL_PROJECTION);
			glPushMatrix();
			glLoadIdentity();
			glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
			glMatrixMode(GL_MODELVIEW);
			glPushMatrix();
			glLoadIdentity();
			auto drawClippedQuad = [&]() -> void
			{
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT);
				glColor4f(1.0f, 1.0f, 0.0f, 1.0f);
				glBegin(GL_QUADS);
				glVertex2f(-1.0f, -1.0f);
				glVertex2f(1.0f, -1.0f);
				glVertex2f(1.0f, 1.0f);
				glVertex2f(-1.0f, 1.0f);
				glEnd();
				sgxlDebugFlushFrame();
				sgxlDebugWaitIdle();
			};
			static uint8_t clipPixels[32u * 32u * 4u];
			auto sampleAt = [&](uint32_t x, uint32_t y, uint8_t out[3]) -> void
			{
				const uint32_t i = (y * 32u + x) * 4u;
				out[0] = clipPixels[i + 0u];
				out[1] = clipPixels[i + 1u];
				out[2] = clipPixels[i + 2u];
			};
			// A: GL_CLIP_PLANE6 with identity modelview: left half clipped, right stays yellow.
			glEnable(GL_CLIP_PLANE6);
			glClipPlanef(GL_CLIP_PLANE6, (const GLfloat[4]){ 1.0f, 0.0f, 0.0f, 0.0f });
			drawClippedQuad();
			memset(clipPixels, 0, sizeof(clipPixels));
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, clipPixels);
			uint8_t plane6Left[3] = { 0u, 0u, 0u }, plane6Right[3] = { 0u, 0u, 0u };
			sampleAt(8u, 16u, plane6Left);
			sampleAt(24u, 16u, plane6Right);
			glDisable(GL_CLIP_PLANE6);
			// B: translated modelview (+0.5 x) and object-space plane x=0 -> eye plane x=0.5.
			glLoadIdentity();
			glTranslatef(0.5f, 0.0f, 0.0f);
			glEnable(GL_CLIP_PLANE0);
			glClipPlanef(GL_CLIP_PLANE0, (const GLfloat[4]){ 1.0f, 0.0f, 0.0f, 0.0f });
			drawClippedQuad();
			memset(clipPixels, 0, sizeof(clipPixels));
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, clipPixels);
			uint8_t transformClipped[3] = { 0u, 0u, 0u },
				transformVisible[3] = { 0u, 0u, 0u };
			sampleAt(20u, 16u, transformClipped); // eye x = 0.25 < 0.5 -> clipped
			sampleAt(28u, 16u, transformVisible); // eye x = 0.75 >= 0.5 -> yellow
			const GLenum clipError = glGetError();
			glDisable(GL_CLIP_PLANE0);
			glMatrixMode(GL_PROJECTION);
			glPopMatrix();
			glMatrixMode(GL_MODELVIEW);
			glPopMatrix();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			const bool clipPass = maxClipPlanes == 7 && clipError == GL_NO_ERROR &&
				plane6Left[0] <= 8u && plane6Left[1] <= 8u &&
				plane6Right[0] >= 247u && plane6Right[1] >= 247u && plane6Right[2] <= 8u &&
				transformClipped[0] <= 8u && transformClipped[1] <= 8u &&
				transformVisible[0] >= 247u && transformVisible[1] >= 247u &&
				transformVisible[2] <= 8u;
			getLog().info("gl2_test: EXTTEST clip7 max=%d p6=%02X%02X%02X/%02X%02X%02X "
				"tf=%02X%02X%02X/%02X%02X%02X err=0x%04X %s", (int)maxClipPlanes,
				plane6Left[0], plane6Left[1], plane6Left[2], plane6Right[0],
				plane6Right[1], plane6Right[2], transformClipped[0],
				transformClipped[1], transformClipped[2], transformVisible[0],
				transformVisible[1], transformVisible[2], (unsigned)clipError,
				clipPass ? "PASS" : "FAIL");
		}
		// glPushAttrib/glPopAttrib: the full attribute snapshot must restore matrices,
		// clip planes, polygon mode, current colour, blend/depth state, texture bindings and
		// active unit according to the saved mask, while a narrow mask must leave other state
		// untouched.
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint fbo = 0u, colorTex = 0u, texA = 0u, texB = 0u;
			glGenFramebuffers(1, &fbo);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glGenTextures(1, &texA);
			glBindTexture(GL_TEXTURE_2D, texA);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glGenTextures(1, &texB);
			glBindTexture(GL_TEXTURE_2D, texB);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glBindTexture(GL_TEXTURE_2D, texA);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_LIGHTING);
			glDisable(GL_FOG);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glDepthMask(GL_TRUE);
			glMatrixMode(GL_PROJECTION);
			glPushMatrix();
			glLoadIdentity();
			glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
			glMatrixMode(GL_MODELVIEW);
			glPushMatrix();
			glLoadIdentity();
			auto drawAttribQuad = [&]() -> void
			{
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT);
				glBegin(GL_QUADS);
				glVertex2f(-1.0f, -1.0f);
				glVertex2f(1.0f, -1.0f);
				glVertex2f(1.0f, 1.0f);
				glVertex2f(-1.0f, 1.0f);
				glEnd();
				sgxlDebugFlushFrame();
				sgxlDebugWaitIdle();
			};
			static uint8_t attribPixels[32u * 32u * 4u];
			auto attribPixel = [&](uint32_t x, uint32_t y) -> uint32_t
			{
				const uint32_t i = (y * 32u + x) * 4u;
				return ((uint32_t)attribPixels[i] << 24u) |
					((uint32_t)attribPixels[i + 1u] << 16u) |
					((uint32_t)attribPixels[i + 2u] << 8u) | attribPixels[i + 3u];
			};
			glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
			glEnable(GL_CLIP_PLANE0);
			glClipPlanef(GL_CLIP_PLANE0, (const GLfloat[4]){ 0.0f, 0.0f, 0.0f, 1.0f });
			glPushAttrib(GL_ALL_ATTRIB_BITS);
			glLoadIdentity();
			glTranslatef(0.5f, 0.0f, 0.0f);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
			glEnable(GL_BLEND);
			glDepthMask(GL_FALSE);
			glClipPlanef(GL_CLIP_PLANE0, (const GLfloat[4]){ 1.0f, 0.0f, 0.0f, 0.0f });
			glBindTexture(GL_TEXTURE_2D, texB);
			glActiveTexture(GL_TEXTURE1);
			glPopAttrib();
			GLfloat currentColor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetFloatv(GL_CURRENT_COLOR, currentColor);
			GLint polygonModeQ[2] = { 0, 0 };
			glGetIntegerv(GL_POLYGON_MODE, polygonModeQ);
			const GLboolean blendQ = glIsEnabled(GL_BLEND);
			GLboolean depthMaskQ = GL_FALSE;
			glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMaskQ);
			GLfloat modelviewQ[16] = { 0.0f };
			glGetFloatv(GL_MODELVIEW_MATRIX, modelviewQ);
			GLint activeTextureQ = 0;
			glGetIntegerv(GL_ACTIVE_TEXTURE, &activeTextureQ);
			GLint textureBindingQ = 0;
			glGetIntegerv(GL_TEXTURE_BINDING_2D, &textureBindingQ);
			drawAttribQuad();
			memset(attribPixels, 0, sizeof(attribPixels));
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, attribPixels);
			const uint32_t fullLeft = attribPixel(8u, 16u);
			const uint32_t fullCentre = attribPixel(16u, 16u);
			const uint32_t fullRight = attribPixel(24u, 16u);
			// Narrow mask: only depth state is restored; blend and current colour changes stay.
			glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
			glDepthMask(GL_TRUE);
			glDisable(GL_BLEND);
			glPushAttrib(GL_DEPTH_BUFFER_BIT);
			glDepthMask(GL_FALSE);
			glEnable(GL_BLEND);
			glColor4f(0.0f, 0.0f, 1.0f, 1.0f);
			glPopAttrib();
			GLboolean narrowDepthMask = GL_FALSE;
			glGetBooleanv(GL_DEPTH_WRITEMASK, &narrowDepthMask);
			const GLboolean narrowBlend = glIsEnabled(GL_BLEND);
			GLfloat narrowColor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetFloatv(GL_CURRENT_COLOR, narrowColor);
			const GLenum attribError = glGetError();
			glDisable(GL_CLIP_PLANE0);
			glDisable(GL_BLEND);
			glDepthMask(GL_TRUE);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
			glMatrixMode(GL_PROJECTION);
			glPopMatrix();
			glMatrixMode(GL_MODELVIEW);
			glPopMatrix();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			glDeleteTextures(1, &texA);
			glDeleteTextures(1, &texB);
			const uint32_t expectedRed = 0xFF0000FFu;
			const bool attribsPass = attribError == GL_NO_ERROR &&
				currentColor[0] >= 0.99f && currentColor[1] <= 0.01f &&
				currentColor[2] <= 0.01f && currentColor[3] >= 0.99f &&
				polygonModeQ[1] == GL_FILL && blendQ == GL_FALSE &&
				depthMaskQ == GL_TRUE && modelviewQ[12] <= 0.001f &&
				modelviewQ[13] <= 0.001f && activeTextureQ == GL_TEXTURE0 &&
				textureBindingQ == (GLint)texA && fullLeft == expectedRed &&
				fullCentre == expectedRed && fullRight == expectedRed &&
				narrowDepthMask == GL_TRUE && narrowBlend == GL_TRUE &&
				narrowColor[0] <= 0.01f && narrowColor[2] >= 0.99f;
			getLog().info("gl2_test: EXTTEST attribs color=%.2f,%.2f,%.2f,%.2f poly=0x%04X "
				"blend=%d depthmask=%d mv=%.2f,%.2f tex=0x%04X/%d px=%08X/%08X/%08X "
				"mask=%d/%d/%.2f err=0x%04X %s", (double)currentColor[0],
				(double)currentColor[1], (double)currentColor[2], (double)currentColor[3],
				(unsigned)polygonModeQ[1], (int)blendQ, (int)depthMaskQ,
				(double)modelviewQ[12], (double)modelviewQ[13],
				(unsigned)activeTextureQ, (int)textureBindingQ, (unsigned)fullLeft,
				(unsigned)fullCentre, (unsigned)fullRight, (int)narrowDepthMask,
				(int)narrowBlend, (double)narrowColor[2], (unsigned)attribError,
				attribsPass ? "PASS" : "FAIL");
		}
		// F16 FBO readback: RGBA16F colour targets must be readable as
		// GL_RGBA/GL_FLOAT (HDR preserved), GL_RGBA/GL_HALF_FLOAT_OES and GL_RGBA/GL_UNSIGNED_BYTE
		// (clamped), and ordinary A8 FBOs must also support float readback.
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint f16Tex = 0u, f16Fbo = 0u, a8Tex = 0u, a8Fbo = 0u;
			// Upload an HDR half-float RGBA image (R=1.5, G=0.5, B=2.0, A=1.0) and attach
			// it as an FBO colour target: the readback must preserve values above 1.
			static uint16_t halfPixels[16u * 16u * 4u];
			for (uint32_t i = 0u; i < 16u * 16u; i++)
			{
				halfPixels[i * 4u + 0u] = 0x3E00u; // 1.5
				halfPixels[i * 4u + 1u] = 0x3800u; // 0.5
				halfPixels[i * 4u + 2u] = 0x4000u; // 2.0
				halfPixels[i * 4u + 3u] = 0x3C00u; // 1.0
			}
			glGenTextures(1, &f16Tex);
			glBindTexture(GL_TEXTURE_2D, f16Tex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 16, 16, 0, GL_RGBA,
				GL_HALF_FLOAT_OES, halfPixels);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glGenFramebuffers(1, &f16Fbo);
			glBindFramebuffer(GL_FRAMEBUFFER, f16Fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, f16Tex, 0);
			const GLint f16Status = (GLint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
			glGenTextures(1, &a8Tex);
			glBindTexture(GL_TEXTURE_2D, a8Tex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 16, 16, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glGenFramebuffers(1, &a8Fbo);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glViewport(0, 0, 16, 16);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glBindFramebuffer(GL_FRAMEBUFFER, f16Fbo);
			float f16Float[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			uint16_t f16Half[4] = { 0u, 0u, 0u, 0u };
			uint8_t f16Byte[4] = { 0u, 0u, 0u, 0u };
			glBindFramebuffer(GL_READ_FRAMEBUFFER, f16Fbo);
			glReadPixels(8, 8, 1, 1, GL_RGBA, GL_FLOAT, f16Float);
			glReadPixels(8, 8, 1, 1, GL_RGBA, GL_HALF_FLOAT_OES, f16Half);
			glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, f16Byte);
			// Regular A8 FBO as float (normalized 0..1).
			glBindFramebuffer(GL_FRAMEBUFFER, a8Fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, a8Tex, 0);
			glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			float a8Float[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glBindFramebuffer(GL_READ_FRAMEBUFFER, a8Fbo);
			glReadPixels(8, 8, 1, 1, GL_RGBA, GL_FLOAT, a8Float);
			const GLenum f16ReadError = glGetError();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteFramebuffers(1, &f16Fbo);
			glDeleteFramebuffers(1, &a8Fbo);
			glDeleteTextures(1, &f16Tex);
			glDeleteTextures(1, &a8Tex);
			const bool hdrPass = f16Float[0] > 1.45f && f16Float[0] < 1.55f &&
				f16Float[1] > 0.45f && f16Float[1] < 0.55f &&
				f16Float[2] > 1.95f && f16Float[2] < 2.05f &&
				f16Float[3] > 0.95f && f16Float[3] < 1.05f;
			const bool halfPass = f16Half[0] == 0x3E00u && f16Half[1] == 0x3800u &&
				f16Half[2] == 0x4000u && f16Half[3] == 0x3C00u;
			const bool bytePass = f16Byte[0] == 255u && f16Byte[1] == 128u &&
				f16Byte[2] == 255u && f16Byte[3] == 255u;
			const bool a8FloatPass = a8Float[0] > 0.24f && a8Float[0] < 0.26f &&
				a8Float[1] > 0.49f && a8Float[1] < 0.51f &&
				a8Float[2] > 0.74f && a8Float[2] < 0.76f &&
				a8Float[3] > 0.99f && a8Float[3] < 1.01f;
			const bool f16ReadPass = f16Status == 0x8CD5 && f16ReadError == GL_NO_ERROR &&
				hdrPass && halfPass && bytePass && a8FloatPass;
			getLog().info("gl2_test: EXTTEST f16read fbo=0x%04X f=%.3f,%.3f,%.3f,%.3f "
				"h=%04X/%04X/%04X/%04X u8=%u/%u/%u/%u a8f=%.2f,%.2f,%.2f,%.2f "
				"err=0x%04X %s", (unsigned)f16Status, (double)f16Float[0],
				(double)f16Float[1], (double)f16Float[2], (double)f16Float[3],
				(unsigned)f16Half[0], (unsigned)f16Half[1], (unsigned)f16Half[2],
				(unsigned)f16Half[3], (unsigned)f16Byte[0], (unsigned)f16Byte[1],
				(unsigned)f16Byte[2], (unsigned)f16Byte[3], (double)a8Float[0],
				(double)a8Float[1], (double)a8Float[2], (double)a8Float[3],
				(unsigned)f16ReadError, f16ReadPass ? "PASS" : "FAIL");
		}
		// Display list completeness: state calls inside GL_COMPILE lists are recorded
		// (not executed at compile time) and replayed on glCallList: matrices, ortho, viewport,
		// colour, polygon mode, blend/enable and push/pop attrib.
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint fbo = 0u, colorTex = 0u;
			glGenFramebuffers(1, &fbo);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_LIGHTING);
			glDisable(GL_FOG);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glDepthMask(GL_TRUE);
			glMatrixMode(GL_MODELVIEW);
			glPushMatrix();
			glLoadIdentity();
			glColor4f(0.0f, 0.0f, 1.0f, 1.0f);
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
			while (glGetError() != GL_NO_ERROR) {}
			const GLuint list = glGenLists(1);
			glNewList(list, GL_COMPILE);
			glViewport(0, 0, 32, 32);
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
			glPushAttrib(GL_TRANSFORM_BIT | GL_CURRENT_BIT | GL_POLYGON_BIT |
				GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT);
			glEnable(GL_BLEND);
			glBlendFunc(GL_ONE, GL_ZERO);
			glTranslatef(0.5f, 0.0f, 0.0f);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
			glBegin(GL_QUADS);
			glVertex2f(-1.0f, -1.0f);
			glVertex2f(1.0f, -1.0f);
			glVertex2f(1.0f, 1.0f);
			glVertex2f(-1.0f, 1.0f);
			glEnd();
			glPopAttrib();
			glBegin(GL_QUADS);
			glVertex2f(-1.0f, -1.0f);
			glVertex2f(1.0f, -1.0f);
			glVertex2f(1.0f, 1.0f);
			glVertex2f(-1.0f, 1.0f);
			glEnd();
			glEndList();
			// Compile must not execute the recorded state: current colour stays blue, polygon
			// fill stays active, blend stays disabled and the modelview stays identity.
			GLfloat compileColor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetFloatv(GL_CURRENT_COLOR, compileColor);
			GLint compilePolygon[2] = { 0, 0 };
			glGetIntegerv(GL_POLYGON_MODE, compilePolygon);
			const GLboolean compileBlend = glIsEnabled(GL_BLEND);
			GLfloat compileModelview[16] = { 0.0f };
			glGetFloatv(GL_MODELVIEW_MATRIX, compileModelview);
			const bool compileStateUntouched = compileColor[2] >= 0.99f &&
				compileColor[1] <= 0.01f && compilePolygon[1] == GL_FILL &&
				compileBlend == GL_FALSE && compileModelview[12] <= 0.001f;
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			glCallList(list);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			static uint8_t listPixels[32u * 32u * 4u];
			memset(listPixels, 0, sizeof(listPixels));
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, listPixels);
			auto listPixel = [&](uint32_t x, uint32_t y) -> uint32_t
			{
				const uint32_t i = (y * 32u + x) * 4u;
				return ((uint32_t)listPixels[i] << 24u) |
					((uint32_t)listPixels[i + 1u] << 16u) |
					((uint32_t)listPixels[i + 2u] << 8u) | listPixels[i + 3u];
			};
			const uint32_t listLeft = listPixel(8u, 16u);
			const uint32_t listCentre = listPixel(16u, 16u);
			const uint32_t listRight = listPixel(24u, 16u);
			GLfloat postColor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetFloatv(GL_CURRENT_COLOR, postColor);
			GLint postPolygon[2] = { 0, 0 };
			glGetIntegerv(GL_POLYGON_MODE, postPolygon);
			const GLboolean postBlend = glIsEnabled(GL_BLEND);
			GLfloat postModelview[16] = { 0.0f };
			glGetFloatv(GL_MODELVIEW_MATRIX, postModelview);
			const GLenum listError = glGetError();
			glMatrixMode(GL_MODELVIEW);
			glPopMatrix();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteLists(list, 1);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			const uint32_t expectedListRed = 0xFF0000FFu;
			const bool listPass = listError == GL_NO_ERROR && compileStateUntouched &&
				listLeft == expectedListRed && listCentre == expectedListRed &&
				listRight == expectedListRed && postColor[0] >= 0.99f &&
				postColor[1] <= 0.01f && postPolygon[1] == GL_FILL &&
				postBlend == GL_FALSE && postModelview[12] <= 0.001f;
			getLog().info("gl2_test: EXTTEST displaylist compile=%.2f,%.2f,%.2f poly=0x%04X "
				"blend=%d mv=%.2f px=%08X/%08X/%08X post=%.2f,%.2f poly=0x%04X blend=%d "
				"mv=%.2f err=0x%04X %s", (double)compileColor[0], (double)compileColor[1],
				(double)compileColor[2], (unsigned)compilePolygon[1], (int)compileBlend,
				(double)compileModelview[12], (unsigned)listLeft, (unsigned)listCentre,
				(unsigned)listRight, (double)postColor[0], (double)postColor[1],
				(unsigned)postPolygon[1], (int)postBlend, (double)postModelview[12],
				(unsigned)listError, listPass ? "PASS" : "FAIL");
		}
		// Indexed display lists: glDrawElements with client indices copies the index
		// data into the list at compile time, and integer colour calls are recorded via the
		// float colour path.
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint fbo = 0u, colorTex = 0u;
			glGenFramebuffers(1, &fbo);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			GLint savedMatrixMode = GL_MODELVIEW;
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glGetIntegerv(GL_MATRIX_MODE, &savedMatrixMode);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_LIGHTING);
			glDisable(GL_FOG);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glMatrixMode(GL_PROJECTION);
			glPushMatrix();
			glLoadIdentity();
			glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
			glMatrixMode(GL_MODELVIEW);
			glPushMatrix();
			glLoadIdentity();
			static const GLfloat indexedVertices[8] = {
				-1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f
			};
			static uint16_t indexedListIndices[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
			glEnableClientState(GL_VERTEX_ARRAY);
			glVertexPointer(2, GL_FLOAT, 0, indexedVertices);
			glColor4f(0.0f, 0.0f, 1.0f, 1.0f);
			const GLuint list = glGenLists(1);
			glNewList(list, GL_COMPILE);
			glColor4ub(255u, 0u, 0u, 255u);
			glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, indexedListIndices);
			glEndList();
			GLfloat compileColor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetFloatv(GL_CURRENT_COLOR, compileColor);
			// Mutate the caller's index array after compile: the list must keep its copy.
			for (uint32_t i = 0u; i < 6u; i++)
			{
				indexedListIndices[i] = 0u;
			}
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			glCallList(list);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			static uint8_t indexedPixels[32u * 32u * 4u];
			memset(indexedPixels, 0, sizeof(indexedPixels));
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, indexedPixels);
			const uint32_t centreIndex = (16u * 32u + 16u) * 4u;
			const uint32_t centrePixel = ((uint32_t)indexedPixels[centreIndex] << 24u) |
				((uint32_t)indexedPixels[centreIndex + 1u] << 16u) |
				((uint32_t)indexedPixels[centreIndex + 2u] << 8u) |
				indexedPixels[centreIndex + 3u];
			GLfloat postColor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetFloatv(GL_CURRENT_COLOR, postColor);
			const GLenum listError = glGetError();
			glDisableClientState(GL_VERTEX_ARRAY);
			glMatrixMode(GL_PROJECTION);
			glPopMatrix();
			glMatrixMode(GL_MODELVIEW);
			glPopMatrix();
			glMatrixMode((GLenum)savedMatrixMode);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteLists(list, 1);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			const bool indexedPass = listError == GL_NO_ERROR &&
				compileColor[0] <= 0.01f && compileColor[2] >= 0.99f &&
				centrePixel == 0xFF0000FFu && postColor[0] >= 0.99f &&
				postColor[1] <= 0.01f && postColor[2] <= 0.01f;
			getLog().info("gl2_test: EXTTEST listindexed compile=%.2f,%.2f,%.2f "
				"px=%08X post=%.2f,%.2f,%.2f err=0x%04X %s", (double)compileColor[0],
				(double)compileColor[1], (double)compileColor[2], (unsigned)centrePixel,
				(double)postColor[0], (double)postColor[1], (double)postColor[2],
				(unsigned)listError, indexedPass ? "PASS" : "FAIL");
		}
		// GXP binary compatibility: retrieve the native GXP blobs of a compiled
		// program, attach them to fresh shaders with vglShaderGxpBinary, link and render.
		{
			while (glGetError() != GL_NO_ERROR) {}
			static const char *const kGxpVs =
				"attribute vec2 aPos;\n"
				"attribute vec2 aTex;\n"
				"varying vec2 vTex;\n"
				"void main() { vTex = aTex; gl_Position = vec4(aPos, 0.0, 1.0); }\n";
			static const char *const kGxpFs =
				"precision mediump float;\n"
				"varying vec2 vTex;\n"
				"void main() { gl_FragColor = vec4(1.0, 0.5, 0.0, 1.0) + vTex.x * 0.0; }\n";
			GLuint srcVs = glCreateShader(GL_VERTEX_SHADER);
			GLuint srcFs = glCreateShader(GL_FRAGMENT_SHADER);
			glShaderSource(srcVs, 1, &kGxpVs, 0);
			glShaderSource(srcFs, 1, &kGxpFs, 0);
			glCompileShader(srcVs);
			glCompileShader(srcFs);
			GLuint srcProgram = glCreateProgram();
			glAttachShader(srcProgram, srcVs);
			glAttachShader(srcProgram, srcFs);
			glLinkProgram(srcProgram);
			GLint srcLinked = 0;
			glGetProgramiv(srcProgram, GL_LINK_STATUS, &srcLinked);
			static uint8_t gxpVertex[32768];
			static uint8_t gxpFragment[32768];
			uint32_t gxpVertexSize = 0u, gxpFragmentSize = 0u;
			const int gxpVertexQuery = sgxlDebugGetProgramGxp(srcProgram, 0, 0, 0,
				&gxpVertexSize);
			const int gxpFragmentQuery = sgxlDebugGetProgramGxp(srcProgram, 1, 0, 0,
				&gxpFragmentSize);
			bool gxpRead = gxpVertexQuery == 1 && gxpFragmentQuery == 1 &&
				gxpVertexSize > 0u && gxpVertexSize <= sizeof(gxpVertex) &&
				gxpFragmentSize > 0u && gxpFragmentSize <= sizeof(gxpFragment);
			if (gxpRead)
			{
				gxpRead = sgxlDebugGetProgramGxp(srcProgram, 0, gxpVertex,
					(uint32_t)sizeof(gxpVertex), &gxpVertexSize) == 0 &&
					sgxlDebugGetProgramGxp(srcProgram, 1, gxpFragment,
					(uint32_t)sizeof(gxpFragment), &gxpFragmentSize) == 0;
			}
			const GLuint gxpVs = glCreateShader(GL_VERTEX_SHADER);
			const GLuint gxpFs = glCreateShader(GL_FRAGMENT_SHADER);
			if (gxpRead)
			{
				vglShaderGxpBinary(1, &gxpVs, gxpVertex, (GLsizei)gxpVertexSize);
				vglShaderGxpBinary(1, &gxpFs, gxpFragment, (GLsizei)gxpFragmentSize);
			}
			GLuint gxpProgram = glCreateProgram();
			glAttachShader(gxpProgram, gxpVs);
			glAttachShader(gxpProgram, gxpFs);
			glLinkProgram(gxpProgram);
			GLint gxpLinked = 0;
			glGetProgramiv(gxpProgram, GL_LINK_STATUS, &gxpLinked);
			const GLint gxpPos = glGetAttribLocation(gxpProgram, "aPos");
			GLuint fbo = 0u, colorTex = 0u, vbo = 0u;
			glGenFramebuffers(1, &fbo);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			static const GLfloat gxpQuad[16] = {
				-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,
				1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1.0f
			};
			glGenBuffers(1, &vbo);
			glBindBuffer(GL_ARRAY_BUFFER, vbo);
			glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(gxpQuad), gxpQuad,
				GL_STATIC_DRAW);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			// Reference: draw the same quad through the source-compiled program first.
			const GLint srcPos = glGetAttribLocation(srcProgram, "aPos");
			if (srcLinked != 0 && srcPos >= 0)
			{
				glUseProgram(srcProgram);
				const GLint srcTex = glGetAttribLocation(srcProgram, "aTex");
				for (GLuint a = 0u; a < 8u; a++) { glDisableVertexAttribArray(a); }
				glEnableVertexAttribArray((GLuint)srcPos);
				glVertexAttribPointer((GLuint)srcPos, 2, GL_FLOAT, GL_FALSE, 16,
					(const void *)0);
				if (srcTex >= 0)
				{
					glEnableVertexAttribArray((GLuint)srcTex);
					glVertexAttribPointer((GLuint)srcTex, 2, GL_FLOAT, GL_FALSE, 16,
						(const void *)8);
				}
				glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
				glDisableVertexAttribArray((GLuint)srcPos);
				if (srcTex >= 0) { glDisableVertexAttribArray((GLuint)srcTex); }
				glUseProgram(0);
			}
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			uint8_t srcPixel[4] = { 0u, 0u, 0u, 0u };
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, srcPixel);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glClear(GL_COLOR_BUFFER_BIT);
			if (gxpLinked != 0 && gxpPos >= 0)
			{
				glUseProgram(gxpProgram);
				const GLint gxpTex = glGetAttribLocation(gxpProgram, "aTex");
				for (GLuint a = 0u; a < 8u; a++) { glDisableVertexAttribArray(a); }
				glEnableVertexAttribArray((GLuint)gxpPos);
				glVertexAttribPointer((GLuint)gxpPos, 2, GL_FLOAT, GL_FALSE, 16,
					(const void *)0);
				if (gxpTex >= 0)
				{
					glEnableVertexAttribArray((GLuint)gxpTex);
					glVertexAttribPointer((GLuint)gxpTex, 2, GL_FLOAT, GL_FALSE, 16,
						(const void *)8);
				}
				glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
				glDisableVertexAttribArray((GLuint)gxpPos);
				if (gxpTex >= 0) { glDisableVertexAttribArray((GLuint)gxpTex); }
				glUseProgram(0);
			}
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			uint8_t gxpPixel[4] = { 0u, 0u, 0u, 0u };
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, gxpPixel);
			const GLenum gxpError = glGetError();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			glDeleteBuffers(1, &vbo);
			glDeleteProgram(gxpProgram);
			glDeleteShader(gxpVs);
			glDeleteShader(gxpFs);
			glDeleteProgram(srcProgram);
			glDeleteShader(srcVs);
			glDeleteShader(srcFs);
			const bool gxpPass = srcLinked != 0 && gxpRead && gxpLinked != 0 &&
				gxpPos >= 0 && gxpError == GL_NO_ERROR && gxpPixel[0] >= 247u &&
				gxpPixel[1] >= 120u && gxpPixel[1] <= 136u && gxpPixel[2] <= 8u &&
				gxpPixel[3] >= 247u;
			getLog().info("gl2_test: EXTTEST gxpbinary vsize=%u fsize=%u srcLink=%d "
				"gxpLink=%d loc=%d src=%02X%02X%02X%02X px=%02X%02X%02X%02X err=0x%04X %s",
				(unsigned)gxpVertexSize, (unsigned)gxpFragmentSize, (int)srcLinked,
				(int)gxpLinked, (int)gxpPos, srcPixel[0], srcPixel[1], srcPixel[2],
				srcPixel[3], gxpPixel[0], gxpPixel[1], gxpPixel[2], gxpPixel[3],
				(unsigned)gxpError, gxpPass ? "PASS" : "FAIL");
		}
		// Display lists: texture image uploads copy pixel data at compile time, and nested
		// glCallList calls are recorded as CallList (not inlined) with correct replay.
		{
			while (glGetError() != GL_NO_ERROR) {}
			GLuint fbo = 0u, colorTex = 0u, listTex = 0u;
			glGenFramebuffers(1, &fbo);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			static uint8_t texPixels[8u * 8u * 4u];
			for (uint32_t i = 0u; i < 8u * 8u; i++)
			{
				texPixels[i * 4u + 0u] = 0u;
				texPixels[i * 4u + 1u] = 255u;
				texPixels[i * 4u + 2u] = 0u;
				texPixels[i * 4u + 3u] = 255u;
			}
			glGenTextures(1, &listTex);
			glBindTexture(GL_TEXTURE_2D, listTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, texPixels);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_LIGHTING);
			glDisable(GL_FOG);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glMatrixMode(GL_PROJECTION);
			glPushMatrix();
			glLoadIdentity();
			glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
			glMatrixMode(GL_MODELVIEW);
			glPushMatrix();
			glLoadIdentity();
			glBindTexture(GL_TEXTURE_2D, 0);
			// Blend-equation / blend-func-separate state must be recorded and replayed.
			glBlendFunc(GL_ONE, GL_ZERO);
			glBlendEquation(GL_FUNC_ADD);
			const GLuint texList = glGenLists(1);
			glNewList(texList, GL_COMPILE);
			glBindTexture(GL_TEXTURE_2D, listTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, texPixels);
			glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ZERO);
			glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_SUBTRACT);
			glEnable(GL_TEXTURE_2D);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glBegin(GL_QUADS);
			glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f, -1.0f);
			glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, -1.0f);
			glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, 1.0f);
			glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f, 1.0f);
			glEnd();
			glDisable(GL_TEXTURE_2D);
			glEndList();
			// Mutate the caller's image after compile: the list must keep the green copy.
			for (uint32_t i = 0u; i < 8u * 8u; i++)
			{
				texPixels[i * 4u + 0u] = 255u;
				texPixels[i * 4u + 1u] = 0u;
				texPixels[i * 4u + 2u] = 0u;
			}
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			glCallList(texList);
			GLint listBlendState[6] = { 0, 0, 0, 0, 0, 0 };
			glGetIntegerv(GL_BLEND_SRC_RGB, &listBlendState[0]);
			glGetIntegerv(GL_BLEND_DST_RGB, &listBlendState[1]);
			glGetIntegerv(GL_BLEND_SRC_ALPHA, &listBlendState[2]);
			glGetIntegerv(GL_BLEND_DST_ALPHA, &listBlendState[3]);
			glGetIntegerv(GL_BLEND_EQUATION_RGB, &listBlendState[4]);
			glGetIntegerv(GL_BLEND_EQUATION_ALPHA, &listBlendState[5]);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			static uint8_t listPixels[32u * 32u * 4u];
			memset(listPixels, 0, sizeof(listPixels));
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, listPixels);
			const uint32_t texCentre = ((uint32_t)listPixels[0] << 24u) |
				((uint32_t)listPixels[1] << 16u) | ((uint32_t)listPixels[2] << 8u) |
				listPixels[3];
			// Nested lists: listA draws blue; listB only calls listA.
			const GLuint listA = glGenLists(1);
			const GLuint listB = glGenLists(1);
			glNewList(listA, GL_COMPILE);
			glColor4f(0.0f, 0.0f, 1.0f, 1.0f);
			glBegin(GL_QUADS);
			glVertex2f(-1.0f, -1.0f);
			glVertex2f(1.0f, -1.0f);
			glVertex2f(1.0f, 1.0f);
			glVertex2f(-1.0f, 1.0f);
			glEnd();
			glEndList();
			glNewList(listB, GL_COMPILE);
			glCallList(listA);
			glEndList();
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glClear(GL_COLOR_BUFFER_BIT);
			glCallList(listB);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			memset(listPixels, 0, sizeof(listPixels));
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, listPixels);
			const uint32_t nestedCentre = ((uint32_t)listPixels[0] << 24u) |
				((uint32_t)listPixels[1] << 16u) | ((uint32_t)listPixels[2] << 8u) |
				listPixels[3];
			const GLenum listError = glGetError();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glMatrixMode(GL_PROJECTION);
			glPopMatrix();
			glMatrixMode(GL_MODELVIEW);
			glPopMatrix();
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteLists(texList, 1);
			glDeleteLists(listA, 1);
			glDeleteLists(listB, 1);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			glDeleteTextures(1, &listTex);
			const bool blendReplayPass = listBlendState[0] == GL_SRC_ALPHA &&
				listBlendState[1] == GL_ONE_MINUS_SRC_ALPHA &&
				listBlendState[2] == GL_ONE && listBlendState[3] == GL_ZERO &&
				listBlendState[4] == GL_FUNC_ADD &&
				listBlendState[5] == GL_FUNC_SUBTRACT;
			const bool texListPass = listError == GL_NO_ERROR &&
				texCentre == 0x00FF00FFu && nestedCentre == 0x0000FFFFu &&
				blendReplayPass;
			getLog().info("gl2_test: EXTTEST listtexture tex=%08X nested=%08X "
				"blend=%08X/%08X/%08X/%08X/%08X/%08X err=0x%04X %s",
				(unsigned)texCentre, (unsigned)nestedCentre,
				(unsigned)listBlendState[0], (unsigned)listBlendState[1],
				(unsigned)listBlendState[2], (unsigned)listBlendState[3],
				(unsigned)listBlendState[4], (unsigned)listBlendState[5],
				(unsigned)listError, texListPass ? "PASS" : "FAIL");
		}
		// Compressed cube maps: ETC1 cube faces decode through the CPU fallback onto the
		// cube path; +X face is red and sampled with textureCube.
		{
			while (glGetError() != GL_NO_ERROR) {}
			static const uint8_t kEtc1Blocks[4][8] = {
				{ 0xFFu, 0x00u, 0x00u, 0x00u, 0x7Fu, 0xFFu, 0x80u, 0x00u }, // red
				{ 0x00u, 0xFFu, 0x00u, 0x00u, 0x7Fu, 0xFFu, 0x80u, 0x00u }, // green
				{ 0x00u, 0x00u, 0xFFu, 0x00u, 0x7Fu, 0xFFu, 0x80u, 0x00u }, // blue
				{ 0xFFu, 0xFFu, 0xFFu, 0x00u, 0x7Fu, 0xFFu, 0x80u, 0x00u }  // white
			};
			uint8_t faceData[32];
			GLuint cubeTex = 0u;
			glGenTextures(1, &cubeTex);
			glBindTexture(GL_TEXTURE_CUBE_MAP, cubeTex);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			for (uint32_t face = 0u; face < 6u; face++)
			{
				for (uint32_t block = 0u; block < 4u; block++)
				{
					memcpy(faceData + block * 8u, kEtc1Blocks[face < 4u ? face : 0u], 8u);
				}
				glCompressedTexImage2D((GLenum)(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face), 0,
					0x8D64u, 8, 8, 0, 32, faceData);
			}
			const GLenum cubeUploadError = glGetError();
			static const char *const kCubeVs =
				"attribute vec2 aPosition;\n"
				"attribute vec4 aDir;\n"
				"varying vec3 vDir;\n"
				"void main() { gl_Position = vec4(aPosition, 0.0, 1.0); vDir = aDir.xyz; }\n";
			static const char *const kCubeFs =
				"precision mediump float;\n"
				"uniform samplerCube uCube;\n"
				"varying vec3 vDir;\n"
				"void main() { gl_FragColor = textureCube(uCube, vDir); }\n";
			GLuint vs = glCreateShader(GL_VERTEX_SHADER);
			GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
			glShaderSource(vs, 1, &kCubeVs, 0);
			glShaderSource(fs, 1, &kCubeFs, 0);
			glCompileShader(vs);
			glCompileShader(fs);
			GLuint program = glCreateProgram();
			glAttachShader(program, vs);
			glAttachShader(program, fs);
			glLinkProgram(program);
			GLint linked = 0;
			glGetProgramiv(program, GL_LINK_STATUS, &linked);
			const GLint posLoc = glGetAttribLocation(program, "aPosition");
			const GLint dirLoc = glGetAttribLocation(program, "aDir");
			const GLint cubeLoc = glGetUniformLocation(program, "uCube");
			static const GLfloat cubeQuad[24] = {
				-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 0.0f,
				1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 0.0f,
				1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f,
				-1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f
			};
			GLuint vbo = 0u, fbo = 0u, colorTex = 0u;
			glGenBuffers(1, &vbo);
			glBindBuffer(GL_ARRAY_BUFFER, vbo);
			glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(cubeQuad), cubeQuad,
				GL_STATIC_DRAW);
			glGenFramebuffers(1, &fbo);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			if (linked != 0 && posLoc >= 0 && dirLoc >= 0)
			{
				glUseProgram(program);
				if (cubeLoc >= 0) { glUniform1i(cubeLoc, 0); }
				glActiveTexture(GL_TEXTURE0);
				// The FBO colour texture is still bound to the 2D target; unbind it so the
				// cube sampler resolves the cube texture on unit 0 (sgxl prefers 2D when both
				// targets have a non-zero binding).
				glBindTexture(GL_TEXTURE_2D, 0);
				glBindTexture(GL_TEXTURE_CUBE_MAP, cubeTex);
				for (GLuint a = 0u; a < 8u; a++) { glDisableVertexAttribArray(a); }
				glEnableVertexAttribArray((GLuint)posLoc);
				glVertexAttribPointer((GLuint)posLoc, 2, GL_FLOAT, GL_FALSE, 24,
					(const void *)0);
				glEnableVertexAttribArray((GLuint)dirLoc);
				glVertexAttribPointer((GLuint)dirLoc, 4, GL_FLOAT, GL_FALSE, 24,
					(const void *)8);
				glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
				glDisableVertexAttribArray((GLuint)posLoc);
				glDisableVertexAttribArray((GLuint)dirLoc);
				glUseProgram(0);
			}
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			uint8_t pixel[4] = { 0u, 0u, 0u, 0u };
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
			const GLenum cubeError = glGetError();
			// Native DXT1 compressed cube: solid-colour faces (+X red) exercise the backend
			// compressed cube layout (block-grid swizzle + per-face compressed mip chain).
			GLuint dxtTex = 0u;
			glGenTextures(1, &dxtTex);
			glBindTexture(GL_TEXTURE_CUBE_MAP, dxtTex);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			static const uint16_t kDxtColours[4] = { 0xF800u, 0x07E0u, 0x001Fu, 0xFFFFu };
			for (uint32_t face = 0u; face < 6u; face++)
			{
				const uint16_t colour = kDxtColours[face < 4u ? face : 0u];
				for (uint32_t block = 0u; block < 4u; block++)
				{
					uint8_t *out = faceData + block * 8u;
					out[0] = (uint8_t)(colour & 0xFFu);
					out[1] = (uint8_t)(colour >> 8u);
					out[2] = out[0];
					out[3] = out[1];
					out[4] = 0u; out[5] = 0u; out[6] = 0u; out[7] = 0u;
				}
				glCompressedTexImage2D((GLenum)(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face), 0,
					0x83F0u, 8, 8, 0, 32, faceData);
			}
			const GLenum dxtUploadError = glGetError();
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			if (linked != 0 && posLoc >= 0 && dirLoc >= 0)
			{
				glUseProgram(program);
				if (cubeLoc >= 0) { glUniform1i(cubeLoc, 0); }
				glActiveTexture(GL_TEXTURE0);
				glBindTexture(GL_TEXTURE_2D, 0);
				glBindTexture(GL_TEXTURE_CUBE_MAP, dxtTex);
				for (GLuint a = 0u; a < 8u; a++) { glDisableVertexAttribArray(a); }
				glEnableVertexAttribArray((GLuint)posLoc);
				glVertexAttribPointer((GLuint)posLoc, 2, GL_FLOAT, GL_FALSE, 24,
					(const void *)0);
				glEnableVertexAttribArray((GLuint)dirLoc);
				glVertexAttribPointer((GLuint)dirLoc, 4, GL_FLOAT, GL_FALSE, 24,
					(const void *)8);
				glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
				glDisableVertexAttribArray((GLuint)posLoc);
				glDisableVertexAttribArray((GLuint)dirLoc);
				glUseProgram(0);
			}
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			uint8_t dxtPixel[4] = { 0u, 0u, 0u, 0u };
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, dxtPixel);
			const GLenum dxtError = glGetError();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			// Native DXT5 (16-byte blocks), RGTC1 and PVRTC4 cubes: same compressed-cube path
			// with a different block size / hardware format.
			GLuint dxt5Tex = 0u, rgtcTex = 0u, pvrtcTex = 0u;
			auto drawCompressedCube = [&](GLuint cubeTexture, uint8_t outPixel[4]) -> GLenum
			{
				glBindFramebuffer(GL_FRAMEBUFFER, fbo);
				glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT);
				if (linked != 0 && posLoc >= 0 && dirLoc >= 0)
				{
					glUseProgram(program);
					if (cubeLoc >= 0) { glUniform1i(cubeLoc, 0); }
					glActiveTexture(GL_TEXTURE0);
					// Sampler-cube unit selection: also bind a 2D red texture on the same
					// unit; the cube sampler must still select the cube binding, not the 2D one.
					static GLuint canary2d = 0u;
					if (canary2d == 0u)
					{
						uint8_t redTexels[4u * 4u * 4u];
						for (uint32_t i = 0u; i < sizeof(redTexels); i += 4u)
						{
							redTexels[i + 0u] = 255u; redTexels[i + 1u] = 0u;
							redTexels[i + 2u] = 0u; redTexels[i + 3u] = 255u;
						}
						glGenTextures(1, &canary2d);
						glBindTexture(GL_TEXTURE_2D, canary2d);
						glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
							GL_UNSIGNED_BYTE, redTexels);
						glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
						glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
						glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
						glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
					}
					glBindTexture(GL_TEXTURE_2D, canary2d);
					glBindTexture(GL_TEXTURE_CUBE_MAP, cubeTexture);
					for (GLuint a = 0u; a < 8u; a++) { glDisableVertexAttribArray(a); }
					glEnableVertexAttribArray((GLuint)posLoc);
					glVertexAttribPointer((GLuint)posLoc, 2, GL_FLOAT, GL_FALSE, 24,
						(const void *)0);
					glEnableVertexAttribArray((GLuint)dirLoc);
					glVertexAttribPointer((GLuint)dirLoc, 4, GL_FLOAT, GL_FALSE, 24,
						(const void *)8);
					glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
					glDisableVertexAttribArray((GLuint)posLoc);
					glDisableVertexAttribArray((GLuint)dirLoc);
					glUseProgram(0);
				}
				sgxlDebugFlushFrame();
				sgxlDebugWaitIdle();
				glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
				glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, outPixel);
				const GLenum sampleError = glGetError();
				glBindFramebuffer(GL_FRAMEBUFFER, 0);
				return sampleError;
			};
			static uint8_t faceData64[64];
			glGenTextures(1, &dxt5Tex);
			glBindTexture(GL_TEXTURE_CUBE_MAP, dxt5Tex);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			for (uint32_t face = 0u; face < 6u; face++)
			{
				const uint16_t colour = kDxtColours[face < 4u ? face : 0u];
				for (uint32_t block = 0u; block < 4u; block++)
				{
					uint8_t *out = faceData64 + block * 16u;
					out[0] = 0xFFu; out[1] = 0x00u;
					out[2] = 0u; out[3] = 0u; out[4] = 0u; out[5] = 0u;
					out[6] = 0u; out[7] = 0u;
					out[8] = (uint8_t)(colour & 0xFFu);
					out[9] = (uint8_t)(colour >> 8u);
					out[10] = out[8];
					out[11] = out[9];
					out[12] = 0u; out[13] = 0u; out[14] = 0u; out[15] = 0u;
				}
				glCompressedTexImage2D((GLenum)(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face), 0,
					0x83F3u, 8, 8, 0, 64, faceData64);
			}
			const GLenum dxt5UploadError = glGetError();
			uint8_t dxt5Pixel[4] = { 0u, 0u, 0u, 0u };
			const GLenum dxt5Error = drawCompressedCube(dxt5Tex, dxt5Pixel);
			static const uint8_t kRgtcRedBlock[8] = { 0xFFu, 0x00u, 0u, 0u, 0u, 0u, 0u,
				0u };
			glGenTextures(1, &rgtcTex);
			glBindTexture(GL_TEXTURE_CUBE_MAP, rgtcTex);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			for (uint32_t face = 0u; face < 6u; face++)
			{
				for (uint32_t block = 0u; block < 4u; block++)
				{
					memcpy(faceData + block * 8u, kRgtcRedBlock, 8u);
				}
				glCompressedTexImage2D((GLenum)(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face), 0,
					GL_COMPRESSED_RED_RGTC1, 8, 8, 0, 32, faceData);
			}
			const GLenum rgtcUploadError = glGetError();
			uint8_t rgtcPixel[4] = { 0u, 0u, 0u, 0u };
			const GLenum rgtcError = drawCompressedCube(rgtcTex, rgtcPixel);
			glGenTextures(1, &pvrtcTex);
			glBindTexture(GL_TEXTURE_CUBE_MAP, pvrtcTex);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			for (uint32_t face = 0u; face < 6u; face++)
			{
				memset(faceData, 0xFF, 32u);
				glCompressedTexImage2D((GLenum)(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face), 0,
					GL_COMPRESSED_RGBA_PVRTC_4BPPV1_IMG, 8, 8, 0, 32, faceData);
			}
			const GLenum pvrtcUploadError = glGetError();
			uint8_t pvrtcPixel[4] = { 0u, 0u, 0u, 0u };
			const GLenum pvrtcError = drawCompressedCube(pvrtcTex, pvrtcPixel);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindTexture(GL_TEXTURE_CUBE_MAP, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glActiveTexture(GL_TEXTURE0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			glDeleteTextures(1, &cubeTex);
			glDeleteTextures(1, &dxtTex);
			glDeleteTextures(1, &dxt5Tex);
			glDeleteTextures(1, &rgtcTex);
			glDeleteTextures(1, &pvrtcTex);
			glDeleteBuffers(1, &vbo);
			glDeleteProgram(program);
			glDeleteShader(vs);
			glDeleteShader(fs);
			const bool cubePass = cubeUploadError == GL_NO_ERROR &&
				cubeError == GL_NO_ERROR && dxtUploadError == GL_NO_ERROR &&
				dxtError == GL_NO_ERROR && dxt5UploadError == GL_NO_ERROR &&
				dxt5Error == GL_NO_ERROR && rgtcUploadError == GL_NO_ERROR &&
				rgtcError == GL_NO_ERROR && pvrtcUploadError == GL_NO_ERROR &&
				pvrtcError == GL_NO_ERROR && linked != 0 && pixel[0] >= 247u &&
				pixel[1] <= 8u && pixel[2] <= 8u && pixel[3] >= 247u &&
				dxtPixel[0] >= 247u && dxtPixel[1] <= 8u && dxtPixel[2] <= 8u &&
				dxtPixel[3] >= 247u && dxt5Pixel[0] >= 247u && dxt5Pixel[1] <= 8u &&
				dxt5Pixel[2] <= 8u && dxt5Pixel[3] >= 247u && rgtcPixel[0] >= 247u &&
				pvrtcPixel[0] >= 247u && pvrtcPixel[1] >= 247u &&
				pvrtcPixel[2] >= 247u && pvrtcPixel[3] >= 247u;
			getLog().info("gl2_test: EXTTEST cubeeetc1 upload=0x%04X link=%d loc=%d/%d/%d "
				"px=%02X%02X%02X%02X dxterr=0x%04X dxterr2=0x%04X dxtpx=%02X%02X%02X%02X "
				"dxt5err=0x%04X/0x%04X dxt5px=%02X%02X%02X%02X "
				"rgtcerr=0x%04X/0x%04X rgtcpx=%02X%02X%02X%02X "
				"pvrtcerr=0x%04X/0x%04X pvrtcpx=%02X%02X%02X%02X err=0x%04X %s",
				(unsigned)cubeUploadError, (int)linked, (int)posLoc, (int)dirLoc,
				(int)cubeLoc, pixel[0], pixel[1], pixel[2], pixel[3],
				(unsigned)dxtUploadError, (unsigned)dxtError, dxtPixel[0], dxtPixel[1],
				dxtPixel[2], dxtPixel[3], (unsigned)dxt5UploadError, (unsigned)dxt5Error,
				dxt5Pixel[0], dxt5Pixel[1], dxt5Pixel[2], dxt5Pixel[3],
				(unsigned)rgtcUploadError, (unsigned)rgtcError, rgtcPixel[0],
				rgtcPixel[1], rgtcPixel[2], rgtcPixel[3], (unsigned)pvrtcUploadError,
				(unsigned)pvrtcError, pvrtcPixel[0], pvrtcPixel[1], pvrtcPixel[2],
				pvrtcPixel[3], (unsigned)cubeError, cubePass ? "PASS" : "FAIL");
		}
		// GL2 display lists: program, uniform, VBO/EBO bindings, vertex attrib pointers
		// and framebuffer binding are recorded and replayed by glCallList.
		{
			while (glGetError() != GL_NO_ERROR) {}
			static const char *const kListGl2Vs =
				"attribute vec2 aPos;\n"
				"attribute vec2 aTex;\n"
				"varying vec2 vTex;\n"
				"void main() { vTex = aTex; gl_Position = vec4(aPos, 0.0, 1.0); }\n";
			static const char *const kListGl2Fs =
				"precision mediump float;\n"
				"uniform vec4 uColor;\n"
				"varying vec2 vTex;\n"
				"void main() { gl_FragColor = uColor + vTex.x * 0.0; }\n";
			GLuint vs = glCreateShader(GL_VERTEX_SHADER);
			GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
			glShaderSource(vs, 1, &kListGl2Vs, 0);
			glShaderSource(fs, 1, &kListGl2Fs, 0);
			glCompileShader(vs);
			glCompileShader(fs);
			GLuint program = glCreateProgram();
			glAttachShader(program, vs);
			glAttachShader(program, fs);
			glLinkProgram(program);
			GLint linked = 0;
			glGetProgramiv(program, GL_LINK_STATUS, &linked);
			const GLint posLoc = glGetAttribLocation(program, "aPos");
			const GLint texLoc = glGetAttribLocation(program, "aTex");
			const GLint colorLoc = glGetUniformLocation(program, "uColor");
			static const GLfloat listGl2Verts[16] = {
				-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,
				1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1.0f
			};
			static const GLushort listGl2Indices[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
			GLuint vbo = 0u, ibo = 0u, fbo = 0u, colorTex = 0u;
			glGenBuffers(1, &vbo);
			glBindBuffer(GL_ARRAY_BUFFER, vbo);
			glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(listGl2Verts), listGl2Verts,
				GL_STATIC_DRAW);
			glGenBuffers(1, &ibo);
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
			glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizei)sizeof(listGl2Indices),
				listGl2Indices, GL_STATIC_DRAW);
			glGenFramebuffers(1, &fbo);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			// Reset the live GL2 state before compiling: the list itself must establish it.
			glUseProgram(0);
			for (GLuint a = 0u; a < 8u; a++) { glDisableVertexAttribArray(a); }
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			const GLuint list = glGenLists(1);
			glNewList(list, GL_COMPILE);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glViewport(0, 0, 32, 32);
			glUseProgram(program);
			glBindBuffer(GL_ARRAY_BUFFER, vbo);
			glEnableVertexAttribArray((GLuint)posLoc);
			glVertexAttribPointer((GLuint)posLoc, 2, GL_FLOAT, GL_FALSE, 16,
				(const void *)0);
			glEnableVertexAttribArray((GLuint)texLoc);
			glVertexAttribPointer((GLuint)texLoc, 2, GL_FLOAT, GL_FALSE, 16,
				(const void *)8);
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
			glUniform4f(colorLoc, 0.0f, 1.0f, 0.0f, 1.0f);
			glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
			glEndList();
			GLint compileProgramQ = 0;
			glGetIntegerv(GL_CURRENT_PROGRAM, &compileProgramQ);
			GLint compileFboQ = 0;
			glGetIntegerv(GL_FRAMEBUFFER_BINDING, &compileFboQ);
			const bool compileUntouched = compileProgramQ == 0 && compileFboQ == 0;
			// Prepare the FBO with a black clear, then replay the list.
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glCallList(list);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			uint8_t pixel[4] = { 0u, 0u, 0u, 0u };
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
			GLint postProgramQ = 0;
			glGetIntegerv(GL_CURRENT_PROGRAM, &postProgramQ);
			GLint postFboQ = 0;
			glGetIntegerv(GL_FRAMEBUFFER_BINDING, &postFboQ);
			const GLenum listError = glGetError();
			glUseProgram(0);
			for (GLuint a = 0u; a < 8u; a++) { glDisableVertexAttribArray(a); }
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteLists(list, 1);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			glDeleteBuffers(1, &vbo);
			glDeleteBuffers(1, &ibo);
			glDeleteProgram(program);
			glDeleteShader(vs);
			glDeleteShader(fs);
			const bool listGl2Pass = linked != 0 && posLoc >= 0 && texLoc >= 0 &&
				colorLoc >= 0 && compileUntouched && listError == GL_NO_ERROR &&
				postProgramQ == (GLint)program && pixel[0] <= 8u && pixel[1] >= 247u &&
				pixel[2] <= 8u && pixel[3] >= 247u;
			getLog().info("gl2_test: EXTTEST listgl2 link=%d loc=%d/%d/%d compile=%d/%d "
				"postprog=%d postfbo=%d px=%02X%02X%02X%02X err=0x%04X %s", (int)linked,
				(int)posLoc, (int)texLoc, (int)colorLoc, (int)compileProgramQ,
				(int)compileFboQ, (int)postProgramQ, (int)postFboQ, pixel[0], pixel[1],
				pixel[2], pixel[3], (unsigned)listError, listGl2Pass ? "PASS" : "FAIL");
		}
		// vglSetupTexture zero-copy GXM descriptor: a LINEAR U8U8U8U8_RGBA descriptor
		// wraps caller memory; the GPU samples it directly, so mutating the memory changes the
		// next draw without any GL upload or vglSetupTexture call.
		{
			while (glGetError() != GL_NO_ERROR) {}
			// Page-aligned user memory mapped to the GPU via sgxlMapMemoryToGpu (the
			// vglSetupTexture path requires GPU-visible caller memory; vglMalloc here is the
			// internal CPU heap, not a GPU mapping).
			const SceUID setupMemUid = sceKernelAllocMemBlock("sgxl_setupzero",
				SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, 4096, 0);
			void *setupMemBase = 0;
			uint32_t setupMemGpu = 0u;
			bool setupMemMapped = false;
			if (setupMemUid >= 0 &&
				sceKernelGetMemBlockBase(setupMemUid, &setupMemBase) >= 0 &&
				setupMemBase != 0)
			{
				setupMemMapped = sgxlMapMemoryToGpu(setupMemBase, 4096u, &setupMemGpu) != 0;
			}
			uint8_t *texMemory = (uint8_t *)setupMemBase;
			if (texMemory != 0)
			{
				for (uint32_t i = 0u; i < 8u * 8u; i++)
				{
					texMemory[i * 4u + 0u] = 0u;
					texMemory[i * 4u + 1u] = 255u;
					texMemory[i * 4u + 2u] = 0u;
					texMemory[i * 4u + 3u] = 255u;
				}
			}
			static const char *const kSetupVs =
				"attribute vec2 aPos;\n"
				"attribute vec2 aTex;\n"
				"varying vec2 vTex;\n"
				"void main() { vTex = aTex; gl_Position = vec4(aPos, 0.0, 1.0); }\n";
			static const char *const kSetupFs =
				"precision mediump float;\n"
				"uniform sampler2D uTex;\n"
				"varying vec2 vTex;\n"
				"void main() { gl_FragColor = texture2D(uTex, vTex); }\n";
			GLuint vs = glCreateShader(GL_VERTEX_SHADER);
			GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
			glShaderSource(vs, 1, &kSetupVs, 0);
			glShaderSource(fs, 1, &kSetupFs, 0);
			glCompileShader(vs);
			glCompileShader(fs);
			GLuint program = glCreateProgram();
			glAttachShader(program, vs);
			glAttachShader(program, fs);
			glLinkProgram(program);
			GLint linked = 0;
			glGetProgramiv(program, GL_LINK_STATUS, &linked);
			const GLint posLoc = glGetAttribLocation(program, "aPos");
			const GLint texLoc = glGetAttribLocation(program, "aTex");
			const GLint samplerLoc = glGetUniformLocation(program, "uTex");
			static const GLfloat setupVerts[16] = {
				-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,
				1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1.0f
			};
			GLuint vbo = 0u, tex = 0u, fbo = 0u, colorTex = 0u;
			glGenBuffers(1, &vbo);
			glBindBuffer(GL_ARRAY_BUFFER, vbo);
			glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(setupVerts), setupVerts,
				GL_STATIC_DRAW);
			glGenTextures(1, &colorTex);
			glBindTexture(GL_TEXTURE_2D, colorTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 32, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glGenFramebuffers(1, &fbo);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				GL_TEXTURE_2D, colorTex, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glGenTextures(1, &tex);
			glBindTexture(GL_TEXTURE_2D, tex);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			// GXM U8U8U8U8_ABGR (0x0C000000: hardware A8B8G8R8, memory R,G,B,A), LINEAR
			// descriptor type (0x60000000).
			vglSetupTexture(GL_TEXTURE_2D, texMemory, (SceGxmTextureFormat)0x0C000000u,
				(SceGxmTextureType)0x60000000u, 8, 8, 1);
			const GLenum setupError = glGetError();
			GLint savedViewport[4] = { 0, 0, 0, 0 };
			GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			glGetIntegerv(GL_VIEWPORT, savedViewport);
			glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
			glViewport(0, 0, 32, 32);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_STENCIL_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glClear(GL_COLOR_BUFFER_BIT);
			if (linked != 0 && posLoc >= 0 && texLoc >= 0)
			{
				glUseProgram(program);
				if (samplerLoc >= 0) { glUniform1i(samplerLoc, 0); }
				glActiveTexture(GL_TEXTURE0);
				glBindTexture(GL_TEXTURE_2D, tex);
				for (GLuint a = 0u; a < 8u; a++) { glDisableVertexAttribArray(a); }
				glEnableVertexAttribArray((GLuint)posLoc);
				glVertexAttribPointer((GLuint)posLoc, 2, GL_FLOAT, GL_FALSE, 16,
					(const void *)0);
				glEnableVertexAttribArray((GLuint)texLoc);
				glVertexAttribPointer((GLuint)texLoc, 2, GL_FLOAT, GL_FALSE, 16,
					(const void *)8);
				glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
				glDisableVertexAttribArray((GLuint)posLoc);
				glDisableVertexAttribArray((GLuint)texLoc);
				glUseProgram(0);
			}
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			uint8_t firstPixel[4] = { 0u, 0u, 0u, 0u };
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, firstPixel);
			// No GL upload: mutate the caller's memory and draw again. The GPU descriptor still
			// points at texMemory, so the second read must observe red.
			for (uint32_t i = 0u; i < 8u * 8u; i++)
			{
				texMemory[i * 4u + 0u] = 255u;
				texMemory[i * 4u + 1u] = 0u;
				texMemory[i * 4u + 2u] = 0u;
			}
			glBindFramebuffer(GL_FRAMEBUFFER, fbo);
			glClear(GL_COLOR_BUFFER_BIT);
			if (linked != 0 && posLoc >= 0 && texLoc >= 0)
			{
				glUseProgram(program);
				if (samplerLoc >= 0) { glUniform1i(samplerLoc, 0); }
				glActiveTexture(GL_TEXTURE0);
				glBindTexture(GL_TEXTURE_2D, tex);
				for (GLuint a = 0u; a < 8u; a++) { glDisableVertexAttribArray(a); }
				glEnableVertexAttribArray((GLuint)posLoc);
				glVertexAttribPointer((GLuint)posLoc, 2, GL_FLOAT, GL_FALSE, 16,
					(const void *)0);
				glEnableVertexAttribArray((GLuint)texLoc);
				glVertexAttribPointer((GLuint)texLoc, 2, GL_FLOAT, GL_FALSE, 16,
					(const void *)8);
				glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
				glDisableVertexAttribArray((GLuint)posLoc);
				glDisableVertexAttribArray((GLuint)texLoc);
				glUseProgram(0);
			}
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			uint8_t secondPixel[4] = { 0u, 0u, 0u, 0u };
			glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
			glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, secondPixel);
			const GLenum setupDrawError = glGetError();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindTexture(GL_TEXTURE_2D, 0);
			glActiveTexture(GL_TEXTURE0);
			glViewport(savedViewport[0], savedViewport[1], savedViewport[2],
				savedViewport[3]);
			glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
			glDeleteFramebuffers(1, &fbo);
			glDeleteTextures(1, &colorTex);
			glDeleteTextures(1, &tex);
			glDeleteBuffers(1, &vbo);
			glDeleteProgram(program);
			glDeleteShader(vs);
			glDeleteShader(fs);
			if (setupMemMapped)
			{
				sgxlUnmapMemoryFromGpu(setupMemBase);
			}
			if (setupMemUid >= 0)
			{
				sceKernelFreeMemBlock(setupMemUid);
			}
			const bool setupPass = setupMemMapped && texMemory != 0 && linked != 0 &&
				setupError == GL_NO_ERROR &&
				setupDrawError == GL_NO_ERROR && firstPixel[0] <= 8u &&
				firstPixel[1] >= 247u && firstPixel[2] <= 8u && firstPixel[3] >= 247u &&
				secondPixel[0] >= 247u && secondPixel[1] <= 8u &&
				secondPixel[2] <= 8u && secondPixel[3] >= 247u;
			getLog().info("gl2_test: EXTTEST setupzero link=%d loc=%d/%d/%d mapped=%d gpu=0x%08X "
				"err=0x%04X px1=%02X%02X%02X%02X px2=%02X%02X%02X%02X err2=0x%04X %s",
				(int)linked, (int)posLoc, (int)texLoc, (int)samplerLoc,
				setupMemMapped ? 1 : 0, (unsigned)setupMemGpu, (unsigned)setupError,
				firstPixel[0], firstPixel[1], firstPixel[2], firstPixel[3],
				secondPixel[0], secondPixel[1], secondPixel[2], secondPixel[3],
				(unsigned)setupDrawError, setupPass ? "PASS" : "FAIL");
		}
		// vgl* contract: the three texture overload/override hooks are
		// deliberately unsupported and must fail safely with GL_INVALID_OPERATION + a log;
		// the tuning no-ops must log only at verbose (debug) level and leave GL error clean.
		{
			while (glGetError() != GL_NO_ERROR) {}
			vglOverloadTexDataPointer(GL_TEXTURE_2D, (void *)0);
			const GLenum unsupportedDataError = glGetError();
			vglOverloadTexPaletteDataPointer(GL_TEXTURE_2D, (void *)0);
			const GLenum unsupportedPaletteError = glGetError();
			vglOverrideTexFormat(GL_TEXTURE_2D);
			const GLenum unsupportedFormatError = glGetError();
			// The no-op tuning hooks only log at verbose (debug) level; enable debug logging for
			// this brief call burst and restore the previous level afterwards.
			const int savedLogLevel = sgxlGetLogLevel();
			sgxlSetLogLevel(1);
			vglSetCircularPoolSize(4096u);
			vglSetFragmentBufferSize(4096u);
			vglSetFramebufferStoreLoadMode(0u, GL_TRUE, GL_TRUE);
			vglSetParamBufferSize(4096u);
			vglSetShaderAssociationPath("vgl_noop_test");
			vglSetTextureCacheFrequency(1u);
			vglSetUSSEBufferSize(4096u);
			vglSetVDMBufferSize(4096u);
			vglSetVertexAttribPoolSize(4096u, 4096u);
			vglSetVertexBufferSize(4096u);
			vglSetupGarbageCollector(0, 0);
			vglSetupRenderTargetScenesNum(1u, 1u);
			vglSetupScratchMemory(GL_TRUE, GL_TRUE);
			vglSetupShaderPatcher(4096u, 4096u, 4096u);
			vglUseCachedMem(GL_TRUE);
			vglUseExtraMem(GL_TRUE);
			vglUseVramForUSSE(GL_TRUE);
			vglPhycontMemLazyInit(4096u);
			sgxlSetLogLevel(savedLogLevel);
			const GLenum noopError = glGetError();
			const bool unsupportedPass =
				unsupportedDataError == GL_INVALID_OPERATION &&
				unsupportedPaletteError == GL_INVALID_OPERATION &&
				unsupportedFormatError == GL_INVALID_OPERATION && noopError == GL_NO_ERROR;
			getLog().info("gl2_test: EXTTEST vglunsupported overload=%04X/%04X/%04X noop=0x%04X "
				"count=18 %s", (unsigned)unsupportedDataError,
				(unsigned)unsupportedPaletteError, (unsigned)unsupportedFormatError,
				(unsigned)noopError, unsupportedPass ? "PASS" : "FAIL");
		}
		// GL_PHONG_WIN is accepted and reported as GL_PHONG_WIN, GL_SMOOTH as GL_SMOOTH;
		// GL_SHADE_MODEL never returns GL_FLAT.
		{
			while (glGetError() != GL_NO_ERROR) {}
			glShadeModel(GL_FLAT);
			GLint shadeAfterFlat = 0;
			glGetIntegerv(GL_SHADE_MODEL, &shadeAfterFlat);
			glShadeModel(GL_PHONG_WIN);
			GLint shadeAfterPhong = 0;
			glGetIntegerv(GL_SHADE_MODEL, &shadeAfterPhong);
			glShadeModel(GL_SMOOTH);
			GLint shadeAfterSmooth = 0;
			glGetIntegerv(GL_SHADE_MODEL, &shadeAfterSmooth);
			const GLenum shadeError = glGetError();
			const bool shadePass = shadeError == GL_NO_ERROR &&
				shadeAfterFlat == GL_SMOOTH && shadeAfterPhong == GL_PHONG_WIN &&
				shadeAfterSmooth == GL_SMOOTH;
			getLog().info("gl2_test: EXTTEST shademodel flat=0x%04X phong=0x%04X smooth=0x%04X "
				"err=0x%04X %s", (unsigned)shadeAfterFlat, (unsigned)shadeAfterPhong,
				(unsigned)shadeAfterSmooth, (unsigned)shadeError,
				shadePass ? "PASS" : "FAIL");
		}
		// VitaGL compatibility: the common-dialog (CDLG / VGL_MEM_BUDGET) memory type is
		// deliberately unsupported. The selector and parameters stay in the API for source
		// compatibility, but any use must fail loudly with a logged error.
		while (glGetError() != GL_NO_ERROR) {}
		void *cdlgAllocation = vglAlloc(16u, VGL_MEM_BUDGET);
		const uint32_t cdlgTotal = vglMemTotal(VGL_MEM_BUDGET);
		const int32_t cdlgError = sgxlGetLastError();
		const bool cdlgPass = cdlgAllocation == 0 && cdlgTotal == 0u &&
			cdlgError == SGXL_ERROR_UNSUPPORTED;
		getLog().info("gl2_test: EXTTEST cdlg alloc=%p total=%u err=%d %s", cdlgAllocation,
			(unsigned int)cdlgTotal, (int)cdlgError, cdlgPass ? "PASS" : "FAIL");
		// VitaGL splashscreen compatibility: the cave-buffer getter and both splash
		// configuration entry points log a warning and no-op safely; no error is recorded and
		// callbacks are never invoked so the game continues.
		const int32_t splashErrorBefore = sgxlGetLastError();
		size_t splashCaveSize = 1234u;
		void *splashCave = vglGetCaveBuffer(&splashCaveSize);
		vglSetCustomSplashscreenHashColor(1.0f, 0.5f, 0.25f, 1.0f);
		vglSetupCustomSplashscreen(splashTestCallback, splashTestCallback,
			splashTestCallback, GL_TRUE);
		const int32_t splashErrorAfter = sgxlGetLastError();
		const bool splashPass = splashCave == 0 && splashCaveSize == 0u &&
			splashErrorAfter == splashErrorBefore && g_splashCallbackCalls == 0u;
		getLog().info("gl2_test: EXTTEST splash cave=%p size=%u err=%d->%d callbacks=%u %s",
			splashCave, (unsigned int)splashCaveSize, (int)splashErrorBefore,
			(int)splashErrorAfter, (unsigned int)g_splashCallbackCalls,
			splashPass ? "PASS" : "FAIL");
		// VitaGL allocator compatibility: vglMallocUsableSize reports the requested size of a
		// vglAlloc/vglCalloc/vglForceAlloc/vglRealloc block (VitaGL pool contract).
		{
			void *mallocBlock = vglAlloc(1234u, VGL_MEM_RAM);
			const size_t mallocUsable = vglMallocUsableSize(mallocBlock);
			void *reallocBlock = vglRealloc(mallocBlock, 4096u);
			const size_t reallocUsable = vglMallocUsableSize(reallocBlock);
			void *callocBlock = vglCalloc(64u, 16u);
			const size_t callocUsable = vglMallocUsableSize(callocBlock);
			void *forceBlock = vglForceAlloc(777u, GL_TRUE);
			const size_t forceUsable = vglMallocUsableSize(forceBlock);
			const bool usablePass = mallocUsable == 1234u && reallocUsable == 4096u &&
				callocUsable == 1024u && forceUsable == 777u && reallocBlock != 0 &&
				callocBlock != 0 && forceBlock != 0;
			vglFree(reallocBlock);
			vglLazyFree(callocBlock);
			vglFree(forceBlock);
			getLog().info("gl2_test: EXTTEST mallocusable alloc=%u realloc=%u calloc=%u "
				"force=%u %s", (unsigned int)mallocUsable, (unsigned int)reallocUsable,
				(unsigned int)callocUsable, (unsigned int)forceUsable,
				usablePass ? "PASS" : "FAIL");
			// vglAllocFromScratch / vglForceAllocAligned: public compat allocators must also
			// use the process heap with the VglAllocHeader contract (vglFree-compatible and
			// vglMallocUsableSize-accurate); the aligned variant must honour its alignment.
			void *scratchBlock = vglAllocFromScratch(300u);
			const size_t scratchUsable = vglMallocUsableSize(scratchBlock);
			void *alignedBlock = vglForceAllocAligned(256u, 1000u, GL_TRUE);
			const size_t alignedUsable = vglMallocUsableSize(alignedBlock);
			const bool alignedOk = alignedBlock != 0 &&
				(((uintptr_t)alignedBlock) & 255u) == 0u;
			// vglMalloc is an internal-heap VglAllocHeader block too: vglFree and
			// vglMallocUsableSize must work on it like on every other vgl* allocation.
			void *plainBlock = vglMalloc(333u);
			const size_t plainUsable = vglMallocUsableSize(plainBlock);
			// vglMemalign uses the same VglAllocHeader contract as the other vgl* allocators.
			void *memalignBlock = vglMemalign(256u, 512u);
			const size_t memalignUsable = vglMallocUsableSize(memalignBlock);
			const bool memalignOk = memalignBlock != 0 && memalignUsable == 512u &&
				(((uintptr_t)memalignBlock) & 255u) == 0u;
			const bool scratchPass = scratchBlock != 0 && scratchUsable == 300u &&
				alignedBlock != 0 && alignedUsable == 1000u && alignedOk &&
				plainBlock != 0 && plainUsable == 333u && memalignOk;
			vglFree(scratchBlock);
			vglFree(alignedBlock);
			vglFree(plainBlock);
			vglFree(memalignBlock);
			getLog().info("gl2_test: EXTTEST scratchalloc scratch=%u aligned=%u align_ok=%d "
				"malloc=%u memalign=%u memalign_ok=%d %s", (unsigned int)scratchUsable,
				(unsigned int)alignedUsable, alignedOk ? 1 : 0,
				(unsigned int)plainUsable, (unsigned int)memalignUsable,
				memalignOk ? 1 : 0, scratchPass ? "PASS" : "FAIL");
		}
		// VitaGL texture-data accessors: create a paletted (P4) texture with an inline palette,
		// then verify vglGetTextureDataPointer/vglGetTexPaletteDataPointer expose the CPU
		// mappings and that the palette bytes match the uploaded table.
		{
			static uint8_t palettedUpload[64u + 32u];
			static const uint8_t kPaletteEntry0[4] = { 255u, 0u, 0u, 255u };
			static const uint8_t kPaletteEntry1[4] = { 0u, 255u, 0u, 255u };
			memset(palettedUpload, 0, sizeof(palettedUpload));
			memcpy(palettedUpload + 0, kPaletteEntry0, 4u);
			memcpy(palettedUpload + 4, kPaletteEntry1, 4u);
			const uint32_t paletteBytes = 64u;
			for (uint32_t i = 0u; i < 32u; i++)
			{
				palettedUpload[paletteBytes + i] = (i & 1u) != 0u ? 1u : 0u;
			}
			while (glGetError() != GL_NO_ERROR) {}
			GLuint palettedTexture = 0;
			glGenTextures(1, &palettedTexture);
			glBindTexture(GL_TEXTURE_2D, palettedTexture);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_PALETTE4_RGBA8_OES, 8, 8, 0,
				(GLsizei)sizeof(palettedUpload), palettedUpload);
			const GLenum paletteUploadError = glGetError();
			void *paletteData = vglGetTexPaletteDataPointer(GL_TEXTURE_2D);
			const uint8_t *paletteBytesPtr = (const uint8_t *)paletteData;
			const bool palettePass = paletteUploadError == GL_NO_ERROR &&
				paletteBytesPtr != 0 &&
				memcmp(paletteBytesPtr, kPaletteEntry0, 4u) == 0 &&
				memcmp(paletteBytesPtr + 4, kPaletteEntry1, 4u) == 0;
			glBindTexture(GL_TEXTURE_2D, 0);
			glDeleteTextures(1, &palettedTexture);
			getLog().info("gl2_test: EXTTEST texptr palette=%p err=0x%04X %s",
				paletteData, (unsigned int)paletteUploadError,
				palettePass ? "PASS" : "FAIL");
		}
		// GL_OES_vertex_half_float: draw a green triangle whose position/colour attributes are
		// 16-bit half floats and read the centre pixel back.
		static const char *const halfVertexSource =
			"attribute vec2 aPosition;\n"
			"attribute vec4 aColor;\n"
			"varying vec4 vColor;\n"
			"void main()\n"
			"{\n"
			"	vColor = aColor;\n"
			"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
			"}\n";
		static const char *const halfFragmentSource =
			"precision mediump float;\n"
			"varying vec4 vColor;\n"
			"void main()\n"
			"{\n"
			"	gl_FragColor = vColor;\n"
			"}\n";
		struct HalfVertex { uint16_t m_position[2]; uint16_t m_colour[4]; };
		static const HalfVertex kHalfTriangle[3] = {
			{ { 0xB000u, 0xB000u }, { 0x0000u, 0x3C00u, 0x0000u, 0x3C00u } }, // -0.5,-0.5
			{ { 0x3000u, 0xB000u }, { 0x0000u, 0x3C00u, 0x0000u, 0x3C00u } }, //  0.5,-0.5
			{ { 0x0000u, 0x3000u }, { 0x0000u, 0x3C00u, 0x0000u, 0x3C00u } }  //  0.0, 0.5
		};
		const GLuint halfVs = glCreateShader(GL_VERTEX_SHADER);
		const GLuint halfFs = glCreateShader(GL_FRAGMENT_SHADER);
		glShaderSource(halfVs, 1, &halfVertexSource, 0);
		glShaderSource(halfFs, 1, &halfFragmentSource, 0);
		glCompileShader(halfVs);
		glCompileShader(halfFs);
		const GLuint halfProgram = glCreateProgram();
		glAttachShader(halfProgram, halfVs);
		glAttachShader(halfProgram, halfFs);
		glBindAttribLocation(halfProgram, 0, "aPosition");
		glBindAttribLocation(halfProgram, 1, "aColor");
		glLinkProgram(halfProgram);
		GLint halfLinked = 0;
		glGetProgramiv(halfProgram, GL_LINK_STATUS, &halfLinked);
		GLuint halfVbo = 0;
		glGenBuffers(1, &halfVbo);
		glBindBuffer(GL_ARRAY_BUFFER, halfVbo);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)sizeof(kHalfTriangle), kHalfTriangle,
			GL_STATIC_DRAW);
		glUseProgram(halfProgram);
		glVertexAttribPointer(0, 2, 0x8D61u, GL_FALSE, (GLsizei)sizeof(HalfVertex),
			(const void *)0);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(1, 4, 0x8D61u, GL_FALSE, (GLsizei)sizeof(HalfVertex),
			(const void *)(uintptr_t)(2u * sizeof(uint16_t)));
		glEnableVertexAttribArray(1);
		glDrawArrays(GL_TRIANGLES, 0, 3);
		uint8_t halfPixel[4] = { 0u, 0u, 0u, 0u };
		glReadPixels(kg_displayWidth / 2, kg_displayHeight / 2, 1, 1, GL_RGBA,
			GL_UNSIGNED_BYTE, halfPixel);
		const GLenum halfError = glGetError();
		const bool halfAttribPass = halfLinked != 0 && halfError == GL_NO_ERROR &&
			halfPixel[1] > 200u && halfPixel[0] < 40u;
		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glUseProgram(0);
		glDeleteBuffers(1, &halfVbo);
		glDeleteProgram(halfProgram);
		glDeleteShader(halfVs);
		glDeleteShader(halfFs);
		getLog().info("gl2_test: EXTTEST halfattr linked=%d pixel=%02X%02X%02X%02X err=0x%04X %s",
			(int)halfLinked, (unsigned)halfPixel[0], (unsigned)halfPixel[1],
			(unsigned)halfPixel[2], (unsigned)halfPixel[3], (unsigned)halfError,
			halfAttribPass ? "PASS" : "FAIL");
		// vgl* legacy helpers: vglBindPackedAttribLocation assigns packed attributes in
		// binding order; vglBufferData stores the legacy data pointer for NULL vgl*Pointer calls.
		static const char *const packedVertexSource =
			"attribute vec2 aPos;\n"
			"attribute vec4 aCol;\n"
			"varying vec4 vCol;\n"
			"void main()\n"
			"{\n"
			"	vCol = aCol;\n"
			"	gl_Position = vec4(aPos, 0.0, 1.0);\n"
			"}\n";
		static const char *const packedFragmentSource =
			"precision mediump float;\n"
			"varying vec4 vCol;\n"
			"void main()\n"
			"{\n"
			"	gl_FragColor = vCol;\n"
			"}\n";
		const GLuint packedVs = glCreateShader(GL_VERTEX_SHADER);
		const GLuint packedFs = glCreateShader(GL_FRAGMENT_SHADER);
		glShaderSource(packedVs, 1, &packedVertexSource, 0);
		glShaderSource(packedFs, 1, &packedFragmentSource, 0);
		glCompileShader(packedVs);
		glCompileShader(packedFs);
		const GLuint packedProgram = glCreateProgram();
		glAttachShader(packedProgram, packedVs);
		glAttachShader(packedProgram, packedFs);
		const GLint packedBind0 = vglBindPackedAttribLocation(packedProgram, "aPos", 2,
			GL_FLOAT, 0, 24);
		const GLint packedBind1 = vglBindPackedAttribLocation(packedProgram, "aCol", 4,
			GL_FLOAT, 8, 24);
		glLinkProgram(packedProgram);
		GLint packedLinked = 0;
		glGetProgramiv(packedProgram, GL_LINK_STATUS, &packedLinked);
		const GLint packedPosLocation = glGetAttribLocation(packedProgram, "aPos");
		const GLint packedColLocation = glGetAttribLocation(packedProgram, "aCol");
		const GLenum packedAttrError = glGetError();
		glDeleteProgram(packedProgram);
		glDeleteShader(packedVs);
		glDeleteShader(packedFs);
		const bool packedAttrPass = packedBind0 != 0 && packedBind1 != 0 &&
			packedLinked != 0 && packedPosLocation == 0 && packedColLocation == 1 &&
			packedAttrError == GL_NO_ERROR;
		getLog().info("gl2_test: EXTTEST packedattr bind=%d/%d loc=%d/%d err=0x%04X %s",
			(int)packedBind0, (int)packedBind1, (int)packedPosLocation,
			(int)packedColLocation, (unsigned)packedAttrError,
			packedAttrPass ? "PASS" : "FAIL");
		static float legacyData[8] = { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f };
		while (glGetError() != GL_NO_ERROR) {}
		vglBufferData(GL_ARRAY_BUFFER, legacyData);
		vglBufferData(GL_ELEMENT_ARRAY_BUFFER, legacyData);
		const GLenum legacyError = glGetError();
		const bool legacyPass = legacyError == GL_NO_ERROR;
		getLog().info("gl2_test: EXTTEST bufferdata err=0x%04X %s",
			(unsigned)legacyError, legacyPass ? "PASS" : "FAIL");
		getLog().info("gl2_test: EXTTEST binary len=%d format=0x%04X linked=%d/%d err=0x%04X %s",
			(int)binaryLength, (unsigned int)binaryFormat, (int)binaryLinked,
			(int)binaryLinked2, (unsigned int)binaryError, binaryPass ? "PASS" : "FAIL");
		// 16 fragment texture units, 15 PDS sampled inputs + 1 constant-block sampler
		// (SceShaccCg's split for a 16-sampler shader). Alternating solid red/blue textures on
		// units 0..15 sum to clamped magenta.
		{
			while (glGetError() != GL_NO_ERROR) {}
			static const GLchar *sampler16VsSource =
				"attribute vec2 aPosition;\n"
				"varying vec2 vUV;\n"
				"void main()\n"
				"{\n"
				"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
				"	vUV = aPosition * 0.5 + 0.5;\n"
				"}\n";
			static const GLchar *sampler16FsSource =
				"precision mediump float;\n"
				"uniform sampler2D uS0; uniform sampler2D uS1; uniform sampler2D uS2;\n"
				"uniform sampler2D uS3; uniform sampler2D uS4; uniform sampler2D uS5;\n"
				"uniform sampler2D uS6; uniform sampler2D uS7; uniform sampler2D uS8;\n"
				"uniform sampler2D uS9; uniform sampler2D uS10; uniform sampler2D uS11;\n"
				"uniform sampler2D uS12; uniform sampler2D uS13; uniform sampler2D uS14;\n"
				"uniform sampler2D uS15; uniform float uBias;\n"
				"varying vec2 vUV;\n"
				"void main()\n"
				"{\n"
				"	vec4 c = texture2D(uS0, vUV) + texture2D(uS1, vUV) +\n"
				"		texture2D(uS2, vUV) + texture2D(uS3, vUV) +\n"
				"		texture2D(uS4, vUV) + texture2D(uS5, vUV) +\n"
				"		texture2D(uS6, vUV) + texture2D(uS7, vUV) +\n"
				"		texture2D(uS8, vUV) + texture2D(uS9, vUV) +\n"
				"		texture2D(uS10, vUV) + texture2D(uS11, vUV) +\n"
				"		texture2D(uS12, vUV) + texture2D(uS13, vUV) +\n"
				"		texture2D(uS14, vUV) + texture2D(uS15, vUV);\n"
				"	gl_FragColor = c + vec4(uBias);\n"
				"}\n";
			const GLuint s16Vs = glCreateShader(GL_VERTEX_SHADER);
			const GLuint s16Fs = glCreateShader(GL_FRAGMENT_SHADER);
			glShaderSource(s16Vs, 1, &sampler16VsSource, 0);
			glShaderSource(s16Fs, 1, &sampler16FsSource, 0);
			glCompileShader(s16Vs);
			glCompileShader(s16Fs);
			const GLuint s16Program = glCreateProgram();
			glAttachShader(s16Program, s16Vs);
			glAttachShader(s16Program, s16Fs);
			glLinkProgram(s16Program);
			GLint s16Linked = 0;
			glGetProgramiv(s16Program, GL_LINK_STATUS, &s16Linked);
			const GLint s16Pos = glGetAttribLocation(s16Program, "aPosition");
			GLuint s16Textures[16];
			glGenTextures(16, s16Textures);
			for (uint32_t u = 0; u < 16u; u++)
			{
				uint8_t solid[8u * 8u * 4u];
				for (uint32_t i = 0u; i < 8u * 8u; i++)
				{
					solid[i * 4u + 0u] = (u & 1u) == 0u ? 255u : 0u;
					solid[i * 4u + 1u] = 0u;
					solid[i * 4u + 2u] = (u & 1u) != 0u ? 255u : 0u;
					solid[i * 4u + 3u] = 255u;
				}
				glActiveTexture(GL_TEXTURE0 + u);
				glBindTexture(GL_TEXTURE_2D, s16Textures[u]);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, solid);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			glActiveTexture(GL_TEXTURE0);
			glUseProgram(s16Program);
			uint32_t s16SamplersSet = 0u;
			for (uint32_t u = 0; u < 16u; u++)
			{
				char uniformName[16];
				snprintf(uniformName, sizeof(uniformName), "uS%u", (unsigned)u);
				const GLint location = glGetUniformLocation(s16Program, uniformName);
				if (location >= 0)
				{
					glUniform1i(location, (GLint)u);
					s16SamplersSet++;
				}
			}
			const GLint biasLocation = glGetUniformLocation(s16Program, "uBias");
			if (biasLocation >= 0)
			{
				glUniform1f(biasLocation, 0.0f);
			}
			static const GLfloat s16Verts[6] = { -1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f };
			GLuint s16Vbo = 0u;
			glGenBuffers(1, &s16Vbo);
			glBindBuffer(GL_ARRAY_BUFFER, s16Vbo);
			glBufferData(GL_ARRAY_BUFFER, sizeof(s16Verts), s16Verts, GL_STATIC_DRAW);
			GLuint s16Fbo = 0u, s16Tex = 0u;
			glGenFramebuffers(1, &s16Fbo);
			glGenTextures(1, &s16Tex);
			glBindTexture(GL_TEXTURE_2D, s16Tex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, s16Fbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
				s16Tex, 0);
			GLint s16Viewport[4] = { 0, 0, 0, 0 };
			glGetIntegerv(GL_VIEWPORT, s16Viewport);
			// Two draws in one frame (left/right halves) with different vertex textures and
			// vertex sampler units exercise per-state constant-texture patching and remap.
			glViewport(0, 0, 32, 64);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			if (s16Pos >= 0)
			{
				glEnableVertexAttribArray((GLuint)s16Pos);
				glVertexAttribPointer((GLuint)s16Pos, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(2 * sizeof(GLfloat)), (const void *)(uintptr_t)0);
			}
			glDrawArrays(GL_TRIANGLES, 0, 3);
			uint8_t s16Pixel[4] = { 0u, 0u, 0u, 0u };
			glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, s16Pixel);
			const GLenum s16Error = glGetError();
			const uint32_t s16Word = ((uint32_t)s16Pixel[3] << 24u) |
				((uint32_t)s16Pixel[0] << 16u) | ((uint32_t)s16Pixel[1] << 8u) |
				s16Pixel[2];
			const bool s16Pass = s16Linked != 0 && s16Pos >= 0 && s16SamplersSet == 16u &&
				s16Error == GL_NO_ERROR && maxChannelDiff(s16Word, 0xFFFF00FFu) <= 8;
			getLog().info("gl2_test: EXTTEST samplerunits16 linked=%d loc=%d samplers=%u "
				"px=%02X%02X%02X%02X exp=FF00FF err=0x%04X %s", (int)s16Linked, (int)s16Pos,
				(unsigned)s16SamplersSet, s16Pixel[0], s16Pixel[1], s16Pixel[2], s16Pixel[3],
				(unsigned)s16Error, s16Pass ? "PASS" : "FAIL");
			if (s16Pos >= 0) { glDisableVertexAttribArray((GLuint)s16Pos); }
			glUseProgram(0);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(s16Viewport[0], s16Viewport[1], s16Viewport[2], s16Viewport[3]);
			for (uint32_t u = 0; u < 16u; u++)
			{
				glActiveTexture(GL_TEXTURE0 + u);
				glBindTexture(GL_TEXTURE_2D, 0);
			}
			glActiveTexture(GL_TEXTURE0);
			glDeleteFramebuffers(1, &s16Fbo);
			glDeleteTextures(1, &s16Tex);
			glDeleteTextures(16, s16Textures);
			glDeleteBuffers(1, &s16Vbo);
			glDeleteProgram(s16Program);
			glDeleteShader(s16Vs);
			glDeleteShader(s16Fs);
		}
		// GL2 GL_FIXED vertex attributes: 16.16 positions + colour through the
		// programmable path. With SceShaccCgExt compiled out the provider uses the PVR
		// PDS-unpack model; readback verifies the decoded colour.
		{
			while (glGetError() != GL_NO_ERROR) {}
			static const GLchar *fixedVsSource =
				"attribute vec2 aPosition;\n"
				"attribute vec4 aColor;\n"
				"varying vec4 vColor;\n"
				"void main()\n"
				"{\n"
				"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
				"	vColor = aColor;\n"
				"}\n";
			static const GLchar *fixedFsSource =
				"precision mediump float;\n"
				"varying vec4 vColor;\n"
				"void main()\n"
				"{\n"
				"	gl_FragColor = vColor;\n"
				"}\n";
			const GLuint fixedVs = glCreateShader(GL_VERTEX_SHADER);
			const GLuint fixedFs = glCreateShader(GL_FRAGMENT_SHADER);
			glShaderSource(fixedVs, 1, &fixedVsSource, 0);
			glShaderSource(fixedFs, 1, &fixedFsSource, 0);
			glCompileShader(fixedVs);
			glCompileShader(fixedFs);
			const GLuint fixedProgram = glCreateProgram();
			glAttachShader(fixedProgram, fixedVs);
			glAttachShader(fixedProgram, fixedFs);
			glLinkProgram(fixedProgram);
			GLint fixedLinked = 0;
			glGetProgramiv(fixedProgram, GL_LINK_STATUS, &fixedLinked);
			const GLint fixedPos = glGetAttribLocation(fixedProgram, "aPosition");
			const GLint fixedCol = glGetAttribLocation(fixedProgram, "aColor");
			static const GLfixed fixedVerts[3 * 6] = {
				-65536, -65536, 65536, 32768, 16384, 65536,
				196608, -65536, 65536, 32768, 16384, 65536,
				-65536, 196608, 65536, 32768, 16384, 65536
			};
			GLuint fixedVbo = 0u;
			glGenBuffers(1, &fixedVbo);
			glBindBuffer(GL_ARRAY_BUFFER, fixedVbo);
			glBufferData(GL_ARRAY_BUFFER, sizeof(fixedVerts), fixedVerts, GL_STATIC_DRAW);
			GLuint fixedFbo = 0u, fixedTex = 0u;
			glGenFramebuffers(1, &fixedFbo);
			glGenTextures(1, &fixedTex);
			glBindTexture(GL_TEXTURE_2D, fixedTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, fixedFbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
				fixedTex, 0);
			GLint fixedViewport[4] = { 0, 0, 0, 0 };
			glGetIntegerv(GL_VIEWPORT, fixedViewport);
			glViewport(0, 0, 64, 64);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			glUseProgram(fixedProgram);
			glBindBuffer(GL_ARRAY_BUFFER, fixedVbo);
			if (fixedPos >= 0)
			{
				glEnableVertexAttribArray((GLuint)fixedPos);
				glVertexAttribPointer((GLuint)fixedPos, 2, GL_FIXED, GL_FALSE,
					(GLsizei)(6 * sizeof(GLfixed)),
					(const void *)(uintptr_t)0);
			}
			if (fixedCol >= 0)
			{
				glEnableVertexAttribArray((GLuint)fixedCol);
				glVertexAttribPointer((GLuint)fixedCol, 4, GL_FIXED, GL_FALSE,
					(GLsizei)(6 * sizeof(GLfixed)),
					(const void *)(uintptr_t)(2 * sizeof(GLfixed)));
			}
			glDrawArrays(GL_TRIANGLES, 0, 3);
			uint8_t fixedPixel[4] = { 0u, 0u, 0u, 0u };
			glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, fixedPixel);
			const GLenum fixedError = glGetError();
			// AARRGGBB word order (matches the dump/readback helpers): A=FF, R=FF, G=80, B=40.
			const uint32_t fixedWord = ((uint32_t)fixedPixel[3] << 24u) |
				((uint32_t)fixedPixel[0] << 16u) | ((uint32_t)fixedPixel[1] << 8u) |
				fixedPixel[2];
			const bool fixedAttrPass = fixedLinked != 0 && fixedPos >= 0 && fixedCol >= 0 &&
				fixedError == GL_NO_ERROR && maxChannelDiff(fixedWord, 0xFFFF8040u) <= 8;
			getLog().info("gl2_test: EXTTEST fixedattr linked=%d loc=%d/%d px=%02X%02X%02X%02X "
				"exp=FF8040 err=0x%04X %s", (int)fixedLinked, (int)fixedPos, (int)fixedCol,
				fixedPixel[0], fixedPixel[1], fixedPixel[2], fixedPixel[3],
				(unsigned)fixedError, fixedAttrPass ? "PASS" : "FAIL");
			if (fixedPos >= 0) { glDisableVertexAttribArray((GLuint)fixedPos); }
			if (fixedCol >= 0) { glDisableVertexAttribArray((GLuint)fixedCol); }
			glUseProgram(0);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(fixedViewport[0], fixedViewport[1], fixedViewport[2],
				fixedViewport[3]);
			glDeleteFramebuffers(1, &fixedFbo);
			glDeleteTextures(1, &fixedTex);
			glDeleteBuffers(1, &fixedVbo);
			glDeleteProgram(fixedProgram);
			glDeleteShader(fixedVs);
			glDeleteShader(fixedFs);
		}
		// VTF: vertex-stage texture sampled through a vertex sampler on GL unit 13;
		// fragment stage samples another texture on unit 2 with computed coords. Unit 0 holds
		// red so a missing stage-local remap visibly changes the result.
		{
			while (glGetError() != GL_NO_ERROR) {}
			static const GLchar *vtfVsSource =
				"attribute vec2 aPosition;\n"
				"uniform sampler2D uVTex;\n"
				"varying vec4 vColor;\n"
				"void main()\n"
				"{\n"
				"	vColor = texture2D(uVTex, aPosition * 0.5 + 0.5);\n"
				"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
				"}\n";
			static const GLchar *vtfFsSource =
				"precision mediump float;\n"
				"uniform sampler2D uFTex;\n"
				"varying vec4 vColor;\n"
				"void main()\n"
				"{\n"
				"	vec4 f = texture2D(uFTex, vColor.xy);\n"
				"	gl_FragColor = vec4(vColor.rgb * f.rgb + 0.01, 1.0);\n"
				"}\n";
			const GLuint vtfVs = glCreateShader(GL_VERTEX_SHADER);
			const GLuint vtfFs = glCreateShader(GL_FRAGMENT_SHADER);
			glShaderSource(vtfVs, 1, &vtfVsSource, 0);
			glShaderSource(vtfFs, 1, &vtfFsSource, 0);
			glCompileShader(vtfVs);
			glCompileShader(vtfFs);
			const GLuint vtfProgram = glCreateProgram();
			glAttachShader(vtfProgram, vtfVs);
			glAttachShader(vtfProgram, vtfFs);
			glLinkProgram(vtfProgram);
			GLint vtfLinked = 0;
			glGetProgramiv(vtfProgram, GL_LINK_STATUS, &vtfLinked);
			const GLint vtfPos = glGetAttribLocation(vtfProgram, "aPosition");
			GLuint vtfTex[4];
			glGenTextures(4, vtfTex);
			static const uint8_t vtfColors[4][4] = {
				{ 255u, 0u, 0u, 255u },     // unit 0: red (wrong-stage canary)
				{ 255u, 255u, 255u, 255u }, // unit 2: fragment sampler target
				{ 64u, 128u, 192u, 255u },  // unit 13: first vertex sampler target
				{ 0u, 200u, 100u, 255u }    // unit 14: second vertex sampler target
			};
			static const GLenum vtfUnits[4] = { GL_TEXTURE0, GL_TEXTURE2, GL_TEXTURE13,
				GL_TEXTURE14 };
			for (uint32_t t = 0; t < 4u; t++)
			{
				uint8_t solid[8u * 8u * 4u];
				for (uint32_t i = 0u; i < 8u * 8u; i++)
				{
					memcpy(&solid[i * 4u], vtfColors[t], 4u);
				}
				glActiveTexture(vtfUnits[t]);
				glBindTexture(GL_TEXTURE_2D, vtfTex[t]);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, solid);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			glActiveTexture(GL_TEXTURE0);
			glUseProgram(vtfProgram);
			const GLint vtfVLoc = glGetUniformLocation(vtfProgram, "uVTex");
			const GLint vtfFLoc = glGetUniformLocation(vtfProgram, "uFTex");
			const uint32_t vtfUniformsFound = (vtfVLoc >= 0 ? 1u : 0u) +
				(vtfFLoc >= 0 ? 1u : 0u);
			if (vtfVLoc >= 0) { glUniform1i(vtfVLoc, 13); }
			if (vtfFLoc >= 0) { glUniform1i(vtfFLoc, 2); }
			static const GLfloat vtfVerts[6] = { -1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f };
			GLuint vtfVbo = 0u;
			glGenBuffers(1, &vtfVbo);
			glBindBuffer(GL_ARRAY_BUFFER, vtfVbo);
			glBufferData(GL_ARRAY_BUFFER, sizeof(vtfVerts), vtfVerts, GL_STATIC_DRAW);
			GLuint vtfFbo = 0u, vtfFboTex = 0u;
			glGenFramebuffers(1, &vtfFbo);
			glGenTextures(1, &vtfFboTex);
			glBindTexture(GL_TEXTURE_2D, vtfFboTex);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindFramebuffer(GL_FRAMEBUFFER, vtfFbo);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
				vtfFboTex, 0);
			GLint vtfViewport[4] = { 0, 0, 0, 0 };
			glGetIntegerv(GL_VIEWPORT, vtfViewport);
			glViewport(0, 0, 64, 64);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_CULL_FACE);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			if (vtfPos >= 0)
			{
				glEnableVertexAttribArray((GLuint)vtfPos);
				glVertexAttribPointer((GLuint)vtfPos, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(2 * sizeof(GLfloat)), (const void *)(uintptr_t)0);
			}
			glDrawArrays(GL_TRIANGLES, 0, 3);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			uint8_t vtfLeft[4] = { 0u, 0u, 0u, 0u };
			glReadPixels(16, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, vtfLeft);
			glViewport(32, 0, 32, 64);
			if (vtfVLoc >= 0) { glUniform1i(vtfVLoc, 14); }
			glDrawArrays(GL_TRIANGLES, 0, 3);
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			uint8_t vtfRight[4] = { 0u, 0u, 0u, 0u };
			glReadPixels(48, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, vtfRight);
			const GLenum vtfError = glGetError();
			const uint32_t vtfLeftWord = ((uint32_t)vtfLeft[3] << 24u) |
				((uint32_t)vtfLeft[0] << 16u) | ((uint32_t)vtfLeft[1] << 8u) |
				vtfLeft[2];
			const uint32_t vtfRightWord = ((uint32_t)vtfRight[3] << 24u) |
				((uint32_t)vtfRight[0] << 16u) | ((uint32_t)vtfRight[1] << 8u) |
				vtfRight[2];
			// Left: 64/128/192 => ~0.25/0.50/0.75 (+0.01); right: 0/200/100 (+0.01).
			const bool vtfPass = vtfLinked != 0 && vtfPos >= 0 && vtfUniformsFound == 2u &&
				vtfError == GL_NO_ERROR &&
				maxChannelDiff(vtfLeftWord, 0xFF4282C2u) <= 12 &&
				maxChannelDiff(vtfRightWord, 0xFF03CB66u) <= 12;
			getLog().info("gl2_test: EXTTEST vtf linked=%d loc=%d uniforms=%u "
				"left=%02X%02X%02X%02X right=%02X%02X%02X%02X err=0x%04X %s",
				(int)vtfLinked, (int)vtfPos, (unsigned)vtfUniformsFound,
				vtfLeft[0], vtfLeft[1], vtfLeft[2], vtfLeft[3],
				vtfRight[0], vtfRight[1], vtfRight[2], vtfRight[3],
				(unsigned)vtfError, vtfPass ? "PASS" : "FAIL");
			if (vtfPos >= 0) { glDisableVertexAttribArray((GLuint)vtfPos); }
			glUseProgram(0);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(vtfViewport[0], vtfViewport[1], vtfViewport[2], vtfViewport[3]);
			for (uint32_t t = 0; t < 4u; t++)
			{
				glActiveTexture(vtfUnits[t]);
				glBindTexture(GL_TEXTURE_2D, 0);
			}
			glActiveTexture(GL_TEXTURE0);
			glDeleteFramebuffers(1, &vtfFbo);
			glDeleteTextures(1, &vtfFboTex);
			glDeleteTextures(4, vtfTex);
			glDeleteBuffers(1, &vtfVbo);
			glDeleteProgram(vtfProgram);
			glDeleteShader(vtfVs);
			glDeleteShader(vtfFs);
		}
		// The half-attribute sub-test installed and then disabled its own arrays at
		// locations 0/1; the main scene draws later with the main program's attribute state.
		// Restore it explicitly (as the depth-draw and polygon-offset self-tests do), otherwise
		// the main frame renders with disabled/fixed attributes and the scene disappears.
		restoreMainVertexState();
	}

	/* CPU verification that the display buffer just presented contains the shape.
	 * The clear colour is dark blue-ish; the rotating triangle covers the centre at
	 * every rotation and has bright per-vertex colours, the corners stay background. */
	void Gl2TestApp::verifyPresentedBuffer(uint32_t frameIndex)
	{
		if (m_extTest)
		{
			// Frame-performance counters (sgxlDebugGetFrameStats): cumulative since the previous
			// query and reset by the query; queried after frames have been presented.
			{
				SgxlFrameStats stats;
				memset(&stats, 0, sizeof(stats));
				stats.struct_size = (uint32_t)sizeof(stats);
				const int statsResult = sgxlDebugGetFrameStats(&stats);
				// The counters are deltas since the previous query; a window with no recorded
				// draw submissions legitimately reports draws/kicks = 0 mid-run, so only the
				// API result and the monotonic frame/present counters are asserted here (the
				// per-window draw/kick/cpu numbers are logged for performance work).
				const bool statsPass = statsResult == 0 && stats.frame_count > 0u &&
					stats.presents > 0u;
				getLog().info("gl2_test: EXTTEST framestats rc=%d frames=%u draws=%u "
					"kicks=%u presents=%u cpu_us=%u wait_us=%u %s", statsResult,
					(unsigned int)stats.frame_count, (unsigned int)stats.draw_calls,
					(unsigned int)stats.kicks, (unsigned int)stats.presents,
					(unsigned int)stats.cpu_submit_us, (unsigned int)stats.gpu_wait_us,
					statsPass ? "PASS" : "FAIL");
			}
			{
				const bool callbackPass = g_displayCallbackCalls > 0u;
				getLog().info("gl2_test: EXTTEST displaycb calls=%u %s",
					(unsigned int)g_displayCallbackCalls,
					callbackPass ? "PASS" : "FAIL");
			}
			// GL_EXT_read_format_bgra: the BGRA readback must be channel-swapped RGBA.
			while (glGetError() != GL_NO_ERROR) {}
			uint8_t rgbaPixel[4] = { 0u, 0u, 0u, 0u };
			uint8_t bgraPixel[4] = { 0u, 0u, 0u, 0u };
			glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgbaPixel);
			glReadPixels(8, 8, 1, 1, GL_BGRA, GL_UNSIGNED_BYTE, bgraPixel);
			const GLenum bgraError = glGetError();
			const bool bgraPass = bgraError == GL_NO_ERROR &&
				rgbaPixel[0] == bgraPixel[2] && rgbaPixel[1] == bgraPixel[1] &&
				rgbaPixel[2] == bgraPixel[0] && rgbaPixel[3] == bgraPixel[3];
			getLog().info("gl2_test: EXTTEST bgra rgba=%02X%02X%02X%02X bgra=%02X%02X%02X%02X "
				"err=0x%04X %s", (unsigned)rgbaPixel[0], (unsigned)rgbaPixel[1],
				(unsigned)rgbaPixel[2], (unsigned)rgbaPixel[3], (unsigned)bgraPixel[0],
				(unsigned)bgraPixel[1], (unsigned)bgraPixel[2], (unsigned)bgraPixel[3],
				(unsigned)bgraError, bgraPass ? "PASS" : "FAIL");
			{
				// Packed/aliased colour readback: RGB565, RGBA4444, RGBA5551,
				// BGRA/UINT_8_8_8_8_REV and the GL_RGBA8 format alias.
				while (glGetError() != GL_NO_ERROR) {}
				uint16_t rgb565 = 0u, rgba4444 = 0u, rgba5551 = 0u;
				uint32_t bgraRev = 0u;
				uint8_t rgba8Alias[4] = { 0u, 0u, 0u, 0u };
				glReadPixels(8, 8, 1, 1, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, &rgb565);
				glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, &rgba4444);
				glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, &rgba5551);
				glReadPixels(8, 8, 1, 1, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, &bgraRev);
				glReadPixels(8, 8, 1, 1, GL_RGBA8, GL_UNSIGNED_BYTE, rgba8Alias);
				const GLenum readPackedError = glGetError();
				const uint32_t r = rgbaPixel[0], g = rgbaPixel[1], b = rgbaPixel[2],
					a = rgbaPixel[3];
				const uint16_t expected565 = (uint16_t)(((r >> 3u) << 11u) |
					((g >> 2u) << 5u) | (b >> 3u));
				const uint16_t expected4444 = (uint16_t)(((r >> 4u) << 12u) |
					((g >> 4u) << 8u) | ((b >> 4u) << 4u) | (a >> 4u));
				const uint16_t expected5551 = (uint16_t)(((r >> 3u) << 11u) |
					((g >> 3u) << 6u) | ((b >> 3u) << 1u) | (a >> 7u));
				const uint32_t expectedBgraRev = (uint32_t)bgraPixel[0] |
					((uint32_t)bgraPixel[1] << 8u) | ((uint32_t)bgraPixel[2] << 16u) |
					((uint32_t)bgraPixel[3] << 24u);
				const bool readPackedPass = readPackedError == GL_NO_ERROR &&
					rgb565 == expected565 && rgba4444 == expected4444 &&
					rgba5551 == expected5551 && bgraRev == expectedBgraRev &&
					memcmp(rgba8Alias, rgbaPixel, 4) == 0;
				getLog().info("gl2_test: EXTTEST readpacked rgb565=%04X/%04X "
					"rgba4444=%04X/%04X rgba5551=%04X/%04X bgrarev=%08X/%08X "
					"rgba8=%d err=0x%04X %s", (unsigned)rgb565, (unsigned)expected565,
					(unsigned)rgba4444, (unsigned)expected4444, (unsigned)rgba5551,
					(unsigned)expected5551, (unsigned)bgraRev,
					(unsigned)expectedBgraRev, memcmp(rgba8Alias, rgbaPixel, 4) == 0 ? 1 : 0,
					(unsigned)readPackedError, readPackedPass ? "PASS" : "FAIL");
			}
		}
		if (m_etc1Test)
		{
			// ETC1 quadrants must be visible on the presented display: bottom-left red,
			// bottom-right green, top-left blue, top-right white (each 253 +- tolerance).
			// sgxlDebugSampleDisplayBuffer returns the little-endian A8B8G8R8 word
			// (A<<24 | B<<16 | G<<8 | R).
			static const uint32_t kEtc1Expected[4] = {
				0xFF0000FDu, // red
				0xFF00FD00u, // green
				0xFFFD0000u, // blue
				0xFFFDFDFDu  // white
			};
			// ATITC's own expansion of 565 gives slightly different 8-bit values (e.g. red 240,
			// green 251, blue 248) - expected words derived from the ported decoder.
			static const uint32_t kAtcExpected[4] = {
				0xFF0000FFu, // red
				0xFF00FF00u, // green
				0xFFFF0000u, // blue
				0xFFFFFFFFu  // white
			};
			static const uint32_t kIntensityExpected[4] = {
				0xFF404040u, 0xFF808080u, 0xFFC0C0C0u, 0xFFFFFFFFu
			};
			static const uint32_t kYuvExpected[4] = {
				0xFFFFFFFFu, 0xFF828282u, 0xFF383838u, 0xFF000000u
			};
			static const uint32_t kYuvWhiteExpected[4] = {
				0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
			};
			static const uint32_t kTexFloatExpected[4] = {
				0xFFFFFFFFu, 0xFF808080u, 0xFF404040u, 0xFF000000u
			};
			static const uint32_t kTexAbgrExpected[4] = {
				0xFF0000FFu, 0xFF00FF00u, 0xFFFF0000u, 0xFFFFFFFFu
			};
			static const uint32_t kFloatExpected[4] = {
				0xFF808080u, 0xFF404040u, 0xFFBFBFBFu, 0xFFFFFFFFu
			};
			static const uint32_t kPvrtcExpected[4] = {
				0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
			};
			static const uint32_t kSrgbExpected[4] = {
				0xFF373737u, 0xFF0D0D0Du, 0xFF868686u, 0xFFFFFFFFu
			};
			static const uint32_t kL8Expected[4] = {
				0xFF202020u, 0xFF606060u, 0xFFA0A0A0u, 0xFFE0E0E0u
			};
			static const uint32_t kRgtc1Expected[4] = {
				0xFF0000FFu, 0xFF000080u, 0xFF000000u, 0xFF000040u
			};
			// UBC5_GR samples as (R,G,0,0): hardware does not force alpha to 1 for the
			// two-component swizzle.
			static const uint32_t kRgtc2Expected[4] = {
				0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00004080u
			};
			const bool atcFormat = m_compressedInternalFormat == GL_ATC_RGB_AMD ||
				m_compressedInternalFormat == GL_ATC_RGBA_EXPLICIT_ALPHA_AMD ||
				m_compressedInternalFormat == GL_ATC_RGBA_INTERPOLATED_ALPHA_AMD;
			const bool rgtc1Format = m_compressedInternalFormat == GL_COMPRESSED_RED_RGTC1;
			const bool rgtc2Format = m_compressedInternalFormat == GL_COMPRESSED_RG_RGTC2;
			const bool intensityMode = m_compressedInternalFormat == GL_INTENSITY;
			const bool yuvMode = m_compressedInternalFormat >= SGXL_YUV420P_NV12_BT601 &&
				m_compressedInternalFormat <= SGXL_YVU420P_BT709;
			const bool fbo16fMode = m_compressedInternalFormat == 0xF006u;
			const bool packedFloatMode = m_compressedInternalFormat == 0xF008u;
			const bool rgb16fMode = m_compressedInternalFormat == 0xF009u;
			const bool rgba32fMode = m_compressedInternalFormat == 0xF00Au;
			const bool srgbRtMode = m_compressedInternalFormat == 0xF00Bu;
			const bool resolutionMode = m_compressedInternalFormat == 0xF004u;
			const bool viewportMode = m_compressedInternalFormat == 0xF005u;
			const bool texFloatMode = m_compressedInternalFormat == 0xF001u;
			const bool texHalfMode = m_compressedInternalFormat == 0xF002u;
			const bool texAbgrMode = m_compressedInternalFormat == 0xF003u;
			const bool floatMode = m_compressedInternalFormat == GL_RGBA16F;
			const bool pvrtcMode = m_compressedInternalFormat == 0x8C00u ||
				m_compressedInternalFormat == 0x8C01u ||
				m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_4BPPV1_IMG ||
				m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_2BPPV1_IMG ||
				m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_2BPPV2_IMG ||
				m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_4BPPV2_IMG;
			const bool srgbMode = m_compressedInternalFormat == GL_SRGB8_ALPHA8;
			const bool singleChannel = m_compressedInternalFormat == GL_LUMINANCE ||
				m_compressedInternalFormat == GL_LUMINANCE_ALPHA;
			// HDR values written to the F16 FBO: red 4.0, green 2.0, blue 1.0, white 1.0.
			// The display shader samples the F16 texture and scales ALL components by 0.25,
			// so the expected A8 result is (A=0x40, RGB*0.25).
			static const uint32_t kFbo16fExpected[4] = { 0x400000FFu, 0x40008000u, 0x40400000u,
				0x40404040u };
			// sRGB render-target roundtrip: linear greys 1.0/0.5/0.25/0.0 encoded by PBE and
			// decoded by the sRGB texture read come back as 255/128/64/0.
			static const uint32_t kSrgbRtExpected[4] = { 0xFFFFFFFFu, 0xFF808080u, 0xFF404040u,
				0xFF000000u };
	const uint32_t *compressedExpected = atcFormat ? kAtcExpected
				: rgtc1Format ? kRgtc1Expected
				: rgtc2Format ? kRgtc2Expected
				: singleChannel ? kL8Expected
				: srgbMode ? kSrgbExpected
				: srgbRtMode ? kSrgbRtExpected
				: (fbo16fMode || packedFloatMode || rgb16fMode || rgba32fMode) ? kFbo16fExpected
				: resolutionMode ? kEtc1Expected
				: texFloatMode ? kTexFloatExpected
				: texHalfMode ? kTexFloatExpected
				: texAbgrMode ? kTexAbgrExpected
				: floatMode ? kFloatExpected
				: intensityMode ? kIntensityExpected
				: (yuvMode && m_yuvWhite) ? kYuvWhiteExpected
				: yuvMode ? kYuvExpected
				: pvrtcMode ? kPvrtcExpected : kEtc1Expected;
			int32_t sampleX[4] = { 240, 720, 240, 720 };
			int32_t sampleY[4] = { 408, 408, 136, 136 };
			if (resolutionMode)
			{
				// Quarter points of the current display mode: bottom-left, bottom-right,
				// top-left, top-right.
				const int32_t width = (int32_t)m_resolutionWidth;
				const int32_t height = (int32_t)m_resolutionHeight;
				sampleX[0] = width / 4; sampleX[1] = (width * 3) / 4;
				sampleX[2] = width / 4; sampleX[3] = (width * 3) / 4;
				sampleY[0] = (height * 3) / 4; sampleY[1] = (height * 3) / 4;
				sampleY[2] = height / 4; sampleY[3] = height / 4;
			}
			if (viewportMode)
			{
				// glViewport(96, 64, 384, 256) on the 960x544 display: quadrant centres are
				// (96+96|288, 64+64|192 from the GL bottom) -> display y = 544-... ; sample
				// coordinates below are in display (top-left origin) space.
				sampleX[0] = 192; sampleX[1] = 384;
				sampleX[2] = 192; sampleX[3] = 384;
				sampleY[0] = 416; sampleY[1] = 416;
				sampleY[2] = 288; sampleY[3] = 288;
			}
			uint32_t samples[4] = { 0u, 0u, 0u, 0u };
			for (uint32_t i = 0u; i < 4u; i++)
			{
				sgxlDebugSampleDisplayBuffer(0u, (uint32_t)sampleX[i],
					(uint32_t)sampleY[i], &samples[i]);
			}
			// Channel mask for the sample comparison: hardware RGTC (UBC4/UBC5) returns garbage
			// in the channels the 1/2-component formats do not define (GL defines RGTC1 as
			// (R,0,0,1) and RGTC2 as (R,G,0,1), but SGX only guarantees the decoded R/G lanes), so
			// only the defined lanes are compared - the rest are masked in the goldens too.
			uint32_t compareMask = 0xFFFFFFFFu;
			if (m_compressedSkipAlpha)
			{
				compareMask &= 0x00FFFFFFu;
			}
			if (rgtc1Format)
			{
				compareMask = 0x000000FFu; // R only
			}
			else if (rgtc2Format)
			{
				compareMask = 0x0000FFFFu; // R, G
			}
			bool pass = m_etc1CompressError == 0u && m_etc1LinkStatus != 0;
			for (uint32_t i = 0u; i < 4u; i++)
			{
				const uint32_t shiftLimit = m_compressedSkipAlpha ? 24u : 32u;
				for (uint32_t shift = 0u; shift < shiftLimit; shift += 8u)
				{
					if (((compareMask >> shift) & 0xFFu) == 0u)
					{
						continue;
					}
					const int32_t a = (int32_t)((samples[i] >> shift) & 0xFFu);
					const int32_t b = (int32_t)((compressedExpected[i] >> shift) & 0xFFu);
					if (a < b - 8 || a > b + 8) { pass = false; }
				}
			}
			// glViewport: every pixel outside the viewport rectangle must keep the clear colour.
			uint32_t viewportOutside[4] = { 0u, 0u, 0u, 0u };
			if (viewportMode)
			{
				static const int32_t kOutsideX[4] = { 40, 600, 40, 600 };
				static const int32_t kOutsideY[4] = { 40, 40, 520, 520 };
				bool outsideOk = true;
				for (uint32_t i = 0u; i < 4u; i++)
				{
					sgxlDebugSampleDisplayBuffer(0u, (uint32_t)kOutsideX[i],
						(uint32_t)kOutsideY[i], &viewportOutside[i]);
					for (uint32_t shift = 0u; shift < 32u; shift += 8u)
					{
						const int32_t a = (int32_t)((viewportOutside[i] >> shift) & 0xFFu);
						const int32_t b = (int32_t)((0xFF000000u >> shift) & 0xFFu);
						if (a < b - 8 || a > b + 8) { outsideOk = false; }
					}
				}
				pass = pass && outsideOk;
			}
			// Dump the presented frame for the full-frame golden.
			{
glFinish(); // flush a pipelined present so the raw display read observes this frame
				sceDisplayWaitVblankStartMulti(1);
				SceDisplayFrameBuf dumpFrameBuffer;
				memset(&dumpFrameBuffer, 0, sizeof(dumpFrameBuffer));
				dumpFrameBuffer.size = sizeof(dumpFrameBuffer);
				if (sceDisplayGetFrameBuf(&dumpFrameBuffer,
					SCE_DISPLAY_UPDATETIMING_NEXTVSYNC) >= 0 &&
					dumpFrameBuffer.base != 0 &&
					dumpFrameBuffer.pitch >= dumpFrameBuffer.width)
				{
					dumpPresentedBuffer(frameIndex, (const uint8_t *)dumpFrameBuffer.base,
						(int32_t)dumpFrameBuffer.pitch * 4,
						(int32_t)dumpFrameBuffer.width, (int32_t)dumpFrameBuffer.height);
				}
			}
			const char *compressedTag = m_compressedInternalFormat == 0x8D64u ? "ETC1TEST"
				: (m_compressedInternalFormat == 0x83F0u || m_compressedInternalFormat == 0x83F1u)
					? "DXT1TEST"
					: (m_compressedInternalFormat == 0x83F2u) ? "DXT3TEST"
					: (m_compressedInternalFormat == 0x83F3u) ? "DXT5TEST"
					: (m_compressedInternalFormat == GL_COMPRESSED_RGBA8_ETC2_EAC) ? "ETC2TEST"
					: (m_compressedInternalFormat == GL_ATC_RGB_AMD) ? "ATCRGBTEST"
					: (m_compressedInternalFormat == GL_ATC_RGBA_EXPLICIT_ALPHA_AMD) ? "ATCEXPTEST"
					: (m_compressedInternalFormat == GL_ATC_RGBA_INTERPOLATED_ALPHA_AMD) ? "ATCINTTEST"
					: (m_compressedInternalFormat == GL_COMPRESSED_RED_RGTC1) ? "RGTC1TEST"
					: (m_compressedInternalFormat == GL_COMPRESSED_RG_RGTC2) ? "RGTC2TEST"
					: (m_compressedInternalFormat == GL_PALETTE8_RGBA8_OES) ? "P8TEST"
					: (m_compressedInternalFormat == GL_PALETTE4_RGBA8_OES) ? "P4TEST"
					: (m_compressedInternalFormat == GL_LUMINANCE) ? "L8TEST"
					: (m_compressedInternalFormat == GL_LUMINANCE_ALPHA) ? "LA8TEST"
					: (m_compressedInternalFormat == GL_BGRA) ? "BGRATEST"
					: (m_compressedInternalFormat == GL_SRGB8_ALPHA8) ? "SRGBTEST"
					: (m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_4BPPV1_IMG) ? "PVRTC4TEST"
					: (m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_2BPPV1_IMG) ? "PVRTC2TEST"
					: (m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_4BPPV2_IMG) ? "PVRTCV24TEST"
					: (m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_2BPPV2_IMG) ? "PVRTCV22TEST"
					: (m_compressedInternalFormat == GL_RGBA16F) ? "RGBA16FTEST"
					: (m_compressedInternalFormat == SGXL_YUV420P_BT601) ?
						(m_yuvWhite ? "YUVWHITETEST" : "YUV420PTEST")
					: (m_compressedInternalFormat == SGXL_YUV420P_NV12_BT601) ? "YUVNV12TEST"
					: (m_compressedInternalFormat == GL_INTENSITY) ? "INTENSITYTEST"
					: (m_compressedInternalFormat == 0xF001u) ? "TEXFLOATTEST"
					: (m_compressedInternalFormat == 0xF004u) ? "RESOLUTIONTEST"
					: (m_compressedInternalFormat == 0xF005u) ? "VIEWPORTTEST"
				: (m_compressedInternalFormat == 0xF006u) ? "FBO16FTEST"
				: (m_compressedInternalFormat == 0xF008u) ? "PACKEDFLOATTEST"
				: (m_compressedInternalFormat == 0xF009u) ? "RGB16FTEST"
				: (m_compressedInternalFormat == 0xF00Au) ? "RGBA32FTEST"
				: (m_compressedInternalFormat == 0xF00Bu) ? "SRGBRTTEST"
					: (m_compressedInternalFormat == 0xF002u) ? "TEXHALFTEST"
					: (m_compressedInternalFormat == 0xF003u) ? "TEXABGRTEST" : "UNKNOWN";
			if (resolutionMode && m_swapResTest)
			{
				// Confirm the display really scans out the new mode (the API log alone does not
				// prove the resize happened; the presented framebuffer geometry does).
				SceDisplayFrameBuf presentedFrameBuffer;
				memset(&presentedFrameBuffer, 0, sizeof(presentedFrameBuffer));
				presentedFrameBuffer.size = sizeof(presentedFrameBuffer);
				glFinish(); // flush a pipelined present before checking the scanout geometry
				const int presentedResult = sceDisplayGetFrameBuf(&presentedFrameBuffer,
					SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
				getLog().info("gl2_test: SWAPRESTEST display=%ux%u pitch=%u rc=0x%08X",
					(unsigned int)presentedFrameBuffer.width,
					(unsigned int)presentedFrameBuffer.height,
					(unsigned int)presentedFrameBuffer.pitch, (unsigned)presentedResult);
			}
			if (viewportMode)
			{
				getLog().info("gl2_test: VIEWPORTTEST viewport=96,64,384,256 frame=%u "
					"in=%08X/%08X/%08X/%08X out=%08X/%08X/%08X/%08X err=0x%04X %s",
					(unsigned int)frameIndex, (unsigned int)samples[0],
					(unsigned int)samples[1], (unsigned int)samples[2],
					(unsigned int)samples[3], (unsigned int)viewportOutside[0],
					(unsigned int)viewportOutside[1], (unsigned int)viewportOutside[2],
					(unsigned int)viewportOutside[3], (unsigned int)glGetError(),
					pass ? "PASS" : "FAIL");
			}
			else if (resolutionMode)
			{
				getLog().info(m_swapResTest ? "gl2_test: SWAPRESTEST %ux%u frame=%u "
					"samples=%08X/%08X/%08X/%08X err=0x%04X %s"
					: "gl2_test: RESOLUTIONTEST %ux%u frame=%u "
					"samples=%08X/%08X/%08X/%08X err=0x%04X %s",
					(unsigned)m_resolutionWidth, (unsigned)m_resolutionHeight,
					(unsigned int)frameIndex, (unsigned int)samples[0],
					(unsigned int)samples[1], (unsigned int)samples[2],
					(unsigned int)samples[3], (unsigned int)glGetError(),
					pass ? "PASS" : "FAIL");
			}
			else
			{
				getLog().info("gl2_test: %s frame=%u samples=%08X/%08X/%08X/%08X "
					"err=0x%04X %s", compressedTag, (unsigned int)frameIndex,
					(unsigned int)samples[0], (unsigned int)samples[1],
					(unsigned int)samples[2], (unsigned int)samples[3],
					(unsigned int)glGetError(), pass ? "PASS" : "FAIL");
			}
			getLog().info("gl2_test: READBACK RESULT: %s (compressed texture)",
				pass ? "PASS" : "FAIL");
			return;
		}
		if (m_blitScaleTest && m_blitScaleSrcFbo != 0)
		{
			// Presented display must be the upscaled quadrant texture.
			const uint32_t blitExpectedRaw[4] = {
				0xFF0000FFu, // bottom-left red   (A<<24|B<<16|G<<8|R)
				0xFF00FF00u, // bottom-right green
				0xFFFF0000u, // top-left blue
				0xFFFFFFFFu  // top-right white
			};
			uint32_t blitSamples[4] = { 0u, 0u, 0u, 0u };
			sgxlDebugSampleDisplayBuffer(0u, 240u, 408u, &blitSamples[0]);
			sgxlDebugSampleDisplayBuffer(0u, 720u, 408u, &blitSamples[1]);
			sgxlDebugSampleDisplayBuffer(0u, 240u, 136u, &blitSamples[2]);
			sgxlDebugSampleDisplayBuffer(0u, 720u, 136u, &blitSamples[3]);
			auto blitDiff = [](uint32_t value, uint32_t reference) -> int
			{
				int diff = 0;
				for (uint32_t shift = 0; shift < 32u; shift += 8u)
				{
					const int a = (int)((value >> shift) & 0xFFu);
					const int b = (int)((reference >> shift) & 0xFFu);
					const int d = a > b ? a - b : b - a;
					if (d > diff) { diff = d; }
				}
				return diff;
			};
			bool blitScalePass = true;
			for (uint32_t sample = 0; sample < 4u; sample++)
			{
				if (blitDiff(blitSamples[sample], blitExpectedRaw[sample]) > 12)
				{
					blitScalePass = false;
				}
			}
			getLog().info("gl2_test: BLITSCALETEST frame=%u up={0x%08X,0x%08X,0x%08X,0x%08X} "
				"err=0x%04X %s", (unsigned int)frameIndex,
				(unsigned int)blitSamples[0], (unsigned int)blitSamples[1],
				(unsigned int)blitSamples[2], (unsigned int)blitSamples[3],
				(unsigned int)glGetError(), blitScalePass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (scaled glBlitFramebuffer)",
				blitScalePass ? "PASS" : "FAIL");
			return;
		}

		if (m_packPboTest)
		{
			// Read the presented frame into a PACK buffer through glReadPixels, then fetch the
			// buffer contents and verify the blue quad colours.
			static uint8_t packPixels[128 * 128 * 4];
			if (m_packPboBuffer == 0)
			{
				glGenBuffers(1, &m_packPboBuffer);
				glBindBuffer(GL_PIXEL_PACK_BUFFER, m_packPboBuffer);
				glBufferData(GL_PIXEL_PACK_BUFFER, sizeof(packPixels), 0, GL_STREAM_READ);
				glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
				if (!m_packPboLogged)
				{
					m_packPboLogged = true;
					getLog().info("gl2_test: PACKPBO created pbo=%u err=0x%04X",
						(unsigned int)m_packPboBuffer, (unsigned int)glGetError());
				}
			}
			memset(packPixels, 0, sizeof(packPixels));
			glBindBuffer(GL_PIXEL_PACK_BUFFER, m_packPboBuffer);
			glReadPixels(416, 208, 128, 128, GL_RGBA, GL_UNSIGNED_BYTE,
				reinterpret_cast<void *>(0));
			const GLenum packReadError = glGetError();
			glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0,
				(GLsizeiptr)sizeof(packPixels), packPixels);
			const GLenum packFetchError = glGetError();
			glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
			uint32_t mismatches = 0u;
			for (uint32_t i = 0; i < 128u * 128u; i++)
			{
				const int32_t red = (int32_t)packPixels[i * 4u + 0u];
				const int32_t green = (int32_t)packPixels[i * 4u + 1u];
				const int32_t blue = (int32_t)packPixels[i * 4u + 2u];
				const int32_t alpha = (int32_t)packPixels[i * 4u + 3u];
				if (red > 16 || green > 16 || blue < 239 || alpha < 239)
				{
					mismatches++;
				}
			}
			const bool packPboPass = packReadError == GL_NO_ERROR &&
				packFetchError == GL_NO_ERROR && mismatches == 0u;
			getLog().info("gl2_test: PACKPBOTEST frame=%u readErr=0x%04X fetchErr=0x%04X "
				"mismatches=%u %s", (unsigned int)frameIndex, (unsigned int)packReadError,
				(unsigned int)packFetchError, (unsigned int)mismatches,
				packPboPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (glReadPixels into PACK buffer)",
				packPboPass ? "PASS" : "FAIL");
			return;
		}

		if (m_pboTest && m_pboTexture != 0)
		{
			// The presented frame must be the solid PBO-uploaded texture colour
			// (128,255,64,255) -> readback packing A<<24|R<<16|G<<8|B.
			const uint32_t pboExpected = 0xFF80FF40u;
			uint32_t pboCentre = 0u;
			uint32_t pboSample0 = 0u;
			uint32_t pboSample1 = 0u;
			sgxlDebugSampleDisplayBuffer(0u, 480u, 272u, &pboSample0);
			sgxlDebugSampleDisplayBuffer(1u, 480u, 272u, &pboSample1);
			auto pboDiff = [](uint32_t value, uint32_t reference) -> int
			{
				int diff = 0;
				for (uint32_t shift = 0; shift < 32u; shift += 8u)
				{
					const int a = (int)((value >> shift) & 0xFFu);
					const int b = (int)((reference >> shift) & 0xFFu);
					const int d = a > b ? a - b : b - a;
					if (d > diff) { diff = d; }
				}
				return diff;
			};
			// Sampled raw A8B8G8R8 words: A=FF B=40 G=FF R=80.
			const uint32_t pboExpectedRaw = 0xFF40FF80u;
			const bool pboPass = pboDiff(pboSample0, pboExpectedRaw) <= 12 ||
				pboDiff(pboSample1, pboExpectedRaw) <= 12;
			(void)pboExpected;
			(void)pboCentre;
			getLog().info("gl2_test: PBOTEST frame=%u buf0=0x%08X buf1=0x%08X exp=0x%08X %s",
				(unsigned int)frameIndex, (unsigned int)pboSample0,
				(unsigned int)pboSample1, (unsigned int)pboExpectedRaw,
				pboPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (PBO texture upload)",
				pboPass ? "PASS" : "FAIL");
			return;
		}

		if (m_fboReadTest && m_fboReadFbo != 0)
		{
			/* glReadPixels from an off-screen READ framebuffer: the 128x128 colour texture
			 * was cleared to (0.25, 0.5, 0.75); read it back through the GL entry point and
			 * compare every pixel. */
			static uint8_t fboReadPixels[128 * 128 * 4];
			memset(fboReadPixels, 0, sizeof(fboReadPixels));
			glBindFramebuffer(GL_READ_FRAMEBUFFER, m_fboReadFbo);
			glReadPixels(0, 0, 128, 128, GL_RGBA, GL_UNSIGNED_BYTE, fboReadPixels);
			const GLenum fboReadError = glGetError();
			glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
			// Expected clear colour bytes: 0.25 -> 64, 0.5 -> 128, 0.75 -> 191, alpha 255.
			const int32_t expected[4] = { 64, 128, 191, 255 };
			uint32_t mismatches = 0u;
			uint32_t firstMismatch = 0u;
			uint32_t firstOffset = 0u;
			for (uint32_t i = 0; i < 128u * 128u; i++)
			{
				for (uint32_t c = 0; c < 4u; c++)
				{
					const int32_t value = (int32_t)fboReadPixels[i * 4u + c];
					const int32_t diff = value > expected[c] ? value - expected[c]
						: expected[c] - value;
					if (diff > 3)
					{
						if (mismatches == 0u)
						{
							firstOffset = i;
							firstMismatch = (uint32_t)(value);
						}
						mismatches++;
						break;
					}
				}
			}
			const bool fboReadPass = fboReadError == GL_NO_ERROR && mismatches == 0u;
			getLog().info("gl2_test: FBOREADTEST frame=%u err=0x%04X mismatches=%u first=0x%08X %s",
				(unsigned int)frameIndex, (unsigned int)fboReadError,
				(unsigned int)mismatches, (unsigned int)firstMismatch,
				fboReadPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (glReadPixels from READ framebuffer)",
				fboReadPass ? "PASS" : "FAIL");
			return;
		}

		if (m_blitTest && m_blitFbo != 0)
		{
			/* glBlitFramebuffer verification: the PTLA blit writes the off-screen surface
			 * colour into the display back buffer. Sample both display buffers on the CPU
			 * (raw A8B8G8R8 words) right here; the presented front buffer is not used
			 * because this test mode has no display 3D scene. */
			uint32_t blitSample0 = 0u;
			uint32_t blitSample1 = 0u;
			sgxlDebugSampleDisplayBuffer(0u, 64u, 480u, &blitSample0);
			sgxlDebugSampleDisplayBuffer(1u, 64u, 480u, &blitSample1);
			// FBO clear (0.2, 0.4, 0.6) as an A8B8G8R8 memory word: A=FF B=99 G=66 R=33.
			const uint32_t blitExpected = 0xFF996633u;
			auto blitRawDiff = [](uint32_t value, uint32_t reference) -> int
			{
				int diff = 0;
				for (uint32_t shift = 0; shift < 32u; shift += 8u)
				{
					const int a = (int)((value >> shift) & 0xFFu);
					const int b = (int)((reference >> shift) & 0xFFu);
					const int d = a > b ? a - b : b - a;
					if (d > diff) { diff = d; }
				}
				return diff;
			};
			const bool blitPass = blitRawDiff(blitSample0, blitExpected) <= 12 ||
				blitRawDiff(blitSample1, blitExpected) <= 12;
			// Dump the presented frame for the full-frame golden (blit + fixed triangle).
			{
glFinish(); // flush a pipelined present so the raw display read observes this frame
				sceDisplayWaitVblankStartMulti(1);
				SceDisplayFrameBuf dumpFrameBuffer;
				memset(&dumpFrameBuffer, 0, sizeof(dumpFrameBuffer));
				dumpFrameBuffer.size = sizeof(dumpFrameBuffer);
				if (sceDisplayGetFrameBuf(&dumpFrameBuffer,
					SCE_DISPLAY_UPDATETIMING_NEXTVSYNC) >= 0 &&
					dumpFrameBuffer.base != 0 &&
					dumpFrameBuffer.pitch >= dumpFrameBuffer.width)
				{
					dumpPresentedBuffer(frameIndex, (const uint8_t *)dumpFrameBuffer.base,
						(int32_t)dumpFrameBuffer.pitch * 4,
						(int32_t)dumpFrameBuffer.width, (int32_t)dumpFrameBuffer.height);
				}
			}
			getLog().info("gl2_test: BLITTEST frame=%u buf0=0x%08X buf1=0x%08X exp=0x%08X %s",
				(unsigned int)frameIndex, (unsigned int)blitSample0,
				(unsigned int)blitSample1, (unsigned int)blitExpected,
				blitPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (glBlitFramebuffer PTLA colour blit)",
				blitPass ? "PASS" : "FAIL");
			return;
		}

		if (m_fboTest && m_fbo != 0)
		{
			/* FBO self-test verification, CPU-timing independent: sample the expected colour
			 * directly from the off-screen colour texture's CPU-visible allocation instead of
			 * the presented display buffer (the two-kick FBO frame runs slower than the
			 * display refresh, so a display readback here is racy). */
			glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
			uint32_t fboSample = 0u;
			const int fboRc = sgxlDebugSampleBoundFramebuffer(64u, 64u, &fboSample);
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			const bool fboPass = fboRc == 0 &&
				maxChannelDiff(fboSample, 0xFFFF00FFu) <= 32;
			getLog().info("gl2_test: FBOTEST frame=%u sample(0x%08X)=0x%08X exp=0xFFFF00FF %s (rc=%d)",
				(unsigned int)frameIndex, (unsigned int)fboSample, (unsigned int)fboSample,
				fboPass ? "PASS" : "FAIL", fboRc);
			getLog().info("gl2_test: READBACK RESULT: %s (off-screen colour texture, cpu sample)",
				fboPass ? "PASS" : "FAIL");
			return;
		}

		getLog().info("gl2_test: READBACK frame=%u: waiting for vblank, then reading the presented display buffer (display CDRAM is uncached: CPU read coherent with GPU writes)",
			(unsigned int)frameIndex);
glFinish(); // flush a pipelined present so the raw display read observes this frame
		sceDisplayWaitVblankStartMulti(1);

		SceDisplayFrameBuf frameBuffer;
		memset(&frameBuffer, 0, sizeof(frameBuffer));
		frameBuffer.size = sizeof(frameBuffer);
		const int32_t result = sceDisplayGetFrameBuf(&frameBuffer,
			SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
		getLog().info("gl2_test: READBACK frame=%u: sceDisplayGetFrameBuf rc=0x%08X base=0x%08X pitch=%u width=%u height=%u pixelformat=0x%08X",
			(unsigned int)frameIndex, (unsigned int)result,
			(unsigned int)(uintptr_t)frameBuffer.base,
			(unsigned int)frameBuffer.pitch,
			(unsigned int)frameBuffer.width,
			(unsigned int)frameBuffer.height,
			(unsigned int)frameBuffer.pixelformat);

		if (result < 0)
		{
			logReadbackSkip(frameIndex, "sceDisplayGetFrameBuf failed");
			return;
		}
		if (frameBuffer.base == 0)
		{
			logReadbackSkip(frameIndex, "frame buffer base is NULL");
			return;
		}
		if (frameBuffer.pixelformat != SCE_DISPLAY_PIXELFORMAT_A8B8G8R8)
		{
			logReadbackSkip(frameIndex, "unsupported display pixel format");
			return;
		}
		if (frameBuffer.width == 0 || frameBuffer.height == 0 ||
			frameBuffer.pitch < frameBuffer.width || frameBuffer.width > 4096u ||
			frameBuffer.height > 4096u)
		{
			logReadbackSkip(frameIndex, "invalid frame buffer dimensions/pitch");
			return;
		}

		getLog().info("gl2_test: READBACK frame=%u: A8B8G8R8 = 4 bytes/pixel, memory byte order R,G,B,A (byte0=R byte1=G byte2=B byte3=A), word logged as 0xAARRGGBB",
			(unsigned int)frameIndex);

		const int32_t width = (int32_t)frameBuffer.width;
		const int32_t height = (int32_t)frameBuffer.height;
		const int32_t strideBytes = (int32_t)frameBuffer.pitch * 4;
		/* The display CDRAM CPU mapping can hit stale cache lines written by earlier CPU
		 * fills; the GPU writes bypass the CPU cache. Invalidate before sampling so the
		 * readback observes GPU-written pixels. */
		const uint8_t *base = (const uint8_t *)frameBuffer.base;
		dumpPresentedBuffer(frameIndex, base, strideBytes, width, height);
		const uint32_t clearColor = expectedClearColor();

		getLog().info("gl2_test: READBACK frame=%u: expected clear colour=0x%08X (from glClearColor %.2f, %.2f, %.2f, %.2f), tolerance=%d",
			(unsigned int)frameIndex, (unsigned int)clearColor,
			(double)kg_clearColor[0], (double)kg_clearColor[1],
			(double)kg_clearColor[2], (double)kg_clearColor[3],
			kg_readbackTolerance);

		const uint32_t centre = sampleDisplayPixel(base, strideBytes, width / 2, height / 2);
		const uint32_t cornerTl = sampleDisplayPixel(base, strideBytes, 0, 0);
		const uint32_t cornerTr = sampleDisplayPixel(base, strideBytes, width - 1, 0);
		const uint32_t cornerBl = sampleDisplayPixel(base, strideBytes, 0, height - 1);
		const uint32_t cornerBr = sampleDisplayPixel(base, strideBytes, width - 1, height - 1);

		if (m_pointCoordTest && m_pointCoordProgram != 0)
		{
			if (frameIndex == 29u || frameIndex == 44u)
			{
				dumpPresentedBuffer(frameIndex, base, strideBytes, width, height);
			}
			// Three 120 px points must carry a gl_PointCoord gradient: red tracks x
			// (left->right), green tracks y (top->bottom, GLSL ES upper-left origin), blue
			// stays at the constant 0.25. Scene pixels are not present in this mode.
			const int32_t diskCentres[3][2] = {
				{ (int32_t)width / 2, (int32_t)height / 2 },
				{ 912, 517 },
				{ 480, 27 }
			};
			int32_t covered = 0;
			uint32_t channelMin[3] = { 255u, 255u, 255u };
			uint32_t channelMax[3] = { 0u, 0u, 0u };
			for (uint32_t disk = 0; disk < 3u; disk++)
			{
				for (int32_t dy = -70; dy <= 70; dy += 2)
				{
					for (int32_t dx = -70; dx <= 70; dx += 2)
					{
						const int32_t x = diskCentres[disk][0] + dx;
						const int32_t y = diskCentres[disk][1] + dy;
						if (x < 0 || y < 0 || x >= (int32_t)width || y >= (int32_t)height)
						{
							continue;
						}
						const uint32_t sample = sampleDisplayPixel(base, strideBytes, x, y);
						if (maxChannelDiff(sample, clearColor) <= 12u)
						{
							continue;
						}
						covered++;
						// sampleDisplayPixel returns packed ARGB (R at bits 16..23).
						for (uint32_t channel = 0; channel < 3u; channel++)
						{
							const uint32_t value = (sample >> ((2u - channel) * 8u)) & 0xFFu;
							if (value < channelMin[channel]) { channelMin[channel] = value; }
							if (value > channelMax[channel]) { channelMax[channel] = value; }
						}
					}
				}
			}
			const int32_t centreX = diskCentres[0][0];
			const int32_t centreY = diskCentres[0][1];
			const uint32_t leftSample = sampleDisplayPixel(base, strideBytes,
				centreX - 32, centreY);
			const uint32_t rightSample = sampleDisplayPixel(base, strideBytes,
				centreX + 32, centreY);
			const uint32_t topSample = sampleDisplayPixel(base, strideBytes,
				centreX, centreY - 32);
			const uint32_t bottomSample = sampleDisplayPixel(base, strideBytes,
				centreX, centreY + 32);
			const int32_t leftRed = (int32_t)((leftSample >> 16u) & 0xFFu);
			const int32_t rightRed = (int32_t)((rightSample >> 16u) & 0xFFu);
			const int32_t topGreen = (int32_t)((topSample >> 8u) & 0xFFu);
			const int32_t bottomGreen = (int32_t)((bottomSample >> 8u) & 0xFFu);
			const uint32_t redRange = channelMax[0] - channelMin[0];
			const uint32_t greenRange = channelMax[1] - channelMin[1];
			const uint32_t blueRange = channelMax[2] - channelMin[2];
			// The fragment shader writes blue = 0.25 + vUV.x*0.001, i.e. ~0x40. The first word
			// of a fragment constant block in DMA word 0 must not be overwritten by the
			// default-UB address (that would drop the 0.25 literal to 0); assert the quarter
			// value so a dropped literal cannot hide behind the blue-range check alone.
			const bool blueQuarterOk = channelMin[2] >= 0x30u && channelMax[2] <= 0x50u;
			const bool pointCoordPass = covered > 2000 && redRange > 40u &&
				greenRange > 40u && blueRange <= 40u && blueQuarterOk &&
				rightRed > leftRed + 40 && bottomGreen > topGreen + 40;
			getLog().info("gl2_test: POINTCOORDTEST frame=%u covered=%d ranges=%u/%u/%u "
				"blue=%u..%u L=0x%08X R=0x%08X T=0x%08X B=0x%08X %s", (unsigned int)frameIndex,
				(int)covered, (unsigned int)redRange, (unsigned int)greenRange,
				(unsigned int)blueRange, (unsigned int)channelMin[2],
				(unsigned int)channelMax[2], (unsigned int)leftSample,
				(unsigned int)rightSample, (unsigned int)topSample,
				(unsigned int)bottomSample, pointCoordPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (gl_PointCoord gradient)",
				pointCoordPass ? "PASS" : "FAIL");
			return;
		}
		if (m_cubeTest)
		{
			static const uint32_t kg_expected[6] = {
				0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu, 0xFFFFFF00u, 0xFFFF00FFu,
				0xFF00FFFFu
			};
			char line[320];
			size_t used = 0u;
			bool pass = true;
			for (uint32_t q = 0u; q < 6u; q++)
			{
				const int32_t x = (int32_t)((float)kg_displayWidth * ((float)q + 0.5f) / 6.0f);
				const uint32_t sample = sampleDisplayPixel(base, strideBytes, x,
					(int32_t)(kg_displayHeight / 2));
				const bool ok = maxChannelDiff(sample, kg_expected[q]) <= 60;
				pass = pass && ok;
				used += (size_t)snprintf(line + used, sizeof(line) - used,
					" f%u:%08X", q, (unsigned)sample);
			}
			if (m_cubeMip)
			{
				static const uint32_t kg_halfExpected[6] = {
					0xFF7F0000u, 0xFF007F00u, 0xFF00007Fu, 0xFF7F7F00u, 0xFF7F007Fu,
					0xFF007F7Fu
				};
				const int32_t smallY = (int32_t)((1.0f - 0.6f) * 0.5f *
					(float)kg_displayHeight);
				bool mipOk = true;
				for (uint32_t q = 0u; q < 6u; q++)
				{
					const int32_t x = (int32_t)((float)kg_displayWidth *
						((float)q + 0.5f) / 6.0f);
					const uint32_t s = sampleDisplayPixel(base, strideBytes, x, smallY);
					const uint32_t expected = m_cubeGenMip ? kg_halfExpected[q] : 0xFF00FF00u;
					const bool ok = maxChannelDiff(s, expected) <= 40;
					mipOk = mipOk && ok;
					used += (size_t)snprintf(line + used, sizeof(line) - used,
						" m%u:%08X", q, (unsigned)s);
				}
				pass = pass && mipOk;
			}
			getLog().info("gl2_test: CUBETEST frame=%u%s %s", (unsigned int)frameIndex,
				line, pass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (cube map)", pass ? "PASS" : "FAIL");
			return;
		}
		if (m_mipmapTest)
		{
			const uint32_t mipmapLeft = sampleDisplayPixel(base, strideBytes, 160, 272);
			const uint32_t mipmapRight = sampleDisplayPixel(base, strideBytes, 768, 272);
			const int32_t leftRed = (int32_t)((mipmapLeft >> 16u) & 0xFFu);
			const int32_t leftBlue = (int32_t)(mipmapLeft & 0xFFu);
			const int32_t rightRed = (int32_t)((mipmapRight >> 16u) & 0xFFu);
			const int32_t rightBlue = (int32_t)(mipmapRight & 0xFFu);
			const bool magnifiedOk = (leftRed > 200 && leftBlue < 60) ||
				(leftBlue > 200 && leftRed < 60);
			const bool minifiedOk = rightRed > 60 && rightBlue > 60 &&
				rightRed < 200 && rightBlue < 200;
			const bool mipmapPass = magnifiedOk && minifiedOk;
			getLog().info("gl2_test: MIPMAPTEST frame=%u magnified=0x%08X minified=0x%08X %s",
				(unsigned int)frameIndex, (unsigned int)mipmapLeft,
				(unsigned int)mipmapRight, mipmapPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (mipmap chain)",
				mipmapPass ? "PASS" : "FAIL");
			return;
		}
		if (m_depthOcclusionTest)
		{
			// Depth must reject the far red quad drawn after the near green quad (left half
			// stays green) while the same far quad passes over the cleared depth on the right
			// half (red); the z=0.95 quad must be rejected by the glClearDepthf(0.9) value,
			// leaving the clear colour visible in the top strip.
			const uint32_t depthLeft = sampleDisplayPixel(base, strideBytes,
				width / 4, height / 2);
			const uint32_t depthRight = sampleDisplayPixel(base, strideBytes,
				(width * 3) / 4, height / 2);
			const uint32_t depthClear = sampleDisplayPixel(base, strideBytes,
				width / 2, height / 8);
			const uint32_t depthClearExpected =
				((uint32_t)255u << 24) | (5u << 16) | (8u << 8) | 20u;
			// Depth readback (D16 tiled external Z, CPU read): the window depth stored is
			// (ndc+1)/2, so the near green quad (ndc 0.0) is 0.5, the far red quads
			// (ndc 0.6) are 0.8 and the glClearDepthf(0.9) clear is 0.9.
			static uint16_t depthReadNear[16 * 16];
			static uint16_t depthReadFar[16 * 16];
			static uint16_t depthReadClear[16 * 16];
			static float depthReadFloat[1];
			const int32_t readY = (int32_t)height - 1 - (int32_t)(height / 2);
			const int32_t readClearY = (int32_t)height - 1 - (int32_t)(height / 8);
			glReadPixels(220, readY, 16, 16, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT,
				depthReadNear);
			glReadPixels(700, readY, 16, 16, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT,
				depthReadFar);
			glReadPixels(460, readClearY, 16, 16, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT,
				depthReadClear);
			glReadPixels(700, readY, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, depthReadFloat);
			const uint32_t nearDepth = depthReadNear[8 * 16 + 8];
			const uint32_t farDepth = depthReadFar[8 * 16 + 8];
			const uint32_t clearDepthValue = depthReadClear[8 * 16 + 8];
			const bool depthReadPass =
				nearDepth >= 32500u && nearDepth <= 33000u &&
				farDepth >= 52000u && farDepth <= 52800u &&
				clearDepthValue >= 58600u && clearDepthValue <= 59300u &&
				depthReadFloat[0] >= 0.79f && depthReadFloat[0] <= 0.81f;
			const bool depthOcclusionPass =
				maxChannelDiff(depthLeft, 0xFF00FF00u) <= 24 &&
				maxChannelDiff(depthRight, 0xFFFF0000u) <= 24 &&
				maxChannelDiff(depthClear, depthClearExpected) <= 24;
			getLog().info("gl2_test: DEPTHOCCLUSIONTEST frame=%u left=0x%08X exp=0xFF00FF00 "
				"right=0x%08X exp=0xFFFF0000 clear=0x%08X exp=0x%08X %s",
				(unsigned int)frameIndex, (unsigned int)depthLeft, (unsigned int)depthRight,
				(unsigned int)depthClear, (unsigned int)depthClearExpected,
				depthOcclusionPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: DEPTHREADBACK frame=%u near=%u exp~32767 far=%u exp~52428 "
				"clear=%u exp~58981 float=%.4f %s", (unsigned int)frameIndex,
				(unsigned int)nearDepth, (unsigned int)farDepth,
				(unsigned int)clearDepthValue, (double)depthReadFloat[0],
				depthReadPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (depth occlusion+readback)",
				(depthOcclusionPass && depthReadPass) ? "PASS" : "FAIL");
			return;
		}
		if (m_attrTestKind != 0u)
		{
			const uint32_t centre = sampleDisplayPixel(base, strideBytes, width / 2, height / 2);
			const char *tag = m_attrTestKind == 1u ? "ATTRIBLEADINGTEST"
				: (m_attrTestKind == 2u ? "ATTRIBINDTEST" : "NOUNIFORMTEST");
			const uint32_t expected = m_attrTestKind == 1u ? 0xFFFF0000u
				: (m_attrTestKind == 2u ? 0xFF00FF00u : 0xFF0000FFu);
			bool locationsOk;
			if (m_attrTestKind == 1u)
			{
				locationsOk = m_attrColorLoc == 0 && m_attrPosLoc == 1;
			}
			else if (m_attrTestKind == 2u)
			{
				locationsOk = m_attrColorLoc == 1 && m_attrPosLoc == 3;
			}
			else
			{
				locationsOk = m_attrColorLoc >= 0 && m_attrPosLoc >= 0;
			}
			const bool pass = maxChannelDiff(centre, expected) <= 16 && locationsOk;
			getLog().info("gl2_test: %s frame=%u centre=0x%08X exp=0x%08X colorLoc=%d "
				"posLoc=%d locs_ok=%d %s", tag, (unsigned int)frameIndex,
				(unsigned int)centre, (unsigned int)expected, (int)m_attrColorLoc,
				(int)m_attrPosLoc, locationsOk ? 1 : 0, pass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (attribute mapping/fixed default)",
				pass ? "PASS" : "FAIL");
			return;
		}
		if (m_fragCoordXyTest)
		{
			// gl_FragCoord: x grows from the left edge, y from the BOTTOM edge (GL window
			// coordinates). Display memory row 0 is the top row, so at memory (x,y) expect
			// R = x/width and G = (height - y)/height.
			const int32_t fragCoordPoints[3][2] = { { 100, 100 }, { 700, 140 }, { 400, 400 } };
			uint32_t fragCoordSamples[3] = { 0u, 0u, 0u };
			bool fragCoordXyPass = true;
			for (uint32_t point = 0u; point < 3u; point++)
			{
				fragCoordSamples[point] = sampleDisplayPixel(base, strideBytes,
					fragCoordPoints[point][0], fragCoordPoints[point][1]);
				const int32_t expectedRed = (fragCoordPoints[point][0] * 255) / (int32_t)width;
				const int32_t expectedGreen = ((int32_t)height - fragCoordPoints[point][1])
					* 255 / (int32_t)height;
				const int32_t gotRed = (int32_t)((fragCoordSamples[point] >> 16u) & 0xFFu);
				const int32_t gotGreen = (int32_t)((fragCoordSamples[point] >> 8u) & 0xFFu);
				if (gotRed < expectedRed - 12 || gotRed > expectedRed + 12 ||
					gotGreen < expectedGreen - 12 || gotGreen > expectedGreen + 12)
				{
					fragCoordXyPass = false;
				}
			}
			getLog().info("gl2_test: FRAGCOORDXYTEST frame=%u s0=0x%08X s1=0x%08X s2=0x%08X %s",
				(unsigned int)frameIndex, (unsigned int)fragCoordSamples[0],
				(unsigned int)fragCoordSamples[1], (unsigned int)fragCoordSamples[2],
				fragCoordXyPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (gl_FragCoord window coords)",
				fragCoordXyPass ? "PASS" : "FAIL");
			return;
		}
		if (m_samplerUnitTest)
		{
			// Both solid textures must be sampled through the units selected by the sampler
			// uniforms: red (unit 1) + blue (unit 2) = magenta over the whole frame.
			const uint32_t samplerCentre = sampleDisplayPixel(base, strideBytes,
				width / 2, height / 2);
			const uint32_t samplerCorner = sampleDisplayPixel(base, strideBytes,
				width / 8, height / 8);
			const uint32_t samplerDeep = sampleDisplayPixel(base, strideBytes,
				(width * 7) / 8, (height * 7) / 8);
			const bool samplerUnitPass = maxChannelDiff(samplerCentre, 0xFFFF00FFu) <= 24 &&
				maxChannelDiff(samplerCorner, 0xFFFF00FFu) <= 24 &&
				maxChannelDiff(samplerDeep, 0xFFFF00FFu) <= 24;
			getLog().info("gl2_test: SAMPLERUNITTEST frame=%u centre=0x%08X corner=0x%08X "
				"deep=0x%08X exp=0xFFFF00FF %s", (unsigned int)frameIndex,
				(unsigned int)samplerCentre, (unsigned int)samplerCorner,
				(unsigned int)samplerDeep, samplerUnitPass ? "PASS" : "FAIL");
			getLog().info("gl2_test: READBACK RESULT: %s (sampler texture units)",
				samplerUnitPass ? "PASS" : "FAIL");
			return;
		}
		uint32_t gridSamples[9];
		int32_t gridHits = 0;
		for (int32_t row = 0; row < 3; row++)
		{
			for (int32_t column = 0; column < 3; column++)
			{
				const int32_t x = width * (column + 1) / 4;
				const int32_t y = height * (row + 1) / 4;
				const uint32_t sample = sampleDisplayPixel(base, strideBytes, x, y);
				gridSamples[(row * 3) + column] = sample;
				if (maxChannelAbove(sample, clearColor) >= kg_readbackGeometryThreshold)
				{
					gridHits++;
				}
			}
		}

		getLog().info("gl2_test: READBACK frame=%u grid=[%08X %08X %08X | %08X %08X %08X | %08X %08X %08X]",
			(unsigned int)frameIndex,
			(unsigned int)gridSamples[0], (unsigned int)gridSamples[1],
			(unsigned int)gridSamples[2], (unsigned int)gridSamples[3],
			(unsigned int)gridSamples[4], (unsigned int)gridSamples[5],
			(unsigned int)gridSamples[6], (unsigned int)gridSamples[7],
			(unsigned int)gridSamples[8]);

		int32_t pointCentreArea = 0;
		int32_t pointBrArea = 0;
		int32_t pointTopArea = 0;
		int32_t pointWhiteTotal = 0;
		{
			int32_t pointNonClear = 0;
			for (int32_t py = 0; py < height; py++)
			{
				for (int32_t px = 0; px < width; px++)
				{
					if (maxChannelAbove(sampleDisplayPixel(base, strideBytes, px, py),
						clearColor) >= 20)
					{
						pointNonClear++;
					}
				}
			}
			const auto dotArea = [&](int32_t cx, int32_t cy) -> int32_t
			{
				int32_t count = 0;
				for (int32_t dy = -70; dy <= 70; dy++)
				{
					for (int32_t dx = -70; dx <= 70; dx++)
					{
						const int32_t x = cx + dx;
						const int32_t y = cy + dy;
						if (x < 0 || y < 0 || x >= (int32_t)width || y >= (int32_t)height)
						{
							continue;
						}
						if (maxChannelDiff(sampleDisplayPixel(base, strideBytes, x, y),
							0xFFFFFFFFu) <= 8)
						{
							count++;
						}
					}
				}
				return count;
			};
			int32_t anyDiff = 0;
			for (int32_t ay2 = 0; ay2 < (int32_t)height; ay2++)
			{
				for (int32_t ax2 = 0; ax2 < (int32_t)width; ax2++)
				{
					if (sampleDisplayPixel(base, strideBytes, ax2, ay2) != clearColor)
					{
						anyDiff++;
					}
				}
			}
			int32_t whiteTotal = 0;
			for (int32_t wy = 0; wy < (int32_t)height; wy++)
			{
				for (int32_t wx = 0; wx < (int32_t)width; wx++)
				{
					if (maxChannelDiff(sampleDisplayPixel(base, strideBytes, wx, wy),
						0xFFFFFFFFu) <= 8)
					{
						whiteTotal++;
					}
				}
			}
			pointCentreArea = dotArea(width / 2, height / 2);
			pointBrArea = dotArea(912, 517);
			pointTopArea = dotArea(480, 27);
			pointWhiteTotal = whiteTotal;
			(void)pointNonClear;
			(void)anyDiff;
			printf("[app] gl2_test: POINTDOT frame=%u nonclear=%d anydiff=%d centreArea=%d "
				"brArea=%d topArea=%d white=%d\n",
				(unsigned int)frameIndex, (int)pointNonClear, (int)anyDiff,
				(int)pointCentreArea, (int)pointBrArea, (int)pointTopArea,
				(int)pointWhiteTotal);
		}
		getLog().info("gl2_test: READBACK frame=%u centre=0x%08X tl=0x%08X tr=0x%08X bl=0x%08X br=0x%08X grid_hits=%d",
			(unsigned int)frameIndex, (unsigned int)centre,
			(unsigned int)cornerTl, (unsigned int)cornerTr,
			(unsigned int)cornerBl, (unsigned int)cornerBr, (int)gridHits);

		for (uint32_t probeBuffer = 0u; probeBuffer < 2u; probeBuffer++)
		{
			uint32_t probeTl = 0u;
			uint32_t probeBr = 0u;
			sgxlDebugSampleDisplayBuffer(probeBuffer, 0u, 0u, &probeTl);
			sgxlDebugSampleDisplayBuffer(probeBuffer, (uint32_t)(width - 1),
				(uint32_t)(height - 1), &probeBr);
			uint32_t probes[4] = { 0u, 0u, 0u, 0u };
			sgxlDebugSampleDisplayBuffer(probeBuffer, 16u, 16u, &probes[0]);
			sgxlDebugSampleDisplayBuffer(probeBuffer, 480u, 16u, &probes[1]);
			sgxlDebugSampleDisplayBuffer(probeBuffer, 16u, 272u, &probes[2]);
			sgxlDebugSampleDisplayBuffer(probeBuffer, 480u, 528u, &probes[3]);
			getLog().info("gl2_test: READBACK frame=%u buffer[%u] tl=0x%08X br=0x%08X "
				"p16_16=0x%08X p480_16=0x%08X p16_272=0x%08X p480_528=0x%08X",
				(unsigned int)frameIndex, (unsigned int)probeBuffer,
				(unsigned int)probeTl, (unsigned int)probeBr,
				(unsigned int)probes[0], (unsigned int)probes[1],
				(unsigned int)probes[2], (unsigned int)probes[3]);
		}

		// Mixed-pipeline self-test: the left band must contain the GL1 FFP triangle while
		// the centre/grid checks below verify the GL2 shader triangle.
		bool mixedPass = true;
		uint32_t mixedGl1 = 0u;
		if (m_mixedTest)
		{
			mixedGl1 = sampleDisplayPixel(base, strideBytes, (int32_t)(width / 4),
				(int32_t)(height / 2));
			mixedPass = maxChannelDiff(mixedGl1, 0xFF00FF00u) <= 32;
			getLog().info("gl2_test: MIXEDTEST frame=%u gl1=0x%08X expGl1=0xFF00FF00 %s",
				(unsigned int)frameIndex, (unsigned int)mixedGl1,
				mixedPass ? "PASS" : "FAIL");
		}

		// GL2 discard self-test: left quad (alpha 1, green) must survive the shader
		// discard; right quad (alpha 0, red) must be cut back to the clear colour.
		bool discardPass = true;
		uint32_t discardLeft = 0u;
		uint32_t discardRight = 0u;
		if (m_discardTest)
		{
			discardLeft = sampleDisplayPixel(base, strideBytes, (int32_t)(width / 4),
				(int32_t)(height / 2));
			discardRight = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 2));
			discardPass = maxChannelDiff(discardLeft, 0xFF00FF00u) <= 32 &&
				maxChannelDiff(discardRight, clearColor) <= kg_readbackTolerance;
			getLog().info("gl2_test: DISCARDTEST frame=%u left=0x%08X exp=0xFF00FF00 "
				"right=0x%08X expClear=0x%08X %s", (unsigned int)frameIndex,
				(unsigned int)discardLeft, (unsigned int)discardRight,
				(unsigned int)clearColor, discardPass ? "PASS" : "FAIL");
		}

		// GL2 blend test: sample the centre of the fixed additive quad. Additive blend
		// reads the destination, so the expected value is clamp(clear + (255,0,0)).
		bool blendPass = true;
		uint32_t blendSample = 0u;
		uint32_t blendExpected = 0u;
		if (m_blendTest)
		{
			const int32_t bx = (int32_t)((120 * width) / 960);
			const int32_t by = (int32_t)((68 * height) / 544);
			blendSample = sampleDisplayPixel(base, strideBytes, bx, by);
			const int32_t dstR = (int32_t)((clearColor >> 16) & 0xFFu);
			const int32_t dstG = (int32_t)((clearColor >> 8) & 0xFFu);
			const int32_t dstB = (int32_t)(clearColor & 0xFFu);
			int32_t outR = dstR + 255;
			if (outR > 255) { outR = 255; }
			int32_t outG = dstG;
			int32_t outB = dstB;
			blendExpected = 0xFF000000u | ((uint32_t)outR << 16) | ((uint32_t)outG << 8)
				| (uint32_t)outB;
			blendPass = maxChannelDiff(blendSample, blendExpected) <= kg_readbackTolerance;
			getLog().info("gl2_test: READBACK frame=%u blend px=(%d,%d) got=0x%08X "
				"exp=0x%08X %s", (unsigned int)frameIndex, (int)bx, (int)by,
				(unsigned int)blendSample, (unsigned int)blendExpected,
				blendPass ? "PASS" : "FAIL");
		}

		bool probePass = true;
		if (m_fragCoordProbe)
		{
			// Expected (if WPOS is window coords with gl_FragCoord semantics):
			// depth = 0.25/0.5/0.75 -> R=B=64/128/191, w=1 -> G=255.
			static const int32_t probeYs[3] = { 100, 272, 460 };
			static const uint32_t probeExpected[3] =
			{
				0xFF40FF40u, 0xFF80FF80u, 0xFFBFFFBFu
			};
			probePass = true;
			for (int32_t i = 0; i < 3; i++)
			{
				const uint32_t sample = sampleDisplayPixel(base, strideBytes,
					width / 2, (probeYs[i] * height) / 544);
				const bool ok = maxChannelDiff(sample, probeExpected[i]) <= 24;
				probePass = probePass && ok;
				getLog().info("gl2_test: READBACK frame=%u WPOS[%d] got=0x%08X exp=0x%08X %s",
					(unsigned int)frameIndex, (int)i, (unsigned int)sample,
					(unsigned int)probeExpected[i], ok ? "PASS" : "FAIL");
			}
		}

		const uint32_t corners[4] = { cornerTl, cornerTr, cornerBl, cornerBr };
		const char *cornerNames[4] = { "tl", "tr", "bl", "br" };
		bool cornersMatch = true;
		int32_t badCorner = -1;
		for (int32_t i = 0; i < 4; i++)
		{
			if (maxChannelDiff(corners[i], clearColor) > kg_readbackTolerance)
			{
				cornersMatch = false;
				badCorner = i;
				break;
			}
		}

		const bool centreDiffers = maxChannelDiff(centre, clearColor) > kg_readbackTolerance;
		const bool geometrySeen = (gridHits >= 1);
		bool fboPass = true;
		if (m_fboTest)
		{
			/* The FBO texture was cleared magenta and is sampled on a quad in the top-left
			 * area; verify that pixel (width/8, height/8) is the expected magenta. */
			const uint32_t fboSample = sampleDisplayPixel(base, strideBytes,
				width / 8, height / 8);
			fboPass = maxChannelDiff(fboSample, 0xFFFF00FFu) <= 32;
			getLog().info("gl2_test: FBOTEST frame=%u sample(0x%08X)=0x%08X exp=0xFFFF00FF %s",
				(unsigned int)frameIndex, (unsigned int)fboSample,
				(unsigned int)fboSample, fboPass ? "PASS" : "FAIL");
		}
		// Native GL_POINTS modes (gl2_points / gl2_pointsonly): gl_PointSize = 120 disks
		// intentionally cover the screen centre and corners, so the generic scene rules
		// (clear corners, non-clear centre) cannot apply. Validate the point coverage itself:
		// the three 120 px disks at NDC (0,0), (0.9,-0.9), (0,0.9) must be white and sized
		// correctly (centre/br/top areas), and the isolated mode must not paint the whole
		// screen. White-disk area ~= pi*60^2*coverage per point; these bounds allow the
		// expected edge softness.
		const bool pointsMode = (m_pointsProbe || m_pointsOnlyProbe);
		bool pointsPass = true;
		if (m_pointsOnlyProbe)
		{
			pointsPass = pointCentreArea > 5000 && pointBrArea > 5000 &&
				pointTopArea > 5000 && pointWhiteTotal < 60000;
		}
		else if (m_pointsProbe)
		{
			pointsPass = pointCentreArea > 5000 && pointBrArea > 5000 &&
				pointWhiteTotal < 45000;
		}
		if (pointsMode)
		{
			getLog().info("gl2_test: POINTTEST frame=%u centreArea=%d brArea=%d topArea=%d "
				"white=%d %s", (unsigned int)frameIndex, (int)pointCentreArea,
				(int)pointBrArea, (int)pointTopArea, (int)pointWhiteTotal,
				pointsPass ? "PASS" : "FAIL");
		}
		const bool framePass = pointsMode ? pointsPass
			: (cornersMatch && (m_blendTest ? blendPass
				: ((m_fragCoordProbe || m_discardTest) || (centreDiffers && geometrySeen))));
		const bool pass = framePass && probePass && fboPass && mixedPass && discardPass;

		char criterion[192];
		if (pass)
		{
			snprintf(criterion, sizeof(criterion),
				"corners=clear(0x%08X) centre=0x%08X differs, grid_hits=%d",
				(unsigned int)clearColor, (unsigned int)centre, (int)gridHits);
		}
		else if (pointsMode)
		{
			snprintf(criterion, sizeof(criterion),
				"native points centreArea=%d brArea=%d topArea=%d white=%d "
				"(need centres >5000, isolated white<60000)",
				(int)pointCentreArea, (int)pointBrArea, (int)pointTopArea,
				(int)pointWhiteTotal);
		}
		else if (!cornersMatch)
		{
			snprintf(criterion, sizeof(criterion),
				"corner %s=0x%08X not clear 0x%08X (tolerance %d)",
				cornerNames[badCorner], (unsigned int)corners[badCorner],
				(unsigned int)clearColor, kg_readbackTolerance);
		}
		else if (!centreDiffers)
		{
			snprintf(criterion, sizeof(criterion),
				"centre=0x%08X equals clear 0x%08X (tolerance %d)",
				(unsigned int)centre, (unsigned int)clearColor, kg_readbackTolerance);
		}
		else
		{
			snprintf(criterion, sizeof(criterion),
				"no geometry hit: grid_hits=0 (need channel > %d above clear 0x%08X)",
				kg_readbackGeometryThreshold, (unsigned int)clearColor);
		}

		if (m_blendTest && !blendPass)
		{
			snprintf(criterion, sizeof(criterion),
				"blend quad=0x%08X expected 0x%08X (tolerance %d)",
				(unsigned int)blendSample, (unsigned int)blendExpected,
				kg_readbackTolerance);
		}
		if (m_discardTest && !discardPass)
		{
			snprintf(criterion, sizeof(criterion),
				"discard left=0x%08X exp 0xFF00FF00 right=0x%08X exp clear 0x%08X",
				(unsigned int)discardLeft, (unsigned int)discardRight,
				(unsigned int)clearColor);
		}

		getLog().info("gl2_test: READBACK RESULT: %s (%s)", pass ? "PASS" : "FAIL", criterion);

		if (sgxlGetLastError() == SGXL_ERROR_BACKEND)
		{
			getLog().info("gl2_test: READBACK note: sgxlGetLastError=SGXL_ERROR_BACKEND (no GPU render backend installed yet), FAIL is expected until the production IBackend is installed");
		}

		getLog().info("gl2_test: READBACK note: display buffer is uncached CDRAM, so this CPU read is coherent with the GPU-written pixels");

		/* GL readback path: logs a 1x1 glReadPixels from the presented frame; any GL
		 * error it reports is consumed here and not counted as an unexpected draw
		 * error. */
		for (int32_t i = 0; i < 4 && glGetError() != GL_NO_ERROR; i++)
		{
		}
		GLubyte readPixel[4] = { 0, 0, 0, 0 };
		glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, readPixel);
		const GLenum readPixelsError = glGetError();
		getLog().info("gl2_test: READBACK frame=%u: glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE)=0x%02X%02X%02X%02X glGetError=0x%04X (fallback path)",
			(unsigned int)frameIndex, (unsigned int)readPixel[0], (unsigned int)readPixel[1],
			(unsigned int)readPixel[2], (unsigned int)readPixel[3],
			(unsigned int)readPixelsError);
	}

// FBO depth-attachment self-test (ux0:data/sgxl_gl2_fbodepth.txt): renders into an off-screen
// 256x256 colour texture with a depth renderbuffer attached, using a depth-tested draw, then
// reads colour AND glReadPixels(GL_DEPTH_COMPONENT) back through the framebuffer. Validates that
// the FBO has its own depth surface (clear, test, write, readback) instead of the display one.
void Gl2TestApp::runFboDepthSelfTest(void)
{
	if (!m_fboDepthTest || m_fboDepthPhase >= 2)
	{
		return;
	}
	if (m_fboDepthPhase == 0)
	{
		// Phase A (first frame): create an FBO with a colour texture and a depth renderbuffer,
		// clear it (blue + depth 0.5) and read colour/depth back. Multiple kicks in one frame are
		// limited by the frame submit gate, so clear #2 happens in the next frame.
		while (glGetError() != GL_NO_ERROR) {}
		static uint8_t fboDepthPixels[256 * 256 * 4];
		memset(fboDepthPixels, 0, sizeof(fboDepthPixels));
		glGenTextures(1, &m_fboDepthTexture);
		glBindTexture(GL_TEXTURE_2D, m_fboDepthTexture);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 256, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			fboDepthPixels);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glBindTexture(GL_TEXTURE_2D, 0);
		glGenRenderbuffers(1, &m_fboDepthRenderbuffer);
		glBindRenderbuffer(GL_RENDERBUFFER, m_fboDepthRenderbuffer);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, 256, 256);
		glGenFramebuffers(1, &m_fboDepthFramebuffer);
		glBindFramebuffer(GL_FRAMEBUFFER, m_fboDepthFramebuffer);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
			m_fboDepthTexture, 0);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER,
			m_fboDepthRenderbuffer);
		// Re-bind after the attachments exist so the backend recreates the framebuffer with its
		// colour surface resolved (the initial bind happened on an empty framebuffer).
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glBindFramebuffer(GL_FRAMEBUFFER, m_fboDepthFramebuffer);
		m_fboDepthStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
		glViewport(0, 0, 256, 256);
		glDisable(GL_DEPTH_TEST);
		glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
		glClearDepth(0.5f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		sgxlDebugFlushFrame();
		sgxlDebugWaitIdle();
		glReadPixels(128, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, m_fboDepthColourA);
		const GLenum colourError = glGetError();
		glReadPixels(128, 128, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &m_fboDepthDepthA);
		const GLenum depthError = glGetError();
		m_fboDepthErrorA = (uint32_t)colourError | ((uint32_t)depthError << 16u);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		m_fboDepthPhase = 1;
		return;
	}
	// Phase B (next frame): the FBO depth surface still holds 0.5 from phase A. Clear depth to
	// 0.75 and read it back: the new value must be visible (per-FBO depth surface, not a stale
	// display-sized one), then clean up.
	glBindFramebuffer(GL_FRAMEBUFFER, m_fboDepthFramebuffer);
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_ALWAYS);
	glDepthMask(GL_TRUE);
	glViewport(0, 0, 256, 256);
	glClearDepth(0.75f);
	glClear(GL_DEPTH_BUFFER_BIT);
	sgxlDebugFlushFrame();
	sgxlDebugWaitIdle();
	float depthB = -1.0f;
	glReadPixels(128, 128, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &depthB);
	const GLenum depthErrorB = glGetError();
	glDisable(GL_DEPTH_TEST);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glViewport(0, 0, kg_displayWidth, kg_displayHeight);
	glDeleteFramebuffers(1, &m_fboDepthFramebuffer);
	glDeleteRenderbuffers(1, &m_fboDepthRenderbuffer);
	glDeleteTextures(1, &m_fboDepthTexture);
	m_fboDepthPhase = 2;
	const bool colourOk = m_fboDepthColourA[0] <= 8 && m_fboDepthColourA[1] <= 8 &&
		m_fboDepthColourA[2] >= 247;
	const bool depthOkA = m_fboDepthDepthA > 0.45f && m_fboDepthDepthA < 0.55f;
	const bool depthOkB = depthB > 0.70f && depthB < 0.80f;
	const bool pass = m_fboDepthStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE && colourOk &&
		depthOkA && depthOkB && m_fboDepthErrorA == 0 && depthErrorB == 0;
	getLog().info("gl2_test: FBODEPTHTEST status=0x%04X colour=%02X%02X%02X depthA=%.4f "
		"depthB=%.4f colourErr=0x%04X depthErr=0x%04X/0x%04X %s",
		(unsigned)m_fboDepthStatus, (unsigned)m_fboDepthColourA[0],
		(unsigned)m_fboDepthColourA[1], (unsigned)m_fboDepthColourA[2],
		(double)m_fboDepthDepthA, (double)depthB,
		(unsigned)(m_fboDepthErrorA & 0xFFFFu), (unsigned)(m_fboDepthErrorA >> 16u),
		(unsigned)depthErrorB, pass ? "PASS" : "FAIL");
}

// GL_RED / GL_R8 single-channel texture + FBO colour-target self-test
// (flag ux0:data/sgxl_gl2_glred.txt).
//
// sgxl stores GL_RED/GL_R8 in native GXM U8_R (1 byte per texel, LINEAR): uploads store the
// R byte directly, sampling returns R in the red channel with G=B=0/A=1, and FBO colour
// targets use the U8_R render-target path. The test:
//   1. uploads a GL_R8 texture with glTexImage2D (band 0x40/0x80) and updates its right half
//      with a partial glTexSubImage2D (0x90);
//   2. uploads a GL_RED texture with glTexImage2D(NULL) + full glTexSubImage2D (0xC0/0xFF);
//   3. attaches a GL_RED 64x64 texture to one FBO and a GL_R8 32x32 texture to a second FBO and
//      checks both report GL_FRAMEBUFFER_COMPLETE;
//   4. renders a full-screen quad sampling each source texture into the GL_RED FBO (writing the
//      sampled RGBA unchanged, so the readback proves R-channel sampling plus G=B=0/A=1), reads
//      the target back with glReadPixels(GL_RGBA), and finally samples the rendered GL_RED
//      target into the GL_R8 target and reads that back too (FBO-rendered GL_RED sampling).
// Rows of the patterns are identical, so the checks do not depend on FBO readback row
// orientation. The main scene's FBO/viewport/VBO/attribute state is restored afterwards.
void Gl2TestApp::runGlRedSelfTest(void)
{
	static const GLchar *const kVertexSource =
		"attribute vec2 aPosition;\n"
		"attribute vec2 aTexCoord;\n"
		"varying vec2 vTexCoord;\n"
		"void main()\n"
		"{\n"
		"	vTexCoord = aTexCoord;\n"
		"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
		"}\n";
	// Output the sampled RGBA directly: a GL_RED texture stored as A8B8G8R8 must sample as
	// (R, 0, 0, 1), which is what the SSAO target / lighting shaders rely on (.x).
	static const GLchar *const kFragmentSource =
		"precision mediump float;\n"
		"varying vec2 vTexCoord;\n"
		"uniform sampler2D uSrc;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = texture2D(uSrc, vTexCoord);\n"
		"}\n";
	static const GLfloat kQuad[16] = {
		-1.0f, -1.0f, 0.0f, 0.0f,
		 1.0f, -1.0f, 1.0f, 0.0f,
		 1.0f,  1.0f, 1.0f, 1.0f,
		-1.0f,  1.0f, 0.0f, 1.0f
	};
	static uint8_t patternA[8u * 8u];
	static uint8_t patternB[8u * 8u];
	static uint8_t patternAUpdate[4u * 8u];
	static uint8_t readback[64u * 64u * 4u];
	for (uint32_t y = 0u; y < 8u; y++)
	{
		for (uint32_t x = 0u; x < 8u; x++)
		{
			patternA[y * 8u + x] = x < 4u ? 0x40u : 0x80u;
			patternB[y * 8u + x] = x < 4u ? 0xC0u : 0xFFu;
		}
	}
	for (uint32_t i = 0u; i < sizeof(patternAUpdate); i++)
	{
		patternAUpdate[i] = 0x90u;
	}
	while (glGetError() != GL_NO_ERROR) {}
	GLuint srcA = 0u, srcB = 0u, targetRed = 0u, targetR8 = 0u;
	GLuint fboRed = 0u, fboR8 = 0u, program = 0u, vbo = 0u;
	GLuint vs = 0u, fs = 0u;
	GLuint fboRedStatus = 0u, fboR8Status = 0u;
	GLint vsStatus = 0, fsStatus = 0, linkStatus = 0;
	GLenum uploadError = GL_NO_ERROR;
	GLenum setupError = GL_NO_ERROR;
	GLenum readErrorA = GL_NO_ERROR, readErrorB = GL_NO_ERROR, readErrorC = GL_NO_ERROR;
	uint32_t mismatchesA = 0u, mismatchesB = 0u, mismatchesC = 0u;
	uint32_t firstA = 0u, firstB = 0u, firstC = 0u;
	uint8_t firstPixelA[4] = { 0u, 0u, 0u, 0u };
	uint8_t firstPixelB[4] = { 0u, 0u, 0u, 0u };
	uint8_t firstPixelC[4] = { 0u, 0u, 0u, 0u };

	// --- source textures: GL_R8 (glTexImage2D data + partial glTexSubImage2D) and GL_RED ---
	glGenTextures(1, &srcA);
	glBindTexture(GL_TEXTURE_2D, srcA);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, 8, 8, 0, GL_RED, GL_UNSIGNED_BYTE, patternA);
	glTexSubImage2D(GL_TEXTURE_2D, 0, 4, 0, 4, 8, GL_RED, GL_UNSIGNED_BYTE,
		patternAUpdate);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glGenTextures(1, &srcB);
	glBindTexture(GL_TEXTURE_2D, srcB);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, 8, 8, 0, GL_RED, GL_UNSIGNED_BYTE, 0);
	glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 8, 8, GL_RED, GL_UNSIGNED_BYTE, patternB);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	uploadError |= glGetError();

	// --- render targets: GL_RED 64x64 (render/readback) and GL_R8 32x32 (completeness) ------
	glGenTextures(1, &targetRed);
	glBindTexture(GL_TEXTURE_2D, targetRed);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, 64, 64, 0, GL_RED, GL_UNSIGNED_BYTE, 0);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glGenTextures(1, &targetR8);
	glBindTexture(GL_TEXTURE_2D, targetR8);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, 32, 32, 0, GL_RED, GL_UNSIGNED_BYTE, 0);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glGenFramebuffers(1, &fboRed);
	glBindFramebuffer(GL_FRAMEBUFFER, fboRed);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, targetRed, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, fboRed);
	fboRedStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
	glGenFramebuffers(1, &fboR8);
	glBindFramebuffer(GL_FRAMEBUFFER, fboR8);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, targetR8, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, fboR8);
	fboR8Status = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
	uploadError |= glGetError();

	// --- quiet program/VBO setup (only failure details are logged) -------------------------
	vs = glCreateShader(GL_VERTEX_SHADER);
	fs = glCreateShader(GL_FRAGMENT_SHADER);
	glShaderSource(vs, 1, &kVertexSource, 0);
	glShaderSource(fs, 1, &kFragmentSource, 0);
	glCompileShader(vs);
	glCompileShader(fs);
	glGetShaderiv(vs, GL_COMPILE_STATUS, &vsStatus);
	glGetShaderiv(fs, GL_COMPILE_STATUS, &fsStatus);
	program = glCreateProgram();
	if (program != 0u)
	{
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		glBindAttribLocation(program, 0, "aPosition");
		glBindAttribLocation(program, 1, "aTexCoord");
		glLinkProgram(program);
		glGetProgramiv(program, GL_LINK_STATUS, &linkStatus);
	}
	GLint posLoc = program != 0u ? glGetAttribLocation(program, "aPosition") : -1;
	GLint texLoc = program != 0u ? glGetAttribLocation(program, "aTexCoord") : -1;
	GLint srcLoc = program != 0u ? glGetUniformLocation(program, "uSrc") : -1;
	glGenBuffers(1, &vbo);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, sizeof(kQuad), kQuad, GL_STATIC_DRAW);
	setupError = glGetError();

	const bool canRender = program != 0u && linkStatus != 0 &&
		fboRedStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE &&
		fboR8Status == (GLuint)GL_FRAMEBUFFER_COMPLETE;
	auto renderAndRead = [&](GLuint destFbo, uint32_t size, GLuint sourceTexture,
		uint8_t leftR, uint8_t rightR,
		GLenum *outReadError, uint32_t *outMismatches, uint32_t *outFirst,
		uint8_t outFirstPixel[4])
	{
		*outReadError = GL_NO_ERROR;
		*outMismatches = 0u;
		if (!canRender)
		{
			return;
		}
		glBindFramebuffer(GL_FRAMEBUFFER, destFbo);
		glViewport(0, 0, (GLsizei)size, (GLsizei)size);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_CULL_FACE);
		glDisable(GL_SCISSOR_TEST);
		glUseProgram(program);
		if (srcLoc >= 0)
		{
			glUniform1i(srcLoc, 0);
		}
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, sourceTexture);
		glBindBuffer(GL_ARRAY_BUFFER, vbo);
		if (posLoc >= 0)
		{
			glEnableVertexAttribArray((GLuint)posLoc);
			glVertexAttribPointer((GLuint)posLoc, 2, GL_FLOAT, GL_FALSE,
				(GLsizei)(4 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
		}
		if (texLoc >= 0)
		{
			glEnableVertexAttribArray((GLuint)texLoc);
			glVertexAttribPointer((GLuint)texLoc, 2, GL_FLOAT, GL_FALSE,
				(GLsizei)(4 * sizeof(GLfloat)),
				reinterpret_cast<const void *>(2 * sizeof(GLfloat)));
		}
		glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
		sgxlDebugFlushFrame();
		sgxlDebugWaitIdle();
		memset(readback, 0, sizeof(readback));
		glBindFramebuffer(GL_READ_FRAMEBUFFER, destFbo);
		glReadPixels(0, 0, (GLsizei)size, (GLsizei)size, GL_RGBA, GL_UNSIGNED_BYTE,
			readback);
		*outReadError = glGetError();
		for (uint32_t y = 0u; y < size; y++)
		{
			for (uint32_t x = 0u; x < size; x++)
			{
				const uint8_t *pixel = &readback[(y * size + x) * 4u];
				const uint8_t expectedR = (x < size / 2u) ? leftR : rightR;
				const int dr = (int)pixel[0] - (int)expectedR;
				if (dr < -2 || dr > 2 || pixel[1] > 2u || pixel[2] > 2u ||
					pixel[3] < 253u)
				{
					if ((*outMismatches) == 0u)
					{
						*outFirst = y * size + x;
						outFirstPixel[0] = pixel[0];
						outFirstPixel[1] = pixel[1];
						outFirstPixel[2] = pixel[2];
						outFirstPixel[3] = pixel[3];
					}
					(*outMismatches)++;
				}
			}
		}
	};
	// Pass A: GL_R8 source (glTexImage2D band 0x40/0x80 + partial glTexSubImage2D -> 0x90)
	// rendered into the GL_RED target. Pass B: GL_RED source (glTexImage2D(NULL) + full
	// glTexSubImage2D band 0xC0/0xFF). Pass C samples the rendered GL_RED target itself into
	// the GL_R8 target (FBO-rendered GL_RED sampling + GL_R8 render target + readback).
	renderAndRead(fboRed, 64u, srcA, 0x40u, 0x90u, &readErrorA, &mismatchesA, &firstA,
		firstPixelA);
	renderAndRead(fboRed, 64u, srcB, 0xC0u, 0xFFu, &readErrorB, &mismatchesB, &firstB,
		firstPixelB);
	renderAndRead(fboR8, 32u, targetRed, 0xC0u, 0xFFu, &readErrorC, &mismatchesC, &firstC,
		firstPixelC);

	// --- restore the main scene's state and free the test objects -------------------------
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
	glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, 0);
	glUseProgram(0);
	if (posLoc >= 0)
	{
		glDisableVertexAttribArray((GLuint)posLoc);
	}
	if (texLoc >= 0)
	{
		glDisableVertexAttribArray((GLuint)texLoc);
	}
	glDisableVertexAttribArray(0);
	glDisableVertexAttribArray(1);
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	if (vbo != 0u) { glDeleteBuffers(1, &vbo); }
	if (program != 0u) { glDeleteProgram(program); }
	if (vs != 0u) { glDeleteShader(vs); }
	if (fs != 0u) { glDeleteShader(fs); }
	if (fboRed != 0u) { glDeleteFramebuffers(1, &fboRed); }
	if (fboR8 != 0u) { glDeleteFramebuffers(1, &fboR8); }
	if (targetRed != 0u) { glDeleteTextures(1, &targetRed); }
	if (targetR8 != 0u) { glDeleteTextures(1, &targetR8); }
	if (srcA != 0u) { glDeleteTextures(1, &srcA); }
	if (srcB != 0u) { glDeleteTextures(1, &srcB); }
	restoreMainVertexState();

	const bool pass = uploadError == GL_NO_ERROR && setupError == GL_NO_ERROR &&
		fboRedStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE &&
		fboR8Status == (GLuint)GL_FRAMEBUFFER_COMPLETE &&
		vsStatus != 0 && fsStatus != 0 && linkStatus != 0 &&
		readErrorA == GL_NO_ERROR && readErrorB == GL_NO_ERROR &&
		readErrorC == GL_NO_ERROR && mismatchesA == 0u && mismatchesB == 0u &&
		mismatchesC == 0u;
	getLog().info("gl2_test: GLREDTEST fboRed=0x%04X fboR8=0x%04X shader=%d/%d/%d "
		"uploadErr=0x%04X setupErr=0x%04X readErr=0x%04X/0x%04X/0x%04X "
		"mismatch=%u/%u/%u %s",
		(unsigned)fboRedStatus, (unsigned)fboR8Status, (int)vsStatus, (int)fsStatus,
		(int)linkStatus, (unsigned)uploadError, (unsigned)setupError,
		(unsigned)readErrorA, (unsigned)readErrorB, (unsigned)readErrorC,
		(unsigned)mismatchesA, (unsigned)mismatchesB, (unsigned)mismatchesC,
		pass ? "PASS" : "FAIL");
	getLog().info("gl2_test: READBACK RESULT: %s (GL_RED/GL_R8 FBO R channel)",
		pass ? "PASS" : "FAIL");
	if (!pass)
	{
		// Failure-only detail: first mismatching pixel per pass (A: source GL_R8 0x40/0x90;
		// B: source GL_RED 0xC0/0xFF; C: rendered GL_RED target 0xC0/0xFF; G=B=0, A=255).
		getLog().info("gl2_test: GLREDTEST detail A first=%u px=%02X%02X%02X%02X "
			"B first=%u px=%02X%02X%02X%02X C first=%u px=%02X%02X%02X%02X",
			(unsigned)firstA, (unsigned)firstPixelA[0], (unsigned)firstPixelA[1],
			(unsigned)firstPixelA[2], (unsigned)firstPixelA[3], (unsigned)firstB,
			(unsigned)firstPixelB[0], (unsigned)firstPixelB[1],
			(unsigned)firstPixelB[2], (unsigned)firstPixelB[3], (unsigned)firstC,
			(unsigned)firstPixelC[0], (unsigned)firstPixelC[1],
			(unsigned)firstPixelC[2], (unsigned)firstPixelC[3]);
	}
}

// vglTexImageDepthBuffer / vglGetGxmTexture self-test (flag ux0:data/sgxl_gl2_depthalias.txt).
//
// sgxl implements VitaGL's depth alias as a real GL_RGBA16F texture (R = depth, G/B = 0,
// A = 1) refreshed from the source framebuffer's depth surface when rendering leaves that
// framebuffer. The test:
//   1. renders an FBO A (64x64 RGBA8 colour + depth attachment) with a two-value pattern:
//      clear colour/depth 0.25 (bottom half), then draws the top half with colour 0.75 and
//      clip z = 0.5 (window depth 0.75);
//   2. binds a texture while FBO A is current, runs the VitaGL init sequence
//      (glTexImage2D 1x1 + vglFree(vglGetTexDataPointer) + vglTexImageDepthBuffer) and checks
//      that the FBO has no GL error and that vglGetGxmTexture returns a descriptor matching
//      sgxlGetTextureDesc for the bound alias;
//   3. binds FBO B (switching away from FBO A triggers the depth refresh), draws a quad that
//      samples the alias R and FBO A's colour texture R with the same UV into (R,G,0,1), and
//      reads FBO B back. The alias depth must be 0.25/0.75 and must agree with the source
//      colour at every pixel (R == G), which proves both the depth values and that the alias
//      row order matches the FBO colour texture that the SSAO shaders pair it with;
//   4. also checks vglGetGxmTexture(GL_TEXTURE_CUBE_MAP) is non-null and an invalid target
//      returns NULL with GL_INVALID_ENUM.
// The FBO colour readback's own vertical orientation cancels out because R and G are sampled
// with the same UV and compared per readback pixel.
void Gl2TestApp::runDepthAliasSelfTest(void)
{
	static const GLchar *const kFillVertexSource =
		"attribute vec2 aPosition;\n"
		"uniform float uZ;\n"
		"void main()\n"
		"{\n"
		"	gl_Position = vec4(aPosition, uZ, 1.0);\n"
		"}\n";
	static const GLchar *const kFillFragmentSource =
		"precision mediump float;\n"
		"uniform vec4 uColor;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = uColor;\n"
		"}\n";
	// Raw Cg vertex stage pairs with the raw Cg fragment stage (the translator rejects a
	// GLSL/Cg stage mix); the fragment depth fetch is the raw-Cg `tex2D<float>` query.
	static const GLchar *const kSampleVertexSource =
		"void main(float2 aPosition, float2 aTexCoord, "
		"float2 out vTexCoord : TEXCOORD0, float4 out gl_Position : POSITION)\n"
		"{\n"
		"	vTexCoord = aTexCoord;\n"
		"	gl_Position = float4(aPosition, 0.0f, 1.0f);\n"
		"}\n";
	// The depth alias is GXM DF32M/F32M_R (1 component), so sampling it must use the
	// raw-Cg 1-component query `tex2D<float>` (matching VitaGL's `ssao.frag`). A GLSL
	// `texture2D` vector query is an invalid 4-component query on a 1-component texture.
	static const GLchar *const kSampleFragmentSource =
		"uniform sampler2D uDepth : TEXUNIT0;\n"
		"uniform sampler2D uColor : TEXUNIT1;\n"
		"float4 main(float2 vTexCoord : TEXCOORD0)\n"
		"{\n"
		"	float d = tex2D<float>(uDepth, vTexCoord);\n"
		"	float4 c = tex2D(uColor, vTexCoord);\n"
		"	return float4(d, c.x, 0.0f, 1.0f);\n"
		"}\n";
	static const GLfloat kTopHalf[12] = {
		-1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f,
		-1.0f, 0.0f, 1.0f, 1.0f, -1.0f, 1.0f
	};
	static const GLfloat kFullscreen[24] = {
		-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,
		 1.0f,  1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 0.0f, 0.0f,
		 1.0f,  1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1.0f
	};
	const int kSize = 64;
	const uint32_t totalPixels = (uint32_t)(kSize * kSize);
	static uint8_t readback[kSize * kSize * 4];
	GLuint colorA = 0u, colorB = 0u, depthAliasTexture = 0u, depthRb = 0u;
	GLuint fboA = 0u, fboB = 0u;
	GLuint fillVs = 0u, fillFs = 0u, fillProgram = 0u;
	GLuint sampleVs = 0u, sampleFs = 0u, sampleProgram = 0u;
	GLuint fboAStatus = 0u, fboBStatus = 0u;
	bool programsOk = true;

	while (glGetError() != GL_NO_ERROR) { }

	auto compilePair = [this](const GLchar *vsSource, const GLchar *fsSource,
		const char *attrib0, const char *attrib1, GLuint *outProgram, GLuint *outVs,
		GLuint *outFs, bool cgPair = false) -> bool
	{
		GLuint vs = glCreateShader(cgPair ? GL_CG_VERTEX_SHADER_EXT : GL_VERTEX_SHADER);
		GLuint fs = glCreateShader(cgPair ? GL_CG_FRAGMENT_SHADER_EXT
			: GL_FRAGMENT_SHADER);
		if (vs == 0u || fs == 0u)
		{
			return false;
		}
		const GLchar *const vsrc[1] = { vsSource };
		const GLchar *const fsrc[1] = { fsSource };
		glShaderSource(vs, 1, vsrc, 0);
		glCompileShader(vs);
		glShaderSource(fs, 1, fsrc, 0);
		glCompileShader(fs);
		GLint status = 0;
		glGetShaderiv(vs, GL_COMPILE_STATUS, &status);
		if (status == 0)
		{
			GLchar vlog[512] = { 0 };
			glGetShaderInfoLog(vs, (GLsizei)sizeof(vlog), 0, vlog);
			getLog().info("gl2_test: DEPTHALIAS fill/sample VS compile failed: %s", vlog);
			glDeleteShader(vs);
			glDeleteShader(fs);
			return false;
		}
		glGetShaderiv(fs, GL_COMPILE_STATUS, &status);
		if (status == 0)
		{
			GLchar flog[512] = { 0 };
			glGetShaderInfoLog(fs, (GLsizei)sizeof(flog), 0, flog);
			getLog().info("gl2_test: DEPTHALIAS fill/sample FS compile failed: %s", flog);
			glDeleteShader(vs);
			glDeleteShader(fs);
			return false;
		}
		GLuint program = glCreateProgram();
		if (program == 0u)
		{
			glDeleteShader(vs);
			glDeleteShader(fs);
			return false;
		}
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		if (attrib0 != 0)
		{
			glBindAttribLocation(program, 0, attrib0);
		}
		if (attrib1 != 0)
		{
			glBindAttribLocation(program, 1, attrib1);
		}
		glLinkProgram(program);
		glGetProgramiv(program, GL_LINK_STATUS, &status);
		if (status == 0)
		{
			GLchar plog[512] = { 0 };
			glGetProgramInfoLog(program, (GLsizei)sizeof(plog), 0, plog);
			getLog().info("gl2_test: DEPTHALIAS fill/sample link failed: %s", plog);
			glDeleteProgram(program);
			glDeleteShader(vs);
			glDeleteShader(fs);
			return false;
		}
		*outProgram = program;
		*outVs = vs;
		*outFs = fs;
		return true;
	};

	// --- programs -----------------------------------------------------------------------------
	programsOk = compilePair(kFillVertexSource, kFillFragmentSource, "aPosition", 0,
		&fillProgram, &fillVs, &fillFs);
	if (programsOk)
	{
		programsOk = compilePair(kSampleVertexSource, kSampleFragmentSource, "aPosition",
			"aTexCoord", &sampleProgram, &sampleVs, &sampleFs, true);
	}
	GLint fillZLoc = fillProgram != 0u ? glGetUniformLocation(fillProgram, "uZ") : -1;
	GLint fillColorLoc = fillProgram != 0u ? glGetUniformLocation(fillProgram, "uColor") : -1;
	GLint sampleDepthLoc = sampleProgram != 0u ? glGetUniformLocation(sampleProgram, "uDepth") : -1;
	GLint sampleColorLoc = sampleProgram != 0u ? glGetUniformLocation(sampleProgram, "uColor") : -1;

	// --- FBO A (source: colour + depth) and FBO B (target) -----------------------------------
	glGenTextures(1, &colorA);
	glBindTexture(GL_TEXTURE_2D, colorA);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, kSize, kSize, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glGenTextures(1, &colorB);
	glBindTexture(GL_TEXTURE_2D, colorB);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, kSize, kSize, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glGenRenderbuffers(1, &depthRb);
	glBindRenderbuffer(GL_RENDERBUFFER, depthRb);
	glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, kSize, kSize);
	glGenFramebuffers(1, &fboA);
	glGenFramebuffers(1, &fboB);
	glBindFramebuffer(GL_FRAMEBUFFER, fboA);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorA, 0);
	glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthRb);
	fboAStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
	glBindFramebuffer(GL_FRAMEBUFFER, fboB);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorB, 0);
	fboBStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);

	// --- fill FBO A: bottom half 0.25, top half colour+depth 0.75 -----------------------------
	glBindFramebuffer(GL_FRAMEBUFFER, fboA);
	glViewport(0, 0, kSize, kSize);
	glDisable(GL_BLEND);
	glDisable(GL_CULL_FACE);
	glDisable(GL_SCISSOR_TEST);
	glDisable(GL_STENCIL_TEST);
	glDisable(GL_ALPHA_TEST);
	glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_ALWAYS);
	glDepthMask(GL_TRUE);
	glClearColor(0.25f, 0.0f, 0.0f, 1.0f);
	glClearDepthf(0.25f);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	if (programsOk)
	{
		glUseProgram(fillProgram);
		if (fillZLoc >= 0) { glUniform1f(fillZLoc, 0.5f); }
		if (fillColorLoc >= 0) { glUniform4f(fillColorLoc, 0.75f, 0.0f, 0.0f, 1.0f); }
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, kTopHalf);
		glDrawArrays(GL_TRIANGLES, 0, 6);
		glDisableVertexAttribArray(0);
	}
	const GLenum fillError = glGetError();

	// --- depth alias through the VitaGL init sequence -----------------------------------------
	GLuint aliasTextureName = 0u;
	glActiveTexture(GL_TEXTURE0);
	glGenTextures(1, &depthAliasTexture);
	glBindTexture(GL_TEXTURE_2D, depthAliasTexture);
	aliasTextureName = depthAliasTexture;
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
	vglFree(vglGetTexDataPointer(GL_TEXTURE_2D));
	vglTexImageDepthBuffer(GL_TEXTURE_2D);
	const GLenum aliasError = glGetError();
	// Sampling the alias with NEAREST (the SSAO shaders use the default filter; this test
	// isolates the alias/orientation contract from mip/filter choices).
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

	// --- vglGetGxmTexture descriptor view ------------------------------------------------------
	SgxlTextureDesc *descriptor = sgxlGetTextureDesc(GL_TEXTURE_2D);
	SceGxmTexture *gxmView = vglGetGxmTexture(GL_TEXTURE_2D);
	bool viewOk = (gxmView != 0 && descriptor != 0 &&
		memcmp(gxmView->controlWords, descriptor->controlWords, sizeof(gxmView->controlWords))
			== 0);
	SceGxmTexture *cubeView = vglGetGxmTexture(GL_TEXTURE_CUBE_MAP);
	const bool cubeViewOk = (cubeView != 0);
	while (glGetError() != GL_NO_ERROR) { }
	SceGxmTexture *invalidView = vglGetGxmTexture((GLenum)0x1234u);
	const GLenum invalidTargetError = glGetError();
	const bool invalidTargetOk = (invalidView == 0 && invalidTargetError == GL_INVALID_ENUM);
	while (glGetError() != GL_NO_ERROR) { }
	viewOk = viewOk && cubeViewOk && invalidTargetOk;

	// --- switch to FBO B (refreshes the alias), sample alias + source colour ------------------
	glBindFramebuffer(GL_FRAMEBUFFER, fboB);
	glViewport(0, 0, kSize, kSize);
	glDisable(GL_DEPTH_TEST);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glClear(GL_COLOR_BUFFER_BIT);
	if (programsOk)
	{
		glUseProgram(sampleProgram);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, aliasTextureName);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, colorA);
		if (sampleDepthLoc >= 0) { glUniform1i(sampleDepthLoc, 0); }
		if (sampleColorLoc >= 0) { glUniform1i(sampleColorLoc, 1); }
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glEnableVertexAttribArray(0);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, (GLsizei)(4 * sizeof(GLfloat)),
			kFullscreen);
		glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, (GLsizei)(4 * sizeof(GLfloat)),
			&kFullscreen[2]);
		glDrawArrays(GL_TRIANGLES, 0, 6);
		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
	}
	memset(readback, 0, sizeof(readback));
	glReadPixels(0, 0, kSize, kSize, GL_RGBA, GL_UNSIGNED_BYTE, readback);
	const GLenum readError = glGetError();

	uint32_t lowCount = 0u, highCount = 0u, otherCount = 0u, mismatchCount = 0u;
	uint32_t firstMismatch = 0u;
	uint8_t firstMismatchPixel[4] = { 0u, 0u, 0u, 0u };
	for (uint32_t i = 0u; i < totalPixels; i++)
	{
		const int red = (int)readback[i * 4u + 0u];
		const int green = (int)readback[i * 4u + 1u];
		if (red >= 60 && red <= 68)
		{
			lowCount++;
		}
		else if (red >= 187 && red <= 195)
		{
			highCount++;
		}
		else
		{
			otherCount++;
		}
		const int diff = red > green ? red - green : green - red;
		if (diff > 4)
		{
			if (mismatchCount == 0u)
			{
				firstMismatch = i;
				firstMismatchPixel[0] = readback[i * 4u + 0u];
				firstMismatchPixel[1] = readback[i * 4u + 1u];
				firstMismatchPixel[2] = readback[i * 4u + 2u];
				firstMismatchPixel[3] = readback[i * 4u + 3u];
			}
			mismatchCount++;
		}
	}

	// --- restore the main scene's state and free the test objects -----------------------------
	glUseProgram(0);
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
	glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
	glDisable(GL_DEPTH_TEST);
	glDisable(GL_BLEND);
	glDisable(GL_CULL_FACE);
	glDisable(GL_SCISSOR_TEST);
	glDepthFunc(GL_LESS);
	glDepthMask(GL_TRUE);
	glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2], kg_clearColor[3]);
	glClearDepthf(1.0f);
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	glBindRenderbuffer(GL_RENDERBUFFER, 0);
	if (fillProgram != 0u) { glDeleteProgram(fillProgram); }
	if (fillVs != 0u) { glDeleteShader(fillVs); }
	if (fillFs != 0u) { glDeleteShader(fillFs); }
	if (sampleProgram != 0u) { glDeleteProgram(sampleProgram); }
	if (sampleVs != 0u) { glDeleteShader(sampleVs); }
	if (sampleFs != 0u) { glDeleteShader(sampleFs); }
	if (fboA != 0u) { glDeleteFramebuffers(1, &fboA); }
	if (fboB != 0u) { glDeleteFramebuffers(1, &fboB); }
	if (depthRb != 0u) { glDeleteRenderbuffers(1, &depthRb); }
	if (depthAliasTexture != 0u) { glDeleteTextures(1, &depthAliasTexture); }
	if (colorA != 0u) { glDeleteTextures(1, &colorA); }
	if (colorB != 0u) { glDeleteTextures(1, &colorB); }
	restoreMainVertexState();

	const bool pass = programsOk && fboAStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE &&
		fboBStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE &&
		fillError == GL_NO_ERROR && aliasError == GL_NO_ERROR &&
		readError == GL_NO_ERROR && viewOk && lowCount >= totalPixels / 4u &&
		highCount >= totalPixels / 4u && mismatchCount <= 16u &&
		(otherCount + lowCount + highCount == totalPixels);
	getLog().info("gl2_test: DEPTHALIASTEST fbo=0x%04X/0x%04X prog=%d err=0x%04X/0x%04X/0x%04X "
		"view=%d badTarget=0x%04X low=%u high=%u other=%u mismatch=%u %s",
		(unsigned)fboAStatus, (unsigned)fboBStatus, programsOk ? 1 : 0, (unsigned)fillError,
		(unsigned)aliasError, (unsigned)readError, viewOk ? 1 : 0,
		(unsigned)invalidTargetError, (unsigned)lowCount, (unsigned)highCount,
		(unsigned)otherCount, (unsigned)mismatchCount, pass ? "PASS" : "FAIL");
	getLog().info("gl2_test: READBACK RESULT: %s (vglTexImageDepthBuffer depth alias + "
		"vglGetGxmTexture descriptor)", pass ? "PASS" : "FAIL");
	if (!pass)
	{
		getLog().info("gl2_test: DEPTHALIASTEST detail mismatch=%u first=%u px=%02X%02X%02X%02X "
			"low=%u high=%u other=%u viewOk=%d",
			(unsigned)mismatchCount, (unsigned)firstMismatch, (unsigned)firstMismatchPixel[0],
			(unsigned)firstMismatchPixel[1], (unsigned)firstMismatchPixel[2],
			(unsigned)firstMismatchPixel[3], (unsigned)lowCount, (unsigned)highCount,
			(unsigned)otherCount, viewOk ? 1 : 0);
	}
}

// GL_RG / GL_RG8 / GL_BGR upload + FBO colour target + readback self-test
// (flag ux0:data/sgxl_gl2_glrg.txt).
//
// GL_RG/GL_RG8 are A8B8G8R8-backed: GL_RG uploads expand to (R,G,0,1), sampling returns R in
// red and G in green with B=0/A=1, and the texture can be an FBO colour target on the
// A8B8G8R8 path. GL_BGR uploads expand B,G,R source bytes to the A8B8G8R8
// memory order R,G,B,1. The test:
//   1. uploads a GL_RG8 texture (glTexImage2D) and a GL_RG texture (glTexImage2D(NULL) +
//      glTexSubImage2D), a GL_BGR-internal GL_BGR texture, and a GL_RGB8 texture updated with
//      a GL_BGR glTexSubImage2D (source format from the upload request);
//   2. renders the GL_RG8 source into a GL_RG8 FBO colour target and checks RGBA readback
//      (R=0x40/G=0x80 on the left, R=0xC0/G=0x30 on the right, B=0, A=255), then samples the
//      rendered RG target, the unsized GL_RG source, the GL_BGR source and the GL_RGB8+BGR
//      update into an RGBA target (BGR expected as R=0x30/G=0x20/B=0x10 on the left);
//   3. reads the RG target back with GL_RG, GL_RG8, GL_RED, GL_R8 and GL_BGR and verifies
//      each channel selection.
// The main scene's FBO/viewport/VBO/attribute state is restored afterwards.
void Gl2TestApp::runGlRgSelfTest(void)
{
	static const GLchar *const kVertexSource =
		"attribute vec2 aPosition;\n"
		"attribute vec2 aTexCoord;\n"
		"varying vec2 vTexCoord;\n"
		"void main()\n"
		"{\n"
		"	vTexCoord = aTexCoord;\n"
		"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
		"}\n";
	static const GLchar *const kFragmentSource =
		"precision mediump float;\n"
		"varying vec2 vTexCoord;\n"
		"uniform sampler2D uSrc;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = texture2D(uSrc, vTexCoord);\n"
		"}\n";
	static const GLfloat kQuad[16] = {
		-1.0f, -1.0f, 0.0f, 0.0f,
		 1.0f, -1.0f, 1.0f, 0.0f,
		 1.0f,  1.0f, 1.0f, 1.0f,
		-1.0f,  1.0f, 0.0f, 1.0f
	};
	static uint8_t rgPattern[8u * 8u * 2u];
	static uint8_t bgrPattern[8u * 8u * 3u];
	static uint8_t rgbZeros[8u * 8u * 3u];
	static uint8_t readback[64u * 64u * 4u];
	static uint8_t channelRead[64u * 64u * 4u];
	for (uint32_t y = 0u; y < 8u; y++)
	{
		for (uint32_t x = 0u; x < 8u; x++)
		{
			// RG: left half R=0x40/G=0x80, right half R=0xC0/G=0x30.
			rgPattern[(y * 8u + x) * 2u + 0u] = x < 4u ? 0x40u : 0xC0u;
			rgPattern[(y * 8u + x) * 2u + 1u] = x < 4u ? 0x80u : 0x30u;
			// BGR source: left half B=0x10/G=0x20/R=0x30, right B=0x40/G=0x50/R=0x60.
			bgrPattern[(y * 8u + x) * 3u + 0u] = x < 4u ? 0x10u : 0x40u;
			bgrPattern[(y * 8u + x) * 3u + 1u] = x < 4u ? 0x20u : 0x50u;
			bgrPattern[(y * 8u + x) * 3u + 2u] = x < 4u ? 0x30u : 0x60u;
		}
	}
	memset(rgbZeros, 0, sizeof(rgbZeros));
	while (glGetError() != GL_NO_ERROR) {}

	GLuint srcRg = 0u, srcRgUnsized = 0u, srcBgr = 0u, srcRgbUpdate = 0u;
	GLuint targetRg = 0u, targetRgba = 0u, fboRg = 0u, fboRgba = 0u;
	GLuint program = 0u, vbo = 0u, vs = 0u, fs = 0u;
	GLuint fboRgStatus = 0u, fboRgbaStatus = 0u;
	GLint vsStatus = 0, fsStatus = 0, linkStatus = 0;
	GLenum uploadError = GL_NO_ERROR;

	// --- source textures ---------------------------------------------------------------
	glGenTextures(1, &srcRg);
	glBindTexture(GL_TEXTURE_2D, srcRg);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RG8, 8, 8, 0, GL_RG, GL_UNSIGNED_BYTE, rgPattern);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glGenTextures(1, &srcRgUnsized);
	glBindTexture(GL_TEXTURE_2D, srcRgUnsized);
	// Unsized GL_RG internal format + the sized GL_RG8 source-format alias (real VitaGL
	// accepts both names as source formats; the texel layout is identical).
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RG, 8, 8, 0, GL_RG8, GL_UNSIGNED_BYTE, 0);
	glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 8, 8, GL_RG8, GL_UNSIGNED_BYTE, rgPattern);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glGenTextures(1, &srcBgr);
	glBindTexture(GL_TEXTURE_2D, srcBgr);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_BGR, 8, 8, 0, GL_BGR, GL_UNSIGNED_BYTE, bgrPattern);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glGenTextures(1, &srcRgbUpdate);
	glBindTexture(GL_TEXTURE_2D, srcRgbUpdate);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, 8, 8, 0, GL_RGB, GL_UNSIGNED_BYTE, rgbZeros);
	// Cross-format update: the texture was created as GL_RGB8/GL_RGB, the sub-upload is
	// GL_BGR (legal GL; the backend must interpret source bytes by the upload format).
	glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 8, 8, GL_BGR, GL_UNSIGNED_BYTE, bgrPattern);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

	// --- render targets: GL_RG8 64x64 (RG FBO target) and GL_RGBA 64x64 (sampling target) --
	glGenTextures(1, &targetRg);
	glBindTexture(GL_TEXTURE_2D, targetRg);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RG8, 64, 64, 0, GL_RG, GL_UNSIGNED_BYTE, 0);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glGenTextures(1, &targetRgba);
	glBindTexture(GL_TEXTURE_2D, targetRgba);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindTexture(GL_TEXTURE_2D, 0);
	glGenFramebuffers(1, &fboRg);
	glBindFramebuffer(GL_FRAMEBUFFER, fboRg);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, targetRg, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, fboRg);
	fboRgStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glGenFramebuffers(1, &fboRgba);
	glBindFramebuffer(GL_FRAMEBUFFER, fboRgba);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, targetRgba, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, fboRgba);
	fboRgbaStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	uploadError = glGetError();

	// --- program / full-screen quad VBO -------------------------------------------------
	vs = glCreateShader(GL_VERTEX_SHADER);
	fs = glCreateShader(GL_FRAGMENT_SHADER);
	glShaderSource(vs, 1, &kVertexSource, 0);
	glShaderSource(fs, 1, &kFragmentSource, 0);
	glCompileShader(vs);
	glCompileShader(fs);
	glGetShaderiv(vs, GL_COMPILE_STATUS, &vsStatus);
	glGetShaderiv(fs, GL_COMPILE_STATUS, &fsStatus);
	program = glCreateProgram();
	if (program != 0u)
	{
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		glBindAttribLocation(program, 0, "aPosition");
		glBindAttribLocation(program, 1, "aTexCoord");
		glLinkProgram(program);
		glGetProgramiv(program, GL_LINK_STATUS, &linkStatus);
	}
	const GLint posLoc = program != 0u ? glGetAttribLocation(program, "aPosition") : -1;
	const GLint texLoc = program != 0u ? glGetAttribLocation(program, "aTexCoord") : -1;
	const GLint srcLoc = program != 0u ? glGetUniformLocation(program, "uSrc") : -1;
	glGenBuffers(1, &vbo);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)sizeof(kQuad), kQuad, GL_STATIC_DRAW);
	const GLenum setupError = glGetError();

	const bool canRender = program != 0u && linkStatus != 0 && vsStatus != 0 &&
		fsStatus != 0 && fboRgStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE &&
		fboRgbaStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE && posLoc >= 0 && texLoc >= 0 &&
		srcLoc >= 0 && setupError == GL_NO_ERROR && uploadError == GL_NO_ERROR;
	auto renderAndCheck = [&](GLuint destFbo, GLuint sourceTexture,
		uint8_t leftR, uint8_t leftG, uint8_t leftB,
		uint8_t rightR, uint8_t rightG, uint8_t rightB,
		GLenum *outError, uint32_t *outMismatches) -> void
	{
		*outError = GL_NO_ERROR;
		*outMismatches = 0u;
		if (!canRender)
		{
			return;
		}
		glBindFramebuffer(GL_FRAMEBUFFER, destFbo);
		glViewport(0, 0, 64, 64);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_CULL_FACE);
		glDisable(GL_SCISSOR_TEST);
		glUseProgram(program);
		glUniform1i(srcLoc, 0);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, sourceTexture);
		glBindBuffer(GL_ARRAY_BUFFER, vbo);
		glEnableVertexAttribArray((GLuint)posLoc);
		glVertexAttribPointer((GLuint)posLoc, 2, GL_FLOAT, GL_FALSE,
			(GLsizei)(4 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
		glEnableVertexAttribArray((GLuint)texLoc);
		glVertexAttribPointer((GLuint)texLoc, 2, GL_FLOAT, GL_FALSE,
			(GLsizei)(4 * sizeof(GLfloat)),
			reinterpret_cast<const void *>(static_cast<uintptr_t>(2 * sizeof(GLfloat))));
		glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
		sgxlDebugFlushFrame();
		sgxlDebugWaitIdle();
		glBindFramebuffer(GL_READ_FRAMEBUFFER, destFbo);
		memset(readback, 0, sizeof(readback));
		glReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, readback);
		*outError = glGetError();
		if (*outError != GL_NO_ERROR)
		{
			return;
		}
		for (uint32_t y = 0u; y < 64u; y++)
		{
			for (uint32_t x = 0u; x < 64u; x++)
			{
				const uint8_t *pixel = &readback[(y * 64u + x) * 4u];
				const uint8_t expected[4] = {
					x < 32u ? leftR : rightR, x < 32u ? leftG : rightG,
					x < 32u ? leftB : rightB, 0xFFu
				};
				bool mismatch = false;
				for (uint32_t c = 0u; c < 4u; c++)
				{
					const int32_t diff = (int32_t)pixel[c] - (int32_t)expected[c];
					if (diff < -4 || diff > 4 || (c == 3u && pixel[c] < 252u))
					{
						mismatch = true;
					}
				}
				if (mismatch)
				{
					(*outMismatches)++;
				}
			}
		}
	};
	auto checkReadFormat = [&](GLenum format, uint32_t components, const uint8_t *left,
		const uint8_t *right, GLenum *outError) -> uint32_t
	{
		*outError = GL_NO_ERROR;
		if (!canRender)
		{
			return 0u;
		}
		memset(channelRead, 0, sizeof(channelRead));
		glReadPixels(0, 0, 64, 64, format, GL_UNSIGNED_BYTE, channelRead);
		*outError = glGetError();
		if (*outError != GL_NO_ERROR)
		{
			return 0u;
		}
		uint32_t mismatches = 0u;
		const uint32_t xs[2] = { 8u, 56u };
		for (uint32_t k = 0u; k < 2u; k++)
		{
			const uint8_t *expected = k == 0u ? left : right;
			const uint8_t *pixel = &channelRead[((size_t)32u * 64u + xs[k]) * components];
			for (uint32_t c = 0u; c < components; c++)
			{
				const int32_t diff = (int32_t)pixel[c] - (int32_t)expected[c];
				if (diff < -4 || diff > 4)
				{
					mismatches++;
				}
			}
		}
		return mismatches;
	};

	// Passes A-E. Each writes the full 64x64 target and verifies all pixels.
	GLenum errorA = GL_NO_ERROR, errorB = GL_NO_ERROR, errorC = GL_NO_ERROR;
	GLenum errorD = GL_NO_ERROR, errorE = GL_NO_ERROR;
	uint32_t mismatchA = 0u, mismatchB = 0u, mismatchC = 0u;
	uint32_t mismatchD = 0u, mismatchE = 0u;
	// A: GL_RG8 source -> GL_RG8 FBO target.
	renderAndCheck(fboRg, srcRg, 0x40u, 0x80u, 0x00u, 0xC0u, 0x30u, 0x00u,
		&errorA, &mismatchA);
	// B: sample the rendered GL_RG8 target (FBO-rendered RG sampling) into RGBA.
	renderAndCheck(fboRgba, targetRg, 0x40u, 0x80u, 0x00u, 0xC0u, 0x30u, 0x00u,
		&errorB, &mismatchB);
	// C: unsized GL_RG source (glTexImage2D(NULL) + glTexSubImage2D) -> RGBA.
	renderAndCheck(fboRgba, srcRgUnsized, 0x40u, 0x80u, 0x00u, 0xC0u, 0x30u, 0x00u,
		&errorC, &mismatchC);
	// D: GL_BGR internal/format source -> RGBA: R=0x30/G=0x20/B=0x10 (left).
	renderAndCheck(fboRgba, srcBgr, 0x30u, 0x20u, 0x10u, 0x60u, 0x50u, 0x40u,
		&errorD, &mismatchD);
	// E: GL_RGB8 texture updated with a GL_BGR glTexSubImage2D -> same R,G,B mapping.
	renderAndCheck(fboRgba, srcRgbUpdate, 0x30u, 0x20u, 0x10u, 0x60u, 0x50u, 0x40u,
		&errorE, &mismatchE);

	// Readback formats on the GL_RG8 FBO target (still holds pass A): RG/RG8/RED/R8/BGR.
	const uint8_t leftRg[4] = { 0x40u, 0x80u, 0x00u, 0xFFu };
	const uint8_t rightRg[4] = { 0xC0u, 0x30u, 0x00u, 0xFFu };
	const uint8_t leftBgr[4] = { 0x00u, 0x80u, 0x40u, 0xFFu }; // B,G,R of (R=0x40,G=0x80,B=0)
	const uint8_t rightBgr[4] = { 0x00u, 0x30u, 0xC0u, 0xFFu };
	GLenum readErrRg = GL_NO_ERROR, readErrRg8 = GL_NO_ERROR;
	GLenum readErrRed = GL_NO_ERROR, readErrR8 = GL_NO_ERROR, readErrBgr = GL_NO_ERROR;
	uint32_t readMismatchRg = 0u, readMismatchRg8 = 0u;
	uint32_t readMismatchRed = 0u, readMismatchR8 = 0u, readMismatchBgr = 0u;
	if (canRender)
	{
		glBindFramebuffer(GL_READ_FRAMEBUFFER, fboRg);
		readMismatchRg = checkReadFormat(GL_RG, 2u, leftRg, rightRg, &readErrRg);
		readMismatchRg8 = checkReadFormat(GL_RG8, 2u, leftRg, rightRg, &readErrRg8);
		readMismatchRed = checkReadFormat(GL_RED, 1u, leftRg, rightRg, &readErrRed);
		readMismatchR8 = checkReadFormat(GL_R8, 1u, leftRg, rightRg, &readErrR8);
		readMismatchBgr = checkReadFormat(GL_BGR, 3u, leftBgr, rightBgr, &readErrBgr);
	}

	// --- restore the main scene's state and free the test objects -------------------------
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
	glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, 0);
	glUseProgram(0);
	if (posLoc >= 0) { glDisableVertexAttribArray((GLuint)posLoc); }
	if (texLoc >= 0) { glDisableVertexAttribArray((GLuint)texLoc); }
	glDisableVertexAttribArray(0);
	glDisableVertexAttribArray(1);
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	if (vbo != 0u) { glDeleteBuffers(1, &vbo); }
	if (program != 0u) { glDeleteProgram(program); }
	if (vs != 0u) { glDeleteShader(vs); }
	if (fs != 0u) { glDeleteShader(fs); }
	if (fboRg != 0u) { glDeleteFramebuffers(1, &fboRg); }
	if (fboRgba != 0u) { glDeleteFramebuffers(1, &fboRgba); }
	if (targetRg != 0u) { glDeleteTextures(1, &targetRg); }
	if (targetRgba != 0u) { glDeleteTextures(1, &targetRgba); }
	if (srcRg != 0u) { glDeleteTextures(1, &srcRg); }
	if (srcRgUnsized != 0u) { glDeleteTextures(1, &srcRgUnsized); }
	if (srcBgr != 0u) { glDeleteTextures(1, &srcBgr); }
	if (srcRgbUpdate != 0u) { glDeleteTextures(1, &srcRgbUpdate); }
	restoreMainVertexState();

	const bool pass = canRender && errorA == GL_NO_ERROR && errorB == GL_NO_ERROR &&
		errorC == GL_NO_ERROR && errorD == GL_NO_ERROR && errorE == GL_NO_ERROR &&
		mismatchA == 0u && mismatchB == 0u && mismatchC == 0u && mismatchD == 0u &&
		mismatchE == 0u && readErrRg == GL_NO_ERROR && readErrRg8 == GL_NO_ERROR &&
		readErrRed == GL_NO_ERROR && readErrR8 == GL_NO_ERROR &&
		readErrBgr == GL_NO_ERROR && readMismatchRg == 0u && readMismatchRg8 == 0u &&
		readMismatchRed == 0u && readMismatchR8 == 0u && readMismatchBgr == 0u;
	getLog().info("gl2_test: RGBTEST fboRg=0x%04X fboRgba=0x%04X shader=%d/%d/%d "
		"uploadErr=0x%04X setupErr=0x%04X passErr=0x%04X/0x%04X/0x%04X/0x%04X/0x%04X "
		"mismatch=%u/%u/%u/%u/%u readErr=0x%04X/0x%04X/0x%04X/0x%04X/0x%04X "
		"readMismatch=%u/%u/%u/%u/%u %s",
		(unsigned)fboRgStatus, (unsigned)fboRgbaStatus, (int)vsStatus, (int)fsStatus,
		(int)linkStatus, (unsigned)uploadError, (unsigned)setupError,
		(unsigned)errorA, (unsigned)errorB, (unsigned)errorC, (unsigned)errorD,
		(unsigned)errorE, (unsigned)mismatchA, (unsigned)mismatchB, (unsigned)mismatchC,
		(unsigned)mismatchD, (unsigned)mismatchE, (unsigned)readErrRg,
		(unsigned)readErrRg8, (unsigned)readErrRed, (unsigned)readErrR8,
		(unsigned)readErrBgr, (unsigned)readMismatchRg, (unsigned)readMismatchRg8,
		(unsigned)readMismatchRed, (unsigned)readMismatchR8, (unsigned)readMismatchBgr,
		pass ? "PASS" : "FAIL");
	getLog().info("gl2_test: READBACK RESULT: %s (GL_RG/GL_RG8/GL_BGR FBO + readback)",
		pass ? "PASS" : "FAIL");
}

// GL_EXT_draw_instanced / glVertexAttribDivisor self-test
// (flag ux0:data/sgxl_gl2_instanced.txt).
//
// The shader draws a local quad scaled by uScale and translated by a per-instance offset;
// colour is also a per-instance attribute. Three passes are rendered into a 64x64 RGBA FBO
// and verified with glReadPixels:
//   A. glDrawArraysInstanced, 3 instances, offset/colour divisor 1:
//      red quad centred x=16, green x=32, blue x=48 (half-width 8 px).
//   B. glDrawElementsInstanced with a 16-bit element buffer, same 3 instances:
//      identical pixels (proves indexed instancing repeats the same index list per instance).
//   C. glDrawArraysInstanced, 4 instances, colour attribute divisor 2 (offset divisor 1),
//      half-width 4 px: instances 0/1 red, 2/3 green at x=8/24/40/56. This verifies that a
//      divisor > 1 advances the attribute every N instances and that per-instance offsets
//      still advance per instance.
// The main scene's default-VAO attribute pointers, divisors and framebuffer binding are
// restored afterwards (the divisors matter: they are VAO state and must be 0 for the main
// interleaved draw).
void Gl2TestApp::runInstancedSelfTest(void)
{
	static const GLchar *const kVertexSource =
		"attribute vec2 aPosition;\n"
		"attribute vec2 aOffset;\n"
		"attribute vec4 aColor;\n"
		"uniform float uScale;\n"
		"varying vec4 vColor;\n"
		"void main()\n"
		"{\n"
		"	gl_Position = vec4(aPosition * uScale + aOffset, 0.0, 1.0);\n"
		"	vColor = aColor;\n"
		"}\n";
	static const GLchar *const kFragmentSource =
		"precision mediump float;\n"
		"varying vec4 vColor;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = vColor;\n"
		"}\n";
	static const GLfloat kQuad[12] = {
		-1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
		-1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f
	};
	static const GLushort kQuadIndices[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
	// Per-instance VBO layout: offset vec2 + colour vec4 (24-byte stride).
	// Passes A and B: 3 instances, offset/colour divisor 1.
	static const GLfloat kInstances3[18] = {
		-0.5f, 0.0f,  1.0f, 0.0f, 0.0f, 1.0f,
		 0.0f, 0.0f,  0.0f, 1.0f, 0.0f, 1.0f,
		 0.5f, 0.0f,  0.0f, 0.0f, 1.0f, 1.0f
	};
	// C: 4 instances; colour attribute uses divisor 2, so instances 0/1 read colour[0]
	// (red) and instances 2/3 read colour[1] (green), while offsets advance per instance.
	static const GLfloat kInstances4[24] = {
		-0.75f, 0.0f,  1.0f, 0.0f, 0.0f, 1.0f,
		-0.25f, 0.0f,  0.0f, 1.0f, 0.0f, 1.0f,
		 0.25f, 0.0f,  0.0f, 0.0f, 1.0f, 1.0f,
		 0.75f, 0.0f,  1.0f, 1.0f, 1.0f, 1.0f
	};
	static uint8_t readback[64u * 64u * 4u];
	while (glGetError() != GL_NO_ERROR) {}

	GLuint vs = 0u, fs = 0u, program = 0u;
	GLuint quadVbo = 0u, instanceVbo = 0u, indexVbo = 0u;
	GLuint texture = 0u, fbo = 0u;
	GLint vsStatus = 0, fsStatus = 0, linkStatus = 0;
	vs = glCreateShader(GL_VERTEX_SHADER);
	fs = glCreateShader(GL_FRAGMENT_SHADER);
	glShaderSource(vs, 1, &kVertexSource, 0);
	glShaderSource(fs, 1, &kFragmentSource, 0);
	glCompileShader(vs);
	glCompileShader(fs);
	glGetShaderiv(vs, GL_COMPILE_STATUS, &vsStatus);
	glGetShaderiv(fs, GL_COMPILE_STATUS, &fsStatus);
	program = glCreateProgram();
	if (program != 0u)
	{
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		glBindAttribLocation(program, 0, "aPosition");
		glBindAttribLocation(program, 1, "aOffset");
		glBindAttribLocation(program, 2, "aColor");
		glLinkProgram(program);
		glGetProgramiv(program, GL_LINK_STATUS, &linkStatus);
	}
	const GLint posLoc = program != 0u ? glGetAttribLocation(program, "aPosition") : -1;
	const GLint offsetLoc = program != 0u ? glGetAttribLocation(program, "aOffset") : -1;
	const GLint colorLoc = program != 0u ? glGetAttribLocation(program, "aColor") : -1;
	const GLint scaleLoc = program != 0u ? glGetUniformLocation(program, "uScale") : -1;

	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glBindTexture(GL_TEXTURE_2D, 0);
	glGenFramebuffers(1, &fbo);
	glBindFramebuffer(GL_FRAMEBUFFER, fbo);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
	const GLenum fboStatus = glCheckFramebufferStatus(GL_FRAMEBUFFER);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	glGenBuffers(1, &quadVbo);
	glBindBuffer(GL_ARRAY_BUFFER, quadVbo);
	glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)sizeof(kQuad), kQuad, GL_STATIC_DRAW);
	glGenBuffers(1, &instanceVbo);
	glBindBuffer(GL_ARRAY_BUFFER, instanceVbo);
	glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)sizeof(kInstances3), kInstances3,
		GL_DYNAMIC_DRAW);
	glGenBuffers(1, &indexVbo);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexVbo);
	glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)sizeof(kQuadIndices), kQuadIndices,
		GL_STATIC_DRAW);
	if (posLoc >= 0)
	{
		glBindBuffer(GL_ARRAY_BUFFER, quadVbo);
		glVertexAttribPointer((GLuint)posLoc, 2, GL_FLOAT, GL_FALSE, 0, 0);
		glEnableVertexAttribArray((GLuint)posLoc);
	}
	if (offsetLoc >= 0)
	{
		glBindBuffer(GL_ARRAY_BUFFER, instanceVbo);
		glVertexAttribPointer((GLuint)offsetLoc, 2, GL_FLOAT, GL_FALSE,
			(GLsizei)(6 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
		glEnableVertexAttribArray((GLuint)offsetLoc);
	}
	if (colorLoc >= 0)
	{
		glBindBuffer(GL_ARRAY_BUFFER, instanceVbo);
		glVertexAttribPointer((GLuint)colorLoc, 4, GL_FLOAT, GL_FALSE,
			(GLsizei)(6 * sizeof(GLfloat)),
			reinterpret_cast<const void *>(static_cast<uintptr_t>(2 * sizeof(GLfloat))));
		glEnableVertexAttribArray((GLuint)colorLoc);
	}
	glVertexAttribDivisor((GLuint)(posLoc >= 0 ? posLoc : 0), 0u);
	glVertexAttribDivisor((GLuint)(offsetLoc >= 0 ? offsetLoc : 1), 1u);
	glVertexAttribDivisor((GLuint)(colorLoc >= 0 ? colorLoc : 2), 1u);
	const GLenum setupError = glGetError();

	const bool canRender = program != 0u && linkStatus != 0 && vsStatus != 0 &&
		fsStatus != 0 && fboStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE &&
		posLoc >= 0 && offsetLoc >= 0 && colorLoc >= 0 && scaleLoc >= 0 &&
		setupError == GL_NO_ERROR;
	auto pixel = [&](int32_t x, int32_t y) -> const uint8_t *
	{
		return &readback[((size_t)y * 64u + (size_t)x) * 4u];
	};
	auto colorMatches = [&](int32_t x, int32_t y, uint8_t r, uint8_t g, uint8_t b) -> bool
	{
		const uint8_t *p = pixel(x, y);
		const int32_t pr = p[0], pg = p[1], pb = p[2], pa = p[3];
		const int32_t er = r, eg = g, eb = b;
		return (pr - er <= 12 && er - pr <= 12) && (pg - eg <= 12 && eg - pg <= 12) &&
			(pb - eb <= 12 && eb - pb <= 12) && pa >= 248;
	};
	auto backgroundMatches = [&](int32_t x, int32_t y) -> bool
	{
		const uint8_t *p = pixel(x, y);
		return p[0] <= 12 && p[1] <= 12 && p[2] <= 12;
	};
	auto renderPass = [&](bool elements, uint32_t count, uint32_t instances, float scale,
		uint32_t colorDivisor) -> GLenum
	{
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glViewport(0, 0, 64, 64);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_CULL_FACE);
		glDisable(GL_SCISSOR_TEST);
		glUseProgram(program);
		glUniform1f(scaleLoc, scale);
		glVertexAttribDivisor((GLuint)offsetLoc, 1u);
		glVertexAttribDivisor((GLuint)colorLoc, colorDivisor);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		if (elements)
		{
			glDrawElementsInstanced(GL_TRIANGLES, (GLsizei)count, GL_UNSIGNED_SHORT, 0,
				(GLsizei)instances);
		}
		else
		{
			glDrawArraysInstanced(GL_TRIANGLES, 0, (GLsizei)count, (GLsizei)instances);
		}
		sgxlDebugFlushFrame();
		sgxlDebugWaitIdle();
		glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
		memset(readback, 0, sizeof(readback));
		glReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, readback);
		return glGetError();
	};
	auto checkThreeInstances = [&](uint32_t *outMismatches)
	{
		*outMismatches = 0u;
		if (!colorMatches(16, 32, 255, 0, 0)) { (*outMismatches)++; }
		if (!colorMatches(32, 32, 0, 255, 0)) { (*outMismatches)++; }
		if (!colorMatches(48, 32, 0, 0, 255)) { (*outMismatches)++; }
		// Outside every quad: left/right of the row, and above/below the quad band.
		const int32_t background[][2] = {
			{ 4, 32 }, { 60, 32 }, { 16, 16 }, { 16, 48 }, { 32, 16 }, { 32, 48 },
			{ 48, 16 }, { 48, 48 }
		};
		for (uint32_t i = 0u; i < sizeof(background) / sizeof(background[0]); i++)
		{
			if (!backgroundMatches(background[i][0], background[i][1]))
			{
				(*outMismatches)++;
			}
		}
	};
	auto checkFourInstances = [&](uint32_t *outMismatches)
	{
		*outMismatches = 0u;
		if (!colorMatches(8, 32, 255, 0, 0)) { (*outMismatches)++; }   // instance 0: red
		if (!colorMatches(24, 32, 255, 0, 0)) { (*outMismatches)++; }  // instance 1: red
		if (!colorMatches(40, 32, 0, 255, 0)) { (*outMismatches)++; }  // instance 2: green
		if (!colorMatches(56, 32, 0, 255, 0)) { (*outMismatches)++; }  // instance 3: green
		const int32_t background[][2] = {
			{ 16, 32 }, { 32, 32 }, { 48, 32 }, { 8, 20 }, { 8, 44 }, { 56, 20 },
			{ 56, 44 }
		};
		for (uint32_t i = 0u; i < sizeof(background) / sizeof(background[0]); i++)
		{
			if (!backgroundMatches(background[i][0], background[i][1]))
			{
				(*outMismatches)++;
			}
		}
	};

	GLenum errorA = GL_NO_ERROR, errorB = GL_NO_ERROR, errorC = GL_NO_ERROR;
	uint32_t mismatchesA = 0u, mismatchesB = 0u, mismatchesC = 0u;
	if (canRender)
	{
		errorA = renderPass(false, 6u, 3u, 0.25f, 1u);
		checkThreeInstances(&mismatchesA);
		errorB = renderPass(true, 6u, 3u, 0.25f, 1u);
		checkThreeInstances(&mismatchesB);
		// Pass C: new per-instance data + colour divisor 2.
		glBindBuffer(GL_ARRAY_BUFFER, instanceVbo);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)sizeof(kInstances4), kInstances4,
			GL_DYNAMIC_DRAW);
		errorC = renderPass(false, 6u, 4u, 0.125f, 2u);
		checkFourInstances(&mismatchesC);
	}

	// Restore the main scene state. Divisors are VAO state: reset them BEFORE restoring the
	// main attribute pointers, or the main draw would treat aColor/aOffset as per-instance.
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
	glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
	glUseProgram(0);
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, 0);
	glVertexAttribDivisor(0, 0);
	glVertexAttribDivisor(1, 0);
	glVertexAttribDivisor(2, 0);
	glDisableVertexAttribArray(0);
	glDisableVertexAttribArray(1);
	glDisableVertexAttribArray(2);
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
	if (indexVbo != 0u) { glDeleteBuffers(1, &indexVbo); }
	if (instanceVbo != 0u) { glDeleteBuffers(1, &instanceVbo); }
	if (quadVbo != 0u) { glDeleteBuffers(1, &quadVbo); }
	if (fbo != 0u) { glDeleteFramebuffers(1, &fbo); }
	if (texture != 0u) { glDeleteTextures(1, &texture); }
	if (program != 0u) { glDeleteProgram(program); }
	if (vs != 0u) { glDeleteShader(vs); }
	if (fs != 0u) { glDeleteShader(fs); }
	restoreMainVertexState();

	const bool pass = canRender && errorA == GL_NO_ERROR && errorB == GL_NO_ERROR &&
		errorC == GL_NO_ERROR && mismatchesA == 0u && mismatchesB == 0u &&
		mismatchesC == 0u;
	getLog().info("gl2_test: INSTANCETEST arrays=%s elements=%s divisor2=%s "
		"shader=%d/%d/%d fbo=0x%04X loc=%d/%d/%d/%d setupErr=0x%04X "
		"readErr=0x%04X/0x%04X/0x%04X mismatch=%u/%u/%u %s",
		(errorA == GL_NO_ERROR && mismatchesA == 0u) ? "PASS" : "FAIL",
		(errorB == GL_NO_ERROR && mismatchesB == 0u) ? "PASS" : "FAIL",
		(errorC == GL_NO_ERROR && mismatchesC == 0u) ? "PASS" : "FAIL",
		(int)vsStatus, (int)fsStatus, (int)linkStatus, (unsigned)fboStatus,
		(int)posLoc, (int)offsetLoc, (int)colorLoc, (int)scaleLoc,
		(unsigned)setupError, (unsigned)errorA, (unsigned)errorB, (unsigned)errorC,
		(unsigned)mismatchesA, (unsigned)mismatchesB, (unsigned)mismatchesC,
		pass ? "PASS" : "FAIL");
	getLog().info("gl2_test: READBACK RESULT: %s (instanced draw)", pass ? "PASS" : "FAIL");
}

void Gl2TestApp::runPolygonOffsetSelfTest(void)
{
	if (!m_polyOffsetTest || m_polyOffsetPhase >= 2)
	{
		return;
	}
	// GL2 shader polygon offset: green quad at clip z=0.0 (window depth 0.5), then a coplanar
	// red quad with GL_LEQUAL + GL_POLYGON_OFFSET_FILL (units 15). Bias must keep green at the
	// centre; without it red passes equal depth. Uses a VBO and a position-only shader so the
	// vertex layout has one active attribute and does not depend on client-array staging.
	static const GLfloat quadPositions[12] = {
		-1.0f, -1.0f,  1.0f, -1.0f,  1.0f, 1.0f,
		-1.0f, -1.0f,  1.0f, 1.0f,  -1.0f, 1.0f
	};
	while (glGetError() != GL_NO_ERROR) {}
	static uint8_t zeroPixels[128 * 128 * 4];
	memset(zeroPixels, 0, sizeof(zeroPixels));
	glGenTextures(1, &m_polyOffsetTexture);
	glBindTexture(GL_TEXTURE_2D, m_polyOffsetTexture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0, GL_RGBA, GL_UNSIGNED_BYTE,
		zeroPixels);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindTexture(GL_TEXTURE_2D, 0);
	glGenRenderbuffers(1, &m_polyOffsetRenderbuffer);
	glBindRenderbuffer(GL_RENDERBUFFER, m_polyOffsetRenderbuffer);
	glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, 128, 128);
	glGenFramebuffers(1, &m_polyOffsetFramebuffer);
	glBindFramebuffer(GL_FRAMEBUFFER, m_polyOffsetFramebuffer);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
		m_polyOffsetTexture, 0);
	glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER,
		m_polyOffsetRenderbuffer);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindFramebuffer(GL_FRAMEBUFFER, m_polyOffsetFramebuffer);
	m_polyOffsetStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
	static const char *const vertexSource =
		"attribute vec2 aPosition;\n"
		"void main()\n"
		"{\n"
		"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
		"}\n";
	static const char *const fragmentSource =
		"precision mediump float;\n"
		"uniform vec4 uColor;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = uColor;\n"
		"}\n";
	const GLuint vs = glCreateShader(GL_VERTEX_SHADER);
	const GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
	glShaderSource(vs, 1, &vertexSource, 0);
	glShaderSource(fs, 1, &fragmentSource, 0);
	glCompileShader(vs);
	glCompileShader(fs);
	const GLuint program = glCreateProgram();
	glAttachShader(program, vs);
	glAttachShader(program, fs);
	glLinkProgram(program);
	glDeleteShader(vs);
	glDeleteShader(fs);
	GLuint vbo = 0;
	glGenBuffers(1, &vbo);
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
	glBufferData(GL_ARRAY_BUFFER, sizeof(quadPositions), quadPositions, GL_STATIC_DRAW);
	glUseProgram(program);
	const GLint positionLocation = glGetAttribLocation(program, "aPosition");
	const GLint colorLocation = glGetUniformLocation(program, "uColor");
	glEnableVertexAttribArray((GLuint)positionLocation);
	glVertexAttribPointer((GLuint)positionLocation, 2, GL_FLOAT, GL_FALSE,
		(GLsizei)(2 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
	glViewport(0, 0, 128, 128);
	glDisable(GL_STENCIL_TEST);
	glDisable(GL_BLEND);
	glDisable(GL_CULL_FACE);
	glDisable(GL_SCISSOR_TEST);
	glDepthRange(0.0, 1.0);
	glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
	glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
	glClearDepth(1.0f);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_LEQUAL);
	glDepthMask(GL_TRUE);
	glDisable(GL_POLYGON_OFFSET_FILL);
	glUniform4f(colorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
	glDrawArrays(GL_TRIANGLES, 0, 6);
	glEnable(GL_POLYGON_OFFSET_FILL);
	glPolygonOffset(0.0f, 15.0f);
	glUniform4f(colorLocation, 1.0f, 0.0f, 0.0f, 1.0f);
	glDrawArrays(GL_TRIANGLES, 0, 6);
	glDisable(GL_POLYGON_OFFSET_FILL);
	glPolygonOffset(0.0f, 0.0f);
	sgxlDebugFlushFrame();
	sgxlDebugWaitIdle();
	memset(m_polyOffsetColour, 0, sizeof(m_polyOffsetColour));
	m_polyOffsetDepth = -1.0f;
	glReadPixels(64, 64, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, m_polyOffsetColour);
	glReadPixels(64, 64, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &m_polyOffsetDepth);
	const GLenum errorA = glGetError();
	glDisableVertexAttribArray((GLuint)positionLocation);
	glUseProgram(0);
	restoreMainVertexState();
	if (m_depthDrawVbo != 0)
	{
		glDeleteBuffers(1, &m_depthDrawVbo);
		m_depthDrawVbo = 0;
	}
	glDisable(GL_DEPTH_TEST);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
	glDeleteBuffers(1, &vbo);
	glDeleteProgram(program);
	glDeleteFramebuffers(1, &m_polyOffsetFramebuffer);
	glDeleteRenderbuffers(1, &m_polyOffsetRenderbuffer);
	glDeleteTextures(1, &m_polyOffsetTexture);
	m_polyOffsetPhase = 2;
	m_polyOffsetError = (uint32_t)errorA;
	const bool greenWins = m_polyOffsetColour[1] >= 247 && m_polyOffsetColour[0] <= 8 &&
		m_polyOffsetColour[2] <= 8;
	const bool depthOk = m_polyOffsetDepth > 0.45f && m_polyOffsetDepth < 0.55f;
	const bool pass = m_polyOffsetStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE && greenWins &&
		depthOk && errorA == GL_NO_ERROR;
	getLog().info("gl2_test: POLYOFFSETTEST status=0x%04X colour=%02X%02X%02X depth=%.4f "
		"err=0x%04X %s", (unsigned)m_polyOffsetStatus,
		(unsigned)m_polyOffsetColour[0], (unsigned)m_polyOffsetColour[1],
		(unsigned)m_polyOffsetColour[2], (double)m_polyOffsetDepth,
		(unsigned)errorA, pass ? "PASS" : "FAIL");
}

void Gl2TestApp::restoreMainVertexState(void)
{
	// Self-tests that install their own program/VBO/attribute pointers must put the main
	// renderer's attribute state back: the main scene draws later in the same frame and expects
	// aPosition(3) + aColor(3) interleaved in m_vertexBuffer with stride 24.
	glBindBuffer(GL_ARRAY_BUFFER, m_vertexBuffer);
	if (m_positionLocation >= 0)
	{
		glVertexAttribPointer((GLuint)m_positionLocation, 3, GL_FLOAT, GL_FALSE,
			(GLsizei)(6 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
		glEnableVertexAttribArray((GLuint)m_positionLocation);
	}
	if (m_colorLocation >= 0)
	{
		glVertexAttribPointer((GLuint)m_colorLocation, 3, GL_FLOAT, GL_FALSE,
			(GLsizei)(6 * sizeof(GLfloat)),
			reinterpret_cast<const void *>(static_cast<uintptr_t>(3 * sizeof(GLfloat))));
		glEnableVertexAttribArray((GLuint)m_colorLocation);
	}
}

void Gl2TestApp::runDepthDrawSelfTest(void)
{
	if (!m_depthDrawTest || m_depthDrawPhase >= 2)
	{
		return;
	}
	const int mode = m_depthDrawMode;
	const bool twoPhase = (mode == 2 || mode == 6);
	const bool ffp = (mode == 3 || mode == 6);
	const bool noDepth = mode == 4;
	const bool noWrite = mode == 5;
	const bool noDepthAttach = mode == 7;
	const bool colorFboOnly = (mode == 8 || mode == 12);
	const bool colorAttrShader = (mode == 9 || mode == 11);
	const bool shaderVbo = (mode == 10 || mode == 11 || mode == 12 || mode == 14 ||
		mode == 16 || mode == 17);
	const bool unusedVbo = mode == 15;
	const bool defaultUniform = mode == 17;
	const bool zlsTest = mode == 18;
	const bool uniformArray = mode == 19;
	const bool expectRed = colorAttrShader || mode == 14 || uniformArray;
	const bool expectBlack = defaultUniform;
	const bool expectBlue = zlsTest;
	static const char *const kModeNames[] = { "?", "single-shader", "two-phase", "single-ffp",
		"single-nodepth", "single-nowrite", "two-phase-ffp", "single-nodepthattach",
		"single-colorfbo", "single-shadercolor", "single-shader-vbo",
		"single-shader-vbo-color", "single-vbo-colorfbo", "?",
		"single-shader-vbo-two", "single-shader-unusedvbo",
		"single-shader-vbo-unbound", "single-shader-defaultuniform",
		"single-shader-sameframe-zls", "single-uniform-array" };
	const char *modeName = (mode >= 1 && mode <= 19 && mode != 13) ? kModeNames[mode] : "?";
	const float expectedDepth = zlsTest ? 0.25f :
		((mode == 4 || mode == 5) ? 1.0f : 0.5f);
	GLuint zlsFramebuffer = 0;
	GLuint zlsTexture = 0;
	static const GLfloat quadPositions[12] = {
		-1.0f, -1.0f,  1.0f, -1.0f,  1.0f, 1.0f,
		-1.0f, -1.0f,  1.0f, 1.0f,  -1.0f, 1.0f
	};
	// Interleaved position(2)+colour(4) stream (stride 24) for the two-attribute shader mode.
	static const GLfloat quadPosColor[36] = {
		-1.0f, -1.0f,  1.0f, 0.0f, 0.0f, 1.0f,
		 1.0f, -1.0f,  1.0f, 0.0f, 0.0f, 1.0f,
		 1.0f,  1.0f,  1.0f, 0.0f, 0.0f, 1.0f,
		-1.0f, -1.0f,  1.0f, 0.0f, 0.0f, 1.0f,
		 1.0f,  1.0f,  1.0f, 0.0f, 0.0f, 1.0f,
		-1.0f,  1.0f,  1.0f, 0.0f, 0.0f, 1.0f
	};
	while (glGetError() != GL_NO_ERROR) {}
	static uint8_t zeroPixels[128 * 128 * 4];
	memset(zeroPixels, 0, sizeof(zeroPixels));
	if (noDepthAttach)
	{
		// Prefill the colour target blue so no glClear (and therefore no depth-tested clear
		// draw / depth surface attach) is needed before the shader draw.
		for (uint32_t px = 0; px < 128u * 128u; px++)
		{
			zeroPixels[px * 4u + 0u] = 0u;
			zeroPixels[px * 4u + 1u] = 0u;
			zeroPixels[px * 4u + 2u] = 255u;
			zeroPixels[px * 4u + 3u] = 255u;
		}
	}
	getLog().info("gl2_test: DEPTHDRAW step=begin mode=%s phase=%d", modeName,
		(int)m_depthDrawPhase);
	if (twoPhase && m_depthDrawPhase == 0)
	{
		glGenTextures(1, &m_depthDrawTexture);
		glBindTexture(GL_TEXTURE_2D, m_depthDrawTexture);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			zeroPixels);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindTexture(GL_TEXTURE_2D, 0);
		glGenRenderbuffers(1, &m_depthDrawRenderbuffer);
		glBindRenderbuffer(GL_RENDERBUFFER, m_depthDrawRenderbuffer);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, 128, 128);
		glGenFramebuffers(1, &m_depthDrawFramebuffer);
		glBindFramebuffer(GL_FRAMEBUFFER, m_depthDrawFramebuffer);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
			m_depthDrawTexture, 0);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER,
			m_depthDrawRenderbuffer);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glBindFramebuffer(GL_FRAMEBUFFER, m_depthDrawFramebuffer);
		m_depthDrawStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
		glViewport(0, 0, 128, 128);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_STENCIL_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_CULL_FACE);
		glDisable(GL_SCISSOR_TEST);
		glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
		glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
		glClearDepth(1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		getLog().info("gl2_test: DEPTHDRAW step=phase0_clear_recorded");
		sgxlDebugFlushFrame();
		getLog().info("gl2_test: DEPTHDRAW step=phase0_flushed");
		sgxlDebugWaitIdle();
		getLog().info("gl2_test: DEPTHDRAW step=phase0_idle");
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
		m_depthDrawPhase = 1;
		return;
	}
	GLuint program = 0;
	GLint positionLocation = -1;
	GLint colorLocation = -1;
	if (!twoPhase)
	{
		glGenTextures(1, &m_depthDrawTexture);
		glBindTexture(GL_TEXTURE_2D, m_depthDrawTexture);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			zeroPixels);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindTexture(GL_TEXTURE_2D, 0);
		glGenRenderbuffers(1, &m_depthDrawRenderbuffer);
		glBindRenderbuffer(GL_RENDERBUFFER, m_depthDrawRenderbuffer);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, 128, 128);
		glGenFramebuffers(1, &m_depthDrawFramebuffer);
		glBindFramebuffer(GL_FRAMEBUFFER, m_depthDrawFramebuffer);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
			m_depthDrawTexture, 0);
		if (!noDepthAttach && !colorFboOnly)
		{
			glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER,
				m_depthDrawRenderbuffer);
		}
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glBindFramebuffer(GL_FRAMEBUFFER, m_depthDrawFramebuffer);
		m_depthDrawStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
	}
	else
	{
		glBindFramebuffer(GL_FRAMEBUFFER, m_depthDrawFramebuffer);
	}
	glViewport(0, 0, 128, 128);
	glDisable(GL_STENCIL_TEST);
	glDisable(GL_BLEND);
	glDisable(GL_CULL_FACE);
	glDisable(GL_SCISSOR_TEST);
	glDepthRange(0.0, 1.0);
	glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
	if (unusedVbo)
	{
		// Allocate/bind a VBO that the draw does NOT use, then go back to client arrays.
		glGenBuffers(1, &m_depthDrawVbo);
		glBindBuffer(GL_ARRAY_BUFFER, m_depthDrawVbo);
		glBufferData(GL_ARRAY_BUFFER, sizeof(quadPositions), quadPositions, GL_STATIC_DRAW);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
	}
	if (!twoPhase && !noDepthAttach)
	{
		glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
		glClearDepth(zlsTest ? 0.25f : 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		if (zlsTest)
		{
			// Force a mid-frame flush: binding/clearing FBO B submits A's clear kick. Then
			// rebind A; the draw below submits B's clear kick and starts a second A kick in
			// the same frame. That second A kick must load the depth written by the first.
			static uint8_t zlsPixels[64 * 64 * 4];
			memset(zlsPixels, 0, sizeof(zlsPixels));
			glGenTextures(1, &zlsTexture);
			glBindTexture(GL_TEXTURE_2D, zlsTexture);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, zlsPixels);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glBindTexture(GL_TEXTURE_2D, 0);
			glGenFramebuffers(1, &zlsFramebuffer);
			glBindFramebuffer(GL_FRAMEBUFFER, zlsFramebuffer);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
				zlsTexture, 0);
			glViewport(0, 0, 64, 64);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			glBindFramebuffer(GL_FRAMEBUFFER, m_depthDrawFramebuffer);
			glViewport(0, 0, 128, 128);
		}
	}
	if (ffp)
	{
		glUseProgram(0);
		glDisable(GL_TEXTURE_2D);
		glDisable(GL_LIGHTING);
		glDisable(GL_ALPHA_TEST);
		glMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
		glEnable(GL_DEPTH_TEST);
		glDepthFunc(GL_LEQUAL);
		glDepthMask(GL_TRUE);
		glBegin(GL_QUADS);
		glVertex3f(-1.0f, -1.0f, 0.0f);
		glVertex3f(1.0f, -1.0f, 0.0f);
		glVertex3f(1.0f, 1.0f, 0.0f);
		glVertex3f(-1.0f, 1.0f, 0.0f);
		glEnd();
	}
	else
	{
		static const char *const vertexSource =
			"attribute vec2 aPosition;\n"
			"void main()\n"
			"{\n"
			"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
			"}\n";
		static const char *const fragmentSource =
			"precision mediump float;\n"
			"uniform vec4 uColor;\n"
			"void main()\n"
			"{\n"
			"	gl_FragColor = uColor;\n"
			"}\n";
		static const char *const vertexSourceColor =
			"attribute vec2 aPosition;\n"
			"attribute vec4 aColor;\n"
			"varying vec4 vColor;\n"
			"void main()\n"
			"{\n"
			"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
			"	vColor = aColor;\n"
			"}\n";
		static const char *const fragmentSourceColor =
			"precision mediump float;\n"
			"varying vec4 vColor;\n"
			"void main()\n"
			"{\n"
			"	gl_FragColor = vColor;\n"
			"}\n";
		// Dynamic indexing into a 32-entry uniform array (512 B, the per-draw uniform snapshot
		// cap) forces the default-uniform-buffer address into the VERTEX constant block
		// (bufferIndex 14, constant-block DMA word 0). Two draws of the same program with
		// different palettes exercise the per-state default-UB re-patch.
		static const char *const vertexSourcePalette =
			"attribute vec2 aPosition;\n"
			"uniform mediump vec4 uPalette[32];\n"
			"varying vec4 vColor;\n"
			"void main()\n"
			"{\n"
			"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
			"	int idx = int((aPosition.x + 1.0) * 15.0);\n"
			"	vColor = uPalette[idx];\n"
			"}\n";
		static const char *const fragmentSourcePaletteVarying =
			"precision mediump float;\n"
			"varying vec4 vColor;\n"
			"void main()\n"
			"{\n"
			"	gl_FragColor = vColor;\n"
			"}\n";
		const char *vsSource = uniformArray ? vertexSourcePalette :
			(colorAttrShader ? vertexSourceColor : vertexSource);
		const char *fsSource = uniformArray ? fragmentSourcePaletteVarying :
			(colorAttrShader ? fragmentSourceColor : fragmentSource);
		const GLuint vs = glCreateShader(GL_VERTEX_SHADER);
		const GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
		glShaderSource(vs, 1, &vsSource, 0);
		glShaderSource(fs, 1, &fsSource, 0);
		glCompileShader(vs);
		glCompileShader(fs);
		program = glCreateProgram();
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		glLinkProgram(program);
		glDeleteShader(vs);
		glDeleteShader(fs);
		glUseProgram(program);
		{
			GLint linkStatus = 0;
			glGetProgramiv(program, GL_LINK_STATUS, &linkStatus);
			getLog().info("gl2_test: DEPTHDRAW step=shader_ready mode=%s prog=%u link=%d "
				"err=0x%04X", modeName, (unsigned)program, (int)linkStatus,
				(unsigned)glGetError());
		}
		positionLocation = glGetAttribLocation(program, "aPosition");
		colorLocation = glGetUniformLocation(program,
			uniformArray ? "uPalette" : "uColor");
		glEnableVertexAttribArray((GLuint)positionLocation);
		if (shaderVbo)
		{
			// VBO-backed quad: buffer-backed attributes bypass the client-array staging path.
			glGenBuffers(1, &m_depthDrawVbo);
			glBindBuffer(GL_ARRAY_BUFFER, m_depthDrawVbo);
			if (colorAttrShader)
			{
				glBufferData(GL_ARRAY_BUFFER, sizeof(quadPosColor), quadPosColor,
					GL_STATIC_DRAW);
				glVertexAttribPointer((GLuint)positionLocation, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(6 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
				const GLint attribColor = glGetAttribLocation(program, "aColor");
				if (attribColor >= 0)
				{
					glEnableVertexAttribArray((GLuint)attribColor);
					// With a VBO bound the pointer argument is a byte offset. Passing
					// quadPosColor+2 (a host address) makes the PDS fetch from a bogus address and
					// faults the GPU.
					glVertexAttribPointer((GLuint)attribColor, 4, GL_FLOAT, GL_FALSE,
						(GLsizei)(6 * sizeof(GLfloat)),
						reinterpret_cast<const void *>(2 * sizeof(GLfloat)));
				}
			}
			else
			{
				glBufferData(GL_ARRAY_BUFFER, sizeof(quadPositions), quadPositions,
					GL_STATIC_DRAW);
				glVertexAttribPointer((GLuint)positionLocation, 2, GL_FLOAT, GL_FALSE,
					(GLsizei)(2 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
				// GL semantics: uniforms default to zero even if the app never calls
				// glUniform*. Set the colour explicitly (the client branches below do the
				// same); mode 17 intentionally leaves uColor unset to exercise the driver
				// default.
				if (!defaultUniform)
				{
					glUniform4f(colorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
				}
			}
		}
		else if (colorAttrShader)
		{
			// Client arrays require ARRAY_BUFFER=0; otherwise GL treats the pointer as an
			// offset into the still-bound main vertex buffer and fetches wildly out of bounds
			// instead of staging the client span.
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glVertexAttribPointer((GLuint)positionLocation, 2, GL_FLOAT, GL_FALSE,
				(GLsizei)(6 * sizeof(GLfloat)), quadPosColor);
			const GLint attribColor = glGetAttribLocation(program, "aColor");
			if (attribColor >= 0)
			{
				glEnableVertexAttribArray((GLuint)attribColor);
				glVertexAttribPointer((GLuint)attribColor, 4, GL_FLOAT, GL_FALSE,
					(GLsizei)(6 * sizeof(GLfloat)),
					reinterpret_cast<const void *>(quadPosColor + 2));
			}
		}
		else
		{
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glVertexAttribPointer((GLuint)positionLocation, 2, GL_FLOAT, GL_FALSE, 0,
				quadPositions);
			if (uniformArray)
			{
				GLfloat palette[32 * 4];
				for (uint32_t i = 0; i < 32u; i++)
				{
					palette[i * 4u + 0u] = 0.0f;
					palette[i * 4u + 1u] = 1.0f;
					palette[i * 4u + 2u] = 0.0f;
					palette[i * 4u + 3u] = 1.0f;
				}
				glUniform4fv(colorLocation, 32, palette);
			}
			else
			{
				glUniform4f(colorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
			}
		}
		if (mode == 16)
		{
			// Attribute remains VBO-backed (GL stores the buffer binding per attribute), but
			// ARRAY_BUFFER is unbound for the clear/draw.
			glBindBuffer(GL_ARRAY_BUFFER, 0);
		}
		if (noDepth || noDepthAttach)
		{
			glDisable(GL_DEPTH_TEST);
			glDepthMask(GL_FALSE);
		}
		else
		{
			glEnable(GL_DEPTH_TEST);
			glDepthFunc(GL_LEQUAL);
			glDepthMask(noWrite ? GL_FALSE : GL_TRUE);
		}
		glDrawArrays(GL_TRIANGLES, 0, 6);
		if (mode == 14)
		{
			// Second draw with a different uniform -> second state group in the same kick.
			// Equal depth passes LEQUAL, so red overwrites green and writes depth 0.5.
			glUniform4f(colorLocation, 1.0f, 0.0f, 0.0f, 1.0f);
			glDrawArrays(GL_TRIANGLES, 0, 6);
		}
		else if (uniformArray)
		{
			// Same program/geometry, different uniform-array contents -> second state group.
			// The vertex constant block's default-UB word must point at this draw's palette;
			// otherwise the second draw reads the first (green) palette and renders green.
			GLfloat palette[32 * 4];
			for (uint32_t i = 0; i < 32u; i++)
			{
				palette[i * 4u + 0u] = 1.0f;
				palette[i * 4u + 1u] = 0.0f;
				palette[i * 4u + 2u] = 0.0f;
				palette[i * 4u + 3u] = 1.0f;
			}
			glUniform4fv(colorLocation, 32, palette);
			glDrawArrays(GL_TRIANGLES, 0, 6);
		}
	}
	getLog().info("gl2_test: DEPTHDRAW step=draw_recorded mode=%s", modeName);
	sgxlDebugFlushFrame();
	getLog().info("gl2_test: DEPTHDRAW step=draw_flushed");
	sgxlDebugWaitIdle();
	getLog().info("gl2_test: DEPTHDRAW step=draw_idle");
	memset(m_depthDrawColour, 0, sizeof(m_depthDrawColour));
	m_depthDrawDepth = -1.0f;
	glReadPixels(64, 64, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, m_depthDrawColour);
	if (!noDepthAttach && !colorFboOnly)
	{
		glReadPixels(64, 64, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &m_depthDrawDepth);
	}
	const GLenum errorA = glGetError();
	if (program != 0)
	{
		glDisableVertexAttribArray((GLuint)positionLocation);
		glUseProgram(0);
		glDeleteProgram(program);
	}
	restoreMainVertexState();
	glDisable(GL_DEPTH_TEST);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
	glDeleteFramebuffers(1, &m_depthDrawFramebuffer);
	glDeleteRenderbuffers(1, &m_depthDrawRenderbuffer);
	glDeleteTextures(1, &m_depthDrawTexture);
	if (zlsFramebuffer != 0)
	{
		glDeleteFramebuffers(1, &zlsFramebuffer);
	}
	if (zlsTexture != 0)
	{
		glDeleteTextures(1, &zlsTexture);
	}
	m_depthDrawPhase = 2;
	m_depthDrawError = (uint32_t)errorA;
	const bool colourOk = expectBlack
		? (m_depthDrawColour[0] <= 8 && m_depthDrawColour[1] <= 8 &&
			m_depthDrawColour[2] <= 8 && m_depthDrawColour[3] <= 8)
		: expectBlue
		? (m_depthDrawColour[2] >= 247 && m_depthDrawColour[0] <= 8 &&
			m_depthDrawColour[1] <= 8)
		: expectRed
		? (m_depthDrawColour[0] >= 247 && m_depthDrawColour[1] <= 8 &&
			m_depthDrawColour[2] <= 8)
		: (m_depthDrawColour[1] >= 247 && m_depthDrawColour[0] <= 8 &&
			m_depthDrawColour[2] <= 8);
	const bool depthOk = (noDepthAttach || colorFboOnly) ? true :
		(m_depthDrawDepth > expectedDepth - 0.05f &&
			m_depthDrawDepth < expectedDepth + 0.05f);
	const bool pass = m_depthDrawStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE && colourOk &&
		depthOk && errorA == GL_NO_ERROR;
	getLog().info("gl2_test: DEPTHDRAWTEST mode=%s status=0x%04X colour=%02X%02X%02X "
		"depth=%.4f exp=%.2f err=0x%04X %s", modeName,
		(unsigned)m_depthDrawStatus, (unsigned)m_depthDrawColour[0],
		(unsigned)m_depthDrawColour[1], (unsigned)m_depthDrawColour[2],
		(double)m_depthDrawDepth, (double)expectedDepth, (unsigned)errorA,
		pass ? "PASS" : "FAIL");
}

void Gl2TestApp::runStencilSelfTest(void)
{
	if (!m_stencilTest || m_stencilPhase >= 2)
	{
		return;
	}
	if (m_stencilPhase == 0)
	{
		// Phase A: packed S8D24 FBO, clear colour + stencil to 0x5A, read GL_STENCIL_INDEX and
		// GL_DEPTH_STENCIL/UNSIGNED_INT_24_8 back.
		while (glGetError() != GL_NO_ERROR) {}
		static uint8_t zeroPixels[128 * 128 * 4];
		memset(zeroPixels, 0, sizeof(zeroPixels));
		glGenTextures(1, &m_stencilTexture);
		glBindTexture(GL_TEXTURE_2D, m_stencilTexture);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			zeroPixels);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindTexture(GL_TEXTURE_2D, 0);
		glGenRenderbuffers(1, &m_stencilRenderbuffer);
		glBindRenderbuffer(GL_RENDERBUFFER, m_stencilRenderbuffer);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, 128, 128);
		glGenFramebuffers(1, &m_stencilFramebuffer);
		glBindFramebuffer(GL_FRAMEBUFFER, m_stencilFramebuffer);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
			m_stencilTexture, 0);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, 0x821Au, GL_RENDERBUFFER,
			m_stencilRenderbuffer); // GL_DEPTH_STENCIL_ATTACHMENT
		// Re-bind after the attachments exist so the backend recreates the FBO with its
		// depth/stencil surface resolved.
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glBindFramebuffer(GL_FRAMEBUFFER, m_stencilFramebuffer);
		m_stencilStatus = (GLuint)glCheckFramebufferStatus(GL_FRAMEBUFFER);
		glViewport(0, 0, 128, 128);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_STENCIL_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_CULL_FACE);
		glDisable(GL_SCISSOR_TEST);
		glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
		glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
		glClearStencil(0x5A);
		glClear(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
		sgxlDebugFlushFrame();
		sgxlDebugWaitIdle();
		m_stencilClearRead = 0;
		m_stencilClearPacked = 0;
		memset(m_stencilClearColour, 0, sizeof(m_stencilClearColour));
		glReadPixels(64, 64, 1, 1, 0x1901u, GL_UNSIGNED_BYTE, &m_stencilClearRead);
		glReadPixels(64, 64, 1, 1, 0x84F9u, 0x84FAu, &m_stencilClearPacked);
		glReadPixels(64, 64, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, m_stencilClearColour);
		m_stencilErrorA = (uint32_t)glGetError();
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
		m_stencilPhase = 1;
		return;
	}
	// Phase B: stencil-tested FFP quad on the left half with ref 0x3C and REPLACE; the left
	// half must read stencil 0x3C and green colour, the right half must keep stencil 0x5A.
	glBindFramebuffer(GL_FRAMEBUFFER, m_stencilFramebuffer);
	glViewport(0, 0, 128, 128);
	while (glGetError() != GL_NO_ERROR) {}
	glUseProgram(0);
	glDisable(GL_DEPTH_TEST);
	glDisable(GL_BLEND);
	glDisable(GL_CULL_FACE);
	glDisable(GL_SCISSOR_TEST);
	glDisable(GL_TEXTURE_2D);
	glDisable(GL_LIGHTING);
	glDisable(GL_ALPHA_TEST);
	glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
	glEnable(GL_STENCIL_TEST);
	glStencilFunc(GL_ALWAYS, 0x3C, 0xFF);
	glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
	glStencilMask(0xFF);
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();
	glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
	glBegin(GL_QUADS);
	glVertex2f(-1.0f, -1.0f);
	glVertex2f(0.0f, -1.0f);
	glVertex2f(0.0f, 1.0f);
	glVertex2f(-1.0f, 1.0f);
	glEnd();
	sgxlDebugFlushFrame();
	sgxlDebugWaitIdle();
	uint8_t stencilInside = 0;
	uint8_t stencilOutside = 0;
	uint32_t packedInside = 0;
	uint8_t colourInside[4] = { 0, 0, 0, 0 };
	glReadPixels(32, 64, 1, 1, 0x1901u, GL_UNSIGNED_BYTE, &stencilInside);
	glReadPixels(96, 64, 1, 1, 0x1901u, GL_UNSIGNED_BYTE, &stencilOutside);
	glReadPixels(32, 64, 1, 1, 0x84F9u, 0x84FAu, &packedInside);
	glReadPixels(32, 64, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, colourInside);
	const GLenum errorB = glGetError();
	glDisable(GL_STENCIL_TEST);
	glStencilMask(0xFF);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
	glDeleteFramebuffers(1, &m_stencilFramebuffer);
	glDeleteRenderbuffers(1, &m_stencilRenderbuffer);
	glDeleteTextures(1, &m_stencilTexture);
	m_stencilPhase = 2;
	const bool clearStencilOk = m_stencilClearRead == 0x5Au &&
		((m_stencilClearPacked >> 24u) & 0xFFu) == 0x5Au;
	const bool clearColourOk = m_stencilClearColour[0] <= 8 &&
		m_stencilClearColour[1] <= 8 && m_stencilClearColour[2] >= 247;
	const bool insideOk = stencilInside == 0x3Cu &&
		((packedInside >> 24u) & 0xFFu) == 0x3Cu;
	const bool outsideOk = stencilOutside == 0x5Au;
	const bool colourOk = colourInside[1] >= 247 && colourInside[0] <= 8 &&
		colourInside[2] <= 8;
	const bool pass = m_stencilStatus == (GLuint)GL_FRAMEBUFFER_COMPLETE && clearStencilOk &&
		clearColourOk && insideOk && outsideOk && colourOk && m_stencilErrorA == 0 &&
		errorB == 0;
	getLog().info("gl2_test: STENCILTEST status=0x%04X clear=%02X/%08X clearColour=%02X%02X%02X "
		"inside=%02X/%08X outside=%02X drawColour=%02X%02X%02X err=0x%04X/0x%04X %s",
		(unsigned)m_stencilStatus, (unsigned)m_stencilClearRead,
		(unsigned)m_stencilClearPacked, (unsigned)m_stencilClearColour[0],
		(unsigned)m_stencilClearColour[1], (unsigned)m_stencilClearColour[2],
		(unsigned)stencilInside, (unsigned)packedInside, (unsigned)stencilOutside,
		(unsigned)colourInside[0], (unsigned)colourInside[1], (unsigned)colourInside[2],
		(unsigned)m_stencilErrorA, (unsigned)errorB, pass ? "PASS" : "FAIL");
}
void Gl2TestApp::runObjectLimitPreamble(void)
{
	// Create 40 textures, 10 programs, 80 buffers and 10 FBOs before the quadrant test
	// so its own texture/program/buffer/FBO objects are allocated at high table indices.
	// The quadrant test then draws with those high-index objects. All objects are
	// intentionally left alive until the app exits.
	static const char *const dummyVs =
		"attribute vec2 aPosition;\n"
		"void main() { gl_Position = vec4(aPosition, 0.0, 1.0); }\n";
	static const char *const dummyFs =
		"precision mediump float;\n"
		"void main() { gl_FragColor = vec4(1.0); }\n";
	uint32_t texturesOk = 0u, programsOk = 0u, buffersOk = 0u, fbosOk = 0u;
	while (glGetError() != GL_NO_ERROR) {}
	for (uint32_t i = 0u; i < 40u; i++)
	{
		GLuint texture = 0u;
		glGenTextures(1, &texture);
		if (texture == 0u)
		{
			continue;
		}
		glBindTexture(GL_TEXTURE_2D, texture);
		static const uint8_t pixels[8u * 8u * 4u] = { 0u };
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			pixels);
		glBindTexture(GL_TEXTURE_2D, 0);
		if (texture != 0u) { texturesOk++; }
	}
	for (uint32_t i = 0u; i < 10u; i++)
	{
		const GLuint vs = glCreateShader(GL_VERTEX_SHADER);
		const GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
		glShaderSource(vs, 1, &dummyVs, 0);
		glShaderSource(fs, 1, &dummyFs, 0);
		glCompileShader(vs);
		glCompileShader(fs);
		const GLuint program = glCreateProgram();
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		glLinkProgram(program);
		GLint linked = 0;
		glGetProgramiv(program, GL_LINK_STATUS, &linked);
		glDeleteShader(vs);
		glDeleteShader(fs);
		if (program != 0u && linked != 0) { programsOk++; }
	}
	for (uint32_t i = 0u; i < 80u; i++)
	{
		GLuint buffer = 0u;
		static const float data[16] = { 0.0f };
		glGenBuffers(1, &buffer);
		if (buffer == 0u)
		{
			continue;
		}
		glBindBuffer(GL_ARRAY_BUFFER, buffer);
		glBufferData(GL_ARRAY_BUFFER, (GLsizei)sizeof(data), data, GL_STATIC_DRAW);
		if (buffer != 0u) { buffersOk++; }
	}
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	GLuint dummyFbos[10] = { 0u };
	GLuint dummyRbos[10] = { 0u };
	for (uint32_t i = 0u; i < 10u; i++)
	{
		glGenFramebuffers(1, &dummyFbos[i]);
		glGenRenderbuffers(1, &dummyRbos[i]);
		glBindFramebuffer(GL_FRAMEBUFFER, dummyFbos[i]);
		glBindRenderbuffer(GL_RENDERBUFFER, dummyRbos[i]);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 64, 64);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_RENDERBUFFER, dummyRbos[i]);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
		{
			fbosOk++;
		}
	}
	GLint savedViewport[4] = { 0, 0, 0, 0 };
	GLfloat savedClear[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	glGetIntegerv(GL_VIEWPORT, savedViewport);
	glGetFloatv(GL_COLOR_CLEAR_VALUE, savedClear);
	uint8_t pixel[4] = { 0u, 0u, 0u, 0u };
	if (fbosOk == 10u)
	{
		glBindFramebuffer(GL_FRAMEBUFFER, dummyFbos[9]);
		glViewport(0, 0, 64, 64);
		glDisable(GL_SCISSOR_TEST);
		glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
	}
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glBindRenderbuffer(GL_RENDERBUFFER, 0);
	glViewport(savedViewport[0], savedViewport[1], savedViewport[2], savedViewport[3]);
	glClearColor(savedClear[0], savedClear[1], savedClear[2], savedClear[3]);
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	glBindTexture(GL_TEXTURE_2D, 0);
	glUseProgram(0);
	const GLenum error = glGetError();
	const bool pixelOk = pixel[0] >= 55u && pixel[0] <= 73u &&
		pixel[1] >= 119u && pixel[1] <= 137u &&
		pixel[2] >= 182u && pixel[2] <= 200u && pixel[3] >= 247u;
	const bool pass = texturesOk == 40u && programsOk == 10u && buffersOk == 80u &&
		fbosOk == 10u && pixelOk && error == 0u;
	getLog().info("gl2_test: OBJLIMITTEST textures=%u programs=%u buffers=%u fbos=%u "
		"pixel=%02X%02X%02X%02X err=0x%04X %s", (unsigned)texturesOk,
		(unsigned)programsOk, (unsigned)buffersOk, (unsigned)fbosOk, pixel[0], pixel[1],
		pixel[2], pixel[3], (unsigned)error, pass ? "PASS" : "FAIL");
}

void Gl2TestApp::runEtc1SelfTest(void)
{
	if (m_etc1Ready)
	{
		return;
	}
	m_etc1Ready = true;
	if (m_objLimitTest)
	{
		runObjectLimitPreamble();
	}
	// Build the compressed 8x8 image for the selected format: four solid 4x4 blocks arranged
	// red/green/blue/white (block (0,0) red, (1,0) green, (0,1) blue, (1,1) white).
	static uint8_t compressedData[1024];
	static uint8_t palettedImage[1024 + 64];
	uint32_t compressedSize = 0u;
	const void *uploadData = compressedData;
	const bool intensityFormat = m_compressedInternalFormat == GL_INTENSITY;
	if (intensityFormat)
	{
		// GL_INTENSITY: single component expanded to RGBA (GXM U8_RRRR).
		static const uint8_t kIntensity[4] = { 64u, 128u, 192u, 255u };
		for (uint32_t y = 0u; y < 8u; y++)
		{
			for (uint32_t x = 0u; x < 8u; x++)
			{
				compressedData[y * 8u + x] = kIntensity[(y / 4u) * 2u + x / 4u];
			}
		}
		compressedSize = 8u * 8u;
	}
	const bool yuvFormat = m_compressedInternalFormat >= SGXL_YUV420P_NV12_BT601 &&
		m_compressedInternalFormat <= SGXL_YVU420P_BT709;
	static uint8_t yuvData[16 * 16 + 8 * 8 * 2];
	if (yuvFormat)
	{
		// YUV420P (planar Y/U/V), 16x16 because the GXM three-plane YUV format requires a width
		// multiple of 16. Neutral chroma, Y quadrant levels 235/128/64/16: BT601 limited-range
		// decode gives roughly 255/130/56/0.
		static const uint8_t kYuvLevels[4] = { 235u, 128u, 64u, 16u };
		for (uint32_t y = 0u; y < 16u; y++)
		{
			for (uint32_t x = 0u; x < 16u; x++)
			{
				yuvData[y * 16u + x] = m_yuvWhite ? 255u
					: kYuvLevels[(y / 8u) * 2u + x / 8u];
			}
		}
		if (m_yuvNv12)
		{
			// Semi-planar NV12: 8 rows of 8 interleaved UV pairs, all neutral (128,128).
			for (uint32_t i = 0u; i < 128u; i++) { yuvData[256u + i] = 128u; }
		}
		else
		{
			for (uint32_t i = 0u; i < 64u; i++)
			{
				yuvData[256u + i] = 128u;       // U plane
				yuvData[256u + 64u + i] = 128u; // V plane
			}
		}
		compressedSize = 256u + 128u;
	}
	const bool resolutionFormat = m_compressedInternalFormat == 0xF004u ||
		m_compressedInternalFormat == 0xF005u ||
		m_compressedInternalFormat == 0xF006u ||
		m_compressedInternalFormat == 0xF008u ||
		m_compressedInternalFormat == 0xF009u ||
		m_compressedInternalFormat == 0xF00Au ||
		m_compressedInternalFormat == 0xF00Bu;
	uint32_t resolutionTexWidth = 8u;
	uint32_t resolutionTexHeight = 8u;
	static uint8_t *largeQuadData = 0;
	if (resolutionFormat)
	{
		// RGBA8 quadrant texture: red/green/blue/white, fullscreen quad sampled at the
		// quarter points of whatever display resolution the app initialised.
		static const uint8_t kResolutionColours[4][4] = {
			{ 255u, 0u, 0u, 255u }, { 0u, 255u, 0u, 255u },
			{ 0u, 0u, 255u, 255u }, { 255u, 255u, 255u, 255u }
		};
		if (m_largeQuadTexture)
		{
			// ~8 MiB RGBA texture (~11 MiB with its mip chain): forces a heap extension
			// (auto-extend/spillover/threshold chain) when the initial sgxl_texture_heap is
			// smaller than the texture, then samples the texture from the new heap block.
			resolutionTexWidth = 1920u;
			resolutionTexHeight = 1088u;
			largeQuadData = (uint8_t *)malloc((size_t)resolutionTexWidth *
				resolutionTexHeight * 4u);
			if (largeQuadData != 0)
			{
				for (uint32_t y = 0u; y < resolutionTexHeight; y++)
				{
					for (uint32_t x = 0u; x < resolutionTexWidth; x++)
					{
						const uint32_t quadrant = (y >= resolutionTexHeight / 2u ? 2u : 0u) +
							(x >= resolutionTexWidth / 2u ? 1u : 0u);
						memcpy(largeQuadData + ((size_t)y * resolutionTexWidth + x) * 4u,
							kResolutionColours[quadrant], 4u);
					}
				}
			}
			else
			{
				resolutionTexWidth = 8u;
				resolutionTexHeight = 8u;
			}
		}
		if (largeQuadData == 0)
		{
			for (uint32_t y = 0u; y < 8u; y++)
			{
				for (uint32_t x = 0u; x < 8u; x++)
				{
					const uint32_t quadrant = (y / 4u) * 2u + x / 4u;
					memcpy(compressedData + (y * 8u + x) * 4u, kResolutionColours[quadrant], 4u);
				}
			}
			compressedSize = 8u * 8u * 4u;
		}
	}
	const bool texFloatFormat = m_compressedInternalFormat == 0xF001u;
	const bool texHalfFormat = m_compressedInternalFormat == 0xF002u;
	const bool texAbgrFormat = m_compressedInternalFormat == 0xF003u;
	static float floatData[8 * 8 * 4];
	static uint8_t halfData[8 * 8 * 8];
	if (texFloatFormat || texHalfFormat || texAbgrFormat)
	{
		// Quadrant values (bottom-left..top-right): 1.0/0.5/0.25/0.0 for the float and half
		// uploads, solid red/green/blue/white for the ABGR upload.
		static const float kFloatQuadrants[4] = { 1.0f, 0.5f, 0.25f, 0.0f };
		static const uint16_t kHalfQuadrants[4] = { 0x3C00u, 0x3800u, 0x3400u, 0x0000u };
		static const uint8_t kAbgrQuadrants[4][4] = {
			{ 255u, 0u, 0u, 255u },    // red   (A,B,G,R)
			{ 255u, 0u, 255u, 0u },    // green
			{ 255u, 255u, 0u, 0u },    // blue
			{ 255u, 255u, 255u, 255u } // white
		};
		for (uint32_t y = 0u; y < 8u; y++)
		{
			for (uint32_t x = 0u; x < 8u; x++)
			{
				const uint32_t quadrant = (y / 4u) * 2u + x / 4u;
				if (texFloatFormat)
				{
					float *pixel = floatData + (y * 8u + x) * 4u;
					pixel[0] = pixel[1] = pixel[2] = kFloatQuadrants[quadrant];
					pixel[3] = 1.0f;
				}
				else if (texHalfFormat)
				{
					uint16_t *pixel = (uint16_t *)(halfData + (y * 8u + x) * 8u);
					pixel[0] = pixel[1] = pixel[2] = kHalfQuadrants[quadrant];
					pixel[3] = 0x3C00u;
				}
				else
				{
					memcpy(compressedData + (y * 8u + x) * 4u, kAbgrQuadrants[quadrant], 4u);
				}
			}
		}
		compressedSize = 8u * 8u * 4u;
	}
	const bool rgba16fFormat = m_compressedInternalFormat == GL_RGBA16F;
	if (rgba16fFormat)
	{
		// RGBA16F: quadrant grey levels 0.5/0.25/0.75/1.0 uploaded as GL_FLOAT.
		static const float kFloatValues[4] = { 0.5f, 0.25f, 0.75f, 1.0f };
		for (uint32_t y = 0u; y < 8u; y++)
		{
			for (uint32_t x = 0u; x < 8u; x++)
			{
				const uint32_t quadrant = (y / 4u) * 2u + x / 4u;
				float *pixel = floatData + (y * 8u + x) * 4u;
				pixel[0] = kFloatValues[quadrant];
				pixel[1] = kFloatValues[quadrant];
				pixel[2] = kFloatValues[quadrant];
				pixel[3] = 1.0f;
			}
		}
		compressedSize = 8u * 8u * 4u * 4u;
	}
	const bool pvrtcFormat = m_compressedInternalFormat == 0x8C00u ||
		m_compressedInternalFormat == 0x8C01u || m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_4BPPV1_IMG ||
		m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_2BPPV1_IMG || m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_2BPPV2_IMG ||
		m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_4BPPV2_IMG;
	if (pvrtcFormat)
	{
		// PVRTC test image: all-0xFF blocks (a solid opaque colour in PVRTC); the quadrant
		// readback expects white.
		uint32_t bytes = 0u;
		if (m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_4BPPV1_IMG) { bytes = 32u; }       // V1 4bpp 8x8
		else if (m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_2BPPV1_IMG) { bytes = 32u; }  // V1 2bpp 8x8
		else if (m_compressedInternalFormat == GL_COMPRESSED_RGBA_PVRTC_4BPPV2_IMG) { bytes = 32u; }  // V2 4bpp 8x8
		else { bytes = 16u; }                                             // V2 2bpp 8x8
		memset(compressedData, 0xFF, bytes);
		compressedSize = bytes;
	}
	const bool srgbFormat = m_compressedInternalFormat == GL_SRGB8_ALPHA8;
	if (srgbFormat)
	{
		// sRGB texture: encode 8-bit sRGB values, the hardware gamma mode decodes them to linear
		// on sample. Quadrant values 128/64/192/255 -> linear 55/13/134/255.
		static const uint8_t kSrgbValues[4] = { 128u, 64u, 192u, 255u };
		for (uint32_t y = 0u; y < 8u; y++)
		{
			for (uint32_t x = 0u; x < 8u; x++)
			{
				const uint32_t quadrant = (y / 4u) * 2u + x / 4u;
				uint8_t *pixel = compressedData + (y * 8u + x) * 4u;
				pixel[0] = kSrgbValues[quadrant];
				pixel[1] = kSrgbValues[quadrant];
				pixel[2] = kSrgbValues[quadrant];
				pixel[3] = 255u;
			}
		}
		compressedSize = 8u * 8u * 4u;
	}
	const bool bgraFormat = m_compressedInternalFormat == GL_BGRA;
	if (bgraFormat)
	{
		// GL_BGRA upload: quadrant colours red/green/blue/white in B,G,R,A byte order.
		static const uint8_t kBgraColours[4][4] = {
			{ 0u, 0u, 255u, 255u },    // red
			{ 0u, 255u, 0u, 255u },    // green
			{ 255u, 0u, 0u, 255u },    // blue
			{ 255u, 255u, 255u, 255u } // white
		};
		for (uint32_t y = 0u; y < 8u; y++)
		{
			for (uint32_t x = 0u; x < 8u; x++)
			{
				const uint32_t quadrant = (y / 4u) * 2u + x / 4u;
				memcpy(compressedData + (y * 8u + x) * 4u, kBgraColours[quadrant], 4u);
			}
		}
		compressedSize = 8u * 8u * 4u;
	}
	const bool singleChannelFormat = m_compressedInternalFormat == GL_LUMINANCE ||
		m_compressedInternalFormat == GL_LUMINANCE_ALPHA;
	if (singleChannelFormat)
	{
		// L8/A8L8: quadrant luminance values 32/96/160/224 (alpha constant for LA8).
		static const uint8_t kLuminance[4] = { 32u, 96u, 160u, 224u };
		const bool la8 = m_compressedInternalFormat == GL_LUMINANCE_ALPHA;
		const uint32_t bpp = la8 ? 2u : 1u;
		for (uint32_t y = 0u; y < 8u; y++)
		{
			for (uint32_t x = 0u; x < 8u; x++)
			{
				const uint32_t quadrant = (y / 4u) * 2u + x / 4u;
				uint8_t *pixel = compressedData + (y * 8u + x) * bpp;
				pixel[0] = kLuminance[quadrant];
				if (la8) { pixel[1] = 255u; }
			}
		}
		compressedSize = 8u * 8u * bpp;
	}
	else if (m_compressedInternalFormat >= 0x8B90u &&
		m_compressedInternalFormat <= 0x8B99u)
	{
		// GL_OES_compressed_paletted_texture: inline RGBA8 palette followed by index data.
		const bool p8 = m_compressedInternalFormat >= 0x8B95u;
		const uint32_t paletteCount = p8 ? 256u : 16u;
		const uint32_t paletteBytes = paletteCount * 4u;
		static const uint8_t kPaletteColours[4][4] = {
			{ 255u, 0u, 0u, 255u },   // red
			{ 0u, 255u, 0u, 255u },   // green
			{ 0u, 0u, 255u, 255u },   // blue
			{ 255u, 255u, 255u, 255u } // white
		};
		memset(palettedImage, 0, sizeof(palettedImage));
		for (uint32_t entry = 0u; entry < 4u; entry++)
		{
			memcpy(palettedImage + entry * 4u, kPaletteColours[entry], 4u);
		}
		uint8_t *indices = palettedImage + paletteBytes;
		uint32_t indexBytes = 0u;
		if (p8)
		{
			for (uint32_t y = 0u; y < 8u; y++)
			{
				for (uint32_t x = 0u; x < 8u; x++)
				{
					indices[y * 8u + x] = (uint8_t)((y / 4u) * 2u + x / 4u);
				}
			}
			indexBytes = 8u * 8u;
		}
		else
		{
			for (uint32_t y = 0u; y < 8u; y++)
			{
				for (uint32_t x = 0u; x < 8u; x += 2u)
				{
					const uint8_t index = (uint8_t)((y / 4u) * 2u + x / 4u);
					indices[y * 4u + x / 2u] = (uint8_t)((index << 4u) | index);
				}
			}
			indexBytes = 8u * 4u;
		}
		compressedSize = paletteBytes + indexBytes;
		uploadData = palettedImage;
	}
	else if (m_compressedInternalFormat == 0x8D64u)
	{
		// ETC1: individual mode, base nibbles 0xF/0x0, table 0 index 2 (modifier -2) -> 253.
		static const uint8_t kEtc1Data[32] = {
			0xFFu, 0x00u, 0x00u, 0x00u, 0x7Fu, 0xFFu, 0x80u, 0x00u,
			0x00u, 0xFFu, 0x00u, 0x00u, 0x7Fu, 0xFFu, 0x80u, 0x00u,
			0x00u, 0x00u, 0xFFu, 0x00u, 0x7Fu, 0xFFu, 0x80u, 0x00u,
			0xFFu, 0xFFu, 0xFFu, 0x00u, 0x7Fu, 0xFFu, 0x80u, 0x00u
		};
		memcpy(compressedData, kEtc1Data, sizeof(kEtc1Data));
		compressedSize = sizeof(kEtc1Data);
	}
	else if (m_compressedInternalFormat == GL_COMPRESSED_RGBA8_ETC2_EAC)
	{
		// ETC2/EAC: ETC2 differential mode colour block (same modifier tables as ETC1) plus a
		// zeroed EAC alpha block; only RGB is verified for this format.
		// ETC1/ETC2 bit layout used by the Google/detex decoders: R5 at bits 31:27, G5 at
		// 23:19, B5 at 15:11, table selectors at 7:5/4:2, differential flag at bit 1
		// (0xF8000002 = differential mode, R5=31, deltas 0).
		static const uint32_t kEtc2High[4] = { 0xF8000002u, 0x00F80002u, 0x0000F802u,
			0xF8F8F802u };
		static const uint8_t kEtc2Low[4] = { 0x7Fu, 0xFFu, 0x80u, 0x00u };
		for (uint32_t block = 0u; block < 4u; block++)
		{
			// GL ETC2/EAC RGBA8 block layout: 8-byte EAC alpha block first, then the 8-byte
			// ETC2 colour block. The zeroed EAC alpha block is meaningless for this test (only
			// RGB is verified).
			uint8_t *out = compressedData + block * 16u;
			for (uint32_t i = 0u; i < 8u; i++) { out[i] = 0u; }
			const uint32_t high = kEtc2High[block];
			out[8] = (uint8_t)(high >> 24u);
			out[9] = (uint8_t)(high >> 16u);
			out[10] = (uint8_t)(high >> 8u);
			out[11] = (uint8_t)high;
			for (uint32_t i = 0u; i < 4u; i++) { out[12u + i] = kEtc2Low[i]; }
		}
		compressedSize = 4u * 16u;
	}
	else if (m_compressedInternalFormat == GL_COMPRESSED_RED_RGTC1)
	{
		// RGTC1 (BC4): solid red-channel blocks, values 255/128/0/64.
		static const uint8_t kRgtc1Values[4] = { 255u, 128u, 0u, 64u };
		for (uint32_t block = 0u; block < 4u; block++)
		{
			uint8_t *out = compressedData + block * 8u;
			out[0] = kRgtc1Values[block];
			out[1] = 0u;
			for (uint32_t i = 2u; i < 8u; i++) { out[i] = 0u; }
		}
		compressedSize = 4u * 8u;
	}
	else if (m_compressedInternalFormat == GL_COMPRESSED_RG_RGTC2)
	{
		// RGTC2 (BC5): two BC4 blocks per 4x4 (R then G), pairs (255,0)/(0,255)/(255,255)/
		// (128,64).
		static const uint8_t kRgtc2Values[4][2] = {
			{ 255u, 0u }, { 0u, 255u }, { 255u, 255u }, { 128u, 64u }
		};
		for (uint32_t block = 0u; block < 4u; block++)
		{
			uint8_t *out = compressedData + block * 16u;
			for (uint32_t channel = 0u; channel < 2u; channel++)
			{
				uint8_t *bc4 = out + channel * 8u;
				bc4[0] = kRgtc2Values[block][channel];
				bc4[1] = 0u;
				for (uint32_t i = 2u; i < 8u; i++) { bc4[i] = 0u; }
			}
		}
		compressedSize = 4u * 16u;
	}
	else if (m_compressedInternalFormat == GL_ATC_RGB_AMD ||
		m_compressedInternalFormat == GL_ATC_RGBA_EXPLICIT_ALPHA_AMD || m_compressedInternalFormat == GL_ATC_RGBA_INTERPOLATED_ALPHA_AMD)
	{
		// ATC: color0 == color1 (RGB565) with all interpolation indices 0 -> solid colour.
		static const uint16_t kAtcColours[4] = { 0xF800u, 0x07E0u, 0x001Fu, 0xFFFFu };
		const uint32_t blockBytes = m_compressedInternalFormat == GL_ATC_RGB_AMD ? 8u : 16u;
		for (uint32_t block = 0u; block < 4u; block++)
		{
			uint8_t *out = compressedData + block * blockBytes;
			const uint16_t colour = kAtcColours[block];
			out[0] = (uint8_t)(colour & 0xFFu);
			out[1] = (uint8_t)(colour >> 8u);
			out[2] = out[0];
			out[3] = out[1];
			// ATC: color0 with bit15 set selects the three-colour mode where index 3 maps to
			// color1; use index 3 for those blocks so all four are the expected solid colour.
			const uint32_t indexBits = (colour & 0x8000u) != 0u ? 0xFFFFFFFFu : 0x00000000u;
			out[4] = (uint8_t)indexBits;
			out[5] = (uint8_t)(indexBits >> 8u);
			out[6] = (uint8_t)(indexBits >> 16u);
			out[7] = (uint8_t)(indexBits >> 24u);
			if (blockBytes == 8u)
			{
				// RGB-only ATC block: already complete (colour + indices).
			}
			else if (m_compressedInternalFormat == GL_ATC_RGBA_EXPLICIT_ALPHA_AMD)
			{
				// ATC explicit alpha: 4-bit alpha per texel, all 0xF (opaque).
				for (uint32_t i = 8u; i < 16u; i++) { out[i] = 0xFFu; }
			}
			else
			{
				// ATC interpolated alpha: alpha0 = alpha1 = 255, all indices 0 -> opaque.
				out[8] = 0xFFu;
				out[9] = 0xFFu;
				for (uint32_t i = 10u; i < 16u; i++) { out[i] = 0x00u; }
			}
		}
		compressedSize = 4u * blockBytes;
	}
	else if (m_compressedInternalFormat == 0x83F0u ||
		m_compressedInternalFormat == 0x83F1u ||
		m_compressedInternalFormat == 0x83F2u ||
		m_compressedInternalFormat == 0x83F3u)
	{
		// DXT: solid colour blocks (color0 == color1 in RGB565 with all indices 0). DXT1 uses
		// 8-byte blocks, DXT3/DXT5 16-byte blocks (alpha part opaque).
		static const uint16_t kColours[4] = { 0xF800u, 0x07E0u, 0x001Fu, 0xFFFFu };
		const uint32_t blockBytes = (m_compressedInternalFormat == 0x83F0u ||
			m_compressedInternalFormat == 0x83F1u) ? 8u : 16u;
		for (uint32_t block = 0u; block < 4u; block++)
		{
			uint8_t *out = compressedData + block * blockBytes;
			if (blockBytes == 16u)
			{
				if (m_compressedInternalFormat == 0x83F2u)
				{
					// DXT3: 4-bit alpha per texel, all 0xF (opaque).
					for (uint32_t i = 0u; i < 8u; i++) { out[i] = 0xFFu; }
				}
				else
				{
					// DXT5: alpha0=255, alpha1=0, all indices 0 -> alpha 255.
					out[0] = 0xFFu; out[1] = 0x00u;
					for (uint32_t i = 2u; i < 8u; i++) { out[i] = 0x00u; }
				}
				out += 8u;
			}
			const uint16_t colour = kColours[block];
			out[0] = (uint8_t)(colour & 0xFFu);
			out[1] = (uint8_t)(colour >> 8u);
			out[2] = out[0];
			out[3] = out[1];
			for (uint32_t i = 4u; i < blockBytes - (blockBytes == 16u ? 8u : 0u); i++)
			{
				out[i] = 0u;
			}
		}
		compressedSize = 4u * blockBytes;
	}
	static const char *const kEtc1VertexShader =
		"attribute vec2 aPosition;\n"
		"attribute vec2 aTexCoord;\n"
		"varying vec2 vTexCoord;\n"
		"void main()\n"
		"{\n"
		"	gl_Position = vec4(aPosition, 0.0, 1.0);\n"
		"	vTexCoord = aTexCoord;\n"
		"}\n";
	static const char *const kEtc1FragmentShader =
		"precision mediump float;\n"
		"uniform sampler2D uTex;\n"
		"uniform float uScale;\n"
		"varying vec2 vTexCoord;\n"
		"void main()\n"
		"{\n"
		"	gl_FragColor = texture2D(uTex, vTexCoord) * uScale;\n"
		"}\n";
	while (glGetError() != GL_NO_ERROR) {}
	glGenTextures(1, &m_etc1Texture);
	glBindTexture(GL_TEXTURE_2D, m_etc1Texture);
	if (resolutionFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)resolutionTexWidth,
			(GLsizei)resolutionTexHeight, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			largeQuadData != 0 ? largeQuadData : compressedData);
		if (largeQuadData != 0)
		{
			free(largeQuadData);
			largeQuadData = 0;
		}
	}
	else if (texFloatFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA, GL_FLOAT, floatData);
	}
	else if (texHalfFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA, 0x8D61, halfData);
	}
	else if (texAbgrFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, 0x8000, GL_UNSIGNED_BYTE,
			compressedData);
	}
	else if (intensityFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, 0x8049, 8, 8, 0, 0x8049, GL_UNSIGNED_BYTE,
			compressedData);
	}
	else if (yuvFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, (GLint)m_compressedInternalFormat, 16, 16, 0,
			GL_RGBA, GL_UNSIGNED_BYTE, yuvData);
	}
	else if (rgba16fFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, 0x881A, 8, 8, 0, GL_RGBA, GL_FLOAT, floatData);
	}
	else if (srgbFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, 0x8C43, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			compressedData);
	}
	else if (bgraFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_BGRA, GL_UNSIGNED_BYTE,
			compressedData);
	}
	else if (singleChannelFormat)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, (GLint)m_compressedInternalFormat, 8, 8, 0,
			(GLenum)m_compressedInternalFormat, GL_UNSIGNED_BYTE, compressedData);
	}
	else
	{
		glCompressedTexImage2D(GL_TEXTURE_2D, 0, (GLenum)m_compressedInternalFormat, 8, 8, 0,
			(GLsizei)compressedSize, uploadData);
	}
	m_etc1CompressError = glGetError();
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindTexture(GL_TEXTURE_2D, 0);
	GLuint vs = glCreateShader(GL_VERTEX_SHADER);
	glShaderSource(vs, 1, &kEtc1VertexShader, 0);
	glCompileShader(vs);
	GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
	glShaderSource(fs, 1, &kEtc1FragmentShader, 0);
	glCompileShader(fs);
	m_etc1Program = glCreateProgram();
	glAttachShader(m_etc1Program, vs);
	glAttachShader(m_etc1Program, fs);
	glLinkProgram(m_etc1Program);
	glGetProgramiv(m_etc1Program, GL_LINK_STATUS, &m_etc1LinkStatus);
	static const GLfloat triangleQuad[24] = {
		-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,
		1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 0.0f, 0.0f,
		1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1.0f
	};
	// GL_QUADS/GL_POLYGON order: BL, BR, TR, TL. GL_QUAD_STRIP order: BL, BR, TL, TR.
	static const GLfloat quadOrder[16] = {
		-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,
		1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1.0f
	};
	static const GLfloat stripOrder[16] = {
		-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,
		-1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f
	};
	const void *quadUploadData = triangleQuad;
	GLsizeiptr quadUploadBytes = (GLsizeiptr)sizeof(triangleQuad);
	if (m_quadPrimitiveMode == GL_QUADS || m_quadPrimitiveMode == GL_POLYGON)
	{
		quadUploadData = quadOrder;
		quadUploadBytes = (GLsizeiptr)sizeof(quadOrder);
	}
	else if (m_quadPrimitiveMode == GL_QUAD_STRIP)
	{
		quadUploadData = stripOrder;
		quadUploadBytes = (GLsizeiptr)sizeof(stripOrder);
	}
	glGenBuffers(1, &m_etc1Vbo);
	glBindBuffer(GL_ARRAY_BUFFER, m_etc1Vbo);
	glBufferData(GL_ARRAY_BUFFER, quadUploadBytes, quadUploadData, GL_STATIC_DRAW);
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	if (m_quadIndexed)
	{
		static const GLushort quadIndices[4] = { 0u, 1u, 2u, 3u };
		glGenBuffers(1, &m_quadElementBuffer);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_quadElementBuffer);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(quadIndices), quadIndices,
			GL_STATIC_DRAW);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
	}
	m_etc1PositionLocation = glGetAttribLocation(m_etc1Program, "aPosition");
	m_etc1TexCoordLocation = glGetAttribLocation(m_etc1Program, "aTexCoord");
	m_etc1SamplerLocation = glGetUniformLocation(m_etc1Program, "uTex");
	m_etc1ScaleLocation = glGetUniformLocation(m_etc1Program, "uScale");
	glUseProgram(m_etc1Program);
	if (m_etc1PositionLocation >= 0)
	{
		glEnableVertexAttribArray((GLuint)m_etc1PositionLocation);
	}
	if (m_etc1TexCoordLocation >= 0)
	{
		glEnableVertexAttribArray((GLuint)m_etc1TexCoordLocation);
	}
	glBindBuffer(GL_ARRAY_BUFFER, m_etc1Vbo);
	if (m_etc1PositionLocation >= 0)
	{
		glVertexAttribPointer((GLuint)m_etc1PositionLocation, 2, GL_FLOAT, GL_FALSE,
			(GLsizei)(4 * sizeof(GLfloat)), reinterpret_cast<const void *>(0));
	}
	if (m_etc1TexCoordLocation >= 0)
	{
		glVertexAttribPointer((GLuint)m_etc1TexCoordLocation, 2, GL_FLOAT, GL_FALSE,
			(GLsizei)(4 * sizeof(GLfloat)),
			reinterpret_cast<const void *>(static_cast<uintptr_t>(2 * sizeof(GLfloat))));
	}
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	glUseProgram(0);
	getLog().info("gl2_test: COMPRESSED setup format=0x%04X tex=%u program=%u link=%d pos=%d "
		"uv=%d sampler=%d compressErr=0x%04X", (unsigned)m_compressedInternalFormat,
		(unsigned)m_etc1Texture, (unsigned)m_etc1Program,
		(int)m_etc1LinkStatus, (int)m_etc1PositionLocation, (int)m_etc1TexCoordLocation,
		(int)m_etc1SamplerLocation, (unsigned)m_etc1CompressError);
}
int32_t Gl2TestApp::onInitialize(void)
	{
		loadFrameLimit();
		// Optional init-only verbose logging (ux0:data/sgxl_log_verbose_init.txt): raise the
		// sgxl log level to INFO for the initialization/option-application phase, then restore
		// WARNING before rendering so per-frame logging does not slow the frame loop.
		bool verboseInitLogging = false;
		{
			FILE *verboseInitFlag = fopen("ux0:data/sgxl_log_verbose_init.txt", "rb");
			if (verboseInitFlag != 0)
			{
				fclose(verboseInitFlag);
				verboseInitLogging = true;
				sgxlSetLogLevel(2);
			}
		}
		{
			/* Bind the colour varying to the COLOR semantic instead of the translator
			 * default (TEXCOORD), so the vertex record carries vColor as a COLOR semantic
			 * attribute. */
			/* The VitaGL-compatible API takes the name string directly (the declared
			 * parameter is a char** like glTransformFeedbackVaryings, but the
			 * implementation strcpy's the pointer value). */
			vglAddSemanticBindingHint(
				reinterpret_cast<const GLchar *const *>("vColor"), SGXL_TYPE_COLOR);
		}
		m_sgxlInitialized = false;
		m_vertexShader = 0;
		m_fragmentShader = 0;
		m_program = 0;
		m_vertexBuffer = 0;
		m_positionLocation = -1;
		m_colorLocation = -1;
		m_mvpLocation = -1;
		m_drawReady = false;
		m_frameTimeSumUsec = 0;
		m_readbackPendingAdjustUsec = 0;
		m_frameTimeSamples = 0;
		m_frameCount = 0;
		m_glErrorCount = 0;

		getLog().info("gl2_test: BEGIN GL2 (GLSL ES 2.0) rotating triangle test");
		getLog().info("gl2_test: compile-time SGXL_VERSION=0x%08X (v%u.%u.%u)",
			(unsigned int)SGXL_VERSION,
			(unsigned int)SGXL_VERSION_MAJOR,
			(unsigned int)SGXL_VERSION_MINOR,
			(unsigned int)SGXL_VERSION_PATCH);

		{
		FILE *singleBufferFlag = fopen("ux0:data/sgxl_single_buffer.txt", "rb");
		if (singleBufferFlag != 0)
		{
			fclose(singleBufferFlag);
			vglSetDisplayBufferCount(1);
			getLog().info("gl2_test: single display buffer requested");
		}
	}
	{
		FILE *viewportFlag = fopen("ux0:data/sgxl_gl2_viewport.txt", "rb");
	if (viewportFlag != 0)
	{
		fclose(viewportFlag);
		m_viewportTest = true;
	}
	FILE *swapResFlag = fopen("ux0:data/sgxl_gl2_swapres.txt", "rb");
	if (swapResFlag != 0)
	{
		fclose(swapResFlag);
		m_swapResTest = true;
	}
	FILE *halfHdFlag = fopen("ux0:data/sgxl_gl2_halfhd.txt", "rb");
		if (halfHdFlag != 0)
		{
			fclose(halfHdFlag);
			m_resolutionTest = true;
			m_resolutionWidth = 1280u;
			m_resolutionHeight = 725u;
		}
		FILE *fullHdFlag = fopen("ux0:data/sgxl_gl2_fullhd.txt", "rb");
		if (fullHdFlag != 0)
		{
			fclose(fullHdFlag);
			m_resolutionTest = true;
			m_resolutionWidth = 1920u;
			m_resolutionHeight = 1088u;
		}
		// Arbitrary custom resolution: sgxl accepts any framebuffer size up to the
		// device maximum; file content is "WxH" (e.g. 800x480).
		FILE *customResFlag = fopen("ux0:data/sgxl_gl2_customres.txt", "rb");
		if (customResFlag != 0)
		{
			char customResText[32] = { 0 };
			const size_t customResRead = fread(customResText, 1,
				sizeof(customResText) - 1u, customResFlag);
			fclose(customResFlag);
			(void)customResRead;
			int customWidth = 0;
			int customHeight = 0;
			if (sscanf(customResText, "%dx%d", &customWidth, &customHeight) == 2 &&
				customWidth > 0 && customHeight > 0)
			{
				m_resolutionTest = true;
				m_resolutionWidth = (uint32_t)customWidth;
				m_resolutionHeight = (uint32_t)customHeight;
			}
		}
		FILE *texGrowFlag = fopen("ux0:data/sgxl_gl2_texgrow.txt", "rb");
		if (texGrowFlag != 0)
		{
			fclose(texGrowFlag);
			m_etc1Test = true;
			m_compressedInternalFormat = 0xF004u;
			m_largeQuadTexture = true;
		}
		FILE *objLimitFlag = fopen("ux0:data/sgxl_gl2_objlimit.txt", "rb");
		if (objLimitFlag != 0)
		{
			fclose(objLimitFlag);
			m_objLimitTest = true;
			m_etc1Test = true;
			m_compressedInternalFormat = 0xF004u;
		}
		FILE *legacyPrimFlag = fopen("ux0:data/sgxl_gl2_legacyprim.txt", "rb");
		if (legacyPrimFlag != 0)
		{
			char primMode[16] = { 0 };
			const size_t primRead = fread(primMode, 1, sizeof(primMode) - 1u, legacyPrimFlag);
			fclose(legacyPrimFlag);
			(void)primRead;
			m_etc1Test = true;
			m_compressedInternalFormat = 0xF004u;
			m_quadVertexCount = 4;
			if (strchr(primMode, 's') != 0)
			{
				m_quadPrimitiveMode = GL_QUAD_STRIP;
			}
			else if (strchr(primMode, 'p') != 0)
			{
				m_quadPrimitiveMode = GL_POLYGON;
			}
			else
			{
				m_quadPrimitiveMode = GL_QUADS;
			}
			m_quadIndexed = strchr(primMode, 'i') != 0;
		}
	}
	{
		FILE *eglFlag = fopen("ux0:data/sgxl_egl.txt", "rb");
		m_eglTest = eglFlag != 0;
		if (eglFlag != 0) { fclose(eglFlag); }
	}
	if (m_eglTest)
	{
		getLog().info("gl2_test: EGL app path: eglGetDisplay(0) + eglInitialize");
		m_eglDisplay = eglGetDisplay((NativeDisplayType)0);
		EGLint eglMajor = 0;
		EGLint eglMinor = 0;
		const EGLBoolean eglInitOk = eglInitialize(m_eglDisplay, &eglMajor, &eglMinor);
		EGLint eglError = eglGetError();
		getLog().info("gl2_test: EGLTEST init ok=%d version=%d.%d error=0x%04X",
			(int)eglInitOk, (int)eglMajor, (int)eglMinor, (unsigned)eglError);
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
		getLog().info("gl2_test: EGLTEST chooseConfig ok=%d count=%d config=%p error=0x%04X",
			(int)chooseOk, (int)eglConfigCount, (void *)eglConfig,
			(unsigned)eglGetError());
		EGLint cfgRed = 0, cfgGreen = 0, cfgBlue = 0, cfgAlpha = 0, cfgDepth = 0;
		eglGetConfigAttrib(m_eglDisplay, eglConfig, EGL_RED_SIZE, &cfgRed);
		eglGetConfigAttrib(m_eglDisplay, eglConfig, EGL_GREEN_SIZE, &cfgGreen);
		eglGetConfigAttrib(m_eglDisplay, eglConfig, EGL_BLUE_SIZE, &cfgBlue);
		eglGetConfigAttrib(m_eglDisplay, eglConfig, EGL_ALPHA_SIZE, &cfgAlpha);
		eglGetConfigAttrib(m_eglDisplay, eglConfig, EGL_DEPTH_SIZE, &cfgDepth);
		getLog().info("gl2_test: EGLTEST configAttrib r=%d g=%d b=%d a=%d depth=%d",
			(int)cfgRed, (int)cfgGreen, (int)cfgBlue, (int)cfgAlpha, (int)cfgDepth);
		m_eglSurface = eglCreateWindowSurface(m_eglDisplay, eglConfig,
			(void *)0, 0);
		getLog().info("gl2_test: EGLTEST createWindowSurface surface=%p error=0x%04X",
			(void *)m_eglSurface, (unsigned)eglGetError());
		const EGLint contextAttribs[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE };
		m_eglContext = eglCreateContext(m_eglDisplay, eglConfig, EGL_NO_CONTEXT,
			contextAttribs);
		getLog().info("gl2_test: EGLTEST createContext context=%p error=0x%04X",
			(void *)m_eglContext, (unsigned)eglGetError());
		const EGLBoolean makeCurrentOk = eglMakeCurrent(m_eglDisplay, m_eglSurface,
			m_eglSurface, m_eglContext);
		getLog().info("gl2_test: EGLTEST makeCurrent ok=%d error=0x%04X",
			(int)makeCurrentOk, (unsigned)eglGetError());
		EGLint surfWidth = 0, surfHeight = 0;
		eglQuerySurface(m_eglDisplay, m_eglSurface, EGL_WIDTH, &surfWidth);
		eglQuerySurface(m_eglDisplay, m_eglSurface, EGL_HEIGHT, &surfHeight);
		const bool eglSetupPass = eglInitOk != EGL_FALSE && chooseOk != EGL_FALSE &&
			eglConfigCount == 1 && m_eglSurface != EGL_NO_SURFACE &&
			m_eglContext != EGL_NO_CONTEXT && makeCurrentOk != EGL_FALSE &&
			surfWidth == kg_displayWidth && surfHeight == kg_displayHeight;
		getLog().info("gl2_test: EGLTEST surface=%dx%d %s", (int)surfWidth,
			(int)surfHeight, eglSetupPass ? "SETUP-PASS" : "SETUP-FAIL");
		{
			// EGL compatibility: EGL ignores attribute lists that request features the
			// single config does not advertise (MSAA, unknown attrs), accepts window-surface
			// and context attributes, accepts a non-null share context (independent context),
			// and binds both the OpenGL and OpenGL ES client APIs.
			while (eglGetError() != EGL_SUCCESS) {}
			const EGLint permissiveConfigAttribs[] = {
				EGL_SAMPLES, 4, EGL_SAMPLE_BUFFERS, 1, 0x9999, 7, EGL_NONE
			};
			EGLConfig permissiveConfig = 0;
			EGLint permissiveCount = 0;
			const EGLBoolean permissiveChoose = eglChooseConfig(m_eglDisplay,
				permissiveConfigAttribs, &permissiveConfig, 1, &permissiveCount);
			const EGLint ignoredSurfaceAttribs[] = {
				EGL_RENDER_BUFFER, EGL_BACK_BUFFER, 0x9999, 1, EGL_NONE
			};
			EGLSurface attributedSurface = eglCreateWindowSurface(m_eglDisplay, eglConfig,
				(void *)0, ignoredSurfaceAttribs);
			const EGLint ignoredContextAttribs[] = {
				EGL_CONTEXT_CLIENT_VERSION, 3, 0x9999, 9, EGL_NONE
			};
			EGLContext sharedContext = eglCreateContext(m_eglDisplay, eglConfig,
				m_eglContext, ignoredContextAttribs);
			const EGLBoolean bindOpenGl = eglBindAPI(EGL_OPENGL_API);
			const EGLBoolean bindEs = eglBindAPI(EGL_OPENGL_ES_API);
			const EGLint eglAttrsError = (EGLint)eglGetError();
			if (attributedSurface != EGL_NO_SURFACE)
			{
				eglDestroySurface(m_eglDisplay, attributedSurface);
			}
			if (sharedContext != EGL_NO_CONTEXT)
			{
				eglDestroyContext(m_eglDisplay, sharedContext);
			}
			const bool eglAttrsPass = permissiveChoose != EGL_FALSE &&
				permissiveCount == 1 && permissiveConfig != 0 &&
				attributedSurface != EGL_NO_SURFACE &&
				sharedContext != EGL_NO_CONTEXT && bindOpenGl != EGL_FALSE &&
				bindEs != EGL_FALSE && eglAttrsError == EGL_SUCCESS;
			getLog().info("gl2_test: EGLTEST attrs choose=%d count=%d surf=%d ctx=%d "
				"bind=%d/%d err=0x%04X %s", (int)permissiveChoose,
				(int)permissiveCount, attributedSurface != EGL_NO_SURFACE ? 1 : 0,
				sharedContext != EGL_NO_CONTEXT ? 1 : 0, (int)bindOpenGl,
				(int)bindEs, (unsigned)eglAttrsError, eglAttrsPass ? "PASS" : "FAIL");
		}
		m_sgxlInitialized = true;
	}
	else
	{
		GLboolean initResult = GL_FALSE;
		// Optional MSAA override (ux0:data/sgxl_msaa.txt = 0 none, 1 2x, 2 4x), used by
		// the MSAA tests; the default baseline is MSAA none.
		int msaaOverride = -1;
		bool msaaDefaultFlag = false;
		{
			FILE *defaultFlag = fopen("ux0:data/sgxl_msaa_default.txt", "rb");
			if (defaultFlag != 0)
			{
				fclose(defaultFlag);
				msaaDefaultFlag = true;
				getLog().info("gl2_test: MSAA default-init test (vglInit() -> 4x)");
			}
		}
		{
			FILE *msaaFlag = fopen("ux0:data/sgxl_msaa.txt", "rb");
			if (msaaFlag != 0)
			{
				char text[32] = { 0 };
				const size_t readCount = fread(text, 1, sizeof(text) - 1u, msaaFlag);
				fclose(msaaFlag);
				(void)readCount;
				int parsed = -1;
				if (sscanf(text, "%d", &parsed) == 1 && parsed >= 0 && parsed <= 2)
				{
					msaaOverride = parsed;
					getLog().info("gl2_test: MSAA override mode=%d", msaaOverride);
				}
			}
		}
		if (m_resolutionTest)
		{
			getLog().info("gl2_test: calling vglInitExtended(0, %u, %u, 0, MSAA_NONE) "
				"for the PS TV HD display mode", (unsigned)m_resolutionWidth,
				(unsigned)m_resolutionHeight);
			initResult = vglInitExtended(0, (int)m_resolutionWidth,
				(int)m_resolutionHeight, 0, (SceGxmMultisampleMode)
				(msaaOverride >= 0 ? msaaOverride : 0));
			getLog().info("gl2_test: vglInitExtended(%ux%u) returned %d (%s)",
				(unsigned)m_resolutionWidth, (unsigned)m_resolutionHeight, (int)initResult,
				(initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
			if (initResult == GL_FALSE)
			{
				getLog().info("gl2_test: RESOLUTIONTEST %ux%u INIT-FAIL",
					(unsigned)m_resolutionWidth, (unsigned)m_resolutionHeight);
				return -1;
			}
			int maximumWidth = 0;
			int maximumHeight = 0;
			const int maximumResult =
				sceDisplayGetMaximumFrameBufResolution(&maximumWidth, &maximumHeight);
			getLog().info("gl2_test: RESOLUTIONTEST %ux%u max=%dx%d rc=0x%08X INIT-PASS",
				(unsigned)m_resolutionWidth, (unsigned)m_resolutionHeight, maximumWidth,
				maximumHeight, (unsigned)maximumResult);
		}
		else
		{
			// Optional heap configuration test (ux0:data/sgxl_heap_opts.txt): when any heap
			// key is present, initialise through sgxlConfigure() with those options instead of
			// vglInit() so arena/depth/FBO-depth heap sizes and auto-extend can be tested.
			SgxlOptions heapOptions;
			SgxlOptionsExt heapOptionsExt;
			sgxlInitOptions(&heapOptions);
			sgxlInitOptionsExt(&heapOptionsExt);
			sgt::readLegacyLibraryOptions(&heapOptions, &heapOptionsExt);
			struct HeapOptionKey
			{
				const char *m_key;
				int32_t *m_target;
			};
			HeapOptionKey heapKeys[] =
			{
				{ "heap_size", &heapOptions.heap_size },
				{ "heap_auto_extend", &heapOptions.heap_auto_extend },
				{ "arena_heap_size", &heapOptions.arena_heap_size },
				{ "arena_heap_auto_extend", &heapOptions.arena_heap_auto_extend },
				{ "arena_heap_spillover", &heapOptions.arena_heap_spillover },
				{ "depth_heap_size", &heapOptions.depth_heap_size },
				{ "depth_heap_auto_extend", &heapOptions.depth_heap_auto_extend },
				{ "depth_heap_spillover", &heapOptions.depth_heap_spillover },
				{ "texture_heap_size", &heapOptions.texture_heap_size },
				{ "texture_heap_auto_extend", &heapOptions.texture_heap_auto_extend },
				{ "texture_heap_spillover", &heapOptions.texture_heap_spillover },
				{ "user_nc_spillover_threshold", &heapOptions.user_nc_spillover_threshold },
				{ "cdram_spillover_threshold", &heapOptions.cdram_spillover_threshold },
				{ "phycont_spillover_threshold", &heapOptions.phycont_spillover_threshold },
				{ "shader_opt_level", &heapOptions.shader_opt_level },
				{ "shader_fastmath", &heapOptions.shader_fastmath },
				{ "shader_fastprecision", &heapOptions.shader_fastprecision },
				{ "shader_fastint", &heapOptions.shader_fastint },
				{ "parameter_buffer_size", &heapOptions.parameter_buffer_size },
				{ "driver_memory_size", &heapOptions.driver_memory_size },
				{ "vdm_stream_size", &heapOptions.vdm_stream_size },
				{ "frame_staging_size", &heapOptions.frame_staging_size },
				{ "upload_staging_size", &heapOptions.upload_staging_size },
				{ "pds_staging_size", &heapOptions.pds_staging_size },
				{ "primitive_split_threshold", &heapOptions.primitive_split_threshold },
				{ "max_draw_calls_per_core", &heapOptions.max_draw_calls_per_core },
			};
			bool heapOptsSeen = false;
			bool initPoolsSeen = false;
			int initRamPool = 0;
			int initCdramPool = 0;
			int initPhycontPool = 0;
			{
				// Legacy vglInitWithCustomSizes pool-size test (ux0:data/sgxl_initpools.txt):
				// three integers ram_pool_size cdram_pool_size phycont_pool_size.
				FILE *initPoolsFlag = fopen("ux0:data/sgxl_initpools.txt", "rb");
				if (initPoolsFlag != 0)
				{
					char text[128] = { 0 };
					const size_t readCount = fread(text, 1, sizeof(text) - 1u, initPoolsFlag);
					fclose(initPoolsFlag);
					(void)readCount;
					if (sscanf(text, "%d %d %d", &initRamPool, &initCdramPool,
							&initPhycontPool) == 3)
					{
						initPoolsSeen = true;
						getLog().info("gl2_test: INITPOOLS ram=%d cdram=%d phycont=%d",
							initRamPool, initCdramPool, initPhycontPool);
					}
				}
			}
			for (uint32_t i = 0; i < sizeof(heapKeys) / sizeof(heapKeys[0]); i++)
			{
				int32_t value = 0;
				if (sgt::readOptionInt("ux0:data/sgxl_heap_opts.txt", heapKeys[i].m_key,
						&value))
				{
					*heapKeys[i].m_target = value;
					heapOptsSeen = true;
					getLog().info("gl2_test: HEAPOPTS %s=%d", heapKeys[i].m_key, (int)value);
				}
			}
			if (initPoolsSeen)
			{
				getLog().info("gl2_test: calling vglInitWithCustomSizes(0, 960, 544, "
					"%d, %d, %d, 0, MSAA_NONE)", initRamPool, initCdramPool,
					initPhycontPool);
				initResult = vglInitWithCustomSizes(0, 960, 544, initRamPool,
					initCdramPool, initPhycontPool, 0, (SceGxmMultisampleMode)
					(msaaOverride >= 0 ? msaaOverride : 0));
				getLog().info("gl2_test: vglInitWithCustomSizes returned %d (%s)",
					(int)initResult, (initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
			}
			else if (heapOptsSeen)
			{
				getLog().info("gl2_test: calling sgxlConfigure(custom heap options)");
				initResult = sgxlConfigure(&heapOptions, &heapOptionsExt);
				getLog().info("gl2_test: sgxlConfigure(heap opts) returned %d (%s)",
					(int)initResult, (initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
				if (initResult != GL_FALSE)
				{
					getLog().info("gl2_test: HEAPOPTS configure=GL_TRUE PASS");
				}
			}
			else if (msaaDefaultFlag)
			{
				getLog().info("gl2_test: calling vglInit(0) for MSAA default-init test");
				initResult = vglInit(0);
				getLog().info("gl2_test: vglInit(0) returned %d (%s)",
					(int)initResult,
					(initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
			}
			else
			{
				if (msaaOverride >= 0)
				{
					getLog().info("gl2_test: calling vglInitExtended(0, 960, 544, "
						"0x1000000, MSAA_%s)", msaaOverride == 2 ? "4X" :
						(msaaOverride == 1 ? "2X" : "NONE"));
					initResult = vglInitExtended(0, 960, 544, 0x1000000,
						(SceGxmMultisampleMode)msaaOverride);
					getLog().info("gl2_test: vglInitExtended(MSAA_%s) returned %d (%s)",
						msaaOverride == 2 ? "4X" : (msaaOverride == 1 ? "2X" : "NONE"),
						(int)initResult,
						(initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
				}
				else
				{
					// Default baseline: explicit no MSAA (vglInit() defaults to 4x like
					// real VitaGL, which would change every non-MSAA golden).
					getLog().info("gl2_test: calling vglInitExtended(0, 960, 544, "
						"0x1000000, MSAA_NONE)");
					initResult = vglInitExtended(0, 960, 544, 0x1000000,
						SCE_GXM_MULTISAMPLE_NONE);
					getLog().info("gl2_test: vglInitExtended(MSAA_NONE) returned %d (%s)",
						(int)initResult,
						(initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
				}
			}
		}
		m_sgxlInitialized = true;
		logLastError("after vglInit");
	}
		{
			FILE *backendClearFlag = fopen("ux0:data/sgxl_clear_backend.txt", "rb");
			if (backendClearFlag != 0)
			{
				fclose(backendClearFlag);
				sgxlSetForceBackendClear(1);
				getLog().info("gl2_test: forcing backend clear path");
			}
		}
		logVersion();
		if (verboseInitLogging)
		{
			sgxlSetLogLevel(3);
		}

		/* Default framebuffer path: vglInit already created the 960x544 double
		 * buffered display surfaces; the GL default render target is buffer 0. */
		const GLsizei displayWidth = m_resolutionTest ? (GLsizei)m_resolutionWidth
			: (GLsizei)kg_displayWidth;
		const GLsizei displayHeight = m_resolutionTest ? (GLsizei)m_resolutionHeight
			: (GLsizei)kg_displayHeight;
		getLog().info("gl2_test: creating default framebuffer path: glViewport(0, 0, %d, %d)",
			(int)displayWidth, (int)displayHeight);
		glViewport(0, 0, displayWidth, displayHeight);
		logGlError("glViewport");

		getLog().info("gl2_test: glClearColor(%.2f, %.2f, %.2f, %.2f) + glClear(GL_COLOR_BUFFER_BIT)",
			(double)kg_clearColor[0], (double)kg_clearColor[1],
			(double)kg_clearColor[2], (double)kg_clearColor[3]);
		glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2], kg_clearColor[3]);
		glClear(GL_COLOR_BUFFER_BIT);
		logGlError("initial glClear");

		m_vertexShader = compileShader("vertex", GL_VERTEX_SHADER, kg_vertexShaderSource);
		m_fragmentShader = compileShader("fragment", GL_FRAGMENT_SHADER,
			m_fragCoordProbe ? kg_fragCoordProbeShaderSource : kg_fragmentShaderSource);

		linkProgram();
		setupTriangleBuffer();
		if (m_extTest)
		{
			vglSetDisplayCallback(displayCallbackProbe);
			runExtensionSelfTest();
			// GL_EXT/OES_packed_depth_stencil: create a colour texture + GL_DEPTH24_STENCIL8
			// renderbuffer, attach it to GL_DEPTH_STENCIL_ATTACHMENT and verify completeness.
			GLuint packedColorTexture = 0;
			glGenTextures(1, &packedColorTexture);
			glBindTexture(GL_TEXTURE_2D, packedColorTexture);
			static uint8_t packedColorData[8 * 8 * 4] = { 0 };
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE,
				packedColorData);
			GLuint packedDepthStencil = 0;
			glGenRenderbuffers(1, &packedDepthStencil);
			glBindRenderbuffer(GL_RENDERBUFFER, packedDepthStencil);
			glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, 8, 8);
			GLuint packedFramebuffer = 0;
			glGenFramebuffers(1, &packedFramebuffer);
			glBindFramebuffer(GL_FRAMEBUFFER, packedFramebuffer);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
				packedColorTexture, 0);
			glFramebufferRenderbuffer(GL_FRAMEBUFFER, 0x821Au, GL_RENDERBUFFER,
				packedDepthStencil);
			const GLenum packedStatus = glCheckFramebufferStatus(GL_FRAMEBUFFER);
			const GLenum packedError = glGetError();
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glBindRenderbuffer(GL_RENDERBUFFER, 0);
			glDeleteFramebuffers(1, &packedFramebuffer);
			glDeleteRenderbuffers(1, &packedDepthStencil);
			glDeleteTextures(1, &packedColorTexture);
			const bool packedPass = packedStatus == GL_FRAMEBUFFER_COMPLETE &&
				packedError == GL_NO_ERROR;
			getLog().info("gl2_test: EXTTEST packedds status=0x%04X err=0x%04X %s",
				(unsigned)packedStatus, (unsigned)packedError,
				packedPass ? "PASS" : "FAIL");
		}

		/* Optional API-surface self-test (ux0:data/sgxl_gl2_apitest.txt): exercises the DSA,
		 * query and copy/texture entry points; verifies that
		 * no GL error is raised and that the returned objects behave sanely. */
		{
			FILE *apiFlag = fopen("ux0:data/sgxl_gl2_apitest.txt", "rb");
			if (apiFlag != 0)
			{
				fclose(apiFlag);
				int32_t failures = 0;
				while (glGetError() != GL_NO_ERROR) {}
				/* Queries (GLES3 values; the Vita GL headers only carry the GLES2 subset). */
				const GLenum samplesPassed = (GLenum)0x8914u;
				const GLenum anySamplesPassed = (GLenum)0x8C2Fu;
				const GLenum anySamplesPassedConservative = (GLenum)0x8D6Au;
				const GLenum queryResult = (GLenum)0x8866u;
				const GLenum queryResultAvailable = (GLenum)0x8867u;
				const GLenum currentQuery = (GLenum)0x8865u;
				GLuint query = 0;
				glGenQueries(1, &query);
				glBeginQuery(anySamplesPassed, query);
				glEndQuery(anySamplesPassed);
				GLuint queryValue = 0xFFFFFFFFu;
				glGetQueryObjectuiv(query, queryResult, &queryValue);
				GLuint queryAvailable = 0u;
				glGetQueryObjectuiv(query, queryResultAvailable, &queryAvailable);
				GLint queryTargetValue = 0;
				glGetQueryObjectiv(query, (GLenum)0x82EAu, &queryTargetValue); // QUERY_TARGET
				GLuint noWaitValue = 0xFFFFFFFFu;
				glGetQueryObjectuiv(query, (GLenum)0x9194u, &noWaitValue); // RESULT_NO_WAIT
				GLuint availableAgain = 0u;
				glGetQueryObjectuiv(query, queryResultAvailable, &availableAgain);
				GLint currentQueryValue = -1;
				glGetQueryiv(anySamplesPassed, currentQuery, &currentQueryValue);
				GLenum err = glGetError();
				bool ok = (err == GL_NO_ERROR) && (glIsQuery(query) == GL_TRUE) &&
					(queryValue == 0u) && (queryAvailable == 1u) &&
					(availableAgain == 1u) &&
					(queryTargetValue == (GLint)anySamplesPassed) &&
					(noWaitValue == 0u) &&
					(currentQueryValue == 0);
				if (!ok) failures++;
				getLog().info("gl2_test: APITEST queries err=0x%04X is_query=%d result=%u "
					"available=%u target=0x%04X nowait=%u current=%d",
					(unsigned int)err, (int)glIsQuery(query), (unsigned int)queryValue,
					(unsigned int)queryAvailable, (unsigned int)queryTargetValue,
					(unsigned int)noWaitValue, (int)currentQueryValue);

				/* Query GL semantics (no draws): active-query and ANY-alias errors, an empty
				 * GL_SAMPLES_PASSED query reports 0, and deleting an active query frees its name
				 * immediately while the target stays busy until glEndQuery. */
				GLuint scratchResult = 0xFFFFFFFFu;
				glBeginQuery(anySamplesPassed, query);
				glGetQueryObjectuiv(query, queryResult, &scratchResult); // active: INVALID_OPERATION
				const GLenum errActive = glGetError();
				glBeginQuery(anySamplesPassed, query); // same target active: INVALID_OPERATION
				const GLenum errDouble = glGetError();
				glBeginQuery(anySamplesPassedConservative, query); // ANY alias: INVALID_OPERATION
				const GLenum errAlias = glGetError();
				glEndQuery(anySamplesPassed);
				glEndQuery(anySamplesPassed); // no active query: INVALID_OPERATION
				const GLenum errNoActive = glGetError();
				glBeginQuery(anySamplesPassed, 0); // id 0: INVALID_OPERATION
				const GLenum errZeroId = glGetError();
				GLuint samplesResult = 0xFFFFFFFFu;
				glBeginQuery(samplesPassed, query);
				glEndQuery(samplesPassed);
				glGetQueryObjectuiv(query, queryResult, &samplesResult);
				const GLenum errSamples = glGetError();
				GLuint deletedQuery = 0;
				glGenQueries(1, &deletedQuery);
				glBeginQuery(samplesPassed, deletedQuery);
				glDeleteQueries(1, &deletedQuery);
				const GLboolean deletedIsQuery = glIsQuery(deletedQuery);
				glGetQueryObjectuiv(deletedQuery, queryResult, &scratchResult); // unused name
				const GLenum errDeleted = glGetError();
				glEndQuery(samplesPassed); // underlying query still active: must succeed
				GLint currentAfterDelete = -1;
				glGetQueryiv(samplesPassed, currentQuery, &currentAfterDelete);
				const GLenum errDeleteEnd = glGetError();
				const bool semanticsOk =
					errActive == GL_INVALID_OPERATION &&
					errDouble == GL_INVALID_OPERATION &&
					errAlias == GL_INVALID_OPERATION &&
					errNoActive == GL_INVALID_OPERATION &&
					errZeroId == GL_INVALID_OPERATION &&
					errSamples == GL_NO_ERROR && samplesResult == 0u &&
					deletedIsQuery == GL_FALSE && errDeleted == GL_INVALID_OPERATION &&
					errDeleteEnd == GL_NO_ERROR && currentAfterDelete == 0;
				if (!semanticsOk) failures++;
				getLog().info("gl2_test: APITEST query-semantics active=0x%04X double=0x%04X "
					"alias=0x%04X none=0x%04X zero=0x%04X samples0=0x%04X/%u deleted=%d/0x%04X "
					"end-deleted=0x%04X current=%d %s",
					(unsigned int)errActive, (unsigned int)errDouble, (unsigned int)errAlias,
					(unsigned int)errNoActive, (unsigned int)errZeroId,
					(unsigned int)errSamples, (unsigned int)samplesResult,
					(int)deletedIsQuery, (unsigned int)errDeleted,
					(unsigned int)errDeleteEnd, (int)currentAfterDelete,
					semanticsOk ? "PASS" : "FAIL");
				glDeleteQueries(1, &query);

				/* DSA textures. */
				const unsigned char texels[4 * 4 * 4] = { 0 };
				GLuint dsaTexture = 0;
				glCreateTextures(GL_TEXTURE_2D, 1, &dsaTexture);
				glTextureImage2D(dsaTexture, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTextureParameteri(dsaTexture, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glGenerateTextureMipmap(dsaTexture);
				err = glGetError();
				if (err != GL_NO_ERROR) failures++;
				getLog().info("gl2_test: APITEST dsa-texture tex=%u err=0x%04X",
					(unsigned int)dsaTexture, (unsigned int)err);
				glDeleteTextures(1, &dsaTexture);

				/* DSA buffers. */
				const float bufferSource[8] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
				GLuint dsaBuffer = 0;
				glCreateBuffers(1, &dsaBuffer);
				glNamedBufferData(dsaBuffer, (GLsizeiptr)sizeof(bufferSource), bufferSource,
					GL_STATIC_DRAW);
				GLint bufferSize = 0;
				glGetNamedBufferParameteriv(dsaBuffer, GL_BUFFER_SIZE, &bufferSize);
				float bufferBack[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
				glGetNamedBufferSubData(dsaBuffer, 0, (GLsizeiptr)sizeof(bufferBack),
					bufferBack);
				void *mapped = glMapNamedBuffer(dsaBuffer, GL_READ_ONLY);
				glUnmapNamedBuffer(dsaBuffer);
				const bool bufferOk = bufferSize == (GLint)sizeof(bufferSource)
					&& bufferBack[0] == 1.0f && bufferBack[3] == 4.0f;
				err = glGetError();
				if (!bufferOk || err != GL_NO_ERROR) failures++;
				getLog().info("gl2_test: APITEST dsa-buffer buf=%u size=%d back=%.1f map=%p err=0x%04X",
					(unsigned int)dsaBuffer, (int)bufferSize, (double)bufferBack[0], mapped,
					(unsigned int)err);
				glDeleteBuffers(1, &dsaBuffer);

				/* GL_EXT_map_buffer_range: range mapping over the CPU shadow,
				 * flush-relative-to-mapping semantics, validation and named flush. */
				{
					while (glGetError() != GL_NO_ERROR) {}
					GLuint rangeBuffer = 0;
					glGenBuffers(1, &rangeBuffer);
					glBindBuffer(GL_ARRAY_BUFFER, rangeBuffer);
					uint8_t initial[64];
					for (uint32_t i = 0u; i < 64u; i++) { initial[i] = 0x11u; }
					glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)sizeof(initial), initial,
						GL_DYNAMIC_DRAW);
					bool mapRangeOk = glGetError() == GL_NO_ERROR;
					// No buffer bound -> INVALID_OPERATION.
					glBindBuffer(GL_ARRAY_BUFFER, 0);
					mapRangeOk = mapRangeOk &&
						glMapBufferRange(GL_ARRAY_BUFFER, 0, 8, GL_MAP_WRITE_BIT) == 0 &&
						glGetError() == GL_INVALID_OPERATION;
					glBindBuffer(GL_ARRAY_BUFFER, rangeBuffer);
					// Invalid target -> INVALID_ENUM.
					mapRangeOk = mapRangeOk && glMapBufferRange((GLenum)0x1234u, 0, 8,
						GL_MAP_WRITE_BIT) == 0 && glGetError() == GL_INVALID_ENUM;
					// Negative offset / oversized range / unknown access bit -> INVALID_VALUE.
					mapRangeOk = mapRangeOk &&
						glMapBufferRange(GL_ARRAY_BUFFER, -1, 8, GL_MAP_WRITE_BIT) == 0 &&
						glGetError() == GL_INVALID_VALUE;
					mapRangeOk = mapRangeOk &&
						glMapBufferRange(GL_ARRAY_BUFFER, 60, 8, GL_MAP_WRITE_BIT) == 0 &&
						glGetError() == GL_INVALID_VALUE;
					mapRangeOk = mapRangeOk &&
						glMapBufferRange(GL_ARRAY_BUFFER, 0, 8, 0x40u) == 0 &&
						glGetError() == GL_INVALID_VALUE;
					// Zero length, no R/W bit, READ+INVALIDATE, FLUSH_EXPLICIT without WRITE
					// -> INVALID_OPERATION.
					mapRangeOk = mapRangeOk &&
						glMapBufferRange(GL_ARRAY_BUFFER, 0, 0, GL_MAP_WRITE_BIT) == 0 &&
						glGetError() == GL_INVALID_OPERATION;
					mapRangeOk = mapRangeOk &&
						glMapBufferRange(GL_ARRAY_BUFFER, 0, 8,
							GL_MAP_INVALIDATE_RANGE_BIT) == 0 &&
						glGetError() == GL_INVALID_OPERATION;
					mapRangeOk = mapRangeOk &&
						glMapBufferRange(GL_ARRAY_BUFFER, 0, 8,
							GL_MAP_READ_BIT | GL_MAP_INVALIDATE_RANGE_BIT) == 0 &&
						glGetError() == GL_INVALID_OPERATION;
					mapRangeOk = mapRangeOk &&
						glMapBufferRange(GL_ARRAY_BUFFER, 0, 8,
							GL_MAP_FLUSH_EXPLICIT_BIT) == 0 &&
						glGetError() == GL_INVALID_OPERATION;
					// Valid explicit-flush mapping of [8, 24).
					uint8_t *range = (uint8_t *)glMapBufferRange(GL_ARRAY_BUFFER, 8, 16,
						GL_MAP_WRITE_BIT | GL_MAP_FLUSH_EXPLICIT_BIT |
						GL_MAP_INVALIDATE_RANGE_BIT);
					mapRangeOk = mapRangeOk && range != 0 && glGetError() == GL_NO_ERROR;
					if (range != 0)
					{
						GLint mapped = 0;
						glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_MAPPED, &mapped);
						void *queriedPointer = 0;
						glGetBufferPointerv(GL_ARRAY_BUFFER, GL_BUFFER_MAP_POINTER,
							&queriedPointer);
						mapRangeOk = mapRangeOk && mapped == 1 &&
							queriedPointer == (void *)range &&
							glGetError() == GL_NO_ERROR;
						for (uint32_t i = 0u; i < 16u; i++)
						{
							range[i] = (uint8_t)(0xA0u + i);
						}
						// offset/length are relative to the mapped range, not the buffer.
						glFlushMappedBufferRange(GL_ARRAY_BUFFER, 0, 8);
						mapRangeOk = mapRangeOk && glGetError() == GL_NO_ERROR;
						glFlushMappedBufferRange(GL_ARRAY_BUFFER, 8, 8);
						mapRangeOk = mapRangeOk && glGetError() == GL_NO_ERROR;
						glFlushMappedBufferRange(GL_ARRAY_BUFFER, 8, 16); // past mapping
						mapRangeOk = mapRangeOk && glGetError() == GL_INVALID_VALUE;
						mapRangeOk = mapRangeOk &&
							glMapBufferRange(GL_ARRAY_BUFFER, 0, 8, GL_MAP_WRITE_BIT) == 0 &&
							glGetError() == GL_INVALID_OPERATION; // already mapped
						mapRangeOk = mapRangeOk &&
							glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE &&
							glGetError() == GL_NO_ERROR;
					}
					uint8_t mappedBack[64];
					memset(mappedBack, 0, sizeof(mappedBack));
					glGetBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)sizeof(mappedBack),
						mappedBack);
					mapRangeOk = mapRangeOk && glGetError() == GL_NO_ERROR;
					for (uint32_t i = 0u; i < 64u && mapRangeOk; i++)
					{
						const uint8_t expected = (i >= 8u && i < 24u)
							? (uint8_t)(0xA0u + (i - 8u)) : 0x11u;
						if (mappedBack[i] != expected) { mapRangeOk = false; }
					}
					// Unmap without a mapping; flush without FLUSH_EXPLICIT.
					mapRangeOk = mapRangeOk &&
						glUnmapBuffer(GL_ARRAY_BUFFER) == GL_FALSE &&
						glGetError() == GL_INVALID_OPERATION;
					uint8_t *readRange = (uint8_t *)glMapBufferRange(GL_ARRAY_BUFFER, 0,
						8, GL_MAP_READ_BIT);
					mapRangeOk = mapRangeOk && readRange != 0 &&
						glGetError() == GL_NO_ERROR;
					if (readRange != 0)
					{
						glFlushMappedBufferRange(GL_ARRAY_BUFFER, 0, 4);
						mapRangeOk = mapRangeOk && glGetError() == GL_INVALID_OPERATION;
						mapRangeOk = mapRangeOk && glUnmapBuffer(GL_ARRAY_BUFFER) == GL_TRUE &&
							glGetError() == GL_NO_ERROR;
					}
					// Named (DSA) range map + flush.
					uint8_t *namedRange = (uint8_t *)glMapNamedBufferRange(rangeBuffer, 24, 8,
						GL_MAP_WRITE_BIT | GL_MAP_FLUSH_EXPLICIT_BIT);
					mapRangeOk = mapRangeOk && namedRange != 0 &&
						glGetError() == GL_NO_ERROR;
					if (namedRange != 0)
					{
						for (uint32_t i = 0u; i < 8u; i++)
						{
							namedRange[i] = (uint8_t)(0xC0u + i);
						}
						glFlushMappedNamedBufferRange(rangeBuffer, 0, 8);
						mapRangeOk = mapRangeOk && glGetError() == GL_NO_ERROR;
						mapRangeOk = mapRangeOk &&
							glUnmapNamedBuffer(rangeBuffer) == GL_TRUE &&
							glGetError() == GL_NO_ERROR;
					}
					memset(mappedBack, 0, sizeof(mappedBack));
					glGetBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)sizeof(mappedBack),
						mappedBack);
					mapRangeOk = mapRangeOk && glGetError() == GL_NO_ERROR;
					for (uint32_t i = 24u; i < 32u && mapRangeOk; i++)
					{
						if (mappedBack[i] != (uint8_t)(0xC0u + (i - 24u)))
						{
							mapRangeOk = false;
						}
					}
					mapRangeOk = mapRangeOk &&
						mappedBack[23] == (uint8_t)(0xA0u + 15u) &&
						mappedBack[32] == 0x11u;
					glBindBuffer(GL_ARRAY_BUFFER, 0);
					glDeleteBuffers(1, &rangeBuffer);
					if (!mapRangeOk) failures++;
					getLog().info("gl2_test: MAPRANGETEST range/read/write/flush/validate/dsa %s",
						mapRangeOk ? "PASS" : "FAIL");
				}

				/* Renderbuffers + named framebuffer attachment/status. */
				GLuint renderbuffer = 0;
				glGenRenderbuffers(1, &renderbuffer);
				glBindRenderbuffer(GL_RENDERBUFFER, renderbuffer);
				glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA4, 16, 16);
				const GLboolean renderbufferValid = glIsRenderbuffer(renderbuffer);
				glBindRenderbuffer(GL_RENDERBUFFER, 0);
				GLuint namedFramebuffer = 0;
				glCreateFramebuffers(1, &namedFramebuffer);
				glNamedFramebufferRenderbuffer(namedFramebuffer, GL_COLOR_ATTACHMENT0,
					GL_RENDERBUFFER, renderbuffer);
				const GLenum status = glCheckNamedFramebufferStatus(namedFramebuffer,
					GL_FRAMEBUFFER);
				err = glGetError();
				const bool rbOk = renderbufferValid == GL_TRUE
					&& status != 0u;
				if (!rbOk || err != GL_NO_ERROR) failures++;
				getLog().info("gl2_test: APITEST renderbuffer rb=%u valid=%d fbo=%u status=0x%04X err=0x%04X",
					(unsigned int)renderbuffer, (int)renderbufferValid,
					(unsigned int)namedFramebuffer, (unsigned int)status, (unsigned int)err);
				glDeleteFramebuffers(1, &namedFramebuffer);
				glDeleteRenderbuffers(1, &renderbuffer);

				/* ProgramUniform* on the already-linked program. */
				{
					const GLfloat identity[16] = { 1.0f, 0.0f, 0.0f, 0.0f,
						0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
						0.0f, 0.0f, 0.0f, 1.0f };
					glProgramUniformMatrix4fv(m_program, m_mvpLocation, 1, GL_FALSE, identity);
					glProgramUniform1f(m_program, -1, 1.0f);
					err = glGetError();
					if (err != GL_NO_ERROR) failures++;
					getLog().info("gl2_test: APITEST program-uniform program=%u loc=%d err=0x%04X",
						(unsigned int)m_program, (int)m_mvpLocation, (unsigned int)err);
				}

				/* GL2 extension-index query. */
				{
					const GLubyte *extension = glGetStringi(GL_EXTENSIONS, 0);
					err = glGetError();
					if (err != GL_NO_ERROR) failures++;
					getLog().info("gl2_test: APITEST get-string-i ptr=%p err=0x%04X",
						(const void *)extension, (unsigned int)err);
				}

				/* Dynamic entry-point lookup: exact names, EXT/ARB/OES suffix
				 * stripping, and unknown names. */
				{
					const void *pClear = (const void *)eglGetProcAddress("glClear");
					const void *pClearExt = (const void *)eglGetProcAddress("glClearEXT");
					const void *pBlendEq = (const void *)eglGetProcAddress(
						"glBlendEquationSeparate");
					const void *pMapRange = (const void *)eglGetProcAddress(
						"glMapBufferRange");
					const void *pUnknown = (const void *)eglGetProcAddress(
						"sgxl_no_such_proc_xyz");
					const bool procOk = pClear != 0 && pClearExt == pClear &&
						pBlendEq != 0 && pMapRange != 0 && pUnknown == 0;
					if (!procOk) failures++;
					getLog().info("gl2_test: PROCTEST clear=%p ext_eq=%d blendeq=%p "
						"maprange=%p unknown=%p %s",
						pClear, pClearExt == pClear ? 1 : 0, pBlendEq, pMapRange,
						pUnknown, procOk ? "PASS" : "FAIL");
				}

				getLog().info("gl2_test: APITEST RESULT: %s (failures=%d)",
					failures == 0 ? "PASS" : "FAIL", (int)failures);
			}
		}

		/* Vsinc/display present paces the loop; the harness should not add its own
		 * frame period on top of the flip wait. */
		setFramePeriodUsec(0);
		getLog().info("gl2_test: ready: %u frames target, frame pacing=unlimited (vsync paced), draw_ready=%d",
			m_targetFrames, m_drawReady ? 1 : 0);
		getLog().info("gl2_test: CPU readback verification of the presented buffer at frames %u and %u (display CDRAM is uncached, so repeated CPU readback is coherent)",
			(unsigned int)m_readbackFirst, (unsigned int)m_readbackSecond);
		return 0;
	}

	void Gl2TestApp::onFrame(uint32_t frameIndex, uint32_t deltaUsec)
	{
		if (m_frameCount >= m_targetFrames)
		{
			return;
		}
		if (m_memBenchTest && frameIndex == 0u)
		{
			const int rc = sgxlDebugRunMemoryBenchmark("ux0:data/membench.csv");
			getLog().info("gl2_test: MEMBENCH rc=%d csv=ux0:data/membench.csv", rc);
			m_targetFrames = 2u;
		}

		renderFrame(frameIndex);
		m_frameCount++;

		GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
			if (m_glErrorCount <= 5)
			{
				getLog().info("gl2_test: frame=%u glGetError=0x%04X",
					(unsigned int)frameIndex, (unsigned int)error);
			}
		}

		if (m_frameCount == 1)
		{
			getLog().info("gl2_test: first frame: draw_ready=%d glGetError=0x%04X",
				m_drawReady ? 1 : 0, (unsigned int)error);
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

		if (m_frameCount == m_readbackFirst || m_frameCount == m_readbackSecond)
		{
			m_readbackPending = true;
		}
		if (m_readbackPending && m_displayFrameDrawn)
		{
			m_readbackPending = false;
			const uint64_t readbackStartUsec = sgt::getProcessTimeUsec();
			verifyPresentedBuffer(frameIndex);
			m_readbackPendingAdjustUsec = sgt::getProcessTimeUsec() - readbackStartUsec;
		}

		if (m_frameCount < m_targetFrames &&
			(m_frameCount % (uint32_t)kg_progressIntervalFrames) == 0)
		{
			logProgress();
		}

		if (m_frameCount >= m_targetFrames)
		{
			finishTest();
		}
	}

	void Gl2TestApp::logProgress(void)
	{
		uint32_t averageUsec = (m_frameTimeSamples > 0)
			? (uint32_t)(m_frameTimeSumUsec / (uint64_t)m_frameTimeSamples) : 0u;
		float fps = (averageUsec > 0) ? (1000000.0f / (float)averageUsec) : 0.0f;
		getLog().info("gl2_test: progress frame=%u avg_us=%u fps=%.1f",
			(unsigned int)m_frameCount, (unsigned int)averageUsec, (double)fps);
	}

	void Gl2TestApp::releaseResources(void)
	{
		if (m_vertexBuffer != 0)
		{
			glDeleteBuffers(1, &m_vertexBuffer);
			m_vertexBuffer = 0;
		}

		if (m_program != 0)
		{
			glDeleteProgram(m_program);
			m_program = 0;
		}

		if (m_vertexShader != 0)
		{
			glDeleteShader(m_vertexShader);
			m_vertexShader = 0;
		}

		if (m_fragmentShader != 0)
		{
			glDeleteShader(m_fragmentShader);
			m_fragmentShader = 0;
		}

		m_drawReady = false;
	}

	void Gl2TestApp::finishTest(void)
	{
		uint32_t averageUsec = (m_frameTimeSamples > 0)
			? (uint32_t)(m_frameTimeSumUsec / (uint64_t)m_frameTimeSamples) : 0u;
		float fps = (averageUsec > 0) ? (1000000.0f / (float)averageUsec) : 0.0f;

		getLog().info("gl2_test: frames=%u avg_us=%u fps=%.1f",
			(unsigned int)m_frameCount, (unsigned int)averageUsec, (double)fps);
		getLog().info("gl2_test: gl_errors=%u", (unsigned int)m_glErrorCount);

		getLog().info("gl2_test: releasing GL resources");
		releaseResources();
		logGlError("after resource release");

		if (m_eglTest)
		{
			getLog().info("gl2_test: EGL shutdown");
			eglMakeCurrent(m_eglDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE,
				EGL_NO_CONTEXT);
			if (m_eglContext != EGL_NO_CONTEXT)
			{
				eglDestroyContext(m_eglDisplay, m_eglContext);
				m_eglContext = EGL_NO_CONTEXT;
			}
			if (m_eglSurface != EGL_NO_SURFACE)
			{
				eglDestroySurface(m_eglDisplay, m_eglSurface);
				m_eglSurface = EGL_NO_SURFACE;
			}
			eglTerminate(m_eglDisplay);
			m_sgxlInitialized = false;
			getLog().info("gl2_test: EGLTEST teardown done");
		}
		else
		{
			getLog().info("gl2_test: calling sgxlTerminate()");
			sgxlTerminate();
			m_sgxlInitialized = false;
			logLastError("after sgxlTerminate");
		}

		getLog().info("gl2_test: DONE (clean exit)");
		requestExit();
	}

	void Gl2TestApp::onShutdown(void)
	{
		/* Early exit path (teleport delete/exit command before the test finished):
		 * still release GL objects and the library so the next run starts clean. */
		if (m_sgxlInitialized)
		{
			getLog().info("gl2_test: shutdown before test end, releasing resources");
			releaseResources();
			if (m_eglTest)
			{
				eglMakeCurrent(m_eglDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE,
					EGL_NO_CONTEXT);
				if (m_eglContext != EGL_NO_CONTEXT)
				{
					eglDestroyContext(m_eglDisplay, m_eglContext);
					m_eglContext = EGL_NO_CONTEXT;
				}
				if (m_eglSurface != EGL_NO_SURFACE)
				{
					eglDestroySurface(m_eglDisplay, m_eglSurface);
					m_eglSurface = EGL_NO_SURFACE;
				}
				eglTerminate(m_eglDisplay);
			}
			else
			{
				sgxlTerminate();
			}
			m_sgxlInitialized = false;
		}
	}
}

int main(void)
{
	Gl2TestApp app;
	return app.run();
}
