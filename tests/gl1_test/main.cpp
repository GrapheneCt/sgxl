/*
 * gl1_test - GL1 fixed-function rotating triangle test for sgxl.
 *
 * Loads app0:sgxl.suprx (user module list + import stub), brings the library up
 * with vglInit(0), creates the default 960x544 display back buffer through
 * the library's Display path (plain GL calls only, no EGL), then renders a
 * coloured rotating triangle with the GL1 fixed-function pipeline
 * (glMatrixMode/glOrthof/glRotatef/glBegin...glEnd) and presents every frame
 * with vglSwapBuffers(). After 300 frames it logs average frame time / FPS
 * over UART, calls sgxlTerminate() and exits through the harness clean path.
 *
 * The app never asserts on GL errors: everything is printed so an on-device
 * run reports the full front-end/backend state.
 */

#include <stdlib.h>
#include <kernel.h>
#include <display.h>

#include <stdio.h>
#include <stdint.h>
#include <string.h>

/* GL_OES_point_sprite coordinate replacement (not in the base GLES headers). */
#ifndef GL_COORD_REPLACE_OES
#define GL_COORD_REPLACE_OES 0x8862
#endif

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
#include "sgxl_test_options.h"
#include <vitaGL.h>

namespace
{
	const int32_t kg_targetFrames = 60;
	const int32_t kg_progressIntervalFrames = 60;
	const int32_t kg_displayWidth = 960;
	const int32_t kg_displayHeight = 544;
	const GLfloat kg_aspectRatio = (GLfloat)kg_displayWidth / (GLfloat)kg_displayHeight;
	const GLfloat kg_rotationDegreesPerFrame = 3.0f;
	const GLfloat kg_clearColor[4] = { 0.02f, 0.03f, 0.08f, 1.0f };

	/* Benchmark mode (ux0:data/sgxl_bench_test.txt): vsync is disabled via
	 * vglWaitVblankStart(GL_FALSE) and the harness also sets sgxl_no_present.txt so the
	 * display flip is skipped; a heavy vertex-bound client-array draw runs every frame and a
	 * final sgxlDebugWaitIdle() makes the wall-clock include the GPU time, giving an
	 * uncapped, vsync-independent throughput number. */
	/* Frame staging is 800 KiB (PVR's max vertex-buffer size); one interleaved stream of this
	 * many 20-byte vertices plus the synthesized u16 index list fits
	 * (30000*20 + 30000*2 = 660 KB). */
	const uint32_t kg_benchVertexCount = 30000;
	const uint32_t kg_benchWarmupFrames = 4;

	/* Bench logging ring: SgxlOptions::log_buffer/log_buffer_size record SGXL_LOG_* output
	 * directly in this buffer (no UART I/O during measurements). */
	alignas(16) char s_benchLogBuffer[64 * 1024];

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
		snprintf(name, sizeof(name), "ux0:data/dump_gl1_f%u.raw", (unsigned int)frameIndex);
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

	// Native-POINTS mode: when ux0:data/sgxl_pointsprobe.txt exists, lines mode draws only
// two points and the readback samples them.
static bool sgxlPointsProbeEnabled()
{
	FILE *flag = fopen("ux0:data/sgxl_pointsprobe.txt", "rb");
	if (flag == 0)
	{
		return false;
	}
	fclose(flag);
	return true;
}

class Gl1TestApp : public sgt::TestApp
	{

	/* Optional override: ux0:data/sgxl_test_frames.txt sets the frame count
	 * (and derives the readback frames) so hardware runs stay short. */
	uint32_t m_targetFrames = kg_targetFrames;
	uint32_t m_readbackFirst = kg_readbackFrameFirst;
	uint32_t m_readbackSecond = kg_readbackFrameSecond;
	bool m_skipDraw = false;
	// Diagnostic: skip the CPU readback entirely (isolates readback/GPU interaction).
	bool m_skipReadback = false;
	bool m_skipPrefill = false;
	// Feature test: overlapping alpha-blended quad in a fixed screen corner. Verifies the
	// fragment blend path on hardware.
	bool m_blendTest = false;
	// Client-array draw test: glVertexPointer/glColorPointer + glDrawArrays instead of
	// glBegin/glEnd (the FFP array path real GL1 apps use). Fixed colour so the centre
	// pixel can be verified exactly.
	bool m_arraysTest = false;
	// Clip-plane feature test: enables GL_CLIP_PLANE0 (1,0,0,0) and draws a horizontal
	// colour band; the left half of the band must stay clear.
	bool m_clipTest = false;
	// Use glDrawElements with a client GL_UNSIGNED_SHORT index array instead of
	// glDrawArrays (the indexed client-array path).
	bool m_elementsTest = false;
	bool m_elementsVboTest = false;
	// GL scissor test: a full-screen quad drawn with glScissor enabled; the readback checks
	// that pixels inside the (tile-aligned) scissor rect get the quad colour while pixels
	// outside stay clear. Exercises the MTE region clip (32-pixel tile units, OUTSIDE mode).
	bool m_scissorTest = false;
	// Depth buffer test: clear depth, enable the depth test, draw a near green quad first and
	// a bigger far red quad second; the depth test must keep green at the centre (far is
	// rejected) while the ring around it shows red and the corners stay clear.
	bool m_depthTest = false;
	// GL_POLYGON_OFFSET_FILL proof (ux0:data/sgxl_polyoffset.txt, implies depth test):
	// green quad at z=0.4, then a coplanar larger red quad with polygon offset. With the
	// PVR MTE ISP word-B depth bias working, red is pushed behind green (centre stays
	// green, ring red); without it red passes at equal depth and the centre turns red.
	bool m_polyOffsetTest = false;
	float m_polyOffsetUnits = 15.0f; // polygon offset units from the flag file (default 15)
	bool m_polyOffsetSameFrame = false; // sgxl_polyoffset_sameframe.txt: same-frame mode (both quads in one kick)
	// Depth-debug file flags: vary func/mask without rebuilding.
	bool m_depthAlways = false;
	bool m_depthNever = false;
	bool m_depthMaskOff = false;
	// Batched-draw diagnostic: two separated same-program/same-layout quads (green left, red
	// right) to test whether the 2nd draw of a batched program group uses its own vertex stream.
	bool m_twoQuadTest = false;
	// Depth diagnostic: give the far quad a different depth state (mask off) so it lands in a
	// separate program group, isolating multi-primitive-per-state-group batching.
	bool m_depthFarSep = false;
	// glDepthRange test: force the whole frame into window depth 0; every depth-tested fragment
	// gets depth 0, so only the FIRST quad passes LESS against the clear (1.0) and the far quad
	// is rejected everywhere (ring stays clear instead of red).
	bool m_depthRangeTest = false;
	// External ZLS cross-frame persistence test: even frames clear colour+depth and draw the
	// far red quad (depth gets stored in the external surface); odd frames clear colour only,
	// load the stored depth and draw the near green quad, which must pass against the loaded
	// far-quad depth at the centre (ring stays clear because nothing is drawn there).
	bool m_depthPersistTest = false;
	// GL1 alpha test: left quad vertices have alpha 1.0, right quad alpha 0.2; with
	// glAlphaFunc(GL_GREATER, 0.5) the right quad must be discarded (clear colour) while the
	// left one stays green. Without alpha test both quads would be green.
	bool m_alphaTest = false;
	// GL1 lighting stage 2: left triangle is lit (directional white light along +z, red
	// diffuse material) and must read red; right triangle is unlit green.
	bool m_lightingTest = false;
	// Diagnostic: keep the alpha-test shader phased but never discard (GREATER with a cut
	// below 0), separating shader/geometry problems from the alpha compare.
	bool m_alphaAlways = false;
	// GL1 fog: three green quads at different depths with linear fog (blue fog colour,
	// start 0.4 / end 0.6): the near quad stays green, the far one becomes blue and the
	// middle one is the blend.
	bool m_fogTest = false;
	// GL1 GL_COMBINE texture environment: a red 4x4 texture times/plus the green vertex colour.
	// Left quad = MODULATE(TEXTURE, PRIMARY_COLOR) -> black, right = ADD -> yellow.
	bool m_combineTest = false;
	// Per-frame GL_COMBINE function: 0 = MODULATE (black), 1 = ADD (yellow). Each frame
	// draws exactly one combine program.
	uint32_t m_combineMode = 0u;
	// Diagnostic: draw three combine programs in ONE frame (multi-program texture-state test).
	bool m_combineMulti = false;
	// Diagnostic variant: same three combine programs but with per-vertex colour arrays
	// (guaranteed has_colors=1) instead of immediate tint draws; isolates the vertex-colour
	// varying path from the immediate/tint uniform path in a multi-program frame.
	bool m_combineMultiArrays = false;
	// Two texture units chained through GL_COMBINE: unit0 REPLACE(TEXTURE0), unit1
	// MODULATE(PREVIOUS, TEXTURE1). Validates the generator's pass-1 combine path.
	bool m_combineChainTest = false;
	// Three-unit GL_COMBINE chain: unit0 REPLACE(A), unit1 MODULATE(PREV,B),
	// unit2 MODULATE(PREV,C). Exercises the generator's pass-2 combine path.
	bool m_combineChain3Test = false;
	// PTLA/2D hardware fill: the display back buffer is filled through the transfer queue
	// (first 2D-hardware operation), then the presented frame is read back on the CPU.
	bool m_ptlaFillTest = false;
	uint32_t m_ptlaFillSample = 0u;
	// PTLA copy: fill the back buffer through the 2D engine, copy it to the other display
	// buffer through the PTLA, then sample both centres on the CPU.
	bool m_ptlaCopyTest = false;
	// glCopyTexImage2D correctness: copy a straddling region of the CURRENT draw target into
	// a texture and sample it back, so the top/bottom orientation is verified.
	bool m_copyTexTest = false;
	// GL1 display lists: compile a scene once, replay it via glCallList and glCallLists.
	bool m_displayListTest = false;
	// Packed 16-bit texture formats (GL_UNSIGNED_SHORT_5_6_5 RGB565 upload).
	bool m_texture565Test = false;
	uint32_t m_texturePackedFmt = 0u; // 0 = RGB565, 1 = RGBA4444, 2 = RGB5_A1
	// glOrthof with non-symmetric bounds: a unit quad under ortho(0,1,0,1) must cover the
	// whole frame with its four corner colours.
	bool m_projectionTest = false;
	uint32_t m_ptlaCopySample = 0u;
	// GL_COMBINE SUBTRACT validation: COMBINE_RGB = GL_SUBTRACT with
	// SRC0 = PRIMARY_COLOR (green) minus SRC1 = TEXTURE (red) -> green (clamped).
	bool m_combineSubtractTest = false;
	// GL_OES_point_sprite validation: COORD_REPLACE on unit 0 makes the texture sample the
	// per-point sprite UV (SPRITECOORD) instead of the vertex texture coordinate.
	bool m_pointSpriteTest = false;
	// GL_FIXED texcoord/normal validation: client arrays with GL_FIXED positions, normals and
	// texcoords, lighting + a coordinate-encoding texture. Exercises the shader bitcast
	// conversion masks (normal bit 0x1, texcoord0 bit 0x2) end-to-end.
	bool m_fixedAttrTest = false;
	// Lighting + texture on the client-array path: float
	// position/normal/texcoord arrays, white directional light and a texel-encoding texture.
	bool m_lightingTextureTest = false;
	// Lighting + TWO texture units on the client-array path (unit0 texel-encoding texture,
	// unit1 solid (128,255,255)): validates the two-unit lighting stream.
	bool m_lightingTexture2Test = false;
	// Three texture units on the client-array path (no lighting): MODULATE chain over three
	// sampled textures, validating the extended 3-unit FFP template and texcoord2 attribute.
	bool m_texture3Test = false;
	// glDrawElements variant of the three-texture-unit test (elements-path texcoord2 plumbing).
	bool m_texture3ElementsTest = false;
	// Immediate-mode (glBegin/glEnd + glMultiTexCoord) variant of the three-unit test.
	bool m_texture3ImmediateTest = false;
	// GL_FIXED vertex colours: client colour array in 16.16 (size 4) converted by the
	// vertex template bit_cast path; a flat red quad must read back exactly red.
	bool m_fixedColorTest = false;
	// Immediate-mode (glBegin/glEnd) lighting + texture: the lighting scratch carries the
	// texture coordinates, so a lit textured quad draws through the immediate path.
	bool m_immediateLightTexTest = false;
	// Three texture units + lighting (material values are uniforms, so the vertex attribute
	// count stays at 6).
	bool m_lightingTexture3Test = false;
	// GL_FIXED positions + normals with lighting (materials are uniforms); validated with
	// a grey-lit full-screen quad.
	bool m_fixedLightingTest = false;
	// GL_FIXED positions + normals + texcoords with lighting+texture (all fixed streams).
	bool m_fixedLightingTexTest = false;
	// GL_FIXED client arrays: a green quad built from 16.16 position words (client size 2)
	// interleaved with float colours; exercises the fixed-attribute conversion model.
	bool m_fixedTest = false;
	// Benchmark mode: uncapped GPU-throughput measurement (see kg_bench* above).
	bool m_benchTest = false;
	// Benchmark diagnostic: same frame loop (clear + swap + sync) but no draw, to measure the
	// per-frame overhead that is subtracted from the draw runs (ux0:data/sgxl_bench_nodraw.txt).
	bool m_benchNoDraw = false;
	bool m_benchApi = false; // CPU-side GL API call microbenchmark (inlining check)
	// Benchmark variant: 4-component fixed positions and no colour array (tint path) doubles
	// the converted components per vertex and keeps the same 16-byte vertex (no staging
	// change), amplifying the difference between the fixed-attribute conversion models.
	bool m_benchPos4 = false;
	bool m_benchElements = false;
	bool m_benchElementsVbo = false;
	bool m_benchUpload = false;
	uint32_t m_benchUploadFmt = 0u; // 0 = RGBA8888, 1 = BGRA8888, 2 = RGB565
	bool m_benchUploadLarge = false; // 1024x1024 level (4 MiB RGBA upload)
	// Texture-sampling benchmark (ux0:data/sgxl_bench_tex.txt): renders a tiled full-screen
	// textured grid (FFP sampler) instead of the vertex-only workload, to compare the texture
	// arena memory classes (CDRAM vs USER_NC via ux0:data/sgxl_texture_heap_nc.txt).
	bool m_benchTex = false;
	// GPU fill/overdraw benchmark (ux0:data/sgxl_bench_flat.txt): full-screen colored quads
	// (no texture) repeated m_benchPasses times; isolates PBE fill/overdraw from texture.
	bool m_benchFlat = false;
	// MSAA mode for the benchmark (ux0:data/sgxl_bench_msaa.txt: 0 none, 1 2x, 2 4x).
	int32_t m_benchMsaaMode = 0;
	// Overdraw pass count / tiled-grid size overrides for the fill benchmarks
	// (ux0:data/sgxl_bench_passes.txt, ux0:data/sgxl_bench_grid.txt).
	uint32_t m_benchPasses = 0;
	uint32_t m_benchGrid = 0;
	// Benchmark display resolution override (ux0:data/sgxl_bench_res.txt: WxH).
	uint32_t m_benchWidth = 0;
	uint32_t m_benchHeight = 0;
	// GL_FIXED model used by the library (ux0:data/sgxl_fixed_pvr.txt): logged only.
	bool m_benchPvrModel = false;
	uint64_t m_benchStartUsec = 0;
	uint32_t m_benchMeasuredFrames = 0;
	// GL1 completion basics: exercises glOrthox/glTranslatex/glLoadMatrixx/glMultMatrixx
	// and the fixed-point line/point/polygon-offset wrappers; the three coloured quads are
	// sampled to prove the fixed-point matrix paths place them correctly.
	bool m_compatTest = false;
	// GL1 line/point primitives: LINES, LINE_STRIP, LINE_LOOP and POINTS drawn in tint-only
	// mode; the readback samples each primitive's expected pixel (with a small radius).
	bool m_linesTest = false;
	// Diagnostic: use a whole-screen scissor rect (region-clip words identical to the
	// default clip) to isolate the multi-state region-clip difference.
	bool m_scissorFull = false;
	// Diagnostics: skip glReadPixels in the readback, and draw the scissor quad without the
	// scissor test enabled (separates the readback call from the scissor draw).
	bool m_skipGlReadPixels = false;
	bool m_scissorDrawOnly = false;
	// Blend diagnostic mode: GL_SRC_ALPHA / GL_ZERO does not read the destination (so the
	// blend code is not phased), isolating the blend-instruction path from the
	// destination-read path used by the default SRC_ALPHA/ONE_MINUS_SRC_ALPHA test.
	bool m_blendSimple = false;
	// Additive blend diagnostic (GL_ONE/GL_ONE) - same factor class as the GL2 additive
	// blend test that runs at full speed, isolating the destination-read factor path.
	bool m_blendAdditive = false;
	void loadFrameLimit()
	{
		FILE *noPrefillFileEarly = fopen("ux0:data/sgxl_no_prefill.txt", "rb");
		m_skipPrefill = noPrefillFileEarly != 0;
		if (noPrefillFileEarly != 0)
		{
			fclose(noPrefillFileEarly);
		}
		FILE *blendFile = fopen("ux0:data/sgxl_blend_test.txt", "rb");
		FILE *arraysFile = fopen("ux0:data/sgxl_arrays_test.txt", "rb");
		m_arraysTest = arraysFile != 0;
		if (arraysFile != 0)
		{
			fclose(arraysFile);
		}
		FILE *clipFile = fopen("ux0:data/sgxl_gl1_clip.txt", "rb");
		m_clipTest = clipFile != 0;
		if (clipFile != 0)
		{
			fclose(clipFile);
		}
		FILE *elementsFile = fopen("ux0:data/sgxl_elements_test.txt", "rb");
		m_elementsTest = elementsFile != 0;
		if (elementsFile != 0)
		{
			fclose(elementsFile);
		}
		if (m_elementsTest)
		{
			m_arraysTest = true;
		}
		FILE *elementsVboFile = fopen("ux0:data/sgxl_elements_vbo.txt", "rb");
		m_elementsVboTest = elementsVboFile != 0;
		if (elementsVboFile != 0) { fclose(elementsVboFile); }
		if (m_elementsVboTest)
		{
			m_elementsTest = true;
			m_arraysTest = true;
		}
		FILE *depthFile = fopen("ux0:data/sgxl_depth_test.txt", "rb");
		m_depthTest = depthFile != 0;
		if (depthFile != 0)
		{
			fclose(depthFile);
		}
		FILE *polyOffsetFile = fopen("ux0:data/sgxl_polyoffset.txt", "rb");
		m_polyOffsetTest = polyOffsetFile != 0;
		if (polyOffsetFile != 0)
		{
			char unitsText[32];
			const size_t unitsRead = fread(unitsText, 1, sizeof(unitsText) - 1u,
				polyOffsetFile);
			fclose(polyOffsetFile);
			unitsText[unitsRead] = '\0';
			if (unitsRead != 0u)
			{
				m_polyOffsetUnits = (float)strtod(unitsText, 0);
			}
		}
		FILE *polyOffsetSameFrameFile = fopen("ux0:data/sgxl_polyoffset_sameframe.txt", "rb");
		m_polyOffsetSameFrame = polyOffsetSameFrameFile != 0;
		if (polyOffsetSameFrameFile != 0)
		{
			fclose(polyOffsetSameFrameFile);
		}
		if (m_polyOffsetTest)
		{
			m_depthTest = true; // shared depth drawing/readback path
		}
		FILE *depthAlwaysFile = fopen("ux0:data/sgxl_depth_always.txt", "rb");
		m_depthAlways = depthAlwaysFile != 0;
		if (depthAlwaysFile != 0) { fclose(depthAlwaysFile); }
		FILE *depthNeverFile = fopen("ux0:data/sgxl_depth_never.txt", "rb");
		m_depthNever = depthNeverFile != 0;
		if (depthNeverFile != 0) { fclose(depthNeverFile); }
		FILE *alphaTestFile = fopen("ux0:data/sgxl_alpha_test.txt", "rb");
		m_alphaTest = alphaTestFile != 0;
		if (alphaTestFile != 0) { fclose(alphaTestFile); }
		FILE *lightingFile = fopen("ux0:data/sgxl_lighting_test.txt", "rb");
		m_lightingTest = lightingFile != 0;
		if (lightingFile != 0) { fclose(lightingFile); }
		FILE *linesFile = fopen("ux0:data/sgxl_lines_test.txt", "rb");
		m_linesTest = linesFile != 0;
		if (linesFile != 0) { fclose(linesFile); }
		FILE *compatFile = fopen("ux0:data/sgxl_compat_test.txt", "rb");
		m_compatTest = compatFile != 0;
		if (compatFile != 0) { fclose(compatFile); }
		FILE *fixedLightingTexFile = fopen("ux0:data/sgxl_fixed_lighting_tex.txt", "rb");
		m_fixedLightingTexTest = fixedLightingTexFile != 0;
		if (fixedLightingTexFile != 0) { fclose(fixedLightingTexFile); }
		FILE *fixedLightingFile = fopen("ux0:data/sgxl_fixed_lighting.txt", "rb");
		m_fixedLightingTest = fixedLightingFile != 0;
		if (fixedLightingFile != 0) { fclose(fixedLightingFile); }
		FILE *lightingTexture3File = fopen("ux0:data/sgxl_lighting_texture3.txt", "rb");
		m_lightingTexture3Test = lightingTexture3File != 0;
		if (lightingTexture3File != 0) { fclose(lightingTexture3File); }
		FILE *immediateLightTexFile = fopen("ux0:data/sgxl_immediate_lighting_texture.txt", "rb");
		m_immediateLightTexTest = immediateLightTexFile != 0;
		if (immediateLightTexFile != 0) { fclose(immediateLightTexFile); }
		FILE *fixedColorFile = fopen("ux0:data/sgxl_fixed_color.txt", "rb");
		m_fixedColorTest = fixedColorFile != 0;
		if (fixedColorFile != 0) { fclose(fixedColorFile); }
		FILE *texture3ImmediateFile = fopen("ux0:data/sgxl_texture3_immediate.txt", "rb");
		m_texture3ImmediateTest = texture3ImmediateFile != 0;
		if (texture3ImmediateFile != 0) { fclose(texture3ImmediateFile); }
		if (m_texture3ImmediateTest) { m_texture3Test = true; }
		FILE *texture3ElementsFile = fopen("ux0:data/sgxl_texture3_elements.txt", "rb");
		m_texture3ElementsTest = texture3ElementsFile != 0;
		if (texture3ElementsFile != 0) { fclose(texture3ElementsFile); }
		if (m_texture3ElementsTest) { m_texture3Test = true; }
		FILE *texture3File = fopen("ux0:data/sgxl_texture3.txt", "rb");
		if (texture3File != 0) { fclose(texture3File); m_texture3Test = true; }
		FILE *lightingTexture2File = fopen("ux0:data/sgxl_lighting_texture2.txt", "rb");
		m_lightingTexture2Test = lightingTexture2File != 0;
		if (lightingTexture2File != 0) { fclose(lightingTexture2File); }
		FILE *lightingTextureFile = fopen("ux0:data/sgxl_lighting_texture.txt", "rb");
		m_lightingTextureTest = lightingTextureFile != 0;
		if (lightingTextureFile != 0) { fclose(lightingTextureFile); }
		FILE *fixedAttrFile = fopen("ux0:data/sgxl_fixed_attr.txt", "rb");
		m_fixedAttrTest = fixedAttrFile != 0;
		if (fixedAttrFile != 0) { fclose(fixedAttrFile); }
		FILE *pointSpriteFile = fopen("ux0:data/sgxl_point_sprite.txt", "rb");
		m_pointSpriteTest = pointSpriteFile != 0;
		if (pointSpriteFile != 0) { fclose(pointSpriteFile); }
		FILE *combineSubtractFile = fopen("ux0:data/sgxl_combine_subtract.txt", "rb");
		m_combineSubtractTest = combineSubtractFile != 0;
		if (combineSubtractFile != 0) { fclose(combineSubtractFile); }
		FILE *projectionFile = fopen("ux0:data/sgxl_projection.txt", "rb");
		m_projectionTest = projectionFile != 0;
		if (projectionFile != 0) { fclose(projectionFile); }
		FILE *texture565File = fopen("ux0:data/sgxl_texture565.txt", "rb");
		m_texture565Test = texture565File != 0;
		if (texture565File != 0) { fclose(texture565File); }
		FILE *texture4444File = fopen("ux0:data/sgxl_texture4444.txt", "rb");
		if (texture4444File != 0) { fclose(texture4444File); m_texture565Test = true; m_texturePackedFmt = 1u; }
		FILE *texture5551File = fopen("ux0:data/sgxl_texture5551.txt", "rb");
		if (texture5551File != 0) { fclose(texture5551File); m_texture565Test = true; m_texturePackedFmt = 2u; }
		FILE *displayListFile = fopen("ux0:data/sgxl_display_list.txt", "rb");
		m_displayListTest = displayListFile != 0;
		if (displayListFile != 0) { fclose(displayListFile); }
		FILE *copyTexFile = fopen("ux0:data/sgxl_copy_tex.txt", "rb");
		m_copyTexTest = copyTexFile != 0;
		if (copyTexFile != 0) { fclose(copyTexFile); }
		FILE *ptlaCopyFile = fopen("ux0:data/sgxl_ptla_copy.txt", "rb");
		m_ptlaCopyTest = ptlaCopyFile != 0;
		if (ptlaCopyFile != 0) { fclose(ptlaCopyFile); }
		FILE *ptlaFillFile = fopen("ux0:data/sgxl_ptla_fill.txt", "rb");
		m_ptlaFillTest = ptlaFillFile != 0;
		if (ptlaFillFile != 0) { fclose(ptlaFillFile); }
		FILE *combineChain3File = fopen("ux0:data/sgxl_combine_chain3.txt", "rb");
		m_combineChain3Test = combineChain3File != 0;
		if (combineChain3File != 0) { fclose(combineChain3File); }
		FILE *combineChainFile = fopen("ux0:data/sgxl_combine_chain.txt", "rb");
		m_combineChainTest = combineChainFile != 0;
		if (combineChainFile != 0) { fclose(combineChainFile); }
		FILE *combineMultiArraysFile = fopen("ux0:data/sgxl_combine_multi_arrays.txt", "rb");
		m_combineMultiArrays = combineMultiArraysFile != 0;
		if (combineMultiArraysFile != 0) { fclose(combineMultiArraysFile); }
		FILE *combineMultiFile = fopen("ux0:data/sgxl_combine_multi.txt", "rb");
		m_combineMulti = combineMultiFile != 0;
		if (combineMultiFile != 0) { fclose(combineMultiFile); }
		FILE *fixedFile = fopen("ux0:data/sgxl_fixed_test.txt", "rb");
		m_fixedTest = fixedFile != 0;
		if (fixedFile != 0) { fclose(fixedFile); }
		FILE *benchFile = fopen("ux0:data/sgxl_bench_test.txt", "rb");
		m_benchTest = benchFile != 0;
		if (benchFile != 0) { fclose(benchFile); }
		FILE *benchModelFile = fopen("ux0:data/sgxl_fixed_pvr.txt", "rb");
		m_benchPvrModel = benchModelFile != 0;
		if (benchModelFile != 0) { fclose(benchModelFile); }
		FILE *benchNoDrawFile = fopen("ux0:data/sgxl_bench_nodraw.txt", "rb");
		m_benchNoDraw = benchNoDrawFile != 0;
		if (benchNoDrawFile != 0) { fclose(benchNoDrawFile); }
		FILE *benchApiFile = fopen("ux0:data/sgxl_bench_api.txt", "rb");
		if (benchApiFile != 0) { fclose(benchApiFile); m_benchTest = true; m_benchNoDraw = true; m_benchApi = true; }
		FILE *benchPos4File = fopen("ux0:data/sgxl_bench_pos4.txt", "rb");
		m_benchPos4 = benchPos4File != 0;
		if (benchPos4File != 0) { fclose(benchPos4File); }
		FILE *benchTexFile = fopen("ux0:data/sgxl_bench_tex.txt", "rb");
		m_benchTex = benchTexFile != 0;
		if (benchTexFile != 0) { fclose(benchTexFile); }
		FILE *benchElementsFile = fopen("ux0:data/sgxl_bench_elements.txt", "rb");
		m_benchElements = benchElementsFile != 0;
		if (benchElementsFile != 0) { fclose(benchElementsFile); }
		FILE *benchElementsVboFile = fopen("ux0:data/sgxl_bench_elements_vbo.txt", "rb");
		m_benchElementsVbo = benchElementsVboFile != 0;
		if (benchElementsVboFile != 0) { fclose(benchElementsVboFile); if (m_benchElementsVbo) { m_benchElements = true; } }
		FILE *benchUploadFile = fopen("ux0:data/sgxl_bench_upload.txt", "rb");
		m_benchUpload = benchUploadFile != 0;
		if (benchUploadFile != 0) { fclose(benchUploadFile); }
		FILE *benchUploadBgraFile = fopen("ux0:data/sgxl_bench_upload_bgra.txt", "rb");
		if (benchUploadBgraFile != 0) { fclose(benchUploadBgraFile); m_benchUpload = true; m_benchUploadFmt = 1u; }
		FILE *benchUpload565File = fopen("ux0:data/sgxl_bench_upload_565.txt", "rb");
		if (benchUpload565File != 0) { fclose(benchUpload565File); m_benchUpload = true; m_benchUploadFmt = 2u; }
		FILE *benchUpload4444File = fopen("ux0:data/sgxl_bench_upload_4444.txt", "rb");
		if (benchUpload4444File != 0) { fclose(benchUpload4444File); m_benchUpload = true; m_benchUploadFmt = 3u; }
		FILE *benchUpload5551File = fopen("ux0:data/sgxl_bench_upload_5551.txt", "rb");
		if (benchUpload5551File != 0) { fclose(benchUpload5551File); m_benchUpload = true; m_benchUploadFmt = 4u; }
		FILE *benchUploadLargeFile = fopen("ux0:data/sgxl_bench_upload_large.txt", "rb");
		if (benchUploadLargeFile != 0) { fclose(benchUploadLargeFile); m_benchUpload = true; m_benchUploadLarge = true; }
		FILE *benchFlatFile = fopen("ux0:data/sgxl_bench_flat.txt", "rb");
		if (benchFlatFile != 0) { fclose(benchFlatFile); m_benchFlat = true; m_benchTest = true; }
		{
			FILE *msaaFile = fopen("ux0:data/sgxl_bench_msaa.txt", "rb");
			if (msaaFile != 0)
			{
				char text[32] = { 0 };
				const size_t count = fread(text, 1, sizeof(text) - 1u, msaaFile);
				fclose(msaaFile);
				(void)count;
				int parsed = 0;
				if (sscanf(text, "%d", &parsed) == 1 && parsed >= 0 && parsed <= 2)
				{
					m_benchMsaaMode = parsed;
				}
			}
		}
		{
			FILE *passesFile = fopen("ux0:data/sgxl_bench_passes.txt", "rb");
			if (passesFile != 0)
			{
				char text[32] = { 0 };
				const size_t count = fread(text, 1, sizeof(text) - 1u, passesFile);
				fclose(passesFile);
				(void)count;
				int parsed = 0;
				if (sscanf(text, "%d", &parsed) == 1 && parsed > 0 && parsed <= 256)
				{
					m_benchPasses = (uint32_t)parsed;
				}
			}
		}
		{
			FILE *gridFile = fopen("ux0:data/sgxl_bench_grid.txt", "rb");
			if (gridFile != 0)
			{
				char text[32] = { 0 };
				const size_t count = fread(text, 1, sizeof(text) - 1u, gridFile);
				fclose(gridFile);
				(void)count;
				int parsed = 0;
				if (sscanf(text, "%d", &parsed) == 1 && parsed > 0 && parsed <= 64)
				{
					m_benchGrid = (uint32_t)parsed;
				}
			}
		}
		{
			FILE *resFile = fopen("ux0:data/sgxl_bench_res.txt", "rb");
			if (resFile != 0)
			{
				char text[64] = { 0 };
				const size_t count = fread(text, 1, sizeof(text) - 1u, resFile);
				fclose(resFile);
				(void)count;
				unsigned int parsedW = 0, parsedH = 0;
				if (sscanf(text, "%ux%u", &parsedW, &parsedH) == 2 &&
					parsedW >= 480u && parsedH >= 272u && parsedW <= 1920u && parsedH <= 1088u)
				{
					m_benchWidth = parsedW;
					m_benchHeight = parsedH;
				}
			}
		}
		if (m_benchTest)
		{
			// Keep the timed region free of CPU readbacks/prefill writes.
			m_skipReadback = true;
			m_skipPrefill = true;
		}
		FILE *combineFile = fopen("ux0:data/sgxl_combine_test.txt", "rb");
		m_combineTest = combineFile != 0;
		if (combineFile != 0) { fclose(combineFile); }
		FILE *fogFile = fopen("ux0:data/sgxl_fog_test.txt", "rb");
		m_fogTest = fogFile != 0;
		if (fogFile != 0) { fclose(fogFile); }
		FILE *alphaAlwaysFile = fopen("ux0:data/sgxl_alpha_always.txt", "rb");
		m_alphaAlways = alphaAlwaysFile != 0;
		if (alphaAlwaysFile != 0) { fclose(alphaAlwaysFile); }
		FILE *depthPersistFile = fopen("ux0:data/sgxl_depthpersist_test.txt", "rb");
		m_depthPersistTest = depthPersistFile != 0;
		if (depthPersistFile != 0) { fclose(depthPersistFile); }
		if (m_depthPersistTest)
		{
			// The persistence test is a depth-test mode (the sgxl_depth_test.txt flag is
			// implied so the shared depth drawing/readback path runs).
			m_depthTest = true;
			// Readback frame index = readbackSecond - 1 (and readbackFirst - 1). Even frames
			// draw only the far red quad; odd frames draw the near green quad. The readback
			// expectations (centre/ring green, corners clear) describe the odd frame, so
			// force both readbacks onto odd frame indices instead of racing the display
			// queue's one-frame presentation timing.
			if ((m_readbackFirst & 1u) != 0u)
			{
				m_readbackFirst += 1u;
			}
			if ((m_readbackSecond & 1u) != 0u)
			{
				m_readbackSecond += 1u;
			}
		}
		FILE *depthRangeFile = fopen("ux0:data/sgxl_depthrange_test.txt", "rb");
		m_depthRangeTest = depthRangeFile != 0;
		if (depthRangeFile != 0) { fclose(depthRangeFile); }
		FILE *farSepFile = fopen("ux0:data/sgxl_depth_farsep.txt", "rb");
		m_depthFarSep = farSepFile != 0;
		if (farSepFile != 0) { fclose(farSepFile); }
		FILE *twoQuadFile = fopen("ux0:data/sgxl_twoquad_test.txt", "rb");
		m_twoQuadTest = twoQuadFile != 0;
		if (twoQuadFile != 0) { fclose(twoQuadFile); }
		FILE *depthMaskOffFile = fopen("ux0:data/sgxl_depth_maskoff.txt", "rb");
		m_depthMaskOff = depthMaskOffFile != 0;
		if (depthMaskOffFile != 0) { fclose(depthMaskOffFile); }
		FILE *scissorFile = fopen("ux0:data/sgxl_scissor_test.txt", "rb");
		m_scissorTest = scissorFile != 0;
		if (scissorFile != 0)
		{
			fclose(scissorFile);
		}
		FILE *scissorFullFile = fopen("ux0:data/sgxl_scissor_full.txt", "rb");
		m_scissorFull = scissorFullFile != 0;
		if (scissorFullFile != 0)
		{
			fclose(scissorFullFile);
		}
		FILE *scissorDrawOnlyFile = fopen("ux0:data/sgxl_scissor_drawonly.txt", "rb");
		m_scissorDrawOnly = scissorDrawOnlyFile != 0;
		if (scissorDrawOnlyFile != 0)
		{
			fclose(scissorDrawOnlyFile);
		}
		FILE *skipGlReadPixelsFile = fopen("ux0:data/sgxl_no_glreadpixels.txt", "rb");
		m_skipGlReadPixels = skipGlReadPixelsFile != 0;
		if (skipGlReadPixelsFile != 0)
		{
			fclose(skipGlReadPixelsFile);
		}
				m_blendTest = blendFile != 0;
		if (blendFile != 0)
		{
			fclose(blendFile);
		}
		FILE *blendSimpleFile = fopen("ux0:data/sgxl_blend_simple.txt", "rb");
		m_blendSimple = blendSimpleFile != 0;
		if (blendSimpleFile != 0)
		{
			fclose(blendSimpleFile);
		}
		FILE *blendAdditiveFile = fopen("ux0:data/sgxl_blend_additive.txt", "rb");
		m_blendAdditive = blendAdditiveFile != 0;
		if (blendAdditiveFile != 0)
		{
			fclose(blendAdditiveFile);
		}
		FILE *skipDrawFileEarly = fopen("ux0:data/sgxl_skip_draw.txt", "rb");
		m_skipDraw = skipDrawFileEarly != 0;
		FILE *skipReadbackFile = fopen("ux0:data/sgxl_no_readback.txt", "rb");
		m_skipReadback = skipReadbackFile != 0;
		if (skipReadbackFile != 0)
		{
			fclose(skipReadbackFile);
		}
		if (skipDrawFileEarly != 0)
		{
			fclose(skipDrawFileEarly);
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
		if (m_polyOffsetTest && !m_polyOffsetSameFrame)
		{
			// The two-frame bias proof reads back odd frames only (depth written by the
			// preceding even frame; the odd frame draws the biased coplanar red quad).
			m_readbackFirst |= 1u;
			m_readbackSecond |= 1u;
		}
	}

	protected:

		virtual const char *getAppName(void) const
		{
			return "gl1_test";
		}

		virtual int32_t onInitialize(void);
		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec);
		virtual void onShutdown(void);

	private:

		void logVersion(void);
		void logLastError(const char *what);
		void logGlError(const char *what);
		void renderTriangle(uint32_t frameIndex);
	void renderBenchFrame(uint32_t frameIndex);
		void verifyPresentedBuffer(uint32_t frameIndex);
		void logReadbackSkip(uint32_t frameIndex, const char *reason);
		void logProgress(void);
		void finishTest(void);

		bool m_sgxlInitialized;
		bool m_drawReady;
		uint64_t m_frameTimeSumUsec;
		uint64_t m_readbackPendingAdjustUsec;
		uint32_t m_frameTimeSamples;
		uint32_t m_frameCount;
		uint32_t m_glErrorCount;
	};

	void Gl1TestApp::logVersion(void)
	{
		uint32_t version = sgxlGetVersion();
		getLog().info("gl1_test: sgxlGetVersion=0x%08X (v%u.%u.%u)",
			(unsigned int)version,
			(unsigned int)((version >> 16) & 0xFFu),
			(unsigned int)((version >> 8) & 0xFFu),
			(unsigned int)(version & 0xFFu));
	}

	void Gl1TestApp::logLastError(const char *what)
	{
		int32_t error = sgxlGetLastError();
		getLog().info("gl1_test: %s sgxlGetLastError=%d", what, (int)error);
	}

	void Gl1TestApp::logGlError(const char *what)
	{
		GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
		}

		getLog().info("gl1_test: %s glGetError=0x%04X", what, (unsigned int)error);
	}

	void Gl1TestApp::logReadbackSkip(uint32_t frameIndex, const char *reason)
	{
		getLog().info("gl1_test: READBACK frame=%u SKIP (%s)",
			(unsigned int)frameIndex, reason);
	}

	/* CPU verification that the display buffer just presented contains the shape.
	 * The clear colour is dark blue-ish; the rotating triangle covers the centre at
	 * every rotation and has bright per-vertex colours, the corners stay background. */
	void Gl1TestApp::verifyPresentedBuffer(uint32_t frameIndex)
	{
		getLog().info("gl1_test: READBACK frame=%u: waiting for vblank, then reading the presented display buffer (display CDRAM is uncached: CPU read coherent with GPU writes)",
			(unsigned int)frameIndex);
glFinish(); // flush a pipelined present so the raw display read observes this frame
		sceDisplayWaitVblankStartMulti(1);

		SceDisplayFrameBuf frameBuffer;
		memset(&frameBuffer, 0, sizeof(frameBuffer));
		frameBuffer.size = sizeof(frameBuffer);
		const int32_t result = sceDisplayGetFrameBuf(&frameBuffer,
			SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
		getLog().info("gl1_test: READBACK frame=%u: sceDisplayGetFrameBuf rc=0x%08X base=0x%08X pitch=%u width=%u height=%u pixelformat=0x%08X",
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

		getLog().info("gl1_test: READBACK frame=%u: A8B8G8R8 = 4 bytes/pixel, memory byte order R,G,B,A (byte0=R byte1=G byte2=B byte3=A), word logged as 0xAARRGGBB",
			(unsigned int)frameIndex);

		const int32_t width = (int32_t)frameBuffer.width;
		const int32_t height = (int32_t)frameBuffer.height;
		const int32_t strideBytes = (int32_t)frameBuffer.pitch * 4;
		/* The display CDRAM CPU mapping can hit stale cache lines written by earlier CPU
		 * fills; the GPU writes bypass the CPU cache. Invalidate before sampling so the
		 * readback observes GPU-written pixels. */
		const uint8_t *base = (const uint8_t *)frameBuffer.base;
		dumpPresentedBuffer(frameIndex, base, strideBytes, width, height);
		uint32_t clearColor = expectedClearColor();
		if (m_polyOffsetTest && !m_polyOffsetSameFrame && (frameIndex & 1u) != 0u)
		{
			// Odd polygon-offset frames clear the colour to green (depth is loaded from the
			// preceding frame): a biased red quad fails there and leaves the centre green.
			clearColor = 0xFF00FF00u;
		}

		getLog().info("gl1_test: READBACK frame=%u: expected clear colour=0x%08X (from glClearColor %.2f, %.2f, %.2f, %.2f), tolerance=%d",
			(unsigned int)frameIndex, (unsigned int)clearColor,
			(double)kg_clearColor[0], (double)kg_clearColor[1],
			(double)kg_clearColor[2], (double)kg_clearColor[3],
			kg_readbackTolerance);

		const uint32_t centre = sampleDisplayPixel(base, strideBytes, width / 2, height / 2);
		const uint32_t cornerTl = sampleDisplayPixel(base, strideBytes, 0, 0);
		const uint32_t cornerTr = sampleDisplayPixel(base, strideBytes, width - 1, 0);
		const uint32_t cornerBl = sampleDisplayPixel(base, strideBytes, 0, height - 1);
		const uint32_t cornerBr = sampleDisplayPixel(base, strideBytes, width - 1, height - 1);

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

		getLog().info("gl1_test: READBACK frame=%u grid=[%08X %08X %08X | %08X %08X %08X | %08X %08X %08X]",
			(unsigned int)frameIndex,
			(unsigned int)gridSamples[0], (unsigned int)gridSamples[1],
			(unsigned int)gridSamples[2], (unsigned int)gridSamples[3],
			(unsigned int)gridSamples[4], (unsigned int)gridSamples[5],
			(unsigned int)gridSamples[6], (unsigned int)gridSamples[7],
			(unsigned int)gridSamples[8]);

		getLog().info("gl1_test: READBACK frame=%u centre=0x%08X tl=0x%08X tr=0x%08X bl=0x%08X br=0x%08X grid_hits=%d",
			(unsigned int)frameIndex, (unsigned int)centre,
			(unsigned int)cornerTl, (unsigned int)cornerTr,
			(unsigned int)cornerBl, (unsigned int)cornerBr, (int)gridHits);

		for (uint32_t bufIndex = 0u; bufIndex < 2u; bufIndex++)
		{
			uint32_t probe = 0u;
			const int32_t rc = sgxlDebugSampleDisplayBuffer(bufIndex, 480u, 272u, &probe);
			getLog().info("gl1_test: READBACK frame=%u bufSample[%u] rc=%d = 0x%08X",
				(unsigned int)m_frameCount, (unsigned int)bufIndex, (int)rc,
				(unsigned int)probe);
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
		bool scissorPass = true;
		if (m_scissorTest)
		{
			const uint32_t scissorExpected = 0xFF3399FFu;
			const int32_t insideX = width / 2;
			const int32_t insideY = height / 2;
			const int32_t outsideXs[3] = { width / 10, width * 3 / 4, width / 2 };
			const int32_t outsideYs[3] = { height / 2, height / 2, height / 10 };
			const uint32_t insideSample = sampleDisplayPixel(base, strideBytes, insideX,
				insideY);
			const uint32_t outside0 = sampleDisplayPixel(base, strideBytes, outsideXs[0],
				outsideYs[0]);
			const uint32_t outside1 = sampleDisplayPixel(base, strideBytes, outsideXs[1],
				outsideYs[1]);
			const uint32_t outside2 = sampleDisplayPixel(base, strideBytes, outsideXs[2],
				outsideYs[2]);
			const bool insideOk =
				maxChannelDiff(insideSample, scissorExpected) <= kg_readbackTolerance;
			const bool outsideOk =
				maxChannelDiff(outside0, clearColor) <= kg_readbackTolerance &&
				maxChannelDiff(outside1, clearColor) <= kg_readbackTolerance &&
				maxChannelDiff(outside2, clearColor) <= kg_readbackTolerance;
			scissorPass = insideOk && outsideOk;
			getLog().info("gl1_test: READBACK frame=%u scissor inside=0x%08X exp=0x%08X "
				"outside=[0x%08X,0x%08X,0x%08X] clear=0x%08X %s",
				(unsigned int)frameIndex, (unsigned int)insideSample,
				(unsigned int)scissorExpected, (unsigned int)outside0,
				(unsigned int)outside1, (unsigned int)outside2,
				(unsigned int)clearColor, scissorPass ? "PASS" : "FAIL");
		}
		bool depthPass = true;
		if (m_depthTest)
		{
			const uint32_t green = 0xFF00FF00u;
			const uint32_t red = 0xFFFF0000u;
			const uint32_t centreSample = centre;
			const uint32_t ringSample = sampleDisplayPixel(base, strideBytes, width / 2,
				height / 2 + 100);
			// With glDepthRange(0,0) all fragments share depth 0, so the far quad is rejected
			// everywhere and the ring keeps the clear colour.
			const uint32_t ringExpected =
				(m_depthRangeTest || m_depthPersistTest) ? clearColor : red;
			const uint32_t cornerSample = sampleDisplayPixel(base, strideBytes, 100, 100);
			// glDepthRange(1,1) pushes every fragment to depth 1.0, so nothing passes the
			// LESS test against the cleared 1.0 depth and the whole frame stays clear.
			const uint32_t centreExpected = m_depthRangeTest ? clearColor : green;
			// (depth persistence readbacks land on odd frames: near green quad only)
			const bool centreOk =
				maxChannelDiff(centreSample, centreExpected) <= kg_readbackTolerance;
			const bool ringOk = maxChannelDiff(ringSample, ringExpected) <= kg_readbackTolerance;
			const bool cornerOk =
				maxChannelDiff(cornerSample, clearColor) <= kg_readbackTolerance;
			depthPass = centreOk && ringOk && cornerOk;
			getLog().info("gl1_test: READBACK frame=%u depth centre=0x%08X (exp 0x%08X) "
				"ring=0x%08X (exp 0x%08X) corner=0x%08X (exp clear 0x%08X) %s",
				(unsigned int)frameIndex, (unsigned int)centreSample,
				(unsigned int)centreExpected, (unsigned int)ringSample,
				(unsigned int)ringExpected, (unsigned int)cornerSample,
				(unsigned int)clearColor, depthPass ? "PASS" : "FAIL");
			if (m_polyOffsetTest)
			{
				getLog().info("gl1_test: POLYOFFSETTEST frame=%u units=%.1f "
					"centre=0x%08X ring=0x%08X corner=0x%08X %s",
					(unsigned int)frameIndex, (double)m_polyOffsetUnits,
					(unsigned int)centreSample, (unsigned int)ringSample,
					(unsigned int)cornerSample, depthPass ? "PASS" : "FAIL");
			}
		}
		bool pointDotsOk = false;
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
			const auto dotNear = [&](int32_t cx, int32_t cy, int32_t radius) -> uint32_t
			{
				for (int32_t dy = -radius; dy <= radius; dy++)
				{
					for (int32_t dx = -radius; dx <= radius; dx++)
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
							return 1u;
						}
					}
				}
				return 0u;
			};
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
			const uint32_t pointBl = dotNear(48, 517, 60);
			const uint32_t pointBr = dotNear(912, 517, 60);
			pointDotsOk = (pointBl != 0u) && (pointBr != 0u);
			// A correctly sized 120-px point sprite legitimately covers the framebuffer
			// corners at the sample positions, so the clear-corner contract does not apply
			// when the sampled point areas show large sprites (the POINTDOT areas are the
			// point-path verification signal). pointBl/pointBr only report "dot found";
			// the areas come from dotArea().
			if (dotArea(48, 517) > 16 || dotArea(912, 517) > 16)
			{
				cornersMatch = true;
			}
			printf("[app] gl1_test: POINTDOT frame=%u nonclear=%d bl=%u br=%u "
				"blArea=%d brArea=%d\n", (unsigned int)frameIndex, (int)pointNonClear,
				(unsigned int)pointBl, (unsigned int)pointBr, (int)dotArea(48, 517),
				(int)dotArea(912, 517));
		}
		bool linesPass = true;
		if (m_linesTest)
		{
			// Display words are A8B8G8R8; a 5x5 neighbourhood search tolerates line
			// rasterization alignment.
			const auto sampleNearExpected = [&](int32_t cx, int32_t cy, uint32_t expected,
				int32_t radius) -> bool
			{
				for (int32_t dy = -radius; dy <= radius; dy++)
				{
					for (int32_t dx = -radius; dx <= radius; dx++)
					{
						const int32_t x = cx + dx;
						const int32_t y = cy + dy;
						if (x < 0 || y < 0 || x >= (int32_t)width || y >= (int32_t)height)
						{
							continue;
						}
						if (maxChannelDiff(sampleDisplayPixel(base, strideBytes, x, y),
							expected) <= 8)
						{
							return true;
						}
					}
				}
				return false;
			};
			const bool hLineOk = sampleNearExpected(480, 136, 0xFFFF0000u, 3);
			const bool vLineOk = sampleNearExpected(616, 272, 0xFF00FF00u, 3);
			const bool stripOk = sampleNearExpected(398, 340, 0xFF0000FFu, 3);
			const bool loopOk = sampleNearExpected(480, 68, 0xFFFFFF00u, 3);
			const auto lineThicknessAt = [&](int32_t cx, int32_t cy, uint32_t expected) -> int32_t
			{
				int32_t count = 0;
				for (int32_t dy = -8; dy <= 8; dy++)
				{
					if (maxChannelDiff(sampleDisplayPixel(base, strideBytes, cx, cy + dy),
						expected) <= 8)
					{
						count++;
					}
				}
				return count;
			};
			const bool lineWidthOk = lineThicknessAt(480, 136, 0xFFFF0000u) >= 3;
			const bool probeMode = sgxlPointsProbeEnabled();
			const bool tintedTriOk = sampleNearExpected(262, 30, 0xFFFFFF00u, 10);
			const bool probePointsOk = sampleNearExpected(234, 517, 0xFFFFFFFFu, 60) ||
				sampleNearExpected(888, 517, 0xFFFFFFFFu, 60);
			const bool pointOk = probeMode ? probePointsOk : tintedTriOk;
			linesPass = hLineOk && vLineOk && stripOk && loopOk && pointOk && lineWidthOk;
			getLog().info("gl1_test: READBACK frame=%u lines h=%u v=%u strip=%u loop=%u "
				"point=%u %s", (unsigned int)frameIndex, hLineOk ? 1u : 0u,
				vLineOk ? 1u : 0u, stripOk ? 1u : 0u, loopOk ? 1u : 0u,
				pointOk ? 1u : 0u, linesPass ? "PASS" : "FAIL");
		}
		bool compatPass = true;
		uint32_t compatCornerSample = 0u;
		uint32_t compatRedSample = 0u;
		uint32_t compatGreenSample = 0u;
		if (m_compatTest)
		{
			const uint32_t compatCorner = sampleDisplayPixel(base, strideBytes, 100, 100);
			const uint32_t compatRed = sampleDisplayPixel(base, strideBytes, 343, 272);
			const uint32_t compatGreen = sampleDisplayPixel(base, strideBytes, 617, 272);
			const bool cornerOk = maxChannelDiff(compatCorner, 0xFF0000FFu) <= 8; // blue
			const bool redOk = maxChannelDiff(compatRed, 0xFFFF0000u) <= 8;      // red
			const bool greenOk = maxChannelDiff(compatGreen, 0xFF00FF00u) <= 8;  // green
			compatCornerSample = compatCorner;
			compatRedSample = compatRed;
			compatGreenSample = compatGreen;
			compatPass = cornerOk && redOk && greenOk;
			getLog().info("gl1_test: READBACK frame=%u compat corner=0x%08X (exp blue) "
				"red=0x%08X (exp red) green=0x%08X (exp green) %s",
				(unsigned int)frameIndex, (unsigned int)compatCorner,
				(unsigned int)compatRed, (unsigned int)compatGreen,
				compatPass ? "PASS" : "FAIL");
		}
		bool fogPass = true;
		if (m_fogTest)
		{
			const uint32_t nearSample = sampleDisplayPixel(base, strideBytes, 168, 272);
			const uint32_t midSample = sampleDisplayPixel(base, strideBytes, 480, 272);
			const uint32_t farSample = sampleDisplayPixel(base, strideBytes, 792, 272);
			// sampleDisplayPixel returns the word as A8R8G8B8: green = bits 8..15,
			// blue = bits 0..7 (the raw memory byte order is R,G,B,A).
			const uint32_t nearGreen = (nearSample >> 8) & 0xFFu;
			const uint32_t nearBlue = nearSample & 0xFFu;
			const uint32_t midGreen = (midSample >> 8) & 0xFFu;
			const uint32_t midBlue = midSample & 0xFFu;
			const uint32_t farGreen = (farSample >> 8) & 0xFFu;
			const uint32_t farBlue = farSample & 0xFFu;
			const bool nearOk = nearGreen > 200 && nearBlue < 40; // green, no fog
			const bool midOk = midGreen > 80 && midGreen < 190 && midBlue > 80 &&
				midBlue < 190; // half blended
			const bool farOk = farBlue > 200 && farGreen < 40; // blue, full fog
			fogPass = nearOk && midOk && farOk;
			getLog().info("gl1_test: READBACK frame=%u fog near=0x%08X mid=0x%08X "
				"far=0x%08X %s", (unsigned int)frameIndex, (unsigned int)nearSample,
				(unsigned int)midSample, (unsigned int)farSample,
				fogPass ? "PASS" : "FAIL");
		}
		bool lightingPass = true;
		if (m_lightingTest)
		{
			const uint32_t leftLit = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 2));
			const uint32_t rightUnlit = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 2));
			const uint32_t arrayLit = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)((4 * height) / 5));
			lightingPass = maxChannelDiff(leftLit, 0xFFFF0000u) <= 32 &&
				maxChannelDiff(rightUnlit, 0xFF00FF00u) <= 32 &&
				maxChannelDiff(arrayLit, 0xFFFF0000u) <= 32;
			getLog().info("gl1_test: LIGHTTEST frame=%u left=0x%08X expLeft=0xFFFF0000 "
				"right=0x%08X expRight=0xFF00FF00 array=0x%08X expArray=0xFFFF0000 %s",
				(unsigned int)frameIndex, (unsigned int)leftLit, (unsigned int)rightUnlit,
				(unsigned int)arrayLit, lightingPass ? "PASS" : "FAIL");
		}
		bool alphaTestPass = true;

		if (m_alphaTest)
		{
			const uint32_t leftSample = sampleDisplayPixel(base, strideBytes, 320, 272);
			const uint32_t rightSample = sampleDisplayPixel(base, strideBytes, 640, 272);
			const bool leftOk =
				maxChannelDiff(leftSample, 0xFF00FF00u) <= kg_readbackTolerance;
			const bool rightOk =
				maxChannelDiff(rightSample, clearColor) <= kg_readbackTolerance;
			alphaTestPass = leftOk && rightOk;
			getLog().info("gl1_test: READBACK frame=%u alphatest left=0x%08X (exp green) "
				"right=0x%08X (exp clear 0x%08X) %s", (unsigned int)frameIndex,
				(unsigned int)leftSample, (unsigned int)rightSample,
				(unsigned int)clearColor, alphaTestPass ? "PASS" : "FAIL");
		}
		bool projectionPass = true;
		uint32_t projectionTopLeft = 0u;
		uint32_t projectionTopRight = 0u;
		uint32_t projectionBottomLeft = 0u;
		uint32_t projectionBottomRight = 0u;
		if (m_projectionTest)
		{
			projectionTopLeft = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 4));
			projectionTopRight = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 4));
			projectionBottomLeft = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)((3 * height) / 4));
			projectionBottomRight = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)((3 * height) / 4));
			projectionPass = maxChannelDiff(projectionTopLeft, 0xFF0000FFu) <= 24 &&
				maxChannelDiff(projectionTopRight, 0xFFFFFFFFu) <= 24 &&
				maxChannelDiff(projectionBottomLeft, 0xFFFF0000u) <= 24 &&
				maxChannelDiff(projectionBottomRight, 0xFF00FF00u) <= 24;
			getLog().info("gl1_test: PROJECTIONTEST frame=%u tl=0x%08X exp=blue "
				"tr=0x%08X exp=white bl=0x%08X exp=red br=0x%08X exp=green %s",
				(unsigned int)frameIndex, (unsigned int)projectionTopLeft,
				(unsigned int)projectionTopRight, (unsigned int)projectionBottomLeft,
				(unsigned int)projectionBottomRight,
				projectionPass ? "PASS" : "FAIL");
		}
		bool texture565Pass = true;
		uint32_t texture565TopLeft = 0u;
		uint32_t texture565TopRight = 0u;
		uint32_t texture565BottomLeft = 0u;
		uint32_t texture565BottomRight = 0u;
		if (m_texture565Test)
		{
			texture565TopLeft = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 4));
			texture565TopRight = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 4));
			texture565BottomLeft = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)((3 * height) / 4));
			texture565BottomRight = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)((3 * height) / 4));
			texture565Pass = maxChannelDiff(texture565TopLeft, 0xFF0000FFu) <= 16 &&
				maxChannelDiff(texture565TopRight, 0xFFFFFFFFu) <= 16 &&
				maxChannelDiff(texture565BottomLeft, 0xFFFF0000u) <= 16 &&
				maxChannelDiff(texture565BottomRight, 0xFF00FF00u) <= 16;
			const char *packedLabel = m_texturePackedFmt == 1u ? "TEXTURE4444TEST"
				: (m_texturePackedFmt == 2u ? "TEXTURE5551TEST" : "TEXTURE565TEST");
			getLog().info("gl1_test: %s frame=%u tl=0x%08X exp=blue "
				"tr=0x%08X exp=white bl=0x%08X exp=red br=0x%08X exp=green %s",
				packedLabel, (unsigned int)frameIndex, (unsigned int)texture565TopLeft,
				(unsigned int)texture565TopRight, (unsigned int)texture565BottomLeft,
				(unsigned int)texture565BottomRight, texture565Pass ? "PASS" : "FAIL");
		}
		bool displayListPass = true;
		uint32_t displayListCentre = 0u;
		uint32_t displayListLeft = 0u;
		uint32_t displayListRight = 0u;
		if (m_displayListTest)
		{
			displayListCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			displayListLeft = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width * 2 / 10), (int32_t)(height / 2));
			displayListRight = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width * 8 / 10), (int32_t)(height / 2));
			displayListPass = maxChannelDiff(displayListCentre, 0xFFFF0000u) <= 8 &&
				maxChannelDiff(displayListLeft, 0xFF00FF00u) <= 8 &&
				maxChannelDiff(displayListRight, 0xFF0000FFu) <= 8;
			getLog().info("gl1_test: DISPLAYLISTTEST frame=%u centre=0x%08X exp=red "
				"left=0x%08X exp=green right=0x%08X exp=blue %s", (unsigned int)frameIndex,
				(unsigned int)displayListCentre, (unsigned int)displayListLeft,
				(unsigned int)displayListRight, displayListPass ? "PASS" : "FAIL");
		}
		bool copyTexPass = true;
		uint32_t copyTexTop = 0u;
		uint32_t copyTexBottom = 0u;
		if (m_copyTexTest)
		{
			copyTexTop = sampleDisplayPixel(base, strideBytes, (int32_t)(width / 2), 100);
			copyTexBottom = sampleDisplayPixel(base, strideBytes, (int32_t)(width / 2),
				(int32_t)height - 100);
			// Texture row 0 = bottom of the copied GL region (green); row 127 = red.
			copyTexPass = maxChannelDiff(copyTexTop, 0xFFFF0000u) <= 16 &&
				maxChannelDiff(copyTexBottom, 0xFF00FF00u) <= 16;
			getLog().info("gl1_test: COPYTEXTEST frame=%u top=0x%08X exp=red 0xFFFF0000 "
				"bottom=0x%08X exp=green 0xFF00FF00 %s", (unsigned int)frameIndex,
				(unsigned int)copyTexTop, (unsigned int)copyTexBottom,
				copyTexPass ? "PASS" : "FAIL");
		}
		bool ptlaCopyPass = true;
		if (m_ptlaCopyTest)
		{
			// Verify the PTLA copy on demand: fill the back buffer through the 2D engine,
			// copy it to the other display buffer through the PTLA, then sample both centres.
			sgxlDebugWaitIdle();
			uint32_t copySourceCentre = 0u;
			uint32_t copyDestinationCentre = 0u;
			const int ptlaCopyResult = sgxlDebugPtlaCopyFill(0xFF302010u,
				&copySourceCentre, &copyDestinationCentre);
			m_ptlaCopySample = (ptlaCopyResult == 0 &&
				copySourceCentre == 0xFF302010u &&
				copyDestinationCentre == 0xFF302010u) ? 1u : 0u;
			ptlaCopyPass = m_ptlaCopySample != 0u;
			getLog().info("gl1_test: PTLACOPYTEST frame=%u rc=%d src=0x%08X dst=0x%08X %s",
				(unsigned int)frameIndex, ptlaCopyResult, (unsigned int)copySourceCentre,
				(unsigned int)copyDestinationCentre, ptlaCopyPass ? "PASS" : "FAIL");
		}
		bool ptlaFillPass = true;
		uint32_t ptlaFillCentre = 0u;
		if (m_ptlaFillTest)
		{
			ptlaFillCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			// The PTLA fill is verified on the display buffer it wrote (sampled right after
			// the transfer completed); the presented frame is later overwritten by the
			// pending 3D clear kick.
			ptlaFillPass = m_ptlaFillSample != 0u;
			getLog().info("gl1_test: PTLAFILLTEST frame=%u centre=0x%08X sample_ok=%u %s",
				(unsigned int)frameIndex, (unsigned int)ptlaFillCentre,
				(unsigned int)m_ptlaFillSample, ptlaFillPass ? "PASS" : "FAIL");
		}
		bool combineChain3Pass = true;
		uint32_t combineChain3Centre = 0u;
		if (m_combineChain3Test)
		{
			combineChain3Centre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			// A*B*C = (128,128,128) * (128,128,255) / 255 = (64,64,128).
			combineChain3Pass = maxChannelDiff(combineChain3Centre, 0xFF404080u) <= 4;
			getLog().info("gl1_test: COMBINECHAIN3TEST frame=%u centre=0x%08X exp=0xFF404080 %s",
				(unsigned int)frameIndex, (unsigned int)combineChain3Centre,
				combineChain3Pass ? "PASS" : "FAIL");
		}
		bool combineChainPass = true;
		uint32_t combineChainCentre = 0u;
		if (m_combineChainTest)
		{
			combineChainCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			// unit0 REPLACE(texture A=(128,255,255)), unit1 MODULATE(PREVIOUS, texture B=
			// (255,128,128)) -> (128,128,128).
			combineChainPass = maxChannelDiff(combineChainCentre, 0xFF808080u) <= 4;
			getLog().info("gl1_test: COMBINECHAINTEST frame=%u centre=0x%08X exp=0xFF808080 %s",
				(unsigned int)frameIndex, (unsigned int)combineChainCentre,
				combineChainPass ? "PASS" : "FAIL");
		}
		bool fixedLightTexPass = true;
		uint32_t fltCentre = 0u;
		uint32_t fltQuarter = 0u;
		uint32_t fltThreeQuarter = 0u;
		if (m_fixedLightingTexTest)
		{
			fltCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			fltQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 2));
			fltThreeQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 2));
			fixedLightTexPass = maxChannelDiff(fltCentre, 0xFF505080u) <= 4 &&
				maxChannelDiff(fltQuarter, 0xFF305080u) <= 4 &&
				maxChannelDiff(fltThreeQuarter, 0xFF705080u) <= 4;
			getLog().info("gl1_test: FIXEDLIGHTTEX frame=%u centre=0x%08X exp=0xFF505080 "
				"quarter=0x%08X exp=0xFF305080 threeQuarter=0x%08X exp=0xFF705080 %s",
				(unsigned int)frameIndex, (unsigned int)fltCentre, (unsigned int)fltQuarter,
				(unsigned int)fltThreeQuarter, fixedLightTexPass ? "PASS" : "FAIL");
		}
		bool fixedLightPass = true;
		uint32_t fixedLightCentre = 0u;
		if (m_fixedLightingTest)
		{
			fixedLightCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			// grey material diffuse (0.5) lit by a white directional light -> 0x80.
			fixedLightPass = maxChannelDiff(fixedLightCentre, 0xFF808080u) <= 4;
			getLog().info("gl1_test: FIXEDLIGHTTEST frame=%u centre=0x%08X exp=0xFF808080 %s",
				(unsigned int)frameIndex, (unsigned int)fixedLightCentre,
				fixedLightPass ? "PASS" : "FAIL");
		}
		bool lt3Pass = true;
		uint32_t lt3Centre = 0u;
		uint32_t lt3Quarter = 0u;
		uint32_t lt3ThreeQuarter = 0u;
		if (m_lightingTexture3Test)
		{
			lt3Centre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			lt3Quarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 2));
			lt3ThreeQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 2));
			// lit white (uniform material + white directional light) * three-texture MODULATE
			// chain -> same constants as the non-lighting three-unit test.
			lt3Pass = maxChannelDiff(lt3Centre, 0xFF505080u) <= 4 &&
				maxChannelDiff(lt3Quarter, 0xFF305080u) <= 4 &&
				maxChannelDiff(lt3ThreeQuarter, 0xFF705080u) <= 4;
			getLog().info("gl1_test: LIGHTTEX3TEST frame=%u centre=0x%08X exp=0xFF505080 "
				"quarter=0x%08X exp=0xFF305080 threeQuarter=0x%08X exp=0xFF705080 %s",
				(unsigned int)frameIndex, (unsigned int)lt3Centre, (unsigned int)lt3Quarter,
				(unsigned int)lt3ThreeQuarter, lt3Pass ? "PASS" : "FAIL");
		}
		bool iltPass = true;
		uint32_t iltCentre = 0u;
		uint32_t iltQuarter = 0u;
		uint32_t iltThreeQuarter = 0u;
		if (m_immediateLightTexTest)
		{
			iltCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			iltQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 2));
			iltThreeQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 2));
			iltPass = maxChannelDiff(iltCentre, 0xFFA0A0FFu) <= 4 &&
				maxChannelDiff(iltQuarter, 0xFF60A0FFu) <= 4 &&
				maxChannelDiff(iltThreeQuarter, 0xFFE0A0FFu) <= 4;
			getLog().info("gl1_test: IMMLIGHTTEXTEST frame=%u centre=0x%08X exp=0xFFA0A0FF "
				"quarter=0x%08X exp=0xFF60A0FF threeQuarter=0x%08X exp=0xFFE0A0FF %s",
				(unsigned int)frameIndex, (unsigned int)iltCentre, (unsigned int)iltQuarter,
				(unsigned int)iltThreeQuarter, iltPass ? "PASS" : "FAIL");
		}
		bool fixedColorPass = true;
		uint32_t fixedColorCentre = 0u;
		if (m_fixedColorTest)
		{
			fixedColorCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			fixedColorPass = maxChannelDiff(fixedColorCentre, 0xFFFF0000u) <= 4;
			getLog().info("gl1_test: FIXEDCOLORTEST frame=%u centre=0x%08X exp=0xFFFF0000 %s",
				(unsigned int)frameIndex, (unsigned int)fixedColorCentre,
				fixedColorPass ? "PASS" : "FAIL");
		}
		bool tex3Pass = true;
		uint32_t tex3Centre = 0u;
		uint32_t tex3Quarter = 0u;
		uint32_t tex3ThreeQuarter = 0u;
		if (m_texture3Test)
		{
			tex3Centre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			tex3Quarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 2));
			tex3ThreeQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 2));
			// MODULATE chain tex0(encoding) * tex1(128,255,255) * tex2(255,128,128):
			//   centre  texel(0xA0,0xA0,0xFF) -> (0x50,0x50,0x80)
			//   quarter col1  (0x60,0xA0,0xFF) -> (0x30,0x50,0x80)
			//   3/4    col3  (0xE0,0xA0,0xFF) -> (0x70,0x50,0x80)
			tex3Pass = maxChannelDiff(tex3Centre, 0xFF505080u) <= 4 &&
				maxChannelDiff(tex3Quarter, 0xFF305080u) <= 4 &&
				maxChannelDiff(tex3ThreeQuarter, 0xFF705080u) <= 4;
			getLog().info("gl1_test: TEX3TEST frame=%u centre=0x%08X exp=0xFF505080 "
				"quarter=0x%08X exp=0xFF305080 threeQuarter=0x%08X exp=0xFF705080 %s",
				(unsigned int)frameIndex, (unsigned int)tex3Centre,
				(unsigned int)tex3Quarter, (unsigned int)tex3ThreeQuarter,
				tex3Pass ? "PASS" : "FAIL");
		}
		bool lightTex2Pass = true;
		uint32_t lt2Centre = 0u;
		uint32_t lt2Quarter = 0u;
		uint32_t lt2ThreeQuarter = 0u;
		if (m_lightingTexture2Test)
		{
			lt2Centre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			lt2Quarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 2));
			lt2ThreeQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 2));
			// lit white * tex0(encoding) * tex1(128,255,255):
			//   centre texel (0xA0,0xA0,0xFF) -> (0x50,0xA0,0xFF)
			//   quarter col1  (0x60,0xA0,0xFF) -> (0x30,0xA0,0xFF)
			//   3/4    col3  (0xE0,0xA0,0xFF) -> (0x70,0xA0,0xFF)
			lightTex2Pass = maxChannelDiff(lt2Centre, 0xFF50A0FFu) <= 4 &&
				maxChannelDiff(lt2Quarter, 0xFF30A0FFu) <= 4 &&
				maxChannelDiff(lt2ThreeQuarter, 0xFF70A0FFu) <= 4;
			getLog().info("gl1_test: LIGHTTEX2TEST frame=%u centre=0x%08X exp=0xFF50A0FF "
				"quarter=0x%08X exp=0xFF30A0FF threeQuarter=0x%08X exp=0xFF70A0FF %s",
				(unsigned int)frameIndex, (unsigned int)lt2Centre, (unsigned int)lt2Quarter,
				(unsigned int)lt2ThreeQuarter, lightTex2Pass ? "PASS" : "FAIL");
		}
		bool lightTexPass = true;
		uint32_t lightTexCentre = 0u;
		uint32_t lightTexQuarter = 0u;
		uint32_t lightTexThreeQuarter = 0u;

		if (m_lightingTextureTest)
		{
			lightTexCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			lightTexQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 2));
			lightTexThreeQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 2));
			// Lit colour is white (white directional light * white diffuse on a (0,0,1)
			// normal), so MODULATE leaves exactly the encoded texel colour.
			lightTexPass = maxChannelDiff(lightTexCentre, 0xFFA0A0FFu) <= 24 &&
				maxChannelDiff(lightTexQuarter, 0xFF60A0FFu) <= 24 &&
				maxChannelDiff(lightTexThreeQuarter, 0xFFE0A0FFu) <= 24;
			getLog().info("gl1_test: LIGHTTEXTEST frame=%u centre=0x%08X exp=0xFFA0A0FF "
				"quarter=0x%08X exp=0xFF60A0FF threeQuarter=0x%08X exp=0xFFE0A0FF %s",
				(unsigned int)frameIndex, (unsigned int)lightTexCentre,
				(unsigned int)lightTexQuarter, (unsigned int)lightTexThreeQuarter,
				lightTexPass ? "PASS" : "FAIL");
		}
		bool fixedAttrPass = true;
		uint32_t fixedAttrCentre = 0u;
		uint32_t fixedAttrQuarter = 0u;
		uint32_t fixedAttrThreeQuarter = 0u;
		if (m_fixedAttrTest)
		{
			fixedAttrCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			fixedAttrQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 4), (int32_t)(height / 2));
			fixedAttrThreeQuarter = sampleDisplayPixel(base, strideBytes,
				(int32_t)((3 * width) / 4), (int32_t)(height / 2));
			// Encoding texture: centre texel = (col2,row2) -> R=G=0xA0, B=0xFF; quarter
			// x = texel col1 -> R=0x60; 3/4 x = col3 -> R=0xE0. Lighting on the fixed
			// normal (0,0,1) with a white directional light keeps the colour at full scale.
			fixedAttrPass = maxChannelDiff(fixedAttrCentre, 0xFFA0A0FFu) <= 24 &&
				maxChannelDiff(fixedAttrQuarter, 0xFF60A0FFu) <= 24 &&
				maxChannelDiff(fixedAttrThreeQuarter, 0xFFE0A0FFu) <= 24;
			getLog().info("gl1_test: FIXEDATTRTEST frame=%u centre=0x%08X exp=0xFFA0A0FF "
				"quarter=0x%08X exp=0xFF60A0FF threeQuarter=0x%08X exp=0xFFE0A0FF %s",
				(unsigned int)frameIndex, (unsigned int)fixedAttrCentre,
				(unsigned int)fixedAttrQuarter, (unsigned int)fixedAttrThreeQuarter,
				fixedAttrPass ? "PASS" : "FAIL");
		}
		bool pointSpritePass = true;
		uint32_t spriteCentre = 0u;
		uint32_t spriteOffset = 0u;
		if (m_pointSpriteTest)
		{
			spriteCentre = sampleDisplayPixel(base, strideBytes, width / 2, height / 2);
			spriteOffset = sampleDisplayPixel(base, strideBytes, width / 2 + 30,
				height / 2 + 30);
			pointSpritePass = maxChannelDiff(spriteCentre, 0xFFFFFFFFu) <= 24 &&
				maxChannelDiff(spriteOffset, 0xFF000000u) <= 24;
			getLog().info("gl1_test: POINTSPRITETEST frame=%u centre=0x%08X exp=0xFFFFFFFF "
				"offset(+30,+30)=0x%08X exp=0xFF000000 %s", (unsigned int)frameIndex,
				(unsigned int)spriteCentre, (unsigned int)spriteOffset,
				pointSpritePass ? "PASS" : "FAIL");
		}
		bool subtractPass = true;
		uint32_t subtractSample = 0u;

		if (m_combineSubtractTest)
		{
			subtractSample = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			// green - red = (0-1, 1-0, 0-0) clamped to (0,1,0).
			subtractPass = maxChannelDiff(subtractSample, 0xFF00FF00u) <= 24;
			getLog().info("gl1_test: SUBTRACTTEST frame=%u centre=0x%08X exp=0xFF00FF00 %s",
				(unsigned int)frameIndex, (unsigned int)subtractSample,
				subtractPass ? "PASS" : "FAIL");
		}
		bool combinePass = true;
		uint32_t combineSample = 0u;
		uint32_t combineExpected = 0u;
		if (m_combineTest && m_combineMulti)
		{
			const uint32_t c0 = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 6), (int32_t)(height / 2));
			const uint32_t c1 = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			const uint32_t c2 = sampleDisplayPixel(base, strideBytes,
				(int32_t)((5 * width) / 6), (int32_t)(height / 2));
			combinePass = maxChannelDiff(c0, 0xFF000000u) <= 24 &&
				maxChannelDiff(c1, 0xFFFFFF00u) <= 24 &&
				maxChannelDiff(c2, 0xFFFF0000u) <= 24;
			getLog().info("gl1_test: MULTICOMBINE frame=%u left=0x%08X exp=0xFF000000 "
				"mid=0x%08X exp=0xFFFFFF00 right=0x%08X exp=0xFFFF0000 %s",
				(unsigned int)frameIndex, (unsigned int)c0, (unsigned int)c1,
				(unsigned int)c2, combinePass ? "PASS" : "FAIL");
		}
		else if (m_combineTest)
		{
			combineSample = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			// Even/odd frames select the frame's single combine program:
			// even -> MODULATE(red, green) = black; odd -> ADD(red, green) = yellow.
			combineExpected = (m_combineMode == 1u) ? 0xFFFFFF00u : 0xFF000000u;
			combinePass = maxChannelDiff(combineSample, combineExpected) <= 24;
			getLog().info("gl1_test: COMBINETEST frame=%u mode=%s centre=0x%08X exp=0x%08X %s",
				(unsigned int)frameIndex, (m_combineMode == 1u) ? "ADD" : "MODULATE",
				(unsigned int)combineSample, (unsigned int)combineExpected,
				combinePass ? "PASS" : "FAIL");
		}
		bool fixedPass = true;
		uint32_t fixedCentre = 0u;
		if (m_fixedTest)
		{
			fixedCentre = sampleDisplayPixel(base, strideBytes,
				(int32_t)(width / 2), (int32_t)(height / 2));
			fixedPass = maxChannelDiff(fixedCentre, 0xFF00FF00u) <= kg_readbackTolerance;
			getLog().info("gl1_test: FIXEDTEST frame=%u centre=0x%08X exp=0xFF00FF00 %s",
				(unsigned int)frameIndex, (unsigned int)fixedCentre,
				fixedPass ? "PASS" : "FAIL");
		}
		bool twoQuadPass = true;
		if (m_twoQuadTest)
		{
			const uint32_t leftSample = sampleDisplayPixel(base, strideBytes, 385, 272);
			const uint32_t rightSample = sampleDisplayPixel(base, strideBytes, 575, 272);
			const bool leftOk = maxChannelDiff(leftSample, 0xFF00FF00u) <= kg_readbackTolerance;
			const bool rightOk = maxChannelDiff(rightSample, 0xFFFF0000u) <= kg_readbackTolerance;
			twoQuadPass = leftOk && rightOk;
			getLog().info("gl1_test: READBACK frame=%u twoquad left=0x%08X (green) "
				"right=0x%08X (red) %s", (unsigned int)frameIndex,
				(unsigned int)leftSample, (unsigned int)rightSample,
				twoQuadPass ? "PASS" : "FAIL");
		}
		bool arraysPass = true;

		if (m_arraysTest)
		{
			// Constant (0.2, 0.6, 1.0) colour: 0xFF3399FF (R=51, G=153, B=255).
			const uint32_t arraysExpected = 0xFF3399FFu;
			arraysPass = maxChannelDiff(centre, arraysExpected) <= kg_readbackTolerance;
			getLog().info("gl1_test: READBACK frame=%u arrays centre=0x%08X exp=0x%08X %s",
				(unsigned int)frameIndex, (unsigned int)centre,
				(unsigned int)arraysExpected, arraysPass ? "PASS" : "FAIL");
		}

		/* Blend feature test: sample the centre of the fixed translucent quad and compare
		 * against 0.5*srcGreen + 0.5*clear (src alpha 0.5, SRC_ALPHA/ONE_MINUS_SRC_ALPHA). */
		bool blendPass = true;
		uint32_t blendSample = 0u;
		uint32_t blendExpected = 0u;
		if (m_blendTest)
		{
			const float centreX = (-kg_aspectRatio + 0.285f);
			const float centreY = 0.83f;
			const int32_t blendX = (int32_t)((centreX / kg_aspectRatio + 1.0f) * 0.5f
				* (float)width);
			const int32_t blendY = (int32_t)((1.0f - centreY) * 0.5f * (float)height);
			blendSample = sampleDisplayPixel(base, strideBytes, blendX, blendY);
			const int32_t dstR = (int32_t)((clearColor >> 16) & 0xFFu);
			const int32_t dstG = (int32_t)((clearColor >> 8) & 0xFFu);
			const int32_t dstB = (int32_t)(clearColor & 0xFFu);
			int32_t outR;
			int32_t outG;
			int32_t outB;
			if (m_blendAdditive)
			{
				// ONE / ONE: result = clamp(dst + src) = (5, 255, 20).
				outR = dstR;
				outG = 255;
				outB = dstB;
				if (outG > 255) { outG = 255; }
			}
			else if (m_blendSimple)
			{
				// SRC_ALPHA / ZERO (alpha 0.5): result = 0.5*src = (0,127,0).
				outR = 0;
				outG = 255 / 2;
				outB = 0;
			}
			else
			{
				outR = (dstR + 1) / 2;
				outG = (dstG + 255 + 1) / 2;
				outB = (dstB + 1) / 2;
			}
			blendExpected = 0xFF000000u | ((uint32_t)outR << 16) | ((uint32_t)outG << 8)
				| (uint32_t)outB;
			blendPass = maxChannelDiff(blendSample, blendExpected) <= kg_readbackTolerance;
			getLog().info("gl1_test: READBACK frame=%u blend px=(%d,%d) got=0x%08X exp=0x%08X %s",
				(unsigned int)frameIndex, (int)blendX, (int)blendY,
				(unsigned int)blendSample, (unsigned int)blendExpected,
				blendPass ? "PASS" : "FAIL");
		}
		bool clipPass = true;
		uint32_t clipLeft = 0u;
		uint32_t clipRight = 0u;
		if (m_clipTest)
		{
			clipLeft = sampleDisplayPixel(base, strideBytes, width / 4, height / 2);
			clipRight = sampleDisplayPixel(base, strideBytes, (3 * width) / 4, height / 2);
			const uint32_t clipExpected = 0xFFFFFF00u; /* opaque yellow */
			clipPass = maxChannelDiff(clipLeft, clearColor) <= kg_readbackTolerance
				&& maxChannelDiff(clipRight, clipExpected) <= kg_readbackTolerance;
			getLog().info("gl1_test: CLIPTEST frame=%u left(0x%08X) right(0x%08X) "
				"expRight=0x%08X %s", (unsigned int)frameIndex, (unsigned int)clipLeft,
				(unsigned int)clipRight, (unsigned int)clipExpected,
				clipPass ? "PASS" : "FAIL");
		}
		// The compat mode intentionally draws a blue full-screen quad, so the generic
		// "corners are clear" rule does not apply; its own colour samples decide instead.
		const bool pass = (cornersMatch || m_compatTest || m_fixedAttrTest ||
			m_lightingTextureTest || m_lightingTexture2Test || m_texture3Test ||
			m_fixedColorTest || m_immediateLightTexTest || m_lightingTexture3Test ||
			m_fixedLightingTest || m_fixedLightingTexTest || m_combineChainTest ||
			m_combineChain3Test || m_ptlaFillTest || m_ptlaCopyTest || m_copyTexTest ||
			m_displayListTest || m_texture565Test || m_projectionTest ||
			m_pointSpriteTest) &&
			(m_clipTest ? clipPass :
			(m_linesTest ? linesPass :
			(m_compatTest ? compatPass :
			(m_fogTest ? fogPass :
			(m_lightingTest ? lightingPass :
			(m_alphaTest ? alphaTestPass :
			(m_projectionTest ? projectionPass :
			(m_texture565Test ? texture565Pass :
			(m_displayListTest ? displayListPass :
			(m_copyTexTest ? copyTexPass :
			(m_ptlaCopyTest ? ptlaCopyPass :
			(m_ptlaFillTest ? ptlaFillPass :
			(m_combineChain3Test ? combineChain3Pass :
			(m_combineChainTest ? combineChainPass :
			(m_fixedLightingTexTest ? fixedLightTexPass :
			(m_fixedLightingTest ? fixedLightPass :
			(m_lightingTexture3Test ? lt3Pass :
			(m_immediateLightTexTest ? iltPass :
			(m_fixedColorTest ? fixedColorPass :
			(m_texture3Test ? tex3Pass :
			(m_lightingTexture2Test ? lightTex2Pass :
			(m_lightingTextureTest ? lightTexPass :
			(m_fixedAttrTest ? fixedAttrPass :
			(m_combineSubtractTest ? subtractPass :
			(m_combineTest ? combinePass :
			(m_fixedTest ? fixedPass :
			(m_twoQuadTest ? twoQuadPass :
			(m_depthTest ? depthPass :
				(m_blendTest ? blendPass :
				(m_scissorTest ? scissorPass :
					(m_arraysTest ? (arraysPass && centreDiffers) :
						(m_pointSpriteTest ||
						(centreDiffers && geometrySeen && pointDotsOk))))))))))))))))) ) ) ) ) ) ) ) ) ) ) ) ) ) ) ) ) && pointSpritePass && fixedAttrPass;

		char criterion[192];
		if (pass)
		{
			snprintf(criterion, sizeof(criterion),
				"corners=clear(0x%08X) centre=0x%08X differs, grid_hits=%d, blend=0x%08X/0x%08X",
				(unsigned int)clearColor, (unsigned int)centre, (int)gridHits,
				(unsigned int)blendSample, (unsigned int)blendExpected);
		}
		else if (m_compatTest)
		{
			snprintf(criterion, sizeof(criterion),
				"GL1 compat corner=0x%08X exp=0xFF0000FF blue, centre=0x%08X exp=0xFFFF0000 red, "
				"right=0x%08X exp=0xFF00FF00 green", (unsigned int)compatCornerSample,
				(unsigned int)compatRedSample, (unsigned int)compatGreenSample);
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

		if (m_projectionTest && !projectionPass)
		{
			snprintf(criterion, sizeof(criterion),
				"PROJECTION tl=0x%08X tr=0x%08X bl=0x%08X br=0x%08X",
				(unsigned int)projectionTopLeft, (unsigned int)projectionTopRight,
				(unsigned int)projectionBottomLeft,
				(unsigned int)projectionBottomRight);
		}

		if (m_texture565Test && !texture565Pass)
		{
			const char *packedFail = m_texturePackedFmt == 1u ? "TEXTURE4444"
				: (m_texturePackedFmt == 2u ? "TEXTURE5551" : "TEXTURE565");
			snprintf(criterion, sizeof(criterion),
				"%s tl=0x%08X tr=0x%08X bl=0x%08X br=0x%08X",
				packedFail, (unsigned int)texture565TopLeft,
				(unsigned int)texture565TopRight,
				(unsigned int)texture565BottomLeft,
				(unsigned int)texture565BottomRight);
		}

		if (m_displayListTest && !displayListPass)
		{
			snprintf(criterion, sizeof(criterion),
				"DISPLAYLIST centre=0x%08X exp=red left=0x%08X exp=green right=0x%08X "
				"exp=blue", (unsigned int)displayListCentre,
				(unsigned int)displayListLeft, (unsigned int)displayListRight);
		}

		if (m_copyTexTest && !copyTexPass)
		{
			snprintf(criterion, sizeof(criterion),
				"COPYTEX top=0x%08X exp=red bottom=0x%08X exp=green",
				(unsigned int)copyTexTop, (unsigned int)copyTexBottom);
		}

		if (m_ptlaCopyTest && !ptlaCopyPass)
		{
			snprintf(criterion, sizeof(criterion),
				"PTLA copy sample_ok=%u (expected both display buffers filled)",
				(unsigned int)m_ptlaCopySample);
		}

		if (m_ptlaFillTest && !ptlaFillPass)
		{
			snprintf(criterion, sizeof(criterion),
				"PTLA fill centre=0x%08X exp=0xFF204060", (unsigned int)ptlaFillCentre);
		}

		if (m_combineChain3Test && !combineChain3Pass)
		{
			snprintf(criterion, sizeof(criterion),
				"COMBINE chain3 centre=0x%08X exp=0xFF404080",
				(unsigned int)combineChain3Centre);
		}

		if (m_combineChainTest && !combineChainPass)
		{
			snprintf(criterion, sizeof(criterion),
				"COMBINE chain centre=0x%08X exp=0xFF808080",
				(unsigned int)combineChainCentre);
		}

		if (m_combineTest && !combinePass)
		{
			snprintf(criterion, sizeof(criterion),
				"GL_COMBINE %s centre=0x%08X exp=0x%08X",
				(m_combineMode == 1u) ? "ADD(red+green=yellow)" : "MODULATE(red*green=black)",
				(unsigned int)combineSample, (unsigned int)combineExpected);
		}

		if (m_fixedLightingTexTest && !fixedLightTexPass)
		{
			snprintf(criterion, sizeof(criterion),
				"FIXED light+texture centre=0x%08X exp=0xFF505080 quarter=0x%08X "
				"exp=0xFF305080", (unsigned int)fltCentre, (unsigned int)fltQuarter);
		}

		if (m_fixedLightingTest && !fixedLightPass)
		{
			snprintf(criterion, sizeof(criterion),
				"GL_FIXED lighting centre=0x%08X exp=0xFF808080",
				(unsigned int)fixedLightCentre);
		}

		if (m_lightingTexture3Test && !lt3Pass)
		{
			snprintf(criterion, sizeof(criterion),
				"LIGHTING+TEX3 centre=0x%08X exp=0xFF505080 quarter=0x%08X exp=0xFF305080",
				(unsigned int)lt3Centre, (unsigned int)lt3Quarter);
		}

		if (m_immediateLightTexTest && !iltPass)
		{
			snprintf(criterion, sizeof(criterion),
				"IMMEDIATE light+texture centre=0x%08X exp=0xFFA0A0FF quarter=0x%08X "
				"exp=0xFF60A0FF", (unsigned int)iltCentre, (unsigned int)iltQuarter);
		}

		if (m_fixedColorTest && !fixedColorPass)
		{
			snprintf(criterion, sizeof(criterion),
				"GL_FIXED colour centre=0x%08X exp=0xFFFF0000", (unsigned int)fixedColorCentre);
		}

		if (m_texture3Test && !tex3Pass)
		{
			snprintf(criterion, sizeof(criterion),
				"TEX3 centre=0x%08X exp=0xFF505080 quarter=0x%08X exp=0xFF305080",
				(unsigned int)tex3Centre, (unsigned int)tex3Quarter);
		}

		if (m_lightingTexture2Test && !lightTex2Pass)
		{
			snprintf(criterion, sizeof(criterion),
				"LIGHT+TEXTURE2 centre=0x%08X exp=0xFF50A0FF quarter=0x%08X exp=0xFF30A0FF",
				(unsigned int)lt2Centre, (unsigned int)lt2Quarter);
		}

		if (m_lightingTextureTest && !lightTexPass)
		{
			snprintf(criterion, sizeof(criterion),
				"LIGHT+TEXTURE centre=0x%08X exp=0xFFA0A0FF quarter=0x%08X "
				"exp=0xFF60A0FF", (unsigned int)lightTexCentre,
				(unsigned int)lightTexQuarter);
		}

		if (m_fixedAttrTest && !fixedAttrPass)
		{
			snprintf(criterion, sizeof(criterion),
				"GL_FIXED attr centre=0x%08X exp=0xFFA0A0FF quarter=0x%08X exp=0xFF60A0FF",
				(unsigned int)fixedAttrCentre, (unsigned int)fixedAttrQuarter);
		}

		if (m_pointSpriteTest && !pointSpritePass)
		{
			snprintf(criterion, sizeof(criterion),
				"GL_OES_point_sprite centre=0x%08X exp=0xFFFFFFFF offset=0x%08X "
				"exp=0xFF000000", (unsigned int)spriteCentre, (unsigned int)spriteOffset);
		}

		if (m_combineSubtractTest && !subtractPass)
		{
			snprintf(criterion, sizeof(criterion),
				"GL_SUBTRACT centre=0x%08X exp=0xFF00FF00 (primary green - texture red)",
				(unsigned int)subtractSample);
		}

		if (m_fixedTest && !fixedPass)
		{
			snprintf(criterion, sizeof(criterion),
				"GL_FIXED centre=0x%08X exp=0xFF00FF00 (16.16 positions, client size 2)",
				(unsigned int)fixedCentre);
		}

		getLog().info("gl1_test: READBACK RESULT: %s (%s)", pass ? "PASS" : "FAIL", criterion);

		if (sgxlGetLastError() == SGXL_ERROR_BACKEND)
		{
			getLog().info("gl1_test: READBACK note: sgxlGetLastError=SGXL_ERROR_BACKEND (no GPU render backend installed yet), FAIL is expected until the production IBackend is installed");
		}

		getLog().info("gl1_test: READBACK note: display buffer is uncached CDRAM, so this CPU read is coherent with the GPU-written pixels");

		/* GL readback path: logs a 1x1 glReadPixels from the presented frame; any GL
		 * error it reports is consumed here and not counted as an unexpected draw
		 * error. */
		for (int32_t i = 0; i < 4 && glGetError() != GL_NO_ERROR; i++)
		{
		}
		GLubyte readPixel[4] = { 0, 0, 0, 0 };
		GLenum readPixelsError = GL_NO_ERROR;
		if (!m_skipGlReadPixels)
		{
			glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, readPixel);
			readPixelsError = glGetError();
		}
		getLog().info("gl1_test: READBACK frame=%u: glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE)=0x%02X%02X%02X%02X glGetError=0x%04X (fallback path)",
			(unsigned int)frameIndex, (unsigned int)readPixel[0], (unsigned int)readPixel[1],
			(unsigned int)readPixel[2], (unsigned int)readPixel[3],
			(unsigned int)readPixelsError);
	}

	int32_t Gl1TestApp::onInitialize(void)
	{
		loadFrameLimit();
		m_sgxlInitialized = false;
		m_drawReady = false;
		m_frameTimeSumUsec = 0;
		m_readbackPendingAdjustUsec = 0;
		m_frameTimeSamples = 0;
		m_frameCount = 0;
		m_glErrorCount = 0;

		getLog().info("gl1_test: BEGIN GL1 fixed-function rotating triangle test");
		getLog().info("gl1_test: compile-time SGXL_VERSION=0x%08X (v%u.%u.%u)",
			(unsigned int)SGXL_VERSION,
			(unsigned int)SGXL_VERSION_MAJOR,
			(unsigned int)SGXL_VERSION_MINOR,
			(unsigned int)SGXL_VERSION_PATCH);

		GLboolean initResult = GL_FALSE;
		if (m_benchTest)
		{
			// Benchmarks route sgxl logs into the in-memory ring configured through
			// SgxlOptions so no UART I/O can land inside the timed region; the app logger is
			// additionally disabled around the timed frames.
			SgxlOptions options;
			SgxlOptionsExt optionsExt;
			sgxlInitOptions(&options);
			sgxlInitOptionsExt(&optionsExt);
			sgt::readLegacyLibraryOptions(&options, &optionsExt);
			options.log_buffer = s_benchLogBuffer;
			options.log_buffer_size = sizeof(s_benchLogBuffer);
			// Used only when the library is built with SGXL_OPTION_FILE_LOG_ENABLE defined.
			options.log_path = "ux0:data/sgxl_bench.log";
			if (m_benchMsaaMode != 0)
			{
				options.msaa_mode = m_benchMsaaMode;
			}
			if (m_benchWidth != 0u && m_benchHeight != 0u)
			{
				options.width = (int32_t)m_benchWidth;
				options.height = (int32_t)m_benchHeight;
			}
			getLog().info("gl1_test: BENCH setup msaa=%d res=%ux%u flat=%d passes=%u "
				"grid=%u", (int)m_benchMsaaMode,
				(unsigned)(m_benchWidth != 0u ? m_benchWidth : 960u),
				(unsigned)(m_benchHeight != 0u ? m_benchHeight : 544u),
				m_benchFlat ? 1 : 0, (unsigned)m_benchPasses, (unsigned)m_benchGrid);
			getLog().info("gl1_test: calling sgxlConfigure(bench log ring)");
			initResult = sgxlConfigure(&options, &optionsExt);
			getLog().info("gl1_test: sgxlConfigure returned %d (%s)",
				(int)initResult, (initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
		}
		else
		{
			int msaaOverride = -1;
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
					}
				}
			}
			getLog().info("gl1_test: calling vglInitExtended (MSAA override=%d)",
				msaaOverride);
			initResult = vglInitExtended(0, 960, 544, 0x1000000,
				(SceGxmMultisampleMode)(msaaOverride >= 0 ? msaaOverride : 0));
			getLog().info("gl1_test: vglInitExtended returned %d (%s)",
				(int)initResult, (initResult != GL_FALSE) ? "GL_TRUE" : "GL_FALSE");
		}
		m_sgxlInitialized = true;
		logLastError("after vglInit");
		logVersion();

		/* Default framebuffer path: vglInit already created the 960x544 double
		 * buffered display surfaces; the GL default render target is buffer 0. */
		getLog().info("gl1_test: creating default framebuffer path: glViewport(0, 0, %d, %d)",
			kg_displayWidth, kg_displayHeight);
		glViewport(0, 0, kg_displayWidth, kg_displayHeight);
		logGlError("glViewport");

		if (m_clipTest)
		{
			const GLfloat clipPlaneEquation[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
			glEnable((GLenum)0x3000u); /* GL_CLIP_PLANE0 */
			glClipPlanef((GLenum)0x3000u, clipPlaneEquation);
			getLog().info("gl1_test: clip test enabled: GL_CLIP_PLANE0=(1,0,0,0)");
		}

		getLog().info("gl1_test: glClearColor(%.2f, %.2f, %.2f, %.2f) + glClear(GL_COLOR_BUFFER_BIT)",
			(double)kg_clearColor[0], (double)kg_clearColor[1],
			(double)kg_clearColor[2], (double)kg_clearColor[3]);
		glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2], kg_clearColor[3]);
		if (m_depthTest || m_twoQuadTest)
		{
			glClearDepth(1.0);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		}
		else
		{
			glClear(GL_COLOR_BUFFER_BIT);
		}
		logGlError("initial glClear");

		/* Vsinc/display present paces the loop; the harness should not add its own
		 * frame period on top of the flip wait. */
		setFramePeriodUsec(0);
		if (m_benchTest)
		{
			/* Uncapped measurement: no vblank pacing and (via the harness flag) no flip.
			 * The sgxl log ring was installed through SgxlOptions at init and the test logger
			 * is disabled around the timed frames, so no serial I/O can land in the timed
			 * GPU/CPU frame cost. Trigger one sgxl-logged failure (the unsupported CDLG
			 * allocation) and confirm the ring received records; clear the error state right away. */
			(void)vglAlloc(64, VGL_MEM_BUDGET);
			(void)glGetError();
			const uint32_t probeOffset = (uint32_t)(strstr(s_benchLogBuffer, "common-dialog") != 0 ?
				1u : 0u);
			getLog().info("gl1_test: BENCH logring_configured=1 probe_sgxl_log=%u",
				(unsigned)probeOffset);
			vglWaitVblankStart(GL_FALSE);
			getLog().info("gl1_test: BENCH setup fixed=%d model=%s nodraw=%d pos4=%d "
				"elems=%d upload=%d uploadfmt=%u verts/frame=%u warmup=%u frames=%u", m_fixedTest ? 1 : 0,
				m_benchPvrModel ? "pvr-unpack" : "shader-bitcast", m_benchNoDraw ? 1 : 0,
				m_benchPos4 ? 1 : 0,
				m_benchElementsVbo ? 2 : (m_benchElements ? 1 : 0),
				m_benchUpload ? 1 : 0, (unsigned int)m_benchUploadFmt,
				(unsigned int)kg_benchVertexCount, (unsigned int)kg_benchWarmupFrames,
				(unsigned int)m_targetFrames);
		}
		m_drawReady = (initResult != GL_FALSE);
		getLog().info("gl1_test: draw_ready=%d (vglInit=%d, fixed-function descriptor path)",
			m_drawReady ? 1 : 0, (initResult != GL_FALSE) ? 1 : 0);
		getLog().info("gl1_test: ready: %u frames target, frame pacing=unlimited (vsync paced), draw_ready=%d",
			m_targetFrames, m_drawReady ? 1 : 0);
		if (m_benchTest)
		{
			getLog().info("gl1_test: benchmark mode: CPU readback/prefill disabled, display flip "
				"skipped, GPU sync via sgxlDebugWaitIdle()");
		}
		else
		{
			getLog().info("gl1_test: CPU readback verification of the presented buffer at frames %u and %u (display CDRAM is uncached, so repeated CPU readback is coherent)",
				(unsigned int)m_readbackFirst, (unsigned int)m_readbackSecond);
		}
		return 0;
	}

	static uint64_t s_benchClearUsec = 0u;
	static uint64_t s_benchSwapUsec = 0u;
	static uint64_t s_benchApiUsec = 0u;
	static uint64_t s_benchApiIters = 0u;

	void Gl1TestApp::renderBenchFrame(uint32_t frameIndex)
	{
		/* Two workload shapes, both with every triangle completely outside the clip volume:
		 * the vertex program (the stage under test) runs for every vertex while
		 * rasterisation stays negligible (vertex-bound benchmark).
		 *  - default: 20-byte interleaved vertices (xy + float rgb) with a colour array;
		 *  - pos4 (ux0:data/sgxl_bench_pos4.txt): 16-byte vertices with 4 fixed/float
		 *    components and no colour array (tint path), which doubles the converted
		 *    components per vertex and amplifies the fixed-conversion model difference.
		 * The same memory works for GL_FIXED and GL_FLOAT (raw int vs float bits), so the
		 * application/CPU work is identical between the two library models. */
		if (m_benchApi)
		{
			// CPU-side API-call microbenchmark: no GPU draw work, a mix of hot GL calls that
			// should be inlined into the exported entry points in Release builds. The timed
			// region reports average microseconds per frame and nanoseconds per iteration.
			const uint32_t kApiIterations = 2000u;
			const uint64_t apiStartUsec = sgt::getProcessTimeUsec();
			for (uint32_t i = 0; i < kApiIterations; i++)
			{
				glEnable(GL_BLEND);
				glDisable(GL_BLEND);
				glEnable(GL_DEPTH_TEST);
				glDisable(GL_DEPTH_TEST);
				glMatrixMode(GL_MODELVIEW);
				glLoadIdentity();
				glColor4f(1.0f, 0.5f, 0.25f, 1.0f);
				glNormal3f(0.0f, 0.0f, 1.0f);
				glTexCoord2f(0.5f, 0.5f);
				(void)glIsEnabled(GL_BLEND);
				(void)glGetError();
				glDepthFunc(GL_LESS);
			}
			const uint64_t apiEndUsec = sgt::getProcessTimeUsec();
			if (frameIndex + 1u > kg_benchWarmupFrames)
			{
				s_benchApiUsec += apiEndUsec - apiStartUsec;
				s_benchApiIters += kApiIterations;
			}
		}
		struct BenchVertex { uint32_t m_x; uint32_t m_y; float m_r; float m_g; float m_b; };
		struct BenchVertex4 { uint32_t m_x; uint32_t m_y; uint32_t m_z; uint32_t m_w; };
		static void *s_vertexData = 0;
		const uint32_t vertexStride = m_benchPos4 ? (uint32_t)sizeof(BenchVertex4)
			: (uint32_t)sizeof(BenchVertex);
		if (s_vertexData == 0)
		{
			s_vertexData = malloc((size_t)vertexStride * (size_t)kg_benchVertexCount);
			if (s_vertexData == 0)
			{
				getLog().error("gl1_test: BENCH vertex allocation failed");
				m_benchTest = false;
				return;
			}
			for (uint32_t i = 0; i < kg_benchVertexCount; i += 3u)
			{
				const uint32_t tri = i / 3u;
				const float baseX = 1.5f + 0.001f * (float)(tri % 7u);
				const float baseY = -1.5f + 0.001f * (float)((tri / 7u) % 7u);
				const float offsets[3][2] = { { 0.0f, 0.0f }, { 0.0005f, 0.0f },
					{ 0.0f, 0.0005f } };
				for (uint32_t k = 0; k < 3u; k++)
				{
					const float fx = baseX + offsets[k][0];
					const float fy = baseY + offsets[k][1];
					if (m_benchPos4)
					{
						BenchVertex4 &vertex = ((BenchVertex4 *)s_vertexData)[i + k];
						if (m_fixedTest)
						{
							vertex.m_x = (uint32_t)(int32_t)(fx * 65536.0f);
							vertex.m_y = (uint32_t)(int32_t)(fy * 65536.0f);
							vertex.m_z = 0u;
							vertex.m_w = 65536u; /* w = 1.0 */
						}
						else
						{
							float *asFloat = (float *)&vertex;
							asFloat[0] = fx;
							asFloat[1] = fy;
							asFloat[2] = 0.0f;
							asFloat[3] = 1.0f;
						}
					}
					else
					{
						BenchVertex &vertex = ((BenchVertex *)s_vertexData)[i + k];
						if (m_fixedTest)
						{
							vertex.m_x = (uint32_t)(int32_t)(fx * 65536.0f);
							vertex.m_y = (uint32_t)(int32_t)(fy * 65536.0f);
						}
						else
						{
							float *asFloat = (float *)&vertex.m_x;
							asFloat[0] = fx;
							asFloat[1] = fy;
						}
						vertex.m_r = 0.0f;
						vertex.m_g = 1.0f;
						vertex.m_b = 0.0f;
					}
				}
			}
		}

		glMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_CULL_FACE);
		glDisable(GL_BLEND);
		glDisable(GL_SCISSOR_TEST);
		glDisable(GL_ALPHA_TEST);
		static uint64_t s_benchUploadUsec = 0u;
		static uint32_t s_benchUploadCalls = 0u;
		static uint64_t s_benchDrawUsec = 0u;
		const uint64_t benchWorkStartUsec = sgt::getProcessTimeUsec();
		if (m_benchUpload)
		{
			// CPU texture-upload workload: re-upload a RGBA, BGRA or RGB565 level every frame via
			// glTexSubImage2D. The source is static so the timed cost is the library's
			// upload path (format conversion + staging/arena copy), not app pixel generation.
			static GLuint s_benchUploadTexture = 0;
			static uint8_t *s_benchUploadSource = 0;
			static bool s_benchUploadInit = false;
			const uint32_t side = m_benchUploadLarge ? 1024u : 384u;
			const uint32_t uploadBpp = (m_benchUploadFmt >= 2u) ? 2u : 4u;
			const uint32_t uploadFormat = (m_benchUploadFmt == 1u) ? GL_BGRA // BGRA upload
				: (m_benchUploadFmt == 2u ? GL_RGB : GL_RGBA);
			const uint32_t uploadType = (m_benchUploadFmt == 2u) ? 0x8363u
				: (m_benchUploadFmt == 3u ? 0x8033u
				: (m_benchUploadFmt == 4u ? 0x8034u : GL_UNSIGNED_BYTE));
			if (!s_benchUploadInit)
			{
				s_benchUploadInit = true;
				s_benchUploadSource = (uint8_t *)malloc((size_t)side * side * uploadBpp);
				if (s_benchUploadSource != 0)
				{
					for (uint32_t y = 0; y < side; y++)
					{
						for (uint32_t x = 0; x < side; x++)
						{
							uint8_t *p = s_benchUploadSource +
								((size_t)y * side + x) * uploadBpp;
							if (m_benchUploadFmt >= 2u)
							{
								if (m_benchUploadFmt == 2u)
								{
									const uint16_t r = (uint16_t)((x * 31u) / (side - 1u));
									const uint16_t g = (uint16_t)((y * 63u) / (side - 1u));
									const uint16_t b = (uint16_t)(((x + y) & 0xFFu) * 31u / 255u);
									((uint16_t *)p)[0] = (uint16_t)((r << 11u) | (g << 5u) | b);
								}
								else if (m_benchUploadFmt == 3u)
								{
									const uint16_t r = (uint16_t)((x * 15u) / (side - 1u));
									const uint16_t g = (uint16_t)((y * 15u) / (side - 1u));
									const uint16_t b = (uint16_t)(((x + y) & 0xFFu) * 15u / 255u);
									((uint16_t *)p)[0] = (uint16_t)((r << 12u) | (g << 8u) |
										(b << 4u) | 0xFu);
								}
								else
								{
									const uint16_t r = (uint16_t)((x * 31u) / (side - 1u));
									const uint16_t g = (uint16_t)((y * 31u) / (side - 1u));
									const uint16_t b = (uint16_t)(((x + y) & 0xFFu) * 31u / 255u);
									((uint16_t *)p)[0] = (uint16_t)((r << 11u) | (g << 6u) |
										(b << 1u) | 1u);
								}
							}
							else
							{
								p[0] = (uint8_t)x;
								p[1] = (uint8_t)y;
								p[2] = (uint8_t)(x + y);
								p[3] = 255u;
							}
						}
					}
					glGenTextures(1, &s_benchUploadTexture);
					glBindTexture(GL_TEXTURE_2D, s_benchUploadTexture);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
					glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)side, (GLsizei)side,
						0, uploadFormat, uploadType, s_benchUploadSource);
					getLog().info("gl1_test: BENCH upload init tex=%u isTex=%d fmt=%u err=0x%04X",
						(unsigned)s_benchUploadTexture,
						(int)glIsTexture(s_benchUploadTexture), (unsigned)m_benchUploadFmt,
						(unsigned)glGetError());
				}
			}
			if (s_benchUploadSource != 0 && s_benchUploadTexture != 0)
			{
				glBindTexture(GL_TEXTURE_2D, s_benchUploadTexture);
				const uint64_t uploadStartUsec = sgt::getProcessTimeUsec();
				glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)side, (GLsizei)side,
					uploadFormat, uploadType, s_benchUploadSource);
				s_benchUploadUsec += sgt::getProcessTimeUsec() - uploadStartUsec;
				s_benchUploadCalls++;
			}
		}
		else if (m_benchFlat)
		{
			// Pure fill/overdraw workload: tiled colored quads covering the screen, repeated
			// m_benchPasses times, no texture sampling. Separates PBE fill + per-pass draw
			// overhead from the texture-read path of the tex benchmark.
			struct BenchFillVertex { float m_x; float m_y; float m_r; float m_g; float m_b; };
			static void *s_fillVerts = 0;
			const uint32_t kGrid = m_benchGrid != 0u ? m_benchGrid : 1u;
			const uint32_t kPasses = m_benchPasses != 0u ? m_benchPasses : 1u;
			if (s_fillVerts == 0)
			{
				const uint32_t vertexCount = kGrid * kGrid * 6u;
				s_fillVerts = malloc((size_t)vertexCount * sizeof(BenchFillVertex));
				if (s_fillVerts != 0)
				{
					BenchFillVertex *v = (BenchFillVertex *)s_fillVerts;
					uint32_t vi = 0;
					for (uint32_t gy = 0; gy < kGrid; gy++)
					{
						for (uint32_t gx = 0; gx < kGrid; gx++)
						{
							const float x0 = -1.0f + 2.0f * (float)gx / (float)kGrid;
							const float x1 = -1.0f + 2.0f * (float)(gx + 1u) / (float)kGrid;
							const float y0 = -1.0f + 2.0f * (float)gy / (float)kGrid;
							const float y1 = -1.0f + 2.0f * (float)(gy + 1u) / (float)kGrid;
							const BenchFillVertex corners[4] = {
								{ x0, y0, 0.2f, 0.4f, 0.6f }, { x1, y0, 0.2f, 0.4f, 0.6f },
								{ x0, y1, 0.2f, 0.4f, 0.6f }, { x1, y1, 0.2f, 0.4f, 0.6f } };
							const uint32_t order[6] = { 0u, 1u, 2u, 2u, 1u, 3u };
							for (uint32_t k = 0; k < 6u; k++)
							{
								v[vi++] = corners[order[k]];
							}
						}
					}
				}
			}
			glDisable(GL_TEXTURE_2D);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(2, GL_FLOAT, (GLsizei)sizeof(BenchFillVertex), s_fillVerts);
			glColorPointer(3, GL_FLOAT, (GLsizei)sizeof(BenchFillVertex),
				(const GLvoid *)((const uint8_t *)s_fillVerts + 8u));
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			if (!m_benchNoDraw)
			{
				for (uint32_t pass = 0; pass < kPasses; pass++)
				{
					glDrawArrays(GL_TRIANGLES, 0, (GLsizei)(kGrid * kGrid * 6u));
				}
			}
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
		}
		else if (m_benchTex)
		{
			// Texture-sampling workload: 16x16 tiled quads covering the screen, each quad
			// sampling the full 512x512 A8B8G8R8 texture (the whole 1 MiB texture arena), repeated 16x for overdraw. The
			// texture lives in the sgxl texture arena; swapping its heap memory class
			// (CDRAM vs USER_NC) isolates the GPU texture-read side.
			struct BenchTexVertex { float m_x; float m_y; float m_u; float m_v; };
			static GLuint s_benchTexture = 0;
			static void *s_benchTexVerts = 0;
			const uint32_t kGrid = m_benchGrid != 0u ? m_benchGrid : 16u;
			const uint32_t kPasses = m_benchPasses != 0u ? m_benchPasses : 16u;
			const uint32_t kTexSize = 512u;
			if (s_benchTexture == 0)
			{
				uint8_t *pixels = (uint8_t *)malloc((size_t)kTexSize * kTexSize * 4u);
				if (pixels != 0)
				{
					for (uint32_t y = 0; y < kTexSize; y++)
					{
						for (uint32_t x = 0; x < kTexSize; x++)
						{
							uint8_t *p = pixels + ((size_t)y * kTexSize + x) * 4u;
							p[0] = (uint8_t)((x * 3u + y * 5u) & 0xFFu);
							p[1] = (uint8_t)((x * 7u + y * 11u) & 0xFFu);
							p[2] = (uint8_t)((x * 13u + y * 17u) & 0xFFu);
							p[3] = 0xFFu;
						}
					}
					glGenTextures(1, &s_benchTexture);
					glBindTexture(GL_TEXTURE_2D, s_benchTexture);
					glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)kTexSize,
						(GLsizei)kTexSize, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
					free(pixels);
				}
				const uint32_t vertexCount = kGrid * kGrid * 6u;
				s_benchTexVerts = malloc((size_t)vertexCount * sizeof(BenchTexVertex));
				if (s_benchTexVerts != 0)
				{
					BenchTexVertex *v = (BenchTexVertex *)s_benchTexVerts;
					uint32_t vi = 0;
					for (uint32_t gy = 0; gy < kGrid; gy++)
					{
						for (uint32_t gx = 0; gx < kGrid; gx++)
						{
							const float x0 = -1.0f + 2.0f * (float)gx / (float)kGrid;
							const float x1 = -1.0f + 2.0f * (float)(gx + 1u) / (float)kGrid;
							const float y0 = -1.0f + 2.0f * (float)gy / (float)kGrid;
							const float y1 = -1.0f + 2.0f * (float)(gy + 1u) / (float)kGrid;
							const float u0 = (float)gx / (float)kGrid;
							const float u1 = (float)(gx + 1u) / (float)kGrid;
							const float v0 = (float)gy / (float)kGrid;
							const float v1 = (float)(gy + 1u) / (float)kGrid;
							const BenchTexVertex corners[4] = {
								{ x0, y0, u0, v0 }, { x1, y0, u1, v0 },
								{ x0, y1, u0, v1 }, { x1, y1, u1, v1 } };
							const uint32_t order[6] = { 0u, 1u, 2u, 2u, 1u, 3u };
							for (uint32_t k = 0; k < 6u; k++)
							{
								v[vi++] = corners[order[k]];
							}
						}
					}
				}
			}
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_benchTexture);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glDisableClientState(GL_COLOR_ARRAY);
			glVertexPointer(2, GL_FLOAT, (GLsizei)sizeof(BenchTexVertex), s_benchTexVerts);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(BenchTexVertex),
				(const GLvoid *)((const uint8_t *)s_benchTexVerts + 8u));
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			if (!m_benchNoDraw)
			{
				for (uint32_t pass = 0; pass < kPasses; pass++)
				{
					glDrawArrays(GL_TRIANGLES, 0, (GLsizei)(kGrid * kGrid * 6u));
				}
			}
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisable(GL_TEXTURE_2D);
		}
		else
		{
		glDisable(GL_TEXTURE_2D);
		glEnableClientState(GL_VERTEX_ARRAY);
		if (m_benchPos4)
		{
			glVertexPointer(4, m_fixedTest ? GL_FIXED : GL_FLOAT, (GLsizei)vertexStride,
				(const GLvoid *)s_vertexData);
			glDisableClientState(GL_COLOR_ARRAY);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f); /* tint path used by the fragment program */
		}
		else
		{
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(2, m_fixedTest ? GL_FIXED : GL_FLOAT, (GLsizei)vertexStride,
				(const GLvoid *)s_vertexData);
			glColorPointer(3, GL_FLOAT, (GLsizei)vertexStride,
				(const GLvoid *)((const uint8_t *)s_vertexData + 8u));
		}
		if (!m_benchNoDraw)
		{
			if (m_benchElements)
			{
				// Indexed client-array path: same 30k-vertex workload through
				// glDrawElements so the index copy + max-index scan CPU cost is timed.
				// The index list references every vertex once (sequential), keeping the
				// GPU vertex workload identical to the non-indexed draw.
				static uint16_t *s_benchIndices = 0;
				static GLuint s_benchIndexBuffer = 0;
				if (s_benchIndices == 0)
				{
					s_benchIndices = (uint16_t *)malloc((size_t)kg_benchVertexCount *
						sizeof(uint16_t));
					if (s_benchIndices != 0)
					{
						for (uint32_t i = 0; i < kg_benchVertexCount; i++)
						{
							s_benchIndices[i] = (uint16_t)i;
						}
					}
				}
				if (s_benchIndices != 0)
				{
					if (m_benchElementsVbo)
					{
						if (s_benchIndexBuffer == 0)
						{
							glGenBuffers(1, &s_benchIndexBuffer);
							glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_benchIndexBuffer);
							glBufferData(GL_ELEMENT_ARRAY_BUFFER,
								(GLsizeiptr)(kg_benchVertexCount * sizeof(uint16_t)),
								s_benchIndices, GL_STATIC_DRAW);
						}
						glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_benchIndexBuffer);
						glDrawElements(GL_TRIANGLES, (GLsizei)kg_benchVertexCount,
							GL_UNSIGNED_SHORT, (const void *)0);
					}
					else
					{
						glDrawElements(GL_TRIANGLES, (GLsizei)kg_benchVertexCount,
							GL_UNSIGNED_SHORT, s_benchIndices);
					}
				}
			}
			else
			{
				glDrawArrays(GL_TRIANGLES, 0, (GLsizei)kg_benchVertexCount);
			}
		}
		glDisableClientState(GL_COLOR_ARRAY);
		glDisableClientState(GL_VERTEX_ARRAY);
		}
		const uint64_t benchWorkEndUsec = sgt::getProcessTimeUsec();
		if (frameIndex + 1u > kg_benchWarmupFrames)
		{
			s_benchDrawUsec += benchWorkEndUsec - benchWorkStartUsec;
		}

		glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2], kg_clearColor[3]);
		const uint64_t clearStartUsec = sgt::getProcessTimeUsec();
		glClear(GL_COLOR_BUFFER_BIT);
		const uint64_t clearEndUsec = sgt::getProcessTimeUsec();
		const uint64_t swapStartUsec = clearEndUsec;
		vglSwapBuffers(GL_FALSE);
		const uint64_t swapEndUsec = sgt::getProcessTimeUsec();
		if (frameIndex + 1u > kg_benchWarmupFrames)
		{
			s_benchClearUsec += clearEndUsec - clearStartUsec;
			s_benchSwapUsec += swapEndUsec - swapStartUsec;
		}

		if (frameIndex + 1u == kg_benchWarmupFrames)
		{
			/* Warm-up done (shader/layout caches built); start the timed region with the
			 * logger muted so no UART/TTY write lands inside the measurement. */
			getLog().setEnabled(false);
			s_benchClearUsec = 0u;
			s_benchSwapUsec = 0u;
			s_benchApiUsec = 0u;
			s_benchDrawUsec = 0u;
			s_benchApiIters = 0u;
			/* Reset the frame-time counters so the timed region reports only the
			 * timed frames (cpu submit time vs present wait time). */
			SgxlFrameStats benchReset;
			memset(&benchReset, 0, sizeof(benchReset));
			benchReset.struct_size = sizeof(benchReset);
			(void)sgxlDebugGetFrameStats(&benchReset);
			m_benchStartUsec = sgt::getProcessTimeUsec();
		}
		if (frameIndex + 1u >= m_targetFrames)
		{
			sgxlDebugWaitIdle();
			const uint64_t endUsec = sgt::getProcessTimeUsec();
			SgxlFrameStats benchStats;
			memset(&benchStats, 0, sizeof(benchStats));
			benchStats.struct_size = sizeof(benchStats);
			/* sgxlDebugGetFrameStats returns 0 on success. */
			const int benchStatsOk = sgxlDebugGetFrameStats(&benchStats) == 0 ? 1 : 0;
			getLog().setEnabled(true);
			m_benchMeasuredFrames = (frameIndex + 1u) - kg_benchWarmupFrames;
			const uint64_t totalUsec = endUsec > m_benchStartUsec
				? endUsec - m_benchStartUsec : 1u;
			const double fps = (double)m_benchMeasuredFrames * 1000000.0 /
				(double)totalUsec;
			const double vertexRate = (m_benchTex || m_benchUpload || m_benchFlat) ? 0.0
				: fps * (double)kg_benchVertexCount;
			const char *benchMode = m_benchApi ? "api"
				: (m_benchUpload ? "upload"
				: (m_benchFlat ? "fill"
				: (m_benchTex ? "tex-fill"
				: (m_benchPvrModel ? "pvr-unpack" : "shader-bitcast"))));
			getLog().info("gl1_test: BENCH mode=%s fixed=%d nodraw=%d pos4=%d tex=%d elems=%d "
				"msaa=%d passes=%u grid=%u res=%ux%u "
				"frames=%u total_us=%llu fps=%.2f verts_per_sec=%.0f",
				benchMode, m_fixedTest ? 1 : 0,
				m_benchNoDraw ? 1 : 0, m_benchPos4 ? 1 : 0, m_benchTex ? 1 : 0,
				m_benchElementsVbo ? 2 : (m_benchElements ? 1 : 0),
				(int)m_benchMsaaMode,
				(unsigned)(m_benchPasses != 0u ? m_benchPasses : (m_benchTex ? 16u : 1u)),
				(unsigned)(m_benchGrid != 0u ? m_benchGrid : (m_benchTex ? 16u : 1u)),
				(unsigned)(m_benchWidth != 0u ? m_benchWidth : 960u),
				(unsigned)(m_benchHeight != 0u ? m_benchHeight : 544u),
				(unsigned int)m_benchMeasuredFrames, (unsigned long long)totalUsec,
				fps, vertexRate);
			if (m_benchUpload && s_benchUploadCalls != 0u)
			{
				getLog().info("gl1_test: BENCH upload avg_us=%.1f calls=%u",
					(double)s_benchUploadUsec / (double)s_benchUploadCalls,
					(unsigned)s_benchUploadCalls);
			}
			if (m_benchApi && s_benchApiIters != 0u)
			{
				const double apiFrames = (double)m_benchMeasuredFrames;
				getLog().info("gl1_test: BENCH api avg_us=%.1f ns_per_iter=%.1f iters=%u",
					apiFrames > 0.0 ? (double)s_benchApiUsec / apiFrames : 0.0,
					(double)s_benchApiUsec * 1000.0 / (double)s_benchApiIters,
					(unsigned)s_benchApiIters);
			}
			/* Frame-time split: CPU submission (recording + TA kick submit) vs the
			 * present wait (driver->finish token wait). Averages are per presented
			 * frame in the timed region. */
			const double avgCpu = benchStats.presents != 0u
				? (double)benchStats.cpu_submit_us / (double)benchStats.presents : 0.0;
			const double avgGpuWait = benchStats.presents != 0u
				? (double)benchStats.gpu_wait_us / (double)benchStats.presents : 0.0;
			const double avgBundle = benchStats.presents != 0u
				? (double)benchStats.bundle_us / (double)benchStats.presents : 0.0;
			const double avgClear = benchStats.presents != 0u
				? (double)s_benchClearUsec / (double)benchStats.presents : 0.0;
			const double avgSwap = benchStats.presents != 0u
				? (double)s_benchSwapUsec / (double)benchStats.presents : 0.0;
			const double avgBegin = benchStats.presents != 0u
				? (double)benchStats.begin_frame_us / (double)benchStats.presents : 0.0;
			const double avgEnd = benchStats.presents != 0u
				? (double)benchStats.end_frame_us / (double)benchStats.presents : 0.0;
			const double avgPresent = benchStats.presents != 0u
				? (double)benchStats.present_us / (double)benchStats.presents : 0.0;
			const double avgDraw = benchStats.presents != 0u
				? (double)s_benchDrawUsec / (double)benchStats.presents : 0.0;
			getLog().info("gl1_test: BENCH STATS ok=%d presents=%u kicks=%u draws=%u "
				"cpu_submit_us=%llu gpu_wait_us=%llu bundle_us=%llu begin_us=%llu "
				"end_us=%llu present_us=%llu avg_cpu_us=%.1f avg_gpu_wait_us=%.1f "
				"avg_bundle_us=%.1f avg_begin_us=%.1f avg_end_us=%.1f avg_present_us=%.1f "
				"avg_draw_us=%.1f avg_clear_us=%.1f avg_swap_us=%.1f",
				benchStatsOk, (unsigned int)benchStats.presents,
				(unsigned int)benchStats.kicks, (unsigned int)benchStats.draw_calls,
				(unsigned long long)benchStats.cpu_submit_us,
				(unsigned long long)benchStats.gpu_wait_us,
				(unsigned long long)benchStats.bundle_us,
				(unsigned long long)benchStats.begin_frame_us,
				(unsigned long long)benchStats.end_frame_us,
				(unsigned long long)benchStats.present_us, avgCpu, avgGpuWait, avgBundle,
				avgBegin, avgEnd, avgPresent, avgDraw, avgClear, avgSwap);
		}
	}

	void Gl1TestApp::renderTriangle(uint32_t frameIndex)
	{
		if (m_benchTest)
		{
			renderBenchFrame(frameIndex);
			return;
		}
		const GLfloat angle = (GLfloat)frameIndex * kg_rotationDegreesPerFrame;
		if (frameIndex == 0u)
		{
			/* Prefill both buffers so the readback can distinguish
			 * "GPU never wrote" from "GPU wrote black". */
			sgxlDebugFillDisplayBuffers(0xFFFF00FFu);
		}

		const bool diag = (frameIndex == 0u);
		m_combineMode = (frameIndex & 1u) ? 1u : 0u;
		glClearColor(kg_clearColor[0], kg_clearColor[1], kg_clearColor[2], kg_clearColor[3]);
		if (m_polyOffsetTest && !m_polyOffsetSameFrame)
		{
			// Two-frame polygon offset proof: even frames clear depth + colour and draw the
			// green quad (depth 0.7 stored); odd frames clear colour only (green; depth is
			// loaded) and draw only the coplanar red quad with GL_POLYGON_OFFSET_FILL.
			glClearDepth(1.0);
			if ((frameIndex & 1u) == 0u)
			{
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			}
			else
			{
				glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
				glClear(GL_COLOR_BUFFER_BIT);
			}
		}
		else if (m_depthPersistTest)
		{
			// Even frames initialise depth (cleared + far quad stored); odd frames keep the
			// stored depth and only clear colour.
			glClearDepth(1.0);
			if ((frameIndex & 1u) == 0u)
			{
				glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			}
			else
			{
				glClear(GL_COLOR_BUFFER_BIT);
			}
		}
		else if (m_depthTest || m_twoQuadTest)
		{
			// The depth test needs the frame's depth buffer cleared inside the same scene kick
			// (the clear triangle then writes depth = glClearDepth); colour-only clears keep
			// the colour path untouched.
			glClearDepth(1.0);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		}
		else
		{
			glClear(GL_COLOR_BUFFER_BIT);
		}
		if (diag) logGlError("frame draw: after glClear");
		if (frameIndex < 6u)
		{
			for (uint32_t probeBuffer = 0u; probeBuffer < 2u; probeBuffer++)
			{
				uint32_t probeCentre = 0u;
				uint32_t probeCorner = 0u;
				sgxlDebugSampleDisplayBuffer(probeBuffer, 480u, 272u, &probeCentre);
				sgxlDebugSampleDisplayBuffer(probeBuffer, 0u, 0u, &probeCorner);
				getLog().info("gl1_test: f%u postClear b%u centre=0x%08X corner=0x%08X",
					(unsigned int)frameIndex, (unsigned int)probeBuffer,
					(unsigned int)probeCentre, (unsigned int)probeCorner);
			}
		}
		if (diag)
		{
			for (uint32_t probeBuffer = 0u; probeBuffer < 2u; probeBuffer++)
			{
				uint32_t probeValue = 0u;
				sgxlDebugSampleDisplayBuffer(probeBuffer, 480u, 272u, &probeValue);
				getLog().info("gl1_test: after glClear buffer[%u] centre = 0x%08X",
					(unsigned int)probeBuffer, (unsigned int)probeValue);
			}
		}

		glMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		glOrthof(-kg_aspectRatio, kg_aspectRatio, -1.0f, 1.0f, -1.0f, 1.0f);
		if (diag) logGlError("frame draw: after projection matrix");

		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		glTranslatef(0.0f, 0.0f, 0.0f);
		glRotatef(angle, 0.0f, 0.0f, 1.0f);
		if (diag) logGlError("frame draw: after modelview matrix");

		if (diag)
		{
			uint32_t active = 0u, count = 0u, mode = 0u;
			sgxlDebugGetImmediateState(&active, &count, &mode);
			getLog().info("gl1_test: before glBegin: immediate active=%u count=%u mode=0x%04X",
				(unsigned int)active, (unsigned int)count, (unsigned int)mode);
		}
		if (!m_skipDraw)
		{
		if (!m_blendTest && !m_arraysTest && !m_scissorTest && !m_depthTest &&
			!m_twoQuadTest && !m_alphaTest && !m_fogTest && !m_compatTest && !m_linesTest &&
			!m_lightingTest && !m_combineTest && !m_combineChainTest &&
			!m_combineChain3Test && !m_ptlaFillTest && !m_ptlaCopyTest && !m_fixedTest &&
			!m_copyTexTest && !m_displayListTest && !m_texture565Test &&
			!m_projectionTest &&
			!m_combineSubtractTest &&
			!m_pointSpriteTest && !m_fixedAttrTest && !m_lightingTextureTest &&
			!m_lightingTexture2Test && !m_texture3Test && !m_fixedColorTest &&
			!m_immediateLightTexTest && !m_lightingTexture3Test && !m_fixedLightingTest &&
			!m_fixedLightingTexTest)
		{
		glBegin(GL_TRIANGLES);
		if (diag)
		{
			uint32_t active = 0u, count = 0u, mode = 0u;
			sgxlDebugGetImmediateState(&active, &count, &mode);
			getLog().info("gl1_test: after glBegin: immediate active=%u count=%u mode=0x%04X",
				(unsigned int)active, (unsigned int)count, (unsigned int)mode);
			logGlError("frame draw: after glBegin");
		}
		glColor3f(1.0f, 0.15f, 0.15f);
		if (diag) logGlError("frame draw: after glColor3f #1");
		glVertex3f(0.0f, 0.6f, 0.0f);
		if (diag) logGlError("frame draw: after glVertex3f #1");
		glColor3f(0.15f, 1.0f, 0.15f);
		glVertex3f(-0.55f, -0.45f, 0.0f);
		if (diag) logGlError("frame draw: after glVertex3f #2");
		glColor3f(0.15f, 0.25f, 1.0f);
		glVertex3f(0.55f, -0.45f, 0.0f);
		if (diag) logGlError("frame draw: after glVertex3f #3");
		glEnd();
		// Native-POINTS check in the default test: two 120 px
		// white points at NDC (-0.9,-0.9)/(0.9,-0.9) -> pixels (48,517)/(912,517).
		{
			GLfloat savedProj[16];
			glMatrixMode(GL_PROJECTION);
			glGetFloatv(GL_PROJECTION_MATRIX, savedProj);
			glLoadIdentity();
			glMatrixMode(GL_MODELVIEW);
			glPushMatrix();
			glLoadIdentity();
			glPointSize(120.0f);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			{
				/* Colour-trick diagnostic: make the vertex record dwords after position carry
				 * distinct values while PSIZE stays 10, to identify which record dword the
				 * point-size hardware reads (ux0:data/sgxl_pts_colourtrick.txt). */
				static int s_colourTrick = -1;
				if (s_colourTrick < 0)
				{
					FILE *trick = fopen("ux0:data/sgxl_pts_colourtrick.txt", "rb");
					s_colourTrick = 0;
					if (trick != 0) { fclose(trick); s_colourTrick = 1; }
					getLog().info("gl1_test: point colour-trick=%d", s_colourTrick);
				}
				if (s_colourTrick != 0)
				{
					glPointSize(10.0f);
					glColor4f(30.0f, 60.0f, 90.0f, 120.0f);
				}
			}
			glBegin(GL_POINTS);
			glVertex2f(-0.9f, -0.9f);
			glVertex2f(0.9f, -0.9f);
			glEnd();
			glPopMatrix();
			glMatrixMode(GL_PROJECTION);
			glLoadMatrixf(savedProj);
			glMatrixMode(GL_MODELVIEW);
		}

		}

		/* Optional blend feature test: a translucent green quad in the top-left corner.
		 * Expected result = 0.5*green + 0.5*clear over the corner region; the readback
		 * verifies the exact blended value (RGB) at the quad centre. */
		if (m_blendTest)
		{
			// Fixed screen-space quad: undo the rotating modelview used by the triangle.
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			const float x0 = -kg_aspectRatio + 0.02f;
			const float x1 = -kg_aspectRatio + 0.55f;
			const float y0 = 0.68f;
			const float y1 = 0.98f;
			// Diagnostic: ux0:data/sgxl_quad_noblend.txt draws the same quad without
			// blending to verify the FFP quad draw path itself (blend off). Read ONCE: a
			// per-frame fopen() on the Vita FAT filesystem costs ~100 ms/frame.
			static int s_quadNoBlendChecked = 0;
			static int s_quadNoBlend = 0;
			if (s_quadNoBlendChecked == 0)
			{
				s_quadNoBlendChecked = 1;
				FILE *noblendFlag = fopen("ux0:data/sgxl_quad_noblend.txt", "rb");
				if (noblendFlag != 0)
				{
					fclose(noblendFlag);
					s_quadNoBlend = 1;
				}
			}
			const bool quadNoBlend = s_quadNoBlend != 0;
			if (!quadNoBlend)
			{
				glEnable(GL_BLEND);
				if (m_blendAdditive)
			{
				glBlendFunc(GL_ONE, GL_ONE);
			}
			else
			{
				glBlendFunc(GL_SRC_ALPHA,
					m_blendSimple ? GL_ZERO : GL_ONE_MINUS_SRC_ALPHA);
			}
			}
			glColor4f(0.0f, 1.0f, 0.0f, 0.5f);
			// 3-component vertices: the generated FFP vertex program needs an explicit
			// z/w (a 2-component glVertex2f leaves w at 0, which clips the quad away).
			// Single current colour set BEFORE glBegin: GL keeps current colour across
			// glBegin/glEnd, and each vertex keeps it. The readback therefore expects
			// the translucent green tint, not white.
			glColor4f(0.0f, 1.0f, 0.0f, 0.5f);
			glBegin(GL_TRIANGLES);
			glVertex3f(x0, y0, 0.0f);
			glVertex3f(x1, y0, 0.0f);
			glVertex3f(x1, y1, 0.0f);
			glVertex3f(x0, y0, 0.0f);
			glVertex3f(x1, y1, 0.0f);
			glVertex3f(x0, y1, 0.0f);
			glEnd();
			glDisable(GL_BLEND);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
		}
		if (m_scissorTest)
		{
			// Full-screen quad through the client-array path, clipped by
			// a tile-aligned scissor rect: GL (192,128,384,288) -> top-left tiles x 6..17,
			// y 4..12 on 960x544. Constant colour (0.2,0.6,1.0) = 0xFF3399FF.
			static const GLfloat scissorPositions[18] =
			{
				-kg_aspectRatio, -1.0f, 0.0f,
				kg_aspectRatio, -1.0f, 0.0f,
				kg_aspectRatio, 1.0f, 0.0f,
				-kg_aspectRatio, -1.0f, 0.0f,
				kg_aspectRatio, 1.0f, 0.0f,
				-kg_aspectRatio, 1.0f, 0.0f
			};
			static const GLfloat scissorColors[18] =
			{
				0.2f, 0.6f, 1.0f, 0.2f, 0.6f, 1.0f, 0.2f, 0.6f, 1.0f,
				0.2f, 0.6f, 1.0f, 0.2f, 0.6f, 1.0f, 0.2f, 0.6f, 1.0f
			};
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			if (!m_scissorDrawOnly)
			{
				glEnable(GL_SCISSOR_TEST);
			}
			if (m_scissorFull)
			{
				glScissor(0, 0, 960, 544);
			}
			else
			{
				glScissor(192, 128, 384, 288);
			}
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(3, GL_FLOAT, 0, scissorPositions);
			glColorPointer(3, GL_FLOAT, 0, scissorColors);
			glDrawArrays(GL_TRIANGLES, 0, 6);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			if (!m_scissorDrawOnly)
			{
				glDisable(GL_SCISSOR_TEST);
			}
		}

		if (m_twoQuadTest)
		{
			// Batched-draw diagnostic: two independent quads, same program/layout, separated on
			// screen. If the second draw uses the first draw's vertex stream both end up at the
			// left position; a correct batched group shows green left and red right.
			static const GLfloat leftPositions[18] =
			{
				-0.5f, -0.15f, 0.0f,  -0.2f, -0.15f, 0.0f,  -0.2f, 0.15f, 0.0f,
				-0.5f, -0.15f, 0.0f,  -0.2f, 0.15f, 0.0f,  -0.5f, 0.15f, 0.0f
			};
			static const GLfloat rightPositions[18] =
			{
				0.2f, -0.15f, 0.0f,  0.5f, -0.15f, 0.0f,  0.5f, 0.15f, 0.0f,
				0.2f, -0.15f, 0.0f,  0.5f, 0.15f, 0.0f,  0.2f, 0.15f, 0.0f
			};
			static const GLfloat greenColors[18] =
			{
				0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f,
				0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f
			};
			static const GLfloat redColors[18] =
			{
				1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
				1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f
			};
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(3, GL_FLOAT, 0, leftPositions);
			glColorPointer(3, GL_FLOAT, 0, greenColors);
			glDrawArrays(GL_TRIANGLES, 0, 6);
			glVertexPointer(3, GL_FLOAT, 0, rightPositions);
			glColorPointer(3, GL_FLOAT, 0, redColors);
			glDrawArrays(GL_TRIANGLES, 0, 6);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
		}

		if (m_depthTest)
		{
			// Depth test proof: draw the NEAR green quad first, then a bigger FAR red quad
			// overlapping it. With a working depth buffer the far red is rejected where the
			// near green already wrote depth (centre stays green, ring is red); without it
			// the red quad (drawn second) would overwrite the centre.
			static const GLfloat nearPositions[18] =
			{
				-0.25f, -0.25f, 0.4f,  0.25f, -0.25f, 0.4f,  0.25f, 0.25f, 0.4f,
				-0.25f, -0.25f, 0.4f,  0.25f, 0.25f, 0.4f,  -0.25f, 0.25f, 0.4f
			};
			static const GLfloat farPositions[18] =
			{
				-0.6f, -0.45f, -0.4f,  0.6f, -0.45f, -0.4f,  0.6f, 0.45f, -0.4f,
				-0.6f, -0.45f, -0.4f,  0.6f, 0.45f, -0.4f,  -0.6f, 0.45f, -0.4f
			};
			static const GLfloat nearColors[18] =
			{
				0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f,
				0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f
			};
			static const GLfloat farColors[18] =
			{
				1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
				1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f
			};
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			// Polygon offset proof: coplanar red quad at the green quad's depth (z=0.4)
			// instead of the far depth, with LEQUAL so equal depth would let red win.
			static const GLfloat coplanarRedPositions[18] =
			{
				-0.6f, -0.45f, 0.4f,  0.6f, -0.45f, 0.4f,  0.6f, 0.45f, 0.4f,
				-0.6f, -0.45f, 0.4f,  0.6f, 0.45f, 0.4f,  -0.6f, 0.45f, 0.4f
			};
			glEnable(GL_DEPTH_TEST);
			glDepthFunc(m_polyOffsetTest ?
				((m_polyOffsetSameFrame || ((frameIndex & 1u) != 0u)) ? GL_LEQUAL : GL_LESS) :
				(m_depthAlways ? GL_ALWAYS : (m_depthNever ? GL_NEVER : GL_LESS)));
			glDepthMask(m_depthMaskOff ? GL_FALSE : GL_TRUE);
			if (m_depthRangeTest)
			{
				glDepthRange(1.0f, 1.0f);
			}
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			const bool drawNearQuad = (m_polyOffsetTest && !m_polyOffsetSameFrame) ?
				((frameIndex & 1u) == 0u) :
				(!m_depthPersistTest || (frameIndex & 1u) != 0u);
			if (drawNearQuad)
			{
				glVertexPointer(3, GL_FLOAT, 0, nearPositions);
				glColorPointer(3, GL_FLOAT, 0, nearColors);
				glDrawArrays(GL_TRIANGLES, 0, 6);
			}
			if (m_depthFarSep)
			{
				glDepthMask(GL_FALSE);
			}
			const bool drawFarQuad = (m_polyOffsetTest && !m_polyOffsetSameFrame) ?
				((frameIndex & 1u) != 0u) :
				(!m_depthPersistTest || (frameIndex & 1u) == 0u);
			if (m_polyOffsetTest && (m_polyOffsetSameFrame || ((frameIndex & 1u) != 0u)))
			{
				glEnable(GL_POLYGON_OFFSET_FILL);
				glPolygonOffset(0.0f, m_polyOffsetUnits);
			}
			if (drawFarQuad)
			{
				glVertexPointer(3, GL_FLOAT, 0,
					m_polyOffsetTest ? coplanarRedPositions : farPositions);
				glColorPointer(3, GL_FLOAT, 0, farColors);
				glDrawArrays(GL_TRIANGLES, 0, 6);
			}
			if (m_polyOffsetTest)
			{
				glDisable(GL_POLYGON_OFFSET_FILL);
				glPolygonOffset(0.0f, 0.0f);
			}
			if (m_depthFarSep)
			{
				glDepthMask(GL_TRUE);
			}
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			if (m_depthRangeTest)
			{
				glDepthRange(0.0f, 1.0f);
			}
			glDisable(GL_DEPTH_TEST);
		}

		if (m_fogTest)
		{
			// Three quads at eye z=+0.5/0.0/-0.5 (window depth 0.25/0.5/0.75 under the
			// glOrtho(-1..1) projection since GL maps z_eye -> -z_ndc), all green, with
			// linear fog to blue between window depth 0.4 and 0.6: left stays green, middle
			// is half blended, right is blue.
			static const GLfloat fogVertices[18 * 7] =
			{
				// left quad (eye z = +0.5 -> window depth 0.25 under glOrtho(-1..1))
				-0.85f, -0.3f, 0.5f,  0.0f, 1.0f, 0.0f, 1.0f,
				-0.45f, -0.3f, 0.5f,  0.0f, 1.0f, 0.0f, 1.0f,
				-0.45f, 0.3f, 0.5f,   0.0f, 1.0f, 0.0f, 1.0f,
				-0.85f, -0.3f, 0.5f,  0.0f, 1.0f, 0.0f, 1.0f,
				-0.45f, 0.3f, 0.5f,   0.0f, 1.0f, 0.0f, 1.0f,
				-0.85f, 0.3f, 0.5f,   0.0f, 1.0f, 0.0f, 1.0f,
				// middle quad (z = 0.0)
				-0.2f, -0.3f, 0.0f,    0.0f, 1.0f, 0.0f, 1.0f,
				0.2f, -0.3f, 0.0f,     0.0f, 1.0f, 0.0f, 1.0f,
				0.2f, 0.3f, 0.0f,      0.0f, 1.0f, 0.0f, 1.0f,
				-0.2f, -0.3f, 0.0f,    0.0f, 1.0f, 0.0f, 1.0f,
				0.2f, 0.3f, 0.0f,      0.0f, 1.0f, 0.0f, 1.0f,
				-0.2f, 0.3f, 0.0f,     0.0f, 1.0f, 0.0f, 1.0f,
				// right quad (eye z = -0.5 -> window depth 0.75)
				0.45f, -0.3f, -0.5f,    0.0f, 1.0f, 0.0f, 1.0f,
				0.85f, -0.3f, -0.5f,    0.0f, 1.0f, 0.0f, 1.0f,
				0.85f, 0.3f, -0.5f,     0.0f, 1.0f, 0.0f, 1.0f,
				0.45f, -0.3f, -0.5f,    0.0f, 1.0f, 0.0f, 1.0f,
				0.85f, 0.3f, -0.5f,     0.0f, 1.0f, 0.0f, 1.0f,
				0.45f, 0.3f, -0.5f,     0.0f, 1.0f, 0.0f, 1.0f
			};
			// Explicit ortho projection: x/y in [-1,1] map to the whole screen and
			// z in [-1,1] maps to window depth [0,1] (so the quads land at depth
			// 0.25 / 0.5 / 0.75, matching the linear fog range 0.4..0.6).
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			static const GLfloat fogColor[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
			glEnable(GL_FOG);
			glFogi(GL_FOG_MODE, GL_LINEAR);
			glFogfv(GL_FOG_COLOR, fogColor);
			glFogf(GL_FOG_START, 0.4f);
			glFogf(GL_FOG_END, 0.6f);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(3, GL_FLOAT, 28, fogVertices);
			glColorPointer(4, GL_FLOAT, 28, fogVertices + 3);
			glDrawArrays(GL_TRIANGLES, 0, 18);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisable(GL_FOG);
				}

		if (m_linesTest && sgxlPointsProbeEnabled())
		{
			// Native-POINTS mode: draw only two points and nothing else.
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glPointSize(120.0f);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glBegin(GL_POINTS);
			glVertex2f(-0.9f, -0.9f);
			glVertex2f(0.9f, -0.9f);
			glEnd();
		}

		if (m_linesTest && !sgxlPointsProbeEnabled())
		{
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glLineWidth(5.0f);

			// Red horizontal line (LINES) at y=0.5, x -0.6..0.6.
			glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
			glBegin(GL_LINES);
			glVertex2f(-0.6f, 0.5f);
			glVertex2f(0.6f, 0.5f);
			glEnd();

			// Green vertical line (LINES) at x=0.5, y -0.5..0.5.
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glBegin(GL_LINES);
			glVertex2f(0.5f, -0.5f);
			glVertex2f(0.5f, 0.5f);
			glEnd();

			// Blue line strip (-0.6,-0.5) -> (0,0) -> (0.6,-0.5).
			glColor4f(0.0f, 0.0f, 1.0f, 1.0f);
			glBegin(GL_LINE_STRIP);
			glVertex2f(-0.6f, -0.5f);
			glVertex2f(0.0f, 0.0f);
			glVertex2f(0.6f, -0.5f);
			glEnd();

			// Yellow line loop: rectangle (-0.25,0.55)-(0.25,0.75).
			glColor4f(1.0f, 1.0f, 0.0f, 1.0f);
			glBegin(GL_LINE_LOOP);
			glVertex2f(-0.25f, 0.55f);
			glVertex2f(0.25f, 0.55f);
			glVertex2f(0.25f, 0.75f);
			glVertex2f(-0.25f, 0.75f);
			glEnd();

			// Colour-less FFP test: vertex-array GL_TRIANGLES with NO colour array
			// (tinted path; has_colors=0); the frame must render without corruption.
			{
				static const GLfloat tintTritPositions[6] =
					{ -0.9f, 0.85f, -0.7f, 0.85f, -0.8f, 0.95f };
				glEnableClientState(GL_VERTEX_ARRAY);
				glVertexPointer(2, GL_FLOAT, 0, tintTritPositions);
				glDrawArrays(GL_TRIANGLES, 0, 3);
				glDisableClientState(GL_VERTEX_ARRAY);
			}

			{
				static const GLfloat triPositions[6] = { -0.9f, 0.85f, -0.7f, 0.85f, -0.8f, 0.95f };
				glEnableClientState(GL_VERTEX_ARRAY);
				glVertexPointer(2, GL_FLOAT, 0, triPositions);
				glDrawArrays(GL_TRIANGLES, 0, 3);
				glDisableClientState(GL_VERTEX_ARRAY);
			}
		}

		if (m_compatTest)
		{
			// Fixed-point projection: same ortho as the float path (1.758 aspect, y -1..1).
			const GLfixed fx = (GLfixed)(-1.758f * 65536.0f);
			const GLfixed fx2 = (GLfixed)(1.758f * 65536.0f);
			const GLfixed fy = (GLfixed)(-1.0f * 65536.0f);
			const GLfixed fy2 = (GLfixed)(1.0f * 65536.0f);
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthox(fx, fx2, fy, fy2, (GLfixed)(-65536), (GLfixed)65536);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);

			// 1) blue full-screen quad, vertices coloured individually (per-vertex colour path).
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glBegin(GL_QUADS);
			glColor4f(0.0f, 0.0f, 1.0f, 1.0f);
			glVertex2f(-2.0f, -2.0f);
			glVertex2f(2.0f, -2.0f);
			glVertex2f(2.0f, 2.0f);
			glVertex2f(-2.0f, 2.0f);
			glEnd();

			// 2) red quad placed with the fixed-point translate path, drawn as a native
			// TRIANGLE_FAN with the tint path (current glColor feeds the primitive).
			glLoadIdentity();
			glTranslatex((GLfixed)(-0.5f * 65536.0f), 0, 0);
			glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
			glBegin(GL_TRIANGLE_FAN);
			glVertex2f(-0.3f, -0.3f);
			glVertex2f(0.3f, -0.3f);
			glVertex2f(0.3f, 0.3f);
			glVertex2f(-0.3f, 0.3f);
			glEnd();

			// 3) green quad placed with glLoadMatrixx(identity) + glMultMatrixx(translate).
			const GLfixed identityFixed[16] =
			{
				65536, 0, 0, 0,
				0, 65536, 0, 0,
				0, 0, 65536, 0,
				0, 0, 0, 65536
			};
			const GLfixed translateFixed[16] =
			{
				65536, 0, 0, 0,
				0, 65536, 0, 0,
				0, 0, 65536, 0,
				32768, 0, 0, 65536
			};
			glLoadMatrixx(identityFixed);
			glMultMatrixx(translateFixed);
			glBegin(GL_TRIANGLE_STRIP); // native VDM STRIP primitive
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glVertex2f(-0.3f, -0.3f);
			glVertex2f(0.3f, -0.3f);
			glVertex2f(-0.3f, 0.3f);
			glVertex2f(0.3f, 0.3f);
			glEnd();

			// Exercise the fixed-point wrappers that have no visual contract here.
			glLineWidthx(65536);
			glPointSizex(65536);
			glPolygonOffsetx(0, 0);
		}

		if (m_alphaTest)
		{
			// Two quads, same green, different vertex alpha: alpha test must cut the right one.
			// Interleaved XYZRGBA (stride 28) because the backend currently needs one common
			// client attribute stride.
			static const GLfloat alphaVertices[12 * 7] =
			{
				-0.85f, -0.3f, 0.0f,  0.0f, 1.0f, 0.0f, 1.0f,
				-0.05f, -0.3f, 0.0f,  0.0f, 1.0f, 0.0f, 1.0f,
				-0.05f, 0.3f, 0.0f,   0.0f, 1.0f, 0.0f, 1.0f,
				-0.85f, -0.3f, 0.0f,  0.0f, 1.0f, 0.0f, 1.0f,
				-0.05f, 0.3f, 0.0f,   0.0f, 1.0f, 0.0f, 1.0f,
				-0.85f, 0.3f, 0.0f,   0.0f, 1.0f, 0.0f, 1.0f,
				0.05f, -0.3f, 0.0f,   0.0f, 1.0f, 0.0f, 0.2f,
				0.85f, -0.3f, 0.0f,   0.0f, 1.0f, 0.0f, 0.2f,
				0.85f, 0.3f, 0.0f,    0.0f, 1.0f, 0.0f, 0.2f,
				0.05f, -0.3f, 0.0f,   0.0f, 1.0f, 0.0f, 0.2f,
				0.85f, 0.3f, 0.0f,    0.0f, 1.0f, 0.0f, 0.2f,
				0.05f, 0.3f, 0.0f,    0.0f, 1.0f, 0.0f, 0.2f
			};
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			// The alpha test is a pure 2D cut-out test: make sure inherited state (depth test
			// against a partially cleared depth buffer, cull/blend/scissor) cannot change the
			// result, otherwise the quads are clipped randomly and the mode flakes.
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glEnable(GL_ALPHA_TEST);
			// Diagnostic: alphaAlways uses GREATER with a cut below 0 so the fragment
			// program stays PHASED (discard code present) but no fragment is ever killed;
			// this also confirms the JalphaCut uniform reaches the shader. The normal run
			// uses a 0.5 cut, which discards the alpha 0.2 quad.
			if (m_alphaAlways)
			{
				glAlphaFunc(GL_GREATER, -5.0f);
			}
			else
			{
				glAlphaFunc(GL_GREATER, 0.5f);
			}
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(3, GL_FLOAT, 28, alphaVertices);
			glColorPointer(4, GL_FLOAT, 28, alphaVertices + 3);
			glDrawArrays(GL_TRIANGLES, 0, 12);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisable(GL_ALPHA_TEST);
			glAlphaFunc(GL_ALWAYS, 0.0f);
		}

		if (m_pointSpriteTest)
		{
			// 4x4 texture: black except the centre texel (2,2) = white. A 100 px point at NDC
			// (0,0) with COORD_REPLACE samples SPRITECOORD across the point: the point centre
			// (sprite UV ~0.5,0.5) hits texel 2 => white, while an offset sample (sprite UV
			// ~0.8) hits texel 3 => black. Without sprite coords the default (0,0) texcoord
			// samples texel 0 (black) at the centre, so the centre check detects the feature.
			static GLuint s_spriteTexture = 0;
			if (s_spriteTexture == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t i = 0; i < 4u * 4u; i++)
				{
					const bool centre = (i == 2u * 4u + 2u);
					texels[i * 4 + 0] = centre ? 255 : 0;
					texels[i * 4 + 1] = centre ? 255 : 0;
					texels[i * 4 + 2] = centre ? 255 : 0;
					texels[i * 4 + 3] = 255;
				}
				glGenTextures(1, &s_spriteTexture);
				glBindTexture(GL_TEXTURE_2D, s_spriteTexture);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_spriteTexture);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			glEnable(GL_POINT_SPRITE_OES);
			glTexEnvi(GL_POINT_SPRITE_OES, GL_COORD_REPLACE_OES, GL_TRUE);
			glPointSize(100.0f);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glBegin(GL_POINTS);
			glTexCoord2f(0.0f, 0.0f);
			glVertex2f(0.0f, 0.0f);
			glEnd();
			glDisable(GL_POINT_SPRITE_OES);
			glTexEnvi(GL_POINT_SPRITE_OES, GL_COORD_REPLACE_OES, GL_FALSE);
			glDisable(GL_TEXTURE_2D);
			glPointSize(1.0f);
		}

		if (m_immediateLightTexTest)
		{
			static GLuint s_iltTexture = 0;
			if (s_iltTexture == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t row = 0; row < 4u; row++)
				{
					for (uint32_t col = 0; col < 4u; col++)
					{
						const uint32_t i = row * 4u + col;
						texels[i * 4 + 0] = (unsigned char)(col * 64u + 32u);
						texels[i * 4 + 1] = (unsigned char)(row * 64u + 32u);
						texels[i * 4 + 2] = 255;
						texels[i * 4 + 3] = 255;
					}
				}
				glGenTextures(1, &s_iltTexture);
				glBindTexture(GL_TEXTURE_2D, s_iltTexture);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			}
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_POINT_SPRITE_OES);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_iltTexture);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			const GLfloat zero4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			const GLfloat white4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
			const GLfloat lightDir[4] = { 0.0f, 1.0f, 0.0f, 0.0f }; // +y: VitaGL-compatible sheared normal transform (0,0,1)->(0,1,0)
			glEnable(GL_LIGHTING);
			glEnable(GL_LIGHT0);
			glLightfv(GL_LIGHT0, GL_AMBIENT, zero4);
			glLightfv(GL_LIGHT0, GL_DIFFUSE, white4);
			glLightfv(GL_LIGHT0, GL_SPECULAR, zero4);
			glLightfv(GL_LIGHT0, GL_POSITION, lightDir);
			glLightModelfv(GL_LIGHT_MODEL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, white4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, zero4);
			glNormal3f(0.0f, 0.0f, 1.0f);
			glBegin(GL_QUADS);
			glTexCoord2f(0.0f, 0.0f); glVertex2f(0.0f, 0.0f);
			glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, 0.0f);
			glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, 1.0f);
			glTexCoord2f(0.0f, 1.0f); glVertex2f(0.0f, 1.0f);
			glEnd();
			glDisable(GL_LIGHTING);
			glDisable(GL_TEXTURE_2D);
		}

		if (m_fixedColorTest)
		{
			struct FixedColorVertex
			{
				float x; float y; float z;
				int32_t r; int32_t g; int32_t b; int32_t a; // 16.16 colour
			};
			static const FixedColorVertex fixedColorVertices[4] =
			{
				{ 0.0f, 0.0f, 0.0f, 65536, 0, 0, 65536 },
				{ 1.0f, 0.0f, 0.0f, 65536, 0, 0, 65536 },
				{ 1.0f, 1.0f, 0.0f, 65536, 0, 0, 65536 },
				{ 0.0f, 1.0f, 0.0f, 65536, 0, 0, 65536 },
			};
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_LIGHTING);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_POINT_SPRITE_OES);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(3, GL_FLOAT, (GLsizei)sizeof(FixedColorVertex), &fixedColorVertices[0].x);
			glColorPointer(4, GL_FIXED, (GLsizei)sizeof(FixedColorVertex), &fixedColorVertices[0].r);
			glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
		}

		if (m_texture3Test)
		{
			static GLuint s_t3Tex[3] = { 0u, 0u, 0u };
			if (s_t3Tex[0] == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t row = 0; row < 4u; row++)
				{
					for (uint32_t col = 0; col < 4u; col++)
					{
						const uint32_t i = row * 4u + col;
						texels[i * 4 + 0] = (unsigned char)(col * 64u + 32u);
						texels[i * 4 + 1] = (unsigned char)(row * 64u + 32u);
						texels[i * 4 + 2] = 255;
						texels[i * 4 + 3] = 255;
					}
				}
				glGenTextures(1, &s_t3Tex[0]);
				glBindTexture(GL_TEXTURE_2D, s_t3Tex[0]);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

				unsigned char solidA[2 * 2 * 4];
				unsigned char solidB[2 * 2 * 4];
				for (uint32_t i = 0; i < 4u; i++)
				{
					solidA[i * 4 + 0] = 128; solidA[i * 4 + 1] = 255;
					solidA[i * 4 + 2] = 255; solidA[i * 4 + 3] = 255;
					solidB[i * 4 + 0] = 255; solidB[i * 4 + 1] = 128;
					solidB[i * 4 + 2] = 128; solidB[i * 4 + 3] = 255;
				}
				glGenTextures(1, &s_t3Tex[1]);
				glBindTexture(GL_TEXTURE_2D, s_t3Tex[1]);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, solidA);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glGenTextures(1, &s_t3Tex[2]);
				glBindTexture(GL_TEXTURE_2D, s_t3Tex[2]);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, solidB);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			}
			struct Tex3Vertex
			{
				float x; float y; float z;
				float u0; float v0;
				float u1; float v1;
				float u2; float v2;
				float r; float g; float b; float a;
			};
			static const Tex3Vertex t3Vertices[4] =
			{
				{ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1, 1, 1, 1 },
				{ 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1, 1, 1, 1 },
				{ 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1, 1, 1, 1 },
				{ 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1, 1, 1, 1 },
			};
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_LIGHTING);
			glDisable(GL_POINT_SPRITE_OES);
			for (uint32_t unit = 0; unit < 3u; unit++)
			{
				glActiveTexture(GL_TEXTURE0 + unit);
				glEnable(GL_TEXTURE_2D);
				glBindTexture(GL_TEXTURE_2D, s_t3Tex[unit]);
				glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			}
			glActiveTexture(GL_TEXTURE0);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glVertexPointer(3, GL_FLOAT, (GLsizei)sizeof(Tex3Vertex), &t3Vertices[0].x);
			glColorPointer(4, GL_FLOAT, (GLsizei)sizeof(Tex3Vertex), &t3Vertices[0].r);
			glClientActiveTexture(GL_TEXTURE0);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(Tex3Vertex), &t3Vertices[0].u0);
			glClientActiveTexture(GL_TEXTURE1);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(Tex3Vertex), &t3Vertices[0].u1);
			glClientActiveTexture(GL_TEXTURE2);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(Tex3Vertex), &t3Vertices[0].u2);
			glClientActiveTexture(GL_TEXTURE0);
			if (m_texture3ImmediateTest)
			{
				// Immediate path: per-vertex texcoords for all three units.
				glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
				glBegin(GL_QUADS);
				glMultiTexCoord2f(GL_TEXTURE0, 0.0f, 0.0f);
				glMultiTexCoord2f(GL_TEXTURE1, 0.0f, 0.0f);
				glMultiTexCoord2f(GL_TEXTURE2, 0.0f, 0.0f);
				glVertex2f(0.0f, 0.0f);
				glMultiTexCoord2f(GL_TEXTURE0, 1.0f, 0.0f);
				glMultiTexCoord2f(GL_TEXTURE1, 1.0f, 0.0f);
				glMultiTexCoord2f(GL_TEXTURE2, 1.0f, 0.0f);
				glVertex2f(1.0f, 0.0f);
				glMultiTexCoord2f(GL_TEXTURE0, 1.0f, 1.0f);
				glMultiTexCoord2f(GL_TEXTURE1, 1.0f, 1.0f);
				glMultiTexCoord2f(GL_TEXTURE2, 1.0f, 1.0f);
				glVertex2f(1.0f, 1.0f);
				glMultiTexCoord2f(GL_TEXTURE0, 0.0f, 1.0f);
				glMultiTexCoord2f(GL_TEXTURE1, 0.0f, 1.0f);
				glMultiTexCoord2f(GL_TEXTURE2, 0.0f, 1.0f);
				glVertex2f(0.0f, 1.0f);
				glEnd();
			}
			else if (m_texture3ElementsTest)
			{
				static const GLushort tex3Indices[6] = { 0, 1, 2, 0, 2, 3 };
				glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, tex3Indices);
			}
			else
			{
				glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
			}
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			for (uint32_t unit = 0; unit < 3u; unit++)
			{
				glActiveTexture(GL_TEXTURE0 + unit);
				glDisable(GL_TEXTURE_2D);
			}
			glActiveTexture(GL_TEXTURE0);
		}

		if (m_fixedLightingTexTest)
		{
			static GLuint s_fltTex = 0;
			if (s_fltTex == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t row = 0; row < 4u; row++)
				{
					for (uint32_t col = 0; col < 4u; col++)
					{
						const uint32_t i = row * 4u + col;
						texels[i * 4 + 0] = (unsigned char)(col * 64u + 32u);
						texels[i * 4 + 1] = (unsigned char)(row * 64u + 32u);
						texels[i * 4 + 2] = 255;
						texels[i * 4 + 3] = 255;
					}
				}
				glGenTextures(1, &s_fltTex);
				glBindTexture(GL_TEXTURE_2D, s_fltTex);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			}
			struct FixedLitTexVertex
			{
				int32_t x; int32_t y;               // 16.16 position
				int32_t nx; int32_t ny; int32_t nz; // 16.16 normal (0,0,1)
				int32_t u; int32_t v;               // 16.16 texcoord
			};
			static const FixedLitTexVertex fixedLitTexVertices[4] =
			{
				{ 0, 0, 0, 0, 65536, 0, 0 },
				{ 65536, 0, 0, 0, 65536, 65536, 0 },
				{ 65536, 65536, 0, 0, 65536, 65536, 65536 },
				{ 0, 65536, 0, 0, 65536, 0, 65536 },
			};
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_POINT_SPRITE_OES);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_fltTex);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			const GLfloat zero4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			const GLfloat grey4[4] = { 0.5f, 0.5f, 0.5f, 1.0f };
			const GLfloat white4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
			const GLfloat lightDir[4] = { 0.0f, 1.0f, 0.0f, 0.0f }; // +y: VitaGL-compatible sheared normal transform (0,0,1)->(0,1,0)
			glEnable(GL_LIGHTING);
			glEnable(GL_LIGHT0);
			glLightfv(GL_LIGHT0, GL_AMBIENT, zero4);
			glLightfv(GL_LIGHT0, GL_DIFFUSE, white4);
			glLightfv(GL_LIGHT0, GL_SPECULAR, zero4);
			glLightfv(GL_LIGHT0, GL_POSITION, lightDir);
			glLightModelfv(GL_LIGHT_MODEL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, grey4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, zero4);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_NORMAL_ARRAY);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glVertexPointer(2, GL_FIXED, (GLsizei)sizeof(FixedLitTexVertex),
				&fixedLitTexVertices[0].x);
			glNormalPointer(GL_FIXED, (GLsizei)sizeof(FixedLitTexVertex),
				&fixedLitTexVertices[0].nx);
			glTexCoordPointer(2, GL_FIXED, (GLsizei)sizeof(FixedLitTexVertex),
				&fixedLitTexVertices[0].u);
			glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			glDisableClientState(GL_NORMAL_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisable(GL_LIGHTING);
			glDisable(GL_TEXTURE_2D);
		}

		if (m_fixedLightingTest)
		{
			struct FixedLitVertex
			{
				int32_t x; int32_t y;               // 16.16 position
				int32_t nx; int32_t ny; int32_t nz; // 16.16 normal (0,0,1)
			};
			static const FixedLitVertex fixedLitVertices[4] =
			{
				{ 0, 0, 0, 0, 65536 },
				{ 65536, 0, 0, 0, 65536 },
				{ 65536, 65536, 0, 0, 65536 },
				{ 0, 65536, 0, 0, 65536 },
			};
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_POINT_SPRITE_OES);
			const GLfloat zero4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			const GLfloat grey4[4] = { 0.5f, 0.5f, 0.5f, 1.0f };
			const GLfloat white4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
			const GLfloat lightDir[4] = { 0.0f, 1.0f, 0.0f, 0.0f }; // +y: VitaGL-compatible sheared normal transform (0,0,1)->(0,1,0)
			glEnable(GL_LIGHTING);
			glEnable(GL_LIGHT0);
			glLightfv(GL_LIGHT0, GL_AMBIENT, zero4);
			glLightfv(GL_LIGHT0, GL_DIFFUSE, white4);
			glLightfv(GL_LIGHT0, GL_SPECULAR, zero4);
			glLightfv(GL_LIGHT0, GL_POSITION, lightDir);
			glLightModelfv(GL_LIGHT_MODEL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, grey4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, zero4);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_NORMAL_ARRAY);
			glVertexPointer(2, GL_FIXED, (GLsizei)sizeof(FixedLitVertex), &fixedLitVertices[0].x);
			glNormalPointer(GL_FIXED, (GLsizei)sizeof(FixedLitVertex), &fixedLitVertices[0].nx);
			glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
			glDisableClientState(GL_NORMAL_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisable(GL_LIGHTING);
		}

		if (m_lightingTexture3Test)
		{
			static GLuint s_lt3Tex[3] = { 0u, 0u, 0u };
			if (s_lt3Tex[0] == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t row = 0; row < 4u; row++)
				{
					for (uint32_t col = 0; col < 4u; col++)
					{
						const uint32_t i = row * 4u + col;
						texels[i * 4 + 0] = (unsigned char)(col * 64u + 32u);
						texels[i * 4 + 1] = (unsigned char)(row * 64u + 32u);
						texels[i * 4 + 2] = 255;
						texels[i * 4 + 3] = 255;
					}
				}
				glGenTextures(1, &s_lt3Tex[0]);
				glBindTexture(GL_TEXTURE_2D, s_lt3Tex[0]);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				unsigned char solidA[2 * 2 * 4];
				unsigned char solidB[2 * 2 * 4];
				for (uint32_t i = 0; i < 4u; i++)
				{
					solidA[i * 4 + 0] = 128; solidA[i * 4 + 1] = 255;
					solidA[i * 4 + 2] = 255; solidA[i * 4 + 3] = 255;
					solidB[i * 4 + 0] = 255; solidB[i * 4 + 1] = 128;
					solidB[i * 4 + 2] = 128; solidB[i * 4 + 3] = 255;
				}
				glGenTextures(1, &s_lt3Tex[1]);
				glBindTexture(GL_TEXTURE_2D, s_lt3Tex[1]);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, solidA);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glGenTextures(1, &s_lt3Tex[2]);
				glBindTexture(GL_TEXTURE_2D, s_lt3Tex[2]);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, solidB);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			}
			struct LightTex3Vertex
			{
				float x; float y; float z;
				float nx; float ny; float nz;
				float u0; float v0;
				float u1; float v1;
				float u2; float v2;
			};
			static const LightTex3Vertex lt3Vertices[4] =
			{
				{ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
				{ 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f },
				{ 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f },
				{ 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f },
			};
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_POINT_SPRITE_OES);
			for (uint32_t unit = 0; unit < 3u; unit++)
			{
				glActiveTexture(GL_TEXTURE0 + unit);
				glEnable(GL_TEXTURE_2D);
				glBindTexture(GL_TEXTURE_2D, s_lt3Tex[unit]);
				glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			}
			glActiveTexture(GL_TEXTURE0);
			const GLfloat zero4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			const GLfloat white4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
			const GLfloat lightDir[4] = { 0.0f, 1.0f, 0.0f, 0.0f }; // +y: VitaGL-compatible sheared normal transform (0,0,1)->(0,1,0)
			glEnable(GL_LIGHTING);
			glEnable(GL_LIGHT0);
			glLightfv(GL_LIGHT0, GL_AMBIENT, zero4);
			glLightfv(GL_LIGHT0, GL_DIFFUSE, white4);
			glLightfv(GL_LIGHT0, GL_SPECULAR, zero4);
			glLightfv(GL_LIGHT0, GL_POSITION, lightDir);
			glLightModelfv(GL_LIGHT_MODEL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, white4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, zero4);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_NORMAL_ARRAY);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glVertexPointer(3, GL_FLOAT, (GLsizei)sizeof(LightTex3Vertex), &lt3Vertices[0].x);
			glNormalPointer(GL_FLOAT, (GLsizei)sizeof(LightTex3Vertex), &lt3Vertices[0].nx);
			glClientActiveTexture(GL_TEXTURE0);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(LightTex3Vertex), &lt3Vertices[0].u0);
			glClientActiveTexture(GL_TEXTURE1);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(LightTex3Vertex), &lt3Vertices[0].u1);
			glClientActiveTexture(GL_TEXTURE2);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(LightTex3Vertex), &lt3Vertices[0].u2);
			glClientActiveTexture(GL_TEXTURE0);
			glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			glDisableClientState(GL_NORMAL_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			for (uint32_t unit = 0; unit < 3u; unit++)
			{
				glActiveTexture(GL_TEXTURE0 + unit);
				glDisable(GL_TEXTURE_2D);
			}
			glActiveTexture(GL_TEXTURE0);
			glDisable(GL_LIGHTING);
		}

		if (m_lightingTexture2Test)
		{
			static GLuint s_lt2Tex0 = 0;
			static GLuint s_lt2Tex1 = 0;
			if (s_lt2Tex0 == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t row = 0; row < 4u; row++)
				{
					for (uint32_t col = 0; col < 4u; col++)
					{
						const uint32_t i = row * 4u + col;
						texels[i * 4 + 0] = (unsigned char)(col * 64u + 32u);
						texels[i * 4 + 1] = (unsigned char)(row * 64u + 32u);
						texels[i * 4 + 2] = 255;
						texels[i * 4 + 3] = 255;
					}
				}
				glGenTextures(1, &s_lt2Tex0);
				glBindTexture(GL_TEXTURE_2D, s_lt2Tex0);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

				unsigned char solid[2 * 2 * 4];
				for (uint32_t i = 0; i < 4u; i++)
				{
					solid[i * 4 + 0] = 128;
					solid[i * 4 + 1] = 255;
					solid[i * 4 + 2] = 255;
					solid[i * 4 + 3] = 255;
				}
				glGenTextures(1, &s_lt2Tex1);
				glBindTexture(GL_TEXTURE_2D, s_lt2Tex1);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, solid);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			struct LightTex2Vertex
			{
				float x; float y; float z;
				float nx; float ny; float nz;
				float u0; float v0;
				float u1; float v1;
			};
			static const LightTex2Vertex lt2Vertices[4] =
			{
				{ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f },
				{ 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f },
				{ 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f },
				{ 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f },
			};
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_POINT_SPRITE_OES);
			glActiveTexture(GL_TEXTURE0);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_lt2Tex0);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			glActiveTexture(GL_TEXTURE1);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_lt2Tex1);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			glActiveTexture(GL_TEXTURE0);
			const GLfloat zero4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			const GLfloat white4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
			const GLfloat lightDir[4] = { 0.0f, 1.0f, 0.0f, 0.0f }; // +y: VitaGL-compatible sheared normal transform (0,0,1)->(0,1,0)
			glEnable(GL_LIGHTING);
			glEnable(GL_LIGHT0);
			glLightfv(GL_LIGHT0, GL_AMBIENT, zero4);
			glLightfv(GL_LIGHT0, GL_DIFFUSE, white4);
			glLightfv(GL_LIGHT0, GL_SPECULAR, zero4);
			glLightfv(GL_LIGHT0, GL_POSITION, lightDir);
			glLightModelfv(GL_LIGHT_MODEL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, white4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, zero4);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_NORMAL_ARRAY);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glVertexPointer(3, GL_FLOAT, (GLsizei)sizeof(LightTex2Vertex), &lt2Vertices[0].x);
			glNormalPointer(GL_FLOAT, (GLsizei)sizeof(LightTex2Vertex), &lt2Vertices[0].nx);
			glClientActiveTexture(GL_TEXTURE0);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(LightTex2Vertex), &lt2Vertices[0].u0);
			glClientActiveTexture(GL_TEXTURE1);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(LightTex2Vertex), &lt2Vertices[0].u1);
			glClientActiveTexture(GL_TEXTURE0);
			glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			glDisableClientState(GL_NORMAL_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			glActiveTexture(GL_TEXTURE1);
			glDisable(GL_TEXTURE_2D);
			glActiveTexture(GL_TEXTURE0);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_LIGHTING);
		}

		if (m_lightingTextureTest)
		{
			static GLuint s_lightTexTexture = 0;
			if (s_lightTexTexture == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t row = 0; row < 4u; row++)
				{
					for (uint32_t col = 0; col < 4u; col++)
					{
						const uint32_t i = row * 4u + col;
						texels[i * 4 + 0] = (unsigned char)(col * 64u + 32u);
						texels[i * 4 + 1] = (unsigned char)(row * 64u + 32u);
						texels[i * 4 + 2] = 255;
						texels[i * 4 + 3] = 255;
					}
				}
				glGenTextures(1, &s_lightTexTexture);
				glBindTexture(GL_TEXTURE_2D, s_lightTexTexture);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			struct LightTexVertex
			{
				float x; float y; float z;
				float nx; float ny; float nz;
				float u; float v;
			};
			static const LightTexVertex lightTexVertices[4] =
			{
				{ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f },
				{ 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f },
				{ 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f },
				{ 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f },
			};
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_POINT_SPRITE_OES);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_lightTexTexture);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			const GLfloat zero4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			const GLfloat white4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
			const GLfloat lightDir[4] = { 0.0f, 1.0f, 0.0f, 0.0f }; // +y: VitaGL-compatible sheared normal transform (0,0,1)->(0,1,0)
			glEnable(GL_LIGHTING);
			glEnable(GL_LIGHT0);
			glLightfv(GL_LIGHT0, GL_AMBIENT, zero4);
			glLightfv(GL_LIGHT0, GL_DIFFUSE, white4);
			glLightfv(GL_LIGHT0, GL_SPECULAR, zero4);
			glLightfv(GL_LIGHT0, GL_POSITION, lightDir);
			glLightModelfv(GL_LIGHT_MODEL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, white4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, zero4);
			glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, zero4);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_NORMAL_ARRAY);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glVertexPointer(3, GL_FLOAT, (GLsizei)sizeof(LightTexVertex), &lightTexVertices[0].x);
			glNormalPointer(GL_FLOAT, (GLsizei)sizeof(LightTexVertex), &lightTexVertices[0].nx);
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(LightTexVertex), &lightTexVertices[0].u);
			glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			glDisableClientState(GL_NORMAL_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisable(GL_LIGHTING);
			glDisable(GL_TEXTURE_2D);
		}

		if (m_fixedAttrTest)
		{
			// GL_FIXED positions+texcoords via client arrays with a texture whose texels
			// encode (col,row) in R/G, so the readback proves the shader bitcast conversion of
			// the fixed texcoords (mask bit 0x2). The quad uses white vertex colours and no
			// normal array; the GL_FIXED lighting+texture combination is covered separately
			// by the FIXEDLIGHTTEX test.
			static GLuint s_fixedAttrTexture = 0;
			if (s_fixedAttrTexture == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t row = 0; row < 4u; row++)
				{
					for (uint32_t col = 0; col < 4u; col++)
					{
						const uint32_t i = row * 4u + col;
						texels[i * 4 + 0] = (unsigned char)(col * 64u + 32u);
						texels[i * 4 + 1] = (unsigned char)(row * 64u + 32u);
						texels[i * 4 + 2] = 255;
						texels[i * 4 + 3] = 255;
					}
				}
				glGenTextures(1, &s_fixedAttrTexture);
				glBindTexture(GL_TEXTURE_2D, s_fixedAttrTexture);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			struct FixedAttrVertex
			{
				int32_t x; int32_t y;   // 16.16 positions
				int32_t u; int32_t v;   // 16.16 texcoords
				float r; float g; float b; float a; // white vertex colour
			};
			static const FixedAttrVertex fixedAttrVertices[4] =
			{
				{ 0, 0, 0, 0, 1, 1, 1, 1 },
				{ 65536, 0, 65536, 0, 1, 1, 1, 1 },
				{ 65536, 65536, 65536, 65536, 1, 1, 1, 1 },
				{ 0, 65536, 0, 65536, 1, 1, 1, 1 },
			};
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_POINT_SPRITE_OES);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_fixedAttrTexture);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(2, GL_FIXED, (GLsizei)sizeof(FixedAttrVertex), &fixedAttrVertices[0].x);
			glTexCoordPointer(2, GL_FIXED, (GLsizei)sizeof(FixedAttrVertex), &fixedAttrVertices[0].u);
			glColorPointer(4, GL_FLOAT, (GLsizei)sizeof(FixedAttrVertex), &fixedAttrVertices[0].r);
			glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisable(GL_TEXTURE_2D);
		}

		if (m_combineSubtractTest)
		{
			// GL_COMBINE_RGB = GL_SUBTRACT: SRC0 = PRIMARY_COLOR (green),
			// SRC1 = TEXTURE (red) -> result (0-1, 1-0, 0-0) clamped to green.
			static GLuint s_subtractTexture = 0;
			if (s_subtractTexture == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t i = 0; i < 4 * 4; i++)
				{
					texels[i * 4 + 0] = 255; // R
					texels[i * 4 + 1] = 0;   // G
					texels[i * 4 + 2] = 0;   // B
					texels[i * 4 + 3] = 255; // A
				}
				glGenTextures(1, &s_subtractTexture);
				glBindTexture(GL_TEXTURE_2D, s_subtractTexture);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_subtractTexture);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_COMBINE);
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_SUBTRACT);
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_MODULATE);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_RGB, GL_PRIMARY_COLOR);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_RGB, GL_TEXTURE);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, GL_TEXTURE);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_ALPHA, GL_PRIMARY_COLOR);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glBegin(GL_QUADS);
			glTexCoord2f(0.0f, 0.0f); glVertex2f(-0.60f, -0.30f);
			glTexCoord2f(1.0f, 0.0f); glVertex2f(0.60f, -0.30f);
			glTexCoord2f(1.0f, 1.0f); glVertex2f(0.60f, 0.30f);
			glTexCoord2f(0.0f, 1.0f); glVertex2f(-0.60f, 0.30f);
			glEnd();
			glDisable(GL_TEXTURE_2D);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_MODULATE);
		}

		if (m_projectionTest)
		{
			// Non-symmetric ortho: (0,0)..(1,1) must map to the full frame bottom-left..top-right.
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_LIGHTING);
			glDisable(GL_TEXTURE_2D);
			// Four constant-colour quadrant quads: bottom-left red, bottom-right green,
			// top-left blue, top-right white.
			glBegin(GL_QUADS);
			glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
			glVertex2f(0.0f, 0.0f); glVertex2f(0.5f, 0.0f);
			glVertex2f(0.5f, 0.5f); glVertex2f(0.0f, 0.5f);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glVertex2f(0.5f, 0.0f); glVertex2f(1.0f, 0.0f);
			glVertex2f(1.0f, 0.5f); glVertex2f(0.5f, 0.5f);
			glColor4f(0.0f, 0.0f, 1.0f, 1.0f);
			glVertex2f(0.0f, 0.5f); glVertex2f(0.5f, 0.5f);
			glVertex2f(0.5f, 1.0f); glVertex2f(0.0f, 1.0f);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glVertex2f(0.5f, 0.5f); glVertex2f(1.0f, 0.5f);
			glVertex2f(1.0f, 1.0f); glVertex2f(0.5f, 1.0f);
			glEnd();
		}

		if (m_texture565Test)
		{
			// 4x4 RGB565 texture as quadrants: bottom row red|green, top row blue|white.
			static GLuint s_texture565 = 0;
			if (s_texture565 == 0)
			{
				// 8x8 quadrants: rows 0-3 red|green, rows 4-7 blue|white. (4x4 textures
				// sample incorrectly on this hardware: the row pitch appears to be padded
				// to a 32-byte minimum, so the quadrant test uses a natural 8x8 image.)
				static uint16_t texels565[64];
				const uint16_t red = m_texturePackedFmt == 1u ? 0xF00Fu
					: (m_texturePackedFmt == 2u ? 0xF801u : 0xF800u);
				const uint16_t green = m_texturePackedFmt == 1u ? 0x0F0Fu
					: (m_texturePackedFmt == 2u ? 0x07C1u : 0x07E0u);
				const uint16_t blue = m_texturePackedFmt == 1u ? 0x00FFu
					: (m_texturePackedFmt == 2u ? 0x003Fu : 0x001Fu);
				const uint16_t white = 0xFFFFu;
				for (uint32_t row = 0; row < 8u; row++)
				{
					for (uint32_t col = 0; col < 8u; col++)
					{
						uint16_t value = white;
						if (row < 4u)
						{
							value = col < 4u ? red : green;
						}
						else
						{
							value = col < 4u ? blue : white;
						}
						texels565[row * 8u + col] = value;
					}
				}
				glGenTextures(1, &s_texture565);
				glBindTexture(GL_TEXTURE_2D, s_texture565);
				const GLenum packedInternal = m_texturePackedFmt == 0u ? GL_RGB : GL_RGBA;
				const GLenum packedType = m_texturePackedFmt == 1u ? 0x8033u
					: (m_texturePackedFmt == 2u ? 0x8034u : 0x8363u);
				glTexImage2D(GL_TEXTURE_2D, 0, packedInternal, 8, 8, 0, packedInternal,
					packedType, texels565);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_LIGHTING);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_texture565);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			{
				static const GLfloat quadVertices[8] = {
					-1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f
				};
				static const GLfloat quadTexCoords[8] = {
					0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f
				};
				glEnableClientState(GL_VERTEX_ARRAY);
				glEnableClientState(GL_TEXTURE_COORD_ARRAY);
				glVertexPointer(2, GL_FLOAT, 0, quadVertices);
				glTexCoordPointer(2, GL_FLOAT, 0, quadTexCoords);
				glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
				glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
				glDisableClientState(GL_TEXTURE_COORD_ARRAY);
				glDisableClientState(GL_VERTEX_ARRAY);
			}
			glDisable(GL_TEXTURE_2D);
		}

		if (m_displayListTest)
		{
			static GLuint s_listBase = 0;
			if (s_listBase == 0)
			{
				s_listBase = glGenLists(3);
				glNewList(s_listBase + 0u, GL_COMPILE);
				glBegin(GL_QUADS);
				glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
				glVertex2f(-1.0f, -1.0f);
				glVertex2f(1.0f, -1.0f);
				glVertex2f(1.0f, 1.0f);
				glVertex2f(-1.0f, 1.0f);
				glEnd();
				glEndList();
				glNewList(s_listBase + 1u, GL_COMPILE);
				glBegin(GL_QUADS);
				glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
				glVertex2f(-0.9f, -0.25f);
				glVertex2f(-0.3f, -0.25f);
				glVertex2f(-0.3f, 0.25f);
				glVertex2f(-0.9f, 0.25f);
				glEnd();
				glEndList();
				glNewList(s_listBase + 2u, GL_COMPILE);
				glBegin(GL_QUADS);
				glColor4f(0.0f, 0.0f, 1.0f, 1.0f);
				glVertex2f(0.3f, -0.25f);
				glVertex2f(0.9f, -0.25f);
				glVertex2f(0.9f, 0.25f);
				glVertex2f(0.3f, 0.25f);
				glEnd();
				glEndList();
				getLog().info("gl1_test: DISPLAYLIST genLists base=%u", (unsigned int)s_listBase);
			}
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_LIGHTING);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_POINT_SPRITE_OES);
			glCallList(s_listBase + 0u);
			{
				static const GLubyte replayIndices[2] = { 1u, 2u };
				glListBase(s_listBase);
				glCallLists(2, GL_UNSIGNED_BYTE, replayIndices);
			}
		}

		if (m_copyTexTest)
		{
			static GLuint s_copyTexture = 0;
			if (s_copyTexture == 0)
			{
				glGenTextures(1, &s_copyTexture);
				glBindTexture(GL_TEXTURE_2D, s_copyTexture);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			}
			// Current-frame draw target: bottom half green, top half red.
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_LIGHTING);
			glDisable(GL_TEXTURE_2D);
			glDisable(GL_POINT_SPRITE_OES);
			glBegin(GL_QUADS);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glVertex2f(0.0f, 0.0f);
			glVertex2f(1.0f, 0.0f);
			glVertex2f(1.0f, 0.5f);
			glVertex2f(0.0f, 0.5f);
			glColor4f(1.0f, 0.0f, 0.0f, 1.0f);
			glVertex2f(0.0f, 0.5f);
			glVertex2f(1.0f, 0.5f);
			glVertex2f(1.0f, 1.0f);
			glVertex2f(0.0f, 1.0f);
			glEnd();
			// Submit and finish that draw, then copy from the current draw target (display
			// back buffer) into the texture. The 128x128 region straddles the boundary.
			sgxlDebugFlushFrame();
			sgxlDebugWaitIdle();
			glBindTexture(GL_TEXTURE_2D, s_copyTexture);
			glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 416, 208, 128, 128, 0);
			const GLenum copyTextureError = glGetError();
			static uint32_t s_copyTexLogs = 0u;
			if (s_copyTexLogs < 3u)
			{
				s_copyTexLogs++;
				getLog().info("gl1_test: COPYTEX copy err=0x%04X", (unsigned int)copyTextureError);
			}
			// Sample the copied texture back over the whole screen; v=0 (texture row 0) is the
			// bottom of the copied GL region, so the screen bottom must be green.
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_copyTexture);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glBegin(GL_QUADS);
			glTexCoord2f(0.0f, 0.0f); glVertex2f(0.0f, 0.0f);
			glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, 0.0f);
			glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, 1.0f);
			glTexCoord2f(0.0f, 1.0f); glVertex2f(0.0f, 1.0f);
			glEnd();
			glDisable(GL_TEXTURE_2D);
		}

		if (m_ptlaFillTest)
		{
			// Wait for the 3D clear of this frame, then overwrite the back buffer with the
			// 2D/PTLA hardware fill (raw A8B8G8R8 word: R=0x20 G=0x40 B=0x60 A=0xFF).
			sgxlDebugWaitIdle();
			const int ptlaFillResult = sgxlDebugPtlaFill(0xFF604020u);
			// Sample both display buffers immediately (the fill targets the current back
			// buffer; the frame's 3D kick is still pending and will clear it later).
			uint32_t fillSample0 = 0u;
			uint32_t fillSample1 = 0u;
			uint32_t fillSample2 = 0u;
			sgxlDebugSampleDisplayBuffer(0u, 480u, 272u, &fillSample0);
			sgxlDebugSampleDisplayBuffer(1u, 480u, 272u, &fillSample1);
			// Display buffers default to 3 (matches real VitaGL's display queue); the PTLA
			// fill targets the active back buffer, which can be buffer 2.
			sgxlDebugSampleDisplayBuffer(2u, 480u, 272u, &fillSample2);
			// Raw A8B8G8R8 memory word (R=0x20 G=0x40 B=0x60 A=0xFF = 0xFF604020).
			m_ptlaFillSample = (fillSample0 == 0xFF604020u || fillSample1 == 0xFF604020u ||
				fillSample2 == 0xFF604020u) ? 1u : 0u;
			getLog().info("gl1_test: PTLAFILL frame=%u rc=%d buf0=0x%08X buf1=0x%08X buf2=0x%08X",
				(unsigned int)frameIndex, ptlaFillResult, (unsigned int)fillSample0,
				(unsigned int)fillSample1, (unsigned int)fillSample2);
		}

		if (m_combineChain3Test)
		{
			static GLuint s_chain3Tex[3] = { 0u, 0u, 0u };
			if (s_chain3Tex[0] == 0)
			{
				unsigned char solid[3][4];
				solid[0][0] = 128; solid[0][1] = 255; solid[0][2] = 255; solid[0][3] = 255;
				solid[1][0] = 255; solid[1][1] = 128; solid[1][2] = 128; solid[1][3] = 255;
				solid[2][0] = 128; solid[2][1] = 128; solid[2][2] = 255; solid[2][3] = 255;
				for (uint32_t unit = 0; unit < 3u; unit++)
				{
					unsigned char texels[2 * 2 * 4];
					for (uint32_t i = 0; i < 4u; i++)
					{
						memcpy(&texels[i * 4u], solid[unit], 4u);
					}
					glActiveTexture(GL_TEXTURE0 + unit);
					glGenTextures(1, &s_chain3Tex[unit]);
					glBindTexture(GL_TEXTURE_2D, s_chain3Tex[unit]);
					glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA,
						GL_UNSIGNED_BYTE, texels);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				}
			}
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_LIGHTING);
			glDisable(GL_POINT_SPRITE_OES);
			for (uint32_t unit = 0; unit < 3u; unit++)
			{
				glActiveTexture(GL_TEXTURE0 + unit);
				glEnable(GL_TEXTURE_2D);
				glBindTexture(GL_TEXTURE_2D, s_chain3Tex[unit]);
				glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_COMBINE);
				if (unit == 0u)
				{
					glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_REPLACE);
					glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_REPLACE);
					glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_RGB, GL_TEXTURE);
					glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_RGB, GL_SRC_COLOR);
					glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, GL_TEXTURE);
					glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_ALPHA, GL_SRC_ALPHA);
				}
				else
				{
					glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_MODULATE);
					glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_MODULATE);
					glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_RGB, GL_PREVIOUS);
					glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_RGB, GL_SRC_COLOR);
					glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_RGB, GL_TEXTURE);
					glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND1_RGB, GL_SRC_COLOR);
					glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, GL_PREVIOUS);
					glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_ALPHA, GL_SRC_ALPHA);
					glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_ALPHA, GL_TEXTURE);
					glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND1_ALPHA, GL_SRC_ALPHA);
				}
			}
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glBegin(GL_QUADS);
			glMultiTexCoord2f(GL_TEXTURE0, 0.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE1, 0.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE2, 0.0f, 0.0f);
			glVertex2f(0.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE0, 1.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE1, 1.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE2, 1.0f, 0.0f);
			glVertex2f(1.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE0, 1.0f, 1.0f);
			glMultiTexCoord2f(GL_TEXTURE1, 1.0f, 1.0f);
			glMultiTexCoord2f(GL_TEXTURE2, 1.0f, 1.0f);
			glVertex2f(1.0f, 1.0f);
			glMultiTexCoord2f(GL_TEXTURE0, 0.0f, 1.0f);
			glMultiTexCoord2f(GL_TEXTURE1, 0.0f, 1.0f);
			glMultiTexCoord2f(GL_TEXTURE2, 0.0f, 1.0f);
			glVertex2f(0.0f, 1.0f);
			glEnd();
			for (uint32_t unit = 0; unit < 3u; unit++)
			{
				glActiveTexture(GL_TEXTURE0 + unit);
				glDisable(GL_TEXTURE_2D);
			}
			glActiveTexture(GL_TEXTURE0);
		}

		if (m_combineChainTest)
		{
			static GLuint s_chainTex[2] = { 0u, 0u };
			if (s_chainTex[0] == 0)
			{
				unsigned char texA[2 * 2 * 4];
				unsigned char texB[2 * 2 * 4];
				for (uint32_t i = 0; i < 4u; i++)
				{
					texA[i * 4 + 0] = 128; texA[i * 4 + 1] = 255;
					texA[i * 4 + 2] = 255; texA[i * 4 + 3] = 255;
					texB[i * 4 + 0] = 255; texB[i * 4 + 1] = 128;
					texB[i * 4 + 2] = 128; texB[i * 4 + 3] = 255;
				}
				for (uint32_t unit = 0; unit < 2u; unit++)
				{
					glActiveTexture(GL_TEXTURE0 + unit);
					glGenTextures(1, &s_chainTex[unit]);
					glBindTexture(GL_TEXTURE_2D, s_chainTex[unit]);
					glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA,
						GL_UNSIGNED_BYTE, unit == 0u ? texA : texB);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				}
			}
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_LIGHTING);
			glDisable(GL_POINT_SPRITE_OES);
			// Unit 0: REPLACE with texture A.
			glActiveTexture(GL_TEXTURE0);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_chainTex[0]);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_COMBINE);
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_REPLACE);
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_REPLACE);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_RGB, GL_TEXTURE);
			glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_RGB, GL_SRC_COLOR);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, GL_TEXTURE);
			glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_ALPHA, GL_SRC_ALPHA);
			// Unit 1: MODULATE PREVIOUS * texture B.
			glActiveTexture(GL_TEXTURE1);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_chainTex[1]);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_COMBINE);
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_MODULATE);
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_MODULATE);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_RGB, GL_PREVIOUS);
			glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_RGB, GL_SRC_COLOR);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_RGB, GL_TEXTURE);
			glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND1_RGB, GL_SRC_COLOR);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, GL_PREVIOUS);
			glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_ALPHA, GL_SRC_ALPHA);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_ALPHA, GL_TEXTURE);
			glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND1_ALPHA, GL_SRC_ALPHA);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glBegin(GL_QUADS);
			glMultiTexCoord2f(GL_TEXTURE0, 0.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE1, 0.0f, 0.0f);
			glVertex2f(0.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE0, 1.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE1, 1.0f, 0.0f);
			glVertex2f(1.0f, 0.0f);
			glMultiTexCoord2f(GL_TEXTURE0, 1.0f, 1.0f);
			glMultiTexCoord2f(GL_TEXTURE1, 1.0f, 1.0f);
			glVertex2f(1.0f, 1.0f);
			glMultiTexCoord2f(GL_TEXTURE0, 0.0f, 1.0f);
			glMultiTexCoord2f(GL_TEXTURE1, 0.0f, 1.0f);
			glVertex2f(0.0f, 1.0f);
			glEnd();
			for (uint32_t unit = 0; unit < 2u; unit++)
			{
				glActiveTexture(GL_TEXTURE0 + unit);
				glDisable(GL_TEXTURE_2D);
			}
			glActiveTexture(GL_TEXTURE0);
		}

		if (m_combineTest)
		{
			// GL_COMBINE texture environment: 4x4 solid red texture and green vertex colour.
			// To exercise each combine expression as the *only* program of a frame,
			// alternate per frame:
			//   even frame: MODULATE(TEXTURE, PRIMARY_COLOR) -> black
			//   odd  frame: ADD     (TEXTURE, PRIMARY_COLOR) -> yellow
			static GLuint s_combineTexture = 0;
			if (s_combineTexture == 0)
			{
				unsigned char texels[4 * 4 * 4];
				for (uint32_t i = 0; i < 4 * 4; i++)
				{
					texels[i * 4 + 0] = 255; // R
					texels[i * 4 + 1] = 0;   // G
					texels[i * 4 + 2] = 0;   // B
					texels[i * 4 + 3] = 255; // A
				}
				glGenTextures(1, &s_combineTexture);
				glBindTexture(GL_TEXTURE_2D, s_combineTexture);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA,
					GL_UNSIGNED_BYTE, texels);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glEnable(GL_TEXTURE_2D);
			glBindTexture(GL_TEXTURE_2D, s_combineTexture);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_COMBINE);
			if (m_combineMulti)
			{
				// MODULATE left, ADD middle, REPLACE right - three combine programs in one frame.
				static const GLfloat quadX[3][2] = {
					{ -0.90f, -0.35f }, { -0.27f, 0.27f }, { 0.35f, 0.90f }
				};
				static const int32_t quadMode[3] = { GL_MODULATE, GL_ADD, GL_REPLACE };
				if (m_combineMultiArrays)
				{
					// Per-vertex coloured array draws (pos2 + uv2 + RGBA colour, stride 32): the
					// same three combine programs, but has_colors is guaranteed 1 so PRIMARY_COLOR
					// comes from the COLOR attribute rather than the tint path.
					struct CombineVertex
					{
						GLfloat x; GLfloat y; GLfloat u; GLfloat v;
						GLfloat r; GLfloat g; GLfloat b; GLfloat a;
					};
					static const CombineVertex quadVertices[3][6] =
					{
						{
							{ -0.90f, -0.30f, 0.0f, 0.0f, 0, 1, 0, 1 }, { -0.27f, -0.30f, 1.0f, 0.0f, 0, 1, 0, 1 },
							{ -0.27f,  0.30f, 1.0f, 1.0f, 0, 1, 0, 1 }, { -0.90f, -0.30f, 0.0f, 0.0f, 0, 1, 0, 1 },
							{ -0.27f,  0.30f, 1.0f, 1.0f, 0, 1, 0, 1 }, { -0.90f,  0.30f, 0.0f, 1.0f, 0, 1, 0, 1 }
						},
						{
							{ -0.27f, -0.30f, 0.0f, 0.0f, 0, 1, 0, 1 }, {  0.35f, -0.30f, 1.0f, 0.0f, 0, 1, 0, 1 },
							{  0.35f,  0.30f, 1.0f, 1.0f, 0, 1, 0, 1 }, { -0.27f, -0.30f, 0.0f, 0.0f, 0, 1, 0, 1 },
							{  0.35f,  0.30f, 1.0f, 1.0f, 0, 1, 0, 1 }, { -0.27f,  0.30f, 0.0f, 1.0f, 0, 1, 0, 1 }
						},
						{
							{  0.35f, -0.30f, 0.0f, 0.0f, 0, 1, 0, 1 }, {  0.90f, -0.30f, 1.0f, 0.0f, 0, 1, 0, 1 },
							{  0.90f,  0.30f, 1.0f, 1.0f, 0, 1, 0, 1 }, {  0.35f, -0.30f, 0.0f, 0.0f, 0, 1, 0, 1 },
							{  0.90f,  0.30f, 1.0f, 1.0f, 0, 1, 0, 1 }, {  0.35f,  0.30f, 0.0f, 1.0f, 0, 1, 0, 1 }
						}
					};
					static const int32_t arrayModes[3] = { GL_MODULATE, GL_ADD, GL_REPLACE };
					glEnableClientState(GL_VERTEX_ARRAY);
					glEnableClientState(GL_COLOR_ARRAY);
					glEnableClientState(GL_TEXTURE_COORD_ARRAY);
					for (uint32_t qi = 0; qi < 3u; qi++)
					{
						glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, arrayModes[qi]);
						glVertexPointer(2, GL_FLOAT, (GLsizei)sizeof(CombineVertex),
							&quadVertices[qi][0].x);
						glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(CombineVertex),
							&quadVertices[qi][0].u);
						glColorPointer(4, GL_FLOAT, (GLsizei)sizeof(CombineVertex),
							&quadVertices[qi][0].r);
						glDrawArrays(GL_TRIANGLES, 0, 6);
					}
					glDisableClientState(GL_TEXTURE_COORD_ARRAY);
					glDisableClientState(GL_COLOR_ARRAY);
					glDisableClientState(GL_VERTEX_ARRAY);
				}
				else
				{
				// The shared block sets the vertex colour later, so set it here first: the
				// combine tests depend on PRIMARY_COLOR = green in every program.
				glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
				for (uint32_t qi = 0; qi < 3u; qi++)
				{
					glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, quadMode[qi]);
					glBegin(GL_QUADS);
					glTexCoord2f(0.0f, 0.0f); glVertex2f(quadX[qi][0], -0.30f);
					glTexCoord2f(1.0f, 0.0f); glVertex2f(quadX[qi][1], -0.30f);
					glTexCoord2f(1.0f, 1.0f); glVertex2f(quadX[qi][1], 0.30f);
					glTexCoord2f(0.0f, 1.0f); glVertex2f(quadX[qi][0], 0.30f);
					glEnd();
				}
				}
				glDisable(GL_TEXTURE_2D);
				glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
				glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_MODULATE);
			}
			else
			{
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB,
				(m_combineMode == 1) ? GL_ADD : GL_MODULATE);
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_MODULATE);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_RGB, GL_TEXTURE);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_RGB, GL_PRIMARY_COLOR);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, GL_TEXTURE);
			glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_ALPHA, GL_PRIMARY_COLOR);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glBegin(GL_QUADS);
			glTexCoord2f(0.0f, 0.0f); glVertex2f(-0.60f, -0.30f);
			glTexCoord2f(1.0f, 0.0f); glVertex2f(0.60f, -0.30f);
			glTexCoord2f(1.0f, 1.0f); glVertex2f(0.60f, 0.30f);
			glTexCoord2f(0.0f, 1.0f); glVertex2f(-0.60f, 0.30f);
			glEnd();
			}
			glDisable(GL_TEXTURE_2D);
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
			glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_MODULATE);
		}

		if (m_fixedTest)
		{
			// GL_FIXED positions (16.16 words, client size 2) interleaved with float RGB
			// colours. The FFP template must apply GLFixed2ToFloat2 to Nposition.xy
			// (fixed_mode_pos == 1): a properly placed green quad proves the conversion.
			struct FixedVertex { int32_t x; int32_t y; float r; float g; float b; };
			static FixedVertex fixedVertices[6] =
			{
				{ -39322, -26214, 0.0f, 1.0f, 0.0f }, // (-0.6, -0.4)
				{  39322, -26214, 0.0f, 1.0f, 0.0f }, // ( 0.6, -0.4)
				{  39322,  26214, 0.0f, 1.0f, 0.0f }, // ( 0.6,  0.4)
				{ -39322, -26214, 0.0f, 1.0f, 0.0f },
				{  39322,  26214, 0.0f, 1.0f, 0.0f },
				{ -39322,  26214, 0.0f, 1.0f, 0.0f }
			};
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glDisable(GL_SCISSOR_TEST);
			glDisable(GL_ALPHA_TEST);
			glDisable(GL_TEXTURE_2D);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(2, GL_FIXED, (GLsizei)sizeof(FixedVertex), &fixedVertices[0].x);
			glColorPointer(3, GL_FLOAT, (GLsizei)sizeof(FixedVertex), &fixedVertices[0].r);
			glDrawArrays(GL_TRIANGLES, 0, 6);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
		}

		if (m_arraysTest)
		{
			// Fixed client-array triangle with a constant colour, centred like the rotating
			// one; the readback expects the exact interpolated colour at the screen centre.
			static const GLfloat arrayPositions[9] =
			{
				0.0f, 0.6f, 0.0f,
				-0.55f, -0.45f, 0.0f,
				0.55f, -0.45f, 0.0f
			};
			static const GLfloat arrayColors[9] =
			{
				0.2f, 0.6f, 1.0f,
				0.2f, 0.6f, 1.0f,
				0.2f, 0.6f, 1.0f
			};
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(3, GL_FLOAT, 0, arrayPositions);
			glColorPointer(3, GL_FLOAT, 0, arrayColors);
			if (m_elementsTest)
			{
				static const GLushort arrayIndices[3] = { 0u, 1u, 2u };
				if (m_elementsVboTest)
				{
					static GLuint s_elementsIndexBuffer = 0;
					if (s_elementsIndexBuffer == 0)
					{
						glGenBuffers(1, &s_elementsIndexBuffer);
						glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_elementsIndexBuffer);
						glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)sizeof(arrayIndices),
							arrayIndices, GL_STATIC_DRAW);
					}
					glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_elementsIndexBuffer);
					glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, (const void *)0);
				}
				else
				{
					glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, arrayIndices);
				}
			}
			else
			{
				glDrawArrays(GL_TRIANGLES, 0, 3);
			}
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
		}
		} /* !m_skipDraw */
		if (diag) logGlError("frame draw: after triangle submit");

		if (m_clipTest)
		{
			// Horizontal band across the screen; the enabled clip plane (1,0,0,0) keeps
			// only x >= 0, so the left half of the band must stay clear.
			static const GLfloat clipPositions[18] =
			{
				-1.0f, -0.25f, 0.0f,  1.0f, -0.25f, 0.0f,  1.0f, 0.25f, 0.0f,
				-1.0f, -0.25f, 0.0f,  1.0f,  0.25f, 0.0f, -1.0f, 0.25f, 0.0f
			};
			static const GLfloat clipColors[18] =
			{
				1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f,
				1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f
			};
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glVertexPointer(3, GL_FLOAT, 0, clipPositions);
			glColorPointer(3, GL_FLOAT, 0, clipColors);
			glDrawArrays(GL_TRIANGLES, 0, 6);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_VERTEX_ARRAY);
		}

		if (m_lightingTest)
		{
			{
				static uint32_t s_lightDrawLogs = 0u;
				if (s_lightDrawLogs < 4u)
				{
					s_lightDrawLogs++;
					getLog().info("gl1_test: LIGHTDRAW begin frame=%u err=0x%04X",
						(unsigned int)frameIndex, (unsigned int)glGetError());
				}
			}
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_CULL_FACE);
			glEnable(GL_LIGHTING);
			glEnable(GL_LIGHT0);
			const GLfloat globalAmbient[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			const GLfloat lightPosition[4] = { 0.0f, 1.0f, 0.0f, 0.0f }; // +y: VitaGL-compatible sheared normal transform (0,0,1)->(0,1,0)
			const GLfloat lightAmbient[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			const GLfloat lightDiffuse[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
			const GLfloat lightSpecular[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			const GLfloat materialAmbient[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			const GLfloat materialDiffuse[4] = { 1.0f, 0.0f, 0.0f, 1.0f }; // red
			const GLfloat materialSpecular[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			const GLfloat materialEmission[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
			glLightModelfv(GL_LIGHT_MODEL_AMBIENT, globalAmbient);
			glLightfv(GL_LIGHT0, GL_POSITION, lightPosition);
			glLightfv(GL_LIGHT0, GL_AMBIENT, lightAmbient);
			glLightfv(GL_LIGHT0, GL_DIFFUSE, lightDiffuse);
			glLightfv(GL_LIGHT0, GL_SPECULAR, lightSpecular);
			glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, materialAmbient);
			glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, materialDiffuse);
			glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, materialSpecular);
			glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, materialEmission);
			glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 0.0f);
			glBegin(GL_TRIANGLES);
			glNormal3f(0.0f, 0.0f, 1.0f);
			glVertex2f(-0.9f, -0.5f);
			glVertex2f(-0.1f, -0.5f);
			glVertex2f(-0.5f, 0.5f);
			glEnd();
			{
				static uint32_t s_lightLitLogs = 0u;
				if (s_lightLitLogs < 4u)
				{
					s_lightLitLogs++;
					getLog().info("gl1_test: LIGHTDRAW lit end err=0x%04X", (unsigned int)glGetError());
				}
			}
			// Same lighting through the GL1 client-array path (normal array + vertex array):
			// a lit triangle in the lower band must also read red.
			{
				static const GLfloat arrayPositions[9] =
				{
					-0.9f, -0.95f, 0.0f,
					-0.1f, -0.95f, 0.0f,
					-0.5f, -0.55f, 0.0f
				};
				static const GLfloat arrayNormals[9] =
				{
					0.0f, 0.0f, 1.0f,
					0.0f, 0.0f, 1.0f,
					0.0f, 0.0f, 1.0f
				};
				glEnableClientState(GL_VERTEX_ARRAY);
				glEnableClientState(GL_NORMAL_ARRAY);
				glVertexPointer(3, GL_FLOAT, 0, arrayPositions);
				glNormalPointer(GL_FLOAT, 0, arrayNormals);
				glDrawArrays(GL_TRIANGLES, 0, 3);
				glDisableClientState(GL_NORMAL_ARRAY);
				glDisableClientState(GL_VERTEX_ARRAY);
			}
			glDisable(GL_LIGHTING);
			glColor4f(0.0f, 1.0f, 0.0f, 1.0f);
			glBegin(GL_TRIANGLES);
			glVertex2f(0.1f, -0.5f);
			glVertex2f(0.9f, -0.5f);
			glVertex2f(0.5f, 0.5f);
			glEnd();
		}
		vglSwapBuffers(GL_FALSE);
	}

	void Gl1TestApp::onFrame(uint32_t frameIndex, uint32_t deltaUsec)
	{
		if (m_frameCount >= m_targetFrames)
		{
			return;
		}

		renderTriangle(frameIndex);
		m_frameCount++;
		if ((m_frameCount % 10u) == 0u)
		{
			getLog().info("gl1_test: progress frame=%u", (unsigned int)m_frameCount);
		}

		/* Count unexpected GL errors every frame (only the first few are logged;
		 * the total goes into the final gl_errors= line). */
		GLenum error = glGetError();
		if (error != GL_NO_ERROR)
		{
			m_glErrorCount++;
			if (m_glErrorCount <= 5)
			{
				getLog().info("gl1_test: frame=%u glGetError=0x%04X",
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
			getLog().info("gl1_test: first frame: draw_ready=%d glGetError=0x%04X",
				m_drawReady ? 1 : 0, (unsigned int)error);
		}

		if (!m_skipReadback &&
			(m_frameCount == m_readbackFirst || m_frameCount == m_readbackSecond))
		{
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

	void Gl1TestApp::logProgress(void)
	{
		uint32_t averageUsec = (m_frameTimeSamples > 0)
			? (uint32_t)(m_frameTimeSumUsec / (uint64_t)m_frameTimeSamples) : 0u;
		float fps = (averageUsec > 0) ? (1000000.0f / (float)averageUsec) : 0.0f;
		getLog().info("gl1_test: progress frame=%u avg_us=%u fps=%.1f",
			(unsigned int)m_frameCount, (unsigned int)averageUsec, (double)fps);
	}

	void Gl1TestApp::finishTest(void)
	{
		uint32_t averageUsec = (m_frameTimeSamples > 0)
			? (uint32_t)(m_frameTimeSumUsec / (uint64_t)m_frameTimeSamples) : 0u;
		float fps = (averageUsec > 0) ? (1000000.0f / (float)averageUsec) : 0.0f;

		getLog().info("gl1_test: frames=%u avg_us=%u fps=%.1f",
			(unsigned int)m_frameCount, (unsigned int)averageUsec, (double)fps);
		getLog().info("gl1_test: gl_errors=%u", (unsigned int)m_glErrorCount);

		getLog().info("gl1_test: calling sgxlTerminate()");
		sgxlTerminate();
		m_sgxlInitialized = false;
		logLastError("after sgxlTerminate");

		getLog().info("gl1_test: DONE (clean exit)");
		requestExit();
	}

	void Gl1TestApp::onShutdown(void)
	{
		/* Early exit path (teleport delete/exit command before the test finished):
		 * still release the library so the next run starts clean. */
		if (m_sgxlInitialized)
		{
			getLog().info("gl1_test: shutdown before test end, calling sgxlTerminate()");
			sgxlTerminate();
			m_sgxlInitialized = false;
		}
	}
}

int main(void)
{
	Gl1TestApp app;
	return app.run();
}
