/*
 * vitaGL_samples - real VitaGL sample applications running on sgxl.
 *
 * Ports two official VitaGL samples (ref/vitagl and stuff/vitaGL/samples) into the sgxl
 * test harness so their exact API usage runs on the physical PS TV:
 *   - draw_batching (default): glMapBuffer + glMultiDrawArrays over a dynamic VBO, GL1 ortho.
 *   - vbo_rotating_cube (flag sgxl_sample_vbo_cube.txt): VBO+EBO rotating cube, depth test,
 *     gluPerspective/glRotatef/glTranslatef, FFP client arrays.
 * Each mode renders to the display and verifies known pixels by CPU readback of the displayed
 * CDRAM buffer (draw_batching: two white fans on black; vbo cube: non-black centre, black
 * corners).
 */

#include <stdlib.h>
#include <kernel.h>
#include <display.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

extern "C"
{
	SCE_USER_MODULE_LIST(const_cast<char *>("app0:sgxl.suprx"));
	unsigned int sceLibcHeapSize = 16 * 1024 * 1024;
}

#include <sgxl.h>
#include "cpu_load_bench.h"
#include "test_app.h"
#include <vitaGL.h>

extern "C"
{
	// Official glesgear sample (copied from ref/vitagl and stuff/vitaGL/samples/glesgear).
	void gears_init(void);
	void gears_idle(void);
}

// Ported sample modules (tests/vitaGL_samples/samples/*.c/.cpp). Each exposes:
//   int sample_<mode>_init(void); void sample_<mode>_frame(void); [void sample_<mode>_shutdown(void);]
// See sample_api.h for the contract.
extern "C"
{
	int sample_rotating_cube_init(void);
	void sample_rotating_cube_frame(void);

	int sample_camera_init(void);
	void sample_camera_frame(void);
	int sample_illumination_models_init(void);
	void sample_illumination_models_frame(void);
	int sample_skybox_env_map_init(void);
	void sample_skybox_env_map_frame(void);
	int sample_ssao_deferred_rendering_init(void);
	void sample_ssao_deferred_rendering_frame(void);	int sample_draw_elements_init(void);
	void sample_draw_elements_frame(void);
	int sample_immediate_mode_init(void);
	void sample_immediate_mode_frame(void);
	int sample_immediate_mode_texture_init(void);
	void sample_immediate_mode_texture_frame(void);
	int sample_immediate_mode_texture_compressed_init(void);
	void sample_immediate_mode_texture_compressed_frame(void);
	int sample_immediate_mode_texture_yuv_init(void);
	void sample_immediate_mode_texture_yuv_frame(void);
	int sample_models_rendering_init(void);
	void sample_models_rendering_frame(void);
	int sample_vertex_array_init(void);
	void sample_vertex_array_frame(void);
	int sample_lighting_fog_ffp_init(void);
	void sample_lighting_fog_ffp_frame(void);
	int sample_lighting_fog_sphere_ffp_init(void);
	void sample_lighting_fog_sphere_ffp_frame(void);
	int sample_resolution_change_init(void);
	void sample_resolution_change_frame(void);
	int sample_occlusion_queries_init(void);
	void sample_occlusion_queries_frame(void);
	int sample_uniform_buffers_init(void);
	void sample_uniform_buffers_frame(void);
	int sample_blit_framebuffer_init(void);
	void sample_blit_framebuffer_frame(void);
	int sample_video_playback_init(void);
	void sample_video_playback_frame(void);
	void sample_video_playback_shutdown(void);
}

namespace
{
	const uint32_t kg_displayWidth = 960u;
	const uint32_t kg_displayHeight = 544u;
	const uint32_t kg_verifyFrame = 40u;

	struct ExternalSample
	{
		const char *m_name;
		const char *m_tag;
		int (*m_init)(void);
		void (*m_frame)(void);
		void (*m_shutdown)(void);
		uint32_t m_verifyFrame;
	};

	const ExternalSample kExternalSamples[] =
	{
		{ "rotating_cube", "ROTATING_CUBE", sample_rotating_cube_init,
			sample_rotating_cube_frame, 0, 40u },
		{ "camera", "CAMERA", sample_camera_init,
			sample_camera_frame, 0, 40u },
		{ "illumination_models", "ILLUMINATION_MODELS", sample_illumination_models_init,
			sample_illumination_models_frame, 0, 40u },
		{ "skybox_env_map", "SKYBOX_ENV_MAP", sample_skybox_env_map_init,
			sample_skybox_env_map_frame, 0, 40u },
		{ "ssao_deferred_rendering", "SSAO_DEFERRED_RENDERING", sample_ssao_deferred_rendering_init,
			sample_ssao_deferred_rendering_frame, 0, 40u },
		{ "draw_elements", "DRAW_ELEMENTS", sample_draw_elements_init,
			sample_draw_elements_frame, 0, 40u },
		{ "immediate_mode", "IMMEDIATE_MODE", sample_immediate_mode_init,
			sample_immediate_mode_frame, 0, 40u },
		{ "immediate_mode_texture", "IMMEDIATE_MODE_TEXTURE", sample_immediate_mode_texture_init,
			sample_immediate_mode_texture_frame, 0, 40u },
		{ "immediate_mode_texture_compressed", "IMMEDIATE_MODE_TEXTURE_COMPRESSED", sample_immediate_mode_texture_compressed_init,
			sample_immediate_mode_texture_compressed_frame, 0, 40u },
		{ "immediate_mode_texture_yuv", "IMMEDIATE_MODE_TEXTURE_YUV", sample_immediate_mode_texture_yuv_init,
			sample_immediate_mode_texture_yuv_frame, 0, 40u },
		{ "models_rendering", "MODELS_RENDERING", sample_models_rendering_init,
			sample_models_rendering_frame, 0, 40u },
		{ "vertex_array", "VERTEX_ARRAY", sample_vertex_array_init,
			sample_vertex_array_frame, 0, 40u },
		{ "lighting_fog_ffp", "LIGHTING_FOG_FFP", sample_lighting_fog_ffp_init,
			sample_lighting_fog_ffp_frame, 0, 40u },
		{ "lighting_fog_sphere_ffp", "LIGHTING_FOG_SPHERE_FFP", sample_lighting_fog_sphere_ffp_init,
			sample_lighting_fog_sphere_ffp_frame, 0, 40u },
		{ "resolution_change", "RESOLUTION_CHANGE", sample_resolution_change_init,
			sample_resolution_change_frame, 0, 40u },
		{ "occlusion_queries", "OCCLUSION_QUERIES", sample_occlusion_queries_init,
			sample_occlusion_queries_frame, 0, 40u },
		{ "uniform_buffers", "UNIFORM_BUFFERS", sample_uniform_buffers_init,
			sample_uniform_buffers_frame, 0, 40u },
		{ "blit_framebuffer", "BLIT_FRAMEBUFFER", sample_blit_framebuffer_init,
			sample_blit_framebuffer_frame, 0, 40u },
		{ "video_playback", "VIDEO_PLAYBACK", sample_video_playback_init,
			sample_video_playback_frame, sample_video_playback_shutdown, 700u },
	};

	const ExternalSample *findExternalSample(const char *name)
	{
		for (uint32_t i = 0u; i < (uint32_t)(sizeof(kExternalSamples) / sizeof(kExternalSamples[0])); i++)
		{
			if (strcmp(kExternalSamples[i].m_name, name) == 0)
			{
				return &kExternalSamples[i];
			}
		}
		return 0;
	}

	bool flagExists(const char *path)
	{
		FILE *file = fopen(path, "rb");
		if (file != 0)
		{
			fclose(file);
			return true;
		}
		return false;
	}

	// Benchmark config (ux0:data/sample_bench.txt): first integer = timed frames, optional
	// second integer = warmup frames. Defaults: 200 timed frames, 30 warmup frames. Returns
	// false when the file does not exist, leaving benchmark mode off.
	bool readBenchConfig(uint32_t &frames, uint32_t &warmup)
	{
		FILE *file = fopen("ux0:data/sample_bench.txt", "rb");
		if (file == 0)
		{
			return false;
		}
		char text[128];
		const size_t got = fread(text, 1, sizeof(text) - 1u, file);
		fclose(file);
		text[got] = '\0';
		long parsedFrames = -1;
		long parsedWarmup = -1;
		const int count = sscanf(text, "%ld %ld", &parsedFrames, &parsedWarmup);
		frames = (count >= 1 && parsedFrames > 0) ? (uint32_t)parsedFrames : 200u;
		warmup = (count >= 2 && parsedWarmup >= 0) ? (uint32_t)parsedWarmup : 30u;
		return true;
	}

	uint32_t readPixel(const uint8_t *base, int32_t pitchBytes, uint32_t x, uint32_t y)
	{
		const uint8_t *p = base + (size_t)y * (size_t)pitchBytes + (size_t)x * 4u;
		return ((uint32_t)p[3] << 24) | ((uint32_t)p[0] << 16) |
			((uint32_t)p[1] << 8) | (uint32_t)p[2];
	}

	// ---------------------------------------------------------------------------------------
	// Sample 1: draw_batching (official VitaGL sample) - glMapBuffer + glMultiDrawArrays.
	// ---------------------------------------------------------------------------------------
	GLuint g_batchVbo = 0;
	bool g_batchMapFailed = false;

	void sampleBatchSetup(void)
	{
		glGenBuffers(1, &g_batchVbo);
		glBindBuffer(GL_ARRAY_BUFFER, g_batchVbo);
		glBufferData(GL_ARRAY_BUFFER, 4096, 0, GL_DYNAMIC_DRAW);
		glEnableClientState(GL_VERTEX_ARRAY);
		glVertexPointer(3, GL_FLOAT, 0, 0);
	}

	void sampleBatchFrame(void)
	{
		static const float fan0[12] = {
			0.0f, 0.0f, 0.0f, 0.0f, 100.0f, 0.0f,
			100.0f, 100.0f, 0.0f, 100.0f, 0.0f, 0.0f
		};
		static const float fan1[12] = {
			200.0f, 0.0f, 0.0f, 200.0f, 100.0f, 0.0f,
			300.0f, 100.0f, 0.0f, 300.0f, 0.0f, 0.0f
		};
		glClear(GL_COLOR_BUFFER_BIT);
		float *mapping = (float *)glMapBuffer(GL_ARRAY_BUFFER, GL_WRITE_ONLY);
		if (mapping == 0)
		{
			g_batchMapFailed = true;
		}
		else
		{
			memcpy(mapping, fan0, sizeof(fan0));
			memcpy(mapping + 12, fan1, sizeof(fan1));
		}
		glUnmapBuffer(GL_ARRAY_BUFFER);
		const GLint starts[2] = { 0, 4 };
		const GLsizei counts[2] = { 4, 4 };
		glMultiDrawArrays(GL_TRIANGLE_FAN, starts, counts, 2);
		vglSwapBuffers(GL_FALSE);
	}

	void sampleBatchInit(void)
	{
		vglInit(0x800000);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
		glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
		glMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		glOrtho(0.0, 960.0, 544.0, 0.0, -1.0, 1.0);
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		sampleBatchSetup();
	}

	// ---------------------------------------------------------------------------------------
	// Sample 2: vbo_rotating_cube (official VitaGL sample) - VBO/EBO + FFP + depth test.
	// ---------------------------------------------------------------------------------------
	GLuint g_cubeBuffers[2] = { 0u, 0u };

	static const float kCubeColors[12] = {
		1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f
	};
	static const float kCubeFront[12] = {
		-0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, -0.5f
	};
	static const float kCubeBack[12] = {
		-0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f
	};
	static const float kCubeLeft[12] = {
		-0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f
	};
	static const float kCubeRight[12] = {
		0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f
	};
	static const float kCubeTop[12] = {
		-0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f
	};
	static const float kCubeBottom[12] = {
		-0.5f, 0.5f, -0.5f, 0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f
	};
	static const uint16_t kCubeIndices[] = {
		0, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7, 8, 9, 10, 9, 10, 11,
		12, 13, 14, 13, 14, 15, 16, 17, 18, 17, 18, 19, 20, 21, 22, 21, 22, 23
	};

	void sampleCubeInit(void)
	{
		vglInit(0x80000);
		vglWaitVblankStart(GL_TRUE);
		float vbo[12 * 12];
		memcpy(&vbo[12 * 0], kCubeFront, sizeof(kCubeFront));
		memcpy(&vbo[12 * 1], kCubeBack, sizeof(kCubeBack));
		memcpy(&vbo[12 * 2], kCubeLeft, sizeof(kCubeLeft));
		memcpy(&vbo[12 * 3], kCubeRight, sizeof(kCubeRight));
		memcpy(&vbo[12 * 4], kCubeTop, sizeof(kCubeTop));
		memcpy(&vbo[12 * 5], kCubeBottom, sizeof(kCubeBottom));
		for (uint32_t i = 6u; i < 12u; i++)
		{
			memcpy(&vbo[12 * i], kCubeColors, sizeof(kCubeColors));
		}
		glGenBuffers(2, g_cubeBuffers);
		glBindBuffer(GL_ARRAY_BUFFER, g_cubeBuffers[0]);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(sizeof(float) * 12 * 12), vbo,
			GL_STATIC_DRAW);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_cubeBuffers[1]);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)sizeof(kCubeIndices),
			kCubeIndices, GL_STATIC_DRAW);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glEnable(GL_DEPTH_TEST);
		glDepthFunc(GL_LESS);
		glMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		gluPerspective(90.0f, 960.0f / 544.0f, 0.01f, 100.0f);
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		glTranslatef(0.0f, 0.0f, -3.0f);
	}

	void sampleCubeFrame(void)
	{
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		glEnableClientState(GL_VERTEX_ARRAY);
		glEnableClientState(GL_COLOR_ARRAY);
		glVertexPointer(3, GL_FLOAT, 0, (const void *)0);
		glColorPointer(3, GL_FLOAT, 0, (const void *)(uintptr_t)(12 * 6 * sizeof(float)));
		glRotatef(1.0f, 0.0f, 0.0f, 1.0f);
		glRotatef(0.5f, 0.0f, 1.0f, 0.0f);
		glDrawElements(GL_TRIANGLES, 6 * 6, GL_UNSIGNED_SHORT, (const void *)0);
		glDisableClientState(GL_VERTEX_ARRAY);
		glDisableClientState(GL_COLOR_ARRAY);
		vglSwapBuffers(GL_FALSE);
	}

	// ---------------------------------------------------------------------------------------
	// Mode 3: strip-grid diagnostic - 280 GL_TRIANGLE_STRIP quads in one VBO, drawn with
	// glDrawArrays(GL_TRIANGLE_STRIP, i*4, 4) (the exact glesgear pattern). A full-screen
	// scan checks that all 280 cells rendered: this isolates GL_TRIANGLE_STRIP support from
	// the per-frame draw budget (kg_maxDraws).
	// ---------------------------------------------------------------------------------------
	const uint32_t kg_stripCols = 20u;
	const uint32_t kg_stripRows = 14u;
	const uint32_t kg_stripCount = kg_stripCols * kg_stripRows; // 280
	GLuint g_stripProgram = 0;
	GLuint g_stripVbo = 0;
	GLint g_stripPosition = -1;

	void sampleStripInit(void)
	{
		vglInit(0x800000);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glViewport(0, 0, (GLsizei)kg_displayWidth, (GLsizei)kg_displayHeight);
		static const char *vs =
			"attribute vec3 position;\n"
			"void main() { gl_Position = vec4(position, 1.0); }\n";
		static const char *fs =
			"void main() { gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0); }\n";
		const GLuint v = glCreateShader(GL_VERTEX_SHADER);
		glShaderSource(v, 1, &vs, 0);
		glCompileShader(v);
		const GLuint f = glCreateShader(GL_FRAGMENT_SHADER);
		glShaderSource(f, 1, &fs, 0);
		glCompileShader(f);
		g_stripProgram = glCreateProgram();
		glAttachShader(g_stripProgram, v);
		glAttachShader(g_stripProgram, f);
		glBindAttribLocation(g_stripProgram, 0, "position");
		glLinkProgram(g_stripProgram);
		glUseProgram(g_stripProgram);
		g_stripPosition = glGetAttribLocation(g_stripProgram, "position");
		static float vertices[kg_stripCount * 4u * 3u];
		uint32_t n = 0u;
		for (uint32_t row = 0u; row < kg_stripRows; row++)
		{
			for (uint32_t col = 0u; col < kg_stripCols; col++)
			{
				const float x0 = (float)(8u + col * 47u);
				const float y0 = (float)(8u + row * 38u);
				const float x1 = x0 + 40.0f;
				const float y1 = y0 + 34.0f;
				const float xl = x0 / (float)kg_displayWidth * 2.0f - 1.0f;
				const float xr = x1 / (float)kg_displayWidth * 2.0f - 1.0f;
				const float yt = 1.0f - y0 / (float)kg_displayHeight * 2.0f;
				const float yb = 1.0f - y1 / (float)kg_displayHeight * 2.0f;
				const float quad[12] = {
					xl, yt, 0.0f, xl, yb, 0.0f, xr, yt, 0.0f, xr, yb, 0.0f
				};
				memcpy(&vertices[n], quad, sizeof(quad));
				n += 12u;
			}
		}
		glGenBuffers(1, &g_stripVbo);
		glBindBuffer(GL_ARRAY_BUFFER, g_stripVbo);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)sizeof(vertices), vertices,
			GL_STATIC_DRAW);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, (const void *)0);
		glEnableVertexAttribArray(0);
	}

	void sampleStripFrame(void)
	{
		glClear(GL_COLOR_BUFFER_BIT);
		glBindBuffer(GL_ARRAY_BUFFER, g_stripVbo);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, (const void *)0);
		glEnableVertexAttribArray(0);
		for (uint32_t i = 0u; i < kg_stripCount; i++)
		{
			glDrawArrays(GL_TRIANGLE_STRIP, (GLint)(i * 4u), 4);
		}
		glDisableVertexAttribArray(0);
		vglSwapBuffers(GL_FALSE);
	}

	// ---------------------------------------------------------------------------------------
	class VitaGLSamplesApp : public sgt::TestApp
	{
	protected:
		virtual const char *getAppName(void) const { return "vitaGL_samples"; }

		virtual int32_t onInitialize(void)
		{
			// Capture/benchmark flags are read once:
			//   ux0:data/sample_capture.txt : shared capture flag (dump frames 1 and 40, then
			//       exit with SAMPLE_CAPTURE_DONE); also used by the real-VitaGL port harness.
			//   ux0:data/sgxl_dump.txt      : legacy sgxl-only dump flag (dump, then keep the
			//       normal verify/exit behavior).
			//   ux0:data/sample_bench.txt   : benchmark instead of dump/verify.
			m_sharedCapture = flagExists("ux0:data/sample_capture.txt");
			m_dumpEnabled = m_sharedCapture || flagExists("ux0:data/sgxl_dump.txt");
			m_benchEnabled = readBenchConfig(m_benchFrames, m_benchWarmup);

			// Generic ported-sample selector: ux0:data/sgxl_sample_mode.txt contains the mode name.
			char modeName[64];
			modeName[0] = '\0';
			FILE *modeFile = fopen("ux0:data/sgxl_sample_mode.txt", "rb");
			if (modeFile != 0)
			{
				const size_t got = fread(modeName, 1, sizeof(modeName) - 1u, modeFile);
				modeName[got] = '\0';
				fclose(modeFile);
				for (size_t i = 0u; i < got; i++)
				{
					if (modeName[i] == '\r' || modeName[i] == '\n' || modeName[i] == ' ')
					{
						modeName[i] = '\0';
					}
				}
			}
			if (modeName[0] != '\0')
			{
				m_external = findExternalSample(modeName);
			}
			if (m_external != 0)
			{
				m_initialized = true;
				m_dumpTag[0] = '\0';
				strncpy(m_dumpTag, m_external->m_name, sizeof(m_dumpTag) - 1u);
				getLog().info("vitaGL_samples: mode=%s (ported VitaGL sample) dump=%d",
					m_external->m_name, m_dumpEnabled ? 1 : 0);
				const int initResult = m_external->m_init();
				if (initResult != 0)
				{
					getLog().info("vitaGL_samples: SAMPLE_%s init failed (%d)",
						m_external->m_tag, initResult);
					m_externalInitFailed = true;
					m_finished = true;
					getLog().info("vitaGL_samples: DONE (FAIL)");
					requestExit();
				}
				return 0;
			}
			if (flagExists("ux0:data/sgxl_sample_strip_grid.txt"))
			{
				m_mode = 3;
			}
			else if (flagExists("ux0:data/sgxl_sample_glesgear.txt"))
			{
				m_mode = 2;
			}
			else if (flagExists("ux0:data/sgxl_sample_vbo_cube.txt"))
			{
				m_mode = 1;
			}
			else
			{
				m_mode = 0;
			}
			m_initialized = true;
			{
				const char *builtinTag = m_mode == 3 ? "strip_grid" :
					(m_mode == 2 ? "glesgear" : (m_mode == 1 ? "vbo_cube" : "draw_batching"));
				m_dumpTag[0] = '\0';
				strncpy(m_dumpTag, builtinTag, sizeof(m_dumpTag) - 1u);
				if (m_dumpEnabled)
				{
					getLog().info("vitaGL_samples: mode=%s dump=%d", m_dumpTag, 1);
				}
			}
			if (m_mode == 3)
			{
				getLog().info("vitaGL_samples: mode=strip_grid (280 GL_TRIANGLE_STRIP quads)");
				sampleStripInit();
			}
			else if (m_mode == 2)
			{
				getLog().info("vitaGL_samples: mode=glesgear (official VitaGL sample, requests 4x MSAA)");
				const GLboolean initResult = vglInitExtended(0, (int)kg_displayWidth,
					(int)kg_displayHeight, 0x800000, SCE_GXM_MULTISAMPLE_4X);
				getLog().info("vitaGL_samples: vglInitExtended(960x544, MSAA_4X) returned %d",
					(int)initResult);
				gears_init();
			}
			else if (m_mode == 1)
			{
				getLog().info("vitaGL_samples: mode=vbo_rotating_cube (official VitaGL sample)");
				sampleCubeInit();
			}
			else
			{
				getLog().info("vitaGL_samples: mode=draw_batching (official VitaGL sample)");
				sampleBatchInit();
			}
			return 0;
		}

		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec)
		{
			(void)deltaUsec;
			if (m_finished)
			{
				return;
			}
			if (m_external != 0 && m_externalInitFailed)
			{
				return;
			}
			if (m_benchEnabled)
			{
				// Benchmark runs entirely inside the first frame after init and never dumps
				// or verifies.
				if (frameIndex == 0u)
				{
					runBenchmark();
				}
				return;
			}

			runSelectedModeFrame();
			if (m_dumpEnabled && (frameIndex == 1u || frameIndex == 40u))
			{
				dumpDisplayFrame(frameIndex);
				if (m_sharedCapture && frameIndex == 40u)
				{
					// Shared capture flag: frames 1 and 40 are saved; 41 frames have been rendered at this point.
					finishCapture();
					return;
				}
			}
			if (m_external != 0)
			{
				if (frameIndex >= m_external->m_verifyFrame)
				{
					verifyExternalSample();
				}
				return;
			}
			if (frameIndex >= (m_mode == 2 ? 60u : kg_verifyFrame))
			{
				verifyAndExit();
			}
		}

		virtual void onShutdown(void)
		{
			if (m_initialized && !m_terminated)
			{
				getLog().info("vitaGL_samples: shutdown before verify, calling sgxlTerminate()");
				sgxlTerminate();
				m_terminated = true;
			}
		}

	private:
		// Calls the frame function of the selected external module or built-in mode.
		void runSelectedModeFrame(void)
		{
			if (m_external != 0)
			{
				m_external->m_frame();
			}
			else if (m_mode == 3)
			{
				sampleStripFrame();
			}
			else if (m_mode == 2)
			{
				gears_idle();
			}
			else if (m_mode == 1)
			{
				sampleCubeFrame();
			}
			else
			{
				sampleBatchFrame();
			}
		}

		// Benchmark mode (ux0:data/sample_bench.txt): disable vsync, run the warmup frames,
		// then time the configured number of frame calls and drain with glFinish() before
		// reading the end timestamp. Prints SAMPLE_BENCH once, then SAMPLE_BENCH_DONE.
		void runBenchmark(void)
		{
			uint32_t benchReps = 1u;
			{
				// Diagnostic: ux0:data/sgxl_ab_reps.dat = N repeats the timed benchmark in the
				// same process (default 1) to separate in-process GPU/clock variation from
				// per-launch allocation variation.
				FILE *repsFlag = fopen("ux0:data/sgxl_ab_reps.dat", "rb");
				if (repsFlag != 0)
				{
					unsigned value = 1u;
					if (fscanf(repsFlag, "%u", &value) == 1 && value >= 1u && value <= 8u)
					{
						benchReps = value;
					}
					fclose(repsFlag);
				}
			}
			const uint32_t cpuLoadThreads = cpuLoadReadThreads();
			vglWaitVblankStart(GL_FALSE);
			for (uint32_t rep = 0u; rep < benchReps; rep++)
			{
				for (uint32_t i = 0u; i < m_benchWarmup; i++)
				{
					runSelectedModeFrame();
				}
				// Drain the warmup frames so the timed region starts from an idle pipeline (same
				// ordering as the real-VitaGL port harness).
				glFinish();
				uint32_t cpuLoadStarted = 0u;
				if (cpuLoadThreads != 0u)
				{
					cpuLoadStarted = cpuLoadBegin(cpuLoadThreads);
				}
				// Reset sgxl's cumulative frame counters so the timed region reports its own
				// CPU submit / wait breakdown (sgxl-only diagnostics; ignored by the real port).
				SgxlFrameStats benchReset;
				memset(&benchReset, 0, sizeof(benchReset));
				benchReset.struct_size = sizeof(benchReset);
				(void)sgxlDebugGetFrameStats(&benchReset);
				const uint64_t startUsec = (uint64_t)sceKernelGetProcessTimeWide();
				for (uint32_t i = 0u; i < m_benchFrames; i++)
				{
					runSelectedModeFrame();
				}
				glFinish();
				const uint64_t endUsec = (uint64_t)sceKernelGetProcessTimeWide();
				if (cpuLoadStarted != 0u)
				{
					cpuLoadEndAndPrint(m_dumpTag, rep, startUsec, endUsec);
				}
				SgxlFrameStats benchStats;
				memset(&benchStats, 0, sizeof(benchStats));
				benchStats.struct_size = sizeof(benchStats);
				const bool benchStatsOk = sgxlDebugGetFrameStats(&benchStats) == 0;
				const uint64_t totalUsec = (endUsec >= startUsec) ? (endUsec - startUsec) : 0u;
				const uint64_t avgUsec = (m_benchFrames > 0u) ? (totalUsec / m_benchFrames) : 0u;
				const double fps = (totalUsec > 0u)
					? ((double)m_benchFrames * 1000000.0 / (double)totalUsec)
					: 0.0;
				printf("SAMPLE_BENCH mode=%s frames=%u warmup=%u total_us=%llu avg_us=%llu "
					"fps=%.2f rep=%u\n",
					m_dumpTag, (unsigned)m_benchFrames, (unsigned)m_benchWarmup,
					(unsigned long long)totalUsec, (unsigned long long)avgUsec, fps,
					(unsigned)rep);
				if (benchStatsOk)
				{
					printf("SAMPLE_BENCH_STATS mode=%s draws=%u kicks=%u presents=%u "
						"cpu_submit_us=%llu bundle_us=%llu begin_frame_us=%llu "
						"end_frame_us=%llu present_us=%llu gpu_wait_us=%llu submit_wait_us=%llu "
						"queue_wait_us=%llu display_busy_us=%llu rep=%u\n",
						m_dumpTag, (unsigned)benchStats.draw_calls, (unsigned)benchStats.kicks,
						(unsigned)benchStats.presents,
						(unsigned long long)benchStats.cpu_submit_us,
						(unsigned long long)benchStats.bundle_us,
						(unsigned long long)benchStats.begin_frame_us,
						(unsigned long long)benchStats.end_frame_us,
						(unsigned long long)benchStats.present_us,
						(unsigned long long)benchStats.gpu_wait_us,
						(unsigned long long)benchStats.submit_wait_us,
						(unsigned long long)benchStats.queue_wait_us,
						(unsigned long long)benchStats.display_busy_us,
						(unsigned)rep);
				}
				fflush(stdout);
			}
			if (m_external != 0 && m_external->m_shutdown != 0)
			{
				m_external->m_shutdown();
			}
			printf("SAMPLE_BENCH_DONE mode=%s\n", m_dumpTag);
			fflush(stdout);
			m_finished = true;
			getLog().info("vitaGL_samples: calling sgxlTerminate()");
			sgxlTerminate();
			m_terminated = true;
			requestExit();
		}

		// Shared capture exit (ux0:data/sample_capture.txt): frames 1 and 40 have been dumped after
		// 41 rendered frames. Runs enabled only by sgxl_dump.txt never take this path.
		void finishCapture(void)
		{
			m_finished = true;
			if (m_external != 0 && m_external->m_shutdown != 0)
			{
				m_external->m_shutdown();
			}
			printf("SAMPLE_CAPTURE_DONE tag=%s frames=41\n", m_dumpTag);
			fflush(stdout);
			getLog().info("vitaGL_samples: calling sgxlTerminate()");
			sgxlTerminate();
			m_terminated = true;
			requestExit();
		}

		bool readDisplay(uint32_t *outPixels, const uint32_t *xs, const uint32_t *ys,
			uint32_t count)
		{
glFinish(); // flush a pipelined present so the raw display read observes this frame
			sceDisplayWaitVblankStartMulti(1);
			SceDisplayFrameBuf fb;
			memset(&fb, 0, sizeof(fb));
			fb.size = sizeof(fb);
			if (sceDisplayGetFrameBuf(&fb, SCE_DISPLAY_UPDATETIMING_NEXTVSYNC) < 0 ||
				fb.base == 0 || fb.pixelformat != SCE_DISPLAY_PIXELFORMAT_A8B8G8R8 ||
				fb.width < kg_displayWidth || fb.height < kg_displayHeight)
			{
				return false;
			}
			const uint8_t *base = (const uint8_t *)fb.base;
			const int32_t pitchBytes = (int32_t)fb.pitch * 4;
			for (uint32_t i = 0; i < count; i++)
			{
				outPixels[i] = readPixel(base, pitchBytes, xs[i], ys[i]);
			}
			return true;
		}

		// Full-screen grid scan (every 8 pixels): robust "did anything render" check for the
		// glesgear sample whose gears do not necessarily cover the five fixed sample points.
		bool scanDisplay(uint32_t backgroundRgb, uint32_t *outNonBackground, uint32_t *outTotal,
			uint32_t *outSample)
		{
glFinish(); // flush a pipelined present so the raw display read observes this frame
			sceDisplayWaitVblankStartMulti(1);
			SceDisplayFrameBuf fb;
			memset(&fb, 0, sizeof(fb));
			fb.size = sizeof(fb);
			if (sceDisplayGetFrameBuf(&fb, SCE_DISPLAY_UPDATETIMING_NEXTVSYNC) < 0 ||
				fb.base == 0 || fb.pixelformat != SCE_DISPLAY_PIXELFORMAT_A8B8G8R8 ||
				fb.width < kg_displayWidth || fb.height < kg_displayHeight)
			{
				return false;
			}
			const uint8_t *base = (const uint8_t *)fb.base;
			const int32_t pitchBytes = (int32_t)fb.pitch * 4;
			uint32_t nonBackground = 0u;
			uint32_t total = 0u;
			uint32_t sample = 0u;
			for (uint32_t y = 4u; y < kg_displayHeight; y += 8u)
			{
				for (uint32_t x = 4u; x < kg_displayWidth; x += 8u)
				{
					const uint32_t px = readPixel(base, pitchBytes, x, y) & 0x00FFFFFFu;
					total++;
					if (px != backgroundRgb)
					{
						nonBackground++;
						if (sample == 0u)
						{
							sample = ((uint32_t)readPixel(base, pitchBytes, x, y) & 0x00FFFFFFu) |
								0xFF000000u;
						}
					}
				}
			}
			*outNonBackground = nonBackground;
			*outTotal = total;
			*outSample = sample;
			return true;
		}

		// Generic full-screen verification for ported samples: sample every 4th pixel and find
		// the dominant colour (background). A working sample has visible non-background content
		// (nonDominant >= 32 samples); an empty/uniform frame fails. Alpha is ignored.
		bool scanDisplayDominant(uint32_t *outDominant, uint32_t *outDominantCount,
			uint32_t *outNonDominant, uint32_t *outTotal, uint32_t *outSample)
		{
glFinish(); // flush a pipelined present so the raw display read observes this frame
			sceDisplayWaitVblankStartMulti(1);
			SceDisplayFrameBuf fb;
			memset(&fb, 0, sizeof(fb));
			fb.size = sizeof(fb);
			if (sceDisplayGetFrameBuf(&fb, SCE_DISPLAY_UPDATETIMING_NEXTVSYNC) < 0 ||
				fb.base == 0 || fb.pixelformat != SCE_DISPLAY_PIXELFORMAT_A8B8G8R8 ||
				fb.width < kg_displayWidth || fb.height < kg_displayHeight)
			{
				return false;
			}
			const uint8_t *base = (const uint8_t *)fb.base;
			const int32_t pitchBytes = (int32_t)fb.pitch * 4;
			struct ColorCount { uint32_t key; uint32_t count; };
			ColorCount table[512];
			memset(table, 0, sizeof(table));
			uint32_t dominant = 0u;
			uint32_t dominantCount = 0u;
			uint32_t total = 0u;
			for (uint32_t y = 2u; y < kg_displayHeight; y += 4u)
			{
				for (uint32_t x = 2u; x < kg_displayWidth; x += 4u)
				{
					const uint32_t px = readPixel(base, pitchBytes, x, y) & 0x00FFFFFFu;
					total++;
					uint32_t slot = (px * 2654435761u) >> 23u;
					for (uint32_t probe = 0u; probe < 512u; probe++)
					{
						ColorCount &entry = table[(slot + probe) & 511u];
						if (entry.count == 0u)
						{
							entry.key = px;
							entry.count = 1u;
							if (dominantCount == 0u) { dominantCount = 1u; dominant = px; }
							break;
						}
						if (entry.key == px)
						{
							entry.count++;
							if (entry.count > dominantCount)
							{
								dominantCount = entry.count;
								dominant = px;
							}
							break;
						}
					}
				}
			}
			*outDominant = dominant;
			*outDominantCount = dominantCount;
			*outNonDominant = total - dominantCount;
			*outTotal = total;
			uint32_t sample = 0u;
			for (uint32_t y = 2u; y < kg_displayHeight && sample == 0u; y += 4u)
			{
				for (uint32_t x = 2u; x < kg_displayWidth; x += 4u)
				{
					const uint32_t px = readPixel(base, pitchBytes, x, y);
					if ((px & 0x00FFFFFFu) != dominant)
					{
						sample = px | 0xFF000000u;
						break;
					}
				}
			}
			*outSample = sample;
			return true;
		}

		// Raw display dump for golden comparison (enabled by ux0:data/sgxl_dump.txt):
		// headerless A8B8G8R8 rows, same layout as the gl1/gl2 dump files.
		bool dumpDisplayFrame(uint32_t frameIndex)
		{
glFinish(); // flush a pipelined present so the raw display read observes this frame
			sceDisplayWaitVblankStartMulti(1);
			SceDisplayFrameBuf fb;
			memset(&fb, 0, sizeof(fb));
			fb.size = sizeof(fb);
			if (sceDisplayGetFrameBuf(&fb, SCE_DISPLAY_UPDATETIMING_NEXTVSYNC) < 0 ||
				fb.base == 0 || fb.pixelformat != SCE_DISPLAY_PIXELFORMAT_A8B8G8R8 ||
				fb.width == 0 || fb.height == 0 || fb.pitch < fb.width ||
				fb.width > 2048u || fb.height > 1200u)
			{
				getLog().error("vitaGL_samples: DUMP frame=%u failed to read display", frameIndex);
				return false;
			}
			char path[160];
			snprintf(path, sizeof(path), "ux0:data/dump_sample_%s_f%u.raw",
				m_dumpTag, (unsigned)frameIndex);
			FILE *out = fopen(path, "wb");
			if (out == 0)
			{
				getLog().error("vitaGL_samples: DUMP frame=%u fopen failed (%s)",
					frameIndex, path);
				return false;
			}
			const uint32_t strideBytes = fb.pitch * 4u;
			uint32_t written = 0u;
			for (uint32_t y = 0u; y < fb.height; y++)
			{
				const uint8_t *row = (const uint8_t *)fb.base + (size_t)y * strideBytes;
				written += (uint32_t)fwrite(row, 1, (size_t)fb.width * 4u, out);
			}
			fclose(out);
			getLog().info("vitaGL_samples: DUMP frame=%u path=%s %ux%u bytes=%u",
				(unsigned)frameIndex, path, (unsigned)fb.width, (unsigned)fb.height,
				(unsigned)written);
			return true;
		}

		void verifyExternalSample(void)
		{
			const GLenum glError = glGetError();
			uint32_t dominant = 0u, domCount = 0u, nonDom = 0u, total = 0u, sample = 0u;
			const bool readOk = scanDisplayDominant(&dominant, &domCount, &nonDom, &total, &sample);
			const bool pass = readOk && glError == GL_NO_ERROR && nonDom >= 32u && domCount < total;
			if (m_external->m_shutdown != 0)
			{
				m_external->m_shutdown();
			}
			m_finished = true;
			getLog().info("vitaGL_samples: SAMPLE_%s read=%d dominant=0x%06X dom=%u/%u "
				"nonbg=%u sample=0x%08X err=0x%04X %s",
				m_external->m_tag, readOk ? 1 : 0, (unsigned)dominant, (unsigned)domCount,
				(unsigned)total, (unsigned)nonDom, (unsigned)sample, (unsigned)glError,
				pass ? "PASS" : "FAIL");
			getLog().info("vitaGL_samples: calling sgxlTerminate()");
			sgxlTerminate();
			m_terminated = true;
			getLog().info("vitaGL_samples: DONE (%s)", pass ? "PASS" : "FAIL");
			requestExit();
		}

		void verifyAndExit(void)
		{
			const GLenum glError = glGetError();
			bool pass = false;
			if (m_mode == 3)
			{
				uint32_t nonBlack = 0u, total = 0u, sample = 0u;
				const bool readOk = scanDisplay(0x00000000u, &nonBlack, &total, &sample);
				// Each 40x34 cell contributes ~20 samples at the 8-pixel scan step; 280 cells
				// cover ~5600 samples. A partial frame (e.g. only part of the 280-strip draw list)
				// cannot reach the threshold.
				pass = readOk && glError == GL_NO_ERROR && nonBlack >= 4000u;
				getLog().info("vitaGL_samples: SAMPLE_STRIP_GRID read=%d nonblack=%u/%u "
					"sample=0x%08X err=0x%04X %s",
					readOk ? 1 : 0, (unsigned)nonBlack, (unsigned)total,
					(unsigned)sample, (unsigned)glError, pass ? "PASS" : "FAIL");
			}
			else if (m_mode == 2)
			{
				// glesgear clears to white and its gears are spread around the screen; scan the
				// whole display instead of fixed centre samples.
				uint32_t nonWhite = 0u, total = 0u, sample = 0u;
				const bool readOk = scanDisplay(0x00FFFFFFu, &nonWhite, &total, &sample);
				// glesgear clears to white: require both visible gears (>=200 non-white samples)
				// and a white-majority background (reject an all-black/degenerate frame).
				pass = readOk && glError == GL_NO_ERROR && nonWhite >= 200u &&
					nonWhite <= total / 2u;
				getLog().info("vitaGL_samples: SAMPLE_GLESGEAR read=%d nonwhite=%u/%u "
					"sample=0x%08X err=0x%04X %s",
					readOk ? 1 : 0, (unsigned)nonWhite, (unsigned)total,
					(unsigned)sample, (unsigned)glError, pass ? "PASS" : "FAIL");
			}
						else if (m_mode == 1)
			{
				const uint32_t xs[9] = { 480u, 450u, 510u, 480u, 480u, 10u, 950u, 10u, 950u };
				const uint32_t ys[9] = { 272u, 272u, 272u, 240u, 300u, 10u, 10u, 534u, 534u };
				uint32_t px[9] = { 0u };
				const bool readOk = readDisplay(px, xs, ys, 9u);
				uint32_t nonBlack = 0u;
				for (uint32_t i = 0; i < 5u; i++)
				{
					if ((px[i] & 0x00FFFFFFu) != 0u) { nonBlack++; }
				}
				uint32_t cornerNonBlack = 0u;
				for (uint32_t i = 5u; i < 9u; i++)
				{
					if ((px[i] & 0x00FFFFFFu) != 0u) { cornerNonBlack++; }
				}
				pass = readOk && glError == GL_NO_ERROR && nonBlack > 0u && cornerNonBlack == 0u;
				getLog().info("vitaGL_samples: SAMPLE_VBO_CUBE read=%d centre=0x%08X "
					"nonblack=%u cornerNonBlack=%u err=0x%04X %s",
					readOk ? 1 : 0, (unsigned)px[0], (unsigned)nonBlack,
					(unsigned)cornerNonBlack, (unsigned)glError, pass ? "PASS" : "FAIL");
			}
			else
			{
				const uint32_t xs[3] = { 50u, 250u, 150u };
				const uint32_t ys[3] = { 50u, 50u, 50u };
				uint32_t px[3] = { 0u, 0u, 0u };
				const bool readOk = readDisplay(px, xs, ys, 3u);
				pass = readOk && glError == GL_NO_ERROR && !g_batchMapFailed &&
					(px[0] & 0x00FFFFFFu) == 0x00FFFFFFu &&
					(px[1] & 0x00FFFFFFu) == 0x00FFFFFFu &&
					(px[2] & 0x00FFFFFFu) == 0u;
				getLog().info("vitaGL_samples: SAMPLE_DRAW_BATCH read=%d fan0=0x%08X "
					"fan1=0x%08X gap=0x%08X mapfail=%d err=0x%04X %s",
					readOk ? 1 : 0, (unsigned)px[0], (unsigned)px[1], (unsigned)px[2],
					g_batchMapFailed ? 1 : 0, (unsigned)glError, pass ? "PASS" : "FAIL");
			}
			m_finished = true;
			getLog().info("vitaGL_samples: calling sgxlTerminate()");
			sgxlTerminate();
			m_terminated = true;
			getLog().info("vitaGL_samples: DONE (%s)", pass ? "PASS" : "FAIL");
			requestExit();
		}

		int m_mode = 0;
		const ExternalSample *m_external = 0;
		bool m_externalInitFailed = false;
		bool m_dumpEnabled = false;
		bool m_sharedCapture = false; // ux0:data/sample_capture.txt: dump frames 1/40, exit
		bool m_benchEnabled = false;  // ux0:data/sample_bench.txt present
		uint32_t m_benchFrames = 200u;
		uint32_t m_benchWarmup = 30u;
		char m_dumpTag[64] = { 0 };
		bool m_initialized = false;
		bool m_terminated = false;
		bool m_finished = false;
	};
} // namespace

int main(void)
{
	VitaGLSamplesApp app;
	return app.run();
}
