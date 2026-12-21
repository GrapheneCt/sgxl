// Option / feature test for the SGXL compile-time options and FBO MSAA.
//
// Triggered by ux0:data/sgxl_options_test.txt; the first token selects the subtest:
//   fbomsaa, texsize, ubo, unpure_tex, unpure_coords, all.
// Each subtest renders into small off-screen FBOs and validates pixels by readback. The
// options-only subtests are expected to fail on a default build (they exercise translator /
// upload / FFP paths that only exist with the corresponding SGXL_OPTION_* compile option).

#include "options_test.h"
#include "test_app.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sgxl.h>
#include <vitaGL.h>

namespace
{
	int s_pass = 0;
	int s_fail = 0;

	void check(sgt::Logger &log, bool condition, const char *name)
	{
		if (condition)
		{
			s_pass++;
			log.info("OPTIONS_TEST PASS %s", name);
		}
		else
		{
			s_fail++;
			log.error("OPTIONS_TEST FAIL %s", name);
		}
	}

	void checkNear(sgt::Logger &log, bool condition, const char *name, const char *detail)
	{
		if (condition)
		{
			s_pass++;
			log.info("OPTIONS_TEST PASS %s", name);
		}
		else
		{
			s_fail++;
			log.error("OPTIONS_TEST FAIL %s (%s)", name, detail);
		}
	}

	struct Rgba
	{
		uint8_t r, g, b, a;
	};

	bool nearByte(uint8_t value, int expected, int tolerance)
	{
		return abs((int)value - expected) <= tolerance;
	}

	Rgba readPixel(int x, int y)
	{
		Rgba pixel = { 0, 0, 0, 0 };
		glFinish();
		glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &pixel);
		return pixel;
	}

	void clearGLErrors()
	{
		while (glGetError() != GL_NO_ERROR)
		{
		}
	}

	GLuint compileShader(sgt::Logger &log, GLenum type, const char *source, const char *name)
	{
		GLuint shader = glCreateShader(type);
		if (shader == 0)
		{
			log.error("OPTIONS_TEST shader %s: glCreateShader failed", name);
			return 0;
		}
		glShaderSource(shader, 1, &source, 0);
		glCompileShader(shader);
		GLint compiled = 0;
		glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
		if (compiled == GL_FALSE)
		{
			char info[768];
			GLsizei length = 0;
			memset(info, 0, sizeof(info));
			glGetShaderInfoLog(shader, (GLsizei)sizeof(info) - 1, &length, info);
			log.error("OPTIONS_TEST shader %s compile failed: %s", name, info);
			glDeleteShader(shader);
			return 0;
		}
		return shader;
	}

	GLuint linkProgram(sgt::Logger &log, const char *vertexSource, const char *fragmentSource,
		const char *name, bool texCoords)
	{
		GLuint vs = compileShader(log, GL_VERTEX_SHADER, vertexSource, name);
		GLuint fs = compileShader(log, GL_FRAGMENT_SHADER, fragmentSource, name);
		if (vs == 0 || fs == 0)
		{
			if (vs != 0) { glDeleteShader(vs); }
			if (fs != 0) { glDeleteShader(fs); }
			return 0;
		}
		GLuint program = glCreateProgram();
		glAttachShader(program, vs);
		glAttachShader(program, fs);
		glBindAttribLocation(program, 0, "aPos");
		if (texCoords)
		{
			glBindAttribLocation(program, 1, "aTexCoord");
		}
		glLinkProgram(program);
		glDeleteShader(vs);
		glDeleteShader(fs);
		GLint linked = 0;
		glGetProgramiv(program, GL_LINK_STATUS, &linked);
		if (linked == GL_FALSE)
		{
			char info[768];
			GLsizei length = 0;
			memset(info, 0, sizeof(info));
			glGetProgramInfoLog(program, (GLsizei)sizeof(info) - 1, &length, info);
			log.error("OPTIONS_TEST program %s link failed: %s", name, info);
			glDeleteProgram(program);
			return 0;
		}
		return program;
	}

	GLuint makeBuffer(const void *data, size_t bytes)
	{
		GLuint buffer = 0;
		glGenBuffers(1, &buffer);
		glBindBuffer(GL_ARRAY_BUFFER, buffer);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)bytes, data, GL_STATIC_DRAW);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		return buffer;
	}

	GLuint makeTexture(int width, int height, uint8_t r, uint8_t g, uint8_t b, uint8_t a)
	{
		uint8_t *pixels = (uint8_t *)malloc((size_t)width * (size_t)height * 4u);
		if (pixels == 0)
		{
			return 0;
		}
		for (int i = 0; i < width * height; i++)
		{
			pixels[i * 4 + 0] = r;
			pixels[i * 4 + 1] = g;
			pixels[i * 4 + 2] = b;
			pixels[i * 4 + 3] = a;
		}
		GLuint texture = 0;
		glGenTextures(1, &texture);
		glBindTexture(GL_TEXTURE_2D, texture);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA,
			GL_UNSIGNED_BYTE, pixels);
		free(pixels);
		return texture;
	}

	GLuint makeColorFbo(int size, GLuint *outTexture)
	{
		GLuint texture = makeTexture(size, size, 0, 0, 0, 255);
		GLuint fbo = 0;
		glGenFramebuffers(1, &fbo);
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
		if (outTexture != 0)
		{
			*outTexture = texture;
		}
		return fbo;
	}

	void drawQuad(GLuint program, GLuint positionBuffer, GLuint uvBuffer, float z)
	{
		glUseProgram(program);
		glBindBuffer(GL_ARRAY_BUFFER, positionBuffer);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
		if (uvBuffer != 0)
		{
			glBindBuffer(GL_ARRAY_BUFFER, uvBuffer);
			glEnableVertexAttribArray(1);
			glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, 0);
		}
		const GLint zLocation = glGetUniformLocation(program, "uZ");
		if (zLocation >= 0)
		{
			glUniform1f(zLocation, z);
		}
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glDisableVertexAttribArray(0);
		if (uvBuffer != 0)
		{
			glDisableVertexAttribArray(1);
		}
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glUseProgram(0);
	}

	const float kQuadPositions[8] =
	{
		-1.0f, -1.0f,
		 1.0f, -1.0f,
		-1.0f,  1.0f,
		 1.0f,  1.0f
	};
	const float kQuadUvs[8] =
	{
		0.0f, 0.0f,
		1.0f, 0.0f,
		0.0f, 1.0f,
		1.0f, 1.0f
	};

	void setFboViewport(int width, int height, int size)
	{
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, width, height);
		glDisable(GL_SCISSOR_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_STENCIL_TEST);
		glDisable(GL_CULL_FACE);
		glDisable(GL_LIGHTING);
		glDisable(GL_TEXTURE_2D);
		glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
		glDepthMask(GL_TRUE);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		// size parameter is only here to make call sites self-describing; the caller sets
		// the FBO viewport after binding its target.
		(void)size;
	}

	// -------------------------------------------------------------------------
	// FBO MSAA (glFramebufferTexture2DMultisample + GL_EXT_multisampled_render_to_texture)
	// -------------------------------------------------------------------------
	void testFboMsaa(sgt::Logger &log)
	{
		log.info("OPTIONS_TEST BEGIN fbomsaa");
		const int size = 64;
		const char *extensions = (const char *)glGetString(GL_EXTENSIONS);
		check(log, extensions != 0 &&
			strstr(extensions, "GL_EXT_multisampled_render_to_texture") != 0,
			"fbomsaa_extension_advertised");
		GLint maxSamples = 0;
		glGetIntegerv(GL_MAX_SAMPLES_EXT, &maxSamples);
		check(log, maxSamples == 4, "fbomsaa_max_samples_4");

		static const char *vertexSource =
			"attribute vec2 aPos;\n"
			"uniform float uZ;\n"
			"void main() { gl_Position = vec4(aPos, uZ, 1.0); }\n";
		static const char *fragmentSource =
			"precision mediump float;\n"
			"uniform vec4 uColor;\n"
			"void main() { gl_FragColor = uColor; }\n";
		GLuint program = linkProgram(log, vertexSource, fragmentSource, "fbomsaa", false);
		check(log, program != 0, "fbomsaa_program");
		if (program == 0)
		{
			return;
		}
		GLuint posBuffer = makeBuffer(kQuadPositions, sizeof(kQuadPositions));
		// An inset axis-aligned quad gives both horizontal and vertical edges so any GXM MSAA
		// sample pattern (2x is 1x2, 4x is 2x2) produces partial-coverage pixels.
		const float insetQuad[8] =
		{
			-0.73f, -0.73f,
			 0.73f, -0.73f,
			 0.73f,  0.73f,
			-0.73f,  0.73f
		};
		GLuint triBuffer = makeBuffer(insetQuad, sizeof(insetQuad));
		GLint uColorLocation = glGetUniformLocation(program, "uColor");
		glUseProgram(program);
		glUniform4f(uColorLocation, 0.0f, 1.0f, 0.0f, 1.0f);

		GLuint msaaTexture = 0;
		GLuint msaaFbo = makeColorFbo(size, &msaaTexture);
		GLuint normalTexture = 0;
		GLuint normalFbo = makeColorFbo(size, &normalTexture);
		GLuint extTexture = 0;
		GLuint extFbo = makeColorFbo(size, &extTexture);

		glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo);
		glViewport(0, 0, size, size);
		clearGLErrors();
		glFramebufferTexture2DMultisample(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_TEXTURE_2D, msaaTexture, 0, 4);
		const GLenum msaaError = glGetError();
		check(log, msaaError == GL_NO_ERROR, "fbomsaa_attach_no_error");
		check(log, glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
			"fbomsaa_framebuffer_complete");
		GLint samples = 0;
		glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT, &samples);
		check(log, samples == 4, "fbomsaa_attachment_samples_4");

		// Render the diagonal triangle into the 4x MSAA FBO.
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glUseProgram(program);
		glUniform4f(uColorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
		const GLint zLocation = glGetUniformLocation(program, "uZ");
		glUniform1f(zLocation, 0.0f);
		glBindBuffer(GL_ARRAY_BUFFER, triBuffer);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glDisableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glUseProgram(0);
		glFinish();
		uint8_t msaaPixels[64 * 64 * 4];
		glReadPixels(0, 0, size, size, GL_RGBA, GL_UNSIGNED_BYTE, msaaPixels);
		int msaaBlend = 0;
		int msaaGreen = 0;
		int msaaRed = 0;
		for (int i = 0; i < size * size; i++)
		{
			const uint8_t r = msaaPixels[i * 4 + 0];
			const uint8_t g = msaaPixels[i * 4 + 1];
			if (r > 220 && g < 40) { msaaRed++; }
			if (g > 220 && r < 40) { msaaGreen++; }
			if (r > 16 && g > 16 && r < 240 && g < 240) { msaaBlend++; }
		}
		check(log, msaaRed > 100 && msaaGreen > 100, "fbomsaa_rendered_red_green");
		check(log, msaaBlend > 0, "fbomsaa_edge_samples_resolved");

		// Same triangle into a single-sample FBO: no intermediate pixels, image differs.
		glBindFramebuffer(GL_FRAMEBUFFER, normalFbo);
		glViewport(0, 0, size, size);
		glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glUseProgram(program);
		glUniform4f(uColorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
		glUniform1f(zLocation, 0.0f);
		glBindBuffer(GL_ARRAY_BUFFER, triBuffer);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glDisableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glUseProgram(0);
		glFinish();
		uint8_t normalPixels[64 * 64 * 4];
		glReadPixels(0, 0, size, size, GL_RGBA, GL_UNSIGNED_BYTE, normalPixels);
		int normalBlend = 0;
		for (int i = 0; i < size * size; i++)
		{
			const uint8_t r = normalPixels[i * 4 + 0];
			const uint8_t g = normalPixels[i * 4 + 1];
			if (r > 16 && g > 16 && r < 240 && g < 240) { normalBlend++; }
		}
		check(log, normalBlend == 0, "fbomsaa_single_sample_no_blend");
		check(log, memcmp(msaaPixels, normalPixels, sizeof(msaaPixels)) != 0,
			"fbomsaa_msaa_differs_from_single");

		// Re-attaching the texture with plain glFramebufferTexture2D must restore
		// single-sample rendering (the FBO MSAA state is reset).
		glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo);
		glViewport(0, 0, size, size);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
			msaaTexture, 0);
		check(log, glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
			"fbomsaa_plain_reattach_complete");
		glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glUseProgram(program);
		glUniform4f(uColorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
		glUniform1f(zLocation, 0.0f);
		glBindBuffer(GL_ARRAY_BUFFER, triBuffer);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glDisableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glUseProgram(0);
		glFinish();
		uint8_t revertedPixels[64 * 64 * 4];
		glReadPixels(0, 0, size, size, GL_RGBA, GL_UNSIGNED_BYTE, revertedPixels);
		int revertedBlend = 0;
		for (int i = 0; i < size * size; i++)
		{
			const uint8_t r = revertedPixels[i * 4 + 0];
			const uint8_t g = revertedPixels[i * 4 + 1];
			if (r > 16 && g > 16 && r < 240 && g < 240) { revertedBlend++; }
		}
		check(log, revertedBlend == 0, "fbomsaa_plain_reattach_resets_msaa");

		// EXT-suffixed entry point (GL_EXT_multisampled_render_to_texture).
		glBindFramebuffer(GL_FRAMEBUFFER, extFbo);
		glViewport(0, 0, size, size);
		clearGLErrors();
		glFramebufferTexture2DMultisampleEXT(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_TEXTURE_2D, extTexture, 0, 4);
		check(log, glGetError() == GL_NO_ERROR, "fbomsaa_ext_attach_no_error");
		glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glUseProgram(program);
		glUniform4f(uColorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
		glUniform1f(zLocation, 0.0f);
		glBindBuffer(GL_ARRAY_BUFFER, triBuffer);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glDisableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glUseProgram(0);
		glFinish();
		uint8_t extPixels[64 * 64 * 4];
		glReadPixels(0, 0, size, size, GL_RGBA, GL_UNSIGNED_BYTE, extPixels);
		int extBlend = 0;
		for (int i = 0; i < size * size; i++)
		{
			const uint8_t r = extPixels[i * 4 + 0];
			const uint8_t g = extPixels[i * 4 + 1];
			if (r > 16 && g > 16 && r < 240 && g < 240) { extBlend++; }
		}
		check(log, extBlend > 0, "fbomsaa_ext_entry_resolves");

		// 2x mode (samples=2) and its query; must also resolve edge coverage.
		glBindFramebuffer(GL_FRAMEBUFFER, extFbo);
		glViewport(0, 0, size, size);
		clearGLErrors();
		glFramebufferTexture2DMultisample(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_TEXTURE_2D, extTexture, 0, 2);
		check(log, glGetError() == GL_NO_ERROR, "fbomsaa_2x_attach_ok");
		GLint samples2 = 0;
		glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT, &samples2);
		check(log, samples2 == 2, "fbomsaa_2x_attachment_samples_2");
		glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glUseProgram(program);
		glUniform4f(uColorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
		glUniform1f(zLocation, 0.0f);
		glBindBuffer(GL_ARRAY_BUFFER, triBuffer);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glDisableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glUseProgram(0);
		glFinish();
		uint8_t pixels2x[64 * 64 * 4];
		glReadPixels(0, 0, size, size, GL_RGBA, GL_UNSIGNED_BYTE, pixels2x);
		int blend2x = 0;
		for (int i = 0; i < size * size; i++)
		{
			const uint8_t r = pixels2x[i * 4 + 0];
			const uint8_t g = pixels2x[i * 4 + 1];
			if (r > 16 && g > 16 && r < 240 && g < 240) { blend2x++; }
		}
		check(log, blend2x > 0, "fbomsaa_2x_edge_samples_resolved");

		// MSAA renderbuffer colour attachment + colour readback.
		GLuint colorRb = 0;
		glGenRenderbuffers(1, &colorRb);
		glBindRenderbuffer(GL_RENDERBUFFER, colorRb);
		clearGLErrors();
		glRenderbufferStorageMultisampleEXT(GL_RENDERBUFFER, 4, GL_RGBA8_OES, size, size);
		check(log, glGetError() == GL_NO_ERROR, "fbomsaa_color_rb_storage_ok");
		GLint rbSamples = 0;
		glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES_EXT, &rbSamples);
		check(log, rbSamples == 4, "fbomsaa_color_rb_samples_4");
		GLuint colorRbFbo = 0;
		glGenFramebuffers(1, &colorRbFbo);
		glBindFramebuffer(GL_FRAMEBUFFER, colorRbFbo);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER,
			colorRb);
		check(log, glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
			"fbomsaa_color_rb_fbo_complete");
		glViewport(0, 0, size, size);
		glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glUseProgram(program);
		glUniform4f(uColorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
		glUniform1f(zLocation, 0.0f);
		glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glDisableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glUseProgram(0);
		Rgba rbPixel = readPixel(size / 2, size / 2);
		check(log, rbPixel.g > 200 && rbPixel.r < 60 && rbPixel.b < 60,
			"fbomsaa_color_rb_readback_green");

		// MSAA depth renderbuffer: sample-rate depth surface, depth test must work.
		GLuint depthRb = 0;
		glGenRenderbuffers(1, &depthRb);
		glBindRenderbuffer(GL_RENDERBUFFER, depthRb);
		clearGLErrors();
		glRenderbufferStorageMultisampleEXT(GL_RENDERBUFFER, 4, GL_DEPTH_COMPONENT16,
			size, size);
		check(log, glGetError() == GL_NO_ERROR, "fbomsaa_depth_rb_storage_ok");
		glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo);
		glFramebufferTexture2DMultisample(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_TEXTURE_2D, msaaTexture, 0, 4);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER,
			depthRb);
		check(log, glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
			"fbomsaa_depth_fbo_complete");
		glViewport(0, 0, size, size);
		glEnable(GL_DEPTH_TEST);
		glDepthFunc(GL_LESS);
		glDepthMask(GL_TRUE);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClearDepthf(1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		glUseProgram(program);
		glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
		glUniform1f(zLocation, -0.5f);
		glUniform4f(uColorLocation, 1.0f, 0.0f, 0.0f, 1.0f);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glUniform1f(zLocation, 0.5f);
		glUniform4f(uColorLocation, 0.0f, 1.0f, 0.0f, 1.0f);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glDisableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glUseProgram(0);
		glDisable(GL_DEPTH_TEST);
		Rgba depthPixel = readPixel(size / 2, size / 2);
		check(log, depthPixel.r > 200 && depthPixel.g < 60,
			"fbomsaa_sample_rate_depth_test_red");

		// Validation errors.
		glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo);
		clearGLErrors();
		glFramebufferTexture2DMultisample(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_TEXTURE_2D, msaaTexture, 0, 5);
		check(log, glGetError() == GL_INVALID_VALUE, "fbomsaa_invalid_samples_5");
		clearGLErrors();
		glFramebufferTexture2DMultisample(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_TEXTURE_2D, msaaTexture, 0, -1);
		check(log, glGetError() == GL_INVALID_VALUE, "fbomsaa_invalid_samples_neg");
		clearGLErrors();
		glFramebufferTexture2DMultisample(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			GL_TEXTURE_2D, msaaTexture, 1, 2);
		check(log, glGetError() == GL_INVALID_VALUE, "fbomsaa_invalid_level");
		clearGLErrors();
		glFramebufferTexture2DMultisample(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
			GL_TEXTURE_2D, msaaTexture, 0, 2);
		check(log, glGetError() == GL_INVALID_ENUM, "fbomsaa_invalid_attachment");
		clearGLErrors();

		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glDeleteFramebuffers(1, &colorRbFbo);
		glDeleteRenderbuffers(1, &colorRb);
		glDeleteRenderbuffers(1, &depthRb);
		glDeleteFramebuffers(1, &msaaFbo);
		glDeleteFramebuffers(1, &normalFbo);
		glDeleteFramebuffers(1, &extFbo);
		glDeleteTextures(1, &msaaTexture);
		glDeleteTextures(1, &normalTexture);
		glDeleteTextures(1, &extTexture);
		glDeleteBuffers(1, &posBuffer);
		glDeleteBuffers(1, &triBuffer);
		glDeleteProgram(program);
		glUseProgram(0);
		setFboViewport(960, 544, 0);
		log.info("OPTIONS_TEST END fbomsaa");
	}

	// -------------------------------------------------------------------------
	// GLSL textureSize()
	// -------------------------------------------------------------------------
	void testGlslTextureSize(sgt::Logger &log)
	{
		log.info("OPTIONS_TEST BEGIN texsize");
		const int size = 32;
		static const char *vertexSource =
			"attribute vec2 aPos;\n"
			"attribute vec2 aTexCoord;\n"
			"varying vec2 vUV;\n"
			"void main() { vUV = aTexCoord; gl_Position = vec4(aPos, 0.0, 1.0); }\n";
		static const char *fragmentSource =
			"precision mediump float;\n"
			"uniform sampler2D texA;\n"
			"uniform sampler2D texB;\n"
			"varying vec2 vUV;\n"
			"void main()\n"
			"{\n"
			"    vec2 a = vec2(textureSize(texA, 0));\n"
			"    vec2 b = vec2(textureSize(texB, 0));\n"
			"    vec4 dims = vec4(a.x / 64.0, a.y / 32.0, b.x / 32.0, b.y / 16.0);\n"
			"    // Sampling keeps the sampler uniforms active (textureSize itself never reads\n"
			"    // them); both textures are white, so the sampled product is 1.\n"
			"    gl_FragColor = dims * texture2D(texA, vUV) * texture2D(texB, vUV);\n"
			"}\n";
		GLuint program = linkProgram(log, vertexSource, fragmentSource, "texsize", true);
		check(log, program != 0, "texsize_program_compiles");
		if (program == 0)
		{
			return;
		}
		GLuint fbo = makeColorFbo(size, 0);
		GLuint posBuffer = makeBuffer(kQuadPositions, sizeof(kQuadPositions));
		GLuint uvBuffer = makeBuffer(kQuadUvs, sizeof(kQuadUvs));
		GLuint texA = makeTexture(16, 8, 255, 255, 255, 255);
		GLuint texB = makeTexture(32, 16, 255, 255, 255, 255);
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glViewport(0, 0, size, size);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glActiveTexture(GL_TEXTURE2);
		glBindTexture(GL_TEXTURE_2D, texA);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, texB);
		glUseProgram(program);
		glUniform1i(glGetUniformLocation(program, "texA"), 2);
		glUniform1i(glGetUniformLocation(program, "texB"), 1);
		glUseProgram(0);
		drawQuad(program, posBuffer, uvBuffer, 0.0f);
		Rgba pixel = readPixel(size / 2, size / 2);
		char detail[96];
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
			pixel.b, pixel.a);
		checkNear(log, nearByte(pixel.r, 64, 4) && nearByte(pixel.g, 64, 4) &&
			nearByte(pixel.b, 255, 4) && nearByte(pixel.a, 255, 4),
			"texsize_initial_dimensions", detail);

		// Resize texA (32x16) without touching uniforms: the next draw must update the
		// hidden textureSize uniform automatically.
		glActiveTexture(GL_TEXTURE2);
		glBindTexture(GL_TEXTURE_2D, texA);
		uint8_t white32x16[32 * 16 * 4];
		for (int i = 0; i < 32 * 16; i++)
		{
			white32x16[i * 4 + 0] = 255;
			white32x16[i * 4 + 1] = 255;
			white32x16[i * 4 + 2] = 255;
			white32x16[i * 4 + 3] = 255;
		}
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 32, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			white32x16);
		drawQuad(program, posBuffer, uvBuffer, 0.0f);
		pixel = readPixel(size / 2, size / 2);
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
			pixel.b, pixel.a);
		checkNear(log, nearByte(pixel.r, 128, 4) && nearByte(pixel.g, 128, 4) &&
			nearByte(pixel.b, 255, 4) && nearByte(pixel.a, 255, 4),
			"texsize_updates_after_texture_resize", detail);

		// textureSize() on an otherwise-unused sampler: Cg drops the sampler; the hidden size
		// uniform must still resolve to the GL-default texture unit 0.
		static const char *vertexOnlySource =
			"attribute vec2 aPos;\n"
			"void main() { gl_Position = vec4(aPos, 0.0, 1.0); }\n";
		static const char *fragmentOnlySource =
			"precision mediump float;\n"
			"uniform sampler2D texA;\n"
			"void main()\n"
			"{\n"
			"    vec2 a = vec2(textureSize(texA, 0));\n"
			"    gl_FragColor = vec4(a.x / 64.0, a.y / 32.0, 0.0, 1.0);\n"
			"}\n";
		GLuint onlyProgram = linkProgram(log, vertexOnlySource, fragmentOnlySource,
			"texsize_unused_sampler", false);
		check(log, onlyProgram != 0, "texsize_unused_sampler_program");
		if (onlyProgram != 0)
		{
			GLuint texC = makeTexture(32, 16, 255, 255, 255, 255);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, texC);
			drawQuad(onlyProgram, posBuffer, 0, 0.0f);
			pixel = readPixel(size / 2, size / 2);
			snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
				pixel.b, pixel.a);
			checkNear(log, nearByte(pixel.r, 128, 4) && nearByte(pixel.g, 128, 4) &&
				pixel.b < 40 && nearByte(pixel.a, 255, 4),
				"texsize_unused_sampler_unit0", detail);
			glBindTexture(GL_TEXTURE_2D, 0);
			glDeleteTextures(1, &texC);
			glDeleteProgram(onlyProgram);
		}

		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glDeleteBuffers(1, &posBuffer);
		glDeleteBuffers(1, &uvBuffer);
		glDeleteTextures(1, &texA);
		glDeleteTextures(1, &texB);
		glDeleteFramebuffers(1, &fbo);
		glDeleteProgram(program);
		setFboViewport(960, 544, 0);
		log.info("OPTIONS_TEST END texsize");
	}

	// -------------------------------------------------------------------------
	// GLSL uniform blocks (HAVE_GLSL_UBOS equivalent)
	// -------------------------------------------------------------------------
	void testGlslUbo(sgt::Logger &log)
	{
		log.info("OPTIONS_TEST BEGIN ubo");
		const int size = 32;
		GLuint posBuffer = makeBuffer(kQuadPositions, sizeof(kQuadPositions));
		GLuint uvBuffer = makeBuffer(kQuadUvs, sizeof(kQuadUvs));
		GLuint fbo = makeColorFbo(size, 0);
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glViewport(0, 0, size, size);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);

		// Fragment-stage block.
		static const char *vertexSource =
			"attribute vec2 aPos;\n"
			"void main() { gl_Position = vec4(aPos, 0.0, 1.0); }\n";
		static const char *fragmentSource =
			"precision mediump float;\n"
			"uniform BlobSettings { vec4 fillColor; } blob;\n"
			"void main() { gl_FragColor = blob.fillColor; }\n";
		GLuint program = linkProgram(log, vertexSource, fragmentSource, "ubo_frag", false);
		check(log, program != 0, "ubo_fragment_program_compiles");
		if (program != 0)
		{
			GLuint blockIndex = glGetUniformBlockIndex(program, "BlobSettings");
			check(log, blockIndex != 0xFFFFFFFFu, "ubo_fragment_block_index_valid");
			glUniformBlockBinding(program, blockIndex, 0);
			GLuint ubo = 0;
			glGenBuffers(1, &ubo);
			glBindBuffer(GL_UNIFORM_BUFFER, ubo);
			const float green[4] = { 0.2f, 0.8f, 0.4f, 1.0f };
			glBufferData(GL_UNIFORM_BUFFER, sizeof(green), green, GL_DYNAMIC_DRAW);
			glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
			clearGLErrors();
			drawQuad(program, posBuffer, 0, 0.0f);
			Rgba pixel = readPixel(size / 2, size / 2);
			char detail[96];
			snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
				pixel.b, pixel.a);
			checkNear(log, nearByte(pixel.r, 51, 5) && nearByte(pixel.g, 204, 5) &&
				nearByte(pixel.b, 102, 5) && nearByte(pixel.a, 255, 5),
				"ubo_fragment_binding_green", detail);
			// Update the UBO contents; the next draw must see the new colour.
			const float purple[4] = { 0.9f, 0.1f, 0.3f, 1.0f };
			glBufferData(GL_UNIFORM_BUFFER, sizeof(purple), purple, GL_DYNAMIC_DRAW);
			drawQuad(program, posBuffer, 0, 0.0f);
			pixel = readPixel(size / 2, size / 2);
			snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
				pixel.b, pixel.a);
			checkNear(log, nearByte(pixel.r, 230, 5) && nearByte(pixel.g, 26, 5) &&
				nearByte(pixel.b, 77, 5) && nearByte(pixel.a, 255, 5),
				"ubo_fragment_update_visible", detail);
			check(log, glGetError() == GL_NO_ERROR, "ubo_fragment_no_gl_error");
			glBindBuffer(GL_UNIFORM_BUFFER, 0);
			glDeleteBuffers(1, &ubo);
			glDeleteProgram(program);
		}

		// Vertex-stage block: colour comes from the vertex shader's UBO.
		static const char *vertexUboSource =
			"attribute vec2 aPos;\n"
			"uniform BlobSettings { vec4 fillColor; } blob;\n"
			"varying vec4 vColor;\n"
			"void main() { vColor = blob.fillColor; gl_Position = vec4(aPos, 0.0, 1.0); }\n";
		static const char *fragmentVaryingSource =
			"precision mediump float;\n"
			"varying vec4 vColor;\n"
			"void main() { gl_FragColor = vColor; }\n";
		GLuint vertexProgram = linkProgram(log, vertexUboSource, fragmentVaryingSource,
			"ubo_vert", false);
		check(log, vertexProgram != 0, "ubo_vertex_program_compiles");
		if (vertexProgram != 0)
		{
			GLuint blockIndex = glGetUniformBlockIndex(vertexProgram, "BlobSettings");
			check(log, blockIndex != 0xFFFFFFFFu, "ubo_vertex_block_index_valid");
			glUniformBlockBinding(vertexProgram, blockIndex, 0);
			GLuint ubo = 0;
			glGenBuffers(1, &ubo);
			glBindBuffer(GL_UNIFORM_BUFFER, ubo);
			const float blue[4] = { 0.1f, 0.2f, 0.9f, 1.0f };
			glBufferData(GL_UNIFORM_BUFFER, sizeof(blue), blue, GL_DYNAMIC_DRAW);
			glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
			clearGLErrors();
			drawQuad(vertexProgram, posBuffer, 0, 0.0f);
			Rgba pixel = readPixel(size / 2, size / 2);
			char detail[96];
			snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
				pixel.b, pixel.a);
			checkNear(log, nearByte(pixel.r, 26, 5) && nearByte(pixel.g, 51, 5) &&
				nearByte(pixel.b, 230, 5) && nearByte(pixel.a, 255, 5),
				"ubo_vertex_binding_blue", detail);
			check(log, glGetError() == GL_NO_ERROR, "ubo_vertex_no_gl_error");
			glBindBuffer(GL_UNIFORM_BUFFER, 0);
			glDeleteBuffers(1, &ubo);
			glDeleteProgram(vertexProgram);
		}

		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glDeleteBuffers(1, &posBuffer);
		glDeleteBuffers(1, &uvBuffer);
		glDeleteFramebuffers(1, &fbo);
		setFboViewport(960, 544, 0);
		log.info("OPTIONS_TEST END ubo");
	}

	// -------------------------------------------------------------------------
	// UNPURE_TEXTURES
	// -------------------------------------------------------------------------
	void testUnpureTextures(sgt::Logger &log)
	{
		log.info("OPTIONS_TEST BEGIN unpure_tex");
		const int size = 32;
		static const char *vertexSource =
			"attribute vec2 aPos;\n"
			"attribute vec2 aTexCoord;\n"
			"varying vec2 vUV;\n"
			"void main() { vUV = aTexCoord; gl_Position = vec4(aPos, 0.0, 1.0); }\n";
		static const char *fragmentSource =
			"precision mediump float;\n"
			"uniform sampler2D uTex;\n"
			"varying vec2 vUV;\n"
			"void main() { gl_FragColor = texture2D(uTex, vUV); }\n";
		GLuint program = linkProgram(log, vertexSource, fragmentSource, "unpure_tex", true);
		check(log, program != 0, "unpure_tex_program_compiles");
		if (program == 0)
		{
			return;
		}
		GLuint fbo = makeColorFbo(size, 0);
		GLuint posBuffer = makeBuffer(kQuadPositions, sizeof(kQuadPositions));
		GLuint uvBuffer = makeBuffer(kQuadUvs, sizeof(kQuadUvs));
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glViewport(0, 0, size, size);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glUseProgram(program);
		glUniform1i(glGetUniformLocation(program, "uTex"), 0);
		glUseProgram(0);

		// First upload at level 1: with UNPURE_TEXTURES it becomes the effective base level.
		GLuint texture = 0;
		glGenTextures(1, &texture);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, texture);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		uint8_t green[8 * 8 * 4];
		for (int i = 0; i < 8 * 8; i++)
		{
			green[i * 4 + 0] = 0;
			green[i * 4 + 1] = 255;
			green[i * 4 + 2] = 0;
			green[i * 4 + 3] = 255;
		}
		clearGLErrors();
		glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, green);
		check(log, glGetError() == GL_NO_ERROR, "unpure_tex_level1_upload_ok");
		drawQuad(program, posBuffer, uvBuffer, 0.0f);
		Rgba pixel = readPixel(size / 2, size / 2);
		char detail[96];
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
			pixel.b, pixel.a);
		checkNear(log, pixel.g > 220 && pixel.r < 40 && pixel.b < 40,
			"unpure_tex_level1_is_base_green", detail);

		// Sub-upload at the shifted level (original level 1 == effective base 0) updates it.
		uint8_t blue[8 * 8 * 4];
		for (int i = 0; i < 8 * 8; i++)
		{
			blue[i * 4 + 0] = 0;
			blue[i * 4 + 1] = 0;
			blue[i * 4 + 2] = 255;
			blue[i * 4 + 3] = 255;
		}
		clearGLErrors();
		glTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, blue);
		check(log, glGetError() == GL_NO_ERROR, "unpure_tex_level1_subimage_ok");
		drawQuad(program, posBuffer, uvBuffer, 0.0f);
		pixel = readPixel(size / 2, size / 2);
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
			pixel.b, pixel.a);
		checkNear(log, pixel.b > 220 && pixel.r < 40 && pixel.g < 40,
			"unpure_tex_base_subimage_blue", detail);

		// First upload at level 2 (4x4 orange): effective base is that level.
		GLuint texture2 = 0;
		glGenTextures(1, &texture2);
		glBindTexture(GL_TEXTURE_2D, texture2);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		uint8_t orange[4 * 4 * 4];
		for (int i = 0; i < 4 * 4; i++)
		{
			orange[i * 4 + 0] = 255;
			orange[i * 4 + 1] = 128;
			orange[i * 4 + 2] = 0;
			orange[i * 4 + 3] = 255;
		}
		clearGLErrors();
		glTexImage2D(GL_TEXTURE_2D, 2, GL_RGBA, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			orange);
		check(log, glGetError() == GL_NO_ERROR, "unpure_tex_level2_upload_ok");
		drawQuad(program, posBuffer, uvBuffer, 0.0f);
		pixel = readPixel(size / 2, size / 2);
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
			pixel.b, pixel.a);
		checkNear(log, pixel.r > 220 && nearByte(pixel.g, 128, 8) && pixel.b < 40,
			"unpure_tex_level2_is_base_orange", detail);

		// Normal level-0 texture still works (base 0 unchanged).
		GLuint texture3 = makeTexture(8, 8, 0, 255, 255, 255);
		glBindTexture(GL_TEXTURE_2D, texture3);
		clearGLErrors();
		drawQuad(program, posBuffer, uvBuffer, 0.0f);
		pixel = readPixel(size / 2, size / 2);
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
			pixel.b, pixel.a);
		checkNear(log, pixel.g > 220 && pixel.b > 220 && pixel.r < 40,
			"unpure_tex_normal_level0_cyan", detail);
		check(log, glGetError() == GL_NO_ERROR, "unpure_tex_no_gl_error");

		// Native compressed upload whose first level is non-zero (DXT1, 8x8 level 1).
		// Four solid-green DXT1 blocks; the option shifts level 1 to the effective base.
		GLuint texture4 = 0;
		glGenTextures(1, &texture4);
		glBindTexture(GL_TEXTURE_2D, texture4);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		uint8_t dxtGreen[32];
		for (int block = 0; block < 4; block++)
		{
			dxtGreen[block * 8 + 0] = 0xE0; // RGB565 green 0x07E0, little endian
			dxtGreen[block * 8 + 1] = 0x07;
			dxtGreen[block * 8 + 2] = 0x00;
			dxtGreen[block * 8 + 3] = 0x00;
			for (int b = 4; b < 8; b++) { dxtGreen[block * 8 + b] = 0x00; }
		}
		clearGLErrors();
		glCompressedTexImage2D(GL_TEXTURE_2D, 1, 0x83F0u, 8, 8, 0, 32, dxtGreen);
		check(log, glGetError() == GL_NO_ERROR, "unpure_tex_dxt1_level1_upload_ok");
		drawQuad(program, posBuffer, uvBuffer, 0.0f);
		pixel = readPixel(size / 2, size / 2);
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u", pixel.r, pixel.g,
			pixel.b, pixel.a);
		checkNear(log, pixel.g > 200 && pixel.r < 60 && pixel.b < 60,
			"unpure_tex_dxt1_level1_green", detail);

		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glDeleteTextures(1, &texture);
		glDeleteTextures(1, &texture2);
		glDeleteTextures(1, &texture3);
		glDeleteTextures(1, &texture4);
		glDeleteBuffers(1, &posBuffer);
		glDeleteBuffers(1, &uvBuffer);
		glDeleteFramebuffers(1, &fbo);
		glDeleteProgram(program);
		setFboViewport(960, 544, 0);
		log.info("OPTIONS_TEST END unpure_tex");
	}

	// -------------------------------------------------------------------------
	// UNPURE_TEXCOORDS (FFP base texture unit != 0)
	// -------------------------------------------------------------------------
	void testUnpureTexcoords(sgt::Logger &log)
	{
		log.info("OPTIONS_TEST BEGIN unpure_coords");
		const int size = 32;
		GLuint fbo = makeColorFbo(size, 0);
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glViewport(0, 0, size, size);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_LIGHTING);
		glDisable(GL_CULL_FACE);
		glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);

		const float positions[8] =
		{
			-1.0f, -1.0f,
			 1.0f, -1.0f,
			-1.0f,  1.0f,
			 1.0f,  1.0f
		};
		const float uvs[8] =
		{
			0.0f, 0.0f,
			1.0f, 0.0f,
			0.0f, 1.0f,
			1.0f, 1.0f
		};
		glMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		glOrthof(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
		glVertexPointer(2, GL_FLOAT, 0, positions);
		glEnableClientState(GL_VERTEX_ARRAY);

		// Texture only on unit 1; unit 0 stays unbound. TEX1 coordinates drive pass 0.
		// (makeTexture binds on the active unit, which is unit 0 here, so clear that binding.)
		GLuint tex1 = makeTexture(8, 8, 255, 0, 255, 255);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, 0);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, tex1);
		glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
		glEnable(GL_TEXTURE_2D);
		glClientActiveTexture(GL_TEXTURE1);
		glTexCoordPointer(2, GL_FLOAT, 0, uvs);
		glEnableClientState(GL_TEXTURE_COORD_ARRAY);
		glActiveTexture(GL_TEXTURE0);
		glClientActiveTexture(GL_TEXTURE0);
		glDisableClientState(GL_TEXTURE_COORD_ARRAY);
		clearGLErrors();
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		GLenum drawError = glGetError();
		Rgba pixel = readPixel(size / 2, size / 2);
		char detail[96];
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u err=0x%X", pixel.r,
			pixel.g, pixel.b, pixel.a, (unsigned)drawError);
		checkNear(log, nearByte(pixel.r, 255, 6) && pixel.g < 40 &&
			nearByte(pixel.b, 255, 6), "unpure_coords_unit1_magenta", detail);

		// Texture only on unit 2; unit 0/1 unbound. TEX2 drives pass 0.
		GLuint tex2 = makeTexture(8, 8, 0, 255, 0, 255);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, 0);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, 0);
		glActiveTexture(GL_TEXTURE2);
		glBindTexture(GL_TEXTURE_2D, tex2);
		glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
		glEnable(GL_TEXTURE_2D);
		glClientActiveTexture(GL_TEXTURE2);
		glTexCoordPointer(2, GL_FLOAT, 0, uvs);
		glEnableClientState(GL_TEXTURE_COORD_ARRAY);
		glActiveTexture(GL_TEXTURE0);
		glClientActiveTexture(GL_TEXTURE0);
		glDisableClientState(GL_TEXTURE_COORD_ARRAY);
		clearGLErrors();
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		drawError = glGetError();
		pixel = readPixel(size / 2, size / 2);
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u err=0x%X", pixel.r,
			pixel.g, pixel.b, pixel.a, (unsigned)drawError);
		checkNear(log, pixel.g > 220 && pixel.r < 40 && pixel.b < 40,
			"unpure_coords_unit2_green", detail);

		// Normal unit-0 textured FFP still works.
		glActiveTexture(GL_TEXTURE0);
		GLuint tex0 = makeTexture(8, 8, 255, 128, 0, 255);
		glBindTexture(GL_TEXTURE_2D, tex0);
		glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
		glEnable(GL_TEXTURE_2D);
		glClientActiveTexture(GL_TEXTURE0);
		glTexCoordPointer(2, GL_FLOAT, 0, uvs);
		glEnableClientState(GL_TEXTURE_COORD_ARRAY);
		clearGLErrors();
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		drawError = glGetError();
		pixel = readPixel(size / 2, size / 2);
		snprintf(detail, sizeof(detail), "got %u,%u,%u,%u err=0x%X", pixel.r,
			pixel.g, pixel.b, pixel.a, (unsigned)drawError);
		checkNear(log, nearByte(pixel.r, 255, 6) && nearByte(pixel.g, 128, 8) &&
			pixel.b < 40, "unpure_coords_unit0_orange", detail);
		check(log, drawError == GL_NO_ERROR, "unpure_coords_no_gl_error");

		glDisableClientState(GL_TEXTURE_COORD_ARRAY);
		glDisableClientState(GL_VERTEX_ARRAY);
		glDisable(GL_TEXTURE_2D);
		glActiveTexture(GL_TEXTURE0);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glDeleteTextures(1, &tex0);
		glDeleteTextures(1, &tex1);
		glDeleteTextures(1, &tex2);
		glDeleteFramebuffers(1, &fbo);
		setFboViewport(960, 544, 0);
		log.info("OPTIONS_TEST END unpure_coords");
	}
}

void runOptionsTest(sgt::Logger &log, const char *mode)
{
	s_pass = 0;
	s_fail = 0;
	if (mode == 0 || mode[0] == '\0')
	{
		mode = "all";
	}
	log.info("OPTIONS_TEST BEGIN mode=%s", mode);
	const GLboolean initResult = vglInitExtended(0, 960, 544, 0x1000000,
		(SceGxmMultisampleMode)0);
	check(log, initResult != GL_FALSE, "init");
	if (initResult == GL_FALSE)
	{
		log.error("OPTIONS_TEST DONE (FAIL) pass=%d fail=%d", s_pass, s_fail);
		return;
	}
	const bool all = strcmp(mode, "all") == 0;
	if (all || strcmp(mode, "fbomsaa") == 0)
	{
		testFboMsaa(log);
	}
	if (all || strcmp(mode, "texsize") == 0)
	{
		testGlslTextureSize(log);
	}
	if (all || strcmp(mode, "ubo") == 0)
	{
		testGlslUbo(log);
	}
	if (all || strcmp(mode, "unpure_tex") == 0)
	{
		testUnpureTextures(log);
	}
	if (all || strcmp(mode, "unpure_coords") == 0)
	{
		testUnpureTexcoords(log);
	}
	sgxlTerminate();
	log.info("OPTIONS_TEST DONE (%s) pass=%d fail=%d",
		(s_fail == 0) ? "PASS" : "FAIL", s_pass, s_fail);
}
