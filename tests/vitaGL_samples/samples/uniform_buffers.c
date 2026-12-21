/*
 * Port of the official VitaGL sample uniform_buffers to the sgxl sample harness.
 *
 * Cg vertex/fragment shaders with a uniform block (BlobSettings : BUFFER[0]) bound through
 * glGetUniformBlockIndex/glUniformBlockBinding/glBindBufferBase; a 0.8x0.8 quad is drawn
 * over the blue clear with alpha blending. The original app loop is split into
 * sample_uniform_buffers_init()/sample_uniform_buffers_frame() and all globals/helpers are
 * file-static. Shader compile/link failures are reported and fail init with a reason.
 *
 * Derived from https://subscription.packtpub.com/book/game-development/9781782167020/1/ch01lvl1sec18/using-uniform-blocks-and-uniform-buffer-objects
 */
#include <stdio.h>
#include <string.h>
#include <gxm/constants.h>
#include <vitaGL.h>
#include "sample_vgl_compat.h"

static const char *k_frag_shader = " \
	float3 in TexCoord : TEXCOORD0; \
	uniform BlobSettings { \
		float4 InnerColor; \
		float4 OuterColor; \
		float RadiusInner; \
		float RadiusOuter; \
	} BlobSettings : BUFFER[0]; \
	float4 main() : COLOR { \
		float dx = TexCoord.x - 0.5; \
		float dy = TexCoord.y - 0.5; \
		float dist = sqrt(dx * dx + dy * dy); \
		return lerp( \
			BlobSettings.InnerColor, \
			BlobSettings.OuterColor, \
			smoothstep(BlobSettings.RadiusInner, \
			BlobSettings.RadiusOuter, dist)); \
	}";

static const char *k_vert_shader = " \
	float3 out TexCoord: TEXCOORD0; \
	float4 out gl_Position : POSITION; \
	void main(float3 VertexPosition, float3 VertexTexCoord) { \
		TexCoord = VertexTexCoord; \
		gl_Position = float4(VertexPosition, 1.0); \
	}";

static GLuint compile_cg_shader(GLenum type, const char *source, const char *stage_name)
{
	GLuint shader = glCreateShader(type);
	GLint compiled = 0;
	GLsizei log_length = 0;
	char info_log[1024];

	if (shader == 0)
	{
		printf("uniform_buffers: glCreateShader(%s) failed\n", stage_name);
		return 0;
	}
	glShaderSource(shader, 1, &source, NULL);
	glCompileShader(shader);
	glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
	if (compiled != GL_TRUE)
	{
		info_log[0] = '\0';
		glGetShaderInfoLog(shader, (GLsizei)sizeof(info_log), &log_length, info_log);
		info_log[sizeof(info_log) - 1] = '\0';
		printf("uniform_buffers: %s shader compile failed (status=%d): %s\n",
			stage_name, (int)compiled, info_log);
		return 0;
	}
	return shader;
}

int sample_uniform_buffers_init(void)
{
	GLuint vshad;
	GLuint fshad;
	GLuint prog;
	GLuint blockIndex;
	GLuint uboHandle;
	GLfloat outerColor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	GLfloat innerColor[4] = {1.0f, 1.0f, 0.75f, 1.0f};
	GLfloat innerRadius = 0.25f;
	GLfloat outerRadius = 0.45f;
	float blockBuffer[10];
	float positionData[18] = {
		-0.8f, -0.8f, 0.0f,
		0.8f, -0.8f, 0.0f,
		0.8f, 0.8f, 0.0f,
		-0.8f, -0.8f, 0.0f,
		0.8f, 0.8f, 0.0f,
		-0.8f, 0.8f, 0.0f
	};
	float tcData[12] = {
		0.0f, 0.0f,
		1.0f, 0.0f,
		1.0f, 1.0f,
		0.0f, 0.0f,
		1.0f, 1.0f,
		0.0f, 1.0f
	};
	GLuint vboHandles[2];
	GLuint positionBufferHandle;
	GLuint tcBufferHandle;
	GLint linked = 0;
	GLsizei log_length = 0;
	char info_log[1024];

	// Initializing graphics device (original sample requests 4x MSAA; sgxl falls back to no
	// MSAA with a warning while keeping the same 960x544 display configuration).
	if (!SAMPLE_VGL_INIT_OK(vglInitExtended(0, 960, 544, 4 * 1024 * 1024, SCE_GXM_MULTISAMPLE_4X)))
	{
		printf("uniform_buffers: vglInitExtended(960x544, MSAA_4X) failed\n");
		return 1;
	}

	// Setting screen clear color
	glViewport(0, 0, 960, 544);
	glClearColor(0.26f, 0.46f, 0.98f, 1.0f);

	// Compiling our shaders
	vshad = compile_cg_shader(GL_CG_VERTEX_SHADER_EXT, k_vert_shader, "vertex");
	if (vshad == 0)
	{
		return 1;
	}
	fshad = compile_cg_shader(GL_CG_FRAGMENT_SHADER_EXT, k_frag_shader, "fragment");
	if (fshad == 0)
	{
		return 1;
	}

	// Creating our program
	prog = glCreateProgram();
	if (prog == 0)
	{
		printf("uniform_buffers: glCreateProgram failed\n");
		return 1;
	}
	glAttachShader(prog, vshad);
	glAttachShader(prog, fshad);
	glBindAttribLocation(prog, 0, "VertexPosition");
	glBindAttribLocation(prog, 1, "VertexTexCoord");
	glLinkProgram(prog);
	glGetProgramiv(prog, GL_LINK_STATUS, &linked);
	if (linked != GL_TRUE)
	{
		info_log[0] = '\0';
		glGetProgramInfoLog(prog, (GLsizei)sizeof(info_log), &log_length, info_log);
		info_log[sizeof(info_log) - 1] = '\0';
		printf("uniform_buffers: program link failed (status=%d): %s\n", (int)linked, info_log);
		return 1;
	}
	glUseProgram(prog);

	// Setup binding for our uniform block.
	blockIndex = glGetUniformBlockIndex(prog, "BlobSettings");
	glUniformBlockBinding(prog, blockIndex, 0);
	printf("uniform_buffers: BlobSettings blockIndex=0x%08X\n", (unsigned)blockIndex);

	// Setting up our UBO
	glGenBuffers(1, &uboHandle);
	glBindBuffer(GL_UNIFORM_BUFFER, uboHandle);
	memcpy(blockBuffer, innerColor, 4 * sizeof(GLfloat));
	memcpy(&blockBuffer[4], outerColor, 4 * sizeof(GLfloat));
	memcpy(&blockBuffer[8], &innerRadius, sizeof(GLfloat));
	memcpy(&blockBuffer[9], &outerRadius, sizeof(GLfloat));
	glBufferData(GL_UNIFORM_BUFFER, (GLsizei)(10 * sizeof(float)), blockBuffer, GL_DYNAMIC_DRAW);
	glBindBufferBase(GL_UNIFORM_BUFFER, 0, uboHandle);

	// Create and populate the buffer objects
	glGenBuffers(2, vboHandles);
	positionBufferHandle = vboHandles[0];
	tcBufferHandle = vboHandles[1];
	glBindBuffer(GL_ARRAY_BUFFER, positionBufferHandle);
	glBufferData(GL_ARRAY_BUFFER, (GLsizei)(18 * sizeof(float)), positionData, GL_STATIC_DRAW);
	glBindBuffer(GL_ARRAY_BUFFER, tcBufferHandle);
	glBufferData(GL_ARRAY_BUFFER, (GLsizei)(12 * sizeof(float)), tcData, GL_STATIC_DRAW);

	// Bind our buffer objects
	glEnableVertexAttribArray(0); // Vertex position
	glEnableVertexAttribArray(1); // Vertex texture coords
	glBindBuffer(GL_ARRAY_BUFFER, positionBufferHandle);
	glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, (GLubyte *)NULL);
	glBindBuffer(GL_ARRAY_BUFFER, tcBufferHandle);
	glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, (GLubyte *)NULL);

	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	return 0;
}

void sample_uniform_buffers_frame(void)
{
	// Clear color and depth buffers
	glClear(GL_COLOR_BUFFER_BIT);

	// Draw our object
	glDrawArrays(GL_TRIANGLES, 0, 6);

	// Performing buffer swap
	vglSwapBuffers(GL_FALSE);
}
