/*
 * Port of the official VitaGL sample ssao_deferred_rendering (deferred shading:
 * geometry -> G-buffer, SSAO pass, lighting pass; raw Cg shaders, GLM replaced by SCE
 * Vectormath) for the sgxl sample harness.
 *
 * Original: ref/vitagl and stuff/vitaGL/samples/ssao_deferred_rendering/main.cpp
 *
 * Split into sample_ssao_deferred_rendering_init()/sample_ssao_deferred_rendering_frame();
 * all state is file-static. The FBO setup and the three rendering passes follow the original
 * exactly. Port notes:
 *   - GLM -> sample_math.h (SCE Vectormath); uniform uploads use sm::store(). The projection
 *     inverse uses sm::inverseGeneral() (SCE inverse(Matrix4) is affine-only).
 *   - Models and the vertex shaders (plus the geometry shader pair) load from
 *     ux0:data/sgxl_samples/ssao_deferred_rendering/ (deployed from
 *     samples/ssao_deferred_rendering.assets) instead of app0:. The original SSAO/lighting
 *     fragment shaders are loaded from those assets on the original path; the fallback
 *     fragment shaders are inline in this file (below) so the shared assets stay untouched.
 *   - Each program is made current before its uniforms are set: sgxl (like strict GL) keeps
 *     uniforms per current program, while VitaGL's uniform locations addressed a global table.
 *   - std::uniform_real_distribution/std::default_random_engine are replaced by a fixed-seed
 *     xorshift32 local to this file; the kernel/noise generation logic is unchanged and runs
 *     are deterministic.
 *   - The original 4x4 noise texture is built from __fp16 texels but uploaded with
 *     GL_UNSIGNED_BYTE. MSVC has no __fp16, so the texels are stored as float and uploaded
 *     with GL_FLOAT (the type sgxl's RGBA16F upload path interprets correctly).
 *   - Shader compile/link status, GL errors and FBO completeness are checked; missing assets,
 *     shader failures and unsupported resources print a reason and return non-zero from init
 *     instead of opening a message dialog or silently skipping a pass.
 *   - VitaSDK controller aliases are replaced by the official SDK names
 *     (SCE_CTRL_MODE_DIGITALANALOG_WIDE, <ctrl.h>); a failed pad read defaults to neutral so the
 *     default scene stays visible in the harness (which sends no input).
 *
 * Two SSAO paths are kept:
 *
 *   Original path (selected at init when GL_RED textures work, vglGetGxmTexture() returns a
 *   usable descriptor view, and the behavioural depth-alias probe succeeds): GL_RED 1x1
 *   white/960x544 SSAO target, the unmodified ssao.frag/lighting.frag assets (float scalar
 *   output, tex2D<float> reads, original `float3 kernel[64]` + glUniform3fv), and gDepthMap
 *   aliased to the G-buffer depth surface through vglTexImageDepthBuffer. sgxl implements the
 *   alias as a real 960x544 GL_RGBA16F texture (R = depth, G/B = 0, A = 1) refreshed from the
 *   G-buffer depth surface when the app leaves that FBO, so the unmodified original shaders
 *   sample it exactly like VitaGL's DF32M depth alias. The original init sequence
 *   (glTexImage2D 1x1, vglFree(vglGetTexDataPointer(...)), vglTexImageDepthBuffer) is kept
 *   verbatim.
 *
 *   Fallback path (selected only when GL_RED is rejected, no GXM descriptor view is available,
 *   or the alias probe fails): the white fallback texture and the SSAO colour target are
 *   GL_RGBA (A8B8G8R8), the inline fallback fragment shaders write float4(occlusion, 0, 0, 1)
 *   and read depth/SSAO via tex2D(...).x, and after each geometry pass the G-buffer depth is
 *   read on the CPU with glReadPixels(GL_DEPTH_COMPONENT, GL_FLOAT), converted to half floats
 *   and uploaded into the red channel of a 960x544 GL_RGBA16F gDepthMap (GL_HALF_FLOAT_OES,
 *   full-level glTexSubImage2D) for the SSAO and lighting passes. The passes, uniforms, models
 *   and asset paths are unchanged. The fallback SSAO fragment takes `float4 kernel[64]` (xyz
 *   sample, w=0) uploaded with glUniform4fv and keeps the kernel values/algorithm identical.
 *   Both fallback choices are announced on UART with "ssao: ..." lines.
 *   The readback row order is checked on the first frame (default camera: the room's far wall
 *   is the top screen rows, the floor is the bottom rows); sgxl's FBO depth readback returns
 *   GL-order rows, and if a backend returns them mirrored they are flipped while packing the
 *   RGBA16F texture (announced on UART).
 *
 * Because a no-op vglTexImageDepthBuffer has no GL error/query signal, the original path is
 * not gated on a proxy return value: probeDepthAliasSupport() clears a 32x32 FBO depth to
 * 0.25, aliases it, switches FBO and reads the sampled depth back through a scalar Cg
 * fragment shader. That exercises the alias refresh, RGBA16F sampling and scalar Cg output
 * before the sample commits to the original path.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ctrl.h>
#include <kernel.h>
#include <gxm/constants.h>
#include <vitaGL.h>

#include "libtoloader.h"
#include "sample_math.h"
#include "sample_capture.h"
#include "sample_vgl_compat.h"

namespace
{
	const char *const kAssetDir = "ux0:data/sgxl_samples/ssao_deferred_rendering/";

	const float kCameraSensitivity = 0.01f;
	const float kMovementSpeed = 1.0f;
	const float kSpinSpeed = 30.0f;
	const int kAnalogDeadzone = 30;
	const long kMaxShaderBytes = 4L * 1024L * 1024L;

	// Point light and attenuation constants from the original.
	const float kLightPosition[3] = { 2.0f, 4.0f, -2.0f };
	const float kLightColor[3] = { 0.2f, 0.8f, 0.2f };
	const float kLinearAttenuation = 0.09f;
	const float kQuadraticAttenuation = 0.032f;

	enum RenderPass
	{
		kPassGeometry = 0,
		kPassSsao = 1,
		kPassLighting = 2,
		kPassCount = 3
	};

	enum SsaoMode
	{
		kSsaoDisabled = 0,
		kSsaoEnabled = 1
	};

	// Linked programs. The shader objects stay attached to their program; only the programs
	// are needed after loadShader().
	GLuint g_programs[kPassCount] = { 0u, 0u, 0u };

	// Per-frame uniform locations (constant uniforms are located and set in init).
	GLint g_geoModelLoc = -1;
	GLint g_geoViewLoc = -1;
	GLint g_geoNormalLoc = -1;
	GLint g_geoInvertLoc = -1;
	GLint g_lightPositionLoc = -1;

	// G-buffer / SSAO / lighting resources.
	GLuint g_whiteTexture = 0u;
	GLuint g_gNormal = 0u;
	GLuint g_gBuffer = 0u;
	GLuint g_depthBuffer = 0u;
	GLuint g_gDepthMap = 0u;
	GLuint g_ssaoColorBuffer = 0u;
	GLuint g_ssaoFbo = 0u;
	GLuint g_noiseTexture = 0u;

	// Fallback state: true when the original GL_RED + vglTexImageDepthBuffer path is not
	// available (see the feature probe in init). g_depthFallbackDiagDone limits the per-frame
	// readback diagnostics and the row-orientation detection to the first frame;
	// g_depthFlipRows is the detected readback orientation (see the frame depth fallback).
	bool g_useFallback = false;
	bool g_depthFallbackDiagDone = false;
	bool g_depthFlipRows = false;
	bool g_depthAliasFrameLogged = false;
	float g_depthDiagTopMean = 0.0f;
	float g_depthDiagBottomMean = 0.0f;

	// Depth-readback fallback buffers: 960x544 GL depth (float, bottom-up) from glReadPixels,
	// converted to RGBA16F texels (R = depth, G/B = 0, A = 1) for the SSAO/lighting shaders.
	const int kDepthFallbackWidth = 960;
	const int kDepthFallbackHeight = 544;
	float g_depthReadback[kDepthFallbackWidth * kDepthFallbackHeight];
	uint16_t g_depthHalfRgba[kDepthFallbackWidth * kDepthFallbackHeight * 4];

	// Inline fallback fragment shaders. They implement the same algorithm as the shipped
	// ssao.frag and lighting.frag assets with only the channel handling changed:
	//   - ssao: reads depth with tex2D(...).x and writes the occlusion scalar into the red
	//     channel of the RGBA8 SSAO target as float4(occlusion, 0.0, 0.0, 1.0). The kernel is
	//     declared float4[64] (xyz = sample, w = 0) instead of float3[64], uploaded with
	//     glUniform4fv; the values and algorithm are unchanged. (The original path uses the
	//     original float3[64] declaration and glUniform3fv, which sgxl now pads to the GXP
	//     16-byte array-element stride.)
	//   - lighting: reads depth and the SSAO value (red channel) with tex2D(...).x.
	// Kept inline because the original SSAO fragment assets must stay untouched and only this
	// sample source may change; the original file-shader path remains for GL_RED backends.
	const char *const kFallbackSsaoFrag =
		"uniform sampler2D gDepthMap : TEXUNIT0;\n"
		"uniform sampler2D gNormal : TEXUNIT1;\n"
		"uniform sampler2D noiseTexture : TEXUNIT2;\n"
		"\n"
		"uniform float4 kernel[64];\n"
		"\n"
		"// Tile noise texture over screen based on screen dimensions divided by noise size\n"
		"static float2 noiseScale = float2(960.0/4.0, 544.0/4.0);\n"
		"\n"
		"uniform float4x4 projectionMatrix;\n"
		"uniform float4x4 invProjectionMatrix;\n"
		"\n"
		"float3 CalcViewPos(float2 texcoords)\n"
		"{\n"
		"	float4 clip_space_pos = float4(texcoords, tex2D(gDepthMap, texcoords).x, 1.0f);\n"
		"	clip_space_pos = clip_space_pos * 2.0f - float4(1.0f, 1.0f, 1.0f, 1.0f);\n"
		"	float4 view_pos = mul(clip_space_pos, invProjectionMatrix);\n"
		"	return view_pos.xyz / view_pos.w;\n"
		"}\n"
		"\n"
		"float4 main(\n"
		"	float2 vTexcoords : TEXCOORD0\n"
		") {\n"
		"	// get input for SSAO algorithm\n"
		"	float3 fragPos = CalcViewPos(vTexcoords);\n"
		"	float3 normal = normalize(tex2D(gNormal, vTexcoords).xyz);\n"
		"	float3 randomVec = normalize(tex2D(noiseTexture, vTexcoords * noiseScale).xyz);\n"
		"\n"
		"	// Create TBN change-of-basis matrix: from tangent-space to view-space\n"
		"	float3 tangent = normalize(randomVec - normal * dot(randomVec, normal));\n"
		"	float3 bitangent = cross(normal, tangent);\n"
		"	float3x3 TBN = float3x3(tangent, bitangent, normal);\n"
		"\n"
		"	// Iterate over the sample kernel and calculate occlusion factor\n"
		"	float occlusion = 0.0f;\n"
		"	for (int i = 0; i < 64; ++i) {\n"
		"		// Get sample position\n"
		"		float3 samplePos = mul(kernel[i].xyz, TBN); // Get the sample to camera space\n"
		"		samplePos = fragPos + samplePos * 0.5f;\n"
		"\n"
		"		// Project sample position (to sample texture) (to get position on screen/texture)\n"
		"		float4 offset = float4(samplePos, 1.0f);\n"
		"		offset = mul(offset, projectionMatrix); // Get the offset to clip space\n"
		"		offset.xyz /= offset.w; // Normalize the value\n"
		"		offset.xyz = offset.xyz * 0.5f + 0.5f; // Get it in [0, 1] range\n"
		"\n"
		"		// Get sample depth\n"
		"		float sampleDepth = CalcViewPos(offset.xy).z;\n"
		"\n"
		"		// Range check & accumulate\n"
		"		float rangeCheck = smoothstep(0.0f, 1.0f, 0.5f / abs(fragPos.z - sampleDepth));\n"
		"		occlusion += (sampleDepth >= samplePos.z + 0.025f ? 1.0f : 0.0f) * rangeCheck;\n"
		"	}\n"
		"	occlusion = 1.0f - (occlusion / 64);\n"
		"\n"
		"	// Fallback: RGBA8 SSAO target; lighting reads the occlusion from .x (red).\n"
		"	return float4(occlusion, 0.0f, 0.0f, 1.0f);\n"
		"}\n";

	const char *const kFallbackLightingFrag =
		"uniform sampler2D gDepthMap : TEXUNIT0;\n"
		"uniform sampler2D gNormal : TEXUNIT1;\n"
		"uniform sampler2D SSAO : TEXUNIT2;\n"
		"\n"
		"uniform float4x4 invProjectionMatrix;\n"
		"\n"
		"uniform float3 lightPosition;\n"
		"uniform float3 lightColor;\n"
		"uniform float linearAttenuation;\n"
		"uniform float quadraticAttenuation;\n"
		"\n"
		"float3 CalcViewPos(float2 texcoords)\n"
		"{\n"
		"	float4 clip_space_pos = float4(texcoords, tex2D(gDepthMap, texcoords).x, 1.0f);\n"
		"	clip_space_pos = clip_space_pos * 2.0f - float4(1.0f, 1.0f, 1.0f, 1.0f);\n"
		"	float4 view_pos = mul(clip_space_pos, invProjectionMatrix);\n"
		"	return view_pos.xyz / view_pos.w;\n"
		"}\n"
		"\n"
		"float4 main(\n"
		"	float2 vTexcoords : TEXCOORD0\n"
		") {\n"
		"	// Reconstruct view position from depth buffer\n"
		"	float3 FragPos = CalcViewPos(vTexcoords);\n"
		"\n"
		"	// retrieve data from gbuffer\n"
		"	float3 Normal = tex2D(gNormal, vTexcoords).xyz;\n"
		"	float3 Diffuse = float3(0.95f, 0.95f, 0.95f);\n"
		"	float AmbientOcclusion = tex2D(SSAO, vTexcoords).x;\n"
		"\n"
		"	// Ambient coefficient\n"
		"	float3 ambient = float3(0.3f * Diffuse * AmbientOcclusion);\n"
		"	float3 lighting  = ambient;\n"
		"	float3 viewDir  = normalize(-FragPos);\n"
		"\n"
		"	// Diffuse coefficient\n"
		"	float3 lightDir = normalize(lightPosition - FragPos);\n"
		"	float3 diffuse = max(dot(Normal, lightDir), 0.0f) * Diffuse * lightColor;\n"
		"\n"
		"	// Specular coefficient\n"
		"	float3 halfwayDir = normalize(lightDir + viewDir);\n"
		"	float spec = pow(max(dot(Normal, halfwayDir), 0.0f), 8.0f);\n"
		"	float3 specular = lightColor * spec;\n"
		"\n"
		"	// Attenuation (Linear and Quadratic)\n"
		"	float dist = length(lightPosition - FragPos);\n"
		"	float attenuation = 1.0f / (1.0f + linearAttenuation * dist + quadraticAttenuation * dist * dist);\n"
		"	diffuse *= attenuation;\n"
		"	specular *= attenuation;\n"
		"	lighting += diffuse + specular;\n"
		"\n"
		"	return float4(lighting, 1.0f);\n"
		"}\n";

	to_model g_cube;
	to_model g_bunny;
	to_model g_sphere;

	// Camera setup (same initial state as the original).
	sm::Vector3 g_up(0.0f, 1.0f, 0.0f);
	sm::Vector3 g_front(0.0f, 1.0f, 0.0f);
	sm::Vector3 g_cameraPos(0.0f, 0.0f, 7.0f);
	sm::Vector3 g_cameraFront(0.0f, 0.0f, -1.0f);
	sm::Vector3 g_cameraUp(0.0f, 1.0f, 0.0f);
	sm::Vector3 g_cameraOrientation(-90.0f, 0.0f, 0.0f); // yaw (x), pitch (y), roll (z)
	sm::Vector3 g_cameraRight(1.0f, 0.0f, 0.0f);
	GLboolean g_canFly = GL_FALSE;

	// Sample controls and animation state.
	GLboolean g_spinning = GL_TRUE;
	GLint g_ssaoMode = kSsaoEnabled;
	uint32_t g_oldButtons = 0u;
	GLfloat g_orientationY = 0.0f;
	GLfloat g_lastFrame = 0.0f;

	// Deterministic capture mode (ux0:data/sample_capture.txt or ux0:data/sgxl_dump.txt):
	// neutral pad, spinning off, SSAO enabled and a fixed 1/60 s delta time. Normal runs are
	// untouched.
	bool g_captureMode = false;

	// The original macro indexes local `pad` and `old_buttons` inside its main loop; the loop
	// state is now file-static, so the macro uses `pad` (frame-local) and g_oldButtons.
	#define CHECK_BTN(x) (((pad).buttons & (x)) != 0u && ((g_oldButtons & (x)) == 0u))

	// Small deterministic PRNG (xorshift32) replacing <random>. Returns [0, 1).
	struct DeterministicRng
	{
		uint32_t m_state;

		explicit DeterministicRng(uint32_t seed) : m_state(seed != 0u ? seed : 1u) { }

		float nextFloat(void)
		{
			m_state ^= m_state << 13u;
			m_state ^= m_state >> 17u;
			m_state ^= m_state << 5u;
			return (float)(m_state >> 8u) * (1.0f / 16777216.0f);
		}
	};

	void updateCamera(void)
	{
		// Based on https://learnopengl.com/#!Getting-started/Camera
		const float yaw = sm::radians((float)g_cameraOrientation.getX());
		const float pitch = sm::radians((float)g_cameraOrientation.getY());
		g_cameraFront = sm::normalize(sm::Vector3(
			cosf(yaw) * cosf(pitch),
			sinf(pitch),
			sinf(yaw) * cosf(pitch)));
		g_front = sm::Vector3((float)g_cameraFront.getX(), 0.0f,
			(float)g_cameraFront.getZ());
		g_cameraRight = sm::normalize(sm::cross(g_cameraFront, g_up));
		g_cameraUp = sm::normalize(sm::cross(g_cameraRight, g_cameraFront));
	}

	// The harness sends no controller input. Neutralize a failed read (or an all-zero analog
	// report from a controller that is not in analog mode) so the camera never drifts.
	void readPad(SceCtrlData *pad)
	{
		memset(pad, 0, sizeof(*pad));
		const int result = sceCtrlPeekBufferPositive(0, pad, 1);
		if (result < 0 || (pad->lx == 0 && pad->ly == 0 && pad->rx == 0 && pad->ry == 0))
		{
			pad->buttons = 0u;
			pad->lx = 127u;
			pad->ly = 127u;
			pad->rx = 127u;
			pad->ry = 127u;
		}
	}

	void makeAssetPath(char *out, size_t outSize, const char *relative)
	{
		snprintf(out, outSize, "%s%s", kAssetDir, relative);
	}

	int reportGlError(const char *step)
	{
		const GLenum error = glGetError();
		if (error == GL_NO_ERROR)
		{
			return 0;
		}
		printf("ssao_deferred_rendering: GL error 0x%04X at %s\n", (unsigned)error, step);
		fflush(stdout);
		while (glGetError() != GL_NO_ERROR) { }
		return -1;
	}

	int checkFramebufferComplete(const char *label)
	{
		const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
		if (status == GL_FRAMEBUFFER_COMPLETE)
		{
			return 0;
		}
		printf("ssao_deferred_rendering: %s framebuffer incomplete (status 0x%04X)\n", label,
			(unsigned)status);
		return -1;
	}

	int readTextFile(const char *path, char **outText, GLint *outLength)
	{
		*outText = 0;
		*outLength = 0;
		FILE *file = fopen(path, "rb");
		if (file == 0)
		{
			printf("ssao_deferred_rendering: cannot open shader %s\n", path);
			return -1;
		}
		if (fseek(file, 0, SEEK_END) != 0)
		{
			fclose(file);
			printf("ssao_deferred_rendering: cannot seek shader %s\n", path);
			return -1;
		}
		const long fileSize = ftell(file);
		rewind(file);
		if (fileSize <= 0 || fileSize > kMaxShaderBytes)
		{
			fclose(file);
			printf("ssao_deferred_rendering: shader %s has invalid size (%ld bytes)\n", path,
				fileSize);
			return -1;
		}
		char *text = (char *)malloc((size_t)fileSize + 1u);
		if (text == 0)
		{
			fclose(file);
			printf("ssao_deferred_rendering: out of memory reading shader %s\n", path);
			return -1;
		}
		const size_t got = fread(text, 1, (size_t)fileSize, file);
		fclose(file);
		if (got != (size_t)fileSize)
		{
			free(text);
			printf("ssao_deferred_rendering: short read on shader %s\n", path);
			return -1;
		}
		text[fileSize] = '\0';
		*outText = text;
		*outLength = (GLint)fileSize;
		return 0;
	}

	int checkShaderCompile(GLuint shader, const char *name, const char *stage)
	{
		GLint status = 0;
		glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
		if (status != 0)
		{
			return 0;
		}
		char log[512];
		GLsizei logLength = 0;
		log[0] = '\0';
		glGetShaderInfoLog(shader, (GLsizei)(sizeof(log) - 1u), &logLength, log);
		log[sizeof(log) - 1u] = '\0';
		printf("ssao_deferred_rendering: %s %s shader compile failed: %s\n", name, stage, log);
		return -1;
	}

	int checkProgramLink(GLuint program, const char *name)
	{
		GLint status = 0;
		glGetProgramiv(program, GL_LINK_STATUS, &status);
		if (status != 0)
		{
			return 0;
		}
		char log[512];
		GLsizei logLength = 0;
		log[0] = '\0';
		glGetProgramInfoLog(program, (GLsizei)(sizeof(log) - 1u), &logLength, log);
		log[sizeof(log) - 1u] = '\0';
		printf("ssao_deferred_rendering: %s program link failed: %s\n", name, log);
		return -1;
	}

	void warnMissingUniform(const char *shader, const char *uniform, GLint location)
	{
		if (location < 0)
		{
			printf("ssao_deferred_rendering: warning: uniform '%s' not found in %s program\n",
				uniform, shader);
		}
	}

	// Loads name.vert from the asset directory and either name.frag from the asset directory or,
	// when fragmentOverride is non-null, the given inline fragment source (fallback shaders).
	int loadShader(const char *name, int set, const char *fragmentOverride)
	{
		char path[256];
		char *source[2] = { 0, 0 };
		GLint length[2] = { 0, 0 };
		const char *const extensions[2] = { "vert", "frag" };
		for (int stage = 0; stage < 2; stage++)
		{
			if (stage == 1 && fragmentOverride != 0)
			{
				const size_t fragmentLength = strlen(fragmentOverride);
				if (fragmentLength == 0 || fragmentLength > (size_t)kMaxShaderBytes)
				{
					printf("ssao_deferred_rendering: inline %s fragment shader has invalid "
						"size\n", name);
					free(source[0]);
					return -1;
				}
				source[1] = (char *)malloc(fragmentLength + 1u);
				if (source[1] == 0)
				{
					printf("ssao_deferred_rendering: out of memory copying inline %s fragment "
						"shader\n", name);
					free(source[0]);
					return -1;
				}
				memcpy(source[1], fragmentOverride, fragmentLength + 1u);
				length[1] = (GLint)fragmentLength;
				continue;
			}
			snprintf(path, sizeof(path), "%s%s.%s", kAssetDir, name, extensions[stage]);
			if (readTextFile(path, &source[stage], &length[stage]) != 0)
			{
				free(source[0]);
				free(source[1]);
				return -1;
			}
		}

		GLuint vertexShader = glCreateShader(GL_CG_VERTEX_SHADER_EXT);
		GLuint fragmentShader = glCreateShader(GL_CG_FRAGMENT_SHADER_EXT);
		if (vertexShader == 0 || fragmentShader == 0)
		{
			printf("ssao_deferred_rendering: glCreateShader failed for %s\n", name);
			free(source[0]);
			free(source[1]);
			return -1;
		}
		const GLchar *const vertexStrings[1] = { source[0] };
		const GLchar *const fragmentStrings[1] = { source[1] };
		glShaderSource(vertexShader, 1, vertexStrings, &length[0]);
		glCompileShader(vertexShader);
		glShaderSource(fragmentShader, 1, fragmentStrings, &length[1]);
		glCompileShader(fragmentShader);
		const int vertexOk = checkShaderCompile(vertexShader, name, "vertex");
		const int fragmentOk = checkShaderCompile(fragmentShader, name, "fragment");
		free(source[0]);
		free(source[1]);
		if (vertexOk != 0 || fragmentOk != 0)
		{
			return -1;
		}

		GLuint program = glCreateProgram();
		if (program == 0)
		{
			printf("ssao_deferred_rendering: glCreateProgram failed for %s\n", name);
			return -1;
		}
		g_programs[set] = program;
		glAttachShader(program, vertexShader);
		glAttachShader(program, fragmentShader);
		// Attribute locations: geometry uses position/normal; the fullscreen passes use
		// position/texcoord (same bindings as the original).
		glBindAttribLocation(program, 0, "position");
		glBindAttribLocation(program, 1, (set == kPassGeometry) ? "normal" : "texcoord");
		glLinkProgram(program);
		if (checkProgramLink(program, name) != 0)
		{
			return -1;
		}
		return 0;
	}

	// Draws a model (position + normal client arrays, same as the original).
	void drawModel(to_model *mdl)
	{
		glEnableVertexAttribArray(0);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, mdl->pos);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, mdl->normals);
		glDrawArrays(GL_TRIANGLES, 0, mdl->num_vertices);
	}

	// Function to draw a fullscreen quad (interleaved position.xyz + texcoord.xy).
	void drawQuad(void)
	{
		static const float quadVertices[20] =
		{
			-1.0f,  1.0f, 0.0f, 0.0f, 1.0f,
			-1.0f, -1.0f, 0.0f, 0.0f, 0.0f,
			 1.0f,  1.0f, 0.0f, 1.0f, 1.0f,
			 1.0f, -1.0f, 0.0f, 1.0f, 0.0f,
		};
		glEnableVertexAttribArray(0);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, (GLsizei)(5 * sizeof(float)),
			quadVertices);
		glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, (GLsizei)(5 * sizeof(float)),
			&quadVertices[3]);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	}

	// Runtime feature probe for the original SSAO path (GL_RED + vglTexImageDepthBuffer).
	//
	// This is a behavioural check rather than a proxy: a 32x32 FBO is cleared to depth 0.25,
	// the bound 2D texture becomes a depth alias through the original init sequence
	// (including vglFree(vglGetTexDataPointer(...))), the framebuffer is switched to trigger
	// the depth refresh, and a fullscreen shader with the original shaders' exact shape
	// (`float main` + `tex2D<float>(gDepthMap, uv)`) renders the sampled depth into an RGBA8
	// target. The readback must be 0.25 (about 64/255), which proves the alias refresh, the
	// RGBA16F depth texture sampling, and scalar Cg fragment output through sgxl's output
	// conversion. Returns true only when every step succeeded.
	bool probeDepthAliasSupport(void)
	{
		static const char *const kProbeVertexSource =
			"void main(\n"
			"	float3 position,\n"
			"	float2 texcoord,\n"
			"	float2 out vTexcoords : TEXCOORD0,\n"
			"	float4 out gl_Position : POSITION\n"
			") {\n"
			"	vTexcoords = texcoord;\n"
			"	gl_Position = float4(position, 1.0f);\n"
			"}\n";
		static const char *const kProbeFragmentSource =
			"uniform sampler2D gDepthMap : TEXUNIT0;\n"
			"uniform float2 uOffset;\n"
			"float main(float2 vTexcoords : TEXCOORD0) {\n"
			"	float2 uv = vTexcoords + uOffset;\n"
			"	return tex2D<float>(gDepthMap, uv);\n"
			"}\n";
		const int kProbeSize = 32;
		static uint8_t readback[kProbeSize * kProbeSize * 4];
		GLuint texture = 0u, colorA = 0u, colorB = 0u, depthRb = 0u;
		GLuint fboA = 0u, fboB = 0u, vs = 0u, fs = 0u, program = 0u;
		bool ok = true;
		const char *reason = "unknown";
		GLint compileStatus = 0;
		GLint linkStatus = 0;
		while (glGetError() != GL_NO_ERROR) { }

		glGenTextures(1, &texture);
		glGenTextures(1, &colorA);
		glGenTextures(1, &colorB);
		glGenRenderbuffers(1, &depthRb);
		glGenFramebuffers(1, &fboA);
		glGenFramebuffers(1, &fboB);
		for (int i = 0; i < 2; i++)
		{
			const GLuint colorTexture = (i == 0) ? colorA : colorB;
			glBindTexture(GL_TEXTURE_2D, colorTexture);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, kProbeSize, kProbeSize, 0, GL_RGBA,
				GL_UNSIGNED_BYTE, 0);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		}
		glBindRenderbuffer(GL_RENDERBUFFER, depthRb);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, kProbeSize, kProbeSize);
		glBindFramebuffer(GL_FRAMEBUFFER, fboA);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorA, 0);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthRb);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
		{
			ok = false;
			reason = "probe source FBO incomplete";
		}
		if (ok)
		{
			glBindFramebuffer(GL_FRAMEBUFFER, fboB);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorB,
				0);
			if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
			{
				ok = false;
				reason = "probe target FBO incomplete";
			}
		}
		if (ok)
		{
			// Source: FBO A with a known depth value.
			glBindFramebuffer(GL_FRAMEBUFFER, fboA);
			glViewport(0, 0, kProbeSize, kProbeSize);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_BLEND);
			glDisable(GL_CULL_FACE);
			glDisable(GL_SCISSOR_TEST);
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
			glClearDepthf(0.25f);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			// The original sample's depth-map init sequence.
			glBindTexture(GL_TEXTURE_2D, texture);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
			vglFree(vglGetTexDataPointer(GL_TEXTURE_2D));
			vglTexImageDepthBuffer(GL_TEXTURE_2D);
			if (glGetError() != GL_NO_ERROR)
			{
				ok = false;
				reason = "vglTexImageDepthBuffer raised a GL error";
			}
			if (ok)
			{
				SceGxmTexture *view = vglGetGxmTexture(GL_TEXTURE_2D);
				if (view == 0 ||
					(view->controlWords[0] | view->controlWords[1] |
					 view->controlWords[2] | view->controlWords[3]) == 0u)
				{
					ok = false;
					reason = "vglGetGxmTexture returned no usable descriptor";
				}
			}
		}
		if (ok)
		{
			vs = glCreateShader(GL_CG_VERTEX_SHADER_EXT);
			fs = glCreateShader(GL_CG_FRAGMENT_SHADER_EXT);
			const GLchar *const vsrc[1] = { kProbeVertexSource };
			const GLchar *const fsrc[1] = { kProbeFragmentSource };
			glShaderSource(vs, 1, vsrc, 0);
			glCompileShader(vs);
			glShaderSource(fs, 1, fsrc, 0);
			glCompileShader(fs);
			glGetShaderiv(vs, GL_COMPILE_STATUS, &compileStatus);
			if (compileStatus == 0)
			{
				ok = false;
				reason = "probe vertex shader failed to compile";
			}
			glGetShaderiv(fs, GL_COMPILE_STATUS, &compileStatus);
			if (ok && compileStatus == 0)
			{
				ok = false;
				reason = "probe fragment shader failed to compile";
			}
			if (ok)
			{
				program = glCreateProgram();
				glAttachShader(program, vs);
				glAttachShader(program, fs);
				glBindAttribLocation(program, 0, "position");
				glBindAttribLocation(program, 1, "texcoord");
				glLinkProgram(program);
				glGetProgramiv(program, GL_LINK_STATUS, &linkStatus);
				if (linkStatus == 0)
				{
					ok = false;
					reason = "probe program failed to link";
				}
			}
		}
		if (ok)
		{
			// Switching away from FBO A refreshes the depth alias; draw with it into FBO B.
			glBindFramebuffer(GL_FRAMEBUFFER, fboB);
			glViewport(0, 0, kProbeSize, kProbeSize);
			glClear(GL_COLOR_BUFFER_BIT);
			glUseProgram(program);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, texture);
			const GLint samplerLocation = glGetUniformLocation(program, "gDepthMap");
			if (samplerLocation >= 0)
			{
				glUniform1i(samplerLocation, 0);
			}
			// A uniform term keeps the sample coordinate computed (as in ssao.frag's
			// CalcViewPos(offset.xy) loop), exercising the raw-Cg computed-coordinate
			// sampler path used by the original shader.
			const GLint offsetLocation = glGetUniformLocation(program, "uOffset");
			if (offsetLocation >= 0)
			{
				glUniform2f(offsetLocation, 0.0f, 0.0f);
			}
			drawQuad();
			memset(readback, 0, sizeof(readback));
			glReadPixels(0, 0, kProbeSize, kProbeSize, GL_RGBA, GL_UNSIGNED_BYTE, readback);
			if (glGetError() != GL_NO_ERROR)
			{
				ok = false;
				reason = "probe readback raised a GL error";
			}
			else
			{
				uint32_t good = 0u;
				const uint32_t total = (uint32_t)(kProbeSize * kProbeSize);
				for (uint32_t i = 0u; i < total; i++)
				{
					const int red = (int)readback[i * 4u];
					if (red >= 60 && red <= 68)
					{
						good++;
					}
				}
				if (good < total * 3u / 4u)
				{
					ok = false;
					reason = "sampled depth did not round-trip (expected 0.25 -> ~64/255)";
				}
			}
		}

		// Restore the init state the main path expects and release the probe objects.
		glUseProgram(0);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, 0);
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, 960, 544);
		glClearDepthf(1.0f);
		glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_BLEND);
		glDisable(GL_CULL_FACE);
		glDisable(GL_SCISSOR_TEST);
		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glBindRenderbuffer(GL_RENDERBUFFER, 0);
		if (program != 0u) { glDeleteProgram(program); }
		if (vs != 0u) { glDeleteShader(vs); }
		if (fs != 0u) { glDeleteShader(fs); }
		if (fboB != 0u) { glDeleteFramebuffers(1, &fboB); }
		if (fboA != 0u) { glDeleteFramebuffers(1, &fboA); }
		if (depthRb != 0u) { glDeleteRenderbuffers(1, &depthRb); }
		if (texture != 0u) { glDeleteTextures(1, &texture); }
		if (colorB != 0u) { glDeleteTextures(1, &colorB); }
		if (colorA != 0u) { glDeleteTextures(1, &colorA); }
		while (glGetError() != GL_NO_ERROR) { }
		if (!ok)
		{
			const uint32_t centrePixel = (uint32_t)((kProbeSize / 2) * kProbeSize + (kProbeSize / 2));
			printf("ssao: depth alias probe failed: %s (centre readback RGBA=%u,%u,%u,%u)\n",
				reason, (unsigned)readback[centrePixel * 4u + 0u],
				(unsigned)readback[centrePixel * 4u + 1u],
				(unsigned)readback[centrePixel * 4u + 2u],
				(unsigned)readback[centrePixel * 4u + 3u]);
			fflush(stdout);
			return false;
		}
		printf("ssao: depth alias probe ok (FBO depth 0.25 -> RGBA16F alias sampled 0.25; "
			"scalar Cg output + tex2D<float> work)\n");
		fflush(stdout);
		return true;
	}
} // namespace

extern "C" int sample_ssao_deferred_rendering_init(void)
{
	// Initializing graphics device (same request as the original; sgxl falls back to no MSAA
	// with a warning when the mode is not implemented).
	if (!SAMPLE_VGL_INIT_OK(vglInitExtended(0, 960, 544, 0x1800000, SCE_GXM_MULTISAMPLE_NONE)))
	{
		printf("ssao_deferred_rendering: vglInitExtended(960x544, SCE_GXM_MULTISAMPLE_NONE) "
			"failed\n");
		return 1;
	}

	const int ctrlResult = sceCtrlSetSamplingMode(SCE_CTRL_MODE_DIGITALANALOG_WIDE);
	if (ctrlResult < 0)
	{
		printf("ssao_deferred_rendering: sceCtrlSetSamplingMode failed (0x%08X); "
			"running without analog input\n", (unsigned)ctrlResult);
	}

	// Setting screen clear color.
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);

	// Projection matrix: FOV angle, aspect ratio, near and far planes.
	const sm::Matrix4 projection = sm::perspective(45.0f, 960.0f / 544.0f, 0.1f, 50.0f);
	float projectionStore[16];
	sm::store(projection, projectionStore);
	// SCE's inverse(Matrix4) is affine-only; projection matrices need the general inverse.
	const sm::Matrix4 inverseProjection = sm::inverseGeneral(projection);
	float inverseProjectionStore[16];
	sm::store(inverseProjection, inverseProjectionStore);

	// Reset run-time state (the harness calls init once per process).
	g_oldButtons = 0u;
	g_spinning = GL_TRUE;
	g_ssaoMode = kSsaoEnabled;
	g_orientationY = 0.0f;
	g_lastFrame = 0.0f;
	g_canFly = GL_FALSE;
	g_cameraPos = sm::Vector3(0.0f, 0.0f, 7.0f);
	g_cameraOrientation = sm::Vector3(-90.0f, 0.0f, 0.0f);
	g_up = sm::Vector3(0.0f, 1.0f, 0.0f);
	g_front = sm::Vector3(0.0f, 1.0f, 0.0f);
	g_captureMode = sample_capture_active() != 0;
	if (g_captureMode)
	{
		g_spinning = GL_FALSE;
		g_ssaoMode = kSsaoEnabled;
		g_orientationY = 0.0f;
	}

	// Feature probe for the original path: GL_RED textures (1x1 white texture / SSAO colour
	// target), a GXM descriptor view, and the VitaGL depth-buffer alias. A rejected GL_RED
	// upload leaves GL_INVALID_ENUM in sgxl. The depth-alias support is not inferred from a
	// null/proxy return value: vglTexImageDepthBuffer() has no GL error signal when it is a
	// no-op, so probeDepthAliasSupport() runs the real FBO-depth -> alias -> sampled-depth
	// round trip (including the original scalar Cg fragment output and tex2D<float> read).
	// The RGBA8 SSAO target + glReadPixels depth fallback is used only when one of these is
	// genuinely unsupported.
	g_useFallback = false;
	g_depthFallbackDiagDone = false;
	g_depthFlipRows = false;
	g_depthAliasFrameLogged = false;
	g_depthDiagTopMean = 0.0f;
	g_depthDiagBottomMean = 0.0f;
#ifdef VITAGL_SAMPLE_REAL_PORT
	// Real VitaGL: use the upstream sample's original GL_RED + vglTexImageDepthBuffer path
	// directly. The behavioural probe below is an sgxl-specific capability check (sgxl may
	// emulate or lack the depth alias); real VitaGL implements the extension natively and
	// its small-FBO round trip has different format semantics than this probe expects.
	printf("ssao: using original GL_RED + vglTexImageDepthBuffer path (real VitaGL)\n");
	fflush(stdout);
#else
	{
		GLuint probeTexture = 0u;
		glGenTextures(1, &probeTexture);
		glBindTexture(GL_TEXTURE_2D, probeTexture);
		uint32_t white = 0xFFu;
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, 1, 1, 0, GL_RED, GL_UNSIGNED_BYTE, &white);
		const GLenum redError = glGetError();
		while (glGetError() != GL_NO_ERROR) { }
		const bool glRedSupported = (redError == GL_NO_ERROR);
		// Non-null descriptor view for a valid target is VitaGL semantics; the behavioural
		// probe below then proves the alias actually produces sampleable depth.
		const bool gxmViewAvailable = (vglGetGxmTexture(GL_TEXTURE_2D) != 0);
		if (probeTexture != 0u)
		{
			glDeleteTextures(1, &probeTexture);
		}
		bool depthAliasSupported = false;
		if (glRedSupported && gxmViewAvailable)
		{
			depthAliasSupported = probeDepthAliasSupport();
		}
		g_useFallback = !glRedSupported || !gxmViewAvailable || !depthAliasSupported;
		if (!glRedSupported)
		{
			printf("ssao: GL_RED unsupported (GL error 0x%04X); using RGBA8 SSAO target\n",
				(unsigned)redError);
		}
		if (!gxmViewAvailable)
		{
			printf("ssao: vglGetGxmTexture returned NULL; using glReadPixels depth fallback\n");
		}
		else if (glRedSupported && !depthAliasSupported)
		{
			printf("ssao: depth alias unavailable; using glReadPixels depth fallback\n");
		}
		if (g_useFallback)
		{
			fflush(stdout);
		}
		else
		{
			printf("ssao: using original GL_RED + vglTexImageDepthBuffer path\n");
			fflush(stdout);
		}
	}
#endif

	// Setting up our shaders. The fallback path uses inline RGBA-output/'.x'-read fragment
	// shaders for the SSAO and lighting passes; vertex shaders and the geometry pair stay
	// file-based in both paths.
	const char *const ssaoFragOverride = g_useFallback ? kFallbackSsaoFrag : 0;
	const char *const lightingFragOverride = g_useFallback ? kFallbackLightingFrag : 0;
	if (loadShader("geometry", kPassGeometry, 0) != 0)
	{
		return 1;
	}
	if (loadShader("ssao", kPassSsao, ssaoFragOverride) != 0)
	{
		return 1;
	}
	if (loadShader("lighting", kPassLighting, lightingFragOverride) != 0)
	{
		return 1;
	}
	if (reportGlError("shader setup") != 0)
	{
		return 1;
	}

	// Create a full white texture to simulate absence of ambient occlusion. Original path: one
	// 0xFF red texel in GL_RED. Fallback path: an RGBA8 white texel (the fallback lighting
	// shader reads the SSAO input as .x, i.e. the red channel).
	glGenTextures(1, &g_whiteTexture);
	glBindTexture(GL_TEXTURE_2D, g_whiteTexture);
	if (g_useFallback)
	{
		const unsigned char whiteRgba[4] = { 255u, 255u, 255u, 255u };
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE,
			whiteRgba);
	}
	else
	{
		uint32_t white = 0xFFu;
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, 1, 1, 0, GL_RED, GL_UNSIGNED_BYTE, &white);
	}
	if (reportGlError(g_useFallback ? "1x1 white RGBA texture" : "1x1 white GL_RED texture") != 0)
	{
		printf("ssao: cannot create the 1x1 white fallback texture\n");
		fflush(stdout);
		return 1;
	}

	// Creating the textures for the G-Buffer framebuffer (gNormal).
	glGenTextures(1, &g_gNormal);
	glBindTexture(GL_TEXTURE_2D, g_gNormal);
	// Float texture to ensure values are not clamped in [0, 1] range.
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 960, 544, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	if (reportGlError("G-buffer normal texture (GL_RGBA16F 960x544)") != 0)
	{
		return 1;
	}

	// Creating the G-Buffer framebuffer and binding the previously created texture to it.
	glGenFramebuffers(1, &g_gBuffer);
	glBindFramebuffer(GL_FRAMEBUFFER, g_gBuffer);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_gNormal, 0);
	if (reportGlError("G-buffer colour attachment") != 0)
	{
		return 1;
	}

	// Create and attach a depth buffer to our framebuffer.
	glGenRenderbuffers(1, &g_depthBuffer);
	glBindRenderbuffer(GL_RENDERBUFFER, g_depthBuffer);
	glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, 960, 544);
	glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER,
		g_depthBuffer);
	if (reportGlError("G-buffer depth attachment") != 0)
	{
		return 1;
	}
	if (checkFramebufferComplete("G-buffer") != 0)
	{
		return 1;
	}

	// Depth map sampled by the SSAO and lighting passes.
	glGenTextures(1, &g_gDepthMap);
	glBindTexture(GL_TEXTURE_2D, g_gDepthMap);
	if (g_useFallback)
	{
		// Fallback: the G-buffer depth is read back on the CPU each frame and packed into the
		// red channel of a 960x544 RGBA16F texture (G/B = 0, A = 1). Full-level
		// GL_HALF_FLOAT_OES uploads use sgxl's raw half-float copy path; the fallback shaders
		// read tex2D(gDepthMap, ...).x.
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, kDepthFallbackWidth, kDepthFallbackHeight, 0,
			GL_RGBA, GL_HALF_FLOAT_OES, 0);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		if (reportGlError("depth readback texture (GL_RGBA16F 960x544)") != 0)
		{
			return 1;
		}
		// Seed the R channel with 1.0 (far plane: half 0x3C00) so the texture is defined even
		// before the first frame's depth readback.
		for (int i = 0; i < kDepthFallbackWidth * kDepthFallbackHeight; i++)
		{
			g_depthHalfRgba[i * 4 + 0] = 0x3C00u;
			g_depthHalfRgba[i * 4 + 1] = 0x0000u;
			g_depthHalfRgba[i * 4 + 2] = 0x0000u;
			g_depthHalfRgba[i * 4 + 3] = 0x3C00u;
		}
		glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, kDepthFallbackWidth, kDepthFallbackHeight,
			GL_RGBA, GL_HALF_FLOAT_OES, g_depthHalfRgba);
		if (reportGlError("depth readback texture initial upload") != 0)
		{
			return 1;
		}
		printf("ssao: depth map via glReadPixels fallback (RGBA16F R channel, %dx%d)\n",
			kDepthFallbackWidth, kDepthFallbackHeight);
		fflush(stdout);
	}
	else
	{
		// Original path: alias the bound framebuffer's depth surface as the current 2D
		// texture (VitaGL vglTexImageDepthBuffer extension).
		// First we initialize a bogus texture.
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
		// We free then its texture data.
		vglFree(vglGetTexDataPointer(GL_TEXTURE_2D));
		// Last we replace the texture data with a pointer to the depth buffer.
		vglTexImageDepthBuffer(GL_TEXTURE_2D);
		if (reportGlError("depth map alias (vglTexImageDepthBuffer)") != 0)
		{
			return 1;
		}
	}

	// Creating the texture for the framebuffer holding the SSAO processing stage. Original:
	// GL_RED 960x544. Fallback: RGBA8 (A8B8G8R8 FBO colour surface); the inline fallback SSAO
	// shader writes float4(occlusion, 0, 0, 1) and the lighting shader reads .x.
	glGenTextures(1, &g_ssaoColorBuffer);
	glBindTexture(GL_TEXTURE_2D, g_ssaoColorBuffer);
	if (g_useFallback)
	{
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, kDepthFallbackWidth, kDepthFallbackHeight, 0,
			GL_RGBA, GL_UNSIGNED_BYTE, 0);
	}
	else
	{
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, 960, 544, 0, GL_RED, GL_UNSIGNED_BYTE, 0);
	}
	if (reportGlError(g_useFallback ? "SSAO RGBA8 colour target (960x544)"
		: "SSAO GL_RED colour target (960x544)") != 0)
	{
		printf("ssao: cannot create the SSAO colour target\n");
		fflush(stdout);
		return 1;
	}
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

	// Create the framebuffer for SSAO processing stage and bind the texture as colour buffer.
	glGenFramebuffers(1, &g_ssaoFbo);
	glBindFramebuffer(GL_FRAMEBUFFER, g_ssaoFbo);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
		g_ssaoColorBuffer, 0);
	if (reportGlError("SSAO colour attachment") != 0)
	{
		return 1;
	}
	if (checkFramebufferComplete("SSAO") != 0)
	{
		return 1;
	}

	// Generate the sample kernel and noise texture required for SSAO processing. A fixed-seed
	// xorshift32 replaces std::uniform_real_distribution/std::default_random_engine; the
	// sequence of draws and the scaling logic are the same as the original.
	DeterministicRng rng(1u);
	float kernelFloats[64 * 3];
	for (unsigned int i = 0u; i < 64u; i++)
	{
		sm::Vector3 sample(rng.nextFloat() * 2.0f - 1.0f, rng.nextFloat() * 2.0f - 1.0f,
			rng.nextFloat());
		sample = sm::normalize(sample);
		sample = sample * rng.nextFloat();
		float scale = (float)i / 64.0f;
		// Scale samples so that they're more aligned to center of kernel.
		scale = (scale * scale) * 0.9f + 0.1f;
		sample = sample * scale;
		sm::store(sample, &kernelFloats[i * 3u]);
	}

	float noiseQuad[16 * 4];
	for (unsigned int i = 0u; i < 16u; i++)
	{
		const sm::Vector3 noise(rng.nextFloat() * 2.0f - 1.0f, rng.nextFloat() * 2.0f - 1.0f,
			0.0f);
		noiseQuad[i * 4u + 0u] = (float)noise.getX();
		noiseQuad[i * 4u + 1u] = (float)noise.getY();
		noiseQuad[i * 4u + 2u] = (float)noise.getZ();
		noiseQuad[i * 4u + 3u] = 1.0f;
	}
	glGenTextures(1, &g_noiseTexture);
	glBindTexture(GL_TEXTURE_2D, g_noiseTexture);
	// The original uploaded __fp16 texels with GL_UNSIGNED_BYTE; MSVC has no __fp16, and
	// GL_FLOAT + float texels is what sgxl's RGBA16F upload path converts to half floats.
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 4, 4, 0, GL_RGBA, GL_FLOAT, noiseQuad);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
	if (reportGlError("SSAO noise texture (GL_RGBA16F 4x4)") != 0)
	{
		return 1;
	}

	// Loading our models.
	char path[256];
	int modelResult;
	makeAssetPath(path, sizeof(path), "cube.obj");
	modelResult = to_loadObj(path, &g_cube);
	if (modelResult != TO_OK || g_cube.num_vertices <= 0 || g_cube.pos == 0 ||
		g_cube.normals == 0)
	{
		printf("ssao_deferred_rendering: cannot load model %s (error %d)\n", path,
			modelResult);
		return 1;
	}
	makeAssetPath(path, sizeof(path), "bunny.obj");
	modelResult = to_loadObj(path, &g_bunny);
	if (modelResult != TO_OK || g_bunny.num_vertices <= 0 || g_bunny.pos == 0 ||
		g_bunny.normals == 0)
	{
		printf("ssao_deferred_rendering: cannot load model %s (error %d)\n", path,
			modelResult);
		return 1;
	}
	makeAssetPath(path, sizeof(path), "sphere.obj");
	modelResult = to_loadObj(path, &g_sphere);
	if (modelResult != TO_OK || g_sphere.num_vertices <= 0 || g_sphere.pos == 0 ||
		g_sphere.normals == 0)
	{
		printf("ssao_deferred_rendering: cannot load model %s (error %d)\n", path,
			modelResult);
		return 1;
	}

	// Getting uniforms locations for the used shaders and setting immutable ones to their
	// desired values. Each program is made current first: uniform locations belong to the
	// current program in sgxl/strict GL.
	GLint location = -1;
	// Geometry pass.
	glUseProgram(g_programs[kPassGeometry]);
	g_geoModelLoc = glGetUniformLocation(g_programs[kPassGeometry], "modelMatrix");
	g_geoViewLoc = glGetUniformLocation(g_programs[kPassGeometry], "viewMatrix");
	g_geoNormalLoc = glGetUniformLocation(g_programs[kPassGeometry], "normalMatrix");
	g_geoInvertLoc = glGetUniformLocation(g_programs[kPassGeometry], "invertedNormals");
	warnMissingUniform("geometry", "modelMatrix", g_geoModelLoc);
	warnMissingUniform("geometry", "viewMatrix", g_geoViewLoc);
	warnMissingUniform("geometry", "normalMatrix", g_geoNormalLoc);
	warnMissingUniform("geometry", "invertedNormals", g_geoInvertLoc);
	location = glGetUniformLocation(g_programs[kPassGeometry], "projectionMatrix");
	warnMissingUniform("geometry", "projectionMatrix", location);
	glUniformMatrix4fv(location, 1, GL_FALSE, projectionStore);
	if (reportGlError("geometry projectionMatrix uniform") != 0)
	{
		return 1;
	}
	// Preflight the 3x3 normal-matrix upload path: geometry.vert declares
	// `uniform float3x3 normalMatrix` (the real matrices are uploaded every draw). If the
	// backend rejects glUniformMatrix3fv, fail init with a named step instead of leaving a
	// frame-time GL error for the harness verify.
	if (g_geoNormalLoc >= 0)
	{
		const float identityNormal[9] =
		{
			1.0f, 0.0f, 0.0f,
			0.0f, 1.0f, 0.0f,
			0.0f, 0.0f, 1.0f
		};
		glUniformMatrix3fv(g_geoNormalLoc, 1, GL_FALSE, identityNormal);
		if (reportGlError("geometry normalMatrix (float3x3) uniform") != 0)
		{
			printf("ssao_deferred_rendering: the backend rejected glUniformMatrix3fv for the "
				"geometry shader's float3x3 normalMatrix\n");
			fflush(stdout);
			return 1;
		}
	}

	// SSAO pass.
	glUseProgram(g_programs[kPassSsao]);
	location = glGetUniformLocation(g_programs[kPassSsao], "projectionMatrix");
	warnMissingUniform("ssao", "projectionMatrix", location);
	glUniformMatrix4fv(location, 1, GL_FALSE, projectionStore);
	location = glGetUniformLocation(g_programs[kPassSsao], "invProjectionMatrix");
	warnMissingUniform("ssao", "invProjectionMatrix", location);
	glUniformMatrix4fv(location, 1, GL_FALSE, inverseProjectionStore);
	location = glGetUniformLocation(g_programs[kPassSsao], "kernel");
	warnMissingUniform("ssao", "kernel", location);
	if (g_useFallback)
	{
		// The fallback shader keeps its float4 kernel[64] declaration (padded vectors). The
		// original path uses the original `float3 kernel[64]` + glUniform3fv; sgxl now pads
		// vec3 array elements to the GXP 16-byte stride, so that upload is layout-correct too.
		float kernelVec4[64 * 4];
		for (int i = 0; i < 64; i++)
		{
			kernelVec4[i * 4 + 0] = kernelFloats[i * 3 + 0];
			kernelVec4[i * 4 + 1] = kernelFloats[i * 3 + 1];
			kernelVec4[i * 4 + 2] = kernelFloats[i * 3 + 2];
			kernelVec4[i * 4 + 3] = 0.0f;
		}
		glUniform4fv(location, 64, kernelVec4);
	}
	else
	{
		glUniform3fv(location, 64, kernelFloats);
	}
	if (reportGlError(g_useFallback ? "ssao kernel uniform (float4[64])"
		: "ssao kernel uniform (float3[64])") != 0)
	{
		printf("ssao: the backend rejected the SSAO kernel uniform upload\n");
		fflush(stdout);
		return 1;
	}
	location = glGetUniformLocation(g_programs[kPassSsao], "gDepthMap");
	warnMissingUniform("ssao", "gDepthMap", location);
	glUniform1i(location, 0);
	location = glGetUniformLocation(g_programs[kPassSsao], "gNormal");
	warnMissingUniform("ssao", "gNormal", location);
	glUniform1i(location, 1);
	location = glGetUniformLocation(g_programs[kPassSsao], "noiseTexture");
	warnMissingUniform("ssao", "noiseTexture", location);
	glUniform1i(location, 2);

	// Lighting pass.
	glUseProgram(g_programs[kPassLighting]);
	g_lightPositionLoc = glGetUniformLocation(g_programs[kPassLighting], "lightPosition");
	warnMissingUniform("lighting", "lightPosition", g_lightPositionLoc);
	location = glGetUniformLocation(g_programs[kPassLighting], "invProjectionMatrix");
	warnMissingUniform("lighting", "invProjectionMatrix", location);
	glUniformMatrix4fv(location, 1, GL_FALSE, inverseProjectionStore);
	location = glGetUniformLocation(g_programs[kPassLighting], "gDepthMap");
	warnMissingUniform("lighting", "gDepthMap", location);
	glUniform1i(location, 0);
	location = glGetUniformLocation(g_programs[kPassLighting], "gNormal");
	warnMissingUniform("lighting", "gNormal", location);
	glUniform1i(location, 1);
	location = glGetUniformLocation(g_programs[kPassLighting], "SSAO");
	warnMissingUniform("lighting", "SSAO", location);
	glUniform1i(location, 2);
	location = glGetUniformLocation(g_programs[kPassLighting], "lightColor");
	warnMissingUniform("lighting", "lightColor", location);
	glUniform3fv(location, 1, kLightColor);
	location = glGetUniformLocation(g_programs[kPassLighting], "linearAttenuation");
	warnMissingUniform("lighting", "linearAttenuation", location);
	glUniform1f(location, kLinearAttenuation);
	location = glGetUniformLocation(g_programs[kPassLighting], "quadraticAttenuation");
	warnMissingUniform("lighting", "quadraticAttenuation", location);
	glUniform1f(location, kQuadraticAttenuation);

	if (reportGlError("shader uniforms") != 0)
	{
		return 1;
	}

	// Setting up camera. Start the frame clock at init so the very first frame's delta time
	// is small (the original's lastFrame = 0 made frame 0 jump by the process uptime).
	updateCamera();
	g_lastFrame = (GLfloat)((double)sceKernelGetProcessTimeWide() / 1000000.0);

	if (reportGlError("init") != 0)
	{
		return 1;
	}
	printf("ssao_deferred_rendering: init ok (960x544; G-buffer RGBA16F+depth, SSAO pass, "
		"lighting pass; mode=%s)\n",
		g_useFallback ? "rgba8-ssao+glReadPixels-depth" : "gl_red+vgldepth-alias");
	fflush(stdout);
	return 0;
}

extern "C" void sample_ssao_deferred_rendering_frame(void)
{
	// Reading inputs.
	SceCtrlData pad;
	readPad(&pad);

	// Calculating delta time in seconds. Capture mode pins neutral input and a fixed 1/60 s
	// step so controller state and frame rate cannot change the captured scene.
	GLfloat deltaTime;
	if (g_captureMode)
	{
		pad.buttons = 0u;
		pad.lx = 127u;
		pad.ly = 127u;
		pad.rx = 127u;
		pad.ry = 127u;
		deltaTime = 1.0f / 60.0f;
	}
	else
	{
		const GLfloat currentFrame = (GLfloat)((double)sceKernelGetProcessTimeWide() / 1000000.0);
		deltaTime = currentFrame - g_lastFrame;
		g_lastFrame = currentFrame;
	}

	// Clearing color and depth buffers.
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

	// Checking for spinning mode changes requests.
	if (CHECK_BTN(SCE_CTRL_CIRCLE))
	{
		g_spinning = !g_spinning;
	}

	// Checking for flying mode changes requests.
	if (CHECK_BTN(SCE_CTRL_TRIANGLE))
	{
		g_canFly = !g_canFly;
	}

	// Checking for SSAO on/off requests.
	if (CHECK_BTN(SCE_CTRL_SQUARE))
	{
		g_ssaoMode = (g_ssaoMode == kSsaoEnabled) ? kSsaoDisabled : kSsaoEnabled;
	}

	// Dealing with camera orientation changes.
	GLboolean needsCameraUpdate = GL_FALSE;
	const int rx = (int)pad.rx - 127;
	const int ry = (int)pad.ry - 127;
	if (rx < -kAnalogDeadzone || rx > kAnalogDeadzone)
	{
		g_cameraOrientation.setX((float)g_cameraOrientation.getX() +
			(float)rx * kCameraSensitivity);
		needsCameraUpdate = GL_TRUE;
	}
	if (ry < -kAnalogDeadzone || ry > kAnalogDeadzone)
	{
		g_cameraOrientation.setY((float)g_cameraOrientation.getY() -
			(float)ry * kCameraSensitivity);
		needsCameraUpdate = GL_TRUE;
	}

	// Dealing with movements.
	const int lx = (int)pad.lx - 127;
	const int ly = (int)pad.ly - 127;
	if (lx < -kAnalogDeadzone)
	{
		g_cameraPos -= g_cameraRight * (kMovementSpeed * deltaTime);
	}
	else if (lx > kAnalogDeadzone)
	{
		g_cameraPos += g_cameraRight * (kMovementSpeed * deltaTime);
	}
	if (ly < -kAnalogDeadzone)
	{
		g_cameraPos += (g_canFly ? g_cameraFront : g_front) * (kMovementSpeed * deltaTime);
	}
	else if (ly > kAnalogDeadzone)
	{
		g_cameraPos -= (g_canFly ? g_cameraFront : g_front) * (kMovementSpeed * deltaTime);
	}

	// Performing camera setup update if required.
	if (needsCameraUpdate)
	{
		// Preventing pitch to get on the "back".
		if ((float)g_cameraOrientation.getY() < -89.0f)
		{
			g_cameraOrientation.setY(-89.0f);
		}
		else if ((float)g_cameraOrientation.getY() > 89.0f)
		{
			g_cameraOrientation.setY(89.0f);
		}
		updateCamera();
	}

	// Properly altering rotation angle if spinning mode is enabled.
	if (g_spinning)
	{
		g_orientationY += deltaTime * kSpinSpeed;
	}

	// STEP 1 - GEOMETRY PASS
	// Render the full scene data into our auxiliary G Buffer.
	glEnable(GL_DEPTH_TEST);
	glViewport(0, 0, 960, 544);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glUseProgram(g_programs[kPassGeometry]);
	glBindFramebuffer(GL_FRAMEBUFFER, g_gBuffer);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

	const sm::Matrix4 view = sm::lookAt(g_cameraPos, g_cameraPos + g_cameraFront,
		g_cameraUp);
	float viewStore[16];
	sm::store(view, viewStore);
	glUniformMatrix4fv(g_geoViewLoc, 1, GL_FALSE, viewStore);

	// Drawing room (inside-out cube, normals inverted by the shader).
	glUniform1f(g_geoInvertLoc, 1.0f);
	sm::Matrix4 model = sm::translate(sm::identity4(), sm::Vector3(0.0f, 7.0f, 0.0f));
	model = sm::scale(model, sm::Vector3(7.5f, 7.5f, 7.5f));
	float modelStore[16];
	sm::store(model, modelStore);
	glUniformMatrix4fv(g_geoModelLoc, 1, GL_FALSE, modelStore);
	sm::Matrix3 normalMatrix = sm::inverseTranspose(view * model);
	float normalStore[9];
	sm::store(normalMatrix, normalStore);
	glUniformMatrix3fv(g_geoNormalLoc, 1, GL_FALSE, normalStore);
	drawModel(&g_cube);

	// Drawing sphere.
	glUniform1f(g_geoInvertLoc, 0.0f); // Back to standard normals calculation.
	model = sm::translate(sm::identity4(), sm::Vector3(-3.0f, 0.3f, 0.0f));
	model = sm::rotate(model, sm::radians(g_orientationY), sm::Vector3(0.0f, 1.0f, 0.0f));
	model = sm::scale(model, sm::Vector3(0.8f, 0.8f, 0.8f));
	sm::store(model, modelStore);
	glUniformMatrix4fv(g_geoModelLoc, 1, GL_FALSE, modelStore);
	normalMatrix = sm::inverseTranspose(view * model);
	sm::store(normalMatrix, normalStore);
	glUniformMatrix3fv(g_geoNormalLoc, 1, GL_FALSE, normalStore);
	drawModel(&g_sphere);

	// Drawing cube.
	model = sm::translate(sm::identity4(), sm::Vector3(0.0f, 0.3f, 0.0f));
	model = sm::rotate(model, sm::radians(g_orientationY), sm::Vector3(0.0f, 1.0f, 0.0f));
	model = sm::scale(model, sm::Vector3(0.8f, 0.8f, 0.8f));
	sm::store(model, modelStore);
	glUniformMatrix4fv(g_geoModelLoc, 1, GL_FALSE, modelStore);
	normalMatrix = sm::inverseTranspose(view * model);
	sm::store(normalMatrix, normalStore);
	glUniformMatrix3fv(g_geoNormalLoc, 1, GL_FALSE, normalStore);
	drawModel(&g_cube);

	// Drawing bunny.
	model = sm::translate(sm::identity4(), sm::Vector3(3.0f, 0.3f, 0.0f));
	model = sm::rotate(model, sm::radians(g_orientationY), sm::Vector3(0.0f, 1.0f, 0.0f));
	model = sm::scale(model, sm::Vector3(0.3f, 0.3f, 0.3f));
	sm::store(model, modelStore);
	glUniformMatrix4fv(g_geoModelLoc, 1, GL_FALSE, modelStore);
	normalMatrix = sm::inverseTranspose(view * model);
	sm::store(normalMatrix, normalStore);
	glUniformMatrix3fv(g_geoNormalLoc, 1, GL_FALSE, normalStore);
	drawModel(&g_bunny);
	{
		static bool s_geomLogged = false;
		if (!s_geomLogged) { s_geomLogged = true; printf("ssao: frame pass1 geometry recorded\n"); fflush(stdout); }
	}

	if (g_useFallback)
	{
		// Depth fallback: read the G-buffer depth surface on the CPU and upload it into the
		// R channel of the RGBA16F gDepthMap for the SSAO and lighting passes. glReadPixels
		// flushes/finishes the pending geometry kick first (sgxl Context::readPixels), so the
		// G-buffer is complete before the depth read.
		const int cols = kDepthFallbackWidth;
		const int rows = kDepthFallbackHeight;
		const bool firstDepthFrame = !g_depthFallbackDiagDone;
		if (firstDepthFrame)
		{
			memset(g_depthReadback, 0, sizeof(g_depthReadback));
		}
		glReadPixels(0, 0, cols, rows, GL_DEPTH_COMPONENT, GL_FLOAT, g_depthReadback);
		if (firstDepthFrame)
		{
			// Row-orientation detection on the default-camera first frame: the room's far wall
			// fills the top screen rows (window depth ~0.995 at z=-7.5) while the floor is much
			// closer in the bottom rows (~0.92 at y=-0.5). A readback that is already GL
			// bottom-up (row 0 = GL bottom) therefore has mean(top rows) > mean(bottom rows).
			// If it is smaller, the rows came back vertically mirrored (sgxl's FBO depth path
			// walks the external-Z surface with the display's top-down row convention) and are
			// flipped while packing the texture. The decision is fixed for the rest of the run.
			const int sampleRows = 32;
			float topSum = 0.0f;
			float bottomSum = 0.0f;
			for (int col = 0; col < cols; col++)
			{
				for (int r = 0; r < sampleRows; r++)
				{
					topSum += g_depthReadback[(rows - 1 - r) * cols + col];
					bottomSum += g_depthReadback[r * cols + col];
				}
			}
			const float sampleCount = (float)(cols * sampleRows);
			g_depthDiagTopMean = topSum / sampleCount;
			g_depthDiagBottomMean = bottomSum / sampleCount;
			g_depthFlipRows = (g_depthDiagTopMean < g_depthDiagBottomMean);
		}
		int nonZeroDepth = 0;
		for (int row = 0; row < rows; row++)
		{
			const int sourceRow = g_depthFlipRows ? (rows - 1 - row) : row;
			for (int col = 0; col < cols; col++)
			{
				const float depth = g_depthReadback[sourceRow * cols + col];
				if (depth != 0.0f)
				{
					nonZeroDepth++;
				}
				const sm::Vector4 texel(depth, 0.0f, 0.0f, 1.0f);
				sce::Vectormath::Simd::Aos::storeHalfFloats(texel,
					&g_depthHalfRgba[(row * cols + col) * 4]);
			}
		}
		// Bind on unit 0 so the upload targets gDepthMap explicitly (the active unit is left on
		// unit 2 by the previous frame's lighting pass); the SSAO pass binds units 0..2 again.
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, g_gDepthMap);
		glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, cols, rows, GL_RGBA, GL_HALF_FLOAT_OES,
			g_depthHalfRgba);
		if (firstDepthFrame)
		{
			g_depthFallbackDiagDone = true;
			if (nonZeroDepth == 0)
			{
				printf("ssao: depth readback returned no depth samples (glReadPixels "
					"unsupported?); SSAO/lighting depth input is zero\n");
			}
			else if (g_depthDiagTopMean > 0.9995f && g_depthDiagBottomMean > 0.9995f)
			{
				printf("ssao: depth readback values are all ~1.0 (top=%.4f bottom=%.4f); "
					"the FBO depth surface may not have been read\n",
					(double)g_depthDiagTopMean, (double)g_depthDiagBottomMean);
			}
			else
			{
				printf("ssao: depth readback OK (first frame: %d/%d non-zero; raw top=%.4f "
					"bottom=%.4f; %s)\n", nonZeroDepth, cols * rows,
					(double)g_depthDiagTopMean, (double)g_depthDiagBottomMean,
					g_depthFlipRows ? "rows flipped to GL orientation"
						: "rows already GL-oriented");
			}
			fflush(stdout);
		}
	}

	if (g_ssaoMode != kSsaoDisabled)
	{
		// STEP 2 - SSAO TEXTURE GENERATION
		glDisable(GL_DEPTH_TEST);
		// Leaving the G-buffer FBO refreshes the vglTexImageDepthBuffer alias from its depth
		// surface before this pass samples gDepthMap.
		glBindFramebuffer(GL_FRAMEBUFFER, g_ssaoFbo);
		if (!g_useFallback && !g_depthAliasFrameLogged)
		{
			g_depthAliasFrameLogged = true;
			printf("ssao: depth alias refreshed source=G-buffer FBO 0x%X (first frame)\n",
				(unsigned)g_gBuffer);
			fflush(stdout);
		}
		glClear(GL_COLOR_BUFFER_BIT);
		glUseProgram(g_programs[kPassSsao]);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, g_gDepthMap);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, g_gNormal);
		glActiveTexture(GL_TEXTURE2);
		glBindTexture(GL_TEXTURE_2D, g_noiseTexture);
		{
			static bool s_ssaoLogged = false;
			if (!s_ssaoLogged) { s_ssaoLogged = true; printf("ssao: frame pass2 SSAO draw begin\n"); fflush(stdout); }
		}
		drawQuad();
		{
			static bool s_ssaoDoneLogged = false;
			if (!s_ssaoDoneLogged) { s_ssaoDoneLogged = true; printf("ssao: frame pass2 SSAO draw recorded\n"); fflush(stdout); }
		}
	}

	// STEP 3 - Deferred rendering for lighting with added SSAO.
	glEnable(GL_DEPTH_TEST);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	if (!g_useFallback && !g_depthAliasFrameLogged)
	{
		// SSAO pass disabled on the first frame: this display bind triggered the alias
		// refresh instead of the SSAO FBO bind above.
		g_depthAliasFrameLogged = true;
		printf("ssao: depth alias refreshed source=G-buffer FBO 0x%X (first frame)\n",
			(unsigned)g_gBuffer);
		fflush(stdout);
	}
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
	glUseProgram(g_programs[kPassLighting]);
	const sm::Vector3 lightPos(kLightPosition[0], kLightPosition[1], kLightPosition[2]);
	const sm::Vector4 lightPosView = view * sm::Point3(lightPos);
	const sm::Vector3 lightPosViewXyz((float)lightPosView.getX(),
		(float)lightPosView.getY(), (float)lightPosView.getZ());
	float lightPosViewStore[3];
	sm::store(lightPosViewXyz, lightPosViewStore);
	glUniform3fv(g_lightPositionLoc, 1, lightPosViewStore);
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, g_gDepthMap);
	glActiveTexture(GL_TEXTURE1);
	glBindTexture(GL_TEXTURE_2D, g_gNormal);
	glActiveTexture(GL_TEXTURE2);
	glBindTexture(GL_TEXTURE_2D,
		(g_ssaoMode == kSsaoDisabled) ? g_whiteTexture : g_ssaoColorBuffer);
	{
		static bool s_lightLogged = false;
		if (!s_lightLogged) { s_lightLogged = true; printf("ssao: frame pass3 lighting draw begin\n"); fflush(stdout); }
	}
	drawQuad();
	{
		static bool s_lightDoneLogged = false;
		if (!s_lightDoneLogged) { s_lightDoneLogged = true; printf("ssao: frame pass3 lighting draw recorded\n"); fflush(stdout); }
	}

	// Performing buffer swap.
	vglSwapBuffers(GL_FALSE);
	g_oldButtons = pad.buttons;
}
