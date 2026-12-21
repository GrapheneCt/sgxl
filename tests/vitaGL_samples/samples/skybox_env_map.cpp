/*
 * Port of the official VitaGL sample skybox_env_map (cubemap skybox + mirror-shaded
 * bunny, raw Cg shaders, GLM replaced by SCE Vectormath) for the sgxl sample harness.
 *
 * Original: ref/vitagl and stuff/vitaGL/samples/skybox_env_map/main.cpp
 *
 * Split into sample_skybox_env_map_init()/sample_skybox_env_map_frame(); all state is
 * file-static. Port notes:
 *   - GLM -> sample_math.h (SCE Vectormath); every uniform is packed with sm::store().
 *   - Shaders, models and the six cube faces load from ux0:data/sgxl_samples/skybox_env_map/
 *     (deployed from samples/skybox_env_map.assets) instead of app0:.
 *   - The program is made current before its uniforms are set: sgxl (like strict GL) keeps
 *     uniforms per current program, while VitaGL's uniform locations addressed a global table.
 *   - Shader compile/link status and GL errors are checked; failures print and return non-zero
 *     from init instead of opening a message dialog. Missing assets also fail init.
 *   - VitaSDK controller aliases are replaced by the official SDK names
 *     (SCE_CTRL_MODE_DIGITALANALOG_WIDE, <ctrl.h>); a failed pad read defaults to neutral so the
 *     default scene stays visible in the harness (which sends no input).
 *   - The 6 x 1024x1024 faces are first uploaded at native size. sgxl stores a full mip chain
 *     per cube face (5,593,088 B per face, 33,558,528 B = 32 MiB total). The texture heap starts
 *     at 16 MiB and auto-extends by default, so the native faces fit; only on a genuine
 *     GL_OUT_OF_MEMORY are the faces box-filtered to 512x512 (8,392,704 B total) and retried
 *     with a printed warning. If the heap can hold the native faces, the original 1024x1024
 *     upload is used unchanged.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ctrl.h>
#include <kernel.h>
#include <vitaGL.h>

#include "libtoloader.h"
#include "sample_math.h"
#include "sample_capture.h"
#include "sample_vgl_compat.h"

// stb_image defaults to thread_local failure state in C++11 mode; the SCE/MSVC toolchain's
// TLS support is not guaranteed and this app is single-threaded, so keep the state global.
#define STBI_NO_THREAD_LOCALS
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace
{
	const char *const kAssetDir = "ux0:data/sgxl_samples/skybox_env_map/";
	const char *const kFaceFiles[6] =
	{
		"skybox/right.jpg",
		"skybox/left.jpg",
		"skybox/top.jpg",
		"skybox/bottom.jpg",
		"skybox/front.jpg",
		"skybox/back.jpg"
	};

	const float kCameraSensitivity = 0.01f;
	const float kMovementSpeed = 1.0f;
	const float kSpinSpeed = 30.0f;
	const int kAnalogDeadzone = 30;
	const int kFallbackFaceSize = 512;
	const long kMaxShaderBytes = 4L * 1024L * 1024L;

	enum ShaderSet
	{
		kShaderMirror = 0,
		kShaderSkybox = 1,
		kShaderCount = 2
	};

	enum CubeUploadStatus
	{
		kCubeOk = 0,
		kCubeOutOfMemory = 1,
		kCubeFailed = -1
	};

	struct CubeUploadResult
	{
		int nativeWidth;
		int nativeHeight;
		int uploadedWidth;
		int uploadedHeight;
	};

	// Programs and uniform locations (mirror uses the model/inverse/camera uniforms; skybox
	// only uses the view/projection pair). The shader objects stay attached to their program;
	// only the linked programs are needed after loadShader().
	GLuint g_programs[kShaderCount] = { 0u, 0u };
	GLint g_modelMatrixLoc[kShaderCount] = { -1, -1 };
	GLint g_inverseModelMatrixLoc[kShaderCount] = { -1, -1 };
	GLint g_viewMatrixLoc[kShaderCount] = { -1, -1 };
	GLint g_projectionMatrixLoc[kShaderCount] = { -1, -1 };
	GLint g_cameraPosLoc[kShaderCount] = { -1, -1 };

	GLuint g_skyboxTexture = 0u;
	to_model g_cube;
	to_model g_bunny;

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
	GLboolean g_wireframe = GL_FALSE;
	uint32_t g_oldButtons = 0u;
	GLfloat g_orientationY = 0.0f;
	GLfloat g_lastFrame = 0.0f;

	// Deterministic capture mode (ux0:data/sample_capture.txt or ux0:data/sgxl_dump.txt):
	// neutral pad, spinning off and a fixed 1/60 s delta time. Normal runs are untouched.
	bool g_captureMode = false;

	// The original macro indexes local `pad` and `old_buttons` inside its main loop; the loop
	// state is now file-static, so the macro uses `pad` (frame-local) and g_oldButtons.
	#define CHECK_BTN(x) (((pad).buttons & (x)) != 0u && ((g_oldButtons & (x)) == 0u))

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
		printf("skybox_env_map: GL error 0x%04X at %s\n", (unsigned)error, step);
		fflush(stdout);
		while (glGetError() != GL_NO_ERROR) { }
		return -1;
	}

	int readTextFile(const char *path, char **outText, GLint *outLength)
	{
		*outText = 0;
		*outLength = 0;
		FILE *file = fopen(path, "rb");
		if (file == 0)
		{
			printf("skybox_env_map: cannot open shader %s\n", path);
			return -1;
		}
		if (fseek(file, 0, SEEK_END) != 0)
		{
			fclose(file);
			printf("skybox_env_map: cannot seek shader %s\n", path);
			return -1;
		}
		const long fileSize = ftell(file);
		rewind(file);
		if (fileSize <= 0 || fileSize > kMaxShaderBytes)
		{
			fclose(file);
			printf("skybox_env_map: shader %s has invalid size (%ld bytes)\n", path, fileSize);
			return -1;
		}
		char *text = (char *)malloc((size_t)fileSize + 1u);
		if (text == 0)
		{
			fclose(file);
			printf("skybox_env_map: out of memory reading shader %s\n", path);
			return -1;
		}
		const size_t got = fread(text, 1, (size_t)fileSize, file);
		fclose(file);
		if (got != (size_t)fileSize)
		{
			free(text);
			printf("skybox_env_map: short read on shader %s\n", path);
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
		printf("skybox_env_map: %s %s shader compile failed: %s\n", name, stage, log);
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
		printf("skybox_env_map: %s program link failed: %s\n", name, log);
		return -1;
	}

	void warnMissingUniform(const char *shader, const char *uniform, GLint location)
	{
		if (location < 0)
		{
			printf("skybox_env_map: warning: uniform '%s' not found in %s program\n", uniform,
				shader);
		}
	}

	int loadShader(const char *name, int set)
	{
		char path[256];
		char *source[2] = { 0, 0 };
		GLint length[2] = { 0, 0 };
		const char *const extensions[2] = { "vert", "frag" };
		for (int stage = 0; stage < 2; stage++)
		{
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
			printf("skybox_env_map: glCreateShader failed for %s\n", name);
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
			printf("skybox_env_map: glCreateProgram failed for %s\n", name);
			return -1;
		}
		g_programs[set] = program;
		glAttachShader(program, vertexShader);
		glAttachShader(program, fragmentShader);
		glBindAttribLocation(program, 0, "position");
		if (set == kShaderMirror)
		{
			glBindAttribLocation(program, 1, "normal");
		}
		glLinkProgram(program);
		if (checkProgramLink(program, name) != 0)
		{
			return -1;
		}

		if (set == kShaderMirror)
		{
			g_modelMatrixLoc[set] = glGetUniformLocation(program, "modelMatrix");
			g_inverseModelMatrixLoc[set] = glGetUniformLocation(program, "inverseModelMatrix");
			g_cameraPosLoc[set] = glGetUniformLocation(program, "camera_pos");
			warnMissingUniform(name, "modelMatrix", g_modelMatrixLoc[set]);
			warnMissingUniform(name, "inverseModelMatrix", g_inverseModelMatrixLoc[set]);
			warnMissingUniform(name, "camera_pos", g_cameraPosLoc[set]);
		}
		g_viewMatrixLoc[set] = glGetUniformLocation(program, "viewMatrix");
		g_projectionMatrixLoc[set] = glGetUniformLocation(program, "projectionMatrix");
		warnMissingUniform(name, "viewMatrix", g_viewMatrixLoc[set]);
		warnMissingUniform(name, "projectionMatrix", g_projectionMatrixLoc[set]);
		return 0;
	}

	unsigned char *loadRgbImage(const char *relative, int *width, int *height)
	{
		char path[256];
		makeAssetPath(path, sizeof(path), relative);
		int w = 0;
		int h = 0;
		unsigned char *image = stbi_load(path, &w, &h, 0, 3);
		if (image == 0)
		{
			printf("skybox_env_map: cannot load image %s (%s)\n", path, stbi_failure_reason());
			return 0;
		}
		if (w <= 0 || h <= 0)
		{
			printf("skybox_env_map: image %s has invalid size %dx%d\n", path, w, h);
			stbi_image_free(image);
			return 0;
		}
		*width = w;
		*height = h;
		return image;
	}

	// Box-filter RGB8 image down to dstWidth x dstHeight (used only by the 1024 -> 512 arena
	// fallback; the source is always larger than the destination there).
	void downsampleRgb(const unsigned char *src, int srcWidth, int srcHeight,
		unsigned char *dst, int dstWidth, int dstHeight)
	{
		for (int y = 0; y < dstHeight; y++)
		{
			int sy0 = (y * srcHeight) / dstHeight;
			int sy1 = ((y + 1) * srcHeight) / dstHeight;
			if (sy1 <= sy0) { sy1 = sy0 + 1; }
			if (sy1 > srcHeight) { sy1 = srcHeight; }
			for (int x = 0; x < dstWidth; x++)
			{
				int sx0 = (x * srcWidth) / dstWidth;
				int sx1 = ((x + 1) * srcWidth) / dstWidth;
				if (sx1 <= sx0) { sx1 = sx0 + 1; }
				if (sx1 > srcWidth) { sx1 = srcWidth; }
				unsigned int sum[3] = { 0u, 0u, 0u };
				unsigned int count = 0u;
				for (int yy = sy0; yy < sy1; yy++)
				{
					for (int xx = sx0; xx < sx1; xx++)
					{
						const unsigned char *p = src +
							((size_t)yy * (size_t)srcWidth + (size_t)xx) * 3u;
						sum[0] += p[0];
						sum[1] += p[1];
						sum[2] += p[2];
						count++;
					}
				}
				if (count == 0u) { count = 1u; }
				unsigned char *d = dst +
					((size_t)y * (size_t)dstWidth + (size_t)x) * 3u;
				d[0] = (unsigned char)(sum[0] / count);
				d[1] = (unsigned char)(sum[1] / count);
				d[2] = (unsigned char)(sum[2] / count);
			}
		}
	}

	// Uploads the six faces in GL's +X,-X,+Y,-Y,+Z,-Z order. Returns kCubeOk, or
	// kCubeOutOfMemory when the first face could not be allocated (the caller retries smaller).
	int uploadCubeFaces(GLuint *outTexture, int downscaleTo, CubeUploadResult *outResult)
	{
		*outTexture = 0u;
		if (outResult != 0)
		{
			memset(outResult, 0, sizeof(*outResult));
		}
		GLuint texture = 0u;
		glGenTextures(1, &texture);
		if (texture == 0u)
		{
			printf("skybox_env_map: glGenTextures failed for the skybox cube map\n");
			return kCubeFailed;
		}
		glBindTexture(GL_TEXTURE_CUBE_MAP, texture);
		for (int face = 0; face < 6; face++)
		{
			int width = 0;
			int height = 0;
			unsigned char *image = loadRgbImage(kFaceFiles[face], &width, &height);
			if (image == 0)
			{
				glDeleteTextures(1, &texture);
				return kCubeFailed;
			}
			if (outResult != 0 && face == 0)
			{
				outResult->nativeWidth = width;
				outResult->nativeHeight = height;
			}
			if (width != height || (width & (width - 1)) != 0)
			{
				printf("skybox_env_map: cube face %s is %dx%d; sgxl requires a "
					"power-of-two square face\n", kFaceFiles[face], width, height);
				stbi_image_free(image);
				glDeleteTextures(1, &texture);
				return kCubeFailed;
			}

			int uploadWidth = width;
			int uploadHeight = height;
			unsigned char *scaled = 0;
			const unsigned char *upload = image;
			if (downscaleTo > 0 && (width > downscaleTo || height > downscaleTo))
			{
				uploadWidth = width > downscaleTo ? downscaleTo : width;
				uploadHeight = height > downscaleTo ? downscaleTo : height;
				scaled = (unsigned char *)malloc(
					(size_t)uploadWidth * (size_t)uploadHeight * 3u);
				if (scaled == 0)
				{
					printf("skybox_env_map: out of memory downscaling skybox face %d\n",
						face);
					stbi_image_free(image);
					glDeleteTextures(1, &texture);
					return kCubeFailed;
				}
				downsampleRgb(image, width, height, scaled, uploadWidth, uploadHeight);
				upload = scaled;
			}

			glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, GL_RGB, uploadWidth,
				uploadHeight, 0, GL_RGB, GL_UNSIGNED_BYTE, upload);
			const GLenum error = glGetError();
			stbi_image_free(image);
			free(scaled);
			if (error != GL_NO_ERROR)
			{
				printf("skybox_env_map: skybox face %d (%dx%d) upload failed: GL error "
					"0x%04X\n", face, uploadWidth, uploadHeight, (unsigned)error);
				glDeleteTextures(1, &texture);
				while (glGetError() != GL_NO_ERROR) { }
				return error == GL_OUT_OF_MEMORY ? kCubeOutOfMemory : kCubeFailed;
			}
			if (outResult != 0)
			{
				outResult->uploadedWidth = uploadWidth;
				outResult->uploadedHeight = uploadHeight;
			}
		}
		glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		*outTexture = texture;
		return kCubeOk;
	}

	void drawModel(to_model *mdl, GLboolean isSkybox)
	{
		glEnableVertexAttribArray(0);
		if (isSkybox)
		{
			glDisableVertexAttribArray(1);
		}
		else
		{
			glEnableVertexAttribArray(1);
		}
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, mdl->pos);
		if (!isSkybox)
		{
			glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, mdl->normals);
		}
		glDrawArrays(GL_TRIANGLES, 0, mdl->num_vertices);
	}
} // namespace

extern "C" int sample_skybox_env_map_init(void)
{
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x800000)))
	{
		printf("skybox_env_map: vglInit(0x800000) failed\n");
		return 1;
	}

	const int ctrlResult = sceCtrlSetSamplingMode(SCE_CTRL_MODE_DIGITALANALOG_WIDE);
	if (ctrlResult < 0)
	{
		printf("skybox_env_map: sceCtrlSetSamplingMode failed (0x%08X); "
			"running without analog input\n", (unsigned)ctrlResult);
	}

	// Setting screen clear color and enabling depth test (original defaults).
	glClearColor(0.26f, 0.46f, 0.98f, 1.0f);
	glEnable(GL_DEPTH_TEST);

	// Projection matrix: FOV angle, aspect ratio, near and far planes.
	const sm::Matrix4 projection = sm::perspective(45.0f, 960.0f / 544.0f, 0.1f, 10000.0f);
	float projectionStore[16];
	sm::store(projection, projectionStore);

	// Reset run-time state (the harness calls init once per process).
	g_orientationY = 0.0f;
	g_lastFrame = 0.0f;
	g_spinning = GL_TRUE;
	g_wireframe = GL_FALSE;
	g_canFly = GL_FALSE;
	g_oldButtons = 0u;
	g_cameraPos = sm::Vector3(0.0f, 0.0f, 7.0f);
	g_cameraOrientation = sm::Vector3(-90.0f, 0.0f, 0.0f);
	g_up = sm::Vector3(0.0f, 1.0f, 0.0f);
	g_front = sm::Vector3(0.0f, 1.0f, 0.0f);
	g_captureMode = sample_capture_active() != 0;
	if (g_captureMode)
	{
		g_spinning = GL_FALSE;
		g_orientationY = 0.0f;
	}

	// Setting up the shaders.
	if (loadShader("mirror", kShaderMirror) != 0)
	{
		return 1;
	}
	if (loadShader("skybox", kShaderSkybox) != 0)
	{
		return 1;
	}

	// Default cube sampler binding and constant projection matrix, per program (sgxl requires
	// the program to be current when its uniforms are set; VitaGL used one global table).
	glUseProgram(g_programs[kShaderSkybox]);
	glUniform1i(glGetUniformLocation(g_programs[kShaderSkybox], "skybox"), 0);
	glUniformMatrix4fv(g_projectionMatrixLoc[kShaderSkybox], 1, GL_FALSE, projectionStore);
	glUseProgram(g_programs[kShaderMirror]);
	glUniform1i(glGetUniformLocation(g_programs[kShaderMirror], "skybox"), 0);
	glUniformMatrix4fv(g_projectionMatrixLoc[kShaderMirror], 1, GL_FALSE, projectionStore);
	// Preflight the per-frame vec3 uniform path: mirror.frag declares
	// `uniform float3 camera_pos` (the real value is uploaded every frame). A reflection/type
	// mismatch would otherwise surface only as a frame-time GL error in the harness verify.
	if (g_cameraPosLoc[kShaderMirror] >= 0)
	{
		const float cameraPosZero[3] = { 0.0f, 0.0f, 0.0f };
		glUniform3fv(g_cameraPosLoc[kShaderMirror], 1, cameraPosZero);
	}
	if (reportGlError("shader uniforms") != 0)
	{
		return 1;
	}

	// Loading the models.
	char path[256];
	makeAssetPath(path, sizeof(path), "cube.obj");
	int modelResult = to_loadObj(path, &g_cube);
	if (modelResult != TO_OK || g_cube.num_vertices <= 0 || g_cube.pos == 0 ||
		g_cube.normals == 0)
	{
		printf("skybox_env_map: cannot load model %s (error %d)\n", path, modelResult);
		return 1;
	}
	makeAssetPath(path, sizeof(path), "bunny.obj");
	modelResult = to_loadObj(path, &g_bunny);
	if (modelResult != TO_OK || g_bunny.num_vertices <= 0 || g_bunny.pos == 0 ||
		g_bunny.normals == 0)
	{
		printf("skybox_env_map: cannot load model %s (error %d)\n", path, modelResult);
		return 1;
	}

	// Loading the cube-map skybox. Try the native 1024x1024 faces first; only if the texture
	// heap cannot hold the six faces, retry with box-filtered 512x512 faces (printed warning).
	CubeUploadResult cubeResult;
	int uploadStatus = uploadCubeFaces(&g_skyboxTexture, 0, &cubeResult);
	if (uploadStatus == kCubeOutOfMemory)
	{
		while (glGetError() != GL_NO_ERROR) { }
		printf("skybox_env_map: 6 x %dx%d cube faces do not fit the sgxl texture heap; "
			"retrying with %dx%d box-filtered faces\n", cubeResult.nativeWidth,
			cubeResult.nativeHeight, kFallbackFaceSize, kFallbackFaceSize);
		uploadStatus = uploadCubeFaces(&g_skyboxTexture, kFallbackFaceSize, &cubeResult);
	}
	if (uploadStatus != kCubeOk)
	{
		printf("skybox_env_map: skybox texture setup failed (error %d)\n", uploadStatus);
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
	printf("skybox_env_map: init ok (skybox %dx%d faces, bunny %d vertices, cube %d vertices)\n",
		cubeResult.uploadedWidth, cubeResult.uploadedHeight, g_bunny.num_vertices,
		g_cube.num_vertices);
	fflush(stdout);
	return 0;
}

extern "C" void sample_skybox_env_map_frame(void)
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

	// Checking for wireframe mode changes requests.
	if (CHECK_BTN(SCE_CTRL_CROSS))
	{
		if (g_wireframe)
		{
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		}
		else
		{
			glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
		}
		g_wireframe = !g_wireframe;
	}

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

	// Setting mirror shader.
	glUseProgram(g_programs[kShaderMirror]);

	// View matrix: camera position, view direction, camera "up" vector.
	const sm::Matrix4 view = sm::lookAt(g_cameraPos, g_cameraPos + g_cameraFront,
		g_cameraUp);
	float viewStore[16];
	sm::store(view, viewStore);
	glUniformMatrix4fv(g_viewMatrixLoc[kShaderMirror], 1, GL_FALSE, viewStore);

	// Binding skybox texture.
	glBindTexture(GL_TEXTURE_CUBE_MAP, g_skyboxTexture);

	// Drawing bunny.
	glDepthFunc(GL_LESS);
	sm::Matrix4 bunnyModelMatrix = sm::identity4();
	bunnyModelMatrix = sm::translate(bunnyModelMatrix, sm::Vector3(0.0f, 0.0f, 0.0f));
	bunnyModelMatrix = sm::rotate(bunnyModelMatrix, sm::radians(g_orientationY),
		sm::Vector3(0.0f, 1.0f, 0.0f));
	bunnyModelMatrix = sm::scale(bunnyModelMatrix, sm::Vector3(0.3f, 0.3f, 0.3f));
	float modelStore[16];
	sm::store(bunnyModelMatrix, modelStore);
	glUniformMatrix4fv(g_modelMatrixLoc[kShaderMirror], 1, GL_FALSE, modelStore);
	const sm::Matrix4 inverseModelMatrix = sm::inverseGeneral(bunnyModelMatrix);
	float inverseModelStore[16];
	sm::store(inverseModelMatrix, inverseModelStore);
	glUniformMatrix4fv(g_inverseModelMatrixLoc[kShaderMirror], 1, GL_FALSE,
		inverseModelStore);
	float cameraPosStore[3];
	sm::store(g_cameraPos, cameraPosStore);
	glUniform3fv(g_cameraPosLoc[kShaderMirror], 1, cameraPosStore);
	drawModel(&g_bunny, GL_FALSE);

	// Setting skybox shader.
	glUseProgram(g_programs[kShaderSkybox]);

	// Drawing skybox: remove translation from the view matrix so that moving around the scene
	// won't move the skybox (GLM: mat4(mat3(view))).
	glDepthFunc(GL_LEQUAL);
	const sm::Matrix4 skyboxView(view.getUpper3x3(), sm::Vector3(0.0f, 0.0f, 0.0f));
	float skyboxViewStore[16];
	sm::store(skyboxView, skyboxViewStore);
	glUniformMatrix4fv(g_viewMatrixLoc[kShaderSkybox], 1, GL_FALSE, skyboxViewStore);
	drawModel(&g_cube, GL_TRUE);

	// Performing buffer swap.
	vglSwapBuffers(GL_FALSE);
	g_oldButtons = pad.buttons;
}
