/*
 * Port of the official VitaGL sample "camera"
 * (ref/vitagl and stuff/vitaGL/samples/camera/main.cpp).
 *
 * A free-fly camera (left analog = move, right analog = look, TRIANGLE = fly mode) over a
 * scaled plane and a spinning bunny, lit by a Lambertian point light (Cg vertex/fragment
 * shaders, normal matrix = inverse-transpose of the model-view 3x3).
 *
 * Adapted for the sgxl sample harness:
 *   - split into sample_camera_init()/sample_camera_frame(); render ONE frame per call and
 *     present with vglSwapBuffers(GL_FALSE); no main() loop;
 *   - all globals/helpers are file-static (anonymous namespace);
 *   - GLM replaced by SCE Vectormath via "sample_math.h"; matrices are packed with
 *     sm::store() before glUniformMatrix4fv/3fv (Matrix3 is SIMD-padded, never uploaded raw);
 *   - assets read from ux0:data/sgxl_samples/camera/ (see camera.assets);
 *   - fatal_error() no longer opens a SceMsgDialog / exits the process: it prints the reason,
 *     sets an error flag and sample_camera_init() returns non-zero so the harness logs FAIL;
 *   - each program is bound before its constants are uploaded: glUniform* needs a current
 *     program (the original uploaded before any glUseProgram, which sgxl rejects with
 *     GL_INVALID_OPERATION);
 *   - a failed/empty controller read (no pad connected) is treated as neutral sticks so the
 *     default scene stays put; button/wireframe/spin/fly handling is unchanged.
 */
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <kernel.h>
#include <ctrl.h>

#ifndef SCE_CTRL_MODE_ANALOG_WIDE
#define SCE_CTRL_MODE_ANALOG_WIDE SCE_CTRL_MODE_DIGITALANALOG_WIDE
#endif
#include <vitaGL.h>
#include <libtoloader.h>

#include "sample_math.h"
#include "sample_capture.h"
#include "sample_vgl_compat.h"

// Macro to check if a button has been pressed (same as the original sample).
#define CHECK_BTN(x) ((((pad).buttons & (x)) != 0u) && ((g_oldButtons & (x)) == 0u))

namespace
{
	// Runtime asset directory (deploy root is ux0:data/sgxl_samples/).
	const char *const kAssetDir = "ux0:data/sgxl_samples/camera/";

	// Number of shader sets available
	const int kShadersNum = 1;

	// Analogs deadzone
	const int kAnalogsDeadzone = 30;

	// Position of our point light source
	sm::Vector3 g_lightPos0;

	// Setup for our point light source
	GLfloat g_diffuseColor[3] = { 1.0f, 0.0f, 0.0f };

	// Weights for the diffusive component
	GLfloat g_Kd = 0.5f;

	// Global Up and Front vectors
	sm::Vector3 g_up;
	sm::Vector3 g_front;

	// Camera setup
	const float kCameraSensitivity = 0.01f;
	GLboolean g_canFly = GL_FALSE;
	sm::Vector3 g_cameraPos;         // Camera position
	sm::Vector3 g_cameraFront;       // View direction
	sm::Vector3 g_cameraUp;          // Up vector for the camera
	sm::Vector3 g_cameraOrientation; // Yaw, Pitch, Roll
	sm::Vector3 g_cameraRight;       // Right vector for the camera

	// Movement setup
	const float kMovementSpeed = 1.0f;

	// Available illumination models
	enum
	{
		LAMBERTIAN
	};

	// Shaders and programs
	GLuint g_vshaders[kShadersNum];
	GLuint g_fshaders[kShadersNum];
	GLuint g_programs[kShadersNum];

	// Uniforms locations
	GLint g_modelMatrixLoc[kShadersNum];
	GLint g_viewMatrixLoc[kShadersNum];
	GLint g_projectionMatrixLoc[kShadersNum];
	GLint g_normalMatrixLoc[kShadersNum];
	GLint g_pointLightPositionLoc[kShadersNum];
	GLint g_KdLoc[kShadersNum];
	GLint g_diffuseColorLoc[kShadersNum];

	// Loaded models
	to_model g_plane;
	to_model g_bunny;

	// Frame state (the originals lived in main()'s loop scope)
	uint32_t g_oldButtons = 0u;
	GLboolean g_spinning = GL_TRUE;
	GLboolean g_wireframe = GL_FALSE;
	GLfloat g_deltaTime = 0.0f;
	GLfloat g_lastFrame = 0.0f;
	GLfloat g_orientationY = 0.0f;
	const GLfloat kSpinSpeed = 30.0f;
	// Golden-capture determinism (ux0:data/sgxl_dump.txt): fixed bunny pose and neutral
	// controller input, matching the reference capture copy of the sample.
	bool g_captureMode = false;

	// Init/failure state
	bool g_ready = false;
	bool g_error = false;

	// Reports a fatal init failure without blocking on a dialog; init returns non-zero.
	void fatal_error(const char *fmt, ...)
	{
		char message[1536];
		va_list list;

		va_start(list, fmt);
		vsnprintf(message, sizeof(message), fmt, list);
		va_end(list);

		printf("[camera] ERROR: %s\n", message);
		fflush(stdout);
		g_error = true;
	}

	// A missing uniform is not fatal (the shader may be optimized differently), but it is
	// worth surfacing once at init because it would silently change the lighting.
	void warn_if_missing(GLint location, const char *uniformName, const char *shaderName)
	{
		if (location < 0)
		{
			printf("[camera] WARNING: uniform '%s' not found in shader '%s'\n",
				uniformName, shaderName);
			fflush(stdout);
		}
	}

	// Reads a whole text file into a malloc'ed buffer (not NUL-terminated, like the original).
	bool read_file(const char *path, char **outData, int32_t *outSize)
	{
		FILE *file = fopen(path, "r");
		long sizeLong;

		if (file == 0)
		{
			fatal_error("Cannot open %s", path);
			return false;
		}
		fseek(file, 0, SEEK_END);
		sizeLong = ftell(file);
		fseek(file, 0, SEEK_SET);
		if (sizeLong <= 0)
		{
			fclose(file);
			fatal_error("Shader file %s is empty or unreadable", path);
			return false;
		}

		char *data = (char *)malloc((size_t)sizeLong);
		if (data == 0)
		{
			fclose(file);
			fatal_error("Out of memory reading %s", path);
			return false;
		}
		if (fread(data, 1, (size_t)sizeLong, file) != (size_t)sizeLong)
		{
			fclose(file);
			free(data);
			fatal_error("Cannot read %s", path);
			return false;
		}
		fclose(file);

		*outData = data;
		*outSize = (int32_t)sizeLong;
		return true;
	}

	// Loads a shader set (name.vert + name.frag) from the sample asset directory, creates
	// the Cg shaders/program, binds the "position"/"normal" attribute locations and queries
	// the uniform locations (same layout as the original loadShader()).
	bool load_shader(const char *name, int type)
	{
		char fname[256];
		char *vshader = 0;
		char *fshader = 0;
		int32_t vsize = 0;
		int32_t fsize = 0;
		GLint status = 0;
		char infoLog[1024];

		// Load vertex shader from filesystem
		snprintf(fname, sizeof(fname), "%s%s.vert", kAssetDir, name);
		if (!read_file(fname, &vshader, &vsize))
		{
			return false;
		}

		// Load fragment shader from filesystem
		snprintf(fname, sizeof(fname), "%s%s.frag", kAssetDir, name);
		if (!read_file(fname, &fshader, &fsize))
		{
			free(vshader);
			return false;
		}

		// Create required shaders and program
		g_vshaders[type] = glCreateShader(GL_CG_VERTEX_SHADER_EXT);
		g_fshaders[type] = glCreateShader(GL_CG_FRAGMENT_SHADER_EXT);
		g_programs[type] = glCreateProgram();
		if (g_vshaders[type] == 0 || g_fshaders[type] == 0 || g_programs[type] == 0)
		{
			fatal_error("Cannot create shader/program objects for %s (vs=%u fs=%u prog=%u)",
				name, (unsigned)g_vshaders[type], (unsigned)g_fshaders[type],
				(unsigned)g_programs[type]);
			free(fshader);
			free(vshader);
			return false;
		}

		// Compiling vertex shader
		glShaderSource(g_vshaders[type], 1, &vshader, &vsize);
		glCompileShader(g_vshaders[type]);
		glGetShaderiv(g_vshaders[type], GL_COMPILE_STATUS, &status);
		if (status != GL_TRUE)
		{
			GLsizei logLength = 0;
			infoLog[0] = '\0';
			glGetShaderInfoLog(g_vshaders[type], (GLsizei)sizeof(infoLog), &logLength, infoLog);
			infoLog[sizeof(infoLog) - 1] = '\0';
			fatal_error("Vertex shader %s%s.vert failed to compile: %s", kAssetDir, name, infoLog);
			free(fshader);
			free(vshader);
			return false;
		}

		// Compiling fragment shader
		glShaderSource(g_fshaders[type], 1, &fshader, &fsize);
		glCompileShader(g_fshaders[type]);
		glGetShaderiv(g_fshaders[type], GL_COMPILE_STATUS, &status);
		if (status != GL_TRUE)
		{
			GLsizei logLength = 0;
			infoLog[0] = '\0';
			glGetShaderInfoLog(g_fshaders[type], (GLsizei)sizeof(infoLog), &logLength, infoLog);
			infoLog[sizeof(infoLog) - 1] = '\0';
			fatal_error("Fragment shader %s%s.frag failed to compile: %s", kAssetDir, name, infoLog);
			free(fshader);
			free(vshader);
			return false;
		}

		// Attaching shaders to final program
		glAttachShader(g_programs[type], g_vshaders[type]);
		glAttachShader(g_programs[type], g_fshaders[type]);

		// Binding attrib locations for the given shaders
		glBindAttribLocation(g_programs[type], 0, "position");
		glBindAttribLocation(g_programs[type], 1, "normal");

		// Linking program
		glLinkProgram(g_programs[type]);
		glGetProgramiv(g_programs[type], GL_LINK_STATUS, &status);
		if (status != GL_TRUE)
		{
			GLsizei logLength = 0;
			infoLog[0] = '\0';
			glGetProgramInfoLog(g_programs[type], (GLsizei)sizeof(infoLog), &logLength, infoLog);
			infoLog[sizeof(infoLog) - 1] = '\0';
			fatal_error("Program '%s' failed to link: %s", name, infoLog);
			free(fshader);
			free(vshader);
			return false;
		}

		// Getting uniforms locations for the given shaders
		g_modelMatrixLoc[type] = glGetUniformLocation(g_programs[type], "modelMatrix");
		g_viewMatrixLoc[type] = glGetUniformLocation(g_programs[type], "viewMatrix");
		g_projectionMatrixLoc[type] = glGetUniformLocation(g_programs[type], "projectionMatrix");
		g_normalMatrixLoc[type] = glGetUniformLocation(g_programs[type], "normalMatrix");
		g_pointLightPositionLoc[type] = glGetUniformLocation(g_programs[type], "pointLightPosition");
		g_KdLoc[type] = glGetUniformLocation(g_programs[type], "Kd");
		g_diffuseColorLoc[type] = glGetUniformLocation(g_programs[type], "diffuseColor");

		warn_if_missing(g_modelMatrixLoc[type], "modelMatrix", name);
		warn_if_missing(g_viewMatrixLoc[type], "viewMatrix", name);
		warn_if_missing(g_projectionMatrixLoc[type], "projectionMatrix", name);
		warn_if_missing(g_normalMatrixLoc[type], "normalMatrix", name);
		warn_if_missing(g_pointLightPositionLoc[type], "pointLightPosition", name);
		warn_if_missing(g_KdLoc[type], "Kd", name);
		warn_if_missing(g_diffuseColorLoc[type], "diffuseColor", name);

		// Deleting temporary buffers
		free(fshader);
		free(vshader);
		return true;
	}

	// Loads an OBJ with Tiniest Obj Loader and reports the full path on failure.
	bool load_model(const char *fileName, to_model *model)
	{
		char path[256];
		int result;

		snprintf(path, sizeof(path), "%s%s", kAssetDir, fileName);
		result = to_loadObj(path, model);
		if (result != TO_OK)
		{
			fatal_error("Cannot open %s: %s (%d)", path,
				result == TO_NOFILE ? "file not found" : "out of memory", result);
			return false;
		}
		if (model->pos == 0 || model->normals == 0 || model->num_vertices <= 0)
		{
			fatal_error("Model %s produced no geometry", path);
			return false;
		}
		return true;
	}

	// Updates the camera basis vectors from the yaw/pitch orientation.
	void update_camera()
	{
		// Based on https://learnopengl.com/#!Getting-started/Camera
		const float yaw = sm::radians((float)g_cameraOrientation.getX());
		const float pitch = sm::radians((float)g_cameraOrientation.getY());

		g_cameraFront = sm::normalize(sm::vec3(
			cosf(yaw) * cosf(pitch),
			sinf(pitch),
			sinf(yaw) * cosf(pitch)));
		g_front = sm::vec3((float)g_cameraFront.getX(), 0.0f, (float)g_cameraFront.getZ());
		g_cameraRight = sm::normalize(sm::cross(g_cameraFront, g_up));
		g_cameraUp = sm::normalize(sm::cross(g_cameraRight, g_cameraFront));
	}

	// Draws a model (client-side position + normal arrays, as in the original).
	void drawModel(to_model *mdl)
	{
		// Draws a model (client-side position + normal arrays, as in the original).
		glEnableVertexAttribArray(0);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, mdl->pos);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, mdl->normals);
		glDrawArrays(GL_TRIANGLES, 0, mdl->num_vertices);
	}

	// Reads the pad; a failed or all-zero read (no controller on a headless unit) becomes
	// neutral sticks so the default camera pose is stable without input.
	void read_pad(SceCtrlData *pad)
	{
		memset(pad, 0, sizeof(*pad));
		if (sceCtrlPeekBufferPositive(0, pad, 1) < 0)
		{
			pad->lx = 127;
			pad->ly = 127;
			pad->rx = 127;
			pad->ry = 127;
			pad->buttons = 0;
			return;
		}
		if (pad->buttons == 0 && pad->lx == 0 && pad->ly == 0 && pad->rx == 0 && pad->ry == 0)
		{
			pad->lx = 127;
			pad->ly = 127;
			pad->rx = 127;
			pad->ry = 127;
		}
	}
} // namespace

// GPU-bound probe (diagnostic): ux0:data/sgxl_probe_passes.dat = N (1..8). N=1 is the
// unchanged normal path; N>1 disables depth at init and draws the plane+bunny scene N
// times per swap so every pass performs the full vertex/fragment/fill work. Used to
// compare real VitaGL's GPU cost per pass with sgxl's without CPU-wall hiding.
static int cameraProbeClearMask(void)
{
	static int s_clearMask = -1;
	if (s_clearMask < 0)
	{
		s_clearMask = 3;
		FILE *clearFile = fopen("ux0:data/sgxl_probe_clear_mask.dat", "rb");
		if (clearFile != 0)
		{
			int value = 3;
			if (fscanf(clearFile, "%d", &value) == 1 && value >= 0 && value <= 3)
			{
				s_clearMask = value;
			}
			fclose(clearFile);
		}
	}
	return s_clearMask;
}

static int cameraProbeMask(void)
{
	static int s_mask = -1;
	if (s_mask < 0)
	{
		s_mask = 7;
		FILE *maskFile = fopen("ux0:data/sgxl_probe_mask.dat", "rb");
		if (maskFile != 0)
		{
			int value = 7;
			if (fscanf(maskFile, "%d", &value) == 1 && value >= 0 && value <= 7)
			{
				s_mask = value;
			}
			fclose(maskFile);
		}
	}
	return s_mask;
}

static int cameraProbePasses(void)
{
	static int s_passes = -1;
	if (s_passes < 0)
	{
		s_passes = 1;
		FILE *probeFile = fopen("ux0:data/sgxl_probe_passes.dat", "rb");
		if (probeFile != 0)
		{
			int value = 1;
			if (fscanf(probeFile, "%d", &value) == 1 && value >= 1 && value <= 8)
			{
				s_passes = value;
			}
			fclose(probeFile);
		}
	}
	return s_passes;
}

extern "C" int sample_camera_init(void)
{
	g_error = false;
	g_ready = false;

	// Initializing graphics device
	if (!SAMPLE_VGL_INIT_OK(vglInit(0x800000)))
	{
		fatal_error("vglInit(0x800000) failed");
		return 1;
	}

	// Default sample state (the original initialized these in main()).
	g_lightPos0 = sm::vec3(5.0f, 10.0f, 10.0f);
	g_up = sm::vec3(0.0f, 1.0f, 0.0f);
	g_front = sm::vec3(0.0f, 1.0f, 0.0f);
	g_canFly = GL_FALSE;
	g_cameraPos = sm::vec3(0.0f, 0.0f, 7.0f);
	g_cameraOrientation = sm::vec3(-90.0f, 0.0f, 0.0f);
	g_oldButtons = 0u;
	g_spinning = GL_TRUE;
	g_wireframe = GL_FALSE;
	g_deltaTime = 0.0f;
	g_orientationY = 0.0f;
	g_captureMode = sample_capture_active() != 0;
	if (g_captureMode)
	{
		g_spinning = GL_FALSE;
		g_orientationY = 45.0f;
		printf("[camera] golden capture mode (deterministic pose 45 deg)\n");
		fflush(stdout);
	}

	// Enabling sampling for the analogs
	sceCtrlSetSamplingMode(SCE_CTRL_MODE_ANALOG_WIDE);

	// Setting screen clear color
	glClearColor(0.26f, 0.46f, 0.98f, 1.0f);

	// Enabling depth test (the multi-pass GPU probe disables it for full overdraw work)
	glEnable(GL_DEPTH_TEST);
	if (cameraProbePasses() > 1)
	{
		glDisable(GL_DEPTH_TEST);
	}

	// Projection matrix: FOV angle, aspect ratio, near and far planes
	const sm::Matrix4 projection = sm::perspective(45.0f, 960.0f / 544.0f, 0.1f, 10000.0f);
	float projectionArray[16];
	sm::store(projection, projectionArray);

	// Setting up our shaders
	if (!load_shader("lambertian", LAMBERTIAN))
	{
		return 1;
	}

	// Setting constant uniform values. glUniform* applies to the currently bound program,
	// so bind each program while uploading its constants.
	float lightPosArray[3];
	sm::store(g_lightPos0, lightPosArray);
	for (int i = 0; i < kShadersNum; i++)
	{
		glUseProgram(g_programs[i]);
		glUniform3fv(g_diffuseColorLoc[i], 1, g_diffuseColor);
		glUniform1f(g_KdLoc[i], g_Kd);
		glUniformMatrix4fv(g_projectionMatrixLoc[i], 1, GL_FALSE, projectionArray);
		glUniform3fv(g_pointLightPositionLoc[i], 1, lightPosArray);
	}

	// Setting default in use shader
	const int shader_idx = LAMBERTIAN;
	glUseProgram(g_programs[shader_idx]);

	// Loading our models
	if (!load_model("plane.obj", &g_plane))
	{
		return 1;
	}
	if (!load_model("bunny.obj", &g_bunny))
	{
		return 1;
	}
	// Setting up camera
	update_camera();

	// Start the frame clock at init so the first frame's delta time is small (the original
	// used lastFrame = 0, which made the first frame jump by the process uptime).
	g_lastFrame = (float)sceKernelGetProcessTimeWide() / 1000000.0f;

	g_ready = true;
	printf("[camera] init ok: lambertian program, bunny=%d vertices, plane=%d vertices\n",
		g_bunny.num_vertices, g_plane.num_vertices);
	fflush(stdout);
	return 0;
}

extern "C" void sample_camera_frame(void)
{
	if (!g_ready || g_error)
	{
		return;
	}

	// Reading inputs
	SceCtrlData pad;
	read_pad(&pad);
	if (g_captureMode)
	{
		// Ignore physical controller state (a disconnected pad reads all-zero, which would
		// otherwise look like full deflection).
		pad.buttons = 0u;
		pad.lx = 127u;
		pad.ly = 127u;
		pad.rx = 127u;
		pad.ry = 127u;
	}

	// Calculating delta time in seconds. Capture mode uses a fixed 1/60 s step so nothing in
	// the captured frames depends on the frame rate.
	if (g_captureMode)
	{
		g_deltaTime = 1.0f / 60.0f;
	}
	else
	{
		const GLfloat currentFrame = (float)sceKernelGetProcessTimeWide() / 1000000.0f;
		g_deltaTime = currentFrame - g_lastFrame;
		g_lastFrame = currentFrame;
	}

	// Clearing color and depth buffers (probe mask bit0=1; default all bits). The
	// diagnostic clear-mask bit0/bit1 selects colour/depth independently.
	GLbitfield probeClearBits = 0;
	if ((cameraProbeMask() & 1) != 0)
	{
		const int clearMask = cameraProbeClearMask();
		if ((clearMask & 1) != 0) { probeClearBits |= GL_COLOR_BUFFER_BIT; }
		if ((clearMask & 2) != 0) { probeClearBits |= GL_DEPTH_BUFFER_BIT; }
		if (probeClearBits != 0)
		{
			glClear(probeClearBits);
		}
	}

	// Checking for wireframe mode changes requests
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

	// Checking for spinning mode changes requests
	if (CHECK_BTN(SCE_CTRL_CIRCLE))
	{
		g_spinning = !g_spinning;
	}

	// Checking for flying mode changes requests
	if (CHECK_BTN(SCE_CTRL_TRIANGLE))
	{
		g_canFly = !g_canFly;
	}

	// Dealing with camera orientation changes
	GLboolean needs_camera_update = GL_FALSE;
	const int rx = (int)pad.rx - 127;
	const int ry = (int)pad.ry - 127;
	if (rx < -kAnalogsDeadzone)
	{
		g_cameraOrientation.setX((float)g_cameraOrientation.getX()
			+ (float)rx * kCameraSensitivity);
		needs_camera_update = GL_TRUE;
	}
	else if (rx > kAnalogsDeadzone)
	{
		g_cameraOrientation.setX((float)g_cameraOrientation.getX()
			+ (float)rx * kCameraSensitivity);
		needs_camera_update = GL_TRUE;
	}
	if (ry < -kAnalogsDeadzone)
	{
		g_cameraOrientation.setY((float)g_cameraOrientation.getY()
			- (float)ry * kCameraSensitivity);
		needs_camera_update = GL_TRUE;
	}
	else if (ry > kAnalogsDeadzone)
	{
		g_cameraOrientation.setY((float)g_cameraOrientation.getY()
			- (float)ry * kCameraSensitivity);
		needs_camera_update = GL_TRUE;
	}

	// Dealing with movements
	const int lx = (int)pad.lx - 127;
	const int ly = (int)pad.ly - 127;
	const float moveStep = kMovementSpeed * g_deltaTime;
	if (lx < -kAnalogsDeadzone)
	{
		g_cameraPos -= g_cameraRight * moveStep;
	}
	else if (lx > kAnalogsDeadzone)
	{
		g_cameraPos += g_cameraRight * moveStep;
	}
	if (ly < -kAnalogsDeadzone)
	{
		g_cameraPos += (g_canFly ? g_cameraFront : g_front) * moveStep;
	}
	else if (ly > kAnalogsDeadzone)
	{
		g_cameraPos -= (g_canFly ? g_cameraFront : g_front) * moveStep;
	}

	// Performing camera setup update if required
	if (needs_camera_update)
	{
		// Preventing pitch to get on the "back"
		float pitch = (float)g_cameraOrientation.getY();
		if (pitch < -89.0f)
		{
			pitch = -89.0f;
		}
		else if (pitch > 89.0f)
		{
			pitch = 89.0f;
		}
		g_cameraOrientation.setY(pitch);
		update_camera();
	}

	// Properly altering rotation angle if spinning mode is enabled
	if (g_spinning)
	{
		g_orientationY += g_deltaTime * kSpinSpeed;
	}

	// Keep the single sample program current (the original bound it once in main()).
	glUseProgram(g_programs[LAMBERTIAN]);

	// View matrix: camera position, view direction, camera "up" vector
	const sm::Matrix4 view = sm::lookAt(g_cameraPos, g_cameraPos + g_cameraFront, g_cameraUp);
	float modelArray[16];
	float normalArray[9];
	float viewArray[16];
	sm::store(view, viewArray);
	glUniformMatrix4fv(g_viewMatrixLoc[LAMBERTIAN], 1, GL_FALSE, viewArray);

	// Drawing plane
	sm::Matrix4 planeModelMatrix = sm::identity4();
	planeModelMatrix = sm::translate(planeModelMatrix, sm::vec3(0.0f, -1.0f, 0.0f));
	planeModelMatrix = sm::scale(planeModelMatrix, sm::vec3(10.0f, 1.0f, 10.0f));
	const sm::Matrix3 planeNormalMatrix = sm::inverseTranspose(view * planeModelMatrix);
	sm::store(planeModelMatrix, modelArray);
	sm::store(planeNormalMatrix, normalArray);
	glUniformMatrix4fv(g_modelMatrixLoc[LAMBERTIAN], 1, GL_FALSE, modelArray);
	glUniformMatrix3fv(g_normalMatrixLoc[LAMBERTIAN], 1, GL_FALSE, normalArray);
	if ((cameraProbeMask() & 2) != 0)
	{
		drawModel(&g_plane);
	}

	// Drawing bunny
	sm::Matrix4 bunnyModelMatrix = sm::identity4();
	bunnyModelMatrix = sm::translate(bunnyModelMatrix, sm::vec3(0.0f, 0.0f, 0.0f));
	bunnyModelMatrix = sm::rotate(bunnyModelMatrix, sm::radians(g_orientationY),
		sm::vec3(0.0f, 1.0f, 0.0f));
	bunnyModelMatrix = sm::scale(bunnyModelMatrix, sm::vec3(0.3f, 0.3f, 0.3f));
	const sm::Matrix3 bunnyNormalMatrix = sm::inverseTranspose(view * bunnyModelMatrix);
	sm::store(bunnyModelMatrix, modelArray);
	sm::store(bunnyNormalMatrix, normalArray);
	glUniformMatrix4fv(g_modelMatrixLoc[LAMBERTIAN], 1, GL_FALSE, modelArray);
	glUniformMatrix3fv(g_normalMatrixLoc[LAMBERTIAN], 1, GL_FALSE, normalArray);
	if ((cameraProbeMask() & 4) != 0)
	{
		drawModel(&g_bunny);
	}

	// GPU-bound probe extra passes (depth was disabled at init for N>1): redraw the same
	// bunny with identical uniforms so all passes share one program group/state and the
	// extra cost is pure client staging + vertex/fragment/fill GPU work. With the default
	// 2 MiB frame staging the extra bunny copies exhaust the budget (draws skipped); run
	// with ux0:data/sgxl_probe_staging_mb.dat=8 on sgxl for a clean scaling measurement.
	const int probePasses = cameraProbePasses();
	if (cameraProbeMask() == 1)
	{
		// Clear-only probe: repeat the full clear N times so its GPU cost can be measured
		// as the N=2 -> N=6 slope on real and sgxl.
		for (int pass = 1; pass < probePasses && probeClearBits != 0; pass++)
		{
			glClear(probeClearBits);
		}
	}
	else if ((cameraProbeMask() & 4) != 0)
	{
		for (int pass = 1; pass < probePasses; pass++)
		{
			drawModel(&g_bunny);
		}
	}

	// Remember the button state for the next frame's edge detection, then present.
	g_oldButtons = pad.buttons;
	vglSwapBuffers(GL_FALSE);
}
