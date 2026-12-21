/*
 * Port of the official VitaGL sample "illumination_models"
 * (ref/vitagl and stuff/vitaGL/samples/illumination_models/main.cpp).
 *
 * One static plane plus a spinning cube, sphere and bunny, lit by a point light under four
 * selectable illumination models (LAMBERTIAN, PHONG, BLINN_PHONG, FDG) built from Cg
 * vertex/fragment shader pairs. LEFT/RIGHT switch the model, CIRCLE toggles spinning and
 * CROSS toggles wireframe.
 *
 * Adapted for the sgxl sample harness:
 *   - split into sample_illumination_models_init()/..._frame(); render ONE frame per call and
 *     present with vglSwapBuffers(GL_FALSE); no main() loop;
 *   - all globals/helpers are file-static (anonymous namespace);
 *   - GLM replaced by SCE Vectormath via "sample_math.h"; matrices are packed with
 *     sm::store() before glUniformMatrix4fv/3fv (Matrix3 is SIMD-padded, never uploaded raw);
 *   - assets read from ux0:data/sgxl_samples/illumination_models/ (see the .assets manifest);
 *   - fatal_error() no longer opens a SceMsgDialog / exits the process: it prints the reason,
 *     sets an error flag and init returns non-zero so the harness logs FAIL;
 *   - each program is bound before its constants are uploaded: glUniform* needs a current
 *     program (the original uploaded all programs' constants before any glUseProgram, which
 *     sgxl rejects with GL_INVALID_OPERATION);
 *   - a failed controller read is treated as "no buttons pressed"; button handling is unchanged.
 */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <kernel.h>
#include <ctrl.h>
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
	const char *const kAssetDir = "ux0:data/sgxl_samples/illumination_models/";

	// Number of shader sets available
	const int kShadersNum = 4;

	// Position of our point light source
	sm::Vector3 g_lightPos0;

	// Setup for our point light source
	GLfloat g_diffuseColor[3] = { 1.0f, 0.0f, 0.0f };
	GLfloat g_specularColor[3] = { 1.0f, 1.0f, 1.0f };
	GLfloat g_ambientColor[3] = { 0.1f, 0.1f, 0.1f };

	// Weights for the diffusive, specular and ambient components
	GLfloat g_Kd = 0.5f;
	GLfloat g_Ks = 0.4f;
	GLfloat g_Ka = 0.1f;

	// Shininess coefficient for Phong and Blinn-Phong illumination models
	GLfloat g_shininess = 25.0f;

	// Roughness index for FDG illumination model
	GLfloat g_roughness = 0.2f;

	// Fresnel reflectance at 0 degree (Schlik's approximation)
	GLfloat g_F0 = 0.9f;

	// Available illumination models
	enum
	{
		LAMBERTIAN,
		PHONG,
		BLINN_PHONG,
		FDG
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
	GLint g_shininessLoc[kShadersNum];
	GLint g_KaLoc[kShadersNum];
	GLint g_KdLoc[kShadersNum];
	GLint g_KsLoc[kShadersNum];
	GLint g_ambientColorLoc[kShadersNum];
	GLint g_diffuseColorLoc[kShadersNum];
	GLint g_specularColorLoc[kShadersNum];
	GLint g_alphaLoc[kShadersNum];
	GLint g_F0Loc[kShadersNum];

	// Loaded models
	to_model g_plane;
	to_model g_bunny;
	to_model g_sphere;
	to_model g_cube;

	// Constant view matrix and the static plane's matrices (packed once in init)
	sm::Matrix4 g_view;
	float g_planeModel[16];
	float g_planeNormal[9];

	// Frame state (the originals lived in main()'s loop scope)
	int g_shaderIndex = LAMBERTIAN;
	uint32_t g_oldButtons = 0u;
	GLboolean g_spinning = GL_TRUE;
	GLboolean g_wireframe = GL_FALSE;
	GLfloat g_deltaTime = 0.0f;
	GLfloat g_lastFrame = 0.0f;
	GLfloat g_orientationY = 0.0f;
	const GLfloat kSpinSpeed = 30.0f;

	// Deterministic capture mode (ux0:data/sample_capture.txt or ux0:data/sgxl_dump.txt):
	// neutral pad, spinning off and a fixed 1/60 s delta time. Normal runs are untouched.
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

		printf("[illumination_models] ERROR: %s\n", message);
		fflush(stdout);
		g_error = true;
	}

	// A missing uniform is not fatal (the shader may be optimized differently), but it is
	// worth surfacing once at init because it would silently change the lighting.
	void warn_if_missing(GLint location, const char *uniformName, const char *shaderName)
	{
		if (location < 0)
		{
			printf("[illumination_models] WARNING: uniform '%s' not found in shader '%s'\n",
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
	// every uniform location (same layout as the original loadShader()).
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
		g_shininessLoc[type] = glGetUniformLocation(g_programs[type], "shininess");
		g_KaLoc[type] = glGetUniformLocation(g_programs[type], "Ka");
		g_KdLoc[type] = glGetUniformLocation(g_programs[type], "Kd");
		g_KsLoc[type] = glGetUniformLocation(g_programs[type], "Ks");
		g_ambientColorLoc[type] = glGetUniformLocation(g_programs[type], "ambientColor");
		g_diffuseColorLoc[type] = glGetUniformLocation(g_programs[type], "diffuseColor");
		g_specularColorLoc[type] = glGetUniformLocation(g_programs[type], "specularColor");
		g_alphaLoc[type] = glGetUniformLocation(g_programs[type], "alpha");
		g_F0Loc[type] = glGetUniformLocation(g_programs[type], "F0");

		// Deleting temporary buffers
		free(fshader);
		free(vshader);
		return true;
	}

	// Warns about uniforms each illumination model's shader is expected to contain. The
	// per-model-only uniforms are absent from the other shaders (location -1 is expected).
	void check_uniform_locations()
	{
		warn_if_missing(g_modelMatrixLoc[LAMBERTIAN], "modelMatrix", "lambertian");
		warn_if_missing(g_viewMatrixLoc[LAMBERTIAN], "viewMatrix", "lambertian");
		warn_if_missing(g_projectionMatrixLoc[LAMBERTIAN], "projectionMatrix", "lambertian");
		warn_if_missing(g_normalMatrixLoc[LAMBERTIAN], "normalMatrix", "lambertian");
		warn_if_missing(g_pointLightPositionLoc[LAMBERTIAN], "pointLightPosition", "lambertian");
		warn_if_missing(g_KdLoc[LAMBERTIAN], "Kd", "lambertian");
		warn_if_missing(g_diffuseColorLoc[LAMBERTIAN], "diffuseColor", "lambertian");

		warn_if_missing(g_modelMatrixLoc[PHONG], "modelMatrix", "phong");
		warn_if_missing(g_viewMatrixLoc[PHONG], "viewMatrix", "phong");
		warn_if_missing(g_projectionMatrixLoc[PHONG], "projectionMatrix", "phong");
		warn_if_missing(g_normalMatrixLoc[PHONG], "normalMatrix", "phong");
		warn_if_missing(g_pointLightPositionLoc[PHONG], "pointLightPosition", "phong");
		warn_if_missing(g_KdLoc[PHONG], "Kd", "phong");
		warn_if_missing(g_diffuseColorLoc[PHONG], "diffuseColor", "phong");
		warn_if_missing(g_KaLoc[PHONG], "Ka", "phong");
		warn_if_missing(g_KsLoc[PHONG], "Ks", "phong");
		warn_if_missing(g_shininessLoc[PHONG], "shininess", "phong");
		warn_if_missing(g_ambientColorLoc[PHONG], "ambientColor", "phong");
		warn_if_missing(g_specularColorLoc[PHONG], "specularColor", "phong");

		warn_if_missing(g_modelMatrixLoc[BLINN_PHONG], "modelMatrix", "blinn");
		warn_if_missing(g_viewMatrixLoc[BLINN_PHONG], "viewMatrix", "blinn");
		warn_if_missing(g_projectionMatrixLoc[BLINN_PHONG], "projectionMatrix", "blinn");
		warn_if_missing(g_normalMatrixLoc[BLINN_PHONG], "normalMatrix", "blinn");
		warn_if_missing(g_pointLightPositionLoc[BLINN_PHONG], "pointLightPosition", "blinn");
		warn_if_missing(g_KdLoc[BLINN_PHONG], "Kd", "blinn");
		warn_if_missing(g_diffuseColorLoc[BLINN_PHONG], "diffuseColor", "blinn");
		warn_if_missing(g_KaLoc[BLINN_PHONG], "Ka", "blinn");
		warn_if_missing(g_KsLoc[BLINN_PHONG], "Ks", "blinn");
		warn_if_missing(g_shininessLoc[BLINN_PHONG], "shininess", "blinn");
		warn_if_missing(g_ambientColorLoc[BLINN_PHONG], "ambientColor", "blinn");
		warn_if_missing(g_specularColorLoc[BLINN_PHONG], "specularColor", "blinn");

		warn_if_missing(g_modelMatrixLoc[FDG], "modelMatrix", "fdg");
		warn_if_missing(g_viewMatrixLoc[FDG], "viewMatrix", "fdg");
		warn_if_missing(g_projectionMatrixLoc[FDG], "projectionMatrix", "fdg");
		warn_if_missing(g_normalMatrixLoc[FDG], "normalMatrix", "fdg");
		warn_if_missing(g_pointLightPositionLoc[FDG], "pointLightPosition", "fdg");
		warn_if_missing(g_KdLoc[FDG], "Kd", "fdg");
		warn_if_missing(g_diffuseColorLoc[FDG], "diffuseColor", "fdg");
		warn_if_missing(g_alphaLoc[FDG], "alpha", "fdg");
		warn_if_missing(g_F0Loc[FDG], "F0", "fdg");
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

	// Draws a model (client-side position + normal arrays, as in the original).
	void drawModel(to_model *mdl)
	{
		glEnableVertexAttribArray(0);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, mdl->pos);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, mdl->normals);
		glDrawArrays(GL_TRIANGLES, 0, mdl->num_vertices);
	}

	// Builds translate(tx, 0, 0) * rotateY(angle) * scale(s), uploads model + normal
	// matrices (normal = inverse-transpose of view * model, as in the original) and draws.
	void draw_transformed_model(to_model *model, float tx, float uniformScale,
		float angleRadians)
	{
		sm::Matrix4 modelMatrix = sm::identity4();
		modelMatrix = sm::translate(modelMatrix, sm::vec3(tx, 0.0f, 0.0f));
		modelMatrix = sm::rotate(modelMatrix, angleRadians, sm::vec3(0.0f, 1.0f, 0.0f));
		modelMatrix = sm::scale(modelMatrix,
			sm::vec3(uniformScale, uniformScale, uniformScale));
		const sm::Matrix3 normalMatrix = sm::inverseTranspose(g_view * modelMatrix);

		float modelArray[16];
		float normalArray[9];
		sm::store(modelMatrix, modelArray);
		sm::store(normalMatrix, normalArray);

		glUniformMatrix4fv(g_modelMatrixLoc[g_shaderIndex], 1, GL_FALSE, modelArray);
		glUniformMatrix3fv(g_normalMatrixLoc[g_shaderIndex], 1, GL_FALSE, normalArray);
		drawModel(model);
	}
} // namespace

extern "C" int sample_illumination_models_init(void)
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
	g_shaderIndex = LAMBERTIAN;
	g_oldButtons = 0u;
	g_spinning = GL_TRUE;
	g_wireframe = GL_FALSE;
	g_deltaTime = 0.0f;
	g_orientationY = 0.0f;
	g_captureMode = sample_capture_active() != 0;
	if (g_captureMode)
	{
		g_spinning = GL_FALSE;
		g_orientationY = 0.0f;
	}

	// Setting screen clear color
	glClearColor(0.26f, 0.46f, 0.98f, 1.0f);

	// Enabling depth test
	glEnable(GL_DEPTH_TEST);

	// Projection matrix: FOV angle, aspect ratio, near and far planes
	const sm::Matrix4 projection = sm::perspective(45.0f, 960.0f / 544.0f, 0.1f, 10000.0f);

	// View matrix: position, view direction, camera "up" vector
	g_view = sm::lookAt(sm::vec3(0.0f, 0.0f, 7.0f), sm::vec3(0.0f, 0.0f, -7.0f),
		sm::vec3(0.0f, 1.0f, 0.0f));

	float projectionArray[16];
	float viewArray[16];
	sm::store(projection, projectionArray);
	sm::store(g_view, viewArray);

	// Calculating plane model and normal matrices since static
	sm::Matrix4 planeModelMatrix = sm::identity4();
	planeModelMatrix = sm::translate(planeModelMatrix, sm::vec3(0.0f, -1.0f, 0.0f));
	planeModelMatrix = sm::scale(planeModelMatrix, sm::vec3(10.0f, 1.0f, 10.0f));
	const sm::Matrix3 planeNormalMatrix = sm::inverseTranspose(g_view * planeModelMatrix);
	sm::store(planeModelMatrix, g_planeModel);
	sm::store(planeNormalMatrix, g_planeNormal);

	// Setting up our shaders
	if (!load_shader("lambertian", LAMBERTIAN))
	{
		return 1;
	}
	if (!load_shader("phong", PHONG))
	{
		return 1;
	}
	if (!load_shader("blinn", BLINN_PHONG))
	{
		return 1;
	}
	if (!load_shader("fdg", FDG))
	{
		return 1;
	}
	check_uniform_locations();

	// Setting constant uniform values. glUniform* applies to the currently bound program,
	// so bind each program while uploading its constants.
	float lightPosArray[3];
	sm::store(g_lightPos0, lightPosArray);
	for (int i = 0; i < kShadersNum; i++)
	{
		glUseProgram(g_programs[i]);
		glUniform3fv(g_diffuseColorLoc[i], 1, g_diffuseColor);
		if (i == FDG)
		{
			// Uniforms required only by FDG illumination model
			glUniform1f(g_alphaLoc[i], g_roughness);
			glUniform1f(g_F0Loc[i], g_F0);
		}
		else if (i != LAMBERTIAN)
		{
			// Uniforms required only by Phong and Blinn-Phong illumination models
			glUniform3fv(g_specularColorLoc[i], 1, g_specularColor);
			glUniform3fv(g_ambientColorLoc[i], 1, g_ambientColor);
			glUniform1f(g_KaLoc[i], g_Ka);
			glUniform1f(g_KsLoc[i], g_Ks);
			glUniform1f(g_shininessLoc[i], g_shininess);
		}
		glUniform1f(g_KdLoc[i], g_Kd);
		glUniformMatrix4fv(g_projectionMatrixLoc[i], 1, GL_FALSE, projectionArray);
		glUniformMatrix4fv(g_viewMatrixLoc[i], 1, GL_FALSE, viewArray);
		glUniform3fv(g_pointLightPositionLoc[i], 1, lightPosArray);
	}

	// Setting default in use shader
	glUseProgram(g_programs[g_shaderIndex]);

	// Loading our models
	if (!load_model("plane.obj", &g_plane))
	{
		return 1;
	}
	if (!load_model("bunny.obj", &g_bunny))
	{
		return 1;
	}
	if (!load_model("sphere.obj", &g_sphere))
	{
		return 1;
	}
	if (!load_model("cube.obj", &g_cube))
	{
		return 1;
	}

	// Start the frame clock at init so the first frame's delta time is small (the original
	// used lastFrame = 0, which made the first frame jump by the process uptime).
	g_lastFrame = (float)sceKernelGetProcessTimeWide() / 1000000.0f;

	g_ready = true;
	printf("[illumination_models] init ok: 4 programs, plane=%d bunny=%d sphere=%d cube=%d vertices\n",
		g_plane.num_vertices, g_bunny.num_vertices, g_sphere.num_vertices, g_cube.num_vertices);
	fflush(stdout);
	return 0;
}

extern "C" void sample_illumination_models_frame(void)
{
	if (!g_ready || g_error)
	{
		return;
	}

	// Reading inputs / delta time. Capture mode pins a neutral pad and a fixed 1/60 s step so
	// controller state and frame rate cannot change the captured scene.
	SceCtrlData pad;
	memset(&pad, 0, sizeof(pad));
	if (g_captureMode)
	{
		pad.buttons = 0u;
		pad.lx = 127u;
		pad.ly = 127u;
		pad.rx = 127u;
		pad.ry = 127u;
		g_deltaTime = 1.0f / 60.0f;
	}
	else
	{
		(void)sceCtrlPeekBufferPositive(0, &pad, 1);
		const GLfloat currentFrame = (float)sceKernelGetProcessTimeWide() / 1000000.0f;
		g_deltaTime = currentFrame - g_lastFrame;
		g_lastFrame = currentFrame;
	}

	// Clearing color and depth buffers
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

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

	// Properly altering rotation angle if spinning mode is enabled
	if (g_spinning)
	{
		g_orientationY += g_deltaTime * kSpinSpeed;
	}

	// Checking for illumination models changes requests
	if (CHECK_BTN(SCE_CTRL_LEFT))
	{
		g_shaderIndex--;
		if (g_shaderIndex < 0)
		{
			g_shaderIndex = kShadersNum - 1;
		}
	}
	else if (CHECK_BTN(SCE_CTRL_RIGHT))
	{
		g_shaderIndex = (g_shaderIndex + 1) % kShadersNum;
	}
	glUseProgram(g_programs[g_shaderIndex]);

	// Drawing plane (static model/normal matrices were computed once in init)
	glUniformMatrix4fv(g_modelMatrixLoc[g_shaderIndex], 1, GL_FALSE, g_planeModel);
	glUniformMatrix3fv(g_normalMatrixLoc[g_shaderIndex], 1, GL_FALSE, g_planeNormal);
	drawModel(&g_plane);

	// Drawing cube, sphere and bunny (translated along X, spinning on Y, scaled)
	const float angle = sm::radians(g_orientationY);
	draw_transformed_model(&g_cube, 0.0f, 0.8f, angle);
	draw_transformed_model(&g_sphere, -3.0f, 0.8f, angle);
	draw_transformed_model(&g_bunny, 3.0f, 0.3f, angle);

	// Remember the button state for the next frame's edge detection, then present.
	g_oldButtons = pad.buttons;
	vglSwapBuffers(GL_FALSE);
}
