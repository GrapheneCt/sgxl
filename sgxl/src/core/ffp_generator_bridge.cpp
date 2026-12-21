#include <stdlib.h>
#include <stdio.h>
#include "assets/shaders/generated/ffp_flat_gxp.h"
#include "utils/dbg.h"
#if !defined(SGXL_HOST_BUILD)
#include <kernel/threadmgr.h>
#endif
#include "core/ffp_generator_bridge.h"

#include <string.h>

#include "core/program_uniforms.h"
#include "shaders/ffp_shader_generator.h"
#include "shaders/shader_pipeline.h"

namespace sgxl {

namespace {

void convertState(const FfpState &source, FfpStateSnapshot *destination)
{
	memset(destination, 0, sizeof(*destination));
	destination->m_alphaTestMode = source.m_alphaTestMode;
	destination->m_fogMode = source.m_fogMode;
	destination->m_shadingMode = source.m_shadingMode;
	destination->m_pointSprite = source.m_pointSprite;
	destination->m_normalize = source.m_normalize;
	destination->m_lighting = source.m_lighting;
	destination->m_srgbMode = source.m_srgbMode;
	destination->m_fastPerspectiveCorrection = source.m_fastPerspectiveCorrection;
	destination->m_hasColors = source.m_hasColors;
	destination->m_fixedMask = source.m_fixedMask;
	destination->m_posFixedMask = source.m_posFixedMask;
	destination->m_clipPlanesNum = source.m_clipPlanesNum;
	destination->m_lightsNum = source.m_lightsNum;
	destination->m_hasNormals = source.m_hasNormals;
	destination->m_materialShininess = source.m_materialShininess;
	for (uint32_t c = 0; c < 4u; c++)
	{
		destination->m_globalAmbient[c] = source.m_globalAmbient[c];
		destination->m_materialAmbient[c] = source.m_materialAmbient[c];
		destination->m_materialDiffuse[c] = source.m_materialDiffuse[c];
		destination->m_materialSpecular[c] = source.m_materialSpecular[c];
		destination->m_materialEmission[c] = source.m_materialEmission[c];
	}
	for (uint32_t l = 0; l < 8u; l++)
	{
		for (uint32_t c = 0; c < 4u; c++)
		{
			destination->m_lightAmbient[l][c] = source.m_lightAmbient[l][c];
			destination->m_lightDiffuse[l][c] = source.m_lightDiffuse[l][c];
			destination->m_lightSpecular[l][c] = source.m_lightSpecular[l][c];
			destination->m_lightPosition[l][c] = source.m_lightPosition[l][c];
		}
		for (uint32_t c = 0; c < 3u; c++)
		{
			destination->m_lightAttenuation[l][c] = source.m_lightAttenuation[l][c];
		}
	}
	destination->m_numTextures = source.m_numTextures;
	for (uint32_t i = 0; i < kFfpMaxTextureUnits; i++)
	{
		destination->m_texEnvMode[i] = source.m_texEnvMode[i];
		destination->m_combinerRaw[i] = source.m_combinerRaw[i];
	}
	destination->m_combinerMask = source.m_combinerMask;
	destination->m_wvpOnGpu = source.m_wvpOnGpu;
	destination->m_isPointPrimitive = source.m_isPointPrimitive;
	destination->m_colorFixed = source.m_colorFixed;
}

void flattenMask(const FfpProgramMask &mask, FfpProgramKey *outKey)
{
	memset(outKey, 0, sizeof(*outKey));
	outKey->m_words[0] = mask.m_vertexMask;
	outKey->m_words[1] = mask.m_fragmentMask;
	outKey->m_words[2] = (uint32_t)(mask.m_combinerMask & 0xFFFFFFFFu);
	outKey->m_words[3] = (uint32_t)(mask.m_combinerMask >> 32);
	outKey->m_words[4] = mask.m_flags;
	outKey->m_words[5] = mask.m_combinerRaw[0];
	outKey->m_words[6] = mask.m_combinerRaw[1];
	outKey->m_words[7] = mask.m_combinerRaw[2];
}

} // namespace

void *createFfpGenerator(const Allocator &allocator)
{
	return createDefaultFfpShaderGenerator(allocator);
}

bool initializeFfpGenerator(void *generator, const Allocator &allocator)
{
	if (generator == 0)
	{
		return false;
	}
	FfpShaderGeneratorConfig config;
	memset(&config, 0, sizeof(config));
	config.m_allocator = allocator;
	config.m_flags = 0;
	return static_cast<FfpShaderGenerator *>(generator)->initialize(config)
		== kShaderResultOk;
}

void destroyFfpGenerator(void *generator, const Allocator &allocator)
{
	destroyFfpShaderGenerator((FfpShaderGenerator *)generator, allocator);
}

bool buildFfpGeneratorMask(void *generator, const FfpState &state, FfpProgramKey *outKey)
{
	if (generator == 0 || outKey == 0)
	{
		return false;
	}
	FfpStateSnapshot snapshot;
	convertState(state, &snapshot);
	FfpProgramMask mask;
	memset(&mask, 0, sizeof(mask));
	if (((FfpShaderGenerator *)generator)->buildMask(snapshot, 0, &mask)
		!= kShaderResultOk)
	{
		return false;
	}
	flattenMask(mask, outKey);
	// Point primitives need a distinct program entry so they never reuse the precompiled
	// flat GXP (which cannot honour glPointSize); keep the flag in the cache key. It lives
	// in a spare bit of the flags word; key word[5] carries the pass-0 combiner word
	// (two GL_COMBINE programs may differ only there).
	outKey->m_words[4] |= state.m_isPointPrimitive != 0u ? 0x100u : 0u;
	// GL_FIXED vertex colours change the generated vertex code; the mask has no spare bits,
	// so keep the colour fixed mode in the flags word above the point-primitive bit.
	outKey->m_words[4] |= (state.m_colorFixed & 0x7u) << 9;
	return true;
}

namespace {

// The flat-colour FFP tier (no textures/lights/fog/alpha test/clip planes/point sprites)
// is embedded precompiled (assets/shaders/generated/ffp_flat_gxp.h) and is the program
// used by glClear. This avoids the unstable runtime SceShaccCg compile of the large FFP
// Cg preamble for that tier. Reflection still runs through the normal GXP reflector, and
// the descriptor bindings are validated so a state that does not actually match the
// compiled program falls back to the runtime compiler.
bool stateIsFlatColourTier(const FfpStateSnapshot &state)
{
	// NOTE: the embedded flat GXP was compiled from the per-vertex-colour template
	// (has_colors=1): it expects the COLOR attribute and emits the COLOR varying. A
	// colour-less (tinted / LtintColor) state must NOT reuse it; that state falls back
	// to the runtime compiler because the precompiled program requires the COLOR input.
	return state.m_numTextures == 0u && state.m_lighting == 0u &&
		state.m_fogMode == 3u && state.m_alphaTestMode == 7u &&
		state.m_pointSprite == 0u && state.m_clipPlanesNum == 0u &&
		state.m_lightsNum == 0u && state.m_hasColors == 1u &&
		state.m_isPointPrimitive == 0u &&
		// The embedded flat GXP has no fixed conversion; the VitaGL model (masks set) needs
		// the runtime-compiled template with the fixed_mode defines.
		state.m_fixedMask == 0u && state.m_posFixedMask == 0u &&
		state.m_colorFixed == 0u;
}

bool tryPrecompiledFlatProgram(ShaderPipeline *pipeline, const FfpStateSnapshot &state,
	const FfpProgramDescriptor &descriptor, CompiledProgram *outVertex,
	CompiledProgram *outFragment)
{
	if (!stateIsFlatColourTier(state))
	{
		SGXL_LOG_INFO("sgxl: FFP precompiled tier skipped (tex=%u light=%u fog=%u alpha=%u "
			"sprite=%u clip=%u lights=%u)", state.m_numTextures, state.m_lighting,
			state.m_fogMode, state.m_alphaTestMode, state.m_pointSprite,
			state.m_clipPlanesNum, state.m_lightsNum);
		return false;
	}
	const struct
	{
		const unsigned char *m_data;
		uint32_t m_size;
		uint32_t m_stage;
		const CompiledProgram *unused;
	} stages[2] = {
		{ kFfpFlatVertexGxp, kFfpFlatVertexGxpSize, kShaderVertex, 0 },
		{ kFfpFlatFragmentGxp, kFfpFlatFragmentGxpSize, kShaderFragment, 0 },
	};
	CompiledProgram *outputs[2] = { outVertex, outFragment };
	for (uint32_t i = 0; i < 2u; i++)
	{
		ProgramBinary binary;
		memset(&binary, 0, sizeof(binary));
		binary.m_data = (void *)stages[i].m_data;
		binary.m_size = stages[i].m_size;
		binary.m_format = kProgramBinaryGxp;
		ShaderCompileRequest request;
		memset(&request, 0, sizeof(request));
		request.m_structVersion = kCompiledProgramVersion;
		request.m_unitCount = 1u;
		request.m_units[0].m_stage = stages[i].m_stage;
		request.m_units[0].m_language = kShaderLanguageCg;
		request.m_units[0].m_text = 0;
		request.m_units[0].m_length = 0;
		request.m_precompiledBinary = &binary;
		const ShaderResult reflectResult = pipeline->compileProgram(request, outputs[i]);
		if (reflectResult != kShaderResultOk)
		{
			SGXL_LOG_INFO("sgxl: FFP precompiled reflect stage=%u failed result=%d",
				stages[i].m_stage, (int)reflectResult);
			if (i == 1u)
			{
				pipeline->releaseProgram(*outVertex);
			}
			outVertex->reset();
			outFragment->reset();
			return false;
		}
	}
	FfpProgramDescriptor validated = descriptor;
	const ShaderResult validateResult = validateFfpProgramReflection(descriptor,
		*outVertex, *outFragment, &validated);
	if (validateResult != kShaderResultOk)
	{
		SGXL_LOG_INFO("sgxl: FFP precompiled validation failed result=%d diag=\"%s\"",
			(int)validateResult, validated.m_diagnostic);
		pipeline->releaseProgram(*outVertex);
		pipeline->releaseProgram(*outFragment);
		outVertex->reset();
		outFragment->reset();
		return false;
	}
	return true;
}

} // namespace

static bool compileFfpGeneratorProgramInline(void *generator, ShaderPipeline *pipeline,
	const FfpState &state, const FfpProgramKey &key, ProgramReflection *outReflection,
	CompiledProgram *outVertex, CompiledProgram *outFragment);

static bool compileFfpGeneratorProgramInline(void *generator, ShaderPipeline *pipeline,
	const FfpState &state, const FfpProgramKey &key, ProgramReflection *outReflection,
	CompiledProgram *outVertex, CompiledProgram *outFragment)
{
	if (generator == 0 || pipeline == 0 || outReflection == 0 || outVertex == 0
		|| outFragment == 0)
	{
		return false;
	}
	FfpStateSnapshot snapshot;
	convertState(state, &snapshot);

	memset(outVertex, 0, sizeof(*outVertex));
	memset(outFragment, 0, sizeof(*outFragment));
	outVertex->reset();
	outFragment->reset();

	FfpProgramMask mask;
	memset(&mask, 0, sizeof(mask));
	FfpProgramDescriptor descriptor;
	memset(&descriptor, 0, sizeof(descriptor));
	const ShaderResult descriptorResult = buildFfpProgramDescriptor(snapshot, 0,
		&descriptor);
	SGXL_LOG_INFO("sgxl: FFP inline start (descriptor=%d flags=0x%X bits=0x%X tex=%u)",
		(int)descriptorResult, descriptor.m_flags, descriptor.m_bindingCount,
		snapshot.m_numTextures);
	if (descriptorResult != kShaderResultOk)
	{
		return false;
	}
	mask = descriptor.m_mask;
	bool compiled = tryPrecompiledFlatProgram(pipeline, snapshot, descriptor, outVertex,
		outFragment);
	if (!compiled)
	{
		const ShaderResult ffpResult = compileFfpProgram(*(FfpShaderGenerator *)generator,
			*pipeline, snapshot, 0, &mask, outVertex, outFragment);
		if (ffpResult != kShaderResultOk)
		{
			SGXL_LOG_ERROR("sgxl: FFP compileFfpProgram result=%d (vdiag=%u fdiag=%u)",
				(int)ffpResult, outVertex->m_diagnostics.m_count,
				outFragment->m_diagnostics.m_count);
			for (uint32_t diagIndex = 0;
				diagIndex < outVertex->m_diagnostics.m_count && diagIndex < 4u;
				diagIndex++)
			{
				const ShaderDiagnostic &diagnostic =
					outVertex->m_diagnostics.m_items[diagIndex];
				SGXL_UNUSED(diagnostic); // only read by the debug log below
				SGXL_LOG_ERROR("sgxl: FFP VS diag[%u] level=%u code=%u line=%u: %s",
					diagIndex, diagnostic.m_level, diagnostic.m_code, diagnostic.m_line,
					diagnostic.m_message);
			}
			for (uint32_t diagIndex = 0;
				diagIndex < outFragment->m_diagnostics.m_count && diagIndex < 4u;
				diagIndex++)
			{
				const ShaderDiagnostic &diagnostic =
					outFragment->m_diagnostics.m_items[diagIndex];
				SGXL_UNUSED(diagnostic); // only read by the debug log below
				SGXL_LOG_ERROR("sgxl: FFP FS diag[%u] level=%u code=%u line=%u: %s",
					diagIndex, diagnostic.m_level, diagnostic.m_code, diagnostic.m_line,
					diagnostic.m_message);
			}
			return false;
		}
	}

	// The cache key was computed from the same generator/state; sanity-check it so a
	// key mismatch can never alias two different programs.
	FfpProgramKey verifyKey;
	flattenMask(mask, &verifyKey);
	// The program-cache key carries the point-primitive flag in the flags word so point
	// draws never reuse the precompiled flat GXP; mirror it here so the sanity check
	// compares like keys (word 5..7 carry the per-pass combiner raw words).
	if (snapshot.m_isPointPrimitive != 0u)
	{
		verifyKey.m_words[4] |= 0x100u;
	}
	// Mirror the GL_FIXED vertex-colour cache-key bits as well (see buildFfpGeneratorMask).
	verifyKey.m_words[4] |= (snapshot.m_colorFixed & 0x7u) << 9;
	if (!ffpProgramKeysEqual(verifyKey, key))
	{
		SGXL_LOG_ERROR("sgxl: FFP cache key mismatch (verify=%08X/%08X key=%08X/%08X)",
			verifyKey.m_words[0], verifyKey.m_words[1], key.m_words[0], key.m_words[1]);
		pipeline->releaseProgram(*outVertex);
		pipeline->releaseProgram(*outFragment);
		memset(outVertex, 0, sizeof(*outVertex));
		memset(outFragment, 0, sizeof(*outFragment));
		return false;
	}

	memset(outReflection, 0, sizeof(*outReflection));
	outReflection->m_uniformBufferAlignment = 16;
	uint32_t uniformLocationCursor = 0;
	convertCompiledReflection(*outVertex, outReflection, &uniformLocationCursor, true);
	convertCompiledReflection(*outFragment, outReflection, &uniformLocationCursor, false);
	finalizeUniformLayout(outReflection);
	return true;
}

#if !defined(SGXL_HOST_BUILD)
// SceShaccCg is a deep, stack-hungry compiler and the application main-thread stack can
// be too small for the full FFP Cg preamble (intermittent stack overflow inside the
// compile). Run the first-time FFP compile on a dedicated 1 MiB-stack thread; programs are
// cached, so this only happens on a cold variant.
namespace {

struct FfpCompileThreadArgs
{
	void *m_generator;
	ShaderPipeline *m_pipeline;
	const FfpState *m_state;
	const FfpProgramKey *m_key;
	ProgramReflection *m_reflection;
	CompiledProgram *m_vertex;
	CompiledProgram *m_fragment;
	int32_t m_result;
};

int32_t ffpCompileThreadEntry(SceSize argSize, void *argBlock)
{
	(void)argSize;
	if (argBlock == 0)
	{
		return -1;
	}
	// sceKernelStartThread copies the argument block onto the thread stack, so the block
	// carries a POINTER to the shared args struct; the result must land in that shared
	// struct for the waiting thread to observe it.
	FfpCompileThreadArgs *args = *(FfpCompileThreadArgs **)argBlock;
	if (args == 0)
	{
		return -1;
	}
	args->m_result = compileFfpGeneratorProgramInline(args->m_generator, args->m_pipeline,
		*args->m_state, *args->m_key, args->m_reflection, args->m_vertex,
		args->m_fragment) ? 0 : -1;
	return args->m_result;
}

} // namespace
#endif // !SGXL_HOST_BUILD

bool compileFfpGeneratorProgram(void *generator, ShaderPipeline *pipeline,
	const FfpState &state, const FfpProgramKey &key, ProgramReflection *outReflection,
	CompiledProgram *outVertex, CompiledProgram *outFragment)
{
#if !defined(SGXL_HOST_BUILD)
	FfpCompileThreadArgs *args = (FfpCompileThreadArgs *)malloc(sizeof(*args));
	if (args == 0)
	{
		return compileFfpGeneratorProgramInline(generator, pipeline, state, key,
			outReflection, outVertex, outFragment);
	}
	memset(args, 0, sizeof(*args));
	args->m_generator = generator;
	args->m_pipeline = pipeline;
	args->m_state = &state;
	args->m_key = &key;
	args->m_reflection = outReflection;
	args->m_vertex = outVertex;
	args->m_fragment = outFragment;
	args->m_result = -1;
	const SceUID threadId = sceKernelCreateThread("sgxl_ffp_compile",
		&ffpCompileThreadEntry, SCE_KERNEL_DEFAULT_PRIORITY_USER, 1024u * 1024u, 0,
		SCE_KERNEL_CPU_MASK_USER_ALL, 0);
	bool ok = false;
	if (threadId >= 0)
	{
		FfpCompileThreadArgs *threadArg = args; // block copy carries this pointer value
		if (sceKernelStartThread(threadId, sizeof(threadArg), &threadArg) >= 0)
		{
			int32_t exitStatus = -1;
			sceKernelWaitThreadEnd(threadId, &exitStatus, 0);
		}
		sceKernelDeleteThread(threadId);
		ok = args->m_result == 0;
	}
	free(args);
	if (ok)
	{
		return true;
	}
#endif
	return compileFfpGeneratorProgramInline(generator, pipeline, state, key, outReflection,
		outVertex, outFragment);
}

} // namespace sgxl
