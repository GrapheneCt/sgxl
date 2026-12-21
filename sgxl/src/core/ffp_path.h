#ifndef SGXL_CORE_FFP_PATH_H
#define SGXL_CORE_FFP_PATH_H

#include "backend/backend_api.h"
#include "core/ffp_types.h"
#include "core/objects.h"
#include "utils/common_types.h"

// GL1 fixed-function render path (host-testable core).
//
// The GL front end (src/core/context_draw.cpp) collects GL1 state/geometry; this module
// caches the FFP program per VitaGL-compatible mask, creates the backend program once per
// variant, and prepares the per-draw synthesized client-array attributes that
// IBackend::draw() consumes. The actual Cg generation/compilation lives behind the
// ffp_generator_bridge callbacks the context supplies (see ffp_generator_bridge.h), so
// this whole path can be exercised on a PC with fake callbacks and a fake
// IBackend (tests/host/frontend_ffp_test.cpp). No GPU submission happens here.

namespace sgxl {

// Computes the stable FFP program key for a state (generator buildMask()).
typedef bool (*FfpMaskFn)(void *userData, const FfpState &state, FfpProgramKey *outKey);
// Generates + compiles the VS/FS Cg pair for `state` and reflects it. The returned
// programs are owned by the cache until release through m_releaseCompiled.
typedef bool (*FfpCompileFn)(void *userData, const FfpState &state,
	const FfpProgramKey &key, ProgramReflection *outReflection,
	CompiledProgram *outVertex, CompiledProgram *outFragment);
typedef void (*FfpReleaseCompiledFn)(void *userData, CompiledProgram &program);

// One cached FFP program variant (one per distinct FfpProgramKey).
struct FfpProgramEntry
{
	FfpProgramKey m_key;
	FfpState m_state; // state used to build the variant (textures decide the uniforms)
	ProgramReflection m_reflection;
	CompiledProgram m_vertex;
	CompiledProgram m_fragment;
	uint8_t *m_uniformData;
	uint32_t m_uniformDataSize;
	Handle m_backendProgram;
	uint32_t m_valid;
};

struct FfpProgramCacheConfig
{
	IBackend *m_backend;
	FfpMaskFn m_mask;
	FfpCompileFn m_compile;
	FfpReleaseCompiledFn m_releaseCompiled;
	void *m_userData;
	FfpAllocFn m_allocate;
	FfpFreeFn m_free;
	void *m_allocatorUserData;
	uint32_t m_capacity;
};

class FfpProgramCache
{
public:

	FfpProgramCache();
	~FfpProgramCache();

	bool initialize(const FfpProgramCacheConfig &config);
	void shutdown();

	// Returns the program for `state`, compiling + creating it on first use and reusing
	// it for every later draw with the same key. Returns 0 when the compile fails (the
	// caller falls back to IBackend::drawFfp()).
	FfpProgramEntry *acquire(const FfpState &state);

	uint32_t getProgramCount() const;
	uint32_t getBuildCount() const;
	bool isInitialized() const;

private:

	FfpProgramEntry *findByKey(const FfpProgramKey &key) const;
	void releaseEntry(FfpProgramEntry *entry);
	void releaseAll();

	FfpProgramCacheConfig m_config;
	FfpProgramEntry *m_entries;
	uint32_t m_count;
	uint32_t m_capacity;
	uint32_t m_buildCount;
	uint32_t m_initialized;
};

// GL1 lighting stage 2: material attribute streams. All lighting streams share ONE common
// stride because the backend stages a single interleaved client span per draw.
struct FfpLightingStreams
{
	const void *m_ambient;   // Pcolor when lighting (material ambient)
	const void *m_diffuse;   // Qdiff
	const void *m_specular;  // Rspec
	const void *m_emission;  // Semission
	uint32_t m_stride;
};

// Per-draw CPU vertex streams for the synthesized FFP vertex array (GL1 client arrays or
// the immediate-mode buffer). Pointers are valid only during the draw call.
struct FfpVertexStream
{
	const void *m_position;
	uint32_t m_positionStride;
	uint32_t m_positionSize;
	uint32_t m_positionType;
	const void *m_color;
	uint32_t m_colorStride;
	uint32_t m_colorSize;
	uint32_t m_colorType;
	// GL1 texture coordinate streams (Otexcoord0 / Utexcoord1 in the FFP templates).
	const void *m_texCoord[3];
	uint32_t m_texCoordStride[3];
	uint32_t m_texCoordSize[3];
	uint32_t m_texCoordType[3];
	// GL1 lighting: per-vertex normals (Tnormals) plus the material attribute streams.
	// All lighting streams must share ONE common stride (the backend stages a single
	// interleaved client span), so the draw paths build an interleaved lighting vertex
	// buffer and point every stream into it.
	const void *m_normal;
	uint32_t m_normalStride;
	uint32_t m_normalSize;
	uint32_t m_normalType;
	const FfpLightingStreams *m_lighting;
};

// Builds IBackend::VertexAttributeDesc entries by matching the FFP program's reflected
// attribute names (Nposition/Pcolor/Otexcoord0..., the VitaGL FFP template names) to the
// supplied streams. Returns the number of attributes written.
uint32_t buildFfpAttributes(const ProgramReflection &reflection,
	const FfpVertexStream &stream, VertexAttributeDesc *attributes, uint32_t capacity);

// Full-screen colour clear through the same FFP flat-colour program used for GL1
// draws: three NDC vertices covering the viewport with all colours = the GL clear
// colour. VitaGL clears with the background object; the ProgramLayer clear bundle cannot
// carry a colour, so the GL-correct colour clear is a full-screen triangle draw.
struct FfpClearVertex
{
	float m_position[4];
	float m_color[4];
};

// Fills three vertices covering NDC [-1,1] (positions (-1,-1), (3,-1), (-1,3), w=1),
// each carrying `color`. Returns the vertex count written (3) or 0 on invalid args.
uint32_t buildFfpClearVertices(const float color[4], float depthNdc,
	FfpClearVertex *vertices, uint32_t capacity);

// Saved GL state for the clear draw: the clear disables cull/depth-test/depth-write/
// blend/scissor for one draw and then restores the user's exact state (dirty blocks are
// re-marked so the backend receives the restored state on the next draw).
struct FfpSavedDrawState
{
	StateCache m_state;
	uint32_t m_valid;
};

void applyFfpClearState(StateCache *state, FfpSavedDrawState *saved);
void restoreFfpState(StateCache *state, const FfpSavedDrawState &saved);

// Writes `valueCount` floats into the named uniform slot of the CPU default uniform
// buffer shadow. Matrices are stored as vec4 arrays by the GXP reflector, so a 16-float
// matrix value fills a VEC4[4] slot naturally. Returns false when the uniform is absent
// (optimized away by the compiler) or the slot does not fit.
bool writeFfpUniformFloats(const ProgramReflection &reflection, uint8_t *uniformData,
	uint32_t uniformDataSize, const char *name, const float *values,
	uint32_t valueCount);

} // namespace sgxl

#endif // SGXL_CORE_FFP_PATH_H
