#ifndef SGXL_CORE_QUERY_STATE_H
#define SGXL_CORE_QUERY_STATE_H

#include <stdint.h>

#include "sgxl/enums.h"

// Occlusion / asynchronous query helpers shared by the GL front end, the bundle provider,
// the ProgramLayer and the backend visibility-test code. Pure constants and inline helpers
// so host tests can exercise the encodings without the Vita SDK.
//
// Hardware route (the same mechanism GXM and VitaGL use): SGX543 "visibility test in
// memory". The MTE ISP front/back control words select one visibility counter index and an
// operation for every draw of a state group; the hardware then increments (or sets) that
// counter for fragments that pass the ISP depth test, writing one 32-bit counter per pixel
// core into a GPU-visible buffer. The buffer's per-core stride is
// SGX_KICKTA_COMMON::ui32VisTestCount dwords and the Vita's SGX543 has four pixel cores, so
// the CPU sums the four per-core values. GXM/VitaGL lay the buffer out as four per-core
// regions of MAX_QUERIES_NUM=128 counters each; this implementation keeps that exact layout.
//
// Kick contract (see backend/streams/kick_builder.cpp and driver.cpp): a kick that carries
// visibility draws must set SGX_KICKTA_FLAGS_GETVISRESULTS | SGX_KICKTA_FLAGS_DISABLE_ACCUMVISRESULTS
// (GXM's fragment-kick flags 0x20|0x40), program sVisTestResultMem/ui32VisTestCount, and
// set SGX_KICKTA_FLAGS_POST_RENDER_SLC_FLUSH (0x04000000) so the HSR visibility writes are
// flushed to memory before the 3D completion token is signalled (the firmware only runs its
// SLC flush before UpdateRenderStatusValues when that kick flag is present).

namespace sgxl
{
namespace query
{

// ---------------------------------------------------------------------------
// GL query targets (GLES3 values + VitaGL's GL_SAMPLES_PASSED)
// ---------------------------------------------------------------------------
const uint32_t kTargetSamplesPassed = GL_SAMPLES_PASSED;
const uint32_t kTargetAnySamplesPassed = GL_ANY_SAMPLES_PASSED;
const uint32_t kTargetAnySamplesPassedConservative = GL_ANY_SAMPLES_PASSED_CONSERVATIVE;
const uint32_t kTargetTimeElapsed = GL_TIME_ELAPSED;
const uint32_t kTargetPrimitivesGenerated = GL_PRIMITIVES_GENERATED;
const uint32_t kTargetTransformFeedbackPrimitivesWritten = GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN;

// GL pnames used by glGetQueryObject*.
const uint32_t kPnameQueryResult = GL_QUERY_RESULT;
const uint32_t kPnameQueryResultAvailable = GL_QUERY_RESULT_AVAILABLE;
const uint32_t kPnameQueryTarget = GL_QUERY_TARGET;
const uint32_t kPnameQueryResultNoWait = GL_QUERY_RESULT_NO_WAIT;
const uint32_t kPnameQueryCounterBits = GL_QUERY_COUNTER_BITS;
const uint32_t kPnameCurrentQuery = GL_CURRENT_QUERY;

enum QueryTargetClass
{
	kTargetClassInvalid = 0,
	kTargetClassSamples,
	kTargetClassAny,
	kTargetClassTimeElapsed,
	kTargetClassPrimitivesGenerated,
	kTargetClassTransformFeedbackPrimitives
};

inline QueryTargetClass classifyTarget(uint32_t target)
{
	switch (target)
	{
		case kTargetSamplesPassed: return kTargetClassSamples;
		case kTargetAnySamplesPassed:
		case kTargetAnySamplesPassedConservative: return kTargetClassAny;
		case kTargetTimeElapsed: return kTargetClassTimeElapsed;
		case kTargetPrimitivesGenerated: return kTargetClassPrimitivesGenerated;
		case kTargetTransformFeedbackPrimitivesWritten:
			return kTargetClassTransformFeedbackPrimitives;
		default: return kTargetClassInvalid;
	}
}

inline bool isOcclusionTargetClass(QueryTargetClass targetClass)
{
	return targetClass == kTargetClassSamples || targetClass == kTargetClassAny;
}

inline bool isOcclusionTarget(uint32_t target)
{
	return isOcclusionTargetClass(classifyTarget(target));
}

// Active-query slots: one per GL target, with GL_ANY_SAMPLES_PASSED and
// GL_ANY_SAMPLES_PASSED_CONSERVATIVE aliased to the same slot (GLES3 specifies they are the
// same target for the BeginQuery "already active" error).
enum QueryTargetSlot
{
	kSlotSamplesPassed = 0,
	kSlotAnySamplesPassed = 1,
	kSlotTimeElapsed = 2,
	kSlotPrimitivesGenerated = 3,
	kSlotTransformFeedbackPrimitives = 4,
	kSlotCount = 5
};

inline int32_t targetSlot(uint32_t target)
{
	switch (classifyTarget(target))
	{
		case kTargetClassSamples: return kSlotSamplesPassed;
		case kTargetClassAny: return kSlotAnySamplesPassed;
		case kTargetClassTimeElapsed: return kSlotTimeElapsed;
		case kTargetClassPrimitivesGenerated: return kSlotPrimitivesGenerated;
		case kTargetClassTransformFeedbackPrimitives:
			return kSlotTransformFeedbackPrimitives;
		default: return -1;
	}
}

// Query object type compatibility. Occlusion query objects are shared between
// GL_SAMPLES_PASSED and the ANY_SAMPLES_PASSED alias family for VitaGL compatibility: the
// official occlusion_queries sample switches the mode on the same query ids. Other target
// classes are immutable per query object (GL_INVALID_OPERATION on mismatch).
inline bool targetClassesCompatible(QueryTargetClass previous, QueryTargetClass next)
{
	if (previous == kTargetClassInvalid)
	{
		return true;
	}
	if (isOcclusionTargetClass(previous) && isOcclusionTargetClass(next))
	{
		return true;
	}
	return previous == next;
}

// ---------------------------------------------------------------------------
// SGX visibility-test words (GXM encodings; ref/vita_re gxm_internal.h)
// ---------------------------------------------------------------------------
// ISP control word A: GXM_ISP_VISIBILITY_INDEX_HIGH = 0x3000 (bits 13:12),
// GXM_ISP_VISIBILITY_ENABLE = 0x4000 (bit 14), GXM_ISP_VISIBILITY_OP = 0x40000 (bit 18).
// ISP control word B (bias): GXM_BIAS_VISIBILITY_INDEX = 0x0FFF (bits 11:0).
// GXM_ISP_VISIBILITY_OP: INCREMENT = 0 (count), SET = 0x40000 (boolean).
const uint32_t kVisibilityIndexLowMask = 0x00000FFFu;
const uint32_t kVisibilityIndexHighMask = 0x00003000u;
const uint32_t kVisibilityEnableBit = 0x00004000u;
const uint32_t kVisibilityOpBit = 0x00040000u;
const uint32_t kVisibilityOpIncrement = 0x00000000u;
const uint32_t kVisibilityOpSet = 0x00040000u;

// GXM's sceGxmSetFront/BackVisibilityTestIndex writes index&0xFFF into the bias word and
// index&0x3000 into the ISP word; the count of counters per core (visibilityStride>>2)
// bounds the index. Per-query counters use 1..127; index 0 is the shared counter used while
// GL_SAMPLES_PASSED and GL_ANY_SAMPLES_PASSED are active at the same time.
const uint32_t kVisibilityCoreCount = 4u;
const uint32_t kVisibilityStrideWords = 128u;
const uint32_t kSharedCounterIndex = 0u;
const uint32_t kMaxOwnCounterIndex = kVisibilityStrideWords - 1u;
const uint32_t kVisibilityBufferBytes =
	kVisibilityCoreCount * kVisibilityStrideWords * 4u;
const uint32_t kNoCounterIndex = 0xFFFFFFFFu;

inline uint32_t occlusionOpBits(uint32_t target)
{
	// GL_SAMPLES_PASSED needs the count; ANY_SAMPLES_PASSED(_CONSERVATIVE) is a boolean and
	// GXM/VitaGL use the SET op for it. (A SET counter is 0/1 per core; the bool conversion
	// still treats any non-zero sum as true.)
	return target == kTargetSamplesPassed ? kVisibilityOpIncrement : kVisibilityOpSet;
}

inline uint32_t applyTargetSemantics(uint32_t target, uint32_t rawCount)
{
	if (target == kTargetAnySamplesPassed || target == kTargetAnySamplesPassedConservative)
	{
		return rawCount != 0u ? 1u : 0u;
	}
	return rawCount;
}

inline uint32_t visibilityIspBits(uint32_t index, uint32_t opBits)
{
	return kVisibilityEnableBit | (index & kVisibilityIndexHighMask) |
		(opBits & kVisibilityOpBit);
}

inline uint32_t visibilityBiasWord(uint32_t biasWord, uint32_t index)
{
	// Preserve the polygon-offset DBIASUNITS/DBIASFACTOR bits (>= bit 16) and the
	// VISTEST_IN_MEMORY user pass-spawn bits; only the low 12 index bits are replaced.
	return (biasWord & ~kVisibilityIndexLowMask) | (index & kVisibilityIndexLowMask);
}

inline uint32_t sumCoreCounters(const uint32_t *buffer, uint32_t strideWords, uint32_t index)
{
	if (buffer == 0 || index >= strideWords)
	{
		return 0u;
	}
	uint32_t total = 0u;
	for (uint32_t core = 0; core < kVisibilityCoreCount; core++)
	{
		total += buffer[core * strideWords + index];
	}
	return total;
}

// Number of primitives a GL draw generates (no geometry/tessellation shaders in sgxl's
// GLES2/GL1 path): used only by GL_PRIMITIVES_GENERATED, which is a CPU-side count.
inline uint32_t primitiveCount(uint32_t mode, uint32_t count, uint32_t instances)
{
	if (instances == 0u)
	{
		instances = 1u;
	}
	uint32_t perInstance = 0u;
	switch (mode)
	{
		case GL_TRIANGLES: perInstance = count / 3u; break;
		case GL_TRIANGLE_STRIP:
		case GL_TRIANGLE_FAN: perInstance = count >= 3u ? count - 2u : 0u; break;
		case GL_LINES: perInstance = count / 2u; break;
		case GL_LINE_STRIP: perInstance = count >= 2u ? count - 1u : 0u; break;
		case GL_LINE_LOOP: perInstance = count >= 2u ? count : 0u; break;
		case GL_POINTS: perInstance = count; break;
		default: perInstance = 0u; break;
	}
	return perInstance * instances;
}

} // namespace query
} // namespace sgxl

#endif // SGXL_CORE_QUERY_STATE_H
