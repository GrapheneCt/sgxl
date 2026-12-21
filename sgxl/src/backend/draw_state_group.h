// draw_state_group.h - state-change test shared by the backend's program-group and app-group
// draw partitioners.
//
// A one-shot ("multi-state") frame kick builds ONE ProgramLayer bundle per state group and
// takes the group's MTE/ISP state from its first draw (blend/variant, scissor, viewport, depth,
// stencil). Draws with differing state snapshots therefore must not share a state group, or
// later draws silently inherit the first draw's state. This helper is the single source of
// truth for the per-draw state-array comparison; it is host-testable (no SDK/GPU types).
#ifndef SGXL_BACKEND_DRAW_STATE_GROUP_H
#define SGXL_BACKEND_DRAW_STATE_GROUP_H

#include <stdint.h>
#include <string.h>

namespace sgxl {
namespace backend {

// Returns true when any per-draw state snapshot differs between the two draws:
//   blendState[8]   - GL blend enable/equations/factors/colour mask
//   viewportState[5]- GL viewport (valid, x, y, w, h)
//   scissorState[5] - GL scissor (enabled, x, y, w, h)
//   depthState[5]   - GL depth test/write/func/range
//   stencilState[16]- GL stencil test (front/back)
//   polygonOffsetState[3] - GL_POLYGON_OFFSET_FILL enable, factor bits, units bits; the group's
//                           MTE ISP bias word (word B) is derived from this.
//   queryState[2]   - occlusion-query visibility state at draw time: [0] = SGX visibility
//                     counter index (0xFFFFFFFF = none), [1] = visibility op bits. The
//                     group's MTE ISP words carry one visibility index/op, so draws with
//                     different query state must start a new group. Optional (nullptr)
//                     keeps existing call sites/tests source-compatible.
inline bool drawStateSnapshotsDiffer(const uint32_t blendA[8], const uint32_t blendB[8],
	const uint32_t viewportA[5], const uint32_t viewportB[5],
	const uint32_t scissorA[5], const uint32_t scissorB[5],
	const uint32_t depthA[5], const uint32_t depthB[5],
	const uint32_t stencilA[16], const uint32_t stencilB[16],
	const uint32_t polygonOffsetA[3], const uint32_t polygonOffsetB[3],
	const uint32_t *queryStateA = 0, const uint32_t *queryStateB = 0)
{
	return memcmp(blendA, blendB, sizeof(uint32_t) * 8u) != 0 ||
		memcmp(viewportA, viewportB, sizeof(uint32_t) * 5u) != 0 ||
		memcmp(scissorA, scissorB, sizeof(uint32_t) * 5u) != 0 ||
		memcmp(depthA, depthB, sizeof(uint32_t) * 5u) != 0 ||
		memcmp(stencilA, stencilB, sizeof(uint32_t) * 16u) != 0 ||
		memcmp(polygonOffsetA, polygonOffsetB, sizeof(uint32_t) * 3u) != 0 ||
		(queryStateA != 0 && queryStateB != 0 &&
			memcmp(queryStateA, queryStateB, sizeof(uint32_t) * 2u) != 0);
}

} // namespace backend
} // namespace sgxl

#endif // SGXL_BACKEND_DRAW_STATE_GROUP_H
