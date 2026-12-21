#ifndef SGXL_BACKEND_HW_BITS_H
#define SGXL_BACKEND_HW_BITS_H

// Raw SGX/ISP hardware encodings used by the backend that have no counterpart in the
// official GXM API headers (those go through backend/gxm_constants.h) and are not part of
// the verbatim DDK header port (hw_port/). Every constant below is documented with the
// field it encodes, per the project constants policy (docs/project/CONSTANTS_POLICY.md).

// ---- MTE control bits (SGX543 word layout; DDK: EURASIA_MTE_DRAWCLIPPEDEDGES) ----
#define SGXL_MTE_DRAWCLIPPEDEDGES 0x00080000u /* word bit19: DRAWCLIPPEDEDGES */

// ---- MTE/ISP region clip (2-word region clip encoding; word0 carries the header bit) ----
#define SGXL_ISP_REGION_CLIP_HEADER_BIT 0x80000000u /* bit31: word0 is the region-clip header */
#define SGXL_ISP_REGION_CLIP_TILE_MAX_MASK 0x000000FFu /* [7:0] max tile index */
#define SGXL_ISP_REGION_CLIP_TILE_MIN_SHIFT 16u
#define SGXL_ISP_REGION_CLIP_TILE_MIN_MASK 0x00FF0000u /* [23:16] min tile index */

// ---- Colour surface (PBE) format word ----
#define SGXL_ISP_PBE_WRITE_ENABLE 0x00010000u /* PBE memory-write enable in the PBE format word */
// PBE colour-surface format word for the TGABGR8 / ABGR8 layout.
#define SGXL_PBE_FORMAT_ABGR8 0x02000000u

// ---- Background TAG texture descriptor (linear A8B8G8R8 / U8U8U8U8 ABGR sampler) ----
#define SGXL_TEX_FORMAT_U8U8U8U8_ABGR 0x0C000000u /* SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8 */
#define SGXL_TEX_FORMAT_HI_MASK 0x1F000000u
#define SGXL_TEX_FORMAT_LO_MASK 0x00007000u
#define SGXL_TEX_ADDRESS_MASK 0xFFFFFFFCu
#define SGXL_TEX_CONTROL_LINEAR 0x60000000u /* linear addressing mode field */
#define SGXL_TEX_CONTROL_DIMENSIONS_BIT 0x80000000u /* dimension/type field high bit */
#define SGXL_TEX_CONTROL0_ABGR8888 0x03E00090u /* (0x1F << 21) | (2 << 6) | (2 << 3) */ /* word0 for an A8B8G8R8 TAG texture */

// Invalid/null resource handle used by the backend record layer.
#define SGXL_INVALID_HANDLE 0xFFFFFFFFu

// ---- Default MTE/ISP/VDM state values (gxm context_init.c defaults; used for the one-shot
//      frame kick and the hybrid background/foreground state blocks) ----
#define SGXL_ISP_BG_OBJ_DEFAULT 0x00000300u          /* mask + bg-tag enable */
#define SGXL_ISP_PERPENDICULAR_DEFAULT 0x1E3CE508u   /* gxm context_init.c:158-164 default */
#define SGXL_ISP_DBIAS_DEFAULT 0x000000E9u
#define SGXL_ISP_BG_OBJ_DEPTH_DEFAULT 0x3F800000u    /* 1.0f in IEEE-754 bits */
#define SGXL_ISP_IPF_MISC_DEFAULT 0x000F0000u
#define SGXL_MTE_CONTROL_DEFAULT 0x000000A2u         /* nearClipMode 0x80 | 0x22 (context_init.c) */

// ---- VDM control-stream command forms (DDK 1.7.17; the verbatim hw_port headers only expose the
//      field layouts, so the command encodings are named here) ----
#define SGXL_VDM_STATE_VERTEX_TYPE 0x0000E100u       /* vertex-program state word pair type */
#define SGXL_VDM_STATE_FRAGMENT_TYPE 0x02022200u     /* fragment-program state word pair type */
#define SGXL_VDM_FENCE_ADDR_FORM 0x60000000u         /* fence word0: form | (address >> 4) */
#define SGXL_VDM_FENCE_DATA_FORM 0x02022201u         /* fence word1 low type bits */
#define SGXL_VDM_FENCE_DATA_WORDS_MASK 0xF8000000u   /* fence word1: ((dataBytes >> 4) << 27) */
#define SGXL_VDM_TERMINATE 0xC0000000u               /* VDM terminate command */
#define SGXL_VDM_LINK_FORM 0x40000000u               /* link command form | (address >> 2) */

#endif /* SGXL_BACKEND_HW_BITS_H */
