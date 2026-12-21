#ifndef SGXL_CORE_DISPLAY_LIST_H
#define SGXL_CORE_DISPLAY_LIST_H

#include "utils/common_types.h"

// GL1 display lists: a small command-stream recorder.
//
// The API layer records a supported subset of GL calls while a list is being compiled
// (glNewList/glEndList) and glCallList replays the recorded commands through the Context
// methods. This is a plain POD command buffer; lists own malloc'ed storage, so compile time
// does not need a fixed per-list quota.
//
// Unsupported calls made while compiling simply execute normally and are not recorded
// (the GL behaviour for calls outside the recorded subset is application-visible state
// changes that a GL implementation may or may not capture; VitaGL/desktop GL record a wide
// set - this subset covers the FFP scene calls: immediate-mode primitives, current
// color/normal/texcoord, matrix stack, capabilities, texture binding/env, client arrays
// and draws, clear state).

namespace sgxl {

enum DisplayListOp : uint32_t
{
	kDisplayListOpBegin = 1,
	kDisplayListOpEnd,
	kDisplayListOpVertex2f,
	kDisplayListOpVertex3f,
	kDisplayListOpColor3f,
	kDisplayListOpColor4f,
	kDisplayListOpNormal3f,
	kDisplayListOpTexCoord2f,
	kDisplayListOpMultiTexCoord2f,
	kDisplayListOpMatrixMode,
	kDisplayListOpLoadIdentity,
	kDisplayListOpPushMatrix,
	kDisplayListOpPopMatrix,
	kDisplayListOpTranslatef,
	kDisplayListOpRotatef,
	kDisplayListOpScalef,
	kDisplayListOpEnable,
	kDisplayListOpDisable,
	kDisplayListOpBindTexture,
	kDisplayListOpTexEnvi,
	kDisplayListOpTexEnvf,
	kDisplayListOpTexEnvfv,
	kDisplayListOpTexEnvxv,
	kDisplayListOpShadeModel,
	kDisplayListOpDrawArrays,
	kDisplayListOpEnableClientState,
	kDisplayListOpClientVertexPointer,
	kDisplayListOpClientColorPointer,
	kDisplayListOpClientTexCoordPointer,
	kDisplayListOpClientNormalPointer,
	kDisplayListOpClearColor,
	kDisplayListOpClear,
	// Matrix stack and GL1 state/lighting/material calls.
	kDisplayListOpLoadMatrixf,
	kDisplayListOpMultMatrixf,
	kDisplayListOpOrthof,
	kDisplayListOpFrustumf,
	kDisplayListOpViewport,
	kDisplayListOpScissor,
	kDisplayListOpDepthMask,
	kDisplayListOpColorMask,
	kDisplayListOpDepthFunc,
	kDisplayListOpBlendFunc,
	kDisplayListOpBlendFuncSeparate,
	kDisplayListOpBlendEquation,
	kDisplayListOpBlendEquationSeparate,
	kDisplayListOpAlphaFunc,
	kDisplayListOpLineWidth,
	kDisplayListOpPointSize,
	kDisplayListOpPolygonMode,
	kDisplayListOpCullFace,
	kDisplayListOpFrontFace,
	kDisplayListOpClearDepth,
	kDisplayListOpClipPlane,
	kDisplayListOpLightfv,
	kDisplayListOpLightModelfv,
	kDisplayListOpMaterialfv,
	kDisplayListOpMaterialf,
	kDisplayListOpColorMaterial,
	kDisplayListOpFogf,
	kDisplayListOpFogfv,
	kDisplayListOpPushAttrib,
	kDisplayListOpPopAttrib,
	kDisplayListOpDrawElements,
	kDisplayListOpCallList,
	kDisplayListOpTexImage2D,
	kDisplayListOpTexSubImage2D,
	// GL2 program / uniform / buffer / vertex-array / framebuffer state (VitaGL exposes
	// display lists to GL2-style apps too).
	kDisplayListOpUseProgram,
	kDisplayListOpBindBuffer,
	kDisplayListOpEnableVertexAttribArray,
	kDisplayListOpDisableVertexAttribArray,
	kDisplayListOpVertexAttribPointer,
	kDisplayListOpUniform1i,
	kDisplayListOpUniform1f,
	kDisplayListOpUniform2f,
	kDisplayListOpUniform3f,
	kDisplayListOpUniform4f,
	kDisplayListOpBindFramebuffer,
	kDisplayListOpDrawElementsBuffer
};

// 16 words so a full 4x4 matrix can be recorded verbatim (GL copies matrices and
// light/material values into the list at compile time).
static const uint32_t kDisplayListMaxArgs = 16u;
static const uint32_t kMaxDisplayListNames = 512u;
// Sentinel returned by recordDisplayListData() when the data cannot be recorded.
static const uint32_t kInvalidDisplayListOffset = 0xFFFFFFFFu;

struct DisplayListCommand
{
	uint32_t m_op;
	uint32_t m_args[kDisplayListMaxArgs];
};

struct DisplayList
{
	uint32_t m_used;             // recorded commands
	uint32_t m_capacity;         // allocated commands
	uint32_t m_compileAndExecute;
	DisplayListCommand *m_commands;
	// Copied client data (e.g. glDrawElements index arrays captured at compile time).
	uint8_t *m_data;
	uint32_t m_dataUsed;
	uint32_t m_dataCapacity;
};

inline uint32_t displayListFloatBits(float value)
{
	union
	{
		float m_float;
		uint32_t m_bits;
	} converter;
	converter.m_float = value;
	return converter.m_bits;
}

inline float displayListFloat(uint32_t bits)
{
	union
	{
		float m_float;
		uint32_t m_bits;
	} converter;
	converter.m_bits = bits;
	return converter.m_float;
}

} // namespace sgxl

#endif // SGXL_CORE_DISPLAY_LIST_H
