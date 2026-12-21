#ifndef SGXL_SHADERS_FRAME_KICK_BUNDLE_ADAPTER_H
#define SGXL_SHADERS_FRAME_KICK_BUNDLE_ADAPTER_H

#include "backend/kick_submission.h"
#include "backend/streams/background.h"
#include "shaders/frame_kick_bundle.h"

// sgxl ProgramLayer -> production backend adapter (no glue code needed by the caller).
//
// Maps a FrameKickBundle (ProgramLayer::buildFrameKickBundle) onto the production
// submission contract of Driver::submit (backend/kick_submission.h) and the hardware
// background object bundle (backend/streams/background.h).
//
// This header is compiled only where the backend contract is available; it is not part
// of the host-tested emit layer (the host build includes frame_kick_bundle.h directly).
//
// Field mapping (frame bundle -> production contract):
//
//   kick::StateJobInput
//     m_pdsProgramDeviceAddress  <- bundle.m_vertexStateJob.m_pdsDeviceAddress
//     m_pdsProgramDataSize       <- bundle.m_vertexStateJob.m_pdsDataSizeBytes (0x20)
//     m_stateWordCount           <- bundle.m_mteStateWordCount
//     m_stateWords               <- bundle.m_mteStateWords (driver copies them into
//                                   Driver::getMteStateData(); the PDS program word 0 was
//                                   built with that block's device address supplied in
//                                   FrameKickBundleDesc::m_mteStateDataDeviceAddress)
//     m_usePipe                  <- bundle.m_vertexStateJob.m_usePipe (1)
//     m_partitions               <- bundle.m_vertexStateJob.m_partitions (1)
//
//   kick::PrimitiveInput (one per draw object; caller supplies the index buffer)
//     m_vertexPdsProgramDeviceAddress <- bundle.m_vertexVariant.m_pdsProgramAddress
//     m_vertexPdsProgramDataSize      <- bundle.m_vertexVariant.m_pdsDataSizeBytes
//     m_vertexShaderPasInBytes        <- bundle.m_vertexVariant.m_attributePayloadBytes
//     m_indexDataDeviceAddress / m_indexCount / m_indexSize16Bit <- caller (draw path)
//
//   terminate job (when the kick ends the scene):
//     m_terminate                     <- 1
//     m_terminatePdsProgramDeviceAddress <- bundle.m_terminateJob.m_placeholder
//     m_terminatePdsProgramDataSize      <- bundle.m_terminateJob.m_dataSizeBytes
//
//   kick fields (ProgramLayer owned):
//     m_edmPixelPdsAddress   <- bundle.m_edmPixelPdsAddress
//     m_edmPixelPdsDataSize  <- bundle.m_edmPixelPdsDataSize (3)
//     m_edmPixelPdsInfo      <- bundle.m_edmPixelPdsInfo (0x4000)
//     m_specObject[3]        <- bundle.m_specObject[3]
//     m_backgroundPdsState[3]<- bundle.m_specObject[3] (same hardware words, kept for the
//                               contract's two names)
//     m_specObjectFromBackgroundBuilder <- bundle.m_hasBackground
//     m_backgroundBundle     <- &background object bundle filled by
//                               fillBackgroundObjectBundle(bundle, ...)
//
//   uniform patch table (draw path):
//     bundle.m_uniformLayout    - constant/texture block refs, DMA entries
//     bundle.m_uniformDmaBlock  - per-draw DMA block words; word 0 carries the default
//                                 uniform buffer DEVICE address and must be patched from
//                                 the current uniform state before submission. The
//                                 annotation table records it as kKickWordUniformAddress.
//
// Address rules: USSE code-refs (bank|instr<<4) are not device VAs; every device-address
// word in the bundle is annotated with (block, offset) so the backend rebases/validates
// against Driver's AddressMap before submit. Block device bases come from the heaps the
// backend configured in ProgramLayerConfig (m_vertexUsseBase, m_fragmentUsseBase,
// m_vertexPdsBase, m_fragmentPdsBase); the bundle placeholders already use them.

namespace sgxl {
namespace adapter {

inline void fillStateJob(const FrameKickBundle &bundle, kick::StateJobInput *out)
{
	if (out == 0)
	{
		return;
	}
	out->m_pdsProgramDeviceAddress = bundle.m_vertexStateJob.m_pdsDeviceAddress;
	out->m_pdsProgramDataSize = bundle.m_vertexStateJob.m_pdsDataSizeBytes;
	out->m_stateWordCount = bundle.m_mteStateWordCount;
	out->m_stateWords = bundle.m_mteStateWords;
	out->m_usePipe = bundle.m_vertexStateJob.m_usePipe;
	out->m_partitions = bundle.m_vertexStateJob.m_partitions;
}

inline void fillPrimitive(const FrameKickBundle &bundle, GpuAddress indexDataDeviceAddress,
	uint32_t indexCount, uint32_t indexSize16Bit, kick::PrimitiveInput *out)
{
	if (out == 0)
	{
		return;
	}
	out->m_indexDataDeviceAddress = indexDataDeviceAddress;
	out->m_indexCount = indexCount;
	out->m_indexSize16Bit = indexSize16Bit;
	out->m_vertexPdsProgramDeviceAddress = bundle.m_vertexVariant.m_pdsProgramAddress;
	out->m_vertexPdsProgramDataSize = bundle.m_vertexVariant.m_pdsDataSizeBytes;
	out->m_vertexShaderPasInBytes = bundle.m_vertexVariant.m_attributePayloadBytes;
}

// --- per-draw patch recipe (uniform DMA block + vertex stream addresses) -------------
//
// Uniform DMA block (secondary-PDS mechanism, all values host-asserted):
//   size      : m_uniformDmaTotalSizeBytes = 0x2C (data segment 0x20); word count
//               m_uniformDmaWordCount = 11.
//   alignment : m_uniformDmaBlockAlignment = 16 (PDS base alignment field).
//   copy      : words 0..10 verbatim; PATCH word m_uniformDmaPatchedWord = 0 with the
//               default uniform buffer DEVICE address (only address-bearing word; words
//               4/5 are the secondary USSE code-ref and its task control).
//   placement : stage at a 16-byte aligned offset of a GPU-visible block; the block's
//               DEVICE address is what the vertex state object binds (`DATASIZE` =
//               m_uniformDmaTotalSizeBytes >> 4 = 2, USEATTRIBUTESIZE = (state words+3)>>2).
//
// Vertex PDS (per draw):
//   size      : m_vertexPdsTotalSizeBytes (data segment m_vertexPdsDataSizeBytes);
//               align 16; copy m_vertexPdsWordCount words verbatim.
//   patches   : for each m_vertexStreamPatches[i]:
//                 pdsDataWords[m_dataWord] = streamDevAddr[m_streamIndex] + m_byteOffset
//               (16-bit and 32-bit index attributes follow the same rule; stream and
//               attribute offsets are 4-byte aligned; data-word indices are relative to
//               the PDS program device address).
//   sizes     : m_vertexAttributePayloadBytes -> kick::PrimitiveInput.m_vertexShaderPasInBytes;
//               index count = primitiveIndexCount(triangleCount) = 3 * triangles
//               (U16/U32 chosen by the caller in m_indexSize16Bit).
//
// The helpers below are the single implementation of this recipe (used by the host test):
inline bool stageUniformDmaBlock(const FrameKickBundle &bundle, uint32_t *dstWords,
	uint32_t dstWordCapacity, GpuAddress defaultUniformBufferDeviceAddress,
	uint32_t *outWordCount)
{
	return sgxl::stageUniformDmaBlock(bundle, dstWords, dstWordCapacity,
		defaultUniformBufferDeviceAddress, outWordCount);
}

inline bool stageVertexPdsForDraw(const FrameKickBundle &bundle, uint32_t *dstWords,
	uint32_t dstWordCapacity, const GpuAddress *vertexStreamDeviceAddresses,
	uint32_t streamAddressCount, uint32_t *outWordCount, uint32_t *outPatchedWordCount)
{
	return sgxl::stageVertexPdsForDraw(bundle, dstWords, dstWordCapacity,
		vertexStreamDeviceAddresses, streamAddressCount, outWordCount,
		outPatchedWordCount);
}

inline uint32_t primitiveIndexCount(uint32_t triangleCount)
{
	return sgxl::primitiveIndexCount(triangleCount);
}

inline void fillTerminate(const FrameKickBundle &bundle, uint32_t terminate,
	kick::Submission *submission)
{
	if (submission == 0)
	{
		return;
	}
	submission->m_terminate = terminate;
	submission->m_terminatePdsProgramDeviceAddress = terminate != 0u
		? bundle.m_terminateJob.m_placeholder : 0u;
	submission->m_terminatePdsProgramDataSize = terminate != 0u
		? bundle.m_terminateJob.m_dataSizeBytes : 0u;
}

inline void fillKickFields(const FrameKickBundle &bundle, kick::Submission *submission)
{
	if (submission == 0)
	{
		return;
	}
	submission->m_edmPixelPdsAddress = bundle.m_edmPixelPdsAddress;
	submission->m_edmPixelPdsDataSize = bundle.m_edmPixelPdsDataSize;
	submission->m_edmPixelPdsInfo = bundle.m_edmPixelPdsInfo;
	for (uint32_t i = 0; i < 3u; i++)
	{
		submission->m_specObject[i] = bundle.m_specObject[i];
		submission->m_backgroundPdsState[i] = bundle.m_specObject[i];
	}
	submission->m_specObjectFromBackgroundBuilder = bundle.m_hasBackground;
	submission->m_colourEnabled = 1u;
	submission->m_zOnlyRender = 0u;
}

// Builds the streams::BackgroundObjectBundle view of the frame bundle. The generated
// blocks are already inside the ProgramLayer heaps; this only publishes them to the
// KickBuilder-facing struct (no copies of the word tables, which live in the bundle).
inline bool fillBackgroundObjectBundle(const FrameKickBundle &bundle,
	streams::BackgroundObjectBundle *out)
{
	if (out == 0 || bundle.m_hasBackground == 0u)
	{
		return false;
	}
	*out = streams::BackgroundObjectBundle();
	out->m_valid = 1u;
	out->m_colorEnabled = 1u;
	if ((bundle.m_fixMask & 0x40u) != 0u)
	{
		out->m_bgWidth = bundle.m_backgroundWidth;
		out->m_bgHeight = bundle.m_backgroundHeight;
	}
	else
	{
		// Mask bit 0x40 off: zero background dimensions, so the TA generates no
		// background primitives (no background fill; the kick does not fault).
		out->m_bgWidth = 0u;
		out->m_bgHeight = 0u;
	}
	for (uint32_t i = 0; i < 3u; i++)
	{
		out->m_specObject[i] = bundle.m_specObject[i];
	}
	out->m_edmPixelPdsAddress = bundle.m_edmPixelPdsAddress;
	out->m_edmPixelPdsDataSize = bundle.m_edmPixelPdsDataSize;
	out->m_edmPixelPdsInfo = bundle.m_edmPixelPdsInfo;
	out->m_ispBGObjDepth = 0x3f800000u; // 1.0f background depth (recipe value)
	out->m_ispBGObj = 0x00000300u;
	out->m_ispSceneBGObj = 0x00000300u;
	out->m_zlsControl = 0u;
	out->m_surface.m_format = 0u;
	out->m_surface.m_control = 0u;
	out->m_surface.m_data = 0u;
	out->m_surface.m_stride = 0u;
	out->m_surface.m_reserved = 0u;
	out->m_surface.m_clipMin = 0u;
	out->m_surface.m_clipMax = 0u;
	return true;
}

} // namespace adapter
} // namespace sgxl

#endif // SGXL_SHADERS_FRAME_KICK_BUNDLE_ADAPTER_H
