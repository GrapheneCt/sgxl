#ifndef SGXL_BACKEND_STREAMS_BACKGROUND_H
#define SGXL_BACKEND_STREAMS_BACKGROUND_H

#include "backend/pds_templates.h"
#include <string.h>
#include "backend/streams/code_ref.h"
#include "utils/common_types.h"

// sgxl::streams::BackgroundObjectBuilder - hardware background object + pixel-event
// bundle for every colour-enabled kick.
//
// The SGX background object is mandatory: retail libgxm rebuilds it before every kick
// (gxmContextBuildBackground, ref/vita_re context_kick.c:41-77) and publishes the result
// into SGX_KICKTA:
//   aui32SpecObject[0..2]       PDS state words of the background object (filter + texture)
//   ui32BGObjWidth/Height       colour surface dimensions
//   ui32EDMPixelPDSAddr/DataSize/Info  pixel-event/EOT PDS program + data size + flags
//   ui32ISPBGObjDepth/BGObj/SceneBGObj  ISP background-object registers
// The builders ported here are: pixel_event.c (dout/nop/kick USSE fragments + EOT PDS
// program via firmware NIDs 53CACDAB/1A575DFD/86FC3202/E98914E4), background_object.c
// (background USSE program 0x40 B, texture program, filter program via A5E331FA/simple PDS)
// and pds_sce.c:66-78 (PDS state words). `surface.c:169-177` supplies the six EOT data
// words. The caller supplies the generated program/PDS blocks through
// BackgroundObjectParams.
//
// The background object carries no depth/stencil state: zlsControl = 0 and no depth/stencil
// surface.

namespace sgxl
{
namespace streams
{

// Colour-surface words consumed by the EOT (End-Of-Tile) USSE program generator
// (53CACDAB): the six retail address-load slots (pixel_event.c:27-33: format, data,
// stride, reserved, clipMin, clipMax) plus the surface control word.
struct ColorSurfaceWords
{
	uint32_t m_format;
	uint32_t m_control;
	uint32_t m_data;
	uint32_t m_stride;
	uint32_t m_reserved;
	uint32_t m_clipMin;
	uint32_t m_clipMax;
};

// Port of the A8B8G8R8 linear colour-surface word computation (surface.c:169-177).
// 'outputMode' is the PBE output-mode word supplied by the caller; 0 is the default
// half4/U8U8U8U8 path.
ColorSurfaceWords buildColorSurfaceWords(uint32_t width, uint32_t height,
	uint32_t stridePixels, GpuAddress dataAddress, uint32_t outputMode,
	uint32_t colorFormat = 0u, uint32_t scaleMode = 0u);

struct BackgroundObjectParams
{
	uint32_t m_width;              // 960
	uint32_t m_height;             // 544
	uint32_t m_stridePixels;       // 960
	GpuAddress m_colorDataAddress; // identity-mapped colour surface base
	uint32_t m_outputMode;         // colour-format output mode word (0 for A8B8G8R8)
	uint32_t m_outputRegisterSize; // 0 = half4
	uint32_t m_scaleMode;          // 0 = none
	uint32_t m_samples;            // 1 for the first clear
	GpuAddress m_backgroundBlockAddress; // USSE block holding the background program
	// Caller-provided generated blocks (retail gxm builds these with the firmware
	// generators; the backend binds the generator ops).
	CodeRef m_filterProgram;       // simple PDS program for the empty USSE program
	pds::CommandBlock m_filterBlock;
	CodeRef m_textureProgram;      // fragment PDS program sampling the background texture
	pds::CommandBlock m_textureBlock;
	uint32_t m_dmsWord;            // gxmDmsFragmentInfo() result
	CodeRef m_doutProgram;         // 53CACDAB EOT USSE program
	CodeRef m_nopProgram;          // 1A575DFD PTOFF USSE program
	CodeRef m_kickProgram;         // 86FC3202 EOR USSE program
	pds::CommandBlock m_pixelEventBlock; // E98914E4 pixel-event PDS program
};

// Ops for the firmware generators: dout/nop/kick USSE fragments and the pixel-event PDS
// program.
struct BackgroundObjectOps
{
	void *m_context;
	bool (*m_buildDout)(void *context, const uint32_t words[6], uint32_t control,
		void *out, uint32_t outCapacity, uint32_t *outEnd);
	bool (*m_buildNop)(void *context, void *out, uint32_t outCapacity, uint32_t *outEnd);
	bool (*m_buildKick)(void *context, void *out, uint32_t outCapacity, uint32_t *outEnd);
	bool (*m_buildPixelEvent)(void *context, const void *params, void *out,
		uint32_t outCapacity, uint32_t *outEnd);
};

struct BackgroundObjectBundle
{
	uint32_t m_valid;
	uint32_t m_colorEnabled;
	uint32_t m_specObject[3];
	uint32_t m_bgWidth;
	uint32_t m_bgHeight;
	GpuAddress m_edmPixelPdsAddress;
	uint32_t m_edmPixelPdsDataSize;
	uint32_t m_edmPixelPdsInfo;
	uint32_t m_ispBGObjDepth;
	uint32_t m_ispBGObj;
	uint32_t m_ispSceneBGObj;
	uint32_t m_zlsControl;
	ColorSurfaceWords m_surface;
	CodeRef m_backgroundUsseProgram;
	uint32_t m_backgroundUsseSize;
	uint32_t m_backgroundUsseWords[16]; // 0x40 B max, fixed literal
	pds::CommandBlock m_pixelEventBlock;
};

class BackgroundObjectBuilder
{
public:

	// Zero-initialized default state: isInitialized() false, build() fails safely and
	// terminate() is harmless before initialize().
	BackgroundObjectBuilder() : m_state(0u)
	{
		memset(&m_ops, 0, sizeof(m_ops));
	}

	bool initialize(const BackgroundObjectOps &ops);
	void terminate();
	bool isInitialized() const;

	// Builds the bundle. Fails (and leaves bundle invalid) when the mandatory pieces are
	// missing; 'm_valid' is the hardware-ready flag consumed by KickBuilder.
	bool build(const BackgroundObjectParams &params, const UsseHeapInfo &heaps,
		BackgroundObjectBundle *bundle);

	static uint32_t runSelfChecks();

private:

	BackgroundObjectOps m_ops;
	uint32_t m_state;
};

} // namespace streams
} // namespace sgxl

#endif // SGXL_BACKEND_STREAMS_BACKGROUND_H
