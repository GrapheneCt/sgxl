#ifndef SGXL_BACKEND_PDS_TEMPLATES_H
#define SGXL_BACKEND_PDS_TEMPLATES_H

#include "backend/streams/code_ref.h"
#include "utils/common_types.h"

// sgxl::pds::TemplateProvider - abstraction for the tiny firmware-provided PDS/USSE
// template generators used by the clear path.
//
// The PSP2 firmware exports five small generators that build fixed microcode/state
// templates (NIDs from ref/vita_re libgpu_es4 exports; NOT present in the SDK stub):
//   0xA5E331FA  PDSGenerateTerminateStateProgram
//   0xE98914E4  PDSGeneratePixelEventProgram
//   0x53CACDAB  WriteEndOfTileUSSECode
//   0x1A575DFD  WritePTOffUSSECode
//   0x86FC3202  WriteEndOfRenderUSSECode
// The SDK stub cannot link them, so generators are bound through TemplateOps: a small
// custom import stub for the five NIDs, or local equivalents ported from the RE'd sources
// (ref/vita_re libgxm_es4 pds_sce.c / pixel_event.c / mte.c). The rest of the backend
// consumes templates through this interface only.
//
// The templates themselves are generated once at init (they are tiny: terminate state
// program, pixel-event program with EOT/EOR/PTOFF task control, and the fixed USSE
// fragments used by the background/empty-program clear path).

namespace sgxl
{
namespace pds
{

enum TemplateKind : uint32_t
{
	kTemplateTerminateState = 0,   // A5E331FA
	kTemplatePixelEvent = 1,       // E98914E4
	kTemplateEndOfTile = 2,        // 53CACDAB
	kTemplatePixelToOff = 3,       // 1A575DFD
	kTemplateEndOfRender = 4,      // 86FC3202
	kTemplateCount
};

// Firmware export NIDs (for a custom import stub).
static const uint32_t kNidTerminateState = 0xA5E331FAu;
static const uint32_t kNidPixelEvent = 0xE98914E4u;
static const uint32_t kNidEndOfTile = 0x53CACDABu;
static const uint32_t kNidPixelToOff = 0x1A575DFDu;
static const uint32_t kNidEndOfRender = 0x86FC3202u;

// Command block produced by a template generator (mirrors libgxm GxmCommandBlock,
// gxm_internal.h:818-822): PDS data size + whole-block size in bytes.
struct CommandBlock
{
	uint32_t *m_data;
	uint16_t m_dataSize;
	uint16_t m_totalSize;
};

// Constants layout consumed by the PDS state-update generator (firmware A5E331FA),
// aliasing the kernel/RE'd GpuPdsProgram constants (mte.c:102-134):
//   constant[0] = USSE program address (bank-relative CodeRef address)
//   constant[1] = USSE task control word
//   constant[2] = program data word 2 (always 0 for the clear path)
//   constant[3] = packed 32-pixel tile rectangle:
//                 (yMax>>5) | (yMin>>5)<<8 | (xMax>>5)<<16 | (xMin>>5)<<24
struct GpuPdsProgramConstants
{
	uint32_t m_constant[4];
};

struct PdsStateUpdateParams
{
	uint32_t m_programAddressOut;   // generator output: aligned program address
	uint32_t m_dataSizeOut;         // generator output: PDS data size in bytes
	GpuPdsProgramConstants m_constants;
};

static_assert(sizeof(GpuPdsProgramConstants) == 16, "GpuPdsProgram constants layout");
static_assert(sizeof(PdsStateUpdateParams) == 24, "GxmPdsParams layout");

// Packs the 32-pixel tile rectangle (mte.c:120).
inline uint32_t makeTileRect(uint32_t xMin, uint32_t yMin, uint32_t xMax, uint32_t yMax)
{
	return (yMax >> 5) | ((yMin >> 5) << 8) | ((xMax >> 5) << 16) | ((xMin >> 5) << 24);
}

// Ops for direct firmware calls or local ported generators.
struct TemplateOps
{
	void *m_context;
	// Returns a pointer to the generated words (owned by the provider) and their size.
	bool (*m_generate)(void *context, uint32_t kind, uint32_t variant,
		const void *parameters, uint32_t parametersSize, const uint32_t **words,
		uint32_t *wordCount);
	// Region/state-update block generator (firmware A5E331FA). 'params' carries the
	// CodeRef constants; 'outWords/outCapacity' receive the generated block.
	bool (*m_buildStateUpdate)(void *context, uint32_t tileRect, const void *codeRef,
		uint32_t *outWords, uint32_t outCapacityWords, CommandBlock *block);
};

class TemplateProvider
{
public:

	bool initialize(const TemplateOps &ops);
	void terminate();

	bool isInitialized() const;

	// Generates/returns one template; 'variant' selects MSAA/tile variants where the
	// firmware generator has them (0 for the clear path).
	bool get(uint32_t kind, uint32_t variant, const void *parameters,
		uint32_t parametersSize, const uint32_t **words, uint32_t *wordCount) const;

	// Cached clear-path literals: the background-object USSE program is a fixed 0x40-byte
	// literal and the empty vertex USSE program a fixed 0x50-byte literal. These are filled
	// by the provider.
	bool getFixedProgram(uint32_t programKind, const uint32_t **words,
		uint32_t *wordCount) const;

	// Builds a PDS state-update/region-fence block for a CodeRef; used by
	// VdmEncoder::writeKickFence (region block) and by the clear path.
	bool buildStateUpdate(const void *codeRef, uint32_t tileRect, uint32_t *outWords,
		uint32_t outCapacityWords, CommandBlock *block) const;

	// DEBUG self checks; returns failure count.
	static uint32_t runSelfChecks();

private:

	TemplateOps m_ops;
	uint32_t m_state;
};

} // namespace pds
} // namespace sgxl

#endif // SGXL_BACKEND_PDS_TEMPLATES_H
