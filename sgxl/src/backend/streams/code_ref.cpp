#include "backend/streams/code_ref.h"

#include "utils/dbg.h"

namespace sgxl
{
namespace streams
{

uint32_t runCodeRefSelfChecks()
{
#if defined(SGXL_DEBUG)
	uint32_t failures = 0;

	// Block-base stage vectors (init.c:312-314):
	// dev base 0x38000000 at heap base 0x38000000 -> encoded base 0x08000000.
	const uint32_t baseA = encodeUsseBlockBase(0x38000000u, 0x38000000u);
	if (baseA != 0x08000000u)
	{
		failures++;
	}

	// dev 0x34800000 in heap 0x34000000 -> bank 8+1 = 9.
	if (encodeUsseBlockBase(0x34800000u, 0x34000000u) != 0x09000000u ||
		encodeUsseBlockBase(0x34000010u, 0x34000000u) != 0x08000010u)
	{
		failures++;
	}

	// CodeRef stage vectors (gxmCodeRefSetAddress, usse.c:11-14).
	const CodeRef rel0 = makeCodeRef(0x38000000u, 0x38000000u, 0x38000000u, 10u);
	const CodeRef rel50 = makeCodeRef(0x38000050u, 0x38000000u, 0x38000000u, 10u);
	const CodeRef rel80 = makeCodeRef(0x38000080u, 0x38000000u, 0x38000000u, 10u);
	if (rel0.m_address != 0x00000008u || rel0.m_taskControl != 10u ||
		rel50.m_address != 0x000000A8u || rel80.m_address != 0x00000108u)
	{
		failures++;
	}

	// Second block in the heap (8 MiB bank step): bank 9.
	if (makeCodeRef(0x34800000u, 0x34800000u, 0x34000000u, 38u).m_address != 0x00000009u ||
		makeCodeRef(0x34800050u, 0x34800000u, 0x34000000u, 38u).m_address != 0x000000A9u)
	{
		failures++;
	}

	return failures;
#else
	return 0;
#endif
}

} // namespace streams
} // namespace sgxl
