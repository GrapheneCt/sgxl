#ifndef SGXL_BACKEND_STREAMS_CODE_REF_H
#define SGXL_BACKEND_STREAMS_CODE_REF_H

#include "utils/common_types.h"

// sgxl::streams::CodeRef - bank-relative USSE code reference + task control word.
//
// USSE code is not addressed by plain GPU addresses in PDS/USE task data.
// Two-stage encoding (retail gxm sources):
//  1) block base from the heap-relative byte offset:
//       encodedBase = (off & 0x7FFFFF) | ((off >> 23) + 8) << 24,  off = blockDevAddr - heapBase
//  2) chunk-buffer program offset. For fixed/ring buffers the chunk buffer's GPU end is
//       gpuEnd = encodedBase + usableSize      (ring_buffer.c:57,94: gpuOffset + usableSize)
//     so a program at relative offset 'rel' gets
//       programOffset = chunkCurrent + gpuEnd - chunkEnd = encodedBase + rel
//  3) gxmCodeRefSetAddress (usse.c:11-14) then encodes the program offset:
//       codeRef.address = (programOffset >> 24) | (((programOffset & 0x7FFFFF) >> 3) << 4)
//  4) codeRef.taskControl = the USSE task control word sent with the address.
// The 8 MiB segment limit (SGX_USE_CODE_SEGMENT_RANGE_BITS = 23) is why bit 23 carries bank.
// Sanity vectors (first USSE block dev base 0x38000000, heap base 0x38000000 -> encoded 0x08000000):
//   rel 0x00 -> 0x00000008, rel 0x50 -> 0x000000A8, rel 0x80 -> 0x00000108;
//   dev block 0x34800000 in heap 0x34000000 -> encoded 0x09000000: rel 0x00 -> 0x00000009,
//   rel 0x50 -> 0x000000A9.

namespace sgxl
{
namespace streams
{

struct CodeRef
{
	uint32_t m_address;      // bank-relative encoded USSE code address
	uint32_t m_taskControl;  // USSE task control word sent with the address
};

struct UsseHeapInfo
{
	GpuAddress m_vertexHeapBase;
	GpuAddress m_fragmentHeapBase;
};

// Encodes the base of a USSE code block that lives at blockDevAddr in the given heap.
inline uint32_t encodeUsseBlockBase(GpuAddress blockDevAddr, GpuAddress heapBase)
{
	const uint32_t offset = (uint32_t)(blockDevAddr - heapBase);
	return (offset & 0x7FFFFFu) | (((offset >> 23) + 8u) << 24);
}

// chunk-buffer program offset (see header comment stage 2): encodedBase + relative bytes.
inline uint32_t encodeUsseProgramOffset(uint32_t encodedBlockBase, uint32_t relativeOffset)
{
	return encodedBlockBase + relativeOffset;
}

// Converts a chunk-buffer program offset into a CodeRef address (stage 3).
inline uint32_t encodeCodeRefAddress(uint32_t programOffset)
{
	return (programOffset >> 24) | (((programOffset & 0x7FFFFFu) >> 3) << 4);
}

// Builds a CodeRef for a program at programDevAddr inside blockDevAddr of one heap.
inline CodeRef makeCodeRef(GpuAddress programDevAddr, GpuAddress blockDevAddr,
	GpuAddress heapBase, uint32_t taskControl)
{
	const uint32_t blockBase = encodeUsseBlockBase(blockDevAddr, heapBase);
	const uint32_t programOffset = (uint32_t)(programDevAddr - blockDevAddr);
	CodeRef ref;
	ref.m_address = encodeCodeRefAddress(encodeUsseProgramOffset(blockBase, programOffset));
	ref.m_taskControl = taskControl;
	return ref;
}

// DEBUG self checks; returns failure count.
uint32_t runCodeRefSelfChecks();

} // namespace streams
} // namespace sgxl

#endif // SGXL_BACKEND_STREAMS_CODE_REF_H
