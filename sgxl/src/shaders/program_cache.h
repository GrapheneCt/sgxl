#ifndef SGXL_SHADERS_PROGRAM_CACHE_H
#define SGXL_SHADERS_PROGRAM_CACHE_H

#include "shaders/shader_pipeline.h"

// Binary program cache: in-memory LRU + optional on-disk cache of raw compiler
// binaries (GXP), keyed by ProgramCacheKey. Reflection is re-derived from the binary on
// load, so entries never depend on the compiler-agnostic metadata layout.
//
// Disk format (versioned, validated on load):
//   header { magic 'SGXC', formatVersion, binaryFormat, payloadSize, keyHash,
//            payloadHash, reserved }
//   payload (raw GXP bytes)
// Writes are atomic: <name>.tmp is written and then renamed over <name>. A corrupt or
// mismatched entry is deleted and reported as kShaderResultCacheCorrupt (callers treat it
// as a miss and recompile).
//
// The disk path is read from sgxl::getDefaultShaderCachePath() at every operation so
// vglSetShaderCachePath() takes effect without re-initializing the pipeline.

namespace sgxl {

class ProgramBinaryCacheImpl : public ProgramBinaryCache
{
public:

	ProgramBinaryCacheImpl();
	~ProgramBinaryCacheImpl() override;

	ShaderResult initialize(const ProgramCacheConfig &config,
		const ShaderPipelineConfig &pipelineConfig) override;
	void shutdown() override;

	ShaderResult load(const ProgramCacheKey &key, ProgramBinary *outBinary) override;
	ShaderResult store(const ProgramCacheKey &key, const ProgramBinary &binary) override;
	void releaseBinary(ProgramBinary &binary) override;

	void flush() override;
	uint32_t getFlags() const override;

	// Statistics (for logs / tuning; not part of the pipeline contract).
	uint32_t getMemoryHits() const;
	uint32_t getDiskHits() const;
	uint32_t getMisses() const;
	uint32_t getStores() const;

private:

	static const uint32_t kMemoryEntryCount = 64u;

	struct MemoryEntry
	{
		uint32_t m_used;
		uint32_t m_lastUsed;
		uint64_t m_keyHash;
		uint32_t m_format;
		uint32_t m_size;
		void *m_data;
	};

	uint64_t computeKeyHash(const ProgramCacheKey &key) const;
	uint32_t nextUseCounter();

	ShaderResult loadFromMemory(const ProgramCacheKey &key, uint64_t keyHash,
		ProgramBinary *outBinary);
	ShaderResult loadFromDisk(const ProgramCacheKey &key, uint64_t keyHash,
		ProgramBinary *outBinary);
	ShaderResult storeToMemory(const ProgramCacheKey &key, uint64_t keyHash,
		const ProgramBinary &binary);
	ShaderResult storeToDisk(const ProgramCacheKey &key, uint64_t keyHash,
		const ProgramBinary &binary);

	MemoryEntry m_memory[kMemoryEntryCount];
	ProgramCacheConfig m_config;
	Allocator m_allocator;
	uint32_t m_initialized;
	uint32_t m_useCounter;
	uint32_t m_memoryHits;
	uint32_t m_diskHits;
	uint32_t m_misses;
	uint32_t m_stores;
	ShaderLock m_lock;
};

} // namespace sgxl

#endif // SGXL_SHADERS_PROGRAM_CACHE_H
