#include "shaders/program_cache.h"

#include <kernel/iofilemgr.h>
#include <stdio.h>
#include <string.h>

#include "shaders/vita_gl_pipeline.h"

namespace sgxl {

namespace {

static const uint32_t kDiskCacheMagic = 0x43584753u; // "SGXC"
static const uint32_t kDiskCacheVersion = 1u;
static const uint32_t kDefaultMaxEntryBytes = 256u * 1024u;
static const uint32_t kDefaultMaxMemoryBytes = 4u * 1024u * 1024u;

struct DiskHeader
{
	uint32_t m_magic;
	uint32_t m_version;
	uint32_t m_format;
	uint32_t m_size;
	uint64_t m_keyHash;
	uint64_t m_payloadHash;
};

bool isValidBinaryFormat(uint32_t format)
{
	return format == kProgramBinaryGxp;
}

void buildFileName(char *buffer, uint32_t bufferSize, const char *directory, uint64_t hash)
{
	snprintf(buffer, bufferSize, "%s/%016llX.gxp", directory, (unsigned long long)hash);
}

bool ensureDirectory(const char *directory)
{
	if (directory == 0 || directory[0] == '\0')
	{
		return false;
	}

	char path[256];
	copyString(path, sizeof(path), directory);
	const uint32_t length = stringLength(path);
	for (uint32_t i = 2; i < length; i++)
	{
		if (path[i] != '/' && path[i] != ':')
		{
			continue;
		}
		const char saved = path[i];
		path[i] = '\0';
		sceIoMkdir(path, 0777);
		path[i] = saved;
	}
	sceIoMkdir(path, 0777);
	return true;
}

SceOff getFileSize(SceUID file)
{
	const SceOff size = sceIoLseek(file, 0, SCE_SEEK_END);
	sceIoLseek(file, 0, SCE_SEEK_SET);
	return size;
}

} // namespace

ProgramBinaryCacheImpl::ProgramBinaryCacheImpl() :
	m_initialized(0),
	m_useCounter(0),
	m_memoryHits(0),
	m_diskHits(0),
	m_misses(0),
	m_stores(0)
{
	zeroMemory(&m_memory[0], sizeof(m_memory));
	zeroMemory(&m_config, sizeof(m_config));
	zeroMemory(&m_allocator, sizeof(m_allocator));
}

ProgramBinaryCacheImpl::~ProgramBinaryCacheImpl()
{
	shutdown();
}

ShaderResult ProgramBinaryCacheImpl::initialize(const ProgramCacheConfig &config,
	const ShaderPipelineConfig &pipelineConfig)
{
	if (m_initialized != 0)
	{
		return kShaderResultOk;
	}

	m_config = config;
	m_allocator = pipelineConfig.m_allocator;
	if (!isAllocatorValid(m_allocator))
	{
		zeroMemory(&m_allocator, sizeof(m_allocator));
	}
	if (m_config.m_maxMemoryBytes == 0)
	{
		m_config.m_maxMemoryBytes = kDefaultMaxMemoryBytes;
	}
	if (m_config.m_maxEntryBytes == 0)
	{
		m_config.m_maxEntryBytes = kDefaultMaxEntryBytes;
	}
	if (m_config.m_maxEntries == 0)
	{
		m_config.m_maxEntries = kMemoryEntryCount;
	}
	if (m_config.m_maxEntries > kMemoryEntryCount)
	{
		m_config.m_maxEntries = kMemoryEntryCount;
	}
	m_initialized = 1;
	return kShaderResultOk;
}

void ProgramBinaryCacheImpl::shutdown()
{
	m_lock.lock();
	for (uint32_t i = 0; i < kMemoryEntryCount; i++)
	{
		if (m_memory[i].m_data != 0)
		{
			freeMemory(m_allocator, m_memory[i].m_data);
			m_memory[i].m_data = 0;
		}
		m_memory[i].m_used = 0;
	}
	m_initialized = 0;
	m_lock.unlock();
}

uint32_t ProgramBinaryCacheImpl::getFlags() const
{
	const char *path = getDefaultShaderCachePath();
	uint32_t flags = kProgramCacheEnableMemory;
	if (path != 0 && (m_config.m_flags & kProgramCacheEnableDisk) != 0)
	{
		flags |= kProgramCacheEnableDisk;
	}
	if ((m_config.m_flags & kProgramCacheReadOnly) != 0)
	{
		flags |= kProgramCacheReadOnly;
	}
	return flags;
}

uint32_t ProgramBinaryCacheImpl::getMemoryHits() const
{
	return m_memoryHits;
}

uint32_t ProgramBinaryCacheImpl::getDiskHits() const
{
	return m_diskHits;
}

uint32_t ProgramBinaryCacheImpl::getMisses() const
{
	return m_misses;
}

uint32_t ProgramBinaryCacheImpl::getStores() const
{
	return m_stores;
}

uint32_t ProgramBinaryCacheImpl::nextUseCounter()
{
	m_useCounter++;
	if (m_useCounter == 0)
	{
		m_useCounter = 1;
	}
	return m_useCounter;
}

uint64_t ProgramBinaryCacheImpl::computeKeyHash(const ProgramCacheKey &key) const
{
	uint64_t hash = 0xcbf29ce484222325ull;
	hash = hashCombine(hash, key.m_sourceHash);
	hash = hashCombine(hash, key.m_linkHash);
	hash = hashCombine(hash, key.m_pipelineId);
	hash = hashCombine(hash, key.m_pipelineVersion);
	hash = hashCombine(hash, key.m_stage);
	hash = hashCombine(hash, key.m_optionsHash);
	hash = hashCombine(hash, key.m_formatTag);
	return hash;
}

ShaderResult ProgramBinaryCacheImpl::loadFromMemory(const ProgramCacheKey &key,
	uint64_t keyHash, ProgramBinary *outBinary)
{
	for (uint32_t i = 0; i < m_config.m_maxEntries; i++)
	{
		MemoryEntry &entry = m_memory[i];
		if (entry.m_used == 0 || entry.m_keyHash != keyHash)
		{
			continue;
		}
		// Hand out a private copy: the cache keeps its own entry and the caller owns
		// the returned binary until releaseBinary().
		void *copy = allocateMemory(m_allocator, entry.m_size, 8);
		if (copy == 0)
		{
			return kShaderResultOutOfMemory;
		}
		copyMemory(copy, entry.m_data, entry.m_size);
		entry.m_lastUsed = nextUseCounter();
		outBinary->m_format = entry.m_format;
		outBinary->m_size = entry.m_size;
		outBinary->m_data = copy;
		outBinary->m_flags = 0;
		m_memoryHits++;
		return kShaderResultOk;
	}
	return kShaderResultCacheMiss;
}

ShaderResult ProgramBinaryCacheImpl::loadFromDisk(const ProgramCacheKey &key,
	uint64_t keyHash, ProgramBinary *outBinary)
{
	SGXL_UNUSED(key);
	const char *directory = getDefaultShaderCachePath();
	if (directory == 0 || (m_config.m_flags & kProgramCacheEnableDisk) == 0)
	{
		return kShaderResultCacheMiss;
	}

	char fileName[256];
	buildFileName(fileName, sizeof(fileName), directory, keyHash);
	const SceUID file = sceIoOpen(fileName, SCE_O_RDONLY, 0777);
	if (file < 0)
	{
		return kShaderResultCacheMiss;
	}

	const SceOff fileSize = getFileSize(file);
	if (fileSize < (SceOff)sizeof(DiskHeader)
		|| fileSize > (SceOff)(sizeof(DiskHeader) + m_config.m_maxEntryBytes))
	{
		sceIoClose(file);
		sceIoRemove(fileName);
		return kShaderResultCacheCorrupt;
	}

	DiskHeader header;
	zeroMemory(&header, sizeof(header));
	if (sceIoRead(file, &header, sizeof(header)) != (SceSSize)sizeof(header))
	{
		sceIoClose(file);
		sceIoRemove(fileName);
		return kShaderResultCacheCorrupt;
	}

	if (header.m_magic != kDiskCacheMagic || header.m_version != kDiskCacheVersion
		|| !isValidBinaryFormat(header.m_format) || header.m_keyHash != keyHash
		|| header.m_size != (uint32_t)(fileSize - (SceOff)sizeof(DiskHeader)))
	{
		sceIoClose(file);
		sceIoRemove(fileName);
		return kShaderResultCacheCorrupt;
	}

	void *data = allocateMemory(m_allocator, header.m_size, 8);
	if (data == 0)
	{
		sceIoClose(file);
		return kShaderResultOutOfMemory;
	}
	if (sceIoRead(file, data, header.m_size) != (SceSSize)header.m_size)
	{
		sceIoClose(file);
		freeMemory(m_allocator, data);
		sceIoRemove(fileName);
		return kShaderResultCacheCorrupt;
	}
	sceIoClose(file);

	if (hashBytes(data, header.m_size) != header.m_payloadHash)
	{
		freeMemory(m_allocator, data);
		sceIoRemove(fileName);
		return kShaderResultCacheCorrupt;
	}

	outBinary->m_format = header.m_format;
	outBinary->m_size = header.m_size;
	outBinary->m_data = data;
	outBinary->m_flags = 0;
	m_diskHits++;
	return kShaderResultOk;
}

ShaderResult ProgramBinaryCacheImpl::storeToMemory(const ProgramCacheKey &key,
	uint64_t keyHash, const ProgramBinary &binary)
{
	if ((m_config.m_flags & kProgramCacheEnableMemory) == 0)
	{
		return kShaderResultOk;
	}
	if (binary.m_size > m_config.m_maxEntryBytes)
	{
		return kShaderResultOk;
	}

	uint32_t slot = 0;
	uint32_t oldestUse = 0xFFFFFFFFu;
	for (uint32_t i = 0; i < m_config.m_maxEntries; i++)
	{
		if (m_memory[i].m_used == 0)
		{
			slot = i;
			break;
		}
		if (m_memory[i].m_lastUsed < oldestUse)
		{
			oldestUse = m_memory[i].m_lastUsed;
			slot = i;
		}
	}
	SGXL_UNUSED(key);

	void *data = allocateMemory(m_allocator, binary.m_size, 8);
	if (data == 0)
	{
		return kShaderResultOutOfMemory;
	}
	copyMemory(data, binary.m_data, binary.m_size);

	if (m_memory[slot].m_data != 0)
	{
		freeMemory(m_allocator, m_memory[slot].m_data);
	}
	m_memory[slot].m_used = 1;
	m_memory[slot].m_lastUsed = nextUseCounter();
	m_memory[slot].m_keyHash = keyHash;
	m_memory[slot].m_format = binary.m_format;
	m_memory[slot].m_size = binary.m_size;
	m_memory[slot].m_data = data;
	return kShaderResultOk;
}

ShaderResult ProgramBinaryCacheImpl::storeToDisk(const ProgramCacheKey &key,
	uint64_t keyHash, const ProgramBinary &binary)
{
	SGXL_UNUSED(key);
	const char *directory = getDefaultShaderCachePath();
	if (directory == 0 || (m_config.m_flags & kProgramCacheEnableDisk) == 0
		|| (m_config.m_flags & kProgramCacheReadOnly) != 0)
	{
		return kShaderResultOk;
	}
	if (binary.m_size > m_config.m_maxEntryBytes || !isValidBinaryFormat(binary.m_format))
	{
		return kShaderResultOk;
	}

	if (!ensureDirectory(directory))
	{
		return kShaderResultOk;
	}

	char fileName[256];
	buildFileName(fileName, sizeof(fileName), directory, keyHash);
	char tempName[272];
	snprintf(tempName, sizeof(tempName), "%s.tmp", fileName);

	DiskHeader header;
	zeroMemory(&header, sizeof(header));
	header.m_magic = kDiskCacheMagic;
	header.m_version = kDiskCacheVersion;
	header.m_format = binary.m_format;
	header.m_size = binary.m_size;
	header.m_keyHash = keyHash;
	header.m_payloadHash = hashBytes(binary.m_data, binary.m_size);

	const SceUID file = sceIoOpen(tempName, SCE_O_WRONLY | SCE_O_CREAT | SCE_O_TRUNC, 0777);
	if (file < 0)
	{
		return kShaderResultOk;
	}
	const SceSSize headerWritten = sceIoWrite(file, &header, sizeof(header));
	const SceSSize payloadWritten = headerWritten == (SceSSize)sizeof(header)
		? sceIoWrite(file, binary.m_data, binary.m_size) : -1;
	sceIoClose(file);
	if (payloadWritten != (SceSSize)binary.m_size)
	{
		sceIoRemove(tempName);
		return kShaderResultOk;
	}

	sceIoRemove(fileName);
	if (sceIoRename(tempName, fileName) != 0)
	{
		sceIoRemove(tempName);
	}
	return kShaderResultOk;
}

ShaderResult ProgramBinaryCacheImpl::load(const ProgramCacheKey &key, ProgramBinary *outBinary)
{
	if (outBinary == 0 || m_initialized == 0)
	{
		return kShaderResultInvalidArgument;
	}
	zeroMemory(outBinary, sizeof(*outBinary));

	m_lock.lock();
	const uint64_t keyHash = computeKeyHash(key);
	ShaderResult result = loadFromMemory(key, keyHash, outBinary);
	if (result == kShaderResultOk)
	{
		m_lock.unlock();
		return result;
	}
	result = loadFromDisk(key, keyHash, outBinary);
	if (result == kShaderResultOk)
	{
		// Promote to memory for subsequent compiles.
		storeToMemory(key, keyHash, *outBinary);
	}
	else if (result == kShaderResultCacheMiss)
	{
		m_misses++;
	}
	m_lock.unlock();
	return result;
}

ShaderResult ProgramBinaryCacheImpl::store(const ProgramCacheKey &key,
	const ProgramBinary &binary)
{
	if (m_initialized == 0 || binary.m_data == 0 || binary.m_size == 0)
	{
		return kShaderResultInvalidArgument;
	}

	m_lock.lock();
	const uint64_t keyHash = computeKeyHash(key);
	storeToMemory(key, keyHash, binary);
	storeToDisk(key, keyHash, binary);
	m_stores++;
	m_lock.unlock();
	return kShaderResultOk;
}

void ProgramBinaryCacheImpl::releaseBinary(ProgramBinary &binary)
{
	if (binary.m_data != 0)
	{
		freeMemory(m_allocator, const_cast<void *>(binary.m_data));
	}
	zeroMemory(&binary, sizeof(binary));
}

void ProgramBinaryCacheImpl::flush()
{
	m_lock.lock();
	for (uint32_t i = 0; i < kMemoryEntryCount; i++)
	{
		if (m_memory[i].m_data != 0)
		{
			freeMemory(m_allocator, m_memory[i].m_data);
			m_memory[i].m_data = 0;
		}
		m_memory[i].m_used = 0;
	}
	m_lock.unlock();
}

} // namespace sgxl
