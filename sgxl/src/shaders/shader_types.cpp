#include "shaders/shader_types.h"

#include <stdlib.h>
#include <string.h>

#if !defined(SGXL_HOST_BUILD)
#include "utils/mem.h"
#endif

#if defined(SGXL_HOST_BUILD) && (defined(_MSC_VER) || defined(_WIN32))
#include <malloc.h>
#endif

namespace sgxl {

namespace {

// Default allocator used when a subsystem is created without an explicit Allocator.
// Device builds: sgxl's single private internal heap (no memalign/libc fallback; an
// exhausted internal heap is a hard allocation failure). Host builds (shader tools/tests):
// the process heap, since the Vita internal heap does not exist there.
void *defaultAllocate(void *userData, uint32_t size, uint32_t alignment)
{
	SGXL_UNUSED(userData);
#if defined(SGXL_HOST_BUILD) && (defined(_MSC_VER) || defined(_WIN32))
	return _aligned_malloc(size, alignment == 0 ? 8u : alignment);
#elif defined(SGXL_HOST_BUILD)
	// POSIX hosts (Linux/macOS build of the shader tools).
	void *pointer = 0;
	if (posix_memalign(&pointer, alignment == 0 ? 8u : alignment, size) != 0)
	{
		return 0;
	}
	return pointer;
#else
	return sgxl::mem::allocate(size, alignment == 0 ? 8u : alignment);
#endif
}

void defaultFree(void *userData, void *pointer)
{
	SGXL_UNUSED(userData);
#if defined(SGXL_HOST_BUILD) && (defined(_MSC_VER) || defined(_WIN32))
	_aligned_free(pointer);
#elif defined(SGXL_HOST_BUILD)
	free(pointer);
#else
	sgxl::mem::deallocate(pointer);
#endif
}

#if !defined(SGXL_HOST_BUILD)
void *internalHeapAllocate(void *userData, uint32_t size, uint32_t alignment)
{
	SGXL_UNUSED(userData);
	return sgxl::mem::allocate(size, alignment == 0 ? 8u : alignment);
}

void internalHeapFree(void *userData, void *pointer)
{
	SGXL_UNUSED(userData);
	sgxl::mem::deallocate(pointer);
}
#endif

} // namespace

Allocator createInternalHeapAllocator()
{
	Allocator allocator;
	allocator.m_allocate = 0;
	allocator.m_free = 0;
	allocator.m_userData = 0;
#if !defined(SGXL_HOST_BUILD)
	allocator.m_allocate = &internalHeapAllocate;
	allocator.m_free = &internalHeapFree;
#endif
	return allocator;
}

bool isAllocatorValid(const Allocator &allocator)
{
	return allocator.m_allocate != 0 && allocator.m_free != 0;
}

void *allocateMemory(const Allocator &allocator, uint32_t size, uint32_t alignment)
{
	if (size == 0)
	{
		return 0;
	}

	if (isAllocatorValid(allocator))
	{
		if (alignment == 0)
		{
			alignment = 8;
		}
		return allocator.m_allocate(allocator.m_userData, size, alignment);
	}

	return defaultAllocate(0, size, alignment);
}

void freeMemory(const Allocator &allocator, void *pointer)
{
	if (pointer == 0)
	{
		return;
	}

	if (isAllocatorValid(allocator))
	{
		allocator.m_free(allocator.m_userData, pointer);
		return;
	}

	defaultFree(0, pointer);
}

void zeroMemory(void *pointer, uint32_t size)
{
	if (pointer != 0 && size != 0)
	{
		memset(pointer, 0, size);
	}
}

void copyMemory(void *destination, const void *source, uint32_t size)
{
	if (destination != 0 && source != 0 && size != 0)
	{
		memcpy(destination, source, size);
	}
}

uint32_t stringLength(const char *text)
{
	if (text == 0)
	{
		return 0;
	}

	uint32_t length = 0;
	while (text[length] != '\0')
	{
		length++;
	}
	return length;
}

void copyString(char *destination, uint32_t destinationSize, const char *source)
{
	if (destination == 0 || destinationSize == 0)
	{
		return;
	}

	uint32_t index = 0;
	if (source != 0)
	{
		while (source[index] != '\0' && index + 1 < destinationSize)
		{
			destination[index] = source[index];
			index++;
		}
	}
	destination[index] = '\0';
}

uint64_t hashBytes(const void *data, uint32_t size)
{
	// FNV-1a 64-bit.
	uint64_t hash = 0xcbf29ce484222325ull;
	const uint8_t *bytes = (const uint8_t *)data;
	for (uint32_t i = 0; i < size; i++)
	{
		hash ^= (uint64_t)bytes[i];
		hash *= 0x100000001b3ull;
	}
	return hash;
}

uint64_t hashString(const char *text)
{
	if (text == 0)
	{
		return 0;
	}
	return hashBytes(text, stringLength(text));
}

uint64_t hashCombine(uint64_t hash, uint64_t value)
{
	hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
	return hash;
}

const ProgramParameter *ReflectionMetadata::findParameter(const char *name) const
{
	if (name == 0 || m_parameters == 0)
	{
		return 0;
	}

	for (uint32_t i = 0; i < m_parameterCount; i++)
	{
		const ProgramParameter &parameter = m_parameters[i];
		if (parameter.m_name == 0)
		{
			continue;
		}
		const char *a = parameter.m_name;
		const char *b = name;
		while (*a != '\0' && *a == *b)
		{
			a++;
			b++;
		}
		if (*a == '\0' && *b == '\0')
		{
			return &parameter;
		}
	}
	return 0;
}

const ProgramParameter *ReflectionMetadata::findParameterBySemantic(uint32_t semantic,
	uint32_t semanticIndex) const
{
	if (m_parameters == 0 || semantic == kProgramSemanticNone)
	{
		return 0;
	}

	for (uint32_t i = 0; i < m_parameterCount; i++)
	{
		const ProgramParameter &parameter = m_parameters[i];
		if (parameter.m_semantic == semantic && parameter.m_semanticIndex == semanticIndex)
		{
			return &parameter;
		}
	}
	return 0;
}

const ProgramParameter *ReflectionMetadata::findFirstByCategory(uint32_t category) const
{
	if (m_parameters == 0)
	{
		return 0;
	}

	for (uint32_t i = 0; i < m_parameterCount; i++)
	{
		if (m_parameters[i].m_category == category)
		{
			return &m_parameters[i];
		}
	}
	return 0;
}

bool CompiledProgram::isValid() const
{
	return m_structVersion == kCompiledProgramVersion && m_stage < kShaderStageCount
		&& (m_binary.m_data != 0 || m_code.m_primaryInstructions != 0);
}

void CompiledProgram::reset()
{
	zeroMemory(this, sizeof(*this));
}

} // namespace sgxl
