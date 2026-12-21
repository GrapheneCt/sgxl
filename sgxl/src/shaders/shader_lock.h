#ifndef SGXL_SHADERS_SHADER_LOCK_H
#define SGXL_SHADERS_SHADER_LOCK_H

// Small cross-platform mutex for the shader subsystem.
//
// PS Vita build: SceKernelLwMutex (light-weight mutex, no kernel thread object
// allocation per lock operation).
// Host build (tools/gxptest, parser validation): Win32 critical section.
//
// The lock object is created in its constructor (once per subsystem object at module
// load / program start) and never used on a hot path.

#if defined(SGXL_HOST_BUILD)

#include <windows.h>

namespace sgxl {

class ShaderLock
{
public:

	ShaderLock()
	{
		InitializeCriticalSection(&m_criticalSection);
	}

	~ShaderLock()
	{
		DeleteCriticalSection(&m_criticalSection);
	}

	void lock()
	{
		EnterCriticalSection(&m_criticalSection);
	}

	void unlock()
	{
		LeaveCriticalSection(&m_criticalSection);
	}

private:

	ShaderLock(const ShaderLock &);
	ShaderLock &operator =(const ShaderLock &);

	CRITICAL_SECTION m_criticalSection;
};

} // namespace sgxl

#else

#include <kernel/threadmgr.h>

namespace sgxl {

class ShaderLock
{
public:

	ShaderLock() :
		m_created(false)
	{
		if (sceKernelCreateLwMutex(&m_work, "sgxlShaderLock", 0, 0, 0) >= 0)
		{
			m_created = true;
		}
	}

	~ShaderLock()
	{
		if (m_created)
		{
			sceKernelDeleteLwMutex(&m_work);
			m_created = false;
		}
	}

	void lock()
	{
		if (m_created)
		{
			sceKernelLockLwMutex(&m_work, 1, 0);
		}
	}

	void unlock()
	{
		if (m_created)
		{
			sceKernelUnlockLwMutex(&m_work, 1);
		}
	}

private:

	ShaderLock(const ShaderLock &);
	ShaderLock &operator =(const ShaderLock &);

	SceKernelLwMutexWork m_work;
	bool m_created;
};

} // namespace sgxl

#endif

#endif // SGXL_SHADERS_SHADER_LOCK_H
