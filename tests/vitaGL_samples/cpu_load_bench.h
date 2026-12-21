#ifndef CPU_LOAD_BENCH_H
#define CPU_LOAD_BENCH_H

// Heavy CPU-only background load for the sample benchmark: one persistent(ish) ALU-bound
// kernel thread per usable core for the duration of the timed window, to measure how much
// CPU head-room the render thread leaves for other game tasks.
#include <kernel.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CPU_LOAD_MAX_THREADS 8

struct CpuLoadContext
{
	volatile uint32_t m_start;
	volatile uint32_t m_stop;
	volatile uint32_t m_running[CPU_LOAD_MAX_THREADS];
	volatile uint32_t m_sink;
	uint64_t m_iters[CPU_LOAD_MAX_THREADS];
	uint64_t m_activeUs[CPU_LOAD_MAX_THREADS];
	uint32_t m_workerMask[CPU_LOAD_MAX_THREADS];
	SceUID m_threads[CPU_LOAD_MAX_THREADS];
	uint32_t m_count;
	uint32_t m_cores;
	uint32_t m_mask;
	int32_t m_mainOldMask;
	int32_t m_priorityOffset;
};

struct CpuLoadWorkerArg
{
	CpuLoadContext *m_ctx;
	uint32_t m_index;
};

static CpuLoadContext g_cpuLoad;

// 99 = one worker per usable core; 98 = one per usable core minus one; else the count.
static uint32_t cpuLoadReadThreads(void)
{
	FILE *f = fopen("ux0:data/sgxl_cpu_load_threads.dat", "rb");
	if (f == 0)
	{
		return 0u;
	}
	char text[32];
	memset(text, 0, sizeof(text));
	const size_t got = fread(text, 1u, sizeof(text) - 1u, f);
	fclose(f);
	if (strstr(text, "cores-1") != 0)
	{
		return 98u;
	}
	if (strstr(text, "cores") != 0)
	{
		return 99u;
	}
	int value = 0;
	if (sscanf(text, "%d", &value) != 1 || value < 0)
	{
		return 0u;
	}
	if (value > CPU_LOAD_MAX_THREADS)
	{
		value = CPU_LOAD_MAX_THREADS;
	}
	return (uint32_t)value;
}

static int32_t cpuLoadReadPriorityOffset(void)
{
	FILE *f = fopen("ux0:data/sgxl_cpu_load_prio.dat", "rb");
	if (f == 0)
	{
		return 8;
	}
	int value = 8;
	(void)fscanf(f, "%d", &value);
	fclose(f);
	// Workers must stay lower priority than the render thread: an equal-priority worker
	// pinned to the render core can starve the main thread and lock up the console, so
	// clamp the offset to a positive (lower-priority) value.
	if (value < 1 || value > 32)
	{
		value = (value < 1) ? 1 : 8;
	}
	return value;
}

static int cpuLoadWorkerEntry(SceSize args, void *argp)
{
	(void)args;
	CpuLoadWorkerArg *arg = (CpuLoadWorkerArg *)argp;
	CpuLoadContext *ctx = arg->m_ctx;
	const uint32_t index = arg->m_index;
	while (ctx->m_start == 0u)
	{
		sceKernelDelayThread(200u);
	}
	ctx->m_running[index] = 1u;
	ctx->m_workerMask[index] = (uint32_t)sceKernelGetThreadCpuAffinityMask(SCE_KERNEL_THREAD_ID_SELF);
	const uint64_t t0 = (uint64_t)sceKernelGetProcessTimeWide();
	uint32_t x = 0x9E3779B9u ^ (index * 0x85EBCA6Bu + 0xC2B2AE35u);
	uint64_t count = 0u;
	while (ctx->m_stop == 0u)
	{
		for (uint32_t k = 0u; k < 512u; k++)
		{
			x ^= x << 13;
			x ^= x >> 17;
			x ^= x << 5;
			x += 0x9E3779B9u;
		}
#if defined(__GNUC__)
		__asm__ __volatile__("" : "+r"(x));
#endif
		count++;
	}
	const uint64_t t1 = (uint64_t)sceKernelGetProcessTimeWide();
	ctx->m_iters[index] = count;
	ctx->m_activeUs[index] = (t1 > t0) ? (t1 - t0) : 1u;
	ctx->m_sink = x;
	return 0;
}

static uint32_t cpuLoadBegin(uint32_t requested)
{
	CpuLoadContext &ctx = g_cpuLoad;
	memset((void *)&ctx, 0, sizeof(ctx));
	if (requested == 0u)
	{
		return 0u;
	}
	int32_t mask = sceKernelGetThreadCpuAffinityMask(SCE_KERNEL_THREAD_ID_SELF);
	if (mask <= 0)
	{
		mask = 0x7;
	}
	uint32_t coreBits[CPU_LOAD_MAX_THREADS];
	uint32_t cores = 0u;
	for (uint32_t bit = 0u; bit < 31u && cores < CPU_LOAD_MAX_THREADS; bit++)
	{
		if ((mask & (1 << bit)) != 0)
		{
			coreBits[cores++] = bit;
		}
	}
	if (cores == 0u)
	{
		cores = 1u;
		coreBits[0] = 0u;
	}
	ctx.m_mask = (uint32_t)mask;
	ctx.m_cores = cores;
	ctx.m_priorityOffset = cpuLoadReadPriorityOffset();
	ctx.m_mainOldMask = mask;
	// Pin the calling (render) thread to the first usable core; worker 0 deliberately shares
	// that core at a lower priority so it only gets cycles the render thread leaves idle.
	(void)sceKernelChangeThreadCpuAffinityMask(SCE_KERNEL_THREAD_ID_SELF,
		(int32_t)(1u << coreBits[0]));
	if (requested == 99u)
	{
		requested = cores;
	}
	else if (requested == 98u)
	{
		requested = (cores > 1u) ? (cores - 1u) : 1u;
	}
	if (requested > CPU_LOAD_MAX_THREADS)
	{
		requested = CPU_LOAD_MAX_THREADS;
	}
	uint32_t started = 0u;
	for (uint32_t i = 0u; i < requested; i++)
	{
		const int32_t affinity = (int32_t)(1u << coreBits[i % cores]);
		CpuLoadWorkerArg arg;
		arg.m_ctx = &ctx;
		arg.m_index = i;
		const SceUID uid = sceKernelCreateThread("cpuLoadWorker", cpuLoadWorkerEntry,
			SCE_KERNEL_DEFAULT_PRIORITY_USER + ctx.m_priorityOffset, 0x1000u, 0, affinity, 0);
		if (uid < 0)
		{
			break;
		}
		ctx.m_threads[i] = uid;
		if (sceKernelStartThread(uid, sizeof(arg), &arg) < 0)
		{
			sceKernelDeleteThread(uid);
			break;
		}
		started++;
	}
	ctx.m_count = started;
	ctx.m_start = 1u;
	// Wait until every worker has observed the start flag so the timed window starts with
	// the load already running on its core.
	for (uint32_t spin = 0u; spin < 500u; spin++)
	{
		uint32_t running = 0u;
		for (uint32_t i = 0u; i < started; i++)
		{
			if (ctx.m_running[i] != 0u)
			{
				running++;
			}
		}
		if (running == started)
		{
			break;
		}
		sceKernelDelayThread(100u);
	}
	return started;
}

static void cpuLoadEndAndPrint(const char *mode, uint32_t rep, uint64_t startUs,
	uint64_t endUs)
{
	CpuLoadContext &ctx = g_cpuLoad;
	if (ctx.m_count == 0u)
	{
		ctx.m_stop = 1u;
		return;
	}
	const uint64_t stopSetUs = (uint64_t)sceKernelGetProcessTimeWide();
	ctx.m_stop = 1u;
	uint64_t totalIters = 0u;
	uint64_t sumActive = 0u;
	uint32_t done = 0u;
	for (uint32_t i = 0u; i < ctx.m_count; i++)
	{
		SceInt32 status = 0;
		sceKernelWaitThreadEnd(ctx.m_threads[i], &status, 0);
		sceKernelDeleteThread(ctx.m_threads[i]);
		totalIters += ctx.m_iters[i];
		sumActive += ctx.m_activeUs[i];
		done++;
	}
	const uint64_t window = (endUs >= startUs) ? (endUs - startUs) : 0u;
	const uint64_t activeMean = (done != 0u) ? (sumActive / done) : 0u;
	const double rate = (sumActive != 0u)
		? ((double)totalIters * 1000000.0 / (double)sumActive) : 0.0;
	printf("SAMPLE_CPULOAD mode=%s rep=%u threads=%u cores=%u mask=0x%08X "
		"window_us=%llu active_us_mean=%llu iters_total=%llu core_iters_per_sec=%.0f\n",
		mode, (unsigned)rep, (unsigned)done, (unsigned)ctx.m_cores,
		(unsigned)ctx.m_mask, (unsigned long long)window,
		(unsigned long long)activeMean, (unsigned long long)totalIters, rate);
	// Diagnostic: per-worker counts, wall times and affinities (reveals render-core sharing
	// and whether the calling thread's pin took effect).
	printf("SAMPLE_CPULOAD_WORKERS mode=%s rep=%u main_mask=0x%08X",
		mode, (unsigned)rep,
		(unsigned)sceKernelGetThreadCpuAffinityMask(SCE_KERNEL_THREAD_ID_SELF));
	for (uint32_t i = 0u; i < done; i++)
	{
		printf(" w%u_it=%llu w%u_us=%llu w%u_mask=0x%08X", (unsigned)i,
			(unsigned long long)ctx.m_iters[i], (unsigned)i,
			(unsigned long long)ctx.m_activeUs[i], (unsigned)i,
			(unsigned)ctx.m_workerMask[i]);
	}
	printf("\n");
	(void)stopSetUs;
	fflush(stdout);
	if (ctx.m_mainOldMask != 0)
	{
		(void)sceKernelChangeThreadCpuAffinityMask(SCE_KERNEL_THREAD_ID_SELF,
			ctx.m_mainOldMask);
	}
	ctx.m_count = 0u;
}

#endif
