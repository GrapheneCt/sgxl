/*
 * Port of the official VitaGL sample "video_playback"
 * (ref/vitagl and stuff/vitaGL/samples/video_playback/main.c).
 *
 * Plays a H.264 video through sceAvPlayer into five GL textures. Each frame buffer is exposed
 * through the live vglGetGxmTexture() handle and re-targeted with
 * sceGxmTextureInitLinear(view, AvPlayer pData, SCE_GXM_TEXTURE_FORMAT_YVU420P2_CSC1, ...)
 * plus GXM filter setters (the original app code). sgxl forwards the mutated hardware
 * descriptor words to the backend sampler for zero-copy external YUV sampling.
 *
 * Adapted for the sgxl sample harness: split into init/frame/shutdown; the video source is
 * ux0:data/sgxl_samples/video_playback/video.mp4; init waits (bounded) for the first decoded
 * frame so the harness's fixed frame window has content to render; audio playback keeps the
 * original thread. Failure reasons are reported and fail init instead of hanging.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <audioout.h>
#include <ctrl.h>
#include <gxm.h>
#include <kernel.h>
#include <sceavplayer.h>
#include <libsysmodule.h>
#include <vitaGL.h>
#ifndef VITAGL_SAMPLE_REAL_PORT
#include <sgxl/sgxl_ext.h>
#endif
#include "sample_capture.h"

namespace {

#define SCREEN_W 960
#define SCREEN_H 544
#define VIDEO_BUFFERS 5
#define PHYCONT_MEM_ALIGNMENT (1024 * 1024)
#define ALIGN_MEM(x, align) (((x) + ((align) - 1)) & ~((align) - 1))

	enum { PLAYER_INACTIVE, PLAYER_ACTIVE, PLAYER_PAUSED };

	volatile int g_playerState = PLAYER_INACTIVE;
	SceAvPlayerHandle g_player = 0;
	SceUID g_audioThread = -1;
	volatile int g_audioPort = -1;

	SceGxmTexture *g_frameViews[VIDEO_BUFFERS];
	GLuint g_frameTextures[VIDEO_BUFFERS];
	float *g_drawAttributes = 0;
	uint16_t *g_drawIndices = 0;
	int g_frameIndex = 0;
	int g_firstFrameDecoded = 0;
	SceAvPlayerFrameInfo g_playerFrame;

	// Deterministic capture mode (ux0:data/sample_capture.txt or ux0:data/sgxl_dump.txt):
	// freeze on the first decoded video frame so frames 1 and 40 are identical.
	bool g_captureMode = false;


	bool g_audioConfigSet = false;
	int g_audioSampleRate = 48000;
	int g_audioChannels = 2;

	void *alloc_for_cpu(void *p, uint32_t align, uint32_t size)
	{
		(void)p;
		return memalign(align, size);
	}

	void free_for_cpu(void *p, void *ptr)
	{
		(void)p;
		free(ptr);
	}

	void *alloc_for_gpu(void *p, uint32_t align, uint32_t size)
	{
		(void)p;
		size = ALIGN_MEM(size, PHYCONT_MEM_ALIGNMENT);
		SceUID blk = sceKernelAllocMemBlock("av_blk",
			SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW, size, NULL);
		if (blk < 0)
		{
			return NULL;
		}
		void *res = 0;
		sceKernelGetMemBlockBase(blk, &res);
#ifdef VITAGL_SAMPLE_REAL_PORT
		// Real VitaGL: libgxm is initialized by real VitaGL, so map the decoded-frame buffer
		// with the public GXM API exactly like the official sample (see SCE gxm/memory.h).
		const int mapResult = (int)sceGxmMapMemory(res, size,
			SCE_GXM_MEMORY_ATTRIB_READ | SCE_GXM_MEMORY_ATTRIB_WRITE);
		if (mapResult != SCE_OK)
		{
			printf("video_playback: sceGxmMapMemory failed (cpu=0x%08X size=%u err=0x%08X)\n",
				(unsigned)(uintptr_t)res, (unsigned)size, (unsigned)mapResult);
		}
#else
		// sgxl: map the decoded-frame buffer into the GPU address space through sgxl (the direct
		// PVR/SGX driver path, PVRSRVMapMemoryToGpu). The texture then samples AvPlayer's
		// buffer directly with zero copy; real libgxm is never initialized.
		uint32_t gpuAddress = 0u;
		if (!sgxlMapMemoryToGpu(res, size, &gpuAddress))
		{
			printf("video_playback: sgxlMapMemoryToGpu failed (cpu=0x%08X size=%u)\n",
				(unsigned)(uintptr_t)res, (unsigned)size);
		}
#endif
		return res;
	}

	void free_for_gpu(void *p, void *addr)
	{
		(void)p;
		glFinish();
#ifdef VITAGL_SAMPLE_REAL_PORT
		SceUID blk = sceKernelFindMemBlockByAddr(addr, 0);
		sceGxmUnmapMemory(addr);
#else
		sgxlUnmapMemoryFromGpu(addr);
		SceUID blk = sceKernelFindMemBlockByAddr(addr, 0);
#endif
		if (blk >= 0)
		{
			sceKernelFreeMemBlock(blk);
		}
	}

	int audio_thread(SceSize args, void *argp)
	{
		(void)args;
		(void)argp;
		g_audioPort = sceAudioOutOpenPort(SCE_AUDIO_OUT_PORT_TYPE_MAIN, 1024, 48000,
			SCE_AUDIO_OUT_PARAM_FORMAT_S16_STEREO);
		while (g_playerState != PLAYER_INACTIVE)
		{
			if (g_player != 0 && sceAvPlayerIsActive(g_player))
			{
				SceAvPlayerFrameInfo frame;
				memset(&frame, 0, sizeof(frame));
				if (sceAvPlayerGetAudioData(g_player, &frame))
				{
					if (g_audioPort >= 0)
					{
						sceAudioOutSetConfig(g_audioPort, 1024,
							frame.details.audio.sampleRate,
							frame.details.audio.channelCount == 1
								? SCE_AUDIO_OUT_PARAM_FORMAT_S16_MONO : SCE_AUDIO_OUT_PARAM_FORMAT_S16_STEREO);
						sceAudioOutOutput(g_audioPort, frame.pData);
					}
				}
				else
				{
					sceKernelDelayThread(1000);
				}
			}
			else
			{
				sceKernelDelayThread(1000);
			}
		}
		if (g_audioPort >= 0)
		{
			sceAudioOutReleasePort(g_audioPort);
			g_audioPort = -1;
		}
		return sceKernelExitDeleteThread(0);
	}

	void bindFrameToGxmView(int idx, const SceAvPlayerFrameInfo &frame)
	{
		if (g_frameViews[idx] == 0 || frame.pData == 0 || frame.details.video.width == 0 ||
			frame.details.video.height == 0)
		{
			return;
		}
		sceGxmTextureInitLinear(g_frameViews[idx], frame.pData,
			SCE_GXM_TEXTURE_FORMAT_YVU420P2_CSC1, frame.details.video.width,
			frame.details.video.height, 0);
		sceGxmTextureSetMinFilter(g_frameViews[idx], SCE_GXM_TEXTURE_FILTER_LINEAR);
		sceGxmTextureSetMagFilter(g_frameViews[idx], SCE_GXM_TEXTURE_FILTER_LINEAR);
		static int s_bindLogs = 0;
		if (s_bindLogs < 3)
		{
			s_bindLogs++;
			printf("video_playback: frame %dx%d pData=0x%08X words=%08X %08X %08X %08X\n",
				(int)frame.details.video.width, (int)frame.details.video.height,
				(unsigned)(uintptr_t)frame.pData, g_frameViews[idx]->controlWords[0],
				g_frameViews[idx]->controlWords[1], g_frameViews[idx]->controlWords[2],
				g_frameViews[idx]->controlWords[3]);
			fflush(stdout);
		}
	}

} // namespace

extern "C" int sample_video_playback_init(void)
{
	g_captureMode = sample_capture_active() != 0;
	vglInitWithCustomThreshold(0, SCREEN_W, SCREEN_H, 4 * 1024 * 1024, 0,
		32 * 1024 * 1024, 0, SCE_GXM_MULTISAMPLE_NONE);
	if (sceSysmoduleLoadModule(SCE_SYSMODULE_AVPLAYER) < 0)
	{
		printf("video_playback: sceSysmoduleLoadModule(AVPLAYER) failed\n");
		return 1;
	}
	SceAvPlayerInitData playerInit;
	memset(&playerInit, 0, sizeof(playerInit));
	playerInit.memoryReplacement.allocate = alloc_for_cpu;
	playerInit.memoryReplacement.deallocate = free_for_cpu;
	playerInit.memoryReplacement.allocateTexture = alloc_for_gpu;
	playerInit.memoryReplacement.deallocateTexture = free_for_gpu;
	playerInit.basePriority = 0xA0;
	playerInit.numOutputVideoFrameBuffers = VIDEO_BUFFERS;
	playerInit.autoStart = GL_TRUE;
	g_player = sceAvPlayerInit(&playerInit);
	if (g_player == 0)
	{
		printf("video_playback: sceAvPlayerInit failed\n");
		return 1;
	}
	g_playerState = PLAYER_ACTIVE;

	glGenTextures(VIDEO_BUFFERS, g_frameTextures);
	for (int i = 0; i < VIDEO_BUFFERS; i++)
	{
		glBindTexture(GL_TEXTURE_2D, g_frameTextures[i]);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
		g_frameViews[i] = vglGetGxmTexture(GL_TEXTURE_2D);
		if (g_frameViews[i] == 0)
		{
			printf("video_playback: vglGetGxmTexture returned NULL\n");
			return 1;
		}
		vglFree(vglGetTexDataPointer(GL_TEXTURE_2D));
	}

	g_drawAttributes = (float *)malloc(sizeof(float) * 22);
	if (g_drawAttributes == 0)
	{
		printf("video_playback: out of memory for attributes\n");
		return 1;
	}
	g_drawAttributes[0] = 0.0f;
	g_drawAttributes[1] = 0.0f;
	g_drawAttributes[2] = 0.0f;
	g_drawAttributes[3] = 960.0f;
	g_drawAttributes[4] = 0.0f;
	g_drawAttributes[5] = 0.0f;
	g_drawAttributes[6] = 0.0f;
	g_drawAttributes[7] = 544.0f;
	g_drawAttributes[8] = 0.0f;
	g_drawAttributes[9] = 960.0f;
	g_drawAttributes[10] = 544.0f;
	g_drawAttributes[11] = 0.0f;
	vglVertexPointerMapped(3, g_drawAttributes);
	g_drawAttributes[12] = 0.0f;
	g_drawAttributes[13] = 0.0f;
	g_drawAttributes[14] = 1.0f;
	g_drawAttributes[15] = 0.0f;
	g_drawAttributes[16] = 0.0f;
	g_drawAttributes[17] = 1.0f;
	g_drawAttributes[18] = 1.0f;
	g_drawAttributes[19] = 1.0f;
	vglTexCoordPointerMapped(&g_drawAttributes[12]);
	g_drawIndices = (uint16_t *)&g_drawAttributes[20];
	g_drawIndices[0] = 0;
	g_drawIndices[1] = 1;
	g_drawIndices[2] = 2;
	g_drawIndices[3] = 3;
	vglIndexPointerMapped(g_drawIndices);

	glEnable(GL_TEXTURE_2D);
	glEnableClientState(GL_VERTEX_ARRAY);
	glEnableClientState(GL_TEXTURE_COORD_ARRAY);
	glDisableClientState(GL_COLOR_ARRAY);
	glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);

	g_audioThread = sceKernelCreateThread("video audio playback", audio_thread,
		0x10000100 - 10, 0x4000, 0, 0, NULL);
	if (g_audioThread >= 0)
	{
		sceKernelStartThread(g_audioThread, 0, NULL);
	}

	if (sceAvPlayerAddSource(g_player,
		"ux0:data/sgxl_samples/video_playback/video.mp4") < 0)
	{
		printf("video_playback: sceAvPlayerAddSource failed\n");
		return 1;
	}
	sceAvPlayerSetLooping(g_player, GL_TRUE);

	// Wait (bounded) for the first decoded video frame before the harness frame window.
	int decoded = GL_FALSE;
	for (int attempt = 0; attempt < 2000 && !decoded; attempt++)
	{
		if (sceAvPlayerGetVideoData(g_player, &g_playerFrame))
		{
			g_frameIndex = (g_frameIndex + 1) % VIDEO_BUFFERS;
			bindFrameToGxmView(g_frameIndex, g_playerFrame);
			decoded = GL_TRUE;
			g_firstFrameDecoded = 1;
		}
		else
		{
			sceKernelDelayThread(5000);
		}
	}
	if (!decoded)
	{
		printf("video_playback: timed out waiting for first decoded frame\n");
		return 1;
	}
	if (g_captureMode)
	{
		// Deterministic capture: freeze on the first decoded frame. Pause the player (the
		// sample's paused state keeps rendering the last decoded frame) and never call
		// sceAvPlayerGetVideoData / advance g_frameIndex again, so frames 1 and 40 are
		// identical. Normal playback is untouched.
		sceAvPlayerPause(g_player);
		g_playerState = PLAYER_PAUSED;
		printf("video_playback: capture mode (frozen on first decoded frame, player paused)\n");
		fflush(stdout);
	}
	return 0;
}

extern "C" void sample_video_playback_frame(void)
{
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glOrthof(0, SCREEN_W, SCREEN_H, 0, -1, 1);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();

	SceCtrlData pad;
	memset(&pad, 0, sizeof(pad));
	if (g_captureMode)
	{
		// Pin a neutral pad so CROSS cannot resume playback during capture.
		pad.buttons = 0u;
		pad.lx = 127u;
		pad.ly = 127u;
		pad.rx = 127u;
		pad.ry = 127u;
	}
	else if (sceCtrlPeekBufferPositive(0, &pad, 1) > 0)
	{
		static uint32_t oldpad = 0;
		if (pad.buttons & SCE_CTRL_CROSS && !(oldpad & SCE_CTRL_CROSS))
		{
			if (g_playerState != PLAYER_PAUSED)
			{
				sceAvPlayerPause(g_player);
				g_playerState = PLAYER_PAUSED;
			}
			else
			{
				sceAvPlayerResume(g_player);
				g_playerState = PLAYER_ACTIVE;
			}
		}
		oldpad = pad.buttons;
	}

	// Capture mode keeps the frame decoded during init: do not advance the video decode /
	// frame index after init.
	if (!g_captureMode && g_playerState == PLAYER_ACTIVE && g_player != 0 &&
		sceAvPlayerIsActive(g_player))
	{
		SceAvPlayerFrameInfo frame;
		memset(&frame, 0, sizeof(frame));
		if (sceAvPlayerGetVideoData(g_player, &frame))
		{
			g_frameIndex = (g_frameIndex + 1) % VIDEO_BUFFERS;
			g_playerFrame = frame;
			bindFrameToGxmView(g_frameIndex, g_playerFrame);
			g_firstFrameDecoded = 1;
		}
	}

	if (g_firstFrameDecoded)
	{
		glBindTexture(GL_TEXTURE_2D, g_frameTextures[g_frameIndex]);
		vglDrawObjects(GL_TRIANGLE_STRIP, 4);
	}
	vglSwapBuffers(GL_FALSE);
	static int s_frameNo = 0;
	s_frameNo++;
	if (s_frameNo == 650 || s_frameNo == 699)
	{
		static uint8_t pixels[SCREEN_W * SCREEN_H * 4];
		memset(pixels, 0, sizeof(pixels));
		glReadPixels(0, 0, SCREEN_W, SCREEN_H, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
		uint32_t nonBlack = 0u, sumR = 0u, sumG = 0u, sumB = 0u;
		for (uint32_t i = 0; i < SCREEN_W * SCREEN_H; i++)
		{
			const uint32_t r = pixels[i * 4u + 0u], g = pixels[i * 4u + 1u], b = pixels[i * 4u + 2u];
			if (r + g + b > 24u)
			{
				nonBlack++;
			}
			sumR += r; sumG += g; sumB += b;
		}
		const uint32_t total = SCREEN_W * SCREEN_H;
		const uint32_t centre = ((SCREEN_H / 2u) * SCREEN_W + SCREEN_W / 2u) * 4u;
		printf("video_playback: frame %d nonBlack=%u/%u avg=%u,%u,%u centre=%u,%u,%u\n",
			s_frameNo, (unsigned)nonBlack, (unsigned)total, (unsigned)(sumR / total),
			(unsigned)(sumG / total), (unsigned)(sumB / total), pixels[centre],
			pixels[centre + 1u], pixels[centre + 2u]);
		fflush(stdout);
	}
}

extern "C" void sample_video_playback_shutdown(void)
{
	g_playerState = PLAYER_INACTIVE;
	if (g_player != 0)
	{
		sceAvPlayerStop(g_player);
		sceAvPlayerClose(g_player);
		g_player = 0;
	}
	// Give the audio thread a moment to observe PLAYER_INACTIVE and exit.
	for (int i = 0; i < 20; i++)
	{
		sceKernelDelayThread(1000);
	}
	if (g_drawAttributes != 0)
	{
		free(g_drawAttributes);
		g_drawAttributes = 0;
	}
}
