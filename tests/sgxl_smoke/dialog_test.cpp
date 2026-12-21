// Native sgxl message dialog API + rendering test.
//
// Triggered by ux0:data/sgxl_dialog_test.txt. Runs a sequence of dialogs, checks the API state
// machine/results and writes raw display dumps ux0:data/dialog_test_<name>.raw so the
// center panel, text, buttons and progress bar can be inspected offline. Every frame draws a
// bright application background first; the dialog is rendered at present time and must cover
// the center while leaving the background border visible (always-on-top check).

#include "dialog_test.h"
#include "test_app.h"

#include <display.h>
#include <ctrl.h>
#include <kernel.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sgxl.h>
#include <vitaGL.h>

namespace
{
	int s_pass = 0;
	int s_fail = 0;

	void check(sgt::Logger &log, bool condition, const char *name)
	{
		if (condition)
		{
			s_pass++;
			log.info("DIALOG_TEST PASS %s", name);
		}
		else
		{
			s_fail++;
			log.error("DIALOG_TEST FAIL %s", name);
		}
	}

	void initParam(SceMsgDialogParam &param)
	{
		memset(&param, 0, sizeof(param));
		param.sdkVersion = SCE_PSP2_SDK_VERSION;
		_sceCommonDialogSetMagicNumber(&param.commonParam);
	}

	void drawBackground()
	{
		glViewport(0, 0, 960, 544);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_SCISSOR_TEST);
		glDisable(GL_TEXTURE_2D);
		glDisable(GL_LIGHTING);
		glDisable(GL_BLEND);
		glClearColor(0.10f, 0.28f, 0.16f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT);
		glMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		glOrthof(0.0f, 960.0f, 544.0f, 0.0f, -1.0f, 1.0f);
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		glBegin(GL_QUADS);
		// Bright border bands + diagonal checker so any ordering bug (dialog behind the
		// application frame) is immediately obvious in the dumps.
		glColor4f(1.0f, 0.72f, 0.12f, 1.0f);
		glVertex2f(0.0f, 0.0f); glVertex2f(960.0f, 0.0f);
		glVertex2f(960.0f, 46.0f); glVertex2f(0.0f, 46.0f);
		glColor4f(0.92f, 0.22f, 0.24f, 1.0f);
		glVertex2f(0.0f, 498.0f); glVertex2f(960.0f, 498.0f);
		glVertex2f(960.0f, 544.0f); glVertex2f(0.0f, 544.0f);
		glColor4f(0.20f, 0.52f, 1.0f, 1.0f);
		glVertex2f(0.0f, 46.0f); glVertex2f(40.0f, 46.0f);
		glVertex2f(40.0f, 498.0f); glVertex2f(0.0f, 498.0f);
		glColor4f(0.72f, 0.28f, 0.92f, 1.0f);
		glVertex2f(920.0f, 46.0f); glVertex2f(960.0f, 46.0f);
		glVertex2f(960.0f, 498.0f); glVertex2f(920.0f, 498.0f);
		for (int i = 0; i < 6; i++)
		{
			const float x = 60.0f + (float)i * 140.0f;
			glColor4f((i & 1) ? 0.65f : 0.25f, 0.45f, (i & 1) ? 0.30f : 0.65f, 1.0f);
			glVertex2f(x, 46.0f); glVertex2f(x + 100.0f, 46.0f);
			glVertex2f(x + 100.0f, 110.0f); glVertex2f(x, 110.0f);
			glVertex2f(x, 430.0f); glVertex2f(x + 100.0f, 430.0f);
			glVertex2f(x + 100.0f, 498.0f); glVertex2f(x, 498.0f);
		}
		glEnd();
	}

	void presentFrames(sgt::Logger &log, int frames, const char *tag)
	{
		for (int i = 0; i < frames; i++)
		{
			drawBackground();
			vglSwapBuffers(GL_FALSE);
		}
		if (tag != 0 && tag[0] != '\0')
		{
			glFinish();
			sceDisplayWaitVblankStartMulti(1);
			SceDisplayFrameBuf fb;
			memset(&fb, 0, sizeof(fb));
			fb.size = sizeof(fb);
			const int rc = sceDisplayGetFrameBuf(&fb, SCE_DISPLAY_UPDATETIMING_NEXTVSYNC);
			if (rc < 0 || fb.base == 0 || fb.pixelformat != SCE_DISPLAY_PIXELFORMAT_A8B8G8R8 ||
				fb.width == 0 || fb.height == 0 || fb.pitch < fb.width ||
				fb.width > 2048u || fb.height > 1200u)
			{
				s_fail++;
				log.error("DIALOG_TEST FAIL capture_%s (display read rc=%d)", tag, rc);
				return;
			}
			char path[160];
			snprintf(path, sizeof(path), "ux0:data/dialog_test_%s.raw", tag);
			FILE *out = fopen(path, "wb");
			if (out == 0)
			{
				s_fail++;
				log.error("DIALOG_TEST FAIL capture_%s (fopen %s)", tag, path);
				return;
			}
			const uint32_t stride = fb.pitch * 4u;
			for (uint32_t y = 0u; y < fb.height; y++)
			{
				fwrite((const uint8_t *)fb.base + (size_t)y * stride, 1,
					(size_t)fb.width * 4u, out);
			}
			fclose(out);
			const uint8_t *base = (const uint8_t *)fb.base;
			const uint32_t cx = fb.width / 2u;
			const uint32_t cy = fb.height / 2u;
			const uint32_t center = base[(size_t)cy * stride + (size_t)cx * 4u + 1u] |
				((uint32_t)base[(size_t)cy * stride + (size_t)cx * 4u + 2u] << 8u);
			const uint32_t corner = base[10u * stride + 10u * 4u + 1u] |
				((uint32_t)base[10u * stride + 10u * 4u + 2u] << 8u);
			log.info("DIALOG_TEST CAPTURE %s path=%s %ux%u center_gb=0x%04X corner_gb=0x%04X",
				tag, path, (unsigned)fb.width, (unsigned)fb.height,
				(unsigned)center, (unsigned)corner);
		}
	}

	SceMsgDialogParam makeUserParam(SceMsgDialogUserMessageParam &user,
		SceMsgDialogButtonsParam &buttons, const char *message,
		SceMsgDialogButtonType buttonType)
	{
		SceMsgDialogParam param;
		initParam(param);
		memset(&user, 0, sizeof(user));
		memset(&buttons, 0, sizeof(buttons));
		user.buttonType = buttonType;
		user.msg = (const SceChar8 *)message;
		if (buttonType == SCE_MSG_DIALOG_BUTTON_TYPE_3BUTTONS)
		{
			buttons.msg1 = (const SceChar8 *)"Retry";
			buttons.msg2 = (const SceChar8 *)"Skip";
			buttons.msg3 = (const SceChar8 *)"Abort Protocol";
			user.buttonParam = &buttons;
		}
		param.mode = SCE_MSG_DIALOG_MODE_USER_MSG;
		param.userMsgParam = &user;
		return param;
	}

	SceMsgDialogParam makeProgressParam(SceMsgDialogProgressBarParam &bar,
		SceMsgDialogSystemMessageParam &sys, const char *message, SceInt32 sysType)
	{
		SceMsgDialogParam param;
		initParam(param);
		memset(&bar, 0, sizeof(bar));
		memset(&sys, 0, sizeof(sys));
		bar.barType = SCE_MSG_DIALOG_PROGRESSBAR_TYPE_PERCENTAGE;
		bar.sysMsgParam.sysMsgType = sysType;
		bar.msg = (const SceChar8 *)message;
		sys.sysMsgType = sysType;
		param.mode = SCE_MSG_DIALOG_MODE_PROGRESS_BAR;
		param.progBarParam = &bar;
		return param;
	}

	void runUserAndErrorModes(sgt::Logger &log)
	{
		SceMsgDialogResult result;
		SceInt32 rc = 0;

		// ---- USER_MSG / OK ------------------------------------------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"This is a sgxl message dialog.\nIt is drawn on top of the application frame.",
				SCE_MSG_DIALOG_BUTTON_TYPE_OK);
			rc = sgxlMsgDialogInit(&param);
			check(log, rc == SCE_OK, "user_ok_init");
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_RUNNING,
				"user_ok_running");
			check(log, sgxlMsgDialogInit(&param) == SCE_COMMON_DIALOG_ERROR_BUSY,
				"user_ok_busy");
			check(log, sgxlMsgDialogTerm() == SCE_COMMON_DIALOG_ERROR_NOT_FINISHED,
				"user_ok_term_running");
			memset(&result, 0, sizeof(result));
			check(log, sgxlMsgDialogGetResult(&result) == SCE_COMMON_DIALOG_ERROR_NOT_FINISHED,
				"user_ok_getresult_running");
			check(log, sgxlMsgDialogProgressBarSetValue(
				SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT, 10u) ==
				SCE_COMMON_DIALOG_ERROR_NOT_SUPPORTED, "user_ok_progress_not_supported");
			presentFrames(log, 4, "user_ok");
			check(log, sgxlMsgDialogClose() == SCE_OK, "user_ok_close");
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_FINISHED,
				"user_ok_finished");
			memset(&result, 0, sizeof(result));
			result.reserved[0] = 1;
			check(log, sgxlMsgDialogGetResult(&result) == SCE_MSG_DIALOG_ERROR_PARAM,
				"user_ok_getresult_reserved");
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.mode == SCE_MSG_DIALOG_MODE_USER_MSG &&
				result.result == SCE_COMMON_DIALOG_RESULT_OK &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_INVALID, "user_ok_result");
			check(log, sgxlMsgDialogClose() == SCE_COMMON_DIALOG_ERROR_NOT_RUNNING,
				"user_ok_close_twice");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "user_ok_term");
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_NONE,
				"user_ok_none");
		}

		// ---- USER_MSG / YESNO (abort result) ------------------------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Apply the new configuration?", SCE_MSG_DIALOG_BUTTON_TYPE_YESNO);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "user_yesno_init");
			presentFrames(log, 4, "user_yesno");
			check(log, sgxlMsgDialogAbort() == SCE_OK, "user_yesno_abort");
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_ABORTED &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_INVALID, "user_yesno_aborted_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "user_yesno_term");
		}

		// ---- USER_MSG / 3BUTTONS with custom labels -----------------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"The transfer stopped unexpectedly.", SCE_MSG_DIALOG_BUTTON_TYPE_3BUTTONS);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "user_3buttons_init");
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_RUNNING,
				"user_3buttons_running");
			presentFrames(log, 4, "user_3buttons");
			check(log, sgxlMsgDialogAbort() == SCE_OK, "user_3buttons_abort");
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_ABORTED,
				"user_3buttons_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "user_3buttons_term");
		}

		// ---- USER_MSG / OK_CANCEL ------------------------------------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Save the changes before leaving?\nUnsaved changes will be lost.",
				SCE_MSG_DIALOG_BUTTON_TYPE_OK_CANCEL);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "user_ok_cancel_init");
			presentFrames(log, 4, "user_ok_cancel");
			check(log, sgxlMsgDialogClose() == SCE_OK, "user_ok_cancel_close");
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_OK,
				"user_ok_cancel_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "user_ok_cancel_term");
		}

		// ---- USER_MSG / NONE (only Close/Abort can finish) ----------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Please wait while the data is verified.", SCE_MSG_DIALOG_BUTTON_TYPE_NONE);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "user_none_init");
			presentFrames(log, 4, "user_none");
			check(log, sgxlMsgDialogClose() == SCE_OK, "user_none_close");
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_OK &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_INVALID, "user_none_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "user_none_term");
		}

		// ---- USER_MSG / CANCEL (single cancel button) ----------------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Cancel the pending operation?", SCE_MSG_DIALOG_BUTTON_TYPE_CANCEL);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "user_cancel_init");
			presentFrames(log, 4, "user_cancel");
			check(log, sgxlMsgDialogClose() == SCE_OK, "user_cancel_close");
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_OK,
				"user_cancel_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "user_cancel_term");
		}

		// ---- dimmer + long wrapped message ---------------------------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"A long message verifies automatic word wrapping inside the sgxl message dialog. "
				"It should break across several centered lines without overflowing the panel. "
				"Additional text beyond the available height is truncated with an ellipsis so the "
				"dialog always remains on screen.",
				SCE_MSG_DIALOG_BUTTON_TYPE_OK);
			SceCommonDialogColor dimmer;
			memset(&dimmer, 0, sizeof(dimmer));
			dimmer.a = 160u; // translucent black dimmer behind the panel
			param.commonParam.dimmerColor = &dimmer;
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "user_long_init");
			presentFrames(log, 4, "user_long");
			check(log, sgxlMsgDialogClose() == SCE_OK, "user_long_close");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "user_long_term");
		}

		// ---- SYSTEM_MSG / WAIT_CANCEL -------------------------------------------
		{
			SceMsgDialogSystemMessageParam sys;
			SceMsgDialogParam param;
			initParam(param);
			memset(&sys, 0, sizeof(sys));
			sys.sysMsgType = SCE_MSG_DIALOG_SYSMSG_TYPE_WAIT_CANCEL;
			param.mode = SCE_MSG_DIALOG_MODE_SYSTEM_MSG;
			param.sysMsgParam = &sys;
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "system_wait_cancel_init");
			presentFrames(log, 4, "system_wait_cancel");
			check(log, sgxlMsgDialogAbort() == SCE_OK, "system_wait_cancel_abort");
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_ABORTED,
				"system_wait_cancel_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "system_wait_cancel_term");
		}

		// ---- ERROR_CODE ----------------------------------------------------------
		{
			SceMsgDialogErrorCodeParam err;
			SceMsgDialogParam param;
			initParam(param);
			memset(&err, 0, sizeof(err));
			err.errorCode = (SceInt32)0x80100A01;
			param.mode = SCE_MSG_DIALOG_MODE_ERROR_CODE;
			param.errorCodeParam = &err;
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "error_code_init");
			presentFrames(log, 4, "error_code");
			check(log, sgxlMsgDialogClose() == SCE_OK, "error_code_close");
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.mode == SCE_MSG_DIALOG_MODE_ERROR_CODE &&
				result.result == SCE_COMMON_DIALOG_RESULT_OK, "error_code_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "error_code_term");
		}

		// ---- PROGRESS_BAR (user message, percentage/bar message) -----------------
		{
			SceMsgDialogProgressBarParam bar;
			SceMsgDialogSystemMessageParam sys;
			SceMsgDialogParam param = makeProgressParam(bar, sys,
				"Installing package data...", SCE_MSG_DIALOG_SYSMSG_TYPE_INVALID);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "progress_init");
			check(log, sgxlMsgDialogProgressBarSetValue(
				SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT, 42u) == SCE_OK,
				"progress_set_value");
			check(log, sgxlMsgDialogProgressBarSetMsg(
				SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT, "42 of 100 files") == SCE_OK,
				"progress_set_msg");
			check(log, sgxlMsgDialogProgressBarInc(
				SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT, 13u) == SCE_OK,
				"progress_inc");
			check(log, sgxlMsgDialogProgressBarSetValue(
				(SceMsgDialogProgressBarTarget)7, 10u) == SCE_MSG_DIALOG_ERROR_PARAM,
				"progress_bad_target");
			presentFrames(log, 4, "progress");
			check(log, sgxlMsgDialogClose() == SCE_OK, "progress_close");
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.mode == SCE_MSG_DIALOG_MODE_PROGRESS_BAR &&
				result.result == SCE_COMMON_DIALOG_RESULT_OK, "progress_result");
			check(log, sgxlMsgDialogProgressBarSetValue(
				SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT, 10u) ==
				SCE_COMMON_DIALOG_ERROR_NOT_RUNNING, "progress_not_running");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "progress_term");
		}

		// ---- PROGRESS_BAR with WAIT_CANCEL (Cancel button) ----------------------
		{
			SceMsgDialogProgressBarParam bar;
			SceMsgDialogSystemMessageParam sys;
			SceMsgDialogParam param = makeProgressParam(bar, sys, 0,
				SCE_MSG_DIALOG_SYSMSG_TYPE_WAIT_CANCEL);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "progress_cancel_init");
			check(log, sgxlMsgDialogProgressBarSetValue(
				SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT, 75u) == SCE_OK,
				"progress_cancel_set_value");
			check(log, sgxlMsgDialogProgressBarSetMsg(
				SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT, "Checking data") == SCE_OK,
				"progress_cancel_set_msg");
			presentFrames(log, 4, "progress_wait_cancel");
			check(log, sgxlMsgDialogClose() == SCE_OK, "progress_cancel_close");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "progress_cancel_term");
		}

		// ---- invalid parameters --------------------------------------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons, 0,
				SCE_MSG_DIALOG_BUTTON_TYPE_OK);
			check(log, sgxlMsgDialogInit(&param) == SCE_MSG_DIALOG_ERROR_PARAM,
				"invalid_user_msg");
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_NONE,
				"invalid_user_msg_none");

			param = makeUserParam(user, buttons, "bgColor must be NULL",
				SCE_MSG_DIALOG_BUTTON_TYPE_OK);
			SceCommonDialogColor bg;
			memset(&bg, 0, sizeof(bg));
			param.commonParam.bgColor = &bg;
			check(log, sgxlMsgDialogInit(&param) == SCE_MSG_DIALOG_ERROR_PARAM,
				"invalid_bg_color");

			param = makeUserParam(user, buttons, "bad mode", SCE_MSG_DIALOG_BUTTON_TYPE_OK);
			param.mode = (SceMsgDialogMode)99;
			check(log, sgxlMsgDialogInit(&param) == SCE_MSG_DIALOG_ERROR_PARAM,
				"invalid_mode");

			param = makeUserParam(user, buttons, "bad buttons",
				SCE_MSG_DIALOG_BUTTON_TYPE_3BUTTONS);
			user.buttonParam = 0;
			check(log, sgxlMsgDialogInit(&param) == SCE_MSG_DIALOG_ERROR_PARAM,
				"invalid_3buttons");
		}
	}

	void runInputTests(sgt::Logger &log)
	{
		SceMsgDialogResult result;
		SceInt32 rc = 0;

		// ---- touch: tap OK button (uses published hit box; also exercises the
		// SGXL_MSG_DIALOG_FLAG_INPUTS_INITIALIZED init flag) -------------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Touch the OK button to continue.", SCE_MSG_DIALOG_BUTTON_TYPE_OK);
			param.flag = SGXL_MSG_DIALOG_FLAG_INPUTS_INITIALIZED;
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "input_flag_init");
			presentFrames(log, 2, 0);
			sgxlMsgDialogDebugTouchButton(0, 1);
			const SceCommonDialogStatus status = sgxlMsgDialogGetStatus();
			check(log, status == SCE_COMMON_DIALOG_STATUS_FINISHED, "touch_ok_finished");
			sgxlMsgDialogDebugClearInput();
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_OK &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_OK, "touch_ok_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "touch_ok_term");
		}

		// ---- touch: tap the second (No / Cancel) button on YESNO -------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Discard the unsaved data?", SCE_MSG_DIALOG_BUTTON_TYPE_YESNO);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "touch_yesno_init");
			presentFrames(log, 2, 0);
			sgxlMsgDialogDebugTouchButton(1, 1);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_FINISHED,
				"touch_yesno_finished");
			sgxlMsgDialogDebugClearInput();
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_OK &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_NO, "touch_yesno_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "touch_yesno_term");
		}

		// ---- touch: tap Cancel on OK_CANCEL -> USER_CANCELED ----------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Close without saving?", SCE_MSG_DIALOG_BUTTON_TYPE_OK_CANCEL);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "touch_cancel_init");
			presentFrames(log, 2, 0);
			sgxlMsgDialogDebugTouchButton(1, 1);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_FINISHED,
				"touch_cancel_finished");
			sgxlMsgDialogDebugClearInput();
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK &&
				result.result == SCE_COMMON_DIALOG_RESULT_USER_CANCELED &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_INVALID, "touch_cancel_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "touch_cancel_term");
		}

		// ---- touch: single Cancel button -> USER_CANCELED -------------------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Touch Cancel to abort.", SCE_MSG_DIALOG_BUTTON_TYPE_CANCEL);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "touch_single_cancel_init");
			presentFrames(log, 2, 0);
			sgxlMsgDialogDebugTouchButton(0, 1);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_FINISHED,
				"touch_single_cancel_finished");
			sgxlMsgDialogDebugClearInput();
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK &&
				result.result == SCE_COMMON_DIALOG_RESULT_USER_CANCELED &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_INVALID,
				"touch_single_cancel_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "touch_single_cancel_term");
		}

		// ---- touch: no buttons (NONE) ignores taps and stays running --------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Touch input cannot close this dialog.", SCE_MSG_DIALOG_BUTTON_TYPE_NONE);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "touch_none_init");
			presentFrames(log, 2, 0);
			sgxlMsgDialogDebugTouchButton(0, 1);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_RUNNING,
				"touch_none_ignored");
			sgxlMsgDialogDebugTouchButton(0, 0);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_RUNNING,
				"touch_none_released");
			sgxlMsgDialogDebugClearInput();
			check(log, sgxlMsgDialogClose() == SCE_OK, "touch_none_close");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "touch_none_term");
		}

		// ---- controller: Cross on YESNO activates the initial (Yes) focus --------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Continue with controller input?", SCE_MSG_DIALOG_BUTTON_TYPE_YESNO);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "pad_yesno_init");
			presentFrames(log, 2, 0);
			sgxlMsgDialogDebugSetController(SCE_CTRL_CROSS);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_FINISHED,
				"pad_yesno_finished");
			sgxlMsgDialogDebugClearInput();
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_OK &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_YES, "pad_yesno_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "pad_yesno_term");
		}

		// ---- controller: Right then Cross on 3 buttons -> BUTTON2 ----------------
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Choose the middle button.", SCE_MSG_DIALOG_BUTTON_TYPE_3BUTTONS);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "pad_3buttons_init");
			presentFrames(log, 2, 0);
			sgxlMsgDialogDebugSetController(SCE_CTRL_RIGHT);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_RUNNING,
				"pad_3buttons_right");
			sgxlMsgDialogDebugSetController(0u);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_RUNNING,
				"pad_3buttons_release");
			sgxlMsgDialogDebugSetController(SCE_CTRL_CROSS);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_FINISHED,
				"pad_3buttons_finished");
			sgxlMsgDialogDebugClearInput();
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_OK &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_BUTTON2, "pad_3buttons_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "pad_3buttons_term");
		}

		// ---- controller: Circle is ignored on 3-button layout; Cross confirms -----
		{
			SceMsgDialogUserMessageParam user;
			SceMsgDialogButtonsParam buttons;
			SceMsgDialogParam param = makeUserParam(user, buttons,
				"Circle must not cancel this 3-button dialog.",
				SCE_MSG_DIALOG_BUTTON_TYPE_3BUTTONS);
			check(log, sgxlMsgDialogInit(&param) == SCE_OK, "pad_3buttons_cancel_init");
			presentFrames(log, 2, 0);
			sgxlMsgDialogDebugSetController(SCE_CTRL_CIRCLE);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_RUNNING,
				"pad_3buttons_circle_ignored");
			sgxlMsgDialogDebugSetController(0u);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_RUNNING,
				"pad_3buttons_cancel_release");
			sgxlMsgDialogDebugSetController(SCE_CTRL_CROSS);
			check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_FINISHED,
				"pad_3buttons_circle_finished");
			sgxlMsgDialogDebugClearInput();
			memset(&result, 0, sizeof(result));
			rc = sgxlMsgDialogGetResult(&result);
			check(log, rc == SCE_OK && result.result == SCE_COMMON_DIALOG_RESULT_OK &&
				result.buttonId == SCE_MSG_DIALOG_BUTTON_ID_BUTTON1,
				"pad_3buttons_circle_result");
			check(log, sgxlMsgDialogTerm() == SCE_OK, "pad_3buttons_cancel_term");
		}
	}

	void runInitialChecks(sgt::Logger &log)
	{
		SceMsgDialogResult result;
		memset(&result, 0, sizeof(result));
		check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_NONE,
			"initial_none");
		check(log, sgxlMsgDialogTerm() == SCE_COMMON_DIALOG_ERROR_NOT_IN_USE,
			"initial_term_not_in_use");
		check(log, sgxlMsgDialogAbort() == SCE_COMMON_DIALOG_ERROR_NOT_IN_USE,
			"initial_abort_not_in_use");
		check(log, sgxlMsgDialogGetResult(&result) == SCE_COMMON_DIALOG_ERROR_NOT_FINISHED,
			"initial_result_not_finished");
		check(log, sgxlMsgDialogInit(0) == SCE_COMMON_DIALOG_ERROR_NULL,
			"initial_init_null");
		check(log, sgxlMsgDialogProgressBarSetValue(
			SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT, 1u) ==
			SCE_COMMON_DIALOG_ERROR_NOT_RUNNING, "initial_progress_not_running");
	}
}

void runDialogTest(sgt::Logger &log)
{
	s_pass = 0;
	s_fail = 0;
	log.info("DIALOG_TEST BEGIN (native sgxl message dialog)");

	const GLboolean initResult = vglInitExtended(0, 960, 544, 0x1000000,
		(SceGxmMultisampleMode)0);
	check(log, initResult != GL_FALSE, "init");
	if (initResult == GL_FALSE)
	{
		log.error("DIALOG_TEST DONE (FAIL) pass=%d fail=%d", s_pass, s_fail);
		return;
	}
	vglWaitVblankStart(GL_FALSE);

	runInitialChecks(log);
	runUserAndErrorModes(log);
	runInputTests(log);

	check(log, sgxlMsgDialogGetStatus() == SCE_COMMON_DIALOG_STATUS_NONE, "final_none");
	sgxlTerminate();
	log.info("DIALOG_TEST DONE (%s) pass=%d fail=%d", (s_fail == 0) ? "PASS" : "FAIL",
		s_pass, s_fail);
}
