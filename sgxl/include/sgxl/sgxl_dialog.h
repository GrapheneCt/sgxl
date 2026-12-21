/*
 * sgxl_dialog.h - native sgxl message dialog API.
 *
 * A small, self-contained SceMsgDialog-style message dialog that renders on top of the
 * application's frame through the sgxl FFP/GL path. It does NOT use libgxm, PAF, or the
 * system SceCommonDialog module: the renderer is part of sgxl.suprx and draws the overlay
 * automatically when Library::present() runs while a dialog is active. There is no update
 * function to call.
 *
 * The parameter/result structs and all enums/constants are the official SDK types from
 * <message_dialog.h>, so existing SceMsgDialog setup code can be reused by replacing only
 * the function prefix (sceMsgDialog* -> sgxlMsgDialog*). Unlike the SDK API, parameter
 * validation is synchronous: invalid parameters make sgxlMsgDialogInit() return
 * SCE_MSG_DIALOG_ERROR_PARAM directly.
 *
 * Supported modes:
 *   - SCE_MSG_DIALOG_MODE_USER_MSG   (OK, YESNO, NONE, OK_CANCEL, CANCEL, 3BUTTONS)
 *   - SCE_MSG_DIALOG_MODE_SYSTEM_MSG (common system message types)
 *   - SCE_MSG_DIALOG_MODE_ERROR_CODE
 *   - SCE_MSG_DIALOG_MODE_PROGRESS_BAR (SetValue / Inc / SetMsg)
 *
 * Input initialisation: set SGXL_MSG_DIALOG_FLAG_INPUTS_INITIALIZED in param->flag when the
 * application already initialised controller/touch input; otherwise sgxl starts touch
 * sampling itself and ignores failures. Controller reads never change the app's sampling
 * mode.
 *
 * Input (while the dialog is running):
 *   - Controller: D-pad Left/Right moves the focus, Cross/Start activates the focused
 *     button, Circle cancels (except for the 3-button user layout, whose buttons are
 *     activated by Cross).
 *   - Front touch panel (PS Vita): tapping a button activates that button directly; a tap
 *     outside the buttons is ignored. Button hit boxes are published by the renderer each
 *     frame, so touch and controller can be mixed. PS TV has no touch panel; sceTouchPeek
 *     simply reports no touches and controller input remains available.
 *   - Application calls: sgxlMsgDialogClose()/Abort()/Term() also finish the dialog.
 * Text is UTF-8; the built-in font covers ASCII + Latin-1, and unsupported code points
 * render as '?'.
 *
 * Performance: when no dialog is active, Library::present() executes a single non-atomic
 * flag test (a load and a branch) and nothing else; no GL state, allocation, controller
 * polling or font work happens. The font atlas is created lazily on the first frame in
 * which a dialog is actually visible.
 */

#ifndef SGXL_SGXL_DIALOG_H
#define SGXL_SGXL_DIALOG_H

#include "types.h"

/* Official SceMsgDialogParam / SceMsgDialogResult / SceCommonDialogStatus and the
 * SCE_MSG_DIALOG_* / SCE_COMMON_DIALOG_* constants. Header-only: no SceGxm or
 * SceCommonDialog runtime dependency is introduced. */
#include <message_dialog.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Optional bit for SceMsgDialogParam.flag: the application has already initialised the
 * controller/touch input subsystems. sgxlMsgDialogInit() will not change touch sampling
 * state (it still reads controller and front-touch data through sceCtrlPeekBufferPositive /
 * sceTouchPeek). Without this flag sgxl starts front-panel touch sampling itself and ignores
 * any error (e.g. on PS TV, which has no touch panel). */
#define SGXL_MSG_DIALOG_FLAG_INPUTS_INITIALIZED 0x80000000u

/* Start a message dialog. Returns SCE_OK on success. Immediate errors:
 *   SCE_COMMON_DIALOG_ERROR_NULL          param is NULL
 *   SCE_COMMON_DIALOG_ERROR_BUSY          another dialog has not been terminated yet
 *   SCE_MSG_DIALOG_ERROR_PARAM            invalid mode/parameter fields (synchronous in sgxl)
 *   SCE_COMMON_DIALOG_ERROR_NOT_AVAILABLE if the library cannot allocate dialog state
 * On success the status becomes SCE_COMMON_DIALOG_STATUS_RUNNING. */
SGXL_API SceInt32 sgxlMsgDialogInit(const SceMsgDialogParam *param);

/* Current status: NONE (not in use), RUNNING, or FINISHED (waiting for GetResult/Term). */
SGXL_API SceCommonDialogStatus sgxlMsgDialogGetStatus(void);

/* Request a normal close from the caller. Only valid while RUNNING; result becomes
 * SCE_COMMON_DIALOG_RESULT_OK with buttonId SCE_MSG_DIALOG_BUTTON_ID_INVALID. */
SGXL_API SceInt32 sgxlMsgDialogClose(void);

/* Abort the dialog. Valid any time between Init and Term; result becomes
 * SCE_COMMON_DIALOG_RESULT_ABORTED with buttonId SCE_MSG_DIALOG_BUTTON_ID_INVALID. */
SGXL_API SceInt32 sgxlMsgDialogAbort(void);

/* Copy the result. Only valid while FINISHED. result->reserved must be zero-filled. */
SGXL_API SceInt32 sgxlMsgDialogGetResult(SceMsgDialogResult *result);

/* Finish the dialog call and return to SCE_COMMON_DIALOG_STATUS_NONE. Only valid while
 * FINISHED. */
SGXL_API SceInt32 sgxlMsgDialogTerm(void);

/* Progress bar updates (SCE_MSG_DIALOG_MODE_PROGRESS_BAR only, while RUNNING). */
SGXL_API SceInt32 sgxlMsgDialogProgressBarInc(
	SceMsgDialogProgressBarTarget target, SceUInt32 delta);
SGXL_API SceInt32 sgxlMsgDialogProgressBarSetValue(
	SceMsgDialogProgressBarTarget target, SceUInt32 rate);
SGXL_API SceInt32 sgxlMsgDialogProgressBarSetMsg(
	SceMsgDialogProgressBarTarget target, const SceChar8 *barMsg);

/*
 * Diagnostics for automated tests (not needed by applications). They override the input
 * sources so both controller and touch paths can be exercised on hardware without a touch
 * panel (PS TV). Input polling otherwise reads the real controller / front touch panel.
 */
SGXL_API void sgxlMsgDialogDebugSetController(uint32_t buttons);
SGXL_API void sgxlMsgDialogDebugSetTouch(float normalizedX, float normalizedY, int down);
/* Simulate a touch on the centre of the published hit-box of buttonIndex; down != 0 presses,
 * down == 0 releases. An out-of-range index produces a touch outside all buttons. */
SGXL_API void sgxlMsgDialogDebugTouchButton(int buttonIndex, int down);
/* Restore real controller/touch polling. */
SGXL_API void sgxlMsgDialogDebugClearInput(void);

#ifdef __cplusplus
}
#endif

#endif /* SGXL_SGXL_DIALOG_H */
