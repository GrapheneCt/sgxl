// sgxl native message dialog: state machine (SceMsgDialog-style API) and overlay renderer.
//
// No GXM, PAF or SceCommonDialog runtime is used. The dialog is drawn with the sgxl FFP/GL
// path at present time, after all application draws, so it is always on top. When no dialog
// is active, Library::present() only tests g_renderActive and does no dialog work at all.
//
// The UI is intentionally a compact approximation of the PS Vita message dialog: a centered
// dark rounded panel, a modal dimmer when requested, wrapped centered message text, progress
// bar and a row of buttons with controller focus. Text uses an embedded anti-aliased Segoe UI
// atlas (ASCII + Latin-1; see tools/gen_dialog_font.py and dialog_font.inc).

#include <sgxl/sgxl_dialog.h>

#include "core/dialog.h"
#include "core/library.h"
#include "core/context.h"
#include "utils/dbg.h"
#include "utils/mem.h"

#include <kernel.h>
#include <ctrl.h>
#include <touch.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dialog_font.inc"

namespace sgxl
{
	namespace dialog
	{
		volatile uint32_t g_renderActive = 0u;

		namespace
		{
			static const int kFontRegular = 0;
			static const int kFontSemibold = 1;
			static const int kMaxButtons = 3;
			static const int kMessageCapacity = 512;
			static const int kButtonLabelCapacity = 64;
			static const int kBarMsgCapacity = 512;
			static const int kMaxLines = 14;
			static const int kLineCapacity = 160;

			// ---- state ---------------------------------------------------------------

			struct DialogButton
			{
				char label[kButtonLabelCapacity];
				SceInt32 buttonId;
				uint8_t cancel;
			};

			struct TouchButtonRect
			{
				float x0;
				float y0;
				float x1;
				float y1;
			};

			struct DialogState
			{
				SceCommonDialogStatus status;
				SceMsgDialogMode mode;
				SceInt32 buttonType;
				SceInt32 sysMsgType;
				SceInt32 errorCode;
				SceInt32 result;
				SceMsgDialogButtonId buttonId;
				int buttonCount;
				DialogButton buttons[kMaxButtons];
				int selected;
				char title[64];
				char message[kMessageCapacity];
				char barMsg[kBarMsgCapacity];
				int hasProgress;
				int progressValue;
				int hasDimmer;
				uint8_t dimmer[4];
				uint32_t lastButtons;
				// Normalized (0..1) button rectangles from the most recent drawn frame, used
				// for touch hit testing. Published by drawOverlay() while running.
				TouchButtonRect touchRects[kMaxButtons];
				int touchRectCount;
				int touchWasDown;
			};

			// Zero-initialised static storage: no C++ constructor runs when sgxl loads, so an
			// application that never opens a dialog pays no startup cost for this module.
			static DialogState s_state;
			static volatile uint32_t s_stateLock = 0u;

			// Test-only input overrides (sgxlMsgDialogDebug*); zero = real hardware input.
			static int s_controllerOverride = 0;
			static uint32_t s_controllerOverrideButtons = 0u;
			static int s_touchOverride = 0;
			static int s_touchOverrideDown = 0;
			static float s_touchOverrideX = 0.0f;
			static float s_touchOverrideY = 0.0f;

			// Front-touch sampling state saved by Init when sgxl starts sampling itself (the
			// SGXL_MSG_DIALOG_FLAG_INPUTS_INITIALIZED flag leaves it untouched) and restored
			// by Term.
			static int s_touchSamplingChanged = 0;
			static uint32_t s_touchSamplingPrevious = 0u;

			static inline void lockState()
			{
				while (__sync_lock_test_and_set(&s_stateLock, 1u) != 0u)
				{
				}
			}

			static inline void unlockState()
			{
				// Explicit release store: SNC's __sync_lock_release on a PRX volatile does not
				// reliably clear the lock word. A full barrier + volatile store is the portable
				// release sequence.
				__sync_synchronize();
				s_stateLock = 0u;
			}

			// ---- small utilities -----------------------------------------------------

			static void copyText(char *dst, size_t capacity, const char *src)
			{
				if (dst == 0 || capacity == 0u)
				{
					return;
				}
				if (src == 0)
				{
					dst[0] = '\0';
					return;
				}
				size_t length = strlen(src);
				if (length >= capacity)
				{
					length = capacity - 1u;
				}
				memcpy(dst, src, length);
				dst[length] = '\0';
			}

			static uint32_t readControllerButtons()
			{
				if (s_controllerOverride != 0)
				{
					return s_controllerOverrideButtons;
				}
				SceCtrlData pad;
				memset(&pad, 0, sizeof(pad));
				if (sceCtrlPeekBufferPositive(0, &pad, 1) <= 0)
				{
					return 0u;
				}
				return pad.buttons;
			}

			static void beginTouchSampling()
			{
				uint32_t previous = 0u;
				if (sceTouchGetSamplingState(SCE_TOUCH_PORT_FRONT, &previous) == SCE_OK)
				{
					if (previous == SCE_TOUCH_SAMPLING_STATE_START)
					{
						return; // already running (e.g. app initialised input without the flag)
					}
					if (sceTouchSetSamplingState(SCE_TOUCH_PORT_FRONT,
						SCE_TOUCH_SAMPLING_STATE_START) == SCE_OK)
					{
						s_touchSamplingChanged = 1;
						s_touchSamplingPrevious = previous;
					}
				}
				else if (sceTouchSetSamplingState(SCE_TOUCH_PORT_FRONT,
					SCE_TOUCH_SAMPLING_STATE_START) == SCE_OK)
				{
					// Query failed but setting worked; assume sampling had been stopped.
					s_touchSamplingChanged = 1;
					s_touchSamplingPrevious = SCE_TOUCH_SAMPLING_STATE_STOP;
				}
			}

			static void endTouchSampling()
			{
				if (s_touchSamplingChanged != 0)
				{
					(void)sceTouchSetSamplingState(SCE_TOUCH_PORT_FRONT, s_touchSamplingPrevious);
					s_touchSamplingChanged = 0;
				}
			}

			struct TouchSample
			{
				bool down;
				float nx;
				float ny;
			};

			// Front touch panel sample normalized to 0..1 display coordinates. The touch panel
			// reports the same 1920x1088 (or panel-specific) range that maps linearly onto the
			// 960x544 display. On PS TV (no touch panel) sceTouchPeek reports no touches, so
			// selection gracefully remains controller-only.
			static void readTouchSample(TouchSample &sample)
			{
				sample.down = false;
				sample.nx = 0.0f;
				sample.ny = 0.0f;
				if (s_touchOverride != 0)
				{
					sample.down = (s_touchOverrideDown != 0);
					sample.nx = s_touchOverrideX;
					sample.ny = s_touchOverrideY;
					return;
				}
				SceTouchData touch;
				memset(&touch, 0, sizeof(touch));
				if (sceTouchPeek(SCE_TOUCH_PORT_FRONT, &touch, 1) <= 0 || touch.reportNum == 0u)
				{
					return;
				}
				static int s_panelChecked = 0;
				static int32_t s_minX = 0;
				static int32_t s_minY = 0;
				static int32_t s_rangeX = 1920;
				static int32_t s_rangeY = 1088;
				if (s_panelChecked == 0)
				{
					s_panelChecked = 1;
					SceTouchPanelInfo info;
					memset(&info, 0, sizeof(info));
					if (sceTouchGetPanelInfo(SCE_TOUCH_PORT_FRONT, &info) == SCE_OK &&
						info.maxDispX > info.minDispX && info.maxDispY > info.minDispY)
					{
						s_minX = (int32_t)info.minDispX;
						s_minY = (int32_t)info.minDispY;
						s_rangeX = (int32_t)info.maxDispX - s_minX + 1;
						s_rangeY = (int32_t)info.maxDispY - s_minY + 1;
					}
				}
				float nx = (float)((int32_t)touch.report[0].x - s_minX) / (float)s_rangeX;
				float ny = (float)((int32_t)touch.report[0].y - s_minY) / (float)s_rangeY;
				if (nx < 0.0f) { nx = 0.0f; }
				if (nx > 1.0f) { nx = 1.0f; }
				if (ny < 0.0f) { ny = 0.0f; }
				if (ny > 1.0f) { ny = 1.0f; }
				sample.down = true;
				sample.nx = nx;
				sample.ny = ny;
			}

			static void finishLocked(SceInt32 result, SceMsgDialogButtonId buttonId)
			{
				s_state.result = result;
				s_state.buttonId = buttonId;
				s_state.status = SCE_COMMON_DIALOG_STATUS_FINISHED;
				__sync_synchronize();
				g_renderActive = 0u;
			}

			static void addButtonLocked(const char *label, SceInt32 buttonId, uint8_t cancel)
			{
				if (s_state.buttonCount >= kMaxButtons)
				{
					return;
				}
				DialogButton &button = s_state.buttons[s_state.buttonCount++];
				copyText(button.label, sizeof(button.label), label);
				button.buttonId = buttonId;
				button.cancel = cancel;
			}

			// ---- parameter validation / state build ----------------------------------

			static void setupSystemMessageLocked(SceInt32 type)
			{
				switch (type)
				{
				case SCE_MSG_DIALOG_SYSMSG_TYPE_WAIT:
				case SCE_MSG_DIALOG_SYSMSG_TYPE_WAIT_SMALL:
					copyText(s_state.message, sizeof(s_state.message), "Please wait.");
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_WAIT_CANCEL:
					copyText(s_state.message, sizeof(s_state.message), "Please wait.");
					addButtonLocked("Cancel", SCE_MSG_DIALOG_BUTTON_ID_INVALID, 1u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_NOSPACE:
					copyText(s_state.message, sizeof(s_state.message), "There is not enough free space.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_NOSPACE_CONTINUABLE:
					copyText(s_state.message, sizeof(s_state.message), "There is not enough free space.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_MAGNETIC_CALIBRATION:
					copyText(s_state.message, sizeof(s_state.message),
						"The magnetic sensor needs to be calibrated.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_LOCATION_DATA_OBTAINING:
					copyText(s_state.message, sizeof(s_state.message), "Obtaining location data.");
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_LOCATION_DATA_FAILURE:
				case SCE_MSG_DIALOG_SYSMSG_TYPE_LOCATION_DATA_FAILURE_RETRY:
					copyText(s_state.message, sizeof(s_state.message), "Could not obtain location data.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_PATCH_FOUND:
					copyText(s_state.message, sizeof(s_state.message), "A patch is available.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_TRC_MIC_DISABLED:
				case SCE_MSG_DIALOG_SYSMSG_TYPE_TRC_MIC_DISABLED_CONTINUABLE:
					copyText(s_state.message, sizeof(s_state.message), "The microphone is disabled.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_TRC_WIFI_REQUIRED_OPERATION:
				case SCE_MSG_DIALOG_SYSMSG_TYPE_TRC_WIFI_REQUIRED_APPLICATION:
					copyText(s_state.message, sizeof(s_state.message), "Wi-Fi is required.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_TRC_EMPTY_STORE:
					copyText(s_state.message, sizeof(s_state.message), "The store is empty.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_TRC_PSN_AGE_RESTRICTION:
					copyText(s_state.message, sizeof(s_state.message), "Restricted by age settings.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				case SCE_MSG_DIALOG_SYSMSG_TYPE_TRC_PSN_CHAT_RESTRICTION:
					copyText(s_state.message, sizeof(s_state.message), "Chat is restricted.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				default:
					copyText(s_state.message, sizeof(s_state.message), "System message.");
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				}
			}

			static SceInt32 buildStateLocked(const SceMsgDialogParam *param)
			{
				memset(&s_state, 0, sizeof(s_state));
				s_state.status = SCE_COMMON_DIALOG_STATUS_NONE;
				s_state.buttonId = (SceMsgDialogButtonId)SCE_MSG_DIALOG_BUTTON_ID_INVALID;

				if (param->commonParam.bgColor != 0)
				{
					return SCE_MSG_DIALOG_ERROR_PARAM; // parameter error 102 (same as the SDK)
				}
				if (param->commonParam.dimmerColor != 0)
				{
					s_state.hasDimmer = 1;
					s_state.dimmer[0] = param->commonParam.dimmerColor->r;
					s_state.dimmer[1] = param->commonParam.dimmerColor->g;
					s_state.dimmer[2] = param->commonParam.dimmerColor->b;
					s_state.dimmer[3] = param->commonParam.dimmerColor->a;
				}

				s_state.mode = param->mode;
				switch (param->mode)
				{
				case SCE_MSG_DIALOG_MODE_USER_MSG:
				{
					const SceMsgDialogUserMessageParam *user = param->userMsgParam;
					if (user == 0 || user->msg == 0)
					{
						return SCE_MSG_DIALOG_ERROR_PARAM;
					}
					if (strlen((const char *)user->msg) >= sizeof(s_state.message))
					{
						return SCE_MSG_DIALOG_ERROR_PARAM;
					}
					copyText(s_state.message, sizeof(s_state.message), (const char *)user->msg);
					s_state.buttonType = user->buttonType;
					switch (user->buttonType)
					{
					case SCE_MSG_DIALOG_BUTTON_TYPE_OK:
						if (user->buttonParam != 0) { return SCE_MSG_DIALOG_ERROR_PARAM; }
						addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
						break;
					case SCE_MSG_DIALOG_BUTTON_TYPE_YESNO:
						if (user->buttonParam != 0) { return SCE_MSG_DIALOG_ERROR_PARAM; }
						addButtonLocked("Yes", SCE_MSG_DIALOG_BUTTON_ID_YES, 0u);
						addButtonLocked("No", SCE_MSG_DIALOG_BUTTON_ID_NO, 0u);
						break;
					case SCE_MSG_DIALOG_BUTTON_TYPE_NONE:
						if (user->buttonParam != 0) { return SCE_MSG_DIALOG_ERROR_PARAM; }
						break;
					case SCE_MSG_DIALOG_BUTTON_TYPE_OK_CANCEL:
						if (user->buttonParam != 0) { return SCE_MSG_DIALOG_ERROR_PARAM; }
						addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
						addButtonLocked("Cancel", SCE_MSG_DIALOG_BUTTON_ID_INVALID, 1u);
						break;
					case SCE_MSG_DIALOG_BUTTON_TYPE_CANCEL:
						if (user->buttonParam != 0) { return SCE_MSG_DIALOG_ERROR_PARAM; }
						addButtonLocked("Cancel", SCE_MSG_DIALOG_BUTTON_ID_INVALID, 1u);
						break;
					case SCE_MSG_DIALOG_BUTTON_TYPE_3BUTTONS:
					{
						const SceMsgDialogButtonsParam *bp = user->buttonParam;
						if (bp == 0 || bp->msg1 == 0 || bp->msg2 == 0 || bp->msg3 == 0)
						{
							return SCE_MSG_DIALOG_ERROR_PARAM;
						}
						char labels[3][kButtonLabelCapacity];
						copyText(labels[0], sizeof(labels[0]), (const char *)bp->msg1);
						copyText(labels[1], sizeof(labels[1]), (const char *)bp->msg2);
						copyText(labels[2], sizeof(labels[2]), (const char *)bp->msg3);
						addButtonLocked(labels[0], SCE_MSG_DIALOG_BUTTON_ID_BUTTON1, 0u);
						addButtonLocked(labels[1], SCE_MSG_DIALOG_BUTTON_ID_BUTTON2, 0u);
						addButtonLocked(labels[2], SCE_MSG_DIALOG_BUTTON_ID_BUTTON3, 0u);
						break;
					}
					default:
						return SCE_MSG_DIALOG_ERROR_PARAM;
					}
					break;
				}
				case SCE_MSG_DIALOG_MODE_SYSTEM_MSG:
				{
					const SceMsgDialogSystemMessageParam *sys = param->sysMsgParam;
					if (sys == 0 || sys->sysMsgType == SCE_MSG_DIALOG_SYSMSG_TYPE_INVALID)
					{
						return SCE_MSG_DIALOG_ERROR_PARAM;
					}
					s_state.sysMsgType = sys->sysMsgType;
					setupSystemMessageLocked(sys->sysMsgType);
					break;
				}
				case SCE_MSG_DIALOG_MODE_ERROR_CODE:
				{
					const SceMsgDialogErrorCodeParam *err = param->errorCodeParam;
					if (err == 0)
					{
						return SCE_MSG_DIALOG_ERROR_PARAM;
					}
					s_state.errorCode = err->errorCode;
					copyText(s_state.title, sizeof(s_state.title), "Error");
					snprintf(s_state.message, sizeof(s_state.message),
						"An error has occurred.\nError code: 0x%08X", (uint32_t)err->errorCode);
					addButtonLocked("OK", SCE_MSG_DIALOG_BUTTON_ID_OK, 0u);
					break;
				}
				case SCE_MSG_DIALOG_MODE_PROGRESS_BAR:
				{
					const SceMsgDialogProgressBarParam *bar = param->progBarParam;
					if (bar == 0 || bar->barType != SCE_MSG_DIALOG_PROGRESSBAR_TYPE_PERCENTAGE)
					{
						return SCE_MSG_DIALOG_ERROR_PARAM;
					}
					s_state.sysMsgType = bar->sysMsgParam.sysMsgType;
					s_state.hasProgress = 1;
					s_state.progressValue = 0;
					switch (bar->sysMsgParam.sysMsgType)
					{
					case SCE_MSG_DIALOG_SYSMSG_TYPE_INVALID:
						if (bar->msg == 0 || strlen((const char *)bar->msg) >= sizeof(s_state.message))
						{
							return SCE_MSG_DIALOG_ERROR_PARAM;
						}
						copyText(s_state.message, sizeof(s_state.message), (const char *)bar->msg);
						break;
					case SCE_MSG_DIALOG_SYSMSG_TYPE_WAIT:
					case SCE_MSG_DIALOG_SYSMSG_TYPE_WAIT_SMALL:
						copyText(s_state.message, sizeof(s_state.message), "Please wait.");
						break;
					case SCE_MSG_DIALOG_SYSMSG_TYPE_WAIT_CANCEL:
						copyText(s_state.message, sizeof(s_state.message), "Please wait.");
						addButtonLocked("Cancel", SCE_MSG_DIALOG_BUTTON_ID_INVALID, 1u);
						break;
					default:
						return SCE_MSG_DIALOG_ERROR_PARAM;
					}
					break;
				}
				default:
					return SCE_MSG_DIALOG_ERROR_PARAM;
				}

				if (s_state.buttonCount > 0)
				{
					s_state.selected = 0;
				}
				else
				{
					s_state.selected = -1;
				}
				return SCE_OK;
			}

			// ---- input ---------------------------------------------------------------

			static void activateButtonLocked(int index)
			{
				if (index < 0 || index >= s_state.buttonCount)
				{
					return;
				}
				const DialogButton &button = s_state.buttons[index];
				if (button.cancel != 0u)
				{
					finishLocked(SCE_COMMON_DIALOG_RESULT_USER_CANCELED,
						(SceMsgDialogButtonId)SCE_MSG_DIALOG_BUTTON_ID_INVALID);
				}
				else
				{
					finishLocked(SCE_COMMON_DIALOG_RESULT_OK,
						(SceMsgDialogButtonId)button.buttonId);
				}
			}

			static void applyPressedLocked(uint32_t pressed)
			{
				if (pressed == 0u || s_state.status != SCE_COMMON_DIALOG_STATUS_RUNNING)
				{
					return;
				}
				if ((pressed & (SCE_CTRL_LEFT | SCE_CTRL_RIGHT)) != 0u && s_state.buttonCount > 1)
				{
					int next = s_state.selected;
					if ((pressed & SCE_CTRL_RIGHT) != 0u)
					{
						next = (next + 1) % s_state.buttonCount;
					}
					if ((pressed & SCE_CTRL_LEFT) != 0u)
					{
						next = (next + s_state.buttonCount - 1) % s_state.buttonCount;
					}
					s_state.selected = next;
				}
				if ((pressed & (SCE_CTRL_CROSS | SCE_CTRL_START)) != 0u && s_state.buttonCount > 0)
				{
					activateButtonLocked(s_state.selected);
					return;
				}
				if ((pressed & SCE_CTRL_CIRCLE) != 0u && s_state.buttonCount > 0)
				{
					// The 3-button user layout has no cancel button; every other layout with
					// buttons treats Circle as the dialog cancel operation.
					if (!(s_state.mode == SCE_MSG_DIALOG_MODE_USER_MSG &&
						s_state.buttonType == SCE_MSG_DIALOG_BUTTON_TYPE_3BUTTONS))
					{
						finishLocked(SCE_COMMON_DIALOG_RESULT_USER_CANCELED,
							(SceMsgDialogButtonId)SCE_MSG_DIALOG_BUTTON_ID_INVALID);
					}
				}
			}

			static void pollInput()
			{
				if (g_renderActive == 0u)
				{
					return;
				}
				const uint32_t buttons = readControllerButtons();
				TouchSample touch;
				readTouchSample(touch);
				lockState();
				if (s_state.status == SCE_COMMON_DIALOG_STATUS_RUNNING)
				{
					const uint32_t pressed = buttons & ~s_state.lastButtons;
					s_state.lastButtons = buttons;
					applyPressedLocked(pressed);
				}
				else
				{
					s_state.lastButtons = buttons;
				}
				// Touch: a new touch-down on a button activates that button directly (tap).
				// Held touches do not repeat; the controller path above keeps working too.
				if (s_state.status == SCE_COMMON_DIALOG_STATUS_RUNNING && touch.down &&
					s_state.touchWasDown == 0 && s_state.touchRectCount > 0)
				{
					for (int i = 0; i < s_state.touchRectCount && i < s_state.buttonCount; i++)
					{
						const TouchButtonRect &rect = s_state.touchRects[i];
						if (touch.nx >= rect.x0 && touch.nx <= rect.x1 &&
							touch.ny >= rect.y0 && touch.ny <= rect.y1)
						{
							s_state.selected = i;
							activateButtonLocked(i);
							break;
						}
					}
				}
				s_state.touchWasDown = touch.down ? 1 : 0;
				unlockState();
			}

			// ---- fonts ---------------------------------------------------------------

			struct FontRuntime
			{
				const SgxlDialogGlyphInfo *glyphs;
				const unsigned char *rle;
				uint32_t texture;
			};

			static FontRuntime s_fonts[2] =
			{
				{ kDialogGlyphs_regular, kDialogGlyphRle_regular, 0u },
				{ kDialogGlyphs_semibold, kDialogGlyphRle_semibold, 0u }
			};

			static const SgxlDialogGlyphInfo *glyphFor(const FontRuntime &font, uint32_t codepoint)
			{
				if (codepoint >= 32u && codepoint <= 126u)
				{
					return &font.glyphs[codepoint - 32u];
				}
				if (codepoint >= 160u && codepoint <= 255u)
				{
					return &font.glyphs[95u + (codepoint - 160u)];
				}
				return &font.glyphs[(uint32_t)'?' - 32u];
			}

			static uint32_t utf8Next(const char *&cursor)
			{
				const unsigned char *p = (const unsigned char *)cursor;
				const unsigned char c = *p;
				if (c == 0u)
				{
					return 0u;
				}
				if (c < 0x80u)
				{
					cursor += 1;
					return (uint32_t)c;
				}
				int extra = 0;
				uint32_t value = 0u;
				if ((c & 0xE0u) == 0xC0u) { value = c & 0x1Fu; extra = 1; }
				else if ((c & 0xF0u) == 0xE0u) { value = c & 0x0Fu; extra = 2; }
				else if ((c & 0xF8u) == 0xF0u) { value = c & 0x07u; extra = 3; }
				else { cursor += 1; return (uint32_t)'?'; }
				const unsigned char *q = p + 1;
				for (int i = 0; i < extra; i++)
				{
					if ((q[i] & 0xC0u) != 0x80u)
					{
						cursor += 1;
						return (uint32_t)'?';
					}
					value = (value << 6u) | (uint32_t)(q[i] & 0x3Fu);
				}
				cursor += 1 + extra;
				return value;
			}

			static float measureText(const FontRuntime &font, const char *text, float scale)
			{
				float width = 0.0f;
				const char *p = text;
				while (*p != '\0')
				{
					const uint32_t cp = utf8Next(p);
					if (cp == 0u)
					{
						break;
					}
					width += glyphFor(font, cp)->advance * scale;
				}
				return width;
			}

			static bool ensureFontTextures(Context &context)
			{
				bool missing = false;
				for (int i = 0; i < 2; i++)
				{
					if (s_fonts[i].texture == 0u || !context.isTexture(s_fonts[i].texture))
					{
						missing = true;
					}
				}
				if (!missing)
				{
					return true;
				}
				const uint32_t atlasW = SGXL_DIALOG_FONT_ATLAS_W;
				const uint32_t atlasH = SGXL_DIALOG_FONT_ATLAS_H;
				// CPU-only scratch for the RGBA atlas: use the sgxl internal heap (never the
				// process/system heap). Freed before returning; only allocated while a dialog
				// is actually being drawn.
				unsigned char *atlas = (unsigned char *)mem::allocate(
					(uint32_t)(atlasW * atlasH * 4u), 16u);
				if (atlas == 0)
				{
					return false;
				}
				context.activeTexture(GL_TEXTURE0);
				for (int i = 0; i < 2; i++)
				{
					if (s_fonts[i].texture != 0u && context.isTexture(s_fonts[i].texture))
					{
						continue;
					}
					for (uint32_t pixel = 0u; pixel < atlasW * atlasH; pixel++)
					{
						atlas[pixel * 4u + 0u] = 255u;
						atlas[pixel * 4u + 1u] = 255u;
						atlas[pixel * 4u + 2u] = 255u;
						atlas[pixel * 4u + 3u] = 0u;
					}
					for (uint32_t glyphIndex = 0u; glyphIndex < SGXL_DIALOG_GLYPH_COUNT; glyphIndex++)
					{
						const SgxlDialogGlyphInfo &glyph = s_fonts[i].glyphs[glyphIndex];
						if (glyph.w == 0u || glyph.h == 0u || glyph.rleSize == 0u)
						{
							continue;
						}
						const uint32_t total = (uint32_t)glyph.w * (uint32_t)glyph.h;
						uint32_t produced = 0u;
						uint32_t offset = glyph.rleOffset;
						const uint32_t end = (uint32_t)glyph.rleOffset + (uint32_t)glyph.rleSize;
						while (produced < total && offset + 1u < end)
						{
							uint32_t count = s_fonts[i].rle[offset++];
							const unsigned char value = s_fonts[i].rle[offset++];
							if (count == 0u)
							{
								continue;
							}
							while (count-- > 0u && produced < total)
							{
								const uint32_t row = produced / glyph.w;
								const uint32_t col = produced % glyph.w;
								const uint32_t x = (uint32_t)glyph.x + col;
								const uint32_t y = (uint32_t)glyph.y + row;
								if (x < atlasW && y < atlasH)
								{
									atlas[(y * atlasW + x) * 4u + 3u] = value;
								}
								produced++;
							}
						}
					}
					uint32_t texture = 0u;
					context.genTextures(1, &texture);
					if (texture == 0u)
					{
						mem::deallocate(atlas);
						return false;
					}
					s_fonts[i].texture = texture;
					context.bindTexture(GL_TEXTURE_2D, texture);
					context.texParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
					context.texParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
					context.texParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
					context.texParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
					context.texImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (int32_t)atlasW, (int32_t)atlasH,
						0, GL_RGBA, GL_UNSIGNED_BYTE, atlas);
				}
				mem::deallocate(atlas);
				return true;
			}

			// ---- text layout ---------------------------------------------------------

			struct WrappedText
			{
				char lines[kMaxLines][kLineCapacity];
				int count;
				float maxWidth;
				bool truncated;
			};

			static void ellipsizeLine(char *line, const FontRuntime &font, float scale, float maxWidth)
			{
				const float dotWidth = measureText(font, "...", scale);
				float width = measureText(font, line, scale);
				if (width + dotWidth <= maxWidth)
				{
					const size_t length = strlen(line);
					if (length + 3u < kLineCapacity)
					{
						memcpy(line + length, "...", 4u);
					}
					return;
				}
				// Trim whole UTF-8 code points from the end until the ellipsis fits.
				while (width + dotWidth > maxWidth)
				{
					size_t length = strlen(line);
					if (length == 0u)
					{
						break;
					}
					size_t cut = length - 1u;
					while (cut > 0u && (((unsigned char)line[cut] & 0xC0u) == 0x80u))
					{
						cut--;
					}
					line[cut] = '\0';
					width = measureText(font, line, scale);
				}
				const size_t length = strlen(line);
				if (length + 3u < kLineCapacity)
				{
					memcpy(line + length, "...", 4u);
				}
			}

			static void fitTextLine(const FontRuntime &font, const char *source, float scale,
				float maxWidth, char *destination, size_t capacity)
			{
				if (capacity == 0u)
				{
					return;
				}
				size_t out = 0u;
				float width = 0.0f;
				const char *p = source;
				bool truncated = false;
				while (*p != '\0')
				{
					const char *start = p;
					const uint32_t cp = utf8Next(p);
					if (cp == 0u)
					{
						break;
					}
					const float advance = glyphFor(font, cp)->advance * scale;
					const size_t bytes = (size_t)(p - start);
					if (width + advance > maxWidth || out + bytes >= capacity)
					{
						truncated = true;
						break;
					}
					memcpy(destination + out, start, bytes);
					out += bytes;
					width += advance;
				}
				destination[out] = '\0';
				if (truncated)
				{
					ellipsizeLine(destination, font, scale, maxWidth);
				}
			}

			static void wrapText(const FontRuntime &font, const char *text, float scale,
				float maxWidth, int maxLines, WrappedText &out)
			{
				out.count = 0;
				out.maxWidth = 0.0f;
				out.truncated = false;
				if (maxWidth < 16.0f)
				{
					maxWidth = 16.0f;
				}
				if (maxLines < 1)
				{
					maxLines = 1;
				}
				if (maxLines > kMaxLines)
				{
					maxLines = kMaxLines;
				}

				char current[kLineCapacity];
				int currentLength = 0;
				float currentWidth = 0.0f;
				current[0] = '\0';

				auto flushLine = [&]()
				{
					if (out.count < maxLines)
					{
						memcpy(out.lines[out.count], current, (size_t)currentLength + 1u);
						if (currentWidth > out.maxWidth)
						{
							out.maxWidth = currentWidth;
						}
						out.count++;
					}
					else
					{
						out.truncated = true;
					}
					currentLength = 0;
					currentWidth = 0.0f;
					current[0] = '\0';
				};

				const char *paragraph = text;
				for (;;)
				{
					const char *paragraphEnd = paragraph;
					while (*paragraphEnd != '\0' && *paragraphEnd != '\n')
					{
						paragraphEnd++;
					}
					currentLength = 0;
					currentWidth = 0.0f;
					current[0] = '\0';
					const char *q = paragraph;
					while (q < paragraphEnd)
					{
						while (q < paragraphEnd && (*q == ' ' || *q == '\t' || *q == '\r'))
						{
							q++;
						}
						if (q >= paragraphEnd)
						{
							break;
						}
						const char *wordStart = q;
						while (q < paragraphEnd && *q != ' ' && *q != '\t' && *q != '\r')
						{
							q++;
						}
						const char *wordEnd = q;
						float wordWidth = 0.0f;
						{
							const char *m = wordStart;
							while (m < wordEnd)
							{
								const uint32_t cp = utf8Next(m);
								if (cp == 0u)
								{
									break;
								}
								wordWidth += glyphFor(font, cp)->advance * scale;
							}
						}
						const float spaceWidth = glyphFor(font, (uint32_t)' ')->advance * scale;
						if (currentLength > 0 && currentWidth + spaceWidth + wordWidth > maxWidth)
						{
							flushLine();
						}
						if (currentLength == 0 && wordWidth > maxWidth)
						{
							// A single word longer than the line: break it at code points.
							const char *r = wordStart;
							while (r < wordEnd)
							{
								const char *start = r;
								const uint32_t cp = utf8Next(r);
								if (cp == 0u)
								{
									break;
								}
								const float advance = glyphFor(font, cp)->advance * scale;
								if (currentLength > 0 && currentWidth + advance > maxWidth)
								{
									flushLine();
								}
								const int bytes = (int)(r - start);
								if (currentLength + bytes < kLineCapacity - 1)
								{
									memcpy(current + currentLength, start, (size_t)bytes);
									currentLength += bytes;
									current[currentLength] = '\0';
								}
								currentWidth += advance;
							}
						}
						else
						{
							if (currentLength > 0)
							{
								if (currentLength + 1 < kLineCapacity - 1)
								{
									current[currentLength++] = ' ';
									current[currentLength] = '\0';
									currentWidth += spaceWidth;
								}
							}
							const int bytes = (int)(wordEnd - wordStart);
							if (currentLength + bytes < kLineCapacity - 1)
							{
								memcpy(current + currentLength, wordStart, (size_t)bytes);
								currentLength += bytes;
								current[currentLength] = '\0';
								currentWidth += wordWidth;
							}
							else
							{
								// Word does not fit in the byte buffer even though it fits in
								// pixels: break it code point by code point.
								const char *r = wordStart;
								while (r < wordEnd)
								{
									const char *start = r;
									const uint32_t cp = utf8Next(r);
									if (cp == 0u)
									{
										break;
									}
									const int cbytes = (int)(r - start);
									if (currentLength + cbytes >= kLineCapacity - 1)
									{
										flushLine();
									}
									memcpy(current + currentLength, start, (size_t)cbytes);
									currentLength += cbytes;
									current[currentLength] = '\0';
								}
								currentWidth = measureText(font, current, scale);
							}
						}
					}
					flushLine();
					if (*paragraphEnd == '\0')
					{
						break;
					}
					paragraph = paragraphEnd + 1;
				}

				if (out.truncated && out.count > 0)
				{
					ellipsizeLine(out.lines[out.count - 1], font, scale, maxWidth);
				}
				if (out.count == 0)
				{
					out.lines[0][0] = '\0';
					out.count = 1;
				}
			}

			// ---- drawing primitives --------------------------------------------------

			struct Color
			{
				uint8_t r;
				uint8_t g;
				uint8_t b;
				uint8_t a;
			};

			static void setColor(Context &context, const Color &color)
			{
				context.immediateColor4f(color.r / 255.0f, color.g / 255.0f,
					color.b / 255.0f, color.a / 255.0f);
			}

			static void drawSolidRect(Context &context, float x, float y, float width,
				float height, const Color &color)
			{
				if (width <= 0.0f || height <= 0.0f || color.a == 0u)
				{
					return;
				}
				setColor(context, color);
				context.beginPrimitive(GL_QUADS);
				context.immediateVertex2f(x, y);
				context.immediateVertex2f(x + width, y);
				context.immediateVertex2f(x + width, y + height);
				context.immediateVertex2f(x, y + height);
				context.endPrimitive();
			}

			static void drawRoundedRect(Context &context, float x, float y, float width,
				float height, float radius, const Color &color)
			{
				if (width <= 0.0f || height <= 0.0f || color.a == 0u)
				{
					return;
				}
				if (radius <= 0.5f)
				{
					drawSolidRect(context, x, y, width, height, color);
					return;
				}
				if (radius > width * 0.5f)
				{
					radius = width * 0.5f;
				}
				if (radius > height * 0.5f)
				{
					radius = height * 0.5f;
				}
				const float pi = 3.14159265358979323846f;
				const int segments = 6;
				// Build the rounded perimeter and emit an explicit triangle list: GL_TRIANGLES goes
				// through the batched immediate path, while GL_TRIANGLE_FAN is not batchable.
				float perimeterX[32];
				float perimeterY[32];
				int perimeterCount = 0;
				struct Corner { float cx; float cy; float start; };
				const Corner corners[4] =
				{
					{ x + radius, y + radius, pi },
					{ x + width - radius, y + radius, 1.5f * pi },
					{ x + width - radius, y + height - radius, 0.0f },
					{ x + radius, y + height - radius, 0.5f * pi }
				};
				for (int c = 0; c < 4; c++)
				{
					for (int s = 0; s <= segments; s++)
					{
						if (perimeterCount >= 32)
						{
							break;
						}
						const float angle = corners[c].start + (pi * 0.5f) * (float)s / (float)segments;
						perimeterX[perimeterCount] = corners[c].cx + cosf(angle) * radius;
						perimeterY[perimeterCount] = corners[c].cy + sinf(angle) * radius;
						perimeterCount++;
					}
				}
				const float centerX = x + width * 0.5f;
				const float centerY = y + height * 0.5f;
				setColor(context, color);
				context.beginPrimitive(GL_TRIANGLES);
				for (int i = 0; i < perimeterCount; i++)
				{
					const int next = (i + 1 == perimeterCount) ? 0 : i + 1;
					context.immediateVertex2f(centerX, centerY);
					context.immediateVertex2f(perimeterX[i], perimeterY[i]);
					context.immediateVertex2f(perimeterX[next], perimeterY[next]);
				}
				context.endPrimitive();
			}

			// Draws one line of text. The caller has already bound the matching font texture
			// and enabled GL_TEXTURE_2D. Returns the advance width drawn.
			static float drawTextLine(Context &context, const FontRuntime &font, const char *text,
				float penX, float baselineY, float scale, const Color &color, float maxWidth)
			{
				setColor(context, color);
				context.beginPrimitive(GL_QUADS);
				float pen = penX;
				const char *p = text;
				while (*p != '\0')
				{
					const uint32_t cp = utf8Next(p);
					if (cp == 0u)
					{
						break;
					}
					const SgxlDialogGlyphInfo *glyph = glyphFor(font, cp);
					const float advance = glyph->advance * scale;
					if (glyph->w != 0u && glyph->h != 0u)
					{
						const float x0 = pen + (float)glyph->bx * scale;
						const float y0 = baselineY + (float)glyph->by * scale;
						const float x1 = x0 + (float)glyph->w * scale;
						const float y1 = y0 + (float)glyph->h * scale;
						if (maxWidth <= 0.0f || x0 < penX + maxWidth)
						{
							const float u0 = (float)glyph->x / (float)SGXL_DIALOG_FONT_ATLAS_W;
							const float v0 = (float)glyph->y / (float)SGXL_DIALOG_FONT_ATLAS_H;
							const float u1 = (float)(glyph->x + glyph->w) / (float)SGXL_DIALOG_FONT_ATLAS_W;
							const float v1 = (float)(glyph->y + glyph->h) / (float)SGXL_DIALOG_FONT_ATLAS_H;
							context.immediateTexCoord2f(0u, u0, v0);
							context.immediateVertex2f(x0, y0);
							context.immediateTexCoord2f(0u, u1, v0);
							context.immediateVertex2f(x1, y0);
							context.immediateTexCoord2f(0u, u1, v1);
							context.immediateVertex2f(x1, y1);
							context.immediateTexCoord2f(0u, u0, v1);
							context.immediateVertex2f(x0, y1);
						}
					}
					pen += advance;
				}
				context.endPrimitive();
				return pen - penX;
			}

			// ---- overlay renderer ----------------------------------------------------

			struct DrawButton
			{
				float x;
				float y;
				float width;
				float height;
				char label[kButtonLabelCapacity];
				bool selected;
			};

			static const Color kColorShadow = { 0u, 0u, 0u, 120u };
			static const Color kColorPanelBorder = { 0x5a, 0x62, 0x6e, 235u };
			static const Color kColorPanelFill = { 0x1c, 0x1f, 0x25, 246u };
			static const Color kColorTitle = { 0xe6, 0xea, 0xf0, 255u };
			static const Color kColorBody = { 0xf4, 0xf6, 0xf9, 255u };
			static const Color kColorMuted = { 0xb8, 0xc0, 0xcb, 255u };
			static const Color kColorButton = { 0x36, 0x3c, 0x45, 255u };
			static const Color kColorButtonBorder = { 0x62, 0x6a, 0x77, 255u };
			static const Color kColorButtonSel = { 0x2f, 0x7f, 0xe8, 255u };
			static const Color kColorButtonSelBorder = { 0x9b, 0xc4, 0xff, 255u };
			static const Color kColorTrack = { 0x3a, 0x41, 0x4b, 255u };
			static const Color kColorBarFill = { 0x3f, 0x92, 0xff, 255u };

			static void drawOverlay(Context &context, const DialogState &state, uint32_t screenW,
				uint32_t screenH)
			{
				if (!context.pushAttribState(GL_ALL_ATTRIB_BITS))
				{
					return;
				}
				// State not covered by pushAttribState: program, framebuffer, VAO, viewport,
				// matrix mode. (Matrices themselves are restored by popAttribState too.)
				int32_t previousProgram = 0;
				int32_t previousFramebuffer = 0;
				int32_t previousVertexArray = 0;
				int32_t previousMatrixMode = 0;
				int32_t previousViewport[4] = { 0, 0, 0, 0 };
				context.getIntegerv(GL_CURRENT_PROGRAM, &previousProgram);
				context.getIntegerv(GL_FRAMEBUFFER_BINDING, &previousFramebuffer);
				context.getIntegerv(GL_VERTEX_ARRAY_BINDING_OES, &previousVertexArray);
				context.getIntegerv(GL_MATRIX_MODE, &previousMatrixMode);
				context.getIntegerv(GL_VIEWPORT, previousViewport);

				context.useProgram(0u);
				context.bindFramebuffer(GL_FRAMEBUFFER, 0u);
				context.bindVertexArray(0u);
				context.setViewport(0, 0, (int32_t)screenW, (int32_t)screenH);
				context.disableCapability(GL_DEPTH_TEST);
				context.disableCapability(GL_STENCIL_TEST);
				context.disableCapability(GL_CULL_FACE);
				context.disableCapability(GL_SCISSOR_TEST);
				context.disableCapability(GL_ALPHA_TEST);
				context.disableCapability(GL_FOG);
				context.disableCapability(GL_LIGHTING);
				context.disableCapability(GL_TEXTURE_2D);
				context.enableCapability(GL_BLEND);
				context.setBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
				context.setColorMask(1u, 1u, 1u, 1u);
				context.setDepthMask(0u);
				context.setMatrixMode(GL_PROJECTION);
				context.pushMatrix();
				context.loadIdentity();
				context.orthof(0.0f, (float)screenW, (float)screenH, 0.0f, -1.0f, 1.0f);
				context.setMatrixMode(GL_MODELVIEW);
				context.pushMatrix();
				context.loadIdentity();

				const float screenWF = (float)screenW;
				const float screenHF = (float)screenH;
				float scale = screenWF / 960.0f;
				const float scaleY = screenHF / 544.0f;
				if (scaleY < scale)
				{
					scale = scaleY;
				}
				if (scale < 0.35f)
				{
					scale = 0.35f;
				}
				const float pad = 28.0f * scale;
				const float lineHeight = 31.0f * scale;
				const float ascent = 24.0f * scale;
				const float textHeight = 30.0f * scale;
				const float radius = 12.0f * scale;
				const float buttonHeight = 44.0f * scale;
				const float buttonGap = 12.0f * scale;
				const float buttonPadX = 22.0f * scale;
				const float progressTopGap = 12.0f * scale;
				const float barHeight = 18.0f * scale;
				const float progressLabelGap = 8.0f * scale;
				const float progressLabelHeight = 30.0f * scale;

				const bool hasTitle = state.title[0] != '\0';
				const float titleHeight = hasTitle ? textHeight : 0.0f;
				const float titleGap = hasTitle ? 8.0f * scale : 0.0f;
				const float progressBlockHeight = state.hasProgress != 0
					? (progressTopGap + barHeight + progressLabelGap + progressLabelHeight)
					: 0.0f;
				const float buttonBlockHeight = state.buttonCount > 0
					? (16.0f * scale + buttonHeight) : 0.0f;

				float maxPanelWidth = screenWF - 72.0f * scale;
				if (maxPanelWidth > 680.0f * scale)
				{
					maxPanelWidth = 680.0f * scale;
				}
				if (maxPanelWidth < 260.0f * scale)
				{
					maxPanelWidth = screenWF * 0.92f;
				}
				float maxPanelHeight = screenHF - 40.0f * scale;
				if (maxPanelHeight < 120.0f * scale)
				{
					maxPanelHeight = screenHF * 0.94f;
				}

				const float fixedHeight = 2.0f * pad + titleHeight + titleGap +
					progressBlockHeight + buttonBlockHeight;
				int maxBodyLines = (int)((maxPanelHeight - fixedHeight) / lineHeight);
				if (maxBodyLines < 1)
				{
					maxBodyLines = 1;
				}
				if (maxBodyLines > kMaxLines)
				{
					maxBodyLines = kMaxLines;
				}

				WrappedText wrapped;
				const float bodyWrapWidth = maxPanelWidth - 2.0f * pad;
				wrapText(s_fonts[kFontRegular], state.message, scale, bodyWrapWidth,
					maxBodyLines, wrapped);

				float panelWidth = wrapped.maxWidth + 2.0f * pad;
				float minPanelWidth = (state.hasProgress != 0) ? 430.0f * scale : 330.0f * scale;
				if (panelWidth < minPanelWidth)
				{
					panelWidth = minPanelWidth;
				}
				if (hasTitle)
				{
					const float titleWidth = measureText(s_fonts[kFontSemibold], state.title, scale);
					if (titleWidth + 2.0f * pad > panelWidth)
					{
						panelWidth = titleWidth + 2.0f * pad;
					}
				}

				// Button row geometry: labels are fitted to a per-button cap.
				DrawButton buttons[kMaxButtons];
				const float buttonLabelMaxWidth = 180.0f * scale;
				float buttonsTotalWidth = 0.0f;
				for (int i = 0; i < state.buttonCount; i++)
				{
					DrawButton &button = buttons[i];
					fitTextLine(s_fonts[kFontSemibold], state.buttons[i].label, scale,
						buttonLabelMaxWidth, button.label, sizeof(button.label));
					float labelWidth = measureText(s_fonts[kFontSemibold], button.label, scale);
					float width = labelWidth + 2.0f * buttonPadX;
					if (width < 128.0f * scale)
					{
						width = 128.0f * scale;
					}
					if (width > 224.0f * scale)
					{
						width = 224.0f * scale;
					}
					button.width = width;
					button.height = buttonHeight;
					button.selected = (i == state.selected);
					buttonsTotalWidth += width;
				}
				if (state.buttonCount > 1)
				{
					buttonsTotalWidth += buttonGap * (float)(state.buttonCount - 1);
				}
				if (state.buttonCount > 0)
				{
					const float wanted = buttonsTotalWidth + 2.0f * pad;
					if (wanted > panelWidth)
					{
						panelWidth = wanted;
					}
				}
				if (panelWidth > maxPanelWidth)
				{
					panelWidth = maxPanelWidth;
				}

				float panelHeight = fixedHeight + (float)wrapped.count * lineHeight;
				if (panelHeight > maxPanelHeight)
				{
					panelHeight = maxPanelHeight;
				}
				const float panelX = (screenWF - panelWidth) * 0.5f;
				const float panelY = (screenHF - panelHeight) * 0.5f;
				const float contentX = panelX + pad;
				const float contentWidth = panelWidth - 2.0f * pad;

				// ---- solid shapes ----
				if (state.hasDimmer != 0 && state.dimmer[3] != 0u)
				{
					const Color dimmer = { state.dimmer[0], state.dimmer[1],
						state.dimmer[2], state.dimmer[3] };
					drawSolidRect(context, 0.0f, 0.0f, screenWF, screenHF, dimmer);
				}
				drawRoundedRect(context, panelX + 5.0f * scale, panelY + 7.0f * scale,
					panelWidth, panelHeight, radius, kColorShadow);
				drawRoundedRect(context, panelX, panelY, panelWidth, panelHeight, radius,
					kColorPanelBorder);
				const float borderInset = 1.5f * scale;
				drawRoundedRect(context, panelX + borderInset, panelY + borderInset,
					panelWidth - 2.0f * borderInset, panelHeight - 2.0f * borderInset,
					radius - borderInset, kColorPanelFill);

				const float bodyTop = panelY + pad + titleHeight + titleGap;
				const float progressTop = bodyTop + (float)wrapped.count * lineHeight +
					progressTopGap;
				const float barY = progressTop;
				const float progressLabelBaseline = barY + barHeight + progressLabelGap + ascent;
				if (state.hasProgress != 0)
				{
					const float barRadius = barHeight * 0.5f;
					drawRoundedRect(context, contentX, barY, contentWidth, barHeight,
						barRadius, kColorTrack);
					int value = state.progressValue;
					if (value < 0) { value = 0; }
					if (value > 100) { value = 100; }
					if (value > 0)
					{
						float fillWidth = contentWidth * (float)value / 100.0f;
						if (fillWidth < barHeight)
						{
							fillWidth = barHeight;
						}
						if (fillWidth > contentWidth)
						{
							fillWidth = contentWidth;
						}
						drawRoundedRect(context, contentX, barY, fillWidth, barHeight,
							barRadius, kColorBarFill);
					}
				}

				// Button positions.
				const float buttonY = panelY + panelHeight - pad - buttonBlockHeight +
					16.0f * scale;
				float buttonX = panelX + (panelWidth - buttonsTotalWidth) * 0.5f;
				for (int i = 0; i < state.buttonCount; i++)
				{
					DrawButton &button = buttons[i];
					button.x = buttonX;
					button.y = buttonY;
					buttonX += button.width + buttonGap;
					const Color border = button.selected ? kColorButtonSelBorder
						: kColorButtonBorder;
					const Color fill = button.selected ? kColorButtonSel : kColorButton;
					drawRoundedRect(context, button.x, button.y, button.width, button.height,
						8.0f * scale, border);
					drawRoundedRect(context, button.x + borderInset, button.y + borderInset,
						button.width - 2.0f * borderInset,
						button.height - 2.0f * borderInset, 8.0f * scale - borderInset, fill);
				}

				// Publish the button hit boxes (normalized 0..1) for touch input. They are
				// consumed by pollInput() on the next status query/frame.
				{
					lockState();
					if (s_state.status == SCE_COMMON_DIALOG_STATUS_RUNNING)
					{
						int count = state.buttonCount;
						if (count < 0) { count = 0; }
						if (count > kMaxButtons) { count = kMaxButtons; }
						s_state.touchRectCount = count;
						for (int i = 0; i < count; i++)
						{
							s_state.touchRects[i].x0 = buttons[i].x / screenWF;
							s_state.touchRects[i].y0 = buttons[i].y / screenHF;
							s_state.touchRects[i].x1 = (buttons[i].x + buttons[i].width) / screenWF;
							s_state.touchRects[i].y1 = (buttons[i].y + buttons[i].height) / screenHF;
						}
					}
					unlockState();
				}

				// ---- text ----
				if (ensureFontTextures(context))
				{
					context.activeTexture(GL_TEXTURE0);
					context.enableCapability(GL_TEXTURE_2D);
					context.setTexEnvInteger(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);

					// Regular weight: message body, bar message and percentage.
					context.bindTexture(GL_TEXTURE_2D, s_fonts[kFontRegular].texture);
					for (int i = 0; i < wrapped.count; i++)
					{
						const float lineWidth = measureText(s_fonts[kFontRegular],
							wrapped.lines[i], scale);
						const float x = panelX + (panelWidth - lineWidth) * 0.5f;
						const float baseline = bodyTop + (float)i * lineHeight + ascent;
						drawTextLine(context, s_fonts[kFontRegular], wrapped.lines[i],
							x, baseline, scale, kColorBody, contentWidth);
					}
					if (state.hasProgress != 0)
					{
						char percent[16];
						snprintf(percent, sizeof(percent), "%d%%", state.progressValue);
						const float percentWidth = measureText(s_fonts[kFontRegular], percent,
							scale);
						float barMsgMax = contentWidth;
						if (state.barMsg[0] != '\0')
						{
							barMsgMax = contentWidth - percentWidth - 16.0f * scale;
							if (barMsgMax < 0.0f) { barMsgMax = 0.0f; }
							char barText[kBarMsgCapacity];
							fitTextLine(s_fonts[kFontRegular], state.barMsg, scale, barMsgMax,
								barText, sizeof(barText));
							drawTextLine(context, s_fonts[kFontRegular], barText, contentX,
								progressLabelBaseline, scale, kColorMuted, barMsgMax);
						}
						drawTextLine(context, s_fonts[kFontRegular], percent,
							contentX + contentWidth - percentWidth, progressLabelBaseline,
							scale, kColorMuted, 0.0f);
					}

					// Semibold: title and button labels.
					context.bindTexture(GL_TEXTURE_2D, s_fonts[kFontSemibold].texture);
					if (hasTitle)
					{
						char title[64];
						fitTextLine(s_fonts[kFontSemibold], state.title, scale, contentWidth,
							title, sizeof(title));
						const float titleWidth = measureText(s_fonts[kFontSemibold], title,
							scale);
						drawTextLine(context, s_fonts[kFontSemibold], title,
							panelX + (panelWidth - titleWidth) * 0.5f,
							panelY + pad + ascent, scale, kColorTitle, contentWidth);
					}
					for (int i = 0; i < state.buttonCount; i++)
					{
						const DrawButton &button = buttons[i];
						const float labelWidth = measureText(s_fonts[kFontSemibold],
							button.label, scale);
						const float baseline = button.y +
							(button.height - textHeight) * 0.5f + ascent;
						drawTextLine(context, s_fonts[kFontSemibold], button.label,
							button.x + (button.width - labelWidth) * 0.5f, baseline,
							scale, button.selected ? kColorBody : kColorTitle,
							button.width - 8.0f * scale);
					}
				}

				// ---- restore ----
				context.setMatrixMode(GL_MODELVIEW);
				context.popMatrix();
				context.setMatrixMode(GL_PROJECTION);
				context.popMatrix();
				context.setMatrixMode((uint32_t)previousMatrixMode);
				context.bindVertexArray((uint32_t)previousVertexArray);
				context.bindFramebuffer(GL_FRAMEBUFFER, (uint32_t)previousFramebuffer);
				context.useProgram((uint32_t)previousProgram);
				context.popAttribState();
				context.setViewport(previousViewport[0], previousViewport[1],
					previousViewport[2], previousViewport[3]);
			}
		} // namespace

		// ---- public entry point used by Library::present ---------------------------

		void shutdown()
		{
			endTouchSampling();
			lockState();
			memset(&s_state, 0, sizeof(s_state));
			s_state.status = SCE_COMMON_DIALOG_STATUS_NONE;
			__sync_synchronize();
			g_renderActive = 0u;
			unlockState();
			s_controllerOverride = 0;
			s_controllerOverrideButtons = 0u;
			s_touchOverride = 0;
			s_touchOverrideDown = 0;
			s_touchOverrideX = 0.0f;
			s_touchOverrideY = 0.0f;
		}

		void renderOverlay()
		{
			if (g_renderActive == 0u)
			{
				return;
			}
			pollInput();
			DialogState state;
			lockState();
			state = s_state;
			unlockState();
			if (state.status != SCE_COMMON_DIALOG_STATUS_RUNNING)
			{
				return;
			}
			Library &library = Library::get();
			if (!library.isInitialized())
			{
				return;
			}
			Context &context = library.getContext();
			const uint32_t width = library.getDisplayWidth();
			const uint32_t height = library.getDisplayHeight();
			if (width == 0u || height == 0u)
			{
				return;
			}
			drawOverlay(context, state, width, height);
		}
	} // namespace dialog
} // namespace sgxl

// ---------------------------------------------------------------------------
// Public C API (official SceMsgDialog-compatible signatures with sgxl prefix)
// ---------------------------------------------------------------------------

extern "C"
{
	SceInt32 sgxlMsgDialogInit(const SceMsgDialogParam *param)
	{
		if (param == 0)
		{
			return SCE_COMMON_DIALOG_ERROR_NULL;
		}
		const bool startInputs =
			(((uint32_t)param->flag & SGXL_MSG_DIALOG_FLAG_INPUTS_INITIALIZED) == 0u);
		const uint32_t initialButtons = sgxl::dialog::readControllerButtons();
		sgxl::dialog::lockState();
		if (sgxl::dialog::s_state.status != SCE_COMMON_DIALOG_STATUS_NONE)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_BUSY;
		}
		const SceInt32 result = sgxl::dialog::buildStateLocked(param);
		if (result != SCE_OK)
		{
			memset(&sgxl::dialog::s_state, 0, sizeof(sgxl::dialog::s_state));
			sgxl::dialog::s_state.status = SCE_COMMON_DIALOG_STATUS_NONE;
			sgxl::dialog::unlockState();
			return result;
		}
		sgxl::dialog::s_state.status = SCE_COMMON_DIALOG_STATUS_RUNNING;
		sgxl::dialog::s_state.result = SCE_COMMON_DIALOG_RESULT_OK;
		sgxl::dialog::s_state.buttonId =
			(SceMsgDialogButtonId)SCE_MSG_DIALOG_BUTTON_ID_INVALID;
		sgxl::dialog::s_state.lastButtons = initialButtons;
		__sync_synchronize();
		sgxl::dialog::g_renderActive = 1u;
		sgxl::dialog::unlockState();
		// Front touch panel sampling is only needed while a dialog is active; starting it
		// here keeps the no-dialog path free of touch calls. Applications that initialized
		// their input stack themselves set SGXL_MSG_DIALOG_FLAG_INPUTS_INITIALIZED; the
		// sampling state is left untouched in that case. On PS TV (no touch panel) this
		// returns an error and is ignored; controller input still works.
		if (startInputs)
		{
			sgxl::dialog::beginTouchSampling();
		}
		return SCE_OK;
	}

	SceCommonDialogStatus sgxlMsgDialogGetStatus(void)
	{
		if (sgxl::dialog::g_renderActive != 0u)
		{
			sgxl::dialog::pollInput();
		}
		sgxl::dialog::lockState();
		const SceCommonDialogStatus status = sgxl::dialog::s_state.status;
		sgxl::dialog::unlockState();
		return status;
	}

	SceInt32 sgxlMsgDialogClose(void)
	{
		sgxl::dialog::lockState();
		if (sgxl::dialog::s_state.status != SCE_COMMON_DIALOG_STATUS_RUNNING)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_RUNNING;
		}
		sgxl::dialog::finishLocked(SCE_COMMON_DIALOG_RESULT_OK,
			(SceMsgDialogButtonId)SCE_MSG_DIALOG_BUTTON_ID_INVALID);
		sgxl::dialog::unlockState();
		return SCE_OK;
	}

	SceInt32 sgxlMsgDialogAbort(void)
	{
		sgxl::dialog::lockState();
		if (sgxl::dialog::s_state.status == SCE_COMMON_DIALOG_STATUS_NONE)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_IN_USE;
		}
		sgxl::dialog::finishLocked(SCE_COMMON_DIALOG_RESULT_ABORTED,
			(SceMsgDialogButtonId)SCE_MSG_DIALOG_BUTTON_ID_INVALID);
		sgxl::dialog::unlockState();
		return SCE_OK;
	}

	SceInt32 sgxlMsgDialogGetResult(SceMsgDialogResult *result)
	{
		if (result == 0)
		{
			return SCE_COMMON_DIALOG_ERROR_NULL;
		}
		for (int i = 0; i < 32; i++)
		{
			if (result->reserved[i] != 0)
			{
				return SCE_MSG_DIALOG_ERROR_PARAM;
			}
		}
		sgxl::dialog::lockState();
		if (sgxl::dialog::s_state.status != SCE_COMMON_DIALOG_STATUS_FINISHED)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_FINISHED;
		}
		result->mode = sgxl::dialog::s_state.mode;
		result->result = sgxl::dialog::s_state.result;
		result->buttonId = sgxl::dialog::s_state.buttonId;
		memset(result->reserved, 0, sizeof(result->reserved));
		sgxl::dialog::unlockState();
		return SCE_OK;
	}

	SceInt32 sgxlMsgDialogTerm(void)
	{
		sgxl::dialog::lockState();
		if (sgxl::dialog::s_state.status == SCE_COMMON_DIALOG_STATUS_NONE)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_IN_USE;
		}
		if (sgxl::dialog::s_state.status != SCE_COMMON_DIALOG_STATUS_FINISHED)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_FINISHED;
		}
		memset(&sgxl::dialog::s_state, 0, sizeof(sgxl::dialog::s_state));
		sgxl::dialog::s_state.status = SCE_COMMON_DIALOG_STATUS_NONE;
		__sync_synchronize();
		sgxl::dialog::g_renderActive = 0u;
		sgxl::dialog::unlockState();
		sgxl::dialog::endTouchSampling();
		return SCE_OK;
	}

	SceInt32 sgxlMsgDialogProgressBarInc(SceMsgDialogProgressBarTarget target, SceUInt32 delta)
	{
		sgxl::dialog::lockState();
		if (sgxl::dialog::s_state.status != SCE_COMMON_DIALOG_STATUS_RUNNING)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_RUNNING;
		}
		if (sgxl::dialog::s_state.mode != SCE_MSG_DIALOG_MODE_PROGRESS_BAR)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_SUPPORTED;
		}
		if (target != SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT)
		{
			sgxl::dialog::unlockState();
			return SCE_MSG_DIALOG_ERROR_PARAM;
		}
		uint64_t value = (uint64_t)sgxl::dialog::s_state.progressValue + (uint64_t)delta;
		if (value > 100u)
		{
			value = 100u;
		}
		sgxl::dialog::s_state.progressValue = (int)value;
		sgxl::dialog::unlockState();
		return SCE_OK;
	}

	SceInt32 sgxlMsgDialogProgressBarSetValue(SceMsgDialogProgressBarTarget target,
		SceUInt32 rate)
	{
		sgxl::dialog::lockState();
		if (sgxl::dialog::s_state.status != SCE_COMMON_DIALOG_STATUS_RUNNING)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_RUNNING;
		}
		if (sgxl::dialog::s_state.mode != SCE_MSG_DIALOG_MODE_PROGRESS_BAR)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_SUPPORTED;
		}
		if (target != SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT)
		{
			sgxl::dialog::unlockState();
			return SCE_MSG_DIALOG_ERROR_PARAM;
		}
		sgxl::dialog::s_state.progressValue = (rate > 100u) ? 100 : (int)rate;
		sgxl::dialog::unlockState();
		return SCE_OK;
	}

	SceInt32 sgxlMsgDialogProgressBarSetMsg(SceMsgDialogProgressBarTarget target,
		const SceChar8 *barMsg)
	{
		sgxl::dialog::lockState();
		if (sgxl::dialog::s_state.status != SCE_COMMON_DIALOG_STATUS_RUNNING)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_RUNNING;
		}
		if (sgxl::dialog::s_state.mode != SCE_MSG_DIALOG_MODE_PROGRESS_BAR)
		{
			sgxl::dialog::unlockState();
			return SCE_COMMON_DIALOG_ERROR_NOT_SUPPORTED;
		}
		if (target != SCE_MSG_DIALOG_PROGRESSBAR_TARGET_BAR_DEFAULT || barMsg == 0)
		{
			sgxl::dialog::unlockState();
			return SCE_MSG_DIALOG_ERROR_PARAM;
		}
		if (strlen((const char *)barMsg) >= sizeof(sgxl::dialog::s_state.barMsg))
		{
			sgxl::dialog::unlockState();
			return SCE_MSG_DIALOG_ERROR_PARAM;
		}
		sgxl::dialog::copyText(sgxl::dialog::s_state.barMsg,
			sizeof(sgxl::dialog::s_state.barMsg), (const char *)barMsg);
		sgxl::dialog::unlockState();
		return SCE_OK;
	}

	// ---- test diagnostics -----------------------------------------------------

	void sgxlMsgDialogDebugSetController(uint32_t buttons)
	{
		sgxl::dialog::s_controllerOverrideButtons = buttons;
		sgxl::dialog::s_controllerOverride = 1;
	}

	void sgxlMsgDialogDebugSetTouch(float normalizedX, float normalizedY, int down)
	{
		if (normalizedX < 0.0f) { normalizedX = 0.0f; }
		if (normalizedX > 1.0f) { normalizedX = 1.0f; }
		if (normalizedY < 0.0f) { normalizedY = 0.0f; }
		if (normalizedY > 1.0f) { normalizedY = 1.0f; }
		sgxl::dialog::s_touchOverrideX = normalizedX;
		sgxl::dialog::s_touchOverrideY = normalizedY;
		sgxl::dialog::s_touchOverrideDown = (down != 0) ? 1 : 0;
		sgxl::dialog::s_touchOverride = 1;
	}

	void sgxlMsgDialogDebugTouchButton(int buttonIndex, int down)
	{
		float nx = -1.0f;
		float ny = -1.0f;
		sgxl::dialog::lockState();
		if (buttonIndex >= 0 && buttonIndex < sgxl::dialog::s_state.touchRectCount &&
			buttonIndex < sgxl::dialog::kMaxButtons)
		{
			const sgxl::dialog::TouchButtonRect &rect =
				sgxl::dialog::s_state.touchRects[buttonIndex];
			nx = (rect.x0 + rect.x1) * 0.5f;
			ny = (rect.y0 + rect.y1) * 0.5f;
		}
		sgxl::dialog::unlockState();
		sgxl::dialog::s_touchOverrideX = nx;
		sgxl::dialog::s_touchOverrideY = ny;
		sgxl::dialog::s_touchOverrideDown = (down != 0) ? 1 : 0;
		sgxl::dialog::s_touchOverride = 1;
	}

	void sgxlMsgDialogDebugClearInput(void)
	{
		sgxl::dialog::s_controllerOverride = 0;
		sgxl::dialog::s_controllerOverrideButtons = 0u;
		sgxl::dialog::s_touchOverride = 0;
		sgxl::dialog::s_touchOverrideDown = 0;
		sgxl::dialog::s_touchOverrideX = 0.0f;
		sgxl::dialog::s_touchOverrideY = 0.0f;
	}
}
