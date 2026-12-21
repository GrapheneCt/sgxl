#ifndef SGXL_CORE_DIALOG_H
#define SGXL_CORE_DIALOG_H

#include <stdint.h>

namespace sgxl
{
	namespace dialog
	{
		// Non-zero only while a message dialog is RUNNING and therefore has to be drawn at
		// the next present. Library::present() tests this flag before doing anything else,
		// so an application with no active dialog pays exactly one load + branch per frame
		// (no GL calls, no controller polling, no allocations).
		extern volatile uint32_t g_renderActive;

		// Draw the active dialog overlay into the current display framebuffer. Called from
		// Library::present() before the application's frame is flushed/submitted, so the
		// overlay is recorded after all application draws and is always on top. Must only
		// be called when g_renderActive != 0; it polls dialog input, snapshots state, saves
		// and restores the whole GL state it touches, and returns immediately when input
		// closed the dialog in the meantime.
		void renderOverlay();

		// Drop any dialog state at library termination (clears g_renderActive and restores
		// front-touch sampling if sgxl started it but the app never called Term).
		void shutdown();
	}
}

#endif /* SGXL_CORE_DIALOG_H */
