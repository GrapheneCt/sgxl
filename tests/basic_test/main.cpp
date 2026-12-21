/*
 * sgxl test app base - basic_test application.
 *
 * This is the reference application for the shared sgxl test app shell. It
 * exercises the whole lifecycle (Teleport handshake, TCP commands, virtual
 * frame loop, clean exit) without a renderer. Renderer test applications are
 * built the same way: derive from sgt::TestApp, override the TODO-SGXL hooks
 * and instantiate the app in main().
 */

#include "test_app.h"

/* SCE libc heap upper limit (SDK convention, the name is fixed by the SDK so
 * it cannot use the g_ prefix). The shell itself only uses static/stack
 * storage; renderer test apps may allocate. */
unsigned int sceLibcHeapSize = 4 * 1024 * 1024;

namespace
{
	class BasicTestApp : public sgt::TestApp
	{
	protected:

		virtual const char *getAppName(void) const
		{
			return "basic_test";
		}

		virtual int32_t onInitialize(void)
		{
			/* TODO-SGXL: initialize the renderer here (driver/display context). */
			getLog().info("renderer hook not attached yet (TODO-SGXL)");
			return 0;
		}

		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec)
		{
			/* TODO-SGXL: render and present one frame here. */
			(void)frameIndex;
			(void)deltaUsec;
		}

		virtual void onShutdown(void)
		{
			/* TODO-SGXL: tear the renderer down here. */
		}

		virtual void registerAppCommands(sgt::CommandService &service)
		{
			/* Example of an app specific command: sgxl test apps register their
			 * own render/texture/shader commands here. */
			service.registerCommand("basic", "basic_test example app command", &BasicTestApp::commandBasic, this);
		}

	private:

		static void commandBasic(void *context, sgt::CommandService &service, int32_t clientId, const char *args)
		{
			(void)args;

			BasicTestApp *app = static_cast<BasicTestApp *>(context);
			service.sendLine(clientId, "app=%s renderer=none frame_period_us=%d protocol=v%s",
				app->getAppName(),
				app->getFramePeriodUsec(),
				sgt::kg_protocolVersion);
		}
	};
}

int main(void)
{
	BasicTestApp app;
	return app.run();
}
