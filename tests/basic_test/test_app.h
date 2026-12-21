/*
 * sgxl test app base - shared shell for all sgxl test applications.
 *
 * The shell provides:
 *  - sceAppUtil boot/teleport event handling and teleport server support;
 *  - a line based TCP command service (extensible command table);
 *  - a virtual frame loop with renderer hooks (TODO-SGXL);
 *  - a single main-thread UART/stdout logger.
 *
 * This header is intentionally free of SCE SDK includes so that test app
 * sources can include it freely; the implementation lives in test_app.cpp.
 *
 * A concrete test app derives from sgt::TestApp, overrides the protected
 * hooks it needs and instantiates itself in main():
 *
 *     class MyApp : public sgt::TestApp { ... };
 *     int main(void) { MyApp app; return app.run(); }
 */

#ifndef SGXL_TEST_APP_H
#define SGXL_TEST_APP_H

#include <stdarg.h>
#include <stdint.h>

namespace sgt
{
	/* --- shell limits / constants (kg_ = constant global, see REFERENCE.md) --- */

	const int32_t kg_maxClients = 4;
	const int32_t kg_maxCommandLength = 1024;
	const int32_t kg_maxCommands = 48;
	const int32_t kg_outputLength = 1024;
	const int32_t kg_launchArgumentLength = 1024;
	const int32_t kg_netMemorySize = 64 * 1024;
	const int32_t kg_teleportThreadStackSize = 16 * 1024;
	const uint32_t kg_teleportSendTimeoutUsec = 3 * 1000 * 1000;
	const uint32_t kg_teleportShutdownTimeoutUsec = 5 * 1000 * 1000;
	const uint32_t kg_defaultFramePeriodUsec = 16667;
	const uint32_t kg_heartbeatIntervalMsec = 5000;
	const int32_t kg_resultNone = 0x7FFFFFFF;
	const char *const kg_titleId = "TLDB00001";
	const char *const kg_defaultExtData = "sgxl_test";
	const char *const kg_protocolVersion = "1";

	/* --- time --- */

	uint64_t getProcessTimeUsec(void);
	uint32_t getProcessTimeMsec(void);

	/* Reads "key=<decimal int>" from a small UTF-8 flag file (e.g. ux0:data/sgxl_heap_opts.txt).
	 * Returns true when the key was found and sets *value. Used by the test apps for the
	 * SgxlOptions heap configuration tests. */
	bool readOptionInt(const char *path, const char *key, int32_t *value);

	/* --- UART / stdout logger ---
	 * Single writer: only the main thread may call these functions. The SCE tty
	 * stream is fragile when several threads write to it at the same time, so
	 * worker threads must never log directly (they publish results that the main
	 * thread logs on the next frame poll).
	 */

	class Logger
	{
	public:

		Logger();

		void setEnabled(bool enabled);
		bool isEnabled(void) const;

		void info(const char *format, ...);
		void error(const char *format, ...);

	private:

		void writeLine(const char *tag, const char *format, va_list args);

		bool m_enabled;
	};

	/* --- line based TCP command service ---
	 * One listener socket on an ephemeral port (reported by Teleport), up to
	 * kg_maxClients connections. Commands are newline terminated ASCII lines;
	 * every response is one newline terminated line. Commands are served from
	 * the main thread inside poll() so no extra render thread exists.
	 */

	class CommandService;

	typedef void (*CommandHandler)(void *context, CommandService &service, int32_t clientId, const char *args);

	struct CommandEntry
	{
		const char *m_name;
		const char *m_help;
		CommandHandler m_handler;
		void *m_context;
	};

	class CommandService
	{
	public:

		explicit CommandService(Logger &logger);
		~CommandService();

		int32_t start(void);
		void poll(void);
		void shutdown(void);

		void registerCommand(const char *name, const char *help, CommandHandler handler, void *context);
		int32_t getCommandCount(void) const;
		const CommandEntry &getCommand(int32_t index) const;

		void sendLine(int32_t clientId, const char *format, ...);
		void sendLineText(int32_t clientId, const char *text);

		void requestExit(void);
		bool isExitRequested(void) const;
		bool isRunning(void) const;
		uint16_t getPort(void) const;
		int32_t getClientCount(void) const;
		uint32_t getTotalCommands(void) const;

	private:

		struct Client
		{
			int32_t m_socket;
			int32_t m_lineLength;
			bool m_active;
			bool m_discardLine;
			char m_line[kg_maxCommandLength];
		};

		void acceptClients(void);
		void readClient(int32_t index);
		void closeClient(int32_t index);
		void processLine(int32_t index);
		void sendRaw(int32_t clientId, const char *data, int32_t length);
		int32_t findFreeClient(void) const;
		int32_t findCommand(const char *name, int32_t nameLength) const;

		Logger &m_logger;
		CommandEntry m_commands[kg_maxCommands];
		int32_t m_commandCount;
		Client m_clients[kg_maxClients];
		int32_t m_listener;
		int32_t m_lastAcceptError;
		bool m_running;
		bool m_exitRequested;
		uint16_t m_port;
		uint32_t m_totalCommands;
	};

	/* --- SceNet lifecycle --- */

	class NetManager
	{
	public:

		NetManager();
		~NetManager();

		int32_t initialize(Logger &logger);
		void shutdown(void);
		bool isInitialized(void) const;

	private:

		bool m_netInitialized;
		bool m_moduleLoaded;
	};

	/* --- Teleport server support ---
	 * The initial info send is blocking (the Teleport client handshake), so it
	 * runs on a small worker thread like the official api_teleport sample does;
	 * the main thread only queues requests and logs the results. Only one call
	 * to sceTeleportServerSendInitialInfo() is in flight at a time (the SDK
	 * documents the function as not multi-thread safe).
	 */

	class TeleportServer
	{
	public:

		TeleportServer();
		~TeleportServer();

		int32_t initialize(const char *extData, Logger &logger);
		void shutdown(void);
		bool isInitialized(void) const;

		void requestInitialInfo(uint16_t port);
		void poll(void);

	private:

		static int32_t threadEntry(uint32_t argSize, void *argBlock);
		int32_t workerMain(void);
		int32_t sendInitialInfo(void);

		int32_t m_threadId;
		int32_t m_semaphoreId;
		bool m_moduleLoaded;
		bool m_initialized;
		bool m_stopRequested;
		const char *m_extData;
		uint16_t m_port;
		volatile int32_t m_lastResult;
		Logger *m_logger;
	};

	/* --- test app base ---
	 * run() owns the whole application lifecycle: SCE init, network, TCP command
	 * service, Teleport server, virtual frame loop and a clean shutdown path.
	 * Concrete test apps override the protected hooks below.
	 */

	class TestApp
	{
	public:

		TestApp();
		virtual ~TestApp();

		int32_t run(void);

	protected:

		/* ---- renderer / test hooks (TODO-SGXL) ------------------------------
		 * These are the extension points for the sgxl test apps. The base
		 * implementation is empty on purpose: the renderer test apps (gl1/gl2)
		 * override them to initialize sgxl, draw a frame and tear down.
		 */

		/* TODO-SGXL: return the application name used in UART logs. */
		virtual const char *getAppName(void) const;

		/* TODO-SGXL: additional data announced through the Teleport handshake. */
		virtual const char *getTeleportExtData(void) const;

		/* TODO-SGXL: initialize the renderer (sgxl context, display, shaders).
		 * Called once after the network/TCP/Teleport services are ready.
		 * Return a negative SCE error code to abort startup cleanly. */
		virtual int32_t onInitialize(void);

		/* TODO-SGXL: draw and present one virtual frame. Called once per frame,
		 * exactly like a game frame; deltaUsec is the time since the previous
		 * frame start. The base app has no GPU/display code. */
		virtual void onFrame(uint32_t frameIndex, uint32_t deltaUsec);

		/* TODO-SGXL: tear the renderer down. Called once before SCE shutdown. */
		virtual void onShutdown(void);

		/* Called for every Teleport launch/re-launch argument (PC -> app). */
		virtual void onTeleportLaunch(const char *launchArgument);

		/* TODO-SGXL: register app specific commands (render tests, texture
		 * tests, ...). Core commands are registered by the shell itself. */
		virtual void registerAppCommands(CommandService &service);

		/* ---- helpers for concrete test apps ---- */

		Logger &getLog(void);
		CommandService &getCommands(void);
		TeleportServer &getTeleportServer(void);

		uint32_t getUptimeMsec(void) const;
		uint32_t getFrameIndex(void) const;
		int32_t getFramePeriodUsec(void) const;
		void setFramePeriodUsec(int32_t usec);

		void requestExit(void);
		bool isTeleportLaunch(void) const;
		const char *getLaunchArgument(void) const;

	private:

		static TestApp *getApp(void *context);

		static void commandPing(void *context, CommandService &service, int32_t clientId, const char *args);
		static void commandInfo(void *context, CommandService &service, int32_t clientId, const char *args);
		static void commandHelp(void *context, CommandService &service, int32_t clientId, const char *args);
		static void commandEcho(void *context, CommandService &service, int32_t clientId, const char *args);
		static void commandRate(void *context, CommandService &service, int32_t clientId, const char *args);
		static void commandExit(void *context, CommandService &service, int32_t clientId, const char *args);
		static void commandCrash(void *context, CommandService &service, int32_t clientId, const char *args);

		void registerCoreCommands(void);
		int32_t initializeSce(void);
		int32_t initializeNetwork(void);
		int32_t initializeCommandService(void);
		int32_t initializeTeleportServer(void);
		void pollAppEvents(void);
		void applyLaunchArgument(const char *argument);
		void shutdownAll(void);

		Logger m_log;
		CommandService m_commands;
		NetManager m_net;
		TeleportServer m_teleport;
		uint64_t m_startTimeUsec;
		uint64_t m_lastFrameTimeUsec;
		uint32_t m_lastHeartbeatMsec;
		uint32_t m_frameIndex;
		uint32_t m_framePeriodUsec;
		uint64_t m_autoExitDeadlineUsec;
		bool m_exitRequested;
		bool m_teleportLaunch;
		bool m_appUtilInitialized;
		char m_launchArgument[kg_launchArgumentLength];
	};
}

#endif /* SGXL_TEST_APP_H */
