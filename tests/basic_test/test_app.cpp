/*
 * sgxl test app base - implementation.
 *
 * See test_app.h for the shell contract. This file is the only place that
 * talks to the SCE run-time libraries used by the shell (apputil, net,
 * sysmodule, kernel, libdbg, teleport server).
 */

#include "test_app.h"

#if defined(SGXL_TEST_APP_SGXL)
#include "sgxl_test_options.h"
#endif

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include <apputil.h>
#include <kernel.h>
#include <libdbg.h>
#include <libsysmodule.h>
#include <net.h>
#include <teleport/teleport_server.h>

#ifdef _DEBUG
#define SGT_ASSERT(condition) SCE_DBG_ALWAYS_ASSERT(condition)
#else
#define SGT_ASSERT(condition) ((void)0)
#endif

namespace
{
	/* SceNet needs a caller provided working memory pool (sceNetInit). It is
	 * intentionally kept out of the app class so the size is compile time
	 * constant; no other translation unit references it. */
	uint8_t s_netMemoryPool[sgt::kg_netMemorySize];

	bool isWouldBlock(int32_t result)
	{
		if (result == SCE_NET_ERROR_EAGAIN || result == SCE_NET_ERROR_EWOULDBLOCK)
		{
			return true;
		}

		if (result < 0)
		{
			int32_t netError = sce_net_errno;
			if (netError == SCE_NET_EAGAIN || netError == SCE_NET_EWOULDBLOCK)
			{
				return true;
			}
		}

		return false;
	}

	bool parseUint32(const char *text, uint32_t &value)
	{
		if (text == 0)
		{
			return false;
		}

		while (*text == ' ' || *text == '\t')
		{
			text++;
		}

		if (*text < '0' || *text > '9')
		{
			return false;
		}

		uint32_t result = 0;
		while (*text >= '0' && *text <= '9')
		{
			uint32_t digit = (uint32_t)(*text - '0');
			if (result > 429496729U)
			{
				return false;
			}

			result = (result * 10U) + digit;
			text++;
		}

		while (*text == ' ' || *text == '\t' || *text == '\r')
		{
			text++;
		}

		if (*text != 0)
		{
			return false;
		}

		value = result;
		return true;
	}
}

namespace sgt
{
	uint64_t getProcessTimeUsec(void)
	{
		return (uint64_t)sceKernelGetProcessTimeWide();
	}

	uint32_t getProcessTimeMsec(void)
	{
		return (uint32_t)(getProcessTimeUsec() / 1000U);
	}

	/* ------------------------------------------------------------------------- */
	/* Logger                                                                     */
	/* ------------------------------------------------------------------------- */

	Logger::Logger() : m_enabled(true)
	{
	}

	void Logger::setEnabled(bool enabled)
	{
		m_enabled = enabled;
	}

	bool Logger::isEnabled(void) const
	{
		return m_enabled;
	}

	void Logger::info(const char *format, ...)
	{
		va_list args;
		va_start(args, format);
		writeLine("", format, args);
		va_end(args);
	}

	void Logger::error(const char *format, ...)
	{
		va_list args;
		va_start(args, format);
		writeLine("error: ", format, args);
		va_end(args);
	}

	void Logger::writeLine(const char *tag, const char *format, va_list args)
	{
		if (!m_enabled)
		{
			return;
		}

		char buffer[kg_outputLength];
		vsnprintf(buffer, sizeof(buffer), format, args);

		/* Only the main thread logs; the SCE tty is not safe for concurrent
		 * writers, so the shell never prints from the Teleport worker. */
		printf("[app] %s%s\n", tag, buffer);
		fflush(stdout);
	}

	/* ------------------------------------------------------------------------- */
	/* CommandService                                                             */
	/* ------------------------------------------------------------------------- */

	CommandService::CommandService(Logger &logger) :
		m_logger(logger),
		m_commandCount(0),
		m_listener(-1),
		m_lastAcceptError(0),
		m_running(false),
		m_exitRequested(false),
		m_port(0),
		m_totalCommands(0)
	{
		for (int32_t i = 0; i < kg_maxCommands; i++)
		{
			m_commands[i].m_name = 0;
			m_commands[i].m_help = 0;
			m_commands[i].m_handler = 0;
			m_commands[i].m_context = 0;
		}

		for (int32_t i = 0; i < kg_maxClients; i++)
		{
			m_clients[i].m_socket = -1;
			m_clients[i].m_lineLength = 0;
			m_clients[i].m_active = false;
			m_clients[i].m_discardLine = false;
			m_clients[i].m_line[0] = 0;
		}
	}

	CommandService::~CommandService()
	{
		shutdown();
	}

	int32_t CommandService::start(void)
	{
		if (m_running)
		{
			return 0;
		}

		m_listener = sceNetSocket("sgxl_test_cmd", SCE_NET_AF_INET, SCE_NET_SOCK_STREAM, 0);
		if (m_listener < 0)
		{
			m_logger.error("sceNetSocket() failed (0x%08X errno=%d)", (uint32_t)m_listener, sce_net_errno);
			return m_listener;
		}

		int32_t option = 1;
		int32_t result = sceNetSetsockopt(m_listener, SCE_NET_SOL_SOCKET, SCE_NET_SO_REUSEADDR, &option, sizeof(option));
		if (result < 0)
		{
			m_logger.error("sceNetSetsockopt(SO_REUSEADDR) failed (0x%08X errno=%d)", (uint32_t)result, sce_net_errno);
		}

		SceNetSockaddrIn address;
		memset(&address, 0, sizeof(address));
		address.sin_len = (SceUChar8)sizeof(address);
		address.sin_family = SCE_NET_AF_INET;
		address.sin_port = sceNetHtons(0);
		address.sin_addr.s_addr = sceNetHtonl(SCE_NET_INADDR_ANY);

		result = sceNetBind(m_listener, &address, sizeof(address));
		if (result < 0)
		{
			m_logger.error("sceNetBind() failed (0x%08X errno=%d)", (uint32_t)result, sce_net_errno);
			sceNetSocketClose(m_listener);
			m_listener = -1;
			return result;
		}

		SceNetSockInfo socketInfo;
		memset(&socketInfo, 0, sizeof(socketInfo));
		result = sceNetGetSockInfo(m_listener, &socketInfo, 1, 0);
		if (result < 0)
		{
			m_logger.error("sceNetGetSockInfo() failed (0x%08X errno=%d)", (uint32_t)result, sce_net_errno);
			sceNetSocketClose(m_listener);
			m_listener = -1;
			return result;
		}

		m_port = (uint16_t)sceNetHtons(socketInfo.local_port);

		result = sceNetListen(m_listener, kg_maxClients);
		if (result < 0)
		{
			m_logger.error("sceNetListen() failed (0x%08X errno=%d)", (uint32_t)result, sce_net_errno);
			sceNetSocketClose(m_listener);
			m_listener = -1;
			return result;
		}

		/* Non-blocking listener: accept() has to poll inside the frame loop. */
		option = 1;
		result = sceNetSetsockopt(m_listener, SCE_NET_SOL_SOCKET, SCE_NET_SO_NBIO, &option, sizeof(option));
		if (result < 0)
		{
			m_logger.error("sceNetSetsockopt(SO_NBIO) failed (0x%08X errno=%d)", (uint32_t)result, sce_net_errno);
			sceNetSocketClose(m_listener);
			m_listener = -1;
			return result;
		}

		m_running = true;
		m_exitRequested = false;
		m_totalCommands = 0;
		return 0;
	}

	void CommandService::poll(void)
	{
		if (!m_running)
		{
			return;
		}

		acceptClients();

		for (int32_t i = 0; i < kg_maxClients; i++)
		{
			if (m_clients[i].m_active)
			{
				readClient(i);
			}
		}
	}

	void CommandService::shutdown(void)
	{
		for (int32_t i = 0; i < kg_maxClients; i++)
		{
			if (m_clients[i].m_active)
			{
				closeClient(i);
			}
		}

		if (m_listener >= 0)
		{
			sceNetSocketClose(m_listener);
			m_listener = -1;
		}

		m_running = false;
	}

	void CommandService::registerCommand(const char *name, const char *help, CommandHandler handler, void *context)
	{
		if (name == 0 || handler == 0)
		{
			m_logger.error("registerCommand(): invalid argument");
			return;
		}

		if (m_commandCount >= kg_maxCommands)
		{
			m_logger.error("registerCommand(\"%s\"): command table full", name);
			return;
		}

		for (int32_t i = 0; i < m_commandCount; i++)
		{
			if (strcmp(m_commands[i].m_name, name) == 0)
			{
				m_logger.error("registerCommand(\"%s\"): duplicate command", name);
				return;
			}
		}

		CommandEntry &entry = m_commands[m_commandCount];
		entry.m_name = name;
		entry.m_help = (help != 0) ? help : "";
		entry.m_handler = handler;
		entry.m_context = context;
		m_commandCount++;
	}

	int32_t CommandService::getCommandCount(void) const
	{
		return m_commandCount;
	}

	const CommandEntry &CommandService::getCommand(int32_t index) const
	{
		SGT_ASSERT(index >= 0 && index < m_commandCount);
		return m_commands[index];
	}

	void CommandService::sendLine(int32_t clientId, const char *format, ...)
	{
		char buffer[kg_outputLength];
		va_list args;
		va_start(args, format);
		vsnprintf(buffer, sizeof(buffer), format, args);
		va_end(args);
		sendLineText(clientId, buffer);
	}

	void CommandService::sendLineText(int32_t clientId, const char *text)
	{
		if (clientId < 0 || clientId >= kg_maxClients || !m_clients[clientId].m_active)
		{
			return;
		}

		int32_t length = (int32_t)strlen(text);
		if (length > 0)
		{
			sendRaw(clientId, text, length);
		}

		sendRaw(clientId, "\n", 1);
	}

	void CommandService::requestExit(void)
	{
		m_exitRequested = true;
	}

	bool CommandService::isExitRequested(void) const
	{
		return m_exitRequested;
	}

	bool CommandService::isRunning(void) const
	{
		return m_running;
	}

	uint16_t CommandService::getPort(void) const
	{
		return m_port;
	}

	int32_t CommandService::getClientCount(void) const
	{
		int32_t count = 0;
		for (int32_t i = 0; i < kg_maxClients; i++)
		{
			if (m_clients[i].m_active)
			{
				count++;
			}
		}

		return count;
	}

	uint32_t CommandService::getTotalCommands(void) const
	{
		return m_totalCommands;
	}

	void CommandService::acceptClients(void)
	{
		for (;;)
		{
			SceNetSockaddrIn clientAddress;
			memset(&clientAddress, 0, sizeof(clientAddress));
			SceNetSocklen_t addressLength = sizeof(clientAddress);

			int32_t socketId = sceNetAccept(m_listener, &clientAddress, &addressLength);
			if (socketId < 0)
			{
				if (isWouldBlock(socketId))
				{
					m_lastAcceptError = 0;
					return;
				}

				/* Log a persistent accept failure once instead of every frame. */
				if (socketId != m_lastAcceptError)
				{
					m_lastAcceptError = socketId;
					m_logger.error("sceNetAccept() failed (0x%08X errno=%d)", (uint32_t)socketId, sce_net_errno);
				}

				return;
			}

			m_lastAcceptError = 0;

			int32_t index = findFreeClient();
			if (index < 0)
			{
				m_logger.error("connection rejected: all %d client slots in use", kg_maxClients);
				sceNetSocketClose(socketId);
				continue;
			}

			/* Accepted sockets should use blocking send() for short command
			 * replies; reads use SCE_NET_MSG_DONTWAIT so the frame loop never
			 * blocks on a slow client. */
			int32_t option = 0;
			sceNetSetsockopt(socketId, SCE_NET_SOL_SOCKET, SCE_NET_SO_NBIO, &option, sizeof(option));

			Client &client = m_clients[index];
			client.m_socket = socketId;
			client.m_lineLength = 0;
			client.m_discardLine = false;
			client.m_active = true;
			client.m_line[0] = 0;

			m_logger.info("client %d connected (%d active)", index, getClientCount());
		}
	}

	void CommandService::readClient(int32_t index)
	{
		char buffer[512];
		Client &client = m_clients[index];

		int32_t received = sceNetRecv(client.m_socket, buffer, sizeof(buffer), SCE_NET_MSG_DONTWAIT);
		if (received == 0)
		{
			closeClient(index);
			return;
		}

		if (received < 0)
		{
			if (isWouldBlock(received))
			{
				return;
			}

			m_logger.error("sceNetRecv(client %d) failed (0x%08X errno=%d)", index, (uint32_t)received, sce_net_errno);
			closeClient(index);
			return;
		}

		for (int32_t i = 0; i < received; i++)
		{
			char character = buffer[i];

			if (character == '\n')
			{
				processLine(index);
				client.m_lineLength = 0;
				client.m_discardLine = false;
				continue;
			}

			if (character == '\r')
			{
				continue;
			}

			if (client.m_discardLine)
			{
				continue;
			}

			if (client.m_lineLength >= (kg_maxCommandLength - 1))
			{
				client.m_discardLine = true;
				client.m_lineLength = 0;
				sendLine(index, "error: line too long (max %d bytes)", kg_maxCommandLength - 1);
				continue;
			}

			client.m_line[client.m_lineLength] = character;
			client.m_lineLength++;
			client.m_line[client.m_lineLength] = 0;
		}
	}

	void CommandService::closeClient(int32_t index)
	{
		Client &client = m_clients[index];
		if (!client.m_active)
		{
			return;
		}

		if (client.m_socket >= 0)
		{
			sceNetSocketClose(client.m_socket);
		}

		client.m_socket = -1;
		client.m_lineLength = 0;
		client.m_discardLine = false;
		client.m_active = false;
		m_logger.info("client %d disconnected (%d active)", index, getClientCount());
	}

	void CommandService::processLine(int32_t index)
	{
		Client &client = m_clients[index];
		if (!client.m_active)
		{
			return;
		}

		int32_t length = client.m_lineLength;
		while (length > 0 && (client.m_line[length - 1] == ' ' || client.m_line[length - 1] == '\t'))
		{
			length--;
		}

		client.m_line[length] = 0;
		if (length == 0)
		{
			return;
		}

		char name[64];
		int32_t nameLength = 0;
		while (client.m_line[nameLength] != 0 && client.m_line[nameLength] != ' ' && client.m_line[nameLength] != '\t')
		{
			nameLength++;
		}

		if (nameLength >= (int32_t)sizeof(name))
		{
			sendLine(index, "error: command name too long");
			return;
		}

		for (int32_t i = 0; i < nameLength; i++)
		{
			name[i] = client.m_line[i];
		}

		name[nameLength] = 0;

		const char *args = client.m_line + nameLength;
		while (*args == ' ' || *args == '\t')
		{
			args++;
		}

		m_totalCommands++;

		int32_t commandIndex = findCommand(name, nameLength);
		if (commandIndex < 0)
		{
			m_logger.info("rx: unknown command \"%s\" (client %d)", name, index);
			sendLine(index, "error: unknown command \"%s\" (try help)", name);
			return;
		}

		m_logger.info("rx: %s (client %d)", name, index);

		const CommandEntry &entry = m_commands[commandIndex];
		entry.m_handler(entry.m_context, *this, index, args);
	}

	void CommandService::sendRaw(int32_t clientId, const char *data, int32_t length)
	{
		if (clientId < 0 || clientId >= kg_maxClients)
		{
			return;
		}

		Client &client = m_clients[clientId];
		if (!client.m_active || client.m_socket < 0)
		{
			return;
		}

		int32_t offset = 0;
		int32_t retries = 0;
		while (offset < length)
		{
			int32_t sent = sceNetSend(client.m_socket, data + offset, (SceSize)(length - offset), 0);
			if (sent > 0)
			{
				offset += sent;
				retries = 0;
				continue;
			}

			if (isWouldBlock(sent) && retries < 100)
			{
				retries++;
				sceKernelDelayThread(1000);
				continue;
			}

			m_logger.error("sceNetSend(client %d) failed (0x%08X errno=%d)", clientId, (uint32_t)sent, sce_net_errno);
			closeClient(clientId);
			return;
		}
	}

	int32_t CommandService::findFreeClient(void) const
	{
		for (int32_t i = 0; i < kg_maxClients; i++)
		{
			if (!m_clients[i].m_active)
			{
				return i;
			}
		}

		return -1;
	}

	int32_t CommandService::findCommand(const char *name, int32_t nameLength) const
	{
		for (int32_t i = 0; i < m_commandCount; i++)
		{
			const char *commandName = m_commands[i].m_name;
			int32_t j = 0;
			while (j < nameLength && commandName[j] == name[j])
			{
				j++;
			}

			if (j == nameLength && commandName[j] == 0)
			{
				return i;
			}
		}

		return -1;
	}

	/* ------------------------------------------------------------------------- */
	/* NetManager                                                                 */
	/* ------------------------------------------------------------------------- */

	NetManager::NetManager() : m_netInitialized(false), m_moduleLoaded(false)
	{
	}

	NetManager::~NetManager()
	{
		shutdown();
	}

	int32_t NetManager::initialize(Logger &logger)
	{
		if (m_netInitialized)
		{
			return 0;
		}

		int32_t result = sceSysmoduleLoadModule(SCE_SYSMODULE_NET);
		if (result < 0)
		{
			logger.error("sceSysmoduleLoadModule(SCE_SYSMODULE_NET) failed (0x%08X)", (uint32_t)result);
			return result;
		}

		m_moduleLoaded = true;
		memset(s_netMemoryPool, 0, sizeof(s_netMemoryPool));

		SceNetInitParam param;
		memset(&param, 0, sizeof(param));
		param.memory = s_netMemoryPool;
		param.size = (int32_t)sizeof(s_netMemoryPool);
		param.flags = 0;

		result = sceNetInit(&param);
		if (result < 0)
		{
			logger.error("sceNetInit() failed (0x%08X)", (uint32_t)result);
			sceSysmoduleUnloadModule(SCE_SYSMODULE_NET);
			m_moduleLoaded = false;
			return result;
		}

		m_netInitialized = true;
		logger.info("sceNetInit() ok (%d byte pool)", (int32_t)sizeof(s_netMemoryPool));
		return 0;
	}

	void NetManager::shutdown(void)
	{
		if (m_netInitialized)
		{
			sceNetTerm();
			m_netInitialized = false;
		}

		if (m_moduleLoaded)
		{
			sceSysmoduleUnloadModule(SCE_SYSMODULE_NET);
			m_moduleLoaded = false;
		}
	}

	bool NetManager::isInitialized(void) const
	{
		return m_netInitialized;
	}

	/* ------------------------------------------------------------------------- */
	/* TeleportServer                                                             */
	/* ------------------------------------------------------------------------- */

	TeleportServer::TeleportServer() :
		m_threadId(-1),
		m_semaphoreId(-1),
		m_moduleLoaded(false),
		m_initialized(false),
		m_stopRequested(false),
		m_extData(0),
		m_port(0),
		m_lastResult(kg_resultNone),
		m_logger(0)
	{
	}

	TeleportServer::~TeleportServer()
	{
		shutdown();
	}

	int32_t TeleportServer::initialize(const char *extData, Logger &logger)
	{
		if (m_initialized)
		{
			return 0;
		}

		m_logger = &logger;
		m_extData = (extData != 0) ? extData : kg_defaultExtData;

		int32_t result = sceSysmoduleLoadModule(SCE_SYSMODULE_TELEPORT_SERVER);
		if (result < 0)
		{
			logger.error("sceSysmoduleLoadModule(SCE_SYSMODULE_TELEPORT_SERVER) failed (0x%08X)", (uint32_t)result);
			return result;
		}

		m_moduleLoaded = true;

		m_semaphoreId = sceKernelCreateSema("sgxl_teleport_sema", 0, 0, 8, 0);
		if (m_semaphoreId < 0)
		{
			logger.error("sceKernelCreateSema() failed (0x%08X)", (uint32_t)m_semaphoreId);
			sceSysmoduleUnloadModule(SCE_SYSMODULE_TELEPORT_SERVER);
			m_moduleLoaded = false;
			return m_semaphoreId;
		}

		m_threadId = sceKernelCreateThread("sgxl_teleport_info",
			&TeleportServer::threadEntry,
			SCE_KERNEL_DEFAULT_PRIORITY_USER,
			kg_teleportThreadStackSize,
			0,
			SCE_KERNEL_CPU_MASK_USER_ALL,
			0);
		if (m_threadId < 0)
		{
			logger.error("sceKernelCreateThread() failed (0x%08X)", (uint32_t)m_threadId);
			sceKernelDeleteSema(m_semaphoreId);
			m_semaphoreId = -1;
			sceSysmoduleUnloadModule(SCE_SYSMODULE_TELEPORT_SERVER);
			m_moduleLoaded = false;
			return m_threadId;
		}

		TeleportServer *threadArgument = this;
		result = sceKernelStartThread(m_threadId, sizeof(threadArgument), &threadArgument);
		if (result < 0)
		{
			logger.error("sceKernelStartThread() failed (0x%08X)", (uint32_t)result);
			sceKernelDeleteThread(m_threadId);
			m_threadId = -1;
			sceKernelDeleteSema(m_semaphoreId);
			m_semaphoreId = -1;
			sceSysmoduleUnloadModule(SCE_SYSMODULE_TELEPORT_SERVER);
			m_moduleLoaded = false;
			return result;
		}

		m_initialized = true;
		logger.info("teleport server module loaded (ext_data=%s)", m_extData);
		return 0;
	}

	void TeleportServer::shutdown(void)
	{
		if (!m_initialized && m_threadId < 0 && m_semaphoreId < 0 && !m_moduleLoaded)
		{
			return;
		}

		if (m_semaphoreId >= 0)
		{
			m_stopRequested = true;
			sceKernelSignalSema(m_semaphoreId, 1);
		}

		if (m_threadId >= 0)
		{
			SceUInt32 timeout = kg_teleportShutdownTimeoutUsec;
			int32_t result = sceKernelWaitThreadEnd(m_threadId, 0, &timeout);
			if (result < 0)
			{
				if (m_logger != 0)
				{
					m_logger->error("teleport worker did not stop cleanly (0x%08X)", (uint32_t)result);
				}

				/* The worker is most likely blocked in the Teleport handshake;
				 * wake it through the semaphore and give it one more chance. */
				if (m_semaphoreId >= 0)
				{
					sceKernelSignalSema(m_semaphoreId, 1);
				}

				sceKernelDeleteSema(m_semaphoreId);
				m_semaphoreId = -1;
			}

			sceKernelDeleteThread(m_threadId);
			m_threadId = -1;
		}

		if (m_semaphoreId >= 0)
		{
			sceKernelDeleteSema(m_semaphoreId);
			m_semaphoreId = -1;
		}

		if (m_moduleLoaded)
		{
			sceSysmoduleUnloadModule(SCE_SYSMODULE_TELEPORT_SERVER);
			m_moduleLoaded = false;
		}

		m_initialized = false;
	}

	bool TeleportServer::isInitialized(void) const
	{
		return m_initialized;
	}

	void TeleportServer::requestInitialInfo(uint16_t port)
	{
		m_port = port;

		if (m_threadId < 0 || m_semaphoreId < 0)
		{
			/* Thread creation failed earlier: degrade to a main-thread send.
			 * The handshake normally completes in milliseconds because the PC
			 * Teleport client is blocked waiting for this data. */
			m_lastResult = sendInitialInfo();
			return;
		}

		int32_t result = sceKernelSignalSema(m_semaphoreId, 1);
		if (result < 0)
		{
			m_lastResult = result;
		}
	}

	void TeleportServer::poll(void)
	{
		int32_t result = m_lastResult;
		if (result == kg_resultNone)
		{
			return;
		}

		m_lastResult = kg_resultNone;

		/* Logged by the main thread only; the worker never touches stdio. */
		if (m_logger == 0)
		{
			return;
		}

		if (result == 0)
		{
			m_logger->info("teleport initial info sent (port=%u)", (unsigned int)m_port);
		}
		else
		{
			m_logger->error("teleport initial info failed (0x%08X)", (uint32_t)result);
		}
	}

	int32_t TeleportServer::threadEntry(uint32_t argSize, void *argBlock)
	{
		(void)argSize;

		TeleportServer **threadArgument = static_cast<TeleportServer **>(argBlock);
		if (threadArgument == 0 || *threadArgument == 0)
		{
			return -1;
		}

		return (*threadArgument)->workerMain();
	}

	int32_t TeleportServer::workerMain(void)
	{
		for (;;)
		{
			int32_t result = sceKernelWaitSema(m_semaphoreId, 1, 0);
			if (result < 0)
			{
				break;
			}

			if (m_stopRequested)
			{
				break;
			}

			m_lastResult = sendInitialInfo();
		}

		return 0;
	}

	int32_t TeleportServer::sendInitialInfo(void)
	{
		SceTeleportServerInitialInfo info;
		memset(&info, 0, sizeof(info));
		info.status = SCE_TELEPORT_SERVER_STATUS_DEFAULT;
		info.extData = reinterpret_cast<const SceChar8 *>(m_extData);
		info.port = m_port;

		return sceTeleportServerSendInitialInfo(&info, kg_teleportSendTimeoutUsec);
	}

	/* ------------------------------------------------------------------------- */
	/* TestApp                                                                    */
	/* ------------------------------------------------------------------------- */

	TestApp::TestApp() :
		m_log(),
		m_commands(m_log),
		m_net(),
		m_teleport(),
		m_startTimeUsec(0),
		m_lastFrameTimeUsec(0),
		m_lastHeartbeatMsec(0),
		m_frameIndex(0),
		m_framePeriodUsec(kg_defaultFramePeriodUsec),
		m_autoExitDeadlineUsec(0),
		m_exitRequested(false),
		m_teleportLaunch(false),
		m_appUtilInitialized(false)
	{
		m_launchArgument[0] = 0;
	}

	TestApp::~TestApp()
	{
	}

	int32_t TestApp::run(void)
	{
		m_startTimeUsec = getProcessTimeUsec();
		m_lastFrameTimeUsec = m_startTimeUsec;
		m_lastHeartbeatMsec = 0;
		m_frameIndex = 0;
		m_framePeriodUsec = kg_defaultFramePeriodUsec;
		m_autoExitDeadlineUsec = 0;
		m_exitRequested = false;
		m_teleportLaunch = false;
		m_appUtilInitialized = false;
		m_launchArgument[0] = 0;

		m_log.info("%s: sgxl test app base v%s starting (title_id=%s)", getAppName(), kg_protocolVersion, kg_titleId);

		if (initializeSce() < 0)
		{
			m_log.error("sceAppUtil initialization failed, exiting");
			return 1;
		}

		if (initializeNetwork() < 0)
		{
			m_log.error("network initialization failed, exiting");
			shutdownAll();
			return 1;
		}

		if (initializeCommandService() < 0)
		{
			m_log.error("tcp command service initialization failed, exiting");
			shutdownAll();
			return 1;
		}

		if (initializeTeleportServer() < 0)
		{
			m_log.error("teleport server initialization failed; teleport launch will not work");
		}

		registerCoreCommands();
		registerAppCommands(m_commands);

		/* Answer the Teleport handshake before the renderer comes up: app init
		 * (sgxl driver, shader compile, ...) must not make the PC launch time
		 * out, and command handlers are only dispatched later from the frame
		 * loop, so registering them first is enough. */
		if (m_teleportLaunch)
		{
			m_log.info("launched by teleport; sending initial info");
			if (m_teleport.isInitialized())
			{
				m_teleport.requestInitialInfo(m_commands.getPort());
			}
			else
			{
				m_log.error("teleport server is not initialized; handshake cannot complete");
			}
		}
		else
		{
			m_log.info("not launched by teleport; waiting for teleport launch events");
		}

#if defined(SGXL_TEST_APP_SGXL)
		// Translate the test flag files into SgxlOptions/SgxlOptionsExt and hand
		// them to the VGL compatibility layer before any vglInit*() call in onInitialize.
		sgt::applyLegacyLibraryOptions();
#endif
		int32_t result = onInitialize();
		if (result < 0)
		{
			m_log.error("app onInitialize() failed (0x%08X)", (uint32_t)result);
			onShutdown();
			shutdownAll();
			return 1;
		}

		m_log.info("ready: tcp_port=%u ext_data=%s frame_period_us=%u protocol=v%s",
			(unsigned int)m_commands.getPort(), getTeleportExtData(), (unsigned int)m_framePeriodUsec, kg_protocolVersion);

		while (!m_exitRequested)
		{
			uint64_t frameStartUsec = getProcessTimeUsec();

			m_commands.poll();
			pollAppEvents();
			m_teleport.poll();

			if (m_commands.isExitRequested())
			{
				m_exitRequested = true;
			}

			if (m_autoExitDeadlineUsec != 0 && getProcessTimeUsec() >= m_autoExitDeadlineUsec)
			{
				m_log.info("launch argument autoexit timer reached");
				m_exitRequested = true;
			}

			if (m_exitRequested)
			{
				break;
			}

			uint32_t deltaUsec = (m_frameIndex == 0) ? 0 : (uint32_t)(frameStartUsec - m_lastFrameTimeUsec);
			m_lastFrameTimeUsec = frameStartUsec;

			onFrame(m_frameIndex, deltaUsec);
			m_frameIndex++;

			uint32_t uptimeMsec = getUptimeMsec();
			if ((uptimeMsec - m_lastHeartbeatMsec) >= kg_heartbeatIntervalMsec)
			{
				m_lastHeartbeatMsec = uptimeMsec;
				m_log.info("heartbeat: frame=%u uptime_ms=%u clients=%d commands=%u",
					(unsigned int)m_frameIndex,
					(unsigned int)uptimeMsec,
					m_commands.getClientCount(),
					(unsigned int)m_commands.getTotalCommands());
			}

			if (m_framePeriodUsec > 0)
			{
				uint64_t elapsedUsec = getProcessTimeUsec() - frameStartUsec;
				if (elapsedUsec < (uint64_t)m_framePeriodUsec)
				{
					sceKernelDelayThread((SceUInt32)(m_framePeriodUsec - (uint32_t)elapsedUsec));
				}
			}
		}

		m_log.info("shutting down (frame=%u uptime_ms=%u)", (unsigned int)m_frameIndex, (unsigned int)getUptimeMsec());
		onShutdown();
		shutdownAll();
		m_log.info("exiting normally");
		return 0;
	}

	const char *TestApp::getAppName(void) const
	{
		return "test_app";
	}

	const char *TestApp::getTeleportExtData(void) const
	{
		return kg_defaultExtData;
	}

	int32_t TestApp::onInitialize(void)
	{
		/* TODO-SGXL: renderer initialization hook, filled by the gl1/gl2 test
		 * apps. The base shell has no renderer. */
		return 0;
	}

	void TestApp::onFrame(uint32_t frameIndex, uint32_t deltaUsec)
	{
		/* TODO-SGXL: renderer frame hook, filled by the gl1/gl2 test apps. */
		(void)frameIndex;
		(void)deltaUsec;
	}

	void TestApp::onShutdown(void)
	{
		/* TODO-SGXL: renderer teardown hook, filled by the gl1/gl2 test apps. */
	}

	void TestApp::onTeleportLaunch(const char *launchArgument)
	{
		(void)launchArgument;
	}

	void TestApp::registerAppCommands(CommandService &service)
	{
		/* TODO-SGXL: app specific commands are registered by concrete test apps. */
		(void)service;
	}

	Logger &TestApp::getLog(void)
	{
		return m_log;
	}

	CommandService &TestApp::getCommands(void)
	{
		return m_commands;
	}

	TeleportServer &TestApp::getTeleportServer(void)
	{
		return m_teleport;
	}

	uint32_t TestApp::getUptimeMsec(void) const
	{
		uint64_t elapsed = getProcessTimeUsec() - m_startTimeUsec;
		return (uint32_t)(elapsed / 1000U);
	}

	uint32_t TestApp::getFrameIndex(void) const
	{
		return m_frameIndex;
	}

	int32_t TestApp::getFramePeriodUsec(void) const
	{
		return (int32_t)m_framePeriodUsec;
	}

	void TestApp::setFramePeriodUsec(int32_t usec)
	{
		if (usec < 0)
		{
			usec = 0;
		}

		m_framePeriodUsec = (uint32_t)usec;
	}

	void TestApp::requestExit(void)
	{
		m_exitRequested = true;
		m_commands.requestExit();
	}

	bool TestApp::isTeleportLaunch(void) const
	{
		return m_teleportLaunch;
	}

	const char *TestApp::getLaunchArgument(void) const
	{
		return m_launchArgument;
	}

	TestApp *TestApp::getApp(void *context)
	{
		TestApp *app = static_cast<TestApp *>(context);
		SGT_ASSERT(app != 0);
		return app;
	}

	int32_t TestApp::initializeSce(void)
	{
		SceAppUtilInitParam initParam;
		memset(&initParam, 0, sizeof(initParam));

		SceAppUtilBootParam bootParam;
		memset(&bootParam, 0, sizeof(bootParam));

		int32_t result = sceAppUtilInit(&initParam, &bootParam);
		if (result < 0)
		{
			m_log.error("sceAppUtilInit() failed (0x%08X)", (uint32_t)result);
			return result;
		}

		m_appUtilInitialized = true;
		m_log.info("sceAppUtilInit() ok (boot_attr=0x%08X app_version=0x%08X)", (uint32_t)bootParam.attr, (uint32_t)bootParam.appVersion);

		SceAppUtilAppEventParam eventParam;
		memset(&eventParam, 0, sizeof(eventParam));

		result = sceAppUtilReceiveAppEvent(&eventParam);
		if (result == SCE_OK && eventParam.type == SCE_APPUTIL_APPEVENT_TYPE_TELEPORT)
		{
			m_teleportLaunch = true;

			SceAppUtilTeleportParam teleportParam;
			memset(&teleportParam, 0, sizeof(teleportParam));

			result = sceAppUtilAppEventParseTeleport(&eventParam, &teleportParam);
			if (result == SCE_OK)
			{
				const char *launchArgument = reinterpret_cast<const char *>(teleportParam.param);
				m_log.info("teleport launch argument: \"%s\"", launchArgument);
				applyLaunchArgument(launchArgument);
			}
			else
			{
				m_log.error("sceAppUtilAppEventParseTeleport() failed (0x%08X)", (uint32_t)result);
			}
		}
		else if (result == SCE_OK)
		{
			m_log.info("boot event type=%u (not teleport)", (unsigned int)eventParam.type);
		}
		else
		{
			m_log.info("not launched by teleport (sceAppUtilReceiveAppEvent=0x%08X)", (uint32_t)result);
		}

		return 0;
	}

	int32_t TestApp::initializeNetwork(void)
	{
		int32_t result = m_net.initialize(m_log);
		if (result < 0)
		{
			return result;
		}

		return 0;
	}

	int32_t TestApp::initializeCommandService(void)
	{
		int32_t result = m_commands.start();
		if (result < 0)
		{
			m_log.error("tcp command service start failed (0x%08X)", (uint32_t)result);
			return result;
		}

		m_log.info("tcp command service listening on port %u", (unsigned int)m_commands.getPort());
		return 0;
	}

	int32_t TestApp::initializeTeleportServer(void)
	{
		return m_teleport.initialize(getTeleportExtData(), m_log);
	}

	void TestApp::pollAppEvents(void)
	{
		SceAppUtilAppEventParam eventParam;
		memset(&eventParam, 0, sizeof(eventParam));

		int32_t result = sceAppUtilReceiveAppEvent(&eventParam);
		if (result != SCE_OK || eventParam.type != SCE_APPUTIL_APPEVENT_TYPE_TELEPORT)
		{
			return;
		}

		SceAppUtilTeleportParam teleportParam;
		memset(&teleportParam, 0, sizeof(teleportParam));

		result = sceAppUtilAppEventParseTeleport(&eventParam, &teleportParam);
		if (result != SCE_OK)
		{
			m_log.error("sceAppUtilAppEventParseTeleport() failed (0x%08X)", (uint32_t)result);
			return;
		}

		m_teleportLaunch = true;
		const char *launchArgument = reinterpret_cast<const char *>(teleportParam.param);
		m_log.info("teleport re-launch event: \"%s\"", launchArgument);
		applyLaunchArgument(launchArgument);
		onTeleportLaunch(launchArgument);

		if (m_teleport.isInitialized())
		{
			m_log.info("re-sending teleport initial info");
			m_teleport.requestInitialInfo(m_commands.getPort());
		}
	}

	void TestApp::applyLaunchArgument(const char *argument)
	{
		if (argument == 0)
		{
			return;
		}

		int32_t i = 0;
		while (argument[i] != 0 && i < (kg_launchArgumentLength - 1))
		{
			m_launchArgument[i] = argument[i];
			i++;
		}

		m_launchArgument[i] = 0;

		if (strcmp(m_launchArgument, "exit") == 0)
		{
			m_autoExitDeadlineUsec = getProcessTimeUsec() + (1000ULL * 1000ULL);
			m_log.info("launch argument \"exit\": terminating in 1000 ms");
			return;
		}

		if (strncmp(m_launchArgument, "autoexit=", 9) == 0)
		{
			uint32_t delayMsec = 0;
			if (parseUint32(m_launchArgument + 9, delayMsec))
			{
				m_autoExitDeadlineUsec = getProcessTimeUsec() + ((uint64_t)delayMsec * 1000ULL);
				m_log.info("launch argument autoexit: terminating in %u ms", (unsigned int)delayMsec);
			}
			else
			{
				m_log.error("invalid autoexit launch argument \"%s\"", m_launchArgument);
			}
		}
	}

	void TestApp::shutdownAll(void)
	{
		m_commands.shutdown();
		m_teleport.shutdown();
		m_net.shutdown();

		if (m_appUtilInitialized)
		{
			sceAppUtilShutdown();
			m_appUtilInitialized = false;
		}
	}

	void TestApp::registerCoreCommands(void)
	{
		m_commands.registerCommand("ping", "liveness check, replies pong", &TestApp::commandPing, this);
		m_commands.registerCommand("info", "one line status (title_id, app_port, teleport, uptime, frame)", &TestApp::commandInfo, this);
		m_commands.registerCommand("help", "list available commands", &TestApp::commandHelp, this);
		m_commands.registerCommand("echo", "echo <text>: send <text> back verbatim", &TestApp::commandEcho, this);
		m_commands.registerCommand("rate", "rate <fps>: virtual frame rate, 0 = unlimited", &TestApp::commandRate, this);
		m_commands.registerCommand("exit", "stop the app cleanly", &TestApp::commandExit, this);
		m_commands.registerCommand("quit", "alias of exit", &TestApp::commandExit, this);
		m_commands.registerCommand("crash", "deliberately crash (coredump workflow test)", &TestApp::commandCrash, this);
	}

	void TestApp::commandPing(void *context, CommandService &service, int32_t clientId, const char *args)
	{
		(void)context;
		(void)args;
		service.sendLineText(clientId, "pong");
	}

	void TestApp::commandInfo(void *context, CommandService &service, int32_t clientId, const char *args)
	{
		(void)args;

		TestApp *app = getApp(context);
		service.sendLine(clientId, "title_id=%s app_port=%u teleport=server uptime_ms=%u frame=%u clients=%d",
			kg_titleId,
			(unsigned int)app->m_commands.getPort(),
			(unsigned int)app->getUptimeMsec(),
			(unsigned int)app->m_frameIndex,
			app->m_commands.getClientCount());
	}

	void TestApp::commandHelp(void *context, CommandService &service, int32_t clientId, const char *args)
	{
		(void)context;
		(void)args;

		service.sendLineText(clientId, "commands (newline terminated lines, one response line each):");

		for (int32_t i = 0; i < service.getCommandCount(); i++)
		{
			const CommandEntry &entry = service.getCommand(i);
			service.sendLine(clientId, "  %s - %s", entry.m_name, entry.m_help);
		}
	}

	void TestApp::commandEcho(void *context, CommandService &service, int32_t clientId, const char *args)
	{
		(void)context;
		service.sendLineText(clientId, args);
	}

	void TestApp::commandRate(void *context, CommandService &service, int32_t clientId, const char *args)
	{
		TestApp *app = getApp(context);

		uint32_t fps = 0;
		if (!parseUint32(args, fps) || fps > 1000)
		{
			service.sendLineText(clientId, "error: usage: rate <fps> (0 = unlimited, 1..1000)");
			return;
		}

		int32_t periodUsec = 0;
		if (fps > 0)
		{
			periodUsec = (int32_t)(1000000U / fps);
		}

		app->setFramePeriodUsec(periodUsec);
		app->m_log.info("rate command: fps=%u period_us=%d", (unsigned int)fps, periodUsec);
		service.sendLine(clientId, "rate fps=%u period_us=%d", (unsigned int)fps, periodUsec);
	}

	void TestApp::commandExit(void *context, CommandService &service, int32_t clientId, const char *args)
	{
		(void)args;

		TestApp *app = getApp(context);
		service.sendLineText(clientId, "bye");
		app->m_log.info("exit command received (client %d, frame=%u)", clientId, (unsigned int)app->m_frameIndex);
		service.requestExit();
	}

	void TestApp::commandCrash(void *context, CommandService &service, int32_t clientId, const char *args)
	{
		(void)args;

		TestApp *app = getApp(context);
		app->m_log.info("crash command received (client %d): deliberate null write", clientId);
		service.sendLineText(clientId, "crashing");

		volatile int32_t *invalidAddress = reinterpret_cast<volatile int32_t *>(0);
		*invalidAddress = 0x5A5A5A5A;
	}

	bool readOptionInt(const char *path, const char *key, int32_t *value)
	{
		if (path == 0 || key == 0 || value == 0)
		{
			return false;
		}
		FILE *file = fopen(path, "rb");
		if (file == 0)
		{
			return false;
		}
		char buffer[1024];
		const size_t count = fread(buffer, 1, sizeof(buffer) - 1, file);
		fclose(file);
		buffer[count] = 0;
		const size_t keyLength = strlen(key);
		char *cursor = buffer;
		while (*cursor != 0)
		{
			while (*cursor == '\r' || *cursor == '\n' || *cursor == ' ' || *cursor == '\t')
			{
				cursor++;
			}
			char *line = cursor;
			while (*cursor != 0 && *cursor != '\n')
			{
				cursor++;
			}
			char *end = cursor;
			if (*cursor == '\n')
			{
				cursor++;
			}
			while (end > line && (end[-1] == '\r' || end[-1] == ' ' || end[-1] == '\t'))
			{
				end--;
			}
			char *equals = line;
			while (equals < end && *equals != '=')
			{
				equals++;
			}
			if (equals >= end)
			{
				continue;
			}
			char *keyEnd = equals;
			while (keyEnd > line && (keyEnd[-1] == ' ' || keyEnd[-1] == '\t'))
			{
				keyEnd--;
			}
			if ((size_t)(keyEnd - line) != keyLength || strncmp(line, key, keyLength) != 0)
			{
				continue;
			}
			char *digits = equals + 1;
			while (digits < end && (*digits == ' ' || *digits == '\t'))
			{
				digits++;
			}
			int32_t sign = 1;
			if (digits < end && (*digits == '-' || *digits == '+'))
			{
				if (*digits == '-')
				{
					sign = -1;
				}
				digits++;
			}
			int64_t accumulator = 0;
			bool any = false;
			while (digits < end && *digits >= '0' && *digits <= '9')
			{
				accumulator = accumulator * 10 + (int64_t)(*digits - '0');
				any = true;
				digits++;
			}
			if (any)
			{
				*value = (int32_t)(sign * accumulator);
				return true;
			}
		}
		return false;
	}
}
