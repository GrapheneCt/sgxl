#include "core/context.h"
#include "core/display_list.h"

#include <stdlib.h>
#include <string.h>

#include "sgxl/enums.h"

namespace sgxl {

void Context::resetDisplayLists()
{
	for (uint32_t i = 0; i < kMaxDisplayListNames; i++)
	{
		DisplayList &list = m_displayLists[i];
		if (list.m_commands != 0)
		{
			free(list.m_commands);
		}
		if (list.m_data != 0)
		{
			free(list.m_data);
		}
		memset(&list, 0, sizeof(list));
	}
	m_compilingDisplayList = 0;
	m_compileAndExecute = 0;
	m_displayListBase = 0;
}

bool Context::recordDisplayListCommand(uint32_t op, const uint32_t *args, uint32_t argCount)
{
	if (m_compilingDisplayList == 0 || argCount > kDisplayListMaxArgs)
	{
		return false;
	}
	DisplayList &list = m_displayLists[m_compilingDisplayList - 1u];
	if (list.m_used >= list.m_capacity)
	{
		const uint32_t newCapacity = list.m_capacity == 0 ? 64u : list.m_capacity * 2u;
		DisplayListCommand *grown = (DisplayListCommand *)realloc(list.m_commands,
			(size_t)newCapacity * sizeof(DisplayListCommand));
		if (grown == 0)
		{
			return false;
		}
		list.m_commands = grown;
		list.m_capacity = newCapacity;
	}
	DisplayListCommand &command = list.m_commands[list.m_used++];
	command.m_op = op;
	memset(command.m_args, 0, sizeof(command.m_args));
	if (args != 0 && argCount != 0)
	{
		memcpy(command.m_args, args, (size_t)argCount * sizeof(uint32_t));
	}
	// In GL_COMPILE_AND_EXECUTE mode the call is also executed immediately, so the API
	// entry point must continue down its normal path.
	return m_compileAndExecute == 0;
}

uint32_t Context::recordDisplayListData(const void *data, uint32_t size)
{
	if (m_compilingDisplayList == 0 || data == 0 || size == 0)
	{
		return kInvalidDisplayListOffset;
	}
	DisplayList &list = m_displayLists[m_compilingDisplayList - 1u];
	const uint32_t offset = (list.m_dataUsed + 3u) & ~3u;
	const uint64_t required64 = (uint64_t)offset + size;
	if (required64 > 0xFFFFFFFFull)
	{
		return kInvalidDisplayListOffset;
	}
	const uint32_t required = (uint32_t)required64;
	if (required > list.m_dataCapacity)
	{
		uint32_t newCapacity = list.m_dataCapacity == 0u ? 1024u : list.m_dataCapacity * 2u;
		while (newCapacity < required)
		{
			newCapacity *= 2u;
		}
		uint8_t *grown = (uint8_t *)realloc(list.m_data, (size_t)newCapacity);
		if (grown == 0)
		{
			return kInvalidDisplayListOffset;
		}
		list.m_data = grown;
		list.m_dataCapacity = newCapacity;
	}
	if (offset > list.m_dataUsed)
	{
		memset(list.m_data + list.m_dataUsed, 0, offset - list.m_dataUsed);
	}
	memcpy(list.m_data + offset, data, size);
	list.m_dataUsed = offset + size;
	return offset;
}

void Context::newDisplayList(uint32_t name, uint32_t mode)
{
	if (mode != GL_COMPILE && mode != GL_COMPILE_AND_EXECUTE)
	{
		setError(GL_INVALID_ENUM);
		return;
	}
	if (name == 0 || name > kMaxDisplayListNames)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (m_compilingDisplayList != 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	DisplayList &list = m_displayLists[name - 1u];
	if (list.m_commands != 0)
	{
		free(list.m_commands);
	}
	if (list.m_data != 0)
	{
		free(list.m_data);
	}
	memset(&list, 0, sizeof(list));
	list.m_compileAndExecute = (mode == GL_COMPILE_AND_EXECUTE) ? 1u : 0u;
	m_compilingDisplayList = name;
	m_compileAndExecute = list.m_compileAndExecute;
	m_compileElementArrayBuffer = currentVertexArrayObject()->m_elementBuffer;
}

void Context::noteRecordedBufferBinding(uint32_t target, uint32_t buffer)
{
	if (m_compilingDisplayList != 0u && target == GL_ELEMENT_ARRAY_BUFFER)
	{
		m_compileElementArrayBuffer = buffer;
	}
}

void Context::endDisplayList()
{
	if (m_compilingDisplayList == 0)
	{
		setError(GL_INVALID_OPERATION);
		return;
	}
	m_compilingDisplayList = 0;
	m_compileAndExecute = 0;
}

void Context::callDisplayList(uint32_t name)
{
	if (name == 0 || name > kMaxDisplayListNames)
	{
		return;
	}
	DisplayList &list = m_displayLists[name - 1u];
	if (list.m_commands == 0 && list.m_used == 0)
	{
		return;
	}
	// Nested glCallList/glCallLists: while compiling an outer list, record the call instead
	// of executing (and recording) the inner commands inline. GL_COMPILE_AND_EXECUTE also
	// records the CallList op and then executes the inner list with recording suppressed.
	if (m_compilingDisplayList != 0)
	{
		uint32_t listArgs[1] = { name };
		if (recordDisplayListCommand(kDisplayListOpCallList, listArgs, 1u))
		{
			return;
		}
	}
	// Calls executed while another list is being compiled are not compiled into the outer
	// list (GL semantics); suppress recording during the replay.
	const uint32_t savedCompiling = m_compilingDisplayList;
	const uint32_t savedCompileAndExecute = m_compileAndExecute;
	m_compilingDisplayList = 0;
	m_compileAndExecute = 0;
	for (uint32_t i = 0; i < list.m_used; i++)
	{
		const DisplayListCommand &command = list.m_commands[i];
		const uint32_t *a = command.m_args;
		switch (command.m_op)
		{
		case kDisplayListOpBegin:
			beginPrimitive(a[0]);
			break;
		case kDisplayListOpEnd:
			endPrimitive();
			break;
		case kDisplayListOpVertex2f:
			immediateVertex2f(displayListFloat(a[0]), displayListFloat(a[1]));
			break;
		case kDisplayListOpVertex3f:
			immediateVertex3f(displayListFloat(a[0]), displayListFloat(a[1]),
				displayListFloat(a[2]));
			break;
		case kDisplayListOpColor3f:
			immediateColor4f(displayListFloat(a[0]), displayListFloat(a[1]),
				displayListFloat(a[2]), 1.0f);
			break;
		case kDisplayListOpColor4f:
			immediateColor4f(displayListFloat(a[0]), displayListFloat(a[1]),
				displayListFloat(a[2]), displayListFloat(a[3]));
			break;
		case kDisplayListOpNormal3f:
			immediateNormal3f(displayListFloat(a[0]), displayListFloat(a[1]),
				displayListFloat(a[2]));
			break;
		case kDisplayListOpTexCoord2f:
			immediateTexCoord2f(0u, displayListFloat(a[0]), displayListFloat(a[1]));
			break;
		case kDisplayListOpMultiTexCoord2f:
			immediateTexCoord2f(a[0], displayListFloat(a[1]), displayListFloat(a[2]));
			break;
		case kDisplayListOpMatrixMode:
			setMatrixMode(a[0]);
			break;
		case kDisplayListOpLoadIdentity:
			loadIdentity();
			break;
		case kDisplayListOpPushMatrix:
			pushMatrix();
			break;
		case kDisplayListOpPopMatrix:
			popMatrix();
			break;
		case kDisplayListOpTranslatef:
			translatef(displayListFloat(a[0]), displayListFloat(a[1]),
				displayListFloat(a[2]));
			break;
		case kDisplayListOpRotatef:
			rotatef(displayListFloat(a[0]), displayListFloat(a[1]),
				displayListFloat(a[2]), displayListFloat(a[3]));
			break;
		case kDisplayListOpScalef:
			scalef(displayListFloat(a[0]), displayListFloat(a[1]), displayListFloat(a[2]));
			break;
		case kDisplayListOpEnable:
			enableCapability(a[0]);
			break;
		case kDisplayListOpDisable:
			disableCapability(a[0]);
			break;
		case kDisplayListOpBindTexture:
			bindTexture(a[0], a[1]);
			break;
		case kDisplayListOpTexEnvi:
			setTexEnvInteger(a[0], a[1], (int32_t)a[2]);
			break;
		case kDisplayListOpTexEnvf:
		{
			const float value = displayListFloat(a[2]);
			setTexEnvFloat(a[0], a[1], &value, 1u);
			break;
		}
		case kDisplayListOpTexEnvfv:
		{
			const float values[4] = { displayListFloat(a[2]), displayListFloat(a[3]),
				displayListFloat(a[4]), displayListFloat(a[5]) };
			setTexEnvFloat(a[0], a[1], values, 4u);
			break;
		}
		case kDisplayListOpTexEnvxv:
		{
			const float values[4] = { displayListFloat(a[2]), displayListFloat(a[3]),
				displayListFloat(a[4]), displayListFloat(a[5]) };
			setTexEnvFloat(a[0], a[1], values, 4u);
			break;
		}
		case kDisplayListOpShadeModel:
			setShadingModel(a[0]);
			break;
		case kDisplayListOpDrawArrays:
			drawArrays(a[0], (int32_t)a[1], a[2]);
			break;
		case kDisplayListOpDrawElements:
			drawElements(a[0], a[1], a[2],
				list.m_data != 0 ? (const void *)(list.m_data + a[3]) : 0);
			break;
		case kDisplayListOpEnableClientState:
			enableClientState(a[0], a[1] != 0u);
			break;
		case kDisplayListOpClientVertexPointer:
			clientVertexPointer(a[0], a[1], a[2], (const void *)(uintptr_t)a[3]);
			break;
		case kDisplayListOpClientColorPointer:
			clientColorPointer(a[0], a[1], a[2], (const void *)(uintptr_t)a[3]);
			break;
		case kDisplayListOpClientTexCoordPointer:
			clientTexCoordPointer(a[0], a[1], a[2], (const void *)(uintptr_t)a[3]);
			break;
		case kDisplayListOpClientNormalPointer:
			clientNormalPointer(a[0], a[1], (const void *)(uintptr_t)a[2]);
			break;
		case kDisplayListOpClearColor:
			setClearColor(displayListFloat(a[0]), displayListFloat(a[1]),
				displayListFloat(a[2]), displayListFloat(a[3]));
			break;
		case kDisplayListOpClear:
			clear(a[0]);
			break;
		case kDisplayListOpLoadMatrixf:
		{
			float matrix[16];
			for (uint32_t i = 0u; i < 16u; i++)
			{
				matrix[i] = displayListFloat(a[i]);
			}
			loadMatrixf(matrix);
			break;
		}
		case kDisplayListOpMultMatrixf:
		{
			float matrix[16];
			for (uint32_t i = 0u; i < 16u; i++)
			{
				matrix[i] = displayListFloat(a[i]);
			}
			multMatrixf(matrix);
			break;
		}
		case kDisplayListOpOrthof:
			orthof(displayListFloat(a[0]), displayListFloat(a[1]),
				displayListFloat(a[2]), displayListFloat(a[3]),
				displayListFloat(a[4]), displayListFloat(a[5]));
			break;
		case kDisplayListOpFrustumf:
			frustumf(displayListFloat(a[0]), displayListFloat(a[1]),
				displayListFloat(a[2]), displayListFloat(a[3]),
				displayListFloat(a[4]), displayListFloat(a[5]));
			break;
		case kDisplayListOpViewport:
			setViewport((int32_t)a[0], (int32_t)a[1], (int32_t)a[2], (int32_t)a[3]);
			break;
		case kDisplayListOpScissor:
			setScissor((int32_t)a[0], (int32_t)a[1], (int32_t)a[2], (int32_t)a[3]);
			break;
		case kDisplayListOpDepthMask:
			setDepthMask((uint8_t)(a[0] != 0u ? 1u : 0u));
			break;
		case kDisplayListOpColorMask:
			setColorMask((uint8_t)(a[0] != 0u ? 1u : 0u),
				(uint8_t)(a[1] != 0u ? 1u : 0u), (uint8_t)(a[2] != 0u ? 1u : 0u),
				(uint8_t)(a[3] != 0u ? 1u : 0u));
			break;
		case kDisplayListOpDepthFunc:
			setDepthFunc(a[0]);
			break;
		case kDisplayListOpBlendFunc:
			setBlendFunc(a[0], a[1]);
			break;
		case kDisplayListOpBlendFuncSeparate:
			setBlendFuncSeparate(a[0], a[1], a[2], a[3]);
			break;
		case kDisplayListOpBlendEquation:
			setBlendEquation(a[0]);
			break;
		case kDisplayListOpBlendEquationSeparate:
			setBlendEquationSeparate(a[0], a[1]);
			break;
		case kDisplayListOpAlphaFunc:
			setAlphaFunc(a[0]);
			setAlphaRef(displayListFloat(a[1]));
			break;
		case kDisplayListOpLineWidth:
			setLineWidth(displayListFloat(a[0]));
			break;
		case kDisplayListOpPointSize:
			setPointSize(displayListFloat(a[0]));
			break;
		case kDisplayListOpPolygonMode:
			setPolygonMode(a[0]);
			break;
		case kDisplayListOpCullFace:
			setCullFace(a[0]);
			break;
		case kDisplayListOpFrontFace:
			setFrontFace(a[0]);
			break;
		case kDisplayListOpClearDepth:
			setClearDepth(displayListFloat(a[0]));
			break;
		case kDisplayListOpClipPlane:
		{
			float equation[4] = { displayListFloat(a[1]), displayListFloat(a[2]),
				displayListFloat(a[3]), displayListFloat(a[4]) };
			clipPlane(a[0], equation);
			break;
		}
		case kDisplayListOpLightfv:
		{
			const float values[4] = { displayListFloat(a[3]), displayListFloat(a[4]),
				displayListFloat(a[5]), displayListFloat(a[6]) };
			lightf(a[0], a[1], values, 4u);
			break;
		}
		case kDisplayListOpLightModelfv:
		{
			const float values[4] = { displayListFloat(a[2]), displayListFloat(a[3]),
				displayListFloat(a[4]), displayListFloat(a[5]) };
			lightModelfv(a[0], values, 4u);
			break;
		}
		case kDisplayListOpMaterialfv:
		{
			const float values[4] = { displayListFloat(a[3]), displayListFloat(a[4]),
				displayListFloat(a[5]), displayListFloat(a[6]) };
			materialfv(a[0], a[1], values, 4u);
			break;
		}
		case kDisplayListOpMaterialf:
			materialf(a[0], a[1], displayListFloat(a[2]));
			break;
		case kDisplayListOpColorMaterial:
			colorMaterial(a[0], a[1]);
			break;
		case kDisplayListOpFogf:
			switch (a[0])
			{
			case GL_FOG_MODE: setFogMode((uint32_t)displayListFloat(a[1])); break;
			case GL_FOG_START: setFogStart(displayListFloat(a[1])); break;
			case GL_FOG_END: setFogEnd(displayListFloat(a[1])); break;
			case GL_FOG_DENSITY: setFogDensity(displayListFloat(a[1])); break;
			default: break;
			}
			break;
		case kDisplayListOpFogfv:
		{
			const float values[4] = { displayListFloat(a[1]), displayListFloat(a[2]),
				displayListFloat(a[3]), displayListFloat(a[4]) };
			if (a[0] == GL_FOG_COLOR)
			{
				setFogColor(values);
			}
			else if (a[0] == GL_FOG_MODE)
			{
				setFogMode((uint32_t)values[0]);
			}
			else if (a[0] == GL_FOG_START)
			{
				setFogStart(values[0]);
			}
			else if (a[0] == GL_FOG_END)
			{
				setFogEnd(values[0]);
			}
			else if (a[0] == GL_FOG_DENSITY)
			{
				setFogDensity(values[0]);
			}
			break;
		}
		case kDisplayListOpPushAttrib:
			pushAttribState(a[0]);
			break;
		case kDisplayListOpPopAttrib:
			popAttribState();
			break;
		case kDisplayListOpCallList:
			callDisplayList(a[0]);
			break;
		case kDisplayListOpTexImage2D:
		{
			const void *data = a[8] == kInvalidDisplayListOffset ? 0
				: (const void *)(list.m_data + a[8]);
			texImage2D(a[0], (int32_t)a[1], (int32_t)a[2], (int32_t)a[3],
				(int32_t)a[4], (int32_t)a[5], a[6], a[7], data);
			break;
		}
		case kDisplayListOpTexSubImage2D:
		{
			const void *data = a[8] == kInvalidDisplayListOffset ? 0
				: (const void *)(list.m_data + a[8]);
			texSubImage2D(a[0], (int32_t)a[1], (int32_t)a[2], (int32_t)a[3],
				(int32_t)a[4], (int32_t)a[5], a[6], a[7], data);
			break;
		}
		case kDisplayListOpUseProgram:
			useProgram(a[0]);
			break;
		case kDisplayListOpBindBuffer:
			bindBuffer(a[0], a[1]);
			break;
		case kDisplayListOpEnableVertexAttribArray:
			enableVertexAttribArray(a[0]);
			break;
		case kDisplayListOpDisableVertexAttribArray:
			disableVertexAttribArray(a[0]);
			break;
		case kDisplayListOpVertexAttribPointer:
			vertexAttribPointer(a[0], (int32_t)a[1], a[2], (uint8_t)(a[3] != 0u ? 1u : 0u),
				(int32_t)a[4], (const void *)(uintptr_t)a[5]);
			break;
		case kDisplayListOpUniform1i:
		{
			const int32_t value = (int32_t)a[1];
			setUniformInt((int32_t)a[0], GL_INT, 1, 1, &value);
			break;
		}
		case kDisplayListOpUniform1f:
		{
			const float values[1] = { displayListFloat(a[1]) };
			setUniformFloat((int32_t)a[0], GL_FLOAT, 1, 1, values);
			break;
		}
		case kDisplayListOpUniform2f:
		{
			const float values[2] = { displayListFloat(a[1]), displayListFloat(a[2]) };
			setUniformFloat((int32_t)a[0], GL_FLOAT_VEC2, 2, 1, values);
			break;
		}
		case kDisplayListOpUniform3f:
		{
			const float values[3] = { displayListFloat(a[1]), displayListFloat(a[2]),
				displayListFloat(a[3]) };
			setUniformFloat((int32_t)a[0], GL_FLOAT_VEC3, 3, 1, values);
			break;
		}
		case kDisplayListOpUniform4f:
		{
			const float values[4] = { displayListFloat(a[1]), displayListFloat(a[2]),
				displayListFloat(a[3]), displayListFloat(a[4]) };
			setUniformFloat((int32_t)a[0], GL_FLOAT_VEC4, 4, 1, values);
			break;
		}
		case kDisplayListOpBindFramebuffer:
			bindFramebuffer(a[0], a[1]);
			break;
		case kDisplayListOpDrawElementsBuffer:
			drawElements(a[0], a[1], a[2], (const void *)(uintptr_t)a[3]);
			break;
		default:
			break;
		}
	}
	m_compilingDisplayList = savedCompiling;
	m_compileAndExecute = savedCompileAndExecute;
}

void Context::callDisplayLists(int32_t count, uint32_t type, const void *lists)
{
	if (count <= 0 || lists == 0)
	{
		return;
	}
	const uint8_t *bytes = (const uint8_t *)lists;
	for (int32_t i = 0; i < count; i++)
	{
		int32_t value = 0;
		switch (type)
		{
		case GL_BYTE:
			value = (int32_t)((const int8_t *)bytes)[i];
			break;
		case GL_UNSIGNED_BYTE:
			value = (int32_t)bytes[i];
			break;
		case GL_SHORT:
			value = (int32_t)((const int16_t *)lists)[i];
			break;
		case GL_UNSIGNED_SHORT:
			value = (int32_t)((const uint16_t *)lists)[i];
			break;
		case GL_INT:
			value = ((const int32_t *)lists)[i];
			break;
		case GL_UNSIGNED_INT:
			value = (int32_t)((const uint32_t *)lists)[i];
			break;
		case GL_FLOAT:
			value = (int32_t)((const float *)lists)[i];
			break;
		default:
			setError(GL_INVALID_ENUM);
			return;
		}
		const int32_t name = (int32_t)m_displayListBase + value;
		if (name > 0 && name <= (int32_t)kMaxDisplayListNames)
		{
			callDisplayList((uint32_t)name);
		}
	}
}

uint32_t Context::genDisplayLists(int32_t range)
{
	if (range <= 0)
	{
		setError(GL_INVALID_VALUE);
		return 0;
	}
	for (uint32_t start = 0; start + (uint32_t)range <= kMaxDisplayListNames; start++)
	{
		bool freeRun = true;
		for (int32_t i = 0; i < range; i++)
		{
			if (m_displayLists[start + (uint32_t)i].m_commands != 0 ||
				m_displayLists[start + (uint32_t)i].m_used != 0 ||
				m_displayLists[start + (uint32_t)i].m_compileAndExecute != 0)
			{
				freeRun = false;
				break;
			}
		}
		if (!freeRun)
		{
			continue;
		}
		// Mark the run as allocated with empty lists (m_used stays 0).
		for (int32_t i = 0; i < range; i++)
		{
			DisplayList &list = m_displayLists[start + (uint32_t)i];
			list.m_capacity = 1u;
			list.m_commands = (DisplayListCommand *)malloc(sizeof(DisplayListCommand));
		}
		return start + 1u;
	}
	return 0;
}

void Context::deleteDisplayLists(uint32_t list, int32_t range)
{
	if (range < 0)
	{
		setError(GL_INVALID_VALUE);
		return;
	}
	if (range == 0)
	{
		return;
	}
	if (list == 0 || list > kMaxDisplayListNames)
	{
		return;
	}
	for (int32_t i = 0; i < range; i++)
	{
		const uint32_t name = list + (uint32_t)i;
		if (name > kMaxDisplayListNames)
		{
			break;
		}
		DisplayList &entry = m_displayLists[name - 1u];
		if (entry.m_commands != 0)
		{
			free(entry.m_commands);
		}
		if (entry.m_data != 0)
		{
			free(entry.m_data);
		}
		memset(&entry, 0, sizeof(entry));
		if (m_compilingDisplayList == name)
		{
			m_compilingDisplayList = 0;
			m_compileAndExecute = 0;
		}
	}
}

void Context::setDisplayListBase(uint32_t base)
{
	m_displayListBase = base;
}

} // namespace sgxl
