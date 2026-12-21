#include "shaders/translator/glsl_expression.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

#include "shaders/translator/glsl_const.h"

namespace sgxl {
namespace shader {

namespace {

// Parses an integer constant literal the way the reference evaluator does: base auto
// detection via strtoll, optional U/L suffixes, ERANGE reported as error.
bool parseIntegerLiteral(const char *text, int64_t *outValue)
{
	if (text == 0)
	{
		return false;
	}

	char *end = 0;
	errno = 0;
	const long long value = strtoll(text, &end, 0);
	if (errno == ERANGE)
	{
		return false;
	}
	if (end == text)
	{
		return false;
	}
	while (*end != '\0')
	{
		const char suffix = hsToUpper(*end);
		if (suffix != 'U' && suffix != 'L')
		{
			return false;
		}
		end++;
	}
	*outValue = (int64_t)value;
	return true;
}

bool parseCharLiteral(const String &text, int64_t *outValue)
{
	const char *value = text.c_str();
	if (text.empty())
	{
		return false;
	}
	if (value[0] == '\\')
	{
		switch (value[1])
		{
		case '0': *outValue = 0; return true;
		case 'n': *outValue = '\n'; return true;
		case 'r': *outValue = '\r'; return true;
		case 'a': *outValue = '\a'; return true;
		case 'b': *outValue = '\b'; return true;
		case 'f': *outValue = '\f'; return true;
		case 't': *outValue = '\t'; return true;
		case 'v': *outValue = '\v'; return true;
		case '\'': *outValue = '\''; return true;
		case '\\': *outValue = '\\'; return true;
		default:
			break;
		}
	}
	*outValue = (int64_t)(uint8_t)value[0];
	return true;
}

} // namespace

GlslExpressionEvaluator::GlslExpressionEvaluator() :
	m_eax(0),
	m_ecx(0),
	m_failed(false),
	m_cursor(),
	m_end(),
	m_line(0)
{
}

int32_t GlslExpressionEvaluator::newNode(int32_t type)
{
	Node node;
	node.m_type = type;
	m_nodes.push_back(node);
	return (int32_t)(m_nodes.size() - 1u);
}

void GlslExpressionEvaluator::advance()
{
	if (m_cursor == m_end)
	{
		fail("Unexpected end of line when processing IF or ELIF");
		return;
	}
	m_cursor++;
}

int32_t GlslExpressionEvaluator::getType() const
{
	if (m_line == 0 || m_cursor == m_end)
	{
		// The reference implementation appends a SEMICOLON token to the line before
		// parsing; an exhausted cursor behaves like that sentinel.
		return PP_SEMICOLON;
	}
	return m_cursor->m_type;
}

bool GlslExpressionEvaluator::fail(const char *message)
{
	if (!m_failed)
	{
		m_failed = true;
		m_error = message;
	}
	return false;
}

bool GlslExpressionEvaluator::failAtToken(const char *message)
{
	if (m_failed)
	{
		return false;
	}
	m_failed = true;
	m_error = message;
	m_error += " got ";
	m_error += intToString((int64_t)getType());
	return false;
}

int32_t GlslExpressionEvaluator::parseFactor()
{
	const int32_t type = getType();
	if (m_failed)
	{
		return -1;
	}

	if (type == PP_OPEN_BRACKET)
	{
		advance();
		const int32_t expression = parseExp();
		if (m_failed)
		{
			return -1;
		}
		if (getType() != PP_CLOSE_BRACKET)
		{
			failAtToken("Expected )");
			return -1;
		}
		advance();
		return expression;
	}
	if (type == PP_NUMBER || type == PP_CHAR)
	{
		const int32_t index = newNode(type);
		m_nodes[(uint32_t)index].m_id = m_cursor->m_id;
		advance();
		return index;
	}
	if (type == PP_MINUS || type == PP_PLUS || type == PP_TILDE || type == PP_EXCLAM)
	{
		int32_t unaryType = PP_UNARY_MINUS;
		switch (type)
		{
		case PP_MINUS: unaryType = PP_UNARY_MINUS; break;
		case PP_PLUS: unaryType = PP_UNARY_PLUS; break;
		case PP_TILDE: unaryType = PP_UNARY_COMPLEMENT; break;
		default: unaryType = PP_UNARY_NOT; break;
		}
		advance();
		const int32_t child = parseFactor();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(unaryType);
		m_nodes[(uint32_t)index].m_child = child;
		return index;
	}

	failAtToken("Expected literal or unary operator");
	return -1;
}

int32_t GlslExpressionEvaluator::parseTerm()
{
	int32_t factor = parseFactor();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_ASTERISK || nextType == PP_SLASH)
	{
		advance();
		const int32_t nextFactor = parseFactor();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(nextType == PP_ASTERISK ? PP_BINARY_TIMES
			: PP_BINARY_DIVIDE);
		m_nodes[(uint32_t)index].m_child = factor;
		m_nodes[(uint32_t)index].m_child2 = nextFactor;
		factor = index;
		nextType = getType();
	}
	return factor;
}

int32_t GlslExpressionEvaluator::parseAdditiveExp()
{
	int32_t term = parseTerm();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_PLUS || nextType == PP_MINUS)
	{
		advance();
		const int32_t nextTerm = parseTerm();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(nextType == PP_PLUS ? PP_BINARY_PLUS
			: PP_BINARY_MINUS);
		m_nodes[(uint32_t)index].m_child = term;
		m_nodes[(uint32_t)index].m_child2 = nextTerm;
		term = index;
		nextType = getType();
	}
	return term;
}

int32_t GlslExpressionEvaluator::parseShiftExp()
{
	int32_t term = parseAdditiveExp();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_LESSTHAN2 || nextType == PP_GREATERTHAN2)
	{
		advance();
		const int32_t nextTerm = parseAdditiveExp();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(nextType == PP_LESSTHAN2 ? PP_BINARY_LEFT_SHIFT
			: PP_BINARY_RIGHT_SHIFT);
		m_nodes[(uint32_t)index].m_child = term;
		m_nodes[(uint32_t)index].m_child2 = nextTerm;
		term = index;
		nextType = getType();
	}
	return term;
}

int32_t GlslExpressionEvaluator::parseRelationalExp()
{
	int32_t term = parseShiftExp();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_GREATERTHAN || nextType == PP_LESSTHAN
		|| nextType == PP_GREATERTHAN_EQUAL || nextType == PP_LESSTHAN_EQUAL)
	{
		advance();
		const int32_t nextTerm = parseShiftExp();
		if (m_failed)
		{
			return -1;
		}
		int32_t binaryType = PP_BINARY_GREATER_THAN;
		switch (nextType)
		{
		case PP_GREATERTHAN: binaryType = PP_BINARY_GREATER_THAN; break;
		case PP_LESSTHAN: binaryType = PP_BINARY_LESS_THAN; break;
		case PP_GREATERTHAN_EQUAL: binaryType = PP_BINARY_GREATER_THAN_OR_EQUAL; break;
		default: binaryType = PP_BINARY_LESS_THAN_OR_EQUAL; break;
		}
		const int32_t index = newNode(binaryType);
		m_nodes[(uint32_t)index].m_child = term;
		m_nodes[(uint32_t)index].m_child2 = nextTerm;
		term = index;
		nextType = getType();
	}
	return term;
}

int32_t GlslExpressionEvaluator::parseEqualityExp()
{
	int32_t term = parseRelationalExp();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_EQUALS2 || nextType == PP_EXCLAM_EQUAL)
	{
		advance();
		const int32_t nextTerm = parseRelationalExp();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(nextType == PP_EQUALS2 ? PP_BINARY_EQUAL
			: PP_BINARY_NOT_EQUAL);
		m_nodes[(uint32_t)index].m_child = term;
		m_nodes[(uint32_t)index].m_child2 = nextTerm;
		term = index;
		nextType = getType();
	}
	return term;
}

int32_t GlslExpressionEvaluator::parseBitwiseAndExp()
{
	int32_t term = parseEqualityExp();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_AMP)
	{
		advance();
		const int32_t nextTerm = parseEqualityExp();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(PP_BINARY_BITWISE_AND);
		m_nodes[(uint32_t)index].m_child = term;
		m_nodes[(uint32_t)index].m_child2 = nextTerm;
		term = index;
		nextType = getType();
	}
	return term;
}

int32_t GlslExpressionEvaluator::parseBitwiseXorExp()
{
	int32_t term = parseBitwiseAndExp();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_HAT)
	{
		advance();
		const int32_t nextTerm = parseBitwiseAndExp();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(PP_BINARY_BITWISE_XOR);
		m_nodes[(uint32_t)index].m_child = term;
		m_nodes[(uint32_t)index].m_child2 = nextTerm;
		term = index;
		nextType = getType();
	}
	return term;
}

int32_t GlslExpressionEvaluator::parseBitwiseOrExp()
{
	int32_t term = parseBitwiseXorExp();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_PIPE)
	{
		advance();
		const int32_t nextTerm = parseBitwiseXorExp();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(PP_BINARY_BITWISE_OR);
		m_nodes[(uint32_t)index].m_child = term;
		m_nodes[(uint32_t)index].m_child2 = nextTerm;
		term = index;
		nextType = getType();
	}
	return term;
}

int32_t GlslExpressionEvaluator::parseAndExp()
{
	int32_t term = parseBitwiseOrExp();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_AMP2)
	{
		advance();
		const int32_t nextTerm = parseBitwiseOrExp();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(PP_BINARY_AND);
		m_nodes[(uint32_t)index].m_child = term;
		m_nodes[(uint32_t)index].m_child2 = nextTerm;
		term = index;
		nextType = getType();
	}
	return term;
}

int32_t GlslExpressionEvaluator::parseOrExp()
{
	int32_t term = parseAndExp();
	if (m_failed)
	{
		return -1;
	}
	int32_t nextType = getType();
	while (nextType == PP_PIPE2)
	{
		advance();
		const int32_t nextTerm = parseAndExp();
		if (m_failed)
		{
			return -1;
		}
		const int32_t index = newNode(PP_BINARY_OR);
		m_nodes[(uint32_t)index].m_child = term;
		m_nodes[(uint32_t)index].m_child2 = nextTerm;
		term = index;
		nextType = getType();
	}
	return term;
}

int32_t GlslExpressionEvaluator::parseExp()
{
	return parseOrExp();
}

bool GlslExpressionEvaluator::processTree(int32_t index)
{
	if (index < 0 || (uint32_t)index >= m_nodes.size())
	{
		return fail("Malformed if expression");
	}
	const Node &node = m_nodes[(uint32_t)index];

	switch (node.m_type)
	{
	case PP_UNARY_MINUS:
		if (!processTree(node.m_child)) return false;
		m_eax = -m_eax;
		return true;
	case PP_UNARY_PLUS:
		if (!processTree(node.m_child)) return false;
		m_eax = +m_eax;
		return true;
	case PP_UNARY_NOT:
		if (!processTree(node.m_child)) return false;
		m_eax = !m_eax;
		return true;
	case PP_UNARY_COMPLEMENT:
		if (!processTree(node.m_child)) return false;
		m_eax = ~m_eax;
		return true;
	case PP_NUMBER:
	{
		int64_t value = 0;
		if (!parseIntegerLiteral(node.m_id.c_str(), &value))
		{
			return fail("Error: failed to make sense of number. Integers must be used"
				" in IF or ELIF statements");
		}
		m_eax = value;
		return true;
	}
	case PP_CHAR:
	{
		int64_t value = 0;
		if (!parseCharLiteral(node.m_id, &value))
		{
			return fail("Error: failed to make sense of character constant");
		}
		m_eax = value;
		return true;
	}
	default:
		break;
	}

	// All remaining node types are binary: evaluate RHS first (matches reference order,
	// which matters for the divide/shift edge cases only through operand evaluation).
	if (!processTree(node.m_child2))
	{
		return false;
	}
	m_stack.push_back(m_eax);
	if (!processTree(node.m_child))
	{
		return false;
	}
	m_ecx = m_stack.back();
	m_stack.pop_back();

	switch (node.m_type)
	{
	case PP_BINARY_PLUS:
		m_eax = m_eax + m_ecx;
		break;
	case PP_BINARY_MINUS:
		m_eax = m_eax - m_ecx;
		break;
	case PP_BINARY_TIMES:
		m_eax = m_eax * m_ecx;
		break;
	case PP_BINARY_DIVIDE:
		if (m_ecx == 0)
		{
			return fail("Division by zero in if expression");
		}
		m_eax = m_eax / m_ecx;
		break;
	case PP_BINARY_EQUAL:
		m_eax = (m_eax == m_ecx);
		break;
	case PP_BINARY_NOT_EQUAL:
		m_eax = (m_eax != m_ecx);
		break;
	case PP_BINARY_GREATER_THAN:
		m_eax = (m_eax > m_ecx);
		break;
	case PP_BINARY_LESS_THAN:
		m_eax = (m_eax < m_ecx);
		break;
	case PP_BINARY_GREATER_THAN_OR_EQUAL:
		m_eax = (m_eax >= m_ecx);
		break;
	case PP_BINARY_LESS_THAN_OR_EQUAL:
		m_eax = (m_eax <= m_ecx);
		break;
	case PP_BINARY_AND:
		m_eax = (m_eax && m_ecx);
		break;
	case PP_BINARY_OR:
		m_eax = (m_eax || m_ecx);
		break;
	case PP_BINARY_BITWISE_OR:
		m_eax = m_eax | m_ecx;
		break;
	case PP_BINARY_BITWISE_AND:
		m_eax = m_eax & m_ecx;
		break;
	case PP_BINARY_BITWISE_XOR:
		m_eax = m_eax ^ m_ecx;
		break;
	case PP_BINARY_LEFT_SHIFT:
		m_eax = m_eax << (m_ecx & 63);
		break;
	case PP_BINARY_RIGHT_SHIFT:
		m_eax = m_eax >> (m_ecx & 63);
		break;
	default:
		return fail("Unknown or illegal node type found in if expression tree");
	}
	return true;
}

bool GlslExpressionEvaluator::evaluate(const GlslTokenList &line, int64_t *outValue)
{
	m_line = &line;
	m_cursor = line.begin();
	m_end = line.end();
	m_failed = false;
	m_error.clear();
	m_nodes.clear();
	m_stack.clear();
	m_eax = 0;
	m_ecx = 0;

	// The reference skips the leading #if / #elif directive token.
	if (m_cursor != m_end)
	{
		m_cursor++;
	}

	const int32_t tree = parseExp();
	if (m_failed || tree < 0)
	{
		if (!m_failed)
		{
			fail("Malformed if expression");
		}
		return false;
	}
	if (m_cursor != m_end && getType() != PP_SEMICOLON)
	{
		// Leftover tokens indicate a malformed expression (e.g. "1 2").
		return failAtToken("Unexpected token in if expression");
	}
	if (!processTree(tree))
	{
		return false;
	}
	if (outValue != 0)
	{
		*outValue = m_eax;
	}
	return true;
}

} // namespace shader
} // namespace sgxl
