#ifndef SGXL_SHADERS_TRANSLATOR_GLSL_EXPRESSION_H
#define SGXL_SHADERS_TRANSLATOR_GLSL_EXPRESSION_H

#include "shaders/translator/glsl_token.h"

// #if / #elif constant expression evaluator.
//
// Port of VitaGL source/utils/preprocessor/expression.cpp: the recursive descent
// grammar, operator set, integer semantics (long long) and string/number literal
// handling are preserved. The reference throws std::string on malformed input; the
// port returns false and stores the message instead (sgxl has no exceptions).

namespace sgxl {
namespace shader {

class GlslExpressionEvaluator
{
public:

	GlslExpressionEvaluator();

	// 'line' is the tokenized #if/#elif line; the leading directive token is skipped
	// exactly like the reference implementation does.
	bool evaluate(const GlslTokenList &line, int64_t *outValue);

	const String &getError() const
	{
		return m_error;
	}

private:

	struct Node
	{
		Node() :
			m_type(-1),
			m_child(-1),
			m_child2(-1)
		{
		}

		int32_t m_type;
		int32_t m_child;
		int32_t m_child2;
		String m_id;
	};

	int32_t newNode(int32_t type);
	int32_t parseFactor();
	int32_t parseTerm();
	int32_t parseAdditiveExp();
	int32_t parseShiftExp();
	int32_t parseRelationalExp();
	int32_t parseEqualityExp();
	int32_t parseBitwiseAndExp();
	int32_t parseBitwiseXorExp();
	int32_t parseBitwiseOrExp();
	int32_t parseAndExp();
	int32_t parseOrExp();
	int32_t parseExp();
	bool processTree(int32_t index);

	void advance();
	int32_t getType() const;
	bool fail(const char *message);
	bool failAtToken(const char *message);

	int64_t m_eax;
	int64_t m_ecx;
	bool m_failed;
	GlslTokenList::ConstIterator m_cursor;
	GlslTokenList::ConstIterator m_end;
	const GlslTokenList *m_line;
	Vector<int64_t> m_stack;
	Vector<Node> m_nodes;
	String m_error;
};

} // namespace shader
} // namespace sgxl

#endif // SGXL_SHADERS_TRANSLATOR_GLSL_EXPRESSION_H
