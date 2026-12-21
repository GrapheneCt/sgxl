#ifndef SGXL_SHADERS_TRANSLATOR_GLSL_PREPROCESSOR_H
#define SGXL_SHADERS_TRANSLATOR_GLSL_PREPROCESSOR_H

#include "shaders/translator/glsl_expression.h"

// GLSL preprocessor.
//
// Port of VitaGL source/utils/preprocessor/preprocessor.cpp (+ expression.cpp in
// glsl_expression.*). The reference is a C-like preprocessor with tokenization,
// object/function-like macros, #if/#ifdef/#ifndef/#elif/#else/#endif, #define/#undef,
// #include, #line, #error/#warning, #pragma once/push_macro/pop_macro, and
// __FILE__/__LINE__/__DATE__/__TIME__ predefined macros.
//
// Behavioral notes:
//   * glsl_preprocessor_run() in VitaGL receives the shader source *text* in its
//     'fname' argument and processes it in "full" mode with the two defines
//     "#define GL_ES 1" and "#define VITAGL" and no include paths; that is the exact
//     entry point behavior this port reproduces (run()).
//   * The reference signals errors by throwing std::string. sgxl has no exceptions:
//     run() returns false and getError()/getErrorLine() describe the failure.
//   * #include is accepted (quoted/angle) but shader sources are self-contained; the
//     include path list is empty, like the VitaGL entry point.

namespace sgxl {
namespace shader {

class GlslPreprocessor
{
public:

	GlslPreprocessor();
	~GlslPreprocessor();

	// Preprocesses 'source' ("full" mode) and returns the flattened GLSL text.
	bool run(const char *source, uint32_t sourceLength, String *outText);

	const String &getError() const
	{
		return m_error;
	}

	uint32_t getErrorLine() const
	{
		return m_errorLine;
	}

private:

	struct Var
	{
		Var() :
			m_functionLike(false)
		{
		}

		String m_name;
		Vector<String> m_args;
		GlslTokenList m_val;
		bool m_functionLike;
	};

	typedef GlslTokenList::Iterator TokenIterator;

	void reset();
	static const char *tokenText(int32_t type);
	static const char *tokenName(int32_t type);

	bool fail(const char *message);
	void warn(const char *message);

	GlslToken getTok(char *st, char **ed, bool *skipped);
	GlslTokenList getTokLine(char *buff);
	void writeLine(const GlslTokenList &line);
	String tok2Str(const GlslToken &tok) const;
	String tok2StrArgs(const GlslToken &tok, const GlslTokenList &stringActuals,
		const Vector<String> &args) const;

	bool replaceTokens(GlslTokenList &line, TokenIterator first, TokenIterator last,
		const GlslTokenList &replacement);
	bool replaceToken(GlslTokenList &line, TokenIterator first, TokenIterator last,
		const GlslToken &replacement);
	bool expand(GlslTokenList &line, HashMap<Var> &vars, Vector<String> used);
	bool findIncludeFile(const String &file, const String &include, bool quoted,
		String *outPath);
	bool expandIfFuncs(GlslTokenList &line, HashMap<Var> &vars);
	bool expandIf(GlslTokenList &line, HashMap<Var> &vars);
	bool mismatched(const GlslTokenList &line, const HashMap<Var> &vars) const;
	void setLineFile(int32_t lineno, const String &fname);
	void preventDefinedExpand(GlslTokenList &value);

	bool processLine(uint32_t &lineIndex, HashMap<Var> &vars, const String &fname,
		int32_t &lineno, bool write);
	bool processFile(const char *source, uint32_t sourceLength, const String &fname,
		HashMap<Var> &vars);
	bool processDefineLine(const char *text, HashMap<Var> &vars);

	bool isDefined(const HashMap<Var> &vars, const String &name) const;

	// State mirroring the reference's file-scope globals.
	HashMap<Var> m_vars;
	HashMap<Vector<Var> > m_stacks;
	HashMap<String> m_attributeMap;
	Vector<String> m_blacklist;
	Vector<String> m_includePaths;
	Vector<String> m_included;
	Vector<GlslTokenList> m_lines;
	String m_outString;
	String m_fname;
	String m_error;
	String m_sourceBuffer;
	int32_t m_lineno;
	uint32_t m_errorLine;
	uint32_t m_mode;
	bool m_incomment;
	bool m_failed;
	bool m_hasIncludeSupported;
	GlslExpressionEvaluator m_expression;
};

} // namespace shader
} // namespace sgxl

#endif // SGXL_SHADERS_TRANSLATOR_GLSL_PREPROCESSOR_H
