#include "shaders/translator/glsl_preprocessor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "shaders/translator/glsl_const.h"
#include "utils/dbg.h"

namespace sgxl {
namespace shader {

namespace {

enum PreprocessorMode
{
	kModeFull = 0,
	kModeFlatten,
	kModeDependencies,
	kModeLex
};

// Token text table, indices 0..PP_BACKSLASH (punctuation) and PP_DEFINE..PP_PRAGMA
// (directives). Identical order to VitaGL's preprocessor tokNames[] array.
const char *const s_tokenTexts[] =
{
	"<<=", ">>=", "->*",
	"&&", "||", "==", "!=", "<=", ">=", "<<", ">>",
	"++", "--", "->",
	"+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", ".*",
	"<", ">", "!", "=", ",", ";", "...", ".", "(", ")", "{", "}", "[", "]",
	"+", "-", "*", "/", "%", "&", "|", "^", "~", "?", "::", ":", "##",
	"@", "\\",
	"#define", "#undef", "#include", "#if", "#ifdef", "#ifndef", "#elif", "#else",
	"#endif", "#line", "#error", "#warning", "#pragma"
};

// Human readable token names (debug/diagnostics only; same order as VitaGL names[]).
const char *const s_tokenNames[] =
{
	"LESSTHAN2_EQUAL", "GREATERTHAN2_EQUAL", "MINUS_GREATERTHAN_ASTERISK", "AMP2",
	"PIPE2", "EQUALS2", "EXCLAM_EQUAL", "LESSTHAN_EQUAL", "GREATERTHAN_EQUAL",
	"LESSTHAN2", "GREATERTHAN2", "PLUS2", "MINUS2", "MINUS_GREATERTHAN",
	"PLUS_EQUALS", "MINUS_EQUALS", "ASTERISK_EQUALS", "SLASH_EQUALS",
	"PERCENT_EQUALS", "AMP_EQUALS", "PIPE_EQUALS", "HAT_EQUALS", "DOT_ASTERISK",
	"LESSTHAN", "GREATERTHAN", "EXCLAM", "EQUALS", "COMMA", "SEMICOLON", "DOT3",
	"DOT", "OPEN_BRACKET", "CLOSE_BRACKET", "OPEN_BRACE", "CLOSE_BRACE",
	"OPEN_SQUARE", "CLOSE_SQUARE", "PLUS", "MINUS", "ASTERISK", "SLASH",
	"PERCENT", "AMP", "PIPE", "HAT", "TILDE", "QUESTION", "COLON2", "COLON",
	"HASH2", "AT", "BACKSLASH",
	"DEFINE", "UNDEF", "INCLUDE", "IF", "IFDEF", "IFNDEF", "ELIF", "ELSE",
	"ENDIF", "LINE", "ERROR", "WARNING", "PRAGMA", "HASH",
	"NUMBER", "IDENTIFIER", "STRING", "CHAR", "WSTRING", "WCHAR",
	"UNARY_PLUS", "UNARY_MINUS", "UNARY_COMPLEMENT", "UNARY_NOT", "BINARY_PLUS",
	"BINARY_MINUS", "BINARY_TIMES", "BINARY_DIVIDE", "BINARY_AND", "BINARY_OR",
	"BINARY_EQUAL", "BINARY_NOT_EQUAL", "BINARY_LESS_THAN_OR_EQUAL",
	"BINARY_LESS_THAN", "BINARY_GREATER_THAN_OR_EQUAL", "BINARY_GREATER_THAN",
	"BINARY_BITWISE_AND", "BINARY_BITWISE_OR", "BINARY_BITWISE_XOR",
	"BINARY_LEFT_SHIFT", "BINARY_RIGHT_SHIFT", "DEFINE_FUNC", "NOEXPAND"
};

bool usedContains(const Vector<String> &used, const String &name)
{
	for (uint32_t i = 0; i < used.size(); i++)
	{
		if (used[i] == name)
		{
			return true;
		}
	}
	return false;
}

int32_t indexOfArg(const Vector<String> &args, const String &name)
{
	for (uint32_t i = 0; i < args.size(); i++)
	{
		if (args[i] == name)
		{
			return (int32_t)i;
		}
	}
	return -1;
}

bool readWholeFile(const String &path, String *outContents)
{
	FILE *file = fopen(path.c_str(), "rb");
	if (file == 0)
	{
		return false;
	}
	char buffer[4096];
	outContents->clear();
	while (true)
	{
		const size_t read = fread(buffer, 1, sizeof(buffer), file);
		if (read != 0)
		{
			outContents->append(buffer, (uint32_t)read);
		}
		if (read < sizeof(buffer))
		{
			break;
		}
	}
	fclose(file);
	return true;
}

} // namespace

GlslPreprocessor::GlslPreprocessor() :
	m_lineno(1),
	m_errorLine(0),
	m_incomment(false),
	m_failed(false),
	m_hasIncludeSupported(false)
{
}

GlslPreprocessor::~GlslPreprocessor()
{
}

void GlslPreprocessor::reset()
{
	m_vars.clear();
	m_stacks.clear();
	m_attributeMap.clear();
	m_blacklist.clear();
	m_includePaths.clear();
	m_included.clear();
	m_outString.clear();
	m_fname.clear();
	m_error.clear();
	m_sourceBuffer.clear();
	m_lineno = 1;
	m_errorLine = 0;
	m_incomment = false;
	m_failed = false;
	m_hasIncludeSupported = false;
}

const char *GlslPreprocessor::tokenText(int32_t type)
{
	if (type >= 0 && type < PP_DEFINE)
	{
		return s_tokenTexts[type];
	}
	if (type >= PP_DEFINE && type <= PP_PRAGMA)
	{
		return s_tokenTexts[type];
	}
	return "";
}

const char *GlslPreprocessor::tokenName(int32_t type)
{
	if (type >= 0 && (uint32_t)type < (uint32_t)(sizeof(s_tokenNames) / sizeof(s_tokenNames[0])))
	{
		return s_tokenNames[type];
	}
	return "UNKNOWN";
}

bool GlslPreprocessor::fail(const char *message)
{
	if (!m_failed)
	{
		m_failed = true;
		m_errorLine = (uint32_t)(m_lineno < 0 ? 0 : m_lineno);
		m_error = "line ";
		m_error += uintToString((uint32_t)(m_lineno < 0 ? 0 : m_lineno));
		m_error += (m_fname.empty() ? "" : (String(" (") + m_fname + ")"));
		m_error += ": ";
		m_error += message;
		SGXL_LOG_ERROR("GLSL preprocessor: %s", m_error.c_str());
	}
	return false;
}

void GlslPreprocessor::warn(const char *message)
{
	SGXL_UNUSED(message);
	SGXL_LOG_WARN("GLSL preprocessor: line %d: %s", (int)m_lineno, message);
}

bool GlslPreprocessor::isDefined(const HashMap<Var> &vars, const String &name) const
{
	return vars.find(name.c_str()) != 0;
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

GlslToken GlslPreprocessor::getTok(char *st, char **ed, bool *skipped)
{
	GlslToken tok;
	tok.m_type = -1;
	*skipped = false;

	// Skip whitespace blocks and /* ... */ comments across line boundaries.
	while (true)
	{
		bool done = false;

		if (*st == '/' && *(st + 1) == '*')
		{
			m_incomment = true;
			st += 2;
		}

		while (m_incomment)
		{
			if (*st == '\0')
			{
				return tok;
			}
			if (*st == '*' && *(st + 1) == '/')
			{
				m_incomment = false;
				st += 2;
				break;
			}
			st++;
			done = true;
		}

		while (hsIsSpace(*st))
		{
			*skipped = true;
			st++;
			done = true;
		}

		if (!done)
		{
			break;
		}
	}

	if (*st == '\0')
	{
		return tok;
	}

	if (*st == '/' && *(st + 1) == '/')
	{
		return tok;
	}

	// Predefined tokens: punctuation first, then #directives (whole words only).
	const uint32_t tokenTextCount = (uint32_t)(sizeof(s_tokenTexts) / sizeof(s_tokenTexts[0]));
	for (uint32_t j = 0; j < tokenTextCount; j++)
	{
		const size_t length = strlen(s_tokenTexts[j]);
		const bool punctuation = j < PP_DEFINE;
		bool good = true;
		for (size_t i = 0; i < length; i++)
		{
			if (*(st + i) != s_tokenTexts[j][i])
			{
				good = false;
				break;
			}
		}
		if (good && (punctuation || !(hsIsAlnum(*(st + length))
			|| *(st + length) == '_')))
		{
			*ed = st + length;
			tok.m_type = (int32_t)j;
			return tok;
		}
	}

	// A single '#' (not followed by a known directive).
	if (*st == '#')
	{
		*ed = st + 1;
		tok.m_type = PP_HASH;
		return tok;
	}

	if (*st == 'L' && *(st + 1) == '"')
	{
		st += 2;
		char *p = st;
		while (*p != '\0')
		{
			if (*p == '"' && !(*(p - 1) == '\\' && *(p - 2) != '\\'))
			{
				tok.m_id.assign(st, (uint32_t)(p - st));
				tok.m_type = PP_WSTRING;
				*ed = p + 1;
				return tok;
			}
			p++;
		}
		fail("Unexpected EOF while scanning string const");
		return tok;
	}
	if (*st == 'L' && *(st + 1) == '\'')
	{
		st += 2;
		char *p = st;
		while (*p != '\0')
		{
			if (*p == '\'' && !(*(p - 1) == '\\' && *(p - 2) != '\\'))
			{
				tok.m_id.assign(st, (uint32_t)(p - st));
				tok.m_type = PP_WCHAR;
				*ed = p + 1;
				return tok;
			}
			p++;
		}
		fail("Unexpected EOF while scanning char const");
		return tok;
	}
	if (*st == '"')
	{
		st++;
		char *p = st;
		while (*p != '\0')
		{
			if (*p == '"' && !(*(p - 1) == '\\' && *(p - 2) != '\\'))
			{
				tok.m_id.assign(st, (uint32_t)(p - st));
				tok.m_type = PP_STRING;
				*ed = p + 1;
				return tok;
			}
			p++;
		}
		fail("Unexpected EOF while scanning string const");
		return tok;
	}
	if (*st == '\'')
	{
		st++;
		char *p = st;
		while (*p != '\0')
		{
			if (*p == '\'' && !(*(p - 1) == '\\' && *(p - 2) != '\\'))
			{
				tok.m_id.assign(st, (uint32_t)(p - st));
				tok.m_type = PP_CHAR;
				*ed = p + 1;
				return tok;
			}
			p++;
		}
		fail("Unexpected EOF while scanning char const");
		return tok;
	}
	if (hsIsAlpha(*st) || *st == '_' || *st == '$')
	{
		char *p = st;
		while (hsIsAlnum(*p) || *p == '_' || *p == '$')
		{
			p++;
		}
		*ed = p;
		tok.m_type = PP_IDENTIFIER;
		tok.m_id.assign(st, (uint32_t)(p - st));
		return tok;
	}
	if (hsIsDigit(*st))
	{
		char *p = st;
		char prev = ' ';
		while (hsIsAlnum(*p) || *p == '.' || *p == '\''
			|| (prev == 'E' && (*p == '+' || *p == '-')))
		{
			prev = hsToUpper(*p);
			p++;
		}
		*ed = p;
		tok.m_type = PP_NUMBER;
		tok.m_id.assign(st, (uint32_t)(p - st));
		return tok;
	}

	fail("Error could not parse token");
	return tok;
}

GlslTokenList GlslPreprocessor::getTokLine(char *buff)
{
	GlslTokenList line;

	// "#  define" becomes "#define" when '#' is the first non-blank character.
	char *st = buff;
	for (; *st != '\0'; st++)
	{
		if (*st == '#')
		{
			char *p = st;
			p++;
			bool foundSpace = false;
			while (hsIsSpace(*p))
			{
				foundSpace = true;
				p++;
			}
			if (foundSpace)
			{
				*st = ' ';
				*(p - 1) = '#';
			}
			break;
		}
		else if (!hsIsSpace(*st))
		{
			break;
		}
	}

	st = buff;
	bool skipped = false;
	while (true)
	{
		char *ed = st;
		GlslToken tok = getTok(st, &ed, &skipped);
		if (tok.m_type == -1 || m_failed)
		{
			break;
		}
		line.push_back(tok);
		st = ed;
		if (line.size() == 3 && line.front().m_type == PP_DEFINE
			&& tok.m_type == PP_OPEN_BRACKET && !skipped)
		{
			line.front().m_type = PP_DEFINE_FUNC;
		}
	}

	return line;
}

// ---------------------------------------------------------------------------
// Output formatting
// ---------------------------------------------------------------------------

String GlslPreprocessor::tok2Str(const GlslToken &tok) const
{
	String result;
	switch (tok.m_type)
	{
	case PP_IDENTIFIER:
	case PP_NUMBER:
		result = tok.m_id;
		break;
	case PP_STRING:
		result = "\"";
		result += tok.m_id;
		result += "\"";
		break;
	case PP_CHAR:
		result = "'";
		result += tok.m_id;
		result += "'";
		break;
	case PP_WSTRING:
		result = "L\"";
		result += tok.m_id;
		result += "\"";
		break;
	case PP_WCHAR:
		result = "L'";
		result += tok.m_id;
		result += "'";
		break;
	case PP_HASH:
		result = "#";
		break;
	case PP_DEFINE_FUNC:
		result = "#define";
		break;
	default:
		result = tokenText(tok.m_type);
		break;
	}
	return result;
}

String GlslPreprocessor::tok2StrArgs(const GlslToken &tok,
	const GlslTokenList &stringActuals, const Vector<String> &args) const
{
	if (tok.m_type == PP_IDENTIFIER)
	{
		int32_t argIndex = 0;
		for (GlslTokenList::ConstIterator it = stringActuals.begin();
			it != stringActuals.end(); ++it, ++argIndex)
		{
			if (argIndex < (int32_t)args.size() && tok.m_id == args[(uint32_t)argIndex])
			{
				return it->m_id;
			}
		}
	}
	return tok2Str(tok);
}

void GlslPreprocessor::writeLine(const GlslTokenList &line)
{
	String str;

	if (line.empty())
	{
	}
	else if (line.front().m_type == PP_DEFINE_FUNC)
	{
		GlslTokenList::ConstIterator it = line.begin();
		str += "#define ";
		++it;
		str += tok2Str(*it);
		++it;
		str += tok2Str(*it);
		++it;
		for (; it != line.end(); ++it)
		{
			str += " ";
			str += tok2Str(*it);
		}
	}
	else
	{
		GlslToken prev;
		prev.m_type = -1;
		for (GlslTokenList::ConstIterator it = line.begin(); it != line.end(); ++it)
		{
			if (!(it->m_type < PP_DEFINE))
			{
				if (prev.m_type != -1 && (!(prev.m_type < PP_DEFINE)))
				{
					str += " ";
				}
			}
			str += tok2Str(*it);
			prev = *it;
		}
	}
	str += '\n';
	m_outString += str;
}

// ---------------------------------------------------------------------------
// Macro expansion
// ---------------------------------------------------------------------------

bool GlslPreprocessor::replaceTokens(GlslTokenList &line, TokenIterator first,
	TokenIterator last, const GlslTokenList &replacement)
{
	if (first == last)
	{
		// Pure insertion.
		for (GlslTokenList::ConstIterator it = replacement.begin(); it != replacement.end(); ++it)
		{
			line.insert(first, *it);
		}
		return true;
	}
	if (last == line.end())
	{
		line.eraseRange(first, last);
		for (GlslTokenList::ConstIterator it = replacement.begin(); it != replacement.end(); ++it)
		{
			line.push_back(*it);
		}
		return true;
	}
	TokenIterator insertPosition = line.eraseRange(first, last);
	for (GlslTokenList::ConstIterator it = replacement.begin(); it != replacement.end(); ++it)
	{
		line.insert(insertPosition, *it);
	}
	return true;
}

bool GlslPreprocessor::replaceToken(GlslTokenList &line, TokenIterator first,
	TokenIterator last, const GlslToken &replacement)
{
	GlslTokenList one;
	one.push_back(replacement);
	return replaceTokens(line, first, last, one);
}

bool GlslPreprocessor::expand(GlslTokenList &line, HashMap<Var> &vars,
	Vector<String> used)
{
	Vector<String> used2;
	TokenIterator itTok = line.begin();
	while (itTok != line.end())
	{
		used2 = used;

		GlslToken tok = *itTok;
		bool found = false;

		if (tok.m_type == PP_IDENTIFIER && !usedContains(used, tok.m_id))
		{
			GlslTokenList lineReplace;
			Var varToReplace;
			varToReplace.m_functionLike = false;

			Var *pvar = vars.find(tok.m_id);
			if (pvar != 0)
			{
				varToReplace = *pvar;
				lineReplace = varToReplace.m_val;
				found = true;
			}

			if (found)
			{
				TokenIterator st = itTok;
				TokenIterator ed = itTok;
				++ed;

				bool functionLikeExpanded = false;
				if (varToReplace.m_functionLike && ed != line.end()
					&& ed->m_type == PP_OPEN_BRACKET)
				{
					if (varToReplace.m_args.empty())
					{
						return fail("Function-like macro with empty argument list used");
					}

					Vector<GlslTokenList> actuals;
					GlslTokenList actual;
					++ed;
					if (ed == line.end())
					{
						return false; // mismatched brackets; caller concatenates lines
					}

					if (ed->m_type == PP_CLOSE_BRACKET)
					{
						++ed;
					}
					else
					{
						int32_t level = 0;
						const bool vararg = (varToReplace.m_args.back() == "__VA_ARGS__");
						const uint32_t nargs = varToReplace.m_args.size();
						int32_t iarg = 0;

						while (!(ed->m_type == PP_CLOSE_BRACKET && level == 0))
						{
							if (ed->m_type == PP_OPEN_BRACKET)
							{
								level++;
							}
							if (ed->m_type == PP_CLOSE_BRACKET)
							{
								level--;
							}

							if (ed->m_type == PP_COMMA && level == 0
								&& !(vararg && iarg == (int32_t)nargs - 1))
							{
								actuals.push_back(actual);
								actual.clear();
								iarg++;
							}
							else
							{
								actual.push_back(*ed);
							}
							++ed;
							if (ed == line.end())
							{
								return false;
							}
						}
						actuals.push_back(actual);
						++ed;
					}

					if (actuals.size() != varToReplace.m_args.size())
					{
						return fail("Error: wrong number of arguments for function-like"
							" macro invocation");
					}

					Vector<GlslTokenList> expandedActuals;
					for (uint32_t i = 0; i < actuals.size(); i++)
					{
						expandedActuals.push_back(actuals[i]);
					}
					for (uint32_t i = 0; i < expandedActuals.size(); i++)
					{
						if (!expand(expandedActuals[i], vars, used2))
						{
							return false;
						}
					}

					GlslTokenList stringActuals;
					for (uint32_t i = 0; i < actuals.size(); i++)
					{
						String str;
						GlslToken prev;
						prev.m_type = -1;
						for (GlslTokenList::Iterator it = actuals[i].begin();
							it != actuals[i].end(); ++it)
						{
							if (prev.m_type != -1)
							{
								str += " ";
							}
							str += tok2Str(*it);
							prev = *it;
						}
						GlslToken stringToken;
						stringToken.m_type = PP_STRING;
						stringToken.m_id = str;
						stringActuals.push_back(stringToken);
					}

					TokenIterator it = lineReplace.begin();
					while (it != lineReplace.end())
					{
						TokenIterator it1 = it;
						++it1;
						if (it1 != lineReplace.end() && it1->m_type == PP_HASH2)
						{
							String str = tok2StrArgs(*it, stringActuals,
								varToReplace.m_args);
							do
							{
								++it1;
								if (it1 == lineReplace.end())
								{
									return fail("## cannot be at end of line");
								}
								str += tok2StrArgs(*it1, stringActuals,
									varToReplace.m_args);
								++it1;
							} while (it1 != lineReplace.end() && it1->m_type == PP_HASH2);

							char *tokenizeEnd = 0;
							bool skipped = false;
							GlslToken concatenated = getTok(const_cast<char *>(str.c_str()),
								&tokenizeEnd, &skipped);
							if (m_failed || concatenated.m_type == -1)
							{
								return fail("Malformed ## token concatenation");
							}
							if (!replaceToken(lineReplace, it, it1, concatenated))
							{
								return false;
							}
						}
						else if (it->m_type == PP_IDENTIFIER)
						{
							const int32_t argIndex = indexOfArg(varToReplace.m_args, it->m_id);
							if (argIndex >= 0)
							{
								if (!replaceTokens(lineReplace, it, it1,
									expandedActuals[(uint32_t)argIndex]))
								{
									return false;
								}
							}
						}
						else if (it->m_type == PP_HASH)
						{
							if (it1 == lineReplace.end() || it1->m_type != PP_IDENTIFIER)
							{
								return fail("# must be followed by variable");
							}
							const String name = it1->m_id;
							++it1;
							const int32_t argIndex = indexOfArg(varToReplace.m_args, name);
							if (argIndex < 0)
							{
								return fail("# must be followed by argument");
							}
							GlslTokenList::Iterator stringToken = stringActuals.begin();
							for (int32_t i = 0; i < argIndex; i++)
							{
								++stringToken;
							}
							GlslTokenList single;
							single.push_back(*stringToken);
							if (!replaceTokens(lineReplace, it, it1, single))
							{
								return false;
							}
						}
						it = it1;
					}
					functionLikeExpanded = true;
				}

				if (!(varToReplace.m_functionLike && !functionLikeExpanded))
				{
					used2.push_back(varToReplace.m_name);
					if (!expand(lineReplace, vars, used2))
					{
						return false;
					}
					if (!replaceTokens(line, st, ed, lineReplace))
					{
						return false;
					}
				}

				itTok = ed;

				if (ed != line.end() && ed->m_type == PP_OPEN_BRACKET)
				{
					// A pasted function-like macro name directly before '(' expands too.
					TokenIterator prev = ed;
					--prev;
					if (prev->m_type == PP_IDENTIFIER)
					{
						Var *next = vars.find(prev->m_id);
						if (next != 0 && next->m_functionLike)
						{
							itTok = prev;
						}
					}
				}
			}
		}
		if (!found)
		{
			++itTok;
		}
	}
	return true;
}

// ---------------------------------------------------------------------------
// #include support
// ---------------------------------------------------------------------------

bool GlslPreprocessor::findIncludeFile(const String &file, const String &include,
	bool quoted, String *outPath)
{
	if (quoted)
	{
		String base;
		for (int32_t i = (int32_t)file.size(); i >= 0; i--)
		{
			if (file[i] == '/')
			{
				base = file.substr(0, (uint32_t)(i + 1));
				break;
			}
		}
		String relativePath = base + include;
		FILE *handle = fopen(relativePath.c_str(), "r");
		if (handle != 0)
		{
			fclose(handle);
			*outPath = relativePath;
			return true;
		}
	}

	for (uint32_t i = 0; i < m_includePaths.size(); i++)
	{
		String candidate = m_includePaths[i] + include;
		FILE *handle = fopen(candidate.c_str(), "r");
		if (handle != 0)
		{
			fclose(handle);
			*outPath = candidate;
			return true;
		}
	}

	fail("Could not open include file");
	return false;
}

// ---------------------------------------------------------------------------
// #if helpers
// ---------------------------------------------------------------------------

bool GlslPreprocessor::expandIfFuncs(GlslTokenList &line, HashMap<Var> &vars)
{
	TokenIterator it = line.begin();
	while (it != line.end())
	{
		if (it->m_type == PP_IDENTIFIER && it->m_id == "defined")
		{
			TokenIterator ed = it;
			++ed;
			if (ed == line.end())
			{
				return fail("unexpected end of line when processing defined");
			}

			String name;
			if (ed->m_type == PP_IDENTIFIER || ed->m_type == PP_NOEXPAND)
			{
				name = ed->m_id;
				++ed;
			}
			else if (ed->m_type == PP_OPEN_BRACKET)
			{
				++ed;
				if (ed == line.end() || (ed->m_type != PP_IDENTIFIER
					&& ed->m_type != PP_NOEXPAND))
				{
					return fail("defined bad, expecting identifier");
				}
				name = ed->m_id;
				++ed;
				if (ed == line.end() || ed->m_type != PP_CLOSE_BRACKET)
				{
					return fail("expected ) on defined");
				}
				++ed;
			}
			else
			{
				return fail("defined must specify a macro");
			}

			GlslToken token;
			token.m_type = PP_NUMBER;
			token.m_id = "0";
			if ((name == "__has_cpp_attribute" && !m_attributeMap.empty())
				|| (name == "__has_include" && m_hasIncludeSupported)
				|| isDefined(vars, name))
			{
				token.m_id = "1";
			}

			if (!replaceToken(line, it, ed, token))
			{
				return false;
			}
			it = ed;
		}
		else if (it->m_type == PP_IDENTIFIER && it->m_id == "__has_include"
			&& m_hasIncludeSupported)
		{
			TokenIterator ed = it;
			++ed;
			if (ed == line.end() || ed->m_type != PP_OPEN_BRACKET)
			{
				return fail("Malformed __has_include");
			}
			++ed;
			if (ed == line.end() || ed->m_type != PP_LESSTHAN)
			{
				return fail("Weird __has_include, expected <");
			}
			++ed;

			String include;
			while (ed != line.end() && ed->m_type != PP_GREATERTHAN)
			{
				include += tok2Str(*ed);
				++ed;
			}
			if (ed == line.end())
			{
				return fail("Weird __has_include, expected >");
			}
			++ed;
			if (ed == line.end() || ed->m_type != PP_CLOSE_BRACKET)
			{
				return fail("Weird __has_include, expected )");
			}
			++ed;

			GlslToken token;
			token.m_type = PP_NUMBER;
			token.m_id = "0";
			String ignored;
			if (findIncludeFile("", include, false, &ignored))
			{
				token.m_id = "1";
			}
			else
			{
				// A missing include is not an error for __has_include.
				m_failed = false;
				m_error.clear();
				m_errorLine = 0;
			}
			if (!replaceToken(line, it, ed, token))
			{
				return false;
			}
			it = ed;
		}
		else if (it->m_type == PP_IDENTIFIER && it->m_id == "__has_cpp_attribute"
			&& !m_attributeMap.empty())
		{
			TokenIterator ed = it;
			++ed;
			if (ed == line.end() || ed->m_type != PP_OPEN_BRACKET)
			{
				return fail("Malformed __has_cpp_attribute");
			}
			++ed;
			if (ed == line.end() || ed->m_type != PP_IDENTIFIER)
			{
				return fail("Malformed __has_cpp_attribute, expected identifier");
			}
			const String id = ed->m_id;
			++ed;
			if (ed == line.end() || ed->m_type != PP_CLOSE_BRACKET)
			{
				return fail("Malformed __has_cpp_attribute, expected )");
			}
			++ed;

			GlslToken token;
			token.m_type = PP_NUMBER;
			const String *value = m_attributeMap.find(id);
			token.m_id = value != 0 ? *value : String("0");
			if (!replaceToken(line, it, ed, token))
			{
				return false;
			}
			it = ed;
		}
		else
		{
			++it;
		}
	}
	return true;
}

bool GlslPreprocessor::expandIf(GlslTokenList &line, HashMap<Var> &vars)
{
	if (!expandIfFuncs(line, vars))
	{
		return false;
	}
	if (!expand(line, vars, Vector<String>()))
	{
		return false;
	}
	if (!expandIfFuncs(line, vars))
	{
		return false;
	}

	for (GlslTokenList::Iterator it = line.begin(); it != line.end(); ++it)
	{
		if (it->m_type == PP_IDENTIFIER)
		{
			it->m_type = PP_NUMBER;
			it->m_id = "0";
		}
	}
	return true;
}

bool GlslPreprocessor::mismatched(const GlslTokenList &line,
	const HashMap<Var> &vars) const
{
	if (line.empty())
	{
		return false;
	}

	GlslTokenList::ConstIterator it = line.begin();
	while (it != line.end())
	{
		GlslTokenList::ConstIterator it2 = it;
		++it2;
		if (it2 == line.end())
		{
			break;
		}

		if (it2->m_type == PP_OPEN_BRACKET && it->m_type == PP_IDENTIFIER)
		{
			const Var *var = vars.find(it->m_id.c_str());
			if (var != 0 && var->m_functionLike)
			{
				++it2;
				if (it2 == line.end())
				{
					return true;
				}

				int32_t level = 0;
				while (!(it2->m_type == PP_CLOSE_BRACKET && level == 0))
				{
					if (it2->m_type == PP_OPEN_BRACKET)
					{
						level++;
					}
					if (it2->m_type == PP_CLOSE_BRACKET)
					{
						level--;
					}
					++it2;
					if (it2 == line.end())
					{
						return true;
					}
				}
				++it2;
			}
		}
		it = it2;
	}
	return false;
}

void GlslPreprocessor::setLineFile(int32_t lineno, const String &fname)
{
	Var *fileVar = m_vars.find("__FILE__");
	if (fileVar != 0 && !fileVar->m_val.empty())
	{
		fileVar->m_val.front().m_id = fname;
	}
	Var *lineVar = m_vars.find("__LINE__");
	if (lineVar != 0 && !lineVar->m_val.empty())
	{
		lineVar->m_val.front().m_id = intToString((int64_t)lineno);
	}

	m_lineno = lineno;
	m_fname = fname;
}

void GlslPreprocessor::preventDefinedExpand(GlslTokenList &value)
{
	for (GlslTokenList::Iterator it = value.begin(); it != value.end(); ++it)
	{
		if (it->m_type == PP_IDENTIFIER && it->m_id == "defined")
		{
			GlslTokenList::Iterator it2 = it;
			++it2;
			if (it2 == value.end())
			{
				return;
			}
			if (it2->m_type == PP_IDENTIFIER)
			{
				it2->m_type = PP_NOEXPAND;
			}
			++it2;
			if (it2 == value.end())
			{
				return;
			}
			if (it2->m_type == PP_IDENTIFIER)
			{
				it2->m_type = PP_NOEXPAND;
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Line processing
// ---------------------------------------------------------------------------

bool GlslPreprocessor::processLine(uint32_t &lineIndex, HashMap<Var> &vars,
	const String &fname, int32_t &lineno, bool write)
{
	const uint32_t lineCount = m_lines.size();
	if (lineIndex >= lineCount)
	{
		if (m_failed)
		{
			return false;
		}
		return fail("Unexpected end of file while processing preprocessor block");
	}

	GlslTokenList line = m_lines[lineIndex];
	setLineFile(lineno, fname);

	if (line.empty())
	{
		lineIndex++;
		lineno++;
		return true;
	}

	// A directive must be the first token of its line.
	{
		uint32_t ind = 0;
		for (GlslTokenList::Iterator it = line.begin(); it != line.end(); ++it)
		{
			if (ind > 0 && it->m_type >= PP_DEFINE && it->m_type <= PP_PRAGMA)
			{
				return fail("Preprocessor directive must be first token in line");
			}
			ind++;
		}
	}

	const int32_t type = line.front().m_type;
	if (type == PP_ENDIF || type == PP_ELSE || type == PP_ELIF)
	{
		return fail("Malformed if block");
	}

	if (type == PP_ERROR)
	{
		if (write)
		{
			String message;
			for (GlslTokenList::Iterator it = line.begin(); it != line.end(); ++it)
			{
				message += tok2Str(*it);
			}
			fail("Preprocessor terminated with #error");
			return false;
		}
		lineIndex++;
		lineno++;
		return true;
	}
	else if (type == PP_WARNING)
	{
		if (write)
		{
			String message;
			for (GlslTokenList::Iterator it = line.begin(); it != line.end(); ++it)
			{
				message += tok2Str(*it);
			}
			warn(message.c_str());
		}
		lineIndex++;
		lineno++;
		return true;
	}
	else if (type == PP_PRAGMA)
	{
		if (write)
		{
			if (line.size() < 2)
			{
				lineIndex++;
				lineno++;
				return true;
			}
			TokenIterator it = line.begin();
			++it;
			if (it->m_type == PP_IDENTIFIER && it->m_id == "once")
			{
				m_blacklist.push_back(fname);
				writeLine(line);
			}
			else if (it->m_type == PP_IDENTIFIER && it->m_id == "push_macro")
			{
				++it;
				if (it == line.end() || it->m_type != PP_OPEN_BRACKET)
				{
					return fail("Expected (");
				}
				++it;
				if (it == line.end() || it->m_type != PP_STRING)
				{
					return fail("Expected string");
				}
				const String name = it->m_id;
				++it;
				if (it == line.end() || it->m_type != PP_CLOSE_BRACKET)
				{
					return fail("Expected )");
				}
				Var *previous = vars.find(name.c_str());
				if (previous != 0)
				{
					m_stacks.getOrCreate(name.c_str()).push_back(*previous);
				}
			}
			else if (it->m_type == PP_IDENTIFIER && it->m_id == "pop_macro")
			{
				++it;
				if (it == line.end() || it->m_type != PP_OPEN_BRACKET)
				{
					return fail("Expected (");
				}
				++it;
				if (it == line.end() || it->m_type != PP_STRING)
				{
					return fail("Expected string");
				}
				const String name = it->m_id;
				++it;
				if (it == line.end() || it->m_type != PP_CLOSE_BRACKET)
				{
					return fail("Expected )");
				}

				Vector<Var> *stack = m_stacks.find(name.c_str());
				if (stack == 0)
				{
					vars.eraseKey(name.c_str());
				}
				else if (!stack->empty())
				{
					vars.set(name.c_str(), stack->back());
					stack->pop_back();
				}
			}
			else
			{
				if (!expand(line, vars, Vector<String>()))
				{
					return false;
				}
				writeLine(line);
			}
		}
		lineIndex++;
		lineno++;
		return true;
	}
	else if (type == PP_LINE)
	{
		if (line.size() < 2)
		{
			return fail("Malformed #line");
		}
		TokenIterator it = line.begin();
		++it;
		if (it->m_type == PP_NUMBER)
		{
			const int32_t parsed = (int32_t)strtol(it->m_id.c_str(), 0, 0);
			lineno = parsed;
			setLineFile(lineno, fname);
		}
		lineIndex++;
		lineno++;
		return true;
	}
	else if (type == PP_INCLUDE)
	{
		if (write)
		{
			if (line.size() < 2)
			{
				return fail("Malformed #include");
			}
			TokenIterator it = line.begin();
			++it;

			if (it->m_type != PP_LESSTHAN && it->m_type != PP_STRING)
			{
				// Computed include.
				if (!expand(line, vars, Vector<String>()))
				{
					return false;
				}
				it = line.begin();
				++it;
			}

			String includeFile;
			if (it->m_type == PP_STRING)
			{
				if (!findIncludeFile(fname, it->m_id, true, &includeFile))
				{
					return false;
				}
			}
			else
			{
				if (it->m_type != PP_LESSTHAN)
				{
					return fail("Weird INCLUDE, expected <");
				}
				++it;
				String include;
				while (it != line.end() && it->m_type != PP_GREATERTHAN)
				{
					if (it->m_type == PP_STRING || it->m_type == PP_CHAR)
					{
						return fail("Weird Include: string or char literal found in"
							" <filename>");
					}
					if (it->m_type == PP_IDENTIFIER || it->m_type == PP_NUMBER)
					{
						include += it->m_id;
					}
					else
					{
						include += tokenText(it->m_type);
					}
					++it;
				}
				if (!findIncludeFile(fname, include, false, &includeFile))
				{
					return false;
				}
			}

			bool blacklisted = false;
			for (uint32_t i = 0; i < m_blacklist.size(); i++)
			{
				if (m_blacklist[i] == includeFile)
				{
					blacklisted = true;
					break;
				}
			}
			if (!blacklisted)
			{
				String contents;
				if (!readWholeFile(includeFile, &contents))
				{
					return fail("Could not read include file");
				}
				if (!processFile(contents.c_str(), contents.size(), includeFile, vars))
				{
					return false;
				}
			}

			bool alreadyIncluded = false;
			for (uint32_t i = 0; i < m_included.size(); i++)
			{
				if (m_included[i] == includeFile)
				{
					alreadyIncluded = true;
					break;
				}
			}
			if (!alreadyIncluded)
			{
				m_included.push_back(includeFile);
			}
		}
		lineIndex++;
		lineno++;
		return true;
	}
	else if (type == PP_DEFINE || type == PP_DEFINE_FUNC)
	{
		if (write)
		{
			TokenIterator it = line.begin();
			++it;
			if (it == line.end() || it->m_type != PP_IDENTIFIER)
			{
				return fail("Malformed #define");
			}

			Var var;
			var.m_functionLike = (type == PP_DEFINE_FUNC);
			var.m_name = it->m_id;
			++it;

			if (type == PP_DEFINE_FUNC)
			{
				if (it == line.end() || it->m_type != PP_OPEN_BRACKET)
				{
					return fail("Expected (");
				}
				++it;
				while (it != line.end() && it->m_type != PP_CLOSE_BRACKET)
				{
					if (it->m_type == PP_DOT3)
					{
						var.m_args.push_back("__VA_ARGS__");
					}
					else if (it->m_type == PP_IDENTIFIER)
					{
						var.m_args.push_back(it->m_id);
					}
					else if (it->m_type != PP_COMMA)
					{
						return fail("Error in arg list");
					}
					++it;
				}
				if (it == line.end())
				{
					return fail("Expected )");
				}
				++it;

				for (uint32_t i = 0; i < var.m_args.size(); i++)
				{
					if (i + 1 < var.m_args.size() && var.m_args[i] == "__VA_ARGS__")
					{
						return fail("... must be last argument");
					}
				}
			}

			for (; it != line.end(); ++it)
			{
				var.m_val.push_back(*it);
			}
			preventDefinedExpand(var.m_val);

			if (vars.find(var.m_name.c_str()) != 0)
			{
				warn("redefining macro");
			}
			vars.set(var.m_name.c_str(), var);
		}
		lineIndex++;
		lineno++;
		return true;
	}
	else if (type == PP_UNDEF)
	{
		if (write)
		{
			TokenIterator it = line.begin();
			++it;
			if (it == line.end() || it->m_type != PP_IDENTIFIER)
			{
				return fail("Malformed #undef");
			}
			const String name = it->m_id;
			if (vars.find(name.c_str()) == 0)
			{
				warn("#undef used but macro not defined");
			}
			else
			{
				vars.eraseKey(name.c_str());
			}
		}
		lineIndex++;
		lineno++;
		return true;
	}
	else if (type == PP_IF || type == PP_IFDEF || type == PP_IFNDEF)
	{
		bool shouldWrite = false;
		bool done = false;

		if (type == PP_IF)
		{
			if (!expandIf(line, vars))
			{
				return false;
			}
			int64_t result = 0;
			if (!m_expression.evaluate(line, &result))
			{
				return fail("Invalid #if expression");
			}
			if (result != 0)
			{
				shouldWrite = true;
				done = true;
			}
		}
		else
		{
			TokenIterator it = line.begin();
			++it;
			if (it == line.end())
			{
				return fail("Malformed #ifdef/#ifndef");
			}
			const String name = it->m_id;
			const bool defined = (name == "__has_include" && m_hasIncludeSupported)
				|| (name == "__has_cpp_attribute" && !m_attributeMap.empty())
				|| isDefined(vars, name);
			if (type == PP_IFDEF && defined)
			{
				shouldWrite = true;
				done = true;
			}
			else if (type == PP_IFNDEF && !defined)
			{
				shouldWrite = true;
				done = true;
			}
		}

		lineIndex++;
		lineno++;

		while (lineIndex < lineCount
			&& (m_lines[lineIndex].empty()
				|| m_lines[lineIndex].front().m_type != PP_ENDIF))
		{
			setLineFile(lineno, fname);

			if (lineIndex >= lineCount)
			{
				break;
			}
			if (m_lines[lineIndex].empty())
			{
				lineIndex++;
				lineno++;
			}
			else if (m_lines[lineIndex].front().m_type == PP_ELSE)
			{
				lineIndex++;
				lineno++;
				shouldWrite = !done;
			}
			else if (m_lines[lineIndex].front().m_type == PP_ELIF)
			{
				GlslTokenList line2;
				if (!done)
				{
					line2 = m_lines[lineIndex];
					if (!expandIf(line2, vars))
					{
						return false;
					}
				}

				if (!done)
				{
					int64_t result = 0;
					if (!m_expression.evaluate(line2, &result))
					{
						return fail("Invalid #elif expression");
					}
					if (result != 0)
					{
						shouldWrite = true;
						done = true;
					}
					else
					{
						shouldWrite = false;
					}
				}
				else
				{
					shouldWrite = false;
				}

				lineIndex++;
				lineno++;
			}
			else
			{
				if (!processLine(lineIndex, vars, fname, lineno, write && shouldWrite))
				{
					return false;
				}
			}
		}

		if (lineIndex >= lineCount)
		{
			return fail("Unterminated #if block");
		}
		lineIndex++;
		lineno++;
		return true;
	}

	// Ordinary line: expand macros and write it out.
	if (write)
	{
		if (m_mode == kModeFull)
		{
			while (true)
			{
				if (expand(line, vars, Vector<String>()))
				{
					break;
				}
				if (m_failed)
				{
					return false;
				}
				while (mismatched(line, vars))
				{
					lineIndex++;
					lineno++;
					if (lineIndex >= lineCount)
					{
						return fail("Unexpected end of file while expanding macro");
					}
					GlslTokenList line2 = m_lines[lineIndex];
					for (GlslTokenList::Iterator it = line2.begin(); it != line2.end(); ++it)
					{
						line.push_back(*it);
					}
				}
			}
			writeLine(line);
		}
		else if (m_mode == kModeFlatten)
		{
			writeLine(line);
		}
	}

	lineIndex++;
	lineno++;
	return true;
}

// ---------------------------------------------------------------------------
// File processing
// ---------------------------------------------------------------------------

bool GlslPreprocessor::processFile(const char *source, uint32_t sourceLength,
	const String &fname, HashMap<Var> &vars)
{
	// Work on a mutable copy inside m_sourceBuffer: line splitting writes terminators
	// into the buffer and line continuations are blanked in place.
	m_sourceBuffer.assign(source, sourceLength);
	m_sourceBuffer.reserve(sourceLength + 4);
	m_sourceBuffer.append('\0');
	m_sourceBuffer.append('\0');
	char *buffer = m_sourceBuffer.data();

	m_incomment = false;
	m_lines.clear();

	char *st = buffer;
	bool done = false;
	m_lineno = 1;

	while (!done)
	{
		char *ed = st;
		int32_t extra = 0;
		while (*ed != '\r' && *ed != '\n' && *ed != '\0')
		{
			if (*ed == '\\' && *(ed + 1) == '\n')
			{
				*ed = ' ';
				*(ed + 1) = ' ';
				extra++;
			}
			else if (*ed == '\\' && *(ed + 1) == '\r' && *(ed + 2) == '\n')
			{
				*ed = ' ';
				*(ed + 1) = ' ';
				*(ed + 2) = ' ';
				extra++;
			}
			ed++;
		}

		int32_t skip = 0;
		if (*ed == '\0')
		{
			done = true;
		}
		else if (*ed == '\r' && *(ed + 1) == '\n')
		{
			skip = 2;
		}
		else
		{
			skip = 1;
		}

		*ed = '\0';

		if (m_failed)
		{
			return false;
		}
		m_lines.push_back(getTokLine(st));
		if (m_failed)
		{
			return false;
		}
		m_lineno++;

		for (int32_t i = 0; i < extra; i++)
		{
			m_lines.push_back(GlslTokenList());
			m_lineno++;
		}

		if (!done)
		{
			st = ed + skip;
		}
	}

	if (m_incomment)
	{
		return fail("runaway multiline comment");
	}

	uint32_t lineIndex = 0;
	int32_t lineno = 1;
	while (lineIndex < m_lines.size())
	{
		if (!processLine(lineIndex, vars, fname, lineno, true))
		{
			return false;
		}
	}
	return true;
}

bool GlslPreprocessor::processDefineLine(const char *text, HashMap<Var> &vars)
{
	m_sourceBuffer.assign(text, hsTextLength(text));
	m_sourceBuffer.reserve(m_sourceBuffer.size() + 4);
	m_sourceBuffer.append('\0');
	m_sourceBuffer.append('\0');
	m_incomment = false;

	m_lines.clear();
	m_lines.push_back(getTokLine(m_sourceBuffer.data()));
	if (m_failed)
	{
		return false;
	}

	uint32_t lineIndex = 0;
	int32_t lineno = 1;
	return processLine(lineIndex, vars, String(), lineno, true);
}

// ---------------------------------------------------------------------------
// Public entry point (VitaGL glsl_preprocessor_run replacement)
// ---------------------------------------------------------------------------

bool GlslPreprocessor::run(const char *source, uint32_t sourceLength, String *outText)
{
	reset();
	if (outText != 0)
	{
		outText->clear();
	}
	if (source == 0 && sourceLength != 0)
	{
		return fail("Invalid shader source");
	}

	m_mode = kModeFull;
	m_hasIncludeSupported = false;

	time_t clock = time(0);
	tm *now = localtime(&clock);

	Var var;
	GlslToken token;

	token.m_type = PP_STRING;
	token.m_id = "";
	var.m_name = "__FILE__";
	var.m_functionLike = false;
	var.m_val.push_back(token);
	m_vars.set(var.m_name.c_str(), var);

	token.m_type = PP_NUMBER;
	token.m_id = "0";
	var.m_name = "__LINE__";
	var.m_val.clear();
	var.m_val.push_back(token);
	m_vars.set(var.m_name.c_str(), var);

	token.m_type = PP_STRING;
	token.m_id = now != 0 ? asctime(now) : "";
	var.m_name = "__DATE__";
	var.m_val.clear();
	var.m_val.push_back(token);
	m_vars.set(var.m_name.c_str(), var);

	var.m_name = "__TIME__";
	m_vars.set(var.m_name.c_str(), var);

	// Entry-point defines exactly like VitaGL's glsl_preprocessor_run().
	if (!processDefineLine("#define GL_ES 1", m_vars))
	{
		return false;
	}
	if (!processDefineLine("#define VITAGL", m_vars))
	{
		return false;
	}

	if (!processFile(source, sourceLength, String(), m_vars))
	{
		return false;
	}

	if (outText != 0)
	{
		*outText = m_outString;
	}
	return true;
}

} // namespace shader
} // namespace sgxl
