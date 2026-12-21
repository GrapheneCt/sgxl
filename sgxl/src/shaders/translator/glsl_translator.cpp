#include "shaders/translator/glsl_translator.h"

#include <stdio.h>
#include <string.h>

#include "shaders/translator/ffp_templates.h"
#include "shaders/translator/glsl_texture_size_name.h"
#include "utils/dbg.h"

// Port of VitaGL source/utils/glsl_utils.c. Function/step order and the emitted text
// layout are kept identical; the file-global state of the reference (glsl_bindings_map,
// glsl_current_ref_idx, glsl_is_first_shader, glsl_custom_bindings, glsl_precision_low,
// glsl_sema_mode) lives in GlslTranslator so translations are re-entrant per instance.

namespace sgxl {
namespace shader {

namespace {

const char *const kFfpBindNames[] =
{
	"gl_ModelViewProjectionMatrix",
	"gl_ModelViewMatrix",
	"gl_NormalMatrix"
};
const char *const kFfpBindDefines[] =
{
	"#define VGL_HAS_MVP\n",
	"#define VGL_HAS_MV\n",
	"#define VGL_HAS_NM\n"
};
const uint32_t kFfpBindCount = 3;

void replaceMarker(TextBuffer *buffer, uint32_t preambleSize, const char *marker,
	const char *replacement)
{
	char *found = hsFindText(buffer->data() + preambleSize, marker);
	const uint32_t replacementLength = hsTextLength(replacement);
	while (found != 0)
	{
		const uint32_t offset = (uint32_t)(found - buffer->data());
		buffer->replace(offset, 1, replacement, replacementLength);
		found = hsFindText(buffer->data() + preambleSize, marker);
	}
}

void replaceMarkerProgressive(TextBuffer *buffer, uint32_t preambleSize,
	const char *marker, const char *prefix, const char *suffix)
{
	char *found = hsFindText(buffer->data() + preambleSize, marker);
	uint32_t index = 1;
	while (found != 0)
	{
		char line[32];
		const int lineLength = snprintf(line, sizeof(line), "%s%u%s", prefix, index,
			suffix);
		index++;
		if (lineLength <= 0)
		{
			return;
		}
		const uint32_t offset = (uint32_t)(found - buffer->data());
		buffer->replace(offset, 1, line, (uint32_t)lineLength);
		found = hsFindText(buffer->data() + preambleSize, marker);
	}
}

// Replaces every '*' operator with a vglMul() call so GLSL vector*matrix /
// matrix*vector semantics match (Cg's '*' is component-wise). Same heuristic matcher
// as the reference (it is not a full parser).
bool injectMul(char *text, uint32_t textLength, TextBuffer *out, uint32_t preambleSize)
{
	char *star = hsFindText(text + preambleSize, "*");
	while (star != 0 && star[1] == '=')
	{
		star = hsFindText(star + 1, "*");
	}
	if (star == 0)
	{
		return false;
	}

	const uint32_t starOffset = (uint32_t)(star - text);
	out->init(text, textLength, textLength >> 2);
	text = out->data();
	star = text + starOffset;
	while (star != 0 && star[1] == '=')
	{
		star = hsFindText(star + 1, "*");
	}

	TextBuffer replacement;
	while (star != 0)
	{
		char *left = star - 1;
		int32_t paraLeft = 0;
		int32_t quadParaLeft = 0;
		int32_t found = 0;
		while (left != text)
		{
			switch (*left)
			{
			case 'n':
				if (left - 5 >= text && !strncmp(left - 5, "return", 6))
				{
					if (left[1] == ' ' || left[1] == '\t')
					{
						left++;
					}
					found = 1;
				}
				break;
			case ' ':
			case '\t':
				break;
			case '[':
				quadParaLeft--;
				if (quadParaLeft < 0)
				{
					found = 2;
				}
				break;
			case ']':
				quadParaLeft++;
				break;
			case ')':
				paraLeft++;
				break;
			case '(':
				paraLeft--;
				if (paraLeft < 0)
				{
					found = 1;
				}
				break;
			case '!':
			case '=':
			case '>':
			case '<':
			case ',':
			case '?':
			case ':':
				if (paraLeft == 0 && quadParaLeft == 0)
				{
					found = 1;
				}
				break;
			case '-':
			case '+':
				if (left - 2 >= text && (*(left - 1) == 'E' || *(left - 1) == 'e')
					&& *(left - 2) >= '0' && *(left - 2) <= '9')
				{
					break;
				}
				if (paraLeft == 0 && quadParaLeft == 0)
				{
					found = 1;
				}
				break;
			default:
				break;
			}
			if (found != 0)
			{
				left++;
				break;
			}
			left--;
		}

		found = 0;
		char *right = star + 1;
		paraLeft = 0;
		int32_t literal = 0;
		while (*right != '\0')
		{
			switch (*right)
			{
			case ' ':
			case '\t':
				break;
			case ']':
				quadParaLeft--;
				if (quadParaLeft < 0)
				{
					found = 2;
				}
				break;
			case '[':
				quadParaLeft++;
				break;
			case '(':
				paraLeft++;
				break;
			case ')':
				paraLeft--;
				if (paraLeft < 0)
				{
					found = 1;
				}
				break;
			case '>':
			case '<':
			case ',':
			case ':':
			case '*':
				if (paraLeft == 0 && quadParaLeft == 0)
				{
					found = 1;
				}
				break;
			case '-':
			case '+':
				if (right - 2 >= text && (*(right - 1) == 'E' || *(right - 1) == 'e')
					&& *(right - 2) >= '0' && *(right - 2) <= '9')
				{
					break;
				}
				if (paraLeft == 0 && quadParaLeft == 0 && literal != 0)
				{
					found = 1;
				}
				break;
			case ';':
				found = 1;
				break;
			default:
				literal = 1;
				break;
			}
			if (found != 0)
			{
				break;
			}
			right++;
		}

		if (found < 2)
		{
			const uint32_t leftOffset = (uint32_t)(left - text);
			const uint32_t matchStarOffset = (uint32_t)(star - text);
			const uint32_t rightOffset = (uint32_t)(right - text);
			replacement.reset();
			replacement.reserve((rightOffset - leftOffset) + 10);
			replacement.append(" vglMul(", 8);
			replacement.append(text + leftOffset, matchStarOffset - leftOffset);
			replacement.append(",", 1);
			replacement.append(text + matchStarOffset + 1, rightOffset - matchStarOffset - 1);
			replacement.append(")", 1);
			out->replace(leftOffset, rightOffset - leftOffset, replacement.data(),
				replacement.size());
			text = out->data();
			star = hsFindText(text + preambleSize, "*");
		}
		else
		{
			const uint32_t jump = (uint32_t)(right - text);
			star = hsFindText(text + jump, "*");
		}

		while (star != 0 && star[1] == '=')
		{
			star = hsFindText(star + 1, "*");
		}
	}
	replacement.release();
	return true;
}

// Post-preprocessor cleanup applied before the preamble is injected (VitaGL
// glsl_translator_process: remove precision declarations and map gl_FragData[0]).
void prepareSource(String *source)
{
	char *text = source->data();
	if (text == 0)
	{
		return;
	}

	char *precision = hsFindText(text, "precision ");
	while (precision != 0)
	{
		precision[0] = ' ';
		precision++;
		if (*precision == ';')
		{
			precision[0] = ' ';
			precision = hsFindText(precision, "precision ");
		}
		else if (*precision == '\0')
		{
			break;
		}
	}

	char *fragData = hsFindText(text, "gl_FragData[0]");
	while (fragData != 0)
	{
		memcpy(fragData, "gl_FragColor", 12);
		fragData[12] = ' ';
		fragData[13] = ' ';
		fragData = hsFindText(fragData, "gl_FragData[0]");
	}
}

// Adds "static" to global GLSL variables (Cg would treat them as uniforms).
bool handleGlobals(char *text, TextBuffer *out, uint32_t preambleSize)
{
	bool hasGlobals = false;
	uint32_t globalsCount = 0;
	char *source = text;
	char *type = text + preambleSize;
	char *lastFuncStart = hsFindText(type, "{");
	char *lastFuncEnd = lastFuncStart != 0 ? hsFindText(lastFuncStart, "}") : 0;
	char *nextFuncStart = lastFuncStart != 0 ? hsFindText(lastFuncStart + 1, "{") : 0;

	while (nextFuncStart != 0 && lastFuncEnd != 0 && nextFuncStart < lastFuncEnd)
	{
		lastFuncEnd = hsFindText(lastFuncEnd + 1, "}");
		nextFuncStart = hsFindText(nextFuncStart + 1, "{");
	}

	while (type != 0)
	{
		while (*type == ' ' || *type == '\t' || *type == '\r' || *type == '\n')
		{
			type++;
		}
		if (*type == '\0')
		{
			break;
		}
		if (!strncmp(type, "float", 5) || !strncmp(type, "int", 3)
			|| !strncmp(type, "vec", 3) || !strncmp(type, "ivec", 4)
			|| !strncmp(type, "mat", 3) || !strncmp(type, "const", 5)
			|| !strncmp(type, "lowp", 4) || !strncmp(type, "mediump", 7)
			|| !strncmp(type, "highp", 5))
		{
			char *varEnd = hsFindText(type, ";");
			bool retry = true;
			while (retry)
			{
				retry = false;
				if (varEnd == 0)
				{
					type = 0;
					break;
				}
				if (lastFuncStart != 0 && lastFuncEnd != 0 && type > lastFuncStart
					&& varEnd < lastFuncEnd)
				{
					// Variable is inside a function: skip the whole function.
					type = lastFuncEnd + 1;
				}
				else if (lastFuncEnd != 0 && type > lastFuncEnd)
				{
					// Variable is after the last function: update the function range.
					lastFuncStart = nextFuncStart;
					lastFuncEnd = hsFindText(lastFuncEnd + 1, "}");
					if (lastFuncStart != 0)
					{
						nextFuncStart = hsFindText(lastFuncStart + 1, "{");
					}
					while (nextFuncStart != 0 && lastFuncEnd != 0
						&& nextFuncStart < lastFuncEnd)
					{
						lastFuncEnd = hsFindText(lastFuncEnd + 1, "}");
						nextFuncStart = hsFindText(nextFuncStart + 1, "{");
					}
					retry = true;
				}
				else if (lastFuncStart == 0 || varEnd < lastFuncStart)
				{
					// Global variable: mark it for the "static" prefix pass.
					type[0] = '\v';
					type = varEnd + 1;
					hasGlobals = true;
					globalsCount++;
				}
				else
				{
					type = lastFuncEnd + 1;
				}
			}
		}
		else
		{
			type = hsFindText(type, ";");
			if (type != 0)
			{
				type++;
			}
		}
	}

	if (!hasGlobals)
	{
		return false;
	}

	out->init(source, hsTextLength(source), globalsCount * 7);
	replaceMarker(out, preambleSize, "\vloat", "static f");
	replaceMarker(out, preambleSize, "\vnt", "static i");
	replaceMarker(out, preambleSize, "\vec", "static v");
	replaceMarker(out, preambleSize, "\vvec", "static i");
	replaceMarker(out, preambleSize, "\vat", "static m");
	replaceMarker(out, preambleSize, "\vonst", "static c");
	replaceMarker(out, preambleSize, "\vowp", "static l");
	replaceMarker(out, preambleSize, "\vediump", "static m");
	replaceMarker(out, preambleSize, "\vighp", "static h");
	return true;
}

// Rewrites GLSL uniform blocks to Cg BUFFER[] semantics (VitaGL HAVE_GLSL_UBOS).
bool handleUbos(char *text, TextBuffer *out, uint32_t preambleSize)
{
	bool hasUbos = false;
	uint32_t uboCount = 0;
	char *type = hsFindText(text + preambleSize, "uniform");
	while (type != 0)
	{
		char *brace = hsFindText(type, "{");
		char *semi = hsFindText(type, ";");
		if (brace != 0 && semi != 0 && brace < semi)
		{
			char *close = hsFindText(brace, "}");
			if (close != 0)
			{
				char *end = hsFindText(close, ";");
				if (end != 0)
				{
					end[0] = '\v';
					hasUbos = true;
					uboCount++;
				}
			}
		}
		type = semi != 0 ? hsFindText(semi, "uniform") : 0;
	}

	if (!hasUbos)
	{
		return false;
	}

	out->init(text, hsTextLength(text), uboCount * 16);
	replaceMarkerProgressive(out, preambleSize, "\v", ": BUFFER[", "];");
	return true;
}

// Rewrites textureSize(sampler, lod) calls to hidden float2 uniforms (VitaGL
// HAVE_GLSL_TEXTURE_SIZE). Each hidden uniform name encodes the sampler name + a hash
// (makeTextureSizeUniformName), so the link-time front end can pair it with the reflected
// sampler uniform without extra serialized metadata. Returns true when at least one call was
// rewritten and swaps the transformed text into *out; *num receives the unique sampler names.
bool handleTexSize(const char *text, uint32_t textLength, uint32_t preambleSize,
	TextBuffer *out, GlslSamplerInfo *info, uint32_t *num)
{
	*num = 0;
	const uint32_t scanOffset = preambleSize <= textLength ? preambleSize : textLength;
	const char *const scanStart = text + scanOffset;
	auto isIdentifierChar = [](char c) -> bool
	{
		return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
			|| (c >= '0' && c <= '9') || c == '_';
	};
	auto isSpace = [](char c) -> bool
	{
		return c == ' ' || c == '\t' || c == '\r' || c == '\n';
	};

	TextBuffer result;
	result.init(text, textLength, 128);
	result.reset();
	result.reserve(textLength + 256u);
	const char *cursor = text;
	const char *searchFrom = scanStart;
	bool any = false;
	for (;;)
	{
		const char *found = hsFindText(searchFrom, "textureSize");
		while (found != 0)
		{
			const bool identBefore = found > text && isIdentifierChar(found[-1]);
			const bool identAfter = isIdentifierChar(found[11]);
			if (!identBefore && !identAfter)
			{
				break;
			}
			found = hsFindText(found + 1, "textureSize");
		}
		if (found == 0)
		{
			break;
		}
		const char *open = found;
		while (*open != '\0' && *open != '(')
		{
			open++;
		}
		if (*open != '(')
		{
			break;
		}
		int depth = 0;
		const char *close = 0;
		for (const char *p = open; *p != '\0'; p++)
		{
			if (*p == '(')
			{
				depth++;
			}
			else if (*p == ')')
			{
				depth--;
				if (depth == 0)
				{
					close = p;
					break;
				}
			}
		}
		if (close == 0)
		{
			break;
		}
		// First argument (the sampler expression) up to the first top-level comma.
		const char *argStart = open + 1;
		while (argStart < close && isSpace(*argStart))
		{
			argStart++;
		}
		const char *argEnd = close;
		int argDepth = 0;
		bool hasComma = false;
		for (const char *p = argStart; p < close; p++)
		{
			if (*p == '(')
			{
				argDepth++;
			}
			else if (*p == ')')
			{
				argDepth--;
			}
			else if (*p == ',' && argDepth == 0)
			{
				argEnd = p;
				hasComma = true;
				break;
			}
		}
		while (argEnd > argStart && isSpace(*(argEnd - 1)))
		{
			argEnd--;
		}
		if (!hasComma || argEnd <= argStart)
		{
			// Not a two-argument textureSize call: copy verbatim and continue.
			result.append(cursor, (uint32_t)(close + 1 - cursor));
			cursor = close + 1;
			searchFrom = cursor;
			continue;
		}
		char samplerName[kGlslBindingNameLength];
		uint32_t nameLength = (uint32_t)(argEnd - argStart);
		if (nameLength >= sizeof(samplerName))
		{
			nameLength = sizeof(samplerName) - 1;
		}
		memcpy(samplerName, argStart, nameLength);
		samplerName[nameLength] = '\0';

		uint32_t index = *num;
		for (uint32_t i = 0; i < *num; i++)
		{
			if (!strcmp(info[i].m_name, samplerName))
			{
				index = i;
				break;
			}
		}
		if (index == *num)
		{
			if (*num >= kGlslMaxTextureUnits)
			{
				// Out of hidden-uniform slots: leave this call untouched (compiler error).
				result.append(cursor, (uint32_t)(close + 1 - cursor));
				cursor = close + 1;
				searchFrom = cursor;
				continue;
			}
			strncpy(info[*num].m_name, samplerName, kGlslBindingNameLength - 1);
			info[*num].m_name[kGlslBindingNameLength - 1] = '\0';
			(*num)++;
		}
		char uniformName[64];
		makeTextureSizeUniformName(info[index].m_name, uniformName, sizeof(uniformName));
		result.append(cursor, (uint32_t)(found - cursor));
		result.append(uniformName, hsTextLength(uniformName));
		cursor = close + 1;
		searchFrom = cursor;
		any = true;
	}
	if (!any)
	{
		return false;
	}
	result.append(cursor, (uint32_t)(text + textLength - cursor));
	out->swap(result);
	return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

GlslTranslator::GlslTranslator() :
	m_errorLine(0),
	m_customBindingCount(0),
	m_fixedAttributeCount(0),
	m_sizedSamplerCount(0),
	m_currentRefIndex(0),
	m_isFirstShader(true),
	m_precisionLow(false),
	m_semanticMode(kGlslModeShaderPair)
{
}

GlslTranslator::~GlslTranslator()
{
}

void GlslTranslator::reset()
{
	m_error.clear();
	m_errorLine = 0;
	m_options = GlslTranslateOptions();
	m_bindings.clear();
	m_customBindingCount = 0;
	m_fixedAttributeCount = 0;
	m_sizedSamplerCount = 0;
	for (uint32_t i = 0; i < kGlslMaxCustomBindings; i++)
	{
		m_customBindings[i] = GlslSemanticBinding();
	}
	m_currentRefIndex = 0;
	m_isFirstShader = true;
	m_precisionLow = false;
	m_semanticMode = kGlslModeShaderPair;
}

bool GlslTranslator::fail(const char *message)
{
	if (m_error.empty())
	{
		m_error = message;
	}
	return false;
}

// ---------------------------------------------------------------------------
// Semantic binding helpers (VitaGL glsl_bindings_map / custom bindings globals)
// ---------------------------------------------------------------------------

int32_t GlslTranslator::findExistingTexcoordBinding(const String &name) const
{
	for (uint32_t j = 0; j < kGlslMaxTexcoordBindings; j++)
	{
		if (m_bindings.m_texcoordUsed[j] != 0 && name == m_bindings.m_texcoordNames[j])
		{
			return (int32_t)j;
		}
	}
	return -1;
}

int32_t GlslTranslator::findExistingColorBinding(const String &name) const
{
	for (uint32_t j = 0; j < kGlslMaxColorBindings; j++)
	{
		if (m_bindings.m_colorUsed[j] != 0 && name == m_bindings.m_colorNames[j])
		{
			return (int32_t)j;
		}
	}
	return -1;
}

int32_t GlslTranslator::reserveTexcoordBinding(const String &name)
{
	for (uint32_t j = 0; j < kGlslMaxTexcoordBindings; j++)
	{
		if (m_bindings.m_texcoordUsed[j] == 0)
		{
			m_bindings.m_texcoordUsed[j] = 1;
			assignTexcoordName(j, name);
			return (int32_t)j;
		}
	}
	return -1;
}

int32_t GlslTranslator::reserveColorBinding(const String &name)
{
	for (uint32_t j = 0; j < kGlslMaxColorBindings; j++)
	{
		if (m_bindings.m_colorUsed[j] == 0)
		{
			m_bindings.m_colorUsed[j] = 1;
			assignColorName(j, name);
			return (int32_t)j;
		}
	}
	return -1;
}

void GlslTranslator::assignTexcoordName(uint32_t index, const String &name)
{
	if (index >= kGlslMaxTexcoordBindings)
	{
		return;
	}
	const uint32_t length = name.size() < (kGlslBindingNameLength - 1)
		? name.size() : (kGlslBindingNameLength - 1);
	memcpy(m_bindings.m_texcoordNames[index], name.c_str(), length);
	m_bindings.m_texcoordNames[index][length] = '\0';
}

void GlslTranslator::assignColorName(uint32_t index, const String &name)
{
	if (index >= kGlslMaxColorBindings)
	{
		return;
	}
	const uint32_t length = name.size() < (kGlslBindingNameLength - 1)
		? name.size() : (kGlslBindingNameLength - 1);
	memcpy(m_bindings.m_colorNames[index], name.c_str(), length);
	m_bindings.m_colorNames[index][length] = '\0';
}

void GlslTranslator::addCustomBinding(const String &name, int32_t index, uint32_t type)
{
	if (m_customBindingCount >= kGlslMaxCustomBindings)
	{
		return;
	}
	GlslSemanticBinding &binding = m_customBindings[m_customBindingCount];
	const uint32_t length = name.size() < (kGlslBindingNameLength - 1)
		? name.size() : (kGlslBindingNameLength - 1);
	memcpy(binding.m_name, name.c_str(), length);
	binding.m_name[length] = '\0';
	binding.m_index = index;
	binding.m_type = type;
	binding.m_refIndex = m_currentRefIndex;
	m_customBindingCount++;
}

int32_t GlslTranslator::findCustomBinding(const String &name) const
{
	for (uint32_t i = 0; i < m_customBindingCount; i++)
	{
		if (name == m_customBindings[i].m_name)
		{
			return (int32_t)i;
		}
	}
	return -1;
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

bool GlslTranslator::translate(const GlslShaderUnitInput *units, uint32_t unitCount,
	const GlslTranslateOptions &options, GlslTranslatedUnit *outUnits)
{
	reset();
	if (units == 0 || outUnits == 0 || unitCount == 0 || unitCount > 2)
	{
		return fail("Invalid GLSL translation request");
	}

	m_options = options;
	m_semanticMode = options.m_semanticMode;
	if (m_semanticMode == kGlslModePostponed)
	{
		// VitaGL switches to pair mode for the translation itself when postponed
		// semantic binding resolution is selected.
		m_semanticMode = kGlslModeShaderPair;
	}
	if (m_semanticMode != kGlslModeShaderPair && m_semanticMode != kGlslModeGlobal)
	{
		return fail("Invalid semantic binding resolution mode supplied");
	}
	m_precisionLow = options.m_lowPrecision != 0;

	m_customBindingCount = 0;
	const uint32_t customCount = options.m_customBindingCount < kGlslMaxCustomBindings
		? options.m_customBindingCount : kGlslMaxCustomBindings;
	for (uint32_t i = 0; i < customCount; i++)
	{
		if (options.m_customBindings == 0)
		{
			break;
		}
		addCustomBinding(String(options.m_customBindings[i].m_name),
			options.m_customBindings[i].m_index, options.m_customBindings[i].m_type);
	}

	m_currentRefIndex = 0;

	if (unitCount == 2)
	{
		int32_t vertexIndex = -1;
		int32_t fragmentIndex = -1;
		for (uint32_t i = 0; i < 2; i++)
		{
			if (units[i].m_stage == kGlslStageVertex)
			{
				vertexIndex = (int32_t)i;
			}
			else if (units[i].m_stage == kGlslStageFragment)
			{
				fragmentIndex = (int32_t)i;
			}
		}
		if (vertexIndex < 0 || fragmentIndex < 0)
		{
			return fail("Shader pair translation needs one vertex and one fragment"
				" shader");
		}

		m_isFirstShader = true;
		m_bindings.clear();
		if (!translateUnit(units[vertexIndex], &outUnits[vertexIndex]))
		{
			return false;
		}
		if (!translateUnit(units[fragmentIndex], &outUnits[fragmentIndex]))
		{
			return false;
		}
		return true;
	}

	// Standalone shader: translate with a fresh session so the result does not depend
	// on a previous unrelated translation.
	m_isFirstShader = true;
	m_bindings.clear();
	return translateUnit(units[0], &outUnits[0]);
}

// ---------------------------------------------------------------------------
// Preamble construction and per-unit translation
// ---------------------------------------------------------------------------

bool GlslTranslator::prependPreamble(const char *preprocessed, uint32_t preprocessedLength,
	bool isVertex, uint32_t *outPreambleLength, TextBuffer *work)
{
	String preamble;
	const String source(preprocessed, preprocessedLength);
	const char *text = source.c_str();

	const bool hasPointSize = hsFindText(text, "gl_PointSize") != 0;
	const bool hasInstanceId = hsFindText(text, "gl_InstanceID") != 0;
	const bool hasVertexId = hsFindText(text, "gl_VertexID") != 0;
	const bool hasFrontColor = hsFindText(text, "gl_FrontColor") != 0;
	const bool hasPointCoord = hsFindText(text, "gl_PointCoord") != 0;
	const bool hasFrontFacing = hsFindText(text, "gl_FrontFacing") != 0;
	const bool hasFragCoord = hsFindText(text, "gl_FragCoord") != 0;
	const bool hasFragDepth = hsFindText(text, "gl_FragDepth") != 0;
	const bool hasColor = hsFindText(text, "gl_Color") != 0;

	bool hasFfpBind[kFfpBindCount];
	for (uint32_t i = 0; i < kFfpBindCount; i++)
	{
		hasFfpBind[i] = m_options.m_ffpShaderSupport != 0
			&& hsFindText(text, kFfpBindNames[i]) != 0;
	}

	if (isVertex)
	{
		preamble += "#define VGL_IS_VERTEX_SHADER\n";
		if (hasPointSize)
		{
			preamble += "varying out float gl_PointSize : PSIZE;\n";
		}
		if (hasInstanceId)
		{
			preamble += "varying in int gl_InstanceID : INSTANCE;\n";
		}
		if (hasVertexId)
		{
			preamble += "varying in int gl_VertexID : INDEX;\n";
		}
		if (hasFrontColor)
		{
			preamble += "varying out float4 gl_FrontColor : COLOR;\n";
		}
	}
	else
	{
		if (hasFrontFacing)
		{
			preamble += "varying in float vgl_Face : FACE;\n";
		}
		if (hasFragCoord)
		{
			preamble += "varying in float4 vgl_FragCoord : WPOS;\n"
				"uniform float2 vgl_FragCoordFlip;\n"
				"#define gl_FragCoord float4(vgl_FragCoord.x, vgl_FragCoord.y *"
				" vgl_FragCoordFlip.x + vgl_FragCoordFlip.y, vgl_FragCoord.zw)\n";
		}
		if (hasFragDepth)
		{
			preamble += "varying out float gl_FragDepth : DEPTH;\n";
		}
		if (hasPointCoord)
		{
			preamble += "varying in float2 gl_PointCoord : SPRITECOORD;\n";
		}
		if (hasColor)
		{
			preamble += "varying in float4 gl_Color : COLOR;\n";
		}
	}

	preamble += kg_glslHeader;
	if (m_options.m_fixedAttributes != 0)
	{
		// GL_FIXED attribute helpers use the bit_cast psp2cgc extension; the runtime
		// SceShaccCg only accepts it with SceShaccCgExt extension support enabled, so
		// they are emitted only for the optional GL_FIXED path (like VitaGL's extended
		// build) and never for regular GLSL shaders.
		preamble += kg_glslFixedPointHeader;
	}
	if (m_precisionLow)
	{
		preamble += kg_glslPrecisionHeader;
	}
	if (m_options.m_ffpShaderSupport != 0)
	{
		for (uint32_t i = 0; i < kFfpBindCount; i++)
		{
			if (hasFfpBind[i])
			{
				preamble += kFfpBindDefines[i];
			}
		}
		preamble += kg_glslFfpHeader;
	}

	*outPreambleLength = preamble.size();
	work->init(preamble.c_str(), preamble.size(), preprocessedLength + 64);
	work->append(preprocessed, preprocessedLength);
	return true;
}

// ---------------------------------------------------------------------------
// Per-unit translation (VitaGL glsl_translator_process)
// ---------------------------------------------------------------------------

bool GlslTranslator::translateUnit(const GlslShaderUnitInput &unit,
	GlslTranslatedUnit *out)
{
	const bool isVertex = unit.m_stage == kGlslStageVertex;
	if (unit.m_stage != kGlslStageVertex && unit.m_stage != kGlslStageFragment)
	{
		return fail("Invalid shader stage for GLSL translation");
	}
	if (unit.m_source == 0 && unit.m_length != 0)
	{
		return fail("Invalid GLSL source");
	}

	String processed(unit.m_source, unit.m_length);
	prepareSource(&processed);
	const bool hasFrontFacing = hsFindText(processed.c_str(), "gl_FrontFacing") != 0;

	if (m_semanticMode == kGlslModeGlobal)
	{
		m_currentRefIndex++;
	}

	m_fixedAttributeCount = 0;

	TextBuffer work;
	uint32_t preambleLength = 0;
	if (!prependPreamble(processed.c_str(), processed.size(), isVertex,
		&preambleLength, &work))
	{
		return false;
	}
	char *text = work.data() + preambleLength;

	if (m_semanticMode == kGlslModeGlobal)
	{
		translateWithGlobal(text, unit.m_stage, hasFrontFacing);
	}
	else
	{
		translateWithShaderPair(text, unit.m_stage, hasFrontFacing);
	}
	if (!m_error.empty())
	{
		return false;
	}

	// Resolve remaining custom binding markers (VitaGL: "varying with no known
	// binding" placeholders written by the translator as \v / \f).
	resolveBindingMarkers(&work);

	// GL_FIXED attribute unpacking (VitaGL HAVE_FIXED_ATTRIBUTES).
	if (m_options.m_fixedAttributes != 0 && isVertex && m_fixedAttributeCount > 0)
	{
		char *mainStart = hsFindText(work.data(), "void main(");
		char *brace = mainStart != 0 ? hsFindText(mainStart, "{") : 0;
		if (brace != 0)
		{
			const uint32_t insertOffset = (uint32_t)(brace + 1 - work.data());
			TextBuffer injected;
			for (uint32_t i = 0; i < m_fixedAttributeCount; i++)
			{
				char line[256];
				const int length = snprintf(line, sizeof(line), "%s=vglUnpack(%s);",
					m_fixedAttributeNames[i], m_fixedAttributeNames[i]);
				if (length > 0)
				{
					injected.append(line, (uint32_t)length);
				}
			}
			work.replace(insertOffset, 0, injected.data(), injected.size());
		}
	}

	if (!runPostPasses(&work, preambleLength, isVertex, out))
	{
		return false;
	}

	out->m_bindings = m_bindings;
	out->m_sizedSamplerCount = m_sizedSamplerCount;
	for (uint32_t i = 0; i < m_sizedSamplerCount; i++)
	{
		out->m_sizedSamplers[i] = m_sizedSamplers[i];
	}

	// Same pair bookkeeping as the reference: after a pair both shaders have been
	// translated, so the next pair starts from a clean slot map.
	if (m_semanticMode == kGlslModeShaderPair)
	{
		m_isFirstShader = !m_isFirstShader;
		if (m_isFirstShader)
		{
			for (uint32_t i = 0; i < kGlslMaxTexcoordBindings; i++)
			{
				m_bindings.m_texcoordUsed[i] = 0;
			}
			for (uint32_t i = 0; i < kGlslMaxColorBindings; i++)
			{
				m_bindings.m_colorUsed[i] = 0;
			}
		}
	}

	SGXL_UNUSED(isVertex);
	return true;
}

// ---------------------------------------------------------------------------
// VGL_MODE_SHADER_PAIR translation (VitaGL glsl_translate_with_shader_pair)
// ---------------------------------------------------------------------------

void GlslTranslator::translateWithShaderPair(char *text, uint32_t stage,
	bool hasFrontFacing)
{
	char newline[128];
	newline[0] = '\0';
	int32_t idx = -1;

	if (stage == kGlslStageVertex)
	{
		char *str = hsFindText(text, "attribute");
		while (str != 0 && !(str[9] == ' ' || str[9] == '\t'))
		{
			str = hsFindText(str + 9, "attribute");
		}
		char *str2 = hsFindText(text, "varying");
		while (str2 != 0 && !(str2[7] == ' ' || str2[7] == '\t'))
		{
			str2 = hsFindText(str2 + 7, "varying");
		}
		while (str != 0 || str2 != 0)
		{
			char *t;
			if (str == 0)
			{
				t = str2;
			}
			else if (str2 == 0)
			{
				t = str;
			}
			else
			{
				t = (str < str2) ? str : str2;
			}

			if (t == str)
			{
				// Attribute: "vgl in" is turned into "varying in" by the preamble.
				memcpy(t, "vgl in    ", 10);
				if (m_options.m_fixedAttributes != 0)
				{
					char *attributeName = &t[10];
					char *attributeEnd = hsFindText(attributeName, ";");
					if (attributeEnd != 0)
					{
						char *scan = attributeName;
						while (scan < attributeEnd)
						{
							if (*scan == ' ' || *scan == '\t')
							{
								attributeName = scan + 1;
							}
							scan++;
						}
						if (m_fixedAttributeCount < 16)
						{
							uint32_t length = (uint32_t)(attributeEnd - attributeName);
							if (length > 127)
							{
								length = 127;
							}
							memcpy(m_fixedAttributeNames[m_fixedAttributeCount],
								attributeName, length);
							m_fixedAttributeNames[m_fixedAttributeCount][length] = '\0';
							m_fixedAttributeCount++;
						}
					}
				}
				str = hsFindText(t, "attribute");
				while (str != 0 && !(str[9] == ' ' || str[9] == '\t'))
				{
					str = hsFindText(str + 9, "attribute");
				}
			}
			else
			{
				char *end = hsFindText(t, ";");
				if (end == 0)
				{
					fail("Malformed varying declaration");
					return;
				}
				bool nameStarted = false;
				int32_t extraChars = -1;
				char *start = end;
				while ((*start != ' ' && *start != '\t') || !nameStarted)
				{
					if (!nameStarted && *start != ' ' && *start != '\t'
						&& *start != ';')
					{
						nameStarted = true;
					}
					if (!nameStarted)
					{
						end--;
						extraChars++;
					}
					start--;
					if (start < text)
					{
						fail("Malformed varying declaration");
						return;
					}
				}
				end++;
				start++;
				end[0] = '\0';
				idx = -1;

				uint32_t hintType = kGlslTypeTexcoord;
				int32_t customIndex = -1;

				if (!strncmp(start, "gl_ClipDistance[", 16))
				{
					snprintf(newline, sizeof(newline), "POUT(%s,0);", str2 + 8);
					goto ENTRY_HANDLED_SHADER_PAIR_VERTEX;
				}

				customIndex = findCustomBinding(String(start));
				if (customIndex != -1)
				{
					idx = customIndex;
					switch (m_customBindings[idx].m_type)
					{
					case kGlslTypeTexcoord:
					case kGlslTypeTexcoordCentroid:
						if (m_customBindings[idx].m_index != -1)
						{
							assignTexcoordName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_texcoordUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "VOUT(%s,%d);", str2 + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							goto HINT_DETECTION_PAIR_VERTEX;
						}
						break;
					case kGlslTypeColor:
					case kGlslTypeColorCentroid:
						if (m_customBindings[idx].m_index != -1)
						{
							assignColorName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_colorUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "COUT(%s,%d);", str2 + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							hintType = kGlslTypeColor;
							goto HINT_DETECTION_PAIR_VERTEX;
						}
						break;
					case kGlslTypeFog:
					case kGlslTypeFogCentroid:
						snprintf(newline, sizeof(newline), "FOUT(%s,%d);", str2 + 8, 0);
						break;
					case kGlslTypeClip:
						snprintf(newline, sizeof(newline), "POUT(%s,%d);", str2 + 8,
							m_customBindings[idx].m_index);
						break;
					default:
						break;
					}
				}
				else
				{
HINT_DETECTION_PAIR_VERTEX:
					idx = -1;
					if (m_isFirstShader)
					{
						if (hintType == kGlslTypeTexcoord)
						{
							idx = findExistingTexcoordBinding(String(start));
						}
						else if (hintType == kGlslTypeColor)
						{
							idx = findExistingColorBinding(String(start));
						}
						if (idx == -1)
						{
							if (m_customBindingCount > 0)
							{
								if (hintType == kGlslTypeTexcoord)
								{
									snprintf(newline, sizeof(newline), "VOUT(%s,\v);",
										str2 + 8);
								}
								else if (hintType == kGlslTypeColor)
								{
									snprintf(newline, sizeof(newline), "COUT(%s,\f);",
										str2 + 8);
								}
							}
							else
							{
								if (hintType == kGlslTypeTexcoord)
								{
									idx = reserveTexcoordBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxTexcoordBindings - 1;
										SGXL_LOG_WARN("GLSL translation: TEXCOORD overflow");
									}
									snprintf(newline, sizeof(newline), "VOUT(%s,%d);",
										str2 + 8, idx);
								}
								else if (hintType == kGlslTypeColor)
								{
									idx = reserveColorBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxColorBindings - 1;
										SGXL_LOG_WARN("GLSL translation: COLOR overflow");
									}
									snprintf(newline, sizeof(newline), "COUT(%s,%d);",
										str2 + 8, idx);
								}
							}
						}
						else
						{
							if (hintType == kGlslTypeTexcoord)
							{
								snprintf(newline, sizeof(newline), "VOUT(%s,%d);",
									str2 + 8, idx);
							}
							else if (hintType == kGlslTypeColor)
							{
								snprintf(newline, sizeof(newline), "COUT(%s,%d);",
									str2 + 8, idx);
							}
						}
					}
					else
					{
						if (hintType == kGlslTypeTexcoord)
						{
							idx = findExistingTexcoordBinding(String(start));
							if (idx == -1)
							{
								if (m_customBindingCount > 0)
								{
									snprintf(newline, sizeof(newline), "VOUT(%s,\v);",
										str2 + 8);
								}
								else
								{
									idx = reserveTexcoordBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxTexcoordBindings - 1;
										SGXL_LOG_WARN("GLSL translation: TEXCOORD overflow");
									}
									SGXL_LOG_WARN("GLSL translation: unexpected varying,"
										" forcing TEXCOORD binding");
									snprintf(newline, sizeof(newline), "VOUT(%s,%d);",
										str2 + 8, idx);
								}
							}
							else
							{
								snprintf(newline, sizeof(newline), "VOUT(%s,%d);",
									str2 + 8, idx);
							}
						}
						else if (hintType == kGlslTypeColor)
						{
							idx = findExistingColorBinding(String(start));
							if (idx == -1)
							{
								if (m_customBindingCount > 0)
								{
									snprintf(newline, sizeof(newline), "COUT(%s,\f);",
										str2 + 8);
								}
								else
								{
									idx = reserveColorBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxColorBindings - 1;
										SGXL_LOG_WARN("GLSL translation: COLOR overflow");
									}
									SGXL_LOG_WARN("GLSL translation: unexpected varying,"
										" forcing COLOR binding");
									snprintf(newline, sizeof(newline), "COUT(%s,%d);",
										str2 + 8, idx);
								}
							}
							else
							{
								snprintf(newline, sizeof(newline), "COUT(%s,%d);",
									str2 + 8, idx);
							}
						}
					}
				}
ENTRY_HANDLED_SHADER_PAIR_VERTEX:
				{
					const uint32_t newlineLength = hsTextLength(newline);
					memcpy(str2, newline, newlineLength);
					if (extraChars > 0)
					{
						memset(str2 + newlineLength, ' ', (size_t)extraChars);
					}
				}
				str2 = hsFindText(t, "varying");
				while (str2 != 0 && !(str2[7] == ' ' || str2[7] == '\t'))
				{
					str2 = hsFindText(str2 + 7, "varying");
				}
			}
		}
	}
	else
	{
		// gl_FrontFacing -> vgl_Face comparison.
		if (hasFrontFacing)
		{
			char *face = hsFindText(text, "gl_FrontFacing");
			while (face != 0)
			{
				memcpy(face, "(vgl_Face > 0)", 14);
				face = hsFindText(face, "gl_FrontFacing");
			}
		}

		char *str = hsFindText(text, "varying");
		while (str != 0 && !(str[7] == ' ' || str[7] == '\t'))
		{
			str = hsFindText(str + 1, "varying");
		}
		char *str2 = hsFindTextIgnoreCase(text, "texture");
		while (str2 != 0)
		{
			char *str2End = str2 + 7;
			if (*(str2 - 1) == ' ' || *(str2 - 1) == '\t' || *(str2 - 1) == '(')
			{
				while (*str2End == ' ' || *str2End == '\t')
				{
					str2End++;
				}
				if (*str2End == ',' || *str2End == ';')
				{
					break;
				}
			}
			str2 = hsFindTextIgnoreCase(str2End, "texture");
		}

		while (str != 0 || str2 != 0)
		{
			char *t;
			if (str == 0)
			{
				t = str2;
			}
			else if (str2 == 0)
			{
				t = str;
			}
			else
			{
				t = (str < str2) ? str : str2;
			}

			if (t == str)
			{
				bool isCentroid = false;
				char *back = str - 1;
				while (back > text && (*back == ' ' || *back == '\t' || *back == '\n'
					|| *back == '\r'))
				{
					back--;
				}
				back -= 7;
				if (back >= text && !strncmp(back, "centroid", 8))
				{
					for (int32_t i = 0; i < 8; i++)
					{
						back[i] = ' ';
					}
					isCentroid = true;
				}

				char *end = hsFindText(str, ";");
				if (end == 0)
				{
					fail("Malformed varying declaration");
					return;
				}
				bool nameStarted = false;
				int32_t extraChars = -1;
				char *start = end;
				while ((*start != ' ' && *start != '\t') || !nameStarted)
				{
					if (!nameStarted && *start != ' ' && *start != '\t'
						&& *start != ';')
					{
						nameStarted = true;
					}
					if (!nameStarted)
					{
						end--;
						extraChars++;
					}
					start--;
					if (start < text)
					{
						fail("Malformed varying declaration");
						return;
					}
				}
				end++;
				start++;
				end[0] = '\0';
				idx = -1;

				uint32_t hintType = isCentroid ? kGlslTypeTexcoordCentroid
					: kGlslTypeTexcoord;
				const int32_t customIndex = findCustomBinding(String(start));
				if (customIndex != -1)
				{
					idx = customIndex;
					switch (m_customBindings[idx].m_type)
					{
					case kGlslTypeTexcoord:
						if (m_customBindings[idx].m_index != -1)
						{
							assignTexcoordName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_texcoordUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "VIN(%s, %d);", str + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							goto HINT_DETECTION_PAIR_FRAGMENT;
						}
						break;
					case kGlslTypeTexcoordCentroid:
						if (m_customBindings[idx].m_index != -1)
						{
							assignTexcoordName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_texcoordUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "BIN(%s, %d);", str + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							hintType = kGlslTypeTexcoordCentroid;
							goto HINT_DETECTION_PAIR_FRAGMENT;
						}
						break;
					case kGlslTypeColor:
						if (m_customBindings[idx].m_index != -1)
						{
							assignColorName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_colorUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "CIN(%s, %d);", str + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							hintType = kGlslTypeColor;
							goto HINT_DETECTION_PAIR_FRAGMENT;
						}
						break;
					case kGlslTypeColorCentroid:
						if (m_customBindings[idx].m_index != -1)
						{
							assignColorName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_colorUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "JIN(%s, %d);", str + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							hintType = kGlslTypeColorCentroid;
							goto HINT_DETECTION_PAIR_FRAGMENT;
						}
						break;
					case kGlslTypeFog:
						snprintf(newline, sizeof(newline), "FIN(%s, %d);", str + 8, 0);
						break;
					case kGlslTypeFogCentroid:
						snprintf(newline, sizeof(newline), "ZIN(%s, %d);", str + 8, 0);
						break;
					case kGlslTypeClip:
						SGXL_LOG_WARN("GLSL translation: unexpected CLIP varying in"
							" fragment shader");
						break;
					default:
						break;
					}
				}
				else
				{
HINT_DETECTION_PAIR_FRAGMENT:
					idx = -1;
					if (m_isFirstShader)
					{
						if (hintType == kGlslTypeTexcoord
							|| hintType == kGlslTypeTexcoordCentroid)
						{
							idx = findExistingTexcoordBinding(String(start));
						}
						else
						{
							idx = findExistingColorBinding(String(start));
						}
						if (idx == -1)
						{
							if (m_customBindingCount > 0)
							{
								switch (hintType)
								{
								case kGlslTypeTexcoord:
									snprintf(newline, sizeof(newline), "VIN(%s, \v);",
										str + 8);
									break;
								case kGlslTypeTexcoordCentroid:
									snprintf(newline, sizeof(newline), "BIN(%s, \v);",
										str + 8);
									break;
								case kGlslTypeColor:
									snprintf(newline, sizeof(newline), "CIN(%s, \f);",
										str + 8);
									break;
								case kGlslTypeColorCentroid:
									snprintf(newline, sizeof(newline), "JIN(%s, \f);",
										str + 8);
									break;
								default:
									break;
								}
							}
							else
							{
								if (hintType == kGlslTypeTexcoord
									|| hintType == kGlslTypeTexcoordCentroid)
								{
									idx = reserveTexcoordBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxTexcoordBindings - 1;
										SGXL_LOG_WARN("GLSL translation: TEXCOORD overflow");
									}
									if (hintType == kGlslTypeTexcoord)
									{
										snprintf(newline, sizeof(newline), "VIN(%s, %d);",
											str + 8, idx);
									}
									else
									{
										snprintf(newline, sizeof(newline), "BIN(%s, %d);",
											str + 8, idx);
									}
								}
								else if (hintType == kGlslTypeColor
									|| hintType == kGlslTypeColorCentroid)
								{
									idx = reserveColorBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxColorBindings - 1;
										SGXL_LOG_WARN("GLSL translation: COLOR overflow");
									}
									if (hintType == kGlslTypeColor)
									{
										snprintf(newline, sizeof(newline), "CIN(%s, %d);",
											str + 8, idx);
									}
									else
									{
										snprintf(newline, sizeof(newline), "JIN(%s, %d);",
											str + 8, idx);
									}
								}
							}
						}
						else
						{
							switch (hintType)
							{
							case kGlslTypeTexcoord:
								snprintf(newline, sizeof(newline), "VIN(%s, %d);",
									str + 8, idx);
								break;
							case kGlslTypeTexcoordCentroid:
								snprintf(newline, sizeof(newline), "BIN(%s, %d);",
									str + 8, idx);
								break;
							case kGlslTypeColor:
								snprintf(newline, sizeof(newline), "CIN(%s, %d);",
									str + 8, idx);
								break;
							case kGlslTypeColorCentroid:
								snprintf(newline, sizeof(newline), "JIN(%s, %d);",
									str + 8, idx);
								break;
							default:
								break;
							}
						}
					}
					else
					{
						if (hintType == kGlslTypeTexcoord)
						{
							idx = findExistingTexcoordBinding(String(start));
							if (idx == -1)
							{
								if (m_customBindingCount > 0)
								{
									snprintf(newline, sizeof(newline), "VIN(%s, \v);",
										str + 8);
								}
								else
								{
									idx = reserveTexcoordBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxTexcoordBindings - 1;
										SGXL_LOG_WARN("GLSL translation: TEXCOORD overflow");
									}
									SGXL_LOG_WARN("GLSL translation: unexpected varying,"
										" forcing TEXCOORD binding");
									snprintf(newline, sizeof(newline), "VIN(%s, %d);",
										str + 8, idx);
								}
							}
							else
							{
								snprintf(newline, sizeof(newline), "VIN(%s, %d);", str + 8,
									idx);
							}
						}
						else if (hintType == kGlslTypeTexcoordCentroid)
						{
							idx = findExistingTexcoordBinding(String(start));
							if (idx == -1)
							{
								if (m_customBindingCount > 0)
								{
									snprintf(newline, sizeof(newline), "BIN(%s, \v);",
										str + 8);
								}
								else
								{
									idx = reserveTexcoordBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxTexcoordBindings - 1;
										SGXL_LOG_WARN("GLSL translation: TEXCOORD overflow");
									}
									SGXL_LOG_WARN("GLSL translation: unexpected varying,"
										" forcing TEXCOORD_CENTROID binding");
									snprintf(newline, sizeof(newline), "BIN(%s, %d);",
										str + 8, idx);
								}
							}
							else
							{
								snprintf(newline, sizeof(newline), "BIN(%s, %d);", str + 8,
									idx);
							}
						}
						else if (hintType == kGlslTypeColor)
						{
							idx = findExistingColorBinding(String(start));
							if (idx == -1)
							{
								if (m_customBindingCount > 0)
								{
									snprintf(newline, sizeof(newline), "CIN(%s, \f);",
										str + 8);
								}
								else
								{
									idx = reserveColorBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxColorBindings - 1;
										SGXL_LOG_WARN("GLSL translation: COLOR overflow");
									}
									SGXL_LOG_WARN("GLSL translation: unexpected varying,"
										" forcing COLOR binding");
									snprintf(newline, sizeof(newline), "CIN(%s, %d);",
										str + 8, idx);
								}
							}
							else
							{
								snprintf(newline, sizeof(newline), "CIN(%s, %d);", str + 8,
									idx);
							}
						}
						else if (hintType == kGlslTypeColorCentroid)
						{
							idx = findExistingColorBinding(String(start));
							if (idx == -1)
							{
								if (m_customBindingCount > 0)
								{
									snprintf(newline, sizeof(newline), "JIN(%s, \f);",
										str + 8);
								}
								else
								{
									idx = reserveColorBinding(String(start));
									if (idx == -1)
									{
										idx = (int32_t)kGlslMaxColorBindings - 1;
										SGXL_LOG_WARN("GLSL translation: COLOR overflow");
									}
									SGXL_LOG_WARN("GLSL translation: unexpected varying,"
										" forcing COLOR_CENTROID binding");
									snprintf(newline, sizeof(newline), "JIN(%s, %d);",
										str + 8, idx);
								}
							}
							else
							{
								snprintf(newline, sizeof(newline), "JIN(%s, %d);", str + 8,
									idx);
							}
						}
					}
				}

				{
					const uint32_t newlineLength = hsTextLength(newline);
					memcpy(str, newline, newlineLength);
					if (extraChars > 0)
					{
						memset(str + newlineLength, ' ', (size_t)extraChars);
					}
				}
				str = hsFindText(str, "varying");
				while (str != 0 && !(str[7] == ' ' || str[7] == '\t'))
				{
					str = hsFindText(str + 7, "varying");
				}
			}
			else
			{
				// Sampler uniform called "texture": rename so it cannot collide.
				if (t[0] == 't')
				{
					memcpy(t, "vgl_tex", 7);
				}
				else
				{
					memcpy(t, "Vgl_tex", 7);
				}
				str2 = hsFindTextIgnoreCase(t, "texture");
				while (str2 != 0)
				{
					char *str2End = str2 + 7;
					if (*(str2 - 1) == ' ' || *(str2 - 1) == '\t'
						|| *(str2 - 1) == '(')
					{
						while (*str2End == ' ' || *str2End == '\t')
						{
							str2End++;
						}
						if (*str2End == ',' || *str2End == ';')
						{
							break;
						}
					}
					str2 = hsFindTextIgnoreCase(str2End, "texture");
				}
			}
		}
	}
}

// ---------------------------------------------------------------------------
// VGL_MODE_GLOBAL translation (VitaGL glsl_translate_with_global)
// ---------------------------------------------------------------------------

void GlslTranslator::translateWithGlobal(char *text, uint32_t stage, bool hasFrontFacing)
{
	char newline[128];
	newline[0] = '\0';
	int32_t idx = -1;

	if (stage == kGlslStageVertex)
	{
		char *str = hsFindText(text, "attribute");
		while (str != 0 && !(str[9] == ' ' || str[9] == '\t'))
		{
			str = hsFindText(str + 9, "attribute");
		}
		char *str2 = hsFindText(text, "varying");
		while (str2 != 0 && !(str2[7] == ' ' || str2[7] == '\t'))
		{
			str2 = hsFindText(str2 + 7, "varying");
		}
		while (str != 0 || str2 != 0)
		{
			char *t;
			if (str == 0)
			{
				t = str2;
			}
			else if (str2 == 0)
			{
				t = str;
			}
			else
			{
				t = (str < str2) ? str : str2;
			}

			if (t == str)
			{
				memcpy(t, "vgl in    ", 10);
				if (m_options.m_fixedAttributes != 0)
				{
					char *attributeName = &t[10];
					char *attributeEnd = hsFindText(attributeName, ";");
					if (attributeEnd != 0)
					{
						char *scan = attributeName;
						while (scan < attributeEnd)
						{
							if (*scan == ' ' || *scan == '\t')
							{
								attributeName = scan + 1;
							}
							scan++;
						}
						if (m_fixedAttributeCount < 16)
						{
							uint32_t length = (uint32_t)(attributeEnd - attributeName);
							if (length > 127)
							{
								length = 127;
							}
							memcpy(m_fixedAttributeNames[m_fixedAttributeCount],
								attributeName, length);
							m_fixedAttributeNames[m_fixedAttributeCount][length] = '\0';
							m_fixedAttributeCount++;
						}
					}
				}
				str = hsFindText(t, "attribute");
				while (str != 0 && !(str[9] == ' ' || str[9] == '\t'))
				{
					str = hsFindText(str + 9, "attribute");
				}
			}
			else
			{
				char *end = hsFindText(t, ";");
				if (end == 0)
				{
					fail("Malformed varying declaration");
					return;
				}
				bool nameStarted = false;
				int32_t extraChars = -1;
				char *start = end;
				while ((*start != ' ' && *start != '\t') || !nameStarted)
				{
					if (!nameStarted && *start != ' ' && *start != '\t'
						&& *start != ';')
					{
						nameStarted = true;
					}
					if (!nameStarted)
					{
						end--;
						extraChars++;
					}
					start--;
					if (start < text)
					{
						fail("Malformed varying declaration");
						return;
					}
				}
				end++;
				start++;
				end[0] = '\0';
				idx = -1;
				if (!strncmp(start, "gl_ClipDistance[", 16))
				{
					snprintf(newline, sizeof(newline), "POUT(%s,0);", str2 + 8);
					goto ENTRY_HANDLED_GLOBAL_VERTEX;
				}

				for (uint32_t i = 0; i < m_customBindingCount; i++)
				{
					if (String(start) == m_customBindings[i].m_name)
					{
						m_customBindings[i].m_refIndex = m_currentRefIndex;
						idx = (int32_t)i;
					}
				}

				if (idx != -1)
				{
					switch (m_customBindings[idx].m_type)
					{
					case kGlslTypeTexcoord:
					case kGlslTypeTexcoordCentroid:
						if (m_customBindings[idx].m_index != -1)
						{
							assignTexcoordName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_texcoordUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "VOUT(%s,%d);", str2 + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							snprintf(newline, sizeof(newline), "VOUT(%s,\v);", str2 + 8);
						}
						break;
					case kGlslTypeColor:
					case kGlslTypeColorCentroid:
						if (m_customBindings[idx].m_index != -1)
						{
							assignColorName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_colorUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "COUT(%s,%d);", str2 + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							snprintf(newline, sizeof(newline), "COUT(%s,\f);", str2 + 8);
						}
						break;
					case kGlslTypeFog:
					case kGlslTypeFogCentroid:
						snprintf(newline, sizeof(newline), "FOUT(%s,%d);", str2 + 8, 0);
						break;
					case kGlslTypeClip:
						snprintf(newline, sizeof(newline), "POUT(%s,%d);", str2 + 8,
							m_customBindings[idx].m_index);
						break;
					default:
						break;
					}
				}
				else
				{
					snprintf(newline, sizeof(newline), "VOUT(%s,\v);", str2 + 8);
				}
ENTRY_HANDLED_GLOBAL_VERTEX:
				{
					const uint32_t newlineLength = hsTextLength(newline);
					memcpy(str2, newline, newlineLength);
					if (extraChars > 0)
					{
						memset(str2 + newlineLength, ' ', (size_t)extraChars);
					}
				}
				str2 = hsFindText(t, "varying");
				while (str2 != 0 && !(str2[7] == ' ' || str2[7] == '\t'))
				{
					str2 = hsFindText(str2 + 7, "varying");
				}
			}
		}
	}
	else
	{
		if (hasFrontFacing)
		{
			char *face = hsFindText(text, "gl_FrontFacing");
			while (face != 0)
			{
				memcpy(face, "(vgl_Face > 0)", 14);
				face = hsFindText(face, "gl_FrontFacing");
			}
		}

		char *str = hsFindText(text, "varying");
		while (str != 0 && !(str[7] == ' ' || str[7] == '\t'))
		{
			str = hsFindText(str + 1, "varying");
		}
		char *str2 = hsFindTextIgnoreCase(text, "texture");
		while (str2 != 0)
		{
			char *str2End = str2 + 7;
			if (*(str2 - 1) == ' ' || *(str2 - 1) == '\t' || *(str2 - 1) == '(')
			{
				while (*str2End == ' ' || *str2End == '\t')
				{
					str2End++;
				}
				if (*str2End == ',' || *str2End == ';')
				{
					break;
				}
			}
			str2 = hsFindTextIgnoreCase(str2End, "texture");
		}

		while (str != 0 || str2 != 0)
		{
			char *t;
			if (str == 0)
			{
				t = str2;
			}
			else if (str2 == 0)
			{
				t = str;
			}
			else
			{
				t = (str < str2) ? str : str2;
			}

			if (t == str)
			{
				bool isCentroid = false;
				char *back = str - 1;
				while (back > text && (*back == ' ' || *back == '\t' || *back == '\n'
					|| *back == '\r'))
				{
					back--;
				}
				back -= 7;
				if (back >= text && !strncmp(back, "centroid", 8))
				{
					for (int32_t i = 0; i < 8; i++)
					{
						back[i] = ' ';
					}
					isCentroid = true;
				}

				char *end = hsFindText(str, ";");
				if (end == 0)
				{
					fail("Malformed varying declaration");
					return;
				}
				bool nameStarted = false;
				int32_t extraChars = -1;
				char *start = end;
				while ((*start != ' ' && *start != '\t') || !nameStarted)
				{
					if (!nameStarted && *start != ' ' && *start != '\t'
						&& *start != ';')
					{
						nameStarted = true;
					}
					if (!nameStarted)
					{
						end--;
						extraChars++;
					}
					start--;
					if (start < text)
					{
						fail("Malformed varying declaration");
						return;
					}
				}
				end++;
				start++;
				end[0] = '\0';
				idx = -1;

				for (uint32_t i = 0; i < m_customBindingCount; i++)
				{
					if (String(start) == m_customBindings[i].m_name)
					{
						m_customBindings[i].m_refIndex = m_currentRefIndex;
						idx = (int32_t)i;
					}
				}

				if (idx != -1)
				{
					switch (m_customBindings[idx].m_type)
					{
					case kGlslTypeTexcoord:
						if (m_customBindings[idx].m_index != -1)
						{
							assignTexcoordName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_texcoordUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "VIN(%s, %d);", str + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							snprintf(newline, sizeof(newline), "VIN(%s, \v);", str + 8);
						}
						break;
					case kGlslTypeTexcoordCentroid:
						if (m_customBindings[idx].m_index != -1)
						{
							assignTexcoordName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_texcoordUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "BIN(%s, %d);", str + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							snprintf(newline, sizeof(newline), "BIN(%s, \v);", str + 8);
						}
						break;
					case kGlslTypeColor:
						if (m_customBindings[idx].m_index != -1)
						{
							assignColorName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_colorUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "CIN(%s, %d);", str + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							snprintf(newline, sizeof(newline), "CIN(%s, \f);", str + 8);
						}
						break;
					case kGlslTypeColorCentroid:
						if (m_customBindings[idx].m_index != -1)
						{
							assignColorName((uint32_t)m_customBindings[idx].m_index,
								String(start));
							m_bindings.m_colorUsed[m_customBindings[idx].m_index] = 1;
							snprintf(newline, sizeof(newline), "JIN(%s, %d);", str + 8,
								m_customBindings[idx].m_index);
						}
						else
						{
							snprintf(newline, sizeof(newline), "JIN(%s, \f);", str + 8);
						}
						break;
					case kGlslTypeFog:
						snprintf(newline, sizeof(newline), "FIN(%s, %d);", str + 8,
							m_customBindings[idx].m_index);
						break;
					case kGlslTypeFogCentroid:
						snprintf(newline, sizeof(newline), "ZIN(%s, %d);", str + 8,
							m_customBindings[idx].m_index);
						break;
					case kGlslTypeClip:
						SGXL_LOG_WARN("GLSL translation: unexpected CLIP varying in"
							" fragment shader");
						break;
					default:
						break;
					}
				}
				else
				{
					if (isCentroid)
					{
						snprintf(newline, sizeof(newline), "BIN(%s, \v);", str + 8);
					}
					else
					{
						snprintf(newline, sizeof(newline), "VIN(%s, \v);", str + 8);
					}
				}

				{
					const uint32_t newlineLength = hsTextLength(newline);
					memcpy(str, newline, newlineLength);
					if (extraChars > 0)
					{
						memset(str + newlineLength, ' ', (size_t)extraChars);
					}
				}
				str = hsFindText(str, "varying");
				while (str != 0 && !(str[7] == ' ' || str[7] == '\t'))
				{
					str = hsFindText(str + 7, "varying");
				}
			}
			else
			{
				if (t[0] == 't')
				{
					memcpy(t, "vgl_tex", 7);
				}
				else
				{
					memcpy(t, "Vgl_tex", 7);
				}
				str2 = hsFindTextIgnoreCase(t, "texture");
				while (str2 != 0)
				{
					char *str2End = str2 + 7;
					if (*(str2 - 1) == ' ' || *(str2 - 1) == '\t'
						|| *(str2 - 1) == '(')
					{
						while (*str2End == ' ' || *str2End == '\t')
						{
							str2End++;
						}
						if (*str2End == ',' || *str2End == ';')
						{
							break;
						}
					}
					str2 = hsFindTextIgnoreCase(str2End, "texture");
				}
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Custom binding marker resolution (VitaGL glsl_translator_process tail)
// ---------------------------------------------------------------------------

void GlslTranslator::resolveBindingMarkers(TextBuffer *source)
{
	if (m_customBindingCount == 0 && m_semanticMode != kGlslModeGlobal)
	{
		return;
	}

	char *text = source->data();

	// Texture coordinate markers (\v).
	char *str = hsFindText(text, "\v");
	while (str != 0)
	{
		char *start = str;
		while (*start != ',' && start > text)
		{
			start--;
		}
		if (*start != ',')
		{
			break;
		}
		char *end = start;
		while (*start != ' ' && *start != '\t' && start > text)
		{
			start--;
		}
		if (*start == ' ' || *start == '\t')
		{
			start++;
		}
		int32_t idx = -1;
		*end = '\0';
		if (m_semanticMode == kGlslModeGlobal)
		{
			for (int32_t j = 0; j < (int32_t)kGlslMaxTexcoordBindings; j++)
			{
				idx = j;
				for (uint32_t i = 0; i < m_customBindingCount; i++)
				{
					const uint32_t type = m_customBindings[i].m_type;
					if ((type == kGlslTypeTexcoord
						|| type == kGlslTypeTexcoordCentroid)
						&& m_customBindings[i].m_index == j
						&& m_customBindings[i].m_refIndex == m_currentRefIndex)
					{
						idx = -1;
						break;
					}
				}
				if (idx != -1)
				{
					break;
				}
			}
			if (idx != -1)
			{
				uint32_t bindingType = kGlslTypeTexcoord;
				for (uint32_t i = 0; i < m_customBindingCount; i++)
				{
					if (String(start) == m_customBindings[i].m_name
						&& m_customBindings[i].m_type == kGlslTypeTexcoordCentroid)
					{
						bindingType = kGlslTypeTexcoordCentroid;
						break;
					}
				}
				addCustomBinding(String(start), idx, bindingType);
			}
		}
		else
		{
			idx = reserveTexcoordBinding(String(start));
		}
		*end = ',';
		if (idx == -1)
		{
			idx = (int32_t)kGlslMaxTexcoordBindings - 1;
			SGXL_LOG_WARN("GLSL translation: TEXCOORD overflow");
		}
		*str = (char)('0' + (char)idx);
		str = hsFindText(str, "\v");
	}

	// Color markers (\f).
	str = hsFindText(text, "\f");
	while (str != 0)
	{
		char *start = str;
		while (*start != ',' && start > text)
		{
			start--;
		}
		if (*start != ',')
		{
			break;
		}
		char *end = start;
		while (*start != ' ' && *start != '\t' && start > text)
		{
			start--;
		}
		if (*start == ' ' || *start == '\t')
		{
			start++;
		}
		int32_t idx = -1;
		*end = '\0';
		if (m_semanticMode == kGlslModeGlobal)
		{
			for (int32_t j = 0; j < (int32_t)kGlslMaxColorBindings; j++)
			{
				idx = j;
				for (uint32_t i = 0; i < m_customBindingCount; i++)
				{
					const uint32_t type = m_customBindings[i].m_type;
					if ((type == kGlslTypeColor || type == kGlslTypeColorCentroid)
						&& m_customBindings[i].m_index == j
						&& m_customBindings[i].m_refIndex == m_currentRefIndex)
					{
						idx = -1;
						break;
					}
				}
				if (idx != -1)
				{
					break;
				}
			}
			if (idx != -1)
			{
				uint32_t bindingType = kGlslTypeColor;
				for (uint32_t i = 0; i < m_customBindingCount; i++)
				{
					if (String(start) == m_customBindings[i].m_name
						&& m_customBindings[i].m_type == kGlslTypeColorCentroid)
					{
						bindingType = kGlslTypeColorCentroid;
						break;
					}
				}
				addCustomBinding(String(start), idx, bindingType);
			}
		}
		else
		{
			idx = reserveColorBinding(String(start));
		}
		*end = ',';
		if (idx == -1)
		{
			idx = (int32_t)kGlslMaxColorBindings - 1;
			SGXL_LOG_WARN("GLSL translation: COLOR overflow");
		}
		*str = (char)('0' + (char)idx);
		str = hsFindText(str, "\f");
	}
}

// ---------------------------------------------------------------------------
// Post passes (mul injection, global statics, UBOs, textureSize)
// ---------------------------------------------------------------------------

bool GlslTranslator::runPostPasses(TextBuffer *source, uint32_t preambleSize,
	bool isVertex, GlslTranslatedUnit *out)
{
	SGXL_UNUSED(isVertex);

	TextBuffer workA;
	TextBuffer workB;
	const uint32_t sourceLength = source->size();
	workA.init(source->data(), sourceLength, 0);
	source->release();

	if (injectMul(workA.data(), sourceLength, &workB, preambleSize))
	{
		workA.swap(workB);
	}
	if (handleGlobals(workA.data(), &workB, preambleSize))
	{
		workA.swap(workB);
	}
	if (m_options.m_glslUbos != 0 && handleUbos(workA.data(), &workB, preambleSize))
	{
		workA.swap(workB);
	}

	out->m_sizedSamplerCount = 0;
	if (m_options.m_glslTextureSize != 0)
	{
		GlslSamplerInfo sizedInfo[kGlslMaxTextureUnits];
		uint32_t sizedCount = 0;
		const uint32_t workLength = workA.size();
		if (handleTexSize(workA.data(), workLength, preambleSize, &workB, sizedInfo,
			&sizedCount) && sizedCount != 0)
		{
			workA.swap(workB);
			workB.reset();
			workB.reserve(workA.size() + sizedCount * 64u + 1u);
			for (uint32_t i = 0; i < sizedCount; i++)
			{
				char uniformName[64];
				makeTextureSizeUniformName(sizedInfo[i].m_name, uniformName,
					sizeof(uniformName));
				char declaration[96];
				const int written = snprintf(declaration, sizeof(declaration),
					"uniform float2 %s;\n", uniformName);
				if (written > 0)
				{
					workB.append(declaration, (uint32_t)written);
				}
				out->m_sizedSamplers[i] = sizedInfo[i];
			}
			workB.append(workA.data(), workA.size());
			workA.swap(workB);
		}
		out->m_sizedSamplerCount = sizedCount;
	}

	m_sizedSamplerCount = out->m_sizedSamplerCount;
	for (uint32_t i = 0; i < m_sizedSamplerCount; i++)
	{
		m_sizedSamplers[i] = out->m_sizedSamplers[i];
	}

	out->m_source = workA.toString();
	workB.release();
	return true;
}

} // namespace shader
} // namespace sgxl
