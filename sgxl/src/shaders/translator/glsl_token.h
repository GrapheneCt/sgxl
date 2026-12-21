#ifndef SGXL_SHADERS_TRANSLATOR_GLSL_TOKEN_H
#define SGXL_SHADERS_TRANSLATOR_GLSL_TOKEN_H

#include "shaders/translator/shader_text.h"

// Single GLSL preprocessor token. Ported from VitaGL's preprocessor Token struct:
// 'type' is one of the PP_* ids in glsl_const.h, 'id' carries the identifier/number/
// string/character text (empty for punctuation and directives).
//
// The preprocessor keeps token ids immutable once lexed, so token copies share the
// String buffers only through the owning copy constructor; no aliasing is relied on.

namespace sgxl {
namespace shader {

struct GlslToken
{
	GlslToken() :
		m_type(-1)
	{
	}

	int32_t m_type;
	String m_id;
};

typedef List<GlslToken> GlslTokenList;

} // namespace shader
} // namespace sgxl

#endif // SGXL_SHADERS_TRANSLATOR_GLSL_TOKEN_H
