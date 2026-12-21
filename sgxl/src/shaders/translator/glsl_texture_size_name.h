#ifndef SGXL_SHADERS_TRANSLATOR_GLSL_TEXTURE_SIZE_NAME_H
#define SGXL_SHADERS_TRANSLATOR_GLSL_TEXTURE_SIZE_NAME_H

#include <stdint.h>
#include <stdio.h>

// Deterministic hidden-uniform name for GLSL textureSize(sampler, lod) (VitaGL
// HAVE_GLSL_TEXTURE_SIZE, sgxl SGXL_OPTION_GLSL_TEXTURE_SIZE). The translator declares a
// float2 uniform with this name and rewrites the call to it; at link time the front end
// maps the reflected sampler uniform back to the hidden uniform by generating the same name
// from the sampler's reflected uniform name. Encoding the sampler name + a hash in the
// identifier keeps the mapping entirely in the GXP/reflection, so shader cache loads work
// without extra serialized metadata.
//
// Layout: "vgl_ts_" + up to 24 sanitized identifier chars + "_" + 8 lowercase hex digits of
// the FNV-1a 32-bit hash of the full sampler name. Always a valid Cg identifier and short
// enough for the GXP reflection name limit.
namespace sgxl { namespace shader {

inline void makeTextureSizeUniformName(const char *samplerName, char *out, uint32_t outSize)
{
	if (out == 0 || outSize == 0)
	{
		return;
	}
	out[0] = '\0';
	if (samplerName == 0)
	{
		samplerName = "";
	}
	uint32_t hash = 2166136261u;
	for (const char *p = samplerName; *p != '\0'; p++)
	{
		hash ^= (uint8_t)*p;
		hash *= 16777619u;
	}
	char sanitized[25];
	uint32_t count = 0;
	for (const char *p = samplerName; *p != '\0' && count < 24u; p++)
	{
		const unsigned char c = (unsigned char)*p;
		const bool identifier = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
			|| (c >= '0' && c <= '9') || c == '_';
		sanitized[count++] = identifier ? (char)c : '_';
	}
	if (count == 0)
	{
		sanitized[count++] = 's';
	}
	sanitized[count] = '\0';
	snprintf(out, outSize, "vgl_ts_%s_%08X", sanitized, hash);
}

} }

#endif
