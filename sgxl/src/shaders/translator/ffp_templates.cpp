#include "shaders/translator/ffp_templates.h"

// Fixed-function pipeline Cg source templates.
//
// Port of VitaGL source/shaders/ffp_v.h, ffp_f.h, ffp_ext_v.h, ffp_ext_f.h and
// tex_env.h. These are sprintf format strings: only %d/%s/%c placeholders are present.
// Deliberate deviations from the reference sources, kept for real-VitaGL output
// compatibility:
//  * material values are uniforms (Qdiff/Rspec/Semission) instead of vertex attributes;
//  * Lnormal_mat is float4[4] and the vertex template reconstructs the sheared 3x3
//    normal matrix produced by real VitaGL's vglSetUniformData(componentCount=3,
//    count=3).
// See ffp_templates.h for the exact sprintf argument lists.

namespace sgxl {
namespace ffp_templates {

/* 
	Fixed Masks:
	0x01 = Normal
	0x02 = Tex0
	0x04 = Tex1
*/

const char *const kFfpVertSrc =
R"(#define clip_planes_num %d
#define num_textures %d
#define has_colors %d
#define lights_num %d
#define lighting %d
#define shading_mode %d
#define normalization %d
#define fixed_mode_mask %d
#define fixed_mode_pos %d
#define calculate_wvp %d
#define interp %d
#define has_point_size %d
#define fixed_color_mode %d

#if interp == 1
#define TEXCOORD0 TEXCOORD0_HALF
#define TEXCOORD1 TEXCOORD1_HALF
#define TEXCOORD2 TEXCOORD2_HALF
#define TEXCOORD3 TEXCOORD3_HALF
#define TEXCOORD4 TEXCOORD4_HALF
#define TEXCOORD5 TEXCOORD5_HALF
#define TEXCOORD6 TEXCOORD6_HALF
#endif

#define GLFixedToFloat(fx) (float(bit_cast<short2>(fx).y + (bit_cast<unsigned short2>(fx).x * (1.0f / 65536.0f))))
#define GLFixed2ToFloat2(fx2) (float2(GLFixedToFloat(fx2.x), GLFixedToFloat(fx2.y)))
#define GLFixed3ToFloat3(fx3) (float3(GLFixedToFloat(fx3.x), GLFixedToFloat(fx3.y), GLFixedToFloat(fx3.z)))
#define GLFixed4ToFloat4(fx4) (float4(GLFixedToFloat(fx4.x), GLFixedToFloat(fx4.y), GLFixedToFloat(fx4.z), GLFixedToFloat(fx4.w)))

#if lighting == 1 && shading_mode < 1 // GL_SMOOTH/GL_FLAT
uniform float4 Flight_global_ambient;
#endif

// Material values are per-draw constants: upload them as uniforms instead of vertex
// attributes (fewer attributes per vertex, so 3 texture units + lighting fit the pipeline).
#if lighting == 1
uniform float4 Qdiff;
#if lights_num > 0
uniform float4 Rspec;
#endif
uniform float4 Semission;
#endif

#if lights_num > 0 && shading_mode < 1 // GL_SMOOTH/GL_FLAT
uniform float4 Alights_ambients[lights_num];
uniform float4 Blights_diffuses[lights_num];
uniform float4 Clights_speculars[lights_num];
uniform float4 Dlights_positions[lights_num];
uniform float3 Elights_attenuations[lights_num];
uniform float Gshininess;

void point_light(short i, float3 normal, float3 position, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	float3 VP = (Dlights_positions[i].xyz / Dlights_positions[i].w) - position;
	float d = length(VP);
	VP = normalize(VP);
	float attenuation = 1.0f / (Elights_attenuations[i].x +
		Elights_attenuations[i].y * d +
		Elights_attenuations[i].z * d * d);
	float nDotVP = max(0.0f, dot(normal, VP));

	Ambient += Alights_ambients[i] * attenuation;
	Diffuse += Blights_diffuses[i] * nDotVP * attenuation;
	if (nDotVP != 0.0f) {
		float nDotHV = max(0.0f, dot(normal, normalize(VP + float3(0.0f, 0.0f, 1.0f))));
		Specular += Clights_speculars[i] * pow(nDotHV, Gshininess) * attenuation;
	}
}

void directional_light(short i, float3 normal, float3 position, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	float3 VP = normalize(Dlights_positions[i].xyz);
	float nDotVP = max(0.0f, dot(normal, VP));
		
	Ambient += Alights_ambients[i];
	Diffuse += Blights_diffuses[i] * nDotVP;
	if (nDotVP != 0.0f) {
		float nDotHV = max(0.0f, dot(normal, normalize(VP + float3(0.0f, 0.0f, 1.0f))));
		Specular += Clights_speculars[i] * pow(nDotHV, Gshininess);
	}
}

void calculate_light(short i, float3 ecPosition, float3 N, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	if (Dlights_positions[i].w != 0.0f)
		point_light(i, N, ecPosition, Ambient, Diffuse, Specular);
	else
		directional_light(i, N, ecPosition, Ambient, Diffuse, Specular);
}
#endif

void main(
	float4 Nposition,
#if num_textures > 0
	float2 Otexcoord0,
#if num_textures > 1
	float2 Utexcoord1,
#endif
#endif
#if has_colors == 1 || lighting == 1
	float4 Pcolor, // We re-use this for ambient values when lighting is on
#endif
#if lighting == 1 && lights_num > 0
	float3 Tnormals,
#endif
#if num_textures > 0
	float2 out vTexcoord : TEXCOORD0,
#if num_textures > 1
	float2 out vTexcoord2 : TEXCOORD1,
#endif
#endif
#if lighting == 1 && shading_mode == 1 // GL_PHONG_WIN
#if lights_num > 0
	float3 out vNormal : TEXCOORD2,
	float3 out vEcPosition : TEXCOORD3,
	float4 out vDiffuse : TEXCOORD4,
	float4 out vSpecular : TEXCOORD5,
	float4 out vEmission : TEXCOORD6,
#else
	float4 out vDiffuse : TEXCOORD2,
	float4 out vEmission : TEXCOORD3,
#endif
#endif
	float4 out vPosition : POSITION,
#if has_colors == 1 || lighting == 1
	float4 out vColor : COLOR,
#endif
#if has_point_size == 1
	float out psize : PSIZE,
#endif
#if clip_planes_num > 0
	float out vClip[clip_planes_num] : CLP0,
	uniform float4 Hclip_planes_eq[clip_planes_num],
#endif
#if clip_planes_num > 0 || lighting == 1 || calculate_wvp == 1
	uniform float4x4 Imodelview,
#endif
	uniform float4x4 Jwvp,
#if num_textures > 0
	uniform float4x4 Ktexmat[num_textures],
#endif
	uniform float Mpoint_size,
	uniform float4 Lnormal_mat[4]
) {
#if fixed_mode_pos == 1
	Nposition.xy = GLFixed2ToFloat2(Nposition.xy);
#endif
#if fixed_mode_pos == 2
	Nposition.xyz = GLFixed3ToFloat3(Nposition.xyz);
#endif
#if fixed_mode_pos == 3
	Nposition = GLFixed4ToFloat4(Nposition);
#endif
#if (has_colors == 1 || lighting == 1) && fixed_color_mode == 3
	Pcolor.rgb = GLFixed3ToFloat3(Pcolor.rgb);
#endif
#if (has_colors == 1 || lighting == 1) && fixed_color_mode == 4
	Pcolor = GLFixed4ToFloat4(Pcolor);
#endif
#if calculate_wvp == 1
	Jwvp = mul(Jwvp, Imodelview); // Jwvp is actually the proj matrix
#endif
#if clip_planes_num > 0 || lighting == 1
	float4 modelpos = mul(Imodelview, Nposition);
#endif	
	// User clip planes
#if clip_planes_num > 0
	for (short i = 0; i < clip_planes_num; i++) {
		vClip[i] = dot(modelpos, Hclip_planes_eq[i]);
	}
#endif
	vPosition = mul(Jwvp, Nposition);
#if has_point_size == 1
	psize = Mpoint_size;
#endif
	
	// Lighting
#if lighting == 1 && lights_num > 0
#if (fixed_mode_mask & 0x01) == 0x01
	Tnormals = GLFixed3ToFloat3(Tnormals);
#endif
	// Real-VitaGL parity. Real VitaGL declares `float3x3 Lnormal_mat` and uploads the
	// inverse-transpose normal matrix through vglSetUniformData(componentCount=3,
	// count=3): that helper copies 3 floats per 16-byte row and advances its source by 3,
	// so the shader sees the sheared rows
	//     (N00, N01, N02), (0, N10, N11), (N12, 0, N20)
	// of N = inverse-transpose(modelview 3x3). sgxl uploads M^-1 row-major in
	// Lnormal_mat[0..2]; rebuild N = (M^-1)^T from its columns and apply the same shear,
	// otherwise normals are rotated/transposed differently from real VitaGL.
	float4 ln0 = Lnormal_mat[0];
	float4 ln1 = Lnormal_mat[1];
	float4 ln2 = Lnormal_mat[2];
	float3 normal = float3(
		dot(float3(ln0.x, ln1.x, ln2.x), Tnormals),
		dot(float3(0.0f, ln0.y, ln1.y), Tnormals),
		dot(float3(ln2.y, 0.0f, ln0.z), Tnormals));
#if normalization == 1
	normal = normalize(normal);
#endif
	float3 ecPosition = modelpos.xyz / modelpos.w;
#if shading_mode < 1 // GL_SMOOTH/GL_FLAT
	float4 Ambient = float4(0.0f, 0.0f, 0.0f, 0.0f);
	float4 Diffuse = float4(0.0f, 0.0f, 0.0f, 0.0f);
	float4 Specular = float4(0.0f, 0.0f, 0.0f, 0.0f);
#if lights_num > 0
	for (short i = 0; i < lights_num; i++) {
		calculate_light(i, ecPosition, normal, Ambient, Diffuse, Specular);
	}
#endif
#endif
#endif

#if num_textures > 0
#if (fixed_mode_mask & 0x02) == 0x02
	Otexcoord0 = GLFixed2ToFloat2(Otexcoord0);
#endif
	vTexcoord = mul(Ktexmat[0], float4(Otexcoord0, 0.f, 1.f)).xy;
#if num_textures > 1
#if (fixed_mode_mask & 0x04) == 0x04
	Utexcoord1 = GLFixed2ToFloat2(Utexcoord1);
#endif
	vTexcoord2 = mul(Ktexmat[1], float4(Utexcoord1, 0.f, 1.f)).xy;
#endif
#endif
#if lighting == 1
#if shading_mode < 1 // GL_SMOOTH/GL_FLAT
	vColor.rgb = Semission.rgb + Pcolor.rgb * Flight_global_ambient.rgb;
#if lights_num > 0
	vColor.rgb += Ambient.rgb * Pcolor.rgb + Diffuse.rgb * Qdiff.rgb + Specular.rgb * Rspec.rgb;
#endif
	vColor.a = Qdiff.a;
	vColor = clamp(vColor, 0.0f, 1.0f);
#endif
#if shading_mode == 1 // GL_PHONG_WIN
	vColor = Pcolor;
#if lights_num > 0
	vNormal = normal;
	vEcPosition = ecPosition;
#endif
	vDiffuse = Qdiff;
#if lights_num > 0
	vSpecular = Rspec;
#endif
	vEmission = Semission;
#endif
#elif has_colors == 1
	vColor = Pcolor;
#endif
}
)";

/* 
	Fixed Masks:
	0x01 = Normal
	0x02 = Tex0
	0x04 = Tex1
	0x08 = Tex2
*/

const char *const kFfpExtVertSrc =
R"(#define clip_planes_num %d
#define num_textures %d
#define has_colors %d
#define lights_num %d
#define lighting %d
#define shading_mode %d
#define normalization %d
#define fixed_mode_mask %d
#define fixed_mode_pos %d
#define calculate_wvp %d
#define interp %d
#define has_point_size %d
#define fixed_color_mode %d

#if interp == 1
#define TEXCOORD0 TEXCOORD0_HALF
#define TEXCOORD1 TEXCOORD1_HALF
#define TEXCOORD2 TEXCOORD2_HALF
#define TEXCOORD3 TEXCOORD3_HALF
#define TEXCOORD4 TEXCOORD4_HALF
#define TEXCOORD5 TEXCOORD5_HALF
#define TEXCOORD6 TEXCOORD6_HALF
#define TEXCOORD7 TEXCOORD7_HALF
#endif

#define GLFixedToFloat(fx) (float(bit_cast<short2>(fx).y + (bit_cast<unsigned short2>(fx).x * (1.0f / 65536.0f))))
#define GLFixed2ToFloat2(fx2) (float2(GLFixedToFloat(fx2.x), GLFixedToFloat(fx2.y)))
#define GLFixed3ToFloat3(fx3) (float3(GLFixedToFloat(fx3.x), GLFixedToFloat(fx3.y), GLFixedToFloat(fx3.z)))
#define GLFixed4ToFloat4(fx4) (float4(GLFixedToFloat(fx4.x), GLFixedToFloat(fx4.y), GLFixedToFloat(fx4.z), GLFixedToFloat(fx4.w)))

#if lighting == 1 && shading_mode < 1 // GL_SMOOTH/GL_FLAT
uniform float4 Flight_global_ambient;
#endif

// Material values are per-draw constants: upload them as uniforms instead of vertex
// attributes (fewer attributes per vertex, so 3 texture units + lighting fit the pipeline).
#if lighting == 1
uniform float4 Qdiff;
#if lights_num > 0
uniform float4 Rspec;
#endif
uniform float4 Semission;
#endif

#if lights_num > 0 && shading_mode < 1 // GL_SMOOTH/GL_FLAT
uniform float4 Alights_ambients[lights_num];
uniform float4 Blights_diffuses[lights_num];
uniform float4 Clights_speculars[lights_num];
uniform float4 Dlights_positions[lights_num];
uniform float3 Elights_attenuations[lights_num];
uniform float Gshininess;

void point_light(short i, float3 normal, float3 position, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	float3 VP = (Dlights_positions[i].xyz / Dlights_positions[i].w) - position;
	float d = length(VP);
	VP = normalize(VP);
	float attenuation = 1.0f / (Elights_attenuations[i].x +
		Elights_attenuations[i].y * d +
		Elights_attenuations[i].z * d * d);
	float nDotVP = max(0.0f, dot(normal, VP));

	Ambient += Alights_ambients[i] * attenuation;
	Diffuse += Blights_diffuses[i] * nDotVP * attenuation;
	if (nDotVP != 0.0f) {
		float nDotHV = max(0.0f, dot(normal, normalize(VP + float3(0.0f, 0.0f, 1.0f))));
		Specular += Clights_speculars[i] * pow(nDotHV, Gshininess) * attenuation;
	}
}

void directional_light(short i, float3 normal, float3 position, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	float3 VP = normalize(Dlights_positions[i].xyz);
	float nDotVP = max(0.0f, dot(normal, VP));
		
	Ambient += Alights_ambients[i];
	Diffuse += Blights_diffuses[i] * nDotVP;
	if (nDotVP != 0.0f) {
		float nDotHV = max(0.0f, dot(normal, normalize(VP + float3(0.0f, 0.0f, 1.0f))));
		Specular += Clights_speculars[i] * pow(nDotHV, Gshininess);
	}
}

void calculate_light(short i, float3 ecPosition, float3 N, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	if (Dlights_positions[i].w != 0.0f)
		point_light(i, N, ecPosition, Ambient, Diffuse, Specular);
	else
		directional_light(i, N, ecPosition, Ambient, Diffuse, Specular);
}
#endif

void main(
	float4 Nposition,
#if num_textures > 0
	float2 Otexcoord0,
#if num_textures > 1
	float2 Utexcoord1,
#if num_textures > 2
	float2 Vtexcoord2,
#endif
#endif
#endif
#if has_colors == 1 || lighting == 1
	float4 Pcolor, // We re-use this for ambient values when lighting is on
#endif
#if lighting == 1 && lights_num > 0
	float3 Tnormals,
#endif
#if num_textures > 0
	float2 out vTexcoord : TEXCOORD0,
#if num_textures > 1
	float2 out vTexcoord2 : TEXCOORD1,
#if num_textures > 2
	float2 out vTexcoord3 : TEXCOORD2,
#endif
#endif
#endif
#if lighting == 1 && shading_mode == 1 // GL_PHONG_WIN
#if lights_num > 0
	float3 out vNormal : TEXCOORD3,
	float3 out vEcPosition : TEXCOORD4,
	float4 out vDiffuse : TEXCOORD5,
	float4 out vSpecular : TEXCOORD6,
	float4 out vEmission : TEXCOORD7,
#else
	float4 out vDiffuse : TEXCOORD3,
	float4 out vEmission : TEXCOORD4,
#endif
#endif
	float4 out vPosition : POSITION,
#if has_colors == 1 || lighting == 1
	float4 out vColor : COLOR,
#endif
#if clip_planes_num > 0
	float out vClip[clip_planes_num] : CLP0,
	uniform float4 Hclip_planes_eq[clip_planes_num],
#endif
#if clip_planes_num > 0 || lighting == 1 || calculate_wvp == 1
	uniform float4x4 Imodelview,
#endif
	uniform float4x4 Jwvp,
#if num_textures > 0
	uniform float4x4 Ktexmat[num_textures],
#endif
	uniform float Mpoint_size,
	uniform float4 Lnormal_mat[4]
) {
#if fixed_mode_pos == 1
	Nposition.xy = GLFixed2ToFloat2(Nposition.xy);
#endif
#if fixed_mode_pos == 2
	Nposition.xyz = GLFixed3ToFloat3(Nposition.xyz);
#endif
#if fixed_mode_pos == 3
	Nposition = GLFixed4ToFloat4(Nposition);
#endif
#if (has_colors == 1 || lighting == 1) && fixed_color_mode == 3
	Pcolor.rgb = GLFixed3ToFloat3(Pcolor.rgb);
#endif
#if (has_colors == 1 || lighting == 1) && fixed_color_mode == 4
	Pcolor = GLFixed4ToFloat4(Pcolor);
#endif
#if calculate_wvp == 1
	Jwvp = mul(Jwvp, Imodelview); // Jwvp is actually the proj matrix
#endif
#if clip_planes_num > 0 || lighting == 1
	float4 modelpos = mul(Imodelview, Nposition);
#endif
	// User clip planes
#if clip_planes_num > 0
	for (short i = 0; i < clip_planes_num; i++) {
		vClip[i] = dot(modelpos, Hclip_planes_eq[i]);
	}
#endif
	vPosition = mul(Jwvp, Nposition);
	
	// Lighting
#if lighting == 1 && lights_num > 0
#if (fixed_mode_mask & 0x01) == 0x01
	Tnormals = GLFixed3ToFloat3(Tnormals);
#endif
	// Real-VitaGL parity. Real VitaGL declares `float3x3 Lnormal_mat` and uploads the
	// inverse-transpose normal matrix through vglSetUniformData(componentCount=3,
	// count=3): that helper copies 3 floats per 16-byte row and advances its source by 3,
	// so the shader sees the sheared rows
	//     (N00, N01, N02), (0, N10, N11), (N12, 0, N20)
	// of N = inverse-transpose(modelview 3x3). sgxl uploads M^-1 row-major in
	// Lnormal_mat[0..2]; rebuild N = (M^-1)^T from its columns and apply the same shear,
	// otherwise normals are rotated/transposed differently from real VitaGL.
	float4 ln0 = Lnormal_mat[0];
	float4 ln1 = Lnormal_mat[1];
	float4 ln2 = Lnormal_mat[2];
	float3 normal = float3(
		dot(float3(ln0.x, ln1.x, ln2.x), Tnormals),
		dot(float3(0.0f, ln0.y, ln1.y), Tnormals),
		dot(float3(ln2.y, 0.0f, ln0.z), Tnormals));
#if normalization == 1
	normal = normalize(normal);
#endif
	float3 ecPosition = modelpos.xyz / modelpos.w;
#if shading_mode < 1 // GL_SMOOTH/GL_FLAT
	float4 Ambient = float4(0.0f, 0.0f, 0.0f, 0.0f);
	float4 Diffuse = float4(0.0f, 0.0f, 0.0f, 0.0f);
	float4 Specular = float4(0.0f, 0.0f, 0.0f, 0.0f);
#if lights_num > 0
	for (short i = 0; i < lights_num; i++) {
		calculate_light(i, ecPosition, normal, Ambient, Diffuse, Specular);
	}
#endif
#endif
#endif

#if num_textures > 0
#if (fixed_mode_mask & 0x02) == 0x02
	Otexcoord0 = GLFixed2ToFloat2(Otexcoord0);
#endif
	vTexcoord = mul(Ktexmat[0], float4(Otexcoord0, 0.f, 1.f)).xy;
#if num_textures > 1
#if (fixed_mode_mask & 0x04) == 0x04
	Utexcoord1 = GLFixed2ToFloat2(Utexcoord1);
#endif
	vTexcoord2 = mul(Ktexmat[1], float4(Utexcoord1, 0.f, 1.f)).xy;
#if num_textures > 2
#if (fixed_mode_mask & 0x08) == 0x08
	Vtexcoord2 = GLFixed2ToFloat2(Vtexcoord2);
#endif
	vTexcoord3 = mul(Ktexmat[2], float4(Vtexcoord2, 0.f, 1.f)).xy;
#endif
#endif
#endif
#if lighting == 1
#if shading_mode < 1 // GL_SMOOTH/GL_FLAT
	vColor.rgb = Semission.rgb + Pcolor.rgb * Flight_global_ambient.rgb;
#if lights_num > 0
	vColor.rgb += Ambient.rgb * Pcolor.rgb + Diffuse.rgb * Qdiff.rgb + Specular.rgb * Rspec.rgb;
#endif
	vColor.a = Qdiff.a;
	vColor = clamp(vColor, 0.0f, 1.0f);
#endif
#if shading_mode == 1 // GL_PHONG_WIN
	vColor = Pcolor;
#if lights_num > 0
	vNormal = normal;
	vEcPosition = ecPosition;
#endif
	vDiffuse = Qdiff;
#if lights_num > 0
	vSpecular = Rspec;
#endif
	vEmission = Semission;
#endif
#elif has_colors == 1
	vColor = Pcolor;
#endif
}
)";

const char *const kFfpFragSrc =
R"(uniform float2 Opass0_scale;
uniform float2 Ppass1_scale;

%s

#define alpha_test_mode %d
#define num_textures %d
#define has_colors %d
#define fog_mode %d
#define pass0_func texenv%d
#define pass1_func texenv%d
#define lights_num %d
#define lighting %d
#define shading_mode %d
#define point_sprite %d
#define interp %d
#define srgb_mode %d

#if interp == 1
#define TEXCOORD0 TEXCOORD0_HALF
#define TEXCOORD1 TEXCOORD1_HALF
#define TEXCOORD2 TEXCOORD2_HALF
#define TEXCOORD3 TEXCOORD3_HALF
#define TEXCOORD4 TEXCOORD4_HALF
#define TEXCOORD5 TEXCOORD5_HALF
#define TEXCOORD6 TEXCOORD6_HALF
#endif

#if lighting == 1 && shading_mode == 1 // GL_PHONG_WIN
uniform float4 Flight_global_ambient;
#endif

#if lights_num > 0 && shading_mode == 1 // GL_PHONG_WIN
uniform float4 Alights_ambients[lights_num];
uniform float4 Blights_diffuses[lights_num];
uniform float4 Clights_speculars[lights_num];
uniform float4 Dlights_positions[lights_num];
uniform float3 Elights_attenuations[lights_num];
uniform float Gshininess;

void point_light(short i, float3 normal, float3 position, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	float3 VP = (Dlights_positions[i].xyz / Dlights_positions[i].w) - position;
	float d = length(VP);
	VP = normalize(VP);
	float attenuation = 1.0f / (Elights_attenuations[i].x +
		Elights_attenuations[i].y * d +
		Elights_attenuations[i].z * d * d);
	float nDotVP = max(0.0f, dot(normal, VP));

	Ambient += Alights_ambients[i] * attenuation;
	Diffuse += Blights_diffuses[i] * nDotVP * attenuation;
	if (nDotVP != 0.0f) {
		float nDotHV = max(0.0f, dot(normal, normalize(VP + float3(0.0f, 0.0f, 1.0f))));
		Specular += Clights_speculars[i] * pow(nDotHV, Gshininess) * attenuation;
	}
}

void directional_light(short i, float3 normal, float3 position, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	float3 VP = normalize(Dlights_positions[i].xyz);
	float nDotVP = max(0.0f, dot(normal, VP));
		
	Ambient += Alights_ambients[i];
	Diffuse += Blights_diffuses[i] * nDotVP;
	if (nDotVP != 0.0f) {
		float nDotHV = max(0.0f, dot(normal, normalize(VP + float3(0.0f, 0.0f, 1.0f))));
		Specular += Clights_speculars[i] * pow(nDotHV, Gshininess);
	}
}

void calculate_light(short i, float3 ecPosition, float3 N, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	if (Dlights_positions[i].w != 0.0f)
		point_light(i, N, ecPosition, Ambient, Diffuse, Specular);
	else
		directional_light(i, N, ecPosition, Ambient, Diffuse, Specular);
}
#endif

float4 main(
#if num_textures > 0
	float2 vTexcoord : TEXCOORD0,
#if num_textures > 1
	float2 vTexcoord2 : TEXCOORD1,
#endif
#endif
#if lighting == 1 && shading_mode == 1 // GL_PHONG_WIN
#if lights_num > 0
	float3 vNormal : TEXCOORD2,
	float3 vEcPosition : TEXCOORD3,
	float4 vDiffuse : TEXCOORD4,
	float4 vSpecular : TEXCOORD5,
	float4 vEmission : TEXCOORD6,
#else
	float4 vDiffuse : TEXCOORD2,
	float4 vEmission : TEXCOORD3,
#endif
#endif
#if (has_colors == 1 || lighting == 1)
	float4 vColor : COLOR,
#endif
#if fog_mode < 3
	float4 coords : WPOS,
#endif
#if point_sprite > 0 && num_textures > 0
	float2 point_coords : SPRITECOORD,
#endif
#if num_textures > 0
	uniform sampler2D tex[num_textures],
	uniform float4 ItexEnvColor[num_textures],
#endif
	uniform float JalphaCut,
	uniform float KfogColorR,
	uniform float KfogColorG,
	uniform float KfogColorB,
	uniform float KfogColorA,
	uniform float4 LtintColor,
	uniform float Mfog_range,
	uniform float Nfog_far,
	uniform float Hfog_density,
	uniform float JfogLo,
	uniform float JfogHi,
	uniform float Hlog2e
	)
{
#if alpha_test_mode == 6
	discard;
#endif
#if has_colors == 0 && lighting == 0
	float4 vColor = LtintColor;
#endif
	// Lighting
#if lighting == 1 && shading_mode == 1 // GL_PHONG_WIN
#if lights_num > 0
	float4 Ambient = float4(0.0f, 0.0f, 0.0f, 0.0f);
	float4 Diffuse = float4(0.0f, 0.0f, 0.0f, 0.0f);
	float4 Specular = float4(0.0f, 0.0f, 0.0f, 0.0f);
	for (short i = 0; i < lights_num; i++) {
		calculate_light(i, vEcPosition, vNormal, Ambient, Diffuse, Specular);
	}
#endif
	float4 fragColor = vColor;
	vColor.rgb = vEmission.rgb + fragColor.rgb * Flight_global_ambient.rgb;
#if lights_num > 0
	vColor.rgb += Ambient.rgb * fragColor.rgb + Diffuse.rgb * vDiffuse.rgb + Specular.rgb * vSpecular.rgb;
#endif
	vColor.a = vDiffuse.a;
	vColor = clamp(vColor, 0.0f, 1.0f);
#endif
#if num_textures > 0
#if point_sprite > 0
	vTexcoord = point_coords;
#endif
	// Texture Environment
	float4 prevColor = vColor;
	prevColor = pass0_func(tex[0], vTexcoord, prevColor, vColor, ItexEnvColor[0]);
#if num_textures > 1
	prevColor = pass1_func(tex[1], vTexcoord2, prevColor, vColor, ItexEnvColor[1]);
#endif
	float4 texColor = prevColor;
#else
	float4 texColor = vColor;
#endif
	
	// Alpha Test
#if alpha_test_mode == 0
	if (texColor.a < JalphaCut) {
		discard;
	}
#endif
#if alpha_test_mode == 1
	if (texColor.a <= JalphaCut) {
		discard;
	}
#endif
#if alpha_test_mode == 2
	if (texColor.a == JalphaCut) {
		discard;
	}
#endif
#if alpha_test_mode == 3
	if (texColor.a != JalphaCut) {
		discard;
	}
#endif
#if alpha_test_mode == 4
	if (texColor.a > JalphaCut) {
		discard;
	}
#endif
#if alpha_test_mode == 5
	if (texColor.a >= JalphaCut) {
		discard;
	}
#endif

	// Fogging
#if fog_mode < 3
	float fog_dist = coords.z / coords.w;
#if fog_mode == 0 // GL_LINEAR
	float vFog = (Nfog_far - fog_dist) / Mfog_range;
#else
#if fog_mode == 1  // GL_EXP
	float vFog = exp2(-Hfog_density * fog_dist * Hlog2e);
#endif
#if fog_mode == 2  // GL_EXP2
	float vFog = exp2(-Hfog_density * Hfog_density * fog_dist * fog_dist * Hlog2e);
#endif
#endif
	vFog = clamp(vFog, JfogLo, JfogHi);
	texColor.rgb = lerp(float3(KfogColorR, KfogColorG, KfogColorB), texColor.rgb, vFog);
#endif

#if srgb_mode == 1
	float3 cutoff = float3(texColor.r < 0.0031308f ? 1.0f : 0.0f, texColor.g < 0.0031308f ? 1.0f : 0.0f, texColor.b < 0.0031308f ? 1.0f : 0.0f);
	float3 higher = float3(1.055f) * pow(texColor.rgb, float3(1.0f / 2.4f)) - float3(0.055f);
	float3 lower = texColor.rgb * float3(12.92f);
	return float4(lerp(higher, lower, cutoff), texColor.a);
#else
	return texColor;
#endif
}
)";

const char *const kFfpExtFragSrc =
R"(uniform float2 Opass0_scale;
uniform float2 Ppass1_scale;
uniform float2 Qpass2_scale;

%s

#define alpha_test_mode %d
#define num_textures %d
#define has_colors %d
#define fog_mode %d
#define pass0_func texenv%d
#define pass1_func texenv%d
#define pass2_func texenv%d
#define lights_num %d
#define lighting %d
#define shading_mode %d
#define point_sprite %d
#define interp %d
#define srgb_mode %d

#if interp == 1
#define TEXCOORD0 TEXCOORD0_HALF
#define TEXCOORD1 TEXCOORD1_HALF
#define TEXCOORD2 TEXCOORD2_HALF
#define TEXCOORD3 TEXCOORD3_HALF
#define TEXCOORD4 TEXCOORD4_HALF
#define TEXCOORD5 TEXCOORD5_HALF
#define TEXCOORD6 TEXCOORD6_HALF
#define TEXCOORD7 TEXCOORD7_HALF
#endif

#if lighting == 1 && shading_mode == 1 // GL_PHONG_WIN
uniform float4 Flight_global_ambient;
#endif

#if lights_num > 0 && shading_mode == 1 // GL_PHONG_WIN
uniform float4 Alights_ambients[lights_num];
uniform float4 Blights_diffuses[lights_num];
uniform float4 Clights_speculars[lights_num];
uniform float4 Dlights_positions[lights_num];
uniform float3 Elights_attenuations[lights_num];
uniform float Gshininess;

void point_light(short i, float3 normal, float3 position, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	float3 VP = (Dlights_positions[i].xyz / Dlights_positions[i].w) - position;
	float d = length(VP);
	VP = normalize(VP);
	float attenuation = 1.0f / (Elights_attenuations[i].x +
		Elights_attenuations[i].y * d +
		Elights_attenuations[i].z * d * d);
	float nDotVP = max(0.0f, dot(normal, VP));

	Ambient += Alights_ambients[i] * attenuation;
	Diffuse += Blights_diffuses[i] * nDotVP * attenuation;
	if (nDotVP != 0.0f) {
		float nDotHV = max(0.0f, dot(normal, normalize(VP + float3(0.0f, 0.0f, 1.0f))));
		Specular += Clights_speculars[i] * pow(nDotHV, Gshininess) * attenuation;
	}
}

void directional_light(short i, float3 normal, float3 position, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	float3 VP = normalize(Dlights_positions[i].xyz);
	float nDotVP = max(0.0f, dot(normal, VP));
		
	Ambient += Alights_ambients[i];
	Diffuse += Blights_diffuses[i] * nDotVP;
	if (nDotVP != 0.0f) {
		float nDotHV = max(0.0f, dot(normal, normalize(VP + float3(0.0f, 0.0f, 1.0f))));
		Specular += Clights_speculars[i] * pow(nDotHV, Gshininess);
	}
}

void calculate_light(short i, float3 ecPosition, float3 N, float4 inout Ambient, float4 inout Diffuse, float4 inout Specular) {
	if (Dlights_positions[i].w != 0.0f)
		point_light(i, N, ecPosition, Ambient, Diffuse, Specular);
	else
		directional_light(i, N, ecPosition, Ambient, Diffuse, Specular);
}
#endif

float4 main(
#if num_textures > 0
	float2 vTexcoord : TEXCOORD0,
#if num_textures > 1
	float2 vTexcoord2 : TEXCOORD1,
#if num_textures > 2
	float2 vTexcoord3 : TEXCOORD2,
#endif
#endif
#endif
#if lighting == 1 && shading_mode == 1 // GL_PHONG_WIN
#if lights_num > 0
	float3 vNormal : TEXCOORD3,
	float3 vEcPosition : TEXCOORD4,
	float4 vDiffuse : TEXCOORD5,
	float4 vSpecular : TEXCOORD6,
	float4 vEmission : TEXCOORD7,
#else
	float4 vDiffuse : TEXCOORD3,
	float4 vEmission : TEXCOORD4,
#endif
#endif
#if (has_colors == 1 || lighting == 1)
	float4 vColor : COLOR,
#endif
#if fog_mode < 3
	float4 coords : WPOS,
#endif
#if point_sprite > 0 && num_textures > 0
	float2 point_coords : SPRITECOORD,
#endif
#if num_textures > 0
	uniform sampler2D tex[num_textures],
	uniform float4 ItexEnvColor[num_textures],
#endif
	uniform float JalphaCut,
	uniform float KfogColorR,
	uniform float KfogColorG,
	uniform float KfogColorB,
	uniform float KfogColorA,
	uniform float4 LtintColor,
	uniform float Mfog_range,
	uniform float Nfog_far,
	uniform float Hfog_density,
	uniform float JfogLo,
	uniform float JfogHi,
	uniform float Hlog2e
	)
{
#if alpha_test_mode == 6
	discard;
#endif
#if has_colors == 0 && lighting == 0
	float4 vColor = LtintColor;
#endif
	// Lighting
#if lighting == 1 && shading_mode == 1 // GL_PHONG_WIN
#if lights_num > 0
	float4 Ambient = float4(0.0f, 0.0f, 0.0f, 0.0f);
	float4 Diffuse = float4(0.0f, 0.0f, 0.0f, 0.0f);
	float4 Specular = float4(0.0f, 0.0f, 0.0f, 0.0f);
	for (short i = 0; i < lights_num; i++) {
		calculate_light(i, vEcPosition, vNormal, Ambient, Diffuse, Specular);
	}
#endif
	float4 fragColor = vColor;
	vColor.rgb = vEmission.rgb + fragColor.rgb * Flight_global_ambient.rgb;
#if lights_num > 0
	vColor.rgb += Ambient.rgb * fragColor.rgb + Diffuse.rgb * vDiffuse.rgb + Specular.rgb * vSpecular.rgb;
#endif
	vColor.a = vDiffuse.a;
	vColor = clamp(vColor, 0.0f, 1.0f);
#endif	
#if num_textures > 0
#if point_sprite > 0
	vTexcoord = point_coords;
#endif
	// Texture Environment
	float4 prevColor = vColor;
	prevColor = pass0_func(tex[0], vTexcoord, prevColor, vColor, ItexEnvColor[0]);
#if num_textures > 1
	prevColor = pass1_func(tex[1], vTexcoord2, prevColor, vColor, ItexEnvColor[1]);
#if num_textures > 2
	prevColor = pass2_func(tex[2], vTexcoord3, prevColor, vColor, ItexEnvColor[2]);
#endif
#endif
	float4 texColor = prevColor;
#else
	float4 texColor = vColor;
#endif
	
	// Alpha Test
#if alpha_test_mode == 0
	if (texColor.a < JalphaCut){
		discard;
	}
#endif
#if alpha_test_mode == 1
	if (texColor.a <= JalphaCut){
		discard;
	}
#endif
#if alpha_test_mode == 2
	if (texColor.a == JalphaCut){
		discard;
	}
#endif
#if alpha_test_mode == 3
	if (texColor.a != JalphaCut){
		discard;
	}
#endif
#if alpha_test_mode == 4
	if (texColor.a > JalphaCut){
		discard;
	}
#endif
#if alpha_test_mode == 5
	if (texColor.a >= JalphaCut){
		discard;
	}
#endif

	// Fogging
#if fog_mode < 3
	float fog_dist = coords.z / coords.w;
#if fog_mode == 0 // GL_LINEAR
	float vFog = (Nfog_far - fog_dist) / Mfog_range;
#else
#if fog_mode == 1  // GL_EXP
	float vFog = exp2(-Hfog_density * fog_dist * Hlog2e);
#endif
#if fog_mode == 2  // GL_EXP2
	float vFog = exp2(-Hfog_density * Hfog_density * fog_dist * fog_dist * Hlog2e);
#endif
#endif
	vFog = clamp(vFog, JfogLo, JfogHi);
	texColor.rgb = lerp(float3(KfogColorR, KfogColorG, KfogColorB), texColor.rgb, vFog);
#endif

#if srgb_mode == 1
	float3 cutoff = float3(texColor.r < 0.0031308f ? 1.0f : 0.0f, texColor.g < 0.0031308f ? 1.0f : 0.0f, texColor.b < 0.0031308f ? 1.0f : 0.0f);
	float3 higher = float3(1.055f) * pow(texColor.rgb, float3(1.0f / 2.4f)) - float3(0.055f);
	float3 lower = texColor.rgb * float3(12.92f);
	return float4(lerp(higher, lower, cutoff), texColor.a);
#else
	return texColor;
#endif
}
)";

/*
 * GL_ADD
 */
const char *const kTexEnvAddSrc =
R"(float4 texenv3(sampler2D tex, float2 texcoord, float4 prepass, float4 fragcol, float4 texenvcol) {
	float4 res = tex2D(tex, texcoord);
	res.rgb = clamp(res.rgb + prepass.rgb, 0.0, 1.0);
	res.a = res.a * prepass.a;
	return res;
}
)";

/*
 * GL_BLEND
 */
const char *const kTexEnvBlendSrc =
R"(float4 texenv2(sampler2D tex, float2 texcoord, float4 prepass, float4 fragcol, float4 texenvcol) {
	float4 res = tex2D(tex, texcoord);
	res.rgb = lerp(prepass.rgb, texenvcol.rgb, res.rgb);
	res.a = res.a * prepass.a;
	return res;
}
)";

/*
 * GL_DECAL
 */
const char *const kTexEnvDecalSrc =
R"(float4 texenv1(sampler2D tex, float2 texcoord, float4 prepass, float4 fragcol, float4 texenvcol) {
	float4 res = tex2D(tex, texcoord);
	res.rgb = lerp(prepass.rgb, res.rgb, res.a);
	res.a = prepass.a;
	return res;
}
)";

/*
 * GL_MODULATE
 */
const char *const kTexEnvModulateSrc =
R"(float4 texenv0(sampler2D tex, float2 texcoord, float4 prepass, float4 fragcol, float4 texenvcol) {
	return tex2D(tex, texcoord) * prepass;
}
)";

/*
 * GL_REPLACE
 */
const char *const kTexEnvReplaceSrc =
R"(float4 texenv4(sampler2D tex, float2 texcoord, float4 prepass, float4 fragcol, float4 texenvcol) {
	return tex2D(tex, texcoord);
}
)";

/*
 * GL_COMBINE
 */
const char *const kCalcFuncs[] = {
	"%s * %s", // GL_MODULATE
	"%s + %s - 0.5f", // GL_ADD_SIGNED
	"(%s * %s + %s * (1 - %s))", // GL_INTERPOLATE
	"%s + %s", // GL_ADD
	"%s", // GL_REPLACE
	"%s - %s", // GL_SUBTRACT
	"4 * dot(%s - 0.5f, %s - 0.5f)", // GL_DOT3_RGB
};

const char *const kOperands[] = {
	"texcol", // GL_TEXTURE
	"texenvcol", // GL_CONSTANT
	"fragcol", // GL_PRIMARY_COLOR
	"prepass" // GL_PREVIOUS
};

const char *const kOpModes[] = {
	"%s.rgb", // GL_SRC_COLOR
	"(1 - %s.rgb)", // GL_ONE_MINUS_SRC_COLOR
	"%s.a", // GL_SRC_ALPHA
	"(1 - %s.a)" // GL_ONE_MINUS_SRC_ALPHA
};

const char *const kCombineSrc =
R"(float4 texenv5%d(sampler2D tex, float2 texcoord, float4 prepass, float4 fragcol, float4 texenvcol) {
	float4 texcol = tex2D(tex, texcoord);
	float4 res;
	
	res.rgb = (%s) * %cpass%d_scale.x;
	res.a = (%s) * %cpass%d_scale.y;
	
	return clamp(res, 0.0f, 1.0f);
}
)";

const char *const kCombineDot3RgbaSrc =
R"(float4 texenv5%d(sampler2D tex, float2 texcoord, float4 prepass, float4 fragcol, float4 texenvcol) {
	float4 texcol = tex2D(tex, texcoord);
	float4 res;
	
	float v = (%s);
	res.rgb = float3(v, v, v) * %cpass%d_scale.x;
	res.a = v * %cpass%d_scale.y;
	
	return clamp(res, 0.0f, 1.0f);
}
)";
} // namespace ffp_templates
} // namespace sgxl
