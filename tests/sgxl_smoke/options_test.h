#ifndef SGXL_SMOKE_OPTIONS_TEST_H
#define SGXL_SMOKE_OPTIONS_TEST_H

namespace sgt
{
	class Logger;
}

// Runs the option/feature test selected by the first token of ux0:data/sgxl_options_test.txt:
//   fbomsaa        FBO MSAA + GL_EXT_multisampled_render_to_texture (default build)
//   texsize        GLSL textureSize() rewrite (requires SGXL_OPTION_GLSL_TEXTURE_SIZE)
//   ubo            GLSL uniform blocks (requires SGXL_OPTION_GLSL_UBOS)
//   unpure_tex     UNPURE_TEXTURES (requires SGXL_OPTION_UNPURE_TEXTURES)
//   unpure_coords  UNPURE_TEXCOORDS (requires SGXL_OPTION_UNPURE_TEXCOORDS)
//   all            every subtest (options-enabled build)
// Logs OPTIONS_TEST PASS/FAIL ... and OPTIONS_TEST DONE (PASS|FAIL) pass=N fail=M.
void runOptionsTest(sgt::Logger &log, const char *mode);

#endif /* SGXL_SMOKE_OPTIONS_TEST_H */
