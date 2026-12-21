// Public default initialisers and the internal runtime-options storage.
//
// Keeping the default initialisers here (instead of relying on zero-filled structs) makes
// every option value explicit. SgxlOptionsExt is optional at the public API;
// sgxlConfigure() default-initialises an internal copy when the caller passes NULL.

#include "utils/runtime_options.h"

#include <string.h>

#include "utils/tuning_options.h"

namespace sgxl {
namespace runtime {

namespace {

struct State
{
	SgxlOptions m_options;
	SgxlOptionsExt m_ext;
	bool m_configured;
};

State &state()
{
	static State s;
	if (!s.m_configured)
	{
		sgxlInitOptions(&s.m_options);
		sgxlInitOptionsExt(&s.m_ext);
		s.m_configured = true;
	}
	return s;
}

} // namespace

const SgxlOptions &options()
{
	return state().m_options;
}

const SgxlOptionsExt &ext()
{
	return state().m_ext;
}

void setOptions(const SgxlOptions &options, const SgxlOptionsExt &ext)
{
	State &s = state();
	s.m_options = options;
	s.m_ext = ext;
	s.m_configured = true;
}

} // namespace runtime
} // namespace sgxl

extern "C" {

void sgxlInitOptions(SgxlOptions *options)
{
	if (options == 0)
	{
		return;
	}
	memset(options, 0, sizeof(*options));
	options->struct_size = (uint32_t)sizeof(SgxlOptions);
	options->width = 960;
	options->height = 544;
	options->display_buffer_count = 3;
	options->vsync = 1;
	options->msaa_mode = 0;
	options->immediate_buffer_initial_size = 256 * 1024; // 256 KiB
	options->heap_size = 64 * 1024;
	options->heap_auto_extend = 1;
	options->arena_heap_size = -1; // automatic: staging requirements + slack
	options->arena_heap_auto_extend = 0;
	options->arena_heap_spillover = 0;
	options->depth_heap_size = -1; // automatic: display depth surface + slack
	options->depth_heap_auto_extend = 1;
	options->depth_heap_spillover = 0;
	options->texture_heap_size = 16 * 1024 * 1024;
	options->texture_heap_auto_extend = 1;
	options->texture_heap_spillover = 0;
	options->force_backend_clear = 0;
	options->use_low_precision = 0;
	options->force_depth_store = 0;
	options->ffp_wvp_gpu = 0;
	options->fixed_pvr_attributes = 0;
	options->disable_shacccg_ext = 0;
	options->shader_cache_path = 0;
	options->log_buffer = 0;
	options->log_buffer_size = 0;
	options->log_path = 0;
	options->user_nc_spillover_threshold = 0;
	options->cdram_spillover_threshold = 0;
	options->phycont_spillover_threshold = 0;
	options->shader_opt_level = 4; // FAST (SgxlShaderOptLevel::fast, shark level 3)
	options->shader_fastmath = 1;
	options->shader_fastprecision = 0;
	options->shader_fastint = 1;
	options->parameter_buffer_size =
		(int32_t)sgxl::tuning::kParameterBufferSize.m_defaultValue;
	options->driver_memory_size =
		(int32_t)sgxl::tuning::kDriverMemorySize.m_defaultValue;
	options->vdm_stream_size = (int32_t)sgxl::tuning::kVdmStreamSize.m_defaultValue;
	options->frame_staging_size = (int32_t)sgxl::tuning::kFrameStagingSize.m_defaultValue;
	options->upload_staging_size = (int32_t)sgxl::tuning::kUploadStagingSize.m_defaultValue;
	options->pds_staging_size = (int32_t)sgxl::tuning::kPdsStagingSize.m_defaultValue;
	options->primitive_split_threshold =
		(int32_t)sgxl::tuning::kPrimitiveSplitThreshold.m_defaultValue;
	options->max_draw_calls_per_core =
		(int32_t)sgxl::tuning::kMaxDrawCallsPerCore.m_defaultValue;
}

void sgxlInitOptionsExt(SgxlOptionsExt *ext)
{
	if (ext == 0)
	{
		return;
	}
	memset(ext, 0, sizeof(*ext));
	ext->struct_size = (uint32_t)sizeof(SgxlOptionsExt);
	ext->log_level = 2; // info (Debug default; Release compiles logging out)
	ext->log_vgl_init = 0;
	ext->kick_debug = 0;
	ext->display_queue_debug = 0;
	ext->cache_debug = 0;
	ext->dump_kicks = 0;
	ext->dump_bundle = 0;
	ext->dump_gxp = 0;
	ext->dump_cube = 0;
	ext->dump_textures = 0;
	ext->cpu_mipgen = 0;
	ext->cpu_texupload = 0;
	ext->override_msaa_mode = -1;
	ext->skip_present = 0;
	ext->force_copy_path = 0;
	ext->texture_heap_nc = 0;
	ext->heap_spill_skip = 0;
	ext->extra_kick_flags = 0;
	ext->pipelined_present = 1;
	ext->display_queue_off = 0;
	ext->display_queue_max_pending = 2;
	ext->display_queue_restart_on_drain = 0;
	ext->heavy_deferred_flip = 1;
	ext->async_midframe_flush = 1;
	ext->finish_deferred = 0;
	ext->flush_deferred = 1;
	ext->flush_on_fbchange = 1;
	ext->multistate_kicks = 1;
	ext->hybrid_kicks = 0;
	ext->clear_merge = 1;
	ext->background_object = 1;
	ext->zls_mode = 4;
	ext->legacy_depth_rule = 0;
	ext->frame_bundle_cache = 1;
	ext->overlap_submit = 1;
	ext->state_epoch_fast_path = 1;
	ext->pds_dedupe = 1;
	ext->strip_merge = 1;
	ext->threaded_staging = 1;
	ext->persistent_index = 1;
	ext->persistent_index_first = 1;
	ext->client_stage_cache = 0;
	ext->client_span_compact = 1;
	ext->slc_flush = 0;
}

} // extern "C"
