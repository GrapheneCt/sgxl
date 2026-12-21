/*
 * sgxl_test_options.h - test-only adapter from ux0:data test flag files to the
 * public SgxlOptions / SgxlOptionsExt structures.
 *
 * The sgxl library itself does not read any runtime flag file: every behavior is configured
 * through sgxlInitOptions()/sgxlInitOptionsExt() and sgxlConfigure() (or vglSetSgxlOptions()
 * for the VGL compatibility layer). The hardware harness and test apps keep using their
 * ux0:data flag files as test selectors; this header translates the library-facing
 * flags into the public option structs before initialization, so tests and goldens
 * exercise the same behavior.
 *
 * App-only selectors (sample/dump/mode flags, heap_opts.txt, initpools.txt, ab_reps.dat,
 * cpu_load_* etc.) are NOT handled here; the test apps read those directly.
 *
 * Header-only C++ (compiled into every test app that includes it). Guarded by test project
 * definitions; the real-VitaGL port harness does not compile the SGXL-specific parts.
 */

#ifndef SGXL_TEST_OPTIONS_H
#define SGXL_TEST_OPTIONS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sgxl/sgxl_core.h>

#ifdef SGXL_OPTION_VGL_COMPAT
#include <vitaGL.h>
#endif

namespace sgt
{

inline size_t sgxlTestReadFlag(const char *name, char *out, size_t outSize)
{
	if (out == 0 || outSize == 0)
	{
		return 0;
	}
	out[0] = 0;
	char path[64];
	snprintf(path, sizeof(path), "ux0:data/%s", name);
	FILE *file = fopen(path, "rb");
	if (file == 0)
	{
		return 0;
	}
	const size_t count = fread(out, 1, outSize - 1u, file);
	fclose(file);
	out[count] = 0;
	return count;
}

inline bool sgxlTestFlagExists(const char *name)
{
	char path[64];
	snprintf(path, sizeof(path), "ux0:data/%s", name);
	FILE *file = fopen(path, "rb");
	if (file != 0)
	{
		fclose(file);
		return true;
	}
	return false;
}

// Default-on flag helper: present with content 0/n/N/f/F/o/O disables; absent or other
// content keeps the default.
inline bool sgxlTestFlagDisables(const char *name)
{
	char text[32];
	const size_t count = sgxlTestReadFlag(name, text, sizeof(text));
	if (count == 0u)
	{
		return false;
	}
	const char c = text[0];
	return c == '0' || c == 'n' || c == 'N' || c == 'f' || c == 'F' || c == 'o' || c == 'O';
}

inline bool sgxlTestFlagContentZero(const char *name)
{
	char text[8];
	const size_t count = sgxlTestReadFlag(name, text, sizeof(text));
	return count > 0u && (text[0] == '0' || text[0] == 'n' || text[0] == 'N');
}

inline int sgxlTestReadIntFlag(const char *name, int fallback)
{
	char text[32];
	if (sgxlTestReadFlag(name, text, sizeof(text)) == 0u)
	{
		return fallback;
	}
	char *end = 0;
	const long value = strtol(text, &end, 0);
	if (end == text)
	{
		return fallback;
	}
	return (int)value;
}

// Reads "level=<...>" from ux0:data/sgxl_log.txt into SgxlOptionsExt::log_level.
// Per-file rules are configured through the API (sgxlSetLogLevelFile()).
inline void sgxlTestReadLogLevel(SgxlOptionsExt *ext)
{
	char text[512];
	if (sgxlTestReadFlag("sgxl_log.txt", text, sizeof(text)) == 0u)
	{
		return;
	}
	char *line = text;
	while (line != 0 && *line != 0)
	{
		char *next = strchr(line, '\n');
		if (next != 0)
		{
			*next = 0;
			next++;
		}
		char *cursor = line;
		while (*cursor == ' ' || *cursor == '\t' || *cursor == '\r') { cursor++; }
		char *eq = strchr(cursor, '=');
		if (eq != 0)
		{
			*eq = 0;
			if (strcmp(cursor, "level") == 0)
			{
				const char *v = eq + 1;
				while (*v == ' ' || *v == '\t') { v++; }
				if (strcmp(v, "trace") == 0) { ext->log_level = 0; }
				else if (strcmp(v, "debug") == 0) { ext->log_level = 1; }
				else if (strcmp(v, "info") == 0) { ext->log_level = 2; }
				else if (strcmp(v, "warn") == 0 || strcmp(v, "warning") == 0) { ext->log_level = 3; }
				else if (strcmp(v, "error") == 0) { ext->log_level = 4; }
				else if (strcmp(v, "silent") == 0) { ext->log_level = 5; }
			}
		}
		line = next;
	}
}

// Translate the library flag files into the public option structs. The caller has
// already default-initialised both structs with sgxlInitOptions()/sgxlInitOptionsExt().
inline void readLegacyLibraryOptions(SgxlOptions *options, SgxlOptionsExt *ext)
{
	if (options == 0 || ext == 0)
	{
		return;
	}

	// ---- SgxlOptions: end-user feature switches ----
	if (sgxlTestFlagExists("sgxl_wvp_gpu.txt")) { options->ffp_wvp_gpu = 1; }
	if (sgxlTestFlagExists("sgxl_fixed_pvr.txt")) { options->fixed_pvr_attributes = 1; }
	if (sgxlTestFlagExists("sgxl_depth_force_store.txt")) { options->force_depth_store = 1; }
	if (sgxlTestFlagExists("sgxl_shacccg_ext_off.txt")) { options->disable_shacccg_ext = 1; }
	{
		// Frame staging override: maps to the general frame staging budget.
		const int mb = sgxlTestReadIntFlag("sgxl_probe_staging_mb.dat", 0);
		if (mb >= 1 && mb <= 32)
		{
			options->frame_staging_size = mb * 1024 * 1024;
		}
	}

	// ---- SgxlOptionsExt: diagnostics / dumps ----
	{
		// Presence enables; empty/any non-off content enables; an explicit 0/n/N disables.
		if (sgxlTestFlagExists("sgxl_kick_debug.txt")) { ext->kick_debug = 1; }
		if (sgxlTestFlagExists("sgxl_displayqueue_debug.txt")) { ext->display_queue_debug = 1; }
		if (sgxlTestFlagExists("sgxl_log_pools.txt")) { ext->log_vgl_init = 1; }
		if (sgxlTestFlagExists("sgxl_kickdump_flag.txt")) { ext->dump_kicks = 1; }
		if (sgxlTestFlagExists("sgxl_bundle_flag.txt")) { ext->dump_bundle = 1; }
		if (sgxlTestFlagExists("sgxl_gxpdump.txt")) { ext->dump_gxp = 1; }
		if (sgxlTestFlagExists("sgxl_cube_dump.txt")) { ext->dump_cube = 1; }
		if (sgxlTestFlagExists("sgxl_texture_dump.txt")) { ext->dump_textures = 1; }
		if (sgxlTestFlagExists("sgxl_cpu_mipgen.txt")) { ext->cpu_mipgen = 1; }
		if (sgxlTestFlagExists("sgxl_cpu_texupload.txt")) { ext->cpu_texupload = 1; }
		if (sgxlTestFlagExists("sgxl_cache_debug.txt") && !sgxlTestFlagContentZero("sgxl_cache_debug.txt"))
		{
			ext->cache_debug = 1;
		}
	}
	sgxlTestReadLogLevel(ext);

	// ---- SgxlOptionsExt: advanced / compatibility ----
	if (sgxlTestFlagExists("sgxl_force_msaa.txt"))
	{
		const int mode = sgxlTestReadIntFlag("sgxl_force_msaa.txt", -1);
		if (mode >= 0 && mode <= 2) { ext->override_msaa_mode = mode; }
	}
	if (sgxlTestFlagExists("sgxl_no_present.txt")) { ext->skip_present = 1; }
	if (sgxlTestFlagExists("sgxl_texture_heap_nc.txt")) { ext->texture_heap_nc = 1; }
	{
		char text[16];
		if (sgxlTestReadFlag("sgxl_force_copy_path.txt", text, sizeof(text)) > 0u)
		{
			if (text[0] == 'c' || text[0] == 'C') { ext->force_copy_path = 1; }
			else if (text[0] == 'd' || text[0] == 'D') { ext->force_copy_path = 2; }
			else if (text[0] == 'p' || text[0] == 'P') { ext->force_copy_path = 3; }
		}
	}
	{
		char text[16];
		if (sgxlTestReadFlag("sgxl_heap_spill_test.txt", text, sizeof(text)) > 0u)
		{
			const int skip = (text[0] >= '0' && text[0] <= '9') ? (text[0] - '0') : 1;
			if (skip >= 0 && skip <= 2) { ext->heap_spill_skip = skip; }
		}
	}
	if (sgxlTestFlagExists("sgxl_extra_kickflags.txt"))
	{
		char text[32];
		if (sgxlTestReadFlag("sgxl_extra_kickflags.txt", text, sizeof(text)) > 0u)
		{
			ext->extra_kick_flags = (int32_t)strtoul(text, 0, 0);
		}
	}

	// ---- Display / present policy ----
	if (sgxlTestFlagExists("sgxl_perf_pipeline.txt") && sgxlTestFlagDisables("sgxl_perf_pipeline.txt"))
	{
		ext->pipelined_present = 0;
	}
	if (sgxlTestFlagExists("sgxl_display_queue_off.txt")) { ext->display_queue_off = 1; }
	if (sgxlTestFlagExists("sgxl_display_queue_restart_on_drain.txt"))
	{
		ext->display_queue_restart_on_drain = 1;
	}
	{
		const int pending = sgxlTestReadIntFlag("sgxl_display_queue_max_pending.dat", 0);
		if (pending >= 1 && pending <= 4) { ext->display_queue_max_pending = pending; }
	}
	if (sgxlTestFlagExists("sgxl_perf_heavy_deferred.txt") && sgxlTestFlagDisables("sgxl_perf_heavy_deferred.txt"))
	{
		ext->heavy_deferred_flip = 0;
	}
	if (sgxlTestFlagExists("sgxl_perf_blit_async.txt") && sgxlTestFlagDisables("sgxl_perf_blit_async.txt"))
	{
		ext->async_midframe_flush = 0;
	}
	if (sgxlTestFlagExists("sgxl_finish_deferred.txt")) { ext->finish_deferred = 1; }
	if (sgxlTestFlagExists("sgxl_no_flush_deferred.txt")) { ext->flush_deferred = 0; }
	if (sgxlTestFlagExists("sgxl_no_flush_on_fbchange.txt")) { ext->flush_on_fbchange = 0; }

	// ---- Kick / cache / optimization controls ----
	if (sgxlTestFlagExists("sgxl_nomultistate.txt")) { ext->multistate_kicks = 0; }
	if (sgxlTestFlagExists("sgxl_hybrid_kicks.txt")) { ext->hybrid_kicks = 1; }
	if (sgxlTestFlagExists("sgxl_no_clear_merge.txt")) { ext->clear_merge = 0; }
	if (sgxlTestFlagExists("sgxl_perf_no_bg.txt")) { ext->background_object = 0; }
	if (sgxlTestFlagExists("sgxl_perf_legacy_depth.txt")) { ext->legacy_depth_rule = 1; }
	if (sgxlTestFlagExists("sgxl_slcflush.txt")) { ext->slc_flush = 1; }
	if (sgxlTestFlagExists("sgxl_bundle_cache.txt") && sgxlTestFlagDisables("sgxl_bundle_cache.txt"))
	{
		ext->frame_bundle_cache = 0;
	}
	if (sgxlTestFlagExists("sgxl_overlap_submit.txt") && sgxlTestFlagDisables("sgxl_overlap_submit.txt"))
	{
		ext->overlap_submit = 0;
	}
	if (sgxlTestFlagExists("sgxl_client_cache.txt") && !sgxlTestFlagDisables("sgxl_client_cache.txt"))
	{
		ext->client_stage_cache = 1;
	}
	if (sgxlTestFlagExists("sgxl_no_state_epoch.txt")) { ext->state_epoch_fast_path = 0; }
	if (sgxlTestFlagExists("sgxl_no_pds_dedupe.txt")) { ext->pds_dedupe = 0; }
	if (sgxlTestFlagExists("sgxl_no_strip_merge.dat")) { ext->strip_merge = 0; }
	if (sgxlTestFlagExists("sgxl_no_thread_copy.dat")) { ext->threaded_staging = 0; }
	if (sgxlTestFlagExists("sgxl_persistent_index.txt") && sgxlTestFlagContentZero("sgxl_persistent_index.txt"))
	{
		ext->persistent_index = 0;
	}
	if (sgxlTestFlagExists("sgxl_persistent_index_first.txt") && sgxlTestFlagContentZero("sgxl_persistent_index_first.txt"))
	{
		ext->persistent_index_first = 0;
	}
	if (sgxlTestFlagExists("sgxl_client_span_compact.txt") && sgxlTestFlagContentZero("sgxl_client_span_compact.txt"))
	{
		ext->client_span_compact = 0;
	}
	{
		// ZLS mode: 0 legacy force, 1 no force-store, 2 no force-load, 3 lazy/both, 4 auto.
		char text[32];
		if (sgxlTestReadFlag("sgxl_perf_zls.txt", text, sizeof(text)) > 0u)
		{
			if (strstr(text, "lazy") != 0 || strstr(text, "both") != 0) { ext->zls_mode = 3; }
			else if (strstr(text, "store") != 0) { ext->zls_mode = 1; }
			else if (strstr(text, "load") != 0) { ext->zls_mode = 2; }
			else
			{
				const long value = strtol(text, 0, 0);
				if (value >= 0 && value <= 3) { ext->zls_mode = (int32_t)value; }
			}
		}
		else if (sgxlTestFlagExists("sgxl_perf_zls.txt"))
		{
			ext->zls_mode = 1; // empty file selects mode 1
		}
	}
}

// Apply the legacy flags through the VGL compatibility layer. Must run before the first
// vglInit*(); vglInit* arguments still override display size, MSAA, the immediate-mode
// buffer initial size and the pool budgets.
inline void applyLegacyLibraryOptions()
{
#ifdef SGXL_OPTION_VGL_COMPAT
	SgxlOptions options;
	SgxlOptionsExt ext;
	sgxlInitOptions(&options);
	sgxlInitOptionsExt(&ext);
	readLegacyLibraryOptions(&options, &ext);
	vglSetSgxlOptions(&options, &ext);
#endif
}

} // namespace sgt

#endif // SGXL_TEST_OPTIONS_H
