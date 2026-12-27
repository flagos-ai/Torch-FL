#pragma once
// Generic loader/runner for prebuilt S600 "superkernel" task directories
// (image.bin + blob.bin + meta.txt [+ bufnames.json]), as emitted by
// s600-ops `build_super_model.py` / `tests/test_tae_real_layer.c`.
//
// A supertask is a single s600_kernel_t whose image embeds a whole sequence of
// TAE/VPU/ACU segments; all buffer addresses and scale/rodata patches are
// already baked into the image+blob, so the runtime only needs the meta
// buffer table (idx,size,usage), the patch/reloc lists and a pointer array
// ordered by buffer index.  This header is the FD-side binding surface:
//   SuperLoad(dir)            parse + read image/blob/meta/bufnames
//   SuperBuf* / SuperFindBuf  inspect the meta buffer table by name
//   SuperRun(k, devs, &us)    s600_run_ext_ex(ctx, &kern, devs, slots, ...)
//   SuperSelfTest(dir, ...)   allocate buffers, load in_<idx>.bin, run and
//                             compare against the out_<idx>.bin oracle
//
// Directory convention for multi-layer FD integration (FLAGOS_S600_SUPER_DIR):
//   root/meta.txt                  -> single-layer directory
//   otherwise SuperLayerDir(root,l) probes root/layer_<l>, root/layer<l>,
//   root/layer_%02d, root/L<l>, root/<l> in that order.
#include "s600_runtime.h"
#include <cstdint>
#include <string>
#include <vector>

namespace flagos::bpu::s600 {

struct SuperKernel;

// Parse <dir>/meta.txt, image.bin, blob.bin and optional bufnames.json.
// Returns nullptr and fills *err on failure.
FLAGOS_EXPORT SuperKernel* SuperLoad(const std::string& dir, std::string* err);
FLAGOS_EXPORT void SuperFree(SuperKernel* k);

FLAGOS_EXPORT const char* SuperName(const SuperKernel* k);
FLAGOS_EXPORT int SuperNumBufs(const SuperKernel* k);
FLAGOS_EXPORT int SuperSlotCount(const SuperKernel* k);  // max(buf.idx)+1
// i-th entry of meta.txt's buffer table (0..SuperNumBufs-1).
FLAGOS_EXPORT int SuperBufIndex(const SuperKernel* k, int i);
FLAGOS_EXPORT uint64_t SuperBufSize(const SuperKernel* k, int i);
FLAGOS_EXPORT int SuperBufUsage(const SuperKernel* k, int i);
FLAGOS_EXPORT const char* SuperBufName(const SuperKernel* k, int i);
FLAGOS_EXPORT int SuperFindBuf(const SuperKernel* k, const char* name);
FLAGOS_EXPORT int SuperNumPatches(const SuperKernel* k);
FLAGOS_EXPORT int SuperNumRelocs(const SuperKernel* k);

// Run the supertask.  `devs` must have SuperSlotCount() entries, indexed by
// the meta buffer index (same convention as test_tae_real_layer.c).  All
// buffers are cleaned before and invalidated after the call (all-buffers
// masks), matching the standalone test.  Returns 0 on success; time_us gets
// the s600_run_ext_ex device time when non-null.
FLAGOS_EXPORT int SuperRun(SuperKernel* k, void* const* devs, double* time_us);

// Run with explicit cache masks (bit i = buffer index i): bit in clean_mask
// => clean before run, bit in invalidate_mask => invalidate after run.  Pass
// both 0 when the caller manages BPU cacheability itself (e.g. cacheable
// buffers with explicit row-level flushes).
FLAGOS_EXPORT int SuperRunMasks(SuperKernel* k, void* const* devs,
                                uint64_t clean_mask, uint64_t invalidate_mask,
                                double* time_us);

// Async pipeline helpers (s600ops s600_stream*): enqueue several supertasks
// back-to-back and wait once.  Streams are per-context and single-threaded;
// do not mix synchronous SuperRun*/SuperRunMasks with an active stream (they
// drain pending async work).
FLAGOS_EXPORT void* SuperStreamCreate();
FLAGOS_EXPORT void SuperStreamDestroy(void* stream);
FLAGOS_EXPORT int SuperStreamSync(void* stream);
FLAGOS_EXPORT int SuperRunAsync(SuperKernel* k, void* const* devs,
                                uint64_t clean_mask, uint64_t invalidate_mask,
                                void* stream);
// Stream events (s600_event_*): record a point after enqueued work and wait
// for just that point (e.g. wait P' done while A1 is still running).
FLAGOS_EXPORT void* SuperEventCreate();
FLAGOS_EXPORT void SuperEventDestroy(void* ev);
FLAGOS_EXPORT int SuperEventRecord(void* ev, void* stream);
FLAGOS_EXPORT int SuperEventSync(void* ev);

// Self-contained validation: allocate BPU device buffers (at::kPrivateUse1),
// load <dir>/in_<idx>.bin for every meta buffer that has one, run `iters`
// times (refilling inputs between iterations), and compare the output buffers
// listed in outs.txt against <dir>/out_<idx>.bin.  Fills *out_ms (avg ms) and
// *out_info (human-readable summary).  Returns 0 when all comparisons match
// (or no oracle files are present), non-zero otherwise.
FLAGOS_EXPORT int SuperSelfTest(const std::string& dir, int iters,
                                double* out_ms, std::string* out_info);

// Resolve a layer directory under an FLAGOS_S600_SUPER_DIR root.  Layer < 0
// or a root that itself contains meta.txt returns `root`.
FLAGOS_EXPORT std::string SuperLayerDir(const std::string& root, int layer);

// Machine-readable probe of a loaded directory (for Python debugging):
// "name|image_len|blob_len|nbufs|npatches|nrelocs|slots" on the first line,
// then "buf <i> idx=<idx> size=<size> usage=<u> name=<name>" lines.
FLAGOS_EXPORT std::string SuperDescribe(const SuperKernel* k);

}  // namespace flagos::bpu::s600

// Plain-C shims (for ctypes test harnesses; not used by FD code).
extern "C" {
FLAGOS_EXPORT void* s600_super_load_c(const char* dir, char* err, int errlen);
FLAGOS_EXPORT void s600_super_free_c(void* k);
FLAGOS_EXPORT int s600_super_nbufs_c(const void* k);
FLAGOS_EXPORT int s600_super_slots_c(const void* k);
FLAGOS_EXPORT int s600_super_bufinfo_c(const void* k, int i, int* idx,
                                       unsigned long long* size, char* name,
                                       int namelen);
FLAGOS_EXPORT int s600_super_run_c(void* k, void* const* devs, double* us);
}
