#ifndef ANGEL_NATIVE_MEM_STATS_H
#define ANGEL_NATIVE_MEM_STATS_H

#include <string>

namespace angel {

// Lightweight native memory snapshot for the current process.
//
// The returned string is a single-line `key=value;...` blob designed to be
// written verbatim to a log file by the Java side every N seconds. It does
// NOT dump the full process image — only aggregate counters such as RSS,
// VmHWM, glibc `mallinfo` totals, and PyTorch caching allocator stats. The
// payload is bounded to a few hundred bytes per call, so storage cost stays
// negligible even at 1Hz sampling.
//
// Counters are best-effort: missing sources (e.g. `/proc/self/status` on
// non-Linux, or libtorch built without CUDA) are silently skipped instead of
// failing the whole snapshot.
std::string nativeMemStats();

// Best-effort glibc trim hook: when enabled and current VmRSS exceeds the
// configured threshold, call `malloc_trim(0)` at most once per interval.
// Returns true when trim is actually executed.
bool maybeMallocTrimOnHighRss();

}  // namespace angel

#endif  // ANGEL_NATIVE_MEM_STATS_H
