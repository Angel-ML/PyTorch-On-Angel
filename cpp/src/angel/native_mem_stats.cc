#include <angel/native_mem_stats.h>

#include <sys/types.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

// glibc's mallinfo2 returns 64-bit counters (mallinfo's int fields wrap at
// ~2 GiB which is the entire point of monitoring). It exists in glibc >= 2.33.
#if defined(__GLIBC__) && __GLIBC__ > 2 || (defined(__GLIBC__) && __GLIBC__ == 2 && __GLIBC_MINOR__ >= 33)
#include <malloc.h>
#define ANGEL_HAS_MALLINFO2 1
#elif defined(__GLIBC__)
// Older glibc: fall back to the legacy 32-bit mallinfo (still better than
// nothing — RSS and VmHWM are the primary indicators anyway).
#include <malloc.h>
#define ANGEL_HAS_MALLINFO2 0
#endif

namespace angel {

namespace {

// Append `key=value;` to `out`. Caller controls separators so the resulting
// blob is parseable by `awk -F';'`.
template <typename T>
inline void appendKv(std::string &out, const char *key, T value) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%lld",
                static_cast<long long>(value));
  out.append(key);
  out.push_back('=');
  out.append(buf);
  out.push_back(';');
}

// Parse `/proc/self/status` for VmRSS / VmHWM / VmSize / VmData / VmPeak.
// Each entry is in kB, append in raw kB to keep the snapshot size small.
void appendProcStatus(std::string &out) {
  std::ifstream f("/proc/self/status");
  if (!f.is_open()) return;
  std::string line;
  line.reserve(256);
  while (std::getline(f, line)) {
    auto match = [&](const char *key, const char *outKey) -> bool {
      const size_t klen = std::char_traits<char>::length(key);
      if (line.compare(0, klen, key) != 0) return false;
      size_t i = klen;
      while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) i++;
      long long value = 0;
      while (i < line.size() && line[i] >= '0' && line[i] <= '9') {
        value = value * 10 + (line[i] - '0');
        i++;
      }
      appendKv(out, outKey, value);
      return true;
    };
    if (match("VmRSS:",  "VmRSSKb"))  continue;
    if (match("VmHWM:",  "VmHWMKb"))  continue;
    if (match("VmSize:", "VmSizeKb")) continue;
    if (match("VmData:", "VmDataKb")) continue;
    if (match("VmPeak:", "VmPeakKb")) continue;
    if (match("VmSwap:", "VmSwapKb")) continue;
  }
}

inline long long parseEnvLL(const char *key, long long defaultVal) {
  const char *raw = std::getenv(key);
  if (raw == nullptr || *raw == '\0') return defaultVal;
  char *end = nullptr;
  long long v = std::strtoll(raw, &end, 10);
  if (end == raw) return defaultVal;
  return v;
}

inline bool parseEnvBool(const char *key, bool defaultVal) {
  const char *raw = std::getenv(key);
  if (raw == nullptr || *raw == '\0') return defaultVal;
  if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 || std::strcmp(raw, "TRUE") == 0) return true;
  if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 || std::strcmp(raw, "FALSE") == 0) return false;
  return defaultVal;
}

long long readVmRssKb() {
  std::ifstream f("/proc/self/status");
  if (!f.is_open()) return -1;
  std::string line;
  while (std::getline(f, line)) {
    if (line.compare(0, 6, "VmRSS:") != 0) continue;
    size_t i = 6;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) i++;
    long long value = 0;
    while (i < line.size() && line[i] >= '0' && line[i] <= '9') {
      value = value * 10 + (line[i] - '0');
      i++;
    }
    return value;
  }
  return -1;
}

// Append glibc mallinfo totals. This is the "C++ heap" view — distinct from
// JVM heap (which the Java side already exports via java.lang.Runtime). When
// the two diverge (e.g. RSS keeps growing while JVM heap is steady), the
// suspect is libtorch / unsafe.allocateMemory / Eigen, all of which go
// through glibc malloc.
void appendMallinfo(std::string &out) {
#if defined(__GLIBC__)
#if ANGEL_HAS_MALLINFO2
  struct mallinfo2 mi = mallinfo2();
  appendKv(out, "MallocArena",      mi.arena);
  appendKv(out, "MallocMmap",       mi.hblkhd);
  appendKv(out, "MallocInUse",      mi.uordblks);
  appendKv(out, "MallocFreeInArena", mi.fordblks);
  appendKv(out, "MallocBlocks",     mi.hblks);
#else
  struct mallinfo mi = mallinfo();
  appendKv(out, "MallocArenaLow32",      static_cast<long long>(static_cast<unsigned int>(mi.arena)));
  appendKv(out, "MallocMmapLow32",       static_cast<long long>(static_cast<unsigned int>(mi.hblkhd)));
  appendKv(out, "MallocInUseLow32",      static_cast<long long>(static_cast<unsigned int>(mi.uordblks)));
  appendKv(out, "MallocFreeInArenaLow32", static_cast<long long>(static_cast<unsigned int>(mi.fordblks)));
#endif
#else
  (void) out;
#endif
}

// NOTE: Extended device allocator stats are intentionally omitted here to
// keep this monitor lightweight and dependency-free. If richer allocator
// metrics are needed later, they can be added in a separate optional module.


// Append a millisecond-precision timestamp prefix so the line is sortable
// without needing the surrounding logger metadata.
void appendTimestamp(std::string &out) {
  using namespace std::chrono;
  auto now = system_clock::now();
  auto ms = duration_cast<milliseconds>(now.time_since_epoch()).count();
  char buf[32];
  std::snprintf(buf, sizeof(buf), "ts=%lld;", static_cast<long long>(ms));
  out.append(buf);
}

}  // namespace

std::string nativeMemStats() {
  std::string out;
  out.reserve(1024);

  appendTimestamp(out);
  appendKv(out, "pid", static_cast<long long>(::getpid()));
  appendProcStatus(out);
  appendMallinfo(out);

  // Trim trailing ';' so the line is easier to grep / split.
  if (!out.empty() && out.back() == ';') out.pop_back();
  return out;
}

bool maybeMallocTrimOnHighRss() {
#if defined(__GLIBC__)
  static const bool enabled = parseEnvBool("ANGEL_NATIVE_TRIM_ENABLE", false);
  if (!enabled) return false;

  static const long long thresholdMb = parseEnvLL("ANGEL_NATIVE_TRIM_RSS_MB", 0);
  if (thresholdMb <= 0) return false;

  static const long long thresholdKb = thresholdMb * 1024;
  static const long long intervalMs = parseEnvLL("ANGEL_NATIVE_TRIM_INTERVAL_MS", 30000);
  static const long long logEvery = parseEnvLL("ANGEL_NATIVE_TRIM_LOG_EVERY", 20);

  const long long rssKb = readVmRssKb();
  if (rssKb < 0 || rssKb < thresholdKb) return false;

  using namespace std::chrono;
  const long long nowMs = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
  static std::atomic<long long> lastTrimMs(0);
  static std::atomic<long long> trimCount(0);

  long long last = lastTrimMs.load(std::memory_order_relaxed);
  if (intervalMs > 0 && nowMs - last < intervalMs) return false;
  if (!lastTrimMs.compare_exchange_strong(last, nowMs, std::memory_order_relaxed)) return false;

  const int rc = ::malloc_trim(0);
  const long long cnt = trimCount.fetch_add(1, std::memory_order_relaxed) + 1;
  if (logEvery > 0 && (cnt == 1 || cnt % logEvery == 0 || rc == 0)) {
    std::cerr << "[NativeMemMonitor][trim] rssKb=" << rssKb
              << ", thresholdKb=" << thresholdKb
              << ", rc=" << rc
              << ", count=" << cnt
              << ", intervalMs=" << intervalMs
              << std::endl;
  }
  return true;
#else
  return false;
#endif
}

}  // namespace angel
