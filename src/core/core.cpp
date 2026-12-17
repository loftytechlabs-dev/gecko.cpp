#include "gecko/core.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <fstream>
#include <sys/sysinfo.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace gecko {

namespace {
std::atomic<int> g_log_level{static_cast<int>(LogLevel::Warn)};
std::mutex g_log_mutex;

const char* level_str(LogLevel lvl) {
  switch (lvl) {
    case LogLevel::Debug: return "DEBUG";
    case LogLevel::Info: return "INFO";
    case LogLevel::Warn: return "WARN";
    case LogLevel::Error: return "ERROR";
  }
  return "INFO";
}
}  // namespace

void set_log_level(LogLevel level) noexcept {
  g_log_level.store(static_cast<int>(level), std::memory_order_relaxed);
}

LogLevel get_log_level() noexcept {
  return static_cast<LogLevel>(g_log_level.load(std::memory_order_relaxed));
}

void log_msg(LogLevel level, const char* component, const std::string& message) {
  if (static_cast<int>(level) < g_log_level.load(std::memory_order_relaxed)) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_log_mutex);
  std::cerr << "[gecko][" << level_str(level) << "][" << (component ? component : "core")
            << "] " << message << "\n";
}

double now_ms() {
  using clock = std::chrono::steady_clock;
  static const auto t0 = clock::now();
  return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

CpuFeatures detect_cpu_features() {
  CpuFeatures info;
  unsigned int cores = std::thread::hardware_concurrency();
  info.logical_cores = cores > 0 ? cores : 1;

#if defined(__aarch64__) || defined(_M_ARM64)
  info.arch = "arm64";
  info.neon = true;
#if defined(__APPLE__)
  char brand[256] = {};
  size_t sz = sizeof(brand);
  if (sysctlbyname("machdep.cpu.brand_string", brand, &sz, nullptr, 0) == 0) {
    info.brand = brand;
  }
  uint64_t mem = 0;
  size_t msz = sizeof(mem);
  if (sysctlbyname("hw.memsize", &mem, &msz, nullptr, 0) == 0) {
    info.total_ram_bytes = mem;
  }
  int dotprod = 0;
  size_t dsz = sizeof(dotprod);
  if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &dotprod, &dsz, nullptr, 0) == 0) {
    info.dotprod = (dotprod == 1);
  }
#endif
#elif defined(__x86_64__) || defined(_M_X64)
  info.arch = "x86_64";
  int cpu0[4] = {};
#if defined(_MSC_VER)
  __cpuid(cpu0, 0);
#else
  __cpuid(0, cpu0[0], cpu0[1], cpu0[2], cpu0[3]);
#endif
  int max_leaf = cpu0[0];

  char brand[49] = {};
  int ext0[4] = {};
#if defined(_MSC_VER)
  __cpuid(ext0, 0x80000000);
#else
  __cpuid(0x80000000, ext0[0], ext0[1], ext0[2], ext0[3]);
#endif
  if (static_cast<uint32_t>(ext0[0]) >= 0x80000004u) {
    int b[3][4] = {};
    for (int i = 0; i < 3; ++i) {
#if defined(_MSC_VER)
      __cpuid(b[i], 0x80000002 + i);
#else
      __cpuid(0x80000002 + i, b[i][0], b[i][1], b[i][2], b[i][3]);
#endif
    }
    std::memcpy(brand, b, 48);
    brand[48] = '\0';
    info.brand = brand;
  }

  if (max_leaf >= 1) {
    int leaf1[4] = {};
#if defined(_MSC_VER)
    __cpuidex(leaf1, 1, 0);
#else
    __cpuid_count(1, 0, leaf1[0], leaf1[1], leaf1[2], leaf1[3]);
#endif
    bool osxsave = (leaf1[2] & (1 << 27)) != 0;
    bool avx_hw = (leaf1[2] & (1 << 28)) != 0;
    info.fma = (leaf1[2] & (1 << 12)) != 0;
    info.f16c = (leaf1[2] & (1 << 29)) != 0;

    bool os_avx_ok = false;
    if (osxsave && avx_hw) {
#if defined(_MSC_VER)
      uint64_t xcr0 = _xgetbv(0);
#else
      uint32_t eax = 0, edx = 0;
      __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
      uint64_t xcr0 = (static_cast<uint64_t>(edx) << 32) | eax;
#endif
      os_avx_ok = (xcr0 & 0x6) == 0x6;
    }

    if (os_avx_ok && max_leaf >= 7) {
      int leaf7[4] = {};
#if defined(_MSC_VER)
      __cpuidex(leaf7, 7, 0);
#else
      __cpuid_count(7, 0, leaf7[0], leaf7[1], leaf7[2], leaf7[3]);
#endif
      info.avx2 = (leaf7[1] & (1 << 5)) != 0;
      info.avx512f = (leaf7[1] & (1 << 16)) != 0;
    }
  }
#endif

#if defined(__APPLE__)
  if (info.total_ram_bytes == 0) {
    uint64_t mem = 0;
    size_t msz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &msz, nullptr, 0) == 0) {
      info.total_ram_bytes = mem;
    }
  }
  if (info.brand.empty()) {
    char brand[256] = {};
    size_t sz = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string", brand, &sz, nullptr, 0) == 0) {
      info.brand = brand;
    }
  }
#elif defined(__linux__)
  struct sysinfo si {};
  if (sysinfo(&si) == 0) {
    info.total_ram_bytes = static_cast<uint64_t>(si.totalram) * si.mem_unit;
  }
#elif defined(_WIN32)
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    info.total_ram_bytes = ms.ullTotalPhys;
  }
#endif

  return info;
}

uint64_t current_process_rss_bytes() {
#if defined(__APPLE__)
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return static_cast<uint64_t>(info.resident_size);
  }
  return 0;
#elif defined(__linux__)
  std::ifstream ifs("/proc/self/statm");
  uint64_t size = 0, resident = 0;
  if (ifs >> size >> resident) {
    return resident * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  }
  return 0;
#elif defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
    return static_cast<uint64_t>(pmc.WorkingSetSize);
  }
  return 0;
#else
  return 0;
#endif
}

}  // namespace gecko
