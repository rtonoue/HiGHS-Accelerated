/** @file HighsProcessMemory.h
 *  Current memory use of the entire process, including other models and threads.
 */
#ifndef UTIL_HIGHS_PROCESS_MEMORY_H_
#define UTIL_HIGHS_PROCESS_MEMORY_H_

#include <cstdint>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#elif defined(__APPLE__) && defined(__MACH__)
#include <mach/mach.h>
#endif

namespace highs_memory {

// Zero means the sample was unavailable. Call only for an enabled limit.
inline std::uint64_t processBytes() {
#if defined(_WIN32) && PSAPI_VERSION >= 2
  // Private commit includes paged-out memory. PSAPI v2 uses Kernel32.
  PROCESS_MEMORY_COUNTERS_EX info = {};
  info.cb = sizeof(info);
  if (!GetProcessMemoryInfo(GetCurrentProcess(),
                            reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&info),
                            info.cb))
    return 0;
  return info.PrivateUsage;
#elif defined(__linux__)
  // statm field 2 is approximate current RSS in pages, including shared pages.
  // Use a stack buffer to keep sampling possible under memory pressure.
  const int fd = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
  if (fd < 0) return 0;
  char buf[128];
  const ssize_t n = read(fd, buf, sizeof(buf) - 1);
  close(fd);
  if (n <= 0) return 0;
  buf[n] = '\0';
  unsigned long long pages;
  char separator;
  if (std::sscanf(buf, "%*s %llu%c", &pages, &separator) != 2 ||
      separator != ' ')
    return 0;
  const long page_size = sysconf(_SC_PAGESIZE);
  if (page_size <= 0 || pages > UINT64_MAX / page_size) return 0;
  return pages * page_size;
#elif defined(__APPLE__) && defined(__MACH__)
  // Current resident bytes, including shared mappings.
  mach_task_basic_info_data_t info = {};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    return 0;
  return info.resident_size;
#else
  return 0;
#endif
}

}  // namespace highs_memory

#endif  // UTIL_HIGHS_PROCESS_MEMORY_H_
