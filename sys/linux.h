// linux.h - Linux system calls this kernel needs beside the SDK's (sdk/sys/linux.h): a thread's priority, a file mapped
// for reading, the free RAM, whether this is a WSL virtual machine. Header only, included only from the Linux side of an
// #ifdef _WIN32 pair.
#pragma once
#ifndef __linux__
#error "sys/linux.h is for the Linux build only"
#endif

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <semaphore>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include "names.h"
#include "sdk/sys/linux.h"

namespace fp4::sys {

// The calling thread before others (THREAD_PRIORITY_HIGHEST's job): a nice value of -5 for this thread alone, which a
// process may ask for only with CAP_SYS_NICE or a raised RLIMIT_NICE. Refused, the thread keeps its
// priority, which costs speed only on a machine busy with other work. No real-time class: threads that spin would
// lock everything else out of their cores.
inline void raise_thread() noexcept { (void)setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), -5); }

// A whole file mapped for reading (CreateFileMapping and MapViewOfFile). The mapping outlives the descriptor.
class MappedFile {
public:
    const uint8_t* base = nullptr;

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() {
        if (base) munmap(const_cast<uint8_t*>(base), size_);
    }
    // False when it cannot be opened or mapped (errno says why).
    bool open(const std::filesystem::path& p) noexcept {
        const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st {};
        void* m = MAP_FAILED;
        if (fstat(fd, &st) == 0 && st.st_size > 0) m = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        size_ = static_cast<size_t>(st.st_size);
        base = static_cast<const uint8_t*>(m);
        madvise(m, size_, MADV_SEQUENTIAL);   // read ahead further: a load goes through each shard once
        return true;
    }

private:
    size_t size_ = 0;
};

// Brings a part of a mapped file into memory before the caller goes through it, by whole blocks and at most four at a
// time. Threads that meet the pages one by one instead get in each other's way in the kernel: 4.8 GB not in the page
// cache take 20 threads 1.1 s and 22 s of the cores' time, and 4 this way 0.4 s and 0.8 s; right after WSL's start a
// whole load can take over 80 s without it. What is there already is only mapped. A kernel before 5.14 refuses: then
// the pages come one by one.
inline void read_in(const void* p, size_t bytes) noexcept {
    static std::counting_semaphore<4> at_once(4);
    static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    if (bytes == 0) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(page - 1), b = reinterpret_cast<uintptr_t>(p) + bytes;
    at_once.acquire();
    (void)madvise(reinterpret_cast<void*>(a), b - a, 22);   // MADV_POPULATE_READ, which older headers do not name
    at_once.release();
}

// The RAM the kernel can hand out without swapping (/proc/meminfo MemAvailable: free pages and the page cache it would
// give back), in bytes; 0 when it cannot be read.
inline uint64_t ram_available() noexcept {
    std::FILE* f = std::fopen("/proc/meminfo", "re");
    if (!f) return 0;
    char line[128];
    unsigned long long kib = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %llu", &kib) == 1) break;
    std::fclose(f);
    return static_cast<uint64_t>(kib) * 1024;
}
// Whether this is a WSL virtual machine: the GPU is then the Windows host's, reached through this device.
inline bool under_wsl() noexcept { return access("/dev/dxg", F_OK) == 0; }

}  // namespace fp4::sys
