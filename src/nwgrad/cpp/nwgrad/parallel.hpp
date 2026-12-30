#pragma once

#include <atomic>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#  include <sys/sysctl.h>
#endif
#if defined(__linux__)
#  include <sched.h>
#endif
#if defined(_WIN32)
// Lean and without the min/max macros, which would break every std::min / std::max in
// a TU that includes this header.  Both are restored to the includer's own setting.
#  if !defined(NOMINMAX)
#    define NOMINMAX
#    define NWGRAD_UNDEF_NOMINMAX
#  endif
#  if !defined(WIN32_LEAN_AND_MEAN)
#    define WIN32_LEAN_AND_MEAN
#    define NWGRAD_UNDEF_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  if defined(NWGRAD_UNDEF_NOMINMAX)
#    undef NOMINMAX
#    undef NWGRAD_UNDEF_NOMINMAX
#  endif
#  if defined(NWGRAD_UNDEF_LEAN_AND_MEAN)
#    undef WIN32_LEAN_AND_MEAN
#    undef NWGRAD_UNDEF_LEAN_AND_MEAN
#  endif

// The process affinity mask, when the machine has a single processor group (<= 64
// logical CPUs) — the only case GetProcessAffinityMask describes fully.  0 when it is
// unknown or there is more than one group.
inline DWORD_PTR nwgrad_win_affinity_mask() noexcept {
    if (GetActiveProcessorGroupCount() != 1) return 0;
    DWORD_PTR proc = 0, sys = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys)) return 0;
    return proc;
}
#endif

// The CPU ids this process may run on (Linux: its affinity mask, so taskset, cpusets
// and container pinning are respected, and ids need not be contiguous); empty when
// unknown, and always empty elsewhere.  Windows: the process affinity mask, on a
// machine with one processor group.
inline std::vector<int> allowed_cpus() noexcept {
    std::vector<int> ids;
#if defined(_WIN32)
    try {
        const DWORD_PTR mask = nwgrad_win_affinity_mask();
        for (int i = 0; i < static_cast<int>(8 * sizeof mask); ++i)
            if ((mask >> i) & 1) ids.push_back(i);
    } catch (...) {
        ids.clear();
    }
#elif defined(__linux__)
    try {
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int i = 0; i < CPU_SETSIZE; ++i)
                if (CPU_ISSET(i, &set)) ids.push_back(i);
    } catch (...) {
        ids.clear();
    }
#endif
    return ids;
}

// Number of PHYSICAL cores, or 0 if it cannot be determined.
//
// std::thread::hardware_concurrency() reports LOGICAL processors, and for this DP
// that is the wrong number.  The kernel is stall-bound, not compute-bound — perf
// counters show IPC collapsing 2.41 -> 0.38 at constant instruction count once the
// tables stop fitting cache — so two SMT siblings on one core halve each other's
// L1/L2 and both lose.  Measured on the human proteome (23.9 Gcells, sorted
// schedule, min of 4 runs with the thread list walked forward and reversed):
//
//   host        topology        optimum   physical   logical (hardware_concurrency)
//   spot-2      8 core, no SMT     8       1.000x     1.000x
//   solace      8 phys / 16 log    8       1.000x     1.125x
//   nighthaven  6 phys / 12 log    4       1.060x     1.439x
//   skynet(VM)  60 vCPU           45       1.045x     1.045x
//
// So physical count is within 6% of the measured optimum everywhere, while the
// logical count costs up to 44%.  It is NOT always exactly optimal — nighthaven
// peaks at 4 of its 6 cores, because a 2-channel desktop part saturates DRAM
// before it runs out of cores — but the remaining error sits on a plateau flat
// enough not to chase.  Auto-tuning was tried and rejected: probing the real
// kernel needs a multi-Gcell sample to stop favouring low thread counts, cost
// ~49s, and still only landed somewhere in the plateau.  Estimating from system
// info is worse: DIMM/channel data needs root, VMs fabricate the topology
// (skynet advertises 60 single-core sockets each with a private 16 MB L3), and
// nighthaven and solace are indistinguishable in every unprivileged field yet
// want 4 and 8 threads.  Callers who care can always pass n_threads explicitly.
inline int physical_cores() noexcept {
    try {
#if defined(__linux__)
        // Count distinct (package, core) pairs.  Unprivileged; absent in some
        // containers and on some VMs, in which case we fall through to 0.
        // Only CPUs in the affinity mask count: under `taskset -c 0` this is 1, not the
        // host's core count.
        std::set<std::pair<int, int>> cores;
        std::vector<int> ids = allowed_cpus();
        if (ids.empty())
            for (unsigned int i = 0; i < std::thread::hardware_concurrency(); ++i)
                ids.push_back(static_cast<int>(i));
        for (int i : ids) {
            const std::string base =
                "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/";
            std::ifstream pkg(base + "physical_package_id");
            std::ifstream core(base + "core_id");
            int p = 0, c = 0;
            if ((pkg >> p) && (core >> c)) cores.emplace(p, c);
        }
        if (!cores.empty()) return static_cast<int>(cores.size());
#elif defined(__APPLE__)
        int n = 0;
        size_t sz = sizeof(n);
        if (sysctlbyname("hw.physicalcpu", &n, &sz, nullptr, 0) == 0 && n > 0)
            return n;
#elif defined(_WIN32)
        // One RelationProcessorCore record per physical core; on a single-group machine
        // only cores with a logical CPU in the process affinity mask count (the Linux
        // branch's taskset rule, for `start /affinity`).
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len > 0 && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
            std::vector<unsigned char> buf(len);
            if (GetLogicalProcessorInformationEx(
                    RelationProcessorCore,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
                const DWORD_PTR mask = nwgrad_win_affinity_mask();
                int n = 0;
                for (DWORD off = 0; off < len;) {
                    const auto* rec =
                        reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                    if (rec->Size == 0) break;
                    if (rec->Relationship == RelationProcessorCore &&
                        (mask == 0 || (rec->Processor.GroupMask[0].Mask & mask) != 0))
                        ++n;
                    off += rec->Size;
                }
                if (n > 0) return n;
            }
        }
#endif
    } catch (...) {
        // Topology discovery must never be the thing that breaks a batch.
    }
    return 0;
}

// Physical cores (among the CPUs this process may use) if discoverable, else the
// allowed logical count, else hardware_concurrency(), else 1.  Computed once: a later
// change of affinity is not seen.
inline int default_thread_count() noexcept {
    static const int cached = [] {
        int p = physical_cores();
        if (p > 0) return p;
        const size_t allowed = allowed_cpus().size();
        if (allowed > 0) return static_cast<int>(allowed);
        unsigned int hw = std::thread::hardware_concurrency();
        return hw > 0 ? static_cast<int>(hw) : 1;
    }();
    return cached;
}

// Whether n_threads threads must share physical cores (hyperthreads): more threads than
// physical_cores(), computed once.  False where the topology is unknown.
inline bool threads_share_cores(int n_threads) noexcept {
    static const int p = physical_cores();
    return p > 0 && n_threads > p;
}

// Run `worker` on `n_threads` threads, one of which is the calling thread.
//
// An exception escaping a std::thread's callable calls std::terminate, which
// aborts the process with no diagnostic — from Python, the interpreter dies
// without a traceback.  The workers here can throw: a SeqPair whose
// precondition is unmet, an AlignParams accumulated across mismatched
// alphabets.  So each worker body is guarded, the first exception is captured,
// and it is rethrown on the calling thread once every worker has joined.
//
// A worker that throws stops consuming work; the others drain the remaining
// items and may throw in turn.  Only the first exception is kept, and any
// results the workers produced must be treated as incomplete once one is
// rethrown.
// The workers of the call the calling thread is running in (run_workers_guarded sets it for
// the duration of each worker; 1 outside any): how many DP fills run concurrently, for the
// fills that size a memory budget by it (Aligner::narrow_viterbi_).
inline thread_local int nw_concurrent_workers = 1;

// BatchEngine::call_threads_ (a worker count sized to the call) is on unless
// NWGRAD_CALL_THREADS=0; nw_call_threads_mode() overrides the environment (-1 = the
// environment, 0 off, 1 on: the tests and A/B runs in one process).
inline std::atomic<int>& nw_call_threads_mode() noexcept { static std::atomic<int> m{-1}; return m; }
inline bool nw_call_threads_on() noexcept {
    const int m = nw_call_threads_mode().load(std::memory_order_relaxed);
    if (m >= 0) return m != 0;
    static const bool on = [] { const char* e = std::getenv("NWGRAD_CALL_THREADS"); return !(e && e[0] == '0'); }();
    return on;
}

// BatchEngine::claim_chunk_ (short own-fill pairs claimed several at a time) is on unless
// NWGRAD_CLAIM_CHUNK=0.
inline bool nw_claim_chunks_on() noexcept {
    static const bool on = [] { const char* e = std::getenv("NWGRAD_CLAIM_CHUNK"); return !(e && e[0] == '0'); }();
    return on;
}

template<typename Worker>
inline void run_workers_guarded(int n_threads, Worker&& worker) {
    if (n_threads < 1) n_threads = 1;

    std::mutex         err_mutex;
    std::exception_ptr first_err;

    auto guarded = [&]() noexcept {
        const int outer = nw_concurrent_workers;
        nw_concurrent_workers = n_threads;
        struct Restore { int v; ~Restore() { nw_concurrent_workers = v; } } restore{outer};
        try {
            worker();
        } catch (...) {
            std::lock_guard<std::mutex> lock(err_mutex);
            if (!first_err) first_err = std::current_exception();
        }
    };

    // HOW THE WORKERS START (2026-12-29).  Not one after another from the calling thread:
    // a thread start costs the starter ~10 us on a desktop core and ~65 us on wloczykij
    // (Piledriver, 64 cores), so a call paid n_threads of them before its first cell --
    // there 2 ms at 32 threads and 4.2 ms at 64 whatever the batch held (a 2.5 M-cell score
    // call: 0.38 ms at 4 threads, 2.0 ms at 32).  Instead the caller starts FOUR threads and
    // goes to work; thread i (a 4-ary heap, the caller its root 0) starts threads 4i + 1 ..
    // 4i + 4 and then works too, so 64 threads are up after three rounds of four starts, not
    // after 63, and up to five threads start exactly as they always did.  Four, not two:
    // a started thread also takes ~50 us to wake (wloczykij; in parallel with its siblings),
    // which every level of the tree pays once more -- a binary tree read 3-7 % slower than
    // the serial loop at 4-8 threads there.  And nobody starts a
    // thread once any worker has RETURNED: every worker drains a shared queue and returns
    // only when nothing is left to claim (the sorted scheduler's worker claims the chunks of
    // workers that never came), so a late thread would find nothing.  A small call thus
    // starts the few threads it has time for.  The same property is what makes a failed
    // launch harmless (std::system_error when the process or user is out of threads,
    // bad_alloc): that thread and the ones it would have started are simply absent, and the
    // work is still all done.  (Unguarded, such an exception unwound through joinable
    // threads, whose destructor calls std::terminate: the interpreter died with no
    // traceback.)
    // Joining: slot c is written by thread (c - 1) / 4 (the caller for slots 1..4) before
    // that thread works, and is read here only after that thread has been joined -- index
    // order -- or was never started, in which case c was not either.
    std::atomic<bool> done{false};
    std::vector<std::thread> threads;
    const int nt = n_threads - 1;                       // threads to start, slots 1..nt
    try {
        threads.resize(static_cast<size_t>(nt) + 1);
    } catch (...) {
        threads.clear();
    }
    const int slots = static_cast<int>(threads.size()) - 1;
    struct Node {
        std::vector<std::thread>& th; std::atomic<bool>& done; const int slots;
        decltype(guarded)& run;
        void start(int c) const noexcept {
            if (c > slots || done.load(std::memory_order_relaxed)) return;
            try {
                th[static_cast<size_t>(c)] = std::thread([self = *this, c]() noexcept { self.body(c); });
            } catch (...) {}
        }
        void fan(int i) const noexcept { for (int c = 4 * i + 1; c <= 4 * i + 4; ++c) start(c); }
        void body(int i) const noexcept {
            fan(i);
            run();
            done.store(true, std::memory_order_relaxed);
        }
    };
    const Node node{threads, done, slots, guarded};
    node.fan(0);
    guarded();
    done.store(true, std::memory_order_relaxed);
    for (int c = 1; c <= slots; ++c)
        if (threads[static_cast<size_t>(c)].joinable()) threads[static_cast<size_t>(c)].join();

    if (first_err) std::rethrow_exception(first_err);
}
