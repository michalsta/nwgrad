#pragma once

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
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
#if !defined(_WIN32)
#  include <pthread.h>
#endif
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#  include <immintrin.h>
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

// NWGRAD_POOL_BIG=1: big calls stay on the worker pool (BatchEngine::kFreshUnits sends them
// to started threads).  An A/B switch.
inline bool nw_pool_big_calls() noexcept {
    static const bool on = [] { const char* e = std::getenv("NWGRAD_POOL_BIG"); return e && e[0] == '1'; }();
    return on;
}
// BatchEngine::claim_chunk_ (short own-fill pairs claimed several at a time) is on unless
// NWGRAD_CLAIM_CHUNK=0.
inline bool nw_claim_chunks_on() noexcept {
    static const bool on = [] { const char* e = std::getenv("NWGRAD_CLAIM_CHUNK"); return !(e && e[0] == '0'); }();
    return on;
}

// ── The worker pool ───────────────────────────────────────────────────────────
//
// A process-wide set of parked std::threads that run_workers_guarded() hands each
// multi-threaded call to, instead of starting and joining threads per call.  Starting
// them is what small calls paid for (below, "HOW THE WORKERS START": ~10 us a thread on
// a desktop core, ~65 us on wloczykij, plus ~50 us before a new thread runs); the start
// tree and the sized worker count (BatchEngine::call_threads_) only made a call start
// fewer.  Waking a parked thread costs a futex wake.  The work does not change: every
// batch worker drains shared atomic counters, so which OS thread runs a worker, and how
// many do, never changes a result.
//
// Design, and why:
// - Lazy: the first call with n_threads > 1 creates it; it grows to the largest
//   n_threads - 1 ever asked for (the caller is always one of the workers) and never
//   shrinks.  A failed thread start stops the growth and the call runs on the workers it
//   has (fewer threads, the same work).
// - One condition variable PER WORKER, woken in the start tree's shape: the caller wakes
//   slots 1..4 and goes to work, worker i wakes slots 4i + 1 .. 4i + 4 before it works.
//   Nobody wakes a worker once any worker of the call has RETURNED (every worker returns
//   only when nothing is left to claim), so a small call wakes the few it has time for.
//   Workers block between calls, never spin (a spinning pool steals the cores other
//   processes and the user's own threads need: the OpenBLAS lesson).
// - The caller joins on a counter of woken workers not yet finished.  A worker counts
//   each child BEFORE waking it and itself out only after its own work, so the counter
//   cannot read zero while anyone may still wake someone.  A short spin first (the last
//   workers usually finish within microseconds of the caller's own share), then a
//   condition variable.
// - ONE call at a time: the pool is taken with try_lock for the whole call.  A second
//   concurrent call (another C++ or Python thread, or a nested call from inside a worker)
//   does not queue behind it; it starts its own threads exactly as before the pool, so
//   two concurrent calls still get 2 x their threads, never a deadlock, never a wait.
// - The floating-point environment travels with the job: a started thread inherited the
//   caller's, so each call records the caller's (fegetenv) and a worker installs it
//   (fesetenv) before running; the result cannot depend on which thread ran it.
//   (FlushDenormalsScope inside a kernel restores on exit, so nothing leaks that way.)
// - fork(): a child has only the forking thread, so the parked workers do not exist
//   there.  A pthread_atfork child handler drops (leaks, never destroys: its mutexes may
//   have been held at the fork) the pool, and the child's first call builds a new one.
// - Exit: the workers are detached and the pool is never destroyed, so nothing joins at
//   exit and nothing can hang there; parked workers die with the process.  (Joining in a
//   static destructor would hang an exit taken while a call is in flight on another
//   thread, and would run after the Python runtime is gone.)
// - thread_local scratch in the kernels now lives as long as the worker and keeps its
//   capacity between calls, as the calling thread's always did.
// - Address space (not memory): glibc gives each long-lived thread its own malloc arena,
//   a 64 MB PROT_NONE reservation, so a pool of 63 workers holds 63 of them (~4 GB of
//   VmSize; start-per-call reused ~31).  RSS is the same (+3 MB).  It only matters under
//   an address-space limit (ulimit -v / RLIMIT_AS): there MALLOC_ARENA_MAX or
//   NWGRAD_THREAD_POOL=0.
// - Switch: NWGRAD_THREAD_POOL=0 (read once, at the first multi-threaded call) or
//   nwgrad._tuning.set_thread_pool(False) restores start-per-call, for A/B.  n_threads = 1
//   never touches the pool.
namespace thread_pool_detail {

struct Slot {
    std::mutex m;
    std::condition_variable cv;
    bool posted = false;   // a job waits for this worker
    // The slot's thread exists.  Written and read only by the slot's waker (its heap
    // parent: one fixed worker, or the caller under call_mu), inside a call.
    bool started = false;
};

struct Pool;
inline void worker_main(Pool* p, Slot* s, int idx) noexcept;

struct Pool {
    std::mutex call_mu;                         // held (try_lock) for a whole call
    std::vector<std::unique_ptr<Slot>> slots;   // grows under call_mu; a slot is never freed
    // The current call (written by the caller under call_mu before the first wake; read by
    // workers only between their wake and their count-out, i.e. inside the call).
    void (*fn)(void*) = nullptr;
    void* ctx = nullptr;
    int k = 0;                                  // slots 1..k may be woken
    std::fenv_t env{};
    std::atomic<bool> done{false};              // a worker of this call has returned
    std::atomic<int> remaining{0};              // woken workers not yet finished
    std::mutex done_m;
    std::condition_variable done_cv;
    std::atomic<int> n_started{0};              // threads created so far

    // Wake slot c (1-based: heap index, the caller is 0).
    //
    // A slot's thread is created at its FIRST wake, by its waker, and goes straight to
    // the job.  Created ahead of the call (all of them in a burst by the caller, each
    // parking at once) they were placed badly: a parked thread leaves its CPU idle, so the
    // kernel's fork placement chose the same few CPUs near the creator again and again,
    // the first wake found the workers stacked there, and only the periodic load balancer
    // spread them.  wloczykij (64 cores, 8 nodes), 3333 protein L300 path pairs, a fresh
    // process: 8 threads 51 44 43 44 41 37 36 35 ms a call where threads started per call
    // ran 41 37 36 36; the fleet harness (one warm-up, best of five) read 45.6 ms for 26.0.
    // A thread that starts on work keeps its CPU busy, so the next one lands elsewhere:
    // the placement the start tree (threads per call) always had.
    void wake(int c) noexcept {
        if (c > k || done.load(std::memory_order_relaxed)) return;
        remaining.fetch_add(1, std::memory_order_acq_rel);
        Slot& s = *slots[static_cast<size_t>(c - 1)];
        if (!s.started) {
            try {
                s.posted = true;   // no thread reads it yet; the new one finds its job posted
                std::thread(worker_main, this, &s, c).detach();
                s.started = true;
                n_started.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
                // Out of threads: this slot (and the slots only it would wake) sit the call
                // out; every worker drains shared counters, so the rest do all the work.
                // The waker is still counted (or is the caller, who checks after its own
                // work), so this cannot be the decrement that reaches zero unseen.
                s.posted = false;
                remaining.fetch_sub(1, std::memory_order_acq_rel);
            }
            return;
        }
        { std::lock_guard<std::mutex> g(s.m); s.posted = true; }
        s.cv.notify_one();
    }
    void fan(int i) noexcept { for (int c = 4 * i + 1; c <= 4 * i + 4; ++c) wake(c); }
};

// The pool (null until the first multi-threaded call, and again in a forked child).
inline std::atomic<Pool*> g_pool{nullptr};
// -1: not read yet (the environment decides at the first call), 0 off, 1 on.
inline std::atomic<int> g_enabled{-1};
// Set on a thread while it runs a pool call (caller or worker): a nested call from
// inside it must not try_lock a mutex its own thread may hold.
inline thread_local bool tl_in_pool = false;

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__ __volatile__("yield");
#endif
}

inline void worker_main(Pool* p, Slot* s, int idx) noexcept {
    tl_in_pool = true;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(s->m);
            s->cv.wait(lk, [s] { return s->posted; });
            s->posted = false;
        }
        std::fesetenv(&p->env);
        p->fan(idx);
        p->fn(p->ctx);   // noexcept: run_workers_guarded's guarded wrapper
        p->done.store(true, std::memory_order_relaxed);
        if (p->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // Under done_m, so a caller between its predicate check and its wait cannot
            // miss it.  The pool outlives every call, so touching it here is safe even
            // when the caller has already returned (it saw 0 while spinning).
            std::lock_guard<std::mutex> g(p->done_m);
            p->done_cv.notify_one();
        }
    }
}

inline void after_fork_child() noexcept {
    // Leaked on purpose: its mutexes may have been held by threads that no longer exist.
    g_pool.store(nullptr, std::memory_order_relaxed);
}

inline Pool* get_pool() {
    Pool* p = g_pool.load(std::memory_order_acquire);
    if (p) return p;
#if !defined(_WIN32)
    static const bool registered = (pthread_atfork(nullptr, nullptr, &after_fork_child), true);
    (void)registered;
#endif
    auto fresh = std::make_unique<Pool>();
    if (g_pool.compare_exchange_strong(p, fresh.get(), std::memory_order_acq_rel))
        return fresh.release();   // never destroyed (see above)
    return p;                     // another thread's pool won
}

inline bool enabled() noexcept {
    int e = g_enabled.load(std::memory_order_relaxed);
    if (e < 0) {
        const char* v = std::getenv("NWGRAD_THREAD_POOL");
        e = (v && std::strcmp(v, "0") == 0) ? 0 : 1;
        int expected = -1;
        if (!g_enabled.compare_exchange_strong(expected, e, std::memory_order_relaxed)) e = expected;
    }
    return e != 0;
}

// Run fn(ctx) on up to n_threads threads, the caller included, on the pool.  False
// (nothing run) when the pool is off, busy with another call, or this thread is inside
// one: the caller then starts threads as before.  fn must not throw.
inline bool run(int n_threads, void (*fn)(void*), void* ctx) {
    if (n_threads < 2 || tl_in_pool || !enabled()) return false;
    Pool* p;
    try { p = get_pool(); } catch (...) { return false; }
    std::unique_lock<std::mutex> call(p->call_mu, std::try_to_lock);
    if (!call.owns_lock()) return false;
    tl_in_pool = true;
    struct Clear { ~Clear() { tl_in_pool = false; } } clear_flag;

    const size_t want = static_cast<size_t>(n_threads - 1);
    try {
        // Slots only: each slot's thread is created at its first wake (Pool::wake).  No
        // worker touches the vector outside a call, so growing it here is safe.
        p->slots.reserve(want);
        while (p->slots.size() < want) p->slots.push_back(std::make_unique<Slot>());
    } catch (...) {
        // Out of memory: run on the slots that exist.  Every worker drains shared
        // counters, so fewer threads still do all the work.
    }
    p->fn = fn;
    p->ctx = ctx;
    p->k = static_cast<int>(std::min(want, p->slots.size()));
    std::fegetenv(&p->env);
    p->done.store(false, std::memory_order_relaxed);
    p->fan(0);
    fn(ctx);
    p->done.store(true, std::memory_order_relaxed);
    for (int spin = 0; spin < 4096; ++spin) {
        if (p->remaining.load(std::memory_order_acquire) == 0) return true;
        cpu_relax();
    }
    std::unique_lock<std::mutex> lk(p->done_m);
    p->done_cv.wait(lk, [p] { return p->remaining.load(std::memory_order_acquire) == 0; });
    return true;
}

}  // namespace thread_pool_detail

// The pool's switch (nwgrad._tuning.set_thread_pool): false = start threads per call, as
// before the pool.  Not for flipping while a call is in flight on another thread
// (harmless, but that call keeps the mode it started with).
inline void set_thread_pool_enabled(bool on) noexcept {
    thread_pool_detail::g_enabled.store(on ? 1 : 0, std::memory_order_relaxed);
}
inline bool thread_pool_enabled() noexcept { return thread_pool_detail::enabled(); }
// Parked workers in this process's pool (0 before the first multi-threaded call, and in
// a forked child until its first).  For tests.
inline int thread_pool_size() noexcept {
    thread_pool_detail::Pool* p = thread_pool_detail::g_pool.load(std::memory_order_acquire);
    if (!p) return 0;
    return p->n_started.load(std::memory_order_relaxed);   // threads that exist (created at first wake)
}

template<typename Worker>
inline void run_workers_guarded(int n_threads, Worker&& worker, bool fresh_threads = false) {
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

    // The pool first (above); what follows is the path when it is off, busy with another
    // call, or this is a call from inside one.
    if (n_threads > 1 && !fresh_threads && thread_pool_detail::run(
            n_threads, [](void* c) { (*static_cast<decltype(guarded)*>(c))(); }, &guarded)) {
        if (first_err) std::rethrow_exception(first_err);
        return;
    }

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
