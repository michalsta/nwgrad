// nanobind (and so Python.h) first: pyconfig.h defines _POSIX_C_SOURCE/_XOPEN_SOURCE,
// which must be in place before any standard header is included.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#  include <pthread.h>
#endif

// The engine is compiled in engine_<type>.cpp, not here: this unit sees the declarations of
// SeqPairBatchT's / SeqPairT's members and of the convenience entries only, so the
// bindings' code never enters the engine's inlining decisions (see seq_pair_batch.hpp).
#define NWGRAD_ENGINE_EXTERN 1
#include "align_params.hpp"
#include "aligner.hpp"
#include "pair_entry.hpp"
#include "seq_pair_batch.hpp"
#include "kbest.hpp"   // declarations only (NWGRAD_KBEST_EXTERN): compiled in kbest.cpp

namespace nb = nanobind;

// A sequence of str, read in place as views into the str objects.  The views are only
// valid while those objects live, so the argument keeps the container that owns them:
// the caller's list or tuple itself, or, for any other sequence, a list made from it.
// (nanobind's std::vector<std::string_view> does not: a numpy string array yields a NEW
// np.str_ per item, freed when the conversion returns, leaving the views dangling.)
struct SeqViews {
    nb::object hold;
    std::vector<std::string_view> v;
};

namespace nanobind::detail {
template <> struct type_caster<SeqViews> {
    NB_TYPE_CASTER(SeqViews, const_name("collections.abc.Sequence[str]"))
    bool from_python(handle src, uint8_t, cleanup_list*) noexcept {
        PyObject* o = src.ptr();
        if (PyUnicode_Check(o) || PyBytes_Check(o) || !PySequence_Check(o)) return false;
        object seq = steal(PySequence_Fast(o, ""));   // o itself for a list / tuple
        if (!seq.is_valid()) { PyErr_Clear(); return false; }
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.ptr());
        PyObject** items = PySequence_Fast_ITEMS(seq.ptr());
        std::vector<std::string_view> v;
        try { v.reserve(static_cast<size_t>(n)); } catch (...) { return false; }
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyUnicode_Check(items[i])) return false;
            Py_ssize_t len = 0;
            const char* s = PyUnicode_AsUTF8AndSize(items[i], &len);
            if (!s) { PyErr_Clear(); return false; }
            v.emplace_back(s, static_cast<size_t>(len));
        }
        value.hold = std::move(seq);
        value.v = std::move(v);
        return true;
    }
};
}  // namespace nanobind::detail

// ── The GIL around batch calls ───────────────────────────────────────────────
// The computing calls of a batch (score_and_grad, banded_grad, align, compute_grad,
// weighted_grad) run with the GIL released, so other Python threads run meanwhile, and
// two threads that each own a batch compute at the same time.  The GIL used to give two
// things for free, and both are kept here by other means:
// - Calls on ONE batch did not overlap.  A BatchCall takes the batch's slot (waiting, GIL
//   already released, while another thread's call on the same batch runs), so they still
//   run one after the other.  The batch's set_params, scores(), grads(), cigars() and
//   drop_paths() wait for it too (BatchTouch: one atomic load when no call is in flight
//   anywhere, which is always so in a single-threaded program).  Nothing else does: a
//   thread that changes a batch's settings or uses one of its pair views while another
//   thread's call on that batch runs is a data race now, as with any unsynchronised
//   object; the class docstring says so.
// - Nothing the call reads could change under it.  The batch owns its params and its
//   pairs; align() takes sequences and params from the caller, so it copies the params
//   and holds its own references to the str objects before releasing (below).
// The library under it was already safe for several callers: the worker pool is taken
// by try_lock (a second caller spawns its own threads, parallel.hpp), the predictors
// are thread_local or atomic, the soft read table and the alphabet registry lock.
// NWGRAD_GIL_RELEASE=0 / nwgrad._tuning.set_gil_release(False): hold the GIL as before.

// The GIL let go for a scope, as nb::gil_scoped_release, with one difference: at
// interpreter exit.  A daemon thread that asks for the GIL once finalization has begun
// is ended by CPython before 3.14 with pthread_exit, a forced unwind -- and that cannot
// pass a destructor (noexcept) or nanobind's catch (...) frames: the process aborts with
// "terminate called without an active exception" (CI, ARM64, Python 3.11:
// tests/Python/test_thread_pool.py, a daemon thread looping score_and_grad() while the
// main thread exits; a thread calling pthread_exit from a destructor does the same on
// x86).  With the GIL held through the call the thread met finalization in the
// interpreter's own C frames, where the unwind is harmless.
//
// Asking Py_IsFinalizing() before taking the GIL is not enough: the thread is usually
// ALREADY waiting for the GIL when finalization starts (the main thread holds it from its
// last statement on), and is ended while it waits.  So the exit is a handshake:
//  - an atexit hook (gil_exit_hook, registered at import; atexit hooks run before the
//    interpreter marks itself finalizing) sets g_gil_exiting, then lets the GIL go until
//    no thread is between "about to ask" and "has it" (g_gil_asking == 0): those threads
//    get the GIL while the interpreter is still whole and go on normally;
//  - from then on a thread that ends a released call parks for good instead of asking,
//    which is what CPython 3.14 does itself (PyThread_hang_thread).  Only daemon threads
//    are left by then (threading._shutdown joined the others before the hooks ran), and
//    the thread that runs the hooks is exempt: a hook registered before nwgrad's import
//    runs after ours and may still call into the library.
// The counter is raised BEFORE the flag is read (both seq_cst), so either the thread sees
// the flag or the hook sees the thread.
#if PY_VERSION_HEX < 0x030E0000
inline std::atomic<bool> g_gil_exiting{false};
inline std::atomic<int>  g_gil_asking{0};
inline std::atomic<std::thread::id> g_gil_exit_thread{};
inline void gil_exit_hook() {
    g_gil_exit_thread.store(std::this_thread::get_id());
    g_gil_exiting.store(true);
    PyThreadState* ts = PyEval_SaveThread();
    // bounded: a thread stuck elsewhere must not hold the exit for ever
    for (int i = 0; i < 20000 && g_gil_asking.load() != 0; ++i)
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    PyEval_RestoreThread(ts);
}
#endif
struct GilRelease {
    PyThreadState* ts;
    GilRelease() : ts(PyEval_SaveThread()) {}
    ~GilRelease() {
#if PY_VERSION_HEX < 0x030E0000
        g_gil_asking.fetch_add(1);
#  if PY_VERSION_HEX >= 0x030D0000
        bool leaving = Py_IsFinalizing() != 0;
#  else
        bool leaving = _Py_IsFinalizing() != 0;
#  endif
        leaving |= g_gil_exiting.load() && g_gil_exit_thread.load() != std::this_thread::get_id();
        if (leaving) {
            g_gil_asking.fetch_sub(1);
            for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
        }
        PyEval_RestoreThread(ts);
        g_gil_asking.fetch_sub(1);
#else
        PyEval_RestoreThread(ts);
#endif
    }
    GilRelease(const GilRelease&) = delete;
    GilRelease& operator=(const GilRelease&) = delete;
};

namespace gil_detail {
struct Slots { std::mutex m; std::condition_variable cv; std::vector<const void*> busy; };
inline std::atomic<Slots*> g_slots{nullptr};
inline std::atomic<int> g_on{-1};
// Computing calls in flight, in any thread.  Raised under the GIL before it is released,
// lowered after the call's slot is free: a thread that holds the GIL and reads 0 knows
// that no call is running and that none can start before it lets the GIL go.
inline std::atomic<int> g_heavy{0};
// A forked child has one thread: whatever slots the parent's other threads held are
// held by nobody there.  Start afresh (the old table is leaked: its mutex may be locked).
inline void after_fork_child() noexcept {
    g_slots.store(new (std::nothrow) Slots, std::memory_order_release);
    g_heavy.store(0, std::memory_order_release);
}
inline void take(Slots* t, const void* key) {
    std::unique_lock<std::mutex> lk(t->m);
    t->cv.wait(lk, [&] { return std::find(t->busy.begin(), t->busy.end(), key) == t->busy.end(); });
    t->busy.push_back(key);
}
inline void give(Slots* t, const void* key) noexcept {
    {
        std::lock_guard<std::mutex> lk(t->m);
        auto it = std::find(t->busy.begin(), t->busy.end(), key);
        if (it != t->busy.end()) t->busy.erase(it);
    }
    t->cv.notify_all();
}
inline Slots* slots() {   // called under the GIL
    Slots* s = g_slots.load(std::memory_order_acquire);
    if (!s) {
        s = new Slots;
        s->busy.reserve(64);
        g_slots.store(s, std::memory_order_release);
#if !defined(_WIN32)
        static const bool registered = (pthread_atfork(nullptr, nullptr, &after_fork_child), true);
        (void)registered;
#endif
    }
    return s;
}
inline bool on() noexcept {
    int v = g_on.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("NWGRAD_GIL_RELEASE");
        v = !(e && e[0] == '0');
        g_on.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}
}  // namespace gil_detail

// A call that keeps the GIL but must not overlap a computing call on the same batch.
struct BatchTouch {
    gil_detail::Slots* s = nullptr;
    const void* key;
    explicit BatchTouch(const void* k) : key(k) {
        if (gil_detail::g_heavy.load(std::memory_order_acquire) == 0) return;   // the usual case
        gil_detail::Slots* t = gil_detail::slots();
        {
            GilRelease rel;     // wait for the slot without the GIL
            gil_detail::take(t, key);
        }
        s = t;
    }
    ~BatchTouch() { if (s) gil_detail::give(s, key); }
    BatchTouch(const BatchTouch&) = delete;
    BatchTouch& operator=(const BatchTouch&) = delete;
};
// Declare it AFTER every Python object the call still needs afterwards: it must be
// destroyed first, so that the GIL is held again when those are released.
struct BatchCall {
    gil_detail::Slots* s = nullptr;
    const void* key;
    std::optional<GilRelease> rel;
    std::optional<BatchTouch> touch;
    // release = false: a call too small to be worth the ~55 ns of letting the GIL go and
    // taking it back (measured, nighthaven); it keeps the GIL and only waits its turn.
    explicit BatchCall(const void* k, bool release = true) : key(k) {
        if (!release || !gil_detail::on()) { touch.emplace(k); return; }
        gil_detail::Slots* t = gil_detail::slots();
        gil_detail::g_heavy.fetch_add(1, std::memory_order_acq_rel);
        struct Undo { bool armed = true; ~Undo() { if (armed) gil_detail::g_heavy.fetch_sub(1, std::memory_order_acq_rel); } } undo;
        rel.emplace();
        gil_detail::take(t, key);
        s = t;
        undo.armed = false;
    }
    ~BatchCall() {
        if (!s) return;
        gil_detail::give(s, key);
        gil_detail::g_heavy.fetch_sub(1, std::memory_order_acq_rel);
    }   // then rel's destructor takes the GIL back
    BatchCall(const BatchCall&) = delete;
    BatchCall& operator=(const BatchCall&) = delete;
};
// compute_grad / weighted_grad sum cached gradients (~4 ns a pair): they let the GIL go
// from this many pairs (at 256 pairs the release cost them 4-5 %, at 4096 nothing).
constexpr size_t kGilSumPairs = 2048;
// A reference of our own to every str of a caller's list (a tuple is immutable, and any
// other sequence was already copied into a private list by the caster).
static nb::object own_strs(const SeqViews& sv) {
    if (!gil_detail::on() || !PyList_Check(sv.hold.ptr())) return nb::object();
    PyObject* t = PySequence_Tuple(sv.hold.ptr());
    if (!t) throw nb::python_error();
    return nb::steal(t);
}

void bind_logistic(nb::module_& parent);   // logistic/py_logistic.cpp
using nb_arr_f64    = nb::ndarray<double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using nb_arr_f64_3d = nb::ndarray<double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using nb_arr_f64_1d = nb::ndarray<nb::numpy, double, nb::ndim<1>>;

// A new numpy float64 array of `shape` owning a copy of `n` doubles from `src`.
// Returned as an object, so a property getter's reference_internal policy never applies.
static nb::object numpy_copy(const double* src, size_t n, std::initializer_list<size_t> shape) {
    double* buf = new double[n ? n : 1];
    std::copy(src, src + n, buf);
    nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    std::vector<size_t> sh(shape);
    return nb::cast(nb::ndarray<nb::numpy, double>(buf, sh.size(), sh.data(), owner));
}

// The compiler that built this extension, captured at compile time.  Exposed as
// nwgrad.compiled_with() — a reliable way to tell which toolchain produced the loaded
// binary (the .comment ELF section is stripped by some clang builds, and matters here
// because gcc and clang differ measurably on the std::simd kernels).
#if defined(__clang__)
#  if defined(__apple_build_version__)
#    define NWGRAD_COMPILER "Apple clang " __clang_version__
#  else
#    define NWGRAD_COMPILER "clang " __clang_version__
#  endif
#elif defined(__GNUC__)
#  define NWGRAD_COMPILER "gcc " __VERSION__
#elif defined(_MSC_VER)
#  define NWGRAD_STR2(x) #x
#  define NWGRAD_STR(x) NWGRAD_STR2(x)
#  define NWGRAD_COMPILER "msvc " NWGRAD_STR(_MSC_VER)
#else
#  define NWGRAD_COMPILER "unknown"
#endif

// ── Single-pair convenience functions ─────────────────────────────────────────

// The `kernel=` string names the Viterbi backend: "auto" (default; best simd the CPU
// runs), "scalar_fallback", or a named simd level ("sse2"/"sse4"/"avx2"/"avx512"/"neon").  Every
// simd level is bit-exact with the scalar one, so it is a speed knob and never a
// correctness one.  simd_levels.hpp::parse_backend() turns the string into a backend int
// and throws on anything unrecognised or a level this CPU cannot run — a typo that
// silently gave you the wrong path would be undetectable.

// T is the Viterbi precision (float32 by default in the Python surface, double via the
// _double-suffixed variant, the integer types via _int16 / _int32 / _int64): pair_entry.hpp
// runs one Aligner<GM, AM, Full or GuideBanded, T>.  Params and the returned gradient stay
// double.

// The convenience functions still take plain `str`: they validate and encode
// against the params' alphabet here, at the boundary.  An out-of-alphabet
// character throws.  The encoded vectors must outlive the set_problem() call,
// so they live in the caller's frame.
struct EncodedPair {
    std::vector<uint8_t> a, b;
    EncodedPair(std::string_view sa, std::string_view sb, const AlignParams& p)
        : a(p.matrix.alphabet().encode(sa)), b(p.matrix.alphabet().encode(sb)) {}
};

// A track argument (None, or a sequence of set indices) as uint16 set indices.  Range
// against the params' set count is checked by the Aligner / the batch, which know K.
static std::vector<uint16_t> to_track(const nb::handle& obj, const char* what) {
    std::vector<uint16_t> out;
    if (!obj.is_valid() || obj.is_none()) return out;
    std::vector<int64_t> v;
    try {
        v = nb::cast<std::vector<int64_t>>(obj);
    } catch (const nb::cast_error&) {
        // Integers outside int64 fail the cast too: name the value, not the type.
        if (PySequence_Check(obj.ptr())) {
            size_t k = 0;
            for (nb::handle h : obj) {
                PyObject* ix = PyNumber_Index(h.ptr());
                if (!ix) {
                    PyErr_Clear();
                    break;
                }
                const nb::object o = nb::steal(ix);
                int overflow = 0;
                PyLong_AsLongLongAndOverflow(o.ptr(), &overflow);
                if (overflow)
                    throw nb::value_error((std::string("nwgrad: ") + what + "[" + std::to_string(k) + "] = " +
                                           nb::str(o).c_str() + " is not a parameter set index").c_str());
                ++k;
            }
        }
        throw nb::type_error((std::string("nwgrad: ") + what +
                              " must be a sequence of integers (parameter set indices) or None").c_str());
    }
    out.resize(v.size());
    for (size_t k = 0; k < v.size(); ++k) {
        if (v[k] < 0 || v[k] >= SubstMatrix::kMaxSets)
            throw nb::value_error((std::string("nwgrad: ") + what + "[" + std::to_string(k) + "] = " +
                                   std::to_string(v[k]) + " is not a parameter set index").c_str());
        out[k] = static_cast<uint16_t>(v[k]);
    }
    return out;
}

// Element q of a 1-D integer array of any width and signedness, widened.  A uint64
// above INT64_MAX comes back as -1 (rejected all the same); flat_str prints it.
static int64_t flat_at(const nb::ndarray<nb::ro, nb::ndim<1>, nb::device::cpu>& arr, size_t q) {
    const auto* base = static_cast<const char*>(arr.data()) + static_cast<int64_t>(q) * arr.stride(0) *
                       static_cast<int64_t>(arr.dtype().bits / 8);
    const bool sgn = arr.dtype().code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int);
    switch (arr.dtype().bits) {
        case 8:  return sgn ? *reinterpret_cast<const int8_t*>(base)  : *reinterpret_cast<const uint8_t*>(base);
        case 16: return sgn ? *reinterpret_cast<const int16_t*>(base) : *reinterpret_cast<const uint16_t*>(base);
        case 32: return sgn ? *reinterpret_cast<const int32_t*>(base) : *reinterpret_cast<const uint32_t*>(base);
        default: {
            if (sgn) return *reinterpret_cast<const int64_t*>(base);
            const uint64_t u = *reinterpret_cast<const uint64_t*>(base);
            return u > static_cast<uint64_t>(INT64_MAX) ? -1 : static_cast<int64_t>(u);
        }
    }
}

// Element q as written in the array, for error messages.
static std::string flat_str(const nb::ndarray<nb::ro, nb::ndim<1>, nb::device::cpu>& arr, size_t q) {
    if (arr.dtype().code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt) && arr.dtype().bits == 64)
        return std::to_string(*reinterpret_cast<const uint64_t*>(static_cast<const char*>(arr.data()) +
                                                                 static_cast<int64_t>(q) * arr.stride(0) * 8));
    return std::to_string(flat_at(arr, q));
}

// A tracks argument, converted: None; one sequence per pair (an entry may be None for
// that pair's default); or ONE flat 1-D integer numpy array, every pair's entries
// concatenated in pair order, pair i taking lens[i] of them (a flat array gives every
// pair a track).  A C-contiguous uint16 array is read in place (`keep` holds it);
// anything else, the per-pair sequences included, is converted once into `own` (pair i
// at off[i] .. off[i+1]).  view() is what the engine takes.
struct TracksArg {
    std::vector<uint16_t> own;
    std::vector<size_t> off;
    nb::ndarray<nb::ro, nb::ndim<1>, nb::device::cpu> keep;
    const uint16_t* flat = nullptr;
    bool given = false;
    PairTracks view() const {
        if (!given) return {};
        static const uint16_t none = 0;   // (no entries at all: still given, so tracked)
        return PairTracks(flat ? flat : &none, off.data(), off.size() - 1);
    }
};

static TracksArg to_tracks(const nb::handle& obj, const std::vector<size_t>& lens, const char* what) {
    TracksArg out;
    if (!obj.is_valid() || obj.is_none()) return out;
    out.given = true;
    const size_t n = lens.size();
    if (nb::try_cast(obj, out.keep, false)) {
        const auto& arr = out.keep;
        const auto code = arr.dtype().code;
        if ((code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) &&
             code != static_cast<uint8_t>(nb::dlpack::dtype_code::UInt)) || arr.dtype().lanes != 1)
            throw nb::type_error((std::string("nwgrad: ") + what +
                                  " as one flat array must have an integer dtype").c_str());
        out.off.resize(n + 1);
        out.off[0] = 0;
        for (size_t i = 0; i < n; ++i) out.off[i + 1] = out.off[i] + lens[i];
        const size_t total = out.off[n];
        if (arr.shape(0) != total)
            throw nb::value_error((std::string("nwgrad: flat ") + what + " has " + std::to_string(arr.shape(0)) +
                                   " entries, expected " + std::to_string(total) +
                                   " (every pair's entries, concatenated)").c_str());
        if (code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt) && arr.dtype().bits == 16 &&
            (arr.stride(0) == 1 || total <= 1)) {
            out.flat = static_cast<const uint16_t*>(arr.data());   // in place
            return out;
        }
        out.own.resize(total);
        for (size_t q = 0; q < total; ++q) {
            const int64_t v = flat_at(arr, q);
            if (v < 0 || v >= SubstMatrix::kMaxSets)
                throw nb::value_error((std::string("nwgrad: ") + what + "[" + std::to_string(q) + "] = " +
                                       flat_str(arr, q) + " is not a parameter set index").c_str());
            out.own[q] = static_cast<uint16_t>(v);
        }
        out.flat = out.own.data();
        return out;
    }
    const size_t len = nb::len(obj);
    if (len != n)
        throw nb::value_error((std::string("nwgrad: ") + what + " needs one entry per pair (got " +
                               std::to_string(len) + " for " + std::to_string(n) + " pairs)").c_str());
    // One sequence per pair: read into one flat buffer (a pair given None, or an empty
    // sequence, an empty range: its default), so no vector per pair.  A list or tuple of
    // exact ints is read directly; anything else (numpy scalars, arrays, a bad entry)
    // goes through to_track, which accepts and rejects exactly what it always did.  Was a
    // std::vector<int64_t> and a std::vector<uint16_t> per pair (nanobind's list caster),
    // ~0.5 us a miRNA pair (cudak).
    out.off.assign(n + 1, 0);
    size_t total = 0;
    for (size_t i = 0; i < n; ++i) total += lens[i];
    out.own.reserve(total);
    size_t i = 0;
    for (nb::handle h : obj) {
        out.off[i] = out.own.size();
        PyObject* o = h.ptr();
        bool done = false;
        if (PyList_CheckExact(o) || PyTuple_CheckExact(o)) {
            const Py_ssize_t len = PySequence_Fast_GET_SIZE(o);
            PyObject** items = PySequence_Fast_ITEMS(o);
            const size_t start = out.own.size();
            done = true;
            for (Py_ssize_t k = 0; k < len; ++k) {
                int overflow = 0;
                const long long v = PyLong_CheckExact(items[k]) ? PyLong_AsLongLongAndOverflow(items[k], &overflow) : -1;
                if (overflow || v < 0 || v >= SubstMatrix::kMaxSets) { done = false; break; }
                out.own.push_back(static_cast<uint16_t>(v));
            }
            if (!done) out.own.resize(start);
        }
        if (!done) {
            const std::vector<uint16_t> t = to_track(h, what);
            out.own.insert(out.own.end(), t.begin(), t.end());
        }
        ++i;
    }
    out.off[n] = out.own.size();
    out.flat = out.own.data();
    return out;
}

// Per pair, the lengths of its track (len(A)) and gap track (len(A) + 1).
static std::pair<std::vector<size_t>, std::vector<size_t>> track_lengths(const std::vector<std::string_view>& seqs_a) {
    std::vector<size_t> la(seqs_a.size()), lg(seqs_a.size());
    for (size_t i = 0; i < seqs_a.size(); ++i) { la[i] = seqs_a[i].size(); lg[i] = la[i] + 1; }
    return {std::move(la), std::move(lg)};
}

static GapModel parse_gap_model(const std::string& name) {
    if (name == "linear") return GapModel::Linear;
    if (name == "affine") return GapModel::Affine;
    throw nb::value_error(
        ("nwgrad: unknown gap_model \"" + name +
         "\" (expected \"linear\" or \"affine\")").c_str());
}

static AlignMode parse_align_mode(const std::string& name) {
    if (name == "global") return AlignMode::Global;
    if (name == "local")  return AlignMode::Local;
    if (name == "glocal") return AlignMode::Glocal;
    throw nb::value_error(
        ("nwgrad: unknown mode \"" + name +
         "\" (expected \"global\", \"local\" or \"glocal\")").c_str());
}

// ── Semi-global modes: the mode string and free_ends= onto (AlignMode, kSgFree* bits) ──
// mode="semiglobal" takes free_ends: which flanks are free (their residues left unaligned
// at no cost) -- four truth values (a_begin, a_end, b_begin, b_end), or the names of the
// free ones ("a_begin", "a_end", "b_begin", "b_end").  "overlap" frees all four; "glocal"
// is (b_begin, b_end); "global" none.
static const char* const kSgFlagNames[4] = {"a_begin", "a_end", "b_begin", "b_end"};
static constexpr int kSgFlagBits[4] = {kSgFreeABegin, kSgFreeAEnd, kSgFreeBBegin, kSgFreeBEnd};
struct ModeSpec { AlignMode am; int sg; };
static int parse_free_ends(nb::handle h) {
    const char* msg = "nwgrad: free_ends must be four booleans (a_begin, a_end, b_begin, b_end) "
                      "or the names of the free ends (\"a_begin\", \"a_end\", \"b_begin\", \"b_end\")";
    // A lone name is a one-name set.  (Held in an object: assigning the temporary tuple to
    // the borrowed handle left it dangling -- a use-after-free of a Python object that
    // corrupted the interpreter's heap later, a bus error under ASan in CI.)
    nb::object src = nb::borrow(h);
    if (nb::isinstance<nb::str>(h)) src = nb::make_tuple(h);
    nb::list items;
    try { items = nb::list(nb::iter(src)); } catch (...) { throw nb::value_error(msg); }
    const size_t k = nb::len(items);
    if (k == 0) return 0;   // no free end: global's DP
    bool named = k > 0;
    for (size_t q = 0; q < k; ++q) named = named && nb::isinstance<nb::str>(items[q]);
    int f = 0;
    if (named) {
        for (size_t q = 0; q < k; ++q) {
            const std::string nm = nb::cast<std::string>(items[q]);
            int bit = 0;
            for (int t = 0; t < 4; ++t) if (nm == kSgFlagNames[t]) bit = kSgFlagBits[t];
            if (!bit) throw nb::value_error(("nwgrad: unknown free end \"" + nm + "\" (expected "
                                             "\"a_begin\", \"a_end\", \"b_begin\" or \"b_end\")").c_str());
            f |= bit;
        }
        return f;
    }
    if (k != 4) throw nb::value_error(msg);
    for (size_t q = 0; q < 4; ++q) {
        if (nb::isinstance<nb::str>(items[q])) throw nb::value_error(msg);
        if (nb::cast<bool>(items[q])) f |= kSgFlagBits[q];
    }
    return f;
}
static ModeSpec parse_mode_spec(const std::string& name, nb::handle free_ends) {
    if (name == "semiglobal") {
        if (free_ends.is_none())
            throw nb::value_error("nwgrad: mode \"semiglobal\" needs free_ends=(a_begin, a_end, b_begin, b_end)");
        return {AlignMode::Glocal, parse_free_ends(free_ends)};
    }
    if (!free_ends.is_none())
        throw nb::value_error(("nwgrad: free_ends= goes with mode \"semiglobal\" (got mode \"" + name +
                               "\", whose ends are fixed)").c_str());
    if (name == "overlap") return {AlignMode::Glocal, kSgAll};
    if (name == "global" || name == "local" || name == "glocal") return {parse_align_mode(name), kSgGlocal};
    throw nb::value_error(
        ("nwgrad: unknown mode \"" + name +
         "\" (expected \"global\", \"local\", \"glocal\", \"overlap\" or \"semiglobal\")").c_str());
}
// The mode's name: "glocal" / "overlap" for their ends, else "semiglobal" (free_ends says which).
static const char* mode_spec_name(AlignMode am, int sg) {
    if (am != AlignMode::Glocal || sg == kSgGlocal) return align_mode_name(am);
    return sg == kSgAll ? "overlap" : "semiglobal";
}
static nb::object free_ends_tuple(AlignMode am, int sg) {
    if (am == AlignMode::Local) return nb::none();
    if (am == AlignMode::Global) sg = 0;
    return nb::make_tuple(bool(sg & kSgFreeABegin), bool(sg & kSgFreeAEnd),
                          bool(sg & kSgFreeBBegin), bool(sg & kSgFreeBEnd));
}

template<class Mode>
static Mode parse_grad_mode(const std::string& name) {
    if (name == "hard") return Mode::Hard;
    if (name == "soft") return Mode::Soft;
    if (name == "none") return Mode::None;
    throw nb::value_error(
        ("nwgrad: unknown grad_mode \"" + name +
         "\" (expected \"hard\", \"soft\" or \"none\")").c_str());
}

// Traceback vocabulary, mirroring gap_model= / mode= / grad_mode= / kernel=.
static TracebackMode parse_traceback(const std::string& name) {
    if (name == "auto")       return TracebackMode::Default;
    if (name == "pointers")   return TracebackMode::Pointers;
    if (name == "scores")     return TracebackMode::Scores;
    if (name == "hirschberg") return TracebackMode::Hirschberg;
    if (name == "hirschberg_pmax") return TracebackMode::HirschbergPmax;
    if (name == "grid")       return TracebackMode::Grid;
    throw nb::value_error(
        ("nwgrad: unknown traceback \"" + name +
         "\" (expected \"auto\", \"pointers\", \"scores\", \"hirschberg\", "
         "\"hirschberg_pmax\" or \"grid\")").c_str());
}
static bool parse_fill(const std::string& name) {
    if (name == "striped") return false;
    if (name == "rowwise") return true;
    throw nb::value_error(
        ("nwgrad: unknown fill \"" + name + "\" (expected \"striped\" or \"rowwise\")").c_str());
}
// The batch also has "interpair".  Returns {rowwise_full, inter_fill}.
static std::pair<bool, bool> parse_batch_fill(const std::string& name) {
    if (name == "interpair") return {false, true};
    if (name == "striped" || name == "rowwise") return {parse_fill(name), false};
    throw nb::value_error(
        ("nwgrad: unknown fill \"" + name +
         "\" (expected \"striped\", \"rowwise\" or \"interpair\")").c_str());
}
static SoftImpl parse_soft_impl(const std::string& name) {
    if (name == "scaled")        return SoftImpl::Scaled;
    if (name == "scaled_or_log") return SoftImpl::ScaledOrLog;
    if (name == "log")           return SoftImpl::Log;
    throw nb::value_error(
        ("nwgrad: unknown soft_impl \"" + name +
         "\" (expected \"scaled\", \"scaled_or_log\" or \"log\")").c_str());
}
static const char* soft_impl_name(SoftImpl s) {
    switch (s) {
        case SoftImpl::Scaled:      return "scaled";
        case SoftImpl::ScaledOrLog: return "scaled_or_log";
        default:                    return "log";
    }
}
#define NWGRAD_SOFT_IMPL_DOC \
    "How the soft path (grad_mode=\"soft\") evaluates forward-backward.\n" \
    "  \"scaled\" (default): probability space with exact power-of-two row\n" \
    "     rescaling, gradient fused into the backward pass; no exp/log per cell.\n" \
    "     Raises ValueError for a pair whose dynamic range does not fit a double\n" \
    "     (typically local log Z beyond ~700 nats, i.e. long high-scoring protein\n" \
    "     pairs, or a step score beyond +-34.6).\n" \
    "  \"scaled_or_log\": \"scaled\", silently falling back per pair to \"log\".\n" \
    "  \"log\": the log-space recurrences; unlimited range, far slower.\n" \
    "Results agree to ~1e-12 relative, not bit-for-bit; the hard path is unaffected."
#define NWGRAD_SOFT_PREC_DOC \
    "The scaled soft path's precision: \"float32\" (the default of SeqPair / SeqPairBatch:\n" \
    "twice the simd lanes and half the tables of double; results to ~1e-5 relative) or\n" \
    "\"double\" (the only choice of the *Double classes).  A float32 pair whose weights or\n" \
    "lost-mass bound do not fit float32 (a step score past ~88 nats, a very low\n" \
    "temperature) reruns in double by itself, before soft_impl decides anything."
#define NWGRAD_SOFT_TEMP_DOC \
    "Soft temperature T > 0 (default 1).  The soft score becomes T*log Z(params/T)\n" \
    "and the gradient its derivative w.r.t. params: the expected counts under\n" \
    "params/T.  T -> 0 approaches the Viterbi score and hard counts; lower T\n" \
    "widens the dynamic range, so the default soft_impl=\"scaled\" eventually\n" \
    "raises (use \"scaled_or_log\" when annealing towards 0)."
static const char* traceback_name(TracebackMode t) {
    switch (t) {
        case TracebackMode::Pointers:   return "pointers";
        case TracebackMode::Hirschberg: return "hirschberg";
        case TracebackMode::HirschbergPmax: return "hirschberg_pmax";
        case TracebackMode::Grid:       return "grid";
        case TracebackMode::Default:    return "auto";
        default:                        return "scores";
    }
}

static std::vector<int> make_guide(const std::string& aligned_a,
                                    const std::string& aligned_b) {
    if (aligned_a.empty() != aligned_b.empty())
        throw nb::value_error("nwgrad: a guide needs both aligned_a and aligned_b (got only one)");
    if (!aligned_a.empty())
        return guide_j_from_aligned(aligned_a, aligned_b);
    return {};
}

// Pretty-print two gapped, equal-length aligned strings as a 3-line block
// (sequence A / match line / sequence B), wrapped at `width` columns.
// The match line uses '|' for identity, '.' for a mismatch, ' ' for a gap.
static std::string format_alignment(const std::string& a, const std::string& b,
                                    int width) {
    std::string match;
    match.reserve(a.size());
    for (size_t k = 0; k < a.size(); ++k) {
        if      (a[k] == '-' || b[k] == '-') match.push_back(' ');
        else if (a[k] == b[k])               match.push_back('|');
        else                                  match.push_back('.');
    }
    if (width <= 0) width = static_cast<int>(a.size());
    std::string out;
    for (size_t off = 0; off < a.size(); off += static_cast<size_t>(width)) {
        size_t len = std::min(static_cast<size_t>(width), a.size() - off);
        out += a.substr(off, len);     out += '\n';
        out += match.substr(off, len); out += '\n';
        out += b.substr(off, len);
        if (off + len < a.size()) out += "\n\n";
    }
    return out;
}

// ── Templated registrars ─────────────────────────────────────────────────────
// The Python surface's default precision is float32 (the plain names); double is bound
// under _double-suffixed function names and *Double class names.  Each registrar is
// called once per precision below.  Note the soft-gradient path is double regardless of
// T (log-sum-exp stays double inside DpBufferT<T>), so the _double soft functions are
// numerically identical to the plain ones — bound for naming symmetry only.
template<class T>
static void bind_convenience(nb::module_& m, const std::string& sfx) {
#define NWG_BASE_ARGS \
        nb::arg("seq_a"), nb::arg("seq_b"), nb::arg("params"), nb::arg("band") = 0, \
        nb::arg("aligned_a") = "", nb::arg("aligned_b") = "", nb::arg("kernel") = "auto"
#define NWG_TRACK_ARGS \
        nb::kw_only(), nb::arg("track").none() = nb::none(), nb::arg("gap_track").none() = nb::none()
#define NWG_CONV_ARGS NWG_BASE_ARGS, NWG_TRACK_ARGS
#define NWG_TRACK_DOC \
    "\n\ntrack / gap_track (keyword, optional): the parameter set of each residue of seq_a\n" \
    "(len(seq_a) entries) and of each DP row 0..len(seq_a) for gaps in seq_a\n" \
    "(len(seq_a)+1 entries; default: row 0 -> track[0], row i -> track[i-1]).  See\n" \
    "SeqPairBatch(seqs_a, seqs_b, params, tracks=..., gap_tracks=...).  With several sets\n" \
    "the gradient has as many."
#define NWG_PROBLEM \
            auto gj = make_guide(aligned_a, aligned_b); EncodedPair enc(a, b, params); \
            const auto tk = to_track(track, "track"), gt = to_track(gap_track, "gap_track"); \
            const PairProblem pp{enc.a, enc.b, params, band, gj, tk, gt, parse_backend(kernel)};
#define NWG_SCORE(FN, GM, AM, DOC) \
    m.def((std::string(FN) + sfx).c_str(), \
        [](const std::string& a, const std::string& b, const AlignParams& params, int band, \
           const std::string& aligned_a, const std::string& aligned_b, const std::string& kernel, \
           nb::handle track, nb::handle gap_track) { \
            NWG_PROBLEM \
            return pair_score<T>(GapModel::GM, AlignMode::AM, pp); \
        }, NWG_CONV_ARGS, DOC NWG_TRACK_DOC)
#define NWG_HARD(FN, GM, AM, DOC) \
    m.def((std::string(FN) + sfx).c_str(), \
        [](const std::string& a, const std::string& b, const AlignParams& params, int band, \
           const std::string& aligned_a, const std::string& aligned_b, const std::string& kernel, \
           nb::handle track, nb::handle gap_track) { \
            NWG_PROBLEM \
            auto [score, grad] = pair_hard_grad<T>(GapModel::GM, AlignMode::AM, pp); \
            return nb::make_tuple(score, std::move(grad)); \
        }, NWG_CONV_ARGS, DOC NWG_TRACK_DOC)
#define NWG_SOFT(FN, GM, AM, DOC) \
    m.def((std::string(FN) + sfx).c_str(), \
        [](const std::string& a, const std::string& b, const AlignParams& params, int band, \
           const std::string& aligned_a, const std::string& aligned_b, const std::string& kernel, \
           const std::string& soft_impl, double temperature, \
           nb::handle track, nb::handle gap_track) { \
            auto gj = make_guide(aligned_a, aligned_b); EncodedPair enc(a, b, params); \
            const auto tk = to_track(track, "track"), gt = to_track(gap_track, "gap_track"); \
            const SoftImpl si = parse_soft_impl(soft_impl); \
            const PairProblem pp{enc.a, enc.b, params, band, gj, tk, gt, parse_backend(kernel)}; \
            auto [log_z, grad] = pair_soft_grad<T>(GapModel::GM, AlignMode::AM, pp, si, temperature); \
            return nb::make_tuple(log_z, std::move(grad)); \
        }, NWG_BASE_ARGS, nb::arg("soft_impl") = "scaled", nb::arg("temperature") = 1.0, NWG_TRACK_ARGS, \
        DOC "\n\nsoft_impl: \"scaled\" (default) | \"scaled_or_log\" | \"log\" -- " \
        "see SeqPairBatch.soft_impl.\ntemperature: T > 0; returns (T*log Z(params/T), " \
        "expected counts under params/T) -- see SeqPairBatch.soft_temperature." NWG_TRACK_DOC)

    NWG_SCORE("nw_score", Linear, Global, "Needleman-Wunsch global alignment score (linear gap penalty).");
    NWG_SCORE("sw_score", Linear, Local,  "Smith-Waterman local alignment score (linear gap penalty).");
    NWG_SCORE("nw_score_affine", Affine, Global, "Needleman-Wunsch global alignment score (affine gap penalty).");
    NWG_SCORE("sw_score_affine", Affine, Local,  "Smith-Waterman local alignment score (affine gap penalty).");
    NWG_HARD("nw_grad", Linear, Global, "NW global: returns (score, AlignParams grad) — hard subgradient (linear gap).");
    NWG_HARD("sw_grad", Linear, Local,  "SW local: returns (score, AlignParams grad) — hard subgradient (linear gap).");
    NWG_HARD("nw_affine_grad", Affine, Global, "NW global: returns (score, AlignParams grad) — hard subgradient (affine gap).");
    NWG_HARD("sw_affine_grad", Affine, Local,  "SW local: returns (score, AlignParams grad) — hard subgradient (affine gap).");
    // Glocal: global in seq_a, local in seq_b (seq_b's leading and trailing residues are
    // free; every residue of seq_a is aligned or pays a gap) -- "seq_a within seq_b".
    NWG_SCORE("glocal_score", Linear, Glocal, "Glocal (global in seq_a, local in seq_b) alignment score (linear gap penalty).");
    NWG_SCORE("glocal_score_affine", Affine, Glocal, "Glocal (global in seq_a, local in seq_b) alignment score (affine gap penalty).");
    NWG_HARD("glocal_grad", Linear, Glocal, "Glocal: returns (score, AlignParams grad) — hard subgradient (linear gap).");
    NWG_HARD("glocal_affine_grad", Affine, Glocal, "Glocal: returns (score, AlignParams grad) — hard subgradient (affine gap).");
    // The soft path has no integer form (it is a computation in exp/log space), so an
    // integer T binds no soft function at all rather than one that always raises.
    if constexpr (std::is_floating_point_v<T>) {
    NWG_SOFT("nw_soft_grad", Linear, Global, "NW global: returns (log_Z, AlignParams grad) — soft gradient (linear gap).");
    NWG_SOFT("sw_soft_grad", Linear, Local,  "SW local: returns (log_Z, AlignParams grad) — soft gradient (linear gap).");
    NWG_SOFT("nw_affine_soft_grad", Affine, Global, "NW global: returns (log_Z, AlignParams grad) — soft gradient (affine gap).");
    NWG_SOFT("sw_affine_soft_grad", Affine, Local,  "SW local: returns (log_Z, AlignParams grad) — soft gradient (affine gap).");
    NWG_SOFT("glocal_soft_grad", Linear, Glocal, "Glocal: returns (log_Z, AlignParams grad) — soft gradient (linear gap).");
    NWG_SOFT("glocal_affine_soft_grad", Affine, Glocal, "Glocal: returns (log_Z, AlignParams grad) — soft gradient (affine gap).");
    }
#undef NWG_SCORE
#undef NWG_PROBLEM
#undef NWG_HARD
#undef NWG_SOFT
#undef NWG_CONV_ARGS
#undef NWG_BASE_ARGS
#undef NWG_TRACK_ARGS
#undef NWG_TRACK_DOC
}

static nb::object numpy_1d(const std::vector<double>& v) {
    double* buf = new double[v.size() ? v.size() : 1];
    std::copy(v.begin(), v.end(), buf);
    nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    size_t shape[1] = {v.size()};
    return nb::cast(nb::ndarray<nb::numpy, double>(buf, 1, shape, owner));
}

// ── The k best alignments (kbest.hpp; compiled in kbest.cpp) ─────────────────
// The iterator the bindings hand out: the enumeration plus the optional limits, one lock
// (next() runs with the GIL released).
template <class T>
struct KBestIter {
    KBestT<T> gen;
    long long max_count = -1;            // -1: none
    bool has_min = false;
    double min_score = 0;
    std::unique_ptr<std::mutex> mu = std::make_unique<std::mutex>();
};
static long long kbest_max_count(nb::handle h) {
    if (h.is_none()) return -1;
    const long long v = nb::cast<long long>(h);
    if (v < 0) throw nb::value_error("nwgrad: max_count must be >= 0 (or None)");
    return v;
}
template <class T>
static KBestIter<T> kbest_iter(KBestT<T>&& g, nb::handle max_count, nb::handle min_score) {
    KBestIter<T> it{std::move(g)};
    it.max_count = kbest_max_count(max_count);
    if (!min_score.is_none()) { it.has_min = true; it.min_score = nb::cast<double>(min_score); }
    return it;
}
// A pair's own settings: its sequences, params, gap model, mode and free ends, tracks.
template <class T>
static KBestIter<T> kbest_of_pair(SeqPairT<T>& self, nb::handle max_count, nb::handle min_score) {
    if (self.grad_mode() == GradMode::Soft)
        throw nb::value_error("nwgrad: alignments() enumerates Viterbi (hard) paths; this pair's grad_mode "
                              "is \"soft\" (construct it with grad_mode \"hard\" or \"none\")");
    const AlignParams& p = self.batch().visit([](auto& e) -> const AlignParams& { return e.params(); });
    std::vector<uint16_t> tk, gk;
    if (self.tracked()) { tk = self.track(); gk = self.gap_track(); }
    const int sg = self.align_mode() == AlignMode::Glocal ? self.free_ends() : kSgGlocal;
    const std::string a = self.seq_a(), b = self.seq_b();
    std::optional<KBestT<T>> g;
    {
        GilRelease rel;
        g.emplace(a, b, p, static_cast<int>(self.gap_model()), static_cast<int>(self.align_mode()), sg, kBackendAuto,
                  std::move(tk), std::move(gk));
    }
    return kbest_iter(std::move(*g), max_count, min_score);
}
#define NWGRAD_KBEST_ORDER_DOC \
    "Order: by score as the DP accumulates it (the table's precision and rounding; a float32\n" \
    "re-score of the same moves may differ in the last bits), best first; equal scores in a\n" \
    "fixed order (the end cell row-major, state M / gap in B / gap in A, then the traceback's\n" \
    "own preferences, recursively), so #1 is align()'s path under traceback \"pointers\" or\n" \
    "\"scores\" (and \"auto\" wherever it runs those), bit for bit.  Distinct: no two share\n" \
    "start cell, end cell and moves.  Local yields its empty alignment (score 0, at (0, 0))\n" \
    "once, among the score-0 ones before every other.  Each next() computes one more path\n" \
    "(the tables are kept until the iterator is exhausted, closed by a limit, or dropped).\n" \
    "max_count: stop after that many; min_score: stop at the first path scoring below it."
#define NWGRAD_KBEST_PAIR_DOC \
    "The pair's distinct alignments, best first, lazily: an iterator of RankedAlignment\n" \
    "(its sequences, params, gap model, mode, free ends and tracks; the full DP).\n" \
    NWGRAD_KBEST_ORDER_DOC

template <class T>
static void bind_kbest(nb::module_& m, const char* sfx_cls, const char* sfx_fn) {
    using KA = KBestAlignmentT<T>;
    using KI = KBestIter<T>;
    // (static: the names and the docstring must outlive the registration)
    static const std::string an = std::string("RankedAlignment") + sfx_cls;
    static const std::string in = std::string("AlignmentIterator") + sfx_cls;
    static const std::string fn = std::string("alignments") + sfx_fn;
    static const std::string doc =
        std::string("The distinct alignments of seq_a against seq_b, best first, lazily: an\n"
                    "iterator of RankedAlignment") + sfx_cls +
        (std::is_same_v<T, float> ? std::string(" (float32 Viterbi; alignments_double, _int16, _int32,\n"
                                                "_int64 for the other precisions)") : std::string()) +
        ".  gap_model, mode, free_ends, kernel, track,\n"
        "gap_track as SeqPair's; band must be 0 (the full DP only).\n" NWGRAD_KBEST_ORDER_DOC;
    nb::class_<KA>(m, an.c_str(),
                   "One alignment of a k-best enumeration (alignments(), SeqPair.alignments()).")
        .def_prop_ro("score", &KA::score, "Its score, as the DP accumulated it.")
        .def_prop_ro("rank", &KA::rank, "Its place in the enumeration, from 1.")
        .def_prop_ro("start", &KA::start, "The DP cell it starts at: (residues of A, of B) before it.")
        .def_prop_ro("end", &KA::end, "The DP cell it ends at.")
        .def("aligned", &KA::aligned, "The alignment as a pair of gapped strings (seq_a, seq_b).")
        .def(
            "coordinates",
            [](const KA& s) {
                auto [ci, cj] = s.coordinates();
                const size_t k = ci.size();
                int64_t* buf = new int64_t[2 * k];
                std::copy(ci.begin(), ci.end(), buf);
                std::copy(cj.begin(), cj.end(), buf + k);
                nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
                size_t shape[2] = {2, k};
                return nb::ndarray<nb::numpy, int64_t>(buf, 2, shape, owner);
            },
            "Biopython-style coordinates, int64 shape (2, k), as SeqPair.coordinates().")
        .def(
            "formatted",
            [](const KA& self, int width) {
                auto [a, b] = self.aligned();
                return format_alignment(a, b, width);
            },
            nb::arg("width") = 60, "Pretty-printed alignment block, wrapped at `width` columns.")
        .def_prop_ro(
            "grad",
            [](const KA& self) {
                GilRelease rel;
                return self.grad();
            },
            "The hard gradient of this path's score with respect to the params, as\n"
            "SeqPair.score_and_grad() returns it (K sets when tracked).  Computed on first\n"
            "access, then cached.")
        .def_prop_ro("_grad_ready", &KA::grad_ready)
        .def("__repr__", [](const KA& s) {
            return an + "(rank=" + std::to_string(s.rank()) + ", score=" + nb::repr(nb::cast(s.score())).c_str() + ")";
        });
    nb::class_<KI>(m, in.c_str(), "A lazy k-best enumeration: iterate it for RankedAlignment objects.")
        .def("__iter__", [](nb::handle self) { return self; })
        .def("__next__", [](KI& it) {
            std::optional<KA> r;
            {
                GilRelease rel;
                std::lock_guard<std::mutex> lk(*it.mu);
                if (it.max_count < 0 || it.gen.yielded() < static_cast<size_t>(it.max_count)) {
                    r = it.gen.next();
                    if (r && it.has_min && r->score() < it.min_score) r.reset();
                }
                if (!r) it.gen.close();
            }
            if (!r) throw nb::stop_iteration();
            return std::move(*r);
        })
        .def_prop_ro("yielded", [](KI& it) { std::lock_guard<std::mutex> lk(*it.mu); return it.gen.yielded(); },
                     "How many alignments it has yielded.")
        .def_prop_ro("exhausted", [](KI& it) { std::lock_guard<std::mutex> lk(*it.mu); return it.gen.exhausted(); },
                     "Whether it is finished (every path yielded, or a limit reached).")
        .def_prop_ro("_bookkeeping", [](KI& it) { std::lock_guard<std::mutex> lk(*it.mu); return it.gen.bookkeeping(); });
    m.def(
        fn.c_str(),
        [](const std::string& seq_a, const std::string& seq_b, const AlignParams& params,
           const std::string& gap_model, const std::string& mode, nb::handle free_ends,
           const std::string& kernel, nb::handle track, nb::handle gap_track, int band,
           nb::handle max_count, nb::handle min_score) {
            const ModeSpec ms = parse_mode_spec(mode, free_ends);
            const GapModel gm = parse_gap_model(gap_model);
            const int be = parse_backend(kernel);
            auto tk = to_track(track, "track"), gk = to_track(gap_track, "gap_track");
            std::optional<KBestT<T>> g;
            {
                GilRelease rel;
                g.emplace(seq_a, seq_b, params, static_cast<int>(gm), static_cast<int>(ms.am), ms.sg, be, std::move(tk),
                          std::move(gk), band);
            }
            return kbest_iter(std::move(*g), max_count, min_score);
        },
        nb::arg("seq_a"), nb::arg("seq_b"), nb::arg("params"), nb::kw_only(),
        nb::arg("gap_model") = "affine", nb::arg("mode") = "global",
        nb::arg("free_ends").none() = nb::none(), nb::arg("kernel") = "auto",
        nb::arg("track").none() = nb::none(), nb::arg("gap_track").none() = nb::none(),
        nb::arg("band") = 0,
        nb::arg("max_count").none() = nb::none(), nb::arg("min_score").none() = nb::none(),
        doc.c_str());
}

// ── SeqPair: a standalone pair, or a view of pair i of a batch ───────────────
template<class T>
static void bind_seq_pair(nb::module_& m, const char* name) {
    using SP = SeqPairT<T>;
    nb::class_<SP>(m, name, nb::dynamic_attr())
        .def(
            "__init__",
            [](SP* self, const std::string& seq_a, const std::string& seq_b,
               const AlignParams& params, const std::string& gap_model,
               const std::string& mode, const std::string& grad_mode,
               const std::string& kernel, const std::string& traceback,
               nb::handle track, nb::handle gap_track, nb::handle free_ends) {
                const ModeSpec ms = parse_mode_spec(mode, free_ends);
                new (self) SP(seq_a, seq_b, params, parse_gap_model(gap_model),
                              ms.am, parse_grad_mode<GradMode>(grad_mode),
                              parse_backend(kernel), parse_traceback(traceback),
                              to_track(track, "track"), to_track(gap_track, "gap_track"));
                if (ms.sg != kSgGlocal) self->set_free_ends(ms.sg);
            },
            nb::arg("seq_a"), nb::arg("seq_b"), nb::arg("params"),
            nb::arg("gap_model") = "affine", nb::arg("mode") = "global",
            nb::arg("grad_mode") = "hard", nb::arg("kernel") = "auto",
            nb::arg("traceback") = "auto", nb::kw_only(),
            nb::arg("track").none() = nb::none(), nb::arg("gap_track").none() = nb::none(),
            nb::arg("free_ends").none() = nb::none(),
            "One sequence pair, aligned on the calling thread.\n"
            "  gap_model : \"linear\" | \"affine\"\n"
            "  mode      : \"global\" | \"local\" | \"glocal\" | \"overlap\" | \"semiglobal\"\n"
            "              (with free_ends) — see SeqPairBatch.\n"
            "  grad_mode : \"hard\" | \"soft\" | \"none\"\n"
            "  kernel    : \"auto\" (default) | \"scalar_fallback\" | \"sse2\" | \"avx2\" |\n"
            "              \"avx512\" | \"neon\" — bit-exact speed knob (Viterbi path).\n"
            "  traceback : \"auto\" (default) | \"pointers\" | \"scores\" | \"hirschberg\"\n"
            "              | \"hirschberg_pmax\" — see SeqPairBatch.\n"
            "  track / gap_track (keyword): parameter sets per residue of seq_a and per DP\n"
            "              row for gaps in seq_a — see SeqPairBatch.\n"
            "A pair taken from a batch (batch[i]) is a view of that batch's pair i: its\n"
            "results are the batch's, and its settings (params, fill, soft options,\n"
            "hb_cutoff) are the batch's too — set them on the batch.")
        .def(
            "set_params",
            [](SP& self, const AlignParams& params) { self.set_params(params); },
            nb::arg("params"),
            "Swap alignment parameters (a standalone pair; a batch's pair takes the\n"
            "batch's set_params).  Invalidates the score, gradient and stored path\n"
            "(aligned() raises until the next align); guide_j is kept for banded_align().")
        // A soft batch's pair: the soft-defer unit's entry points (seq_pair_batch.hpp,
        // nwgrad_soft_*), which the engine units do not compile; anything else as before.
        .def("align",
             [](SP& self, bool keep_paths) {
                 if constexpr (std::is_floating_point_v<T>)
                     if (self.grad_mode() == GradMode::Soft) return nwgrad_soft_align(self, keep_paths);
                 return self.align(keep_paths);
             },
             nb::arg("keep_paths") = true,
             "Full computation. Returns the score and publishes the configured gradient\n"
             "immediately (grad is None in none mode). Stores the path by default.")
        .def("banded_align",
             [](SP& self, int bandwidth, bool keep_paths) {
                 if constexpr (std::is_floating_point_v<T>)
                     if (self.grad_mode() == GradMode::Soft)
                         return nwgrad_soft_banded_align(self, bandwidth, keep_paths);
                 return self.banded_align(bandwidth, keep_paths);
             },
             nb::arg("bandwidth"),
             nb::arg("keep_paths") = true,
             "Compute around the cached guide. Returns the score and publishes the\n"
             "configured gradient immediately. Requires an established guide.")
        // Through the member pointer, as .def(&SP::score_and_grad) did: a direct call
        // would let this unit inline the (in-class) member, and the engine unit's copy --
        // with what only it reaches -- would lose its last reference and be dropped by
        // --gc-sections, moving the engine code behind it (AGENTS.md, "Code placement").
        .def("score_and_grad",
             [plain = &SP::score_and_grad](SP& self, bool keep_paths) {
                 if constexpr (std::is_floating_point_v<T>)
                     if (self.grad_mode() == GradMode::Soft) {
                         nwgrad_soft_align(self, keep_paths);
                         return std::pair<double, AlignParams>{self.score(), self.grad()};
                     }
                 return (self.*plain)(keep_paths);
             },
             nb::arg("keep_paths") = true,
             "Full DP with immediate gradient. Returns (score, AlignParams grad).\n"
             "keep_paths=True preserves aligned()/coordinates() availability; False\n"
             "skips storing the path. Raises if grad_mode is \"none\".")
        .def("drop_paths", &SP::drop_paths,
             "Free the stored path and reusable scratch memory; scores, gradients and guides survive.")
        .def("aligned", &SP::aligned,
             "Return the alignment as a pair of gapped strings (seq_a, seq_b).")
        .def(
            "coordinates",
            [](const SP& s) {
                auto [ci, cj] = s.coordinates();
                const size_t k = ci.size();
                int64_t* buf = new int64_t[2 * k];
                std::copy(ci.begin(), ci.end(), buf);
                std::copy(cj.begin(), cj.end(), buf + k);
                nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
                size_t shape[2] = {2, k};
                return nb::ndarray<nb::numpy, int64_t>(buf, 2, shape, owner);
            },
            "The alignment as Biopython-style coordinates: an int64 array of shape (2, k),\n"
            "row 0 positions in seq_a and row 1 in seq_b, with a column at the start, at\n"
            "each change between aligned and gap columns, and at the end.  Pass it to\n"
            "Bio.Align.Alignment([seq_a, seq_b], coordinates).  A local alignment starts\n"
            "where its path starts.  Same availability as aligned().")
        .def("cigar", &SP::cigar, nb::kw_only(),
             nb::arg("extended") = false, nb::arg("soft_clip") = false,
             "The alignment as a SAM CIGAR string, seq_a the query and seq_b the\n"
             "reference: M aligned, I a residue of seq_a against a gap, D a residue of\n"
             "seq_b against a gap.  extended=True writes = / X (equal / unequal symbols)\n"
             "for M.  soft_clip=True adds the parts of seq_a outside a local alignment as\n"
             "leading / trailing S (a global alignment has none); the reference start is\n"
             "coordinates()[1, 0].  Same availability as aligned().")
        .def(
            "formatted",
            [](const SP& self, int width) {
                auto [a, b] = self.aligned();
                return format_alignment(a, b, width);
            },
            nb::arg("width") = 60,
            "Pretty-printed alignment block, wrapped at `width` columns (0 = no wrap).")
        .def_prop_ro(
            "score",
            [](const SP& self) -> nb::object {
                if (!self.score_valid()) return nb::none();
                return nb::cast(self.score());
            },
            "Alignment score, or None if not yet computed.")
        .def_prop_ro(
            "grad",
            [](const SP& self) -> nb::object {
                if (!self.grad_valid()) return nb::none();
                return nb::cast(self.grad());
            },
            "Gradient as an AlignParams object, or None if not computed.")
        .def_prop_ro(
            "guide_j",
            [](SP& self) -> nb::object {
                if (!self.path_valid()) return nb::none();
                if constexpr (std::is_floating_point_v<T>)
                    if (self.grad_mode() == GradMode::Soft) return nb::cast(nwgrad_soft_guide_j(self));
                return nb::cast(self.guide_j());
            },
            "Current alignment as a guide_j vector (length m+1), or None.")
        .def_prop_ro("traceback",
                     [](const SP& s) { return traceback_name(s.traceback()); },
                     "The resolved traceback mode (never \"auto\"): \"pointers\" | \"scores\" |\n"
                     "\"hirschberg\" | \"hirschberg_pmax\" — see SeqPairBatch.traceback.")
        .def_prop_ro("path_valid",  &SP::path_valid)
        .def_prop_ro("score_valid", &SP::score_valid)
        .def_prop_ro("grad_valid",  &SP::grad_valid)
        .def_prop_ro("stored_path_valid", &SP::stored_path_valid,
                     "Whether a stored path is available (aligned(), coordinates(), cigar()).")
        .def_prop_rw(
            "hb_cutoff",
            [](const SP& s) { return s.hb_cutoff(); },
            [](SP& s, int v) { s.set_hb_cutoff(v); },
            "Hirschberg base-case size in rows — see SeqPairBatch.hb_cutoff.")
        .def_prop_rw(
            "fill",
            [](const SP& s) { return s.rowwise_full() ? "rowwise" : "striped"; },
            [](SP& s, const std::string& v) { s.set_rowwise_full(parse_fill(v)); },
            "Full-DP simd fill at double precision — see SeqPairBatch.fill.")
        .def_prop_rw(
            "soft_impl",
            [](const SP& s) { return soft_impl_name(s.soft_impl()); },
            [](SP& s, const std::string& v) { s.set_soft_impl(parse_soft_impl(v)); },
            NWGRAD_SOFT_IMPL_DOC)
        .def_prop_rw(
            "soft_precision",
            [](const SP& s) { return (std::is_same_v<T, float> && s.soft_f32()) ? "float32" : "double"; },
            [](SP& s, const std::string& v) {
                if (v == "float32") {
                    if constexpr (!std::is_same_v<T, float>)
                        throw std::invalid_argument("nwgrad: soft_precision=\"float32\" needs a float32 "
                                                    "SeqPair / SeqPairBatch (the *Double classes run double)");
                    s.set_soft_f32(true);
                } else if (v == "double") s.set_soft_f32(false);
                else throw std::invalid_argument("nwgrad: soft_precision must be \"float32\" or \"double\", got \"" + v + "\"");
            },
            NWGRAD_SOFT_PREC_DOC)
        .def_prop_rw(
            "soft_temperature",
            [](const SP& s) { return s.soft_temperature(); },
            [](SP& s, double v) { s.set_soft_temperature(v); },
            NWGRAD_SOFT_TEMP_DOC)
        .def("alignments",
             [](SP& self, nb::handle max_count, nb::handle min_score) {
                 return kbest_of_pair(self, max_count, min_score);
             },
             nb::kw_only(), nb::arg("max_count").none() = nb::none(), nb::arg("min_score").none() = nb::none(),
             NWGRAD_KBEST_PAIR_DOC)
        .def_prop_ro("gap_model", [](const SP& s) { return gap_model_name(s.gap_model()); })
        .def_prop_ro("mode",      [](const SP& s) { return mode_spec_name(s.align_mode(), s.free_ends()); })
        .def_prop_ro("free_ends", [](const SP& s) { return free_ends_tuple(s.align_mode(), s.free_ends()); },
                     "(a_begin, a_end, b_begin, b_end): which flanks are free (None for local).")
        .def_prop_ro("grad_mode", [](const SP& s) { return grad_mode_name(s.grad_mode()); })
        .def_prop_ro("seq_a", [](const SP& s) { return s.seq_a(); })
        .def_prop_ro("seq_b", [](const SP& s) { return s.seq_b(); })
        .def_prop_ro("track", [](const SP& s) -> nb::object {
            if (!s.tracked()) return nb::none();
            return nb::cast(s.track());
        }, "The pair's parameter set per residue of seq_a (None when not tracked).")
        .def_prop_ro("gap_track", [](const SP& s) -> nb::object {
            if (!s.tracked()) return nb::none();
            return nb::cast(s.gap_track());
        }, "The pair's parameter set per DP row 0..len(seq_a) for gaps in seq_a (None when\n"
           "not tracked).");
}

// ── SeqPairBatch ─────────────────────────────────────────────────────────────
#define NWG_BATCH_TRACKS_DOC \
            "Tracks.  params may hold K parameter sets (AlignParams.from_arrays /\n" \
            "AlignParams.stack); each residue of sequence A is then scored by the set its\n" \
            "track names.  tracks: one sequence per pair, len(seqs_a[i]) set indices in\n" \
            "[0, K); gap_tracks: one per pair, len(seqs_a[i]) + 1 indices, the set of each\n" \
            "DP row 0..len(A) for gaps in A.  Either may be None (every pair defaults), or an\n" \
            "entry None (that pair defaults): the track to all set 0, the gap track to\n" \
            "row 0 -> track[0] and row i -> track[i-1].  Within row i (1-based, after\n" \
            "residue i-1 of A): a match uses set track[i-1]'s matrix; a gap in B there\n" \
            "(A's residue against '-') costs track[i-1]'s gap_extend_b, plus its\n" \
            "gap_open_b if the gap run starts in that row; a gap in A within row i costs\n" \
            "gap_tracks[i]'s gap_open_a / gap_extend_a.  The gradient then has K sets\n" \
            "too.  A batch with tracks (or K > 1) is TRACKED: every pair carries tracks,\n" \
            "and every set_params() must keep K.  Its hard gradients are stored as paths\n" \
            "(2 bits per step) and summed on demand, so memory does not grow with K.\n" \
            "Either may also be ONE flat 1-D integer numpy array: every pair's entries\n" \
            "concatenated in pair order (sum(len(a)) for tracks, sum(len(a) + 1) for\n" \
            "gap_tracks) — no per-pair Python objects, much cheaper for many pairs."

template<class T>
static void bind_seq_pair_batch(nb::module_& m, const char* name) {
    using SPB = SeqPairBatchT<T>;
    using SP  = SeqPairT<T>;
    nb::class_<SPB>(m, name, nb::dynamic_attr())
        .def(
            "__init__",
            [](SPB* self, const SeqViews& seqs_a,
               const SeqViews& seqs_b, const AlignParams& params,
               int n_threads, const std::string& traceback, const std::string& gap_model,
               const std::string& mode, const std::string& grad_mode, const std::string& kernel,
               nb::handle tracks, nb::handle gap_tracks, nb::handle free_ends) {
                const ModeSpec ms = parse_mode_spec(mode, free_ends);
                const auto [la, lg] = track_lengths(seqs_a.v);
                const auto tk = to_tracks(tracks, la, "tracks");
                const auto gk = to_tracks(gap_tracks, lg, "gap_tracks");
                new (self) SPB(seqs_a.v, seqs_b.v, params, parse_gap_model(gap_model),
                               ms.am, parse_grad_mode<GradMode>(grad_mode),
                               n_threads, parse_traceback(traceback), parse_backend(kernel),
                               tk.view(), gk.view());
                if (ms.sg != kSgGlocal) self->set_free_ends(ms.sg);
            },
            nb::arg("seqs_a"), nb::arg("seqs_b"), nb::arg("params"), nb::kw_only(),
            nb::arg("n_threads") = 0, nb::arg("traceback") = "auto",
            nb::arg("gap_model") = "affine", nb::arg("mode") = "global",
            nb::arg("grad_mode") = "hard", nb::arg("kernel") = "auto",
            nb::arg("tracks").none() = nb::none(), nb::arg("gap_tracks").none() = nb::none(),
            nb::arg("free_ends").none() = nb::none(),
            "A batch of the pairs (seqs_a[i], seqs_b[i]) under params, of ONE problem\n"
            "type, aligned in parallel.  The pairs are given here, once: sequences are\n"
            "validated and encoded in parallel (a bad character raises), and the batch\n"
            "keeps an owned copy of params (set_params() replaces it).  gap_model, mode,\n"
            "grad_mode, n_threads and traceback as in SeqPairBatch(n_threads, traceback)\n"
            "below; kernel: the Viterbi backend (\"auto\").\n"
            "\n"
            NWG_BATCH_TRACKS_DOC)
        .def(
            "__init__",
            [](SPB* self, int n_threads, const std::string& traceback,
               const std::string& gap_model, const std::string& mode,
               const std::string& grad_mode, nb::handle free_ends) {
                const ModeSpec ms = parse_mode_spec(mode, free_ends);
                new (self) SPB(parse_gap_model(gap_model), ms.am,
                               parse_grad_mode<GradMode>(grad_mode), n_threads,
                               parse_traceback(traceback));
                if (ms.sg != kSgGlocal) self->set_free_ends(ms.sg);
            },
            nb::arg("n_threads") = 0, nb::arg("traceback") = "auto", nb::kw_only(),
            nb::arg("gap_model") = "affine", nb::arg("mode") = "global",
            nb::arg("grad_mode") = "hard", nb::arg("free_ends").none() = nb::none(),
            "A batch of sequence pairs of ONE problem type, aligned in parallel.\n"
            "  gap_model : \"affine\" (default) | \"linear\"\n"
            "  mode      : \"global\" (default) | \"local\" | \"glocal\" | \"overlap\"\n"
            "              | \"semiglobal\".  The semi-global family frees flanks: a free\n"
            "              flank's residues are left unaligned at no cost.  \"semiglobal\"\n"
            "              takes free_ends=(a_begin, a_end, b_begin, b_end) as four booleans\n"
            "              or the names of the free ones, e.g. (\"a_begin\", \"b_end\"): any\n"
            "              of the 16 sets.  None free is global's DP; (b_begin, b_end) is\n"
            "              \"glocal\" (A within B); all four is \"overlap\".  The end, among\n"
            "              equal optima, is the first candidate cell in row-major order\n"
            "              (seq_a's index, then seq_b's), the state by M > X > Y.  Other ends\n"
            "              than glocal's run each pair's own fill (not fill=\"interpair\"),\n"
            "              traceback pointers (auto, grid and the hirschberg modes run as\n"
            "              pointers), the log-space soft path, and no guide band.\n"
            "  grad_mode : \"hard\" (default) | \"soft\" | \"none\"\n"
            "     — fixed at construction, including on an empty batch.\n"
            "  n_threads=0 (default) uses the PHYSICAL core count among the CPUs this\n"
            "  process may run on (its affinity mask; falling back to the allowed\n"
            "  logical count): this DP is stall-bound, so SMT siblings\n"
            "  contend and the logical count measured up to 1.44x slower.  A\n"
            "  negative n_threads raises ValueError.\n"
            "  traceback : \"auto\" (default) | \"pointers\" | \"scores\" | \"hirschberg\"\n"
            "              | \"hirschberg_pmax\"\n"
            "     — what the DP retains in order to recover predecessors.\n"
            "     \"auto\": affine Full at float32 uses \"hirschberg_pmax\" for both\n"
            "     global and local; at float64, global uses \"hirschberg\" and local\n"
            "     uses \"pointers\".  Under auto, float64 global and local float32 /\n"
            "     integer pairs (and int64 global) of up to 2**25 cells (float64 global\n"
            "     2**26) run AS pointers\n"
            "     (bit-exact with it) and split only above that: with 1 B/cell codes\n"
            "     pointers measured faster there.  Linear uses pointers (small problems\n"
            "     keep scores); banded uses score tables.  The prefix-max carry is\n"
            "     1.5-3.9x faster on homologous data, with measured float32 shortfall\n"
            "     ~5e-4.  Ask for \"hirschberg\" to use the exact carry.\n"
            "     \"pointers\" records the predecessors in 1 byte/cell during the fill;\n"
            "     \"scores\" keeps VM/VX/VY and re-derives the argmax (12 B/cell).  Those\n"
            "     two are bit-identical; pointers is smaller and 1.4-2.2x faster.\n"
            "     \"hirschberg\" is divide-and-conquer in O(n) memory at ~2x the cell\n"
            "     work; it never splits below hb_cutoff, so pairs that short run the\n"
            "     exact pointers fill and are bit-exact, and only longer pairs take a\n"
            "     valid-but-different subgradient.  Full DP only, affine or linear,\n"
            "     global or local; asking for it on a banded problem throws.\n"
            "     Above hb_cutoff it needs non-negative gap penalties (linear ignores\n"
            "     opens).  An explicit request raises on negative penalties; auto\n"
            "     uses pointers instead, increasing memory from linear to O(m*n).\n"
            "     \"hirschberg_pmax\" is the same algorithm with the VY gap carry\n"
            "     computed by a closed-form prefix max instead of the serial chain.\n"
            "     It is the ONE mode here that can return a SUBOPTIMAL path: the ramp\n"
            "     k*gap_extend_a is added and subtracted again, costing a rounding that\n"
            "     grows with the column index.  It is the float32 \"auto\" default and\n"
            "     opt-in at double; it stays bit-identical across ISA levels but not\n"
            "     with any other mode.\n"
            "Pairs live in the batch's own arrays (codes, scores, guides, gradients, a few\n"
            "hundred bytes per pair) and are aligned on per-thread buffers.\n"
            "This form makes a batch WITHOUT pairs: for align() (streaming, nothing kept\n"
            "per pair).  To keep pairs, give them to the constructor:\n"
            "SeqPairBatch(seqs_a, seqs_b, params, ...).")
        .def("__len__", &SPB::size)
        .def(
            "__getitem__",
            [](nb::object self_obj, std::int64_t i) -> nb::object {
                SPB& self = nb::cast<SPB&>(self_obj);
                const std::int64_t n = static_cast<std::int64_t>(self.size());
                if (i < 0) i += n;
                if (i < 0 || i >= n) throw nb::index_error("SeqPairBatch index out of range");
                nb::object w = nb::cast(SP(self, static_cast<size_t>(i)));
                w.attr("_owner") = self_obj;   // the view keeps its batch alive
                return w;
            },
            nb::arg("i"),
            "Pair i as a SeqPair view (score, grad, guide_j, aligned(), ...).")
        .def(
            "set_params",
            [](SPB& self, const AlignParams& params) { BatchTouch touch(&self); self.set_params(params); },
            nb::arg("params"),
            "Set the params of every pair (one alphabet).  Clears the cached scores,\n"
            "gradients and stored paths; guides stay, for banded_grad().")
        .def(
            "score_and_grad",
            [](SPB& self, bool keep_paths) {
                BatchCall call(&self);
                if constexpr (std::is_floating_point_v<T>)
                    if (self.grad_mode() == GradMode::Soft) return nwgrad_soft_score_and_grad(self, keep_paths);
                return self.score_and_grad(keep_paths);
            },
            nb::arg("keep_paths") = false,
            "Full DP on every pair: score, guide and (unless grad_mode \"none\") gradient,\n"
            "cached per pair.  keep_paths=True also stores each alignment path\n"
            "(batch[i].aligned() / .coordinates(); a few bytes per column).  Returns the\n"
            "sum of scores, in pair order.\n\n"
            "Threads: this call, banded_grad(), align(), cigars() and (on large batches)\n"
            "compute_grad() / weighted_grad() release the GIL, so other Python threads run\n"
            "meanwhile.  Calls on one batch from several threads run one after the other,\n"
            "and set_params(), scores(), grads() and drop_paths() wait for a running call.\n"
            "Do not otherwise use a batch, or a pair view of it, from another thread while\n"
            "a call on it runs.  nwgrad._tuning.set_gil_release(False) holds the GIL.")
        .def(
            "banded_grad",
            [](SPB& self, int bandwidth, bool keep_paths) {
                BatchCall call(&self);
                if constexpr (std::is_floating_point_v<T>)
                    if (self.grad_mode() == GradMode::Soft)
                        return nwgrad_soft_banded_grad(self, bandwidth, keep_paths);
                return self.banded_grad(bandwidth, keep_paths);
            },
            nb::arg("bandwidth"), nb::arg("keep_paths") = false,
            "Banded re-align + gradient around each pair's cached guide path: run\n"
            "score_and_grad() once, then set_params() + banded_grad(bw) after each update;\n"
            "no full DP is run.  Returns the sum of scores.")
        .def(
            "align",
            [](const SPB& self, const SeqViews& sa,
               const SeqViews& sb, const AlignParams& params, int band,
               const std::vector<std::string>& aligned_a, const std::vector<std::string>& aligned_b,
               const std::string& kernel, nb::handle tracks, nb::handle gap_tracks) {
                const auto& seqs_a = sa.v;
                const auto& seqs_b = sb.v;
                if (seqs_a.size() != seqs_b.size())
                    throw nb::value_error("nwgrad: align() needs seqs_a and seqs_b of equal length");
                const auto [la, lg] = track_lengths(seqs_a);
                auto tk = to_tracks(tracks, la, "tracks");
                auto gk = to_tracks(gap_tracks, lg, "gap_tracks");
                const bool guides = !aligned_a.empty() || !aligned_b.empty();
                if (guides && (aligned_a.size() != seqs_a.size() || aligned_b.size() != seqs_a.size()))
                    throw nb::value_error("nwgrad: aligned_a / aligned_b need one entry per pair");
                std::vector<ProblemInstance> problems(seqs_a.size());
                for (size_t i = 0; i < seqs_a.size(); ++i) {
                    problems[i].seq_a = seqs_a[i];
                    problems[i].seq_b = seqs_b[i];
                    // Straight through guide_j_from_aligned, which validates the two
                    // strings (as BatchAligner.align did); make_guide would read an empty
                    // string as "no guide" and silently band around the diagonal.
                    if (guides) problems[i].guide_j = guide_j_from_aligned(aligned_a[i], aligned_b[i]);
                }
                StreamTracks st;
                st.tracks = tk.view();
                st.gap_tracks = gk.view();
                const int backend = parse_backend(kernel);
                // What the call reads from the caller, made ours before the GIL goes: the
                // params (the caller's object may be changed in place by another thread)
                // and the strings the views point into (its list may lose them).
                std::optional<AlignParams> own_params;
                if (gil_detail::on()) own_params.emplace(params);
                const nb::object keep_a = own_strs(sa), keep_b = own_strs(sb);
                BatchCall call(&self);
                return self.align(problems, own_params ? *own_params : params, band, backend, st);
            },
            nb::arg("seqs_a"), nb::arg("seqs_b"), nb::arg("params"), nb::arg("band") = 0,
            nb::arg("aligned_a") = std::vector<std::string>{},
            nb::arg("aligned_b") = std::vector<std::string>{}, nb::arg("kernel") = "auto",
            nb::kw_only(), nb::arg("tracks").none() = nb::none(), nb::arg("gap_tracks").none() = nb::none(),
            "Align (seqs_a[i], seqs_b[i]) under `params` WITHOUT adding them to the batch\n"
            "(what BatchAligner was): returns a BatchResult (scores, gradient summed over\n"
            "the pairs), storing nothing per pair, so memory stays O(threads).  Uses the\n"
            "batch's problem type, grad mode, threads and settings.  band > 0 bands every\n"
            "pair (aligned_a / aligned_b, one gapped string per pair, give the guides; the\n"
            "diagonal otherwise).  Soft: forward-backward only.  tracks / gap_tracks: as\n"
            "the constructor's; the summed gradient then has params' K sets.")
        .def("compute_grad", [](SPB& self) { BatchCall call(&self, self.size() >= kGilSumPairs); return self.compute_grad(); },
             nb::rv_policy::move,
             "The gradient summed over all pairs (cached; no DP).  Summed in fixed blocks\n"
             "of pairs, so it is bit-reproducible whatever n_threads.")
        .def("scores", [](const SPB& self) { BatchTouch touch(&self); return numpy_1d(self.scores()); },
             "The pairs' cached scores as a float64 array, in pair order.  Runs no\n"
             "alignment; raises if any pair has no valid score.")
        // Through the member pointers, as the plain .def(&SPB::...) did (see SeqPair's
        // score_and_grad below for why a direct call must not appear in this unit).
        .def("cigars",
             [plain = &SPB::cigars](const SPB& self, bool extended, bool soft_clip) {
                 BatchCall call(&self);
                 return (self.*plain)(extended, soft_clip);
             }, nb::kw_only(),
             nb::arg("extended") = false, nb::arg("soft_clip") = false,
             "Every pair's cigar() as a list of str, in pair order (built in parallel).\n"
             "Needs stored paths (score_and_grad(keep_paths=True)); raises if any pair\n"
             "has none.")
        .def(
            "weighted_grad",
            [](const SPB& self,
               nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> weights) {
                const double* w = weights.data();
                const size_t nw = weights.shape(0);
                BatchCall call(&self, self.size() >= kGilSumPairs);
                return self.weighted_grad(w, nw);
            },
            nb::arg("weights"), nb::rv_policy::move,
            "sum_i weights[i] * grad_i over the pairs' CACHED gradients, as one\n"
            "AlignParams.  Runs no alignment: call score_and_grad() first, derive the\n"
            "weights from scores() if they depend on them, then call this.  Summed in\n"
            "fixed blocks of pairs (in parallel), then over the blocks in order, so the\n"
            "result does not depend on n_threads.  Raises on an empty batch, on\n"
            "len(weights) != len(batch), and on a pair without a valid gradient.")
        .def(
            "grads",
            [](const SPB& self) {
                BatchTouch touch(&self);
                const size_t N = self.size();
                const size_t n = static_cast<size_t>(self.alphabet().size());   // throws if empty
                const bool tr = self.tracked();
                const size_t K = tr ? static_cast<size_t>(self.num_sets()) : 1;
                double* mats = new double[std::max<size_t>(N * K * n * n, 1)];
                nb::capsule mats_owner(mats, [](void* p) noexcept { delete[] static_cast<double*>(p); });
                double* gaps = new double[std::max<size_t>(N * K * 4, 1)];
                nb::capsule gaps_owner(gaps, [](void* p) noexcept { delete[] static_cast<double*>(p); });
                self.grads_into(mats, gaps);
                if (tr) {
                    size_t mats_shape[4] = {N, K, n, n};
                    size_t gaps_shape[3] = {N, K, 4};
                    return nb::make_tuple(nb::ndarray<nb::numpy, double>(mats, 4, mats_shape, mats_owner),
                                          nb::ndarray<nb::numpy, double>(gaps, 3, gaps_shape, gaps_owner));
                }
                size_t mats_shape[3] = {N, n, n};
                size_t gaps_shape[2] = {N, 4};
                return nb::make_tuple(nb::ndarray<nb::numpy, double>(mats, 3, mats_shape, mats_owner),
                                      nb::ndarray<nb::numpy, double>(gaps, 2, gaps_shape, gaps_owner));
            },
            "The pairs' CACHED gradients as two float64 arrays, in pair order:\n"
            "(matrices, gaps).  matrices has shape (N, n, n), rows and columns in the\n"
            "order of the batch's alphabet; gaps has shape (N, 4), with columns\n"
            "gap_open_a, gap_extend_a, gap_open_b, gap_extend_b.  Runs no alignment.\n"
            "Raises on an empty batch and on a pair without a valid gradient.  A tracked\n"
            "batch returns every pair's K sets: shapes (N, K, n, n) and (N, K, 4) —\n"
            "N*K*(n*n+4) doubles, so for many pairs prefer weighted_grad().")
        .def_prop_ro("tracked", [](const SPB& s) { return s.tracked(); },
                     "Whether the pairs carry tracks (SeqPairBatch(..., tracks=...) or K > 1 sets).")
        .def_prop_ro("num_sets", [](const SPB& s) { return s.num_sets(); },
                     "K, the number of parameter sets of the batch's params (0 when empty).")
        .def_prop_rw(
            "track_storage",
            [](const SPB& s) { return s.track_counts() ? "counts" : "paths"; },
            [](SPB& s, const std::string& v) {
                if      (v == "paths")  s.set_track_counts(false);
                else if (v == "counts") s.set_track_counts(true);
                else throw nb::value_error(
                    ("nwgrad: unknown track_storage \"" + v +
                     "\" (expected \"paths\" or \"counts\")").c_str());
            },
            "How a tracked batch keeps its hard gradients between score_and_grad() /\n"
            "banded_grad() and weighted_grad() / grads().\n"
            "  \"paths\" (default): each pair's alignment path, 2 bits a move, replayed\n"
            "     through the tracks on every read.  ~35 B a miRNA-sized pair.\n"
            "  \"counts\": each pair's per-set field counts, counted during the\n"
            "     traceback.  Reads are a plain sparse sum: measured 5-15% faster per\n"
            "     training step on linear gaps, about the same on affine, at ~10x the\n"
            "     memory (120-370 B a pair after a fill).\n"
            "Results are identical either way.  Changing it drops the stored hard\n"
            "gradients (scores and guides stay): run score_and_grad() or banded_grad()\n"
            "again.  No effect on an untracked batch or on soft gradients.")
        .def("drop_paths", [plain = &SPB::drop_paths](SPB& self) { BatchTouch touch(&self); (self.*plain)(); },
             "Free the stored alignment paths (score_and_grad(keep_paths=True)).")
        .def("_inter_plan",
             [](SPB& self, bool score_only) {
                 const auto c = self.inter_plan_counts(score_only);
                 return std::vector<size_t>(c.begin(), c.end());
             },
             nb::arg("score_only") = false,
             "UNSTABLE (nwgrad._tuning): the fill=\"interpair\" plan as the next call runs\n"
             "it, [pairs in shared groups, pairs on their own fill, groups].  score_only:\n"
             "the plan of a grad_mode \"none\" call without keep_paths (no byte budget:\n"
             "its score kernel keeps rows); else the plan of a call that keeps tables.  The\n"
             "score-only gather gate acts per group inside the call and is not reflected.")
        .def("_inter_groups",
             [](SPB& self, bool score_only) { return self.inter_plan_groups(score_only); },
             nb::arg("score_only") = false,
             "UNSTABLE (nwgrad._tuning): the plan's shared groups as lists of pair\n"
             "indices, in the order the call runs them (see _inter_plan).")
        .def("_guides_pending", &SPB::guides_pending,
             "UNSTABLE (tests): how many pairs' guides are pending, to be computed on\n"
             "first use (soft_guide \"eager\" and \"lazy\", grad_mode \"none\").")
        .def_prop_ro(
            "alphabet",
            [](const SPB& self) { return self.alphabet().symbols(); },
            "The symbols of the alphabet every pair in the batch shares.  Raises on an\n"
            "empty batch.")
        .def_prop_ro("gap_model", [](const SPB& s) { return gap_model_name(s.gap_model()); })
        .def_prop_ro("mode", [](const SPB& s) { return mode_spec_name(s.align_mode(), s.free_ends()); })
        .def_prop_ro("free_ends", [](const SPB& s) { return free_ends_tuple(s.align_mode(), s.free_ends()); },
                     "(a_begin, a_end, b_begin, b_end): which flanks are free (None for local).")
        .def_prop_ro("grad_mode", [](const SPB& s) { return grad_mode_name(s.grad_mode()); })
        .def_prop_rw(
            "schedule",
            [](const SPB& s) { return s.sorted_schedule() ? "sorted" : "dynamic"; },
            [](SPB& s, const std::string& v) {
                if      (v == "dynamic") s.set_sorted_schedule(false);
                else if (v == "sorted")  s.set_sorted_schedule(true);
                else throw nb::value_error(
                    ("nwgrad: unknown schedule \"" + v +
                     "\" (expected \"dynamic\" or \"sorted\")").c_str());
            },
            "Work-scheduling policy for score_and_grad() when fill is not \"interpair\".\n"
            "  \"dynamic\" (default): one atomic counter, tasks in insertion order.\n"
            "  \"sorted\": length-sorted equal-work chunks, one per thread, with a\n"
            "     reserve of the smallest tasks for threads that finish early.\n"
            "Bounds the DP memory high-water mark at sum-over-chunks rather than\n"
            "n_threads * the global maximum.  Results are identical either way.")
        .def_prop_rw(
            "fill",
            [](const SPB& s) {
                return s.inter_fill() ? "interpair" : s.rowwise_full() ? "rowwise" : "striped";
            },
            [](SPB& s, const std::string& v) {
                const auto [rowwise, inter] = parse_batch_fill(v);
                s.set_fill(rowwise, inter);
            },
            "How score_and_grad() and banded_grad() fill the DP.\n"
            "  \"interpair\" (default): several pairs at once, one per vector lane (W = 4\n"
            "     double / 8 float32 on AVX2), grouped by length (B lengths may differ by\n"
            "     up to 1.25x + 4 within a group).  Both precisions, both gap models,\n"
            "     any alphabet (over 8 letters: a per-row gathered profile), hard and\n"
            "     soft (the soft forward-backward is shared too), full DP and — affine,\n"
            "     hard — banded_grad().  Pairs it would slow down run their own fill in\n"
            "     the same pass: a group's tables past L2 (1.25 MiB; soft pass 512 KiB),\n"
            "     linear Global below 4 lanes or over 8 letters, Hirschberg pairs past\n"
            "     hb_cutoff, the scalar kernel, groups mixing params.  Measured on\n"
            "     nighthaven (AVX2): 0.2-0.5x striped's time on miRNA x site pairs.\n"
            "  \"striped\": every pair its own fill — the striped kernel at double, the\n"
            "     float32 / linear fills elsewhere.\n"
            "  \"rowwise\": as striped, but the full affine double fill is the row-wise\n"
            "     kernel (no lazy-F fixpoint; faster on short pairs than striped).\n"
            "Scores, paths and hard gradients are bit-identical whichever fill runs; soft\n"
            "results are tolerance-equal (the soft path is never bit-exact).\n"            "Applies to every pair in the batch.")
        .def_prop_rw(
            "soft_impl",
            [](const SPB& s) { return soft_impl_name(s.soft_impl()); },
            [](SPB& s, const std::string& v) { s.set_soft_impl(parse_soft_impl(v)); },
            NWGRAD_SOFT_IMPL_DOC "\nApplies to every pair in the batch.")
        .def_prop_rw(
            "soft_precision",
            [](const SPB& s) { return (std::is_same_v<T, float> && s.soft_f32()) ? "float32" : "double"; },
            [](SPB& s, const std::string& v) {
                if (v == "float32") {
                    if constexpr (!std::is_same_v<T, float>)
                        throw std::invalid_argument("nwgrad: soft_precision=\"float32\" needs a float32 "
                                                    "SeqPair / SeqPairBatch (the *Double classes run double)");
                    s.set_soft_f32(true);
                } else if (v == "double") s.set_soft_f32(false);
                else throw std::invalid_argument("nwgrad: soft_precision must be \"float32\" or \"double\", got \"" + v + "\"");
            },
            NWGRAD_SOFT_PREC_DOC)
        .def_prop_rw(
            "soft_temperature",
            [](const SPB& s) { return s.soft_temperature(); },
            [](SPB& s, double v) { s.set_soft_temperature(v); },
            NWGRAD_SOFT_TEMP_DOC "\nApplies to every pair in the batch.")
        .def_prop_rw(
            "soft_guide",
            [](const SPB& s) {
                return s.soft_guide_lazy() ? "lazy" : s.soft_guide_posterior() ? "posterior" : "eager";
            },
            [](SPB& s, const std::string& v) {
                bool lazy = false, post = false;
                if      (v == "eager")     {}
                else if (v == "lazy")      lazy = true;
                else if (v == "posterior") post = true;
                else throw nb::value_error(("nwgrad: unknown soft_guide \"" + v +
                                            "\" (expected \"eager\", \"lazy\" or \"posterior\")").c_str());
                s.set_soft_guide(lazy, post);
            },
            "When soft pairs compute their guide path (the Viterbi alignment that\n"
            "banded_grad()/banded_align() band around).\n"
            "  \"eager\" (default): the guide of the params scored: the Viterbi path\n"
            "     under the params score_and_grad() ran with, even after set_params().\n"
            "     Computed on first use (guide_j, banded_align, banded_grad) from a\n"
            "     snapshot of those params, so a call that never asks for it pays\n"
            "     nothing for it -- unless the guides were read after each of the last\n"
            "     two steps, then in the call; the same guide, bit for bit, either way.\n"
            "  \"lazy\": it does not; the guide is computed on first use (guide_j,\n"
            "     banded_align, banded_grad) under the params CURRENT THEN — after\n"
            "     set_params() it follows the new params.\n"
            "     Saves the whole Viterbi for loops that rescore in full each step and\n"
            "     never band (soft-score continuation); use eager to band around the\n"
            "     scored path.\n"
            "  \"posterior\": it does not either; the guide comes from the forward-backward\n"
            "     itself — per row of A the column of greatest posterior mass, made\n"
            "     non-decreasing — under the params scored.  A band centre at no Viterbi\n"
            "     cost, but the posterior's centre line, not the Viterbi path.\n"
            "Applies to every pair in the batch.")
        .def_prop_rw(
            "hb_cutoff",
            [](const SPB& s) { return s.hb_cutoff(); },
            [](SPB& s, int v) { s.set_hb_cutoff(v); },
            "Rows per block at which Hirschberg stops splitting and solves the block\n"
            "outright with the (vectorized) pointers fill.  Applies to every pair; ignored\n"
            "unless the traceback resolves to Hirschberg.  Default 512.  Under\n"
            "traceback=\"auto\", float64 global and float32 / integer local pairs (and\n"
            "int64 global) of up to 2**25 cells (float64 global 2**26) never split,\n"
            "whatever the cutoff.\n"
            "\n"
            "This is a THREE-way trade, not just a speed knob:\n"
            "  memory     the base case materializes (rows+1)*(cols+1) direction\n"
            "             bytes, so the cutoff bounds the largest thing Hirschberg\n"
            "             ever allocates.  1 is pure Hirschberg (minimum memory).\n"
            "  overhead   smaller cutoff means more blocks and more recursion levels;\n"
            "             larger cutoff means bigger base cases that eventually re-enter\n"
            "             the memory wall on long pairs.\n"
            "  exactness  splits are the ONLY place the tie-break can diverge from\n"
            "             pointers, so a pair no longer than the cutoff never splits and\n"
            "             is bit-exact with pointers; only longer pairs take a\n"
            "             valid-but-different subgradient.  The cutoff sets that line.\n"
            "\n"
            "512 from a fleet sweep (sse2/avx2/avx512/neon, len 500-8000) with the base\n"
            "case vectorized: pairs <= 512 run at full pointer speed and bit-exact,\n"
            "longer pairs win 1.4-2.7x at high thread counts.")
        .def_prop_rw("reserve_frac", [](const SPB& s) { return s.reserve_frac(); },
                     [](SPB& s, double v) { s.set_reserve_frac(v); },
                "Fraction of total work held back as filler for early-finishing\n"
                "threads under schedule=\"sorted\".  Default 0.0 (no reserve): a\n"
                "300-arm sweep over 4 machines found no reserve was fastest on\n"
                "tailed length distributions and immaterial on flat ones.  Raise it\n"
                "only if your workload behaves unlike either.")
        .def_prop_rw("long_cost_ratio", [](const SPB& s) { return s.long_cost_ratio(); },
                     [](SPB& s, double v) { s.set_long_cost_ratio(v); },
                "schedule=\"sorted\" cost weight: how much more a cell costs once the DP\n"
                "tables no longer fit cache.  DEFAULT 1.0 = OFF: correcting the\n"
                "imbalance measured slower (it fixes balance but converts idle\n"
                "threads into memory contention).  Raise it to move the straggler\n"
                "toward the short-sequence chunks; expect to pay ~4-6%.")
        .def_prop_rw("weight_lo", [](const SPB& s) { return s.weight_lo(); },
                     [](SPB& s, double v) { s.set_weight_lo(v); },
                "Effective length below which cells are unweighted (default 500).")
        .def_prop_rw("weight_hi", [](const SPB& s) { return s.weight_hi(); },
                     [](SPB& s, double v) { s.set_weight_hi(v); },
                "Effective length at which the weight saturates (default 1700).")
        .def_prop_ro("traceback",
                     [](const SPB& s) { return traceback_name(s.traceback()); },
                     "The traceback mode the batch was constructed with — \"auto\" (the\n"
                     "default) is reported as-is (read batch[i].traceback for the mode it\n"
                     "resolves to).  See the constructor docstring for what each retains.")
        .def_prop_rw("profile", [](const SPB& s) { return s.profile(); },
                     [](SPB& s, bool v) { s.set_profile(v); },
                "Record per-thread phase timings during schedule=\"sorted\" runs "
                "(off by default).  Read them back with schedule_profile().")
        .def("schedule_profile",
             [](const SPB& self) {
                 nb::list out;
                 for (const auto& p : self.profile_out()) {
                     nb::dict d;
                     d["chunk_s"]       = p.chunk_s;
                     d["reserve_s"]     = p.reserve_s;
                     d["chunk_cells"]   = p.chunk_cells;
                     d["reserve_cells"] = p.reserve_cells;
                     d["chunk_tasks"]   = p.chunk_tasks;
                     d["reserve_tasks"] = p.reserve_tasks;
                     d["finish_s"]      = p.finish_s;
                     out.append(d);
                 }
                 return out;
             },
             "Per-thread phase timings from the last sorted-schedule run (needs "
             "profile=True).  One dict per worker: busy seconds, cells and task "
             "counts for the chunk and reserve phases, plus finish time.")
        .def_prop_ro("n_threads", [](const SPB& s) { return s.n_threads(); });
}

NB_MODULE(nwgrad_ext, m) {
    m.doc() = "nwgrad C++ nanobind module";

    // ── Alphabet ─────────────────────────────────────────────────────────────
    // Interned and immortal on the C++ side, so nanobind must never take
    // ownership: every binding hands back a reference to the one true instance.
    nb::class_<Alphabet>(m, "Alphabet")
        .def_static(
            "get",
            [](const std::string& symbols) -> const Alphabet& {
                return Alphabet::get(symbols);
            },
            nb::arg("symbols"),
            nb::rv_policy::reference,
            "Return the interned Alphabet for `symbols`, creating it if new.\n"
            "Calling this twice with the same symbols returns the same object.")
        .def_prop_ro("symbols", [](const Alphabet& a) { return a.symbols(); },
                     "The symbol string, in index order.")
        .def_prop_ro("size", &Alphabet::size, "Number of symbols, N.")
        .def("index_of", &Alphabet::index_of, nb::arg("c"),
             "Index of character `c`, or -1 if it is not in this alphabet.")
        .def("contains", &Alphabet::contains, nb::arg("c"))
        .def("encode",
             [](const Alphabet& self, const std::string& s) { return self.encode(s); },
             nb::arg("s"),
             "Validate and encode `s` to a list of alphabet indices.\n"
             "Raises ValueError on any character outside the alphabet.\n"
             "Case is significant: 'd' is not 'D'.")
        .def("decode",
             [](const Alphabet& self, const std::vector<uint8_t>& idx) {
                 return self.decode(idx);
             },
             nb::arg("indices"))
        .def("__len__", &Alphabet::size)
        .def("__eq__", [](const Alphabet& a, const Alphabet& b) { return &a == &b; },
             nb::is_operator())
        .def("__repr__", [](const Alphabet& a) {
            return "Alphabet(\"" + a.symbols() + "\")";
        });

    // Named alphabets.  Extensions append at the end, so the canonical 20 amino
    // acids keep indices 0-19 and an existing 20x20 matrix (BLOSUM62, PAM, ...)
    // embeds as the top-left block of any extended one.
    m.attr("DNA")         = nb::cast(&Alphabet::dna(),         nb::rv_policy::reference);
    m.attr("DNA_N")       = nb::cast(&Alphabet::dna_n(),       nb::rv_policy::reference);
    m.attr("RNA")         = nb::cast(&Alphabet::rna(),         nb::rv_policy::reference);
    m.attr("RNA_N")       = nb::cast(&Alphabet::rna_n(),       nb::rv_policy::reference);
    m.attr("PROTEIN")     = nb::cast(&Alphabet::protein(),     nb::rv_policy::reference);
    m.attr("PROTEIN_X")   = nb::cast(&Alphabet::protein_x(),   nb::rv_policy::reference);
    m.attr("PROTEIN_UO")  = nb::cast(&Alphabet::protein_uo(),  nb::rv_policy::reference);
    m.attr("PROTEIN_UOX") = nb::cast(&Alphabet::protein_uox(), nb::rv_policy::reference);

    // The alphabets nwgrad.matrices is expressed in.  Different orderings, not
    // extensions: NCBI columns run ARNDCQEG..., so BLOSUM62 does not embed in
    // PROTEIN_X.
    m.attr("NCBI_PROTEIN") = nb::cast(&Alphabet::ncbi_protein(), nb::rv_policy::reference);
    m.attr("IUPAC_DNA")    = nb::cast(&Alphabet::iupac_dna(),    nb::rv_policy::reference);

    // ── SubstMatrix ──────────────────────────────────────────────────────────
    nb::class_<SubstMatrix>(m, "SubstMatrix")
        .def(
            "__init__",
            [](SubstMatrix* self, nb_arr_f64 arr, const std::string& alphabet) {
                if (arr.shape(0) != arr.shape(1))
                    throw std::invalid_argument("matrix must be square");
                if (static_cast<size_t>(alphabet.size()) != arr.shape(0))
                    throw std::invalid_argument("alphabet length must match matrix size");
                new (self) SubstMatrix(arr.data(), Alphabet::get(alphabet));
            },
            nb::arg("matrix"),
            nb::arg("alphabet") = std::string(AA_ORDER),
            "Construct from an (N, N) float64 numpy array.\n"
            "alphabet: string of N symbols in row/column order "
            "(default: canonical AA order ACDEFGHIKLMNPQRSTVWY).")
        .def(
            "score",
            [](const SubstMatrix& self, const std::string& a, const std::string& b) {
                if (a.size() != 1 || b.size() != 1)
                    throw std::invalid_argument("score() expects single-character strings");
                return self.score(a[0], b[0]);
            },
            nb::arg("a"), nb::arg("b"),
            "Return substitution score for the two given single-character strings.")
        .def(
            "to_matrix",
            [](const SubstMatrix& self) {
                int n = self.size();
                double* buf = new double[n * n];
                self.to_array(buf);
                nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
                size_t shape[2] = {static_cast<size_t>(n), static_cast<size_t>(n)};
                return nb::ndarray<nb::numpy, double>(buf, 2, shape, owner);
            },
            "Export as an (N, N) float64 numpy array in alphabet order.")
        .def_prop_ro("size",     &SubstMatrix::size,  "Alphabet size N.")
        .def_prop_ro("alphabet", [](const SubstMatrix& s) { return s.order(); },
                     "Alphabet string (length N) defining row/column order.");

    // ── AlignParams ──────────────────────────────────────────────────────────
    nb::class_<AlignParams>(m, "AlignParams")
        .def(
            "__init__",
            [](AlignParams* self, nb_arr_f64 arr, const std::string& alphabet,
               double gap_open_a, double gap_extend_a,
               double gap_open_b, double gap_extend_b) {
                if (arr.shape(0) != arr.shape(1))
                    throw std::invalid_argument("matrix must be square");
                if (static_cast<size_t>(alphabet.size()) != arr.shape(0))
                    throw std::invalid_argument("alphabet length must match matrix size");
                new (self) AlignParams(SubstMatrix(arr.data(), Alphabet::get(alphabet)),
                                       gap_open_a, gap_extend_a, gap_open_b, gap_extend_b);
            },
            nb::arg("matrix"),
            nb::arg("alphabet")     = std::string(AA_ORDER),
            nb::arg("gap_open_a")   = 0.0,
            nb::arg("gap_extend_a") = 0.0,
            nb::arg("gap_open_b")   = 0.0,
            nb::arg("gap_extend_b") = 0.0,
            "Alignment parameters bundling a substitution matrix with asymmetric gap costs.\n"
            "  alphabet    : symbol order for the N×N matrix (default: canonical AA order)\n"
            "  gap_open_a / gap_extend_a : penalties for gaps in sequence A (Y state)\n"
            "  gap_open_b / gap_extend_b : penalties for gaps in sequence B (X state)\n"
            "All gap values default to 0.0.  An AlignParams always has an alphabet:\n"
            "to build a zero gradient accumulator, use one of the matrices you are\n"
            "already aligning with rather than a default-constructed AlignParams.")
        .def(
            "__init__",
            [](AlignParams* self, const SubstMatrix& matrix,
               double gap_open_a, double gap_extend_a,
               double gap_open_b, double gap_extend_b) {
                new (self) AlignParams(matrix, gap_open_a, gap_extend_a,
                                       gap_open_b, gap_extend_b);
            },
            nb::arg("matrix"),
            nb::arg("gap_open_a")   = 0.0,
            nb::arg("gap_extend_a") = 0.0,
            nb::arg("gap_open_b")   = 0.0,
            nb::arg("gap_extend_b") = 0.0,
            "Construct from a SubstMatrix (which carries its own alphabet) plus gap costs.\n"
            "Preferred over the (array, alphabet) form — no risk of an alphabet mismatch.")
        .def_static(
            "from_arrays",
            [](nb_arr_f64_3d mats, nb_arr_f64 gaps, const std::string& alphabet) {
                const size_t K = mats.shape(0), n = mats.shape(1);
                if (mats.shape(2) != n)
                    throw std::invalid_argument("nwgrad: matrices must have shape (K, N, N)");
                if (static_cast<size_t>(alphabet.size()) != n)
                    throw std::invalid_argument("nwgrad: alphabet length must match matrix size");
                if (gaps.shape(0) != K || gaps.shape(1) != 4)
                    throw std::invalid_argument(
                        "nwgrad: gaps must have shape (K, 4) — gap_open_a, gap_extend_a, "
                        "gap_open_b, gap_extend_b per set — for K = " + std::to_string(K) + " matrices");
                if (K == 0 || K > static_cast<size_t>(SubstMatrix::kMaxSets))
                    throw std::invalid_argument("nwgrad: the number of parameter sets must be in [1, " +
                                                std::to_string(SubstMatrix::kMaxSets) + "]");
                return AlignParams(SubstMatrix(mats.data(), Alphabet::get(alphabet), static_cast<int>(K)),
                                   gaps.data());
            },
            nb::arg("matrices"), nb::arg("gaps"), nb::arg("alphabet") = std::string(AA_ORDER),
            "K parameter sets from arrays: matrices (K, N, N) and gaps (K, 4), the gap\n"
            "columns being gap_open_a, gap_extend_a, gap_open_b, gap_extend_b.  Set k is\n"
            "what a track entry k selects (SeqPairBatch(..., tracks=...)).")
        .def_static(
            "stack", [](const std::vector<AlignParams>& parts) { return AlignParams::stack(parts); },
            nb::arg("sets"),
            "Stack params over one alphabet into one params with their sets in order\n"
            "(each part may hold several sets).")
        .def_prop_ro("num_sets", &AlignParams::num_sets,
                     "K, the number of parameter sets.  The plain fields (matrix, gap_open_a,\n"
                     "...) are set 0.")
        .def_prop_rw(
            "matrices",
            [](const AlignParams& self) {
                const size_t n = static_cast<size_t>(self.matrix.size()), K = static_cast<size_t>(self.num_sets());
                return numpy_copy(self.matrix.data(), K * n * n, {K, n, n});
            },
            [](AlignParams& self, nb_arr_f64_3d mats) {
                const size_t n = static_cast<size_t>(self.matrix.size()), K = static_cast<size_t>(self.num_sets());
                if (mats.shape(0) != K || mats.shape(1) != n || mats.shape(2) != n)
                    throw std::invalid_argument("nwgrad: matrices must have shape (K, N, N) = (" +
                                                std::to_string(K) + ", " + std::to_string(n) + ", " +
                                                std::to_string(n) + ")");
                std::copy(mats.data(), mats.data() + K * n * n, self.matrix.data());
            },
            "Every set's matrix as a (K, N, N) float64 array (a copy).  Assigning an array\n"
            "of the same shape replaces them.")
        .def_prop_rw(
            "gaps",
            [](const AlignParams& self) {
                const std::vector<double> g = self.all_gaps();
                const size_t K = static_cast<size_t>(self.num_sets());
                return numpy_copy(g.data(), g.size(), {K, 4});
            },
            [](AlignParams& self, nb_arr_f64 gaps) {
                const size_t K = static_cast<size_t>(self.num_sets());
                if (gaps.shape(0) != K || gaps.shape(1) != 4)
                    throw std::invalid_argument("nwgrad: gaps must have shape (K, 4) = (" +
                                                std::to_string(K) + ", 4)");
                for (size_t k = 0; k < K; ++k)
                    for (int f = 0; f < 4; ++f)
                        self.gap_ref(static_cast<int>(k), f) = gaps.data()[k * 4 + static_cast<size_t>(f)];
            },
            "Every set's gap fields as a (K, 4) float64 array (a copy): columns\n"
            "gap_open_a, gap_extend_a, gap_open_b, gap_extend_b.  Assignable.")
        .def(
            "__getitem__",
            [](const AlignParams& self, std::int64_t k) {
                const std::int64_t K = self.num_sets();
                if (k < 0) k += K;
                if (k < 0 || k >= K) throw nb::index_error("nwgrad: parameter set index out of range");
                return self.set(static_cast<int>(k));
            },
            nb::arg("k"), "Set k as a one-set AlignParams (a copy).")
        .def(
            "__setitem__",
            [](AlignParams& self, std::int64_t k, const AlignParams& p) {
                const std::int64_t K = self.num_sets();
                if (k < 0) k += K;
                if (k < 0 || k >= K) throw nb::index_error("nwgrad: parameter set index out of range");
                self.assign_set(static_cast<int>(k), p);
            },
            nb::arg("k"), nb::arg("params"), "Replace set k with a one-set AlignParams.")
        .def(
            "to_dict",
            [](const AlignParams& self) {
                const size_t n = static_cast<size_t>(self.matrix.size()), K = static_cast<size_t>(self.num_sets());
                nb::dict d;
                d["matrix"]       = numpy_copy(self.matrix.data(), n * n, {n, n});
                d["alphabet"]     = self.matrix.order();
                d["gap_open_a"]   = self.gap_open_a;
                d["gap_extend_a"] = self.gap_extend_a;
                d["gap_open_b"]   = self.gap_open_b;
                d["gap_extend_b"] = self.gap_extend_b;
                if (K > 1) {
                    d["num_sets"] = K;
                    d["matrices"] = numpy_copy(self.matrix.data(), K * n * n, {K, n, n});
                    const std::vector<double> g = self.all_gaps();
                    d["gaps"]     = numpy_copy(g.data(), g.size(), {K, 4});
                }
                return d;
            },
            "Return the parameters as a dict: 'matrix' (N×N array), 'alphabet', and the\n"
            "four gap fields — all of set 0 — and, when there are K > 1 sets, also\n"
            "'num_sets', 'matrices' (K×N×N) and 'gaps' (K×4) for every set.  Convenient\n"
            "for inspecting a gradient.")
        .def_prop_rw(
            "matrix",
            [](const AlignParams& self) { return self.matrix.slice(0); },
            [](AlignParams& self, const SubstMatrix& mat) {
                if (&mat.alphabet() != &self.matrix.alphabet())
                    throw std::invalid_argument(
                        "nwgrad: cannot assign a matrix over alphabet \"" +
                        mat.alphabet().symbols() + "\" to params over \"" +
                        self.matrix.alphabet().symbols() + "\"");
                self.matrix.assign_set(0, mat);
            },
            "The substitution matrix of set 0 (a copy; assign to replace it).")
        .def_rw("gap_open_a",   &AlignParams::gap_open_a)
        .def_rw("gap_extend_a", &AlignParams::gap_extend_a)
        .def_rw("gap_open_b",   &AlignParams::gap_open_b)
        .def_rw("gap_extend_b", &AlignParams::gap_extend_b)
        .def("__add__",  [](const AlignParams& a, const AlignParams& b) { return a + b; })
        .def("__iadd__", [](AlignParams& a, const AlignParams& b) -> AlignParams& { a += b; return a; },
             nb::rv_policy::reference)
        .def("__mul__",  [](const AlignParams& a, double s) { return a * s; })
        .def("__rmul__", [](const AlignParams& a, double s) { return a * s; })
        .def("__imul__", [](AlignParams& a, double s) -> AlignParams& { a *= s; return a; },
             nb::rv_policy::reference)
        .def("__neg__",  [](const AlignParams& a) { return -a; })
        .def("__sub__",  [](const AlignParams& a, const AlignParams& b) { return a - b; })
        .def("__isub__", [](AlignParams& a, const AlignParams& b) -> AlignParams& { a -= b; return a; },
             nb::rv_policy::reference);

    // ── Build provenance ──────────────────────────────────────────────────────
    m.def(
        "compiled_with",
        []() { return std::string(NWGRAD_COMPILER); },
        "The compiler and version that built this extension, e.g. \"gcc 15.2.1\" or\n"
        "\"clang 18.1.3\".  Captured at compile time; the reliable way to tell which\n"
        "toolchain produced the loaded binary (gcc and clang differ measurably on the\n"
        "std::simd kernels, and clang strips the ELF .comment that would otherwise say).");

    // ── SIMD ISA reporting ────────────────────────────────────────────────────
    // A stable alias for get_isa_level(): both report the one ISA level that now
    // drives every simd kernel (striped Full and row-wise banded alike).
    m.def(
        "simd_isa",
        []() { return get_isa_level(); },
        "Which instruction set the simd Viterbi kernels are dispatched to on this\n"
        "CPU: \"sse2\" | \"avx2\" | \"avx512\" (x86) or \"neon\" (AArch64).  An alias\n"
        "for get_isa_level().\n"
        "\n"
        "Worth checking before you conclude the simd kernel did not help.  Prebuilt\n"
        "wheels carry every x86 level and pick at load; \"sse2\" (two doubles per\n"
        "vector) is the fallback for CPUs without AVX2.  A modern CPU should report \"avx2\" or better.\n"
        "\n"
        "Plain \"avx\" is never selected: it is a measured regression on Bulldozer/\n"
        "Piledriver, whose FP unit splits every 256-bit operation into two 128-bit\n"
        "halves, so AVX-only CPUs run the sse2 level.  Set NWGRAD_ISA, or call\n"
        "set_isa_level(), to force a level (one the CPU cannot run falls back).");

    // ── Per-ISA-level dispatch for the striped affine kernel ──────────────────
    m.def("available_isa_levels", []() { return available_isa_levels(); },
          "The ISA levels this CPU can actually run, weakest first "
          "(e.g. [\"scalar_fallback\", \"sse2\", \"avx2\"]).");
    m.def("get_isa_level", []() { return get_isa_level(); },
          "The ISA level the striped affine kernel is currently dispatched to.");
    m.def("set_isa_level", [](const std::string& name) { set_isa_level(name); },
          nb::arg("level"),
          "Force the striped kernel's ISA level (for testing).  You may force any\n"
          "level the CPU supports — forcing *down* (e.g. \"sse2\" on an AVX2 box)\n"
          "is how a level's bit-exactness is checked on capable hardware.  Forcing a\n"
          "level the CPU cannot run raises ValueError (it would SIGILL).  NOT\n"
          "thread-safe to change while work is in flight — set it before dispatching.\n"
          "NWGRAD_ISA=<level> does the same before the module loads.");

    // ── Fill-gate overrides (nwgrad._tuning; unstable, for tuning sweeps) ────────
    // Raw: -1 = no override (the compiled default), INT64_MAX = the cap never rejects.
    // nwgrad/_tuning.py maps these to Python values; use that, not these.
    auto gate_of = [](const std::string& name) {
        for (int g = 0; g < static_cast<int>(Gate::CountAll_); ++g)
            if (name == kGateNames[g]) return static_cast<Gate>(g);
        throw nb::value_error(("unknown fill gate: " + name).c_str());
    };
    m.def("_gate_names", []() {
        return std::vector<std::string>(std::begin(kGateNames), std::end(kGateNames));
    });
    m.def("_gate_get", [gate_of](const std::string& name) {
              const Gate g = gate_of(name);
              if (g >= Gate::BandGlobal && g <= Gate::BandMaxPct)
                  return band_gates()[static_cast<int>(g) - static_cast<int>(Gate::BandGlobal)].load();
              return g == Gate::SoftGuideDefer ? soft_guide_defer_gate().load()
                   : g == Gate::ScoreInt16 ? score_int16p_gate().load()
                   : g == Gate::NarrowScores ? narrow_scores_gate().load()
                   : g == Gate::GridFloatMinRows ? grid_float_gate().load() : gate_override(g);
          }, nb::arg("name"));
    m.def("_gate_set", [gate_of](const std::string& name, int64_t v) {
              const Gate g = gate_of(name);
              if (g >= Gate::BandGlobal && g <= Gate::BandMaxPct)
              {   band_gates()[static_cast<int>(g) - static_cast<int>(Gate::BandGlobal)].store(v < 0 ? kGateUnset : v);
                  band_pred_reset(); }
              else if (g == Gate::SoftGuideDefer) soft_guide_defer_gate().store(v < 0 ? kGateUnset : v);
              else if (g == Gate::ScoreInt16) score_int16p_gate().store(v < 0 ? kGateUnset : v);
              else if (g == Gate::NarrowScores) narrow_scores_gate().store(v < 0 ? kGateUnset : v);
              else if (g == Gate::GridFloatMinRows)
              {   grid_float_gate().store(v < 0 ? kGateUnset : v);   // (plans ask it: inter_pair_fits)
                  gate_table().epoch.fetch_add(1, std::memory_order_relaxed); }
              else set_gate_override(g, v);
          }, nb::arg("name"), nb::arg("value"));
    m.def("_gate_off_value", []() { return kGateOff; });
    // The inter-pair affine table fill's layout (tests, A/B): 0 three tables, 1 the rule,
    // 2 one table, -1 back to NWGRAD_INTER_ONE_TABLE's; returns the setting in force before.
    m.def("_inter_one_table", [](int mode) {
        const int before = inter_one_table_setting();
        if (mode >= -1 && mode <= 2) inter_one_table_mode().store(mode);
        return before;
    }, nb::arg("mode") = -2);
    // The adaptive band's counters (tests, sweeps): (tried, proved, declined, band fills,
    // band cells, the table cells of the problems tried, the last proved half-width, the
    // problems the unit-cost tier scored).
    m.def("_band_path_max_frac", [](bool linear, int tclass, int workers, bool shared_core) {
              return band_path_max_frac(linear, tclass, workers, shared_core);
          }, nb::arg("linear"), nb::arg("tclass"), nb::arg("workers"), nb::arg("shared_core") = false);
    m.def("_band_stats", [](bool reset, nb::handle count) {
              BandStats& st = band_stats();
              if (!count.is_none()) st.on.store(nb::cast<bool>(count));
              const std::vector<long long> r{st.tries.load(), st.proved.load(), st.declined.load(), st.fills.load(),
                                             st.band_cells.load(), st.full_cells.load(), st.last_w.load(),
                                             st.bitpar.load(), st.checked.load()};
              if (reset) { st.checked = 0; st.bitpar = 0; st.tries = 0; st.proved = 0; st.declined = 0; st.fills = 0; st.band_cells = 0; st.full_cells = 0; band_pred_reset(); }
              return r;
          }, nb::arg("reset") = false, nb::arg("count") = nb::none());
    // The int8 score tier's counters (tests): (problems run in int8, of which overflowed).
    // reset=True zeroes them; count=True/False switches counting (off by default).
    m.def("_score8_stats", [](bool reset, nb::handle count) {
              Score8Stats& st = score8_stats();
              const auto r = std::make_pair(st.runs.load(), st.overflows.load());
              if (reset) { st.runs.store(0); st.overflows.store(0); }
              if (!count.is_none()) st.on.store(nb::cast<bool>(count));
              return r;
          }, nb::arg("reset") = false, nb::arg("count").none() = nb::none());
    // The narrowed Scores walk's counter (tests): narrowed runs walked from int16 Scores
    // tables.  reset=True zeroes it; count=True/False switches counting (off by default).
    m.def("_bitpar_multi", [](int mode) { bitpar_multi_gate().store(mode < 0 ? -1 : mode); },
          "The unit-cost tier's multi-pair pass: 0 off, 1 on, -1 the default (NWGRAD_BITPAR_MULTI, else on).");
    m.def("_bitpar_multi_stats", [](bool reset, nb::handle count) {
              BitparMultiStats& st = bitpar_multi_stats();
              std::vector<long long> r{st.groups.load(), st.pairs.load(), st.proved.load(), st.hits.load()};
              if (reset) { st.groups = 0; st.pairs = 0; st.proved = 0; st.hits = 0; }
              if (!count.is_none()) st.on = nb::cast<bool>(count);
              return r;
          }, nb::arg("reset") = false, nb::arg("count") = nb::none(),
          "[groups, pairs, proved, hits] of the unit-cost tier's multi-pair passes since the last reset; "
          "count=True / False turns the counting on / off (off by default: it costs the workers a shared line).");
    m.def("_narrow_scores_stats", [](bool reset, nb::handle count) {
              NarrowScoresStats& st = narrow_scores_stats();
              const long long r = st.runs.load();
              if (reset) st.runs.store(0);
              if (!count.is_none()) st.on.store(nb::cast<bool>(count));
              return r;
          }, nb::arg("reset") = false, nb::arg("count").none() = nb::none());
    // The int16 proving tier's counters (tests), as _score8_stats.
    m.def("_score16_stats", [](bool reset, nb::handle count) {
              Score8Stats& st = score16_stats();
              const auto r = std::make_pair(st.runs.load(), st.overflows.load());
              if (reset) { st.runs.store(0); st.overflows.store(0); }
              if (!count.is_none()) st.on.store(nb::cast<bool>(count));
              return r;
          }, nb::arg("reset") = false, nb::arg("count").none() = nb::none());
    // The float route's counters (tests): (score, ptr, grid, gridbase, band).
    // Float narrowing (aligner.hpp): own fills adopted from an integer aligner, and lanes of
    // int16 groups run for a floating batch (counted while `count` is on).
    m.def("_float_narrow_stats", [](bool reset, nb::handle count) {
              FloatNarrowStats& st = float_narrow_stats();
              if (!count.is_none()) st.on.store(nb::cast<bool>(count), std::memory_order_relaxed);
              const auto r = std::make_pair(st.runs.load(std::memory_order_relaxed), st.lanes.load(std::memory_order_relaxed));
              if (reset) { st.runs.store(0, std::memory_order_relaxed); st.lanes.store(0, std::memory_order_relaxed); }
              return r;
          }, nb::arg("reset") = false, nb::arg("count").none() = nb::none());
    m.def("_float_route_stats", [](bool reset, nb::handle count) {
              FloatRouteStats& st = float_route_stats();
              const std::vector<long long> r{st.score.load(), st.ptr.load(), st.grid.load(), st.gridbase.load(), st.band.load()};
              if (reset) { st.score.store(0); st.ptr.store(0); st.grid.store(0); st.gridbase.store(0); st.band.store(0); }
              if (!count.is_none()) st.on.store(nb::cast<bool>(count));
              return r;
          }, nb::arg("reset") = false, nb::arg("count").none() = nb::none());
    // The compiled defaults of the single-valued caps (0 = no cap);
    // linear_striped_min_n is per mode, type and level (Aligner::kLinearStripedMinN).
    m.def("_gate_defaults", []() {
        // The compiled caps are per level and type (simd_levels.hpp, GateLevelCaps); shown:
        // the default backend's, float32 (double for the f64 entry), with the other threads busy.
        const int be = global_default_backend();
        const GateLevelCaps& c = gate_caps(be < 0 ? 0 : be);
        return std::vector<std::pair<std::string, int64_t>>{
            {"inter_group_bytes", int64_t(c.f32.group_kb) << 10},
            {"inter_soft_bytes", int64_t(c.soft_kb) << 10},
            {"inter_score_gather_cells", int64_t(c.f32.score_affine)},
            {"inter_linear_int_gather_cells", int64_t(c.i16.linear_gather)},
            {"inter_linear_f32_gather_cells", int64_t(c.f32.linear_gather == kGateNoCap ? 0 : c.f32.linear_gather)},
            {"inter_linear_f64_gather_cells", int64_t(c.f64.linear_gather)},
            {"inter_global_linear_int_cells", int64_t(c.i16.linear_gather)},
            {"inter_global_linear_f32_cells", int64_t(c.f32.linear_gather == kGateNoCap ? 0 : c.f32.linear_gather)},
            {"soft_f32_min_cells", int64_t(c.f32soft_big.own_affine)},
            {"inter_min_fill", int64_t(kInterMinFillPct)},
            {"soft_ckpt_rows", int64_t(0)},   // (auto: _tuning.defaults() says so)
            {"soft_ckpt_min_bytes", int64_t(kSoftCkptMinBytes)},
            {"soft_double_ftz", int64_t(1)},
            {"score_int8", int64_t(kScoreInt8Default)},
            {"inter_score_small_cells", int64_t(c.i16.score_small_local)},
            {"inter_score_int8", int64_t(kInterScoreInt8Default ? 1 : 0)},
            {"score_int8_min_segs", int64_t(score_int8_min_segs(score_int8_lanes(be < 0 ? 0 : be), false, 4))},
            {"inter_profile_bytes", int64_t(0)},   // no cap (kInterProfileMaxBytes)
            {"inter_group_tiles", int64_t(0)},   // (auto: _tuning.defaults() says so)
            {"soft_guide_defer", int64_t(1)},
            {"score_int16", int64_t(score_int16p_default(be < 0 ? 0 : be))},
            {"band_global", int64_t(kBandModeDefault)},
            {"band_min_len", int64_t(kBandMinLenDefault)},
            {"band_max_pct", int64_t(kBandMaxPctDefault)},
            {"narrow_scores", int64_t(1)},
            {"grid_float_min_rows", int64_t(grid_float_min_rows<float>(be < 0 ? 0 : be))}};
    });

    // ── The worker pool (parallel.hpp; nwgrad._tuning; unstable, for A/B) ──────────
#if PY_VERSION_HEX < 0x030E0000
    // the exit handshake of GilRelease (see there); a failure to register leaves the
    // Py_IsFinalizing() check alone
    try {
        nb::module_::import_("atexit").attr("register")(nb::cpp_function([]() { gil_exit_hook(); }));
    } catch (...) { PyErr_Clear(); }
#endif
    m.def("_gil_release_get", []() { return gil_detail::on(); });
    m.def("_gil_release_set", [](bool on) { gil_detail::g_on.store(on ? 1 : 0, std::memory_order_relaxed); },
          nb::arg("on"));
    m.def("_thread_pool_get", []() { return thread_pool_enabled(); });
    m.def("_thread_pool_set", [](bool on) { set_thread_pool_enabled(on); }, nb::arg("on"));
    m.def("_thread_pool_size", []() { return thread_pool_size(); });

    m.def(
        "guide_j_from_aligned",
        [](const std::string& a_aligned, const std::string& b_aligned) {
            return guide_j_from_aligned(a_aligned, b_aligned);
        },
        nb::arg("a_aligned"), nb::arg("b_aligned"),
        "Convert a pair of aligned strings (using '-' for gaps) to a guide_j vector.\n"
        "Returns a list of length m+1 where guide_j[i] = column j after consuming i\n"
        "characters of a.");

    // ── Single-pair convenience functions (float32 default; _double and the integer
    //    variants: integral parameters only, no soft functions) ──
    bind_convenience<float >(m, "");
    bind_convenience<double>(m, "_double");
    bind_convenience<int16_t>(m, "_int16");
    bind_convenience<int32_t>(m, "_int32");
    bind_convenience<int64_t>(m, "_int64");

    // ── BatchResult ──────────────────────────────────────────────────────────
    nb::class_<BatchResult>(m, "BatchResult")
        .def_prop_ro(
            "scores",
            [](const BatchResult& self) {
                size_t N = self.scores.size();
                double* buf = new double[N ? N : 1];
                std::copy(self.scores.begin(), self.scores.end(), buf);
                nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
                return nb_arr_f64_1d(buf, {N}, owner);
            },
            nb::rv_policy::move,
            "Alignment scores, shape (N,).")
        .def_prop_ro(
            "grad",
            [](const BatchResult& self) -> const AlignParams& { return self.grad; },
            nb::rv_policy::reference_internal,
            "Summed gradient over the batch as an AlignParams object.");

    // ── SeqPair (float32 default) / SeqPairDouble / SeqPairInt16, Int32, Int64 ─
    bind_seq_pair<float >(m, "SeqPair");
    bind_seq_pair<double>(m, "SeqPairDouble");
    bind_seq_pair<int16_t>(m, "SeqPairInt16");
    bind_seq_pair<int32_t>(m, "SeqPairInt32");
    bind_seq_pair<int64_t>(m, "SeqPairInt64");

    // ── k-best alignments: alignments() / _double / _int16 / _int32 / _int64 ──
    bind_kbest<float  >(m, "",       "");
    bind_kbest<double >(m, "Double", "_double");
    bind_kbest<int16_t>(m, "Int16",  "_int16");
    bind_kbest<int32_t>(m, "Int32",  "_int32");
    bind_kbest<int64_t>(m, "Int64",  "_int64");
    m.def("_kbest_live_runs", [] { return nw_kbest_live_runs().load(); },
          "Live k-best enumerations holding score tables (tests).");

    // ── SeqPairBatch (float32 default) / SeqPairBatchDouble / the integer three ──
    // Integer batches: integral parameters only (a non-integral one raises ValueError
    // at construction / set_params), a problem whose a-priori bound could overflow the
    // type raises OverflowError, grad_mode "soft" raises ValueError.  Every hard-path
    // result is bit-identical to the double batch's on the same integral parameters.
    bind_seq_pair_batch<float >(m, "SeqPairBatch");
    bind_seq_pair_batch<double>(m, "SeqPairBatchDouble");
    bind_seq_pair_batch<int16_t>(m, "SeqPairBatchInt16");
    bind_seq_pair_batch<int32_t>(m, "SeqPairBatchInt32");
    bind_seq_pair_batch<int64_t>(m, "SeqPairBatchInt64");

    // ── logistic: a binary logistic link over batch scores (submodule) ────────
    bind_logistic(m);
}
