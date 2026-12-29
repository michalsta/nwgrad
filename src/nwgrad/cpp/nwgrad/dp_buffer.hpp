#pragma once

// DpBuffer — the DP table storage, split out of aligner.hpp so the leveled kernel
// TUs (which are compiled per ISA level) can see it without dragging in the whole
// Aligner template.  It is plain data: the only currency that crosses a level
// boundary (see simd_levels.hpp).

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <new>
#include <vector>
#include <mutex>
#include <concepts>

#include "scalar_traits.hpp"
#if __has_include(<unistd.h>)
#  include <unistd.h>
#endif
#if defined(__linux__)
#  include <sys/mman.h>
#endif

// THP hinting is OFF by default since 2026-10-26; NWGRAD_HUGEPAGE=1 enables it (resolved
// once).  With the batch workers' buffers pooled across calls, the hint measured nothing at
// 1 thread and 1.3-1.9x SLOWER for Pointers at 12 threads (nighthaven, THP [madvise] with
// defrag [madvise], f32/f64 L3000/L10000; AGENTS.md, "Grid traceback").  Hosts with THP
// [always] (skynet, wloczykij) are unaffected either way.
inline bool nwgrad_hugepage_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("NWGRAD_HUGEPAGE");
        return e && e[0] == '1';
    }();
    return on;
}

// ── aligned, huge-page-hinting allocator for the DP tables ────────────────────
//
// Two things it does, both measured:
//
// (1) 64-byte base alignment.  std::vector guarantees only 16-byte, so on AVX2 every
//     256-bit (32-byte) W-wide load/store into VM/VX/VY is misaligned and some split
//     cache lines — a ~15-18% loss on AVX2 (nothing on SSE2/NEON, where W=2 is 16
//     bytes and 16-byte alignment already suffices).  A 64-byte base plus per-row
//     padding to a multiple of W (see rowsz in kernels_impl.inl / cell_index) keeps
//     every striped row's W-wide accesses off cache-line boundaries.
//
// (2) Transparent huge pages.  Our Linux boxes default THP to [madvise], so a plain
//     std::vector never gets huge pages and the DP walk eats TLB misses.  An
//     allocation >= the 2 MiB huge-page size is aligned to 2 MiB and MADV_HUGEPAGE'd,
//     so it can be backed by huge pages (only with NWGRAD_HUGEPAGE=1 since 2026-10-26: see
//     nwgrad_hugepage_enabled).  The >= 2 MiB gate is not a tunable: a table
//     smaller than a huge page CANNOT be backed by one (the page would run past the
//     allocation), so a table only qualifies once it is that big (len ~512+).  Best-
//     effort — madvise failing is ignored; Linux-only; a no-op elsewhere.
//
// Huge = false drops (2): the grid traceback's lines are written once per call into fresh
// buffers by every worker at once, and there the hint costs more than it saves (THP defrag
// [madvise] compacts synchronously at fault time; nighthaven, 12 threads, f64 L3000: grid
// 2.11x of score-only with the hint, 1.45x without).
//
// Uses C++17 aligned operator new, so it is portable (no posix_memalign / _aligned_malloc
// split).  deallocate recomputes the alignment from the size, so it always matches.
template <class T, std::size_t Align = 64, bool Huge = true>
struct AlignedAllocator {
    using value_type = T;
    static constexpr std::size_t kHugePage = std::size_t(2) << 20;   // 2 MiB (x86 THP)

    static std::align_val_t align_of(std::size_t bytes) noexcept {
        return Huge && bytes >= kHugePage ? std::align_val_t(kHugePage) : std::align_val_t(Align);
    }

    AlignedAllocator() noexcept = default;
    template <class U> AlignedAllocator(const AlignedAllocator<U, Align, Huge>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        const std::size_t bytes = n * sizeof(T);
        void* p = ::operator new(bytes, align_of(bytes));
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (Huge && bytes >= kHugePage && nwgrad_hugepage_enabled())
            ::madvise(p, bytes, MADV_HUGEPAGE);                       // best-effort
#endif
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t n) noexcept {
        ::operator delete(p, align_of(n * sizeof(T)));
    }

    template <class U> struct rebind { using other = AlignedAllocator<U, Align, Huge>; };
    template <class U> bool operator==(const AlignedAllocator<U, Align, Huge>&) const noexcept { return true; }
    template <class U> bool operator!=(const AlignedAllocator<U, Align, Huge>&) const noexcept { return false; }
};

// The always-double DP storage (forward-backward / soft path) uses it.
using DVec = std::vector<double, AlignedAllocator<double>>;

// Direction-pointer storage for the variant-B Viterbi (see aligner.hpp).  One byte
// per cell (the three states' codes packed) instead of a retained score table: 1 B/cell
// against 12 (float32) or 24 (double), which is the whole point of B.
using BVec = std::vector<unsigned char, AlignedAllocator<unsigned char>>;

// A vector whose data() starts at a chosen cache line of its 4 KB page (address mod 4096 =
// line * 64), for the striped Scores tables VM / VX / VY: they are separate allocations, so
// without it row i of the three shares whatever offsets the allocator gave them (above 2 MiB,
// 2 MiB-aligned: one offset), and a 4-way L1D (Piledriver) thrashed on them.  place(line)
// takes effect at the next resize(); -1 (the default) is plain placement, no slack.  The
// contents are preserved across resize() and placement changes, as a vector's are --
// unless the caller passes keep = false, as a fill that overwrites the whole table must:
// the lines depend on the row stride, so they change from pair to pair, and preserving
// meant a memmove of the largest size the buffer ever had (after one inter-pair group, W
// pairs' tables) before every fill.  wloczykij, int16 DNA L185 Scores own fills with 4 % of
// the batch in shared groups: 1.5-1.7x the time of the same fills with none.
// The inter-pair affine fill stores row i of its tables while it loads row i - 1, and the
// loads of the iterations ahead issue before the stores they follow have their addresses:
// where a store sits a multiple of 4096 B, or up to ~1 KB more, past a load, the load waits
// on it.  Measured on a Piledriver with M, X and Y in one table (a row three times the
// bytes; int16 at sse4, 48 B a cell): exact L84-L90 and L170, rows 4080-4368 and 8208 B,
// 1075-1205 Mcell/s against 1280-1360 with the row padded 1024 B past the multiple.  The
// rows are not padded (it is up to a quarter more memory on a three-table row, where
// memory is what limits the fill: nighthaven, 12 threads, DNA L100-L130, 0.74-0.94); the
// three tables' stagger is chosen by these distances.
inline constexpr std::size_t kInterStrideLo = 128, kInterStrideHi = 1024;
// The three-table layout of the same fill: the bytes d between the tables' offsets in their
// pages (X at d, Y at 2 d past M's; BatchEngine::wire_inter_tables_).  The fill stores row
// i of the three while it loads row i - 1 of the three, so a store in table b sits
// row_bytes + (b - a) d past a load in table a: d is the multiple of 64 (every vector
// width stays aligned) nearest a third of a page that keeps all of row_bytes +- d and
// row_bytes +- 2 d at least 256 B clear of those distances (the clearest, where none
// does), with the tables at least 256 B apart in the page.  A fixed 1344 B cost a Piledriver 11 % where a row was 1360 B (int16 at sse4,
// exact L84: 1181 Mcell/s against 1331).
inline constexpr std::size_t inter_table_stagger(std::size_t row_bytes) noexcept {
    const auto room = [](std::size_t x) noexcept -> std::size_t {
        x %= 4096;
        if (x < kInterStrideHi || x >= 4096 - kInterStrideLo) return 0;
        return std::min(x - kInterStrideHi, 4096 - kInterStrideLo - x) + 1;
    };
    std::size_t best = 21 * 64, best_room = 0;
    for (std::size_t d = 256; d <= 4096 - 256; d += 64) {
        const std::size_t d2 = (2 * d) % 4096;
        if (d2 < 256 || d2 > 4096 - 256) continue;
        const std::size_t m = std::min(std::min(room(row_bytes + d), room(row_bytes + 4096 - d)),
                                       std::min(room(row_bytes + d2), room(row_bytes + 4096 - d2)));
        // (256 B of room is enough: among such, the d nearest a third of a page)
        const std::size_t q = std::min<std::size_t>(m, 256);
        const std::size_t off = d > 1344 ? d - 1344 : 1344 - d, boff = best > 1344 ? best - 1344 : 1344 - best;
        if (q > best_room || (q == best_room && q > 0 && off < boff)) { best_room = q; best = d; }
    }
    return best;
}

template <class T>
class PlacedVec {
public:
    using value_type = T;
    PlacedVec() = default;
    PlacedVec(const PlacedVec& o) : v_(o.v_), off_(o.off_), n_(o.alias_ ? 0 : o.n_), line_(o.line_) { p_ = v_.data() + off_; }
    PlacedVec& operator=(const PlacedVec& o) {
        if (this != &o) { v_ = o.v_; off_ = o.off_; n_ = o.alias_ ? 0 : o.n_; line_ = o.line_; alias_ = false; p_ = v_.data() + off_; }
        return *this;
    }
    PlacedVec(PlacedVec&&) noexcept = default;
    PlacedVec& operator=(PlacedVec&&) noexcept = default;
    void place(int line) noexcept { line_ = line; }
    void resize(std::size_t n, bool keep = true) {
        const std::size_t slack = line_ < 0 ? 0 : 4096 / sizeof(T);
        const std::size_t old_off = off_, old_n = alias_ ? 0 : n_;
        if (v_.size() < n + slack) v_.resize(n + slack);
        std::size_t off = 0;
        if (line_ >= 0) {
            const std::size_t at = reinterpret_cast<std::uintptr_t>(v_.data()) % 4096;
            off = ((static_cast<std::size_t>(line_) * 64 + 4096 - at) % 4096) / sizeof(T);
        }
        if (keep && off != old_off && old_n)
            std::memmove(v_.data() + off, v_.data() + old_off, old_n * sizeof(T));
        off_ = off; n_ = n; alias_ = false; p_ = v_.data() + off_;
    }
    // Read and write through another table's memory (the one-table inter-pair fill).  It
    // owns nothing there: size() is 0 while aliased, so the next user's "resize if too
    // small" gives it back its own storage, and a copy does not carry the alias.
    void alias(T* p) noexcept { p_ = p; n_ = 0; alias_ = true; }
    std::size_t size() const noexcept { return n_; }
    bool empty() const noexcept { return n_ == 0; }
    T* data() noexcept { return p_; }
    const T* data() const noexcept { return p_; }
    T& operator[](std::size_t k) noexcept { return p_[k]; }
    const T& operator[](std::size_t k) const noexcept { return p_[k]; }
    T* begin() noexcept { return data(); }
    T* end() noexcept { return data() + n_; }
    const T* begin() const noexcept { return data(); }
    const T* end() const noexcept { return data() + n_; }
    void clear() noexcept { v_.clear(); off_ = 0; n_ = 0; alias_ = false; p_ = nullptr; }
    void shrink_to_fit() { v_.shrink_to_fit(); if (!alias_) p_ = v_.data() + off_; }
private:
    std::vector<T, AlignedAllocator<T>> v_;
    T* p_ = nullptr;
    std::size_t off_ = 0, n_ = 0;
    int line_ = -1;
    bool alias_ = false;
};


// ── DpBuffer ──────────────────────────────────────────────────────────────────
//
// Holds all DP table vectors for one Aligner computation.
// Lives either inside the Aligner (own_buf_) or externally (e.g. per-thread).
// Vectors grow on demand and are never implicitly freed; call clear() to release.
//
// Templated on the *Viterbi* scalar type T (float32 or the default double).  The
// membrane between the two precisions runs right through this struct: the Viterbi
// tables + query profiles are T (so a float32 kernel halves their footprint and
// doubles its SIMD lane count), while the forward-backward / soft-gradient tables
// are ALWAYS double — that path is log-sum-exp and stays in double regardless of the
// Viterbi precision.  T=double gives back the original struct verbatim (TVec == DVec),
// which is why `using DpBuffer = DpBufferT<double>` below leaves every existing
// caller — and the on-disk double build — byte-for-byte unchanged.
template <class T = double>
struct DpBufferT {
    using TVec = std::vector<T, AlignedAllocator<T>>;

    TVec H;                        // linear viterbi
    PlacedVec<T> VM, VX, VY;       // affine viterbi (placed by the striped Scores kernel)
    // The inter-pair affine fill's last wiring kept M, X and Y in ONE table: three vectors a
    // cell in VM, with VX / VY reading the same memory one and two vectors on
    // (PlacedVec::alias), so every reader still indexes three tables (Aligner::cell_index
    // at 3 W elements a cell).  inter_one_table_max_bytes (simd_levels.hpp) decides.
    bool inter_one = false;
    DVec F, B;                     // linear forward-backward   (always double)
    DVec FM, FX, FY, BM, BX, BY;  // affine forward-backward   (always double)

    // Used only by the Simd kernel.  `prof` is the query profile — the
    // substitution scores of every alphabet symbol against sequence B, laid out
    // contiguously in j so the DP row loop loads them with a vector load instead
    // of a gather (Full mode).  `subbuf` is the per-row equivalent for banded
    // mode, where a full-width profile would cost more than the banded DP itself.
    TVec prof, subbuf;

    // Used only by the striped affine kernel (leveled, in kernels_impl.inl), which
    // writes VM/VX/VY directly in striped layout (no de-stripe copy).  `sopenv` is one
    // striped openv row (the VM/VX open values feeding the VY carry); `sprof` is the
    // query profile in striped order.  Both O(n), not O(m·n).
    TVec sopenv, sprof;
    TVec spad;     // score-only Local: per striped slot, 0 (real column) or -inf (padding)

    // ── TracebackMode::Pointers: predecessors instead of retained score tables ─
    //
    // DM holds, for every cell, which predecessor state each state's forward pass chose
    // — 0=M, 1=X, 2=Y — packed into one byte, M | X << 2 | Y << 4, recorded with exactly
    // the traceback's own `>=` M>X>Y tie-break, which is what makes B bit-exact and not
    // merely correct.  M's field also carries the sentinel 3 = "VM <= 0 here",
    // reproducing Local's traceback stop condition without keeping a single VM value
    // around.  (The linear Pointers fills keep their move, 0..3, in the same table.)
    //
    // With these, the score tables collapse to two rolling rows (rM/rX/rY below),
    // so the retained footprint is 1 B/cell instead of 12.  That footprint is the
    // thing measured to drive the page-fault cost that dominates the memory-bound
    // regime — see the sorted-scheduler notes.  (Until 2026-10-25 it was three tables,
    // DM/DX/DY, 3 B/cell.)
    BVec DM;
    TVec rM, rX, rY, qM, qX, qY;   // rolling current/previous rows (O(n), not O(mn))
    // Rolling rows of the leveled kernels, each family's carved from ONE block by
    // spread_rows (below): srows score-only, prows striped Pointers and hb_base_striped,
    // hrows the Hirschberg sweeps and endpoint scans, lrows the linear kernels.
    TVec srows, prows, hrows, lrows;

    // ── TracebackMode::Hirschberg: no table at all above the base case ────────
    //
    // The divide-and-conquer sweeps keep only rolling rows, so the whole recursion
    // needs O(n) rather than O(m·n): six rows for the forward half, six for the
    // reverse half, and three to hold the forward half's split row while the reverse
    // half runs.  hbD is the base case's direction table -- the recursion bottoms out
    // in the Pointers fill, so a block of at most `cutoff` rows is the largest thing
    // ever materialized.  hops is the recovered path itself, one byte per step, which
    // is what the gradient and the alignment are read from instead of tables.
    TVec hfa, hfb, hfc, hfd, hfe, hff;   // forward rolling rows (M,X,Y) x (prev,cur)
    TVec hra, hrb, hrc, hrd, hre, hrf;   // reverse rolling rows (M,X,Y) x (prev,cur)
    TVec hsM, hsX, hsY;                  // forward half's split row, saved
    BVec hbD;                            // base-case direction table (packed, as DM)
    BVec hops;                           // the path: 0=M(diag) 1=X(gap in b) 2=Y(gap in a)
    // Striped simd sweep only: the block's query profile in striped order, and one
    // striped row of VM/VX open values feeding the VY carry.  Both O(block width).
    // The profile is rebuilt per BLOCK (its striping geometry depends on the block's
    // own width), but serves that block's forward AND reverse sweeps, so its cost
    // amortizes over H rows rather than H/2.
    TVec hprof, hov;
    // Prefix-max sweep only (TracebackMode::HirschbergPmax): the gap ramp k*ge_a for
    // every column of the block, in striped order.  Built ONCE per sweep by a scalar
    // loop and then only loaded, which is load-bearing twice over: it keeps the ramp
    // out of the row loop (it depends on the column, not the row), and it means the
    // hot loop contains no multiply for the compiler to contract into an FMA — an FMA
    // in one level TU and a mul+add in another would round differently and break the
    // scalar==simd bit-identity the pmax family is required to hold.
    TVec hramp;
    // The integer carry's ramp row where it is loaded rather than formed in registers
    // (int_row_ramp, kernels_impl.inl: int16 at 16 lanes).  Its own vector: the Hirschberg
    // sweeps hold hramp across the base cases that run this carry.
    TVec iramp;

    // ── TracebackMode::Grid (Aligner::viterbi_affine_grid) ────────────────────
    // The grid lines of each recursion level (saved rows, segment-aligned columns and
    // their column ids), the grid kernel's rolling rows and profile, the problem's border
    // lines and the base block's values and direction codes.  O(k (m + n)) in all.
    using GVec = std::vector<T, AlignedAllocator<T, 64, false>>;   // no huge-page hint (see above)
    using GBVec = std::vector<unsigned char, AlignedAllocator<unsigned char, 64, false>>;
    struct GridLevel {
        GVec rows, cols;
        std::vector<int> colid;
        std::vector<std::pair<int, int>> gcols;   // (column, set * W + lane), sorted
    };
    std::vector<GridLevel> glv;          // one per recursion depth
    TVec grows, gprof;
    GVec gtop, gleft, glast;   // glast: row m of a Glocal grid (its end column)
    std::vector<unsigned char> gbuilt;   // profile rows built for the current rectangle
    GVec gbM, gbX, gbY;
    GVec gbH;   // the linear base block's values (grid_base_linear): its own, as the affine
                // block grows gbM..gdY together, keyed on gbM's size
    GBVec gdM, gdX, gdY;
    GBVec gD;                  // the striped base block's packed codes (GridBaseJob)
    GVec glast3;               // its last row, three states (the end cell's argmax, Glocal's pick)
    std::vector<unsigned char> gidx;   // its striped column symbols (striped_profile_index)

    // Scaled soft path (SoftImpl::Scaled), in its soft type SF — float for a float32
    // pair (soft_float_t), double otherwise, and double again when a float32 pair's range
    // does not fit float32 and it reruns in double: its forward tables (F linear; FM, FX,
    // FY affine — its own, not the log path's B-less tables above), six rolling backward
    // rows, the exp'd query profile qp (exp(score(a, b[j-1]) / T) per residue a), the
    // row sums and maxima, the tracked per-row weights and the match-scatter row.  sexp:
    // the per-row power-of-two exponents of the forward tables.  Checkpointed (large pairs,
    // Aligner::soft_ckpt_rows): F / FM..FY hold a block of k+1 rows, CK the checkpoints
    // (the first row of each block; affine M, X, Y and the row sum, each a stride of its own
    // per block), q0/q1 the forward's scratch rows, ckh the debug check's row hashes.
    template <class SF>
    struct SoftScratch {
        using V = std::vector<SF, AlignedAllocator<SF>>;
        V F, FM, FX, FY, r0, r1, r2, r3, r4, r5, qp, rs, mf, srow, rw, CK, q0, q1;
        std::vector<uint64_t> ckh;
        void clear() noexcept {
            for (V* v : {&F, &FM, &FX, &FY, &r0, &r1, &r2, &r3, &r4, &r5, &qp, &rs, &mf, &srow, &rw, &CK, &q0, &q1}) {
                v->clear(); v->shrink_to_fit();
            }
            ckh.clear(); ckh.shrink_to_fit();
        }
    };
    SoftScratch<double> sd;
    SoftScratch<float>  sf;
    template <class SF> SoftScratch<SF>& soft() noexcept {
        if constexpr (std::is_same_v<SF, float>) return sf; else return sd;
    }
    std::vector<int> sexp;

    void clear() noexcept {
        auto clrT = [](TVec& v) noexcept { v.clear(); v.shrink_to_fit(); };
        auto clrD = [](DVec& v) noexcept { v.clear(); v.shrink_to_fit(); };
        clrT(H);
        VM.clear(); VX.clear(); VY.clear();
        VM.shrink_to_fit(); VX.shrink_to_fit(); VY.shrink_to_fit();
        clrD(F);  clrD(B);
        clrD(FM); clrD(FX); clrD(FY); clrD(BM); clrD(BX); clrD(BY);
        clrT(prof); clrT(subbuf);
        clrT(sopenv); clrT(sprof); clrT(spad);
        auto clrB = [](BVec& v) noexcept { v.clear(); v.shrink_to_fit(); };
        clrB(DM);
        clrT(rM); clrT(rX); clrT(rY); clrT(qM); clrT(qX); clrT(qY);
        clrT(srows); clrT(prows); clrT(hrows); clrT(lrows);
        clrT(hfa); clrT(hfb); clrT(hfc); clrT(hfd); clrT(hfe); clrT(hff);
        clrT(hra); clrT(hrb); clrT(hrc); clrT(hrd); clrT(hre); clrT(hrf);
        clrT(hsM); clrT(hsX); clrT(hsY);
        clrT(hprof); clrT(hov); clrT(hramp); clrT(iramp);
        clrB(hbD); clrB(hops);
        glv.clear(); glv.shrink_to_fit();
        clrT(grows); clrT(gprof);
        for (GVec* v : {&gtop, &gleft, &glast, &gbM, &gbX, &gbY, &glast3}) { v->clear(); v->shrink_to_fit(); }
        for (GBVec* v : {&gdM, &gdX, &gdY, &gD}) { v->clear(); v->shrink_to_fit(); }
        gbuilt.clear(); gbuilt.shrink_to_fit();
        gidx.clear(); gidx.shrink_to_fit();
        sd.clear(); sf.clear();
        sexp.clear(); sexp.shrink_to_fit();
    }
};

// nrows (<= 13) rolling rows of len elements each, carved from one block at a stride of r
// cache lines such that r is not a multiple of 4 and every pair of rows, k*r lines apart
// (k < nrows), sits >= 4 lines from a multiple of 4096 B.  Rows allocated one by one came out
// exactly 4096 B apart at row sizes of ~4000-4080 B (and near multiples), so the rows a kernel
// walks in lockstep shared an L1 set, and a 16 KB 4-way L1D (Bulldozer / Piledriver) thrashed:
// up to 10x the time of the neighbouring lengths.  Forcing r mod 64 (skynet; AGENTS.md,
// "FIXED beside it"), ns/cell:
// - score kernel, int32 Local L1024 (1.48 clean): k*r = 0 -> 6.5 (L1 misses 6x); r = 32
//   (three rows on one 4 KB offset) -> 2.3, misses unchanged (a 12-bit address match in the
//   load/store unit); a row one line BEHIND another (r = 63; r = 21, 3r = -1) -> 2.4, 1.76;
//   -2 lines 1.55; r = 1 (+1 line, every pair) 1.60.
// - striped Pointers int32 Local L1000 (4.65-4.86 clean), linear H / byte fills int32 L1908
//   (2.38-2.45 / 2.76-2.90): r = 4 mod 8 -> 5.0-5.5 / 2.5 / 2.9, 8 mod 16 -> 4.9 / 2.8 / 3.2,
//   16 and 48 -> 5.8 / 2.9-3.0 / 3.4-3.5, 32 -> 7.7 / 3.2 / 3.7, with FEWER L1 misses: a
//   structural hazard at strides of 256 B multiples, not capacity.  Odd r and r = 2 mod 4 clean.
// At most 9 lines of padding a row.  The block keeps the allocator's 64-byte alignment.
// The stride rule alone: the row stride in elements for nrows rows of len elements.
template <class T>
inline std::size_t spread_stride(std::size_t len, int nrows) {
    constexpr std::size_t line = 64 / sizeof(T);
    std::size_t lines = (len + line - 1) / line;
    auto spread = [nrows](std::size_t r) {
        if (r % 4 == 0) return false;
        for (int k = 1; k < nrows; ++k) {
            const std::size_t d = (std::size_t(k) * r) % 64;
            if (d < 4 || d > 60) return false;
        }
        return true;
    };
    while (!spread(lines)) ++lines;
    return lines * line;
}

template <class T, class Vec>
inline T* spread_rows(Vec& block, std::size_t len, int nrows, std::size_t& stride) {
    stride = spread_stride<T>(len, nrows);
    if (block.size() < stride * nrows) block.resize(stride * nrows);
    return block.data();
}

// Whether the whole-table layouts are spread too: the striped Scores tables placed at
// table_lines and padded to spread_stride, the linear H table padded.  Only where the L1D is
// narrow (<= 4 ways: Bulldozer / Piledriver, 16 KB 4-way), which is where rows sharing a set
// thrashed: on a 12-way L1 the placement COST the Scores kernel (nighthaven AVX2: float32
// Global L2030 1.58x, int32 / double L1000 1.22-1.25x; solace AVX-512 1.06-1.13x) and the
// padded H stride moved its arms +-4 %; the rolling-row blocks (spread_rows) were neutral
// there and are not gated.  glibc reads the associativity from cpuid (skynet's VM reports
// 2-way, which the gate takes); macOS has no _SC_LEVEL1_DCACHE_ASSOC: off.
// NWGRAD_TABLE_SPREAD=0/1 overrides; table_spread_mode() is the tests' switch (-1 = auto).
inline std::atomic<int>& table_spread_mode() noexcept {
    static std::atomic<int> m{-1};
    return m;
}
inline bool table_spread() noexcept {
    const int m = table_spread_mode().load(std::memory_order_relaxed);
    if (m >= 0) return m != 0;
    static const bool narrow = [] {
        if (const char* e = std::getenv("NWGRAD_TABLE_SPREAD")) return std::atoi(e) != 0;
#if defined(_SC_LEVEL1_DCACHE_ASSOC)
        const long a = sysconf(_SC_LEVEL1_DCACHE_ASSOC);
        return a > 0 && a <= 4;
#else
        return false;
#endif
    }();
    return narrow;
}

// The lines (mod 64) at which the striped Scores tables start, VM at 0, VX at a, VY at b,
// for a row stride of R lines (mod 64; spread_stride's rule with nrows = 2).  The six rows a
// fill walks, i (0, a, b) and i-1 (R lines earlier), are kept >= 4 lines apart and, first,
// at most two to a class of line mod 4 (spread_rows' 256 B hazard).  Computed once.
struct TableLines { int a, b; };
inline TableLines table_lines(std::size_t R) {
    static const std::array<TableLines, 64> tbl = [] {
        std::array<TableLines, 64> t{};
        auto dist = [](int x) { x = ((x % 64) + 64) % 64; return x < 64 - x ? x : 64 - x; };
        for (int r = 0; r < 64; ++r) {
            TableLines best{21, 42}; int best_score = 1 << 30;
            for (int a = 1; a < 64; ++a)
                for (int b = a + 1; b < 64; ++b) {
                    const int v[6] = {0, a, b, -r, a - r, b - r};
                    int mind = 64, cls[4] = {0, 0, 0, 0};
                    for (int x = 0; x < 6; ++x) {
                        ++cls[((v[x] % 4) + 4) % 4];
                        for (int y = x + 1; y < 6; ++y) mind = std::min(mind, dist(v[x] - v[y]));
                    }
                    if (mind < 4) continue;
                    const int mc = std::max(std::max(cls[0], cls[1]), std::max(cls[2], cls[3]));
                    const int score = mc * 100 - mind;
                    if (score < best_score) { best_score = score; best = {a, b}; }
                }
            t[(std::size_t)r] = best;
        }
        return t;
    }();
    return tbl[R % 64];
}

// The default (and, for the soft path, only) buffer type.  Aliasing rather than
// renaming keeps every existing `DpBuffer` reference and the double build untouched.
using DpBuffer = DpBufferT<double>;

// Per-thread scratch that outlives its thread.  A batch call's workers are fresh threads,
// so a plain `static thread_local` scratch is built, page-faulted and freed again on every
// call: nighthaven, protein L400 affine Global paths, 6 threads, int32 narrowed onto the
// int16 Scores fill (three int16 tables a pair in the scratch) ran 8300 Mcell/s against the
// int16 class's 20700, whose tables live in the batch's pooled Work.  Here a thread leases
// its scratch from a process-wide pool and hands it back when it exits; the next call's
// workers find it warm.  The pool is never destroyed (threads may outlive static
// destruction) and holds at most as many objects as threads ever ran at once.
template <class S>
struct NwScratchPool {
    static NwScratchPool& get() { static NwScratchPool* p = new NwScratchPool; return *p; }
    S* take() {
        {
            std::lock_guard<std::mutex> g(m_);
            if (!free_.empty()) { S* s = free_.back(); free_.pop_back(); return s; }
        }
        return new S;
    }
    void put(S* s) noexcept {
        try { std::lock_guard<std::mutex> g(m_); free_.push_back(s); }
        catch (...) { delete s; }
    }
private:
    std::mutex m_;
    std::vector<S*> free_;
};
template <class S>
struct NwScratchLease {
    S* p = nullptr;
    // (a scratch with pool_keep() may decline: one grown past what is worth holding on to)
    ~NwScratchLease() {
        if (!p) return;
        if constexpr (requires(const S& x) { { x.pool_keep() } -> std::convertible_to<bool>; }) {
            if (!p->pool_keep()) { delete p; return; }
        }
        NwScratchPool<S>::get().put(p);
    }
    S& get() { if (!p) p = NwScratchPool<S>::get().take(); return *p; }
};
template <class S>
inline S& nw_pooled_scratch() {
    static thread_local NwScratchLease<S> l;
    return l.get();
}
