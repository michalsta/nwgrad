#pragma once

// ── The k best alignments of one pair, lazily (AGENTS.md, "k-best alignments") ──────────
//
// KBestT<T> enumerates the distinct paths through a pair's Viterbi DP graph best first:
// each next() computes exactly one more path (recursive enumeration, Jimenez & Marzal 1999,
// over the score tables of a Scores-traceback fill, read backwards from the end), so k need
// not be known in advance.  Path #1 is align()'s path under the Pointers / Scores traceback,
// bit for bit.  Every mode (Global, Local, Glocal and the semi-global free ends), both gap
// models, the Full band, every scalar type the extension exposes.
//
// The interface: nothing here needs the Aligner (gap model and mode are passed as the ints of
// GapModel / AlignMode).  The bodies are in kbest.inl (the interface) and kbest_core.inl (the
// enumeration over an Aligner), included at the end of this header for header-only use.  The
// Python extension defines NWGRAD_KBEST_EXTERN and compiles them in a unit of their own
// (kbest.cpp), linked last, which only its bindings call; that unit compiles its OWN copy of the
// Aligner, with internal linkage, so it shares no function with the engine units at all
// (AGENTS.md, "Code placement" and "k-best alignments").

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "align_params.hpp"
#include "simd_levels.hpp"   // kSg*, kBackendAuto

// The live enumerations (each holds its score tables): tests check they are freed.
inline std::atomic<long>& nw_kbest_live_runs() noexcept { static std::atomic<long> c{0}; return c; }

// One path as the enumeration reports it (moves from the start: 0 diagonal, 1 gap in B, 2 gap in A).
struct KBestPathOut {
    double score = 0;
    int i0 = 0, j0 = 0, i1 = 0, j1 = 0;
    std::vector<uint8_t> moves;
};
// The enumeration (the fill and its bookkeeping, per gap model and mode: kbest_core.inl).
template <class T>
struct KBestRunBase {
    virtual ~KBestRunBase() = default;
    virtual bool next(KBestPathOut& out, size_t k) = 0;
    virtual std::pair<size_t, size_t> bookkeeping() const = 0;
};
// A path's hard gradient (an aligner set to the problem: kbest_core.inl).
template <class T>
struct KBestGradBase {
    virtual ~KBestGradBase() = default;
    virtual void hard_grad(int i0, int j0, const std::vector<uint8_t>& mv, AlignParams& g) = 0;
};
// The pair, its params and settings, shared by the enumeration and every yielded alignment.
template <class T>
struct KBestProblem {
    std::vector<uint8_t> a, b;
    AlignParams params;
    std::vector<uint16_t> track, gap_track;
    int gm = 1, am = 0;                          // GapModel / AlignMode as ints
    int sg = kSgGlocal;
    std::mutex mu;                               // grad and its cache
    std::unique_ptr<KBestGradBase<T>> grad;
    explicit KBestProblem(const AlignParams& p) : params(p) {}
    template <class Al> void configure(Al& al) const {
        al.set_free_ends(sg);
        al.set_problem(std::span<const uint8_t>(a), std::span<const uint8_t>(b), params, 0, {},
                       std::span<const uint16_t>(track), std::span<const uint16_t>(gap_track));
    }
};

// One alignment the enumeration yielded: its score (accumulated in the DP's own precision
// and order, as the table holds it), its rank (1-based), where it starts and ends in the DP
// ((i, j): i residues of A and j of B consumed) and its moves from the start (0 diagonal,
// 1 gap in B, 2 gap in A).  The gradient is computed on first use (grad()).
template <class T>
class KBestAlignmentT {
public:
    // Out of line (kbest.inl): the bindings copy and move these, and an inline copy would make
    // them, not the units linked after them, instantiate shared_ptr's control-block functions,
    // moving those units' code (seen: batch_soft_defer's block, 64 bytes on x86).
    KBestAlignmentT();
    KBestAlignmentT(const KBestAlignmentT&);
    KBestAlignmentT(KBestAlignmentT&&) noexcept;
    KBestAlignmentT& operator=(const KBestAlignmentT&);
    KBestAlignmentT& operator=(KBestAlignmentT&&) noexcept;
    ~KBestAlignmentT();
    double score() const noexcept { return score_; }
    size_t rank() const noexcept { return rank_; }
    std::pair<int, int> start() const noexcept { return {i0_, j0_}; }
    std::pair<int, int> end() const noexcept { return {i1_, j1_}; }
    const std::vector<uint8_t>& moves() const noexcept { return moves_; }

    // As SeqPair's: gapped strings; Biopython coordinates (a column at the start, at each
    // change of move type, at the end).
    std::pair<std::string, std::string> aligned() const;
    std::pair<std::vector<int64_t>, std::vector<int64_t>> coordinates() const;
    // The hard gradient of this path's score with respect to the params, as score_and_grad()
    // returns it (K sets when tracked).  Computed by the Hirschberg path consumer of an
    // aligner set to this problem (Aligner::hard_grad over a held path), once, then cached.
    AlignParams grad() const;
    bool grad_ready() const;   // (tests: whether grad() ran)

private:
    template <class> friend class KBestT;
    double score_ = 0;
    size_t rank_ = 0;
    int i0_ = 0, j0_ = 0, i1_ = 0, j1_ = 0;
    std::vector<uint8_t> moves_;
    std::shared_ptr<KBestProblem<T>> prob_;
    mutable std::shared_ptr<const AlignParams> grad_;
};

// The enumeration.  Construction validates and encodes the pair and runs the fill (the
// score tables, O(m n), owned until this object is destroyed); next() is not thread-safe
// against itself on one object (the bindings serialize it); a yielded alignment holds only
// the pair and params (for grad()), never the tables.
template <class T>
class KBestT {
public:
    // gap_model / mode: static_cast<int>(GapModel / AlignMode); free_ends: kSgFree* bits
    // (Glocal only; kSgGlocal is glocal's); kernel: the fill's
    // backend (results are bit-exact across backends).  track / gap_track as SeqPair's
    // (empty: untracked, unless params has K > 1 sets).  band > 0 throws: Full only.
    KBestT(std::string_view a, std::string_view b, const AlignParams& params, int gap_model,
           int mode, int free_ends = kSgGlocal, int kernel = kBackendAuto,
           std::vector<uint16_t> track = {}, std::vector<uint16_t> gap_track = {}, int band = 0);
    KBestT(KBestT&&) noexcept;
    KBestT& operator=(KBestT&&) noexcept;
    ~KBestT();

    // The next alignment, or nothing once every path has been yielded.
    std::optional<KBestAlignmentT<T>> next();
    // Stop: no more alignments; the tables and the bookkeeping are freed now.
    void close() noexcept;
    size_t yielded() const noexcept { return yielded_; }
    bool exhausted() const noexcept { return done_; }
    // Candidate bookkeeping held (tests, the laziness check): nodes with a candidate list,
    // and entries over all of them and the sink.
    std::pair<size_t, size_t> bookkeeping() const noexcept;

private:
    std::shared_ptr<KBestProblem<T>> prob_;
    std::unique_ptr<KBestRunBase<T>> run_;
    size_t yielded_ = 0;
    bool done_ = false;
};

#if !defined(NWGRAD_KBEST_EXTERN)
#include "aligner.hpp"
#include "kbest_core.inl"
#include "kbest.inl"
#endif
