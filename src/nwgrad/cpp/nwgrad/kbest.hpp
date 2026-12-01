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
// Declarations only: the bodies are in kbest.inl, included at the end of this header for
// header-only use.  The Python extension defines NWGRAD_KBEST_EXTERN and compiles them in a
// unit of their own (kbest.cpp), linked last, which only its bindings call: nothing in the
// engine units reaches it (AGENTS.md, "Code placement").

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "align_params.hpp"
#include "aligner.hpp"

#include <atomic>

// The live enumerations (each holds its score tables): tests check they are freed.
inline std::atomic<long>& nw_kbest_live_runs() noexcept { static std::atomic<long> c{0}; return c; }

template <class T> struct KBestProblem;   // the pair, its params and the gradient's aligner
template <class T> struct KBestRunBase;   // the fill and the enumeration (per gap model, mode)

// One alignment the enumeration yielded: its score (accumulated in the DP's own precision
// and order, as the table holds it), its rank (1-based), where it starts and ends in the DP
// ((i, j): i residues of A and j of B consumed) and its moves from the start (0 diagonal,
// 1 gap in B, 2 gap in A).  The gradient is computed on first use (grad()).
template <class T>
class KBestAlignmentT {
public:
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
    template <class, GapModel, AlignMode> friend struct KBestRun;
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
    // free_ends: kSgFree* bits (Glocal only; kSgGlocal is glocal's); kernel: the fill's
    // backend (results are bit-exact across backends).  track / gap_track as SeqPair's
    // (empty: untracked, unless params has K > 1 sets).  band > 0 throws: Full only.
    KBestT(std::string_view a, std::string_view b, const AlignParams& params, GapModel gm,
           AlignMode am, int free_ends = kSgGlocal, int kernel = kBackendAuto,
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

#if !defined(NWGRAD_KBEST_EXTERN) || defined(NWGRAD_KBEST_UNIT)
#include "kbest.inl"
#endif
