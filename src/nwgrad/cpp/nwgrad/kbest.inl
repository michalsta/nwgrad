#pragma once

// ── The k-best enumeration (kbest.hpp): the interface's bodies ─────────────────────────
//
// Header-only use: included by kbest.hpp, after kbest_core.inl.  The extension compiles it in
// kbest.cpp, outside the anonymous namespace that holds that unit's own Aligner and the core
// (nw_kbest_run / nw_kbest_grad, found there by unqualified lookup).  The design, the
// distinctness rule and the order are described in kbest_core.inl and AGENTS.md.

#include <stdexcept>

template <class T>
KBestT<T>::KBestT(std::string_view a, std::string_view b, const AlignParams& params, int gm,
                  int am, int free_ends, int kernel, std::vector<uint16_t> track,
                  std::vector<uint16_t> gap_track, int band) {
    if (band != 0)
        throw std::invalid_argument("nwgrad: the k-best alignments run the full DP only (band=0); "
                                    "a guide band is not supported");
    auto p = std::make_shared<KBestProblem<T>>(params);
    const Alphabet& alpha = params.matrix.alphabet();
    p->a = alpha.encode(a);
    p->b = alpha.encode(b);
    p->track = std::move(track);
    p->gap_track = std::move(gap_track);
    p->gm = gm; p->am = am; p->sg = free_ends;
    p->grad = nw_kbest_grad<T>(*p);
    run_ = nw_kbest_run<T>(p, kernel);
    prob_ = std::move(p);
}
template <class T> KBestT<T>::KBestT(KBestT&&) noexcept = default;
template <class T> KBestT<T>& KBestT<T>::operator=(KBestT&&) noexcept = default;
template <class T> KBestT<T>::~KBestT() = default;

template <class T>
std::optional<KBestAlignmentT<T>> KBestT<T>::next() {
    if (done_ || !run_) return std::nullopt;
    KBestPathOut p;
    if (!run_->next(p, yielded_ + 1)) {
        close();   // nothing more to yield: free the tables now
        return std::nullopt;
    }
    ++yielded_;
    KBestAlignmentT<T> out;
    out.score_ = p.score;
    out.rank_ = yielded_;
    out.i0_ = p.i0; out.j0_ = p.j0; out.i1_ = p.i1; out.j1_ = p.j1;
    out.moves_ = std::move(p.moves);
    out.prob_ = prob_;
    return out;
}
template <class T>
void KBestT<T>::close() noexcept {
    done_ = true;
    run_.reset();
}
template <class T>
std::pair<size_t, size_t> KBestT<T>::bookkeeping() const noexcept {
    return run_ ? run_->bookkeeping() : std::pair<size_t, size_t>{0, 0};
}

template <class T> KBestAlignmentT<T>::KBestAlignmentT() = default;
template <class T> KBestAlignmentT<T>::KBestAlignmentT(const KBestAlignmentT&) = default;
template <class T> KBestAlignmentT<T>::KBestAlignmentT(KBestAlignmentT&&) noexcept = default;
template <class T> KBestAlignmentT<T>& KBestAlignmentT<T>::operator=(const KBestAlignmentT&) = default;
template <class T> KBestAlignmentT<T>& KBestAlignmentT<T>::operator=(KBestAlignmentT&&) noexcept = default;
template <class T> KBestAlignmentT<T>::~KBestAlignmentT() = default;

template <class T>
std::pair<std::string, std::string> KBestAlignmentT<T>::aligned() const {
    const std::string& sym = prob_->params.matrix.alphabet().symbols();
    std::string sa, sb;
    sa.reserve(moves_.size()); sb.reserve(moves_.size());
    size_t i = static_cast<size_t>(i0_), j = static_cast<size_t>(j0_);
    for (uint8_t k : moves_) {
        sa.push_back(k == 2 ? '-' : sym[prob_->a[i++]]);
        sb.push_back(k == 1 ? '-' : sym[prob_->b[j++]]);
    }
    return {std::move(sa), std::move(sb)};
}
template <class T>
std::pair<std::vector<int64_t>, std::vector<int64_t>> KBestAlignmentT<T>::coordinates() const {
    int64_t x = i0_, y = j0_;
    std::vector<int64_t> ci{x}, cj{y};
    for (size_t k = 0; k < moves_.size();) {
        size_t e = k;
        while (e < moves_.size() && moves_[e] == moves_[k]) ++e;
        const int64_t len = static_cast<int64_t>(e - k);
        if (moves_[k] != 2) x += len;
        if (moves_[k] != 1) y += len;
        if (e < moves_.size()) { ci.push_back(x); cj.push_back(y); }
        k = e;
    }
    ci.push_back(x); cj.push_back(y);
    return {std::move(ci), std::move(cj)};
}
template <class T>
bool KBestAlignmentT<T>::grad_ready() const {
    std::lock_guard<std::mutex> lk(prob_->mu);
    return static_cast<bool>(grad_);
}
template <class T>
AlignParams KBestAlignmentT<T>::grad() const {
    std::lock_guard<std::mutex> lk(prob_->mu);
    if (!grad_) {
        AlignParams g = AlignParams::zeros_like(prob_->params);
        prob_->grad->hard_grad(i0_, j0_, moves_, g);
        grad_ = std::make_shared<const AlignParams>(std::move(g));
    }
    return *grad_;
}
