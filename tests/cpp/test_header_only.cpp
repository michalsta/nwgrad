#include "catch.hpp"
#include "seq_pair_batch.hpp"

TEST_CASE("header-only consumer links no dispatched kernels", "[header-only]") {
    for (SimdLevel level : detect_available_levels()) {
        const auto& k = level_kernels(static_cast<int>(level));
        REQUIRE(k.d.viterbi == nullptr);
        REQUIRE(k.f.viterbi == nullptr);
        REQUIRE(k.i32.viterbi == nullptr);
        REQUIRE(k.d.score == nullptr);
        REQUIRE(k.f.score == nullptr);
        REQUIRE(k.d.hb_sweep == nullptr);
        REQUIRE(k.f.hb_sweep == nullptr);
        REQUIRE(k.d.inter_fill == nullptr);
        REQUIRE(k.f.inter_fill == nullptr);
        REQUIRE(k.i16.inter_fill == nullptr);
        REQUIRE(k.inter_soft == nullptr);
    }
}

template<class T, GapModel GM, AlignMode AM, AlignBand AB>
static void check_alignment() {
    AlignParams params(Alphabet::dna());
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) params.matrix.at(i, j) = i == j ? 2 : -1;
    params.gap_open_a = params.gap_open_b = 2;
    params.gap_extend_a = params.gap_extend_b = 1;
    for (auto tb : {TracebackMode::Scores, TracebackMode::Pointers,
                    TracebackMode::Hirschberg, TracebackMode::HirschbergPmax}) {
        if constexpr (AB == AlignBand::GuideBanded) {
            if (is_hirschberg(tb)) continue;
        }
        Aligner<GM, AM, AB, T> al;
        DpBufferT<T> buf;
        al.set_traceback(tb);
        al.set_hb_cutoff(2); // Exercise recursion, not just its pointer base case.
        al.set_problem("ACGT", "ACGT", params, AB == AlignBand::Full ? 0 : 1);
        al.compute_viterbi(buf);
        REQUIRE(al.score() == 8);
        REQUIRE(al.aligned(buf) == std::make_pair(std::string("ACGT"), std::string("ACGT")));
        auto grad = AlignParams::zeros_like(params);
        al.hard_grad(buf, grad);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) REQUIRE(grad.matrix.at(i, j) == (i == j ? 1 : 0));
        REQUIRE(grad.gap_extend_a == 0);
        REQUIRE(grad.gap_extend_b == 0);
    }
}

TEMPLATE_TEST_CASE("header-only fallback aligns across modes and precisions",
                   "[header-only]", float, double) {
    check_alignment<TestType, GapModel::Affine, AlignMode::Global, AlignBand::Full>();
    check_alignment<TestType, GapModel::Affine, AlignMode::Local, AlignBand::Full>();
    check_alignment<TestType, GapModel::Linear, AlignMode::Global, AlignBand::Full>();
    check_alignment<TestType, GapModel::Linear, AlignMode::Local, AlignBand::Full>();
    check_alignment<TestType, GapModel::Affine, AlignMode::Global, AlignBand::GuideBanded>();
    check_alignment<TestType, GapModel::Affine, AlignMode::Local, AlignBand::GuideBanded>();
}

// A batch's score_and_grad() and the streaming align() must link and run with no level
// unit: the unit-cost tier's several-pairs pass lives in simd_levels.cpp, and a direct
// call to it once left this consumer with an undefined reference.
TEST_CASE("header-only consumer runs a batch and a stream", "[header-only]") {
    AlignParams params(Alphabet::dna());
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) params.matrix.at(i, j) = i == j ? 2 : -1;
    params.gap_open_a = params.gap_open_b = 2;
    params.gap_extend_a = params.gap_extend_b = 1;
    std::vector<std::string> a, b;
    for (int k = 0; k < 600; ++k) {
        a.push_back(std::string(8 + k % 7, "ACGT"[k % 4]));
        b.push_back(a.back());
    }
    const std::vector<std::string_view> va(a.begin(), a.end()), vb(b.begin(), b.end());
    for (GradMode gm : {GradMode::None, GradMode::Hard}) {
        SeqPairBatchT<double> batch(va, vb, params, GapModel::Affine, AlignMode::Global, gm, 2);
        batch.score_and_grad();
        const std::vector<double> bs = batch.scores();
        SeqPairBatchT<double> stream(GapModel::Affine, AlignMode::Global, gm, 2);
        std::vector<ProblemInstance> pr(a.size());
        for (size_t k = 0; k < a.size(); ++k) { pr[k].seq_a = a[k]; pr[k].seq_b = b[k]; }
        const BatchResult r = stream.align(pr, params);
        for (size_t k = 0; k < a.size(); ++k) {
            REQUIRE(bs[k] == 2.0 * static_cast<double>(a[k].size()));
            REQUIRE(r.scores[k] == bs[k]);
        }
    }
}
