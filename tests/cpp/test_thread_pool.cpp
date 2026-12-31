// The persistent worker pool (parallel.hpp): run_workers_guarded hands multi-threaded
// calls to parked threads.  Here, unlike from Python (where the GIL serialises calls),
// calls really overlap: several threads dispatch at once, so all but one take the
// spawn fallback while the pool is busy, and a call nested inside a worker must not
// deadlock.  Results must equal the one-thread / spawn answers exactly.
#include "catch.hpp"
#include "align_params.hpp"
#include "seq_pair_batch.hpp"
#include <array>
#include <atomic>
#include <functional>
#include <random>
#include <stdexcept>
#include <thread>

namespace {

long run_sum(int nt, size_t N) {
    std::atomic<size_t> idx{0};
    std::atomic<long> sum{0};
    run_workers_guarded(nt, [&] {
        for (size_t i; (i = idx.fetch_add(1)) < N;) sum += static_cast<long>(i);
    });
    return sum.load();
}

long tri(size_t N) { return N ? static_cast<long>(N * (N - 1) / 2) : 0; }

struct PoolSwitch {
    bool saved = thread_pool_enabled();
    explicit PoolSwitch(bool on) { set_thread_pool_enabled(on); }
    ~PoolSwitch() { set_thread_pool_enabled(saved); }
};

AlignParams unit_params() {
    std::array<double, 400> src{};
    for (int i = 0; i < 20; ++i) src[i * 20 + i] = 1.0;
    AlignParams p(SubstMatrix(src.data()));
    p.gap_extend_a = p.gap_extend_b = 1.0;
    p.gap_open_a = p.gap_open_b = 3.0;
    return p;
}

std::vector<std::string> random_seqs(size_t n, unsigned seed) {
    static const char aa[] = "ACDEFGHIKLMNPQRSTVWY";
    std::mt19937 rng(seed);
    std::vector<std::string> out(n);
    for (auto& s : out) {
        s.resize(5 + rng() % 40);
        for (auto& c : s) c = aa[rng() % 20];
    }
    return out;
}

std::vector<std::string_view> views(const std::vector<std::string>& v) {
    return {v.begin(), v.end()};
}

}  // namespace

TEST_CASE("thread pool: every item once, at every thread count", "[pool]") {
    PoolSwitch on(true);
    for (int nt : {1, 2, 3, 4, 8, 16})
        for (size_t N : {size_t(0), size_t(1), size_t(7), size_t(1000)})
            REQUIRE(run_sum(nt, N) == tri(N));
}

TEST_CASE("thread pool: overlapping calls from several threads, and nested calls", "[pool]") {
    PoolSwitch on(true);
    std::atomic<int> bad{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t)
        ts.emplace_back([&, t] {
            for (int r = 0; r < 500; ++r) {
                const size_t N = 1 + static_cast<size_t>(r % 50);
                if (run_sum(2 + (t + r) % 7, N) != tri(N)) ++bad;
            }
        });
    for (auto& t : ts) t.join();
    REQUIRE(bad.load() == 0);
    std::atomic<long> nested{0};
    run_workers_guarded(4, [&] { nested += run_sum(3, 100); });
    REQUIRE(nested.load() % tri(100) == 0);
    REQUIRE(nested.load() >= tri(100));
}

TEST_CASE("thread pool: a worker's exception reaches the caller, and the pool survives it", "[pool]") {
    PoolSwitch on(true);
    REQUIRE_THROWS_AS(run_workers_guarded(4, [] { throw std::runtime_error("boom"); }),
                      std::runtime_error);
    REQUIRE(run_sum(4, 100) == tri(100));
}

TEST_CASE("thread pool: batch results identical pool vs spawn, with overlapping calls", "[pool]") {
    const AlignParams p = unit_params();
    const auto A = random_seqs(300, 1), B = random_seqs(300, 2);
    auto run = [&](int nt) {
        SeqPairBatch b(views(A), views(B), p, GapModel::Affine, AlignMode::Local, GradMode::Hard, nt);
        const double total = b.score_and_grad(true);
        std::vector<double> s = b.scores();
        s.push_back(total);
        return s;
    };
    std::vector<double> ref;
    {
        PoolSwitch off(false);
        ref = run(1);
        REQUIRE(run(8) == ref);
    }
    PoolSwitch on(true);
    for (int nt : {2, 4, 8, 16}) REQUIRE(run(nt) == ref);
    std::atomic<int> bad{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t)
        ts.emplace_back([&, t] {
            for (int r = 0; r < 10; ++r)
                if (run(2 + (t + r) % 6) != ref) ++bad;
        });
    for (auto& t : ts) t.join();
    REQUIRE(bad.load() == 0);
}

// Several callers at once, each with a batch of its own: what the Python bindings allow
// since the batch calls release the GIL.  Every kind of call that keeps state outside
// its batch is here -- the score-only tiers' predictors, the adaptive band's, the soft
// path's read table, the worker pool -- so that the thread sanitizer sees them overlap.
// Each caller's results must be the ones a lone caller gets.
namespace {

std::vector<std::string> related(const std::vector<std::string>& a, unsigned seed) {
    static const char aa[] = "ACDEFGHIKLMNPQRSTVWY";
    std::mt19937 rng(seed);
    std::vector<std::string> out = a;
    for (auto& s : out)
        for (auto& c : s)
            if (rng() % 8 == 0) c = aa[rng() % 20];
    return out;
}

std::vector<std::string> long_seqs(size_t n, size_t len, unsigned seed) {
    static const char aa[] = "ACDEFGHIKLMNPQRSTVWY";
    std::mt19937 rng(seed);
    std::vector<std::string> out(n);
    for (auto& s : out) {
        s.resize(len + rng() % 20);
        for (auto& c : s) c = aa[rng() % 20];
    }
    return out;
}

template <class T, GradMode G>
std::vector<double> one_call(const std::vector<std::string>& A, const std::vector<std::string>& B,
                             const AlignParams& p, GapModel gm, AlignMode am, int nt, bool stream) {
    if (stream) {
        SeqPairBatchT<T> b(gm, am, G, nt);
        std::vector<ProblemInstance> pr(A.size());
        for (size_t i = 0; i < A.size(); ++i) { pr[i].seq_a = A[i]; pr[i].seq_b = B[i]; }
        BatchResult r = b.align(pr, p);
        r.scores.push_back(r.grad.gap_extend_a);
        return r.scores;
    }
    SeqPairBatchT<T> b(views(A), views(B), p, gm, am, G, nt);
    std::vector<double> s;
    for (int step = 0; step < 3; ++step) {      // a short training loop: set_params, score, sum
        b.set_params(p);
        s.push_back(b.score_and_grad(false));
        if (G != GradMode::None) s.push_back(b.compute_grad().gap_extend_a);
        if (G == GradMode::Soft && step == 1) s.push_back(static_cast<double>(b[0].guide_j().back()));
    }
    const std::vector<double> sc = b.scores();
    s.insert(s.end(), sc.begin(), sc.end());
    return s;
}

}  // namespace

TEST_CASE("several callers at once, each with its own batch", "[pool][callers]") {
    const AlignParams p = unit_params();
    const auto A = random_seqs(200, 11), B = related(A, 12);
    const auto LA = long_seqs(6, 420, 13), LB = related(LA, 14);
    struct Job { std::function<std::vector<double>(int)> run; std::vector<double> ref; };
    std::vector<Job> jobs;
    auto add = [&](std::function<std::vector<double>(int)> f) { jobs.push_back({f, f(1)}); };
    using GM = GapModel; using AM = AlignMode;
    add([&](int nt) { return one_call<float, GradMode::Hard>(A, B, p, GM::Affine, AM::Local, nt, false); });
    add([&](int nt) { return one_call<double, GradMode::Hard>(A, B, p, GM::Linear, AM::Global, nt, false); });
    add([&](int nt) { return one_call<int16_t, GradMode::None>(A, B, p, GM::Affine, AM::Local, nt, false); });
    add([&](int nt) { return one_call<int32_t, GradMode::None>(A, B, p, GM::Linear, AM::Glocal, nt, false); });
    add([&](int nt) { return one_call<int32_t, GradMode::None>(LA, LB, p, GM::Affine, AM::Global, nt, false); });
    add([&](int nt) { return one_call<int32_t, GradMode::Hard>(LA, LB, p, GM::Linear, AM::Global, nt, false); });
    add([&](int nt) { return one_call<float, GradMode::None>(LA, LB, p, GM::Affine, AM::Local, nt, false); });
    add([&](int nt) { return one_call<double, GradMode::Hard>(A, B, p, GM::Affine, AM::Global, nt, true); });
    add([&](int nt) { return one_call<int16_t, GradMode::None>(A, B, p, GM::Affine, AM::Local, nt, true); });
    // The soft path is not bit-exact across fills, and the fill may depend on the thread
    // count (the shared fill's byte budget): its reference is taken at the count it runs at.
    std::vector<Job> soft;
    for (int nt : {1, 2, 3}) {
        soft.push_back({[&, nt](int) { return one_call<float, GradMode::Soft>(A, B, p, GM::Affine, AM::Local, nt, false); }, {}});
        soft.push_back({[&, nt](int) { return one_call<double, GradMode::Soft>(A, B, p, GM::Linear, AM::Global, nt, false); }, {}});
    }
    for (auto& j : soft) j.ref = j.run(0);
    for (bool pool : {true, false}) {
        PoolSwitch sw(pool);
        std::atomic<int> bad{0};
        std::vector<std::thread> ts;
        for (int t = 0; t < 6; ++t)
            ts.emplace_back([&, t] {
                for (int r = 0; r < 3; ++r) {
                    for (size_t k = 0; k < jobs.size(); ++k) {
                        const Job& j = jobs[(k + t) % jobs.size()];
                        if (j.run(1 + (t + r + static_cast<int>(k)) % 4) != j.ref) ++bad;
                    }
                    for (size_t k = 0; k < soft.size(); ++k) {
                        const Job& j = soft[(k + t) % soft.size()];
                        if (j.run(0) != j.ref) ++bad;
                    }
                }
            });
        for (auto& t : ts) t.join();
        REQUIRE(bad.load() == 0);
    }
}
