// The unified affine walk against the six walkers it replaced (858a6fd).
//
// Before 858a6fd the affine traceback was walked by six functions: the guide, the hard
// gradient and the index path, each once over score tables and once over pointers
// (guide_j_affine, guide_j_affine_ptr, hard_grad_affine, hard_grad_affine_ptr,
// aligned_affine, traceback_affine_impl).  walk_affine replaced them, bit-identical by
// claim.  This program builds the library as it was then (namespace oldnw, read from git
// by tests/oldwalk/oldwalk.cmake) beside the current one and holds the two against each
// other on random problems, at one Viterbi backend per run:
//
//   score, guide_j_from_viterbi(buf), aligned(buf), hard_grad(buf, g),
//   hard_grad_and_guide(buf, g, gj), and on the own buffer alignment() and aligned()
//
// must agree exactly (doubles by value; a score or gradient entry differing only in the
// sign of a zero is counted apart, not as a difference).  A problem one version rejects must be rejected by the other.
//
// Each iteration draws one problem and runs it as 8 cases: double / float32 x Global /
// Local x Full / GuideBanded, each with its own traceback (Scores, Pointers, or a
// Hirschberg mode on a pair short enough to run as Pointers), row-wise Full fill or not,
// band and guide.  Problems: DNA or protein, integral matrices and gaps (ties common),
// tenths (not representable in binary), random reals, asymmetric matrices, empty and
// repetitive sequences, related pairs, now and then a negative gap cost or a bad guide.
// An iteration's draws depend only on (seed, iteration), so a reported difference is
// reproduced by --seed S --first I --iters 1.
//
// Usage: nwgrad_oldwalk_cmp --isa <scalar_fallback|sse2|sse4|avx2|avx512|neon>
//                           [--iters N] [--seed S] [--first I] [--threads T] [--max-print K]
//                           [--canary] [--old-isa <backend>]
// --canary checks the checker: the current side's Hirschberg cases split (hb_cutoff 1), so
// at ties they return a different optimal path; differences must be reported (exit 1).
// --old-isa runs the old side at another backend (default: the same level; sse2 for sse4).
// A difference against an old simd level is re-run against the old scalar_fallback; if the
// current side matches that, it is counted as an old-level deviation (the old simd fill
// left its own scalar result: an old bug, fixed since), not as a difference.
// --iters defaults to NWGRAD_OLDWALK_ITERS or 2000.  The old library has no sse4 level:
// --isa sse4 runs the current sse4 kernels against the old sse2 ones.  A level the CPU
// cannot run exits 77 (ctest: skipped).  Exit 1 on any difference.

#include "oldnw_prelude.hpp"

#include <atomic>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "align_params.hpp"
#include "aligner.hpp"
#include "simd_levels.hpp"

namespace oldnw {
#include "nwgrad_old/aligner.hpp"
}

#define OLDWALK_STR_(x) #x
#define OLDWALK_STR(x) OLDWALK_STR_(x)

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {
        for (int k = 0; k < 4; ++k) next();
    }
    uint64_t next() {   // xorshift64*
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    int in(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<uint64_t>(hi - lo + 1)); }
    double u01() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    bool p(double q) { return u01() < q; }
};

uint64_t mix(uint64_t a, uint64_t b) {
    uint64_t z = a * 0x9E3779B97F4A7C15ull + b + 0x632BE59BD9B4E019ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// ── One problem (shared by its 8 cases) ──────────────────────────────────────
struct Problem {
    std::string alpha;
    std::vector<double> mat;   // N x N, row-major
    double go_a = 0, ge_a = 0, go_b = 0, ge_b = 0;
    std::string A, B;
    const char* mat_kind = "";
    const char* gap_kind = "";
};

// One case's configuration.
struct Config {
    int t = 0;        // 0 double, 1 float
    int am = 0;       // 0 Global, 1 Local
    int ab = 0;       // 0 Full, 1 GuideBanded
    int tb = 0;       // 0 Scores, 1 Pointers, 2 Hirschberg, 3 HirschbergPmax
    bool rowwise = false;
    int band = 0;
    std::vector<int> guide;   // empty: the default diagonal guide
};

const char* kProtein = "ACDEFGHIKLMNPQRSTVWY";

std::string random_seq(Rng& r, const std::string& al, int len) {
    std::string s(static_cast<size_t>(len), 'A');
    const int kind = r.in(0, 9);
    if (kind == 0 && len > 0) {            // repetitive: a short motif repeated
        const int ml = r.in(1, 3);
        std::string motif;
        for (int k = 0; k < ml; ++k) motif += al[r.in(0, (int)al.size() - 1)];
        for (int k = 0; k < len; ++k) s[k] = motif[k % ml];
    } else if (kind == 1) {                // two-letter
        const char x = al[r.in(0, (int)al.size() - 1)], y = al[r.in(0, (int)al.size() - 1)];
        for (int k = 0; k < len; ++k) s[k] = r.p(0.5) ? x : y;
    } else {
        for (int k = 0; k < len; ++k) s[k] = al[r.in(0, (int)al.size() - 1)];
    }
    return s;
}

std::string mutate(Rng& r, const std::string& al, const std::string& a, double rate) {
    std::string b;
    for (char c : a) {
        const double u = r.u01();
        if (u < rate / 3) continue;                                    // deletion
        if (u < 2 * rate / 3) { b += al[r.in(0, (int)al.size() - 1)]; continue; }   // substitution
        b += c;
        if (u < rate) b += al[r.in(0, (int)al.size() - 1)];            // insertion
    }
    return b;
}

int draw_len(Rng& r) {
    const double u = r.u01();
    if (u < 0.05) return 0;
    if (u < 0.70) return r.in(1, 40);
    if (u < 0.95) return r.in(1, 150);
    return r.in(151, 400);
}

double draw_gap(Rng& r, int kind) {
    switch (kind) {
        case 0:  return r.in(0, 6);                        // integral
        case 1:  return r.in(0, 60) * 0.1;                 // tenths
        default: return r.u01() * 6.0;                     // random real
    }
}

Problem draw_problem(Rng& r) {
    Problem P;
    P.alpha = r.p(0.5) ? "ACGT" : kProtein;
    const int N = static_cast<int>(P.alpha.size());
    P.mat.assign(static_cast<size_t>(N) * N, 0.0);
    const int mk = r.in(0, 4);
    static const char* mnames[] = {"ident", "int", "tenths", "real", "int-asym"};
    P.mat_kind = mnames[mk];
    const int hi = r.in(1, 6), lo = -r.in(0, 4);
    for (int x = 0; x < N; ++x)
        for (int y = 0; y <= x; ++y) {
            double v;
            switch (mk) {
                case 0:  v = (x == y) ? hi : lo; break;
                case 1:  v = r.in(-4, 6); break;
                case 2:  v = r.in(-40, 60) * 0.1; break;
                case 3:  v = r.u01() * 10.0 - 4.0; break;
                default: v = r.in(-4, 6); break;
            }
            P.mat[x * N + y] = P.mat[y * N + x] = v;
            if (mk == 4 && x != y) P.mat[y * N + x] = r.in(-4, 6);
        }
    const int gk = r.in(0, 2);
    static const char* gnames[] = {"int", "tenths", "real"};
    P.gap_kind = gnames[gk];
    P.go_a = draw_gap(r, gk); P.ge_a = draw_gap(r, gk);
    if (r.p(0.5)) { P.go_b = P.go_a; P.ge_b = P.ge_a; }
    else          { P.go_b = draw_gap(r, gk); P.ge_b = draw_gap(r, gk); }
    if (r.p(0.03)) P.ge_a = -P.ge_a - 1.0;        // rejected, or accepted, by both alike
    if (r.p(0.03)) P.go_b = -P.go_b - 0.5;
    P.A = random_seq(r, P.alpha, draw_len(r));
    if (!P.A.empty() && r.p(0.5)) P.B = mutate(r, P.alpha, P.A, r.u01() * 0.5);
    else                          P.B = random_seq(r, P.alpha, draw_len(r));
    return P;
}

Config draw_config(Rng& r, const Problem& P, int t, int am, int ab) {
    Config c;
    c.t = t; c.am = am; c.ab = ab;
    const int m = static_cast<int>(P.A.size()), n = static_cast<int>(P.B.size());
    // Hirschberg only where it is offered (Full; plain Hirschberg Global), and only on
    // pairs below the default cutoff (512 rows), where it runs as the Pointers fill and
    // the walk is one of the walkers under test.
    const double u = r.u01();
    if (ab == 0 && u < 0.15) c.tb = (am == 0 && r.p(0.5)) ? 2 : 3;
    else c.tb = r.p(0.5) ? 0 : 1;
    if (ab == 0) c.rowwise = r.p(0.3);
    if (ab == 1) {
        const double v = r.u01();
        c.band = v < 0.4 ? r.in(0, 3) : v < 0.8 ? r.in(0, 12) : r.in(0, n + 3);
        if (r.p(0.4)) {   // a supplied guide: monotone in [0, n], one entry per row
            c.guide.resize(static_cast<size_t>(m) + 1);
            int j = 0;
            for (int i = 0; i <= m; ++i) {
                j = std::min(n, j + (r.p(0.7) ? r.in(0, 2) : 0));
                c.guide[i] = j;
            }
            if (r.p(0.05) && m > 1) std::swap(c.guide.front(), c.guide.back());   // bad guide
            if (r.p(0.03)) c.guide.pop_back();                                    // wrong length
        }
    }
    return c;
}

// ── One side's result ────────────────────────────────────────────────────────
struct Result {
    bool threw = false;
    std::string what;
    double score = 0, score_own = 0;
    std::vector<int> guide, guide2;
    std::pair<std::string, std::string> al, al_own;
    std::vector<std::pair<int, int>> path;
    std::vector<double> grad, grad2;
};

// The same code against both libraries: NS is `oldnw` or empty (the current one).
#define OLDWALK_DEFINE_RUN(FN, NS)                                                              \
    template <class T, int AMi, int ABi>                                                        \
    void FN##_t(const Problem& P, const Config& c, int backend, Result& r, bool canary) {        \
        constexpr auto AM = AMi == 0 ? NS::AlignMode::Global : NS::AlignMode::Local;             \
        constexpr auto AB = ABi == 0 ? NS::AlignBand::Full : NS::AlignBand::GuideBanded;         \
        using Al = NS::Aligner<NS::GapModel::Affine, AM, AB, T>;                                 \
        const NS::Alphabet& alpha = NS::Alphabet::get(P.alpha);                                  \
        const int N = alpha.size();                                                             \
        try {                                                                                   \
            NS::SubstMatrix M(alpha);                                                           \
            for (int x = 0; x < N; ++x)                                                         \
                for (int y = 0; y < N; ++y) M.at(x, y) = P.mat[x * N + y];                      \
            NS::AlignParams p(M, P.go_a, P.ge_a, P.go_b, P.ge_b);                               \
            const std::vector<uint8_t> ea = alpha.encode(P.A), eb = alpha.encode(P.B);          \
            const NS::TracebackMode tbs[] = {NS::TracebackMode::Scores, NS::TracebackMode::Pointers, \
                NS::TracebackMode::Hirschberg, NS::TracebackMode::HirschbergPmax};               \
            auto setup = [&](Al& al) {                                                          \
                al.set_kernel(backend);                                                         \
                al.set_traceback(tbs[c.tb]);                                                    \
                if constexpr (ABi == 0) al.set_rowwise_full(c.rowwise);                         \
                if (canary && c.tb == 2) al.set_hb_cutoff(1);                                   \
                al.set_problem(std::span<const uint8_t>(ea), std::span<const uint8_t>(eb), p,   \
                               c.band, c.guide);                                                \
            };                                                                                  \
            auto flat = [&](const NS::AlignParams& g, std::vector<double>& out) {               \
                out.clear();                                                                    \
                for (int x = 0; x < N; ++x)                                                     \
                    for (int y = 0; y < N; ++y) out.push_back(g.matrix.at(x, y));               \
                out.push_back(g.gap_open_a); out.push_back(g.gap_extend_a);                     \
                out.push_back(g.gap_open_b); out.push_back(g.gap_extend_b);                     \
            };                                                                                  \
            {                                                                                   \
                Al al;                                                                          \
                setup(al);                                                                      \
                NS::DpBufferT<T> buf;                                                           \
                al.compute_viterbi(buf);                                                        \
                r.score = al.score();                                                           \
                r.guide = al.guide_j_from_viterbi(buf);                                         \
                r.al = al.aligned(buf);                                                         \
                NS::AlignParams g(alpha);                                                       \
                al.hard_grad(buf, g);                                                           \
                flat(g, r.grad);                                                                \
                NS::AlignParams g2(alpha);                                                      \
                al.hard_grad_and_guide(buf, g2, r.guide2);                                      \
                flat(g2, r.grad2);                                                              \
            }                                                                                   \
            {                                                                                   \
                Al al;                                                                          \
                setup(al);                                                                      \
                al.alloc_buf();                                                                 \
                al.compute_viterbi();                                                           \
                r.score_own = al.score();                                                       \
                r.path = al.alignment();                                                        \
                r.al_own = al.aligned();                                                        \
            }                                                                                   \
        } catch (const std::exception& e) {                                                     \
            r.threw = true;                                                                     \
            r.what = e.what();                                                                  \
        }                                                                                       \
    }                                                                                           \
    void FN(const Problem& P, const Config& c, int backend, Result& r, bool canary) {            \
        const int k = c.t * 4 + c.am * 2 + c.ab;                                                \
        switch (k) {                                                                            \
            case 0: FN##_t<double, 0, 0>(P, c, backend, r, canary); break;                      \
            case 1: FN##_t<double, 0, 1>(P, c, backend, r, canary); break;                      \
            case 2: FN##_t<double, 1, 0>(P, c, backend, r, canary); break;                      \
            case 3: FN##_t<double, 1, 1>(P, c, backend, r, canary); break;                      \
            case 4: FN##_t<float, 0, 0>(P, c, backend, r, canary); break;                       \
            case 5: FN##_t<float, 0, 1>(P, c, backend, r, canary); break;                       \
            case 6: FN##_t<float, 1, 0>(P, c, backend, r, canary); break;                       \
            default: FN##_t<float, 1, 1>(P, c, backend, r, canary); break;                      \
        }                                                                                       \
    }

OLDWALK_DEFINE_RUN(run_old, oldnw)
OLDWALK_DEFINE_RUN(run_new, )

// ── Comparison ───────────────────────────────────────────────────────────────
bool same_double(double x, double y) {
    return std::bit_cast<uint64_t>(x) == std::bit_cast<uint64_t>(y) || (x != x && y != y);
}

// "" if equal; else the first differing field.  zero_sign: set when the only difference
// in a gradient is the sign of a zero.
std::string compare(const Result& o, const Result& n, bool& zero_sign) {
    zero_sign = false;
    if (o.threw != n.threw) return o.threw ? "old threw, new did not" : "new threw, old did not";
    if (o.threw) return "";
    for (auto [a, b, name] : {std::tuple{o.score, n.score, "score"},
                              std::tuple{o.score_own, n.score_own, "score (own buffer)"}})
        if (!same_double(a, b)) {
            if (a == b) { zero_sign = true; continue; }   // +0 vs -0
            return name;
        }
    if (o.guide != n.guide) return "guide_j_from_viterbi";
    if (o.guide2 != n.guide2) return "hard_grad_and_guide guide";
    if (o.al != n.al) return "aligned";
    if (o.al_own != n.al_own) return "aligned (own buffer)";
    if (o.path != n.path) return "alignment";
    for (auto [a, b, name] : {std::tuple{&o.grad, &n.grad, "hard_grad"},
                              std::tuple{&o.grad2, &n.grad2, "hard_grad_and_guide gradient"}}) {
        if (a->size() != b->size()) return std::string(name) + " size";
        for (size_t k = 0; k < a->size(); ++k)
            if (!same_double((*a)[k], (*b)[k])) {
                if ((*a)[k] == (*b)[k]) { zero_sign = true; continue; }   // +0 vs -0
                return std::string(name) + " [" + std::to_string(k) + "]";
            }
    }
    return "";
}

std::string describe(const Problem& P, const Config& c, const Result& o, const Result& n) {
    static const char* tbn[] = {"Scores", "Pointers", "Hirschberg", "HirschbergPmax"};
    std::ostringstream s;
    s.precision(17);
    s << "  " << (c.t ? "float" : "double") << " " << (c.am ? "Local" : "Global") << " "
      << (c.ab ? "GuideBanded" : "Full") << " traceback=" << tbn[c.tb]
      << " rowwise=" << c.rowwise << " band=" << c.band << " guide=";
    if (c.guide.empty()) s << "default";
    else for (size_t i = 0; i < c.guide.size(); ++i) s << (i ? "," : "") << c.guide[i];
    s << "\n  alphabet=" << P.alpha << " matrix=" << P.mat_kind << " gaps=" << P.gap_kind
      << " go_a=" << P.go_a << " ge_a=" << P.ge_a << " go_b=" << P.go_b << " ge_b=" << P.ge_b
      << "\n  A=\"" << P.A << "\"\n  B=\"" << P.B << "\"";
    if (P.mat_kind != std::string("ident") && P.alpha.size() <= 4) {
        s << "\n  matrix:";
        for (double v : P.mat) s << " " << v;
    }
    if (o.score == 0 && n.score == 0)
        s << "\n  score sign: old " << (std::signbit(o.score) ? "-0" : "+0") << ", new "
          << (std::signbit(n.score) ? "-0" : "+0");
    s << "\n  old: " << (o.threw ? "threw: " + o.what : "score " + std::to_string(o.score) +
                         " aligned " + o.al.first + " / " + o.al.second)
      << "\n  new: " << (n.threw ? "threw: " + n.what : "score " + std::to_string(n.score) +
                         " aligned " + n.al.first + " / " + n.al.second);
    return s.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::string isa;
    uint64_t seed = 20261203, first = 0;
    long long iters = 2000;
    if (const char* e = std::getenv("NWGRAD_OLDWALK_ITERS")) iters = std::atoll(e);
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    int max_print = 10;
    bool canary = false;
    std::string old_isa_arg;
    for (int k = 1; k < argc; ++k) {
        const std::string a = argv[k];
        auto val = [&]() -> std::string {
            if (k + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++k];
        };
        if (a == "--isa") isa = val();
        else if (a == "--iters") iters = std::atoll(val().c_str());
        else if (a == "--seed") seed = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--first") first = std::strtoull(val().c_str(), nullptr, 10);
        else if (a == "--threads") threads = std::max(1, std::atoi(val().c_str()));
        else if (a == "--max-print") max_print = std::atoi(val().c_str());
        else if (a == "--canary") canary = true;
        else if (a == "--old-isa") old_isa_arg = val();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (isa.empty()) { std::fprintf(stderr, "--isa is required\n"); return 2; }

    // The backend of each side.  A level this CPU (or this build) lacks: skip.
    int be_new, be_old;
    try {
        be_new = ::parse_backend(isa);
    } catch (const std::exception& e) {
        std::printf("skip: %s\n", e.what());
        return 77;
    }
    const std::string old_isa = !old_isa_arg.empty() ? old_isa_arg : (isa == "sse4") ? "sse2" : isa;
    try {
        be_old = oldnw::parse_backend(old_isa);
    } catch (const std::exception& e) {
        std::printf("skip (old library): %s\n", e.what());
        return 77;
    }
    if ((be_new >= 0 && !::level_kernels(be_new).d.viterbi) ||
        (be_old >= 0 && !oldnw::level_kernels(be_old).viterbi)) {
        std::printf("skip: no %s kernels linked\n", isa.c_str());
        return 77;
    }
    std::printf("old %s (backend %s) vs current %s (backend %s), seed %" PRIu64 ", iterations %" PRIu64
                "..%" PRIu64 ", %d threads\n",
                OLDWALK_STR(OLDWALK_REV_HEX), oldnw::backend_name(be_old).c_str(), "HEAD", ::backend_name(be_new).c_str(),
                seed, first, first + static_cast<uint64_t>(iters), threads);

    std::atomic<long long> next{0}, cases{0}, rejected{0}, diffs{0}, zero_sign{0}, old_level{0};
    std::atomic<long long> per_tb[4] = {};
    std::mutex out_mu;
    long long printed = 0;
    auto worker = [&]() {
        for (;;) {
            const long long it = next.fetch_add(1);
            if (it >= iters) return;
            const uint64_t iter = first + static_cast<uint64_t>(it);
            Rng r(mix(seed, iter));
            const Problem P = draw_problem(r);
            for (int t = 0; t < 2; ++t)
                for (int am = 0; am < 2; ++am)
                    for (int ab = 0; ab < 2; ++ab) {
                        const Config c = draw_config(r, P, t, am, ab);
                        Result o, n;
                        run_old(P, c, be_old, o, false);
                        run_new(P, c, be_new, n, canary);
                        ++cases;
                        if (o.threw && n.threw) { ++rejected; continue; }
                        ++per_tb[c.tb];
                        bool zs = false;
                        const std::string d = compare(o, n, zs);
                        if (zs) {
                            ++zero_sign;
                            if (d.empty()) {
                                std::lock_guard<std::mutex> lk(out_mu);
                                if (printed++ < max_print)
                                    std::printf("ZERO-SIGN ONLY at --seed %" PRIu64 " --first %" PRIu64 " --iters 1:\n%s\n",
                                                seed, iter, describe(P, c, o, n).c_str());
                            }
                        }
                        if (d.empty()) continue;
                        // Attribution: does the current side match the OLD SCALAR fill?  Then
                        // the old level's own fill left its scalar result: a deviation of the
                        // old library at that level, not of the current walk.
                        bool old_dev = false;
                        if (be_old != kBackendScalar) {
                            Result os;
                            run_old(P, c, kBackendScalar, os, false);
                            bool zs2 = false;
                            old_dev = compare(os, n, zs2).empty();
                        }
                        ++(old_dev ? old_level : diffs);
                        std::lock_guard<std::mutex> lk(out_mu);
                        if (printed++ < max_print)
                            std::printf("%s (%s) at --seed %" PRIu64 " --first %" PRIu64 " --iters 1:\n%s\n",
                                        old_dev ? "OLD-LEVEL DEVIATION (current = old scalar_fallback)"
                                                : "DIFFERENCE",
                                        d.c_str(), seed, iter, describe(P, c, o, n).c_str());
                    }
        }
    };
    std::vector<std::thread> pool;
    for (int k = 0; k < threads; ++k) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    std::printf("cases %lld (rejected by both %lld; compared Scores %lld, Pointers %lld, "
                "Hirschberg %lld, HirschbergPmax %lld), differences %lld, zero-sign-only %lld, "
                "old-level deviations %lld\n",
                cases.load(), rejected.load(), per_tb[0].load(), per_tb[1].load(), per_tb[2].load(),
                per_tb[3].load(), diffs.load(), zero_sign.load(), old_level.load());
    return diffs.load() ? 1 : 0;
}
