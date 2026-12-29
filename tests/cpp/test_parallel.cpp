// run_workers_guarded (parallel.hpp): the workers start each other in a tree, and none is
// started once a worker has returned.  What must hold whatever the tree does: every task of
// a shared queue is done exactly once, at most n_threads workers run, a worker's exception
// reaches the caller, and a call can be made from inside a worker.  [parallel] runs under
// TSan in CI, which is the test of the launcher's own slots.
#include "catch.hpp"

#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#include "parallel.hpp"


TEST_CASE("run_workers_guarded: every task once, at most n workers", "[parallel]") {
    for (int n : {-3, 0, 1, 2, 3, 4, 5, 6, 9, 17, 33, 64}) {
        for (int tasks : {0, 1, 7, 300, 20000}) {
            std::vector<std::atomic<int>> hit(static_cast<size_t>(tasks));
            std::atomic<int> idx{0}, ran{0};
            run_workers_guarded(n, [&] {
                ran.fetch_add(1);
                for (int i; (i = idx.fetch_add(1)) < tasks; ) {
                    volatile unsigned s = 0;
                    for (unsigned k = 0; k < 200; ++k) s = s + (k ^ static_cast<unsigned>(i));
                    hit[static_cast<size_t>(i)].fetch_add(1);
                }
            });
            int bad = 0;
            for (auto& h : hit) bad += h.load() != 1;
            INFO("n " << n << " tasks " << tasks);
            REQUIRE(bad == 0);
            REQUIRE(ran.load() >= 1);
            REQUIRE(ran.load() <= (n < 1 ? 1 : n));
        }
    }
}

TEST_CASE("run_workers_guarded: enough work brings every worker up", "[parallel]") {
    // Each worker holds on until all n have arrived (or a generous deadline passes), so the
    // early stop cannot cut the tree short: all n must start.
    for (int n : {2, 5, 6, 21, 40}) {
        std::atomic<int> ran{0};
        run_workers_guarded(n, [&] {
            ran.fetch_add(1);
            for (long spin = 0; ran.load() < n && spin < 2000000000L; ++spin) std::this_thread::yield();
        });
        INFO("n " << n);
        REQUIRE(ran.load() == n);
    }
}

TEST_CASE("run_workers_guarded: a worker's exception reaches the caller", "[parallel]") {
    for (int n : {1, 2, 5, 23}) {
        std::atomic<int> ran{0};
        REQUIRE_THROWS_AS(run_workers_guarded(n, [&] { ran.fetch_add(1); throw std::domain_error("x"); }),
                          std::domain_error);
        REQUIRE(ran.load() >= 1);
        // and the launcher is usable again afterwards
        std::atomic<int> again{0};
        run_workers_guarded(n, [&] { again.fetch_add(1); });
        REQUIRE(again.load() >= 1);
    }
}

TEST_CASE("run_workers_guarded: nested calls, and the concurrent-workers count", "[parallel]") {
    REQUIRE(nw_concurrent_workers == 1);
    std::atomic<int> inner{0}, wrong{0};
    run_workers_guarded(6, [&] {
        if (nw_concurrent_workers != 6) wrong.fetch_add(1);
        run_workers_guarded(3, [&] {
            if (nw_concurrent_workers != 3) wrong.fetch_add(1);
            inner.fetch_add(1);
        });
        if (nw_concurrent_workers != 6) wrong.fetch_add(1);
    });
    REQUIRE(wrong.load() == 0);
    REQUIRE(inner.load() >= 1);
    REQUIRE(nw_concurrent_workers == 1);
}
