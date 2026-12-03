# Release validation

## 0.8 release validation

Checked on 2026-12-02 against candidate
`562706f4fb6c9ad79fccff42a0ba240115450ecd` (`main`, the merge of #62). The
release branch (#66) changes no code on top of it: the version (0.7.0 to 0.8.0),
`CHANGELOG.md`, documentation, two docstrings and a pinned `cibuildwheel==4.3.5`
in the Wheels workflow. The checks below therefore ran against `562706f`, and
the installed packages report version 0.7.0. The final release commit got only
the install and smoke test listed under "Release commit".

CI on `562706f` passed: the CI workflow (16/16 jobs) and the Wheels workflow,
whose `main` runs only build the wheels. The tested wheels come from the Wheels
run of #62 (run 46695434113, all wheel and wheel-test jobs green). Its source
(`src/`, `tests/`, `CMakeLists.txt`, `pyproject.toml`) is identical to
`562706f`; only CI files and `AGENTS.md` differ. Every wheel was installed
non-editably into a fresh virtual environment and imported from
`site-packages`; the Python suite ran from a `git archive` copy of the candidate.
The extension in every wheel reports `gcc 14.2.1 20250110 (Red Hat 14.2.1-11)`.

Hosts: skynet (KVM guest, AMD Opteron 6380, Arch Linux), wloczykij (AMD Opteron
6380, Gentoo), cudak (Intel Xeon X5690, Gentoo; no AVX), nighthaven (Intel Core
i5-12500, Gentoo), spot (Apple M1, Fedora Asahi Remix 44, kernel
7.2.12 aarch64) and four GitHub-hosted `ubuntu-latest` runners with AVX-512.
solace (AVX-512) was not available. Fleet C++ builds used Gentoo GCC 16.2.1 and
Clang 22.1.8, CMake 4.3.4 and Ninja 1.13.2, in `Release` with
`-DNWGRAD_BUILD_BENCHMARKS=OFF`.

### Python suite against the installed wheels

| Host, wheel | Kernel (`NWGRAD_FORCE_KERNEL`) | Result |
|---|---|---|
| nighthaven, cp314 manylinux x86-64 (auto: avx2) | default | 7,449 passed, 47 skipped |
| | `avx2`, `sse4`, `sse2` | 7,448 passed, 48 skipped (each) |
| | `scalar_fallback` | 7,437 passed, 59 skipped |
| skynet, cp314 manylinux x86-64 (auto: sse4) | default, `sse2`, `sse4` | 6,943 passed, 45 skipped (each) |
| | `scalar_fallback` | 6,932 passed, 56 skipped |
| skynet, cp310 manylinux x86-64 | default | 6,943 passed, 45 skipped |
| | `simd` (every level) | 13,886 passed, 90 skipped |
| wloczykij, cp313 manylinux x86-64 (auto: sse4) | default, `sse2`, `sse4` | 6,943 passed, 45 skipped (each) |
| | `scalar_fallback` | 6,932 passed, 56 skipped |
| | `simd` | 13,886 passed, 90 skipped |
| spot (Fedora), cp314 manylinux aarch64 (auto: neon) | default, `neon`, `simd` | 6,433 passed, 47 skipped (each) |
| | `scalar_fallback` | 6,422 passed, 58 skipped |
| GitHub runners, AVX-512, non-editable install of the candidate, CPython 3.12.16 | `avx512` | 7,949 passed, 55 skipped (two runs) |

The 45 skips on skynet are: 27 integer-type grid cases with non-integral
parameters, 7 + 6 checks whose optimal alignment is not unique, 2 linear-gap
Hirschberg coordinate cases, 2 sdist-content checks (`build` was not installed
in the test environment; the sdist was checked separately below) and 1 tuning
check that applies only to AVX2/AVX-512. Pass counts differ between hosts
because tests are parametrized over the levels the CPU offers.

Command, per kernel, from the unpacked candidate:

```bash
python -m pytest tests/Python -q -p no:cacheprovider
NWGRAD_FORCE_KERNEL=<kernel> python -m pytest tests/Python -q -p no:cacheprovider
```

### C++ suite and extended score fuzz

`[score]` runs every backend the CPU offers in each run, whatever `NWGRAD_ISA`
says, so the assertion count does not change with it. It still ran once per
level, as the 0.6 procedure did.

| Host, build | Check | Result |
|---|---|---|
| cudak, GCC 16.2.1 | `ctest -j4` (incl. header-only consumer) | 17/17 passed |
| | `[score]` at `NWGRAD_SCORE_FUZZ=20000`, `NWGRAD_ISA=scalar_fallback`, `sse2`, `sse4` | 3,185,132 assertions in 8 test cases, each passed |
| wloczykij, Clang 22.1.8 | `ctest -j4` | 17/17 passed |
| | `[score]`, `scalar_fallback`, `sse2`, `sse4` | 3,185,021 assertions, each passed |
| nighthaven, cudak's GCC 16.2.1 binary | full `nwgrad_tests` (auto: avx2) | 6,234,271 assertions in 227 test cases passed |
| | `[simd]`, `[traceback]`, `[tracks]` at `avx2` | 310,938 / 3,418,428 / 176,505 assertions passed |
| | `[score]`, `avx2`, `sse4` | 4,150,071 assertions, each passed |
| GitHub runners, GCC 15.2.0 (2 runs) | `ctest -j` (17 tests, incl. `*_avx512`) | 17/17 passed |
| | `[score]`, `avx512`, fused and `NWGRAD_SCORE_VARIANT=twopass` | 7,034,809 assertions, each passed |
| GitHub runners, Clang 21.1.8 (2 runs) | `ctest -j` | 17/17 passed |
| | `[score]`, `avx512`, fused and `twopass` | 6,074,698 assertions, each passed |
| spot (Fedora), cross-built aarch64 binary | `nwgrad_tests` (neon) | 4,480,555 assertions in 227 test cases passed |
| | `nwgrad_header_tests` | 2,623 assertions in 5 test cases passed |
| | `[simd]`, `[traceback]`, `[tracks]` at `neon` | 300,682 / 1,709,259 / 176,505 assertions passed |
| | `[score]`, `neon`, `scalar_fallback` | 2,700,007 assertions, each passed |

```bash
ctest --test-dir build --output-on-failure -j4
NWGRAD_SCORE_FUZZ=20000 NWGRAD_ISA=<level> ./build/nwgrad_tests "[score]"
```

The four AVX-512 runners were two AMD EPYC 9V45, one AMD EPYC 9V74 and one
Intel Xeon 6975P-C. Each job's log shows `avx512f`, `avx512cd`, `avx512bw`,
`avx512dq`, `avx512vl`, `avx512ifma`, `avx512vbmi`, `avx512vbmi2`,
`avx512vnni`, `avx512bitalg` and `avx512vpopcntdq` in `/proc/cpuinfo`, and the
job fails if F/BW/DQ/VL are missing. The installed extension there reported
`avx512 gcc 15.2.0`. The jobs ran from a throwaway draft PR (#65, closed) whose
branch, `ci/avx512-fuzz-080`, replaced the two workflows with one that builds
and runs only these checks.

The aarch64 test binaries were cross-built on cudak with the wheel's own
compiler (gcc-toolset-14 14.2.1-11, rebuilt as an x86-64 to aarch64 cross)
against a sysroot taken from the `manylinux_2_28_aarch64` image, then copied
to spot. Nothing was compiled on spot.

### Sanitizers

On cudak with Clang 22.1.8, a `Release` build with `-DNWGRAD_SANITIZE=ON`
(ASan+UBSan, `-fno-sanitize-recover=all`) was compiled through the build queue
and run outside it, with `UBSAN_OPTIONS=print_stacktrace=1` and
`ASAN_OPTIONS=detect_stack_use_after_return=1` as in CI:

| Check | Result |
|---|---|
| `ctest -j4`, including the header-only consumer | 17/17 passed |
| `[score]` at `NWGRAD_SCORE_FUZZ=2000` | 327,413 assertions in 8 test cases passed |

CI's sanitizer jobs cover the GCC and Clang `Debug` builds. A GCC 16 `Release`
sanitizer build on wloczykij was stopped unfinished after 95 minutes, so it gave
no result.

The GCC run was then completed on cudak for the release commit `2834185`: GCC
16.2.1, `Release`, `-DNWGRAD_SANITIZE=ON` (ASan+UBSan,
`-fno-sanitize-recover=all`, `_GLIBCXX_ASSERTIONS`, `_GLIBCXX_SANITIZE_VECTOR`),
4 compile jobs through the build queue (3 h 13 min), tests run outside it with
the same `ASAN_OPTIONS` and `UBSAN_OPTIONS`. No sanitizer reported anything:

| Check | Result |
|---|---|
| `ctest -j4`, including the header-only consumer | 17/17 passed (241 s) |
| `nwgrad_tests`, all cases, default level (sse4) | 5,353,732 assertions in 227 test cases passed |
| `nwgrad_header_tests` | 2,910 assertions in 5 test cases passed |
| `[score]` at `NWGRAD_SCORE_FUZZ=2000`, `NWGRAD_ISA` = sse4, sse2, scalar_fallback | 326,735 assertions in 8 test cases passed at each level |
| `[score]` at `NWGRAD_SCORE_FUZZ=20000`, the same three levels | 3,185,132 assertions in 8 test cases passed at each level |

cudak is a Westmere without AVX, so ctest's avx2, avx512 and neon variants
fall back to sse4 there.

### Consumers

| Consumer | Environment | Result |
|---|---|---|
| DiscrimAlign `main` (BioGeMT, `59d25c2`) fast tests, cp314 wheel on skynet, Python 3.14.8, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1 | its `pyproject` filters (nwgrad deprecations are errors) | 1,152 passed, 31 deselected, 1 expected failure |
| | the same with `-W error::DeprecationWarning` | 1,152 passed, 31 deselected, 1 expected failure |
| PosimiR `nwgrad` branch (`michalsta/PosimiR`, `8c94f7b`), cp312 wheel on skynet, Python 3.12.14, numpy 1.26.4, numba 0.68.1, scikit-learn 1.9.1 | `pytest tests -q` | 100 passed |

DiscrimAlign's command was
`pytest tests -q -m 'not slow' --ignore=tests/test_mirbench.py`. Its 20
warnings are scikit-learn `FutureWarning`s, none from nwgrad. `59d25c2`
contains the port to the pair constructor (PR #18). Neither consumer calls
the API removed in 0.8 (`add_many`, `align_full`, `realign_banded`,
`compute_grad` on a pair, `drop_dp`, `dp_valid`); only DiscrimAlign's
untracked local `dist/` directory mentions `add_many`. Both checkouts were
exported with `git archive`, not modified.

### sdist

`python -m build --sdist` on the candidate gave `nwgrad-0.7.0.tar.gz`,
byte-identical (SHA-256 `72cf13a8…`) to the sdist artifact of the #62 Wheels
run. It contains 79 entries: `CMakeLists.txt`, `LICENSE`, `PKG-INFO`,
`pyproject.toml`, `README.md` and the `src/` tree, which matches `git ls-tree`
of `src/` file for file. Built and installed from that sdist on cudak (host
GCC 16.2.1, Python 3.14.10; the extension reports `sse4 gcc 16.2.1`), the
Python suite gave:

| Kernel | Result |
|---|---|
| default (sse4), `sse4` | 6,943 passed, 45 skipped (each) |
| `scalar_fallback` | 6,932 passed, 56 skipped |

### Release commit

The release PR, #66, was still open at head
`7cdef50c470c8d3f3480ecb0267a7ec4999fb0a3` (`562706f` plus the changes listed at
the top). Its Wheels run (46895988332) passed: every wheel and the sdist
built, and the four wheel-test jobs (manylinux x86-64, aarch64, macOS arm64,
Windows) passed. Its cp314 manylinux x86-64 wheel, installed non-editably on
skynet, reports `0.8.0` and `sse4 gcc 14.2.1`, and the Python suite from a `git archive` of
`7cdef50` gave 6,943 passed, 45 skipped. Its wheel tags are the same as the
candidate's (cp310 to cp315, cp314t, cp315t). Its sdist has the same 79 entries
as the candidate's; only `PKG-INFO`, `pyproject.toml`, `README.md`,
`src/nwgrad/__init__.py` and `src/nwgrad/_tuning.py` differ. If #66 merges
with a different head, or `main` moves first, repeat this smoke test on the
merge commit.

### Not run

- The old-walker comparison on AVX-512. Its 0.6 harness was a one-off under
  spot's macOS home directory and is not in the repository, so there was
  nothing to run. The extended score fuzz checks scores, not the walk.
- AVX-512 on solace: not available. The GitHub runners replaced it (above);
  they are server AMD EPYC and Intel Xeon 6 parts, not solace's Tiger Lake.
- macOS arm64 wheel: spot was booted into Fedora during the checks above. It
  was tested later on macOS; see "macOS arm64 wheel on spot".
- musllinux and Windows wheels: tested only in CI (musllinux by cibuildwheel
  inside its build container, Windows by the wheel-test job).

### Remaining 0.8 release checks

From the 0.7 list, the Wheels workflow ran on the candidate's source (its
`main` runs build only; the PR runs build and test), the extended score fuzz ran
on AVX-512 and the NEON checks ran on spot. The old-walker comparison on
AVX-512 remains unrun (see "Not run").

### macOS arm64 wheel on spot

Checked on 2026-12-03 on spot (Apple M1, macOS, Darwin 25.6.0) with Homebrew
CPython 3.14.10. The 0.8.0 wheel is
`nwgrad-0.8.0-cp314-cp314-macosx_11_0_arm64.whl` from the Wheels run of #66
(run 46895988332, head `7cdef50`, whose tree equals the release commit
`2834185`). The 0.7.0 wheel came from PyPI. Both wheels report `neon` and
`gcc 16.2.0` and offer the levels `scalar_fallback` and `neon`. Nothing was
compiled on spot.

Python suite, with the wheel installed non-editably into a fresh virtual
environment and the suite run from a `git archive` of `2834185`:

| `NWGRAD_FORCE_KERNEL` | Result |
|---|---|
| default (auto: neon), `neon`, `simd` | 6,429 passed, 51 skipped (each) |
| `scalar_fallback` | 6,418 passed, 62 skipped |

The difference from spot under Fedora (6,433 passed, 47 skipped) is 4 tests in
`test_batch_threading.py`, which skip on macOS because they rely on Linux's
`RLIMIT_NPROC` counting threads.

Timing, 0.8.0 against 0.7.0. Both wheels were installed into two virtual
environments of the same Python and NumPy 2.5.5. The harness
(`ab080.py`, in the validation scripts, not in the repository) uses only API
present in both versions: batches built with their pairs and timed with
`score_and_grad()`, and the pairless batch's `align()`, all with default
settings (traceback `auto`, fill `interpair`). Every measurement is a fresh
process taking the best of 5 calls after a warm-up. Within a round each cell
ran both versions back to back, with the order alternating between rounds.
The table gives the median of 7 rounds in microseconds per pair. DNA pairs are
miRNA-like sequences of 18 to 25 bases against 50 bases (20,000 pairs, 5,000 for
soft); "prot" pairs are related protein sequences under BLOSUM62 with gaps
11/1. Load before the run was 2.0, from the desktop session. An XProtect scan
started near the end of the run. The spread of each cell across rounds was 2.6%
or less, except the 4-thread protein cell (9.3% for 0.7.0, 5.5% for 0.8.0).

| Cell | 0.7.0 | 0.8.0 | 0.8 / 0.7 |
|---|---:|---:|---:|
| dna f32 hard global affine | 1.022 | 1.023 | 1.001 |
| dna f32 hard local affine | 1.080 | 0.962 | 0.891 |
| dna f32 hard global linear | 1.032 | 1.031 | 0.999 |
| dna f32 hard local linear | 1.002 | 0.914 | 0.912 |
| dna f64 hard global affine | 1.676 | 1.591 | 0.949 |
| dna f64 hard local affine | 1.993 | 1.736 | 0.871 |
| dna f32 score only, local affine | 0.687 | 0.628 | 0.915 |
| dna f64 soft global affine | 5.701 | 3.827 | 0.671 |
| dna f64 soft local affine | 6.137 | 3.839 | 0.626 |
| dna f32 `align()` hard local affine | 1.093 | 0.985 | 0.901 |
| dna f32 `align()` score only, local affine | 0.760 | 0.712 | 0.938 |
| dna f32 hard local affine, 4 threads | 0.309 | 0.278 | 0.899 |
| dna f64 soft local affine, 4 threads | 1.631 | 1.012 | 0.621 |
| prot 300 f32 hard global | 225.6 | 62.8 | 0.278 |
| prot 300 f32 hard local | 239.0 | 73.9 | 0.309 |
| prot 300 f64 hard global | 280.3 | 121.0 | 0.432 |
| prot 300 f32 score only, global | 100.7 | 70.6 | 0.701 |
| prot 1000 f32 hard global | 1,812 | 844 | 0.466 |
| prot 1000 f32 score only, local | 845 | 600 | 0.709 |
| prot 300 f32 hard global, 4 threads | 59.5 | 21.1 | 0.355 |

No cell is slower in 0.8.0. The two cells that did not get faster (f32 hard
global DNA, affine and linear) are equal within 0.1%.

### Timing on nighthaven (x86-64-v3)

Checked on 2026-12-03 on nighthaven (Intel Core i5-12500, AVX2, 6 cores / 12
threads, Gentoo) with the system CPython 3.14.10 and NumPy 2.5.5. The 0.8.0
wheel is `nwgrad-0.8.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`
from the Wheels run of #66 (run 46895988332, head `7cdef50`, tree equal to
`2834185`); the 0.7.0 wheel came from PyPI. Both report `avx2` and
`gcc 14.2.1 20250110 (Red Hat 14.2.1-11)`. Nothing was compiled on nighthaven.
The host was idle (load 0.0, no Portage job); the harness waited before every
cell until other processes used less than half a core, and never had to.

Wheel and install size (cp314 manylinux x86-64):

| | Wheel | Installed `nwgrad/` | `nwgrad_ext` .so |
|---|---:|---:|---:|
| 0.7.0 | 3.0 MB | 8.4 MB | 7.4 MB |
| 0.8.0 | 27.2 MB | 70.9 MB | 69.2 MB |

The harness (`ab_rel080.py`, in the validation scripts, not in the repository)
builds a batch with its pairs in the constructor and times `score_and_grad()`,
the only API both versions share, with every setting at its default
(traceback `auto`, fill `interpair`, so 0.8's new defaults are in). Each cell
runs in a fresh process: one warm-up call, then calls until at least 5 and 1 s,
and the process reports the median call. Cells alternate the versions, the
order reversed every round; the table gives the median of 5 rounds and
`0.8 / 0.7` (below 1 is faster). The spread across rounds was under 3% at one
thread and up to about 8% at 12. Workloads: miRNA x target site, 100,000 pairs
from Manakov (`manakov_fit_rc.tsv`), 4-letter matrix, gaps 1/0.5; DNA L100,
20,000 random 100-base sequences against a mutated copy; protein L180-220, 4,000
random human proteome pairs, BLOSUM62 11/1; long pairs, real proteins
concatenated to exactly 2000 or 5000 residues against a 30%-mutated copy,
2 (L2000) or 1 (L5000) pairs per thread. Semi-global and glocal are new in 0.8
(0.7.0 rejects the modes), so they have no 0.7 cell.

| workload | class | mode | gaps | grad | t1 0.7 ms | t1 0.8 ms | t1 0.8/0.7 | t12 0.7 ms | t12 0.8 ms | t12 0.8/0.7 |
|---|---|---|---|---|--:|--:|--:|--:|--:|--:|
| miRNA x site (100k) | SeqPairBatch (f32) | local | affine | none | 36.90 | 34.67 | 0.94 | 7.90 | 7.35 | 0.93 |
| miRNA x site (100k) | SeqPairBatch (f32) | local | affine | hard | 67.41 | 65.31 | 0.97 | 14.17 | 12.66 | 0.89 |
| miRNA x site (100k) | SeqPairBatch (f32) | local | affine | soft | 342.03 | 161.89 | 0.47 | 70.61 | 33.74 | 0.48 |
| miRNA x site (100k) | SeqPairBatch (f32) | global | linear | hard | 75.17 | 69.55 | 0.93 | 12.58 | 12.04 | 0.96 |
| miRNA x site (100k) | SeqPairBatchDouble | local | affine | none | 71.65 | 64.45 | 0.90 | 15.60 | 14.69 | 0.94 |
| miRNA x site (100k) | SeqPairBatchDouble | local | affine | hard | 119.10 | 106.49 | 0.89 | 27.01 | 23.19 | 0.86 |
| miRNA x site (100k) | SeqPairBatchDouble | local | affine | soft | 395.88 | 239.50 | 0.60 | 85.84 | 52.80 | 0.62 |
| miRNA x site (100k) | SeqPairBatchDouble | global | linear | hard | 97.67 | 86.89 | 0.89 | 18.41 | 17.07 | 0.93 |
| DNA L100 (20k) | SeqPairBatch (f32) | global | affine | none | 50.78 | 45.96 | 0.91 | 11.14 | 9.88 | 0.89 |
| DNA L100 (20k) | SeqPairBatch (f32) | global | affine | hard | 79.79 | 76.74 | 0.96 | 20.29 | 17.76 | 0.88 |
| DNA L100 (20k) | SeqPairBatch (f32) | global | affine | soft | 1297.53 | 296.01 | 0.23 | 224.86 | 69.54 | 0.31 |
| DNA L100 (20k) | SeqPairBatchDouble | global | affine | none | 96.84 | 92.22 | 0.95 | 21.50 | 19.63 | 0.91 |
| DNA L100 (20k) | SeqPairBatchDouble | global | affine | hard | 141.95 | 136.39 | 0.96 | 35.95 | 32.91 | 0.92 |
| DNA L100 (20k) | SeqPairBatchDouble | global | affine | soft | 1201.86 | 483.62 | 0.40 | 210.02 | 110.83 | 0.53 |
| DNA L100 (20k) | SeqPairBatch (f32) | global | linear | hard | 53.53 | 50.72 | 0.95 | 10.87 | 9.78 | 0.90 |
| DNA L100 (20k) | SeqPairBatch (f32) | local | affine | hard | 100.08 | 92.11 | 0.92 | 25.81 | 21.24 | 0.82 |
| protein L180-220 (4k) | SeqPairBatch (f32) | local | affine | none | 62.17 | 44.32 | 0.71 | 9.00 | 7.47 | 0.83 |
| protein L180-220 (4k) | SeqPairBatch (f32) | local | affine | hard | 242.06 | 94.28 | 0.39 | 43.31 | 26.07 | 0.60 |
| protein L180-220 (4k) | SeqPairBatch (f32) | local | affine | soft | 890.01 | 337.85 | 0.38 | 169.15 | 98.26 | 0.58 |
| protein L180-220 (4k) | SeqPairBatch (f32) | global | affine | hard | 338.92 | 97.28 | 0.29 | 55.66 | 29.31 | 0.53 |
| protein L180-220 (4k) | SeqPairBatchDouble | local | affine | none | 91.07 | 66.90 | 0.73 | 13.12 | 12.42 | 0.95 |
| protein L180-220 (4k) | SeqPairBatchDouble | local | affine | hard | 311.04 | 156.63 | 0.50 | 55.03 | 39.84 | 0.72 |
| protein L180-220 (4k) | SeqPairBatchDouble | local | affine | soft | 963.52 | 478.64 | 0.50 | 183.32 | 127.06 | 0.69 |
| protein L180-220 (4k) | SeqPairBatchDouble | global | affine | hard | 280.61 | 161.82 | 0.58 | 47.60 | 35.88 | 0.75 |
| protein L180-220 (4k) | SeqPairBatch (f32) | global | linear | hard | 217.77 | 67.80 | 0.31 | 23.49 | 11.20 | 0.48 |
| protein L2000 (2/thread) | SeqPairBatch (f32) | global | affine | hard | 10.20 | 3.61 | 0.35 | 20.97 | 8.87 | 0.42 |
| protein L2000 (2/thread) | SeqPairBatch (f32) | local | affine | hard | 19.17 | 3.42 | 0.18 | 39.47 | 8.54 | 0.22 |
| protein L2000 (2/thread) | SeqPairBatch (f32) | global | affine | soft | 154.46 | 30.72 | 0.20 | 738.75 | 74.82 | 0.10 |
| protein L5000 (1/thread) | SeqPairBatch (f32) | global | affine | hard | 26.38 | 10.43 | 0.40 | 50.29 | 24.82 | 0.49 |
| protein L2000 (2/thread) | SeqPairBatchDouble | global | affine | hard | 26.57 | 5.37 | 0.20 | 40.96 | 13.60 | 0.33 |
| protein L2000 (2/thread) | SeqPairBatchDouble | local | affine | hard | 20.74 | 5.14 | 0.25 | 53.96 | 13.07 | 0.24 |
| protein L2000 (2/thread) | SeqPairBatchDouble | global | affine | soft | 172.13 | 48.02 | 0.28 | 802.79 | 163.70 | 0.20 |
| protein L5000 (1/thread) | SeqPairBatchDouble | global | affine | hard | 89.88 | 15.29 | 0.17 | 120.26 | 36.45 | 0.30 |
| protein L2000 (2/thread) | SeqPairBatch (f32) | global | affine | none | 6.41 | 3.37 | 0.53 | 9.75 | 16.37 | **1.68** |
| protein L5000 (1/thread) | SeqPairBatch (f32) | local | affine | hard | 57.38 | 9.63 | 0.17 | 107.48 | 24.26 | 0.23 |

Geometric mean of `0.8 / 0.7` over the 35 cells: 0.49 at 1 thread, 0.57 at 12.
Three of 0.8's changed defaults account for the largest ratios by design:
`traceback="auto"` now runs Grid or Pointers on long pairs (exact optimum;
float32 scores may come out slightly higher, ties may take another path), the
float32 classes run the soft pass in float32, and the double soft pass flushes
subnormals to zero. Setting 0.8 back to 0.7's choices shows how much is the
default and how much the kernels (same harness, 5 rounds, 0.8 so configured
against 0.7.0 at its defaults):

| Cell (0.8 setting) | t1 0.8 / 0.7 | t12 0.8 / 0.7 | 0.8 default, t1 |
|---|--:|--:|--:|
| miRNA f32 soft (`soft_precision="double"`) | 0.69 | 0.70 | 0.47 |
| DNA L100 f32 soft (`soft_precision="double"`) | 0.38 | 0.51 | 0.23 |
| protein L200 f32 soft (`soft_precision="double"`) | 0.55 | 0.75 | 0.38 |
| L2000 f32 soft (`soft_precision="double"`) | 0.33 | 0.21 | 0.20 |
| miRNA f64 soft (`NWGRAD_SOFT_DOUBLE_FTZ=0`) | 0.57 | 0.62 | 0.60 |
| DNA L100 f64 soft (`NWGRAD_SOFT_DOUBLE_FTZ=0`) | 0.40 | 0.54 | 0.40 |
| protein L200 f64 soft (`NWGRAD_SOFT_DOUBLE_FTZ=0`) | 0.50 | 0.70 | 0.50 |
| L2000 f64 soft (`NWGRAD_SOFT_DOUBLE_FTZ=0`) | 0.58 | 0.26 | 0.28 |
| L2000 f32 global hard (`traceback="hirschberg_pmax"`) | 0.66 | 0.73 | 0.35 |
| L5000 f64 global hard (`traceback="hirschberg"`) | 0.51 | 0.74 | 0.17 |

Flush-to-zero changes nothing on short pairs (no subnormals there) and halves
the L2000 double soft time. The float32 soft pass gains 1.4-1.7x (1 thread) over 0.8's
own double pass. Both old tracebacks are themselves faster in 0.8.

**Regression: few long pairs, score only, several threads.** The one cell
slower in 0.8 is L2000 float32 global affine `grad_mode="none"` at 12 threads
(24 pairs): 9.75 ms against 16.37 ms, 1.68x. Confirmed with 7 rounds:

| Cell (score only, affine, L2000) | 0.7.0 ms | 0.8.0 ms | 0.8 / 0.7 |
|---|--:|--:|--:|
| f32 global, 12 threads, 24 pairs | 9.75 | 15.77 | **1.62** |
| f64 global, 12 threads, 24 pairs | 13.27 | 14.59 | **1.10** |
| f32 local, 12 threads, 24 pairs | 8.24 | 14.04 | **1.70** |
| f32 global, 4 threads, 8 pairs | 6.97 | 13.40 | **1.92** |
| f32 global, 12 threads, 24 pairs, `fill="striped"` | 9.70 | 6.64 | 0.68 |
| f32 global, 12 threads, 96 pairs | 38.49 | 27.57 | 0.72 |
| f32 local, 12 threads, 96 pairs | 35.91 | 27.12 | 0.76 |

At 1 and 2 threads 0.8 is faster (0.53 at 1 thread); from 4 threads with 2
pairs per thread a call takes as long as one thread scoring every pair
(8 pairs x 1.67 ms = 13.4 ms at 4 threads), and `perf stat` shows about 3 cores
busy at 12 threads against 12 with `fill="striped"`. Cause: `score_only_()`
(`batch_engine.hpp`) still puts the pairs into the inter-pair plan's groups of
`W` lanes (8 for float32, 4 for float64 on AVX2), one task per group. Since
`c521306` ("Score-only: gate the inter-pair gather kernel by cells") the cell
cap `inter_score_ok()` is checked when a group runs, not when it is planned:
a group of long pairs fails it in `run16` and its pairs run one after another
on their own fills inside that single task. With fewer than `W` x threads
pairs, most threads have no task. With enough pairs (96 at 12 threads) 0.8 is
faster again, and so is `fill="striped"`, which sends each pair to its own
task. Applying the same cap in the planner (or splitting a refused group back
into per-pair tasks) would fix it. Hard and soft gradients on the same pairs
are not affected (0.10-0.49).

The repository's `tools/bench_ab.py` (miRNA x target, 100,000 pairs, local
affine double, best of 5 rounds, with a 0.7-against-0.7 control) agrees on the
training-loop path:

| Section | t1 0.8 / 0.7 | t12 0.8 / 0.7 | control |
|---|--:|--:|--:|
| construct (100k pairs) | 1.03 | 1.05 | 0.98-1.01 |
| iter_hard | 0.90 | 0.87 | 1.00 |
| iter_banded | 0.89 | 0.92 | 0.99-1.00 |
| iter_soft | 0.88 | 0.84 | 1.00 |
| stream (`align()`) | 0.94 | 0.93 | 1.00 |
| seqpair (per `SeqPairDouble`) | 0.82 | - | 1.01 |

Batch construction is 3-5% slower (24.4 to 25.1 ms at 1 thread, 18.8 to 19.7
ms at 12, for 100,000 pairs; 11 rounds, control 1.00-1.01). It is a one-off
cost per batch, under 1 ms here, and was not traced to a commit; the 0.8
constructor builds the engine with its pairs and one params (`7f45155`), which
is the likely place.

### AVX-512 on solace

Checked on 2026-12-03 on solace (Intel Core i7-11850H, Tiger Lake, 8 cores / 16
threads, full AVX-512), under WSL2 (Ubuntu 26.04, kernel 6.6.75, 16 vCPUs) with
its CPython 3.14.4. This covers the AVX-512 hardware that the GitHub runners
above stood in for. The 0.8.0 wheel is
`nwgrad-0.8.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` from
the Wheels run of #66 (run 46895988332, head `7cdef50`, tree equal to
`2834185`; SHA-256 `da8207eb…`). The 0.7.0 wheel came from PyPI. Both report
`avx512` and `gcc 14.2.1 20250110 (Red Hat 14.2.1-11)` and offer
`scalar_fallback`, `sse2`, `sse4`, `avx2` and `avx512`. Nothing was compiled on
solace.

Python suite, with the wheel installed non-editably into a fresh virtual
environment and the suite run from a `git archive` of `2834185`:

| `NWGRAD_FORCE_KERNEL` | Result |
|---|---|
| default (auto: avx512) | 7,954 passed, 50 skipped |
| `avx2`, `sse4` | 7,953 passed, 51 skipped (each) |
| `scalar_fallback` | 7,942 passed, 62 skipped |

C++ suite: `nwgrad_tests` and `nwgrad_header_tests` of `2834185` were built in
`Release` with GCC 15.2.0 (Ubuntu 15.2.0-16ubuntu1) and the release-wheel flags
(`-fcf-protection=none -D_FORTIFY_SOURCE=0 -fno-stack-protector
-fno-stack-clash-protection -mtls-dialect=gnu`). The build ran on wloczykij,
inside a container of solace's own Ubuntu 26.04 toolchain, and only the
binaries were copied to solace (SHA-256 checked there).

| Check | Result |
|---|---|
| `nwgrad_tests` (auto: avx512) | 7,129,007 assertions in 227 test cases passed |
| `nwgrad_header_tests` | 3,484 assertions in 5 test cases passed |
| `[simd]`, `[traceback]`, `[tracks]` at `NWGRAD_ISA=avx512` | 316,066 / 4,273,012 / 176,505 assertions passed |
| `[score]` at `NWGRAD_SCORE_FUZZ=20000`, `avx512`, fused and `NWGRAD_SCORE_VARIANT=twopass` | 6,074,809 assertions in 8 test cases, each passed |

Timing, 0.8.0 against 0.7.0. The two wheels went into two virtual
environments of the same Python with NumPy 2.5.5. The harness is the
repository's two-build A/B scripts from `2834185` (`tools/bench_ab.py`,
`bench_fill_ab.py`, `bench_score_ab.py`, `bench_paths.py`). Every measurement
runs in a fresh process, with the versions alternating and an A/A control (0.7.0
against itself) in each cell. The copies were patched only to log every round
(the scripts print best-of), so the table gives medians. They were also patched
to tell the control's interpreter apart, and to let `bench_paths.py` load under
0.7.0, which has no integer batch classes. So there are no integer-type cells,
and modes are global and local only, since semi-global and glocal are new in
0.8.

Each configuration ran at the default ISA (avx512) and with `NWGRAD_ISA=avx2`
(the x86-64-v3 path on this chip), at 1 and 6 threads, with 5 rounds. Cells
that came out more than 3% slower, and both avx2 benches that overlapped a
Windows updater (below), were rerun with 11 rounds. Those cells are marked `*`
and show the rerun.

Windows load was checked before and after every bench (whole-machine CPU
counter plus per-process CPU deltas). A game (World of Warcraft, about 1.4
cores) ran at the start; it and its launchers were pinned to logical CPUs 14-15
for the run, and multithreaded cells used 6 threads. The WSL VM itself was not
pinned. Whole-machine CPU stayed at 2-19%, except from about 01:34 to 01:36,
when the launcher's updater (`Agent`) used about 8 cores. That window covers the
end of the first avx2 `bench_fill_ab.py` and the start of the first avx2
`bench_score_ab.py`, so both were rerun. All reruns saw 0-11%.

Medians: `0.8 / 0.7` (below 1 is faster) and the control's ratio.

| Bench | Cell | Thr | avx512 | control | avx2 | control |
|---|---|--:|--:|--:|--:|--:|
| bench_ab | construct (100k miRNA pairs) | 1 | **1.14*** | 1.04 | **1.08*** | 0.98 |
| | iter_hard | 1 | 0.96 | 0.98 | 0.90 | 0.98 |
| | iter_banded | 1 | 0.91 | 0.99 | 0.91 | 1.05 |
| | iter_soft | 1 | 0.86 | 0.98 | 0.88 | 1.02 |
| | stream (`align()`) | 1 | 0.95 | 1.01 | 0.92 | 1.00 |
| | seqpair | 1 | 0.78 | 0.97 | 0.79 | 1.05 |
| | construct | 6 | 1.01* | 0.97 | 1.02* | 1.00 |
| | iter_hard | 6 | 0.96 | 1.00 | 0.91 | 1.01 |
| | iter_banded | 6 | 0.93 | 0.99 | 0.96 | 1.02 |
| | iter_soft | 6 | 0.83 | 0.97 | 0.80 | 0.94 |
| | stream | 6 | 1.01 | 1.02 | 0.98 | 1.00 |
| bench_fill_ab | ptr_g_f32 | 1 | 0.71 | 1.00 | 0.49* | 1.01 |
| | ptr_g_f64 | 1 | 0.66 | 1.01 | 0.71* | 0.98 |
| | ptr_l_f64 | 1 | 0.67 | 1.01 | 0.67* | 0.99 |
| | scores_g_f64 | 1 | 0.78 | 1.01 | 0.78* | 0.95 |
| | hb_g_f32 | 1 | 0.71 | 0.99 | 0.61* | 1.00 |
| | hb_g_f64 | 1 | 0.68 | 0.97 | 0.68* | 1.03 |
| | pmax_g_f32 | 1 | 0.80 | 1.00 | 0.67* | 1.00 |
| | lin_ptr_f64 | 1 | 0.25 | 0.98 | 0.37* | 0.99 |
| | lin_hb_f64 | 1 | 0.31 | 1.00 | 0.45* | 1.02 |
| | ptr_g_f32 | 6 | 0.49 | 0.99 | 0.46* | 1.08 |
| | ptr_g_f64 | 6 | 0.56 | 0.97 | 0.62* | 1.07 |
| | ptr_l_f64 | 6 | 0.53 | 0.96 | 0.57* | 0.92 |
| | scores_g_f64 | 6 | 0.66 | 1.01 | 0.65* | 0.97 |
| | hb_g_f32 | 6 | 0.68 | 1.02 | 0.61* | 1.00 |
| | hb_g_f64 | 6 | 0.74 | 1.00 | 0.65* | 1.00 |
| | pmax_g_f32 | 6 | 0.82 | 0.97 | 0.67* | 1.03 |
| | lin_ptr_f64 | 6 | 0.24 | 1.02 | 0.40* | 1.00 |
| | lin_hb_f64 | 6 | 0.35 | 0.99 | 0.46* | 1.00 |
| bench_score_ab | mk_align (100k miRNA, score only, f64) | 1 | **1.05*** | 1.01 | 0.85* | 0.95 |
| | mk_step | 1 | 1.03* | 1.03 | 0.87* | 1.04 |
| | mk_align_f32 | 1 | **1.08*** | 1.01 | 0.99* | 1.01 |
| | prot_align | 1 | 0.53 | 0.99 | 0.60* | 0.98 |
| | prot_align64 | 1 | 0.73 | 1.01 | 0.69* | 0.98 |
| | conv | 1 | 0.72 | 1.02 | 0.63* | 1.00 |
| | mk_align | 6 | **1.13*** | 1.04 | 0.98* | 0.99 |
| | mk_step | 6 | **1.07*** | 1.01 | 1.06* | 1.06 |
| | mk_align_f32 | 6 | **1.12*** | 1.02 | 1.04* | 1.03 |
| | prot_align | 6 | 0.67 | 1.00 | 0.69* | 1.00 |
| | prot_align64 | 6 | 0.83 | 1.05 | 0.74* | 1.02 |
| | conv | 6 | 0.70 | 1.01 | 0.63* | 1.01 |
| bench_paths (pointers, affine, hard) | float global L300 | 1 | 0.76 | 1.00 | 0.50 | 1.00 |
| | float global L1500 | 1 | 0.68 | 1.00 | 0.46 | 1.01 |
| | float local L300 | 1 | 0.73 | 0.99 | 0.56 | 0.99 |
| | float local L1500 | 1 | 0.66 | 1.06 | 0.53 | 1.01 |
| | double global L300 | 1 | 0.75 | 0.99 | 0.71 | 0.99 |
| | double global L1500 | 1 | 0.66 | 1.01 | 0.72 | 0.94 |
| | double local L300 | 1 | 0.74 | 0.99 | 0.67 | 0.98 |
| | double local L1500 | 1 | 0.62 | 1.01 | 0.70 | 0.97 |

The hard fills, the Hirschberg modes and protein score-only are 0.24-0.83 at both
ISAs. On the avx2 path, the miRNA training step and score-only cells are
0.80-0.99. At 6 threads, `mk_step` and `mk_align_f32` (1.06 and 1.04) are
level with their controls (1.06 and 1.03).

**Regression: miRNA-sized score only at avx512.** `align()` and
`score_and_grad()` with `grad_mode="none"` on the 100,000 Manakov pairs
(22 x 50, DNA, local affine) are 3-13% slower in 0.8 at the default avx512
level. The same cells are 0.85-0.99 on the avx2 path, and nighthaven (AVX2)
measured 0.90-0.94. A probe of `align()` with the fill forced (9 rounds,
medians, A/A control 0.91-1.04) locates it in the inter-pair score-only kernel:

| `align()`, 100k Manakov pairs | avx512 `interpair` (default) | avx512 `striped` | avx2 `interpair` | avx2 `striped` |
|---|--:|--:|--:|--:|
| f64, 1 thread | 1.03 | 0.97 | 0.91 | 0.92 |
| f32, 1 thread | 1.05 | 0.91 | 0.90 | 0.97 |
| f64, 6 threads | 1.09 | 0.95 | 1.01 | 0.93 |
| f32, 6 threads | 1.13 | 0.96 | 1.01 | 1.00 |

These pairs are well under the avx512 small-alphabet score caps (16M to 30M
cells), so no group is refused to its own fill. That is not the nighthaven
few-long-pairs mechanism. Restoring the grouping from before the tiled planner
(`3225780`, gate `inter_group_tiles = 1`) does not recover it (11 rounds:
1.03 / 1.04 at 1 thread and 1.07 / 1.05 at 6, against 1.03 / 1.03 / 1.09 / 1.08 for
the default). The 0.8 avx512 inter-pair score kernel itself is the remaining
suspect. In absolute terms it is 3-6 ms per 100,000 pairs, and the inter-pair
fill is still 1.4-2x faster than the striped one on these pairs.

Batch construction (100,000 miRNA pairs, 1 thread) is 8% (avx2) to 14%
(avx512, best-of 7%) slower, about 0.3-0.5 µs per pair; at 6 threads it is
level (1.01-1.02). nighthaven measured 3-5%.

The scripts and raw logs are in the validation scripts
(`tools/fable-farm/rel080/`: `timing.sh`, `recheck.sh`, `patch_bench.py`,
`probe_fill.py`, `winload.sh`, `wsl-tbuild.sh`, `sol-corr.sh`), not in the
repository.

### Old-walker comparison, every ISA level including AVX-512

Run on 2026-12-03 against `2834185` (the 0.8.0 release commit). This is the
check listed under "Not run" above, now done. The 0.6 harness was never
committed, so it was rebuilt as `nwgrad_oldwalk_cmp` (branch
`ci/old-walker-cmp`, `tests/oldwalk/`, CMake option `NWGRAD_OLDWALK_CMP`).

It builds the library as it stood before `858a6fd` (its parent `5d97c38`, read
from git at configure time) in namespace `oldnw`, beside the current one,
including the old per-ISA level units. Each iteration draws one problem and
runs it as 8 cases: double and float32, Global and Local, Full and GuideBanded,
each with its own traceback (Scores, Pointers, or Hirschberg/HirschbergPmax on
pairs below `hb_cutoff`, where they run as Pointers), row-wise Full fill or
not, band, and a default or supplied guide. Problems cover DNA and protein,
identity, integer, tenths, real and asymmetric matrices, integer, tenths and
real gap costs, empty, repetitive and related sequences, and occasional
negative gap costs and invalid guides. Compared exactly: score,
`guide_j_from_viterbi`, `aligned`, `hard_grad`, `hard_grad_and_guide` (guide
and gradient), and on the aligner's own buffer `alignment()`, `aligned()` and
score. A problem one version rejects must be rejected by the other. Each run
used seed 20261203 and 200,000 iterations, which is 1,600,000 cases: 23,126
rejected by both, and 1,576,874 compared (729,400 Scores, 727,195 Pointers,
29,637 Hirschberg, 90,642 HirschbergPmax).

Every level ran twice: once against the old library at the same level (sse2
for `sse4`, which the old library lacks), and once against the old
`scalar_fallback`.

| Host, build | Levels | Result, each level and reference |
|---|---|---|
| cudak, GCC 16.2.1 | `scalar_fallback`, `sse2`, `sse4` | 0 differences |
| wloczykij, Clang 22.1.8 | `scalar_fallback`, `sse2`, `sse4` | 0 differences |
| nighthaven, cudak's GCC binary | `avx2` | 0 differences |
| solace WSL (i7-11850H), GCC 15.2.0 (Ubuntu 26.04 container on wloczykij) | `avx512`, `avx2`, `sse4`, `sse2`, `scalar_fallback` | 0 differences |
| GitHub runners, GCC 15.2.0 and Clang 21.1.8 | every x86 level, each compiler | 0 differences (1) |

(1) GCC `scalar_fallback` comes from the first run, which used an earlier
version of the harness that only ran against the same level and counted a
zero's sign as a difference. Its 2 "differences" are the two zero-sign scores
described below.

The GitHub runners were AMD EPYC 9V74 and 9V45 and Intel Xeon 6975P-C, and each
job's log shows AVX-512 F/CD/BW/DQ/VL and the rest in `/proc/cpuinfo`. The jobs
ran from a throwaway draft PR (#68, closed) whose branch,
`ci/oldwalk-avx512-080`, replaced the two workflows with one that builds and runs
only this comparison. Runner assignment is random, and jobs that drew an AMD
EPYC 7763 (Zen 3, no AVX-512) failed the CPU gate and ran again. Across three
runs every compiler and level ran on an AVX-512 runner. Each job also ran a
canary (`--canary`): Hirschberg cases on the current side split
(`hb_cutoff` 1), so at ties they return a different optimal path. It reported
1,915 differences in 160,000 cases, which shows that the checker catches
path-only differences.

The checker found two kinds of mismatch. Neither is a difference in the
current walk:

- **Old simd fill, 4 cases per run at every old simd level (sse2, avx2,
  avx512).** In these cases the old library's simd fill returned a different
  optimal path from the old `scalar_fallback`, with the same score. The current
  library at every level matches the old `scalar_fallback` in all of them, so
  the deviation was in the old simd fills and has been fixed since. The harness
  re-runs every difference against the old scalar fill and counts these as
  "old-level deviations". Reproduce with `--isa sse2 --first <i> --iters 1`
  for iterations 65151 (float32 Global Full HirschbergPmax), 88460 (double
  Global Full Pointers, striped), 102353 (float32 Global Full HirschbergPmax)
  and 173404 (float32 Global Full Pointers, row-wise, negative `ge_a`). For
  example, 88460 is DNA `GGCGGGTGGGGTGGGCTTC` against `GGCGGGTGGGGTTGGCTTTC`, with a
  tenths matrix and `go_a=3.3206, ge_a=0.0985, go_b=0.4496, ge_b=1.1099`. Both
  paths score 7.815551, but the old simd path ends `--GGC-GGG...` and the old
  scalar and current paths end `--G-GCGGG...`.
- **Sign of a zero score, 2 to 4 cases per run.** These occur with all four
  gap costs zero and an optimum of 0. Path, guide and gradient are identical,
  but the score is `-0.0` on one side and `+0.0` on the other. Which side gives
  `-0.0` depends on the backend, in the old library and the current one alike:
  old scalar `-0` against current scalar `+0` (iterations 65661, 96004), and
  old scalar `+0` against current simd `-0` (52406, 87276). The harness
  counts these as "zero-sign-only".

The clang binary built on wloczykij does not run on other x86 hosts. It
statically links wloczykij's own `libgcc`, whose `__cpu_indicator_init` was
built for Piledriver and uses a TBM `bextr`, so it stops with SIGILL on
nighthaven. That is a property of the build host, not of the code. The clang
`avx2` and `avx512` coverage comes from the GitHub runners.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNWGRAD_BUILD_BENCHMARKS=OFF \
      -DNWGRAD_OLDWALK_CMP=ON -Dnanobind_DIR="$(python -m nanobind --cmake_dir)"
cmake --build build --target nwgrad_oldwalk_cmp
./build/nwgrad_oldwalk_cmp --isa <level> --iters 200000 --seed 20261203
./build/nwgrad_oldwalk_cmp --isa <level> --old-isa scalar_fallback --iters 200000 --seed 20261203
```

## 0.7 release validation

Checked on 2026-10-19 against candidate
`948f9bed0e65057f64b97bf847872f4470f801d2` (version 0.7.0), on skynet (x86,
GCC 16.2.1, runtime dispatch `sse4`). The candidate was exported with
`git archive` and installed non-editably into fresh virtual environments; the
consumer checkouts were not modified. CI on `main` passed for this commit.

| Check | Result |
|---|---|
| DiscrimAlign `main` (`8f564c2`, after the PR #16 port) fast tests, Python 3.14.7, numpy 2.5.4, scipy 1.18.1 | 1,152 passed, 31 deselected, 1 expected failure |
| The same with `-W 'error:SeqPairBatch.add_many'` | 131 failed, 1,021 passed: DiscrimAlign `main` still calls `add_many()` |
| PosimiR `nwgrad` branch (`bcaddc6`) tests, Python 3.12.14, numpy 1.26.4, numba 0.66.0, scikit-learn 1.9.0 | 33 passed |

DiscrimAlign's fast test command was
`pytest tests -q -m 'not slow' --ignore=tests/test_mirbench.py`; PosimiR's was
`pytest tests -q`. DiscrimAlign `main` no longer uses the API removed in 0.7
(`alloc_dp`, `align_full`, per-add problem-type arguments). It works with 0.7
through the deprecated `add_many()` and will break in 0.8 unless it moves to the
pair constructor or bounds `nwgrad<0.8`; its `pyproject.toml` requires
`nwgrad>=0.6.0` without an upper bound.

### Remaining 0.7 release checks

- Run the Wheels workflow manually against the final candidate. Its last run was
  the `v0.6.0` tag.
- Run the extended score fuzz and the old-walker comparison on AVX-512 (solace).
  They were not run for 0.6 either, CI has no AVX-512 runner, and `main` has
  changed AVX-512 code since 0.6 (`cc/avx512-lane-shift`).
- Optionally repeat the NEON checks below on spot. CI's `ubuntu-24.04-arm` job
  runs the Python suite under NEON but not the extended score fuzz.

## 0.6 release validation

NEON checks completed on 2026-10-09 against candidate
`e0e434b3eecba893ed489941637e018cc3ac1a6d`.

Host: spot, Apple M1, macOS 26.6.2, Homebrew GCC 16.2.0, Python 3.13.16.
The installed extension reported `neon gcc 16.2.0`. The committed source was
copied into an isolated directory, leaving spot's existing trees untouched:
`/Users/untrusted/nwgrad-release-e0e434b.rsNtRo`.

| Check | Result |
|---|---|
| C++ Release suite, including the new header-only consumer | 10/10 CTest groups passed |
| Extended score fuzz, including negative gap costs | 800,392 assertions in 4 test cases passed |
| Python suite, default backend | 2,701 passed, 15 skipped |
| Python suite, forced NEON, including batch methods | 2,701 passed, 15 skipped |
| Unified affine walk against the six pre-refactor walkers | 1,600,000 comparison cases, zero differences |

The C++ build used `-ffp-contract=off` and `_GLIBCXX_ASSERTIONS`; this was a
Release build without sanitizers. The header-only consumer's ASan/UBSan check
passed separately on the local x86 host before this fleet run. The 15 Python
skips comprise four Linux-only thread-limit checks, two linear-Hirschberg
coordinate fixtures, seven non-unique-optimum gradient checks, and two
sdist-content checks because `build` is not installed. The copied tree also has
no `.git`; the sdist-content checks passed locally in the earlier release audit.

Commands after installing the package and configuring the C++ Release build:

```bash
.venv/bin/ctest --test-dir build-tests --output-on-failure -j2
NWGRAD_SCORE_FUZZ=20000 NWGRAD_ISA=neon ./build-tests/nwgrad_tests "[score]"
.venv/bin/python -m pytest tests/Python -q
NWGRAD_FORCE_KERNEL=simd .venv/bin/python -m pytest tests/Python -q
```

The differential harness compiled the current `aligner.hpp` beside `5d97c38`'s
header in namespace `oldnw`, linked the current `level_neon.cpp` and
`simd_levels.cpp`, and used `-O2 -ffp-contract=off -fopenmp-simd`. Its old SIMD
header was renamed and given a distinct comment to avoid GCC's pragma-once
coalescing. Four runs of 50,000 iterations used seeds 20261009–20261012, eight
comparison cases per iteration. They covered scalar and NEON, float32 and double,
global and local, full and narrow banded problems, Scores/Pointers/Auto traceback,
empty sequences, ties and non-representable gap costs. Scores, aligned strings,
index paths, guides and both gradient consumers matched, as did 29,408 rejected
cases. The harness and logs remain under the isolated directory above.

### Removal of the API deprecated in 0.6.0

Checked on the local x86 host on 2026-10-09 against `389a5ac`, GCC 16.2.1,
Python 3.14.7, SSE2 runtime dispatch. The untyped batch state and deprecated
wrappers are removed; supported pair methods still preserve their gradient
lifecycle. In this build, `sizeof(SeqPairBatch)` fell from 832 to 752 bytes;
`sizeof(SeqPair)` remains 24 bytes. This measures object size, not throughput.

| Check | Result |
|---|---|
| C++ Debug suite | 10/10 CTest groups passed |
| Python suite, default backend | 2,692 passed, 9 skipped |
| Python suite, forced scalar fallback | 2,692 passed, 9 skipped |
| Full C++ suite and header-only consumer, ASan/UBSan | Both passed |
| DiscrimAlign PR #16 fast tests | 1,145 passed, 31 deselected, 1 expected failure |
| DiscrimAlign PR #16 before/after acceptance fits | 16/16 result fingerprints and final log likelihoods identical |

The consumer checkout was a detached worktree of
[DiscrimAlign PR #16](https://github.com/BioGeMT/DiscrimAlign/pull/16), commit
`778c7a74c6b1b75272c5e7c3b9b9a829d08c1452`, at
`/tmp/discrimalign-pr16-api`; its source was not modified. Its fast test command
was `pytest tests -q -m 'not slow' --ignore=tests/test_mirbench.py`.

The acceptance matrix used 3,000 Manakov pairs (sample seed 7), four problem
types (local/affine/general, global/affine/symmetric, local/linear/simple,
global/linear/general), striped/interpair fills, and returned alignments on/off.
Each fit ran six iterations, eight threads, and constant step size 5e-4. The
same PR source and fixtures ran before and after the API removal. The PR predates
the optimizer-portfolio branch, so the old optimizer-specific acceptance harness
was adapted to these 16 configurations supported by the PR. Exact fingerprints
covered all returned fields, including learned parameters, scores and paths.

Logs and comparison results remain under `/tmp/nwgrad-api-*`,
`/tmp/discrimalign-pr16-tests.log`, and `/tmp/nwgrad-pr16-{before,after}.json`.
The preceding NEON results describe their explicitly named earlier candidate;
this API-removal validation is local.

### Follow-up cleanup and optional pair paths

Checked locally on 2026-10-09 with GCC 16.2.1, Python 3.14.7 and SSE2 runtime
dispatch. Changes are recorded in `579462e`, `0559df0`, `ac3fd56`, `cc10315`
and `01a32eb`.

Setter plumbing now shares one macro and Python parameter setters take typed
references. The 2,441 lines of frozen legacy batch headers were replaced by
references computed directly through `Aligner`, retaining 192 stored-batch and
240 streaming configurations. The focused batch regressions passed 1,464,239
assertions.

`SeqPair.score_and_grad(keep_paths=False)` skips stored alignment paths; the
default remains `True`. The separate held-gradient flag is removed. Deferred
gradient visibility is derived from existing score, path and gradient validity
flags, preserving the supported pair lifecycle. A failed scoring fill now
invalidates cached results before it can leave a partial path behind. Twelve
regressions cover recovery after failed full/banded soft fills.

| Check | Result |
|---|---|
| C++ Debug suite | 10/10 CTest groups passed |
| Python suite, default backend | 2,756 passed, 9 skipped |
| Python suite, forced scalar fallback | 2,756 passed, 9 skipped |
| Full C++ suite and header-only consumer, ASan/UBSan | Both passed |
| DiscrimAlign PR #16 acceptance fits against the pre-removal baseline | 16/16 result fingerprints and final log likelihoods identical |

The same unmodified PR #16 checkout and acceptance fixtures described above
were used. Final results are in `/tmp/nwgrad-pr16-followup-final.json`; test
logs are `/tmp/nwgrad-followup-{ctest,python,python-scalar,san-tests}-final.log`.
These follow-up checks were local; the earlier NEON validation is unchanged.

Path-storage timing used one installed binary, CPU affinity, seven alternating
trials and two identical path-enabled control arms. Ratios below are elapsed
time without paths divided by time with paths; the control compares the two
path-enabled arms. A control away from 1 indicates timing drift.

| Gradient | Length | Operation | Without/with paths | Control |
|---|---|---|---|---|
| Hard | 50 | Reuse pair | 0.962 | 1.008 |
| Hard | 50 | Construct and align | 0.947 | 0.939 |
| Hard | 200 | Reuse pair | 0.967 | 1.025 |
| Hard | 200 | Construct and align | 0.866 | 0.860 |
| Soft | 50 | Reuse pair | 0.970 | 1.038 |
| Soft | 50 | Construct and align | 0.976 | 1.035 |
| Soft | 200 | Reuse pair | 0.962 | 0.995 |
| Soft | 200 | Construct and align | 0.978 | 0.981 |

The hard length-50 and soft length-200 reuse fixtures show about 4% less time
with stable controls. Other measurements do not establish a gain above noise;
these results do not support a general throughput claim. Raw measurements are
in `/tmp/nwgrad-followup-path-bench-pinned.jsonl`. The committed benchmark
provides the same three-arm comparison with calibrated repeat counts:

```bash
python tools/bench_pair_paths.py --seq-len 50 200 --cpu 0
```

### Remaining 0.6 release checks

- Run the corresponding extended score fuzz and old-walker comparison on AVX-512.
  Solace's SSH tunnel refused connections during the preceding fleet-access check.
- Run the Wheels workflow manually against the final candidate. This verifies
  distributable wheels across platforms and Python versions, including macOS
  runtime linking; editable-install tests do not replace that check.

The GIL release, AArch64 FMA performance measurement, scheduling heuristics and
other performance items in `TODO.md` remain follow-up work.
