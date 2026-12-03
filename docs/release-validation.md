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
