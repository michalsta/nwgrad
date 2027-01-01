# TODO

## After the pooled scratch and the linear H walk (branch `perf/pooled-scratch`, 2026-12-29)

- **The other per-thread scratch of a batch worker.** `nw_pooled_scratch` took the narrowed
  fill, the band and the float route's path scratch. Still plain `thread_local`, rebuilt by
  every call's workers: the score-only narrowings (aligner.hpp `narrow_score_`, rows only),
  the bit-parallel tier's (`BitparScratch`), `FloatIntScratch`, the inter-pair kernels'
  small vectors, the streaming loop's. None showed in the sweep; measure before moving one.
- **AVX-512 and NEON**: the linear H walk and the pool are level-blind but untimed there;
  int16 Local Grid stays off on AVX-512 and at 600 on NEON.
- **What the sweep still shows** (float class > 12 % behind the better integer class after
  the branch: 9 cells at one thread, 16 at six): read `fi5_1.out` / `fi5_6.out` of that
  session's kind again on a fresh build and chase the largest.

## A float32 soft path (requested 2026-10-27) — DONE 2026-11-01 (branch `perf/soft-f32`)

The float32 classes run the scaled forward-backward in float32 (AGENTS.md "The float32
soft path"; `soft_precision` switches a batch back to double). Left open:
- (Done 2026-12-31, AGENTS.md "The float32 soft path" item 7: a float32 refusal is backed
  off across `set_params` and a refused attempt stops early; a refusing batch's training
  step went from 1.4-2.3x the double batch's to 1.02-1.08x.)  Left: the streaming
  `align()` keeps nothing between calls and tries every pair every call; the inter-pair
  soft pass has no early exit.
- The per-pair float32 kernels at protein L100 on AVX2 are only level with double
  (0.9-1.0; the shared pass 0.8-0.9, L300 0.78-0.86): the double kernel is latency-bound
  there and float32's wider lanes buy little until the rows are long. Unprofiled.
- The log-space fallback (`soft_impl="log"`) stays double.

## Denser direction codes for the multithreaded memory wall (requested 2026-10-25) — DONE, gated: AVX2, AVX-512, NEON (linear float32 / int32); sse4 measured and off (2026-10-26; AGENTS.md "Dense direction codes, gated")

Wanted: BOTH variants below prototyped, tested bit-exact, and added as variants of the
Pointers fill, selected by a gate only in the scenarios where they measure faster —
never a blanket switch.

Why: with one byte a cell (branch `packed-codes`, PR #8) the Pointers kernel is
compute-bound single-threaded and in cache, but long pairs with several threads per
memory channel still hit the wall. nighthaven, per-thread time vs 1 thread (12 threads
= 6 cores x SMT, so ~2x there is SMT alone): float32 L2000 6t 1.29x / 12t 2.35x (6 x 4 MB
of codes > 18 MB L3); double L6000 1.33x / 2.65x; L8000 1.56x / 3.28x (where Hirschberg
wins; `auto` now splits above 2^25 cells). float32 linear Pointers L2000 12t 2.5x. The
code stream (written once, read back by the walk) is the dominant DRAM stream there.

1. **Affine: four cells in three bytes (6-bit codes, 0.75 B/cell).** A 6-bit code does not
   fit byte boundaries in the striped layout: each 4-lane group packs into 3 bytes (a
   shuffle per group), the walk extracts bits. Expected: 25 % less code traffic, a gain
   perhaps 10-20 % at L2000-5800 with >= 6 threads (a guess); a likely loss in cache.
2. **Linear: four cells per byte (2-bit codes, 0.25 B/cell).** Cheaper packing (2 bits
   divide a byte), 4x less traffic — probably the more promising of the two; prototype
   it first.

How to decide (as for the packed codes): measure the premise first — per-thread scaling
at L1000-6000, 1 / half / all physical cores, LLC-miss bytes per cell — on nighthaven
(decides), solace, spot, wloczykij. A/B in alternating processes with a control arm,
release-wheel flags. Gate on what the data supports: cells per pair x threads against
the LLC (as the inter-pair fills' L2 gate), probably per ISA; in-cache cases keep the
1 B/cell fill. Bit-identity required against the 1 B/cell fill (paths, gradients, guides,
every level, both compilers, tracked problems), plus the cross-build hasher and planted
mutants; the walk, `hb_base` and every path consumer must read the new format.

## Batch-wide walks over SeqPair objects were memory-bound — DONE in the 0.6 restructure

Measured 2026-10-02 on nighthaven, 2.5M Manakov pairs: `set_params()` 56 ms at 12
threads vs 61 ms at 1; `scores()` 25 vs 33 ms; `weighted_grad()` ~50 ms — one ~1 KB heap
object per pair, close to one DRAM miss per pair. The 0.6 restructure (branch
`restructure`, 2026-10-07) did the structural fix proposed here: per-pair state in flat
batch-owned arrays (`batch_engine.hpp`). Measured with `tools/bench_ab.py` (100k pairs,
nighthaven, 12 threads): a whole hard training step (set_params + score_and_grad +
scores + weighted_grad) 0.76x the old time, a banded step 0.62x, resident memory
385 -> 34 MB. See AGENTS.md "batch_engine.hpp".

## Remove the 0.6.0- and 0.7.0-deprecated APIs — DONE

0.7 removed the 0.6.0-deprecated batch API (untyped batches, per-add problem types, batch
`alloc_dp` / `align_full` / `realign_banded` / `drop_dp`, `SeqPair.alloc_dp`).

0.8 (2026-10-20) removed what 0.7.0 deprecated, after DiscrimAlign's port (BioGeMT
PR #18) was merged:
- `SeqPairBatch.add_many()` (Python and C++; `BatchEngine::add_many()` became the
  engine's pair constructor) and the 0.7 pair lifecycle `align_full()` /
  `realign_banded()` / `compute_grad()` / `drop_dp()` / `dp_valid`, with
  `pair_api_compat.hpp` and the batch `compute_grad()` bridge (it now checks every
  gradient is published, as `weighted_grad()` does).
- The engine: pairs set once, so no append bookkeeping (offsets from N0, the rollback
  after a failed encode, incremental store growth, the alphabet / K checks against
  existing pairs, `make_tracked_()`, `generation_`); no segments (`Segment`, `segs_`,
  the per-pair `seg_`, `set_params_segment()`): one params (`params_`, an
  `OwnedParams` holding the tracked prep too) and one kernel; no params store
  (`own_params_` dedup, `params_idx_`, `params_same_`, `drop_unused_params_`, `prep_`);
  the inter-pair plan has one backend for every group and no "same params" lane checks.
- Tests: the append / segment / compatibility cases deleted, each one's non-append
  coverage kept or ported (`test_pair_lifecycle.py`, `test_batch_constructor.py`
  against streaming `align()`); `tools/fuzz_fill.py` builds several params as K stacked
  sets with constant tracks, `tools/fuzz_ab.py` one params per case.

Not measured: no speed claim (no DP kernel changed).

## Default thread count (`n_threads=0`): physical cores are wrong for short pairs

`default_thread_count()` (`parallel.hpp`) resolves `n_threads=0` to the number
of physical cores. Its comment justifies that with the human proteome (23.9
Gcells): the DP is stall-bound once the tables stop fitting in cache, and two
SMT siblings halve each other's L1/L2. On that workload, logical cores cost up to
1.44× (nighthaven).

On short pairs the opposite holds. The tables stay in L1/L2, per-pair overhead
(setup, profile, traceback, gradient) dominates, and SMT hides its latency.
Measured 2026-10-01 through DiscrimAlign's iteration loop (`e2f847a`, double,
pointer traceback, local/affine/general; seconds per iteration, median of 5):

| host (physical / logical) | workload | auto (physical) | all logical | logical gain |
|---|---|---|---|---|
| nighthaven, i5-12500 (6 / 12) | 50k pairs, 22×50 nt | 0.080 | 0.060 | 25% |
| solace, i7-11850H (8 / 16) | 50k pairs, 22×50 nt | 0.069 | 0.052 | 25% |
| nighthaven | 2000 pairs, 300×300 aa | 0.114 | 0.092 | 19% |
| solace | 2000 pairs, 300×300 aa | 0.091 | 0.076 | 16% |
| wloczykij, Opteron 6380 (?, 64) | 50k pairs, 22×50 nt | 0.129 | 0.100 (64) | 22% |

(wloczykij: presumably its module pairs share a `core_id`, so auto picked 32.
Not verified.)

### Proposed heuristic (not implemented)

Choose by whether the batch's DP working set is cache-resident, computed per
call from the batch's actual contents:

1. Per-pair working set for the traceback mode in use: about 1 B/cell × m·n
   (pointers), 12/24 B/cell (scores), O(n) rows (Hirschberg); soft mode holds
   both directions' tables.
2. Weight by work (cells): the fraction of the batch's total cells in pairs
   whose working set fits in **half the per-core L2** (two siblings share it).
3. If most of the work (≥ 50%, to be tuned) is resident, use the logical count;
   otherwise use physical cores, as now.
4. L2 per core from `/sys/devices/system/cpu/cpu0/cache/index2/size` (Linux) or
   `hw.perflevel0.l2cachesize` / `hw.l2cachesize` (macOS), clamped to
   [256 KB, 2 MB], defaulting to 1 MB. VMs report fictional caches (skynet: a
   960 MiB "L3").
5. Resolve per call, not once per process as now (`static const` in
   `default_thread_count()`).

It agrees with every measurement above (22×50: ~3 KB per pair; 300×300: ~270 KB
per pair, i.e. 540 KB for two siblings, under 1.25 MB of L2) and with the
proteome (work dominated by multi-MB tables). Where physical == logical (VMs,
no-SMT hosts) it cannot do harm.

### Open questions before implementing

- **Narrowed linear score-only: what is left** (2026-12-27, AGENTS.md "The narrowed linear
  score ran the affine kernel"). (1) AArch64 still runs the affine kernel for a narrowed
  linear score (`narrow_score_`): time `linear_score_one_row` there on spot, together with
  the skip window (n 81-104) that was measured against the affine route. (2) The int16
  proving tier's linear thresholds (`kScoreInt16pLinearFirstSegs` 64) were set against the
  slow narrowed kernel: re-measure; the crossover should have moved later.
- **Which traceback mode the proteome measurement used.** If it was Hirschberg
  (O(n) memory, nearly always resident), this model predicts "logical" for it and
  would be wrong. The SMT loss would then come from something else, e.g. DRAM
  bandwidth.
- **The DRAM-bandwidth ceiling** (nighthaven's proteome optimum was 4 of 6 cores)
  is not modelled, as it is not now.
- **Tune the 50% threshold** with a sweep (short vs long pairs) on nighthaven,
  solace and wloczykij.

Until then, callers with short pairs should pass an explicit `n_threads`.
DiscrimAlign does: it passes the logical core count.

## Integer scalar types: what is left (branch `integer`, 2026-10-22)

- **Linear kernels: what is left** (the leveled striped linear fill, linear Hirschberg, the
  NEON float inter-pair cap and the AVX-512 gate all landed and were measured on AVX2,
  AVX-512 and NEON, 2026-10-23: AGENTS "Versus parasail"). Global linear protein pairs now join the
  inter-pair fill (done 2026-10-23; caps confirmed on AVX2, AVX-512 and NEON — on NEON
  they forgo int L80-100 and float32 L130 wins of 3-23 %, accepted). The per-level thresholds come from one host per ISA — re-derive
  them on another AVX-512 CPU (Zen 4 splits 512-bit ops) before trusting them there.
- **The integer score kernel's working set: DONE for the score kernel** (2026-10-24, AGENTS
  "Versus parasail": the carry fused into the row pass, 0.45–0.9 of the separate carry's
  time on every host and type measured). Left: the same separate carry (opens / flags / Q
  rows) in the Pointers, Scores and hb_base kernels, which write tables anyway — less to
  gain, but check their 12-thread L1000 drop on nighthaven; the Pointers kernel needs the
  open codes, so the fusion does not transfer one to one.
- **4 KB aliasing on 4-way L1Ds**: FIXED for every leveled rolling-row kernel (2026-10-24)
  and, on a narrow L1 only (`table_spread()`), the Scores tables and the linear H table
  (2026-10-25; AGENTS "FIXED beside it" and the two paragraphs after it). Left: (1) a
  residual toll on SHORT int32 Scores pairs on Piledriver (medians of 9: Local L322 1.09,
  Global L444 1.04): placement or padding, unseparated (the knob build for it ran while
  skynet was loaded); (2) the mechanism of the r = 0 mod 4 hazard (bank conflicts?);
  (3) the register ramp of `int_pmax_carry` (AVX2 0.79-1.02, Piledriver 0.91-1.00, NEON
  0.96-1.00, AVX-512 0.86-1.03: AGENTS) leaves one AVX-512 cell above the noise, int16
  Local affine Pointers L200 1.04 (7 segments: the two-step pass's tail?), and int16 Global
  Scores 1.035-1.043 at avx2 L100 / L200 and avx512 L140. Not the per-lane ramp base: built
  without the generator it moved neither cell and lost up to 1.038 on short rows (AGENTS).
  The v3 regression this caused (int16 Global Scores 1.02-1.06) is FIXED by the
  in-register lane scan (AGENTS), on every level (NEON int16 too, once its shifts compiled
  as `ext`). Not yet timed on spot under Fedora Asahi (macOS only).
- **int16 saturating arithmetic: DONE as a per-problem regime (2026-10-30, AGENTS
  "Small-integer round")**: int16 L1000 BLOSUM62 Local score-only 114 us a pair on AVX2
  (int32 188, float32 307; parasail scan16 was 145), hard 350 (int32 813); L2000 score-only
  435 (int32 1345), 1.44-1.49x parasail's scan16.  Left: (1) the regime's reach is the
  sentinel's depth, 32768 for the values' whole range: ~L2300 for BLOSUM62 11/1, ~L880
  guide-banded Global (the band's floor is the move-count bound; a bound from the guide
  path's own prefix scores would lift it).  (2) and (3) of the first round are closed by the
  fleet round (2026-10-31, AGENTS "The fleet round"): NEON (spot) and AVX-512 (solace, gcc
  and clang) build, pass the suites and gain the same way (solace avx512 int16 protein
  hard 0.83, score-only 0.80; spot neon 0.90 / 0.87); the scalar fills clamp only in the
  saturating regime now (`nw_add_s<Sat>`; `scalar_fallback` int16 had been 1.4-1.6x slower
  with the unconditional clamp), and the inter-pair mask transposition is gated per lane
  width and architecture (`kMaskTranspose`).
- (The streaming `align()` prepares integer params once per worker since 2026-10-30,
  `StreamPrep`: AGENTS "Small-integer round".)
- `score()` / `scores()` stay double: exact below 2^53, so an int64 score above that
  (parameters ~2^40) loses bits in the report.
- (int16 saturating arithmetic: done, above.)
- AVX-512: verified and measured 2026-10-22 (solace under WSL, gcc 15.2 / clang 21.1; AGENTS
  "Integer scalar types"). gcc's AVX-512 integer Pointers kernels: after the always_inline
  round and the row-argmax broadcast fix (both 2026-10-23) gcc is at 1.10-1.23x clang on
  them (int64 Local 49.4 vs 42.8 us a pair, Global 38.8 vs 31.6; int16 / int32 1.1-1.16x),
  the striped loops' scheduling residue (AGENTS "Toolchain"); the score kernels tie.
  Nothing specific left to read there; perf setup on solace: RelWithDebInfo venvs under
  ~/cc/bench-int-inline, `perf record -e cpu-clock` works under WSL.
- spot (NEON): the final state is verified (ctest 17/17, Python suite, `bench_int_cc.sh`
  at neon, 2026-10-22; built with `CMAKE_BUILD_PARALLEL_LEVEL=3` after the first attempt
  took the 16 GB laptop down). Note for long jobs there: take a `systemd-inhibit` (see
  the fleet notes) — the laptop slept after this run finished.
- gcc vs clang on the integer striped kernels, final state: clang still 4-20 % faster
  (nighthaven protein int16/int32: gcc at 0.80-0.96 of clang's time at avx2, 0.78-0.94 at
  sse4; Piledriver int16 score 0.70). What is left is clang's x2 unrolling and interleaved
  scheduling of the segment loops, the same residue the float kernels show at W=2
  (AGENTS "Toolchain"); `#pragma GCC unroll` did not close it there either. A hand
  unroll of the score kernel's row pass (two segments a trip, `U2`, 2026-10-31) gained
  2-5 % on AVX2 with gcc and left the gcc / clang ratio where it was (AGENTS "Score-only
  integer kernel: two segments a trip"); the residue is clang's scheduling of the whole
  kernel. Not pursued further.
- int64 at AVX2 costs 1.5-2.6x float32 (no packed 64-bit max: `vpcmpgtq` + `vpblendvb`,
  the same 4 lanes as double) and 4-5x at sse2 (no 64-bit compare at all). It is headroom
  for huge parameters, not a speed type; nothing cheap left to do for it.

## Per-ISA default gates: a large benchmark sweep — DONE 2026-11-01 (branch `perf/gates`)

Swept on nighthaven (AVX2 / SSE4 / SSE2), solace (AVX-512 / AVX2 / SSE4 / SSE2), spot
(NEON) and skynet (SSE4), 1 thread and all, every type, mode, gap model and output;
the gates are now a table per level and type (`GateLevelCaps`, simd_levels.hpp;
AGENTS.md "The fill gates, per level and type"). Left open: Piledriver's shared Local
affine fills and shared int16 score kernel lose 1.2-3x to the own fills at every
length while the Intel SSE4 runs win 0.5-0.7 (a kernel-level anomaly on that
microarchitecture, not a gate one); SSE2 shares the SSE table although its own int16
and int64 kernels are slower than SSE4's (the shared fills win further there); and
the sweep only has square protein pairs and 22 x L DNA pairs, so a short-A shape
(`la` under the lane count) is not separated from the alphabet effect.

## The int16 proving tier: what is left (branch `proto/int16-proof`, 2026-12-16; AGENTS.md)

- **AVX-512 and NEON are untimed, so the tier defaults to off there** (`score_int16p_default`).
  Measure tier on / off (`_tuning.set_gate("score_int16", 0 / 1 / 2)`, one binary) on solace
  and on spot (package `i16bd` in cudak's xarm farm is the scan kernel without the
  linear-first routing; rebuild from the branch head) -- protein L3000, DNA L10000, linear
  L1000, the short controls -- and set the default and the segment thresholds per level.
- The thresholds (32 segments; 64 for linear-first) come from nighthaven (AVX2); sse4
  already gains at half of them (wloczykij).  A per-level table would take L150-L300 there.
- The per-residue gain bound in the a-priori `nw_int_bound_check` (the D/X int16 kernel for
  protein to ~L3800, ~10 % over the scan), the scan kernel for the int8 tier's Global, and
  int16 lanes for these problems' paths: untried.
- The December rebench's other long cells are unaffected: protein L10000 Global (G past
  32766) and anything scoring past 32767 run int32.

## Gate follow-ups from the 2026-11-04 rebench (AGENTS.md, "Two holes in the gates")

- nighthaven (AVX2): DNA float32 linear Global L1000 loses 1.30x with full shared groups,
  float64 linear Global L300 1.24-1.28x, while L300 / L3000 (float32) and L1000 (float64)
  win. Reproduced twice; likely the own fill being unusually fast there, not the gate.
- `inter_min_fill` is one fraction for every level and type; the full-group winners cross
  over at 0.4-0.7 W. A per-level/type value would gain ~1-3 % geomean on small batches.
- The AVX-512 float score caps came from 1 thread; the threaded crossover is not measured.
- Soft groups get the same fill rule unmeasured (the soft pass was not in the sweep).
- The byte budget with hyperthreads: done (2026-11-05: 9/16 of it when threads outnumber
  physical cores; AGENTS `inter_group_bytes`), measured on nighthaven AVX2 and solace
  AVX2 / AVX-512. Not measured: DNA linear L200-300 (2-6x before; the gate_sweep DNA
  sections stop at 22 x 200), SSE, NEON (the M1 has no SMT anyway).
- solace AVX-512 linear Global L160 (float32, double): the shared fill loses 1.38x at 16
  threads and 1.11x at 8, the default takes it; L120 and L200 tie. One length, both thread
  counts, so not the hyperthread budget: the linear gather cap (33000 cells) or a lane
  count effect. 2026-11-05.
  Left at 12 threads on nighthaven, present before the change: linear float32 L120 / L400
  1.13-1.20x, affine double / int32 L80-120 1.05-1.10x.
- `group_small_kb_1` (DNA, one thread) is measured on AVX2 / AVX-512 only; SSE and NEON
  keep the type's budget.
- **The SSE table follows forced-SSE4 runs on AVX2 / AVX-512 Intel (#15), not the hardware
  that runs SSE by default.** wloczykij (Piledriver, SSE4; another user's job on ~5 of 64
  cores) disagrees, 1 thread: the DNA score kernel wins Global int32 to L50 affine / L100
  linear (cap 800 cells: miRNA 22x50 runs own at 55 ms vs 36 shared, 0.59-0.67x of the
  October build), int16 to L100-200 (cap 1900), float32 to L200 and loses past (no cap,
  1.07-1.23x at L300+); the hard byte budget loses from L300 (4.2 MB, 1.08-1.39x) for
  protein and DNA alike where the one-thread SSE budget is 12 MiB (protein L300 path int32
  0.77x of October). Which hardware the SSE table should follow is a decision to make
  before changing it (Westmere / Sandy Bridge unmeasured; cudak has no bench setup).

## Short A against long B, score only (AGENTS.md, "Short A against long B", 2026-12-30)

Measured on AVX2, not fixed (the gate has one cap per lane type, no glocal, and cannot see
whether a float batch's parameters are integral):
- float32 non-integral affine Global past 220000 cells on wide shapes (48-100 x 5000): own
  2058-2271 Mcell/s, shared 4190-4364.  Wants a shape term (rows << columns) for floating
  lanes only.
- float32 non-integral Glocal uses Global's caps: own wins at L1000 (1.25-1.35x lost),
  shared wins affine at L5000 from 48 rows (1.2x lost).  Wants Glocal caps of its own.
- int64 short-A Global: its int32-lane groups are capped by int32's cells; 2.0-2.9x linear,
  1.15-1.45x affine at 22-32 rows.  Wants the batch type, not the lane type, in the gate.
- int32 affine Global at L5000 past int16's quarter rule: int32 lanes 1.11-1.44x the own fill.
- The rule that was added is AVX2's; AVX-512, NEON and SSE4 unswept on these shapes.
- Hard gradients / paths, linear gaps, ONE thread, wide shapes past the 16 MiB one-thread
  budget (100 x 10000, 200 x 10000): the shared fill is 1.8-3.1x the own fill and the
  budget refuses it.  A rows term in `inter_pair_fits` (few rows: no one-thread budget for
  linear) would take it; 200 x 5000 int32 goes the other way (0.66-0.83), so it needs its
  own sweep in rows.

## Gate follow-ups from the 2026-12-24 round (AGENTS.md, "Global DNA float score-only and the adaptive band")

- **The band rule's probe decides for the whole batch** (`band_probe_`, 2026-12-25: 1-4
  sample pairs, a majority).  A batch that MIXES related and unrelated long Global float
  pairs is routed as its sample goes; a per-pair probe whose proved pairs are simply done
  (their score kept) would route each right, at the cost of invalidation on `set_params()`.
- **The band rule is AVX2-only.**  AVX-512, NEON and SSE2 band fields are 0 (unmeasured);
  SSE4's own kernels win without the band (caps moved instead).  Integer types are not
  covered by the rule (their int16 groups / int8 tiers have their own caps).
- **Local small-alphabet score caps are stale** (AVX2, the same sweep on main 7e730dc,
  untouched here): default / best 0.55-0.64 at float32 affine sq L100 (own fill where the
  shared kernel wins) and double affine 22 x 1000-3000.  And the own Local / Glocal affine
  score fill slows ~1.4-1.6x between L700-1500 and L1000-2000 (double / float32) while the
  shared kernel does not: a per-pair kernel switching form at a row length, not routing.
- AVX2 Glocal float32 linear 22 x 1000-3000 stays shared at 0.68-0.73 of its own fill (the
  200000-cell cap); Glocal affine double sq L300-500 likewise (0.82-0.93).

## Gate follow-ups from the 2026-12-16 round (AGENTS.md, "The gates after 0.8.0")

- **A narrowed Scores walk: done on branch `perf/narrow-scores-walk` (2026-12-24), timed on
  cudak sse4 and nighthaven AVX2 (0.60-0.88 of main at L100-L400)** (AGENTS.md "The narrowed Scores walk").  The narrow aligner runs int16
  `auto`'s Scores fill and walks it into a held path (gate `narrow_scores`).  cudak, 1
  thread, protein paths: int32 / int64 affine 0.60-0.80 of main at L60-L400 Global,
  0.67-0.86 Local; L1000 and linear 1.00.  To do: time it on AVX-512
  (solace) and NEON (spot), and on skynet / wloczykij sse4 (cudak is not a target); 6
  threads too; the inter-pair NI groups' lanes (`Work::nfull`) are untouched.
- **AVX-512 is unmeasured for all of it** (solace down): its int16 small-alphabet caps are
  already off, its budgets (1024 / 1024) and `auto_scores_` are not touched.  SSE2 likewise.
- **NEON: shipped 2026-12-17.**  The build with the int16 score caps (Local 17000 / Global
  affine 100000 / Global linear 17000), the one-thread budget (3072 KiB) and the Scores fill
  on (`gatesad`, f4e3859) was timed on spot against 0.8.0: DNA L100 int16 score 1.22-1.72x,
  protein L300 int16 paths 1.33-1.50x, nothing else moved (simd_levels.hpp's NEON note).
- DNA L1000 linear int16 score-only passes sit in one of two states on nighthaven (2.08 /
  2.7 ms a pass of 3 * 10^7 cells) that swap between builds of this branch and main:
  placement of the engine code against the score kernel, unresolved.
- `int8_own_` / `run8_` decide in the worker: a group they send to own fills is one task of
  W (or 32) pairs; 22 x 1000 linear Local loses 2.3x to the shared kernel at 1 thread.
- int64 pairs that fit int16: NI is int32, whose groups win only to L130 on AVX2 (own fill,
  chained to int16, 1.06-1.37x faster from L160 on DNA); no int16 groups for int64.
- The DNA one-thread floor (`group_small_kb_1`, 16 MiB) was measured against the Pointers
  own fill: against the Scores one, int16 Global loses 1.1-1.3x at L160-L300 on AVX2 (Local
  still wins to L300).  The budget has no mode.
- SSE with several threads (group_kb 1024) not re-measured: wloczykij at 8 threads was too
  noisy (another user's jobs) to read.
- fleetbench's warm-up (one pass) sits inside the CPU's ramp for passes of a few ms.

## Per-pair gradients stored contiguously (weighted_grad, grads)

`weighted_grad()` and `grads()` read every pair's cached gradient from its own
heap objects: `pairs[i]` points to a `SeqPair` (about 2.8 KB per pair with its
DP machinery), whose `grad_` holds a `SubstMatrix` with its values in yet
another heap block. The cost is the walk, not the arithmetic. Measured
2026-10-02 on skynet, 2.5M random 22×50 nt pairs, DNA, double:

| operation | time |
|---|---|
| serial `weighted_grad()` (0.5.0) | 779 ms (312 ns/pair) |
| `grads()`, the same walk copying instead of multiplying | 591 ms |
| numpy `w @ X` on the same numbers in one contiguous (N, 20) array, 1 thread | 160 ms |
| `weighted_grad()` in fixed parallel blocks (current), 1 / 4 / 16 / 60 threads | 708 / 304 / 118 / 63 ms |

The block-parallel sum (fixed blocks of `WEIGHTED_GRAD_BLOCK` pairs, block
sums added in order) hides the latency across cores and stays bit-identical
for any thread count; it flattens above ~16 threads.

### Proposal (not implemented)

Let `score_and_grad()` write each pair's gradient into one batch-owned
(N, n²+4) array instead of, or besides, `SeqPair::grad_`. Then
`weighted_grad()` is a streaming pass (memory bandwidth, not latency) and
`grads()` is a copy or a view. Worth it for few-core machines and as part of
slimming the per-pair objects (2.8 KB/pair is what made DiscrimAlign's
2.5M-pair Manakov fit peak at 10 GB); not worth it on its own while the
block-parallel sum is already ~2% of a DiscrimAlign iteration. Keep the
block order (and the no-FMA rule) so results do not change.

## Package-scan follow-ups (scan of 2026-10-07; correctness items fixed 2026-10-08)

The scan's correctness and maintenance findings (B1–B8, S1–S4) are closed: fixed on
branch `scan-fixes` or already gone with the 0.6 restructure. What remains is
performance work, none of it measured yet; the cost notes are estimates.

- **O1 — score-only: DONE 2026-10-08** (`compute_score`, `score_kernel_impl.inl`, inter-pair
  `inter_score_*`; see AGENTS.md "Score only").  (a) DONE 2026-10-08: the per-pair striped
  kernel's D/X form (`score_affine_striped_pos`, non-negative opens): nighthaven AVX2 vs the
  three-state fused form 1.0-1.5x at 1 thread, 1.0-1.6x at 12; float32 Global ~neutral
  (0.95-1.16, lazy-F also updates D).  Left: (b) float32 on
  AVX-512 (W=16): lazy-F rounds make long Global pairs 0.89x `hirschberg_pmax` — consider a
  W=8 (256-bit) float kernel there, or an opt-in prefix-max score; (c) rerun
  `NWGRAD_SCORE_FUZZ=20000 nwgrad_tests "[score]"` on solace (AVX-512) with negative
  penalties. NEON is verified on spot, 2026-10-09, candidate `e0e434b`: 800,392
  assertions passed; see [release validation](docs/release-validation.md). (d) inter-pair
  eligibility for score only still uses the table-size cap (`inter_pair_fits`), which
  does not apply to one row — re-derive the crossover against the per-pair kernel.
- **Hirschberg boundary states — FIXED 2026-10-09.**  Not float-specific: when the join
  lets a vertical gap run straddle the cut, the halves must CONTINUE it (lower half leaves
  its origin vertically, upper half enters its corner vertically), but the sweeps seeded
  the X state at the origin / corner, which also let it feed a diagonal or horizontal move.
  A half was promised more than its solver (base case: strictly ends in X) could deliver,
  compounding with depth: random pairs at small hb_cutoff lost up to 4.8 (float32) / 3.5
  (double); default cutoff 512 measured fine before and after.  Fix: origin / corner
  unreachable, the first swept row's column 0 seeded 0 - ge_b (scalar hb_fwd / hb_rev /
  hb_base, the vector exact and prefix-max sweeps and hb_base_striped, the test model).
  After: 0 of 36k scalar and 2.4k vector random alignments beyond rounding.  Regression
  tests: test_hirschberg.py::test_inherited_gap_run_keeps_the_optimum,
  ::test_boundary_states_double_case.  (A first attempt that changed the seed VALUE only
  moved the failures around — any constant seed is a uniform shift inside a block.)
- **O3 — release the GIL in long batch calls.** Same item as AGENTS.md's Open TODO.
  ~0.1 µs per call: release around batch calls only, not the µs-scale single-pair
  functions. Blocked on a stated contract against two Python threads mutating one batch.
- **O4 — logistic fitting starts threads per evaluation.** `detail::for_blocks`
  (`logistic.hpp`) → `run_workers_guarded` spawns and joins workers on every Newton /
  bracketing / bisection evaluation, and their `thread_local` scratch dies with them.
  One-block inputs already run on the calling thread. Try a call-scoped pool (spawn once
  per `fit_alpha`); the fixed block order must survive so results stay bit-identical.
- **O5 — per-problem parameter setup is redone for every pair.** `Aligner::set_problem`
  converts the substitution block to float32 per problem (`blkT_storage_`), and the
  scaled soft path exponentiates its weights per problem. The batch now owns
  deduplicated params copies per segment (`params_own_`, scan fix B3) — the natural
  place to cache the converted block / weights, invalidated by `set_params()`. Matters
  for many short protein pairs; measure the setup share first.
- **O2 remainder — cgroup CPU quotas.** `default_thread_count()` now respects the
  affinity mask (`allowed_cpus()`), but not a container's `cpu.max` quota. One file read
  per process; mind cgroup v1 vs v2.

Also open from the same work:
- **Verify the unified affine walk (`walk_affine`, S3) on AVX-512.** NEON is done:
  spot, 2026-10-09, candidate `e0e434b`, 1.6M scalar/NEON comparison cases against
  the six old walkers, zero differences. Solace is still unreachable. The harness
  compiles the old `aligner.hpp` (from `5d97c38`) inside
  a namespace next to the new one — copy `aligner_simd.hpp` alongside it under another
  name with different content, or GCC's `#pragma once` (content + mtime) skips it.
- **Release notes: B3 changes behaviour — DOCUMENTED in `docs/api.md`.** Batches and
  pairs own a copy of their params:
  an in-place change (`*=`, the gap/matrix setters) no longer reaches them — call
  `set_params()` — and the Python side no longer keeps the params object alive.
  DiscrimAlign is unaffected (it builds fresh params and calls `set_params()`).

## Tracks (parameter sets per row of A): what is left

Tracks landed on branch `tracks` (2026-10-11; see AGENTS.md, "Tracks").  Deferred:

- **Glocal mode** (global in A, local in B: free leading and trailing gaps along B) —
  PosimiR's second DP mode.  MERGED 2026-11-04 (#24, `36e9b35`), begun 2026-11-01 as a third
  `AlignMode` (AGENTS.md "Glocal mode"): the scalar fills, both tracebacks, the log-space
  soft path, the batch and streaming surfaces and the Python functions are in and tested
  against an exhaustive oracle.  Since then: the leveled striped / score / pointer
  kernels, the inter-pair hard, score-only, banded and soft fills, the scaled soft
  kernels, the row kernels and Hirschberg (2026-11-03), Grid (2026-11-05).
  Then PosimiR's backend can switch from the emulation to `mode="glocal"`.
- **Tracked linear batches cost 1.13-1.28x untracked per step on AVX2 after
  `perf/tracked-linear`** (2026-12-24, nighthaven, 100k Manakov pairs, K = 25: was
  1.16-1.43x; cudak sse4 1.04-1.23x, was 1.10-1.32x, double glocal trackedK 1.31
  unchanged; AGENTS
  "The tracked linear cost, cut"): the entry replay, the uint16 walk sink, the row
  compaction and the fused setup.  Left: (1) wg still replays ~2000 instructions a pair
  against a dense untracked add; (2) double glocal trackedK's profile build (22 distinct
  rows, K's cost, not the tracked path's); (3) the per-row penalty loads in the fills and
  `tracked_lanes_`; (4) tracked AFFINE steps read 1.01-1.03 of main's time on AVX2 after
  the branch (the uint16 walk sink or `scale_counts_`, which serve affine too): not traced.
  Not yet timed on AVX-512 / NEON (solace, spot).
- **Python track lists** are now read into one flat buffer (exact ints directly; 2026-12-24,
  cudak: construction 55-57 -> 44-46 ms per 100k pairs, flat `uint16` arrays 28, untracked
  26).  The flat input (since 2026-10-12) remains the fast path; what is left of the list
  form is Python's per-element int reads.
- **Track storage is per pair** (2 B per residue, both tracks).  PosimiR's tracks are a
  function of the miRNA's length (0, 1, 2, ...): interning identical tracks would make
  them free.  Not needed yet (≈ 90 B per Manakov pair).
- **Tracked soft batches store a per-row record per pair**: `len(A) * n + 4 * (len(A)+1)`
  doubles (≈ 1.4 KB per Manakov pair, ≈ 3.6 GB for 2.5 M).  Inherent when every row has
  its own set; `align()` (streaming) stores nothing.  Hard gradients are paths (≈ 30 B).
- **Tracked affine global is 1.16-1.27x untracked, soft 1.18-1.34x** (100k Manakov
  pairs, K = 25; profile, what was done and tried: AGENTS.md, "Tracks", Performance).
- **Stored counts (`track_storage="counts"`) cost memory**: 120-370 B a pair after a fill
  (100k Manakov pairs: 12-37 MB) against ~35 B for a path; for 2.5 M pairs, 0.3-0.9 GB.
  The buffers grow by doubling (the 12-thread figures are ~1.5x the 1-thread ones):
  sizing each writer from the last generation's use, or one shrink after a fill, would
  cut that.  Keys and counts fit 16 bits each for every PosimiR shape (one word an
  entry already).  Paths stay the default; counts win 5-15% on linear, are +-4% on affine.
- **`linear-guide-walk` (from `main`)**: the untracked linear batch walked each
  traceback twice (gradient, then guide); one walk: -11 to -37% on linear sg,
  bit-identical.  Also there: inter-pair rows built in registers (only the vectors
  `inter_sub` reads).  To merge into `main` separately; `tracks` then rebases.
- **Untracked guide-banded iterations at 1 thread are 3-5% slower than on `main`** (+1%
  instructions, kernels identical; spread over lane setup and `set_problem`, layout
  sensitive).  12 threads: 1.01.
- **Tracked Hirschberg builds each row's profile as it sweeps** (no shared profile): one
  gather per cell.  A compact profile per block would help when rows share sets.

## Persistent worker pool (PR #47, branch `proto/thread-pool`): held back (2026-11-10)

Multi-threaded calls run on a process-wide pool of persistent workers instead of
spawning and joining threads per call (`run_workers_guarded`, `parallel.hpp`). Tested
(full suite, ThreadSanitizer on a micro-test, fork, nested and concurrent calls,
bit-identical to spawn) but held back by the owner; return to it much later.

Measured on wloczykij (sse4, instruction counts; no wall clock yet): miRNA int16 hard,
16 pairs at 4-16 threads: kernel instructions 15k vs 55k, CPU 80 vs 180-210 us, but
user instructions +6 % (the caller's wait spin); 256 pairs at 16 threads: kernel 186k
vs 1155k, CPU 1146 vs 2007 us; 4000 pairs: no difference.

Open before it can go in:
- Address space: each long-lived worker keeps a glibc malloc arena (a 64 MB virtual
  reservation) and its 8 MB stack. 63 workers + numpy's threads took the process from
  4.3 to 7.6 GB of virtual memory (RSS +3 MB). Harmless without a limit, but under
  `ulimit -v` / RLIMIT_AS (some HPC schedulers) allocations fail. Options: document
  (`NWGRAD_THREAD_POOL=0`, `MALLOC_ARENA_MAX`), smaller worker stacks, or skip the
  pool when an address-space limit is set. `mallopt` from a library is not an option
  (it changes malloc for the whole process).
- The +6 % user instructions on small calls: measure wall clock on nighthaven,
  solace and spot (pool vs `NWGRAD_THREAD_POOL=0` vs main) before deciding.
- Windows: no fork handler; the path is untested at runtime there.

## The adaptive band: what is left (branch `proto/adaptive-band`, 2026-12-17; AGENTS "The adaptive band")

- **Levels timed after the branch (the merge, 2026-12-17).** AVX-512 (solace): fuzz_band
  2000 batches at sse2..avx512, 0 differences; the fleet's lost cells and all 790 cells in
  `rebench1215/solace-*abd.jsonl`.  NEON (spot under macOS, Homebrew gcc 16): band 0
  against 1 on every Global fleet cell, DNA 1.8-9.6x at one thread, protein 1.00; on by
  default since (`kBandModeDefault`).  Left: the 8-thread protein cells read 0.92-1.01
  with a game running beside them -- re-read on a quiet spot, and under Fedora (the
  wheel's gcc 14).
- **The narrow-band rows (AGENTS, "The band kernel's narrow rows") are on for AVX2 only.**
  To time when the laptops are back: AVX-512 (16 / 32 lanes: a probe row is one or two
  vectors; the int16 window there is `vpermt2w`) and NEON (`ext`), each with
  `NWGRAD_BAND_ROWS=1` against `2` in one build, close pairs L400-L5000 (score and path)
  plus a wide band. Also open: why the grid rows lose at 128 bits on x86 (sse4 L5000
  linear 1.25: nine vectors a row, and `palignr` is one instruction) and on AVX2 double
  lanes; and the row's remaining bookkeeping (~25 scalar instructions a steady row).
- **Batches route float32 score-only pairs to the inter-pair score kernel first** (no cap
  for float32 on AVX2), so Global L500-L1000 affine float32 pairs never reach the tier,
  where L3000 gained 4.6-18x.  The planner would have to hold band candidates out of the
  shared groups, and it cannot know which pairs are related: a probe per pair, or the
  predictor's verdict per batch.
- **Paths under a splitting Hirschberg** (`auto` affine Global past the pointer budget,
  float32's `hirschberg_pmax`) keep their fill: another tie-break, and at float32 another
  score.  A band Hirschberg, or `auto` preferring the band's Pointers-class path, is a
  decision about results, not speed.
- **The code table is a byte a band cell.**  With several workers and a table past the
  cache the path fill is bound by memory bandwidth; since 2026-12-25 the band's share is
  capped per type and worker count and the codes are stream-stored (AGENTS.md, "Band paths
  with several workers"; one host, AVX2).  Still open: two bits a cell for linear gaps (two
  compare masks a vector: a quarter of the traffic, which would lift the linear caps of
  17-24 %), stream stores for 4-lane kernels (double at AVX2: erratic, 0.60-1.35), the caps
  on AVX-512 / NEON / a NUMA host, and 2 workers (assumed uncapped).
- **Looked-up scores** (more than 8 letters in A, a general matrix: protein) run 3-5x
  slower a band cell than compared codes; capped at 20 % of the table.  A gather on AVX2 /
  AVX-512, or a profile blend past 8 letters, is unmeasured.
- **The bound is the simple one** (per-residue best scores, one excursion): the fixtures'
  16 % divergence needs 25-40 % of the table.  A bound from the band's own edge values
  cannot beat it at an early exit; a seed heuristic could.
- Local, glocal and the semi-global ends have no band.  The caps (`band_max_pct` and its
  two factors, `band_min_len` 300) come from nighthaven alone (wloczykij only confirmed them).


## The unit-cost tier: what is left (branch `perf/bitpar-unit`, 2026-12-24; AGENTS.md "The unit-cost tier")

- **Small calls at many threads: 60-80 us a started thread on wloczykij** (2026-12-29).
  A 4 M-cell batch cost ~1 ms at 16 threads and ~3 ms at 32, whatever filled it. Since
  answered by the start tree (#106) and the sized worker count (#107). That was NOT the
  whole of the loss map's 32-thread unit-cost cells, as this note first claimed: with both
  in, DNA L100 Global linear paths at 32 threads were still 2.3x behind WFA2 on a 300 M-cell
  batch. The rest was false sharing between workers that claimed one pair at a time, and
  a worker count that took the tier's cells for a fill's (#108).

- **AVX-512 (solace) and NEON (spot) are untimed**; the vector pass there is compiled and, for
  NEON, not yet run at all (no aarch64 host was up).  Run `ctest -R bitpar`-equivalent
  (`nwgrad_tests "[bitpar]"`), `tools/fuzz_band.py` and the fleet's DNA linear Global cells.
- Short pairs (DNA L100 paths, where WFA2 leads 1.2-1.4x): under the tier's floor.  An
  inter-pair bit-parallel kernel (pairs in lanes) is the way there.
- The floors (`kUnitMinLen`) are AVX2's; SSE4 (wloczykij), AVX-512 and NEON unmeasured.
- `test_int16p.py::test_default_takes_what_the_a_priori_bound_refuses` fails when run after
  `test_adaptive_band.py` under `NWGRAD_BAND=2`, on main 7e730dc too (the int16 tier's
  per-thread predictor carries a rate over; no wrong result).  The test should reset or
  defeat the predictor.
- Local / semi-global ends, and weights beyond `2 (M - X) == 2 G + M` (a mismatch at twice the
  gap or more is the indel / LCS distance, also bit-parallel).
- **The band's signed zero** (found by fuzz_band, older than the tier): match 0, mismatch -0.0,
  gaps 0, float32 linear, grid: the band returns -0.0 where the full fill returns +0.0
  (seed 202, batch 3021 of the fuzzer at 5ede109).


## Thread counts above the physical cores (2026-12-25; AGENTS.md "Shared-fill budgets by thread count")

- **Cells that are slower at 12 threads than at 6 on nighthaven with the same route**: own
  fills of protein L500 integer hard / path (1.25-1.46x), soft protein L300 double (1.56x)
  and L500 float32 (1.91x), protein L500 double score (1.18x), DNA L1000 float32 Local score
  (1.24x).  Two threads share a core's L1 / L2 and the fill is cache-bound.  A user passing
  `n_threads=os.cpu_count()` gets these.  Options, all the owner's to choose: run at most
  one worker a physical core for calls whose pairs are past some working-set size (an
  explicit count would then be a ceiling, not a promise); or only document it.
- **The default (`n_threads=0`) could take logical cores for cache-resident batches**: 12
  threads / 6 on the same build, 0.76-0.95 on miRNA, protein L100-L300 hard / path / score
  and DNA L100 score.  The heuristic above in this file ("Default thread count") still
  describes it; the losses in the previous item are what it must avoid.
- **Most of that branch's budgets are AVX2's**: `kSmallI16GroupKb`, the one-thread Global
  floor and the linear cell caps (`linear_small_cells`) are off on SSE, AVX-512 and NEON;
  the int64 narrow-group cap exists for AVX2 and SSE only.  The int64 mechanism (group at
  int32 lanes, own fill at int16) holds at every level, so AVX-512 and NEON very likely
  share the fault: measure on solace and spot.
- **Piledriver, one thread, float pairs of L300-L500: the shared fill loses 1.4-2.0x to the
  own (Grid) fill** (wloczykij sse4, 2026-12-25: default / own DNA double L250 0.73, L300
  1.96, L400 1.90; float32 L300 1.44-1.56, L500 1.65-1.74; protein float32 L500 1.44-1.53).
  The cliff sits where W pairs' tables pass ~4 MB: that core's L2 (2 MB a module) and its
  share of L3.  The SSE table's one-thread budget (12 MiB) was fitted on Intel hosts forced
  to sse4.  A budget from the machine's real cache sizes would fix it, and must survive VMs
  that lie about them (skynet reports a 960 MiB L3).
- **Linear cell caps, the two cells left** (nighthaven, 2026-12-25): int32 DNA at L300 with 6
  threads (default / best 1.28-1.37: an int32-specific cap of ~105000 cells for its int16-lane
  groups would take it), and the integers past L700 with one thread (the shared fill still
  wins 0.45-0.67 at L700; sweep further before moving the 16 MiB floor).


## NEON shared-fill budgets with several threads (seen on spot 2026-12-25, half an hour)

`perf/avx512-routing` fixed what one sweep could place (int64 narrow groups, linear floats).
Left, from the 4-thread sweep (AGENTS "AVX-512 and NEON shared-fill budgets"): affine double
leaves the shared fill at L300 where it still wins (0.69-0.75; default 1.34-1.44 off), DNA
Local int16 / int32 likewise (1.18-1.30 off), and linear int16 / int32 go own at L500 with 4
threads (1.33-1.93 off). Needs L260-L400 in finer steps at 4 and 8 threads, and an 8-thread
run (4P + 4E cores): one `smt5.py` / `smt7.py` pass each, ~10 minutes of spot.

## AVX-512: a Grid floor for linear double only (measured 2026-12-25, not taken)

solace, own fills, Grid / Pointers: linear double L400 0.84-0.92, L500 0.76-0.88 (1 and 8
threads); every other type and gap model loses or ties below `hb_cutoff` (simd_levels.hpp,
at `grid_float_min_rows`). Taking it needs the one-thread `grid_own` budget rule
(`kGridOwnGroupKb1`) kept off linear pairs at AVX-512: the shared linear fill wins there
through L500 (0.65-0.74). Worth 10-20 % on double linear batches of 400-512 residues with
several threads.

- **Float route on AArch64: float32 affine score-only past int16's regimes declines**
  (2026-12-26). The int32 fallback won on related protein (spot, M1: L3000 Local 1602 ->
  2329, L6000 Glocal 1370 -> 2310, 1.2-1.7x) and lost on long DNA (0.82-0.96 from L5000)
  and unrelated protein (L3000 Local 0.78), so it is off for that case. A predictor (the
  float kernel's lazy-F rounds, or the last pair's score density) could take the related
  cells back; so could a proving int16 kernel that pays on NEON, which today's does not.

- **Float narrowing: what is left** (2026-12-26, AGENTS.md "Float narrowing"). (1) AArch64: done
  (table fills 2026-12-27, score-only 2026-12-29 once the narrowed linear score kernel
  there was the one-row one). (2) Done (`float_score_narrow_`, 2026-12-27). (3) The
  streaming `align()` has no narrow groups (as for the integer classes). (4) The integer
  classes' linear `auto` past hb_cutoff loses 2-4 % to the float route's int16-lane Grid
  (L1000: 5128 against 5321): int32 linear `auto` could take that Grid too. (5) AVX-512,
  float32 protein ~L100 affine Local paths: 0.95 of the unnarrowed shared fill at 1 thread
  (solace; L80 1.20, L120 1.14): one length, ungated; and double DNA L600 linear Global paths 0.93 at 1
  thread there (1.00 at 8), cause not looked for. Long affine Local pairs on AVX-512 are not
  narrowed at all (float32 past hb_cutoff, double past 1500 rows): an int16 Local fill with
  dense codes, or Grid tuned for 32 lanes, would be needed to gain there. (6) **Few groups, many threads**: a
  small batch of long pairs in int16 groups gives the workers fewer tasks than pairs -- DNA
  L600 linear Global score-only, 120 pairs, 6 threads on nighthaven: 0.76 of the float
  batch's own scores (1.10 at 1 thread). True of the integer classes since they had groups;
  `inter_plan_cut` split only GATED groups by a thread's share. DONE 2026-12-27 for groups
  past one thread's share, with the groups taken longest first (AGENTS.md "Integer Global
  score plans"); left: batches whose groups are each UNDER a share but too few for the
  threads (20 groups on 6 threads, +-10 % L500: 0.91-0.92 of own-fill tasks) -- demoting the
  remainder groups, or work stealing inside a group, would be the next step; and at 12
  threads on 6 cores a uniform batch of six groups is cut where it should stay (0.77-0.81
  at L300 n = 96; a share by physical cores fixed that and cost the mixed batches more). (7) The band-first rule
  (AGENTS.md "Float narrowing, second round"): 5 %-divergent affine pairs at ~L320 run the
  band at 0.89-0.90 of the int16 groups (a share bound that tightens under ~L400 would fix
  it); the integer classes took the rule the same day (AGENTS.md "Integer Global score
  plans"), which leaves (Local was swept and its cap confirmed): the streaming `align()` plan (no integer band probe, the traceback rule kept);
  AVX-512's int32 groups: linear Global capped at 250000 cells on 2026-12-27 (shared /
  own 0.46-0.57 from L800 before); affine reads 0.93-1.06 either way at one thread with the
  traceback rule still standing in for a cap past 512 rows; Local and Glocal unswept; the group cut assumes a group's lanes outrun its pairs' own fills by ~1.4x (AVX2); at
  AVX-512's 32 int16 lanes the ratio is larger on short unrelated pairs, and three groups of
  uniform L300 pairs cut at 8-16 threads run at 0.52-0.70 of the groups left whole -- a
  per-level ratio (cut only when threads / groups exceeds it) would spare them;
  AVX-512 Glocal linear int32 pairs past int16's reach sit in int32
  groups at 15500 in every build (no band there); the AVX2 int16 Global linear cap (600000)
  gives up 12-16 % on UNRELATED pairs at L800-L1000 on one thread to gain on related ones
  -- a cap that knew the pairs' divergence (the band probe's verdict) would keep both;
  AVX-512's int16 Global linear cap is unswept on ragged batches (its old default read
  0.75 / 0.62 of the better arm at 8 threads, int16 / int32, before the scheduling rule);
  AVX-512's bounds (0.095 /
  0.095) come from a model fitted to one sweep made with AVX2's bounds, not from a sweep
  of the band's share itself as AVX2's do.

- **float score plans, what the 2026-12-27 sweep left** (`perf/float-score-caps`): double's
  small-alphabet caps: measured on AVX2 the same day, one hole, not expressible as a cap --
  affine, unrelated, non-integral: the 4-lane groups lose at L200-L800 (0.90 falling to
  0.66) and win again from L1000 (1.15-1.31), where the own kernel's six double rows leave
  the L1; a window rule, or the own kernel's row count, would fix it. AVX-512 unmeasured; Local and Glocal likewise; SSE and NEON
  likewise. The plan's band probe runs on the calling thread: at 8+ threads and few long
  pairs it is a visible share of the call (AVX-512 affine L1500, 64 pairs: a quarter) --
  cache its fills' results, or probe inside the workers.
- **AArch64, from the 2026-12-27 session on spot** (numbers in AGENTS.md): (1) the band
  loses on double linear Global scores at L300-L500 (0.88-0.93 of band off) and nowhere
  else. (2) The float
  narrow route for score-only calls: find why linear L150-L300 reads 0.75-0.88 with it on
  (`nprobe.py`-style: default vs striped, NWGRAD_FLOAT_NARROW 0 / 1).  Read from the code
  afterwards, untested: `float_score_narrow_` hands a linear pair to the int32 class's
  `narrow_score_`, which on AArch64 still sets `job.linear = lin && score_linear_env()`,
  i.e. the zero-open AFFINE kernel (x86 took the one-row kernel on 2026-12-26: 0.79-0.86
  there too).  The numbers fit: narrowed own = 0.75-0.77 of the float route's own at
  L150-L300, affine never lost.  So either give AArch64 the one-row kernel in
  `narrow_score_` (its int16 skip window, n 81-104, was measured against the affine route
  and needs re-reading), or keep `float_score_narrow_` off for linear there; then turn
  `nw_float_narrow_rows_on` on. (3) Integral-parameter
  float32 score-only batches: the own fill beats the 4-lane float groups from L60 (0.28-0.39
  at L200-L300); (2) would answer it. (4) int64 with wide parameters gained 1.36-1.43 from the
  band's int32 lanes there; nothing else moved against main.
- **After the two-layout inter-pair affine fill** (AGENTS.md, "Two layouts for the
  inter-pair affine fill", 2026-12-28; one table inside the cache, which ended the
  two-state launches of the short affine path and gradient cells on nighthaven, three
  staggered tables past it):
  - **Re-measure the shared-fill gates inside the cache.** The budgets were set against the
    three-table fill.  `tools/gate_sweep_paths.py` on the new build (nighthaven AVX2, affine
    paths, default against the better of shared-with-no-budget and own):
    - one thread, DNA Global: the shared fill is 1.27-1.30 of the own fill at L160-L200 and
      1.04 at L250-L300 (0.94-0.95 at L400), while int16 groups stop at 2560 KiB
      (`kSmallI16GroupKb`, the one-thread Global rule in `inter_pair_fits`) and floating
      pairs leave at 150 / 200 rows because their own fill is Grid (`grid_float_min_rows`
      through `hb_splits` in `inter_eligible_`): the default loses 1.07-1.29 there.  The
      Grid floor also decides own Pointers against own Grid, so planning needs a floor of
      its own.
    - 6 threads, DNA Global L150-L170: the budget still shares part of the pairs where the
      own fill wins (default 1.13-1.31 from the better arm; main the same); protein
      Global L110-L120: shared wins 1.04-1.15 and the budget ends at ~L112.
    - 12 threads (two a core), DNA L110-L130: the 9/16 budget shares 90 / 49 / 11 % of the
      pairs where the own fill wins (default 1.06-1.49; main the same).
  - **The layout rule on AVX-512 and NEON**: `NWGRAD_INTER_ONE_TABLE=0` / `2` against the
    default on solace and spot, 1 thread and all, L60-L300 (AVX-512 takes AVX2's rule
    unmeasured; AArch64 keeps three tables, now staggered: is one table a win on the M1,
    and is the stagger neutral?).  `kOneTableTotalBytes` (9 MiB) is half of nighthaven's
    L3; a host with another L3 a core wants its own, and a rule that knew the batch's
    largest group could come closer to the cliff than a fixed margin does.
  - The other three-table writers were checked and have no two states on Alder Lake (12
    launches each, nighthaven: the striped Scores kernel as int16 `auto`'s own fill, Global
    L100 3523-3602, Local L150 3339-3366, Global L250 5585-5736; `traceback="scores"`
    float32 Global L100 1336-1358, double Local L150 916-931).  Their rows are a pair's, a
    few hundred bytes to a few KB, not W pairs'.  The row-wise banded kernel: not measured.
  - **Why the L1 prefetcher stops** on Alder Lake when three streams are written in
    lockstep at one page offset, for the life of a process or until some system call, is
    not known (its tables are indexed by instruction address and shared with the kernel;
    reading MSR 0x1A4 in both states needs root).  The one remaining sign of it: at L300,
    where a group's table is past the L2, one launch in eight still reads 10 % low.
  - **Piledriver: the own linear fill halves at L255-L256** (found beside this work,
    wloczykij, sse4, exact lengths, Global paths, Mcell/s: int16 L250 3175, L254 2945, L255
    1760, L256 1725, L260 2690; float32 the same).  A row of the striped H table is 4096 B
    there; `table_spread()` pads that stride on a narrow L1, so either the padding is not
    reaching this fill or the walk is the one that suffers.  Not looked into.
  - Dropped on the way, kept as local branches: a software prefetch of the three tables'
    rows (`perf/inter-prefetch`) and of the one table's store stream
    (`proto/one-table-pf`).
- **Huge pages for the inter-pair tables** (prototype, branch `proto/hugepage-small`,
  `NWGRAD_HUGEPAGE=1 NWGRAD_HUGEPAGE_MIN_KB=128`): the same cell's fast state 5000 -> 5340
  (+6.5 %; a heap on huge pages via glibc tunables: 5540).  Load STLB hits are 4e7 a run
  there.  Costs 2 MiB a table a worker as written (one arena for the three tables would be
  2 MiB a worker); not measured at many threads, where the hint once cost Pointers 1.3-1.9x.
- **The score-only schedule model** (branch `perf/score-plan-sched`, prototype, not merged):
  +2-3 % over the share rule on AVX2 (remainder batches +7-18 %), but 0.90 on AVX-512 ragged
  float32 batches (worst 0.31): it assumes a group beats its pairs' own fills, and where a
  cap is wrong the share rule's cut was hiding that. Re-measure after the float caps.

## Streaming `align()` on many short pairs (2026-12-31)

- Score only, 4096 pairs of 50 residues: streaming is 2.9-4.7x a stored batch's time at
  6-32 threads, and 2.9x at one thread (100k miRNA pairs, int16: 220 against 77 ns a
  pair). Per call it encodes every sequence, sorts and plans, and sets up each lane; the
  stored batch does that once. Profile first (AGENTS.md, "Streaming `align()`: the stored
  plan's score gate and cuts").

## After the start tree (2026-12-29)

- **The sized worker count's blind spots** (2026-12-29): `parallel_for_c_` (cigars,
  `grads_into`) and the streaming `align()` still start n_threads; a call on part of a
  batch is sized by the whole batch; the cost units (1 / 2 / 10 for score / tables / soft)
  are three numbers for what the fills really cost (a banded step, a tracked batch and
  float32 against double soft all differ). The constant (50k cells a thread) is
  nighthaven's; wloczykij's own is 100-150k (a per-host constant, e.g. from timing the
  first call's thread starts, would give it another ~10 %); solace and spot are unmeasured.
- **The `Work` lease of a fresh worker**: what a started thread does before its first cell
  (lease, buffers) was not separated from the start cost here.

## Soft caps after the pooled scratch (2026-12-31)

- AVX2's soft caps now scale with cores / threads (AGENTS.md, "The shared soft pass's
  scratch is pooled"). SSE4, AVX-512 and NEON keep per-thread caps: sweep them with
  `p_softcap.py`'s method (caps off, 3e7 cells a call, 3 thread counts) and see whether
  the same total-budget cliff is there.
- DNA float32 soft crosses one length later than the cap (shared / own 0.6-0.75 one step
  past it at 3-6 threads): a small-alphabet float32 soft cap would take it.

## After the chunked claims (2026-12-30)

- **False sharing elsewhere in the flat arrays.** The claims fix own-fill pairs in three
  schedulers. Not looked at: the banded calls (`banded_grad_*`, one pair a claim still),
  the streaming `align()`, group tasks (a group's W pairs are scattered over the arrays by
  the plan's sort, so two workers' groups can still share lines of `flags_` / `scores_`),
  and `weighted_grad`'s blocks. `perf c2c` on wloczykij would show which lines.
- **The worker count still counts cells, not time.** Unit-cost batches now have a cost
  model of their own (`kTierUnit`, `kTierPow`: min(0.25 c, 8 c^(5/8)) a pair, fitted on
  10 %-substituted pairs; pairs far apart cost the tier more, unmeasured);
  the other fast paths do not weigh less than a fill: the int8 / int16
  score tiers, the adaptive band (a few per cent of the table), inter-pair groups at 32
  lanes. Each makes a call cheaper than its cells say and so over-threads small calls,
  most on wloczykij, whose thread starts cost twice nighthaven's. A per-host constant
  (time the first call's thread starts) and a per-route weight are the fix.

## After the worker pool (2026-12-30)

- **One constant for two hosts.** `kPoolCells` = 5000 is the best single value, but
  wloczykij at 32 threads wakes all 32 for a 4 M-cell hard call of ~30 group tasks and
  runs it at 3164-3609 Mcell/s where 8 threads give 5565-5947. Waking is not free there
  (remote nodes); a wake cost timed once per process would set the constant per host.
- **No spinning.** A worker blocks on its condition variable between calls. In a
  training loop (calls back to back) a short bounded spin before blocking would save the
  futex wake (~5-50 us a worker); not tried, because a spinning pool takes cores from
  the caller's other threads.
- **Concurrent calls do not share the pool.** The second of two overlapping calls starts
  its own threads. A per-call slice of the pool would serve both; nothing asks for it
  yet (the bindings hold the GIL through a call).
- **Worker placement.** Parked workers wake where the scheduler puts them; nothing pins
  them or keeps a worker's `Work` buffers on its node. wloczykij showed no NUMA effect on
  the unit-cost calls (numactl bindings changed nothing), fills past L2 not measured.

- **Soft gates, left from the 2026-12-30 sweep** (AGENTS.md, "Protein in 16-bit lanes"):
  (1) AVX2, 12 threads on 6 cores, soft linear from L230 and float32 soft affine L180-L300:
  the default arm runs 1.11-1.20 behind the own arm though both should be own passes;
  (2) AVX2, 6 threads, float32 soft linear Local L160-L200: the default is 1.11-1.12 behind
  the shared arm; (3) the soft caps on SSE were swept to L160 only, and AVX-512 / NEON not
  at all since the float32 pass; (4) the shared soft budget is one value for double and
  float32, whose crossovers differ (AVX2, 6 threads: L160 float32 0.92, double 1.2).
- **The worker pool on machines with many cache domains** (AGENTS.md, "threads created at
  their first wake"): (1) the occasional slow state at 8 threads on wloczykij (1.25x for
  calls on end, pooled processes only) is unexplained; (2) the sized worker count should
  know the number of tasks (L130, 4M cells, ~30 groups: 32 threads 1.67x slower than 8);
  (3) nothing with several cache domains per socket (Zen) has been measured at all.
- **An int8 table fill for short pairs' paths** (AGENTS.md, "The unit-cost tier's path
  walk"): DNA L100 paths on AVX2 spend 2.4x the int8 score kernel's time in the int16
  table fill. Needs the kernel (small alphabets, linear first), a walk over the int8
  table, and a proof that a saturated neighbour cannot pass the walk's equality test.
- **NEON gates left from the 2026-12-31 sweep** (AGENTS.md, "NEON: protein score caps"):
  (1) soft caps: verify `perf/neon-soft-caps` (7 MiB / 13 MiB / 165000 cells) on spot,
  with an 8-thread sweep (4 efficiency cores, never measured); (2) the int32-row score
  caps' four-thread sweep; (3) hard affine Local with several threads past L300.

## Few groups for the threads (2026-12-31)

- The streaming `align()` has no few-groups rule (its groups are built per call in
  `stream_inter_loop_`): a small streaming batch at several threads still runs as a few
  shared groups.
- The rule's f (shared / own speed) is four guessed numbers (`inter_few_groups_f`);
  AVX-512 and NEON untimed.



- **Rolling rows in place, the rest** (after `perf/score-rows`, 2026-12-31): the Hirschberg
  sweeps / scans and the three-state score kernel still swap two row sets; the integer D/X
  rolled form (AArch64) too -- time it on the M1 (128 KB L1D: ledge near L5000). (The float score caps: done,
  `perf/score-row-caps`.)
- **Score gate, the integer lanes by shape** (2026-12-31): int16 / int32 small-alphabet
  score caps were measured on L x L and 22 x L like the float ones were.  One sign that
  they are stale too: float batches with integral parameters (which run int16 groups),
  Local, 200 x 500-1000: the shared kernel wins 1.1-1.4x and the default takes the own
  fill.  Sweep int16 / int32 over 22 / 48 / 100 / 200 x L and fit a row-length rule as for
  the float lanes (`score_row_cap`).  And AVX-512 / NEON for both.

- **Linear Grid, the scalar base block** (2026-12-31): `grid_base_linear` is scalar, and the
  blocks on the path are 2 / kGridK of each level's cells.  With 32 x 32 base blocks the
  share is small from ~1030 rows, but 520-1000 rows still fill 6 % of the table scalar
  (16 x 16 blocks or 64 lines gain integers 1.06-1.19 there and cost floats 0.84-0.97).  A
  striped linear base block (as `grid_base_striped` for affine) is the real fix.  Also:
  non-narrowable int32 / int64 below hb_cutoff never take Grid (`grid_ok_`: floats have a
  floor of their own); Grid wins there from ~300 rows (1.1-1.5x at 300-500, affine).
- **Integer score gate, what is left** (2026-12-31, after `perf/ragged-mask`): (1) m x L
  shapes with m <= 48 lose in the shared kernel from 500 columns at SSE4 (0.81-0.92) and
  s22 x 1000 on AVX2 is the other way (shared 1.14, routed own): a row-length rule for the
  integer types, as `score_row_cap` for the floats; (2) AVX2 linear squares at L850-L1000
  still favour the shared kernel (1.08-1.2) past the 600000 cap, which stands for the mixed
  batch at L1000 (0.59 at 6 threads); (3) AVX-512 (no cap) and NEON (17000) were not re-swept
  with the cheaper ragged mask; (4) at 6 threads int16 affine squares of L200-L300 read
  0.85-0.87 of the shared arm although inside the cap: something else routes them
  (the plan's share-of-a-thread rule?), not looked into.

- **The Local proving kernels, what is left** (2027-01-01, AGENTS "The Local proving
  kernels"): (1) DONE on AVX2 the same day (Local affine rows of 1500 columns or more take
  the scan first, every integer type); left: the same question at 32 lanes (AVX-512) and on
  NEON, unmeasured; at 8 lanes (Piledriver sse4) the scan loses.  (2) The
  scan's `X - ge_b` stays saturating; in Local X >= -(go_b + ge_b), so it is plain whenever
  go_b + 2 ge_b <= 32768 (a per-problem flag, untried).  (3) AVX-512 and NEON untimed for
  this change (the tiers are off on AArch64).  (4) The same port count applies to the
  saturating int16 D/X score kernel and the inter-pair int8 kernel in Local: unexamined.
- **The shared soft pass by rows, what is left** (2027-01-01, AGENTS "The shared float32
  soft pass over protein, by rows"): (1) AVX-512 and NEON are off, unmeasured: time
  `p_softab.py`-style off / on there (16 float lanes should favour it; on the M1 gcc may
  build the transposes lane by lane).  (2) Groups under 64 rows and every double group keep
  the cell-by-cell loops: the profile alone (without the per-letter posterior rows) might pay
  from ~30 rows, untried.  (3) The posterior rows accumulate in double because a lane's
  factor can leave float32's range; a per-lane exponent would let them stay float32 and skip
  the convert (15 % of the kernel at L60).
- **Gather caps after the by-letter profile, what is left** (2026-12-31,
  `perf/inter-profile-shuffle`): (1) AVX-512 and NEON were not re-swept (solace and spot
  away): their caps for alphabets over 8 letters are now too low (`p_gsw.py`-style sweep:
  every cap off / own / default in one process; the linear caps can be lifted by override
  since this branch); SSE2 likewise.  (2) Hard LINEAR fills of int16 lanes still win at
  L250-L300 (1.07-1.7x) where the table byte budget (`group_kb`, set for the affine fill's
  three tables) stops them: a budget of its own for the one-table linear fill.  (3) The
  SSE4 int32-lane score caps follow Piledriver; nighthaven as sse4 still gains 1.05-1.18 at
  L150-L300 beyond them.  (4) At 6 threads, L40 int16 hard Global groups read 0.88-0.89 of
  the own fills on both levels (shared wins 1.4-1.8x at 1 thread): scaling of very short
  groups, not looked into.  (5) The AVX-512 lookups still copy the row into a table before
  loading it (the stall that cost the int16 lookup 20 % at AVX2); DNA rows (under 16
  symbols) keep the byte loop.  (6) The own striped profile builds a row for every letter
  of the alphabet (24 for BLOSUM62) though A uses at most 20.

## The proving int16 Grid, what is left (2027-01-01)

Every mode and both gap models now (AGENTS.md, "The proving int16 Grid").  (1) AVX-512 (its
int16 Grid lost to int32's at 32 lanes when last timed) and NEON: off, untimed.  (2) Pairs
whose values do not fit: Local scores past int16's top (protein from ~L9000), Global / Glocal
whose per-residue gain bound G plus the ramp passes it (protein past ~L5500): a rebased lane.
(3) The predictor keys on (m, n) only: two different pairs of the same dimensions in one
batch, one fitting and one not, share an entry.  (4) Global / Glocal's proof is checked only
after the whole walk (the score); a failing pair costs a full int16 Grid, not a quarter.
