# Changelog

User-facing changes per release. For 0.7.0 and earlier, see the
[GitHub releases](https://github.com/michalsta/nwgrad/releases).

## 0.8.0 (unreleased)

0.8.0 removes the API that 0.7.0 deprecated and adds integer DP types, glocal and
semi-global alignment, k-best alignments, CIGAR output, a faster exact traceback
(`"grid"`) and Windows wheels. Several defaults changed. Most of these changes leave
results bit for bit as they were, but some can move them slightly. Those are listed
under [Changed defaults](#changed-defaults-results-can-differ-from-07).

### Breaking changes

Migration guide: [docs/api.md, "Migrating to 0.8"](docs/api.md#migrating-to-08).

- **`SeqPairBatch.add_many()` is removed** (deprecated in 0.7.0). Give the pairs to the
  constructor: `SeqPairBatch(seqs_a, seqs_b, params, n_threads=..., gap_model=...,
  mode=..., grad_mode=..., tracks=...)`. A batch can no longer grow, and it holds one
  `params`, which `set_params()` replaces. For different params per pair, stack them
  (`AlignParams.stack([p0, p1, ...])`) and give each pair a constant track. The pairless
  `SeqPairBatch(n_threads, ...)` for streaming `align()` is unchanged.
- **The old `SeqPair` lifecycle is removed** (deprecated in 0.7.0). Every computation
  now publishes its gradient immediately
  ([table](docs/api.md#pair-api-removed-in-080)):

  | Removed | Use instead |
  |---|---|
  | `align_full()` | `align()` or `score_and_grad()` |
  | `realign_banded(bw)` | `banded_align(bw)` |
  | `compute_grad()` (on a pair) | read `grad` after `align()` / `banded_align()` |
  | `drop_dp()` | `drop_paths()` |
  | `dp_valid` | `stored_path_valid` |

- **`SeqPairBatch.compute_grad()` raises** if any pair's gradient has not been
  computed, as `weighted_grad()` already did. In 0.7 it could publish gradients that
  the old pair calls had held back.
- **C++:** `SeqPairBatchT::add_many()` and `BatchEngine::add_many()` are removed (the
  engine takes its pairs in its constructor), `BatchEngine::params(i)` / `kernel(i)`
  are now `params()` / `kernel()`, and `pair_api_compat.hpp` is gone.

### Changed defaults (results can differ from 0.7)

- **int16 Global `traceback="auto"` at 513-999 rows on AVX2 runs Grid** (it kept
  `hirschberg_pmax` below 1000 rows there). Scores are identical; where alignments tie the
  path is now `traceback="pointers"`' one. 1.16-1.85x on DNA, 1.38-1.58x on protein, and
  the adaptive band can now serve such pairs (to 3x).
- **int16 Global `traceback="auto"` on AVX-512 runs Pointers at 513-1299 rows and Grid
  from 1300** (it kept `hirschberg_pmax` below 2500 rows). Scores are identical; where
  alignments tie the path is now `traceback="pointers"`' one. 1.5-2.0x.
- **`traceback="auto"` now gives the exact optimum, Pointers' path, for affine
  alignments in float32 and float64.** Long pairs now run the new `"grid"` traceback
  (below). Local pairs of up to 2²⁵ cells (about 5800 × 5800) run as `"pointers"`,
  which is faster at that size. Previously, float32 used `"hirschberg_pmax"`, whose
  score could sit slightly below the optimum, and float64 global used `"hirschberg"`.
  As a result:
  - float32 scores may come out slightly higher (at the true optimum).
  - Where several alignments tie, you may get a different optimal path, and so a
    different hard gradient.
  - Local pairs within that size use up to 64 MiB of DP memory per thread. `"grid"`
    uses O(k·(m+n)), about 15 MB for 10,000 residues at float64.

  Tracked pairs, `kernel="scalar_fallback"` and negative gap opens keep the previous
  choice. `traceback="hirschberg"` still gives O(m+n) memory on request. Details:
  [tuning.md, "Traceback modes"](docs/tuning.md#traceback-modes).
- **The float32 classes run the soft (forward-backward) pass in float32**
  (`soft_precision="float32"`, the new default), above a size threshold set per CPU
  level. log Z and the expected counts are within about 1e-5 relative of the double
  pass. A pair that does not fit float32 reruns in double automatically. To get 0.7's
  arithmetic, set `soft_precision="double"` on the pair or batch. The `*Double` classes
  are unaffected.
- **The double soft pass flushes subnormals to zero.** Results stay within the tested
  tolerance of the log-space path (1e-11). Long pairs run 2–5× faster. To restore
  gradual underflow, set `NWGRAD_SOFT_DOUBLE_FTZ=0`.
- **Batches keep their per-thread DP buffers between calls** (up to `n_threads` of
  them), so training loops no longer re-allocate them every step. Memory stays
  allocated between calls. `drop_paths()` frees it.
- **The transparent-huge-page hint for DP tables is now opt-in** (`NWGRAD_HUGEPAGE=1`).
  It was on by default. With buffers reused, it measured up to 1.9× slower at 12
  threads and gained nothing at 1 thread.
- **Large per-pair soft problems checkpoint the forward pass.** When a pair's forward
  tables pass 4 MiB and the batch runs at least 4 threads, the pass keeps every k-th
  row and recomputes the rest during the backward pass. This uses far less memory and
  is faster when memory-bound (below).

### New features

- **Integer DP types.** `SeqPairInt16` / `Int32` / `Int64`, `SeqPairBatchInt16` /
  `Int32` / `Int64` and the `*_int16` / `_int32` / `_int64` functions, plus `_int8` /
  `*Int8` names (int16 with the parameters checked to fit a signed byte). They take
  integral parameters only, and every result equals the float64 one bit for bit.
  There is no soft path. A problem that could overflow raises `OverflowError` up
  front. int16 saturates past the quarter rule, which extends its reach to about
  2300 residues with BLOSUM62.
  [Scalar types](docs/api.md#scalar-types), [Integer types](docs/tuning.md#integer-types).
- **int8 score-only kernels.** Integer score-only calls first try 8-bit lanes where
  the result can be proven exact, and rerun wider otherwise, so scores never change.
  This is on by default for Local mode on x86 and off on ARM64. The batch inter-pair
  kernel has an int8 tier for alphabets of up to 8 letters and pairs up to 127 long.
  At the SSE2 level int16 and int32 batches skip the inter-pair int8 tier (it was 3.4-4.4x
  slower there than the int16 groups; SSE2 has no signed byte max or byte blend).
- **int16 score-only lanes for long integer problems.** A long int32 / int64 score-only
  problem that is past int16's up-front bound (BLOSUM62 from about 2300 residues, DNA
  at 10000) now runs in 16-bit lanes where the result can be proven exact afterwards,
  and reruns wider otherwise; long linear-gap rows take the same kernel at every integer
  type. Scores never change. Measured on AVX2: 2.3-2.8x on those problems (protein
  L3000, DNA L10000), 1.2-1.9x on linear gaps at L1000; on AVX-512 1.5-3.0x on the long
  problems. On by default on x86, off on ARM64 (mixed there); gate `score_int16`.
  Problems whose values leave the 16-bit range altogether (protein Global from about
  5800 residues, DNA from 16000, Local scores past 32767) run the same lanes with a
  moving base: every few dozen rows the row is shifted to keep its largest value under
  the top, and the result is again proven or rerun wider. AVX2, 1 thread: protein
  L6000-L20000 affine 2.1-2.8x (Global, Glocal, Local), long DNA Glocal / Local 2.3-2.5x,
  int64 linear 2.1-2.4x; 6 threads, protein L10000: 2.3-2.8x.
- **Integer speed for the float classes when the parameters are integers.** A float32 /
  double score-only problem whose substitution scores and gap parameters are all
  integers (BLOSUM62 with 11 + k, DNA +2 / -4) now runs the integer score kernels. The
  score is the floating kernel's bit for bit: its own arithmetic is exact on such
  problems, and the route declines where it would not be. AVX2, 1 thread, own fills:
  float32 1.8-4.6x, double 2.5-7.5x (protein and DNA, L300-L10000, Local /
  Glocal / protein Global). Long related Global pairs, which the adaptive band takes,
  run its integer lanes: there paths and hard gradients gain too (DNA L10000 affine path
  float32 8690 -> 16056, double 4236 -> 16066 Mcell/s; score double 5164 -> 34453).
  Paths and hard gradients elsewhere run the integer direction-code fills and Grid
  kernels, with the same alignments, ties included: own fills under `auto`, AVX2, 1
  thread, float32 1.0-2.3x, double 1.3-3.0x (protein L1000 affine Global 2029 -> 4015 /
  1438 -> 3959 Mcell/s). `NWGRAD_FLOAT_INT=0` turns it off.
- **Float batches with integer parameters run as integer batches do** (x86; off on ARM64
  until timed there). A float32 / double batch whose parameters are all integers forms the
  int16 groups of short pairs (with the int8 score tier in front) and hands its own fills to
  an integer aligner: the speeds of the integer classes, the floating results bit for bit.
  AVX2, 1 thread: short pairs score-only 3-5x in float32 and 6-9x in double (miRNA 22 x 50:
  4719 -> 15172 Mcell/s), paths and hard gradients 1.7x (float32) and 2.4x (double) in the
  median, up to 3.2x / 5.7x (protein L300 affine Global hard gradient 1702 -> 5322).
  `NWGRAD_FLOAT_NARROW=0` turns it off. A float pair's own score-only call does the same
  (protein L70-L300: throughput up 7-46 %); Global score-only DNA pairs first ask the
  adaptive band and take it when it covers a small share of the table.
  Local score-only calls also take the int8 tier (as the integer classes do): long
  unrelated pairs 1.6-2.9x over the route without it.
- The adaptive band's kernel on AVX2: narrow bands (close Global pairs of any length, the
  int16 / int32 / float32 lanes) run 1.07-1.27x faster, scores and paths alike. Results
  are unchanged.
- Integer batches, Global score-only DNA: close pairs run the adaptive band instead of an
  int16 group (to 2.1x), and affine pairs of 513 rows and more stay in the int16 groups
  (1.2-1.4x on divergent pairs, Global and Glocal). Linear-gap pairs past about 770
  residues run their own fills on AVX2 (the shared groups had fallen behind them: to 2.5x
  at 6 threads on related pairs; unrelated pairs of 800-1000 residues lose 12-16 % on one
  thread).
- AVX-512: int32 / int64 linear Global score-only batches whose parameters do not fit 16
  bits leave the shared int32 groups from about 500 residues (related pairs of 800-1500
  residues: 1.8-2.2x).
- int64 Global problems whose parameters do not fit 16 bits but fit 32 run the adaptive
  band in 32-bit lanes instead of 64-bit ones (related DNA pairs, linear score: 5.1-6.4x
  on AVX-512, 1.9-2.2x on AVX2). Results unchanged.
- float32 Global score-only batches of DNA-sized alphabets: the shared kernels' size caps
  re-measured with non-integral parameters (the learned-matrix case), on AVX2 and AVX-512;
  on AVX-512 related pairs with linear gaps take the adaptive band from 400 residues; with
  integral parameters, a pair too long for 16-bit groups runs its own (narrowed) score
  instead of a floating group. Ragged batches: 1.07-1.64x on AVX-512, 1.0-1.17x on AVX2,
  single cells to 8x. Results unchanged.
- Small float32 / double score-only batches with integral parameters (fewer pairs of one
  length than a 16-bit group holds): the pairs run their own narrowed score instead of a
  floating group, in every mode -- 1.2-2.5x from about 100 residues at float32, up to 5x
  at double. Results unchanged.
- AVX-512, integer score-only batches of DNA-sized alphabets: Local (and int32 Global
  affine) size caps for the shared kernels re-measured, and int32 pairs that found no 16-bit
  group run their own score: 1.04-1.24x over 300-1500 residues, small batches of equal pairs
  1.2-1.6x. Results unchanged.
- int64 score-only: a problem that 16-bit lanes hold runs there (it stopped at 32-bit
  lanes), and on AVX2 the 32-bit shared kernels' size caps for DNA-sized alphabets were
  re-measured: int64 batches 1.2-1.37x over 40-1000 residues (to 2x), int32 batches with
  wide parameters 1.02-1.12x (to 1.5x at 60 residues). Results unchanged.
- ARM64: float32 / double batches with integral parameters run paths and hard gradients in
  integer lanes, as on x86 (1.4-3.3x at float32, 2.7-7x at double on an M1, 30-400
  residues); related Global pairs with linear gaps take the adaptive band's path from 300
  residues instead of a shared fill (1.7-4.4x at 600-1000 residues); float32 Global score-only size caps re-measured
  (related pairs of ~300 residues with learned parameters: 1.8-2x). Results unchanged.
- AVX-512, int64 score-only batches: a pair that 32 bits hold no longer runs in 64-bit
  shared groups when it finds no 32-bit one (mixed batches with a few long pairs: 5-7x).
- Score-only batches on several threads: a shared group that holds more than one thread's
  share of the batch is split into one task a pair, and the longest groups run first.
  A batch of 16-32 long pairs no longer runs on one or two threads (16 DNA pairs of 500
  residues, 6 threads, AVX2: 2.3x).
- **Adaptive band for Global alignment**: a Global problem with non-negative gap
  parameters and at least 300 residues a side is first filled on a diagonal band whose
  width is then proved sufficient; scores, paths and gradients are those of the full
  fill, bit for bit, and a problem the band cannot prove runs as before. Related DNA:
  2-9x on long pairs (L10000 affine score-only 6x on AVX2, 9x on NEON). Gates
  `band_global` / `NWGRAD_BAND` (0 off), `band_min_len`, `band_max_pct`.
- **Bit-parallel edit distance inside that band tier**: a Global problem with linear gaps
  whose scores are edit distance up to scale and offset (one match score `M`, one mismatch
  score `X`, one gap cost `G`, `2 (M - X) == 2 G + M`: 0 / -1 / 1, 2 / -1 / 2, ...) is
  scored 64 cells a word operation, and its path read from the same kernel. Results are
  the full fill's bit for bit, ties included. Same gates as the band.
- **Glocal mode** (`mode="glocal"`): global in A, local in B ("A within B"), e.g. a
  miRNA inside a target site, or a read inside a reference. It works with every
  scalar type, both gap models and the soft path, and comes with `glocal_score`,
  `glocal_grad`, `glocal_soft_grad` and their affine / precision variants.
  [Alignment modes](docs/api.md#alignment-modes).
- **Semi-global alignment with free end gaps.** `mode="semiglobal"` with
  `free_ends=(a_begin, a_end, b_begin, b_end)` (booleans, or the names of the free
  flanks), and `mode="overlap"` (all four free). Also new: `semiglobal_score`,
  `semiglobal_grad` and `semiglobal_soft_grad`, each with a `_double` variant.
  Guide-banded calls (`banded_align`, `banded_grad`) raise for these modes. Grid and
  Hirschberg tracebacks run as Pointers.
  [Free ends](docs/api.md#semi-global-modes-free-ends).
- **The k best alignments.** `nwgrad.alignments(seq_a, seq_b, params, ...)` (and
  `_double`, `_int16`, `_int32`, `_int64`) and `SeqPair.alignments()` return a lazy
  iterator over the distinct alignments, best first. Each step computes exactly one
  more alignment. Each one has its score, rank, start / end, `aligned()`,
  `coordinates()`, `formatted()`, and a `grad` that is computed on first access. The
  first one is exactly `align()`'s. All modes, gap models and scalar types are
  supported, for the full DP only.
  [`alignments()`](docs/api.md#the-k-best-alignments-alignments).
- **CIGAR strings.** `SeqPair.cigar()` and `SeqPairBatch.cigars()` (built in parallel),
  with `extended=True` for `=` / `X`, and `soft_clip=True`. [SeqPair](docs/api.md#seqpair).
- **`traceback="grid"`.** Bit-identical to `"pointers"` (score, path, gradient, ties
  included) at roughly the cost of a score-only pass, in O(k·(m+n)) memory. It handles
  affine gaps in global, glocal and local mode.
- **`soft_precision`** on pairs and batches (`"float32"` / `"double"`).
- **Lazy soft guides.** A soft `score_and_grad()` may leave each pair's guide path,
  which `banded_grad()` bands around, to be computed on first use. The guide is the
  same, bit for bit, so training loops that never band no longer pay for it.
- **`nwgrad._tuning`** overrides the internal fill thresholds for tuning on new
  hardware. It is unstable and not part of the API. See [Fill gates](docs/tuning.md#fill-gates).
- **Windows** (below), including building from source with MinGW-w64.

### Performance

- Short DNA / RNA pairs with small integer scores (the inter-pair fills' byte-table
  lookup): paths and hard gradients 1.02-1.09x on AVX2 and 1.02-1.05x at SSE4, from a
  cheaper per-group setup. Results unchanged.
- Linear-gap Local and Glocal paths and hard gradients of long int32 / int64 pairs (from
  about 4100 residues at one thread, 1700 with six) run the Grid traceback in int16 lanes
  where int16 holds the pair, as affine ones did: 1.8x on AVX2 (DNA L6000 Local 5590 ->
  10050 Mcell/s, Glocal 7280 -> 13200).  Bit-identical.
- int16 Local linear-gap paths and hard gradients take the Grid traceback from 1000 rows
  on AVX2 and 700 at SSE levels (was 1500): 1.1-1.4x there, and steady from launch to
  launch where the table fill was not.
- int64 score-only batches over protein whose parameters fit int16 no longer share at int32
  lanes past ~L90 (a 10-25 % loss the gather-cap re-fit had introduced at L100-L170).
- Affine-gap paths and hard gradients of short pairs (inter-pair fills): 1.01-1.14x on AVX2
  (miRNA-sized pairs most), from the same locals-only traceback walk as the linear one.

- Linear-gap paths and hard gradients of short pairs (those whose traceback walks the score
  table): 1.03-1.17x on AVX2, 1.1-1.4x on older x86.  The walk keeps the table's strides, the
  extend and the matrix block in locals and steps the cell index instead of recomputing it.
  Same walk, same results.
- Local affine score-only calls on long integer pairs (1500 columns or more, AVX2) run the
  proving int16 scan ahead of the narrowed kernel: 1.03-1.24x.

- Local score-only through the int8 and int16 tiers (unrelated or long pairs): 1.05-1.24x
  on AVX2 (linear gaps 1.07-1.24x, affine 1.05-1.15x).  Two of the loop's saturating
  subtractions are plain ones there (H is never negative in Local), and the zero clamp no
  longer sits on the loop-carried gap value.  Scores are bit-identical.
- **The shared float32 soft pass over protein by rows**: groups of 64 rows or more (SSE4,
  AVX2) take each row's weights from a per-letter profile and sum the match posteriors per
  (lane, letter) before they reach the counts, where both were done one lane-cell at a time.
  Protein soft steps of 70-160 residues, float32: 1.10-1.13x (affine), 1.21-1.24x (linear)
  on AVX2.  Results agree to float32 tolerance, as the soft path always has.
- **Long paths and hard gradients** of integer and float32 batches whose pairs are past
  int16's a-priori bound (DNA from about 5000 residues, protein from about 2300) run the Grid
  traceback in int16 lanes and prove the result afterwards, in every mode and both gap
  models: 1.75-2.0x on DNA (L10000 Local affine 3840 -> 7300 Mcell/s on an i5-12500, Glocal
  4160 -> 8240), 1.3-1.6x on protein L3000-L4000.  Bit-identical; a pair whose values do not
  fit int16 runs as before.  (A related Global pair is still the adaptive band's.)
- Linear-gap paths and hard gradients of pairs of about 1000-2500 residues (`traceback`
  `"auto"` / `"grid"`): 1.15-1.4x faster for the integer types and 1.03-1.24x for float32
  on AVX2 (the exact traceback's blocks are split once more instead of being re-filled by
  the scalar fill). Results are unchanged bit for bit.
- Soft gradients of short pairs with affine gaps (`grad_mode="soft"`, the shared pass):
  9-18 % faster on AVX2 when the B sequences have an even length (e.g. 22 x 50: float32
  1.08x, double 1.11x) and 7-8 % for odd lengths at ~100 rows. Results are unchanged bit
  for bit.
- Batches of short protein pairs (alphabets over 8 letters) are faster in every output:
  the shared kernels' query profile is built letter by letter with the striped kernels'
  shuffle lookup, and that lookup no longer stalls on its own tables. BLOSUM62 pairs on
  AVX2, 1 thread, against the previous build: score-only 2.4x at 20 residues, 2.0x at 30,
  1.7x at 40, 1.5x at 60, 1.1x at 100; alignment paths 1.6x / 1.5x / 1.4x / 1.3x / 1.1x;
  hard gradients 1.26-1.28x up to 60 residues. On SSE4 (Piledriver) score-only 1.5x at
  20-40 residues. Results are unchanged bit for bit.
- Protein batches of 60-300 residues now stay on the shared kernels where those win (the
  gates between shared and own fills were re-measured on AVX2 and SSE4): linear-gap paths
  and gradients 1.1-2.0x at 60-200 residues with int16 or int32 scores, score-only 1.1-2x at
  60-150 residues (int32 scores too wide for int16: from 40 residues), float32 score-only
  1.1-1.25x at 200-250 residues.
- `nwgrad._tuning`: an override of a linear gather cap (`inter_linear_*_gather_cells`,
  `inter_global_linear_*`) now replaces the compiled cap, as the other gates' overrides do;
  it could only lower it before, so `None` did not lift the cap.
- Score-only Local batches whose pairs differ in length (`grad_mode="none"`, the shared
  kernel): 1.26-1.6x faster on AVX2 for pairs of 200 residues and up with integer or
  integral parameters and for real-valued affine ones, 1.14-1.66x at SSE4. int16 batches
  (and int32 / integral float ones that fit int16) now keep that kernel to ~500 x 500
  (affine) and ~750 x 750 (linear) on AVX2 instead of ~200 x 200: 1.1-1.6x there. Scores
  unchanged.
- float32 / double score-only batches of DNA-sized alphabets with non-integral parameters,
  Local and Glocal: whether a pair runs the shared kernel is now decided by the length of
  B rather than by the cell count, and Glocal no longer borrows Global's thresholds. A
  short query scanned along long targets (22-200 x 700-3000, Glocal) is 1.2-1.5x faster on
  AVX2, mid-sized Local pairs (up to 300 columns) 1.1-1.7x; SSE4 / SSE2 likewise.
- float32 Global score-only batches whose two sequences differ in length by more than 2x
  (no band can serve them) stay on the shared kernel at any size: 1.15-1.75x faster past
  220000 cells on AVX2.
- Long rows in the float score-only kernel, the integer one and the exact (`"grid"`)
  traceback: the kernels keep one set of rolling rows instead of two, so their working set
  leaves the L1 cache at about twice the length. AVX2, one thread: float32 affine
  score-only from 2000 residues and double from 1000 1.5-1.9x; int32 problems too large for
  16-bit lanes 1.5-1.8x from 2500; Glocal and Local paths of long pairs 1.05-1.8x. Results
  are unchanged bit for bit.
- Streaming `align()`, score only, with a few long pairs at several threads: 1.2-1.8x
  faster in the geometric mean (up to 4x; 12-40 pairs of 300-3000 residues, 6-32
  threads), and level with a stored batch on the same pairs. It now takes the stored
  plan's rule that a long score-only group is one task a pair.
- int16's overflow bound counts what each residue can actually gain instead of charging
  every position the matrix's largest score.  BLOSUM62 pairs fit int16 to about 3500
  residues (was 2300), so `SeqPairBatchInt16` accepts them, and int32 / int64 problems of
  those lengths run in int16 lanes: paths and hard gradients 2.2-3.4x faster, Global
  scores 1.11-1.18x (AVX2).  Results are unchanged.
- Soft batches at several threads: the shared soft pass no longer allocates its scratch
  in every call. From about 125 residues a pair it took fresh pages each call, faulted
  in by every thread at once: at 6 threads (AVX2) 256 DNA pairs of 150 residues went
  from 9.8 to 3.5 ms a call, mixed lengths around 100 from 2.6 to 1.4; 1.66x in the
  geometric mean over 28 kinds of batch, 1.04x at one thread. On a 64-core NUMA host
  (SSE4, 32 threads) 1.03-2.0x: a worker now also gets back the buffers it used last,
  which keeps them on its own NUMA node. Results are unchanged.
- Soft batches on AVX2 at other thread counts than one a core: the shared pass's size
  cap now scales with cores / threads. With 3 threads on 6 cores pairs of 160-200
  residues (linear gaps: 230-300) ran 1.1-2.1x slower than they could on their own
  fills; with 12 threads pairs of 120-140 residues shared and ran 1.25-1.8x slower.
- Protein score-only batches of 40-100 residues take the shared kernel again (BLOSUM-class
  parameters, any integer or float type): 1.2-1.5x at 60 residues on AVX2, up to 1.9x at
  40 residues on SSE4. Protein Local alignments with paths or gradients keep the shared
  fill further: 1.1-1.2x at 140-160 residues on AVX2 with one thread, 1.2-1.4x at 160-250
  on SSE4.
- Streaming `align()`, score only, on many short pairs (from 256 pairs a thread): the
  call is cut into chunks that the workers score as stored batches, so it gets the int8
  and narrowed kernels and plans on every thread. 100k miRNA pairs: int16 0.80 of the
  time at one thread and 0.74 at six, float32 0.51 / 0.58, int64 0.18 / 0.28 (AVX2); on
  SSE4 0.32-0.67 at one thread and 0.36-0.49 at sixteen. Protein float32 / int32 / int64
  0.53-0.74. Scores are unchanged. `NWGRAD_STREAM_CHUNKS=0` turns it off.
  Hard-gradient streaming over alphabets of up to 8 letters takes the same chunks
  (float32, double, int32, int64; one parameter set): 100k miRNA pairs 0.59-0.65 of the
  time for float32 and int32, 0.38 for double (AVX2), 0.24-0.38 at sixteen threads on
  SSE4; scores and gradients are the same bytes. Score-only chunked calls from Python
  no longer build per-pair lists on the calling thread: a further 0.91 at one thread and
  0.65-0.73 at six to twelve (AVX2).
- Fixed: a header-only build (no `simd_levels.cpp` linked) could not link
  `score_and_grad()` on a batch (an undefined reference to `bitpar_precompute`).
- Stored paths take their own size: a batch that keeps paths used `len_a + len_b` words
  a pair whatever the path (288 bytes a 22 x 50 pair), now the few words of the path
  itself: 24 MB less per 100k miRNA pairs, and `score_and_grad(keep_paths=True)` on
  them is 0.84-0.88 of the time at six threads (0.94-0.98 at one). `cigars()` on many
  pairs no longer slows down with threads: 100k pairs 7.5 -> 3.4 ms at six threads, 5.7
  -> 4.0 at one.
- Building a batch and the first call on it are faster for many short pairs: the batch's
  arrays are no longer zero-filled on one thread at construction, and the first call's
  plan sorts the pairs by length with two counting passes. 100k miRNA pairs, construction
  plus first call: score only 27.0 -> 19.3 ms at one thread and 20.8 -> 13.1 at six; hard
  gradients 49.4 -> 42.5 and 28.9 -> 19.0. Later calls are unchanged.
- Protein Global alignments of related sequences run on the adaptive band far more often
  on AVX2 and AVX-512: the band's score lookups are gathered there, and its budget was
  re-set to match. 700-3000 residues at 2-7 % divergence: paths 1.5-5x, scores 1.3-2.9x
  (linear gaps gain most). Results are bit for bit the same.
- Soft batches on AVX2 keep the shared pass further: linear gaps 1.16-1.30x at 160-200
  residues, affine 1.07-1.26x at 230-300 residues with one thread and 1.26x at 140
  (float32) with several.
- Soft training loops on float32 batches whose pairs do not fit float32 (long pairs with
  cheap gaps, very low temperatures) no longer pay a failed float32 attempt for every pair
  at every `set_params()`: a step was 1.4-2.3x the double batch's and is now 1.02-1.08x.
  A pair that float32 refused is retried after 1, 3, 7, 15, then every 31 parameter
  updates, and runs in double meanwhile.
- Paths of unit-cost (edit distance) Global DNA alignments: 1.1-1.15x from 300 residues.
- Small batches at several threads: a batch with fewer shared groups than threads now
  runs its pairs' own fills, a task each, instead of leaving cores idle. At 6 threads
  (AVX2) 16 DNA pairs of 100 residues went from 27 to 10 us a call, 16 protein pairs from
  39-61 to 12-19, 16 DNA L200 pairs score-only from 81 to 21; over 167 kinds of small
  batch (8-512 pairs) the calls take 1.17x less time in the geometric mean. Results are
  unchanged. `NWGRAD_FEW_GROUPS=0` turns the rule off.
- Unit-cost (edit distance) Global alignments on AVX2 no longer run 1.37x slower in about
  one process in four: the bit-parallel kernel's state arrays came from malloc at 16-byte
  alignment, and some placements made its 32-byte stores straddle cache lines. They are
  now 64-byte aligned.
- Scanning a short sequence along long ones (up to 48 residues against 1000 or more, DNA
  or RNA, linear gaps, Local, score only, integral scores such as +1 / -1) is 1.4-2.2x
  faster on AVX2 for int16, int32 and, from 2000 columns, float batches: such groups now
  stay on the shared kernel.
- Batches of short unit-cost (edit distance) Global pairs: the bit-parallel pass now runs
  several pairs at once in the vector lanes one pair left idle. Paths of 40-100-residue
  pairs 1.4-1.6x on AVX2 (1.1-1.3x at SSE4), 130-200 residues 1.1x; scores of 200-residue
  pairs 1.25-1.3x. On AVX2, paths take this route from 110 residues (160 before), except
  pairs of 129 to about 150 rows, where the shared fill is still faster. Results are bit
  for bit the same.
- The same paths on AVX2 with several threads, at 130-180 residues: 1.1-1.5x (they take
  the bit-parallel tier sooner; 1.4x from 120 residues with more threads than cores).
- Apple Silicon: protein score-only batches of 60-120 residues take the shared kernel
  (any type with BLOSUM-class parameters): 1.1-1.5x.
- Multi-threaded calls run on a persistent pool of parked worker threads instead of
  starting threads per call. Over affine fills and unit-cost calls of 0.25-300 M cells:
  1.09x / 1.16x / 1.37x at 3 / 6 / 12 threads on a 6-core desktop (small calls up to
  2.2x), 1.45x / 1.71x / 2.56x at 8 / 32 / 64 threads on a 64-core host. Results are
  unchanged. The pool holds one malloc arena of address space a worker (not memory);
  under an address-space limit set `MALLOC_ARENA_MAX` or switch it off with
  `NWGRAD_THREAD_POOL=0` / `nwgrad._tuning.set_thread_pool(False)`. A second call made
  while one is running (from another thread, or nested) starts its own threads as before.
- Short pairs that run their own fills scale with threads again: workers claim a run of
  adjacent pairs instead of one, so neighbours' results are no longer written from
  different cores. 6 threads on a desktop: unit-cost pairs of 30-100 residues 1.1-1.6x;
  16-64 threads on a 64-core host: 1.5-3.3x at 50-100 residues, plain affine fills at 50
  residues 1.7-2.7x. `NWGRAD_CLAIM_CHUNK=0` restores one pair a claim.
- The sized worker count has a cost model for unit-cost batches (the bit-parallel tier
  is several times cheaper a cell than a fill, and more so the longer the pair):
  edit-distance calls no longer start many times the threads they pay for. 64-core host,
  64 threads asked: calls of 4-64 M cells at 100-300 residues 1.3-1.9x, 300 pairs of 1000
  residues 1.7x.
- A batch call starts only as many workers as its size pays for (about the square root
  of its cells / 50k, at most `n_threads`): small and mid-sized batches on many-core
  hosts no longer pay for threads that find no work. With the start tree below, a
  default 64-thread call on a 64-core Piledriver takes about a third of its former
  time over batches of 16-1024 short pairs; a 6-core desktop 0.98, 0.87 at 12 threads.
  `NWGRAD_CALL_THREADS=0` restores `n_threads` workers for every call.
- Batch calls on many-core hosts: worker threads start each other in a tree instead of
  one by one from the caller, and a small call stops starting threads once its work is
  gone. On a 64-core Piledriver a default (64-thread) call is 1.6x faster in geomean
  over small and mid-sized batches (up to 3.4x; 32 threads 1.27x); desktop hosts are
  unchanged.

Each figure below was measured against the code just before that change. Each ratio
is new time / old time, so below 1 is faster. These are not a single 0.7.0-vs-0.8.0
run. Hosts: Intel i5-12500 (AVX2, the primary target), i7-11850H (AVX-512) and Apple
M1 (NEON). All builds use release-wheel compiler flags.

- **int32 / int64 linear score-only** (x86): the half-width run now uses the linear
  kernel; it had been running the affine one with zero opens. Same scores; throughput
  up 4-31 % (int32) and 8-33 % (int64) on AVX2 from L60 to L1000, e.g. protein L1000
  linear Global int32 11354 -> 13942 Mcell/s.
- **Tracebacks of long pairs.** With the new `auto`, an affine global float32 alignment
  with its traceback costs 0.88–1.44× a score-only pass on AVX2 (1 thread, related
  protein pairs), against 2.07–2.61× for the previous default. On M1 it is 0.82–1.26×
  (was 1.80–2.35×).
  Local `auto` with a traceback, against the previous default (AVX2): 0.51–0.65 at
  L1000, 0.40–0.51 at L3000, 0.18–0.39 at L10000. On M1, Local L10000: 0.35 for
  float32, 0.15–0.16 for int32 / int64.
- **Pointer tracebacks** store one byte per cell instead of three, or 2-bit codes on
  large pairs. Explicit `traceback="pointers"` at L2000, 12 threads, AVX2: 0.40–0.46
  for float32, 0.71–0.83 for double. AVX-512: 0.45–0.83. M1: 0.64–0.80.
- **Repeated batch calls on long pairs** no longer re-allocate and first-touch DP
  tables. Pointers at L10000, 1 thread, AVX2: 7.6 → 1.07 ns per cell (float32).
- **Many short pairs** (miRNA × target site, DNA L100). On AVX2: path and hard
  gradient 0.67–0.74 for miRNA and 0.84–0.85 for DNA L100. Score-only: 0.64 from
  table-lookup substitution scores in the inter-pair kernels. On AVX-512, int8 lanes
  bring miRNA score-only to 0.81 for int16 and 0.47 for int32 (1 thread).
- **Short pairs with learned parameters.** The shared fill builds its B-residue masks
  several columns at a time in registers on x86. A training step on 22 x 50 pairs with
  real-valued or tracked parameters takes 0.94–0.99× the time on AVX2, 0.96–0.98× at SSE4
  and 0.93–0.97× on AVX-512. Results are bit-identical.
- **Long Global DNA score-only batches in float32 / double** now take the per-pair route
  where the adaptive band serves it, instead of the inter-pair kernel that bypassed the
  band. Related DNA L1000 pairs on AVX2: 0.25–0.56 of the time (1 and 6 threads); on SSE4
  float32 L300–L1000: 0.28–0.87. The batch plan first tries the band on a few sample pairs,
  so unrelated pairs, which the band declines, keep the inter-pair kernel. Scores are
  unchanged.
- **Linear-gap score-only** has a dedicated kernel: geometric mean 0.63 on AVX2, and
  0.33–0.45 from L3000. M1: 0.80.
- **Integer score-only.** int32 is narrowed to int16 when the problem fits: short
  pairs 0.75–0.81, L1000 0.59 (AVX2). int8 on a set of unrelated-pair cells:
  geometric mean 0.41 on AVX2. On AVX-512: DNA L1000 Local int16 0.46–0.47, and protein L1000 affine int16
  0.75.
- **Small integers in general** (int16, protein L200, 1 thread, hard gradient /
  score-only): AVX2 0.92 / 0.86, AVX-512 0.84 / 0.81, M1 0.88 / 0.87.
- **Soft (forward-backward).** Double with flush-to-zero: 0.42–0.71 at 1 thread from
  L1000 (AVX2). The M1 handles subnormals in hardware and sees no change. Checkpointed
  forward pass: 0.30–0.89 at 6 threads from L1000, and 10–20× lower peak memory (L4000
  double affine, 8 threads: 2984 → 161 MB). float32 soft pass: 0.78–1.00 on AVX2, and
  0.35–1.01 on SSE4 and NEON. Training loops that never read the guide: 0.68–0.80
  (AVX2) and 0.67–0.75 (M1).
- **Soft gradients of short pairs** (the shared soft pass, alphabets of up to 8 letters):
  the per-letter masks are applied with one AND where each cost a compare and a blend, and
  built several columns at a time on x86; its backward loop no longer carries the
  posterior guide's state when no guide is asked for. A soft training step on 22 x 50
  pairs takes 0.74–0.87× the time on AVX2 and 0.92–0.97× at SSE4. The loop change moves
  soft results in the last bits on CPUs with FMA (within the soft path's tolerance).
- **Wheel compiler (gcc) codegen fixes:** over 116 protein cells on AVX2, geometric
  mean speed 1.04×. Integer score-only gained 14–20 %.

- **Short affine Global pairs at the integer types take the adaptive band more often.**
  The reduced band budget for affine integer problems applied under 1000 residues at every
  level; it now applies under 520 (scores) / 350 (paths) residues at AVX2, 700 / 450 at
  AVX-512 and not at all at SSE or NEON. Same results. int32 DNA at 10 % substitutions + 2 % + 2 % indels, AVX2, 1 thread:
  paths L500 4258 -> 8681, L990 6311 -> 10430 Mcell/s; scores L990 11388 -> 17110.
- **Long Global pairs, paths with several threads: the adaptive band no longer steps
  aside.** A float32 / double path used to give up the band whenever the threads' code
  tables together passed 32 MiB, however narrow the band; now the band runs while its share
  of the table is under a measured cap. AVX2, 6 threads, DNA L10000 paths, substitutions
  2 % / 5 % / 10 %: float32 affine 0.13 / 0.26 / 0.75 of the time, double affine 0.14 /
  0.29 / 0.71, float32 linear 0.32 / 0.51 / 0.90. Integer paths, which had no rule and
  lost up to 1.6x on wide bands with every core busy, are capped too. Same results.
- **float32 / double affine pairs of 150-512 residues: the Grid traceback.** `auto` (and
  `traceback="grid"`) ran the Pointers fill below `hb_cutoff` (512 rows); on SSE / AVX2 it
  now runs Grid from 150 rows and columns (double) or 200 (float32) -- the same path and
  score, bit for bit. Own fills on an AVX2 host: double 1.2-1.6x faster at L250-L500,
  float32 1.1-1.2x at L400-L500 (6 threads; at one thread from about L300 for double).
  Linear gaps likewise for double (from 150-200 rows: 1.1-1.7x) and float32 Local (from
  250). Gate `grid_float_min_rows` (`nwgrad._tuning`); a non-default `hb_cutoff` is
  honoured as before.
- **CPUs with a narrow L1 cache (AMD Bulldozer / Piledriver, some VMs): the `scores` fill,
  which int16 `auto` uses for short pairs, no longer moves stale tables before each pair**
  (results unchanged): about 9 % on such batches, and 1.5-1.7x where a batch also had a
  few shared groups.
- **AVX-512: batches of short and medium pairs are routed by measured budgets** (results
  unchanged). The shared fill's integer budgets there predated the narrowed own fills:
  int16 / int32 DNA batches of 80-120 residues ran 1.2-2.5x slower than they could with
  several threads, linear ones of 160-200 residues 1.7-2.7x, int64 batches of 200-300
  residues 1.3-2.0x with one thread, float32 batches of 400 residues 1.2-1.6x with one
  thread. On Apple Silicon int64 batches past ~100 residues (1.1-1.9x) and linear-gap float
  Local batches (1.1-2.2x) leave a shared fill that lost there.
- **Older x86 CPUs (the SSE levels), one thread, float32 / double pairs of about 280-500
  residues** no longer share a fill whose tables overflow the cache: the limit now follows
  the machine's L2 + L3 sizes. On an AMD Piledriver, 1.2-2.5x faster there. Same results.
- The shared (inter-pair) affine fill keeps its three DP tables as one interleaved table
  while the workers' tables fit the cache (AVX2 and AVX-512; three tables, now staggered in
  their pages, otherwise). Short affine paths and gradients on an AVX2 host: Global
  1.2-1.35x faster, Local 1.02-1.13x (L60-L300 at one thread, every scalar type, DNA and
  protein; six threads to ~L120). It also ends a state in which a fifth to a half of all
  processes on Alder Lake ran these fills 20-25 % slower from start to finish (the L1
  prefetcher issued nothing for the three store streams). On older x86 (the SSE levels) the
  staggered tables no longer depend on where the allocator put them: up to 1.3x for small
  batches. Same results.
- **Integer batches on AVX2 pick the shared or the own fill where each wins** (results
  unchanged; int64 on the SSE levels too: up to 1.9x at 100-250 residues on an Intel core,
  more on older AMD ones). DNA-sized alphabets in int16 / int32 lanes share their fill up to ~160
  residues with several threads (1.1-1.45x at 120-160 residues; 1.2-1.6x at 100 residues
  with more threads than cores) and, with one thread in global mode, stop sharing past
  ~160 (1.1-1.3x at 200-400). int64 batches leave the shared fill from ~90 residues, where
  their own fill runs in int16 lanes (up to 1.9x, 2.3x with one thread). With linear gaps
  the same alphabets share up to ~300 residues with one thread a core and ~200 with two
  (integers 1.2-1.8x at 200-300 residues, up to 2.4x with more threads than cores), and
  double leaves the shared fill where its own Grid fill wins (local: 1.2-1.6x from 200
  residues).
- Unit-cost Global linear problems (edit distance in disguise): pairs that run their own
  fill take the bit-parallel tier from 12-24 residues instead of 95-180: 1.3-5x for
  standalone pairs and `fill="striped"` batches at L12-L180, every level. float32 /
  double batches no longer fall between the shared fill and the tier (AVX2 score-only
  L130 2.3x, paths 1.1-1.8x; SSE double score-only L40-L100 2-2.7x). AArch64, AVX-512
  and the SSE levels have measured floors of their own (NEON L100-L160: 1.3-2.6x;
  AVX-512 score-only L140-L230: 1.2-1.5x).
- AArch64: score-only float32 / double batches with integral parameters run the int16
  kernels, as on x86 (1.3-5.6x at L40-L100, geomean 1.3-1.4x over L40-L1000), and
  narrowed int32 linear scores take the one-row kernel (1.2-1.5x from L150).
- Batches of the default (float32), double, int32 and int64 classes with integer-valued
  parameters, several threads: repeated calls no longer rebuild the narrowed fill's scratch
  tables in every worker (affine paths and gradients at 200-500 residues 1.1-1.5x, up to
  2.5x at 400; six threads). Linear-gap paths and gradients of those classes keep the
  score table where the int16 class does (1.1-1.35x at 130-400 residues). int16 Local
  `auto` takes Grid from 600 rows on AVX2 (1.12-1.4x at 650-1000 rows; the same paths).

### Platforms and packaging

- **Python:** `requires-python >= 3.10`. Wheels for CPython 3.10–3.15 and the
  free-threaded 3.14t / 3.15t builds (Linux and macOS).
- **Wheels:** Linux x86_64 and aarch64 (manylinux_2_28 and musllinux_1_2), macOS arm64
  (11.0+), and, **new**, Windows x86_64. The Windows wheels are built with MinGW-w64
  gcc against the UCRT and link the gcc runtime statically. Free-threaded Windows
  wheels are not built yet. See [docs/windows.md](docs/windows.md), which also covers
  building from source there.
- **Wheels are much larger than 0.7.0's:** about 26 MB on x86_64 (Linux, Windows),
  14–16 MB on aarch64 Linux and macOS, against 2–3.5 MB before. The extension now ships
  separately compiled kernels for every CPU level (SSE2 / SSE4 / AVX2 / AVX-512, or
  NEON) × five scalar types × the alignment modes, and picks one at runtime.

### Fixes

- Affine Pointers tracebacks and the Hirschberg base case chose a gap-open source
  differently per SIMD level on rounding ties, so paths (and Hirschberg scores) could
  differ between CPUs. They are now identical at every level.
- The per-pair scaled soft pass raised "out of range" on some linear-gap pairs that
  the inter-pair fill computed correctly. The two now apply the same bound.
- The soft pass's lost-mass bound went subnormal when log Z was large, causing a
  per-row slowdown on x86 in local mode.
- `nwgrad.logistic.Step.__repr__` raised `TypeError`.
- Source builds with `-flto` crashed with SIGILL at import on CPUs without AVX-512.
