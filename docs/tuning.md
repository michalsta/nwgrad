# Precision, traceback modes and SIMD kernels

Three independent choices, all with safe defaults: the arithmetic precision of the
DP, what the DP keeps in memory to recover the alignment path, and which vector
instruction set runs it. See the [API reference](api.md) for where each is set.

## Precision

The plain names — `SeqPair`, `SeqPairBatch` and the twelve
convenience functions — run the Viterbi DP in **float32**. The `*Double` classes
(`SeqPairDouble`, `SeqPairBatchDouble`) and `_double`
functions run it in **float64**. Inputs and outputs are float64 either way
(`AlignParams`, scores, gradients); only the DP arithmetic differs. Over 400
protein pairs measured against a float64 reference, float32 scores deviated by up
to 8.4e-3 (mean 1.6e-3). The soft-gradient (forward-backward) path follows the class
too: the plain names run its scaled form in float32 (`soft_precision="float32"`, twice
the simd lanes and half the tables of double; log Z and the expected counts within
~1e-5 relative of the double path on pairs of up to a few hundred residues), the
`_double` ones in float64. A float32 pair whose weights or lost-mass bound do not fit
float32 reruns in double by itself; the log-space fallback (`soft_impl`) is double
always. `SeqPairBatch(...).soft_precision = "double"` keeps a float32 batch's Viterbi
in float32 and its soft pass in double.

The two precisions also have different traceback defaults (next section), so a
float32 result and a float64 result are not bit-comparable even where the
arithmetic would agree.

### Integer types

`_int16` / `_int32` / `_int64` (and `_int8`; table in the [API reference](api.md#scalar-types))
run the DP in integers: integral parameters only, every result equal to float64's bit
for bit, no soft path. Their **score-only** calls (the `*_score*` functions, `grad_mode="none"`
pairs and batches) run the narrowest lanes that are provably exact:

- **int8** (16 lanes at SSE / NEON, 32 at AVX2, 64 at AVX-512), when every substitution
  score is within ±127 and every gap parameter is ≥ 0 with open + extend ≤ 127 per side.
  The kernel saturates and proves its own result afterwards: Local is exact unless its
  maximum reached 127; Global / Glocal need G = min(len_a, len_b) · (largest substitution
  score) ≤ 126 up front and a score above G − 128 afterwards. Anything else re-runs below.
  In practice: Local pairs whose best score stays under 127 (unrelated or weakly related
  pairs, miRNA sites, DNA with small scores). By default **Local only**: Global / Glocal
  qualify only for short pairs (DNA match 2: up to 63 residues on the shorter side), and
  there the int8 kernel measured slower than int16 (miRNA × target 2.2× the instructions).
- **int16** for an int32 problem whose bound fits it, int32 for an int64 one ("narrowing").

An int8 run that overflows is wasted work (a Local run stops at the row where it reaches
127), so a thread tries the int8 tier only when its previous Local problem of the same
type scored below 127 (the wide kernel's score tells exactly whether int8 would have held).
At 16 lanes (SSE2 / SSE4 / NEON) affine Local is capped at 64: there an int8 run pays only on
low scores (DNA L100, 20 %-mutated pairs, median score 114, cost 1.25x under the 127 cap). Switches, process-wide: `NWGRAD_INT8`
or `_tuning.set_gate("score_int8", v)`: 0 off, 1 Local with the predictor (the default on x86; AArch64 defaults to 0, where the
int8 kernel measured slower than int16 even on pairs that fit), 2 every
mode and every problem; `NWGRAD_INT_NARROW=0` turns off all narrowing, the int8 tier included.
Results never change, only speed. The batch's shared inter-pair score kernel (short pairs)
has no int8 form; those pairs run at their own type.

Past the a-priori int16 bound there is one more tier, **the proving int16 lanes**: an int32 /
int64 score-only problem whose parameters fit int16 and whose rows are long (from 32 int16
segments: 512 columns on AVX2) runs a saturating int16 kernel that proves its result after
the fact, as the int8 tier does (Local: the score stays below 32767; Global / Glocal: the
score clears G - 32768, with G the most the pair's own residues can gain, at most 32766),
and re-runs at its own type when the proof fails. That reaches where the a-priori bound
cannot: BLOSUM62 11 + k from ~L2300 up (a related pair's Local score passes 32767 only near
L10000), DNA 2 / -4 at L10000. Long linear-gap rows (from 64 segments) take the same tier
first, at every integer type, where its one-row kernel outruns the narrowed one. A thread
that just failed a proof holds the tier off until a problem's score says it would hold again.
Switches, process-wide: `NWGRAD_INT16P` or `_tuning.set_gate("score_int16", v)`: 0 off, 1
as described (the default at SSE2 / SSE4 / AVX2; 0 at AVX-512 and on AArch64, where it has
not been timed), 2 every eligible problem at any length (the tests);
`NWGRAD_INT_NARROW=0` turns it off with the other narrowing. Results never change.

## Traceback modes

`SeqPair` and `SeqPairBatch` take `traceback=`, fixed at construction. It decides
what the DP retains in order to recover the alignment path:

| `traceback` | Memory | Notes |
|---|---|---|
| `"pointers"` | 1 B/cell | Records each cell's predecessors in one byte (affine: the M, X and Y states' choices packed together). |
| `"scores"` | 12 B/cell (affine, float32) | Keeps the score tables and re-derives the path. Bit-identical to `"pointers"`; for table introspection. |
| `"hirschberg"` | O(m+n) | Linear-space divide-and-conquer, affine or linear gaps, full DP (global or local). Pairs no longer than `hb_cutoff` (default 512) never split and are bit-exact with `"pointers"`; longer pairs get an optimal path, but where alignments tie it may be a *different* optimal path (a different valid subgradient). |
| `"hirschberg_pmax"` | O(m+n) | As `"hirschberg"`, with the affine gap carry computed as a closed-form prefix max — in the recursion and, for local alignment, in the endpoint scans: 1.2–1.5× faster than `"hirschberg"` on related sequences (1.5–3.9× before the shortened gap carry of 0.8.0, which sped up the exact sweep more). The **only mode that can return a slightly suboptimal path** — measured worst case 4.9e-4 at float32, below float32's own error. Bit-identical across ISA levels. For linear gaps it is `"hirschberg"` (there is no gap-open chain to replace). |
| `"grid"` | O(k·(m+n)) | **Bit-identical to `"pointers"`** (score, path, guide, gradient, ties included) at about the cost of a score-only pass: one forward pass saves a grid of rows and columns, then the walk back re-fills only the blocks the path crosses. Affine gaps, full DP, any mode (global, glocal, local), float32/float64, non-negative gap opens, no tracks, on a SIMD kernel, pairs longer than `hb_cutoff`; everything else runs as `"pointers"` (the same result by definition). Local first runs a scoring pass to find the end cell, so it costs about two passes; glocal finds its end in the same pass. Measured (AVX2, 1 thread, protein, × score-only): 1.15–1.44× at L=1000, 0.88–1.06× at L=3000–10000, against 2.1–3.1× for the defaults. Memory ~32·(m+n)·3 values (≈15 MB for 10 000 aa at float64). |
| `"auto"` (default) | — | Affine full DP, float32 and float64: `"grid"` (Pointers' result; since 0.8.0). Local runs pairs of up to 2²⁵ cells (≈ 5800 × 5800) as `"pointers"`, which is faster there, and grid above that. Where grid does not apply — tracks, `kernel="scalar_fallback"`, negative gap opens — the pair takes the previous default: global `"hirschberg_pmax"` at float32; at float64, pairs of up to 2²⁶ cells (≈ 8200 × 8200) run as `"pointers"` and larger ones as `"hirschberg"`; glocal and local `"hirschberg_pmax"` at float32 (local: pairs of up to 2²⁵ cells as `"pointers"`), `"pointers"` at float64. Integers: `"hirschberg_pmax"` (int64 global and local integer pairs of up to 2²⁵ cells as `"pointers"`); a pair that splits (past `hb_cutoff` and that budget) runs `"grid"` where it applies — int16 global / glocal too since 0.8.0, on AVX-512 from 2500 rows (global) and 600 (glocal), int16 global on AVX2 from 1000. Linear: `"pointers"` (see below). Banded: score tables. |

Asking explicitly for a Hirschberg mode on a banded problem raises; `"auto"` never
selects one there. With one byte per cell of direction codes, `"pointers"` is faster
than the Hirschberg recursions for most pairs that fit a per-thread budget (measured
on AVX2, AVX-512, NEON and a 64-core NUMA host, 2026-10-25): 1.2–2× against exact
`"hirschberg"` for float64 global alignment, 1.5–3× against `"hirschberg_pmax"` for
local alignment of related sequences (on unrelated sequences, where the local
alignment is short, the recursion stays 0–37 % faster). So `"auto"` runs those pairs as
pointers up to 2²⁵ cells — 2²⁶ for float64 global, where pointers kept winning to
L8000 once the codes went dense (see below) — and switches to the
linear-memory recursion above that. Global float32 and int16/int32 keep
`"hirschberg_pmax"`, which wins there on related sequences. Float32 and float64
pairs now take `"grid"` instead where it applies, which gives Pointers' result in
linear-ish memory: local pairs above the budget (float64 local used to keep
`"pointers"` at every size), and glocal pairs at any length past `hb_cutoff`, where it
runs 1.6–3× faster than `"pointers"` (AVX2 and NEON, protein, L1000–10000).

Past a size, `"pointers"` records **dense** direction codes — 2 bits per code, four
cells per byte for linear gaps and four cells in three bytes for affine — where the
smaller table outweighs the extra packing work. That size depends on the SIMD level,
gap model, mode and number type. Dense codes are used on AVX2 and AVX-512, and on
NEON for linear float32 / int32 and affine int32, float32 and local float64. SSE2 /
SSE4 and the scalar fill always use one byte per cell. The path is bit-identical
either way. `NWGRAD_DENSE_CODES=0` / `=1` forces the format (for A/B timing).

Recursive Hirschberg (pairs with `len(seq_a) > hb_cutoff`) requires non-negative
gap penalties; linear gaps ignore the gap-open fields. An explicit
`"hirschberg"` or `"hirschberg_pmax"` request raises `ValueError` otherwise.
`"auto"` falls back to `"pointers"`, preserving the optimum but increasing DP
memory from O(m+n) to O(m×n). This can matter in training loops whose updates
move a gap cost below zero. Pairs at or below the cutoff still use pointers.

For linear gaps `"auto"` resolves to `"pointers"`, but a pair whose score table would
be at most 2 MiB keeps the table instead of direction bytes: the table fill is ~1.35×
faster per thread, while past L2 the table's memory traffic costs up to 3.5× at 12
threads. The path is the same either way. An explicit `"pointers"` always records
bytes.

## Kernel selection

`kernel=` picks the Viterbi backend: `"auto"` (default — the strongest SIMD level
the CPU runs), `"scalar_fallback"`, or a named level: `"sse2"`, `"sse4"` (x86-64-v2:
SSE4.2 + POPCNT), `"avx2"`, `"avx512"` (x86) or `"neon"` (ARM). Every level is **bit-exact** with `"scalar_fallback"`
(same tables, paths and gradients), so this is purely a speed knob. An unknown
name, or a level this CPU cannot run, raises. It affects the Viterbi (hard / none)
path and the inter-pair fills; a single linear-gap pair has no SIMD kernel (only the
batch `fill="interpair"` vectorizes linear gaps, across pairs), so any choice is a
no-op for it.

Module-level controls: `nwgrad.simd_isa()` reports the active level,
`nwgrad.available_isa_levels()` lists what this CPU runs, and
`nwgrad.set_isa_level(name)` (for testing; not thread-safe while work is in flight)
or the `NWGRAD_ISA` environment variable force the level that `"auto"` dispatches to. `nwgrad.compiled_with()` names the compiler the extension was built
with.

## Fill gates

Which fill a pair runs (shared inter-pair groups or its own fill, striped or scalar
linear kernel) is decided by thresholds compiled per ISA level (SSE, AVX2, AVX-512,
NEON) and scalar type, measured on one host per level with `tools/gate_sweep.py`
(the shared fill's byte budget per thread, wider when the batch runs one thread; the
score-only and linear shared fills' cell caps, for alphabets over 8 letters and up
to 8 separately; and `inter_min_fill`, the share of a group's lanes that must hold
real pairs, in percent, default 75: an empty lane costs as much as a full one). Results
never depend on them, since every hard fill is
bit-identical; only speed and memory do. For measuring them on other hardware,
`nwgrad._tuning` overrides them at runtime, process-wide: an override replaces the
compiled cap for every type and level. It is **unstable**, not part of the API:

```python
from nwgrad import _tuning
_tuning.GATES                     # the gate names
_tuning.defaults()                # compiled defaults (None = no cap)
with _tuning.override(inter_score_gather_cells=None):    # gate off
    batch.score_and_grad()
_tuning.set_gate("inter_group_bytes", 2 << 20); _tuning.reset_gates()
batch._inter_plan()               # [pairs in shared groups, pairs on their own fill, groups]
```

An `int` is the threshold, `None` turns the gate off, and `"default"` removes the
override. A batch regroups on its next call after any change.

`score_int8_min_segs` is the int8 tier's minimum row length in int8 segments (length of
`seq_b` / lanes, rounded up): 32 at 16 lanes (SSE, NEON) and at 32 lanes (AVX2), where
short rows ran slower in int8 than in int16 (AVX2, nighthaven: L100 1.66-1.70, L300 1.06-1.33
on pairs that fit; L1000 0.45-1.00; SSE4 forced on nighthaven: related DNA L100-L300 up to
1.1-1.3, from L500 0.49-1.01); at 64 lanes (AVX-512) 16, or 32 for linear gaps over
more than 8 letters (solace: L1000 DNA 0.45-0.55 and protein affine 0.74 at 16 segments,
protein linear 1.02-1.06; L300 1.30-1.84). An override applies at every level; the default
shown by `_tuning.defaults()` is the affine one.

`score_int16` is a mode too: 0 never runs the proving int16 score kernel, 1 runs it for
long int32 / int64 score-only problems past int16's a-priori bound and for long linear rows
(the default at SSE2 / SSE4 / AVX2), 2 for every eligible problem
([Integer types](#integer-types)); `NWGRAD_INT16P` is its environment fallback.

`score_int8` is a mode, not a threshold: 0 never runs the int8 score kernel, 1 (the
default) runs it first for Local integer score-only calls unless the thread's previous one
overflowed, 2 for every mode and problem ([Integer types](#integer-types)); `NWGRAD_INT8`
is its environment fallback.

## Performance notes

- With `traceback="pointers"`, a hard-gradient alignment keeps 1 byte per DP cell; `"scores"` keeps 12. Under `"auto"`, pairs up to 2²⁵ cells (2²⁶ for float64 global) run as pointers (≤ 64 MiB per thread) and larger ones take a Hirschberg mode, which keeps O(m+n) — so the per-thread buffer described below applies to the pointer modes and to the Hirschberg base case (≤ `hb_cutoff` rows).
- `SeqPairBatch.score_and_grad()` uses one `DpBuffer` per thread (sized to the largest sequence pair in the batch) and reuses it across all assigned pairs — and, since 0.8.0, across calls: the batch keeps up to `n_threads` of them between calls, so a training loop does not re-allocate (and first-touch) its DP tables every step. `drop_paths()` frees them. Pair-owned DP tables are never allocated, keeping peak memory at `n_threads × max(m×n)` rather than `N × max(m×n)`.
- Transparent huge pages for the DP tables are opt-in: `NWGRAD_HUGEPAGE=1` (they cost Pointers 1.3–1.9× at 12 threads on a THP-`madvise` host and gained nothing at 1 thread).
- Work is distributed via a shared `std::atomic` counter — no per-task mutex, no work-stealing queue.
- Stored-batch gradients are summed in fixed blocks of 4096 pairs, with each block
  accumulated in pair order and the block sums merged in order. Results are
  reproducible across thread counts. Streaming `align()` uses per-thread sums.
