"""Shared-fill budgets by thread count (simd_levels.hpp: kSmallI16GroupKb, kInt64NarrowGroupKb).

Routing only: a pair's lane of a shared fill is its own fill's table bit for bit, so every
route must give the same scores, alignments and gradients.  The plan assertions hold at the
AVX2 level, where the budgets were measured; the other levels keep their tables."""
import os

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning
from nwgrad.matrices import BLOSUM62

LEVELS = [lv for lv in nwgrad.available_isa_levels() if lv != "scalar_fallback"]
CLS = {"int16": nwgrad.SeqPairBatchInt16, "int32": nwgrad.SeqPairBatchInt32, "int64": nwgrad.SeqPairBatchInt64,
       "float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble}
INT = ["int16", "int32", "int64"]
needs_avx2 = pytest.mark.skipif("avx2" not in LEVELS, reason="the budgets are AVX2's")


@pytest.fixture(autouse=True)
def _reset():
    _tuning.reset_gates()
    _tuning.set_gate("band_global", 0)     # (the band would take Global pairs first)
    _tuning.set_gate("inter_min_fill", 0)  # small batches still form groups
    yield
    _tuning.reset_gates()


def _pairs(rng, kind, n, lo, hi):
    al = list("ACDEFGHIKLMNPQRSTVWY") if kind == "protein" else list("ACGT")
    A, B = [], []
    for _ in range(n):
        b = rng.choice(al, int(rng.integers(lo, hi + 1)))
        a = np.where(rng.random(len(b)) < 0.2, rng.choice(al, len(b)), b)
        A.append("".join(a)); B.append("".join(b))
    return A, B


def _params(kind, gap="affine"):
    lin = gap == "linear"
    if kind == "protein":
        return nwgrad.AlignParams(BLOSUM62, 0.0 if lin else 11.0, 4.0 if lin else 1.0, 0.0 if lin else 11.0, 4.0 if lin else 1.0)
    m = np.where(np.eye(4, dtype=bool), 2.0, -4.0)      # many ties
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 0.0 if lin else 4.0, 3.0 if lin else 2.0,
                              0.0 if lin else 4.0, 3.0 if lin else 2.0)


def _run(dtype, A, B, P, mode, threads, kernel="auto", gm="hard", gap="affine"):
    b = CLS[dtype](A, B, P, n_threads=threads, gap_model=gap, mode=mode, grad_mode=gm, kernel=kernel)
    b.score_and_grad(keep_paths=True)
    out = {"scores": np.asarray(b.scores()).tobytes(),
           "aligned": [b[i].aligned() for i in range(len(A))],
           "guides": [list(b[i].guide_j) for i in range(len(A))]}
    if gm == "hard":
        out["grads"] = [np.asarray(x).tobytes() for x in b.grads()]
    return out, list(b._inter_plan())[:2]


@pytest.mark.parametrize("dtype", list(CLS))
@pytest.mark.parametrize("mode", ["global", "local", "glocal"])
@pytest.mark.parametrize("threads", [1, 2, 4])
@pytest.mark.parametrize("gap", ["affine", "linear"])
def test_every_route_gives_the_same_results(dtype, mode, threads, gap):
    if gap == "affine" and dtype not in INT:
        pytest.skip("the affine budgets of this file are the integer types'")
    rng = np.random.default_rng(11)
    A, B = _pairs(rng, "dna", 40, 60, 360 if gap == "linear" else 230)
    P = _params("dna", gap)
    for lv in LEVELS:
        ref = None
        for ov in ({}, dict(inter_group_bytes=0), dict(inter_group_bytes=None)):
            with _tuning.override(**ov):
                out, _ = _run(dtype, A, B, P, mode, threads, kernel=lv, gap=gap)
            if ref is None:
                ref = out
            assert out == ref, (lv, ov)


def _plan(dtype, kind, L, mode, threads, n=32, gap="affine", kernel="avx2", **ov):
    rng = np.random.default_rng(L)
    A, B = _pairs(rng, kind, n, L, L)
    with _tuning.override(**ov):
        b = CLS[dtype](A, B, _params(kind, gap), n_threads=threads, gap_model=gap, mode=mode,
                       grad_mode="hard", kernel=kernel)
        return list(b._inter_plan())[:2]


@needs_avx2
@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason="two threads must not share a core")
@pytest.mark.parametrize("dtype", ["int16", "int32"])
@pytest.mark.parametrize("mode", ["global", "local"])
def test_small_alphabet_int16_groups_with_several_threads(dtype, mode):
    # 141 x 141 cells in 16 int16 lanes: 1.9 MB of tables, past the protein budget (1280 KiB)
    # and inside the small-alphabet one (2560 KiB).  An int32 batch's groups are int16's.
    assert _plan(dtype, "dna", 140, mode, 2) == [32, 0]
    assert _plan(dtype, "protein", 140, mode, 2)[0] == 0
    # past it: the own fills
    assert _plan(dtype, "dna", 200, mode, 2)[0] == 0


@needs_avx2
@pytest.mark.parametrize("dtype", ["int16", "int32"])
def test_one_thread_global_small_alphabet_budget(dtype):
    # One thread: Global / Glocal groups stop at the same 2560 KiB; Local keeps the 16 MiB.
    assert _plan(dtype, "dna", 140, "global", 1) == [32, 0]
    assert _plan(dtype, "dna", 250, "global", 1)[0] == 0
    assert _plan(dtype, "dna", 250, "glocal", 1)[0] == 0
    assert _plan(dtype, "dna", 250, "local", 1) == [32, 0]


@needs_avx2
@pytest.mark.parametrize("mode", ["global", "local"])
@pytest.mark.parametrize("threads", [1, 2])
def test_int64_narrow_groups_stop_where_the_own_fill_reaches_int16(mode, threads):
    if threads > 1 and (os.cpu_count() or 1) < 4:
        pytest.skip("two threads must not share a core")
    # 8 int32 lanes, 12 B a cell: 71 x 71 is 484 KB (inside 800 KiB), 121 x 121 1.4 MB.
    assert _plan("int64", "dna", 70, mode, threads) == [32, 0]
    assert _plan("int64", "dna", 120, mode, threads)[0] == 0
    assert _plan("int64", "protein", 120, mode, threads)[0] == 0
    # an explicit budget is taken as given
    assert _plan("int64", "dna", 120, mode, threads, inter_group_bytes=None) == [32, 0]


@needs_avx2
def test_int64_cap_needs_a_pair_int16_holds():
    # Parameters past int16's reach: the own fill stays at int32 lanes, so the group keeps
    # int32's budget (one thread, a small alphabet: 16 MiB).
    rng = np.random.default_rng(3)
    A, B = _pairs(rng, "dna", 32, 120, 120)
    m = np.where(np.eye(4, dtype=bool), 2000.0, -4000.0)
    P = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 4000.0, 2000.0, 4000.0, 2000.0)
    kw = dict(n_threads=1, gap_model="affine", mode="local", grad_mode="hard", kernel="avx2")
    assert list(nwgrad.SeqPairBatchInt64(A, B, P, **kw)._inter_plan())[:2] == [32, 0]
    assert list(nwgrad.SeqPairBatchInt64(A, B, _params("dna"), **kw)._inter_plan())[0] == 0


@needs_avx2
@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason="two threads must not share a core")
@pytest.mark.parametrize("dtype", ["int16", "int32", "float32"])
@pytest.mark.parametrize("mode", ["global", "local"])
def test_linear_small_alphabet_cells_with_several_threads(dtype, mode):
    # Linear gaps, alphabets <= 8: a cell cap in place of the byte budget (85000-90000 cells
    # with one worker a core).  251 x 251 shares -- the byte budget stopped the integers at
    # ~L200 -- and 341 x 341 does not.
    assert _plan(dtype, "dna", 250, mode, 2, gap="linear") == [32, 0]
    assert _plan(dtype, "dna", 340, mode, 2, gap="linear")[0] == 0


@needs_avx2
def test_linear_double_follows_its_grid_own_fill():
    # double's own linear fill is Grid from 150-200 rows and beats the shared one early in
    # Local (27000 cells: L164), late in Global (one thread: 176000 cells).  With the floor
    # off the own fill is the table fill again and the old budget holds.
    if not _tuning.defaults()["grid_float_min_rows"]:
        pytest.skip("no Grid floor at this level")
    assert _plan("double", "dna", 200, "local", 1, gap="linear")[0] == 0
    assert _plan("double", "dna", 200, "global", 1, gap="linear") == [32, 0]
    assert _plan("double", "dna", 200, "local", 1, gap="linear", grid_float_min_rows=0) == [32, 0]
    if (os.cpu_count() or 1) >= 4:
        assert _plan("double", "dna", 200, "local", 2, gap="linear")[0] == 0
        assert _plan("double", "dna", 200, "global", 2, gap="linear") == [32, 0]


@pytest.mark.skipif("sse4" not in LEVELS, reason="needs the sse4 level")
@pytest.mark.parametrize("mode", ["global", "local"])
@pytest.mark.parametrize("threads", [1, 2])
def test_int64_narrow_groups_at_sse4(mode, threads):
    if threads > 1 and (os.cpu_count() or 1) < 4:
        pytest.skip("two threads must not share a core")
    # 4 int32 lanes, 12 B a cell, 400 KiB: 61 x 61 (179 KB) shares, 121 x 121 (703 KB) runs
    # its own fill, at int16 lanes.
    assert _plan("int64", "dna", 60, mode, threads, kernel="sse4") == [32, 0]
    assert _plan("int64", "dna", 120, mode, threads, kernel="sse4")[0] == 0
    assert _plan("int64", "dna", 120, mode, threads, kernel="sse4", inter_group_bytes=None) == [32, 0]


def _has(level):
    try:
        _plan("int16", "dna", 20, "global", 1, n=2, kernel=level)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("mode", ["global", "local"])
def test_avx512_budgets(mode):
    if not _has("avx512"):
        pytest.skip("needs the avx512 level")
    two = (os.cpu_count() or 1) >= 4       # two threads that do not share a core
    # Affine, int16 lanes (192 B a cell): small alphabets share to 3072 KiB with several
    # threads (L126), protein to 1536 KiB (L88).
    if two:
        assert _plan("int16", "dna", 110, mode, 2, kernel="avx512") == [32, 0]
        assert _plan("int32", "dna", 110, mode, 2, kernel="avx512") == [32, 0]
        assert _plan("int16", "dna", 150, mode, 2, kernel="avx512")[0] == 0
        assert _plan("int16", "protein", 80, mode, 2, kernel="avx512") == [32, 0]
        assert _plan("int16", "protein", 110, mode, 2, kernel="avx512")[0] == 0
        # int64: int32-lane groups to 2048 KiB (L102), then the int16-lane own fill.
        assert _plan("int64", "dna", 90, mode, 2, kernel="avx512") == [32, 0]
        assert _plan("int64", "dna", 130, mode, 2, kernel="avx512")[0] == 0
        # Linear, int16 lanes: 49000 cells (L220).
        assert _plan("int16", "dna", 200, mode, 2, gap="linear", kernel="avx512") == [32, 0]
        assert _plan("int32", "dna", 200, mode, 2, gap="linear", kernel="avx512") == [32, 0]
        assert _plan("int16", "dna", 260, mode, 2, gap="linear", kernel="avx512")[0] == 0
    # One thread: int64 leaves its groups past 2048 KiB; linear int16 shares through L700.
    assert _plan("int64", "dna", 200, mode, 1, kernel="avx512")[0] == 0
    assert _plan("int16", "dna", 600, mode, 1, n=32, gap="linear", kernel="avx512") == [32, 0]
    # One thread, floats (192 B a cell): float32 to 32 MiB over small alphabets (L413), 64 MiB
    # otherwise (L584); double to 24 MiB (L357).
    assert _plan("float32", "dna", 380, mode, 1, n=16, kernel="avx512") == [16, 0]
    assert _plan("float32", "dna", 460, mode, 1, n=16, kernel="avx512")[0] == 0
    assert _plan("float32", "protein", 500, mode, 1, n=16, kernel="avx512") == [16, 0]
    assert _plan("double", "dna", 330, mode, 1, n=16, kernel="avx512") == [16, 0]
    assert _plan("double", "dna", 400, mode, 1, n=16, kernel="avx512")[0] == 0
    # One thread, Global: an int16 group over a small alphabet stops at 5632 KiB (L170).
    want = 0 if mode == "global" else 32
    assert _plan("int16", "dna", 220, mode, 1, kernel="avx512")[0] == want


def test_neon_budgets():
    if "neon" not in LEVELS:
        pytest.skip("needs the neon level")
    # int64: int32-lane groups (4 lanes, 48 B a cell) to 400 KiB (L91), then the own fill.
    for mode in ("global", "local"):
        assert _plan("int64", "dna", 80, mode, 1, kernel="neon") == [32, 0]
        assert _plan("int64", "dna", 140, mode, 1, kernel="neon")[0] == 0
        assert _plan("int32", "dna", 140, mode, 1, kernel="neon") == [32, 0]
    # Linear over a small alphabet: Local floats leave the shared fill past 25000 cells
    # (L157), float32 Global past 200000 (L446); the integers stay.
    assert _plan("float32", "dna", 200, "local", 1, gap="linear", kernel="neon")[0] == 0
    assert _plan("double", "dna", 200, "local", 1, gap="linear", kernel="neon")[0] == 0
    assert _plan("float32", "dna", 300, "global", 1, gap="linear", kernel="neon") == [32, 0]
    assert _plan("float32", "dna", 500, "global", 1, gap="linear", kernel="neon")[0] == 0
    assert _plan("int16", "dna", 400, "local", 1, gap="linear", kernel="neon") == [32, 0]
