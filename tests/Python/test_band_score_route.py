"""Global score-only, small alphabets: pairs the adaptive band can take leave the shared
score kernel (band_score_own, simd_levels.hpp).  Routing only: scores are the same on
every route; the plan's routing is checked where the level's table has the rule (AVX2),
and elsewhere it must not move anything.
"""
import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning

CLS = {"float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble}
# (dtype, gap) -> min(len A, len B) from which AVX2 sends a band pair to its own fill
AVX2_FROM = {("float32", "affine"): 600, ("float32", "linear"): 300,
             ("double", "affine"): 350, ("double", "linear"): None}   # double linear: its cell cap


def _params(gap, go=4.0):
    m = np.where(np.eye(4, dtype=bool), 2.0, -4.0)
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), go, 2.0, go, 2.0)


def _pairs(n, L, seed, short_a=False):
    rng = np.random.default_rng(seed)
    S = np.array(list("ACGT"))
    A, B = [], []
    for _ in range(n):
        a = "".join(S[rng.integers(0, 4, 22 if short_a else L)])
        b = list(a if not short_a else "".join(S[rng.integers(0, 4, L)]))
        if not short_a:
            for k in range(len(b)):
                if rng.random() < 0.1:
                    b[k] = S[rng.integers(0, 4)]
        A.append(a); B.append("".join(b))
    return A, B


def _levels():
    return [lv for lv in nwgrad.available_isa_levels() if lv != "scalar_fallback"]


@pytest.mark.parametrize("dtype", ["float32", "double"])
@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("L", [320, 640])
def test_band_pairs_route_and_scores(dtype, gap, L):
    A, B = _pairs(16, L, seed=L)
    P = _params(gap)
    for lv in _levels():
        b = CLS[dtype](A, B, P, n_threads=2, gap_model=gap, mode="global", grad_mode="none", kernel=lv)
        on = b._inter_plan(score_only=True)
        with _tuning.override(band_global=0):
            off = b._inter_plan(score_only=True)   # the plan rebuilds: the band is its key
        if lv == "avx2" and AVX2_FROM[(dtype, gap)] is not None:
            if L >= AVX2_FROM[(dtype, gap)]:
                assert on[:2] == [0, len(A)], (lv, on, off)
            else:
                assert on == off, (lv, on, off)
        elif lv != "avx2":
            assert on == off, (lv, on, off)
        ref = None
        for ov in ({}, {"band_global": 0}, {"inter_score_small_cells": None}, {"inter_score_small_cells": 0}):
            with _tuning.override(**ov):
                b.score_and_grad()
                s = np.abs(np.asarray(b.scores()))
            ref = s if ref is None else ref
            assert np.array_equal(s, ref), (lv, ov)


def test_rule_needs_what_the_band_needs():
    if "avx2" not in nwgrad.available_isa_levels():
        pytest.skip("the rule is in the AVX2 table")
    A, B = _pairs(16, 400, seed=7)
    b = nwgrad.SeqPairBatchDouble(A, B, _params("affine"), n_threads=2, mode="global", grad_mode="none", kernel="avx2")
    assert b._inter_plan(score_only=True)[:2] == [0, 16]
    # a negative gap open: the band refuses it, the pairs share again (set_params rebuilds)
    b.set_params(_params("affine", go=-1.0))
    assert b._inter_plan(score_only=True)[0] > 0
    b.set_params(_params("affine"))
    assert b._inter_plan(score_only=True)[:2] == [0, 16]
    # an explicit inter_score_small_cells decides alone
    with _tuning.override(inter_score_small_cells=None):
        assert b._inter_plan(score_only=True)[:2] == [16, 0]
    # under band_min_len, mode 1 does not route
    with _tuning.override(band_min_len=1000):
        assert b._inter_plan(score_only=True)[0] > 0
    # Local and short-A pairs are not the band's: unchanged
    loc = nwgrad.SeqPairBatchDouble(A, B, _params("affine"), n_threads=2, mode="local", grad_mode="none", kernel="avx2")
    with _tuning.override(band_global=0):
        lref = loc._inter_plan(score_only=True)
    assert loc._inter_plan(score_only=True) == lref
    A2, B2 = _pairs(64, 1000, seed=8, short_a=True)
    s22 = nwgrad.SeqPairBatchDouble(A2, B2, _params("affine"), n_threads=2, mode="global", grad_mode="none", kernel="avx2")
    with _tuning.override(band_global=0):
        sref = s22._inter_plan(score_only=True)
    assert s22._inter_plan(score_only=True) == sref
    # tracked: no band
    tr = nwgrad.SeqPairBatchDouble(A, B, _params("affine"), n_threads=2, mode="global", grad_mode="none",
                                   kernel="avx2", tracks=[[0] * len(a) for a in A])
    with _tuning.override(band_global=0):
        tref = tr._inter_plan(score_only=True)
    assert tr._inter_plan(score_only=True) == tref


@pytest.mark.parametrize("gap", ["affine", "linear"])
def test_streaming_align_scores(gap):
    A, B = _pairs(24, 400, seed=11)
    P = _params(gap)
    for lv in _levels():
        b = nwgrad.SeqPairBatchDouble(n_threads=2, traceback="auto", gap_model=gap, mode="global", grad_mode="none")
        r1 = b.align(A, B, P, kernel=lv)
        with _tuning.override(band_global=0):
            r0 = b.align(A, B, P, kernel=lv)
        assert np.array_equal(np.abs(np.asarray(r1.scores)), np.abs(np.asarray(r0.scores))), lv


@pytest.mark.parametrize("dtype", ["float32", "double"])
def test_unrelated_pairs_keep_the_shared_kernel(dtype):
    """The plan asks the band (BatchEngine::band_probe_): pairs it declines stay shared."""
    if "avx2" not in nwgrad.available_isa_levels():
        pytest.skip("the rule is in the AVX2 table")
    rng = np.random.default_rng(3)
    S = np.array(list("ACGT"))
    n, L = 40, 700
    A = ["".join(S[rng.integers(0, 4, L)]) for _ in range(n)]
    U = ["".join(S[rng.integers(0, 4, L)]) for _ in range(n)]
    R = _pairs(n, L, seed=5)
    P = _params("affine")
    with _tuning.override(band_global=1):
        unrel = CLS[dtype](A, U, P, n_threads=2, mode="global", grad_mode="none", kernel="avx2")
        rel = CLS[dtype](R[0], R[1], P, n_threads=2, mode="global", grad_mode="none", kernel="avx2")
        # float32: L700 is past the AVX2 affine score cap (220000 cells, 2026-12-27), so the
        # unrelated pairs run their own score too; double has no cap and keeps the probe's say.
        assert unrel._inter_plan(score_only=True)[:2] == ([n, 0] if dtype == "double" else [0, n])
        assert rel._inter_plan(score_only=True)[:2] == [0, n]
        unrel.score_and_grad(); s1 = np.abs(np.asarray(unrel.scores()))
        r1 = unrel.align(A, U, P, kernel="avx2")
    with _tuning.override(band_global=0):
        unrel.score_and_grad(); s0 = np.abs(np.asarray(unrel.scores()))
        r0 = unrel.align(A, U, P, kernel="avx2")
    assert np.array_equal(s1, s0)
    assert np.array_equal(np.abs(np.asarray(r1.scores)), np.abs(np.asarray(r0.scores)))
