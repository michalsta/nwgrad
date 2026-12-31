"""Float score-only batches over small alphabets, Local and Glocal: the shared kernel is
kept by the ROW LENGTH (len B), not by the cells (score_row_cap, simd_levels.hpp; AVX2 and
SSE); float32 affine Global pairs of a wide shape share at any size (score_wide_shared).
Routing only: the scores are the own fills' under every route.  The rule itself is checked
in tests/cpp/test_score_gate.cpp (the plan does not show a gate that acts in the worker)."""
import zlib

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning

CLASSES = {"float32": "SeqPairBatch", "float64": "SeqPairBatchDouble"}
DNA = "ACGT"


@pytest.fixture(autouse=True)
def _gates():
    _tuning.reset_gates()
    yield
    _tuning.reset_gates()


def fixture(rng, rows, cols, n):
    S = np.array(list(DNA))
    A, B = [], []
    for _ in range(n):
        a = S[rng.integers(0, 4, rows)]
        b = S[rng.integers(0, 4, cols)]
        k = min(rows, cols)
        o = int(rng.integers(0, cols - k + 1))
        hit = a[:k].copy()
        m = rng.random(k) < 0.2
        hit[m] = S[rng.integers(0, 4, int(m.sum()))]
        b[o:o + k] = hit
        A.append("".join(a))
        B.append("".join(b))
    return A, B


def params(gap):
    go, ge = (1.48, 0.74) if gap == "affine" else (0.0, 0.74)
    m = np.where(np.eye(4, dtype=bool), 0.74, -1.11)       # non-integral: the float lanes run
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), go, ge, go, ge)


def batch(dtype, A, B, gap, mode, threads):
    return getattr(nwgrad, CLASSES[dtype])(A, B, params(gap), n_threads=threads, gap_model=gap, mode=mode,
                                           grad_mode="none")


def scores(dtype, A, B, gap, mode, threads):
    b = batch(dtype, A, B, gap, mode, threads)
    b.score_and_grad()
    return np.array(b.scores())


@pytest.mark.parametrize("dtype", list(CLASSES))
@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("mode", ["local", "glocal", "global"])
@pytest.mark.parametrize("shape", [(22, 60), (22, 120), (22, 240), (22, 450), (48, 300), (150, 150), (200, 380),
                                   (60, 4200), (650, 1400)])
def test_scores_are_the_own_fills(dtype, gap, mode, shape):
    rng = np.random.default_rng(zlib.crc32(repr((dtype, gap, mode, shape)).encode()))
    A, B = fixture(rng, shape[0], shape[1], 40 if shape[1] < 1000 else 12)
    _tuning.set_gate("inter_score_small_cells", 0)             # every pair on its own fill
    ref = scores(dtype, A, B, gap, mode, 1)
    _tuning.set_gate("inter_score_small_cells", None)          # every pair shared
    np.testing.assert_array_equal(scores(dtype, A, B, gap, mode, 1), ref)
    _tuning.reset_gates()
    for threads in (1, 3):                                     # the compiled route
        np.testing.assert_array_equal(scores(dtype, A, B, gap, mode, threads), ref)


def test_override_still_gives_the_own_scores():
    A, B = fixture(np.random.default_rng(1), 22, 1000, 64)
    ref = None
    for cells in (0, None, "default"):
        _tuning.set_gate("inter_score_small_cells", cells)
        got = scores("float32", A, B, "affine", "glocal", 1)
        ref = got if ref is None else ref
        np.testing.assert_array_equal(got, ref)
