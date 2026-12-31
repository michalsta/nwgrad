"""Score-only groups of FEW ROWS (a short A against a long B) stay on the shared kernel
whatever their cell count (score_short_rows, simd_levels.hpp; AVX2), and a linear Local
group of them is not handed to the per-pair int8 tier (BatchEngine::int8_own_).  Routing
only: the scores must be the own fills' bit for bit, under every route."""
import zlib

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning

CLASSES = {"float32": "SeqPairBatch", "float64": "SeqPairBatchDouble", "int16": "SeqPairBatchInt16",
           "int32": "SeqPairBatchInt32", "int64": "SeqPairBatchInt64"}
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
        a = S[rng.integers(0, 4, rows + int(rng.integers(-3, 4)))]
        b = S[rng.integers(0, 4, cols + int(rng.integers(-40, 41)))]
        o = int(rng.integers(0, len(b) - len(a)))
        hit = a.copy()
        m = rng.random(len(a)) < 0.2
        hit[m] = S[rng.integers(0, 4, int(m.sum()))]
        b[o:o + len(a)] = hit
        A.append("".join(a))
        B.append("".join(b))
    return A, B


def params(gap, mode, frac):
    ma, mi, go, ge = (2, -4, 4, 2) if gap == "affine" else ((0, -1, 0, 1) if mode == "global" else (1, -1, 0, 1))
    k = 0.37 if frac else 1.0
    m = np.where(np.eye(4, dtype=bool), ma * k, mi * k)
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), go * k, ge * k, go * k, ge * k)


def scores(cls, A, B, p, gap, mode, threads):
    b = getattr(nwgrad, cls)(A, B, p, n_threads=threads, gap_model=gap, mode=mode, grad_mode="none")
    b.score_and_grad()
    return np.array(b.scores())


@pytest.mark.parametrize("dtype", list(CLASSES))
@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("mode", ["global", "local", "glocal"])
@pytest.mark.parametrize("rows", [22, 48, 49, 100])
def test_short_rows_scores_are_the_own_fills(dtype, gap, mode, rows):
    rng = np.random.default_rng(zlib.crc32(repr((dtype, gap, mode, rows)).encode()))
    A, B = fixture(rng, rows, 1300, 70)
    for frac in ((False, True) if dtype.startswith("float") else (False,)):
        p = params(gap, mode, frac)
        _tuning.set_gate("inter_score_small_cells", 0)          # every pair on its own fill
        ref = scores(CLASSES[dtype], A, B, p, gap, mode, 1)
        _tuning.reset_gates()
        for threads in (1, 3):
            got = scores(CLASSES[dtype], A, B, p, gap, mode, threads)   # the compiled route
            assert got.tobytes() == ref.tobytes() or np.array_equal(got, ref)
            np.testing.assert_array_equal(got, ref)
        _tuning.set_gate("inter_min_fill", None)                # underfilled groups share too
        got = scores(CLASSES[dtype], A[:5], B[:5], p, gap, mode, 1)
        np.testing.assert_array_equal(got, ref[:5])
        _tuning.reset_gates()


@pytest.mark.parametrize("level", ["scalar_fallback", "sse2", "sse4", "avx2", "avx512", "neon"])
def test_short_rows_every_level(level):
    """The same scores at every level the CPU runs (the rule itself is AVX2's)."""
    try:
        nwgrad.SeqPairBatchInt16(["ACGT"], ["ACGT"], params("linear", "local", False), n_threads=1,
                                 gap_model="linear", mode="local", grad_mode="none", kernel=level)
    except ValueError:
        pytest.skip(level + " not available")
    rng = np.random.default_rng(11)
    A, B = fixture(rng, 22, 1300, 70)
    for dtype in ("int16", "int32", "float32"):
        for gap in ("affine", "linear"):
            for mode in ("global", "local"):
                p = params(gap, mode, False)
                kw = dict(n_threads=1, gap_model=gap, mode=mode, grad_mode="none")
                b = getattr(nwgrad, CLASSES[dtype])(A, B, p, kernel=level, **kw)
                b.score_and_grad()
                r = getattr(nwgrad, CLASSES[dtype])(A, B, p, kernel="scalar_fallback", **kw)
                r.score_and_grad()
                np.testing.assert_array_equal(np.array(b.scores()), np.array(r.scores()))
