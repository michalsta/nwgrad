"""Grid below hb_cutoff for the floating types (gate ``grid_float_min_rows``): pairs of
150-512 rows in float32 / double run Grid where they ran the Pointers fill.  Grid is
Pointers' result, so everything -- scores, paths, guides, gradients -- must be the same
bits with the floor on, off and forced to 1, at every level, mode and fill."""
import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning
from nwgrad.matrices import BLOSUM62

LEVELS = [lv for lv in nwgrad.available_isa_levels() if lv != "scalar_fallback"]
CLS = {"float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble}


@pytest.fixture(autouse=True)
def _reset():
    _tuning.reset_gates()
    _tuning.set_gate("band_global", 0)     # (the band would take Global pairs first)
    yield
    _tuning.reset_gates()


def _pairs(rng, kind, n, lo, hi):
    al = list("ACDEFGHIKLMNPQRSTVWY") if kind == "protein" else list("ACGT")
    A, B = [], []
    for _ in range(n):
        a = rng.choice(al, int(rng.integers(lo, hi)))
        keep = rng.random(len(a)) > 0.06
        b = np.where(rng.random(len(a)) < 0.2, rng.choice(al, len(a)), a)[keep]
        if rng.random() < 0.25:
            b = rng.choice(al, int(rng.integers(lo, hi)))
        A.append("".join(a)); B.append("".join(b) or al[0])
    return A, B


def _params(kind, gap="affine"):
    go = 0.0 if gap == "linear" else None
    if kind == "protein":
        return nwgrad.AlignParams(BLOSUM62, 11.0 if go is None else go, 1.0 if go is None else 4.0,
                                  11.0 if go is None else go, 1.0 if go is None else 4.0)
    m = np.where(np.eye(4, dtype=bool), 2.0, -4.0)      # many ties
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 4.0 if go is None else go, 2.0,
                              4.0 if go is None else go, 2.0)


def _run(cls, A, B, P, gm, fill, **kw):
    b = cls(A, B, P, grad_mode=gm, **kw)
    b.fill = fill
    b.score_and_grad(keep_paths=True)
    out = {"scores": np.asarray(b.scores()).tobytes(),
           "aligned": [b[i].aligned() for i in range(len(A))],
           "coords": [b[i].coordinates().tolist() for i in range(len(A))],
           "guides": [list(b[i].guide_j) for i in range(len(A))]}
    if gm == "hard":
        out["grads"] = [np.asarray(x).tobytes() for x in b.grads()]
    return out


@pytest.mark.parametrize("dtype", list(CLS))
@pytest.mark.parametrize("mode", ["global", "local", "glocal"])
@pytest.mark.parametrize("kind", ["dna", "protein"])
@pytest.mark.parametrize("gap", ["affine", "linear"])
def test_floor_moves_no_result(dtype, mode, kind, gap):
    rng = np.random.default_rng({"dna": 1, "protein": 2}[kind])
    A, B = _pairs(rng, kind, 14, 120, 520)
    P = _params(kind, gap)
    for lv in LEVELS:
        for fill in ("striped", "interpair"):
            for gm in ("hard", "none"):
                kw = dict(gap_model=gap, mode=mode, kernel=lv, n_threads=2)
                ref = None
                for floor in ("default", 0, 1, 300):
                    with _tuning.override(grid_float_min_rows=floor):
                        got = _run(CLS[dtype], A, B, P, gm, fill, **kw)
                    ref = got if ref is None else ref
                    assert got == ref, (lv, fill, gm, floor)


def test_gate_surface():
    d = _tuning.defaults()["grid_float_min_rows"]
    assert d in (None, 0, 200)        # None: no floor at this level (AVX-512, AArch64)
    assert _tuning.get_gate("grid_float_min_rows") == "default"


def test_double_one_thread_budget_follows_the_floor():
    # One thread, double: pairs whose own fill is Grid leave the shared fill at 8 MiB of
    # tables; with the floor off they stay (the level's budget).  Same results either way.
    lv = nwgrad.get_isa_level()
    if not _tuning.defaults()["grid_float_min_rows"]:
        pytest.skip("no floor at this level")
    rng = np.random.default_rng(5)
    al = list("ACGT")
    w = {"avx2": 4, "avx512": 8}.get(lv, 2)
    L = 420 if w == 2 else 350
    A = ["".join(rng.choice(al, L)) for _ in range(8)]
    B = ["".join(rng.choice(al, L)) for _ in range(8)]
    P = _params("dna")
    out = {}
    for floor in ("default", 0):
        with _tuning.override(grid_float_min_rows=floor, inter_min_fill=0):
            # kernel=lv: the lengths above are sized for the default level; the suite's
            # backend sweep would otherwise run this batch at another one (an AVX2-only
            # machine swept to sse2 failed the plan assertion below, Windows CI 2026-12-25).
            b = nwgrad.SeqPairBatchDouble(A, B, P, n_threads=1, gap_model="affine", mode="global", grad_mode="hard",
                                          kernel=lv)
            b.score_and_grad(keep_paths=True)
            out[floor] = (b._inter_plan()[:2], np.asarray(b.scores()).tobytes(),
                          [b[i].aligned() for i in range(8)], [np.asarray(x).tobytes() for x in b.grads()])
    assert out["default"][1:] == out[0][1:]
    cells = (L + 1) * (L + 1)
    if 8192 * 1024 < cells * w * 24 <= 16384 * 1024:
        assert out["default"][0][0] == 0, out
        # With the floor off they share -- except at the SSE levels, where the one-thread
        # float budget also follows the machine's cache (cache_half_kb) and may keep them
        # on their own fills either way (cudak: 5.4 MiB).
        if w != 2:
            assert out[0][0][0] > 0, out
