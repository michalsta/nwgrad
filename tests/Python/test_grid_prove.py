"""The proving int16 Grid: Local affine paths of integer (and float32) batches whose pairs
int16's a-priori bound refuses.  On or off, the result is the same to the bit; the counters
say the tier ran, and that a pair scoring past int16's top was sent back to the wide fill."""
import numpy as np
import pytest

import nwgrad
from nwgrad import nwgrad_ext as E


def _pairs(rng, n, length, sub=0.12, indel=0.03):
    A, B = [], []
    for _ in range(n):
        a = "".join(rng.choice(list("ACGT"), size=length))
        b = []
        for c in a:
            r = rng.random()
            if r < indel:
                continue
            if r < 2 * indel:
                b.append(rng.choice(list("ACGT")))
            b.append(rng.choice(list("ACGT")) if rng.random() < sub else c)
        A.append(a)
        B.append("".join(b))
    return A, B


def _params(scale):
    m = np.full((4, 4), -4.0 * scale)
    np.fill_diagonal(m, 2.0 * scale)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, "ACGT"))
    p.gap_open_a = p.gap_open_b = 4.0 * scale
    p.gap_extend_a = p.gap_extend_b = 2.0 * scale
    return p


def _run(cls, A, B, p, mode, grad, tb, threads=1):
    b = cls(A, B, p, n_threads=threads, gap_model="affine", mode=mode, grad_mode=grad, traceback=tb)
    b.score_and_grad(keep_paths=True)
    out = [np.asarray(b.scores(), dtype=np.float64).tobytes(), tuple(b.cigars()),
           tuple(tuple(b[i].coordinates().ravel().tolist()) for i in range(len(A)))]
    if grad == "hard":
        g = b.compute_grad()
        out.append(np.asarray(g.matrix.to_matrix()).tobytes())
        out.append((g.gap_open_a, g.gap_extend_a, g.gap_open_b, g.gap_extend_b))
    return out


@pytest.fixture
def prove_switch():
    yield
    E._grid_prove_stats(True, -1)


CLASSES = ["SeqPairBatchInt32", "SeqPairBatchInt64", "SeqPairBatch"]


@pytest.mark.parametrize("cn", CLASSES)
@pytest.mark.parametrize("tb", ["auto", "grid"])
@pytest.mark.parametrize("scale", [6, 9, 14, 40])
def test_on_equals_off(cn, tb, scale, prove_switch):
    rng = np.random.default_rng(1000 + scale)
    A, B = _pairs(rng, 3, 1500)
    A[1], B[1] = A[1][:900], B[1][:700]          # ragged
    p = _params(scale)
    cls = getattr(nwgrad, cn)
    for grad in ("none", "hard"):
        E._grid_prove_stats(True, 0)
        off = _run(cls, A, B, p, "local", grad, tb)
        assert E._grid_prove_stats()[0] == 0
        E._grid_prove_stats(True, 1)
        on = _run(cls, A, B, p, "local", grad, tb)
        assert on == off
        E._grid_prove_stats(True, 1)
        on3 = _run(cls, A, B, p, "local", grad, tb, threads=3)
        assert on3 == off


def test_the_tier_runs_and_refuses(prove_switch):
    if nwgrad.simd_isa() not in ("avx2", "sse4", "sse2"):
        pytest.skip("the proving Grid runs at the 8- and 16-lane x86 levels")
    rng = np.random.default_rng(7)
    A, B = _pairs(rng, 2, 1500)
    # scores ~1.1 * scale a residue: scale 9 fits int16 (~15000), scale 40 does not
    E._grid_prove_stats(True, 1)
    _run(nwgrad.SeqPairBatchInt32, A, B, _params(9), "local", "none", "auto")
    runs, failed = E._grid_prove_stats(True)
    assert runs == 2 and failed == 0
    # scale 12: 36000 for an identical pair, past the top; the proof fails, the answer holds
    A2, B2 = [A[0], A[1]], [A[0], B[1]]
    off = None
    for mode in (0, 1):
        E._grid_prove_stats(True, mode)
        r = _run(nwgrad.SeqPairBatchInt32, A2, B2, _params(12), "local", "hard", "auto")
        if mode == 0:
            off = r
    assert r == off
    runs, failed = E._grid_prove_stats(True)
    assert failed == 1 and runs in (1, 2)   # (the other pair may be held off once, by length)
    # again and again: the pair that failed is held off by itself (tried after 1, 3, 7, ...
    # calls), its neighbour of the same length runs the tier every time but perhaps the first
    runs = failed = 0
    for _ in range(9):
        assert _run(nwgrad.SeqPairBatchInt32, A2, B2, _params(12), "local", "hard", "auto") == off
        r, f = E._grid_prove_stats(True)
        runs += r
        failed += f
    assert 1 <= failed <= 3 and runs - failed >= 8


@pytest.mark.parametrize("mode", ["global", "glocal"])
def test_other_modes_never_take_it(mode, prove_switch):
    rng = np.random.default_rng(11)
    A, B = _pairs(rng, 2, 1200)
    E._grid_prove_stats(True, 1)
    _run(nwgrad.SeqPairBatchInt32, A, B, _params(14), mode, "none", "auto")
    assert E._grid_prove_stats(True)[0] == 0
