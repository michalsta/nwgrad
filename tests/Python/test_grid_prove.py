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


# the levels the tier runs at (8 and 16 int16 lanes), as far as this CPU has them
TIER_LEVELS = [lv for lv in ("sse2", "sse4", "avx2") if lv in nwgrad.available_isa_levels()]


def _run(cls, A, B, p, mode, grad, tb, threads=1, kernel=None, gap="affine"):
    kw = {} if kernel is None else {"kernel": kernel}   # None: the default, or the forced sweep's
    b = cls(A, B, p, n_threads=threads, gap_model=gap, mode=mode, grad_mode=grad, traceback=tb, **kw)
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


@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("cn", CLASSES)
@pytest.mark.parametrize("tb", ["auto", "grid"])
@pytest.mark.parametrize("scale", [6, 9, 14, 40])
def test_on_equals_off(cn, tb, scale, gap, prove_switch):
    rng = np.random.default_rng(1000 + scale)
    A, B = _pairs(rng, 3, 1500)
    A[1], B[1] = A[1][:900], B[1][:700]          # ragged
    p = _params(scale)
    cls = getattr(nwgrad, cn)
    for grad in ("none", "hard"):
        E._grid_prove_stats(True, 0)
        off = _run(cls, A, B, p, "local", grad, tb, gap=gap)
        assert E._grid_prove_stats()[0] == 0
        E._grid_prove_stats(True, 1)
        on = _run(cls, A, B, p, "local", grad, tb, gap=gap)
        assert on == off
        E._grid_prove_stats(True, 1)
        on3 = _run(cls, A, B, p, "local", grad, tb, threads=3, gap=gap)
        assert on3 == off


@pytest.mark.parametrize("kernel", TIER_LEVELS)
def test_the_tier_runs_for_linear_gaps(kernel, prove_switch):
    rng = np.random.default_rng(17)
    A, B = _pairs(rng, 2, 1500)
    I32 = nwgrad.SeqPairBatchInt32
    E._grid_prove_stats(True, 0)
    off = _run(I32, A, B, _params(9), "local", "hard", "auto", kernel=kernel, gap="linear")
    E._grid_prove_stats(True, 1)
    assert _run(I32, A, B, _params(9), "local", "hard", "auto", kernel=kernel, gap="linear") == off
    assert E._grid_prove_stats(True) == (2, 0)
    A2, B2 = [A[0], A[1]], [A[0], B[1]]           # a self-pair: 36000 at scale 12
    E._grid_prove_stats(True, 0)
    off = _run(I32, A2, B2, _params(12), "local", "hard", "auto", kernel=kernel, gap="linear")
    E._grid_prove_stats(True, 1)
    assert _run(I32, A2, B2, _params(12), "local", "hard", "auto", kernel=kernel, gap="linear") == off
    runs, failed = E._grid_prove_stats(True)
    assert failed == 1 and runs in (1, 2)


@pytest.mark.parametrize("kernel", TIER_LEVELS)
def test_the_tier_runs_and_refuses(kernel, prove_switch):
    # (the kernel is named: the counts below are the tier's at that level, whatever backend
    # a forced sweep has made the default)
    rng = np.random.default_rng(7)
    A, B = _pairs(rng, 2, 1500)
    I32 = nwgrad.SeqPairBatchInt32
    # scores ~1.2 * scale a residue: at scale 9 both pairs fit int16
    E._grid_prove_stats(True, 1)
    _run(I32, A, B, _params(9), "local", "none", "auto", kernel=kernel)
    assert E._grid_prove_stats(True) == (2, 0)
    # scale 40: not eligible at all (the ramp's headroom would leave the scores no room)
    _run(I32, A, B, _params(40), "local", "none", "auto", kernel=kernel)
    assert E._grid_prove_stats(True) == (0, 0)
    # scale 12: 36000 for an identical pair, past the top; the proof fails, the answer holds
    A2, B2 = [A[0], A[1]], [A[0], B[1]]
    off = None
    for mode in (0, 1):
        E._grid_prove_stats(True, mode)
        r = _run(I32, A2, B2, _params(12), "local", "hard", "auto", kernel=kernel)
        if mode == 0:
            off = r
    assert r == off
    runs, failed = E._grid_prove_stats(True)
    assert failed == 1 and runs in (1, 2)   # (the other pair may be held off once, by length)
    # again and again: the pair that failed is held off by itself (tried after 1, 3, 7, ...
    # calls), its neighbour of the same length runs the tier every time but perhaps the first
    runs = failed = 0
    for _ in range(9):
        assert _run(I32, A2, B2, _params(12), "local", "hard", "auto", kernel=kernel) == off
        r, f = E._grid_prove_stats(True)
        runs += r
        failed += f
    assert 1 <= failed <= 3 and runs - failed >= 8


@pytest.mark.parametrize("kernel", ["scalar_fallback"] + [lv for lv in ("avx512", "neon") if lv in nwgrad.available_isa_levels()])
def test_levels_without_the_tier(kernel, prove_switch):
    rng = np.random.default_rng(8)
    A, B = _pairs(rng, 2, 1500)
    E._grid_prove_stats(True, 1)
    _run(nwgrad.SeqPairBatchInt32, A, B, _params(9), "local", "none", "auto", kernel=kernel)
    assert E._grid_prove_stats(True)[0] == 0


def _sunk(rng, n, length):
    # unrelated pairs: with -4 against +2 their Global / Glocal scores lie far below zero
    al = list("ACGT")
    return (["".join(rng.choice(al, size=length)) for _ in range(n)],
            ["".join(rng.choice(al, size=length + 40)) for _ in range(n)])


@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("mode", ["global", "glocal"])
@pytest.mark.parametrize("cn", CLASSES)
@pytest.mark.parametrize("scale", [3, 6, 9])
def test_global_and_glocal_on_equals_off(cn, mode, scale, gap, prove_switch):
    rng = np.random.default_rng(2000 + scale)
    A, B = _pairs(rng, 2, 1500)
    A2, B2 = _sunk(rng, 1, 1300)
    A, B = A + A2 + [A[0] + A[1][:300]], B + B2 + [B[0]]      # related, unrelated, a long end gap
    p = _params(scale)
    cls = getattr(nwgrad, cn)
    for grad in ("none", "hard"):
        E._grid_prove_stats(True, 0)
        off = _run(cls, A, B, p, mode, grad, "auto", gap=gap)
        assert E._grid_prove_stats()[0] == 0
        E._grid_prove_stats(True, 1)
        assert _run(cls, A, B, p, mode, grad, "auto", gap=gap) == off
        assert _run(cls, A, B, p, mode, grad, "auto", threads=3, gap=gap) == off


@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("kernel", TIER_LEVELS)
def test_glocal_takes_the_tier_and_refuses_sunk_scores(kernel, gap, prove_switch):
    # Scale 7, 1500 residues: G = 2 * 7 * 1500 = 21000 and the ramp's headroom fit int16
    # together (at scale 9 they do not, and the pair is not eligible at all).
    rng = np.random.default_rng(23)
    A, B = _pairs(rng, 2, 1500)
    I32 = nwgrad.SeqPairBatchInt32
    E._grid_prove_stats(True, 1)
    _run(I32, A, B, _params(7), "glocal", "none", "auto", kernel=kernel, gap=gap)
    assert E._grid_prove_stats(True) == (2, 0)
    # No letter in common: the optimum gaps all of A, about -14 * 1500 = -21000, below
    # G - 32768 = -11768.  The proof fails and the wide fill answers.
    A2 = ["".join(rng.choice(list("AC"), size=1500))]
    B2 = ["".join(rng.choice(list("GT"), size=1540))]
    E._grid_prove_stats(True, 0)
    off = _run(I32, A2, B2, _params(7), "glocal", "hard", "auto", kernel=kernel, gap=gap)
    E._grid_prove_stats(True, 1)
    assert _run(I32, A2, B2, _params(7), "glocal", "hard", "auto", kernel=kernel, gap=gap) == off
    assert E._grid_prove_stats(True) == (1, 1)
