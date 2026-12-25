"""The linear path walk over an H table is the Pointers walk, move for move.

A linear Global or Glocal problem whose fill kept the H table (the shared fill, the scalar
fill of short rows, the leveled fill under `auto` up to 2 MiB) is walked by float-equality
tests in a fixed order (diagonal, else up, else left); the Pointers traceback reads
direction codes recorded by the fill in the same order.  The two must give one path, ties
included: paths, guides, stored paths (the batch's run-length ops and a tracked batch's
packed moves) and the sums replayed from them.

Written for a branch-free form of the H walk that was measured and not adopted (AGENTS.md,
"The linear path walk without branches"); kept because it pins the contract any walk
there must meet.  A planted "up wins a tie with the diagonal" in that walk failed 83 of
its then 86 cases.

Sizes: both sequences from empty to a few dozen residues (row 0 / column 0 runs, one-row
and one-column tables), and a few hundred.
"""
import numpy as np
import pytest

import nwgrad

LEVELS = nwgrad.available_isa_levels()
CLS = {"float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble, "int16": nwgrad.SeqPairBatchInt16,
       "int32": nwgrad.SeqPairBatchInt32, "int64": nwgrad.SeqPairBatchInt64}
ALPHA = "ACGT"


def _params(K, rng, ties):
    if ties:   # match +1, mismatch -1, extends 1: every cell is a tie between moves
        mats = np.where(np.eye(4, dtype=bool), 1.0, -1.0)[None].repeat(K, 0)
        gaps = np.tile([0.0, 1.0, 0.0, 1.0], (K, 1))
    else:
        mats = rng.integers(-4, 5, (K, 4, 4)).astype(float)
        gaps = np.zeros((K, 4))
        gaps[:, 1] = rng.integers(0, 4, K)
        gaps[:, 3] = rng.integers(0, 4, K)
    return nwgrad.AlignParams.from_arrays(mats, gaps, ALPHA)


def _pairs(rng, lens_a, lens_b):
    al = list(ALPHA)
    A, B = [], []
    for la, lb in zip(lens_a, lens_b):
        b = rng.choice(al, int(lb))
        # A related to B where it can be (long diagonal runs), else unrelated
        if la <= lb and la > 0 and rng.random() < 0.6:
            o = int(rng.integers(0, lb - la + 1))
            a = b[o:o + la].copy()
            flip = rng.random(la) < 0.2
            a[flip] = rng.choice(al, int(flip.sum()))
        else:
            a = rng.choice(al, int(la))
        A.append("".join(a)); B.append("".join(b))
    return A, B


def _out(t, A, B, p, tb, fill, kern, tracks, grad, mode="global"):
    kw = dict(tracks=tracks) if tracks is not None else {}
    b = CLS[t](A, B, p, gap_model="linear", mode=mode, grad_mode=grad, n_threads=2, kernel=kern,
               traceback=tb, **kw)
    b.fill = fill
    b.score_and_grad(keep_paths=True)
    out = [np.asarray(b.scores()).tobytes()]
    if grad == "hard":
        g = b.weighted_grad(np.linspace(0.5, 1.5, len(A)))
        out += [np.asarray(g.matrices).tobytes(), np.asarray(g.gaps).tobytes()]
    for i in range(len(A)):
        out += [b[i].aligned(), b[i].cigar(), list(b[i].guide_j)]
    return out


def _lens(rng, n, lo, hi):
    return rng.integers(lo, hi + 1, n)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("t", list(CLS))
@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("mode", ["global", "glocal"])
def test_h_walk_is_the_pointers_walk(level, t, tracked, ties, mode):
    rng = np.random.default_rng(len(level) * 11 + len(t) * 5 + 2 * tracked + ties + 100 * len(mode))
    K = 3 if tracked else 1
    p = _params(K, rng, ties)
    n = 240
    la, lb = _lens(rng, n, 0, 30), _lens(rng, n, 0, 60)
    la[:6] = [0, 0, 1, 1, 5, 30]; lb[:6] = [0, 7, 0, 1, 1, 1]     # empty sides, one row, one column
    A, B = _pairs(rng, la, lb)
    tracks = [list(rng.integers(0, K, len(a))) for a in A] if tracked else None
    for grad in ("none", "hard"):
        ref = _out(t, A, B, p, "pointers", "striped", level, tracks, grad, mode)
        for fill in ("interpair", "striped", "rowwise"):
            assert _out(t, A, B, p, "auto", fill, level, tracks, grad, mode) == ref, (fill, grad)


@pytest.mark.parametrize("mode", ["global", "glocal"])
@pytest.mark.parametrize("t", ["float32", "int16", "int32"])
def test_longer_pairs(t, mode):
    # a few hundred residues a side, on a row-major H table (scalar backend) and the leveled one
    rng = np.random.default_rng(len(t))
    p = _params(1, rng, True)
    la = np.array([254, 255, 256, 300, 255, 256, 20, 300])
    lb = np.array([254, 255, 256, 280, 256, 255, 300, 20])
    A, B = _pairs(rng, la, lb)
    ref = _out(t, A, B, p, "pointers", "striped", "scalar_fallback", None, "none", mode)
    for kern in ("scalar_fallback", "auto"):
        assert _out(t, A, B, p, "auto", "striped", kern, None, "none", mode) == ref, kern


@pytest.mark.parametrize("mode", ["global", "glocal"])
@pytest.mark.parametrize("t", ["float32", "double", "int32"])
def test_single_pairs_and_the_guide(t, mode):
    # the standalone pair (a one-pair batch): path, guide, and a banded step around it
    rng = np.random.default_rng(3 + len(t))
    p = _params(1, rng, False)
    cls = {"float32": nwgrad.SeqPair, "double": nwgrad.SeqPairDouble, "int32": nwgrad.SeqPairInt32}[t]
    A, B = _pairs(rng, _lens(rng, 40, 1, 25), _lens(rng, 40, 1, 50))
    for a, b in zip(A, B):
        x = cls(a, b, p, gap_model="linear", mode=mode, grad_mode="hard")
        y = cls(a, b, p, gap_model="linear", mode=mode, grad_mode="hard", traceback="pointers")
        x.score_and_grad(); y.score_and_grad()
        assert x.aligned() == y.aligned() and list(x.guide_j) == list(y.guide_j)
        assert x.score == y.score
