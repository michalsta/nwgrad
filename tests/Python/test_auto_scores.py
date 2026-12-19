"""int16 `auto` runs the Scores fill for a short affine pair on its own fill (AVX2, SSE4:
Aligner::auto_scores_).  The same score, path, ties and gradient as the Pointers fill it
replaced, at every level, mode and fill -- and an int32 pair, whose narrowed int16 run
must keep its codes, agrees too."""
import numpy as np
import pytest

import nwgrad
from nwgrad.matrices import BLOSUM62

LEVELS = [lv for lv in nwgrad.available_isa_levels()]
CLS = {"int16": nwgrad.SeqPairBatchInt16, "int32": nwgrad.SeqPairBatchInt32}


def _pairs(rng, kind, n, lo, hi):
    al = list("ACDEFGHIKLMNPQRSTVWY") if kind == "protein" else list("ACGT")
    A, B = [], []
    for _ in range(n):
        a = rng.choice(al, int(rng.integers(lo, hi)))
        keep = rng.random(len(a)) > 0.06
        b = np.where(rng.random(len(a)) < 0.2, rng.choice(al, len(a)), a)[keep]
        if rng.random() < 0.3:                       # an unrelated pair: other ties
            b = rng.choice(al, int(rng.integers(lo, hi)))
        A.append("".join(a)); B.append("".join(b) or al[0])
    return A, B


def _params(kind):
    if kind == "protein":
        return nwgrad.AlignParams(BLOSUM62, 11.0, 1.0, 11.0, 1.0)
    m = np.where(np.eye(4, dtype=bool), 2.0, -4.0)      # many ties
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)


def _run(cls, A, B, P, fill="interpair", **kw):
    b = cls(A, B, P, **kw)
    b.fill = fill
    b.score_and_grad(keep_paths=True)
    return (list(b.scores()), [b[i].aligned() for i in range(len(A))],
            b.compute_grad().matrices.tolist() if kw.get("grad_mode") == "hard" else None)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("mode", ["global", "local", "glocal"])
@pytest.mark.parametrize("kind", ["protein", "dna"])
@pytest.mark.parametrize("t", ["int16", "int32"])
def test_auto_matches_pointers(t, kind, mode, level):
    rng = np.random.default_rng(11)
    A, B = _pairs(rng, kind, 96, 5, 260)
    P = _params(kind)
    for gm in ("none", "hard"):
        for fill in ("striped", "interpair"):
            kw = dict(mode=mode, grad_mode=gm, n_threads=2, kernel=level, fill=fill)
            auto = _run(CLS[t], A, B, P, **kw)
            ptr = _run(CLS[t], A, B, P, traceback="pointers", **kw)
            sco = _run(CLS[t], A, B, P, traceback="scores", **kw)
            assert auto == ptr
            assert auto == sco


@pytest.mark.parametrize("level", LEVELS)
def test_auto_rows_past_the_cutoff(level):
    """A batch whose hb_cutoff puts some pairs past the Scores range."""
    rng = np.random.default_rng(5)
    A, B = _pairs(rng, "protein", 24, 20, 200)
    P = _params("protein")
    for mode in ("global", "local"):
        out = []
        for tb in (None, "pointers"):
            kw = dict(mode=mode, grad_mode="hard", n_threads=1, kernel=level)
            if tb: kw["traceback"] = tb
            bt = nwgrad.SeqPairBatchInt16(A, B, P, **kw)
            bt.hb_cutoff = 64
            bt.score_and_grad(keep_paths=True)
            bt.compute_grad()
            out.append(list(bt.scores()))
        assert out[0] == out[1]      # (past the cutoff `auto` splits: its own ties, the same scores)
