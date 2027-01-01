"""Shared score kernels, Local, lanes of mixed B length: a lane's columns past its own end must
not count towards its best.  The kernels apply the column mask only past the group's SHORTEST
lane (inter_score_*: `j > nmin`), so the first masked column is the one to get wrong.

The fixture makes the mask load-bearing: A is one letter repeated, and that letter has code
0, which is also what a lane's padding holds -- so an unmasked padded column extends the
match run and the lane scores more than its pair can.  The expected score is known in
closed form: match * min(len A, len B)."""
import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning

CLASSES = ["SeqPairBatch", "SeqPairBatchDouble", "SeqPairBatchInt16", "SeqPairBatchInt32"]


@pytest.fixture(autouse=True)
def _gates():
    _tuning.reset_gates()
    yield
    _tuning.reset_gates()


def params(match, letters):
    n = len(letters)
    return nwgrad.AlignParams(
        nwgrad.SubstMatrix(np.where(np.eye(n, dtype=bool), float(match), -4.0), alphabet=letters),
        4.0, 2.0, 4.0, 2.0)


# match 2: the int8 shared tier holds the scores (<= 80); match 6: past 127, the lanes' own type
@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("match", [2, 6])
@pytest.mark.parametrize("letters", ["ACGT", "ARNDCQEGHILKMFPSTWYV"])
@pytest.mark.parametrize("step", [1, 2, 3])
def test_padded_columns_do_not_score(cls, gap, match, letters, step):
    la = 40
    # B: 22 .. 22 + 5 step, all shorter than A.  FIVE pairs a length: groups are cut from the
    # pairs sorted by length, so with a multiple of the lane count a length every group would
    # hold one length and never run the ragged kernels (2 to 64 lanes, by type and level).
    lens = [22 + step * (i % 6) for i in range(30)]
    lens += [la + 4, la + 5, la + 6, la + 7] * 3              # and some past A (nothing to pad into)
    A = [letters[0] * la] * len(lens)
    B = [letters[0] * n for n in lens]
    want = np.array([match * min(la, n) for n in lens], dtype=np.float64)
    P = params(match, letters)
    for route in ("shared", "own", "default"):
        _tuning.reset_gates()
        if route == "shared":
            for g in ("inter_min_fill", "inter_score_small_cells", "inter_score_gather_cells"):
                _tuning.set_gate(g, None)
        elif route == "own":
            _tuning.set_gate("inter_score_small_cells", 0)
            _tuning.set_gate("inter_score_gather_cells", 0)
        for threads in (1, 3):
            b = getattr(nwgrad, cls)(A, B, P, n_threads=threads, gap_model=gap, mode="local", grad_mode="none")
            b.score_and_grad()
            got = np.asarray(b.scores(), dtype=np.float64)
            assert np.array_equal(got, want), (route, threads, np.flatnonzero(got != want)[:5], got[got != want][:5])


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("gap", ["affine", "linear"])
def test_ragged_batches_match_single_pairs(cls, gap):
    rng = np.random.default_rng(20261231)
    S = np.array(list("ACGT"))
    A, B = [], []
    for _ in range(160):
        la = int(rng.integers(30, 60))
        a = S[rng.integers(0, 4, la)]
        b = a.copy()
        m = rng.random(la) < 0.15
        b[m] = S[rng.integers(0, 4, int(m.sum()))]
        b = np.concatenate([b, a[: int(rng.integers(0, 12))]])       # B ends inside a repeat of A's start
        A.append("".join(a))
        B.append("".join(b))
    P = params(3, "ACGT")
    for g in ("inter_min_fill", "inter_score_small_cells"):
        _tuning.set_gate(g, None)
    b = getattr(nwgrad, cls)(A, B, P, n_threads=2, gap_model=gap, mode="local", grad_mode="none")
    b.score_and_grad()
    shared = np.asarray(b.scores(), dtype=np.float64)
    _tuning.reset_gates()
    _tuning.set_gate("inter_score_small_cells", 0)
    o = getattr(nwgrad, cls)(A, B, P, n_threads=1, gap_model=gap, mode="local", grad_mode="none")
    o.score_and_grad()
    assert np.array_equal(shared, np.asarray(o.scores(), dtype=np.float64))
