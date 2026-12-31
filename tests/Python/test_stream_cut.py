"""Streaming align(), score only, at several threads: the planner cuts long groups into a
task a pair, as the stored plan does (BatchEngine::stream_inter_, inter_plan_cut).  The cut
only changes which task runs a pair's fill, so every score must equal the stored batch's:
a few long pairs (every group is past a thread's share and is cut), a mixed batch (some
groups cut, some whole), and many short pairs (none cut).
"""
import numpy as np
import pytest

import nwgrad
from nwgrad.matrices import BLOSUM62

AA = "ARNDCQEGHILKMFPSTWYV"
CLS = {"float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble,
       "int16": nwgrad.SeqPairBatchInt16, "int32": nwgrad.SeqPairBatchInt32}


def _pairs(letters, lengths, seed):
    rng = np.random.default_rng(seed)
    al = np.array(list(letters))
    A, B = [], []
    for L in lengths:
        a = al[rng.integers(0, len(al), int(L))]
        b = a.copy()
        k = rng.random(len(b)) < 0.2
        b[k] = al[rng.integers(0, len(al), int(k.sum()))]
        A.append("".join(a))
        B.append("".join(b[: max(1, int(len(b) * rng.uniform(0.8, 1.0)))]))
    return A, B


def _params(letters):
    if letters == AA:
        return nwgrad.AlignParams(BLOSUM62, 11.0, 1.0, 11.0, 1.0)
    m = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 5.0, 2.0, 5.0, 2.0)


SHAPES = {
    "few_long": [700] * 10,
    "mixed": [40] * 60 + [900] * 5 + [150] * 20,
    "many_short": [45] * 300,
}


@pytest.mark.parametrize("dtype", sorted(CLS))
@pytest.mark.parametrize("letters", ["ACGT", AA], ids=["dna", "protein"])
@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("mode", ["global", "local"])
@pytest.mark.parametrize("gap", ["affine", "linear"])
def test_streamed_scores_equal_the_stored_batch(dtype, letters, shape, mode, gap):
    if dtype == "int16" and letters == AA and shape != "many_short":
        pytest.skip("past int16's bound at these lengths")
    A, B = _pairs(letters, SHAPES[shape], seed=len(shape) + len(letters))
    P = _params(letters)
    cls = CLS[dtype]
    ref = None
    for threads in (1, 4):
        bt = cls(A, B, P, n_threads=threads, gap_model=gap, mode=mode, grad_mode="none")
        bt.score_and_grad(keep_paths=False)
        stored = np.asarray(bt.scores())
        st = cls(threads, gap_model=gap, mode=mode, grad_mode="none")
        got = np.asarray(st.align(A, B, P, 0, [], [], "auto").scores)
        assert np.array_equal(stored, got), (threads, "streamed != stored")
        ref = stored if ref is None else ref
        assert np.array_equal(ref, stored), "the thread count changed a score"
