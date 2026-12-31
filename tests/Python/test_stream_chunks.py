"""Score-only streaming align() runs as stored batches, a chunk at a time
(BatchEngine::stream_chunked_).  Its scores must be the stored batch's whatever the
number of chunks and threads, and everything the chunks do not take -- tracks, errors --
must behave as the streaming loops always did.
"""
import numpy as np
import pytest

import nwgrad
from nwgrad.matrices import BLOSUM62

AA = "ARNDCQEGHILKMFPSTWYV"
CLS = {"float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble,
       "int16": nwgrad.SeqPairBatchInt16, "int32": nwgrad.SeqPairBatchInt32,
       "int64": nwgrad.SeqPairBatchInt64}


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
        B.append("".join(b[: max(0, int(len(b) * rng.uniform(0.7, 1.0)))]))
    return A, B


def _params(letters, sets=1):
    if letters == AA:
        return nwgrad.AlignParams(BLOSUM62, 11.0, 1.0, 11.0, 1.0)
    m = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
    if sets > 1:
        mats = np.ascontiguousarray(np.stack([m + k for k in range(sets)]))
        gaps = np.ascontiguousarray(np.tile([5.0, 2.0, 5.0, 2.0], (sets, 1)))
        return nwgrad.AlignParams.from_arrays(mats, gaps, "ACGT")
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 5.0, 2.0, 5.0, 2.0)


def _lengths(shape):
    rng = np.random.default_rng(3)
    if shape == "one_chunk":          # a single chunk: one stored batch on all the threads
        return [30] * 40
    if shape == "many_chunks":        # more pairs than a chunk holds
        return list(rng.integers(10, 60, 9000))
    if shape == "long_and_short":     # chunks closed by cells and chunks closed by pairs
        return [20] * 3000 + [1500, 40, 1800] + [25] * 3000 + [900]
    if shape == "empty_sides":
        return [0, 12, 0, 30, 1] * 20
    raise KeyError(shape)


@pytest.mark.parametrize("dtype", sorted(CLS))
@pytest.mark.parametrize("letters", ["ACGT", AA], ids=["dna", "protein"])
@pytest.mark.parametrize("shape", ["one_chunk", "many_chunks", "long_and_short", "empty_sides"])
@pytest.mark.parametrize("mode,gap", [("global", "affine"), ("local", "affine"), ("local", "linear"), ("glocal", "linear")])
def test_streamed_scores_equal_the_stored_batch(dtype, letters, shape, mode, gap):
    if dtype == "int16" and letters == AA and shape == "long_and_short":
        pytest.skip("past int16's bound at these lengths")
    A, B = _pairs(letters, _lengths(shape), seed=len(shape) + len(letters))
    P = _params(letters)
    cls = CLS[dtype]
    ref = None
    for threads in (1, 3):
        bt = cls(A, B, P, n_threads=threads, gap_model=gap, mode=mode, grad_mode="none")
        bt.score_and_grad(keep_paths=False)
        stored = np.asarray(bt.scores())
        st = cls(threads, gap_model=gap, mode=mode, grad_mode="none")
        got = np.asarray(st.align(A, B, P, 0, [], [], "auto").scores)
        assert np.array_equal(stored, got), (threads, "streamed != stored")
        ref = stored if ref is None else ref
        assert np.array_equal(ref, stored), "the thread count changed a score"


def test_a_bad_character_is_reported_with_its_pair():
    A, B = _pairs("ACGT", [30] * 6000, seed=1)
    A[5000] = A[5000][:7] + "x" + A[5000][8:]
    st = nwgrad.SeqPairBatchInt16(2, gap_model="affine", mode="local", grad_mode="none")
    with pytest.raises(ValueError, match=r"pair 5000, sequence a: character 'x' at position 7"):
        st.align(A, B, _params("ACGT"), 0, [], [], "auto")


def test_a_pair_past_the_integer_bound_raises_as_before():
    A, B = _pairs(AA, [30] * 5000 + [20000], seed=2)
    P = _params(AA)
    stored = nwgrad.SeqPairBatchInt16(A, B, P, n_threads=2, gap_model="affine", mode="global", grad_mode="none")
    with pytest.raises(OverflowError):
        stored.score_and_grad(keep_paths=False)
    st = nwgrad.SeqPairBatchInt16(2, gap_model="affine", mode="global", grad_mode="none")
    with pytest.raises(OverflowError):
        st.align(A, B, P, 0, [], [], "auto")


@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_tracked_calls_keep_the_streaming_loops(dtype):
    # tracks are not chunked: the call must still agree with a stored tracked batch
    A, B = _pairs("ACGT", list(np.random.default_rng(5).integers(8, 40, 5000)), seed=4)
    P = _params("ACGT", sets=3)
    rng = np.random.default_rng(6)
    tracks = [rng.integers(0, 3, len(a)).astype(np.uint16) for a in A]
    cls = CLS[dtype]
    bt = cls(A, B, P, n_threads=2, gap_model="affine", mode="local", grad_mode="none", tracks=tracks)
    bt.score_and_grad(keep_paths=False)
    st = cls(2, gap_model="affine", mode="local", grad_mode="none")
    got = np.asarray(st.align(A, B, P, 0, [], [], "auto", tracks=tracks).scores)
    assert np.array_equal(np.asarray(bt.scores()), got)
    # sets without tracks: every pair on set 0's defaults, chunked
    bt0 = cls(A, B, P, n_threads=2, gap_model="affine", mode="local", grad_mode="none")
    bt0.score_and_grad(keep_paths=False)
    got0 = np.asarray(st.align(A, B, P, 0, [], [], "auto").scores)
    assert np.array_equal(np.asarray(bt0.scores()), got0)
