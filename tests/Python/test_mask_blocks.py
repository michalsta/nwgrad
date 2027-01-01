"""The shared fill's B-residue masks, built IW columns at a time in registers.

InterCommon (inter_kernel_impl.inl) builds, for the blend tree, one mask vector per
column of B and bit of its residue.  On x86, from 4 lanes, it takes blocks of IW columns
(each lane's IW residues in one load, the block transposed in registers), the last block
moved back to end at the shortest B of the group; a B shorter than IW, and everything
past the shortest B of a ragged group, takes the lane-by-lane build.  Every B length around those edges must give
the pair's own (scalar) fill bit for bit: lengths below one block, exact multiples, one
past, uniform groups (one B length) and ragged ones, untracked and tracked, each level.
Real-valued matrices keep the lookup on the tree (an integral one takes the byte table,
which builds no masks).
"""
import os

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning

LEVELS = [lv for lv in nwgrad.available_isa_levels() if lv != "scalar_fallback"]
CLS = {"float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble, "int16": nwgrad.SeqPairBatchInt16,
       "int32": nwgrad.SeqPairBatchInt32, "int64": nwgrad.SeqPairBatchInt64}
ALPHA = {4: "ACGT", 6: "ACGTNX"}


def _params(t, na, K, rng):
    alpha = ALPHA[na]
    if t.startswith("int"):   # past int8, so the integer types stay on the tree too
        mats = rng.integers(-40, 41, (K, na, na)).astype(float)
        if t != "int16":      # (int16: inside its quarter-range bound at these lengths, so
            mats[:, 0, 1] = -200.0   # its pairs share; it reaches the tree at 6 letters)
        gaps = rng.integers(1, 5, (K, 4)).astype(float)
    else:
        mats = rng.normal(size=(K, na, na))
        gaps = np.abs(rng.normal(1.0, 0.3, (K, 4))) + 0.1
    for k in range(K):
        np.fill_diagonal(mats[k], 2.0 + k)
    return nwgrad.AlignParams.from_arrays(mats, gaps, alpha)


def _pairs(rng, na, lens_b):
    alpha = list(ALPHA[na])
    B = ["".join(rng.choice(alpha, int(k))) for k in lens_b]
    A = ["".join(rng.choice(alpha, int(k))) for k in rng.integers(1, 20, len(B))]
    return A, B


def _out(t, A, B, p, gm, mode, fill, kern, tracks):
    kw = {}
    if tracks is not None:
        kw = dict(tracks=tracks)
    b = CLS[t](A, B, p, gap_model=gm, mode=mode, grad_mode="hard", n_threads=2, kernel=kern,
               traceback="pointers", **kw)
    b.fill = fill
    b.score_and_grad(keep_paths=True)
    w = np.linspace(0.5, 1.5, len(A))
    g = b.weighted_grad(w)
    return ([np.asarray(b.scores()).tobytes(), np.asarray(g.matrices).tobytes(),
             np.asarray(g.gaps).tobytes()] +
            [b[i].aligned() for i in range(len(A))] + [list(b[i].guide_j) for i in range(len(A))])


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("t", list(CLS))
@pytest.mark.parametrize("na", [4, 6])
@pytest.mark.parametrize("tracked", [False, True])
def test_every_b_length_matches_the_own_fill(level, t, na, tracked):
    rng = np.random.default_rng(len(level) * 7 + len(t) * 3 + na + tracked)
    K = 3 if tracked else 1
    p = _params(t, na, K, rng)
    # uniform groups: 40 pairs of each length (whole groups at every lane count);
    # ragged: lengths drawn close together, so groups mix them
    uniform = np.repeat(np.r_[1:12, 15, 16, 17, 23, 24, 25, 31, 32, 33, 40, 63, 64, 65, 70], 40)
    ragged = rng.integers(5, 13, 300)
    for lens_b in (uniform, ragged):
        A, B = _pairs(rng, na, lens_b)
        tracks = None
        if tracked:
            tracks = np.concatenate([rng.integers(0, K, len(a)) for a in A]).astype(np.uint16)
        for gm in ("linear", "affine"):
            for mode in ("global", "local", "glocal"):
                with _tuning.override(inter_min_fill=0):
                    ref = _out(t, A, B, p, gm, mode, "striped", "scalar_fallback", tracks)
                    got = _out(t, A, B, p, gm, mode, "interpair", level, tracks)
                assert got == ref, (gm, mode)


@pytest.mark.skipif(os.environ.get("NWGRAD_FORCE_KERNEL", "").strip() == "scalar_fallback",
                    reason="the scalar backend has no shared fill")
def test_the_groups_are_shared():
    """The pairs above do reach the shared fill (else the test compares own fills)."""
    rng = np.random.default_rng(0)
    A, B = _pairs(rng, 4, np.repeat([9, 17, 33], 64))
    p = _params("float32", 4, 1, rng)
    b = nwgrad.SeqPairBatch(A, B, p, gap_model="affine", mode="global", grad_mode="hard", n_threads=2)
    shared, own, groups = b._inter_plan()
    assert shared == len(A) and own == 0 and groups > 0
