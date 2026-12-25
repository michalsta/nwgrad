"""The shared soft pass's letter masks, built IW columns at a time in registers.

inter_soft_impl.inl builds one mask vector per column of B and letter (alphabets of up to
8 letters).  On x86, from 4 lanes, it takes whole blocks of IW columns (each lane's IW
residues in one load, the block transposed in registers, a compare per letter) and leaves
the columns past the last whole block, and everything past the shortest B of a ragged
group, to the lane-by-lane build.  Every B length around those edges must agree with the
pair's own soft pass (within the soft path's tolerance: it is not a bit-exact path):
lengths below one block, exact multiples, one past, uniform and ragged groups, untracked
and tracked, each level.
"""
import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning

LEVELS = [lv for lv in nwgrad.available_isa_levels() if lv != "scalar_fallback"]
CLS = {"float32": (nwgrad.SeqPairBatch, 2e-4), "double": (nwgrad.SeqPairBatchDouble, 1e-10)}
ALPHA = {4: "ACGT", 6: "ACGTNX"}


def _out(cls, A, B, p, gm, mode, fill, level, tracks):
    kw = {} if tracks is None else dict(tracks=tracks)
    b = cls(A, B, p, gap_model=gm, mode=mode, grad_mode="soft", n_threads=2, kernel=level, **kw)
    b.fill = fill
    b.soft_impl = "scaled_or_log"
    b.score_and_grad()
    g = b.weighted_grad(np.linspace(0.5, 1.5, len(A)))
    return np.asarray(b.scores(), dtype=float), np.asarray(g.matrices), np.asarray(g.gaps)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("t", list(CLS))
@pytest.mark.parametrize("na", [4, 6])
@pytest.mark.parametrize("tracked", [False, True])
def test_every_b_length_matches_the_own_pass(level, t, na, tracked):
    cls, tol = CLS[t]
    rng = np.random.default_rng(len(level) * 5 + len(t) + na + 2 * tracked)
    K = 3 if tracked else 1
    alpha = list(ALPHA[na])
    mats = rng.normal(size=(K, na, na)) * 0.7
    for k in range(K):
        np.fill_diagonal(mats[k], 1.5)
    gaps = np.abs(rng.normal(1.0, 0.3, (K, 4))) + 0.2
    p = nwgrad.AlignParams.from_arrays(mats, gaps, ALPHA[na])
    uniform = np.repeat(np.r_[1:12, 15, 16, 17, 31, 32, 33, 40], 40)
    ragged = rng.integers(5, 13, 300)
    for lens_b in (uniform, ragged):
        B = ["".join(rng.choice(alpha, int(k))) for k in lens_b]
        A = ["".join(rng.choice(alpha, int(k))) for k in rng.integers(1, 20, len(B))]
        tracks = None
        if tracked:
            tracks = np.concatenate([rng.integers(0, K, len(a)) for a in A]).astype(np.uint16)
        for gm in ("linear", "affine"):
            for mode in ("global", "local", "glocal"):
                with _tuning.override(inter_min_fill=0):
                    ref = _out(cls, A, B, p, gm, mode, "striped", level, tracks)
                    got = _out(cls, A, B, p, gm, mode, "interpair", level, tracks)
                for r, g in zip(ref, got):
                    np.testing.assert_allclose(g, r, rtol=tol, atol=tol, err_msg=f"{gm} {mode}")
