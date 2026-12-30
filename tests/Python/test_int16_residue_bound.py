"""int16's a-priori bound by residue (Aligner::int_diag_gain_).

The saturating regime needs a bound on what a path can gain.  The plain one charges every
diagonal move the matrix's largest score (BLOSUM62: 11, tryptophan against itself); a
path's diagonals take distinct residues of A and distinct columns of B, so they gain at
most min(sum of each A residue's best score, sum of each B residue's best score).  Where
the plain bound refuses a problem the aligner asks again with that sum: BLOSUM62 11/1
pairs fit to ~L3500 where ~L2300 was the limit, and int32 / int64 problems of those sizes
run their fills in int16 lanes.  Every result must still equal double's, bit for bit.
"""
import numpy as np
import pytest

import nwgrad
from nwgrad import matrices
from test_int16_long import related_pairs, blosum_params, same_params



def _pairs(seed, n, length):
    rng = np.random.default_rng(seed)
    return related_pairs(rng, "ARNDCQEGHILKMFPSTWYV", n, length)


@pytest.mark.parametrize("mode", ["global", "local", "glocal"])
@pytest.mark.parametrize("gap_model", ["affine", "linear"])
@pytest.mark.parametrize("cls", ["SeqPairBatchInt16", "SeqPairBatchInt32", "SeqPairBatchInt64"])
def test_long_protein_equals_double(mode, gap_model, cls):
    sa, sb = _pairs(3, 2, 3000)
    # linear: a gap cost of 4 a residue puts the all-gap floor of an L3000 pair (24000 below
    # zero) out of int16's range whatever the top is; 1 fits.  The wider types take 4 (their
    # fills then stay in their own lanes) and 1 (int16 lanes).
    if gap_model == "affine":
        p = blosum_params()
    else:
        p = blosum_params(0.0, 1.0 if cls == "SeqPairBatchInt16" or mode == "local" else 4.0)
    kw = dict(gap_model=gap_model, mode=mode, n_threads=2)
    for grad_mode, keep in (("none", False), ("hard", True)):
        bd = nwgrad.SeqPairBatchDouble(sa, sb, p, grad_mode=grad_mode, traceback="pointers", **kw)
        bd.score_and_grad(keep_paths=keep)
        tbs = ["auto"] if grad_mode == "none" else ["auto", "pointers", "grid"]
        for tb in tbs:
            bi = getattr(nwgrad, cls)(sa, sb, p, grad_mode=grad_mode, traceback=tb, **kw)
            bi.score_and_grad(keep_paths=keep)
            assert np.array_equal(bd.scores(), bi.scores()), (tb, grad_mode)
            if keep and tb != "auto":       # auto may be a Hirschberg mode: another optimal path
                assert same_params(bd.compute_grad(), bi.compute_grad()), tb
                assert bd.cigars() == bi.cigars(), tb


@pytest.mark.parametrize("tb", ["hirschberg", "hirschberg_pmax", "scores"])
def test_long_protein_other_tracebacks(tb):
    """Score equal to double's; the path scores it (gradient . params == score)."""
    sa, sb = _pairs(4, 1, 2800)
    p = blosum_params()
    for mode in ("global", "local"):
        bi = nwgrad.SeqPairBatchInt16(sa, sb, p, mode=mode, grad_mode="hard", traceback=tb)
        bi.hb_cutoff = 64
        bi.score_and_grad()
        d = nwgrad.SeqPairBatchDouble(sa, sb, p, mode=mode, grad_mode="none"); d.score_and_grad()
        assert np.array_equal(d.scores(), bi.scores()), mode
        g = bi.compute_grad()
        dot = float((g.matrices * p.matrices).sum() + (g.gaps * p.gaps).sum())
        assert dot == float(bi.scores()[0]), mode


def test_every_level():
    sa, sb = _pairs(5, 1, 3000)
    p = blosum_params()
    d = nwgrad.SeqPairBatchDouble(sa, sb, p, mode="global", traceback="pointers"); d.score_and_grad(keep_paths=True)
    for level in nwgrad.available_isa_levels():
        for tb in ("pointers", "grid"):
            b = nwgrad.SeqPairBatchInt16(sa, sb, p, mode="global", kernel=level, traceback=tb)
            b.score_and_grad(keep_paths=True)
            assert np.array_equal(d.scores(), b.scores()), (level, tb)
            assert d.cigars() == b.cigars(), (level, tb)


def test_the_edges():
    """The sum is by residue: tryptophan gains 11 a residue and is refused where the mix fits."""
    p = blosum_params()
    w = "W" * 2600
    with pytest.raises(OverflowError, match="int16"):
        nwgrad.nw_score_affine_int16(w, w, p)
    assert nwgrad.nw_score_affine_int32(w, w, p) == nwgrad.nw_score_affine_double(w, w, p) == 11.0 * 2600
    # the smaller of the two sums counts: tryptophan against alanine-rich B
    a = "A" * 2600
    assert nwgrad.nw_score_affine_int16(w, a, p) == nwgrad.nw_score_affine_double(w, a, p)
    assert nwgrad.nw_score_affine_int16(a, w, p) == nwgrad.nw_score_affine_double(a, w, p)
    # a pair that reaches a high score exactly: alanine self-pair, 4 a residue
    a = "A" * 3300
    assert nwgrad.nw_score_affine_int16(a, a, p) == 4.0 * 3300
    assert nwgrad.sw_score_affine_int16(a, a, p) == 4.0 * 3300
    # far past everything
    sa, sb = _pairs(6, 1, 6000)
    with pytest.raises(OverflowError, match="int16"):
        nwgrad.nw_score_affine_int16(sa[0], sb[0], p)


def test_tracked_sets():
    """K sets: a letter's best score is taken over every set."""
    alpha = "ARNDCQEGHILKMFPSTWYV"
    rng = np.random.default_rng(7)
    sa, sb = related_pairs(rng, alpha, 1, 2600)
    base = rng.integers(-4, 5, size=(20, 20)).astype(float)
    base = np.minimum(base, base.T); np.fill_diagonal(base, rng.integers(4, 8, size=20))
    mats = np.stack([base, base + 1.0, base - 1.0])
    gaps = np.tile(np.array([11.0, 1.0, 11.0, 1.0]), (3, 1))
    p3 = nwgrad.AlignParams.from_arrays(np.ascontiguousarray(mats), np.ascontiguousarray(gaps), alpha)
    track = [np.asarray([i % 3 for i in range(len(a))], dtype=np.uint16) for a in sa]
    for tb in ("pointers", "scores"):
        kw = dict(mode="global", traceback=tb, tracks=track)
        d = nwgrad.SeqPairBatchDouble(sa, sb, p3, **kw); d.score_and_grad()
        b = nwgrad.SeqPairBatchInt16(sa, sb, p3, **kw); b.score_and_grad()
        assert np.array_equal(d.scores(), b.scores())
        assert same_params(d.compute_grad(), b.compute_grad())
