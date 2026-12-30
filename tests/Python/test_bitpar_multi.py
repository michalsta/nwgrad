"""The unit-cost tier, several pairs a pass (bitpar_unit.hpp, "SEVERAL PAIRS A PASS").

A batch's unit-cost pairs are run a few at a time in the lanes of one bit-parallel pass
(bitpar_precompute) and their own fills take what it proved.  The switch moves time only:
every score, path, guide and gradient must be the single-pair pass's, bit for bit.  The
counters (_bitpar_multi_stats: groups, pairs, proved, hits) show the passes really ran.
"""
import os
import sys
import zlib

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning
from nwgrad import nwgrad_ext as E

sys.path.insert(0, os.path.dirname(__file__))
import test_adaptive_band as tb  # noqa: E402

DNA, AA, CLASSES = tb.DNA, tb.AA, tb.CLASSES


@pytest.fixture(autouse=True)
def _gates():
    _tuning.reset_gates()
    E._bitpar_multi(-1)
    E._bitpar_multi_stats(True, True)
    yield
    E._bitpar_multi_stats(True, False)
    E._bitpar_multi(-1)
    _tuning.reset_gates()


def has_multi():
    """Whether this run's backend has the multi-pair pass (the scalar backend has none)."""
    import conftest
    level = conftest._current_backend
    return level != "scalar_fallback"


def run(cls, A, B, p, fill, keep=False, grad="none", threads=1, tbk=None):
    kw = dict(n_threads=threads, gap_model="linear", mode="global", grad_mode=grad)
    if tbk:
        kw["traceback"] = tbk
    b = getattr(nwgrad, cls)(A, B, p, **kw)
    if fill:
        b.fill = fill
    b.score_and_grad(keep_paths=keep)
    out = [np.array(b.scores())]
    if keep:
        out.append([b[i].aligned() for i in range(len(b))])
        out.append([list(b[i].guide_j) for i in range(len(b))])
    if grad == "hard":
        mats, gaps = b.grads()
        out += [np.array(mats), np.array(gaps)]
    return out


def both(cls, A, B, p, fill, **kw):
    """(off, on, stats of the on run)."""
    E._bitpar_multi(0)
    E._bitpar_multi_stats(True)
    ref = run(cls, A, B, p, fill, **kw)
    assert E._bitpar_multi_stats()[0] == 0
    E._bitpar_multi(1)
    got = run(cls, A, B, p, fill, **kw)
    st = E._bitpar_multi_stats(True)
    return ref, got, st


def edge_pairs(rng, alpha):
    """Lengths around the block edges, in an order that mixes block counts in a group."""
    A, B = [], []
    for L in (1, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 300, 64, 1, 130, 64, 64, 64, 64, 200, 5):
        a = "".join(rng.choice(list(alpha), L))
        A.append(a)
        B.append(tb.mutate(rng, a, alpha, 0.1, 0.03) or alpha[0])
    return A, B


@pytest.mark.parametrize("dtype", list(CLASSES))
@pytest.mark.parametrize("fill", [None, "striped"])
@pytest.mark.parametrize("prm", [(0, -1, 1), (2, -1, 2)])
def test_scores_are_the_single_pass(dtype, fill, prm):
    rng = np.random.default_rng(zlib.crc32(repr((dtype, fill, prm)).encode()))
    A, B = tb.pairs(rng, DNA, 60, 1, 320, "mixed")
    Ae, Be = edge_pairs(rng, DNA)
    A += Ae; B += Be
    p = tb.mm_params(DNA, *prm)
    _tuning.set_gate("band_min_len", 1)
    for threads in (1, 3):
        ref, got, st = both(CLASSES[dtype], A, B, p, fill, threads=threads)
        assert ref[0].tobytes() == got[0].tobytes()
        if has_multi() and threads == 1:
            assert st[0] > 0 and st[3] > 0 and st[3] <= st[2] <= st[1]


@pytest.mark.parametrize("dtype", list(CLASSES))
@pytest.mark.parametrize("fill", [None, "striped"])
@pytest.mark.parametrize("tbk", [None, "pointers"])
def test_paths_and_gradients_are_the_single_pass(dtype, fill, tbk):
    rng = np.random.default_rng(zlib.crc32(repr((dtype, fill, tbk)).encode()))
    A, B = tb.pairs(rng, DNA, 50, 1, 300, "mixed")
    Ae, Be = edge_pairs(rng, DNA)
    A += Ae; B += Be
    p = tb.mm_params(DNA, 0, -1, 1)
    _tuning.set_gate("band_min_len", 1)
    for threads in (1, 4):
        ref, got, st = both(CLASSES[dtype], A, B, p, fill, keep=True, grad="hard", threads=threads, tbk=tbk)
        tb.same(got, ref)
        if has_multi() and threads == 1:
            assert st[0] > 0 and st[3] > 0


def test_protein_alphabet_and_unrelated_pairs():
    # 20 letters (more mask rows than DNA), and pairs no predicted width proves: those run
    # alone afterwards, and the group's other pairs are still taken from the pass
    rng = np.random.default_rng(5)
    A, B = tb.pairs(rng, AA, 40, 30, 200, "mixed")
    A2, B2 = tb.pairs(rng, AA, 40, 60, 130, "near")
    A = [x for t in zip(A, A2) for x in t]; B = [x for t in zip(B, B2) for x in t]
    p = tb.mm_params(AA, 0, -1, 1)
    _tuning.set_gate("band_min_len", 1)
    for cls in ("SeqPairBatchInt32", "SeqPairBatch"):
        ref, got, st = both(cls, A, B, p, None, keep=True, grad="hard")
        tb.same(got, ref)
        if has_multi():
            assert 0 < st[2] <= st[1]


def test_default_floors_and_repeated_calls():
    # the compiled floors: only pairs the tier would take are handed to a pass; a second
    # call on the same batch (same addresses) must not find the first call's entries
    rng = np.random.default_rng(9)
    A, B = tb.pairs(rng, DNA, 200, 150, 260, "related")
    p = tb.mm_params(DNA, 0, -1, 1)
    q = tb.mm_params(DNA, 2, -1, 2)
    E._bitpar_multi(0)
    b0 = nwgrad.SeqPairBatchInt32(A, B, p, n_threads=1, gap_model="linear", mode="global", grad_mode="none")
    b0.score_and_grad(keep_paths=True)
    ref_p = [np.array(b0.scores()), [b0[i].aligned() for i in range(len(b0))]]
    b0.set_params(q); b0.score_and_grad(keep_paths=True)
    ref_q = [np.array(b0.scores()), [b0[i].aligned() for i in range(len(b0))]]
    E._bitpar_multi(1)
    b1 = nwgrad.SeqPairBatchInt32(A, B, p, n_threads=1, gap_model="linear", mode="global", grad_mode="none")
    b1.score_and_grad(keep_paths=True)
    tb.same([np.array(b1.scores()), [b1[i].aligned() for i in range(len(b1))]], ref_p)
    b1.set_params(q); b1.score_and_grad(keep_paths=True)
    tb.same([np.array(b1.scores()), [b1[i].aligned() for i in range(len(b1))]], ref_q)
    b1.score_and_grad()
    assert np.array(b1.scores()).tobytes() == ref_q[0].tobytes()
