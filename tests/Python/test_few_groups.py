"""Few groups for the threads: the pairs run their own fills (BatchEngine::few_groups_).

A shared group is one task.  A small batch at several threads has fewer groups than
threads, so its pairs are sent to their own fills, a task each.  Results are the same
either way (the hard path bit for bit); what is pinned here is the routing, and that the
results do not move with it.
"""
import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning


@pytest.fixture(autouse=True)
def _default_fill_gate():
    # conftest turns inter_min_fill off for the suite; the rule under test is off under
    # any override of it, so these tests run the compiled default.
    _tuning.set_gate("inter_min_fill", "default")
    yield
    _tuning.set_gate("inter_min_fill", None)


CLS = {
    "float32": nwgrad.SeqPairBatch,
    "double": nwgrad.SeqPairBatchDouble,
    "int16": nwgrad.SeqPairBatchInt16,
    "int32": nwgrad.SeqPairBatchInt32,
}


def _params():
    m = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 5.0, 2.0, 5.0, 2.0)


def _seqs(n, length, seed):
    rng = np.random.default_rng(seed)
    s = np.array(list("ACGT"))
    a = ["".join(s[rng.integers(0, 4, length)]) for _ in range(n)]
    b = []
    for x in a:
        y = np.array(list(x))
        k = rng.random(len(y)) < 0.2
        y[k] = s[rng.integers(0, 4, int(k.sum()))]
        b.append("".join(y))
    return a, b


@pytest.mark.parametrize("dtype", list(CLS))
@pytest.mark.parametrize("score_only", [False, True])
def test_a_small_batch_at_several_threads_runs_own_fills(dtype, score_only):
    a, b = _seqs(16, 100, 1)
    kw = dict(gap_model="affine", mode="local", grad_mode="none" if score_only else "hard")
    one = CLS[dtype](a, b, _params(), n_threads=1, **kw)
    six = CLS[dtype](a, b, _params(), n_threads=6, **kw)
    shared1, _, groups1 = one._inter_plan(score_only=score_only)
    shared6, own6, groups6 = six._inter_plan(score_only=score_only)
    if groups1 == 0:
        pytest.skip("no shared fill for this type at this level")
    assert shared1 > 0                      # one thread: the groups stand
    if groups1 > 2:
        # narrow lanes (double at AVX2: four groups of 4): enough groups for the rule
        # to keep them; what it decides there is timing's business, not this test's
        pytest.skip("more than two groups at this level's lane count")
    assert (shared6, groups6) == (0, 0)     # six threads, one or two groups: none
    assert own6 == 16


@pytest.mark.parametrize("dtype", list(CLS))
def test_a_large_batch_keeps_its_groups(dtype):
    a, b = _seqs(1200, 50, 2)
    for score_only in (False, True):
        kw = dict(gap_model="affine", mode="local", grad_mode="none" if score_only else "hard")
        one = CLS[dtype](a, b, _params(), n_threads=1, **kw)._inter_plan(score_only=score_only)
        six = CLS[dtype](a, b, _params(), n_threads=6, **kw)._inter_plan(score_only=score_only)
        if one[2] == 0:
            continue
        assert six[2] > 0 and six[0] > 0


@pytest.mark.parametrize("dtype", list(CLS))
@pytest.mark.parametrize("mode", ["global", "local", "glocal"])
@pytest.mark.parametrize("gap", ["affine", "linear"])
def test_results_do_not_move_with_the_routing(dtype, mode, gap):
    p = _params()
    for n, length in ((16, 100), (40, 60), (70, 30)):
        a, b = _seqs(n, length, n)
        for gm in ("hard", "none"):
            kw = dict(gap_model=gap, mode=mode, grad_mode=gm)
            ref = CLS[dtype](a, b, p, n_threads=1, **kw)
            ref.fill = "striped"
            got = CLS[dtype](a, b, p, n_threads=4, **kw)
            tr = ref.score_and_grad(keep_paths=(gm == "hard"))
            tg = got.score_and_grad(keep_paths=(gm == "hard"))
            assert np.array_equal(ref.scores(), got.scores())
            if gm == "hard":
                # the float32 default traceback may break ties its own way per fill only
                # past hb_cutoff rows; these pairs are far below it
                assert tr == tg
                assert ref.cigars() == got.cigars()
                assert np.array_equal(ref.compute_grad().matrix.to_matrix(), got.compute_grad().matrix.to_matrix())


@pytest.mark.parametrize("dtype", ["float32", "double"])
def test_soft_results_agree(dtype):
    p = _params()
    a, b = _seqs(16, 60, 5)
    kw = dict(gap_model="affine", mode="local", grad_mode="soft")
    ref = CLS[dtype](a, b, p, n_threads=1, **kw)
    ref.fill = "striped"
    got = CLS[dtype](a, b, p, n_threads=4, **kw)
    ref.score_and_grad()
    got.score_and_grad()
    tol = 2e-4 if dtype == "float32" else 1e-10
    assert np.allclose(ref.scores(), got.scores(), rtol=tol, atol=tol)
    assert np.allclose(ref.compute_grad().matrix.to_matrix(), got.compute_grad().matrix.to_matrix(), rtol=tol, atol=tol)
