"""Global score-only plans of the integer classes: the band is asked first, and a pair's
traceback mode has no say in a call that keeps no path.

Close DNA pairs run their own fills (the adaptive band covers a small share of the table and
beats an int16 group); divergent ones keep the shared score kernel -- past 512 rows too, where
int16 `auto` would split its traceback (until 2026-12-27 that sent them to their own kernel).
The scores are the own fills' either way.
"""
import numpy as np
import pytest

import nwgrad

LEVEL = nwgrad.get_isa_level()
WIDE = LEVEL in ("avx2", "avx512")      # (narrower levels' int16 score caps end below these lengths)


def _other_backend_forced():
    """NWGRAD_FORCE_KERNEL=simd runs the suite once per level, passing kernel=<level> to every
    batch (conftest); a test of the strongest level's table has nothing to say then."""
    import sys
    cur = getattr(sys.modules.get("conftest"), "_current_backend", None)
    return cur not in (None, "auto", "simd", LEVEL)


def _pairs(L, n, sub, indel, seed):
    rng = np.random.default_rng(seed)
    A = ["".join("ACGT"[i] for i in rng.integers(0, 4, L)) for _ in range(n)]
    B = []
    for a in A:
        o = []
        for c in a:
            r = rng.random()
            if r < indel / 2:
                continue
            if r < indel:
                o.append("ACGT"[rng.integers(4)])
            o.append("ACGT"[rng.integers(4)] if rng.random() < sub else c)
        B.append("".join(o))
    return A, B


def _params():
    m = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)


def _run(cls, A, B, gm, mode, fill=None):
    b = cls(A, B, _params(), n_threads=1, gap_model=gm, mode=mode, grad_mode="none")
    if fill:
        b.fill = fill
    b.score_and_grad()
    return np.asarray(b.scores()).copy(), list(b._inter_plan(score_only=True))


CLASSES = [nwgrad.SeqPairBatchInt16, nwgrad.SeqPairBatchInt32]


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("gm", ["affine", "linear"])
def test_close_pairs_run_the_band(cls, gm):
    A, B = _pairs(600, 64, 0.004, 0.0, 3)
    s, plan = _run(cls, A, B, gm, "global")
    ref, _ = _run(cls, A, B, gm, "global", "striped")
    assert (s == ref).all()
    if LEVEL != "scalar_fallback":
        assert plan[1] == 64                    # every pair its own fill


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("mode", ["global", "glocal"])
def test_divergent_pairs_past_the_hirschberg_cutoff_share(cls, mode):
    A, B = _pairs(560, 64, 0.30, 0.06, 4)       # 513+ rows: int16 `auto` would split a traceback
    s, plan = _run(cls, A, B, "affine", mode)
    ref, _ = _run(cls, A, B, "affine", mode, "striped")
    assert (s == ref).all()
    if WIDE:
        assert plan[0] == 64                    # the shared score kernel


@pytest.mark.parametrize("cls", CLASSES)
def test_a_group_past_one_threads_share_is_cut(cls):
    # One group is one task.  Sixteen long pairs on four threads would be a single group
    # holding the whole batch, so its pairs run their own fills, a task each; on one thread
    # they share.  Same scores either way.
    A, B = _pairs(560, 16, 0.30, 0.06, 5)

    def plan(threads):
        b = cls(A, B, _params(), n_threads=threads, gap_model="affine", mode="global", grad_mode="none")
        b.score_and_grad()
        return np.asarray(b.scores()).copy(), list(b._inter_plan(score_only=True))

    s1, p1 = plan(1)
    s4, p4 = plan(4)
    assert (s1 == s4).all()
    if WIDE:
        assert p1[0] == 16 and p4[1] == 16


@pytest.mark.parametrize("cls", [nwgrad.SeqPairBatchInt32, nwgrad.SeqPairBatchInt64])
def test_avx512_int32_lanes_linear_cap(cls):
    # Parameters past int16: an int32 batch's groups are int32 lanes, and so are an int64
    # batch's narrow ones.  On AVX-512 their linear Global score cap ends between 500 x 500
    # and 620 x 620 cells (the own route has the band and the proving tier, the groups
    # neither); unrelated pairs, so that the band-first rule leaves the plan to the cap.
    # Past the cap an int64 batch's pairs run their own fills too: a pair int32 holds does
    # not fall through to the batch's int64-lane groups.  Same scores either way.
    if LEVEL != "avx512":
        pytest.skip("the AVX-512 table")
    m = np.where(np.eye(4, dtype=bool), 600.0, -900.0)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 0.0, 600.0, 0.0, 600.0)
    rng = np.random.default_rng(9)
    for L, shared in ((400, True), (620, False)):
        A = ["".join("ACGT"[i] for i in rng.integers(0, 4, L)) for _ in range(32)]
        B = ["".join("ACGT"[i] for i in rng.integers(0, 4, L)) for _ in range(32)]
        b = cls(A, B, p, n_threads=1, gap_model="linear", mode="global", grad_mode="none")
        ref = cls(A, B, p, n_threads=1, gap_model="linear", mode="global", grad_mode="none")
        ref.fill = "striped"
        b.score_and_grad()
        ref.score_and_grad()
        assert (np.asarray(b.scores()) == np.asarray(ref.scores())).all()
        plan = list(b._inter_plan(score_only=True))
        assert (plan[0] == 32) if shared else (plan[1] == 32), (L, plan)


def _unrelated(L, n, seed):
    rng = np.random.default_rng(seed)
    A = ["".join("ACGT"[i] for i in rng.integers(0, 4, L)) for _ in range(n)]
    B = ["".join("ACGT"[i] for i in rng.integers(0, 4, L)) for _ in range(n)]
    return A, B


def _score_plan(cls, A, B, p, gap):
    b = cls(A, B, p, n_threads=1, gap_model=gap, mode="global", grad_mode="none")
    ref = cls(A, B, p, n_threads=1, gap_model=gap, mode="global", grad_mode="none")
    ref.fill = "striped"
    b.score_and_grad()
    ref.score_and_grad()
    assert (np.asarray(b.scores()) == np.asarray(ref.scores())).all()
    return list(b._inter_plan(score_only=True))


_PAST_INT16 = r"""
import numpy as np, nwgrad
m = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 5.0, 2.0, 5.0, 2.0)
for L, seed in ((700, 21), (400, 22)):
    rng = np.random.default_rng(seed)
    A = ["".join("ACGT"[i] for i in rng.integers(0, 4, L)) for _ in range(32)]
    B = ["".join("ACGT"[i] for i in rng.integers(0, 4, L)) for _ in range(32)]
    b = nwgrad.SeqPairBatch(A, B, p, n_threads=1, gap_model="affine", mode="global", grad_mode="none")
    ref = nwgrad.SeqPairBatchDouble(A, B, p, n_threads=1, gap_model="affine", mode="global", grad_mode="none")
    ref.fill = "striped"
    b.score_and_grad(); ref.score_and_grad()
    assert (np.asarray(b.scores(), dtype=np.float64) == np.asarray(ref.scores())).all()
    print(*b._inter_plan(score_only=True))
"""


def test_float_pairs_past_int16_run_their_own_score():
    # A float32 batch with integral parameters shares int16 groups while int16's quarter rule
    # holds the pair (+2 / -3 with 5 + 2k: to ~L550).  Past it the pair's own score still
    # narrows, so it runs alone and does not fall through to the floating groups (which ran
    # at 0.43-0.57 of it).  Unrelated pairs: the band has no say.  The float route is read
    # once a process and the suite runs with it off (conftest), hence the subprocess.
    if LEVEL not in ("sse4", "avx2", "avx512"):
        pytest.skip("the rule sits in the int16-group pass, which a float batch has from SSE4 on x86")
    import os, subprocess, sys
    env = dict(os.environ, NWGRAD_FLOAT_INT="1", NWGRAD_FLOAT_NARROW="1")
    out = subprocess.run([sys.executable, "-c", _PAST_INT16], env=env, capture_output=True, text=True, check=True).stdout
    past, within = ([int(x) for x in l.split()] for l in out.strip().splitlines())
    assert past[1] == 32, past
    if WIDE:
        assert within[0] == 32, within


def test_float_kernel_score_caps():
    # Parameters that are not integral: the batch runs its floating kernels, and the shared
    # ones end at caps measured against the floating own fills (2026-12-27): AVX2 affine
    # 220000 cells, linear 125000; AVX-512 linear 800000, affine 1.6 M.
    if not WIDE or _other_backend_forced():
        pytest.skip("the AVX2 and AVX-512 tables")
    m = np.where(np.eye(4, dtype=bool), 0.74, -1.11)
    aff = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 1.85, 0.74, 1.85, 0.74)
    lin = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 0.0, 0.74, 0.0, 0.74)
    # (a refused group of under 2^18 cells a pair stays a group in a one-thread plan and its
    # worker runs the pairs alone, so the plan shows the cap only from 512 x 512)
    cases = {"avx2": ((aff, "affine", 400, 620), (lin, "linear", 300, 620)),
             "avx512": ((aff, "affine", 1000, 1500), (lin, "linear", 800, 1000))}[LEVEL]
    for p, gap, shared_len, own_len in cases:
        A, B = _unrelated(shared_len, 16, 23)
        plan = _score_plan(nwgrad.SeqPairBatch, A, B, p, gap)
        assert plan[0] == 16, (gap, shared_len, plan)
        A, B = _unrelated(own_len, 16, 24)
        plan = _score_plan(nwgrad.SeqPairBatch, A, B, p, gap)
        assert plan[1] == 16, (gap, own_len, plan)


_LEFTOVER = r"""
import sys, numpy as np, nwgrad
n = int(sys.argv[1])
m = np.where(np.eye(4, dtype=bool), 1.0, -1.0)
rng = np.random.default_rng(31)
A = ["".join("ACGT"[i] for i in rng.integers(0, 4, 200)) for _ in range(n)]
B = ["".join("ACGT"[i] for i in rng.integers(0, 4, 200)) for _ in range(n)]
for cls, ref in ((nwgrad.SeqPairBatch, nwgrad.SeqPairBatchDouble),):
    for mode in ("global", "local", "glocal"):
        for gap, go in (("affine", 2.0), ("linear", 0.0)):
            p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), go, 1.0, go, 1.0)
            b = cls(A, B, p, n_threads=1, gap_model=gap, mode=mode, grad_mode="none")
            r = ref(A, B, p, n_threads=1, gap_model=gap, mode=mode, grad_mode="none")
            r.fill = "striped"
            b.score_and_grad(); r.score_and_grad()
            assert (np.asarray(b.scores(), dtype=np.float64) == np.asarray(r.scores())).all()
            print(*b._inter_plan(score_only=True))
"""


def test_float_pairs_the_int16_groups_left_run_their_own_score():
    # A small float32 batch with integral parameters: too few pairs of one length to fill an
    # int16 group (3/4 of the float lanes here).  They used to fall through to a floating
    # group, at 0.3-0.7 of their own narrowed score from L80-L100 on; now each runs alone.
    n = {"sse4": 3, "avx2": 6, "avx512": 12}.get(LEVEL)
    if n is None:
        pytest.skip("the rule sits in the int16-group pass, which a float batch has from SSE4 on x86")
    import os, subprocess, sys
    env = dict(os.environ, NWGRAD_FLOAT_INT="1", NWGRAD_FLOAT_NARROW="1")
    out = subprocess.run([sys.executable, "-c", _LEFTOVER, str(n)], env=env, capture_output=True, text=True, check=True).stdout
    plans = [[int(x) for x in l.split()] for l in out.strip().splitlines()]
    assert len(plans) == 6
    for plan in plans:
        assert plan[0] == 0 and plan[1] == n, plans


@pytest.mark.parametrize("gap,L", [("affine", 200), ("linear", 300)])
def test_avx512_int32_pairs_the_int16_groups_left(gap, L):
    # AVX-512, an int32 batch of 12 equal pairs: too few for an int16 group (32 lanes), enough
    # for an int32 one (16).  Past ~L140 (affine) / ~L250 (linear) the pair's own int16 score
    # beats that group (0.61-0.84), so each runs alone; shorter ones keep the group.
    if LEVEL != "avx512" or _other_backend_forced():
        pytest.skip("the AVX-512 rule")
    m = np.where(np.eye(4, dtype=bool), 1.0, -1.0)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 2.0 if gap == "affine" else 0.0, 1.0,
                           2.0 if gap == "affine" else 0.0, 1.0)
    from nwgrad import _tuning
    _tuning.set_gate("inter_min_fill", "default")   # (the suite lets any group share: conftest)
    try:
        for mode in ("global", "local"):
            for length, alone in ((L, True), (100, False)):
                A, B = _unrelated(length, 12, 41)
                b = nwgrad.SeqPairBatchInt32(A, B, p, n_threads=1, gap_model=gap, mode=mode, grad_mode="none")
                ref = nwgrad.SeqPairBatchInt32(A, B, p, n_threads=1, gap_model=gap, mode=mode, grad_mode="none")
                ref.fill = "striped"
                b.score_and_grad()
                ref.score_and_grad()
                assert (np.asarray(b.scores()) == np.asarray(ref.scores())).all()
                plan = list(b._inter_plan(score_only=True))
                assert (plan[1] == 12) if alone else (plan[0] == 12), (mode, length, plan)
    finally:
        _tuning.set_gate("inter_min_fill", None)
