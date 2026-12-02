"""The k best alignments: nwgrad.alignments() / SeqPair.alignments(), a lazy iterator of the
distinct paths through a pair's DP graph, best first.

Checked against an exhaustive oracle written here (no DP): every path the recurrences admit,
from every start cell to every end cell the mode offers, scored move by move.  With
integer-valued (or dyadic) parameters every score is exact in every precision, so the
generator's score sequence must equal the oracle's sorted one exactly, and at each score
level the two must hold the same alignments (start, end, moves).  Also: #1 is align()'s path
(pointers and scores tracebacks) with score_and_grad()'s gradient; each later path's
gradient equals the oracle's own count; laziness, the limits, the freed tables.
"""

import itertools
import random

import numpy as np
import pytest

import nwgrad
from nwgrad import nwgrad_ext

ALPHA = "ACG"
N = len(ALPHA)
# dtype -> (generator, pair class)
DTYPES = {
    "float32": (nwgrad.alignments, nwgrad.SeqPair),
    "double": (nwgrad.alignments_double, nwgrad.SeqPairDouble),
    "int16": (nwgrad.alignments_int16, nwgrad.SeqPairInt16),
    "int32": (nwgrad.alignments_int32, nwgrad.SeqPairInt32),
    "int64": (nwgrad.alignments_int64, nwgrad.SeqPairInt64),
}
FLAG_NAMES = ("a_begin", "a_end", "b_begin", "b_end")
FIXED = {"global": (False, False, False, False), "glocal": (False, False, True, True),
         "overlap": (True, True, True, True)}


# ── The oracle ──────────────────────────────────────────────────────────────

def mode_flags(mode, free_ends):
    if mode == "local":
        return None
    if mode == "semiglobal":
        return tuple(free_ends)
    return FIXED[mode]


def oracle(a, b, mats, gaps, affine, flags, track=None, gap_track=None):
    """Every path of the DP graph: [(score, start, end, moves)].  flags None: Local (any start,
    any interior end after at least one move, no move along row 0 / column 0, plus ONE empty
    alignment at (0, 0)).  Else (a_begin, a_end, b_begin, b_end): starts (0, 0), row 0 under a
    free B begin, column 0 under a free A begin; ends (m, n), row m under a free B end, column
    n under a free A end; a move along row 0 / column 0 only where that border is charged."""
    m, n = len(a), len(b)
    ia = [ALPHA.index(c) for c in a]
    ib = [ALPHA.index(c) for c in b]
    tk = list(track) if track is not None else [0] * m
    gk = list(gap_track) if gap_track is not None else ([tk[0] if m else 0] + tk)
    local = flags is None
    if local:
        free_row0 = free_col0 = True
        starts = [(i, j) for i in range(m + 1) for j in range(n + 1)]
    else:
        ab, ae, bb, be = flags
        free_row0, free_col0 = bb, ab
        starts = [(0, 0)] + [(0, j) for j in range(1, n + 1) if bb] + [(i, 0) for i in range(1, m + 1) if ab]

    def is_end(i, j, k):
        if local:
            return i >= 1 and j >= 1 and k >= 1
        return (i == m and (j == n or be)) or (j == n and i < m and ae)

    out = []

    def dfs(start, i, j, moves, score, prev):
        if is_end(i, j, len(moves)):
            out.append((score, start, (i, j), tuple(moves)))
        if i < m and j < n:
            moves.append(0)
            dfs(start, i + 1, j + 1, moves, score + mats[tk[i]][ia[i]][ib[j]], 0)
            moves.pop()
        if i < m and (j > 0 or not free_col0):   # a gap in B, charged by the row it enters
            s = tk[i]
            c = gaps[s][3] + (gaps[s][2] if affine and prev != 1 else 0.0)
            moves.append(1)
            dfs(start, i + 1, j, moves, score - c, 1)
            moves.pop()
        if j < n and (i > 0 or not free_row0):   # a gap in A, charged by its row's gap set
            s = gk[i]
            c = gaps[s][1] + (gaps[s][0] if affine and prev != 2 else 0.0)
            moves.append(2)
            dfs(start, i, j + 1, moves, score - c, 2)
            moves.pop()

    for st in starts:
        dfs(st, st[0], st[1], [], 0.0, None)
    if local:
        out.append((0.0, (0, 0), (0, 0), ()))
    return out


def oracle_grad(a, b, K, start, moves, affine, track=None, gap_track=None):
    m = len(a)
    ia = [ALPHA.index(c) for c in a]
    ib = [ALPHA.index(c) for c in b]
    tk = list(track) if track is not None else [0] * m
    gk = list(gap_track) if gap_track is not None else ([tk[0] if m else 0] + tk)
    M = np.zeros((K, N, N))
    G = np.zeros((K, 4))
    i, j = start
    prev = None
    for mv in moves:
        if mv == 0:
            M[tk[i], ia[i], ib[j]] += 1
            i += 1
            j += 1
        elif mv == 1:
            s = tk[i]
            i += 1
            G[s, 3] -= 1
            if affine and prev != 1:
                G[s, 2] -= 1
        else:
            s = gk[i]
            j += 1
            G[s, 1] -= 1
            if affine and prev != 2:
                G[s, 0] -= 1
        prev = mv
    return M, G


def ident(aln):
    """(start, end, moves) from the coordinates (run boundaries: they determine the moves)."""
    ci, cj = (list(map(int, r)) for r in aln.coordinates())
    mv = []
    for k in range(len(ci) - 1):
        dx, dy = ci[k + 1] - ci[k], cj[k + 1] - cj[k]
        mv += [0] * dx if (dx and dy) else ([1] * dx if dx else [2] * dy)
    return (ci[0], cj[0]), (ci[-1], cj[-1]), tuple(mv)


def gapped(a, b, start, moves):
    i, j = start
    sa, sb = [], []
    for mv in moves:
        sa.append("-" if mv == 2 else a[i])
        sb.append("-" if mv == 1 else b[j])
        i += mv != 2
        j += mv != 1
    return "".join(sa), "".join(sb)


# ── Helpers ─────────────────────────────────────────────────────────────────

def make_params(mats, gaps):
    return nwgrad.AlignParams.from_arrays(np.ascontiguousarray(mats, dtype=float),
                                          np.ascontiguousarray(gaps, dtype=float), ALPHA)


def rand_case(rng, lo, hi, integral=True, K=1):
    m, n = rng.randint(lo, hi), rng.randint(lo, hi)
    a = "".join(rng.choice(ALPHA) for _ in range(m))
    b = "".join(rng.choice(ALPHA) for _ in range(n))
    if integral:
        mats = [[[float(rng.randint(-2, 3)) for _ in range(N)] for _ in range(N)] for _ in range(K)]
        gaps = [[float(rng.randint(0, 2)) for _ in range(4)] for _ in range(K)]
    else:   # dyadic: still exact in float32
        mats = [[[rng.randint(-8, 8) / 4.0 for _ in range(N)] for _ in range(N)] for _ in range(K)]
        gaps = [[rng.randint(0, 6) / 4.0 for _ in range(4)] for _ in range(K)]
    return a, b, mats, gaps


def mode_kw(mode, free_ends):
    kw = {"mode": mode}
    if mode == "semiglobal":
        kw["free_ends"] = tuple(free_ends)
    return kw


def check_against_oracle(gen_fn, a, b, mats, gaps, gm, mode, free_ends, track=None, gap_track=None,
                         grads=True):
    params = make_params(mats, gaps)
    affine = gm == "affine"
    extra = {}
    if track is not None:
        extra = {"track": track, "gap_track": gap_track}
    got = list(gen_fn(a, b, params, gap_model=gm, **mode_kw(mode, free_ends), **extra))
    ref = oracle(a, b, mats, gaps, affine, mode_flags(mode, free_ends), track, gap_track)
    assert len(got) == len(ref)
    scores = [x.score for x in got]
    assert scores == sorted((r[0] for r in ref), reverse=True)
    assert [x.rank for x in got] == list(range(1, len(got) + 1))
    by_level = {}
    for r in ref:
        by_level.setdefault(r[0], set()).add(r[1:])
    seen = {}
    for x in got:
        seen.setdefault(x.score, set()).add(ident(x))
    assert seen == by_level
    K = len(mats)
    for x in got:
        st, en, mv = ident(x)
        assert (x.start, x.end) == (st, en)
        assert tuple(x.aligned()) == gapped(a, b, st, mv)
        if grads:
            M, G = oracle_grad(a, b, K, st, mv, affine, track, gap_track)
            g = x.grad
            assert np.array_equal(g.matrices, M) and np.array_equal(g.gaps, G)
    return got


SWEEP_MODES = [("global", None), ("local", None), ("glocal", None), ("overlap", None)]


def sg_modes(rng, k):
    return [("semiglobal", tuple(rng.random() < 0.5 for _ in range(4))) for _ in range(k)]


# ── The oracle sweep ────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("gm", ["linear", "affine"])
@pytest.mark.parametrize("seed", range(6))
def test_matches_oracle_integral(dtype, gm, seed):
    rng = random.Random(1000 * seed + 7)
    gen_fn = DTYPES[dtype][0]
    for mode, fe in SWEEP_MODES + sg_modes(rng, 3):
        a, b, mats, gaps = rand_case(rng, 0, 4)
        check_against_oracle(gen_fn, a, b, mats, gaps, gm, mode, fe, grads=(dtype in ("float32", "int32")))


@pytest.mark.parametrize("dtype", ["float32", "double"])
@pytest.mark.parametrize("gm", ["linear", "affine"])
@pytest.mark.parametrize("seed", range(4))
def test_matches_oracle_dyadic(dtype, gm, seed):
    rng = random.Random(77 + seed)
    for mode, fe in SWEEP_MODES + sg_modes(rng, 2):
        a, b, mats, gaps = rand_case(rng, 1, 4, integral=False)
        check_against_oracle(DTYPES[dtype][0], a, b, mats, gaps, gm, mode, fe)


@pytest.mark.parametrize("gm", ["linear", "affine"])
@pytest.mark.parametrize("mode,fe", SWEEP_MODES + [("semiglobal", (True, False, False, True)),
                                                    ("semiglobal", (False, True, True, False))])
def test_every_flag_set_and_empty_sides(gm, mode, fe):
    """Every free-end set on small pairs, including empty sequences."""
    rng = random.Random(5)
    mats = [[[float(rng.randint(-2, 3)) for _ in range(N)] for _ in range(N)]]
    gaps = [[1.0, 1.0, 2.0, 1.0]]
    for a, b in [("", ""), ("A", ""), ("", "CG"), ("AC", "A"), ("GAC", "CAGG")]:
        check_against_oracle(nwgrad.alignments_double, a, b, mats, gaps, gm, mode, fe)
    if mode == "semiglobal":
        for flags in itertools.product([False, True], repeat=4):
            check_against_oracle(nwgrad.alignments_int32, "ACG", "GA", mats, gaps, gm, mode, flags)


@pytest.mark.parametrize("gm", ["linear", "affine"])
@pytest.mark.parametrize("mode,fe", SWEEP_MODES + [("semiglobal", (True, True, False, False))])
def test_tracks_match_oracle(gm, mode, fe):
    rng = random.Random(42)
    for _ in range(3):
        a, b, mats, gaps = rand_case(rng, 1, 4, K=2)
        track = [rng.randint(0, 1) for _ in a]
        gap_track = [rng.randint(0, 1) for _ in range(len(a) + 1)]
        for dt in ("double", "int16"):
            check_against_oracle(DTYPES[dt][0], a, b, mats, gaps, gm, mode, fe, track, gap_track)


@pytest.mark.parametrize("gm", ["linear", "affine"])
@pytest.mark.parametrize("mode,fe", SWEEP_MODES + [("semiglobal", (True, False, True, True))])
def test_longer_prefix_matches_oracle(gm, mode, fe):
    """Length 6: the first 300 against the oracle's (complete score levels only)."""
    rng = random.Random(606)
    a, b, mats, gaps = rand_case(rng, 6, 6)
    params = make_params(mats, gaps)
    it = nwgrad.alignments_int32(a, b, params, gap_model=gm, **mode_kw(mode, fe))
    got = []
    for x in it:
        got.append(x)
        if len(got) >= 300:
            break
    ref = sorted(oracle(a, b, mats, gaps, gm == "affine", mode_flags(mode, fe)), key=lambda r: -r[0])
    assert [x.score for x in got] == [r[0] for r in ref[:len(got)]]
    last = got[-1].score
    full = {s for s in {x.score for x in got} if s != last}
    for s in full:
        assert {ident(x) for x in got if x.score == s} == {r[1:] for r in ref if r[0] == s}


# ── #1 is align()'s path ────────────────────────────────────────────────────

def pair_kw(mode, fe):
    kw = {"mode": mode}
    if mode == "semiglobal":
        kw["free_ends"] = tuple(fe)
    return kw


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("gm", ["linear", "affine"])
@pytest.mark.parametrize("tb", ["pointers", "scores"])
def test_first_is_align_path(dtype, gm, tb):
    gen_fn, Pair = DTYPES[dtype]
    rng = random.Random(f"{dtype}-{gm}-{tb}")
    for trial in range(25):
        # ties: a small alphabet and a matrix with repeated values
        a, b, mats, gaps = rand_case(rng, 0, 9)
        params = make_params(mats, gaps)
        for mode, fe in SWEEP_MODES + sg_modes(rng, 2):
            sp = Pair(a, b, params, gap_model=gm, grad_mode="hard", traceback=tb, **pair_kw(mode, fe))
            s, g = sp.score_and_grad()
            first = next(gen_fn(a, b, params, gap_model=gm, **mode_kw(mode, fe)))
            assert first.score == s
            assert first.aligned() == sp.aligned()
            assert np.array_equal(first.coordinates(), sp.coordinates())
            fg = first.grad
            assert np.array_equal(fg.matrices, g.matrices) and np.array_equal(fg.gaps, g.gaps)
            p1 = next(sp.alignments())
            assert p1.score == s and p1.aligned() == sp.aligned()


@pytest.mark.parametrize("dtype", ["float32", "double"])
@pytest.mark.parametrize("gm", ["linear", "affine"])
def test_first_is_align_path_real_params(dtype, gm):
    """Non-representable parameters (0.1 steps, normal matrices): the DP-accumulated order."""
    gen_fn, Pair = DTYPES[dtype]
    rng = np.random.default_rng(31)
    for trial in range(20):
        m, n = rng.integers(0, 12, size=2)
        a = "".join(rng.choice(list(ALPHA), size=m))
        b = "".join(rng.choice(list(ALPHA), size=n))
        params = make_params([rng.normal(size=(N, N))], [rng.integers(1, 9, size=4) / 10.0])
        for mode, fe in SWEEP_MODES:
            sp = Pair(a, b, params, gap_model=gm, grad_mode="hard", traceback="pointers", **pair_kw(mode, fe))
            s, g = sp.score_and_grad()
            got = list(gen_fn(a, b, params, gap_model=gm, max_count=40, **mode_kw(mode, fe)))
            assert got[0].score == s and got[0].aligned() == sp.aligned()
            assert np.array_equal(got[0].grad.matrices, g.matrices)
            sc = [x.score for x in got]
            assert sc == sorted(sc, reverse=True)
            assert len({ident(x) for x in got}) == len(got)
            # each score is its moves' own, to the precision's rounding
            tol = 1e-4 if dtype == "float32" else 1e-9
            mats, gaps = params.matrices, params.gaps
            for x in got:
                st, en, mv = ident(x)
                M, G = oracle_grad(a, b, 1, st, mv, gm == "affine")
                rescore = float((M * mats).sum() + (G * gaps).sum())
                assert abs(rescore - x.score) <= tol * (1 + abs(rescore))


def test_kernels_agree():
    """Every backend writes the same tables: the same sequence."""
    rng = random.Random(9)
    a = "".join(rng.choice(ALPHA) for _ in range(40))
    b = "".join(rng.choice(ALPHA) for _ in range(35))
    params = make_params([[[2.0 if i == j else -1.0 for j in range(N)] for i in range(N)]], [[2, 1, 2, 1]])
    for gm in ("linear", "affine"):
        for mode in ("global", "local", "glocal"):
            ref = [(x.score, ident(x)) for x in nwgrad.alignments(a, b, params, gap_model=gm, mode=mode,
                                                                kernel="scalar_fallback", max_count=60)]
            for lv in nwgrad.available_isa_levels():
                got = [(x.score, ident(x)) for x in nwgrad.alignments(a, b, params, gap_model=gm, mode=mode,
                                                                    kernel=lv, max_count=60)]
                assert got == ref, lv


def test_deterministic_ties():
    params = make_params([np.ones((N, N))], [[1, 1, 1, 1]])
    for gm in ("linear", "affine"):
        for mode in ("global", "local", "overlap"):
            runs = [[ident(x) for x in nwgrad.alignments_double("ACGAC", "CAGA", params, gap_model=gm, mode=mode)]
                    for _ in range(2)]
            assert runs[0] == runs[1]
            assert len(set(runs[0])) == len(runs[0])


# ── Laziness, limits, lifetime, errors ─────────────────────────────────────

def test_lazy():
    params = make_params([[[1 if i == j else -1 for j in range(N)] for i in range(N)]], [[1, 1, 1, 1]])
    for mode in ("global", "local", "glocal"):
        it = nwgrad.alignments("ACGGACGACCAGACG" * 4, "CAGGACGACAGGC" * 4, params, mode=mode)
        first = next(it)
        assert it._bookkeeping == (0, 0)          # #1 straight from the tables
        assert not first._grad_ready
        for _ in range(9):
            next(it)
        nodes, entries = it._bookkeeping
        L = 15 * 4 + 13 * 4
        assert nodes <= 10 * L                    # a chain per path, not the table
        assert first._grad_ready is False
        first.grad
        assert first._grad_ready


def test_limits_and_lifetime():
    params = make_params([np.eye(N)], [[1, 1, 1, 1]])
    base = nwgrad_ext._kbest_live_runs()
    it = nwgrad.alignments("ACGACG", "CGAC", params, max_count=3)
    assert nwgrad_ext._kbest_live_runs() == base + 1
    got = list(it)
    assert len(got) == 3 and it.exhausted and it.yielded == 3
    assert nwgrad_ext._kbest_live_runs() == base   # closed at the limit: tables freed
    assert got[2].grad.gaps.shape == (1, 4)        # a yielded path keeps what grad needs
    allp = list(nwgrad.alignments("ACGACG", "CGAC", params))
    lo = allp[10].score
    cut = list(nwgrad.alignments("ACGACG", "CGAC", params, min_score=lo))
    assert [x.score for x in cut] == [x.score for x in allp if x.score >= lo]
    it = nwgrad.alignments("ACGACG", "CGAC", params)
    next(it)
    assert nwgrad_ext._kbest_live_runs() == base + 1
    del it
    assert nwgrad_ext._kbest_live_runs() == base   # dropped: tables freed
    assert list(nwgrad.alignments("ACG", "AC", params, max_count=0)) == []


def test_errors():
    params = make_params([np.eye(N)], [[1, 1, 1, 1]])
    with pytest.raises(ValueError, match="band"):
        nwgrad.alignments("ACG", "AC", params, band=2)
    with pytest.raises(ValueError):
        nwgrad.alignments("ACX", "AC", params)
    with pytest.raises(ValueError):
        nwgrad.alignments("ACG", "AC", params, mode="semiglobal")
    soft = nwgrad.SeqPair("ACG", "AC", params, grad_mode="soft")
    with pytest.raises(ValueError, match="soft"):
        soft.alignments()
    with pytest.raises(ValueError):
        nwgrad.alignments_int32("ACG", "AC", make_params([np.eye(N) * 0.5], [[1, 1, 1, 1]]))


def test_pair_views_and_settings():
    """SeqPair.alignments() takes the pair's own settings, a batch's view included."""
    rng = random.Random(3)
    mats = [[[float(rng.randint(-2, 3)) for _ in range(N)] for _ in range(N)] for _ in range(2)]
    gaps = [[1, 1, 2, 1], [2, 1, 1, 1]]
    params = make_params(mats, gaps)
    a, b = "ACGGA", "CGAC"
    tr, gt = [0, 1, 1, 0, 1], [1, 0, 1, 1, 0, 0]
    for gm in ("linear", "affine"):
        for mode, fe in SWEEP_MODES + [("semiglobal", (True, False, False, True))]:
            ref = [(x.score, ident(x)) for x in nwgrad.alignments_double(
                a, b, params, gap_model=gm, track=tr, gap_track=gt, **mode_kw(mode, fe))]
            sp = nwgrad.SeqPairDouble(a, b, params, gap_model=gm, track=tr, gap_track=gt, **pair_kw(mode, fe))
            assert [(x.score, ident(x)) for x in sp.alignments()] == ref
            batch = nwgrad.SeqPairBatchDouble([a, "AC"], [b, "CA"], params, gap_model=gm,
                                              tracks=[tr, None], gap_tracks=[gt, None], **pair_kw(mode, fe))
            assert [(x.score, ident(x)) for x in batch[0].alignments()] == ref
