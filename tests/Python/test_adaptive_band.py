"""The adaptive band (band_kernel_impl.inl, band_try in simd_levels.cpp).

The contract: a Global problem with non-negative gap parameters may run on a diagonal
band whose width the tier proves sufficient; whatever it decides, the score is the full
fill's bit for bit, and a path it returns is the Pointers class's (pointers == grid),
ties included -- so alignment, guide and hard gradient are too.  Checked with the tier
off (band_global=0), forced onto every problem (2) and under the default policy with a
low length gate, across scalar types, gap models, integer and non-representable
parameters, related / unrelated / lopsided pairs.  The counters (_band_stats) show the
band really ran, proved and declined, so no branch passes vacuously.
"""
import os
import zlib

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning
from nwgrad import nwgrad_ext as E
from nwgrad.matrices import BLOSUM62

# The band is a simd tier.  conftest's NWGRAD_FORCE_KERNEL=scalar_fallback sweep hands every
# call the scalar backend, where it never runs: the counters these tests read stay 0 and
# each comparison would be of one fill with itself.
pytestmark = pytest.mark.skipif(os.environ.get("NWGRAD_FORCE_KERNEL", "").strip() == "scalar_fallback",
                                reason="the adaptive band does not run on the scalar backend")

DNA = "ACGT"
AA = "ACDEFGHIKLMNPQRSTVWY"
CLASSES = {"float32": "SeqPairBatch", "float64": "SeqPairBatchDouble", "int16": "SeqPairBatchInt16",
           "int32": "SeqPairBatchInt32", "int64": "SeqPairBatchInt64"}


@pytest.fixture(autouse=True)
def _gates():
    _tuning.reset_gates()
    E._band_stats(True, True)
    yield
    E._band_stats(True, False)
    _tuning.reset_gates()


def mutate(rng, a, alpha, sub, indel):
    b = []
    for c in a:
        r = rng.random()
        if r < indel:
            continue
        if r < 2 * indel:
            b.extend(rng.choice(list(alpha), int(rng.integers(1, 6))))
        b.append(c if rng.random() >= sub else str(rng.choice(list(alpha))))
    return "".join(b)


def pairs(rng, alpha, n, lo, hi, kind):
    A, B = [], []
    for k in range(n):
        a = "".join(rng.choice(list(alpha), int(rng.integers(lo, hi))))
        which = kind if kind != "mixed" else ("related", "unrelated", "lopsided", "near")[k % 4]
        if which == "related":
            b = mutate(rng, a, alpha, 0.10, 0.03)
        elif which == "near":
            b = mutate(rng, a, alpha, 0.01, 0.002)
        elif which == "lopsided":   # a related core inside a much longer B
            b = "".join(rng.choice(list(alpha), int(rng.integers(0, hi)))) + mutate(rng, a, alpha, 0.05, 0.01)
        else:
            b = "".join(rng.choice(list(alpha), int(rng.integers(lo, hi))))
        A.append(a)
        B.append(b if b else alpha[0])
    return A, B


def dna_params(style):
    def P(ma, mi, *g):
        m = np.where(np.eye(4, dtype=bool), float(ma), float(mi))
        return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), *map(float, g))
    if style == "edit":
        return P(0, -1, 0, 1, 0, 1)
    if style == "affine":
        return P(2, -4, 4, 2, 4, 2)
    if style == "asym":
        return P(3, -2, 5, 1, 0, 3)
    if style == "zero_ext":
        return P(1, -1, 3, 0, 2, 0)
    if style == "general":      # not match / mismatch: the looked-up scores
        rng = np.random.default_rng(7)
        m = np.where(np.eye(4, dtype=bool), rng.integers(1, 6, (4, 4)), rng.integers(-5, 1, (4, 4)))
        return nwgrad.AlignParams(nwgrad.SubstMatrix(m.astype(float), alphabet=DNA), 3.0, 1.0, 2.0, 2.0)
    raise ValueError(style)


def run(cls, A, B, p, gap, tb=None, keep=False, grad="none", threads=1):
    kw = dict(n_threads=threads, gap_model=gap, mode="global", grad_mode=grad)
    if tb:
        kw["traceback"] = tb
    b = getattr(nwgrad, cls)(A, B, p, **kw)
    b.fill = "striped"
    b.score_and_grad(keep_paths=keep)
    out = [np.array(b.scores())]
    if keep:
        out.append([b[i].aligned() for i in range(len(b))])
        out.append([list(b[i].guide_j) for i in range(len(b))])
    if grad == "hard":
        mats, gaps = b.grads()
        out += [np.array(mats), np.array(gaps)]
    return out


def same(x, y):
    assert len(x) == len(y)
    for u, v in zip(x, y):
        if isinstance(u, np.ndarray):
            assert u.tobytes() == v.tobytes() or np.array_equal(u, v)
            np.testing.assert_array_equal(u, v)
        else:
            assert u == v


@pytest.mark.parametrize("dtype", list(CLASSES))
@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("style", ["edit", "affine", "asym", "zero_ext", "general"])
def test_score_matches_full(dtype, gap, style):
    rng = np.random.default_rng(zlib.crc32(repr((dtype, gap, style)).encode()))
    A, B = pairs(rng, DNA, 24, 30, 400, "mixed")
    p = dna_params(style)
    _tuning.set_gate("band_global", 0)
    ref = run(CLASSES[dtype], A, B, p, gap)
    assert E._band_stats()[0] == 0
    _tuning.set_gate("band_global", 2)
    got = run(CLASSES[dtype], A, B, p, gap)
    tried, proved = E._band_stats()[:2]
    assert tried == len(A) and proved == len(A)      # mode 2: every problem, however wide
    same(got, ref)
    assert ref[0].tobytes() == got[0].tobytes()


@pytest.mark.parametrize("dtype", list(CLASSES))
@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("tb", ["pointers", "grid"])
@pytest.mark.parametrize("style", ["edit", "affine", "asym", "general"])
def test_path_and_gradient_match_pointers(dtype, gap, tb, style):
    rng = np.random.default_rng(zlib.crc32(repr((dtype, gap, tb, style)).encode()))
    A, B = pairs(rng, DNA, 16, 20, 300, "mixed")
    p = dna_params(style)
    _tuning.set_gate("band_global", 0)
    ref = run(CLASSES[dtype], A, B, p, gap, tb=tb, keep=True, grad="hard")
    _tuning.set_gate("band_global", 2)
    got = run(CLASSES[dtype], A, B, p, gap, tb=tb, keep=True, grad="hard")
    assert E._band_stats()[1] > 0
    same(got, ref)


@pytest.mark.parametrize("dtype", list(CLASSES))
@pytest.mark.parametrize("gap", ["affine", "linear"])
@pytest.mark.parametrize("style", ["affine", "general", "frac", "protein", "protein_frac"])
def test_every_row_width(dtype, gap, style):
    """Band rows of every width from one vector to several, either side of each vector
    edge: near-identical pairs whose length difference steps one residue at a time (the
    band's diagonals are [min(0, D) - w, max(0, D) + w]).  The kernel has a form of its own
    for narrow rows (vectors on a fixed grid, the row's ends trimmed inside the first and
    the last), so the ends must land on every lane."""
    if style.endswith("frac") and not dtype.startswith("float"):
        pytest.skip("integral parameters only")
    rng = np.random.default_rng(zlib.crc32(repr((dtype, gap, style)).encode()))
    # "protein": 20 letters, so the scores are looked up cell by cell (gathered where the
    # level has a gather: its vector steps and scalar tail must meet every row width too).
    alpha = AA if style.startswith("protein") else DNA
    A, B = [], []
    for d in range(0, 76):
        for L in (37, 150):
            a = "".join(rng.choice(list(alpha), L))
            blk = "".join(rng.choice(list(alpha), d))
            cut = int(rng.integers(0, L + 1))
            b = list(a[:cut] + blk + a[cut:])
            for k in rng.integers(0, len(b), 2):
                b[k] = str(rng.choice(list(alpha)))
            b = "".join(b)
            if (d + L) % 2:
                a, b = b, a         # D < 0 as well
            A.append(a)
            B.append(b)
    if style == "frac":
        m = np.where(np.eye(4, dtype=bool), 2.25, -3.5)
        p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), 4.1, 0.7, 3.3, 0.9)
    elif style == "protein":
        p = nwgrad.AlignParams(BLOSUM62, 11.0, 1.0, 9.0, 2.0)
    elif style == "protein_frac":
        p = nwgrad.AlignParams(BLOSUM62, 10.0, 1.0 / 3.0, 9.0, 1.0) * 0.3
    else:
        p = dna_params(style)
    for tb, keep, grad in ((None, False, "none"), ("pointers", True, "hard")):
        _tuning.set_gate("band_global", 0)
        ref = run(CLASSES[dtype], A, B, p, gap, tb=tb, keep=keep, grad=grad)
        E._band_stats(True, True)
        _tuning.set_gate("band_global", 2)
        got = run(CLASSES[dtype], A, B, p, gap, tb=tb, keep=keep, grad=grad)
        assert E._band_stats()[1] > len(A) // 2
        same(got, ref)
        assert ref[0].tobytes() == got[0].tobytes()


_ROWS_CHECK = r"""
import sys, zlib
import numpy as np
import nwgrad
from nwgrad import _tuning
from nwgrad import nwgrad_ext as E
sys.path.insert(0, sys.argv[1])
import test_adaptive_band as tb

_tuning.reset_gates()
_tuning.set_gate("inter_min_fill", None)
_tuning.set_gate("band_global", 2)
E._band_stats(True, True)
levels = [l for l in ("sse2", "sse4", "avx2", "avx512", "neon") if l in nwgrad.available_isa_levels()]
rng = np.random.default_rng(20261227)
A, B = [], []
for d in range(0, 70):          # every row width, both signs of D (test_every_row_width)
    L = (41, 130)[d % 2]
    a = "".join(rng.choice(list(tb.DNA), L))
    cut = int(rng.integers(0, L + 1))
    b = a[:cut] + "".join(rng.choice(list(tb.DNA), d)) + a[cut:]
    if d % 3 == 0:
        a, b = b, a
    A.append(a); B.append(b)
A2, B2 = tb.pairs(rng, tb.DNA, 24, 20, 320, "mixed")
A += A2; B += B2
frac = nwgrad.AlignParams(nwgrad.SubstMatrix(np.where(np.eye(4, dtype=bool), 2.25, -3.5), alphabet=tb.DNA), 4.1, 0.7, 3.3, 0.9)
n = 0
for level in levels:
    for dtype, cls in tb.CLASSES.items():
        for gap in ("affine", "linear"):
            for style in ("affine", "general", "frac"):
                if style == "frac" and not dtype.startswith("float"):
                    continue
                p = frac if style == "frac" else tb.dna_params(style)
                for kw in (dict(grad_mode="none"), dict(grad_mode="hard", traceback="pointers")):
                    b = getattr(nwgrad, cls)(A, B, p, n_threads=1, gap_model=gap, mode="global", kernel=level, **kw)
                    b.fill = "striped"
                    b.score_and_grad()
                    n += 1
st = E._band_stats()
print("CHECKED", st[8], "PROVED", st[1], "RUNS", n, "LEVELS", len(levels))
"""


def test_grid_rows_equal_the_original_rows():
    """The kernel's two forms of a row write the same cells, sentinels and codes: every fill
    of the width sweep and of mixed pairs, at every level and lane type, run in both under
    NWGRAD_BAND_ROWS=3 (which raises on the first row that differs).  Scores alone cannot
    see a wrong lane at a band's edge, so this is the test of the grid rows."""
    import os
    import subprocess
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, NWGRAD_BAND_ROWS="3", NWGRAD_FLOAT_INT="0")
    r = subprocess.run([sys.executable, "-c", _ROWS_CHECK, here], env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    line = [l for l in r.stdout.splitlines() if l.startswith("CHECKED")][-1].split()
    checked, proved, runs = int(line[1]), int(line[3]), int(line[5])
    assert proved > 0 and checked >= proved      # every proved problem had at least one fill compared
    assert runs >= 40


@pytest.mark.parametrize("cls", ["SeqPairBatch", "SeqPairBatchDouble"])
@pytest.mark.parametrize("gap", ["affine", "linear"])
def test_non_representable_parameters(cls, gap):
    """Rounding parameters: the float margin E is in force; ties are rare but the score's
    last bit is at stake."""
    rng = np.random.default_rng(11)
    A, B = pairs(rng, AA, 12, 100, 500, "mixed")
    p = nwgrad.AlignParams(BLOSUM62, 10.0, 1.0 / 3.0, 9.0, 1.0) * 0.3
    for tb, keep, grad in ((None, False, "none"), ("pointers", True, "hard")):
        _tuning.set_gate("band_global", 0)
        ref = run(cls, A, B, p, gap, tb=tb, keep=keep, grad=grad)
        _tuning.set_gate("band_global", 2)
        got = run(cls, A, B, p, gap, tb=tb, keep=keep, grad=grad)
        same(got, ref)
    assert E._band_stats()[1] > 0


def test_protein_integer_ties():
    rng = np.random.default_rng(3)
    A, B = pairs(rng, AA, 12, 100, 600, "mixed")
    p = nwgrad.AlignParams(BLOSUM62, 11.0, 1.0, 11.0, 1.0)
    for cls in ("SeqPairBatch", "SeqPairBatchInt32"):
        _tuning.set_gate("band_global", 0)
        ref = run(cls, A, B, p, "affine", tb="grid", keep=True, grad="hard")
        _tuning.set_gate("band_global", 2)
        got = run(cls, A, B, p, "affine", tb="grid", keep=True, grad="hard")
        same(got, ref)


@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_default_policy_proves_and_declines(dtype):
    """Mode 1 with a low length gate: near-identical pairs are proved on a narrow band,
    unrelated ones declined (and the predictor then holds the tier off); results equal."""
    rng = np.random.default_rng(5)
    p = dna_params("affine")
    _tuning.set_gate("band_min_len", 64)
    for kind, want_proved in (("near", True), ("unrelated", False)):
        A, B = pairs(rng, DNA, 40, 600, 900, kind)
        _tuning.set_gate("band_global", 0)
        ref = run(CLASSES[dtype], A, B, p, "affine")
        _tuning.set_gate("band_global", 1)
        E._band_stats(True, True)
        got = run(CLASSES[dtype], A, B, p, "affine")
        tried, proved, declined, fills, band_cells, full_cells, *_ = E._band_stats()
        same(got, ref)
        if want_proved:
            assert proved == len(A) and declined == 0
            assert band_cells < 0.5 * full_cells
        else:
            assert proved == 0 and 0 < declined == tried < len(A)   # the predictor skipped some


def test_negative_gap_declines():
    """A negative gap parameter voids the bound: the tier must not run."""
    rng = np.random.default_rng(9)
    A, B = pairs(rng, DNA, 8, 100, 300, "related")
    m = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), 4.0, -0.5, 4.0, 1.0)
    _tuning.set_gate("band_global", 0)
    ref = run("SeqPairBatchDouble", A, B, p, "affine")
    _tuning.set_gate("band_global", 2)
    got = run("SeqPairBatchDouble", A, B, p, "affine")
    assert E._band_stats()[1] == 0
    same(got, ref)


def test_threads_and_single_pair_functions():
    rng = np.random.default_rng(13)
    A, B = pairs(rng, DNA, 30, 200, 700, "mixed")
    p = dna_params("affine")
    _tuning.set_gate("band_global", 0)
    ref = run("SeqPairBatch", A, B, p, "affine", tb="pointers", keep=True, grad="hard", threads=1)
    ref_fn = [nwgrad.nw_score_affine(a, b, p) for a, b in zip(A, B)]
    _tuning.set_gate("band_global", 2)
    got = run("SeqPairBatch", A, B, p, "affine", tb="pointers", keep=True, grad="hard", threads=4)
    same(got, ref)
    assert [nwgrad.nw_score_affine(a, b, p) for a, b in zip(A, B)] == ref_fn


def test_tiny_and_degenerate():
    p = dna_params("affine")
    A = ["A", "ACGT", "A", "ACGTACGTAC", "AAAAAAAAAAAAAAAAAAAA", "ACGT" * 30]
    B = ["A", "A", "ACGTACGT", "ACGTACGTAC", "A", "TGCA" * 2]
    for cls in CLASSES.values():
        for gap in ("affine", "linear"):
            _tuning.set_gate("band_global", 0)
            ref = run(cls, A, B, p, gap, tb="pointers", keep=True, grad="hard")
            _tuning.set_gate("band_global", 2)
            got = run(cls, A, B, p, gap, tb="pointers", keep=True, grad="hard")
            same(got, ref)


@pytest.mark.parametrize("dtype", ["int16", "int32", "int64"])
@pytest.mark.parametrize("gap", ["affine", "linear"])
def test_int16_lanes_and_their_fallback(dtype, gap):
    """Integer problems run the band in saturating int16 lanes when the score proves the
    run; scores too low for the proof (heavy penalties on unrelated or lopsided pairs)
    re-run in the type's own lanes, gains past int16 never start there, and int16
    problems in the saturating regime (long BLOSUM62 pairs) have no other lanes."""
    rng = np.random.default_rng(zlib.crc32(repr((dtype, gap)).encode()))
    cases = []
    heavy = np.where(np.eye(4, dtype=bool), 5.0, -60.0)
    big = 30.0 if dtype == "int16" else 300.0
    cases.append((pairs(rng, DNA, 12, 60, 300, "mixed"),
                  nwgrad.AlignParams(nwgrad.SubstMatrix(heavy, alphabet=DNA), big, big / 3, big, big / 2)))
    rich = np.where(np.eye(4, dtype=bool), 90.0, -7.0)   # gains past 32766 from L ~ 370
    if dtype != "int16":
        cases.append((pairs(rng, DNA, 8, 300, 600, "mixed"),
                      nwgrad.AlignParams(nwgrad.SubstMatrix(rich, alphabet=DNA), 11.0, 3.0, 9.0, 4.0)))
    cases.append((pairs(rng, AA, 8, 300, 900, "mixed"), nwgrad.AlignParams(BLOSUM62, 11.0, 1.0, 11.0, 1.0)))
    if dtype == "int64":
        # past int16 but within int32 (the `rich` case above too): the band asks as an int32
        # problem and runs int32 lanes; past int32 as well: int64 lanes
        for scale in (300.0, 3.0e6):
            wide = np.where(np.eye(4, dtype=bool), 2.0 * scale, -3.0 * scale)
            cases.append((pairs(rng, DNA, 8, 300, 600, "mixed"),
                          nwgrad.AlignParams(nwgrad.SubstMatrix(wide, alphabet=DNA), 4 * scale, 2 * scale, 5 * scale, 2 * scale)))
    for (A, B), p in cases:
        for tb, keep, grad in ((None, False, "none"), ("pointers", True, "hard")):
            _tuning.set_gate("band_global", 0)
            ref = run(CLASSES[dtype], A, B, p, gap, tb=tb, keep=keep, grad=grad)
            _tuning.set_gate("band_global", 2)
            got = run(CLASSES[dtype], A, B, p, gap, tb=tb, keep=keep, grad=grad)
            same(got, ref)
    assert E._band_stats()[1] > 0


# ── The unit-cost tier (bitpar_unit.hpp): linear problems that are edit distance ──

def mm_params(alpha, ma, mi, g):
    k = len(alpha)
    m = np.where(np.eye(k, dtype=bool), float(ma), float(mi))
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=alpha), 0.0, float(g), 0.0, float(g))


# (match, mismatch, gap): 2 (M - X) == 2 G + M makes the score M (m + n) / 2 - (M - X) d.
UNIT = [(0, -1, 1), (2, -1, 2), (4, -2, 4), (-2, -3, 2), (6, 1, 2)]
NOT_UNIT = [(1, -1, 1), (2, -4, 2), (0, -1, 2), (0, -2, 1)]


@pytest.mark.parametrize("dtype", list(CLASSES))
@pytest.mark.parametrize("prm", UNIT + NOT_UNIT)
@pytest.mark.parametrize("alpha", [DNA, AA])
def test_unit_cost_scores(dtype, prm, alpha):
    rng = np.random.default_rng(zlib.crc32(repr((dtype, prm, alpha)).encode()))
    A, B = pairs(rng, alpha, 16, 1, 700, "mixed")
    A += ["".join(rng.choice(list(alpha), 1500))]
    B += [mutate(rng, A[-1], alpha, 0.08, 0.04)]
    A += [alpha[0], alpha[0] * 65, alpha[1] * 64, alpha[0] * 129]
    B += [alpha[1] * 3, alpha[0] * 64, alpha[1], alpha[0] * 128 + alpha[1] * 200]
    p = mm_params(alpha, *prm)
    _tuning.set_gate("band_global", 0)
    ref = run(CLASSES[dtype], A, B, p, "linear")
    _tuning.set_gate("band_global", 2)
    got = run(CLASSES[dtype], A, B, p, "linear")
    st = E._band_stats()
    assert st[7] == (len(A) if prm in UNIT else 0)
    assert st[0] == len(A) and st[1] == len(A)
    assert ref[0].tobytes() == got[0].tobytes()
    if prm in UNIT:                                   # ... and they are the edit distance
        M, X, G = prm
        b = nwgrad.SeqPairBatchInt64(A, B, mm_params(alpha, 0, -1, 1), n_threads=1, gap_model="linear", mode="global",
                                     grad_mode="none")
        _tuning.set_gate("band_global", 0)
        b.score_and_grad()
        d = -np.array(b.scores())
        want = np.array([M * (len(x) + len(y)) / 2 for x, y in zip(A, B)]) - (M - X) * d
        np.testing.assert_array_equal(np.array(ref[0], dtype=float), want)


@pytest.mark.parametrize("dtype", list(CLASSES))
@pytest.mark.parametrize("tb", ["pointers", "grid", None])
@pytest.mark.parametrize("prm", [(0, -1, 1), (2, -1, 2)])
def test_unit_cost_paths(dtype, tb, prm):
    rng = np.random.default_rng(zlib.crc32(repr((dtype, tb, prm)).encode()))
    A, B = pairs(rng, DNA, 20, 1, 500, "mixed")
    p = mm_params(DNA, *prm)
    _tuning.set_gate("band_global", 0)
    ref = run(CLASSES[dtype], A, B, p, "linear", tb=tb, keep=True, grad="hard")
    _tuning.set_gate("band_global", 2)
    got = run(CLASSES[dtype], A, B, p, "linear", tb=tb, keep=True, grad="hard")
    assert E._band_stats()[7] == len(A)
    same(got, ref)


def test_unit_cost_policy_and_threads():
    rng = np.random.default_rng(11)
    A, B = pairs(rng, DNA, 80, 60, 900, "mixed")       # unrelated pairs too: never declined
    As, Bs = pairs(rng, DNA, 12, 4, 11, "mixed")       # under every floor
    A += As; B += Bs
    p = mm_params(DNA, 0, -1, 1)
    _tuning.set_gate("band_global", 0)
    ref = run("SeqPairBatchInt32", A, B, p, "linear")
    refp = run("SeqPairBatch", A, B, p, "linear", keep=True)
    _tuning.set_gate("band_global", 1)
    E._band_stats(True, True)
    got = run("SeqPairBatchInt32", A, B, p, "linear", threads=4)
    # the tier's floor for a pair on its own fill (run() sets fill "striped";
    # kUnitOwnMinLen: score-only 12 at AVX2 / AVX-512 / NEON, 20 at the SSE levels), below
    # band_min_len's 300
    # (by the level the batch runs at: the suite's forced backend, else the CPU's best)
    import conftest
    level = conftest._current_backend
    if level in (None, "auto"): level = nwgrad.simd_isa()
    floor = 20 if level in ("sse2", "sse4") else 12
    n_long = sum(min(len(x), len(y)) >= floor for x, y in zip(A, B))
    assert 0 < n_long < len(A)
    assert E._band_stats()[7] == n_long and E._band_stats()[2] == 0
    assert ref[0].tobytes() == got[0].tobytes()
    # an explicit band_min_len replaces the floor
    _tuning.set_gate("band_min_len", 400)
    E._band_stats(True, True)
    got = run("SeqPairBatchInt32", A, B, p, "linear", threads=2)
    assert E._band_stats()[7] == sum(min(len(x), len(y)) >= 400 for x, y in zip(A, B))
    _tuning.set_gate("band_min_len", "default")
    assert ref[0].tobytes() == got[0].tobytes()
    same(run("SeqPairBatch", A, B, p, "linear", keep=True, threads=3), refp)
