"""The int16 proving score tier (score16_kernel_impl.inl, Aligner::score_i16p_).

The contract: an int32 / int64 score-only problem that int16's a-priori bound refuses may
run in saturating int16 lanes, and is re-run wider whenever that kernel cannot prove its
result, so a saturated value never leaks -- every score equals the wide kernel's and the
double one with the tier on (gate 2: every eligible problem), off (0) and at its default.
Checked across gap models, modes, every ISA level (kernel=), parameters up to the int16
limits and problems straddling both proofs (a Local score of 32767; Global / Glocal's
score > G - 32768 with G <= 32766).  The tier's counters (_score16_stats) show it really
ran and really overflowed, so neither branch passes vacuously.
"""
import os
import platform
import subprocess
import sys
import zlib

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning
from nwgrad import nwgrad_ext as E

DNA = "ACGT"
PROT = "ACDEFGHIKLMNPQRSTVWY"
MODES = ["global", "local", "glocal"]
SCORE_FN = {("linear", "global"): "nw_score", ("linear", "local"): "sw_score",
            ("linear", "glocal"): "glocal_score", ("affine", "global"): "nw_score_affine",
            ("affine", "local"): "sw_score_affine", ("affine", "glocal"): "glocal_score_affine"}
# (conftest's NWGRAD_FORCE_KERNEL=scalar_fallback sweep hands every call the scalar backend,
# which has no tier: the tests that count its runs then have nothing to count.)
SIMD = (nwgrad.get_isa_level() != "scalar_fallback"
        and os.environ.get("NWGRAD_FORCE_KERNEL", "").strip() != "scalar_fallback")
# The default: gate 1 at every x86 level, 0 on AArch64 (simd_levels.hpp).
DEFAULT_ON = (platform.machine().lower() not in ("aarch64", "arm64")
              and nwgrad.get_isa_level() in ("sse2", "sse4", "avx2", "avx512"))


@pytest.fixture(autouse=True)
def _stats():
    _tuning.reset_gates()
    _tuning.set_gate("score_int8", 0)     # the int8 tier would take the small problems first
    if "band_global" in _tuning.GATES:    # ... and the adaptive band the Global ones
        _tuning.set_gate("band_global", 0)
    E._score16_stats(True, True)
    yield
    E._score16_stats(True, False)
    _tuning.reset_gates()


def _params(rng, alpha, style):
    n = len(alpha)
    eye = np.eye(n, dtype=bool)
    if style == "small":
        m = np.where(eye, rng.integers(1, 6, (n, n)), rng.integers(-5, 2, (n, n)))
        g = rng.integers(0, 6, 4)
    elif style == "large":     # a few hundred a step: short problems reach the int16 range
        m = np.where(eye, rng.integers(200, 900, (n, n)), rng.integers(-900, 100, (n, n)))
        g = rng.integers(0, 600, 4)
    else:                      # the int16 limits
        m = np.where(eye, 32767, rng.choice([-32767, -1, 0], (n, n)))
        g = rng.choice([0, 1, 16383, 16384, 32767], 4)
        g[1] = min(g[1], 32767 - g[0]); g[3] = min(g[3], 32767 - g[2])
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m.astype(float), alphabet=alpha), *map(float, g))


def _pair(rng, alpha, la, lb, homology):
    a = "".join(rng.choice(list(alpha), la))
    if homology:
        b = list(a)
        for _ in range(int(rng.integers(0, 4))):
            b[int(rng.integers(0, len(b)))] = str(rng.choice(list(alpha)))
        b = "".join(rng.choice(list(alpha), int(rng.integers(0, 8)))) + "".join(b)
    else:
        b = "".join(rng.choice(list(alpha), lb))
    return a, b


def _all(fn, a, b, p, kernel="auto"):
    """Tier forced (2), off (0) and at its default, at int32 and int64; then the double."""
    out = []
    for gate in (2, 0, "default"):
        with _tuning.override(score_int16=gate):
            out.append(getattr(nwgrad, fn + "_int32")(a, b, p, kernel=kernel))
            out.append(getattr(nwgrad, fn + "_int64")(a, b, p, kernel=kernel))
            try:      # int16 itself: where the type takes the problem (gate 2 runs the tier for it too)
                out.append(getattr(nwgrad, fn + "_int16")(a, b, p, kernel=kernel))
            except (OverflowError, ValueError):
                pass
    out.append(getattr(nwgrad, fn + "_double")(a, b, p))
    return out


@pytest.mark.parametrize("gm", ["affine", "linear"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("style", ["small", "large", "limits"])
def test_scores_equal_the_wide_kernels(gm, mode, style):
    rng = np.random.default_rng(zlib.crc32(f"{gm} {mode} {style}".encode()))
    fn = SCORE_FN[(gm, mode)]
    for it in range(60):
        alpha = DNA if it % 3 else PROT
        p = _params(rng, alpha, style)
        a, b = _pair(rng, alpha, int(rng.integers(1, 150)), int(rng.integers(1, 150)), it % 2 == 0)
        got = _all(fn, a, b, p)
        assert len(set(got)) == 1, (a, b, got)
    if SIMD and (style != "limits" or mode == "local"):   # (the limits' Global G is past 32766 from two residues on)
        assert E._score16_stats()[0] > 0


@pytest.mark.parametrize("gm", ["affine", "linear"])
@pytest.mark.parametrize("mode", MODES)
def test_every_isa_level(gm, mode):
    rng = np.random.default_rng(7)
    fn = SCORE_FN[(gm, mode)]
    cases = []
    for k in range(24):
        alpha = DNA if k % 2 else PROT
        cases.append((_params(rng, alpha, "large" if k % 3 else "small"),
                      *_pair(rng, alpha, int(rng.integers(1, 200)), int(rng.integers(1, 200)), k % 2 == 0)))
    for level in nwgrad.available_isa_levels():
        for p, a, b in cases:
            got = _all(fn, a, b, p, kernel=level)
            assert len(set(got)) == 1, (level, a, b, got)


def test_local_straddles_32767():
    # match 1000: the Local score of a planted copy is 1000 * its length, so 30..35
    # straddles 32767 (32 holds, 33 overflows)
    m = np.where(np.eye(4, dtype=bool), 1000.0, -1000.0)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), 2000.0, 1000.0, 2000.0, 1000.0)
    rng = np.random.default_rng(3)
    E._score16_stats(True)
    for L in range(28, 38):
        a = "".join(rng.choice(list(DNA), L))
        for fn in ("sw_score", "sw_score_affine"):
            got = _all(fn, a, "GG" + a + "TT", p)
            assert got[-1] == 1000 * L and len(set(got)) == 1, (L, got)
    # the exact edge: 32766 holds, 32767 cannot be told from a clamp and re-runs
    for top in (32766, 32767):
        m1 = np.where(np.eye(4, dtype=bool), float(top), -1.0)
        p1 = nwgrad.AlignParams(nwgrad.SubstMatrix(m1, alphabet=DNA), 1.0, 1.0, 1.0, 1.0)
        got = _all("sw_score_affine", "A", "A", p1)
        assert got[-1] == top and len(set(got)) == 1
    if SIMD:
        runs, over = E._score16_stats()
        assert runs > over > 0     # both branches taken


def test_global_straddles_the_gain_test():
    # G = min(m, n) * 500: 65 residues give 32500 (within the precondition), 66 give 33000
    # (refused up front).  Unrelated pairs score at or below G - 32768 and re-run wider.
    m = np.where(np.eye(4, dtype=bool), 500.0, -500.0)
    # (gaps dear enough that an unrelated pair cannot buy matches with them)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), 3000.0, 1500.0, 3000.0, 1500.0)
    rng = np.random.default_rng(4)
    for L in (10, 40, 64, 65, 66, 67):
        for hom in (True, False):
            a, b = _pair(rng, DNA, L, L, hom)
            for fn in ("nw_score", "nw_score_affine", "glocal_score", "glocal_score_affine"):
                got = _all(fn, a, b, p)
                assert len(set(got)) == 1, (L, fn, got)
    if SIMD:
        runs, over = E._score16_stats()
        assert runs > over > 0


def test_the_gain_bound_is_per_residue():
    # One letter scores 30000 against itself, the others 1: min(m, n) * smax_pos would
    # refuse any Global problem of two residues, the per-residue sums admit every pair
    # holding at most one W on either side.
    alpha = "AW"
    m = np.array([[1.0, -1.0], [-1.0, 30000.0]])
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=alpha), 2.0, 1.0, 2.0, 1.0)
    E._score16_stats(True)
    for a, b in (("AAAAWAAAA", "AAAWAAAAA"), ("AAAAAAAA", "AAWWWWAAAA"), ("WAAAAAAA", "AAAAAAAW")):
        for fn in ("nw_score_affine", "glocal_score", "sw_score_affine"):
            got = _all(fn, a, b, p)
            assert len(set(got)) == 1, (a, b, fn, got)
    if SIMD:
        runs, over = E._score16_stats()
        assert runs >= 18 and over == 0


def test_negative_gaps_and_wide_parameters_skip_the_tier():
    m = np.where(np.eye(4, dtype=bool), 2.0, -1.0)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), -1.0, 1.0, 2.0, 1.0)
    E._score16_stats(True)
    assert len(set(_all("sw_score_affine", "ACGTACGT", "ACGAACGT", p))) == 1
    wide = nwgrad.AlignParams(nwgrad.SubstMatrix(np.where(np.eye(4, dtype=bool), 40000.0, -1.0), alphabet=DNA),
                              2.0, 1.0, 2.0, 1.0)
    assert len(set(_all("sw_score_affine", "ACGTACGT", "ACGAACGT", wide))) == 1
    assert E._score16_stats() == (0, 0)


def _long_pair(rng, L, alpha=DNA, sub=0.1):
    a = rng.choice(list(alpha), L)
    b = a.copy()
    flip = rng.random(L) < sub
    b[flip] = rng.choice(list(alpha), int(flip.sum()))
    return "".join(a), "".join(b)


def test_default_takes_what_the_a_priori_bound_refuses():
    # DNA 2 / -4, gaps 4 + 2k at L 5000: past int16's a-priori bound (its ramp alone is
    # 2 * L), within the proof (a related pair scores ~7000 Local, G = 10000 Global).
    if not (SIMD and DEFAULT_ON):
        pytest.skip("the int16 proving tier is off by default at this level")
    m = np.where(np.eye(4, dtype=bool), 2.0, -4.0)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), 4.0, 2.0, 4.0, 2.0)
    rng = np.random.default_rng(5)
    a, b = _long_pair(rng, 5000)
    short = "ACGTTGCA" * 20
    for fn in ("sw_score_affine", "nw_score_affine", "glocal_score_affine", "sw_score", "nw_score"):
        want = getattr(nwgrad, fn + "_double")(a, b, p)
        for ty in ("_int32", "_int64"):
            # The predictor (per thread and problem type, never reset by the counters) may
            # still hold a rate an earlier test left, and then holds this first call off; a
            # held call's wide score re-arms it, so prime it with this very problem.
            getattr(nwgrad, fn + ty)(a, b, p)
            E._score16_stats(True)
            assert getattr(nwgrad, fn + ty)(a, b, p) == want
            assert E._score16_stats() == (1, 0), (fn, ty)
        # a short problem passes the a-priori bound (int32) or is below the minimum row
        E._score16_stats(True)
        assert getattr(nwgrad, fn + "_int32")(short, short, p) == getattr(nwgrad, fn + "_double")(short, short, p)
        assert getattr(nwgrad, fn + "_int64")(short, short, p) == getattr(nwgrad, fn + "_double")(short, short, p)
        assert E._score16_stats() == (0, 0), fn


def _settle_rebase_backoff(fn, *args):
    # The rebased kernel's back-off is per thread and problem type and outlives a test: a
    # failed proof leaves up to 255 problems of the type that skip the tier (the last phase
    # of the test below ends with four still owed).  Run a problem that only the rebased
    # kernel proves until the tier sends it there DIRECTLY -- one run, no failure -- which
    # it does only with nothing owed.  (A plain failure followed by the rebased run, (2, 1),
    # does not pass through the back-off and proves nothing about it.)
    E._score16_stats(True)
    for _ in range(600):
        fn(*args)
        if E._score16_stats(True) == (1, 0):
            return
    raise AssertionError("the rebased kernel never ran directly")


def test_the_predictor_holds_off_after_a_failed_proof():
    if not (SIMD and DEFAULT_ON):
        pytest.skip("the int16 proving tier is off by default at this level")
    rng = np.random.default_rng(6)
    # Local: match 40 at L 1200 -- G = 48000 >= 32767 and a self-alignment scores 48000.
    m = np.where(np.eye(4, dtype=bool), 40.0, -40.0)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), 80.0, 40.0, 80.0, 40.0)
    a = "".join(rng.choice(list(DNA), 1200))
    u = "".join(rng.choice(list(DNA), 1200))
    with _tuning.override(score_int16=0):                        # (the double oracle too: with integral parameters it
        want_au = nwgrad.sw_score_affine_double(a, u, p)         #  would run this tier itself -- the float route)
    _settle_rebase_backoff(nwgrad.sw_score_affine_int32, a, a, p)
    with _tuning.override(score_int16=2):
        nwgrad.sw_score_affine_int32(a, u, p)                    # a low score re-arms the predictor
    nwgrad.sw_score_affine_int32(a, u, p)
    E._score16_stats(True)
    got = [nwgrad.sw_score_affine_int32(a, a, p) for _ in range(10)]
    assert set(got) == {48000.0}
    # The plain kernel is tried once and fails; the rebased one (score16_rebase_impl.inl)
    # proves that problem and, the predictor now expecting the plain one to fail, the nine after it.
    assert E._score16_stats(True) == (11, 1)
    assert nwgrad.sw_score_affine_int32(a, u, p) == want_au   # still the rebased one; its score re-arms
    assert E._score16_stats(True) == (1, 0)
    assert nwgrad.sw_score_affine_int32(a, u, p) == want_au
    assert E._score16_stats(True) == (1, 0)
    # Global: match 10 at L 1200 (G = 12000); an unrelated pair scores far below G - 32768
    # (mismatches at -40), a related one well above it.
    m2 = np.where(np.eye(4, dtype=bool), 10.0, -40.0)
    p2 = nwgrad.AlignParams(nwgrad.SubstMatrix(m2, alphabet=DNA), 80.0, 40.0, 80.0, 40.0)
    r = _long_pair(rng, 1200, sub=0.05)
    with _tuning.override(score_int16=0):
        want_u = nwgrad.nw_score_affine_int32(a, u, p2)
        want_r = nwgrad.nw_score_affine_int32(*r, p2)
    assert want_u <= 12000 - 32768 < want_r
    _settle_rebase_backoff(nwgrad.nw_score_affine_int32, a, u, p2)
    with _tuning.override(score_int16=2):
        nwgrad.nw_score_affine_int32(*r, p2)
    nwgrad.nw_score_affine_int32(*r, p2)                         # a small rate: armed
    E._score16_stats(True)
    assert {nwgrad.nw_score_affine_int32(a, u, p2) for _ in range(10)} == {want_u}
    assert E._score16_stats(True) == (11, 1)                     # one failed proof; the rebased kernel proves all ten
    assert nwgrad.nw_score_affine_int32(*r, p2) == want_r        # the rebased one once more; its score re-arms
    assert E._score16_stats(True) == (1, 0)
    assert nwgrad.nw_score_affine_int32(*r, p2) == want_r
    assert E._score16_stats(True) == (1, 0)
    # What the rebased kernel cannot prove either: mismatches at -400 take the unrelated
    # pair's score ~300000 below any bound.  Its own back-off: after a failure the type's
    # next 1, then 3, then 7 problems skip the tier.
    m3 = np.where(np.eye(4, dtype=bool), 10.0, -400.0)
    p3 = nwgrad.AlignParams(nwgrad.SubstMatrix(m3, alphabet=DNA), 800.0, 200.0, 800.0, 200.0)   # (segments x extend must fit int16 at 8 lanes)
    with _tuning.override(score_int16=0):
        want_h = nwgrad.nw_score_affine_int32(a, u, p3)
    seen = []
    for _ in range(10):
        assert nwgrad.nw_score_affine_int32(a, u, p3) == want_h
        seen.append(E._score16_stats(True))
    assert seen == [(2, 2), (0, 0), (1, 1), (0, 0), (0, 0), (0, 0), (1, 1), (0, 0), (0, 0), (0, 0)]


def test_the_predictor_test_does_not_depend_on_what_ran_before():
    # CI (an AVX-512 runner, the backend sweep) met the test above with its own previous
    # round's back-off still owed on the thread: (9, 1) runs where it expects (11, 1).
    if not (SIMD and DEFAULT_ON):
        pytest.skip("the int16 proving tier is off by default at this level")
    test_the_predictor_holds_off_after_a_failed_proof()
    test_the_predictor_holds_off_after_a_failed_proof()


def test_long_linear_rows_come_first_for_every_type():
    # Linear gaps from 64 int16 segments on: the tier's one-row kernel runs before the
    # a-priori narrowing, for int16 / int32 / int64 alike; affine int16 / int32 problems
    # within the a-priori bound keep their own kernels.
    if not (SIMD and DEFAULT_ON):
        pytest.skip("the int16 proving tier is off by default at this level")
    m = np.where(np.eye(4, dtype=bool), 1.0, -1.0)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), 2.0, 1.0, 2.0, 1.0)
    rng = np.random.default_rng(9)
    a, b = _long_pair(rng, 2500 if nwgrad.simd_isa() == "avx512" else 1500)   # 64 segments of 32 lanes
    for fn in ("sw_score", "nw_score", "glocal_score"):
        want = getattr(nwgrad, fn + "_double")(a, b, p)
        for ty, runs in (("_int16", 1), ("_int32", 1), ("_int64", 1)):
            E._score16_stats(True)
            assert getattr(nwgrad, fn + ty)(a, b, p) == want
            assert E._score16_stats() == (runs, 0), (fn, ty)
    # Affine: Global keeps its own kernels at int16 / int32 at every length; Local does too
    # below kScoreInt16pLocalAffineFirstCols (1500 columns), and from there, at 16 lanes
    # (AVX2), the scan runs first for every type.
    a2, b2 = _long_pair(rng, 1000)
    a3, b3 = _long_pair(rng, 1900)
    assert len(b2) < 1500 <= len(b3)
    # int64 (whose a-priori narrowing is to int32 lanes) takes the tier first from 32 int16
    # segments; it is asserted on the first pair only.  For the shorter ones the count
    # depends on the level's lane count (1000 columns are 31 segments of 32 lanes) and, in
    # Global, on whether the adaptive band answers first (its predictor is a process's).
    def check(fn, aa, bb, first, i64, **kw):
        want = getattr(nwgrad, fn + "_double")(aa, bb, p)
        for ty, runs in (("_int16", int(first)), ("_int32", int(first)), ("_int64", i64)):
            E._score16_stats(True)
            assert getattr(nwgrad, fn + ty)(aa, bb, p, **kw) == want
            st = E._score16_stats()
            if runs is None:
                assert st[1] == 0 and st[0] in (0, 1), (fn, ty, len(bb), kw)
            else:
                assert st == (runs, 0), (fn, ty, len(bb), kw)

    check("nw_score_affine", a, b, False, 1)
    # The Local rule is a level's (16 int16 lanes: AVX2), so these name their kernel: the
    # default level is not the backend under a forced sweep.
    for lv in [l for l in ("sse2", "sse4", "avx2", "avx512") if l in nwgrad.available_isa_levels()]:
        check("nw_score_affine", a3, b3, False, None, kernel=lv)
        check("sw_score_affine", a2, b2, False, None, kernel=lv)
        check("sw_score_affine", a3, b3, lv == "avx2", None, kernel=lv)


def test_narrow_off_and_the_env_switch():
    code = ("import nwgrad, numpy as np; from nwgrad import nwgrad_ext as E, _tuning; E._score16_stats(True, True);"
            "_tuning.set_gate('score_int8', 0);"
            "p = nwgrad.AlignParams(nwgrad.SubstMatrix(np.where(np.eye(4, dtype=bool), 2.0, -4.0), alphabet='ACGT'), 4.0, 2.0, 4.0, 2.0);"
            "a = 'ACGTTGCAAC' * 500;"
            "s = nwgrad.sw_score_affine_int32(a, a, p); print(int(s), E._score16_stats()[0])")
    for env, runs in (({"NWGRAD_INT_NARROW": "0"}, 0), ({"NWGRAD_INT16P": "0"}, 0),
                      ({"NWGRAD_INT16P": "1"}, 1), ({}, int(DEFAULT_ON))):
        e = dict(os.environ, **env)
        out = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, check=True).stdout.split()
        assert int(out[0]) == 10000
        if SIMD:
            assert int(out[1]) == runs, (env, out)


def test_batches_take_the_tier():
    # Long pairs of a score-only batch run their own fills, each through compute_score.
    rng = np.random.default_rng(8)
    m = np.where(np.eye(4, dtype=bool), 2.0, -4.0)
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=DNA), 4.0, 2.0, 4.0, 2.0)
    pairs = [_long_pair(rng, int(rng.integers(4500, 5500))) for _ in range(6)]
    A, B = [x for x, _ in pairs], [y for _, y in pairs]
    for mode in MODES:
        for gm in ("affine", "linear"):
            ref = nwgrad.SeqPairBatchDouble(A, B, p, gap_model=gm, mode=mode, grad_mode="none", n_threads=2)
            ref.score_and_grad()
            for cls in ("SeqPairBatchInt32", "SeqPairBatchInt64"):
                for gate in (2, 0, "default"):
                    with _tuning.override(score_int16=gate):
                        b = getattr(nwgrad, cls)(A, B, p, gap_model=gm, mode=mode, grad_mode="none", n_threads=2)
                        E._score16_stats(True)
                        b.score_and_grad()
                        assert list(b.scores()) == list(ref.scores()), (mode, gm, cls, gate)
                        if SIMD and gate == 2:
                            assert E._score16_stats()[0] == len(A)


# ── The rebased scan (score16_rebase_impl.inl) ─────────────────────────────────────
# NWGRAD_INT16P_REBASE is read once a process, so each setting runs in its own.
_REBASE_CODE = r"""
import sys, zlib, numpy as np, nwgrad
from nwgrad import _tuning, nwgrad_ext as E
FN = {("linear", "global"): "nw_score", ("linear", "local"): "sw_score", ("linear", "glocal"): "glocal_score",
      ("affine", "global"): "nw_score_affine", ("affine", "local"): "sw_score_affine", ("affine", "glocal"): "glocal_score_affine"}
_tuning.set_gate("score_int8", 0)
if "band_global" in _tuning.GATES: _tuning.set_gate("band_global", 0)
rng = np.random.default_rng(11)
out = []; E._score16_stats(True, True)
for it in range(int(sys.argv[1])):
    na = int(rng.choice([4, 6, 20])); alpha = "ACGTDEFHIKLMNPQRSVWY"[:na]
    scale = int(rng.choice([1, 3, 20, 100, 400])); eye = np.eye(na, dtype=bool)
    if rng.random() < 0.5: M = np.where(eye, scale * int(rng.integers(1, 12)), -scale * int(rng.integers(0, 6)))
    else: M = rng.integers(-6 * scale, 7 * scale, (na, na))
    go = [int(rng.integers(0, 12 * scale)) for _ in range(2)]; ge = [int(rng.integers(0, 3 * scale)) for _ in range(2)]
    if rng.random() < 0.5: go[1] = go[0]; ge[1] = ge[0]
    P = nwgrad.AlignParams(nwgrad.SubstMatrix(M.astype(float), alphabet=alpha), go[0], ge[0], go[1], ge[1])
    m = int(rng.choice([1, 2, 5, 33, 150, 400, 1100])); n = max(1, int(m * rng.choice([1.0, 1.0, 0.5, 2.0, 0.05, 1.1])))
    a = rng.integers(0, na, m)
    if rng.random() < 0.7:
        b = np.resize(a, n).copy(); f = rng.random(n) < rng.choice([0.02, 0.15, 0.4]); b[f] = rng.integers(0, na, int(f.sum()))
    else: b = rng.integers(0, na, n)
    A = "".join(alpha[i] for i in a); B = "".join(alpha[i] for i in b)
    for gm in ("affine", "linear"):
        for mode in ("global", "local", "glocal"):
            for suf in ("_int32", "_int64"):
                f = getattr(nwgrad, FN[(gm, mode)] + suf)
                for gate in ((0, 0) if sys.argv[2] == "off" else (2, "default")):
                    _tuning.set_gate("score_int16", gate); out.append(int(f(A, B, P)))
r, o = E._score16_stats()
print(zlib.crc32(np.array(out, dtype=np.int64).tobytes()), r, o)
"""


def _rebase_run(env, n=60, gates="on"):
    e = dict(os.environ, **env)
    out = subprocess.run([sys.executable, "-c", _REBASE_CODE, str(n), gates], env=e, capture_output=True, text=True, check=True)
    h, runs, over = out.stdout.split()
    return int(h), int(runs), int(over)


def test_rebased_scan_gives_the_wide_scores():
    # Every score, with the tier forced and at its default, under: the tier off (the wide
    # kernels: the reference), the rebased kernel never / where needed / everywhere, and
    # everywhere with blocks of 1 and 3 rows (the base moves at every row, ...).
    ref = _rebase_run({}, gates="off")
    assert ref[1] == 0
    seen = {}
    for env in ({"NWGRAD_INT16P_REBASE": "0"}, {}, {"NWGRAD_INT16P_REBASE": "2"},
                {"NWGRAD_INT16P_REBASE": "2", "NWGRAD_INT16P_REBASE_ROWS": "1"},
                {"NWGRAD_INT16P_REBASE": "2", "NWGRAD_INT16P_REBASE_ROWS": "3"}):
        got = _rebase_run(env)
        assert got[0] == ref[0], env
        seen[tuple(sorted(env.items()))] = got
    if SIMD:
        off = seen[(("NWGRAD_INT16P_REBASE", "0"),)]
        on = seen[()]
        # the rebased kernel runs problems the plain ones cannot take at all
        assert off[1] > 0 and on[1] > off[1], (off, on)


_REBASE_LIVE = r"""
import numpy as np, nwgrad
from nwgrad import _tuning, nwgrad_ext as E
_tuning.set_gate("score_int8", 0)
if "band_global" in _tuning.GATES: _tuning.set_gate("band_global", 0)
_tuning.set_gate("score_int16", 2)
rng = np.random.default_rng(5)
P = nwgrad.AlignParams(nwgrad.SubstMatrix(np.where(np.eye(4, dtype=bool), 60.0, -45.0), alphabet="ACGT"), 70.0, 9.0, 70.0, 9.0)
a = rng.integers(0, 4, 1500); b = a.copy(); f = rng.random(1500) < 0.1; b[f] = rng.integers(0, 4, int(f.sum()))
A = "".join("ACGT"[i] for i in a); B = "".join("ACGT"[i] for i in b)
for fn in ("nw_score_affine", "glocal_score_affine", "sw_score_affine", "nw_score", "glocal_score"):
    want = getattr(nwgrad, fn + "_double")(A, B, P)
    E._score16_stats(True, True)
    got = getattr(nwgrad, fn + "_int32")(A, B, P)
    r, o = E._score16_stats()
    print(fn, int(got == want), int(want), r, o)
"""


@pytest.mark.skipif(not SIMD, reason="the tier needs a simd level")
def test_rebased_scan_takes_what_the_plain_kernels_refuse():
    # 1500 residues at +60 a match: the gain bound is 90000 and the scores ~60000, far past
    # int16.  With the rebased kernel every one is proved in int16 lanes (a run, no failed
    # proof for Global / Glocal; Local's plain run fails first and the rebased one follows);
    # without it Global / Glocal are not run at all and Local's proof fails.
    def run(env):
        e = dict(os.environ, **env)
        out = subprocess.run([sys.executable, "-c", _REBASE_LIVE], env=e, capture_output=True, text=True, check=True)
        return {l.split()[0]: tuple(int(x) for x in l.split()[1:]) for l in out.stdout.splitlines()}
    on, off = run({}), run({"NWGRAD_INT16P_REBASE": "0"})
    for fn, (ok, want, runs, over) in on.items():
        assert ok == 1 and want > 40000, (fn, want)
        assert (runs, over) == ((2, 1) if fn.startswith("sw") else (1, 0)), (fn, runs, over)
    for fn, (ok, want, runs, over) in off.items():
        assert ok == 1
        assert (runs, over) == ((1, 1) if fn.startswith("sw") else (0, 0)), (fn, runs, over)
