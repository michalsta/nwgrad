"""The float route: score-only float32 / double problems with integral parameters run the
integer score kernels (simd_levels.cpp, float_int_score).

The contract is bit-identity with the floating kernels, the sign of a zero included: while
every reachable value is an exactly representable integer the floating kernel computes the
same integer, and outside that range, or with any non-integral or negative parameter, the
route declines.  The switch (NWGRAD_FLOAT_INT) is read once a process, so each setting
runs in its own and the two are compared by the raw bytes of every score.  (The suite
itself runs with the route off: conftest.py.)
"""
import os
import platform
import subprocess
import sys

import pytest

import nwgrad

SIMD = nwgrad.get_isa_level() != "scalar_fallback"
X86 = platform.machine().lower() not in ("aarch64", "arm64")

_CODE = r"""
import sys, zlib, numpy as np, nwgrad
from nwgrad import nwgrad_ext as E
N = int(sys.argv[1]); rng = np.random.default_rng(int(sys.argv[2]))
FN = {("linear", "global"): "nw_score", ("linear", "local"): "sw_score", ("linear", "glocal"): "glocal_score",
      ("affine", "global"): "nw_score_affine", ("affine", "local"): "sw_score_affine", ("affine", "glocal"): "glocal_score_affine"}
out = []; E._score16_stats(True, True); E._band_stats(True, True); E._float_route_stats(True, True); zeros = 0
for it in range(N):
    na = int(rng.choice([4, 4, 20, 7, 2])); alpha = "ACGTDEFHIKLMNPQRSVWY"[:na]
    scale = int(rng.choice([1, 1, 1, 2, 5, 20, 100, 400, 3000, 100000]))
    eye = np.eye(na, dtype=bool); st = rng.integers(0, 5)
    if st == 0: M = np.where(eye, scale * int(rng.integers(0, 12)), -scale * int(rng.integers(0, 6)))
    elif st == 1:
        r = rng.integers(-4 * scale, 3 * scale + 1, (na, na)); M = np.where(eye, rng.integers(scale, 11 * scale + 1, (na, na)), np.minimum(r, r.T))
    elif st == 2: M = rng.integers(-6 * scale, 7 * scale + 1, (na, na))
    elif st == 3: M = np.zeros((na, na))                       # zero scores everywhere: zero results
    else: M = np.where(eye, 1, 0) * scale
    M = M.astype(float)
    go = [float(rng.integers(0, 12 * scale + 1)) for _ in range(2)]; ge = [float(rng.integers(0, 3 * scale + 1)) for _ in range(2)]
    if rng.random() < 0.5: go[1] = go[0]; ge[1] = ge[0]
    kind = rng.integers(0, 10)
    if kind == 0: M[int(rng.integers(0, na)), int(rng.integers(0, na))] += 0.5      # one non-integral score
    elif kind == 1: ge[0] += 0.25
    elif kind == 2: go[0] = -go[0]                                                   # a negative open
    elif kind == 3: ge = [0.0, 0.0]; go = [0.0, 0.0]
    elif kind == 4: M = -np.abs(M); ge[0] = -0.0 if rng.random() < 0.5 else ge[0]
    P = nwgrad.AlignParams(nwgrad.SubstMatrix(M, alphabet=alpha), go[0], ge[0], go[1], ge[1])
    m = int(rng.choice([1, 2, 7, 22, 60, 150, 400, 900])); n = max(1, int(m * rng.choice([1.0, 1.0, 0.5, 2.0, 0.05, 1.1])))
    if rng.random() < 0.2: n = int(rng.integers(1, 1500))
    a = rng.integers(0, na, m)
    if rng.random() < 0.7:
        b = np.resize(a, n).copy(); f = rng.random(n) < rng.choice([0.0, 0.02, 0.15, 0.4]); b[f] = rng.integers(0, na, int(f.sum()))
    else: b = rng.integers(0, na, n)
    A = "".join(alpha[i] for i in a); B = "".join(alpha[i] for i in b)
    for gm in ("affine", "linear"):
        for mode in ("global", "local", "glocal"):
            for suf, cls in (("", nwgrad.SeqPairBatch), ("_double", nwgrad.SeqPairBatchDouble)):
                try:
                    r = getattr(nwgrad, FN[(gm, mode)] + suf)(A, B, P)
                    bt = cls([A, A[: max(1, m // 2)]], [B, B], P, n_threads=1, gap_model=gm, mode=mode, grad_mode="none")
                    bt.fill = "striped" if it % 2 else "interpair"
                    bt.score_and_grad(); s = bt.scores()
                    vals = np.array([r, s[0], s[1]], dtype=np.float64)
                    zeros += int((vals == 0).sum())
                    out.append(vals.tobytes())
                except Exception as e:
                    out.append(type(e).__name__.encode())
    # Paths and hard gradients, own fills: the direction-code fills and Grid behind the
    # float route for paths, and (long related Global pairs) the adaptive band's integer
    # lanes (simd_levels.cpp).  Every mode; `auto` is Pointers or Grid by size.
    if m >= 22:
        hb = int(rng.choice([512, 512, 64, 16]))
        for gm in ("affine", "linear"):
            for mode in ("global", "local", "glocal"):
                for cls in (nwgrad.SeqPairBatch, nwgrad.SeqPairBatchDouble):
                    for tb in ("auto", "pointers", "grid"):
                        try:
                            bt = cls([A], [B], P, n_threads=1, gap_model=gm, mode=mode, grad_mode="hard", traceback=tb)
                            bt.fill = "striped"; bt.hb_cutoff = hb
                            bt.score_and_grad(keep_paths=True)
                            mats, gaps = bt.grads()
                            out += [np.array(bt.scores(), dtype=np.float64).tobytes(), "|".join(bt[0].aligned()).encode(),
                                    np.array(bt[0].guide_j, dtype=np.int64).tobytes(),
                                    np.array(mats).tobytes(), np.array(gaps).tobytes()]
                        except Exception as e:
                            out.append(type(e).__name__.encode())
print(zlib.crc32(b"".join(out)), len(out), zeros, E._score16_stats()[0], E._band_stats()[1], *E._float_route_stats())
"""


def _run(env, n, seed):
    e = dict(os.environ, **env)
    out = subprocess.run([sys.executable, "-c", _CODE, str(n), str(seed)], env=e, capture_output=True, text=True, check=True)
    return [int(x) for x in out.stdout.split()]


@pytest.mark.parametrize("seed", [1, 2])
def test_scores_are_the_floating_kernels_bit_for_bit(seed):
    # Per-pair functions and batches (own fills and shared), float32 and double, every mode
    # and gap model, Global paths and hard gradients (the adaptive band's integer lanes);
    # integral parameters of every size, and the cases the route must leave
    # alone (a non-integral score or gap, a negative open, all-zero parameters, -0.0).
    off = _run({"NWGRAD_FLOAT_INT": "0"}, 120, seed)
    # The route alone: float narrowing (test_float_narrow.py) takes most path fills ahead of
    # it, so the route's own counters below are asserted with narrowing off ...
    on = _run({"NWGRAD_FLOAT_INT": "1", "NWGRAD_FLOAT_NARROW": "0"}, 120, seed)
    assert on[0] == off[0]
    # ... and the results with both on are the same bytes.
    assert _run({"NWGRAD_FLOAT_INT": "1", "NWGRAD_FLOAT_NARROW": "1"}, 120, seed)[0] == off[0]
    assert off[2] > 100          # zero scores were among them (their sign is compared too)
    assert off[3] == 0           # off: no float problem reaches an integer tier
    assert off[5:] == [0, 0, 0, 0, 0]
    if SIMD:
        # on: every kind of route ran -- score-only, direction-code fills, Grid's forward
        # pass and base block ...
        assert min(on[5:9]) > 0, on
    if SIMD and X86:
        assert on[3] > 0         # ... the int16 proving tier (its own counter),
        assert on[4] > 0 and on[9] > 0   # and the adaptive band's integer lanes


_LIVE = r"""
import numpy as np, nwgrad
from nwgrad import nwgrad_ext as E
rng = np.random.default_rng(2)
a = rng.integers(0, 4, 3000); b = a.copy(); f = rng.random(3000) < 0.1; b[f] = rng.integers(0, 4, int(f.sum()))
A = "".join("ACGT"[i] for i in a); B = "".join("ACGT"[i] for i in b)
def P(x): return nwgrad.AlignParams(nwgrad.SubstMatrix(np.where(np.eye(4, dtype=bool), 9.0, -4.0) + x, alphabet="ACGT"), 11.0, 1.0, 11.0, 1.0)
for x in (0.0, 0.5):
    E._score16_stats(True, True)
    s = nwgrad.sw_score_affine(A, B, P(x)); d = nwgrad.sw_score_affine_double(A, B, P(x))
    print(int(E._score16_stats()[0]), float(s), float(d))
"""


@pytest.mark.skipif(not (SIMD and X86), reason="needs the int16 proving tier (x86 simd levels)")
def test_route_runs_for_integral_parameters_only():
    # 3000 residues at +9 a match: past both of int16's a-priori bounds (the quarter rule and
    # the saturating regime), so the route's integer kernel is the proving tier, whose
    # counter shows it ran -- once for float32, once for double.
    e = dict(os.environ, NWGRAD_FLOAT_INT="1")
    out = subprocess.run([sys.executable, "-c", _LIVE], env=e, capture_output=True, text=True, check=True).stdout.splitlines()
    runs_int, s32, s64 = out[0].split()
    runs_real = out[1].split()[0]
    assert int(runs_int) == 2 and float(s32) == float(s64)      # float32 and double both ran int16 lanes
    assert int(runs_real) == 0                                   # +0.5 on every score: the floating kernels


_LIVE8 = r"""
import numpy as np, nwgrad
from nwgrad import nwgrad_ext as E
rng = np.random.default_rng(5)
AA = "ARNDCQEGHILKMFPSTWYV"
def seq(n): return "".join(AA[i] for i in rng.integers(0, 20, n))
P = nwgrad.AlignParams(nwgrad.matrices.BLOSUM62, 11.0, 1.0, 11.0, 1.0)
PL = nwgrad.AlignParams(nwgrad.matrices.BLOSUM62, 0.0, 4.0, 0.0, 4.0)
out = []; E._score8_stats(True, True)
for k in range(6):                      # unrelated pairs: Local scores well under 127
    a, b = seq(2100 + 37 * k), seq(2200 - 41 * k)
    out += [nwgrad.sw_score_affine(a, b, P), nwgrad.sw_score_affine_double(a, b, P),
            nwgrad.sw_score(a, b, PL), nwgrad.sw_score_double(a, b, PL)]
a = seq(2100); out += [nwgrad.sw_score_affine(a, a, P), nwgrad.sw_score_affine(seq(2100), seq(2100), P)]   # one that overflows int8, one after it
print(int(E._score8_stats()[0]), " ".join(repr(float(x)) for x in out))
"""


@pytest.mark.skipif(not (SIMD and X86), reason="the int8 score tier is on by default on x86 simd levels only")
def test_the_int8_tier_serves_floating_local_scores():
    # Local score-only on long unrelated pairs: the integer classes run these in int8 lanes
    # (proved per problem), and so does the route.  Same bits as the floating kernels; the
    # tier's counter shows it ran; a self-pair (score far past 127) is refused and still right.
    outs = []
    for v in ("0", "1"):
        e = dict(os.environ, NWGRAD_FLOAT_INT=v)
        outs.append(subprocess.run([sys.executable, "-c", _LIVE8], env=e, capture_output=True, text=True, check=True).stdout.split())
    assert outs[0][1:] == outs[1][1:]
    # (how many of the 26 calls: the predictor's, which depends on the level's lanes -- 10 at sse4, more at avx2)
    assert int(outs[0][0]) == 0 and int(outs[1][0]) >= 4

