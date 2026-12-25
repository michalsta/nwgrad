"""Band paths with several workers (simd_levels.hpp: band_path_max_frac, BandJob::nt).

Two things, neither of which may move a result:
  - a path whose code table leaves the cache with several workers runs on the band only
    while the band's share of the table is under a cap per gap model, type and worker
    count (it used to decline outright for the floating types, and never for integers);
  - there the codes are written with non-temporal stores (NWGRAD_BAND_NT forces them on
    or off: an environment switch read once, so the forced runs are subprocesses).
"""
import os
import subprocess
import sys

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning
from nwgrad import nwgrad_ext as E

CODE = r'''
import sys, zlib
import numpy as np
import nwgrad
from nwgrad import _tuning
CL = {"float32": nwgrad.SeqPairBatch, "float64": nwgrad.SeqPairBatchDouble, "int16": nwgrad.SeqPairBatchInt16,
      "int32": nwgrad.SeqPairBatchInt32, "int64": nwgrad.SeqPairBatchInt64}
rng = np.random.default_rng(7); S = np.array(list("ACGT"))
def pairs(n, lo, hi):
    A, B = [], []
    for _ in range(n):
        b = S[rng.integers(0, 4, int(rng.integers(lo, hi)))]; a = b.copy()
        m = rng.random(len(a)) < 0.08; a[m] = S[rng.integers(0, 4, int(m.sum()))]
        a = a[rng.random(len(a)) > 0.03]
        A.append("".join(a) or "A"); B.append("".join(b))
    return A, B
A, B = pairs(10, 40, 700)
out = []
for name, mat in (("unit", np.where(np.eye(4, dtype=bool), 2.0, -4.0)), ("gen", np.array([[5,-4,-3,-4],[-4,5,-4,-2],[-3,-4,6,-4],[-4,-2,-4,5]], float))):
    sm = nwgrad.SubstMatrix(mat, alphabet="ACGT")
    for gm, P in (("affine", nwgrad.AlignParams(sm, 4.0, 2.0, 4.0, 2.0)), ("linear", nwgrad.AlignParams(sm, 0.0, 2.0, 0.0, 2.0))):
        for dt in CL:
            for lv in [l for l in nwgrad.available_isa_levels() if l != "scalar_fallback"]:
                for tb in ("pointers", "auto"):
                    res = []
                    for band in (2, 0):
                        with _tuning.override(band_global=band):
                            b = CL[dt](A, B, P, n_threads=3, gap_model=gm, mode="global", grad_mode="hard", kernel=lv, traceback=tb)
                            b.score_and_grad(keep_paths=True)
                            res.append((np.asarray(b.scores()).tobytes(), [b[i].aligned() for i in range(len(A))],
                                        [np.asarray(g).tobytes() for g in b.grads()]))
                    if tb == "pointers": assert res[0] == res[1], (name, gm, dt, lv)
                    else: assert res[0][0] == res[1][0], (name, gm, dt, lv)
                    out.append(zlib.crc32(repr(res[1]).encode()))
print("OK", len(out), zlib.crc32(repr(out).encode()))
'''


@pytest.mark.parametrize("nt", ["0", "1"])
def test_forced_band_paths_equal_the_full_fill_with_and_without_nt(nt):
    env = dict(os.environ, NWGRAD_BAND_NT=nt)
    r = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.startswith("OK"), r.stdout


def test_cap_table():
    f = E._band_path_max_frac
    assert f(True, 0, 1) > 1 and f(True, 0, 2) > 1            # no cap for one or two workers
    assert f(True, 0, 3) == pytest.approx(0.33) and f(True, 0, 6) == pytest.approx(0.24)
    assert f(True, 0, 12, True) == pytest.approx(0.13) and f(False, 0, 12, True) == f(False, 0, 6)
    assert f(True, 0, 64) == f(True, 0, 6)
    assert f(False, 0, 3) > f(False, 0, 4) > f(False, 0, 5) > f(False, 0, 6)
    assert f(False, 2, 6) >= 1.0                               # affine integers: the level's own budget


def test_policy_results_do_not_depend_on_the_worker_count():
    # the default policy at 1, 3 and 6 threads, long enough for the band to be asked
    rng = np.random.default_rng(3); S = np.array(list("ACGT"))
    A, B = [], []
    for _ in range(12):
        b = S[rng.integers(0, 4, 900)]; a = b.copy()
        m = rng.random(900) < 0.1; a[m] = S[rng.integers(0, 4, int(m.sum()))]
        A.append("".join(a[rng.random(900) > 0.05])); B.append("".join(b))
    sm = nwgrad.SubstMatrix(np.where(np.eye(4, dtype=bool), 2.0, -4.0), alphabet="ACGT")
    for gm, P in (("affine", nwgrad.AlignParams(sm, 4.0, 2.0, 4.0, 2.0)), ("linear", nwgrad.AlignParams(sm, 0.0, 2.0, 0.0, 2.0))):
        for cls in (nwgrad.SeqPairBatch, nwgrad.SeqPairBatchDouble, nwgrad.SeqPairBatchInt32):
            ref = None
            for thr in (1, 3, 6):
                for band in (1, 0):
                    with _tuning.override(band_global=band):
                        b = cls(A, B, P, n_threads=thr, gap_model=gm, mode="global", grad_mode="hard", traceback="pointers")
                        b.score_and_grad(keep_paths=True)
                        got = (np.asarray(b.scores()).tobytes(), [b[i].aligned() for i in range(12)],
                               [np.asarray(g).tobytes() for g in b.grads()])
                    ref = got if ref is None else ref
                    assert got == ref, (gm, cls.__name__, thr, band)
