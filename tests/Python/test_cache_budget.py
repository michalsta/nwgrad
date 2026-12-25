"""The SSE levels' one-thread float budget follows the machine's cache (cache_half_kb).

Routing only: a lane of a shared fill is the pair's own table, so results are bit for bit
the same wherever the cap sits.  The cap is read once per process (NWGRAD_CACHE_HALF_KB or
the C library), so each case runs in a child process.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning


CHILD = r"""
import json, sys
import numpy as np
import nwgrad
from nwgrad import _tuning
dtype, L, level = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cls = {"float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble, "int32": nwgrad.SeqPairBatchInt32}[dtype]
rng = np.random.default_rng(L)
S = np.array(list("ACGT"))
A = ["".join(S[rng.integers(0, 4, L)]) for _ in range(16)]
B = ["".join(S[rng.integers(0, 4, L)]) for _ in range(16)]
dm = np.where(np.eye(4, dtype=bool), 2.0, -4.0)
P = nwgrad.AlignParams(nwgrad.SubstMatrix(dm, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)
out = {}
for mode in ("global", "local"):
    with _tuning.override(inter_min_fill=0, band_global=0):
        b = cls(A, B, P, n_threads=1, gap_model="affine", mode=mode, grad_mode="hard", kernel=level)
        b.score_and_grad()
        out[mode] = [list(b._inter_plan())[:2], np.asarray(b.scores()).tobytes().hex(),
                     [np.asarray(x).tobytes().hex() for x in b.grads()]]
print(json.dumps(out))
"""


def _child(dtype, L, level, half_kb):
    env = dict(os.environ)
    env.pop("NWGRAD_FORCE_KERNEL", None)
    if half_kb is None:
        env.pop("NWGRAD_CACHE_HALF_KB", None)
    else:
        env["NWGRAD_CACHE_HALF_KB"] = str(half_kb)
    r = subprocess.run([sys.executable, "-c", CHILD, dtype, str(L), level], env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


DIAG = r"""
import json, os, sys
import numpy as np
import nwgrad
from nwgrad import _tuning
dtype = sys.argv[1]
cls = {"float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble}[dtype]
rng = np.random.default_rng(1)
S = np.array(list("ACGT"))
dm = np.where(np.eye(4, dtype=bool), 2.0, -4.0)
P = nwgrad.AlignParams(nwgrad.SubstMatrix(dm, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)
out = {"isa": nwgrad.simd_isa(), "cpus": os.cpu_count(), "aff": len(os.sched_getaffinity(0)),
       "env": {k: v for k, v in os.environ.items() if k.startswith("NWGRAD")}}
try:
    out["cc"] = nwgrad.compiled_with()
    out["cpu"] = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    out["levels"] = list(nwgrad.available_isa_levels())
except Exception as e:
    out["err"] = repr(e)
for lv in ("sse2", "sse4", "avx2", "avx512"):
    for dt, c in (("double", nwgrad.SeqPairBatchDouble), ("float32", nwgrad.SeqPairBatch)):
        try:
            A = ["".join(S[rng.integers(0, 4, 40)]) for _ in range(16)]
            with _tuning.override(inter_min_fill=0, band_global=0):
                b = c(A, A, P, n_threads=1, gap_model="affine", mode="global", grad_mode="hard", kernel=lv)
                out["w %s %s" % (lv, dt)] = [len(g) if hasattr(g, "__len__") else g for g in list(b._inter_plan())]
        except Exception as e:
            out["w %s %s" % (lv, dt)] = repr(e)[:60]
for name, gates in (("default", {}), ("nobytes", {"inter_group_bytes": None}), ("nogrid", {"grid_float_min_rows": None})):
    for lv in ("sse4", "sse2"):
        for L in (250, 300):
            A = ["".join(S[rng.integers(0, 4, L)]) for _ in range(16)]
            with _tuning.override(inter_min_fill=0, band_global=0, **gates):
                b = cls(A, A, P, n_threads=1, gap_model="affine", mode="global", grad_mode="hard", kernel=lv)
                out["%s %s %d" % (name, lv, L)] = list(b._inter_plan())[:2]
print(json.dumps(out))
"""


def _diag(dtype):
    env = dict(os.environ)
    env.pop("NWGRAD_FORCE_KERNEL", None)
    env["NWGRAD_CACHE_HALF_KB"] = "16384"
    r = subprocess.run([sys.executable, "-c", DIAG, dtype], env=env, capture_output=True, text=True, timeout=600)
    return (r.stdout.strip().splitlines() or ["?"])[-1] + " " + r.stderr[-600:]


def _level(name):
    try:
        nwgrad.SeqPairBatch(["A"], ["A"], nwgrad.AlignParams(nwgrad.matrices.BLOSUM62, 1.0, 1.0, 1.0, 1.0),
                            n_threads=1, kernel=name)
    except ValueError:
        return False
    return True


def _lanes(dtype, level):
    """Pairs a shared group of this build holds at `level` (2 double lanes at SSE under most
    compilers, but a build whose baseline is wider, e.g. a distro gcc defaulting to
    x86-64-v3, has more: the byte budget counts what the build really runs)."""
    cls = {"float32": nwgrad.SeqPairBatch, "double": nwgrad.SeqPairBatchDouble}[dtype]
    dm = np.where(np.eye(4, dtype=bool), 2.0, -4.0)
    P = nwgrad.AlignParams(nwgrad.SubstMatrix(dm, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)
    A = ["ACGT" * 10] * 64
    with _tuning.override(inter_min_fill=0, band_global=0):
        b = cls(A, A, P, n_threads=1, gap_model="affine", mode="global", grad_mode="hard", kernel=level)
        shared, _, groups = list(b._inter_plan())[:3]
    assert shared == 64 and groups
    return 64 // groups


@pytest.mark.parametrize("dtype", ["float32", "double"])
def test_sse_one_thread_float_budget_follows_the_cache(dtype):
    if not _level("sse4"):
        pytest.skip("needs the sse4 level")
    # 16 pairs whose group's three tables are ~5.5 MiB (L346 at 2 double / 4 float32 lanes):
    # a cap of 3.5 MiB (Piledriver's) sends them to their own fills; 16 MiB leaves the
    # level's budgets in charge (12 MiB; 8 MiB for a double pair whose own fill is Grid).
    # Same scores and gradients either way.
    w = _lanes(dtype, "sse4")
    L = int((5.5 * 2 ** 20 / (w * 3 * (8 if dtype == "double" else 4))) ** 0.5) - 1
    small = _child(dtype, L, "sse4", 3584)
    large = _child(dtype, L, "sse4", 16384)
    for mode in ("global", "local"):
        assert small[mode][0][0] == 0, (mode, small[mode][0])
        assert small[mode][1:] == large[mode][1:], mode
    if not (large["global"][0][0] == 16 or large["local"][0][0] == 16):
        raise AssertionError(_diag(dtype))
    # Well inside either: shared.
    short = _child(dtype, 100, "sse4", 3584)
    assert short["global"][0][0] == 16 and short["local"][0][0] == 16


def test_integer_budget_and_avx2_ignore_the_cache():
    if not _level("sse4"):
        pytest.skip("needs the sse4 level")
    a = _child("int32", 200, "sse4", 2048)
    b = _child("int32", 200, "sse4", 65536)
    assert a["global"][0] == b["global"][0] and a["local"][0] == b["local"][0]
    if _level("avx2"):
        a = _child("float32", 300, "avx2", 2048)
        b = _child("float32", 300, "avx2", 65536)
        assert a["global"][0] == b["global"][0] and a["local"][0] == b["local"][0]
