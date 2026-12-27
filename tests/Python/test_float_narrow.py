"""Float narrowing: a float32 / double batch whose parameters are all integers runs integer
aligners (own fills: Aligner::narrow_viterbi_) and int16 inter-pair groups (BatchEngine).

The contract is bit-identity with the floating fills: scores (the sign of a zero included),
paths, guides, hard gradients, weighted sums, banded steps -- under every traceback, fill and
thread count, across set_params() between integral and non-integral parameters.  The switch
(NWGRAD_FLOAT_INT, shared with the float route) is read once a process, so each setting runs
in its own and the two are compared by a hash of everything a call returned.  (The suite
itself runs with it off: conftest.py.)
"""
import os
import subprocess
import sys

import pytest

import nwgrad

SIMD = nwgrad.get_isa_level() != "scalar_fallback"

_CODE = r"""
import sys, zlib, numpy as np, nwgrad
from nwgrad import nwgrad_ext as E, _tuning as T
N = int(sys.argv[1]); rng = np.random.default_rng(int(sys.argv[2]))
T.set_gate("inter_min_fill", 0)
E._float_narrow_stats(True, True)
out = []; zeros = 0
def params(na, alpha):
    scale = int(rng.choice([1, 1, 1, 2, 3, 20, 200, 5000]))
    eye = np.eye(na, dtype=bool); st = rng.integers(0, 5)
    if st == 0: M = np.where(eye, scale * int(rng.integers(0, 6)), -scale * int(rng.integers(0, 5)))
    elif st == 1:
        r = rng.integers(-4 * scale, 3 * scale + 1, (na, na)); M = np.where(eye, rng.integers(scale, 11 * scale + 1, (na, na)), np.minimum(r, r.T))
    elif st == 2: M = rng.integers(-3 * scale, 4 * scale + 1, (na, na))
    elif st == 3: M = np.zeros((na, na))
    else: M = np.where(eye, 1, -1) * scale
    M = M.astype(float)
    go = [float(rng.integers(0, 6 * scale + 1)) for _ in range(2)]; ge = [float(rng.integers(1, 3 * scale + 1)) for _ in range(2)]
    if rng.random() < 0.6: go[1] = go[0]; ge[1] = ge[0]
    kind = rng.integers(0, 14)
    if kind == 0: M[int(rng.integers(0, na)), int(rng.integers(0, na))] += 0.5
    elif kind == 1: ge[0] += 0.25
    elif kind == 2: go[0] = -go[0]
    elif kind == 3: ge = [0.0, 0.0]
    elif kind == 4: M[M == 0] = -0.0
    elif kind == 5: go = [0.0, 0.0]
    return nwgrad.AlignParams(nwgrad.SubstMatrix(M, alphabet=alpha), go[0], ge[0], go[1], ge[1])
for it in range(N):
    na = int(rng.choice([4, 4, 20, 7, 2])); alpha = "ACGTDEFHIKLMNPQRSVWY"[:na]
    P = params(na, alpha); P2 = params(na, alpha)
    npairs = int(rng.choice([3, 17, 40, 70])); base = int(rng.choice([8, 22, 50, 100, 180, 320])); A = []; B = []
    for _ in range(npairs):
        m = max(1, int(base * rng.uniform(0.7, 1.3))) if rng.random() < 0.85 else int(rng.integers(1, 700))
        n = max(1, int(m * rng.choice([1.0, 1.0, 0.5, 2.0, 1.1])))
        a = rng.integers(0, na, m)
        if rng.random() < 0.7:
            b = np.resize(a, n).copy(); f = rng.random(n) < rng.choice([0.0, 0.05, 0.2, 0.5]); b[f] = rng.integers(0, na, int(f.sum()))
        else: b = rng.integers(0, na, n)
        A.append("".join(alpha[i] for i in a)); B.append("".join(alpha[i] for i in b))
    gm = ("affine", "linear")[it % 2]; mode = ("global", "local", "glocal")[(it // 2) % 3]
    thr = int(rng.choice([1, 1, 3])); fill = str(rng.choice(["interpair", "interpair", "striped"]))
    tb = str(rng.choice(["auto", "auto", "pointers", "grid", "hirschberg", "hirschberg_pmax", "scores"]))
    hb = int(rng.choice([512, 512, 64, 16]))
    for cls in (nwgrad.SeqPairBatch, nwgrad.SeqPairBatchDouble):
        for gmode in ("none", "hard"):
            try:
                bt = cls(A, B, P, n_threads=thr, gap_model=gm, mode=mode, grad_mode=gmode, traceback=tb)
                bt.fill = fill; bt.hb_cutoff = hb
                for step, Pk in enumerate((P, P2, P)):
                    if step: bt.set_params(Pk)
                    keep = bool((it + step) % 2) or gmode == "hard"
                    bt.score_and_grad(keep_paths=keep)
                    s = np.array(bt.scores(), dtype=np.float64); zeros += int((s == 0).sum())
                    out.append(s.tobytes())
                    if keep:
                        out.append("|".join(bt.cigars()).encode())
                        out.append("|".join("/".join(bt[i].aligned()) for i in range(0, npairs, 5)).encode())
                    if gmode == "hard":
                        mats, gaps = bt.grads(); out += [np.array(mats).tobytes(), np.array(gaps).tobytes()]
                        g = bt.weighted_grad(np.linspace(0.5, 1.5, npairs)); out += [np.array(g.matrix.to_matrix()).tobytes(), np.array([g.gap_open_a, g.gap_extend_a, g.gap_open_b, g.gap_extend_b]).tobytes()]
                        out.append(np.concatenate([np.array(bt[i].guide_j, dtype=np.int64) for i in range(0, npairs, 3)]).tobytes())
                        if step == 1 and tb in ("auto", "pointers"):
                            bt.banded_grad(4); out.append(np.array(bt.scores(), dtype=np.float64).tobytes())
            except Exception as e:
                out.append((type(e).__name__ + str(e)[:60]).encode())
print(zlib.crc32(b"".join(out)), len(out), zeros, sum(1 for o in out if o[:5] in (b"Value", b"TypeE", b"Attri", b"Runti")), *E._float_narrow_stats())
"""


def _run(env, n, seed):
    e = dict(os.environ); e.update(env)
    out = subprocess.run([sys.executable, "-c", _CODE, str(n), str(seed)], env=e, capture_output=True, text=True, check=True)
    return out.stdout.split()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_batches_are_the_floating_fills_bit_for_bit(seed):
    off = _run({"NWGRAD_FLOAT_INT": "0"}, 24, seed)
    on = _run({"NWGRAD_FLOAT_INT": "1", "NWGRAD_FLOAT_NARROW": "1"}, 24, seed)
    assert off[:4] == on[:4]
    assert int(off[2]) > 0                       # zero scores were among them
    assert off[4:] == ["0", "0"]                 # off: nothing narrowed
    if SIMD:
        assert int(on[4]) > 0 and int(on[5]) > 0     # on: own fills and group lanes ran narrowed


def test_the_narrowing_switch_alone():
    # NWGRAD_FLOAT_NARROW=0 leaves the float route on and turns only this off.
    on = _run({"NWGRAD_FLOAT_INT": "1", "NWGRAD_FLOAT_NARROW": "0"}, 8, 5)
    off = _run({"NWGRAD_FLOAT_INT": "0"}, 8, 5)
    assert off[:4] == on[:4] and on[4:] == ["0", "0"]


# Global score-only, DNA: a float batch asks the band before forming int16 groups.  Close pairs
# (the band covers a small share of the table) run their own fills, divergent ones the groups;
# the scores are the unnarrowed ones either way.
_BAND_CODE = r"""
import sys, zlib, numpy as np, nwgrad
rng = np.random.default_rng(11)
def mk(L, n, sub, indel):
    A = ["".join("ACGT"[i] for i in rng.integers(0, 4, L)) for _ in range(n)]; B = []
    for a in A:
        o = []
        for c in a:
            r = rng.random()
            if r < indel / 2: continue
            if r < indel: o.append("ACGT"[rng.integers(4)])
            o.append("ACGT"[rng.integers(4)] if rng.random() < sub else c)
        B.append("".join(o))
    return A, B
P = nwgrad.AlignParams(nwgrad.SubstMatrix(np.where(np.eye(4, dtype=bool), 2.0, -3.0), alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)
out = []
for sub, indel in ((0.004, 0.0), (0.30, 0.06)):     # (close enough for AVX-512's tighter share too)
    A, B = mk(600, 64, sub, indel)
    for cls in (nwgrad.SeqPairBatch, nwgrad.SeqPairBatchDouble):
        for gm in ("affine", "linear"):
            b = cls(A, B, P, n_threads=1, gap_model=gm, mode="global", grad_mode="none")
            b.score_and_grad()
            pl = b._inter_plan(score_only=True)
            out.append("%d:%d:%d" % (pl[0], pl[1], zlib.crc32(np.asarray(b.scores()).tobytes())))
print(" ".join(out))
"""


def test_global_score_pairs_ask_the_band_first():
    def run(env):
        e = dict(os.environ); e.update(env)
        r = subprocess.run([sys.executable, "-c", _BAND_CODE], env=e, capture_output=True, text=True, check=True)
        return [tuple(int(x) for x in t.split(":")) for t in r.stdout.split()]
    off = run({"NWGRAD_FLOAT_INT": "0"})
    on = run({"NWGRAD_FLOAT_INT": "1", "NWGRAD_FLOAT_NARROW": "1"})
    assert [t[2] for t in off] == [t[2] for t in on]          # the same scores, bit for bit
    if SIMD and nwgrad.get_isa_level() in ("avx2", "avx512", "sse4", "sse2"):
        close, far = on[:4], on[4:]
        assert all(t[1] == 64 for t in close)                 # close pairs: their own fills (the band)
        if nwgrad.get_isa_level() in ("avx2", "avx512"):      # (SSE's int16 score caps end below L400)
            assert all(t[0] == 64 for t in far)               # divergent pairs: the int16 groups
