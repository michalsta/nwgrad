#!/usr/bin/env python3
"""Small-alphabet (DNA) score-only: shared (inter-pair) kernel vs own fill, pair-sized problems.
Arms in one process, interleaved: inter (inter_score_small_cells=None), own (=0), default.
  gate_sweep_dna.py --out f.jsonl --threads 1 6 --types int16 int32 [--lens ...] [--shapes sq s22 mix]
  A shape s<m> is m x L (a mutated copy of A somewhere in B): --shapes s22 s48 s100 --lens 1000 5000
"""
import argparse, json, os, sys, time
import numpy as np
import nwgrad, nwgrad._tuning as T

CLS = {"float32": "SeqPairBatch", "double": "SeqPairBatchDouble", "int16": "SeqPairBatchInt16",
       "int32": "SeqPairBatchInt32", "int64": "SeqPairBatchInt64"}
PROBS = {  # name: (match, mismatch, go, ge) by (gap, mode); fleet = the fleetbench problems
    "fleet": {("affine", "global"): (2, -4, 4, 2), ("affine", "local"): (2, -4, 4, 2),
              ("linear", "global"): (0, -1, 0, 1), ("linear", "local"): (1, -1, 0, 1),
              ("affine", "glocal"): (2, -4, 4, 2), ("linear", "glocal"): (1, -1, 0, 1)},
    "alt":   {("affine", "global"): (2, -3, 5, 2), ("affine", "local"): (2, -3, 5, 2),
              ("linear", "global"): (2, -3, 0, 2), ("linear", "local"): (2, -3, 0, 2)},
    # small steps: int16's quarter rule holds to m + n ~2600, so its caps can be swept past L650
    "small": {("affine", "global"): (1, -1, 2, 1), ("affine", "local"): (1, -1, 2, 1),
              ("linear", "global"): (1, -1, 0, 2), ("linear", "local"): (1, -1, 0, 2)},
    # alt x 300: past int16 at every length, so an int32 batch runs its own lanes (int32 groups)
    "big":   {("affine", "global"): (600, -900, 1500, 600), ("affine", "local"): (600, -900, 1500, 600),
              ("linear", "global"): (600, -900, 0, 600), ("linear", "local"): (600, -900, 0, 600)},
    # alt x 0.37: not integral, so a float batch runs its floating kernels (no integer route)
    "frac":  {("affine", "global"): (0.74, -1.11, 1.85, 0.74), ("affine", "local"): (0.74, -1.11, 1.85, 0.74),
              ("linear", "global"): (0.74, -1.11, 0, 0.74), ("linear", "local"): (0.74, -1.11, 0, 0.74),
              ("affine", "glocal"): (0.74, -1.11, 1.85, 0.74), ("linear", "glocal"): (0.74, -1.11, 0, 0.74)},
}
def params(pr, gap, mode):
    ma, mi, go, ge = PROBS[pr][(gap, mode)]
    m = np.where(np.eye(4, dtype=bool), float(ma), float(mi))
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), go, ge, go, ge)

def mutate(rng, a, sub=0.10, indel=0.03):
    out = []
    for c in a:
        r = rng.random()
        if r < indel: continue
        if r < 2 * indel: out.extend("ACGT"[i] for i in rng.integers(0, 4, rng.integers(1, 6)))
        out.append("ACGT"[rng.integers(0, 4)] if rng.random() < sub else c)
    return "".join(out) or "A"

def fixture(shape, L, n, seed, related=True):
    rng = np.random.default_rng(seed)
    S = np.array(list("ACGT"))
    A, B = [], []
    def rnd(k): return "".join(S[rng.integers(0, 4, k)])
    for i in range(n):
        if shape == "sq":                       # ~L x L, +-10 %, B a mutated copy
            a = rnd(int(L * rng.uniform(0.9, 1.1)))
            b = mutate(rng, a) if related else rnd(len(a))
        elif shape == "sqx":                    # exactly L x L
            a = rnd(L); b = "".join(np.where(rng.random(L) < 0.1, S[rng.integers(0, 4, L)], np.array(list(a))))
        elif shape[0] == "s" and shape[1:].isdigit():   # m x L, a mutated copy of A somewhere in B
            mm = int(shape[1:]); a = rnd(mm); o = int(rng.integers(0, L - mm + 1)); b = rnd(o) + mutate(rng, a, 0.2, 0.0) + rnd(L - mm - o)
        elif shape == "wide":                   # random lengths L/2 .. 2L
            a = rnd(int(L * rng.uniform(0.5, 2.0))); b = mutate(rng, a)
        elif shape == "mix":                    # half miRNA 22 x 50, half ~L of random length (0.6-1.67 L)
            if i % 2: a = rnd(22); o = int(rng.integers(0, 29)); b = rnd(o) + mutate(rng, a, 0.2, 0.0) + rnd(28 - o)
            else: a = rnd(int(L * rng.uniform(0.6, 1.67))); b = mutate(rng, a)
        A.append(a); B.append(b)
    return A, B

def best(fn, reps, min_t):
    b = 1e99; t0 = time.perf_counter(); k = 0
    while k < 2 or (k < reps and time.perf_counter() - t0 < min_t):
        t = time.perf_counter(); fn(); b = min(b, time.perf_counter() - t); k += 1
    return b

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, nargs="+", default=[1])
    ap.add_argument("--types", nargs="+", default=list(CLS)); ap.add_argument("--lens", type=int, nargs="+",
                    default=[60, 80, 100, 130, 160, 200, 250, 300, 400, 500, 700, 1000, 2000])
    ap.add_argument("--shapes", nargs="+", default=["sq", "s22"]); ap.add_argument("--probs", nargs="+", default=["fleet", "alt"])
    ap.add_argument("--modes", nargs="+", default=["global", "local"]); ap.add_argument("--gaps", nargs="+", default=["affine", "linear"])
    ap.add_argument("--cells", type=float, default=2e7); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--caps", nargs="*", default=[], help="extra arms: inter_score_small_cells=<cells>")
    ap.add_argument("--kernel", default=None); ap.add_argument("--unrelated", action="store_true")
    a = ap.parse_args()
    arms = {"inter": None, "own": 0, "default": "default"}
    for c in a.caps: arms[f"cap{c}"] = int(c)
    fo = open(a.out, "a", buffering=1)
    for thr in a.threads:
      for shape in a.shapes:
        for L in a.lens:
            n = int(a.cells * max(1, thr) ** 0.7 / (L * (int(shape[1:]) if shape[1:].isdigit() else L)))
            n = (max(256 if L < 1000 else 64, min(n, 60000)) + 63) // 64 * 64
            A, B = fixture(shape, L, n, 1234 + L, not a.unrelated)
            cells = sum(len(x) * len(y) for x, y in zip(A, B))
            for pr in a.probs:
              for gap in a.gaps:
                for mode in a.modes:
                    P = params(pr, gap, mode)
                    for t in a.types:
                        kw = dict(n_threads=thr, gap_model=gap, mode=mode, grad_mode="none")
                        if a.kernel: kw["kernel"] = a.kernel
                        try:
                            b = getattr(nwgrad, CLS[t])(A, B, P, **kw)
                        except Exception as e:
                            continue
                        res = {}; sc = {}
                        def run(): b.set_params(P); b.score_and_grad()
                        try:
                            for rnd in range(2):
                                for arm, v in arms.items():
                                    T.set_gate("inter_score_small_cells", v)
                                    run()                         # regroup, warm
                                    res[arm] = min(res.get(arm, 1e99), best(run, a.reps, 0.25))
                                    if rnd == 0: sc[arm] = np.asarray(b.scores()).copy()
                        except Exception as e:
                            T.reset_gates(); continue
                        T.reset_gates()
                        ok = all(np.array_equal(sc["inter"], s) for s in sc.values())
                        rec = dict(host=os.uname().nodename, isa=a.kernel or nwgrad.simd_isa(), thr=thr, shape=shape, L=L, n=n, prob=pr,
                                   gap=gap, mode=mode, type=t, cells=cells, same=bool(ok), unrel=a.unrelated,
                                   **{k: cells / v / 1e6 for k, v in res.items()})
                        fo.write(json.dumps(rec) + "\n")
if __name__ == "__main__":
    main()
