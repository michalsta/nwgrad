#!/usr/bin/env python3
"""The narrowed Scores walk (AGENTS.md): builds / settings A/B, alternating fresh processes.
int32 / int64 path cells (grad_mode hard, keep_paths=--kp), protein BLOSUM62 affine 11/1 and
linear 0/1, Global / Local, fill striped, 1 thread; random +-10 % lengths, 30 % substituted,
4 % deleted.  Median over rounds of each process's best-of-reps ns/cell; the score sum and
compute_grad()'s md5 must agree across arms (else "*** RESULTS DIFFER").  An arm is a python
or a wrapper that sets an environment (NWGRAD_NARROW_SCORES=0) and execs one.

  python tools/bench_narrow_scores.py --py main=PY branch=PY off=WRAPPER [--rounds 7]
         [--lens 60 100 200 400 1000] [--gms affine linear] [--kp 1|0]
"""
import argparse, json, statistics, subprocess, sys

CHILD = r'''
import json, sys, time, warnings
warnings.simplefilter("ignore")
import numpy as np, nwgrad
from nwgrad.matrices import BLOSUM62
prec, mode, gm, L, gcells, reps, kp = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), sys.argv[7] == "1"
AA = list("ARNDCQEGHILKMFPSTWYV")
rng = np.random.default_rng(L * 7 + 1)
npairs = max(8, int(gcells * 1e9 / (L * L)))
A, B = [], []
for _ in range(npairs):
    a = rng.choice(AA, int(rng.integers(int(0.9 * L), int(1.1 * L) + 1)))
    b = np.where(rng.random(len(a)) < 0.3, rng.choice(AA, len(a)), a)
    keep = rng.random(len(b)) > 0.04
    b = b[keep]
    A.append("".join(a)); B.append("".join(b))
cells = float(sum((len(a) + 1) * (len(b) + 1) for a, b in zip(A, B)))
cls = {"int32": nwgrad.SeqPairBatchInt32, "int64": nwgrad.SeqPairBatchInt64, "int16": nwgrad.SeqPairBatchInt16}[prec]
p = nwgrad.AlignParams(BLOSUM62, 11.0, 1.0, 11.0, 1.0) if gm == "affine" else nwgrad.AlignParams(BLOSUM62, 0.0, 1.0, 0.0, 1.0)
b = cls(A, B, p, n_threads=1, gap_model=gm, mode=mode, grad_mode="hard")
b.fill = "striped"
s = b.score_and_grad(keep_paths=kp)
best = 1e30
for _ in range(reps):
    t = time.perf_counter(); s = b.score_and_grad(keep_paths=kp); dt = time.perf_counter() - t
    best = min(best, dt)
g = b.compute_grad().to_dict()
import hashlib
h = hashlib.md5(json.dumps({k: np.asarray(v).tolist() for k, v in g.items()}, sort_keys=True).encode()).hexdigest()
print(json.dumps({"ns": best / cells * 1e9, "sum": float(s), "g": h, "isa": nwgrad.simd_isa()}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", nargs="+", required=True)
    ap.add_argument("--lens", type=int, nargs="+", default=[60, 100, 200, 400, 1000])
    ap.add_argument("--precs", nargs="+", default=["int32", "int64"])
    ap.add_argument("--modes", nargs="+", default=["global", "local"])
    ap.add_argument("--gms", nargs="+", default=["affine", "linear"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gcells", type=float, default=0.04)
    ap.add_argument("--kp", default="1")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    arms = [x.split("=", 1) for x in a.py]
    out = []
    for gm in a.gms:
        for prec in a.precs:
            for mode in a.modes:
                for L in a.lens:
                    res = {n: [] for n, _ in arms}; chk = {}
                    for r in range(a.rounds):
                        for name, py in (arms if r % 2 == 0 else arms[::-1]):
                            o = subprocess.run([py, "-I", "-c", CHILD, prec, mode, gm, str(L), str(a.gcells),
                                                str(a.reps), a.kp], capture_output=True, text=True, cwd="/tmp")
                            if o.returncode:
                                print(o.stderr, file=sys.stderr); sys.exit(1)
                            d = json.loads(o.stdout.strip().splitlines()[-1])
                            res[name].append(d["ns"]); chk[name] = (d["sum"], d["g"])
                    same = len(set(chk.values())) == 1
                    base = statistics.median(res[arms[0][0]])
                    cells = "  ".join(f"{n} {statistics.median(v):.3f}" + ("" if n == arms[0][0] else f" ({statistics.median(v)/base:.3f})")
                                      for n, v in res.items())
                    print(f"{gm:6s} {prec} {mode:6s} L{L:<5d} {cells}  {'' if same else '*** RESULTS DIFFER'}  [{d['isa']}]", flush=True)
                    out.append(dict(gm=gm, prec=prec, mode=mode, L=L, res=res, same=same))
    if a.json:
        json.dump(out, open(a.json, "w"))


if __name__ == "__main__":
    main()
