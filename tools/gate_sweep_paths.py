#!/usr/bin/env python3
"""Path / hard output on short pairs: arms = traceback x shared-fill budget, one process, interleaved.
  gate_sweep_paths.py --out f.jsonl --threads 1 6 --types int16 int32 --fix protein dna --outs path hard"""
import argparse, json, os, sys, time
import numpy as np
import nwgrad, nwgrad._tuning as T
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_sweep_dna import CLS, mutate, best
def fixture(kind, L, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "protein":
        from nwgrad import matrices
        al = list(matrices.BLOSUM62.alphabet.symbols if hasattr(matrices.BLOSUM62.alphabet, "symbols") else matrices.BLOSUM62.alphabet)[:20]
    else: al = list("ACGT")
    S = np.array(al); A = []; B = []
    for _ in range(n):
        a = S[rng.integers(0, len(al), int(L * rng.uniform(0.9, 1.1)))]
        b = []
        for c in a:
            r = rng.random()
            if r < 0.03: continue
            if r < 0.06: b.extend(S[rng.integers(0, len(al), rng.integers(1, 6))])
            b.append(S[rng.integers(0, len(al))] if rng.random() < 0.2 else c)
        A.append("".join(a)); B.append("".join(b) or al[0])
    return A, B
def params(kind, gap):
    if kind == "protein":
        from nwgrad import matrices
        return nwgrad.AlignParams(matrices.BLOSUM62, *((11, 1, 11, 1) if gap == "affine" else (0, 4, 0, 4)))
    m = np.where(np.eye(4, dtype=bool), 2.0, -4.0)
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), *((4, 2, 4, 2) if gap == "affine" else (0, 2, 0, 2)))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, nargs="+", default=[1])
    ap.add_argument("--types", nargs="+", default=["int16", "int32"]); ap.add_argument("--fix", nargs="+", default=["protein", "dna"])
    ap.add_argument("--lens", type=int, nargs="+", default=[40, 60, 80, 100, 130, 160, 200, 250, 300, 400])
    ap.add_argument("--outs", nargs="+", default=["path", "hard"]); ap.add_argument("--modes", nargs="+", default=["global", "local"])
    ap.add_argument("--gaps", nargs="+", default=["affine", "linear"]); ap.add_argument("--kernel", default=None)
    ap.add_argument("--tbs", nargs="+", default=["auto", "scores", "pointers"]); ap.add_argument("--cells", type=float, default=1.5e7)
    ap.add_argument("--budgets", nargs="+", default=["default", "None", "0"])
    a = ap.parse_args()
    fo = open(a.out, "a", buffering=1)
    for thr in a.threads:
      for kind in a.fix:
        for L in a.lens:
            n = (max(256, min(int(a.cells * thr ** 0.7 / L / L), 40000)) + 63) // 64 * 64
            A, B = fixture(kind, L, n, 77 + L); cells = sum(len(x) * len(y) for x, y in zip(A, B))
            for gap in a.gaps:
                P = params(kind, gap)
                for mode in a.modes:
                  for out in a.outs:
                    for t in a.types:
                        arms = {}
                        for tb in a.tbs:
                            for bud in a.budgets:
                                kw = dict(n_threads=thr, gap_model=gap, mode=mode, grad_mode="hard" if out == "hard" else "none")
                                if tb != "auto": kw["traceback"] = tb
                                if a.kernel: kw["kernel"] = a.kernel
                                try: arms[f"{tb}|{bud}"] = (getattr(nwgrad, CLS[t])(A, B, P, **kw), bud)
                                except Exception: pass
                        if not arms: continue
                        res = {}; sc = {}
                        for rnd in range(2):
                            for name, (b, bud) in arms.items():
                                T.reset_gates()
                                if bud != "default": T.set_gate("inter_group_bytes", None if bud == "None" else int(bud))
                                def run():
                                    b.set_params(P); b.score_and_grad(keep_paths=(out == "path"))
                                    if out == "hard": b.compute_grad()
                                try:
                                    run(); res[name] = min(res.get(name, 1e99), best(run, 4, 0.2))
                                    if rnd == 0: sc[name] = np.asarray(b.scores()).copy()
                                except Exception as e: res.pop(name, None)
                        T.reset_gates()
                        ref = next(iter(sc.values()))
                        fo.write(json.dumps(dict(host=os.uname().nodename, isa=a.kernel or nwgrad.simd_isa(), thr=thr, fix=kind, L=L, n=n, gap=gap, mode=mode,
                                 out=out, type=t, same=bool(all(np.array_equal(ref, s) for s in sc.values())),
                                 **{k: cells / v / 1e6 for k, v in res.items()})) + "\n")
if __name__ == "__main__": main()
