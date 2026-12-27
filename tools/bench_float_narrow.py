# Float narrowing benchmark: Mcell/s per cell (best of reps).  argv: threads, kind (int | frac | icls)
#   int : floating classes, integral parameters (what narrowing serves)
#   frac: floating classes, the same parameters + 0.5 on the gaps' scale (narrowing declines: a control)
#   icls: the integer classes, integral parameters (their code must not move)
import sys, time, numpy as np, nwgrad
from nwgrad import matrices as MT
thr = int(sys.argv[1]); kind = sys.argv[2]; only = sys.argv[3] if len(sys.argv) > 3 else ""
rng = np.random.default_rng(5)
AA = "ARNDCQEGHILKMFPSTWYV"
def mutate(a, alpha, mut, indel):
    b = []
    for x in a:
        u = rng.random()
        if u < indel: continue
        if u < 2 * indel: b.append(alpha[rng.integers(0, len(alpha))])
        b.append(alpha[rng.integers(0, len(alpha))] if rng.random() < mut else x)
    return "".join(b) or alpha[0]
def pairs(alpha, la, lb, n, mut=0.25):
    A = ["".join(alpha[i] for i in rng.integers(0, len(alpha), la)) for _ in range(n)]
    if lb == la: B = [mutate(a, alpha, mut, 0.03) for a in A]
    else:
        B = []
        for a in A:
            core = mutate(a, alpha, mut, 0.03)[:lb]; pad = lb - len(core); k = int(rng.integers(0, pad + 1)) if pad > 0 else 0
            B.append("".join(alpha[i] for i in rng.integers(0, len(alpha), k)) + core + "".join(alpha[i] for i in rng.integers(0, len(alpha), max(0, pad - k))))
    return A, B
f = 0.0 if kind != "frac" else 0.5
dm = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
PD = nwgrad.AlignParams(nwgrad.SubstMatrix(dm, alphabet="ACGT"), 4.0 + f, 2.0, 4.0 + f, 2.0)
PP = nwgrad.AlignParams(MT.BLOSUM62, 11.0 + f, 1.0, 11.0 + f, 1.0)
FIX = [("mirna22x50", "ACGT", 22, 50, 20000, PD), ("dna100", "ACGT", 100, 100, 3000, PD), ("dna300", "ACGT", 300, 300, 600, PD),
       ("prot100", AA, 100, 100, 3000, PP), ("prot300", AA, 300, 300, 600, PP), ("dna1000", "ACGT", 1000, 1000, 60, PD), ("prot1000", AA, 1000, 1000, 60, PP)]
import os
if os.environ.get("FNB_L"):   # e.g. FNB_L="prot:60,prot:140,dna:200": square fixtures of these lengths instead
    FIX = [(f"{a}{L}", AA if a == "prot" else "ACGT", int(L), int(L), max(40, 30000000 // (int(L) ** 2) // 10), PP if a == "prot" else PD)
           for a, L in (x.split(":") for x in os.environ["FNB_L"].split(","))]
CLS = {"int": (("f32", nwgrad.SeqPairBatch), ("f64", nwgrad.SeqPairBatchDouble)), "frac": (("f32", nwgrad.SeqPairBatch), ("f64", nwgrad.SeqPairBatchDouble)),
       "icls": (("i16", nwgrad.SeqPairBatchInt16), ("i32", nwgrad.SeqPairBatchInt32))}[kind]
for name, alpha, la, lb, n, P in FIX:
    if only and only not in name: continue
    n = max(n * thr // 2 if thr > 1 else n, 8); A, B = pairs(alpha, la, lb, n); cells = sum(len(a) * len(b) for a, b in zip(A, B))
    for gm in ("affine", "linear"):
        for mode in ("local", "global"):
            for cn, cls in CLS:
                row = []
                for what in ("score", "path", "hard"):
                    try:
                        b = cls(A, B, P, n_threads=thr, gap_model=gm, mode=mode, grad_mode="hard" if what == "hard" else "none"); best = 1e9
                        for _ in range(7):
                            b.set_params(P); t = time.perf_counter(); b.score_and_grad(keep_paths=(what == "path")); best = min(best, time.perf_counter() - t)
                        row.append(f"{cells / best / 1e6:.0f}")
                    except Exception as e:
                        row.append("ERR")
                print(f"{name} {gm} {mode} {cn}: " + " ".join(row), flush=True)
