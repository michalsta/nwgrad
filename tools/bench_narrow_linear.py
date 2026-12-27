# linear / affine score-only of the integer classes, own fills, by length: Mcell/s
import sys, time, numpy as np, nwgrad
from nwgrad import matrices as MT
thr = int(sys.argv[1]); rng = np.random.default_rng(5)
AA = "ARNDCQEGHILKMFPSTWYV"
def mutate(s, alpha, sub, indel):
    out = []
    for c in s:
        r = rng.random()
        if r < indel / 2: continue
        if r < indel: out.append(alpha[rng.integers(len(alpha))])
        out.append(alpha[rng.integers(len(alpha))] if rng.random() < sub else c)
    return "".join(out)
dm = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
PD = nwgrad.AlignParams(nwgrad.SubstMatrix(dm, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)
PP = nwgrad.AlignParams(MT.BLOSUM62, 11.0, 1.0, 11.0, 1.0)
CLS = (("i16", nwgrad.SeqPairBatchInt16), ("i32", nwgrad.SeqPairBatchInt32), ("i64", nwgrad.SeqPairBatchInt64))
for kind, alpha, P, Ls in (("dna", "ACGT", PD, (60, 100, 150, 250, 400, 600, 1000, 2000)), ("prot", AA, PP, (60, 100, 150, 200, 300, 450, 700, 1000))):
    for L in Ls:
        n = max(16 * max(thr, 1), 20000000 // (L * L) // 6)
        A = ["".join(alpha[i] for i in rng.integers(0, len(alpha), L)) for _ in range(n)]
        B = [mutate(a, alpha, 0.25, 0.06) for a in A]; cells = sum(len(a) * len(b) for a, b in zip(A, B))
        for gm in ("linear", "affine"):
            for mode in ("local", "global"):
                row = []
                for cn, cls in CLS:
                    try:
                        b = cls(A, B, P, n_threads=thr, gap_model=gm, mode=mode, grad_mode="none"); b.fill = "striped"; best = 1e9
                        for _ in range(7):
                            b.set_params(P); t = time.perf_counter(); b.score_and_grad(); best = min(best, time.perf_counter() - t)
                        row.append(f"{cells / best / 1e6:.0f}")
                    except Exception as e:
                        row.append("ERR")
                print(f"{kind}{L} {gm} {mode}: " + " ".join(row), flush=True)
