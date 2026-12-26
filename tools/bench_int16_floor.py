# int16 Global paths at 513-999 rows: `auto` (hirschberg_pmax below the AVX2 Grid floor of 1000) against explicit
# grid / pointers, band off and on.  Mcell/s; whether the cigars equal auto's.
import sys, time, numpy as np, nwgrad
from nwgrad import nwgrad_ext as E, _tuning as T, matrices as MT
thr = int(sys.argv[1]) if len(sys.argv) > 1 else 1
rng = np.random.default_rng(3)
def mutate(a, alpha, mut, indel):
    b = []
    for x in a:
        u = rng.random()
        if u < indel: continue
        if u < 2 * indel: b.append(alpha[rng.integers(0, len(alpha))])
        b.append(alpha[rng.integers(0, len(alpha))] if rng.random() < mut else x)
    return "".join(b)
dm = np.where(np.eye(4, dtype=bool), 2.0, -4.0)
PD = nwgrad.AlignParams(nwgrad.SubstMatrix(dm, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)
PP = nwgrad.AlignParams(MT.BLOSUM62, 10.0, 1.0, 10.0, 1.0)
AA = "ARNDCQEGHILKMFPSTWYV"
for name, alpha, P, Ls in (("dna", "ACGT", PD, (550, 700, 850, 990)), ("protein", AA, PP, (550, 700))):
    for L in Ls:
        for mut, indel in ((0.1, 0.02), (0.3, 0.03)):
            n = max(4 * thr, 20000000 * thr // (L * L))
            A = ["".join(alpha[i] for i in rng.integers(0, len(alpha), L)) for _ in range(n)]
            B = [mutate(a, alpha, mut, indel) for a in A]; cells = sum(len(x) * len(y) for x, y in zip(A, B))
            row = []; ref = None
            for band in (0, 1):
                for tb in ("auto", "grid", "pointers"):
                    T.set_gate("band_global", band)
                    try:
                        b = nwgrad.SeqPairBatchInt16(A, B, P, n_threads=thr, gap_model="affine", mode="global", grad_mode="none", traceback=tb); b.fill = "striped"
                        best = 1e9
                        for _ in range(7):
                            b.set_params(P); t = time.perf_counter(); b.score_and_grad(keep_paths=True); best = min(best, time.perf_counter() - t)
                        cg = b.cigars()
                    except Exception as e:
                        row.append(f"{tb}/b{band} refused"); continue
                    if ref is None: ref = cg
                    same = sum(x == y for x, y in zip(cg, ref))
                    row.append(f"{tb}/b{band} {cells / best / 1e6:.0f} (same {same}/{n})")
            print(f"{name} L{L} mut {mut} indel {indel}: " + "  ".join(row), flush=True)
