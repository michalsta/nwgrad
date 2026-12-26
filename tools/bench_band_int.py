# Integer classes, affine Global DNA under 1000 residues: the band off / the compiled budget / the floating
# types' budget (band_max_pct 83 x the integer share 0.6 = 50 %).  Mcell/s of the full table, (proved/tried).
import sys, time, numpy as np, nwgrad
from nwgrad import nwgrad_ext as E, _tuning as T
thr = int(sys.argv[1]) if len(sys.argv) > 1 else 1
Ls = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [300, 400, 600, 800, 990]
def pair(rng, L, mut, indel):
    a = rng.integers(0, 4, L); b = []
    for x in a:
        u = rng.random()
        if u < indel: continue
        if u < 2 * indel: b.append(int(rng.integers(0, 4)))
        b.append(int(rng.integers(0, 4)) if rng.random() < mut else int(x))
    return "".join("ACGT"[i] for i in a), "".join("ACGT"[i] for i in b)
dm = np.where(np.eye(4, dtype=bool), 2.0, -4.0)
P = nwgrad.AlignParams(nwgrad.SubstMatrix(dm, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)
for L in Ls:
    for mut, indel in ((0.05, 0.01), (0.10, 0.02), (0.10, 0.03), (0.15, 0.04), (0.20, 0.06)):
        rng = np.random.default_rng(L * 1000 + int(mut * 100))
        ps = [pair(rng, L, mut, indel) for _ in range(max(4 * thr, 30000000 * thr // (L * L)))]
        A = [x for x, _ in ps]; B = [y for _, y in ps]; cells = sum(len(x) * len(y) for x, y in ps)
        for k, cls in (("i16", nwgrad.SeqPairBatchInt16), ("i32", nwgrad.SeqPairBatchInt32)):
            row = []
            for what in ("score", "path", "hard"):
                res = []
                for arm in ("off", "def", "p83"):
                    T.set_gate("band_global", 0 if arm == "off" else 1); T.set_gate("band_max_pct", 83 if arm == "p83" else 50)
                    try:
                        b = cls(A, B, P, n_threads=thr, gap_model="affine", mode="global", grad_mode="hard" if what == "hard" else "none"); b.fill = "striped"
                    except Exception as e:
                        res.append("refused"); continue
                    best = 1e9; E._band_stats(True, True)
                    for _ in range(5):
                        b.set_params(P); t = time.perf_counter(); b.score_and_grad(keep_paths=(what == "path")); best = min(best, time.perf_counter() - t)
                    st = E._band_stats()
                    res.append(f"{cells / best / 1e6:.0f}({st[1]}/{st[0]})" if arm != "off" else f"{cells / best / 1e6:.0f}")
                row.append(f"{what} " + " ".join(res))
            print(f"L{L} mut {mut} indel {indel} {k}: " + " | ".join(row), flush=True)
