# Global score-only of float batches by divergence and length: Mcell/s, plan [shared, own]
import sys, time, numpy as np, nwgrad
thr = int(sys.argv[1]); rng = np.random.default_rng(7)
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
dm = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
P = nwgrad.AlignParams(nwgrad.SubstMatrix(dm, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)
for sub, indel, name in ((0.02, 0.01, "d2"), (0.05, 0.02, "d5"), (0.10, 0.06, "d10"), (0.25, 0.06, "d25"), (0.75, 0.0, "unrel")):
    for L in (200, 320, 400, 520, 600, 640, 900, 1500):
        A, B = mk(L, 64 * max(1, thr), sub, indel); cells = sum(len(a) * len(b) for a, b in zip(A, B))
        for gm in ("affine", "linear"):
            row = []
            for cn, cls in (("f32", nwgrad.SeqPairBatch), ("f64", nwgrad.SeqPairBatchDouble)):
                b = cls(A, B, P, n_threads=thr, gap_model=gm, mode="global", grad_mode="none"); best = 1e9
                for _ in range(9):
                    b.set_params(P); t = time.perf_counter(); b.score_and_grad(); best = min(best, time.perf_counter() - t)
                row.append(f"{cells / best / 1e6:.0f}")
            print(f"{name} L{L} {gm}: " + " ".join(row), flush=True)
