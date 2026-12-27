# Global score-only of INTEGER batches by divergence and length: Mcell/s for default / own fills / shared (cap off)
import sys, time, numpy as np, nwgrad
from nwgrad import _tuning as T, nwgrad_ext as E
thr = int(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else "global"; rng = np.random.default_rng(7)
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
PB = nwgrad.AlignParams(nwgrad.SubstMatrix(dm * 300, alphabet="ACGT"), 1200.0, 600.0, 1200.0, 600.0)
def t(cls, A, B, gm, fill, P=P):
    E._band_stats(True)
    b = cls(A, B, P, n_threads=thr, gap_model=gm, mode=mode, grad_mode="none")
    if fill: b.fill = fill
    best = 1e9
    for _ in range(7):
        b.set_params(P); t0 = time.perf_counter(); b.score_and_grad(); best = min(best, time.perf_counter() - t0)
    return best, np.asarray(b.scores()).copy()
for sub, indel, name in ((0.02, 0.01, "d2"), (0.05, 0.02, "d5"), (0.10, 0.06, "d10"), (0.25, 0.06, "d25"), (0.75, 0.0, "unrel")):
    for L in (320, 400, 520, 600, 640, 900, 1500):
        A, B = mk(L, 64 * max(1, thr), sub, indel); cells = sum(len(a) * len(b) for a, b in zip(A, B))
        for gm in ("affine", "linear"):
            row = []
            for cn, cls, PP in (("i16", nwgrad.SeqPairBatchInt16, P), ("i32", nwgrad.SeqPairBatchInt32, P), ("i32big", nwgrad.SeqPairBatchInt32, PB)):
                d, s0 = t(cls, A, B, gm, None, PP)
                o, s1 = t(cls, A, B, gm, "striped", PP)
                with T.override(inter_score_small_cells=None):
                    sh, s2 = t(cls, A, B, gm, None, PP)
                assert (s0 == s1).all() and (s0 == s2).all()
                row.append(f"{cells / d / 1e6:.0f} {cells / o / 1e6:.0f} {cells / sh / 1e6:.0f}")
            print(f"{name} L{L} {gm}: " + " ".join(row), flush=True)
