# The cut of a score-only group past one thread's share of the batch (inter_plan_cut): the default
# route's speed (Mcell/s) and plan by batch shape, size and thread count.  Run once per
# NWGRAD_BIG_CUT_SHARES value (0: never cut) and per build, from tools/; compare the outputs.
import sys, time, numpy as np, nwgrad
sys.path.insert(0, ".")
from gate_sweep_dna import fixture, params
def t(cls, A, B, P, thr, gap):
    b = cls(A, B, P, n_threads=thr, gap_model=gap, mode="global", grad_mode="none"); best = 1e9
    for _ in range(9):
        b.set_params(P); t0 = time.perf_counter(); b.score_and_grad(); best = min(best, time.perf_counter() - t0)
    return best, list(b._inter_plan(score_only=True))
threads = [int(x) for x in sys.argv[1:]] or [6, 12]
for thr in threads:
    for shape, L, n in (("sq", 500, 16), ("sq", 500, 32), ("sq", 500, 64), ("sq", 500, 96), ("sq", 500, 160), ("sq", 500, 320), ("sq", 500, 640),
                        ("sq", 300, 96), ("sq", 300, 320), ("sq", 800, 32), ("sq", 800, 96), ("sq", 800, 256),
                        ("mix", 500, 64), ("mix", 500, 320), ("mix", 620, 256), ("mix", 800, 256), ("mix", 300, 640),
                        ("wide", 500, 96), ("wide", 500, 320), ("wide", 800, 256)):
        for un in (False, True):
            if un and shape != "sq": continue
            A, B = fixture(shape, L, n, 77 + L + n, not un); cells = sum(len(a) * len(b) for a, b in zip(A, B))
            for prob, gap in (("small", "affine"), ("alt", "linear")):
                P = params(prob, gap, "global")
                for cn, cls in (("i16", nwgrad.SeqPairBatchInt16), ("f32", nwgrad.SeqPairBatch)):
                    d, plan = t(cls, A, B, P, thr, gap)
                    print(f"t{thr} {shape} L{L} n{n} {'unrel' if un else 'rel'} {prob} {gap} {cn}: {cells / d / 1e6:.0f} {plan[0]} {plan[1]} {plan[2]}", flush=True)
