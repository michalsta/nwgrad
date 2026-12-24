#!/usr/bin/env python3
"""A/B fuzz of the adaptive band: band_global=0 against 2 (every Global problem on the
band, any width) and 1 (the default policy, length gate lowered), on random batches.

    python tools/fuzz_band.py [batches] [seed]

Every batch draws an alphabet, a parameter style (integers with ties, values that round,
asymmetric / zero gap parameters, match-mismatch or general matrices), a scalar type, a gap
model, an output (score only; path + hard gradient under pointers or grid) and a level
(kernel=), and pairs that are related, near-identical, unrelated or lopsided.  Scores must
agree bit for bit; alignments, guides and hard gradients exactly.  Prints the number of
batches that differ (0 expected) and how many problems the band proved.
"""
import sys

import numpy as np

import nwgrad
from nwgrad import _tuning
from nwgrad import nwgrad_ext as E
from nwgrad.matrices import BLOSUM62

DNA = "ACGT"
AA = "ACDEFGHIKLMNPQRSTVWY"
CLASSES = ["SeqPairBatch", "SeqPairBatchDouble", "SeqPairBatchInt16", "SeqPairBatchInt32", "SeqPairBatchInt64"]


def mutate(rng, a, alpha, sub, indel):
    b = []
    for c in a:
        r = rng.random()
        if r < indel:
            continue
        if r < 2 * indel:
            b.extend(rng.choice(list(alpha), int(rng.integers(1, 6))))
        b.append(c if rng.random() >= sub else str(rng.choice(list(alpha))))
    return "".join(b)


def draw_pairs(rng, alpha, n, hi):
    A, B = [], []
    for _ in range(n):
        a = "".join(rng.choice(list(alpha), int(rng.integers(1, hi))))
        k = int(rng.integers(5))
        if k == 0:
            b = mutate(rng, a, alpha, 0.10, 0.03)
        elif k == 1:
            b = mutate(rng, a, alpha, 0.01, 0.003)
        elif k == 2:
            b = "".join(rng.choice(list(alpha), int(rng.integers(0, hi)))) + mutate(rng, a, alpha, 0.05, 0.01)
        elif k == 3:
            b = mutate(rng, a, alpha, 0.3, 0.1)
        else:
            b = "".join(rng.choice(list(alpha), int(rng.integers(1, hi))))
        A.append(a)
        B.append(b if b else alpha[0])
    return A, B


def draw_params(rng, integer):
    style = int(rng.integers(7))
    if style == 6:      # an affine image of edit distance: 2 (M - X) == 2 G + M (the unit-cost tier, linear gaps)
        alpha = seq_alpha = DNA if rng.random() < 0.6 else AA
        while True:
            c, M = int(rng.integers(1, 6)), 2 * int(rng.integers(-2, 5))
            if c - M // 2 >= 0:
                break
        m = np.where(np.eye(len(alpha), dtype=bool), float(M), float(M - c))
        g = [float(rng.integers(0, 5)), float(c - M // 2), float(rng.integers(0, 5)), float(c - M // 2)]
    elif style == 5:
        alpha, m = BLOSUM62.alphabet, np.array(BLOSUM62.to_matrix(), dtype=float)
        seq_alpha = AA
        g = [11.0, 1.0, 11.0, 1.0] if rng.random() < 0.5 else list(map(float, rng.integers(0, 14, 4)))
    else:
        alpha = seq_alpha = DNA
        if style == 0:
            m = np.where(np.eye(4, dtype=bool), 0.0, -1.0); g = [0.0, 1.0, 0.0, 1.0]
        elif style == 1:
            m = np.where(np.eye(4, dtype=bool), 2.0, -4.0); g = [4.0, 2.0, 4.0, 2.0]
        elif style == 2:
            m = np.where(np.eye(4, dtype=bool), float(rng.integers(0, 8)), float(-rng.integers(0, 8)))
            g = list(map(float, rng.integers(0, 9, 4)))
        else:
            m = np.where(np.eye(4, dtype=bool), rng.integers(0, 7, (4, 4)), rng.integers(-6, 3, (4, 4))).astype(float)
            g = list(map(float, rng.integers(0, 9, 4)))
    p = nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet=alpha), *g)
    if not integer and rng.random() < 0.5:
        p = p * float(rng.choice([0.3, 1.0 / 3.0, 0.7071, 1e-3, 123.456]))
    return p, seq_alpha


def run(cls, A, B, p, gap, tb, keep, grad, kernel, threads):
    kw = dict(n_threads=threads, gap_model=gap, mode="global", grad_mode=grad, kernel=kernel)
    if tb:
        kw["traceback"] = tb
    b = getattr(nwgrad, cls)(A, B, p, **kw)
    b.fill = "striped"
    b.score_and_grad(keep_paths=keep)
    out = [np.array(b.scores()).tobytes()]
    if keep:
        out.append([b[i].aligned() for i in range(len(b))])
        out.append([list(b[i].guide_j) for i in range(len(b))])
    if grad == "hard":
        mats, gaps = b.grads()
        out += [np.array(mats).tobytes(), np.array(gaps).tobytes()]
    return out


def main():
    batches = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = np.random.default_rng(seed)
    levels = [l for l in nwgrad.available_isa_levels() if l != "scalar_fallback"]
    differ = skipped = 0
    E._band_stats(True, True)
    for bi in range(batches):
        cls = CLASSES[int(rng.integers(len(CLASSES)))]
        integer = "Int" in cls
        p, alpha = draw_params(rng, integer)
        A, B = draw_pairs(rng, alpha, int(rng.integers(2, 10)), int(rng.choice([40, 150, 500])))
        gap = "affine" if rng.random() < 0.5 else "linear"
        kernel = levels[int(rng.integers(len(levels)))]
        threads = int(rng.choice([1, 3]))
        if rng.random() < 0.4:
            tb, keep, grad = None, False, "none"
        else:
            tb, keep, grad = ("pointers" if rng.random() < 0.5 else "grid"), True, "hard"
        res = []
        try:
            for mode in (0, 2, 1):
                _tuning.reset_gates()
                _tuning.set_gate("band_global", mode)
                if mode == 1:
                    _tuning.set_gate("band_min_len", int(rng.choice([0, 30, 100])))
                res.append(run(cls, A, B, p, gap, tb, keep, grad, kernel, threads))
        except OverflowError:
            skipped += 1       # the integer type refuses the problem, band or not
            continue
        if res[0] != res[1] or res[0] != res[2]:
            differ += 1
            print(f"DIFFER batch {bi}: {cls} {gap} tb={tb} kernel={kernel} threads={threads} "
                  f"lens={[(len(a), len(b)) for a, b in zip(A, B)]}", flush=True)
    st = E._band_stats(True, False)
    _tuning.reset_gates()
    print(f"batches {batches} (skipped {skipped}), differ {differ}; band tried {st[0]}, proved {st[1]}, "
          f"declined {st[2]}, fills {st[3]}; levels {levels}")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
