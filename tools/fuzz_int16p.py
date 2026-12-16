#!/usr/bin/env python3
"""A/B fuzz of the int16 proving score tier: every score with the tier forced on
(score_int16=2), at its default and off (0) must be the same integer, at int32, int64 and
(where the type takes the problem) int16,
in every mode and gap model, at every ISA level, per pair and in batches.

    python tools/fuzz_int16p.py [--n 20000] [--seed 1] [--max-len 600]

Parameters are drawn so that problems land on both sides of each proof (Local scores
around 32767; Global / Glocal scores around G - 32768 and G around 32766).  Prints the
tier's run / overflow counters: both must be well above zero for the run to mean anything.
"""
import argparse
import sys

import numpy as np

import nwgrad
from nwgrad import _tuning
from nwgrad import nwgrad_ext as E

FN = {("linear", "global"): "nw_score", ("linear", "local"): "sw_score",
      ("linear", "glocal"): "glocal_score", ("affine", "global"): "nw_score_affine",
      ("affine", "local"): "sw_score_affine", ("affine", "glocal"): "glocal_score_affine"}


def params(rng, alpha):
    n = len(alpha)
    eye = np.eye(n, dtype=bool)
    scale = int(rng.choice([1, 3, 10, 40, 150, 600, 3000]))
    style = rng.integers(0, 4)
    if style == 0:      # match / mismatch
        m = np.where(eye, scale * int(rng.integers(1, 6)), -scale * int(rng.integers(0, 6)))
    elif style == 1:    # random symmetric
        r = rng.integers(-5 * scale, 2 * scale, (n, n)); r = np.minimum(r, r.T)
        m = np.where(eye, rng.integers(scale, 8 * scale, (n, n)), r)
    elif style == 2:    # asymmetric, positive off-diagonals
        m = rng.integers(-6 * scale, 6 * scale, (n, n))
    else:               # one heavy letter
        m = np.where(eye, scale, -scale); m[0, 0] = min(32767, 50 * scale)
    m = np.clip(m, -32767, 32767)
    g = [int(x) for x in rng.integers(0, 8 * scale, 4)]
    if rng.random() < 0.3: g[2], g[3] = g[0], g[1]
    if rng.random() < 0.1: g[int(rng.integers(0, 4))] = 0
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m.astype(float), alphabet=alpha), *map(float, g))


def pair(rng, alpha, maxlen):
    la = int(rng.integers(1, maxlen)) if rng.random() < 0.7 else int(rng.integers(1, 40))
    a = rng.choice(list(alpha), la)
    kind = rng.integers(0, 4)
    if kind == 0:
        b = rng.choice(list(alpha), int(rng.integers(1, maxlen)))
    else:
        b = a.copy()
        flip = rng.random(la) < rng.choice([0.0, 0.05, 0.3])
        b[flip] = rng.choice(list(alpha), int(flip.sum()))
        if kind == 2 and la > 4:
            i = int(rng.integers(0, la - 2)); b = np.concatenate([b[:i], b[i + int(rng.integers(1, min(30, la - i))):]])
        if kind == 3:
            b = np.concatenate([rng.choice(list(alpha), int(rng.integers(0, 30))), b, rng.choice(list(alpha), int(rng.integers(0, 30)))])
        if len(b) == 0: b = a[:1]
    return "".join(a), "".join(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=600)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    levels = [l for l in nwgrad.available_isa_levels() if l != "scalar_fallback"]
    _tuning.reset_gates()
    E._score16_stats(True, True)
    bad = 0
    done = 0
    while done < a.n:
        alpha = str(rng.choice(["ACGT", "ACDEFGHIKLMNPQRSTVWY", "AB", "ACGTN"]))
        p = params(rng, alpha)
        gm = str(rng.choice(["affine", "linear"])); mode = str(rng.choice(["global", "local", "glocal"]))
        level = str(rng.choice(levels))
        i8 = int(rng.choice([0, 1]))        # with and without the int8 tier before it
        k = int(rng.integers(1, 9))
        prs = [pair(rng, alpha, a.max_len) for _ in range(k)]
        fn = FN[(gm, mode)]
        nthr = int(rng.choice([1, 3]))
        got = {}
        for gate in (2, "default", 0):
            with _tuning.override(score_int16=gate, score_int8=i8):
                row = []
                for ty in ("_int32", "_int64", "_int16"):
                    try:
                        row.append([getattr(nwgrad, fn + ty)(x, y, p, kernel=level) for x, y in prs])
                        b = getattr(nwgrad, "SeqPairBatchInt" + ty[-2:])([x for x, _ in prs], [y for _, y in prs], p,
                                                                       gap_model=gm, mode=mode, grad_mode="none",
                                                                       n_threads=nthr, kernel=level)
                        b.score_and_grad()
                        row.append(list(b.scores()))
                    except (OverflowError, ValueError):   # int16 refuses what is past its own bound
                        assert ty == "_int16"
                got[gate] = row
        ref = [getattr(nwgrad, fn + "_double")(x, y, p) for x, y in prs]
        for gate, row in got.items():
            for r in row:
                if r != ref:
                    bad += 1
                    print("MISMATCH", dict(gate=gate, level=level, gm=gm, mode=mode, alpha=alpha, i8=i8), prs, r, ref,
                          np.asarray(p.matrix.to_matrix()).tolist(), [p.gap_open_a, p.gap_extend_a, p.gap_open_b, p.gap_extend_b], file=sys.stderr)
        done += k
    runs, over = E._score16_stats()
    print(f"{done} problems x (3 gates x 3 types x pair+batch), levels {levels}: {bad} mismatches; "
          f"tier runs {runs}, of which failed the proof {over}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
