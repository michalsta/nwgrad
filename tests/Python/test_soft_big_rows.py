"""The shared float32 soft pass over alphabets of 9-32 letters BY ROWS
(inter_soft_impl.inl, IsBigRows): groups of kSoftBigRowsMin (64) rows or more, at
SSE4 / AVX2, take their weights from a per-letter profile and sum the match posteriors
per (lane, letter of A) before they go into the counts.  Same terms, another order: the
results agree with the pairs' own fills and with the double pass to float32 tolerance.
"""
import zlib

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning

REL32 = 2e-4
ABS32 = 1e-5
PROT = nwgrad.PROTEIN.symbols
MODES = [(g, m) for g in ("linear", "affine") for m in ("global", "local", "glocal")]


@pytest.fixture(autouse=True)
def _float32_shared_at_any_size():
    with _tuning.override(soft_f32_min_cells=None, inter_soft_bytes=None):
        yield


def seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def params(rng, sym):
    n = len(sym)
    M = rng.normal(-0.3, 0.6, (n, n))
    return nwgrad.AlignParams(nwgrad.SubstMatrix(M, sym), 2.0, 0.5, 2.5, 0.7)


def related(rng, sym, la, lb_delta):
    a = rng.choice(list(sym), la)
    b = [c if rng.random() > 0.3 else rng.choice(list(sym)) for c in a]
    if lb_delta < 0:
        b = b[:max(1, len(b) + lb_delta)]
    else:
        b += list(rng.choice(list(sym), lb_delta))
    return "".join(a), "".join(b)


def batch(rng, sym, kind):
    A, B = [], []
    if kind == "equal":          # every lane the group's rows and columns
        for _ in range(24):
            a, b = related(rng, sym, 80, 0)
            A.append(a); B.append(b)
    elif kind == "ragged":       # B lengths within a group differ; A 64..110
        for _ in range(40):
            a, b = related(rng, sym, int(rng.integers(64, 111)), int(rng.integers(-6, 7)))
            A.append(a); B.append(b)
    else:                        # "short": lanes far shorter than the group's longest A
        for _ in range(40):
            la = int(rng.integers(3, 100))
            a = "".join(rng.choice(list(sym), la))
            b = "".join(rng.choice(list(sym), int(rng.integers(88, 93))))
            A.append(a); B.append(b)
    return A, B


def run(cls, A, B, p, gm, mode, fill, kernel="auto"):
    b = cls(A, B, p, n_threads=2, gap_model=gm, mode=mode, grad_mode="soft", kernel=kernel)
    b.fill = fill
    b.soft_impl = "scaled_or_log"
    b.score_and_grad()
    mats, gaps = b.grads()
    return np.asarray(b.scores()), np.asarray(mats), np.asarray(gaps), b


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=REL32, atol=ABS32)


def levels():
    out = ["auto"]
    for lv in ("sse4", "avx2"):
        try:
            nwgrad.SeqPairBatch(["A"], ["A"], nwgrad.AlignParams(nwgrad.SubstMatrix(np.eye(20), PROT), 1, 1, 1, 1), kernel=lv)
            out.append(lv)
        except ValueError:
            pass
    return out


@pytest.mark.parametrize("gm,mode", MODES)
@pytest.mark.parametrize("kind", ["equal", "ragged", "short"])
@pytest.mark.parametrize("kernel", levels())
def test_shared_matches_own_and_double(gm, mode, kind, kernel):
    rng = np.random.default_rng(seed(gm, mode, kind))
    p = params(rng, PROT)
    A, B = batch(rng, PROT, kind)
    s, m, g, b = run(nwgrad.SeqPairBatch, A, B, p, gm, mode, "interpair", kernel)
    assert b._inter_plan()[0] > 0          # the pairs did share
    so, mo, go, _ = run(nwgrad.SeqPairBatch, A, B, p, gm, mode, "striped", kernel)
    close(s, so); close(m, mo); close(g, go)
    sd, md, gd, _ = run(nwgrad.SeqPairBatchDouble, A, B, p, gm, mode, "interpair", kernel)
    close(s, sd); close(m, md); close(g, gd)


@pytest.mark.parametrize("nsym", [9, 12, 17, 26, 32])
def test_alphabet_sizes(nsym):
    """9 to 32 letters: the lookup's short-row and two-table forms, and 16 exactly."""
    sym = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"[:nsym]
    rng = np.random.default_rng(seed("alpha", nsym))
    p = params(rng, sym)
    A, B = batch(rng, sym, "ragged")
    s, m, g, b = run(nwgrad.SeqPairBatch, A, B, p, "affine", "local", "interpair")
    assert b._inter_plan()[0] > 0
    sd, md, gd, _ = run(nwgrad.SeqPairBatchDouble, A, B, p, "affine", "local", "striped")
    close(s, sd); close(m, md); close(g, gd)


def test_few_letters_per_lane():
    """Lanes whose A holds two letters each (different ones): only those rows are summed."""
    rng = np.random.default_rng(7)
    p = params(rng, PROT)
    A, B = [], []
    for k in range(16):
        two = [PROT[(2 * k) % 20], PROT[(2 * k + 7) % 20]]
        A.append("".join(rng.choice(two, 70)))
        B.append("".join(rng.choice(list(PROT), 72)))
    s, m, g, b = run(nwgrad.SeqPairBatch, A, B, p, "affine", "global", "interpair")
    assert b._inter_plan()[0] > 0
    sd, md, gd, _ = run(nwgrad.SeqPairBatchDouble, A, B, p, "affine", "global", "striped")
    close(s, sd); close(m, md); close(g, gd)
