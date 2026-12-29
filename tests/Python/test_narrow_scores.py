"""The narrowed Scores walk (Aligner::narrow_viterbi_, gate ``narrow_scores``): an int32 /
int64 pair whose values fit int16 runs int16 `auto`'s Scores fill and walks its int16 tables
into a held path, where it used to adopt the Pointers fill's codes.  Every result -- score,
path, aligned strings, coordinates, guide, hard gradient -- must be the old route's bit for
bit, ties included, at every level, mode and fill; and the int16 batch's where it fits."""
import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning
from nwgrad import nwgrad_ext as E
from nwgrad.matrices import BLOSUM62

LEVELS = list(nwgrad.available_isa_levels())
CLS = {"int16": nwgrad.SeqPairBatchInt16, "int32": nwgrad.SeqPairBatchInt32,
       "int64": nwgrad.SeqPairBatchInt64}


@pytest.fixture(autouse=True)
def _reset():
    _tuning.reset_gates()
    # The adaptive band takes a Global problem before the narrowing (NWGRAD_BAND=2: every
    # one), and the liveness counts below would then stay 0.
    _tuning.set_gate("band_global", 0)
    E._narrow_scores_stats(reset=True, count=False)
    yield
    _tuning.reset_gates()
    E._narrow_scores_stats(reset=True, count=False)


def _pairs(rng, kind, n, lo, hi):
    al = list("ACDEFGHIKLMNPQRSTVWY") if kind == "protein" else list("ACGT")
    A, B = [], []
    for _ in range(n):
        a = rng.choice(al, int(rng.integers(lo, hi)))
        keep = rng.random(len(a)) > 0.06
        b = np.where(rng.random(len(a)) < 0.2, rng.choice(al, len(a)), a)[keep]
        if rng.random() < 0.3:                       # an unrelated pair: other ties
            b = rng.choice(al, int(rng.integers(lo, hi)))
        A.append("".join(a)); B.append("".join(b) or al[0])
    return A, B


def _params(kind):
    if kind == "protein":
        return nwgrad.AlignParams(BLOSUM62, 11.0, 1.0, 11.0, 1.0)
    if kind == "dna":
        m = np.where(np.eye(4, dtype=bool), 2.0, -4.0)      # many ties
        return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 4.0, 2.0, 4.0, 2.0)
    m = np.where(np.eye(4, dtype=bool), 1.0, -1.0)          # "zero": zero extends, more ties
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 2.0, 0.0, 1.0, 0.0)


def _run(cls, A, B, P, fill, gm, **kw):
    b = cls(A, B, P, grad_mode=gm, **kw)
    b.fill = fill
    b.score_and_grad(keep_paths=True)
    out = {"scores": list(b.scores()),
           "aligned": [b[i].aligned() for i in range(len(A))],
           "coords": [b[i].coordinates().tolist() for i in range(len(A))],
           "guides": [list(b[i].guide_j) for i in range(len(A))]}
    if gm == "hard":
        out["grads"] = [np.asarray(x).tolist() for x in b.grads()]
        out["cg"] = b.compute_grad().to_dict()
    # the gradient pass alone (no stored paths): hard_fields / the guide from its own walk
    b2 = cls(A, B, P, grad_mode=gm, **kw)
    b2.fill = fill
    out["sum"] = b2.score_and_grad()
    out["guides2"] = [list(b2[i].guide_j) for i in range(len(A))]
    if gm == "hard":
        out["grads2"] = [np.asarray(x).tolist() for x in b2.grads()]
    return out


def _cg_equal(x, y):
    return x.keys() == y.keys() and all(np.array_equal(np.asarray(x[k]), np.asarray(y[k])) for k in x)


def _same(x, y):
    assert x.keys() == y.keys()
    for k in x:
        if k == "cg":
            assert _cg_equal(x[k], y[k]), k
        else:
            assert x[k] == y[k], k


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("mode", ["global", "local", "glocal"])
@pytest.mark.parametrize("kind", ["protein", "dna", "zero"])
@pytest.mark.parametrize("t", ["int32", "int64"])
def test_narrowed_scores_walk_matches_codes(t, kind, mode, level):
    rng = np.random.default_rng(23)
    A, B = _pairs(rng, kind if kind == "protein" else "dna", 64, 5, 300)
    P = _params(kind)
    for gm in ("none", "hard"):
        for fill in ("striped", "interpair"):
            kw = dict(mode=mode, n_threads=2, kernel=level)
            E._narrow_scores_stats(reset=True, count=True)
            new = _run(CLS[t], A, B, P, fill, gm, **kw)
            runs = E._narrow_scores_stats(reset=True)
            with _tuning.override(narrow_scores=0):
                old = _run(CLS[t], A, B, P, fill, gm, **kw)
                assert E._narrow_scores_stats(reset=True) == 0
            _same(new, old)
            ptr = _run(CLS[t], A, B, P, fill, gm, traceback="pointers", **kw)
            _same(new, ptr)
            i16 = _run(CLS["int16"], A, B, P, fill, gm, **kw)
            _same(new, i16)
            # liveness: the own fills (fill="striped") take the route wherever int16 `auto`
            # runs its Scores fill (AVX2, AVX-512, SSE4, NEON)
            if fill == "striped" and level in ("avx2", "avx512", "sse4", "neon"):
                assert runs > 0


@pytest.mark.parametrize("level", LEVELS)
def test_narrowed_scores_walk_edges(level):
    """Empty Local alignments, one-residue sides, pairs at the 2^18-cell edge and past
    hb_cutoff (no Scores fill there), int64 chained through int32."""
    rng = np.random.default_rng(3)
    al = list("ACGT")
    A = ["A", "AC", "G" * 40, "".join(rng.choice(al, 511)), "".join(rng.choice(al, 520)), "T" * 9]
    B = ["C", "A", "T" * 30, "".join(rng.choice(al, 511)), "".join(rng.choice(al, 500)), "A" * 9]
    P = _params("dna")
    for t in ("int32", "int64"):
        for mode in ("global", "local", "glocal"):
            for hb in (512, 64):
                kw = dict(mode=mode, n_threads=1, kernel=level)
                outs = []
                for ns in (1, 0):
                    with _tuning.override(narrow_scores=ns):
                        b = CLS[t](A, B, P, grad_mode="hard", **kw)
                        b.fill = "striped"
                        b.hb_cutoff = hb
                        b.score_and_grad(keep_paths=True)
                        outs.append((list(b.scores()), [b[i].aligned() for i in range(len(A))],
                                     [list(b[i].guide_j) for i in range(len(A))],
                                     [np.asarray(x).tolist() for x in b.grads()]))
                assert outs[0] == outs[1]


def _params_linear(kind):
    if kind == "protein":
        return nwgrad.AlignParams(BLOSUM62, 0.0, 4.0, 0.0, 4.0)
    if kind == "dna":
        m = np.where(np.eye(4, dtype=bool), 2.0, -4.0)      # many ties
        return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 0.0, 2.0, 0.0, 2.0)
    m = np.where(np.eye(4, dtype=bool), 1.0, -1.0)          # "zero": free gaps in B, more ties
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 0.0, 1.0, 0.0, 0.0)


LCLS = dict(CLS, float32=nwgrad.SeqPairBatch, double=nwgrad.SeqPairBatchDouble)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("mode", ["global", "local", "glocal"])
@pytest.mark.parametrize("kind", ["protein", "dna", "zero"])
@pytest.mark.parametrize("t", ["int32", "int64", "float32", "double"])
def test_narrowed_linear_h_walk_matches_codes(t, kind, mode, level):
    """Linear gaps (2026-12-29): the narrowed run keeps int16 `auto`'s H table and walks it
    into a held path where it used to take the code fill.  The same results as the code
    fill (narrow_scores = 0), as explicit Pointers and as the int16 batch, bit for bit."""
    rng = np.random.default_rng(29)
    A, B = _pairs(rng, kind if kind == "protein" else "dna", 64, 5, 300)
    P = _params_linear(kind)
    for gm in ("none", "hard"):
        for fill in ("striped", "interpair"):
            kw = dict(mode=mode, n_threads=2, kernel=level, gap_model="linear")
            E._narrow_scores_stats(reset=True, count=True)
            new = _run(LCLS[t], A, B, P, fill, gm, **kw)
            runs = E._narrow_scores_stats(reset=True)
            with _tuning.override(narrow_scores=0):
                old = _run(LCLS[t], A, B, P, fill, gm, **kw)
                assert E._narrow_scores_stats(reset=True) == 0
            _same(new, old)
            ptr = _run(LCLS[t], A, B, P, fill, gm, traceback="pointers", **kw)
            _same(new, ptr)
            i16 = _run(LCLS["int16"], A, B, P, fill, gm, **kw)
            _same(new, i16)
            # liveness: an int32 pair on its own fill is narrowed and keeps H (all under
            # 2 MiB).  (A floating batch reaches the integer aligners by its own route, and
            # so does an int64 one where the CPU's best level is an SSE one: cudak.)
            if fill == "striped" and level != "scalar_fallback" and t == "int32":
                assert runs > 0


def test_narrowed_linear_h_walk_edges():
    """Empty Local alignments, one-residue sides, rows under and over the striped linear
    kernel's length gate, repeated calls from fresh worker threads (the pooled scratch)."""
    rng = np.random.default_rng(5)
    al = list("ACGT")
    A = ["A", "AC", "G" * 40, "".join(rng.choice(al, 23)), "".join(rng.choice(al, 400)), "T" * 9] * 3
    B = ["C", "A", "T" * 30, "".join(rng.choice(al, 19)), "".join(rng.choice(al, 380)), "A" * 9] * 3
    P = _params_linear("dna")
    for t in ("int32", "int64", "float32", "double"):
        for mode in ("global", "local", "glocal"):
            outs = []
            for ns in (1, 0, 1):
                with _tuning.override(narrow_scores=ns):
                    b = LCLS[t](A, B, P, grad_mode="hard", mode=mode, n_threads=3, gap_model="linear")
                    b.fill = "striped"
                    for _ in range(3):                     # each call: new threads, the same scratch
                        b.score_and_grad(keep_paths=True)
                    outs.append(([float(x) for x in b.scores()], [b[i].aligned() for i in range(len(A))],
                                 [list(b[i].guide_j) for i in range(len(A))],
                                 [np.asarray(x).tolist() for x in b.grads()]))
            assert outs[0] == outs[1] == outs[2]


def test_gate_and_env_default():
    assert _tuning.defaults()["narrow_scores"] == 1
    assert _tuning.get_gate("narrow_scores") == "default"
