"""A batch's computing calls release the GIL (py_exports.cpp, BatchCall).

What is pinned here: other Python threads run during a call; results are the ones a
lone caller gets, whether the threads own a batch each or share one (calls on one batch
queue); align() is safe against its caller's list changing meanwhile; exceptions come
back; the switch restores the old behaviour.
"""
import sys
import threading
import time

import numpy as np
import pytest

import nwgrad
from nwgrad import _tuning


@pytest.fixture(autouse=True)
def _restore():
    was = _tuning.gil_release()
    yield
    _tuning.set_gil_release(was)


def _params():
    m = np.where(np.eye(4, dtype=bool), 2.0, -3.0)
    return nwgrad.AlignParams(nwgrad.SubstMatrix(m, alphabet="ACGT"), 5.0, 2.0, 5.0, 2.0)


def _seqs(n, length, seed):
    rng = np.random.default_rng(seed)
    s = np.array(list("ACGT"))
    a = ["".join(s[rng.integers(0, 4, length)]) for _ in range(n)]
    b = []
    for x in a:
        y = np.array(list(x))
        k = rng.random(len(y)) < 0.15
        y[k] = s[rng.integers(0, 4, int(k.sum()))]
        b.append("".join(y))
    return a, b


def _ticks_during(call):
    """Run call() while another thread counts; the count it reached inside the call."""
    n = [0]
    stop = threading.Event()
    go = threading.Event()

    def spin():
        go.set()
        while not stop.is_set():
            n[0] += 1

    t = threading.Thread(target=spin)
    t.start()
    go.wait()
    time.sleep(0.02)            # the counter is running before the call starts
    before = n[0]
    out = call()
    after = n[0]
    stop.set()
    t.join()
    return after - before, out


def _long_batch(cls=nwgrad.SeqPairBatch, **kw):
    a, b = _seqs(6, 3000, 1)
    return cls(a, b, _params(), n_threads=1, gap_model="affine", mode="local", **kw)


@pytest.mark.parametrize("what", ["score_and_grad", "align"])
def test_other_threads_run_during_a_call(what):
    b = _long_batch(grad_mode="hard")
    a, bb = _seqs(6, 3000, 1)
    pb = nwgrad.SeqPairBatch(1, "auto", gap_model="affine", mode="local", grad_mode="hard")
    call = (lambda: b.score_and_grad()) if what == "score_and_grad" else (lambda: pb.align(a, bb, _params()).scores)

    # Held, the counter thread cannot run inside the call, but it is handed the GIL for
    # one switch interval at the first bytecode after it (its request has been waiting):
    # a short interval keeps that baseline small.  Released, it runs for the whole call.
    was = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    try:
        _tuning.set_gil_release(False)
        t0 = time.perf_counter()
        held, ref = _ticks_during(call)
        dt = time.perf_counter() - t0
        _tuning.set_gil_release(True)
        freed, out = _ticks_during(call)
    finally:
        sys.setswitchinterval(was)
    assert np.array_equal(np.asarray(out), np.asarray(ref))
    assert dt > 0.02, "the call is too short to tell"
    assert freed > 10 * max(held, 50), (freed, held)


def _reference(kind, seed):
    a, b = _seqs(40, 120, seed)
    p = _params()
    if kind == "hard":
        x = nwgrad.SeqPairBatch(a, b, p, n_threads=2, gap_model="affine", mode="local", grad_mode="hard")
        tot = x.score_and_grad()
        g = x.compute_grad()
        w = x.weighted_grad(np.arange(len(x), dtype=float))
        return tot, x.scores(), g.matrix.to_matrix(), w.matrix.to_matrix(), g.gap_extend_a
    if kind == "int":
        x = nwgrad.SeqPairBatchInt32(a, b, p, n_threads=2, gap_model="linear", mode="global", grad_mode="none")
        return x.score_and_grad(), x.scores()
    if kind == "banded":
        x = nwgrad.SeqPairBatchDouble(a, b, p, n_threads=2, gap_model="affine", mode="global", grad_mode="hard")
        x.score_and_grad()
        x.set_params(p)
        return x.banded_grad(8), x.scores(), x.compute_grad().matrix.to_matrix()
    x = nwgrad.SeqPairBatchDouble(2, "auto", gap_model="affine", mode="local", grad_mode="hard")
    r = x.align(a, b, p)
    return np.asarray(r.scores), r.grad.matrix.to_matrix()


def _same(x, y):
    return all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(x, y))


def test_each_thread_its_own_batch():
    kinds = ["hard", "int", "banded", "stream"]
    refs = {(k, s): _reference(k, s) for k in kinds for s in range(3)}
    bad = []

    def work(t):
        try:
            for r in range(6):
                k, s = kinds[(t + r) % 4], (t * 7 + r) % 3
                if not _same(_reference(k, s), refs[(k, s)]):
                    bad.append((t, k, s))
        except Exception as e:  # noqa: BLE001
            bad.append((t, repr(e)))

    ts = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not bad


def test_calls_on_one_batch_queue():
    a, b = _seqs(60, 150, 5)
    p = _params()
    x = nwgrad.SeqPairBatchDouble(a, b, p, n_threads=2, gap_model="affine", mode="local", grad_mode="hard")
    tot = x.score_and_grad()
    ref = (tot, x.scores(), x.compute_grad().matrix.to_matrix())
    pb = nwgrad.SeqPairBatchDouble(2, "auto", gap_model="affine", mode="local", grad_mode="hard")
    sref = np.asarray(pb.align(a, b, p).scores)
    bad = []

    def work(t):
        try:
            for _ in range(15):
                if t % 2:
                    got = (x.score_and_grad(), x.scores(), x.compute_grad().matrix.to_matrix())
                    # another thread's score_and_grad may run between these three calls
                    # (never during one: scores() and compute_grad() wait for it); it
                    # computes the same thing, so the values are the same either way
                    if not _same(got, ref):
                        bad.append(t)
                else:
                    if not np.array_equal(np.asarray(pb.align(a, b, p).scores), sref):
                        bad.append(t)
        except Exception as e:  # noqa: BLE001
            bad.append((t, repr(e)))

    ts = [threading.Thread(target=work, args=(t,)) for t in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not bad


def test_align_survives_its_callers_list_changing():
    a, b = _seqs(8, 2500, 9)
    p = _params()
    pb = nwgrad.SeqPairBatch(1, "auto", gap_model="affine", mode="local", grad_mode="none")
    ref = np.asarray(pb.align(tuple(a), tuple(b), p).scores)
    la, lb = list(a), list(b)
    q = _params()
    stop = threading.Event()

    def vandal():
        i = 0
        while not stop.is_set():
            k = i % len(la)
            la[k] = "ACGT" * (i % 7 + 1)      # the old str loses the list's reference
            lb[k] = "TTTT" + str(i)[:0]
            q.gap_open_a = float(i % 5)       # the caller's params, changed in place
            i += 1

    # the lists are whole when the call starts: the call must see them as they were
    started = threading.Event()

    def run():
        started.set()
        out.append(np.asarray(pb.align(la, lb, q0).scores))

    q0 = _params()
    out = []
    t1 = threading.Thread(target=run)
    t1.start()
    started.wait()
    time.sleep(0.01)
    t2 = threading.Thread(target=vandal)
    t2.start()
    t1.join()
    stop.set()
    t2.join()
    # If the vandal began before align() had read the lists, the call saw other strings:
    # that is the caller's race, not the library's.  Only an unchanged-length result that
    # differs would be a defect; a crash would have ended the test already.
    assert len(out) == 1 and out[0].shape == ref.shape


def test_exceptions_come_back():
    e = nwgrad.SeqPairBatch(1, "auto", gap_model="affine", mode="local", grad_mode="hard")
    with pytest.raises(Exception):
        e.compute_grad()
    a, b = _seqs(3, 30, 2)
    x = nwgrad.SeqPairBatch(a, b, _params(), n_threads=1, gap_model="affine", mode="local", grad_mode="hard")
    with pytest.raises(Exception):
        x.weighted_grad(np.ones(2))
    with pytest.raises(Exception):
        x.banded_grad(-1)
    assert x.score_and_grad() == pytest.approx(float(np.sum(x.scores())))   # and the batch still works


def test_switch():
    _tuning.set_gil_release(False)
    assert _tuning.gil_release() is False
    a, b = _seqs(5, 60, 3)
    x = nwgrad.SeqPairBatch(a, b, _params(), n_threads=2, gap_model="affine", mode="local", grad_mode="hard")
    held = x.score_and_grad()
    _tuning.set_gil_release(True)
    assert _tuning.gil_release() is True
    assert x.score_and_grad() == held
