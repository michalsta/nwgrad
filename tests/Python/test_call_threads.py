"""The worker count sized to the call (BatchEngine::call_threads_) and the chunked task
claims (BatchEngine::Claims: short own-fill pairs taken several at a time) change no result.

A small batch at n_threads=8 runs on fewer workers than 8; NWGRAD_CALL_THREADS=0 gives it all
eight.  Each arm is a fresh process (the switch is read once), and every output must match
byte for byte: hard results are bit-reproducible across worker counts by contract, and a
soft batch's sums are formed in fixed blocks.
"""
import os
import subprocess
import sys

import pytest

CODE = r"""
import hashlib, sys, numpy as np, nwgrad
rng = np.random.default_rng(int(sys.argv[1])); AL = np.array(list("ACGT"))
M = nwgrad.SubstMatrix(np.where(np.eye(4, dtype=bool), 2.0, -3.0), alphabet="ACGT")
P = nwgrad.AlignParams(M, 5.0, 2.0, 5.0, 2.0)
h = hashlib.sha256()
for cls in ("SeqPairBatch", "SeqPairBatchDouble", "SeqPairBatchInt16"):
    for n, L in ((1, 30), (3, 60), (40, 25), (200, 40), (6, 400), (900, 16)):
        A = ["".join(rng.choice(AL, int(rng.integers(max(2, L // 2), L + 1)))) for _ in range(n)]
        B = ["".join(rng.choice(AL, int(rng.integers(max(2, L // 2), L + 1)))) for _ in range(n)]
        for gm in ("affine", "linear"):
            for mode in ("global", "local"):
                for gd in ("none", "hard", "soft"):
                    if gd == "soft" and "Int" in cls: continue
                    for fill in ("interpair", "striped"):
                        if fill == "striped" and (gd == "soft" or n < 100): continue
                        b = getattr(nwgrad, cls)(A, B, P, n_threads=8, gap_model=gm, mode=mode, grad_mode=gd)
                        b.fill = fill
                        b.score_and_grad(keep_paths=(gd != "soft"))
                        h.update(np.asarray(b.scores()).tobytes())
                        if gd != "none":
                            for x in b.grads(): h.update(np.asarray(x).tobytes())
                        if gd != "soft":
                            h.update("|".join(b.cigars()).encode())
                        if gd == "none":
                            b.score_and_grad()   # the score-only call
                            h.update(np.asarray(b.scores()).tobytes())
print(h.hexdigest())
"""


def _run(env_extra, seed):
    env = {k: v for k, v in os.environ.items() if k not in ("NWGRAD_CALL_THREADS", "NWGRAD_CLAIM_CHUNK")}
    env.update(env_extra)
    out = subprocess.run([sys.executable, "-c", CODE, str(seed)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip()


@pytest.mark.parametrize("seed", [1, 2])
def test_sized_worker_count_changes_no_result(seed):
    on = _run({}, seed)
    off = _run({"NWGRAD_CALL_THREADS": "0"}, seed)
    assert len(on) == 64 and on == off


@pytest.mark.parametrize("seed", [3])
def test_chunked_claims_change_no_result(seed):
    on = _run({}, seed)
    assert len(on) == 64
    assert on == _run({"NWGRAD_CLAIM_CHUNK": "0"}, seed)
    assert on == _run({"NWGRAD_CLAIM_CHUNK": "0", "NWGRAD_CALL_THREADS": "0"}, seed)
