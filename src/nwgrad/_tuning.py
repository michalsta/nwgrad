"""Fill-gate overrides for tuning sweeps.  UNSTABLE: not part of the API.

nwgrad picks a fill per pair through thresholds ("gates") measured on one host per ISA
level, compiled in as defaults (``simd_levels.hpp``, ``Aligner::kLinearStripedMinN``).
This module overrides them at runtime, process-wide, so a sweep can measure where each
crossover lies on another CPU without rebuilding::

    from nwgrad import _tuning
    with _tuning.override(inter_score_gather_cells=None):   # never send score-only
        batch.score_and_grad()                              # pairs to their own fill

Values: an ``int`` is the threshold (cells, bytes, or for ``linear_striped_min_n`` the
B length from which the striped linear kernel runs); ``None`` turns the gate off (a cap
never rejects; ``linear_striped_min_n`` becomes 0, the striped kernel at any length);
``"default"`` removes the override.  Gates only choose between fills that are
bit-identical, so results never change, only speed and memory -- except
``soft_f32_min_cells``: the cells from which a float32 batch's soft pass runs in float32
(below, in double; ``None``: float32 at any size), which moves results within float32's
tolerance; and the two of the per-pair soft pass's checkpointed forward (large pairs keep
every k-th forward row and recompute the rest in the backward), which also move soft
results within tolerance: ``soft_ckpt_min_bytes``, the forward tables' size in bytes from
which a pair checkpoints (``None``: never), and ``soft_ckpt_rows``, k forced at every size
(an int >= 1; 0: the full tables at every size; ``None``: one block of every row, the
checkpointed code without a recomputation; the environment variable
``NWGRAD_SOFT_CKPT_ROWS`` gives it a value while the gate is not set); and the switch for
the double soft pass's denormal handling, which moves double soft results within
tolerance: ``soft_double_ftz`` (1, the default since 0.8.0: flush denormals to zero around
the double soft kernels, as float32 always does; 0 restores gradual underflow, the
arithmetic of 0.7 and earlier), with ``NWGRAD_SOFT_DOUBLE_FTZ`` as its environment fallback.  And
``inter_group_tiles``, the inter-pair planner's tile size in groups (default: sqrt of the
eligible pairs over W; 0 or 1: the old grouping by (len B, len A); ``None``: one tile per
ragged len-B window), which moves only speed.  ``score_int16`` is the proving int16
score tier's mode (0 off, 1 long rows past int16's a-priori bound and long linear rows, 2
every eligible problem; ``NWGRAD_INT16P`` is its environment fallback; results never
change).  ``soft_guide_defer`` is a switch that
never moves results: under ``soft_guide="eager"`` a soft ``score_and_grad()`` may leave each guide to be computed on first use, under a snapshot
of the params it scored (the same guide, bit for bit).  1 (the default): adaptive, it
defers unless at least half the batch's guides were read after each of its last two soft
calls; 2: always defer; 0: never, the guide inside the call as before
(``NWGRAD_SOFT_GUIDE_DEFER`` is its environment fallback).  The adaptive band's three
never move results either: ``band_global`` (0: never; 1: Global pairs of at least
``band_min_len`` residues try a diagonal band whose width is then proved sufficient, held
off after pairs that declined; 2: every Global problem, at any length and band width --
the tests' setting; ``NWGRAD_BAND`` is its environment fallback), ``band_min_len`` and
``band_max_pct`` (the band's cells as a percentage of the table's above which mode 1
declines).  ``narrow_scores`` never moves results either: 1 (the default) lets an int32 /
int64 pair narrowed onto int16 run int16 ``auto``'s Scores fill and walk it, 0 keeps the
Pointers codes (``NWGRAD_NARROW_SCORES`` is its environment fallback).  Nor does
``grid_float_min_rows``: the rows and columns from which an affine float32 / double pair
below ``hb_cutoff`` runs Grid instead of the Pointers fill (the same result; the default is
per level and type, 0 / None the cutoff alone).  A batch regroups its
cached inter-pair plan on the next call after any change.  Not thread-safe to change
while work is in flight.

The worker pool (not a gate; results never change): multi-threaded calls run on a
process-wide pool of parked threads instead of spawning threads per call.
``set_thread_pool(False)`` (or ``NWGRAD_THREAD_POOL=0`` in the environment) restores
spawn-per-call, for A/B timing; ``thread_pool()`` reads the switch.
"""
from contextlib import contextmanager

from . import nwgrad_ext as _ext

GATES = tuple(_ext._gate_names())
_OFF = _ext._gate_off_value()
_MIN_N = "linear_striped_min_n"
_SOFT = "soft_f32_min_cells"
_CKR = "soft_ckpt_rows"


def _check(name):
    if name not in GATES:
        raise ValueError(f"unknown fill gate {name!r}; one of {', '.join(GATES)}")


def defaults():
    """The compiled defaults: ``{name: int or None}`` (None = no cap).
    ``linear_striped_min_n`` is per mode, type and level, so it reads ``"per type"``."""
    d = {k: (v if v > 0 else None) for k, v in _ext._gate_defaults()}
    d[_MIN_N] = "per type"
    d[_SOFT] = "per level, fill, gap model and alphabet"
    d[_CKR] = "auto"
    d["inter_group_tiles"] = "auto"
    return d


def get_gate(name):
    """The override in force: an int, None (gate off) or ``"default"`` (no override)."""
    _check(name)
    v = _ext._gate_get(name)
    return "default" if v < 0 else None if v == _OFF else v


def gates():
    """``{name: get_gate(name)}`` for every gate."""
    return {g: get_gate(g) for g in GATES}


def set_gate(name, value):
    """Override one gate: an int >= 0, None (off) or ``"default"`` (remove)."""
    _check(name)
    if isinstance(value, str):
        if value != "default":
            raise ValueError(f"gate value must be an int, None or 'default', not {value!r}")
        raw = -1
    elif value is None:
        raw = 0 if name == _MIN_N else _OFF
    else:
        raw = int(value)
        if raw < 0 or raw != value:
            raise ValueError(f"gate value must be a non-negative integer, not {value!r}")
    _ext._gate_set(name, raw)


def reset_gates():
    """Remove every override."""
    for g in GATES:
        _ext._gate_set(g, -1)


@contextmanager
def override(**values):
    """Set gates for the duration of a ``with`` block, restoring the previous ones."""
    for g in values:
        _check(g)
    saved = {g: _ext._gate_get(g) for g in values}
    try:
        for g, v in values.items():
            set_gate(g, v)
        yield
    finally:
        for g, raw in saved.items():
            _ext._gate_set(g, raw)


def gil_release():
    """Whether a batch's computing calls release the GIL (the default)."""
    return bool(_ext._gil_release_get())


def set_gil_release(on):
    """True (the default): SeqPairBatch.score_and_grad / banded_grad / align /
    compute_grad / weighted_grad run with the GIL released, so other Python threads run
    meanwhile; calls on one batch still run one after the other.  False: hold the GIL
    through every call.  Also NWGRAD_GIL_RELEASE=0 in the environment."""
    _ext._gil_release_set(bool(on))


def thread_pool():
    """Whether multi-threaded calls run on the persistent worker pool."""
    return bool(_ext._thread_pool_get())


def set_thread_pool(on):
    """True: the worker pool (the default); False: spawn threads per call."""
    _ext._thread_pool_set(bool(on))


@contextmanager
def thread_pool_override(on):
    """``set_thread_pool(on)`` for the duration of a ``with`` block."""
    saved = thread_pool()
    try:
        set_thread_pool(on)
        yield
    finally:
        set_thread_pool(saved)
