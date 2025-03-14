import numpy as np
import pytest

from kws import config as C
from kws.data import fix_length
from kws.metrics import macro_f1, poisson_rate_ci, speaker_bootstrap


def test_poisson_rate_three_in_90_minutes():
    r = poisson_rate_ci(3, 1.5)
    assert r["rate"] == pytest.approx(2.0)
    # exact Garwood limits for k=3: 0.619 .. 8.767 events
    assert r["lo"] == pytest.approx(0.6187 / 1.5, abs=1e-3)
    assert r["hi"] == pytest.approx(8.7673 / 1.5, abs=1e-3)


def test_poisson_zero_count_has_zero_lower_limit():
    r = poisson_rate_ci(0, 2.0)
    assert r["rate"] == 0 and r["lo"] == 0
    assert r["hi"] == pytest.approx(3.6889 / 2.0, abs=1e-3)


def test_macro_f1_counts_all_twelve_labels():
    y = np.arange(C.N_CLASSES)
    assert macro_f1(y, y) == 1.0
    p = y.copy()
    p[0] = 1
    assert macro_f1(y, p) < 1.0


def test_speaker_bootstrap_groups_rows_by_speaker():
    spk = np.array(["a", "a", "b", ""])   # "" = generated silence, its own unit
    vals = np.array([1.0, 1.0, 0.0, 1.0])
    r = speaker_bootstrap(spk, lambda i: vals[i].mean(), n_boot=200)
    assert r["units"] == 3
    assert 0 <= r["lo"] <= r["hi"] <= 1


def test_fix_length_pads_and_cuts():
    assert len(fix_length(np.ones(100, np.int16))) == C.CLIP
    assert fix_length(np.ones(100, np.int16))[100:].sum() == 0
    assert len(fix_length(np.ones(C.CLIP + 5, np.int16))) == C.CLIP
