import numpy as np
import pandas as pd
import pytest
import torch

from kws import config as C
from kws.detect import false_activations_per_hour, match, posteriors, smooth_probs, triggers

YES, NO = C.LABELS.index("yes"), C.LABELS.index("no")


def one_hot_probs(times, label, p=0.9):
    probs = np.full((len(times), C.N_CLASSES), (1 - p) / (C.N_CLASSES - 1))
    probs[:, label] = p
    return np.asarray(times, float), probs


def event(label=YES, start=10.0, end=11.0):
    return pd.DataFrame({"label": [label], "start": [start], "end": [end]})


def test_one_event_two_candidates_cooldown_suppresses_second():
    # spec case: one event followed by two candidate detections
    times, probs = one_hot_probs([10.6, 11.2], YES)
    dets = triggers(times, probs, threshold=0.5, cooldown=1.0)
    assert [d[0] for d in dets] == [10.6]           # 11.2 is inside the 1 s cooldown
    r = match(dets, event())
    assert len(r["matched"]) == 1 and r["unmatched"] == []


def test_one_event_two_candidates_short_cooldown_gives_duplicate():
    times, probs = one_hot_probs([10.6, 11.2], YES)
    dets = triggers(times, probs, threshold=0.5, cooldown=0.5)
    assert len(dets) == 2
    r = match(dets, event())
    assert len(r["matched"]) == 1
    assert r["matched"][0]["time"] == 10.6           # first detection wins
    assert [u["kind"] for u in r["unmatched"]] == ["duplicate"]   # counts as a false activation


def test_event_matched_at_most_once_and_delays():
    r = match([(10.4, YES, 0.9), (10.8, YES, 0.9)], event())
    assert len(r["matched"]) == 1
    assert r["matched"][0]["delay_from_end"] == pytest.approx(-0.6)
    assert r["matched"][0]["delay_from_start"] == pytest.approx(0.4)


def test_window_overlap_rule():
    ev = event()
    assert len(match([(11.9, YES, 0.9)], ev)["matched"]) == 1     # window [10.9, 11.9] overlaps
    assert len(match([(12.0, YES, 0.9)], ev)["matched"]) == 0     # window [11, 12] does not
    assert len(match([(10.0, YES, 0.9)], ev)["matched"]) == 0     # window ends at the onset


def test_wrong_class_and_spurious():
    r = match([(10.5, NO, 0.9), (30.0, YES, 0.9)], event())
    assert [u["kind"] for u in r["unmatched"]] == ["wrong_class", "spurious"]
    assert r["matched"] == []


def test_two_events_same_class_one_to_one():
    ev = pd.DataFrame({"label": [YES, YES], "start": [10.0, 12.0], "end": [11.0, 13.0]})
    r = match([(11.5, YES, 0.9), (12.5, YES, 0.9)], ev)
    assert sorted(m["event"] for m in r["matched"]) == [0, 1]


def test_three_false_triggers_in_90_minutes_is_two_per_hour():
    assert false_activations_per_hour(3, 90 * 60) == pytest.approx(2.0)


def test_threshold_and_non_command_top_class():
    times, probs = one_hot_probs([1.0, 2.0], YES, p=0.4)
    assert triggers(times, probs, threshold=0.5, cooldown=0) == []
    times, probs = one_hot_probs([1.0], C.LABELS.index(C.UNKNOWN), p=0.99)
    assert triggers(times, probs, threshold=0.1, cooldown=0) == []


def test_smoothing_is_causal_mean():
    p = np.zeros((4, C.N_CLASSES))
    p[:, YES] = [0, 1, 1, 0]
    s = smooth_probs(p, 2)[:, YES]
    np.testing.assert_allclose(s, [0, 0.5, 1, 0.5])


class _Echo(torch.nn.Module):
    """'Model' whose logit for class 0 is the last sample of the window."""

    def forward(self, x):
        out = torch.zeros(len(x), C.N_CLASSES)
        out[:, 0] = x[:, -1] * 100
        return out


def test_posterior_windows_end_at_reported_time():
    audio = np.zeros(3 * C.SR, np.float32)
    audio[int(1.5 * C.SR) - 1] = 1.0             # last sample of the window ending at 1.5 s
    times, probs = posteriors(_Echo(), audio, stride=0.25)
    np.testing.assert_allclose(times, [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0])
    assert probs[:, 0].argmax() == 2
