"""Streaming detection on a replay and event-level scoring.

Detector: a 1 s window ending at time t, moved by `stride`; the model's
posteriors are averaged over the last `smooth` windows; a trigger fires when
the top class is a command with probability >= threshold, unless another
trigger fired less than `cooldown` seconds before.

Matching: a detection at time t can match an event [start, end] of the same
class if the detection window overlaps it (start < t < end + 1 s). Each
event is matched at most once (first detection wins); every other detection
is unmatched and counts as a false activation, including repeated detections
of an already-matched event ("duplicates").
"""
import numpy as np
import torch

from . import config as C

WIN = 1.0


@torch.inference_mode()
def posteriors(model, audio, stride, batch=256):
    """Window end times (s) and softmax posteriors for every stride step."""
    model.eval()
    hop = int(round(stride * C.SR))
    ends = np.arange(C.CLIP, len(audio) + 1, hop)
    view = np.lib.stride_tricks.sliding_window_view(audio, C.CLIP)
    out = []
    for i in range(0, len(ends), batch):
        e = ends[i:i + batch]
        x = torch.from_numpy(np.ascontiguousarray(view[e - C.CLIP]))
        out.append(torch.softmax(model(x), 1).numpy())
    return ends / C.SR, np.concatenate(out)


def smooth_probs(probs, k):
    if k <= 1:
        return probs
    c = np.cumsum(np.vstack([np.zeros((1, probs.shape[1])), probs]), 0)
    out = np.empty_like(probs)
    for i in range(len(probs)):
        lo = max(0, i + 1 - k)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def triggers(times, probs, threshold, cooldown, smooth=1):
    """Returns a list of (time, label, prob)."""
    p = smooth_probs(probs, smooth)
    top = p.argmax(1)
    out, last = [], -np.inf
    for t, c, row in zip(times, top, p):
        if c < len(C.COMMANDS) and row[c] >= threshold and t - last >= cooldown:
            out.append((float(t), int(c), float(row[c])))
            last = t
    return out


def match(dets, events):
    """One-to-one matching of detections to same-class events.

    events: DataFrame with label, start, end (s). Returns a dict with the
    matched pairs and every unmatched detection labelled as 'duplicate'
    (same class as an event its window overlaps, which was already matched),
    'wrong_class' (overlaps a different-class event only) or 'spurious'."""
    ev = events.reset_index(drop=True)
    matched_by = np.full(len(ev), -1)
    pairs, unmatched = [], []
    starts, ends, labels = ev.start.values, ev.end.values, ev.label.values
    for j, (t, c, p) in enumerate(sorted(dets)):
        overlap = (starts < t) & (t < ends + WIN)
        cand = np.flatnonzero(overlap & (labels == c) & (matched_by < 0))
        if len(cand):
            i = cand[0]
            matched_by[i] = j
            pairs.append({"event": int(i), "time": t, "label": c, "prob": p,
                          "delay_from_end": t - ends[i], "delay_from_start": t - starts[i]})
        else:
            kind = ("duplicate" if (overlap & (labels == c)).any()
                    else "wrong_class" if overlap.any() else "spurious")
            unmatched.append({"time": t, "label": c, "prob": p, "kind": kind})
    return {"n_events": len(ev), "matched": pairs, "unmatched": unmatched, "matched_by": matched_by}


def false_activations_per_hour(n_unmatched, seconds):
    return n_unmatched / (seconds / 3600)
