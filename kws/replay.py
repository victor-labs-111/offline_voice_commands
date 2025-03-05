"""Continuous replay streams built from one partition's speakers and
background recordings.

A stream is a noise bed (chunks of that partition's noise files at a random
SNR, some near-silent) with 1 s clips added at random gaps:
  mixed         commands and unknown words, 50/50
  command_free  unknown words only (for false activations per hour)

build_manifest() decides everything (which clip / noise chunk goes where, at
what gain) and the manifest is saved as csv; render() turns a manifest back
into audio, so the replay is documented and can be rebuilt exactly.
"""
import numpy as np
import pandas as pd

from . import config as C
from .data import load_cache, load_noise

REF_SPEECH_RMS = 0.09        # median RMS of the loud part of a clip (measured on val)
SNR_DB = (10.0, 30.0)
QUIET_CHUNK_P = 0.15
CHUNK_S = (5.0, 15.0)
GAP_S = (1.0, 3.0)


def build_manifest(split, kind, minutes, seed, exclude=()):
    assert kind in ("mixed", "command_free")
    rng = np.random.default_rng(seed)
    meta, _ = load_cache(split)
    meta = meta[~meta.path.isin(set(exclude))]   # e.g. clips already used in the other stream
    n_total = int(minutes * 60 * C.SR)
    noise_len = [len(x) for x in load_noise(split)]

    rows = []
    t = 0
    while t < n_total:
        n = min(int(rng.uniform(*CHUNK_S) * C.SR), n_total - t)
        f = int(rng.integers(len(noise_len)))
        if rng.random() < QUIET_CHUNK_P:
            rms = 0.0005
        else:
            rms = REF_SPEECH_RMS * 10 ** (-rng.uniform(*SNR_DB) / 20)
        rows.append({"type": "noise", "source": C.NOISE_FILES[split][f], "src_offset": int(rng.integers(noise_len[f])),
                     "start": t, "length": n, "target_rms": rms})
        t += n

    cmd = meta[meta.label < len(C.COMMANDS)].sample(frac=1, random_state=seed)
    unk = meta[meta.label == C.LABELS.index(C.UNKNOWN)].sample(frac=1, random_state=seed + 1)
    ci = ui = 0
    t = int(rng.uniform(0.5, 1.5) * C.SR)
    while t + C.CLIP <= n_total:
        if kind == "mixed" and rng.random() < 0.5:
            r = cmd.iloc[ci % len(cmd)]
            ci += 1
        else:
            r = unk.iloc[ui % len(unk)]
            ui += 1
        rows.append({"type": "clip", "source": r.path, "word": r.word, "label": int(r.label),
                     "speaker": r.speaker, "start": t, "length": C.CLIP, "gain": 1.0})
        t += C.CLIP + int(rng.uniform(*GAP_S) * C.SR)
    m = pd.DataFrame(rows)
    m.attrs["n_samples"] = n_total
    if ci > len(cmd) or ui > len(unk):
        raise ValueError("stream needs more clips than the split has; clips would repeat")
    return m


def render(manifest, split, n_samples=None):
    meta, audio = load_cache(split)
    row_of = dict(zip(meta.path, range(len(meta))))
    noise = load_noise(split)
    by_name = dict(zip(C.NOISE_FILES[split], noise))
    n = n_samples or int((manifest.start + manifest.length).max())
    out = np.zeros(n, np.float32)
    for r in manifest.itertuples():
        if r.type == "noise":
            src = by_name[r.source]
            # src_offset is NaN for clip rows, so it comes back from the csv as float
            idx = (int(r.src_offset) + np.arange(r.length)) % len(src)   # wrap around the recording
            seg = src[idx]
            seg = seg / (np.sqrt((seg ** 2).mean()) + 1e-12) * r.target_rms
            out[r.start:r.start + r.length] += seg
        else:
            out[r.start:r.start + r.length] += np.asarray(audio[row_of[r.source]], np.float32) / 32768 * r.gain
    return np.clip(out, -1, 1)


def events(manifest):
    """Command events = command clips; time in seconds, clip bounds."""
    e = manifest[(manifest.type == "clip") & (manifest.label < len(C.COMMANDS))]
    return pd.DataFrame({"label": e.label.astype(int).values, "word": e.word.values, "speaker": e.speaker.values,
                         "start": e.start.values / C.SR, "end": (e.start + e.length).values / C.SR})
