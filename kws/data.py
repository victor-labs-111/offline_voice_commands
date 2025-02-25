"""Speech Commands v0.02: official split lists, speakers, decoded-audio cache,
background noise per partition."""
import warnings

import numpy as np
import pandas as pd
from scipy.io import wavfile

from . import config as C


def speaker_of(path):
    # <word>/<speaker hash>_nohash_<n>.wav
    return path.split("/")[1].split("_nohash_")[0]


def list_clips(data_dir=C.DATA_DIR):
    """All clips with the official split (validation_list / testing_list,
    everything else is train)."""
    val = set((data_dir / "validation_list.txt").read_text().split())
    test = set((data_dir / "testing_list.txt").read_text().split())
    rows = []
    for d in sorted(p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for f in sorted(d.glob("*.wav")):
            path = f"{d.name}/{f.name}"
            split = "val" if path in val else "test" if path in test else "train"
            rows.append((path, d.name, split))
    df = pd.DataFrame(rows, columns=["path", "word", "split"])
    df["speaker"] = df.path.map(speaker_of)
    df["label"] = df.word.map(lambda w: C.LABELS.index(w) if w in C.COMMANDS else C.LABELS.index(C.UNKNOWN))
    return df


def read_wav(path):
    with warnings.catch_warnings():
        # some noise files carry an extra (non-data) chunk, harmless
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        sr, x = wavfile.read(path)
    assert sr == C.SR, (path, sr)
    assert x.dtype == np.int16 and x.ndim == 1, path
    return x


def fix_length(x, n=C.CLIP):
    """Pad short clips with zeros at the end (about 10% are shorter than 1 s)."""
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def load_cache(split):
    meta = pd.read_csv(C.CACHE / f"{split}_meta.csv")
    audio = np.load(C.CACHE / f"{split}_audio.npy", mmap_mode="r")
    assert len(meta) == len(audio)
    return meta, audio


def load_noise(split, data_dir=C.DATA_DIR):
    """Background recordings for one partition, as float32 in [-1, 1]."""
    return [read_wav(data_dir / "_background_noise_" / f).astype(np.float32) / 32768 for f in C.NOISE_FILES[split]]


def silence_clips(noise, n, rng):
    """1 s crops of background noise at a random level; 10% digital silence."""
    out = np.zeros((n, C.CLIP), np.float32)
    for i in range(n):
        if rng.random() < 0.1:
            continue
        src = noise[rng.integers(len(noise))]
        s = rng.integers(0, len(src) - C.CLIP)
        out[i] = src[s:s + C.CLIP] * rng.uniform(0.0, 1.0)
    return out
