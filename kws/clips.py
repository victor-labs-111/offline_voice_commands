"""Clip-level datasets: training sampler with augmentation, and the fixed
val/test clip sets (official lists + silence cut from that partition's noise)."""
import numpy as np
import pandas as pd
import torch

from . import config as C
from .data import load_cache, load_noise, silence_clips

SIL = C.LABELS.index(C.SILENCE)
UNK = C.LABELS.index(C.UNKNOWN)


def eval_set(split, seed=C.SEED):
    """All clips of the split plus 10% silence clips. Returns (meta, audio)
    with audio float32 (N, 16000)."""
    meta, audio = load_cache(split)
    rng = np.random.default_rng(seed + {"train": 0, "val": 1, "test": 2}[split])
    n_sil = int(round(C.SILENCE_EVAL_FRACTION * len(meta)))
    sil = silence_clips(load_noise(split), n_sil, rng)
    sil_meta = pd.DataFrame({"path": [f"{C.SILENCE}/{split}_{i:04d}" for i in range(n_sil)],
                             "word": C.SILENCE, "split": split, "speaker": "", "label": SIL})
    meta = pd.concat([meta, sil_meta], ignore_index=True)
    audio = np.concatenate([np.asarray(audio, np.float32) / 32768, sil])
    return meta, audio


class TrainSampler:
    """One epoch = every command clip + a fresh random draw of unknown clips
    + generated silence. Augmentation: time shift and background noise from
    the training noise files only."""

    def __init__(self, seed=C.SEED):
        self.meta, self.audio = load_cache("train")
        self.noise = load_noise("train")
        self.rng = np.random.default_rng(seed)
        self.cmd_idx = np.flatnonzero(self.meta.label.values < len(C.COMMANDS))
        self.unk_idx = np.flatnonzero(self.meta.label.values == UNK)

    def epoch(self):
        unk = self.rng.choice(self.unk_idx, C.UNKNOWN_PER_EPOCH, replace=False)
        idx = np.concatenate([self.cmd_idx, unk, np.full(C.SILENCE_PER_EPOCH, -1)])
        return self.rng.permutation(idx)

    def _noise(self, n):
        out = np.empty((n, C.CLIP), np.float32)
        for i in range(n):
            src = self.noise[self.rng.integers(len(self.noise))]
            s = self.rng.integers(0, len(src) - C.CLIP)
            out[i] = src[s:s + C.CLIP]
        return out

    def batch(self, idx):
        n = len(idx)
        x = np.zeros((n, C.CLIP), np.float32)
        y = np.empty(n, np.int64)
        speech = idx >= 0
        x[speech] = np.asarray(self.audio[idx[speech]], np.float32) / 32768
        y[speech] = self.meta.label.values[idx[speech]]
        y[~speech] = SIL
        x[~speech] = silence_clips(self.noise, int((~speech).sum()), self.rng)
        # time shift up to +-100 ms
        for i in np.flatnonzero(speech):
            k = int(self.rng.integers(-1600, 1601))
            if k > 0:
                x[i] = np.concatenate([np.zeros(k, np.float32), x[i, :-k]])
            elif k < 0:
                x[i] = np.concatenate([x[i, -k:], np.zeros(-k, np.float32)])
        # background noise on 80% of speech clips
        mix = speech & (self.rng.random(n) < 0.8)
        x[mix] += self._noise(int(mix.sum())) * self.rng.uniform(0, 0.1, (int(mix.sum()), 1)).astype(np.float32)
        return torch.from_numpy(np.clip(x, -1, 1)), torch.from_numpy(y)


@torch.inference_mode()
def predict_proba(model, audio, batch=512):
    model.eval()
    out = []
    for i in range(0, len(audio), batch):
        out.append(torch.softmax(model(torch.as_tensor(audio[i:i + batch])), 1).numpy())
    return np.concatenate(out)
