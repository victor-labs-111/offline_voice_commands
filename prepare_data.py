"""Decode every clip once into cache/<split>_audio.npy (int16, N x 16000) and
check the split assumptions.

    python prepare_data.py
"""
import json

import numpy as np

from kws import config as C
from kws.data import fix_length, list_clips, read_wav


def main():
    clips = list_clips()
    # speakers must not cross partitions (the official lists hash by speaker)
    spk = {s: set(d.speaker) for s, d in clips.groupby("split")}
    overlap = {f"{a}&{b}": len(spk[a] & spk[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    assert not any(overlap.values()), overlap
    noise = [f for fs in C.NOISE_FILES.values() for f in fs]
    assert len(noise) == len(set(noise)), "a noise file is in two partitions"

    C.CACHE.mkdir(exist_ok=True)
    summary = {"speaker_overlap": overlap, "splits": {}}
    for split, d in clips.groupby("split"):
        d = d.reset_index(drop=True)
        audio = np.lib.format.open_memmap(C.CACHE / f"{split}_audio.npy", mode="w+", dtype=np.int16,
                                          shape=(len(d), C.CLIP))
        short = 0
        for i, p in enumerate(d.path):
            x = read_wav(C.DATA_DIR / p)
            short += len(x) < C.CLIP
            audio[i] = fix_length(x)
        audio.flush()
        d.to_csv(C.CACHE / f"{split}_meta.csv", index=False)
        summary["splits"][split] = {
            "clips": len(d), "speakers": int(d.speaker.nunique()), "shorter_than_1s": int(short),
            "per_label": {C.LABELS[k]: int(v) for k, v in d.label.value_counts().sort_index().items()},
            "noise_files": C.NOISE_FILES[split],
        }
        print(split, summary["splits"][split])

    C.RESULTS.mkdir(exist_ok=True)
    with open(C.RESULTS / "data_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
