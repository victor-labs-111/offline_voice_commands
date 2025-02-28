"""Build the val and test replay manifests (committed) and check isolation.

    python make_replays.py

replays/<split>_<kind>.csv   every noise chunk and clip with its position and gain
results/replay_summary.json  durations, event counts, speakers, noise files
"""
import json

import pandas as pd

from kws import config as C
from kws.data import load_cache
from kws.replay import build_manifest, events

PLAN = {  # minutes of audio per stream
    "val": {"mixed": 30, "command_free": 120},
    "test": {"mixed": 30, "command_free": 120},
}


def main():
    C.REPLAYS.mkdir(exist_ok=True)
    summary = {}
    for k, (split, kinds) in enumerate(PLAN.items()):
        meta, _ = load_cache(split)
        split_speakers = set(meta.speaker)
        used = []
        for j, (kind, minutes) in enumerate(kinds.items()):
            m = build_manifest(split, kind, minutes, seed=C.SEED + 10 * k + j, exclude=used)
            clips = m[m.type == "clip"]
            used += list(clips.source)
            # isolation: only this partition's speakers and noise files
            assert set(clips.speaker) <= split_speakers
            assert set(m[m.type == "noise"].source) <= set(C.NOISE_FILES[split])
            m.to_csv(C.REPLAYS / f"{split}_{kind}.csv", index=False)
            ev = events(m)
            summary[f"{split}/{kind}"] = {
                "minutes": minutes, "hours": minutes / 60, "clips": len(clips), "command_events": len(ev),
                "unknown_clips": int((clips.label == C.LABELS.index(C.UNKNOWN)).sum()),
                "speakers": int(clips.speaker.nunique()), "noise_files": sorted(set(m[m.type == "noise"].source)),
                "events_per_command": {C.LABELS[c]: int(n) for c, n in ev.label.value_counts().sort_index().items()},
            }
            print(split, kind, summary[f"{split}/{kind}"])
        assert len(used) == len(set(used)), "a clip is used twice"
    with open(C.RESULTS / "replay_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
