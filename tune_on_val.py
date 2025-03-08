"""Choose stride, smoothing, threshold and cooldown on the VAL replays.

    python tune_on_val.py

Rule: highest event recall on val/mixed with at most MAX_FA_PER_HOUR false
activations per hour on val/command_free AND at most MAX_MIXED_FA_PER_HOUR
unmatched detections per hour on val/mixed (duplicates and wrong-class
triggers only show up there); ties -> lower median delay.
Writes results/val_grid.csv and results/operating_point.json.
"""
import itertools
import json

import numpy as np
import pandas as pd
import torch

from kws import config as C
from kws.detect import match, posteriors, triggers
from kws.model import KWSNet
from kws.replay import events, render

STRIDES = (0.1, 0.25, 0.5)
SMOOTH = (1, 3)
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
COOLDOWNS = (0.5, 1.0, 1.5)
MAX_FA_PER_HOUR = 1.0
MAX_MIXED_FA_PER_HOUR = 10.0


def load_model():
    m = KWSNet()
    m.load_state_dict(torch.load(C.MODELS / "kws_cnn.pt", weights_only=True))
    return m.eval()


def stream(split, kind):
    man = pd.read_csv(C.REPLAYS / f"{split}_{kind}.csv")
    audio = render(man, split)
    return audio, events(man), len(audio) / C.SR


def score(mixed_post, cf_post, ev, mixed_s, cf_s, thr, cd, k):
    dm = triggers(*mixed_post, thr, cd, k)
    r = match(dm, ev)
    dc = triggers(*cf_post, thr, cd, k)
    delays = [p["delay_from_end"] for p in r["matched"]]
    return {
        "recall": len(r["matched"]) / r["n_events"],
        "fa_per_hour_command_free": len(dc) / (cf_s / 3600),
        "fa_per_hour_mixed": len(r["unmatched"]) / (mixed_s / 3600),
        "duplicates_mixed": sum(u["kind"] == "duplicate" for u in r["unmatched"]),
        "median_delay_from_end": float(np.median(delays)) if delays else np.nan,
    }


def main():
    torch.set_num_threads(2)
    model = load_model()
    mixed, ev, mixed_s = stream("val", "mixed")
    cf, _, cf_s = stream("val", "command_free")
    rows = []
    for stride in STRIDES:
        mp = posteriors(model, mixed, stride)
        cp = posteriors(model, cf, stride)
        for k, thr, cd in itertools.product(SMOOTH, THRESHOLDS, COOLDOWNS):
            rows.append({"stride": stride, "smooth": k, "threshold": thr, "cooldown": cd,
                         **score(mp, cp, ev, mixed_s, cf_s, thr, cd, k)})
        print("stride", stride, "done", flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(C.RESULTS / "val_grid.csv", index=False, float_format="%.4f")

    ok = grid[(grid.fa_per_hour_command_free <= MAX_FA_PER_HOUR) & (grid.fa_per_hour_mixed <= MAX_MIXED_FA_PER_HOUR)]
    best = ok.sort_values(["recall", "median_delay_from_end"], ascending=[False, True]).iloc[0]
    op = {k: float(v) for k, v in best.items()}
    op["smooth"] = int(op["smooth"])
    op["duplicates_mixed"] = int(op["duplicates_mixed"])
    op.update({"rule": f"max val recall with command-free FA/h <= {MAX_FA_PER_HOUR} "
                       f"and mixed unmatched/h <= {MAX_MIXED_FA_PER_HOUR}",
               "val_hours": {"mixed": mixed_s / 3600, "command_free": cf_s / 3600}, "val_events": len(ev)})
    with open(C.RESULTS / "operating_point.json", "w") as f:
        json.dump(op, f, indent=2)
    print(json.dumps(op, indent=2))


if __name__ == "__main__":
    main()
