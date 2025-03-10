"""Event-level evaluation on the TEST replays at the operating point frozen
on val (run once, after tune_on_val.py).

    python eval_replay.py

Writes results/test_replay.json, results/test_detections.csv,
results/test_threshold_sweep.csv (same stride/smoothing/cooldown, other
thresholds, for the trade-off plot only) and results/recall_vs_fa.png.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from kws import config as C
from kws.detect import match, posteriors, triggers
from kws.metrics import poisson_rate_ci, speaker_bootstrap
from tune_on_val import THRESHOLDS, load_model, stream


def main():
    torch.set_num_threads(2)
    op = json.load(open(C.RESULTS / "operating_point.json"))
    model = load_model()
    mixed, ev, mixed_s = stream("test", "mixed")
    cf, _, cf_s = stream("test", "command_free")
    mp = posteriors(model, mixed, op["stride"])
    cp = posteriors(model, cf, op["stride"])

    dm = triggers(*mp, op["threshold"], op["cooldown"], op["smooth"])
    r = match(dm, ev)
    dc = triggers(*cp, op["threshold"], op["cooldown"], op["smooth"])

    hit = r["matched_by"] >= 0
    rec_ci = speaker_bootstrap(ev.speaker.values, lambda i: hit[i].mean())
    delays = np.array([p["delay_from_end"] for p in r["matched"]])
    onset = np.array([p["delay_from_start"] for p in r["matched"]])
    kinds = pd.Series([u["kind"] for u in r["unmatched"]]).value_counts().to_dict()
    per_class = (ev.assign(hit=hit).groupby("word").hit.agg(["sum", "size"])
                 .rename(columns={"sum": "detected", "size": "events"}))
    out = {
        "operating_point": {k: op[k] for k in ("stride", "smooth", "threshold", "cooldown")},
        "audio_hours": {"mixed": mixed_s / 3600, "command_free": cf_s / 3600},
        "events": len(ev),
        "event_recall": float(hit.mean()), "event_recall_ci": rec_ci,
        "false_activations": {
            "command_free": poisson_rate_ci(len(dc), cf_s / 3600),
            "mixed_unmatched": poisson_rate_ci(len(r["unmatched"]), mixed_s / 3600),
            "mixed_unmatched_by_kind": kinds,
        },
        "delay_from_clip_end_s": {q: float(np.percentile(delays, int(q[1:]))) for q in ("p10", "p50", "p90")},
        "delay_from_clip_start_s": {q: float(np.percentile(onset, int(q[1:]))) for q in ("p10", "p50", "p90")},
        "per_command": per_class.assign(recall=per_class.detected / per_class.events).reset_index().to_dict(orient="records"),
    }
    with open(C.RESULTS / "test_replay.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    rows = [{"stream": "mixed", "time": t, "label": C.LABELS[c], "prob": p} for t, c, p in dm]
    rows += [{"stream": "command_free", "time": t, "label": C.LABELS[c], "prob": p} for t, c, p in dc]
    pd.DataFrame(rows).to_csv(C.RESULTS / "test_detections.csv", index=False, float_format="%.4f")

    sweep = []
    for thr in THRESHOLDS:
        a = match(triggers(*mp, thr, op["cooldown"], op["smooth"]), ev)
        b = triggers(*cp, thr, op["cooldown"], op["smooth"])
        sweep.append({"threshold": thr, "recall": len(a["matched"]) / a["n_events"],
                      "fa_per_hour_command_free": len(b) / (cf_s / 3600)})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(C.RESULTS / "test_threshold_sweep.csv", index=False, float_format="%.4f")
    val = pd.read_csv(C.RESULTS / "val_grid.csv")
    val = val[(val.stride == op["stride"]) & (val.smooth == op["smooth"]) & (val.cooldown == op["cooldown"])]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(val.fa_per_hour_command_free, val.recall, "o-", label="val")
    ax.plot(sweep.fa_per_hour_command_free, sweep.recall, "s-", label="test")
    ax.plot(out["false_activations"]["command_free"]["rate"], out["event_recall"], "k*", ms=12, label="frozen point on test")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("false activations per hour (command-free replay)")
    ax.set_ylabel("event recall (mixed replay)")
    ax.set_title(f"stride {op['stride']}s, smooth {op['smooth']}, cooldown {op['cooldown']}s; thresholds {THRESHOLDS[0]}-{THRESHOLDS[-1]}", fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.RESULTS / "recall_vs_fa.png", dpi=130)
    print(json.dumps({k: v for k, v in out.items() if k != "per_command"}, indent=2, default=float))


if __name__ == "__main__":
    main()
