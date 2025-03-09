"""Clip-level scores for the baseline and the CNN on val and test.

    python eval_clips.py

Writes results/clip_scores.json, results/per_class_test.csv,
results/confusion_test.csv.
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from kws import config as C
from kws.clips import eval_set, predict_proba
from kws.metrics import macro_f1, speaker_bootstrap
from kws.model import spectral_stats
from tune_on_val import load_model


def baseline_predict(audio):
    b = np.load(C.MODELS / "baseline.npz")
    z = (spectral_stats(audio) - b["mean"]) / b["scale"]
    return (z @ b["coef"].T + b["intercept"]).argmax(1)


def main():
    torch.set_num_threads(2)
    model = load_model()
    out = {}
    for split in ("val", "test"):
        meta, audio = eval_set(split)
        y = meta.label.values
        preds = {"baseline": baseline_predict(audio), "cnn": predict_proba(model, audio).argmax(1)}
        out[split] = {"clips": len(y), "speakers": int(meta.speaker[meta.speaker != ""].nunique()),
                      "per_label": {C.LABELS[k]: int(v) for k, v in pd.Series(y).value_counts().sort_index().items()}}
        for name, p in preds.items():
            out[split][name] = {"macro_f1": macro_f1(y, p), "accuracy": float((p == y).mean())}
            if split == "test":
                out[split][name]["macro_f1_ci"] = speaker_bootstrap(meta.speaker.fillna("").values,
                                                                    lambda i: macro_f1(y[i], p[i]))
        if split == "test":
            p = preds["cnn"]
            pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=np.arange(C.N_CLASSES), zero_division=0)
            pd.DataFrame({"label": C.LABELS, "support": sup, "precision": pr, "recall": rc, "f1": f1}).to_csv(
                C.RESULTS / "per_class_test.csv", index=False, float_format="%.4f")
            pd.DataFrame(confusion_matrix(y, p, labels=np.arange(C.N_CLASSES)), index=C.LABELS,
                         columns=C.LABELS).to_csv(C.RESULTS / "confusion_test.csv")
        print(split, json.dumps({k: v for k, v in out[split].items() if k != "per_label"}))
    with open(C.RESULTS / "clip_scores.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
