"""Train the spectral baseline and the CNN; pick the CNN epoch on val clips.

    python train.py

Writes models/baseline.npz, models/kws_cnn.pt, results/train_log.csv,
results/baseline_val.json.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kws import config as C
from kws.clips import TrainSampler, eval_set, predict_proba
from kws.metrics import macro_f1
from kws.model import KWSNet, LogMel, n_params, spectral_stats


def fit_input_norm(model, sampler, n_batches=20):
    """Per-band mean / std of the log-mel input over a few training batches."""
    front = LogMel()
    feats = []
    with torch.inference_mode():
        idx = sampler.epoch()
        for b in range(n_batches):
            x, _ = sampler.batch(idx[b * C.BATCH:(b + 1) * C.BATCH])
            feats.append(front(x))
    f = torch.cat(feats)
    model.mu.copy_(f.mean(dim=(0, 3), keepdim=True)[0:1])
    model.sd.copy_(f.std(dim=(0, 3), keepdim=True)[0:1])


def baseline(sampler, val_audio, val_y):
    """Logistic regression on per-band log-mel mean / std, trained on one
    augmented epoch."""
    idx = sampler.epoch()
    xs, ys = [], []
    for b in range(0, len(idx), 1024):
        x, y = sampler.batch(idx[b:b + 1024])
        xs.append(spectral_stats(x.numpy()))
        ys.append(y.numpy())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    clf.fit(np.concatenate(xs), np.concatenate(ys))
    pred = clf.predict(spectral_stats(val_audio))
    sc = clf.named_steps["standardscaler"]
    lr = clf.named_steps["logisticregression"]
    np.savez(C.MODELS / "baseline.npz", mean=sc.mean_, scale=sc.scale_, coef=lr.coef_, intercept=lr.intercept_)
    return {"val_macro_f1": macro_f1(val_y, pred), "val_acc": float((pred == val_y).mean()),
            "train_clips": int(len(idx))}


def main():
    torch.manual_seed(C.SEED)
    torch.set_num_threads(2)
    C.MODELS.mkdir(exist_ok=True)
    C.RESULTS.mkdir(exist_ok=True)
    sampler = TrainSampler()
    vmeta, vaudio = eval_set("val")
    vy = vmeta.label.values

    t0 = time.time()
    b = baseline(TrainSampler(seed=C.SEED + 100), vaudio, vy)
    b["seconds"] = round(time.time() - t0)
    print("baseline", b)
    with open(C.RESULTS / "baseline_val.json", "w") as f:
        json.dump(b, f, indent=2)

    model = KWSNet()
    fit_input_norm(model, sampler)
    print("params", n_params(model))
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, C.EPOCHS)
    loss_fn = torch.nn.CrossEntropyLoss()
    log, best = [], -1
    for ep in range(1, C.EPOCHS + 1):
        model.train()
        t0 = time.time()
        idx = sampler.epoch()
        tot, n = 0.0, 0
        for b0 in range(0, len(idx), C.BATCH):
            x, y = sampler.batch(idx[b0:b0 + C.BATCH])
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        pred = predict_proba(model, vaudio).argmax(1)
        row = {"epoch": ep, "train_loss": tot / n, "val_macro_f1": macro_f1(vy, pred),
               "val_acc": float((pred == vy).mean()), "seconds": round(time.time() - t0)}
        log.append(row)
        print(row, flush=True)
        if row["val_macro_f1"] > best:
            best = row["val_macro_f1"]
            torch.save(model.state_dict(), C.MODELS / "kws_cnn.pt")
    pd.DataFrame(log).to_csv(C.RESULTS / "train_log.csv", index=False, float_format="%.4f")
    print("best val macro-F1", best)


if __name__ == "__main__":
    main()
