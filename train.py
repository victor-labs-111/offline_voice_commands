"""Train the CNN, keep the epoch with the best val macro-F1.

    python train.py
"""
import time

import numpy as np
import pandas as pd
import torch

from kws import config as C
from kws.clips import TrainSampler, eval_set, predict_proba
from kws.metrics import macro_f1
from kws.model import KWSNet, LogMel, n_params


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


def main():
    torch.manual_seed(C.SEED)
    torch.set_num_threads(2)
    C.MODELS.mkdir(exist_ok=True)
    C.RESULTS.mkdir(exist_ok=True)
    sampler = TrainSampler()
    vmeta, vaudio = eval_set("val")
    vy = vmeta.label.values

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
