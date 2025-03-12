"""CPU cost of one streaming step (log-mel of the last 1 s + CNN), batch 1,
timed on its own - separate from the event delay, which comes from the
replay timestamps.

    python measure_latency.py

Writes results/latency.json.
"""
import json
import os
import platform
import resource
import time

import numpy as np
import psutil
import torch

from kws import config as C
from kws.model import KWSNet, n_params

N_WARMUP, N_STEPS = 100, 2000


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


@torch.inference_mode()
def time_steps(model, threads, stride):
    torch.set_num_threads(threads)
    rng = np.random.default_rng(0)
    buf = torch.zeros(1, C.CLIP)
    hop = int(stride * C.SR)
    ts = []
    for i in range(N_WARMUP + N_STEPS):
        new = torch.from_numpy(rng.standard_normal(hop).astype(np.float32) * 0.05)
        t0 = time.perf_counter()
        buf = torch.cat([buf[:, hop:], new[None]], 1)   # ring buffer update
        p = torch.softmax(model(buf), 1)
        _ = int(p.argmax())
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts[N_WARMUP:]) * 1000
    return {"threads": threads, "steps": N_STEPS,
            "ms": {q: float(np.percentile(ts, int(q[1:]))) for q in ("p50", "p90", "p99")} | {"max": float(ts.max())},
            "real_time_factor_p99": float(np.percentile(ts, 99) / 1000 / stride)}


def main():
    op = json.load(open(C.RESULTS / "operating_point.json"))
    proc = psutil.Process(os.getpid())
    rss0 = proc.memory_info().rss
    model = KWSNet()
    model.load_state_dict(torch.load(C.MODELS / "kws_cnn.pt", weights_only=True))
    model.eval()
    rss1 = proc.memory_info().rss
    res = {
        "hardware": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "machine": platform.machine(),
                     "python": platform.python_version(), "torch": torch.__version__},
        "model": {"parameters": n_params(model),
                  "file_bytes": os.path.getsize(C.MODELS / "kws_cnn.pt")},
        "stride_s": op["stride"],
        "timing": [time_steps(model, th, op["stride"]) for th in (1, 2)],
    }
    res["memory_mb"] = {
        "rss_after_imports": rss0 / 2**20,
        "rss_after_model_load": rss1 / 2**20,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "note": "process RSS includes the python interpreter and torch libraries; the model itself is the file size",
    }
    with open(C.RESULTS / "latency.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
