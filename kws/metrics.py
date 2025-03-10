import numpy as np
from scipy.stats import chi2
from sklearn.metrics import f1_score

from . import config as C


def macro_f1(y, p):
    return float(f1_score(y, p, labels=np.arange(C.N_CLASSES), average="macro", zero_division=0))


def speaker_bootstrap(speakers, stat, n_boot=1000, seed=0):
    """Percentile 95% interval, resampling speakers with replacement.
    Rows with an empty speaker (generated silence) are resampled as their
    own units. stat(index_array) -> float."""
    rng = np.random.default_rng(seed)
    speakers = np.asarray(speakers)
    units = {}
    for i, s in enumerate(speakers):
        units.setdefault(s if s else f"_row{i}", []).append(i)
    groups = [np.array(v) for v in units.values()]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(stat(np.concatenate([groups[j] for j in pick])))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"lo": float(lo), "hi": float(hi), "units": len(groups)}


def poisson_rate_ci(count, hours, alpha=0.05):
    """Exact (Garwood) interval for a rate per hour."""
    lo = 0.0 if count == 0 else chi2.ppf(alpha / 2, 2 * count) / 2
    hi = chi2.ppf(1 - alpha / 2, 2 * count + 2) / 2
    return {"rate": count / hours, "lo": lo / hours, "hi": hi / hours, "count": int(count), "hours": hours}
