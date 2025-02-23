import numpy as np
from sklearn.metrics import f1_score

from . import config as C


def macro_f1(y, p):
    return float(f1_score(y, p, labels=np.arange(C.N_CLASSES), average="macro", zero_division=0))
