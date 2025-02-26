"""Log-mel front end + compact CNN, and the spectral-statistics baseline."""
import numpy as np
import torch
import torch.nn as nn
import torchaudio

from . import config as C


class LogMel(nn.Module):
    """waveform (B, 16000) float in [-1, 1] -> (B, 1, 40, 101) log-mel"""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=C.SR, n_fft=C.N_FFT, hop_length=C.HOP, n_mels=C.N_MELS)

    def forward(self, x):
        return torch.log(self.mel(x) + 1e-6).unsqueeze(1)


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())


class KWSNet(nn.Module):
    """Small CNN, ~94k parameters. Includes the front end, so the saved model
    takes raw 1 s waveforms."""

    def __init__(self, n_classes=C.N_CLASSES):
        super().__init__()
        self.front = LogMel()
        # per-band normalisation of the log-mel input, fitted on training data
        self.register_buffer("mu", torch.zeros(1, 1, C.N_MELS, 1))
        self.register_buffer("sd", torch.ones(1, 1, C.N_MELS, 1))
        self.body = nn.Sequential(
            conv_block(1, 32), nn.MaxPool2d(2),
            conv_block(32, 64), nn.MaxPool2d(2),
            conv_block(64, 64), nn.MaxPool2d(2),
            conv_block(64, 64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, wav):
        f = (self.front(wav) - self.mu) / self.sd
        return self.body(f)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.inference_mode()
def spectral_stats(wav, batch=2048):
    """Baseline features: mean and std of each log-mel band over time (80 values)."""
    front = LogMel()
    out = []
    for i in range(0, len(wav), batch):
        f = front(torch.as_tensor(np.asarray(wav[i:i + batch], np.float32))).squeeze(1)
        out.append(torch.cat([f.mean(-1), f.std(-1)], 1).numpy())
    return np.concatenate(out)
