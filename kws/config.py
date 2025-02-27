"""Settings shared by all scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("SPEECH_COMMANDS", ROOT / "data" / "speech_commands_v0.02"))
CACHE = ROOT / "cache"          # decoded audio (git-ignored)
REPLAYS = ROOT / "replays"      # replay manifests are committed, audio is rebuilt
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

SR = 16000
CLIP = SR  # 1 s

COMMANDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
UNKNOWN, SILENCE = "_unknown_", "_silence_"
LABELS = COMMANDS + [UNKNOWN, SILENCE]
N_CLASSES = len(LABELS)

# background recordings: whole files go to one partition each, so no noise
# audio is shared between train / val / test
NOISE_FILES = {
    "train": ["doing_the_dishes.wav", "white_noise.wav"],
    "val": ["exercise_bike.wav", "pink_noise.wav"],
    "test": ["running_tap.wav", "dude_miaowing.wav"],
}

# log-mel front end
N_FFT = 480      # 30 ms
HOP = 160        # 10 ms
N_MELS = 40

SEED = 0

# training
UNKNOWN_PER_EPOCH = 10000
SILENCE_PER_EPOCH = 4000
EPOCHS = 15
BATCH = 128
LR = 1e-3
SILENCE_EVAL_FRACTION = 0.1   # silence clips added to val/test, relative to split size
