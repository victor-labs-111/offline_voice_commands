"""Split isolation. The replay checks run on the committed manifests; the
speaker checks need prepare_data.py to have been run (skipped otherwise)."""
import pandas as pd
import pytest

from kws import config as C
from kws.data import speaker_of

SPLITS = ("val", "test")


def manifest(split, kind):
    return pd.read_csv(C.REPLAYS / f"{split}_{kind}.csv")


def test_noise_files_in_one_partition_only():
    files = [f for fs in C.NOISE_FILES.values() for f in fs]
    assert len(files) == len(set(files)) == 6


def test_speaker_parsing():
    assert speaker_of("yes/0a7c2a8d_nohash_1.wav") == "0a7c2a8d"


@pytest.mark.parametrize("split", SPLITS)
def test_replay_uses_only_its_partition(split):
    for kind in ("mixed", "command_free"):
        m = manifest(split, kind)
        assert set(m[m.type == "noise"].source) <= set(C.NOISE_FILES[split])
        clips = m[m.type == "clip"]
        listed = set((C.DATA_DIR / ("validation_list.txt" if split == "val" else "testing_list.txt")).read_text().split()) \
            if C.DATA_DIR.exists() else None
        if listed is not None:
            assert set(clips.source) <= listed


@pytest.mark.parametrize("split", SPLITS)
def test_no_clip_reused_within_a_partition(split):
    a = manifest(split, "mixed")
    b = manifest(split, "command_free")
    used = list(a[a.type == "clip"].source) + list(b[b.type == "clip"].source)
    assert len(used) == len(set(used))


def test_command_free_has_no_commands():
    for split in SPLITS:
        m = manifest(split, "command_free")
        assert (m[m.type == "clip"].label == C.LABELS.index(C.UNKNOWN)).all()


def test_val_and_test_replays_share_no_speaker():
    sp = {s: set(manifest(s, "mixed").speaker.dropna()) | set(manifest(s, "command_free").speaker.dropna())
          for s in SPLITS}
    assert not sp["val"] & sp["test"]


@pytest.mark.skipif(not (C.CACHE / "train_meta.csv").exists(), reason="run prepare_data.py first")
def test_cached_splits_have_disjoint_speakers():
    sp = {s: set(pd.read_csv(C.CACHE / f"{s}_meta.csv").speaker) for s in ("train", "val", "test")}
    assert not sp["train"] & sp["val"]
    assert not sp["train"] & sp["test"]
    assert not sp["val"] & sp["test"]


def test_render_from_saved_manifest_matches_events():
    if not (C.CACHE / "val_meta.csv").exists():
        pytest.skip("run prepare_data.py first")
    from kws.replay import events, render
    m = manifest("val", "mixed").head(40)       # read back from csv, as the scripts do
    audio = render(m, "val")
    assert audio.dtype.name == "float32"
    assert len(audio) == int((m.start + m.length).max())
    ev = events(m)
    assert (ev.end - ev.start == 1.0).all()
