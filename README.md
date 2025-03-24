# kws-offline: offline voice commands on a CPU

Keyword spotting for 10 commands (`yes no up down left right on off stop go`) with Speech Commands v0.02. The question: does clip-level accuracy carry over to **continuous audio**, and are false activations, latency and memory acceptable on a CPU?

Everything is CPU only: a ~94k-parameter CNN on 40-band log-mel, trained in ~37 minutes on 2 cores.

## Results

All choices were made on val, test was run once at the end.

### Clips (official test list + 10% silence clips, 12 classes)

| | macro-F1 | accuracy |
| --- | --- | --- |
| spectral baseline (log-mel mean/std + logistic regression) | 0.377 [0.360, 0.397] | 0.490 |
| **CNN** (epoch 11 of 15, best val macro-F1) | **0.909 [0.893, 0.924]** | 0.929 |

12,105 test clips from 250 speakers; interval = speaker bootstrap (1000 draws). Val: CNN 0.909, baseline 0.382. Weakest class is `_silence_` (recall 0.79): 213 of the 1,100 silence clips, cut from the test noise recordings (running tap, cat meowing) that the model never heard, are called `_unknown_`. Per class: `results/per_class_test.csv`, confusion: `results/confusion_test.csv`.

### Continuous replay (test speakers and test noise only)

Operating point frozen on the val replays: **1 s window, stride 0.25 s, average of the last 3 windows, threshold 0.95, cooldown 0.5 s** (rule: best val recall with <= 1 false activation per hour on command-free audio and <= 10 per hour unmatched on the mixed stream; `results/operating_point.json`, full grid `results/val_grid.csv`).

| | val (tuning) | **test** |
| --- | --- | --- |
| mixed stream: audio / command events | 0.5 h / 317 | 0.5 h / 302 |
| event recall | 0.653 | **0.570** [0.502, 0.632] |
| false activations, command-free stream (2.0 h) | 2 -> 1.0 / h | **7 -> 3.5 / h** [1.4, 7.2] |
| unmatched detections, mixed stream (0.5 h) | 2 -> 4.0 / h | 1 -> 2.0 / h [0.05, 11.1] (0 duplicates) |
| detection delay after clip end, p10 / p50 / p90 | | -0.08 / 0.13 / 0.39 s |
| detection delay after clip start, p10 / p50 / p90 | | 0.92 / 1.13 / 1.39 s |

Recall interval: bootstrap over the 147 test speakers in the mixed stream. False-activation intervals: exact Poisson. The false-activation rates use the audio hours stated in each row; command-free and mixed streams are reported separately.

Same stride / smoothing / cooldown with other thresholds on test (`results/test_threshold_sweep.csv`, `results/recall_vs_fa.png`):

| threshold | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 | 0.98 | 0.99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| recall | 0.86 | 0.79 | 0.75 | 0.66 | 0.57 | 0.49 | 0.40 |
| false activations / h | 95 | 33.5 | 17.5 | 8.5 | 3.5 | 1.5 | 1.0 |

### CPU cost (`results/latency.json`)

One streaming step = update the 1 s ring buffer, log-mel, CNN, argmax; batch 1, timed separately from the event delay, 2000 steps after 100 warm-up steps.

| | p50 | p90 | p99 | max |
| --- | --- | --- | --- | --- |
| 1 thread | 2.27 ms | 2.53 ms | 3.32 ms | 6.42 ms |
| 2 threads | 2.03 ms | 2.59 ms | 3.51 ms | 5.67 ms |

At a 0.25 s stride that is ~1.3% of one core. Model file 426 KB (93,676 parameters, float32). Process memory: 408 MB RSS after importing torch, +9 MB to load the model, 435 MB peak while streaming - almost all of it is the PyTorch runtime, not the model. Hardware: Intel Xeon @ 2.30 GHz (cloud VM), 2 logical CPUs, Linux x86_64, Python 3.11.11, torch 2.6.0.

## What this says

* **Clip accuracy does not transfer.** 0.91 macro-F1 on isolated clips becomes 57% of commands detected at 3.5 false triggers per hour on continuous audio. In a stream the model sees every possible 1 s window, including half-words, words cut at the edge and unknown words; it has to be very sure (0.95) to keep false triggers down, and many real commands never reach that.
* **The false-activation budget did not hold on test.** Val gave 2 false triggers in 2 hours, test 7 in 2 hours (interval 1.4-7.2 / h). With 2 hours of negative audio per split, a budget of "1 per hour" is decided by a handful of events; and test noise (running tap, cat) differs from val noise (exercise bike, pink noise).
* **CPU cost is not the problem**: ~2-3 ms per step, a 0.4 MB model. The ~1.1 s delay from the start of a word is mostly the 1 s window itself (the decision comes ~0.13 s after the word's clip ends).
* **Operating point recommendation**: as an always-listening command recogniser this is not practical - either keep the 0.95 threshold and accept missing ~40% of commands at a few false triggers per hour, or put it behind push-to-talk / a wake word, where a lower threshold (0.8: 75% recall) is acceptable because false triggers only matter while it is listening. More negative audio is needed before trusting any rate below ~2 per hour.

## Method

* data: official `validation_list.txt` / `testing_list.txt`; speakers do not cross splits (checked). The 6 background recordings are split by file (train: dishes + white noise, val: exercise bike + pink noise, test: running tap + cat). `_unknown_` = the 25 other words, `_silence_` = crops of the partition's own noise. See `data/README.md`.
* features: log-mel, 40 bands, 30 ms window / 10 ms hop, per-band normalisation stored in the model, so the saved model takes raw 16 kHz audio.
* training: each epoch = all command clips + 10,000 fresh random unknown clips + 4,000 silence clips; time shift +-100 ms and training noise mixed into 80% of clips; Adam, cosine schedule, 15 epochs; checkpoint picked by val macro-F1.
* replays (`kws/replay.py`, manifests in `replays/`): a noise bed of 5-15 s chunks of the partition's noise at 10-30 dB below a typical word (15% near-silent), with 1 s clips added every 1-3 s. *mixed* = half commands, half unknown words; *command-free* = unknown words only. No clip is used twice within a partition. The manifests list every chunk and clip with its position and gain; `render()` rebuilds the audio exactly.
* detection and matching (`kws/detect.py`): a detection at time t matches a command event of the same class if its 1 s window overlaps the event clip; each event is matched once (first detection), every other detection counts as a false activation (duplicate, wrong class or spurious).
* this is a **replay** built from isolated 1 s clips, not real continuous speech: no coarticulation, no room acoustics, words always separated by >= 1 s. The numbers support claims about this replay only.

## Running

```
python -m venv .venv && . .venv/bin/activate      # python 3.11.11
pip install -r requirements.txt
# extract the archive to data/speech_commands_v0.02 (see data/README.md)
python prepare_data.py          # decode to cache/ (~3.4 GB), split checks
python train.py                 # baseline + CNN, ~40 min on 2 cores
python make_replays.py          # replay manifests (already committed)
python tune_on_val.py           # operating point from val
python eval_clips.py            # clip scores (val + test)
python eval_replay.py           # test replays at the frozen point
python measure_latency.py
pytest
```

## Limitations

* simulated replay from 1 s clips; real speech, far-field audio and other microphones are not covered
* 2 hours of negative audio per split, so false-activation rates have wide intervals
* the test noise set is two recordings
* one model size, no quantisation (the cost is already small); latency measured on a cloud VM core, not on a phone or a Raspberry Pi
* single training run, no seed variation; val macro-F1 still moved by up to 0.1 between neighbouring epochs
