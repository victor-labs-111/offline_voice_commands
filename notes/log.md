# log

**2025-02-18** archive from storage.googleapis.com, md5 matches what the server reports. 105,829 clips, official val/test lists, speakers never cross splits. 10 commands are ~1/3 of the clips.

**2025-02-19** all 16 kHz int16 mono, ~9% shorter than 1 s. only 6 background recordings.

**2025-02-24** I was mixing all 6 noise files into training clips and also cutting val/test silence from them -> same noise audio on both sides. split by file, 2 per partition.

**2025-02-28** replay: the command-free stream reused 111 clips that were already in the mixed stream of the same split. fixed (each clip used once per partition).

**2025-03-03** matching: a second detection of an already-matched event was ignored instead of counted. the spec's "one event + two detections" case caught it. duplicates now count as false activations.

**2025-03-04** training: 15 epochs, 37 min. best val macro-F1 0.909 (epoch 11). val jumps around between epochs (0.80 -> 0.75 -> 0.85 at epochs 5-7). baseline 0.38.

**2025-03-07** val grid: stride {0.1, 0.25, 0.5} x smooth {1, 3} x threshold x cooldown {0.5, 1, 1.5}. under 1 FA/h (command-free): stride 0.25, smooth 3, thr 0.95, cooldown 0.5, recall 0.65.

**2025-03-08** looking at the grid: the best point under 0.5 FA/h (stride 0.1) fires 268 times per hour on the *mixed* stream, 133 of the 134 unmatched detections are duplicates - the command-free stream can't show duplicates because it has no commands. rule now also caps mixed unmatched at 10/h. same point chosen. FROZEN.

**2025-03-10** test clips: 0.909 macro-F1 [0.893, 0.924]. test replay at the frozen point: recall 0.57, 7 false activations in 2 h (3.5/h). val had 2 in 2 h. the budget doesn't hold, and 2 h is not much negative audio.

**2025-03-12** latency: 2.3 ms per step (p99 3.3 ms) on one core, i.e. ~1% at 0.25 s stride. RSS is ~410 MB but that's torch itself.
