# Data

**Speech Commands v0.02** (Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, arXiv:1804.03209, 2018).

| | |
| --- | --- |
| archive | `speech_commands_v0.02.tar.gz`, 2,428,923,189 bytes |
| url | https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz |
| last modified (server) | 2018-04-11 19:41:55 GMT |
| md5 | `6b74f3901214cb2c2934e98196829835` (= the md5 the storage server reports) |
| sha256 | `af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58` |
| licence | CC BY 4.0 (`LICENSE` in the archive) |

Not in this repo. Extract it to `data/speech_commands_v0.02/` (or set `SPEECH_COMMANDS` to the folder) and run `python prepare_data.py`, which decodes everything into `cache/`.

```
5747407275538b4056e823982f0db1fc993776ab532048196a19be701bdc87d2  validation_list.txt
2d17c6b3faf63be43eda93cfeb0c747cfd79b7b236282039dbac65a2cb5f1df5  testing_list.txt
099eafcd7c4c266612012b5622b97157042e5288acaf4cbf3dc475814bfcdaa8  _background_noise_/doing_the_dishes.wav
1acd62f115d4c3f9daca9c5ec0c2e0c3e174a2a08be30200003a51de52b288ff  _background_noise_/dude_miaowing.wav
e453813ed45b2f9f81d5600ec3ac2a5e22d3f2c947fe6f0a3ff1f3d6018c014d  _background_noise_/exercise_bike.wav
b6e038c83fb342e39267d4fe69663f76ef0c1121ff60232e7b79171c00318cd6  _background_noise_/pink_noise.wav
c199c5fd61f5bf9fd57f1c346c8a51c0c035d63d176348dd9f0f7d671d7eb8eb  _background_noise_/running_tap.wav
aa97784fe735002c407aa66efd0e44d87d9d2da97e7a35fc6bac48632be11f2d  _background_noise_/white_noise.wav
```

## What the archive contains (checked in `notebooks/01_first_look.ipynb` and `prepare_data.py`)

* 105,829 clips, 35 words, all 16 kHz mono int16; ~9% shorter than 1 s (zero-padded at the end)
* official split lists: train 84,843 / val 9,981 / test 11,005 clips; 2,112 / 256 / 250 speakers, **no speaker in two splits** (speaker = file-name prefix before `_nohash_`)
* 6 background recordings (60-95 s each)

## How it is used

* labels: the 10 commands `yes no up down left right on off stop go`, `_unknown_` (the other 25 words) and `_silence_`
* background recordings are split **by file**, so no noise audio is shared between partitions: train = doing_the_dishes + white_noise, val = exercise_bike + pink_noise, test = running_tap + dude_miaowing
* `_silence_` clips are 1 s crops of the partition's own noise at a random level (10% digital silence); val/test get 10% extra silence clips on top of the official lists
* continuous replays (`replays/`) are built only from that partition's clips and noise, see `kws/replay.py`
