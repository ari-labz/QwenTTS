# QwenTTS

A voice module for [ARI](https://github.com/ari-labz/A.R.I), built on [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache 2.0) and run through [mlx-audio](https://github.com/Blaizzy/mlx-audio). It sends sound while the rest of the sentence is still being made, so ARI can answer quickly.

**Needs a Mac with Apple silicon.** MLX doesn't run anywhere else.

## Two kinds of voice

- **One shot** copies a voice from one clean clip of 5 to 15 seconds. Nothing is trained, so it takes seconds.
- **Trained** teaches the model the speaker from 10 or more clips. It sounds closer to the person. Matching `.txt` files are used if you give them; otherwise the words are worked out with Whisper. Seven rounds is a good start.

Only use a voice you have permission to copy.

## Files

- `serve.py` is the voice server: speaking, plus the training endpoints every trainable ARI voice module has.
- `train.py` makes a voice from clips. `--epochs 0` is one shot.
- `voice.py` finds, downloads and loads voices.
- `setup.py install` builds the Python environment. It can be run again safely.

The base model (about 4.5 GB) is downloaded the first time a voice is made, into `Models/base`.

## A voice folder

`Voices/QwenTTS/<name>/` holds:

- `speaker.wav`: a few seconds of the speaker at 24 kHz. A one-shot voice needs only this.
- `adapter.safetensors`: what training learned, added to the base model.

A folder with a whole model in it (`config.json`, `model.safetensors`, `speech_tokenizer/`, tokenizer files) and a `speaker.wav` is used as it is, without the base model.

## Training

What was learned is saved after every round, so a pause loses nothing. Progress goes to `Train.log` as `Epoch [n/total]` and `LOSS_JSON` lines. Stop ARI's language models first on a Mac that is short of memory: rounds run many times faster.
