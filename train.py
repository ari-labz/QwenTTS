"""Makes a QwenTTS voice from clips, for ARI's voice training tab.

With --epochs 0 it is one shot: the best few seconds of the clips become the voice and nothing is trained. Otherwise the base
model is trained on the speaker for that many rounds. The words in each clip come from a .txt file with the same name, or are
worked out here. Progress goes to <voice-dir>/Train.log as "Epoch [n/total]" and LOSS_JSON lines.

What was learned is saved after every round, so a pause loses nothing and running again carries on from the last one.

Usage:
    python train.py --audio-dir <clips> --voice-dir <Voices/QwenTTS/Name> --epochs 7
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ.pop("HF_HUB_OFFLINE", None)   # the speaking server sets it; this may have a model to fetch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import soundfile as sf
from mlx.utils import tree_flatten, tree_map
from mlx_audio.utils import load_audio
from mlx_lm.tuner.lora import LoRALinear

import voice

WHISPER, WHISPER_REVISION = "mlx-community/whisper-large-v3-turbo-asr-fp16", "624c19c9af5603fa73b83bce14d4aeea96156d18"
WHISPER_RATE = 16000
SOUNDS = (".wav", ".mp3", ".flac", ".ogg")
SHORTEST, LONGEST = 1.0, 14.0          # seconds in a training clip
REFERENCE_LONGEST = 12.0               # seconds in speaker.wav
REFERENCE_IDEAL = (4.0, 10.0)
UNSURE = -0.8                          # Whisper's own score for a line it probably got wrong
FEWEST_CLIPS = 10
HELD_BACK_MAX = 8
LEARNING_RATE = 1.2e-5
CLIPS_PER_STEP = 4
WARM_UP_STEPS = 10
DETAIL_WEIGHT = 0.3
CODEBOOKS = 16


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--voice-dir", required=True)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--retrain", action="store_true")
    a = p.parse_args()
    os.makedirs(a.voice_dir, exist_ok=True)
    log_path = os.path.join(a.voice_dir, "Train.log")

    def log(line):
        print(line, flush=True)
        with open(log_path, "a", encoding="utf8") as f:
            f.write(line + "\n")

    files = sorted(os.path.join(a.audio_dir, f) for f in os.listdir(a.audio_dir) if f.lower().endswith(SOUNDS))
    if not files:
        log("There are no sound files to learn from.")
        sys.exit(1)

    if not os.path.exists(voice.DOWNLOADED):
        log("[Downloading the Qwen base model (4.5 GB, only the first time)]")
        voice.download_base()

    if a.epochs == 0:
        one_shot(files, a.voice_dir, log)
    else:
        train(files, a, log)


def read(path, rate=voice.SR):
    return np.array(load_audio(path, sample_rate=rate), dtype=np.float32).reshape(-1)


def trim(audio, rate=voice.SR):
    # The quiet before and after is cut, leaving a breath of it.
    loud = np.nonzero(np.abs(audio) > max(0.01, 0.04 * float(np.abs(audio).max())))[0]
    if not len(loud):
        return audio[:0]
    keep = rate // 10
    return audio[max(0, loud[0] - keep):loud[-1] + keep]


def cut_at_quiet(audio, longest):
    end = int(longest * voice.SR)
    if len(audio) <= end:
        return audio
    window = voice.SR // 20
    loudness = np.convolve(audio[end // 2:end] ** 2, np.ones(window), "valid")
    return audio[:end // 2 + int(np.argmin(loudness)) + window // 2]


def save_reference(model, clips, voice_dir):
    """The clip most like the speaker's usual voice, out of those of a good length."""
    good = [c for c in clips if REFERENCE_IDEAL[0] <= len(c) / voice.SR <= REFERENCE_IDEAL[1]] or [max(clips, key=len)]
    if len(good) > 1:
        seen = np.stack([np.array(model.extract_speaker_embedding(mx.array(c))).reshape(-1) for c in good[:40]])
        seen /= np.linalg.norm(seen, axis=1, keepdims=True)
        good = [good[int(np.argmax(seen @ seen.mean(0)))]]
    best = cut_at_quiet(good[0], REFERENCE_LONGEST)
    sf.write(os.path.join(voice_dir, "speaker.wav"), best, voice.SR, subtype="PCM_16")
    return best


def one_shot(files, voice_dir, log):
    from mlx_audio.tts.utils import load_model
    log("[Listening to the clip]")
    clips = [c for c in (trim(read(f)) for f in files) if len(c) >= voice.SR * SHORTEST]
    if not clips:
        log("The clip is too short or silent. Use one with at least a few seconds of clear speech.")
        sys.exit(1)
    best = save_reference(load_model(voice.BASE_DIR) if len(clips) > 1 else None, clips, voice_dir)
    adapter = os.path.join(voice_dir, "adapter.safetensors")
    if os.path.exists(adapter):
        os.remove(adapter)   # a trained voice remade in one shot must not keep what it learned
    log(f"Done: the voice is copied from {len(best) / voice.SR:.1f} seconds of speech.")


def split_and_write_down(files, work, log):
    """Short clips and the words in them. Long recordings are cut between sentences. Kept, so a resumed run doesn't do it again."""
    index = os.path.join(work, "clips.json")
    if os.path.exists(index):
        with open(index, encoding="utf8") as f:
            return json.load(f)
    os.makedirs(work, exist_ok=True)
    clips, whisper = [], None

    def keep(audio, text):
        audio, text = trim(audio), " ".join(text.split())
        if text and SHORTEST <= len(audio) / voice.SR <= LONGEST:
            name = f"{len(clips):04d}.wav"
            sf.write(os.path.join(work, name), audio, voice.SR, subtype="PCM_16")
            clips.append({"file": name, "text": text})

    log("[Writing down what is said]")
    for n, path in enumerate(files, 1):
        audio, words = read(path), os.path.splitext(path)[0] + ".txt"
        if os.path.exists(words) and len(audio) / voice.SR <= LONGEST:
            with open(words, encoding="utf8") as f:
                keep(audio, f.read())
            continue
        if whisper is None:
            from mlx_audio.stt.utils import load_model
            whisper = load_model(WHISPER, revision=WHISPER_REVISION)
        heard = whisper.generate(read(path, WHISPER_RATE), language="en", condition_on_previous_text=False)
        start = text = None
        # Whisper's lines are joined until a sentence ends, so a clip never stops in the middle of one.
        for part in [s for s in heard.segments if s.get("avg_logprob", 0) > UNSURE and s.get("no_speech_prob", 0) < 0.6]:
            if start is not None and part["end"] - start > LONGEST:
                keep(audio[int(start * voice.SR):int(end * voice.SR)], text)
                start = None
            if start is None:
                start, text = part["start"], ""
            end, text = part["end"], text + " " + part["text"].strip()
            if re.search(r"[.!?…]$", text) and end - start >= 2:
                keep(audio[int(start * voice.SR):int(end * voice.SR)], text)
                start = None
        if start is not None:
            keep(audio[int(start * voice.SR):int(end * voice.SR)], text)
        log(f"  {n}/{len(files)} {os.path.basename(path)}")
    with open(index, "w", encoding="utf8") as f:
        json.dump(clips, f, indent=1, ensure_ascii=False)
    return clips


def train(files, a, log):
    from mlx_audio.tts.utils import load_model
    adapter = os.path.join(a.voice_dir, "adapter.safetensors")
    state_path = os.path.join(a.voice_dir, "training_state.json")
    pause = os.path.join(a.voice_dir, ".stop_training")
    for old in [pause] + ([adapter, state_path] if a.retrain else []):
        if os.path.exists(old):
            os.remove(old)

    work = os.path.join(a.voice_dir, "Data", "prepared")
    clips = split_and_write_down(files, work, log)
    minutes = sum(sf.info(os.path.join(work, c["file"])).duration for c in clips) / 60
    if len(clips) < FEWEST_CLIPS:
        log(f"Only {len(clips)} usable clips were found, and training needs at least {FEWEST_CLIPS}. Add more speech, or use one shot.")
        sys.exit(1)
    log(f"Training on {len(clips)} clips, {minutes:.1f} minutes of speech.")

    random.seed(3)
    mx.random.seed(3)
    log("[Loading the base model]")
    model = load_model(voice.BASE_DIR)
    talker = model.talker
    detail = talker.code_predictor
    sounds = [read(os.path.join(work, c["file"])) for c in clips]
    reference = mx.array(save_reference(model, sounds, a.voice_dir))
    end_token = model.config.talker_config.codec_eos_token_id

    def example(clip, sound):
        codes = mx.array(model.speech_tokenizer.encode(mx.array(sound)[None, None]))[0].astype(mx.int32)
        prompt, _, pad = model._prepare_generation_inputs(clip["text"], language="english", ref_audio=reference)
        mx.eval(codes, prompt, pad)
        return codes, prompt, pad

    examples = [example(c, s) for c, s in zip(clips, sounds)]
    random.shuffle(examples)
    held_count = min(HELD_BACK_MAX, len(examples) // 10)   # never trained on, so they show whether it is really learning
    held, examples = examples[:held_count], examples[held_count:]

    model.freeze()
    layers = list(voice.trained_layers(model))
    for _, part, name in layers:
        setattr(part, name, LoRALinear.from_base(getattr(part, name), r=voice.RANK, scale=1.0))
    done = 0
    if os.path.exists(adapter) and os.path.exists(state_path):
        with open(state_path) as f:
            done = json.load(f)["round"]
        learned = mx.load(adapter)
        for key, part, name in layers:
            getattr(part, name).lora_a, getattr(part, name).lora_b = learned[f"{key}.a"], learned[f"{key}.b"]
        log(f"Carrying on after round {done}.")

    def loss(_, codes, prompt, pad):
        # The layout it speaks with: the whole text first, then each step of sound following from the one before.
        sound = talker.get_input_embeddings()(codes[0:1])
        for i in range(CODEBOOKS - 1):
            sound = sound + detail.codec_embedding[i](codes[i + 1:i + 2])
        steps, start = codes.shape[1], prompt.shape[1] - 1
        guesses, hidden = talker(mx.concatenate([prompt, pad + sound], 1))
        target = mx.concatenate([codes[0], mx.array([end_token])])
        main_loss = nn.losses.cross_entropy(guesses[0, start:start + steps + 1].astype(mx.float32), target, reduction="mean")
        row = [hidden[0, start:start + steps][:, None], talker.get_input_embeddings()(codes[0])[:, None]]
        row += [detail.codec_embedding[i](codes[i + 1])[:, None] for i in range(CODEBOOKS - 2)]
        row = mx.concatenate(row, 1)
        if detail.small_to_mtp_projection is not None:
            row = detail.small_to_mtp_projection(row)
        fine = detail.model(row)
        detail_loss = mx.mean(mx.stack([nn.losses.cross_entropy(detail.lm_head[i](fine[:, i + 1]).astype(mx.float32), codes[i + 1], reduction="mean")
                                        for i in range(CODEBOOKS - 1)]))
        return main_loss + DETAIL_WEIGHT * detail_loss, (main_loss, detail_loss)

    def check():
        talker.eval()
        scores = []
        for e in held:
            total, (main_loss, detail_loss) = loss(None, *e)
            mx.eval(total, main_loss, detail_loss)
            scores.append((total.item(), main_loss.item(), detail_loss.item()))
        talker.train()
        return [round(float(x), 4) for x in np.mean(scores, 0)] if scores else [None] * 3

    def save(finished):
        # Written beside the old one and swapped in, so stopping halfway can't spoil a good voice.
        learned = {}
        for key, part, name in layers:
            learned[f"{key}.a"], learned[f"{key}.b"] = getattr(part, name).lora_a, getattr(part, name).lora_b
        mx.save_safetensors(adapter + ".new.safetensors", learned)
        os.replace(adapter + ".new.safetensors", adapter)
        with open(state_path, "w") as f:
            json.dump({"round": finished}, f)

    if done >= a.epochs:
        log(f"This voice already has {done} rounds.")
        return
    talker.train()
    per_round = math.ceil(len(examples) / CLIPS_PER_STEP)
    total_steps = per_round * a.epochs
    schedule = optim.join_schedules([optim.linear_schedule(LEARNING_RATE / 10, LEARNING_RATE, WARM_UP_STEPS),
                                     optim.cosine_decay(LEARNING_RATE, max(1, total_steps - WARM_UP_STEPS), LEARNING_RATE / 10)], [WARM_UP_STEPS])
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)
    optimizer.init(talker.trainable_parameters())
    optimizer.state["step"] = mx.array(done * per_round, mx.uint64)   # so a resumed run continues down the same slope
    slope = nn.value_and_grad(talker, loss)
    log("[Training]")
    for finished in range(done + 1, a.epochs + 1):
        started, scores = time.time(), []
        random.shuffle(examples)
        for at in range(0, len(examples), CLIPS_PER_STEP):
            batch, gathered = examples[at:at + CLIPS_PER_STEP], None
            for e in batch:
                (score, _), grads = slope(talker, *e)
                gathered = grads if gathered is None else tree_map(mx.add, gathered, grads)
                mx.eval(score, gathered)
                scores.append(score.item())
            gathered, _ = optim.clip_grad_norm(tree_map(lambda g: g / len(batch), gathered), 1.0)
            optimizer.update(talker, gathered)
            mx.eval(talker.trainable_parameters(), optimizer.state)
        mx.clear_cache()
        trained = round(float(np.mean(scores)), 4)
        if not math.isfinite(trained):
            log("Training went wrong and was stopped. The voice is kept as it was after the last good round.")
            sys.exit(1)
        overall, main_loss, detail_loss = check()
        save(finished)
        log(f"Epoch [{finished}/{a.epochs}]")
        log("LOSS_JSON: " + json.dumps({"epoch": finished, "val": overall, "f0": main_loss, "sty": detail_loss, "diff": trained, "engine": "QwenTTS"}))
        log(f"  round {finished} took {time.time() - started:.0f} seconds")
        if os.path.exists(pause) and finished < a.epochs:
            os.remove(pause)
            log(f"── Paused at epoch {finished} · checkpoint saved ──")
            return
    if os.path.exists(pause):
        os.remove(pause)
    log("Done: the voice is trained.")


if __name__ == "__main__":
    main()
