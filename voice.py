"""What a QwenTTS voice is, shared by serve.py and train.py.

A voice folder holds speaker.wav (a few seconds of the speaker) and, when the voice was trained, adapter.safetensors: only
what training changed. Every such voice uses the one base model in Models/base. A folder with its own config.json is a whole
model by itself and is loaded as it is.
"""

import os

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(MODULE_DIR, "Models", "base")
BASE_REPO, BASE_REVISION = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16", "a6eb4f68e4b056f1215157bb696209bc82a6db48"
DOWNLOADED = os.path.join(BASE_DIR, ".complete")
SR = 24000
RANK = 16
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
FEED_FORWARD = ("gate_proj", "up_proj", "down_proj")


def is_whole_model(folder):
    return os.path.exists(os.path.join(folder, "config.json"))


def exists(folder):
    return os.path.exists(os.path.join(folder, "speaker.wav"))


def download_base():
    if os.path.exists(DOWNLOADED):
        return
    from huggingface_hub import snapshot_download
    snapshot_download(BASE_REPO, revision=BASE_REVISION, local_dir=BASE_DIR)
    with open(DOWNLOADED, "w") as f:
        f.write(BASE_REVISION)


def trained_layers(model):
    """Every layer training touches, with the name it is saved under: the main model and the part that adds the fine detail."""
    for root, layers in (("main", model.talker.model.layers), ("detail", model.talker.code_predictor.model.layers)):
        for i, layer in enumerate(layers):
            for part, names in ((layer.self_attn, ATTENTION), (layer.mlp, FEED_FORWARD)):
                for name in names:
                    yield f"{root}.{i}.{name}", part, name


def load(folder):
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model
    if is_whole_model(folder):
        return load_model(folder)
    if not os.path.exists(DOWNLOADED):
        raise FileNotFoundError("the Qwen base model hasn't been downloaded on this machine")
    model = load_model(BASE_DIR)
    adapter = os.path.join(folder, "adapter.safetensors")
    if os.path.exists(adapter):
        learned = mx.load(adapter)
        for key, part, name in trained_layers(model):
            layer = getattr(part, name)
            change = learned[f"{key}.b"].T @ learned[f"{key}.a"].T
            layer.weight = (layer.weight.astype(mx.float32) + change).astype(layer.weight.dtype)
        mx.eval(model.parameters())
    return model
