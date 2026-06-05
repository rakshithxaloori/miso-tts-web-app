<div align="center">

<img src="images/repo_banner.png" alt="Miso TTS 8B" width="100%">

# Miso TTS 8B

### State-of-the-Art Text-to-Speech Model

<p>
  <a href="https://misolabs.ai"><img alt="Website" src="https://img.shields.io/badge/Website-misolabs.ai-black?style=for-the-badge"></a>
  <a href="https://huggingface.co/MisoLabs/MisoTTS"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-MisoTTS-yellow?style=for-the-badge"></a>
  <a href="https://github.com/MisoLabsAI"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-MisoLabsAI-181717?style=for-the-badge&logo=github&labelColor=555555"></a>
  <a href="https://x.com/MisoLabsAI"><img alt="X" src="https://img.shields.io/badge/-MisoLabsAI-181717?style=for-the-badge&logo=x&labelColor=555555"></a>
</p>

<p>
  <a href="#quickstart">Quickstart</a> |
  <a href="#model-introduction">Model Introduction</a> |
  <a href="#model-summary">Model Summary</a> |
  <a href="#usage">Usage</a> |
  <a href="#safety">Safety</a>
</p>

</div>

---

## Quickstart

To quickly try the model, you can use the demo hosted on our [landing page](https://misolabs.ai)
at misolabs.ai. To try it locally, follow the instructions below.

If you do not have `uv` installed yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then clone the repository and create the environment:

```bash
git clone https://github.com/MisoLabsAI/MisoTTS.git
cd MisoTTS
uv sync --python 3.10
source .venv/bin/activate
```

Before the first run, make sure this machine can read the gated Llama tokenizer
used by the inference code. Open
[meta-llama/Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B),
request or accept access with your Hugging Face account, then authenticate the
local environment:

```bash
huggingface-cli login
huggingface-cli download meta-llama/Llama-3.2-1B config.json
```

Then run the example conversation. By default, `run_misotts.py` loads the public
model from [MisoLabs/MisoTTS](https://huggingface.co/MisoLabs/MisoTTS) and
downloads it into the Hugging Face cache if it is not already present on your
machine:

```bash
uv run python run_misotts.py
```

The script writes `full_conversation.wav` in the repository root.

With `pip` instead of `uv`:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e .
python run_misotts.py
```

---

## Web App

This repo also includes a local Flask app for generating audio from a text file
and a reference audio file.

```bash
git clone https://github.com/MisoLabsAI/MisoTTS.git
cd MisoTTS
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e .
python web_app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860), choose a `.txt` file,
choose a reference audio file, and submit the form. The generated WAV is saved
under `output_web/` and shown in the page after generation completes.
Compressed reference formats such as `.m4a` and `.mp3` require an `ffmpeg`
binary on your `PATH`; WAV files can be read directly by `torchaudio`.

The reference transcript field is optional, but voice-prompted generation works
best when it contains the exact words spoken in the reference audio. The target
text comes from the uploaded `.txt` file.

Useful environment variables:

```bash
MISO_TTS_8B_MODEL=/path/to/local/model-or-hf-repo-id
MISO_TTS_LLAMA_TOKENIZER=/path/to/local/llama-tokenizer-or-hf-repo-id
MISO_TTS_DEVICE=cpu
MISO_TTS_OUTPUT_DIR=/path/to/output_web
MISO_TTS_MAX_UPLOAD_MB=512
FLASK_RUN_PORT=7860
```

The first generation downloads the Miso TTS weights from Hugging Face unless
`MISO_TTS_8B_MODEL` points to a local checkpoint. It also downloads the Mimi
audio tokenizer, the Llama tokenizer, and the SilentCipher watermarking model.
The default Llama tokenizer source is the gated
[meta-llama/Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B)
repo, so the same Hugging Face access and local login from the quickstart are
required for the web app. Miso TTS 8B is large; CUDA with enough VRAM is
recommended for practical use.

### Uninstall

Stop the Flask server with `Ctrl-C`, then remove the local virtual environment
and generated files:

```bash
deactivate 2>/dev/null || true
rm -rf .venv output_web
```

To remove the downloaded model and related Hugging Face cache entries:

```bash
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub"
rm -rf "$HF_CACHE/models--MisoLabs--MisoTTS"
rm -rf "$HF_CACHE/models--sony--silentcipher"
rm -rf "$HF_CACHE/models--kyutai--moshiko-pytorch-bf16"
rm -rf "$HF_CACHE/models--meta-llama--Llama-3.2-1B"
```

Optional cleanup for package/download caches:

```bash
rm -rf "$HOME/Library/Caches/pip" "$HOME/.cache/pip"
rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/assets"
```

To remove the cloned repository itself, go to its parent directory and delete
the clone directory. Replace `MisoTTS` with the directory name you used, such as
`miso-tts`:

```bash
cd ..
rm -rf MisoTTS
```

---

## Model Introduction

Miso TTS 8B is a text-to-dialogue RVQ Transformer inspired by the Sesame CSM architecture. It
generates Mimi audio codes from text and optional audio context, using a large
Llama 3.2-style backbone and a smaller autoregressive audio decoder. To find out more
about the architecture, read [our blog post](https://misolabs.ai/blog/miso-tts-8b).

The model is designed for high-quality conversational speech generation.
This repository contains the inference
code, model definition, and setup instructions for running Miso TTS locally.

> **Language support:** Miso TTS 8B currently supports **English only**.

---

## Model Summary

| Item                | Value           |
| ------------------- | --------------- |
| Model               | Miso TTS 8B     |
| Organization        | Miso Labs       |
| Task                | Text-to-speech  |
| Architecture        | RVQ Transformer |
| Backbone            | `llama-8B`      |
| Audio decoder       | `llama-300M`    |
| Text vocabulary     | `128,256`       |
| Audio vocabulary    | `2,051`         |
| Audio codebooks     | `32`            |
| Audio tokenizer     | Mimi            |
| Max sequence length | `2,048`         |
| Languages           | English only    |

### Architecture

Miso TTS 8B uses two transformer components:

- A large backbone transformer that consumes text/audio-frame embeddings.
- A smaller decoder transformer that autoregressively predicts higher-order
  audio codebooks within each frame.

The backbone accepts interleaved text and audio tokens, allowing it to condition its generations on
the conversation history.

---

## Usage

### Python

```python
import torch
import torchaudio

from generator import load_miso_8b

device = "cuda" if torch.cuda.is_available() else "cpu"

generator = load_miso_8b(
    device=device,
    model_path_or_repo_id="MisoLabs/MisoTTS",
)

audio = generator.generate(
    text="Hello from Miso.",
    speaker=0,
    context=[],
    max_audio_length_ms=10_000,
)

torchaudio.save("miso.wav", audio.unsqueeze(0).cpu(), generator.sample_rate)
```

### Prompted generation

Miso TTS can condition on prior audio for voice cloning.
This is optional; the quickstart example above runs without
prompt audio.

```python
import torchaudio

from generator import Segment, load_miso_8b

generator = load_miso_8b(device="cuda")

prompt_audio, sample_rate = torchaudio.load("prompt.wav")
prompt_audio = torchaudio.functional.resample(
    prompt_audio.squeeze(0),
    orig_freq=sample_rate,
    new_freq=generator.sample_rate,
)

context = [
    Segment(
        speaker=0,
        text="This is the transcript for the prompt audio.",
        audio=prompt_audio,
    )
]

audio = generator.generate(
    text="This is the next sentence to synthesize.",
    speaker=0,
    context=context,
    max_audio_length_ms=10_000,
)
```

---

## Weights

The model weights are hosted publicly on Hugging Face:

```bash
uv run python run_misotts.py
```

The default model repository is
[MisoLabs/MisoTTS](https://huggingface.co/MisoLabs/MisoTTS). The first run
downloads the model automatically through Hugging Face Hub; later runs reuse the
cached copy.

The first run also downloads the SilentCipher watermarking model from
`sony/silentcipher`. If that separate download times out, rerun the command; the
Hugging Face cache resumes from files that already completed.

The text tokenizer is loaded from the gated
[meta-llama/Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B)
repository. If you see a 401 or "Cannot access gated repo" error for
`config.json`, accept access on Hugging Face with the same account used by your
token, then rerun `huggingface-cli login`. To use an already-downloaded
compatible tokenizer instead, set `MISO_TTS_LLAMA_TOKENIZER` to that local
directory.

---

## Deployment Notes

Miso TTS 8B is a large model. For best results, use a CUDA GPU with sufficient
VRAM for the checkpoint precision you are loading. The default inference path
uses `torch.bfloat16`.

---

## Safety

Miso TTS is a speech generation model. Do not use it to impersonate people,
create deceptive audio, commit fraud, or generate harmful content.

Generated audio is watermarked by default. If you deploy this model in another
application, use your own private watermark key and keep it secret.

---

## Links

- Website: [misolabs.ai](https://misolabs.ai)
- Hugging Face: [MisoLabs/MisoTTS](https://huggingface.co/MisoLabs/MisoTTS)
- GitHub: [MisoLabsAI](https://github.com/MisoLabsAI)
- X: [@MisoLabsAI](https://x.com/MisoLabsAI)
