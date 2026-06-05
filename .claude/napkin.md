# Napkin

## Corrections
| Date | Source | What Went Wrong | What To Do Instead |
|------|--------|----------------|-------------------|
| 2026-06-04 | self | Copying the cloned repo into the workspace failed on `.git` due managed workspace permissions. | If cloning into a non-empty managed workspace, copy with escalation when `.git` metadata must be preserved. |
| 2026-06-04 | self | Reused a `const snapshot` name in the persistent browser session and the check failed before running. | Use fresh names or `var` for one-off browser verification variables in persistent sessions. |
| 2026-06-04 | self | Required file inputs would trigger native browser validation before the custom submit dialog. | Add `novalidate` when custom form validation/dialog states should own the UX. |
| 2026-06-04 | self | `.result` display rules overrode `.hidden`, so the output panel could show before any result existed. | Make generic hidden utility win with `display: none !important` or place it after component display rules. |
| 2026-06-05 | self | Tried to update Git remote/branch inside the managed sandbox and `.git` writes failed with `Operation not permitted`. | Git metadata writes in this workspace need escalation; run them sequentially, not in parallel. |

## User Preferences
- User asked to use a Python venv and document uninstall instructions, including model removal.

## Patterns That Work
- Keep web-app additions scoped around the upstream TTS entry point instead of replacing model code.
- Python 3.10 at `/opt/homebrew/bin/python3.10` works for this repo; `/usr/bin/python3` is 3.9.6 and too old.
- Flask test client can verify the upload form and validation without triggering the 8B model download.
- For long synchronous generation posts, update the UI in the submit handler before the request leaves the page.
- For long model downloads/generation, use background jobs plus polling; otherwise the browser can only show a static loading state.
- The local `torchaudio==2.4.0` install only exposes the `soundfile` backend, which rejects M4A/AAC; use an FFmpeg fallback for compressed reference uploads.
- `Generator.__new__(Generator)` plus fake tokenizer/model/audio tokenizer can exercise generator control-flow changes without loading the 8B checkpoint.

## Patterns That Don't Work
- (accumulate here as needed)

## Domain Notes
- Workspace initially contained no Git repository; upstream appears to be `MisoLabsAI/MisoTTS`.
- Miso prompted generation uses `Segment(text=reference_transcript, audio=reference_audio)` context; the uploaded target `.txt` is the text to synthesize.
- Runtime downloads can include `MisoLabs/MisoTTS`, `sony/silentcipher`, `kyutai/moshiko-pytorch-bf16`, and `meta-llama/Llama-3.2-1B`.
- First Miso model download is `model.safetensors` around 32.8 GB; a prior run was normal download progress, not a generation hang.
- The local `.venv/bin/huggingface-cli whoami` currently reports `Not logged in`; Llama tokenizer access needs a Hugging Face token for an account accepted on `meta-llama/Llama-3.2-1B`.
- As of 2026-06-05, the intended GitHub remote for this workspace is `git@github.com:rakshithxaloori/miso-tts-web-app.git`; the inherited upstream remote was `MisoLabsAI/MisoTTS` and caused 403s for the user.
