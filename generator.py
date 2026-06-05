from dataclasses import dataclass
import os
from typing import Callable, List, Optional, Tuple

os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import torch
import torchaudio
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError
from models import MISO_TTS_8B_CONFIG, Model, ModelArgs
from moshi_compat import patch_bitsandbytes_import_for_unquantized_layers
from moshi.models import loaders
from tokenizers.processors import TemplateProcessing
from transformers import AutoTokenizer
from watermarking import MISO_TTS_WATERMARK, load_watermarker, watermark

DEFAULT_MISO_TTS_REPO_ID = "MisoLabs/MisoTTS"
DEFAULT_LLAMA_TOKENIZER_REPO_ID = "meta-llama/Llama-3.2-1B"
LLAMA_TOKENIZER_ENV_VAR = "MISO_TTS_LLAMA_TOKENIZER"
MAX_SEQUENCE_LEN = 2048
MAX_TRUNCATED_TARGET_TOKENS_WHEN_CONTEXT_OVERFLOWS = 256
patch_bitsandbytes_import_for_unquantized_layers()


@dataclass
class Segment:
    speaker: int
    text: str
    # (num_samples,), sample_rate = 24_000
    audio: torch.Tensor


def _looks_like_gated_tokenizer_error(exc: BaseException) -> bool:
    if isinstance(exc, GatedRepoError):
        return True
    message = str(exc).lower()
    return "gated repo" in message or "cannot access gated repo" in message


def _llama_tokenizer_access_message(tokenizer_name: str) -> str:
    return (
        f"Cannot load the Llama tokenizer from {tokenizer_name}. "
        f"The default tokenizer repo, {DEFAULT_LLAMA_TOKENIZER_REPO_ID}, is gated. "
        "Open https://huggingface.co/meta-llama/Llama-3.2-1B, request or accept access "
        "with your Hugging Face account, then authenticate this machine with "
        "`huggingface-cli login`. You can also export `HF_TOKEN` or set "
        f"`{LLAMA_TOKENIZER_ENV_VAR}` to a local compatible tokenizer directory."
    )


def load_llama3_tokenizer(tokenizer_name: Optional[str] = None):
    """
    https://github.com/huggingface/transformers/issues/22794#issuecomment-2092623992
    """
    tokenizer_name = tokenizer_name or os.environ.get(
        LLAMA_TOKENIZER_ENV_VAR,
        DEFAULT_LLAMA_TOKENIZER_REPO_ID,
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    except Exception as exc:
        if _looks_like_gated_tokenizer_error(exc):
            raise RuntimeError(_llama_tokenizer_access_message(tokenizer_name)) from exc
        raise

    bos = tokenizer.bos_token
    eos = tokenizer.eos_token
    tokenizer._tokenizer.post_processor = TemplateProcessing(
        single=f"{bos}:0 $A:0 {eos}:0",
        pair=f"{bos}:0 $A:0 {eos}:0 {bos}:1 $B:1 {eos}:1",
        special_tokens=[(f"{bos}", tokenizer.bos_token_id), (f"{eos}", tokenizer.eos_token_id)],
    )

    return tokenizer


class Generator:
    def __init__(
        self,
        model: Model,
    ):
        self._model = model
        self._model.setup_caches(1)

        self._text_tokenizer = load_llama3_tokenizer()
        self._frame_size = self._model.config.audio_num_codebooks + 1

        device = next(model.parameters()).device
        mimi_weight = hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME)
        mimi = loaders.get_mimi(mimi_weight, device=device)
        mimi.set_num_codebooks(self._model.config.audio_num_codebooks)
        self._audio_tokenizer = mimi

        self._watermarker = load_watermarker(device=device)

        self.sample_rate = mimi.sample_rate
        self.device = device
        self.last_input_cap_message: Optional[str] = None

    def _encode_text_segment(self, text: str, speaker: int) -> List[int]:
        return self._text_tokenizer.encode(f"[{speaker}] {text.lstrip()}")

    def _tokens_to_text_frame(self, text_tokens: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        text_frame = torch.zeros(len(text_tokens), self._frame_size).long()
        text_frame_mask = torch.zeros(len(text_tokens), self._frame_size).bool()
        if text_tokens:
            text_frame[:, -1] = torch.tensor(text_tokens)
            text_frame_mask[:, -1] = True

        return text_frame.to(self.device), text_frame_mask.to(self.device)

    def _tokenize_text_segment(self, text: str, speaker: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._tokens_to_text_frame(self._encode_text_segment(text, speaker))

    def _cap_text_token_ids(self, token_ids: List[int], max_tokens: int) -> Tuple[List[int], bool]:
        if len(token_ids) <= max_tokens:
            return token_ids, False
        if max_tokens <= 0:
            return [], True

        capped = list(token_ids[:max_tokens])
        eos_token_id = getattr(self._text_tokenizer, "eos_token_id", None)
        if eos_token_id is not None and len(capped) > 1:
            capped[-1] = int(eos_token_id)
        return capped, True

    def _cap_context_frames(
        self,
        context_tokens: List[torch.Tensor],
        context_masks: List[torch.Tensor],
        max_frames: int,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        if max_frames <= 0:
            return [], []

        kept_tokens = []
        kept_masks = []
        remaining = max_frames
        for segment_tokens, segment_masks in reversed(list(zip(context_tokens, context_masks))):
            if remaining <= 0:
                break
            segment_len = segment_tokens.size(0)
            if segment_len <= remaining:
                kept_tokens.insert(0, segment_tokens)
                kept_masks.insert(0, segment_masks)
                remaining -= segment_len
                continue

            kept_tokens.insert(0, segment_tokens[-remaining:])
            kept_masks.insert(0, segment_masks[-remaining:])
            break

        return kept_tokens, kept_masks

    def _fit_prompt_inputs(
        self,
        context_tokens: List[torch.Tensor],
        context_masks: List[torch.Tensor],
        gen_text_token_ids: List[int],
        max_context_len: int,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[int], List[str]]:
        prompt_budget = max(1, max_context_len - 1)
        context_len = sum(tokens.size(0) for tokens in context_tokens)
        original_text_len = len(gen_text_token_ids)
        target_budget = prompt_budget - context_len
        cap_messages = []

        if target_budget <= 0:
            target_budget = min(
                original_text_len,
                max(
                    1,
                    min(MAX_TRUNCATED_TARGET_TOKENS_WHEN_CONTEXT_OVERFLOWS, prompt_budget // 2),
                ),
            )
            context_budget = prompt_budget - target_budget
            if context_len > context_budget:
                context_tokens, context_masks = self._cap_context_frames(
                    context_tokens,
                    context_masks,
                    context_budget,
                )
                cap_messages.append(f"reference context from {context_len} to {context_budget} tokens")

        capped_text_token_ids, text_was_capped = self._cap_text_token_ids(
            gen_text_token_ids,
            target_budget,
        )
        if text_was_capped:
            cap_messages.append(f"target text from {original_text_len} to {len(capped_text_token_ids)} tokens")

        return context_tokens, context_masks, capped_text_token_ids, cap_messages

    def _tokenize_audio(self, audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert audio.ndim == 1, "Audio must be single channel"

        frame_tokens = []
        frame_masks = []

        # (K, T)
        audio = audio.to(self.device)
        audio_tokens = self._audio_tokenizer.encode(audio.unsqueeze(0).unsqueeze(0))[0]
        # add EOS frame
        eos_frame = torch.zeros(audio_tokens.size(0), 1).to(self.device)
        audio_tokens = torch.cat([audio_tokens, eos_frame], dim=1)

        audio_frame = torch.zeros(audio_tokens.size(1), self._frame_size).long().to(self.device)
        audio_frame_mask = torch.zeros(audio_tokens.size(1), self._frame_size).bool().to(self.device)
        audio_frame[:, :-1] = audio_tokens.transpose(0, 1)
        audio_frame_mask[:, :-1] = True

        frame_tokens.append(audio_frame)
        frame_masks.append(audio_frame_mask)

        return torch.cat(frame_tokens, dim=0), torch.cat(frame_masks, dim=0)

    def _tokenize_segment(self, segment: Segment) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            (seq_len, audio_num_codebooks + 1), (seq_len, audio_num_codebooks + 1)
        """
        text_tokens, text_masks = self._tokenize_text_segment(segment.text, segment.speaker)
        audio_tokens, audio_masks = self._tokenize_audio(segment.audio)

        return torch.cat([text_tokens, audio_tokens], dim=0), torch.cat([text_masks, audio_masks], dim=0)

    @torch.inference_mode()
    def generate(
        self,
        text: str,
        speaker: int,
        context: List[Segment],
        max_audio_length_ms: float = 90_000,
        temperature: float = 0.9,
        topk: int = 50,
        input_adjustment_callback: Optional[Callable[[str], None]] = None,
    ) -> torch.Tensor:
        self._model.reset_caches()
        self.last_input_cap_message = None

        requested_generation_len = max(1, int(max_audio_length_ms / 80))
        max_generation_len = min(requested_generation_len, MAX_SEQUENCE_LEN - 2)
        max_context_len = MAX_SEQUENCE_LEN - max_generation_len
        input_cap_messages = []
        if max_generation_len != requested_generation_len:
            input_cap_messages.append(
                f"generation length from {requested_generation_len} to {max_generation_len} frames"
            )

        tokens, tokens_mask = [], []
        for segment in context:
            segment_tokens, segment_tokens_mask = self._tokenize_segment(segment)
            tokens.append(segment_tokens)
            tokens_mask.append(segment_tokens_mask)

        gen_text_token_ids = self._encode_text_segment(text, speaker)
        tokens, tokens_mask, gen_text_token_ids, prompt_cap_messages = self._fit_prompt_inputs(
            tokens,
            tokens_mask,
            gen_text_token_ids,
            max_context_len,
        )
        input_cap_messages.extend(prompt_cap_messages)

        gen_segment_tokens, gen_segment_tokens_mask = self._tokens_to_text_frame(gen_text_token_ids)
        tokens.append(gen_segment_tokens)
        tokens_mask.append(gen_segment_tokens_mask)

        prompt_tokens = torch.cat(tokens, dim=0).long().to(self.device)
        prompt_tokens_mask = torch.cat(tokens_mask, dim=0).bool().to(self.device)

        if prompt_tokens.size(0) >= max_context_len:
            keep_len = max(1, max_context_len - 1)
            original_prompt_len = prompt_tokens.size(0)
            prompt_tokens = prompt_tokens[-keep_len:]
            prompt_tokens_mask = prompt_tokens_mask[-keep_len:]
            input_cap_messages.append(f"combined prompt from {original_prompt_len} to {keep_len} tokens")

        if input_cap_messages:
            self.last_input_cap_message = (
                f"Input was capped to stay below the {max_context_len}-token prompt limit: "
                + "; ".join(input_cap_messages)
                + "."
            )
            if input_adjustment_callback is not None:
                input_adjustment_callback(self.last_input_cap_message)

        samples = []
        curr_tokens = prompt_tokens.unsqueeze(0)
        curr_tokens_mask = prompt_tokens_mask.unsqueeze(0)
        curr_pos = torch.arange(0, prompt_tokens.size(0)).unsqueeze(0).long().to(self.device)

        for _ in range(max_generation_len):
            sample = self._model.generate_frame(curr_tokens, curr_tokens_mask, curr_pos, temperature, topk)
            if torch.all(sample == 0):
                break  # eos

            samples.append(sample)

            curr_tokens = torch.cat([sample, torch.zeros(1, 1).long().to(self.device)], dim=1).unsqueeze(1)
            curr_tokens_mask = torch.cat(
                [torch.ones_like(sample).bool(), torch.zeros(1, 1).bool().to(self.device)], dim=1
            ).unsqueeze(1)
            curr_pos = curr_pos[:, -1:] + 1

        audio = self._audio_tokenizer.decode(torch.stack(samples).permute(1, 2, 0)).squeeze(0).squeeze(0)

        # This applies an imperceptible watermark to identify audio as AI-generated.
        # If using Miso TTS in another application, use your own private key and keep it secret.
        audio, wm_sample_rate = watermark(self._watermarker, audio, self.sample_rate, MISO_TTS_WATERMARK)
        audio = torchaudio.functional.resample(audio, orig_freq=wm_sample_rate, new_freq=self.sample_rate)

        return audio


def _state_dict_from_checkpoint(checkpoint: object) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(checkpoint).__name__}")

    for key in ("state_dict", "model_state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            checkpoint = value
            break

    state_dict = {}
    for key, value in checkpoint.items():
        if torch.is_tensor(value):
            state_dict[key.removeprefix("module.")] = value
    if not state_dict:
        raise ValueError("Checkpoint did not contain any tensor state_dict entries")
    return state_dict


def _load_model(
    model_path_or_repo_id: str,
    config: ModelArgs,
    device: str,
    dtype: torch.dtype,
) -> Model:
    if os.path.isfile(model_path_or_repo_id):
        model_file = model_path_or_repo_id
    elif os.path.isdir(model_path_or_repo_id):
        model_file = os.path.join(model_path_or_repo_id, "model.safetensors")
    else:
        model_file = hf_hub_download(repo_id=model_path_or_repo_id, filename="model.safetensors")

    if os.path.isfile(model_file):
        model = Model(config)
        if model_file.endswith(".safetensors"):
            try:
                from safetensors.torch import load_file
            except ImportError as exc:
                raise ImportError("Install safetensors to load .safetensors checkpoint files") from exc

            state_dict = load_file(model_file, device="cpu")
        else:
            checkpoint = torch.load(model_file, map_location="cpu")
            state_dict = _state_dict_from_checkpoint(checkpoint)
        model.load_state_dict(state_dict)
    else:
        raise FileNotFoundError(f"Could not resolve model checkpoint: {model_path_or_repo_id}")

    model.to(device=device, dtype=dtype)
    model.eval()
    return model


def load_miso_8b(
    device: str = "cuda",
    model_path_or_repo_id: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Generator:
    source = model_path_or_repo_id or os.environ.get("MISO_TTS_8B_MODEL", DEFAULT_MISO_TTS_REPO_ID)
    model = _load_model(source, MISO_TTS_8B_CONFIG, device=device, dtype=dtype)
    return Generator(model)
