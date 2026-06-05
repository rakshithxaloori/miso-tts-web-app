import os
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("NO_TORCH_COMPILE", "1")

import torch
import torchaudio  # type: ignore
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from generator import DEFAULT_MISO_TTS_REPO_ID, Segment, load_miso_8b


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("MISO_TTS_OUTPUT_DIR", BASE_DIR / "output_web"))
MAX_UPLOAD_BYTES = int(os.environ.get("MISO_TTS_MAX_UPLOAD_MB", "512")) * 1024 * 1024

TEXT_EXTENSIONS = {".txt"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_generator = None
_generator_lock = threading.Lock()
_generation_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()

JOB_STAGES = [
    "queued",
    "loading_model",
    "loading_audio",
    "generating_audio",
    "saving_output",
    "complete",
]
MAX_JOB_LOGS = 80


def _debug(message: str, job_id: str | None = None) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    job_part = f" job={job_id[:8]}" if job_id else ""
    print(f"[{stamp}] [miso-web{job_part}] {message}", flush=True)


def _create_job(job_id: str) -> None:
    now = time.time()
    with _jobs_lock:
        _jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "stage": "queued",
            "message": "Files received. Waiting to start.",
            "created_at": now,
            "updated_at": now,
            "result_url": None,
            "result_name": None,
            "error": None,
            "logs": [],
        }


def _set_job(
    job_id: str,
    *,
    status: str | None = None,
    stage: str | None = None,
    message: str | None = None,
    result_url: str | None = None,
    result_name: str | None = None,
    error: str | None = None,
) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return

        if status is not None:
            job["status"] = status
        if stage is not None:
            job["stage"] = stage
        if message is not None:
            job["message"] = message
        if result_url is not None:
            job["result_url"] = result_url
        if result_name is not None:
            job["result_name"] = result_name
        if error is not None:
            job["error"] = error

        job["updated_at"] = time.time()
        if message is not None:
            job["logs"].append(
                {
                    "at": datetime.now().strftime("%H:%M:%S"),
                    "stage": job["stage"],
                    "message": message,
                }
            )
            job["logs"] = job["logs"][-MAX_JOB_LOGS:]

    if message is not None:
        _debug(f"{stage or 'status'}: {message}", job_id=job_id)


def _job_snapshot(job_id: str) -> dict | None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        snapshot = dict(job)
        snapshot["logs"] = list(job["logs"])
    snapshot["elapsed_seconds"] = int(time.time() - snapshot["created_at"])
    snapshot["stages"] = JOB_STAGES
    return snapshot


def _select_device() -> str:
    requested = os.environ.get("MISO_TTS_DEVICE")
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_generator(job_id: str | None = None):
    global _generator
    with _generator_lock:
        if _generator is None:
            device = _select_device()
            model_source = os.environ.get("MISO_TTS_8B_MODEL", DEFAULT_MISO_TTS_REPO_ID)
            _debug(
                "Loading generator from "
                f"{model_source} on {device}. First run may download a 32.8 GB checkpoint.",
                job_id=job_id,
            )
            _generator = load_miso_8b(device=device, model_path_or_repo_id=model_source)
            _debug("Generator loaded and cached.", job_id=job_id)
        else:
            _debug("Using cached generator.", job_id=job_id)
        return _generator


def _validate_upload(file: FileStorage | None, extensions: set[str], label: str) -> FileStorage:
    if file is None or not file.filename:
        raise ValueError(f"{label} is required.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in extensions:
        allowed = ", ".join(sorted(extensions))
        raise ValueError(f"{label} must use one of these extensions: {allowed}.")
    return file


def _save_upload(file: FileStorage, directory: Path) -> Path:
    filename = secure_filename(file.filename or "upload")
    if not filename:
        filename = "upload"
    path = directory / filename
    file.save(path)
    return path


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            text = raw.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Text file must be UTF-8 or Windows-1252 encoded.")

    if not text:
        raise ValueError("Text file is empty.")
    return text


def _load_prompt_audio_with_ffmpeg(
    path: Path,
    sample_rate: int,
    original_error: BaseException,
) -> torch.Tensor:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError(
            "Reference audio could not be read by torchaudio. Install FFmpeg "
            "to use compressed formats such as .m4a and .mp3, or upload a WAV file."
        ) from original_error

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]

    try:
        completed = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", errors="replace").strip()
        message = "Reference audio could not be decoded with FFmpeg."
        if detail:
            message = f"{message} {detail}"
        raise ValueError(message) from original_error

    if not completed.stdout:
        raise ValueError("Reference audio decoded to an empty waveform.") from original_error

    return torch.frombuffer(bytearray(completed.stdout), dtype=torch.float32).clone()


def _load_prompt_audio(path: Path, sample_rate: int) -> torch.Tensor:
    try:
        audio, input_sample_rate = torchaudio.load(str(path))
    except Exception as exc:
        return _load_prompt_audio_with_ffmpeg(path, sample_rate, exc)

    if audio.ndim != 2 or audio.size(1) == 0:
        raise ValueError("Reference audio could not be read.")
    mono = audio.mean(dim=0)
    if input_sample_rate != sample_rate:
        mono = torchaudio.functional.resample(
            mono,
            orig_freq=input_sample_rate,
            new_freq=sample_rate,
        )
    return mono


def _number_field(name: str, default: float, minimum: float, maximum: float) -> float:
    value = request.form.get(name, "").strip()
    if not value:
        return default
    parsed = float(value)
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} must be between {minimum:g} and {maximum:g}.")
    return parsed


def _integer_field(name: str, default: int, minimum: int, maximum: int) -> int:
    value = request.form.get(name, "").strip()
    if not value:
        return default
    parsed = int(value)
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return parsed


def _wants_json_response() -> bool:
    return (
        request.headers.get("X-Requested-With") == "fetch"
        or "application/json" in request.headers.get("Accept", "")
    )


def _index_response(
    *,
    error: str | None = None,
    notice: str | None = None,
    result_url: str | None = None,
    result_name: str | None = None,
):
    return render_template(
        "index.html",
        error=error,
        notice=notice,
        result_url=result_url,
        result_name=result_name,
        model_source=os.environ.get("MISO_TTS_8B_MODEL", DEFAULT_MISO_TTS_REPO_ID),
        device=_select_device(),
    )


def _run_generation_job(
    *,
    job_id: str,
    job_dir: Path,
    target_text: str,
    audio_path: Path,
    speaker: int,
    prompt_transcript: str,
    max_audio_length_ms: int,
    temperature: float,
    topk: int,
) -> None:
    try:
        model_source = os.environ.get("MISO_TTS_8B_MODEL", DEFAULT_MISO_TTS_REPO_ID)
        _set_job(
            job_id,
            status="running",
            stage="loading_model",
            message=(
                f"Loading model from {model_source}. First run downloads model.safetensors "
                "which is about 32.8 GB; terminal logs show exact Hugging Face progress."
            ),
        )
        generator = _load_generator(job_id=job_id)

        _set_job(
            job_id,
            status="running",
            stage="loading_audio",
            message=f"Reading and resampling reference audio: {audio_path.name}.",
        )
        prompt_audio = _load_prompt_audio(audio_path, generator.sample_rate)
        _debug(
            f"Reference audio samples={prompt_audio.numel()} sample_rate={generator.sample_rate}",
            job_id=job_id,
        )

        context = [
            Segment(
                speaker=speaker,
                text=prompt_transcript,
                audio=prompt_audio,
            )
        ]

        if _generation_lock.locked():
            _set_job(
                job_id,
                status="running",
                stage="generating_audio",
                message="Waiting for another generation to finish.",
            )

        _set_job(
            job_id,
            status="running",
            stage="generating_audio",
            message=(
                f"Generating audio for {len(target_text)} text characters "
                f"with max length {max_audio_length_ms // 1000}s."
            ),
        )
        with _generation_lock:
            generated_audio = generator.generate(
                text=target_text,
                speaker=speaker,
                context=context,
                max_audio_length_ms=max_audio_length_ms,
                temperature=temperature,
                topk=topk,
                input_adjustment_callback=lambda message: _set_job(
                    job_id,
                    status="running",
                    stage="generating_audio",
                    message=message,
                ),
            )

        output_path = job_dir / "generated.wav"
        _set_job(
            job_id,
            status="running",
            stage="saving_output",
            message=f"Saving generated WAV to {output_path.name}.",
        )
        torchaudio.save(
            str(output_path),
            generated_audio.unsqueeze(0).cpu(),
            generator.sample_rate,
        )

        _set_job(
            job_id,
            status="complete",
            stage="complete",
            message="Audio generated successfully.",
            result_url=f"/outputs/{job_id}/generated.wav",
            result_name="generated.wav",
        )
    except Exception as exc:
        _debug(f"Job failed: {exc}", job_id=job_id)
        traceback.print_exc()
        _set_job(
            job_id,
            status="error",
            stage="error",
            message=str(exc),
            error=str(exc),
        )


@app.get("/")
def index():
    return _index_response()


@app.post("/generate")
def generate():
    try:
        _debug("Received generation request.")
        text_file = _validate_upload(request.files.get("text_file"), TEXT_EXTENSIONS, "Text file")
        audio_file = _validate_upload(request.files.get("audio_file"), AUDIO_EXTENSIONS, "Reference audio")

        max_audio_length_ms = int(_number_field("max_seconds", 20, 1, 90) * 1000)
        temperature = _number_field("temperature", 0.9, 0.1, 2.0)
        topk = _integer_field("topk", 50, 1, 500)
        speaker = _integer_field("speaker", 0, 0, 9)
        prompt_transcript = request.form.get("prompt_transcript", "").strip()

        job_id = uuid.uuid4().hex
        job_dir = OUTPUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        _create_job(job_id)

        _set_job(job_id, stage="queued", message="Saving uploaded files.")
        text_path = _save_upload(text_file, job_dir)
        audio_path = _save_upload(audio_file, job_dir)
        _set_job(job_id, stage="queued", message=f"Reading text file: {text_path.name}.")
        target_text = _read_text(text_path)
        _debug(
            f"Inputs ready text_chars={len(target_text)} audio_file={audio_path.name} "
            f"speaker={speaker} max_ms={max_audio_length_ms} temperature={temperature} topk={topk}",
            job_id=job_id,
        )

        thread = threading.Thread(
            target=_run_generation_job,
            kwargs={
                "job_id": job_id,
                "job_dir": job_dir,
                "target_text": target_text,
                "audio_path": audio_path,
                "speaker": speaker,
                "prompt_transcript": prompt_transcript,
                "max_audio_length_ms": max_audio_length_ms,
                "temperature": temperature,
                "topk": topk,
            },
            daemon=True,
        )
        thread.start()

        if _wants_json_response():
            return jsonify({"ok": True, "job_id": job_id, "status_url": f"/jobs/{job_id}"})

        return _index_response(notice=f"Generation job started: {job_id[:8]}.")
    except Exception as exc:
        _debug(f"Generation request rejected: {exc}")
        if _wants_json_response():
            return jsonify({"ok": False, "error": str(exc)}), 400
        return (_index_response(error=str(exc)), 400)


@app.get("/jobs/<job_id>")
def job_status(job_id: str):
    safe_job_id = secure_filename(job_id)
    if safe_job_id != job_id:
        return jsonify({"ok": False, "error": "Invalid job id."}), 400

    snapshot = _job_snapshot(job_id)
    if snapshot is None:
        return jsonify({"ok": False, "error": "Job not found."}), 404

    snapshot["ok"] = True
    return jsonify(snapshot)


@app.get("/outputs/<job_id>/<filename>")
def outputs(job_id: str, filename: str):
    safe_job_id = secure_filename(job_id)
    safe_filename = secure_filename(filename)
    if safe_job_id != job_id or safe_filename != filename:
        raise ValueError("Invalid output path.")
    return send_from_directory(OUTPUT_DIR / safe_job_id, safe_filename, as_attachment=False)


if __name__ == "__main__":
    app.run(
        host=os.environ.get("FLASK_RUN_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_RUN_PORT", "7860")),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
        threaded=True,
    )
