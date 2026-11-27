"""
cloud_server.py — Voice Studio Cloud API for RunPod GPU deployment.

Endpoints:
  GET  /health         — check if model is loaded and ready (poll this!)
  POST /generate       — voice cloning (returns job_id immediately)
  GET  /status/{job_id} — check generation progress
  GET  /result/{job_id} — download finished audio
  POST /tts            — pure TTS without reference audio
"""
from __future__ import annotations

import os, re, sys, threading, tempfile, time, uuid, warnings, shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# ── Brotli / httpx compatibility patch ──────────────────────────────────────────
# httpx / httpx2 incorrectly pass output_buffer_limit keyword argument to brotli.Decompressor.process(),
# which throws "TypeError: process() takes no keyword arguments" when Google's brotli C-extension is used.
def _patch_brotli():
    for pkg in ("httpx", "httpx2"):
        try:
            mod = __import__(f"{pkg}._decoders", fromlist=["BrotliDecoder"])
            orig_init = mod.BrotliDecoder.__init__
            def make_init(orig):
                def new_init(self, *a, **k):
                    orig(self, *a, **k)
                    fn = self._decompress
                    self._decompress = lambda data, *args, **kwargs: fn(data)
                return new_init
            mod.BrotliDecoder.__init__ = make_init(orig_init)
        except Exception:
            pass

_patch_brotli()

ROOT = Path(__file__).resolve().parent.parent
VOXCPM_DIR = ROOT / "VoxCPM"
SRC_DIR = VOXCPM_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from voxcpm import VoxCPM
warnings.filterwarnings("ignore")

MODEL_PATH = os.environ.get("MODEL_PATH", str(VOXCPM_DIR / "pretrained_models" / "VoxCPM2"))
OUTPUT_DIR = Path("/tmp/voice-studio-outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── VPS-side combining feature flag ─────────────────────────────────────
# When True: chunks saved individually, VPS combines them (GPU freed sooner).
# When False (default): old behaviour — RunPod combines everything.
COMBINE_ON_VPS = os.environ.get("COMBINE_ON_VPS", "false").lower() == "true"
CHUNK_DIR = Path("/tmp/voice-studio-chunks")
CHUNK_DIR.mkdir(parents=True, exist_ok=True)

QUALITY_PRESETS = {
    "Fast": {"inference_timesteps": 6, "cfg_value": 1.8},
    "Balanced": {"inference_timesteps": 10, "cfg_value": 2.0},
    "High Similarity": {"inference_timesteps": 16, "cfg_value": 2.3},
}

STYLE_PRESETS = {
    "Natural": "natural spoken delivery, clear and grounded",
    "pure_clone": "",
    "audiobook": "audiobook narration, steady and calm tone, consistent pacing and tempo throughout, clear articulation",
    "documentary": "documentary narration delivery, deep, composed, serious tone",
    "storyteller": "warm storyteller delivery, grounded, expressive, gentle pauses",
    "news": "news anchor, crisp articulation, professional authoritative tone, steady rhythmic delivery",
    "calm": "slow and steady pacing, relaxed calm tone, unhurried cadence",
    "conversational": "conversational tone, friendly and warm, clear pronunciation, natural steady cadence",
    "dramatic": "deep narrative voice, measured tempo, serious and steady delivery",
}

SPEED_INSTRUCTIONS: dict[str, str] = {
    "Normal":  "",
    "Slower":  "speak slowly, calm and clear pacing",
    "Slowest": "speak very slowly, calm and clear pacing",
}

_model = None
_status = "starting"
_status_detail = ""

MAX_REF_DURATION = 10.0
SILENCE_GAP = 0.3

# ─── In-memory job store ──────────────────────────────────────────────────
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_gpu_lock = threading.Lock()

# Clean up old jobs after 10 minutes
_JOB_TTL = 600


def _cleanup_expired_jobs():
    """Remove jobs older than JOB_TTL."""
    now = time.time()
    with _jobs_lock:
        expired = [jid for jid, j in _jobs.items() if now - j.get("created_at", 0) > _JOB_TTL]
        for jid in expired:
            # Delete result file if it exists
            path = _jobs[jid].get("result_path", "")
            if path:
                Path(path).unlink(missing_ok=True)
            del _jobs[jid]


def _trim_audio(path, max_duration=MAX_REF_DURATION):
    info = sf.info(path)
    if info.duration <= max_duration:
        return path
    audio, sr = sf.read(path)
    audio = audio[:int(max_duration * sr)]
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, audio, sr)
    tmp.close()
    return tmp.name


def _split_sentences(text: str, max_chars: int = 300) -> list[str]:
    """Split text by sentence boundaries (Burmese-prioritized), keeping chunks under safe length without repetition."""
    text = text.strip()
    if not text:
        return []

    # Check if text contains Burmese characters
    is_burmese = any('\u1000' <= ch <= '\u109f' for ch in text)
    # Burmese text requires shorter chunks (max 180 chars) to prevent attention drift & token runaway
    effective_max_chars = min(max_chars, 180) if is_burmese else max_chars

    # 1. Normalize line endings
    text = re.sub(r"\r\n|\r", "\n", text)

    # 2. Split on sentence boundaries: Burmese '။', English '.', '!', '?', newlines '\n'
    # Use capturing group to keep delimiters attached
    tokens = re.split(r"([။.!?\n]+)", text)
    raw_sentences = []
    for i in range(0, len(tokens), 2):
        chunk_text = tokens[i]
        delim = tokens[i + 1] if i + 1 < len(tokens) else ""
        s = (chunk_text + delim).strip()
        if s:
            raw_sentences.append(s)

    # 3. For any sentence longer than effective_max_chars, split on clause boundaries
    atomic_parts = []
    for s in raw_sentences:
        if len(s) <= effective_max_chars:
            atomic_parts.append(s)
        else:
            # Split by Burmese comma '၊' or English comma ',', ';'
            clause_tokens = re.split(r"([၊,;]+)", s)
            clause_parts = []
            for j in range(0, len(clause_tokens), 2):
                ct = clause_tokens[j]
                cd = clause_tokens[j + 1] if j + 1 < len(clause_tokens) else ""
                part = (ct + cd).strip()
                if part:
                    clause_parts.append(part)

            for cp in clause_parts:
                if len(cp) <= effective_max_chars:
                    atomic_parts.append(cp)
                else:
                    # Split by whitespace
                    words = cp.split()
                    if len(words) > 1:
                        w_buf = ""
                        for w in words:
                            cand = f"{w_buf} {w}".strip() if w_buf else w
                            if len(cand) <= effective_max_chars:
                                w_buf = cand
                            else:
                                if w_buf:
                                    atomic_parts.append(w_buf)
                                w_buf = w
                        if w_buf:
                            atomic_parts.append(w_buf)
                    else:
                        # Fallback for continuous unbroken string: break cleanly at safe character boundaries
                        rem = cp
                        while len(rem) > effective_max_chars:
                            split_idx = -1
                            # Look backwards from effective_max_chars down to 50% for a base consonant / whitespace
                            for k in range(effective_max_chars, int(effective_max_chars * 0.5), -1):
                                ch = rem[k]
                                prev_ch = rem[k - 1]
                                # Safe break: base Burmese consonant NOT preceded by virama (1039) or asat (103A)
                                is_burmese_base = ('\u1000' <= ch <= '\u1021' or '\u1023' <= ch <= '\u102a') and prev_ch not in ('\u1039', '\u103a')
                                is_ascii_break = ch.isspace() or prev_ch.isspace()
                                if is_burmese_base or is_ascii_break:
                                    split_idx = k
                                    break
                            if split_idx == -1:
                                split_idx = effective_max_chars
                            atomic_parts.append(rem[:split_idx].strip())
                            rem = rem[split_idx:].strip()
                        if rem:
                            atomic_parts.append(rem)

    # 4. Sequentially merge atomic parts into optimal chunks <= effective_max_chars
    chunks = []
    buf = ""
    for p in atomic_parts:
        if not buf:
            buf = p
        else:
            cand = f"{buf} {p}".strip()
            if len(cand) <= effective_max_chars:
                buf = cand
            else:
                chunks.append(buf)
                buf = p
    if buf:
        chunks.append(buf)

    # 5. Ensure every chunk strictly terminates with valid sentence punctuation
    final_chunks = []
    for c in chunks:
        c = c.strip()
        if not c:
            continue
        if is_burmese:
            # Strip trailing commas, periods, or ellipsis, and ensure strictly ends with ။
            c = re.sub(r"[.၊,…\s]+$", "", c).strip()
            if not c.endswith("။"):
                c += "။"
        else:
            if not re.search(r"[.!?]$", c):
                c += "."
        final_chunks.append(c)

    return final_chunks


def _bootstrap_model():
    global _model, _status, _status_detail
    if _model is not None:
        _status = "ready"
        _status_detail = "Model loaded and ready!"
        return
    if _status in ("loading", "downloading"):
        print("[Voice Studio] Model is already loading/downloading, skipping duplicate bootstrap.")
        return
    model_dir = Path(MODEL_PATH)
    if not model_dir.exists() or not any(model_dir.iterdir()):
        _status = "downloading"
        _status_detail = f"Downloading VoxCPM2 to {model_dir} (~5-7GB, first time only)..."
        print(f"[Voice Studio] {_status_detail}")
        try:
            from huggingface_hub import snapshot_download
            model_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download("openbmb/VoxCPM2", local_dir=str(model_dir))
            print(f"[Voice Studio] Download complete! Saved to {model_dir}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            _status = "error"
            _status_detail = f"Download failed: {e}"
            print(f"[Voice Studio] {_status_detail}")
            return
    else:
        print(f"[Voice Studio] Model found at {model_dir} — skipping download")
    _status = "loading"
    _status_detail = f"Loading model from {MODEL_PATH}..."
    print(f"[Voice Studio] {_status_detail}")
    try:
        _model = VoxCPM.from_pretrained(hf_model_id=MODEL_PATH, load_denoiser=False)
        _status = "ready"
        _status_detail = "Model loaded and ready!"
        print(f"[Voice Studio] {_status_detail}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        _status = "error"
        _status_detail = f"Model load failed: {e}"
        print(f"[Voice Studio] {_status_detail}")


def _do_combine(job_id: str, all_wavs: list, sample_rate: int):
    """Combine wav chunks on RunPod (fallback or default path)."""
    silence = np.zeros(int(SILENCE_GAP * sample_rate), dtype=np.float32)
    combined = all_wavs[0]
    for wav in all_wavs[1:]:
        combined = np.concatenate([combined, silence, wav])
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = OUTPUT_DIR / f"clone-{timestamp}.wav"
    sf.write(str(out_path), combined, sample_rate)
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["result_path"] = str(out_path)


def _format_chunk_for_tts(chunk: str, style_desc: str = "", is_last: bool = False) -> str:
    """Format chunk text with style instructions, punctuation safeguards, and clean termination."""
    c = chunk.strip()
    is_burmese = any('\u1000' <= ch <= '\u109f' for ch in c)

    # Ensure chunk ends with appropriate sentence terminator if missing
    if c and not re.search(r"[။၊.!?…]$", c):
        c += "။" if is_burmese else "."

    # Burmese punctuation normalization: if it ends in English period or comma, normalize to Burmese terminator
    if is_burmese:
        c = re.sub(r"[.၊,…]+\s*$", "။", c)

    # Clean stripped text — do NOT add trailing space cushions which cause autoregressive hallucination
    c = c.strip()

    # For Burmese text, never prepend English style instructions (e.g. "audiobook narration...")
    # Multilingual models like VoxCPM will read English text in parentheses aloud before the Burmese sentence!
    if style_desc and style_desc.strip() and not is_burmese:
        return f"({style_desc.strip()}) {c}"
    return c


def _apply_chunk_audio_enhancements(wav: np.ndarray, sample_rate: int, is_last: bool = False) -> np.ndarray:
    """Apply a smooth 25ms cosine fade-out and optional trailing room silence to the final chunk."""
    if wav is None or len(wav) == 0:
        return wav

    # 25ms micro fade-out to prevent abrupt DC clicks / mid-syllable square cutoff
    fade_len = int(sample_rate * 0.025)
    if len(wav) > fade_len * 2 and fade_len > 0:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade_len)))
        wav = wav.copy()
        wav[-fade_len:] *= fade_curve.astype(wav.dtype)

    # On the very last chunk of the script, add 0.4s of clean room tone/silence so the final word
    # decays naturally and browser/audio DACs never chop the ending during playback
    if is_last:
        tail_silence = np.zeros(int(0.4 * sample_rate), dtype=wav.dtype)
        wav = np.concatenate([wav, tail_silence])

    return wav


def _run_generation(job_id: str, chunks: list[str], ref_path: str, style_desc: str,
                    quality_params: dict, temp_files: list[str],
                    prompt_text: str = "", seed: int = 42,
                    context_chaining: bool = False):
    """Background generation worker — runs in a daemon thread."""
    try:
        sample_rate = None
        all_wavs = []
        chunk_dir = CHUNK_DIR / job_id
        if COMBINE_ON_VPS:
            chunk_dir.mkdir(parents=True, exist_ok=True)

        for i, chunk in enumerate(chunks):
            with _jobs_lock:
                if _jobs.get(job_id, {}).get("cancelled"):
                    _jobs[job_id]["status"] = "cancelled"
                    shutil.rmtree(str(chunk_dir), ignore_errors=True)
                    return

            is_last = (i == len(chunks) - 1)
            formatted = _format_chunk_for_tts(chunk, style_desc, is_last=is_last)

            gen_params = dict(quality_params)

            # Deterministic, consistent generation:
            # Seed torch and numpy before EACH chunk so that speaker pitch and onset timbre
            # remain consistent across chunks without random drift
            if seed is not None and seed >= 0:
                import random
                import torch
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                np.random.seed(seed % (2**32 - 1))
                random.seed(seed)

            # Safe max_len guard: prevent autoregressive runaway loops and CUDA assertion out-of-bounds (tmp5 < 8192)
            # 1 char of text roughly equals 1-2 frames; 3.5x provides generous margin, clamped to max 600 frames
            chunk_max_len = min(max(int(len(formatted) * 3.5), 180), 600)
            gen_params.setdefault("max_len", chunk_max_len)

            # Pristine Voice Cloning: reference_wav_path isolates timbre without repeating reference words
            # Serialize GPU inference so cancelled/overlapping jobs never corrupt shared KV-cache
            with _gpu_lock:
                with _jobs_lock:
                    if _jobs.get(job_id, {}).get("cancelled"):
                        _jobs[job_id]["status"] = "cancelled"
                        shutil.rmtree(str(chunk_dir), ignore_errors=True)
                        return
                wav = _model.generate(
                    text=formatted,
                    reference_wav_path=ref_path,
                    retry_badcase=True,
                    **gen_params,
                )

            if sample_rate is None:
                sample_rate = _model.tts_model.sample_rate

            wav = _apply_chunk_audio_enhancements(wav, sample_rate, is_last=is_last)
            all_wavs.append(wav)

            # Save chunk to disk immediately (VPS combining mode)
            if COMBINE_ON_VPS:
                sf.write(str(chunk_dir / f"chunk_{i:04d}.wav"), wav, sample_rate)

            import torch
            torch.cuda.empty_cache()

            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["progress"] = {"done": i + 1, "total": len(chunks)}

        # All chunks generated
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["status"] = "combining"

        if COMBINE_ON_VPS:
            # Signal VPS to take over; include metadata it needs to combine
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "chunks_ready"
                    _jobs[job_id]["chunk_count"] = len(chunks)
                    _jobs[job_id]["sample_rate"] = sample_rate

            # Wait up to 90 s for VPS to fetch chunks, then fallback to RunPod combining
            for _ in range(90):
                time.sleep(1)
                with _jobs_lock:
                    fetched = _jobs.get(job_id, {}).get("chunks_fetched", False)
                if fetched:
                    print(f"[VPS combine] Chunks fetched by VPS for job {job_id}")
                    break
            else:
                print(f"[VPS combine] Timeout — falling back to RunPod combining for job {job_id}")
                _do_combine(job_id, all_wavs, sample_rate)

            # Cleanup chunk files
            shutil.rmtree(str(chunk_dir), ignore_errors=True)
        else:
            # Old behaviour: combine on RunPod
            _do_combine(job_id, all_wavs, sample_rate)

    except Exception as e:
        global _status, _status_detail
        err_msg = str(e)
        if "device-side assert" in err_msg or "CUDA error" in err_msg:
            _status = "error"
            _status_detail = "CUDA kernel crashed — restart required"
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["status"] = "error"
                _jobs[job_id]["error"] = err_msg
    finally:
        for f in temp_files:
            Path(f).unlink(missing_ok=True)


app = FastAPI(title="Voice Studio Cloud API", version="2.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
async def startup_event():
    if _model is None and _status not in ("loading", "ready"):
        threading.Thread(target=_bootstrap_model, daemon=True).start()
    print(f"[Voice Studio] Server startup event triggered. Model ready: {_model is not None}")


@app.get("/health")
async def health_check():
    return {"status": _status, "detail": _status_detail, "ready": _status == "ready"}


@app.post("/generate")
async def generate_cloned_voice(
    text: str = Form(...),
    reference_audio: UploadFile = File(...),
    quality: str = Form("Balanced"),
    style: str = Form("Natural"),
    custom_style: str = Form(""),
    speed: str = Form("Normal"),
    prompt_text: str = Form(""),
    seed: int = Form(42),
    context_chaining: bool = Form(True),
):
    if _status != "ready":
        raise HTTPException(status_code=503, detail=f"Model not ready. Status: {_status}")
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text is required")

    # Style instruction: NEVER default to prepending English instructions to Burmese text
    if custom_style.strip():
        style_desc = custom_style.strip()
    elif style and style not in ("Natural", "Pure", "pure_clone"):
        style_desc = STYLE_PRESETS.get(style, "")
    else:
        style_desc = ""

    quality_params = dict(QUALITY_PRESETS.get(quality, QUALITY_PRESETS["Balanced"]))

    speed_instruction = SPEED_INSTRUCTIONS.get(speed, "")
    if speed_instruction and style_desc:
        style_desc = f"{speed_instruction}, {style_desc}"
    elif speed_instruction:
        style_desc = speed_instruction

    suffix = Path(reference_audio.filename or "ref.wav").suffix or ".wav"
    ref_tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    temp_files = [ref_tmp.name]
    try:
        ref_tmp.write(await reference_audio.read())
        ref_tmp.close()
        ref_path = _trim_audio(ref_tmp.name)

        chunks = _split_sentences(text.strip())
        if not chunks:
            chunks = [text.strip()]

        # Create job and start background generation
        _cleanup_expired_jobs()
        job_id = str(uuid.uuid4())[:8]
        job = {
            "id": job_id,
            "status": "processing",
            "progress": {"done": 0, "total": len(chunks)},
            "error": None,
            "result_path": None,
            "created_at": time.time(),
        }
        with _jobs_lock:
            _jobs[job_id] = job

        threading.Thread(
            target=_run_generation,
            args=(job_id, chunks, ref_path, style_desc, quality_params, temp_files, prompt_text, seed, context_chaining),
            daemon=True,
        ).start()

        return {"job_id": job_id, "status": "processing", "progress": job["progress"]}
    except Exception as e:
        for f in temp_files:
            Path(f).unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Generation setup failed: {str(e)}")


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    _cleanup_expired_jobs()
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired")
    return {
        "job_id": job["id"],
        "status": job["status"],
        "progress": job["progress"],
        "error": job.get("error"),
        # Included when status=chunks_ready so VPS knows how many to fetch
        "chunk_count": job.get("chunk_count"),
        "sample_rate": job.get("sample_rate"),
    }


@app.get("/result/{job_id}")
async def get_result(job_id: str):
    _cleanup_expired_jobs()
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired")
    if job["status"] == "processing":
        return {
            "job_id": job["id"],
            "status": "processing",
            "progress": job["progress"],
        }
    if job["status"] == "error":
        return {"status": "error", "error": job.get("error", "Unknown error")}

    result_path = job.get("result_path", "")
    if not result_path or not Path(result_path).exists():
        raise HTTPException(status_code=500, detail="Result file not found")

    # Remove job after serving result
    with _jobs_lock:
        _jobs.pop(job_id, None)

    return FileResponse(
        path=result_path,
        media_type="audio/wav",
        filename=f"voice-clone-{job_id}.wav",
    )


@app.get("/chunk/{job_id}/{index}")
async def get_chunk(job_id: str, index: int):
    """Serve an individual chunk WAV for VPS-side combining."""
    chunk_path = CHUNK_DIR / job_id / f"chunk_{index:04d}.wav"
    if not chunk_path.exists():
        raise HTTPException(status_code=404, detail=f"Chunk {index} not found for job {job_id}")
    return FileResponse(str(chunk_path), media_type="audio/wav")


@app.post("/chunks-fetched/{job_id}")
async def mark_chunks_fetched(job_id: str):
    """VPS calls this after downloading all chunks — releases the waiting thread."""
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id]["chunks_fetched"] = True
    return {"ok": True}


@app.post("/cancel/{job_id}")
async def cancel_job(job_id: str):
    """Cancel an in-progress generation job cleanly."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return {"ok": True, "detail": "Job already finished or expired"}
        job["cancelled"] = True
        if job["status"] == "processing":
            job["status"] = "cancelled"
    return {"ok": True, "job_id": job_id, "status": "cancelled"}


@app.post("/restart")
async def restart_server():
    """Terminate worker process so Modal / supervisor spins up a clean CUDA container."""
    def _exit_soon():
        time.sleep(0.3)
        os._exit(1)
    threading.Thread(target=_exit_soon, daemon=True).start()
    return {"ok": True, "detail": "Server restarting..."}


@app.post("/tts")
async def text_to_speech(
    text: str = Form(...),
    quality: str = Form("Balanced"),
    style: str = Form("Natural"),
    custom_style: str = Form(""),
    speed: str = Form("Normal"),
):
    if _status != "ready":
        raise HTTPException(status_code=503, detail=f"Model not ready. Status: {_status}")
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text is required")
    style_desc = custom_style.strip() or STYLE_PRESETS.get(style, STYLE_PRESETS["Natural"])
    quality_params = dict(QUALITY_PRESETS.get(quality, QUALITY_PRESETS["Balanced"]))

    speed_instruction = SPEED_INSTRUCTIONS.get(speed, "")
    if speed_instruction:
        style_desc = f"{speed_instruction}, {style_desc}" if style_desc else speed_instruction

    is_burmese = any('\u1000' <= ch <= '\u109f' for ch in text)
    formatted_text = f"({style_desc}){text.strip()}" if (style_desc and not is_burmese) else text.strip()
    try:
        chunk_max_len = min(max(int(len(formatted_text) * 3.5), 180), 600)
        quality_params.setdefault("max_len", chunk_max_len)
        with _gpu_lock:
            wav = _model.generate(text=formatted_text, retry_badcase=True, **quality_params)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = OUTPUT_DIR / f"tts-{timestamp}.wav"
        sf.write(str(out_path), wav, _model.tts_model.sample_rate)
        return FileResponse(path=str(out_path), media_type="audio/wav", filename=f"tts-{timestamp}.wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS failed: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
