"""
modal_server.py — Deploy Voice Studio (VoxCPM2) on Modal Serverless GPUs.

Features:
  - Exposes the exact same FastAPI endpoints (/health, /generate, /status, /result, /chunk)
  - Uses modal.Volume to cache the 6GB VoxCPM2 weights permanently (no redownloads)
  - Auto-scales down to 0 when idle to conserve free credits
  - Keeps warm for 3 minutes between requests for instant multi-chunk responses
  - Includes a standalone CLI test: `modal run backend/modal_server.py`

Usage:
  1. Authenticate: modal setup (or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET)
  2. Test directly: modal run backend/modal_server.py
  3. Deploy web endpoint: modal deploy backend/modal_server.py
"""

import os
from pathlib import Path
import modal

# ── 1. Modal App & Persistent Volume ───────────────────────────────────────────
app = modal.App("voice-studio")
model_volume = modal.Volume.from_name("voxcpm2-model-cache", create_if_missing=True)

MODEL_CACHE_DIR = "/models/VoxCPM2"

# ── 2. Container Environment (PyTorch + CUDA + VoxCPM2 dependencies) ───────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "build-essential")
    .pip_install(
        "torch>=2.5.0",
        "torchaudio",
        index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "transformers<4.49.0",
        "voxcpm",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "python-multipart",
        "soundfile",
        "numpy",
        "requests",
        "huggingface_hub",
        "brotlicffi",
    )
    .run_commands("pip uninstall -y brotli || true")
    .add_local_dir(
        local_path=str(Path(__file__).parent),
        remote_path="/root/backend",
    )
)


# ── 3. Standalone Test Function (Run with: modal run backend/modal_server.py) ──
@app.function(
    image=image,
    gpu="A10G", # 24GB VRAM — Fast & fits within Modal free tier ($30/mo)
    volumes={"/models": model_volume},
    timeout=600,
)
def test_modal_voice(text: str = "မင်္ဂလာပါ။ ဒါကတော့ Modal GPU ပေါ်က စမ်းသပ်ချက် ဖြစ်ပါတယ်။"):
    """Quick CLI sanity test to verify VoxCPM2 synthesizes on Modal GPU."""
    from voxcpm import VoxCPM
    from huggingface_hub import snapshot_download
    import soundfile as sf

    model_dir = Path(MODEL_CACHE_DIR)
    if not model_dir.exists() or not any(model_dir.iterdir()):
        print(f"[Modal] Downloading VoxCPM2 weights to persistent volume: {model_dir}...")
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download("openbmb/VoxCPM2", local_dir=str(model_dir))
        model_volume.commit()
        print("[Modal] Download complete and volume committed!")
    else:
        print("[Modal] Weights found in volume cache — fast load!")

    print("[Modal] Loading VoxCPM2 model...")
    model = VoxCPM.from_pretrained(str(model_dir), load_denoiser=False)

    print(f"[Modal] Synthesizing test text: {text}")
    wav = model.generate(text=text, retry_badcase=True, cfg_value=2.0, inference_timesteps=10)

    out_file = "/tmp/modal_test.wav"
    sf.write(out_file, wav, model.tts_model.sample_rate)
    print(f"[Modal] Successfully generated audio! Length: {len(wav)} samples")

    # Read bytes and return to local machine
    with open(out_file, "rb") as f:
        return f.read()


@app.local_entrypoint()
def main():
    print("Testing VoxCPM2 synthesis on Modal GPU...")
    audio_bytes = test_modal_voice.remote()
    local_out = Path("modal_test_output.wav")
    local_out.write_bytes(audio_bytes)
    print(f"✅ Success! Audio received from Modal and saved to: {local_out.resolve()}")


# ── 4. FastAPI Web App (Stateful Modal Class with @modal.enter) ───────────────
@app.cls(
    image=image,
    gpu="A10G",
    memory=16384,        # 16GB CPU RAM for safe model loading without OOM
    cpu=4.0,             # 4 CPU cores
    volumes={"/models": model_volume},
    timeout=600,
    scaledown_window=300, # Keep warm for 5 minutes after last request
    max_containers=1,     # Exactly 1 container: prevents extra costs and enforces safe sequential queue
)
@modal.concurrent(max_inputs=50)
class VoiceStudioService:
    @modal.enter()
    def setup(self):
        os.environ["MODEL_PATH"] = MODEL_CACHE_DIR
        os.environ["COMBINE_ON_VPS"] = "true"

        # Ensure model weights exist in persistent volume
        model_dir = Path(MODEL_CACHE_DIR)
        if not model_dir.exists() or not any(model_dir.iterdir()):
            from huggingface_hub import snapshot_download
            model_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Modal API] First boot — downloading weights to {model_dir}...")
            snapshot_download("openbmb/VoxCPM2", local_dir=str(model_dir))
            model_volume.commit()

        import sys
        sys.path.insert(0, "/root")
        import backend.cloud_server as cs

        # Synchronously bootstrap model so container only serves HTTP once VoxCPM2 is 100% READY
        print("[Modal API] Pre-loading VoxCPM2 in @modal.enter()...")
        cs._bootstrap_model()
        print(f"[Modal API] Model ready! Status: {cs._status}")

    @modal.asgi_app(label="fastapi-app")
    def web(self):
        import sys
        sys.path.insert(0, "/root")
        from backend.cloud_server import app as server_app
        return server_app
