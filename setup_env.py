"""
setup_env.py — TrainerXL environment bootstrap (hardware-aware).

Detects the GPU backend (CUDA / ROCm / CPU) and installs the matching PyTorch
build, the app deps (gradio/pyyaml), and the vendored sd-scripts engine deps
into the active venv. Run by trainerxl.bat on first launch (inside .venv).

NOTE: exact wheel channels (CUDA cu124, ROCm rocm6.2) may need adjusting to your
driver/toolkit — edit TORCH_INDEX below if `import torch` fails after install.

Designed by: Zero | Built by: Jarvis (TrainerXL)
"""
import os
import sys
import shutil
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))

# PyTorch wheel channel per backend. Adjust the CUDA/ROCm version to your system.
TORCH_INDEX = {
    "cuda": "https://download.pytorch.org/whl/cu124",
    "rocm": "https://download.pytorch.org/whl/rocm6.2",
    "cpu":  "https://download.pytorch.org/whl/cpu",
}


def _has(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def detect_backend() -> str:
    """Return 'cuda', 'rocm', or 'cpu' based on available hardware/tools."""
    # NVIDIA → CUDA
    if _has("nvidia-smi"):
        try:
            subprocess.run(["nvidia-smi"], capture_output=True, timeout=15)
            return "cuda"
        except Exception:
            pass
    # AMD → ROCm (tooling present)
    if _has("rocminfo") or _has("hipInfo") or _has("rocm-smi"):
        return "rocm"
    # Windows: probe the video controller name as a fallback
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["wmic", "path", "win32_VideoController", "get", "name"],
                capture_output=True, text=True, timeout=15).stdout.lower()
            if "nvidia" in out:
                return "cuda"
            if "amd" in out or "radeon" in out:
                return "rocm"
        except Exception:
            pass
    return "cpu"


def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", *args])


def main():
    backend = detect_backend()
    print(f"[TrainerXL] detected GPU backend: {backend.upper()}")
    if backend == "rocm" and os.name == "nt":
        print("[TrainerXL] WARNING: AMD on Windows has no official ROCm torch wheels — "
              "you may need ZLUDA or torch-directml. Proceeding with the ROCm channel; "
              "edit TORCH_INDEX in setup_env.py if `import torch` fails.")

    pip("install", "--upgrade", "pip")

    # 1) PyTorch matched to hardware (largest download — can take several minutes)
    print(f"[TrainerXL] installing torch for {backend} ...")
    pip("install", "torch", "torchvision", "--index-url", TORCH_INDEX[backend])

    # 2) App deps (the preview/web UI — pure Python, no torch needed)
    pip("install", "-r", os.path.join(ROOT, "requirements.txt"))

    # 3) Vendored engine (sd-scripts) deps — minus the torch family already installed
    req = os.path.join(ROOT, "engine", "sd-scripts", "requirements.txt")
    if os.path.exists(req):
        skip = ("torch", "torchvision", "torchaudio", "xformers", "-e", ".")
        keep = []
        for line in open(req, encoding="utf-8"):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if any(s.lower().startswith(p) for p in skip):
                continue
            keep.append(s)
        if keep:
            print(f"[TrainerXL] installing {len(keep)} engine deps ...")
            pip("install", *keep)

    # 4) Training essentials
    pip("install", "accelerate", "bitsandbytes")
    print(f"[TrainerXL] environment ready ({backend}).")


if __name__ == "__main__":
    main()
