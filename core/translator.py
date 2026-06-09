"""
translator.py — TrainingSpec -> kohya sd-scripts command + dataset TOML.

This is the engine-swap core: AI-Toolkit-style inputs (carried in the spec)
become a kohya training invocation. Runs ON Goliath, where kohya lives at
I:\\Kohya\\kohya  (X: on other machines == I: locally on Goliath).

v0 — VALIDATE on Goliath first: run `python translator.py <spec.json>` to print
the exact command + write the dataset TOML, eyeball it, then run it manually and
confirm it trains a clean SDXL LoRA. Only after that do we wire the launcher/UI.

Parameter mapping reference: AI_Library/reference/lora-trainers-deep-dive.md
Designed by: Zero | Built by: Jarvis (TrainerXL)
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from training_spec import TrainingSpec

# ── Vendored engine + TrainerXL's own venv ──
# The sd-scripts engine is vendored into TrainerXL (engine/sd-scripts) so the
# original X:\Kohya can be deleted. Paths resolve relative to the TrainerXL root
# at runtime, so there's no hardcoded drive (works as I:\ on Goliath == X:\ elsewhere).
TRAINERXL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SD_SCRIPTS     = os.path.join(TRAINERXL_ROOT, "engine", "sd-scripts")
# TrainerXL's own venv (set up on Goliath from engine/sd-scripts/requirements.txt).
TRAIN_PYTHON   = os.path.join(TRAINERXL_ROOT, ".venv", "Scripts", "python.exe")

_SCRIPT = {
    "sdxl": "sdxl_train_network.py",
    "flux": "flux_train_network.py",
    "sd3":  "sd3_train_network.py",
    "sd15": "train_network.py",
}


# ── multi-folder datasets ────────────────────────────────────────────────────
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUTO_REPEAT_CAP = 10        # safe ceiling so a tiny folder isn't over-repeated (overfit guard)
_SKIP_DIRS = {"_latent_cache", "logs", "samples", "log", "site-packages", "node_modules"}


def discover_image_folders(dataset_dir: str):
    """Every folder (root + descendants) that DIRECTLY contains images — kohya reads
    a subset's image_dir flat (no recursion), so each becomes its own subset. Skips
    cache/sample/log dirs and dot/underscore folders."""
    out = []
    try:
        for dp, dirs, files in os.walk(dataset_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".") and not d.startswith("_")
                       and d.lower() not in _SKIP_DIRS]
            n = sum(1 for f in files if os.path.splitext(f)[1].lower() in _IMG_EXTS)
            if n > 0:
                out.append((dp, n))
    except Exception:
        pass
    return out


def raw_image_count(dataset_dir: str) -> int:
    return sum(n for _, n in discover_image_folders(dataset_dir))


def compute_subsets(dataset_dir: str, auto_balance: bool = True, cap: int = AUTO_REPEAT_CAP):
    """Returns (subsets, effective_total, raw_total). subsets = [(folder, count, repeats)].
    Single folder (or balance off) -> repeats = 1. Multi-folder + balance -> per-folder
    repeats = clamp(round(max_count / count), 1, cap) so each folder's exposure
    (images x repeats) is equalised toward the largest, capped to avoid overfitting."""
    folders = discover_image_folders(dataset_dir)
    raw = sum(n for _, n in folders)
    if not folders:
        return [], 0, 0
    if len(folders) <= 1 or not auto_balance:
        subs = [(f, n, 1) for f, n in folders]
    else:
        target = max(n for _, n in folders)
        subs = [(f, n, max(1, min(int(cap), round(target / n)))) for f, n in folders]
    eff = sum(n * r for _, n, r in subs)
    return subs, eff, raw


def build_dataset_toml(spec: TrainingSpec) -> str:
    """kohya dataset config. Steps (-> --max_train_steps) is the duration control.
    For a multi-folder dataset, emits one [[datasets.subsets]] per image folder with
    auto-balanced num_repeats (Settings → Fine Tuning); a flat dataset = one subset."""
    # kohya only has a horizontal flip (flip_aug). flip_y (vertical) has no native flag.
    flip = "flip_aug = true\n" if getattr(spec, "flip_x", False) else ""
    subs, _eff, _raw = compute_subsets(spec.dataset_dir, getattr(spec, "auto_balance", True))
    if not subs:
        subs = [(spec.dataset_dir, 0, 1)]   # fallback — training will report "no images"
    subset_blocks = ""
    for folder, _n, rep in subs:
        # forward slashes: backslashes are escape sequences in a TOML basic string
        subset_blocks += (
            "\n  [[datasets.subsets]]\n"
            f'  image_dir = "{folder.replace(chr(92), "/")}"\n'
            f"  num_repeats = {rep}\n"
        )
    return (
        "[general]\n"
        "shuffle_caption = false\n"
        'caption_extension = ".txt"\n'
        f"caption_dropout_rate = {spec.caption_dropout}\n"
        f"{flip}\n"
        "[[datasets]]\n"
        f"resolution = {spec.resolution}\n"
        f"batch_size = {spec.batch_size}\n"
        "enable_bucket = true\n"
        f"min_bucket_reso = {spec.min_bucket_reso}\n"
        f"max_bucket_reso = {spec.max_bucket_reso}\n"
        + subset_blocks
    )


def build_command(spec: TrainingSpec, dataset_toml_path: str) -> list[str]:
    """Build the full kohya invocation (accelerate launch <script> ...)."""
    script = _SCRIPT.get(spec.model_type, "sdxl_train_network.py")
    save_every_steps = (spec.save_every_steps if getattr(spec, "save_every_steps", 0)
                        else max(1, spec.steps // max(1, spec.max_saves)))

    # network_args is nargs-style: all key=values must be contiguous after the flag.
    net_args = [f"conv_dim={spec.conv_rank}", f"conv_alpha={max(1, spec.conv_rank)}"]
    if getattr(spec, "loraplus", False):
        net_args.append(f"loraplus_lr_ratio={int(getattr(spec, 'loraplus_ratio', 16))}")

    args = [
        TRAIN_PYTHON, "-m", "accelerate.commands.launch",
        "--num_cpu_threads_per_process", "2",
        os.path.join(SD_SCRIPTS, script),
        "--pretrained_model_name_or_path", spec.base_model_path,
        "--dataset_config", dataset_toml_path,
        "--output_dir", spec.output_dir,
        "--output_name", spec.name,
        "--save_model_as", "safetensors",
        "--network_module", "networks.lora",
        "--network_dim", str(spec.linear_rank),
        "--network_alpha", str(spec.net_alpha),
        "--network_args", *net_args,
        "--max_train_steps", str(spec.steps),
        "--learning_rate", str(spec.lr),
        "--unet_lr", str(spec.lr),
        "--optimizer_type", spec.optimizer,
        "--loss_type", getattr(spec, "loss_type", "l2"),
        "--lr_scheduler", spec.scheduler,
        "--gradient_accumulation_steps", str(spec.grad_accum),
        "--train_batch_size", str(spec.batch_size),
        "--mixed_precision", spec.mixed_precision,
        "--save_precision", "fp16",
        "--min_snr_gamma", str(spec.min_snr),
        "--noise_offset", str(spec.noise_offset),
        "--seed", str(spec.seed),
        "--cache_latents",
        "--cache_latents_to_disk",
        # ── performance (results unchanged — attention math is equivalent) ──
        "--sdpa",                          # PyTorch-native efficient attention (big speed/VRAM win)
        "--highvram",                      # keep models resident on the 24 GB GPU
        "--persistent_data_loader_workers",
        "--max_data_loader_n_workers", "2",
        "--save_every_n_steps", str(save_every_steps),
    ]

    # Gradient checkpointing: on by default (saves VRAM); off is faster on big-VRAM GPUs.
    if getattr(spec, "gradient_checkpointing", True):
        args.append("--gradient_checkpointing")

    # Text encoder: train it if te_lr > 0, else unet-only (AI-Toolkit default behavior)
    if spec.te_lr and spec.te_lr > 0:
        args += ["--text_encoder_lr", str(spec.te_lr)]
    else:
        args += ["--network_train_unet_only"]
        # TE not trained + captions not augmented → cache the text-encoder outputs once,
        # skipping both SDXL TEs' forward pass every step (large speedup). kohya forbids
        # this with caption shuffle/dropout, so gate on caption_dropout == 0.
        if float(getattr(spec, "caption_dropout", 0) or 0) == 0:
            args += ["--cache_text_encoder_outputs", "--cache_text_encoder_outputs_to_disk"]

    if spec.scheduler == "cosine_with_restarts":
        args += ["--lr_scheduler_num_cycles", "3"]

    # Optional sample previews during training
    if spec.sample_every and spec.sample_prompts:
        prompts_file = os.path.join(spec.output_dir, f"{spec.name}_sample_prompts.txt")
        os.makedirs(spec.output_dir, exist_ok=True)
        with open(prompts_file, "w", encoding="utf-8") as f:
            f.write("\n".join(spec.sample_prompts))
        args += ["--sample_prompts", prompts_file,
                 "--sample_every_n_steps", str(spec.sample_every),
                 "--sample_at_first",                 # step-0 baseline (base model + untrained LoRA)
                 "--sample_sampler", "euler_a"]

    return args


def materialize(spec: TrainingSpec, work_dir: str) -> tuple[list[str], str]:
    """Write the dataset TOML into work_dir and return (command, toml_path)."""
    os.makedirs(work_dir, exist_ok=True)
    toml_path = os.path.join(work_dir, f"{spec.name}_dataset.toml")
    with open(toml_path, "w", encoding="utf-8") as f:
        f.write(build_dataset_toml(spec))
    return build_command(spec, toml_path), toml_path


if __name__ == "__main__":
    # De-risk tool: python translator.py <spec.json>  ->  prints command + TOML
    if len(sys.argv) < 2:
        print("usage: python translator.py <spec.json>")
        sys.exit(1)
    spec = TrainingSpec.from_json(sys.argv[1])
    work = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jobs", spec.name)
    cmd, toml_path = materialize(spec, work)
    print("=== dataset TOML ===")
    print(build_dataset_toml(spec))
    print(f"(written to {toml_path})\n")
    print("=== kohya command ===")
    # quote args with spaces for readable copy/paste
    print(" ".join(f'"{a}"' if " " in a else a for a in cmd))
