"""
training_spec.py — engine-neutral LoRA training spec for TrainerXL.

The embedded calculator (calc_engine.calc_ko) produces the numbers; this spec is
the contract the translator turns into a kohya sd-scripts command + dataset TOML.
All paths are Goliath-local (I:\\...) — the calculator already emits local drive
letters, so no path translation is needed here.

Designed by: Zero | Built by: Jarvis (TrainerXL)
"""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict, field
from typing import Optional


@dataclass
class TrainingSpec:
    # ── identity / paths (Goliath-local I:\) ──
    name: str                                   # output LoRA name
    model_type: str = "sdxl"                    # sdxl | flux | sd3 | sd15
    base_model_path: str = ""                   # I:\model\...safetensors
    dataset_dir: str = ""                       # folder of images + .txt captions
    output_dir: str = ""                        # where the LoRA is written

    # ── image / bucket ──
    resolution: int = 1024
    min_bucket_reso: int = 256
    max_bucket_reso: int = 2048
    flip_x: bool = False     # horizontal mirror  -> kohya flip_aug
    flip_y: bool = False     # vertical flip      -> no native kohya flag yet

    # ── network (rank curve from calc) ──
    linear_rank: int = 32
    conv_rank: int = 16
    net_alpha: int = 32                         # kohya alpha=rank convention

    # ── training magnitude (from calc_ko) ──
    steps: int = 1000                           # -> --max_train_steps (repeats=1)
    repeats: int = 1
    epochs: Optional[int] = None                # optional; Steps is the primary control
    lr: float = 1e-4                            # unet LR
    te_lr: float = 1e-5                         # text-encoder LR (lr/10); 0 = TE off
    optimizer: str = "AdamW8bit"
    scheduler: str = "cosine_with_restarts"
    loss_type: str = "l2"                  # l2 (MSE) | huber | smooth_l1
    grad_accum: int = 1
    batch_size: int = 2
    weight_decay: float = 0.01
    caption_dropout: float = 0.05
    noise_offset: float = 0.1
    min_snr: int = 5
    mixed_precision: str = "bf16"
    seed: int = 42
    gradient_checkpointing: bool = True   # off = faster on big VRAM, OOM risk
    auto_balance: bool = True             # multi-folder: per-folder repeats to equalise exposure
    loraplus: bool = False                # LoRA+ (separate up/down LR scaling) — experimental, default off
    loraplus_ratio: int = 16              # recommended baseline ratio when loraplus is on

    # ── checkpointing ──
    max_saves: int = 5
    save_every_steps: int = 0        # if >0, used directly; else steps // max_saves

    # ── sampling (optional) ──
    sample_prompts: list[str] = field(default_factory=list)
    sample_every: int = 0                       # 0 = off

    # ── provenance (from calculator; ignored by kohya) ──
    lora_type: str = "character"
    tos: float = 0.0
    factor: float = 1.0

    # ── IO ──
    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "TrainingSpec":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))

    @classmethod
    def from_calc_ko(cls, ko: dict, *, name: str, base_model_path: str,
                     dataset_dir: str, output_dir: str, lora_type: str = "character",
                     factor: float = 1.0, model_type: str = "sdxl",
                     resolution: int = 1024, min_bucket_reso: int = 256,
                     max_bucket_reso: int = 2048, batch_size: int = 2,
                     sample_prompts: Optional[list[str]] = None) -> "TrainingSpec":
        """Build a spec straight from a calc_engine.calc_ko() result dict + I:\\ paths.
        Note: calc_ko returns lr/te_lr as formatted strings — float() handles them."""
        return cls(
            name=name, model_type=model_type, base_model_path=base_model_path,
            dataset_dir=dataset_dir, output_dir=output_dir, resolution=resolution,
            min_bucket_reso=min_bucket_reso, max_bucket_reso=max_bucket_reso,
            linear_rank=int(ko["linear_rank"]), conv_rank=int(ko["conv_rank"]),
            net_alpha=int(ko.get("net_alpha", ko["linear_rank"])),
            steps=int(ko["steps"]), repeats=int(ko.get("repeats", 1)),
            epochs=int(ko["epochs"]) if ko.get("epochs") else None,
            lr=float(ko["lr"]), te_lr=float(ko.get("te_lr", 0) or 0),
            optimizer=ko.get("optimizer", "AdamW8bit"),
            scheduler=ko.get("scheduler", "cosine_with_restarts"),
            grad_accum=int(ko.get("grad_accum", 1)), batch_size=batch_size,
            weight_decay=float(ko.get("weight_decay", 0.01)),
            caption_dropout=float(ko.get("caption_dropout", 0.05)),
            noise_offset=float(ko.get("noise_offset", 0.1)),
            min_snr=int(ko.get("min_snr", 5)),
            max_saves=int(ko.get("max_saves", 5)),
            sample_prompts=sample_prompts or [],
            lora_type=lora_type, tos=float(ko.get("target_tos", 0) or 0), factor=factor,
        )
