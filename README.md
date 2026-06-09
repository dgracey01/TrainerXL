# TrainerXL

A clean, **browser-based LoRA trainer** with a familiar AI-Toolkit-style front end and a mature
**kohya `sd-scripts`** engine underneath — *"AI-Toolkit car, kohya engine."* A few sensible inputs on
top, the proven kohya trainer below. **SDXL-first**, with Flux / SD3 / SD1.5 supported via their scripts.

> Designed by **Zero** · Built by **Jarvis**

---

## Highlights

- **Web UI (Gradio)** — run it on the GPU box, drive it from any browser on the LAN.
- **Calculator** — TOS-based auto-sizing: rank curve, conv rank, alpha, steps, learning rate, grad
  accumulation — plus a **history-calibrated ETA** for each run.
- **Training Jobs** — a real queue: add / pause / stop / delete, one job at a time, with a **proper
  shutdown** (tracked child PID → graceful terminate → `taskkill /T /F` of the whole tree, freeing VRAM)
  — the thing AI-Toolkit's cooperative stop flag never does.
- **Dashboard** — live training log, GPU / CPU / RAM monitor, and a browser of produced `.safetensors`.
- **Datasets** — page through a dataset's images and edit **tags / captions** inline; multi-folder
  concept balancing.
- **Settings** — default folders, web-UI port, and fine-tuning defaults (optimizer, gradient
  checkpointing, caption-dropout, multi-folder auto-balance, LoRA+).
- **Lora-Health-ready output** — kohya writes 40+ `ss_*` metadata keys straight into the `.safetensors`,
  so the Lora Health analyzer reads TrainerXL output natively (rank, alpha, LR, optimizer, scheduler, …).

---

## How it fits together

```
Browser (LAN)
    │  http
    ▼
web/app.py              Gradio UI: Calculator · Training Jobs · Dashboard · Datasets · Settings
    │
    ▼
core/
  calc_engine.py        TOS sizing "brain" (rank curve, steps, LR, ETA)   <- shared with the Calculator
  training_spec.py      engine-neutral TrainingSpec (the recipe)
  translator.py         TrainingSpec -> kohya command line + dataset TOML
    │
    ▼
engine/sd-scripts/      VENDORED kohya engine (sdxl_train_network.py & friends, library/, networks/)
    │  subprocess (accelerate launch ...)
    ▼
output/<name>/          .safetensors (+ checkpoints, samples, log.txt)
```

A job's lifecycle: **Calculator** computes a recipe -> **Add to Queue** -> the server-side worker launches
`accelerate launch engine/sd-scripts/sdxl_train_network.py ...` with a generated dataset TOML -> progress
and loss stream to the **Dashboard** -> on completion the LoRA lands in `output/<name>/`.

---

## The Calculator (the brain)

`core/calc_engine.py` is the shared, pure-Python sizing engine.

- **Rank curve** (auto): `rank = floor + (ceiling - floor) * sqrt(images / reference)`, rounded to a
  multiple of 8 and clamped — calibrated from SVD analysis of real LoRAs. Conv rank derives from the linear
  rank; alpha follows rank (kohya `alpha = rank` convention).
- **Steps** drive duration: `steps = images * TOS / effective_batch * factor` -> kohya `--max_train_steps`
  (`num_repeats = 1` by default; repeats/epochs are advanced multi-concept controls).
- **TOS targets are fixed constants** and must not be changed: character **150**, concept **48**,
  style **240**, outfit **113**, pose **130**.
- **ETA** (`DD:HH`): each completed run logs its **steps/hour** to `times/`. The Calculator and each queued
  job show a static ETA = `total_steps / steps_per_hour`, averaged over **config-matched** prior runs
  (same model + rank + effective batch; tiered fallback to a global average). On first launch the history
  is **seeded** from finished LoRAs already in your output folder, so the ETA has a starting point.

> ETA depends on per-step compute (resolution / rank / effective batch / model), **not** on LoRA *type* —
> two same-config runs of different types train at the same speed.

---

## Multi-folder datasets (concept balancing)

Point a dataset at a folder that **contains subfolders** and each image-containing subfolder becomes its
own kohya **subset**. With auto-balance on (Settings -> Fine Tuning), per-folder `num_repeats` are computed
so each subfolder's exposure is equalized toward the largest — turn it off for natural (all repeats = 1).
The Calculator reports the effective image count after balancing.

---

## Install & run

**Requirements**

- **Python 3.10+** on `PATH`.
- A GPU: **NVIDIA (CUDA)** or **AMD (ROCm)** recommended; **CPU** works but is slow.
- A few GB free for the venv + PyTorch.

**First launch**

```bat
trainerxl.bat
```

On first run this creates a local **`.venv`** and runs `setup_env.py`, which **detects the GPU backend
(CUDA / ROCm / CPU)**, installs the matching PyTorch build, the app deps (`gradio`, `pyyaml`, `psutil`),
and the vendored engine's deps (diffusers / transformers / accelerate / bitsandbytes for AdamW8bit). This
download is large and can take several minutes. After it succeeds, TrainerXL is self-contained.

**Subsequent launches** start immediately and serve the web app:

```
On this PC:        http://localhost:7860
From the network:  http://<HOSTNAME>:7860
```

The port is configurable in **Settings -> Network** (handy if 7860 is taken, e.g. by SD.Next).

> **AMD on Windows:** there are no official ROCm torch wheels for Windows — `setup_env.py` warns and you
> may need a ROCm SDK / TheRock wheels, DirectML, or ZLUDA. Edit `TORCH_INDEX` in `setup_env.py` if
> `import torch` fails after install.

---

## Output & Lora Health

Each run writes to `output/<name>/`:

- the final `<name>.safetensors` plus intermediate `...-stepNNNNNNNN.safetensors` checkpoints,
- a `log.txt` (kohya console, incl. the loss curve), and
- `samples/` if sample generation is enabled (one set per checkpoint).

Because kohya embeds rich `ss_*` metadata in the `.safetensors`, the **Lora Health** analyzer detects
TrainerXL output as **kohya** and applies full scoring with no extra files needed.

---

## Repository layout

```
TrainerXL/
├─ trainerxl.bat          # launcher — first run builds the venv, then serves the web app
├─ setup_env.py           # hardware-aware bootstrap (CUDA / ROCm / CPU -> torch + deps)
├─ requirements.txt       # app deps (gradio, pyyaml, psutil)
├─ core/
│  ├─ calc_engine.py      # TOS sizing brain (rank curve, steps, LR, ETA) — shared w/ Calculator
│  ├─ training_spec.py    # engine-neutral TrainingSpec (+ JSON IO)
│  └─ translator.py       # TrainingSpec -> kohya command + dataset TOML
├─ web/
│  └─ app.py              # the Gradio web app (all five tabs + the queue worker)
└─ engine/
   └─ sd-scripts/         # VENDORED kohya engine (train scripts, library/, networks/)
```

**Created at runtime / not tracked** (see `.gitignore`): `.venv/`, `datasets/`, `output/`, `times/`,
`jobs/`, `logs/`, `models/`, `.trainerxl_state.json`, `last_device.txt`.

---

## Notes

- The kohya engine is **vendored** (a frozen snapshot) so TrainerXL is self-contained — no separate
  kohya install needed.
- Primary trainer: `engine/sd-scripts/sdxl_train_network.py`. Flux / SD3 / SD1.5 use their respective
  `*_train_network.py` scripts.
- Textual-inversion / embedding training scripts ship with the engine but aren't wired into the UI yet.

---

*Designed by Zero · Built by Jarvis.*
