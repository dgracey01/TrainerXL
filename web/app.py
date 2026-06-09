"""
TrainerXL web app.

Embeds the calculator brain (calc_engine.calc_ko) and the kohya translator to
PREVIEW a training recipe: pick a dataset, see the computed kohya parameters +
the exact sd-scripts command + dataset TOML. No training launch yet (next
milestone — launcher with proper shutdown of the child process tree).

Features:
  - Recurring DARK palette (from Lora Training Suite shared/theme.py).
  - Browse buttons on every path field (server-side folder/file navigator).
  - Image count is DERIVED from the dataset folder (count IMAGE_EXTS, exclude
    tag/.txt files) — same rule the Calculator uses.
  - Remembers the last folders used (so Browse doesn't start from root).
  - Clean "Shut Down" button (stops the server/process).

Pure Python (gradio + pyyaml) — does NOT need torch, so it runs immediately.
Serves on 0.0.0.0 so you can open it from any LAN browser (e.g. THEBEAST).

Designed by: Zero | Built by: Jarvis (TrainerXL)
"""
import os
import re
import sys
import json
import time
import shutil
import socket
import itertools
import threading
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))   # web/
ROOT = os.path.dirname(HERE)                         # TrainerXL/
sys.path.insert(0, os.path.join(ROOT, "core"))

import gradio as gr
from calc_engine import calc_ko, LORA_TYPES, RANK_CAP_OPTIONS, IMAGE_EXTS  # noqa: E402
from training_spec import TrainingSpec                                     # noqa: E402
from translator import (build_command, build_dataset_toml, materialize, SD_SCRIPTS,  # noqa: E402
                        compute_subsets, raw_image_count)

PORT = 7860
STATE_FILE = os.path.join(HERE, ".trainerxl_state.json")
MODEL_EXTS = {".safetensors", ".ckpt", ".sft"}

# Standard square training/bucket resolutions per model family, grounded in each
# model's native training resolution (SD1.5 512px · SDXL 1024px/1MP · FLUX 1024px
# multi-aspect to ~2MP · SD3.5 1024, Medium trained up to 1440). Shown as checkboxes
# so users pick valid sizes instead of typing arbitrary numbers that may break bucketing.
MODEL_BUCKETS = {
    "SDXL":   [1024, 1152, 1280],
    "SD 1.5": [512, 640, 768],
    "FLUX":   [1024, 1280, 1536],
    "SD 3.x": [1024, 1280, 1440],
}
MODEL_DEFAULT = {"SDXL": [1024], "SD 1.5": [512], "FLUX": [1024], "SD 3.x": [1024]}
MODEL_TYPE = {"SDXL": "sdxl", "SD 1.5": "sd15", "FLUX": "flux", "SD 3.x": "sd3"}
MODEL_FLOOR = {"SDXL": 256, "SD 1.5": 256, "FLUX": 256, "SD 3.x": 256}
MODELS = list(MODEL_BUCKETS.keys())

# Editable training-value fields: Calculate fills them; the user may tinker; training uses them.
OPTIMIZERS = ["AdamW8bit", "AdamW", "Adafactor", "Lion", "Prodigy", "DAdaptation"]
SCHEDULERS = ["cosine_with_restarts", "cosine", "constant", "constant_with_warmup", "linear", "polynomial"]
MIXED_PRECISIONS = ["bf16", "fp16", "no"]
LOSS_TYPES = [("MSE", "l2"), ("Huber", "huber"), ("Smooth L1", "smooth_l1")]
N_PROMPTS = 16           # pool of single-line sample-prompt boxes (kohya has no hard cap)
N_PAGES = 5              # Calculator, Training Jobs, Dashboard, Datasets, Settings
DS_CARDS = 24            # image cards per page on the Datasets tab (6 rows x 4); lazy-loaded
FIELD_DEFAULTS = {
    "steps": 1000, "repeats": 1, "epochs": 0, "save_every": 250, "rank": 32, "conv_rank": 16,
    "net_alpha": 32, "lr": 0.0001, "te_lr": 0.00001, "weight_decay": 0.01, "grad_accum": 1,
    "noise_offset": 0.1, "min_snr": 5, "seed": 42, "caption_dropout": 0.05,
    "optimizer": "AdamW8bit", "scheduler": "cosine_with_restarts", "mixed_precision": "bf16",
}
UP = "⬆  .. (up one level)"

# ── Recurring DARK palette (Lora Training Suite shared/theme.py) ──
BG = "#1a1a2e"; PAN = "#242424"; CAR = "#16213e"; ACC = "#1f6feb"
GRN = "#2ea043"; RED = "#da3633"; MUT = "#444466"; PRI = "#ffffff"
SEC = "#a0a0a0"; AMB = "#EF9F27"; ACC_H = "#185FA5"

CSS = f"""
.gradio-container, body {{
    background: {BG} !important; color: {PRI} !important;
    font-family: Consolas, 'Courier New', monospace !important;
}}
.gradio-container .block, .gradio-container .form, .gradio-container fieldset,
.gradio-container .gr-group, .gradio-container .panel {{
    background: {PAN} !important; border-color: {MUT} !important;
}}
.gradio-container input[type=text], .gradio-container input[type=number],
.gradio-container textarea, .gradio-container select {{
    background: {CAR} !important; color: {PRI} !important;
    border: 2px solid {MUT} !important;
}}
.gradio-container label span, .gradio-container .gr-box > label {{ color: {SEC} !important; }}
/* Markdown inline-code / code blocks (e.g. the path readout on Settings) —
   Gradio gives these a light background; force them onto the dark palette. */
.gradio-container code, .gradio-container pre, .gradio-container tt,
.gradio-container .prose code, .gradio-container .md code {{
    background: {CAR} !important; color: {PRI} !important;
    border: 1px solid {MUT} !important; border-radius: 4px; padding: 1px 5px;
}}
.gradio-container h1, #xl_title {{ color: {PRI} !important; }}
.gradio-container button.primary {{ background: {ACC} !important; color: {PRI} !important; border: none !important; }}
.gradio-container button.primary:hover {{ background: {ACC_H} !important; }}
.gradio-container button.stop {{ background: {RED} !important; color: {PRI} !important; border: none !important; }}
#xl_browser {{ border: 2px solid {ACC} !important; border-radius: 8px !important; }}
#xl_footer {{ justify-content: center; gap: 28px; margin-top: 28px;
    border-top: 1px solid {MUT}; padding-top: 12px; }}
.xl-foot, button.xl-foot, .xl-foot button {{
    background: transparent !important; border: none !important; box-shadow: none !important;
    color: {SEC} !important; font-weight: normal !important; font-size: 13px !important;
    min-width: 0 !important; width: auto !important; flex: 0 0 auto !important; padding: 2px 8px !important;
}}
.xl-foot:hover, button.xl-foot:hover, .xl-foot button:hover {{
    color: {ACC} !important; text-decoration: underline !important; background: transparent !important;
}}
#xl_sidebar {{ background: {CAR} !important; border-right: 1px solid {MUT}; padding: 10px 6px; }}
#xl_sidebar #xl_title {{ font-size: 20px !important; margin: 4px 6px 14px; }}
.xl-nav, .xl-nav button {{ background: transparent !important; border: none !important; box-shadow: none !important;
    color: {SEC} !important; font-weight: normal !important; text-align: left !important;
    justify-content: flex-start !important; width: 100% !important; padding: 8px 10px !important; }}
.xl-nav:hover, .xl-nav button:hover {{ background: transparent !important; color: {PRI} !important; }}
#xl_navspacer {{ min-height: 32vh; }}
#xl_actions {{ justify-content: center; gap: 18px; margin-top: 6px; }}
/* field rows: bottom-align so 1-line and 2-line labels keep their boxes on one line */
.xl-fieldrow {{ align-items: flex-end !important; background: transparent !important; }}
/* normalize every container background to one dark color (kill stray lighter blocks) */
.gradio-container .block, .gradio-container .form, .gradio-container fieldset,
.gradio-container .gr-group, .gradio-container .panel, .gradio-container .gr-box,
.gradio-container .gr-form, .gradio-container .styler, .gradio-container .wrap,
.gradio-container [class*="group"], .gradio-container [class*="block"] {{
    background-color: {BG} !important;
}}
.gradio-container .row, .gradio-container .column,
.gradio-container [class*="-row"], .gradio-container [class*="-column"] {{
    background: transparent !important; border: none !important;
}}
/* An empty HTML/Markdown placeholder (e.g. the dashboard panels before the monitor
   tick, or an unused status line) shouldn't render as a blank dark bar. Collapse it —
   it reappears automatically the instant it receives content. */
.gradio-container .html-container:empty, .gradio-container .prose:empty {{ display: none !important; }}
.gradio-container .block:has(> .html-container:empty),
.gradio-container .block:has(> .md > .prose:empty),
.gradio-container .block:has(> .prose:empty) {{
    display: none !important; min-height: 0 !important; padding: 0 !important;
    border: none !important; box-shadow: none !important; }}
/* Stronger catch — the empty "bars" at the top of Jobs/Dashboard/Datasets are placeholder
   HTML/Markdown whose node holds only whitespace, so :empty above misses them. Collapse any
   block in the main column whose html-container / prose has NO element children (i.e. nothing
   rendered), and equalize it to the dark page so nothing shows. */
#xl_main .block:has(> .html-container:not(:has(*))),
#xl_main .block:has(> .md > .prose:not(:has(*))),
#xl_main .block:has(> .prose:not(:has(*))) {{
    display: none !important; min-height: 0 !important; height: 0 !important;
    padding: 0 !important; margin: 0 !important; background: {BG} !important;
    border: none !important; box-shadow: none !important; }}
/* AI-Toolkit-style cards: a PAN frame standing off the BG page (overrides the
   normalization above via higher specificity + later position) */
.gradio-container .xl-card {{ background: {PAN} !important; border: 1px solid {MUT} !important;
    border-radius: 10px !important; padding: 8px 12px 10px !important; margin-bottom: 10px !important; }}
.xl-cardtitle, .xl-cardtitle * {{ background: transparent !important; color: {SEC} !important;
    font-weight: 600 !important; text-transform: uppercase; letter-spacing: 1px;
    font-size: 13px !important; margin: 0 0 2px !important; }}
#xl_calc_head {{ align-items: center; justify-content: space-between; }}
.xl-green, .xl-green button {{ background: {GRN} !important; color: #fff !important;
    border: none !important; box-shadow: none !important; }}
.xl-green:hover, .xl-green button:hover {{ background: #25803a !important; }}
/* reserve a uniform 2-line height for every field label inside a card, so 1-line and
   2-line labels keep their input boxes on the same baseline (top-aligned grid) */
.xl-card .xl-fieldrow {{ align-items: flex-start !important; }}
/* keep every field label on ONE line — uniform label height keeps all the input
   boxes on the same baseline (2-line labels were pushing their boxes down) */
.xl-card .xl-fieldrow label span {{
    white-space: nowrap !important; overflow: hidden; text-overflow: ellipsis; }}
/* ── Training Jobs table (AI-Toolkit Queue / Idle) ── */
.xl-qhead {{ align-items: center !important; gap: 8px; margin-top: 6px; }}
.xl-qbar {{ display: flex; align-items: center; justify-content: space-between;
    padding: 10px 14px; border-radius: 8px 8px 0 0; width: 100%; }}
.xl-qbar b {{ color: #f3f4f6; font-size: 15px; }}
/* GPU header bar: fit content (GPU name + status) instead of spanning full width, so Refresh
   and STOP sit right beside it */
.xl-qhead {{ flex-wrap: nowrap !important; }}
#xl_qhead_bar {{ flex: 1 1 auto !important; min-width: 0 !important; }}
.xl-qleft {{ display: flex; align-items: center; }}
.xl-idlebar {{ background: #475569; margin-top: 16px; opacity: .85; }}
.xl-pill {{ background: #374151; color: #d1d5db; font-size: 11px; padding: 1px 8px;
    border-radius: 9999px; margin-left: 10px; }}
.xl-stopbtn, .xl-stopbtn button {{ background: {RED} !important; color: #fff !important;
    border: none !important; font-weight: 600 !important; }}
.xl-row {{ display: flex; align-items: center; gap: 10px; width: 100%; }}
.xl-hrow {{ padding: 6px 4px; font-size: 11px; letter-spacing: .5px; color: {SEC};
    border-bottom: 1px solid {MUT}; }}
.xl-c-name {{ flex: 2 1 0; min-width: 110px; font-weight: 500; color: #e5e7eb; }}
.xl-c-steps {{ flex: 0 0 150px; }}
.xl-c-gpu {{ flex: 0 0 46px; color: #9ca3af; }}
.xl-c-status {{ flex: 0 0 86px; }}
.xl-c-info {{ flex: 2 1 0; min-width: 110px; color: #b8b8c8; font-size: 13px; }}
.xl-c-actions {{ flex: 0 0 150px; text-align: right; }}
.xl-steptxt {{ font-size: 11px; color: #9ca3af; margin-bottom: 3px; }}
.xl-bar {{ background: #374151; border-radius: 9999px; height: 6px; overflow: hidden; }}
.xl-barfill {{ background: {ACC}; height: 6px; border-radius: 9999px; transition: width .4s; }}
.xl-jobcell {{ flex: 1 1 0 !important; min-width: 0 !important; }}
#xl_empty {{ text-align: center; color: {SEC}; padding: 18px; }}
.xl-jobrow {{ align-items: center !important; gap: 2px !important; flex-wrap: nowrap !important;
    border-bottom: 1px solid {MUT}; padding: 1px 0; }}
.xl-jobname {{ flex: 1 1 auto !important; }}
.xl-ico, button.xl-ico, .xl-ico button {{ background: transparent !important; border: none !important;
    box-shadow: none !important; color: {SEC} !important; font-size: 15px !important;
    padding: 2px 4px !important; min-width: 34px !important; }}
.xl-jobrow > .xl-ico {{ flex: 0 0 auto !important; }}   /* icons keep size; never wrap to a 2nd line */
/* refresh icons inside calc/model cards: the card field rows are top-aligned, which leaves
   these label-less buttons floating up at label level. Drop them to the input-box baseline
   so they sit right beside their dropdown. */
.xl-card .xl-fieldrow .xl-ico {{ align-self: flex-end !important; margin-bottom: 4px !important; }}
/* Detected Images: render the number as plain text (no input box / optical-illusion frame) */
#xl_imgcount, #xl_imgcount input, #xl_imgcount textarea {{ background: transparent !important;
    border: none !important; box-shadow: none !important; }}
#xl_imgcount input {{ padding-left: 0 !important; color: {PRI} !important; }}
/* Datasets: drop the (now box-less) refresh icon down beside the dropdown text */
#xl_ds2refresh {{ align-self: flex-end !important; margin-bottom: 4px !important; }}
/* Datasets: keep checkbox labels on one line (Show Captions was wrapping) */
.xl-cbline label span, .xl-cbline span {{ white-space: nowrap !important; }}
/* Datasets: center the page counter between Prev and Next */
.xl-pagerow {{ align-items: center !important; }}
.xl-pagelbl {{ flex: 1 1 auto !important; }}
.xl-pagelbl, .xl-pagelbl * {{ text-align: center !important; }}
/* Settings: folder boxes at half width, with the Browse button beside the box (not floating
   up at the label) and de-whited to match the dark palette */
.xl-folderrow {{ align-items: flex-end !important; justify-content: flex-start !important; }}
.xl-folderbox {{ flex: 0 1 50% !important; max-width: 50% !important; }}
.xl-browse, .xl-browse button {{ background: {CAR} !important; color: {PRI} !important;
    border: 1px solid {MUT} !important; box-shadow: none !important; }}
.xl-browse:hover, .xl-browse button:hover {{ background: {ACC} !important; }}
.xl-ico:hover, button.xl-ico:hover, .xl-ico button:hover {{
    color: {ACC} !important; background: rgba(31,111,235,0.12) !important; }}
#xl_confirm {{ border: 2px solid {RED} !important; border-radius: 8px; padding: 10px; margin-top: 8px; }}
#xl_dashlog textarea {{ font-family: Consolas, monospace !important; font-size: 12px !important; }}
"""

THEME = gr.themes.Base(primary_hue="blue", neutral_hue="slate").set(
    body_background_fill=BG, body_text_color=PRI,
    background_fill_primary=PAN, background_fill_secondary=CAR,
    block_background_fill=PAN, block_border_color=MUT,
    input_background_fill=CAR, input_border_color=MUT, input_border_color_focus=ACC,
    button_primary_background_fill=ACC, button_primary_background_fill_hover=ACC_H,
    button_primary_text_color=PRI,
)


# ── persistence (remember last folders) ──────────────────────────────────────
def load_state() -> dict:
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(updates: dict):
    cur = load_state()
    # keep booleans/0 (so un-checking persists); only skip empty strings / None
    cur.update({k: v for k, v in updates.items() if v not in ("", None)})
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(cur, f, indent=2)
    except Exception:
        pass


# ── filesystem helpers ───────────────────────────────────────────────────────
def count_images(folder: str) -> int:
    """Raw image count — recurses into subfolders so multi-folder datasets (e.g. a
    pose pack split into pose folders) count correctly. Excludes tag/.txt files."""
    return raw_image_count(folder)


def effective_images(folder: str) -> int:
    """Image count that drives TOS/Steps: raw for a flat dataset; for a balanced
    multi-folder dataset it's Σ(images × repeats) using the Auto-balance setting."""
    bal = bool(load_state().get("ft_auto_balance", True))
    _subs, eff, raw = compute_subsets(folder, bal)
    return eff or raw


def list_datasets(root: str) -> list:
    """Subfolders of the default datasets folder that actually contain images."""
    try:
        return [n for n in sorted(os.listdir(root), key=str.lower)
                if os.path.isdir(os.path.join(root, n)) and count_images(os.path.join(root, n)) > 0]
    except Exception:
        return []


def list_images(folder: str) -> list:
    """All images under a dataset, recursing into subfolders (multi-folder datasets)."""
    from translator import discover_image_folders
    out = []
    for dp, _n in discover_image_folders(folder):
        try:
            out += [os.path.join(dp, f) for f in sorted(os.listdir(dp), key=str.lower)
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        except Exception:
            pass
    return out


def _read_tagcap(img_path):
    """Paired .txt: line 0 = comma tags, line 1+ = caption (Lora Suite / kohya convention)."""
    tp = os.path.splitext(img_path)[0] + ".txt"
    tags, cap = "", ""
    try:
        with open(tp, encoding="utf-8", errors="replace") as f:
            lines = f.read().split("\n")
        if lines:
            tags = lines[0].strip()
            cap = "\n".join(lines[1:]).strip()
    except Exception:
        pass
    return tags, cap


def _img_tag(path):
    """A lazy-loaded thumbnail. The browser fetches it only when it scrolls near the
    viewport (+ a buffer) — the web equivalent of ThumbsAI's visible-window pool."""
    url = "/gradio_api/file=" + path.replace("\\", "/")
    return (f"<img loading='lazy' decoding='async' src=\"{url}\" "
            "style='width:100%;height:165px;object-fit:cover;border-radius:6px;"
            "background:#16213e;display:block'>")


def _write_tagcap(img_path, tags, cap):
    tp = os.path.splitext(img_path)[0] + ".txt"
    content = (tags or "").strip()
    cap = (cap or "").strip()
    if cap:
        content = (content + "\n" if content else "") + cap
    try:
        with open(tp, "w", encoding="utf-8") as f:
            f.write(content)
    except Exception:
        pass


def _parent(p: str) -> str:
    p = os.path.normpath(p)
    par = os.path.dirname(p)
    return par if par and par != p else p


def _entries(cwd: str, mode: str) -> list:
    """[up] + subfolders (+ model files when mode == 'file')."""
    items = []
    try:
        for name in sorted(os.listdir(cwd), key=str.lower):
            full = os.path.join(cwd, name)
            if os.path.isdir(full):
                items.append("\U0001F4C1 " + name)
            elif mode == "file" and os.path.splitext(name)[1].lower() in MODEL_EXTS:
                items.append("\U0001F4C4 " + name)
    except Exception:
        pass
    return [UP] + items


DEFAULTS = {
    "base":    ROOT,
    "dataset": "I:\\datasets" if os.path.isdir("I:\\datasets") else ROOT,
    "output":  os.path.join(ROOT, "output"),
}


def _crumb(p: str) -> str:
    return f"### \U0001F4C2 `{p}`"


def _pick(target: str, chosen: str):
    """Write the chosen path into the matching textbox, persist it, close the browser.
    Returns updates for [base, ds, out, browser_box, img_count]."""
    save_state({"last_" + target: chosen})
    return (
        gr.update(value=chosen) if target == "base" else gr.update(),
        gr.update(value=chosen) if target == "dataset" else gr.update(),
        gr.update(value=chosen) if target == "output" else gr.update(),
        gr.update(visible=False),
        gr.update(value=count_images(chosen)) if target == "dataset" else gr.update(),
    )


def _start_dir(target: str, mode: str, current: str) -> str:
    """Where Browse should open. Files -> the folder holding the (last) file, so the
    same base SDXL model is right there. Folders -> the PARENT of the last folder, so
    sibling datasets/outputs are listed for quick re-selection (datasets live together)."""
    cand = current or load_state().get("last_" + target, "") or ""
    if mode == "file":
        d = cand if os.path.isdir(cand) else os.path.dirname(cand)
        return d if os.path.isdir(d) else (DEFAULTS.get(target) or ROOT)
    if os.path.isdir(cand):
        return _parent(cand)
    if cand and os.path.isdir(os.path.dirname(cand)):
        return os.path.dirname(cand)
    d = DEFAULTS.get(target) or ROOT
    return d if os.path.isdir(d) else ROOT


def open_browser(target: str, mode: str, current: str):
    """Open the in-browser navigator (remote case).
    Returns [browser_box, br_target, br_mode, br_cwd, br_path, br_list, br_use]."""
    start = _start_dir(target, mode, current)
    return (gr.update(visible=True), target, mode, start, _crumb(start),
            gr.update(choices=_entries(start, mode), value=None),
            gr.update(visible=(mode == "dir")))   # "Use this folder" only in folder mode


def browse_select(sel: str, cwd: str, mode: str, target: str):
    """Single click in the list: enter a folder, go up, or (file mode) pick a file.
    Returns [br_cwd, br_path, br_list, browser_box, base, ds, out, img_count]."""
    stay = (gr.update(), gr.update(), gr.update(), gr.update(), gr.update())  # base,ds,out,box,cnt unchanged
    if not sel:
        return (cwd, _crumb(cwd), gr.update(), *stay)
    if sel == UP:
        new = _parent(cwd)
        return (new, _crumb(new), gr.update(choices=_entries(new, mode), value=None), *stay)
    cand = os.path.join(cwd, sel.split(" ", 1)[1])
    if os.path.isdir(cand):
        return (cand, _crumb(cand), gr.update(choices=_entries(cand, mode), value=None), *stay)
    # a file was clicked (file mode) -> pick it and close
    b, d, o, box, cnt = _pick(target, cand)
    return (cwd, _crumb(cwd), gr.update(value=None), box, b, d, o, cnt)


def browse_use_folder(target: str, cwd: str):
    """'Use this folder' button (folder mode): take the current directory."""
    return _pick(target, os.path.normpath(cwd))


# ── native OS picker (used when the browser is on the same machine as the server) ──
def _local_addrs() -> set:
    addrs = {"127.0.0.1", "::1", "localhost"}
    try:
        host = socket.gethostname()
        addrs.add(host.lower())
        for info in socket.getaddrinfo(host, None):
            addrs.add(str(info[4][0]).lower())
    except Exception:
        pass
    return addrs


_LOCAL_ADDRS = _local_addrs()


def _is_local(request) -> bool:
    """True when the browser is on the same machine running the app, so a native OS
    dialog will appear on a screen the user can actually see."""
    try:
        host = (request.client.host or "").lower()
    except Exception:
        return False
    return host in _LOCAL_ADDRS


def native_pick(mode: str, start: str):
    """Open the real Windows folder/file dialog (in a subprocess, on the server's
    desktop). Returns (ran_ok, path); path '' means the user cancelled."""
    try:
        r = subprocess.run(
            [sys.executable, os.path.join(HERE, "native_picker.py"), mode, start or ""],
            capture_output=True, text=True, timeout=600)
        return (r.returncode == 0, r.stdout.strip())
    except Exception:
        return (False, "")


def _apply_path(target: str, path: str):
    """Updates for [base, ds, out, img_count] when a path is chosen."""
    return (
        gr.update(value=path) if target == "base" else gr.update(),
        gr.update(value=path) if target == "dataset" else gr.update(),
        gr.update(value=path) if target == "output" else gr.update(),
        gr.update(value=count_images(path)) if target == "dataset" else gr.update(),
    )


def on_browse(target: str, mode: str, current: str, request: gr.Request):
    """Hybrid Browse: native OS dialog when local, in-browser navigator when remote.
    Returns [browser_box, br_target, br_mode, br_cwd, br_path, br_list, br_use,
             base, ds, out, img_count]."""
    if _is_local(request):
        start = _start_dir(target, mode, current)
        ok, path = native_pick(mode, start)
        if ok:
            if path:
                save_state({"last_" + target: path})
                b, d, o, c = _apply_path(target, path)
            else:  # cancelled — change nothing
                b, d, o, c = gr.update(), gr.update(), gr.update(), gr.update()
            return (gr.update(visible=False), target, mode, start,
                    gr.update(), gr.update(), gr.update(), b, d, o, c)
        # native dialog couldn't run -> fall back to the in-browser navigator
    box, t, m, cwd, crumb, lst, use = open_browser(target, mode, current)
    return (box, t, m, cwd, crumb, lst, use,
            gr.update(), gr.update(), gr.update(), gr.update())


def browse_base(current, request: gr.Request):
    return on_browse("base", "file", current, request)


def browse_ds(current, request: gr.Request):
    return on_browse("dataset", "dir", current, request)


def browse_out(current, request: gr.Request):
    return on_browse("output", "dir", current, request)


# ── bucket helper ────────────────────────────────────────────────────────────
def _bucket_reso(model, buckets):
    sizes = sorted({int(b) for b in (buckets or [])})
    if not sizes:
        sizes = MODEL_DEFAULT.get(model, [1024])
    min_bucket = sizes[0] if len(sizes) > 1 else MODEL_FLOOR.get(model, 256)
    return sizes[-1], min_bucket, sizes[-1], MODEL_TYPE.get(model, "sdxl")


# ── Calculate: run the calculator logic and fill the editable fields ─────────
_CALC_FIELDS = ("steps", "save_every", "rank", "conv_rank", "net_alpha",
                "lr", "te_lr", "weight_decay", "grad_accum", "noise_offset", "min_snr",
                "seed", "caption_dropout", "scheduler")
# repeats/epochs dropped from the UI (advisory; kohya derives them). optimizer in Settings.


def calculate(lora_type, factor, batch, rank_cap, dataset_dir, model=None, buckets=None):
    """Run calc_ko and return values for the editable fields. Returns:
    (img_count, <_CALC_FIELDS in order...>, status)."""
    blanks = [gr.update() for _ in _CALC_FIELDS]
    bal = bool(load_state().get("ft_auto_balance", True))
    subs, eff, raw = compute_subsets(dataset_dir, bal)
    images = eff or raw
    if images <= 0:
        return (0, *blanks, f"❌ No images in dataset folder: {dataset_dir or '(none)'}")
    try:
        factor = float(factor or 1.0)
        batch = int(batch or 2)
    except (ValueError, TypeError):
        return (images, *blanks, "❌ Invalid Manual Override / Batch.")
    ko = calc_ko(lora_type, images, factor, rank_cap, None, batch)
    if not ko:
        return (images, *blanks, "❌ calc_ko returned nothing.")
    steps = int(ko["steps"])
    vals = {
        "steps": steps,
        "save_every": max(1, steps // max(1, int(ko.get("max_saves", 5)))),
        "rank": int(ko["linear_rank"]),
        "conv_rank": int(ko["conv_rank"]),
        "net_alpha": int(ko.get("net_alpha", ko["linear_rank"])),
        "lr": float(ko["lr"]),
        "te_lr": float(ko.get("te_lr", 0) or 0),
        "weight_decay": float(ko.get("weight_decay", 0.01)),
        "grad_accum": int(ko.get("grad_accum", 1)),
        "noise_offset": float(ko.get("noise_offset", 0.1)),
        "min_snr": int(ko.get("min_snr", 5)),
        "seed": int(ko.get("seed", 42)),
        "caption_dropout": float(ko.get("caption_dropout", 0.05)),
        "scheduler": ko.get("scheduler", "cosine_with_restarts"),
    }
    note = (f" · {len(subs)} folders ({raw} raw → {images} effective, "
            f"{'balanced' if bal else 'natural'})" if len(subs) > 1 else "")
    sig = None
    try:
        _res, _mn, _mx, _mt = _bucket_reso(model, buckets)
        sig = {"model": _mt, "resolution": int(_res) or None,
               "rank": int(vals["rank"]) or None,
               "eff_batch": (int(batch) * int(vals["grad_accum"])) or None}
    except Exception:
        sig = None
    eta, basis = _eta_for(steps, sig)
    eta_note = f" · ETA {eta}" + (f" ({basis})" if basis else "")
    return (images, *[vals[f] for f in _CALC_FIELDS],
            f"🧮 Calculated from {images} images{note}{eta_note} — tinker if you like, then Add to Queue.")


# ── Build a spec from the (possibly user-edited) field values ────────────────
def _spec_from_fields(lora_type, factor, batch, name, base_model, dataset_dir, output_root,
                      model, buckets, sample_prompts, sample_every, flip_x,
                      steps, save_every, rank, conv_rank, net_alpha,
                      lr, te_lr, weight_decay, grad_accum, noise_offset, min_snr, seed,
                      caption_dropout, scheduler, mixed_precision, loss_type):
    """Returns (spec, images, err). Training uses these exact values — not a recompute.
    Optimizer / gradient-checkpointing / caption-dropout-0 come from Settings → Fine Tuning."""
    images = effective_images(dataset_dir)
    if images <= 0:
        return None, 0, (f"No compatible images in dataset folder:\n  {dataset_dir or '(none)'}\n"
                         f"(counts {', '.join(sorted(IMAGE_EXTS))}, excludes .txt tag files)")
    resolution, min_bucket, max_bucket, model_type = _bucket_reso(model, buckets)
    prompts = [p.strip() for p in (sample_prompts or "").splitlines() if p.strip()]
    out_root = output_root or os.path.join(ROOT, "output")
    final_out = os.path.join(out_root, name or "my_lora")
    # ── Fine-Tuning globals (Settings) ──
    st = load_state()
    optimizer  = st.get("ft_optimizer", "AdamW")
    grad_ckpt  = bool(st.get("ft_grad_ckpt", True))
    auto_bal   = bool(st.get("ft_auto_balance", True))
    loraplus   = bool(st.get("ft_loraplus", False))
    cap_drop   = 0.0 if st.get("ft_caption_drop0") else float(caption_dropout)
    try:
        spec = TrainingSpec(
            name=name or "my_lora", model_type=model_type, base_model_path=base_model or "",
            dataset_dir=dataset_dir, output_dir=final_out,
            resolution=resolution, min_bucket_reso=min_bucket, max_bucket_reso=max_bucket,
            flip_x=bool(flip_x),
            linear_rank=int(rank), conv_rank=int(conv_rank), net_alpha=int(net_alpha),
            steps=int(steps),
            lr=float(lr), te_lr=float(te_lr), optimizer=optimizer, scheduler=scheduler,
            loss_type=loss_type,
            grad_accum=int(grad_accum), batch_size=int(batch), weight_decay=float(weight_decay),
            caption_dropout=cap_drop, noise_offset=float(noise_offset),
            min_snr=int(min_snr), mixed_precision=mixed_precision, seed=int(seed),
            gradient_checkpointing=grad_ckpt, auto_balance=auto_bal, loraplus=loraplus,
            save_every_steps=int(save_every), sample_prompts=prompts,
            # Sample at each checkpoint: kohya samples by step, so use the save interval —
            # the in-memory LoRA at that step is identical to the .safetensors just written.
            sample_every=(int(save_every) if sample_every else 0),
            lora_type=lora_type, factor=float(factor or 1.0),
        )
    except (ValueError, TypeError) as e:
        return None, images, f"Invalid value in a field: {e}"
    save_state({
        "last_base": base_model, "last_dataset": dataset_dir, "output_root": out_root,
        "last_name": name, "last_model": model, "last_buckets": [str(s) for s in (buckets or [])],
        "last_prompts": sample_prompts or "", "last_sample_every": bool(sample_every),
        "last_flip_x": bool(flip_x),
        "last_steps": int(steps),
        "last_save_every": int(save_every), "last_rank": int(rank), "last_conv_rank": int(conv_rank),
        "last_net_alpha": int(net_alpha), "last_lr": float(lr), "last_te_lr": float(te_lr),
        "last_weight_decay": float(weight_decay), "last_grad_accum": int(grad_accum),
        "last_noise_offset": float(noise_offset), "last_min_snr": int(min_snr), "last_seed": int(seed),
        "last_caption_dropout": float(caption_dropout), "last_loss_type": loss_type,
        "last_scheduler": scheduler, "last_mixed_precision": mixed_precision,
    })
    return spec, images, None


def preview(*fields):
    spec, images, err = _spec_from_fields(*fields)
    if err:
        return "❌ " + err, ""
    toml = build_dataset_toml(spec)
    cmd = build_command(spec, "<dataset.toml>")
    cmdline = " ".join(f'"{a}"' if " " in a else a for a in cmd)
    return toml, cmdline


# ── training queue (AI-Toolkit-style: a server-side cron worker, one job at a time) ──
_TRAIN = {"proc": None, "log": None}
_jobs = []                          # job dicts: id, name, status, info, inputs, stop, pause_after, group, pos
_jobs_lock = threading.Lock()
_job_ids = itertools.count(1)
_pos_ctr = itertools.count(1)
_cron_started = False
_pending_delete_id = None
_active_tab = 0                     # index into _pages; set by nav so the timer only does a
                                   # full (visibility) job refresh while the Jobs tab is open
MAX_JOBS = 8                        # row-pool size per list (Pending + Paused)
_NIN = 28                           # number of Calculator input fields (must match _inputs)
_STATUS_ICON = {"queued": "⏳", "running": "🟢", "stopping": "🟠", "stopped": "🔴",
                "completed": "✅", "error": "❌", "paused": "⏸"}


def _job_output_dir(job):
    inp = job["inputs"]
    out_root = (inp[6] if len(inp) > 6 else "") or os.path.join(ROOT, "output")
    return os.path.join(out_root, (inp[3] if len(inp) > 3 else "") or "my_lora")


def _sorted_active():
    return sorted((j for j in _jobs if j["group"] == "active"), key=lambda j: j["pos"])


def _paused_list():
    return [j for j in _jobs if j["group"] == "paused"]


def _kill_tree(proc):
    try:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, text=True)
    except Exception:
        pass


def _launch(job):
    """Build the spec + Popen the kohya process for a job. Returns (ok, msg); sets _TRAIN."""
    spec, images, err = _spec_from_fields(*job["inputs"])
    if err:
        return False, err
    if not spec.base_model_path or not os.path.isfile(spec.base_model_path):
        return False, f"base model not found: {spec.base_model_path or '(none)'}"
    os.makedirs(spec.output_dir, exist_ok=True)
    work = os.path.join(ROOT, "jobs", spec.name)
    cmd, _toml = materialize(spec, work)
    # Write the kohya console log straight into the output folder as log.txt so the
    # Lora Health analyzer finds it next to the .safetensors (same place AI-Toolkit puts it).
    log_path = os.path.join(spec.output_dir, "log.txt")
    # kohya prints Japanese log strings; force UTF-8 so the child doesn't die on the
    # Windows cp1252 codepage (the "running training / 学習開始" crash).
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    try:
        logf = open(log_path, "w", encoding="utf-8")
        p = subprocess.Popen(cmd, cwd=SD_SCRIPTS, stdout=logf, stderr=subprocess.STDOUT, env=env)
        logf.close()  # child keeps its inherited fd
    except Exception as e:
        return False, f"launch failed: {e}"
    _TRAIN.update({"proc": p, "log": log_path})
    job["total_steps"] = spec.steps
    job["images"] = images
    job["sig"] = _spec_sig(spec)
    return True, f"PID {p.pid} · {images} imgs · {spec.steps} steps"


def process_queue():
    """One cron tick: run the next QUEUED job in the active list (lowest pos = #1 next),
    one at a time. Paused-group jobs never run. Honour per-job stop / pause flags."""
    launch_job = None
    with _jobs_lock:
        cur = next((j for j in _jobs if j["group"] == "active" and j["status"] in ("running", "stopping")), None)
        proc = _TRAIN.get("proc")
        alive = bool(proc and proc.poll() is None)
        if cur:
            if cur["status"] == "running":
                if cur.get("stop"):
                    cur["status"] = "stopping"
                    cur["info"] = "Pausing…" if cur.get("pause_after") else "Stopping…"
                    if alive:
                        _kill_tree(proc)
                elif not alive:
                    rc = proc.returncode if proc else None
                    cur["status"] = "completed" if rc == 0 else "error"
                    cur["info"] = "Completed" if rc == 0 else f"exit {rc} — see log"
                    if rc == 0 and cur.get("started_at"):
                        _record_training_time(cur["name"], cur.get("total_steps", 0),
                                              time.time() - cur["started_at"],
                                              cur.get("images", 0), sig=cur.get("sig"))
            elif cur["status"] == "stopping":
                if alive:
                    _kill_tree(proc)
                elif cur.get("pause_after"):
                    cur.update(group="paused", status="paused", info="Paused", stop=False, pause_after=False)
                else:
                    cur.update(status="stopped", info="Stopped", stop=False)
            return  # one job at a time
        nxt = min((j for j in _jobs if j["group"] == "active" and j["status"] == "queued"),
                  key=lambda j: j["pos"], default=None)
        if nxt is None:
            return
        nxt["status"] = "running"
        nxt["info"] = "Starting…"
        nxt["started_at"] = time.time()
        launch_job = nxt
    # launch outside the lock (Popen does file IO)
    if launch_job is not None:
        ok, msg = _launch(launch_job)
        with _jobs_lock:
            if ok:
                launch_job["info"] = msg
            else:
                launch_job["status"] = "error"
                launch_job["info"] = msg


def _cron_loop():
    while True:
        try:
            process_queue()
        except Exception as e:
            print("[TrainerXL] queue tick error:", e)
        time.sleep(1.5)


def _ensure_cron():
    global _cron_started
    if not _cron_started:
        _cron_started = True
        threading.Thread(target=_cron_loop, daemon=True).start()


# ── ETA from training history (X:\TrainerXL\times) ───────────────────────────
# On completion we log steps/hour for the run; the average over the last 20 runs
# calibrates a static ETA shown at queue time. steps/hour is per-step, so it is
# invariant to how kohya groups steps into epochs/repeats — only total_steps
# (== --max_train_steps) and wall-clock time matter.
_TIMES_DIR = os.path.join(ROOT, "times")
_TIMES_KEEP = 20


def _record_training_time(name, total_steps, elapsed_seconds, images=0,
                          source="run", mtime=None, sig=None):
    """Append a completed run's steps/hour to the times log; keep the newest 20.
    source: "run" (measured live) or "scanned" (bootstrapped from the Output folder).
    mtime: if given, backdate the record's file time so pruning sorts by real age.
    sig: {model, resolution, rank, eff_batch} — the per-step speed drivers, for matching."""
    try:
        if not total_steps or not elapsed_seconds or elapsed_seconds <= 0:
            return
        os.makedirs(_TIMES_DIR, exist_ok=True)
        sph = total_steps / (elapsed_seconds / 3600.0)
        sig = sig or {}
        rec = {"name": name, "total_steps": int(total_steps), "images": int(images or 0),
               "elapsed_seconds": round(elapsed_seconds, 1), "steps_per_hour": round(sph, 1),
               "model": sig.get("model"), "resolution": sig.get("resolution"),
               "rank": sig.get("rank"), "eff_batch": sig.get("eff_batch"),
               "source": source, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        fn = time.strftime("%Y%m%d_%H%M%S_") + "".join(
            c for c in str(name) if c.isalnum() or c in "-_")[:40] + ".json"
        path = os.path.join(_TIMES_DIR, fn)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
        if mtime:
            try:
                os.utime(path, (mtime, mtime))
            except OSError:
                pass
        kept = sorted((os.path.join(_TIMES_DIR, x) for x in os.listdir(_TIMES_DIR)
                       if x.endswith(".json")), key=os.path.getmtime, reverse=True)
        for old in kept[_TIMES_KEEP:]:
            try:
                os.remove(old)
            except OSError:
                pass
    except Exception as e:
        print("[TrainerXL] time-record error:", e)


def _times_count():
    """How many runs are currently logged (for the 'avg of N runs' note)."""
    try:
        return sum(1 for x in os.listdir(_TIMES_DIR)
                   if x.endswith(".json")) if os.path.isdir(_TIMES_DIR) else 0
    except Exception:
        return 0


def _load_times():
    """All logged run records (dicts with steps_per_hour + signature fields)."""
    recs = []
    try:
        if os.path.isdir(_TIMES_DIR):
            for x in os.listdir(_TIMES_DIR):
                if not x.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(_TIMES_DIR, x), encoding="utf-8") as f:
                        r = json.load(f)
                    if r.get("steps_per_hour"):
                        recs.append(r)
                except Exception:
                    pass
    except Exception:
        pass
    return recs


def _avg_sph_matched(sig):
    """Average steps/hour over runs matching the config signature, with a tiered fallback.
    Returns (avg_sph, basis_label) or (None, '') if no history. Drivers: model + resolution
    + rank + eff_batch (per-step compute) — NOT lora type/TOS/steps (those set step count)."""
    recs = _load_times()
    if not recs:
        return None, ""

    def avg(rs):
        return sum(float(r["steps_per_hour"]) for r in rs) / len(rs)

    if sig:
        m, res, rk, eb = (sig.get("model"), sig.get("resolution"),
                          sig.get("rank"), sig.get("eff_batch"))
        # Reliable keys first (model + rank + eff_batch — available for both live and
        # seeded runs); resolution is an optional refinement (seeds often lack it).
        tiers = [
            ([r for r in recs if r.get("model") == m and r.get("rank") == rk
              and eb and r.get("eff_batch") == eb and res and r.get("resolution") == res],
             "exact config"),
            ([r for r in recs if r.get("model") == m and r.get("rank") == rk
              and eb and r.get("eff_batch") == eb], "same rank+batch"),
            ([r for r in recs if r.get("model") == m and r.get("rank") == rk], "same rank"),
        ]
        for rs, label in tiers:
            if rs:
                return avg(rs), f"{len(rs)} run{'s' if len(rs) > 1 else ''} ({label})"
    return avg(recs), f"global avg of {len(recs)}"


def _eta_for(total_steps, sig=None):
    """Return (eta_str 'DD:HH', basis_label). 'calibrating' note if no history."""
    sph, basis = _avg_sph_matched(sig)
    if not sph or not total_steps or total_steps <= 0:
        return "— (calibrating)", ""
    hours = total_steps / sph
    d = int(hours // 24)
    h = int(round(hours % 24))
    if h == 24:
        d += 1
        h = 0
    return f"{d:02d}:{h:02d}", basis


def _spec_sig(spec):
    """Per-step speed signature {model, resolution, rank, eff_batch} from a TrainingSpec."""
    try:
        return {"model": getattr(spec, "model_type", None),
                "resolution": int(getattr(spec, "resolution", 0)) or None,
                "rank": int(getattr(spec, "linear_rank", 0)) or None,
                "eff_batch": (int(getattr(spec, "batch_size", 1))
                              * int(getattr(spec, "grad_accum", 1))) or None}
    except Exception:
        return {}


def _safetensors_meta(path):
    """Return a .safetensors __metadata__ dict (or {} on failure)."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            head = json.loads(f.read(n))
        return head.get("__metadata__", {}) or {}
    except Exception:
        return {}


def _meta_steps(m):
    for k in ("ss_steps", "ss_max_train_steps"):
        if k in m:
            try:
                return int(float(m[k]))
            except (ValueError, TypeError):
                pass
    return None


def _meta_sig(m):
    """Best-effort {model, resolution, rank, eff_batch} from kohya metadata (for seeds).
    Missing fields stay None and simply match a broader tier."""
    # model arch
    bm = str(m.get("ss_base_model_version", "")).lower()
    model = ("sdxl" if "sdxl" in bm or "xl" in bm else
             "flux" if "flux" in bm else
             "sd3" if "sd3" in bm or "stable-diffusion-3" in bm else
             "sd15" if bm else None)
    # resolution: ONLY ss_resolution (real training res). modelspec.resolution is the
    # model's native size (1024 for SDXL), not the training resolution — don't use it.
    res = None
    nums = re.findall(r"\d+", str(m.get("ss_resolution") or ""))
    if nums:
        res = max(int(x) for x in nums)
    # rank
    rank = None
    try:
        rank = int(float(m["ss_network_dim"]))
    except (KeyError, ValueError, TypeError):
        pass
    # eff_batch = batch x grad_accum; batch ~ images / num_batches_per_epoch
    eff = None
    try:
        ga = int(float(m.get("ss_gradient_accumulation_steps", 1)))
        imgs = float(m.get("ss_num_train_images", 0))
        nbpe = float(m.get("ss_num_batches_per_epoch", 0))
        if imgs and nbpe:
            batch = max(1, round(imgs / nbpe))
            eff = batch * max(1, ga)
    except (ValueError, TypeError):
        pass
    return {"model": model, "resolution": res, "rank": rank, "eff_batch": eff}


_LOG_ELAPSED_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*\[(\d+:\d{2}(?::\d{2})?)<")


def _log_elapsed_seconds(log_path):
    """Parse the final kohya tqdm elapsed time from a log.txt → seconds (or None)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 262144))            # tail — the 100% line is near the end
            txt = f.read().decode("utf-8", "ignore").replace("\r", "\n")
    except Exception:
        return None
    best = None
    for m in _LOG_ELAPSED_RE.finditer(txt):
        cur = int(m.group(1))
        p = [int(x) for x in m.group(3).split(":")]
        secs = p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1]
        if best is None or cur >= best[0]:           # keep the entry nearest the final step
            best = (cur, secs)
    return best[1] if best and best[1] > 0 else None


def _seed_times_from_output(output_root, limit=_TIMES_KEEP):
    """Bootstrap ETA history from finished LoRAs already in the Output folder. total_steps
    comes from each final .safetensors; elapsed from its log.txt (tqdm), falling back to file
    timestamps. Skips names already logged. Newest LoRAs first; backdated so real future runs win."""
    try:
        if not output_root or not os.path.isdir(output_root):
            return 0
        have = set()
        if os.path.isdir(_TIMES_DIR):
            for x in os.listdir(_TIMES_DIR):
                if x.endswith(".json"):
                    try:
                        with open(os.path.join(_TIMES_DIR, x), encoding="utf-8") as f:
                            have.add(json.load(f).get("name"))
                    except Exception:
                        pass
        cand = []
        for name in os.listdir(output_root):
            d = os.path.join(output_root, name)
            if not os.path.isdir(d) or name in have:
                continue
            sts = [f for f in os.listdir(d) if f.endswith(".safetensors")]
            if not sts:
                continue
            # final = the non-checkpoint file; else newest
            finals = [f for f in sts
                      if not re.search(r"-?step0*\d+\.safetensors$", f, re.I)
                      and not re.search(r"_\d{6,}\.safetensors$", f)]
            final = (finals[0] if finals
                     else max(sts, key=lambda f: os.path.getmtime(os.path.join(d, f))))
            fpath = os.path.join(d, final)
            meta = _safetensors_meta(fpath)
            steps = _meta_steps(meta)
            if not steps:
                continue
            sig = _meta_sig(meta)
            logp = os.path.join(d, "log.txt")
            el = _log_elapsed_seconds(logp) if os.path.isfile(logp) else None
            if not el:                                # fallback: wall time from file stamps
                try:
                    start = (os.path.getctime(logp) if os.path.isfile(logp)
                             else min(os.path.getmtime(os.path.join(d, f)) for f in sts))
                    el = os.path.getmtime(fpath) - start
                except Exception:
                    el = None
            if not el or el <= 0:
                continue
            cand.append((os.path.getmtime(fpath), name, steps, el, sig))
        cand.sort(key=lambda c: c[0], reverse=True)   # newest first
        added = 0
        for mt, name, steps, el, sig in cand:
            if added >= limit:
                break
            _record_training_time(name, steps, el, source="scanned", mtime=mt, sig=sig)
            added += 1
        if added:
            print(f"[TrainerXL] ETA history seeded from {added} output LoRA(s)")
        return added
    except Exception as e:
        print("[TrainerXL] seed error:", e)
        return 0


# ── Jobs table (AI-Toolkit "Queue / Idle" layout) ────────────────────────────
_GPU_NAME = None
_COLS_HTML = ("<div class='xl-row xl-hrow'>"
              "<div class='xl-c-name'>NAME</div><div class='xl-c-steps'>STEPS</div>"
              "<div class='xl-c-gpu'>GPU</div><div class='xl-c-status'>STATUS</div>"
              "<div class='xl-c-info'>INFO</div><div class='xl-c-actions'>ACTIONS</div></div>")
_STATUS_COLOR = {"completed": "#4ade80", "running": "#60a5fa", "stopping": "#fbbf24",
                 "error": "#f87171", "stopped": "#9ca3af", "paused": "#9ca3af",
                 "queued": "#a0a0a0"}


def gpu_name():
    global _GPU_NAME
    if _GPU_NAME:
        return _GPU_NAME
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=8)
        _GPU_NAME = (out.stdout.strip().splitlines() or ["GPU"])[0].strip() or "GPU"
    except Exception:
        _GPU_NAME = "GPU"
    return _GPU_NAME


def _active_jobs():
    """Queued + running/stopping jobs — the live queue. Running first, then queue order."""
    return sorted((j for j in _jobs if j["status"] in ("queued", "running", "stopping")),
                  key=lambda j: (0 if j["status"] in ("running", "stopping") else 1, j["pos"]))


def _idle_jobs():
    """Completed / stopped / errored / paused — not in the live queue. Newest first."""
    return sorted((j for j in _jobs if j["status"] in ("completed", "error", "stopped", "paused")),
                  key=lambda j: j["pos"], reverse=True)


def _live_step():
    log = _TRAIN.get("log")
    if not log or not os.path.exists(log):
        return None
    try:
        with open(log, encoding="utf-8", errors="replace") as f:
            txt = f.read()[-6000:]
        st = _STEP_RE.findall(txt)
        return int(st[-1][0]) if st else None
    except Exception:
        return None


def _job_step_total(j):
    inp = j.get("inputs") or []
    try:
        total = int(inp[12]) if len(inp) > 12 else 0      # inputs[12] = Steps
    except (ValueError, TypeError):
        total = 0
    s = j["status"]
    if s == "completed":
        cur = total
    elif s in ("running", "stopping"):
        cur = _live_step() or 0
    else:
        cur = 0
    return cur, total


def _job_cell(j):
    cur, total = _job_step_total(j)
    pct = int(cur / total * 100) if total else 0
    s = j["status"]
    color = _STATUS_COLOR.get(s, "#a0a0a0")
    spin = "🟢 " if s in ("running", "stopping") else ""
    info = j.get("info", "") or ""
    if j.get("eta") and s not in ("completed", "stopped", "error"):
        info = f"{info} · ETA {j['eta']}" if info else f"ETA {j['eta']}"
    return (
        "<div class='xl-row'>"
        f"<div class='xl-c-name'>{spin}{j['name']}</div>"
        f"<div class='xl-c-steps'><div class='xl-steptxt'>{cur} / {total}</div>"
        f"<div class='xl-bar'><div class='xl-barfill' style='width:{pct}%'></div></div></div>"
        "<div class='xl-c-gpu'>0</div>"
        f"<div class='xl-c-status' style='color:{color}'>{s}</div>"
        f"<div class='xl-c-info'>{info}</div></div>"
    )


def _queue_head_html(running, n_active):
    bg = "#14532d" if running else "#1e2230"
    if running:
        right = "<span style='color:#4ade80;font-style:italic'>Queue Running</span>"
    elif n_active > 0:
        right = "<span style='color:#fbbf24;font-style:italic'>Queued</span>"
    else:
        right = "<span style='color:#9ca3af;font-style:italic'>Idle</span>"
    return (f"<div class='xl-qbar' style='background:{bg}'>"
            f"<div class='xl-qleft'><b>{gpu_name()}</b><span class='xl-pill'># 0</span></div>"
            f"<div class='xl-qright'>{right}</div></div>")


def render_jobs():
    """Flat updates: [queue header, empty toggle, active-cols toggle] +
    per active row [visible, cell] + per idle row [visible, cell, play-visible]."""
    with _jobs_lock:
        A = _active_jobs()
        I = _idle_jobs()
        running = any(j["status"] in ("running", "stopping") for j in A)
        n = len(A)
    out = [gr.update(value=_queue_head_html(running, n)),
           gr.update(visible=(n == 0)),          # "Empty" placeholder
           gr.update(visible=(n > 0))]           # active column header
    for i in range(MAX_JOBS):
        if i < len(A):
            out += [gr.update(visible=True), gr.update(value=_job_cell(A[i]))]
        else:
            out += [gr.update(visible=False), gr.update(value="")]
    for i in range(MAX_JOBS):
        if i < len(I):
            j = I[i]
            out += [gr.update(visible=True), gr.update(value=_job_cell(j)),
                    gr.update(visible=(j["status"] in ("paused", "stopped", "error")))]
        else:
            out += [gr.update(visible=False), gr.update(value=""), gr.update(visible=False)]
    return out


def refresh_job_cells():
    """Timer-safe job refresh: updates the queue header + visible cell CONTENTS only,
    and never toggles row/section visibility. Toggling visibility from the 2s timer made
    Gradio leak the (hidden) Jobs page onto other tabs as empty bars + a stray job row;
    visibility is owned by nav + job actions, which call render_jobs()."""
    with _jobs_lock:
        A = _active_jobs()
        I = _idle_jobs()
        running = any(j["status"] in ("running", "stopping") for j in A)
        n = len(A)
    out = [gr.update(value=_queue_head_html(running, n)), gr.update(), gr.update()]
    for i in range(MAX_JOBS):
        out += [gr.update(), gr.update(value=_job_cell(A[i]))] if i < len(A) else [gr.update(), gr.update()]
    for i in range(MAX_JOBS):
        out += [gr.update(), gr.update(value=_job_cell(I[i])), gr.update()] if i < len(I) \
            else [gr.update(), gr.update(), gr.update()]
    return out


def stop_running():
    """STOP button on the queue header — stops the currently running job."""
    with _jobs_lock:
        j = next((x for x in _active_jobs() if x["status"] in ("running", "stopping")), None)
        if j:
            j["stop"] = True; j["pause_after"] = False; j["info"] = "Stopping…"
    return render_jobs()


def add_to_queue(*fields):
    """Calculator submissions land in the PAUSED list; press ▶ to queue for training."""
    spec, images, err = _spec_from_fields(*fields)          # validate before queuing
    if err:
        return (*render_jobs(), "❌ " + err)
    if not spec.base_model_path or not os.path.isfile(spec.base_model_path):
        return (*render_jobs(), f"❌ Base model not found: {spec.base_model_path or '(none)'}")
    name = fields[3] or "my_lora"
    _sig = _spec_sig(spec)
    _eta, _ = _eta_for(spec.steps, _sig)
    with _jobs_lock:
        _jobs.append({"id": next(_job_ids), "pos": next(_pos_ctr), "name": name,
                      "status": "paused", "info": "Queued (paused)", "inputs": fields,
                      "stop": False, "pause_after": False, "group": "paused",
                      "total_steps": spec.steps, "images": images, "eta": _eta, "sig": _sig})
    _ensure_cron()
    return (*render_jobs(), f"➕ Added **{name}** to Paused — press ▶ on the Training Jobs tab to queue it.")


def job_play(i):
    """Re-queue an idle (paused/stopped/errored) job for training."""
    with _jobs_lock:
        I = _idle_jobs()
        if i < len(I):
            I[i].update(group="active", status="queued", info="Queued",
                        pos=next(_pos_ctr), stop=False, pause_after=False)
    _ensure_cron()
    return render_jobs()


def job_pause(i):
    with _jobs_lock:
        A = _active_jobs()
        if i < len(A):
            j = A[i]
            if j["status"] in ("running", "stopping"):
                j["stop"] = True; j["pause_after"] = True; j["info"] = "Pausing…"
            else:
                j.update(group="paused", status="paused", info="Paused")
    return render_jobs()


def job_stop(i):
    with _jobs_lock:
        A = _active_jobs()
        if i < len(A) and A[i]["status"] in ("running", "stopping"):
            A[i]["stop"] = True; A[i]["pause_after"] = False; A[i]["info"] = "Stopping…"
    return render_jobs()


def job_up(i):
    with _jobs_lock:
        A = _active_jobs()
        if 0 < i < len(A) and A[i]["status"] == "queued" and A[i - 1]["status"] == "queued":
            A[i]["pos"], A[i - 1]["pos"] = A[i - 1]["pos"], A[i]["pos"]
    return render_jobs()


def job_down(i):
    with _jobs_lock:
        A = _active_jobs()
        if 0 <= i < len(A) - 1 and A[i]["status"] == "queued" and A[i + 1]["status"] == "queued":
            A[i]["pos"], A[i + 1]["pos"] = A[i + 1]["pos"], A[i]["pos"]
    return render_jobs()


def clear_finished():
    with _jobs_lock:
        _jobs[:] = [j for j in _jobs if j["status"] not in ("completed", "error", "stopped")]
    return render_jobs()


def job_delete(i, which):
    """Delete LoRA from the queue. If an output folder exists, ask first (then clear it)."""
    global _pending_delete_id
    with _jobs_lock:
        lst = _active_jobs() if which == "active" else _idle_jobs()
        if i >= len(lst):
            return (*render_jobs(), gr.update(visible=False), gr.update())
        job = lst[i]
        outdir = _job_output_dir(job)
        if os.path.isdir(outdir):
            _pending_delete_id = job["id"]
            warn = (f"**“{job['name']}”** — This LoRA is already trained or partially trained. "
                    f"Are You Sure? This removes it from the queue **and** clears its output:\n\n`{outdir}`")
            return (*render_jobs(), gr.update(visible=True), gr.update(value=warn))
        _jobs.remove(job)
    return (*render_jobs(), gr.update(visible=False), gr.update())


def confirm_delete():
    global _pending_delete_id
    job = None
    with _jobs_lock:
        job = next((j for j in _jobs if j["id"] == _pending_delete_id), None)
        _pending_delete_id = None
        if job:
            if job["group"] == "active" and job["status"] in ("running", "stopping"):
                proc = _TRAIN.get("proc")
                if proc and proc.poll() is None:
                    _kill_tree(proc)
            _jobs.remove(job)
    if job:
        shutil.rmtree(_job_output_dir(job), ignore_errors=True)
    return (*render_jobs(), gr.update(visible=False), gr.update())


def cancel_delete():
    global _pending_delete_id
    _pending_delete_id = None
    return (*render_jobs(), gr.update(visible=False), gr.update())


def job_edit(i, which):
    """Load a job's values back into the Calculator and switch to that tab.
    Returns: <_inputs values...> + <prompt boxes...> + prompt_n + <page visibilities...>."""
    with _jobs_lock:
        lst = _active_jobs() if which == "active" else _idle_jobs()
        inp = list(lst[i]["inputs"]) if i < len(lst) else None
    if inp is None:
        return [gr.update() for _ in range(_NIN + N_PROMPTS + 1 + N_PAGES)]
    plines = [p for p in (inp[9] or "").splitlines() if p.strip()]   # inp[9] = sample prompts aggregator
    nvis = min(N_PROMPTS, max(1, len(plines)))
    box_updates = [gr.update(value=(plines[k] if k < len(plines) else ""), visible=(k < nvis))
                   for k in range(N_PROMPTS)]
    pages = [gr.update(visible=(k == 0)) for k in range(N_PAGES)]    # show Calculator (page 0)
    return [*[gr.update(value=v) for v in inp], *box_updates, gr.update(value=nvis), *pages]


# ── live monitoring (GPU via nvidia-smi like AI-Toolkit; CPU/RAM via psutil) ──
_STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*\[")
_LOSS_RE = re.compile(r"avr_loss\s*=\s*([0-9.]+)")
_psutil = None
_psutil_tried = False


def _get_psutil():
    global _psutil, _psutil_tried
    if _psutil is not None:
        return _psutil
    try:
        import psutil
        _psutil = psutil
        return psutil
    except Exception:
        if not _psutil_tried:               # self-heal: install once, picked up on a later tick
            _psutil_tried = True
            try:
                subprocess.Popen([sys.executable, "-m", "pip", "install", "-q", "psutil"])
            except Exception:
                pass
        return None


def _bar(label, pct, detail):
    """An AI-Toolkit-style usage bar: fills with use, colour shifts green→amber→red."""
    pct = max(0.0, min(100.0, float(pct)))
    color = "#2ea043" if pct < 50 else ("#EF9F27" if pct < 85 else "#da3633")
    return (
        "<div style='margin:8px 0'>"
        "<div style='display:flex;justify-content:space-between;font-size:12px;color:#a0a0a0;margin-bottom:3px'>"
        f"<span>{label}</span><span>{detail}</span></div>"
        "<div style='background:#16213e;border:1px solid #444466;border-radius:5px;height:10px;overflow:hidden'>"
        f"<div style='width:{pct:.0f}%;height:100%;background:{color};border-radius:4px;transition:width .4s'></div>"
        "</div></div>"
    )


def gpu_stats():
    cmd = ["nvidia-smi",
           "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
           "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10,
                             env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        line = (out.stdout.strip().splitlines() or [""])[0]
        name, gutil, mused, mtot, temp, pdraw, plim = [x.strip() for x in line.split(",")]
        gutil, mused, mtot = float(gutil), float(mused), float(mtot)
        vram_pct = (mused / mtot * 100) if mtot else 0
        return (f"<div style='font-size:12px;color:#fff;margin-bottom:2px'>{name}</div>"
                + _bar("GPU", gutil, f"{gutil:.0f}% · {temp}°C · {float(pdraw):.0f}/{float(plim):.0f} W")
                + _bar("VRAM", vram_pct, f"{mused/1024:.1f} / {mtot/1024:.1f} GB"))
    except Exception:
        return "<div style='color:#a0a0a0;font-size:12px'>GPU: nvidia-smi unavailable</div>"


def cpu_stats():
    ps = _get_psutil()
    if ps is None:
        return "<div style='color:#a0a0a0;font-size:12px'>CPU/RAM: preparing monitor…</div>"
    try:
        cpu = ps.cpu_percent(interval=None)
        vm = ps.virtual_memory()
        return (_bar("CPU", cpu, f"{cpu:.0f}%")
                + _bar("RAM", vm.percent, f"{vm.used/(1024**3):.1f} / {vm.total/(1024**3):.1f} GB"))
    except Exception:
        return "<div style='color:#a0a0a0;font-size:12px'>CPU/RAM: n/a</div>"


def train_progress():
    proc = _TRAIN.get("proc")
    log = _TRAIN.get("log")
    running = bool(proc and proc.poll() is None)
    if not log or not os.path.exists(log):
        return "**Training:** idle — nothing started yet."
    try:
        with open(log, encoding="utf-8", errors="replace") as f:
            txt = f.read()[-6000:]
    except Exception:
        txt = ""
    steps = _STEP_RE.findall(txt)
    loss = _LOSS_RE.findall(txt)
    cur, total = steps[-1] if steps else (None, None)
    low = txt.lower()
    if running:
        status = "🟢 running"
    elif proc is not None and proc.returncode not in (0, None):
        status = "❌ crashed — see log"
    elif "traceback (most recent call last)" in low:
        status = "❌ error — see log"
    elif cur and total and cur == total:
        status = "✅ finished"
    else:
        status = "⚪ idle / exited"
    msg = f"**Training:** {status}"
    if cur and total:
        try:
            pct = int(int(cur) / int(total) * 100)
            msg += f"  ·  step **{cur}/{total}** ({pct}%)"
        except Exception:
            pass
    if loss:
        msg += f"  ·  avr_loss **{loss[-1]}**"
    return msg


# ── Dashboard (AI-Toolkit "Overview" style) ──────────────────────────────────
_SPEED_RE = re.compile(r"([\d.]+)\s*(s/it|it/s)")


def _running_job_info():
    with _jobs_lock:
        j = next((x for x in _jobs if x["group"] == "active" and x["status"] == "running"), None)
        name = j["name"] if j else None
    proc = _TRAIN.get("proc")
    log = _TRAIN.get("log")
    running = bool(proc and proc.poll() is None)
    cur = total = speed = None
    if log and os.path.exists(log):
        try:
            with open(log, encoding="utf-8", errors="replace") as f:
                txt = f.read()[-6000:]
            st = _STEP_RE.findall(txt)
            cur, total = st[-1] if st else (None, None)
            sp = _SPEED_RE.findall(txt)
            if sp:
                v, unit = sp[-1]
                speed = f"{v} {'sec/iter' if unit == 's/it' else 'iter/sec'}"
        except Exception:
            pass
    return name, running, cur, total, speed


def dashboard_train_html():
    name, running, cur, total, speed = _running_job_info()
    badge = ("<span style='background:#10391f;color:#2ea043;padding:3px 12px;border-radius:12px;font-size:12px'>running</span>"
             if running else
             "<span style='background:#2a2a3e;color:#a0a0a0;padding:3px 12px;border-radius:12px;font-size:12px'>idle</span>")
    pct, steptxt = 0, "—"
    if cur and total:
        try:
            pct = int(int(cur) / int(total) * 100)
            steptxt = f"Step {int(cur)} of {int(total)}"
        except Exception:
            pass
    bar = ("<div style='background:#16213e;border-radius:5px;height:8px;overflow:hidden;margin:8px 0 16px'>"
           f"<div style='width:{pct}%;height:100%;background:#1f6feb;transition:width .4s'></div></div>")
    cell = "<div><div style='color:#a0a0a0;font-size:11px'>{}</div><div style='font-size:14px'>{}</div></div>"
    info = ("<div style='display:flex;gap:48px'>"
            + cell.format("Job Name", name or "—")
            + cell.format("Assigned GPU", "0")
            + cell.format("Speed", speed or "—") + "</div>")
    return ("<div style='background:#242424;border-radius:10px;padding:18px'>"
            "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:14px'>"
            "<b style='font-size:16px'>ⓘ Training</b>" + badge + "</div>"
            "<div style='display:flex;justify-content:space-between;color:#a0a0a0;font-size:12px'>"
            f"<span>Progress</span><span>{steptxt}</span></div>" + bar + info + "</div>")


def dash_log():
    log = _TRAIN.get("log")
    if not log or not os.path.exists(log):
        return "(no active training log)"
    try:
        with open(log, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-40:])
    except Exception:
        return ""


def _hw_bar(pct, color="#1f6feb"):
    pct = max(0.0, min(100.0, float(pct)))
    return ("<div style='background:#16213e;border-radius:4px;height:6px;overflow:hidden;margin-top:4px'>"
            f"<div style='width:{pct:.0f}%;height:100%;background:{color}'></div></div>")


def hardware_html():
    cmd = ["nvidia-smi",
           "--query-gpu=name,temperature.gpu,utilization.gpu,fan.speed,memory.used,memory.total,"
           "clocks.current.graphics,power.draw,power.limit",
           "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10,
                             env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        name, temp, util, fan, mused, mtot, clk, pdraw, plim = [
            x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        util_f = float(util)
        mem_pct = (float(mused) / float(mtot) * 100) if float(mtot) else 0
        load_col = "#2ea043" if util_f < 50 else ("#EF9F27" if util_f < 85 else "#da3633")
        lab = "<div style='font-size:12px'><span style='color:#a0a0a0'>{}</span><br><b>{}</b></div>"
        grid = (
            "<div style='display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px'>"
            + lab.format("🌡 Temperature", f"{temp}°C")
            + ("<div style='font-size:12px'><span style='color:#a0a0a0'>⚙ GPU Load</span> <b>"
               f"{util}%</b>" + _hw_bar(util_f, load_col) + "</div>")
            + lab.format("🌀 Fan Speed", f"{fan}%")
            + ("<div style='font-size:12px'><span style='color:#a0a0a0'>🗄 Memory</span> <b>"
               f"{mem_pct:.0f}%</b>" + _hw_bar(mem_pct)
               + f"<div style='color:#a0a0a0;font-size:11px;margin-top:2px'>"
               f"{float(mused)/1024:.1f} GB / {float(mtot)/1024:.1f} GB</div></div>")
            + lab.format("⏱ Clock Speed", f"{clk} MHz")
            + lab.format("⚡ Power Draw", f"{float(pdraw):.0f}W / {float(plim):.0f}W")
            + "</div>")
        return (f"<div style='background:#242424;border-radius:10px;padding:14px'>"
                f"<b style='font-size:14px'>{name}</b>{grid}</div>")
    except Exception:
        return ("<div style='background:#242424;border-radius:10px;padding:14px;color:#a0a0a0'>"
                "GPU: nvidia-smi unavailable</div>")


def safetensors_html():
    # Show only the CURRENT run's checkpoints: the running job's output folder, else the
    # most-recently-written run folder. (Walking the whole output root mixed every LoRA.)
    root = load_state().get("output_root") or os.path.join(ROOT, "output")
    with _jobs_lock:
        running = next((j for j in _jobs if j.get("status") == "running"), None)
    folder = _job_output_dir(running) if running else None
    if not folder or not os.path.isdir(folder):
        try:
            subs = [os.path.join(root, d) for d in os.listdir(root)
                    if os.path.isdir(os.path.join(root, d))]
            folder = max(subs, key=os.path.getmtime) if subs else root
        except Exception:
            folder = root
    items = []
    try:
        for f in os.listdir(folder):                      # one job folder = flat
            if f.lower().endswith(".safetensors"):
                full = os.path.join(folder, f)
                try:
                    items.append((f, os.path.getsize(full) / (1024 * 1024), os.path.getmtime(full)))
                except Exception:
                    pass
    except Exception:
        pass
    items.sort(key=lambda x: x[2], reverse=True)
    items = items[:40]
    if not items:
        return "<div style='color:#a0a0a0;font-size:12px;padding:6px'>No .safetensors yet.</div>"
    label = os.path.basename(os.path.normpath(folder))
    header = (f"<div style='font-size:11px;color:#a0a0a0;padding:2px 2px 8px'>📁 {label}</div>")
    rows = "".join(
        "<div style='display:flex;justify-content:space-between;font-size:12px;padding:5px 0;"
        f"border-bottom:1px solid #2a2a3e'><span>📦 {f}</span>"
        f"<span style='color:#a0a0a0'>{s:.1f} MB</span></div>" for f, s, _ in items)
    return f"<div style='background:#242424;border-radius:10px;padding:12px'>{header}{rows}</div>"


def refresh_monitor():
    # Full visibility refresh only while the Jobs tab is open (page index 1) — there a
    # completed job moves itself to Idle live. On any other tab, content-only so toggling
    # visibility on the hidden Jobs page can't leak onto the current tab.
    jobs = render_jobs() if _active_tab == 1 else refresh_job_cells()
    return (*jobs, dashboard_train_html(), dash_log(), hardware_html(), safetensors_html())


# ── clean shutdown ───────────────────────────────────────────────────────────
def shutdown():
    def _kill():
        time.sleep(0.7)
        os._exit(0)
    threading.Thread(target=_kill, daemon=True).start()
    return "TrainerXL is shutting down — you can close this tab."


RESTART_FLAG = os.path.join(HERE, ".restart")


def restart():
    # Drop a flag and exit; trainerxl.bat sees it and relaunches. (os.execv is not a
    # real re-exec on Windows, so an exit-code/sentinel loop is the reliable way.)
    try:
        open(RESTART_FLAG, "w").close()
    except Exception:
        pass

    def _go():
        time.sleep(0.7)
        os._exit(0)
    threading.Thread(target=_go, daemon=True).start()
    return "TrainerXL is restarting — reload this tab in a few seconds."


# ── settings helpers ─────────────────────────────────────────────────────────
def settings_text():
    st = load_state()
    return (
        "**Remembered**\n\n"
        f"- Buckets: `{st.get('last_buckets', '—')}`\n"
        f"- Last base model: `{st.get('last_base', '—')}`\n"
        f"- Last dataset: `{st.get('last_dataset', '—')}`\n\n"
        "**Locations**\n\n"
        f"- Engine (vendored kohya): `{SD_SCRIPTS}`\n"
        f"- State file: `{STATE_FILE}`\n"
        f"- Jobs / logs: `{os.path.join(ROOT, 'jobs')}`\n"
    )


def clear_state():
    try:
        os.remove(STATE_FILE)
    except Exception:
        pass
    return settings_text() + "\n\n_Cleared — reload the page to reset the form._"


# ── Datasets tab: paginated image cards with editable tags + captions ────────
def ds_render(dataset_path, page, show_tags, show_caps):
    """Fill the DS_CARDS card pool for the given dataset + page. Per card returns
    [column-visible, image, tags-box, caption-box]; then [page label, page, paths]."""
    paths = list_images(dataset_path) if dataset_path else []
    total = len(paths)
    pages = max(1, (total + DS_CARDS - 1) // DS_CARDS)
    page = max(0, min(int(page or 0), pages - 1))
    start = page * DS_CARDS
    out = []
    for i in range(DS_CARDS):
        idx = start + i
        if idx < total:
            p = paths[idx]
            tags, cap = _read_tagcap(p)
            out += [gr.update(visible=True), gr.update(value=_img_tag(p)),
                    gr.update(value=tags, visible=bool(show_tags)),
                    gr.update(value=cap, visible=bool(show_caps))]
        else:
            out += [gr.update(visible=False), gr.update(value=""),
                    gr.update(visible=False, value=""), gr.update(visible=False, value="")]
    label = f"**Page {page + 1} / {pages}** · {total} images" if total else "_No images._"
    return [*out, label, page, paths]


def ds_select(dataset_path, show_tags, show_caps):
    return ds_render(dataset_path, 0, show_tags, show_caps)


def ds_prev(dataset_path, page, show_tags, show_caps):
    return ds_render(dataset_path, int(page or 0) - 1, show_tags, show_caps)


def ds_next(dataset_path, page, show_tags, show_caps):
    return ds_render(dataset_path, int(page or 0) + 1, show_tags, show_caps)


def save_card(i, tags_val, cap_val, paths, page):
    idx = int(page or 0) * DS_CARDS + i
    if paths and 0 <= idx < len(paths):
        _write_tagcap(paths[idx], tags_val, cap_val)


# ── sample-prompt pool (one single-line box per prompt + Add) ────────────────
def join_prompts(*vals):
    """Combine the per-line prompt boxes into the hidden aggregator (one per line)."""
    return "\n".join(v.strip() for v in vals if v and v.strip())


def reveal_prompt(n):
    """'Add' reveals the next hidden prompt box."""
    n = min(N_PROMPTS, int(n) + 1)
    return (n, *[gr.update(visible=(i < n)) for i in range(N_PROMPTS)])


# ── dataset quick-pick (from the datasets folder named in Settings) ──
def _dataset_choices(root):
    """(label=folder name, value=full path) for datasets under the root."""
    return [(n, os.path.join(root, n)) for n in list_datasets(root)]


def on_dataset_change(path):
    """Dataset dropdown value is the full path -> persist + update image count."""
    if path:
        save_state({"last_dataset": path})
    return effective_images(path) if path else 0


def refresh_datasets(root):
    return gr.update(choices=_dataset_choices(root))


def on_droot(root):
    if root:
        save_state({"datasets_root": root})
    return gr.update(choices=_dataset_choices(root))


def pick_droot(current, request: gr.Request):
    """Browse for the datasets folder (native dialog when local)."""
    if _is_local(request):
        start = current if (current and os.path.isdir(current)) else (
            load_state().get("datasets_root") or DEFAULTS.get("dataset") or ROOT)
        ok, path = native_pick("dir", start)
        if ok and path:
            save_state({"datasets_root": path})
            return path, gr.update(choices=_dataset_choices(path))
    return gr.update(), gr.update()


# ── base-model quick-pick (from the base models folder named in Settings) ──
def list_models(root: str) -> list:
    try:
        return [n for n in sorted(os.listdir(root), key=str.lower)
                if os.path.splitext(n)[1].lower() in MODEL_EXTS]
    except Exception:
        return []


def _model_choices(root: str):
    """(label=filename, value=full path) so the dropdown's value is a usable path."""
    return [(n, os.path.join(root, n)) for n in list_models(root)]


def refresh_models(root):
    return gr.update(choices=_model_choices(root))


def on_broot(root):
    if root:
        save_state({"models_root": root})
    return gr.update(choices=_model_choices(root))


def pick_broot(current, request: gr.Request):
    """Browse for the base models folder (native dialog when local)."""
    if _is_local(request):
        start = current if (current and os.path.isdir(current)) else (
            load_state().get("models_root") or ROOT)
        ok, path = native_pick("dir", start)
        if ok and path:
            save_state({"models_root": path})
            return path, gr.update(choices=_model_choices(path))
    return gr.update(), gr.update()


def on_oroot(root):
    if root:
        save_state({"output_root": root})


def pick_oroot(current, request: gr.Request):
    """Browse for the output folder (native dialog when local)."""
    if _is_local(request):
        start = current if (current and os.path.isdir(current)) else (
            load_state().get("output_root") or ROOT)
        ok, path = native_pick("dir", start)
        if ok and path:
            save_state({"output_root": path})
            return path
    return gr.update()


# ── UI (AI-Toolkit-style: left sidebar nav + content pages) ──────────────────
_st = load_state()
_init_ds = _st.get("last_dataset", "")
_init_model = _st.get("last_model", "SDXL")
if _init_model not in MODEL_BUCKETS:
    _init_model = "SDXL"
_model_opts = [str(s) for s in MODEL_BUCKETS[_init_model]]
_init_buckets = [b for b in (_st.get("last_buckets") or []) if b in _model_opts] \
    or [str(s) for s in MODEL_DEFAULT[_init_model]]
_init_droot = _st.get("datasets_root") or ""   # don't scan the app folder if unset
if _init_droot and os.path.normpath(_init_droot) == os.path.normpath(ROOT):
    _init_droot = ""                            # ignore a stale value pointing at TrainerXL itself
_init_dschoices = _dataset_choices(_init_droot)
_init_dsval = _init_ds or None
_init_broot = _st.get("models_root") or ""
_init_bchoices = _model_choices(_init_broot)
_init_bval = _st.get("last_base") or None
_init_oroot = _st.get("output_root") or ""


def _fi(k):
    return _st.get("last_" + k, FIELD_DEFAULTS[k])


_init_prompts = [p for p in (_st.get("last_prompts", "") or "").splitlines() if p.strip()]
_init_nvis = min(N_PROMPTS, max(1, len(_init_prompts)))

with gr.Blocks(title="TrainerXL") as demo:
    with gr.Row(elem_id="xl_app"):
        # ───── sidebar ─────
        with gr.Column(scale=1, min_width=215, elem_id="xl_sidebar"):
            gr.Markdown("# ◼ TrainerXL", elem_id="xl_title")
            nav_calc = gr.Button("🧮  Calculator", elem_classes="xl-nav")
            nav_jobs = gr.Button("🧠  Training Jobs", elem_classes="xl-nav")
            nav_dash = gr.Button("📊  Dashboard", elem_classes="xl-nav")
            nav_ds = gr.Button("🖼️  Datasets", elem_classes="xl-nav")
            nav_set = gr.Button("⚙️  Settings", elem_classes="xl-nav")
            gr.Markdown(elem_id="xl_navspacer")
            restart_link = gr.Button("🔄 Restart", elem_classes="xl-foot")
            kill_link = gr.Button("⛔ Shut Down", elem_classes="xl-foot")
            foot_status = gr.Markdown("")

        # ───── main content ─────
        with gr.Column(scale=5, elem_id="xl_main"):

            # ===== Calculator (AI-Toolkit card layout) =====
            with gr.Group(visible=False) as page_calc:
                with gr.Row(elem_id="xl_calc_head"):
                    gr.Markdown("## 🧮 Calculator")
                    add_btn = gr.Button("➕ Add to Queue", elem_classes="xl-green",
                                        scale=0, min_width=180)
                calc_status = gr.Markdown("")

                # ── CALCULATOR card — calc inputs + dataset/augmentation ──
                with gr.Group(elem_classes="xl-card"):
                    gr.Markdown("CALCULATOR", elem_classes="xl-cardtitle")
                    # Line 1: LoRA Type · Target Dataset (+refresh) · Detected Images · Rank Cap · Calculate
                    with gr.Row(elem_classes="xl-fieldrow"):
                        lt = gr.Dropdown(LORA_TYPES, value="character", label="LoRA Type",
                                         scale=0, min_width=140)
                        dataset_dd = gr.Dropdown(_init_dschoices, value=_init_dsval,
                                                 label="Target Dataset", scale=0, min_width=230,
                                                 allow_custom_value=True)
                        ds_refresh = gr.Button("🔄", scale=0, min_width=42, elem_classes="xl-ico")
                        img_count = gr.Number(value=effective_images(_init_ds), label="Detected Images",
                                              interactive=False, scale=0, min_width=130,
                                              elem_id="xl_imgcount")
                        rc = gr.Dropdown(RANK_CAP_OPTIONS, value="auto", label="Rank Cap",
                                         scale=0, min_width=110)
                        calc_btn = gr.Button("🧮 Calculate", variant="primary",
                                             scale=0, min_width=150)
                    # Line 2: Manual Multiplier · Caption Dropout · Flip X (toggle) · Resolutions
                    with gr.Row(elem_classes="xl-fieldrow"):
                        fac = gr.Number(value=1.0, label="Manual Multiplier", scale=0, min_width=140)
                        capdrop_in = gr.Number(value=_fi("caption_dropout"), label="Caption Dropout",
                                               scale=0, min_width=140)
                        flip_x = gr.CheckboxGroup(choices=["Flip X"],
                                                  value=(["Flip X"] if _st.get("last_flip_x", False) else []),
                                                  label="Flip X axis", scale=0, min_width=110)
                        buckets = gr.CheckboxGroup(choices=_model_opts, value=_init_buckets,
                                                   label="Resolutions", scale=1, min_width=220)

                # ── MODEL / TARGET / SAVE cards (one row) ──
                with gr.Row():
                    with gr.Column():
                        with gr.Group(elem_classes="xl-card"):
                            gr.Markdown("MODEL", elem_classes="xl-cardtitle")
                            model = gr.Dropdown(MODELS, value=_init_model, label="Architecture",
                                                allow_custom_value=True)
                            with gr.Row(elem_classes="xl-fieldrow"):
                                base = gr.Dropdown(_init_bchoices, value=_init_bval, label="Base model",
                                                   scale=1, allow_custom_value=True)
                                base_refresh = gr.Button("🔄", scale=0, min_width=42, elem_classes="xl-ico")
                            name = gr.Textbox(label="Output name", value=_st.get("last_name", "my_lora"),
                                              max_length=20)
                    with gr.Column():
                        with gr.Group(elem_classes="xl-card"):
                            gr.Markdown("TARGET", elem_classes="xl-cardtitle")
                            rank_in = gr.Number(value=_fi("rank"), label="Rank", precision=0)
                            conv_in = gr.Number(value=_fi("conv_rank"), label="Conv Rank", precision=0)
                            alpha_in = gr.Number(value=_fi("net_alpha"), label="Net Alpha", precision=0)
                    with gr.Column():
                        with gr.Group(elem_classes="xl-card"):
                            gr.Markdown("SAVE", elem_classes="xl-cardtitle")
                            mp_in = gr.Dropdown(MIXED_PRECISIONS, value=_fi("mixed_precision"),
                                                label="Mixed Precision")
                            save_in = gr.Number(value=_fi("save_every"), label="Save Every", precision=0)

                # ── TRAINING card ──
                with gr.Group(elem_classes="xl-card"):
                    gr.Markdown("TRAINING", elem_classes="xl-cardtitle")
                    with gr.Row(elem_classes="xl-fieldrow"):
                        bs = gr.Number(value=2, label="Batch", precision=0, scale=1, min_width=110)
                        ga_in = gr.Number(value=_fi("grad_accum"), label="Grad Accum", precision=0,
                                          scale=1, min_width=110)
                        steps_in = gr.Number(value=_fi("steps"), label="Steps", precision=0,
                                             maximum=99999, scale=1, min_width=110)
                        lr_in = gr.Number(value=_fi("lr"), label="Learning Rate", scale=1, min_width=110)
                    with gr.Row(elem_classes="xl-fieldrow"):
                        telr_in = gr.Number(value=_fi("te_lr"), label="TE LR", scale=1, min_width=110)
                        wd_in = gr.Number(value=_fi("weight_decay"), label="Weight Decay",
                                          scale=1, min_width=110)
                        snr_in = gr.Number(value=_fi("min_snr"), label="Min SNR", precision=0,
                                           scale=1, min_width=110)
                        noise_in = gr.Number(value=_fi("noise_offset"), label="Noise Offset",
                                             scale=1, min_width=110)
                    with gr.Row(elem_classes="xl-fieldrow"):
                        seed_in = gr.Number(value=_fi("seed"), label="Seed", precision=0,
                                            scale=1, min_width=110)
                        sched_in = gr.Dropdown(SCHEDULERS, value=_fi("scheduler"), label="Scheduler",
                                               scale=1, min_width=190)
                        loss_in = gr.Dropdown(LOSS_TYPES, value=_st.get("last_loss_type", "l2"),
                                              label="Loss Type", scale=1, min_width=140)

                # ── SAMPLE card — one single-line box each, "Add" reveals more ──
                with gr.Group(elem_classes="xl-card"):
                    gr.Markdown("SAMPLE", elem_classes="xl-cardtitle")
                    se = gr.Checkbox(value=bool(_st.get("last_sample_every", 0)),
                                     label="Generate samples at each checkpoint (uses Save Every)",
                                     scale=0, min_width=320)
                    sp = gr.Textbox(visible=False)            # hidden aggregator (one prompt per line)
                    prompt_boxes = []
                    for i in range(N_PROMPTS):
                        pb = gr.Textbox(value=(_init_prompts[i] if i < len(_init_prompts) else ""),
                                        label=f"Sample prompt {i + 1}", lines=1, show_label=False,
                                        placeholder="ohwx person smiling, studio lighting",
                                        visible=(i < _init_nvis))
                        prompt_boxes.append(pb)
                    add_prompt_btn = gr.Button("➕ Add", variant="primary", scale=0, min_width=90)
                    prompt_n = gr.State(_init_nvis)

            # ===== Training Jobs (AI-Toolkit Queue / Idle layout) =====
            with gr.Group(visible=False) as page_jobs:
                gr.Markdown("## 🧠 Training Jobs")

                # ── Active queue: green header + STOP, "Empty" when nothing queued ──
                with gr.Row(elem_classes="xl-qhead"):
                    queue_head_md = gr.HTML(_queue_head_html(False, 0),
                                            elem_id="xl_qhead_bar")
                    refresh_btn = gr.Button("Refresh", variant="primary", scale=0, min_width=110)
                    stop_queue_btn = gr.Button("STOP", elem_classes="xl-stopbtn",
                                               scale=0, min_width=80)
                active_cols = gr.HTML(_COLS_HTML, visible=False)
                empty_md = gr.Markdown("Empty", elem_id="xl_empty")

                a_rows, a_cells = [], []
                a_up, a_down, a_pause, a_stop, a_edit, a_del = [], [], [], [], [], []
                for _i in range(MAX_JOBS):
                    with gr.Row(visible=False, elem_classes="xl-jobrow") as _r:
                        a_cells.append(gr.HTML("", elem_classes="xl-jobcell"))
                        a_up.append(gr.Button("⬆", scale=0, min_width=34, elem_classes="xl-ico"))
                        a_down.append(gr.Button("⬇", scale=0, min_width=34, elem_classes="xl-ico"))
                        a_pause.append(gr.Button("⏸", scale=0, min_width=34, elem_classes="xl-ico"))
                        a_stop.append(gr.Button("⏹", scale=0, min_width=34, elem_classes="xl-ico"))
                        a_edit.append(gr.Button("✎", scale=0, min_width=34, elem_classes="xl-ico"))
                        a_del.append(gr.Button("🗑", scale=0, min_width=34, elem_classes="xl-ico"))
                    a_rows.append(_r)

                # ── Idle: completed / paused / stopped jobs ──
                gr.HTML("<div class='xl-qbar xl-idlebar'><b>Idle</b></div>")
                idle_cols = gr.HTML(_COLS_HTML)
                i_rows, i_cells = [], []
                i_play, i_edit, i_del = [], [], []
                for _i in range(MAX_JOBS):
                    with gr.Row(visible=False, elem_classes="xl-jobrow") as _r:
                        i_cells.append(gr.HTML("", elem_classes="xl-jobcell"))
                        i_play.append(gr.Button("▶", scale=0, min_width=34, elem_classes="xl-ico"))
                        i_edit.append(gr.Button("✎", scale=0, min_width=34, elem_classes="xl-ico"))
                        i_del.append(gr.Button("🗑", scale=0, min_width=34, elem_classes="xl-ico"))
                    i_rows.append(_r)

                with gr.Group(visible=False, elem_id="xl_confirm") as confirm_box:
                    confirm_md = gr.Markdown("")
                    with gr.Row():
                        confirm_ok = gr.Button("OK — Delete LoRA & clear output",
                                               variant="stop", scale=0, min_width=240)
                        confirm_cancel = gr.Button("Cancel", scale=0, min_width=100)

            # ===== Dashboard (AI-Toolkit Overview style) =====
            with gr.Group(visible=False) as page_dash:
                gr.Markdown("## 📊 Dashboard")
                with gr.Row():
                    with gr.Column(scale=3):
                        dash_log_box = gr.Textbox(label="Live training log", lines=18,
                                                  interactive=False, elem_id="xl_dashlog")
                    with gr.Column(scale=1):
                        gr.Markdown("### Hardware")
                        dash_hw = gr.HTML("")
                        gr.Markdown("### Safetensors")
                        dash_safe = gr.HTML("")
                # Training overview / progress bar — moved to the bottom of the page
                dash_train = gr.HTML("")

            # ===== Datasets (image cards + tag/caption editing) =====
            with gr.Group(visible=False) as page_ds:
                gr.Markdown("## 🖼️ Datasets")
                with gr.Row():
                    ds_dd2 = gr.Dropdown(_init_dschoices, value=_init_dsval, label="Dataset",
                                         scale=0, min_width=260, allow_custom_value=True)
                    ds2_refresh = gr.Button("🔄", scale=0, min_width=45,
                                            elem_id="xl_ds2refresh", elem_classes="xl-ico")
                    show_tags_cb = gr.Checkbox(value=False, label="Show Tags", scale=0,
                                               min_width=130, elem_classes="xl-cbline")
                    show_caps_cb = gr.Checkbox(value=False, label="Show Captions", scale=0,
                                               min_width=175, elem_classes="xl-cbline")
                with gr.Row(elem_classes="xl-pagerow"):
                    ds_prev_btn = gr.Button("◀ Prev", variant="primary", scale=0, min_width=90)
                    ds_page_lbl = gr.Markdown("", elem_classes="xl-pagelbl")
                    ds_next_btn = gr.Button("Next ▶", variant="primary", scale=0, min_width=90)

                ds_grps, ds_imgs, ds_tags, ds_caps = [], [], [], []
                for _row in range(DS_CARDS // 4):
                    with gr.Row():
                        for _col in range(4):
                            with gr.Column(scale=1, min_width=170, visible=False) as _c:
                                _im = gr.HTML("")          # lazy <img> set by ds_render
                                _tg = gr.Textbox(visible=False, lines=2, show_label=False,
                                                 container=False, placeholder="tags (comma-separated)")
                                _cp = gr.Textbox(visible=False, lines=3, show_label=False,
                                                 container=False, placeholder="caption")
                            ds_grps.append(_c); ds_imgs.append(_im); ds_tags.append(_tg); ds_caps.append(_cp)
                ds_page_state = gr.State(0)
                ds_paths_state = gr.State([])

            # ===== Settings =====
            with gr.Group(visible=False) as page_set:
                gr.Markdown("## ⚙️ Settings")
                gr.Markdown("Default folders (set once — the Calculator's dropdowns read from these).")
                with gr.Row(elem_classes="xl-folderrow"):
                    droot = gr.Textbox(label="Datasets folder", value=_init_droot,
                                       scale=1, elem_classes="xl-folderbox")
                    droot_browse = gr.Button("\U0001F4C1 Browse", scale=0, min_width=120,
                                             elem_classes="xl-browse")
                with gr.Row(elem_classes="xl-folderrow"):
                    broot = gr.Textbox(label="Base models folder", value=_init_broot,
                                       scale=1, elem_classes="xl-folderbox")
                    broot_browse = gr.Button("\U0001F4C1 Browse", scale=0, min_width=120,
                                             elem_classes="xl-browse")
                with gr.Row(elem_classes="xl-folderrow"):
                    oroot = gr.Textbox(label="Output folder", value=_init_oroot,
                                       scale=1, elem_classes="xl-folderbox")
                    oroot_browse = gr.Button("\U0001F4C1 Browse", scale=0, min_width=120,
                                             elem_classes="xl-browse")

                gr.Markdown("### Network")
                with gr.Row():
                    port_in = gr.Number(value=int(_st.get("server_port") or PORT),
                                        label="Web UI port (restart to apply)", precision=0,
                                        minimum=1, maximum=65535, scale=0, min_width=220)
                    gr.Markdown("Change if another app (e.g. SD.Next) already uses the default "
                                f"**{PORT}**. Takes effect after **🔄 Restart**.")

                gr.Markdown("### Fine Tuning")
                with gr.Row():
                    ft_optimizer = gr.Dropdown(OPTIMIZERS, value=_st.get("ft_optimizer", "AdamW"),
                                               label="Optimizer", scale=0, min_width=170)
                    ft_grad_ckpt = gr.Checkbox(value=bool(_st.get("ft_grad_ckpt", True)),
                                               label="Gradient checkpointing", scale=0, min_width=200)
                    ft_capdrop0 = gr.Checkbox(value=bool(_st.get("ft_caption_drop0", False)),
                                              label="Caption Dropout = 0", scale=0, min_width=190)
                    ft_autobal = gr.Checkbox(value=bool(_st.get("ft_auto_balance", True)),
                                             label="Auto-balance folders", scale=0, min_width=200)
                    ft_loraplus = gr.Checkbox(value=bool(_st.get("ft_loraplus", False)),
                                              label="LoRA+ (experimental)", scale=0, min_width=180)

                settings_md = gr.Markdown(settings_text())
                clear_state_btn = gr.Button("Clear remembered defaults", variant="secondary")

    monitor_timer = gr.Timer(2.0)

    # ── nav ──
    _pages = [page_calc, page_jobs, page_dash, page_ds, page_set]

    def _nav(i):
        global _active_tab
        _active_tab = i
        return [gr.update(visible=(k == i)) for k in range(len(_pages))]
    nav_calc.click(lambda: _nav(0), None, _pages)
    nav_jobs.click(lambda: _nav(1), None, _pages)
    nav_dash.click(lambda: _nav(2), None, _pages)
    nav_ds.click(lambda: _nav(3), None, _pages)
    nav_set.click(lambda: _nav(4), None, _pages)
    # All 5 pages are built visible=False so none is the "initially-visible" group that this
    # Gradio build fails to collapse on a runtime hide (its cards leaked as empty bars on every
    # other tab). Reveal Calculator on load through the SAME toggle path every nav button uses.

    # ── dataset / base-model dropdowns + the folder roots in Settings ──
    dataset_dd.change(on_dataset_change, dataset_dd, img_count)
    ds_refresh.click(refresh_datasets, droot, dataset_dd)
    base_refresh.click(refresh_models, broot, base)
    droot.change(on_droot, droot, dataset_dd)
    droot_browse.click(pick_droot, droot, [droot, dataset_dd])
    broot.change(on_broot, broot, base)
    broot_browse.click(pick_broot, broot, [broot, base])
    oroot.change(on_oroot, oroot, None)
    oroot_browse.click(pick_oroot, oroot, oroot)
    port_in.change(lambda v: save_state(
        {"server_port": int(v)} if v and 1 <= int(v) <= 65535 else {}), port_in, None)

    def _on_model(m):
        opts = [str(s) for s in MODEL_BUCKETS.get(m, [1024])]
        default = [str(s) for s in MODEL_DEFAULT.get(m, [1024])]
        return gr.update(choices=opts, value=default)
    model.change(_on_model, model, buckets)

    # ── actions ──
    _calc_out = [img_count, steps_in, save_in, rank_in, conv_in, alpha_in,
                 lr_in, telr_in, wd_in, ga_in, noise_in, snr_in, seed_in, capdrop_in, sched_in,
                 calc_status]
    calc_btn.click(calculate, [lt, fac, bs, rc, dataset_dd, model, buckets], _calc_out)

    # Settings → Fine Tuning: persist globally (read at build time by _spec_from_fields)
    ft_optimizer.change(lambda v: save_state({"ft_optimizer": v}), ft_optimizer, None)
    ft_grad_ckpt.change(lambda v: save_state({"ft_grad_ckpt": bool(v)}), ft_grad_ckpt, None)
    ft_capdrop0.change(lambda v: save_state({"ft_caption_drop0": bool(v)}), ft_capdrop0, None)
    ft_autobal.change(lambda v: save_state({"ft_auto_balance": bool(v)}), ft_autobal, None)
    ft_loraplus.change(lambda v: save_state({"ft_loraplus": bool(v)}), ft_loraplus, None)

    # sample-prompt pool: each box feeds the hidden aggregator; Add reveals the next box
    for pb in prompt_boxes:
        pb.change(join_prompts, prompt_boxes, sp)
    add_prompt_btn.click(reveal_prompt, prompt_n, [prompt_n, *prompt_boxes])

    _inputs = [lt, fac, bs, name, base, dataset_dd, oroot, model, buckets, sp, se, flip_x,
               steps_in, save_in, rank_in, conv_in, alpha_in, lr_in, telr_in,
               wd_in, ga_in, noise_in, snr_in, seed_in, capdrop_in, sched_in, mp_in, loss_in]
    # ── Training Jobs: queue header + active/idle row pools ──
    _render_targets = [queue_head_md, empty_md, active_cols]
    for _i in range(MAX_JOBS):
        _render_targets += [a_rows[_i], a_cells[_i]]
    for _i in range(MAX_JOBS):
        _render_targets += [i_rows[_i], i_cells[_i], i_play[_i]]
    _del_out = _render_targets + [confirm_box, confirm_md]
    EDIT_OUT = list(_inputs) + list(prompt_boxes) + [prompt_n] + _pages

    add_btn.click(add_to_queue, _inputs, _render_targets + [calc_status])
    refresh_btn.click(render_jobs, None, _render_targets)
    stop_queue_btn.click(stop_running, None, _render_targets)
    confirm_ok.click(confirm_delete, None, _del_out)
    confirm_cancel.click(cancel_delete, None, _del_out)
    for _i in range(MAX_JOBS):
        a_up[_i].click(lambda i=_i: job_up(i), None, _render_targets)
        a_down[_i].click(lambda i=_i: job_down(i), None, _render_targets)
        a_pause[_i].click(lambda i=_i: job_pause(i), None, _render_targets)
        a_stop[_i].click(lambda i=_i: job_stop(i), None, _render_targets)
        a_del[_i].click(lambda i=_i: job_delete(i, "active"), None, _del_out)
        a_edit[_i].click(lambda i=_i: job_edit(i, "active"), None, EDIT_OUT)
        i_play[_i].click(lambda i=_i: job_play(i), None, _render_targets)
        i_del[_i].click(lambda i=_i: job_delete(i, "idle"), None, _del_out)
        i_edit[_i].click(lambda i=_i: job_edit(i, "idle"), None, EDIT_OUT)

    monitor_timer.tick(refresh_monitor, None,
                       _render_targets + [dash_train, dash_log_box, dash_hw, dash_safe])

    # ── Datasets tab: card grid + tag/caption editing ──
    _ds_render_targets = []
    for _i in range(DS_CARDS):
        _ds_render_targets += [ds_grps[_i], ds_imgs[_i], ds_tags[_i], ds_caps[_i]]
    _ds_render_targets += [ds_page_lbl, ds_page_state, ds_paths_state]
    _ds_ctrl_in = [ds_dd2, ds_page_state, show_tags_cb, show_caps_cb]

    ds_dd2.change(ds_select, [ds_dd2, show_tags_cb, show_caps_cb], _ds_render_targets)
    show_tags_cb.change(ds_render, _ds_ctrl_in, _ds_render_targets)
    show_caps_cb.change(ds_render, _ds_ctrl_in, _ds_render_targets)
    ds_prev_btn.click(ds_prev, _ds_ctrl_in, _ds_render_targets)
    ds_next_btn.click(ds_next, _ds_ctrl_in, _ds_render_targets)
    ds2_refresh.click(refresh_datasets, droot, ds_dd2)
    for _i in range(DS_CARDS):
        ds_tags[_i].change(lambda tv, cv, paths, page, i=_i: save_card(i, tv, cv, paths, page),
                           [ds_tags[_i], ds_caps[_i], ds_paths_state, ds_page_state], None)
        ds_caps[_i].change(lambda tv, cv, paths, page, i=_i: save_card(i, tv, cv, paths, page),
                           [ds_tags[_i], ds_caps[_i], ds_paths_state, ds_page_state], None)
    demo.load(ds_render, _ds_ctrl_in, _ds_render_targets)

    clear_state_btn.click(clear_state, None, settings_md)
    restart_link.click(restart, None, foot_status)
    kill_link.click(shutdown, None, foot_status)


def _allowed_paths():
    """Drive roots of the configured folders, so the Datasets tab's <img> tags
    (served via /gradio_api/file=) can read dataset images."""
    roots = set()
    st = load_state()
    for v in (st.get("datasets_root"), st.get("output_root"), st.get("models_root"), ROOT):
        if v:
            drv = os.path.splitdrive(os.path.abspath(v))[0]
            if drv:
                roots.add(drv + os.sep)
    return [r for r in roots if os.path.isdir(r)]


if __name__ == "__main__":
    _ensure_cron()   # start the server-side queue worker (runs regardless of browser sessions)
    # Bootstrap ETA history from finished LoRAs in the Output folder (only while the log isn't
    # full — once 20 real/seeded runs exist this is skipped). Gives ETA a starting point.
    if _times_count() < _TIMES_KEEP:
        _seed_times_from_output(load_state().get("output_root") or os.path.join(ROOT, "output"))
    try:
        _port = int(load_state().get("server_port") or PORT)
        if not (1 <= _port <= 65535):
            _port = PORT
    except (ValueError, TypeError):
        _port = PORT
    print(f"[TrainerXL] serving on http://0.0.0.0:{_port}  (open from any LAN browser)")
    demo.launch(server_name="0.0.0.0", server_port=_port, inbrowser=False,
                theme=THEME, css=CSS, allowed_paths=_allowed_paths())
