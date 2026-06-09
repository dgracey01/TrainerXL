"""
native_picker.py — native OS folder/file dialog for TrainerXL.

Run as a subprocess by web/app.py when the browser is on the SAME machine as the
server (so the dialog appears on a screen the user can actually see). Kept in its
own process so tkinter gets a clean mainloop.

Usage: python native_picker.py <dir|file> [start_dir]
Prints the chosen path to stdout ('' if cancelled). Exits non-zero if the dialog
can't be shown, so the server falls back to the in-browser navigator.
"""
import sys

mode = sys.argv[1] if len(sys.argv) > 1 else "dir"
start = sys.argv[2] if len(sys.argv) > 2 else ""

try:
    import tkinter as tk
    from tkinter import filedialog
except Exception:
    sys.exit(2)  # no tk -> fall back to in-browser navigator

try:
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    if mode == "file":
        path = filedialog.askopenfilename(
            title="TrainerXL — select model file",
            initialdir=start or None,
            filetypes=[("Model files", "*.safetensors *.ckpt *.sft"), ("All files", "*.*")])
    else:
        path = filedialog.askdirectory(
            title="TrainerXL — select folder", initialdir=start or None, mustexist=True)
    root.destroy()
except Exception:
    sys.exit(3)

sys.stdout.write(path or "")
