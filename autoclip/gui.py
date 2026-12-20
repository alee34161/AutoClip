"""Simple window for making clips: pick a recording or folder, set options, run.

Launch with AutoClip.bat (double-click) or `python -m autoclip.gui`.
Uses the same pipeline and safety rules as the command line. Remembers the last folders
and settings in data/gui_state.json (private, gitignored).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import sys
import threading
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from autoclip.config import Config, ConfigError, load_config
from autoclip.paths import DATA_DIR, MODELS_DIR, REPO_ROOT, WORK_DIR, require_within

log = logging.getLogger("autoclip.gui")

STATE_PATH = DATA_DIR / "gui_state.json"


# ---------------------------------------------------------------------------
# Pure helpers (tested without a window)
# ---------------------------------------------------------------------------

@dataclass
class GuiState:
    last_input_dir: str = ""
    review_dir: str = ""
    sensitivity: float | None = None
    pre_seconds: float | None = None
    post_seconds: float | None = None


def load_state(path: Path = STATE_PATH) -> GuiState:
    """Read saved GUI state; anything missing or malformed falls back to defaults."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return GuiState()
    if not isinstance(raw, dict):
        return GuiState()
    state = GuiState()
    for f in fields(GuiState):
        value = raw.get(f.name)
        if f.name in ("last_input_dir", "review_dir"):
            if isinstance(value, str):
                setattr(state, f.name, value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            setattr(state, f.name, float(value))
    return state


def save_state(state: GuiState, path: Path = STATE_PATH, data_dir: Path = DATA_DIR) -> None:
    path = require_within(path, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(state), indent=2), encoding="utf-8")


def clean_path_text(text: str) -> str:
    """Accept pasted paths, including Explorer's 'Copy as path' quotes."""
    return text.strip().strip('"').strip()


def parse_number(text: str, label: str) -> float:
    try:
        return float(text.strip())
    except ValueError:
        raise ValueError(f"{label} must be a number (got {text!r})") from None


def apply_settings(base: Config, sensitivity: str, pre: str, post: str) -> Config:
    """Config with the GUI's sensitivity/pre/post applied and validated."""
    return base.with_overrides(
        sensitivity=parse_number(sensitivity, "Sensitivity"),
        pre_seconds=parse_number(pre, "Seconds before peak"),
        post_seconds=parse_number(post, "Seconds after peak"),
    )


def folder_to_open(review_dir: Path, recordings: list[Path]) -> Path:
    """After a run: the recording's clip subfolder if there was exactly one, else the review folder."""
    if len(recordings) == 1:
        sub = review_dir / recordings[0].stem
        if sub.is_dir():
            return sub
    return review_dir


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------

class QueueLogHandler(logging.Handler):
    def __init__(self, q: queue.Queue) -> None:
        super().__init__(level=logging.INFO)
        self.q = q
        self.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        # only auto-clipper's own messages; TensorFlow/absl chatter stays out of the window
        if record.name.startswith("autoclip"):
            self.q.put(("text", self.format(record)))


class App:
    def __init__(self, root, base_cfg: Config, state: GuiState) -> None:
        import tkinter as tk
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText

        self.tk = tk
        self.root = root
        self.base_cfg = base_cfg
        self.state = state
        self.q: queue.Queue = queue.Queue()
        self.running = False
        self.last_open_target: Path | None = None

        root.title("auto-clipper")
        root.minsize(760, 480)
        frm = ttk.Frame(root, padding=10)
        frm.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(4, weight=1)

        self.input_var = tk.StringVar()
        self.review_var = tk.StringVar(value=state.review_dir or str(base_cfg.review_dir))
        self.sens_var = tk.StringVar()
        self.pre_var = tk.StringVar()
        self.post_var = tk.StringVar()
        self.set_settings(
            state.sensitivity if state.sensitivity is not None else base_cfg.sensitivity,
            state.pre_seconds if state.pre_seconds is not None else base_cfg.pre_seconds,
            state.post_seconds if state.post_seconds is not None else base_cfg.post_seconds,
        )

        ttk.Label(frm, text="Recording or folder:").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(frm, textvariable=self.input_var).grid(row=0, column=1, sticky="ew", padx=5)
        self.btn_file = ttk.Button(frm, text="File...", command=self.pick_file)
        self.btn_file.grid(row=0, column=2)
        self.btn_folder = ttk.Button(frm, text="Folder...", command=self.pick_folder)
        self.btn_folder.grid(row=0, column=3, padx=(5, 0))

        ttk.Label(frm, text="Review folder:").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(frm, textvariable=self.review_var).grid(row=1, column=1, sticky="ew", padx=5)
        self.btn_review = ttk.Button(frm, text="Browse...", command=self.pick_review)
        self.btn_review.grid(row=1, column=2)

        opts = ttk.Frame(frm)
        opts.grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 4))
        for col, (label, var) in enumerate(
            [("Sensitivity", self.sens_var), ("Seconds before peak", self.pre_var),
             ("Seconds after peak", self.post_var)]
        ):
            ttk.Label(opts, text=label + ":").grid(row=0, column=col * 2, sticky="w", padx=(0 if col == 0 else 14, 4))
            ttk.Entry(opts, textvariable=var, width=7).grid(row=0, column=col * 2 + 1)
        self.btn_reset = ttk.Button(opts, text="Reset to config.toml", command=self.reset_settings)
        self.btn_reset.grid(row=0, column=6, padx=(14, 0))

        actions = ttk.Frame(frm)
        actions.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(4, 8))
        self.btn_dry = ttk.Button(actions, text="Dry run (preview)", command=lambda: self.start(dry_run=True))
        self.btn_dry.pack(side="left")
        self.btn_run = ttk.Button(actions, text="Make clips", command=lambda: self.start(dry_run=False))
        self.btn_run.pack(side="left", padx=6)
        self.btn_open = ttk.Button(actions, text="Open review folder", command=self.open_review)
        self.btn_open.pack(side="left")
        self.btn_label = ttk.Button(actions, text="Label clips...", command=self.open_labeler)
        self.btn_label.pack(side="left", padx=6)
        self.label_window = None
        self.recut_lock = threading.Lock()  # one re-cut at a time, even if the Label window is reopened
        self.status = ttk.Label(actions, text="Ready")
        self.status.pack(side="right")

        self.log_box = ScrolledText(frm, height=18, wrap="none", font=("Consolas", 9), state="disabled")
        self.log_box.grid(row=4, column=0, columnspan=4, sticky="nsew")

        self.busy_widgets = [self.btn_file, self.btn_folder, self.btn_review, self.btn_reset,
                             self.btn_dry, self.btn_run]
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self.poll)

        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.append("WARNING ffmpeg/ffprobe not found on PATH. Install with "
                        "`winget install Gyan.FFmpeg`, then sign out and back in (or reboot).")
        self.append("Pick a recording (File...) or a folder of recordings (Folder...), "
                    "then Dry run to preview or Make clips.")

    # -- settings ------------------------------------------------------------
    def set_settings(self, sens: float, pre: float, post: float) -> None:
        self.sens_var.set(f"{sens:g}")
        self.pre_var.set(f"{pre:g}")
        self.post_var.set(f"{post:g}")

    def reset_settings(self) -> None:
        c = self.base_cfg
        self.set_settings(c.sensitivity, c.pre_seconds, c.post_seconds)
        self.review_var.set(str(c.review_dir))

    # -- pickers -------------------------------------------------------------
    def initial_dir(self) -> str | None:
        d = self.state.last_input_dir
        return d if d and Path(d).is_dir() else None

    def pick_file(self) -> None:
        from tkinter import filedialog

        pattern = " ".join(f"*{e}" for e in self.base_cfg.recording_extensions)
        path = filedialog.askopenfilename(
            title="Choose a recording", initialdir=self.initial_dir(),
            filetypes=[("Recordings", pattern), ("All files", "*.*")],
        )
        if path:
            self.input_var.set(str(Path(path)))
            self.state.last_input_dir = str(Path(path).parent)

    def pick_folder(self) -> None:
        from tkinter import filedialog

        path = filedialog.askdirectory(title="Choose a folder of recordings", initialdir=self.initial_dir())
        if path:
            self.input_var.set(str(Path(path)))
            self.state.last_input_dir = str(Path(path))

    def pick_review(self) -> None:
        from tkinter import filedialog

        current = Path(clean_path_text(self.review_var.get()))
        path = filedialog.askdirectory(
            title="Choose the review folder", initialdir=str(current) if current.is_dir() else None
        )
        if path:
            self.review_var.set(str(Path(path)))

    # -- running -------------------------------------------------------------
    def start(self, dry_run: bool) -> None:
        from tkinter import messagebox

        from autoclip.cli import check_review_dir, cloud_warnings, find_recordings

        try:
            cfg = apply_settings(self.base_cfg, self.sens_var.get(), self.pre_var.get(), self.post_var.get())
            input_text = clean_path_text(self.input_var.get())
            if not input_text:
                raise ValueError("Choose a recording or a folder first.")
            recordings = find_recordings(Path(input_text), cfg.recording_extensions)
            review_text = clean_path_text(self.review_var.get())
            if not review_text:
                raise ValueError("Choose a review folder.")
            review_dir = check_review_dir(Path(review_text))
        except (ValueError, ConfigError, FileNotFoundError) as e:
            messagebox.showerror("auto-clipper", str(e))
            return
        if not recordings:
            messagebox.showinfo("auto-clipper", f"No {', '.join(cfg.recording_extensions)} files directly in that folder.")
            return

        self.state.review_dir = str(review_dir)
        self.state.sensitivity, self.state.pre_seconds, self.state.post_seconds = (
            cfg.sensitivity, cfg.pre_seconds, cfg.post_seconds
        )
        self.save()

        self.set_busy(True, "Dry run..." if dry_run else "Making clips...")
        self.append("")
        self.append(f"=== {'Dry run' if dry_run else 'Making clips'}: {len(recordings)} recording(s) "
                    f"-> {review_dir}")
        for warning in cloud_warnings(
            {"auto-clipper folder": REPO_ROOT, "data folder": DATA_DIR.resolve(),
             "models folder": MODELS_DIR.resolve(), "review folder": review_dir, "input": Path(input_text)}
        ):
            self.append(f"WARNING {warning}")
        threading.Thread(
            target=self.worker, args=(recordings, cfg, review_dir, dry_run), daemon=True
        ).start()

    def worker(self, recordings: list[Path], cfg: Config, review_dir: Path, dry_run: bool) -> None:
        from autoclip.cli import format_summary, run

        try:
            results = run(recordings, cfg, review_dir, WORK_DIR, dry_run, keep_work=False,
                          emit=lambda text: self.q.put(("text", text)))
            self.q.put(("text", format_summary(results, dry_run)))
            errors = sum(r.status == "error" for r in results)
            status = (f"Done: {sum(r.clips_written for r in results)} clip(s) + "
                      f"{sum(r.unsure_written for r in results)} unsure written") if not dry_run else "Dry run done"
            if errors:
                status += f", {errors} error(s)"
            self.last_open_target = folder_to_open(review_dir, recordings)
        except Exception as e:  # keep the window alive; report the problem
            log.debug("run failed", exc_info=True)
            self.q.put(("text", f"ERROR {type(e).__name__}: {e}"))
            status = "Failed"
        self.q.put(("done", status))

    def poll(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "text":
                    self.append(payload)
                elif kind == "done":
                    self.set_busy(False, payload)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    # -- misc ----------------------------------------------------------------
    def open_labeler(self) -> None:
        from autoclip.cli import check_review_dir
        from autoclip.label_gui import LabelWindow

        if self.label_window is not None and self.label_window.win.winfo_exists():
            self.label_window.refresh_recordings()
            self.label_window.win.lift()
            return
        self.label_window = LabelWindow(
            self.root, lambda: check_review_dir(Path(clean_path_text(self.review_var.get()))),
            self.base_cfg.recording_extensions, self.base_cfg.mix_track,
            self.base_cfg.recut_pre_seconds, self.base_cfg.recut_post_seconds,
            self.base_cfg.disk_margin_gb, self.recut_lock,
        )

    def open_review(self) -> None:
        from tkinter import messagebox

        target = self.last_open_target
        if target is None or not target.is_dir():
            target = Path(clean_path_text(self.review_var.get()))
        if not target.is_dir():
            messagebox.showinfo("auto-clipper", f"The review folder doesn't exist yet:\n{target}")
            return
        os.startfile(str(target))  # opens Explorer; read-only

    def set_busy(self, busy: bool, status: str) -> None:
        self.running = busy
        for w in self.busy_widgets:
            w.state(["disabled"] if busy else ["!disabled"])
        self.status.config(text=status)

    def append(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def save(self) -> None:
        try:
            save_state(self.state)
        except OSError as e:
            self.append(f"WARNING could not save GUI settings: {e}")

    def on_close(self) -> None:
        from tkinter import messagebox

        if self.running and not messagebox.askyesno(
            "auto-clipper",
            "A run is still in progress. Quit anyway?\n\n"
            "Temporary audio files for the current recording may be left in data\\work.",
        ):
            return
        self.save()
        self.root.destroy()


def main() -> int:
    # Started with pythonw (no console): give print/warnings somewhere harmless to go.
    if sys.stdout is None or sys.stderr is None:
        devnull = open(os.devnull, "w", encoding="utf-8")
        sys.stdout = sys.stdout or devnull
        sys.stderr = sys.stderr or devnull

    import tkinter as tk
    from tkinter import messagebox

    try:  # crisp text on high-DPI screens
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass

    root = tk.Tk()
    try:
        cfg = load_config()
    except ConfigError as e:
        root.withdraw()
        messagebox.showerror("auto-clipper", f"Problem in config.toml:\n\n{e}")
        return 2

    app = App(root, cfg, load_state())
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(QueueLogHandler(app.q))
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
