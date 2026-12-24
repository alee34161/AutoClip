"""Label window: mark each clip of a recording Clip / Include / No for the step-8 classifier.

Opened from the main window ("Label clips..."). Labels are saved on every change; YAMNet
embeddings for each labeled moment are computed in the background from the recording.
Clips are only opened in your player, never modified. "Re-cut Clip labels..." cuts longer
versions of the Clip-labeled moments into the recording's recut/ folder (see recut.py).
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from collections import Counter
from pathlib import Path
from typing import Callable

from autoclip.detect import format_timestamp
from autoclip.labels import (
    Candidate, CandidateList, LabelError, LabelStore, clear_label, embed_moment, has_current_embedding,
    list_recordings, load_candidates, needs_embedding, pending_embeddings,
    save_embedding_if_labeled,
)
from autoclip.paths import LABELS_DIR, UnsafePathError, require_within
from autoclip.recut import RECUT_LABEL, RecutError, RecutResult, plan_recut, run_recut

log = logging.getLogger(__name__)

SHOWN = {"clip": "Clip", "include": "Include", "no": "No", None: ""}
KEYS = {"1": "clip", "2": "include", "3": "no"}


def clip_path(review_dir: Path, stem: str, cand: Candidate) -> Path:
    folder = review_dir / stem
    return folder / cand.filename if cand.set == "main" else folder / cand.set / cand.filename


def deleted_unlabeled(review_dir: Path, cands: CandidateList, store: LabelStore) -> set[str]:
    """Keys of unlabeled moments whose clip file is gone (the user deleted it): hidden from the
    list (REQ-21). Only checks that files exist; nothing is stored, so a returning file shows again."""
    if not review_dir.is_dir():  # drive unplugged / folder renamed: hide nothing
        return set()
    clip_dir = review_dir / cands.stem
    hidden = set()
    for c in cands.clips:
        if store.get(c.key):
            continue
        try:
            path = require_within(clip_path(review_dir, cands.stem, c), clip_dir)
        except UnsafePathError:
            continue
        if not path.is_file():
            hidden.add(c.key)
    return hidden


def row_text(cand: Candidate) -> str:
    return f"{'main' if cand.set == 'main' else 'unsure'} {cand.rank:>3}"


class LabelWindow:
    def __init__(self, parent, get_review_dir: Callable[[], Path], extensions: tuple[str, ...],
                 mix_track: int, recut_pre: float, recut_post: float, disk_margin_gb: float,
                 recut_lock: threading.Lock, labels_dir: Path = LABELS_DIR) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.extensions = extensions
        self.mix_track = mix_track  # full-mix stream for game loudness (-1 = none)
        self.labels_dir = labels_dir
        self.recut_defaults = (recut_pre, recut_post)  # config recut_pre/post_seconds
        self.disk_margin_gb = disk_margin_gb
        self.recut_lock = recut_lock  # owned by the main window: one re-cut at a time, even across reopened Label windows
        self.recut_events: queue.Queue = queue.Queue()
        self.get_review_dir = get_review_dir
        self.cands: CandidateList | None = None
        self.store: LabelStore | None = None
        self.hidden: set[str] = set()  # unlabeled moments whose clip was deleted (REQ-21)
        self.jobs: queue.Queue = queue.Queue()
        self.events: queue.Queue = queue.Queue()
        self.pending: Counter[tuple[str, str]] = Counter()  # queued jobs per moment
        self.errors: dict[tuple[str, str], str] = {}
        self.stop = threading.Event()  # set when the window closes: the worker exits

        self.win = tk.Toplevel(parent)
        self.win.title("auto-clipper - label clips")
        self.win.geometry("900x620")
        self.win.minsize(700, 400)
        frm = ttk.Frame(self.win, padding=10)
        frm.pack(fill="both", expand=True)

        top = ttk.Frame(frm)
        top.pack(fill="x")
        ttk.Label(top, text="Recording:").pack(side="left")
        self.rec_var = tk.StringVar()
        self.rec_box = ttk.Combobox(top, textvariable=self.rec_var, state="readonly", width=45)
        self.rec_box.pack(side="left", padx=6)
        self.rec_box.bind("<<ComboboxSelected>>", lambda _e: self.load(self.rec_var.get()))
        ttk.Button(top, text="Refresh", command=self.refresh_recordings).pack(side="left")
        self.only_unlabeled = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Only unlabeled", variable=self.only_unlabeled,
                        command=self.fill).pack(side="left", padx=12)
        self.auto_next = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Go to next after labeling", variable=self.auto_next).pack(side="left")

        cols = ("which", "file", "peak", "score", "label")
        table = ttk.Frame(frm)
        table.pack(fill="both", expand=True, pady=8)
        self.tree = ttk.Treeview(table, columns=cols, show="headings", selectmode="browse")
        for col, text, width, anchor in [("which", "Clip", 90, "w"), ("file", "File", 260, "w"),
                                         ("peak", "Peak", 90, "center"), ("score", "Score", 70, "e"),
                                         ("label", "Label", 90, "center")]:
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor=anchor, stretch=(col == "file"))
        sb = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", lambda _e: self.open_clip())

        btns = ttk.Frame(frm)
        btns.pack(fill="x")
        ttk.Button(btns, text="Open clip (Enter)", command=self.open_clip).pack(side="left")
        for text, label in (("Clip (1)", "clip"), ("Include (2)", "include"), ("No (3)", "no")):
            ttk.Button(btns, text=text, command=lambda lb=label: self.set_label(lb)).pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="Clear (0)", command=self.clear_label).pack(side="left", padx=(8, 0))
        self.recut_btn = ttk.Button(btns, text="Re-cut Clip labels...", command=self.ask_recut)
        self.recut_btn.pack(side="right")

        self.status = ttk.Label(frm, text="", anchor="w")
        self.status.pack(fill="x", pady=(8, 0))
        ttk.Label(frm, foreground="#666666", anchor="w", text=(
            "Clip = clip-worthy.  Include = not a clip, but you want moments like it in the results.  "
            "No = don't want it.  Keys: 1 / 2 / 3, 0 clears, Enter opens, Up/Down move.")).pack(fill="x")

        for key, label in KEYS.items():
            self.win.bind(key, lambda _e, lb=label: self.set_label(lb))
        self.win.bind("0", lambda _e: self.clear_label())
        self.win.bind("<Return>", lambda _e: self.open_clip())

        self.win.bind("<Destroy>", lambda e: self.stop.set() if e.widget is self.win else None)
        threading.Thread(target=self.worker, daemon=True).start()
        self.win.after(200, self.poll)
        self.refresh_recordings()

    # -- data ------------------------------------------------------------------
    def refresh_recordings(self) -> None:
        names = list_recordings(self.labels_dir)
        self.rec_box["values"] = names
        if not names:
            self.status.config(text="No recordings to label yet. Make clips (not a dry run) first; "
                                    "each run saves the list of clips to label.")
            return
        if self.rec_var.get() not in names:
            self.rec_var.set(names[0])
            self.load(names[0])
        else:
            self.fill()  # re-check for clips deleted since loading (REQ-21)

    def load(self, stem: str) -> None:
        from tkinter import messagebox

        try:
            self.cands = load_candidates(self.labels_dir, stem, self.extensions)
            self.store = LabelStore(self.labels_dir, self.cands)
        except LabelError as e:
            messagebox.showerror("auto-clipper", str(e), parent=self.win)
            return
        self.fill()
        for cand in pending_embeddings(self.store):
            self.queue_embedding(cand)
        self.update_status()

    def fill(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self.hidden = set()
        if not self.cands or not self.store:
            return
        try:
            self.hidden = deleted_unlabeled(self.get_review_dir(), self.cands, self.store)
        except (UnsafePathError, ValueError, OSError):  # folder not allowed (REQ-14) or unreadable: hide nothing
            pass
        for c in self.cands.clips:
            label = self.store.get(c.key)
            if (self.only_unlabeled.get() and label) or c.key in self.hidden:
                continue
            self.tree.insert("", "end", iid=c.key, values=(
                row_text(c), c.filename, format_timestamp(c.peak_time).replace("-", ":"),
                f"{c.score:.3f}", SHOWN[label]))
        rows = self.tree.get_children()
        if rows:
            self.select(rows[0])
        self.update_status()

    def select(self, iid: str) -> None:
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        self.tree.see(iid)
        self.tree.focus_set()

    def current(self) -> Candidate | None:
        sel = self.tree.selection()
        if not sel or not self.cands:
            return None
        return self.cands.by_key().get(sel[0])

    # -- actions ---------------------------------------------------------------
    def open_clip(self) -> None:
        from tkinter import messagebox

        cand = self.current()
        if not cand or not self.cands:
            return
        try:  # only ever open files inside this recording's clip folder
            review_dir = self.get_review_dir()
            clip_dir = review_dir / self.cands.stem
            path = require_within(clip_path(review_dir, self.cands.stem, cand), clip_dir)
        except (UnsafePathError, ValueError) as e:  # ValueError: review folder not allowed
            messagebox.showerror("auto-clipper", str(e), parent=self.win)
            return
        if not path.is_file():
            messagebox.showinfo("auto-clipper", f"Clip not found (moved or renamed?):\n{path}\n\n"
                                "You can still label it from its time and score.", parent=self.win)
            return
        os.startfile(str(path))  # opens in your default player; read-only

    def set_label(self, label: str) -> None:
        cand = self.current()
        if not cand or not self.store:
            return
        try:
            self.store.set(cand, label)
        except Exception as e:  # never lose a label silently
            self.save_failed(e)
            return
        if not has_current_embedding(self.labels_dir, self.store.cands.stem, cand.key):
            self.queue_embedding(cand)
        self.after_change(cand)

    def clear_label(self) -> None:
        cand = self.current()
        if not cand or not self.store:
            return
        try:
            clear_label(self.store, cand.key)  # also deletes that moment's embedding
        except Exception as e:
            self.save_failed(e)
            return
        self.after_change(cand)

    def save_failed(self, e: Exception) -> None:
        from tkinter import messagebox

        log.debug("saving labels failed", exc_info=True)
        if self.cands:  # reload what's actually on disk, so the table shows the truth
            self.load(self.cands.stem)
        messagebox.showerror("auto-clipper", f"The label was NOT saved:\n{type(e).__name__}: {e}\n\n"
                             "Please try again.", parent=self.win)

    def after_change(self, cand: Candidate) -> None:
        nxt = self.tree.next(cand.key)
        if self.only_unlabeled.get() and self.store and self.store.get(cand.key):
            self.tree.delete(cand.key)
        elif self.tree.exists(cand.key):
            self.tree.set(cand.key, "label", SHOWN[self.store.get(cand.key) if self.store else None])
        if self.auto_next.get() and nxt:
            self.select(nxt)
        elif self.tree.exists(cand.key):
            self.select(cand.key)
        self.update_status()

    # -- re-cut Clip labels ----------------------------------------------------
    def ask_recut(self) -> None:
        """Dialog for the new pre/post seconds, then re-cut this recording's Clip labels."""
        from tkinter import messagebox, ttk

        if not self.cands or not self.store:
            return
        if self.recut_lock.locked():
            messagebox.showinfo("auto-clipper", "A re-cut is still running. Try again when it has finished.",
                                parent=self.win)
            return
        try:
            review_dir = self.get_review_dir()
        except ValueError as e:  # review folder not allowed (REQ-14)
            messagebox.showerror("auto-clipper", str(e), parent=self.win)
            return
        n = sum(1 for c in self.cands.clips if self.store.get(c.key) == RECUT_LABEL)
        if not n:
            messagebox.showinfo("auto-clipper", "No moments labeled Clip in this recording yet.",
                                parent=self.win)
            return
        dlg = self.tk.Toplevel(self.win)
        dlg.title("Re-cut Clip labels")
        dlg.transient(self.win)
        dlg.resizable(False, False)
        frm = ttk.Frame(dlg, padding=12)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, justify="left", text=(
            f"Cut {n} moment(s) labeled Clip again, from the recording, into\n"
            f"{review_dir / self.cands.stem / 'recut'}\n"
            "Your existing clips are kept; files already in recut are skipped.")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        pre_var = self.tk.StringVar(value=f"{self.recut_defaults[0]:g}")
        post_var = self.tk.StringVar(value=f"{self.recut_defaults[1]:g}")
        for row, (text, var) in enumerate((("Seconds before peak:", pre_var),
                                           ("Seconds after peak:", post_var)), start=1):
            ttk.Label(frm, text=text).grid(row=row, column=0, sticky="w")
            ttk.Entry(frm, textvariable=var, width=8).grid(row=row, column=1, sticky="w", pady=2)

        def ok() -> None:
            try:
                pre, post = float(pre_var.get().strip()), float(post_var.get().strip())
                plan = plan_recut(self.cands, {c.key: self.store.get(c.key) for c in self.cands.clips},
                                  pre, post)
            except ValueError:
                messagebox.showerror("auto-clipper", "Seconds must be numbers.", parent=dlg)
                return
            except RecutError as e:  # negative / zero / non-finite durations
                messagebox.showerror("auto-clipper", str(e), parent=dlg)
                return
            dlg.destroy()
            self.start_recut(plan)

        bar = ttk.Frame(frm)
        bar.grid(row=3, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(bar, text="Re-cut", command=ok).pack(side="left")
        ttk.Button(bar, text="Cancel", command=dlg.destroy).pack(side="left", padx=(6, 0))
        dlg.bind("<Return>", lambda _e: ok())
        dlg.bind("<Escape>", lambda _e: dlg.destroy())
        dlg.grab_set()

    def start_recut(self, plan: list) -> None:
        if not self.cands:
            return
        from tkinter import messagebox

        if not self.recut_lock.acquire(blocking=False):  # released by the worker when done
            messagebox.showinfo("auto-clipper", "A re-cut is still running. Try again when it has finished.",
                                parent=self.win)
            return
        cands = self.cands

        def work(review_dir: Path) -> None:
            try:
                self.recut_events.put(("done", run_recut(cands, plan, review_dir, self.disk_margin_gb)))
            except Exception as e:  # recording missing/changed, no disk space, unsafe path
                log.debug("re-cut failed", exc_info=True)
                self.recut_events.put(("error", f"{type(e).__name__}: {e}"))
            finally:
                self.recut_lock.release()

        try:  # if the worker never starts, release the lock here so Re-cut isn't stuck "running"
            review_dir = self.get_review_dir()
            self.recut_btn.state(["disabled"])
            self.status.config(text=f"Re-cutting {len(plan)} clip(s)...")
            threading.Thread(target=work, args=(review_dir,), daemon=True).start()
        except Exception as e:
            log.debug("re-cut could not start", exc_info=True)
            self.recut_lock.release()
            self.recut_finished("error", f"{type(e).__name__}: {e}")

    def recut_finished(self, kind: str, payload: RecutResult | str) -> None:
        from tkinter import messagebox

        if self.recut_btn.winfo_exists():
            self.recut_btn.state(["!disabled"])
        self.update_status()
        if kind == "error":
            messagebox.showerror("auto-clipper", f"Nothing was re-cut:\n{payload}", parent=self.win)
            return
        r = payload
        text = (f"Written: {len(r.written)}   Skipped (already in recut): {len(r.skipped)}   "
                f"Errors: {len(r.errors)}\n\nFolder: {r.out_dir}")
        if r.errors:
            text += "\n\n" + "\n".join(r.errors[:10])
        (messagebox.showwarning if r.errors else messagebox.showinfo)("auto-clipper", text, parent=self.win)

    # -- background embeddings -------------------------------------------------
    def queue_embedding(self, cand: Candidate) -> None:
        if not self.cands:
            return
        # Always queue, even if a job for this moment is already waiting: the worker re-checks
        # (needs_embedding), so duplicates are skipped, and a moment re-labeled right after
        # being cleared can't be left without its embedding.
        job = (self.cands.stem, cand.key)
        self.pending[job] += 1
        self.errors.pop(job, None)
        self.jobs.put((self.cands, cand))

    def worker(self) -> None:
        from autoclip.score import load_yamnet

        yamnet = None
        while not self.stop.is_set():
            try:
                cands, cand = self.jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            if self.stop.is_set():  # window closed: drop remaining work
                return
            job = (cands.stem, cand.key)
            try:
                if needs_embedding(self.labels_dir, cands, cand.key):
                    if yamnet is None:
                        yamnet = load_yamnet()
                    save_embedding_if_labeled(self.labels_dir, cands, cand.key, embed_moment(yamnet, cands, cand, self.mix_track))
                self.events.put(("done", job, ""))
            except Exception as e:  # report and keep going with the next moment
                log.debug("embedding failed", exc_info=True)
                self.events.put(("error", job, f"{type(e).__name__}: {e}"))

    def poll(self) -> None:
        if not self.win.winfo_exists():  # window closed: stop polling
            return
        try:
            while True:
                kind, job, msg = self.events.get_nowait()
                self.pending[job] -= 1
                if self.pending[job] <= 0:
                    del self.pending[job]
                if kind == "error":
                    self.errors[job] = msg
                else:  # a later attempt succeeded: drop the old error
                    self.errors.pop(job, None)
                self.update_status()
        except queue.Empty:
            pass
        try:
            while True:
                self.recut_finished(*self.recut_events.get_nowait())
        except queue.Empty:
            pass
        if self.win.winfo_exists():
            self.win.after(200, self.poll)

    def update_status(self) -> None:
        if not self.cands or not self.store:
            return
        c = self.store.counts()
        labeled = sum(c.values())
        stem = self.cands.stem
        embedded = sum(has_current_embedding(self.labels_dir, stem, k) for k in self.store.current_keys())
        waiting = sum(1 for s, _ in self.pending if s == stem)
        errs = [m for (s, _), m in self.errors.items() if s == stem]
        text = (f"{labeled}/{len(self.cands.clips)} labeled  (Clip {c['clip']}, Include {c['include']}, "
                f"No {c['no']})   |   embeddings saved {embedded}/{labeled}")
        if waiting:
            text += f", {waiting} computing..."
        if self.hidden:
            text += f"   |   {len(self.hidden)} hidden: clip deleted"
        if errs:
            text += f"   |   {len(errs)} failed: {errs[-1]}"
        self.status.config(text=text)
