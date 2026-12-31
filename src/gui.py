"""Tkinter desktop GUI for the offline Family Photo Sorter."""

from __future__ import annotations

import os
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .config import (
    PersonConfig,
    SortSettings,
    default_four_people,
    load_config,
    save_config,
)
from .face_engine import FaceEngine
from .sorter import SortSummary, sort_photos


class PersonRowWidget:
    """UI row representing one of the four family members."""

    def __init__(self, parent: ttk.Frame, row_idx: int, initial: PersonConfig) -> None:
        self.name_var = tk.StringVar(value=initial.name)
        self.birth_var = tk.StringVar(value=initial.birth_date)
        self.ref_paths: list[str] = list(initial.reference_paths)
        self.ref_count_var = tk.StringVar()

        ttk.Label(parent, text=f"#{row_idx + 1}", width=3).grid(
            row=row_idx + 1, column=0, padx=(4, 2), pady=4, sticky="w"
        )
        ttk.Entry(parent, textvariable=self.name_var, width=20).grid(
            row=row_idx + 1, column=1, padx=4, pady=4, sticky="ew"
        )
        ttk.Entry(parent, textvariable=self.birth_var, width=14).grid(
            row=row_idx + 1, column=2, padx=4, pady=4, sticky="ew"
        )
        ttk.Label(parent, textvariable=self.ref_count_var, width=22).grid(
            row=row_idx + 1, column=3, padx=4, pady=4, sticky="w"
        )

        btn_frame = ttk.Frame(parent)
        btn_frame.grid(row=row_idx + 1, column=4, padx=4, pady=4, sticky="e")
        ttk.Button(btn_frame, text="Add Photos...", command=self._add_files).pack(
            side="left", padx=2
        )
        ttk.Button(btn_frame, text="Add Folder...", command=self._add_folder).pack(
            side="left", padx=2
        )
        ttk.Button(btn_frame, text="Clear", command=self._clear).pack(side="left", padx=2)
        self._refresh_label()

    def _add_files(self) -> None:
        files = filedialog.askopenfilenames(
            title=f"Select Reference Photos for {self.name_var.get() or 'Person'}",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff *.heic *.heif"),
                ("All files", "*.*"),
            ],
        )
        if files:
            existing = set(self.ref_paths)
            for f in files:
                if f not in existing:
                    self.ref_paths.append(f)
                    existing.add(f)
            self._refresh_label()

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory(
            title=f"Select Reference Folder for {self.name_var.get() or 'Person'}"
        )
        if folder and folder not in self.ref_paths:
            self.ref_paths.append(folder)
            self._refresh_label()

    def _clear(self) -> None:
        self.ref_paths.clear()
        self._refresh_label()

    def _refresh_label(self) -> None:
        if not self.ref_paths:
            self.ref_count_var.set("No references selected")
            return
        files = sum(1 for p in self.ref_paths if Path(p).is_file())
        dirs = sum(1 for p in self.ref_paths if Path(p).is_dir())
        parts: list[str] = []
        if files:
            parts.append(f"{files} photo(s)")
        if dirs:
            parts.append(f"{dirs} folder(s)")
        self.ref_count_var.set(", ".join(parts) if parts else f"{len(self.ref_paths)} item(s)")

    def load_person(self, person: PersonConfig) -> None:
        self.name_var.set(person.name)
        self.birth_var.set(person.birth_date)
        self.ref_paths = list(person.reference_paths)
        self._refresh_label()

    def to_config(self) -> PersonConfig:
        return PersonConfig(
            name=self.name_var.get().strip(),
            reference_paths=list(self.ref_paths),
            birth_date=self.birth_var.get().strip(),
        )


class PhotoSorterApp:
    """Main Tkinter desktop application."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.models_dir = project_root / "models"
        self.default_config_path = project_root / "last_config.json"

        self.root = tk.Tk()
        self.root.title("Family Photo Sorter (100% Offline)")
        self.root.geometry("860x720")
        self.root.minsize(780, 660)

        self._engine: FaceEngine | None = None
        self._worker: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._last_output_dir: Path | None = None

        default_src = str(
            next(
                (
                    p
                    for p in (
                        Path.home() / "Pictures",
                        Path.home() / "OneDrive" / "Pictures",
                        Path.home() / "Desktop",
                    )
                    if p.is_dir()
                ),
                Path.home(),
            )
        )

        default_out = str(Path.home() / "Local Sorted Photos")

        self.source_var = tk.StringVar(value=default_src)
        self.output_var = tk.StringVar(value=default_out)
        self.create_new_folder_var = tk.BooleanVar(value=True)
        self.recursive_var = tk.BooleanVar(value=True)
        self.dry_run_var = tk.BooleanVar(value=False)
        self.baby_age_var = tk.DoubleVar(value=3.0)
        self.similarity_var = tk.DoubleVar(value=0.35)
        self.smart_baby_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready. Add reference photos for all 4 people to begin.")
        self.progress_var = tk.DoubleVar(value=0.0)

        self.person_rows: list[PersonRowWidget] = []
        self._build_ui()
        self._try_load_last_config()

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=12)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)

        # 1. Folders
        folders_frame = ttk.LabelFrame(container, text="1. Photo Folders", padding=10)
        folders_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        folders_frame.columnconfigure(1, weight=1)

        ttk.Label(folders_frame, text="Source Photos:").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(folders_frame, textvariable=self.source_var).grid(
            row=0, column=1, sticky="ew", padx=4, pady=3
        )
        ttk.Button(folders_frame, text="Browse...", command=self._browse_source).grid(
            row=0, column=2, padx=4, pady=3
        )

        ttk.Label(folders_frame, text="Save Into Location:").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(folders_frame, textvariable=self.output_var).grid(
            row=1, column=1, sticky="ew", padx=4, pady=3
        )
        ttk.Button(folders_frame, text="Browse...", command=self._browse_output).grid(
            row=1, column=2, padx=4, pady=3
        )

        opts_row = ttk.Frame(folders_frame)
        opts_row.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            opts_row,
            text="Create a new folder automatically",
            variable=self.create_new_folder_var,
        ).pack(side="left", padx=(4, 16))
        ttk.Checkbutton(opts_row, text="Include subfolders", variable=self.recursive_var).pack(
            side="left", padx=(0, 16)
        )
        ttk.Checkbutton(
            opts_row,
            text="Preview only (Dry Run - don't copy files yet)",
            variable=self.dry_run_var,
        ).pack(side="left")

        # 2. The 4 People
        people_frame = ttk.LabelFrame(
            container,
            text="2. Family Members (IMPORTANT: Add 2-5 SOLO photos with only 1 face per person)",
            padding=10,
        )
        people_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        people_frame.columnconfigure(1, weight=1)

        headers = ["#", "Name", "Birth Year / Date", "Reference Photos", ""]
        for col, title in enumerate(headers):
            ttk.Label(people_frame, text=title, font=("Segoe UI", 9, "bold")).grid(
                row=0, column=col, padx=4, pady=(0, 4), sticky="w"
            )

        for idx, person in enumerate(default_four_people()):
            self.person_rows.append(PersonRowWidget(people_frame, idx, person))

        # 3. Baby & Face Matching Settings
        rules_frame = ttk.LabelFrame(container, text="3. Baby & Matching Rules", padding=10)
        rules_frame.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        rules_frame.columnconfigure(3, weight=1)

        ttk.Label(rules_frame, text="Baby max age (years):").grid(
            row=0, column=0, sticky="w", padx=4, pady=3
        )
        ttk.Spinbox(
            rules_frame,
            from_=1.0,
            to=6.0,
            increment=0.5,
            textvariable=self.baby_age_var,
            width=6,
        ).grid(row=0, column=1, sticky="w", padx=(4, 16), pady=3)

        self.sim_label_var = tk.StringVar(value="Match threshold: 0.35 (Balanced)")
        ttk.Label(rules_frame, textvariable=self.sim_label_var).grid(
            row=0, column=2, sticky="w", padx=4, pady=3
        )
        sim_scale = ttk.Scale(
            rules_frame,
            from_=0.22,
            to=0.52,
            variable=self.similarity_var,
            command=self._on_sim_change,
        )
        sim_scale.grid(row=0, column=3, sticky="ew", padx=4, pady=3)

        ttk.Checkbutton(
            rules_frame,
            text="Smart baby fallback (use photo date + birth year for unrecognized infant faces)",
            variable=self.smart_baby_var,
        ).grid(row=1, column=0, columnspan=4, sticky="w", padx=4, pady=(4, 0))

        # 4. Controls
        action_frame = ttk.Frame(container)
        action_frame.grid(row=3, column=0, sticky="ew", pady=(0, 8))

        self.start_btn = ttk.Button(action_frame, text="Start Sorting", command=self._start_sorting)
        self.start_btn.pack(side="left", padx=(0, 6))

        self.stop_btn = ttk.Button(
            action_frame, text="Stop", command=self._stop_sorting, state="disabled"
        )
        self.stop_btn.pack(side="left", padx=(0, 12))

        ttk.Button(action_frame, text="Open Output Folder", command=self._open_output).pack(
            side="left", padx=(0, 12)
        )
        ttk.Button(action_frame, text="Save Setup", command=self._save_as).pack(side="right", padx=2)
        ttk.Button(action_frame, text="Load Setup", command=self._load_from).pack(side="right", padx=2)

        # 5. Progress & Log
        log_frame = ttk.LabelFrame(container, text="Progress & Summary", padding=10)
        log_frame.grid(row=4, column=0, sticky="nsew")
        container.rowconfigure(4, weight=1)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(2, weight=1)

        ttk.Progressbar(log_frame, variable=self.progress_var, maximum=100.0).grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4)
        )
        ttk.Label(log_frame, textvariable=self.status_var).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(0, 6)
        )

        self.log_text = tk.Text(log_frame, height=11, wrap="word", state="disabled")
        self.log_text.grid(row=2, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scroll.grid(row=2, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scroll.set)

    def _on_sim_change(self, _value: str) -> None:
        val = round(self.similarity_var.get(), 2)
        if val >= 0.42:
            tag = "Strict"
        elif val <= 0.29:
            tag = "Lenient"
        else:
            tag = "Balanced"
        self.sim_label_var.set(f"Match threshold: {val:.2f} ({tag})")

    def _browse_source(self) -> None:
        folder = filedialog.askdirectory(title="Select Source Photos Folder")
        if folder:
            self.source_var.set(folder)

    def _browse_output(self) -> None:
        folder = filedialog.askdirectory(title="Select Sorted Output Folder")
        if folder:
            self.output_var.set(folder)

    def _open_output(self) -> None:
        out = (
            self._last_output_dir
            if self._last_output_dir is not None and self._last_output_dir.exists()
            else Path(self.output_var.get().strip())
        )
        if not out.exists():
            messagebox.showinfo("Not Found", f"Output folder does not exist yet:\n{out}")
            return
        os.startfile(str(out))

    def _collect_settings(self) -> SortSettings:
        return SortSettings(
            source_dir=self.source_var.get().strip(),
            output_dir=self.output_var.get().strip(),
            people=[row.to_config() for row in self.person_rows],
            similarity_threshold=round(float(self.similarity_var.get()), 2),
            baby_max_age_years=float(self.baby_age_var.get()),
            smart_baby_fallback=bool(self.smart_baby_var.get()),
            recursive=bool(self.recursive_var.get()),
            dry_run=bool(self.dry_run_var.get()),
            create_new_folder=bool(self.create_new_folder_var.get()),
        )

    def _apply_settings(self, settings: SortSettings) -> None:
        if settings.source_dir:
            self.source_var.set(settings.source_dir)
        if settings.output_dir:
            self.output_var.set(settings.output_dir)
        self.create_new_folder_var.set(settings.create_new_folder)
        self.recursive_var.set(settings.recursive)
        self.dry_run_var.set(settings.dry_run)
        self.baby_age_var.set(settings.baby_max_age_years)
        self.similarity_var.set(settings.similarity_threshold)
        self._on_sim_change(str(settings.similarity_threshold))
        self.smart_baby_var.set(settings.smart_baby_fallback)

        for idx, row in enumerate(self.person_rows):
            if idx < len(settings.people):
                row.load_person(settings.people[idx])

    def _try_load_last_config(self) -> None:
        if self.default_config_path.is_file():
            try:
                self._apply_settings(load_config(self.default_config_path))
            except Exception:
                pass

    def _save_as(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Sorter Setup",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
        )
        if path:
            save_config(self._collect_settings(), path)
            self._append_log(f"Saved setup to {path}")

    def _load_from(self) -> None:
        path = filedialog.askopenfilename(
            title="Load Sorter Setup",
            filetypes=[("JSON files", "*.json")],
        )
        if path:
            self._apply_settings(load_config(path))
            self._append_log(f"Loaded setup from {path}")

    def _append_log(self, line: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _start_sorting(self) -> None:
        if self._worker and self._worker.is_alive():
            return

        settings = self._collect_settings()
        if not settings.source_dir or not Path(settings.source_dir).is_dir():
            messagebox.showerror("Invalid Source Folder", "Please select an existing source photos folder.")
            return
        if not settings.output_dir:
            messagebox.showerror("Invalid Output Folder", "Please select an output folder.")
            return

        if any(part.lower() == "onedrive" for part in Path(settings.output_dir).resolve().parts):
            local_alt = str(Path.home() / "Local Sorted Photos")
            switch = messagebox.askyesno(
                "OneDrive Folder Selected",
                f"Your output location is inside OneDrive:\n{settings.output_dir}\n\n"
                "If your Microsoft/OneDrive storage is full, saving there will cause sync errors (red X icons).\n\n"
                f"Switch Save Into Location to a 100% local folder instead?\n{local_alt}",
            )
            if switch:
                self.output_var.set(local_alt)
                settings.output_dir = local_alt

        try:
            save_config(settings, self.default_config_path)
        except Exception:
            pass

        self._cancel_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress_var.set(0.0)
        self._clear_log()
        self._append_log("Loading local face recognition models...")

        self._worker = threading.Thread(
            target=self._run_worker, args=(settings,), daemon=True
        )
        self._worker.start()

    def _stop_sorting(self) -> None:
        self._cancel_event.set()
        self.status_var.set("Stopping after current photo...")
        self.stop_btn.configure(state="disabled")

    def _run_worker(self, settings: SortSettings) -> None:
        try:
            if self._engine is None:
                self._engine = FaceEngine(self.models_dir)

            def on_progress(done: int, total: int, _name: str, msg: str) -> None:
                pct = (done / total * 100.0) if total > 0 else 0.0
                self.root.after(0, self._update_progress_ui, pct, msg)

            summary = sort_photos(
                settings=settings,
                engine=self._engine,
                progress_cb=on_progress,
                cancel_event=self._cancel_event,
            )
            self.root.after(0, self._on_finished, summary, settings)
        except Exception as exc:
            self.root.after(0, self._on_error, str(exc))

    def _update_progress_ui(self, pct: float, msg: str) -> None:
        self.progress_var.set(pct)
        self.status_var.set(msg)

    def _on_finished(self, summary: SortSummary, settings: SortSettings) -> None:
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.progress_var.set(100.0 if not summary.cancelled else self.progress_var.get())
        if summary.output_dir is not None:
            self._last_output_dir = summary.output_dir

        mode = "DRY RUN (no files copied)" if settings.dry_run else "Sorting Complete"
        self.status_var.set(
            f"{mode}: processed {summary.processed}/{summary.total_photos} photos."
        )
        self._append_log(f"=== {mode} ===")
        if summary.output_dir is not None:
            self._append_log(f"Created output folder: {summary.output_dir}")
        self._append_log(f"Photos found: {summary.total_photos}")
        self._append_log(f"Photos processed: {summary.processed}")
        if not settings.dry_run:
            self._append_log(f"Files copied: {summary.copied_files}")
            if summary.skipped_existing:
                self._append_log(f"Already sorted (skipped): {summary.skipped_existing}")
        if summary.errors:
            self._append_log(f"Errors: {summary.errors}")
        if summary.folder_counts:
            self._append_log("\nDestination breakdown:")
            for folder, count in sorted(summary.folder_counts.items()):
                self._append_log(f"  {folder}: {count} photo(s)")
        if summary.report_path:
            self._append_log(f"\nReport saved: {summary.report_path}")
        if summary.warnings:
            self._append_log("\nNotes / Warnings:")
            for w in summary.warnings[:50]:
                self._append_log(f"  - {w}")
            if len(summary.warnings) > 50:
                self._append_log(f"  ... and {len(summary.warnings) - 50} more (see sort_report.csv)")

    def _on_error(self, err: str) -> None:
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_var.set("Error occurred.")
        self._append_log(f"ERROR: {err}")
        messagebox.showerror("Sorting Error", err)

    def run(self) -> None:
        self.root.mainloop()


def launch_gui(project_root: Path) -> None:
    """Start the Tkinter desktop app."""
    app = PhotoSorterApp(project_root)
    app.run()
