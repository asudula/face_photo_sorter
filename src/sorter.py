"""Photo discovery, baby classification, routing rules, and safe file copying."""

from __future__ import annotations

import csv
import hashlib
import shutil
import threading
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable

from .config import SortSettings
from .face_engine import (
    DetectedFace,
    EnrolledPerson,
    FaceEngine,
    enroll_people,
    match_faces_to_people,
)
from .metadata import extract_photo_date, is_baby_by_date, iter_image_files, load_image_bgr


@dataclass
class PersonDecision:
    """Decision for a single family member detected in a photo."""

    name: str
    is_baby: bool
    similarity: float
    estimated_age: float
    baby_reason: str  # "exif-date", "ai-age", "smart-baby-fallback", or "not-baby"


@dataclass
class PhotoSortResult:
    """Sorting outcome for a single photo."""

    source_path: Path
    photo_date: date | None
    faces_detected: int
    decisions: list[PersonDecision]
    destination_subdirs: list[Path]
    copied_paths: list[Path] = field(default_factory=list)
    skipped_existing: int = 0
    error: str = ""


@dataclass
class SortSummary:
    """Aggregate statistics for a full sorting run."""

    total_photos: int = 0
    processed: int = 0
    copied_files: int = 0
    skipped_existing: int = 0
    errors: int = 0
    cancelled: bool = False
    warnings: list[str] = field(default_factory=list)
    folder_counts: dict[str, int] = field(default_factory=dict)
    output_dir: Path | None = None
    report_path: Path | None = None


ProgressCallback = Callable[[int, int, str, str], None]


def sanitize_folder_name(name: str) -> str:
    """Sanitize a person or group name for use as a Windows folder name."""
    invalid = '<>:"/\\|?*'
    cleaned = "".join("_" if ch in invalid else ch for ch in name.strip())
    return cleaned.rstrip(". ") or "Unnamed"


def discover_photos(source_dir: Path, output_dir: Path, recursive: bool = True) -> list[Path]:
    """Find all supported image files in source_dir, excluding anything inside output_dir."""
    return iter_image_files(source_dir, recursive=recursive, exclude_dir=output_dir)


def _decide_baby_for_match(
    person: EnrolledPerson,
    face: DetectedFace,
    photo_date: date | None,
    settings: SortSettings,
) -> tuple[bool, str]:
    date_flag = is_baby_by_date(
        person.config.birth_date, photo_date, settings.baby_max_age_years
    )
    if date_flag is True:
        return True, "exif-date"
    if date_flag is False:
        return False, "exif-date"
    if face.estimated_age <= settings.ai_baby_age_threshold:
        return True, "ai-age"
    return False, "ai-age"


def _apply_smart_baby_fallback(
    decisions: list[PersonDecision],
    unmatched_faces: list[DetectedFace],
    enrolled: list[EnrolledPerson],
    photo_date: date | None,
    settings: SortSettings,
) -> list[PersonDecision]:
    """If an infant face didn't match adult reference photos, check if exactly one
    unmatched family member was a baby on photo_date and assign to their Baby folder."""
    if not settings.smart_baby_fallback or photo_date is None or not unmatched_faces:
        return decisions

    young_age_limit = max(5.0, settings.ai_baby_age_threshold + 1.5)
    young_unmatched = [f for f in unmatched_faces if f.estimated_age <= young_age_limit]
    if not young_unmatched:
        return decisions

    matched_names = {d.name for d in decisions}
    baby_candidates = [
        p
        for p in enrolled
        if p.config.name.strip() not in matched_names
        and is_baby_by_date(p.config.birth_date, photo_date, settings.baby_max_age_years) is True
    ]
    if len(baby_candidates) != 1:
        return decisions

    only_baby = baby_candidates[0]
    best_baby_face = min(young_unmatched, key=lambda f: f.estimated_age)
    return [
        *decisions,
        PersonDecision(
            name=only_baby.config.name.strip(),
            is_baby=True,
            similarity=0.0,
            estimated_age=best_baby_face.estimated_age,
            baby_reason="smart-baby-fallback",
        ),
    ]


def plan_destination_subdirs(
    decisions: list[PersonDecision],
    total_faces: int,
    total_enrolled: int,
    settings: SortSettings,
) -> list[Path]:
    """Determine relative destination subfolders according to family sorting rules.

    Rules:
      - All 4 people present -> Group (All 4) folder only
      - 2 or 3 people present -> duplicated into each matching person's folder
        (or <Person>/Baby if that person is a baby in the photo)
      - 1 person present -> that person's folder (or <Person>/Baby)
      - 0 matched people -> Other People (if faces found) or No Faces
    """
    unique: list[PersonDecision] = []
    seen_names: set[str] = set()
    for d in decisions:
        if d.name not in seen_names:
            seen_names.add(d.name)
            unique.append(d)

    if total_enrolled >= 4 and len(unique) == total_enrolled:
        return [Path(sanitize_folder_name(settings.group_all_folder_name))]

    if unique:
        subdirs: list[Path] = []
        for d in unique:
            person_dir = Path(sanitize_folder_name(d.name))
            if d.is_baby:
                subdirs.append(person_dir / sanitize_folder_name(settings.baby_folder_name))
            else:
                subdirs.append(person_dir)
        return subdirs

    if total_faces > 0:
        return [Path(sanitize_folder_name(settings.unknown_folder_name))]
    return [Path(sanitize_folder_name(settings.no_faces_folder_name))]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _files_identical(a: Path, b: Path) -> bool:
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        return _file_sha256(a) == _file_sha256(b)
    except OSError:
        return False


def copy_without_overwrite(src: Path, dest_dir: Path) -> tuple[Path, bool]:
    """Copy src into dest_dir safely without overwriting distinct files.

    Returns (destination_path, was_copied). If an identical file already exists at the
    destination, skips copying and returns (existing_path, False).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    candidate = dest_dir / src.name
    if not candidate.exists():
        shutil.copy2(src, candidate)
        return candidate, True
    if _files_identical(src, candidate):
        return candidate, False

    stem = src.stem
    suffix = src.suffix
    counter = 1
    while True:
        numbered = dest_dir / f"{stem}_{counter}{suffix}"
        if not numbered.exists():
            shutil.copy2(src, numbered)
            return numbered, True
        if _files_identical(src, numbered):
            return numbered, False
        counter += 1


def resolve_output_dir(
    base_output_dir: Path,
    source_dir: Path,
    create_new_folder: bool,
    now: datetime | None = None,
) -> Path:
    """Resolve the destination root folder, optionally creating a fresh timestamped folder."""
    if not create_new_folder:
        return base_output_dir

    stamp = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
    src_label = sanitize_folder_name(source_dir.name) if source_dir.name else "Photos"
    folder_name = f"Sorted_{src_label}_{stamp}"
    candidate = base_output_dir / folder_name
    counter = 1
    while candidate.exists():
        candidate = base_output_dir / f"{folder_name}_{counter}"
        counter += 1
    return candidate


def sort_photos(
    settings: SortSettings,
    engine: FaceEngine,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> SortSummary:
    """Run the full local photo sorting pipeline."""
    source_dir = Path(settings.source_dir)
    if not source_dir.is_dir():
        raise ValueError(f"Source folder does not exist: {source_dir}")
    if not settings.output_dir.strip():
        raise ValueError("Please choose an output location.")

    base_output_dir = Path(settings.output_dir)
    output_dir = resolve_output_dir(
        base_output_dir, source_dir, settings.create_new_folder
    )

    enrolled, warnings = enroll_people(engine, settings.people)
    if progress_cb:
        progress_cb(0, 0, "", "Scanning folders for photos...")
    photos = discover_photos(source_dir, output_dir, recursive=settings.recursive)

    summary = SortSummary(total_photos=len(photos), warnings=warnings, output_dir=output_dir)
    results: list[PhotoSortResult] = []

    if progress_cb:
        progress_cb(0, len(photos), "", f"Found {len(photos)} photos. Starting...")

    for idx, photo_path in enumerate(photos, start=1):
        if cancel_event and cancel_event.is_set():
            summary.cancelled = True
            break

        if progress_cb:
            progress_cb(idx - 1, len(photos), photo_path.name, f"Analyzing {photo_path.name}...")

        try:
            image_bgr = load_image_bgr(photo_path)
            photo_date = extract_photo_date(photo_path)
            faces = engine.detect_faces(image_bgr)
            matches, unmatched = match_faces_to_people(
                faces, enrolled, settings.similarity_threshold
            )

            decisions: list[PersonDecision] = []
            for m in matches:
                is_baby, reason = _decide_baby_for_match(m.person, m.face, photo_date, settings)
                decisions.append(
                    PersonDecision(
                        name=m.person.config.name.strip(),
                        is_baby=is_baby,
                        similarity=m.similarity,
                        estimated_age=m.face.estimated_age,
                        baby_reason=reason,
                    )
                )

            decisions = _apply_smart_baby_fallback(
                decisions, unmatched, enrolled, photo_date, settings
            )
            subdirs = plan_destination_subdirs(
                decisions, len(faces), len(enrolled), settings
            )

            result = PhotoSortResult(
                source_path=photo_path,
                photo_date=photo_date,
                faces_detected=len(faces),
                decisions=decisions,
                destination_subdirs=subdirs,
            )

            for rel_dir in subdirs:
                key = str(rel_dir).replace("\\", "/")
                summary.folder_counts[key] = summary.folder_counts.get(key, 0) + 1
                if not settings.dry_run:
                    dest_path, copied = copy_without_overwrite(photo_path, output_dir / rel_dir)
                    if copied:
                        result.copied_paths.append(dest_path)
                        summary.copied_files += 1
                    else:
                        result.skipped_existing += 1
                        summary.skipped_existing += 1

            summary.processed += 1
            results.append(result)
        except Exception as exc:
            summary.errors += 1
            summary.warnings.append(f"Error processing {photo_path.name}: {exc}")
            results.append(
                PhotoSortResult(
                    source_path=photo_path,
                    photo_date=None,
                    faces_detected=0,
                    decisions=[],
                    destination_subdirs=[],
                    error=str(exc),
                )
            )

    if progress_cb:
        status = "Cancelled." if summary.cancelled else "Done!"
        progress_cb(summary.processed, len(photos), "", status)

    if not settings.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "sort_report.csv"
        _write_report_csv(report_path, results)
        summary.report_path = report_path

    return summary


def _write_report_csv(report_path: Path, results: list[PhotoSortResult]) -> None:
    with report_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "source_file",
                "photo_date",
                "faces_detected",
                "matched_people",
                "baby_people",
                "destination_folders",
                "status",
            ]
        )
        for r in results:
            matched = "; ".join(
                f"{d.name} ({d.similarity:.2f})" if d.similarity > 0 else f"{d.name} ({d.baby_reason})"
                for d in r.decisions
            )
            babies = "; ".join(f"{d.name} [{d.baby_reason}]" for d in r.decisions if d.is_baby)
            dests = "; ".join(str(p).replace("\\", "/") for p in r.destination_subdirs)
            if r.error:
                status = f"error: {r.error}"
            elif r.copied_paths:
                status = f"copied ({len(r.copied_paths)})"
            elif r.skipped_existing:
                status = "already_sorted"
            else:
                status = "dry_run"
            writer.writerow(
                [
                    str(r.source_path),
                    r.photo_date.isoformat() if r.photo_date else "",
                    r.faces_detected,
                    matched,
                    babies,
                    dests,
                    status,
                ]
            )
