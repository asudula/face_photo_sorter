"""Image loading (with EXIF orientation & HEIC support) and capture-date metadata."""

from __future__ import annotations

import os
import re
from datetime import date, datetime
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
)

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        "appdata",
        "programdata",
        "program files",
        "program files (x86)",
        "windows",
        "$recycle.bin",
        "system volume information",
        "recovery",
        ".venv",
        "venv",
        "node_modules",
        ".git",
        "__pycache__",
        ".gemini",
    }
)

_EXIF_DATE_PATTERN = re.compile(r"(\d{4})[:\-](\d{2})[:\-](\d{2})")
_EXIF_IFD_TAG = getattr(ExifTags.IFD, "Exif", 0x8769)
_TAG_DATETIME_ORIGINAL = getattr(ExifTags.Base, "DateTimeOriginal", 36867)
_TAG_DATETIME_DIGITIZED = getattr(ExifTags.Base, "DateTimeDigitized", 36868)
_TAG_DATETIME = getattr(ExifTags.Base, "DateTime", 306)


def is_supported_image(path: Path) -> bool:
    """Return True if path has a supported image file extension and is accessible."""
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False
    try:
        return path.is_file()
    except OSError:
        return False


def iter_image_files(
    root: Path,
    recursive: bool = True,
    exclude_dir: Path | None = None,
) -> list[Path]:
    """Safely discover supported image files under root.

    Skips Windows system/app-cache directories (such as AppData) and ignores
    inaccessible or overly long paths instead of crashing.
    """
    try:
        root_resolved = root.resolve()
    except OSError:
        root_resolved = root

    exclude_resolved: Path | None = None
    if exclude_dir is not None:
        try:
            exclude_resolved = exclude_dir.resolve()
        except OSError:
            exclude_resolved = exclude_dir

    results: list[Path] = []
    if not recursive:
        try:
            with os.scandir(root_resolved) as entries:
                for entry in entries:
                    try:
                        if Path(entry.name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                            continue
                        if entry.is_file():
                            results.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            return []
        results.sort()
        return results

    for dirpath, dirnames, filenames in os.walk(root_resolved, onerror=lambda _e: None):
        kept_dirs: list[str] = []
        for d in dirnames:
            if d.lower() in SKIP_DIR_NAMES:
                continue
            sub = Path(dirpath) / d
            if exclude_resolved is not None:
                try:
                    sub_resolved = sub.resolve()
                    if sub_resolved == exclude_resolved or exclude_resolved in sub_resolved.parents:
                        continue
                except OSError:
                    continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in filenames:
            if Path(fname).suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            candidate = Path(dirpath) / fname
            try:
                resolved = candidate.resolve()
                if exclude_resolved is not None and (
                    resolved == exclude_resolved or exclude_resolved in resolved.parents
                ):
                    continue
                if resolved.is_file():
                    results.append(resolved)
            except OSError:
                continue

    results.sort()
    return results


def load_image_bgr(path: Path) -> np.ndarray:
    """Load an image file as an EXIF-oriented BGR uint8 NumPy array."""
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    # Convert RGB -> BGR for OpenCV/ONNX compatibility
    return np.ascontiguousarray(arr[:, :, ::-1])


def _parse_exif_date_value(raw: object) -> date | None:
    if not raw:
        return None
    text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)
    match = _EXIF_DATE_PATTERN.search(text.strip())
    if not match:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if year < 1850 or month < 1 or day < 1:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def extract_photo_date(path: Path) -> date | None:
    """Extract the capture date from image EXIF metadata, or None if unavailable."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return None

            candidates: list[object] = []
            try:
                exif_ifd = exif.get_ifd(_EXIF_IFD_TAG)
                if exif_ifd:
                    candidates.append(exif_ifd.get(_TAG_DATETIME_ORIGINAL))
                    candidates.append(exif_ifd.get(_TAG_DATETIME_DIGITIZED))
            except Exception:
                pass

            candidates.append(exif.get(_TAG_DATETIME_ORIGINAL))
            candidates.append(exif.get(_TAG_DATETIME_DIGITIZED))
            candidates.append(exif.get(_TAG_DATETIME))

            for raw in candidates:
                parsed = _parse_exif_date_value(raw)
                if parsed is not None:
                    return parsed
    except Exception:
        return None
    return None


def parse_birth_date(birth_str: str) -> tuple[date, bool] | None:
    """Parse a birth date ('YYYY-MM-DD' or 'YYYY').

    Returns (parsed_date, is_year_only) or None if blank/invalid.
    """
    cleaned = birth_str.strip()
    if not cleaned:
        return None
    if re.fullmatch(r"\d{4}", cleaned):
        year = int(cleaned)
        if 1850 <= year <= 2100:
            return date(year, 7, 1), True
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date(), False
        except ValueError:
            continue
    return None


def is_baby_by_date(
    birth_str: str,
    photo_date: date | None,
    max_age_years: float,
) -> bool | None:
    """Determine baby status from EXIF photo date and birth date.

    Returns:
        True if the person's age on photo_date is within [0, max_age_years].
        False if photo_date & birth_date are known and outside that baby window.
        None if either photo_date or birth_str is unavailable (use AI fallback).
    """
    if photo_date is None:
        return None
    parsed = parse_birth_date(birth_str)
    if parsed is None:
        return None

    birth_date, is_year_only = parsed
    if is_year_only:
        age_years = (photo_date - birth_date).days / 365.25
        # Allow photos anywhere within the birth year even if taken before July 1
        return -0.6 <= age_years <= max_age_years

    age_years = (photo_date - birth_date).days / 365.25
    # Allow tiny clock/timezone skew on newborn hospital photos
    return -0.05 <= age_years <= max_age_years
