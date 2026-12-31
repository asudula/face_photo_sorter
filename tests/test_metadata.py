"""Unit tests for EXIF metadata, orientation, and birth-date baby detection."""

from datetime import date
from pathlib import Path

from PIL import ExifTags, Image

from src.metadata import (
    extract_photo_date,
    is_baby_by_date,
    is_supported_image,
    iter_image_files,
    load_image_bgr,
    parse_birth_date,
)


def test_parse_birth_date_formats() -> None:
    assert parse_birth_date("2022") == (date(2022, 7, 1), True)
    assert parse_birth_date("2022-05-14") == (date(2022, 5, 14), False)
    assert parse_birth_date("2022/05/14") == (date(2022, 5, 14), False)
    assert parse_birth_date("") is None
    assert parse_birth_date("not-a-date") is None


def test_is_baby_by_date_exact_and_year_only() -> None:
    assert is_baby_by_date("2022-06-01", date(2022, 6, 15), 3.0) is True
    assert is_baby_by_date("2022-06-01", date(2024, 12, 1), 3.0) is True
    assert is_baby_by_date("2022-06-01", date(2026, 1, 1), 3.0) is False
    # Photo taken before exact birth date is not a baby photo of that person
    assert is_baby_by_date("2022-06-01", date(2021, 5, 1), 3.0) is False
    # Year-only birth date includes January of birth year
    assert is_baby_by_date("2022", date(2022, 1, 15), 3.0) is True
    # Missing date or birth date returns None for AI fallback
    assert is_baby_by_date("2022", None, 3.0) is None
    assert is_baby_by_date("", date(2022, 5, 1), 3.0) is None


def test_extract_photo_date_and_exif_orientation(tmp_path: Path) -> None:
    img_path = tmp_path / "portrait.jpg"
    img = Image.new("RGB", (120, 60), color=(10, 20, 30))
    exif = Image.Exif()
    exif[ExifTags.Base.DateTimeOriginal] = "2023:08:19 14:22:05"
    exif[ExifTags.Base.Orientation] = 6  # Rotate 90 CW -> 60x120 when transposed
    img.save(img_path, exif=exif)

    assert extract_photo_date(img_path) == date(2023, 8, 19)
    bgr = load_image_bgr(img_path)
    assert bgr.shape == (120, 60, 3)


def test_extract_photo_date_ignores_zero_placeholder(tmp_path: Path) -> None:
    img_path = tmp_path / "zero.jpg"
    img = Image.new("RGB", (40, 40), color=(0, 0, 0))
    exif = Image.Exif()
    exif[ExifTags.Base.DateTimeOriginal] = "0000:00:00 00:00:00"
    img.save(img_path, exif=exif)

    assert extract_photo_date(img_path) is None


def test_iter_image_files_skips_appdata_and_handles_oserror(tmp_path: Path, monkeypatch) -> None:
    good = tmp_path / "Pictures" / "family.jpg"
    good.parent.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(good)

    cache_img = tmp_path / "AppData" / "Local" / "cached.jpg"
    cache_img.parent.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(cache_img)

    found = iter_image_files(tmp_path, recursive=True)
    assert found == [good.resolve()]

    # Broken/too-long path raising OSError on is_file should return False, not crash
    orig_is_file = Path.is_file

    def flaky_is_file(self: Path) -> bool:
        if "broken" in self.name:
            raise OSError(3, "The system cannot find the path specified", str(self))
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", flaky_is_file)
    assert is_supported_image(tmp_path / "broken.jpg") is False
