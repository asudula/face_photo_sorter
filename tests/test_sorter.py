"""Unit and integration tests for photo sorting rules and safe copying."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image

from src.config import PersonConfig, SortSettings
from src.face_engine import DetectedFace, FaceEngine, enroll_people
from src.sorter import (
    PersonDecision,
    copy_without_overwrite,
    discover_photos,
    plan_destination_subdirs,
    resolve_output_dir,
    sort_photos,
)


def _unit_vec(index: int) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    v[index] = 1.0
    return v


def _save_jpeg(path: Path, color: tuple[int, int, int], exif_date: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color=color)
    if exif_date:
        exif = Image.Exif()
        exif[ExifTags.Base.DateTimeOriginal] = exif_date
        img.save(path, exif=exif)
    else:
        img.save(path)


def test_plan_destination_subdirs_all_cases() -> None:
    settings = SortSettings()

    # 1 adult
    assert plan_destination_subdirs(
        [PersonDecision("Alice", False, 0.7, 30.0, "exif-date")], 1, 4, settings
    ) == [Path("Alice")]

    # 1 baby
    assert plan_destination_subdirs(
        [PersonDecision("Leo", True, 0.7, 2.0, "exif-date")], 1, 4, settings
    ) == [Path("Leo/Baby")]

    # 2 people (duplicated; one is a baby)
    assert plan_destination_subdirs(
        [
            PersonDecision("Alice", False, 0.7, 32.0, "exif-date"),
            PersonDecision("Leo", True, 0.65, 1.5, "exif-date"),
        ],
        2,
        4,
        settings,
    ) == [Path("Alice"), Path("Leo/Baby")]

    # 3 people (duplicated into all 3)
    assert plan_destination_subdirs(
        [
            PersonDecision("Alice", False, 0.7, 32.0, "exif-date"),
            PersonDecision("Bob", False, 0.6, 34.0, "exif-date"),
            PersonDecision("Mia", False, 0.65, 8.0, "exif-date"),
        ],
        3,
        4,
        settings,
    ) == [Path("Alice"), Path("Bob"), Path("Mia")]

    # All 4 people -> Group (All 4)
    assert plan_destination_subdirs(
        [
            PersonDecision("Alice", False, 0.7, 32.0, "exif-date"),
            PersonDecision("Bob", False, 0.6, 34.0, "exif-date"),
            PersonDecision("Mia", False, 0.65, 8.0, "exif-date"),
            PersonDecision("Leo", True, 0.55, 1.0, "exif-date"),
        ],
        4,
        4,
        settings,
    ) == [Path("Group (All 4)")]

    # Unknown faces vs no faces
    assert plan_destination_subdirs([], 2, 4, settings) == [Path("Other People")]
    assert plan_destination_subdirs([], 0, 4, settings) == [Path("No Faces")]


def test_discover_photos_excludes_output_dir(tmp_path: Path) -> None:
    src = tmp_path / "photos"
    out = src / "Sorted"
    p1 = src / "trip" / "a.jpg"
    p_out = out / "Alice" / "a.jpg"
    _save_jpeg(p1, (10, 10, 10))
    _save_jpeg(p_out, (10, 10, 10))

    found = discover_photos(src, out, recursive=True)
    assert found == [p1.resolve()]


def test_copy_without_overwrite_skips_identical_and_renames_different(tmp_path: Path) -> None:
    src1 = tmp_path / "a" / "pic.jpg"
    src2 = tmp_path / "b" / "pic.jpg"
    dest = tmp_path / "out"
    _save_jpeg(src1, (255, 0, 0))
    _save_jpeg(src2, (0, 255, 0))

    copied1, did_copy1 = copy_without_overwrite(src1, dest)
    assert did_copy1 is True
    assert copied1 == dest / "pic.jpg"

    # Identical file should be skipped on re-run
    copied_again, did_copy_again = copy_without_overwrite(src1, dest)
    assert did_copy_again is False
    assert copied_again == dest / "pic.jpg"

    # Different content with same filename gets renamed to pic_1.jpg
    copied2, did_copy2 = copy_without_overwrite(src2, dest)
    assert did_copy2 is True
    assert copied2 == dest / "pic_1.jpg"


class _FakeFaceEngine:
    """Deterministic fake engine keyed by bucketed top-left pixel color R channel."""

    def __init__(self, mapping: dict[int, list[DetectedFace]]) -> None:
        self._mapping = mapping

    def detect_faces(self, image_bgr: np.ndarray, max_det_dim: int = 1280) -> list[DetectedFace]:
        # image_bgr is BGR, so channel 2 is R; bucket to nearest 25 to tolerate JPEG compression
        r_val = int(round(int(image_bgr[0, 0, 2]) / 25.0) * 25)
        return self._mapping.get(r_val, [])


def test_sort_photos_end_to_end_with_fake_engine(tmp_path: Path) -> None:
    refs = tmp_path / "refs"
    src = tmp_path / "src"
    out = tmp_path / "out"

    # Reference photos encoded by bucketed R channel = 25, 50, 75, 100
    _save_jpeg(refs / "alice.jpg", (25, 0, 0))
    _save_jpeg(refs / "bob.jpg", (50, 0, 0))
    _save_jpeg(refs / "mia.jpg", (75, 0, 0))
    _save_jpeg(refs / "leo.jpg", (100, 0, 0))

    # Source photos encoded by bucketed R channel = 125..250
    _save_jpeg(src / "solo_alice.jpg", (125, 0, 0), exif_date="2025:06:01 10:00:00")
    _save_jpeg(src / "duo_alice_leo_baby.jpg", (150, 0, 0), exif_date="2025:06:01 10:00:00")
    _save_jpeg(src / "all_four.jpg", (175, 0, 0), exif_date="2025:06:01 10:00:00")
    _save_jpeg(src / "unrecognized_infant.jpg", (200, 0, 0), exif_date="2024:09:01 10:00:00")
    _save_jpeg(src / "ai_baby_no_exif.jpg", (225, 0, 0), exif_date=None)
    _save_jpeg(src / "landscape.jpg", (250, 0, 0), exif_date="2025:06:01 10:00:00")

    f_alice = DetectedFace((0, 0, 20, 20), 0.99, _unit_vec(0), 33.0)
    f_bob = DetectedFace((0, 0, 20, 20), 0.99, _unit_vec(1), 35.0)
    f_mia = DetectedFace((0, 0, 20, 20), 0.99, _unit_vec(2), 9.0)
    f_leo = DetectedFace((0, 0, 20, 20), 0.99, _unit_vec(3), 2.0)
    f_unknown_infant = DetectedFace((0, 0, 20, 20), 0.99, _unit_vec(10), 2.5)

    fake_engine = _FakeFaceEngine(
        {
            25: [f_alice],
            50: [f_bob],
            75: [f_mia],
            100: [f_leo],
            125: [f_alice],
            150: [f_alice, f_leo],
            175: [f_alice, f_bob, f_mia, f_leo],
            200: [f_unknown_infant],  # Leo was born 2024, only baby on 2024-09-01
            225: [DetectedFace((0, 0, 20, 20), 0.99, _unit_vec(2), 2.5)],  # Mia as baby via AI age
            250: [],
        }
    )

    settings = SortSettings(
        source_dir=str(src),
        output_dir=str(out),
        people=[
            PersonConfig("Alice", [str(refs / "alice.jpg")], "1991-03-10"),
            PersonConfig("Bob", [str(refs / "bob.jpg")], "1989-07-22"),
            PersonConfig("Mia", [str(refs / "mia.jpg")], "2016-04-01"),
            PersonConfig("Leo", [str(refs / "leo.jpg")], "2024-02-15"),
        ],
    )

    summary = sort_photos(settings, fake_engine)  # type: ignore[arg-type]

    assert summary.output_dir is not None
    assert summary.output_dir.parent == out
    assert summary.output_dir.name.startswith("Sorted_src_")
    created_out = summary.output_dir

    assert summary.total_photos == 6
    assert summary.processed == 6
    assert summary.errors == 0
    assert (created_out / "Alice" / "solo_alice.jpg").is_file()
    assert (created_out / "Alice" / "duo_alice_leo_baby.jpg").is_file()
    assert (created_out / "Leo" / "Baby" / "duo_alice_leo_baby.jpg").is_file()
    assert (created_out / "Group (All 4)" / "all_four.jpg").is_file()
    assert not (created_out / "Bob" / "all_four.jpg").exists()
    assert (created_out / "Leo" / "Baby" / "unrecognized_infant.jpg").is_file()
    assert (created_out / "Mia" / "Baby" / "ai_baby_no_exif.jpg").is_file()
    assert (created_out / "No Faces" / "landscape.jpg").is_file()
    assert (created_out / "sort_report.csv").is_file()


def test_resolve_output_dir_creates_unique_new_folder(tmp_path: Path) -> None:
    src = tmp_path / "My Vacation"
    base_out = tmp_path / "Pictures"
    fixed_time = datetime(2026, 12, 16, 9, 25, 0)

    assert resolve_output_dir(base_out, src, False, fixed_time) == base_out

    first = resolve_output_dir(base_out, src, True, fixed_time)
    assert first == base_out / "Sorted_My Vacation_2026-12-16_09-25-00"
    first.mkdir(parents=True)

    second = resolve_output_dir(base_out, src, True, fixed_time)
    assert second == base_out / "Sorted_My Vacation_2026-12-16_09-25-00_1"


def test_enroll_people_ignores_multi_face_and_warns_cross_overlap(tmp_path: Path) -> None:
    solo = tmp_path / "solo.jpg"
    group = tmp_path / "group.jpg"
    other = tmp_path / "other.jpg"
    _save_jpeg(solo, (25, 0, 0))
    _save_jpeg(group, (50, 0, 0))
    _save_jpeg(other, (75, 0, 0))

    f_alice = DetectedFace((0, 0, 20, 20), 0.99, _unit_vec(0), 20.0)
    f_jyothi = DetectedFace((0, 0, 20, 20), 0.99, _unit_vec(1), 45.0)
    fake_engine = _FakeFaceEngine(
        {
            25: [f_alice],
            50: [f_jyothi, f_alice],  # 2 faces -> must be ignored!
            75: [f_alice],  # same face as Alice -> should trigger overlap warning
        }
    )

    enrolled, warnings = enroll_people(
        fake_engine,  # type: ignore[arg-type]
        [
            PersonConfig("Abhikruthi", [str(solo), str(group)]),
            PersonConfig("Jyothi", [str(other)]),
        ],
    )
    assert len(enrolled[0].embeddings) == 1
    assert np.allclose(enrolled[0].embeddings[0], _unit_vec(0))
    assert any("Ignored reference 'group.jpg'" in w for w in warnings)
    assert any("Reference overlap warning" in w for w in warnings)


def test_real_face_engine_loads_models() -> None:
    models_dir = Path(__file__).resolve().parent.parent / "models"
    engine = FaceEngine(models_dir)
    blank = np.zeros((240, 240, 3), dtype=np.uint8)
    assert engine.detect_faces(blank) == []
