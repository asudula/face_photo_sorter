"""Configuration models and JSON persistence for the family photo sorter."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class PersonConfig:
    """Configuration for a single family member."""

    name: str
    reference_paths: list[str] = field(default_factory=list)
    birth_date: str = ""  # Optional: "YYYY" or "YYYY-MM-DD"


@dataclass
class SortSettings:
    """Full configuration for a photo-sorting run."""

    source_dir: str = ""
    output_dir: str = ""
    people: list[PersonConfig] = field(default_factory=list)
    similarity_threshold: float = 0.35
    baby_max_age_years: float = 3.0
    ai_baby_age_threshold: float = 4.0
    smart_baby_fallback: bool = True
    group_all_folder_name: str = "Group (All 4)"
    baby_folder_name: str = "Baby"
    unknown_folder_name: str = "Other People"
    no_faces_folder_name: str = "No Faces"
    recursive: bool = True
    dry_run: bool = False
    create_new_folder: bool = True


def default_four_people() -> list[PersonConfig]:
    """Return 4 blank person slots for initial setup."""
    return [
        PersonConfig(name="Person 1"),
        PersonConfig(name="Person 2"),
        PersonConfig(name="Person 3"),
        PersonConfig(name="Person 4"),
    ]


def save_config(settings: SortSettings, path: str | Path) -> None:
    """Save SortSettings to a JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")


def load_config(path: str | Path) -> SortSettings:
    """Load SortSettings from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    people = [PersonConfig(**p) for p in raw.get("people", [])]
    kwargs = {k: v for k, v in raw.items() if k != "people"}
    return SortSettings(people=people, **kwargs)
