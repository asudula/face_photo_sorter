# Family Photo Sorter (100% Offline)

A local Windows desktop app that sorts your photos by person and baby photos without uploading anything to the cloud.

## How It Sorts Photos

- **1 person recognized**: Copied into `<Output>/<Person>/` (or `<Output>/<Person>/Baby/` if they are a baby in that photo).
- **2 or 3 people recognized**: Copied (duplicated) into **each** recognized person's folder (or `<Person>/Baby/` for anyone who is a baby in that photo).
- **All 4 people recognized**: Copied into `<Output>/Group (All 4)/`.
- **No family members matched**: Copied into `<Output>/Other People/` (if faces are detected) or `<Output>/No Faces/`.
- **Automatic new folder per run**: Creates a fresh `Sorted_<SourceFolder>_<timestamp>` folder so sorted photos stay organized cleanly.
- **Originals stay safe**: Photos are always copied (never moved or deleted), and `sort_report.csv` logs every decision.

## Setup (From a Fresh Clone)

Requires Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe setup_models.py
```

## How to Run

Double-click `Launch Photo Sorter.bat` or run:

```powershell
.\.venv\Scripts\python.exe main.py
```

### Tips for Best Accuracy

1. Add **2 to 5 clear solo photos** (only 1 face per photo) for each person as references.
2. Enter each person's **Birth Year or Birth Date** (`YYYY` or `YYYY-MM-DD` / `MM/DD/YYYY`). EXIF capture dates + birth dates make baby sorting much more accurate than AI age estimation alone.
3. Try **Preview only (Dry Run)** first to check the summary before copying files.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests
```
