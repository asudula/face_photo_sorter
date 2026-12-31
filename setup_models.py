"""Download required offline ONNX face detection, recognition, and age models."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
BUFFALO_L_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)


def download_models(models_dir: Path) -> None:
    """Download YuNet, ArcFace (w600k_r50), and genderage ONNX models into models_dir."""
    models_dir.mkdir(parents=True, exist_ok=True)

    yunet_path = models_dir / "face_detection_yunet_2023mar.onnx"
    if not yunet_path.is_file():
        print("Downloading YuNet face detector...")
        urllib.request.urlretrieve(YUNET_URL, yunet_path)

    arcface_path = models_dir / "w600k_r50.onnx"
    age_path = models_dir / "genderage.onnx"
    if not (arcface_path.is_file() and age_path.is_file()):
        zip_path = models_dir / "buffalo_l.zip"
        print("Downloading InsightFace buffalo_l pack (~275 MB)...")
        urllib.request.urlretrieve(BUFFALO_L_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            for member in ("w600k_r50.onnx", "genderage.onnx"):
                if not (models_dir / member).is_file():
                    zf.extract(member, models_dir)
        zip_path.unlink(missing_ok=True)

    print(f"All models ready in {models_dir}")


if __name__ == "__main__":
    download_models(Path(__file__).resolve().parent / "models")
