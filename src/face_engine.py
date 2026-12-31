"""Local ONNX face detection, ArcFace embedding matching, and age estimation."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import PersonConfig
from .metadata import is_supported_image, iter_image_files, load_image_bgr

# Standard 5-point ArcFace alignment template on a 112x112 canvas:
# [right_eye (viewer's left), left_eye (viewer's right), nose, right_mouth, left_mouth]
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    """A single face detected in an image."""

    bbox: tuple[float, float, float, float]  # x, y, w, h
    confidence: float
    embedding: np.ndarray  # L2-normalized 512-d float32 vector
    estimated_age: float


@dataclass
class EnrolledPerson:
    """A configured family member with reference face embeddings."""

    config: PersonConfig
    embeddings: list[np.ndarray]


@dataclass
class FaceMatch:
    """A detected face matched to an enrolled person."""

    person: EnrolledPerson
    face: DetectedFace
    similarity: float


class FaceEngine:
    """100% offline face detection, recognition, and age estimation engine."""

    def __init__(self, models_dir: str | Path, det_score_threshold: float = 0.6) -> None:
        models_path = Path(models_dir)
        yunet_path = models_path / "face_detection_yunet_2023mar.onnx"
        arcface_path = models_path / "w600k_r50.onnx"
        genderage_path = models_path / "genderage.onnx"

        for required in (yunet_path, arcface_path, genderage_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing model file: {required}")

        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(
            str(yunet_path),
            "",
            (320, 320),
            score_threshold=det_score_threshold,
            nms_threshold=0.3,
            top_k=5000,
        )
        providers = ["CPUExecutionProvider"]
        self._arcface = ort.InferenceSession(str(arcface_path), providers=providers)
        self._arcface_in = self._arcface.get_inputs()[0].name
        self._arcface_out = self._arcface.get_outputs()[0].name

        self._genderage = ort.InferenceSession(str(genderage_path), providers=providers)
        self._genderage_in = self._genderage.get_inputs()[0].name
        self._genderage_out = self._genderage.get_outputs()[0].name

    def detect_faces(self, image_bgr: np.ndarray, max_det_dim: int = 1280) -> list[DetectedFace]:
        """Detect faces in a BGR image and compute embeddings + estimated age."""
        h, w = image_bgr.shape[:2]
        if h == 0 or w == 0:
            return []

        scale = 1.0
        det_img = image_bgr
        if max(h, w) > max_det_dim:
            scale = max_det_dim / float(max(h, w))
            det_w = max(1, int(round(w * scale)))
            det_h = max(1, int(round(h * scale)))
            det_img = cv2.resize(image_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_w, det_h = w, h

        with self._lock:
            self._detector.setInputSize((det_w, det_h))
            _, raw_faces = self._detector.detect(det_img)

            if raw_faces is None or len(raw_faces) == 0:
                return []

            results: list[DetectedFace] = []
            inv_scale = 1.0 / scale
            for row in raw_faces:
                bx, by, bw, bh = (
                    float(row[0] * inv_scale),
                    float(row[1] * inv_scale),
                    float(row[2] * inv_scale),
                    float(row[3] * inv_scale),
                )
                if bw < 8 or bh < 8:
                    continue
                conf = float(row[14])
                landmarks = (row[4:14].reshape(5, 2) * inv_scale).astype(np.float32)

                aligned = self._align_arcface(image_bgr, landmarks, (bx, by, bw, bh))
                emb = self._compute_embedding(aligned)
                age = self._estimate_age(image_bgr, (bx, by, bw, bh))
                results.append(
                    DetectedFace(
                        bbox=(bx, by, bw, bh),
                        confidence=conf,
                        embedding=emb,
                        estimated_age=age,
                    )
                )

        # Sort largest faces first for deterministic behavior
        results.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
        return results

    def _align_arcface(
        self,
        image_bgr: np.ndarray,
        landmarks: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray:
        matrix, _ = cv2.estimateAffinePartial2D(landmarks, _ARCFACE_DST, method=cv2.LMEDS)
        if matrix is not None:
            return cv2.warpAffine(image_bgr, matrix, (112, 112), borderValue=(0, 0, 0))

        x, y, w, h = bbox
        ih, iw = image_bgr.shape[:2]
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(iw, int(x + w))
        y2 = min(ih, int(y + h))
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((112, 112, 3), dtype=np.uint8)
        return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)

    def _compute_embedding(self, aligned_112: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aligned_112,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        raw_emb = self._arcface.run([self._arcface_out], {self._arcface_in: blob})[0][0]
        vec = np.asarray(raw_emb, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return vec

    def _estimate_age(
        self, image_bgr: np.ndarray, bbox: tuple[float, float, float, float]
    ) -> float:
        x, y, w, h = bbox
        cx = x + w / 2.0
        cy = y + h / 2.0
        scale = 96.0 / (max(w, h, 1.0) * 1.5)
        matrix = np.array(
            [
                [scale, 0.0, 48.0 - cx * scale],
                [0.0, scale, 48.0 - cy * scale],
            ],
            dtype=np.float32,
        )
        crop_96 = cv2.warpAffine(image_bgr, matrix, (96, 96), borderValue=(0, 0, 0))
        blob = cv2.dnn.blobFromImage(
            crop_96,
            scalefactor=1.0,
            size=(96, 96),
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
        )
        pred = self._genderage.run([self._genderage_out], {self._genderage_in: blob})[0][0]
        return float(max(0.0, round(float(pred[2]) * 100.0, 1)))


def expand_reference_files(paths: list[str]) -> list[Path]:
    """Expand a list of image files or folders into a deduplicated sorted list of images."""
    seen: set[Path] = set()
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if is_supported_image(p):
            try:
                resolved = p.resolve()
            except OSError:
                continue
            if resolved not in seen:
                seen.add(resolved)
                files.append(p)
        else:
            try:
                is_dir = p.is_dir()
            except OSError:
                continue
            if is_dir:
                for child in iter_image_files(p, recursive=True):
                    if child not in seen:
                        seen.add(child)
                        files.append(child)
    return files


def enroll_people(
    engine: FaceEngine,
    people: list[PersonConfig],
) -> tuple[list[EnrolledPerson], list[str]]:
    """Load reference photos for each configured person and compute embeddings.

    Returns (enrolled_people, warnings). Raises ValueError if any person has no valid faces.
    """
    enrolled: list[EnrolledPerson] = []
    warnings: list[str] = []

    for person in people:
        name = person.name.strip()
        if not name:
            raise ValueError("Every person must have a non-empty name.")
        ref_files = expand_reference_files(person.reference_paths)
        if not ref_files:
            raise ValueError(f"No reference photos found for '{name}'.")

        embeddings: list[np.ndarray] = []
        ref_names: list[str] = []
        multi_face_skipped: list[str] = []
        for ref_file in ref_files:
            try:
                bgr = load_image_bgr(ref_file)
                faces = engine.detect_faces(bgr)
            except Exception as exc:
                warnings.append(f"Skipped reference '{ref_file.name}' for {name}: {exc}")
                continue

            if not faces:
                warnings.append(f"No face detected in reference '{ref_file.name}' for {name}.")
                continue
            if len(faces) > 1:
                multi_face_skipped.append(ref_file.name)
                warnings.append(
                    f"Ignored reference '{ref_file.name}' for {name}: found {len(faces)} faces "
                    "(use solo photos with only 1 face so the wrong person is not matched)."
                )
                continue
            embeddings.append(faces[0].embedding)
            ref_names.append(ref_file.name)

        if not embeddings:
            if multi_face_skipped:
                joined = ", ".join(multi_face_skipped)
                raise ValueError(
                    f"All reference photos for '{name}' had multiple faces ({joined}). "
                    "Please pick solo photos with only 1 person in the picture."
                )
            raise ValueError(
                f"Could not detect a clear face in any reference photo for '{name}'."
            )
        enrolled.append(EnrolledPerson(config=person, embeddings=embeddings))

    # Warn if two different people appear to share a reference of the same person
    for i in range(len(enrolled)):
        for j in range(i + 1, len(enrolled)):
            p_a, p_b = enrolled[i], enrolled[j]
            best_cross = max(
                float(np.dot(ea, eb))
                for ea in p_a.embeddings
                for eb in p_b.embeddings
            )
            if best_cross >= 0.55:
                warnings.append(
                    f"Reference overlap warning: '{p_a.config.name}' and '{p_b.config.name}' "
                    f"have a reference photo similarity of {best_cross:.2f} — double-check that "
                    "each person's reference photos only show that person."
                )

    return enrolled, warnings


def match_faces_to_people(
    faces: list[DetectedFace],
    enrolled: list[EnrolledPerson],
    similarity_threshold: float,
) -> tuple[list[FaceMatch], list[DetectedFace]]:
    """Assign detected faces to enrolled people using greedy best-match assignment.

    Each enrolled person can match at most one face per photo, and each face can match
    at most one person. Returns (matches, unmatched_faces).
    """
    if not faces or not enrolled:
        return [], list(faces)

    candidates: list[tuple[float, int, int]] = []
    for face_idx, face in enumerate(faces):
        for person_idx, person in enumerate(enrolled):
            best_sim = max(float(np.dot(face.embedding, ref)) for ref in person.embeddings)
            if best_sim >= similarity_threshold:
                candidates.append((best_sim, face_idx, person_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)

    used_faces: set[int] = set()
    used_people: set[int] = set()
    matches: list[FaceMatch] = []

    for sim, face_idx, person_idx in candidates:
        if face_idx in used_faces or person_idx in used_people:
            continue
        used_faces.add(face_idx)
        used_people.add(person_idx)
        matches.append(
            FaceMatch(
                person=enrolled[person_idx],
                face=faces[face_idx],
                similarity=sim,
            )
        )

    unmatched = [face for idx, face in enumerate(faces) if idx not in used_faces]
    return matches, unmatched
