"""Валидация входных данных: файлов, имени профиля и качества лица."""
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import config
from .engine import DetectedFace, FaceEngine, FaceQuality, crop_thumbnail, imread_unicode

NAME_RE = re.compile(r"^[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9 .'\-]{1,59}$")


@dataclass
class ValidationResult:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def text(self) -> str:
        parts = self.errors + [f"⚠ {w}" for w in self.warnings]
        return "; ".join(parts) if parts else "OK"


def validate_name(name: str) -> ValidationResult:
    r = ValidationResult()
    name = (name or "").strip()
    if not name:
        r.errors.append("Имя не может быть пустым")
    elif len(name) < 2 or len(name) > 60:
        r.errors.append("Имя должно содержать от 2 до 60 символов")
    elif not NAME_RE.match(name):
        r.errors.append("Допустимы буквы, цифры, пробел, точка, дефис и апостроф")
    return r


def validate_image_file(path: str) -> ValidationResult:
    r = ValidationResult()
    if not path or not os.path.isfile(path):
        r.errors.append("Файл не найден")
        return r
    if not path.lower().endswith(config.ALLOWED_EXTENSIONS):
        r.errors.append("Неподдерживаемый формат (нужны " + ", ".join(config.ALLOWED_EXTENSIONS) + ")")
    size_mb = os.path.getsize(path) / (1024 * 1024)
    if size_mb == 0:
        r.errors.append("Файл пустой")
    elif size_mb > config.MAX_FILE_SIZE_MB:
        r.errors.append(f"Файл больше {config.MAX_FILE_SIZE_MB} МБ")
    return r


@dataclass
class EnrollCandidate:
    """Результат обработки одного изображения для добавления в базу."""
    source: str
    image: Optional[np.ndarray] = None
    face: Optional[DetectedFace] = None
    all_faces: List[DetectedFace] = field(default_factory=list)
    aligned: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None
    thumbnail: Optional[np.ndarray] = None
    quality: Optional[FaceQuality] = None
    check: ValidationResult = field(default_factory=ValidationResult)


def analyze_image(engine: FaceEngine, img: Optional[np.ndarray], source: str,
                  pick_largest: bool = False) -> EnrollCandidate:
    """Полная обработка изображения для регистрации: проверка -> детекция -> выравнивание ->
    оценка качества -> эмбеддинг."""
    s = config.SETTINGS
    cand = EnrollCandidate(source=source, image=img)
    chk = cand.check
    if img is None:
        chk.errors.append("Не удалось прочитать изображение (файл повреждён?)")
        return cand
    h, w = img.shape[:2]
    if min(h, w) < s.min_image_side:
        chk.errors.append(f"Слишком маленькое изображение ({w}x{h})")
        return cand

    faces = engine.detect(img)
    cand.all_faces = faces
    if not faces:
        chk.errors.append("Лицо не обнаружено")
        return cand
    if len(faces) > 1:
        if pick_largest:
            chk.warnings.append(f"Найдено лиц: {len(faces)}, взято самое крупное")
        else:
            chk.errors.append(f"На изображении несколько лиц ({len(faces)}) — нужно фото одного человека")
            return cand

    face = faces[0]
    cand.face = face
    aligned, emb = engine.embed_face(img, face)
    q = engine.quality(aligned, face)
    cand.aligned, cand.embedding, cand.quality = aligned, emb, q
    cand.thumbnail = crop_thumbnail(img, face)

    if q.det_score < s.enroll_min_det_score:
        chk.errors.append(f"Низкая уверенность детектора ({q.det_score:.2f})")
    if q.face_px < s.enroll_min_face_px:
        chk.errors.append(f"Лицо слишком мелкое ({q.face_px}px < {s.enroll_min_face_px}px)")
    if q.blur < s.enroll_min_blur:
        chk.errors.append(f"Изображение размыто (резкость {q.blur:.0f})")
    if q.brightness < s.enroll_min_brightness:
        chk.warnings.append("Слишком тёмное лицо")
    elif q.brightness > s.enroll_max_brightness:
        chk.warnings.append("Лицо пересвечено")
    if _is_strong_profile(face):
        chk.warnings.append("Сильный поворот головы — лучше фронтальное фото")
    return cand


def analyze_file(engine: FaceEngine, path: str, pick_largest: bool = False) -> EnrollCandidate:
    fchk = validate_image_file(path)
    if not fchk.ok:
        c = EnrollCandidate(source=path)
        c.check = fchk
        return c
    return analyze_image(engine, imread_unicode(path), path, pick_largest)


def _is_strong_profile(face: DetectedFace) -> bool:
    """Грубая оценка поворота: нос сильно смещён относительно середины между глазами."""
    re_, le, nose = face.landmarks[0], face.landmarks[1], face.landmarks[2]
    eye_dist = float(np.linalg.norm(le - re_))
    if eye_dist < 1:
        return True
    mid_x = (re_[0] + le[0]) / 2
    return abs(nose[0] - mid_x) / eye_dist > 0.45


def consistency_warnings(embeddings: List[np.ndarray], threshold: float) -> List[int]:
    """Индексы снимков, которые не похожи на остальные снимки того же профиля
    (вероятно, в профиль попало фото другого человека)."""
    if len(embeddings) < 3:
        if len(embeddings) == 2 and float(np.dot(embeddings[0], embeddings[1])) < threshold:
            return [1]
        return []
    m = np.stack(embeddings)
    sims = m @ m.T
    np.fill_diagonal(sims, np.nan)
    mean_sim = np.nanmean(sims, axis=1)
    return [i for i, v in enumerate(mean_sim) if v < threshold]
