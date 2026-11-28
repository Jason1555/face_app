"""Ядро конвейера распознавания:
обнаружение (YuNet) -> выравнивание по 5 точкам -> эмбеддинг (SFace) -> оценка качества.
"""
import os
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from . import config


# ---------------------------------------------------------------- ввод/вывод
def imread_unicode(path: str) -> Optional[np.ndarray]:
    """cv2.imread не открывает пути с кириллицей в Windows — читаем через numpy."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # всегда BGR, 3 канала, учитывает EXIF-поворот
    return img


def encode_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def decode_jpeg(data: bytes) -> Optional[np.ndarray]:
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def download_models(progress=None) -> None:
    """Скачивает недостающие модели (если папка models пуста)."""
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    for name, url in config.MODEL_URLS.items():
        dst = config.model_path(name)
        if os.path.isfile(dst) and os.path.getsize(dst) > 100_000:
            continue
        if progress:
            progress(f"Загрузка {name} ...")
        tmp = dst + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dst)


# ---------------------------------------------------------------- структуры
@dataclass
class DetectedFace:
    box: tuple              # (x, y, w, h) в координатах исходного изображения
    landmarks: np.ndarray   # 5x2: правый глаз, левый глаз, нос, правый и левый угол рта
    score: float            # уверенность детектора
    raw: np.ndarray         # строка 1x15 в формате YuNet (нужна для alignCrop)

    @property
    def area(self) -> int:
        return int(self.box[2] * self.box[3])


@dataclass
class FaceQuality:
    blur: float          # резкость (дисперсия Лапласиана)
    brightness: float    # средняя яркость
    face_px: int         # размер лица (меньшая сторона рамки)
    det_score: float


# ---------------------------------------------------------------- движок
class FaceEngine:
    """Обёртка над OpenCV FaceDetectorYN + FaceRecognizerSF.

    Сети OpenCV DNN не потокобезопасны — каждому потоку нужен свой экземпляр.
    """

    def __init__(self, det_score: float = None, nms: float = 0.3, top_k: int = 5000):
        if not config.models_present():
            raise FileNotFoundError(
                "Не найдены файлы моделей в папке models/. Запустите download_models.py")
        det_score = config.SETTINGS.det_score_threshold if det_score is None else det_score
        self.detector = cv2.FaceDetectorYN.create(
            config.model_path(config.DETECTOR_FILE), "", (320, 320), det_score, nms, top_k)
        self.recognizer = cv2.FaceRecognizerSF.create(
            config.model_path(config.RECOGNIZER_FILE), "")

    # 1. Обнаружение ------------------------------------------------------
    def detect(self, img: np.ndarray, max_side: int = 1280) -> List[DetectedFace]:
        """Ищет лица. Большие изображения уменьшаются для скорости,
        координаты возвращаются в масштабе исходного кадра. Лица сортируются по площади."""
        if img is None or img.size == 0:
            return []
        h, w = img.shape[:2]
        scale = min(1.0, max_side / float(max(h, w)))
        if scale < 1.0:
            small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                               interpolation=cv2.INTER_AREA)
        else:
            small = img
        sh, sw = small.shape[:2]
        self.detector.setInputSize((sw, sh))
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return []
        faces = np.array(faces, dtype=np.float32).copy()
        faces[:, :14] /= scale

        result = []
        for row in faces:
            x, y, bw, bh = row[:4]
            # обрезаем рамку по границам кадра
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            box = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
            result.append(DetectedFace(box=box,
                                       landmarks=row[4:14].reshape(5, 2).copy(),
                                       score=float(row[14]),
                                       raw=row.reshape(1, 15).copy()))
        result.sort(key=lambda f: f.area, reverse=True)
        return result

    # 2. Выравнивание -----------------------------------------------------
    def align(self, img: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Аффинное (подобное) преобразование по 5 точкам к эталонному шаблону 112x112."""
        return self.recognizer.alignCrop(img, face.raw)

    # 3. Эмбеддинг ---------------------------------------------------------
    def embed(self, aligned: np.ndarray) -> np.ndarray:
        """128-мерный вектор, нормированный на единичную длину (L2)."""
        feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
        norm = float(np.linalg.norm(feat))
        return feat / norm if norm > 0 else feat

    def embed_face(self, img: np.ndarray, face: DetectedFace):
        aligned = self.align(img, face)
        return aligned, self.embed(aligned)

    # 4. Качество -----------------------------------------------------------
    @staticmethod
    def quality(aligned: np.ndarray, face: DetectedFace) -> FaceQuality:
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        return FaceQuality(blur=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                           brightness=float(gray.mean()),
                           face_px=int(min(face.box[2], face.box[3])),
                           det_score=face.score)

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Косинусное сходство двух нормированных эмбеддингов."""
        return float(np.dot(a, b))


def crop_thumbnail(img: np.ndarray, face: DetectedFace, size: int = 128, pad: float = 0.25):
    """Квадратная миниатюра лица с полями — для отображения профиля."""
    h, w = img.shape[:2]
    x, y, bw, bh = face.box
    side = int(max(bw, bh) * (1 + 2 * pad))
    cx, cy = x + bw // 2, y + bh // 2
    x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
    x1, y1 = min(w, x0 + side), min(h, y0 + side)
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        crop = img
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
