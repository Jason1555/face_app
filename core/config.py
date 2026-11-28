"""Глобальные настройки приложения: пути, пороги, параметры моделей."""
import os
import sys
from dataclasses import dataclass, field

# Корень приложения (работает и при запуске из исходников, и из собранного exe)
if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "faces.db")

# Модели из OpenCV Model Zoo (лицензия Apache 2.0)
DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"      # YuNet — детектор лиц + 5 ключевых точек
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"  # SFace — эмбеддинг 128-D
MODEL_URLS = {
    DETECTOR_FILE: "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
                   "models/face_detection_yunet/" + DETECTOR_FILE,
    RECOGNIZER_FILE: "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
                     "models/face_recognition_sface/" + RECOGNIZER_FILE,
}
MODEL_NAME = "SFace-2021dec"   # записывается в БД, чтобы не смешивать эмбеддинги разных моделей
EMBEDDING_DIM = 128

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm")
MAX_FILE_SIZE_MB = 25


@dataclass
class Settings:
    """Изменяемые параметры (часть из них настраивается в интерфейсе)."""
    # Косинусное сходство SFace: рекомендованный авторами порог 0.363
    match_threshold: float = 0.363
    # Минимальная уверенность детектора
    det_score_threshold: float = 0.80
    # Требования к лицу при регистрации в базе
    enroll_min_det_score: float = 0.85
    enroll_min_face_px: int = 80
    enroll_min_blur: float = 35.0        # дисперсия Лапласиана на выровненном лице 112x112
    enroll_min_brightness: float = 40.0
    enroll_max_brightness: float = 220.0
    min_image_side: int = 64
    # Видео
    video_max_side: int = 640            # кадр уменьшается для детекции (ускорение)
    recognize_every_n: int = 3           # как часто пересчитывать эмбеддинг для трека
    event_cooldown_sec: float = 10.0
    extra: dict = field(default_factory=dict)


SETTINGS = Settings()


def model_path(name: str) -> str:
    return os.path.join(MODELS_DIR, name)


def models_present() -> bool:
    return all(os.path.isfile(model_path(n)) and os.path.getsize(model_path(n)) > 100_000
               for n in (DETECTOR_FILE, RECOGNIZER_FILE))
