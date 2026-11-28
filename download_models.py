"""Скачивает модели YuNet и SFace в папку models/ (если их там нет)."""
from core import config
from core.engine import download_models

if __name__ == "__main__":
    download_models(progress=print)
    print("Готово:", config.MODELS_DIR if config.models_present() else "файлы не найдены")
