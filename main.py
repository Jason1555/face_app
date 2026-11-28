"""Точка входа: python main.py"""
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

from core import config
from core.database import DatabaseError, FaceDatabase
from core.engine import FaceEngine, download_models


def excepthook(exc_type, exc, tb):
    """Необработанные ошибки показываем в окне, а не молча завершаем программу."""
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    sys.stderr.write(text)
    if QApplication.instance() is not None:
        QMessageBox.critical(None, "Ошибка", f"{exc}\n\n{text[-1500:]}")


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setApplicationName("FaceRecognition")
    app.setStyle("Fusion")
    sys.excepthook = excepthook

    if not config.models_present():
        ans = QMessageBox.question(None, "Нет моделей",
                                   "В папке models/ нет файлов нейросетей (YuNet, SFace, ~39 МБ).\n"
                                   "Скачать их сейчас из OpenCV Model Zoo?")
        if ans != QMessageBox.Yes:
            return 1
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            download_models()
        except Exception as e:
            QMessageBox.critical(None, "Ошибка загрузки",
                                 f"{e}\n\nСкачайте файлы вручную (ссылки в README.md) в папку models/.")
            return 1
        finally:
            QApplication.restoreOverrideCursor()

    try:
        engine = FaceEngine()
        db = FaceDatabase()
    except (DatabaseError, Exception) as e:
        QMessageBox.critical(None, "Ошибка запуска", str(e))
        return 1

    from gui.main_window import MainWindow
    win = MainWindow(engine, db)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
