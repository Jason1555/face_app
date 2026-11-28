"""Окно захвата одного снимка с веб-камеры (для регистрации или разового распознавания)."""
from typing import Optional

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from .qt_utils import COLOR_KNOWN, COLOR_MUTED, ImageView, OverlayItem, cv_to_qimage, draw_overlay, open_camera


class CameraCaptureDialog(QDialog):
    def __init__(self, engine=None, camera_index: int = 0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Снимок с веб-камеры")
        self.resize(760, 600)
        self.engine = engine
        self.frame: Optional[np.ndarray] = None
        self._last: Optional[np.ndarray] = None
        self.cap = open_camera(camera_index)

        self.view = ImageView("Подключение к камере…")
        self.hint = QLabel("Смотрите в камеру. Рамка станет зелёной, когда в кадре ровно одно лицо.")
        self.btn_shot = QPushButton("📷  Сделать снимок")
        self.btn_shot.setDefault(True)
        btn_cancel = QPushButton("Отмена")
        self.btn_shot.clicked.connect(self._take)
        btn_cancel.clicked.connect(self.reject)

        row = QHBoxLayout()
        row.addWidget(self.hint, 1)
        row.addWidget(self.btn_shot)
        row.addWidget(btn_cancel)
        lay = QVBoxLayout(self)
        lay.addWidget(self.view, 1)
        lay.addLayout(row)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        if self.cap is not None:
            self.timer.start(33)

    @property
    def available(self) -> bool:
        return self.cap is not None

    def _tick(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return
        self._last = frame
        items = []
        if self.engine is not None:
            faces = self.engine.detect(frame, max_side=640)
            color = COLOR_KNOWN if len(faces) == 1 else COLOR_MUTED
            items = [OverlayItem(f.box, "", color, f.landmarks) for f in faces]
            self.btn_shot.setEnabled(len(faces) >= 1)
        qimg = cv_to_qimage(frame)
        draw_overlay(qimg, items)
        self.view.set_image(qimg)

    def _take(self):
        if self._last is not None:
            self.frame = self._last.copy()
            self.accept()

    def done(self, r):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        super().done(r)

    @staticmethod
    def capture(parent, engine=None, camera_index: int = 0) -> Optional[np.ndarray]:
        dlg = CameraCaptureDialog(engine, camera_index, parent)
        if not dlg.available:
            QMessageBox.warning(parent, "Камера недоступна",
                                f"Не удалось открыть веб-камеру №{camera_index}.\n"
                                "Используйте загрузку изображения из файла.")
            dlg.deleteLater()
            return None
        if dlg.exec_() == QDialog.Accepted:
            return dlg.frame
        return None
