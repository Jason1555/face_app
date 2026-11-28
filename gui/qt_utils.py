"""Вспомогательные функции интерфейса: конвертация изображений, отрисовка рамок, камера."""
import sys
from dataclasses import dataclass
from typing import Iterable, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QFontMetrics, QIcon, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QLabel, QSizePolicy

COLOR_KNOWN = QColor(46, 204, 113)
COLOR_UNKNOWN = QColor(231, 76, 60)
COLOR_AMBIGUOUS = QColor(241, 196, 15)
COLOR_NEUTRAL = QColor(52, 152, 219)
COLOR_MUTED = QColor(150, 150, 150)


def status_color(status: str) -> QColor:
    return {"recognized": COLOR_KNOWN, "ambiguous": COLOR_AMBIGUOUS}.get(status, COLOR_UNKNOWN)


def cv_to_qimage(img: np.ndarray) -> QImage:
    if img is None:
        return QImage()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def cv_to_pixmap(img: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(cv_to_qimage(img))


def jpeg_to_pixmap(data: Optional[bytes]) -> QPixmap:
    pm = QPixmap()
    if data:
        pm.loadFromData(bytes(data))
    return pm


def placeholder_icon(size: int = 64) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(QColor(70, 70, 70))
    return QIcon(pm)


@dataclass
class OverlayItem:
    box: tuple
    label: str
    color: QColor
    landmarks: Optional[np.ndarray] = None


def draw_overlay(qimg: QImage, items: Iterable[OverlayItem], show_landmarks: bool = True) -> QImage:
    """Рисует рамки и подписи через QPainter: в отличие от cv2.putText поддерживает кириллицу.
    QPainter по QImage допустим и в рабочем (не GUI) потоке."""
    p = QPainter(qimg)
    p.setRenderHint(QPainter.Antialiasing)
    scale = max(1.0, qimg.width() / 800.0)
    font = QFont()
    font.setPixelSize(int(15 * scale))
    font.setBold(True)
    fm = QFontMetrics(font)
    p.setFont(font)
    for it in items:
        x, y, w, h = it.box
        pen = QPen(it.color)
        pen.setWidthF(2.2 * scale)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(x, y, w, h))
        if show_landmarks and it.landmarks is not None:
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor(255, 235, 59)))
            for lx, ly in it.landmarks:
                p.drawEllipse(QPointF(float(lx), float(ly)), 2.5 * scale, 2.5 * scale)
        if it.label:
            tw = fm.horizontalAdvance(it.label) + int(10 * scale)
            th = fm.height() + int(4 * scale)
            ty = y - th if y - th >= 0 else y + h
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(it.color))
            p.drawRect(QRectF(x - pen.widthF() / 2, ty, tw, th))
            p.setPen(QColor(20, 20, 20))
            p.drawText(QRectF(x + 5 * scale, ty, tw, th), int(Qt.AlignVCenter | Qt.AlignLeft), it.label)
    p.end()
    return qimg


class ImageView(QLabel):
    """Область показа изображения с сохранением пропорций при изменении размера окна."""

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        self._pix: Optional[QPixmap] = None
        self._placeholder = placeholder
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("QLabel{background:#202124;color:#9aa0a6;border:1px solid #3c4043;}")
        self.setText(placeholder)

    def set_image(self, img):
        if isinstance(img, np.ndarray):
            self._pix = cv_to_pixmap(img)
        elif isinstance(img, QImage):
            self._pix = QPixmap.fromImage(img)
        else:
            self._pix = img
        self._refresh()

    def clear_image(self):
        self._pix = None
        self.clear()
        self.setText(self._placeholder)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self):
        if self._pix is not None and not self._pix.isNull():
            self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


def open_camera(index: int = 0) -> Optional[cv2.VideoCapture]:
    """Открывает веб-камеру и проверяет, что она действительно отдаёт кадры.
    Возвращает None, если камеры нет."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith("win") \
        else [cv2.CAP_ANY]
    for be in backends:
        try:
            cap = cv2.VideoCapture(index, be)
        except Exception:
            continue
        if cap is not None and cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap
        if cap is not None:
            cap.release()
    return None


def camera_available(index: int = 0) -> bool:
    cap = open_camera(index)
    if cap is None:
        return False
    cap.release()
    return True
