"""Вкладка «Распознавание по снимку»: захват (файл/камера) -> детекция -> признаки ->
сравнение с базой -> решение -> вывод результата."""
import os
import time

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                             QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from core import config
from core.engine import imread_unicode
from core.recognition import recognize_image
from core.validation import validate_image_file

from .capture_dialog import CameraCaptureDialog
from .enroll_dialog import IMAGE_FILTER
from .qt_utils import ImageView, OverlayItem, cv_to_pixmap, cv_to_qimage, draw_overlay, status_color


class RecognitionTab(QWidget):
    def __init__(self, engine, get_gallery, get_camera_index, parent=None):
        super().__init__(parent)
        self.engine, self.get_gallery, self.get_camera_index = engine, get_gallery, get_camera_index
        self.image = None
        self.results = []
        self.setAcceptDrops(True)

        b_open = QPushButton("📁  Открыть изображение…")
        b_cam = QPushButton("📷  Снимок с камеры…")
        b_again = QPushButton("↻  Распознать заново")
        b_again.setToolTip("Повторить с текущим порогом и текущей базой")
        self.chk_lm = QCheckBox("Ключевые точки")
        self.chk_lm.setChecked(True)
        b_open.clicked.connect(self.open_file)
        b_cam.clicked.connect(self.from_camera)
        b_again.clicked.connect(self.run)
        self.chk_lm.toggled.connect(self._render)
        top = QHBoxLayout()
        for w in (b_open, b_cam, b_again):
            top.addWidget(w)
        top.addStretch(1)
        top.addWidget(self.chk_lm)

        self.view = ImageView("Откройте изображение, сделайте снимок с камеры\n"
                              "или перетащите файл в это окно")

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Лицо", "Решение", "Профиль", "Сходство", "Ближайшие кандидаты"])
        self.table.setIconSize(QSize(64, 64))
        self.table.verticalHeader().setDefaultSectionSize(70)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        for i in range(4):
            hh.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.Stretch)

        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("font-size:14px;")
        self.timing = QLabel("")
        self.timing.setStyleSheet("color:gray;")

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.summary)
        rl.addWidget(self.table, 1)
        rl.addWidget(self.timing)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view)
        split.addWidget(right)
        split.setSizes([620, 480])
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(split, 1)

    # ------------------------------------------------------------ захват
    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Изображение для распознавания", "", IMAGE_FILTER)
        if path:
            self.load_path(path)

    def load_path(self, path):
        chk = validate_image_file(path)
        img = imread_unicode(path) if chk.ok else None
        if img is None:
            QMessageBox.warning(self, "Ошибка загрузки",
                                "; ".join(chk.errors) or "Не удалось прочитать изображение")
            return
        self.set_image(img, os.path.basename(path))

    def from_camera(self):
        frame = CameraCaptureDialog.capture(self, self.engine, self.get_camera_index())
        if frame is not None:
            self.set_image(frame, "снимок с камеры")

    def set_image(self, img, source=""):
        self.image = img
        self.source = source
        self.run()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.load_path(urls[0].toLocalFile())

    # ------------------------------------------------------------ распознавание
    def run(self):
        if self.image is None:
            return
        gallery = self.get_gallery()
        thr = config.SETTINGS.match_threshold
        t0 = time.perf_counter()
        self.results = recognize_image(self.engine, gallery, self.image, thr)
        dt = (time.perf_counter() - t0) * 1000
        self._render()
        self._fill_table()

        n = len(self.results)
        known = [r for r in self.results if r.match.recognized]
        ambiguous = [r for r in self.results if r.match.status == "ambiguous"]
        if len(gallery) == 0:
            msg = "<span style='color:#e67e22'>База лиц пуста — добавьте профили на вкладке «База лиц».</span>"
        elif n == 0:
            msg = "<span style='color:#e74c3c'><b>Лица не обнаружены.</b></span>"
        elif known:
            names = ", ".join(f"<b>{r.match.name}</b>" for r in known)
            msg = f"Найдено лиц: {n}. Распознаны: {names}."
            if ambiguous:
                msg += f" Неоднозначных: {len(ambiguous)}."
        elif ambiguous:
            msg = (f"Найдено лиц: {n}. <span style='color:#d4ac0d'><b>Неоднозначно</b></span> — "
                   f"лицо одинаково похоже на несколько профилей (см. кандидатов).")
        else:
            msg = f"Найдено лиц: {n}. <span style='color:#e74c3c'><b>Совпадений в базе нет.</b></span>"
        self.summary.setText(msg)
        self.timing.setText(f"Источник: {getattr(self, 'source', '')} · {self.image.shape[1]}×{self.image.shape[0]} · "
                            f"обработка {dt:.0f} мс · порог {thr:.3f} · профилей в базе: {len(gallery)}")

    def _render(self):
        if self.image is None:
            return
        items = []
        for i, r in enumerate(self.results, 1):
            m = r.match
            label = f"{i}. {m.name} {m.similarity:.2f}" if m.recognized else f"{i}. {m.status_text()}"
            items.append(OverlayItem(r.face.box, label, status_color(m.status), r.face.landmarks))
        self.view.set_image(draw_overlay(cv_to_qimage(self.image), items, self.chk_lm.isChecked()))

    def _fill_table(self):
        self.table.setRowCount(0)
        for i, r in enumerate(self.results):
            m = r.match
            self.table.insertRow(i)
            it_face = QTableWidgetItem(str(i + 1))
            if r.aligned is not None:
                it_face.setIcon(QIcon(cv_to_pixmap(r.aligned)))
            it_dec = QTableWidgetItem(m.status_text())
            it_dec.setForeground(status_color(m.status))
            it_name = QTableWidgetItem(m.name if m.recognized else "—")
            it_sim = QTableWidgetItem(f"{m.similarity:.3f}")
            cands = "\n".join(f"{n}: {s:.3f}" for n, s in m.candidates) or "—"
            it_c = QTableWidgetItem(cands)
            for col, it in enumerate((it_face, it_dec, it_name, it_sim, it_c)):
                self.table.setItem(i, col, it)
