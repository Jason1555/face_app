"""Диалог создания профиля / добавления снимков: загрузка, обнаружение, извлечение признаков,
валидация и сохранение в базу."""
import os
from typing import Callable, List, Optional, Tuple

import numpy as np
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QColor, QIcon
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QDialog, QDialogButtonBox,
                             QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                             QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from core import config
from core.database import DatabaseError, FaceDatabase
from core.engine import FaceEngine, encode_jpeg
from core.matching import Gallery
from core.validation import (EnrollCandidate, analyze_file, analyze_image, consistency_warnings,
                             validate_name)

from .capture_dialog import CameraCaptureDialog
from .qt_utils import (COLOR_KNOWN, COLOR_MUTED, ImageView, OverlayItem, cv_to_pixmap, cv_to_qimage,
                       draw_overlay, placeholder_icon)

IMAGE_FILTER = "Изображения (" + " ".join("*" + e for e in config.ALLOWED_EXTENSIONS) + ")"


class EnrollDialog(QDialog):
    def __init__(self, engine: FaceEngine, db: FaceDatabase, get_gallery: Callable[[], Gallery],
                 person_id: Optional[int] = None, camera_index: int = 0,
                 initial_images: Optional[List[Tuple[np.ndarray, str]]] = None, parent=None):
        super().__init__(parent)
        self.engine, self.db, self.get_gallery = engine, db, get_gallery
        self.person_id = person_id
        self.camera_index = camera_index
        self.saved_person_id: Optional[int] = None
        self.cands: List[EnrollCandidate] = []

        self.setWindowTitle("Добавление снимков в профиль" if person_id else "Новый профиль")
        self.resize(1050, 640)

        # --- данные профиля
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("Например: Иванов Иван")
        self.ed_info = QLineEdit()
        self.ed_info.setPlaceholderText("Группа, должность, комментарий (необязательно)")
        if person_id is not None:
            p = db.get_person(person_id)
            self.ed_name.setText(p["name"])
            self.ed_name.setReadOnly(True)
            self.ed_info.setText(p["info"])
        form = QFormLayout()
        form.addRow("Имя:", self.ed_name)
        form.addRow("Примечание:", self.ed_info)

        # --- кнопки загрузки
        b_files = QPushButton("📁  Добавить файлы…")
        b_cam = QPushButton("📷  Снимок с камеры…")
        b_del = QPushButton("Убрать выбранное")
        self.chk_largest = QCheckBox("Если лиц несколько — брать самое крупное")
        self.chk_largest.toggled.connect(self._reanalyze)
        b_files.clicked.connect(self.add_files)
        b_cam.clicked.connect(self.add_from_camera)
        b_del.clicked.connect(self.remove_selected)
        row = QHBoxLayout()
        for w in (b_files, b_cam, b_del):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.chk_largest)

        # --- таблица кандидатов
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Источник", "Статус", "Результат проверки"])
        self.table.setIconSize(QSize(56, 56))
        self.table.verticalHeader().setDefaultSectionSize(62)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Interactive)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 230)
        self.table.itemSelectionChanged.connect(self._show_selected)

        # --- предпросмотр
        self.preview = ImageView("Выберите строку для просмотра")
        self.aligned_view = QLabel()
        self.aligned_view.setFixedSize(112, 112)
        self.aligned_view.setStyleSheet("background:#202124;border:1px solid #3c4043;")
        self.metrics = QLabel("")
        self.metrics.setWordWrap(True)
        self.metrics.setTextInteractionFlags(Qt.TextSelectableByMouse)
        info_row = QHBoxLayout()
        col = QVBoxLayout()
        col.addWidget(QLabel("Выровненное лицо\n(вход сети, 112×112):"))
        col.addWidget(self.aligned_view)
        col.addStretch(1)
        info_row.addLayout(col)
        info_row.addWidget(self.metrics, 1)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.preview, 1)
        rl.addLayout(info_row)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.table)
        split.addWidget(right)
        split.setSizes([520, 500])

        self.summary = QLabel("")
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Save).setText("Сохранить в базу")
        bb.button(QDialogButtonBox.Cancel).setText("Отмена")
        bb.accepted.connect(self.save)
        bb.rejected.connect(self.reject)
        bottom = QHBoxLayout()
        bottom.addWidget(self.summary, 1)
        bottom.addWidget(bb)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(row)
        lay.addWidget(split, 1)
        lay.addLayout(bottom)

        for img, src in initial_images or []:
            self._add_candidate(analyze_image(self.engine, img, src, self.chk_largest.isChecked()))
        self._update_summary()

    # ------------------------------------------------------------ загрузка
    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Выберите фотографии", "", IMAGE_FILTER)
        if not paths:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            known = {c.source for c in self.cands}
            for p in paths:
                if p in known:
                    continue
                self._add_candidate(analyze_file(self.engine, p, self.chk_largest.isChecked()))
                QApplication.processEvents()
        finally:
            QApplication.restoreOverrideCursor()
        self._update_summary()

    def add_from_camera(self):
        frame = CameraCaptureDialog.capture(self, self.engine, self.camera_index)
        if frame is not None:
            n = sum(1 for c in self.cands if c.source.startswith("camera")) + 1
            self._add_candidate(analyze_image(self.engine, frame, f"camera_{n}.jpg",
                                              self.chk_largest.isChecked()))
            self._update_summary()

    def remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)
            del self.cands[r]
        self.preview.clear_image()
        self.aligned_view.clear()
        self.metrics.clear()
        self._update_summary()

    def _reanalyze(self, *_):
        """Повторная обработка уже загруженных снимков при смене режима выбора лица."""
        old, self.cands = self.cands, []
        self.table.setRowCount(0)
        for c in old:
            if c.image is not None:
                c = analyze_image(self.engine, c.image, c.source, self.chk_largest.isChecked())
            self._add_candidate(c)
        self._update_summary()

    def _add_candidate(self, c: EnrollCandidate):
        self.cands.append(c)
        r = self.table.rowCount()
        self.table.insertRow(r)
        it_src = QTableWidgetItem(os.path.basename(c.source))
        it_src.setToolTip(c.source)
        if c.thumbnail is not None:
            it_src.setIcon(QIcon(cv_to_pixmap(c.thumbnail)))
        elif c.image is not None:
            it_src.setIcon(QIcon(cv_to_pixmap(c.image)))
        else:
            it_src.setIcon(placeholder_icon())
        if not c.check.ok:
            status, color = "✖ Отклонено", QColor(231, 76, 60)
        elif c.check.warnings:
            status, color = "⚠ Принято", QColor(214, 162, 0)
        else:
            status, color = "✔ Принято", QColor(39, 174, 96)
        it_st = QTableWidgetItem(status)
        it_st.setForeground(color)
        it_msg = QTableWidgetItem(c.check.text())
        it_msg.setToolTip(c.check.text())
        self.table.setItem(r, 0, it_src)
        self.table.setItem(r, 1, it_st)
        self.table.setItem(r, 2, it_msg)

    def _show_selected(self):
        rows = {i.row() for i in self.table.selectedIndexes()}
        if len(rows) != 1:
            return
        c = self.cands[rows.pop()]
        if c.image is None:
            self.preview.clear_image()
            self.aligned_view.clear()
            self.metrics.setText(c.check.text())
            return
        items = [OverlayItem(f.box, f"{f.score:.2f}", COLOR_KNOWN if f is c.face else COLOR_MUTED,
                             f.landmarks) for f in c.all_faces]
        self.preview.set_image(draw_overlay(cv_to_qimage(c.image), items))
        if c.aligned is not None:
            self.aligned_view.setPixmap(cv_to_pixmap(c.aligned))
        else:
            self.aligned_view.clear()
        lines = [f"<b>Изображение:</b> {c.image.shape[1]}×{c.image.shape[0]}, лиц найдено: {len(c.all_faces)}"]
        if c.quality:
            q = c.quality
            lines.append(f"<b>Уверенность детектора:</b> {q.det_score:.3f}")
            lines.append(f"<b>Размер лица:</b> {q.face_px} px")
            lines.append(f"<b>Резкость (дисп. Лапласиана):</b> {q.blur:.1f}")
            lines.append(f"<b>Яркость:</b> {q.brightness:.0f}")
        if c.embedding is not None:
            e = c.embedding
            lines.append(f"<b>Эмбеддинг:</b> {e.shape[0]}-D, ‖v‖={np.linalg.norm(e):.3f}, "
                         f"[{', '.join(f'{v:+.3f}' for v in e[:4])}, …]")
        lines.append(f"<b>Проверка:</b> {c.check.text()}")
        self.metrics.setText("<br>".join(lines))

    def _update_summary(self):
        ok = sum(1 for c in self.cands if c.check.ok)
        self.summary.setText(f"Снимков: {len(self.cands)}, годных: {ok}, отклонено: {len(self.cands) - ok}")

    # ------------------------------------------------------------ сохранение
    def save(self):
        name = self.ed_name.text().strip()
        info = self.ed_info.text().strip()
        if self.person_id is None:
            v = validate_name(name)
            if not v.ok:
                QMessageBox.warning(self, "Некорректное имя", "\n".join(v.errors))
                self.ed_name.setFocus()
                return
        good = [c for c in self.cands if c.check.ok]
        if not good:
            QMessageBox.warning(self, "Нет годных снимков",
                                "Добавьте хотя бы одну фотографию, прошедшую проверку.")
            return

        pid = self.person_id
        if pid is None:
            existing = self.db.find_person(name)
            if existing is not None:
                ans = QMessageBox.question(self, "Профиль существует",
                                           f"Профиль «{name}» уже есть в базе. Добавить снимки в него?")
                if ans != QMessageBox.Yes:
                    return
                pid = existing

        thr = config.SETTINGS.match_threshold
        gallery = self.get_gallery()
        notes = []
        # 1) снимок похож на другого человека из базы — возможная ошибка или дубликат
        for c in good:
            m = gallery.match(c.embedding, thr, exclude_person=pid)
            if m.similarity >= thr:
                notes.append(f"• {os.path.basename(c.source)}: похож на «{m.best_name}» "
                             f"(сходство {m.similarity:.2f})")
        # 2) снимки внутри профиля не согласуются между собой
        old = [s["embedding"] for s in self.db.get_samples(pid)] if pid else []
        bad = consistency_warnings(old + [c.embedding for c in good], thr)
        for i in bad:
            if i >= len(old):
                notes.append(f"• {os.path.basename(good[i - len(old)].source)}: мало похож на "
                             f"остальные снимки профиля")
        if notes:
            ans = QMessageBox.question(
                self, "Проверка базы",
                "Обнаружены возможные проблемы:\n\n" + "\n".join(notes) + "\n\nВсё равно сохранить?")
            if ans != QMessageBox.Yes:
                return
        try:
            if pid is None:
                pid = self.db.add_person(name, info)
            elif self.person_id is not None and info != (self.db.get_person(pid) or {}).get("info", ""):
                self.db.update_person(pid, self.db.get_person(pid)["name"], info)
            for c in good:
                self.db.add_sample(pid, c.embedding, encode_jpeg(c.thumbnail), c.source,
                                   c.quality.det_score, c.quality.blur)
        except DatabaseError as e:
            QMessageBox.critical(self, "Ошибка базы данных", str(e))
            return
        self.saved_person_id = pid
        self.accept()
