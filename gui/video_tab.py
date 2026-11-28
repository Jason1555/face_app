"""Вкладка «Видеопоток»: распознавание в реальном времени с веб-камеры,
а при её отсутствии — из видеофайла. Обработка идёт в отдельном потоке (QThread)."""
import os
import threading
import time
from datetime import datetime

import cv2
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import (QButtonGroup, QCheckBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
                             QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton, QRadioButton,
                             QSpinBox, QSplitter, QVBoxLayout, QWidget)

from core import config
from core.engine import FaceEngine
from core.recognition import FaceTracker

from .qt_utils import (COLOR_NEUTRAL, ImageView, OverlayItem, camera_available, cv_to_qimage, draw_overlay,
                       open_camera, status_color)

VIDEO_FILTER = "Видео (" + " ".join("*" + e for e in config.VIDEO_EXTENSIONS) + ");;Все файлы (*)"


class VideoWorker(QThread):
    frame_ready = pyqtSignal(QImage)
    info = pyqtSignal(str)
    recognized = pyqtSignal(int, str, float)
    error = pyqtSignal(str)

    def __init__(self, source, gallery, mirror=True, landmarks=True, loop=False, parent=None):
        super().__init__(parent)
        self.source = source                      # int — индекс камеры, str — путь к видео
        self.is_camera = isinstance(source, int)
        self.gallery = gallery
        self.mirror, self.landmarks, self.loop = mirror, landmarks, loop
        self._running = True
        self._lock = threading.Lock()
        self._last = None

    def stop(self):
        self._running = False

    def set_gallery(self, gallery):
        self.gallery = gallery                    # подмена ссылки атомарна

    def snapshot(self):
        with self._lock:
            return None if self._last is None else self._last.copy()

    def run(self):
        s = config.SETTINGS
        try:
            engine = FaceEngine()                 # собственный экземпляр сетей для этого потока
        except Exception as e:
            self.error.emit(f"Не удалось загрузить модели: {e}")
            return
        cap = open_camera(self.source) if self.is_camera else cv2.VideoCapture(self.source)
        if cap is None or not cap.isOpened():
            self.error.emit("Не удалось открыть " + (f"камеру №{self.source}" if self.is_camera
                                                     else f"видеофайл:\n{self.source}"))
            return
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_delay = 1.0 / src_fps if src_fps and 1 < src_fps < 121 else 1.0 / 25
        tracker = FaceTracker()
        last_event = {}
        frame_idx, fps, t_info = 0, 0.0, 0.0
        try:
            while self._running:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self.is_camera:
                        self.error.emit("Камера перестала передавать кадры")
                        break
                    if self.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        tracker.reset()
                        continue
                    self.info.emit("Видео закончилось")
                    break
                if self.mirror and self.is_camera:
                    frame = cv2.flip(frame, 1)
                with self._lock:
                    self._last = frame

                gallery, thr = self.gallery, s.match_threshold
                faces = engine.detect(frame, max_side=s.video_max_side)
                tracks = tracker.update(faces, frame_idx)
                items = []
                for face, tr in zip(faces, tracks):
                    # эмбеддинг считаем не на каждом кадре — решение стабилизируется голосованием
                    if frame_idx - tr.last_recognized >= s.recognize_every_n:
                        _, emb = engine.embed_face(frame, face)
                        tr.history.append(gallery.match(emb, thr))
                        tr.last_recognized = frame_idx
                    d = tr.decision()
                    if d is None:
                        items.append(OverlayItem(face.box, "…", COLOR_NEUTRAL, face.landmarks))
                        continue
                    label = f"{d.name} {d.similarity:.2f}" if d.recognized else d.status_text()
                    items.append(OverlayItem(face.box, label, status_color(d.status), face.landmarks))
                    if d.recognized and len(tr.history) >= 3:
                        now = time.time()
                        if now - last_event.get(d.person_id, 0) > s.event_cooldown_sec:
                            last_event[d.person_id] = now
                            self.recognized.emit(d.person_id, d.name, d.similarity)

                qimg = cv_to_qimage(frame)
                draw_overlay(qimg, items, self.landmarks)
                self.frame_ready.emit(qimg)
                frame_idx += 1

                dt = time.perf_counter() - t0
                fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-3)) if fps else 1.0 / max(dt, 1e-3)
                if t0 - t_info > 0.5:
                    t_info = t0
                    self.info.emit(f"Обработка: {fps:.1f} кадр/с · лиц в кадре: {len(faces)} · "
                                   f"кадр {frame_idx}")
                if not self.is_camera:            # воспроизводим файл в его собственном темпе
                    wait = frame_delay - (time.perf_counter() - t0)
                    if wait > 0:
                        self.msleep(int(wait * 1000))
        finally:
            cap.release()


class VideoTab(QWidget):
    event_logged = pyqtSignal(int, str, float, str)   # person_id, имя, сходство, источник
    enroll_frame = pyqtSignal(object)                  # кадр для добавления в базу

    def __init__(self, get_gallery, parent=None):
        super().__init__(parent)
        self.get_gallery = get_gallery
        self.worker = None
        self.source_name = ""

        # ------------------ источник
        self.rb_auto = QRadioButton("Авто: веб-камера, а если её нет — видеофайл")
        self.rb_cam = QRadioButton("Веб-камера №")
        self.rb_file = QRadioButton("Видеофайл:")
        self.rb_auto.setChecked(True)
        grp = QButtonGroup(self)
        for rb in (self.rb_auto, self.rb_cam, self.rb_file):
            grp.addButton(rb)
        self.spin_cam = QSpinBox()
        self.spin_cam.setRange(0, 9)
        self.ed_file = QLineEdit()
        self.ed_file.setPlaceholderText("путь к .mp4 / .avi …")
        b_browse = QPushButton("Обзор…")
        b_browse.clicked.connect(self.browse)
        b_probe = QPushButton("Проверить камеру")
        b_probe.clicked.connect(self.probe_camera)
        self.lbl_cam = QLabel("Камера: не проверялась")

        src = QGroupBox("Источник видео")
        g = QGridLayout(src)
        g.addWidget(self.rb_auto, 0, 0, 1, 4)
        g.addWidget(self.rb_cam, 1, 0)
        g.addWidget(self.spin_cam, 1, 1)
        g.addWidget(b_probe, 1, 2)
        g.addWidget(self.lbl_cam, 1, 3)
        g.addWidget(self.rb_file, 2, 0)
        g.addWidget(self.ed_file, 2, 1, 1, 2)
        g.addWidget(b_browse, 2, 3)

        # ------------------ параметры и управление
        self.chk_mirror = QCheckBox("Зеркалить камеру")
        self.chk_mirror.setChecked(True)
        self.chk_lm = QCheckBox("Ключевые точки")
        self.chk_lm.setChecked(True)
        self.chk_loop = QCheckBox("Зациклить видео")
        self.chk_lm.toggled.connect(lambda v: self.worker and setattr(self.worker, "landmarks", v))
        self.chk_mirror.toggled.connect(lambda v: self.worker and setattr(self.worker, "mirror", v))
        self.chk_loop.toggled.connect(lambda v: self.worker and setattr(self.worker, "loop", v))
        self.b_start = QPushButton("▶  Старт")
        self.b_stop = QPushButton("■  Стоп")
        self.b_stop.setEnabled(False)
        self.b_enroll = QPushButton("➕ Кадр в базу…")
        self.b_enroll.setEnabled(False)
        self.b_enroll.setToolTip("Добавить текущий кадр как снимок нового профиля")
        self.b_start.clicked.connect(self.start)
        self.b_stop.clicked.connect(self.stop)
        self.b_enroll.clicked.connect(self._enroll_current)
        ctl = QHBoxLayout()
        for w in (self.b_start, self.b_stop, self.b_enroll):
            ctl.addWidget(w)
        ctl.addStretch(1)
        for w in (self.chk_mirror, self.chk_lm, self.chk_loop):
            ctl.addWidget(w)

        # ------------------ видео + журнал
        self.view = ImageView("Нажмите «Старт»")
        self.status = QLabel("")
        self.status.setStyleSheet("color:gray;")
        self.log = QListWidget()
        log_box = QGroupBox("Распознанные (последние)")
        lb = QVBoxLayout(log_box)
        lb.addWidget(self.log)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view)
        split.addWidget(log_box)
        split.setSizes([820, 260])

        lay = QVBoxLayout(self)
        lay.addWidget(src)
        lay.addLayout(ctl)
        lay.addWidget(split, 1)
        lay.addWidget(self.status)

    # ------------------------------------------------------------ источник
    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Видеофайл", "", VIDEO_FILTER)
        if path:
            self.ed_file.setText(path)
            self.rb_file.setChecked(True)

    def probe_camera(self) -> bool:
        self.lbl_cam.setText("Камера: проверка…")
        self.repaint()
        ok = camera_available(self.spin_cam.value())
        self.lbl_cam.setText("Камера: ✔ доступна" if ok else "Камера: ✖ не найдена")
        return ok

    def _resolve_source(self):
        if self.rb_cam.isChecked():
            return self.spin_cam.value()
        if self.rb_auto.isChecked() and self.probe_camera():
            return self.spin_cam.value()
        path = self.ed_file.text().strip()
        if not path or not os.path.isfile(path):
            if self.rb_auto.isChecked():
                QMessageBox.information(self, "Веб-камера не найдена",
                                        "Веб-камера недоступна. Выберите видеофайл для распознавания.")
            path, _ = QFileDialog.getOpenFileName(self, "Видеофайл", "", VIDEO_FILTER)
            if not path:
                return None
            self.ed_file.setText(path)
        return path

    # ------------------------------------------------------------ управление
    def start(self):
        if self.worker is not None:
            return
        source = self._resolve_source()
        if source is None:
            return
        if len(self.get_gallery()) == 0:
            QMessageBox.information(self, "База пуста",
                                    "В базе нет профилей — все лица будут помечены как неизвестные.")
        self.source_name = f"камера {source}" if isinstance(source, int) else os.path.basename(source)
        self.worker = VideoWorker(source, self.get_gallery(), self.chk_mirror.isChecked(),
                                  self.chk_lm.isChecked(), self.chk_loop.isChecked(), self)
        self.worker.frame_ready.connect(self.view.set_image)
        self.worker.info.connect(self.status.setText)
        self.worker.error.connect(self._on_error)
        self.worker.recognized.connect(self._on_recognized)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()
        self.b_start.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.b_enroll.setEnabled(True)
        self.status.setText(f"Запуск: {self.source_name}…")

    def stop(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)

    def _on_finished(self):
        if self.worker is not None:
            self.worker.deleteLater()
        self.worker = None
        self.b_start.setEnabled(True)
        self.b_stop.setEnabled(False)
        self.b_enroll.setEnabled(False)

    def _on_error(self, msg):
        QMessageBox.warning(self, "Видеопоток", msg)

    def _on_recognized(self, pid, name, sim):
        self.log.insertItem(0, f"{datetime.now():%H:%M:%S}  {name}  ({sim:.2f})")
        while self.log.count() > 200:
            self.log.takeItem(self.log.count() - 1)
        self.event_logged.emit(pid, name, sim, self.source_name)

    def _enroll_current(self):
        if self.worker is not None:
            frame = self.worker.snapshot()
            if frame is not None:
                self.enroll_frame.emit(frame)

    def update_gallery(self, gallery):
        if self.worker is not None:
            self.worker.set_gallery(gallery)
