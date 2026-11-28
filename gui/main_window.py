"""Главное окно: вкладки модулей, общий порог сходства, строка состояния."""
import os

from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QAction, QDoubleSpinBox, QLabel, QMainWindow, QMessageBox, QSpinBox,
                             QTabWidget, QToolBar)

from core import config
from core.database import FaceDatabase
from core.engine import FaceEngine

from .database_tab import DatabaseTab
from .journal_tab import JournalTab
from .recognition_tab import RecognitionTab
from .video_tab import VideoTab


class MainWindow(QMainWindow):
    def __init__(self, engine: FaceEngine, db: FaceDatabase):
        super().__init__()
        self.engine, self.db = engine, db
        self.gallery = db.load_gallery()
        self.setWindowTitle("Система распознавания лиц — YuNet + SFace")
        self.resize(1200, 780)

        # ---------- панель инструментов: порог решения
        tb = QToolBar("Параметры")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addWidget(QLabel("  Порог сходства (косинус): "))
        self.spin_thr = QDoubleSpinBox()
        self.spin_thr.setRange(0.20, 0.95)
        self.spin_thr.setSingleStep(0.01)
        self.spin_thr.setDecimals(3)
        self.spin_thr.setValue(config.SETTINGS.match_threshold)
        self.spin_thr.setToolTip("Выше порог — меньше ложных совпадений, но чаще «неизвестный».\n"
                                 "Рекомендация для SFace: 0.363")
        self.spin_thr.valueChanged.connect(self._set_threshold)
        tb.addWidget(self.spin_thr)
        tb.addSeparator()
        tb.addWidget(QLabel("  Камера №: "))
        self.spin_cam = QSpinBox()
        self.spin_cam.setRange(0, 9)
        tb.addWidget(self.spin_cam)

        # ---------- вкладки
        self.tab_db = DatabaseTab(engine, db, self.get_gallery, self.spin_cam.value, self)
        self.tab_rec = RecognitionTab(engine, self.get_gallery, self.spin_cam.value, self)
        self.tab_video = VideoTab(self.get_gallery, self)
        self.tab_journal = JournalTab(db, self)
        self.spin_cam.valueChanged.connect(self.tab_video.spin_cam.setValue)
        self.tab_video.spin_cam.valueChanged.connect(self.spin_cam.setValue)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.tab_db, "👥  База лиц")
        self.tabs.addTab(self.tab_rec, "🔍  Распознавание по снимку")
        self.tabs.addTab(self.tab_video, "🎥  Видеопоток")
        self.tabs.addTab(self.tab_journal, "📋  Журнал")
        self.setCentralWidget(self.tabs)

        self.tab_db.changed.connect(self.on_db_changed)
        self.tab_video.event_logged.connect(self.on_event)
        self.tab_video.enroll_frame.connect(self.enroll_from_frame)
        self.tabs.currentChanged.connect(lambda i: self.tabs.widget(i) is self.tab_journal
                                         and self.tab_journal.reload())

        # ---------- меню
        m_file = self.menuBar().addMenu("Файл")
        a_data = QAction("Открыть папку с базой", self)
        a_data.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(config.DATA_DIR)))
        a_exit = QAction("Выход", self)
        a_exit.triggered.connect(self.close)
        m_file.addAction(a_data)
        m_file.addSeparator()
        m_file.addAction(a_exit)
        m_help = self.menuBar().addMenu("Справка")
        a_about = QAction("О программе", self)
        a_about.triggered.connect(self.about)
        m_help.addAction(a_about)

        self.status_lbl = QLabel()
        self.statusBar().addPermanentWidget(self.status_lbl)
        self._update_status()

    # -------------------------------------------------------------------
    def get_gallery(self):
        return self.gallery

    def _set_threshold(self, v):
        config.SETTINGS.match_threshold = float(v)   # читается всеми модулями, в т.ч. потоком видео
        self.statusBar().showMessage(f"Порог сходства: {v:.3f}", 3000)

    def on_db_changed(self):
        self.gallery = self.db.load_gallery()
        self.tab_video.update_gallery(self.gallery)
        self._update_status()

    def on_event(self, pid, name, sim, source):
        self.db.log_event(pid, name, sim, source)

    def enroll_from_frame(self, frame):
        self.tabs.setCurrentWidget(self.tab_db)
        self.tab_db.new_person([(frame, "video_frame.jpg")])

    def _update_status(self):
        st = self.db.stats()
        self.status_lbl.setText(f"Профилей: {st['persons']} · снимков: {st['samples']} · "
                                f"детектор YuNet · признаки SFace (128-D) · база: {os.path.basename(self.db.path)}")

    def about(self):
        QMessageBox.about(
            self, "О программе",
            "<h3>Система распознавания лиц</h3>"
            "<p>Конвейер: обнаружение (YuNet) → выравнивание по 5 точкам → "
            "эмбеддинг 128-D (SFace) → косинусное сходство с базой → решение по порогу.</p>"
            "<p>Python, PyQt5, OpenCV DNN, SQLite.</p>")

    def closeEvent(self, e):
        try:
            self.tab_video.event_logged.disconnect(self.on_event)
        except TypeError:
            pass
        self.tab_video.stop()
        self.db.close()
        super().closeEvent(e)
